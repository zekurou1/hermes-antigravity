"""ACP provider — the official Antigravity CLI (``agy acp``) for Hermes Agent.

The default provider is ``antigravity-acp`` (alias ``agy-acp``). It
drives the official Antigravity CLI over the Agent Client Protocol through the
Hermes core's ``agent.acp_client.ACPClient``; the direct-OAuth transport was
removed in v3.0.0 because it impersonated Google's official client and led to
account bans.

Measured behaviour (issue #61, ``agy`` 1.5.30 → 1.5.32) is recorded in
``docs/measurements/2026-12-16-agy-acp.md``; end-to-end Hermes relay runs are
in ``docs/measurements/2026-12-17-hermes-acp-relay.md``. Under ACP the CLI
owns the agent loop. The current Hermes core forwards the conversation and
Hermes tool schemas as prompt text and parses ``<tool_call>`` blocks back into
Hermes tool calls; when ``agy`` uses a native gated tool instead, the core
answers ``session/request_permission`` with ``cancelled``. Each turn spawns a
process.
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import hashlib
import json
import logging
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, IO, cast

from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

try:
    # ``agent.acp_client`` exists from Hermes core v0.22.6 only; older cores
    # fail this import and __init__.py registers no provider.
    from agent.acp_client import (
        ACPClient,
        _INITIALIZE_PARAMS,
        _PROMPT_PREAMBLE,
        _ROLE_LABELS,
        _effective_timeout,
        _model_selection_request,
        _render_message_content,
        _send_line,
    )
    from agent.acp_openai_bridge import (
        completion_to_stream_chunks as _completion_to_stream_chunks,
        extract_tool_calls_from_text as _extract_tool_calls_from_text,
        render_tool_bridge_sections as _render_tool_bridge_sections,
    )
except ImportError:  # pragma: no cover - exercised by test_acp_profile_absent_when_core_lacks_acp_client
    ACPClient = None  # type: ignore[assignment,misc]

# ``agy acp`` hard-truncates any single ``USER_INPUT`` prompt at 192,000 UTF-8 bytes
# from the tail (dropping the newest user message and recent tool results). Keep a
# 12 KB safety margin underneath so the CLI never slices off the active turn.
_MAX_USER_PROMPT_BYTES = 180_000
_OLD_TOOL_TRIM_THRESHOLD_BYTES = 2_000
_OLD_TOOL_TRIM_TARGET_BYTES = 1_800
_KEEP_RECENT_UNTRIMMED_MESSAGES = 4
_SESSION_POOL_MAX_IDLE = 4
_SESSION_POOL_IDLE_TTL_SECONDS = 300.0

ACP_SIGNIN_HINT = (
    "antigravity-acp has no Hermes-side sign-in: the official Antigravity CLI owns it. "
    "Run `agy login` in a terminal to sign in, then use the provider."
)
_ACP_UNSIGNED_MARKERS = ("not logged in", "sign in", "sign-in", "login", "unauthenticated")


def antigravity_acp_auth_handler(action: str, args: Any) -> bool:
    """``hermes auth <action> antigravity-acp``: point at the CLI's own sign-in.

    No Hermes credential is involved, so no credential-pool row is created. ``refresh`` is
    left to the core (there is nothing to rotate).
    """
    if action not in ("add", "status", "logout"):
        return False
    print(ACP_SIGNIN_HINT)
    if action == "logout":
        print("Nothing to sign out of on the Hermes side: run `agy` to manage its own session.")
    return True


if ACPClient is not None:

    def _utf8_len(text: str) -> int:
        return len(text.encode("utf-8", errors="replace"))

    def _slice_middle_bytes(text: str, max_bytes: int, label: str = "content") -> str:
        """Keep head + tail of ``text`` within ``max_bytes`` UTF-8 bytes."""
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= max_bytes:
            return text
        if max_bytes <= 0:
            return ""
        marker_probe = (
            f"\n[... omitted {len(raw)} bytes of {label} to stay within "
            "Antigravity ACP's 192 KB per-turn limit ...]\n"
        )
        marker_budget = len(marker_probe.encode("utf-8"))
        if max_bytes <= marker_budget + 32:
            # Tiny budget: keep the tail because the newest instruction lives at the end.
            return raw[-max_bytes:].decode("utf-8", errors="ignore")
        keep = max_bytes - marker_budget
        head_n = int(keep * 0.45)
        tail_n = keep - head_n
        head = raw[:head_n].decode("utf-8", errors="ignore")
        tail = raw[-tail_n:].decode("utf-8", errors="ignore") if tail_n > 0 else ""
        omitted = max(1, len(raw) - len(head.encode("utf-8")) - len(tail.encode("utf-8")))
        marker = (
            f"\n[... omitted {omitted} bytes of {label} to stay within "
            "Antigravity ACP's 192 KB per-turn limit ...]\n"
        )
        result = f"{head}{marker}{tail}"
        if _utf8_len(result) > max_bytes:
            result = result.encode("utf-8")[-max_bytes:].decode("utf-8", errors="ignore")
        return result

    def _serialize_tool_call(tool_call: Any) -> str | None:
        if isinstance(tool_call, dict):
            fn = tool_call.get("function")
            tc_id = tool_call.get("id") or ""
            tc_type = tool_call.get("type") or "function"
            name = fn.get("name") if isinstance(fn, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else "{}"
        else:
            fn = getattr(tool_call, "function", None)
            tc_id = getattr(tool_call, "id", "") or ""
            tc_type = getattr(tool_call, "type", "function") or "function"
            name = getattr(fn, "name", None) if fn is not None else None
            args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        if not isinstance(name, str) or not name.strip():
            return None
        if args is None:
            args = "{}"
        elif not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        payload = {
            "id": str(tc_id),
            "type": str(tc_type),
            "function": {"name": name.strip(), "arguments": args},
        }
        return f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>"

    def _render_transcript_message(message: dict[str, Any]) -> tuple[str, str]:
        role = str(message.get("role") or "unknown").strip().lower()
        body_parts: list[str] = []
        rendered_content = _render_message_content(message.get("content"))
        if rendered_content:
            body_parts.append(rendered_content)
        if role == "assistant":
            for tc in message.get("tool_calls") or ():
                if rendered_tc := _serialize_tool_call(tc):
                    body_parts.append(rendered_tc)
        body = "\n".join(body_parts).strip()
        if not body:
            return role, ""
        if role == "tool":
            meta_bits: list[str] = []
            if tool_name := str(message.get("name") or "").strip():
                meta_bits.append(tool_name)
            if call_id := str(message.get("tool_call_id") or "").strip():
                meta_bits.append(f"id={call_id}")
            header = f"Tool ({', '.join(meta_bits)})" if meta_bits else "Tool"
            return role, f"{header}:\n{body}"
        return role, f"{_ROLE_LABELS.get(role, 'Context')}:\n{body}"

    def _split_system_and_conversation(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> tuple[list[str], str, list[tuple[str, str, str]]]:
        """Split prompt preamble/tools/system messages from the conversation transcript."""
        system_sections: list[str] = [
            *_PROMPT_PREAMBLE,
            *_render_tool_bridge_sections(tools, tool_choice),
        ]
        conversation: list[tuple[str, str, str]] = []
        for message in (m for m in messages if isinstance(m, dict)):
            role, rendered = _render_transcript_message(message)
            if not rendered:
                continue
            if role in ("system", "developer"):
                system_sections.append(rendered)
            else:
                digest = hashlib.sha256(
                    f"{role}\0{rendered}".encode("utf-8", errors="replace")
                ).hexdigest()
                conversation.append((role, rendered, digest))
        cleaned_system = [s.strip() for s in system_sections if s and s.strip()]
        return cleaned_system, "\n\n".join(cleaned_system), conversation

    def _assemble_prompt(
        prefix_sections: list[str],
        transcript_blocks: list[str],
        suffix: str,
        *,
        transcript_header: str = "Conversation transcript:\n\n",
    ) -> str:
        sections: list[str] = [*prefix_sections]
        if transcript_blocks:
            sections.append(transcript_header + "\n\n".join(transcript_blocks))
        if suffix:
            sections.append(suffix)
        return "\n\n".join(s.strip() for s in sections if s and s.strip())

    def _trim_tool_block(block: str, target_bytes: int) -> str:
        header, sep, body = block.partition("\n")
        if not sep:
            return _slice_middle_bytes(block, target_bytes, "earlier tool output")
        body_budget = max(256, target_bytes - _utf8_len(header) - 1)
        return f"{header}\n{_slice_middle_bytes(body, body_budget, 'earlier tool output')}"

    def _fit_prompt_to_budget(
        entries: list[tuple[str, str, str]],
        *,
        prefix_sections: list[str],
        suffix: str,
        max_bytes: int = _MAX_USER_PROMPT_BYTES,
        transcript_header: str = "Conversation transcript:\n\n",
    ) -> str:
        """Keep the prompt under ``max_bytes`` UTF-8 bytes without losing the newest turn."""
        blocks = [text for _, text, _ in entries]
        full = _assemble_prompt(prefix_sections, blocks, suffix, transcript_header=transcript_header)
        if _utf8_len(full) <= max_bytes:
            return full

        # Pass 1a: shrink bulky older tool outputs while leaving recent turns intact.
        protected_start = max(0, len(entries) - _KEEP_RECENT_UNTRIMMED_MESSAGES)
        trimmed_blocks: list[str] = []
        for idx, (role, text, _) in enumerate(entries):
            if idx < protected_start and role == "tool" and _utf8_len(text) > _OLD_TOOL_TRIM_THRESHOLD_BYTES:
                trimmed_blocks.append(_trim_tool_block(text, _OLD_TOOL_TRIM_TARGET_BYTES))
            else:
                trimmed_blocks.append(text)
        pass1 = _assemble_prompt(
            prefix_sections, trimmed_blocks, suffix, transcript_header=transcript_header
        )
        if _utf8_len(pass1) <= max_bytes:
            return pass1

        # Pass 1b: if still over budget, trim oversized recent tool outputs (keeping head + tail)
        # rather than letting a single massive tool dump evict surrounding turns in Pass 2.
        for idx in range(protected_start, len(entries)):
            role, _, _ = entries[idx]
            if role == "tool" and _utf8_len(trimmed_blocks[idx]) > 16_000:
                trimmed_blocks[idx] = _trim_tool_block(trimmed_blocks[idx], 16_000)
        pass1b = _assemble_prompt(
            prefix_sections, trimmed_blocks, suffix, transcript_header=transcript_header
        )
        if _utf8_len(pass1b) <= max_bytes:
            return pass1b

        # Pass 2: reserve at least half the budget for the tail (latest user prompt & recent
        # tool loop), keep as many newest messages as fit, and elide the middle cleanly.
        bounded_prefix = list(prefix_sections)
        prefix_text = "\n\n".join(s.strip() for s in bounded_prefix if s and s.strip())
        max_prefix_bytes = max(0, max_bytes // 2 - _utf8_len(suffix) - 512)
        if _utf8_len(prefix_text) > max_prefix_bytes:
            bounded_prefix = [_slice_middle_bytes(prefix_text, max_prefix_bytes, "system prompt")]

        overhead = _utf8_len(
            _assemble_prompt(bounded_prefix, [], suffix, transcript_header=transcript_header)
        ) + _utf8_len(transcript_header) + 220
        avail = max(1024, max_bytes - overhead)

        tail_indices: list[int] = []
        used = 0
        for idx in range(len(trimmed_blocks) - 1, -1, -1):
            block = trimmed_blocks[idx]
            cost = _utf8_len(block) + (2 if tail_indices else 0)
            if tail_indices and used + cost > avail:
                break
            if not tail_indices and cost > avail:
                trimmed_blocks[idx] = _slice_middle_bytes(block, avail, "latest message")
                tail_indices.append(idx)
                used = _utf8_len(trimmed_blocks[idx])
                break
            tail_indices.append(idx)
            used += cost
        tail_indices.reverse()

        kept_head: list[str] = []
        first_tail = tail_indices[0] if tail_indices else len(trimmed_blocks)
        drop_start = 0
        if first_tail > 1:
            head_block = trimmed_blocks[0]
            remaining = avail - used - 4
            if _utf8_len(head_block) <= remaining:
                kept_head.append(head_block)
                drop_start = 1
            elif remaining >= 4_096:
                kept_head.append(_slice_middle_bytes(head_block, remaining // 2, "opening context"))
                drop_start = 1

        dropped_slice = trimmed_blocks[drop_start:first_tail]
        final_blocks: list[str] = [*kept_head]
        if dropped_slice:
            dropped_bytes = sum(_utf8_len(b) for b in dropped_slice)
            final_blocks.append(
                f"[... {len(dropped_slice)} earlier messages (~{dropped_bytes} bytes) omitted "
                "to stay within Antigravity ACP's 192 KB per-turn input limit ...]"
            )
        final_blocks.extend(trimmed_blocks[i] for i in tail_indices)
        result = _assemble_prompt(
            bounded_prefix, final_blocks, suffix, transcript_header=transcript_header
        )
        if _utf8_len(result) > max_bytes:
            result = _slice_middle_bytes(result, max_bytes, "prompt")
        return result

    def _extract_usage(
        prompt_result: Any, usage_updates: list[dict[str, Any]]
    ) -> SimpleNamespace:
        usage_dict: dict[str, Any] = {}
        if isinstance(prompt_result, dict) and isinstance(prompt_result.get("usage"), dict):
            usage_dict = prompt_result["usage"]
        else:
            for update in reversed(usage_updates):
                meta = update.get("_meta")
                ag = meta.get("antigravity") if isinstance(meta, dict) else None
                turn_usage = ag.get("turnUsage") if isinstance(ag, dict) else None
                if isinstance(turn_usage, dict):
                    usage_dict = turn_usage
                    break
        uncached_in = int(usage_dict.get("inputTokens") or 0)
        cached_in = int(usage_dict.get("cachedReadTokens") or 0)
        prompt_tokens = uncached_in + cached_in
        completion_tokens = int(usage_dict.get("outputTokens") or 0)
        total_tokens = int(usage_dict.get("totalTokens") or (prompt_tokens + completion_tokens))
        return SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_in),
        )

    class _LiveACPSession:
        """One live ``agy acp`` child process plus its JSON-RPC pump threads."""

        def __init__(self, proc: subprocess.Popen[str]) -> None:
            self.proc = proc
            self.stdin = cast(IO[str], proc.stdin)
            self.inbox: queue.Queue[dict[str, Any]] = queue.Queue()
            self.stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
            self.request_ids = iter(range(1, 1 << 62))
            self.session_id = ""
            self.supports_system_append = False
            self.supports_session_reuse = False
            self.committed_hashes: list[str] = []
            self.last_used = time.monotonic()

            def _decode(line: str) -> dict[str, Any]:
                try:
                    return json.loads(line)
                except Exception:
                    return {"raw": line.rstrip("\n")}

            def _pump(stream: Any, sink: Any) -> None:
                for line in stream or ():
                    sink(line)

            self.stdout_pump = threading.Thread(
                target=_pump, args=(proc.stdout, lambda line: self.inbox.put(_decode(line))),
                daemon=True,
            )
            self.stdout_pump.start()
            self.stderr_pump = threading.Thread(
                target=_pump,
                args=(proc.stderr, lambda line: self.stderr_tail.append(line.rstrip("\n"))),
                daemon=True,
            )
            self.stderr_pump.start()

        def is_alive(self) -> bool:
            return self.proc.poll() is None

        def close(self) -> None:
            ACPClient._terminate_process(self.proc)

        def request(
            self,
            client: AntigravityACPClient,
            method: str,
            params: dict[str, Any],
            *,
            deadline: float,
            text_parts: list[str] | None = None,
            reasoning_parts: list[str] | None = None,
            usage_updates: list[dict[str, Any]] | None = None,
            allow_file_requests: bool = True,
        ) -> Any:
            request_id = next(self.request_ids)
            _send_line(
                self.proc, self.stdin,
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
            )
            exit_deadline = None
            while time.monotonic() < min(deadline, exit_deadline or deadline):
                if exit_deadline is None and self.proc.poll() is not None:
                    exit_deadline = time.monotonic() + 1.0
                try:
                    msg = self.inbox.get(timeout=0.1)
                except queue.Empty:
                    if exit_deadline is not None and not self.stdout_pump.is_alive() and self.inbox.empty():
                        break
                    continue
                if usage_updates is not None and msg.get("method") == "session/update":
                    update = (msg.get("params") or {}).get("update") or {}
                    if isinstance(update, dict) and update.get("sessionUpdate") == "usage_update":
                        usage_updates.append(update)
                if client._handle_server_message(
                    msg, process=self.proc, cwd=client._acp_cwd, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
                ) or msg.get("id") != request_id:
                    continue
                if "error" in msg:
                    raise RuntimeError(client._request_error(method, msg.get("error") or {}))
                return msg.get("result")
            if self.proc.poll() is not None:
                self.stderr_pump.join(timeout=1.0)
                stderr_text = "\n".join(self.stderr_tail).strip()
                if (vendor_error := client.early_exit_error(stderr_text)) is not None:
                    raise RuntimeError(vendor_error)
                raise RuntimeError(
                    f"{client.label} process exited early: {stderr_text or f'exit code {self.proc.returncode}'}"
                )
            raise TimeoutError(f"Timed out waiting for {client.label} response to {method}.")

    class _ACPSessionPool:
        """Small LRU pool of idle Antigravity ACP sessions for multi-turn delta reuse."""

        def __init__(
            self,
            *,
            max_idle: int = _SESSION_POOL_MAX_IDLE,
            idle_ttl: float = _SESSION_POOL_IDLE_TTL_SECONDS,
        ) -> None:
            self._lock = threading.Lock()
            self._entries: list[tuple[tuple[Any, ...], _LiveACPSession]] = []
            self._max_idle = max_idle
            self._idle_ttl = idle_ttl

        def _reap_locked(self, now: float) -> list[_LiveACPSession]:
            kept: list[tuple[tuple[Any, ...], _LiveACPSession]] = []
            dead: list[_LiveACPSession] = []
            for key, sess in self._entries:
                if not sess.is_alive() or (now - sess.last_used) > self._idle_ttl:
                    dead.append(sess)
                else:
                    kept.append((key, sess))
            self._entries = kept
            return dead

        def checkout(
            self, key: tuple[Any, ...], conversation: list[tuple[str, str, str]]
        ) -> tuple[_LiveACPSession | None, int]:
            now = time.monotonic()
            picked: _LiveACPSession | None = None
            delta_start = 0
            with self._lock:
                to_close = self._reap_locked(now)
                for idx in range(len(self._entries) - 1, -1, -1):
                    entry_key, sess = self._entries[idx]
                    if entry_key != key:
                        continue
                    sent_count = len(sess.committed_hashes)
                    if (
                        sent_count > 0
                        and len(conversation) > sent_count + 1
                        and conversation[sent_count][0] == "assistant"
                        and [c[2] for c in conversation[:sent_count]] == sess.committed_hashes
                    ):
                        picked = sess
                        delta_start = sent_count + 1
                        self._entries.pop(idx)
                        break
            for sess in to_close:
                sess.close()
            return picked, delta_start

        def checkin(self, key: tuple[Any, ...], sess: _LiveACPSession) -> None:
            if not sess.supports_session_reuse or not sess.is_alive():
                sess.close()
                return
            now = time.monotonic()
            sess.last_used = now
            with self._lock:
                to_close = self._reap_locked(now)
                self._entries.append((key, sess))
                while len(self._entries) > self._max_idle:
                    _, evicted = self._entries.pop(0)
                    to_close.append(evicted)
            for dead in to_close:
                dead.close()

        def close_all(self) -> None:
            with self._lock:
                entries, self._entries = self._entries, []
            for _, sess in entries:
                sess.close()

    _SESSION_POOL = _ACPSessionPool()
    atexit.register(_SESSION_POOL.close_all)

    class AntigravityACPClient(ACPClient):
        """Hermes ACP client wired to the official Antigravity CLI (``agy acp``)."""

        default_command = "agy"
        default_args = ("acp",)
        command_env_vars = ("ANTIGRAVITY_ACP_COMMAND",)
        args_env_var = "ANTIGRAVITY_ACP_ARGS"
        marker_base_url = "acp://antigravity-acp"
        placeholder_model = "acp"
        label = "Antigravity ACP"
        missing_command_hint = (
            "Install the official Antigravity CLI (agy) or set ANTIGRAVITY_ACP_COMMAND."
        )
        auth_required_hint = ACP_SIGNIN_HINT
        unsupported_transport_hint = (
            "Point this provider at an `agy` build whose `agy acp` subcommand exists."
        )

        def model_entry_disabled(self, entry: dict[str, Any]) -> bool:
            """``_meta.disabled`` entries are unavailable to this account."""
            meta = entry.get("_meta")
            return bool(entry.get("disabled") or (isinstance(meta, dict) and meta.get("disabled")))

        def early_exit_error(self, stderr_text: str) -> str | None:
            """Name the sign-in fix when the CLI exits before answering, signed out.

            The unsigned-CLI stderr wording has not been measured yet (open question in the
            decision record); common sign-in words stand in for it.
            """
            text = (stderr_text or "").lower()
            if any(marker in text for marker in _ACP_UNSIGNED_MARKERS):
                return f"{self.label}: {self.auth_required_hint}"
            return None

        def _detach_process(self, proc: subprocess.Popen[str]) -> None:
            with self._active_process_lock:
                self._active_processes.discard(proc)
                if not self._active_processes:
                    self.is_closed = True

        def _open_live_session(
            self,
            *,
            deadline: float,
            requested_model: str,
            system_text: str,
            allow_file_requests: bool = True,
        ) -> _LiveACPSession:
            proc = self._spawn()
            sess = _LiveACPSession(proc)
            try:
                init_result = sess.request(
                    self, "initialize", _INITIALIZE_PARAMS,
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
                caps = init_result.get("agentCapabilities") if isinstance(init_result, dict) else None
                meta = caps.get("_meta") if isinstance(caps, dict) else None
                ag_meta = meta.get("antigravity") if isinstance(meta, dict) else None
                sys_cap = ag_meta.get("systemPrompt") if isinstance(ag_meta, dict) else None
                sess.supports_system_append = bool(isinstance(sys_cap, dict) and sys_cap.get("append"))
                sess.supports_session_reuse = bool(
                    isinstance(ag_meta, dict)
                    and (ag_meta.get("turnUsage") or sess.supports_system_append)
                )
                session_params: dict[str, Any] = {"cwd": self._acp_cwd, "mcpServers": []}
                if sess.supports_system_append and system_text:
                    session_params["_meta"] = {
                        "antigravity": {"systemPrompt": {"append": system_text}}
                    }
                session = sess.request(
                    self, "session/new", session_params,
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
                sess.session_id = str(session.get("sessionId") or "").strip()
                if not sess.session_id:
                    raise RuntimeError(f"{self.label} did not return a sessionId.")
                if requested_model and requested_model != self.placeholder_model:
                    try:
                        selection = _model_selection_request(
                            session, requested_model,
                            placeholder=self.placeholder_model,
                            disabled=self.model_entry_disabled,
                        )
                        if selection is not None:
                            sess.request(
                                self, selection[0], selection[1],
                                deadline=deadline, allow_file_requests=allow_file_requests,
                            )
                        else:
                            logger.warning(
                                "%s does not offer model %r; using the session default.",
                                self.label, requested_model,
                            )
                    except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
                        logger.warning(
                            "%s model selection for %r failed; continuing with the session default: %s",
                            self.label, requested_model, exc,
                        )
                return sess
            except BaseException:
                self._release_process(proc)
                raise

        def _create_chat_completion(
            self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
            timeout: float | None = None, tools: list[dict[str, Any]] | None = None,
            tool_choice: Any = None, stream: bool = False, **_: Any,
        ) -> Any:
            timeout_seconds = _effective_timeout(timeout)
            requested_model = str(model or "").strip()
            system_sections, system_text, conversation = _split_system_and_conversation(
                messages or [], tools=tools, tool_choice=tool_choice,
            )
            system_hash = hashlib.sha256(system_text.encode("utf-8", errors="replace")).hexdigest()
            pool_key = (
                self._acp_command, tuple(self._acp_args), self._acp_cwd, requested_model, system_hash,
            )
            response_text, reasoning, usage = self._run_antigravity_turn(
                pool_key=pool_key,
                requested_model=requested_model,
                system_sections=system_sections,
                system_text=system_text,
                conversation=conversation,
                timeout_seconds=timeout_seconds,
            )
            tool_calls, cleaned_text = _extract_tool_calls_from_text(response_text)
            message = SimpleNamespace(
                content=cleaned_text,
                tool_calls=tool_calls,
                reasoning=reasoning or None,
                reasoning_content=reasoning or None,
                reasoning_details=None,
            )
            completion = SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
                usage=usage,
                model=model or self.placeholder_model,
            )
            return _completion_to_stream_chunks(completion) if stream else completion

        def _run_antigravity_turn(
            self,
            *,
            pool_key: tuple[Any, ...],
            requested_model: str,
            system_sections: list[str],
            system_text: str,
            conversation: list[tuple[str, str, str]],
            timeout_seconds: float,
        ) -> tuple[str, str, SimpleNamespace]:
            deadline = time.monotonic() + timeout_seconds
            reused_sess, delta_start = _SESSION_POOL.checkout(pool_key, conversation)
            for attempt in range(2):
                sess: _LiveACPSession | None = None
                reusing = attempt == 0 and reused_sess is not None
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                usage_updates: list[dict[str, Any]] = []
                pooled = False
                try:
                    if reusing:
                        sess = reused_sess
                        assert sess is not None
                        with self._active_process_lock:
                            self._active_processes.add(sess.proc)
                            self.is_closed = False
                        entries_to_send = conversation[delta_start:]
                        prompt_text = _fit_prompt_to_budget(
                            entries_to_send,
                            prefix_sections=[],
                            suffix="Continue the conversation from the latest message or tool result.",
                            transcript_header="",
                        )
                    else:
                        sess = self._open_live_session(
                            deadline=deadline,
                            requested_model=requested_model,
                            system_text=system_text,
                        )
                        prefix = [] if sess.supports_system_append else system_sections
                        prompt_text = _fit_prompt_to_budget(
                            conversation,
                            prefix_sections=prefix,
                            suffix="Continue the conversation from the latest user request.",
                        )
                    prompt_result = sess.request(
                        self,
                        "session/prompt",
                        {"sessionId": sess.session_id, "prompt": [{"type": "text", "text": prompt_text}]},
                        deadline=deadline,
                        text_parts=text_parts,
                        reasoning_parts=reasoning_parts,
                        usage_updates=usage_updates,
                    )
                    if sess.supports_session_reuse and sess.is_alive() and not self.is_closed:
                        sess.committed_hashes = [c[2] for c in conversation]
                        self._detach_process(sess.proc)
                        _SESSION_POOL.checkin(pool_key, sess)
                        pooled = True
                    return (
                        "".join(text_parts),
                        "".join(reasoning_parts),
                        _extract_usage(prompt_result, usage_updates),
                    )
                except (RuntimeError, OSError) as exc:
                    closed_by_caller = self.is_closed
                    if sess is not None and not pooled:
                        self._release_process(sess.proc)
                        sess = None
                    if reusing and not text_parts and not reasoning_parts and not closed_by_caller:
                        logger.warning(
                            "%s pooled session failed before output; retrying on a fresh session: %s",
                            self.label, exc,
                        )
                        reused_sess = None
                        continue
                    raise
                except BaseException:
                    if sess is not None and not pooled:
                        self._release_process(sess.proc)
                        sess = None
                    raise
                finally:
                    if sess is not None and not pooled:
                        self._release_process(sess.proc)
            raise RuntimeError(f"{self.label} failed after retrying a stale session.")

    class NamedAccountClient(AntigravityACPClient):
        """Keep the CLI out of the shared OS login. Hermes has no per-client env hook."""

        def _spawn(self) -> subprocess.Popen[str]:
            from agent.acp_client import _build_subprocess_env
            from hermes_cli._subprocess_compat import windows_hide_flags

            env = _build_subprocess_env()
            for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
                        "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_QUOTA_PROJECT",
                        "GOOGLE_GENAI_USE_VERTEXAI", "AGY_ACP_CCPA_PROJECT", "AGY_ACP_ENABLE_OAUTH"):
                env.pop(key, None)
            env.update(GEMINI_HOME=self._acp_args[2], AGY_CLI_FORCE_FILE_TOKEN_STORAGE="1",
                       AGY_ACP_FORCE_FILE_STORAGE="1", AGY_CLI_DISABLE_AUTO_UPDATE="true")
            proc = subprocess.Popen(
                [self._acp_command, *self._acp_args], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", bufsize=1, cwd=self._acp_cwd, env=env,
                creationflags=windows_hide_flags(),
            )
            with self._active_process_lock:
                self._active_processes.add(proc)
                self.is_closed = False
            return proc

    class AntigravityACPProfile(ProviderProfile):
        """Primary profile: the official Antigravity CLI over ACP (``agy acp``)."""

        def create_client(self, **client_kwargs: Any) -> Any:
            """Return the ACP client. The core passes the resolved command/args in kwargs."""
            if self.name == "antigravity-acp":
                return AntigravityACPClient(**client_kwargs)
            # Pin both runtime and discovery to this account even if Hermes
            # passes global ACP args or a cached command argument list.
            client_kwargs["acp_args"] = list(self.process_args)
            client_kwargs["base_url"] = self.base_url
            client = NamedAccountClient(**client_kwargs)
            client.label = self.display_name
            client.auth_required_hint = self.description
            return client

        def discover_models(self, **_: Any) -> list[dict[str, Any]]:
            """Live models advertised by ``session/new``.

            ``[]`` (not ``None``) on failure: ``static_models`` and ``fallback_models`` are
            deliberately empty, so a broken CLI never resurrects curated ids.
            """
            try:
                models = self.create_client().list_models()
            except Exception:
                return []
            return [{"id": model_id, "label": model_id} for model_id in models]

        def fetch_models(self, **_: Any) -> list[str] | None:
            """Live catalog for Hermes' picker (``/model`` and Desktop), via ``session/new``."""
            try:
                rows = self.discover_models()
            except Exception:
                return None
            return [row["id"] for row in rows] or None

        def setup_status(self, **_: Any) -> dict[str, Any]:
            """Whether ``agy`` is on PATH and answers an ACP session (spawns the CLI once)."""
            client = self.create_client()
            command = client._acp_command
            if shutil.which(command) is None:
                return {
                    "available": False,
                    "logged_in": False,
                    "detail": f"`{command}` was not found on PATH — install the Antigravity CLI.",
                    "login_command": None,
                }
            try:
                models = client.list_models()
            except Exception as exc:
                return {
                    "available": True,
                    "logged_in": False,
                    "detail": f"{client.auth_required_hint} ({exc})",
                    "login_command": None,
                }
            return {
                "available": True,
                "logged_in": True,
                "detail": f"Antigravity CLI signed in; {len(models)} models advertised.",
                "login_command": None,
            }

    def antigravity_acp_profile() -> AntigravityACPProfile:
        """Fresh profile instance for ``antigravity-acp`` (alias ``agy-acp``)."""
        return AntigravityACPProfile(
            name="antigravity-acp",
            aliases=("agy-acp",),
            display_name="Antigravity ACP (official CLI)",
            description="Official Antigravity CLI over ACP (agy acp): its agent loop, its model list",
            auth_type="external_process",
            api_mode="chat_completions",
            base_url="acp://antigravity-acp",
            process_command="agy",
            process_args=("acp",),
            process_command_env_vars=("ANTIGRAVITY_ACP_COMMAND",),
            process_args_env_var="ANTIGRAVITY_ACP_ARGS",
            env_vars=("ANTIGRAVITY_ACP_COMMAND", "ANTIGRAVITY_ACP_ARGS"),
            supports_health_check=False,
            supports_model_listing=False,
            static_models=(),
            fallback_models=(),
            # Legacy direct-OAuth variables, never read here; scrubbed from the ACP
            # child environment if a user still exports them from v2.
            secret_env_vars=("ANTIGRAVITY_CLIENT_ID", "ANTIGRAVITY_CLIENT_SECRET"),
            auth_handler=antigravity_acp_auth_handler,
        )

else:  # pragma: no cover - old core without agent.acp_client
    def antigravity_acp_profile():  # type: ignore[misc]
        raise RuntimeError("agent.acp_client is not available in this Hermes core")


def named_profiles(root: Path):
    """Discover opt-in CLI homes without opening any files inside them."""
    if not root.is_dir() or root.is_symlink():
        return
    for folder in sorted(root.iterdir()):
        slug = folder.name
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", slug):
            continue
        if folder.is_symlink() or not folder.is_dir() or folder.resolve() != root.resolve() / slug:
            continue
        profile = antigravity_acp_profile()
        profile.name = f"antigravity-{slug}"
        if profile.name == "antigravity-acp":
            continue
        profile.aliases = ()
        profile.display_name = f"Antigravity ACP ({slug})"
        profile.base_url = f"acp://{profile.name}"
        profile.process_args = ("acp", "--gemini-dir", str(folder.absolute()),
                                "--app-data-dir", "antigravity-acp")
        profile.process_args_env_var = ""
        profile.env_vars = profile.process_command_env_vars
        profile.description = (
            f'For {slug}, set AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1, AGY_ACP_FORCE_FILE_STORAGE=1 '
            f'and GEMINI_HOME="{folder.absolute()}" in a fresh shell, then run agy acp --gemini-dir "{folder.absolute()}" '
            '--app-data-dir antigravity-acp --login'
        )
        profile.auth_handler = _account_auth(profile.description)
        yield profile


def _account_auth(hint: str):
    def handle(action: str, args: Any) -> bool:
        if action not in ("add", "status", "logout"):
            return False
        if action == "logout":
            print("Manage sign-out in the Antigravity CLI for this profile. No login was removed.")
        else:
            print(hint)
        return True

    return handle
