"""Offline tests for the opt-in Antigravity ACP provider (``acp.py``).

No ``agy`` binary, no account, no network: every spawn goes to the fake ACP agent
in ``tests/fakes/fake_agy_acp.py`` (scripted via environment variables), and
``--dry`` paths never spawn at all.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import acp as _acp
from providers import get_provider_profile

_FAKE = Path(__file__).resolve().parent / "fakes" / "fake_agy_acp.py"

# The ACP provider only exists when the Hermes core provides `agent.acp_client` and its
# dependencies (e.g. `openai`). On a core that lacks either, the provider stays unregistered
# (by design) and the tests that need it return early; the guard test still runs.
_ACP_AVAILABLE = _acp.ACPClient is not None
if _ACP_AVAILABLE:
    from acp import ACP_SIGNIN_HINT, AntigravityACPClient, antigravity_acp_profile
    from providers import register_provider

    # Register the profile for the whole module run: the secret-env test needs the profile
    # to be in the live registry, and the auth test reads its auth_handler through the core
    # mirror.
    register_provider(antigravity_acp_profile())
else:
    ACP_SIGNIN_HINT = ""
    AntigravityACPClient = None
    antigravity_acp_profile = None


def _fake_args_value() -> str:
    """``ANTIGRAVITY_ACP_ARGS`` value that survives ``shlex.split`` on Windows too."""
    path = str(_FAKE).replace("\\", "/")
    if " " in path:
        path = shlex.quote(path)
    return f"{path} acp"


def _pid_alive(pid: int) -> bool:
    """True when the OS still has this pid. Windows needs tasklist: os.kill(pid, 0) kills."""
    if os.name == "nt":
        done = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        return str(pid) in (done.stdout or "")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _FakeAgy:
    """One isolated fake agent: its state dir, env overrides, and introspection."""

    _ENV_KEYS = (
        "FAKE_AGY_STATE", "FAKE_AGY_MODE", "FAKE_AGY_SCRIPT", "FAKE_AGY_ADVERTISE",
        "FAKE_AGY_CAPS", "ANTIGRAVITY_ACP_COMMAND", "ANTIGRAVITY_ACP_ARGS",
    )

    def __init__(self, *, script=None, advertise=None, mode=None, caps=None):
        self._tmp = tempfile.TemporaryDirectory(prefix="fake-agy-")
        self.state = Path(self._tmp.name)
        self._saved = {key: os.environ.get(key) for key in self._ENV_KEYS}
        os.environ["FAKE_AGY_STATE"] = str(self.state)
        os.environ["FAKE_AGY_MODE"] = mode or ""
        os.environ["FAKE_AGY_SCRIPT"] = json.dumps(script or [])
        os.environ["FAKE_AGY_ADVERTISE"] = json.dumps(advertise) if advertise is not None else ""
        os.environ["FAKE_AGY_CAPS"] = json.dumps(caps) if caps is not None else ""
        os.environ["ANTIGRAVITY_ACP_COMMAND"] = sys.executable
        os.environ["ANTIGRAVITY_ACP_ARGS"] = _fake_args_value()

    @property
    def command(self) -> str:
        return sys.executable

    @property
    def args(self) -> list[str]:
        return [str(_FAKE), "acp"]

    def client(self, **kwargs) -> AntigravityACPClient:
        return AntigravityACPClient(acp_command=self.command, acp_args=self.args, **kwargs)

    def stop(self) -> None:
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    # ── introspection ────────────────────────────────────────────────
    def received_frames(self) -> list[dict]:
        path = self.state / "frames.jsonl"
        if not path.is_file():
            return []
        frames = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    frames.append(json.loads(line))
                except Exception:
                    frames.append({"raw": line})
        return frames

    def last_permission_answer(self) -> str:
        path = self.state / "permission_answer.txt"
        return path.read_text(encoding="utf-8").strip() if path.is_file() else ""

    def child_env(self) -> dict:
        path = self.state / "env.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def live_children(self) -> list[int]:
        pids = self.state / "pids"
        if not pids.is_dir():
            return []
        alive = []
        for entry in pids.iterdir():
            try:
                pid = int(entry.name)
            except ValueError:
                continue
            if _pid_alive(pid):
                alive.append(pid)
        return alive


def _load_repo_package(name: str):
    """Import the repo ``__init__.py`` as a package (relative imports resolved)."""
    repo = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        name, repo / "__init__.py", submodule_search_locations=[str(repo)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
        for key in [k for k in sys.modules if k.startswith(f"{name}.")]:
            sys.modules.pop(key, None)
    return mod


# ── Task 3: guarded registration ──────────────────────────────────────
def test_no_provider_registers_when_core_lacks_acp_client():
    """On a core without ``agent.acp_client`` the package registers nothing."""
    saved = sys.modules.get("agent.acp_client", "absent")
    sys.modules["agent.acp_client"] = None  # type: ignore[assignment]  # import raises ImportError
    try:
        mod = _load_repo_package("acp_guard_probe")
    finally:
        if saved == "absent":
            sys.modules.pop("agent.acp_client", None)
        else:
            sys.modules["agent.acp_client"] = saved
    assert getattr(mod, "antigravity", None) is None, "direct provider must be gone"
    assert getattr(mod, "antigravity_acp", None) is None, "ACP provider must not register on old cores"


def test_acp_provider_id_resolves_after_normal_registration():
    assert _ACP_AVAILABLE, "Hermes core test environment must provide agent.acp_client"
    acp_profile = get_provider_profile("antigravity-acp")
    assert acp_profile is not None
    assert acp_profile.name == "antigravity-acp"
    assert "agy-acp" in acp_profile.aliases
    assert get_provider_profile("agy-acp") is acp_profile


def test_create_client_accepts_client_kwargs():
    if not _ACP_AVAILABLE:
        return
    client = antigravity_acp_profile().create_client(acp_command="/opt/fake/agy", acp_args=["acp"])
    assert isinstance(client, AntigravityACPClient)
    assert client._acp_command == "/opt/fake/agy"
    assert client._acp_args == ["acp"]


# ── Task 4: model catalogue through discover_models ───────────────────
def test_discover_models_returns_acp_ids_without_placeholder():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(advertise=[
        {"modelId": "gemini-3.8-flash-tiered"},
        {"modelId": "claude-opus-5-5-disabled", "_meta": {"disabled": True}},
    ])
    try:
        rows = antigravity_acp_profile().discover_models()
    finally:
        fake.stop()
    assert [row["id"] for row in rows] == ["gemini-3.8-flash-tiered"]
    assert "acp" not in {row["id"] for row in rows}


def test_fetch_models_returns_acp_ids_for_picker():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(advertise=[
        {"modelId": "gemini-3.8-flash-tiered"},
        {"modelId": "claude-opus-5-5-disabled", "_meta": {"disabled": True}},
    ])
    try:
        assert antigravity_acp_profile().fetch_models() == ["gemini-3.8-flash-tiered"]
    finally:
        fake.stop()


def test_fetch_models_is_wired_into_hermes_picker():
    if not _ACP_AVAILABLE:
        return
    from hermes_cli.models import provider_model_ids

    fake = _FakeAgy(advertise=[
        {"modelId": "gemini-3.8-flash-tiered"},
        {"modelId": "claude-opus-5-5-disabled", "_meta": {"disabled": True}},
    ])
    try:
        assert provider_model_ids("antigravity-acp", force_refresh=True) == [
            "gemini-3.8-flash-tiered"
        ]
    finally:
        fake.stop()


def test_static_and_fallback_models_are_empty():
    if not _ACP_AVAILABLE:
        return
    profile = antigravity_acp_profile()
    assert tuple(profile.static_models) == ()
    assert tuple(profile.fallback_models) == ()
    assert profile.supports_model_listing is False


# ── Task 5: turn lifecycle ────────────────────────────────────────────
def test_hang_raises_timeout_and_reaps_child():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[{"op": "hang"}])
    client = fake.client()
    try:
        try:
            client.chat.completions.create(
                model="fake-model-a",
                messages=[{"role": "user", "content": "hi"}],
                timeout=0.5,
            )
        except TimeoutError:
            pass
        else:
            raise AssertionError("expected TimeoutError")
        assert client._active_processes == set()
        assert fake.live_children() == []
    finally:
        fake.stop()


def test_close_interrupts_a_live_session():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[{"op": "hang"}])
    client = fake.client()
    outcome: dict = {}

    def run() -> None:
        try:
            client.chat.completions.create(
                model="fake-model-a",
                messages=[{"role": "user", "content": "hi"}],
                timeout=30,
            )
        except BaseException as exc:  # close() must unblock the turn
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not fake.live_children():
            time.sleep(0.02)
        assert fake.live_children(), "fake child never started"
        client.close()
        thread.join(timeout=20)
        assert not thread.is_alive(), "close() did not unblock the live session"
        assert fake.live_children() == [], "child survived close()"
        assert "error" in outcome
    finally:
        fake.stop()


def test_normal_turn_returns_reply():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[
        {"op": "chunk", "text": "hel"},
        {"op": "chunk", "text": "lo"},
        {"op": "result", "stopReason": "end_turn"},
    ])
    client = fake.client()
    try:
        response = client.chat.completions.create(
            model="fake-model-a",
            messages=[{"role": "user", "content": "hi"}],
            timeout=15,
        )
    finally:
        fake.stop()
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].finish_reason == "stop"


def test_hermes_tool_bridge_round_trip():
    """The core's text bridge turns `<tool_call>` output into Hermes tool_calls."""
    if not _ACP_AVAILABLE:
        return
    arguments = json.dumps({"path": "/tmp/relay-test.txt", "content": "OK"})
    payload = {
        "id": "call_bridge_1",
        "type": "function",
        "function": {"name": "write_file", "arguments": arguments},
    }
    reply_text = (
        "before"
        f"<tool_call>{json.dumps(payload)}</tool_call>"
        "after"
    )
    fake = _FakeAgy(script=[
        {"op": "chunk", "text": reply_text},
        {"op": "result", "stopReason": "end_turn"},
    ])
    client = fake.client()
    tools = [{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }]
    try:
        response = client.chat.completions.create(
            model="fake-model-a",
            messages=[{"role": "user", "content": "create /tmp/relay-test.txt"}],
            tools=tools,
            timeout=15,
        )
        frames = fake.received_frames()
    finally:
        fake.stop()

    message = response.choices[0].message
    assert response.choices[0].finish_reason == "tool_calls"
    assert len(message.tool_calls) == 1
    call = message.tool_calls[0]
    assert call.function.name == "write_file"
    assert json.loads(call.function.arguments) == {
        "path": "/tmp/relay-test.txt",
        "content": "OK",
    }
    assert "before" in (message.content or "")
    assert "after" in (message.content or "")
    prompts = [frame for frame in frames if frame.get("method") == "session/prompt"]
    assert prompts, "no session/prompt reached the fake agy"
    assert "write_file" in json.dumps(prompts[-1])


# ── Task 6: env hygiene + auth surface ────────────────────────────────
def test_agy_child_env_excludes_plugin_secrets():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[{"op": "chunk", "text": "ok"}, {"op": "result"}])
    saved = {}
    for key, value in (
        ("ANTIGRAVITY_CLIENT_SECRET", "secret-marker-value-123456"),
        ("ANTIGRAVITY_ACP_PROBE", "1"),
    ):
        saved[key] = os.environ.get(key)
        os.environ[key] = value
    client = fake.client()
    try:
        client.chat.completions.create(
            model="fake-model-a",
            messages=[{"role": "user", "content": "hi"}],
            timeout=15,
        )
        env = fake.child_env()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        fake.stop()
    assert env, "child env was not recorded"
    assert "ANTIGRAVITY_CLIENT_SECRET" not in env
    assert env.get("ANTIGRAVITY_ACP_PROBE") == "1"


def test_auth_add_antigravity_acp_explains_signin_without_pool_row():
    if not _ACP_AVAILABLE:
        return
    from agent.credential_pool import load_pool
    import hermes_cli.auth as core_auth
    import hermes_cli.auth_commands as auth_commands

    sync = getattr(core_auth, "sync_plugin_provider_registry", None)
    if callable(sync):
        sync()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        auth_commands.auth_add_command(argparse.Namespace(provider="antigravity-acp"))
    output = buffer.getvalue()
    assert "agy" in output
    assert "ships no auth_handler" not in output
    assert load_pool("antigravity-acp").entries() == []


def test_setup_status_reports_missing_command():
    if not _ACP_AVAILABLE:
        return
    saved = os.environ.get("ANTIGRAVITY_ACP_COMMAND")
    os.environ["ANTIGRAVITY_ACP_COMMAND"] = "/nonexistent/agy-xyz"
    try:
        status = antigravity_acp_profile().setup_status()
    finally:
        if saved is None:
            os.environ.pop("ANTIGRAVITY_ACP_COMMAND", None)
        else:
            os.environ["ANTIGRAVITY_ACP_COMMAND"] = saved
    assert status["available"] is False
    assert status["logged_in"] is False
    assert status["login_command"] is None


def test_setup_status_reports_signed_in_cli():
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[{"op": "result"}])
    try:
        status = antigravity_acp_profile().setup_status()
    finally:
        fake.stop()
    assert status["available"] is True
    assert status["logged_in"] is True
    assert status["detail"].startswith("Antigravity CLI signed in")


def test_early_exit_error_maps_signed_out_stderr():
    if not _ACP_AVAILABLE:
        return
    client = AntigravityACPClient(acp_command="agy", acp_args=["acp"])
    assert ACP_SIGNIN_HINT in (client.early_exit_error("Error: not logged in") or "")
    assert client.early_exit_error("segfault: core dumped") is None


def test_prompt_budget_preserves_latest_user_turn_and_tool_metadata():
    """Oversized history trims older tool dumps / middle turns, never the latest user turn."""
    if not _ACP_AVAILABLE:
        return
    messages = [
        {"role": "system", "content": "SYS_PROMPT_MARKER"},
        {"role": "user", "content": "OPENING_GOAL_MARKER"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_old_1",
                "type": "function",
                "function": {"name": "execute_code", "arguments": "{\"cmd\": \"hermes --help\"}"},
            }],
        },
        {
            "role": "tool",
            "name": "execute_code",
            "tool_call_id": "call_old_1",
            "content": "BIG_TOOL_HEAD\n" + ("X" * 240_000) + "\nBIG_TOOL_TAIL",
        },
        {"role": "assistant", "content": "Middle summary"},
        {"role": "user", "content": "LATEST_USER_QUESTION_MARKER"},
    ]
    system_sections, system_text, conversation = _acp._split_system_and_conversation(messages)
    assert "SYS_PROMPT_MARKER" in system_text
    assert any("call_old_1" in text and "execute_code" in text for _, text, _, _ in conversation)
    assert any("Tool (execute_code, id=call_old_1):" in text for _, text, _, _ in conversation)

    prompt = _acp._fit_prompt_to_budget(
        conversation,
        prefix_sections=[],
        suffix="Continue the conversation from the latest user request.",
    )
    assert len(prompt.encode("utf-8")) <= _acp._MAX_USER_PROMPT_BYTES
    assert "OPENING_GOAL_MARKER" in prompt
    assert "LATEST_USER_QUESTION_MARKER" in prompt
    assert "BIG_TOOL_HEAD" in prompt and "BIG_TOOL_TAIL" in prompt
    assert "omitted" in prompt


def test_prompt_budget_elides_middle_turns_when_non_tool_history_exceeds_cap():
    if not _ACP_AVAILABLE:
        return
    messages = [{"role": "user", "content": "FIRST_GOAL_SENTINEL"}]
    for idx in range(20):
        messages.append({"role": "assistant", "content": f"TURN_{idx}_" + ("M" * 15_000)})
        messages.append({"role": "user", "content": f"FOLLOWUP_{idx}"})
    messages.append({"role": "user", "content": "FINAL_ACTIVE_REQUEST_SENTINEL"})
    _, _, conversation = _acp._split_system_and_conversation(messages)
    prompt = _acp._fit_prompt_to_budget(
        conversation,
        prefix_sections=[],
        suffix="Continue the conversation from the latest user request.",
    )
    assert len(prompt.encode("utf-8")) <= _acp._MAX_USER_PROMPT_BYTES
    assert "FINAL_ACTIVE_REQUEST_SENTINEL" in prompt
    assert "earlier messages" in prompt


def test_antigravity_capabilities_reuse_session_report_usage_and_avoid_agent_script():
    """Real agy acp capabilities reuse sessions, report usage, and avoid systemPrompt.append."""
    if not _ACP_AVAILABLE:
        return
    caps = {
        "_meta": {
            "antigravity": {
                "systemPrompt": {"append": True},
                "turnUsage": True,
            }
        }
    }
    fake = _FakeAgy(
        caps=caps,
        script=[
            {"op": "chunk", "text": "FIRST_REPLY"},
            {
                "op": "result",
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 1200,
                    "cachedReadTokens": 800,
                    "outputTokens": 45,
                    "totalTokens": 2045,
                },
            },
        ],
    )
    tools = [{
        "type": "function",
        "function": {"name": "write_file", "description": "Write", "parameters": {"type": "object"}},
    }]
    try:
        # Turn 1 (fresh client instance, like Hermes per-request client lifecycle)
        c1 = fake.client()
        r1 = c1.chat.completions.create(
            model="fake-model-a",
            messages=[
                {"role": "system", "content": "HERMES_SYSTEM_PROMPT"},
                {"role": "user", "content": "TURN_ONE_UNIQUE"},
            ],
            tools=tools,
            timeout=15,
        )
        c1.close()
        assert r1.choices[0].message.content == "FIRST_REPLY"
        assert r1.usage.prompt_tokens == 2000
        assert r1.usage.completion_tokens == 45
        assert r1.usage.total_tokens == 2045
        assert r1.usage.prompt_tokens_details.cached_tokens == 800

        # Turn 2 on a brand new client instance must reuse the pooled ACP session and send only the delta!
        c2 = fake.client()
        r2 = c2.chat.completions.create(
            model="fake-model-a",
            messages=[
                {"role": "system", "content": "HERMES_SYSTEM_PROMPT"},
                {"role": "user", "content": "TURN_ONE_UNIQUE"},
                {"role": "assistant", "content": "FIRST_REPLY"},
                {"role": "user", "content": "TURN_TWO_DELTA"},
            ],
            tools=tools,
            timeout=15,
        )
        c2.close()
        assert r2.choices[0].message.content == "FIRST_REPLY"

        frames = fake.received_frames()
        session_news = [f for f in frames if f.get("method") == "session/new"]
        prompts = [f for f in frames if f.get("method") == "session/prompt"]
        assert len(session_news) == 1, f"expected 1 reused session/new, got {len(session_news)}"
        assert "_meta" not in session_news[0]["params"], "must not set systemPrompt.append (triggers 429)"
        assert len(prompts) == 2
        prompt1_text = prompts[0]["params"]["prompt"][0]["text"]
        prompt2_text = prompts[1]["params"]["prompt"][0]["text"]
        assert "HERMES_SYSTEM_PROMPT" in prompt1_text
        assert "write_file" in prompt1_text
        assert "TURN_ONE_UNIQUE" in prompt1_text
        assert "TURN_TWO_DELTA" in prompt2_text
        assert "HERMES_SYSTEM_PROMPT" not in prompt2_text
        assert "TURN_ONE_UNIQUE" not in prompt2_text
    finally:
        _acp._SESSION_POOL.close_all()
        assert fake.live_children() == []
        fake.stop()


def test_zero_usage_error_turn_raises_and_is_not_pooled():
    """An agy acp 429/error banner with zero usage must raise RuntimeError and reap the child."""
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(
        caps={"_meta": {"antigravity": {"turnUsage": True}}},
        script=[
            {"op": "chunk", "text": "\u26a0\ufe0f RESOURCE_EXHAUSTED (code 429): Resource has been exhausted."},
            {"op": "result", "stopReason": "end_turn"},
        ],
    )
    try:
        c = fake.client()
        try:
            c.chat.completions.create(
                model="fake-model-a",
                messages=[{"role": "user", "content": "hi"}],
                timeout=15,
            )
        except RuntimeError as exc:
            assert "RESOURCE_EXHAUSTED" in str(exc) and "429" in str(exc)
        else:
            raise AssertionError("expected RuntimeError for zero-usage 429 banner")
        c.close()
        assert fake.live_children() == []
    finally:
        _acp._SESSION_POOL.close_all()
        fake.stop()


def test_cancel_interrupts_live_session():
    """Hermes cross-thread abort calls client.cancel() to stop non-HTTP providers."""
    if not _ACP_AVAILABLE:
        return
    fake = _FakeAgy(script=[{"op": "hang"}])
    client = fake.client()
    outcome: dict = {}

    def run() -> None:
        try:
            client.chat.completions.create(
                model="fake-model-a",
                messages=[{"role": "user", "content": "hi"}],
                timeout=30,
            )
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not fake.live_children():
            time.sleep(0.02)
        assert fake.live_children(), "fake child never started"
        client.cancel()
        thread.join(timeout=20)
        assert not thread.is_alive(), "cancel() did not unblock the live session"
        assert fake.live_children() == [], "child survived cancel()"
        assert "error" in outcome
    finally:
        _acp._SESSION_POOL.close_all()
        fake.stop()


def test_reasoning_effort_and_images_forwarded_over_acp():
    """reasoning_effort maps to ACP thought_level and data-URI images forward as ACP image blocks."""
    if not _ACP_AVAILABLE:
        return
    profile = antigravity_acp_profile()
    assert profile.supports_vision is True
    assert profile.build_api_kwargs_extras(reasoning_config={"effort": "medium"}) == (
        {}, {"reasoning_effort": "medium"}
    )
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": False}) == (
        {}, {"reasoning_effort": "low"}
    )

    sample_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    fake = _FakeAgy(
        caps={"promptCapabilities": {"image": True}},
        script=[{"op": "chunk", "text": "red"}, {"op": "result", "stopReason": "end_turn"}],
    )
    try:
        c = fake.client()
        r = c.chat.completions.create(
            model="fake-model-a",
            reasoning_effort="med",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{sample_b64}"}},
                ],
            }],
            timeout=15,
        )
        c.close()
        assert r.choices[0].message.content == "red"
        frames = fake.received_frames()
        cfg_sets = [f for f in frames if f.get("method") == "session/set_config_option"]
        assert any(
            f["params"].get("configId") == "thought_level" and f["params"].get("value") == "medium"
            for f in cfg_sets
        ), f"thought_level not set: {cfg_sets}"
        prompts = [f for f in frames if f.get("method") == "session/prompt"]
        blocks = prompts[-1]["params"]["prompt"]
        img_blocks = [b for b in blocks if b.get("type") == "image"]
        assert len(img_blocks) == 1
        assert img_blocks[0]["mimeType"] == "image/png"
        assert img_blocks[0]["data"] == sample_b64
    finally:
        _acp._SESSION_POOL.close_all()
        fake.stop()


def test_named_client_spawn_maps_missing_binary():
    if not _ACP_AVAILABLE:
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "work"
        folder.mkdir()
        profile, = _acp.named_profiles(Path(tmp))
        client = profile.create_client(acp_command="/nonexistent/agy-missing-xyz")
        try:
            client._spawn()
        except RuntimeError as exc:
            assert "Could not start" in str(exc)
            assert "ANTIGRAVITY_ACP_COMMAND" in str(exc)
        else:
            raise AssertionError("expected RuntimeError for missing binary")
