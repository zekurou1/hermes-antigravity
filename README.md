# Google Antigravity ACP plugin for Hermes Agent

## Multiple accounts (fork)

Install this branch using the clone command below. The upstream release and PyPI badges refer to the original single-account plugin. In a fresh PowerShell window (close it after sign-in), create a folder per account and sign in separately. Choose the matching Google account in each browser flow. Use your active Hermes profile directory in place of `$HOME/.hermes` if different.

```powershell
foreach ($name in "personal", "work") {
    $dir = New-Item -ItemType Directory -Force -Path "$HOME/.hermes/antigravity-accounts/$name"
    $env:AGY_CLI_FORCE_FILE_TOKEN_STORAGE = "1"
    $env:AGY_ACP_FORCE_FILE_STORAGE = "1"
    $env:GEMINI_HOME = $dir.FullName
    agy acp --gemini-dir $dir.FullName --app-data-dir antigravity-acp --login
    if ($LASTEXITCODE -ne 0) { break }
}
```

Restart Hermes and select `antigravity-personal` or `antigravity-work` in `/model`, or set `model.provider` directly. Each folder registers a provider even before login. Start names with a lowercase ASCII letter, followed by up to 47 lowercase letters, digits, underscores or hyphens. The name `acp` is reserved. Use only trusted local directories. Keep these folders private and outside source control.

Only when no named accounts exist, `antigravity-acp` (alias `agy-acp`) uses the default CLI profile and accepts `ANTIGRAVITY_ACP_ARGS`. Named providers pin their own arguments and share the CLI executable override. Switching is manual. Hermes memory and history stay shared within one Hermes profile. To hide a provider, move its folder outside the accounts directory and restart. This preserves the login.

---

[![Release](https://img.shields.io/github/v/release/zeyxx/hermes-antigravity?sort=semver)](https://github.com/zeyxx/hermes-antigravity/releases)
[![PyPI](https://img.shields.io/pypi/v/hermes-antigravity)](https://pypi.org/project/hermes-antigravity/)
[![CI](https://github.com/zeyxx/hermes-antigravity/actions/workflows/ci.yml/badge.svg)](https://github.com/zeyxx/hermes-antigravity/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[Version française](README.fr.md) · [Documentation](docs/index.md)

This plugin exposes Google Antigravity through the **official Antigravity CLI**
(`agy acp`) as the Hermes model provider `antigravity-acp` (alias `agy-acp`).
Hermes talks to the CLI over the Agent Client Protocol (ACP) through the core
`agent.acp_client` seam. The plugin stores and reads no credential; `agy` owns
its own sign-in.

> **v3.0.1 — current release (ACP-only).** v3.0.0 removed the previous
> direct-OAuth / Cloud Code Assist transport: it presented itself as Google's
> official client and led to account bans. This plugin no longer implements
> OAuth, token storage, or a wire client; it only drives the official CLI.
> v3.0.1 fixes duplicate plugin discovery on directory installs. Running agents
> through `agy` remains subject to Google's Antigravity terms — review them
> before use.

## Documentation

Start at the [documentation index](docs/index.md): [architecture](docs/architecture.md),
[compatibility](docs/compatibility.md), [migration v2 → v3](docs/migration-v2-to-v3.md),
[troubleshooting](docs/troubleshooting.md), [changelog](CHANGELOG.md), and
[live measurements](docs/measurements/2026-12-18-hermes-acp-relay-v3.0.1.md).

## Requirements

- Hermes Agent with `agent.acp_client` (**>= v0.22.6**; live measurements on
  stable v1.0.6).
- The official Antigravity CLI (`agy`) installed and signed in on this host.
  Run `agy` in a terminal to sign in; the plugin never performs that login.
- Python >= 3.10 for plugin packaging/tests. No third-party Python runtime
  dependencies.

## Install and activate

1. Install the plugin into your Hermes profile (clone branch `multi-account` into
   `~/.hermes/plugins/model-providers/antigravity`, or use your plugin
   installer). Package artifacts are also published on PyPI as
   `hermes-antigravity`; the directory clone is the standard plugin install.
   ```bash
   git clone --branch multi-account --depth 1 \
     https://github.com/zekurou1/hermes-antigravity.git \
     ~/.hermes/plugins/model-providers/antigravity
   ```
2. Choose **Antigravity ACP (official CLI)** in `hermes model`, or set:
   ```yaml
   model:
     provider: antigravity-acp
     default: gemini-4-hydrogen
   ```
3. `hermes auth add antigravity-acp` only prints how to sign in with `agy`; it
   creates no credential-pool row.
4. Restart the gateway from a normal shell or service manager, then verify
   `hermes plugins list --plain` shows one antigravity row at v3.0.1 and a real
   chat turn succeeds.

### Environment overrides

- `ANTIGRAVITY_ACP_COMMAND` — CLI binary, default `agy`.
- `ANTIGRAVITY_ACP_ARGS` — argv suffix, default `acp` (whitespace-separated).

The Hermes core ACP client resolves these variables; plugin modules never read
`os.environ` directly.

## Security boundary

- No credentials are stored, read, or refreshed by this plugin.
- No direct HTTP/TLS client, OAuth flow, QR login, account registry, or token
  pool writes are shipped.
- No plugin module reads `os.environ`; the only legacy variable names retained
  are a child-environment scrub list so old `ANTIGRAVITY_CLIENT_ID` /
  `ANTIGRAVITY_CLIENT_SECRET` exports are not inherited by `agy`.
- The plugin only registers the public `ProviderProfile` for `antigravity-acp`;
  it does not modify Hermes core or present itself as a vendor client.

## What ACP gives you — and what it does not

Latest live relay measurements (**2026-12-18**, Hermes v1.0.6, plugin v3.0.1,
`agy` 1.6.0): warmed text turns were **17.2 s** (Hydrogen) and **24.7 s**
(Neon); the first Hydrogen text run took **52.0 s** including cold-start
overhead. Single-sample default-tool turns ranged from **44.5 s** to
**160.3 s** for edit/shell, with material provider-side variance; restricted
`-t web` runs returned no reply, timed out, or refused. Treat those as
observations, not an SLA. Details and commands:
[`docs/measurements/2026-12-18-hermes-acp-relay-v3.0.1.md`](docs/measurements/2026-12-18-hermes-acp-relay-v3.0.1.md);
earlier baseline: [`2026-12-17`](docs/measurements/2026-12-17-hermes-acp-relay.md).

- **Hermes tools are bridged as text:** the core serializes the conversation
  and Hermes tool schemas into the prompt (`agent/acp_openai_bridge.py`) and
  parses `<tool_call>` blocks back into OpenAI `tool_calls`. Live turns used
  Hermes `write_file` and `terminal` through the ACP provider with files
  verified on disk. `agy` keeps its own agent loop and tools; when the
  matching Hermes tool is not exposed, it may try its native tools.
- **Native tools can still hit the permission wall:** `agy` may emit
  `session/request_permission` for its own gated edit/shell actions, and Hermes
  core v1.0.6 answers `cancelled` unconditionally
  (`agent/acp_client.py:566`) with no operator prompt. The bridged path worked
  in the latest runs; a gated native action would fail silently. Do not rely on
  `-t web` as a native write fallback.
- **Model list is live and CLI-dependent:** `session/new` advertises the
  models; there is no static fallback catalogue. Pass base ids such as
  `gemini-4-hydrogen` / `gemini-4-neon`; combined ids like
  `gemini-4-neon-high` are reported as not offered and fall back.
- **No real-time streaming:** the ACP client buffers a turn and returns chunks
  after completion; `usage_update`/`tool_call_update` metadata is not
  propagated and reported token usage is zero.
- **One process per turn, heavy prompt:** every turn spawns `agy acp` and pays
  a large serialized tool-schema prompt; cold start is slower than warmed
  turns.

See [Compatibility](docs/compatibility.md) for the full limits and upstream
issue links, and [Troubleshooting](docs/troubleshooting.md) for diagnosis.

## Development

The suite uses only the standard library (no pytest):

```bash
export PYTHONPATH=".:$HOME/.hermes/hermes-agent"
python3 tools/run_tests.py
python3 tools/check_acp_only.py
python3 tools/check_release_version.py v3.0.1
uvx ruff@0.17.7 check .
hermes plugins validate --json .
```

`tools/check_acp_only.py` guards the boundary: removed direct modules must
stay absent, no root plugin module may read `os.environ`, and no direct
provider registration may return.

`tools/probe_agy_acp.py` produces an operator-run ACP report (`--dry-run` is
safe and launches nothing). Contributions follow [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [`LICENSE`](LICENSE). Provenance and third-party attribution are
recorded in [`NOTICE`](NOTICE).
