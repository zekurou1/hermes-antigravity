"""ACP-only registration guards (v3.0.0): no direct provider, no env secret reads."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_repo_package(name: str = "acp_only_probe"):
    """Load the repo __init__.py as a package (relative imports resolved)."""
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def test_only_the_acp_provider_is_registered():
    mod = _load_repo_package()
    assert getattr(mod, "antigravity", None) is None, "direct provider must stay removed"
    profile = getattr(mod, "antigravity_acp", None)
    assert profile is not None, "ACP provider must register on a current core"
    assert profile.name == "antigravity-acp"
    assert "agy-acp" in profile.aliases
    assert profile.auth_type == "external_process"
    assert profile.process_command == "agy"


def test_plugin_code_reads_no_environment_secrets():
    """No plugin module may read credentials from os.environ (rule 11).

    The ACP path delegates every environment read to the Hermes core's ACP
    client; the plugin only declares command/args env names on the profile.
    """
    offenders = []
    for source in sorted(ROOT.glob("*.py")):
        text = source.read_text(encoding="utf-8")
        if "os.environ" in text or "os.getenv" in text:
            offenders.append(source.name)
    assert offenders == [], f"environment reads in plugin modules: {offenders}"


def test_pyproject_does_not_opt_into_workspace_packaging():
    """Keep PM from installing a second, entry-point copy of the plugin.

    A build-system table makes Hermes's plugin manager install the repo as a
    workspace package (entry point ``antigravity``) alongside the cloned
    directory (``model-providers/antigravity``), listing it twice.
    """
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[build-system]" not in text
    assert 'antigravity = "hermes_antigravity"' in text


def test_removed_direct_modules_are_absent():
    for name in (
        "accounts.py", "auth.py", "client.py", "models.py", "quota.py",
        "translator.py", "_qrgen.py", "transport_contract.json", "UPSTREAM_DRIFT.md",
    ):
        assert not (ROOT / name).exists(), f"direct artifact still present: {name}"

def test_named_accounts_are_isolated_across_all_client_paths():
    import tempfile
    from unittest.mock import patch

    import acp

    with tempfile.TemporaryDirectory(prefix="two accounts ") as tmp:
        root = Path(tmp) / "antigravity-accounts"
        root.mkdir()
        for name in ("work", "personal", "acp", "Invalid name"):
            (root / name).mkdir()
        (root / "file").touch()
        with patch("hermes_constants.get_hermes_home", return_value=root.parent), \
             patch("providers.register_provider") as register:
            _load_repo_package("two_accounts")
            assert [call.args[0].name for call in register.call_args_list] == [
                "antigravity-acp", "antigravity-personal", "antigravity-work",
            ]
        personal, work = acp.named_profiles(root)
        assert [personal.name, work.name] == ["antigravity-personal", "antigravity-work"]
        assert personal.base_url != work.base_url
        assert not personal.aliases and not work.aliases
        with patch.object(acp.AntigravityACPClient, "list_models", autospec=True,
                          side_effect=lambda client: [Path(client._acp_args[2]).name]), \
             patch("shutil.which", return_value="agy"):
            for profile, slug in ((personal, "personal"), (work, "work")):
                client = profile.create_client(acp_args=["acp", "--gemini-dir", "wrong"])
                assert client._acp_args == ["acp", "--gemini-dir", str(root / slug),
                                            "--app-data-dir", "antigravity-acp"]
                assert profile.fetch_models() == [slug]
                assert profile.setup_status()["logged_in"]
                assert str(root / slug) in client.early_exit_error("not logged in")

def test_named_process_uses_private_login_storage():
    import tempfile
    from unittest.mock import patch

    import acp

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "work"
        folder.mkdir()
        profile, = acp.named_profiles(Path(tmp))
        client = profile.create_client()
        with patch("agent.acp_client._build_subprocess_env", return_value={"GOOGLE_API_KEY": "mock"}), \
             patch("acp.subprocess.Popen") as spawn:
            client._spawn()
            env = spawn.call_args.kwargs["env"]
            assert env["GEMINI_HOME"] == str(folder)
            assert env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] == env["AGY_ACP_FORCE_FILE_STORAGE"] == "1"
            assert "GOOGLE_API_KEY" not in env
