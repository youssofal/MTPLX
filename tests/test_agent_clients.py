"""Claude Code and Codex on the local server: one launch plan, no user config edited."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import tomllib
from pathlib import Path

import pytest

from mtplx import agent_clients as ac
from mtplx import launch_lane as ll
from mtplx.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "apps" / "MTPLXApp" / "Tests" / "Fixtures" / "agent_client_plans.json"
BASE = "http://127.0.0.1:8000"
MODEL = "mtplx-qwen38-flash-next-optimized-speed"


def _plan(client, **overrides):
    kwargs = {"base_url": BASE, "model_id": MODEL, "context_window": 262144, "api_key": None}
    kwargs.update(overrides)
    return ac.build_plan(client, **kwargs)


# --- Claude Code ------------------------------------------------------------


def test_claude_code_always_carries_a_gateway_credential():
    # A base URL with no credential keeps the claude.ai login active, and
    # Claude Code would send that login to the local server.
    plan = _plan("claude-code")
    assert plan["env"]["ANTHROPIC_AUTH_TOKEN"] == ac.LOCAL_API_KEY
    assert _plan("claude-code", api_key="sk-x")["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-x"
    for name in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
                 "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
        assert name in plan["unset_env"]


def test_claude_code_routes_every_model_alias_to_the_served_model():
    env = _plan("claude-code")["env"]
    assert env["ANTHROPIC_BASE_URL"] == BASE  # Anthropic root, no /v1
    for key in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "CLAUDE_CODE_SUBAGENT_MODEL"):
        assert env[key] == MODEL


def test_claude_code_learns_the_served_window_and_a_proportional_answer_budget():
    env = _plan("claude-code", context_window=262144)["env"]
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "65536"
    assert ac.claude_code_output_tokens(65536) == 32000  # never below its own default
    assert ac.claude_code_output_tokens(2_000_000) == 128000  # its documented cap
    unknown = _plan("claude-code", context_window=None)["env"]
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in unknown
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in unknown


def test_claude_code_settings_file_is_mtplx_owned_and_carries_the_same_env():
    plan = _plan("claude-code")
    (path, text), = plan["files"].items()
    assert plan["argv"] == ["claude", "--settings", path]
    assert Path(path) == ac.clients_dir() / "claude-code" / "settings.json"
    assert json.loads(text) == {"env": plan["env"]}
    # Never the user's own Claude Code files.
    assert ".claude" not in Path(path).parts


def test_plan_files_are_written_owner_only(tmp_path):
    plan = _plan("claude-code", api_key="sk-secret", settings_path=str(tmp_path / "s.json"))
    (written,) = ac.write_plan_files(plan)
    mode = stat.S_IMODE(os.stat(written).st_mode)
    assert mode == 0o600
    assert json.loads(Path(written).read_text())["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-secret"


def test_credentials_never_ride_on_argv():
    for client in ac.AGENT_CLIENTS:
        plan = _plan(client, api_key="sk-secret")
        assert not any("sk-secret" in str(arg) for arg in plan["argv"])
        assert "sk-secret" not in ac.display_command(plan)


# --- Codex -------------------------------------------------------------------


def test_codex_gets_the_provider_from_command_line_overrides_only():
    plan = _plan("codex")
    assert plan["files"] == {}  # ~/.codex/config.toml is never touched
    assert plan["env"] == {ac.CODEX_API_KEY_ENV: ac.LOCAL_API_KEY}
    argv = plan["argv"]
    assert argv[0] == "codex" and argv[-2:] == ["-m", MODEL]
    overrides = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-c"]
    parsed: dict = {}
    for override in overrides:
        # Codex parses each value as TOML; so must every one we emit.
        parsed = _merge(parsed, tomllib.loads(override))
    assert parsed["model_provider"] == "mtplx"
    provider = parsed["model_providers"]["mtplx"]
    assert provider["base_url"] == BASE + "/v1"
    assert provider["wire_api"] == "responses"
    assert provider["env_key"] == ac.CODEX_API_KEY_ENV
    assert provider["requires_openai_auth"] is False
    assert provider["http_headers"] == {"x-mtplx-client": "codex"}
    # A hosted web_search tool is refused by a local server (400 on every turn).
    assert parsed["web_search"] == "disabled"
    assert parsed["model_context_window"] == 262144
    assert "model_context_window=" not in " ".join(_plan("codex", context_window=None)["argv"])


def _merge(left: dict, right: dict) -> dict:
    out = dict(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


# --- Terminal script ----------------------------------------------------------


def test_terminal_script_sets_env_runs_the_users_copy_and_explains_a_missing_client(tmp_path):
    plan = _plan("claude-code", settings_path=str(tmp_path / "s.json"))
    script = ac.terminal_script(plan, workspace="/tmp/work dir", executable="/opt/x/claude")
    assert script.startswith("#!/bin/zsh\ncd '/tmp/work dir' || exit 1\n")
    assert "unset ANTHROPIC_API_KEY" in script
    assert f"export ANTHROPIC_MODEL={MODEL}" in script
    assert 'command -v claude' in script and "/opt/x/claude" in script
    assert "exit 127" in script and "code.claude.com" in script
    assert script.rstrip().endswith(f"--settings {tmp_path / 's.json'}")


def test_open_in_terminal_writes_into_mtplx_owned_folders_only(tmp_path, monkeypatch):
    calls = []

    class Done:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(ac.sys, "platform", "darwin")
    monkeypatch.setattr(ac.subprocess, "run", lambda argv, **kw: calls.append(argv) or Done())
    result = ac.open_in_terminal(_plan("claude-code"), workspace=str(tmp_path))
    assert result["ok"]
    assert calls == [["/usr/bin/open", "-a", "Terminal", result["script"]]]
    script = Path(result["script"])
    assert script.parent == ac.handoff_dir()
    assert stat.S_IMODE(script.stat().st_mode) == 0o700
    assert (ac.clients_dir() / "claude-code" / "settings.json").is_file()


# --- Lane --------------------------------------------------------------------


@pytest.mark.parametrize("client", ac.AGENT_CLIENTS)
def test_agent_clients_take_the_serial_coding_agent_lane(client):
    lane = ll.comparable_lane(
        ll.resolve_launch_lane(client=client, family="qwen4_exp", memory_bytes=128 * ll.GIB)
    )
    assert lane["scheduler_mode"] == "serial" and lane["batching_preset"] == "latency"
    assert lane["ssd_session_cache"] == "on"
    assert lane["max_active_requests"] is None
    assert lane["temperature"] is None  # the family owns its sampler
    assert lane["env"] == ll.agent_env_block("opencode", 128 * ll.GIB)


def test_start_dry_run_reports_the_plan_and_lane(monkeypatch, capsys, tmp_path):
    from mtplx.commands import public

    monkeypatch.setattr(
        public, "_detect_total_ram_bytes_for_opencode_defaults", lambda: 128 * ll.GIB
    )
    for client in ac.AGENT_CLIENTS:
        code = main(["start", client, "--dry-run", "--json", "--model", "models/example", "--yes"])
        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload["target"] == client
        agent = payload["agent_client"]
        assert agent["edits_user_config"] is False
        assert agent["plan"]["client"] == client
        assert "--ssd-session-cache on" in agent["server_command"]
        assert "--scheduler-mode serial" in agent["server_command"]
        assert payload["next"] == f"mtplx start {client}"


def test_start_accepts_the_short_claude_alias(capsys):
    code = main(["start", "claude", "--dry-run", "--json", "--model", "models/example", "--yes"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["target"] == "claude-code"


def test_connect_writes_only_mtplx_files_and_masks_keys(monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_API_KEY", "sk-from-env")
    code = main(["connect", "claude-code", "--port", "18012", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["environment"]["ANTHROPIC_AUTH_TOKEN"] == "<api key>"
    assert "sk-from-env" not in payload["shell"]
    (written,) = payload["files_written"]
    assert Path(written).is_relative_to(ac.clients_dir())
    assert json.loads(Path(written).read_text())["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-from-env"
    code = main(["connect", "codex", "--port", "18012", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["files_written"] == []
    assert payload["environment"]["MTPLX_API_KEY"] == "<api key>"


# --- Codex desktop app: MTPLX's own instance -------------------------------------


def _without_owned(data: dict) -> dict:
    data = dict(data)
    for key in ac.CODEX_DESKTOP_OWNED_KEYS:
        data.pop(key, None)
    providers = dict(data.get("model_providers", {}))
    providers.pop("mtplx", None)
    if providers:
        data["model_providers"] = providers
    else:
        data.pop("model_providers", None)
    return data


@pytest.mark.parametrize("existing", ac.FIXTURE_CODEX_DESKTOP_CONFIGS)
def test_codex_desktop_config_sets_mtplx_and_keeps_every_other_setting(existing):
    text = ac.codex_desktop_config_text(
        existing, base_url=BASE, model_id=MODEL, context_window=65536, api_key=None
    )
    parsed = tomllib.loads(text)
    assert parsed["model"] == MODEL and parsed["model_provider"] == "mtplx"
    assert parsed["web_search"] == "disabled" and parsed["model_context_window"] == 65536
    provider = parsed["model_providers"]["mtplx"]
    assert provider["base_url"] == BASE + "/v1" and provider["wire_api"] == "responses"
    assert provider["requires_openai_auth"] is False
    assert "experimental_bearer_token" not in provider and "env_key" not in provider
    # The app's plugins and MCP servers, the user's own provider and settings:
    # every value outside MTPLX's keys survives, and a second launch is a no-op.
    assert _without_owned(parsed) == _without_owned(tomllib.loads(existing or ""))
    assert ac.codex_desktop_config_text(
        text, base_url=BASE, model_id=MODEL, context_window=65536, api_key=None
    ) == text


def test_codex_desktop_key_lives_in_the_owner_only_file_never_on_argv():
    plan = ac.build_codex_desktop_plan(
        app_path="/Applications/ChatGPT.app", base_url=BASE, model_id=MODEL,
        api_key="sk-secret",
    )
    assert not any("sk-secret" in arg for arg in plan["argv"])
    (path, text), = plan["files"].items()
    assert tomllib.loads(text)["model_providers"]["mtplx"]["experimental_bearer_token"] == "sk-secret"
    assert Path(path) == ac.codex_desktop_home() / "config.toml"
    assert plan["argv"][:2] == ["/usr/bin/open", "-n"]
    assert f"CODEX_HOME={ac.codex_desktop_home()}" in plan["argv"]
    assert f"CODEX_ELECTRON_USER_DATA_PATH={ac.codex_desktop_user_data()}" in plan["argv"]
    assert plan["argv"][-1] == f"--user-data-dir={ac.codex_desktop_user_data()}"
    for folder in plan["folders"]:
        assert Path(folder).is_relative_to(ac.clients_dir())
        assert ".codex" not in Path(folder).parts


def _fake_app(root: Path, name: str, bundle_id: str, version: str) -> None:
    import plistlib

    contents = root / name / "Contents"
    contents.mkdir(parents=True)
    with (contents / "Info.plist").open("wb") as handle:
        plistlib.dump(
            {"CFBundleIdentifier": bundle_id, "CFBundleShortVersionString": version}, handle
        )


def test_codex_desktop_app_is_found_by_bundle_id_and_fenced_to_the_proven_version(tmp_path):
    _fake_app(tmp_path, "ChatGPT.app", "com.openai.chat", "1.0")
    assert ac.find_codex_desktop_app((tmp_path,)) is None
    other = tmp_path / "b"
    _fake_app(other, "Codex.app", ac.CODEX_DESKTOP_BUNDLE_ID, "26.1106.51428")
    found = ac.find_codex_desktop_app((tmp_path, other))
    assert found == {"path": str(other / "Codex.app"), "version": "26.1106.51428", "supported": True}
    old = tmp_path / "c"
    _fake_app(old, "ChatGPT.app", ac.CODEX_DESKTOP_BUNDLE_ID, "26.1005.1")
    assert ac.find_codex_desktop_app((old,))["supported"] is False


def test_open_codex_desktop_keeps_the_previous_config_and_writes_owner_only(monkeypatch):
    calls = []

    class Done:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(ac.sys, "platform", "darwin")
    monkeypatch.setattr(ac.subprocess, "run", lambda argv, **kw: calls.append(argv) or Done())
    home = ac.codex_desktop_home()
    home.mkdir(parents=True)
    previous = '[mcp_servers.mine]\ncommand = "x"\n'
    (home / "config.toml").write_text(previous, encoding="utf-8")
    app = {"path": "/Applications/ChatGPT.app", "version": "26.1106.51428", "supported": True}
    result = ac.open_codex_desktop(
        base_url=BASE, model_id=MODEL, context_window=None, api_key=None, app=app
    )
    assert result["ok"] and calls == [result["plan"]["argv"]]
    assert (home / "config.toml.mtplx-previous").read_text(encoding="utf-8") == previous
    written = home / "config.toml"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600
    assert tomllib.loads(written.read_text(encoding="utf-8"))["mcp_servers"]["mine"]["command"] == "x"
    unsupported = ac.open_codex_desktop(
        base_url=BASE, model_id=MODEL, context_window=None, api_key=None,
        app={**app, "supported": False},
    )
    assert not unsupported["ok"] and len(calls) == 1


def test_connect_codex_desktop_says_what_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(ac, "find_codex_desktop_app", lambda: None)
    code = main(["connect", "codex", "--desktop", "--port", "18012", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1 and payload["surface"] == "desktop"
    assert "not installed" in payload["error"] and payload["edits_user_config"] is False


# --- Claude desktop app: experimental, not live-tested ---------------------------


def test_claude_desktop_plan_writes_only_mtplx_owned_files(tmp_path):
    plan = ac.build_claude_desktop_plan(
        app_path="/Applications/Claude.app", base_url=BASE + "/", api_key="sk-secret"
    )
    assert plan["verified"] is False and plan["surface"] == "desktop"
    data = ac.claude_desktop_user_data()
    assert plan["argv"] == [
        "/usr/bin/open", "-n", "/Applications/Claude.app", "--args", f"--user-data-dir={data}",
    ]
    assert not any("sk-secret" in arg for arg in plan["argv"])
    library = Path(str(data) + "-3p") / "configLibrary"
    meta = json.loads(plan["files"][str(library / "_meta.json")])
    entry = json.loads(plan["files"][str(library / f"{meta['appliedId']}.json")])
    assert entry == {
        "deploymentMode": "3p",
        "inferenceProvider": "gateway",
        "inferenceGatewayBaseUrl": BASE,
        "inferenceGatewayApiKey": "sk-secret",
        "inferenceModels": [{"name": ac.CLAUDE_DESKTOP_MODEL_ALIAS}],
    }
    for path in [*plan["files"], *plan["folders"]]:
        assert Path(path).is_relative_to(ac.clients_dir())
        assert ".claude" not in Path(path).parts and "Claude" not in Path(path).parts
    open_server = ac.build_claude_desktop_plan(
        app_path="/Applications/Claude.app", base_url=BASE, api_key=None
    )
    entry = json.loads(open_server["files"][str(library / f"{ac.CLAUDE_DESKTOP_CONFIG_ID}.json")])
    assert entry["inferenceGatewayApiKey"] == ac.LOCAL_API_KEY


def test_connect_claude_desktop_needs_the_app_and_is_labelled_experimental(monkeypatch, capsys):
    monkeypatch.setattr(ac, "find_claude_desktop_app", lambda: None)
    code = main(["connect", "claude-code", "--desktop", "--port", "18012", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1 and payload["experimental"] is True and payload["verified"] is False
    assert "not installed" in payload["error"]


# --- The fixture the Swift twin reads ------------------------------------------


def test_the_swift_fixture_is_current():
    spec = importlib.util.spec_from_file_location(
        "write_agent_client_plans", ROOT / "scripts" / "write_agent_client_plans.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert FIXTURE.read_text(encoding="utf-8") == module.render(), (
        "stale fixture: run `python scripts/write_agent_client_plans.py`"
    )
