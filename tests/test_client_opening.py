"""Where each client opens: the terminal the user picks, or the client's app."""

from __future__ import annotations

import importlib.util
import json
import os
import plistlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import agent_clients as ac
from mtplx import client_opening as co
from mtplx.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "apps" / "MTPLXApp" / "Tests" / "Fixtures" / "client_opening_cases.json"
TERMINAL, GHOSTTY, WARP = co.FIXTURE_TERMINALS


@pytest.fixture(autouse=True)
def _mtplx3_agent_clients_on(monkeypatch):
    """This file covers the agent clients that arrive in MTPLX 3, with their release switch on
    (mtplx/release_gates.py); tests/test_release_gates.py covers the release with it off."""
    monkeypatch.setattr("mtplx.release_gates.V3_AGENT_CLIENTS", True)


def _bundle(root: Path, name: str, info: dict) -> Path:
    bundle = root / f"{name}.app"
    (bundle / "Contents").mkdir(parents=True)
    with (bundle / "Contents" / "Info.plist").open("wb") as handle:
        plistlib.dump(info, handle)
    return bundle


def _shell_role(bundle_id: str, name: str, role: str = "Shell") -> dict:
    return {
        "CFBundleIdentifier": bundle_id,
        "CFBundleName": name,
        "CFBundleDocumentTypes": [
            {"CFBundleTypeRole": role, "LSItemContentTypes": [co.SHELL_SCRIPT_TYPE]}
        ],
    }


def test_terminals_are_found_from_what_each_app_declares(tmp_path):
    system, apps = tmp_path / "system", tmp_path / "apps"
    _bundle(system, "Terminal", _shell_role("com.apple.Terminal", "Terminal"))
    _bundle(apps, "Ghostty", _shell_role("com.mitchellh.ghostty", "Ghostty"))
    _bundle(apps, "Alacritty", _shell_role("org.alacritty", "Alacritty"))
    _bundle(apps, "Editor", _shell_role("com.example.editor", "Editor", role="Editor"))
    _bundle(apps, "Notes", {"CFBundleIdentifier": "com.example.notes"})
    (apps / "Broken.app").mkdir()
    found = co.installed_terminals([system, apps, tmp_path / "missing"])
    assert [t.name for t in found] == ["Terminal", "Alacritty", "Ghostty"]
    assert found[2].path == str(apps / "Ghostty.app")


def test_the_same_terminal_in_two_folders_is_listed_once(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    _bundle(first, "Ghostty", _shell_role("com.mitchellh.ghostty", "Ghostty"))
    _bundle(second, "Ghostty", _shell_role("com.mitchellh.ghostty", "Ghostty"))
    (found,) = co.installed_terminals([first, second])
    assert found.path == str(first / "Ghostty.app")


def test_malformed_xml_info_plist_is_skipped_without_crashing(tmp_path):
    """Issue #718: an app with malformed XML in Info.plist triggers ExpatError
    from plistlib.load; installed_terminals must skip it and keep scanning."""
    apps = tmp_path / "apps"
    _bundle(apps, "Terminal", _shell_role("com.apple.Terminal", "Terminal"))
    broken = apps / "Overload.app" / "Contents"
    broken.mkdir(parents=True)
    (broken / "Info.plist").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<plist version="1.0">\n<dict>\n'
        "<key>CFBundleName</key>\n<string>Bad & Unescaped</string>\n"
        "</dict>\n</plist>\n",
        encoding="utf-8",
    )
    found = co.installed_terminals([apps])
    assert [t.name for t in found] == ["Terminal"]


def test_ghostty_1_4_info_plist_is_detected_without_false_positives(tmp_path):
    """Issues #719 and #685: Ghostty 1.4.0 declares Shell on public.unix-executable
    and Editor on .command extensions rather than com.apple.terminal.shell-script."""
    apps = tmp_path / "apps"
    ghostty_info = {
        "CFBundleIdentifier": "com.mitchellh.ghostty",
        "CFBundleDisplayName": "Ghostty",
        "CFBundleName": "Ghostty",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeExtensions": ["command", "tool", "sh", "zsh", "csh", "pl"],
                "CFBundleTypeIconFile": "AppIcon.icns",
                "CFBundleTypeName": "Terminal scripts",
                "CFBundleTypeRole": "Editor",
            },
            {
                "CFBundleTypeName": "Folders",
                "CFBundleTypeRole": "Editor",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.directory"],
            },
            {
                "CFBundleTypeRole": "Shell",
                "LSItemContentTypes": ["public.unix-executable"],
            },
        ],
    }
    hex_editor_info = {
        "CFBundleIdentifier": "com.example.hexeditor",
        "CFBundleName": "HexEditor",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeRole": "Editor",
                "LSItemContentTypes": ["public.unix-executable"],
            }
        ],
    }
    _bundle(apps, "Ghostty", ghostty_info)
    _bundle(apps, "HexEditor", hex_editor_info)
    found = co.installed_terminals([apps])
    assert [(t.bundle_id, t.name) for t in found] == [("com.mitchellh.ghostty", "Ghostty")]


@pytest.mark.parametrize(
    "client, choice, surface, terminal",
    [
        ("pi", None, co.TERMINAL, "Terminal"),
        ("pi", "Ghostty", co.TERMINAL, "Ghostty"),
        ("pi", " ghostty ", co.TERMINAL, "Ghostty"),
        ("pi", "com.mitchellh.ghostty", co.TERMINAL, "Ghostty"),
        ("opencode", None, co.OWN_APP, None),
        ("opencode", "Warp", co.TERMINAL, "Warp"),
        ("hermes", None, co.OWN_APP, None),
        ("claude-code", None, co.TERMINAL, "Terminal"),
        ("claude-code", "Ghostty", co.TERMINAL, "Ghostty"),
        ("claude-code", co.MTPLX_APP, co.MTPLX_APP, None),
        ("codex", None, co.MTPLX_APP, None),
        ("codex", "Ghostty", co.TERMINAL, "Ghostty"),
    ],
)
def test_each_client_opens_where_it_was_set(client, choice, surface, terminal):
    opening = co.resolve(client, choice, list(co.FIXTURE_TERMINALS))
    assert opening.surface == surface and opening.note is None
    assert (opening.terminal.name if opening.terminal else None) == terminal


def test_a_setting_never_makes_a_launch_fail():
    terminals = list(co.FIXTURE_TERMINALS)
    gone = co.resolve("pi", "iTerm", terminals)
    assert gone.terminal == TERMINAL and gone.note == "iTerm is not installed; opening Terminal"
    no_app = co.resolve("pi", co.OWN_APP, terminals)
    assert no_app.surface == co.TERMINAL and "has no app" in no_app.note
    # Codex's command (`--cli`) goes to the chosen terminal, or Terminal when
    # the setting picks the app copy.
    assert co.terminal_for("codex", "Warp", terminals).terminal == WARP
    assert co.terminal_for("codex", None, terminals).terminal == TERMINAL
    assert co.terminal_for("codex", None, []).terminal_name == "Terminal"


def test_the_setting_is_read_from_the_shared_config(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('pi_opens_in = "Ghostty"\ncodex_opens_in = "terminal"\n', encoding="utf-8")
    monkeypatch.setenv("MTPLX_CONFIG", str(config))
    assert co.saved_choice("pi") == "Ghostty"
    assert co.saved_choice("codex") == co.TERMINAL
    assert co.saved_choice("hermes") is None
    assert ac.desktop_app_for("codex", choice=co.saved_choice("codex")) is None


def test_config_set_accepts_only_what_this_mac_can_open(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MTPLX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(co, "installed_terminals", lambda search_dirs=None: list(co.FIXTURE_TERMINALS))
    assert main(["config", "set", "pi_opens_in", "ghostty", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["updated"] == {"pi_opens_in": "Ghostty"}
    assert co.saved_choice("pi") == "Ghostty"
    with pytest.raises(SystemExit) as refused:
        main(["config", "set", "pi_opens_in", "iTerm"])
    assert str(refused.value) == "pi_opens_in must be one of: Terminal, Ghostty, Warp"
    with pytest.raises(SystemExit) as refused:
        main(["config", "set", "pi_opens_in", co.MTPLX_APP])
    assert "must be one of" in str(refused.value)
    assert main(["config", "set", "codex_opens_in", co.MTPLX_APP]) == 0
    capsys.readouterr()
    # Another `config set` keeps the choice (it rewrites the file).
    assert main(["config", "set", "context_window", "65536"]) == 0
    assert co.saved_choice("pi") == "Ghostty" and co.saved_choice("codex") == co.MTPLX_APP


def test_mtplx_clients_shows_where_each_client_opens(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MTPLX_CONFIG", str(tmp_path / "config.toml"))
    (tmp_path / "config.toml").write_text('hermes_opens_in = "Warp"\n', encoding="utf-8")
    monkeypatch.setattr(co, "installed_terminals", lambda search_dirs=None: list(co.FIXTURE_TERMINALS))
    codex = {"path": "/Applications/ChatGPT.app", "supported": True, "executable": "/x/ChatGPT"}
    monkeypatch.setattr(ac, "find_codex_desktop_app", lambda: codex)
    monkeypatch.setattr(ac, "codex_desktop_instances", lambda app, user_data=None: [])
    assert main(["clients", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    opens_in = {row["client"]: row["opens_in"] for row in payload["openings"]["clients"]}
    assert opens_in == {
        "pi": "Terminal",
        "opencode": "the OpenCode app",
        "hermes": "Warp",
        "claude-code": "Terminal",
        "codex": "MTPLX's own Codex app",
        "deepseek-harness": "the DeepSeek Harness web app",
    }
    # With no Codex app MTPLX can open, `mtplx start codex` opens the CLI.
    monkeypatch.setattr(ac, "find_codex_desktop_app", lambda: None)
    assert main(["clients", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["openings"]["clients"]
    codex_row = next(row for row in rows if row["client"] == "codex")
    assert codex_row["opens_in"] == "Terminal (no Codex app MTPLX can open)"
    assert main(["clients"]) == 0
    out = capsys.readouterr().out
    assert "terminals found: Terminal, Ghostty, Warp" in out
    # One column for every client's choice, the longest name included.
    lines = out.splitlines()
    start = lines.index("Where each client opens (the app's Settings shares these):") + 1
    names = [row["name"] for row in rows]
    listed = lines[start : start + len(names)]
    assert [line.split("  ")[1].strip() for line in listed] == names
    columns = {len(line) - len(line[2:].split("  ", 1)[1].lstrip()) for line in listed}
    assert len(columns) == 1
    assert listed[names.index("Hermes")].endswith(" Warp")


def test_a_client_command_opens_in_the_chosen_terminal(monkeypatch, tmp_path):
    from mtplx import pi

    monkeypatch.setattr(co.sys, "platform", "darwin")
    monkeypatch.setattr(co, "installed_terminals", lambda search_dirs=None: list(co.FIXTURE_TERMINALS))
    monkeypatch.setattr(co, "saved_choice", lambda client, config=None: {"hermes": "Ghostty"}.get(client))
    calls = []
    monkeypatch.setattr(
        co.subprocess,
        "run",
        lambda argv, **_kw: calls.append(argv) or subprocess.CompletedProcess(argv, 0, "", ""),
    )
    result = pi.launch_pi_in_terminal("exec hermes chat", client="hermes", workspace=str(tmp_path))
    assert result["ok"] and result["terminal"] == "Ghostty" and result["note"] is None
    assert calls[-1][:3] == ["/usr/bin/open", "-a", GHOSTTY.path]
    script = Path(calls[-1][3])
    assert script.read_text() == f"#!/bin/zsh\ncd {tmp_path} || exit 1\nexec hermes chat\n"
    assert script.stat().st_mode & 0o777 == 0o700
    assert pi.launch_pi_in_terminal("pi", workspace=str(tmp_path))["terminal"] == "Terminal"
    assert calls[-1][:3] == ["/usr/bin/open", "-a", TERMINAL.path]


def test_opencode_opens_its_app_or_its_terminal_ui(monkeypatch, tmp_path):
    from mtplx import opencode

    really_run = subprocess.run
    monkeypatch.setattr(co.sys, "platform", "darwin")
    monkeypatch.setattr(co, "installed_terminals", lambda search_dirs=None: list(co.FIXTURE_TERMINALS))
    launched = []
    monkeypatch.setattr(
        opencode,
        "launch_opencode_app",
        lambda *, model_id=None: launched.append(model_id) or {"ok": True, "app": "OpenCode"},
    )
    choice = {"opencode": None}
    monkeypatch.setattr(co, "saved_choice", lambda client, config=None: choice.get(client))
    assert opencode.open_opencode("m")["opened"] == "OpenCode Desktop"
    assert launched == ["m"]
    # The terminal path first points OpenCode's remembered MTPLX model at the served one. That rewrites
    # OpenCode's own stores, so the test records the request and never touches the ones on this Mac.
    reconciled = []
    monkeypatch.setattr(
        opencode,
        "reconcile_opencode_desktop_model",
        lambda model_id, **kwargs: reconciled.append((model_id, kwargs)) or {"status": "ok"},
    )
    calls = []
    monkeypatch.setattr(
        co.subprocess,
        "run",
        lambda argv, **_kw: calls.append(argv) or subprocess.CompletedProcess(argv, 0, "", ""),
    )
    choice["opencode"] = "Warp"
    monkeypatch.chdir(tmp_path)
    result = opencode.open_opencode("mtplx-qwen38-27b-optimized-speed")
    assert result["ok"] and result["opened"] == "OpenCode in Warp"
    assert calls[-1][:3] == ["/usr/bin/open", "-a", WARP.path]
    script = Path(calls[-1][3]).read_text()
    # Version 1 is told the model: the flag beats one the user set for an agent or a project.
    # Version 2 refuses the flag here and prints its help instead of opening.
    for version, words in (("1.19.6", ["--model", "mtplx/mtplx-qwen38-27b-optimized-speed"]), ("opencode v2.6.7", [])):
        fake = tmp_path / "opencode"
        fake.write_text(f'#!/bin/sh\n[ "$1" = --version ] && echo "{version}" || echo "opened $*"\n')
        fake.chmod(0o755)
        shown = really_run(["/bin/sh", calls[-1][3]], env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, capture_output=True, text=True)
        assert shown.stdout.split() == ["opened", *words]
    assert "command -v opencode" in script
    assert reconciled == [("mtplx-qwen38-27b-optimized-speed", {"include_drafts_sqlite": False})]


def test_opencode_opens_in_the_terminal_where_its_app_is_not_installed(monkeypatch, tmp_path):
    """`open -a` fails for a missing app. Nobody looked, so MTPLX said "Opened OpenCode Desktop"."""
    from mtplx import opencode

    monkeypatch.setattr(co.sys, "platform", "darwin")
    monkeypatch.setattr(co, "installed_terminals", lambda search_dirs=None: list(co.FIXTURE_TERMINALS))
    monkeypatch.setattr(co, "saved_choice", lambda client, config=None: None)
    for name in ("repair_opencode_desktop_state", "reconcile_opencode_desktop_model"):
        monkeypatch.setattr(opencode, name, lambda *_a, **_kw: {"status": "clean"})
    asked = []

    def run(argv, **_kw):
        asked.append(argv[2])
        return subprocess.CompletedProcess(argv, int(argv[2].startswith("OpenCode")), "", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", run)
    monkeypatch.setattr(opencode.shutil, "which", lambda _name: "/opt/homebrew/bin/opencode")
    monkeypatch.chdir(tmp_path)
    result = opencode.open_opencode("m")
    assert result["ok"] and result["opened"] == "OpenCode in Terminal"
    assert asked == ["OpenCode", "OpenCode Desktop", TERMINAL.path]
    # Whoever asked for the app, or has neither, hears that it is not there.
    assert opencode.open_opencode("m", surface="app")["error"] == "OpenCode app not found"
    monkeypatch.setattr(opencode.shutil, "which", lambda _name: None)
    assert opencode.open_opencode("m")["error"] == "OpenCode app not found"


def test_claude_code_opens_mtplxs_claude_app_copy_only_when_picked(monkeypatch, capsys):
    """The Claude app copy is experimental: never the default, and when picked
    the server opens it on MTPLX-owned folders only."""

    from mtplx.server import openai as server

    app = {"path": "/Applications/Claude.app", "version": "5.1231.2"}
    monkeypatch.setattr(ac, "find_claude_desktop_app", lambda search_dirs=None: app)
    assert ac.desktop_app_for("claude-code", choice=None) is None
    assert ac.desktop_app_for("claude-code", choice=co.MTPLX_APP) == app
    assert ac.desktop_app_for("claude-code", cli=True, choice=co.MTPLX_APP) is None
    monkeypatch.setattr(co, "saved_choice", lambda client, config=None: co.MTPLX_APP)
    opened = []
    monkeypatch.setattr(
        ac, "open_claude_desktop", lambda **kw: opened.append(kw) or {"ok": True, "pid": None}
    )

    class Now:
        def __init__(self, _delay, fn):
            self.fn = fn
            self.daemon = True

        def start(self):
            self.fn()

    monkeypatch.setattr(server, "Timer", Now)
    monkeypatch.setattr(server, "served_execution_window", lambda state: {"tokens": 65536})
    lists_tools = [True]
    monkeypatch.setattr(server, "_served_template_lists_tools_as_json_lines", lambda state: lists_tools[0])
    args = SimpleNamespace(
        launch_agent_client="claude-code", agent_client_cli=False, model_id="m",
        host="127.0.0.1", port=8123, api_key=None, agent_client_workspace="",
    )
    server._open_agent_client_later(SimpleNamespace(args=args))
    assert opened == [
        {
            "base_url": "http://127.0.0.1:8123",
            "api_key": None,
            "app": app,
            "tool_search": True,
            "model_display_name": "m",
            "context_window": 65536,
        }
    ]
    out = capsys.readouterr().out
    assert "MTPLX's own copy of the Claude app (experimental)" in out
    assert str(ac.clients_dir() / "claude-desktop") in out
    # A served template that cannot load a deferred tool: the app is not asked for tool search.
    lists_tools[0] = False
    server._open_agent_client_later(SimpleNamespace(args=args))
    assert opened[-1]["tool_search"] is False


def test_a_client_opened_from_another_agents_shell_starts_without_that_agents_session(
    monkeypatch, tmp_path
):
    """25 Dec: started from a shell inside another coding agent, MTPLX handed that agent's
    CLAUDE_CONFIG_DIR and CLAUDE_CODE_AUTO_COMPACT_WINDOW on to the Claude app it opened."""
    from mtplx import deepseek_harness, opencode
    from mtplx.commands import public

    for name in list(os.environ):
        monkeypatch.delenv(name)
    for name, value in co.FIXTURE_AGENT_SHELL_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(ac.CLIENTS_DIR_ENV, str(tmp_path / "clients"))
    monkeypatch.setattr(co.sys, "platform", "darwin")
    handed = []

    def run(argv, **kw):
        if argv[0] == "/usr/bin/open":
            handed.append(kw.get("env"))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", run)
    base = "http://127.0.0.1:8000"
    assert co.open_script(tmp_path / "open-pi.command", None)["ok"]
    assert ac.open_claude_desktop(
        base_url=base, api_key=None, app={"path": "/Applications/Claude.app", "version": "5.11492.5"}
    )["ok"]
    assert ac.open_codex_desktop(
        base_url=base, model_id="mtplx-qwen4-35b-a3b", context_window=None, api_key=None,
        app={"path": "/Applications/ChatGPT.app", "version": "26.1106.51428", "supported": True},
        instance_timeout_s=0, user_codex_config=None,
    )["ok"]
    assert public._launch_hermes_app("/Applications/Hermes.app")["ok"]
    assert opencode.launch_opencode_app()["ok"]
    monkeypatch.setattr(
        ac, "find_claude_desktop_app", lambda: {"path": "/Applications/Claude.app", "version": "5.11492.5"}
    )
    assert main(["connect", "claude-code", "--desktop", "--port", "18012", "--json"]) == 0
    whose_session = {"HOME", "LANG", "LC_CTYPE", "LOGNAME", "SHELL", "TMPDIR", "USER"}
    assert [set(env or os.environ) for env in handed] == [whose_session] * 6

    # A client MTPLX runs as its own child keeps the user's shell, not the agent's session.
    child = deepseek_harness._child_env({"env": {"DSH_HOME": "/h"}, "unset_env": ["DEEPSEEK_API_KEY"]})
    foreign = [n for n in child if n.startswith(("CLAUDE", "ANTHROPIC", "CODEX", "T3CODE")) or n == "AI_AGENT"]
    assert foreign == [] and child["DSH_HOME"] == "/h"
    assert {"HF_TOKEN", "PATH", "SSH_AUTH_SOCK", "HOMEBREW_PREFIX"} <= set(child)


def test_the_swift_fixture_is_current():
    spec = importlib.util.spec_from_file_location(
        "write_client_opening_cases", ROOT / "scripts" / "write_client_opening_cases.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert FIXTURE.read_text(encoding="utf-8") == module.render(), (
        "stale fixture: run `python scripts/write_client_opening_cases.py`"
    )


def test_malformed_codex_plist_and_non_list_document_types_do_not_crash(tmp_path):
    """Issue #718 hardening: malformed XML Info.plist in Codex.app or quirky
    non-list CFBundleDocumentTypes/LSItemContentTypes must never crash."""
    from mtplx import agent_clients as ac

    # Non-list CFBundleDocumentTypes / LSItemContentTypes in Info.plist.
    assert co.terminal_from_info(
        {"CFBundleIdentifier": "com.example.weird", "CFBundleDocumentTypes": "not-a-list"},
        "/Applications/Weird.app",
    ) is None
    assert co.terminal_from_info(
        {
            "CFBundleIdentifier": "com.example.weird2",
            "CFBundleDocumentTypes": [
                {"CFBundleTypeRole": "Shell", "LSItemContentTypes": "public.unix-executable"}
            ],
        },
        "/Applications/Weird2.app",
    ) is None

    # Malformed XML plist in Codex.app raises ExpatError inside plistlib.load;
    # find_codex_desktop_app must skip it cleanly instead of crashing.
    bad_codex = tmp_path / "Codex.app" / "Contents"
    bad_codex.mkdir(parents=True)
    (bad_codex / "Info.plist").write_bytes(b"<plist><dict><key>broken")
    assert ac.find_codex_desktop_app(search_dirs=(tmp_path,)) is None

    # Valid XML plist whose root is a list instead of a dict must also skip cleanly.
    (bad_codex / "Info.plist").write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<plist version="1.0"><array><string>not-a-dict</string></array></plist>'
    )
    assert ac.find_codex_desktop_app(search_dirs=(tmp_path,)) is None
