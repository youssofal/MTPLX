"""Claude Code and Codex on the local MTPLX server: one launch plan.

The app's Start menu, ``mtplx start claude-code|codex`` and
``mtplx connect claude-code|codex`` all open these two clients from the plan
built here (the app's Swift twin is tested against
``apps/MTPLXApp/Tests/Fixtures/agent_client_plans.json``, which
``scripts/write_agent_client_plans.py`` writes from this module).

Nothing in the user's own Claude Code or Codex setup is edited. Their usual
cloud sessions keep working exactly as before; only the session MTPLX opens
talks to the local server:

* Claude Code reads a per-launch environment plus ``--settings <file>``. The
  file is MTPLX's own (``~/.mtplx/clients/claude-code/settings.json``) and
  only its ``env`` block is set. ``--settings`` sits above the user's and the
  project's settings files, so a gateway the user configured there cannot
  silently take this session elsewhere. A gateway credential is always set
  (``mtplx-local`` when the server has no key), because a base URL without
  one keeps the claude.ai login active and would send that login to the
  local server.
* Codex gets the ``mtplx`` provider through ``-c`` overrides on its command
  line (TOML values, one run only) and the key through an environment
  variable the provider names. No file is written.

Neither desktop app is targeted. The Claude desktop app reads a gateway only
from its app-wide third-party inference configuration (developer mode, every
session, a relaunch), so pointing it at MTPLX would take the user's whole app
off claude.ai. The Codex desktop app reads the user's ``~/.codex/config.toml``
for every session; changing its provider there would redirect the user's
ordinary Codex use. Both clients open as their own terminal programs instead.

Pure data: no MLX import, no server import, no subprocess at import time.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

AGENT_CLIENTS: tuple[str, ...] = ("claude-code", "codex")
LOCAL_API_KEY = "mtplx-local"

# Claude Code ---------------------------------------------------------------

CLAUDE_CODE_EXECUTABLE = "claude"
# Test and power-user override for every file this module writes (the
# settings file and the Terminal scripts); the default is ~/.mtplx.
CLIENTS_DIR_ENV = "MTPLX_AGENT_CLIENTS_DIR"
# Five minutes of headers-wait per attempt would end a long cold prefill on a
# small Mac; the server streams keep-alives but the headers wait is separate.
CLAUDE_CODE_API_TIMEOUT_MS = "3000000"
# Claude Code's own answer cap for a model it does not know is 32,000 tokens;
# an xhigh answer from a reasoning model runs past that. A quarter of the
# served window keeps most of the window for the conversation.
CLAUDE_CODE_DEFAULT_OUTPUT_TOKENS = 32_000
CLAUDE_CODE_MAX_OUTPUT_TOKENS_CAP = 128_000
# Variables in the user's shell that would take this session somewhere else
# or send their real credential to the local server.
CLAUDE_CODE_UNSET_ENV: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
)

# Codex ---------------------------------------------------------------------

CODEX_EXECUTABLE = "codex"
CODEX_PROVIDER_ID = "mtplx"
CODEX_API_KEY_ENV = "MTPLX_API_KEY"
# Codex adds a server-hosted web_search tool by default; a local server cannot
# run it and refuses the request, so the MTPLX session turns it off.
CODEX_WEB_SEARCH = "disabled"

INSTALL_HINTS: dict[str, str] = {
    "claude-code": "Install Claude Code from https://code.claude.com/docs/en/setup",
    "codex": "Install the Codex CLI from https://developers.openai.com/codex/cli",
}
DISPLAY_NAMES: dict[str, str] = {"claude-code": "Claude Code", "codex": "Codex"}


def normalize_client(name: str) -> str:
    value = str(name or "").strip().lower().replace("_", "-")
    if value in {"claude", "claude-code", "claudecode"}:
        return "claude-code"
    if value in {"codex", "codex-cli"}:
        return "codex"
    raise ValueError(f"unknown agent client {name!r}; choose claude-code or codex")


def claude_code_output_tokens(context_window: int | None) -> int | None:
    if not context_window or int(context_window) <= 0:
        return None
    return max(
        CLAUDE_CODE_DEFAULT_OUTPUT_TOKENS,
        min(CLAUDE_CODE_MAX_OUTPUT_TOKENS_CAP, int(context_window) // 4),
    )


def claude_code_env(
    *, base_url: str, model_id: str, context_window: int | None, api_key: str | None
) -> dict[str, str]:
    env = {
        "ANTHROPIC_BASE_URL": base_url.rstrip("/"),
        "ANTHROPIC_AUTH_TOKEN": api_key or LOCAL_API_KEY,
        "ANTHROPIC_MODEL": model_id,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model_id,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model_id,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
        "CLAUDE_CODE_SUBAGENT_MODEL": model_id,
        "API_TIMEOUT_MS": CLAUDE_CODE_API_TIMEOUT_MS,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if context_window and int(context_window) > 0:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(int(context_window))
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(claude_code_output_tokens(context_window))
    return env


def codex_config_overrides(
    *, base_url: str, context_window: int | None
) -> list[str]:
    """The ``-c key=value`` overrides, as TOML values, in a fixed order."""

    api_base = base_url.rstrip("/") + "/v1"
    provider = f"model_providers.{CODEX_PROVIDER_ID}"
    overrides = [
        f'model_provider="{CODEX_PROVIDER_ID}"',
        f'{provider}.name="MTPLX"',
        f"{provider}.base_url={json.dumps(api_base)}",
        f'{provider}.wire_api="responses"',
        f'{provider}.env_key="{CODEX_API_KEY_ENV}"',
        f"{provider}.requires_openai_auth=false",
        f'{provider}.http_headers={{ "x-mtplx-client" = "codex" }}',
        f'web_search="{CODEX_WEB_SEARCH}"',
    ]
    if context_window and int(context_window) > 0:
        overrides.append(f"model_context_window={int(context_window)}")
    return overrides


def build_plan(
    client: str,
    *,
    base_url: str,
    model_id: str,
    context_window: int | None = None,
    api_key: str | None = None,
    settings_path: str | None = None,
    executable: str | None = None,
) -> dict[str, Any]:
    """The launch plan: argv, env to set, env to remove, files to write.

    ``api_key`` is the key the server requires (None for an open localhost
    server). It travels in the environment or in an MTPLX-owned 0600 file,
    never on the command line.
    """

    client = normalize_client(client)
    if client == "claude-code":
        env = claude_code_env(
            base_url=base_url,
            model_id=model_id,
            context_window=context_window,
            api_key=api_key,
        )
        settings = str(settings_path or default_claude_code_settings_path())
        return {
            "client": client,
            "argv": [executable or CLAUDE_CODE_EXECUTABLE, "--settings", settings],
            "env": env,
            "unset_env": list(CLAUDE_CODE_UNSET_ENV),
            "files": {settings: json.dumps({"env": env}, indent=2, sort_keys=True) + "\n"},
        }
    argv = [executable or CODEX_EXECUTABLE]
    for override in codex_config_overrides(base_url=base_url, context_window=context_window):
        argv.extend(["-c", override])
    argv.extend(["-m", model_id])
    return {
        "client": client,
        "argv": argv,
        "env": {CODEX_API_KEY_ENV: api_key or LOCAL_API_KEY},
        "unset_env": [],
        "files": {},
    }


def clients_dir() -> Path:
    override = os.environ.get(CLIENTS_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".mtplx" / "clients"


def handoff_dir() -> Path:
    override = os.environ.get(CLIENTS_DIR_ENV)
    if override:
        return Path(override).expanduser() / "handoffs"
    return Path.home() / ".mtplx" / "handoffs"


def default_claude_code_settings_path() -> Path:
    return clients_dir() / "claude-code" / "settings.json"


def resolve_executable(client: str) -> str | None:
    """The copy the user's own terminal would run, else a known install path."""

    client = normalize_client(client)
    name = CLAUDE_CODE_EXECUTABLE if client == "claude-code" else CODEX_EXECUTABLE
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    for candidate in (
        home / ".local" / "bin" / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
        home / ".npm-global" / "bin" / name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def write_plan_files(plan: dict[str, Any]) -> list[str]:
    """Write the plan's MTPLX-owned files (0600). Returns their paths."""

    written: list[str] = []
    for raw_path, text in (plan.get("files") or {}).items():
        path = Path(raw_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(path, 0o600)
        written.append(str(path))
    return written


def shell_command(plan: dict[str, Any], *, workspace: str | None = None) -> str:
    """One line a user can paste in their own terminal (secrets included)."""

    parts: list[str] = []
    if workspace:
        parts.append(f"cd {shlex.quote(workspace)} &&")
    parts.append("env")
    for name in plan.get("unset_env") or ():
        parts.extend(["-u", name])
    for name, value in sorted((plan.get("env") or {}).items()):
        parts.append(f"{name}={shlex.quote(str(value))}")
    parts.append(" ".join(shlex.quote(str(arg)) for arg in plan["argv"]))
    return " ".join(parts)


def display_command(plan: dict[str, Any]) -> str:
    """The command with credentials masked, for logs and dry runs."""

    masked = dict(plan.get("env") or {})
    for name in ("ANTHROPIC_AUTH_TOKEN", CODEX_API_KEY_ENV):
        if name in masked and masked[name] != LOCAL_API_KEY:
            masked[name] = "<api key>"
    return shell_command({**plan, "env": masked})


def terminal_script(plan: dict[str, Any], *, workspace: str, executable: str) -> str:
    """The zsh script Terminal runs: cd, set the environment, exec the client.

    The executable is resolved when the script runs, so the user's own PATH
    picks the copy they would get by typing the name, and a missing client
    prints how to install it instead of an opaque error.
    """

    name = plan["argv"][0]
    lines = ["#!/bin/zsh", f"cd {shlex.quote(workspace)} || exit 1"]
    for unset in plan.get("unset_env") or ():
        lines.append(f"unset {unset}")
    for key, value in sorted((plan.get("env") or {}).items()):
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.append(f'_mtplx_bin="$(command -v {shlex.quote(name)} 2>/dev/null)"')
    lines.append(f'[[ -z "$_mtplx_bin" && -x {shlex.quote(executable)} ]] && _mtplx_bin={shlex.quote(executable)}')
    hint = INSTALL_HINTS[plan["client"]]
    lines.append(
        f'if [[ -z "$_mtplx_bin" ]]; then print -r -- {shlex.quote(hint)}; exit 127; fi'
    )
    lines.append(
        'exec "$_mtplx_bin" ' + " ".join(shlex.quote(str(arg)) for arg in plan["argv"][1:])
    )
    return "\n".join(lines) + "\n"


def open_in_terminal(
    plan: dict[str, Any], *, workspace: str, handoff_dir_override: Path | None = None
) -> dict[str, Any]:
    """Write the plan's files and a 0700 script, then open it in Terminal."""

    if sys.platform != "darwin":
        return {"ok": False, "error": "opening a terminal client needs macOS Terminal"}
    executable = resolve_executable(plan["client"]) or plan["argv"][0]
    write_plan_files(plan)
    directory = handoff_dir_override or handoff_dir()
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / f"open-{plan['client']}-{uuid.uuid4().hex}.command"
    fd = os.open(script, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(terminal_script(plan, workspace=workspace, executable=executable))
    try:
        completed = subprocess.run(
            ["/usr/bin/open", "-a", "Terminal", str(script)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc), "script": str(script)}
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": (completed.stderr or "").strip() or f"open exited {completed.returncode}",
            "script": str(script),
        }
    return {"ok": True, "script": str(script), "executable": executable}


# The fixture the app's Swift twin is compared against ------------------------

FIXTURE_CASES: tuple[dict[str, Any], ...] = (
    {"base_url": "http://127.0.0.1:8000", "model_id": "mtplx-qwen38-flash-next-optimized-speed", "context_window": 262144, "api_key": None},
    {"base_url": "http://127.0.0.1:8123", "model_id": "mtplx-qwen38-27b-optimized-speed", "context_window": 65536, "api_key": "sk-local-test"},
    {"base_url": "http://127.0.0.1:8000", "model_id": "mtplx-qwen35-4b-speed", "context_window": None, "api_key": None},
)
FIXTURE_SETTINGS_PATH = "<settings>"


def app_parity_fixture() -> dict[str, Any]:
    rows = []
    for case in FIXTURE_CASES:
        for client in AGENT_CLIENTS:
            plan = build_plan(client, settings_path=FIXTURE_SETTINGS_PATH, **case)
            rows.append({"inputs": {"client": client, **case}, "plan": plan})
    return {
        "version": 1,
        "generated_by": "scripts/write_agent_client_plans.py",
        "local_api_key": LOCAL_API_KEY,
        "rows": rows,
    }
