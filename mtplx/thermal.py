"""Opt-in thermal-control helpers for MTPLX.

The public contract is deliberately conservative: detect known fan-control
tools, run their documented/profile-style CLI commands when available, and
otherwise report clear installation instructions. This module never falls back
to spin loops or clock-anchor hacks.
"""

from __future__ import annotations

import json
import math
import os
import pwd
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator


PROFILE_LABELS = {
    "performance": "Performance",
    "max": "Max",
    "silent": "Silent",
}

# Real ThermalForge CLI — verified against
# https://github.com/ProducerGuy/ThermalForge (Apr 2026):
#   thermalforge max     → ramp fans to max
#   thermalforge auto    → restore Apple defaults
#   thermalforge status  → JSON
THERMALFORGE_TAP = "ProducerGuy/tap/thermalforge"

INSTALL_INSTRUCTIONS = {
    "thermalforge": "Install ThermalForge and ensure the thermalforge CLI is on PATH.",
    "tgpro": "Install TG Pro and ensure tgpro or tgpro-cli is on PATH.",
    "none": (
        "Run `mtplx max --install` to install ThermalForge automatically, or "
        "install TG Pro manually if you prefer. MTPLX will continue without "
        "fan control when --max is requested and no supported tool is present."
    ),
}


THERMALFORGE_FORBID_LIVE_ENV = "MTPLX_THERMALFORGE_FORBID_LIVE"
NO_LIVE_THERMALFORGE_ENV = "MTPLX_NO_LIVE_THERMALFORGE"
THERMAL_CONTROL_LOG_ENV = "MTPLX_THERMAL_CONTROL_LOG"
DEFAULT_THERMAL_CONTROL_LOG = "~/.mtplx/logs/thermal-control.log"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_LIVE_THERMAL_BINARIES = frozenset({"sudo", "thermalforge", "tgpro", "tgpro-cli"})
_THERMAL_AUDIT_LOCAL = threading.local()


def is_live_thermalforge_forbidden(env: Mapping[str, str] | None = None) -> bool:
    """Return True when live fan control is forbidden by environment guard."""
    source = os.environ if env is None else env
    for key in (THERMALFORGE_FORBID_LIVE_ENV, NO_LIVE_THERMALFORGE_ENV):
        raw = str(source.get(key, "")).strip().lower()
        if raw in _TRUTHY_ENV_VALUES:
            return True
    return False


def _is_thermalforge_or_sudo_command(command: Sequence[Any]) -> bool:
    if not command:
        return False
    head = os.path.basename(str(command[0])).strip().lower()
    if head in _LIVE_THERMAL_BINARIES:
        return True
    for token in command[1:]:
        base = os.path.basename(str(token)).strip().lower()
        if base in {"thermalforge", "tgpro", "tgpro-cli"}:
            return True
    return False


def _forbidden_receipt(**fields: Any) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "ok": False,
        "forbidden": True,
        "reason": "thermalforge_forbid_live",
        "message": (
            "Refused live ThermalForge control: "
            f"{THERMALFORGE_FORBID_LIVE_ENV} is set."
        ),
    }
    receipt.update(fields)
    return receipt


def thermal_control_log_path(path: str | Path | None = None) -> tuple[Path, bool]:
    """Return ``(resolved_path, is_redirected)`` for the JSONL fan audit log."""
    if path is not None:
        return (Path(path).expanduser(), True)
    env_override = os.environ.get(THERMAL_CONTROL_LOG_ENV, "").strip()
    if env_override:
        return (Path(env_override).expanduser(), True)
    return (Path(os.path.expanduser(DEFAULT_THERMAL_CONTROL_LOG)), False)


@contextmanager
def _suppress_nested_thermal_audit() -> Iterator[None]:
    depth = int(getattr(_THERMAL_AUDIT_LOCAL, "depth", 0))
    _THERMAL_AUDIT_LOCAL.depth = depth + 1
    try:
        yield
    finally:
        _THERMAL_AUDIT_LOCAL.depth = depth


def _thermal_audit_suppressed() -> bool:
    return int(getattr(_THERMAL_AUDIT_LOCAL, "depth", 0)) > 0


def _command_uses_sudo(command: Any) -> bool:
    if isinstance(command, (list, tuple)) and command:
        return os.path.basename(str(command[0])).strip().lower() == "sudo"
    return False


def _attempt_rc(attempt: Mapping[str, Any] | None, *, fallback_ok: bool = False) -> int | None:
    if isinstance(attempt, Mapping):
        rc = attempt.get("returncode")
        if isinstance(rc, int) and not isinstance(rc, bool):
            return rc
        if "ok" in attempt:
            return 0 if attempt.get("ok") else 1
    return 0 if fallback_ok else None


def _summary_rpm_and_mode(summary: Mapping[str, Any] | None) -> tuple[int | None, str | None]:
    if not isinstance(summary, Mapping) or not summary.get("ok"):
        return (None, None)
    fans = summary.get("fans")
    actuals: list[int] = []
    modes: list[str] = []
    if isinstance(fans, list):
        for fan in fans:
            if not isinstance(fan, Mapping):
                continue
            ac = fan.get("actual_rpm")
            if isinstance(ac, (int, float)) and not isinstance(ac, bool) and math.isfinite(float(ac)):
                actuals.append(int(round(float(ac))))
            md = fan.get("mode")
            if md is not None and str(md).strip():
                modes.append(str(md).strip().lower())
    rpm: int | None = None
    if actuals:
        rpm = int(round(sum(actuals) / len(actuals)))
    else:
        for key in ("actual_max_rpm", "max_rpm"):
            val = summary.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                rpm = int(round(float(val)))
                break
    mode: str | None = None
    if modes:
        auto_modes = {"auto", "automatic", "default", "system"}
        mode = "manual" if any(m not in auto_modes for m in modes) else "auto"
    return (rpm, mode)


def append_thermal_control_log(
    *,
    caller: str,
    action: str,
    use_sudo: bool,
    rc: int | None,
    rpm_before: int | None = None,
    rpm_after: int | None = None,
    temp_c: float | None = None,
    mode_after: str | None = None,
    log_path: str | Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> bool:
    """Append one single-line JSONL record for a real fan-control mutation.

    Skips writing when ``MTPLX_THERMALFORGE_FORBID_LIVE`` is truthy unless the
    caller explicitly redirected the log path via ``log_path`` or
    ``MTPLX_THERMAL_CONTROL_LOG``.
    """
    target, redirected = thermal_control_log_path(log_path)
    if is_live_thermalforge_forbidden() and not redirected:
        return False
    clean_rc = int(rc) if isinstance(rc, int) and not isinstance(rc, bool) else None
    clean_before = (
        int(round(float(rpm_before)))
        if isinstance(rpm_before, (int, float))
        and not isinstance(rpm_before, bool)
        and math.isfinite(float(rpm_before))
        else None
    )
    clean_after = (
        int(round(float(rpm_after)))
        if isinstance(rpm_after, (int, float))
        and not isinstance(rpm_after, bool)
        and math.isfinite(float(rpm_after))
        else None
    )
    clean_temp = (
        round(float(temp_c), 2)
        if isinstance(temp_c, (int, float))
        and not isinstance(temp_c, bool)
        and math.isfinite(float(temp_c))
        else None
    )
    record: dict[str, Any] = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "caller": str(caller),
        "action": str(action),
        "use_sudo": bool(use_sudo),
        "rc": clean_rc,
        "rpm_before": clean_before,
        "rpm_after": clean_after,
        "temp_c": clean_temp,
        "mode_after": str(mode_after) if mode_after is not None else None,
    }
    if extra:
        for key, value in extra.items():
            if key not in record:
                record[key] = value
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        return True
    except OSError:
        return False


def _run_probe(command: list[str], *, timeout_s: float = 3.0) -> dict[str, Any]:
    if is_live_thermalforge_forbidden() and _is_thermalforge_or_sudo_command(command):
        return _forbidden_receipt(
            command=command,
            returncode=None,
            stdout="",
            stderr=f"blocked by {THERMALFORGE_FORBID_LIVE_ENV}",
        )
    try:
        proc = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "ok": False,
        }
    return {
        "command": command,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "ok": proc.returncode == 0,
    }


# Unix sockets the ThermalForge privileged daemon listens on:
# - v0.2.0+: /var/run/thermalforge.sock (4-byte big-endian length-prefixed JSON
#   frames; matches ThermalForgeDaemon.socketPath)
# - v0.1.x:  /tmp/thermalforge.sock (newline-delimited text protocol)
# Reaching the daemon controls fans as root without sudo and without quitting
# the menu bar app.
THERMALFORGE_DAEMON_SOCKET = "/var/run/thermalforge.sock"
THERMALFORGE_LEGACY_DAEMON_SOCKET = "/tmp/thermalforge.sock"
_PROD_DAEMON_SOCKET_PATHS = frozenset(
    {THERMALFORGE_DAEMON_SOCKET, THERMALFORGE_LEGACY_DAEMON_SOCKET}
)
# Production checks require the daemon Unix socket at /var/run/thermalforge.sock
# to be a non-symlink S_ISSOCK inode owned by root (st_uid == 0), matching
# Swift's FanControlInstaller.isLiveDaemonSocket(at:). Unit tests pointing
# THERMALFORGE_DAEMON_SOCKET at a temporary socket skip the root-uid check
# unless _REQUIRE_ROOT_DAEMON_SOCKET is explicitly set to True.
_REQUIRE_ROOT_DAEMON_SOCKET: bool | None = None
THERMALFORGE_PROTOCOL_VERSION = 1
THERMALFORGE_MAX_REQUEST_BYTES = 4 * 1024
THERMALFORGE_MAX_RESPONSE_BYTES = 64 * 1024
_THERMALFORGE_HOLD_VERBS = frozenset({"max", "set", "setfan"})
_THERMALFORGE_NON_HOLD_VERBS = frozenset({"auto", "status", "state", "heartbeat", "version"})
_THERMALFORGE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?")

# Thread-local detach fence set by SmartFanController worker threads around
# hardware operations. Any retry or fallback auto-restore inside set_fan_rpm /
# set_thermal_profile / restore_thermal_profile_verified checks _hw_op_fenced()
# so once detach() increments _detach_epoch, no subsequent hardware write or
# fallback restore can fire on that worker thread.
_THERMAL_OP_FENCE = threading.local()


@contextmanager
def _hw_fence(predicate: Any) -> Iterator[None]:
    prev = getattr(_THERMAL_OP_FENCE, "predicate", None)
    _THERMAL_OP_FENCE.predicate = predicate
    try:
        yield
    finally:
        _THERMAL_OP_FENCE.predicate = prev


def _hw_op_fenced() -> bool:
    pred = getattr(_THERMAL_OP_FENCE, "predicate", None)
    if pred is None:
        return False
    try:
        return bool(pred())
    except Exception:
        return False


def _is_v2_socket_inode_valid(
    socket_path: str | None,
    *,
    require_root: bool | None = None,
) -> bool:
    """Validate a ThermalForge v0.2+ daemon Unix socket inode via ``lstat``.

    Mirrors Swift's ``FanControlInstaller.isLiveDaemonSocket(at:)``: refuses
    symlinks, regular files, missing paths, and (for production paths or when
    explicitly enabled) non-root-owned sockets so an unprivileged file can
    never spoof ThermalForge.
    """
    if not socket_path:
        return False
    try:
        st = os.lstat(socket_path)
    except OSError:
        return False
    if not stat.S_ISSOCK(st.st_mode):
        return False
    if require_root is not None:
        must_be_root = bool(require_root)
    elif _REQUIRE_ROOT_DAEMON_SOCKET is not None:
        must_be_root = bool(_REQUIRE_ROOT_DAEMON_SOCKET)
    else:
        must_be_root = socket_path in _PROD_DAEMON_SOCKET_PATHS
    if must_be_root and st.st_uid != 0:
        return False
    return True


def _recv_exact(sock: socket.socket, count: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _build_framed_request(command: str) -> dict[str, Any] | None:
    """Translate a ThermalForge daemon command string into a v0.2+ framed JSON
    ``DaemonRequest`` payload.

    Hold commands (``max``, ``set``, ``setfan``) set ``oneshot=True`` so the
    daemon records an unsupervised CLI hold rather than arming the 15-second
    menu-bar-app heartbeat watchdog. Non-hold commands (``auto``, ``status``,
    ``state``, ``heartbeat``, ``version``) set ``oneshot=False``.
    """
    parts = command.strip().split()
    if not parts:
        return None
    verb = parts[0].lower()
    args = parts[1:]
    if args and args[-1].lower() == "oneshot":
        args = args[:-1]

    if verb == "max" and not args:
        return {"v": THERMALFORGE_PROTOCOL_VERSION, "verb": "max", "oneshot": True}
    if verb == "set" and len(args) == 1:
        try:
            rpm = int(float(args[0]))
        except ValueError:
            return None
        return {
            "v": THERMALFORGE_PROTOCOL_VERSION,
            "verb": "set",
            "rpm": rpm,
            "oneshot": True,
        }
    if verb == "setfan" and len(args) == 2:
        try:
            fan = int(args[0])
            rpm = int(float(args[1]))
        except ValueError:
            return None
        return {
            "v": THERMALFORGE_PROTOCOL_VERSION,
            "verb": "setfan",
            "fan": fan,
            "rpm": rpm,
            "oneshot": True,
        }
    if verb in _THERMALFORGE_NON_HOLD_VERBS and not args:
        return {"v": THERMALFORGE_PROTOCOL_VERSION, "verb": verb, "oneshot": False}
    return None


def _daemon_socket_send_legacy(
    socket_path: str,
    command: str,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any] | None:
    """Send one newline-terminated command to a v0.1.x ThermalForge daemon socket."""
    if is_live_thermalforge_forbidden():
        return None
    if not _is_v2_socket_inode_valid(socket_path):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(socket_path)
            sock.sendall((command + "\n").encode())
            response = sock.recv(8192).decode(errors="replace").strip()
    except OSError:
        return None
    return {
        "ok": bool(response) and not response.lower().startswith("error"),
        "response": response,
        "command": ["<thermalforge-daemon-socket>", command],
        "protocol": "legacy",
        "socket_path": socket_path,
    }


def _daemon_socket_send_framed(
    socket_path: str,
    command: str,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any] | None:
    """Send one length-prefixed JSON frame to a v0.2+ ThermalForge daemon socket."""
    import json as _local_json

    if is_live_thermalforge_forbidden():
        return None
    if not _is_v2_socket_inode_valid(socket_path):
        return None
    req = _build_framed_request(command)
    if req is None:
        return None
    body = _local_json.dumps(req, separators=(",", ":")).encode("utf-8")
    if len(body) > THERMALFORGE_MAX_REQUEST_BYTES:
        return None
    frame = struct.pack(">I", len(body)) + body
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(socket_path)
            sock.sendall(frame)
            header = _recv_exact(sock, 4)
            if header is None:
                return None
            length = struct.unpack(">I", header)[0]
            if length == 0 or length > THERMALFORGE_MAX_RESPONSE_BYTES:
                if 0x20 <= header[0] <= 0x7E and req["verb"] != "max":
                    # Printable ASCII prefix: pre-v0.2 legacy daemon on this path.
                    return _daemon_socket_send_legacy(
                        socket_path, command, timeout_s=timeout_s
                    )
                return None
            raw_body = _recv_exact(sock, length)
            if raw_body is None:
                return None
    except OSError:
        return None
    try:
        payload = _local_json.loads(raw_body.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    ok = payload.get("ok") is True
    if ok:
        if payload.get("statusJSON") is not None:
            response_text = str(payload["statusJSON"])
        elif payload.get("version") is not None:
            response_text = str(payload["version"])
        elif payload.get("note"):
            response_text = f"ok ({payload['note']})"
        else:
            response_text = "ok"
    else:
        detail = payload.get("message") or payload.get("error") or "daemon error"
        response_text = f"error: {detail}"
    return {
        "ok": ok,
        "response": response_text,
        "command": ["<thermalforge-daemon-socket>", command],
        "protocol": "framed_v1",
        "socket_path": socket_path,
        "payload": payload,
    }


def _daemon_socket_send(command: str, *, timeout_s: float = 3.0) -> dict[str, Any] | None:
    """Send one command to the ThermalForge daemon socket.

    Prefers the ThermalForge v0.2+ daemon socket (``/var/run/thermalforge.sock``)
    speaking the length-prefixed JSON framed protocol, and falls back to the
    legacy v0.1.x newline-delimited socket (``/tmp/thermalforge.sock``) for
    backwards compatibility. Returns ``None`` when no daemon is reachable, so
    callers fall back to the CLI; otherwise ``{"ok": bool, "response": str,
    "command": [...]}``.
    """
    if is_live_thermalforge_forbidden():
        return None
    framed = _daemon_socket_send_framed(
        THERMALFORGE_DAEMON_SOCKET, command, timeout_s=timeout_s
    )
    if framed is not None:
        return framed
    if (
        THERMALFORGE_LEGACY_DAEMON_SOCKET
        and THERMALFORGE_LEGACY_DAEMON_SOCKET != THERMALFORGE_DAEMON_SOCKET
    ):
        # Legacy v0.1 daemons treat plain "max" as a supervised hold that reverts
        # after ~15s without heartbeats, so only send non-max commands to the
        # legacy socket unless the caller explicitly passed "oneshot".
        parts = command.strip().lower().split()
        if parts and (parts[0] != "max" or "oneshot" in parts[1:]):
            return _daemon_socket_send_legacy(
                THERMALFORGE_LEGACY_DAEMON_SOCKET, command, timeout_s=timeout_s
            )
    return None


def _parse_thermalforge_version(tool: dict[str, Any] | None) -> tuple[int, int, int] | None:
    if not isinstance(tool, dict):
        return None
    raw_version = tool.get("version")
    text = ""
    if isinstance(raw_version, dict):
        if not raw_version.get("ok"):
            return None
        text = str(raw_version.get("stdout") or "")
    elif isinstance(raw_version, str):
        text = raw_version
    match = _THERMALFORGE_VERSION_RE.search(text)
    if not match:
        return None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    return (major, minor, patch)


def _prefer_non_sudo_thermalforge_cli(tool: dict[str, Any] | None) -> bool:
    """True when plain ``thermalforge`` routes through a running privileged daemon.

    ThermalForge v0.1.5+ routes ``max`` / ``auto`` / ``set`` through its daemon
    without needing ``sudo`` (and ``auto`` no longer quits the menu bar app),
    with v0.2.0+ serving ``/var/run/thermalforge.sock``. When no daemon socket
    exists (for example MTPLX's own private ``~/.mtplx/bin/thermalforge`` build
    backed by ``/etc/sudoers.d/mtplx-thermalforge``), keep ``sudo -n`` first so
    commands succeed on the first attempt without a wasted non-root failure.
    """
    if THERMALFORGE_DAEMON_SOCKET and os.path.exists(THERMALFORGE_DAEMON_SOCKET):
        return True
    if (
        THERMALFORGE_LEGACY_DAEMON_SOCKET
        and os.path.exists(THERMALFORGE_LEGACY_DAEMON_SOCKET)
    ):
        parsed = _parse_thermalforge_version(tool)
        if parsed is not None and parsed >= (0, 1, 5):
            return True
    return False


def _version(path: str) -> dict[str, Any]:
    for args in (["--version"], ["version"]):
        result = _run_probe([path, *args])
        if result["ok"]:
            return result
    return _run_probe([path, "--help"])


MTPLX_THERMALFORGE_DIR = os.path.expanduser("~/.mtplx/bin")
MTPLX_THERMALFORGE_PATH = os.path.join(MTPLX_THERMALFORGE_DIR, "thermalforge")
BUNDLED_THERMALFORGE_ENV = "MTPLX_BUNDLED_THERMALFORGE"


def _find_thermalforge() -> str | None:
    """Locate a ``thermalforge`` binary in MTPLX's preferred order.

    1. ``~/.mtplx/bin/thermalforge`` — the copy MTPLX owns and installs. We
       prefer this so that anything external (an upstream installer with
       broken cwd handling, an OS update, ``brew uninstall``, etc.)
       cannot break MTPLX's fan control.
    2. ``shutil.which("thermalforge")`` — system PATH (typically
       ``/usr/local/bin/thermalforge`` from a manual install).
    """

    if os.path.isfile(MTPLX_THERMALFORGE_PATH) and os.access(MTPLX_THERMALFORGE_PATH, os.X_OK):
        return MTPLX_THERMALFORGE_PATH
    return shutil.which("thermalforge")


def _bundled_thermalforge_path() -> str | None:
    path = os.environ.get(BUNDLED_THERMALFORGE_ENV, "").strip()
    if not path:
        return None
    expanded = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
        return expanded
    return None


def _detect_v2_daemon_socket(*, timeout_s: float = 1.0) -> dict[str, Any] | None:
    """Detect a live, protocol-verified ThermalForge v0.2+ daemon socket.

    Unifies socket-only max-hold detection with Swift's
    ``FanControlInstaller.helperPresent(requireMaxHold: true)``: a live v0.2+
    framed socket (``/var/run/thermalforge.sock``) supports unsupervised
    ``max`` holds even when no standalone CLI executable is on PATH, whereas
    legacy v0.1 newline sockets (``/tmp/thermalforge.sock``) never qualify on
    their own.
    """
    socket_path = THERMALFORGE_DAEMON_SOCKET
    if (
        socket_path
        and os.path.lexists(socket_path)
        and not _is_v2_socket_inode_valid(socket_path)
    ):
        return None
    probe = _daemon_socket_send("version", timeout_s=timeout_s)
    version_text: str | None = None
    if probe is not None and probe.get("protocol") == "framed_v1" and probe.get("ok"):
        version_text = str(probe.get("response") or "0.2+")
    else:
        probe = _daemon_socket_send("status", timeout_s=timeout_s)
        if probe is not None and probe.get("protocol") == "framed_v1" and probe.get("ok"):
            payload = probe.get("payload") if isinstance(probe.get("payload"), dict) else {}
            version_text = str(payload.get("version") or "0.2+")
        else:
            return None
    return {
        "kind": "thermalforge",
        "path": None,
        "transport": "daemon_socket",
        "socket_path": probe.get("socket_path") or socket_path,
        "protocol": "framed_v1",
        "supports_max_hold": True,
        "version": {
            "ok": True,
            "command": probe.get("command") or ["<thermalforge-daemon-socket>", "version"],
            "returncode": 0,
            "stdout": version_text or "0.2+",
            "stderr": "",
        },
    }


def _resolve_live_detection(detection: dict[str, Any]) -> dict[str, Any]:
    """If cached/initial detection found no CLI tool, still probe for a live
    verified v0.2 daemon socket before bailing out."""
    if detection.get("selected"):
        return detection
    v2_daemon = _detect_v2_daemon_socket()
    if v2_daemon is None:
        return detection
    updated = dict(detection)
    updated["available"] = True
    updated["selected"] = v2_daemon
    updated["tools"] = [v2_daemon]
    updated["instructions"] = INSTALL_INSTRUCTIONS["thermalforge"]
    return updated


@lru_cache(maxsize=1)
def detect_thermal_control() -> dict[str, Any]:
    thermalforge = _find_thermalforge()
    tgpro = shutil.which("tgpro") or shutil.which("tgpro-cli")
    tools: list[dict[str, Any]] = []
    if thermalforge:
        tools.append(
            {
                "kind": "thermalforge",
                "path": thermalforge,
                "supports_max_hold": True,
                "version": _version(thermalforge),
            }
        )
    else:
        v2_daemon = _detect_v2_daemon_socket()
        if v2_daemon is not None:
            tools.append(v2_daemon)
    if tgpro:
        tools.append(
            {
                "kind": "tgpro",
                "path": tgpro,
                "supports_max_hold": True,
                "version": _version(tgpro),
            }
        )
    selected = tools[0] if tools else None
    selected_kind = selected["kind"] if selected else "none"
    return {
        "available": selected is not None,
        "selected": selected,
        "tools": tools,
        "instructions": INSTALL_INSTRUCTIONS[selected_kind],
        "clock_anchor_enabled": os.environ.get("MTPLX_GPU_CLOCK_ANCHOR") == "1",
        "clock_anchor_policy": "explicit experimental only; never used for product claims",
    }


def _profile_command_candidates(tool: dict[str, Any], profile: str) -> list[list[str]]:
    path = str(tool.get("path") or "").strip()
    if not path:
        return []
    kind = str(tool["kind"])
    if kind == "thermalforge":
        # Always try `sudo -n` BEFORE unprivileged `thermalforge` CLI fallback.
        # Unprivileged `thermalforge auto` discards SMC write failure and still
        # appends spurious "[FAN] Reset to Apple defaults" lines into
        # ~/Library/Logs/ThermalForge/. Verified daemon sockets are already
        # attempted directly before CLI candidates run.
        if profile in ("performance", "max"):
            return [
                ["sudo", "-n", path, "max"],
                [path, "max"],
            ]
        return [
            ["sudo", "-n", path, "auto"],
            [path, "auto"],
        ]
    if kind == "tgpro":
        # TG Pro CLI syntax is product-documented as best-effort across
        # versions; keep the original try-list.
        label = PROFILE_LABELS[profile]
        return [
            [path, "profile", label],
            [path, "set-profile", label],
            [path, "--profile", label],
        ]
    return []


def _status_command_candidates(tool: dict[str, Any]) -> list[list[str]]:
    path = str(tool.get("path") or "").strip()
    if not path:
        return []
    kind = str(tool["kind"])
    if kind == "thermalforge":
        # ThermalForge `status` already emits JSON.
        return [[path, "status"]]
    return [
        [path, "status", "--json"],
        [path, "status"],
        [path, "sensors", "--json"],
        [path, "sensors"],
    ]


def thermal_status() -> dict[str, Any]:
    detection = _resolve_live_detection(detect_thermal_control())
    selected = detection.get("selected")
    if not selected:
        return {"ok": False, "detection": detection, "status": None}
    attempts: list[dict[str, Any]] = []
    if str(selected.get("kind")) == "thermalforge":
        sock_res = _daemon_socket_send("status")
        if sock_res is not None:
            payload = (
                sock_res.get("payload")
                if isinstance(sock_res.get("payload"), dict)
                else {}
            )
            status_json = payload.get("statusJSON")
            if (
                status_json is None
                and sock_res.get("ok")
                and str(sock_res.get("response") or "").lstrip().startswith("{")
            ):
                status_json = str(sock_res["response"])
            sock_ok = (
                bool(sock_res.get("ok"))
                and sock_res.get("protocol") == "framed_v1"
                and status_json is not None
            )
            sock_attempt = {
                "command": sock_res["command"],
                "returncode": 0 if sock_ok else 1,
                "stdout": str(status_json) if status_json is not None else "",
                "stderr": "" if sock_ok else str(sock_res.get("response") or ""),
                "ok": sock_ok,
                "protocol": sock_res.get("protocol"),
                "socket_path": sock_res.get("socket_path"),
            }
            attempts.append(sock_attempt)
            if sock_ok:
                return {
                    "ok": True,
                    "detection": detection,
                    "status": sock_attempt,
                    "attempts": attempts,
                }
    attempts.extend(_run_probe(command) for command in _status_command_candidates(selected))
    first_ok = next((attempt for attempt in attempts if attempt["ok"]), None)
    return {
        "ok": first_ok is not None,
        "detection": detection,
        "status": first_ok,
        "attempts": attempts,
    }


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _min_or_none(values: list[int]) -> int | None:
    return min(values) if values else None


def _max_or_none(values: list[int]) -> int | None:
    return max(values) if values else None


def fan_summary() -> dict[str, Any]:
    """Best-effort fan-RPM summary, used to verify ``thermalforge max`` actually
    ramped the fans rather than silently no-op'ing.

    Returns ``{"ok": bool, "min_rpm": int|None, "max_rpm": int|None,
    "fans": [...]}``. ``ok`` is True when at least one fan reading was parsed.
    """

    status = thermal_status()
    if not status.get("ok"):
        return {"ok": False, "min_rpm": None, "max_rpm": None, "fans": [], "raw": status}
    raw_stdout = status.get("status", {}).get("stdout") or ""
    rpms: list[int] = []
    actual_rpms: list[int] = []
    target_rpms: list[int] = []
    capacity_rpms: list[int] = []
    fans: list[dict[str, Any]] = []
    try:
        import json as _json

        parsed = _json.loads(raw_stdout)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        # Real ThermalForge JSON shape (verified live against
        # `thermalforge status` on macOS, May 2026):
        #
        #   {"fans": [{"actual_rpm": 2315, "target_rpm": 2317,
        #              "min_rpm": 2317, "max_rpm": 7826, "mode": "auto",
        #              "index": 0}, ...], "temperatures": {...}}
        #
        # `actual_rpm` is what the fan is currently spinning at;
        # `target_rpm` is the daemon's setpoint; `max_rpm` / `min_rpm` are the
        # fan's hardware capacity envelope. We read `actual_rpm` first
        # (verifies real ramp), fall back to `target_rpm` (verifies
        # commanded ramp), and finally any flat `rpm` field for non-
        # ThermalForge tools.
        candidates = parsed.get("fans") or parsed.get("Fans") or []
        if isinstance(candidates, dict):
            candidates = list(candidates.values())
        for entry in candidates if isinstance(candidates, list) else []:
            if not isinstance(entry, dict):
                continue
            actual_int = _int_or_none(entry.get("actual_rpm"))
            target_int = _int_or_none(entry.get("target_rpm"))
            capacity_int = _int_or_none(entry.get("max_rpm"))
            fallback_int = (
                _int_or_none(entry.get("rpm"))
                if entry.get("rpm") is not None
                else _int_or_none(entry.get("RPM"))
                if entry.get("RPM") is not None
                else _int_or_none(entry.get("speed"))
            )
            rpm_int = actual_int if actual_int is not None else target_int
            if rpm_int is None:
                rpm_int = fallback_int
            if rpm_int is not None:
                rpms.append(rpm_int)
            if actual_int is not None:
                actual_rpms.append(actual_int)
            if target_int is not None:
                target_rpms.append(target_int)
            if capacity_int is not None:
                capacity_rpms.append(capacity_int)
            fans.append(
                {
                    "rpm": rpm_int,
                    "target_rpm": target_int,
                    "actual_rpm": actual_int,
                    "max_capacity_rpm": capacity_int,
                    "mode": entry.get("mode"),
                    "raw": entry,
                }
            )
    return {
        "ok": bool(rpms),
        "min_rpm": _min_or_none(rpms),
        "max_rpm": _max_or_none(rpms),
        "actual_min_rpm": _min_or_none(actual_rpms),
        "actual_max_rpm": _max_or_none(actual_rpms),
        "target_min_rpm": _min_or_none(target_rpms),
        "target_max_rpm": _max_or_none(target_rpms),
        "capacity_min_rpm": _min_or_none(capacity_rpms),
        "capacity_max_rpm": _max_or_none(capacity_rpms),
        "fans": fans,
        "raw": status,
    }


def soc_temperature_c() -> dict[str, Any]:
    """Best-effort SoC die temperature from the thermal tool's status JSON.

    ThermalForge's status payload carries a ``temperatures`` map of SMC
    sensors. The heat-soak bug class (#227) is a CPU-die soak, so prefer the
    hottest ``TC*`` (CPU cluster/die) sensor; fall back to the hottest
    plausible sensor of any name. Sensor names differ per Apple Silicon
    generation, so ``MTPLX_SMART_FAN_SOAK_SENSOR`` can pin an exact key.

    Returns ``{"ok": bool, "celsius": float|None, "sensor": str|None}``.
    ``ok`` is False whenever no usable die reading exists — callers must
    treat that as "no temperature data", never as "cool".
    """
    status = thermal_status()
    if not status.get("ok"):
        return {"ok": False, "celsius": None, "sensor": None}
    raw_stdout = status.get("status", {}).get("stdout") or ""
    try:
        import json as _json

        parsed = _json.loads(raw_stdout)
    except Exception:
        parsed = None
    temps = parsed.get("temperatures") if isinstance(parsed, dict) else None
    if not isinstance(temps, dict) or not temps:
        return {"ok": False, "celsius": None, "sensor": None}
    readings: dict[str, float] = {}
    for key, value in temps.items():
        try:
            celsius = float(value)
        except (TypeError, ValueError):
            continue
        # Discard sentinel / absent-sensor values (0, negatives, SMC junk).
        if 1.0 <= celsius <= 130.0:
            readings[str(key)] = celsius
    if not readings:
        return {"ok": False, "celsius": None, "sensor": None}
    pinned = os.environ.get("MTPLX_SMART_FAN_SOAK_SENSOR", "").strip()
    if pinned:
        if pinned in readings:
            return {"ok": True, "celsius": readings[pinned], "sensor": pinned}
        return {"ok": False, "celsius": None, "sensor": None}
    cpu_sensors = {key: val for key, val in readings.items() if key.upper().startswith("TC")}
    pool = cpu_sensors or readings
    sensor = max(pool, key=pool.get)
    return {"ok": True, "celsius": pool[sensor], "sensor": sensor}


# Fraction of a fan's reported capacity that proves a max/performance command
# has reached the controller. Some Macs report very different RPM envelopes, so
# use hardware capacity when available and keep the old absolute threshold only
# as a sensorless fallback.
FAN_RAMP_TARGET_FRACTION = 0.85
FAN_RAMP_FALLBACK_THRESHOLD_RPM = 4000


def _fan_max_capacity(fan: dict[str, Any]) -> int | None:
    """The fan's hardware max RPM, from the summary field or the raw status."""
    raw = fan.get("max_capacity_rpm") or (fan.get("raw") or {}).get("max_rpm")
    return _int_or_none(raw)


def _fan_target_is_ramped(fan: dict[str, Any]) -> bool:
    target_int = _int_or_none(fan.get("target_rpm"))
    if target_int is None:
        return False
    max_int = _fan_max_capacity(fan)
    if max_int and max_int > 0:
        return target_int >= int(max_int * FAN_RAMP_TARGET_FRACTION)
    return target_int >= FAN_RAMP_FALLBACK_THRESHOLD_RPM


def _fan_actual_is_ramped(
    fan: dict[str, Any],
    *,
    fraction: float = FAN_RAMP_TARGET_FRACTION,
) -> bool:
    actual_int = _int_or_none(fan.get("actual_rpm"))
    if actual_int is None:
        return False
    max_int = _fan_max_capacity(fan)
    if max_int and max_int > 0:
        return actual_int >= int(max_int * fraction)
    target_int = _int_or_none(fan.get("target_rpm"))
    if target_int and target_int > 0:
        return actual_int >= int(target_int * fraction)
    return actual_int >= FAN_RAMP_FALLBACK_THRESHOLD_RPM


def _ok_fans(summary: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Parsed fan rows when the summary is usable, else None."""
    if not summary.get("ok"):
        return None
    return summary.get("fans") or []


_AUTO_FAN_MODES = frozenset({"auto", "automatic", "default", "system"})


def _fan_indicates_max(fan: dict[str, Any]) -> bool:
    """True iff one fan row proves a max/high-RPM target rather than auto or low manual RPM."""

    mode = str(fan.get("mode") or "").strip().lower()
    if mode in _AUTO_FAN_MODES:
        return False
    if mode == "max":
        target_int = _int_or_none(fan.get("target_rpm"))
        return target_int is None or _fan_target_is_ramped(fan)
    return _fan_target_is_ramped(fan)


def _summary_indicates_max(summary: dict[str, Any]) -> bool:
    """Return True iff every parsed fan row proves fans are commanded to max.

    We check ``target_rpm`` rather than ``actual_rpm`` because the daemon
    sets the target instantly when ``thermalforge max`` is accepted, while
    actual RPM only catches up over ~15 seconds (Apple Silicon fans ramp at
    roughly 400 RPM/sec). Manual mode at a low intermediate RPM (e.g. 2500
    RPM from stepped Smart mode) is explicitly rejected: max requires a
    ramped target on every controllable fan.
    """

    fans = _ok_fans(summary)
    return bool(fans) and all(_fan_indicates_max(fan) for fan in fans)


def _summary_indicates_actual_ramp(
    summary: dict[str, Any],
    *,
    fraction: float = FAN_RAMP_TARGET_FRACTION,
) -> bool:
    fans = _ok_fans(summary)
    return bool(fans) and all(_fan_actual_is_ramped(fan, fraction=fraction) for fan in fans)


def _rpm_range(min_value: Any, max_value: Any) -> str:
    low = _int_or_none(min_value)
    high = _int_or_none(max_value)
    if low is None and high is None:
        return "unavailable"
    if low is None:
        return f"{high} RPM"
    if high is None or high == low:
        return f"{low} RPM"
    return f"{low}-{high} RPM"


def _summary_indicates_auto(summary: dict[str, Any]) -> bool:
    """Return True iff every parsed fan row is back on the automatic curve.

    When ``mode`` is reported by the controller, only explicit auto/system
    modes are accepted — manual mode at a low intermediate RPM (<4000 RPM)
    must never pass as restored. Target RPM is used only when a tool omits
    ``mode`` altogether.
    """

    fans = _ok_fans(summary)
    if not fans:
        return False
    for fan in fans:
        mode = str(fan.get("mode") or "").strip().lower()
        if mode:
            # ThermalForge may briefly keep reporting the previous max target
            # while mode has already flipped to auto; mode is authoritative.
            if mode in _AUTO_FAN_MODES:
                continue
            return False
        target_int = _int_or_none(fan.get("target_rpm"))
        if target_int is not None and target_int < FAN_RAMP_FALLBACK_THRESHOLD_RPM:
            continue
        return False
    return True


# How long a restore may take to show up in the fan rows before the reply
# that promised it is disbelieved (#201).
FAN_RESTORE_VERIFY_TIMEOUT_S = 3.0


def wait_for_auto_fans(
    *,
    timeout_s: float = FAN_RESTORE_VERIFY_TIMEOUT_S,
    poll_interval_s: float = 0.5,
) -> bool:
    """Poll the fan rows until every one reports the automatic curve.

    A daemon "ok" reply or a zero exit from ``thermalforge auto`` is a
    promise, not proof: a wedged or stale daemon can acknowledge without
    acting (#201). Only the fan rows say whether the restore happened. Returns
    False once ``timeout_s`` passes without a verified reading. Shared by the
    in-process restore path and the detached fan-restore sidecar.
    """

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if _hw_op_fenced():
            return False
        try:
            if _summary_indicates_auto(fan_summary()):
                return True
        except Exception:
            pass
        if time.monotonic() >= deadline or _hw_op_fenced():
            return False
        time.sleep(max(0.05, float(poll_interval_s)))


def set_thermal_profile_verified(
    profile: str,
    *,
    settle_seconds: float = 1.0,
    require_actual_ramp: bool = False,
    actual_ramp_timeout_s: float = 20.0,
    actual_ramp_poll_interval_s: float = 1.0,
    actual_ramp_fraction: float = FAN_RAMP_TARGET_FRACTION,
    log: Any = None,
) -> dict[str, Any]:
    """Set a fan profile and *prove* it took effect.

    ``log`` is an optional callable that receives one human-readable line per
    diagnostic step (e.g. ``print`` or a logger.info).

    Returns a dict with:
      ``ok``         True iff fans are confirmed ramped (or the profile was
                     ``silent``, where we don't verify upward motion).
      ``baseline``   ``fan_summary`` before the profile change.
      ``after``      ``fan_summary`` after waiting ``settle_seconds``.
      ``profile``    The profile we set.
      ``set_result`` Underlying set_thermal_profile() output.
      ``message``    Human-readable summary suitable for printing.
      ``actionable`` (when ``ok`` is False) Suggested next step for the user.
    """

    def _emit(line: str) -> None:
        if log is not None:
            try:
                log(line)
            except Exception:
                pass

    if is_live_thermalforge_forbidden():
        blocked_set = _forbidden_receipt(profile=profile, dry_run=False, attempts=[])
        return _forbidden_receipt(
            baseline=None,
            after=None,
            profile=profile,
            set_result=blocked_set,
        )

    detection = _resolve_live_detection(detect_thermal_control())
    if not detection.get("available"):
        return {
            "ok": False,
            "baseline": None,
            "after": None,
            "profile": profile,
            "set_result": {"ok": False, "detection": detection},
            "message": detection.get("instructions") or "no fan controller installed",
            "actionable": "run `mtplx max --install` to auto-install ThermalForge",
        }

    selected = detection["selected"]
    tool_kind = selected.get("kind")
    tool_path = selected.get("path") or selected.get("socket_path") or "<daemon-socket>"
    _emit(f"[max] fan tool: {tool_kind} ({tool_path})")

    baseline = fan_summary()
    if baseline.get("ok"):
        _emit(
            f"[max] baseline fans: min {baseline['min_rpm']} RPM, "
            f"max {baseline['max_rpm']} RPM"
        )
    else:
        _emit("[max] baseline fans: no reading (daemon may be inactive)")

    action_label = "max" if profile != "silent" else "auto"
    rpm_before, _ = _summary_rpm_and_mode(baseline)
    _emit(f"[max] running `{tool_kind} {action_label}`...")
    with _suppress_nested_thermal_audit():
        set_result = set_thermal_profile(profile)
    attempts = set_result.get("attempts") or []
    last_attempt = attempts[-1] if isinstance(attempts, list) and attempts else None
    cmd_used = set_result.get("command") or (
        last_attempt.get("command") if isinstance(last_attempt, Mapping) else None
    )
    used_sudo = _command_uses_sudo(cmd_used)
    rc_used = _attempt_rc(last_attempt, fallback_ok=bool(set_result.get("ok")))
    if not set_result.get("ok"):
        if not set_result.get("forbidden") and not set_result.get("cancelled"):
            append_thermal_control_log(
                caller="thermal.set_thermal_profile_verified",
                action=action_label,
                use_sudo=used_sudo,
                rc=rc_used,
                rpm_before=rpm_before,
                rpm_after=None,
                temp_c=None,
                mode_after=None,
            )
        return {
            "ok": False,
            "baseline": baseline,
            "after": None,
            "profile": profile,
            "set_result": set_result,
            "message": (
                f"`{tool_kind}` did not accept the command. "
                f"stderr: {(set_result.get('attempts') or [{}])[-1].get('stderr', '')}"
            ),
            "actionable": (
                "Do not run `sudo mtplx tune`; it changes the MTPLX user/cache "
                "context. Run `mtplx max --grant-sudo` once, or open "
                "/Applications/ThermalForge.app once and enable 'Launch at Login', "
                "or run `sudo thermalforge install` to (re)install the daemon. "
                "Then re-run `mtplx tune` as your normal user."
            ),
        }

    if profile == "silent":
        # Don't try to verify silent: fans may legitimately ease off slowly.
        after_silent = fan_summary()
        rpm_after, mode_after = _summary_rpm_and_mode(after_silent)
        append_thermal_control_log(
            caller="thermal.set_thermal_profile_verified",
            action=action_label,
            use_sudo=used_sudo,
            rc=rc_used,
            rpm_before=rpm_before,
            rpm_after=rpm_after,
            temp_c=None,
            mode_after=mode_after,
        )
        return {
            "ok": True,
            "baseline": baseline,
            "after": after_silent,
            "profile": profile,
            "set_result": set_result,
            "message": "fan profile restored",
        }

    if settle_seconds > 0:
        _emit(f"[max] waiting {settle_seconds:.1f}s for the daemon to update target RPM...")
        import time as _time

        _time.sleep(settle_seconds)

    after = fan_summary()
    if not _summary_indicates_max(after):
        rpm_after, mode_after = _summary_rpm_and_mode(after)
        append_thermal_control_log(
            caller="thermal.set_thermal_profile_verified",
            action=action_label,
            use_sudo=used_sudo,
            rc=rc_used,
            rpm_before=rpm_before,
            rpm_after=rpm_after,
            temp_c=None,
            mode_after=mode_after,
        )
        # Helpful failure message: include what we did read so the user can
        # see whether fans were genuinely ignored vs. just slow to ramp.
        target = ", ".join(
            f"fan{f.get('raw', {}).get('index', '?')}: target={f.get('target_rpm')} mode={f.get('mode')}"
            for f in (after.get("fans") or [])
        ) or "no fan readings"
        return {
            "ok": False,
            "baseline": baseline,
            "after": after,
            "profile": profile,
            "set_result": set_result,
            "message": (
                f"`{tool_kind} {profile}` was accepted but the fan daemon is "
                f"not commanding max. State: {target}"
            ),
            "actionable": (
                "open /Applications/ThermalForge.app once (this wakes the "
                "menu-bar app and confirms the daemon is talking), then re-run."
            ),
        }

    if require_actual_ramp:
        target_label = _rpm_range(after.get("target_min_rpm"), after.get("target_max_rpm"))
        _emit(f"[max] target accepted: {target_label}; waiting for actual fans to ramp...")
        deadline = time.monotonic() + max(0.0, float(actual_ramp_timeout_s))
        while not _summary_indicates_actual_ramp(after, fraction=float(actual_ramp_fraction)):
            if time.monotonic() >= deadline:
                break
            time.sleep(max(0.1, float(actual_ramp_poll_interval_s)))
            after = fan_summary()
        rpm_after, mode_after = _summary_rpm_and_mode(after)
        append_thermal_control_log(
            caller="thermal.set_thermal_profile_verified",
            action=action_label,
            use_sudo=used_sudo,
            rc=rc_used,
            rpm_before=rpm_before,
            rpm_after=rpm_after,
            temp_c=None,
            mode_after=mode_after,
        )
        if not _summary_indicates_actual_ramp(after, fraction=float(actual_ramp_fraction)):
            target_label = _rpm_range(after.get("target_min_rpm"), after.get("target_max_rpm"))
            actual_label = _rpm_range(after.get("actual_min_rpm"), after.get("actual_max_rpm"))
            return {
                "ok": False,
                "baseline": baseline,
                "after": after,
                "profile": profile,
                "set_result": set_result,
                "message": (
                    f"`{tool_kind} {profile}` was accepted and target is {target_label}, "
                    f"but actual fan RPM did not ramp before timeout. Actual: {actual_label}"
                ),
                "actionable": (
                    "run `mtplx max --status --json` and check ThermalForge fan "
                    "actual_rpm readings; MTPLX will not claim Max until the "
                    "hardware ramp is visible."
                ),
            }

        actual_label = _rpm_range(after.get("actual_min_rpm"), after.get("actual_max_rpm"))
        target_label = _rpm_range(after.get("target_min_rpm"), after.get("target_max_rpm"))
        _emit(f"[max] fans ramped: actual {actual_label}; target {target_label}")
        return {
            "ok": True,
            "baseline": baseline,
            "after": after,
            "profile": profile,
            "set_result": set_result,
            "message": f"fans ramped to max (actual {actual_label}; target {target_label})",
        }

    rpm_after, mode_after = _summary_rpm_and_mode(after)
    append_thermal_control_log(
        caller="thermal.set_thermal_profile_verified",
        action=action_label,
        use_sudo=used_sudo,
        rc=rc_used,
        rpm_before=rpm_before,
        rpm_after=rpm_after,
        temp_c=None,
        mode_after=mode_after,
    )
    target_label = _rpm_range(after.get("target_min_rpm"), after.get("target_max_rpm"))
    actual_label = _rpm_range(after.get("actual_min_rpm"), after.get("actual_max_rpm"))
    _emit(
        f"[max] fans commanded: target {target_label} (actual will catch "
        f"up over ~15s); current actual {actual_label}"
    )
    return {
        "ok": True,
        "baseline": baseline,
        "after": after,
        "profile": profile,
        "set_result": set_result,
        "message": f"fans commanded to max ({target_label} target)",
    }


def restore_thermal_profile_verified(
    *,
    log: Any = None,
    settle_timeout_s: float = 12.0,
    poll_interval_s: float = 1.0,
) -> dict[str, Any]:
    """Restore Apple-default fan control and prove the daemon accepted it.

    This is intentionally stricter than the old ``set_thermal_profile("silent")``
    cleanup path. Marker files are only safe to delete once we know the fan
    controller reports the automatic fan curve again.
    """

    def _emit(line: str) -> None:
        if log is not None:
            try:
                log(line)
            except Exception:
                pass

    if is_live_thermalforge_forbidden():
        return _forbidden_receipt(
            profile="silent",
            set_result=None,
            after=None,
        )
    if has_external_fan_lock():
        _emit("[max] external thermalforge-max.lock held; skipping reset to auto.")
        return {
            "ok": True,
            "preserved": True,
            "external_fan_lock": True,
            "profile": "performance",
            "set_result": None,
            "after": None,
            "message": "external thermalforge-max.lock held; fans kept at max",
        }
    if _hw_op_fenced():
        return {
            "ok": False,
            "cancelled": True,
            "profile": "silent",
            "set_result": None,
            "after": None,
            "message": "fan restore cancelled after detach",
        }
    _emit("[max] restoring fans to Apple auto curve...")
    with _suppress_nested_thermal_audit():
        set_result = set_thermal_profile("silent")
    if _hw_op_fenced():
        return {
            "ok": False,
            "cancelled": True,
            "profile": "silent",
            "set_result": set_result,
            "after": None,
            "message": "fan restore cancelled after detach",
        }
    deadline = time.monotonic() + max(0.0, float(settle_timeout_s))
    after = fan_summary()
    while bool(set_result.get("ok")) and not _summary_indicates_auto(after):
        if time.monotonic() >= deadline or _hw_op_fenced():
            break
        time.sleep(max(0.1, float(poll_interval_s)))
        after = fan_summary()
    ok = bool(set_result.get("ok")) and _summary_indicates_auto(after)
    attempts = set_result.get("attempts") or []
    last_attempt = attempts[-1] if isinstance(attempts, list) and attempts else None
    cmd_used = set_result.get("command") or (
        last_attempt.get("command") if isinstance(last_attempt, Mapping) else None
    )
    rpm_after, mode_after = _summary_rpm_and_mode(after)
    if not set_result.get("forbidden") and not set_result.get("cancelled"):
        append_thermal_control_log(
            caller="thermal.restore_thermal_profile_verified",
            action="auto",
            use_sudo=_command_uses_sudo(cmd_used),
            rc=_attempt_rc(last_attempt, fallback_ok=bool(set_result.get("ok"))),
            rpm_before=None,
            rpm_after=rpm_after,
            temp_c=None,
            mode_after="auto" if ok else mode_after,
        )
    message = "fan profile restored" if ok else "fan restore was attempted but not verified"
    if ok:
        _emit("[max] fans restored: mode=auto")
    else:
        _emit(f"[max] WARNING: {message}")
    return {
        "ok": ok,
        "profile": "silent",
        "set_result": set_result,
        "after": after,
        "message": message,
    }


def open_thermalforge_app() -> dict[str, Any]:
    """Best-effort `open /Applications/ThermalForge.app` to wake the menu-bar
    app, which in turn ensures the daemon is talking. Returns ``{"ok": ...}``.
    """

    if is_live_thermalforge_forbidden():
        return _forbidden_receipt()
    app_path = "/Applications/ThermalForge.app"
    if not os.path.isdir(app_path):
        return {"ok": False, "message": f"{app_path} not found"}
    try:
        subprocess.run(["open", "-g", app_path], check=False, timeout=5.0)
    except Exception as exc:
        return {"ok": False, "message": f"failed to open: {exc}"}
    return {"ok": True, "message": f"opened {app_path}"}


SUDOERS_FILE = "/etc/sudoers.d/mtplx-thermalforge"

# The one privileged step, shared by the terminal (``sudo``) and GUI
# (``security execute-with-privileges``) paths. It receives the finished,
# already-validated rule line and writes it to a temporary name that sudo
# ignores (sudoers.d skips file names containing a '.'), sets owner and
# mode, re-checks the fragment with visudo as root, and only then renames it
# into place. A rejected fragment is removed by the trap and never becomes
# live, so a bad rule can never take every sudo on the machine down with it.
_PRIVILEGED_SUDOERS_SCRIPT = r"""
set -eu
sudoers_file="$1"
rule_line="$2"
binary_path="$3"

case "$sudoers_file" in
  /etc/sudoers.d/*) ;;
  *) echo "refusing to write outside /etc/sudoers.d" >&2; exit 64 ;;
esac

case "$binary_path" in
  /*) ;;
  *) echo "thermalforge path must be absolute" >&2; exit 64 ;;
esac

if [ ! -x "$binary_path" ]; then
  echo "thermalforge binary is not executable: $binary_path" >&2
  exit 65
fi

tmp_file="${sudoers_file}.tmp.$$"
trap 'rm -f "$tmp_file"' EXIT

umask 077
printf '%s\n' "$rule_line" > "$tmp_file"
chown root:wheel "$tmp_file"
chmod 440 "$tmp_file"
/usr/sbin/visudo -c -f "$tmp_file" >/dev/null
mv "$tmp_file" "$sudoers_file"
trap - EXIT
"""

# Inside a sudoers command path these characters are accepted only when
# backslash-escaped, and the parser strips the backslash again, so escaping
# them yields exactly the on-disk path (sudo: plugins/sudoers/toke.l PATH
# token and toke_util.c SPECIAL()). An unescaped space is not a syntax
# error: it ends the command and turns the rest of the path into an
# argument, which visudo happily accepts.
_SUDOERS_PATH_ESCAPE = frozenset(", :=#")
# The escape character itself cannot appear in a path token; '*', '?', '[',
# ']' are wildcards when sudo matches a command, so a rule containing them
# would cover more than the one binary; quotes have no place in a binary
# path. These are refused rather than escaped.
_SUDOERS_PATH_REJECT = frozenset("\\*?[]\"'")
_SUDOERS_USER_RE = re.compile(r"[A-Za-z0-9_.][A-Za-z0-9_.-]*")

# Interactive sudo waits for a password; a non-interactive ``sudo -n`` either
# succeeds on cached credentials or fails at once. Both are bounded so a
# prompt nobody can see never wedges the caller.
SUDO_PROMPT_TIMEOUT_S = 180.0
SUDO_NONINTERACTIVE_TIMEOUT_S = 20.0


def sudoers_rule_for(user: str, binary_path: str) -> str:
    """Return the one-line sudoers rule granting ``user`` passwordless root for
    exactly ``binary_path`` (no trailing newline).

    Raises ``ValueError`` with a plain message when either value cannot be
    written safely.
    """

    if not _SUDOERS_USER_RE.fullmatch(user or ""):
        raise ValueError(f"the user name {user!r} cannot be written to a sudoers rule")
    if not binary_path.startswith("/"):
        raise ValueError("the thermalforge path must be absolute")
    for ch in binary_path:
        if ch in _SUDOERS_PATH_REJECT or not ch.isprintable() or (ch.isspace() and ch != " "):
            raise ValueError(
                f"the thermalforge path {binary_path!r} contains a character "
                "that cannot be written to a sudoers rule"
            )
    escaped = "".join(f"\\{ch}" if ch in _SUDOERS_PATH_ESCAPE else ch for ch in binary_path)
    return f"{user} ALL=(root) NOPASSWD: {escaped}"


def _current_user() -> str:
    for key in ("USER", "LOGNAME"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return ""


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, ValueError):
        return False


def _visudo_check_rule(rule_line: str) -> dict[str, Any]:
    """Parse ``rule_line`` with ``visudo -c -f`` on a temporary file we own.

    ``-f`` skips the owner and mode checks, so this needs no privilege and
    runs before any password prompt. It catches syntax errors only; the
    character rules in :func:`sudoers_rule_for` are what keep the command
    path intact.
    """

    visudo = shutil.which("visudo") or "/usr/sbin/visudo"
    fd, tmp_path = tempfile.mkstemp(prefix="mtplx-sudoers-", suffix=".check")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(rule_line + "\n")
        result = _run_probe([visudo, "-c", "-f", tmp_path], timeout_s=10.0)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    result["step"] = "visudo_check"
    return result


def _install_sudoers_rule_with_sudo(
    *,
    rule_line: str,
    binary_path: str,
    interactive: bool,
) -> dict[str, Any]:
    """Run the privileged install script through ``sudo``.

    With ``interactive`` false the call uses ``sudo -n`` and cannot prompt;
    it either rides cached credentials or fails immediately.
    """

    if is_live_thermalforge_forbidden():
        return _forbidden_receipt(step="sudo_install")
    command = ["sudo"]
    if not interactive:
        command.append("-n")
    command += ["/bin/sh", "-c", _PRIVILEGED_SUDOERS_SCRIPT, "sh", SUDOERS_FILE, rule_line, binary_path]
    timeout_s = SUDO_PROMPT_TIMEOUT_S if interactive else SUDO_NONINTERACTIVE_TIMEOUT_S
    try:
        proc = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "step": "sudo_install",
            "command": ["sudo", *([] if interactive else ["-n"]), "/bin/sh", "-c", "..."],
            "returncode": None,
            "stdout": "",
            "stderr": f"sudo did not finish within {int(timeout_s)} seconds",
        }
    except Exception as exc:
        return {
            "ok": False,
            "step": "sudo_install",
            "command": ["sudo", *([] if interactive else ["-n"]), "/bin/sh", "-c", "..."],
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }
    return {
        "ok": proc.returncode == 0,
        "step": "sudo_install",
        "command": ["sudo", *([] if interactive else ["-n"]), "/bin/sh", "-c", "..."],
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
    }


def _install_sudoers_rule_with_security(
    *,
    rule_line: str,
    binary_path: str,
) -> dict[str, Any]:
    if is_live_thermalforge_forbidden():
        return _forbidden_receipt(step="security_execute_with_privileges")
    security = shutil.which("security")
    if security is None and os.path.exists("/usr/bin/security"):
        security = "/usr/bin/security"
    if security is None:
        return {
            "ok": False,
            "step": "security_execute_with_privileges",
            "message": "macOS security tool was not found for GUI admin authorization.",
        }

    command = [
        security,
        "execute-with-privileges",
        "/bin/sh",
        "-c",
        _PRIVILEGED_SUDOERS_SCRIPT,
        "sh",
        SUDOERS_FILE,
        rule_line,
        binary_path,
    ]
    try:
        proc = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=300.0,
        )
    except Exception as exc:
        return {
            "ok": False,
            "step": "security_execute_with_privileges",
            "command": [security, "execute-with-privileges", "/bin/sh", "-c", "..."],
            "message": f"Admin authorization failed: {type(exc).__name__}: {exc}",
        }

    stderr = (proc.stderr or "").strip()
    stdout = (proc.stdout or "").strip()
    detail = stderr or stdout
    return {
        "ok": proc.returncode == 0,
        "step": "security_execute_with_privileges",
        "command": [security, "execute-with-privileges", "/bin/sh", "-c", "..."],
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "message": (
            "Passwordless sudoers rule installed with macOS admin authorization."
            if proc.returncode == 0
            else f"macOS admin authorization failed: {detail or f'exit {proc.returncode}'}"
        ),
    }


def install_passwordless_sudoers_rule(
    *,
    binary_path: str | None = None,
    streaming: bool = True,
) -> dict[str, Any]:
    """Install a sudoers rule allowing the current user to run ``thermalforge``
    without a password, so MTPLX's fan control doesn't prompt every server
    start (and the idle watchdog can ramp fans back up unattended).

    Why this is necessary: ThermalForge's privileged daemon does not fully
    proxy SMC fan-unlock writes; ``thermalforge max`` returns
    "Run with sudo." even with the daemon running. The sudoers rule scopes
    NOPASSWD to exactly the ``thermalforge`` binary, which is the minimum
    elevation needed for fan control.

    The rule is built and character-checked in Python, parsed by visudo on a
    temporary file we own, and only then handed to one privileged script
    that installs it atomically (see ``_PRIVILEGED_SUDOERS_SCRIPT``). Nothing
    unvalidated ever reaches ``/etc/sudoers.d``. ``streaming`` is accepted
    for existing callers; sudo prompts on the terminal itself in both modes.
    """

    # Grant exactly the binary the fan commands run. `mtplx max --grant-sudo`
    # used to default to the PATH copy while fan control ran MTPLX's own
    # ~/.mtplx/bin/thermalforge, so the grant never applied.
    if binary_path is None:
        binary_path = _find_thermalforge()
        if binary_path is None:
            return {
                "ok": False,
                "step": "locate_thermalforge",
                "message": "ThermalForge is not installed. Run `mtplx max --install` first.",
            }

    user = _current_user()
    try:
        rule_line = sudoers_rule_for(user, binary_path)
    except ValueError as exc:
        return {
            "ok": False,
            "step": "build_rule",
            "binary_path": binary_path,
            "message": f"Passwordless sudo was not configured: {exc}.",
        }

    # Check the rule before anything privileged runs, on a file we own.
    check = _visudo_check_rule(rule_line)
    if not check.get("ok"):
        return {
            "ok": False,
            "step": "visudo_check",
            "binary_path": binary_path,
            "rule": rule_line,
            "message": (
                "Passwordless sudo was not configured: visudo rejected the rule, "
                f"so nothing was installed. {(check.get('stderr') or '').strip()}"
            ).strip(),
            "steps": [check],
        }

    steps: list[dict[str, Any]] = [check]
    interactive = _stdin_is_tty()
    install = _install_sudoers_rule_with_sudo(
        rule_line=rule_line, binary_path=binary_path, interactive=interactive
    )
    steps.append(install)
    method = "sudo"
    if not install.get("ok"):
        # No terminal to type a password into (the GUI app, a piped or
        # background `mtplx start`), or sudo refused: ask through macOS's
        # admin authorization dialog instead of hanging on a prompt.
        security_result = _install_sudoers_rule_with_security(
            rule_line=rule_line, binary_path=binary_path
        )
        steps.append(security_result)
        method = "security_execute_with_privileges"
        if not security_result.get("ok"):
            parts = [f"Could not write {SUDOERS_FILE}."]
            sudo_said = (install.get("stderr") or "").strip()
            if sudo_said:
                parts.append(f"sudo said: {sudo_said}.")
            if security_result.get("message"):
                parts.append(str(security_result["message"]))
            if not interactive:
                parts.append("Run `mtplx max --grant-sudo` in a terminal to enter your password.")
            return {
                "ok": False,
                "step": "sudo_install",
                "binary_path": binary_path,
                "message": " ".join(parts),
                "steps": steps,
            }

    # Final sanity: passwordless sudo should now work for this exact binary.
    probe = _run_probe(["sudo", "-n", binary_path, "status"], timeout_s=5.0)
    steps.append({**probe, "step": "verify"})
    return {
        "ok": probe.get("ok", False),
        "step": "verify_passwordless",
        "method": method,
        "binary_path": binary_path,
        "rule": rule_line,
        "message": (
            "Passwordless sudo for thermalforge is configured."
            if probe.get("ok")
            else (
                "The sudoers rule was installed, but `sudo -n thermalforge status` "
                "still failed: " + (probe.get("stderr") or "").strip()
            )
        ),
        "steps": steps,
    }


def remove_passwordless_sudoers_rule(*, streaming: bool = True) -> dict[str, Any]:
    """Counterpart to ``install_passwordless_sudoers_rule`` for clean uninstall."""

    runner = _run_streaming if streaming else _run_probe
    if not os.path.exists(SUDOERS_FILE):
        return {"ok": True, "message": f"{SUDOERS_FILE} already absent"}
    result = runner(["sudo", "rm", "-f", SUDOERS_FILE], timeout_s=SUDO_PROMPT_TIMEOUT_S)
    return {
        "ok": result.get("ok", False),
        "message": (
            f"removed {SUDOERS_FILE}"
            if result.get("ok")
            else f"failed to remove {SUDOERS_FILE}"
        ),
        "result": result,
    }


# ---------- max-mode crash safety -------------------------------------------
#
# When `mtplx start --max` pins the fans, we also write a marker file with
# the pid that did the pinning. If that process dies *cleanly* (Ctrl-C,
# SIGTERM, normal exit) we run `thermalforge auto` and clear the marker. If
# it dies hard (kill -9, terminal slammed shut, OOM), the marker stays
# behind. The next MTPLX invocation detects the stale marker, sees the pid
# isn't running anymore, and restores fans automatically — so the user
# doesn't end up with a screaming Mac because of a previous crash.

import atexit  # noqa: E402  (deferred until after main module body)
import fcntl  # noqa: E402  (macOS process-wide marker coordination)
import json as _json  # noqa: E402  (avoid clashing with local json imports)
import secrets  # noqa: E402
import signal  # noqa: E402

_DEFAULT_MAX_MARKER_FILE = Path("~/.mtplx/max-active.json").expanduser()
MAX_MARKER_FILE = _DEFAULT_MAX_MARKER_FILE
MAX_SESSION_REASSERT_INTERVAL_S = 60.0
DEFAULT_RELOAD_HANDOFF_GRACE_S = 15.0
MAX_RELOAD_HANDOFF_GRACE_S = 60.0
_MAX_HOLD_HANDOFF_MODES = frozenset({"max", "overdrive", "performance"})


def _atomic_write_marker_unlocked(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(_json.dumps(payload))
            handle.flush()
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def reload_handoff_remaining_s(
    marker: Mapping[str, Any] | None = None,
    *,
    marker_path: str | Path | None = None,
    now: float | None = None,
) -> float:
    """Return remaining grace seconds on an active reload handoff, or ``0.0``."""
    record: Mapping[str, Any] | None = marker
    if record is None:
        target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
        try:
            loaded = _json.loads(target.read_text(encoding="utf-8"))
            record = loaded if isinstance(loaded, dict) else None
        except Exception:
            record = None
    if not isinstance(record, Mapping):
        return 0.0
    handoff = record.get("reload_handoff")
    if not isinstance(handoff, Mapping):
        return 0.0
    next_mode = str(handoff.get("next_mode") or "").strip().lower()
    if next_mode not in _MAX_HOLD_HANDOFF_MODES:
        return 0.0
    raw_exp = handoff.get("expires_at")
    if (
        isinstance(raw_exp, bool)
        or not isinstance(raw_exp, (int, float))
        or not math.isfinite(float(raw_exp))
    ):
        return 0.0
    ts = time.time() if now is None else float(now)
    remaining = float(raw_exp) - ts
    return remaining if remaining > 0.0 else 0.0


def has_external_fan_lock(lock_path: str | Path | None = None) -> bool:
    """True when an external process holds ``~/.mtplx/locks/thermalforge-max.lock``.

    Prevents ``OverdriveGovernor.stop()`` and ``MaxSession.stop()`` from
    dropping fans to ``auto`` during exclusive unattended max-fan runs.
    """
    override = (
        os.environ.get("MTPLX_FAN_LOCK_PATH", "").strip()
        or os.environ.get("MTPLX_EXTERNAL_FAN_LOCK_PATH", "").strip()
    )
    if lock_path is None and not override and os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    if os.environ.get("MTPLX_IGNORE_EXTERNAL_FAN_LOCK", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    target = (
        Path(lock_path)
        if lock_path is not None
        else (Path(override) if override else Path.home() / ".mtplx" / "locks" / "thermalforge-max.lock")
    )
    if not target.is_file():
        return False
    try:
        import fcntl as _fcntl

        fd = os.open(str(target), os.O_RDONLY)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            _fcntl.flock(fd, _fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
    except OSError:
        return False


DEFAULT_OVERDRIVE_FAN_LEASE_TTL_S = 150.0


def _overdrive_owner_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # OverdriveGovernor runs under the same UID as MaxSession; EPERM proves PID reuse by another UID.
        return False
    except OSError:
        return False


def set_overdrive_fan_owner(
    owner_pid: int | None = None,
    *,
    owner_token: str | None = None,
    ttl_seconds: float = DEFAULT_OVERDRIVE_FAN_LEASE_TTL_S,
    now: float | None = None,
    marker_path: str | Path | None = None,
) -> bool:
    """Record a leased ``OverdriveGovernor`` owner for manual fan re-assertion.

    Prevents a parent ``MaxSession`` 60s background thread from issuing paired
    duplicate ``thermalforge max`` commands while Overdrive owns fans.
    """
    pid = os.getpid() if owner_pid is None else int(owner_pid)
    ttl = float(ttl_seconds)
    if not math.isfinite(ttl) or ttl <= 0.0:
        ttl = DEFAULT_OVERDRIVE_FAN_LEASE_TTL_S
    ts = time.time() if now is None else float(now)
    target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
    if target == _DEFAULT_MAX_MARKER_FILE and os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    try:
        with _max_marker_lock(target):
            try:
                existing_raw = _json.loads(target.read_text(encoding="utf-8"))
                existing = dict(existing_raw) if isinstance(existing_raw, dict) else {}
            except Exception:
                existing = {}
            existing["overdrive_owner_pid"] = pid
            existing["overdrive_owner_expires_at"] = ts + ttl
            if owner_token is not None:
                existing["overdrive_owner_token"] = str(owner_token)
            else:
                existing.pop("overdrive_owner_token", None)
            _atomic_write_marker_unlocked(target, existing)
        return True
    except Exception:
        return False


def clear_overdrive_fan_owner(
    owner_pid: int | None = None,
    *,
    owner_token: str | None = None,
    marker_path: str | Path | None = None,
) -> bool:
    """Clear ``OverdriveGovernor`` fan ownership if held by ``owner_pid`` (and matching ``owner_token``)."""
    pid = os.getpid() if owner_pid is None else int(owner_pid)
    target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
    if target == _DEFAULT_MAX_MARKER_FILE and os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    try:
        with _max_marker_lock(target):
            if not target.exists():
                return False
            try:
                existing_raw = _json.loads(target.read_text(encoding="utf-8"))
                if not isinstance(existing_raw, dict):
                    return False
            except Exception:
                return False
            current = existing_raw.get("overdrive_owner_pid")
            if current is None or isinstance(current, bool) or int(current) != pid:
                return False
            if owner_token is not None and existing_raw.get("overdrive_owner_token") != str(owner_token):
                return False
            updated = dict(existing_raw)
            updated.pop("overdrive_owner_pid", None)
            updated.pop("overdrive_owner_token", None)
            updated.pop("overdrive_owner_expires_at", None)
            if not updated:
                target.unlink(missing_ok=True)
            else:
                _atomic_write_marker_unlocked(target, updated)
        return True
    except Exception:
        return False


def has_active_overdrive_fan_owner(
    marker: Mapping[str, Any] | None = None,
    *,
    marker_path: str | Path | None = None,
    now: float | None = None,
) -> bool:
    """True when a live ``OverdriveGovernor`` holds an unexpired fan lease."""
    loaded: Any
    if marker is not None:
        loaded = marker
    else:
        target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
        if target == _DEFAULT_MAX_MARKER_FILE and os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        try:
            loaded = _json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return False
    if not isinstance(loaded, Mapping):
        return False
    raw_pid = loaded.get("overdrive_owner_pid")
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
        return False
    raw_exp = loaded.get("overdrive_owner_expires_at")
    if (
        isinstance(raw_exp, bool)
        or not isinstance(raw_exp, (int, float))
        or not math.isfinite(float(raw_exp))
    ):
        return False
    ts = time.time() if now is None else float(now)
    if float(raw_exp) <= ts:
        return False
    return _overdrive_owner_pid_alive(raw_pid)


def has_active_reload_handoff(
    marker: Mapping[str, Any] | None = None,
    *,
    marker_path: str | Path | None = None,
    now: float | None = None,
) -> bool:
    """True while ``max-active.json`` holds an unexpired max/overdrive reload handoff."""
    return reload_handoff_remaining_s(marker, marker_path=marker_path, now=now) > 0.0


def arm_max_reload_handoff(
    *,
    next_mode: str = "max",
    grace_seconds: float = DEFAULT_RELOAD_HANDOFF_GRACE_S,
    handoff_token: str | None = None,
    marker_path: str | Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Arm a short-lived reload lease handoff in ``max-active.json``.

    Prevents ``OverdriveGovernor.stop()``, ``MaxSession.stop()``, and the
    detached sidecar from dropping fans to ``auto`` during a model/mode reload
    that immediately re-pins ``max`` or ``overdrive``. The grace window is
    bounded to ``MAX_RELOAD_HANDOFF_GRACE_S`` so a crashed reload still
    restores fans to Apple defaults once the token expires.
    """
    normalized_next = str(next_mode or "").strip().lower()
    if normalized_next not in _MAX_HOLD_HANDOFF_MODES:
        raise ValueError(
            f"reload handoff next_mode must be one of {sorted(_MAX_HOLD_HANDOFF_MODES)}, got {next_mode!r}"
        )
    grace = float(grace_seconds)
    if not math.isfinite(grace) or grace <= 0.0:
        raise ValueError("grace_seconds must be a finite positive number")
    grace = min(grace, MAX_RELOAD_HANDOFF_GRACE_S)
    token = str(handoff_token).strip() if handoff_token else secrets.token_hex(16)
    target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
    ts = time.time() if now is None else float(now)
    expires_at = ts + grace
    handoff = {
        "token": token,
        "next_mode": normalized_next,
        "armed_at": ts,
        "expires_at": expires_at,
        "armed_by_pid": os.getpid(),
    }
    with _max_marker_lock(target):
        try:
            existing_raw = _json.loads(target.read_text(encoding="utf-8"))
            existing = dict(existing_raw) if isinstance(existing_raw, dict) else {}
        except Exception:
            existing = {}
        existing["reload_handoff"] = handoff
        _atomic_write_marker_unlocked(target, existing)
    return {
        "ok": True,
        "token": token,
        "next_mode": normalized_next,
        "armed_at": ts,
        "expires_at": expires_at,
        "grace_seconds": grace,
        "marker_path": str(target),
    }


def clear_max_reload_handoff(
    *,
    handoff_token: str | None = None,
    marker_path: str | Path | None = None,
) -> bool:
    """Remove a pending ``reload_handoff`` entry from ``max-active.json``."""
    target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
    with _max_marker_lock(target):
        if not target.exists():
            return False
        try:
            existing_raw = _json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(existing_raw, dict):
                return False
        except Exception:
            return False
        handoff = existing_raw.get("reload_handoff")
        if not isinstance(handoff, dict):
            return False
        if handoff_token is not None and handoff.get("token") != handoff_token:
            return False
        updated = dict(existing_raw)
        updated.pop("reload_handoff", None)
        if not updated:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                return False
        else:
            _atomic_write_marker_unlocked(target, updated)
        return True


@contextmanager
def _max_marker_lock(marker_path: str | Path | None = None) -> Iterator[None]:
    """Serialize fan-owner handoffs across overlapping MTPLX processes."""

    handle = None
    try:
        target = Path(marker_path) if marker_path is not None else MAX_MARKER_FILE
        lock_path = Path(f"{target}.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except Exception:
        # Marker ownership is crash-safety, not permission to make `serve`
        # unusable on an unusual filesystem. The marker write below remains
        # best-effort, matching the historical behavior.
        if handle is not None:
            handle.close()
        handle = None
    try:
        yield
    finally:
        if handle is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            handle.close()


def _max_marker_owned_by(
    marker_path: str | Path | None,
    owner_token: str | None,
) -> bool:
    """True for legacy sidecars, or when the current lease is still theirs."""

    if not owner_token:
        return True
    if marker_path is None:
        return False
    try:
        loaded = _json.loads(Path(marker_path).read_text())
        return isinstance(loaded, dict) and loaded.get("owner_token") == owner_token
    except Exception:
        return False


def _write_max_marker(pid: int | None = None) -> str | None:
    if pid is None:
        pid = os.getpid()
    owner_token = secrets.token_hex(16)
    binary = None
    try:
        selected = detect_thermal_control().get("selected")
        if selected:
            binary = selected.get("path")
    except Exception:
        binary = None
    with _max_marker_lock():
        try:
            _atomic_write_marker_unlocked(
                MAX_MARKER_FILE,
                {
                    "pid": int(pid),
                    "owner_token": owner_token,
                    "started_at": time.time(),
                    "binary": binary or _find_thermalforge(),
                },
            )
            return owner_token
        except Exception:
            # Marker is best-effort; don't crash --max because we can't write it.
            return None


def _clear_max_marker_unlocked() -> None:
    if MAX_MARKER_FILE.exists():
        MAX_MARKER_FILE.unlink()


def _clear_max_marker() -> None:
    with _max_marker_lock():
        try:
            _clear_max_marker_unlocked()
        except Exception:
            pass


def _read_max_marker_unlocked() -> dict[str, Any] | None:
    if not MAX_MARKER_FILE.exists():
        return None
    loaded = _json.loads(MAX_MARKER_FILE.read_text())
    return loaded if isinstance(loaded, dict) else None


def _read_max_marker() -> dict[str, Any] | None:
    with _max_marker_lock():
        try:
            return _read_max_marker_unlocked()
        except Exception:
            return None


def check_and_recover_stale_max() -> dict[str, Any]:
    """Detect a marker left by a crashed --max session and restore fans.

    Returns ``{"recovered": bool, "stale_pid": int|None,
    "still_running": bool}``. Safe to call from any startup path; no-op when
    no marker exists.
    """

    # Hold the ownership lock through restore. A newer daemon waits here,
    # writes its own lease after Auto is confirmed, then commands Max; an old
    # cleanup can no longer land between those steps and undo the new pin.
    with _max_marker_lock():
        try:
            marker = _read_max_marker_unlocked()
        except Exception:
            marker = None
        if not marker:
            return {"recovered": False, "stale_pid": None, "still_running": False}
        stale_pid = marker.get("pid")
        if isinstance(stale_pid, int):
            try:
                os.kill(stale_pid, 0)
                return {
                    "recovered": False,
                    "stale_pid": stale_pid,
                    "still_running": True,
                }
            except OSError:
                pass  # process is gone, marker is stale
        if has_active_overdrive_fan_owner(marker):
            return {
                "recovered": False,
                "stale_pid": marker.get("overdrive_owner_pid"),
                "still_running": True,
            }
        if has_active_reload_handoff(marker):
            return {
                "recovered": False,
                "stale_pid": stale_pid,
                "still_running": False,
                "handoff_preserved": True,
            }
        restore = restore_thermal_profile_verified()
        if restore.get("ok"):
            try:
                _clear_max_marker_unlocked()
            except Exception:
                pass
        return {
            "recovered": bool(restore.get("ok")),
            "stale_pid": stale_pid,
            "still_running": False,
            "restore": restore,
            "marker_cleared": bool(restore.get("ok")),
        }


def _spawn_thermal_sidecar(owner_token: str | None = None) -> subprocess.Popen | None:
    """Launch a detached fan-restore watchdog.

    Required because closing a macOS Terminal window sends SIGHUP and
    waits ~5 s before SIGKILL. The signal handler we install in this
    process can take longer than that (the un-sudo'd
    ``thermalforge auto`` candidate can block on the daemon for up to
    15 s), so SIGKILL ends up landing while fans are still pinned. The
    sidecar runs in its own session, survives the parent's death, and
    issues ``sudo -n thermalforge auto`` the moment the parent
    disappears.
    """

    if is_live_thermalforge_forbidden():
        return None
    detection = detect_thermal_control()
    selected = detection.get("selected") if isinstance(detection, dict) else None
    if not selected:
        return None
    binary = str(selected.get("path") or "")
    if not binary:
        return None
    sidecar_module = "mtplx.thermal_sidecar"
    cmd = [
        sys.executable,
        "-m",
        sidecar_module,
        "--parent-pid",
        str(os.getpid()),
        "--binary",
        binary,
        "--marker",
        str(MAX_MARKER_FILE),
    ]
    if owner_token:
        cmd.extend(["--owner-token", owner_token])
    try:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except Exception:
        return None


def install_max_lifecycle_hooks() -> Any:
    """Wire signal handlers + atexit + a detached sidecar so fans always
    get restored when the parent process exits — including SIGKILL,
    terminal-close, OOM, and other uncatchable cases.

    Returns a callable that runs the in-process cleanup explicitly;
    callers should also invoke it from their own ``finally`` block as
    belt-and-suspenders alongside the sidecar.
    """

    owner_token = _write_max_marker()
    _sidecar = _spawn_thermal_sidecar(owner_token)
    cleaned_up = [False]

    def cleanup() -> dict[str, Any]:
        if cleaned_up[0]:
            return {"ok": True, "already_cleaned": True}
        cleaned_up[0] = True
        with _max_marker_lock():
            try:
                marker = _read_max_marker_unlocked()
            except Exception:
                marker = None
            if owner_token and (not marker or marker.get("owner_token") != owner_token):
                # A newer Max session owns the machine (or the user already
                # cleared our lease). Old cleanup must never switch it to Auto.
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "max_owner_changed",
                }
            if has_active_reload_handoff(marker):
                # Successor reload is pending; keep fans pinned at max and leave
                # the marker intact so the sidecar stays armed if the reload dies.
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "reload_handoff_active",
                }
            try:
                restore = restore_thermal_profile_verified()
            except Exception as exc:
                restore = {
                    "ok": False,
                    "error": str(exc),
                    "message": "fan restore raised",
                }
            if restore.get("ok"):
                try:
                    _clear_max_marker_unlocked()
                except Exception:
                    pass
        # The sidecar will notice the parent is gone and re-issue auto
        # too when this lease is still current. If another process has already
        # taken ownership, both cleanup paths leave its Max pin untouched.
        return restore

    def _signal_handler(signum: int, _frame: Any) -> None:
        cleanup()
        try:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        except Exception:
            os._exit(128 + int(signum))

    atexit.register(cleanup)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _signal_handler)
        except (ValueError, OSError):
            # signal.signal can only be called from the main thread of the
            # main interpreter; ignore in non-standard contexts (tests).
            pass
    cleanup.owner_token = owner_token  # type: ignore[attr-defined]
    return cleanup


class MaxSession:
    """Verified, crash-safe lifecycle for every user-facing ``--max`` path.

    Runs a lightweight background re-assert thread (default every 60s) calling
    ``set_thermal_profile_verified("performance")`` directly (never
    ``thermalforge watch``) so macOS ``thermalmonitord`` does not silently
    revert manual SMC fan holds to ``auto`` after ~3 minutes on M4/M5 Macs.
    """

    def __init__(
        self,
        *,
        log: Any = None,
        retry_open_app: bool = True,
        require_actual_ramp: bool = True,
        actual_ramp_timeout_s: float = 25.0,
        reassert_interval_s: float = MAX_SESSION_REASSERT_INTERVAL_S,
        reassert_settle_seconds: float = 0.3,
        reassert_suspended: bool = False,
        clock: Any = None,
    ) -> None:
        self.log = log
        self.retry_open_app = bool(retry_open_app)
        self.require_actual_ramp = bool(require_actual_ramp)
        self.actual_ramp_timeout_s = float(actual_ramp_timeout_s)
        self.reassert_interval_s = max(0.0, float(reassert_interval_s))
        self.reassert_settle_seconds = max(0.0, float(reassert_settle_seconds))
        self._clock = clock if clock is not None else time.monotonic
        self.cleanup: Any = None
        self.owner_token: str | None = None
        self.active = False
        self.reassert_count = 0
        self.last_reassert_at: float | None = None
        self._reassert_lock = threading.Lock()
        self._hw_lock = threading.Lock()
        self._initial_reassert_suspended = bool(reassert_suspended)
        self._reassert_suspended = bool(reassert_suspended)
        self._reassert_stop = threading.Event()
        self._reassert_thread: threading.Thread | None = None
        self.thermal: dict[str, Any] = {
            "enabled": False,
            "start": None,
            "verified": None,
            "restore": None,
            "reassert_count": 0,
            "last_reassert_at": None,
        }

    def _emit(self, line: str) -> None:
        if self.log is not None:
            try:
                self.log(line)
            except Exception:
                pass

    def _now(self) -> float:
        return float(self._clock())

    def _start_reassert_thread(self) -> None:
        if self.reassert_interval_s <= 0.0:
            return
        with self._reassert_lock:
            if self._reassert_thread is not None and self._reassert_thread.is_alive():
                return
            self._reassert_stop.clear()
            thread = threading.Thread(
                target=self._reassert_loop,
                name="mtplx-max-fan-reassert",
                daemon=True,
            )
            self._reassert_thread = thread
            thread.start()

    def suspend_reassert(self, suspended: bool = True) -> None:
        """Suspend or resume background Max re-assertion (serialized with in-flight calls)."""
        with self._hw_lock:
            self._reassert_suspended = bool(suspended)

    def _stop_reassert_thread(self, *, timeout_s: float | None = None) -> None:
        with self._reassert_lock:
            self._reassert_stop.set()
            thread = self._reassert_thread
            self._reassert_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)

    def _reassert_loop(self) -> None:
        while not self._reassert_stop.is_set():
            if self._reassert_stop.wait(self.reassert_interval_s):
                break
            if self._reassert_stop.is_set() or not self.active:
                break
            try:
                self.reassert_once()
            except Exception as exc:
                self._emit(f"[max] fan re-assert error: {exc}")

    def reassert_once(self) -> dict[str, Any]:
        """Re-assert ``max`` fans once while this session still owns the lease."""
        with self._hw_lock:
            if not self.active or self._reassert_stop.is_set():
                return {"ok": False, "skipped": True, "reason": "session_inactive"}
            if self._reassert_suspended:
                return {"ok": True, "skipped": True, "reason": "reassert_suspended"}
            if has_external_fan_lock():
                return {"ok": True, "skipped": True, "reason": "external_fan_lock"}
            if has_active_overdrive_fan_owner(marker_path=MAX_MARKER_FILE):
                return {"ok": True, "skipped": True, "reason": "overdrive_owns_fans"}
            if self.owner_token is not None:
                with _max_marker_lock():
                    if not _max_marker_owned_by(MAX_MARKER_FILE, self.owner_token):
                        return {"ok": True, "skipped": True, "reason": "max_owner_changed"}
            result = set_thermal_profile_verified(
                "performance",
                settle_seconds=self.reassert_settle_seconds,
                require_actual_ramp=False,
                log=self._emit,
            )
            if result.get("ok"):
                self.reassert_count += 1
                self.last_reassert_at = self._now()
                self.thermal["reassert_count"] = self.reassert_count
                self.thermal["last_reassert_at"] = self.last_reassert_at
            return result

    def start(self) -> bool:
        recovery = check_and_recover_stale_max()
        self.thermal["recovery"] = recovery
        if recovery.get("recovered"):
            self._emit(
                "[max] recovered fans from a previous --max session that did "
                f"not exit cleanly (stale pid {recovery.get('stale_pid')})"
            )
        elif recovery.get("handoff_preserved"):
            self._emit(
                "[max] adopted active reload handoff without resetting fans to auto"
            )
        elif recovery.get("restore") and not recovery.get("marker_cleared"):
            self._emit(
                "[max] WARNING: previous --max marker is stale, but fan restore "
                "could not be verified; leaving the marker for the next status check"
            )

        detection = _resolve_live_detection(detect_thermal_control())
        if not detection.get("available"):
            verified = set_thermal_profile_verified("performance", log=self._emit)
            self.thermal["verified"] = verified
            self.thermal["start"] = verified.get("set_result")
            return False

        # Install marker, signal hooks, and detached sidecar before commanding
        # max. That closes the small but important crash window during live
        # verification itself.
        self.cleanup = install_max_lifecycle_hooks()
        self.owner_token = getattr(self.cleanup, "owner_token", None)
        verified = set_thermal_profile_verified(
            "performance",
            log=self._emit,
            require_actual_ramp=self.require_actual_ramp,
            actual_ramp_timeout_s=self.actual_ramp_timeout_s,
        )
        if not verified.get("ok") and self.retry_open_app:
            self._emit(f"[max] FIRST ATTEMPT FAILED: {verified.get('message')}")
            actionable = verified.get("actionable")
            if actionable:
                self._emit(f"[max] trying recovery: {str(actionable).split('.')[0]}...")
            open_result = open_thermalforge_app()
            self.thermal["open_thermalforge_app"] = open_result
            if open_result.get("ok"):
                self._emit("[max] opened ThermalForge.app; retrying in 4s...")
                time.sleep(4.0)
                verified = set_thermal_profile_verified(
                    "performance",
                    log=self._emit,
                    require_actual_ramp=self.require_actual_ramp,
                    actual_ramp_timeout_s=self.actual_ramp_timeout_s,
                )

        self.thermal["verified"] = verified
        self.thermal["start"] = verified.get("set_result", {"ok": False})
        if not verified.get("ok"):
            self.stop()
            return False

        self.active = True
        self._reassert_suspended = bool(self._initial_reassert_suspended)
        self.last_reassert_at = self._now()
        self.thermal["enabled"] = True
        self.thermal["last_reassert_at"] = self.last_reassert_at
        self._start_reassert_thread()
        return True

    def stop(self) -> dict[str, Any]:
        self.active = False
        with self._reassert_lock:
            self._reassert_stop.set()
            thread = self._reassert_thread
            self._reassert_thread = None
        # Serialize cleanup behind any in-flight reassert_once() call so an
        # active Max write always finishes before Auto restore runs.
        with self._hw_lock:
            restore: dict[str, Any]
            if self.cleanup is not None:
                restore = self.cleanup()
            else:
                with _max_marker_lock():
                    try:
                        marker = _read_max_marker_unlocked()
                    except Exception:
                        marker = None
                    if has_active_reload_handoff(marker):
                        restore = {
                            "ok": True,
                            "skipped": True,
                            "reason": "reload_handoff_active",
                        }
                    else:
                        restore = restore_thermal_profile_verified(log=self._emit)
                        if restore.get("ok"):
                            _clear_max_marker_unlocked()
            self.thermal["restore"] = restore
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        return restore

    def __enter__(self) -> "MaxSession":
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self.active or self.cleanup is not None:
            self.stop()


_DESKTOP_MAC_MODEL_PREFIXES = ("MacStudio", "MacPro", "Macmini", "iMac")
_LAPTOP_MAC_MODEL_PREFIXES = ("MacBook",)
_DESKTOP_MAC_MODELS = frozenset(
    {
        "Mac13,1",
        "Mac13,2",
        "Mac14,3",
        "Mac14,8",
        "Mac14,12",
        "Mac14,13",
        "Mac14,14",
        "Mac15,4",
        "Mac15,5",
        "Mac15,14",
        "Mac16,2",
        "Mac16,3",
        "Mac16,9",
        "Mac16,10",
        "Mac16,11",
    }
)
_LAPTOP_MAC_MODELS = frozenset(
    {
        "Mac14,2",
        "Mac14,5",
        "Mac14,6",
        "Mac14,7",
        "Mac14,9",
        "Mac14,10",
        "Mac14,15",
        "Mac15,3",
        "Mac15,6",
        "Mac15,7",
        "Mac15,8",
        "Mac15,9",
        "Mac15,10",
        "Mac15,11",
        "Mac15,12",
        "Mac15,13",
        "Mac16,1",
        "Mac16,5",
        "Mac16,6",
        "Mac16,7",
        "Mac16,8",
        "Mac16,12",
        "Mac16,13",
        "Mac17,2",
        "Mac17,6",
        "Mac17,7",
    }
)


def _sysctl_hw_model() -> str:
    if sys.platform != "darwin":
        return ""
    probe = _run_probe(["/usr/sbin/sysctl", "-n", "hw.model"], timeout_s=1.0)
    return str(probe.get("stdout") or "").strip() if probe.get("ok") else ""


def _has_internal_battery() -> bool | None:
    if sys.platform != "darwin":
        return None
    probe = _run_probe(["/usr/bin/pmset", "-g", "batt"], timeout_s=1.0)
    stdout = str(probe.get("stdout") or "")
    if not probe.get("ok") or not stdout.strip():
        return None
    return "InternalBattery" in stdout


def is_desktop_mac() -> bool:
    """Return True on desktop Macs (Mac Studio / Mac Pro / Mac mini / iMac)."""
    override = (os.environ.get("MTPLX_DESKTOP_MAC") or "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        return True
    if override in {"0", "false", "no", "off"}:
        return False
    model = _sysctl_hw_model()
    if not model:
        return False
    if model in _DESKTOP_MAC_MODELS or any(
        model.startswith(prefix) for prefix in _DESKTOP_MAC_MODEL_PREFIXES
    ):
        return True
    if model in _LAPTOP_MAC_MODELS or any(
        model.startswith(prefix) for prefix in _LAPTOP_MAC_MODEL_PREFIXES
    ):
        return False
    has_batt = _has_internal_battery()
    return has_batt is False


# Bounded settle/poll window for manual intermediate RPM verification.
# Fast SMC readback returns immediately on the first poll (0 ms); a 1.5 s
# budget avoids false-negative rollbacks to Auto on slower SMC readback.
FAN_RPM_VERIFY_TIMEOUT_S = 1.5
FAN_RPM_VERIFY_POLL_INTERVAL_S = 0.15


def _clamped_fan_target_rpm(fan: dict[str, Any], target_rpm: int) -> int:
    """Expected setpoint for ``fan`` once ThermalForge clamps to its hardware envelope."""
    expected = int(target_rpm)
    raw = fan.get("raw") if isinstance(fan.get("raw"), dict) else {}
    low = _int_or_none(fan.get("min_capacity_rpm") or raw.get("min_rpm"))
    high = _fan_max_capacity(fan)
    if low is not None and low > 0:
        expected = max(expected, low)
    if high is not None and high > 0:
        expected = min(expected, high)
    return expected


def _verify_rpm_target(summary: dict[str, Any], target_rpm: int) -> bool:
    """Return True iff every controllable fan reports non-auto at its clamped target RPM."""
    fans = _ok_fans(summary)
    if not fans:
        return False
    for fan in fans:
        mode = str(fan.get("mode") or "").strip().lower()
        if mode in _AUTO_FAN_MODES:
            return False
        target = _int_or_none(fan.get("target_rpm"))
        if target is None:
            return False
        expected = _clamped_fan_target_rpm(fan, target_rpm)
        tol = max(250, int(0.12 * expected))
        if abs(target - expected) > tol:
            return False
    return True


def wait_for_rpm_target(
    target_rpm: int,
    *,
    timeout_s: float = FAN_RPM_VERIFY_TIMEOUT_S,
    poll_interval_s: float = FAN_RPM_VERIFY_POLL_INTERVAL_S,
) -> bool:
    """Poll fan status until every fan reflects ``target_rpm`` in manual mode."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if _hw_op_fenced():
            return False
        try:
            if _verify_rpm_target(fan_summary(), target_rpm):
                return True
        except Exception:
            pass
        now = time.monotonic()
        if now >= deadline or _hw_op_fenced():
            return False
        time.sleep(min(max(0.05, float(poll_interval_s)), deadline - now))


def set_fan_rpm(
    rpm: int,
    *,
    dry_run: bool = False,
    verify_timeout_s: float = FAN_RPM_VERIFY_TIMEOUT_S,
    verify_poll_interval_s: float = FAN_RPM_VERIFY_POLL_INTERVAL_S,
) -> dict[str, Any]:
    """Set manual target fan RPM via ThermalForge daemon socket or CLI.

    Verifies every controllable fan against its clamped target over a bounded
    settle window. If a manual write succeeded on the controller but
    verification fails across all attempts, restores Apple auto cleanly and
    reports ``hw_mutated`` / ``restore_verified`` so callers never abandon
    hardware pinned in manual mode.
    """
    target_rpm = max(1000, int(rpm))
    if not dry_run and is_live_thermalforge_forbidden():
        return _forbidden_receipt(
            rpm=target_rpm,
            dry_run=False,
            hw_mutated=False,
            restore=None,
            restore_verified=True,
            detection=None,
            attempts=[],
        )
    if not dry_run and has_external_fan_lock():
        return {
            "ok": True,
            "preserved": True,
            "external_fan_lock": True,
            "rpm": target_rpm,
            "dry_run": False,
            "hw_mutated": False,
            "restore": None,
            "restore_verified": True,
            "detection": None,
            "attempts": [],
            "message": "external thermalforge-max.lock held; fans kept at max",
        }
    detection = _resolve_live_detection(detect_thermal_control())
    selected = detection.get("selected")
    if not selected or str(selected.get("kind")) != "thermalforge":
        return {
            "ok": False,
            "unsupported_controller": True,
            "rpm": target_rpm,
            "dry_run": dry_run,
            "hw_mutated": False,
            "restore": None,
            "restore_verified": True,
            "detection": detection,
            "attempts": [],
            "message": "ThermalForge is required to set intermediate fan RPM.",
        }
    path = str(selected.get("path") or "").strip()
    if not path:
        commands: list[list[str]] = []
    else:
        # Always try `sudo -n` before unprivileged CLI fallback (direct daemon
        # socket is already tried first below).
        commands = [
            ["sudo", "-n", path, "set", str(target_rpm)],
            [path, "set", str(target_rpm)],
        ]
    if dry_run:
        return {
            "ok": True,
            "rpm": target_rpm,
            "dry_run": True,
            "hw_mutated": False,
            "restore": None,
            "restore_verified": True,
            "detection": detection,
            "command": (
                commands[0]
                if commands
                else ["<thermalforge-daemon-socket>", f"set {target_rpm}"]
            ),
            "attempts": [],
        }
    attempts: list[dict[str, Any]] = []
    wrote_manual = False
    if _hw_op_fenced():
        return {
            "ok": False,
            "cancelled": True,
            "rpm": target_rpm,
            "dry_run": False,
            "hw_mutated": False,
            "restore": None,
            "restore_verified": False,
            "detection": detection,
            "attempts": attempts,
            "message": "fan RPM write cancelled after detach",
        }
    sock_res = _daemon_socket_send(f"set {target_rpm}")
    if sock_res is not None:
        attempts.append(sock_res)
        if sock_res.get("ok"):
            wrote_manual = True
            if _hw_op_fenced():
                return {
                    "ok": False,
                    "cancelled": True,
                    "rpm": target_rpm,
                    "dry_run": False,
                    "hw_mutated": wrote_manual,
                    "restore": None,
                    "restore_verified": False,
                    "detection": detection,
                    "attempts": attempts,
                    "message": "fan RPM verification cancelled after detach",
                }
            verified = wait_for_rpm_target(
                target_rpm,
                timeout_s=verify_timeout_s,
                poll_interval_s=verify_poll_interval_s,
            )
            sock_res["verified"] = verified
            if verified:
                append_thermal_control_log(
                    caller="thermal.set_fan_rpm",
                    action=f"set:{target_rpm}",
                    use_sudo=False,
                    rc=0,
                    rpm_after=target_rpm,
                    mode_after="manual",
                )
                return {
                    "ok": True,
                    "rpm": target_rpm,
                    "dry_run": False,
                    "hw_mutated": True,
                    "restore": None,
                    "restore_verified": False,
                    "detection": detection,
                    "command": sock_res["command"],
                    "attempts": attempts,
                }
    for command in commands:
        if _hw_op_fenced():
            return {
                "ok": False,
                "cancelled": True,
                "rpm": target_rpm,
                "dry_run": False,
                "hw_mutated": wrote_manual,
                "restore": None,
                "restore_verified": False,
                "detection": detection,
                "attempts": attempts,
                "message": "fan RPM retry cancelled after detach",
            }
        result = _run_probe(command, timeout_s=15.0)
        attempts.append(result)
        if result.get("ok"):
            wrote_manual = True
            if _hw_op_fenced():
                return {
                    "ok": False,
                    "cancelled": True,
                    "rpm": target_rpm,
                    "dry_run": False,
                    "hw_mutated": wrote_manual,
                    "restore": None,
                    "restore_verified": False,
                    "detection": detection,
                    "attempts": attempts,
                    "message": "fan RPM verification cancelled after detach",
                }
            verified = wait_for_rpm_target(
                target_rpm,
                timeout_s=verify_timeout_s,
                poll_interval_s=verify_poll_interval_s,
            )
            result["verified"] = verified
            if verified:
                append_thermal_control_log(
                    caller="thermal.set_fan_rpm",
                    action=f"set:{target_rpm}",
                    use_sudo=_command_uses_sudo(command),
                    rc=_attempt_rc(result, fallback_ok=True),
                    rpm_after=target_rpm,
                    mode_after="manual",
                )
                return {
                    "ok": True,
                    "rpm": target_rpm,
                    "dry_run": False,
                    "hw_mutated": True,
                    "restore": None,
                    "restore_verified": False,
                    "detection": detection,
                    "command": command,
                    "attempts": attempts,
                }
    restore_result: dict[str, Any] | None = None
    restore_verified = not wrote_manual
    if wrote_manual:
        if _hw_op_fenced():
            return {
                "ok": False,
                "cancelled": True,
                "rpm": target_rpm,
                "dry_run": False,
                "hw_mutated": wrote_manual,
                "restore": None,
                "restore_verified": False,
                "detection": detection,
                "attempts": attempts,
                "message": "fan RPM fallback auto restore cancelled after detach",
            }
        # At least one manual write was accepted by the controller, yet
        # verification failed. Roll back to Apple auto immediately so
        # hardware is never left stranded in manual mode.
        try:
            restore_timeout = min(
                FAN_RESTORE_VERIFY_TIMEOUT_S,
                max(0.5, float(verify_timeout_s) * 2.0),
            )
            restore_result = restore_thermal_profile_verified(
                settle_timeout_s=restore_timeout,
                poll_interval_s=max(0.1, float(verify_poll_interval_s)),
            )
        except Exception as exc:
            restore_result = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "message": "auto rollback raised after failed RPM verification",
            }
        restore_verified = bool(restore_result.get("ok"))
    if attempts:
        last = attempts[-1]
        append_thermal_control_log(
            caller="thermal.set_fan_rpm",
            action=f"set:{target_rpm}",
            use_sudo=_command_uses_sudo(last.get("command") if isinstance(last, Mapping) else None),
            rc=_attempt_rc(last, fallback_ok=False),
            mode_after="auto" if (wrote_manual and restore_verified) else None,
        )
    return {
        "ok": False,
        "rpm": target_rpm,
        "dry_run": False,
        "hw_mutated": wrote_manual,
        "restore": restore_result,
        "restore_verified": restore_verified,
        "detection": detection,
        "attempts": attempts,
        "message": f"ThermalForge could not set fan speed to {target_rpm} RPM.",
    }


class SmartFanController:
    """Request-scoped stepped temperature-gated fan controller for Smart mode.

    Stays on Apple's quiet ``auto`` curve while a turn stays cool or short,
    ramps in smooth RPM steps as SoC temperature rises (with desktop vs laptop
    thresholds and 5C downward hysteresis), and restores ``auto`` cleanly
    after ``restore_delay_s`` (plus #227 heat-soak drain when ramped).

    Contracts preserved:
    - #127: ``detach()`` drains in-flight hardware writes and fences stale
      worker transitions via ``_detach_epoch`` so Smart never overrides Max.
    - #201: lifecycle hooks/sidecar are armed before any manual fan write,
      restore retries with backoff until verified on ``auto``, and leaked
      leases are reconciled when the engine activity probe stays idle.
    - #227: heat-soak release holds ramped fans until the CPU die cools below
      ``MTPLX_SMART_FAN_SOAK_RELEASE_C`` or the bounded hold cap expires.
    """

    _ACTUAL_RAMP_TIMEOUT_S = 30.0
    _ACTUAL_RAMP_POLL_INTERVAL_S = 1.0
    _WAIT_FOR_RESTORE_TIMEOUT_S = 30.0
    _DETACH_DRAIN_TIMEOUT_S = 20.0
    _ACTIVITY_POLL_INTERVAL_S = 5.0
    _ACTIVE_TEMP_POLL_S = 2.0
    _STEP_HYSTERESIS_C = 5.0
    _LAPTOP_STEPS = ((70.0, 0.55), (82.0, 0.80), (90.0, 1.0))
    _DESKTOP_STEPS = ((75.0, 0.45), (85.0, 0.70), (92.0, 1.0))
    _STEP_RETRY_BACKOFF_S = (5.0, 15.0, 30.0, 60.0)
    _RESTORE_RETRY_BACKOFF_S = (5.0, 15.0, 30.0, 60.0)
    _SOAK_PROBE_INTERVAL_S = 5.0

    def __init__(
        self,
        *,
        log: Any = None,
        restore_delay_s: float = 2.0,
        activity_probe: Any = None,
        sensorless_delay_s: float | None = None,
        desktop: bool | None = None,
    ) -> None:
        self.log = log
        self.restore_delay_s = max(0.0, float(restore_delay_s))
        self._activity_probe = activity_probe
        if sensorless_delay_s is None:
            try:
                sensorless_delay_s = float(
                    os.environ.get("MTPLX_SMART_FAN_SENSORLESS_DELAY_S", "8")
                )
            except ValueError:
                sensorless_delay_s = 8.0
        self._sensorless_delay_s = max(0.0, float(sensorless_delay_s))
        self._desktop_mac = bool(is_desktop_mac() if desktop is None else desktop)
        try:
            self._stale_lease_idle_s = max(
                0.0, float(os.environ.get("MTPLX_SMART_FAN_STALE_LEASE_S", "120"))
            )
        except ValueError:
            self._stale_lease_idle_s = 120.0
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._active_requests: set[str] = set()
        self._cleanup: Any | None = None
        self._generation = 0
        self._detach_epoch = 0
        self._hw_op_depth = 0
        self._hw_op_thread_id: int | None = None
        self._hw_dirty = False
        self._intermediate_unsupported = False
        self._requested_level = 0
        self._current_level = 0
        self._current_target_rpm: int | None = None
        self._active_started_at: float | None = None
        self._next_temp_probe_at: float | None = None
        self._last_active_temp_c: float | None = None
        self._last_active_sensor: str | None = None
        self._step_evaluated_generation = 0
        self._step_failed_generation: int | None = None
        self._step_failed_level: int | None = None
        self._step_failure_count = 0
        self._step_retry_at: float | None = None
        self._commanded_max = False
        self._target_verified = False
        self._actual_ramp_verified = False
        self._ramp_requested_at: float | None = None
        self._ramp_latency_s: float | None = None
        self._actual_ramp_latency_s: float | None = None
        self._ramp_attempts = 0
        self._ramp_failed_generation: int | None = None
        self._actual_poll_deadline: float | None = None
        self._next_actual_probe_at: float | None = None
        self._idle_since: float | None = None
        self._last_transition_at: float | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._restore_unverified = False
        self._restore_retry_at: float | None = None
        self._restore_failures = 0
        self._engine_idle_since: float | None = None
        self._next_activity_probe_at: float | None = None
        self._stale_leases_reconciled = 0
        try:
            self._soak_release_temp_c = float(
                os.environ.get("MTPLX_SMART_FAN_SOAK_RELEASE_C", "75")
            )
        except ValueError:
            self._soak_release_temp_c = 75.0
        try:
            self._soak_hold_cap_s = max(
                0.0, float(os.environ.get("MTPLX_SMART_FAN_SOAK_HOLD_CAP_S", "180"))
            )
        except ValueError:
            self._soak_hold_cap_s = 180.0
        self._soak_bypass = False
        self._soak_probe_failed = False
        self._soak_holding = False
        self._soak_holds = 0
        self._soak_last_temp_c: float | None = None
        self._soak_last_sensor: str | None = None
        self._soak_next_probe_at: float | None = None
        self._soak_release_reason: str | None = None
        self._worker: threading.Thread | None = None
        self._shutdown = False
        self._detaching_waiters = 0

    @property
    def _hw_op_in_flight(self) -> bool:
        return self._hw_op_depth > 0

    def _enter_hw_op_locked(self) -> None:
        if self._hw_op_depth == 0:
            self._hw_op_thread_id = threading.get_ident()
        self._hw_op_depth += 1

    def _exit_hw_op_locked(self) -> None:
        self._hw_op_depth = max(0, self._hw_op_depth - 1)
        if self._hw_op_depth == 0:
            self._hw_op_thread_id = None

    def _clear_step_failure_locked(self) -> None:
        self._step_failed_generation = None
        self._step_failed_level = None
        self._step_failure_count = 0
        self._step_retry_at = None

    def _emit(self, line: str) -> None:
        if self.log is not None:
            try:
                self.log(line)
            except Exception:
                pass

    def _steps(self) -> tuple[tuple[float, float], ...]:
        return self._DESKTOP_STEPS if self._desktop_mac else self._LAPTOP_STEPS

    def _desired_level_for_temp(self, temp_c: float, current_level: int) -> int:
        steps = self._steps()
        t1, t2, t3 = steps[0][0], steps[1][0], steps[2][0]
        hyst = self._STEP_HYSTERESIS_C
        if temp_c >= t3 or (current_level >= 3 and temp_c > t3 - hyst):
            return 3
        if temp_c >= t2 or (current_level >= 2 and temp_c > t2 - hyst):
            return 2
        if temp_c >= t1 or (current_level >= 1 and temp_c > t1 - hyst):
            return 1
        return 0

    def _target_rpm_for_level(self, level: int) -> int:
        fraction = self._steps()[max(0, min(2, level - 1))][1]
        summary = fan_summary()
        fans = _ok_fans(summary) or []
        lows: list[int] = []
        highs: list[int] = []
        for fan in fans:
            raw = fan.get("raw") if isinstance(fan.get("raw"), dict) else {}
            low = _int_or_none(raw.get("min_rpm"))
            high = _fan_max_capacity(fan)
            lows.append(low if low and low > 0 else 1100)
            highs.append(high if high and high > 0 else 4000)
        low_rpm = sum(lows) / len(lows) if lows else 1100.0
        high_rpm = sum(highs) / len(highs) if highs else 4000.0
        return max(1000, int(round(low_rpm + fraction * max(500.0, high_rpm - low_rpm))))

    def _ensure_lifecycle_hooks(self, expected_detach_epoch: int | None = None) -> bool:
        with self._lock:
            if expected_detach_epoch is not None and self._is_detached_locked(expected_detach_epoch):
                return False
            if self._cleanup is not None:
                return True
        try:
            check_and_recover_stale_max()
        except Exception as exc:
            with self._lock:
                if expected_detach_epoch is None or not self._is_detached_locked(expected_detach_epoch):
                    self._last_error = f"stale_recovery:{type(exc).__name__}: {exc}"
        with self._lock:
            if expected_detach_epoch is not None and self._is_detached_locked(expected_detach_epoch):
                return False
            needs_hooks = self._cleanup is None
        if needs_hooks:
            hooks = install_max_lifecycle_hooks()
            with self._lock:
                if expected_detach_epoch is not None and self._is_detached_locked(expected_detach_epoch):
                    return False
                if self._cleanup is None:
                    self._cleanup = hooks
        return True

    # -- public lease API (non-blocking) ---------------------------------

    def begin_request(self, request_id: str) -> dict[str, Any]:
        request_key = str(request_id or "request")
        with self._cond:
            if request_key in self._active_requests:
                return self._status_locked()
            was_idle = not self._active_requests
            self._active_requests.add(request_key)
            self._generation += 1
            self._idle_since = None
            self._engine_idle_since = None
            now = time.monotonic()
            if was_idle:
                self._active_started_at = now
                self._requested_level = 0
                self._clear_step_failure_locked()
            self._next_temp_probe_at = 0.0
            self._soak_bypass = False
            self._soak_probe_failed = False
            self._soak_holding = False
            self._soak_last_temp_c = None
            self._soak_last_sensor = None
            self._soak_next_probe_at = None
            self._soak_release_reason = None
            if not self._commanded_max and self._ramp_requested_at is None:
                self._ramp_requested_at = now
            self._ensure_worker_locked()
            self._cond.notify_all()
            return self._status_locked()

    def end_request(self, request_id: str, *, wait_for_restore: bool = False) -> dict[str, Any]:
        request_key = str(request_id or "request")
        with self._cond:
            self._active_requests.discard(request_key)
            self._generation += 1
            became_idle = not self._active_requests
            if became_idle:
                self._idle_since = time.monotonic()
                if wait_for_restore:
                    self._idle_since -= self.restore_delay_s
                    self._soak_bypass = True
            self._ensure_worker_locked()
            self._cond.notify_all()
            if not became_idle:
                return self._status_locked()
            if (
                not self._commanded_max
                and self._current_level == 0
                and self._cleanup is None
                and not self._hw_dirty
                and self._hw_op_depth == 0
            ):
                return self._status_locked()
        if wait_for_restore:
            self._wait_until_restored()
        return self.status()

    def restore_now(self, *, wait: bool = True) -> dict[str, Any]:
        with self._cond:
            self._active_requests.clear()
            self._generation += 1
            self._idle_since = time.monotonic() - self.restore_delay_s
            self._soak_bypass = True
            self._ensure_worker_locked()
            self._cond.notify_all()
        if wait:
            self._wait_until_restored()
        return self.status()

    def detach(
        self,
        timeout_s: float | None = None,
        *,
        wait_s: float | None = None,
    ) -> bool:
        """Drop all leases and pending fan work WITHOUT issuing new hardware commands.

        Drains any in-flight Smart hardware operation on another thread before
        returning so a caller switching directly to Max mode cannot be
        overwritten by a stale Smart write or restore.

        Returns ``True`` ONLY if every in-flight hardware operation drained
        cleanly before returning; returns ``False`` if ``timeout_s`` elapsed
        while a hardware write is still in flight (or if invoked re-entrantly
        from an active hardware operation thread).
        """
        if timeout_s is not None:
            drain_s = max(0.0, float(timeout_s))
        elif wait_s is not None:
            drain_s = max(0.0, float(wait_s))
        else:
            drain_s = self._DETACH_DRAIN_TIMEOUT_S
        with self._cond:
            self._active_requests.clear()
            self._generation += 1
            self._detach_epoch += 1
            self._requested_level = 0
            self._current_level = 0
            self._current_target_rpm = None
            self._active_started_at = None
            self._next_temp_probe_at = None
            self._commanded_max = False
            self._target_verified = False
            self._actual_ramp_verified = False
            self._clear_step_failure_locked()
            self._ramp_requested_at = None
            self._actual_poll_deadline = None
            self._next_actual_probe_at = None
            self._idle_since = None
            self._restore_unverified = False
            self._restore_retry_at = None
            self._restore_failures = 0
            self._engine_idle_since = None
            self._soak_bypass = False
            self._soak_probe_failed = False
            self._soak_holding = False
            self._soak_last_temp_c = None
            self._soak_last_sensor = None
            self._soak_next_probe_at = None
            self._soak_release_reason = None
            # Retain _hw_dirty and _cleanup until drain actually completes;
            # pause new worker actions while draining so a completing op is not
            # immediately followed by a new restore before we observe depth == 0.
            self._detaching_waiters += 1
            self._cond.notify_all()
            try:
                if drain_s > 0:
                    deadline = time.monotonic() + drain_s
                    my_tid = threading.get_ident()
                    while self._hw_op_depth > 0 and self._hw_op_thread_id != my_tid:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._cond.wait(timeout=remaining)
            finally:
                self._detaching_waiters = max(0, self._detaching_waiters - 1)
            if self._hw_op_depth == 0:
                self._hw_dirty = False
                self._cleanup = None
                self._cond.notify_all()
                return True
            # Drain timed out (or re-entrant call) while a hardware write is
            # still in flight: handoff failed, so retain Auto cleanup ownership
            # and keep _hw_dirty armed so verified Auto recovery runs once the
            # in-flight write exits instead of stranding fans at manual RPM.
            self._hw_dirty = True
            self._ensure_worker_locked()
            self._cond.notify_all()
            return False

    def wait_for_ramp(self, timeout_s: float = 10.0) -> bool:
        """Block until the worker has commanded a fan boost (True) or failed (False)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while True:
                if self._commanded_max or self._current_level > 0:
                    return True
                if (
                    self._ramp_failed_generation == self._generation
                    or self._step_failed_generation == self._generation
                ):
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return bool(self._commanded_max or self._current_level > 0)
                self._cond.wait(timeout=remaining)

    def wait_for_step(self, timeout_s: float = 5.0) -> int:
        """Wait until the current lease generation has evaluated its temperature step."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            target_gen = self._generation
            while self._step_evaluated_generation < target_gen:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._current_level
                self._cond.wait(timeout=remaining)
            return self._current_level

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        boost_active = bool(
            (self._commanded_max or self._current_level > 0) and self._target_verified
        )
        return {
            "active": boost_active,
            "active_count": len(self._active_requests),
            "active_requests": sorted(self._active_requests),
            "requested_level": self._requested_level,
            "current_level": self._current_level,
            "current_target_rpm": self._current_target_rpm,
            "profile_kind": "desktop" if self._desktop_mac else "laptop",
            "active_temp_c": self._last_active_temp_c,
            "commanded_max": bool(self._commanded_max),
            "target_verified": bool(self._target_verified),
            "actual_ramp_verified": bool(self._actual_ramp_verified),
            "ramp_latency_s": self._ramp_latency_s,
            "actual_ramp_latency_s": self._actual_ramp_latency_s,
            "ramp_attempts": self._ramp_attempts,
            "last_transition_at": self._last_transition_at,
            "last_error": self._last_error,
            "last_result": self._last_result,
            "restore_verified": not self._restore_unverified,
            "restore_failures": self._restore_failures,
            "stale_leases_reconciled": self._stale_leases_reconciled,
            "soak_release_temp_c": self._soak_release_temp_c,
            "soak_hold_cap_s": self._soak_hold_cap_s,
            "soak_holding": bool(self._soak_holding),
            "soak_holds": self._soak_holds,
            "soak_last_temp_c": self._soak_last_temp_c,
            "soak_last_sensor": self._soak_last_sensor,
            "soak_release_reason": self._soak_release_reason,
        }

    # -- worker machinery -------------------------------------------------

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="mtplx-smart-fan-worker",
            daemon=True,
        )
        self._worker.start()

    def _wait_until_restored(self) -> None:
        deadline = time.monotonic() + self._WAIT_FOR_RESTORE_TIMEOUT_S
        with self._cond:
            while (
                (
                    self._commanded_max
                    or self._current_level > 0
                    or self._cleanup is not None
                    or self._hw_dirty
                    or self._hw_op_depth > 0
                )
                and not self._active_requests
                and not self._shutdown
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._cond.wait(timeout=remaining)

    def _reconciler_enabled_locked(self) -> bool:
        return self._activity_probe is not None and self._stale_lease_idle_s > 0

    def _wait_capped_by_activity_probe_locked(self, timeout: float | None, now: float) -> None:
        if self._active_requests and self._reconciler_enabled_locked():
            probe_in = max(0.05, (self._next_activity_probe_at or now) - now)
            timeout = probe_in if timeout is None else min(timeout, probe_in)
        self._cond.wait(timeout=timeout)

    def _worker_loop(self) -> None:
        while True:
            action: str | None = None
            action_epoch = 0
            with self._cond:
                while action is None:
                    if self._shutdown:
                        return
                    if self._detaching_waiters > 0:
                        self._cond.wait()
                        continue
                    now = time.monotonic()
                    desired_active = bool(self._active_requests)
                    if (
                        desired_active
                        and self._reconciler_enabled_locked()
                        and now >= (self._next_activity_probe_at or 0.0)
                    ):
                        action = "probe_activity"
                        action_epoch = self._detach_epoch
                    elif desired_active:
                        if self._ramp_failed_generation == self._generation:
                            self._wait_capped_by_activity_probe_locked(None, now)
                            continue
                        next_temp = self._next_temp_probe_at or 0.0
                        if now >= next_temp:
                            action = "step_active"
                            action_epoch = self._detach_epoch
                        elif (
                            self._commanded_max
                            and not self._actual_ramp_verified
                            and self._actual_poll_deadline is not None
                            and now >= (self._next_actual_probe_at or 0.0)
                        ):
                            action = "probe_actual"
                            action_epoch = self._detach_epoch
                        else:
                            waits = [max(0.01, next_temp - now)]
                            if (
                                self._commanded_max
                                and not self._actual_ramp_verified
                                and self._actual_poll_deadline is not None
                            ):
                                waits.append(
                                    max(0.05, (self._next_actual_probe_at or now) - now)
                                )
                            self._wait_capped_by_activity_probe_locked(min(waits), now)
                    elif (
                        not desired_active
                        and (
                            self._commanded_max
                            or self._current_level > 0
                            or self._cleanup is not None
                            or self._hw_dirty
                        )
                    ):
                        if self._idle_since is None:
                            self._idle_since = now
                        remaining = self._idle_since + self.restore_delay_s - now
                        if remaining > 0:
                            self._cond.wait(timeout=remaining)
                        else:
                            soak = self._soak_decision_locked(now)
                            if soak == "probe":
                                action = "probe_soak"
                                action_epoch = self._detach_epoch
                            elif soak == "hold":
                                hold_until = min(
                                    self._soak_next_probe_at or now,
                                    self._idle_since + self._soak_hold_cap_s,
                                )
                                self._cond.wait(timeout=max(0.05, hold_until - now))
                            else:
                                action = "restore"
                                action_epoch = self._detach_epoch
                    elif not desired_active and self._restore_unverified:
                        retry_in = (self._restore_retry_at or now) - now
                        if retry_in <= 0:
                            action = "restore"
                            action_epoch = self._detach_epoch
                        else:
                            self._cond.wait(timeout=max(0.05, retry_in))
                    else:
                        self._wait_capped_by_activity_probe_locked(None, now)
            if action == "step_active":
                self._do_step_active(expected_detach_epoch=action_epoch)
            elif action == "ramp":
                self._do_ramp(expected_detach_epoch=action_epoch)
            elif action == "restore":
                self._do_restore(expected_detach_epoch=action_epoch)
            elif action == "probe_actual":
                self._do_probe_actual(expected_detach_epoch=action_epoch)
            elif action == "probe_activity":
                self._do_probe_activity(expected_detach_epoch=action_epoch)
            elif action == "probe_soak":
                self._do_probe_soak(expected_detach_epoch=action_epoch)

    def _soak_decision_locked(self, now: float) -> str:
        if not self._commanded_max and self._current_level == 0:
            return "restore"  # stayed on auto or unverified write: restore immediately
        if (
            self._soak_bypass
            or self._soak_probe_failed
            or self._soak_release_temp_c <= 0
            or self._soak_hold_cap_s <= 0
        ):
            return "restore"
        if self._idle_since is not None and now >= self._idle_since + self._soak_hold_cap_s:
            self._soak_release_reason = "hold_cap"
            return "restore"
        if (
            self._soak_last_temp_c is not None
            and self._soak_last_temp_c <= self._soak_release_temp_c
        ):
            self._soak_release_reason = "cooled"
            return "restore"
        if now >= (self._soak_next_probe_at or 0.0):
            return "probe"
        return "hold"

    def _is_stale_generation_locked(self, generation: int) -> bool:
        return (
            self._generation != generation
            or self._shutdown
            or not self._active_requests
        )

    def _is_detached_locked(self, detach_epoch: int) -> bool:
        return self._detach_epoch != detach_epoch or self._shutdown

    def _is_detached(self, detach_epoch: int) -> bool:
        with self._lock:
            return self._is_detached_locked(detach_epoch)

    def _do_step_active(self, *, expected_detach_epoch: int | None = None) -> None:
        with self._lock:
            generation = self._generation
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                return
            current_level = self._current_level
            intermediate_unsupported = self._intermediate_unsupported
            active_started_at = self._active_started_at or time.monotonic()
            self._active_started_at = active_started_at
        try:
            reading = soc_temperature_c()
        except Exception:
            reading = {"ok": False, "celsius": None, "sensor": None}
        now = time.monotonic()
        with self._lock:
            if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                return
        if reading.get("ok") and reading.get("celsius") is not None:
            temp_c = float(reading["celsius"])
            sensor = reading.get("sensor")
            desired_level = self._desired_level_for_temp(temp_c, current_level)
            target_level = (
                3 if (desired_level > 0 and intermediate_unsupported) else desired_level
            )
            if target_level == current_level:
                with self._cond:
                    if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                        return
                    self._last_active_temp_c = temp_c
                    self._last_active_sensor = sensor
                    self._requested_level = desired_level
                    if desired_level == 0:
                        self._clear_step_failure_locked()
                    self._step_evaluated_generation = max(
                        self._step_evaluated_generation, generation
                    )
                    self._next_temp_probe_at = now + self._ACTIVE_TEMP_POLL_S
                    self._cond.notify_all()
                return
            if target_level == 3:
                with self._lock:
                    if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                        return
                    self._last_active_temp_c = temp_c
                    self._last_active_sensor = sensor
                    self._requested_level = desired_level
                    self._clear_step_failure_locked()
                self._do_ramp(
                    expected_generation=generation,
                    expected_detach_epoch=detach_epoch,
                )
                with self._cond:
                    if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                        return
                    self._step_evaluated_generation = max(
                        self._step_evaluated_generation, generation
                    )
                    self._next_temp_probe_at = time.monotonic() + self._ACTIVE_TEMP_POLL_S
                    self._cond.notify_all()
                return
            if target_level in (1, 2):
                with self._cond:
                    if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                        return
                    # Back off retries for the same failed intermediate level
                    # without stopping temperature polling or blocking escalation
                    # to a higher level (especially level-3 max).
                    if (
                        self._step_failed_level == target_level
                        and self._step_retry_at is not None
                        and now < self._step_retry_at
                    ):
                        self._last_active_temp_c = temp_c
                        self._last_active_sensor = sensor
                        self._requested_level = desired_level
                        self._step_failed_generation = generation
                        self._step_evaluated_generation = max(
                            self._step_evaluated_generation, generation
                        )
                        self._next_temp_probe_at = now + self._ACTIVE_TEMP_POLL_S
                        self._cond.notify_all()
                        return
                    initial_try = (
                        self._step_failed_level != target_level
                        or self._step_failure_count == 0
                    )
                rpm = self._target_rpm_for_level(target_level)
                res: dict[str, Any] = {"ok": False}
                err: str | None = None
                with self._lock:
                    if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                        return
                    self._enter_hw_op_locked()
                try:
                    with _hw_fence(lambda: self._is_detached(detach_epoch)):
                        # Arm lifecycle hooks/sidecar BEFORE issuing any manual fan
                        # write so SIGKILL or an unverified write can never leave
                        # hardware pinned in manual mode without a cleanup owner.
                        if not self._ensure_lifecycle_hooks(detach_epoch):
                            return
                        max_attempts = 2 if initial_try else 1
                        for _attempt in range(max_attempts):
                            with self._lock:
                                if (
                                    self._is_stale_generation_locked(generation)
                                    or self._is_detached_locked(detach_epoch)
                                ):
                                    break
                            try:
                                res = set_fan_rpm(rpm)
                            except Exception as exc:
                                res = {
                                    "ok": False,
                                    "hw_mutated": True,
                                    "restore_verified": False,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            if res.get("ok"):
                                err = None
                                break
                            err = str(res.get("message") or res.get("error") or "set_fan_rpm failed")
                            if res.get("unsupported_controller") or res.get("cancelled"):
                                break
                        if res.get("unsupported_controller"):
                            with self._lock:
                                if (
                                    self._is_stale_generation_locked(generation)
                                    or self._is_detached_locked(detach_epoch)
                                ):
                                    return
                                self._intermediate_unsupported = True
                                self._last_active_temp_c = temp_c
                                self._last_active_sensor = sensor
                                self._requested_level = desired_level
                                self._clear_step_failure_locked()
                            self._do_ramp(
                                expected_generation=generation,
                                expected_detach_epoch=detach_epoch,
                            )
                            with self._cond:
                                if (
                                    self._is_stale_generation_locked(generation)
                                    or self._is_detached_locked(detach_epoch)
                                ):
                                    return
                                self._step_evaluated_generation = max(
                                    self._step_evaluated_generation, generation
                                )
                                self._next_temp_probe_at = (
                                    time.monotonic() + self._ACTIVE_TEMP_POLL_S
                                )
                                self._cond.notify_all()
                            return
                    now = time.monotonic()
                    with self._cond:
                        if self._is_detached_locked(detach_epoch):
                            return
                        if res.get("ok"):
                            self._last_active_temp_c = temp_c
                            self._last_active_sensor = sensor
                            self._requested_level = desired_level
                            self._last_result = res
                            self._last_transition_at = time.time()
                            self._current_level = target_level
                            self._current_target_rpm = rpm
                            self._commanded_max = False
                            self._target_verified = True
                            self._hw_dirty = False
                            self._last_error = None
                            self._clear_step_failure_locked()
                            self._emit(
                                f"[smart-fan] stepped to level {target_level} "
                                f"({rpm} RPM at {temp_c:.1f}C)"
                            )
                            self._step_evaluated_generation = max(
                                self._step_evaluated_generation, generation
                            )
                            self._next_temp_probe_at = now + self._ACTIVE_TEMP_POLL_S
                            self._cond.notify_all()
                            return
                        mutated = res.get("hw_mutated")
                        restore_verified = bool(res.get("restore_verified"))
                        if mutated is True and not restore_verified:
                            # Manual write happened and auto rollback did not verify:
                            # keep cleanup ownership armed until restore verifies.
                            self._hw_dirty = True
                            self._current_level = 0
                            self._current_target_rpm = None
                            self._commanded_max = False
                            self._target_verified = False
                        elif mutated is True and restore_verified:
                            # Manual write happened and rollback verified auto.
                            self._hw_dirty = False
                            self._current_level = 0
                            self._current_target_rpm = None
                            self._commanded_max = False
                            self._target_verified = False
                        elif mutated is None and not restore_verified:
                            # Unknown whether hardware was touched; retain cleanup.
                            self._hw_dirty = True
                        if self._is_stale_generation_locked(generation):
                            self._cond.notify_all()
                            return
                        self._last_active_temp_c = temp_c
                        self._last_active_sensor = sensor
                        self._requested_level = desired_level
                        self._last_result = res
                        self._last_transition_at = time.time()
                        self._last_error = err
                        if self._step_failed_level != target_level:
                            self._step_failure_count = 0
                        self._step_failed_level = target_level
                        self._step_failed_generation = generation
                        self._step_failure_count += 1
                        backoff = self._STEP_RETRY_BACKOFF_S[
                            min(
                                self._step_failure_count - 1,
                                len(self._STEP_RETRY_BACKOFF_S) - 1,
                            )
                        ]
                        self._step_retry_at = now + backoff
                        self._step_evaluated_generation = max(
                            self._step_evaluated_generation, generation
                        )
                        self._next_temp_probe_at = now + self._ACTIVE_TEMP_POLL_S
                        self._cond.notify_all()
                    return
                finally:
                    with self._cond:
                        self._exit_hw_op_locked()
                        self._cond.notify_all()
            # Step down to quiet auto (target_level == 0 and current_level > 0)
            with self._lock:
                if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                    return
                self._enter_hw_op_locked()
            try:
                with _hw_fence(lambda: self._is_detached(detach_epoch)):
                    try:
                        res = set_thermal_profile("silent")
                    except Exception as exc:
                        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    verified_auto = False
                    if (
                        res.get("ok")
                        and not res.get("external_fan_lock")
                        and not self._is_detached(detach_epoch)
                    ):
                        verified_auto = wait_for_auto_fans(
                            timeout_s=FAN_RPM_VERIFY_TIMEOUT_S,
                            poll_interval_s=FAN_RPM_VERIFY_POLL_INTERVAL_S,
                        )
                now = time.monotonic()
                with self._cond:
                    if self._is_detached_locked(detach_epoch):
                        return
                    self._last_active_temp_c = temp_c
                    self._last_active_sensor = sensor
                    self._requested_level = desired_level
                    self._last_result = res
                    self._last_transition_at = time.time()
                    if res.get("ok") and verified_auto:
                        self._current_level = 0
                        self._current_target_rpm = None
                        self._commanded_max = False
                        self._target_verified = False
                        self._actual_ramp_verified = False
                        self._hw_dirty = False
                        self._last_error = None
                        self._clear_step_failure_locked()
                    else:
                        self._hw_dirty = True
                        self._last_error = str(
                            res.get("message")
                            or res.get("error")
                            or "step-down auto was not verified"
                        )
                    self._step_evaluated_generation = max(
                        self._step_evaluated_generation, generation
                    )
                    self._next_temp_probe_at = now + self._ACTIVE_TEMP_POLL_S
                    self._cond.notify_all()
                return
            finally:
                with self._cond:
                    self._exit_hw_op_locked()
                    self._cond.notify_all()

        # Sensorless fallback: stay quiet on short turns, ramp after sensorless_delay_s.
        if now - active_started_at >= self._sensorless_delay_s:
            if current_level < 3:
                self._do_ramp(
                    expected_generation=generation,
                    expected_detach_epoch=detach_epoch,
                )
            with self._cond:
                if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                    return
                self._step_evaluated_generation = max(
                    self._step_evaluated_generation, generation
                )
                self._next_temp_probe_at = time.monotonic() + self._ACTIVE_TEMP_POLL_S
                self._cond.notify_all()
            return
        with self._cond:
            if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                return
            self._step_evaluated_generation = max(
                self._step_evaluated_generation, generation
            )
            self._next_temp_probe_at = min(
                now + self._ACTIVE_TEMP_POLL_S,
                active_started_at + self._sensorless_delay_s,
            )
            self._cond.notify_all()

    def _do_probe_soak(self, *, expected_detach_epoch: int | None = None) -> None:
        with self._lock:
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._is_detached_locked(detach_epoch):
                return
        try:
            reading = soc_temperature_c()
        except Exception:
            reading = {"ok": False, "celsius": None, "sensor": None}
        now = time.monotonic()
        with self._cond:
            if self._is_detached_locked(detach_epoch):
                return
            if reading.get("ok") and reading.get("celsius") is not None:
                self._soak_last_temp_c = float(reading["celsius"])
                self._soak_last_sensor = reading.get("sensor")
                if (
                    self._soak_last_temp_c > self._soak_release_temp_c
                    and not self._soak_holding
                ):
                    self._soak_holding = True
                    self._soak_holds += 1
                    self._emit(
                        "[smart-fan] heat-soak hold: "
                        f"{self._soak_last_sensor} {self._soak_last_temp_c:.1f}C is above "
                        f"the {self._soak_release_temp_c:.1f}C release threshold — "
                        "holding max fans until the die cools (#227)"
                    )
                elif self._soak_last_temp_c <= self._soak_release_temp_c and self._soak_holding:
                    self._soak_holding = False
                    self._emit(
                        "[smart-fan] heat-soak drained: "
                        f"{self._soak_last_sensor} {self._soak_last_temp_c:.1f}C — releasing"
                    )
            else:
                self._soak_probe_failed = True
            self._soak_next_probe_at = now + self._SOAK_PROBE_INTERVAL_S
            self._cond.notify_all()

    def _do_ramp(
        self,
        *,
        expected_generation: int | None = None,
        expected_detach_epoch: int | None = None,
    ) -> None:
        with self._lock:
            generation = (
                self._generation if expected_generation is None else expected_generation
            )
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._is_stale_generation_locked(generation) or self._is_detached_locked(detach_epoch):
                return
            requested_at = self._ramp_requested_at or time.monotonic()
            self._enter_hw_op_locked()
        try:
            with _hw_fence(lambda: self._is_detached(detach_epoch)):
                if not self._ensure_lifecycle_hooks(detach_epoch):
                    return
                result: dict[str, Any] | None = None
                error: str | None = None
                ok = False
                wrote_max = False
                attempts = 0
                for _attempt in range(2):
                    with self._lock:
                        if (
                            self._is_stale_generation_locked(generation)
                            or self._is_detached_locked(detach_epoch)
                        ):
                            break
                    attempts += 1
                    try:
                        result = set_thermal_profile("performance")
                    except Exception as exc:
                        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    if result.get("cancelled") or self._is_detached(detach_epoch):
                        break
                    if not result.get("ok"):
                        error = str(result.get("message") or result.get("error") or "max command failed")
                        continue
                    wrote_max = True
                    try:
                        summary = fan_summary()
                    except Exception as exc:
                        summary = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    if _summary_indicates_max(summary):
                        ok = True
                        error = None
                        break
                    error = "daemon accepted the command but is not commanding max target RPM"
            now = time.monotonic()
            with self._cond:
                if self._is_detached_locked(detach_epoch):
                    return
                if not ok and wrote_max:
                    self._hw_dirty = True
                if not ok and self._is_stale_generation_locked(generation):
                    self._cond.notify_all()
                    return
                if not attempts:
                    return
                self._ramp_attempts += attempts
                self._last_result = result
                self._last_transition_at = time.time()
                if ok:
                    self._commanded_max = True
                    self._target_verified = True
                    self._current_level = 3
                    self._current_target_rpm = None
                    self._hw_dirty = False
                    self._last_error = None
                    self._clear_step_failure_locked()
                    self._ramp_latency_s = now - requested_at
                    self._actual_ramp_verified = False
                    self._actual_poll_deadline = now + self._ACTUAL_RAMP_TIMEOUT_S
                    self._next_actual_probe_at = now
                    self._emit(
                        "[smart-fan] max commanded and target verified in "
                        f"{self._ramp_latency_s:.2f}s (attempt {attempts})"
                    )
                else:
                    self._commanded_max = False
                    if wrote_max or self._current_level in (0, 3):
                        self._target_verified = False
                        if wrote_max:
                            self._current_level = 0
                            self._current_target_rpm = None
                    self._last_error = error
                    self._ramp_failed_generation = generation
                    self._emit(
                        f"[smart-fan] ramp FAILED after {attempts} attempt(s): {error} "
                        "— run `mtplx max --status` to check ThermalForge"
                    )
                self._cond.notify_all()
        finally:
            with self._cond:
                self._exit_hw_op_locked()
                self._cond.notify_all()

    def _do_probe_actual(self, *, expected_detach_epoch: int | None = None) -> None:
        with self._lock:
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._is_detached_locked(detach_epoch):
                return
        try:
            summary = fan_summary()
        except Exception:
            summary = {"ok": False}
        ramped = _summary_indicates_actual_ramp(summary)
        now = time.monotonic()
        with self._cond:
            if self._is_detached_locked(detach_epoch):
                return
            self._next_actual_probe_at = now + self._ACTUAL_RAMP_POLL_INTERVAL_S
            if not self._commanded_max or self._actual_poll_deadline is None:
                return
            if ramped:
                self._actual_ramp_verified = True
                self._actual_poll_deadline = None
                if self._ramp_requested_at is not None:
                    self._actual_ramp_latency_s = now - self._ramp_requested_at
                    self._emit(
                        "[smart-fan] actual fan RPM ramp verified in "
                        f"{self._actual_ramp_latency_s:.1f}s"
                    )
            elif now >= self._actual_poll_deadline:
                self._actual_poll_deadline = None
                self._last_error = (
                    "target accepted but actual fan RPM did not ramp within "
                    f"{self._ACTUAL_RAMP_TIMEOUT_S:.0f}s"
                )
                self._emit(
                    f"[smart-fan] WARNING: {self._last_error} "
                    "— check `mtplx max --status`"
                )
            self._cond.notify_all()

    def _do_probe_activity(self, *, expected_detach_epoch: int | None = None) -> None:
        with self._lock:
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._is_detached_locked(detach_epoch):
                return
        busy = True
        probe = self._activity_probe
        if probe is not None:
            try:
                busy = bool(probe())
            except Exception:
                busy = True
        now = time.monotonic()
        with self._cond:
            if self._is_detached_locked(detach_epoch):
                return
            self._next_activity_probe_at = now + self._ACTIVITY_POLL_INTERVAL_S
            if not self._active_requests:
                self._engine_idle_since = None
                return
            if busy:
                self._engine_idle_since = None
                return
            if self._engine_idle_since is None:
                self._engine_idle_since = now
                return
            if now - self._engine_idle_since < self._stale_lease_idle_s:
                return
            stale = sorted(self._active_requests)
            self._active_requests.clear()
            self._generation += 1
            self._stale_leases_reconciled += len(stale)
            self._engine_idle_since = None
            self._idle_since = now - self.restore_delay_s
            self._emit(
                f"[smart-fan] WARNING: dropped {len(stale)} stale fan lease(s) held "
                f"while the engine was idle for {self._stale_lease_idle_s:.0f}s "
                f"({', '.join(stale)}) — restoring fans. A request path leaked its "
                "lease; please report this log line on GitHub issue #201."
            )
            self._cond.notify_all()

    def _do_restore(self, *, expected_detach_epoch: int | None = None) -> None:
        with self._lock:
            detach_epoch = (
                self._detach_epoch
                if expected_detach_epoch is None
                else expected_detach_epoch
            )
            if self._active_requests or self._is_detached_locked(detach_epoch):
                return
            if not (
                self._commanded_max
                or self._current_level > 0
                or self._cleanup is not None
                or self._hw_dirty
                or self._restore_unverified
            ):
                return
            cleanup = self._cleanup
            self._cleanup = None
            self._enter_hw_op_locked()
        try:
            with _hw_fence(lambda: self._is_detached(detach_epoch)):
                try:
                    if self._is_detached(detach_epoch):
                        return
                    if cleanup is not None:
                        result = cleanup()
                    else:
                        result = restore_thermal_profile_verified(log=self._emit)
                        if result.get("ok"):
                            with self._lock:
                                still_owner = not self._is_detached_locked(detach_epoch)
                            if still_owner:
                                _clear_max_marker()
                except Exception as exc:
                    result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            with self._cond:
                if self._is_detached_locked(detach_epoch):
                    return
                self._last_result = result
                self._last_transition_at = time.time()
                if result.get("ok"):
                    self._requested_level = 0
                    self._current_level = 0
                    self._current_target_rpm = None
                    self._active_started_at = None
                    self._next_temp_probe_at = None
                    self._commanded_max = False
                    self._target_verified = False
                    self._actual_ramp_verified = False
                    self._hw_dirty = False
                    self._clear_step_failure_locked()
                    self._ramp_requested_at = None
                    self._actual_poll_deadline = None
                    self._last_error = None
                    if self._restore_unverified:
                        self._emit(
                            "[smart-fan] fans verified back on the Apple auto curve "
                            f"after {self._restore_failures} failed restore attempt(s)"
                        )
                    self._restore_unverified = False
                    self._restore_retry_at = None
                    self._restore_failures = 0
                else:
                    self._last_error = str(
                        result.get("message") or result.get("error") or "restore failed"
                    )
                    self._requested_level = 0
                    self._current_level = 0
                    self._current_target_rpm = None
                    self._active_started_at = None
                    self._next_temp_probe_at = None
                    self._commanded_max = False
                    self._target_verified = False
                    self._actual_ramp_verified = False
                    self._hw_dirty = False
                    self._ramp_requested_at = None
                    self._actual_poll_deadline = None
                    self._restore_unverified = True
                    self._restore_failures += 1
                    backoff = self._RESTORE_RETRY_BACKOFF_S[
                        min(self._restore_failures - 1, len(self._RESTORE_RETRY_BACKOFF_S) - 1)
                    ]
                    self._restore_retry_at = time.monotonic() + backoff
                    if self._restore_failures <= 3 or self._restore_failures % 5 == 0:
                        self._emit(
                            f"[smart-fan] restore FAILED (attempt {self._restore_failures}): "
                            f"{self._last_error} — retrying in {backoff:.0f}s; fans may still "
                            "be ramped, check `mtplx max --status`"
                        )
                self._cond.notify_all()
        finally:
            with self._cond:
                self._exit_hw_op_locked()
                self._cond.notify_all()


def set_thermal_profile(profile: str, *, dry_run: bool = False) -> dict[str, Any]:
    if profile not in PROFILE_LABELS:
        raise ValueError(f"unknown thermal profile: {profile}")
    if not dry_run and is_live_thermalforge_forbidden():
        return _forbidden_receipt(
            profile=profile,
            dry_run=False,
            detection=None,
            attempts=[],
        )
    if not dry_run and profile not in ("performance", "max") and has_external_fan_lock():
        return {
            "ok": True,
            "preserved": True,
            "external_fan_lock": True,
            "profile": "performance",
            "dry_run": False,
            "detection": None,
            "attempts": [],
            "message": "external thermalforge-max.lock held; fans kept at max",
        }
    detection = _resolve_live_detection(detect_thermal_control())
    selected = detection.get("selected")
    if not selected:
        return {
            "ok": False,
            "profile": profile,
            "dry_run": dry_run,
            "detection": detection,
            "attempts": [],
            "message": detection["instructions"],
        }
    commands = _profile_command_candidates(selected, profile)
    if dry_run:
        if commands:
            dry_command: list[str] | None = commands[0]
        elif str(selected.get("kind")) == "thermalforge":
            dry_command = [
                "<thermalforge-daemon-socket>",
                "max" if profile in ("performance", "max") else "auto",
            ]
        else:
            dry_command = None
        return {
            "ok": True,
            "profile": profile,
            "dry_run": True,
            "detection": detection,
            "command": dry_command,
            "attempts": [],
        }
    attempts: list[dict[str, Any]] = []
    if _hw_op_fenced():
        return {
            "ok": False,
            "cancelled": True,
            "profile": profile,
            "dry_run": False,
            "detection": detection,
            "attempts": attempts,
            "message": "thermal profile change cancelled after detach",
        }

    # ThermalForge exposes a privileged daemon socket that resets fans as root
    # (no sudo) and, unlike the `auto` CLI, never quits the menu bar app. Prefer
    # it for the fan reset so restoring fans can't take down a running app; the
    # CLI candidates below stay the fallback when no daemon is reachable.
    #
    # #201: the daemon's "ok" reply is not proof the fans actually dropped —
    # a wedged/stale daemon can acknowledge without acting, and trusting it
    # here left fans pinned at max after the workload ended. Verify the fan
    # rows are back on the auto curve before accepting the socket path; on
    # verification failure fall through to the CLI candidates in this same
    # call instead of reporting a restore that never happened.
    if profile in ("performance", "max") and str(selected.get("kind")) == "thermalforge":
        ramp = _daemon_socket_send("max")
        if ramp is not None:
            attempts.append(ramp)
            if ramp["ok"] and ramp.get("protocol") != "legacy":
                if not _thermal_audit_suppressed():
                    append_thermal_control_log(
                        caller="thermal.set_thermal_profile",
                        action="max",
                        use_sudo=False,
                        rc=0,
                        mode_after="manual",
                    )
                return {
                    "ok": True,
                    "profile": profile,
                    "dry_run": False,
                    "detection": detection,
                    "command": ramp["command"],
                    "attempts": attempts,
                }

    if profile == "silent" and str(selected.get("kind")) == "thermalforge":
        reset = _daemon_socket_send("auto")
        if reset is not None:
            attempts.append(reset)
            if reset["ok"]:
                if _hw_op_fenced():
                    return {
                        "ok": False,
                        "cancelled": True,
                        "profile": profile,
                        "dry_run": False,
                        "detection": detection,
                        "attempts": attempts,
                        "message": "thermal profile verification cancelled after detach",
                    }
                verified = wait_for_auto_fans()
                reset["verified"] = verified
                if verified:
                    if not _thermal_audit_suppressed():
                        append_thermal_control_log(
                            caller="thermal.set_thermal_profile",
                            action="auto",
                            use_sudo=False,
                            rc=0,
                            mode_after="auto",
                        )
                    return {
                        "ok": True,
                        "profile": profile,
                        "dry_run": False,
                        "detection": detection,
                        "command": reset["command"],
                        "attempts": attempts,
                    }

    for command in commands:
        if _hw_op_fenced():
            return {
                "ok": False,
                "cancelled": True,
                "profile": profile,
                "dry_run": False,
                "detection": detection,
                "attempts": attempts,
                "message": "thermal profile retry cancelled after detach",
            }
        result = _run_probe(command, timeout_s=15.0)
        attempts.append(result)
        if result["ok"]:
            if not _thermal_audit_suppressed():
                append_thermal_control_log(
                    caller="thermal.set_thermal_profile",
                    action="max" if profile in ("performance", "max") else "auto",
                    use_sudo=_command_uses_sudo(command),
                    rc=_attempt_rc(result, fallback_ok=True),
                    mode_after="manual" if profile in ("performance", "max") else "auto",
                )
            return {
                "ok": True,
                "profile": profile,
                "dry_run": False,
                "detection": detection,
                "command": command,
                "attempts": attempts,
            }
    if attempts and not _thermal_audit_suppressed():
        last = attempts[-1]
        if not (isinstance(last, Mapping) and last.get("forbidden")):
            append_thermal_control_log(
                caller="thermal.set_thermal_profile",
                action="max" if profile in ("performance", "max") else "auto",
                use_sudo=_command_uses_sudo(last.get("command") if isinstance(last, Mapping) else None),
                rc=_attempt_rc(last, fallback_ok=False),
                mode_after=None,
            )
    return {
        "ok": False,
        "profile": profile,
        "dry_run": False,
        "detection": detection,
        "attempts": attempts,
        "message": (
            "Thermal tool was detected, but MTPLX could not switch profiles "
            "through its daemon socket or CLI. Check `mtplx max --status`."
        ),
    }


@contextmanager
def thermal_profile(profile: str, *, enabled: bool) -> Iterator[dict[str, Any]]:
    state: dict[str, Any] = {"enabled": bool(enabled), "start": None, "restore": None}
    if enabled:
        state["start"] = set_thermal_profile(profile)
    try:
        yield state
    finally:
        if enabled and state.get("start", {}).get("detection", {}).get("available"):
            state["restore"] = set_thermal_profile("silent")


def run_command_with_profile(
    command: list[str],
    *,
    profile: str,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    with thermal_profile(profile, enabled=True) as thermal:
        proc = subprocess.run(command, env=env, cwd=cwd, check=False)
    return {"returncode": proc.returncode, "thermal": thermal, "command": command}


# ---------- auto-install -----------------------------------------------------
#
# Bootstrap path for users who pick a fan-backed mode in `mtplx start` and don't
# already have a fan controller.
#
# As of 2026-04 the upstream Homebrew tap (ProducerGuy/tap) ships a formula
# whose tarball is missing ``Scripts/generate-icon.swift``, so ``brew install
# ProducerGuy/tap/thermalforge`` aborts with a Swift compile error. Source
# install (``git clone … && ./setup.sh``) ships the missing file and is the
# reliable path. The default auto path now uses only the MTPLX-owned source
# build; Homebrew remains an explicit diagnostic/manual method.

THERMALFORGE_GIT_URL = "https://github.com/ProducerGuy/ThermalForge.git"
THERMALFORGE_BUILD_DIR = "~/.mtplx/build/ThermalForge"

INSTALL_PREREQ_HINTS = {
    "swift": (
        "Xcode command-line tools are required to build ThermalForge from "
        "source. Install them with:\n"
        "  xcode-select --install\n"
        "Then re-run `mtplx max --install`."
    ),
    "git": (
        "git is required to clone ThermalForge. Install it with:\n"
        "  xcode-select --install\n"
        "Then re-run `mtplx max --install`."
    ),
    "brew": (
        'Homebrew not found. Install it with:\n'
        '  /bin/bash -c "$(curl -fsSL '
        'https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"\n'
        "Then re-run `mtplx max --install`."
    ),
}


def _run_streaming(
    command: list[str],
    *,
    timeout_s: float | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Run ``command`` letting stdin/stdout/stderr pass through to the user.

    Required so brew/git/sudo can show download progress and prompt for a
    password naturally inside the user's terminal.
    """

    if is_live_thermalforge_forbidden() and _is_thermalforge_or_sudo_command(command):
        return _forbidden_receipt(command=command, returncode=None)
    try:
        proc = subprocess.run(command, check=False, timeout=timeout_s, cwd=cwd)
    except Exception as exc:
        return {"command": command, "returncode": None, "ok": False, "error": str(exc)}
    return {
        "command": command,
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
    }


def install_thermal_control(
    *,
    method: str = "auto",
    install_daemon: bool = True,
    streaming: bool = True,
) -> dict[str, Any]:
    """Auto-install ThermalForge.

    ``method`` selects the install path:
      ``"auto"``    — use the app-bundled helper when present, otherwise
                      build from source into ``~/.mtplx/bin`` (default).
      ``"source"``  — git clone + ./setup.sh (uses Xcode CLI tools).
      ``"homebrew"`` — brew install ProducerGuy/tap/thermalforge + sudo daemon.

    Returns a dict with ``ok`` (whether a working ``thermalforge`` CLI is on
    PATH afterwards), ``method`` (which path actually succeeded), ``steps``
    (per-step results), ``message`` (a single human-readable summary), and
    ``detection`` (post-install thermal-control detection).
    """

    if method == "homebrew":
        return _install_from_homebrew(install_daemon=install_daemon, streaming=streaming)
    if method == "source":
        return _install_from_source(install_daemon=install_daemon, streaming=streaming)
    if method != "auto":
        raise ValueError(f"unknown install method: {method}")

    # ``auto`` no longer falls through to Homebrew. The macOS app passes an
    # already-built helper through MTPLX_BUNDLED_THERMALFORGE; CLI installs
    # still build from source if that resource is absent. The upstream
    # ``ProducerGuy/tap/thermalforge`` formula has been observed to fail
    # mid-build (missing ``Scripts/generate-icon.swift`` in the formula's
    # source archive, May 2026) AND, when it does succeed, installs into
    # ``/usr/local/bin/`` which we can't keep stable. Source build to
    # ``~/.mtplx/bin`` is the only path we trust.
    return _install_from_source(install_daemon=install_daemon, streaming=streaming)


# Backwards-compatible alias for the old ``mtplx max --install`` wiring and
# any external imports.
install_thermal_control_homebrew = install_thermal_control


def _finish_private_thermalforge_install(
    *,
    method: str,
    steps: list[dict[str, Any]],
    install_label: str,
    failure_label: str,
    streaming: bool,
) -> dict[str, Any]:
    detect_thermal_control.cache_clear()
    detection = detect_thermal_control()

    # Sudoers rule scoped exactly to OUR binary path. Any external user of
    # ``thermalforge`` (the upstream installer, a manual /usr/local/bin copy)
    # gets no extra privilege from this.
    sudoers_result = install_passwordless_sudoers_rule(
        binary_path=MTPLX_THERMALFORGE_PATH, streaming=streaming
    )
    sudoers_result["step"] = "passwordless_sudoers"
    steps.append(sudoers_result)
    if not sudoers_result.get("ok"):
        return {
            "ok": False,
            "method": method,
            "message": (
                f"{install_label} at {MTPLX_THERMALFORGE_PATH}, but "
                "passwordless sudo could not be configured. Re-run "
                "`mtplx max --grant-sudo` after fixing the cause: "
                f"{sudoers_result.get('message')}"
            ),
            "steps": steps,
            "detection": detection,
        }

    # Final live verification: ramp fans, confirm the daemon accepted the
    # command, then ALWAYS restore — even if verification reports failure —
    # so we never leave the user's machine with fans blasting because of a
    # bad install path.
    verify = set_thermal_profile_verified("performance", settle_seconds=1.0)
    try:
        set_thermal_profile("silent")
    except Exception:
        pass  # restore is best-effort; never let it mask the real result
    steps.append(
        {"step": "live_fan_test", **{k: v for k, v in verify.items() if k != "raw"}}
    )

    if not verify.get("ok"):
        return {
            "ok": False,
            "method": method,
            "message": (
                f"{failure_label}, but the live fan-ramp test did not "
                f"register at the daemon. Reason: {verify.get('message')}. "
                f"Action: {verify.get('actionable', '')}"
            ),
            "steps": steps,
            "detection": detection,
        }

    return {
        "ok": True,
        "method": method,
        "binary": MTPLX_THERMALFORGE_PATH,
        "message": (
            f"ThermalForge installed at {MTPLX_THERMALFORGE_PATH} and "
            "verified live (fans ramped and restored). MAX mode is ready."
        ),
        "steps": steps,
        "detection": detection,
    }


def _copy_thermalforge_to_private_bin(
    source_path: str,
    *,
    steps: list[dict[str, Any]],
    step: str,
) -> dict[str, Any] | None:
    os.makedirs(MTPLX_THERMALFORGE_DIR, exist_ok=True)
    try:
        shutil.copy2(source_path, MTPLX_THERMALFORGE_PATH)
        os.chmod(MTPLX_THERMALFORGE_PATH, 0o755)
    except OSError as exc:
        return {
            "ok": False,
            "step": step,
            "message": f"Could not copy thermalforge to {MTPLX_THERMALFORGE_PATH}: {exc}",
            "steps": steps,
            "detection": detect_thermal_control(),
        }
    steps.append(
        {
            "step": step,
            "ok": True,
            "src": source_path,
            "dst": MTPLX_THERMALFORGE_PATH,
        }
    )
    return None


def _install_from_bundled(
    bundled_binary: str,
    *,
    streaming: bool,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    failure = _copy_thermalforge_to_private_bin(
        bundled_binary,
        steps=steps,
        step="copy_bundled_to_mtplx_bin",
    )
    if failure is not None:
        failure["method"] = "bundled"
        return failure
    return _finish_private_thermalforge_install(
        method="bundled",
        steps=steps,
        install_label="ThermalForge copied from the MTPLX app bundle",
        failure_label="ThermalForge is copied from the MTPLX app bundle and sudoers is configured",
        streaming=streaming,
    )


def _install_from_source(
    *,
    install_daemon: bool,  # kept for API parity; ignored (we don't install daemon)
    streaming: bool,
) -> dict[str, Any]:
    """Build ThermalForge from source and install ONLY into MTPLX's private
    ``~/.mtplx/bin`` directory.

    Why we don't run upstream's ``setup.sh`` or ``thermalforge install``:
    the upstream installer copies a binary to ``/usr/local/bin/`` and writes
    a privileged launchd plist whose binary path it then locks in. If
    *anything* (a stray ``thermalforge install`` invocation from the wrong
    cwd, an OS update, a ``brew uninstall``, etc.) removes
    ``/usr/local/bin/thermalforge`` after the fact, the daemon dies and the
    CLI is gone — leaving the user with no fan control and no obvious
    recovery path. Witnessed in the wild May 2026.

    By installing under ``~/.mtplx/bin`` and using passwordless sudo
    targeting that exact path, MTPLX's fan control is owned end-to-end by
    MTPLX. Nothing outside ``mtplx max --install`` can break it.
    """

    runner = _run_streaming if streaming else _run_probe
    steps: list[dict[str, Any]] = []

    bundled = _bundled_thermalforge_path()
    if bundled is not None:
        return _install_from_bundled(bundled, streaming=streaming)

    git = shutil.which("git")
    if git is None:
        return {
            "ok": False,
            "step": "prereq_git",
            "needs_prereq": "git",
            "message": INSTALL_PREREQ_HINTS["git"],
            "steps": steps,
            "detection": detect_thermal_control(),
        }
    swift = shutil.which("swift")
    if swift is None:
        return {
            "ok": False,
            "step": "prereq_swift",
            "needs_prereq": "swift",
            "message": INSTALL_PREREQ_HINTS["swift"],
            "steps": steps,
            "detection": detect_thermal_control(),
        }

    build_dir = os.path.expanduser(THERMALFORGE_BUILD_DIR)
    parent = os.path.dirname(build_dir)
    os.makedirs(parent, exist_ok=True)

    if os.path.isdir(os.path.join(build_dir, ".git")):
        pull_result = runner([git, "-C", build_dir, "pull", "--ff-only"], timeout_s=120.0)
        pull_result["step"] = "git_pull"
        steps.append(pull_result)
        if not pull_result.get("ok"):
            # Wipe and re-clone if pull fails — the working tree may be dirty.
            shutil.rmtree(build_dir, ignore_errors=True)

    if not os.path.isdir(os.path.join(build_dir, ".git")):
        clone_result = runner(
            [git, "clone", "--depth", "1", THERMALFORGE_GIT_URL, build_dir],
            timeout_s=300.0,
        )
        clone_result["step"] = "git_clone"
        steps.append(clone_result)
        if not clone_result.get("ok"):
            return {
                "ok": False,
                "step": "git_clone",
                "message": (
                    f"git clone of {THERMALFORGE_GIT_URL} failed. Check your "
                    "network connection and re-run `mtplx max --install`."
                ),
                "steps": steps,
                "detection": detect_thermal_control(),
            }

    # `swift build -c release` — incremental and fast on subsequent runs.
    build_result = runner(
        [swift, "build", "-c", "release"],
        cwd=build_dir,
        timeout_s=900.0,
    )
    build_result["step"] = "swift_build"
    steps.append(build_result)
    if not build_result.get("ok"):
        return {
            "ok": False,
            "step": "swift_build",
            "message": (
                "swift build failed. The most common cause is incomplete "
                "Xcode command-line tools. Run `xcode-select --install` and "
                "re-run `mtplx max --install`."
            ),
            "steps": steps,
            "detection": detect_thermal_control(),
        }

    # Find the freshly-built binary and copy it to MTPLX's private bin dir.
    candidates = [
        os.path.join(build_dir, ".build", "release", "thermalforge"),
        os.path.join(build_dir, ".build", "arm64-apple-macosx", "release", "thermalforge"),
        os.path.join(build_dir, ".build", "x86_64-apple-macosx", "release", "thermalforge"),
    ]
    built_binary = next((p for p in candidates if os.path.isfile(p)), None)
    if built_binary is None:
        return {
            "ok": False,
            "step": "post_build_locate",
            "message": (
                "swift build reported success but no thermalforge binary was "
                "produced. Re-run `mtplx max --install` after deleting "
                f"{build_dir}."
            ),
            "steps": steps,
            "detection": detect_thermal_control(),
        }

    failure = _copy_thermalforge_to_private_bin(
        built_binary,
        steps=steps,
        step="copy_to_mtplx_bin",
    )
    if failure is not None:
        failure["method"] = "source"
        return failure

    return _finish_private_thermalforge_install(
        method="source",
        steps=steps,
        install_label="ThermalForge built and copied",
        failure_label="ThermalForge is built and sudoers is configured",
        streaming=streaming,
    )


def _install_from_homebrew(
    *,
    install_daemon: bool,
    streaming: bool,
) -> dict[str, Any]:
    runner = _run_streaming if streaming else _run_probe
    steps: list[dict[str, Any]] = []

    brew = shutil.which("brew")
    if brew is None:
        return {
            "ok": False,
            "step": "prereq_brew",
            "needs_prereq": "brew",
            "message": INSTALL_PREREQ_HINTS["brew"],
            "steps": steps,
            "detection": detect_thermal_control(),
        }

    install_result = runner([brew, "install", THERMALFORGE_TAP], timeout_s=600.0)
    install_result["step"] = "brew_install"
    steps.append(install_result)
    if not install_result.get("ok"):
        return {
            "ok": False,
            "step": "brew_install",
            "message": (
                f"`brew install {THERMALFORGE_TAP}` failed. The upstream "
                "formula has been flaky; try the source path: "
                "`mtplx max --install` (auto) usually falls back to source."
            ),
            "steps": steps,
            "detection": detect_thermal_control(),
        }

    detect_thermal_control.cache_clear()
    detection = detect_thermal_control()
    if not detection.get("available"):
        return {
            "ok": False,
            "step": "post_install_detect",
            "message": (
                "thermalforge installed via brew but the CLI is not on PATH. "
                "Open a new terminal (or `hash -r`) and re-run."
            ),
            "steps": steps,
            "detection": detection,
        }

    if not install_daemon:
        return {
            "ok": True,
            "daemon_ok": None,
            "message": (
                "ThermalForge CLI installed. To enable fan control without "
                "a password every time, run: sudo thermalforge install"
            ),
            "steps": steps,
            "detection": detection,
        }

    selected = detection["selected"]
    daemon_path = str(selected.get("path") or "thermalforge") if selected else "thermalforge"
    daemon_result = runner(["sudo", daemon_path, "install"], timeout_s=120.0)
    daemon_result["step"] = "sudo_thermalforge_install"
    steps.append(daemon_result)
    if not daemon_result.get("ok"):
        return {
            "ok": True,
            "daemon_ok": False,
            "message": (
                "ThermalForge CLI installed, but the daemon setup "
                "(`sudo thermalforge install`) did not complete. MAX mode "
                "still works but will ask for your password each run."
            ),
            "steps": steps,
            "detection": detection,
        }

    return {
        "ok": True,
        "daemon_ok": True,
        "method": "homebrew",
        "message": "ThermalForge installed and ready. MAX mode will ramp the fans.",
        "steps": steps,
        "detection": detection,
    }
