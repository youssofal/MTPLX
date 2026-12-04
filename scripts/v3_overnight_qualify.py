#!/usr/bin/env python3
# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Turnkey Interleaved Overnight Qualification Harness (Law 5 / 6 / 7).

Executes interleaved ``A B A B`` (or ``A B B A``) qualification tranches across
isolated worktree/venv MTPLX arms (baseline release ``v2.13.3`` ``b16e30ee3``,
candidate ``v3/integration`` Lossless, Opt-In S-Mode Standard & Extreme) and
optional parameterized external CLI runners (``--rival-config`` / ``--rival-cmd``).

Safety & Discipline Enforced (Laws 4, 5, 6, 7):
  - Machine-wide GPU lock (``~/.mtplx/locks/gpu-model.lock``) via ``fcntl.flock``.
  - Refuses port ``8000`` (reserved for the user's app daemon) and refuses boot
    while any competing model process is alive.
  - Strict stop-and-wait teardown between arms: ``SIGTERM`` -> wait PID exit ->
    ``SIGKILL`` fallback -> port closure check -> system memory recovery check
    (never kill-and-immediate-reload).
  - Disk floor gate (``>= 60 GB`` free) plus background swap/memory watchdog.
  - Optional ``--max-fan`` mode via ``sudo -n ~/.mtplx/bin/thermalforge max``,
    verifying fan RPM (>= 90% max; ~7,800 RPM on M5 Max) before measurements
    and restoring the app daemon's own fan setting (NEVER blindly ``"auto"``)
    in both ``finally`` and ``SIGINT``/``SIGTERM`` handlers.
  - Tranche 4 (Flash-Next 64K/128K + QSA S-Mode) is strictly gated behind
    ``--include-flash-next`` so daytime runs never load it accidentally.
  - Idempotent ``--resume <run_dir>`` (with optional ``--retry-void``),
    ``--provisional`` (no-sudo / no-fan / user-space IOReport mode for rented
    SSH Mac boxes), ``--dry-run``, and ``--mock-arms`` for zero-GPU verification.
  - Automatically builds Law 6 / Law 7 Markdown scoreboards & JSON summary
    strictly from recorded JSONL rows via ``scripts/v3_rival_sheet.py``.

Zero third-party dependencies (pure Python stdlib).

Examples:
    python3 scripts/v3_overnight_qualify.py --dry-run --tranches 1,2,3,5,6
    python3 scripts/v3_overnight_qualify.py --dry-run --mock-arms --tranches 1,5 --run-dir outputs/v3-dry-run-smoke
    python3 scripts/v3_overnight_qualify.py --max-fan --include-flash-next --pairs 2 --tranches all
    python3 scripts/v3_overnight_qualify.py --provisional --tranches 1,2,3,5,6
    python3 scripts/v3_overnight_qualify.py --resume outputs/v3-overnight-20261204
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import v3_rival_sheet as rs  # noqa: E402

# ---------------------------------------------------------------------------
# Law 5 Hardware & Safety Constants
# ---------------------------------------------------------------------------

DEFAULT_GPU_LOCK_PATH: Path = Path.home() / ".mtplx" / "locks" / "gpu-model.lock"
DEFAULT_THERMALFORGE_PATH: Path = Path.home() / ".mtplx" / "bin" / "thermalforge"
DEFAULT_APP_SETTINGS_PATH: Path = (
    Path.home() / "Library" / "Application Support" / "MTPLX" / "settings.json"
)
DEFAULT_MODELS_DIR: Path = Path.home() / ".mtplx" / "models"

FOUNDER_APP_PORT: int = 8000
DEFAULT_BENCH_PORT: int = 18391
MIN_DISK_FREE_GB: float = 60.0
WARN_DISK_FREE_GB: float = 120.0

GIB: int = 1024**3
MIB: int = 1024**2
WATCHDOG_SWAP_KILL_MB: float = 1024.0
WATCHDOG_AVAILABLE_FLOOR_BYTES: int = 6 * GIB
WATCHDOG_COMPRESSOR_RUNAWAY_BYTES: int = 40 * GIB
MEMORY_RECOVERY_TOLERANCE_BYTES: int = 4 * GIB

FAN_VERIFIED_MAX_FRACTION: float = 0.90
CONCURRENCY_B4_TTFT_BAR_S: float = 2.9

BASELINE_RELEASE_LABEL: str = "MTPLX v2.13.3"
BASELINE_RELEASE_SHA: str = "b16e30ee3"

# Valid 1x1 transparent PNG (67 bytes) for multimodal image-turn & client screenshot tests.
MINIMAL_PNG_B64: str = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class Law5SafetyError(RuntimeError):
    """Raised when a Law 5 safety invariant blocks execution or teardown."""


# ---------------------------------------------------------------------------
# Runtime Identity & Disk / Memory / Thermal Helpers
# ---------------------------------------------------------------------------


def _run_cmd(
    argv: Sequence[str], *, cwd: Path | None = None, timeout_s: float = 10.0
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(argv),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def collect_host_identity(
    repo_root: Path = REPO_ROOT,
    *,
    venv_python: Path | None = None,
) -> dict[str, Any]:
    """Collect host identity without initializing MLX or loading any model."""
    _, chip, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    _, mem_str, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
    ram_gib = round(int(mem_str) / float(GIB), 2) if mem_str.isdigit() else None
    _, macos_ver, _ = _run_cmd(["sw_vers", "-productVersion"])
    _, macos_build, _ = _run_cmd(["sw_vers", "-buildVersion"])
    try:
        mlx_ver = importlib.metadata.version("mlx")
    except importlib.metadata.PackageNotFoundError:
        mlx_ver = "unknown"
    if mlx_ver == "unknown" and venv_python is not None and Path(venv_python).is_file():
        rc_mlx, out_mlx, _ = _run_cmd(
            [
                str(venv_python),
                "-c",
                "import importlib.metadata as m; print(m.version('mlx'))",
            ],
            timeout_s=5.0,
        )
        if rc_mlx == 0 and out_mlx:
            mlx_ver = out_mlx.splitlines()[-1].strip()
    git_rc, git_sha, _ = _run_cmd(["git", "rev-parse", "--short=9", "HEAD"], cwd=repo_root)
    return {
        "chip": chip or platform.processor() or platform.machine(),
        "ram_gib": ram_gib,
        "macos_version": macos_ver or platform.mac_ver()[0],
        "macos_build": macos_build or "unknown",
        "mlx_version": mlx_ver,
        "harness_git_sha": git_sha if git_rc == 0 else "unknown",
        "python_version": platform.python_version(),
    }


def check_disk_floor(
    target_path: Path,
    *,
    min_free_gb: float = MIN_DISK_FREE_GB,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Verify free disk space meets the Law 5 / Disk Hygiene floor (>= 60 GB)."""
    probe_path = target_path
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent
    usage_fn = disk_usage_fn or shutil.disk_usage
    usage = usage_fn(probe_path)
    free_gb = round(float(usage.free) / float(GIB), 2)
    total_gb = round(float(usage.total) / float(GIB), 2)
    ok = free_gb >= float(min_free_gb)
    warning = (
        f"Free disk {free_gb:.1f} GB is in 60-120 GB prune band; prune regenerable bulk before heavy runs."
        if ok and free_gb < WARN_DISK_FREE_GB
        else None
    )
    return {
        "path": str(probe_path),
        "free_gb": free_gb,
        "total_gb": total_gb,
        "min_free_gb": float(min_free_gb),
        "ok": ok,
        "warning": warning,
    }


def read_system_memory_snapshot() -> dict[str, int | None]:
    """Read kernel memory snapshot (available, compressor, swap, total) without MLX."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from mtplx import system_memory as _sm  # noqa: PLC0415

        reading = _sm._read_kernel()
        if reading is not None:
            d = reading.to_dict()
            return {
                "available_bytes": d.get("available_bytes"),
                "free_bytes": d.get("free_bytes"),
                "compressor_bytes": d.get("compressor_bytes"),
                "swap_used_bytes": d.get("swap_used_bytes"),
                "total_bytes": d.get("total_bytes"),
            }
    except Exception:
        pass

    # Fallback via sysctl vm.swapusage + hw.memsize
    swap_bytes: int | None = None
    total_bytes: int | None = None
    rc_sw, out_sw, _ = _run_cmd(["sysctl", "-n", "vm.swapusage"])
    if rc_sw == 0:
        m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([MGK])", out_sw)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            mult = {"K": 1024, "M": MIB, "G": GIB}.get(unit, 1)
            swap_bytes = int(val * mult)
    rc_mem, out_mem, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
    if rc_mem == 0 and out_mem.isdigit():
        total_bytes = int(out_mem)
    return {
        "available_bytes": None,
        "free_bytes": None,
        "compressor_bytes": None,
        "swap_used_bytes": swap_bytes,
        "total_bytes": total_bytes,
    }


def read_thermal_pressure_level() -> str:
    """Read current macOS thermal pressure level without GPU load."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from mtplx import thermal_pressure as _tp  # noqa: PLC0415

        reader = _tp.notify_thermal_pressure_reader()
        if reader is not None:
            return _tp.level_name(reader())
    except Exception:
        pass
    return "unavailable"


def read_process_footprint_gb(pid: int) -> float | None:
    """Read resident footprint of ``pid`` in GB via ``ps -o rss=`` (no sudo)."""
    rc, out, _ = _run_cmd(["ps", "-o", "rss=", "-p", str(pid)], timeout_s=3.0)
    if rc == 0 and out.strip().isdigit():
        # ps rss is in KiB
        return round((int(out.strip()) * 1024.0) / float(GIB), 3)
    return None


# ---------------------------------------------------------------------------
# Law 5 Machine-Wide Lock, Process Guard, Stop-and-Wait Teardown & Watchdog
# ---------------------------------------------------------------------------


class GpuModelLock:
    """Exclusive Law 5 flock on ``~/.mtplx/locks/gpu-model.lock``."""

    def __init__(
        self,
        lock_path: Path = DEFAULT_GPU_LOCK_PATH,
        *,
        run_id: str = "",
        wait_timeout_s: float = 0.0,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.run_id = run_id
        self.wait_timeout_s = max(0.0, float(wait_timeout_s))
        self._fh: Any = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        deadline = time.monotonic() + self.wait_timeout_s
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    fh.seek(0)
                    holder = fh.read().strip() or "unknown holder"
                    fh.close()
                    raise Law5SafetyError(
                        f"GPU lock {self.lock_path} is held by another process ({holder})"
                    ) from exc
                time.sleep(0.2)
        fh.seek(0)
        fh.truncate()
        fh.write(
            f"pid={os.getpid()} run_id={self.run_id} "
            f"started_utc={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        )
        fh.flush()
        self._fh = fh

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    def __enter__(self) -> "GpuModelLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


def _ancestor_pids(ps_rows: Sequence[Mapping[str, Any]]) -> set[int]:
    parent_map = {int(r["pid"]): int(r["ppid"]) for r in ps_rows}
    anc: set[int] = set()
    cur = os.getpid()
    while cur > 1 and cur not in anc:
        anc.add(cur)
        cur = parent_map.get(cur, 1)
    return anc


def _parse_ps_table() -> list[dict[str, Any]]:
    rc, out, _ = _run_cmd(["ps", "-axww", "-o", "pid=,pgid=,ppid=,command="])
    if rc != 0:
        return []
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        rows.append(
            {
                "pid": int(parts[0]),
                "pgid": int(parts[1]),
                "ppid": int(parts[2]),
                "command": parts[3],
            }
        )
    return rows


_MTPLX_MODEL_SUBCMDS = frozenset({"serve", "start", "quickstart", "run", "chat", "bench"})
_HARMLESS_FLAGS = frozenset({"--dry-run", "--help", "-h", "--version"})


def scan_competing_model_processes(
    *,
    extra_binary_names: Sequence[str] = (),
    exclude_pids: set[int] | None = None,
    ps_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Law 5 check: list any active model-serving processes excluding our ancestry."""
    rows = list(ps_rows) if ps_rows is not None else _parse_ps_table()
    ignore = _ancestor_pids(rows) | set(exclude_pids or set())
    extra_bins = {Path(b).name.lower() for b in extra_binary_names if b}
    competing: list[dict[str, Any]] = []
    for row in rows:
        pid = int(row["pid"])
        if pid in ignore:
            continue
        cmd = str(row.get("command") or "").strip()
        if not cmd:
            continue
        tokens = cmd.split()
        if any(tok in _HARMLESS_FLAGS for tok in tokens):
            continue
        exe_base = Path(tokens[0]).name.lower()
        is_match = False
        if "mtplx.server" in cmd:
            is_match = True
        elif exe_base in ("mtplx",) and len(tokens) > 1 and tokens[1] in _MTPLX_MODEL_SUBCMDS:
            is_match = True
        elif (
            ("python" in exe_base)
            and any(t in ("mtplx", "mtplx.cli") for t in tokens[1:4])
            and any(t in _MTPLX_MODEL_SUBCMDS for t in tokens[1:6])
        ):
            is_match = True
        elif extra_bins and exe_base in extra_bins:
            is_match = True
        if is_match:
            competing.append({"pid": pid, "pgid": int(row["pgid"]), "command": cmd[:240]})
    return competing


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def port_has_listener(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, int(port))) == 0


def stop_server_and_wait(
    proc: Any,
    *,
    port: int,
    pre_load_mem: Mapping[str, int | None] | None = None,
    grace_timeout_s: float = 20.0,
    kill_timeout_s: float = 10.0,
    memory_wait_s: float = 30.0,
    read_mem_fn: Callable[[], Mapping[str, int | None]] = read_system_memory_snapshot,
    port_check_fn: Callable[[int], bool] = port_has_listener,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Law 5 mandatory teardown: stop server, wait for PID exit + port close + memory check."""
    pid = getattr(proc, "pid", None)
    used_sigkill = False
    events: list[str] = []

    if proc.poll() is None:
        events.append("send_sigterm")
        try:
            pgid = os.getpgid(pid) if pid is not None else None
            if pgid is not None and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=grace_timeout_s)
            events.append("exited_after_sigterm")
        except subprocess.TimeoutExpired:
            used_sigkill = True
            events.append("send_sigkill")
            try:
                pgid = os.getpgid(pid) if pid is not None else None
                if pgid is not None and pgid != os.getpgrp():
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait(timeout=kill_timeout_s)
            events.append("exited_after_sigkill")
    else:
        events.append("already_exited")

    # Wait for TCP listener on port to close completely.
    port_deadline = time.monotonic() + 15.0
    while port_check_fn(port):
        if time.monotonic() >= port_deadline:
            raise Law5SafetyError(
                f"Port {port} still has an active listener after stopping PID {pid}"
            )
        sleep_fn(0.2)
    events.append("port_closed")

    # Re-check system memory recovery before returning (Law 5: never reload blindly).
    mem_now = read_mem_fn()
    pre_avail = (pre_load_mem or {}).get("available_bytes")
    if pre_avail is not None and mem_now.get("available_bytes") is not None:
        target = max(0, int(pre_avail) - MEMORY_RECOVERY_TOLERANCE_BYTES)
        mem_deadline = time.monotonic() + max(0.0, float(memory_wait_s))
        while int(mem_now["available_bytes"] or 0) < target and time.monotonic() < mem_deadline:
            sleep_fn(0.5)
            mem_now = read_mem_fn()
    events.append("memory_rechecked")

    return {
        "pid": pid,
        "returncode": proc.poll(),
        "used_sigkill": used_sigkill,
        "events": events,
        "memory_after": dict(mem_now),
    }


class MemoryWatchdog:
    """Background Law 5 swap/memory watchdog monitoring a running arm process."""

    def __init__(
        self,
        *,
        pid: int | None,
        on_trip: Callable[[str], None] | None = None,
        interval_s: float = 1.0,
        swap_kill_mb: float = WATCHDOG_SWAP_KILL_MB,
        available_floor_bytes: int = WATCHDOG_AVAILABLE_FLOOR_BYTES,
        compressor_runaway_bytes: int = WATCHDOG_COMPRESSOR_RUNAWAY_BYTES,
        read_mem_fn: Callable[[], Mapping[str, int | None]] = read_system_memory_snapshot,
        read_rss_fn: Callable[[int], float | None] = read_process_footprint_gb,
    ) -> None:
        self.pid = pid
        self.on_trip = on_trip
        self.interval_s = max(0.1, float(interval_s))
        self.swap_kill_mb = float(swap_kill_mb)
        self.available_floor_bytes = int(available_floor_bytes)
        self.compressor_runaway_bytes = int(compressor_runaway_bytes)
        self._read_mem = read_mem_fn
        self._read_rss = read_rss_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = dict(self._read_mem())
        self.peak_footprint_gb: float | None = None
        self.max_swap_delta_mb: float = 0.0
        self.oom_tripped: bool = False
        self.trip_reason: str | None = None

    def sample_once(self) -> None:
        snap = self._read_mem()
        base_swap = self.baseline.get("swap_used_bytes")
        cur_swap = snap.get("swap_used_bytes")
        if base_swap is not None and cur_swap is not None:
            delta_mb = max(0.0, (float(cur_swap) - float(base_swap)) / float(MIB))
            if delta_mb > self.max_swap_delta_mb:
                self.max_swap_delta_mb = round(delta_mb, 2)
            if delta_mb > self.swap_kill_mb:
                self._trip(f"swap_growth:{delta_mb:.1f}MB>{self.swap_kill_mb:.1f}MB")

        avail = snap.get("available_bytes")
        if avail is not None and int(avail) < self.available_floor_bytes:
            self._trip(
                f"available_below_floor:{int(avail) / GIB:.2f}GB<{self.available_floor_bytes / GIB:.2f}GB"
            )

        base_comp = self.baseline.get("compressor_bytes")
        cur_comp = snap.get("compressor_bytes")
        if base_comp is not None and cur_comp is not None:
            comp_growth = int(cur_comp) - int(base_comp)
            if comp_growth > self.compressor_runaway_bytes:
                self._trip(
                    f"compressor_runaway:+{comp_growth / GIB:.1f}GB>{self.compressor_runaway_bytes / GIB:.1f}GB"
                )

        if self.pid is not None:
            rss = self._read_rss(self.pid)
            if rss is not None and (self.peak_footprint_gb is None or rss > self.peak_footprint_gb):
                self.peak_footprint_gb = rss

    def _trip(self, reason: str) -> None:
        if self.oom_tripped:
            return
        self.oom_tripped = True
        self.trip_reason = reason
        if self.on_trip is not None:
            try:
                self.on_trip(reason)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, name="v3-mem-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.sample_once()


# ---------------------------------------------------------------------------
# Law 5 Thermal Fan Controller (Restores App Daemon's Own Setting, NOT "auto"!)
# ---------------------------------------------------------------------------


@dataclass
class FanRestoreSnapshot:
    """Captured pre-run fan and app-daemon state so teardown restores accurately."""

    captured_utc: str
    app_settings_path: str
    app_settings_fan_mode: str | None
    daemon_port: int
    daemon_live: bool
    daemon_fan_mode: str | None
    pre_run_hardware_fans: list[dict[str, Any]] = field(default_factory=list)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
    timeout_s: float = 2.0,
) -> tuple[int, dict[str, Any] | None]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except Exception:
        return 0, None


class ThermalFanController:
    """Law 5 max-fan controller that restores the app daemon's own fan setting."""

    def __init__(
        self,
        *,
        thermalforge_path: Path = DEFAULT_THERMALFORGE_PATH,
        app_settings_path: Path = DEFAULT_APP_SETTINGS_PATH,
        run_cmd_fn: Callable[..., tuple[int, str, str]] = _run_cmd,
        http_json_fn: Callable[..., tuple[int, dict[str, Any] | None]] = _http_json,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.thermalforge_path = Path(thermalforge_path)
        self.app_settings_path = Path(app_settings_path)
        self._run_cmd = run_cmd_fn
        self._http_json = http_json_fn
        self._sleep = sleep_fn
        self.snapshot: FanRestoreSnapshot | None = None
        self.max_fan_enabled: bool = False
        self._restored: bool = False

    def read_hardware_status(self) -> dict[str, Any] | None:
        if not self.thermalforge_path.exists():
            return None
        rc, out, _ = self._run_cmd([str(self.thermalforge_path), "status"], timeout_s=10.0)
        if rc != 0 or not out:
            return None
        try:
            data = json.loads(out)
            return data if isinstance(data, dict) else None
        except ValueError:
            return None

    def capture_pre_run_snapshot(self, *, save_path: Path | None = None) -> FanRestoreSnapshot:
        """Read app settings, live app daemon /health fan_mode, and hardware status."""
        settings_fan_mode: str | None = None
        daemon_port = FOUNDER_APP_PORT
        if self.app_settings_path.is_file():
            try:
                cfg = json.loads(self.app_settings_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    raw_mode = cfg.get("fan_mode")
                    if raw_mode is not None:
                        settings_fan_mode = str(raw_mode).strip().lower()
                    raw_port = cfg.get("port")
                    if isinstance(raw_port, int) and 1 <= raw_port <= 65535:
                        daemon_port = raw_port
            except (OSError, ValueError):
                pass

        daemon_live = False
        daemon_fan_mode: str | None = None
        status_code, health = self._http_json(
            f"http://127.0.0.1:{daemon_port}/health", method="GET", timeout_s=1.5
        )
        if status_code == 200 and isinstance(health, dict) and health.get("ok"):
            daemon_live = True
            if health.get("fan_mode"):
                daemon_fan_mode = str(health["fan_mode"]).strip().lower()

        hw = self.read_hardware_status()
        hw_fans = list(hw.get("fans") or []) if isinstance(hw, dict) else []

        snap = FanRestoreSnapshot(
            captured_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            app_settings_path=str(self.app_settings_path),
            app_settings_fan_mode=settings_fan_mode,
            daemon_port=daemon_port,
            daemon_live=daemon_live,
            daemon_fan_mode=daemon_fan_mode,
            pre_run_hardware_fans=hw_fans,
        )
        self.snapshot = snap
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(
                json.dumps(asdict(snap), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return snap

    def enable_max_fan_and_verify(
        self,
        *,
        timeout_s: float = 60.0,
        poll_interval_s: float = 2.0,
        min_fraction_of_max: float = FAN_VERIFIED_MAX_FRACTION,
        snapshot_save_path: Path | None = None,
    ) -> dict[str, Any]:
        """Set max fans via ``sudo -n thermalforge max`` and poll RPM until verified."""
        if self.snapshot is None:
            self.capture_pre_run_snapshot(save_path=snapshot_save_path)
        if not self.thermalforge_path.exists():
            raise Law5SafetyError(
                f"thermalforge binary not found at {self.thermalforge_path}"
            )
        rc, _out, err = self._run_cmd(
            ["sudo", "-n", str(self.thermalforge_path), "max"], timeout_s=30.0
        )
        if rc != 0:
            raise Law5SafetyError(
                f"sudo -n {self.thermalforge_path} max failed (rc={rc}): {err[:240]}"
            )
        self.max_fan_enabled = True
        self._restored = False

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        last_rpms: list[float] = []
        while True:
            st = self.read_hardware_status()
            fans = list((st or {}).get("fans") or [])
            if fans:
                last_rpms = [float(f.get("actual_rpm") or 0.0) for f in fans]
                all_ramped = all(
                    f.get("max_rpm")
                    and float(f.get("actual_rpm") or 0.0)
                    >= float(min_fraction_of_max) * float(f["max_rpm"])
                    for f in fans
                )
                if all_ramped:
                    return {
                        "verified": True,
                        "rpms": last_rpms,
                        "min_rpm": round(min(last_rpms), 1),
                        "mean_rpm": round(sum(last_rpms) / len(last_rpms), 1),
                        "max_rpms": [float(f.get("max_rpm") or 0.0) for f in fans],
                    }
            if time.monotonic() >= deadline:
                raise Law5SafetyError(
                    f"Fans failed to reach {int(min_fraction_of_max * 100)}% max RPM "
                    f"within {timeout_s:.0f}s (last actual RPMs: {last_rpms})"
                )
            self._sleep(poll_interval_s)

    def resolve_restore_action(self) -> dict[str, Any]:
        """Compute exact restore action honoring the app daemon's own fan setting."""
        snap = self.snapshot
        if snap is None:
            return {"kind": "noop", "reason": "no_snapshot"}

        # Priority 1: If the user's app daemon is live (at start or now), hand
        # fan ownership back via POST /v1/mtplx/thermal/fan_mode with its own mode!
        daemon_mode = snap.daemon_fan_mode or snap.app_settings_fan_mode
        if snap.daemon_live and daemon_mode:
            return {
                "kind": "app_daemon_api",
                "port": snap.daemon_port,
                "mode": daemon_mode,
                "reason": "restore_live_app_daemon_fan_mode",
            }

        # Check whether the app daemon came up while the run was in progress.
        st_code, health = self._http_json(
            f"http://127.0.0.1:{snap.daemon_port}/health", method="GET", timeout_s=1.0
        )
        if st_code == 200 and isinstance(health, dict) and health.get("ok"):
            live_mode = (
                str(health.get("fan_mode")).strip().lower()
                if health.get("fan_mode")
                else snap.app_settings_fan_mode
            )
            if live_mode:
                return {
                    "kind": "app_daemon_api",
                    "port": snap.daemon_port,
                    "mode": live_mode,
                    "reason": "restore_running_app_daemon_fan_mode",
                }

        # Priority 2: Honor pre-run hardware state if fans were already max or manual.
        hw_fans = snap.pre_run_hardware_fans
        if hw_fans:
            modes = {str(f.get("mode") or "").strip().lower() for f in hw_fans}
            if "max" in modes:
                return {
                    "kind": "thermalforge_max",
                    "reason": "restore_pre_run_hardware_max",
                }
            if any(m not in ("auto", "automatic", "default", "system", "") for m in modes):
                targets = [
                    int(f["target_rpm"])
                    for f in hw_fans
                    if isinstance(f.get("target_rpm"), (int, float)) and f["target_rpm"] > 0
                ]
                if targets:
                    return {
                        "kind": "thermalforge_set",
                        "target_rpm": int(round(sum(targets) / len(targets))),
                        "reason": "restore_pre_run_hardware_manual_rpm",
                    }

        # Priority 3: If the app's persisted setting explicitly pins max fans
        # and no hardware auto state overrides it, preserve app setting; if
        # pre-run hardware was explicitly auto with no daemon running, restore
        # that pre-run hardware auto curve while logging app_settings_fan_mode.
        if not hw_fans and snap.app_settings_fan_mode == "max":
            return {
                "kind": "thermalforge_max",
                "reason": "restore_app_settings_max",
            }

        return {
            "kind": "thermalforge_auto",
            "reason": "restore_pre_run_hardware_auto_no_live_daemon",
            "app_settings_fan_mode": snap.app_settings_fan_mode,
        }

    def restore(self, *, save_result_path: Path | None = None) -> dict[str, Any]:
        """Idempotently restore the app daemon's fan setting (safe in finally & signals)."""
        if self._restored or not self.max_fan_enabled:
            return {"restored": False, "skipped": True, "reason": "not_active_or_already_restored"}
        self._restored = True
        plan = self.resolve_restore_action()
        result: dict[str, Any] = {"plan": plan, "ok": False}

        kind = plan["kind"]
        if kind == "app_daemon_api":
            code, resp = self._http_json(
                f"http://127.0.0.1:{plan['port']}/v1/mtplx/thermal/fan_mode",
                method="POST",
                body={"mode": plan["mode"]},
                timeout_s=5.0,
            )
            result["http_status"] = code
            result["response"] = resp
            result["ok"] = 200 <= code < 300
            if not result["ok"]:
                # Fallback if daemon API failed mid-shutdown: preserve max if mode=="max"
                if plan["mode"] == "max":
                    rc, _, err = self._run_cmd(
                        ["sudo", "-n", str(self.thermalforge_path), "max"], timeout_s=15.0
                    )
                    result["fallback"] = {"kind": "thermalforge_max", "rc": rc, "stderr": err}
                    result["ok"] = rc == 0
        elif kind == "thermalforge_max":
            rc, _, err = self._run_cmd(
                ["sudo", "-n", str(self.thermalforge_path), "max"], timeout_s=15.0
            )
            result["rc"] = rc
            result["stderr"] = err
            result["ok"] = rc == 0
        elif kind == "thermalforge_set":
            rc, _, err = self._run_cmd(
                ["sudo", "-n", str(self.thermalforge_path), "set", str(plan["target_rpm"])],
                timeout_s=15.0,
            )
            result["rc"] = rc
            result["stderr"] = err
            result["ok"] = rc == 0
        elif kind == "thermalforge_auto":
            rc, _, err = self._run_cmd(
                ["sudo", "-n", str(self.thermalforge_path), "auto"], timeout_s=15.0
            )
            result["rc"] = rc
            result["stderr"] = err
            result["ok"] = rc == 0
        else:
            result["ok"] = True

        if save_result_path is not None:
            try:
                save_result_path.parent.mkdir(parents=True, exist_ok=True)
                save_result_path.write_text(
                    json.dumps(result, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        return result


# ---------------------------------------------------------------------------
# Arm Specs, 6 Tranches & Interleaved Schedule Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """Isolated runtime arm definition (MTPLX worktree/venv or external CLI)."""

    arm_id: str
    arm_label: str
    arm_role: str
    compute_mode: str = "lossless"
    is_external: bool = False
    worktree_path: str | None = None
    venv_python: str | None = None
    git_sha: str = "unknown"
    extra_serve_args: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    cmd_template: tuple[str, ...] | None = None
    health_path: str = "/health"
    chat_path: str = "/v1/chat/completions"
    anthropic_path: str = "/v1/messages"
    log_spec_regex: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "arm_label": self.arm_label,
            "arm_role": self.arm_role,
            "compute_mode": self.compute_mode,
            "is_external": self.is_external,
            "worktree_path": self.worktree_path,
            "venv_python": self.venv_python,
            "git_sha": self.git_sha,
            "extra_serve_args": list(self.extra_serve_args),
            "extra_env": dict(self.extra_env),
            "cmd_template": list(self.cmd_template) if self.cmd_template is not None else None,
            "health_path": self.health_path,
            "chat_path": self.chat_path,
            "anthropic_path": self.anthropic_path,
            "log_spec_regex": self.log_spec_regex,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArmSpec":
        role = str(data.get("arm_role") or rs.ROLE_EXTERNAL_DEFAULT)
        if role not in rs.VALID_ARM_ROLES:
            raise ValueError(f"Unsupported arm_role {role!r}; valid={sorted(rs.VALID_ARM_ROLES)}")
        cmd_raw = data.get("cmd_template")
        cmd_tuple = tuple(str(x) for x in cmd_raw) if isinstance(cmd_raw, list) else (
            tuple(str(cmd_raw).split()) if isinstance(cmd_raw, str) and cmd_raw.strip() else None
        )
        return cls(
            arm_id=str(data["arm_id"]),
            arm_label=str(data.get("arm_label") or data["arm_id"]),
            arm_role=role,
            compute_mode=str(data.get("compute_mode") or role),
            is_external=bool(data.get("is_external", role in rs.EXTERNAL_ARM_ROLES)),
            worktree_path=str(data["worktree_path"]) if data.get("worktree_path") else None,
            venv_python=str(data["venv_python"]) if data.get("venv_python") else None,
            git_sha=str(data.get("git_sha") or "external"),
            extra_serve_args=tuple(str(x) for x in (data.get("extra_serve_args") or ())),
            extra_env={str(k): str(v) for k, v in (data.get("extra_env") or {}).items()},
            cmd_template=cmd_tuple,
            health_path=str(data.get("health_path") or "/health"),
            chat_path=str(data.get("chat_path") or "/v1/chat/completions"),
            anthropic_path=str(data.get("anthropic_path") or "/v1/messages"),
            log_spec_regex=str(data["log_spec_regex"]) if data.get("log_spec_regex") else None,
        )


@dataclass(frozen=True)
class WorkloadCase:
    """Single qualification workload cell inside a tranche."""

    tranche: str
    case_id: str
    model_pack: str
    workload_kind: str
    prompt_target_tokens: int
    expected_completion_tokens: int
    temperature: float
    top_p: float
    top_k: int
    eligible_roles: tuple[str, ...]
    includes_warm_followup: bool = False
    includes_image: bool = False
    concurrency_streams: int = 1
    ttft_bar_s: float | None = None
    client_name: str | None = None
    api_format: str = "openai"
    case_env: dict[str, str] = field(default_factory=dict)
    description: str = ""


# Canonical 6-tranche qualification catalog matching MTPLX v3 Plan & Founder Laws.
# Native samplers strictly match AGENTS.md Model Catalog:
#   - Qwen 3.8 (27B, Flash-Next): temperature 1.0, top_p 0.95, top_k 20 (NEVER 0.6!)
#   - Qwen 3.5 / 3.6 (4B, 9B, 35B-A3B): temperature 0.6, top_p 0.95, top_k 20
#   - Inkling-2-Mini: temperature 1.0, top_p 0.95, top_k 20
ALL_MTPLX_AND_EXT: tuple[str, ...] = (
    rs.ROLE_BASELINE_RELEASE,
    rs.ROLE_CANDIDATE_LOSSLESS,
    rs.ROLE_CANDIDATE_SMODE_STD,
    rs.ROLE_CANDIDATE_SMODE_EXTREME,
    rs.ROLE_EXTERNAL_EXACT,
    rs.ROLE_EXTERNAL_DEFAULT,
)
LOSSLESS_AND_EXT: tuple[str, ...] = (
    rs.ROLE_BASELINE_RELEASE,
    rs.ROLE_CANDIDATE_LOSSLESS,
    rs.ROLE_EXTERNAL_EXACT,
    rs.ROLE_EXTERNAL_DEFAULT,
)
V3_LOSSLESS_ONLY: tuple[str, ...] = (
    rs.ROLE_BASELINE_RELEASE,
    rs.ROLE_CANDIDATE_LOSSLESS,
)
V3_SMODE_PAIR: tuple[str, ...] = (
    rs.ROLE_CANDIDATE_LOSSLESS,
    rs.ROLE_CANDIDATE_SMODE_STD,
    rs.ROLE_CANDIDATE_SMODE_EXTREME,
    rs.ROLE_EXTERNAL_DEFAULT,
)

TRANCHE_CATALOG: dict[str, tuple[WorkloadCase, ...]] = {
    # Tranche 1: 35B-A3B (code-rewrite 4-gram copy, coding, prose, image + cached follow-up)
    "T1": (
        WorkloadCase(
            tranche="T1",
            case_id="t1_35b_code_rewrite_4gram",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="code_rewrite_4gram",
            prompt_target_tokens=4096,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            description="35B-A3B code-rewrite 4-gram lookup copy chain (lossless + S-Mode + external)",
        ),
        WorkloadCase(
            tranche="T1",
            case_id="t1_35b_coding",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="coding",
            prompt_target_tokens=4096,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            description="35B-A3B coding generation (lossless + S-Mode + external)",
        ),
        WorkloadCase(
            tranche="T1",
            case_id="t1_35b_prose",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="prose",
            prompt_target_tokens=2048,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            description="35B-A3B prose generation (lossless + S-Mode + external)",
        ),
        WorkloadCase(
            tranche="T1",
            case_id="t1_35b_image_cached_followup",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="image_cached_followup",
            prompt_target_tokens=2048,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            includes_image=True,
            description="35B-A3B multimodal image turn + cached warm follow-up",
        ),
    ),
    # Tranche 2: 27B, 9B, 4B (short/cold/warm, 32K-128K long-context S-Mode, image + cached follow-up)
    "T2": (
        WorkloadCase(
            tranche="T2",
            case_id="t2_27b_short_cold_warm",
            model_pack="Qwen3.8-27B-MTPLX-Optimized-Speed",
            workload_kind="short_cold_warm",
            prompt_target_tokens=2048,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            description="27B Qwen3.8 cold/warm short turn (temp=1.0 native sampler)",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_27b_longctx_32k_smode",
            model_pack="Qwen3.8-27B-MTPLX-Optimized-Speed",
            workload_kind="long_context",
            prompt_target_tokens=32768,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="27B Qwen3.8 32K long-context Lossless vs S-Mode Std/Extreme",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_27b_longctx_128k_smode",
            model_pack="Qwen3.8-27B-MTPLX-Optimized-Speed",
            workload_kind="long_context",
            prompt_target_tokens=131072,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="27B Qwen3.8 128K long-context Lossless vs S-Mode Std/Extreme",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_27b_image_cached_followup",
            model_pack="Qwen3.8-27B-MTPLX-Optimized-Speed",
            workload_kind="image_cached_followup",
            prompt_target_tokens=2048,
            expected_completion_tokens=192,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            includes_warm_followup=True,
            includes_image=True,
            description="27B Qwen3.8 multimodal image turn + cached warm follow-up",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_9b_short_cold_warm",
            model_pack="MiMo-9B-6bit",
            workload_kind="short_cold_warm",
            prompt_target_tokens=2048,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            description="9B cold/warm short turn",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_9b_longctx_32k_smode",
            model_pack="MiMo-9B-6bit",
            workload_kind="long_context",
            prompt_target_tokens=32768,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="9B 32K long-context Lossless vs S-Mode",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_4b_short_cold_warm",
            model_pack="Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed",
            workload_kind="short_cold_warm",
            prompt_target_tokens=2048,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=ALL_MTPLX_AND_EXT,
            includes_warm_followup=True,
            description="4B cold/warm short turn",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_4b_longctx_32k_smode",
            model_pack="Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed",
            workload_kind="long_context",
            prompt_target_tokens=32768,
            expected_completion_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="4B 32K long-context Lossless vs S-Mode",
        ),
        WorkloadCase(
            tranche="T2",
            case_id="t2_4b_image_cached_followup",
            model_pack="Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed",
            workload_kind="image_cached_followup",
            prompt_target_tokens=2048,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            includes_image=True,
            description="4B multimodal image turn + cached warm follow-up",
        ),
    ),
    # Tranche 3: Inkling-2-Mini (W8 baseline vs toggleable bfloat_mma / cached_residual_mix, 16K code)
    "T3": (
        WorkloadCase(
            tranche="T3",
            case_id="t3_inkling_w8_baseline_16k_code",
            model_pack="Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
            workload_kind="coding_16k",
            prompt_target_tokens=16384,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            case_env={
                "MTPLX_INKLING_BFLOAT_MMA": "0",
                "MTPLX_INKLING_CACHED_RESIDUAL_MIX": "0",
            },
            description="Inkling-2-Mini W8 baseline at 16K code (both toggles OFF)",
        ),
        WorkloadCase(
            tranche="T3",
            case_id="t3_inkling_bfloat_mma_16k_code",
            model_pack="Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
            workload_kind="coding_16k",
            prompt_target_tokens=16384,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=(rs.ROLE_CANDIDATE_LOSSLESS,),
            case_env={
                "MTPLX_INKLING_BFLOAT_MMA": "1",
                "MTPLX_INKLING_CACHED_RESIDUAL_MIX": "0",
            },
            description="Inkling-2-Mini toggleable bfloat_mma ON at 16K code",
        ),
        WorkloadCase(
            tranche="T3",
            case_id="t3_inkling_cached_residual_mix_16k_code",
            model_pack="Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
            workload_kind="coding_16k",
            prompt_target_tokens=16384,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=(rs.ROLE_CANDIDATE_LOSSLESS,),
            case_env={
                "MTPLX_INKLING_BFLOAT_MMA": "0",
                "MTPLX_INKLING_CACHED_RESIDUAL_MIX": "1",
            },
            description="Inkling-2-Mini toggleable cached_residual_mix ON at 16K code",
        ),
        WorkloadCase(
            tranche="T3",
            case_id="t3_inkling_combined_toggles_16k_code",
            model_pack="Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
            workload_kind="coding_16k",
            prompt_target_tokens=16384,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=(rs.ROLE_CANDIDATE_LOSSLESS,),
            case_env={
                "MTPLX_INKLING_BFLOAT_MMA": "1",
                "MTPLX_INKLING_CACHED_RESIDUAL_MIX": "1",
            },
            description="Inkling-2-Mini both bfloat_mma + cached_residual_mix ON at 16K code",
        ),
    ),
    # Tranche 4: Flash-Next (STRICTLY gated by --include-flash-next!)
    "T4": (
        WorkloadCase(
            tranche="T4",
            case_id="t4_flash_next_64k_lossless",
            model_pack="Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            workload_kind="long_context_qsa",
            prompt_target_tokens=65536,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            description="Flash-Next 64K lossless (temp=1.0 native sampler)",
        ),
        WorkloadCase(
            tranche="T4",
            case_id="t4_flash_next_128k_lossless",
            model_pack="Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            workload_kind="long_context_qsa",
            prompt_target_tokens=131072,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            description="Flash-Next 128K lossless (temp=1.0 native sampler)",
        ),
        WorkloadCase(
            tranche="T4",
            case_id="t4_flash_next_64k_qsa_smode",
            model_pack="Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            workload_kind="long_context_qsa_smode",
            prompt_target_tokens=65536,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="Flash-Next 64K QSA S-Mode Standard & Extreme",
        ),
        WorkloadCase(
            tranche="T4",
            case_id="t4_flash_next_128k_qsa_smode",
            model_pack="Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            workload_kind="long_context_qsa_smode",
            prompt_target_tokens=131072,
            expected_completion_tokens=256,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_SMODE_PAIR,
            description="Flash-Next 128K QSA S-Mode Standard & Extreme",
        ),
    ),
    # Tranche 5: Unified Concurrency (B = 1, 3, 4, 5, 8; mixed 1K/long; 2.9s 4-stream TTFT bar!)
    "T5": (
        WorkloadCase(
            tranche="T5",
            case_id="t5_conc_b1_mixed",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="concurrency_mixed",
            prompt_target_tokens=1024,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            concurrency_streams=1,
            description="Unified concurrency B=1 baseline",
        ),
        WorkloadCase(
            tranche="T5",
            case_id="t5_conc_b3_mixed",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="concurrency_mixed",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            concurrency_streams=3,
            description="Unified concurrency B=3 mixed 1K/long contexts",
        ),
        WorkloadCase(
            tranche="T5",
            case_id="t5_conc_b4_mixed",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="concurrency_mixed",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            concurrency_streams=4,
            ttft_bar_s=CONCURRENCY_B4_TTFT_BAR_S,
            description="Unified concurrency B=4 mixed 1K/long (must beat 2.9s worst-stream TTFT bar)",
        ),
        WorkloadCase(
            tranche="T5",
            case_id="t5_conc_b5_mixed",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="concurrency_mixed",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            concurrency_streams=5,
            description="Unified concurrency B=5 mixed 1K/long contexts",
        ),
        WorkloadCase(
            tranche="T5",
            case_id="t5_conc_b8_mixed",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="concurrency_mixed",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=LOSSLESS_AND_EXT,
            concurrency_streams=8,
            description="Unified concurrency B=8 mixed 1K/long contexts",
        ),
    ),
    # Tranche 6: 5-Client Replay (Pi, OpenCode, Claude Code, Codex, Hermes + tool loops + screenshots)
    "T6": (
        WorkloadCase(
            tranche="T6",
            case_id="t6_client_pi_replay",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="client_replay",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            includes_image=True,
            client_name="pi",
            api_format="openai",
            description="Pi client payload + tool loop + screenshot turn + reasoning_effort=medium",
        ),
        WorkloadCase(
            tranche="T6",
            case_id="t6_client_opencode_replay",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="client_replay",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            client_name="opencode",
            api_format="openai",
            description="OpenCode client payload + multi-turn tool loop",
        ),
        WorkloadCase(
            tranche="T6",
            case_id="t6_client_claude_code_replay",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="client_replay",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            includes_image=True,
            client_name="claude_code",
            api_format="anthropic",
            description="Claude Code Anthropic /v1/messages payload + tool loop + screenshot",
        ),
        WorkloadCase(
            tranche="T6",
            case_id="t6_client_codex_replay",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="client_replay",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            client_name="codex",
            api_format="openai",
            description="Codex client payload + reasoning_effort=medium + tool loop",
        ),
        WorkloadCase(
            tranche="T6",
            case_id="t6_client_hermes_replay",
            model_pack="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            workload_kind="client_replay",
            prompt_target_tokens=4096,
            expected_completion_tokens=192,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            eligible_roles=V3_LOSSLESS_ONLY,
            includes_warm_followup=True,
            includes_image=True,
            client_name="hermes",
            api_format="openai",
            description="Hermes client payload + tool loop + screenshot turn",
        ),
    ),
}


def parse_tranche_selection(
    raw: str, *, include_flash_next: bool = False
) -> list[str]:
    """Parse ``--tranches`` spec while strictly enforcing the Law 5 Flash-Next gate."""
    text = str(raw or "1,2,3,5,6").strip().lower()
    if text == "all":
        selected = ["T1", "T2", "T3", "T5", "T6"]
        if include_flash_next:
            selected.insert(3, "T4")
        return selected

    aliases = {
        "1": "T1",
        "t1": "T1",
        "2": "T2",
        "t2": "T2",
        "3": "T3",
        "t3": "T3",
        "4": "T4",
        "t4": "T4",
        "5": "T5",
        "t5": "T5",
        "6": "T6",
        "t6": "T6",
    }
    out: list[str] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in aliases:
            raise ValueError(f"Unknown tranche specifier {tok!r}; expected 1..6 or 'all'")
        canonical = aliases[tok]
        if canonical == "T4" and not include_flash_next:
            raise Law5SafetyError(
                "Tranche 4 (Flash-Next 64K/128K) requires explicit --include-flash-next "
                "under an overnight machine grant (Law 5)."
            )
        if canonical not in out:
            out.append(canonical)
    if not out:
        raise ValueError("No tranches selected")
    return out


@dataclass(frozen=True)
class ScheduledStep:
    """One atomic interleaved execution step (deterministic ``step_id`` for resume)."""

    step_id: str
    tranche: str
    model_pack: str
    pair_index: int
    sequence_index: int
    arm_id: str
    arm_role: str
    case_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_interleaved_schedule(
    tranches: Sequence[str],
    arms: Sequence[ArmSpec],
    *,
    pairs: int = 2,
    pattern: str = "abab",
) -> list[ScheduledStep]:
    """Build deterministic interleaved ``A B A B`` (or ``A B B A``) step schedule.

    Groups by ``(tranche, model_pack)`` so each arm boot runs all eligible cases
    for that pack inside one pair before cleanly stopping and handing off to the
    next arm, repeating for ``pairs`` rounds to cancel thermal drift (Law 6).
    """
    n_pairs = max(1, int(pairs))
    pat = str(pattern or "abab").strip().lower()
    if pat not in ("abab", "abba"):
        raise ValueError(f"Unsupported interleaved pattern {pattern!r}; expected 'abab' or 'abba'")

    steps: list[ScheduledStep] = []
    seq = 0

    for tranche in tranches:
        cases = TRANCHE_CATALOG.get(tranche, ())
        # Preserve deterministic pack order within the tranche
        packs_order: list[str] = []
        by_pack: dict[str, list[WorkloadCase]] = {}
        for case in cases:
            if case.model_pack not in by_pack:
                packs_order.append(case.model_pack)
                by_pack[case.model_pack] = []
            by_pack[case.model_pack].append(case)

        for pack in packs_order:
            pack_cases = by_pack[pack]
            # Filter arms that have at least one eligible case in this pack
            active_arms = [
                arm
                for arm in arms
                if any(arm.arm_role in c.eligible_roles for c in pack_cases)
            ]
            if not active_arms:
                continue

            for pair_idx in range(n_pairs):
                ordered_arms = (
                    list(active_arms)
                    if (pat == "abab" or pair_idx % 2 == 0)
                    else list(reversed(active_arms))
                )
                for arm in ordered_arms:
                    for case in pack_cases:
                        if arm.arm_role not in case.eligible_roles:
                            continue
                        step_id = (
                            f"{tranche}:p{pair_idx}:arm={arm.arm_id}:case={case.case_id}"
                        )
                        steps.append(
                            ScheduledStep(
                                step_id=step_id,
                                tranche=tranche,
                                model_pack=pack,
                                pair_index=pair_idx,
                                sequence_index=seq,
                                arm_id=arm.arm_id,
                                arm_role=arm.arm_role,
                                case_id=case.case_id,
                            )
                        )
                        seq += 1

    return steps


def build_default_arms(
    *,
    baseline_root: Path | None = None,
    baseline_venv: Path | None = None,
    baseline_sha: str = BASELINE_RELEASE_SHA,
    candidate_root: Path = REPO_ROOT,
    candidate_venv: Path | None = None,
    candidate_sha: str = "HEAD",
    include_smode: bool = True,
    external_arms: Sequence[ArmSpec] = (),
) -> list[ArmSpec]:
    """Construct standard isolated MTPLX arms + any parameterized external arms."""
    arms: list[ArmSpec] = [
        ArmSpec(
            arm_id="v2_13_3",
            arm_label=BASELINE_RELEASE_LABEL,
            arm_role=rs.ROLE_BASELINE_RELEASE,
            compute_mode="lossless",
            is_external=False,
            worktree_path=str(baseline_root) if baseline_root else None,
            venv_python=str(baseline_venv) if baseline_venv else None,
            git_sha=baseline_sha,
            extra_serve_args=(),
        ),
        ArmSpec(
            arm_id="v3_lossless",
            arm_label="MTPLX v3 Lossless",
            arm_role=rs.ROLE_CANDIDATE_LOSSLESS,
            compute_mode="lossless",
            is_external=False,
            worktree_path=str(candidate_root),
            venv_python=str(candidate_venv) if candidate_venv else None,
            git_sha=candidate_sha,
            extra_serve_args=(),
        ),
    ]
    if include_smode:
        arms.append(
            ArmSpec(
                arm_id="v3_smode_std",
                arm_label="MTPLX v3 S-Mode Std",
                arm_role=rs.ROLE_CANDIDATE_SMODE_STD,
                compute_mode="smode_std",
                is_external=False,
                worktree_path=str(candidate_root),
                venv_python=str(candidate_venv) if candidate_venv else None,
                git_sha=candidate_sha,
                extra_serve_args=("--s-mode",),
            )
        )
        arms.append(
            ArmSpec(
                arm_id="v3_smode_extreme",
                arm_label="MTPLX v3 S-Mode Extreme",
                arm_role=rs.ROLE_CANDIDATE_SMODE_EXTREME,
                compute_mode="smode_extreme",
                is_external=False,
                worktree_path=str(candidate_root),
                venv_python=str(candidate_venv) if candidate_venv else None,
                git_sha=candidate_sha,
                extra_serve_args=("--s-mode=extreme",),
            )
        )
    arms.extend(external_arms)
    return arms


def load_external_arms(
    *,
    rival_config_path: Path | None = None,
    rival_cmd_specs: Sequence[str] = (),
) -> list[ArmSpec]:
    """Load generic external CLI runner specs from JSON config and/or ``--rival-cmd``."""
    out: list[ArmSpec] = []
    if rival_config_path is not None:
        raw = json.loads(rival_config_path.read_text(encoding="utf-8"))
        items = raw.get("arms", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError(f"rival config must contain a list of arm specs: {rival_config_path}")
        for entry in items:
            out.append(ArmSpec.from_dict(entry))
    for spec in rival_cmd_specs:
        # Format: <arm_id>:<arm_role>:<command template>
        parts = str(spec).split(":", 2)
        if len(parts) != 3 or not all(p.strip() for p in parts):
            raise ValueError(
                f"Invalid --rival-cmd {spec!r}; expected '<arm_id>:<external_exact|external_default>:<cmd>'"
            )
        arm_id, role, cmd_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
        out.append(
            ArmSpec.from_dict(
                {
                    "arm_id": arm_id,
                    "arm_label": arm_id,
                    "arm_role": role,
                    "compute_mode": role,
                    "is_external": True,
                    "cmd_template": cmd_str,
                }
            )
        )
    return out


# ---------------------------------------------------------------------------
# Payload Builders (Including 4-Gram Copy, Long Context, Multimodal, 5 Clients)
# ---------------------------------------------------------------------------


def _build_filler_text(target_tokens: int, seed_tag: str, *, mode: str = "coding") -> str:
    """Deterministic prompt body generator scaled cleanly to ``target_tokens``."""
    approx_words = max(32, int(target_tokens * 0.72))
    if mode == "code_rewrite_4gram":
        block = (
            "def compute_tiled_affine_block(rows: list[float], scales: list[float], "
            "biases: list[float], group_size: int = 64) -> list[float]:\n"
            "    out = [0.0] * len(rows)\n"
            "    for idx, val in enumerate(rows):\n"
            "        g = idx // group_size\n"
            "        out[idx] = val * scales[g] + biases[g]\n"
            "    return out\n\n"
        )
    elif mode == "prose":
        block = (
            "Distributed scheduling across unified memory architectures requires careful "
            "accounting of resident parameter footprints, transient activation staging, "
            "and warm prefix checkpoint reuse across multi-turn agent workflows. "
        )
    else:
        block = (
            "struct BlockHeader { uint32_t magic; uint32_t page_id; uint64_t epoch; };\n"
            "// Deterministic fixture line for reproducible prefill and decode qualification.\n"
        )
    words_per_block = max(1, len(block.split()))
    reps = max(1, approx_words // words_per_block)
    header = f"[Qualification Fixture {seed_tag}]\n"
    return header + (block * reps)


def build_case_request_payload(
    case: WorkloadCase,
    *,
    model_name: str,
    turn_index: int = 0,
    prior_assistant_text: str = "",
) -> tuple[str, dict[str, Any]]:
    """Build OpenAI or Anthropic HTTP request payload for a workload case."""
    body_text = _build_filler_text(
        case.prompt_target_tokens,
        seed_tag=f"{case.case_id}",
        mode=case.workload_kind,
    )
    if case.workload_kind == "code_rewrite_4gram":
        user_prompt = (
            f"{body_text}\nRewrite the functions above preserving every identifier "
            "and adding bounds validation."
        )
    elif case.workload_kind == "client_replay":
        user_prompt = (
            f"{body_text}\nInspect the fixture above, call the read_file tool if needed, "
            "and return a concise patch summary."
        )
    else:
        user_prompt = f"{body_text}\nProvide a detailed technical implementation."

    if case.api_format == "anthropic":
        content: Any = user_prompt
        if case.includes_image:
            content = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": MINIMAL_PNG_B64,
                    },
                },
                {"type": "text", "text": user_prompt},
            ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        if turn_index > 0:
            messages.append(
                {"role": "assistant", "content": prior_assistant_text or "Acknowledged."}
            )
            messages.append(
                {
                    "role": "user",
                    "content": "Continue with step 2 and summarize edge cases concisely.",
                }
            )
        payload: dict[str, Any] = {
            "model": model_name,
            "max_tokens": case.expected_completion_tokens,
            "temperature": case.temperature,
            "top_p": case.top_p,
            "top_k": case.top_k,
            "stream": True,
            "messages": messages,
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a workspace file slice.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
        }
        return "/v1/messages", payload

    # OpenAI chat/completions format (used by Pi, OpenCode, Codex, Hermes, and T1..T5)
    user_content: Any = user_prompt
    if case.includes_image:
        user_content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{MINIMAL_PNG_B64}"},
            },
            {"type": "text", "text": user_prompt},
        ]
    oai_messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"You are a coding assistant ({case.client_name or 'standard'})."},
        {"role": "user", "content": user_content},
    ]
    if turn_index > 0:
        oai_messages.append(
            {"role": "assistant", "content": prior_assistant_text or "Acknowledged."}
        )
        oai_messages.append(
            {
                "role": "user",
                "content": "Follow-up turn: verify edge cases and emit the final diff.",
            }
        )
    oai_payload: dict[str, Any] = {
        "model": model_name,
        "max_tokens": case.expected_completion_tokens,
        "temperature": case.temperature,
        "top_p": case.top_p,
        "top_k": case.top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": oai_messages,
    }
    if case.client_name in ("pi", "codex"):
        oai_payload["reasoning_effort"] = "medium"
    if case.workload_kind == "client_replay":
        oai_payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
    return "/v1/chat/completions", oai_payload


# ---------------------------------------------------------------------------
# Live Server Lifecycle & Request Streaming Executor
# ---------------------------------------------------------------------------


MODEL_PACK_ORG_PREFIX: str = "Youssofal--"


def resolve_model_pack_path(model_pack: str, models_dir: Path) -> Path:
    """Resolve ``model_pack`` inside ``models_dir`` with ``Youssofal--`` prefix fallback.

    Prefers the first candidate directory that exists AND has a readable
    ``config.json`` (so dangling symlinks or incomplete mirrors fall through).
    """
    raw = str(model_pack).strip()
    direct = Path(raw).expanduser()
    if direct.is_absolute():
        return direct

    base = Path(models_dir).expanduser()
    candidates: list[Path] = [base / raw]
    if raw.startswith(MODEL_PACK_ORG_PREFIX):
        candidates.append(base / raw[len(MODEL_PACK_ORG_PREFIX) :])
    else:
        candidates.append(base / f"{MODEL_PACK_ORG_PREFIX}{raw}")

    for cand in candidates:
        if cand.is_dir() and (cand / "config.json").is_file():
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def validate_model_pack_dir(path: Path) -> dict[str, Any]:
    """Read-only readiness audit for one resolved model pack directory."""
    resolved = Path(path)
    exists = resolved.is_dir()
    config_ok = (resolved / "config.json").is_file() if exists else False
    broken_symlinks: list[str] = []
    has_mtp = False
    if exists:
        try:
            for entry in sorted(resolved.iterdir()):
                if entry.is_symlink() and not entry.exists():
                    broken_symlinks.append(entry.name)
            has_mtp = (resolved / "mtp.safetensors").is_file() or (resolved / "mtp").is_dir()
        except OSError:
            pass
    return {
        "resolved_path": str(resolved),
        "exists": exists,
        "config_readable": config_ok,
        "has_mtp": has_mtp,
        "broken_symlinks": broken_symlinks,
        "ok": bool(exists and config_ok and not broken_symlinks),
    }


def _extract_served_model_name(health: Mapping[str, Any] | None, fallback: str) -> str:
    """Resolve the API model ID from ``/health`` or OpenAI ``/v1/models`` responses."""
    if isinstance(health, Mapping):
        for key in ("model", "model_id", "served_model_name"):
            val = health.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        data = health.get("data")
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, Mapping):
                    mid = entry.get("id")
                    if isinstance(mid, str) and mid.strip():
                        return mid.strip()
    return fallback


def _extract_verify_ms_per_round(phases: Mapping[str, Any]) -> float | None:
    """Extract verify ms/round from ``round_phases_ms`` (handles verify_forward + verify_eval)."""
    direct = phases.get("verify")
    if isinstance(direct, (int, float)) and not isinstance(direct, bool) and math.isfinite(float(direct)):
        return float(direct)
    vf = phases.get("verify_forward")
    ve = phases.get("verify_eval")
    parts = [
        float(v)
        for v in (vf, ve)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    if parts:
        return round(sum(parts), 3)
    return None


def _build_arm_launch_command(
    arm: ArmSpec,
    *,
    port: int,
    model_pack: str,
    models_dir: Path,
    request_log_path: Path,
    ssd_cache_dir: Path,
    context_window: int,
) -> tuple[list[str], dict[str, str]]:
    model_path = resolve_model_pack_path(model_pack, models_dir)
    resolved_model = str(model_path if model_path.exists() else model_pack)
    env = dict(os.environ)
    env.update(arm.extra_env)

    if arm.is_external:
        if not arm.cmd_template:
            raise ValueError(f"External arm {arm.arm_id!r} missing cmd_template")
        subs = {
            "port": str(port),
            "model_pack": model_pack,
            "model_path": resolved_model,
            "log_file": str(request_log_path),
            "context_window": str(context_window),
        }
        cmd = [part.format(**subs) for part in arm.cmd_template]
        return cmd, env

    py_bin = arm.venv_python or sys.executable
    # Request JSONL path is configured via MTPLX_REQUEST_LOG_JSONL (supported by
    # both baseline release v2.13.3 and v3/integration; mtplx.cli serve has no
    # --request-log-jsonl CLI flag).
    env["MTPLX_REQUEST_LOG_JSONL"] = str(request_log_path)
    # Hermetic Regression Gate #1 isolation: never let CWD shadow the arm's own worktree.
    env["PYTHONSAFEPATH"] = "1"
    cmd = [
        py_bin,
        "-m",
        "mtplx.cli",
        "serve",
        "--model",
        resolved_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-auth",
        "--context-window",
        str(int(context_window)),
        "--ssd-session-cache-dir",
        str(ssd_cache_dir),
        *arm.extra_serve_args,
    ]
    if arm.worktree_path:
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{arm.worktree_path}:{existing_pp}" if existing_pp else arm.worktree_path
        )
    return cmd, env


def _wait_for_server_health(
    port: int,
    health_path: str,
    *,
    proc: subprocess.Popen[Any],
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}{health_path}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with rc={proc.returncode}")
        code, payload = _http_json(url, method="GET", timeout_s=2.0)
        if code == 200 and isinstance(payload, dict):
            return payload
        time.sleep(0.5)
    raise TimeoutError(f"Server on port {port} did not become healthy within {timeout_s:.0f}s")


def _stream_http_request(
    base_url: str,
    endpoint_path: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Stream one SSE chat/messages request and return timing + usage metrics."""
    url = f"{base_url}{endpoint_path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    error_msg: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    evt = json.loads(body)
                except ValueError:
                    continue
                if isinstance(evt.get("usage"), dict):
                    usage.update(evt["usage"])
                # OpenAI delta
                choices = evt.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(str(piece))
                # Anthropic delta
                if evt.get("type") == "content_block_delta":
                    delta_a = evt.get("delta") or {}
                    piece_a = delta_a.get("text") or ""
                    if piece_a:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(str(piece_a))
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    t1 = time.perf_counter()
    wall_s = max(1e-6, t1 - t0)
    ttft_ms = round((first_tok_t - t0) * 1000.0, 2) if first_tok_t is not None else None
    comp_toks = usage.get("completion_tokens") or usage.get("output_tokens")
    prompt_toks = usage.get("prompt_tokens") or usage.get("input_tokens")
    decode_s = max(1e-6, t1 - first_tok_t) if first_tok_t is not None else wall_s
    decode_tps = (
        round(float(comp_toks) / decode_s, 2)
        if isinstance(comp_toks, int) and comp_toks > 0
        else None
    )
    return {
        "ttft_ms": ttft_ms,
        "wall_clock_s": round(wall_s, 4),
        "decode_tok_s": decode_tps,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "text": "".join(chunks),
        "error": error_msg,
    }


def _read_last_request_log_entry(request_log_path: Path, prev_lines: int) -> dict[str, Any]:
    if not request_log_path.is_file():
        return {}
    lines = request_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines = lines[prev_lines:]
    for raw in reversed(new_lines):
        if raw.strip():
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return {}


def parse_external_log_metrics(
    log_text: str, pattern: str | None
) -> dict[str, int]:
    """Extract optional generic speculative counters from an external engine log.

    Recognizes optional regex named groups ``rounds``, ``drafted``, ``accepted``,
    and ``lookup_kept`` configured externally via ``--rival-config``.
    """
    if not pattern or not log_text:
        return {}
    matches = list(re.finditer(pattern, log_text))
    if not matches:
        return {}
    groups = matches[-1].groupdict()
    parsed: dict[str, int] = {}
    for key in ("rounds", "drafted", "accepted", "lookup_kept"):
        val = groups.get(key)
        if val is not None and str(val).isdigit():
            parsed[key] = int(val)
    return parsed


# ---------------------------------------------------------------------------
# Deterministic Synthetic Mock Executor (for --dry-run --mock-arms & Tests)
# ---------------------------------------------------------------------------


def execute_mock_step(
    step: ScheduledStep,
    arm: ArmSpec,
    case: WorkloadCase,
    *,
    run_id: str,
    host_info: Mapping[str, Any],
    provisional: bool,
    energy_source: str,
    fan_rpm: float | None,
) -> rs.QualificationRow:
    """Pure-CPU deterministic synthetic measurement for harness/CI verification."""
    digest_seed = hashlib.sha256(
        f"{step.step_id}:{arm.git_sha}".encode("utf-8")
    ).digest()
    jitter = ((digest_seed[0] / 255.0) - 0.5) * 0.02  # +/- 1% deterministic jitter

    role_mult = {
        rs.ROLE_BASELINE_RELEASE: 1.00,
        rs.ROLE_CANDIDATE_LOSSLESS: 1.32,
        rs.ROLE_CANDIDATE_SMODE_STD: 1.85,
        rs.ROLE_CANDIDATE_SMODE_EXTREME: 2.25,
        rs.ROLE_EXTERNAL_EXACT: 1.15,
        rs.ROLE_EXTERNAL_DEFAULT: 1.24,
    }.get(arm.arm_role, 1.0)

    base_decode = 140.0 if "35B" in case.model_pack else (55.0 if "27B" in case.model_pack else 95.0)
    decode_tps = round(base_decode * role_mult * (1.0 + jitter), 2)
    prefill_tps = round(1400.0 * role_mult * (1.0 + jitter), 1)
    ttft_cold_ms = round((case.prompt_target_tokens / prefill_tps) * 1000.0 + 45.0, 2)
    ttft_warm_ms = round(ttft_cold_ms * 0.18, 2) if case.includes_warm_followup else None
    wall_s = round((ttft_cold_ms / 1000.0) + (case.expected_completion_tokens / decode_tps), 3)

    tok_per_rd = round(3.05 * (1.22 if "v3" in arm.arm_id else 1.0), 2)
    draft_ms = round(1.8 / (1.2 if "v3" in arm.arm_id else 1.0), 2)
    verify_ms = round(8.2 / (1.25 if "v3" in arm.arm_id else 1.0), 2)
    launches = round(1120.0 / (1.35 if "v3" in arm.arm_id else 1.0), 1)
    gpu_busy = round(min(97.0, 62.0 + (26.0 if "v3" in arm.arm_id else 8.0)), 1)
    gpu_w = round(42.0 if "v3" in arm.arm_id else 44.0, 1)
    sys_w = round(gpu_w + 14.0, 1)
    gpu_j_tok = round(gpu_w / decode_tps, 4)
    sys_j_tok = round(sys_w / decode_tps, 4)

    mem_scale = 0.58 if arm.arm_role == rs.ROLE_CANDIDATE_SMODE_STD else (
        0.42 if arm.arm_role == rs.ROLE_CANDIDATE_SMODE_EXTREME else 1.0
    )
    peak_gb = round(24.5 * mem_scale, 2)
    kl_nats = {
        rs.ROLE_BASELINE_RELEASE: 0.0,
        rs.ROLE_CANDIDATE_LOSSLESS: 0.0002,
        rs.ROLE_CANDIDATE_SMODE_STD: 0.0011,
        rs.ROLE_CANDIDATE_SMODE_EXTREME: 0.0024,
        rs.ROLE_EXTERNAL_EXACT: 0.0,
        rs.ROLE_EXTERNAL_DEFAULT: 0.0014,
    }.get(arm.arm_role, 0.0)

    worst_ttft_s: float | None = None
    if case.concurrency_streams > 1:
        worst_ttft_s = round(
            (1.65 if "v3" in arm.arm_id else 3.45) * (case.concurrency_streams / 4.0),
            3,
        )

    profile_digest = hashlib.sha256(
        f"{arm.arm_id}:{case.model_pack}:{arm.compute_mode}".encode("utf-8")
    ).hexdigest()

    row = rs.QualificationRow(
        run_id=run_id,
        arm_id=arm.arm_id,
        arm_label=arm.arm_label,
        arm_role=arm.arm_role,
        is_external_arm=arm.is_external,
        tranche=step.tranche,
        case_id=case.case_id,
        step_id=step.step_id,
        pair_index=step.pair_index,
        sequence_index=step.sequence_index,
        git_sha=arm.git_sha,
        model_pack=case.model_pack,
        compute_mode=arm.compute_mode,
        profile_digest=profile_digest,
        chip=str(host_info.get("chip") or "Apple Silicon (mock)"),
        macos_build=str(host_info.get("macos_build") or "mock"),
        mlx_version=str(host_info.get("mlx_version") or "mock"),
        native_engine_active=None if arm.is_external else True,
        native_engine_version="" if arm.is_external else ("0.7.0" if "v3" in arm.arm_id else "0.6.4"),
        fan_rpm=fan_rpm if fan_rpm is not None else (None if provisional else 7820.0),
        provisional=provisional,
        thermal_pressure="nominal",
        prompt_tokens=case.prompt_target_tokens,
        expected_completion_tokens=case.expected_completion_tokens,
        completion_tokens=case.expected_completion_tokens,
        ttft_cold_ms=ttft_cold_ms,
        ttft_warm_ms=ttft_warm_ms,
        prefill_tok_s=prefill_tps,
        decode_tok_s=decode_tps,
        wall_clock_s=wall_s,
        tok_per_round=tok_per_rd,
        draft_ms_per_round=draft_ms,
        verify_ms_per_round=verify_ms,
        round_ms=round(draft_ms + verify_ms, 2),
        launches_per_round=launches,
        gpu_busy_pct=gpu_busy,
        native_round_pct=None if arm.is_external else (99.4 if "v3" in arm.arm_id else 91.0),
        top_decline_reason=None,
        cache_hit_rate=0.92 if case.includes_warm_followup else 0.0,
        concurrency_streams=case.concurrency_streams if case.concurrency_streams > 1 else None,
        worst_stream_ttft_s=worst_ttft_s,
        ttft_bar_s=case.ttft_bar_s,
        gpu_watts=gpu_w if energy_source != rs.ENERGY_SOURCE_UNAVAILABLE else None,
        system_watts=sys_w if energy_source != rs.ENERGY_SOURCE_UNAVAILABLE else None,
        gpu_j_per_tok=gpu_j_tok if energy_source != rs.ENERGY_SOURCE_UNAVAILABLE else None,
        system_j_per_tok=sys_j_tok if energy_source != rs.ENERGY_SOURCE_UNAVAILABLE else None,
        energy_source=energy_source,
        peak_footprint_gb=peak_gb,
        swap_delta_mb=4.0,
        kl_divergence_nats=kl_nats,
        extra={"mock": True, "client_name": case.client_name},
    )
    return rs.validate_and_stamp_row(row)


# ---------------------------------------------------------------------------
# Live Arm Boot + Case Group Runner
# ---------------------------------------------------------------------------


def _execute_live_boot_group(
    group_steps: Sequence[ScheduledStep],
    arm: ArmSpec,
    cases_by_id: Mapping[str, WorkloadCase],
    *,
    run_id: str,
    run_dir: Path,
    port: int,
    models_dir: Path,
    host_info: Mapping[str, Any],
    provisional: bool,
    energy_mode: str,
    fan_controller: ThermalFanController,
    extra_external_bins: Sequence[str],
) -> list[rs.QualificationRow]:
    """Boot one arm cleanly, run its scheduled cases for this pair, tear down & verify."""
    competing = scan_competing_model_processes(extra_binary_names=extra_external_bins)
    if competing:
        raise Law5SafetyError(
            f"Refusing to boot arm {arm.arm_id!r}: competing model processes active: {competing}"
        )

    first_step = group_steps[0]
    first_case = cases_by_id[first_step.case_id]
    boot_tag = f"{first_step.tranche}_p{first_step.pair_index}_{arm.arm_id}"
    boot_dir = run_dir / "boots" / boot_tag
    boot_dir.mkdir(parents=True, exist_ok=True)
    req_log = boot_dir / "requests.jsonl"
    ssd_dir = boot_dir / "ssd-cache"
    server_log = boot_dir / "server.log"

    max_ctx = max(cases_by_id[s.case_id].prompt_target_tokens for s in group_steps)
    cmd, env = _build_arm_launch_command(
        arm,
        port=port,
        model_pack=first_step.model_pack,
        models_dir=models_dir,
        request_log_path=req_log,
        ssd_cache_dir=ssd_dir,
        context_window=max(8192, max_ctx + 4096),
    )
    # Apply case-specific toggle envs when shared across this boot group
    if first_case.case_env:
        env.update(first_case.case_env)

    pre_load_mem = read_system_memory_snapshot()
    proc: subprocess.Popen[Any] | None = None
    watchdog: MemoryWatchdog | None = None
    rows: list[rs.QualificationRow] = []

    launch_cwd = (
        arm.worktree_path
        if (not arm.is_external and arm.worktree_path and Path(arm.worktree_path).is_dir())
        else None
    )
    with server_log.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=launch_cwd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    def _kill_on_oom(_reason: str) -> None:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()

    try:
        watchdog = MemoryWatchdog(pid=proc.pid, on_trip=_kill_on_oom)
        watchdog.start()
        health = _wait_for_server_health(port, arm.health_path, proc=proc)
        receipt = health.get("runtime_receipt") if isinstance(health, dict) else {}
        if not isinstance(receipt, dict):
            receipt = {}

        model_name = _extract_served_model_name(health, first_step.model_pack)
        if arm.is_external:
            native_active: bool | None = None
        elif "engine_active" in receipt:
            native_active = bool(receipt["engine_active"])
        elif "native_engine_active" in health:
            native_active = bool(health["native_engine_active"])
        elif arm.arm_role == rs.ROLE_BASELINE_RELEASE:
            # Baseline release v2.13.3 predates /health runtime_receipt reporting.
            native_active = None
        else:
            native_active = False
        native_ver = (
            ""
            if arm.is_external
            else str(
                receipt.get("engine_version")
                or health.get("native_engine_version")
                or ""
            )
        )
        profile_digest = str(
            receipt.get("profile_digest") or health.get("profile_digest") or ""
        )
        base_url = f"http://127.0.0.1:{port}"

        for step in group_steps:
            case = cases_by_id[step.case_id]
            prev_log_lines = (
                len(req_log.read_text(encoding="utf-8", errors="replace").splitlines())
                if req_log.is_file()
                else 0
            )
            fan_st = fan_controller.read_hardware_status()
            fan_rpms = [
                float(f["actual_rpm"])
                for f in (fan_st or {}).get("fans") or []
                if isinstance(f.get("actual_rpm"), (int, float))
            ]
            cur_fan_rpm = round(sum(fan_rpms) / len(fan_rpms), 1) if fan_rpms else None
            pressure_before = read_thermal_pressure_level()

            energy_sampler = rs.EnergyWindowSampler(
                allow_sudo=not provisional,
                preferred=energy_mode,
            )
            energy_sampler.start()

            ttft_warm_ms: float | None = None
            worst_ttft_s: float | None = None

            if case.concurrency_streams > 1:
                # Concurrent multi-stream burst (Tranche 5: B = 3, 4, 5, 8)
                t_burst0 = time.perf_counter()
                stream_results: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=case.concurrency_streams) as pool:
                    futs = []
                    for stream_i in range(case.concurrency_streams):
                        ep, pl = build_case_request_payload(
                            case, model_name=model_name, turn_index=0
                        )
                        # Mix short (1K) and long contexts across streams
                        if stream_i % 2 == 0 and case.prompt_target_tokens > 1024:
                            short_case = WorkloadCase(
                                **{**asdict(case), "prompt_target_tokens": 1024}
                            )
                            ep, pl = build_case_request_payload(
                                short_case, model_name=model_name, turn_index=0
                            )
                        futs.append(pool.submit(_stream_http_request, base_url, ep, pl))
                    for fut in as_completed(futs):
                        stream_results.append(fut.result())
                burst_wall = round(time.perf_counter() - t_burst0, 4)
                ttfts = [r["ttft_ms"] for r in stream_results if r.get("ttft_ms") is not None]
                worst_ttft_s = round(max(ttfts) / 1000.0, 4) if ttfts else None
                first_res = stream_results[0] if stream_results else {}
                total_comp = sum(int(r.get("completion_tokens") or 0) for r in stream_results)
                client_res = {
                    "ttft_ms": max(ttfts) if ttfts else None,
                    "wall_clock_s": burst_wall,
                    "decode_tok_s": (
                        round(total_comp / max(1e-6, burst_wall), 2) if total_comp > 0 else None
                    ),
                    "prompt_tokens": first_res.get("prompt_tokens"),
                    "completion_tokens": first_res.get("completion_tokens"),
                    "error": "; ".join(r["error"] for r in stream_results if r.get("error")) or None,
                }
            else:
                ep, pl = build_case_request_payload(case, model_name=model_name, turn_index=0)
                client_res = _stream_http_request(base_url, ep, pl)
                if case.includes_warm_followup and not client_res.get("error"):
                    ep2, pl2 = build_case_request_payload(
                        case,
                        model_name=model_name,
                        turn_index=1,
                        prior_assistant_text=str(client_res.get("text") or ""),
                    )
                    warm_res = _stream_http_request(base_url, ep2, pl2)
                    ttft_warm_ms = warm_res.get("ttft_ms")
                    if warm_res.get("error"):
                        client_res["error"] = warm_res["error"]

            energy_sample = energy_sampler.stop()
            pressure_after = read_thermal_pressure_level()
            worst_pressure = (
                pressure_after
                if pressure_after in rs.THROTTLING_THERMAL_LEVELS
                else pressure_before
            )

            log_row = _read_last_request_log_entry(req_log, prev_log_lines)
            ext_log_metrics = (
                parse_external_log_metrics(
                    server_log.read_text(encoding="utf-8", errors="replace"),
                    arm.log_spec_regex,
                )
                if arm.is_external and arm.log_spec_regex and server_log.is_file()
                else {}
            )
            verify_calls = int(
                log_row.get("verify_calls") or ext_log_metrics.get("rounds") or 0
            )
            comp_tokens = log_row.get("completion_tokens") or client_res.get("completion_tokens")
            prompt_tokens = log_row.get("prompt_tokens") or client_res.get("prompt_tokens")
            cached_tokens = int(log_row.get("cached_tokens") or 0)
            cache_hit_rate = (
                round(cached_tokens / float(prompt_tokens), 4)
                if isinstance(prompt_tokens, int) and prompt_tokens > 0
                else None
            )
            tok_per_round = (
                round(float(comp_tokens) / float(verify_calls), 3)
                if verify_calls > 0 and isinstance(comp_tokens, int)
                else None
            )
            phases = log_row.get("round_phases_ms") if isinstance(log_row.get("round_phases_ms"), dict) else {}
            req_receipt = (
                log_row.get("runtime_receipt")
                if isinstance(log_row.get("runtime_receipt"), dict)
                else {}
            )
            gpu_j_tok, sys_j_tok = energy_sample.joules_per_token(
                int(comp_tokens) if isinstance(comp_tokens, int) else None
            )
            decode_tps_val = log_row.get("decode_tok_s") or client_res.get("decode_tok_s")
            round_ms_val = phases.get("round")
            if (
                round_ms_val is None
                and verify_calls > 0
                and isinstance(comp_tokens, int)
                and isinstance(decode_tps_val, (int, float))
                and float(decode_tps_val) > 0
            ):
                round_ms_val = round(
                    (float(comp_tokens) / float(decode_tps_val) / float(verify_calls)) * 1000.0,
                    3,
                )

            row = rs.QualificationRow(
                run_id=run_id,
                arm_id=arm.arm_id,
                arm_label=arm.arm_label,
                arm_role=arm.arm_role,
                is_external_arm=arm.is_external,
                tranche=step.tranche,
                case_id=case.case_id,
                step_id=step.step_id,
                pair_index=step.pair_index,
                sequence_index=step.sequence_index,
                git_sha=arm.git_sha,
                model_pack=case.model_pack,
                compute_mode=arm.compute_mode,
                profile_digest=str(req_receipt.get("profile_digest") or profile_digest),
                chip=str(host_info.get("chip") or "unknown"),
                macos_build=str(host_info.get("macos_build") or "unknown"),
                mlx_version=str(host_info.get("mlx_version") or "unknown"),
                native_engine_active=native_active,
                native_engine_version=native_ver,
                fan_rpm=cur_fan_rpm,
                provisional=provisional,
                thermal_pressure=worst_pressure,
                error=client_res.get("error") or (watchdog.trip_reason if watchdog.oom_tripped else None),
                oom_detected=watchdog.oom_tripped,
                prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
                expected_completion_tokens=case.expected_completion_tokens,
                completion_tokens=int(comp_tokens) if isinstance(comp_tokens, int) else None,
                ttft_cold_ms=client_res.get("ttft_ms"),
                ttft_warm_ms=ttft_warm_ms,
                prefill_tok_s=log_row.get("prefill_tok_s"),
                decode_tok_s=decode_tps_val,
                wall_clock_s=client_res.get("wall_clock_s"),
                tok_per_round=tok_per_round,
                draft_ms_per_round=phases.get("draft"),
                verify_ms_per_round=_extract_verify_ms_per_round(phases),
                round_ms=round_ms_val,
                launches_per_round=log_row.get("launches_per_round"),
                gpu_busy_pct=energy_sample.gpu_busy_pct,
                native_round_pct=(
                    req_receipt.get("native_round_pct")
                    if "native_round_pct" in req_receipt
                    else log_row.get("native_round_pct")
                ),
                top_decline_reason=(
                    req_receipt.get("top_decline_reason")
                    or log_row.get("top_decline_reason")
                ),
                cache_hit_rate=cache_hit_rate,
                rounds=verify_calls if verify_calls > 0 else None,
                drafted_tokens=log_row.get("drafted_tokens") or ext_log_metrics.get("drafted"),
                accepted_drafts=log_row.get("accepted_drafts") or ext_log_metrics.get("accepted"),
                lookup_kept_tokens=(
                    log_row.get("context_copy_accepted_tokens")
                    or ext_log_metrics.get("lookup_kept")
                ),
                concurrency_streams=case.concurrency_streams if case.concurrency_streams > 1 else None,
                worst_stream_ttft_s=worst_ttft_s,
                ttft_bar_s=case.ttft_bar_s,
                gpu_watts=energy_sample.gpu_watts,
                cpu_watts=energy_sample.cpu_watts,
                system_watts=energy_sample.system_watts,
                gpu_j_per_tok=gpu_j_tok,
                system_j_per_tok=sys_j_tok,
                energy_source=energy_sample.energy_source,
                peak_footprint_gb=watchdog.peak_footprint_gb,
                swap_delta_mb=watchdog.max_swap_delta_mb,
            )
            rows.append(rs.validate_and_stamp_row(row))
    finally:
        if watchdog is not None:
            watchdog.stop()
        if proc is not None:
            stop_server_and_wait(proc, port=port, pre_load_mem=pre_load_mem)

    return rows


# ---------------------------------------------------------------------------
# Checkpoint & Resume Orchestrator
# ---------------------------------------------------------------------------


def _completed_step_ids_from_jsonl(
    rows_path: Path, *, retry_void: bool = False
) -> set[str]:
    if not rows_path.is_file():
        return set()
    rows = rs.load_rows_jsonl(rows_path, revalidate=True)
    latest_status: dict[str, str] = {}
    for r in rows:
        if r.step_id:
            latest_status[r.step_id] = r.status
    if retry_void:
        return {sid for sid, st in latest_status.items() if st == rs.STATUS_VALID}
    return set(latest_status.keys())


def _write_checkpoint(
    run_dir: Path,
    *,
    run_id: str,
    total_steps: int,
    completed_steps: int,
    status: str,
) -> None:
    ckpt = {
        "run_id": run_id,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "status": status,
    }
    (run_dir / "checkpoint.json").write_text(
        json.dumps(ckpt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_qualification(
    *,
    run_dir: Path,
    tranches: Sequence[str],
    arms: Sequence[ArmSpec],
    pairs: int = 2,
    pattern: str = "abab",
    port: int = DEFAULT_BENCH_PORT,
    models_dir: Path = DEFAULT_MODELS_DIR,
    max_fan: bool = False,
    provisional: bool = False,
    dry_run: bool = False,
    mock_arms: bool = False,
    resume: bool = False,
    retry_void: bool = False,
    energy_mode: str = "auto",
    min_disk_gb: float = MIN_DISK_FREE_GB,
    lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    thermalforge_path: Path = DEFAULT_THERMALFORGE_PATH,
    app_settings_path: Path = DEFAULT_APP_SETTINGS_PATH,
) -> dict[str, Any]:
    """Orchestrate a full or resumed interleaved qualification run."""
    if int(port) == FOUNDER_APP_PORT:
        raise Law5SafetyError(
            f"Refusing port {FOUNDER_APP_PORT}: reserved for the user's app daemon (Law 5)."
        )
    if max_fan and provisional:
        raise ValueError("--max-fan and --provisional are mutually exclusive.")

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    rows_path = run_dir / "rows.jsonl"
    rival_md_path = run_dir / "rival_sheet.md"
    summary_json_path = run_dir / "summary.json"

    cand_arm = next(
        (a for a in arms if not a.is_external and a.arm_role == rs.ROLE_CANDIDATE_LOSSLESS),
        None,
    )
    host_repo = Path(cand_arm.worktree_path) if (cand_arm and cand_arm.worktree_path) else REPO_ROOT
    host_venv = Path(cand_arm.venv_python) if (cand_arm and cand_arm.venv_python) else None
    host_info = collect_host_identity(host_repo, venv_python=host_venv)
    disk_status = check_disk_floor(run_dir, min_free_gb=min_disk_gb)
    if not disk_status["ok"] and not dry_run and not mock_arms:
        raise Law5SafetyError(
            f"Disk floor violated: {disk_status['free_gb']} GB free < {min_disk_gb} GB minimum."
        )

    cases_by_id: dict[str, WorkloadCase] = {
        c.case_id: c for t_cases in TRANCHE_CATALOG.values() for c in t_cases
    }

    if resume:
        if not manifest_path.is_file():
            raise ValueError(f"Cannot --resume {run_dir}: manifest.json not found")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_id = str(manifest["run_id"])
        arms = [ArmSpec.from_dict(a) for a in manifest["arms"]]
        schedule = [ScheduledStep(**s) for s in manifest["schedule"]]
        tranches = list(manifest["tranches"])
    else:
        run_id = f"v3qual-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        schedule = build_interleaved_schedule(
            tranches, arms, pairs=pairs, pattern=pattern
        )
        manifest = {
            "schema_version": rs.SCHEMA_VERSION,
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tranches": list(tranches),
            "pairs": int(pairs),
            "pattern": pattern,
            "provisional": bool(provisional),
            "max_fan": bool(max_fan),
            "host": host_info,
            "disk_start": disk_status,
            "arms": [a.to_dict() for a in arms],
            "schedule": [s.to_dict() for s in schedule],
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    arms_by_id = {a.arm_id: a for a in arms}
    completed = _completed_step_ids_from_jsonl(rows_path, retry_void=retry_void)
    pending = [s for s in schedule if s.step_id not in completed]

    resolved_energy_src = rs.probe_energy_source(
        allow_sudo=(not provisional and not dry_run and not mock_arms),
        preferred=energy_mode,
    )

    # Pure dry-run without --mock-arms: validate everything without running arms or fans!
    if dry_run and not mock_arms:
        fan_ctl = ThermalFanController(
            thermalforge_path=thermalforge_path,
            app_settings_path=app_settings_path,
        )
        fan_snap = fan_ctl.capture_pre_run_snapshot()
        extra_ext_bins = [
            a.cmd_template[0] for a in arms if a.is_external and a.cmd_template
        ]
        competing = scan_competing_model_processes(extra_binary_names=extra_ext_bins)

        unique_packs: list[str] = []
        for s in schedule:
            if s.model_pack not in unique_packs:
                unique_packs.append(s.model_pack)

        model_packs_check: dict[str, dict[str, Any]] = {}
        preflight_warnings: list[str] = []
        for pack in unique_packs:
            resolved_pack = resolve_model_pack_path(pack, models_dir)
            audit = validate_model_pack_dir(resolved_pack)
            model_packs_check[pack] = audit
            if not audit["ok"]:
                preflight_warnings.append(
                    f"model_pack_not_ready:{pack}->{audit['resolved_path']}"
                )

        sample_pack = unique_packs[0] if unique_packs else "sample-pack"
        arms_preflight: dict[str, dict[str, Any]] = {}
        for arm in arms:
            sample_cmd, sample_env = _build_arm_launch_command(
                arm,
                port=port,
                model_pack=sample_pack,
                models_dir=models_dir,
                request_log_path=run_dir / "boots" / "sample" / "requests.jsonl",
                ssd_cache_dir=run_dir / "boots" / "sample" / "ssd-cache",
                context_window=12288,
            )
            if arm.is_external:
                exe = sample_cmd[0] if sample_cmd else ""
                exe_ok = bool(exe and (Path(exe).is_file() or shutil.which(exe)))
                arm_ok = exe_ok
                arm_info: dict[str, Any] = {
                    "is_external": True,
                    "arm_role": arm.arm_role,
                    "binary": exe,
                    "binary_exists": exe_ok,
                    "health_path": arm.health_path,
                    "sample_cmd": sample_cmd,
                    "ok": arm_ok,
                }
                if not exe_ok:
                    preflight_warnings.append(f"external_binary_missing:{arm.arm_id}:{exe}")
            else:
                wt_ok = bool(arm.worktree_path and Path(arm.worktree_path).is_dir())
                py_path = arm.venv_python or sys.executable
                py_ok = Path(py_path).is_file()
                arm_ok = (wt_ok if arm.worktree_path else True) and py_ok
                arm_info = {
                    "is_external": False,
                    "arm_role": arm.arm_role,
                    "worktree_path": arm.worktree_path,
                    "worktree_exists": wt_ok if arm.worktree_path else None,
                    "venv_python": py_path,
                    "venv_python_exists": py_ok,
                    "request_log_env_set": bool(sample_env.get("MTPLX_REQUEST_LOG_JSONL")),
                    "python_safe_path": sample_env.get("PYTHONSAFEPATH") == "1",
                    "sample_cmd": sample_cmd,
                    "ok": arm_ok,
                }
                if arm.worktree_path and not wt_ok:
                    preflight_warnings.append(
                        f"worktree_missing:{arm.arm_id}:{arm.worktree_path}"
                    )
                if not py_ok:
                    preflight_warnings.append(f"venv_python_missing:{arm.arm_id}:{py_path}")
            arms_preflight[arm.arm_id] = arm_info

        if competing:
            preflight_warnings.append(
                f"competing_model_processes:{len(competing)}"
            )
        if port_has_listener(port):
            preflight_warnings.append(f"bench_port_in_use:{port}")

        plan_report = {
            "mode": "dry_run",
            "run_id": run_id,
            "run_dir": str(run_dir),
            "host": host_info,
            "tranches": list(tranches),
            "pairs": int(pairs),
            "pattern": pattern,
            "port": int(port),
            "port_free": not port_has_listener(port),
            "total_scheduled_steps": len(schedule),
            "already_completed_steps": len(completed),
            "pending_steps": len(pending),
            "arms": [a.arm_id for a in arms],
            "arms_preflight": arms_preflight,
            "model_packs_check": model_packs_check,
            "disk": disk_status,
            "lock_path": str(lock_path),
            "energy_source": resolved_energy_src,
            "competing_model_processes": competing,
            "fan_snapshot": asdict(fan_snap),
            "preflight_warnings": preflight_warnings,
            "preflight_ok": bool(not preflight_warnings and disk_status["ok"]),
            "first_10_steps": [s.step_id for s in pending[:10]],
        }
        (run_dir / "dry_run_plan.json").write_text(
            json.dumps(plan_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return plan_report

    # Mock execution mode (CPU-only, zero GPU/fan touch)
    if mock_arms:
        executed_now = 0
        for step in pending:
            arm = arms_by_id[step.arm_id]
            case = cases_by_id[step.case_id]
            row = execute_mock_step(
                step,
                arm,
                case,
                run_id=run_id,
                host_info=host_info,
                provisional=provisional,
                energy_source=resolved_energy_src,
                fan_rpm=None if provisional else 7820.0,
            )
            rs.append_row_jsonl(rows_path, row)
            executed_now += 1
            completed.add(step.step_id)
            _write_checkpoint(
                run_dir,
                run_id=run_id,
                total_steps=len(schedule),
                completed_steps=len(completed),
                status="running",
            )
        all_rows = rs.load_rows_jsonl(rows_path, revalidate=True)
        md = rs.render_rival_sheet_markdown(all_rows)
        rival_md_path.write_text(md, encoding="utf-8")
        summary = rs.summarize_rows(all_rows)
        summary_json_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_checkpoint(
            run_dir,
            run_id=run_id,
            total_steps=len(schedule),
            completed_steps=len(completed),
            status="completed",
        )
        return {
            "mode": "mock_arms",
            "run_id": run_id,
            "run_dir": str(run_dir),
            "total_scheduled_steps": len(schedule),
            "executed_steps_this_invocation": executed_now,
            "total_rows": summary["total_rows"],
            "valid_rows": summary["valid_rows"],
            "void_rows": summary["void_rows"],
            "rival_sheet_md": str(rival_md_path),
            "summary_json": str(summary_json_path),
        }

    # Live GPU qualification run (strict Law 5 lock + fans + stop-and-wait!)
    fan_ctl = ThermalFanController(
        thermalforge_path=thermalforge_path,
        app_settings_path=app_settings_path,
    )
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: Any) -> None:
        fan_ctl.restore(save_result_path=run_dir / "fan_restore_result.json")
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    extra_ext_bins = [
        arm.cmd_template[0] for arm in arms if arm.is_external and arm.cmd_template
    ]
    executed_now = 0

    with GpuModelLock(lock_path=lock_path, run_id=run_id):
        try:
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)

            if max_fan:
                fan_ctl.enable_max_fan_and_verify(
                    snapshot_save_path=run_dir / "fan_restore_state.json"
                )
            else:
                fan_ctl.capture_pre_run_snapshot(
                    save_path=run_dir / "fan_restore_state.json"
                )

            # Group consecutive pending steps that share (tranche, pair_index, arm_id, model_pack)
            # AND identical case_env so toggleable experiments (e.g. T3 Inkling) reboot cleanly!
            boot_groups: list[list[ScheduledStep]] = []
            for step in pending:
                case_env = cases_by_id[step.case_id].case_env
                if (
                    boot_groups
                    and boot_groups[-1][0].tranche == step.tranche
                    and boot_groups[-1][0].pair_index == step.pair_index
                    and boot_groups[-1][0].arm_id == step.arm_id
                    and boot_groups[-1][0].model_pack == step.model_pack
                    and cases_by_id[boot_groups[-1][0].case_id].case_env == case_env
                ):
                    boot_groups[-1].append(step)
                else:
                    boot_groups.append([step])

            for group in boot_groups:
                arm = arms_by_id[group[0].arm_id]
                group_rows = _execute_live_boot_group(
                    group,
                    arm,
                    cases_by_id,
                    run_id=run_id,
                    run_dir=run_dir,
                    port=port,
                    models_dir=models_dir,
                    host_info=host_info,
                    provisional=provisional,
                    energy_mode=energy_mode,
                    fan_controller=fan_ctl,
                    extra_external_bins=extra_ext_bins,
                )
                for row in group_rows:
                    rs.append_row_jsonl(rows_path, row)
                    executed_now += 1
                    completed.add(row.step_id)

                _write_checkpoint(
                    run_dir,
                    run_id=run_id,
                    total_steps=len(schedule),
                    completed_steps=len(completed),
                    status="running",
                )
                # Refresh Markdown rival sheet after every boot group
                cur_rows = rs.load_rows_jsonl(rows_path, revalidate=True)
                rival_md_path.write_text(
                    rs.render_rival_sheet_markdown(cur_rows), encoding="utf-8"
                )
        finally:
            fan_ctl.restore(save_result_path=run_dir / "fan_restore_result.json")
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    all_rows = rs.load_rows_jsonl(rows_path, revalidate=True) if rows_path.is_file() else []
    rival_md_path.write_text(rs.render_rival_sheet_markdown(all_rows), encoding="utf-8")
    summary = rs.summarize_rows(all_rows)
    summary["disk_end"] = check_disk_floor(run_dir, min_free_gb=min_disk_gb)
    summary_json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_checkpoint(
        run_dir,
        run_id=run_id,
        total_steps=len(schedule),
        completed_steps=len(completed),
        status="completed",
    )
    return {
        "mode": "live",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "total_scheduled_steps": len(schedule),
        "executed_steps_this_invocation": executed_now,
        "total_rows": summary["total_rows"],
        "valid_rows": summary["valid_rows"],
        "void_rows": summary["void_rows"],
        "rival_sheet_md": str(rival_md_path),
        "summary_json": str(summary_json_path),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MTPLX v3 Turnkey Interleaved Overnight Qualification Harness"
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output directory for manifest, JSONL rows, and Markdown rival sheet",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Idempotently resume an existing qualification run directory",
    )
    ap.add_argument(
        "--retry-void",
        action="store_true",
        help="With --resume, re-run steps whose previous row was marked VOID",
    )
    ap.add_argument(
        "--tranches",
        default="1,2,3,5,6",
        help="Comma-separated tranches (1..6) or 'all' (T4 requires --include-flash-next)",
    )
    ap.add_argument(
        "--include-flash-next",
        action="store_true",
        help="Explicit overnight grant flag enabling Tranche 4 (Flash-Next 64K/128K + QSA S-Mode)",
    )
    ap.add_argument(
        "--pairs",
        type=int,
        default=2,
        help="Number of interleaved pairs (default: 2 -> A B A B)",
    )
    ap.add_argument(
        "--pattern",
        choices=("abab", "abba"),
        default="abab",
        help="Interleaved arm ordering per pair (default: abab)",
    )
    ap.add_argument(
        "--max-fan",
        action="store_true",
        help="Enable verified max fans via thermalforge and restore app daemon fan setting on exit",
    )
    ap.add_argument(
        "--provisional",
        action="store_true",
        help="No-sudo / no-fan mode for rented SSH Mac boxes (uses user-space IOReport)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate preflight, schedule, lock & disk without booting any model or touching fans",
    )
    ap.add_argument(
        "--mock-arms",
        action="store_true",
        help="Execute deterministic CPU-only synthetic mock arms to test full JSONL -> Markdown pipeline",
    )
    ap.add_argument(
        "--no-smode",
        action="store_true",
        help="Skip S-Mode Standard & Extreme arms",
    )
    ap.add_argument("--baseline-root", type=Path, default=None)
    ap.add_argument("--baseline-venv", type=Path, default=None)
    ap.add_argument("--baseline-sha", default=BASELINE_RELEASE_SHA)
    ap.add_argument("--candidate-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--candidate-venv", type=Path, default=None)
    ap.add_argument("--candidate-sha", default=None)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument(
        "--rival-config",
        type=Path,
        default=None,
        help="JSON config describing external comparison runner arms",
    )
    ap.add_argument(
        "--rival-cmd",
        action="append",
        default=[],
        help="Inline external arm spec '<arm_id>:<external_exact|external_default>:<cmd_template>'",
    )
    ap.add_argument("--port", type=int, default=DEFAULT_BENCH_PORT)
    ap.add_argument(
        "--energy-mode",
        choices=("auto", "powermetrics", "ioreport", "off"),
        default="auto",
    )
    ap.add_argument("--min-disk-gb", type=float, default=MIN_DISK_FREE_GB)
    ap.add_argument("--lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--thermalforge-path", type=Path, default=DEFAULT_THERMALFORGE_PATH)
    ap.add_argument("--app-settings-path", type=Path, default=DEFAULT_APP_SETTINGS_PATH)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    is_resume = args.resume is not None
    run_dir = (
        args.resume
        if is_resume
        else (
            args.run_dir
            or (
                REPO_ROOT
                / "outputs"
                / f"v3-overnight-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            )
        )
    )

    try:
        tranches = parse_tranche_selection(
            args.tranches, include_flash_next=args.include_flash_next
        )
        host_info = collect_host_identity(
            args.candidate_root, venv_python=args.candidate_venv
        )
        cand_sha = args.candidate_sha or str(host_info.get("harness_git_sha") or "HEAD")
        ext_arms = load_external_arms(
            rival_config_path=args.rival_config,
            rival_cmd_specs=args.rival_cmd,
        )
        arms = build_default_arms(
            baseline_root=args.baseline_root,
            baseline_venv=args.baseline_venv,
            baseline_sha=args.baseline_sha,
            candidate_root=args.candidate_root,
            candidate_venv=args.candidate_venv,
            candidate_sha=cand_sha,
            include_smode=not args.no_smode,
            external_arms=ext_arms,
        )
        result = run_qualification(
            run_dir=run_dir,
            tranches=tranches,
            arms=arms,
            pairs=args.pairs,
            pattern=args.pattern,
            port=args.port,
            models_dir=args.models_dir,
            max_fan=args.max_fan,
            provisional=args.provisional,
            dry_run=args.dry_run,
            mock_arms=args.mock_arms,
            resume=is_resume,
            retry_void=args.retry_void,
            energy_mode=args.energy_mode,
            min_disk_gb=args.min_disk_gb,
            lock_path=args.lock_path,
            thermalforge_path=args.thermalforge_path,
            app_settings_path=args.app_settings_path,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (Law5SafetyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
