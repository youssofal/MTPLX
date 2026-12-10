"""Safe, opt-in open-loop Apple Silicon ``AGXAccelerator`` GPU power-cap probe.

NOT enabled by default anywhere in MTPLX. Intended strictly for controlled
diagnostic probes and opt-in downward wattage capping on actively cooled
Apple Silicon Macs.

Key safety invariants (fail-closed):
- Unprivileged IOKit ``IORegistryEntryCreateCFProperty`` /
  ``IORegistryEntrySetCFProperties`` on ``AGXAccelerator`` (zero root, zero
  private Apple entitlements, never touches ``thermalmonitord`` or ``pmset``).
- Boot probe fails closed on non-macOS, fanless Macs (``FNum <= 0`` or
  unreadable), or unreadable ``MaxGPUAbsolutePower``.
- Hard floor ``>= 15,000 mW`` (15 W); writing ``0`` (or any non-positive value
  outside the explicit ``-1000`` mW uncap sentinel) is **strictly forbidden**
  because ``0`` traps AGX GPUs at their 338 MHz minimum P-state.
- Always uncaps via ``-1000`` mW (``UNCAP_SENTINEL_MW``).
- Persists an atomic fsynced lock marker (``~/.mtplx/agx-power-cap.lock``) and
  spawns a **detached watchdog process** (surviving ``SIGKILL`` / OOM kill of
  the parent) that polls every 2.0 s and immediately uncaps with ``-1000`` mW
  plus removes the lock marker if the parent dies, alongside ``atexit`` and
  lock-free signal chaining.
- ``assert_uncapped(expected_mw=None)`` verifies no lock marker remains and
  ``MaxGPUAbsolutePower`` has returned to the idle ceiling (e.g. ``181,795 mW``
  on M5 Max).
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import ctypes
import errno
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

LOGGER = logging.getLogger("mtplx.agx_power")

AGX_SERVICE_NAME = "AGXAccelerator"
PROP_MAX_GPU_ABS_POWER = "MaxGPUAbsolutePower"
PROP_PPM_GPU_POWER_MAX = "PPMGPUPowerMax"
PROP_FILTERED_GPU_POWER = "FilteredGPUPower"
PROP_GPU_MAX_POWER = "GPUMaxPower"
PROP_SET_MAX_GPU_ABS_POWER = "SetMaxGPUAbsolutePower"
PROP_ABSOLUTE_TARGET = "AbsoluteTarget"

MIN_POWER_CAP_MW = 15_000
MAX_POWER_CAP_MW = 300_000
UNCAP_SENTINEL_MW = -1000
DEFAULT_WATCHDOG_POLL_S = 2.0
DEFAULT_LOCK_PATH = Path.home() / ".mtplx" / "agx-power-cap.lock"
FORBID_LIVE_ENV = "MTPLX_AGX_POWER_FORBID_LIVE"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


class AGXPowerCapError(RuntimeError):
    """Raised when an AGX power-cap safety invariant or verification fails."""


def is_live_agx_write_forbidden(env: Mapping[str, str] | None = None) -> bool:
    """True when environment explicitly blocks live IOKit AGX power writes."""
    env_map = os.environ if env is None else env
    raw = env_map.get(FORBID_LIVE_ENV)
    return raw is not None and str(raw).strip().lower() in _TRUTHY_ENV


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # PID owned by another UID means our original parent PID was reused.
        return False
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        if exc.errno == errno.EPERM:
            return False
        return True


@dataclass(frozen=True)
class AGXPowerState:
    """Read-only snapshot of live ``AGXAccelerator`` power properties (mW)."""

    max_gpu_abs_power_mw: int | None
    ppm_gpu_power_max_mw: int | None
    filtered_gpu_power_mw: int | None
    gpu_max_power_mw: int | None

    def as_dict(self) -> dict[str, int | None]:
        return {
            "max_gpu_abs_power_mw": self.max_gpu_abs_power_mw,
            "ppm_gpu_power_max_mw": self.ppm_gpu_power_max_mw,
            "filtered_gpu_power_mw": self.filtered_gpu_power_mw,
            "gpu_max_power_mw": self.gpu_max_power_mw,
        }


@dataclass(frozen=True)
class AGXPowerProbeResult:
    """Fail-closed boot-probe result for ``AGXAccelerator`` power capping."""

    supported: bool
    reason: str | None
    fan_count: int | None
    state: AGXPowerState

    def as_dict(self) -> dict[str, Any]:
        return {
            "supported": self.supported,
            "reason": self.reason,
            "fan_count": self.fan_count,
            **self.state.as_dict(),
        }


class AGXIOKitBackend(Protocol):
    """Minimal IOKit abstraction allowing deterministic fake shims in unit tests."""

    def read_properties(self) -> AGXPowerState: ...

    def set_max_gpu_absolute_power_mw(self, target_mw: int) -> None: ...


class DarwinAGXIOKitBackend:
    """Unprivileged macOS IOKit backend for ``AGXAccelerator`` power properties."""

    def __init__(self, *, service_name: str = AGX_SERVICE_NAME) -> None:
        self._service_name = service_name

    def _load_libs(self) -> tuple[Any, Any]:
        if sys.platform != "darwin":
            raise AGXPowerCapError("AGXAccelerator IOKit access requires macOS.")
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        iokit.IOServiceMatching.restype = ctypes.c_void_p
        iokit.IOServiceGetMatchingService.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
        iokit.IORegistryEntryCreateCFProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
        iokit.IORegistryEntrySetCFProperties.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        iokit.IORegistryEntrySetCFProperties.restype = ctypes.c_int32
        iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
        iokit.IOObjectRelease.restype = ctypes.c_int32

        cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
        cf.CFGetTypeID.restype = ctypes.c_ulong
        cf.CFNumberGetTypeID.argtypes = []
        cf.CFNumberGetTypeID.restype = ctypes.c_ulong
        cf.CFNumberGetValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
        ]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFNumberCreate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
        ]
        cf.CFNumberCreate.restype = ctypes.c_void_p
        cf.CFDictionaryCreateMutable.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        cf.CFDictionaryCreateMutable.restype = ctypes.c_void_p
        cf.CFDictionarySetValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        cf.CFDictionarySetValue.restype = None
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None
        return iokit, cf

    def read_properties(self) -> AGXPowerState:
        if sys.platform != "darwin":
            return AGXPowerState(None, None, None, None)
        try:
            iokit, cf = self._load_libs()
            matching = iokit.IOServiceMatching(self._service_name.encode("utf-8"))
            if not matching:
                return AGXPowerState(None, None, None, None)
            svc = iokit.IOServiceGetMatchingService(0, matching)
            if not svc:
                return AGXPowerState(None, None, None, None)
            num_tid = cf.CFNumberGetTypeID()
            k_utf8 = 0x08000100
            k_sint64 = 4

            def _read_int(prop_name: str) -> int | None:
                kref = cf.CFStringCreateWithCString(
                    None, prop_name.encode("utf-8"), k_utf8
                )
                if not kref:
                    return None
                try:
                    vref = iokit.IORegistryEntryCreateCFProperty(svc, kref, None, 0)
                    if not vref:
                        return None
                    try:
                        if cf.CFGetTypeID(vref) != num_tid:
                            return None
                        out = ctypes.c_int64(0)
                        if cf.CFNumberGetValue(vref, k_sint64, ctypes.byref(out)):
                            return int(out.value)
                        return None
                    finally:
                        cf.CFRelease(vref)
                finally:
                    cf.CFRelease(kref)

            try:
                return AGXPowerState(
                    max_gpu_abs_power_mw=_read_int(PROP_MAX_GPU_ABS_POWER),
                    ppm_gpu_power_max_mw=_read_int(PROP_PPM_GPU_POWER_MAX),
                    filtered_gpu_power_mw=_read_int(PROP_FILTERED_GPU_POWER),
                    gpu_max_power_mw=_read_int(PROP_GPU_MAX_POWER),
                )
            finally:
                iokit.IOObjectRelease(svc)
        except Exception:
            return AGXPowerState(None, None, None, None)

    def set_max_gpu_absolute_power_mw(self, target_mw: int) -> None:
        if is_live_agx_write_forbidden():
            raise AGXPowerCapError(
                f"Refused live AGXAccelerator write: {FORBID_LIVE_ENV} is set."
            )
        val = int(target_mw)
        # Defense-in-depth at the IOKit boundary: never permit 0 or <15W writes.
        if val != UNCAP_SENTINEL_MW and val < MIN_POWER_CAP_MW:
            raise ValueError(
                f"Refused unsafe AGX target {val} mW: must be >= {MIN_POWER_CAP_MW} mW "
                f"or {UNCAP_SENTINEL_MW} mW (uncap)."
            )
        iokit, cf = self._load_libs()
        matching = iokit.IOServiceMatching(self._service_name.encode("utf-8"))
        if not matching:
            raise AGXPowerCapError(f"IOServiceMatching({self._service_name!r}) failed.")
        svc = iokit.IOServiceGetMatchingService(0, matching)
        if not svc:
            raise AGXPowerCapError(
                f"IOServiceGetMatchingService({self._service_name!r}) returned null."
            )
        k_utf8 = 0x08000100
        k_sint64 = 4
        k_key_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
        k_val_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
        cf_true = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue").value

        cf_dict = None
        k_set = None
        k_target = None
        v_target = None
        try:
            cf_dict = cf.CFDictionaryCreateMutable(
                None, 2, ctypes.byref(k_key_cb), ctypes.byref(k_val_cb)
            )
            k_set = cf.CFStringCreateWithCString(
                None, PROP_SET_MAX_GPU_ABS_POWER.encode("utf-8"), k_utf8
            )
            k_target = cf.CFStringCreateWithCString(
                None, PROP_ABSOLUTE_TARGET.encode("utf-8"), k_utf8
            )
            v_target = cf.CFNumberCreate(
                None, k_sint64, ctypes.byref(ctypes.c_int64(val))
            )
            if not (cf_dict and k_set and k_target and v_target and cf_true):
                raise AGXPowerCapError("Failed to build CoreFoundation AGX property dict.")
            cf.CFDictionarySetValue(cf_dict, k_set, cf_true)
            cf.CFDictionarySetValue(cf_dict, k_target, v_target)
            kr = int(iokit.IORegistryEntrySetCFProperties(svc, cf_dict))
            if kr != 0:
                raise AGXPowerCapError(
                    f"IORegistryEntrySetCFProperties({val} mW) failed with kern_return={kr}."
                )
        finally:
            for ref in (v_target, k_target, k_set, cf_dict):
                if ref:
                    try:
                        cf.CFRelease(ref)
                    except Exception:
                        pass
            iokit.IOObjectRelease(svc)


def _default_fan_count_reader() -> int | None:
    """Read physical fan count (``FNum``) directly via MTPLX's read-only AppleSMC reader."""
    try:
        from mtplx.overdrive import detect_fan_count

        return detect_fan_count(allow_subprocess=False)
    except Exception:
        return None


def read_agx_power_state(
    *, backend: AGXIOKitBackend | None = None
) -> AGXPowerState:
    """Strictly read-only probe of ``AGXAccelerator`` power properties."""
    io_backend = backend if backend is not None else DarwinAGXIOKitBackend()
    return io_backend.read_properties()


def validate_power_cap_mw(
    target_mw: int | float,
    *,
    min_floor_mw: int = MIN_POWER_CAP_MW,
    max_ceiling_mw: int = MAX_POWER_CAP_MW,
    clamp_floor: bool = True,
) -> tuple[int, bool]:
    """Validate and optionally floor-clamp a requested GPU power cap in milliwatts.

    - Strictly rejects ``bool``, non-finite numbers, ``0``, and any negative
      value (writing ``0`` traps AGX GPUs at 338 MHz; uncapping must go through
      ``uncap()`` which writes ``-1000`` mW).
    - Positive values below ``min_floor_mw`` (15,000 mW) are clamped up to
      ``min_floor_mw`` when ``clamp_floor=True`` (returning ``(15000, True)``),
      or rejected with ``ValueError`` when ``clamp_floor=False``.
    """
    if isinstance(target_mw, bool) or not isinstance(target_mw, (int, float)):
        raise ValueError(f"GPU power cap must be a finite number in mW, got {target_mw!r}.")
    val_f = float(target_mw)
    if not math.isfinite(val_f):
        raise ValueError(f"GPU power cap must be finite, got {target_mw!r}.")
    val = int(round(val_f))
    if val == 0:
        raise ValueError(
            "Writing 0 mW to AGXAccelerator is strictly forbidden (traps GPU at 338 MHz); "
            "use uncap() (-1000 mW) to remove a cap."
        )
    if val < 0:
        raise ValueError(
            f"Negative power cap {val} mW is forbidden in set_cap_mw(); "
            "use uncap() (-1000 mW) to remove a cap."
        )
    floor = max(MIN_POWER_CAP_MW, int(min_floor_mw))
    if val < floor:
        if not clamp_floor:
            raise ValueError(
                f"Requested GPU power cap {val} mW is below hard safety floor {floor} mW."
            )
        LOGGER.warning(
            "[agx_power] clamping requested cap %d mW up to hard floor %d mW",
            val,
            floor,
        )
        return (floor, True)
    if val > max_ceiling_mw:
        raise ValueError(
            f"Requested GPU power cap {val} mW exceeds sanity ceiling {max_ceiling_mw} mW."
        )
    return (val, False)


def probe_agx_power_support(
    *,
    backend: AGXIOKitBackend | None = None,
    fan_count_reader: Callable[[], int | None] | None = None,
    platform: str | None = None,
) -> AGXPowerProbeResult:
    """Fail-closed boot probe checking macOS, active cooling (``FNum > 0``), and AGX reads."""
    eff_platform = sys.platform if platform is None else platform
    if eff_platform != "darwin":
        return AGXPowerProbeResult(
            supported=False,
            reason="AGX power probing requires Apple Silicon macOS.",
            fan_count=None,
            state=AGXPowerState(None, None, None, None),
        )
    read_fans = fan_count_reader if fan_count_reader is not None else _default_fan_count_reader
    try:
        fan_count = read_fans()
    except Exception:
        fan_count = None
    io_backend = backend if backend is not None else DarwinAGXIOKitBackend()
    state = io_backend.read_properties()

    if fan_count is None:
        return AGXPowerProbeResult(
            supported=False,
            reason="Unable to read SMC fan count (FNum); failing closed.",
            fan_count=None,
            state=state,
        )
    if fan_count <= 0:
        return AGXPowerProbeResult(
            supported=False,
            reason=f"Fanless Mac excluded (FNum={fan_count}); AGX power writes refused.",
            fan_count=fan_count,
            state=state,
        )
    if state.max_gpu_abs_power_mw is None or state.max_gpu_abs_power_mw <= 0:
        return AGXPowerProbeResult(
            supported=False,
            reason="AGXAccelerator MaxGPUAbsolutePower property is unreadable; failing closed.",
            fan_count=fan_count,
            state=state,
        )
    return AGXPowerProbeResult(
        supported=True,
        reason=None,
        fan_count=fan_count,
        state=state,
    )


def assert_uncapped(
    expected_mw: int | None = None,
    *,
    lock_path: str | Path | None = None,
    backend: AGXIOKitBackend | None = None,
    tolerance_mw: int = 0,
) -> dict[str, Any]:
    """Verify no AGX power-cap lock marker exists and ``MaxGPUAbsolutePower`` is at ceiling.

    When ``expected_mw`` is omitted, uses live ``PPMGPUPowerMax`` (e.g. ``181795`` mW
    on M5 Max) as the expected idle ceiling. Raises ``AGXPowerCapError`` on violation.
    """
    marker = Path(lock_path).expanduser() if lock_path is not None else DEFAULT_LOCK_PATH
    if marker.exists():
        detail = ""
        try:
            detail = marker.read_text(encoding="utf-8").strip()
        except OSError:
            pass
        raise AGXPowerCapError(
            f"AGX power-cap lock marker still present at {marker}: {detail}"
        )

    io_backend = backend if backend is not None else DarwinAGXIOKitBackend()
    state = io_backend.read_properties()
    if state.max_gpu_abs_power_mw is None or state.max_gpu_abs_power_mw <= 0:
        raise AGXPowerCapError(
            "Unable to read AGXAccelerator MaxGPUAbsolutePower during uncapped verification."
        )

    target_mw = (
        int(expected_mw)
        if expected_mw is not None
        else state.ppm_gpu_power_max_mw
    )
    if target_mw is None or target_mw <= 0:
        raise AGXPowerCapError(
            "Unable to verify uncapped AGX power state without a known positive baseline ceiling "
            "(PPMGPUPowerMax unavailable and expected_mw not provided)."
        )
    tol = max(0, int(tolerance_mw))
    if state.max_gpu_abs_power_mw < (target_mw - tol):
        raise AGXPowerCapError(
            f"AGX MaxGPUAbsolutePower={state.max_gpu_abs_power_mw} mW is below "
            f"expected uncapped ceiling {target_mw} mW (tol={tol} mW, "
            f"PPMGPUPowerMax={state.ppm_gpu_power_max_mw} mW). "
            "Either a power cap is stranded or macOS thermal throttling has not cleared."
        )

    return {
        "ok": True,
        "lock_marker_present": False,
        "lock_path": str(marker),
        "expected_mw": target_mw,
        **state.as_dict(),
    }


_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCK_LOCAL = threading.local()


def _flock_mutex_path(lock_path: Path) -> Path:
    return lock_path.with_name(f"{lock_path.name}.flock")


@contextlib.contextmanager
def _agx_process_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process + intra-process re-entrant exclusion around marker & IOKit transitions."""
    mutex_path = _flock_mutex_path(lock_path)
    mutex_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        key = str(mutex_path.parent.resolve() / mutex_path.name)
    except OSError:
        key = str(mutex_path)
    with _PROCESS_LOCKS_GUARD:
        tlock = _PROCESS_LOCKS.get(key)
        if tlock is None:
            tlock = threading.RLock()
            _PROCESS_LOCKS[key] = tlock
    with tlock:
        depths = getattr(_PROCESS_LOCK_LOCAL, "depths", None)
        if depths is None:
            depths = {}
            _PROCESS_LOCK_LOCAL.depths = depths
        depth = depths.get(key, 0)
        fd: int | None = None
        if depth == 0 and fcntl is not None:
            fd = os.open(str(mutex_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except Exception:
                os.close(fd)
                raise
        depths[key] = depth + 1
        try:
            yield
        finally:
            depths[key] = depth
            if depth == 0:
                depths.pop(key, None)
                if fd is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        os.close(fd)


def _verify_uncap_readback(
    state: AGXPowerState,
    *,
    baseline_mw: int | None,
    tolerance_mw: int = 500,
) -> tuple[bool, str | None]:
    """True only when hardware ceiling readback matches the uncapped baseline."""
    if state.max_gpu_abs_power_mw is None:
        return False, "AGX MaxGPUAbsolutePower unreadable after uncap reset."
    target_mw = (
        int(baseline_mw)
        if baseline_mw is not None and int(baseline_mw) > 0
        else state.ppm_gpu_power_max_mw
    )
    if target_mw is None or int(target_mw) <= 0:
        return (
            False,
            "Unable to verify AGX uncap without a known positive baseline ceiling "
            "(baseline_mw and PPMGPUPowerMax unavailable).",
        )
    tol = max(0, int(tolerance_mw))
    if int(state.max_gpu_abs_power_mw) < (int(target_mw) - tol):
        return (
            False,
            f"AGX MaxGPUAbsolutePower={state.max_gpu_abs_power_mw} mW remains below "
            f"expected uncapped baseline {int(target_mw)} mW (tol={tol} mW).",
        )
    return True, None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(dict(payload), sort_keys=True) + "\n").encode("utf-8")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_lock_marker(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _spawn_detached_watchdog(
    *,
    parent_pid: int,
    lock_path: Path,
    poll_interval_s: float,
    owner_token: str | None = None,
    test_sink_file: Path | None = None,
) -> subprocess.Popen[Any]:
    # Invoke this exact module file with -P so CWD shadowing cannot prevent
    # the detached watchdog from starting cleanly.
    cmd = [
        sys.executable,
        "-P",
        str(Path(__file__).resolve()),
        "--watchdog",
        "--parent-pid",
        str(int(parent_pid)),
        "--lock-file",
        str(lock_path),
        "--poll-interval",
        f"{max(0.05, float(poll_interval_s)):.3f}",
    ]
    if owner_token:
        cmd += ["--owner-token", str(owner_token)]
    if test_sink_file is not None:
        cmd += ["--test-sink-file", str(test_sink_file)]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


class AGXPowerCap:
    """Crash-safe, open-loop ``AGXAccelerator`` GPU power-cap probe helper.

    Use as a context manager or call ``set_cap_mw(...)`` / ``uncap()``. Always
    runs fail-closed boot probing, enforces the 15,000 mW floor + strict 0
    rejection, spawns a detached watchdog process surviving ``SIGKILL``, and
    uncaps via ``-1000`` mW on exit.
    """

    def __init__(
        self,
        *,
        backend: AGXIOKitBackend | None = None,
        fan_count_reader: Callable[[], int | None] | None = None,
        lock_path: str | Path | None = None,
        watchdog_poll_s: float = DEFAULT_WATCHDOG_POLL_S,
        watchdog_spawner: Callable[..., Any] | None = None,
        register_lifecycle_hooks: bool = True,
        platform: str | None = None,
        test_sink_file: str | Path | None = None,
    ) -> None:
        self._backend: AGXIOKitBackend = (
            backend if backend is not None else DarwinAGXIOKitBackend()
        )
        self._fan_count_reader = fan_count_reader
        self._lock_path = (
            Path(lock_path).expanduser()
            if lock_path is not None
            else DEFAULT_LOCK_PATH
        )
        self._watchdog_poll_s = max(0.05, float(watchdog_poll_s))
        self._watchdog_spawner = watchdog_spawner or _spawn_detached_watchdog
        self._register_lifecycle_hooks = bool(register_lifecycle_hooks)
        self._platform = sys.platform if platform is None else platform
        self._test_sink_file = (
            Path(test_sink_file).expanduser() if test_sink_file is not None else None
        )

        self._lock = threading.RLock()
        self._active_cap_mw: int | None = None
        self._baseline_mw: int | None = None
        self._owner_token: str | None = None
        self._watchdog_proc: Any = None
        self._atexit_registered = False
        self._prev_sig_handlers: dict[int, Any] = {}

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def active_cap_mw(self) -> int | None:
        with self._lock:
            return self._active_cap_mw

    @property
    def watchdog_pid(self) -> int | None:
        with self._lock:
            proc = self._watchdog_proc
            return int(proc.pid) if proc is not None and getattr(proc, "pid", None) else None

    def probe(self) -> AGXPowerProbeResult:
        return probe_agx_power_support(
            backend=self._backend,
            fan_count_reader=self._fan_count_reader,
            platform=self._platform,
        )

    def read_state(self) -> AGXPowerState:
        return self._backend.read_properties()

    def _install_hooks_locked(self) -> None:
        if not self._register_lifecycle_hooks:
            return
        if not self._atexit_registered:
            atexit.register(self._atexit_uncap)
            self._atexit_registered = True
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                if sig in self._prev_sig_handlers:
                    continue
                try:
                    prev = signal.getsignal(sig)
                    self._prev_sig_handlers[sig] = prev
                    signal.signal(sig, self._make_signal_handler(sig, prev))
                except Exception:
                    pass

    def _uninstall_hooks_locked(self) -> None:
        if self._atexit_registered:
            try:
                atexit.unregister(self._atexit_uncap)
            except Exception:
                pass
            self._atexit_registered = False
        if threading.current_thread() is threading.main_thread() and self._prev_sig_handlers:
            for sig, prev in list(self._prev_sig_handlers.items()):
                try:
                    signal.signal(sig, prev)
                except Exception:
                    pass
            self._prev_sig_handlers.clear()

    def _atexit_uncap(self) -> None:
        try:
            self.uncap()
        except Exception:
            pass

    @staticmethod
    def _make_signal_handler(
        signum: int, previous: Any
    ) -> Callable[[int, Any], None]:
        def _handler(sig: int, frame: Any) -> None:
            # Lock-free chaining: unwind cleanly so finally/atexit runs uncap()
            # (and the detached watchdog handles hard kills).
            if callable(previous):
                previous(sig, frame)
            elif previous == signal.SIG_DFL:
                raise SystemExit(128 + int(sig))

        return _handler

    def _owns_lock_marker_locked(self) -> bool:
        if not self._owner_token or not self._lock_path.exists():
            return False
        marker = _read_lock_marker(self._lock_path)
        if not isinstance(marker, dict):
            return False
        return marker.get("owner_token") == self._owner_token

    def _ensure_watchdog_locked(self) -> int | None:
        proc = self._watchdog_proc
        if proc is not None:
            poll = getattr(proc, "poll", None)
            if not callable(poll) or poll() is None:
                return getattr(proc, "pid", None)
        spawn_kwargs: dict[str, Any] = {
            "parent_pid": os.getpid(),
            "lock_path": self._lock_path,
            "poll_interval_s": self._watchdog_poll_s,
            "test_sink_file": self._test_sink_file,
        }
        if self._owner_token:
            spawn_kwargs["owner_token"] = self._owner_token
        try:
            self._watchdog_proc = self._watchdog_spawner(**spawn_kwargs)
        except TypeError:
            # Support custom test spawner stubs that do not accept owner_token.
            spawn_kwargs.pop("owner_token", None)
            self._watchdog_proc = self._watchdog_spawner(**spawn_kwargs)
        return getattr(self._watchdog_proc, "pid", None)

    def _stop_watchdog_locked(self) -> None:
        proc = self._watchdog_proc
        self._watchdog_proc = None
        if proc is None:
            return
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            return
        terminate = getattr(proc, "terminate", None)
        wait = getattr(proc, "wait", None)
        kill = getattr(proc, "kill", None)
        if callable(terminate):
            try:
                terminate()
                if callable(wait):
                    wait(timeout=2.0)
            except Exception:
                if callable(kill):
                    try:
                        kill()
                        if callable(wait):
                            wait(timeout=1.0)
                    except Exception:
                        pass

    def set_cap_mw(
        self,
        target_mw: int | float,
        *,
        clamp_floor: bool = True,
    ) -> dict[str, Any]:
        """Apply a downward GPU power cap (mW) with full crash-recovery guards."""
        effective_mw, clamped = validate_power_cap_mw(
            target_mw, clamp_floor=clamp_floor
        )
        with self._lock, _agx_process_lock(self._lock_path):
            probe_res = self.probe()
            if not probe_res.supported:
                raise AGXPowerCapError(
                    probe_res.reason or "AGX power-cap boot probe failed."
                )
            if self._baseline_mw is None:
                self._baseline_mw = (
                    probe_res.state.ppm_gpu_power_max_mw
                    or probe_res.state.max_gpu_abs_power_mw
                )

            existing = _read_lock_marker(self._lock_path) if self._lock_path.exists() else None
            if isinstance(existing, dict):
                existing_tok = existing.get("owner_token")
                existing_pid = existing.get("pid")
                if (
                    existing_tok
                    and existing_tok != self._owner_token
                    and isinstance(existing_pid, int)
                    and _pid_is_alive(existing_pid)
                ):
                    raise AGXPowerCapError(
                        f"Another live AGXPowerCap owner (pid={existing_pid}) holds {self._lock_path}."
                    )
            if self._owner_token is None:
                self._owner_token = f"{os.getpid()}:{time.time_ns()}:{uuid.uuid4().hex[:12]}"

            # Persist lock marker BEFORE spawning watchdog or mutating IOKit.
            marker_payload: dict[str, Any] = {
                "pid": os.getpid(),
                "owner_token": self._owner_token,
                "cap_mw": effective_mw,
                "requested_mw": int(round(float(target_mw))),
                "clamped_to_floor": clamped,
                "baseline_mw": self._baseline_mw,
                "updated_at": time.time(),
            }
            _atomic_write_json(self._lock_path, marker_payload)
            self._install_hooks_locked()
            wd_pid = self._ensure_watchdog_locked()
            if wd_pid is not None:
                marker_payload["watchdog_pid"] = int(wd_pid)
                _atomic_write_json(self._lock_path, marker_payload)

            try:
                self._backend.set_max_gpu_absolute_power_mw(effective_mw)
            except Exception:
                # Roll back lock marker & watchdog if the write itself failed and no prior cap was active.
                if self._active_cap_mw is None:
                    if self._owns_lock_marker_locked():
                        try:
                            self._lock_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self._owner_token = None
                    self._stop_watchdog_locked()
                    self._uninstall_hooks_locked()
                raise

            self._active_cap_mw = effective_mw
            after = self._backend.read_properties()
            readback_mw = after.max_gpu_abs_power_mw
            cap_verified = bool(
                readback_mw is not None and abs(int(readback_mw) - int(effective_mw)) <= 500
            )
            return {
                "applied_mw": int(readback_mw) if cap_verified and readback_mw is not None else None,
                "effective_requested_mw": effective_mw,
                "requested_mw": int(round(float(target_mw))),
                "cap_verified": cap_verified,
                "readback_mw": readback_mw,
                "clamped_to_floor": clamped,
                "owner_token": self._owner_token,
                "watchdog_pid": wd_pid,
                "lock_path": str(self._lock_path),
                "readback": after.as_dict(),
            }

    def set_cap_watts(self, target_watts: float, *, clamp_floor: bool = True) -> dict[str, Any]:
        """Convenience wrapper accepting watts (converted to milliwatts)."""
        if isinstance(target_watts, bool) or not isinstance(target_watts, (int, float)):
            raise ValueError(f"GPU power cap watts must be numeric, got {target_watts!r}.")
        val_f = float(target_watts)
        if not math.isfinite(val_f):
            raise ValueError(f"GPU power cap watts must be finite, got {target_watts!r}.")
        return self.set_cap_mw(int(round(val_f * 1000.0)), clamp_floor=clamp_floor)

    def uncap(
        self,
        *,
        max_attempts: int = 4,
        retry_backoff_s: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Remove any active GPU power cap using ``-1000`` mW and verify ceiling recovery.

        Retains the owner marker, owner token, and watchdog until ceiling readback
        actually matches the baseline; retries with bounded backoff on transient
        write errors or stuck readbacks.
        """
        attempts = max(1, int(max_attempts))
        base_backoff = max(0.0, float(retry_backoff_s))
        last_error: str | None = None
        with self._lock:
            for attempt in range(attempts):
                with _agx_process_lock(self._lock_path):
                    existing = (
                        _read_lock_marker(self._lock_path)
                        if self._lock_path.exists()
                        else None
                    )
                    if isinstance(existing, dict):
                        existing_tok = existing.get("owner_token")
                        if existing_tok and existing_tok != self._owner_token:
                            raise AGXPowerCapError(
                                f"Refused to uncap AGX lock marker {self._lock_path} owned by another probe."
                            )
                    baseline_mw = self._baseline_mw
                    if baseline_mw is None and isinstance(existing, dict):
                        raw_base = existing.get("baseline_mw")
                        if isinstance(raw_base, int) and raw_base > 0:
                            baseline_mw = raw_base
                    try:
                        self._backend.set_max_gpu_absolute_power_mw(UNCAP_SENTINEL_MW)
                        after = self._backend.read_properties()
                        verified, why = _verify_uncap_readback(
                            after, baseline_mw=baseline_mw
                        )
                    except Exception as exc:
                        verified = False
                        why = f"{type(exc).__name__}: {exc}"
                        after = None
                    if verified and after is not None:
                        self._active_cap_mw = None
                        can_unlink = self._owns_lock_marker_locked() or (
                            self._lock_path.exists()
                            and not (
                                isinstance(existing, dict) and existing.get("owner_token")
                            )
                        )
                        if can_unlink:
                            try:
                                self._lock_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        self._owner_token = None
                        self._stop_watchdog_locked()
                        self._uninstall_hooks_locked()
                        return {
                            "uncapped": True,
                            "verified": True,
                            "sentinel_mw": UNCAP_SENTINEL_MW,
                            "lock_marker_present": self._lock_path.exists(),
                            "readback": after.as_dict(),
                        }
                    last_error = why or "AGX uncap readback verification failed."
                    if self._owns_lock_marker_locked() and isinstance(existing, dict):
                        updated = dict(existing)
                        updated["uncap_recovery_error"] = last_error
                        updated["uncap_failed_attempts"] = attempt + 1
                        updated["uncap_last_attempt_at"] = time.time()
                        try:
                            _atomic_write_json(self._lock_path, updated)
                        except OSError:
                            pass
                if attempt + 1 < attempts:
                    delay = min(1.0, base_backoff * (2**attempt))
                    if delay > 0:
                        sleep_fn(delay)
            raise AGXPowerCapError(
                f"Failed to verify AGX GPU power uncap after {attempts} attempt(s): {last_error}"
            )

    def __enter__(self) -> "AGXPowerCap":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Never call uncap() from a read-only AGXPowerCap that never acquired a cap
        # or does not own the lock marker on disk.
        if self._active_cap_mw is not None or self._owns_lock_marker_locked():
            self.uncap()


def _run_detached_watchdog(
    *,
    parent_pid: int,
    lock_path: Path,
    poll_interval_s: float = DEFAULT_WATCHDOG_POLL_S,
    owner_token: str | None = None,
    backend: AGXIOKitBackend | None = None,
    test_sink_file: Path | None = None,
    max_reset_attempts: int | None = None,
    retry_backoff_s: float = 0.1,
    max_backoff_s: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Detached safety loop: if ``parent_pid`` dies while its owned ``lock_path`` exists,
    uncap under the cross-process lock and retry with bounded backoff until ceiling readback
    matches baseline (or ownership changes)."""
    stop_flag = False

    def _on_term(_sig: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    try:
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGINT, _on_term)
    except ValueError:
        # Allowed when exercised from a worker thread in unit tests.
        pass

    poll = max(0.05, float(poll_interval_s))
    initial_ppid = os.getppid()
    is_direct_child = initial_ppid == parent_pid

    def _marker_still_owned() -> tuple[bool, dict[str, Any] | None]:
        if not lock_path.exists():
            return False, None
        marker = _read_lock_marker(lock_path)
        if owner_token:
            if not isinstance(marker, dict) or marker.get("owner_token") != owner_token:
                return False, marker
            return True, marker
        if isinstance(marker, dict) and isinstance(marker.get("pid"), int):
            if int(marker["pid"]) != int(parent_pid):
                return False, marker
        return True, marker

    while not stop_flag:
        with _agx_process_lock(lock_path):
            owned, _marker = _marker_still_owned()
        if not owned:
            return 0
        parent_dead = (is_direct_child and os.getppid() != parent_pid) or (
            not _pid_is_alive(parent_pid)
        )
        if parent_dead:
            # Parent died (e.g. SIGKILL / OOM) with our owned cap marker still on disk!
            attempt_limit = (
                None if max_reset_attempts is None else max(1, int(max_reset_attempts))
            )
            base_backoff = max(0.0, float(retry_backoff_s))
            cap_backoff = max(base_backoff, float(max_backoff_s))
            last_exc: Exception | None = None
            io_backend = backend if backend is not None else (
                None if test_sink_file is not None else DarwinAGXIOKitBackend()
            )
            attempt = 0
            while not stop_flag and (attempt_limit is None or attempt < attempt_limit):
                attempt += 1
                with _agx_process_lock(lock_path):
                    still_owned, marker = _marker_still_owned()
                    if not still_owned:
                        return 0
                    try:
                        if test_sink_file is not None:
                            _atomic_write_json(
                                test_sink_file,
                                {
                                    "event": "watchdog_uncap",
                                    "parent_pid": parent_pid,
                                    "owner_token": owner_token,
                                    "sentinel_mw": UNCAP_SENTINEL_MW,
                                    "ts": time.time(),
                                },
                            )
                        else:
                            assert io_backend is not None
                            io_backend.set_max_gpu_absolute_power_mw(UNCAP_SENTINEL_MW)
                            after = io_backend.read_properties()
                            raw_base = (
                                marker.get("baseline_mw")
                                if isinstance(marker, dict)
                                else None
                            )
                            baseline_mw = (
                                int(raw_base)
                                if isinstance(raw_base, int) and raw_base > 0
                                else None
                            )
                            verified, why = _verify_uncap_readback(
                                after, baseline_mw=baseline_mw
                            )
                            if not verified:
                                raise AGXPowerCapError(
                                    why or "AGX uncap ceiling readback verification failed."
                                )
                        try:
                            lock_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        return 0
                    except Exception as exc:
                        last_exc = exc
                        still_owned_err, latest = _marker_still_owned()
                        if still_owned_err:
                            updated = dict(latest or {})
                            updated["watchdog_recovery_error"] = (
                                f"{type(last_exc).__name__}: {last_exc}"
                            )
                            updated["watchdog_failed_attempts"] = attempt
                            updated["watchdog_last_attempt_at"] = time.time()
                            try:
                                _atomic_write_json(lock_path, updated)
                            except OSError:
                                pass
                if (attempt_limit is None or attempt < attempt_limit) and not stop_flag:
                    delay = min(cap_backoff, base_backoff * (2 ** min(attempt - 1, 6)))
                    if delay > 0:
                        sleep_fn(delay)
            if last_exc is not None:
                try:
                    sys.stderr.write(
                        f"[agx_power watchdog] failed to verify GPU power uncap after {attempt} attempt(s): "
                        f"{type(last_exc).__name__}: {last_exc}\n"
                    )
                    sys.stderr.flush()
                except Exception:
                    pass
                return 1
            return 0
        sleep_fn(poll)
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read-only AGXAccelerator power probe & crash-safe watchdog helper."
    )
    p.add_argument("--probe", action="store_true", help="Run read-only boot probe and print JSON.")
    p.add_argument(
        "--assert-uncapped",
        action="store_true",
        help="Verify no lock marker exists and MaxGPUAbsolutePower is at idle ceiling.",
    )
    p.add_argument(
        "--expected-mw",
        type=int,
        default=None,
        help="Optional explicit expected uncapped ceiling in mW (default: PPMGPUPowerMax).",
    )
    p.add_argument("--watchdog", action="store_true", help="Internal detached watchdog mode.")
    p.add_argument("--parent-pid", type=int, default=0)
    p.add_argument("--lock-file", type=str, default=str(DEFAULT_LOCK_PATH))
    p.add_argument("--poll-interval", type=float, default=DEFAULT_WATCHDOG_POLL_S)
    p.add_argument("--owner-token", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--test-sink-file", type=str, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.watchdog:
        if args.parent_pid <= 0:
            sys.stderr.write("watchdog requires --parent-pid > 0\n")
            return 2
        return _run_detached_watchdog(
            parent_pid=args.parent_pid,
            lock_path=Path(args.lock_file).expanduser(),
            poll_interval_s=args.poll_interval,
            owner_token=args.owner_token,
            test_sink_file=(
                Path(args.test_sink_file).expanduser() if args.test_sink_file else None
            ),
        )
    if args.assert_uncapped:
        receipt = assert_uncapped(
            expected_mw=args.expected_mw,
            lock_path=Path(args.lock_file).expanduser(),
        )
        print(json.dumps(receipt, indent=2))
        return 0
    # Default: strictly read-only probe.
    res = probe_agx_power_support()
    print(json.dumps(res.as_dict(), indent=2))
    return 0 if res.supported else 1


if __name__ == "__main__":
    raise SystemExit(main())
