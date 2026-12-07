"""Experimental, hardware-agnostic Apple Silicon GPU Overdrive governor.

OFF by default (``mode="off"``). Works across Apple Silicon Macs (M1–M5,
Air/Pro/Max/Ultra/Studio/Mini/iMac) without hardcoding chip clocks:

1. Dynamically discovers each Mac's real GPU DVFS P-state table from IORegistry
   (``pmgr`` ``voltage-states9``) and derives ``floor_freq_mhz`` (~50%),
   ``mid_freq_mhz`` (~78%), and ``max_freq_mhz`` (top P-state).
2. Reads live GPU active frequency unprivileged via ``libIOReport.dylib``
   (``GPU Stats`` / ``GPU Performance States`` / ``GPUPH``) with zero sudo.
3. Reads die temperature and fan RPM unprivileged via ``AppleSMC`` IOKit,
   falling back cleanly to ``thermalforge status`` and ``IOHID`` ``PMU tdie*``.
4. Classifies chassis thermal capability (``macbook_pro``, ``macbook_air``,
   ``desktop_studio_mini``, ``unknown``) and gracefully degrades to
   ``telemetry_only`` on fanless Macs, missing fan controllers, or non-macOS.
5. Enforces a closed-loop thermal safety state machine with EMA smoothing and
   auto-recovery:
   - ``normal`` (EMA < 85.0 C)
   - ``step_down_mid`` (EMA 85.0 C to 89.9 C; recovers only below 80.0 C)
   - ``step_down_floor`` (EMA 90.0 C to 92.9 C; recovers only below 82.0 C)
   - ``emergency_released`` (EMA >= 93.0 C or raw spike >= 97.0 C, or sensor
     read failure > 10.0 s):
     * On overtemp, pauses AC High Power Mode immediately, keeps max fans
       pinned, and auto-recovers once cooled < 80.0 C continuously for 30.0 s.
     * On sensor failure, restores Apple default fan control and power mode,
       and auto-recovers once valid readings resume continuously for 10.0 s.
6. Exposes an opt-in stepped inter-round thermal pacing callback
   (``active_pacing_delay_ms()`` / ``MTPLX_OVERDRIVE_THERMAL_PACING=1``, OFF
   by default) with a lock-free, zero-allocation hot-path read.

Direct GPU DVFS register pinning is locked inside Apple's signed firmware and
entitlement-gated daemons on stock SIP-enabled macOS. Overdrive never blind-
writes unknown SMC keys; it improves sustained clock headroom strictly through
proactive pre-soak cooling (``thermalforge``) and supported AC High Power Mode
(``pmset -c powermode 2``), restoring prior settings on exit.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import errno
import json
import logging
import math
import os
import plistlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

LOGGER = logging.getLogger("mtplx.overdrive")

# Public mode values (must match Swift MTPLXOverdriveMode and CLI --overdrive).
OVERDRIVE_MODE_OFF = "off"
OVERDRIVE_MODE_BALANCED = "balanced"
OVERDRIVE_MODE_MAX = "max"
OVERDRIVE_MODE_DEFAULT = OVERDRIVE_MODE_OFF
OVERDRIVE_MODE_CHOICES: tuple[str, ...] = (
    OVERDRIVE_MODE_OFF,
    OVERDRIVE_MODE_BALANCED,
    OVERDRIVE_MODE_MAX,
)
OVERDRIVE_MODE_ENV = "MTPLX_OVERDRIVE_MODE"

# Active clock tier strings (must match OverdriveHealth.active_tier).
ACTIVE_TIER_STOCK = "stock"
ACTIVE_TIER_FLOOR = "floor"
ACTIVE_TIER_MID = "mid"
ACTIVE_TIER_MAX = "max"
ACTIVE_TIER_CHOICES: tuple[str, ...] = (
    ACTIVE_TIER_STOCK,
    ACTIVE_TIER_FLOOR,
    ACTIVE_TIER_MID,
    ACTIVE_TIER_MAX,
)

# Thermal guard states (must match OverdriveHealth.thermal_guard_state).
GUARD_STATE_INACTIVE = "inactive"
GUARD_STATE_NORMAL = "normal"
GUARD_STATE_STEP_DOWN_MID = "step_down_mid"
GUARD_STATE_STEP_DOWN_FLOOR = "step_down_floor"
GUARD_STATE_EMERGENCY_RELEASED = "emergency_released"
GUARD_STATE_CHOICES: tuple[str, ...] = (
    GUARD_STATE_INACTIVE,
    GUARD_STATE_NORMAL,
    GUARD_STATE_STEP_DOWN_MID,
    GUARD_STATE_STEP_DOWN_FLOOR,
    GUARD_STATE_EMERGENCY_RELEASED,
)

# Control modes (must match OverdriveHealth.control_mode).
CONTROL_MODE_THERMAL_HEADROOM = "thermal_headroom"
CONTROL_MODE_TELEMETRY_ONLY = "telemetry_only"

# Chassis & thermal classes.
CHASSIS_MACBOOK_PRO = "macbook_pro"
CHASSIS_MACBOOK_AIR = "macbook_air"
CHASSIS_DESKTOP_STUDIO_MINI = "desktop_studio_mini"
CHASSIS_UNKNOWN = "unknown"
CHASSIS_CLASSES: tuple[str, ...] = (
    CHASSIS_MACBOOK_PRO,
    CHASSIS_MACBOOK_AIR,
    CHASSIS_DESKTOP_STUDIO_MINI,
    CHASSIS_UNKNOWN,
)

# Non-negotiable default thermal safety thresholds (C) and sensor fail-safe.
TEMP_STEP_DOWN_MID_C = 85.0
TEMP_RECOVER_FROM_MID_C = 80.0
TEMP_STEP_DOWN_FLOOR_C = 90.0
TEMP_RECOVER_FROM_FLOOR_C = 82.0
TEMP_EMERGENCY_RELEASE_C = 93.0
TEMP_HARD_SPIKE_RELEASE_C = 97.0
TEMP_EMERGENCY_RECOVER_C = 80.0
EMERGENCY_RECOVERY_HOLD_S = 30.0
SENSOR_FAILURE_TIMEOUT_S = 10.0
SENSOR_RECOVERY_HOLD_S = 10.0
TEMP_EMA_ALPHA = 0.3

# Truthful clock-control posture: Apple Silicon DVFS is owned by macOS firmware.
CLOCK_CONTROL_READ_ONLY = "read_only_os_managed"

# Opt-in proactive stepped inter-round thermal pacing (default OFF).
THERMAL_PACING_ENV = "MTPLX_OVERDRIVE_THERMAL_PACING"
THERMAL_PACING_TARGET_TEMP_ENV = "MTPLX_OVERDRIVE_TARGET_TEMP_C"
THERMAL_PACING_TARGET_GPU_W_ENV = "MTPLX_OVERDRIVE_TARGET_GPU_W"
THERMAL_PACING_MAX_MS_ENV = "MTPLX_OVERDRIVE_MAX_PACE_MS"
DEFAULT_PACING_TARGET_TEMP_C = 82.0
DEFAULT_PACING_TARGET_GPU_W = 0.0
DEFAULT_PACING_MAX_MS = 18.0
MAX_PACING_DELAY_MS_HARD_CAP = 250.0
PACING_RELEASE_HYSTERESIS_C = 4.0
PACING_STEP_DOWN_HYSTERESIS_C = 1.5
_PACING_RUNG_FRACTIONS: tuple[float, ...] = (0.0, 1.0 / 9.0, 3.0 / 9.0, 6.0 / 9.0, 1.0)
_PACING_TEMP_OFFSETS_C: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0)
_PACING_POWER_OFFSETS_W: tuple[float, ...] = (0.0, 3.0, 7.0, 12.0)
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})

# Lock-free process-wide hot-path pacing delay (ms). Writers synchronize
# ownership via _PACING_OWNER_LOCK and replace the float reference atomically.
_ACTIVE_PACING_DELAY_MS: float = 0.0
_ACTIVE_PACING_OWNER: "OverdriveGovernor | None" = None
_PACING_OWNER_LOCK = threading.Lock()


def active_pacing_delay_ms() -> float:
    """Return active inter-round thermal pacing delay in milliseconds.

    Strictly lock-free and zero-allocation on the decode hot path. Returns
    ``0.0`` by default when pacing is disabled or no governor is active.
    """
    return _ACTIVE_PACING_DELAY_MS


def _env_bool(env: Mapping[str, str], key: str, default: bool = False) -> bool:
    raw = env.get(key)
    if raw is None:
        return default
    return str(raw).strip().lower() in _TRUTHY_ENV


def _env_float(
    env: Mapping[str, str],
    key: str,
    default: float,
    *,
    lo: float,
    hi: float,
) -> float:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        val = float(str(raw).strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return max(lo, min(hi, val))


def _clamp_pacing_ms(ms: Any, *, cap: float = MAX_PACING_DELAY_MS_HARD_CAP) -> float:
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return 0.0
    val = float(ms)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    upper = max(0.0, min(float(cap), MAX_PACING_DELAY_MS_HARD_CAP))
    return min(val, upper)


def _publish_active_pacing(
    owner: "OverdriveGovernor",
    delay_ms: float,
    *,
    claim: bool = False,
) -> None:
    global _ACTIVE_PACING_DELAY_MS, _ACTIVE_PACING_OWNER
    clamped = _clamp_pacing_ms(delay_ms)
    with _PACING_OWNER_LOCK:
        if claim or _ACTIVE_PACING_OWNER is None:
            _ACTIVE_PACING_OWNER = owner
        if _ACTIVE_PACING_OWNER is owner:
            _ACTIVE_PACING_DELAY_MS = clamped


def _release_active_pacing(owner: "OverdriveGovernor") -> None:
    global _ACTIVE_PACING_DELAY_MS, _ACTIVE_PACING_OWNER
    with _PACING_OWNER_LOCK:
        if _ACTIVE_PACING_OWNER is owner:
            _ACTIVE_PACING_DELAY_MS = 0.0
            _ACTIVE_PACING_OWNER = None


def _read_cached_thermal_pressure() -> str:
    try:
        from mtplx import thermal_pressure as _tp

        return str(_tp.current_level())
    except Exception:
        return "unavailable"

# Balanced-mode fan curve fractions of hardware max RPM.
BALANCED_NORMAL_FAN_FRACTION = 0.80
BALANCED_STEP_DOWN_FAN_FRACTION = 0.85
DEFAULT_POLL_INTERVAL_S = 2.0
PASSIVE_TELEMETRY_TTL_S = 2.0
# macOS thermalmonitord reverts one-shot manual SMC fan overrides back to auto
# after ~3 minutes on M4/M5 Macs. Reassert active manual fan holds every 60s
# so Overdrive stays steady without sudden spin-down/spin-up cycling.
FAN_REASSERT_INTERVAL_S = 60.0
# Minimum live tachometer RPM required to confirm physical cooling fans are
# spinning before AC High Power Mode may engage (never trust a bare daemon ACK).
COOLING_VERIFY_MIN_RPM = 500

# Apple Silicon model identifiers for chassis classification.
# Unknown future models fall back dynamically to battery + SMC fan count.
_MACBOOK_AIR_MODEL_PREFIXES = ("MacBookAir",)
_MACBOOK_PRO_MODEL_PREFIXES = ("MacBookPro",)
_DESKTOP_MODEL_PREFIXES = ("MacStudio", "Macmini", "MacPro", "iMac")

_MACBOOK_AIR_MODELS = frozenset(
    {
        "Mac14,2",   # MacBook Air M2 13"
        "Mac14,15",  # MacBook Air M2 15"
        "Mac15,12",  # MacBook Air M3 13"
        "Mac15,13",  # MacBook Air M3 15"
        "Mac16,12",  # MacBook Air M4 13"
        "Mac16,13",  # MacBook Air M4 15"
        "Mac17,3",   # MacBook Air M5 13"
        "Mac17,4",   # MacBook Air M5 15"
    }
)
_MACBOOK_PRO_MODELS = frozenset(
    {
        "Mac14,5",   # MacBook Pro 14" M2 Max
        "Mac14,6",   # MacBook Pro 16" M2 Max
        "Mac14,7",   # MacBook Pro 13" M2
        "Mac14,9",   # MacBook Pro 14" M2 Pro
        "Mac14,10",  # MacBook Pro 16" M2 Pro
        "Mac15,3",   # MacBook Pro 14" M3
        "Mac15,6",   # MacBook Pro 14" M3 Pro
        "Mac15,7",   # MacBook Pro 16" M3 Pro
        "Mac15,8",   # MacBook Pro 14" M3 Max
        "Mac15,9",   # MacBook Pro 16" M3 Max
        "Mac15,10",  # MacBook Pro 14" M3 Max (binned)
        "Mac15,11",  # MacBook Pro 16" M3 Max (binned)
        "Mac16,1",   # MacBook Pro 14" M4
        "Mac16,5",   # MacBook Pro 16" M4 Max
        "Mac16,6",   # MacBook Pro 14" M4 Max
        "Mac16,7",   # MacBook Pro 16" M4 Pro
        "Mac16,8",   # MacBook Pro 14" M4 Pro
        "Mac17,2",   # MacBook Pro 14" M5
        "Mac17,6",   # MacBook Pro 16" M5 Pro/Max
        "Mac17,7",   # MacBook Pro 14"/16" M5 Max
    }
)
_DESKTOP_MODELS = frozenset(
    {
        "Mac13,1",   # Mac Studio M1 Max
        "Mac13,2",   # Mac Studio M1 Ultra
        "Mac14,3",   # Mac mini M2
        "Mac14,8",   # Mac Pro M2 Ultra
        "Mac14,12",  # Mac mini M2 Pro
        "Mac14,13",  # Mac Studio M2 Max
        "Mac14,14",  # Mac Studio M2 Ultra
        "Mac15,4",   # iMac M3 (2-port)
        "Mac15,5",   # iMac M3 (4-port)
        "Mac15,14",  # Mac Studio M3 Ultra / M4 Max
        "Mac16,2",   # iMac M4 (2-port)
        "Mac16,3",   # iMac M4 (4-port)
        "Mac16,9",   # Mac Studio M4 Max
        "Mac16,10",  # Mac mini M4
        "Mac16,11",  # Mac mini M4 Pro
    }
)

# SMC die temperature keys spanning Apple Silicon M1 through M5 generations.
_SMC_GPU_TEMP_KEYS: tuple[str, ...] = (
    "Tg0j",
    "Tg05",
    "Tg0D",
    "Tg0L",
    "Tg0T",
    "Tg08",
    "Tg0C",
    "Tg1x",
    "Tg0f",
    "Tg0n",
)
_SMC_SOC_TEMP_KEYS: tuple[str, ...] = (
    "TCMb",
    "Tp09",
    "Tp0T",
    "Tp01",
    "Tp05",
    "Tp04",
    "Tp08",
    "Tp0C",
    "TCDX",
)

_IDLE_STATE_NAMES = frozenset({"OFF", "IDLE", "DOWN", "P0"})
_PSTATE_INDEX_RE = re.compile(r"^[PVF](\d+)$", re.IGNORECASE)
_MHZ_LABEL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mhz", re.IGNORECASE)

_VALID_TEMP_MIN_C = 5.0
_VALID_TEMP_MAX_C = 130.0


def normalize_overdrive_mode(raw: Any, *, strict: bool = False) -> str:
    """Normalize an Overdrive mode value.

    When ``strict`` is False (default), missing/empty/unknown values fail
    closed to ``"off"`` so an experimental mode is never enabled by a typo.
    When ``strict`` is True, an unknown non-empty value raises ``ValueError``.
    """

    if raw is None:
        return OVERDRIVE_MODE_OFF
    key = str(raw).strip().lower()
    if not key:
        return OVERDRIVE_MODE_OFF
    if key in OVERDRIVE_MODE_CHOICES:
        return key
    if strict:
        choices = ", ".join(OVERDRIVE_MODE_CHOICES)
        raise ValueError(f"Unsupported overdrive mode {raw!r}; expected one of: {choices}")
    return OVERDRIVE_MODE_OFF


def resolve_overdrive_mode(
    cli_value: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    strict_cli: bool = True,
    fan_mode: Any = None,
) -> str:
    """Resolve Overdrive mode from CLI flag, ``MTPLX_OVERDRIVE_MODE``, or ``fan_mode``.

    Strictly defaults to ``"off"`` when neither CLI, environment, nor unified
    ``fan_mode="overdrive"`` enables it. Explicit ``--overdrive`` always wins
    for backwards compatibility.
    """

    if cli_value is not None and str(cli_value).strip() != "":
        return normalize_overdrive_mode(cli_value, strict=strict_cli)
    env_map = os.environ if env is None else env
    raw_env = env_map.get(OVERDRIVE_MODE_ENV)
    env_mode = normalize_overdrive_mode(raw_env, strict=False)
    if env_mode != OVERDRIVE_MODE_OFF:
        return env_mode
    if fan_mode is not None and str(fan_mode).strip().lower() in {"overdrive", "od"}:
        return OVERDRIVE_MODE_MAX
    return OVERDRIVE_MODE_OFF


# ---------------------------------------------------------------------------
# Dynamic GPU P-state discovery (IORegistry pmgr voltage-states9)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUPState:
    """One active GPU DVFS operating point (1-indexed to match IOReport P1..PN)."""

    index: int
    freq_mhz: int
    voltage_mv: int


@dataclass(frozen=True)
class GPUPStateTable:
    """Hardware-discovered GPU P-state ladder and derived Overdrive tiers."""

    pstates: tuple[GPUPState, ...]
    floor_freq_mhz: int | None
    mid_freq_mhz: int | None
    max_freq_mhz: int | None
    source_property: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.pstates)

    def as_pairs(self) -> list[tuple[int, int]]:
        """Return sorted ``[(freq_mhz, voltage_mv), ...]`` list."""
        return [(p.freq_mhz, p.voltage_mv) for p in self.pstates]

    def freq_for_state_name(self, state_name: str) -> int | None:
        """Map an IOReport ``GPUPH`` state name (``OFF``, ``P1``..``PN``) to MHz."""
        clean = (state_name or "").strip()
        if not clean:
            return None
        upper = clean.upper()
        if upper in _IDLE_STATE_NAMES:
            return 0
        m = _PSTATE_INDEX_RE.match(clean)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= len(self.pstates):
                return self.pstates[idx - 1].freq_mhz
            return None
        m_mhz = _MHZ_LABEL_RE.search(clean)
        if m_mhz:
            try:
                return int(round(float(m_mhz.group(1))))
            except ValueError:
                return None
        return None


_EMPTY_PSTATE_TABLE = GPUPStateTable(
    pstates=(),
    floor_freq_mhz=None,
    mid_freq_mhz=None,
    max_freq_mhz=None,
    source_property=None,
)


def _normalize_freq_to_mhz(freq_raw: int) -> int | None:
    """Convert a raw ``voltage-states*`` frequency field to integer MHz."""
    if freq_raw == 0xFFFFFFFF:
        return None
    if freq_raw == 0:
        return 0
    if freq_raw >= 10_000_000:
        mhz = int(round(freq_raw / 1_000_000.0))
    elif freq_raw >= 10_000:
        mhz = int(round(freq_raw / 1_000.0))
    elif freq_raw >= 50:
        mhz = int(freq_raw)
    else:
        # Placeholder / non-frequency voltage rails (e.g. freq_raw == 1).
        return None
    if 100 <= mhz <= 5000:
        return mhz
    return None


def _derive_frequency_tiers(
    pstates: Sequence[GPUPState],
) -> tuple[int | None, int | None, int | None]:
    """Derive ``(floor_freq_mhz, mid_freq_mhz, max_freq_mhz)`` dynamically.

    - ``max_freq_mhz``: highest active P-state.
    - ``floor_freq_mhz``: active P-state closest to 50% of ``max_freq_mhz``.
    - ``mid_freq_mhz``: active P-state closest to 78% of ``max_freq_mhz``.
    """

    if not pstates:
        return (None, None, None)
    if len(pstates) == 1:
        f = pstates[0].freq_mhz
        return (f, f, f)
    max_freq = pstates[-1].freq_mhz
    if len(pstates) == 2:
        return (pstates[0].freq_mhz, pstates[0].freq_mhz, max_freq)

    below_max = list(pstates[:-1])
    floor_target = 0.50 * max_freq
    floor_state = min(
        below_max,
        key=lambda p: (abs(p.freq_mhz - floor_target), p.freq_mhz),
    )
    floor_freq = floor_state.freq_mhz

    mid_target = 0.78 * max_freq
    mid_candidates = [p for p in below_max if p.freq_mhz > floor_freq]
    if not mid_candidates:
        mid_candidates = [p for p in below_max if p.freq_mhz >= floor_freq] or below_max
    mid_state = min(
        mid_candidates,
        key=lambda p: (abs(p.freq_mhz - mid_target), -p.freq_mhz),
    )
    mid_freq = mid_state.freq_mhz
    return (floor_freq, mid_freq, max_freq)


def parse_voltage_states_bytes(
    raw: Any,
    *,
    source_property: str = "voltage-states9",
) -> GPUPStateTable:
    """Parse raw Apple Silicon ``pmgr`` ``voltage-states9`` bytes into a P-state table.

    Handles M1/M2/M3/M4/M5 little-endian ``<II`` ``(freq, voltage_mv)`` layouts,
    both with and without a leading ``(0, mv)`` OFF entry, and safely rejects
    empty, unaligned, sentinel-only, or malformed buffers.
    """

    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return _EMPTY_PSTATE_TABLE
    data = bytes(raw)
    if len(data) < 8 or (len(data) % 8) != 0:
        return _EMPTY_PSTATE_TABLE

    by_freq: dict[int, int] = {}
    saw_malformed_voltage = False
    for offset in range(0, len(data), 8):
        freq_raw, volt_raw = struct.unpack_from("<II", data, offset)
        if volt_raw == 0xFFFFFFFF:
            volt_mv = 0
        elif volt_raw <= 3000:
            volt_mv = int(volt_raw)
        else:
            # Wild voltage value (e.g. arbitrary ASCII or corrupted bytes).
            saw_malformed_voltage = True
            break

        if freq_raw == 0:
            # Explicit OFF/idle state (present at index 0 on M3/M4/M5 and newer M2).
            continue
        freq_mhz = _normalize_freq_to_mhz(freq_raw)
        if freq_mhz is None:
            continue
        # Preserve the first valid voltage for a duplicate frequency entry.
        if freq_mhz not in by_freq:
            by_freq[freq_mhz] = volt_mv

    if saw_malformed_voltage or not by_freq:
        return _EMPTY_PSTATE_TABLE

    sorted_freqs = sorted(by_freq.items(), key=lambda pair: pair[0])
    pstates = tuple(
        GPUPState(index=i + 1, freq_mhz=freq_mhz, voltage_mv=volt_mv)
        for i, (freq_mhz, volt_mv) in enumerate(sorted_freqs)
    )
    floor_mhz, mid_mhz, max_mhz = _derive_frequency_tiers(pstates)
    return GPUPStateTable(
        pstates=pstates,
        floor_freq_mhz=floor_mhz,
        mid_freq_mhz=mid_mhz,
        max_freq_mhz=max_mhz,
        source_property=source_property,
    )


def _walk_ioreg_for_pmgr(nodes: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not isinstance(nodes, list):
        return found
    for item in nodes:
        if not isinstance(item, dict):
            continue
        name = str(item.get("IORegistryEntryName") or "").lower()
        if name == "pmgr" or name.startswith("pmgr@"):
            found.append(item)
        children = item.get("IORegistryEntryChildren")
        if isinstance(children, list):
            found.extend(_walk_ioreg_for_pmgr(children))
    return found


def discover_gpu_pstates(
    *,
    ioreg_bytes: bytes | None = None,
    platform: str | None = None,
    allow_subprocess: bool = True,
) -> GPUPStateTable:
    """Discover this Mac's live GPU P-state table from IORegistry ``pmgr``.

    Works completely unprivileged on all Apple Silicon Macs. Returns an empty
    ``GPUPStateTable`` on non-macOS hosts, when ``allow_subprocess=False`` and
    no ``ioreg_bytes`` were supplied, or if IORegistry cannot be read.
    """

    effective_platform = sys.platform if platform is None else platform
    if ioreg_bytes is None:
        if effective_platform != "darwin" or not allow_subprocess:
            return _EMPTY_PSTATE_TABLE
        try:
            proc = subprocess.run(
                ["/usr/sbin/ioreg", "-ar", "-d", "2", "-c", "AppleARMIODevice"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                return _EMPTY_PSTATE_TABLE
            ioreg_bytes = proc.stdout
        except Exception:
            return _EMPTY_PSTATE_TABLE

    try:
        parsed = plistlib.loads(ioreg_bytes)
    except Exception:
        return _EMPTY_PSTATE_TABLE

    pmgr_nodes = _walk_ioreg_for_pmgr(parsed)
    # Canonical GPU DVFS property across M1/M2/M3/M4/M5 is voltage-states9.
    # Keep voltage-states31 / voltage-states14 strictly as secondary fallbacks.
    candidate_props = ("voltage-states9", "voltage-states31", "voltage-states14")
    for prop in candidate_props:
        for node in pmgr_nodes:
            raw = node.get(prop)
            if isinstance(raw, (bytes, bytearray)):
                table = parse_voltage_states_bytes(raw, source_property=prop)
                if table.available:
                    return table
    return _EMPTY_PSTATE_TABLE


# ---------------------------------------------------------------------------
# Unprivileged live GPU clock reader (libIOReport.dylib via ctypes)
# ---------------------------------------------------------------------------


def _compute_weighted_gpu_freq_mhz(
    state_residencies: Sequence[tuple[str, int]],
    pstates: GPUPStateTable,
) -> tuple[int | None, float]:
    """Compute residency-weighted active GPU clock (MHz) and active ratio [0..1].

    Matches ``powermetrics`` "GPU HW active frequency":
    - Returns ``(weighted_mhz, active_ratio)`` when active residency > 0.
    - Returns ``(0, 0.0)`` when the GPU was 100% idle/clock-gated during the
      sampling window (positive total residency, zero active residency).
    - Returns ``(None, 0.0)`` when no usable residency data exists.
    """

    if not state_residencies or not pstates.available:
        return (None, 0.0)
    idle_res = 0
    active_res = 0
    weighted_sum = 0.0
    for state_name, residency in state_residencies:
        res = int(residency)
        if res <= 0:
            continue
        freq = pstates.freq_for_state_name(state_name)
        if freq is None:
            continue
        if freq == 0:
            idle_res += res
        else:
            active_res += res
            weighted_sum += freq * res
    total_res = idle_res + active_res
    if total_res <= 0:
        return (None, 0.0)
    if active_res <= 0:
        return (0, 0.0)
    return (int(round(weighted_sum / active_res)), active_res / total_res)


class IOReportGPUSampler:
    """Unprivileged Apple Silicon ``libIOReport.dylib`` GPU frequency sampler.

    Subscribes to ``GPU Stats`` / ``GPU Performance States`` (``GPUPH``) and
    computes residency-weighted active GPU frequency without sudo. Manages
    CoreFoundation ownership strictly so repeated calls never leak memory.
    """

    def __init__(self, pstates: GPUPStateTable | None = None) -> None:
        self._lock = threading.Lock()
        self._pstates = pstates
        self._initialized = False
        self._available = False
        self._cf: Any = None
        self._ior: Any = None
        self._sub: Any = None
        self._sub_channels: Any = None
        self._channels_key: Any = None
        self._prev_sample: Any = None

    def _cf_str(self, text: str) -> Any:
        return self._cf.CFStringCreateWithCString(None, text.encode("utf-8"), 0x08000100)

    def _py_str(self, cf_ref: Any) -> str:
        if not cf_ref:
            return ""
        buf = ctypes.create_string_buffer(256)
        if self._cf.CFStringGetCString(cf_ref, buf, 256, 0x08000100):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def _init_locked(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True
        if sys.platform != "darwin":
            return False
        if self._pstates is None:
            self._pstates = discover_gpu_pstates()
        if not self._pstates.available:
            return False
        try:
            cf = ctypes.CDLL(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            ior_path = ctypes.util.find_library("IOReport") or "/usr/lib/libIOReport.dylib"
            ior = ctypes.CDLL(ior_path)

            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

            ior.IOReportCopyChannelsInGroup.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
            ior.IOReportCreateSubscription.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSubscription.restype = ctypes.c_void_p
            ior.IOReportCreateSamples.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamples.restype = ctypes.c_void_p
            ior.IOReportCreateSamplesDelta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
            ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
            ior.IOReportStateGetCount.argtypes = [ctypes.c_void_p]
            ior.IOReportStateGetCount.restype = ctypes.c_int32
            ior.IOReportStateGetNameForIndex.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportStateGetNameForIndex.restype = ctypes.c_void_p
            ior.IOReportStateGetResidency.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportStateGetResidency.restype = ctypes.c_int64

            self._cf = cf
            self._ior = ior

            grp = self._cf_str("GPU Stats")
            subgrp = self._cf_str("GPU Performance States")
            if not grp or not subgrp:
                if grp:
                    cf.CFRelease(grp)
                if subgrp:
                    cf.CFRelease(subgrp)
                return False

            chans = None
            try:
                chans = ior.IOReportCopyChannelsInGroup(grp, subgrp, 0, 0, 0)
                if not chans:
                    return False
                sub_ch = ctypes.c_void_p()
                sub = ior.IOReportCreateSubscription(None, chans, ctypes.byref(sub_ch), 0, None)
                if not sub or not sub_ch.value:
                    if sub:
                        cf.CFRelease(sub)
                    if sub_ch.value:
                        cf.CFRelease(sub_ch.value)
                    return False
                first_sample = ior.IOReportCreateSamples(sub, sub_ch.value, None)
                if not first_sample:
                    cf.CFRelease(sub)
                    cf.CFRelease(sub_ch.value)
                    return False
                self._sub = sub
                self._sub_channels = sub_ch.value
                self._channels_key = self._cf_str("IOReportChannels")
                self._prev_sample = first_sample
                self._available = True
            finally:
                if chans:
                    cf.CFRelease(chans)
                cf.CFRelease(grp)
                cf.CFRelease(subgrp)
        except Exception:
            self._available = False
        return self._available

    @property
    def available(self) -> bool:
        with self._lock:
            return self._init_locked()

    def _extract_residencies_from_delta(self, delta: Any) -> list[tuple[str, int]]:
        arr = self._cf.CFDictionaryGetValue(delta, self._channels_key)
        if not arr:
            return []
        count = int(self._cf.CFArrayGetCount(arr))
        for idx in range(count):
            elem = self._cf.CFArrayGetValueAtIndex(arr, idx)
            chan_name = self._py_str(self._ior.IOReportChannelGetChannelName(elem))
            if chan_name and chan_name != "GPUPH" and count > 1:
                continue
            state_count = int(self._ior.IOReportStateGetCount(elem))
            if state_count <= 0:
                continue
            residencies: list[tuple[str, int]] = []
            for j in range(state_count):
                s_name = self._py_str(self._ior.IOReportStateGetNameForIndex(elem, j))
                s_res = int(self._ior.IOReportStateGetResidency(elem, j))
                residencies.append((s_name, s_res))
            if residencies:
                return residencies
        return []

    def sample_since_last(
        self,
        *,
        pstates: GPUPStateTable | None = None,
    ) -> tuple[int | None, float | None]:
        """Non-blocking delta sample against the previous IOReport snapshot."""
        with self._lock:
            if not self._init_locked():
                return (None, None)
            table = pstates or self._pstates
            if table is None or not table.available or not self._prev_sample:
                return (None, None)
            now_sample = self._ior.IOReportCreateSamples(self._sub, self._sub_channels, None)
            if not now_sample:
                return (None, None)
            delta = self._ior.IOReportCreateSamplesDelta(self._prev_sample, now_sample, None)
            if not delta:
                self._cf.CFRelease(now_sample)
                return (None, None)
            try:
                residencies = self._extract_residencies_from_delta(delta)
            finally:
                self._cf.CFRelease(delta)
            freq_mhz, active_ratio = _compute_weighted_gpu_freq_mhz(residencies, table)
            if freq_mhz is None:
                # Zero residency ticks elapsed (e.g. back-to-back microsecond reads);
                # keep the earlier baseline so the next read accumulates real ticks.
                self._cf.CFRelease(now_sample)
                return (None, None)
            self._cf.CFRelease(self._prev_sample)
            self._prev_sample = now_sample
            return (freq_mhz, active_ratio)

    def sample_window(
        self,
        window_s: float = 0.15,
        *,
        pstates: GPUPStateTable | None = None,
    ) -> tuple[int | None, float | None]:
        """Sample GPU active frequency over an explicit ``window_s`` interval."""
        with self._lock:
            if not self._init_locked():
                return (None, None)
            table = pstates or self._pstates
            if table is None or not table.available:
                return (None, None)
            s1 = self._ior.IOReportCreateSamples(self._sub, self._sub_channels, None)
            if not s1:
                return (None, None)
            try:
                time.sleep(max(0.01, float(window_s)))
                s2 = self._ior.IOReportCreateSamples(self._sub, self._sub_channels, None)
                if not s2:
                    return (None, None)
                try:
                    delta = self._ior.IOReportCreateSamplesDelta(s1, s2, None)
                    if not delta:
                        return (None, None)
                    try:
                        residencies = self._extract_residencies_from_delta(delta)
                    finally:
                        self._cf.CFRelease(delta)
                    # Advance baseline to s2 for subsequent non-blocking deltas.
                    if self._prev_sample:
                        self._cf.CFRelease(self._prev_sample)
                    self._prev_sample = s2
                    s2 = None
                finally:
                    if s2:
                        self._cf.CFRelease(s2)
            finally:
                self._cf.CFRelease(s1)
            freq_mhz, active_ratio = _compute_weighted_gpu_freq_mhz(residencies, table)
            return (freq_mhz, active_ratio)

    def close(self) -> None:
        """Release all CoreFoundation handles cleanly."""
        with self._lock:
            cf = self._cf
            if cf is not None:
                for attr in ("_prev_sample", "_channels_key", "_sub_channels", "_sub"):
                    ref = getattr(self, attr, None)
                    if ref:
                        try:
                            cf.CFRelease(ref)
                        except Exception:
                            pass
                        setattr(self, attr, None)
            self._available = False
            self._initialized = False


_DEFAULT_GPU_SAMPLER_LOCK = threading.Lock()
_DEFAULT_GPU_SAMPLER: IOReportGPUSampler | None = None


def _default_gpu_sampler(pstates: GPUPStateTable | None = None) -> IOReportGPUSampler:
    global _DEFAULT_GPU_SAMPLER
    with _DEFAULT_GPU_SAMPLER_LOCK:
        if _DEFAULT_GPU_SAMPLER is None:
            _DEFAULT_GPU_SAMPLER = IOReportGPUSampler(pstates=pstates)
        return _DEFAULT_GPU_SAMPLER


def sample_gpu_freq_mhz(
    window_s: float = 0.15,
    *,
    pstates: GPUPStateTable | None = None,
) -> int | None:
    """Read live GPU active frequency in MHz unprivileged via ``libIOReport.dylib``.

    Returns:
    - Positive ``int`` MHz when GPU was active during ``window_s``.
    - ``0`` when GPU was 100% idle/clock-gated during ``window_s``.
    - ``None`` on non-macOS or when ``IOReport`` / P-state discovery is unavailable.
    """

    if sys.platform != "darwin":
        return None
    table = pstates if pstates is not None else discover_gpu_pstates()
    if not table.available:
        return None
    sampler = _default_gpu_sampler(pstates=table)
    freq_mhz, _active = sampler.sample_window(window_s=window_s, pstates=table)
    return freq_mhz


# ---------------------------------------------------------------------------
# Unprivileged thermal & fan telemetry (AppleSMC -> thermalforge -> IOHID)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThermalTelemetry:
    """Point-in-time die temperature and fan telemetry snapshot."""

    die_temp_c: float | None
    fan_rpm: int | None
    fan_count: int | None
    fan_min_rpm: int | None
    fan_max_rpm: int | None
    fan_mode: str | None
    temp_sensor: str | None
    source: str
    gpu_temp_avg_c: float | None = None
    gpu_power_w: float | None = None


class _SMCKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("vers", ctypes.c_uint8 * 6),
        ("pLimitData", ctypes.c_uint8 * 16),
        ("keyInfo_dataSize", ctypes.c_uint32),
        ("keyInfo_dataType", ctypes.c_uint32),
        ("keyInfo_dataAttributes", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8 * 3),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8),
        ("_pad2", ctypes.c_uint8),
        ("data32", ctypes.c_uint32),
        ("bytes", ctypes.c_uint8 * 32),
    ]


def _decode_smc_numeric(dtype: str, raw: bytes) -> float | None:
    if dtype == "flt " and len(raw) == 4:
        val = struct.unpack("<f", raw)[0]
        return val if math.isfinite(val) else None
    if dtype == "ioft" and len(raw) == 8:
        val = struct.unpack("<q", raw)[0] / 65536.0
        return val if math.isfinite(val) else None
    if dtype == "sp78" and len(raw) == 2:
        return struct.unpack(">h", raw)[0] / 256.0
    if dtype == "fpe2" and len(raw) == 2:
        return struct.unpack(">H", raw)[0] / 4.0
    if dtype == "ui8 " and len(raw) == 1:
        return float(raw[0])
    if dtype == "ui16" and len(raw) == 2:
        return float(struct.unpack(">H", raw)[0])
    return None


def _read_applesmc_telemetry() -> ThermalTelemetry | None:
    """Read fans and SoC/GPU die temps directly from ``AppleSMC`` without sudo."""
    if sys.platform != "darwin":
        return None
    try:
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        iokit.IOServiceMatching.restype = ctypes.c_void_p
        iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
        iokit.IOServiceOpen.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        iokit.IOServiceOpen.restype = ctypes.c_int32
        iokit.IOServiceClose.argtypes = [ctypes.c_uint32]
        iokit.IOServiceClose.restype = ctypes.c_int32
        iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
        iokit.IOObjectRelease.restype = ctypes.c_int32
        iokit.IOConnectCallStructMethod.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        iokit.IOConnectCallStructMethod.restype = ctypes.c_int32
        libc.mach_task_self.restype = ctypes.c_uint32

        svc = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"AppleSMC"))
        if not svc:
            return None
        conn = ctypes.c_uint32(0)
        try:
            kr = iokit.IOServiceOpen(svc, libc.mach_task_self(), 0, ctypes.byref(conn))
            if kr != 0 or not conn.value:
                return None

            def read_key(key_name: str) -> float | None:
                if len(key_name) != 4:
                    return None
                code = struct.unpack(">I", key_name.encode("ascii"))[0]
                inp = _SMCKeyData()
                out = _SMCKeyData()
                inp.key = code
                inp.data8 = 9  # kSMCGetKeyInfo
                out_sz = ctypes.c_size_t(ctypes.sizeof(out))
                if (
                    iokit.IOConnectCallStructMethod(
                        conn.value,
                        2,
                        ctypes.byref(inp),
                        ctypes.sizeof(inp),
                        ctypes.byref(out),
                        ctypes.byref(out_sz),
                    )
                    != 0
                    or out.result != 0
                ):
                    return None
                size = int(out.keyInfo_dataSize)
                if size <= 0 or size > 32:
                    return None
                dtype = struct.pack(">I", out.keyInfo_dataType).decode("ascii", errors="replace")
                inp2 = _SMCKeyData()
                out2 = _SMCKeyData()
                inp2.key = code
                inp2.keyInfo_dataSize = size
                inp2.data8 = 5  # kSMCReadKey
                out_sz2 = ctypes.c_size_t(ctypes.sizeof(out2))
                if (
                    iokit.IOConnectCallStructMethod(
                        conn.value,
                        2,
                        ctypes.byref(inp2),
                        ctypes.sizeof(inp2),
                        ctypes.byref(out2),
                        ctypes.byref(out_sz2),
                    )
                    != 0
                    or out2.result != 0
                ):
                    return None
                return _decode_smc_numeric(dtype, bytes(out2.bytes[:size]))

            fnum_raw = read_key("FNum")
            fan_count = int(round(fnum_raw)) if fnum_raw is not None and fnum_raw >= 0 else None
            actual_rpms: list[int] = []
            min_rpms: list[int] = []
            max_rpms: list[int] = []
            fan_modes: list[int] = []
            if fan_count is not None:
                for idx in range(min(fan_count, 4)):
                    ac = read_key(f"F{idx}Ac")
                    mn = read_key(f"F{idx}Mn")
                    mx = read_key(f"F{idx}Mx")
                    md = read_key(f"F{idx}md")
                    if ac is not None and 0.0 <= ac <= 20000.0:
                        actual_rpms.append(int(round(ac)))
                    if mn is not None and 0.0 < mn <= 20000.0:
                        min_rpms.append(int(round(mn)))
                    if mx is not None and 0.0 < mx <= 20000.0:
                        max_rpms.append(int(round(mx)))
                    if md is not None:
                        fan_modes.append(int(round(md)))

            temp_readings: dict[str, float] = {}
            for key in (*_SMC_GPU_TEMP_KEYS, *_SMC_SOC_TEMP_KEYS):
                val = read_key(key)
                if val is not None and _VALID_TEMP_MIN_C <= val <= _VALID_TEMP_MAX_C:
                    temp_readings[key] = float(val)

            die_temp_c: float | None = None
            temp_sensor: str | None = None
            gpu_temp_avg_c: float | None = None
            if temp_readings:
                temp_sensor = max(temp_readings, key=temp_readings.__getitem__)
                die_temp_c = round(temp_readings[temp_sensor], 2)
                gpu_vals = [
                    val
                    for key, val in temp_readings.items()
                    if key in _SMC_GPU_TEMP_KEYS
                ]
                if gpu_vals:
                    gpu_temp_avg_c = round(sum(gpu_vals) / len(gpu_vals), 2)

            fan_rpm: int | None = None
            if actual_rpms:
                fan_rpm = int(round(sum(actual_rpms) / len(actual_rpms)))
            elif fan_count == 0:
                fan_rpm = 0

            fan_mode_str: str | None = None
            if fan_modes:
                fan_mode_str = "manual" if any(m != 0 for m in fan_modes) else "auto"

            if die_temp_c is None and fan_count is None:
                return None

            return ThermalTelemetry(
                die_temp_c=die_temp_c,
                fan_rpm=fan_rpm,
                fan_count=fan_count,
                fan_min_rpm=min(min_rpms) if min_rpms else None,
                fan_max_rpm=max(max_rpms) if max_rpms else None,
                fan_mode=fan_mode_str,
                temp_sensor=temp_sensor,
                source="applesmc",
                gpu_temp_avg_c=gpu_temp_avg_c,
            )
        finally:
            if conn.value:
                iokit.IOServiceClose(conn.value)
            iokit.IOObjectRelease(svc)
    except Exception:
        return None


def _read_iohid_die_temp_c() -> tuple[float | None, str | None]:
    """Unprivileged fallback die-temp reader using ``IOHIDEventSystemClient``."""
    if sys.platform != "darwin":
        return (None, None)
    try:
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        k_utf8 = 0x08000100
        k_cf_sint32 = 3

        cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFNumberCreate.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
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
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        iokit.IOHIDEventSystemClientCreate.argtypes = [ctypes.c_void_p]
        iokit.IOHIDEventSystemClientCreate.restype = ctypes.c_void_p
        iokit.IOHIDEventSystemClientSetMatching.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        iokit.IOHIDEventSystemClientSetMatching.restype = None
        iokit.IOHIDEventSystemClientCopyServices.argtypes = [ctypes.c_void_p]
        iokit.IOHIDEventSystemClientCopyServices.restype = ctypes.c_void_p
        iokit.IOHIDServiceClientCopyProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        iokit.IOHIDServiceClientCopyProperty.restype = ctypes.c_void_p
        iokit.IOHIDServiceClientCopyEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
        ]
        iokit.IOHIDServiceClientCopyEvent.restype = ctypes.c_void_p
        iokit.IOHIDEventGetFloatValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        iokit.IOHIDEventGetFloatValue.restype = ctypes.c_double

        def cfstr(s: str) -> Any:
            return cf.CFStringCreateWithCString(None, s.encode("utf-8"), k_utf8)

        def pystr(ref: Any) -> str:
            if not ref:
                return ""
            buf = ctypes.create_string_buffer(256)
            if cf.CFStringGetCString(ref, buf, 256, k_utf8):
                return buf.value.decode("utf-8", errors="replace")
            return ""

        k_key_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
        k_val_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
        matching = cf.CFDictionaryCreateMutable(
            None, 2, ctypes.byref(k_key_cb), ctypes.byref(k_val_cb)
        )
        page_key = cfstr("PrimaryUsagePage")
        usage_key = cfstr("PrimaryUsage")
        product_key = cfstr("Product")
        page_num = cf.CFNumberCreate(
            None, k_cf_sint32, ctypes.byref(ctypes.c_int32(0xFF00))
        )
        usage_num = cf.CFNumberCreate(None, k_cf_sint32, ctypes.byref(ctypes.c_int32(5)))
        client = None
        services = None
        try:
            cf.CFDictionarySetValue(matching, page_key, page_num)
            cf.CFDictionarySetValue(matching, usage_key, usage_num)
            client = iokit.IOHIDEventSystemClientCreate(None)
            if not client:
                return (None, None)
            iokit.IOHIDEventSystemClientSetMatching(client, matching)
            services = iokit.IOHIDEventSystemClientCopyServices(client)
            if not services:
                return (None, None)

            count = int(cf.CFArrayGetCount(services))
            die_temps: list[tuple[str, float]] = []
            fallback_temps: list[tuple[str, float]] = []
            k_event_temp = 15
            k_field_temp = 15 << 16
            for i in range(count):
                svc = cf.CFArrayGetValueAtIndex(services, i)
                name_ref = iokit.IOHIDServiceClientCopyProperty(svc, product_key)
                name = pystr(name_ref) if name_ref else ""
                if name_ref:
                    cf.CFRelease(name_ref)
                ev = iokit.IOHIDServiceClientCopyEvent(svc, k_event_temp, 0, 0)
                if not ev:
                    continue
                try:
                    val = float(iokit.IOHIDEventGetFloatValue(ev, k_field_temp))
                finally:
                    cf.CFRelease(ev)
                if not math.isfinite(val) or not (
                    _VALID_TEMP_MIN_C <= val <= _VALID_TEMP_MAX_C
                ):
                    continue
                low = name.lower()
                if "tdev" in low or "tcal" in low:
                    continue
                if "tdie" in low or "gpu" in low or "soc" in low or "die" in low:
                    die_temps.append((name or "iohid_die", val))
                else:
                    fallback_temps.append((name or "iohid", val))

            pool = die_temps or fallback_temps
            if not pool:
                return (None, None)
            best_name, best_val = max(pool, key=lambda item: item[1])
            return (round(best_val, 2), best_name)
        finally:
            for ref in (services, client, usage_num, page_num, product_key, usage_key, page_key, matching):
                if ref:
                    try:
                        cf.CFRelease(ref)
                    except Exception:
                        pass
    except Exception:
        return (None, None)


_THERMALFORGE_NEGATIVE_CACHE_TTL_S = 60.0
_THERMALFORGE_CACHE_LOCK = threading.Lock()
_THERMALFORGE_NEGATIVE_UNTIL: float = 0.0


def _read_thermalforge_telemetry() -> ThermalTelemetry | None:
    """Read fans and die temp via ``mtplx.thermal.thermal_status()`` if available.

    Caches failed/unavailable lookups for at least ``_THERMALFORGE_NEGATIVE_CACHE_TTL_S``
    seconds so repeated polls never trigger a synchronous subprocess storm.
    """
    global _THERMALFORGE_NEGATIVE_UNTIL
    if sys.platform != "darwin":
        return None
    from mtplx import thermal as _thermal_guard

    if _thermal_guard.is_live_thermalforge_forbidden():
        return None
    now = time.monotonic()
    with _THERMALFORGE_CACHE_LOCK:
        if now < _THERMALFORGE_NEGATIVE_UNTIL:
            return None

    def _mark_negative() -> None:
        global _THERMALFORGE_NEGATIVE_UNTIL
        with _THERMALFORGE_CACHE_LOCK:
            _THERMALFORGE_NEGATIVE_UNTIL = (
                time.monotonic() + _THERMALFORGE_NEGATIVE_CACHE_TTL_S
            )

    try:
        import json as _json
        from mtplx import thermal as _thermal

        status = _thermal.thermal_status()
        if not status.get("ok"):
            _mark_negative()
            return None
        raw_stdout = (status.get("status") or {}).get("stdout") or ""
        parsed = _json.loads(raw_stdout)
        if not isinstance(parsed, dict):
            _mark_negative()
            return None

        fans_raw = parsed.get("fans") or []
        actual_rpms: list[int] = []
        min_rpms: list[int] = []
        max_rpms: list[int] = []
        modes: list[str] = []
        if isinstance(fans_raw, list):
            for entry in fans_raw:
                if not isinstance(entry, dict):
                    continue
                ac = entry.get("actual_rpm")
                mn = entry.get("min_rpm")
                mx = entry.get("max_rpm")
                md = entry.get("mode")
                if ac is not None:
                    try:
                        actual_rpms.append(int(round(float(ac))))
                    except (TypeError, ValueError):
                        pass
                if mn is not None:
                    try:
                        min_rpms.append(int(round(float(mn))))
                    except (TypeError, ValueError):
                        pass
                if mx is not None:
                    try:
                        max_rpms.append(int(round(float(mx))))
                    except (TypeError, ValueError):
                        pass
                if md:
                    modes.append(str(md).strip().lower())

        fan_count = len(fans_raw) if isinstance(fans_raw, list) else None
        fan_rpm = (
            int(round(sum(actual_rpms) / len(actual_rpms)))
            if actual_rpms
            else (0 if fan_count == 0 else None)
        )
        fan_mode = (
            "manual"
            if any(m not in ("auto", "system", "default") for m in modes)
            else ("auto" if modes else None)
        )

        temps_raw = parsed.get("temperatures") or {}
        readings: dict[str, float] = {}
        if isinstance(temps_raw, dict):
            for k, v in temps_raw.items():
                try:
                    c = float(v)
                except (TypeError, ValueError):
                    continue
                if _VALID_TEMP_MIN_C <= c <= _VALID_TEMP_MAX_C:
                    readings[str(k)] = c

        die_temp_c: float | None = None
        temp_sensor: str | None = None
        gpu_temp_avg_c: float | None = None
        if readings:
            preferred = {
                k: v
                for k, v in readings.items()
                if k.startswith(("Tg", "TC", "Tp"))
            }
            pool = preferred or readings
            temp_sensor = max(pool, key=pool.__getitem__)
            die_temp_c = round(pool[temp_sensor], 2)
            gpu_vals = [v for k, v in readings.items() if k.startswith("Tg")]
            if gpu_vals:
                gpu_temp_avg_c = round(sum(gpu_vals) / len(gpu_vals), 2)

        return ThermalTelemetry(
            die_temp_c=die_temp_c,
            fan_rpm=fan_rpm,
            fan_count=fan_count,
            fan_min_rpm=min(min_rpms) if min_rpms else None,
            fan_max_rpm=max(max_rpms) if max_rpms else None,
            fan_mode=fan_mode,
            temp_sensor=temp_sensor,
            source="thermalforge",
            gpu_temp_avg_c=gpu_temp_avg_c,
        )
    except Exception:
        _mark_negative()
        return None


def read_thermal_telemetry(*, allow_subprocess: bool = True) -> ThermalTelemetry:
    """Read live die temperature and fan telemetry without requiring sudo.

    Prefers direct unprivileged ``AppleSMC`` IOKit reads (< 0.5 ms, zero
    subprocesses), optionally falling back to ``thermalforge status`` when
    ``allow_subprocess`` is True, and finally ``IOHIDEventSystemClient``
    ``PMU tdie*`` for die temperature.
    """

    if sys.platform != "darwin":
        return ThermalTelemetry(
            die_temp_c=None,
            fan_rpm=None,
            fan_count=None,
            fan_min_rpm=None,
            fan_max_rpm=None,
            fan_mode=None,
            temp_sensor=None,
            source="unavailable",
        )

    smc = _read_applesmc_telemetry()
    if smc is not None and smc.die_temp_c is not None:
        return smc

    if allow_subprocess:
        tf = _read_thermalforge_telemetry()
        if tf is not None and (tf.die_temp_c is not None or tf.fan_rpm is not None):
            if smc is not None:
                return ThermalTelemetry(
                    die_temp_c=tf.die_temp_c if tf.die_temp_c is not None else smc.die_temp_c,
                    fan_rpm=smc.fan_rpm if smc.fan_rpm is not None else tf.fan_rpm,
                    fan_count=smc.fan_count if smc.fan_count is not None else tf.fan_count,
                    fan_min_rpm=smc.fan_min_rpm if smc.fan_min_rpm is not None else tf.fan_min_rpm,
                    fan_max_rpm=smc.fan_max_rpm if smc.fan_max_rpm is not None else tf.fan_max_rpm,
                    fan_mode=smc.fan_mode if smc.fan_mode is not None else tf.fan_mode,
                    temp_sensor=tf.temp_sensor or smc.temp_sensor,
                    source="applesmc+thermalforge",
                    gpu_temp_avg_c=(
                        tf.gpu_temp_avg_c
                        if tf.gpu_temp_avg_c is not None
                        else smc.gpu_temp_avg_c
                    ),
                )
            return tf

    hid_temp, hid_sensor = _read_iohid_die_temp_c()
    if smc is not None:
        return ThermalTelemetry(
            die_temp_c=hid_temp,
            fan_rpm=smc.fan_rpm,
            fan_count=smc.fan_count,
            fan_min_rpm=smc.fan_min_rpm,
            fan_max_rpm=smc.fan_max_rpm,
            fan_mode=smc.fan_mode,
            temp_sensor=hid_sensor,
            source="applesmc+iohid" if hid_temp is not None else smc.source,
        )
    if hid_temp is not None:
        return ThermalTelemetry(
            die_temp_c=hid_temp,
            fan_rpm=None,
            fan_count=None,
            fan_min_rpm=None,
            fan_max_rpm=None,
            fan_mode=None,
            temp_sensor=hid_sensor,
            source="iohid",
        )
    return ThermalTelemetry(
        die_temp_c=None,
        fan_rpm=None,
        fan_count=None,
        fan_min_rpm=None,
        fan_max_rpm=None,
        fan_mode=None,
        temp_sensor=None,
        source="unavailable",
    )


# ---------------------------------------------------------------------------
# Chassis & thermal class detection
# ---------------------------------------------------------------------------


def _sysctlbyname_str(name: str) -> str:
    """Read a macOS string sysctl in-process via ``libc.sysctlbyname`` (zero subprocesses)."""
    if sys.platform != "darwin":
        return ""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        libc.sysctlbyname.restype = ctypes.c_int
        key = name.encode("utf-8")
        size = ctypes.c_size_t(0)
        if libc.sysctlbyname(key, None, ctypes.byref(size), None, 0) != 0 or size.value <= 0:
            return ""
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctlbyname(key, buf, ctypes.byref(size), None, 0) != 0:
            return ""
        return buf.value.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _read_hw_model(*, allow_subprocess: bool = True) -> str:
    if sys.platform != "darwin":
        return ""
    in_proc = _sysctlbyname_str("hw.model")
    if in_proc:
        return in_proc
    if not allow_subprocess:
        return ""
    try:
        proc = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.model"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=1.5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _read_has_internal_battery(*, allow_subprocess: bool = True) -> bool | None:
    if sys.platform != "darwin" or not allow_subprocess:
        return None
    try:
        proc = subprocess.run(
            ["/usr/bin/pmset", "-g", "batt"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return "InternalBattery" in proc.stdout
    except Exception:
        return None


def detect_fan_count(*, allow_subprocess: bool = True) -> int | None:
    """Detect physical cooling fan count via unprivileged SMC / ThermalForge."""
    if sys.platform != "darwin":
        return None
    smc = _read_applesmc_telemetry()
    if smc is not None and smc.fan_count is not None:
        return smc.fan_count
    if allow_subprocess:
        tf = _read_thermalforge_telemetry()
        if tf is not None and tf.fan_count is not None:
            return tf.fan_count
    return None


def detect_chassis_class(
    *,
    platform: str | None = None,
    hw_model: str | None = None,
    has_battery: bool | None = None,
    fan_count: int | None = None,
    allow_subprocess: bool = True,
) -> str:
    """Classify host thermal chassis: ``macbook_pro``, ``macbook_air``,
    ``desktop_studio_mini``, or ``unknown``.
    """

    effective_platform = sys.platform if platform is None else platform
    if effective_platform != "darwin":
        return CHASSIS_UNKNOWN

    model = (
        _read_hw_model(allow_subprocess=allow_subprocess)
        if hw_model is None
        else hw_model
    ).strip()

    if model in _MACBOOK_AIR_MODELS or any(
        model.startswith(prefix) for prefix in _MACBOOK_AIR_MODEL_PREFIXES
    ):
        return CHASSIS_MACBOOK_AIR

    if model in _MACBOOK_PRO_MODELS or any(
        model.startswith(prefix) for prefix in _MACBOOK_PRO_MODEL_PREFIXES
    ):
        return CHASSIS_MACBOOK_PRO

    if model in _DESKTOP_MODELS or any(
        model.startswith(prefix) for prefix in _DESKTOP_MODEL_PREFIXES
    ):
        return CHASSIS_DESKTOP_STUDIO_MINI

    # Future or unrecognized Apple Silicon model IDs: infer from battery + fan presence.
    batt = (
        _read_has_internal_battery(allow_subprocess=allow_subprocess)
        if has_battery is None
        else has_battery
    )
    if batt is False:
        return CHASSIS_DESKTOP_STUDIO_MINI
    if batt is True:
        fans = (
            detect_fan_count(allow_subprocess=allow_subprocess)
            if fan_count is None
            else fan_count
        )
        if fans == 0:
            return CHASSIS_MACBOOK_AIR
        return CHASSIS_MACBOOK_PRO

    return CHASSIS_UNKNOWN


# ---------------------------------------------------------------------------
# Safe pmset High Power Mode controller (AC-only, restores prior setting)
# ---------------------------------------------------------------------------


def parse_pmset_ac_powermode(pmset_custom_output: str) -> int | None:
    """Extract the AC Power ``powermode`` integer from ``pmset -g custom`` output."""
    in_ac = False
    for raw_line in (pmset_custom_output or "").splitlines():
        line = raw_line.strip()
        if line.endswith(":"):
            in_ac = line.lower().startswith("ac power")
            continue
        if in_ac:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "powermode":
                try:
                    return int(parts[1])
                except ValueError:
                    return None
    return None


OVERDRIVE_POWER_BACKUP_PATH = Path.home() / ".mtplx" / "overdrive-power-backup.json"


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno == errno.EPERM


class PowerModeController:
    """Safely manages macOS AC High Power Mode (``pmset -c powermode 2``).

    - Never touches battery power mode.
    - Only acts when the Mac advertises ``highpowermode`` in ``pmset -g cap``.
    - Records the prior AC power mode before changing it, persists it atomically
      to ``~/.mtplx/overdrive-power-backup.json`` to survive ``SIGKILL``, and
      restores that exact value on step-down, emergency release, exit, or
      subsequent daemon startup after a crash.
    - Uses ``sudo -n`` strictly so it never blocks waiting for a password.
    """

    def __init__(
        self,
        *,
        log: Callable[[str], None] | None = None,
        backup_path: str | Path | None = None,
        recover_on_init: bool = True,
    ) -> None:
        self._log = log
        self._lock = threading.Lock()
        self._supported: bool | None = None
        self._saved_ac_powermode: int | None = None
        self._mutated = False
        self._high_power_active = False
        self._last_error: str | None = None
        self._backup_path = (
            Path(backup_path).expanduser()
            if backup_path is not None
            else OVERDRIVE_POWER_BACKUP_PATH
        )
        if recover_on_init:
            self.recover_orphaned_backup()

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def high_power_active(self) -> bool:
        with self._lock:
            return bool(self._high_power_active)

    def _emit(self, msg: str) -> None:
        if self._log is not None:
            try:
                self._log(msg)
            except Exception:
                pass

    def _write_backup_locked(self, saved_mode: int) -> bool:
        """Atomically write and fsync the crash-recovery journal.

        Fail-closed: returns ``True`` only when the backup record has been
        flushed, fsynced, and atomically replaced on disk. Returns ``False``
        (removing any partial temp file and recording ``self.last_error``) on
        any error so callers refuse to mutate ``pmset``.
        """
        tmp_path: Path | None = None
        try:
            self._backup_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._backup_path.with_name(
                f".{self._backup_path.name}.{os.getpid()}.tmp"
            )
            payload = {
                "saved_ac_powermode": int(saved_mode),
                "pid": os.getpid(),
                "updated_at": time.time(),
            }
            encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
            with open(tmp_path, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._backup_path)
            tmp_path = None
            dir_fd = os.open(str(self._backup_path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            self._last_error = None
            return True
        except Exception as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            msg = (
                f"Failed to persist AC powermode recovery journal "
                f"({self._backup_path}): {exc}; refused AC High Power Mode."
            )
            self._last_error = msg
            self._emit(f"[overdrive] {msg}")
            return False

    def _remove_backup_locked(self) -> None:
        try:
            self._backup_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _read_backup_locked(self) -> dict[str, Any] | None:
        if not self._backup_path.is_file():
            return None
        try:
            raw = json.loads(self._backup_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            saved = raw.get("saved_ac_powermode")
            if not isinstance(saved, int) or isinstance(saved, bool):
                return None
            return raw
        except Exception:
            return None

    def _apply_pmset_ac_powermode_locked(self, target: int) -> bool:
        if sys.platform != "darwin":
            return False
        from mtplx import thermal as _thermal

        if _thermal.is_live_thermalforge_forbidden():
            self._last_error = (
                "Refused live pmset mutation: MTPLX_THERMALFORGE_FORBID_LIVE is set."
            )
            return False
        try:
            proc = subprocess.run(
                ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", str(int(target))],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3.0,
                check=False,
            )
            ok = proc.returncode == 0
            _thermal.append_thermal_control_log(
                caller="overdrive.power_mode",
                action=f"pmset_ac_powermode:{int(target)}",
                use_sudo=True,
                rc=proc.returncode,
                mode_after=f"powermode_{int(target)}" if ok else None,
            )
            return ok
        except Exception:
            _thermal.append_thermal_control_log(
                caller="overdrive.power_mode",
                action=f"pmset_ac_powermode:{int(target)}",
                use_sudo=True,
                rc=None,
                mode_after=None,
            )
            return False

    def _recover_backup_locked(self, *, allow_current_pid: bool = False) -> bool:
        if not self._backup_path.is_file():
            return True
        record = self._read_backup_locked()
        if record is None:
            # Corrupt/unreadable backup file: remove so it never blocks future runs.
            self._remove_backup_locked()
            return True
        owner_pid = record.get("pid")
        if (
            isinstance(owner_pid, int)
            and not isinstance(owner_pid, bool)
            and owner_pid > 0
            and (owner_pid != os.getpid() or not allow_current_pid)
            and _pid_is_alive(owner_pid)
        ):
            # Another live daemon owns this backup; do not clobber its active state.
            return True
        target = int(record["saved_ac_powermode"])
        ok = self._apply_pmset_ac_powermode_locked(target)
        if ok:
            self._emit(
                f"[overdrive] recovered orphaned AC powermode backup -> restored powermode={target}"
            )
            self._remove_backup_locked()
        else:
            self._emit(
                f"[overdrive] failed to restore orphaned AC powermode={target}; keeping backup for retry"
            )
        return ok

    def recover_orphaned_backup(self) -> bool:
        """Restore AC powermode from an orphaned backup left behind by ``SIGKILL``."""
        with self._lock:
            if not self._backup_path.is_file():
                return True
            return self._recover_backup_locked(allow_current_pid=False)

    def supports_high_power_mode(self) -> bool:
        with self._lock:
            if self._supported is not None:
                return self._supported
            if sys.platform != "darwin":
                self._supported = False
                return False
            try:
                proc = subprocess.run(
                    ["/usr/bin/pmset", "-g", "cap"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                self._supported = proc.returncode == 0 and "highpowermode" in proc.stdout.lower()
            except Exception:
                self._supported = False
            return self._supported

    def read_ac_powermode(self) -> int | None:
        if sys.platform != "darwin":
            return None
        try:
            proc = subprocess.run(
                ["/usr/bin/pmset", "-g", "custom"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return parse_pmset_ac_powermode(proc.stdout)
        except Exception:
            return None

    def enable_high_power_mode(self) -> bool:
        if not self.supports_high_power_mode():
            return False
        with self._lock:
            self._last_error = None
            if self._mutated:
                self._high_power_active = True
                return True
            current = self.read_ac_powermode()
            if current == 2:
                # User already had High Power Mode active on AC; do not clobber on exit.
                self._high_power_active = True
                return True
            if current is None:
                return False
            # Persist and fsync the recovery journal atomically BEFORE mutating
            # pmset. Strictly fail-closed: if the journal cannot be persisted,
            # refuse to modify power mode so a crash/SIGKILL can never strand
            # AC powermode without a durable restore record.
            if not self._write_backup_locked(current):
                return False
            if not self._apply_pmset_ac_powermode_locked(2):
                self._remove_backup_locked()
                self._emit(
                    "[overdrive] AC High Power Mode not applied (passwordless pmset unavailable)"
                )
                return False
            self._saved_ac_powermode = current
            self._mutated = True
            self._high_power_active = True
            self._last_error = None
            self._emit(
                f"[overdrive] AC High Power Mode enabled (saved prior powermode={current})"
            )
            return True

    def restore(self) -> bool:
        with self._lock:
            if not self._mutated or self._saved_ac_powermode is None:
                self._high_power_active = False
                if self._backup_path.is_file():
                    return self._recover_backup_locked(allow_current_pid=True)
                return True
            target = int(self._saved_ac_powermode)
            ok = self._apply_pmset_ac_powermode_locked(target)
            if ok:
                self._emit(f"[overdrive] restored AC powermode={target}")
                self._mutated = False
                self._high_power_active = target == 2
                self._saved_ac_powermode = None
                self._remove_backup_locked()
            return ok


# ---------------------------------------------------------------------------
# Default fan control adapter (reusing mtplx.thermal helpers safely)
# ---------------------------------------------------------------------------


def _default_fan_controller_available(*, allow_subprocess: bool = True) -> bool:
    if sys.platform != "darwin":
        return False
    if not allow_subprocess:
        return bool(
            shutil.which("thermalforge")
            or shutil.which("tgpro")
            or shutil.which("tgpro-cli")
            or any(
                os.path.isfile(path) and os.access(path, os.X_OK)
                for path in (
                    "/opt/homebrew/bin/thermalforge",
                    "/usr/local/bin/thermalforge",
                )
            )
        )
    try:
        from mtplx import thermal as _thermal

        det = _thermal._resolve_live_detection(_thermal.detect_thermal_control())
        return bool(det.get("available"))
    except Exception:
        return False


def _default_fan_setter(target: str | int) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        from mtplx import thermal as _thermal

        if _thermal.is_live_thermalforge_forbidden():
            return False
        if target == "max":
            res = _thermal.set_thermal_profile_verified(
                "max",
                settle_seconds=0.3,
                require_actual_ramp=False,
            )
            return bool(res.get("ok"))
        if target == "auto":
            res = _thermal.restore_thermal_profile_verified(
                settle_timeout_s=3.0,
                poll_interval_s=0.3,
            )
            if res.get("ok"):
                return True
            fallback = _thermal.set_thermal_profile("silent")
            return bool(fallback.get("ok"))
        if isinstance(target, int):
            res = _thermal.set_fan_rpm(target)
            return bool(res.get("ok"))
        return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Closed-loop OverdriveGovernor
# ---------------------------------------------------------------------------


class OverdriveGovernor:
    """Closed-loop, hardware-agnostic Apple Silicon thermal headroom governor.

    Default mode is ``"off"`` (100% passive telemetry; zero hardware writes).
    In ``"balanced"`` or ``"max"`` mode on supported hardware, runs a closed-loop
    thermal monitor with EMA noise smoothing and automatic recovery:

    - EMA ``< 85.0 C``: ``normal``
    - EMA ``85.0 C`` to ``89.9 C``: ``step_down_mid`` (recovers below ``80.0 C``)
    - EMA ``90.0 C`` to ``92.9 C``: ``step_down_floor`` (recovers below ``82.0 C``)
    - EMA ``>= 93.0 C`` or raw spike ``>= 97.0 C``: ``emergency_released``
      (pauses AC High Power Mode, keeps fans pinned at max, and auto-recovers
      once cooled ``< 80.0 C`` continuously for ``30.0 s``)
    - Sensor failure ``> 10.0 s``: ``emergency_released`` (restores Apple
      default fans + power mode; auto-recovers after ``10.0 s`` of valid reads)
    """

    def __init__(
        self,
        mode: str = OVERDRIVE_MODE_OFF,
        *,
        pstates: GPUPStateTable | None = None,
        chassis_class: str | None = None,
        fan_controller_available: bool | None = None,
        telemetry_reader: Callable[[], ThermalTelemetry] | None = None,
        freq_reader: Callable[[], int | None] | None = None,
        fan_setter: Callable[[str | int], bool] | None = None,
        power_mode_controller: PowerModeController | None = None,
        clock: Callable[[], float] = time.monotonic,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        step_down_mid_c: float = TEMP_STEP_DOWN_MID_C,
        recover_from_mid_c: float = TEMP_RECOVER_FROM_MID_C,
        step_down_floor_c: float = TEMP_STEP_DOWN_FLOOR_C,
        recover_from_floor_c: float = TEMP_RECOVER_FROM_FLOOR_C,
        emergency_release_c: float = TEMP_EMERGENCY_RELEASE_C,
        hard_spike_release_c: float = TEMP_HARD_SPIKE_RELEASE_C,
        emergency_recover_c: float = TEMP_EMERGENCY_RECOVER_C,
        emergency_recovery_hold_s: float = EMERGENCY_RECOVERY_HOLD_S,
        sensor_failure_timeout_s: float = SENSOR_FAILURE_TIMEOUT_S,
        sensor_recovery_hold_s: float = SENSOR_RECOVERY_HOLD_S,
        temp_ema_alpha: float = TEMP_EMA_ALPHA,
        fan_reassert_interval_s: float = FAN_REASSERT_INTERVAL_S,
        thermal_pressure_reader: Callable[[], str] | None = None,
        gpu_power_reader: Callable[[], float | None] | None = None,
        pacing_enabled: bool | None = None,
        pacing_target_temp_c: float | None = None,
        pacing_target_gpu_w: float | None = None,
        pacing_max_ms: float | None = None,
        marker_path: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        on_restore: Callable[[str], None] | None = None,
        log: Callable[[str], None] | None = None,
        register_lifecycle_hooks: bool = True,
        platform: str | None = None,
        pin_max_fans: bool = False,
    ) -> None:
        env_map = os.environ if env is None else env
        self.mode = normalize_overdrive_mode(mode, strict=False)
        self._pin_max_fans = bool(pin_max_fans)
        self._platform = sys.platform if platform is None else platform
        self._clock = clock
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self.step_down_mid_c = float(step_down_mid_c)
        self.recover_from_mid_c = float(recover_from_mid_c)
        self.step_down_floor_c = float(step_down_floor_c)
        self.recover_from_floor_c = float(recover_from_floor_c)
        self.emergency_release_c = float(emergency_release_c)
        self.hard_spike_release_c = max(
            self.emergency_release_c, float(hard_spike_release_c)
        )
        self.emergency_recover_c = float(emergency_recover_c)
        self.emergency_recovery_hold_s = max(0.0, float(emergency_recovery_hold_s))
        self.sensor_failure_timeout_s = float(sensor_failure_timeout_s)
        self.sensor_recovery_hold_s = max(0.0, float(sensor_recovery_hold_s))
        alpha = float(temp_ema_alpha)
        self.temp_ema_alpha = (
            TEMP_EMA_ALPHA
            if not math.isfinite(alpha) or alpha <= 0.0
            else min(1.0, alpha)
        )
        self._fan_reassert_interval_s = max(5.0, float(fan_reassert_interval_s))
        self._thermal_pressure_reader = (
            thermal_pressure_reader or _read_cached_thermal_pressure
        )
        self._gpu_power_reader = gpu_power_reader
        self._pacing_enabled = (
            bool(pacing_enabled)
            if pacing_enabled is not None
            else _env_bool(env_map, THERMAL_PACING_ENV, default=False)
        )
        self._pacing_target_temp_c = (
            max(40.0, min(95.0, float(pacing_target_temp_c)))
            if pacing_target_temp_c is not None
            else _env_float(
                env_map,
                THERMAL_PACING_TARGET_TEMP_ENV,
                DEFAULT_PACING_TARGET_TEMP_C,
                lo=40.0,
                hi=95.0,
            )
        )
        self._pacing_target_gpu_w = (
            max(0.0, min(200.0, float(pacing_target_gpu_w)))
            if pacing_target_gpu_w is not None
            else _env_float(
                env_map,
                THERMAL_PACING_TARGET_GPU_W_ENV,
                DEFAULT_PACING_TARGET_GPU_W,
                lo=0.0,
                hi=200.0,
            )
        )
        self._pacing_max_ms = (
            _clamp_pacing_ms(pacing_max_ms)
            if pacing_max_ms is not None
            else _env_float(
                env_map,
                THERMAL_PACING_MAX_MS_ENV,
                DEFAULT_PACING_MAX_MS,
                lo=0.0,
                hi=MAX_PACING_DELAY_MS_HARD_CAP,
            )
        )
        self._marker_path = (
            Path(marker_path).expanduser() if marker_path is not None else None
        )
        self._on_restore = on_restore
        self._log = log
        self._register_lifecycle_hooks = bool(register_lifecycle_hooks)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._atexit_registered = False
        self._prev_sig_handlers: dict[int, Any] = {}

        # Hardware discovery (pure read-only, never fails; zero subprocesses in mode="off").
        self.pstates = (
            pstates
            if pstates is not None
            else discover_gpu_pstates(
                platform=self._platform,
                allow_subprocess=(self.mode != OVERDRIVE_MODE_OFF),
            )
        )
        if telemetry_reader is not None:
            self._telemetry_reader = telemetry_reader
        elif self._platform == "darwin":
            if self.mode == OVERDRIVE_MODE_OFF:
                # Default "off" mode uses unprivileged AppleSMC/IOHID ctypes reads
                # only so /health never spawns synchronous thermalforge subprocesses.
                self._telemetry_reader = lambda: read_thermal_telemetry(
                    allow_subprocess=False
                )
            else:
                self._telemetry_reader = read_thermal_telemetry
        else:
            self._telemetry_reader = self._unavailable_telemetry
        self._gpu_sampler: IOReportGPUSampler | None = None
        if freq_reader is not None:
            self._freq_reader: Callable[[], int | None] = freq_reader
        elif self._platform == "darwin" and self.pstates.available:
            self._gpu_sampler = IOReportGPUSampler(pstates=self.pstates)
            # Capture the initial IOReport baseline eagerly (non-blocking, ~1 ms)
            # so the very first /health poll has a real elapsed residency window.
            _ = self._gpu_sampler.available
            self._freq_reader = self._sample_gpu_freq_nonblocking
        else:
            self._freq_reader = lambda: None

        self._fan_setter = fan_setter or _default_fan_setter
        self._power_mode = power_mode_controller or PowerModeController(log=self._emit)

        initial_telemetry = self._safe_read_telemetry()
        self._die_temp_c: float | None = initial_telemetry.die_temp_c
        self._temp_ema_c: float | None = None
        self._gpu_temp_avg_c: float | None = initial_telemetry.gpu_temp_avg_c
        self._gpu_power_w: float | None = initial_telemetry.gpu_power_w
        self._temp_sensor: str | None = initial_telemetry.temp_sensor
        self._fan_rpm: int | None = initial_telemetry.fan_rpm
        self._fan_count: int | None = initial_telemetry.fan_count
        self._fan_min_rpm: int | None = initial_telemetry.fan_min_rpm
        self._fan_max_rpm: int | None = initial_telemetry.fan_max_rpm
        self._fan_mode: str | None = initial_telemetry.fan_mode
        self._gpu_freq_mhz: int | None = None
        self._gpu_active_ratio: float | None = None
        self._thermal_pressure: str = self._safe_read_thermal_pressure()
        self._last_telemetry_at: float | None = self._clock()

        self.chassis_class = (
            chassis_class
            if chassis_class is not None
            else detect_chassis_class(
                platform=self._platform,
                fan_count=self._fan_count,
                allow_subprocess=(self.mode != OVERDRIVE_MODE_OFF),
            )
        )
        self._fan_controller_available = (
            bool(fan_controller_available)
            if fan_controller_available is not None
            else _default_fan_controller_available(
                allow_subprocess=(self.mode != OVERDRIVE_MODE_OFF)
            )
        )
        self.supported, self.control_mode, self._capability_reason = self._assess_capability()
        self.reason: str | None = self._capability_reason

        # Closed-loop state.
        self._guard_state: str = GUARD_STATE_INACTIVE
        self._active_tier: str = ACTIVE_TIER_STOCK
        self._emergency_cause: str | None = None
        self._emergency_cool_since: float | None = None
        self._sensor_failure_since: float | None = None
        self._sensor_valid_since: float | None = None
        self._hw_mutated: bool = False
        self._last_fan_command: str | int | None = None
        self._last_fan_applied_at: float | None = None
        self._cooling_verified: bool = False
        self._high_power_active: bool = False
        self._restore_invoked: bool = False
        self._last_transition: dict[str, Any] | None = None
        self._transition_count: int = 0
        self._last_eval_ts: float | None = None

        # Stepped inter-round thermal pacing state (lock-free float read).
        self._pacing_delay_ms: float = 0.0
        self._pacing_rung: int = 0
        self._pacing_engaged_count: int = 0
        self._manual_pacing_override: bool = False

    @staticmethod
    def _unavailable_telemetry() -> ThermalTelemetry:
        return ThermalTelemetry(
            die_temp_c=None,
            fan_rpm=None,
            fan_count=None,
            fan_min_rpm=None,
            fan_max_rpm=None,
            fan_mode=None,
            temp_sensor=None,
            source="unavailable",
        )

    def _emit(self, message: str) -> None:
        if self._log is not None:
            try:
                self._log(message)
            except Exception:
                pass
        else:
            LOGGER.info("%s", message)

    def _safe_read_telemetry(self) -> ThermalTelemetry:
        try:
            reading = self._telemetry_reader()
            if isinstance(reading, ThermalTelemetry):
                return reading
        except Exception as exc:
            LOGGER.debug("Overdrive telemetry read failed: %s", exc)
        return self._unavailable_telemetry()

    def _safe_read_thermal_pressure(self) -> str:
        try:
            raw = self._thermal_pressure_reader()
            text = str(raw or "").strip().lower()
            return text or "unavailable"
        except Exception:
            return "unavailable"

    def _safe_read_gpu_power_w(self, telemetry: ThermalTelemetry | None = None) -> float | None:
        if self._gpu_power_reader is not None:
            try:
                val = self._gpu_power_reader()
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(float(val))
                    and float(val) >= 0.0
                ):
                    return float(val)
            except Exception:
                pass
        if telemetry is not None and telemetry.gpu_power_w is not None:
            val = telemetry.gpu_power_w
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                and float(val) >= 0.0
            ):
                return float(val)
        return None

    def _sample_gpu_freq_nonblocking(self) -> int | None:
        sampler = self._gpu_sampler
        if sampler is None:
            return None
        try:
            freq_mhz, active_ratio = sampler.sample_since_last(pstates=self.pstates)
            if active_ratio is not None and math.isfinite(float(active_ratio)):
                self._gpu_active_ratio = max(0.0, min(1.0, float(active_ratio)))
            return freq_mhz
        except Exception:
            return None

    def pacing_delay_ms(self) -> float:
        """Lock-free read of this governor's inter-round pacing delay (ms)."""
        return self._pacing_delay_ms

    def set_pacing_delay_ms(self, ms: float) -> float:
        """Explicitly set (or clear with ``0.0``) inter-round pacing delay (ms)."""
        clamped = _clamp_pacing_ms(ms)
        with self._lock:
            self._pacing_delay_ms = clamped
            self._manual_pacing_override = clamped > 0.0
            if clamped > 0.0:
                self._pacing_engaged_count += 1
            else:
                self._pacing_rung = 0
            _publish_active_pacing(self, clamped, claim=True)
        return clamped

    def _apply_auto_pacing_locked(
        self,
        smoothed_temp_c: float | None,
        *,
        gpu_power_w: float | None,
        pressure: str,
        guard_state: str,
    ) -> float:
        if self._manual_pacing_override:
            return self._pacing_delay_ms
        if (
            not self._pacing_enabled
            or self._pacing_max_ms <= 0.0
            or self.mode == OVERDRIVE_MODE_OFF
            or not self.supported
            or guard_state == GUARD_STATE_INACTIVE
            or (
                guard_state == GUARD_STATE_EMERGENCY_RELEASED
                and self._emergency_cause == "sensor_failure"
            )
        ):
            self._pacing_rung = 0
            self._pacing_delay_ms = 0.0
            if self.mode != OVERDRIVE_MODE_OFF:
                _publish_active_pacing(self, 0.0)
            return 0.0

        target_c = self._pacing_target_temp_c
        target_w = self._pacing_target_gpu_w
        release_c = target_c - PACING_RELEASE_HYSTERESIS_C

        temp_cool = smoothed_temp_c is not None and smoothed_temp_c <= release_c
        power_cool = (
            target_w <= 0.0
            or gpu_power_w is None
            or gpu_power_w <= (target_w * 0.9)
        )
        pressure_critical = pressure in ("trapping", "sleeping")

        if (
            guard_state != GUARD_STATE_EMERGENCY_RELEASED
            and temp_cool
            and power_cool
            and not pressure_critical
        ):
            self._pacing_rung = 0
            self._pacing_delay_ms = 0.0
            _publish_active_pacing(self, 0.0, claim=self._started)
            return 0.0

        temp_rung = 0
        if (
            guard_state == GUARD_STATE_EMERGENCY_RELEASED
            and self._emergency_cause == "overtemp_emergency"
            and (smoothed_temp_c is None or smoothed_temp_c > release_c)
        ):
            temp_rung = 4
        elif smoothed_temp_c is not None:
            delta_c = smoothed_temp_c - target_c
            for idx in range(len(_PACING_TEMP_OFFSETS_C), 0, -1):
                if delta_c >= _PACING_TEMP_OFFSETS_C[idx - 1]:
                    temp_rung = idx
                    break

        pressure_rung = 0
        if pressure_critical:
            pressure_rung = 4
        elif pressure == "heavy":
            if smoothed_temp_c is None or smoothed_temp_c > release_c:
                pressure_rung = 2
        elif pressure == "moderate":
            if smoothed_temp_c is not None and (smoothed_temp_c - target_c) >= -3.0:
                pressure_rung = 1

        power_rung = 0
        if target_w > 0.0 and gpu_power_w is not None and gpu_power_w > target_w:
            excess_w = gpu_power_w - target_w
            for idx in range(len(_PACING_POWER_OFFSETS_W), 0, -1):
                if excess_w > _PACING_POWER_OFFSETS_W[idx - 1]:
                    power_rung = idx
                    break

        desired_rung = max(temp_rung, pressure_rung, power_rung)
        prev_rung = self._pacing_rung
        if desired_rung >= prev_rung:
            next_rung = desired_rung
        else:
            # Hysteresis when stepping down between warm rungs (immediate drop
            # to 0.0 already occurred above once cooled <= target - 4.0 C).
            next_rung = prev_rung
            while next_rung > desired_rung:
                entry_c = target_c + _PACING_TEMP_OFFSETS_C[next_rung - 1]
                temp_below = (
                    smoothed_temp_c is None
                    or smoothed_temp_c <= (entry_c - PACING_STEP_DOWN_HYSTERESIS_C)
                )
                if temp_below and pressure_rung < next_rung and power_rung < next_rung:
                    next_rung -= 1
                else:
                    break

        self._pacing_rung = next_rung
        raw_ms = round(self._pacing_max_ms * _PACING_RUNG_FRACTIONS[next_rung], 2)
        delay_ms = _clamp_pacing_ms(raw_ms, cap=self._pacing_max_ms)
        self._pacing_delay_ms = delay_ms
        if delay_ms > 0.0:
            self._pacing_engaged_count += 1
        _publish_active_pacing(self, delay_ms, claim=self._started or delay_ms > 0.0)
        return delay_ms

    def _fans_pinned_max_locked(self) -> bool:
        if self._last_fan_command == "max":
            return True
        if (
            self._fan_mode == "manual"
            and self._fan_max_rpm is not None
            and self._fan_max_rpm > 0
            and self._fan_rpm is not None
            and self._fan_rpm >= int(round(self._fan_max_rpm * 0.85))
        ):
            return True
        return False

    def _guard_level_and_label_locked(self, fans_pinned_max: bool) -> tuple[str, str]:
        state = self._guard_state
        if state == GUARD_STATE_INACTIVE:
            if self.mode == OVERDRIVE_MODE_OFF:
                return ("inactive", "Off")
            if not self.supported:
                return ("inactive", "Telemetry only")
            return ("inactive", "Inactive")
        if state == GUARD_STATE_NORMAL:
            return ("nominal", "Active")
        if state == GUARD_STATE_STEP_DOWN_MID:
            return ("stepped_down", "Stepped down to Mid (High Power paused)")
        if state == GUARD_STATE_STEP_DOWN_FLOOR:
            return ("stepped_down", "Stepped down to Floor (Fans holding Max)")
        if state == GUARD_STATE_EMERGENCY_RELEASED:
            if self._emergency_cause == "sensor_failure":
                return ("tripped", "Sensor timeout - Back on Apple's defaults")
            if fans_pinned_max:
                return (
                    "high_power_paused_max_fans",
                    f"High Power paused (>={self.emergency_release_c:.0f} C) - Fans holding Max",
                )
            return ("tripped", "High Power paused - Back on Apple's defaults")
        return ("unknown", state.replace("_", " "))

    def _recovery_countdown_locked(self, now: float) -> float | None:
        if self._guard_state != GUARD_STATE_EMERGENCY_RELEASED:
            return None
        ref_now = (
            max(now, self._last_eval_ts)
            if self._last_eval_ts is not None
            else now
        )
        if self._emergency_cause == "overtemp_emergency":
            if self._emergency_cool_since is None:
                return None
            elapsed = max(0.0, ref_now - self._emergency_cool_since)
            return round(
                max(0.0, min(self.emergency_recovery_hold_s, self.emergency_recovery_hold_s - elapsed)),
                1,
            )
        if self._emergency_cause == "sensor_failure":
            if self._sensor_valid_since is None:
                return None
            elapsed = max(0.0, ref_now - self._sensor_valid_since)
            return round(
                max(0.0, min(self.sensor_recovery_hold_s, self.sensor_recovery_hold_s - elapsed)),
                1,
            )
        return None

    def _record_transition_locked(
        self,
        *,
        prev_state: str,
        next_state: str,
        ts: float,
        raw_temp_c: float | None,
        cause: str,
        pressure: str,
    ) -> None:
        self._transition_count += 1
        self._last_transition = {
            "from": prev_state,
            "to": next_state,
            "at": round(float(ts), 3),
            "raw_temp_c": round(raw_temp_c, 2) if raw_temp_c is not None else None,
            "ema_temp_c": (
                round(self._temp_ema_c, 2) if self._temp_ema_c is not None else None
            ),
            "cause": cause,
            "fans_pinned_max": self._fans_pinned_max_locked(),
            "thermal_pressure": pressure,
        }

    def _assess_capability(self) -> tuple[bool, str, str | None]:
        if self._platform != "darwin":
            return (
                False,
                CONTROL_MODE_TELEMETRY_ONLY,
                "Overdrive requires Apple Silicon macOS (non-macOS host detected).",
            )
        if self.chassis_class == CHASSIS_MACBOOK_AIR or self._fan_count == 0:
            return (
                False,
                CONTROL_MODE_TELEMETRY_ONLY,
                "Fanless chassis detected (MacBook Air); active thermal headroom control is unavailable (telemetry only).",
            )
        if not self._fan_controller_available:
            return (
                False,
                CONTROL_MODE_TELEMETRY_ONLY,
                "Fan controller (ThermalForge) is not available; running in telemetry-only mode.",
            )
        return (True, CONTROL_MODE_THERMAL_HEADROOM, None)

    @property
    def thermal_guard_state(self) -> str:
        with self._lock:
            return self._guard_state

    @property
    def active_tier(self) -> str:
        with self._lock:
            return self._active_tier

    @property
    def pin_max_fans(self) -> bool:
        with self._lock:
            return self._pin_max_fans

    def set_pin_max_fans(self, pinned: bool) -> bool:
        """Dynamically pin/unpin max fans while Overdrive owns fan control.

        When Balanced Overdrive is running, pinning max fans applies ``"max"``
        immediately and unpinning returns to the current guard state's balanced
        RPM curve. Returns True when the resulting fan state is verified (or
        when no hardware write is required).
        """
        want = bool(pinned)
        with self._lock:
            self._pin_max_fans = want
            if (
                self.mode == OVERDRIVE_MODE_OFF
                or not self.supported
                or self._guard_state in (GUARD_STATE_INACTIVE, GUARD_STATE_EMERGENCY_RELEASED)
            ):
                return True
            now = self._clock()
            if (
                want
                or self.mode == OVERDRIVE_MODE_MAX
                or self._guard_state == GUARD_STATE_STEP_DOWN_FLOOR
            ):
                ok = self._apply_fan_target_locked("max", now=now, force=want)
            elif self._guard_state == GUARD_STATE_STEP_DOWN_MID:
                rpm = self._balanced_rpm_for_fraction(BALANCED_STEP_DOWN_FAN_FRACTION)
                ok = self._apply_fan_target_locked(rpm, now=now, force=True)
            else:
                rpm = self._balanced_rpm_for_fraction(BALANCED_NORMAL_FAN_FRACTION)
                ok = self._apply_fan_target_locked(rpm, now=now, force=True)
            if not ok:
                self.reason = (
                    "Failed to apply max fan pin."
                    if want
                    else "Failed to restore balanced fan speed after unpinning max fans."
                )
            elif self._guard_state != GUARD_STATE_EMERGENCY_RELEASED:
                self.reason = None
            return ok

    def _tier_for_guard_state(self, guard_state: str) -> str:
        if self.mode == OVERDRIVE_MODE_OFF or not self.supported:
            return ACTIVE_TIER_STOCK
        if guard_state == GUARD_STATE_NORMAL:
            return (
                ACTIVE_TIER_MAX
                if self.mode == OVERDRIVE_MODE_MAX
                else ACTIVE_TIER_MID
            )
        if guard_state == GUARD_STATE_STEP_DOWN_MID:
            return ACTIVE_TIER_MID
        if guard_state == GUARD_STATE_STEP_DOWN_FLOOR:
            return ACTIVE_TIER_FLOOR
        return ACTIVE_TIER_STOCK

    def _balanced_rpm_for_fraction(self, fraction: float) -> int:
        max_rpm = self._fan_max_rpm
        min_rpm = self._fan_min_rpm
        if max_rpm is not None and max_rpm > 0:
            target = int(round(max_rpm * fraction))
            if min_rpm is not None and min_rpm > 0:
                target = max(min_rpm, target)
            return min(max_rpm, target)
        # Fallback if hardware fan capacity was unreadable.
        return int(round(6000 * fraction))

    def _apply_fan_target_locked(
        self,
        target: str | int,
        *,
        now: float | None = None,
        force: bool = False,
    ) -> bool:
        ts = self._clock() if now is None else float(now)
        if not force and target == self._last_fan_command:
            if (
                target == "auto"
                or self._last_fan_applied_at is None
                or (ts - self._last_fan_applied_at) < self._fan_reassert_interval_s
            ):
                return True
        try:
            ok = bool(self._fan_setter(target))
        except Exception as exc:
            self._emit(f"[overdrive] fan command {target!r} failed: {exc}")
            return False
        if ok:
            self._last_fan_command = target
            self._last_fan_applied_at = ts
            if target != "auto":
                self._hw_mutated = True
                self._fan_mode = "manual"
            else:
                self._fan_mode = "auto"
        return ok

    def _cooling_rpm_floor(self) -> int:
        """Minimum live tachometer RPM confirming physical fan cooling is active."""
        if self._fan_min_rpm is not None and self._fan_min_rpm > 0:
            return max(1, min(int(self._fan_min_rpm), COOLING_VERIFY_MIN_RPM))
        return COOLING_VERIFY_MIN_RPM

    def _verify_cooling_active_locked(self) -> tuple[bool, str]:
        """Verify live fan tachometer RPM before allowing AC High Power Mode.

        NEVER trusts a fan-daemon command ACK alone: always samples live
        telemetry via ``self._safe_read_telemetry()`` and fails closed when
        tachometer RPM is 0, unavailable, or below the cooling floor.
        """
        telemetry = self._safe_read_telemetry()
        self._fan_rpm = telemetry.fan_rpm
        if telemetry.fan_count is not None:
            self._fan_count = telemetry.fan_count
        if telemetry.fan_min_rpm is not None:
            self._fan_min_rpm = telemetry.fan_min_rpm
        if telemetry.fan_max_rpm is not None:
            self._fan_max_rpm = telemetry.fan_max_rpm
        if telemetry.fan_mode is not None:
            self._fan_mode = telemetry.fan_mode
        if telemetry.gpu_temp_avg_c is not None:
            self._gpu_temp_avg_c = telemetry.gpu_temp_avg_c
        if telemetry.temp_sensor is not None:
            self._temp_sensor = telemetry.temp_sensor

        if telemetry.fan_count == 0:
            return (
                False,
                "Fan tachometer reports 0 active fans; withheld AC High Power Mode.",
            )
        rpm = telemetry.fan_rpm
        if not isinstance(rpm, int) or isinstance(rpm, bool):
            return (
                False,
                "Fan tachometer RPM unavailable; withheld AC High Power Mode.",
            )
        floor = self._cooling_rpm_floor()
        if rpm <= 0 or rpm < floor:
            return (
                False,
                f"Fan tachometer reports {rpm} RPM (below {floor} RPM cooling floor); "
                "withheld AC High Power Mode.",
            )
        return (True, "")

    def _verify_cooling_active(self) -> bool:
        """Thread-safe check that live tachometer telemetry confirms active cooling."""
        with self._lock:
            ok, _ = self._verify_cooling_active_locked()
            return ok

    def _apply_controls_for_state_locked(
        self,
        guard_state: str,
        *,
        now: float | None = None,
    ) -> None:
        if self.mode == OVERDRIVE_MODE_OFF or not self.supported:
            return
        if guard_state == GUARD_STATE_NORMAL:
            if self.mode == OVERDRIVE_MODE_MAX:
                # Never boost AC power mode unless protective max cooling succeeded
                # AND live tachometer telemetry proves physical fans are spinning.
                if not self._apply_fan_target_locked("max", now=now):
                    self._cooling_verified = False
                    self._high_power_active = False
                    self._power_mode.restore()
                    self.reason = (
                        "Fan max command failed; withheld AC High Power Mode."
                    )
                else:
                    cooling_ok, cooling_reason = self._verify_cooling_active_locked()
                    if not cooling_ok:
                        self._cooling_verified = False
                        self._high_power_active = False
                        self._power_mode.restore()
                        self.reason = cooling_reason
                        self._emit(f"[overdrive] {cooling_reason}")
                    else:
                        self._cooling_verified = True
                        pm_ok = self._power_mode.enable_high_power_mode()
                        self._high_power_active = bool(pm_ok)
                        pm_err = getattr(self._power_mode, "last_error", None)
                        if not pm_ok and pm_err:
                            self.reason = pm_err
                        elif self.reason and any(
                            marker in self.reason.lower()
                            for marker in (
                                "fan max command failed",
                                "tachometer",
                                "recovery journal",
                                "recovered from thermal cutoff",
                            )
                        ):
                            self.reason = None
            elif self._pin_max_fans:
                self._high_power_active = False
                if not self._apply_fan_target_locked("max", now=now):
                    self.reason = "Fan max command failed."
            else:
                self._high_power_active = False
                rpm = self._balanced_rpm_for_fraction(BALANCED_NORMAL_FAN_FRACTION)
                if not self._apply_fan_target_locked(rpm, now=now):
                    self.reason = f"Balanced fan command ({rpm} RPM) failed."
        elif guard_state == GUARD_STATE_STEP_DOWN_MID:
            # Release High Power Mode boost to shed heat while keeping strong cooling.
            self._cooling_verified = False
            self._high_power_active = False
            self._power_mode.restore()
            if self.mode == OVERDRIVE_MODE_MAX or self._pin_max_fans:
                if not self._apply_fan_target_locked("max", now=now):
                    self.reason = "Fan max command failed during step-down."
            else:
                rpm = self._balanced_rpm_for_fraction(BALANCED_STEP_DOWN_FAN_FRACTION)
                if not self._apply_fan_target_locked(rpm, now=now):
                    self.reason = f"Balanced fan step-down command ({rpm} RPM) failed."
        elif guard_state == GUARD_STATE_STEP_DOWN_FLOOR:
            # Release aggressive overdrive boost and hold protective cooling.
            self._cooling_verified = False
            self._high_power_active = False
            self._power_mode.restore()
            if not self._apply_fan_target_locked("max", now=now):
                self.reason = "Fan max command failed at thermal floor."

    def _execute_restore_locked(
        self,
        cause: str,
        *,
        emergency: bool,
        restore_fans: bool = True,
    ) -> None:
        """Restore saved power mode and (unless holding protective cooling) Apple default fans."""
        self._cooling_verified = False
        self._high_power_active = False
        if restore_fans and (
            self._hw_mutated or emergency or self._last_fan_command not in (None, "auto")
        ):
            fan_ok = False
            try:
                fan_ok = bool(self._fan_setter("auto"))
            except Exception as exc:
                self._emit(f"[overdrive] fan auto-restore error ({cause}): {exc}")
            if fan_ok:
                self._last_fan_command = "auto"
                self._last_fan_applied_at = None
                self._hw_mutated = False
                self._fan_mode = "auto"
            else:
                # Preserve _last_fan_command and _hw_mutated so subsequent stop/retry
                # attempts re-issue auto-restore, and surface the failure in /health.
                self._emit(
                    f"[overdrive] fan auto-restore failed ({cause}); keeping state for retry"
                )
                msg = f"Fan auto-restore failed ({cause}); retry required."
                self.reason = f"{self.reason}; {msg}" if self.reason else msg
        pm_ok = True
        try:
            pm_ok = bool(self._power_mode.restore())
        except Exception as exc:
            pm_ok = False
            self._emit(f"[overdrive] pmset restore error ({cause}): {exc}")
        if not pm_ok:
            msg = f"AC power mode restore failed ({cause}); retry required."
            self.reason = f"{self.reason}; {msg}" if self.reason else msg
        if not self._restore_invoked:
            self._restore_invoked = True
            if self._on_restore is not None:
                try:
                    self._on_restore(cause)
                except Exception:
                    pass

    def _install_lifecycle_hooks_locked(self) -> None:
        if not self._register_lifecycle_hooks:
            return
        if not self._atexit_registered:
            atexit.register(self._atexit_cleanup)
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

    def _uninstall_lifecycle_hooks_locked(self) -> None:
        if self._atexit_registered:
            try:
                atexit.unregister(self._atexit_cleanup)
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

    def _atexit_cleanup(self) -> None:
        self.stop(reason="atexit")

    def _make_signal_handler(self, signum: int, previous: Any) -> Callable[[int, Any], None]:
        def _handler(sig: int, frame: Any) -> None:
            # Strictly lock-free: NEVER call self.stop(), self._stop_event.set()
            # (acquires a non-reentrant Condition lock AND stops the thermal
            # worker before the server drains in-flight requests), or any lock
            # inside a SIGTERM/SIGINT handler. Chain the previous handler (or
            # raise SystemExit on SIG_DFL) so lifespan shutdown / atexit calls
            # self.stop() cleanly once execution unwinds.
            if callable(previous):
                previous(sig, frame)
            elif previous == signal.SIG_DFL:
                raise SystemExit(128 + int(sig))

        return _handler

    def start(self) -> bool:
        """Start closed-loop governance (only mutates hardware when opt-in & supported)."""
        with self._lock:
            if self._started:
                return self.mode != OVERDRIVE_MODE_OFF and self.supported
            self._started = True
            self._restore_invoked = False

            # Refresh passive reading once (never blocks).
            self._refresh_passive_locked()

            if self.mode == OVERDRIVE_MODE_OFF:
                self._guard_state = GUARD_STATE_INACTIVE
                self._active_tier = ACTIVE_TIER_STOCK
                return False

            if not self.supported:
                self._guard_state = GUARD_STATE_INACTIVE
                self._active_tier = ACTIVE_TIER_STOCK
                self._emit(
                    f"[overdrive] requested mode={self.mode} running telemetry-only: {self.reason}"
                )
                return False

            self._install_lifecycle_hooks_locked()
            self._guard_state = GUARD_STATE_INACTIVE
            self._active_tier = ACTIVE_TIER_STOCK
            self._emergency_cause = None
            self._emergency_cool_since = None
            self._sensor_failure_since = None
            self._sensor_valid_since = None
            self._temp_ema_c = None
            self._cooling_verified = False
            self._high_power_active = False
            self._pacing_delay_ms = 0.0
            self._pacing_rung = 0
            self._manual_pacing_override = False
            _publish_active_pacing(self, 0.0, claim=True)
            self.reason = None

            # Evaluate initial temperature immediately before starting poll loop.
            now = self._clock()
            self.evaluate_temperature(self._die_temp_c, now=now)
            if self._guard_state == GUARD_STATE_INACTIVE:
                # Initial reading was missing (within sensor fail-safe grace window):
                # enter normal state so controls engage while waiting for next read.
                self._guard_state = GUARD_STATE_NORMAL
                self._active_tier = self._tier_for_guard_state(GUARD_STATE_NORMAL)
                self._apply_controls_for_state_locked(GUARD_STATE_NORMAL, now=now)

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="mtplx-overdrive-governor",
                daemon=True,
            )
            self._thread.start()
            self._emit(
                f"[overdrive] started mode={self.mode} chassis={self.chassis_class} "
                f"ladder={self.pstates.floor_freq_mhz}/{self.pstates.mid_freq_mhz}/{self.pstates.max_freq_mhz} MHz"
            )
            return True

    def _should_preserve_fans_for_reload_locked(
        self, preserve_max_fans: bool | None
    ) -> bool:
        if preserve_max_fans is not None:
            return bool(preserve_max_fans)
        if self._last_fan_command != "max":
            return False
        if self._fan_setter is not _default_fan_setter and self._marker_path is None:
            return False
        try:
            from mtplx import thermal as _thermal

            if _thermal.has_external_fan_lock():
                return True
            return _thermal.has_active_reload_handoff(marker_path=self._marker_path)
        except Exception:
            return False

    def stop(
        self,
        *,
        reason: str = "stop",
        preserve_max_fans: bool | None = None,
    ) -> None:
        """Stop the governor thread and restore Apple default fan & power settings.

        When a reload handoff token is active in ``max-active.json`` (or
        ``preserve_max_fans=True``), skips resetting fans to ``auto`` so a
        model/mode reload staying in ``max``/``overdrive`` avoids a ~2.7s hot
        cooling dip.
        """
        thread: threading.Thread | None = None
        with self._lock:
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        with self._lock:
            self._pacing_delay_ms = 0.0
            self._pacing_rung = 0
            self._manual_pacing_override = False
            _release_active_pacing(self)
            keep_fans = self._should_preserve_fans_for_reload_locked(preserve_max_fans)
            handoff_to_replacement = reason == "mode_change" and bool(preserve_max_fans)
            if handoff_to_replacement:
                # Incoming governor already owns the power-mode journal and max fans;
                # skip hardware/journal restore so same-process cleanup cannot undo it.
                self._emit(
                    f"[overdrive] preserving max fans and power mode across replacement handoff ({reason})"
                )
            elif self._hw_mutated or self._last_fan_command not in (None, "auto"):
                if keep_fans:
                    self._emit(
                        f"[overdrive] preserving max fans across reload handoff ({reason})"
                    )
                    self._execute_restore_locked(
                        reason, emergency=False, restore_fans=False
                    )
                else:
                    self._execute_restore_locked(reason, emergency=False)
            else:
                self._power_mode.restore()
            self._uninstall_lifecycle_hooks_locked()
            self._cooling_verified = False
            self._high_power_active = False
            if self._guard_state != GUARD_STATE_EMERGENCY_RELEASED:
                self._guard_state = GUARD_STATE_INACTIVE
                self._active_tier = ACTIVE_TIER_STOCK
            self._started = False
            if self._gpu_sampler is not None:
                self._gpu_sampler.close()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(self._poll_interval_s)
            if self._stop_event.is_set():
                break
            try:
                self.poll_once()
            except Exception as exc:
                LOGGER.debug("Overdrive poll tick error: %s", exc)

    def _refresh_passive_locked(self) -> None:
        telemetry = self._safe_read_telemetry()
        self._die_temp_c = telemetry.die_temp_c
        self._gpu_temp_avg_c = telemetry.gpu_temp_avg_c
        self._temp_sensor = telemetry.temp_sensor
        self._fan_rpm = telemetry.fan_rpm
        if telemetry.fan_count is not None:
            self._fan_count = telemetry.fan_count
        if telemetry.fan_min_rpm is not None:
            self._fan_min_rpm = telemetry.fan_min_rpm
        if telemetry.fan_max_rpm is not None:
            self._fan_max_rpm = telemetry.fan_max_rpm
        if telemetry.fan_mode is not None:
            self._fan_mode = telemetry.fan_mode
        power_w = self._safe_read_gpu_power_w(telemetry)
        if power_w is not None:
            self._gpu_power_w = power_w
        self._thermal_pressure = self._safe_read_thermal_pressure()
        freq = self._freq_reader()
        if freq is not None:
            self._gpu_freq_mhz = int(freq)
        self._last_telemetry_at = self._clock()

    def _update_ema_locked(self, raw_temp_c: float) -> float:
        if self._temp_ema_c is None:
            self._temp_ema_c = raw_temp_c
        else:
            alpha = self.temp_ema_alpha
            self._temp_ema_c = (alpha * raw_temp_c) + ((1.0 - alpha) * self._temp_ema_c)
        return self._temp_ema_c

    def evaluate_temperature(
        self,
        die_temp_c: float | None,
        *,
        now: float | None = None,
        gpu_power_w: float | None = None,
        thermal_pressure: str | None = None,
    ) -> str:
        """Advance the closed-loop thermal state machine by one temperature reading.

        Uses EMA smoothing (``alpha ~ 0.3``) plus an immediate hard raw spike
        cutoff (``>= 97.0 C``), and auto-recovers cleanly from
        ``emergency_released`` once cooled ``< 80.0 C`` continuously for
        ``30.0 s`` (or after ``10.0 s`` of valid readings following
        ``sensor_failure``). Returns the resulting ``thermal_guard_state``.
        """

        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._last_eval_ts = ts
            if self.mode == OVERDRIVE_MODE_OFF or not self.supported:
                self._guard_state = GUARD_STATE_INACTIVE
                self._active_tier = ACTIVE_TIER_STOCK
                self._apply_auto_pacing_locked(
                    None,
                    gpu_power_w=None,
                    pressure="unavailable",
                    guard_state=GUARD_STATE_INACTIVE,
                )
                return self._guard_state

            pressure = (
                str(thermal_pressure).strip().lower()
                if thermal_pressure is not None
                else self._safe_read_thermal_pressure()
            )
            self._thermal_pressure = pressure
            if (
                gpu_power_w is not None
                and isinstance(gpu_power_w, (int, float))
                and not isinstance(gpu_power_w, bool)
                and math.isfinite(float(gpu_power_w))
                and float(gpu_power_w) >= 0.0
            ):
                self._gpu_power_w = float(gpu_power_w)
            effective_power_w = self._gpu_power_w

            # Validate reading: None / bool / NaN / inf / out-of-range counts as sensor failure.
            valid_temp = (
                die_temp_c is not None
                and not isinstance(die_temp_c, bool)
                and isinstance(die_temp_c, (int, float))
                and math.isfinite(float(die_temp_c))
                and 0.0 <= float(die_temp_c) <= 150.0
            )

            # Handle emergency_released with clean continuous auto-recovery
            # instead of permanently latching until server restart.
            if self._guard_state == GUARD_STATE_EMERGENCY_RELEASED:
                self._active_tier = ACTIVE_TIER_STOCK
                if self._emergency_cause == "overtemp_emergency":
                    self._power_mode.restore()
                    self._high_power_active = False
                    if not valid_temp:
                        self._die_temp_c = None
                        self._emergency_cool_since = None
                        if self._sensor_failure_since is None:
                            self._sensor_failure_since = ts
                        elif (ts - self._sensor_failure_since) > self.sensor_failure_timeout_s:
                            self._emergency_cause = "sensor_failure"
                            self._temp_ema_c = None
                            self._sensor_valid_since = None
                            self.reason = (
                                f"Thermal sensor read failure exceeded {self.sensor_failure_timeout_s:g}s; "
                                "restored Apple default thermal control."
                            )
                            self._emit(f"[overdrive] EMERGENCY SENSOR TIMEOUT: {self.reason}")
                            self._restore_invoked = False
                            self._execute_restore_locked(
                                "sensor_failure", emergency=True, restore_fans=True
                            )
                            self._record_transition_locked(
                                prev_state=GUARD_STATE_EMERGENCY_RELEASED,
                                next_state=GUARD_STATE_EMERGENCY_RELEASED,
                                ts=ts,
                                raw_temp_c=None,
                                cause="sensor_failure",
                                pressure=pressure,
                            )
                            self._apply_auto_pacing_locked(
                                None,
                                gpu_power_w=effective_power_w,
                                pressure=pressure,
                                guard_state=GUARD_STATE_EMERGENCY_RELEASED,
                            )
                            return self._guard_state
                    else:
                        raw_temp = float(die_temp_c)
                        self._die_temp_c = raw_temp
                        self._sensor_failure_since = None
                        smoothed = self._update_ema_locked(raw_temp)
                        cooled_below = (
                            raw_temp < self.emergency_recover_c
                            and pressure not in ("trapping", "sleeping")
                        )
                        if cooled_below:
                            if self._emergency_cool_since is None:
                                self._emergency_cool_since = ts
                            cool_elapsed = ts - self._emergency_cool_since
                            if cool_elapsed >= self.emergency_recovery_hold_s:
                                # Continuous cooling proven: auto-recover safely
                                # via step_down_floor (fans stay max, next cool
                                # tick promotes smoothly back to normal).
                                self._guard_state = GUARD_STATE_STEP_DOWN_FLOOR
                                self._active_tier = self._tier_for_guard_state(
                                    GUARD_STATE_STEP_DOWN_FLOOR
                                )
                                self._emergency_cause = None
                                self._emergency_cool_since = None
                                self._restore_invoked = False
                                self._temp_ema_c = min(smoothed, raw_temp)
                                self.reason = (
                                    f"Recovered from thermal cutoff after {cool_elapsed:.0f}s "
                                    f"below {self.emergency_recover_c:.1f} C; stepping up via floor."
                                )
                                self._emit(
                                    f"[overdrive] thermal guard auto-recovery "
                                    f"emergency_released -> step_down_floor "
                                    f"(raw={raw_temp:.1f} C, held={cool_elapsed:.1f}s)"
                                )
                                self._apply_controls_for_state_locked(
                                    GUARD_STATE_STEP_DOWN_FLOOR, now=ts
                                )
                                self._record_transition_locked(
                                    prev_state=GUARD_STATE_EMERGENCY_RELEASED,
                                    next_state=GUARD_STATE_STEP_DOWN_FLOOR,
                                    ts=ts,
                                    raw_temp_c=raw_temp,
                                    cause="overtemp_auto_recovery",
                                    pressure=pressure,
                                )
                                self._apply_auto_pacing_locked(
                                    self._temp_ema_c,
                                    gpu_power_w=effective_power_w,
                                    pressure=pressure,
                                    guard_state=GUARD_STATE_STEP_DOWN_FLOOR,
                                )
                                return self._guard_state
                        else:
                            self._emergency_cool_since = None

                    needs_reassert = (
                        self._last_fan_command != "max"
                        or self._last_fan_applied_at is None
                        or (ts - self._last_fan_applied_at) >= self._fan_reassert_interval_s
                    )
                    if needs_reassert:
                        self._apply_fan_target_locked("max", now=ts)
                    self._apply_auto_pacing_locked(
                        self._temp_ema_c,
                        gpu_power_w=effective_power_w,
                        pressure=pressure,
                        guard_state=GUARD_STATE_EMERGENCY_RELEASED,
                    )
                    return self._guard_state

                if self._emergency_cause == "sensor_failure":
                    self._apply_auto_pacing_locked(
                        None,
                        gpu_power_w=effective_power_w,
                        pressure=pressure,
                        guard_state=GUARD_STATE_EMERGENCY_RELEASED,
                    )
                    if not valid_temp:
                        self._die_temp_c = None
                        self._sensor_valid_since = None
                        return self._guard_state
                    raw_temp = float(die_temp_c)
                    self._die_temp_c = raw_temp
                    if self._sensor_valid_since is None:
                        self._sensor_valid_since = ts
                        return self._guard_state
                    if (ts - self._sensor_valid_since) < self.sensor_recovery_hold_s:
                        return self._guard_state
                    # Valid sensor readings resumed continuously for 10s: re-arm.
                    self._emergency_cause = None
                    self._sensor_valid_since = None
                    self._sensor_failure_since = None
                    self._restore_invoked = False
                    self._temp_ema_c = None
                    self.reason = None
                    self._emit(
                        f"[overdrive] sensor recovered after {self.sensor_recovery_hold_s:g}s; "
                        f"re-entering closed-loop control (raw={raw_temp:.1f} C)"
                    )
                else:
                    return self._guard_state

            if not valid_temp:
                self._die_temp_c = None
                if self._sensor_failure_since is None:
                    self._sensor_failure_since = ts
                    self._emit(
                        "[overdrive] thermal sensor read missing; starting fail-safe timer"
                    )
                elif (ts - self._sensor_failure_since) > self.sensor_failure_timeout_s:
                    prev_for_receipt = self._guard_state
                    self._guard_state = GUARD_STATE_EMERGENCY_RELEASED
                    self._active_tier = ACTIVE_TIER_STOCK
                    self._emergency_cause = "sensor_failure"
                    self._emergency_cool_since = None
                    self._sensor_valid_since = None
                    self._temp_ema_c = None
                    self.reason = (
                        f"Thermal sensor read failure exceeded {self.sensor_failure_timeout_s:g}s; "
                        "restored Apple default thermal control."
                    )
                    self._emit(f"[overdrive] EMERGENCY RELEASE: {self.reason}")
                    self._execute_restore_locked("sensor_failure", emergency=True)
                    self._record_transition_locked(
                        prev_state=prev_for_receipt,
                        next_state=GUARD_STATE_EMERGENCY_RELEASED,
                        ts=ts,
                        raw_temp_c=None,
                        cause="sensor_failure",
                        pressure=pressure,
                    )
                    self._apply_auto_pacing_locked(
                        None,
                        gpu_power_w=effective_power_w,
                        pressure=pressure,
                        guard_state=GUARD_STATE_EMERGENCY_RELEASED,
                    )
                return self._guard_state

            raw_temp = float(die_temp_c)
            self._die_temp_c = raw_temp
            self._sensor_failure_since = None
            smoothed = self._update_ema_locked(raw_temp)

            raw_prev_state = self._guard_state
            prev_state = (
                GUARD_STATE_NORMAL
                if raw_prev_state in (GUARD_STATE_INACTIVE, GUARD_STATE_EMERGENCY_RELEASED)
                else raw_prev_state
            )

            # 1. Hard raw spike cutoff (>= 97.0 C immediate) or sustained EMA cutoff (>= 93.0 C).
            # Pauses AC High Power Mode while holding protective max cooling so
            # fans never spin down to idle at peak heat. Auto-recovers once
            # cooled < 80.0 C continuously for 30.0 s.
            hard_spike = raw_temp >= self.hard_spike_release_c
            ema_overtemp = smoothed >= self.emergency_release_c
            if hard_spike or ema_overtemp:
                self._guard_state = GUARD_STATE_EMERGENCY_RELEASED
                self._active_tier = ACTIVE_TIER_STOCK
                self._emergency_cause = "overtemp_emergency"
                self._emergency_cool_since = None
                if hard_spike and not ema_overtemp:
                    trip_cause = "hard_spike_emergency"
                    self.reason = (
                        f"Hard spike thermal cutoff at {raw_temp:.1f} C raw "
                        f"(>= {self.hard_spike_release_c:.1f} C, ema={smoothed:.1f} C); "
                        "High Power Mode paused, fans holding max."
                    )
                else:
                    trip_cause = "overtemp_emergency"
                    self.reason = (
                        f"Thermal cutoff at {smoothed:.1f} C EMA "
                        f"(raw={raw_temp:.1f} C, >= {self.emergency_release_c:.1f} C); "
                        "High Power Mode paused, fans holding max."
                    )
                self._emit(f"[overdrive] EMERGENCY RELEASE: {self.reason}")
                self._apply_fan_target_locked("max", now=ts)
                self._execute_restore_locked(
                    "overtemp_emergency",
                    emergency=True,
                    restore_fans=False,
                )
                self._record_transition_locked(
                    prev_state=raw_prev_state,
                    next_state=GUARD_STATE_EMERGENCY_RELEASED,
                    ts=ts,
                    raw_temp_c=raw_temp,
                    cause=trip_cause,
                    pressure=pressure,
                )
                self._apply_auto_pacing_locked(
                    smoothed,
                    gpu_power_w=effective_power_w,
                    pressure=pressure,
                    guard_state=GUARD_STATE_EMERGENCY_RELEASED,
                )
                return self._guard_state

            # 2. Step-down floor (EMA >= 90.0 C) with hysteresis recovery (< 82.0 C).
            if smoothed >= self.step_down_floor_c:
                next_state = GUARD_STATE_STEP_DOWN_FLOOR
            elif prev_state == GUARD_STATE_STEP_DOWN_FLOOR:
                if smoothed < self.recover_from_mid_c:
                    next_state = GUARD_STATE_NORMAL
                elif smoothed < self.recover_from_floor_c:
                    next_state = GUARD_STATE_STEP_DOWN_MID
                else:
                    next_state = GUARD_STATE_STEP_DOWN_FLOOR
            # 3. Step-down mid (EMA >= 85.0 C) with hysteresis recovery (< 80.0 C).
            elif smoothed >= self.step_down_mid_c:
                next_state = GUARD_STATE_STEP_DOWN_MID
            elif prev_state == GUARD_STATE_STEP_DOWN_MID:
                if smoothed < self.recover_from_mid_c:
                    next_state = GUARD_STATE_NORMAL
                else:
                    next_state = GUARD_STATE_STEP_DOWN_MID
            else:
                next_state = GUARD_STATE_NORMAL

            self._guard_state = next_state
            self._active_tier = self._tier_for_guard_state(next_state)
            if next_state != raw_prev_state:
                if (
                    next_state == GUARD_STATE_NORMAL
                    and self.reason
                    and "recovered from thermal cutoff" in self.reason.lower()
                ):
                    self.reason = None
                self._emit(
                    f"[overdrive] thermal guard transition {raw_prev_state} -> {next_state} "
                    f"(ema={smoothed:.1f} C, raw={raw_temp:.1f} C, active_tier={self._active_tier})"
                )
                self._apply_controls_for_state_locked(next_state, now=ts)
                transition_cause = (
                    "sensor_auto_recovery"
                    if raw_prev_state == GUARD_STATE_EMERGENCY_RELEASED
                    else "thermal_hysteresis"
                )
                self._record_transition_locked(
                    prev_state=raw_prev_state,
                    next_state=next_state,
                    ts=ts,
                    raw_temp_c=raw_temp,
                    cause=transition_cause,
                    pressure=pressure,
                )
            elif next_state in (
                GUARD_STATE_NORMAL,
                GUARD_STATE_STEP_DOWN_MID,
                GUARD_STATE_STEP_DOWN_FLOOR,
            ):
                if self._last_fan_command in (None, "auto"):
                    self._apply_controls_for_state_locked(next_state, now=ts)
                elif (
                    next_state == GUARD_STATE_NORMAL
                    and self.mode == OVERDRIVE_MODE_MAX
                    and (
                        not self._cooling_verified
                        or self._fan_rpm is None
                        or self._fan_rpm < self._cooling_rpm_floor()
                        or (
                            self._last_fan_applied_at is not None
                            and (ts - self._last_fan_applied_at)
                            >= self._fan_reassert_interval_s
                        )
                    )
                ):
                    self._apply_controls_for_state_locked(next_state, now=ts)
                elif (
                    self._last_fan_applied_at is not None
                    and (ts - self._last_fan_applied_at) >= self._fan_reassert_interval_s
                ):
                    self._apply_fan_target_locked(self._last_fan_command, now=ts)

            self._apply_auto_pacing_locked(
                smoothed,
                gpu_power_w=effective_power_w,
                pressure=pressure,
                guard_state=next_state,
            )
            return self._guard_state

    def poll_once(self, *, now: float | None = None) -> dict[str, Any]:
        """Sample sensors + GPU clock and run one closed-loop thermal tick."""
        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._refresh_passive_locked()
            if self.mode != OVERDRIVE_MODE_OFF and self.supported:
                self.evaluate_temperature(
                    self._die_temp_c,
                    now=ts,
                    gpu_power_w=self._gpu_power_w,
                    thermal_pressure=self._thermal_pressure,
                )
            return self.health_payload(refresh_if_stale=False)

    def health_payload(self, *, refresh_if_stale: bool = True) -> dict[str, Any]:
        """Return the ``/health`` ``overdrive`` JSON payload (non-blocking).

        Preserves all legacy ``OverdriveHealth`` keys and adds truthful read-only
        DVFS posture, recovery countdown, fan-hold state, thermal pressure, state
        transition receipt, and stepped thermal pacing telemetry.
        """

        with self._lock:
            now = self._clock()
            if refresh_if_stale and self._thread is None:
                stale = (
                    self._last_telemetry_at is None
                    or (now - self._last_telemetry_at) >= PASSIVE_TELEMETRY_TTL_S
                    or (
                        self._gpu_freq_mhz is None
                        and self._gpu_sampler is not None
                        and (now - self._last_telemetry_at) >= 0.05
                    )
                )
                if stale:
                    self._refresh_passive_locked()
            fans_pinned_max = self._fans_pinned_max_locked()
            guard_level, guard_status_label = self._guard_level_and_label_locked(
                fans_pinned_max
            )
            reassert_age_s = (
                round(max(0.0, now - self._last_fan_applied_at), 1)
                if self._last_fan_applied_at is not None
                else None
            )
            return {
                "mode": self.mode,
                "active_tier": self._active_tier,
                "gpu_freq_mhz": self._gpu_freq_mhz,
                "max_freq_mhz": self.pstates.max_freq_mhz,
                "mid_freq_mhz": self.pstates.mid_freq_mhz,
                "floor_freq_mhz": self.pstates.floor_freq_mhz,
                "die_temp_c": (
                    round(self._die_temp_c, 1) if self._die_temp_c is not None else None
                ),
                "die_temp_ema_c": (
                    round(self._temp_ema_c, 1) if self._temp_ema_c is not None else None
                ),
                "gpu_temp_avg_c": (
                    round(self._gpu_temp_avg_c, 1)
                    if self._gpu_temp_avg_c is not None
                    else None
                ),
                "temp_sensor": self._temp_sensor,
                "gpu_active_residency_pct": (
                    round(self._gpu_active_ratio * 100.0, 1)
                    if self._gpu_active_ratio is not None
                    else None
                ),
                "gpu_power_w": (
                    round(self._gpu_power_w, 2)
                    if self._gpu_power_w is not None
                    else None
                ),
                "fan_rpm": self._fan_rpm,
                "fan_max_rpm": self._fan_max_rpm,
                "fan_mode": self._fan_mode,
                "fans_pinned_max": fans_pinned_max,
                "last_fan_reassert_age_s": reassert_age_s,
                "thermal_guard_state": self._guard_state,
                "guard_level": guard_level,
                "guard_status_label": guard_status_label,
                "emergency_cause": self._emergency_cause,
                "recovery_countdown_s": self._recovery_countdown_locked(now),
                "thermal_pressure": self._thermal_pressure,
                "high_power_mode_active": bool(
                    self._high_power_active and self._guard_state == GUARD_STATE_NORMAL
                ),
                "clock_control": CLOCK_CONTROL_READ_ONLY,
                "control_mode": self.control_mode,
                "chassis_class": self.chassis_class,
                "supported": bool(self.supported),
                "reason": self.reason,
                "last_transition": (
                    dict(self._last_transition)
                    if self._last_transition is not None
                    else None
                ),
                "transition_count": self._transition_count,
                "pacing_enabled": bool(self._pacing_enabled),
                "pacing_delay_ms": round(float(self._pacing_delay_ms), 3),
                "pacing_engaged_count": int(self._pacing_engaged_count),
            }


# ---------------------------------------------------------------------------
# Process-wide passive snapshot helper (for stubbed /health callers)
# ---------------------------------------------------------------------------

_PASSIVE_LOCK = threading.Lock()
_PASSIVE_GOVERNOR: OverdriveGovernor | None = None


def passive_health_payload(mode: str = OVERDRIVE_MODE_OFF) -> dict[str, Any]:
    """Return a non-blocking, zero-side-effect ``overdrive`` ``/health`` dict."""
    global _PASSIVE_GOVERNOR
    normalized = normalize_overdrive_mode(mode, strict=False)
    with _PASSIVE_LOCK:
        if _PASSIVE_GOVERNOR is None:
            _PASSIVE_GOVERNOR = OverdriveGovernor(
                mode=OVERDRIVE_MODE_OFF,
                register_lifecycle_hooks=False,
            )
        payload = _PASSIVE_GOVERNOR.health_payload(refresh_if_stale=True)
    if normalized != OVERDRIVE_MODE_OFF:
        payload = dict(payload)
        payload["mode"] = normalized
    return payload
