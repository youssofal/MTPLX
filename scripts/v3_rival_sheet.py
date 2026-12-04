#!/usr/bin/env python3
# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Law 7 Rival Sheet, Auto-VOID Validator & Auto-Table Generator.

Implements:
  1. Canonical JSONL row schema (``QualificationRow``) capturing runtime
     identity, speed & round-decomposition telemetry, energy & memory metrics,
     and exactness / KL divergence.
  2. Deterministic auto-``VOID`` validation (Law 6): automatically marks any
     row ``VOID`` if ``native_engine_active == False``, completion tokens do
     not match expected tokens, OOM/swap spike occurs, thermal pressure hits
     a throttling level (``heavy`` / ``trapping`` / ``sleeping``), fan RPM is
     below verified minimum (when required), or a request/runtime error fired.
     ``VOID`` rows are always preserved in the ledger and excluded from every
     aggregate speedup or mean.
  3. Three-tier energy probe & window sampler:
       - ``powermetrics`` (when non-interactive sudo is available and allowed),
       - user-space ``IOReport`` fallback (zero sudo, works on rented SSH Macs;
         uses native ``libIOReport.dylib`` Energy Model channels via ctypes),
       - explicit ``"unavailable"`` (never fabricates zero watts).
  4. Automated Markdown scoreboard & Law 7 decomposition generator built
     strictly from recorded JSONL rows (zero hand-typed figures), emitting
     the three required scoreboard lines:
       - Line 1: MTPLX v3 Lossless vs Last Release (``v2.13.3``)
       - Line 2: MTPLX v3 Lossless vs External Engine (Exact & Default)
       - Line 3: MTPLX v3 Opt-In S-Mode (Standard & Extreme) vs External
         Engine Default (with KL divergence in nats and J/tok on every row)

Zero third-party dependencies (pure Python stdlib).

Examples:
    python3 scripts/v3_rival_sheet.py probe-energy
    python3 scripts/v3_rival_sheet.py validate --input rows.jsonl
    python3 scripts/v3_rival_sheet.py render --input rows.jsonl --out rival_sheet.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
import ctypes.util
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Constants & Canonical Role / Validation Thresholds
# ---------------------------------------------------------------------------

SCHEMA_VERSION: int = 1

STATUS_VALID: str = "VALID"
STATUS_VOID: str = "VOID"

ENERGY_SOURCE_POWERMETRICS: str = "powermetrics"
ENERGY_SOURCE_IOREPORT: str = "ioreport"
ENERGY_SOURCE_UNAVAILABLE: str = "unavailable"
VALID_ENERGY_SOURCES: frozenset[str] = frozenset(
    {
        ENERGY_SOURCE_POWERMETRICS,
        ENERGY_SOURCE_IOREPORT,
        ENERGY_SOURCE_UNAVAILABLE,
    }
)

# Matches mtplx/thermal_pressure.py: heavy, trapping, and sleeping cut GPU clocks.
THROTTLING_THERMAL_LEVELS: frozenset[str] = frozenset(
    {"heavy", "trapping", "sleeping"}
)

DEFAULT_MAX_SWAP_DELTA_MB: float = 256.0
CLASS_C_MEAN_KL_LIMIT_NATS: float = 0.002
CLASS_C_CUMULATIVE_KL_LIMIT_NATS: float = 0.003
CLASS_C_TOP1_AGREEMENT_MIN: float = 0.985

ROLE_BASELINE_RELEASE: str = "baseline_release"
ROLE_CANDIDATE_LOSSLESS: str = "candidate_lossless"
ROLE_CANDIDATE_SMODE_STD: str = "candidate_smode_std"
ROLE_CANDIDATE_SMODE_EXTREME: str = "candidate_smode_extreme"
ROLE_EXTERNAL_EXACT: str = "external_exact"
ROLE_EXTERNAL_DEFAULT: str = "external_default"

VALID_ARM_ROLES: frozenset[str] = frozenset(
    {
        ROLE_BASELINE_RELEASE,
        ROLE_CANDIDATE_LOSSLESS,
        ROLE_CANDIDATE_SMODE_STD,
        ROLE_CANDIDATE_SMODE_EXTREME,
        ROLE_EXTERNAL_EXACT,
        ROLE_EXTERNAL_DEFAULT,
    }
)

EXTERNAL_ARM_ROLES: frozenset[str] = frozenset(
    {ROLE_EXTERNAL_EXACT, ROLE_EXTERNAL_DEFAULT}
)

REQUIRED_RIVAL_SHEET_CELLS: tuple[tuple[str, str, str], ...] = (
    ("ttft_cold_ms", "TTFT Cold (ms)", "cold-turn client/server request timer"),
    ("ttft_warm_ms", "TTFT Warm (ms)", "warm cached follow-up timer"),
    ("prefill_tok_s", "Prefill (tok/s)", "prompt evaluation rate in request log"),
    ("decode_tok_s", "Decode (tok/s)", "steady-state decode rate in request log"),
    ("wall_clock_s", "Wall Clock (s)", "end-to-end request completion time"),
    ("tok_per_round", "Tok/Round", "completion_tokens / verify_calls"),
    ("draft_ms_per_round", "Draft ms/rd", "server round_phases_ms.draft"),
    ("verify_ms_per_round", "Verify ms/rd", "server round_phases_ms.verify"),
    ("launches_per_round", "Launches/rd", "Metal dispatch census probe"),
    ("gpu_busy_pct", "GPU Busy %", "powermetrics or IOReport residency"),
    ("native_round_pct", "Native %", "C6 runtime_receipt.native_round_pct"),
    ("cache_hit_rate", "Cache Hit %", "cached_tokens / prompt_tokens"),
    ("gpu_watts", "GPU W", "powermetrics or user-space IOReport"),
    ("gpu_j_per_tok", "GPU J/tok", "gpu_watts * decode_s / completion_tokens"),
    ("system_j_per_tok", "Sys J/tok", "system_watts * wall_s / completion_tokens"),
    ("peak_footprint_gb", "Peak GB", "footprint / runtime peak bytes"),
    ("swap_delta_mb", "Swap dMB", "kernel swap_used delta over window"),
    ("kl_divergence_nats", "KL (nats)", "paired logits KL against lossless oracle"),
)


# ---------------------------------------------------------------------------
# Row Schema & Auto-VOID Validation
# ---------------------------------------------------------------------------


@dataclass
class QualificationRow:
    """Single recorded qualification measurement row (JSONL canonical schema)."""

    # Identity
    run_id: str
    arm_id: str
    git_sha: str
    model_pack: str
    compute_mode: str = "lossless"
    profile_digest: str = ""
    chip: str = "unknown"
    macos_build: str = "unknown"
    mlx_version: str = "unknown"
    native_engine_active: bool | None = True
    native_engine_version: str = ""
    fan_rpm: float | None = None
    status: str = STATUS_VALID

    # Organization & Provenance
    arm_role: str = ROLE_CANDIDATE_LOSSLESS
    arm_label: str = ""
    is_external_arm: bool = False
    tranche: str = "T1"
    case_id: str = ""
    step_id: str = ""
    pair_index: int = 0
    sequence_index: int = 0
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    )
    provisional: bool = False
    thermal_pressure: str = "nominal"
    void_reasons: list[str] = field(default_factory=list)
    error: str | None = None
    oom_detected: bool = False
    schema_version: int = SCHEMA_VERSION
    source_row_ref: str = ""

    # Token / Completion Integrity
    prompt_tokens: int | None = None
    expected_completion_tokens: int | None = None
    completion_tokens: int | None = None
    completion_tolerance_tokens: int = 0

    # Speed & Efficiency
    ttft_cold_ms: float | None = None
    ttft_warm_ms: float | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    wall_clock_s: float | None = None
    tok_per_round: float | None = None
    draft_ms_per_round: float | None = None
    verify_ms_per_round: float | None = None
    round_ms: float | None = None
    launches_per_round: float | None = None
    gpu_busy_pct: float | None = None
    native_round_pct: float | None = None
    top_decline_reason: str | None = None
    cache_hit_rate: float | None = None

    # Optional Round Decomposition Extras
    rounds: int | None = None
    drafted_tokens: int | None = None
    accepted_drafts: int | None = None
    lookup_kept_tokens: int | None = None
    concurrency_streams: int | None = None
    worst_stream_ttft_s: float | None = None
    ttft_bar_s: float | None = None

    # Energy & Memory
    gpu_watts: float | None = None
    cpu_watts: float | None = None
    system_watts: float | None = None
    gpu_j_per_tok: float | None = None
    system_j_per_tok: float | None = None
    energy_source: str = ENERGY_SOURCE_UNAVAILABLE
    peak_footprint_gb: float | None = None
    swap_delta_mb: float | None = None
    kl_divergence_nats: float | None = None
    top1_agreement: float | None = None
    exactness_class: str | None = None

    # Arbitrary structured annotations (e.g. client name, toggle flags)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.arm_label:
            self.arm_label = self.arm_id
        if self.arm_role in EXTERNAL_ARM_ROLES:
            self.is_external_arm = True
        if self.energy_source not in VALID_ENERGY_SOURCES:
            self.energy_source = ENERGY_SOURCE_UNAVAILABLE
        self.thermal_pressure = str(self.thermal_pressure or "unavailable").strip().lower()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source_row_ref: str = "",
    ) -> "QualificationRow":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        unknown: dict[str, Any] = {}
        for key, val in data.items():
            if key in valid_fields:
                kwargs[key] = val
            else:
                unknown[key] = val
        if unknown:
            merged_extra = dict(kwargs.get("extra") or {})
            merged_extra.update(unknown)
            kwargs["extra"] = merged_extra
        if source_row_ref and not kwargs.get("source_row_ref"):
            kwargs["source_row_ref"] = source_row_ref
        # Ensure mandatory keys exist with explicit errors if missing
        for req in ("run_id", "arm_id", "git_sha", "model_pack"):
            if req not in kwargs or not str(kwargs[req]).strip():
                raise ValueError(f"QualificationRow missing required identity field {req!r}")
        return cls(**kwargs)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def evaluate_row_validity(
    row: QualificationRow,
    *,
    max_swap_delta_mb: float = DEFAULT_MAX_SWAP_DELTA_MB,
    min_verified_fan_rpm: float | None = None,
    require_native_engine: bool = True,
) -> tuple[str, list[str]]:
    """Deterministically evaluate Law 6 / Law 7 row validity.

    Marks a row ``VOID`` whenever ANY disqualifying condition holds:
      - ``error`` is present
      - ``native_engine_active == False`` (or non-True on MTPLX arms when
        ``require_native_engine=True``)
      - ``completion_tokens != expected_completion_tokens`` (beyond tolerance)
      - ``oom_detected`` is True
      - ``swap_delta_mb > max_swap_delta_mb``
      - ``thermal_pressure`` in ``{"heavy", "trapping", "sleeping"}``
      - verified fan RPM below ``min_verified_fan_rpm`` (when non-provisional)
      - non-finite or non-positive ``decode_tok_s`` when completion tokens > 0
    """
    reasons: list[str] = []

    if row.error:
        reasons.append(f"error:{str(row.error).strip()[:120]}")

    if row.native_engine_active is False:
        reasons.append("native_engine_inactive")
    elif (
        require_native_engine
        and not row.is_external_arm
        and row.arm_role != ROLE_BASELINE_RELEASE
        and row.native_engine_active is not True
    ):
        reasons.append("native_engine_unverified")

    if row.expected_completion_tokens is not None:
        expected = int(row.expected_completion_tokens)
        tol = max(0, int(row.completion_tolerance_tokens))
        if row.completion_tokens is None:
            reasons.append(f"completion_tokens_missing:expected={expected}")
        else:
            actual = int(row.completion_tokens)
            if abs(actual - expected) > tol:
                reasons.append(f"completion_tokens_mismatch:{actual}!={expected}")

    if row.oom_detected:
        reasons.append("oom_detected")

    if row.swap_delta_mb is not None:
        if not _is_finite_number(row.swap_delta_mb):
            reasons.append("swap_delta_non_finite")
        elif float(row.swap_delta_mb) > float(max_swap_delta_mb):
            reasons.append(
                f"swap_spike:{float(row.swap_delta_mb):.1f}MB>{float(max_swap_delta_mb):.1f}MB"
            )

    pressure = str(row.thermal_pressure or "unavailable").strip().lower()
    if pressure in THROTTLING_THERMAL_LEVELS:
        reasons.append(f"thermal_throttle:{pressure}")

    if (
        min_verified_fan_rpm is not None
        and not row.provisional
        and row.fan_rpm is not None
    ):
        if not _is_finite_number(row.fan_rpm) or float(row.fan_rpm) < float(min_verified_fan_rpm):
            reasons.append(
                f"fan_below_min:{row.fan_rpm}<{min_verified_fan_rpm}"
            )

    if row.decode_tok_s is not None:
        if not _is_finite_number(row.decode_tok_s) or float(row.decode_tok_s) <= 0.0:
            reasons.append(f"invalid_decode_tok_s:{row.decode_tok_s}")

    if row.kl_divergence_nats is not None and not _is_finite_number(row.kl_divergence_nats):
        reasons.append("kl_divergence_non_finite")

    # Preserve any pre-existing explicit VOID markers recorded at capture time.
    if row.status == STATUS_VOID and not reasons:
        if row.void_reasons:
            reasons.extend(str(r) for r in row.void_reasons if str(r).strip())
        else:
            reasons.append("marked_void_by_runner")

    # Deduplicate while preserving deterministic order.
    deduped: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            deduped.append(reason)

    status = STATUS_VOID if deduped else STATUS_VALID
    return status, deduped


def validate_and_stamp_row(
    row: QualificationRow,
    *,
    max_swap_delta_mb: float = DEFAULT_MAX_SWAP_DELTA_MB,
    min_verified_fan_rpm: float | None = None,
    require_native_engine: bool = True,
) -> QualificationRow:
    """Evaluate validity and update ``row.status`` and ``row.void_reasons`` in place."""
    status, reasons = evaluate_row_validity(
        row,
        max_swap_delta_mb=max_swap_delta_mb,
        min_verified_fan_rpm=min_verified_fan_rpm,
        require_native_engine=require_native_engine,
    )
    row.status = status
    row.void_reasons = reasons
    return row


def append_row_jsonl(path: Path, row: QualificationRow) -> str:
    """Validate, append one row atomically (flush + fsync), and return its ref."""
    validate_and_stamp_row(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    line_no = 1
    if path.exists():
        with path.open("rb") as rf:
            line_no = sum(1 for _ in rf) + 1
    ref = f"{path.name}:L{line_no}"
    row.source_row_ref = ref
    payload = row.to_jsonl() + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        try:
            import os

            os.fsync(fh.fileno())
        except OSError:
            pass
    return ref


def load_rows_jsonl(
    paths: Path | Sequence[Path],
    *,
    revalidate: bool = True,
    max_swap_delta_mb: float = DEFAULT_MAX_SWAP_DELTA_MB,
    min_verified_fan_rpm: float | None = None,
) -> list[QualificationRow]:
    """Load QualificationRow records from one or more JSONL files."""
    file_list = [paths] if isinstance(paths, Path) else list(paths)
    rows: list[QualificationRow] = []
    for file_path in file_list:
        if not file_path.exists():
            raise FileNotFoundError(f"JSONL row file not found: {file_path}")
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, raw_line in enumerate(fh, start=1):
                text = raw_line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON at {file_path}:L{idx}: {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"Expected JSON object at {file_path}:L{idx}, got {type(obj).__name__}"
                    )
                row = QualificationRow.from_dict(
                    obj,
                    source_row_ref=f"{file_path.name}:L{idx}",
                )
                if revalidate:
                    validate_and_stamp_row(
                        row,
                        max_swap_delta_mb=max_swap_delta_mb,
                        min_verified_fan_rpm=min_verified_fan_rpm,
                    )
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Energy Telemetry: powermetrics -> User-Space IOReport -> unavailable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnergySample:
    """Measured power/energy summary over a timed window."""

    energy_source: str
    elapsed_s: float
    gpu_watts: float | None = None
    cpu_watts: float | None = None
    system_watts: float | None = None
    gpu_joules: float | None = None
    system_joules: float | None = None
    gpu_busy_pct: float | None = None
    note: str = ""

    def joules_per_token(
        self, completion_tokens: int | None
    ) -> tuple[float | None, float | None]:
        """Return ``(gpu_j_per_tok, system_j_per_tok)`` for ``completion_tokens``."""
        if not completion_tokens or completion_tokens <= 0:
            return None, None
        n = float(completion_tokens)
        gpu_j = self.gpu_joules
        if gpu_j is None and self.gpu_watts is not None and self.elapsed_s > 0:
            gpu_j = self.gpu_watts * self.elapsed_s
        sys_j = self.system_joules
        if sys_j is None and self.system_watts is not None and self.elapsed_s > 0:
            sys_j = self.system_watts * self.elapsed_s
        return (
            round(gpu_j / n, 6) if gpu_j is not None else None,
            round(sys_j / n, 6) if sys_j is not None else None,
        )


def _unit_scale_to_joules(unit_label: str) -> float | None:
    u = unit_label.strip()
    if u == "nJ":
        return 1e-9
    if u in ("uJ", "µJ"):
        return 1e-6
    if u == "mJ":
        return 1e-3
    if u == "J":
        return 1.0
    return None


class _IOReportLib:
    """Thin pure-stdlib ctypes handle to Apple's user-space libIOReport.dylib."""

    _K_CF_STRING_ENCODING_UTF8 = 0x08000100

    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise OSError("IOReport is only available on macOS")
        self.cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        ior_path = ctypes.util.find_library("IOReport") or "/usr/lib/libIOReport.dylib"
        self.ior = ctypes.CDLL(ior_path)

        self.cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        self.cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        self.cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        self.cf.CFArrayGetCount.restype = ctypes.c_long
        self.cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        self.cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        self.cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.cf.CFStringGetCString.restype = ctypes.c_bool

        self.ior.IOReportCopyChannelsInGroup.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self.ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
        self.ior.IOReportCreateSubscription.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self.ior.IOReportCreateSubscription.restype = ctypes.c_void_p
        self.ior.IOReportCreateSamples.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.ior.IOReportCreateSamples.restype = ctypes.c_void_p
        self.ior.IOReportCreateSamplesDelta.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
        self.ior.IOReportSimpleGetIntegerValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        self.ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64
        self.ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
        self.ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
        self.ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
        self.ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p

    def cfstr(self, raw: bytes) -> Any:
        return self.cf.CFStringCreateWithCString(
            None, raw, self._K_CF_STRING_ENCODING_UTF8
        )

    def pystr(self, cf_str: Any) -> str:
        if not cf_str:
            return ""
        buf = ctypes.create_string_buffer(256)
        ok = self.cf.CFStringGetCString(
            cf_str, buf, 256, self._K_CF_STRING_ENCODING_UTF8
        )
        return buf.value.decode("utf-8", errors="replace") if ok else ""

    def release(self, obj: Any) -> None:
        if obj:
            self.cf.CFRelease(obj)


class IOReportEnergySession:
    """User-space Apple Silicon IOReport Energy Model delta session (no sudo)."""

    def __init__(self) -> None:
        self._lib = _IOReportLib()
        self._grp = self._lib.cfstr(b"Energy Model")
        self._channels = self._lib.ior.IOReportCopyChannelsInGroup(
            self._grp, None, 0, 0, 0
        )
        if not self._channels:
            self._lib.release(self._grp)
            raise RuntimeError("IOReport Energy Model channels unavailable")
        self._sub_ch = ctypes.c_void_p()
        self._sub = self._lib.ior.IOReportCreateSubscription(
            None, self._channels, ctypes.byref(self._sub_ch), 0, None
        )
        if not self._sub:
            self._lib.release(self._channels)
            self._lib.release(self._grp)
            raise RuntimeError("IOReportCreateSubscription returned NULL")
        self._s1: Any = None
        self._t0: float = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._s1 = self._lib.ior.IOReportCreateSamples(
            self._sub, self._sub_ch, None
        )

    def stop(self) -> EnergySample:
        t1 = time.perf_counter()
        elapsed = max(1e-6, t1 - self._t0)
        s2 = self._lib.ior.IOReportCreateSamples(self._sub, self._sub_ch, None)
        delta = None
        k_arr = None
        try:
            if not self._s1 or not s2:
                return EnergySample(
                    energy_source=ENERGY_SOURCE_UNAVAILABLE,
                    elapsed_s=elapsed,
                    note="ioreport_sample_null",
                )
            delta = self._lib.ior.IOReportCreateSamplesDelta(self._s1, s2, None)
            if not delta:
                return EnergySample(
                    energy_source=ENERGY_SOURCE_UNAVAILABLE,
                    elapsed_s=elapsed,
                    note="ioreport_delta_null",
                )
            k_arr = self._lib.cfstr(b"IOReportChannels")
            arr = self._lib.cf.CFDictionaryGetValue(delta, k_arr)
            count = self._lib.cf.CFArrayGetCount(arr) if arr else 0
            gpu_j: float | None = None
            cpu_j: float | None = None
            other_pkg_j = 0.0
            for idx in range(count):
                item = self._lib.cf.CFArrayGetValueAtIndex(arr, idx)
                name = self._lib.pystr(
                    self._lib.ior.IOReportChannelGetChannelName(item)
                )
                unit = self._lib.pystr(
                    self._lib.ior.IOReportChannelGetUnitLabel(item)
                )
                scale = _unit_scale_to_joules(unit)
                if scale is None:
                    continue
                raw_val = int(self._lib.ior.IOReportSimpleGetIntegerValue(item, 0))
                if raw_val < 0:
                    continue
                joules = float(raw_val) * scale
                if name == "GPU Energy":
                    gpu_j = joules
                elif name == "CPU Energy":
                    cpu_j = joules
                elif name in ("DRAM", "DRAM Energy", "GPU SRAM", "ANE0", "ANE Energy"):
                    other_pkg_j += joules

            sys_j: float | None = None
            if gpu_j is not None or cpu_j is not None:
                sys_j = (gpu_j or 0.0) + (cpu_j or 0.0) + other_pkg_j
            return EnergySample(
                energy_source=ENERGY_SOURCE_IOREPORT,
                elapsed_s=elapsed,
                gpu_watts=round(gpu_j / elapsed, 4) if gpu_j is not None else None,
                cpu_watts=round(cpu_j / elapsed, 4) if cpu_j is not None else None,
                system_watts=round(sys_j / elapsed, 4) if sys_j is not None else None,
                gpu_joules=round(gpu_j, 6) if gpu_j is not None else None,
                system_joules=round(sys_j, 6) if sys_j is not None else None,
                note="direct_libioreport",
            )
        finally:
            self._lib.release(k_arr)
            self._lib.release(delta)
            self._lib.release(s2)
            self._lib.release(self._s1)
            self._s1 = None
            self.close()

    def close(self) -> None:
        self._lib.release(self._sub_ch)
        self._lib.release(self._sub)
        self._lib.release(self._channels)
        self._lib.release(self._grp)
        self._sub_ch = None
        self._sub = None
        self._channels = None
        self._grp = None


def parse_powermetrics_output(text: str, elapsed_s: float) -> EnergySample:
    """Parse ``powermetrics --samplers gpu_power,cpu_power`` output into EnergySample."""
    gpu_mw = [
        float(m.group(1))
        for m in re.finditer(r"GPU Power:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", text)
    ]
    cpu_mw = [
        float(m.group(1))
        for m in re.finditer(r"CPU Power:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", text)
    ]
    comb_mw = [
        float(m.group(1))
        for m in re.finditer(
            r"Combined Power[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", text
        )
    ]
    gpu_busy = [
        float(m.group(1))
        for m in re.finditer(
            r"GPU HW active residency:\s*([0-9]+(?:\.[0-9]+)?)%", text
        )
    ]
    if not gpu_mw and not cpu_mw and not comb_mw:
        return EnergySample(
            energy_source=ENERGY_SOURCE_UNAVAILABLE,
            elapsed_s=max(1e-6, elapsed_s),
            note="powermetrics_no_samples",
        )
    gw = statistics.fmean(gpu_mw) / 1000.0 if gpu_mw else None
    cw = statistics.fmean(cpu_mw) / 1000.0 if cpu_mw else None
    sw = (
        statistics.fmean(comb_mw) / 1000.0
        if comb_mw
        else ((gw or 0.0) + (cw or 0.0) if (gw is not None or cw is not None) else None)
    )
    dt = max(1e-6, float(elapsed_s))
    return EnergySample(
        energy_source=ENERGY_SOURCE_POWERMETRICS,
        elapsed_s=dt,
        gpu_watts=round(gw, 4) if gw is not None else None,
        cpu_watts=round(cw, 4) if cw is not None else None,
        system_watts=round(sw, 4) if sw is not None else None,
        gpu_joules=round(gw * dt, 6) if gw is not None else None,
        system_joules=round(sw * dt, 6) if sw is not None else None,
        gpu_busy_pct=round(statistics.fmean(gpu_busy), 2) if gpu_busy else None,
    )


def parse_macmon_jsonl(text: str, elapsed_s: float) -> EnergySample:
    """Parse ``macmon pipe`` JSONL output (user-space IOReport + SMC, zero sudo)."""
    gpu_w: list[float] = []
    cpu_w: list[float] = []
    sys_w: list[float] = []
    gpu_busy: list[float] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if _is_finite_number(obj.get("gpu_power")):
            gpu_w.append(float(obj["gpu_power"]))
        if _is_finite_number(obj.get("cpu_power")):
            cpu_w.append(float(obj["cpu_power"]))
        sp = obj.get("sys_power")
        if _is_finite_number(sp) and float(sp) > 0.0:
            sys_w.append(float(sp))
        elif _is_finite_number(obj.get("all_power")):
            sys_w.append(float(obj["all_power"]))
        gu = obj.get("gpu_usage")
        if isinstance(gu, list) and len(gu) >= 2 and _is_finite_number(gu[1]):
            val = float(gu[1])
            gpu_busy.append(val * 100.0 if val <= 1.0 else val)

    dt = max(1e-6, float(elapsed_s))
    if not gpu_w and not cpu_w and not sys_w:
        return EnergySample(
            energy_source=ENERGY_SOURCE_UNAVAILABLE,
            elapsed_s=dt,
            note="macmon_no_samples",
        )
    gw = statistics.fmean(gpu_w) if gpu_w else None
    cw = statistics.fmean(cpu_w) if cpu_w else None
    sw = statistics.fmean(sys_w) if sys_w else None
    return EnergySample(
        energy_source=ENERGY_SOURCE_IOREPORT,
        elapsed_s=dt,
        gpu_watts=round(gw, 4) if gw is not None else None,
        cpu_watts=round(cw, 4) if cw is not None else None,
        system_watts=round(sw, 4) if sw is not None else None,
        gpu_joules=round(gw * dt, 6) if gw is not None else None,
        system_joules=round(sw * dt, 6) if sw is not None else None,
        gpu_busy_pct=round(statistics.fmean(gpu_busy), 2) if gpu_busy else None,
        note="ioreport_via_macmon",
    )


def _default_check_powermetrics_sudo() -> bool:
    if sys.platform != "darwin":
        return False
    if shutil.which("powermetrics") is None or shutil.which("sudo") is None:
        return False
    try:
        proc = subprocess.run(
            ["sudo", "-n", "powermetrics", "--samplers", "cpu_power", "-n", "1", "-i", "100"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _default_check_ioreport() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        sess = IOReportEnergySession()
        sess.close()
        return True
    except Exception:
        return False


def probe_energy_source(
    *,
    allow_sudo: bool = True,
    preferred: str = "auto",
    check_powermetrics: Callable[[], bool] | None = None,
    check_ioreport: Callable[[], bool] | None = None,
) -> str:
    """Resolve best available energy telemetry backend.

    Order when ``preferred == "auto"``:
      1. ``powermetrics`` (only when ``allow_sudo=True`` and non-interactive
         ``sudo -n powermetrics`` succeeds)
      2. ``ioreport`` (user-space ``libIOReport.dylib`` Energy Model; zero sudo!)
      3. ``unavailable``
    """
    mode = str(preferred or "auto").strip().lower()
    if mode in ("off", "none", "unavailable"):
        return ENERGY_SOURCE_UNAVAILABLE

    pm_check = check_powermetrics or _default_check_powermetrics_sudo
    ior_check = check_ioreport or _default_check_ioreport

    if mode == ENERGY_SOURCE_POWERMETRICS:
        if allow_sudo and pm_check():
            return ENERGY_SOURCE_POWERMETRICS
        if ior_check():
            return ENERGY_SOURCE_IOREPORT
        return ENERGY_SOURCE_UNAVAILABLE

    if mode == ENERGY_SOURCE_IOREPORT:
        return ENERGY_SOURCE_IOREPORT if ior_check() else ENERGY_SOURCE_UNAVAILABLE

    # auto: prefer powermetrics when sudo allowed & working, else user-space IOReport
    if allow_sudo and pm_check():
        return ENERGY_SOURCE_POWERMETRICS
    if ior_check():
        return ENERGY_SOURCE_IOREPORT
    return ENERGY_SOURCE_UNAVAILABLE


class EnergyWindowSampler:
    """Context manager / start-stop sampler across powermetrics, IOReport, or unavailable."""

    def __init__(
        self,
        *,
        allow_sudo: bool = True,
        preferred: str = "auto",
        interval_ms: int = 200,
        source_override: str | None = None,
    ) -> None:
        self.allow_sudo = bool(allow_sudo)
        self.preferred = preferred
        self.interval_ms = max(100, int(interval_ms))
        self.source = (
            source_override
            if source_override in VALID_ENERGY_SOURCES
            else probe_energy_source(allow_sudo=self.allow_sudo, preferred=self.preferred)
        )
        self._t0: float = 0.0
        self._pm_proc: subprocess.Popen[str] | None = None
        self._pm_lines: list[str] = []
        self._pm_reader: threading.Thread | None = None
        self._macmon_proc: subprocess.Popen[str] | None = None
        self._macmon_lines: list[str] = []
        self._macmon_reader: threading.Thread | None = None
        self._ior_session: IOReportEnergySession | None = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        if self.source == ENERGY_SOURCE_POWERMETRICS:
            # Start lightweight in-process IOReport session alongside powermetrics so
            # sub-second requests that finish before powermetrics flushes its first
            # sample still record real hardware energy instead of "unavailable".
            try:
                self._ior_session = IOReportEnergySession()
                self._ior_session.start()
            except Exception:
                self._ior_session = None
            try:
                self._pm_proc = subprocess.Popen(
                    [
                        "sudo",
                        "-n",
                        "powermetrics",
                        "--samplers",
                        "gpu_power,cpu_power",
                        "-b",
                        "1",
                        "-i",
                        str(self.interval_ms),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )

                def _drain() -> None:
                    assert self._pm_proc is not None and self._pm_proc.stdout is not None
                    for line in self._pm_proc.stdout:
                        self._pm_lines.append(line)

                self._pm_reader = threading.Thread(target=_drain, daemon=True)
                self._pm_reader.start()
                return
            except OSError:
                # Fall back seamlessly to user-space IOReport
                self.source = probe_energy_source(
                    allow_sudo=False, preferred=ENERGY_SOURCE_IOREPORT
                )

        if self.source == ENERGY_SOURCE_IOREPORT:
            macmon_bin = shutil.which("macmon")
            if macmon_bin:
                try:
                    self._macmon_proc = subprocess.Popen(
                        [macmon_bin, "pipe", "-i", str(self.interval_ms)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )

                    def _drain_mm() -> None:
                        assert (
                            self._macmon_proc is not None
                            and self._macmon_proc.stdout is not None
                        )
                        for line in self._macmon_proc.stdout:
                            self._macmon_lines.append(line)

                    self._macmon_reader = threading.Thread(target=_drain_mm, daemon=True)
                    self._macmon_reader.start()
                except OSError:
                    self._macmon_proc = None
            if self._ior_session is None:
                try:
                    self._ior_session = IOReportEnergySession()
                    self._ior_session.start()
                except Exception:
                    self._ior_session = None
                    if self._macmon_proc is None:
                        self.source = ENERGY_SOURCE_UNAVAILABLE

    def stop(self) -> EnergySample:
        elapsed = max(1e-6, time.perf_counter() - self._t0)
        if self._pm_proc is not None:
            proc = self._pm_proc
            self._pm_proc = None
            try:
                subprocess.run(
                    ["sudo", "-n", "/bin/kill", "-TERM", str(proc.pid)],
                    capture_output=True,
                    timeout=5.0,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            if self._pm_reader is not None:
                self._pm_reader.join(timeout=2.0)
            pm_sample = parse_powermetrics_output("".join(self._pm_lines), elapsed)
            ior_fallback: EnergySample | None = None
            if self._ior_session is not None:
                sess = self._ior_session
                self._ior_session = None
                ior_fallback = sess.stop()
            if pm_sample.energy_source == ENERGY_SOURCE_POWERMETRICS:
                return pm_sample
            if ior_fallback is not None and ior_fallback.energy_source == ENERGY_SOURCE_IOREPORT:
                return EnergySample(
                    energy_source=ior_fallback.energy_source,
                    elapsed_s=ior_fallback.elapsed_s,
                    gpu_watts=ior_fallback.gpu_watts,
                    cpu_watts=ior_fallback.cpu_watts,
                    system_watts=ior_fallback.system_watts,
                    gpu_joules=ior_fallback.gpu_joules,
                    system_joules=ior_fallback.system_joules,
                    gpu_busy_pct=ior_fallback.gpu_busy_pct,
                    note="ioreport_short_window_fallback",
                )
            return pm_sample

        mm_sample: EnergySample | None = None
        if self._macmon_proc is not None:
            mproc = self._macmon_proc
            self._macmon_proc = None
            try:
                mproc.terminate()
                mproc.wait(timeout=3.0)
            except (OSError, subprocess.TimeoutExpired):
                mproc.kill()
            if self._macmon_reader is not None:
                self._macmon_reader.join(timeout=2.0)
            parsed = parse_macmon_jsonl("".join(self._macmon_lines), elapsed)
            if parsed.energy_source == ENERGY_SOURCE_IOREPORT:
                mm_sample = parsed

        ior_sample: EnergySample | None = None
        if self._ior_session is not None:
            sess = self._ior_session
            self._ior_session = None
            ior_sample = sess.stop()

        if mm_sample is not None:
            return mm_sample
        if ior_sample is not None:
            return ior_sample

        return EnergySample(
            energy_source=ENERGY_SOURCE_UNAVAILABLE,
            elapsed_s=elapsed,
            note="energy_unavailable",
        )


# ---------------------------------------------------------------------------
# Aggregation & Scoreboard / Law 7 Auto-Table Builder (Strict Law 6)
# ---------------------------------------------------------------------------


def _median_or_none(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if _is_finite_number(v)]
    if not clean:
        return None
    return float(statistics.median(clean))


def _fmt_num(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "UNMEASURED"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_pct_ratio(val: float | None, decimals: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "UNMEASURED"
    pct = val * 100.0 if 0.0 <= val <= 1.0 else val
    return f"{pct:.{decimals}f}%"


def _fmt_kl(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "UNMEASURED"
    if val == 0.0:
        return "0.0000"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _fmt_delta_pct(cand: float | None, ref: float | None, *, lower_is_better: bool = False) -> str:
    if not (_is_finite_number(cand) and _is_finite_number(ref)) or float(ref) == 0.0:
        return "n/a"
    c = float(cand)
    r = float(ref)
    if lower_is_better:
        pct = ((r - c) / r) * 100.0
    else:
        pct = ((c - r) / r) * 100.0
    sign = "+" if pct >= 0.0 else ""
    return f"{sign}{pct:.1f}%"


@dataclass
class AggregatedArmCell:
    """Aggregated metrics for one (tranche, case_id, model_pack, arm_id) from VALID rows only."""

    tranche: str
    case_id: str
    model_pack: str
    arm_id: str
    arm_label: str
    arm_role: str
    compute_mode: str
    git_sha: str
    valid_count: int
    source_refs: list[str]
    ttft_cold_ms: float | None
    ttft_warm_ms: float | None
    prefill_tok_s: float | None
    decode_tok_s: float | None
    wall_clock_s: float | None
    tok_per_round: float | None
    draft_ms_per_round: float | None
    verify_ms_per_round: float | None
    launches_per_round: float | None
    gpu_busy_pct: float | None
    native_round_pct: float | None
    top_decline_reason: str | None
    cache_hit_rate: float | None
    gpu_watts: float | None
    gpu_j_per_tok: float | None
    system_j_per_tok: float | None
    energy_source: str
    peak_footprint_gb: float | None
    swap_delta_mb: float | None
    kl_divergence_nats: float | None
    worst_stream_ttft_s: float | None
    ttft_bar_s: float | None


def aggregate_valid_rows(rows: Sequence[QualificationRow]) -> list[AggregatedArmCell]:
    """Group strictly ``VALID`` rows by (tranche, case_id, model_pack, arm_id)."""
    groups: dict[tuple[str, str, str, str], list[QualificationRow]] = defaultdict(list)
    for row in rows:
        if row.status != STATUS_VALID:
            continue
        key = (row.tranche, row.case_id, row.model_pack, row.arm_id)
        groups[key].append(row)

    aggregated: list[AggregatedArmCell] = []
    for key in sorted(groups.keys()):
        bucket = groups[key]
        first = bucket[0]
        declines = [r.top_decline_reason for r in bucket if r.top_decline_reason]
        top_decline = max(set(declines), key=declines.count) if declines else None
        energy_sources = sorted({r.energy_source for r in bucket})
        aggregated.append(
            AggregatedArmCell(
                tranche=first.tranche,
                case_id=first.case_id,
                model_pack=first.model_pack,
                arm_id=first.arm_id,
                arm_label=first.arm_label or first.arm_id,
                arm_role=first.arm_role,
                compute_mode=first.compute_mode,
                git_sha=first.git_sha,
                valid_count=len(bucket),
                source_refs=[r.source_row_ref for r in bucket if r.source_row_ref],
                ttft_cold_ms=_median_or_none([r.ttft_cold_ms for r in bucket]),
                ttft_warm_ms=_median_or_none([r.ttft_warm_ms for r in bucket]),
                prefill_tok_s=_median_or_none([r.prefill_tok_s for r in bucket]),
                decode_tok_s=_median_or_none([r.decode_tok_s for r in bucket]),
                wall_clock_s=_median_or_none([r.wall_clock_s for r in bucket]),
                tok_per_round=_median_or_none([r.tok_per_round for r in bucket]),
                draft_ms_per_round=_median_or_none([r.draft_ms_per_round for r in bucket]),
                verify_ms_per_round=_median_or_none([r.verify_ms_per_round for r in bucket]),
                launches_per_round=_median_or_none([r.launches_per_round for r in bucket]),
                gpu_busy_pct=_median_or_none([r.gpu_busy_pct for r in bucket]),
                native_round_pct=_median_or_none([r.native_round_pct for r in bucket]),
                top_decline_reason=top_decline,
                cache_hit_rate=_median_or_none([r.cache_hit_rate for r in bucket]),
                gpu_watts=_median_or_none([r.gpu_watts for r in bucket]),
                gpu_j_per_tok=_median_or_none([r.gpu_j_per_tok for r in bucket]),
                system_j_per_tok=_median_or_none([r.system_j_per_tok for r in bucket]),
                energy_source=",".join(energy_sources),
                peak_footprint_gb=_median_or_none([r.peak_footprint_gb for r in bucket]),
                swap_delta_mb=_median_or_none([r.swap_delta_mb for r in bucket]),
                kl_divergence_nats=_median_or_none([r.kl_divergence_nats for r in bucket]),
                worst_stream_ttft_s=_median_or_none([r.worst_stream_ttft_s for r in bucket]),
                ttft_bar_s=_median_or_none([r.ttft_bar_s for r in bucket]),
            )
        )
    return aggregated


def find_unmeasured_cells(cells: Sequence[AggregatedArmCell]) -> list[tuple[str, str, str]]:
    """Return Law 7 list of ``(field_name, label, how_to_measure)`` unmeasured across all valid cells."""
    if not cells:
        return list(REQUIRED_RIVAL_SHEET_CELLS)
    missing: list[tuple[str, str, str]] = []
    for attr, label, how in REQUIRED_RIVAL_SHEET_CELLS:
        if all(getattr(cell, attr) is None for cell in cells):
            missing.append((attr, label, how))
    return missing


def summarize_rows(rows: Sequence[QualificationRow]) -> dict[str, Any]:
    """Build structured JSON summary strictly from recorded QualificationRow objects."""
    valid_rows = [r for r in rows if r.status == STATUS_VALID]
    void_rows = [r for r in rows if r.status == STATUS_VOID]
    cells = aggregate_valid_rows(valid_rows)
    unmeasured = find_unmeasured_cells(cells)

    run_ids = sorted({r.run_id for r in rows})
    chips = sorted({r.chip for r in rows})
    macos_builds = sorted({r.macos_build for r in rows})
    mlx_versions = sorted({r.mlx_version for r in rows})
    energy_sources = sorted({r.energy_source for r in rows})
    fan_rpms = [float(r.fan_rpm) for r in valid_rows if _is_finite_number(r.fan_rpm)]
    any_provisional = any(r.provisional for r in rows)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_ids": run_ids,
        "total_rows": len(rows),
        "valid_rows": len(valid_rows),
        "void_rows": len(void_rows),
        "provisional": any_provisional,
        "chips": chips,
        "macos_builds": macos_builds,
        "mlx_versions": mlx_versions,
        "energy_sources": energy_sources,
        "fan_rpm_min": round(min(fan_rpms), 1) if fan_rpms else None,
        "fan_rpm_max": round(max(fan_rpms), 1) if fan_rpms else None,
        "unmeasured_cells": [
            {"field": f, "label": lbl, "measured_by": how}
            for f, lbl, how in unmeasured
        ],
        "cells": [asdict(c) for c in cells],
        "void_ledger": [
            {
                "arm_id": r.arm_id,
                "tranche": r.tranche,
                "case_id": r.case_id,
                "pair_index": r.pair_index,
                "source_row_ref": r.source_row_ref,
                "void_reasons": list(r.void_reasons),
            }
            for r in void_rows
        ],
    }


def _short_refs(refs: Sequence[str], max_show: int = 3) -> str:
    if not refs:
        return "-"
    if len(refs) <= max_show:
        return ", ".join(refs)
    return ", ".join(refs[:max_show]) + f" (+{len(refs) - max_show})"


def render_rival_sheet_markdown(
    rows: Sequence[QualificationRow],
    *,
    title: str = "MTPLX v3 Qualification Scoreboards & Law 7 Rival Sheet",
) -> str:
    """Render Markdown scoreboards and Law 7 decomposition strictly from JSONL rows."""
    valid_rows = [r for r in rows if r.status == STATUS_VALID]
    void_rows = [r for r in rows if r.status == STATUS_VOID]
    cells = aggregate_valid_rows(valid_rows)
    summary = summarize_rows(rows)
    unmeasured = find_unmeasured_cells(cells)

    lines: list[str] = [f"# {title}", ""]

    # Law 6 & Law 7 Top-of-Report Banners (Provisional & Unmeasured Cells Lead!)
    if summary["provisional"]:
        lines.append(
            "> **PROVISIONAL RUN (Law 5 / Law 6):** At least one row was collected "
            "in provisional mode (no verified max-fan lock or non-dedicated box). "
            "Do not use provisional figures as release claims."
        )
        lines.append("")

    if unmeasured:
        missing_names = ", ".join(f"`{lbl}` ({how})" for _f, lbl, how in unmeasured)
        lines.append(
            f"> **Unmeasured Law 7 Cells:** {missing_names}."
        )
        lines.append("")

    if void_rows:
        lines.append(
            f"> **VOID Rows Excluded (Law 6):** `{len(void_rows)}` of `{len(rows)}` "
            "recorded rows were automatically marked `VOID` and excluded from all "
            "aggregates below. See the Void Ledger section for exact reasons."
        )
        lines.append("")

    # Runtime Identity & Provenance Block
    fan_range = (
        f"{summary['fan_rpm_min']}–{summary['fan_rpm_max']} RPM"
        if summary["fan_rpm_min"] is not None
        else "UNMEASURED"
    )
    lines.extend(
        [
            "## Runtime Identity & Provenance",
            "",
            f"- **Run IDs:** {', '.join(f'`{x}`' for x in summary['run_ids']) or '`none`'}",
            f"- **Rows:** `{summary['valid_rows']}` `VALID`, `{summary['void_rows']}` `VOID` (`{summary['total_rows']}` total)",
            f"- **Chip / macOS / MLX:** `{', '.join(summary['chips'])}` / `{', '.join(summary['macos_builds'])}` / `{', '.join(summary['mlx_versions'])}`",
            f"- **Verified Fan RPM:** `{fan_range}`",
            f"- **Energy Source(s):** `{', '.join(summary['energy_sources'])}`",
            "",
        ]
    )

    # Index cells by (tranche, case_id, model_pack)
    by_case: dict[tuple[str, str, str], list[AggregatedArmCell]] = defaultdict(list)
    for cell in cells:
        by_case[(cell.tranche, cell.case_id, cell.model_pack)].append(cell)

    # ------------------------------------------------------------------
    # Scoreboard Line 1: MTPLX v3 Lossless vs Last Release (v2.13.3)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "## Scoreboard Line 1: MTPLX v3 Lossless vs Last Release (v2.13.3)",
            "",
            "| Tranche | Case | Model Pack | Arm | Decode (tok/s) | vs Release | Prefill (tok/s) | TTFT Cold/Warm (ms) | Wall (s) | Peak GB | Cache Hit | Native % | GPU J/tok | Sys J/tok | KL (nats) | Rows |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    line1_rows = 0
    for key in sorted(by_case.keys()):
        group = by_case[key]
        rel = [c for c in group if c.arm_role == ROLE_BASELINE_RELEASE]
        cand = [c for c in group if c.arm_role == ROLE_CANDIDATE_LOSSLESS]
        if not rel and not cand:
            continue
        ref_decode = rel[0].decode_tok_s if rel else None
        for c in rel + cand:
            delta = (
                "baseline"
                if c.arm_role == ROLE_BASELINE_RELEASE
                else _fmt_delta_pct(c.decode_tok_s, ref_decode)
            )
            ttft_pair = f"{_fmt_num(c.ttft_cold_ms, 1)} / {_fmt_num(c.ttft_warm_ms, 1)}"
            lines.append(
                f"| {c.tranche} | `{c.case_id}` | `{c.model_pack}` | {c.arm_label} (`{c.git_sha[:9]}`) "
                f"| {_fmt_num(c.decode_tok_s, 1)} | {delta} | {_fmt_num(c.prefill_tok_s, 1)} "
                f"| {ttft_pair} | {_fmt_num(c.wall_clock_s, 2)} | {_fmt_num(c.peak_footprint_gb, 2)} "
                f"| {_fmt_pct_ratio(c.cache_hit_rate)} | {_fmt_num(c.native_round_pct, 1, '%')} "
                f"| {_fmt_num(c.gpu_j_per_tok, 4)} | {_fmt_num(c.system_j_per_tok, 4)} "
                f"| {_fmt_kl(c.kl_divergence_nats)} | `{_short_refs(c.source_refs)}` |"
            )
            line1_rows += 1
    if line1_rows == 0:
        lines.append("| - | *No valid rows for Line 1* | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # ------------------------------------------------------------------
    # Scoreboard Line 2: MTPLX v3 Lossless vs External Engine (Exact & Default)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "## Scoreboard Line 2: MTPLX v3 Lossless vs External Engine (Exact & Default)",
            "",
            "| Tranche | Case | Model Pack | Arm (Mode) | Decode (tok/s) | vs External | TTFT Warm (ms) | Wall (s) | Tok/rd | Draft/Verify (ms/rd) | Launches/rd | GPU Busy | GPU J/tok | Sys J/tok | Peak GB | KL (nats) | Rows |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    line2_rows = 0
    for key in sorted(by_case.keys()):
        group = by_case[key]
        cand = [c for c in group if c.arm_role == ROLE_CANDIDATE_LOSSLESS]
        ext_exact = [c for c in group if c.arm_role == ROLE_EXTERNAL_EXACT]
        ext_def = [c for c in group if c.arm_role == ROLE_EXTERNAL_DEFAULT]
        if not (ext_exact or ext_def):
            continue
        ref_ext = ext_def[0].decode_tok_s if ext_def else ext_exact[0].decode_tok_s
        for c in cand + ext_exact + ext_def:
            delta = (
                _fmt_delta_pct(c.decode_tok_s, ref_ext)
                if c.arm_role == ROLE_CANDIDATE_LOSSLESS
                else ("ref-default" if c.arm_role == ROLE_EXTERNAL_DEFAULT else "ref-exact")
            )
            dv_ms = f"{_fmt_num(c.draft_ms_per_round, 2)} / {_fmt_num(c.verify_ms_per_round, 2)}"
            lines.append(
                f"| {c.tranche} | `{c.case_id}` | `{c.model_pack}` | {c.arm_label} (`{c.compute_mode}`) "
                f"| {_fmt_num(c.decode_tok_s, 1)} | {delta} | {_fmt_num(c.ttft_warm_ms, 1)} "
                f"| {_fmt_num(c.wall_clock_s, 2)} | {_fmt_num(c.tok_per_round, 2)} "
                f"| {dv_ms} | {_fmt_num(c.launches_per_round, 1)} | {_fmt_num(c.gpu_busy_pct, 1, '%')} "
                f"| {_fmt_num(c.gpu_j_per_tok, 4)} | {_fmt_num(c.system_j_per_tok, 4)} "
                f"| {_fmt_num(c.peak_footprint_gb, 2)} | {_fmt_kl(c.kl_divergence_nats)} "
                f"| `{_short_refs(c.source_refs)}` |"
            )
            line2_rows += 1
    if line2_rows == 0:
        lines.append("| - | *No valid external-engine rows for Line 2* | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # ------------------------------------------------------------------
    # Scoreboard Line 3: MTPLX v3 Opt-In S-Mode (Std & Extreme) vs External Default
    # ------------------------------------------------------------------
    lines.extend(
        [
            "## Scoreboard Line 3: MTPLX v3 Opt-In S-Mode (Standard & Extreme) vs External Default",
            "",
            "| Tranche | Case | Model Pack | Arm (Compute Mode) | Decode (tok/s) | vs Lossless | vs Ext Default | Prefill (tok/s) | Wall (s) | Peak GB | GPU J/tok | Sys J/tok | KL (nats) | Rows |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    line3_rows = 0
    for key in sorted(by_case.keys()):
        group = by_case[key]
        sm_std = [c for c in group if c.arm_role == ROLE_CANDIDATE_SMODE_STD]
        sm_ext = [c for c in group if c.arm_role == ROLE_CANDIDATE_SMODE_EXTREME]
        if not (sm_std or sm_ext):
            continue
        lossless = [c for c in group if c.arm_role == ROLE_CANDIDATE_LOSSLESS]
        ext_def = [c for c in group if c.arm_role == ROLE_EXTERNAL_DEFAULT]
        ref_ll = lossless[0].decode_tok_s if lossless else None
        ref_ext = ext_def[0].decode_tok_s if ext_def else None
        for c in lossless + sm_std + sm_ext + ext_def:
            d_ll = (
                "lossless"
                if c.arm_role == ROLE_CANDIDATE_LOSSLESS
                else _fmt_delta_pct(c.decode_tok_s, ref_ll)
            )
            d_ext = (
                "ext-default"
                if c.arm_role == ROLE_EXTERNAL_DEFAULT
                else _fmt_delta_pct(c.decode_tok_s, ref_ext)
            )
            lines.append(
                f"| {c.tranche} | `{c.case_id}` | `{c.model_pack}` | {c.arm_label} (`{c.compute_mode}`) "
                f"| {_fmt_num(c.decode_tok_s, 1)} | {d_ll} | {d_ext} | {_fmt_num(c.prefill_tok_s, 1)} "
                f"| {_fmt_num(c.wall_clock_s, 2)} | {_fmt_num(c.peak_footprint_gb, 2)} "
                f"| {_fmt_num(c.gpu_j_per_tok, 4)} | {_fmt_num(c.system_j_per_tok, 4)} "
                f"| {_fmt_kl(c.kl_divergence_nats)} | `{_short_refs(c.source_refs)}` |"
            )
            line3_rows += 1
    if line3_rows == 0:
        lines.append("| - | *No valid S-Mode rows for Line 3* | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # ------------------------------------------------------------------
    # Full Law 7 Rival Sheet Decomposition Table
    # ------------------------------------------------------------------
    lines.extend(
        [
            "## Law 7 Full Decomposition Sheet (All Valid Cells)",
            "",
            "| Tranche | Case | Arm | n | Decode | Tok/rd | Draft ms/rd | Verify ms/rd | Launches/rd | GPU Busy | Native % | Top Decline | Cache Hit | GPU W | GPU J/tok | Sys J/tok | Energy Src | Peak GB | Swap dMB | KL (nats) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for c in cells:
        lines.append(
            f"| {c.tranche} | `{c.case_id}` | {c.arm_label} | {c.valid_count} "
            f"| {_fmt_num(c.decode_tok_s, 1)} | {_fmt_num(c.tok_per_round, 2)} "
            f"| {_fmt_num(c.draft_ms_per_round, 2)} | {_fmt_num(c.verify_ms_per_round, 2)} "
            f"| {_fmt_num(c.launches_per_round, 1)} | {_fmt_num(c.gpu_busy_pct, 1, '%')} "
            f"| {_fmt_num(c.native_round_pct, 1, '%')} | `{c.top_decline_reason or 'none'}` "
            f"| {_fmt_pct_ratio(c.cache_hit_rate)} | {_fmt_num(c.gpu_watts, 1)} "
            f"| {_fmt_num(c.gpu_j_per_tok, 4)} | {_fmt_num(c.system_j_per_tok, 4)} "
            f"| `{c.energy_source}` | {_fmt_num(c.peak_footprint_gb, 2)} "
            f"| {_fmt_num(c.swap_delta_mb, 1)} | {_fmt_kl(c.kl_divergence_nats)} |"
        )
    if not cells:
        lines.append("| - | *No valid cells* | - | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")

    # ------------------------------------------------------------------
    # Concurrency Bar Gate Summary (if Tranche 5 present)
    # ------------------------------------------------------------------
    conc_cells = [c for c in cells if c.worst_stream_ttft_s is not None or c.ttft_bar_s is not None]
    if conc_cells:
        lines.extend(
            [
                "## Unified Concurrency TTFT Gate",
                "",
                "| Tranche | Case | Arm | Worst Stream TTFT (s) | Gate Bar (s) | Verdict | Rows |",
                "|---|---|---|---:|---:|---|---|",
            ]
        )
        for c in conc_cells:
            verdict = "n/a"
            if _is_finite_number(c.worst_stream_ttft_s) and _is_finite_number(c.ttft_bar_s):
                verdict = "PASS" if float(c.worst_stream_ttft_s) <= float(c.ttft_bar_s) else "FAIL"
            lines.append(
                f"| {c.tranche} | `{c.case_id}` | {c.arm_label} "
                f"| {_fmt_num(c.worst_stream_ttft_s, 3)} | {_fmt_num(c.ttft_bar_s, 2)} "
                f"| **{verdict}** | `{_short_refs(c.source_refs)}` |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Void / Excluded Rows Ledger (Law 6 Transparency)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "## Void / Excluded Rows Ledger",
            "",
            "| Source Row | Tranche | Case | Arm | Pair | Void Reasons |",
            "|---|---|---|---|---:|---|",
        ]
    )
    if void_rows:
        for r in void_rows:
            reasons_txt = "; ".join(r.void_reasons) if r.void_reasons else "unspecified"
            lines.append(
                f"| `{r.source_row_ref or '-'}` | {r.tranche} | `{r.case_id}` "
                f"| {r.arm_label or r.arm_id} | {r.pair_index} | `{reasons_txt}` |"
            )
    else:
        lines.append("| - | - | *Zero void rows* | - | - | - |")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MTPLX v3 Law 7 Rival Sheet Validator & Auto-Table Generator"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser(
        "render", help="Render Markdown rival sheet & JSON summary strictly from JSONL rows"
    )
    p_render.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more qualification JSONL files",
    )
    p_render.add_argument("--out", type=Path, default=None, help="Output Markdown path")
    p_render.add_argument(
        "--json-summary", type=Path, default=None, help="Optional JSON summary path"
    )
    p_render.add_argument(
        "--title",
        default="MTPLX v3 Qualification Scoreboards & Law 7 Rival Sheet",
        help="Markdown document title",
    )
    p_render.add_argument(
        "--max-swap-delta-mb",
        type=float,
        default=DEFAULT_MAX_SWAP_DELTA_MB,
        help="Swap growth threshold in MB above which a row is auto-VOIDed",
    )

    p_val = sub.add_parser("validate", help="Validate JSONL rows and print VALID/VOID breakdown")
    p_val.add_argument("--input", type=Path, nargs="+", required=True)
    p_val.add_argument(
        "--fail-on-void",
        action="store_true",
        help="Exit non-zero if any VOID row is present",
    )
    p_val.add_argument(
        "--max-swap-delta-mb", type=float, default=DEFAULT_MAX_SWAP_DELTA_MB
    )

    p_probe = sub.add_parser(
        "probe-energy", help="Probe available energy backend (powermetrics -> IOReport -> unavailable)"
    )
    p_probe.add_argument(
        "--no-sudo",
        action="store_true",
        help="Disable sudo powermetrics check (tests user-space IOReport fallback)",
    )
    p_probe.add_argument(
        "--sample-ms",
        type=int,
        default=0,
        help="If > 0, take a short read-only sample window (ms) and print watts",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.command == "probe-energy":
        src = probe_energy_source(allow_sudo=not args.no_sudo)
        payload: dict[str, Any] = {"energy_source": src, "allow_sudo": not args.no_sudo}
        if args.sample_ms > 0 and src != ENERGY_SOURCE_UNAVAILABLE:
            sampler = EnergyWindowSampler(
                allow_sudo=not args.no_sudo,
                interval_ms=min(200, max(100, args.sample_ms // 2)),
                source_override=src,
            )
            sampler.start()
            time.sleep(max(0.05, args.sample_ms / 1000.0))
            sample = sampler.stop()
            payload["sample"] = asdict(sample)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "validate":
        rows = load_rows_jsonl(
            args.input,
            revalidate=True,
            max_swap_delta_mb=args.max_swap_delta_mb,
        )
        summary = summarize_rows(rows)
        print(
            json.dumps(
                {
                    "total_rows": summary["total_rows"],
                    "valid_rows": summary["valid_rows"],
                    "void_rows": summary["void_rows"],
                    "void_ledger": summary["void_ledger"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        if args.fail_on_void and summary["void_rows"] > 0:
            return 1
        return 0

    if args.command == "render":
        rows = load_rows_jsonl(
            args.input,
            revalidate=True,
            max_swap_delta_mb=args.max_swap_delta_mb,
        )
        md = render_rival_sheet_markdown(rows, title=args.title)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
        else:
            print(md)
        if args.json_summary is not None:
            args.json_summary.parent.mkdir(parents=True, exist_ok=True)
            args.json_summary.write_text(
                json.dumps(summarize_rows(rows), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
