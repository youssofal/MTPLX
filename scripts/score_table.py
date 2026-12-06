#!/usr/bin/env python3
"""Generate the 12-metric MTPLX Markdown scorecard directly from raw JSON receipts.

Rules enforced:
- Single deterministic generator: zero hardcoded numbers, zero manual retyping.
- Stage-split native percentages: ``prefill_native_pct``, ``draft_native_pct``,
  and ``verify_native_pct``. ``native_round_pct = min(draft, verify)`` when both
  denominators are > 0, ``verify_native_pct`` for pure AR, and ``null`` (``--``)
  at 0 rounds (never ``100.0``).
- Auto-voids rows with unexpected silent fallbacks (``native_round_pct < 95%``
  or unexpected non-zero ``decline_counters``), missing ``thermal_pressure``
  start->end, or ``max_tokens <= 512`` on headline / uncapped checks.
- Flags non-interleaved comparisons with ``|delta T_die| > 10 C`` or
  ``|delta ts| > 15 min``.
- Computes length-normalized wall time whenever output token counts differ from
  the matched baseline by more than 10%.
- Sorts severe regressions (<= -20%), voided rows, regressions (< -5%),
  external-engine losses (< 0%), and rows with blank cells (``--``) to ROW 1.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any

VALID_THERMAL_LEVELS = frozenset(
    {"nominal", "moderate", "heavy", "trapping", "sleeping", "critical"}
)
BLANK = "--"
REGRESSION_WARN_PCT = -5.0
REGRESSION_HALT_PCT = -20.0
DEFAULT_NATIVE_FLOOR_PCT = 95.0
DEFAULT_MAX_TEMP_DELTA_C = 10.0
DEFAULT_MAX_TIME_DELTA_MIN = 15.0
LENGTH_NORM_DIFF_RATIO = 0.10


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_timestamp_s(val: Any) -> float | None:
    num = _to_float(val)
    if num is not None:
        return num
    if isinstance(val, str) and val.strip():
        text = val.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    return None


def _nested_get(obj: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = obj
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def compute_stage_native_pct(
    raw: dict[str, Any],
) -> tuple[float | None, float | None, float | None, float | None, list[str]]:
    """Return ``(prefill_pct, draft_pct, verify_pct, native_round_pct, errors)``."""
    errors: list[str] = []

    def _ratio(num_key: str, den_key: str, pct_key: str) -> tuple[float | None, int | None]:
        num = _to_int(_nested_get(raw, (num_key,), ("runtime_receipt", num_key), ("native", num_key)))
        den = _to_int(_nested_get(raw, (den_key,), ("runtime_receipt", den_key), ("native", den_key)))
        claimed = _to_float(
            _nested_get(raw, (pct_key,), ("runtime_receipt", pct_key), ("native", pct_key))
        )
        if den is not None:
            if den <= 0:
                if claimed is not None and claimed >= 99.9:
                    errors.append(f"invalid_{pct_key}_100_at_zero_rounds")
                return None, 0
            if num is not None:
                pct = max(0.0, min(100.0, (num / den) * 100.0))
                return pct, den
        return claimed, den

    pre_pct, _ = _ratio("prefill_native_steps", "prefill_total_steps", "prefill_native_pct")
    dft_pct, dft_den = _ratio("draft_native_rounds", "draft_total_rounds", "draft_native_pct")
    ver_pct, ver_den = _ratio("verify_native_rounds", "verify_total_rounds", "verify_native_pct")

    claimed_round = _to_float(
        _nested_get(
            raw,
            ("native_round_pct",),
            ("runtime_receipt", "native_round_pct"),
            ("native", "native_round_pct"),
        )
    )
    total_rounds = _to_int(
        _nested_get(raw, ("total_rounds",), ("verify_calls",), ("runtime_receipt", "total_rounds"))
    )

    if dft_den is not None and ver_den is not None:
        if dft_den > 0 and ver_den > 0 and dft_pct is not None and ver_pct is not None:
            native_round = min(dft_pct, ver_pct)
        elif ver_den > 0 and ver_pct is not None:
            native_round = ver_pct
        else:
            native_round = None
            if claimed_round is not None and claimed_round >= 99.9:
                errors.append("invalid_native_round_pct_100_at_zero_rounds")
    elif dft_pct is not None and ver_pct is not None:
        native_round = min(dft_pct, ver_pct)
    elif ver_pct is not None and (dft_den is None or dft_den == 0):
        native_round = ver_pct
    elif total_rounds == 0:
        native_round = None
        if claimed_round is not None and claimed_round >= 99.9:
            errors.append("invalid_native_round_pct_100_at_zero_rounds")
    else:
        native_round = claimed_round

    return pre_pct, dft_pct, ver_pct, native_round, errors


def _extract_thermal(raw: dict[str, Any]) -> tuple[str | None, str | None, bool]:
    tp = raw.get("thermal_pressure")
    start: Any = raw.get("thermal_pressure_start")
    end: Any = raw.get("thermal_pressure_end")
    if isinstance(tp, dict):
        start = start if start is not None else tp.get("start")
        end = end if end is not None else tp.get("end")
    elif isinstance(tp, str) and tp.strip():
        s = tp.strip().lower()
        if "->" in s:
            left, right = s.split("->", 1)
            start = start or left.strip()
            end = end or right.strip()
        elif start is None and end is None:
            # Single level without explicit start->end is flagged incomplete.
            return s if s in VALID_THERMAL_LEVELS else None, None, False

    s_norm = str(start).strip().lower() if isinstance(start, str) and start.strip() else None
    e_norm = str(end).strip().lower() if isinstance(end, str) and end.strip() else None
    valid = (s_norm in VALID_THERMAL_LEVELS) and (e_norm in VALID_THERMAL_LEVELS)
    return s_norm, e_norm, valid


def _extract_unexpected_declines(raw: dict[str, Any]) -> dict[str, int]:
    declines = _nested_get(
        raw,
        ("decline_counters",),
        ("runtime_receipt", "decline_counters"),
    )
    if not isinstance(declines, dict):
        return {}
    expected = set(raw.get("expected_declines") or ())
    out: dict[str, int] = {}
    for key, val in sorted(declines.items()):
        if key in expected:
            continue
        count = _to_int(val)
        if count is not None and count > 0:
            out[str(key)] = count
    return out


def _fmt(val: float | None, digits: int = 1, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return BLANK
    return f"{val:.{digits}f}{suffix}"


def _fmt_int(val: int | None) -> str:
    if val is None:
        return BLANK
    return f"{val:,}"


def _fmt_delta(pct: float | None) -> str:
    if pct is None or not math.isfinite(pct):
        return BLANK
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.1f}%"


def _pct_change_higher_better(cand: float | None, ref: float | None) -> float | None:
    if cand is None or ref is None or ref <= 0:
        return None
    return ((cand - ref) / ref) * 100.0


def _pct_change_lower_better(cand: float | None, ref: float | None) -> float | None:
    """Positive means candidate is faster (smaller wall/latency)."""
    if cand is None or ref is None or ref <= 0:
        return None
    return ((ref - cand) / ref) * 100.0


@dataclass
class ScoredRow:
    source_file: str
    run_id: str
    group_key: str
    engine: str
    role: str  # candidate | prior_main | prior_v3 | external
    model: str
    mode: str
    tier: str
    headline: bool
    interleaved: bool
    timestamp_s: float | None
    die_temp_c: float | None
    max_tokens: int | None
    temperature: float | None

    # Metric 1: Pi / task wall clock & output length
    wall_s: float | None
    output_tokens: int | None
    s_per_1k_tok: float | None
    norm_wall_s: float | None = None
    norm_wall_ref_tokens: int | None = None

    # Metric 2: Decode tok/s
    decode_tok_s: float | None = None
    decode_sustained_tok_s: float | None = None

    # Metric 3: Long-context decay curve
    long_ctx_curve: str = BLANK

    # Metric 4: Prefill tok/s
    prefill_tok_s: float | None = None

    # Metric 5: TTFT + cache hit %
    ttft_cold_s: float | None = None
    ttft_warm_s: float | None = None
    cache_hit_pct: float | None = None

    # Metric 6: GPU util %
    gpu_util_pct: float | None = None

    # Metric 7: Memory fabric BW
    mem_bw_gb_s: float | None = None
    mem_bw_pct: float | None = None

    # Metric 8: Energy (Package / GPU / CPU J/tok & W)
    pkg_j_tok: float | None = None
    gpu_j_tok: float | None = None
    cpu_j_tok: float | None = None
    pkg_watts: float | None = None

    # Metric 9: Metal dispatches & CBs
    dispatches_direct: float | None = None
    dispatches_indirect: float | None = None
    cbs_per_round: float | None = None
    gpu_ms_per_dispatch: float | None = None

    # Metric 10: Python overhead
    eager_steps: int | None = None
    host_syncs: int | None = None
    cpu_ms_per_round: float | None = None

    # Metric 11: Peak RAM & max KV
    peak_ram_gb: float | None = None
    max_ctx_tokens: int | None = None

    # Metric 12: Quality, thermal, native stage %
    mean_kl: float | None = None
    accept_pct: float | None = None
    thermal_start: str | None = None
    thermal_end: str | None = None
    prefill_native_pct: float | None = None
    draft_native_pct: float | None = None
    verify_native_pct: float | None = None
    native_round_pct: float | None = None
    unexpected_declines: dict[str, int] = field(default_factory=dict)

    # Derived comparisons & gating
    prior_delta_pct: float | None = None
    external_delta_pct: float | None = None
    void_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blank_count: int = 0

    def is_void(self) -> bool:
        return bool(self.void_reasons)

    def is_halt_regression(self) -> bool:
        return self.prior_delta_pct is not None and self.prior_delta_pct <= REGRESSION_HALT_PCT

    def is_regression(self) -> bool:
        return self.prior_delta_pct is not None and self.prior_delta_pct < REGRESSION_WARN_PCT

    def is_external_loss(self) -> bool:
        return self.external_delta_pct is not None and self.external_delta_pct < 0.0

    def status_badge(self) -> str:
        tags: list[str] = []
        if self.is_halt_regression():
            tags.append("HALT(<-20%)")
        if self.is_void():
            tags.append("VOID")
        if self.is_regression() and not self.is_halt_regression():
            tags.append("REGR(<-5%)")
        if self.is_external_loss():
            tags.append("EXT_LOSS")
        if self.blank_count > 0:
            tags.append(f"BLANKS({self.blank_count})")
        return " ".join(tags) if tags else "OK"

    def sort_key(self) -> tuple[Any, ...]:
        if self.is_halt_regression():
            bucket = 0
        elif self.is_void():
            bucket = 1
        elif self.is_regression():
            bucket = 2
        elif self.is_external_loss():
            bucket = 3
        elif self.blank_count > 0:
            bucket = 4
        else:
            bucket = 5
        worst_delta = min(
            [d for d in (self.prior_delta_pct, self.external_delta_pct) if d is not None],
            default=0.0,
        )
        return (bucket, worst_delta, -self.blank_count, self.group_key, self.run_id)


def _format_long_ctx(raw: dict[str, Any]) -> str:
    curve = raw.get("long_ctx_decode") or raw.get("decay_curve")
    if isinstance(curve, dict) and curve:
        parts = []
        for k, v in curve.items():
            fv = _to_float(v)
            if fv is not None:
                parts.append(f"{k}:{fv:.1f}")
        if parts:
            return " ".join(parts)
    if isinstance(curve, str) and curve.strip():
        return curve.strip()
    return BLANK


def parse_receipt(
    raw: dict[str, Any],
    source_file: str,
    *,
    native_floor_pct: float,
    require_uncapped: bool,
) -> ScoredRow:
    role = str(raw.get("role") or ("external" if raw.get("is_external_engine") else "candidate")).strip().lower()
    engine = str(raw.get("engine") or "mtplx").strip()
    model = str(raw.get("model") or BLANK).strip()
    mode = str(raw.get("mode") or _nested_get(raw, ("smode_runtime", "mode")) or "lossless").strip()
    tier = str(raw.get("tier") or "product").strip().lower()
    headline = bool(raw.get("headline", False))
    interleaved = bool(raw.get("interleaved", False))
    run_id = str(raw.get("run_id") or raw.get("id") or f"{engine}:{model}:{mode}").strip()
    group_key = str(raw.get("group") or raw.get("task") or f"{model}|{mode}|{tier}").strip()

    wall_s = _to_float(
        _nested_get(raw, ("wall_s",), ("pi_wall_s",), ("request_elapsed_s",), ("decode_elapsed_s",))
    )
    out_tok = _to_int(
        _nested_get(raw, ("output_tokens",), ("completion_tokens",), ("tokens_out",))
    )
    s_per_1k = (wall_s / out_tok * 1000.0) if (wall_s is not None and out_tok and out_tok > 0) else None
    max_tokens = _to_int(raw.get("max_tokens"))
    temperature = _to_float(_nested_get(raw, ("temperature",), ("sampler", "temperature")))

    pre_pct, dft_pct, ver_pct, native_round, native_errs = compute_stage_native_pct(raw)
    t_start, t_end, thermal_valid = _extract_thermal(raw)
    unexpected_declines = _extract_unexpected_declines(raw)

    void_reasons: list[str] = list(native_errs)
    warnings: list[str] = []

    if raw.get("void") is True:
        void_reasons.append(str(raw.get("void_reason") or "marked_void_in_receipt"))
    if not thermal_valid:
        void_reasons.append("missing_or_invalid_thermal_pressure_start_end")
    if (headline or require_uncapped) and max_tokens is not None and max_tokens <= 512:
        void_reasons.append(f"short_cap_max_tokens_{max_tokens}_banned_for_headline")
    if role != "external":
        if native_round is not None and native_round < native_floor_pct:
            void_reasons.append(
                f"silent_fallback_native_round_pct_{native_round:.2f}_below_{native_floor_pct:.1f}"
            )
        if unexpected_declines:
            keys = ",".join(f"{k}={v}" for k, v in unexpected_declines.items())
            void_reasons.append(f"unexpected_decline_counters:{keys}")
    if t_end in ("heavy", "trapping", "critical"):
        warnings.append(f"thermal_end={t_end}")

    # Energy fields (support nested energy/pulse dict or flat fields)
    pkg_j = _to_float(
        _nested_get(raw, ("pkg_j_tok",), ("energy", "package_j_tok"), ("energy_j_tok",))
    )
    gpu_j = _to_float(_nested_get(raw, ("gpu_j_tok",), ("energy", "gpu_j_tok")))
    cpu_j = _to_float(_nested_get(raw, ("cpu_j_tok",), ("energy", "cpu_j_tok")))
    if pkg_j is None:
        total_j = _to_float(_nested_get(raw, ("energy_joules",), ("energy", "package_joules")))
        if total_j is not None and out_tok and out_tok > 0:
            pkg_j = total_j / out_tok
    pkg_w = _to_float(_nested_get(raw, ("pkg_watts",), ("energy", "package_watts"), ("watts",)))

    # Metal dispatches direct + indirect
    disp_dir = _to_float(
        _nested_get(
            raw,
            ("dispatches_direct",),
            ("metal", "dispatches_direct"),
            ("launches_per_round",),
        )
    )
    disp_ind = _to_float(
        _nested_get(raw, ("dispatches_indirect",), ("metal", "dispatches_indirect"))
    )
    cbs_rd = _to_float(
        _nested_get(raw, ("cbs_per_round",), ("metal", "cbs_per_round"))
    )
    ms_disp = _to_float(
        _nested_get(raw, ("gpu_ms_per_dispatch",), ("metal", "gpu_ms_per_dispatch"))
    )

    row = ScoredRow(
        source_file=source_file,
        run_id=run_id,
        group_key=group_key,
        engine=engine,
        role=role,
        model=model,
        mode=mode,
        tier=tier,
        headline=headline,
        interleaved=interleaved,
        timestamp_s=_parse_timestamp_s(
            _nested_get(raw, ("completed_at_s",), ("timestamp",), ("completed_at",))
        ),
        die_temp_c=_to_float(_nested_get(raw, ("die_temp_c",), ("thermal", "die_temp_c"))),
        max_tokens=max_tokens,
        temperature=temperature,
        wall_s=wall_s,
        output_tokens=out_tok,
        s_per_1k_tok=s_per_1k,
        decode_tok_s=_to_float(_nested_get(raw, ("decode_tok_s",), ("decode", "tok_s"))),
        decode_sustained_tok_s=_to_float(
            _nested_get(raw, ("decode_sustained_tok_s",), ("decode", "sustained_tok_s"))
        ),
        long_ctx_curve=_format_long_ctx(raw),
        prefill_tok_s=_to_float(_nested_get(raw, ("prefill_tok_s",), ("prefill", "tok_s"))),
        ttft_cold_s=_to_float(_nested_get(raw, ("ttft_cold_s",), ("ttft_s",))),
        ttft_warm_s=_to_float(_nested_get(raw, ("ttft_warm_s",))),
        cache_hit_pct=_to_float(
            _nested_get(raw, ("prefix_cache_hit_pct",), ("cache_hit_pct",))
        ),
        gpu_util_pct=_to_float(_nested_get(raw, ("gpu_util_pct",), ("pulse", "gpu_util_pct"))),
        mem_bw_gb_s=_to_float(_nested_get(raw, ("mem_bw_gb_s",), ("pulse", "mem_bw_gb_s"))),
        mem_bw_pct=_to_float(_nested_get(raw, ("mem_bw_pct",), ("pulse", "mem_bw_pct"))),
        pkg_j_tok=pkg_j,
        gpu_j_tok=gpu_j,
        cpu_j_tok=cpu_j,
        pkg_watts=pkg_w,
        dispatches_direct=disp_dir,
        dispatches_indirect=disp_ind,
        cbs_per_round=cbs_rd,
        gpu_ms_per_dispatch=ms_disp,
        eager_steps=_to_int(_nested_get(raw, ("eager_steps",), ("python_overhead", "eager_steps"))),
        host_syncs=_to_int(_nested_get(raw, ("host_syncs",), ("python_overhead", "host_syncs"))),
        cpu_ms_per_round=_to_float(
            _nested_get(raw, ("cpu_ms_per_round",), ("python_overhead", "cpu_ms_per_round"))
        ),
        peak_ram_gb=_to_float(
            _nested_get(raw, ("peak_ram_gb",), ("peak_memory_gb",), ("memory", "peak_gb"))
        ),
        max_ctx_tokens=_to_int(
            _nested_get(raw, ("max_ctx_tokens",), ("max_kv_tokens",), ("memory", "max_ctx_tokens"))
        ),
        mean_kl=_to_float(_nested_get(raw, ("mean_kl",), ("quality", "mean_kl"))),
        accept_pct=_to_float(_nested_get(raw, ("accept_pct",), ("quality", "accept_pct"))),
        thermal_start=t_start,
        thermal_end=t_end,
        prefill_native_pct=pre_pct,
        draft_native_pct=dft_pct,
        verify_native_pct=ver_pct,
        native_round_pct=native_round,
        unexpected_declines=unexpected_declines,
        prior_delta_pct=_to_float(raw.get("prior_delta_pct")),
        external_delta_pct=_to_float(raw.get("external_delta_pct")),
        void_reasons=void_reasons,
        warnings=warnings,
    )
    return row


def attach_comparisons(
    rows: list[ScoredRow],
    *,
    max_temp_delta_c: float,
    max_time_delta_min: float,
) -> None:
    """Attach prior-baseline and external-engine deltas + length-normalized wall."""
    by_group: dict[str, list[ScoredRow]] = {}
    for row in rows:
        by_group.setdefault(row.group_key, []).append(row)

    for group_rows in by_group.values():
        priors = [r for r in group_rows if r.role in ("prior_v3", "prior_main") and not r.is_void()]
        externals = [r for r in group_rows if r.role == "external" and not r.is_void()]
        prior_ref = priors[0] if priors else None
        # Best-vs-best against external engines (highest decode tok/s, or lowest wall_s).
        ext_ref = None
        if externals:
            ext_ref = max(
                externals,
                key=lambda r: (
                    r.decode_tok_s if r.decode_tok_s is not None else -1.0,
                    -(r.wall_s if r.wall_s is not None else 1e18),
                ),
            )

        for row in group_rows:
            if row.role != "candidate":
                continue
            if prior_ref is not None and row.prior_delta_pct is None:
                row.prior_delta_pct = _compare_pair(
                    row, prior_ref, "prior", max_temp_delta_c, max_time_delta_min
                )
            if ext_ref is not None and row.external_delta_pct is None:
                row.external_delta_pct = _compare_pair(
                    row, ext_ref, "external", max_temp_delta_c, max_time_delta_min
                )

            norm_ref = ext_ref or prior_ref
            if (
                norm_ref is not None
                and row.wall_s is not None
                and row.output_tokens
                and norm_ref.output_tokens
                and row.output_tokens > 0
                and norm_ref.output_tokens > 0
            ):
                diff_ratio = abs(row.output_tokens - norm_ref.output_tokens) / max(
                    norm_ref.output_tokens, 1
                )
                if diff_ratio > LENGTH_NORM_DIFF_RATIO:
                    row.norm_wall_s = row.wall_s * (norm_ref.output_tokens / row.output_tokens)
                    row.norm_wall_ref_tokens = norm_ref.output_tokens


def _compare_pair(
    cand: ScoredRow,
    ref: ScoredRow,
    label: str,
    max_temp_delta_c: float,
    max_time_delta_min: float,
) -> float | None:
    if cand.die_temp_c is not None and ref.die_temp_c is not None:
        dt_c = abs(cand.die_temp_c - ref.die_temp_c)
        if dt_c > max_temp_delta_c:
            cand.void_reasons.append(f"{label}_temp_gap_{dt_c:.1f}C_gt_{max_temp_delta_c:.1f}C")
    if not (cand.interleaved and ref.interleaved):
        if cand.timestamp_s is not None and ref.timestamp_s is not None:
            dt_min = abs(cand.timestamp_s - ref.timestamp_s) / 60.0
            if dt_min > max_time_delta_min:
                cand.void_reasons.append(
                    f"{label}_non_interleaved_time_gap_{dt_min:.1f}m_gt_{max_time_delta_min:.1f}m"
                )
    if cand.decode_tok_s is not None and ref.decode_tok_s is not None:
        return _pct_change_higher_better(cand.decode_tok_s, ref.decode_tok_s)
    if cand.s_per_1k_tok is not None and ref.s_per_1k_tok is not None:
        return _pct_change_lower_better(cand.s_per_1k_tok, ref.s_per_1k_tok)
    if cand.wall_s is not None and ref.wall_s is not None:
        return _pct_change_lower_better(cand.wall_s, ref.wall_s)
    return None


def _render_cells(row: ScoredRow) -> list[str]:
    wall_parts = [_fmt(row.wall_s, 2, "s"), _fmt_int(row.output_tokens), _fmt(row.s_per_1k_tok, 2)]
    if row.norm_wall_s is not None and row.norm_wall_ref_tokens is not None:
        wall_cell = (
            f"{wall_parts[0]} / {wall_parts[1]}t / {wall_parts[2]} s/1K "
            f"(norm@{row.norm_wall_ref_tokens}: {row.norm_wall_s:.2f}s)"
        )
    elif row.wall_s is None and row.output_tokens is None:
        wall_cell = BLANK
    else:
        wall_cell = f"{wall_parts[0]} / {wall_parts[1]}t / {wall_parts[2]} s/1K"

    if row.decode_tok_s is None and row.decode_sustained_tok_s is None:
        decode_cell = BLANK
    else:
        t_lbl = f" T={row.temperature:g}" if row.temperature is not None else ""
        if row.decode_sustained_tok_s is not None:
            decode_cell = f"{_fmt(row.decode_tok_s, 1)} / {_fmt(row.decode_sustained_tok_s, 1)}{t_lbl}"
        else:
            decode_cell = f"{_fmt(row.decode_tok_s, 1)}{t_lbl}"

    long_ctx_cell = row.long_ctx_curve
    prefill_cell = _fmt(row.prefill_tok_s, 1)

    if row.ttft_cold_s is None and row.ttft_warm_s is None and row.cache_hit_pct is None:
        ttft_cell = BLANK
    else:
        ttft_cell = (
            f"{_fmt(row.ttft_cold_s, 3, 's')} / {_fmt(row.ttft_warm_s, 3, 's')} "
            f"({_fmt(row.cache_hit_pct, 1, '%')})"
        )

    gpu_util_cell = _fmt(row.gpu_util_pct, 1, "%")

    if row.mem_bw_gb_s is None and row.mem_bw_pct is None:
        bw_cell = BLANK
    else:
        bw_cell = f"{_fmt(row.mem_bw_gb_s, 1)} ({_fmt(row.mem_bw_pct, 1, '%')})"

    if all(v is None for v in (row.pkg_j_tok, row.gpu_j_tok, row.cpu_j_tok, row.pkg_watts)):
        energy_cell = BLANK
    else:
        energy_cell = (
            f"{_fmt(row.pkg_j_tok, 3)}/{_fmt(row.gpu_j_tok, 3)}/{_fmt(row.cpu_j_tok, 3)} J/t "
            f"({_fmt(row.pkg_watts, 1, 'W')})"
        )

    if all(
        v is None
        for v in (row.dispatches_direct, row.dispatches_indirect, row.cbs_per_round, row.gpu_ms_per_dispatch)
    ):
        metal_cell = BLANK
    else:
        disp_str = f"{_fmt(row.dispatches_direct, 1)}+{_fmt(row.dispatches_indirect, 1)}"
        metal_cell = (
            f"{disp_str} / {_fmt(row.cbs_per_round, 2)} CB "
            f"({_fmt(row.gpu_ms_per_dispatch, 3, 'ms')})"
        )

    if all(v is None for v in (row.eager_steps, row.host_syncs, row.cpu_ms_per_round)):
        py_cell = BLANK
    else:
        py_cell = (
            f"e={_fmt_int(row.eager_steps)} s={_fmt_int(row.host_syncs)} "
            f"{_fmt(row.cpu_ms_per_round, 2, 'ms')}"
        )

    if row.peak_ram_gb is None and row.max_ctx_tokens is None:
        mem_cell = BLANK
    else:
        mem_cell = f"{_fmt(row.peak_ram_gb, 2, 'GB')} / {_fmt_int(row.max_ctx_tokens)}"

    tp_str = (
        f"{row.thermal_start}->{row.thermal_end}"
        if (row.thermal_start and row.thermal_end)
        else (f"{row.thermal_start}->{BLANK}" if row.thermal_start else BLANK)
    )
    nat_str = (
        f"p={_fmt(row.prefill_native_pct, 1)} d={_fmt(row.draft_native_pct, 1)} "
        f"v={_fmt(row.verify_native_pct, 1)} min={_fmt(row.native_round_pct, 1)}"
    )
    qual_cell = (
        f"KL={_fmt(row.mean_kl, 4)} acc={_fmt(row.accept_pct, 1, '%')} "
        f"{tp_str} [{nat_str}]"
    )

    metric_cells = [
        wall_cell,
        decode_cell,
        long_ctx_cell,
        prefill_cell,
        ttft_cell,
        gpu_util_cell,
        bw_cell,
        energy_cell,
        metal_cell,
        py_cell,
        mem_cell,
        qual_cell,
    ]
    row.blank_count = sum(1 for cell in metric_cells if cell == BLANK)
    if tp_str == BLANK or tp_str.endswith(BLANK):
        row.blank_count += 1
    if row.role != "external" and row.native_round_pct is None:
        row.blank_count += 1

    return [
        row.status_badge(),
        f"`{row.run_id}` ({row.engine}/{row.role}, {row.mode}, {row.tier})",
        *metric_cells,
        f"{_fmt_delta(row.prior_delta_pct)} / {_fmt_delta(row.external_delta_pct)}",
    ]


def load_raw_records(raw_dirs: list[pathlib.Path]) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    for base in raw_dirs:
        if base.is_file():
            files = [base]
        elif base.is_dir():
            files = sorted(
                p for p in base.rglob("*")
                if p.is_file() and p.suffix in (".json", ".jsonl")
            )
        else:
            raise FileNotFoundError(f"raw path not found: {base}")

        for path in files:
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".jsonl":
                for idx, line in enumerate(text.splitlines(), 1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    item = json.loads(stripped)
                    if isinstance(item, dict):
                        records.append((f"{path.name}:{idx}", item))
            else:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    if isinstance(payload.get("rows"), list):
                        for idx, item in enumerate(payload["rows"]):
                            if isinstance(item, dict):
                                records.append((f"{path.name}#rows[{idx}]", item))
                    else:
                        records.append((path.name, payload))
                elif isinstance(payload, list):
                    for idx, item in enumerate(payload):
                        if isinstance(item, dict):
                            records.append((f"{path.name}[{idx}]", item))
    return records


def render_markdown(rows: list[ScoredRow], *, title: str) -> str:
    # Populate blank counts before sorting.
    rendered_map: dict[int, list[str]] = {}
    for idx, row in enumerate(rows):
        rendered_map[idx] = _render_cells(row)

    order = sorted(range(len(rows)), key=lambda i: rows[i].sort_key())
    sorted_rows = [rows[i] for i in order]

    lines: list[str] = [
        f"# {title}",
        "",
        f"- Rows: **{len(sorted_rows)}** | "
        f"Halt (<= -20%): **{sum(1 for r in sorted_rows if r.is_halt_regression())}** | "
        f"Voided: **{sum(1 for r in sorted_rows if r.is_void())}** | "
        f"Regressions (< -5%): **{sum(1 for r in sorted_rows if r.is_regression())}** | "
        f"External losses: **{sum(1 for r in sorted_rows if r.is_external_loss())}** | "
        f"Rows with blanks: **{sum(1 for r in sorted_rows if r.blank_count > 0)}**",
        "- Sort order: `HALT(<-20%)` -> `VOID` -> `REGR(<-5%)` -> `EXT_LOSS` -> `BLANKS` -> `OK` (generated from raw JSON; zero retyping).",
        "",
    ]

    alerts = [
        r for r in sorted_rows
        if r.is_halt_regression() or r.is_void() or r.is_regression() or r.is_external_loss() or r.blank_count > 0
    ]
    if alerts:
        lines.append("## Top Alerts (Regressions, Voided Rows, External Losses, Blanks)")
        lines.append("")
        for r in alerts:
            detail_parts: list[str] = []
            if r.void_reasons:
                detail_parts.append("void=" + "; ".join(r.void_reasons))
            if r.prior_delta_pct is not None and r.prior_delta_pct < REGRESSION_WARN_PCT:
                detail_parts.append(f"prior={_fmt_delta(r.prior_delta_pct)}")
            if r.external_delta_pct is not None and r.external_delta_pct < 0.0:
                detail_parts.append(f"external={_fmt_delta(r.external_delta_pct)}")
            if r.blank_count > 0:
                detail_parts.append(f"blanks={r.blank_count}")
            if r.warnings:
                detail_parts.append("warn=" + ",".join(r.warnings))
            lines.append(f"- **{r.status_badge()}** `{r.run_id}` (`{r.source_file}`): " + " | ".join(detail_parts))
        lines.append("")

    headers = [
        "Status",
        "Run / Engine / Mode",
        "1. Wall / Out / s/1K (Norm)",
        "2. Decode (tok/s)",
        "3. Long-Ctx Decay",
        "4. Prefill (tok/s)",
        "5. TTFT Cold/Warm (Hit%)",
        "6. GPU Util",
        "7. Fabric BW GB/s (%)",
        "8. Energy Pkg/GPU/CPU J/t (W)",
        "9. Metal Dir+Ind / CB (ms/d)",
        "10. Python Overhead",
        "11. Peak RAM / Max KV",
        "12. Quality, Thermal & Native%",
        "Delta Prior / Ext",
    ]
    lines.append("## 12-Metric Scorecard")
    lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for orig_idx in order:
        cells = [c.replace("|", "\\|") for c in rendered_map[orig_idx]]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the 12-metric MTPLX Markdown scorecard from raw JSON receipts."
    )
    parser.add_argument(
        "--raw-dir",
        action="append",
        required=True,
        help="Directory or JSON/JSONL file of raw receipts (repeatable).",
    )
    parser.add_argument(
        "--out",
        default="-",
        help="Output Markdown path (default: '-' for stdout).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional machine-readable JSON summary path.",
    )
    parser.add_argument(
        "--title",
        default="MTPLX 12-Metric Scorecard",
        help="Markdown H1 title.",
    )
    parser.add_argument(
        "--tier",
        choices=("all", "micro", "ladder", "product"),
        default="all",
        help="Filter rows by realism tier (default: all).",
    )
    parser.add_argument(
        "--require-uncapped",
        action="store_true",
        help="Auto-void any row with max_tokens <= 512.",
    )
    parser.add_argument(
        "--native-floor-pct",
        type=float,
        default=DEFAULT_NATIVE_FLOOR_PCT,
        help=f"Auto-void non-external rows below this native_round_pct (default: {DEFAULT_NATIVE_FLOOR_PCT}).",
    )
    parser.add_argument(
        "--max-temp-delta-c",
        type=float,
        default=DEFAULT_MAX_TEMP_DELTA_C,
        help=f"Max die-temp gap in C for pair comparisons (default: {DEFAULT_MAX_TEMP_DELTA_C}).",
    )
    parser.add_argument(
        "--max-time-delta-min",
        type=float,
        default=DEFAULT_MAX_TIME_DELTA_MIN,
        help=f"Max non-interleaved time gap in min (default: {DEFAULT_MAX_TIME_DELTA_MIN}).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any row is voided, regressed (< -5%%), or loses to an external baseline.",
    )
    args = parser.parse_args(argv)

    try:
        raw_records = load_raw_records([pathlib.Path(p) for p in args.raw_dir])
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: failed loading raw receipts: {exc}", file=sys.stderr)
        return 2

    rows = [
        parse_receipt(
            rec,
            src,
            native_floor_pct=args.native_floor_pct,
            require_uncapped=args.require_uncapped,
        )
        for src, rec in raw_records
    ]
    if args.tier != "all":
        rows = [r for r in rows if r.tier == args.tier]

    attach_comparisons(
        rows,
        max_temp_delta_c=args.max_temp_delta_c,
        max_time_delta_min=args.max_time_delta_min,
    )
    markdown = render_markdown(rows, title=args.title)

    if args.out == "-":
        sys.stdout.write(markdown)
    else:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")

    if args.json_out:
        summary = {
            "total_rows": len(rows),
            "halt_regressions": sum(1 for r in rows if r.is_halt_regression()),
            "void_rows": sum(1 for r in rows if r.is_void()),
            "regressions": sum(1 for r in rows if r.is_regression()),
            "external_losses": sum(1 for r in rows if r.is_external_loss()),
            "rows_with_blanks": sum(1 for r in rows if r.blank_count > 0),
            "rows": [
                {
                    "run_id": r.run_id,
                    "source_file": r.source_file,
                    "status": r.status_badge(),
                    "native_round_pct": r.native_round_pct,
                    "prefill_native_pct": r.prefill_native_pct,
                    "draft_native_pct": r.draft_native_pct,
                    "verify_native_pct": r.verify_native_pct,
                    "prior_delta_pct": r.prior_delta_pct,
                    "external_delta_pct": r.external_delta_pct,
                    "norm_wall_s": r.norm_wall_s,
                    "s_per_1k_tok": r.s_per_1k_tok,
                    "void_reasons": r.void_reasons,
                    "warnings": r.warnings,
                    "blank_count": r.blank_count,
                }
                for r in sorted(rows, key=lambda item: item.sort_key())
            ],
        }
        jpath = pathlib.Path(args.json_out)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.strict:
        failed = any(
            r.is_void() or r.is_regression() or r.is_halt_regression() or r.is_external_loss()
            for r in rows
        )
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
