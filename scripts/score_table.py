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
  start->end, ``max_tokens <= 512`` on headline rows, or any finite
  ``max_tokens`` cap on ``PRODUCT`` rows when ``--require-uncapped`` is set.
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
import fnmatch
import json
import math
import pathlib
import re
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

# Seam 4C decline taxonomy: separate normal compile-lifecycle transitions from
# true fallback declines. Unrecognized positive counters fail closed as true
# fallbacks so new fallback reasons can never hide silently.
SITE_LIFECYCLE_BASE_KEYS = frozenset({"key_new", "recording", "verifying", "warming"})
COMPILE_LIFECYCLE_EXACT_KEYS = frozenset(
    {
        "key_new",
        "native_site:key_new",
        "recording",
        "native_site:recording",
        "verifying",
        "native_site:verifying",
        "warming",
        "native_site:warming",
    }
)
TRUE_FALLBACK_EXACT_KEYS = frozenset(
    {
        "resting",
        "native_site:resting",
        "refused",
        "native_site:refused",
        "signature_unstable",
        "native_site:signature_unstable",
        "state_shared",
        "native_site:state_shared",
        "strided_inputs",
        "native_site:strided_inputs",
        "capacity_not_bucketed",
        "native_site:capacity_not_bucketed",
        "no_compiled_lane",
        "native_site:no_compiled_lane",
        "width_off_the_ladder",
        "native_site:width_off_the_ladder",
        "unsupported_prequant",
        "native_site:unsupported_prequant",
        "lane_retired",
        "native_site:lane_retired",
    }
)
TRUE_FALLBACK_PREFIXES = (
    "refused:",
    "native_site:refused:",
    "eager:",
    "block_draft_bypass_",
)
BASELINE_ROLES = frozenset({"prior_main", "prior_v3"})
BASELINE_KNOWN_DEFECT_CLASS = "baseline_known_defect"
UNSUPPORTED_FAMILY_STATUS = "unsupported_family"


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


_NON_SPEC_MODES = frozenset({"off", "none", "ar", "false", "0"})
_SPEC_MODE_TOKENS = ("mtp", "dflash", "block-draft", "block_draft", "spec")


def _is_speculative_receipt(raw: dict[str, Any]) -> bool:
    """True when the receipt declares an MTP or speculative decode lane."""
    if raw.get("ar_only") is True:
        return False
    spec_val = _nested_get(
        raw,
        ("speculation_active",),
        ("smode_runtime", "speculation_active"),
        ("runtime_receipt", "smode_runtime", "speculation_active"),
        ("speculation",),
        ("decode_mode",),
    )
    if isinstance(spec_val, str) and spec_val.strip():
        return spec_val.strip().lower() not in _NON_SPEC_MODES
    if raw.get("mtp_enabled") is True or raw.get("speculative") is True:
        return True
    if raw.get("mtp_enabled") is False or raw.get("speculative") is False:
        return False
    depth = _to_int(_nested_get(raw, ("speculative_depth",), ("draft_depth",)))
    if depth is not None:
        return depth > 0
    mode_str = str(raw.get("mode") or _nested_get(raw, ("smode_runtime", "mode")) or "").lower()
    return any(tok in mode_str for tok in _SPEC_MODE_TOKENS)


def _nested_lookup(obj: dict[str, Any], *paths: tuple[str, ...]) -> tuple[bool, Any]:
    """Return ``(found, value)`` for the first existing nested key, preserving explicit ``None``."""
    for path in paths:
        cur: Any = obj
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return True, cur
    return False, None


def compute_stage_native_pct(
    raw: dict[str, Any],
) -> tuple[float | None, float | None, float | None, float | None, list[str]]:
    """Return ``(prefill_pct, draft_pct, verify_pct, native_round_pct, errors)``."""
    errors: list[str] = []

    def _ratio(
        num_key: str,
        den_key: str,
        pct_key: str,
        *,
        allow_null_pct_at_zero: bool = False,
    ) -> tuple[float | None, int | None, float | None]:
        found_num, raw_num = _nested_lookup(
            raw, (num_key,), ("runtime_receipt", num_key), ("native", num_key)
        )
        num = None if (found_num and raw_num is None) else _to_int(raw_num)
        den = _to_int(_nested_get(raw, (den_key,), ("runtime_receipt", den_key), ("native", den_key)))
        found_pct, raw_pct = _nested_lookup(
            raw, (pct_key,), ("runtime_receipt", pct_key), ("native", pct_key)
        )
        claimed = None if (found_pct and raw_pct is None) else _to_float(raw_pct)
        if den is not None:
            if den <= 0:
                if claimed is not None and claimed >= 99.9:
                    errors.append(f"invalid_{pct_key}_100_at_zero_rounds")
                return None, 0, claimed
            if found_num and raw_num is None:
                return None, den, claimed
            if allow_null_pct_at_zero and num == 0 and found_pct and raw_pct is None:
                return None, den, None
            if num is not None:
                pct = max(0.0, min(100.0, (num / den) * 100.0))
                return pct, den, claimed
        return claimed, den, claimed

    pre_pct, _, _ = _ratio(
        "prefill_native_steps",
        "prefill_total_steps",
        "prefill_native_pct",
        allow_null_pct_at_zero=True,
    )
    dft_pct, dft_den, dft_claimed = _ratio(
        "draft_native_rounds", "draft_total_rounds", "draft_native_pct"
    )
    ver_pct, ver_den, ver_claimed = _ratio(
        "verify_native_rounds", "verify_total_rounds", "verify_native_pct"
    )

    abi_explicit = _to_float(
        _nested_get(
            raw,
            ("abi_native_round_pct",),
            ("runtime_receipt", "abi_native_round_pct"),
            ("native", "abi_native_round_pct"),
        )
    )
    claimed_round = _to_float(
        _nested_get(
            raw,
            ("native_round_pct",),
            ("runtime_receipt", "native_round_pct"),
            ("native", "native_round_pct"),
        )
    )
    if claimed_round is None:
        claimed_round = abi_explicit
    total_rounds = _to_int(
        _nested_get(raw, ("total_rounds",), ("verify_calls",), ("runtime_receipt", "total_rounds"))
    )

    # Resolve total_rounds == 0 BEFORE consulting any claimed stage/round pct.
    if total_rounds is not None and total_rounds <= 0:
        if dft_den is None and dft_claimed is not None and dft_claimed >= 99.9:
            errors.append("invalid_draft_native_pct_100_at_zero_rounds")
        if ver_den is None and ver_claimed is not None and ver_claimed >= 99.9:
            errors.append("invalid_verify_native_pct_100_at_zero_rounds")
        if claimed_round is not None and claimed_round >= 99.9:
            errors.append("invalid_native_round_pct_100_at_zero_rounds")
        return pre_pct, None, None, None, errors

    require_draft = _is_speculative_receipt(raw)
    has_abi_marker = abi_explicit is not None or (
        _to_int(_nested_get(raw, ("abi_version",), ("runtime_receipt", "abi_version"))) is not None
    )
    valid_abi_aggregate = (
        claimed_round is not None
        and 0.0 <= claimed_round <= 100.0
        and has_abi_marker
        and (total_rounds is None or total_rounds > 0)
    )

    if dft_den is not None and ver_den is not None:
        if dft_den > 0 and ver_den > 0 and dft_pct is not None and ver_pct is not None:
            native_round = min(dft_pct, ver_pct)
        elif ver_den > 0 and ver_pct is not None and not require_draft:
            native_round = ver_pct
        elif ver_den > 0 and dft_den == 0 and require_draft:
            native_round = None
            if claimed_round is not None and claimed_round >= 99.9:
                errors.append("invalid_verify_only_native_round_pct_in_speculative_mode")
        elif dft_den == 0 and ver_den == 0 and valid_abi_aggregate:
            # 192-byte RuntimeReceiptABI omits per-stage draft/verify counters while
            # carrying the finite aggregate native_round_pct alongside total_rounds > 0.
            native_round = claimed_round
        else:
            native_round = None
            if claimed_round is not None and claimed_round >= 99.9:
                errors.append("invalid_native_round_pct_100_at_zero_rounds")
    elif dft_pct is not None and ver_pct is not None:
        native_round = min(dft_pct, ver_pct)
    elif ver_pct is not None and (dft_den is None or dft_den == 0):
        if require_draft:
            native_round = None
            if claimed_round is not None and claimed_round >= 99.9:
                errors.append("invalid_verify_only_native_round_pct_in_speculative_mode")
        else:
            native_round = ver_pct
    elif dft_pct is None and ver_pct is None and valid_abi_aggregate:
        native_round = claimed_round
    else:
        native_round = None if require_draft else claimed_round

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


def is_true_fallback_key(key: str) -> bool:
    """True when ``key`` matches the explicit true-fallback decline taxonomy."""
    return key in TRUE_FALLBACK_EXACT_KEYS or key.startswith(TRUE_FALLBACK_PREFIXES)


def _matches_decline_pattern(key: str, patterns: tuple[str, ...] | list[str] | set[str]) -> bool:
    return any(key == pat or fnmatch.fnmatchcase(key, pat) for pat in patterns)


def load_expected_declines(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Load and validate a per-arm expected-declines sidecar JSON file.

    Schema::

        {
          "arms": {
            "<arm_id>": {
              "classification": "baseline_known_defect",
              "allowed_declines": ["resting", "native_site:resting"]
            }
          }
        }

    Non-empty ``allowed_declines`` is rejected unless ``classification`` is
    ``"baseline_known_defect"``. Candidate rows are still strictly barred from
    using any exemption inside ``parse_receipt``.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("arms"), dict):
        raise ValueError(f"expected-declines sidecar must be an object with an 'arms' dict: {path}")
    normalized: dict[str, dict[str, Any]] = {}
    for arm_id, entry in payload["arms"].items():
        if not isinstance(arm_id, str) or not arm_id.strip():
            raise ValueError(f"invalid empty arm_id in expected-declines sidecar: {path}")
        if not isinstance(entry, dict):
            raise ValueError(f"arm {arm_id!r} entry must be a JSON object: {path}")
        classification = str(entry.get("classification") or "").strip()
        raw_allowed = entry.get("allowed_declines")
        if raw_allowed is None:
            allowed: list[str] = []
        elif isinstance(raw_allowed, list) and all(isinstance(x, str) and x.strip() for x in raw_allowed):
            allowed = [x.strip() for x in raw_allowed]
        else:
            raise ValueError(f"arm {arm_id!r} 'allowed_declines' must be a list of non-empty strings")
        if allowed and classification != BASELINE_KNOWN_DEFECT_CLASS:
            raise ValueError(
                f"arm {arm_id!r} has non-empty allowed_declines with classification={classification!r}; "
                f"only {BASELINE_KNOWN_DEFECT_CLASS!r} is permitted"
            )
        note = str(entry.get("note") or "").strip()
        normalized[arm_id.strip()] = {
            "classification": classification,
            "allowed_declines": tuple(allowed),
            "note": note,
        }
    return normalized


def classify_declines(
    raw: dict[str, Any],
    *,
    max_tokens: int | None = None,
    native_floor_pct: float = DEFAULT_NATIVE_FLOOR_PCT,
) -> tuple[dict[str, int], dict[str, int]]:
    """Split positive ``decline_counters`` into ``(compile_lifecycle, true_fallbacks)``.

    Compile-lifecycle counters cover initial recording/verification/warmup and
    power-of-two cache bucket transitions. Conditional keys
    (``qwen4_draft_non_native`` and ``fixed_m4_short_window``) are treated as
    compile-lifecycle ONLY when strictly bounded; excess counts and any unknown
    positive counter fail closed into ``true_fallbacks``.
    """
    declines = _nested_get(
        raw,
        ("decline_counters",),
        ("runtime_receipt", "decline_counters"),
    )
    if not isinstance(declines, dict):
        return {}, {}

    positive: dict[str, int] = {}
    for key, val in sorted(declines.items()):
        count = _to_int(val)
        if count is not None and count > 0:
            positive[str(key)] = count
    if not positive:
        return {}, {}

    def _sum_lifecycle_map(obj: Any) -> int:
        if isinstance(obj, int) and not isinstance(obj, bool):
            return max(0, obj)
        if not isinstance(obj, dict):
            return 0
        total = 0
        for lk, lv in obj.items():
            lbase = str(lk)
            if lbase.startswith("native_site:"):
                lbase = lbase[len("native_site:") :]
            if lbase in SITE_LIFECYCLE_BASE_KEYS:
                iv = _to_int(lv)
                if iv is not None and iv > 0:
                    total += iv
        return total

    # Require positive draft-site lifecycle attribution before exempting
    # qwen4_draft_non_native; generic unattributed recording events fail closed.
    found_draft_life, raw_draft_life = _nested_lookup(
        raw,
        ("draft_site_lifecycle",),
        ("runtime_receipt", "draft_site_lifecycle"),
        ("native", "draft_site_lifecycle"),
    )
    sites_map = _nested_get(raw, ("sites",), ("runtime_receipt", "sites"), ("native", "sites"))
    if found_draft_life and raw_draft_life is not None:
        draft_site_lifecycle_total = _sum_lifecycle_map(raw_draft_life)
    elif isinstance(sites_map, dict):
        draft_site_lifecycle_total = 0
        for s_name, s_data in sites_map.items():
            low = str(s_name or "").strip().lower()
            is_draft_site = (
                not low.startswith(("block_draft.", "dflash"))
                and (
                    low.endswith((".draft", ".round"))
                    or low in ("draft", "round")
                )
            )
            if is_draft_site and isinstance(s_data, dict):
                draft_site_lifecycle_total += _sum_lifecycle_map(s_data.get("fallback"))
    else:
        draft_site_lifecycle_total = 0

    found_bd_p_life, raw_bd_p_life = _nested_lookup(
        raw,
        ("block_draft_propose_lifecycle",),
        ("runtime_receipt", "block_draft_propose_lifecycle"),
        ("native", "block_draft_propose_lifecycle"),
        ("compiled_verify_admission", "block_drafter", "propose_site_lifecycle"),
    )
    found_bd_v_life, raw_bd_v_life = _nested_lookup(
        raw,
        ("block_draft_verify_lifecycle",),
        ("runtime_receipt", "block_draft_verify_lifecycle"),
        ("native", "block_draft_verify_lifecycle"),
        ("compiled_verify_admission", "block_drafter", "verify_site_lifecycle"),
    )
    verify_den = _to_int(
        _nested_get(
            raw,
            ("verify_total_rounds",),
            ("runtime_receipt", "verify_total_rounds"),
            ("native", "verify_total_rounds"),
            ("total_rounds",),
            ("verify_calls",),
            ("runtime_receipt", "total_rounds"),
        )
    )

    draft_den = _to_int(
        _nested_get(
            raw,
            ("draft_total_rounds",),
            ("runtime_receipt", "draft_total_rounds"),
            ("native", "draft_total_rounds"),
            ("total_rounds",),
            ("verify_calls",),
            ("runtime_receipt", "total_rounds"),
        )
    )
    max_share = max(0.0, (100.0 - native_floor_pct) / 100.0)
    eff_max_tokens = (
        max_tokens
        if max_tokens is not None
        else _to_int(_nested_get(raw, ("max_tokens",), ("request_max_tokens",)))
    )
    eff_out_tokens = _to_int(
        _nested_get(raw, ("output_tokens",), ("generated_tokens",), ("completion_tokens",))
    )
    raw_finish = _nested_get(raw, ("finish_reason",), ("runtime_receipt", "finish_reason"))
    finish_reason = (
        str(raw_finish).strip().lower()
        if isinstance(raw_finish, str) and raw_finish.strip()
        else None
    )
    found_tail_flag, tail_flag = _nested_lookup(
        raw,
        ("short_window_is_tail",),
        ("fixed_m4_short_window_is_tail",),
        ("runtime_receipt", "short_window_is_tail"),
    )
    short_window_widths = _nested_get(
        raw,
        ("short_window_widths",),
        ("fixed_m4_short_window_widths",),
    )
    tail_count_explicit = _to_int(
        _nested_get(
            raw,
            ("fixed_m4_short_window_tail_count",),
            ("runtime_receipt", "fixed_m4_short_window_tail_count"),
        )
    )
    num_turns = _to_int(_nested_get(raw, ("num_turns",), ("turns",)))
    tail_limit = num_turns if (num_turns is not None and num_turns >= 1) else 1

    compile_lifecycle: dict[str, int] = {}
    true_fallbacks: dict[str, int] = {}
    for key, count in positive.items():
        if key in COMPILE_LIFECYCLE_EXACT_KEYS:
            compile_lifecycle[key] = count
        elif key in ("block_draft_propose_compiled", "block_draft_verify_compiled"):
            is_propose = key == "block_draft_propose_compiled"
            has_explicit = found_bd_p_life if is_propose else found_bd_v_life
            raw_explicit = raw_bd_p_life if is_propose else raw_bd_v_life
            if has_explicit and raw_explicit is not None:
                stage_life = _sum_lifecycle_map(raw_explicit)
            elif isinstance(sites_map, dict):
                stage_life = 0
                prefixes = ("block_draft.", "dflash")
                suffixes = (
                    (".propose", ".dflash2_draft", ".round")
                    if is_propose
                    else (".verify", ".round")
                )
                exact_names = ("propose", "block_draft_propose") if is_propose else ("verify", "block_draft_verify")
                for s_name, s_data in sites_map.items():
                    low = str(s_name or "").strip().lower()
                    if (
                        (low.startswith(prefixes) and low.endswith(suffixes))
                        or low in exact_names
                    ) and isinstance(s_data, dict):
                        stage_life += _sum_lifecycle_map(s_data.get("fallback"))
            else:
                stage_life = 0
            stage_den = draft_den if is_propose else verify_den
            within_life_bound = stage_life > 0 and count <= stage_life
            within_share_bound = (
                stage_den is None
                or stage_den <= 0
                or (count / stage_den) <= max_share
            )
            if within_life_bound and within_share_bound:
                compile_lifecycle[key] = count
            else:
                true_fallbacks[key] = count
        elif key == "qwen4_draft_non_native":
            # Draft transitions occur alongside draft-site key_new/recording/verifying/warming
            # events (up to ~2x transitions for multi-depth draft chains).
            within_site_bound = (
                draft_site_lifecycle_total > 0 and count <= draft_site_lifecycle_total * 2
            )
            within_share_bound = (
                draft_den is None
                or draft_den <= 0
                or (count / draft_den) <= max_share
            )
            if within_site_bound and within_share_bound:
                compile_lifecycle[key] = count
            else:
                true_fallbacks[key] = count
        elif key == "fixed_m4_short_window":
            # Require positive tail proof: explicit short_window_is_tail=True,
            # explicit tail count, max_tokens <= 1, or a capped turn that hit its cap.
            bad_widths = isinstance(short_window_widths, list) and any(
                (_to_int(w) or 0) > 1 for w in short_window_widths
            )
            all_width_one = (
                isinstance(short_window_widths, list)
                and len(short_window_widths) >= count
                and all((_to_int(w) or 0) == 1 for w in short_window_widths)
            )
            has_positive_tail_proof = (
                tail_flag is True
                or (tail_count_explicit is not None and tail_count_explicit >= count)
                or (eff_max_tokens is not None and eff_max_tokens <= 1)
                or all_width_one
            )
            proven_not_tail = (
                (found_tail_flag and tail_flag is False)
                or bad_widths
                or (tail_count_explicit is not None and count > tail_count_explicit)
                or (
                    finish_reason in ("stop", "error", "cancelled")
                    and not (eff_max_tokens is not None and eff_max_tokens <= 1)
                    and tail_flag is not True
                )
                or (
                    eff_max_tokens is not None
                    and eff_max_tokens > 1
                    and eff_out_tokens is not None
                    and eff_out_tokens < eff_max_tokens
                    and tail_flag is not True
                )
            )
            if count <= tail_limit and has_positive_tail_proof and not proven_not_tail:
                compile_lifecycle[key] = count
            else:
                true_fallbacks[key] = count
        else:
            # Explicit true fallbacks AND any unrecognized counter fail closed.
            true_fallbacks[key] = count
    return compile_lifecycle, true_fallbacks


def _extract_unexpected_declines(
    raw: dict[str, Any],
    *,
    role: str = "candidate",
    arm_id: str | None = None,
    run_id: str | None = None,
    max_tokens: int | None = None,
    native_floor_pct: float = DEFAULT_NATIVE_FLOOR_PCT,
    expected_declines: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, int], dict[str, int], dict[str, int], str | None, str | None, list[str]]:
    """Return ``(compile_lifecycle, baseline_known_defects, unexpected, classification, note, errors)``."""
    compile_lifecycle, true_fallbacks = classify_declines(
        raw,
        max_tokens=max_tokens,
        native_floor_pct=native_floor_pct,
    )
    baseline_known_defects: dict[str, int] = {}
    unexpected: dict[str, int] = dict(true_fallbacks)
    classification: str | None = None
    note: str | None = None
    errors: list[str] = []

    matched_key: str | None = None
    matched_entry: dict[str, Any] | None = None
    if expected_declines:
        for candidate_key in (arm_id, run_id):
            if candidate_key and candidate_key in expected_declines:
                matched_key = candidate_key
                matched_entry = expected_declines[candidate_key]
                break

    if matched_entry is not None:
        entry_class = str(matched_entry.get("classification") or "").strip()
        raw_allowed = matched_entry.get("allowed_declines") or ()
        allowed = tuple(str(x).strip() for x in raw_allowed if str(x).strip())
        entry_note = str(matched_entry.get("note") or "").strip() or None
        if role in BASELINE_ROLES and entry_class == BASELINE_KNOWN_DEFECT_CLASS:
            unexpected = {}
            for key, count in true_fallbacks.items():
                if _matches_decline_pattern(key, allowed):
                    baseline_known_defects[key] = count
                else:
                    unexpected[key] = count
            if baseline_known_defects:
                classification = BASELINE_KNOWN_DEFECT_CLASS
                note = entry_note
        elif role == "candidate" and allowed:
            # Candidate arms MUST NEVER receive baseline_known_defect exemptions.
            errors.append(f"sidecar_candidate_exemption_rejected:{matched_key}")
        elif allowed and entry_class != BASELINE_KNOWN_DEFECT_CLASS:
            errors.append(f"sidecar_invalid_classification:{matched_key}={entry_class or 'empty'}")

    return compile_lifecycle, baseline_known_defects, unexpected, classification, note, errors


def _is_unsupported_family_placeholder(raw: dict[str, Any], role: str) -> bool:
    if role != "prior_main":
        return False
    if raw.get("unsupported_family") is True:
        return True
    for key in ("status", "prior_main", "prior_main_status", "reason"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip().lower() == UNSUPPORTED_FAMILY_STATUS:
            return True
    return False


def _declares_prior_main_unsupported(raw: dict[str, Any]) -> bool:
    for key in ("prior_main", "prior_main_status"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip().lower() == UNSUPPORTED_FAMILY_STATUS:
            return True
    return False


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
    compile_lifecycle_counters: dict[str, int] = field(default_factory=dict)
    baseline_known_defects: dict[str, int] = field(default_factory=dict)
    unexpected_declines: dict[str, int] = field(default_factory=dict)
    decline_classification: str | None = None
    decline_note: str | None = None
    arm_id: str | None = None
    model_family: str | None = None
    release_tag: str | None = None
    is_unsupported_family: bool = False
    prior_main_unsupported: bool = False
    prior_main_status: str | None = None

    # Derived comparisons & gating
    prior_main_delta_pct: float | None = None
    prior_v3_delta_pct: float | None = None
    prior_wall_delta_pct: float | None = None
    prior_delta_pct: float | None = None
    external_wall_delta_pct: float | None = None
    external_delta_pct: float | None = None
    void_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    blank_count: int = 0

    def is_void(self) -> bool:
        return bool(self.void_reasons)

    def has_baseline_known_defect(self) -> bool:
        return bool(self.baseline_known_defects)

    def is_halt_regression(self) -> bool:
        return self.prior_delta_pct is not None and self.prior_delta_pct <= REGRESSION_HALT_PCT

    def is_regression(self) -> bool:
        return self.prior_delta_pct is not None and self.prior_delta_pct < REGRESSION_WARN_PCT

    def is_external_loss(self) -> bool:
        return self.external_delta_pct is not None and self.external_delta_pct < 0.0

    def status_badge(self) -> str:
        if self.is_unsupported_family:
            return "UNSUPPORTED_FAMILY"
        tags: list[str] = []
        if self.is_halt_regression():
            tags.append("HALT(<-20%)")
        if self.is_void():
            tags.append("VOID")
        if self.is_regression() and not self.is_halt_regression():
            tags.append("REGR(<-5%)")
        if self.is_external_loss():
            tags.append("EXT_LOSS")
        if self.has_baseline_known_defect():
            tags.append("KNOWN_DEFECT")
        if self.blank_count > 0:
            tags.append(f"BLANKS({self.blank_count})")
        return " ".join(tags) if tags else "OK"

    def sort_key(self) -> tuple[Any, ...]:
        if self.is_unsupported_family:
            bucket = 6
        elif self.is_halt_regression():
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
    expected_declines: dict[str, dict[str, Any]] | None = None,
) -> ScoredRow:
    role = str(raw.get("role") or ("external" if raw.get("is_external_engine") else "candidate")).strip().lower()
    engine = str(raw.get("engine") or "mtplx").strip()
    model = str(raw.get("model") or BLANK).strip()
    mode = str(raw.get("mode") or _nested_get(raw, ("smode_runtime", "mode")) or "lossless").strip()
    tier = str(raw.get("tier") or "product").strip().lower()
    headline = bool(raw.get("headline", False))
    interleaved = bool(raw.get("interleaved", False))
    arm_id_raw = raw.get("arm") or raw.get("arm_id")
    arm_id = str(arm_id_raw).strip() if isinstance(arm_id_raw, str) and arm_id_raw.strip() else None
    family_raw = _nested_get(
        raw,
        ("model_family",),
        ("family",),
        ("family_recipe_id",),
        ("smode_runtime", "family_recipe_id"),
        ("runtime_receipt", "smode_runtime", "family_recipe_id"),
    )
    model_family = (
        str(family_raw).strip() if isinstance(family_raw, str) and family_raw.strip() else None
    )
    rel_raw = _nested_get(
        raw,
        ("release_tag",),
        ("git_tag",),
        ("baseline_tag",),
        ("tag",),
        ("mtplx_version",),
        ("version",),
    )
    release_tag = str(rel_raw).strip() if isinstance(rel_raw, str) and rel_raw.strip() else None
    run_id = str(raw.get("run_id") or raw.get("id") or f"{engine}:{model}:{mode}").strip()
    group_key = str(raw.get("group") or raw.get("task") or f"{model}|{mode}|{tier}").strip()

    if _is_unsupported_family_placeholder(raw, role):
        note_text = str(raw.get("note") or "model family unsupported on prior_main release").strip()
        return ScoredRow(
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
            timestamp_s=None,
            die_temp_c=None,
            max_tokens=None,
            temperature=None,
            wall_s=None,
            output_tokens=None,
            s_per_1k_tok=None,
            arm_id=arm_id,
            is_unsupported_family=True,
            prior_main_unsupported=True,
            prior_main_status=UNSUPPORTED_FAMILY_STATUS,
            notes=[f"prior_main=unsupported_family ({note_text})"],
        )

    prior_main_unsupported = _declares_prior_main_unsupported(raw)

    if tier == "product":
        # Never substitute single-request elapsed or decode_elapsed_s for full task wall time on PRODUCT rows.
        wall_s = _to_float(
            _nested_get(raw, ("task_wall_s",), ("pi_wall_s",), ("wall_clock_s",), ("wall_s",))
        )
    else:
        wall_s = _to_float(
            _nested_get(
                raw,
                ("task_wall_s",),
                ("pi_wall_s",),
                ("wall_clock_s",),
                ("wall_s",),
                ("request_elapsed_s",),
                ("decode_elapsed_s",),
            )
        )
    out_tok = _to_int(
        _nested_get(raw, ("output_tokens",), ("completion_tokens",), ("tokens_out",))
    )
    s_per_1k = (wall_s / out_tok * 1000.0) if (wall_s is not None and out_tok and out_tok > 0) else None
    max_tokens = _to_int(raw.get("max_tokens"))
    temperature = _to_float(_nested_get(raw, ("temperature",), ("sampler", "temperature")))

    pre_pct, dft_pct, ver_pct, native_round, native_errs = compute_stage_native_pct(raw)
    t_start, t_end, thermal_valid = _extract_thermal(raw)
    (
        compile_lifecycle,
        baseline_known_defects,
        unexpected_declines,
        decline_classification,
        decline_note,
        sidecar_errs,
    ) = _extract_unexpected_declines(
        raw,
        role=role,
        arm_id=arm_id,
        run_id=run_id,
        max_tokens=max_tokens,
        native_floor_pct=native_floor_pct,
        expected_declines=expected_declines,
    )

    void_reasons: list[str] = list(native_errs)
    warnings: list[str] = []
    notes: list[str] = []

    if raw.get("void") is True:
        void_reasons.append(str(raw.get("void_reason") or "marked_void_in_receipt"))
    if not thermal_valid:
        void_reasons.append("missing_or_invalid_thermal_pressure_start_end")
    if tier == "product" and role != "external" and wall_s is None:
        void_reasons.append("missing_product_wall_time")
    if require_uncapped and tier == "product" and max_tokens is not None:
        void_reasons.append(f"capped_max_tokens_{max_tokens}_banned_for_uncapped_product")
    elif (headline or require_uncapped) and max_tokens is not None and max_tokens <= 512:
        void_reasons.append(f"short_cap_max_tokens_{max_tokens}_banned_for_headline")
    if role != "external":
        void_reasons.extend(sidecar_errs)
        if native_round is not None and native_round < native_floor_pct:
            void_reasons.append(
                f"silent_fallback_native_round_pct_{native_round:.2f}_below_{native_floor_pct:.1f}"
            )
        else:
            raw_total_rounds = _to_int(
                _nested_get(raw, ("total_rounds",), ("verify_calls",), ("runtime_receipt", "total_rounds"))
            )
            if (
                native_round is None
                and _is_speculative_receipt(raw)
                and raw_total_rounds is not None
                and raw_total_rounds > 0
            ):
                void_reasons.append("missing_draft_native_coverage_in_speculative_mode")
        if baseline_known_defects:
            bkeys = ",".join(f"{k}={v}" for k, v in baseline_known_defects.items())
            warnings.append(f"{BASELINE_KNOWN_DEFECT_CLASS}:{bkeys}")
            suffix = f" ({decline_note})" if decline_note else ""
            notes.append(f"{BASELINE_KNOWN_DEFECT_CLASS}: {bkeys}{suffix}")
        if unexpected_declines:
            keys = ",".join(f"{k}={v}" for k, v in unexpected_declines.items())
            void_reasons.append(f"unexpected_decline_counters:{keys}")
        if compile_lifecycle:
            lkeys = ",".join(f"{k}={v}" for k, v in compile_lifecycle.items())
            notes.append(f"compile_lifecycle: {lkeys}")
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
        compile_lifecycle_counters=compile_lifecycle,
        baseline_known_defects=baseline_known_defects,
        unexpected_declines=unexpected_declines,
        decline_classification=decline_classification,
        decline_note=decline_note,
        arm_id=arm_id,
        model_family=model_family,
        release_tag=release_tag,
        prior_main_unsupported=prior_main_unsupported,
        prior_delta_pct=_to_float(raw.get("prior_delta_pct")),
        external_delta_pct=_to_float(raw.get("external_delta_pct")),
        void_reasons=void_reasons,
        warnings=warnings,
        notes=notes,
    )
    return row


def _min_opt(*values: float | None) -> float | None:
    present = [v for v in values if v is not None and math.isfinite(v)]
    return min(present) if present else None


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


_QWEN36_FAMILY_RE = re.compile(r"qwen[-_ ]?3[._]?6(?![0-9])")
_REQUIRED_RELEASE_EXACT_RE = re.compile(r"^(?:mtplx[-_ ]?)?v?2\.13\.3$")
_REQUIRED_RELEASE_TOKEN_RE = re.compile(
    r"(?<![0-9a-z])v?2\.13\.3(?![0-9a-z.]|-[0-9]+-g)"
)


def _is_qwen36_family_row(row: ScoredRow) -> bool:
    if row.model_family is not None:
        return bool(_QWEN36_FAMILY_RE.search(row.model_family.lower()))
    if row.model and row.model.strip() and row.model.strip().lower() not in ("unknown", "-", "n/a"):
        return bool(_QWEN36_FAMILY_RE.search(row.model.lower()))
    return bool(_QWEN36_FAMILY_RE.search(row.group_key.lower()))


def _is_v2_13_3_baseline_row(row: ScoredRow) -> bool:
    if row.release_tag is not None:
        return bool(_REQUIRED_RELEASE_EXACT_RE.match(row.release_tag.strip().lower()))
    for candidate in (row.engine, row.run_id, row.arm_id or ""):
        if candidate and _REQUIRED_RELEASE_TOKEN_RE.search(candidate.strip().lower()):
            return True
    return False


def attach_comparisons(
    rows: list[ScoredRow],
    *,
    max_temp_delta_c: float,
    max_time_delta_min: float,
    require_dual_baselines: bool = False,
    require_release_companion: bool | None = None,
) -> None:
    """Attach prior-baseline (both main and v3) and external-engine deltas + norm wall."""
    enforce_companion = (
        bool(require_dual_baselines)
        if require_release_companion is None
        else bool(require_release_companion)
    )
    has_any_prior = any(r.role in ("prior_main", "prior_v3") for r in rows)
    by_group: dict[str, list[ScoredRow]] = {}
    for row in rows:
        by_group.setdefault(row.group_key, []).append(row)

    has_release_companion = any(
        any(
            r.role == "prior_main"
            and not r.is_void()
            and not r.is_unsupported_family
            and _is_qwen36_family_row(r)
            and _is_v2_13_3_baseline_row(r)
            for r in grp
        )
        and any(
            r.role == "candidate" and not r.is_void() and _is_qwen36_family_row(r)
            for r in grp
        )
        for grp in by_group.values()
    )

    for group_rows in by_group.values():
        prior_main_unsupported_rows = [
            r for r in group_rows if r.role == "prior_main" and r.is_unsupported_family
        ]
        prior_mains = [
            r
            for r in group_rows
            if r.role == "prior_main" and not r.is_void() and not r.is_unsupported_family
        ]
        prior_v3s = [r for r in group_rows if r.role == "prior_v3" and not r.is_void()]
        externals = [r for r in group_rows if r.role == "external" and not r.is_void()]
        # Best-vs-best against external engines (highest decode tok/s and lowest wall_s).
        ext_decode_ref = None
        ext_wall_ref = None
        if externals:
            ext_decode_ref = max(
                externals,
                key=lambda r: (
                    r.decode_tok_s if r.decode_tok_s is not None else -1.0,
                    -(r.wall_s if r.wall_s is not None else 1e18),
                ),
            )
            wall_exts = [r for r in externals if r.wall_s is not None]
            if wall_exts:
                ext_wall_ref = min(wall_exts, key=lambda r: float(r.wall_s))
        prior_norm_ref = prior_v3s[0] if prior_v3s else (prior_mains[0] if prior_mains else None)

        for row in group_rows:
            if row.role != "candidate":
                continue
            pm_unsupported = row.prior_main_unsupported or bool(prior_main_unsupported_rows)
            row.prior_main_unsupported = pm_unsupported
            if prior_mains:
                row.prior_main_status = "present"
            elif pm_unsupported:
                row.prior_main_status = UNSUPPORTED_FAMILY_STATUS
                _append_unique(row.notes, "prior_main=unsupported_family")
            else:
                row.prior_main_status = "missing"

            if has_any_prior or require_dual_baselines or pm_unsupported:
                if not prior_mains and not pm_unsupported:
                    _append_unique(row.warnings, "missing_prior_main_baseline")
                    if require_dual_baselines:
                        _append_unique(row.void_reasons, "missing_prior_main_baseline")
                if (
                    pm_unsupported
                    and not prior_mains
                    and enforce_companion
                    and not has_release_companion
                ):
                    _append_unique(row.warnings, "missing_release_companion_baseline")
                    _append_unique(row.void_reasons, "missing_release_companion_baseline")
                if not prior_v3s:
                    _append_unique(row.warnings, "missing_prior_v3_baseline")
                    if require_dual_baselines:
                        _append_unique(row.void_reasons, "missing_prior_v3_baseline")
            # Compare against BOTH prior_main and prior_v3 independently so one
            # baseline never shadows a regression against the other.
            for ref in prior_mains:
                comb, w_delta = _compare_pair_metrics(
                    row, ref, "prior_main", max_temp_delta_c, max_time_delta_min
                )
                row.prior_main_delta_pct = _min_opt(row.prior_main_delta_pct, comb)
                row.prior_wall_delta_pct = _min_opt(row.prior_wall_delta_pct, w_delta)
            for ref in prior_v3s:
                comb, w_delta = _compare_pair_metrics(
                    row, ref, "prior_v3", max_temp_delta_c, max_time_delta_min
                )
                row.prior_v3_delta_pct = _min_opt(row.prior_v3_delta_pct, comb)
                row.prior_wall_delta_pct = _min_opt(row.prior_wall_delta_pct, w_delta)
            computed_prior = _min_opt(row.prior_main_delta_pct, row.prior_v3_delta_pct)
            if row.tier == "product":
                computed_prior = _min_opt(computed_prior, row.prior_wall_delta_pct)
            row.prior_delta_pct = _min_opt(row.prior_delta_pct, computed_prior)

            ext_refs: list[ScoredRow] = []
            if ext_decode_ref is not None:
                ext_refs.append(ext_decode_ref)
            if ext_wall_ref is not None and ext_wall_ref is not ext_decode_ref:
                ext_refs.append(ext_wall_ref)
            ext_comb: float | None = None
            for ref in ext_refs:
                comb, w_delta = _compare_pair_metrics(
                    row, ref, "external", max_temp_delta_c, max_time_delta_min
                )
                ext_comb = _min_opt(ext_comb, comb)
                row.external_wall_delta_pct = _min_opt(row.external_wall_delta_pct, w_delta)
            if row.tier == "product":
                ext_comb = _min_opt(ext_comb, row.external_wall_delta_pct)
            row.external_delta_pct = _min_opt(row.external_delta_pct, ext_comb)

            norm_ref = ext_decode_ref or prior_norm_ref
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


def _compare_pair_metrics(
    cand: ScoredRow,
    ref: ScoredRow,
    label: str,
    max_temp_delta_c: float,
    max_time_delta_min: float,
) -> tuple[float | None, float | None]:
    """Return ``(gated_delta_pct, wall_delta_pct)``; gates PRODUCT wall_s independently."""
    if cand.die_temp_c is not None and ref.die_temp_c is not None:
        dt_c = abs(cand.die_temp_c - ref.die_temp_c)
        if dt_c > max_temp_delta_c:
            _append_unique(
                cand.void_reasons,
                f"{label}_temp_gap_{dt_c:.1f}C_gt_{max_temp_delta_c:.1f}C",
            )
    if not (cand.interleaved and ref.interleaved):
        if cand.timestamp_s is not None and ref.timestamp_s is not None:
            dt_min = abs(cand.timestamp_s - ref.timestamp_s) / 60.0
            if dt_min > max_time_delta_min:
                _append_unique(
                    cand.void_reasons,
                    f"{label}_non_interleaved_time_gap_{dt_min:.1f}m_gt_{max_time_delta_min:.1f}m",
                )
    decode_delta = _pct_change_higher_better(cand.decode_tok_s, ref.decode_tok_s)
    wall_delta = _pct_change_lower_better(cand.wall_s, ref.wall_s)
    rate_delta = _pct_change_lower_better(cand.s_per_1k_tok, ref.s_per_1k_tok)

    if cand.tier == "product":
        # Gate PRODUCT Pi wall-clock time independently from decode tok/s.
        gated = _min_opt(decode_delta, wall_delta)
        if gated is None:
            gated = rate_delta
        return gated, wall_delta
    if decode_delta is not None:
        return decode_delta, wall_delta
    if rate_delta is not None:
        return rate_delta, wall_delta
    return wall_delta, wall_delta


def _compare_pair(
    cand: ScoredRow,
    ref: ScoredRow,
    label: str,
    max_temp_delta_c: float,
    max_time_delta_min: float,
) -> float | None:
    gated, _ = _compare_pair_metrics(cand, ref, label, max_temp_delta_c, max_time_delta_min)
    return gated


def _render_cells(row: ScoredRow) -> list[str]:
    if row.is_unsupported_family:
        row.blank_count = 0
        na_cells = ["N/A (unsupported_family)"] + [BLANK] * 11
        return [
            row.status_badge(),
            f"`{row.run_id}` ({row.engine}/{row.role}, {row.mode}, {row.tier})",
            *na_cells,
            "main:unsupported / --",
        ]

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

    if row.prior_main_unsupported and row.prior_main_delta_pct is None:
        prior_str = f"main:unsupported v3:{_fmt_delta(row.prior_v3_delta_pct)}"
    elif row.prior_main_delta_pct is not None or row.prior_v3_delta_pct is not None:
        prior_str = (
            f"main:{_fmt_delta(row.prior_main_delta_pct)} "
            f"v3:{_fmt_delta(row.prior_v3_delta_pct)}"
        )
    else:
        prior_str = _fmt_delta(row.prior_delta_pct)
    if (
        row.tier == "product"
        and row.prior_wall_delta_pct is not None
        and row.prior_wall_delta_pct < REGRESSION_WARN_PCT
    ):
        prior_str += f" (wall:{_fmt_delta(row.prior_wall_delta_pct)})"
    ext_str = _fmt_delta(row.external_delta_pct)
    if (
        row.tier == "product"
        and row.external_wall_delta_pct is not None
        and row.external_wall_delta_pct < 0.0
    ):
        ext_str += f" (wall:{_fmt_delta(row.external_wall_delta_pct)})"

    run_label = f"`{row.run_id}` ({row.engine}/{row.role}, {row.mode}, {row.tier})"
    if row.has_baseline_known_defect():
        run_label += " [baseline_known_defect]"

    return [
        row.status_badge(),
        run_label,
        *metric_cells,
        f"{prior_str} / {ext_str}",
    ]


def load_raw_records(
    raw_dirs: list[pathlib.Path],
    *,
    exclude_paths: set[pathlib.Path] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    excluded = {p.resolve() for p in (exclude_paths or ())}
    records: list[tuple[str, dict[str, Any]]] = []
    for base in raw_dirs:
        if base.is_file():
            files = [base]
        elif base.is_dir():
            files = sorted(
                p for p in base.rglob("*")
                if p.is_file() and p.suffix in (".json", ".jsonl") and p.resolve() not in excluded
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
        f"Rows with blanks: **{sum(1 for r in sorted_rows if r.blank_count > 0)}** | "
        f"Baseline known defects: **{sum(1 for r in sorted_rows if r.has_baseline_known_defect())}**",
        "- Sort order: `HALT(<-20%)` -> `VOID` -> `REGR(<-5%)` -> `EXT_LOSS` -> `BLANKS` -> `OK` -> `UNSUPPORTED_FAMILY` (generated from raw JSON; zero retyping).",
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
                parts_p = [f"prior={_fmt_delta(r.prior_delta_pct)}"]
                if r.prior_main_delta_pct is not None:
                    parts_p.append(f"main={_fmt_delta(r.prior_main_delta_pct)}")
                if r.prior_v3_delta_pct is not None:
                    parts_p.append(f"v3={_fmt_delta(r.prior_v3_delta_pct)}")
                if r.tier == "product" and r.prior_wall_delta_pct is not None:
                    parts_p.append(f"wall={_fmt_delta(r.prior_wall_delta_pct)}")
                detail_parts.append(" ".join(parts_p))
            if r.external_delta_pct is not None and r.external_delta_pct < 0.0:
                ext_detail = f"external={_fmt_delta(r.external_delta_pct)}"
                if r.tier == "product" and r.external_wall_delta_pct is not None:
                    ext_detail += f" wall={_fmt_delta(r.external_wall_delta_pct)}"
                detail_parts.append(ext_detail)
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

    noted_rows = [r for r in sorted_rows if r.notes]
    if noted_rows:
        lines.append("## Table Notes (Baseline Known Defects, Compile Lifecycle, Unsupported Families)")
        lines.append("")
        for r in noted_rows:
            lines.append(f"- `{r.run_id}` ({r.role}): " + " | ".join(r.notes))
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
        help="Auto-void any finite max_tokens cap on PRODUCT rows (and max_tokens <= 512 on other tiers).",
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
        "--expected-declines",
        default=None,
        help=(
            "Optional per-arm sidecar JSON listing 'baseline_known_defect' allowed_declines "
            "for prior_v3/prior_main rows only (candidate arms still strictly fail on any true fallback)."
        ),
    )
    parser.add_argument(
        "--require-release-companion",
        action="store_true",
        help=(
            "Require a Qwen 3.6 companion comparison against a v2.13.3 prior_main baseline "
            "whenever prior_main=unsupported_family is used (enforced automatically under --strict)."
        ),
    )
    parser.add_argument(
        "--allow-no-release-companion",
        action="store_true",
        help=(
            "Opt out of the automatic Qwen 3.6 v2.13.3 release companion check under --strict "
            "for single-family development checks only."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any row is voided, regressed (< -5%%), or loses to an external baseline.",
    )
    args = parser.parse_args(argv)
    if args.require_release_companion and args.allow_no_release_companion:
        parser.error("--require-release-companion and --allow-no-release-companion are mutually exclusive")

    expected_declines_map: dict[str, dict[str, Any]] | None = None
    exclude_paths: set[pathlib.Path] = set()
    if args.expected_declines:
        sidecar_path = pathlib.Path(args.expected_declines)
        exclude_paths.add(sidecar_path)
        try:
            expected_declines_map = load_expected_declines(sidecar_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"error: failed loading expected-declines sidecar: {exc}", file=sys.stderr)
            return 2

    try:
        raw_records = load_raw_records(
            [pathlib.Path(p) for p in args.raw_dir],
            exclude_paths=exclude_paths,
        )
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: failed loading raw receipts: {exc}", file=sys.stderr)
        return 2

    rows = [
        parse_receipt(
            rec,
            src,
            native_floor_pct=args.native_floor_pct,
            require_uncapped=args.require_uncapped,
            expected_declines=expected_declines_map,
        )
        for src, rec in raw_records
    ]
    if args.tier != "all":
        rows = [r for r in rows if r.tier == args.tier]

    require_release_companion = args.require_release_companion or (
        args.strict and not args.allow_no_release_companion
    )
    attach_comparisons(
        rows,
        max_temp_delta_c=args.max_temp_delta_c,
        max_time_delta_min=args.max_time_delta_min,
        require_dual_baselines=args.strict,
        require_release_companion=require_release_companion,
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
            "baseline_known_defect_rows": sum(1 for r in rows if r.has_baseline_known_defect()),
            "rows": [
                {
                    "run_id": r.run_id,
                    "arm_id": r.arm_id,
                    "role": r.role,
                    "source_file": r.source_file,
                    "status": r.status_badge(),
                    "native_round_pct": r.native_round_pct,
                    "prefill_native_pct": r.prefill_native_pct,
                    "draft_native_pct": r.draft_native_pct,
                    "verify_native_pct": r.verify_native_pct,
                    "compile_lifecycle_counters": r.compile_lifecycle_counters,
                    "baseline_known_defects": r.baseline_known_defects,
                    "unexpected_declines": r.unexpected_declines,
                    "decline_classification": r.decline_classification,
                    "is_unsupported_family": r.is_unsupported_family,
                    "prior_main_status": r.prior_main_status,
                    "prior_delta_pct": r.prior_delta_pct,
                    "prior_main_delta_pct": r.prior_main_delta_pct,
                    "prior_v3_delta_pct": r.prior_v3_delta_pct,
                    "prior_wall_delta_pct": r.prior_wall_delta_pct,
                    "external_delta_pct": r.external_delta_pct,
                    "external_wall_delta_pct": r.external_wall_delta_pct,
                    "norm_wall_s": r.norm_wall_s,
                    "s_per_1k_tok": r.s_per_1k_tok,
                    "void_reasons": r.void_reasons,
                    "warnings": r.warnings,
                    "notes": r.notes,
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
