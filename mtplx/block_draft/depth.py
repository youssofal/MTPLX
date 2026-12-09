# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared-cost causal block-drafter verify depth controller (Class B lossless).

Selects verify width ``M`` (``1`` anchor + ``d = M - 1`` draft tokens, typically
``M in (4, 6, 8, 12, 16)``) **before** each round's draw to maximize expected
committed tokens per millisecond without warmup stalls or width thrashing:

1. **Free +1 unverified-row labeling:** For causal block drafters whose prefix
   rows ``[0 .. M - 1]`` do not depend on row ``M``, drafting
   ``propose_width = min(block_size, M + 1)`` yields one extra draft token
   ``drafts[d]``. On a full accept (``accepted == d``), comparing ``drafts[d]``
   against the target's emitted bonus token labels position ``d`` with zero
   extra target verify row.
2. **4 context-bucketed EMA cost tables:** Exponentially spaced buckets
   ``[0, 4K)``, ``[4K, 16K)``, ``[16K, 64K)``, ``[64K, inf)`` shared across
   requests. Newly visited buckets seed from the nearest already-measured
   bucket. Steady-state EMAs (recorded only when ``M == last_used_width``,
   discarding transition cycles) track ``clean`` vs ``after_reject`` latencies
   plus a slow ``rollback_ms`` penalty EMA with spike damping.
3. **Conditioned hierarchical acceptance rates:** Shared 512-label sliding
   window per ``(after_full, pos)`` with empirical Beta prior weight ``8.0``,
   blended with per-request exponentially decayed counts (``decay = 0.97``).
4. **Targeted stale / plausible probing:** After ``SETTLE_CYCLES = 6`` and
   every ``PROBE_GAP = 8`` rounds, probes only shallower widths or deeper widths
   whose optimistic ceiling ``E[tok]_c / monotone_floor_cost[c]`` can still beat
   the current best, and only when ``samples < 2``, age ``> 4000 ms``, or a cost
   inversion exists.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

ENV_CAUSAL_DEPTH: str = "MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH"
ENV_EXTRA_PROBE_ROW: str = "MTPLX_BLOCK_DRAFTER_EXTRA_PROBE_ROW"
ENV_DEPTH_CANDIDATES: str = "MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"
ENV_DRAFT_WIDTH: str = "MTPLX_BLOCK_DRAFT_WIDTH"
ENV_ADAPTIVE_WIDTH: str = "MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH"
SUPPORTED_SWEEP_WIDTHS: tuple[int, ...] = (4, 6, 8, 12, 16)

NUM_CONTEXT_BUCKETS: int = 4
DEFAULT_LINEAR_WIDTH: int = 4
DEFAULT_MIN_WIDTH: int = 4
DEFAULT_MAX_WIDTH: int = 16
DEFAULT_BASE_M4_MS: float = 14.5
DEFAULT_PER_ROW_MS: float = 0.85
ACCEPT_WINDOW: int = 512
PRIOR_WEIGHT: float = 8.0
OWN_DECAY: float = 0.97
TAU_MS: float = 1200.0
PROBE_RATE: float = 0.5
SPIKE_RATIO: float = 2.0
SPIKE_DAMP: float = 0.2
ROLLBACK_RATE: float = 0.02
ROW_SLOPE_FRAC: float = 0.15
SETTLE_CYCLES: int = 6
PROBE_GAP: int = 8
MIN_DWELL_ROUNDS: int = 8
SWITCH_MIN_GAIN: float = 0.05
MIN_PROBE_SAMPLES: int = 2
STALE_MS: float = 4000.0
PROBE_MIN_GAIN: float = 1.02
SHALLOW_STALE_FLOOR_FRAC: float = 0.85

_AFTER_REJECT_PRIORS: tuple[float, ...] = (0.72, 0.70, 0.69, 0.75)
_AFTER_REJECT_TAIL: float = 0.70
_AFTER_FULL_PRIORS: tuple[float, ...] = (0.91, 0.86, 0.82)
_AFTER_FULL_TAIL: float = 0.78

_FALSY = frozenset({"0", "false", "no", "off", "disabled"})
_TRUTHY = frozenset({"1", "true", "yes", "on", "enabled"})
_WIDTH_AUTO = frozenset({"", "0", "off", "none", "auto", "false", "no", "disabled"})
_SHARED_STATS_ATTR = "_mtplx_block_draft_shared_depth_stats"


def raw_explicit_draft_width(*, respect_env: bool = True) -> int | None:
    """Return requested linear draft width ``M in (4, 6, 8, 12, 16)`` from env, or ``None``."""
    if not respect_env:
        return None
    raw = (os.environ.get(ENV_DRAFT_WIDTH) or "").strip().lower()
    if raw in _WIDTH_AUTO:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"invalid {ENV_DRAFT_WIDTH}={raw!r}; expected one of {SUPPORTED_SWEEP_WIDTHS}"
        ) from exc
    if val not in SUPPORTED_SWEEP_WIDTHS:
        raise ValueError(
            f"unsupported {ENV_DRAFT_WIDTH}={val}; expected one of {SUPPORTED_SWEEP_WIDTHS}"
        )
    return val


def resolve_explicit_draft_width(
    block_size: int | None = None,
    *,
    respect_env: bool = True,
    warn: bool = True,
) -> int | None:
    """Resolve explicit linear draft width ``M``, clamped to ``block_size`` when provided."""
    val = raw_explicit_draft_width(respect_env=respect_env)
    if val is None:
        return None
    if block_size is not None:
        bs = max(2, int(block_size))
        clamped = max(2, min(val, bs))
        if warn and val > bs:
            logger.warning(
                "[mtplx] %s=%d exceeds drafter block_size=%d; clamping to %d in linear mode "
                "(widths > block_size require branching tree verify)",
                ENV_DRAFT_WIDTH,
                val,
                bs,
                clamped,
            )
        return clamped
    return val


def resolve_default_linear_width(
    block_size: int | None = None,
    *,
    default: int = DEFAULT_LINEAR_WIDTH,
    respect_env: bool = True,
) -> int:
    """Resolve active linear draft width ``M`` (explicit override or ``DEFAULT_LINEAR_WIDTH``)."""
    explicit = resolve_explicit_draft_width(block_size, respect_env=respect_env)
    if explicit is not None:
        return explicit
    val = max(2, min(int(default), DEFAULT_MAX_WIDTH))
    if block_size is not None:
        return max(2, min(val, max(2, int(block_size))))
    return val


def adaptive_width_enabled(*, respect_env: bool = True) -> bool:
    """True when ``MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1`` enables acceptance-EMA sweep."""
    if not respect_env:
        return False
    raw = (os.environ.get(ENV_ADAPTIVE_WIDTH) or "").strip().lower()
    if not raw:
        return False
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    raise ValueError(
        f"invalid {ENV_ADAPTIVE_WIDTH}={raw!r}; expected 1/0/true/false"
    )


def causal_depth_controller_enabled() -> bool:
    """True unless ``MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH=0``."""
    raw = (os.environ.get(ENV_CAUSAL_DEPTH) or "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def extra_probe_row_enabled() -> bool:
    """True unless ``MTPLX_BLOCK_DRAFTER_EXTRA_PROBE_ROW=0``."""
    raw = (os.environ.get(ENV_EXTRA_PROBE_ROW) or "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def context_bucket(context_tokens: int) -> int:
    """Map ``context_tokens`` to exponential bucket ``0..3`` (4K / 16K / 64K edges)."""
    ctx = max(0, int(context_tokens))
    for i in range(NUM_CONTEXT_BUCKETS - 1, 0, -1):
        if ctx >= 4096 * (4 ** (i - 1)):
            return i
    return 0


def _parse_depth_candidates_env(
    block_size: int,
    *,
    warn: bool = False,
) -> tuple[tuple[int, ...] | None, bool]:
    """Parse ``MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES``, clamping values > ``block_size``."""
    bs = max(2, min(int(block_size), DEFAULT_MAX_WIDTH))
    raw = (os.environ.get(ENV_DEPTH_CANDIDATES) or "").strip()
    if not raw:
        return None, False
    parsed: set[int] = set()
    clamped = False
    for part in raw.split(","):
        part_s = part.strip()
        if part_s.isdigit():
            val = int(part_s)
            if val >= 2:
                if val > bs:
                    clamped = True
                parsed.add(min(val, bs))
    if not parsed:
        return None, False
    result = tuple(sorted(parsed))
    if clamped and warn:
        logger.warning(
            "[mtplx] %s=%r contains width(s) > drafter block_size=%d; clamping to %s in linear mode "
            "(widths > block_size require branching tree verify)",
            ENV_DEPTH_CANDIDATES,
            raw,
            bs,
            list(result),
        )
    return result, clamped


def _normalize_candidate_sequence(
    candidates: Sequence[int], block_size: int
) -> tuple[tuple[int, ...], bool]:
    """Normalize explicit candidate widths into sorted unique values in ``[2, min(block_size, 16)]``."""
    bs = max(2, min(int(block_size), DEFAULT_MAX_WIDTH))
    parsed: set[int] = set()
    clamped = False
    for raw_w in candidates:
        val = int(raw_w)
        if val >= 2:
            if val > bs:
                clamped = True
            parsed.add(min(val, bs))
    return (tuple(sorted(parsed)) if parsed else (bs,)), clamped


def _resolve_depth_candidates_with_source(
    block_size: int,
    *,
    fused_round: bool = False,
    min_width: int = DEFAULT_MIN_WIDTH,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> tuple[tuple[int, ...], str, bool]:
    """Resolve ``(candidates, source, clamped_to_block_size)`` with strict precedence.

    Precedence:
    1. ``MTPLX_BLOCK_DRAFT_WIDTH`` pins a single static width (zero probing /
       zero compiled-site re-records), clamped to ``block_size``.
    2. ``MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1`` honors an explicit multi-width
       ``MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES`` (e.g. ``"4,8"`` or ``"4,6,8"``),
       and overrides a single-width pin (e.g. ``"4"``) or unset env with
       ``SUPPORTED_SWEEP_WIDTHS`` inside ``[2, block_size]``.
    3. ``MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES`` (values ``> block_size`` or
       ``> DEFAULT_MAX_WIDTH`` clamped).
    4. Built-in default ladder for ``(block_size, fused_round)``.
    """
    bs = max(2, int(block_size))
    cap = min(bs, DEFAULT_MAX_WIDTH)
    raw_explicit = raw_explicit_draft_width()
    if raw_explicit is not None:
        clamped_w = max(2, min(raw_explicit, cap))
        return (clamped_w,), "explicit_width", (raw_explicit > cap)

    env_cands, env_clamped = _parse_depth_candidates_env(bs)
    if adaptive_width_enabled():
        if env_cands is not None and len(env_cands) >= 2:
            return env_cands, "adaptive_width+depth_candidates_env", env_clamped
        sweep = tuple(w for w in SUPPORTED_SWEEP_WIDTHS if 2 <= w <= cap)
        clamped_sweep = any(w > cap for w in SUPPORTED_SWEEP_WIDTHS)
        return (sweep if sweep else (cap,)), "adaptive_width_env", clamped_sweep

    if env_cands is not None:
        return env_cands, "depth_candidates_env", env_clamped

    lo = max(2, min(int(min_width), cap))
    hi = max(lo, min(int(max_width), cap))
    if cap <= lo:
        return (cap,), "default", (bs > cap)
    if cap == 8 and lo == 4:
        return (4, 8), "default", False
    if fused_round:
        picks = [w for w in SUPPORTED_SWEEP_WIDTHS if lo <= w <= hi]
        if hi not in picks:
            picks.append(hi)
        if lo not in picks:
            picks.insert(0, lo)
        return tuple(sorted(set(picks))), "default", (bs > cap)
    return tuple(range(lo, hi + 1)), "default", (bs > cap)


def default_depth_candidates(
    block_size: int,
    *,
    fused_round: bool = False,
    min_width: int = DEFAULT_MIN_WIDTH,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> tuple[int, ...]:
    """Resolve sorted candidate verify widths ``M`` inside ``[2, min(block_size, DEFAULT_MAX_WIDTH)]``."""
    cands, _src, _clamped = _resolve_depth_candidates_with_source(
        block_size,
        fused_round=fused_round,
        min_width=min_width,
        max_width=max_width,
    )
    return cands


def depth_policy_summary(
    block_size: int,
    *,
    fused_round: bool = False,
) -> dict[str, Any]:
    """Return resolved candidate widths, precedence source, and clamping status."""
    bs = max(2, int(block_size))
    cands, source, clamped = _resolve_depth_candidates_with_source(
        bs, fused_round=fused_round
    )
    return {
        "block_size": bs,
        "default_linear_width": DEFAULT_LINEAR_WIDTH,
        "max_width": DEFAULT_MAX_WIDTH,
        "fused_round": bool(fused_round),
        "candidates": list(cands),
        "mode": "adaptive" if len(cands) > 1 else "pinned",
        "engaged": bool(len(cands) > 1),
        "candidate_source": source,
        "clamped_to_block_size": bool(clamped),
        "explicit_draft_width": resolve_explicit_draft_width(bs, warn=False),
        "adaptive_width_env": adaptive_width_enabled(),
        "causal_depth_enabled": causal_depth_controller_enabled(),
    }


def _prior_accept(after_full: bool, pos: int) -> float:
    table = _AFTER_FULL_PRIORS if after_full else _AFTER_REJECT_PRIORS
    if 0 <= pos < len(table):
        return table[pos]
    return _AFTER_FULL_TAIL if after_full else _AFTER_REJECT_TAIL


@dataclass
class _CostEntry:
    ema_ms: float
    samples: int = 0
    last_ms: float = 0.0
    seeded: bool = False


@dataclass
class _BucketCosts:
    clean: dict[int, _CostEntry] = field(default_factory=dict)
    after_reject: dict[int, _CostEntry] = field(default_factory=dict)

    def has_measured(self) -> bool:
        return any(e.samples > 0 for e in self.clean.values()) or any(
            e.samples > 0 for e in self.after_reject.values()
        )


class ContextCostTable:
    """4-bucket exponential context EMA latency table split by clean vs after-reject."""

    def __init__(
        self,
        *,
        base_m4_ms: float = DEFAULT_BASE_M4_MS,
        per_row_ms: float = DEFAULT_PER_ROW_MS,
    ) -> None:
        self._base_m4_ms = max(0.5, float(base_m4_ms))
        self._per_row_ms = max(0.05, float(per_row_ms))
        self._buckets: list[_BucketCosts] = [
            _BucketCosts() for _ in range(NUM_CONTEXT_BUCKETS)
        ]
        self.rollback_ms: float = 0.0

    def _seed_bucket_if_needed(self, b: int) -> _BucketCosts:
        target = self._buckets[b]
        if target.clean or target.after_reject:
            return target
        best_src: _BucketCosts | None = None
        best_dist = NUM_CONTEXT_BUCKETS + 1
        for i, cand in enumerate(self._buckets):
            if i == b or not cand.has_measured():
                continue
            dist = abs(i - b)
            if dist < best_dist:
                best_dist = dist
                best_src = cand
        if best_src is not None:
            for w, entry in best_src.clean.items():
                target.clean[w] = _CostEntry(
                    ema_ms=entry.ema_ms, samples=0, last_ms=0.0, seeded=True
                )
            for w, entry in best_src.after_reject.items():
                target.after_reject[w] = _CostEntry(
                    ema_ms=entry.ema_ms, samples=0, last_ms=0.0, seeded=True
                )
        return target

    def _update_entry(
        self,
        table: dict[int, _CostEntry],
        width: int,
        ms: float,
        *,
        is_probe: bool,
        now_ms: float,
    ) -> None:
        existing = table.get(width)
        if existing is None or (existing.seeded and existing.samples == 0):
            table[width] = _CostEntry(
                ema_ms=ms, samples=1, last_ms=now_ms, seeded=False
            )
            return
        rate = max(1.0 - math.exp(-ms / TAU_MS), 1.0 / float(existing.samples + 1))
        if is_probe:
            rate = max(rate, PROBE_RATE)
        if existing.samples >= 2 and ms > SPIKE_RATIO * existing.ema_ms:
            rate *= SPIKE_DAMP
        existing.ema_ms = (1.0 - rate) * existing.ema_ms + rate * ms
        existing.samples += 1
        existing.last_ms = now_ms
        existing.seeded = False

    def record(
        self,
        bucket: int,
        width: int,
        ms: float,
        *,
        after_reject: bool,
        is_probe: bool = False,
        now_ms: float,
    ) -> None:
        if not math.isfinite(ms) or ms <= 0.0:
            return
        bc = self._seed_bucket_if_needed(bucket)
        target = bc.after_reject if after_reject else bc.clean
        self._update_entry(target, int(width), float(ms), is_probe=is_probe, now_ms=now_ms)
        c_ent = bc.clean.get(int(width))
        r_ent = bc.after_reject.get(int(width))
        if (
            c_ent is not None
            and r_ent is not None
            and c_ent.samples > 0
            and r_ent.samples > 0
        ):
            diff = r_ent.ema_ms - c_ent.ema_ms
            self.rollback_ms += ROLLBACK_RATE * (diff - self.rollback_ms)

    def _clean_like_map(self, bucket: int) -> dict[int, float]:
        bc = self._seed_bucket_if_needed(bucket)
        out: dict[int, float] = {}
        for w, e in bc.clean.items():
            out[w] = e.ema_ms
        for w, e in bc.after_reject.items():
            if w not in out:
                out[w] = max(0.5, e.ema_ms - max(0.0, self.rollback_ms))
        return out

    def sample_info(self, bucket: int, width: int) -> tuple[int, float]:
        bc = self._buckets[bucket]
        c_ent = bc.clean.get(int(width))
        r_ent = bc.after_reject.get(int(width))
        samples = (c_ent.samples if c_ent else 0) + (r_ent.samples if r_ent else 0)
        last = max(c_ent.last_ms if c_ent else 0.0, r_ent.last_ms if r_ent else 0.0)
        return samples, last

    def estimate_clean_ms(self, bucket: int, width: int) -> float:
        w = int(width)
        known = self._clean_like_map(bucket)
        if w in known:
            return max(0.2, known[w])
        if not known:
            bucket_scale = 1.0 + 0.18 * float(bucket)
            return max(
                0.5,
                bucket_scale * (self._base_m4_ms + self._per_row_ms * float(w - 4)),
            )
        keys = sorted(known)
        if len(keys) == 1:
            k0 = keys[0]
            c0 = known[k0]
            slope = max(0.15, (ROW_SLOPE_FRAC * c0) / max(1.0, float(k0)))
            return max(0.2, c0 + slope * float(w - k0))
        if w < keys[0]:
            k0, k1 = keys[0], keys[1]
            slope = max(0.05, (known[k1] - known[k0]) / float(k1 - k0))
            return max(0.2, known[k0] + slope * float(w - k0))
        if w > keys[-1]:
            k0, k1 = keys[-2], keys[-1]
            slope = max(0.05, (known[k1] - known[k0]) / float(k1 - k0))
            return max(0.2, known[k1] + slope * float(w - k1))
        lo_k = max(k for k in keys if k < w)
        hi_k = min(k for k in keys if k > w)
        t = float(w - lo_k) / float(hi_k - lo_k)
        return max(0.2, (1.0 - t) * known[lo_k] + t * known[hi_k])

    def monotone_floor_ms(self, bucket: int, width: int) -> float:
        """Optimistic lower-bound cost for width ``w`` across measured widths ``<= w``."""
        w = int(width)
        known = self._clean_like_map(bucket)
        below = [known[k] for k in known if k <= w]
        if below:
            return max(0.2, max(below))
        return max(0.2, self.estimate_clean_ms(bucket, w) * 0.85)


class ConditionedAcceptanceRates:
    """Shared sliding-window acceptance probabilities keyed by ``(after_full, pos)``."""

    def __init__(
        self,
        *,
        window: int = ACCEPT_WINDOW,
        prior_weight: float = PRIOR_WEIGHT,
    ) -> None:
        self._window = max(16, int(window))
        self._prior_weight = max(1e-3, float(prior_weight))
        self._hist: dict[tuple[bool, int], deque[float]] = {}
        self._sums: dict[tuple[bool, int], float] = {}

    def record(self, after_full: bool, pos: int, accepted_bit: int | float) -> None:
        key = (bool(after_full), int(pos))
        if isinstance(accepted_bit, bool):
            val = 1.0 if accepted_bit else 0.0
        else:
            raw = float(accepted_bit)
            if not math.isfinite(raw):
                return
            val = min(1.0, max(0.0, raw))
        q = self._hist.get(key)
        if q is None:
            q = deque()
            self._hist[key] = q
            self._sums[key] = 0.0
        if len(q) >= self._window:
            self._sums[key] = max(0.0, self._sums[key] - q.popleft())
        q.append(val)
        self._sums[key] += val

    def prob(self, after_full: bool, pos: int) -> float:
        key = (bool(after_full), int(pos))
        q = self._hist.get(key)
        n = len(q) if q is not None else 0
        s = max(0.0, min(float(n), float(self._sums.get(key, 0.0))))
        prior = _prior_accept(bool(after_full), int(pos))
        p = (s + self._prior_weight * prior) / (float(n) + self._prior_weight)
        return min(0.995, max(0.01, p))

    def count(self, after_full: bool, pos: int) -> int:
        q = self._hist.get((bool(after_full), int(pos)))
        return len(q) if q is not None else 0


class SharedDepthStats:
    """Cross-request shared cost tables and conditioned acceptance statistics."""

    def __init__(
        self,
        *,
        base_m4_ms: float = DEFAULT_BASE_M4_MS,
        per_row_ms: float = DEFAULT_PER_ROW_MS,
        greedy: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.greedy: bool = bool(greedy)
        self.costs = ContextCostTable(base_m4_ms=base_m4_ms, per_row_ms=per_row_ms)
        self.accept = ConditionedAcceptanceRates()
        self.total_observations: int = 0
        self.extra_row_labels: int = 0


def get_shared_depth_stats(
    rt: Any,
    *,
    mode_tag: str,
    block_size: int,
    greedy: bool,
    base_m4_ms: float = DEFAULT_BASE_M4_MS,
    per_row_ms: float = DEFAULT_PER_ROW_MS,
) -> SharedDepthStats:
    """Fetch or create a runtime-scoped :class:`SharedDepthStats` bucket."""
    store = getattr(rt, _SHARED_STATS_ATTR, None)
    if not isinstance(store, dict):
        store = {}
        try:
            setattr(rt, _SHARED_STATS_ATTR, store)
        except Exception:
            pass
    key = (str(mode_tag), int(block_size), bool(greedy))
    stats = store.get(key)
    if not isinstance(stats, SharedDepthStats):
        stats = SharedDepthStats(
            base_m4_ms=base_m4_ms,
            per_row_ms=per_row_ms,
            greedy=bool(greedy),
        )
        store[key] = stats
    return stats


class CausalDepthController:
    """Per-request verify width selector backed by cross-request :class:`SharedDepthStats`."""

    def __init__(
        self,
        shared: SharedDepthStats,
        *,
        block_size: int,
        candidates: Sequence[int] | None = None,
        fused_round: bool = False,
        allow_extra_probe_row: bool | None = None,
        greedy: bool | None = None,
        temperature: float | None = None,
        own_decay: float = OWN_DECAY,
        prior_weight: float = PRIOR_WEIGHT,
        settle_cycles: int = SETTLE_CYCLES,
        probe_gap: int = PROBE_GAP,
        stale_ms: float = STALE_MS,
        min_dwell_rounds: int = MIN_DWELL_ROUNDS,
        switch_margin: float = SWITCH_MIN_GAIN,
    ) -> None:
        self.shared = shared
        self.block_size = max(2, int(block_size))
        if greedy is not None:
            self.greedy: bool = bool(greedy)
        elif temperature is not None:
            t_val = float(temperature)
            self.greedy = math.isfinite(t_val) and t_val <= 0.0
        else:
            self.greedy = bool(getattr(shared, "greedy", False))
        if candidates is None:
            cands, cand_src, cand_clamped = _resolve_depth_candidates_with_source(
                self.block_size, fused_round=fused_round
            )
        else:
            cands, cand_clamped = _normalize_candidate_sequence(candidates, self.block_size)
            cand_src = "explicit_arg"
        self.candidates: tuple[int, ...] = cands
        self._candidate_source: str = cand_src
        self._clamped_to_block_size: bool = bool(cand_clamped)
        self.allow_extra_probe_row: bool = (
            extra_probe_row_enabled()
            if allow_extra_probe_row is None
            else bool(allow_extra_probe_row)
        )
        self._own_decay = float(own_decay)
        self._prior_weight = max(1e-3, float(prior_weight))
        self._settle_cycles = max(1, int(settle_cycles))
        self._probe_gap = max(1, int(probe_gap))
        self._stale_ms = max(100.0, float(stale_ms))
        self._min_dwell_rounds = max(0, int(min_dwell_rounds))
        self._switch_margin = max(0.0, float(switch_margin))

        self._own_acc: dict[tuple[bool, int], float] = {}
        self._own_seen: dict[tuple[bool, int], float] = {}
        self._after_full: bool = False
        self._last_width: int | None = None
        self._anchor_width: int | None = None
        self._anchor_dwell_rounds: int = 0
        self._cycles: int = 0
        self._last_probe_cycle: int = -max(self._probe_gap, self._min_dwell_rounds)
        self._pending_probe_width: int | None = None
        self.probes_issued: int = 0
        self.probes_skipped_implausible: int = 0
        self.width_switches: int = 0
        self.switches_suppressed_hysteresis: int = 0
        self.extra_row_labels: int = 0
        self.extra_row_hits: int = 0
        self.transition_cycles_skipped: int = 0
        self._width_counts: dict[int, int] = {}

    def propose_width_for(self, verify_width: int) -> int:
        """Draft ``verify_width + 1`` rows only when greedy & causal under ``block_size``.

        In sampled decoding (``temperature > 0``), comparing an extra proposal
        against an independently sampled bonus token measures collision rate
        (e.g. 5% on identical uniform-20 distributions) instead of speculative
        acceptance (100%), so the unverified ``+1`` probe row stays off.
        """
        vw = int(verify_width)
        if (
            self.allow_extra_probe_row
            and self.greedy
            and len(self.candidates) > 1
            and vw < self.block_size
        ):
            return vw + 1
        return vw

    def _blended_prob_locked(self, after_full: bool, pos: int) -> float:
        key = (bool(after_full), int(pos))
        shared_p = self.shared.accept.prob(key[0], key[1])
        own_a = self._own_acc.get(key, 0.0)
        own_n = self._own_seen.get(key, 0.0)
        p = (own_a + self._prior_weight * shared_p) / (own_n + self._prior_weight)
        return min(0.995, max(0.01, p))

    def _expected_tokens_and_run_locked(
        self, after_full: bool, width: int
    ) -> tuple[float, float]:
        drafts = max(0, int(width) - 1)
        run = 1.0
        ev = 1.0
        for pos in range(drafts):
            run *= self._blended_prob_locked(after_full, pos)
            ev += run
        return ev, run

    def scores(self, *, context_tokens: int) -> dict[int, float]:
        """Current expected tokens/ms score per candidate width."""
        bucket = context_bucket(context_tokens)
        with self.shared.lock:
            rb = max(0.0, self.shared.costs.rollback_ms)
            out: dict[int, float] = {}
            for w in self.candidates:
                ev, run_d = self._expected_tokens_and_run_locked(self._after_full, w)
                clean_c = self.shared.costs.estimate_clean_ms(bucket, w)
                denom = max(1e-3, clean_c + rb * (1.0 - run_d))
                out[w] = ev / denom
            return out

    def choose_width(
        self,
        *,
        context_tokens: int,
        remaining_tokens: int,
        now_ms: float | None = None,
    ) -> tuple[int, bool]:
        """Pick optimal verify width ``M`` and whether this cycle is a cost probe."""
        if len(self.candidates) == 1:
            return self.candidates[0], False
        if int(remaining_tokens) <= self.candidates[0]:
            self._pending_probe_width = None
            return self.candidates[0], False

        # Complete second cycle of an active 2-cycle steady-state probe so the
        # first transition cycle is discarded cleanly and the second cycle records
        # true steady-state latency at the probed width.
        pending = self._pending_probe_width
        if pending is not None:
            self._pending_probe_width = None
            if (
                pending == self._last_width
                and pending in self.candidates
                and int(remaining_tokens) > pending
            ):
                return pending, True

        t_now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        bucket = context_bucket(context_tokens)
        with self.shared.lock:
            rb = max(0.0, self.shared.costs.rollback_ms)
            ev_map: dict[int, float] = {}
            run_map: dict[int, float] = {}
            cost_map: dict[int, float] = {}
            score_map: dict[int, float] = {}
            for w in self.candidates:
                ev, run_d = self._expected_tokens_and_run_locked(self._after_full, w)
                clean_c = self.shared.costs.estimate_clean_ms(bucket, w)
                ev_map[w] = ev
                run_map[w] = run_d
                cost_map[w] = clean_c
                score_map[w] = ev / max(1e-3, clean_c + rb * (1.0 - run_d))

            raw_best_w = max(self.candidates, key=lambda w: (score_map[w], -w))
            cur_w = self._anchor_width
            if cur_w is not None and cur_w in score_map and raw_best_w != cur_w:
                cur_score = score_map[cur_w]
                has_margin = score_map[raw_best_w] >= cur_score * (1.0 + self._switch_margin)
                has_dwell = self._anchor_dwell_rounds >= self._min_dwell_rounds
                if has_margin and has_dwell:
                    best_w = raw_best_w
                    best_score = score_map[raw_best_w]
                else:
                    best_w = cur_w
                    best_score = cur_score
                    self.switches_suppressed_hysteresis += 1
            else:
                best_w = raw_best_w
                best_score = score_map[raw_best_w]

            probe_cooldown = max(self._probe_gap, self._min_dwell_rounds)
            dwell_ready = (
                cur_w is None or self._anchor_dwell_rounds >= self._min_dwell_rounds
            )
            if (
                self._cycles >= self._settle_cycles
                and dwell_ready
                and (self._cycles - self._last_probe_cycle) >= probe_cooldown
            ):
                best_probe: tuple[float, int] | None = None
                rem_i = int(remaining_tokens)
                for c in self.candidates:
                    if c == best_w or rem_i <= c:
                        continue
                    samples, last_t = self.shared.costs.sample_info(bucket, c)
                    stale = samples > 0 and (t_now - last_t) > self._stale_ms
                    inverted = c < best_w and cost_map[c] > cost_map[best_w]
                    needs_probe = (samples < MIN_PROBE_SAMPLES) or stale or inverted
                    if not needs_probe:
                        continue
                    if c < best_w:
                        if samples < MIN_PROBE_SAMPLES or inverted:
                            plausible = True
                            opt_score = score_map[c] if not inverted else best_score * 1.5
                        else:
                            opt_c = max(0.2, cost_map[c] * SHALLOW_STALE_FLOOR_FRAC)
                            opt_denom = max(1e-3, opt_c + rb * (1.0 - run_map[c]))
                            opt_score = ev_map[c] / opt_denom
                            plausible = opt_score > (best_score * PROBE_MIN_GAIN)
                    else:
                        floor_c = self.shared.costs.monotone_floor_ms(bucket, c)
                        opt_denom = max(1e-3, floor_c + rb * (1.0 - run_map[c]))
                        opt_score = ev_map[c] / opt_denom
                        plausible = opt_score > (best_score * PROBE_MIN_GAIN)
                    if not plausible:
                        self.probes_skipped_implausible += 1
                        continue
                    # Prioritize highest optimistic tok/ms candidate so wide high-accept
                    # wins are discovered in 1 probe pair instead of walking linearly.
                    if best_probe is None or opt_score > best_probe[0]:
                        best_probe = (opt_score, c)
                if best_probe is not None:
                    pick_c = best_probe[1]
                    self._last_probe_cycle = self._cycles
                    self._pending_probe_width = pick_c
                    self.probes_issued += 1
                    return pick_c, True

            return best_w, False

    def observe(
        self,
        *,
        verify_width: int,
        accepted: int,
        round_ms: float,
        context_tokens: int,
        extra_draft_token: int | None = None,
        emitted_token: int | None = None,
        extra_accept_prob: float | None = None,
        temperature: float | None = None,
        greedy: bool | None = None,
        record_cost: bool = True,
        is_probe: bool = False,
        now_ms: float | None = None,
    ) -> bool | None:
        """Record verified acceptance labels (plus greedy-only or ratio +1 label) and EMA cost.

        For greedy decoding (``temperature == 0.0``), ``extra_draft_token == emitted_token``
        is an exact ``+1`` acceptance label on full-accept rounds. For sampled decoding
        (``temperature > 0``), token equality against an independently sampled target token
        is biased (e.g. ``1/K`` collision probability on identical uniform-``K`` distributions
        instead of ``1.0`` speculative acceptance); sampled rounds therefore learn strictly
        from verified speculative acceptance unless an explicit importance ratio
        ``extra_accept_prob = min(1, p(x) / q(x))`` is supplied.
        """
        vw = int(verify_width)
        drafts = max(1, vw - 1)
        acc = max(0, min(int(accepted), drafts))
        prev_full = self._after_full
        full_accept = acc >= drafts
        if greedy is not None:
            is_greedy = bool(greedy)
        elif temperature is not None:
            t_val = float(temperature)
            is_greedy = math.isfinite(t_val) and t_val <= 0.0
        else:
            is_greedy = self.greedy

        extra_match: bool | None = None
        extra_label: float | None = None
        if full_accept and drafts < (self.block_size - 1):
            if extra_accept_prob is not None:
                prob_raw = float(extra_accept_prob)
                if math.isfinite(prob_raw):
                    extra_label = min(1.0, max(0.0, prob_raw))
            elif (
                is_greedy
                and extra_draft_token is not None
                and emitted_token is not None
            ):
                extra_match = int(extra_draft_token) == int(emitted_token)
                extra_label = 1.0 if extra_match else 0.0

        t_now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        bucket = context_bucket(context_tokens)

        with self.shared.lock:
            # 1. Update shared and decayed request-local conditioned rates.
            for pos in range(acc):
                self._record_label_locked(prev_full, pos, 1.0)
            if not full_accept:
                self._record_label_locked(prev_full, acc, 0.0)
            elif extra_label is not None:
                self._record_label_locked(prev_full, drafts, extra_label)
                self.extra_row_labels += 1
                self.extra_row_hits += int(extra_match) if extra_match is not None else int(extra_label >= 0.5)
                self.shared.extra_row_labels += 1

            # 2. Update steady-state cost EMA only when width == last_width
            #    (or explicit probe after warming into that width), discarding
            #    one-shot transition cycles.
            if record_cost and math.isfinite(round_ms) and 0.2 <= round_ms <= 500.0:
                if self._last_width == vw:
                    self.shared.costs.record(
                        bucket,
                        vw,
                        round_ms,
                        after_reject=not full_accept,
                        is_probe=is_probe,
                        now_ms=t_now,
                    )
                elif self._last_width is not None:
                    self.transition_cycles_skipped += 1
            self.shared.total_observations += 1

        self._after_full = full_accept
        self._last_width = vw
        if is_probe:
            self._last_probe_cycle = self._cycles
        elif vw in self.candidates:
            if self._anchor_width == vw:
                self._anchor_dwell_rounds += 1
            else:
                if self._anchor_width is not None:
                    self.width_switches += 1
                self._anchor_width = vw
                self._anchor_dwell_rounds = 1
        self._cycles += 1
        self._width_counts[vw] = self._width_counts.get(vw, 0) + 1
        return extra_match

    def _record_label_locked(self, after_full: bool, pos: int, bit: int | float) -> None:
        key = (bool(after_full), int(pos))
        val = 1.0 if (bit is True) else (0.0 if (bit is False) else min(1.0, max(0.0, float(bit))))
        self.shared.accept.record(key[0], key[1], val)
        self._own_acc[key] = self._own_decay * self._own_acc.get(key, 0.0) + val
        self._own_seen[key] = self._own_decay * self._own_seen.get(key, 0.0) + 1.0

    def summary(self, *, context_tokens: int) -> dict[str, Any]:
        bucket = context_bucket(context_tokens)
        sc = self.scores(context_tokens=context_tokens)
        with self.shared.lock:
            rb = round(float(self.shared.costs.rollback_ms), 4)
            clean_est = {
                str(w): round(self.shared.costs.estimate_clean_ms(bucket, w), 3)
                for w in self.candidates
            }
            cost_samples = {
                str(w): int(self.shared.costs.sample_info(bucket, w)[0])
                for w in self.candidates
            }
        return {
            "enabled": True,
            "engaged": bool(len(self.candidates) > 1 and self._cycles > 0),
            "mode": "adaptive" if len(self.candidates) > 1 else "pinned",
            "block_size": int(self.block_size),
            "candidate_source": self._candidate_source,
            "clamped_to_block_size": bool(self._clamped_to_block_size),
            "greedy": self.greedy,
            "candidates": list(self.candidates),
            "last_width": self._last_width,
            "anchor_width": self._anchor_width,
            "anchor_dwell_rounds": int(self._anchor_dwell_rounds),
            "min_dwell_rounds": int(self._min_dwell_rounds),
            "switch_margin": float(self._switch_margin),
            "width_switches": int(self.width_switches),
            "switches_suppressed_hysteresis": int(self.switches_suppressed_hysteresis),
            "width_counts": {str(w): int(c) for w, c in sorted(self._width_counts.items())},
            "context_bucket": bucket,
            "cycles": self._cycles,
            "probes_issued": self.probes_issued,
            "probes_skipped_implausible": self.probes_skipped_implausible,
            "extra_row_labels": self.extra_row_labels,
            "extra_row_hits": self.extra_row_hits,
            "transition_cycles_skipped": self.transition_cycles_skipped,
            "rollback_ms_ema": rb,
            "clean_cost_ms": clean_est,
            "cost_samples": cost_samples,
            "scores_tok_per_ms": {str(w): round(v, 4) for w, v in sc.items()},
        }


class AcceptanceEmaWidthSelector:
    """Unbiased right-censored geometric acceptance-EMA width selector over ``(4, 6, 8, 12, 16)``.

    Used when ``MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1`` selects verify widths
    outside :class:`CausalDepthController` (e.g. non-causal block drafters).
    Uses ``E[tok | M] = sum_{k=0}^{M-1} p_hat^k`` where ``p_hat = s_ema / (s_ema + f_ema)``
    is unbiased under right censoring at every truncation width ``D = M - 1``.
    """

    def __init__(
        self,
        *,
        block_size: int,
        candidates: Sequence[int] | None = None,
        decay: float = 0.85,
        hysteresis: float = SWITCH_MIN_GAIN,
        min_dwell_rounds: int = MIN_DWELL_ROUNDS,
        base_m4_ms: float = DEFAULT_BASE_M4_MS,
        per_row_ms: float = DEFAULT_PER_ROW_MS,
        initial_width: int = DEFAULT_LINEAR_WIDTH,
    ) -> None:
        self.block_size = max(2, int(block_size))
        cap = min(self.block_size, DEFAULT_MAX_WIDTH)
        if candidates is None:
            raw_explicit = raw_explicit_draft_width()
            if raw_explicit is not None:
                clamped_w = max(2, min(raw_explicit, cap))
                self.candidates: tuple[int, ...] = (clamped_w,)
                self._candidate_source: str = "explicit_width"
                self._clamped_to_block_size: bool = bool(raw_explicit > cap)
            else:
                env_cands, env_clamped = _parse_depth_candidates_env(self.block_size)
                if env_cands is not None and (
                    len(env_cands) >= 2 or not adaptive_width_enabled()
                ):
                    self.candidates = env_cands
                    self._candidate_source = "depth_candidates_env"
                    self._clamped_to_block_size = bool(env_clamped)
                else:
                    sweep = tuple(w for w in SUPPORTED_SWEEP_WIDTHS if 2 <= w <= cap)
                    self.candidates = sweep if sweep else (cap,)
                    self._candidate_source = "default_sweep"
                    self._clamped_to_block_size = any(
                        w > cap for w in SUPPORTED_SWEEP_WIDTHS
                    )
        else:
            cands, clamped = _normalize_candidate_sequence(candidates, self.block_size)
            self.candidates = cands
            self._candidate_source = "explicit_arg"
            self._clamped_to_block_size = bool(clamped)
        self._decay = min(0.99, max(0.1, float(decay)))
        self._hysteresis = max(0.0, float(hysteresis))
        self._min_dwell_rounds = max(0, int(min_dwell_rounds))
        self._base_m4_ms = max(0.5, float(base_m4_ms))
        self._per_row_ms = max(0.05, float(per_row_ms))
        self._s_ema: float = 3.0
        self._f_ema: float = 1.0
        self.p_hat: float = 0.75
        self._cost_ema: dict[int, float] = {
            w: max(0.5, self._base_m4_ms + self._per_row_ms * float(w - 4))
            for w in self.candidates
        }
        self._cost_samples: dict[int, int] = {w: 0 for w in self.candidates}
        self.current_width: int = (
            int(initial_width) if int(initial_width) in self.candidates else self.candidates[0]
        )
        self._has_switched: bool = False
        self._dwell_rounds: int = 0
        self.width_switches: int = 0
        self.switches_suppressed_hysteresis: int = 0
        self.rounds: int = 0
        self._width_counts: dict[int, int] = {}

    def expected_tokens(self, width: int) -> float:
        p = self.p_hat
        w = max(1, int(width))
        if abs(1.0 - p) < 1e-6:
            return float(w)
        return (1.0 - (p**w)) / (1.0 - p)

    def choose_width(self, *, remaining_tokens: int) -> int:
        if len(self.candidates) == 1:
            return self.candidates[0]
        if int(remaining_tokens) <= self.candidates[0]:
            return self.candidates[0]
        scores = {
            w: self.expected_tokens(w) / max(0.2, self._cost_ema[w])
            for w in self.candidates
        }
        best_w = max(self.candidates, key=lambda w: (scores[w], -w))
        if best_w != self.current_width:
            cur_score = scores.get(self.current_width, 0.0)
            has_margin = scores[best_w] >= cur_score * (1.0 + self._hysteresis)
            req_dwell = (
                self._min_dwell_rounds
                if self._has_switched
                else min(self._min_dwell_rounds, 8)
            )
            has_dwell = self._dwell_rounds >= req_dwell
            if not (has_margin and has_dwell):
                self.switches_suppressed_hysteresis += 1
                return self.current_width
            self.current_width = best_w
            self._has_switched = True
            self._dwell_rounds = 0
            self.width_switches += 1
        return best_w

    def observe(
        self,
        *,
        verify_width: int,
        accepted: int,
        round_ms: float | None = None,
    ) -> float:
        vw = int(verify_width)
        max_drafts = max(1, vw - 1)
        k = max(0, min(int(accepted), max_drafts))
        fail = 0.0 if k >= max_drafts else 1.0
        self._s_ema = self._decay * self._s_ema + float(k)
        self._f_ema = self._decay * self._f_ema + fail
        denom = self._s_ema + self._f_ema
        raw_p = (self._s_ema / denom) if denom > 1e-9 else 0.75
        self.p_hat = min(0.985, max(0.05, raw_p))
        if (
            round_ms is not None
            and vw in self._cost_ema
            and math.isfinite(float(round_ms))
            and 0.2 <= float(round_ms) <= 500.0
        ):
            n = self._cost_samples[vw]
            alpha = 0.5 if n == 0 else max(0.15, 1.0 / float(n + 1))
            self._cost_ema[vw] = (1.0 - alpha) * self._cost_ema[vw] + alpha * float(round_ms)
            self._cost_samples[vw] = n + 1
        if vw in self.candidates:
            if vw == self.current_width:
                self._dwell_rounds += 1
            else:
                self.current_width = vw
                self._dwell_rounds = 1
        self.rounds += 1
        self._width_counts[vw] = self._width_counts.get(vw, 0) + 1
        return self.p_hat

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "engaged": bool(len(self.candidates) > 1 and self.rounds > 0),
            "mode": "adaptive" if len(self.candidates) > 1 else "pinned",
            "block_size": int(self.block_size),
            "candidate_source": self._candidate_source,
            "clamped_to_block_size": bool(self._clamped_to_block_size),
            "candidates": list(self.candidates),
            "p_hat": round(self.p_hat, 4),
            "current_width": int(self.current_width),
            "dwell_rounds": int(self._dwell_rounds),
            "min_dwell_rounds": int(self._min_dwell_rounds),
            "hysteresis": float(self._hysteresis),
            "width_switches": int(self.width_switches),
            "switches_suppressed_hysteresis": int(self.switches_suppressed_hysteresis),
            "rounds": int(self.rounds),
            "width_counts": {str(w): int(c) for w, c in sorted(self._width_counts.items())},
            "cost_samples": {str(w): int(self._cost_samples[w]) for w in self.candidates},
            "cost_ema_ms": {str(w): round(self._cost_ema[w], 3) for w in self.candidates},
        }


__all__ = [
    "ACCEPT_WINDOW",
    "AcceptanceEmaWidthSelector",
    "CausalDepthController",
    "ConditionedAcceptanceRates",
    "ContextCostTable",
    "DEFAULT_BASE_M4_MS",
    "DEFAULT_LINEAR_WIDTH",
    "DEFAULT_MAX_WIDTH",
    "DEFAULT_MIN_WIDTH",
    "DEFAULT_PER_ROW_MS",
    "ENV_ADAPTIVE_WIDTH",
    "ENV_CAUSAL_DEPTH",
    "ENV_DEPTH_CANDIDATES",
    "ENV_DRAFT_WIDTH",
    "ENV_EXTRA_PROBE_ROW",
    "MIN_DWELL_ROUNDS",
    "NUM_CONTEXT_BUCKETS",
    "OWN_DECAY",
    "PRIOR_WEIGHT",
    "PROBE_GAP",
    "SETTLE_CYCLES",
    "SHALLOW_STALE_FLOOR_FRAC",
    "STALE_MS",
    "SUPPORTED_SWEEP_WIDTHS",
    "SWITCH_MIN_GAIN",
    "SharedDepthStats",
    "adaptive_width_enabled",
    "causal_depth_controller_enabled",
    "context_bucket",
    "default_depth_candidates",
    "depth_policy_summary",
    "extra_probe_row_enabled",
    "get_shared_depth_stats",
    "raw_explicit_draft_width",
    "resolve_default_linear_width",
    "resolve_explicit_draft_width",
]
