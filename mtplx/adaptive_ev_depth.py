# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room lossless adaptive expected-value speculative depth controller & lookup gate.

Selects each decode round's speculative draft width from a supported native
candidate set (default ``d in {1, 2, 3, 5, 7}``, corresponding to verify row
counts ``M = d + 1 in {2, 3, 4, 6, 8}``) by maximizing expected committed tokens
per millisecond:

    E(d) = 1 + sum_{j=1}^{d} prod_{i=0}^{j-1} a_i
    rate(d, b) = E(d) / T(d, b)

where:
- ``a[0..max_d-1]`` are per-position conditional acceptance EMAs (``beta=0.15``)
  initialized with an optimistic prior (``0.85``) so deeper widths ``d=4..7``
  are actively explored rather than starved, updated strictly on tested
  positions (never double-penalizing positions past the first rejection), and
  equipped with a two-sided normalized-rate CUSUM regime-shift detector for
  fast phase transitions (thinking -> code -> prose -> boilerplate).
- ``T(d, b) = T_draft(d, b) + T_verify(d+1, b)`` is a rolling per-KV-bucket
  wall-clock cost table seeded with Apple Silicon M1–M5 analytical priors,
  calibrated live from real round timings with one-time compile-spike defense,
  scale-calibrated cross-depth interpolation for unmeasured widths, and
  periodic ``d_lo + 1`` (next-wider candidate) probes when confidence goes stale.
- :class:`ProcessEVSeedCache` carries learned EMAs and measured ``T(d, b)``
  tables across requests in the same process keyed by ``(model_id, sampler_kind)``
  so round 1 starts at the optimal depth immediately with zero cold-start lag.
- :class:`LookupEscalationGate` schedules 4-gram / suffix-copy lookup blocks
  starting at ``block_k = 7`` (``M = 8`` verify rows) and escalating to
  ``block_k = 14`` (``M = 15`` verify rows — strictly inside the ``M <= 15``
  hyper-connection verify read ceiling and ``M <= 16`` coalesced MoE verify
  ceiling) during verbatim code/tool-output streaks whenever
  ``lookup_tok_per_ms > mtp_tok_per_ms``, backing off immediately on misses.

Exactness contract (100% lossless, Class A / Class B):
- Pure draft-depth scheduling: decisions depend exclusively on completed past
  rounds and hardware timings, never on unsampled draft probabilities or
  post-draw target logits.
- Greedy decoding produces bit-identical tokens whenever the underlying verify
  kernel is row-stable for ``M``; sampled decoding preserves the exact target
  joint token distribution with zero total-variation drift.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import threading
import time
from typing import Any, Mapping, Sequence

#: Default native multi-width draft depths: M = d + 1 in {2, 3, 4, 6, 8}.
DEFAULT_CANDIDATE_DEPTHS: tuple[int, ...] = (1, 2, 3, 5, 7)

#: Conditional per-position acceptance EMA weight.
DEFAULT_BETA: float = 0.15

#: Optimistic conditional acceptance prior so deeper widths are probed, not starved.
DEFAULT_OPTIMISTIC_PRIOR: float = 0.85

#: Rolling wall-clock EMA weight for T(d, kv_bucket) after calibration.
DEFAULT_COST_BETA: float = 0.15

#: Faster downward cost EMA weight when a width settles past warm-up/compile overhead.
_COST_FALL_ALPHA: float = 0.45

#: Fast conditional acceptance EMA weight used only for phase-shift reconciliation.
_FAST_BETA: float = 0.45

#: Two-sided acceptance regime-shift CUSUM parameters for rapid phase transitions.
_CUSUM_DOWN_DRIFT: float = 0.18
_CUSUM_DOWN_THRESHOLD: float = 1.05
_CUSUM_UP_DRIFT: float = 0.18
_CUSUM_UP_THRESHOLD: float = 1.05

#: Hardware verify-row ceilings enforced across MTP and lookup escalation paths.
HC_VERIFY_READ_MAX_ROWS: int = 15
MOE_GROUPED_VERIFY_MAX_ROWS: int = 16

#: Default 4-gram lookup escalation block lengths (M = block_k + 1 in {8, 15}).
DEFAULT_LOOKUP_BASE_BLOCK_K: int = 7
DEFAULT_LOOKUP_ESCALATED_BLOCK_K: int = 14

#: KV-cache context-length bucket upper bounds (tokens): <2K, 2K-8K, 8K-32K, 32K-128K, 128K+.
KV_BUCKET_BOUNDS: tuple[int, ...] = (2048, 8192, 32768, 131072)
KV_BUCKET_LABELS: tuple[str, ...] = ("<2k", "2k-8k", "8k-32k", "32k-128k", "128k+")
#: Representative KV lengths (in K-tokens) per bucket for analytical cost priors.
KV_BUCKET_REP_K: tuple[float, ...] = (1.0, 4.0, 16.0, 64.0, 192.0)

#: Wall-clock ceiling (ms); larger spans are host stalls/tool waits, not GPU rounds.
MAX_VALID_ROUND_MS: float = 5000.0

#: One-time compile/trace spike ratio threshold.
_ONE_TIME_SPIKE_FACTOR: float = 2.0

#: Calibration samples per (depth, kv_bucket) during which cheaper samples snap downward.
_COST_CALIBRATION_SAMPLES: int = 3

#: Opt-in environment switches (default OFF until explicitly enabled).
ADAPTIVE_EV_DEPTH_ENV: str = "MTPLX_ADAPTIVE_EV_DEPTH"
LOOKUP_ESCALATION_ENV: str = "MTPLX_LOOKUP_ESCALATION"
CANDIDATE_DEPTHS_ENV: str = "MTPLX_ADAPTIVE_EV_CANDIDATES"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def adaptive_ev_depth_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return whether the adaptive EV depth controller is enabled (default OFF)."""
    source = os.environ if env is None else env
    raw = str(source.get(ADAPTIVE_EV_DEPTH_ENV, "")).strip().lower()
    if not raw:
        return False
    return raw in _TRUTHY


def lookup_escalation_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return whether escalated 7->14 (M=8->15) 4-gram lookup gating is enabled (default OFF)."""
    source = os.environ if env is None else env
    raw = str(source.get(LOOKUP_ESCALATION_ENV, "")).strip().lower()
    if not raw:
        return False
    return raw in _TRUTHY


def kv_bucket_for_len(kv_len: int) -> int:
    """Map KV context length (tokens) to a coarse bucket index in ``0..4``."""
    length = max(0, int(kv_len))
    for idx, bound in enumerate(KV_BUCKET_BOUNDS):
        if length < bound:
            return idx
    return len(KV_BUCKET_BOUNDS)


def kv_bucket_label(bucket: int) -> str:
    """Human-readable label for a KV bucket index."""
    idx = max(0, min(int(bucket), len(KV_BUCKET_LABELS) - 1))
    return KV_BUCKET_LABELS[idx]


def sampler_kind_key(
    temperature: float = 0.0,
    *,
    top_p: float = 1.0,
    top_k: int = 0,
) -> str:
    """Normalize sampling configuration into a stable cache key for EV seeding."""
    temp = float(temperature)
    if temp <= 0.0:
        return "greedy"
    return f"sampled:t={temp:.2f}:p={float(top_p):.2f}:k={int(top_k)}"


def parse_candidate_depths(
    raw: str | Sequence[int] | None,
    *,
    min_depth: int = 1,
    max_depth: int | None = None,
    max_verify_rows: int = MOE_GROUPED_VERIFY_MAX_ROWS,
) -> tuple[int, ...]:
    """Validate and sort a candidate draft-depth set within hardware verify-row caps."""
    if raw is None:
        parsed = list(DEFAULT_CANDIDATE_DEPTHS)
    elif isinstance(raw, str):
        pieces = [p.strip() for p in raw.split(",") if p.strip()]
        if not pieces:
            parsed = list(DEFAULT_CANDIDATE_DEPTHS)
        else:
            parsed = [int(p) for p in pieces]
    else:
        parsed = [int(v) for v in raw]

    min_d = max(1, int(min_depth))
    hw_max_d = max(1, int(max_verify_rows) - 1)
    eff_max_d = hw_max_d if max_depth is None else min(int(max_depth), hw_max_d)
    if eff_max_d < min_d:
        raise ValueError(
            f"effective max_depth ({eff_max_d}) must be >= min_depth ({min_d})"
        )

    cleaned = sorted({d for d in parsed if min_d <= d <= eff_max_d})
    if not cleaned:
        cleaned = [min_d]
    return tuple(cleaned)


# ---------------------------------------------------------------------------
# Hardware-calibrated analytical round-cost priors (Apple Silicon M1..M5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareCostPrior:
    """Analytical per-generation round-cost prior in milliseconds.

    Models ``T(d, kv_bucket) = T_draft(d, kv_bucket) + T_verify(d + 1, kv_bucket)``
    for Apple Silicon unified-memory bandwidth and compute characteristics.
    Live round measurements override and scale-calibrate these priors per model.
    """

    generation: str
    verify_fixed_ms: float
    verify_row_ms: float
    draft_step_ms: float
    verify_kv_per_1k_ms: float
    verify_kv_row_per_1k_ms: float
    draft_kv_per_1k_ms: float

    def draft_ms(self, depth: int, kv_bucket: int = 0) -> float:
        d = max(0, int(depth))
        kv_k = KV_BUCKET_REP_K[max(0, min(int(kv_bucket), len(KV_BUCKET_REP_K) - 1))]
        return d * (self.draft_step_ms + self.draft_kv_per_1k_ms * kv_k)

    def verify_ms(self, verify_rows: int, kv_bucket: int = 0) -> float:
        rows = max(1, int(verify_rows))
        extra_rows = rows - 1
        kv_k = KV_BUCKET_REP_K[max(0, min(int(kv_bucket), len(KV_BUCKET_REP_K) - 1))]
        return (
            self.verify_fixed_ms
            + self.verify_row_ms * extra_rows
            + self.verify_kv_per_1k_ms * kv_k
            + self.verify_kv_row_per_1k_ms * extra_rows * kv_k
        )

    def round_ms(self, depth: int, kv_bucket: int = 0) -> float:
        d = max(1, int(depth))
        return self.draft_ms(d, kv_bucket) + self.verify_ms(d + 1, kv_bucket)


HARDWARE_COST_PRIORS: dict[str, HardwareCostPrior] = {
    "m5": HardwareCostPrior(
        generation="m5",
        verify_fixed_ms=8.0,
        verify_row_ms=0.25,
        draft_step_ms=0.35,
        verify_kv_per_1k_ms=0.14,
        verify_kv_row_per_1k_ms=0.012,
        draft_kv_per_1k_ms=0.005,
    ),
    "m4": HardwareCostPrior(
        generation="m4",
        verify_fixed_ms=10.5,
        verify_row_ms=0.38,
        draft_step_ms=0.50,
        verify_kv_per_1k_ms=0.20,
        verify_kv_row_per_1k_ms=0.018,
        draft_kv_per_1k_ms=0.007,
    ),
    "m3": HardwareCostPrior(
        generation="m3",
        verify_fixed_ms=13.0,
        verify_row_ms=0.52,
        draft_step_ms=0.68,
        verify_kv_per_1k_ms=0.26,
        verify_kv_row_per_1k_ms=0.025,
        draft_kv_per_1k_ms=0.010,
    ),
    "m2": HardwareCostPrior(
        generation="m2",
        verify_fixed_ms=16.0,
        verify_row_ms=0.70,
        draft_step_ms=0.88,
        verify_kv_per_1k_ms=0.34,
        verify_kv_row_per_1k_ms=0.034,
        draft_kv_per_1k_ms=0.013,
    ),
    "m1": HardwareCostPrior(
        generation="m1",
        verify_fixed_ms=19.5,
        verify_row_ms=0.92,
        draft_step_ms=1.10,
        verify_kv_per_1k_ms=0.44,
        verify_kv_row_per_1k_ms=0.045,
        draft_kv_per_1k_ms=0.017,
    ),
}


@lru_cache(maxsize=1)
def detect_hardware_generation() -> str:
    """Detect local Apple Silicon generation once per process (never raises)."""
    try:
        from .hardware import detect_apple_silicon

        info = detect_apple_silicon()
        gen = str(info.get("apple_silicon_generation") or "").strip().lower()
        if gen in HARDWARE_COST_PRIORS:
            return gen
    except Exception:
        pass
    return "m4"


def hardware_cost_prior(generation: str | None = None) -> HardwareCostPrior:
    """Resolve a :class:`HardwareCostPrior` for ``m1``..``m5`` (auto-detect if None)."""
    gen = (
        detect_hardware_generation()
        if generation is None
        else str(generation).strip().lower()
    )
    if gen in HARDWARE_COST_PRIORS:
        return HARDWARE_COST_PRIORS[gen]
    # Normalize e.g. "Apple M5 Max" or "M6" gracefully.
    try:
        from .hardware import classify_apple_silicon_generation

        classified = classify_apple_silicon_generation(gen)
        if classified in HARDWARE_COST_PRIORS:
            return HARDWARE_COST_PRIORS[classified]
    except Exception:
        pass
    return HARDWARE_COST_PRIORS["m4"]


# ---------------------------------------------------------------------------
# Cost table entry & process-wide cross-request EV seed cache
# ---------------------------------------------------------------------------


@dataclass
class CostEntry:
    """Rolling measured timing state for one ``(depth, kv_bucket)`` cell."""

    draft_ms: float
    verify_ms: float
    total_ms: float
    samples: int = 0
    last_round: int = -1
    unconfirmed_spike: bool = False
    raw_first_ms: float = 0.0


@dataclass(frozen=True)
class EVSeedSnapshot:
    """Immutable cross-request seed snapshot stored in :class:`ProcessEVSeedCache`."""

    model_id: str
    sampler_kind: str
    accept_ema: tuple[float, ...]
    tested_counts: tuple[int, ...]
    # Tuple of (depth, kv_bucket, draft_ms, verify_ms, total_ms, samples)
    cost_entries: tuple[tuple[int, int, float, float, float, int], ...]
    recommended_depth: int | None
    request_count: int
    updated_at: float


class ProcessEVSeedCache:
    """Thread-safe LRU cache seeding round 1 of new requests from recent EV stats.

    Keyed by ``(model_id, sampler_kind)``. Concurrent request threads receive
    immutable :class:`EVSeedSnapshot` copies so shared state is never mutated
    without the lock.
    """

    def __init__(self, *, max_entries: int = 64, ttl_s: float | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_s is not None and ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0 or None")
        self.max_entries = int(max_entries)
        self.ttl_s = ttl_s
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, str], EVSeedSnapshot] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._commits: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, model_id: str, sampler_kind: str) -> EVSeedSnapshot | None:
        key = (str(model_id), str(sampler_kind))
        now = time.monotonic()
        with self._lock:
            snap = self._entries.get(key)
            if snap is None:
                self._misses += 1
                return None
            if self.ttl_s is not None and (now - snap.updated_at) > self.ttl_s:
                del self._entries[key]
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return snap

    def put(
        self,
        model_id: str,
        sampler_kind: str,
        *,
        accept_ema: Sequence[float],
        tested_counts: Sequence[int],
        cost_table: Mapping[tuple[int, int], CostEntry],
        recommended_depth: int | None = None,
        merge_alpha: float = 0.35,
    ) -> EVSeedSnapshot:
        """Store or EMA-blend learned request statistics into the process seed cache."""
        alpha = _clamp(float(merge_alpha), 0.05, 1.0)
        key = (str(model_id), str(sampler_kind))
        now = time.monotonic()

        with self._lock:
            existing = self._entries.get(key)
            new_ema = [_clamp(float(v), 0.0, 1.0) for v in accept_ema]
            new_tested = [max(0, int(c)) for c in tested_counts]
            if len(new_tested) < len(new_ema):
                new_tested.extend([0] * (len(new_ema) - len(new_tested)))

            if existing is not None:
                max_len = max(len(existing.accept_ema), len(new_ema))
                merged_ema: list[float] = []
                merged_tested: list[int] = []
                for idx in range(max_len):
                    has_old = idx < len(existing.accept_ema) and (
                        idx < len(existing.tested_counts) and existing.tested_counts[idx] > 0
                    )
                    has_new = idx < len(new_ema) and new_tested[idx] > 0
                    if has_old and has_new:
                        val = (1.0 - alpha) * existing.accept_ema[idx] + alpha * new_ema[idx]
                        cnt = existing.tested_counts[idx] + new_tested[idx]
                    elif has_new:
                        val = new_ema[idx]
                        cnt = new_tested[idx]
                    elif has_old:
                        val = existing.accept_ema[idx]
                        cnt = existing.tested_counts[idx]
                    else:
                        val = (
                            new_ema[idx]
                            if idx < len(new_ema)
                            else existing.accept_ema[idx]
                        )
                        cnt = 0
                    merged_ema.append(_clamp(val, 0.0, 1.0))
                    merged_tested.append(cnt)

                merged_costs: dict[tuple[int, int], tuple[float, float, float, int]] = {
                    (d, b): (dm, vm, tm, n)
                    for d, b, dm, vm, tm, n in existing.cost_entries
                }
                for (d, b), entry in cost_table.items():
                    if entry.samples <= 0 or entry.total_ms <= 0.0:
                        continue
                    prev = merged_costs.get((int(d), int(b)))
                    if prev is None:
                        merged_costs[(int(d), int(b))] = (
                            float(entry.draft_ms),
                            float(entry.verify_ms),
                            float(entry.total_ms),
                            int(entry.samples),
                        )
                    else:
                        p_dm, p_vm, p_tm, p_n = prev
                        merged_costs[(int(d), int(b))] = (
                            (1.0 - alpha) * p_dm + alpha * float(entry.draft_ms),
                            (1.0 - alpha) * p_vm + alpha * float(entry.verify_ms),
                            (1.0 - alpha) * p_tm + alpha * float(entry.total_ms),
                            min(1000, p_n + int(entry.samples)),
                        )
                req_count = existing.request_count + 1
            else:
                merged_ema = new_ema
                merged_tested = new_tested[: len(new_ema)]
                merged_costs = {
                    (int(d), int(b)): (
                        float(entry.draft_ms),
                        float(entry.verify_ms),
                        float(entry.total_ms),
                        int(entry.samples),
                    )
                    for (d, b), entry in cost_table.items()
                    if entry.samples > 0 and entry.total_ms > 0.0
                }
                req_count = 1

            frozen_costs = tuple(
                (d, b, dm, vm, tm, n)
                for (d, b), (dm, vm, tm, n) in sorted(merged_costs.items())
            )
            snap = EVSeedSnapshot(
                model_id=str(model_id),
                sampler_kind=str(sampler_kind),
                accept_ema=tuple(merged_ema),
                tested_counts=tuple(merged_tested),
                cost_entries=frozen_costs,
                recommended_depth=(
                    int(recommended_depth) if recommended_depth is not None else None
                ),
                request_count=req_count,
                updated_at=now,
            )
            self._entries[key] = snap
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            self._commits += 1
            return snap

    def invalidate(self, model_id: str | None = None) -> int:
        with self._lock:
            if model_id is None:
                removed = len(self._entries)
                self._entries.clear()
                return removed
            target = str(model_id)
            keys = [k for k in self._entries if k[0] == target]
            for k in keys:
                del self._entries[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._commits = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "commits": self._commits,
            }


_PROCESS_EV_SEED_CACHE = ProcessEVSeedCache()


def get_process_ev_seed_cache() -> ProcessEVSeedCache:
    """Return the process-wide thread-safe :class:`ProcessEVSeedCache` singleton."""
    return _PROCESS_EV_SEED_CACHE


def reset_process_ev_seed_cache() -> None:
    """Clear the process-wide EV seed cache (intended for tests and benchmarks)."""
    _PROCESS_EV_SEED_CACHE.clear()


# ---------------------------------------------------------------------------
# Escalated 7 -> 14 (M = 8 -> 15) 4-gram / suffix-copy lookup gate
# ---------------------------------------------------------------------------


class LookupEscalationGate:
    """Adaptive 7 -> 14 (``M = 8 -> 15``) 4-gram lookup block-length gate.

    Starts conservatively at ``base_block_k = 7`` (``M = 8`` verify rows) and
    escalates to ``escalated_block_k = 14`` (``M = 15`` verify rows — staying
    strictly inside ``hc_verify_read`` ``M <= 15`` and ``moe_grouped_verify``
    ``M <= 16``) on verbatim code/tool-output streaks whenever measured
    ``lookup_tok_per_ms > mtp_tok_per_ms``. Any probe miss, weak acceptance
    round, or throughput inversion immediately backs off to ``base_block_k``.
    """

    def __init__(
        self,
        *,
        base_block_k: int = DEFAULT_LOOKUP_BASE_BLOCK_K,
        escalated_block_k: int = DEFAULT_LOOKUP_ESCALATED_BLOCK_K,
        max_verify_rows: int = HC_VERIFY_READ_MAX_ROWS,
        escalate_streak: int = 2,
        streak_accept_ratio: float = 0.75,
        backoff_accept_ratio: float = 0.50,
        min_hit_rate: float = 0.35,
        hit_beta: float = 0.20,
        accept_beta: float = 0.25,
        rate_beta: float = 0.20,
        escalate_rate_margin: float = 0.0,
    ) -> None:
        hw_rows = min(int(max_verify_rows), HC_VERIFY_READ_MAX_ROWS, MOE_GROUPED_VERIFY_MAX_ROWS)
        if hw_rows < 2:
            raise ValueError("max_verify_rows must be >= 2")
        self.max_verify_rows = hw_rows
        self.max_block_k = self.max_verify_rows - 1
        self.base_block_k = max(1, min(int(base_block_k), self.max_block_k))
        self.escalated_block_k = max(
            self.base_block_k, min(int(escalated_block_k), self.max_block_k)
        )
        if escalate_streak < 1:
            raise ValueError("escalate_streak must be >= 1")
        if not 0.0 < hit_beta <= 1.0 or not 0.0 < accept_beta <= 1.0 or not 0.0 < rate_beta <= 1.0:
            raise ValueError("EMA betas must be in (0, 1]")

        self.escalate_streak = int(escalate_streak)
        self.streak_accept_ratio = _clamp(float(streak_accept_ratio), 0.1, 1.0)
        self.backoff_accept_ratio = _clamp(float(backoff_accept_ratio), 0.0, self.streak_accept_ratio)
        self.min_hit_rate = _clamp(float(min_hit_rate), 0.0, 1.0)
        self.hit_beta = float(hit_beta)
        self.accept_beta = float(accept_beta)
        self.rate_beta = float(rate_beta)
        self.escalate_rate_margin = max(0.0, float(escalate_rate_margin))

        self._current_block_k: int = self.base_block_k
        self._hit_rate_ema: float = 0.5
        self._accept_ratio_ema: float = 0.5
        self._accept_streak: int = 0

        self._lookup_tok_ema: float = 0.0
        self._lookup_ms_ema: float = 0.0
        self._lookup_timed_rounds: int = 0

        self._mtp_tok_ema: float = 0.0
        self._mtp_ms_ema: float = 0.0
        self._mtp_timed_rounds: int = 0

        # Telemetry counters
        self.probes: int = 0
        self.probe_hits: int = 0
        self.probe_misses: int = 0
        self.lookup_rounds: int = 0
        self.escalations: int = 0
        self.backoffs: int = 0
        self.last_reason: str = "init"

    @property
    def current_block_k(self) -> int:
        return self._current_block_k

    @property
    def current_verify_rows(self) -> int:
        return self._current_block_k + 1

    @property
    def is_escalated(self) -> bool:
        return self._current_block_k > self.base_block_k

    @property
    def hit_rate_ema(self) -> float:
        return self._hit_rate_ema

    @property
    def accept_ratio_ema(self) -> float:
        return self._accept_ratio_ema

    @property
    def accept_streak(self) -> int:
        return self._accept_streak

    @property
    def lookup_tok_per_ms(self) -> float | None:
        if self._lookup_timed_rounds == 0 or self._lookup_ms_ema <= 0.0:
            return None
        return self._lookup_tok_ema / self._lookup_ms_ema

    @property
    def mtp_tok_per_ms(self) -> float | None:
        if self._mtp_timed_rounds == 0 or self._mtp_ms_ema <= 0.0:
            return None
        return self._mtp_tok_ema / self._mtp_ms_ema

    def verify_rows_for_block(self, block_k: int) -> int:
        capped = max(1, min(int(block_k), self.max_block_k))
        return capped + 1

    def _rate_allows_escalation(self) -> bool:
        l_rate = self.lookup_tok_per_ms
        m_rate = self.mtp_tok_per_ms
        if l_rate is not None and m_rate is not None:
            return l_rate > m_rate * (1.0 + self.escalate_rate_margin)
        # If MTP timing is not yet measured (e.g. a pure copy response), allow
        # escalation when lookup acceptance streak is proven; if lookup timing
        # is missing while MTP is measured, require a timed lookup comparison first.
        if m_rate is not None and l_rate is None:
            return False
        return True

    def should_prefer_lookup(self) -> bool:
        """Whether 4-gram lookup is currently expected to beat or match MTP."""
        l_rate = self.lookup_tok_per_ms
        m_rate = self.mtp_tok_per_ms
        if l_rate is None or m_rate is None:
            return True
        if self._accept_streak > 0:
            return l_rate >= m_rate
        return l_rate >= m_rate * 0.90

    def plan_block_k(
        self,
        *,
        available_len: int | None = None,
        remaining_tokens: int | None = None,
        row_stable_max_rows: int | None = None,
    ) -> int:
        """Return the active lookup draft block length (strictly ``1 + k <= max_verify_rows``)."""
        cap = self.max_block_k
        if row_stable_max_rows is not None:
            cap = min(cap, max(1, int(row_stable_max_rows) - 1))
        block_k = min(self._current_block_k, cap)
        if available_len is not None:
            block_k = min(block_k, max(0, int(available_len)))
        if remaining_tokens is not None:
            block_k = min(block_k, max(0, int(remaining_tokens)))
        return max(0, int(block_k))

    def _backoff(self, reason: str) -> None:
        was_escalated = self._current_block_k > self.base_block_k
        self._accept_streak = 0
        self._current_block_k = self.base_block_k
        if was_escalated:
            self.backoffs += 1
        self.last_reason = reason

    def observe_probe_miss(self) -> dict[str, Any]:
        """Record a 4-gram lookup miss; backs off immediately to ``base_block_k``."""
        self.probes += 1
        self.probe_misses += 1
        self._hit_rate_ema = (1.0 - self.hit_beta) * self._hit_rate_ema
        prev_k = self._current_block_k
        self._backoff("probe_miss")
        return {
            "event": "probe_miss",
            "previous_block_k": prev_k,
            "next_block_k": self._current_block_k,
            "verify_rows": self.current_verify_rows,
            "hit_rate_ema": round(self._hit_rate_ema, 4),
            "accept_streak": self._accept_streak,
            "reason": self.last_reason,
        }

    def observe_mtp(
        self,
        *,
        accepted_depths: int,
        round_ms: float | None = None,
    ) -> None:
        """Record one completed MTP round's throughput for lookup-vs-MTP comparison."""
        if round_ms is None or not math.isfinite(round_ms) or not (0.0 < round_ms < MAX_VALID_ROUND_MS):
            return
        tokens = max(1.0, float(accepted_depths) + 1.0)
        ms = float(round_ms)
        if self._mtp_timed_rounds == 0:
            self._mtp_tok_ema = tokens
            self._mtp_ms_ema = ms
        else:
            alpha = max(self.rate_beta, 1.0 / (self._mtp_timed_rounds + 1))
            self._mtp_tok_ema = (1.0 - alpha) * self._mtp_tok_ema + alpha * tokens
            self._mtp_ms_ema = (1.0 - alpha) * self._mtp_ms_ema + alpha * ms
        self._mtp_timed_rounds += 1
        if self.is_escalated and not self._rate_allows_escalation():
            self._backoff("mtp_rate_overtook_lookup")

    def observe_lookup(
        self,
        *,
        drafted: int,
        accepted: int,
        round_ms: float | None = None,
        hit: bool = True,
    ) -> dict[str, Any]:
        """Update gate state after a verified 4-gram lookup round."""
        if not hit or drafted <= 0:
            return self.observe_probe_miss()

        drafted_i = max(1, int(drafted))
        accepted_i = max(0, min(int(accepted), drafted_i))
        ratio = accepted_i / float(drafted_i)

        self.probes += 1
        self.probe_hits += 1
        self.lookup_rounds += 1
        self._hit_rate_ema = (1.0 - self.hit_beta) * self._hit_rate_ema + self.hit_beta * 1.0
        self._accept_ratio_ema = (
            (1.0 - self.accept_beta) * self._accept_ratio_ema + self.accept_beta * ratio
        )

        if round_ms is not None and math.isfinite(round_ms) and 0.0 < round_ms < MAX_VALID_ROUND_MS:
            tokens = float(accepted_i) + 1.0
            ms = float(round_ms)
            if self._lookup_timed_rounds == 0:
                self._lookup_tok_ema = tokens
                self._lookup_ms_ema = ms
            else:
                alpha = max(self.rate_beta, 1.0 / (self._lookup_timed_rounds + 1))
                self._lookup_tok_ema = (1.0 - alpha) * self._lookup_tok_ema + alpha * tokens
                self._lookup_ms_ema = (1.0 - alpha) * self._lookup_ms_ema + alpha * ms
            self._lookup_timed_rounds += 1

        prev_k = self._current_block_k
        if accepted_i == 0 or ratio < self.backoff_accept_ratio:
            self._backoff("weak_lookup_acceptance")
        elif not self._rate_allows_escalation():
            if self.is_escalated:
                self._backoff("lookup_slower_than_mtp")
            else:
                self._accept_streak = 0
                self.last_reason = "rate_gate_hold"
        elif ratio >= self.streak_accept_ratio:
            self._accept_streak += 1
            if (
                self._accept_streak >= self.escalate_streak
                and self._hit_rate_ema >= self.min_hit_rate
                and self._current_block_k < self.escalated_block_k
            ):
                self._current_block_k = self.escalated_block_k
                self.escalations += 1
                self.last_reason = "escalated_streak"
            else:
                self.last_reason = "streak_hold" if self.is_escalated else "building_streak"
        else:
            # Moderate acceptance between backoff_accept_ratio and streak_accept_ratio:
            # reset escalation streak and return safely to base_block_k if escalated.
            if self.is_escalated:
                self._backoff("moderate_acceptance_backoff")
            else:
                self._accept_streak = 0
                self.last_reason = "base_hold"

        return {
            "event": "lookup_round",
            "drafted": drafted_i,
            "accepted": accepted_i,
            "accept_ratio": round(ratio, 4),
            "previous_block_k": prev_k,
            "next_block_k": self._current_block_k,
            "verify_rows": self.current_verify_rows,
            "escalated": self.is_escalated,
            "accept_streak": self._accept_streak,
            "hit_rate_ema": round(self._hit_rate_ema, 4),
            "accept_ratio_ema": round(self._accept_ratio_ema, 4),
            "lookup_tok_per_ms": (
                None if self.lookup_tok_per_ms is None else round(self.lookup_tok_per_ms, 5)
            ),
            "mtp_tok_per_ms": (
                None if self.mtp_tok_per_ms is None else round(self.mtp_tok_per_ms, 5)
            ),
            "reason": self.last_reason,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "base_block_k": self.base_block_k,
            "escalated_block_k": self.escalated_block_k,
            "max_verify_rows": self.max_verify_rows,
            "current_block_k": self._current_block_k,
            "current_verify_rows": self.current_verify_rows,
            "is_escalated": self.is_escalated,
            "probes": self.probes,
            "probe_hits": self.probe_hits,
            "probe_misses": self.probe_misses,
            "lookup_rounds": self.lookup_rounds,
            "escalations": self.escalations,
            "backoffs": self.backoffs,
            "hit_rate_ema": round(self._hit_rate_ema, 4),
            "accept_ratio_ema": round(self._accept_ratio_ema, 4),
            "accept_streak": self._accept_streak,
            "lookup_tok_per_ms": (
                None if self.lookup_tok_per_ms is None else round(self.lookup_tok_per_ms, 5)
            ),
            "mtp_tok_per_ms": (
                None if self.mtp_tok_per_ms is None else round(self.mtp_tok_per_ms, 5)
            ),
            "last_reason": self.last_reason,
        }


# ---------------------------------------------------------------------------
# Unified per-round schedule plan & AdaptiveEVDepthController
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundPlan:
    """Per-round speculative execution plan (MTP or escalated 4-gram lookup)."""

    source: str  # "mtp" | "lookup"
    depth: int
    verify_rows: int
    kv_bucket: int
    reason: str
    expected_tokens: float
    expected_ms: float
    expected_tok_per_ms: float


class AdaptiveEVDepthController:
    """Lossless expected-value speculative depth controller for ``generate_mtpk``.

    Compatible with ``generate_mtpk``'s ``adaptive_policy`` surface:
    - ``current_depth`` is read at the top of each decode round (no per-draft-step
      host synchronization required, keeping native ``Qwen4DraftProgram`` intact).
    - ``observe(...)`` updates conditional acceptance EMAs, per-KV-bucket round
      costs ``T(d, kv_bucket)``, regime-shift detectors, and selects the next
      round's optimal depth in ``candidate_depths``.
    - ``should_continue_after_draft(...)`` is provided as a zero-overhead shim
      for loops that invoke the step callback.
    """

    wants_draft_metrics: bool = False
    accepts_verify_cost: bool = True
    accepts_cycle_ms: bool = True
    accepts_kv_len: bool = True

    def __init__(
        self,
        *,
        candidate_depths: Sequence[int] | str | None = DEFAULT_CANDIDATE_DEPTHS,
        min_depth: int = 1,
        max_depth: int | None = None,
        max_verify_rows: int = MOE_GROUPED_VERIFY_MAX_ROWS,
        start_depth: int | None = None,
        beta: float = DEFAULT_BETA,
        optimistic_prior: float = DEFAULT_OPTIMISTIC_PRIOR,
        cost_beta: float = DEFAULT_COST_BETA,
        chip_generation: str | None = None,
        initial_kv_len: int = 0,
        probe_interval: int = 16,
        stale_rounds: int = 24,
        cusum_drift: float = _CUSUM_DOWN_DRIFT,
        cusum_threshold: float = _CUSUM_DOWN_THRESHOLD,
        cusum_up_drift: float = _CUSUM_UP_DRIFT,
        cusum_up_threshold: float = _CUSUM_UP_THRESHOLD,
        min_rounds_to_commit: int = 2,
        model_id: str | None = None,
        sampler_kind: str = "greedy",
        seed_cache: ProcessEVSeedCache | None = None,
        lookup_gate: LookupEscalationGate | None = None,
        is_moe: bool = False,
    ) -> None:
        if not 0.0 < float(beta) <= 1.0:
            raise ValueError("beta must be in (0, 1]")
        if not 0.0 < float(optimistic_prior) <= 1.0:
            raise ValueError("optimistic_prior must be in (0, 1]")
        if not 0.0 < float(cost_beta) <= 1.0:
            raise ValueError("cost_beta must be in (0, 1]")
        if probe_interval < 0:
            raise ValueError("probe_interval must be >= 0")
        if stale_rounds < 0:
            raise ValueError("stale_rounds must be >= 0")

        self.max_verify_rows = max(2, min(int(max_verify_rows), MOE_GROUPED_VERIFY_MAX_ROWS))
        self.candidate_depths: tuple[int, ...] = parse_candidate_depths(
            candidate_depths,
            min_depth=min_depth,
            max_depth=max_depth,
            max_verify_rows=self.max_verify_rows,
        )
        self.min_depth: int = self.candidate_depths[0]
        self.max_depth: int = self.candidate_depths[-1]

        self.beta: float = float(beta)
        self.optimistic_prior: float = float(optimistic_prior)
        self.cost_beta: float = float(cost_beta)
        self.probe_interval: int = int(probe_interval)
        self.stale_rounds: int = int(stale_rounds)
        self.cusum_drift: float = float(cusum_drift)
        self.cusum_threshold: float = float(cusum_threshold)
        self.cusum_up_drift: float = float(cusum_up_drift)
        self.cusum_up_threshold: float = float(cusum_up_threshold)
        self.min_rounds_to_commit: int = max(1, int(min_rounds_to_commit))

        base_prior = hardware_cost_prior(chip_generation)
        self.is_moe: bool = bool(is_moe)
        if self.is_moe:
            # Routed MoE models activate ~7-8 additional unique experts per extra verify
            # row plus an extra full MTP draft step (~2.5-4.5x steeper marginal width cost
            # than dense models). Live measurements immediately replace this prior.
            self.cost_prior = HardwareCostPrior(
                generation=base_prior.generation,
                verify_fixed_ms=base_prior.verify_fixed_ms,
                verify_row_ms=base_prior.verify_row_ms * 4.5,
                draft_step_ms=base_prior.draft_step_ms * 2.5,
                verify_kv_per_1k_ms=base_prior.verify_kv_per_1k_ms,
                verify_kv_row_per_1k_ms=base_prior.verify_kv_row_per_1k_ms,
                draft_kv_per_1k_ms=base_prior.draft_kv_per_1k_ms,
            )
        else:
            self.cost_prior = base_prior
        self.chip_generation: str = self.cost_prior.generation
        self.model_id: str | None = str(model_id) if model_id is not None else None
        self.sampler_kind: str = str(sampler_kind)
        self._seed_cache: ProcessEVSeedCache | None = seed_cache

        self._kv_bucket: int = kv_bucket_for_len(initial_kv_len)
        self._accept_ema: list[float] = [self.optimistic_prior for _ in range(self.max_depth)]
        self._accept_fast: list[float] = [self.optimistic_prior for _ in range(self.max_depth)]
        self._attempt_counts: list[int] = [0 for _ in range(self.max_depth)]
        self._tested_counts: list[int] = [0 for _ in range(self.max_depth)]
        self._last_tested_round: list[int] = [-1 for _ in range(self.max_depth)]

        self._costs: dict[tuple[int, int], CostEntry] = {}
        self._cycles_observed: int = 0
        self._last_probe_round: int = 0
        self._cusum_down: float = 0.0
        self._cusum_up: float = 0.0
        self._up_streak: int = 0
        self._down_streak: int = 0
        self._phase_shifts_down: int = 0
        self._phase_shifts_up: int = 0
        self._width_probes: int = 0
        self._last_reason: str = "init"
        self.seeded_from_cache: bool = False

        self.lookup_gate: LookupEscalationGate = (
            lookup_gate
            if lookup_gate is not None
            else LookupEscalationGate(
                max_verify_rows=min(self.max_verify_rows, HC_VERIFY_READ_MAX_ROWS)
            )
        )

        # Apply cross-request EV seed when available so round 1 starts optimal.
        if self._seed_cache is not None and self.model_id is not None:
            snap = self._seed_cache.get(self.model_id, self.sampler_kind)
            if snap is not None:
                self._apply_seed_snapshot(snap)

        if self.seeded_from_cache and start_depth is None:
            chosen, reason = self.select_depth(kv_len=initial_kv_len, allow_probe=False)
            self.current_depth: int = chosen
            self._last_reason = f"seeded:{reason}"
        else:
            self.current_depth = self._resolve_start_depth(start_depth)
            self._last_reason = "cold_start"

    def _resolve_start_depth(self, start_depth: int | None) -> int:
        if start_depth is not None:
            target = int(start_depth)
            return min(self.candidate_depths, key=lambda d: (abs(d - target), d))
        if 3 in self.candidate_depths:
            return 3
        below_or_eq = [d for d in self.candidate_depths if d <= 3]
        return below_or_eq[-1] if below_or_eq else self.candidate_depths[0]

    def _apply_seed_snapshot(self, snap: EVSeedSnapshot) -> None:
        self.seeded_from_cache = True
        for idx in range(min(self.max_depth, len(snap.accept_ema))):
            tested = snap.tested_counts[idx] if idx < len(snap.tested_counts) else 0
            if tested > 0:
                val = _clamp(float(snap.accept_ema[idx]), 0.0, 1.0)
                self._accept_ema[idx] = val
                self._accept_fast[idx] = val
                # Carry bounded prior confidence so a seeded request still adapts swiftly.
                self._tested_counts[idx] = min(4, int(tested))
                self._last_tested_round[idx] = 0
        for d, b, dm, vm, tm, n in snap.cost_entries:
            if d < 1 or d > self.max_depth or tm <= 0.0 or n <= 0:
                continue
            self._costs[(int(d), int(b))] = CostEntry(
                draft_ms=float(dm),
                verify_ms=float(vm),
                total_ms=float(tm),
                samples=min(4, int(n)),
                last_round=0,
            )

    @classmethod
    def from_seed_cache(
        cls,
        *,
        model_id: str,
        sampler_kind: str = "greedy",
        seed_cache: ProcessEVSeedCache | None = None,
        **kwargs: Any,
    ) -> "AdaptiveEVDepthController":
        """Construct a controller seeded from ``seed_cache`` (or the process singleton)."""
        cache = get_process_ev_seed_cache() if seed_cache is None else seed_cache
        return cls(
            model_id=model_id,
            sampler_kind=sampler_kind,
            seed_cache=cache,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Read-only inspection properties & EV math
    # ------------------------------------------------------------------

    @property
    def accept_ema(self) -> tuple[float, ...]:
        """Conditional per-position acceptance EMAs ``a[0..max_depth-1]``."""
        return tuple(self._accept_ema)

    @property
    def kv_bucket(self) -> int:
        return self._kv_bucket

    @property
    def cycles_observed(self) -> int:
        return self._cycles_observed

    def expected_tokens(self, depth: int) -> float:
        """Expected committed tokens per round: ``E(d) = 1 + sum_{j=1..d} prod_{i=0..j-1} a_i``."""
        d = max(0, min(int(depth), self.max_depth))
        total = 1.0
        prefix = 1.0
        for idx in range(d):
            prefix *= self._accept_ema[idx]
            total += prefix
        return total

    def estimated_round_ms(self, depth: int, kv_bucket: int | None = None) -> float:
        """Estimated wall-clock round time ``T(d, kv_bucket)`` in milliseconds.

        Uses live measured EMA when available; for unmeasured widths, scales the
        hardware-calibrated analytical prior by the measured-to-prior ratio of
        observed depths in the same (or nearest) KV bucket so the policy stays
        scale-invariant across 4B..120B+ models.
        """
        d = max(1, min(int(depth), self.max_depth))
        b = self._kv_bucket if kv_bucket is None else max(0, int(kv_bucket))
        entry = self._costs.get((d, b))
        if entry is not None and entry.samples > 0 and entry.total_ms > 0.0:
            return entry.total_ms

        prior_d = self.cost_prior.round_ms(d, b)
        # Scale-calibrate from measured depths in the same KV bucket first.
        same_bucket = [
            (od, ent)
            for (od, ob), ent in self._costs.items()
            if ob == b and ent.samples > 0 and ent.total_ms > 0.0
        ]
        if same_bucket:
            same_bucket.sort(key=lambda item: item[0])
            # Bracketed linear interpolation if measured on both sides.
            lower = [item for item in same_bucket if item[0] < d]
            upper = [item for item in same_bucket if item[0] > d]
            if lower and upper:
                d_lo, e_lo = lower[-1]
                d_hi, e_hi = upper[0]
                frac = (d - d_lo) / float(d_hi - d_lo)
                interp = e_lo.total_ms + frac * (e_hi.total_ms - e_lo.total_ms)
                if interp > 0.0:
                    return interp
            # Otherwise scale analytical prior by nearest measured depth's ratio.
            nearest_d, nearest_e = min(same_bucket, key=lambda item: abs(item[0] - d))
            prior_near = self.cost_prior.round_ms(nearest_d, b)
            if prior_near > 0.0:
                return max(0.05, prior_d * (nearest_e.total_ms / prior_near))

        # Fall back to scaling from any measured KV bucket if this bucket is cold.
        any_measured = [
            (od, ob, ent)
            for (od, ob), ent in self._costs.items()
            if ent.samples > 0 and ent.total_ms > 0.0
        ]
        if any_measured:
            od, ob, ent = min(
                any_measured, key=lambda item: (abs(item[1] - b), abs(item[0] - d))
            )
            prior_ref = self.cost_prior.round_ms(od, ob)
            if prior_ref > 0.0:
                return max(0.05, prior_d * (ent.total_ms / prior_ref))

        return prior_d

    def expected_tok_per_ms(self, depth: int, kv_bucket: int | None = None) -> float:
        """Expected throughput ``E(d) / T(d, kv_bucket)`` in tokens per millisecond."""
        cost = self.estimated_round_ms(depth, kv_bucket)
        return self.expected_tokens(depth) / max(cost, 1e-6)

    def _next_wider_candidate(self, depth: int) -> int | None:
        for cand in self.candidate_depths:
            if cand > depth:
                return cand
        return None

    def _is_depth_stale(self, depth: int, kv_bucket: int) -> bool:
        """Whether acceptance or cost confidence for ``depth`` has gone stale."""
        pos_idx = min(depth - 1, self.max_depth - 1)
        if self._tested_counts[pos_idx] == 0:
            return True
        if (
            self.stale_rounds > 0
            and self._last_tested_round[pos_idx] >= 0
            and (self._cycles_observed - self._last_tested_round[pos_idx]) >= self.stale_rounds
        ):
            return True
        cost_entry = self._costs.get((depth, kv_bucket))
        if cost_entry is None or cost_entry.samples == 0:
            return True
        if (
            self.stale_rounds > 0
            and cost_entry.last_round >= 0
            and (self._cycles_observed - cost_entry.last_round) >= self.stale_rounds
        ):
            return True
        return False

    def select_depth(
        self,
        *,
        kv_len: int | None = None,
        allow_probe: bool = True,
        last_attempted: int | None = None,
        last_accepted: int | None = None,
    ) -> tuple[int, str]:
        """Choose the EV-optimal candidate depth (with stale-width probing)."""
        b = self._kv_bucket if kv_len is None else kv_bucket_for_len(kv_len)
        best_d = max(
            self.candidate_depths,
            key=lambda d: (self.expected_tok_per_ms(d, b), -d),
        )
        reason = "ev_optimal"

        # Guard cold climbs: avoid jumping past an unmeasured intermediate width
        # or climbing onto an untested deeper width right after an early rejection.
        if last_attempted is not None and last_accepted is not None and best_d > last_attempted:
            next_up = self._next_wider_candidate(last_attempted)
            if next_up is not None and best_d > next_up:
                next_entry = self._costs.get((next_up, b))
                if next_entry is None or next_entry.samples == 0:
                    best_d = next_up
                    reason = "ev_climb_step"
            target_untested = self._tested_counts[best_d - 1] == 0
            # Require a full accept for d <= 3 (and >= d-1 for d >= 5) before
            # climbing into a completely untested width (prevents cold-prose overshoot).
            min_reach = last_attempted if last_attempted <= 3 else last_attempted - 1
            if target_untested and last_accepted < min_reach:
                best_d = min(
                    self.candidate_depths,
                    key=lambda d: (abs(d - last_attempted), d),
                )
                reason = "hold_untested_after_reject"

        # For MoE models, calibrate unmeasured narrower widths (d=1, d=2) early so
        # the controller compares real measured T(1), T(2), T(3) instead of relying
        # solely on analytical priors.
        if (
            self.is_moe
            and allow_probe
            and self._cycles_observed >= 2
            and self._cycles_observed <= 12
        ):
            for narrow_d in (1, 2):
                if narrow_d in self.candidate_depths:
                    ent = self._costs.get((narrow_d, b))
                    if ent is None or ent.samples < 2:
                        return narrow_d, "moe_width_calibrate"

        # Periodic d_lo + 1 (next-wider candidate) probe when confidence is stale
        # so phase transitions (thinking -> code -> boilerplate) are caught promptly.
        # Never probe wider right after a 0-accept round.
        if (
            allow_probe
            and self.probe_interval > 0
            and self._cycles_observed >= self.probe_interval
            and (self._cycles_observed - self._last_probe_round) >= self.probe_interval
            and (last_accepted is None or last_accepted > 0)
        ):
            next_wider = self._next_wider_candidate(best_d)
            if next_wider is not None and self._is_depth_stale(next_wider, b):
                # Only probe wider when the immediate prefix has non-trivial survival.
                # For MoE models, require cumulative survival >= 0.30 so low-survival
                # d=2/3 prompts never waste compiles/rounds probing d=5/7.
                if self.is_moe:
                    surv = 1.0
                    for i in range(min(best_d, self.max_depth)):
                        surv *= self._accept_ema[i]
                    prefix_ok = surv >= 0.30
                else:
                    prefix_ok = self._accept_ema[min(best_d - 1, self.max_depth - 1)] >= 0.30
                if prefix_ok:
                    self._last_probe_round = self._cycles_observed
                    self._width_probes += 1
                    return next_wider, "width_probe"

        return best_d, reason

    # ------------------------------------------------------------------
    # Cost learning & phase-shift detection
    # ------------------------------------------------------------------

    def _record_cost(
        self,
        depth: int,
        kv_bucket: int,
        *,
        draft_ms: float | None,
        verify_ms: float | None,
        cycle_ms: float | None,
    ) -> float | None:
        d = max(1, min(int(depth), self.max_depth))
        b = max(0, int(kv_bucket))
        prior_draft = self.cost_prior.draft_ms(d, b)
        prior_verify = self.cost_prior.verify_ms(d + 1, b)
        prior_total = prior_draft + prior_verify

        have_split = (
            draft_ms is not None
            and verify_ms is not None
            and math.isfinite(draft_ms)
            and math.isfinite(verify_ms)
            and draft_ms >= 0.0
            and verify_ms > 0.0
            and (draft_ms + verify_ms) < MAX_VALID_ROUND_MS
        )
        have_cycle = (
            cycle_ms is not None
            and math.isfinite(cycle_ms)
            and 0.0 < cycle_ms < MAX_VALID_ROUND_MS
        )
        if not have_split and not have_cycle:
            return None

        if have_split:
            obs_draft = float(draft_ms)  # type: ignore[arg-type]
            obs_verify = float(verify_ms)  # type: ignore[arg-type]
            obs_total = obs_draft + obs_verify
        else:
            obs_total = float(cycle_ms)  # type: ignore[arg-type]
            frac_draft = prior_draft / max(prior_total, 1e-6)
            obs_draft = obs_total * frac_draft
            obs_verify = obs_total * (1.0 - frac_draft)

        key = (d, b)
        entry = self._costs.get(key)
        if entry is None or entry.samples == 0:
            # First sample of this (depth, kv_bucket): compare against the
            # scale-calibrated expectation (not just raw 1x prior) so a
            # one-time compile/trace spike (> 2.5x expected) is provisionally
            # capped and re-confirmed on the next round, while a genuinely
            # slower model confirms its true cost immediately on sample 2.
            expected_ref = self.estimated_round_ms(d, b)
            if obs_total > 2.5 * expected_ref:
                capped_total = 1.8 * expected_ref
                scale = capped_total / obs_total
                self._costs[key] = CostEntry(
                    draft_ms=obs_draft * scale,
                    verify_ms=obs_verify * scale,
                    total_ms=capped_total,
                    samples=1,
                    last_round=self._cycles_observed,
                    unconfirmed_spike=True,
                    raw_first_ms=obs_total,
                )
            else:
                self._costs[key] = CostEntry(
                    draft_ms=obs_draft,
                    verify_ms=obs_verify,
                    total_ms=obs_total,
                    samples=1,
                    last_round=self._cycles_observed,
                )
            return obs_total

        entry.samples += 1
        entry.last_round = self._cycles_observed
        prev_total = entry.total_ms

        if entry.unconfirmed_spike:
            # Second sample immediately resolves whether sample 1 was a one-time
            # compile spike (drops back to steady-state latency) or a genuinely
            # slower model (stays high -> snaps to true latency).
            entry.unconfirmed_spike = False
            entry.draft_ms = obs_draft
            entry.verify_ms = obs_verify
            entry.total_ms = obs_total
            return obs_total

        if entry.samples <= _COST_CALIBRATION_SAMPLES:
            # During calibration, snap down immediately on cheaper rounds (compile
            # overhead only adds); still track genuinely slower models via EMA.
            if obs_total < prev_total:
                entry.draft_ms = obs_draft
                entry.verify_ms = obs_verify
                entry.total_ms = obs_total
            else:
                alpha = self.cost_beta
                capped = min(obs_total, prev_total * _ONE_TIME_SPIKE_FACTOR)
                scale = capped / max(obs_total, 1e-9)
                entry.draft_ms += alpha * (obs_draft * scale - entry.draft_ms)
                entry.verify_ms += alpha * (obs_verify * scale - entry.verify_ms)
                entry.total_ms = entry.draft_ms + entry.verify_ms
            return obs_total

        if obs_total * _ONE_TIME_SPIKE_FACTOR < prev_total:
            # Previous estimate held a one-time compile/graph-recording spike.
            entry.draft_ms = obs_draft
            entry.verify_ms = obs_verify
            entry.total_ms = obs_total
        elif obs_total < prev_total:
            entry.draft_ms += _COST_FALL_ALPHA * (obs_draft - entry.draft_ms)
            entry.verify_ms += _COST_FALL_ALPHA * (obs_verify - entry.verify_ms)
            entry.total_ms = entry.draft_ms + entry.verify_ms
        else:
            capped = min(obs_total, prev_total * _ONE_TIME_SPIKE_FACTOR)
            scale = capped / max(obs_total, 1e-9)
            entry.draft_ms += self.cost_beta * (obs_draft * scale - entry.draft_ms)
            entry.verify_ms += self.cost_beta * (obs_verify * scale - entry.verify_ms)
            entry.total_ms = entry.draft_ms + entry.verify_ms
        return obs_total

    def _update_phase_shift(
        self,
        *,
        attempted: int,
        accepted: int,
        expected_acc_before: float,
    ) -> str | None:
        denom = float(max(1, attempted))
        actual_rate = accepted / denom
        expected_rate = expected_acc_before / denom
        deficit = expected_rate - actual_rate
        # Variance-stabilized token surplus: prevents 1-token coin flips at d=1
        # or single lucky rounds at d=2 from causing false upward jumps in prose.
        z_up = (accepted - expected_acc_before) / math.sqrt(denom)

        self._cusum_down = max(0.0, self._cusum_down + (deficit - self.cusum_drift))
        if actual_rate < 0.35 and deficit > self.cusum_drift:
            self._down_streak += 1
        else:
            self._down_streak = 0

        # Upward shift detection is only relevant when we are below max_depth
        # and not already in a high-acceptance regime (prevents pinning steady-state
        # a=0.90 EMAs up to 1.00 and causing false downward triggers).
        up_eligible = attempted < self.max_depth and expected_rate < 0.65
        if up_eligible and accepted == attempted:
            self._up_streak += 1
            self._cusum_up = max(0.0, self._cusum_up + (z_up - self.cusum_up_drift))
        else:
            self._up_streak = 0
            self._cusum_up = max(0.0, self._cusum_up + min(0.0, z_up) - self.cusum_up_drift)

        n_tested = min(attempted, accepted + 1)

        if self._cusum_down >= self.cusum_threshold and (
            self._down_streak >= 3
            or (
                self._cycles_observed <= 8
                and self._down_streak >= 2
                and accepted == 0
                and self._cusum_down >= 1.10
            )
        ):
            self._cusum_down = 0.0
            self._cusum_up = 0.0
            self._down_streak = 0
            self._up_streak = 0
            self._phase_shifts_down += 1
            for idx in range(n_tested):
                self._accept_ema[idx] = _clamp(
                    0.20 * self._accept_ema[idx] + 0.80 * self._accept_fast[idx],
                    0.0,
                    1.0,
                )
            # Pull the rejected position and all deeper unreached positions down
            # to the observed low-acceptance regime so code -> prose adapts in <= 4 rounds.
            prefix_anchor = sum(self._accept_ema[:n_tested]) / float(max(1, n_tested))
            prefix_floor = max(0.15, min(prefix_anchor, actual_rate + 0.15))
            start_floor = min(accepted, self.max_depth)
            for idx in range(start_floor, self.max_depth):
                if self._accept_ema[idx] > prefix_floor:
                    self._accept_ema[idx] = 0.20 * self._accept_ema[idx] + 0.80 * prefix_floor
                    self._accept_fast[idx] = min(self._accept_fast[idx], self._accept_ema[idx])
            return "down"

        min_up_streak = 3 if attempted == 1 else 2
        if up_eligible and self._cusum_up >= self.cusum_up_threshold and self._up_streak >= min_up_streak:
            self._cusum_up = 0.0
            self._cusum_down = 0.0
            self._up_streak = 0
            self._down_streak = 0
            self._phase_shifts_up += 1
            for idx in range(n_tested):
                self._accept_ema[idx] = _clamp(
                    0.45 * self._accept_ema[idx] + 0.55 * self._accept_fast[idx],
                    0.0,
                    1.0,
                )
            # Refresh only the next candidate rungs optimistically so prose -> code
            # climbs within <= 4 rounds without inflating prose false alarms.
            next_up = self._next_wider_candidate(attempted)
            next_next = (
                self._next_wider_candidate(next_up) if next_up is not None else None
            )
            refresh_to = next_next if (attempted == 1 and next_next is not None) else (
                next_up if next_up is not None else self.max_depth
            )
            prefix_anchor = sum(self._accept_ema[:n_tested]) / float(max(1, n_tested))
            target_deep = min(self.optimistic_prior, max(prefix_anchor, 0.62))
            for idx in range(attempted, min(refresh_to, self.max_depth)):
                if self._accept_ema[idx] < target_deep:
                    self._accept_ema[idx] = 0.45 * self._accept_ema[idx] + 0.55 * target_deep
                    self._accept_fast[idx] = max(self._accept_fast[idx], self._accept_ema[idx])
            return "up"

        return None

    # ------------------------------------------------------------------
    # generate_mtpk adaptive_policy interface
    # ------------------------------------------------------------------

    def should_continue_after_draft(
        self,
        *,
        drafted_depth: int,
        max_depth: int,
        draft_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compatibility hook for per-step drafting loops (depth is already planned)."""
        del draft_metrics
        drafted = int(drafted_depth)
        loop_max = int(max_depth)
        if drafted >= loop_max:
            return {
                "continue": True,
                "action": "continue",
                "reason": "at_max",
                "drafted_depth": drafted,
                "planned_depth": self.current_depth,
            }
        target = min(self.current_depth, loop_max, self.max_depth)
        keep_going = drafted < target
        return {
            "continue": bool(keep_going),
            "action": "continue" if keep_going else "stop",
            "reason": "planned_depth" if keep_going else "reached_planned_depth",
            "drafted_depth": drafted,
            "planned_depth": target,
        }

    def observe(
        self,
        *,
        attempted_depth: int,
        accepted_depths: int,
        verify_time_s: float | None = None,
        draft_time_s: float | None = None,
        cycle_ms: float | None = None,
        kv_len: int | None = None,
    ) -> dict[str, Any]:
        """Update EMAs, ``T(d, kv_bucket)``, and ``current_depth`` from one finished round."""
        attempted = max(1, min(int(attempted_depth), self.max_depth))
        accepted = max(0, min(int(accepted_depths), attempted))
        previous_depth = self.current_depth

        if kv_len is not None:
            self._kv_bucket = kv_bucket_for_len(kv_len)
        bucket = self._kv_bucket

        # Snapshot pre-update expected accepted drafts for the phase-shift detector.
        expected_acc_before = self.expected_tokens(attempted) - 1.0

        # Record wall-clock cost into T(attempted, kv_bucket).
        draft_ms = None if draft_time_s is None else float(draft_time_s) * 1000.0
        verify_ms = None if verify_time_s is None else float(verify_time_s) * 1000.0
        observed_ms = self._record_cost(
            attempted,
            bucket,
            draft_ms=draft_ms,
            verify_ms=verify_ms,
            cycle_ms=cycle_ms,
        )
        if observed_ms is not None:
            self.lookup_gate.observe_mtp(accepted_depths=accepted, round_ms=observed_ms)

        # Conditional per-position acceptance EMAs: ONLY positions actually tested
        # (0 .. min(attempted - 1, accepted)) are updated.
        n_tested = min(attempted, accepted + 1)
        for idx in range(attempted):
            self._attempt_counts[idx] += 1
            if idx >= n_tested:
                continue
            self._tested_counts[idx] += 1
            self._last_tested_round[idx] = self._cycles_observed
            outcome = 1.0 if idx < accepted else 0.0
            self._accept_ema[idx] = (
                (1.0 - self.beta) * self._accept_ema[idx] + self.beta * outcome
            )
            self._accept_fast[idx] = (
                (1.0 - _FAST_BETA) * self._accept_fast[idx] + _FAST_BETA * outcome
            )
        # Keep the internal fast tracker (never the canonical conditional accept_ema)
        # from holding stale high values on unreached positions during rejection runs.
        if accepted == 0:
            fast_cap = self._accept_fast[0]
            for idx in range(1, self.max_depth):
                if self._accept_fast[idx] > fast_cap:
                    self._accept_fast[idx] = (
                        0.75 * self._accept_fast[idx] + 0.25 * fast_cap
                    )

        self._cycles_observed += 1

        phase_shift = self._update_phase_shift(
            attempted=attempted,
            accepted=accepted,
            expected_acc_before=expected_acc_before,
        )

        # If this width just recorded a provisional compile-spike cap on its first
        # call, re-confirm its steady-state latency on the next round immediately.
        attempted_entry = self._costs.get((attempted, bucket))
        if (
            phase_shift != "down"
            and attempted_entry is not None
            and attempted_entry.unconfirmed_spike
        ):
            next_depth = attempted
            reason = "reconfirm_cost"
        elif phase_shift == "up":
            self._last_probe_round = self._cycles_observed
            next_up = self._next_wider_candidate(attempted)
            if attempted == 1 and next_up is not None and self._accept_ema[0] >= 0.72:
                # From d=1 on confirmed high-acceptance shift, step up to d=3 if present
                # so prose -> code climbs to d>=5 within 4 rounds.
                next_next = self._next_wider_candidate(next_up)
                next_depth = next_next if next_next is not None else next_up
                reason = "phase_shift_up_probe"
            elif next_up is not None:
                next_depth = next_up
                reason = "phase_shift_up_probe"
            else:
                next_depth, reason = self.select_depth(
                    kv_len=kv_len,
                    allow_probe=False,
                    last_attempted=attempted,
                    last_accepted=accepted,
                )
                reason = f"phase_shift_up:{reason}"
        elif phase_shift == "down":
            self._last_probe_round = self._cycles_observed
            next_depth, reason = self.select_depth(
                kv_len=kv_len,
                allow_probe=False,
            )
            reason = f"phase_shift_down:{reason}"
        else:
            next_depth, reason = self.select_depth(
                kv_len=kv_len,
                allow_probe=True,
                last_attempted=attempted,
                last_accepted=accepted,
            )

        self.current_depth = next_depth
        self._last_reason = reason

        return {
            "kind": "adaptive_ev_depth",
            "acceptance_definition": "conditional_on_previous_positions",
            "previous_depth": previous_depth,
            "attempted_depth": attempted,
            "accepted_depths": accepted,
            "next_depth": self.current_depth,
            "verify_rows": self.current_depth + 1,
            "kv_bucket": bucket,
            "kv_bucket_label": kv_bucket_label(bucket),
            "reason": reason,
            "phase_shift": phase_shift,
            "accept_ema": [round(v, 5) for v in self._accept_ema],
            "expected_tokens": round(self.expected_tokens(self.current_depth), 4),
            "expected_ms": round(self.estimated_round_ms(self.current_depth, bucket), 4),
            "expected_tok_per_ms": round(
                self.expected_tok_per_ms(self.current_depth, bucket), 5
            ),
            "cycles_observed": self._cycles_observed,
            "attempt_counts": list(self._attempt_counts),
            "tested_counts": list(self._tested_counts),
        }

    # ------------------------------------------------------------------
    # Unified round planner (MTP + escalated 4-gram lookup) & seed commit
    # ------------------------------------------------------------------

    def plan_round(
        self,
        *,
        kv_len: int | None = None,
        lookup_available: int = 0,
        remaining_tokens: int | None = None,
        row_stable_max_rows: int | None = None,
    ) -> RoundPlan:
        """Return the next round's plan, choosing between escalated lookup and EV MTP."""
        if kv_len is not None:
            new_bucket = kv_bucket_for_len(kv_len)
            if new_bucket != self._kv_bucket:
                self._kv_bucket = new_bucket
                self.current_depth, self._last_reason = self.select_depth(
                    kv_len=kv_len, allow_probe=False
                )
        bucket = self._kv_bucket

        if lookup_available > 0 and self.lookup_gate.should_prefer_lookup():
            block_k = self.lookup_gate.plan_block_k(
                available_len=lookup_available,
                remaining_tokens=remaining_tokens,
                row_stable_max_rows=row_stable_max_rows,
            )
            if block_k > 0:
                verify_rows = block_k + 1
                exp_ms = self.cost_prior.verify_ms(verify_rows, bucket)
                exp_tok = 1.0 + block_k * self.lookup_gate.accept_ratio_ema
                rate = (
                    self.lookup_gate.lookup_tok_per_ms
                    if self.lookup_gate.lookup_tok_per_ms is not None
                    else exp_tok / max(exp_ms, 1e-6)
                )
                return RoundPlan(
                    source="lookup",
                    depth=block_k,
                    verify_rows=verify_rows,
                    kv_bucket=bucket,
                    reason=(
                        "lookup_escalated"
                        if self.lookup_gate.is_escalated
                        else "lookup_base"
                    ),
                    expected_tokens=exp_tok,
                    expected_ms=exp_ms,
                    expected_tok_per_ms=rate,
                )

        depth = self.current_depth
        if row_stable_max_rows is not None:
            max_d = max(1, int(row_stable_max_rows) - 1)
            allowed = [d for d in self.candidate_depths if d <= max_d]
            if allowed and depth > max_d:
                depth = allowed[-1]
        if remaining_tokens is not None and remaining_tokens > 0:
            depth = min(depth, int(remaining_tokens))
        depth = max(1, depth)
        exp_tok = self.expected_tokens(depth)
        exp_ms = self.estimated_round_ms(depth, bucket)
        return RoundPlan(
            source="mtp",
            depth=depth,
            verify_rows=depth + 1,
            kv_bucket=bucket,
            reason=self._last_reason,
            expected_tokens=exp_tok,
            expected_ms=exp_ms,
            expected_tok_per_ms=exp_tok / max(exp_ms, 1e-6),
        )

    def commit_to_seed_cache(
        self,
        seed_cache: ProcessEVSeedCache | None = None,
        *,
        merge_alpha: float = 0.35,
    ) -> EVSeedSnapshot | None:
        """Persist learned EMAs and ``T(d, kv_bucket)`` to the process EV seed cache."""
        cache = self._seed_cache if seed_cache is None else seed_cache
        if cache is None or self.model_id is None:
            return None
        if self._cycles_observed < self.min_rounds_to_commit:
            return None
        return cache.put(
            self.model_id,
            self.sampler_kind,
            accept_ema=self._accept_ema,
            tested_counts=self._tested_counts,
            cost_table=self._costs,
            recommended_depth=self.current_depth,
            merge_alpha=merge_alpha,
        )

    def cost_table_snapshot(self) -> dict[str, dict[str, float | int]]:
        """Return measured ``T(d, kv_bucket)`` cells in JSON-friendly form."""
        out: dict[str, dict[str, float | int]] = {}
        for (d, b), entry in sorted(self._costs.items()):
            out[f"d{d}_b{b}_{kv_bucket_label(b)}"] = {
                "depth": d,
                "verify_rows": d + 1,
                "kv_bucket": b,
                "draft_ms": round(entry.draft_ms, 4),
                "verify_ms": round(entry.verify_ms, 4),
                "total_ms": round(entry.total_ms, 4),
                "samples": entry.samples,
            }
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "kind": "adaptive_ev_depth",
            "chip_generation": self.chip_generation,
            "candidate_depths": list(self.candidate_depths),
            "current_depth": self.current_depth,
            "kv_bucket": self._kv_bucket,
            "kv_bucket_label": kv_bucket_label(self._kv_bucket),
            "seeded_from_cache": self.seeded_from_cache,
            "cycles_observed": self._cycles_observed,
            "accept_ema": [round(v, 5) for v in self._accept_ema],
            "attempt_counts": list(self._attempt_counts),
            "tested_counts": list(self._tested_counts),
            "width_probes": self._width_probes,
            "phase_shifts_up": self._phase_shifts_up,
            "phase_shifts_down": self._phase_shifts_down,
            "last_reason": self._last_reason,
            "cost_table": self.cost_table_snapshot(),
            "lookup_gate": self.lookup_gate.stats(),
        }


__all__ = [
    "ADAPTIVE_EV_DEPTH_ENV",
    "CANDIDATE_DEPTHS_ENV",
    "CostEntry",
    "DEFAULT_BETA",
    "DEFAULT_CANDIDATE_DEPTHS",
    "DEFAULT_COST_BETA",
    "DEFAULT_LOOKUP_BASE_BLOCK_K",
    "DEFAULT_LOOKUP_ESCALATED_BLOCK_K",
    "DEFAULT_OPTIMISTIC_PRIOR",
    "EVSeedSnapshot",
    "HARDWARE_COST_PRIORS",
    "HC_VERIFY_READ_MAX_ROWS",
    "HardwareCostPrior",
    "KV_BUCKET_BOUNDS",
    "KV_BUCKET_LABELS",
    "KV_BUCKET_REP_K",
    "LOOKUP_ESCALATION_ENV",
    "LookupEscalationGate",
    "MAX_VALID_ROUND_MS",
    "MOE_GROUPED_VERIFY_MAX_ROWS",
    "ProcessEVSeedCache",
    "RoundPlan",
    "AdaptiveEVDepthController",
    "adaptive_ev_depth_enabled",
    "detect_hardware_generation",
    "get_process_ev_seed_cache",
    "hardware_cost_prior",
    "kv_bucket_for_len",
    "kv_bucket_label",
    "lookup_escalation_enabled",
    "parse_candidate_depths",
    "reset_process_ev_seed_cache",
    "sampler_kind_key",
]
