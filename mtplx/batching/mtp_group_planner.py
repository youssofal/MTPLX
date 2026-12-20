# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-level pooled adaptive MTP draft-depth planner for concurrent cohorts.

Tracks measured ``(drafted, accepted, wall_ms)`` per draft depth
``K in {0, 1, 2, 3}`` and cohort-size bucket (``1, 2, 4, 8, 16``), where
``K = 0`` represents plain batched AR decode (1 token/step) and ``K >= 1``
represents batched MTP speculative verify with ``K`` draft tokens per slot.

Design invariants:
* New cohorts inherit the model's pooled prior for their size bucket, capped
  at ``PRIOR_TRIALS = 8`` trials per depth so cold starts immediately select
  the historically fastest depth while request-local observations take over
  within a handful of steps when workload acceptance shifts.
* First-decode ticks (``completion_tokens == 0``) are excluded from wall-time
  pricing so lazy Metal prefill tails or pipeline compilation never bias
  depth selection.
* Pure stdlib + ``threading.RLock``; zero GPU work and zero per-request bloat.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import threading
from typing import Any

SUPPORTED_DEPTHS: tuple[int, ...] = (0, 1, 2, 3)
PRIOR_TRIALS: int = 8
MAX_POOLED_TRIALS: int = 128
_MAX_TRACKED_COHORTS: int = 256


def cohort_size_bucket(batch_size: int) -> int:
    """Map an active concurrent batch size ``B`` to its throughput bucket."""

    b = int(batch_size)
    if b <= 1:
        return 1
    if b <= 2:
        return 2
    if b <= 4:
        return 4
    if b <= 8:
        return 8
    if b <= 16:
        return 16
    return 24


@dataclass
class DepthStats:
    """Observed throughput and acceptance statistics for one ``(bucket, K)``."""

    trials: float = 0.0
    drafted: float = 0.0
    accepted: float = 0.0
    slot_emitted: float = 0.0
    wall_ms: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        """Mean per-slot tokens/sec across priced ticks."""

        if self.trials <= 0.0 or self.wall_ms <= 0.0:
            return 0.0
        return (self.slot_emitted / self.wall_ms) * 1000.0

    @property
    def acceptance_rate(self) -> float:
        if self.drafted <= 0.0:
            return 0.0
        return self.accepted / self.drafted

    def copy(self) -> "DepthStats":
        return DepthStats(
            trials=self.trials,
            drafted=self.drafted,
            accepted=self.accepted,
            slot_emitted=self.slot_emitted,
            wall_ms=self.wall_ms,
        )

    def scaled_to(self, max_trials: float) -> "DepthStats":
        """Return a copy with effective trial count capped at ``max_trials``."""

        cap = float(max_trials)
        if cap <= 0.0 or self.trials <= 0.0:
            return DepthStats()
        if self.trials <= cap:
            return self.copy()
        ratio = cap / self.trials
        return DepthStats(
            trials=cap,
            drafted=self.drafted * ratio,
            accepted=self.accepted * ratio,
            slot_emitted=self.slot_emitted * ratio,
            wall_ms=self.wall_ms * ratio,
        )

    def add(
        self,
        *,
        drafted: float,
        accepted: float,
        slot_emitted: float,
        wall_ms: float,
        max_trials: float | None = None,
    ) -> None:
        self.trials += 1.0
        self.drafted += float(drafted)
        self.accepted += float(accepted)
        self.slot_emitted += float(slot_emitted)
        self.wall_ms += float(wall_ms)
        if max_trials is not None and self.trials > float(max_trials):
            ratio = float(max_trials) / self.trials
            self.trials = float(max_trials)
            self.drafted *= ratio
            self.accepted *= ratio
            self.slot_emitted *= ratio
            self.wall_ms *= ratio

    def to_dict(self) -> dict[str, float]:
        return {
            "trials": round(self.trials, 4),
            "drafted": round(self.drafted, 4),
            "accepted": round(self.accepted, 4),
            "slot_emitted": round(self.slot_emitted, 4),
            "wall_ms": round(self.wall_ms, 4),
            "tokens_per_second": round(self.tokens_per_second, 4),
            "acceptance_rate": round(self.acceptance_rate, 4),
        }


def _min_completion_tokens(completion_tokens: int | Sequence[int]) -> int:
    if isinstance(completion_tokens, (int, float)):
        return int(completion_tokens)
    vals = [int(v) for v in completion_tokens]
    if not vals:
        return 0
    return min(vals)


class MtpGroupPlanner:
    """Adaptive model-level pooled MTP depth planner for concurrent batches."""

    def __init__(
        self,
        *,
        prior_trials: int = PRIOR_TRIALS,
        max_pooled_trials: int = MAX_POOLED_TRIALS,
        explore_weight: float = 0.03,
    ) -> None:
        self.prior_trials = max(0, int(prior_trials))
        self.max_pooled_trials = max(1, int(max_pooled_trials))
        self.explore_weight = max(0.0, float(explore_weight))
        self._lock = threading.RLock()
        self._pooled: dict[int, dict[int, DepthStats]] = {}
        self._pooled_by_mode: dict[tuple[int, str], dict[int, DepthStats]] = {}
        self._cohorts: OrderedDict[tuple[int, str | None, Any], dict[int, DepthStats]] = OrderedDict()
        self.priced_observations: int = 0
        self.excluded_first_ticks: int = 0

    def _pooled_bucket_locked(
        self, bucket: int, mode_key: str | None = None
    ) -> dict[int, DepthStats]:
        if mode_key is None:
            table = self._pooled.get(bucket)
            if table is None:
                table = {k: DepthStats() for k in SUPPORTED_DEPTHS}
                self._pooled[bucket] = table
            return table
        mkey = (bucket, str(mode_key))
        table = self._pooled_by_mode.get(mkey)
        if table is None:
            table = {k: DepthStats() for k in SUPPORTED_DEPTHS}
            self._pooled_by_mode[mkey] = table
        return table

    def _cohort_table_locked(
        self,
        bucket: int,
        cohort_key: Any | None,
        *,
        mode_key: str | None = None,
    ) -> dict[int, DepthStats]:
        if cohort_key is None:
            return self._pooled_bucket_locked(bucket, mode_key=mode_key)
        norm_mode = None if mode_key is None else str(mode_key)
        key = (bucket, norm_mode, cohort_key)
        table = self._cohorts.get(key)
        if table is not None:
            self._cohorts.move_to_end(key)
            return table
        pooled = self._pooled_bucket_locked(bucket, mode_key=norm_mode)
        table = {
            k: pooled[k].scaled_to(self.prior_trials) for k in SUPPORTED_DEPTHS
        }
        self._cohorts[key] = table
        while len(self._cohorts) > _MAX_TRACKED_COHORTS:
            self._cohorts.popitem(last=False)
        return table

    def choose_depth(
        self,
        batch_size: int,
        max_depth: int = 3,
        *,
        cohort_key: Any | None = None,
        mode_key: str | None = None,
        min_depth: int = 0,
        skip_lower_probe_accept: float | None = None,
    ) -> int:
        """Select the highest-expected-tok/s depth ``K in floor..min(3, max_depth)``."""

        cap = min(max(0, int(max_depth)), SUPPORTED_DEPTHS[-1])
        if cap <= 0:
            return 0
        floor = min(max(0, int(min_depth)), cap)
        bucket = cohort_size_bucket(batch_size)
        candidates = tuple(range(floor, cap + 1))

        with self._lock:
            table = self._cohort_table_locked(bucket, cohort_key, mode_key=mode_key)
            # When requested (e.g. greedy B=2/4), skip cold-compile probes down to
            # K=0 AR / shallow depths once K=cap already demonstrates strong acceptance.
            if (
                skip_lower_probe_accept is not None
                and table[cap].trials >= 1.0
                and table[cap].acceptance_rate >= float(skip_lower_probe_accept)
            ):
                tried = tuple(k for k in candidates if table[k].trials >= 1.0)
                if tried:
                    candidates = tried
            # Probe untried depths highest-first (K = cap, ..., 1, 0) so cold
            # cohorts immediately realize speculative speedup while gathering
            # clean per-depth wall-time measurements.
            for k in reversed(candidates):
                if table[k].trials < 1.0:
                    return k

            total_trials = sum(table[k].trials for k in candidates)
            log_total = math.log(max(total_trials, 1.0) + 1.0)
            best_tps = max(table[k].tokens_per_second for k in candidates)
            if best_tps <= 0.0:
                return cap

            chosen = cap
            best_score = -1.0
            for k in reversed(candidates):
                st = table[k]
                tps = st.tokens_per_second
                bonus = (
                    self.explore_weight
                    * best_tps
                    * math.sqrt(log_total / max(st.trials, 1.0))
                )
                score = tps + bonus
                if score > best_score:
                    best_score = score
                    chosen = k
            return chosen

    def observe(
        self,
        depth: int,
        *,
        batch_size: int,
        drafted: int,
        accepted: int,
        wall_ms: float,
        completion_tokens: int | Sequence[int],
        cohort_key: Any | None = None,
        mode_key: str | None = None,
    ) -> bool:
        """Record one decode tick's observed ``(drafted, accepted, wall_ms)``.

        Returns ``False`` when the tick is excluded (first-decode tick with
        ``completion_tokens == 0``, invalid depth, or non-positive ``wall_ms``).
        """

        k = int(depth)
        b = int(batch_size)
        if k not in SUPPORTED_DEPTHS or b <= 0:
            return False

        min_comp = _min_completion_tokens(completion_tokens)
        if min_comp <= 0:
            with self._lock:
                self.excluded_first_ticks += 1
            return False

        w_ms = float(wall_ms)
        if not math.isfinite(w_ms) or w_ms <= 0.0:
            return False

        drafted_f = float(max(0, int(drafted)))
        accepted_f = float(max(0, int(accepted)))
        # Per-slot tokens decided by this step: 1 target/bonus token + accepted drafts / B.
        slot_emitted = 1.0 + (accepted_f / float(b))
        bucket = cohort_size_bucket(b)
        norm_mode = None if mode_key is None else str(mode_key)

        with self._lock:
            pooled = self._pooled_bucket_locked(bucket, mode_key=norm_mode)
            pooled[k].add(
                drafted=drafted_f,
                accepted=accepted_f,
                slot_emitted=slot_emitted,
                wall_ms=w_ms,
                max_trials=self.max_pooled_trials,
            )
            if cohort_key is not None:
                cohort_table = self._cohort_table_locked(
                    bucket, cohort_key, mode_key=norm_mode
                )
                cohort_table[k].add(
                    drafted=drafted_f,
                    accepted=accepted_f,
                    slot_emitted=slot_emitted,
                    wall_ms=w_ms,
                )
            self.priced_observations += 1
        return True

    def release_cohort(self, cohort_key: Any) -> None:
        with self._lock:
            dead = [key for key in self._cohorts if key[2] == cohort_key]
            for key in dead:
                self._cohorts.pop(key, None)

    def pooled_stats(
        self, batch_size: int, *, mode_key: str | None = None
    ) -> dict[int, dict[str, float]]:
        bucket = cohort_size_bucket(batch_size)
        with self._lock:
            table = self._pooled_bucket_locked(bucket, mode_key=mode_key)
            return {k: table[k].to_dict() for k in SUPPORTED_DEPTHS}

    def cohort_stats(
        self, batch_size: int, cohort_key: Any, *, mode_key: str | None = None
    ) -> dict[int, dict[str, float]]:
        bucket = cohort_size_bucket(batch_size)
        with self._lock:
            table = self._cohort_table_locked(bucket, cohort_key, mode_key=mode_key)
            return {k: table[k].to_dict() for k in SUPPORTED_DEPTHS}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "prior_trials": self.prior_trials,
                "priced_observations": self.priced_observations,
                "excluded_first_ticks": self.excluded_first_ticks,
                "tracked_cohorts": len(self._cohorts),
                "pooled": {
                    bucket: {k: st.to_dict() for k, st in table.items()}
                    for bucket, table in sorted(self._pooled.items())
                },
            }


__all__ = [
    "DepthStats",
    "MAX_POOLED_TRIALS",
    "MtpGroupPlanner",
    "PRIOR_TRIALS",
    "SUPPORTED_DEPTHS",
    "cohort_size_bucket",
]
