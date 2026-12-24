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
#: Rows a group checks in one drafted round. Sixteen rows are the widest the expert step reads
#: at the low price: 24 cost 1.3 times as much with 4-bit experts and twice as much with 8-bit ones.
GROUP_CHECK_ROWS: int = 16
#: Streams from which a group writes plainly: a draft each no longer fits those rows.
PLAIN_FROM_STREAMS: int = GROUP_CHECK_ROWS // 2 + 1
#: A depth no group has tried yet is judged by these: milliseconds of a check, of each row in it and of each draft
#: a stream, and how often the first, second and third draft are kept (Qwen4-35B-A3B Bare-Speed, M5 Max, 23 December).
CHECK_MS, ROW_MS, DRAFT_MS = 17.5, 1.1, 1.75
KEPT: tuple[float, ...] = (0.84, 0.71, 0.62)
PRIOR_TRIALS: int = 8
MAX_POOLED_TRIALS: int = 128
_MAX_TRACKED_COHORTS: int = 256
PARK_RATIO_THRESHOLD: float = 0.95
PARK_MIN_STEPS: int = 128
PARK_MAX_STEPS: int = 4096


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
    if b <= 24:
        return 24
    if b <= 32:
        return 32
    if b <= 48:
        return 48
    return 64


@dataclass
class ParkEntry:
    """Cross-cohort MTP park state for one ``(model_id, bucket)``."""

    model_id: str
    bucket: int
    parked_at_batch: int
    remaining_steps: int
    park_duration: int
    mtp_tok_s: float
    ar_tok_s: float
    park_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "bucket": self.bucket,
            "parked_at_batch": self.parked_at_batch,
            "remaining_steps": self.remaining_steps,
            "park_duration": self.park_duration,
            "mtp_tok_s": round(self.mtp_tok_s, 4),
            "ar_tok_s": round(self.ar_tok_s, 4),
            "park_count": self.park_count,
        }


class ParkMemory:
    """Cross-cohort MTP-to-AR park memory keyed by ``(model_id, bucket)``.

    Parks speculative MTP to ``depth=0`` (native AR) whenever measured
    ``mtp_tok_s < 0.95 * ar_tok_s``, with exponential cooldown
    (``128..4096`` steps). Any larger batch ``B >= k`` inherits the park
    immediately without paying cold speculative probe rounds.
    """

    def __init__(
        self,
        *,
        ratio_threshold: float = PARK_RATIO_THRESHOLD,
        min_steps: int = PARK_MIN_STEPS,
        max_steps: int = PARK_MAX_STEPS,
    ) -> None:
        self.ratio_threshold = float(ratio_threshold)
        self.min_steps = max(1, int(min_steps))
        self.max_steps = max(self.min_steps, int(max_steps))
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, int], ParkEntry] = {}

    def record_comparison(
        self,
        model_id: str,
        batch_size: int,
        *,
        mtp_tok_s: float,
        ar_tok_s: float,
    ) -> bool:
        """Compare measured MTP vs AR tok/s; park if ``mtp_tok_s < 0.95 * ar_tok_s``."""
        mid = str(model_id)
        b = max(1, int(batch_size))
        bucket = cohort_size_bucket(b)
        mtp = float(mtp_tok_s)
        ar = float(ar_tok_s)
        if not (math.isfinite(mtp) and math.isfinite(ar) and mtp > 0.0 and ar > 0.0):
            return False
        key = (mid, bucket)
        with self._lock:
            if mtp < self.ratio_threshold * ar:
                prev = self._entries.get(key)
                if prev is None:
                    dur = self.min_steps
                    count = 1
                    parked_b = b
                else:
                    dur = min(self.max_steps, prev.park_duration * 2)
                    count = prev.park_count + 1
                    parked_b = min(prev.parked_at_batch, b)
                self._entries[key] = ParkEntry(
                    model_id=mid,
                    bucket=bucket,
                    parked_at_batch=parked_b,
                    remaining_steps=dur,
                    park_duration=dur,
                    mtp_tok_s=mtp,
                    ar_tok_s=ar,
                    park_count=count,
                )
                return True
            if mtp >= ar:
                self._entries.pop(key, None)
            return False

    def park(
        self,
        model_id: str,
        batch_size: int,
        *,
        steps: int | None = None,
        mtp_tok_s: float = 0.0,
        ar_tok_s: float = 0.0,
    ) -> ParkEntry:
        """Explicitly park ``(model_id, bucket)`` at ``batch_size``."""
        mid = str(model_id)
        b = max(1, int(batch_size))
        bucket = cohort_size_bucket(b)
        dur = self.min_steps if steps is None else max(1, min(self.max_steps, int(steps)))
        key = (mid, bucket)
        with self._lock:
            prev = self._entries.get(key)
            parked_b = b if prev is None else min(prev.parked_at_batch, b)
            entry = ParkEntry(
                model_id=mid,
                bucket=bucket,
                parked_at_batch=parked_b,
                remaining_steps=dur,
                park_duration=dur,
                mtp_tok_s=float(mtp_tok_s),
                ar_tok_s=float(ar_tok_s),
                park_count=1 if prev is None else prev.park_count + 1,
            )
            self._entries[key] = entry
            return entry

    def is_parked(self, model_id: str, batch_size: int) -> bool:
        """True if ``model_id`` is parked at this batch size or any smaller ``k <= B``."""
        mid = str(model_id)
        b = max(1, int(batch_size))
        with self._lock:
            for (entry_mid, _bucket), entry in self._entries.items():
                if (
                    entry_mid == mid
                    and entry.remaining_steps > 0
                    and entry.parked_at_batch <= b
                ):
                    return True
            return False

    def tick(self, model_id: str, batch_size: int) -> None:
        """Advance one AR step against the active park entry for ``(model_id, batch_size)``."""
        mid = str(model_id)
        b = max(1, int(batch_size))
        bucket = cohort_size_bucket(b)
        with self._lock:
            direct = self._entries.get((mid, bucket))
            if direct is not None and direct.remaining_steps > 0 and direct.parked_at_batch <= b:
                direct.remaining_steps -= 1
                return
            # Inherited park from a smaller bucket: decrement the closest parked k <= B.
            best_entry: ParkEntry | None = None
            for (entry_mid, _eb), entry in self._entries.items():
                if (
                    entry_mid == mid
                    and entry.remaining_steps > 0
                    and entry.parked_at_batch <= b
                ):
                    if best_entry is None or entry.parked_at_batch > best_entry.parked_at_batch:
                        best_entry = entry
            if best_entry is not None:
                best_entry.remaining_steps -= 1

    def clear(self, model_id: str | None = None, bucket: int | None = None) -> None:
        with self._lock:
            if model_id is None and bucket is None:
                self._entries.clear()
                return
            dead = [
                k
                for k in self._entries
                if (model_id is None or k[0] == str(model_id))
                and (bucket is None or k[1] == int(bucket))
            ]
            for k in dead:
                self._entries.pop(k, None)

    def snapshot(self) -> dict[tuple[str, int], dict[str, Any]]:
        with self._lock:
            return {k: v.to_dict() for k, v in sorted(self._entries.items())}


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


def most_drafts(streams: int) -> int:
    """Drafts each stream may carry so that the group's check stays inside ``GROUP_CHECK_ROWS``."""

    return min(SUPPORTED_DEPTHS[-1], max(1, GROUP_CHECK_ROWS // int(streams) - 1))


def expected_round(depth: int, streams: int, keep: float = 1.0) -> tuple[float, float]:
    """Tokens a stream and milliseconds of a round with ``depth`` drafts each; ``keep`` scales how often one is kept."""

    tokens = chance = 1.0
    for rate in KEPT[:depth]:
        chance *= min(1.0, keep * rate)
        tokens += chance
    return tokens, CHECK_MS + ROW_MS * streams * (1 + depth) + DRAFT_MS * depth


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
        model_id: str = "default",
        park_memory: ParkMemory | None = None,
        ar_cutoff_batch: int | None = None,
    ) -> None:
        self.prior_trials = max(0, int(prior_trials))
        self.max_pooled_trials = max(1, int(max_pooled_trials))
        self.explore_weight = max(0.0, float(explore_weight))
        self.model_id = str(model_id)
        self.park_memory = park_memory if park_memory is not None else ParkMemory()
        self.ar_cutoff_batch = int(ar_cutoff_batch) if ar_cutoff_batch is not None else None
        self._lock = threading.RLock()
        self._pooled: dict[int, dict[int, DepthStats]] = {}
        self._pooled_by_mode: dict[tuple[int, str], dict[int, DepthStats]] = {}
        self._cohorts: OrderedDict[tuple[int, str | None, Any], dict[int, DepthStats]] = OrderedDict()
        self._mtp_fresh_since_park_check: set[tuple[str, int, str | None]] = set()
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

    def prefers_ar(
        self,
        batch_size: int,
        *,
        cohort_key: Any | None = None,
        mode_key: str | None = None,
        model_id: str | None = None,
        ar_cutoff_batch: int | None = None,
    ) -> bool:
        """Read-only peek: True when the planner prefers ``depth=0`` AR for ``batch_size``."""
        b = int(batch_size)
        if b < 5:
            return False
        eff_model = self.model_id if model_id is None else str(model_id)
        eff_cutoff = self.ar_cutoff_batch if ar_cutoff_batch is None else int(ar_cutoff_batch)
        bucket = cohort_size_bucket(b)
        with self._lock:
            if self.park_memory.is_parked(eff_model, b):
                return True
            table = self._cohort_table_locked(bucket, cohort_key, mode_key=mode_key)
            if eff_cutoff is not None and b >= eff_cutoff:
                if table[0].trials < 1.0 or all(table[k].trials < 1.0 for k in (1, 2, 3)):
                    return True
                best_mtp = max(
                    (table[k].tokens_per_second for k in (1, 2, 3) if table[k].trials >= 1.0),
                    default=0.0,
                )
                return table[0].tokens_per_second >= best_mtp
            if table[0].trials >= 1.0 and all(table[k].trials >= 1.0 for k in (1, 2, 3)):
                best_mtp = max(table[k].tokens_per_second for k in (1, 2, 3))
                return table[0].tokens_per_second > best_mtp
            return False

    def choose_depth(
        self,
        batch_size: int,
        max_depth: int = 3,
        *,
        cohort_key: Any | None = None,
        mode_key: str | None = None,
        min_depth: int = 0,
        model_id: str | None = None,
        ar_cutoff_batch: int | None = None,
    ) -> int:
        """Select the highest-expected-tok/s depth ``K in floor..min(3, max_depth)``."""

        cap = min(max(0, int(max_depth)), SUPPORTED_DEPTHS[-1])
        if cap <= 0:
            return 0
        floor = min(max(0, int(min_depth)), cap)
        b = int(batch_size)
        bucket = cohort_size_bucket(b)
        candidates = tuple(range(floor, cap + 1))
        eff_model = self.model_id if model_id is None else str(model_id)
        eff_cutoff = self.ar_cutoff_batch if ar_cutoff_batch is None else int(ar_cutoff_batch)

        with self._lock:
            table = self._cohort_table_locked(bucket, cohort_key, mode_key=mode_key)
            if floor == 0:
                if self.park_memory.is_parked(eff_model, b):
                    self.park_memory.tick(eff_model, b)
                    return 0
                if eff_cutoff is not None and b >= eff_cutoff:
                    if table[0].trials < 1.0 or all(
                        table[k].trials < 1.0 for k in candidates if k >= 1
                    ):
                        return 0
            speed, trials = self._speeds(table, candidates, b)
            log_total = math.log(max(sum(trials.values()), 1.0) + 1.0)
            best_tps = max(speed.values())
            if best_tps <= 0.0:
                return cap

            chosen = cap
            best_score = -1.0
            for k in reversed(candidates):
                score = speed[k] + self.explore_weight * best_tps * math.sqrt(log_total / max(trials[k], 1.0))
                if score > best_score:
                    best_score = score
                    chosen = k
            return chosen

    def _speeds(self, table: dict[int, DepthStats], candidates: Sequence[int], streams: int) -> tuple[dict, dict]:
        """Tokens a second and trials of every depth.

        One that has not run yet is not tried out, since a new depth is recorded while every stream waits.
        It is worked out from the depth with the most rounds: the same drafts kept, the same pace of this Mac.
        Until that one has run a few times nobody moves: a first draft refused is luck, not a reason.
        """

        keep, pace, enough = 1.0, 1.0, max(1, self.prior_trials)
        known = max(candidates, key=lambda k: table[k].trials if k else 0.0)
        if known and (st := table[known]).trials >= enough:
            got = st.slot_emitted / st.trials
            keep = next((f / 10 for f in range(16, 0, -1) if expected_round(known, streams, f / 10)[0] <= got), 0.0)
            pace = st.wall_ms / st.trials / expected_round(known, streams)[1]
        speed, trials = {}, {}
        for k in candidates:
            speed[k], trials[k] = table[k].tokens_per_second, table[k].trials
            if trials[k] < enough:
                tokens, ms = expected_round(k, streams, keep)
                speed[k], trials[k] = 1000.0 * tokens / (ms * pace), float(self.prior_trials)
        return speed, trials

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
        model_id: str | None = None,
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
        eff_model = self.model_id if model_id is None else str(model_id)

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
            fresh_key = (eff_model, bucket, norm_mode)
            if k > 0:
                self._mtp_fresh_since_park_check.add(fresh_key)
            ar_tps = pooled[0].tokens_per_second
            if pooled[0].trials >= 1.0 and ar_tps > 0.0:
                tried_mtp = [
                    pooled[d].tokens_per_second
                    for d in (1, 2, 3)
                    if pooled[d].trials >= 1.0 and pooled[d].tokens_per_second > 0.0
                ]
                # Require fresh positive-depth MTP evidence to set or renew a park:
                # pure AR ticks while parked strictly decrement remaining_steps.
                can_compare = (k > 0) or (
                    fresh_key in self._mtp_fresh_since_park_check
                    and not self.park_memory.is_parked(eff_model, b)
                )
                if tried_mtp and can_compare:
                    best_mtp = max(tried_mtp)
                    if best_mtp < self.park_memory.ratio_threshold * ar_tps or best_mtp >= ar_tps:
                        self.park_memory.record_comparison(
                            eff_model, b, mtp_tok_s=best_mtp, ar_tok_s=ar_tps
                        )
                        self._mtp_fresh_since_park_check.discard(fresh_key)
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
                "model_id": self.model_id,
                "ar_cutoff_batch": self.ar_cutoff_batch,
                "prior_trials": self.prior_trials,
                "priced_observations": self.priced_observations,
                "excluded_first_ticks": self.excluded_first_ticks,
                "tracked_cohorts": len(self._cohorts),
                "parked": {
                    f"{mid}:{bkt}": entry
                    for (mid, bkt), entry in self.park_memory.snapshot().items()
                },
                "pooled": {
                    bucket: {k: st.to_dict() for k, st in table.items()}
                    for bucket, table in sorted(self._pooled.items())
                },
            }


__all__ = [
    "DepthStats",
    "GROUP_CHECK_ROWS",
    "most_drafts",
    "MAX_POOLED_TRIALS",
    "MtpGroupPlanner",
    "PARK_MAX_STEPS",
    "PARK_MIN_STEPS",
    "PARK_RATIO_THRESHOLD",
    "PLAIN_FROM_STREAMS",
    "PRIOR_TRIALS",
    "ParkEntry",
    "ParkMemory",
    "SUPPORTED_DEPTHS",
    "cohort_size_bucket",
]
