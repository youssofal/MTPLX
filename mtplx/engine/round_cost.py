"""Spike-filtered, KV-bucketed round-cost tracker for speculative decode.

Clean-room telemetry and depth-recommendation primitive designed for
zero-container-allocation hot-path recording:

- Partitions observations into five power-of-2 KV-length buckets:
  ``<2K``, ``2K-8K``, ``8K-32K``, ``32K-128K``, ``128K+``.
- Uses pre-allocated fixed-size ring buffers and in-place scratch sorting for
  rolling trimmed-median / MAD outlier rejection, isolating OS, GC, and
  transient thermal latency spikes without blocking genuine regime shifts.
- Estimates per-depth ``ms_per_round``, ``tokens_per_round``,
  ``ms_per_accepted_token``, and ``accepted_tokens_per_second``, and exposes
  an inspectable ``recommend_depth`` primitive without altering default decode
  depth.
- Supports lossless JSON serialization/deserialization and atomic persistence.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

KV_BUCKET_BOUNDS: tuple[int, ...] = (2048, 8192, 32768, 131072)
KV_BUCKET_LABELS: tuple[str, ...] = (
    "<2K",
    "2K-8K",
    "8K-32K",
    "32K-128K",
    "128K+",
)

_MAD_TO_SIGMA = 1.4826


def kv_bucket_index(kv_len: int) -> int:
    """Map KV token length to one of 5 power-of-2 buckets (zero allocation)."""
    n = int(kv_len)
    if n < 2048:
        return 0
    if n < 8192:
        return 1
    if n < 32768:
        return 2
    if n < 131072:
        return 3
    return 4


def kv_bucket_label(kv_len: int) -> str:
    """Human-readable label for ``kv_len``'s KV bucket."""
    return KV_BUCKET_LABELS[kv_bucket_index(kv_len)]


def _insertion_sort_prefix(buf: array, count: int) -> None:
    """Sort ``buf[0:count]`` in place with zero allocations."""
    i = 1
    while i < count:
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
        i += 1


def _median_of_sorted(buf: array, count: int) -> float:
    mid = count >> 1
    if count & 1:
        return float(buf[mid])
    return 0.5 * (float(buf[mid - 1]) + float(buf[mid]))


@dataclass(frozen=True)
class DepthCostEstimate:
    """Spike-filtered cost and throughput estimate for one ``(bucket, depth)``."""

    bucket: str
    depth: int
    sample_count: int
    inlier_count: int
    total_recorded: int
    rejected_outliers: int
    median_ms: float
    mad_ms: float
    ms_per_round: float
    tokens_per_round: float
    ms_per_accepted_token: float
    accepted_tokens_per_second: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "depth": int(self.depth),
            "sample_count": int(self.sample_count),
            "inlier_count": int(self.inlier_count),
            "total_recorded": int(self.total_recorded),
            "rejected_outliers": int(self.rejected_outliers),
            "median_ms": float(self.median_ms),
            "mad_ms": float(self.mad_ms),
            "ms_per_round": float(self.ms_per_round),
            "tokens_per_round": float(self.tokens_per_round),
            "ms_per_accepted_token": float(self.ms_per_accepted_token),
            "accepted_tokens_per_second": float(self.accepted_tokens_per_second),
        }


@dataclass(frozen=True)
class DepthRecommendation:
    """Inspectable optimal-depth recommendation for a KV bucket."""

    bucket: str
    kv_len: int
    recommended_depth: int | None
    reason: str
    best_tokens_per_second: float | None
    best_ms_per_accepted_token: float | None
    candidates: dict[int, DepthCostEstimate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "kv_len": int(self.kv_len),
            "recommended_depth": (
                None if self.recommended_depth is None else int(self.recommended_depth)
            ),
            "reason": self.reason,
            "best_tokens_per_second": (
                None
                if self.best_tokens_per_second is None
                else float(self.best_tokens_per_second)
            ),
            "best_ms_per_accepted_token": (
                None
                if self.best_ms_per_accepted_token is None
                else float(self.best_ms_per_accepted_token)
            ),
            "candidates": {
                str(depth): est.to_dict() for depth, est in sorted(self.candidates.items())
            },
        }


class _DepthSlot:
    """Pre-allocated ring buffer + robust estimator for one ``(bucket, depth)``."""

    __slots__ = (
        "_window_size",
        "_mad_sigma",
        "_trim_fraction",
        "_rel_scale_floor",
        "_abs_scale_floor_ms",
        "_min_filter_samples",
        "_shift_confirm_count",
        "_ms_ring",
        "_tok_ring",
        "_scratch_ms",
        "_scratch_dev",
        "_head",
        "_count",
        "_total_recorded",
        "_rejected_outliers",
        "_consec_outliers",
        "_dirty",
        "_median_ms",
        "_mad_ms",
        "_trimmed_ms",
        "_mean_tokens",
        "_inlier_count",
    )

    def __init__(
        self,
        *,
        window_size: int,
        mad_sigma: float,
        trim_fraction: float,
        rel_scale_floor: float,
        abs_scale_floor_ms: float,
        min_filter_samples: int,
        shift_confirm_count: int,
    ) -> None:
        self._window_size = window_size
        self._mad_sigma = mad_sigma
        self._trim_fraction = trim_fraction
        self._rel_scale_floor = rel_scale_floor
        self._abs_scale_floor_ms = abs_scale_floor_ms
        self._min_filter_samples = min_filter_samples
        self._shift_confirm_count = shift_confirm_count

        # Fixed double arrays avoid per-record container resizing/allocations.
        self._ms_ring = array("d", [0.0]) * window_size
        self._tok_ring = array("d", [0.0]) * window_size
        self._scratch_ms = array("d", [0.0]) * window_size
        self._scratch_dev = array("d", [0.0]) * window_size

        self._head = 0
        self._count = 0
        self._total_recorded = 0
        self._rejected_outliers = 0
        self._consec_outliers = 0

        self._dirty = True
        self._median_ms = 0.0
        self._mad_ms = 0.0
        self._trimmed_ms = 0.0
        self._mean_tokens = 0.0
        self._inlier_count = 0

    def _robust_scale(self, median_ms: float, mad_ms: float) -> float:
        sigma = _MAD_TO_SIGMA * mad_ms
        rel_floor = self._rel_scale_floor * median_ms
        if rel_floor > sigma:
            sigma = rel_floor
        if self._abs_scale_floor_ms > sigma:
            sigma = self._abs_scale_floor_ms
        return sigma

    def _recompute(self) -> None:
        n = self._count
        if n <= 0:
            self._median_ms = 0.0
            self._mad_ms = 0.0
            self._trimmed_ms = 0.0
            self._mean_tokens = 0.0
            self._inlier_count = 0
            self._dirty = False
            return

        ms_ring = self._ms_ring
        tok_ring = self._tok_ring
        s_ms = self._scratch_ms
        s_dev = self._scratch_dev

        i = 0
        while i < n:
            s_ms[i] = ms_ring[i]
            i += 1
        _insertion_sort_prefix(s_ms, n)
        med = _median_of_sorted(s_ms, n)

        i = 0
        while i < n:
            diff = ms_ring[i] - med
            s_dev[i] = -diff if diff < 0.0 else diff
            i += 1
        _insertion_sort_prefix(s_dev, n)
        mad = _median_of_sorted(s_dev, n)

        scale = self._robust_scale(med, mad)
        limit = self._mad_sigma * scale

        # Collect MAD-filtered inliers in place into s_ms for optional trimming.
        inlier_count = 0
        tok_sum = 0.0
        i = 0
        while i < n:
            v = ms_ring[i]
            diff = v - med
            if diff < 0.0:
                diff = -diff
            if diff <= limit:
                s_ms[inlier_count] = v
                tok_sum += tok_ring[i]
                inlier_count += 1
            i += 1

        if inlier_count == 0:
            self._median_ms = med
            self._mad_ms = mad
            self._trimmed_ms = med
            tok_total = 0.0
            i = 0
            while i < n:
                tok_total += tok_ring[i]
                i += 1
            self._mean_tokens = tok_total / n
            self._inlier_count = n
            self._dirty = False
            return

        _insertion_sort_prefix(s_ms, inlier_count)
        trim = int(inlier_count * self._trim_fraction)
        if trim * 2 >= inlier_count:
            trim = 0
        lo = trim
        hi = inlier_count - trim
        trimmed_sum = 0.0
        i = lo
        while i < hi:
            trimmed_sum += s_ms[i]
            i += 1

        self._median_ms = med
        self._mad_ms = mad
        self._trimmed_ms = trimmed_sum / (hi - lo)
        self._mean_tokens = tok_sum / inlier_count
        self._inlier_count = inlier_count
        self._dirty = False

    def record(self, round_ms: float, accepted_tokens: float) -> bool:
        """Record one round in place. Returns False if filtered as an outlier."""
        self._total_recorded += 1

        if self._count >= self._min_filter_samples:
            if self._dirty:
                self._recompute()
            scale = self._robust_scale(self._median_ms, self._mad_ms)
            diff = round_ms - self._median_ms
            if diff < 0.0:
                diff = -diff
            if diff > self._mad_sigma * scale:
                self._consec_outliers += 1
                if self._consec_outliers < self._shift_confirm_count:
                    self._rejected_outliers += 1
                    return False
                # Sustained regime shift confirmed: admit subsequent samples
                # until the rolling median tracks the new regime (when the
                # else branch resets _consec_outliers to 0).
            else:
                self._consec_outliers = 0

        idx = self._head
        self._ms_ring[idx] = round_ms
        self._tok_ring[idx] = accepted_tokens
        idx += 1
        if idx >= self._window_size:
            idx = 0
        self._head = idx
        if self._count < self._window_size:
            self._count += 1
        self._dirty = True
        return True

    def estimate(self, bucket: str, depth: int) -> DepthCostEstimate | None:
        if self._count <= 0:
            return None
        if self._dirty:
            self._recompute()
        ms_per_round = self._trimmed_ms
        tokens_per_round = self._mean_tokens
        if ms_per_round <= 0.0 or tokens_per_round <= 0.0:
            return None
        ms_per_tok = ms_per_round / tokens_per_round
        tps = 1000.0 / ms_per_tok
        return DepthCostEstimate(
            bucket=bucket,
            depth=depth,
            sample_count=self._count,
            inlier_count=self._inlier_count,
            total_recorded=self._total_recorded,
            rejected_outliers=self._rejected_outliers,
            median_ms=self._median_ms,
            mad_ms=self._mad_ms,
            ms_per_round=ms_per_round,
            tokens_per_round=tokens_per_round,
            ms_per_accepted_token=ms_per_tok,
            accepted_tokens_per_second=tps,
        )

    def ordered_samples(self) -> tuple[list[float], list[float]]:
        """Return samples in chronological (oldest -> newest) order."""
        n = self._count
        if n == 0:
            return [], []
        if n < self._window_size:
            return (
                [float(self._ms_ring[i]) for i in range(n)],
                [float(self._tok_ring[i]) for i in range(n)],
            )
        start = self._head
        ms_out: list[float] = []
        tok_out: list[float] = []
        for offset in range(self._window_size):
            pos = (start + offset) % self._window_size
            ms_out.append(float(self._ms_ring[pos]))
            tok_out.append(float(self._tok_ring[pos]))
        return ms_out, tok_out

    def to_dict(self) -> dict[str, Any]:
        ms_samples, tok_samples = self.ordered_samples()
        return {
            "ms_samples": ms_samples,
            "tok_samples": tok_samples,
            "total_recorded": int(self._total_recorded),
            "rejected_outliers": int(self._rejected_outliers),
            "consec_outliers": int(self._consec_outliers),
        }

    def load_dict(self, data: Mapping[str, Any]) -> None:
        ms_samples = data.get("ms_samples")
        tok_samples = data.get("tok_samples")
        if not isinstance(ms_samples, list) or not isinstance(tok_samples, list):
            return
        limit = min(len(ms_samples), len(tok_samples))
        if limit > self._window_size:
            ms_samples = ms_samples[limit - self._window_size :]
            tok_samples = tok_samples[limit - self._window_size :]
            limit = self._window_size
        count = 0
        for i in range(limit):
            try:
                ms = float(ms_samples[i])
                tok = float(tok_samples[i])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(ms) and ms > 0.0 and math.isfinite(tok) and tok > 0.0):
                continue
            self._ms_ring[count] = ms
            self._tok_ring[count] = tok
            count += 1
        self._count = count
        self._head = count % self._window_size
        try:
            self._total_recorded = max(count, int(data.get("total_recorded", count)))
        except (TypeError, ValueError):
            self._total_recorded = count
        try:
            self._rejected_outliers = max(0, int(data.get("rejected_outliers", 0)))
        except (TypeError, ValueError):
            self._rejected_outliers = 0
        try:
            self._consec_outliers = max(0, int(data.get("consec_outliers", 0)))
        except (TypeError, ValueError):
            self._consec_outliers = 0
        self._dirty = True


class RoundCostTracker:
    """Spike-filtered, KV-bucketed speculative round-cost tracker.

    Pre-allocates per-bucket ring buffers for ``initial_depths`` so steady-state
    ``record(...)`` performs no container allocations.
    """

    def __init__(
        self,
        *,
        initial_depths: Sequence[int] = (1, 2, 3, 4),
        window_size: int = 32,
        mad_sigma: float = 3.5,
        trim_fraction: float = 0.1,
        rel_scale_floor: float = 0.05,
        abs_scale_floor_ms: float = 0.5,
        min_filter_samples: int = 5,
        shift_confirm_count: int = 4,
        min_recommend_samples: int = 3,
        max_round_ms: float = 10_000.0,
    ) -> None:
        if int(window_size) < 3:
            raise ValueError("window_size must be >= 3")
        if float(mad_sigma) <= 0.0:
            raise ValueError("mad_sigma must be > 0")
        if not (0.0 <= float(trim_fraction) < 0.5):
            raise ValueError("trim_fraction must be in [0, 0.5)")
        if float(max_round_ms) <= 0.0:
            raise ValueError("max_round_ms must be > 0")
        if int(min_recommend_samples) < 1:
            raise ValueError("min_recommend_samples must be >= 1")
        if int(min_filter_samples) < 3:
            raise ValueError("min_filter_samples must be >= 3")
        if int(shift_confirm_count) < 1:
            raise ValueError("shift_confirm_count must be >= 1")

        self.window_size = int(window_size)
        self.mad_sigma = float(mad_sigma)
        self.trim_fraction = float(trim_fraction)
        self.rel_scale_floor = max(0.0, float(rel_scale_floor))
        self.abs_scale_floor_ms = max(0.0, float(abs_scale_floor_ms))
        self.min_filter_samples = int(min_filter_samples)
        self.shift_confirm_count = int(shift_confirm_count)
        self.min_recommend_samples = int(min_recommend_samples)
        self.max_round_ms = float(max_round_ms)

        depths = tuple(sorted({int(d) for d in initial_depths if int(d) >= 0}))
        self._buckets: tuple[dict[int, _DepthSlot], ...] = tuple(
            {d: self._new_slot() for d in depths} for _ in KV_BUCKET_LABELS
        )

    def _new_slot(self) -> _DepthSlot:
        return _DepthSlot(
            window_size=self.window_size,
            mad_sigma=self.mad_sigma,
            trim_fraction=self.trim_fraction,
            rel_scale_floor=self.rel_scale_floor,
            abs_scale_floor_ms=self.abs_scale_floor_ms,
            min_filter_samples=self.min_filter_samples,
            shift_confirm_count=self.shift_confirm_count,
        )

    def record(
        self,
        *,
        kv_len: int,
        depth: int,
        round_ms: float,
        accepted_tokens: float,
    ) -> bool:
        """Record one decode/verify round observation.

        Parameters
        ----------
        kv_len:
            Current KV context length in tokens.
        depth:
            Draft depth ``D`` attempted in this round (``>= 0``).
        round_ms:
            Wall/GPU round latency in milliseconds.
        accepted_tokens:
            Committed/accepted tokens produced by the round (e.g.
            ``1 + accepted_drafts``). Must be finite and ``> 0``.

        Returns
        -------
        bool
            ``True`` when the observation was admitted into the rolling window;
            ``False`` when ignored as invalid or a transient latency spike.
        """
        if depth < 0 or kv_len < 0:
            return False
        if (
            not math.isfinite(round_ms)
            or round_ms <= 0.0
            or round_ms > self.max_round_ms
        ):
            return False
        if not math.isfinite(accepted_tokens) or accepted_tokens <= 0.0:
            return False

        bucket_map = self._buckets[kv_bucket_index(kv_len)]
        slot = bucket_map.get(depth)
        if slot is None:
            slot = self._new_slot()
            bucket_map[int(depth)] = slot
        return slot.record(float(round_ms), float(accepted_tokens))

    def estimate(self, *, kv_len: int, depth: int) -> DepthCostEstimate | None:
        """Return the spike-filtered cost estimate for ``(kv_len bucket, depth)``."""
        b_idx = kv_bucket_index(kv_len)
        slot = self._buckets[b_idx].get(int(depth))
        if slot is None:
            return None
        return slot.estimate(KV_BUCKET_LABELS[b_idx], int(depth))

    def bucket_estimates(self, kv_len: int) -> dict[int, DepthCostEstimate]:
        """Return all populated depth estimates in ``kv_len``'s bucket."""
        b_idx = kv_bucket_index(kv_len)
        label = KV_BUCKET_LABELS[b_idx]
        out: dict[int, DepthCostEstimate] = {}
        for depth, slot in sorted(self._buckets[b_idx].items()):
            est = slot.estimate(label, depth)
            if est is not None:
                out[depth] = est
        return out

    def recommend_depth(
        self,
        *,
        kv_len: int,
        candidate_depths: Sequence[int] | None = None,
        current_depth: int | None = None,
        hysteresis: float = 0.03,
        min_samples: int | None = None,
    ) -> DepthRecommendation:
        """Recommend the optimal depth ``D`` for ``kv_len``'s KV bucket.

        Pure telemetry / recommendation primitive — does not mutate tracker
        state or alter engine decode depth.
        """
        b_idx = kv_bucket_index(kv_len)
        label = KV_BUCKET_LABELS[b_idx]
        required = (
            self.min_recommend_samples
            if min_samples is None
            else max(1, int(min_samples))
        )
        all_estimates = self.bucket_estimates(kv_len)
        if candidate_depths is not None:
            allowed = {int(d) for d in candidate_depths}
            candidates = {d: est for d, est in all_estimates.items() if d in allowed}
        else:
            candidates = all_estimates

        eligible = {
            d: est for d, est in candidates.items() if est.inlier_count >= required
        }
        if not eligible:
            return DepthRecommendation(
                bucket=label,
                kv_len=int(kv_len),
                recommended_depth=current_depth,
                reason="insufficient_samples",
                best_tokens_per_second=None,
                best_ms_per_accepted_token=None,
                candidates=candidates,
            )

        best_depth = max(
            eligible,
            key=lambda d: (eligible[d].accepted_tokens_per_second, -d),
        )
        best_est = eligible[best_depth]
        reason = "optimal_throughput"

        if (
            current_depth is not None
            and int(current_depth) in eligible
            and best_depth != int(current_depth)
            and hysteresis > 0.0
        ):
            cur_est = eligible[int(current_depth)]
            if best_est.accepted_tokens_per_second <= cur_est.accepted_tokens_per_second * (
                1.0 + float(hysteresis)
            ):
                best_depth = int(current_depth)
                best_est = cur_est
                reason = "hysteresis_hold"

        return DepthRecommendation(
            bucket=label,
            kv_len=int(kv_len),
            recommended_depth=best_depth,
            reason=reason,
            best_tokens_per_second=best_est.accepted_tokens_per_second,
            best_ms_per_accepted_token=best_est.ms_per_accepted_token,
            candidates=candidates,
        )

    def snapshot(self) -> dict[str, Any]:
        """Inspectable JSON-primitive telemetry summary across all KV buckets."""
        buckets_payload: dict[str, Any] = {}
        for b_idx, label in enumerate(KV_BUCKET_LABELS):
            rep_kv = 0 if b_idx == 0 else KV_BUCKET_BOUNDS[b_idx - 1]
            rec = self.recommend_depth(kv_len=rep_kv)
            buckets_payload[label] = {
                "recommended_depth": rec.recommended_depth,
                "reason": rec.reason,
                "best_tokens_per_second": rec.best_tokens_per_second,
                "best_ms_per_accepted_token": rec.best_ms_per_accepted_token,
                "depths": {
                    str(d): est.to_dict() for d, est in sorted(rec.candidates.items())
                },
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "buckets": buckets_payload,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full tracker configuration and ring buffers to JSON primitives."""
        buckets_data: dict[str, dict[str, Any]] = {}
        for b_idx, label in enumerate(KV_BUCKET_LABELS):
            slot_map: dict[str, Any] = {}
            for depth, slot in sorted(self._buckets[b_idx].items()):
                if slot._count > 0 or slot._total_recorded > 0:
                    slot_map[str(depth)] = slot.to_dict()
            buckets_data[label] = slot_map
        return {
            "schema_version": SCHEMA_VERSION,
            "config": {
                "window_size": self.window_size,
                "mad_sigma": self.mad_sigma,
                "trim_fraction": self.trim_fraction,
                "rel_scale_floor": self.rel_scale_floor,
                "abs_scale_floor_ms": self.abs_scale_floor_ms,
                "min_filter_samples": self.min_filter_samples,
                "shift_confirm_count": self.shift_confirm_count,
                "min_recommend_samples": self.min_recommend_samples,
                "max_round_ms": self.max_round_ms,
            },
            "buckets": buckets_data,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RoundCostTracker":
        """Reconstruct a ``RoundCostTracker`` from ``to_dict()`` output."""
        if not isinstance(payload, Mapping):
            raise ValueError("RoundCostTracker payload must be a mapping")
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported RoundCostTracker schema_version: {payload.get('schema_version')!r}"
            )
        cfg = payload.get("config") or {}
        if not isinstance(cfg, Mapping):
            raise ValueError("RoundCostTracker config must be a mapping")
        tracker = cls(
            window_size=int(cfg.get("window_size", 32)),
            mad_sigma=float(cfg.get("mad_sigma", 3.5)),
            trim_fraction=float(cfg.get("trim_fraction", 0.1)),
            rel_scale_floor=float(cfg.get("rel_scale_floor", 0.05)),
            abs_scale_floor_ms=float(cfg.get("abs_scale_floor_ms", 0.5)),
            min_filter_samples=int(cfg.get("min_filter_samples", 5)),
            shift_confirm_count=int(cfg.get("shift_confirm_count", 4)),
            min_recommend_samples=int(cfg.get("min_recommend_samples", 3)),
            max_round_ms=float(cfg.get("max_round_ms", 10_000.0)),
        )
        buckets_data = payload.get("buckets") or {}
        if isinstance(buckets_data, Mapping):
            label_to_idx = {label: i for i, label in enumerate(KV_BUCKET_LABELS)}
            for label, depth_map in buckets_data.items():
                b_idx = label_to_idx.get(str(label))
                if b_idx is None or not isinstance(depth_map, Mapping):
                    continue
                bucket = tracker._buckets[b_idx]
                for depth_key, slot_data in depth_map.items():
                    if not isinstance(slot_data, Mapping):
                        continue
                    try:
                        depth = int(depth_key)
                    except (TypeError, ValueError):
                        continue
                    if depth < 0:
                        continue
                    slot = bucket.get(depth)
                    if slot is None:
                        slot = tracker._new_slot()
                        bucket[depth] = slot
                    slot.load_dict(slot_data)
        return tracker

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "RoundCostTracker":
        return cls.from_dict(json.loads(raw))

    def save(self, path: str | os.PathLike[str]) -> bool:
        """Atomically persist tracker state to ``path``. Returns False on OS error."""
        target = Path(path).expanduser()
        serialized = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        tmp_path: str | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = handle.name
                handle.write(serialized)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, target)
            tmp_path = None
            return True
        except OSError as exc:
            logger.debug("[mtplx] round_cost save skipped (%s): %s", target, exc)
            return False
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        **default_kwargs: Any,
    ) -> "RoundCostTracker":
        """Load persisted state, falling back to a fresh tracker if missing/corrupt."""
        target = Path(path).expanduser()
        try:
            raw = target.read_text(encoding="utf-8")
            return cls.from_json(raw)
        except FileNotFoundError:
            return cls(**default_kwargs)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(
                "[mtplx] round_cost state unreadable (%s); starting fresh: %s",
                target,
                exc,
            )
            return cls(**default_kwargs)


__all__ = [
    "DepthCostEstimate",
    "DepthRecommendation",
    "KV_BUCKET_BOUNDS",
    "KV_BUCKET_LABELS",
    "RoundCostTracker",
    "SCHEMA_VERSION",
    "kv_bucket_index",
    "kv_bucket_label",
]
