"""Runtime sampler helpers for sparse top-k speculative sampling."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from functools import lru_cache, partial
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np

from .runtime_options import qwen4_opdiet_enabled
from .sampling import (
    PENALTY_MAX,
    PENALTY_MIN,
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    apply_penalties,
    apply_top_p_top_k,
    min_p_filter,
    non_finite_logits_error,
    softmax,
)

MAX_DEVICE_TOP_K_ORDER = 32


def _host_sparse_distribution(
    logits: np.ndarray,
    config: SamplerConfig,
) -> SparseDistribution:
    logits = np.asarray(logits, dtype=np.float32).astype(np.float64).reshape(-1)
    vocab_size = int(logits.shape[0])
    # A non-finite row raises NonFiniteLogitsError out of softmax(); it used
    # to be caught here and turned into a one-hot on token 0 (``!``).
    probs = apply_top_p_top_k(
        softmax(logits, temperature=config.temperature),
        top_p=config.top_p,
        top_k=config.top_k,
    )
    token_ids = np.flatnonzero(probs > 0).astype(np.int64, copy=False)
    return SparseDistribution(token_ids, probs[token_ids], vocab_size)


def apply_penalties_mlx(
    logits: mx.array,
    token_counts: Mapping[int, int] | None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    penalty_overlay: Mapping[int, float] | None = None,
) -> mx.array:
    """On-device MLX twin of ``sampling.apply_penalties`` for one logit row.

    Subtracts the additive OpenAI-compatible penalty on the RAW logits — before any
    temperature/top-k/top-p — via a sparse scatter over only the seen tokens
    (``logits.at[ids].add(-deltas)``): O(unique_seen), no dense vocab-sized
    allocation and no host round-trip beyond the small (ids, deltas) transfer.
    Penalties clamp to [-2, 2]. ``penalty_overlay`` is the Loop Guard's sparse
    token->subtraction map (not clamped; the guard caps it). Returns the same
    array unchanged (no-op) when nothing is active, preserving exactness.

    The penalized row is 32-bit whatever the model's is: at a score of 17 a
    BF16 step is 0.125, so a 0.05 penalty would vanish and 0.3 become 0.25.

    Expects a 1-D logit row (``logits.shape == (vocab,)``); batched callers apply
    it per row (the MTP draft block is a handful of positions, not a hot loop).
    """
    presence = min(max(float(presence_penalty), PENALTY_MIN), PENALTY_MAX)
    frequency = min(max(float(frequency_penalty), PENALTY_MIN), PENALTY_MAX)
    counts_active = bool(token_counts) and (presence != 0.0 or frequency != 0.0)
    overlay_active = bool(penalty_overlay)
    if not counts_active and not overlay_active:
        return logits
    logits = logits.astype(mx.float32)
    if counts_active:
        ids = np.fromiter(token_counts.keys(), dtype=np.int64, count=len(token_counts))
        counts = np.fromiter(token_counts.values(), dtype=np.float64, count=len(token_counts))
        deltas = (frequency * counts + presence * (counts > 0.0)).astype(np.float32)
        logits = logits.at[mx.array(ids)].add(mx.array(-deltas))
    if overlay_active:
        overlay_ids = np.fromiter(
            penalty_overlay.keys(), dtype=np.int64, count=len(penalty_overlay)
        )
        overlay_vals = np.fromiter(
            penalty_overlay.values(), dtype=np.float64, count=len(penalty_overlay)
        ).astype(np.float32)
        logits = logits.at[mx.array(overlay_ids)].add(mx.array(-overlay_vals))
    return logits


class BatchedSparseDistributions:
    def __init__(
        self,
        token_ids: np.ndarray,
        probs: np.ndarray,
        *,
        vocab_size: int,
    ) -> None:
        token_ids = np.asarray(token_ids, dtype=np.int64)
        probs = np.asarray(probs, dtype=np.float64)
        if token_ids.ndim != 2 or probs.ndim != 2:
            raise ValueError("BatchedSparseDistributions expects 2D arrays")
        if token_ids.shape != probs.shape:
            raise ValueError("token_ids/probs shape mismatch")
        row_sums = probs.sum(axis=1)
        if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
            raise ValueError("each sparse distribution row needs positive mass")
        self.token_ids = token_ids
        self.probs = probs / row_sums[:, None]
        self.vocab_size = int(vocab_size)

    def probability(self, row: int, token_id: int) -> float:
        hits = np.nonzero(self.token_ids[int(row)] == int(token_id))[0]
        if hits.size == 0:
            return 0.0
        return float(self.probs[int(row), int(hits[0])])

    def to_distribution(self, row: int) -> SparseDistribution:
        row = int(row)
        keep = self.probs[row] > 0
        return SparseDistribution(
            self.token_ids[row, keep],
            self.probs[row, keep],
            self.vocab_size,
        )

    def sample(self, row: int, rng: np.random.Generator) -> int:
        row = int(row)
        keep = self.probs[row] > 0
        return int(rng.choice(self.token_ids[row, keep], p=self.probs[row, keep]))

    @classmethod
    def _from_execution_arrays(
        cls,
        token_ids: np.ndarray,
        probs: np.ndarray,
        *,
        vocab_size: int,
    ) -> "BatchedSparseDistributions":
        token_ids = np.asarray(token_ids, dtype=np.int64)
        probs = np.asarray(probs, dtype=np.float64)
        row_sums = probs.sum(axis=1)
        if not np.all(np.isfinite(row_sums) & (row_sums > 0)):
            raise FloatingPointError(
                "fixed batched top-k sampling requires finite positive mass"
            )
        vocab_order = np.argsort(token_ids, axis=1)
        instance = cls.__new__(cls)
        instance.token_ids = np.take_along_axis(token_ids, vocab_order, axis=1)
        ordered_probs = np.take_along_axis(probs, vocab_order, axis=1)
        instance.probs = ordered_probs / row_sums[:, None]
        instance.vocab_size = int(vocab_size)
        return instance


def _deterministic_mlx_top_k_support(
    scaled: mx.array,
    top_k: int,
) -> tuple[mx.array, mx.array]:
    prefix = scaled.shape[:-1]
    rows = scaled.reshape(-1, scaled.shape[-1])
    provisional = mx.argpartition(-rows, kth=top_k - 1, axis=-1)[:, :top_k]
    provisional_values = mx.take_along_axis(rows, provisional, axis=-1)
    cutoff = mx.min(provisional_values, axis=-1, keepdims=True)
    higher = rows > cutoff
    tied = rows == cutoff
    higher_count = mx.sum(higher.astype(mx.int32), axis=-1, keepdims=True)
    tied_rank = mx.cumsum(tied.astype(mx.int32), axis=-1)
    chosen = higher | (tied & (tied_rank <= (top_k - higher_count)))
    selected = mx.where(chosen, rows, -float("inf"))
    top_idx = mx.argpartition(-selected, kth=top_k - 1, axis=-1)[:, :top_k]
    top_vals = mx.take_along_axis(rows, top_idx, axis=-1)

    return top_idx.reshape(*prefix, top_k), top_vals.reshape(*prefix, top_k)


def _order_bounded_mlx_top_k_support(
    top_idx: mx.array,
    top_vals: mx.array,
) -> tuple[mx.array, mx.array]:
    """Order a request-admission-bounded device support by score then id."""
    candidate_values = top_vals[..., :, None]
    other_values = top_vals[..., None, :]
    candidate_ids = top_idx[..., :, None]
    other_ids = top_idx[..., None, :]
    rank = mx.sum(
        (other_values > candidate_values)
        | ((other_values == candidate_values) & (other_ids < candidate_ids)),
        axis=-1,
    )
    order = mx.argsort(rank, axis=-1)
    return (
        mx.take_along_axis(top_idx, order, axis=-1),
        mx.take_along_axis(top_vals, order, axis=-1),
    )


# ---------------------------------------------------------------------------
# MTPLX_QWEN4_OPDIET - fused, value-identical twin of
# ``_order_bounded_mlx_top_k_support(_deterministic_mlx_top_k_support(x, k))``.
# ---------------------------------------------------------------------------

#: ``arange`` constants, built and materialized once per size so the eager K20
#: support carries graph constants instead of re-emitting them per cycle.
_OPDIET_ARANGE: dict[tuple[int, object], mx.array] = {}


def _opdiet_arange(size: int, dtype) -> mx.array:
    key = (int(size), dtype)
    value = _OPDIET_ARANGE.get(key)
    if value is None:
        value = mx.arange(int(size), dtype=dtype)
        mx.eval(value)
        _OPDIET_ARANGE[key] = value
    return value


def _opdiet_ordered_top_k_support(
    scaled: mx.array,
    top_k: int,
) -> tuple[mx.array, mx.array]:
    """Top-``k`` support ordered by (value desc, id asc), tie-exact.

    Value-identical to ``_order_bounded_mlx_top_k_support`` applied to
    ``_deterministic_mlx_top_k_support`` -- the pair every PR391 K20 call site
    runs back to back -- for finite rows. Same selection rule: everything
    strictly above the k-th largest value, then the LOWEST vocabulary ids among
    the values tied with it, exactly filling k.

    The stock pair spends a second full-vocabulary ``argpartition`` and a full
    ``cumsum`` (plus six full-width compares and two bool->int32 widenings) on
    resolving the cutoff tie. This form pays one full-vocabulary select for the
    tied-id key and one full-vocabulary partition, and does all of the tie
    bookkeeping on the 2k-wide candidate set instead: ``higher_count`` is
    counted from the k provisional values (every value above the cutoff is
    provably already in the provisional set), and the tied owners are the m
    smallest tied ids, which arrive sorted. Ranking the 2k candidates then
    emits the final order directly, so the quadratic ordering pass is not run
    separately either.
    """

    prefix = scaled.shape[:-1]
    rows = scaled.reshape(-1, scaled.shape[-1])
    vocab = int(rows.shape[-1])
    ids = _opdiet_arange(vocab, mx.uint32)

    provisional = mx.argpartition(-rows, kth=top_k - 1, axis=-1)[:, :top_k]
    provisional_values = mx.take_along_axis(rows, provisional, axis=-1)
    cutoff = mx.min(provisional_values, axis=-1, keepdims=True)

    # Owners of the cutoff value, lowest id first (non-tied lanes park at
    # ``vocab`` so they sort behind every real tie; they are never kept).
    tied_key = mx.where(rows == cutoff, ids, mx.array(vocab, dtype=mx.uint32))
    tied_small = mx.sort(
        mx.partition(tied_key, kth=top_k - 1, axis=-1)[:, :top_k], axis=-1
    )
    tied_small = mx.minimum(tied_small, mx.array(vocab - 1, dtype=mx.uint32))

    keep_high = provisional_values > cutoff
    higher_count = mx.sum(keep_high.astype(mx.int32), axis=-1, keepdims=True)
    keep_tied = _opdiet_arange(top_k, mx.int32)[None, :] < (top_k - higher_count)

    candidates = mx.concatenate([provisional, tied_small], axis=-1)
    keep = mx.concatenate([keep_high, keep_tied], axis=-1)
    candidate_values = mx.take_along_axis(rows, candidates, axis=-1)

    other_values = candidate_values[..., None, :]
    own_values = candidate_values[..., :, None]
    other_ids = candidates[..., None, :]
    own_ids = candidates[..., :, None]
    better = (
        (other_values > own_values)
        | ((other_values == own_values) & (other_ids < own_ids))
    ) & keep[..., None, :]
    rank = mx.sum(better.astype(mx.int32), axis=-1)
    rank = mx.where(keep, rank, 2 * top_k)
    order = mx.argsort(rank, axis=-1)[:, :top_k]

    top_idx = mx.take_along_axis(candidates, order, axis=-1)
    top_vals = mx.take_along_axis(candidate_values, order, axis=-1)
    return top_idx.reshape(*prefix, top_k), top_vals.reshape(*prefix, top_k)


def ordered_top_k_support(
    scaled: mx.array,
    top_k: int,
) -> tuple[mx.array, mx.array]:
    """One K20 support ordered by (value desc, id asc); op diet aware."""

    if qwen4_opdiet_enabled("k20"):
        return _opdiet_ordered_top_k_support(scaled, top_k)
    top_idx, top_vals = _deterministic_mlx_top_k_support(scaled, top_k)
    return _order_bounded_mlx_top_k_support(top_idx, top_vals)


def _fixed_top_k_support(
    logits: mx.array,
    *,
    top_k: int,
) -> tuple[mx.array, mx.array, mx.array]:
    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    top_idx, top_vals = _deterministic_mlx_top_k_support(rows, top_k)
    return rows, top_idx, top_vals


def _fixed_batched_top_k_distributions(
    logits: mx.array,
    *,
    temperature: float,
    top_k: int,
    vocab_size: int,
) -> BatchedSparseDistributions:
    rows, top_idx, _ = _fixed_top_k_support(logits, top_k=top_k)
    mx.eval(rows, top_idx)
    token_rows = np.asarray(top_idx, dtype=np.int64)
    scaled_rows = np.asarray(rows, dtype=np.float32).astype(np.float64)
    scaled_rows /= temperature
    scaled_rows -= np.max(scaled_rows, axis=1, keepdims=True)
    full_probs = np.exp(scaled_rows)
    full_probs /= np.sum(full_probs, axis=1, keepdims=True)
    probs = np.take_along_axis(full_probs, token_rows, axis=1)
    return BatchedSparseDistributions._from_execution_arrays(
        token_rows,
        probs,
        vocab_size=vocab_size,
    )


def _fixed_batched_top_p_top_k_distributions(
    logits: mx.array,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    vocab_size: int,
) -> BatchedSparseDistributions:
    rows, top_idx, _ = _fixed_top_k_support(logits, top_k=top_k)
    mx.eval(rows, top_idx)
    token_rows = np.asarray(top_idx, dtype=np.int64)
    scaled_rows = np.asarray(rows, dtype=np.float32).astype(np.float64)
    scaled_rows /= temperature
    scaled_rows -= np.max(scaled_rows, axis=1, keepdims=True)
    full_probs = np.exp(scaled_rows)
    full_probs /= np.sum(full_probs, axis=1, keepdims=True)
    prob_rows = np.take_along_axis(full_probs, token_rows, axis=1)
    probability_order = np.lexsort((token_rows, -prob_rows), axis=1)
    token_rows = np.take_along_axis(token_rows, probability_order, axis=1)
    prob_rows = np.take_along_axis(prob_rows, probability_order, axis=1)
    cumulative_before = np.concatenate(
        (
            np.zeros((prob_rows.shape[0], 1), dtype=np.float64),
            np.cumsum(prob_rows[:, :-1], axis=1),
        ),
        axis=1,
    )
    prob_rows = np.where(cumulative_before < top_p, prob_rows, 0.0)
    return BatchedSparseDistributions._from_execution_arrays(
        token_rows, prob_rows, vocab_size=vocab_size
    )


def bind_batched_top_k_distributions(
    config: SamplerConfig,
    *,
    vocab_size: int,
) -> Callable[[mx.array], BatchedSparseDistributions]:
    """Bind one non-null top-k execution route before the decode loop."""
    if config.temperature <= 0 or int(config.top_k) <= 0:
        raise ValueError("fixed batched top-k sampling requires temperature and top_k")
    if int(vocab_size) <= 0:
        raise ValueError("fixed batched top-k sampling requires a positive vocabulary")
    common = {
        "temperature": float(config.temperature),
        "top_k": min(int(config.top_k), int(vocab_size)),
        "vocab_size": int(vocab_size),
    }
    if 0 < float(config.top_p) < 1.0:
        return partial(
            _fixed_batched_top_p_top_k_distributions,
            top_p=float(config.top_p),
            **common,
        )
    return partial(_fixed_batched_top_k_distributions, **common)


class _SerialCandidates(NamedTuple):
    """What one device read of ``_device_serial_candidates`` brings back.

    ``scaled`` stays on the device (the tie resolver re-reads its rows); the
    candidate arrays are host copies in argpartition order, one row per
    logit row.
    """

    scaled: mx.array
    ids: np.ndarray
    vals: np.ndarray
    probs: np.ndarray | None
    vocab_size: int
    k: int
    m: int

    def row(self, index: int) -> "_SerialCandidates":
        """Row ``index`` alone, as the one-row read of that row would hold it."""

        cut = slice(index, index + 1)
        return self._replace(
            scaled=self.scaled[cut],
            ids=self.ids[cut],
            vals=self.vals[cut],
            probs=None if self.probs is None else self.probs[cut],
        )


def _device_serial_candidates(
    rows: mx.array,
    config: SamplerConfig,
    *,
    alongside: tuple[mx.array, ...] = (),
) -> _SerialCandidates:
    """Device half of ``_device_serial_support_arrays``: one read.

    ``rows`` is [N, V] float32. Every op here is row-local: the scale and
    the gathers are element-wise, ``argpartition`` sorts each row on its
    own, and ``logsumexp`` over the last axis reduces each row in its own
    threadgroup with a kernel chosen by the row length alone.

    ``alongside`` are arrays of the caller's to evaluate in the same read.
    """

    vocab_size = int(rows.shape[-1])
    k = min(int(config.top_k), vocab_size)
    scaled = rows * (1.0 / float(config.temperature))

    # Hot path: ONE device argpartition to an M=4k candidate superset, then
    # exact deterministic selection on the host over M values. In-loop this
    # is ~5 kernel launches against the deterministic device selector's ~12
    # (measured +0.25 ms/token inside the busy decode stream, 2026-08-11).
    # A cutoff tie can only be truncated if a token OUTSIDE the candidate
    # set ties the k-th selected value, and argpartition guarantees every
    # outside token is <= the candidate minimum — so min(candidates) ==
    # cutoff is the exact spillover condition, and those rows fall back to
    # the deterministic device selector.
    m = min(max(4 * k, k), vocab_size)
    cand_idx = mx.argpartition(-scaled, kth=m - 1, axis=-1)[:, :m]
    cand_vals = mx.take_along_axis(scaled, cand_idx, axis=-1)
    if 0.0 < float(config.top_p) < 1.0:
        log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
        cand_probs = mx.exp(cand_vals - log_total)
        mx.eval(cand_idx, cand_vals, cand_probs, *alongside)
        cand_prob_rows = np.asarray(cand_probs, dtype=np.float64)
    else:
        mx.eval(cand_idx, cand_vals, *alongside)
        cand_prob_rows = None
    return _SerialCandidates(
        scaled=scaled,
        ids=np.asarray(cand_idx, dtype=np.int64),
        vals=np.asarray(cand_vals, dtype=np.float32),
        probs=cand_prob_rows,
        vocab_size=vocab_size,
        k=k,
        m=m,
    )


def _serial_support_from_candidates(
    candidates: _SerialCandidates,
    config: SamplerConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Host half of ``_device_serial_support_arrays``, for the rows given.

    Every statement works along axis 1, so a one-row ``candidates.row(i)``
    gets exactly what the one-row read of that row gets. Only the rows
    handed in are touched: a row that is never handed in cannot warn or
    raise here.
    """

    k, m = candidates.k, candidates.m
    cand_ids = candidates.ids
    cand_val_rows = candidates.vals
    cand_prob_rows = candidates.probs
    top_p_active = cand_prob_rows is not None

    # Deterministic selection: value desc, then id asc — the same contract
    # as _deterministic_mlx_top_k_support and the dense host reference.
    order = np.lexsort((cand_ids, -cand_val_rows), axis=1)
    cand_ids = np.take_along_axis(cand_ids, order, axis=1)
    cand_val_rows = np.take_along_axis(cand_val_rows, order, axis=1)
    if cand_prob_rows is not None:
        cand_prob_rows = np.take_along_axis(cand_prob_rows, order, axis=1)
    token_rows = cand_ids[:, :k]
    if m > k:
        cutoff = cand_val_rows[:, k - 1]
        spill = np.nanmin(cand_val_rows, axis=1) >= cutoff
    else:
        spill = np.zeros(cand_ids.shape[0], dtype=bool)

    if top_p_active:
        prob_rows = cand_prob_rows[:, :k].copy()
        cumulative_before = np.concatenate(
            (
                np.zeros((prob_rows.shape[0], 1), dtype=np.float64),
                np.cumsum(prob_rows[:, :-1], axis=1),
            ),
            axis=1,
        )
        prob_rows = np.where(
            cumulative_before < float(config.top_p), prob_rows, 0.0
        )
    else:
        vals64 = cand_val_rows[:, :k].astype(np.float64)
        vals64 -= np.max(vals64, axis=1, keepdims=True)
        prob_rows = np.exp(vals64)
        prob_rows /= np.sum(prob_rows, axis=1, keepdims=True)
        # Support order for top_p >= 1 stays value-desc (already sorted).

    if spill.any():
        # Exact path for rows whose cutoff tie group may extend beyond the
        # candidate superset.
        scaled = candidates.scaled
        _, exact_idx, exact_vals = _fixed_top_k_support(scaled, top_k=k)
        if top_p_active:
            exact_probs = mx.exp(
                exact_vals - mx.logsumexp(scaled, axis=-1, keepdims=True)
            )
        else:
            exact_probs = mx.softmax(exact_vals, axis=-1)
        mx.eval(exact_idx, exact_probs)
        exact_ids = np.asarray(exact_idx, dtype=np.int64)
        exact_prob_rows = np.asarray(exact_probs, dtype=np.float64)
        if top_p_active:
            ex_order = np.lexsort((exact_ids, -exact_prob_rows), axis=1)
            exact_ids = np.take_along_axis(exact_ids, ex_order, axis=1)
            exact_prob_rows = np.take_along_axis(exact_prob_rows, ex_order, axis=1)
            ex_before = np.concatenate(
                (
                    np.zeros((exact_prob_rows.shape[0], 1), dtype=np.float64),
                    np.cumsum(exact_prob_rows[:, :-1], axis=1),
                ),
                axis=1,
            )
            exact_prob_rows = np.where(
                ex_before < float(config.top_p), exact_prob_rows, 0.0
            )
        token_rows = np.where(spill[:, None], exact_ids, token_rows)
        prob_rows = np.where(spill[:, None], exact_prob_rows, prob_rows)

    return token_rows, prob_rows


def _device_serial_support_arrays(
    logits: mx.array,
    config: SamplerConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministic device top-k support with device float32 mass.

    Serial-lane numerics. Support selection shares the bound route's
    deterministic device selector (cutoff ties keep lower vocabulary ids,
    matching the dense float64 host reference exactly); probability mass for
    top-p decisions uses the device float32 full-vocab logsumexp normalizer
    (the 2.5.4 serial lineage), so only the k-token support ever crosses the
    host boundary. Materializing full vocab rows on the host per sampled
    token was a measured 15-19% serve-lane decode regression (2026-08-11
    four-arm sweep). The cohort bound route keeps the float64 host
    reference; b1-exact binds these serial runners themselves, so no
    contract requires the two lanes to be bitwise-identical to each other.

    Returns (token_rows [N,k] int64, prob_rows [N,k] float64 with top-p
    dropped entries exactly zero, vocab_size). Non-finite logits surface as
    non-finite prob rows for the caller's fallback.
    """
    selected = _selected_serial_support_arrays(logits, config)
    if selected is not None:
        return selected
    return _sorted_serial_support_arrays(logits, config)


def _sorted_serial_support_arrays(
    logits: mx.array,
    config: SamplerConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """``_device_serial_support_arrays`` by the full sort: the reference read."""

    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    candidates = _device_serial_candidates(rows, config)
    token_rows, prob_rows = _serial_support_from_candidates(candidates, config)
    return token_rows, prob_rows, candidates.vocab_size


# ---------------------------------------------------------------------------
# The same support read without sorting the vocabulary (class A)
# ---------------------------------------------------------------------------
#
# The reference read sorts every row of logits whole (on Metal ``argpartition``
# is a merge sort with indices over the vocabulary) to keep 4k candidates, of
# which the host keeps the best k. ``kernels/topk_select`` returns the best k
# of each row directly, in the order the host imposes (value descending, id
# ascending), with the same float32 scale. The 4k candidates exist to prove
# that no token tied with the k-th value was cut off; here one comparison
# counts the values at or above the k-th, and a row with 4k or more of them
# (the reference's own spill condition) is given back to the reference read.
# So are rows holding non-finite candidates. Every row this read serves has
# the reference's token ids and probabilities bit for bit: the probabilities
# come from the same ``logsumexp`` and ``exp`` on the same values, and the
# host half is the reference's own function.
#
# On by default. It is proven on this GPU before it serves (the kernel's own
# probe, once a process: where the model is installed, ``prove_selected_read``,
# or on the first read of a process that installed none) and its first read of
# each geometry is compared with the reference read of the same logits; a
# difference turns it off for the process and is counted. That comparison is
# made inside the read: the reference's candidates are evaluated by the same
# ``mx.eval``, so no read, the first of a geometry included, costs the host a
# second trip to the device. The launch-cut switch turns it off like any cut
# (``MTPLX_QWEN4_LAUNCH_CUTS=0`` or ``a,-topk_select``).

_SELECTED_CUT = "topk_select"
_SELECTED_OFF_TOKENS = frozenset({"0", "off", "none", "false", "no", "-" + _SELECTED_CUT})
_SELECTED: dict[str, Any] = {"verdict": None, "checked": set(), "served": 0, "declined": {}}


def selected_read_report() -> dict[str, Any]:
    """Process totals of the selected support read: reads served, reads given
    back to the reference read by reason, and why it is off if it is."""

    return {
        "served": int(_SELECTED["served"]),
        "declined": dict(_SELECTED["declined"]),
        "off_reason": _SELECTED["verdict"] or None,
    }


def _selected_decline(reason: str) -> None:
    bucket = _SELECTED["declined"]
    bucket[reason] = bucket.get(reason, 0) + 1
    return None


def _selected_switched_off() -> bool:
    raw = os.environ.get("MTPLX_QWEN4_LAUNCH_CUTS")
    return bool(raw) and any(
        token.strip().lower() in _SELECTED_OFF_TOKENS for token in raw.split(",")
    )


def prove_selected_read() -> dict[str, Any]:
    """Run the selection kernels' probe now, and report.

    Called where a model is installed, so the first sampled read of the
    process finds the verdict made and the kernels built. A read that arrives
    with nothing installed still proves them on first use. Nothing is probed
    or remembered while arrays are not made on the GPU.
    """

    from .kernels import launch_cuts

    if not _selected_switched_off() and launch_cuts.on_gpu():
        _selected_read_proven()
    return selected_read_report()


def _selected_read_proven() -> bool:
    verdict = _SELECTED["verdict"]
    if verdict is None:
        try:
            from .kernels import launch_cuts, topk_select

            if not launch_cuts.on_gpu():
                # Arrays are made on the CPU just now (a caller's choice of
                # default device, which it puts back): the sorted read serves
                # this call and nothing is remembered. The verdict is made on
                # the first read that finds arrays on the GPU. (Remembering
                # "not on the GPU" switched the read off for the rest of a
                # process that only passed through the CPU once.)
                _selected_decline("arrays are not made on the GPU")
                return False
            why = topk_select._probe()
        except Exception as exc:  # noqa: BLE001 - a probe that cannot run leaves the reference read serving
            why = f"probe raised {type(exc).__name__}: {exc}"
        verdict = _SELECTED["verdict"] = "" if why is None else str(why)
        if verdict:
            print(f"[mtplx] selected support read off, the sorted read serves: {verdict}", flush=True)
    return verdict == ""


def selected_top_k(
    logits: mx.array,
    k: int,
    temperature: float,
    *,
    check: bool = True,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """``(scaled [rows, vocab], idx [rows, k], vals [rows, k])``, lazy: the k
    best of each row as ``argpartition(-scaled, kth=k - 1)[..., :k]`` returns
    them on Metal, by selection. None when the sort has to serve.

    With ``check`` the first call of a geometry is evaluated and compared
    with the sorted statements on these logits; a caller that compares its own
    final arrays with its own reference passes ``check=False``.
    """

    if _selected_switched_off() or _SELECTED["verdict"]:
        return None
    from .kernels import topk_select

    unserved = topk_select.serves(logits, k)
    if unserved is not None:
        # "k" (more than 32 candidates wanted), "dtype" or "vocabulary".
        return _selected_decline(unserved)
    if not _selected_read_proven():
        return None
    if check:
        vocab_size = int(logits.shape[-1])
        geometry = ("top_k", vocab_size, int(k), int(logits.size) // vocab_size, str(logits.dtype))
        if geometry not in _SELECTED["checked"]:
            why = topk_select.check(logits, int(k), float(temperature))
            if why is not None:
                _selected_off(f"first read of {geometry}: {why} differed from the sorted read")
                return None
            _SELECTED["checked"].add(geometry)
    return topk_select.top_k(logits, int(k), float(temperature))


def _selected_off(why: str) -> None:
    _SELECTED["verdict"] = why
    print(f"[mtplx] selected support read off, the sorted read serves: {why}", flush=True)
    _selected_decline("first_use_differed")


def _selected_serial_support_arrays(
    logits: mx.array,
    config: SamplerConfig,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The three results of ``_sorted_serial_support_arrays``, or None when
    the reference read has to serve these logits."""

    vocab_size = int(logits.shape[-1])
    k = min(int(config.top_k), vocab_size)
    m = min(max(4 * k, k), vocab_size)
    if m <= k:
        return None
    if _metal_topk_can_serve(logits, k):
        from .kernels import metal_topk_logprobs

        rows2d = logits.reshape(-1, vocab_size)
        top_idx, top_lp, top_vals = metal_topk_logprobs.fused_topk_logprobs_with_logits(
            rows2d, int(k), temperature=float(config.temperature)
        )
        top_p_active = 0.0 < float(config.top_p) < 1.0
        if top_p_active:
            top_probs = mx.exp(top_lp)
            mx.eval(top_idx, top_vals, top_probs)
            prob_rows = np.asarray(top_probs, dtype=np.float64)
        else:
            mx.eval(top_idx, top_vals)
            prob_rows = None
        value_rows = np.asarray(top_vals, dtype=np.float32)
        if not np.isfinite(value_rows).all() or (
            prob_rows is not None and not np.isfinite(prob_rows).all()
        ):
            return _selected_decline("non_finite")
        candidates = _SerialCandidates(
            scaled=None,
            ids=np.asarray(top_idx, dtype=np.int64),
            vals=value_rows,
            probs=prob_rows,
            vocab_size=vocab_size,
            k=k,
            m=k,
        )
        token_rows, prob_rows = _serial_support_from_candidates(candidates, config)
        _SELECTED["served"] += 1
        return token_rows, prob_rows, vocab_size
    picked = selected_top_k(logits, k, config.temperature, check=False)
    if picked is None:
        return None
    scaled, top_idx, top_vals = picked
    top_p_active = 0.0 < float(config.top_p) < 1.0
    # How many values of the row reach its k-th: the reference's tie proof.
    reach = mx.sum(scaled >= top_vals[:, k - 1 : k], axis=-1)
    if top_p_active:
        log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
        top_probs = mx.exp(top_vals - log_total)
        wanted = (top_idx, top_vals, top_probs, reach)
    else:
        top_probs = None
        wanted = (top_idx, top_vals, reach)
    geometry = (vocab_size, k, int(logits.size) // vocab_size, str(logits.dtype), top_p_active)
    reference = None
    if geometry in _SELECTED["checked"]:
        mx.eval(*wanted)
    else:
        # First read of a geometry: the reference's candidates come back in
        # this same device read, so the proof costs no read of its own.
        reference = _device_serial_candidates(
            logits.reshape(-1, vocab_size).astype(mx.float32), config, alongside=wanted
        )
    prob_rows = None if top_probs is None else np.asarray(top_probs, dtype=np.float64)
    value_rows = np.asarray(top_vals, dtype=np.float32)
    if not np.isfinite(value_rows).all() or (
        prob_rows is not None and not np.isfinite(prob_rows).all()
    ):
        return _selected_decline("non_finite")
    if (np.asarray(reach) >= m).any():
        return _selected_decline("cutoff_ties")
    candidates = _SerialCandidates(
        scaled=scaled,
        ids=np.asarray(top_idx, dtype=np.int64),
        vals=value_rows,
        probs=prob_rows,
        vocab_size=vocab_size,
        k=k,
        m=k,
    )
    token_rows, prob_rows = _serial_support_from_candidates(candidates, config)
    if reference is not None:
        want_tokens, want_probs = _serial_support_from_candidates(reference, config)
        if _metal_topk_can_serve(logits, k):
            probs_ok = bool(np.allclose(want_probs, prob_rows, rtol=1e-4, atol=1e-5))
        else:
            probs_ok = want_probs.tobytes() == prob_rows.tobytes()
        if not (np.array_equal(want_tokens, token_rows) and probs_ok):
            _selected_off(f"first read of {geometry} differed from the sorted read")
            return want_tokens, want_probs, vocab_size
        _SELECTED["checked"].add(geometry)
    _SELECTED["served"] += 1
    return token_rows, prob_rows, vocab_size


# ---------------------------------------------------------------------------
# The selected read made by the verify step itself (class A)
# ---------------------------------------------------------------------------
#
# A sampled round reads the support of its verify rows right after the verify
# forward: a second trip to the GPU for a handful of launches, most of whose
# time is the trip (0.5 to 0.7 ms a round on Flash-Next on an M5 Max, 11 Nov
# 2026). The device half of the selected read above is a pure function of the
# logits and three numbers of the sampler (k, the temperature, whether top-p
# is on), so the verify step can make it itself: ``step_read`` are the same
# statements, built into the step's graph after its logits, and the step
# returns their results beside its other outputs. The compiled MLX step and
# the native executor's program (which replays whatever the step launches)
# then hand the round its support with the forward, and the host half
# (``batched_distributions_from_step_read``) is the selected read's own.
#
# Proven like the selected read: the first read of each geometry is compared
# with the read made the usual way on the same logits (token ids and
# probabilities bit for bit); a difference turns it off for the process, is
# counted, and that round and every later one read the usual way. Rows the
# selected read gives back to the sorted read (non-finite values, a tie at
# the cut-off) are given back here too. ``MTPLX_QWEN4_LAUNCH_CUTS`` with
# ``-verify_read`` (or anything that turns the selected read off) turns it
# off.

_STEP_READ_OFF_TOKENS = _SELECTED_OFF_TOKENS | {"-verify_read"}
_STEP_READ: dict[str, Any] = {"verdict": None, "checked": set(), "served": 0, "declined": {}}


def _metal_topk_sampler_enabled() -> bool:
    raw = os.environ.get("MTPLX_METAL_TOPK_SAMPLER", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _metal_topk_can_serve(logits: mx.array, k: int) -> bool:
    if not _metal_topk_sampler_enabled():
        return False
    from .kernels import metal_topk_logprobs

    return metal_topk_logprobs.supported(logits, int(k)) and (
        metal_topk_logprobs.probe_supported()
    )


def step_read_report() -> dict[str, Any]:
    """Process totals of the read made inside the verify step."""

    return {
        "served": int(_STEP_READ["served"]),
        "declined": dict(_STEP_READ["declined"]),
        "off_reason": _STEP_READ["verdict"] or None,
    }


def _step_read_decline(reason: str) -> None:
    bucket = _STEP_READ["declined"]
    bucket[reason] = bucket.get(reason, 0) + 1
    return None


def step_read_plan(config: SamplerConfig | None) -> tuple[int, float, bool] | None:
    """What a verify step needs to make this sampler's read itself:
    ``(k, temperature, top-p on)``. None when the round reads the usual way
    (greedy, no top-k, more candidates than the selection kernels return, the
    selected read off or unproven on this GPU, this read switched off)."""

    if config is None or config.temperature <= 0 or config.top_k <= 0:
        return None
    if _STEP_READ["verdict"] or _SELECTED["verdict"]:
        return None
    raw = os.environ.get("MTPLX_QWEN4_LAUNCH_CUTS")
    if raw and any(token.strip().lower() in _STEP_READ_OFF_TOKENS for token in raw.split(",")):
        return None
    k = int(config.top_k)
    if _metal_topk_sampler_enabled():
        from .kernels import metal_topk_logprobs

        if 1 <= k <= metal_topk_logprobs.MAX_TOP_K and metal_topk_logprobs.probe_supported():
            return (k, float(config.temperature), 0.0 < float(config.top_p) < 1.0)
    from .kernels import topk_select

    if not 1 <= k <= topk_select.MAX_K or not _selected_read_proven():
        return None
    return (k, float(config.temperature), 0.0 < float(config.top_p) < 1.0)


GREEDY_STEP_READ_PLAN: tuple[int, float, bool] = (-1, 0.0, False)


def greedy_step_read_plan(config: SamplerConfig | None) -> tuple[int, float, bool] | None:
    """In-step greedy argmax plan for ``temperature <= 0`` verify steps.

    Keeps ``step_read_plan(greedy)`` returning ``None`` for sampled-only callers
    while allowing verify banks to fuse ``mx.argmax`` inside the verify CB so
    greedy rounds pay zero extra post-verify argmax command buffers.
    """

    if config is None or config.temperature > 0:
        return None
    if _STEP_READ["verdict"]:
        return None
    raw = os.environ.get("MTPLX_QWEN4_LAUNCH_CUTS")
    if raw and any(token.strip().lower() in _STEP_READ_OFF_TOKENS for token in raw.split(",")):
        return None
    return GREEDY_STEP_READ_PLAN


def step_read(logits: mx.array, plan: tuple[int, float, bool]) -> tuple[mx.array, ...]:
    """The device half of the selected read of ``logits`` ([..., vocab]), lazy:
    ``(top_idx, top_vals, [top_probs], reach)``, or ``(argmax_ids,)`` for
    ``GREEDY_STEP_READ_PLAN``. Empty when the selection kernels do not take
    these logits (their type, a vocabulary too small)."""

    k, temperature, top_p_active = plan
    vocab_size = int(logits.shape[-1])
    if plan == GREEDY_STEP_READ_PLAN:
        if vocab_size <= 0:
            return ()
        rows2d = logits.reshape(-1, vocab_size)
        chosen = mx.argmax(rows2d, axis=-1).astype(mx.int32)
        bad = mx.logical_or(
            mx.any(mx.isnan(rows2d), axis=-1),
            mx.isinf(mx.max(rows2d, axis=-1)),
        )
        return (chosen, bad)
    if min(max(4 * k, k), vocab_size) <= k:
        return ()
    if _metal_topk_can_serve(logits, k):
        from .kernels import metal_topk_logprobs

        rows2d = logits.reshape(-1, vocab_size)
        top_idx, top_lp, top_vals = metal_topk_logprobs.fused_topk_logprobs_with_logits(
            rows2d, int(k), temperature=float(temperature)
        )
        # Fused 2-stage kernel resolves exact (value DESC, token_id ASC) across
        # the whole vocabulary, so cutoff ties never spill.
        reach = mx.zeros((int(rows2d.shape[0]),), dtype=mx.int32)
        if top_p_active:
            return (top_idx, top_vals, mx.exp(top_lp), reach)
        return (top_idx, top_vals, reach)
    from .kernels import topk_select

    if topk_select.serves(logits, k) is not None:
        return ()
    scaled, top_idx, top_vals = topk_select.top_k(logits, int(k), float(temperature))
    # How many values of the row reach its k-th: the reference's tie proof.
    reach = mx.sum(scaled >= top_vals[:, k - 1 : k], axis=-1)
    if top_p_active:
        log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
        return (top_idx, top_vals, mx.exp(top_vals - log_total), reach)
    return (top_idx, top_vals, reach)


def _support_from_step_read(
    arrays: tuple[mx.array, ...],
    plan: tuple[int, float, bool],
    logits: mx.array,
    config: SamplerConfig,
    rows: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Check and decode the device read with the sampler's original support arithmetic."""

    if _STEP_READ["verdict"] or step_read_plan(config) != tuple(plan):
        return None
    k, _temperature, top_p_active = plan
    if len(arrays) != (4 if top_p_active else 3):
        return None
    vocab_size = int(logits.shape[-1])
    total_rows = int(logits.size) // vocab_size
    rows = int(rows)
    if not 0 < rows <= total_rows or int(arrays[0].shape[0]) != total_rows:
        return None
    m = min(max(4 * k, k), vocab_size)
    top_idx, top_vals = arrays[0], arrays[1]
    reach = arrays[-1]
    prob_rows = (
        np.asarray(arrays[2], dtype=np.float64)[:rows] if top_p_active else None
    )
    value_rows = np.asarray(top_vals, dtype=np.float32)[:rows]
    if not np.isfinite(value_rows).all() or (
        prob_rows is not None and not np.isfinite(prob_rows).all()
    ):
        return _step_read_decline("non_finite")
    if (np.asarray(reach)[:rows] >= m).any():
        return _step_read_decline("cutoff_ties")
    candidates = _SerialCandidates(
        scaled=None,  # (read only for a tie at the cut-off, given back above)
        ids=np.asarray(top_idx, dtype=np.int64)[:rows],
        vals=value_rows,
        probs=prob_rows,
        vocab_size=vocab_size,
        k=k,
        m=k,
    )
    token_rows, prob_rows = _serial_support_from_candidates(candidates, config)
    geometry = (vocab_size, k, rows, total_rows, str(logits.dtype), top_p_active)
    if geometry not in _STEP_READ["checked"]:
        # First read of a geometry: the same rows read the usual way (a
        # check, so it is not counted as a read served).
        usual = logits.reshape(total_rows, vocab_size)[:rows]
        served_before = _SELECTED["served"]
        want_tokens, want_probs, _ = _device_serial_support_arrays(usual, config)
        _SELECTED["served"] = served_before
        if _metal_topk_can_serve(logits, k):
            probs_ok = bool(np.allclose(want_probs, prob_rows, rtol=1e-4, atol=1e-5))
        else:
            probs_ok = want_probs.tobytes() == prob_rows.tobytes()
        if not (np.array_equal(want_tokens, token_rows) and probs_ok):
            _STEP_READ["verdict"] = f"first read of {geometry} differed from the usual read"
            print(
                "[mtplx] verify-step support read off, the usual read serves: "
                + _STEP_READ["verdict"],
                flush=True,
            )
            _step_read_decline("first_use_differed")
            return None
        _STEP_READ["checked"].add(geometry)
    return token_rows, prob_rows, vocab_size


def batched_distributions_from_step_read(
    arrays: tuple[mx.array, ...], plan: tuple[int, float, bool], logits: mx.array,
    config: SamplerConfig, rows: int,
) -> BatchedSparseDistributions | None:
    """The fixed-width reader's normalized matrix, or None when the ordinary read must serve."""
    support = _support_from_step_read(arrays, plan, logits, config, rows)
    if support is None:
        return None
    token_rows, prob_rows, vocab_size = support
    try:
        batch = BatchedSparseDistributions._from_execution_arrays(
            token_rows, prob_rows, vocab_size=vocab_size
        )
    except FloatingPointError:
        return _step_read_decline("floating_point")
    _STEP_READ["served"] += 1
    return batch


def sparse_distributions_from_step_read(arrays, plan, logits, config):
    """Independent solo distributions from a joint program's checked device read."""
    rows = int(logits.size) // int(logits.shape[-1])
    support = _support_from_step_read(arrays, plan, logits, config, rows)
    if support is None:
        return None
    ids, probs, vocab_size = support
    values = [_serial_row_distribution(i, p, vocab_size) for i, p in zip(ids, probs, strict=True)]
    if any(value is None for value in values):
        return _step_read_decline("floating_point")
    _STEP_READ["served"] += 1
    return values


def row_distribution_from_step_read(
    arrays: tuple[mx.array, ...],
    plan: tuple[int, float, bool],
    config: SamplerConfig,
    vocab_size: int,
    logits_dtype: Any,
) -> SparseDistribution | None:
    """``sparse_distribution_from_mlx_logits`` of one row, from ``step_read``
    arrays a program made on that row (the draft step's own read).

    The selected read's host half on the selected read's device statements,
    so the distribution is the one the separate read gives, bit for bit. None
    when the row has to be read the usual way: the plan is not this sampler's,
    the read is off, this read's geometry has not had its first-use proof yet
    (the usual read of the same geometry makes it), or the row is one the
    selected read gives back (non-finite values, a tie at the cut-off).
    """

    if _STEP_READ["verdict"] or _SELECTED["verdict"] or step_read_plan(config) != tuple(plan):
        return None
    k, _temperature, top_p_active = plan
    if len(arrays) != (4 if top_p_active else 3) or int(arrays[0].shape[0]) != 1:
        return None
    # The usual one-row read of these logits proves its geometry on its first
    # read (``_selected_serial_support_arrays``); this read serves only after.
    if (int(vocab_size), int(k), 1, str(logits_dtype), top_p_active) not in _SELECTED["checked"]:
        return None
    m = min(max(4 * k, k), int(vocab_size))
    prob_rows = np.asarray(arrays[2], dtype=np.float64) if top_p_active else None
    value_rows = np.asarray(arrays[1], dtype=np.float32)
    if not np.isfinite(value_rows).all() or (prob_rows is not None and not np.isfinite(prob_rows).all()):
        return _selected_decline("non_finite")
    if (np.asarray(arrays[-1]) >= m).any():
        return _selected_decline("cutoff_ties")
    candidates = _SerialCandidates(
        scaled=None,  # (read only for a tie at the cut-off, given back above)
        ids=np.asarray(arrays[0], dtype=np.int64),
        vals=value_rows,
        probs=prob_rows,
        vocab_size=int(vocab_size),
        k=int(k),
        m=int(k),
    )
    token_rows, prob_rows = _serial_support_from_candidates(candidates, config)
    distribution = _serial_row_distribution(token_rows[0], prob_rows[0], int(vocab_size))
    if distribution is not None:
        _SELECTED["served"] += 1
    return distribution


def _device_serial_support_arrays_relaxed_ties(
    logits: mx.array,
    config: SamplerConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Serial support without the 4k cutoff-tie proof superset.

    The selected top-k set may differ only when multiple vocabulary rows tie
    exactly at the cutoff. Probability arithmetic, support ordering, nucleus
    filtering, and the host RNG remain unchanged.
    """
    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    vocab_size = int(rows.shape[-1])
    k = min(int(config.top_k), vocab_size)
    scaled = rows * (1.0 / float(config.temperature))

    cand_idx = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:, :k]
    cand_vals = mx.take_along_axis(scaled, cand_idx, axis=-1)
    top_p_active = 0.0 < float(config.top_p) < 1.0
    if top_p_active:
        log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
        cand_probs = mx.exp(cand_vals - log_total)
        mx.eval(cand_idx, cand_vals, cand_probs)
        prob_rows = np.asarray(cand_probs, dtype=np.float64)
    else:
        mx.eval(cand_idx, cand_vals)
        prob_rows = None
    token_rows = np.asarray(cand_idx, dtype=np.int64)
    value_rows = np.asarray(cand_vals, dtype=np.float32)

    order = np.lexsort((token_rows, -value_rows), axis=1)
    token_rows = np.take_along_axis(token_rows, order, axis=1)
    value_rows = np.take_along_axis(value_rows, order, axis=1)
    if prob_rows is not None:
        prob_rows = np.take_along_axis(prob_rows, order, axis=1)
        cumulative_before = np.concatenate(
            (
                np.zeros((prob_rows.shape[0], 1), dtype=np.float64),
                np.cumsum(prob_rows[:, :-1], axis=1),
            ),
            axis=1,
        )
        prob_rows = np.where(
            cumulative_before < float(config.top_p), prob_rows, 0.0
        )
    else:
        vals64 = value_rows.astype(np.float64)
        vals64 -= np.max(vals64, axis=1, keepdims=True)
        prob_rows = np.exp(vals64)
        prob_rows /= np.sum(prob_rows, axis=1, keepdims=True)

    return token_rows, prob_rows, vocab_size


def _serial_row_distribution(
    token_ids: np.ndarray,
    probs: np.ndarray,
    vocab_size: int,
) -> SparseDistribution | None:
    """One SparseDistribution from a serial support row; None on bad mass."""
    keep = probs > 0
    kept_ids = token_ids[keep]
    kept_probs = probs[keep]
    total = kept_probs.sum()
    if not np.isfinite(total) or total <= 0:
        return None
    order = np.argsort(kept_ids)
    kept_ids = kept_ids[order]
    kept_probs = kept_probs[order] / total
    return SparseDistribution(kept_ids, kept_probs, vocab_size)


_TOP_K0_PROBE_CAP = 512
_TOP_K0_WIDE_CAP = 8192


def sparse_distribution_from_compact_candidates(
    cand_ids: mx.array,
    cand_logits: mx.array,
    config: SamplerConfig,
    vocab_size: int,
) -> SparseDistribution | None:
    """Build an exact ``SparseDistribution`` from compact on-device shortlist candidates.

    Transfers only ``K`` candidate IDs and logits (e.g. ``K=64``, 512 bytes)
    instead of the full vocabulary row, supporting ``top_k=0``, ``top_p``,
    and ``min_p > 0`` with exact host-reference probability semantics.
    """
    if config.temperature <= 0:
        return None
    ids_1d = cand_ids.reshape(-1)
    vals_1d = cand_logits.reshape(-1).astype(mx.float32)
    mx.eval(ids_1d, vals_1d)
    ids_np = np.asarray(ids_1d, dtype=np.int64)
    vals_np = np.asarray(vals_1d, dtype=np.float64)
    if ids_np.size == 0:
        return None
    valid = (ids_np >= 0) & (ids_np < int(vocab_size))
    if not np.any(valid):
        return None
    ids_np = ids_np[valid]
    vals_np = vals_np[valid]
    if not np.isfinite(vals_np).any() or np.isnan(vals_np).any() or np.isposinf(vals_np).any():
        return None

    # Deduplicate any repeated shortlist IDs conservatively by keeping the highest logit.
    order = np.lexsort((ids_np, -vals_np))
    ids_np = ids_np[order]
    vals_np = vals_np[order]
    if ids_np.size > 1:
        _, first_idx = np.unique(ids_np, return_index=True)
        if first_idx.size < ids_np.size:
            keep_u = np.zeros(ids_np.shape[0], dtype=bool)
            keep_u[first_idx] = True
            ids_np = ids_np[keep_u]
            vals_np = vals_np[keep_u]

    scaled = vals_np / float(config.temperature)
    shifted = scaled - float(scaled[0])
    raw_probs = np.exp(shifted)
    total_raw = float(raw_probs.sum())
    if not np.isfinite(total_raw) or total_raw <= 0.0:
        return None
    probs = raw_probs / total_raw

    top_p = float(config.top_p)
    if 0.0 < top_p < 1.0:
        cum_before = np.concatenate(([0.0], np.cumsum(probs[:-1], dtype=np.float64)))
        probs = np.where(cum_before < top_p, probs, 0.0)
        probs[0] = raw_probs[0] / total_raw

    top_k = int(config.top_k or 0)
    if 0 < top_k < probs.shape[0]:
        probs[top_k:] = 0.0

    min_p = float(getattr(config, "min_p", 0.0) or 0.0)
    if min_p > 0.0:
        p_max = float(probs.max())
        if p_max > 0.0:
            probs = np.where(probs >= min_p * p_max, probs, 0.0)
            if not np.any(probs > 0.0):
                probs[0] = 1.0

    return _serial_row_distribution(ids_np, probs, int(vocab_size))


def _device_top_k0_sparse_distribution(
    logits: mx.array,
    config: SamplerConfig,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
) -> SparseDistribution | None:
    """On-device exact sparse distribution for ``top_k <= 0`` (e.g. ``min_p > 0``).

    Avoids copying full 262K FP32 logit rows to NumPy by counting the active
    support on-device and transferring only the top ``K`` candidates (``<= 512``
    common case, widened up to 8192 for flat tails). Returns ``None`` on
    non-finite rows (so host raises ``NonFiniteLogitsError``) or genuinely
    dense supports exceeding ``_TOP_K0_WIDE_CAP``.

    The device's float32 penalty only picks the candidates; their
    probabilities use the host's float64 penalty.
    """
    raw = logits.reshape(-1).astype(mx.float32)
    row = apply_penalties_mlx(
        raw,
        token_counts,
        config.presence_penalty,
        config.frequency_penalty,
        penalty_overlay=penalty_overlay,
    )
    vocab_size = int(row.shape[-1])
    if vocab_size <= 0:
        return None

    temperature = float(config.temperature)
    min_p = float(getattr(config, "min_p", 0.0) or 0.0)
    top_p = float(config.top_p)
    top_p_active = 0.0 < top_p < 1.0

    def scaled_f64(ids: mx.array, values: mx.array) -> np.ndarray:
        vals = np.asarray(values, dtype=np.float64)
        if row is not raw:
            at = {int(token): i for i, token in enumerate(np.asarray(ids))}
            vals = apply_penalties(
                vals,
                {at[t]: c for t, c in (token_counts or {}).items() if t in at},
                config.presence_penalty,
                config.frequency_penalty,
                penalty_overlay={at[t]: v for t, v in (penalty_overlay or {}).items() if t in at},
            )
        return vals / temperature

    scaled = row * (1.0 / temperature)
    max_s = mx.max(scaled)
    bad = mx.logical_or(
        mx.any(mx.isnan(row)),
        mx.logical_or(mx.isposinf(max_s), mx.isneginf(max_s)),
    )
    shifted = scaled - max_s
    exp_s = mx.exp(shifted)
    if min_p > 0.0:
        # Tokens failing exp(s - max_s) < min_p cannot survive min_p (even after
        # top_p renormalization, since p_max is invariant to tail pruning).
        # Include a small 1-ULP safety cushion so float32 vs float64 boundary
        # comparisons never drop a borderline candidate before exact float64 filtering.
        thresh_f32 = mx.array(min_p * (1.0 - 1e-5), dtype=mx.float32)
        keep_mask = exp_s >= thresh_f32
    else:
        keep_mask = exp_s > 0.0
    n_keep = mx.sum(keep_mask.astype(mx.int32))
    k_probe = min(_TOP_K0_PROBE_CAP, vocab_size)
    if k_probe < vocab_size:
        cand_idx = mx.argpartition(-scaled, kth=k_probe - 1)[:k_probe]
    else:
        cand_idx = mx.arange(vocab_size, dtype=mx.uint32)
    cand_raw = raw[cand_idx]
    if top_p_active:
        log_z = mx.logsumexp(scaled, axis=-1)
        mx.eval(bad, n_keep, max_s, cand_idx, cand_raw, log_z)
        log_z_f64 = float(log_z.item())
    else:
        mx.eval(bad, n_keep, max_s, cand_idx, cand_raw)
        log_z_f64 = 0.0

    if bool(bad.item()):
        return None

    kept_cnt = int(n_keep.item())
    if kept_cnt <= 0:
        return None
    if kept_cnt > k_probe:
        probe_covers_top_p = False
        if top_p_active:
            probe_vals_np = scaled_f64(cand_idx, cand_raw)
            probe_probs = np.exp(probe_vals_np - log_z_f64)
            probe_mass_before_last = float(np.sum(probe_probs) - float(np.min(probe_probs)))
            probe_covers_top_p = (
                np.isfinite(probe_mass_before_last) and probe_mass_before_last >= top_p
            )
        if not probe_covers_top_p:
            if kept_cnt > min(_TOP_K0_WIDE_CAP, vocab_size):
                if not top_p_active:
                    return None
                k_wide = min(_TOP_K0_WIDE_CAP, vocab_size)
            else:
                k_wide = min(kept_cnt, vocab_size)
            if k_wide < vocab_size:
                cand_idx = mx.argpartition(-scaled, kth=k_wide - 1)[:k_wide]
            else:
                cand_idx = mx.arange(vocab_size, dtype=mx.uint32)
            cand_raw = raw[cand_idx]
            mx.eval(cand_idx, cand_raw)
            if top_p_active and kept_cnt > k_wide:
                wide_vals_np = scaled_f64(cand_idx, cand_raw)
                wide_probs = np.exp(wide_vals_np - log_z_f64)
                wide_mass_before_last = float(np.sum(wide_probs) - float(np.min(wide_probs)))
                if not (np.isfinite(wide_mass_before_last) and wide_mass_before_last >= top_p):
                    return None

    ids_np = np.asarray(cand_idx, dtype=np.int64)
    vals_np = scaled_f64(cand_idx, cand_raw)
    order = np.lexsort((ids_np, -vals_np))
    ids_np = ids_np[order]
    vals_np = vals_np[order]

    max_v = float(vals_np[0])
    if top_p_active:
        probs = np.exp(vals_np - log_z_f64)
        cum_before = np.concatenate(([0.0], np.cumsum(probs[:-1], dtype=np.float64)))
        probs = np.where(cum_before < top_p, probs, 0.0)
        if probs[0] <= 0.0:
            probs[0] = 1.0
    else:
        probs = np.exp(vals_np - max_v)

    if min_p > 0.0:
        p_max = float(probs.max())
        if p_max > 0.0:
            probs = np.where(probs >= min_p * p_max, probs, 0.0)
            if not np.any(probs > 0.0):
                probs[0] = 1.0

    return _serial_row_distribution(ids_np, probs, vocab_size)


def sparse_distribution_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
) -> SparseDistribution | None:
    """Return an exact sparse distribution for top-p, top-k, and min-p sampling.

    For ``top_k > 0`` (e.g. Qwen ``top_k=20``), selection and RNG ordering match
    the dense host reference on the serial device lane. For ``top_k <= 0`` (e.g.
    Mistral 5 Nano ``top_k=0, min_p=0.005``), filters support on-device without
    copying full 262K logit rows to NumPy.

    ``token_counts`` (completion tokens seen so far, scoped by the caller) applies
    the additive presence/frequency penalty to the raw logits BEFORE the
    temperature divide (a no-op when penalties are 0).
    ``penalty_overlay`` is the Loop Guard's sparse steering map, applied at the
    same raw-logit stage.
    """

    if config.temperature <= 0:
        return None
    if config.top_k <= 0:
        return _device_top_k0_sparse_distribution(
            logits, config, token_counts=token_counts, penalty_overlay=penalty_overlay
        )

    penalized = apply_penalties_mlx(
        logits.reshape(-1),
        token_counts,
        config.presence_penalty,
        config.frequency_penalty,
        penalty_overlay=penalty_overlay,
    )
    row = penalized.astype(mx.float32)
    # The read takes the row as the model made it and casts it itself.
    token_rows, prob_rows, vocab_size = _device_serial_support_arrays(penalized, config)
    dist = _serial_row_distribution(token_rows[0], prob_rows[0], vocab_size)
    if dist is not None:
        min_p = float(getattr(config, "min_p", 0.0) or 0.0)
        if min_p > 0.0:
            dist = min_p_filter(dist, min_p)
        return dist
    # Non-finite mass (NaN/inf logits): the host reference raises
    # NonFiniteLogitsError with the row's census.
    mx.eval(row)
    return _host_sparse_distribution(np.asarray(row, dtype=np.float32), config)


def sparse_distribution_from_mlx_logits_relaxed_ties(
    logits: mx.array,
    config: SamplerConfig,
) -> SparseDistribution | None:
    """Return the serial distribution while permitting cutoff tie flips."""
    if config.temperature <= 0 or config.top_k <= 0:
        return None
    row = logits.reshape(-1).astype(mx.float32)
    token_rows, prob_rows, vocab_size = (
        _device_serial_support_arrays_relaxed_ties(row, config)
    )
    dist = _serial_row_distribution(token_rows[0], prob_rows[0], vocab_size)
    if dist is not None:
        return dist
    mx.eval(row)
    return _host_sparse_distribution(np.asarray(row, dtype=np.float32), config)


#: Merge-sort scratch MLX's Metal ``argpartition`` allocates per element of
#: its input: it sorts the whole axis, and the multi-block sort holds two
#: value and two uint32 index buffers of the full input
#: (``mlx/backend/metal/sort.cpp``, ``multi_block_sort``), 16 bytes at
#: float32.
_ARGPARTITION_SCRATCH_BYTES_PER_ELEMENT = 16
#: Bound on that scratch for one chunk of a block read: 32 MiB is 8 rows of
#: the 248,320-entry Qwen 3.5+ vocabulary (3.79 MiB a row), against 91 MiB
#: for a whole 24-row copy block.
_BLOCK_READ_SCRATCH_BYTES = 32 * 2**20


def _block_read_chunk_rows(vocab_size: int) -> int:
    """Rows read from the device together, from the sort scratch budget."""

    per_row = _ARGPARTITION_SCRATCH_BYTES_PER_ELEMENT * max(1, int(vocab_size))
    return max(1, _BLOCK_READ_SCRATCH_BYTES // per_row)


class SparseDistributionRows:
    """Exact per-row sparse distributions for a block of logit rows.

    Row ``i`` is the distribution ``sparse_distribution_from_mlx_logits``
    returns for ``logits[i]`` with no penalties, bit for bit. The device work
    is done a chunk of rows at a time (``_block_read_chunk_rows``: 8 rows at
    the Qwen 3.5+ vocabulary), when the caller first reaches a row of the
    chunk: one host-device round trip per chunk instead of one per row, a
    sort scratch that stays under ``_BLOCK_READ_SCRATCH_BYTES`` on every
    Mac, and nothing built for the chunks past a caller that stops early.
    Everything the device computes is row-local (the float32 cast, the scale
    and the gathers are element-wise, ``argpartition`` sorts each row on its
    own, and ``logsumexp`` reduces each row in its own threadgroup with a
    kernel chosen by the row length alone), so a row read inside a chunk
    carries the same candidates as its one-row read.

    The host arithmetic runs for the row being read only, with the per-row
    reader's own statements on a one-row slice: a row the caller never
    reaches cannot warn or raise, and a row it does reach behaves exactly as
    under the per-row reader, including the host fallback (and its
    ``NonFiniteLogitsError``) for a row whose device mass is not finite.
    Rows are indexed from 0 to ``len(self) - 1``.
    """

    __slots__ = ("_logits", "_config", "_chunk_rows", "_chunk_index", "_chunk")

    def __init__(self, logits: mx.array, config: SamplerConfig) -> None:
        self._logits = logits.reshape(-1, logits.shape[-1])
        self._config = config
        self._chunk_rows = _block_read_chunk_rows(int(self._logits.shape[-1]))
        # Only the chunk being walked is held: a caller reads rows in order.
        self._chunk_index = -1
        self._chunk: _SerialCandidates | None = None

    def __len__(self) -> int:
        return int(self._logits.shape[0])

    def __getitem__(self, index: int) -> SparseDistribution:
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(f"row {index} of {len(self)}")
        chunk_index, row = divmod(index, self._chunk_rows)
        if chunk_index != self._chunk_index or self._chunk is None:
            start = chunk_index * self._chunk_rows
            rows = self._logits[start : start + self._chunk_rows].astype(mx.float32)
            self._chunk = _device_serial_candidates(rows, self._config)
            self._chunk_index = chunk_index
        candidates = self._chunk.row(row)
        token_rows, prob_rows = _serial_support_from_candidates(
            candidates, self._config
        )
        dist = _serial_row_distribution(
            token_rows[0], prob_rows[0], candidates.vocab_size
        )
        if dist is not None:
            return dist
        # Non-finite mass: the per-row reader's host fallback, on this row.
        host_row = self._logits[index].astype(mx.float32)
        mx.eval(host_row)
        return _host_sparse_distribution(
            np.asarray(host_row, dtype=np.float32), self._config
        )


def sparse_distribution_rows_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
) -> SparseDistributionRows | None:
    """Per-row exact sparse distributions read a chunk at a time, or None.

    None exactly where ``sparse_distribution_from_mlx_logits`` returns None
    (greedy, or no top-k), so a caller falls back to its per-row reader there.
    """

    if config.temperature <= 0 or config.top_k <= 0:
        return None
    return SparseDistributionRows(logits, config)


def sparse_distributions_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
) -> list[SparseDistribution] | None:
    """Return exact sparse distributions for a batch of logit rows.

    This is the batched equivalent of ``sparse_distribution_from_mlx_logits``.
    It shares one MLX materialization boundary across rows and then applies the
    exact host reference arithmetic to each row.
    """

    if config.temperature <= 0 or config.top_k <= 0:
        return None

    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    token_rows, prob_rows, vocab_size = _device_serial_support_arrays(logits, config)
    host_rows: np.ndarray | None = None
    distributions: list[SparseDistribution] = []
    for index in range(token_rows.shape[0]):
        dist = _serial_row_distribution(
            token_rows[index], prob_rows[index], vocab_size
        )
        if dist is None:
            if host_rows is None:
                mx.eval(rows)
                host_rows = np.asarray(rows, dtype=np.float32)
            dist = _host_sparse_distribution(host_rows[index], config)
        distributions.append(dist)
    return distributions


def batched_sparse_distributions_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
) -> BatchedSparseDistributions | None:
    """Return batched sparse distributions without per-row Python objects."""

    if config.temperature <= 0 or config.top_k <= 0:
        return None

    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    vocab_size = int(rows.shape[-1])
    k = min(int(config.top_k), vocab_size)
    if k <= 0:
        return None
    token_rows, prob_rows, _ = _device_serial_support_arrays(logits, config)
    try:
        return BatchedSparseDistributions._from_execution_arrays(
            token_rows, prob_rows, vocab_size=vocab_size
        )
    except FloatingPointError:
        pass
    mx.eval(rows)
    distributions = [
        _host_sparse_distribution(row, config)
        for row in np.asarray(rows, dtype=np.float32)
    ]
    token_rows = np.full((len(distributions), k), -1, dtype=np.int64)
    prob_rows = np.zeros((len(distributions), k), dtype=np.float64)
    for row_index, distribution in enumerate(distributions):
        width = int(distribution.token_ids.shape[0])
        token_rows[row_index, :width] = distribution.token_ids
        prob_rows[row_index, :width] = distribution.probs
    return BatchedSparseDistributions(token_rows, prob_rows, vocab_size=vocab_size)


def sample_token_ids_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
    *,
    key: mx.array | None = None,
) -> mx.array | None:
    """Sample token ids on-device with the same top-k/top-p semantics.

    This is for exact target-prefix verification paths that need sampled target
    ids, not p/q residual distributions. It keeps the small-support sampling on
    MLX and returns one token id per input row.

    ``key`` is the draw's MLX random key. A decode loop passes one made from
    its request's seeded generator (``device_sample_key``): without it the
    draw comes from MLX's process-wide generator, which MLX seeds from the
    clock, so two processes never draw the same tokens for the same seed.
    """

    if config.temperature <= 0:
        return mx.argmax(logits, axis=-1)

    rows = logits.astype(mx.float32) / float(config.temperature)
    vocab_size = int(rows.shape[-1])
    if config.top_k <= 0:
        if 0 < config.top_p < 1.0:
            return None
        return mx.random.categorical(rows, key=key)

    k = min(int(config.top_k), vocab_size)
    if k <= 0:
        return None
    if 0 < config.top_p < 1.0 and k > MAX_DEVICE_TOP_K_ORDER:
        raise ValueError(
            "device top-p sampling requires top_k <= "
            f"{MAX_DEVICE_TOP_K_ORDER}"
        )

    top_idx, top_vals = _deterministic_mlx_top_k_support(rows, k)

    if 0 < config.top_p < 1.0:
        top_idx, top_vals = _order_bounded_mlx_top_k_support(top_idx, top_vals)
        log_total = mx.logsumexp(rows, axis=-1, keepdims=True)
        top_probs = mx.exp(top_vals - log_total)
        higher_mass = mx.cumsum(top_probs, axis=-1) - top_probs
        first = mx.arange(k) == 0
        keep = (higher_mass < float(config.top_p)) | first
        top_vals = mx.where(keep, top_vals, -float("inf"))
    else:
        vocab_order = mx.argsort(top_idx, axis=-1)
        top_idx = mx.take_along_axis(top_idx, vocab_order, axis=-1)
        top_vals = mx.take_along_axis(top_vals, vocab_order, axis=-1)

    sampled_offsets = mx.random.categorical(top_vals, key=key)
    return mx.take_along_axis(top_idx, sampled_offsets[..., None], axis=-1)[..., 0]


def device_sample_key(rng: np.random.Generator, config: SamplerConfig) -> mx.array | None:
    """The MLX key for one on-device draw, taken from a request's seeded host
    generator, so a request's seed fixes its device-sampled tokens in any
    process; None for a greedy sampler, which draws nothing."""

    if config.temperature <= 0:
        return None
    return mx.random.key(int(rng.integers(0, 2**31 - 1)))


# ---------------------------------------------------------------------------
# MTPLX v3 Counter-Based GPU Sampler & Full-Support Residual Sampler (Class B)
# ---------------------------------------------------------------------------
#
# Keyed strictly by ``(seed, token_position, draw_index[, substream])`` using
# stateless Philox-4x32-10 with strictly row-independent 1-threadgroup-per-row
# Metal kernels. Sampling output is 100% invariant to batch size (B=1..16+)
# and speculative round width/shape (W=1..32). Residual sampling always runs
# over the full target vocabulary support ``norm(max(0, p_target - p_draft))``
# and never truncates to draft top-k candidates.

_V3_PHILOX_M0 = 0xD2511F53
_V3_PHILOX_M1 = 0xCD9E8D57
_V3_PHILOX_W0 = 0x9E3779B9
_V3_PHILOX_W1 = 0xBB67AE85

_V3_PHILOX_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline uint4 mtplx_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(M0, ctr.x);
        uint lo0 = M0 * ctr.x;
        uint hi1 = mulhi(M1, ctr.z);
        uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline float mtplx_u32_to_uniform_f32(uint r0) {
    return float(r0 >> 8u) * (1.0f / 16777216.0f);
}
"""

_V3_METAL_COMMON_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _on_metal_gpu() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


@lru_cache(maxsize=1)
def _v3_philox_u32x4_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_philox4x32_10_u32x4",
        input_names=["seeds", "positions", "draws", "substreams", "count_arr"],
        output_names=["out"],
        header=_V3_PHILOX_HEADER,
        source="""
        const uint i = thread_position_in_grid.x;
        const uint n = count_arr[0];
        if (i >= n) return;
        const ulong s = seeds[i];
        const ulong p = positions[i];
        const uint d = draws[i];
        const uint sub = substreams[i];
        const uint4 r = mtplx_philox4x32_10(
            uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
            uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
        );
        const size_t base = (size_t)i * 4u;
        out[base + 0u] = r.x;
        out[base + 1u] = r.y;
        out[base + 2u] = r.z;
        out[base + 3u] = r.w;
        """,
    )


@lru_cache(maxsize=1)
def _v3_philox_uniform_f32_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_philox4x32_10_uniform_f32",
        input_names=["seeds", "positions", "draws", "substreams", "count_arr"],
        output_names=["out"],
        header=_V3_PHILOX_HEADER,
        source="""
        const uint i = thread_position_in_grid.x;
        const uint n = count_arr[0];
        if (i >= n) return;
        const ulong s = seeds[i];
        const ulong p = positions[i];
        const uint d = draws[i];
        const uint sub = substreams[i];
        const uint4 r = mtplx_philox4x32_10(
            uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
            uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
        );
        out[i] = mtplx_u32_to_uniform_f32(r.x);
        """,
    )


@lru_cache(maxsize=1)
def _v3_grammar_bitmask_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_apply_grammar_bitmask",
        input_names=["logits", "bitmask", "params"],
        output_names=["out"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint vocab = params[0];
        const uint words = params[1];
        if (col >= vocab) return;
        const uint word = bitmask[(size_t)row * words + (col >> 5u)];
        const bool allowed = ((word >> (col & 31u)) & 1u) != 0u;
        const size_t off = (size_t)row * vocab + col;
        out[off] = allowed ? logits[off] : -INFINITY;
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_argmax_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_argmax_det",
        input_names=["logits", "vocab_arr"],
        output_names=["best_id", "best_val", "status"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_val[256];
        threadgroup uint s_idx[256];
        threadgroup uint s_bad[256];

        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        uint lbad = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isnan(x) || (isinf(x) && x > 0.0f)) {
                lbad = 1u;
            } else if (isfinite(x)) {
                if (li == 0xFFFFFFFFu || x > lv || (x == lv && j < li)) {
                    lv = x;
                    li = j;
                }
            }
        }
        s_val[tid] = lv;
        s_idx[tid] = li;
        s_bad[tid] = lbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const uint oi = s_idx[tid + stride];
                const uint ob = s_bad[tid + stride];
                s_bad[tid] |= ob;
                if (oi != 0xFFFFFFFFu) {
                    const uint ci = s_idx[tid];
                    const float cv = s_val[tid];
                    if (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci)) {
                        s_val[tid] = ov;
                        s_idx[tid] = oi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            if (s_bad[0] != 0u || s_idx[0] == 0xFFFFFFFFu) {
                status[row] = 1u;
                best_id[row] = -1;
                best_val[row] = NAN;
            } else {
                status[row] = 0u;
                best_id[row] = int(s_idx[0]);
                best_val[row] = s_val[0];
            }
        }
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_softmax_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_softmax_check",
        input_names=["logits", "inv_temp", "vocab_arr"],
        output_names=["probs", "row_max_out", "row_lse_out", "status"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const float scale = inv_temp[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_buf[256];
        threadgroup uint s_bad[256];

        float lmax = -INFINITY;
        uint lbad = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isnan(x) || (isinf(x) && x > 0.0f)) {
                lbad = 1u;
            } else if (isfinite(x)) {
                lmax = max(lmax, x);
            }
        }
        s_buf[tid] = lmax;
        s_bad[tid] = lbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] = max(s_buf[tid], s_buf[tid + stride]);
                s_bad[tid] |= s_bad[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float rmax = s_buf[0];
        const uint rbad = s_bad[0];
        // Slot 0 takes a sum next: no thread may still be about to read the maximum there.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rbad != 0u || !isfinite(rmax)) {
            for (uint j = tid; j < vocab; j += 256u) {
                probs[base + j] = 0.0f;
            }
            if (tid == 0u) {
                row_max_out[row] = NAN;
                row_lse_out[row] = NAN;
                status[row] = 1u;
            }
            return;
        }

        float lsum = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isfinite(x)) {
                lsum += exp((x - rmax) * scale);
            }
        }
        s_buf[tid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float rsum = s_buf[0];
        if (!(rsum > 0.0f) || !isfinite(rsum)) {
            for (uint j = tid; j < vocab; j += 256u) {
                probs[base + j] = 0.0f;
            }
            if (tid == 0u) {
                row_max_out[row] = rmax;
                row_lse_out[row] = NAN;
                status[row] = 1u;
            }
            return;
        }

        const float inv_sum = 1.0f / rsum;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            probs[base + j] = isfinite(x) ? (exp((x - rmax) * scale) * inv_sum) : 0.0f;
        }
        if (tid == 0u) {
            row_max_out[row] = rmax;
            row_lse_out[row] = rmax * scale + log(rsum);
            status[row] = 0u;
        }
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_min_p_renorm_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_min_p_renorm",
        input_names=["probs", "min_p_arr", "vocab_arr"],
        output_names=["out_probs", "support_size"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const float min_p = min_p_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_buf[256];
        threadgroup uint s_cnt[256];

        float lmax = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            lmax = max(lmax, probs[base + j]);
        }
        s_buf[tid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] = max(s_buf[tid], s_buf[tid + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float pmax = s_buf[0];
        // Slot 0 takes a sum next: no thread may still be about to read the maximum there.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float thresh = min_p * pmax;

        float lsum = 0.0f;
        uint lcnt = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float p = probs[base + j];
            const bool keep = (p > 0.0f) && (min_p <= 0.0f || p >= thresh);
            if (keep) {
                lsum += p;
                lcnt += 1u;
            }
        }
        s_buf[tid] = lsum;
        s_cnt[tid] = lcnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float rsum = s_buf[0];
        const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float p = probs[base + j];
            const bool keep = (p > 0.0f) && (min_p <= 0.0f || p >= thresh);
            out_probs[base + j] = keep ? (p * inv_sum) : 0.0f;
        }
        if (tid == 0u) {
            support_size[row] = s_cnt[0];
        }
        """,
    )


@lru_cache(maxsize=1)
def _v3_sort_key64_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_prob_sort_key64",
        input_names=["probs", "vocab_arr"],
        output_names=["keys"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        if (col >= vocab) return;
        const size_t off = (size_t)row * vocab + col;
        const float p = probs[off];
        uint bits = as_type<uint>(p);
        if ((bits << 1u) == 0u) {
            bits = 0u;
        }
        const uint inv_bits = ~bits;
        keys[off] = (ulong(inv_bits) << 32) | ulong(col);
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_filter_renorm_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_filter_renorm",
        input_names=["probs", "order", "params_u32", "params_f32"],
        output_names=["out_probs", "support_size"],
        header=_V3_METAL_COMMON_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = params_u32[0];
        const uint top_k = params_u32[1];
        const float top_p = params_f32[0];
        const float min_p = params_f32[1];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup float s_buf[256];
        threadgroup uint s_cnt[256];

        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        const float p_max = probs[base + order[base + 0u]];

        float running_cum = 0.0f;
        float local_sum = 0.0f;
        uint local_cnt = 0u;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint rank = chunk + tid;
            const uint tok = (rank < vocab) ? order[base + rank] : 0u;
            const float p = (rank < vocab) ? probs[base + tok] : 0.0f;

            const float lane_scan = simd_prefix_inclusive_sum(p);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint w = 0u; w < 8u; ++w) {
                    s_woff[w] = acc;
                    acc += s_warp[w];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cum_before = running_cum + (lane_scan + s_woff[simd_id] - p);
            bool keep = false;
            if (rank < vocab && p > 0.0f) {
                const bool ok_k = (top_k == 0u) || (rank < top_k);
                const bool ok_p = (top_p >= 1.0f) || (rank == 0u) || (cum_before < top_p);
                const bool ok_m = (min_p <= 0.0f) || (rank == 0u) || (p >= min_p * p_max);
                keep = ok_k && ok_p && ok_m;
            }
            if (rank < vocab) {
                out_probs[base + tok] = keep ? p : 0.0f;
            }
            if (keep) {
                local_sum += p;
                local_cnt += 1u;
            }
            running_cum += s_chunk_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        s_buf[tid] = local_sum;
        s_cnt[tid] = local_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_device);
        const float rsum = s_buf[0];
        const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            out_probs[base + j] *= inv_sum;
        }
        if (tid == 0u) {
            support_size[row] = s_cnt[0];
        }
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_categorical_sample_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_categorical_counter",
        input_names=["probs", "seeds", "positions", "draws", "substreams", "vocab_arr"],
        output_names=["out_token", "out_u"],
        header=_V3_PHILOX_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_u;
        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup uint s_hit[256];
        threadgroup int s_nz[256];
        threadgroup uint s_found;

        if (tid == 0u) {
            const ulong s = seeds[row];
            const ulong p = positions[row];
            const uint d = draws[row];
            const uint sub = substreams[row];
            const uint4 r = mtplx_philox4x32_10(
                uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
                uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
            );
            s_u = mtplx_u32_to_uniform_f32(r.x);
            s_found = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float u = s_u;
        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        float running = 0.0f;
        int last_nz = -1;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint col = chunk + tid;
            const float p = (col < vocab) ? probs[base + col] : 0.0f;
            if (col < vocab && p > 0.0f) {
                last_nz = int(col);
            }

            const float lane_scan = simd_prefix_inclusive_sum(p);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint w = 0u; w < 8u; ++w) {
                    s_woff[w] = acc;
                    acc += s_warp[w];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cdf = running + lane_scan + s_woff[simd_id];
            const bool hit = (col < vocab) && (p > 0.0f) && (cdf > u);
            s_hit[tid] = hit ? col : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_hit[tid] = min(s_hit[tid], s_hit[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u && s_hit[0] != 0xFFFFFFFFu) {
                s_found = s_hit[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_found != 0xFFFFFFFFu) {
                break;
            }
            running += s_chunk_sum;
        }

        if (s_found == 0xFFFFFFFFu) {
            s_nz[tid] = last_nz;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_nz[tid] = max(s_nz[tid], s_nz[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                out_token[row] = (s_nz[0] >= 0) ? s_nz[0] : 0;
                out_u[row] = u;
            }
        } else if (tid == 0u) {
            out_token[row] = int(s_found);
            out_u[row] = u;
        }
        """,
    )


@lru_cache(maxsize=1)
def _v3_row_residual_sample_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_row_residual_counter",
        input_names=["p_target", "p_draft", "seeds", "positions", "draws", "substreams", "vocab_arr"],
        output_names=["out_token", "out_z"],
        header=_V3_PHILOX_HEADER,
        source="""
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_u;
        threadgroup float s_buf[256];
        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup uint s_hit[256];
        threadgroup int s_nz[256];
        threadgroup uint s_found;

        if (tid == 0u) {
            const ulong s = seeds[row];
            const ulong p = positions[row];
            const uint d = draws[row];
            const uint sub = substreams[row];
            const uint4 r = mtplx_philox4x32_10(
                uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
                uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
            );
            s_u = mtplx_u32_to_uniform_f32(r.x);
            s_found = 0xFFFFFFFFu;
        }

        // Pass 1: exact full-support residual mass Z = sum_v max(0, p_target[v] - p_draft[v]).
        float lsum = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float diff = p_target[base + j] - p_draft[base + j];
            if (diff > 0.0f) {
                lsum += diff;
            }
        }
        s_buf[tid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float z = s_buf[0];
        const bool use_residual = (z > 0.0f) && isfinite(z);
        const float target_mass = use_residual ? (s_u * z) : s_u;

        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        float running = 0.0f;
        int last_nz = -1;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint col = chunk + tid;
            float w = 0.0f;
            if (col < vocab) {
                if (use_residual) {
                    const float diff = p_target[base + col] - p_draft[base + col];
                    w = (diff > 0.0f) ? diff : 0.0f;
                } else {
                    w = p_target[base + col];
                }
                if (w > 0.0f) {
                    last_nz = int(col);
                }
            }

            const float lane_scan = simd_prefix_inclusive_sum(w);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    s_woff[k] = acc;
                    acc += s_warp[k];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cdf = running + lane_scan + s_woff[simd_id];
            const bool hit = (col < vocab) && (w > 0.0f) && (cdf > target_mass);
            s_hit[tid] = hit ? col : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_hit[tid] = min(s_hit[tid], s_hit[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u && s_hit[0] != 0xFFFFFFFFu) {
                s_found = s_hit[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_found != 0xFFFFFFFFu) {
                break;
            }
            running += s_chunk_sum;
        }

        if (s_found == 0xFFFFFFFFu) {
            s_nz[tid] = last_nz;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_nz[tid] = max(s_nz[tid], s_nz[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                out_token[row] = (s_nz[0] >= 0) ? s_nz[0] : 0;
                out_z[row] = z;
            }
        } else if (tid == 0u) {
            out_token[row] = int(s_found);
            out_z[row] = z;
        }
        """,
    )


def philox_u32x4_np(
    seeds: np.ndarray | Sequence[int] | int,
    positions: np.ndarray | Sequence[int] | int,
    draws: np.ndarray | Sequence[int] | int,
    *,
    substreams: np.ndarray | Sequence[int] | int = 0,
) -> np.ndarray:
    """Bit-exact NumPy Philox-4x32-10 keyed by ``(seed, position, draw, substream)``."""
    s = np.broadcast_to(
        np.asarray(seeds, dtype=np.uint64),
        np.broadcast_shapes(
            np.asarray(seeds).shape,
            np.asarray(positions).shape,
            np.asarray(draws).shape,
            np.asarray(substreams).shape,
        ),
    )
    p = np.broadcast_to(np.asarray(positions, dtype=np.uint64), s.shape)
    d = np.broadcast_to(np.asarray(draws, dtype=np.uint32), s.shape)
    sub = np.broadcast_to(np.asarray(substreams, dtype=np.uint32), s.shape)

    c0 = (p & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c1 = (p >> np.uint64(32)).astype(np.uint32)
    c2 = d.copy()
    c3 = sub.copy()
    k0 = (s & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    k1 = (s >> np.uint64(32)).astype(np.uint32)

    m0 = np.uint64(_V3_PHILOX_M0)
    m1 = np.uint64(_V3_PHILOX_M1)
    w0 = np.uint32(_V3_PHILOX_W0)
    w1 = np.uint32(_V3_PHILOX_W1)

    for _ in range(10):
        prod0 = m0 * c0.astype(np.uint64)
        hi0 = (prod0 >> np.uint64(32)).astype(np.uint32)
        lo0 = prod0.astype(np.uint32)
        prod1 = m1 * c2.astype(np.uint64)
        hi1 = (prod1 >> np.uint64(32)).astype(np.uint32)
        lo1 = prod1.astype(np.uint32)
        c0, c1, c2, c3 = (
            hi1 ^ c1 ^ k0,
            lo1,
            hi0 ^ c3 ^ k1,
            lo0,
        )
        k0 = np.uint32(k0 + w0)
        k1 = np.uint32(k1 + w1)

    return np.stack([c0, c1, c2, c3], axis=-1)


def _philox_scalar_u32x4(
    seed: int, position: int, draw: int = 0, substream: int = 0
) -> tuple[int, int, int, int]:
    """Pure-Python integer Philox-4x32-10 bit-identical to the Metal GPU kernel."""
    mask32 = 0xFFFFFFFF
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    p = int(position) & 0xFFFFFFFFFFFFFFFF
    c0 = p & mask32
    c1 = (p >> 32) & mask32
    c2 = int(draw) & mask32
    c3 = int(substream) & mask32
    k0 = s & mask32
    k1 = (s >> 32) & mask32
    for _ in range(10):
        prod0 = _V3_PHILOX_M0 * c0
        hi0 = (prod0 >> 32) & mask32
        lo0 = prod0 & mask32
        prod1 = _V3_PHILOX_M1 * c2
        hi1 = (prod1 >> 32) & mask32
        lo1 = prod1 & mask32
        c0, c1, c2, c3 = (
            (hi1 ^ c1 ^ k0) & mask32,
            lo1,
            (hi0 ^ c3 ^ k1) & mask32,
            lo0,
        )
        k0 = (k0 + _V3_PHILOX_W0) & mask32
        k1 = (k1 + _V3_PHILOX_W1) & mask32
    return c0, c1, c2, c3


def philox_uniform_f32_scalar(
    seed: int, position: int, draw: int = 0, substream: int = 0
) -> float:
    """Bit-identical scalar twin of ``philox_uniform_f32_gpu`` in ``[0, 1)``."""
    r0, _, _, _ = _philox_scalar_u32x4(seed, position, draw, substream)
    return float(np.float32(r0 >> 8) * np.float32(1.0 / 16777216.0))


def philox_uniform_f64_scalar(
    seed: int, position: int, draw: int = 0, substream: int = 0
) -> float:
    """53-bit double uniform in ``[0, 1)`` derived from ``(r0, r1)`` for FP64 checks."""
    r0, r1, _, _ = _philox_scalar_u32x4(seed, position, draw, substream)
    return float(((r0 << 21) | (r1 >> 11)) * (1.0 / 9007199254740992.0))


def _broadcast_counter_arrays(
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, tuple[int, ...]]:
    s = mx.array(seeds, dtype=mx.uint64) if not isinstance(seeds, mx.array) else seeds.astype(mx.uint64)
    p = mx.array(positions, dtype=mx.uint64) if not isinstance(positions, mx.array) else positions.astype(mx.uint64)
    d = mx.array(draws, dtype=mx.uint32) if not isinstance(draws, mx.array) else draws.astype(mx.uint32)
    if substreams is None:
        sub = mx.array(0, dtype=mx.uint32)
    else:
        sub = (
            mx.array(substreams, dtype=mx.uint32)
            if not isinstance(substreams, mx.array)
            else substreams.astype(mx.uint32)
        )
    s, p, d, sub = mx.broadcast_arrays(s, p, d, sub)
    shape = tuple(int(dim) for dim in s.shape)
    return s.reshape(-1), p.reshape(-1), d.reshape(-1), sub.reshape(-1), shape


def philox_u32x4_gpu(
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int,
    *,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> mx.array:
    """Stateless Philox-4x32-10 returning ``[..., 4]`` ``uint32`` on Metal GPU."""
    s, p, d, sub, shape = _broadcast_counter_arrays(seeds, positions, draws, substreams)
    n = int(s.shape[0])
    if n == 0:
        return mx.zeros((*shape, 4), dtype=mx.uint32)
    if _on_metal_gpu():
        tg = min(max(1, n), 256)
        grid_x = ((n + tg - 1) // tg) * tg
        out = _v3_philox_u32x4_kernel()(
            inputs=[s, p, d, sub, mx.array([n], dtype=mx.uint32)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n, 4)],
            output_dtypes=[mx.uint32],
        )[0]
        return out.reshape(*shape, 4)
    mx.eval(s, p, d, sub)
    raw = philox_u32x4_np(
        np.asarray(s, dtype=np.uint64),
        np.asarray(p, dtype=np.uint64),
        np.asarray(d, dtype=np.uint32),
        substreams=np.asarray(sub, dtype=np.uint32),
    )
    return mx.array(raw, dtype=mx.uint32).reshape(*shape, 4)


def philox_uniform_f32_gpu(
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int,
    *,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> mx.array:
    """Stateless Philox-4x32-10 uniforms in ``[0, 1)`` (``float32``) on Metal GPU."""
    s, p, d, sub, shape = _broadcast_counter_arrays(seeds, positions, draws, substreams)
    n = int(s.shape[0])
    if n == 0:
        return mx.zeros(shape, dtype=mx.float32)
    if _on_metal_gpu():
        tg = min(max(1, n), 256)
        grid_x = ((n + tg - 1) // tg) * tg
        out = _v3_philox_uniform_f32_kernel()(
            inputs=[s, p, d, sub, mx.array([n], dtype=mx.uint32)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(shape)
    raw = philox_u32x4_gpu(s, p, d, substreams=sub)
    u = ((raw[:, 0] >> mx.array(8, dtype=mx.uint32)).astype(mx.float32)) * mx.array(
        1.0 / 16777216.0, dtype=mx.float32
    )
    return u.reshape(shape)


def pack_grammar_bitmask(allowed_mask: np.ndarray | mx.array) -> mx.array:
    """Pack a boolean ``[..., V]`` allowed-token mask into C2 ABI ``uint32`` words."""
    arr = np.asarray(allowed_mask, dtype=bool)
    prefix = arr.shape[:-1]
    vocab = int(arr.shape[-1])
    rows = arr.reshape(-1, vocab)
    words = (vocab + 31) // 32
    packed = np.zeros((rows.shape[0], words), dtype=np.uint32)
    for bit in range(32):
        cols = rows[:, bit::32]
        if cols.shape[1] > 0:
            packed[:, : cols.shape[1]] |= cols.astype(np.uint32) << np.uint32(bit)
    return mx.array(packed.reshape(*prefix, words), dtype=mx.uint32)


def apply_grammar_bitmask_gpu(
    logits: mx.array,
    bitmask: mx.array,
) -> mx.array:
    """Apply a per-row grammar mask on Metal GPU (disallowed tokens -> ``-inf``).

    Accepts either C2 ABI packed ``uint32`` bitmasks ``[..., ceil(V/32)]`` or
    boolean masks ``[..., V]``. Preserves ``logits`` prefix shape.
    """
    orig_shape = tuple(int(dim) for dim in logits.shape)
    vocab = orig_shape[-1]
    rows_f32 = logits.reshape(-1, vocab).astype(mx.float32)
    n_rows = int(rows_f32.shape[0])

    if bitmask.dtype == mx.bool_:
        mask_2d = bitmask.reshape(-1, vocab)
        if int(mask_2d.shape[0]) == 1 and n_rows > 1:
            mask_2d = mx.broadcast_to(mask_2d, (n_rows, vocab))
        elif int(mask_2d.shape[0]) != n_rows:
            raise ValueError(
                f"grammar mask row count {mask_2d.shape[0]} != logits row count {n_rows}"
            )
        masked = mx.where(mask_2d, rows_f32, mx.array(-float("inf"), dtype=mx.float32))
        return masked.reshape(orig_shape)

    mask_u32 = bitmask.astype(mx.uint32)
    words = int(mask_u32.shape[-1])
    needed_words = (vocab + 31) // 32
    if words < needed_words:
        raise ValueError(
            f"grammar bitmask has {words} uint32 words; vocab={vocab} needs >= {needed_words}"
        )
    mask_2d = mask_u32.reshape(-1, words)
    if int(mask_2d.shape[0]) == 1 and n_rows > 1:
        mask_2d = mx.broadcast_to(mask_2d, (n_rows, words))
    elif int(mask_2d.shape[0]) != n_rows:
        raise ValueError(
            f"grammar bitmask row count {mask_2d.shape[0]} != logits row count {n_rows}"
        )
    if _on_metal_gpu():
        tg_x = min(max(1, vocab), 256)
        grid_x = ((vocab + tg_x - 1) // tg_x) * tg_x
        out = _v3_grammar_bitmask_kernel()(
            inputs=[rows_f32, mask_2d, mx.array([vocab, words], dtype=mx.uint32)],
            grid=(grid_x, n_rows, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(n_rows, vocab)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(orig_shape)
    col_idx = mx.arange(vocab, dtype=mx.uint32)
    word_idx = col_idx >> mx.array(5, dtype=mx.uint32)
    bit_shift = col_idx & mx.array(31, dtype=mx.uint32)
    gathered = mx.take(mask_2d, word_idx, axis=-1)
    allowed = ((gathered >> bit_shift[None, :]) & mx.array(1, dtype=mx.uint32)) != 0
    return mx.where(allowed, rows_f32, mx.array(-float("inf"), dtype=mx.float32)).reshape(orig_shape)


def apply_penalties_batched_gpu(
    logits: mx.array,
    config: SamplerConfig,
    *,
    seen_token_ids: Sequence[Sequence[int]] | mx.array | None = None,
    completion_token_counts: Sequence[Mapping[int, int] | None] | Mapping[int, int] | None = None,
    penalty_overlays: Sequence[Mapping[int, float] | None] | Mapping[int, float] | None = None,
) -> mx.array:
    """Apply logit_bias, repetition_penalty, presence/frequency penalties, and overlays on GPU.

    Order matches ``generation.ClientControlledDraw`` and ``sampling.apply_penalties``:
    1. ``logit_bias`` on raw logits
    2. ``repetition_penalty`` once per unique seen token (``x / rp`` if ``x > 0`` else ``x * rp``)
    3. ``presence_penalty`` & ``frequency_penalty`` (clamped to ``[-2, 2]``) + ``penalty_overlay``
    """
    orig_shape = tuple(int(dim) for dim in logits.shape)
    vocab = orig_shape[-1]
    rows = logits.reshape(-1, vocab).astype(mx.float32)
    n_rows = int(rows.shape[0])

    # 1. Additive logit_bias (shared across rows from config)
    bias_pairs = [(int(t), float(b)) for t, b in getattr(config, "logit_bias", ()) if 0 <= int(t) < vocab and b]
    if bias_pairs:
        b_ids = mx.array([t for t, _ in bias_pairs], dtype=mx.int32)
        b_vals = mx.array([b for _, b in bias_pairs], dtype=mx.float32)
        bias_vec = mx.zeros((vocab,), dtype=mx.float32).at[b_ids].add(b_vals)
        rows = rows + bias_vec[None, :]

    # 2. Multiplicative repetition_penalty once per unique seen token per row
    rp = float(getattr(config, "repetition_penalty", 1.0) or 1.0)
    if rp != 1.0 and seen_token_ids is not None:
        if isinstance(seen_token_ids, mx.array):
            mx.eval(seen_token_ids)
            seen_arr = np.asarray(seen_token_ids, dtype=np.int64)
            if seen_arr.ndim == 1:
                seen_rows = [seen_arr.tolist()] * n_rows
            else:
                seen_rows = [seen_arr[r].tolist() for r in range(seen_arr.shape[0])]
        elif len(seen_token_ids) > 0 and isinstance(seen_token_ids[0], (int, np.integer)):
            seen_rows = [list(seen_token_ids)] * n_rows  # type: ignore[arg-type]
        else:
            seen_rows = [list(r) for r in seen_token_ids]  # type: ignore[union-attr]
        if len(seen_rows) == 1 and n_rows > 1:
            seen_rows = seen_rows * n_rows
        if len(seen_rows) != n_rows:
            raise ValueError(f"seen_token_ids row count {len(seen_rows)} != {n_rows}")
        seen_mask = np.zeros((n_rows, vocab), dtype=bool)
        for r_idx, toks in enumerate(seen_rows):
            if toks:
                arr_t = np.asarray(toks, dtype=np.int64)
                valid = arr_t[(arr_t >= 0) & (arr_t < vocab)]
                if valid.size > 0:
                    seen_mask[r_idx, valid] = True
        if seen_mask.any():
            seen_mx = mx.array(seen_mask)
            rp_mx = mx.array(rp, dtype=mx.float32)
            penalized = mx.where(rows > 0.0, rows / rp_mx, rows * rp_mx)
            rows = mx.where(seen_mx, penalized, rows)

    # 3. Additive presence/frequency penalties + penalty overlays
    presence = min(max(float(getattr(config, "presence_penalty", 0.0) or 0.0), PENALTY_MIN), PENALTY_MAX)
    frequency = min(max(float(getattr(config, "frequency_penalty", 0.0) or 0.0), PENALTY_MIN), PENALTY_MAX)
    counts_enabled = (presence != 0.0 or frequency != 0.0) and completion_token_counts is not None
    overlays_enabled = penalty_overlays is not None

    if counts_enabled or overlays_enabled:
        if isinstance(completion_token_counts, Mapping):
            count_list: list[Mapping[int, int] | None] = [completion_token_counts] * n_rows
        elif completion_token_counts is None:
            count_list = [None] * n_rows
        else:
            count_list = list(completion_token_counts)
            if len(count_list) == 1 and n_rows > 1:
                count_list = count_list * n_rows
        if isinstance(penalty_overlays, Mapping):
            overlay_list: list[Mapping[int, float] | None] = [penalty_overlays] * n_rows
        elif penalty_overlays is None:
            overlay_list = [None] * n_rows
        else:
            overlay_list = list(penalty_overlays)
            if len(overlay_list) == 1 and n_rows > 1:
                overlay_list = overlay_list * n_rows

        row_indices: list[int] = []
        col_indices: list[int] = []
        deltas: list[float] = []
        for r_idx in range(n_rows):
            row_delta: dict[int, float] = {}
            c_map = count_list[r_idx] if counts_enabled else None
            if c_map:
                for tok, cnt in c_map.items():
                    t_int = int(tok)
                    c_val = float(cnt)
                    if 0 <= t_int < vocab and c_val > 0.0:
                        row_delta[t_int] = row_delta.get(t_int, 0.0) + (
                            frequency * c_val + presence
                        )
            o_map = overlay_list[r_idx] if overlays_enabled else None
            if o_map:
                for tok, pen in o_map.items():
                    t_int = int(tok)
                    if 0 <= t_int < vocab and pen != 0.0:
                        row_delta[t_int] = row_delta.get(t_int, 0.0) + float(pen)
            for t_int, d_val in row_delta.items():
                if d_val != 0.0:
                    row_indices.append(r_idx)
                    col_indices.append(t_int)
                    deltas.append(-d_val)
        if row_indices:
            rows = rows.at[
                mx.array(row_indices, dtype=mx.int32),
                mx.array(col_indices, dtype=mx.int32),
            ].add(mx.array(deltas, dtype=mx.float32))

    return rows.reshape(orig_shape)


def _raise_if_non_finite_status(status: mx.array, rows_f32: mx.array, where: str) -> None:
    mx.eval(status)
    status_np = np.asarray(status, dtype=np.uint32)
    if bool(np.any(status_np != 0)):
        bad_row = int(np.flatnonzero(status_np != 0)[0])
        row_arr = rows_f32[bad_row]
        mx.eval(row_arr)
        raise non_finite_logits_error(np.asarray(row_arr, dtype=np.float32), f"{where}[row={bad_row}]")


def argmax_deterministic_gpu(
    logits: mx.array,
    *,
    check_finite: bool = True,
) -> mx.array:
    """Row-local deterministic argmax (lowest vocab id on tie) on Metal GPU."""
    orig_shape = tuple(int(dim) for dim in logits.shape)
    vocab = orig_shape[-1]
    rows_f32 = logits.reshape(-1, vocab).astype(mx.float32)
    n_rows = int(rows_f32.shape[0])
    if n_rows == 0:
        return mx.zeros(orig_shape[:-1], dtype=mx.int32)
    if _on_metal_gpu():
        best_id, _best_val, status = _v3_row_argmax_kernel()(
            inputs=[rows_f32, mx.array([vocab], dtype=mx.uint32)],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows,), (n_rows,), (n_rows,)],
            output_dtypes=[mx.int32, mx.float32, mx.uint32],
        )
        if check_finite:
            _raise_if_non_finite_status(status, rows_f32, "argmax_deterministic_gpu")
        return best_id.reshape(orig_shape[:-1])
    mx.eval(rows_f32)
    arr = np.asarray(rows_f32, dtype=np.float32)
    out = np.empty(n_rows, dtype=np.int32)
    for r in range(n_rows):
        row = arr[r]
        if np.any(np.isnan(row)) or np.any(np.isposinf(row)) or not np.any(np.isfinite(row)):
            if check_finite:
                raise non_finite_logits_error(row, f"argmax_deterministic_gpu[row={r}]")
            out[r] = -1
        else:
            out[r] = int(np.argmax(row))
    return mx.array(out.reshape(orig_shape[:-1]), dtype=mx.int32)


def shape_target_probs_gpu(
    logits: mx.array,
    config: SamplerConfig,
    *,
    grammar_bitmask: mx.array | None = None,
    seen_token_ids: Sequence[Sequence[int]] | mx.array | None = None,
    completion_token_counts: Sequence[Mapping[int, int] | None] | Mapping[int, int] | None = None,
    penalty_overlays: Sequence[Mapping[int, float] | None] | Mapping[int, float] | None = None,
    check_finite: bool = True,
) -> tuple[mx.array, mx.array]:
    """Shape raw logits into exact full-vocab normalized target probabilities on Metal GPU.

    Supports greedy (one-hot at deterministic argmax), temperature, top-k, top-p,
    min-p, repetition/presence/frequency penalties, logit_bias, and per-row
    grammar bitmasks. Strictly row-local (100% invariant to batch size / round shape).

    Returns ``(probs [..., V] float32, support_sizes [...] uint32)``.
    """
    orig_shape = tuple(int(dim) for dim in logits.shape)
    vocab = orig_shape[-1]
    rows = apply_penalties_batched_gpu(
        logits.reshape(-1, vocab),
        config,
        seen_token_ids=seen_token_ids,
        completion_token_counts=completion_token_counts,
        penalty_overlays=penalty_overlays,
    )
    if grammar_bitmask is not None:
        rows = apply_grammar_bitmask_gpu(rows, grammar_bitmask)
    n_rows = int(rows.shape[0])
    if n_rows == 0:
        return mx.zeros(orig_shape, dtype=mx.float32), mx.zeros(orig_shape[:-1], dtype=mx.uint32)

    temperature = float(config.temperature)
    if temperature <= 0.0:
        best_ids = argmax_deterministic_gpu(rows, check_finite=check_finite)
        one_hot = mx.zeros((n_rows, vocab), dtype=mx.float32)
        one_hot = one_hot.at[mx.arange(n_rows, dtype=mx.int32), best_ids].add(
            mx.ones((n_rows,), dtype=mx.float32)
        )
        sup = mx.ones((n_rows,), dtype=mx.uint32)
        return one_hot.reshape(orig_shape), sup.reshape(orig_shape[:-1])

    top_k = int(config.top_k or 0)
    top_k_eff = top_k if 0 < top_k < vocab else 0
    top_p = float(config.top_p)
    top_p_eff = top_p if 0.0 < top_p < 1.0 else 1.0
    min_p = float(getattr(config, "min_p", 0.0) or 0.0)

    if _on_metal_gpu():
        vocab_arr = mx.array([vocab], dtype=mx.uint32)
        probs, _rmax, _rlse, status = _v3_row_softmax_kernel()(
            inputs=[rows, mx.array([1.0 / temperature], dtype=mx.float32), vocab_arr],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows, vocab), (n_rows,), (n_rows,), (n_rows,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.uint32],
        )
        if check_finite:
            _raise_if_non_finite_status(status, rows, "shape_target_probs_gpu")

        if top_k_eff == 0 and top_p_eff >= 1.0:
            probs, support_sizes = _v3_row_min_p_renorm_kernel()(
                inputs=[probs, mx.array([min_p], dtype=mx.float32), vocab_arr],
                grid=(256, n_rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_rows, vocab), (n_rows,)],
                output_dtypes=[mx.float32, mx.uint32],
            )
            return probs.reshape(orig_shape), support_sizes.reshape(orig_shape[:-1])

        tg_x = min(max(1, vocab), 256)
        grid_x = ((vocab + tg_x - 1) // tg_x) * tg_x
        keys = _v3_sort_key64_kernel()(
            inputs=[probs, vocab_arr],
            grid=(grid_x, n_rows, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(n_rows, vocab)],
            output_dtypes=[mx.uint64],
        )[0]
        order = mx.argsort(keys, axis=-1).astype(mx.uint32)
        out_probs, support_sizes = _v3_row_filter_renorm_kernel()(
            inputs=[
                probs,
                order,
                mx.array([vocab, top_k_eff], dtype=mx.uint32),
                mx.array([top_p_eff, min_p], dtype=mx.float32),
            ],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows, vocab), (n_rows,)],
            output_dtypes=[mx.float32, mx.uint32],
        )
        return out_probs.reshape(orig_shape), support_sizes.reshape(orig_shape[:-1])

    # CPU fallback with exact matching semantics
    mx.eval(rows)
    arr = np.asarray(rows, dtype=np.float32)
    out_np = np.zeros((n_rows, vocab), dtype=np.float32)
    sup_np = np.zeros((n_rows,), dtype=np.uint32)
    for r in range(n_rows):
        row = arr[r]
        if np.any(np.isnan(row)) or np.any(np.isposinf(row)) or not np.any(np.isfinite(row)):
            if check_finite:
                raise non_finite_logits_error(row, f"shape_target_probs_gpu[row={r}]")
            continue
        p = softmax(row, temperature=temperature)
        p = apply_top_p_top_k(p, top_p=top_p_eff, top_k=top_k_eff)
        if min_p > 0.0:
            p = min_p_filter(p, min_p)
        out_np[r] = p.astype(np.float32)
        sup_np[r] = np.uint32(np.count_nonzero(out_np[r] > 0.0))
    return mx.array(out_np.reshape(orig_shape), dtype=mx.float32), mx.array(
        sup_np.reshape(orig_shape[:-1]), dtype=mx.uint32
    )


def sample_categorical_counter_gpu(
    probs: mx.array,
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int,
    *,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> mx.array:
    """Counter-based Metal GPU categorical draw over full ``probs [..., V]``.

    Strictly keyed by ``(seed, position, draw[, substream])`` and row-local:
    100% invariant to batch size and speculative round width/shape.
    """
    orig_shape = tuple(int(dim) for dim in probs.shape)
    vocab = orig_shape[-1]
    prefix = orig_shape[:-1]
    rows_p = probs.reshape(-1, vocab).astype(mx.float32)
    n_rows = int(rows_p.shape[0])
    if n_rows == 0:
        return mx.zeros(prefix, dtype=mx.int32)

    s_in = mx.broadcast_to(
        mx.array(seeds, dtype=mx.uint64) if not isinstance(seeds, mx.array) else seeds.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    p_in = mx.broadcast_to(
        mx.array(positions, dtype=mx.uint64) if not isinstance(positions, mx.array) else positions.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    d_in = mx.broadcast_to(
        mx.array(draws, dtype=mx.uint32) if not isinstance(draws, mx.array) else draws.astype(mx.uint32),
        prefix,
    ).reshape(-1)
    if substreams is None:
        sub_in = mx.zeros((n_rows,), dtype=mx.uint32)
    else:
        sub_in = mx.broadcast_to(
            mx.array(substreams, dtype=mx.uint32)
            if not isinstance(substreams, mx.array)
            else substreams.astype(mx.uint32),
            prefix,
        ).reshape(-1)

    if _on_metal_gpu():
        tokens, _u = _v3_row_categorical_sample_kernel()(
            inputs=[rows_p, s_in, p_in, d_in, sub_in, mx.array([vocab], dtype=mx.uint32)],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows,), (n_rows,)],
            output_dtypes=[mx.int32, mx.float32],
        )
        return tokens.reshape(prefix)

    u_arr = philox_uniform_f32_gpu(s_in, p_in, d_in, substreams=sub_in)
    mx.eval(rows_p, u_arr)
    p_np = np.asarray(rows_p, dtype=np.float32)
    u_np = np.asarray(u_arr, dtype=np.float32)
    out = np.zeros(n_rows, dtype=np.int32)
    for r in range(n_rows):
        row = p_np[r]
        cdf = np.cumsum(row, dtype=np.float32)
        hits = np.flatnonzero((row > 0.0) & (cdf > u_np[r]))
        if hits.size > 0:
            out[r] = int(hits[0])
        else:
            nz = np.flatnonzero(row > 0.0)
            out[r] = int(nz[-1]) if nz.size > 0 else 0
    return mx.array(out.reshape(prefix), dtype=mx.int32)


def sample_from_logits_counter_gpu(
    logits: mx.array,
    config: SamplerConfig,
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int = 0,
    *,
    grammar_bitmask: mx.array | None = None,
    seen_token_ids: Sequence[Sequence[int]] | mx.array | None = None,
    completion_token_counts: Sequence[Mapping[int, int] | None] | Mapping[int, int] | None = None,
    penalty_overlays: Sequence[Mapping[int, float] | None] | Mapping[int, float] | None = None,
    substreams: mx.array | Sequence[int] | int | None = None,
    check_finite: bool = True,
) -> mx.array:
    """End-to-end counter-based GPU draw from raw logits with all sampler controls."""
    if float(config.temperature) <= 0.0:
        rows = apply_penalties_batched_gpu(
            logits,
            config,
            seen_token_ids=seen_token_ids,
            completion_token_counts=completion_token_counts,
            penalty_overlays=penalty_overlays,
        )
        if grammar_bitmask is not None:
            rows = apply_grammar_bitmask_gpu(rows, grammar_bitmask)
        return argmax_deterministic_gpu(rows, check_finite=check_finite)
    probs, _ = shape_target_probs_gpu(
        logits,
        config,
        grammar_bitmask=grammar_bitmask,
        seen_token_ids=seen_token_ids,
        completion_token_counts=completion_token_counts,
        penalty_overlays=penalty_overlays,
        check_finite=check_finite,
    )
    return sample_categorical_counter_gpu(
        probs, seeds, positions, draws, substreams=substreams
    )


def dense_draft_probs_gpu(
    vocab_size: int,
    draft_ids: mx.array,
    draft_probs: mx.array,
) -> mx.array:
    """Scatter sparse ``[..., K_d]`` draft probabilities into full ``[..., V]`` without truncating target support."""
    vocab = int(vocab_size)
    ids = draft_ids.astype(mx.int32)
    probs = draft_probs.astype(mx.float32)
    prefix = tuple(int(dim) for dim in ids.shape[:-1])
    k = int(ids.shape[-1])
    ids_2d = ids.reshape(-1, k)
    probs_2d = probs.reshape(-1, k)
    n_rows = int(ids_2d.shape[0])
    dense = mx.zeros((n_rows, vocab), dtype=mx.float32)
    valid = (ids_2d >= 0) & (ids_2d < vocab) & (probs_2d > 0.0)
    safe_ids = mx.where(valid, ids_2d, mx.zeros_like(ids_2d))
    safe_probs = mx.where(valid, probs_2d, mx.zeros_like(probs_2d))
    row_grid = mx.broadcast_to(mx.arange(n_rows, dtype=mx.int32)[:, None], (n_rows, k))
    dense = dense.at[row_grid.reshape(-1), safe_ids.reshape(-1)].add(safe_probs.reshape(-1))
    return dense.reshape(*prefix, vocab)


def sample_residual_counter_gpu(
    p_target: mx.array,
    p_draft: mx.array,
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int,
    *,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> mx.array:
    """Exact full-support GPU residual sample from ``norm(max(0, p_target - p_draft))``.

    Scans the entire target vocabulary ``0 .. V-1`` on Metal GPU (never truncates
    residual support to draft candidates). Strictly keyed by ``(seed, position, draw)``
    so draws are 100% invariant to batch size and speculative round shape.
    """
    if p_target.shape != p_draft.shape:
        raise ValueError(f"p_target shape {p_target.shape} != p_draft shape {p_draft.shape}")
    orig_shape = tuple(int(dim) for dim in p_target.shape)
    vocab = orig_shape[-1]
    prefix = orig_shape[:-1]
    pt_rows = p_target.reshape(-1, vocab).astype(mx.float32)
    pd_rows = p_draft.reshape(-1, vocab).astype(mx.float32)
    n_rows = int(pt_rows.shape[0])
    if n_rows == 0:
        return mx.zeros(prefix, dtype=mx.int32)

    s_in = mx.broadcast_to(
        mx.array(seeds, dtype=mx.uint64) if not isinstance(seeds, mx.array) else seeds.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    p_in = mx.broadcast_to(
        mx.array(positions, dtype=mx.uint64) if not isinstance(positions, mx.array) else positions.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    d_in = mx.broadcast_to(
        mx.array(draws, dtype=mx.uint32) if not isinstance(draws, mx.array) else draws.astype(mx.uint32),
        prefix,
    ).reshape(-1)
    if substreams is None:
        sub_in = mx.zeros((n_rows,), dtype=mx.uint32)
    else:
        sub_in = mx.broadcast_to(
            mx.array(substreams, dtype=mx.uint32)
            if not isinstance(substreams, mx.array)
            else substreams.astype(mx.uint32),
            prefix,
        ).reshape(-1)

    if _on_metal_gpu():
        tokens, _z = _v3_row_residual_sample_kernel()(
            inputs=[pt_rows, pd_rows, s_in, p_in, d_in, sub_in, mx.array([vocab], dtype=mx.uint32)],
            grid=(256, n_rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_rows,), (n_rows,)],
            output_dtypes=[mx.int32, mx.float32],
        )
        return tokens.reshape(prefix)

    diff = mx.maximum(pt_rows - pd_rows, mx.array(0.0, dtype=mx.float32))
    z = mx.sum(diff, axis=-1, keepdims=True)
    res = mx.where(z > 0.0, diff / mx.maximum(z, mx.array(1e-30, dtype=mx.float32)), pt_rows)
    return sample_categorical_counter_gpu(
        res.reshape(orig_shape), s_in.reshape(prefix), p_in.reshape(prefix), d_in.reshape(prefix), substreams=sub_in.reshape(prefix)
    )


def rejection_sample_step_gpu(
    p_target: mx.array,
    p_draft: mx.array,
    draft_tokens: mx.array,
    seeds: mx.array | Sequence[int] | int,
    positions: mx.array | Sequence[int] | int,
    draws: mx.array | Sequence[int] | int = 0,
    *,
    substreams: mx.array | Sequence[int] | int | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """One exact counter-based GPU rejection-sampling step over full target support.

    Uses ``draw`` for the acceptance coin ``u < min(1, p_target(x) / p_draft(x))``
    and ``draw + 1`` for the full-support residual draw ``norm(max(0, p_target - p_draft))``.
    Returns ``(accepted [...] bool, emitted_tokens [...] int32, alpha [...] float32)``.
    """
    orig_shape = tuple(int(dim) for dim in p_target.shape)
    vocab = orig_shape[-1]
    prefix = orig_shape[:-1]
    pt_rows = p_target.reshape(-1, vocab).astype(mx.float32)
    pd_rows = p_draft.reshape(-1, vocab).astype(mx.float32)
    toks = draft_tokens.reshape(-1).astype(mx.int32)
    n_rows = int(pt_rows.shape[0])

    s_in = mx.broadcast_to(
        mx.array(seeds, dtype=mx.uint64) if not isinstance(seeds, mx.array) else seeds.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    p_in = mx.broadcast_to(
        mx.array(positions, dtype=mx.uint64) if not isinstance(positions, mx.array) else positions.astype(mx.uint64),
        prefix,
    ).reshape(-1)
    d_in = mx.broadcast_to(
        mx.array(draws, dtype=mx.uint32) if not isinstance(draws, mx.array) else draws.astype(mx.uint32),
        prefix,
    ).reshape(-1)
    if substreams is None:
        sub_in = mx.zeros((n_rows,), dtype=mx.uint32)
    else:
        sub_in = mx.broadcast_to(
            mx.array(substreams, dtype=mx.uint32)
            if not isinstance(substreams, mx.array)
            else substreams.astype(mx.uint32),
            prefix,
        ).reshape(-1)

    p_tok = mx.take_along_axis(pt_rows, toks[:, None], axis=-1)[:, 0]
    q_tok = mx.take_along_axis(pd_rows, toks[:, None], axis=-1)[:, 0]
    safe_q = mx.where(q_tok > 0.0, q_tok, mx.ones_like(q_tok))
    ratio = mx.where(
        q_tok > 0.0,
        mx.minimum(mx.array(1.0, dtype=mx.float32), p_tok / safe_q),
        mx.where(p_tok > 0.0, mx.array(1.0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32)),
    )
    u_acc = philox_uniform_f32_gpu(s_in, p_in, d_in, substreams=sub_in)
    accepted = u_acc < ratio
    residual_toks = sample_residual_counter_gpu(
        pt_rows,
        pd_rows,
        s_in,
        p_in,
        d_in + mx.array(1, dtype=mx.uint32),
        substreams=sub_in,
    )
    emitted = mx.where(accepted, toks, residual_toks)
    return accepted.reshape(prefix), emitted.reshape(prefix), ratio.reshape(prefix)
