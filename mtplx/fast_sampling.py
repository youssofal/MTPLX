"""Runtime sampler helpers for sparse top-k speculative sampling."""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import partial
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np

from .runtime_options import qwen4_opdiet_enabled
from .sampling import (
    PENALTY_MAX,
    PENALTY_MIN,
    SamplerConfig,
    SparseDistribution,
    apply_top_p_top_k,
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

    Subtracts the additive OpenAI/vLLM penalty on the RAW logits — before any
    temperature/top-k/top-p — via a sparse scatter over only the seen tokens
    (``logits.at[ids].add(-deltas)``): O(unique_seen), no dense vocab-sized
    allocation and no host round-trip beyond the small (ids, deltas) transfer.
    Penalties clamp to [-2, 2]. ``penalty_overlay`` is the Loop Guard's sparse
    token->subtraction map (not clamped; the guard caps it). Returns the same
    array unchanged (no-op) when nothing is active, preserving exactness.

    Expects a 1-D logit row (``logits.shape == (vocab,)``); batched callers apply
    it per row (the MTP draft block is a handful of positions, not a hot loop).
    """
    presence = min(max(float(presence_penalty), PENALTY_MIN), PENALTY_MAX)
    frequency = min(max(float(frequency_penalty), PENALTY_MIN), PENALTY_MAX)
    counts_active = bool(token_counts) and (presence != 0.0 or frequency != 0.0)
    overlay_active = bool(penalty_overlay)
    if not counts_active and not overlay_active:
        return logits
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
        if not (
            np.array_equal(want_tokens, token_rows)
            and want_probs.tobytes() == prob_rows.tobytes()
        ):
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
    from .kernels import topk_select

    k = int(config.top_k)
    if not 1 <= k <= topk_select.MAX_K or not _selected_read_proven():
        return None
    return (k, float(config.temperature), 0.0 < float(config.top_p) < 1.0)


def step_read(logits: mx.array, plan: tuple[int, float, bool]) -> tuple[mx.array, ...]:
    """The device half of the selected read of ``logits`` ([..., vocab]), lazy:
    ``(top_idx, top_vals, [top_probs], reach)``, the statements of
    ``_selected_serial_support_arrays``. Empty when the selection kernels do
    not take these logits (their type, a vocabulary too small)."""

    k, temperature, top_p_active = plan
    vocab_size = int(logits.shape[-1])
    if min(max(4 * k, k), vocab_size) <= k:
        return ()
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
        if not (
            np.array_equal(want_tokens, token_rows)
            and want_probs.tobytes() == prob_rows.tobytes()
        ):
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


def sparse_distribution_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
) -> SparseDistribution | None:
    """Return an exact sparse distribution for top-p then top-k sampling.

    The Qwen coding sampler uses `top_k=20`, so the final support can never be
    larger than 20 tokens. Selection and RNG ordering match the dense host
    reference; mass is the serial lane's device float32 numerics
    (see ``_device_serial_support_arrays``).

    ``token_counts`` (completion tokens seen so far, scoped by the caller) applies
    the additive presence/frequency penalty to the raw logits BEFORE the
    temperature divide — a no-op (same array) when penalties are 0.
    ``penalty_overlay`` is the Loop Guard's sparse steering map, applied at the
    same raw-logit stage.
    """

    if config.temperature <= 0 or config.top_k <= 0:
        return None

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
