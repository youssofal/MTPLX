"""The top-k of each row of logits by selection instead of a full sort (class A).

After every verify forward, and after every draft step, the sampler reads the
``k`` best logits of each row (20 at the native sampler).  The stock read is

    scaled = logits.astype(float32) * (1 / temperature)
    idx    = argpartition(-scaled, kth=k - 1)[:, :k]
    vals   = take_along_axis(scaled, idx)

and on Metal ``argpartition`` is a full sort: a negation, a multi-pass merge
sort with indices over the whole vocabulary and an index copy, 19 launches and
most of the read's GPU time (523 of 859 microseconds for the 4 x 248,320 rows
of a verify forward).  Only ``k`` values per row are wanted.

``support`` returns the same ``idx`` and ``vals``, in the same order, in four
short launches.  A row is cut into groups of ``G`` values, a group into ``M``
slices of ``L`` values (256 = 16 x 16 at the 248,320 vocabulary):

1. ``groups``: one thread per group writes the scaled values (the same single
   float32 multiply), each slice's maximum and the group's maximum.
2. ``group rank``: the ``k`` groups with the largest maximum, ties to the
   lower group.
3. ``slice rank``: the ``k`` slices with the largest maximum among the chosen
   groups' ``k * M`` slices, ties to the lower slice.
4. ``rank``: among the ``k * L`` values of the chosen slices, each value
   counts the values that beat it (greater, or equal with a lower index); a
   value beaten by fewer than ``k`` is written at that position.

Why the ``k`` best values are still there after steps 2 and 3: the ``k``
chosen maxima are ``k`` values of the row, so the row's ``k``-th best value is
at least the smallest chosen maximum, and a value that large sits in a unit
(group, then slice) whose maximum is at least as large.  Among units tied at
that maximum the lower ones are chosen, and they hold the lower indices,
which is the order the sort breaks ties in (a tied value in a unit that was
not chosen already has ``k`` values ahead of it).  No thread loops over more
than about a thousand items, which is what keeps each launch short.

The order is the sort's: value descending, index ascending (the stable sort of
the negated row).  There is no arithmetic besides the multiply, no threshold
and no bounded buffer, so nothing can overflow and there is no fallback.
Rows are independent, and a row's result does not depend on how many rows the
call has.

Values are compared as integer keys made from their bits (an order-preserving
map of float32, with -0 and +0 one key, as the sort's comparison has them), so
the order of -inf (a masked vocabulary entry) does not rest on how the shader
compiler treats infinities.  A row holding a NaN is the caller's host fallback
today (its mass is not finite); here a NaN gets the lowest key, so such a row
still returns ``k`` defined candidates.

``_probe`` compares against the stock statements, bit for bit, on random rows,
on rows with many exact ties (also across slice boundaries and at the cut),
on masked rows (-inf) and at several temperatures, on this GPU, before the cut
serves.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import launch_cuts

CUT = "topk_select"
MAX_K = 32
_SUPPORTED = (mx.bfloat16, mx.float16, mx.float32)

_HEADER = """
#include <metal_stdlib>
using namespace metal;

// An integer that orders float32 values as the sort's comparison does:
// larger value, larger key; -0 and +0 the same key; every NaN the lowest key.
inline uint mtplx_key(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if ((bits << 1) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}
"""

# One thread per group: the scaled values, each slice's key and the group's key.
_GROUPS = """
    const uint group = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const float scale = inv_temperature[0];
    const size_t base = (size_t)row * VOCAB;
    uint group_best = 0u;
    for (uint m = 0; m < PER_GROUP; ++m) {
        const uint slice = group * PER_GROUP + m;
        const uint first = slice * SLICE;
        uint best = 0u;
        for (uint i = first; i < min(first + SLICE, VOCAB); ++i) {
            const float value = float(logits[base + i]) * scale;
            scaled[base + i] = value;
            best = max(best, mtplx_key(value));
        }
        slice_key[(size_t)row * (GROUPS * PER_GROUP) + slice] = best;
        group_best = max(group_best, best);
    }
    group_key[(size_t)row * GROUPS + group] = group_best;
"""

# One thread per group: its rank among the row's groups, by maximum then index.
_GROUP_RANK = """
    const uint group = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const size_t base = (size_t)row * GROUPS;
    const uint mine = group_key[base + group];
    uint rank = 0;
    for (uint other = 0; other < GROUPS; ++other) {
        const uint theirs = group_key[base + other];
        rank += (theirs > mine || (theirs == mine && other < group)) ? 1u : 0u;
    }
    if (rank < TOP) {
        chosen_groups[(size_t)row * TOP + rank] = group;
    }
"""

# One thread per slice of the chosen groups: its rank among those slices.
_SLICE_RANK = """
    const uint candidate = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const size_t keys = (size_t)row * (GROUPS * PER_GROUP);
    const size_t picks = (size_t)row * TOP;
    const uint slice = chosen_groups[picks + candidate / PER_GROUP] * PER_GROUP + candidate % PER_GROUP;
    const uint mine = slice_key[keys + slice];
    uint rank = 0;
    for (uint pick = 0; pick < TOP; ++pick) {
        const uint start = chosen_groups[picks + pick] * PER_GROUP;
        for (uint other = start; other < start + PER_GROUP; ++other) {
            const uint theirs = slice_key[keys + other];
            rank += (theirs > mine || (theirs == mine && other < slice)) ? 1u : 0u;
        }
    }
    if (rank < TOP) {
        chosen_slices[picks + rank] = slice;
    }
"""

# One thread per value of the chosen slices: its rank among those values.
_RANK = """
    const uint candidate = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const size_t base = (size_t)row * VOCAB;
    const size_t picks = (size_t)row * TOP;
    const uint index = chosen_slices[picks + candidate / SLICE] * SLICE + candidate % SLICE;
    if (index >= VOCAB) {
        return;
    }
    const float value = scaled[base + index];
    const uint key = mtplx_key(value);
    uint rank = 0;
    for (uint pick = 0; pick < TOP; ++pick) {
        const uint start = chosen_slices[picks + pick] * SLICE;
        const uint stop = min(start + SLICE, VOCAB);
        for (uint other = start; other < stop; ++other) {
            const uint theirs = mtplx_key(scaled[base + other]);
            rank += (theirs > key || (theirs == key && other < index)) ? 1u : 0u;
        }
    }
    if (rank < TOP) {
        top_idx[picks + rank] = index;
        top_vals[picks + rank] = value;
    }
"""


def geometry(vocab: int) -> tuple[int, int, int]:
    """``(slice length, slices per group, groups)`` for a vocabulary.

    A group is 4, 16, 64 or 256 values (a square: as many slices as values per
    slice) and there are at least about 900 groups, so every rank loop stays
    near a thousand items; a short row is ranked value by value.
    """

    group = 1
    while group < 256 and int(vocab) // (group * 4) >= 900:
        group *= 4
    side = {1: 1, 4: 2, 16: 4, 64: 8, 256: 16}[group]
    return side, side, (int(vocab) + group - 1) // group


@lru_cache(maxsize=32)
def _kernels(vocab: int, k: int, dtype):
    length, per_group, groups = geometry(vocab)
    constants = (
        f"constant constexpr uint VOCAB = {vocab}u;\n"
        f"constant constexpr uint SLICE = {length}u;\n"
        f"constant constexpr uint PER_GROUP = {per_group}u;\n"
        f"constant constexpr uint GROUPS = {groups}u;\n"
        f"constant constexpr uint TOP = {k}u;\n"
    )
    tag = f"v{vocab}_k{k}_g{length * per_group}"
    name = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[dtype]
    header = _HEADER + constants
    return (
        mx.fast.metal_kernel(
            name=f"mtplx_topk_groups_{tag}_{name}",
            input_names=["logits", "inv_temperature"],
            output_names=["scaled", "slice_key", "group_key"],
            header=header,
            source=_GROUPS,
        ),
        mx.fast.metal_kernel(
            name=f"mtplx_topk_group_rank_{tag}",
            input_names=["group_key"],
            output_names=["chosen_groups"],
            header=header,
            source=_GROUP_RANK,
        ),
        mx.fast.metal_kernel(
            name=f"mtplx_topk_slice_rank_{tag}",
            input_names=["slice_key", "chosen_groups"],
            output_names=["chosen_slices"],
            header=header,
            source=_SLICE_RANK,
        ),
        mx.fast.metal_kernel(
            name=f"mtplx_topk_rank_{tag}",
            input_names=["scaled", "chosen_slices"],
            output_names=["top_idx", "top_vals"],
            header=header,
            source=_RANK,
        ),
    )


def serves(logits: mx.array, k: int) -> Optional[str]:
    """None when ``top_k`` can take this call, else why not."""

    if logits.dtype not in _SUPPORTED:
        return "dtype"
    vocab = int(logits.shape[-1])
    if not 1 <= int(k) <= MAX_K:
        return "k"
    if vocab > (1 << 31) or geometry(vocab)[2] < int(k):
        return "vocabulary"
    return None


def top_k(logits: mx.array, k: int, temperature: float = 1.0):
    """``(scaled, idx, vals)`` for ``[..., vocab]`` logits.

    ``scaled`` is ``logits.astype(float32) * (1 / temperature)`` as
    ``[rows, vocab]``; ``idx`` (uint32) and ``vals`` (float32) are ``[rows,
    k]``, the ``k`` best of each row in the order the stock read returns them.
    """

    k = int(k)
    vocab = int(logits.shape[-1])
    rows = logits.reshape(-1, vocab)
    count = int(rows.shape[0])
    length, per_group, groups = geometry(vocab)
    groups_kernel, group_rank_kernel, slice_rank_kernel, rank_kernel = _kernels(vocab, k, logits.dtype)

    def launch(kernel, inputs, width, shapes, dtypes):
        return kernel(
            inputs=inputs,
            grid=(width, count, 1),
            threadgroup=(min(width, 256), 1, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )

    # The stock read multiplies by the float32 of the Python reciprocal.
    inverse = mx.array([1.0 / float(temperature)], dtype=mx.float32)
    scaled, slice_key, group_key = launch(
        groups_kernel,
        [rows, inverse],
        groups,
        [(count, vocab), (count, groups * per_group), (count, groups)],
        [mx.float32, mx.uint32, mx.uint32],
    )
    (chosen_groups,) = launch(group_rank_kernel, [group_key], groups, [(count, k)], [mx.uint32])
    (chosen_slices,) = launch(
        slice_rank_kernel, [slice_key, chosen_groups], k * per_group, [(count, k)], [mx.uint32]
    )
    top_idx, top_vals = launch(
        rank_kernel, [scaled, chosen_slices], k * length, [(count, k), (count, k)], [mx.uint32, mx.float32]
    )
    return scaled, top_idx, top_vals


def support(logits: mx.array, *, k: int, temperature: float = 1.0):
    """``(idx, vals, probs)``: the device half of the sampler's top-k read."""

    scaled, top_idx, top_vals = top_k(logits, k, temperature)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    return top_idx, top_vals, mx.exp(top_vals - log_total)


def stock_support(logits: mx.array, *, k: int, temperature: float = 1.0):
    """The read ``support`` replaces, statement for statement
    (``fast_sampling._device_serial_support_arrays_relaxed_ties`` before its host half)."""

    rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    scaled = rows * (1.0 / float(temperature))
    cand_idx = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:, :k]
    cand_vals = mx.take_along_axis(scaled, cand_idx, axis=-1)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    return cand_idx, cand_vals, mx.exp(cand_vals - log_total)


def _cases(vocab: int, rows: int, dtype, seed: int):
    """Rows that exercise the order: random, coarse (many exact ties), masked, flat."""

    keys = mx.random.split(mx.random.key(seed), 4)
    random = mx.random.normal((rows, vocab), key=keys[0]) * 3.0
    # A coarse grid: thousands of exact ties, at the cut and across slices.
    coarse = mx.round(mx.random.normal((rows, vocab), key=keys[1]) * 2.0) * 0.5
    # A masked row: most of the vocabulary at -inf, as a grammar mask leaves it.
    keep = mx.random.uniform(shape=(rows, vocab), key=keys[2]) < 0.002
    masked = mx.where(keep, random, mx.array(-float("inf")))
    flat = mx.zeros((rows, vocab)) + 1.25
    # Ties placed on purpose: the best value repeated at the ends of the row
    # and around a slice boundary.
    length, per_group, _groups = geometry(vocab)
    group = length * per_group
    planted = mx.random.normal((rows, vocab), key=keys[3])
    spots = sorted(
        {
            0,
            1,
            vocab - 1,
            vocab - 2,
            min(vocab - 1, length - 1),
            min(vocab - 1, length),
            min(vocab - 1, group - 1),
            min(vocab - 1, group),
            min(vocab - 1, 7 * group + 3),
            min(vocab - 1, 400 * group + length),
        }
    )
    column = mx.arange(vocab)[None, :]
    for spot in spots:
        planted = mx.where(column == spot, mx.array(9.0), planted)
    return {
        "random": random.astype(dtype),
        "coarse": coarse.astype(dtype),
        "masked": masked.astype(dtype),
        "flat": flat.astype(dtype),
        "planted": planted.astype(dtype),
    }


def check(logits: mx.array, k: int, temperature: float) -> Optional[str]:
    """``support`` against the stock read on these logits; None when the bits agree."""

    want = stock_support(logits, k=k, temperature=temperature)
    got = support(logits, k=k, temperature=temperature)
    mx.eval(*want, *got)
    for name, a, b in zip(("indices", "values", "probabilities"), want, got):
        if not launch_cuts.bits_equal(a, b):
            return name
    return None


def _probe() -> Optional[str]:
    for vocab, rows, dtype in ((248_320, 4, mx.bfloat16), (65_536, 1, mx.bfloat16), (5_000, 2, mx.float32)):
        for name, logits in _cases(vocab, rows, dtype, 7 + vocab % 97).items():
            for k, temperature in ((20, 1.0), (20, 0.7)):
                why = check(logits, k, temperature)
                if why is not None:
                    return f"{why} differ: {name} rows, {rows} x {vocab}, {dtype}, k {k}, temperature {temperature}"
    return None


launch_cuts.register(
    CUT,
    "A",
    "top-k of the logits by selection (the sampler's read after a verify forward or a draft step sorted the whole vocabulary)",
    _probe,
)
