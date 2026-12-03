"""The block selection of a long bank without the full sort (class A).

On the rows-gather lane the indexer picks, per verify row, the ``k`` best
blocks of the bank (512 of 32,768 at a 131,072-token bank).  The stock read is

    part = argpartition(masked_scores, kth=blocks - k)     # then its last k columns

and on Metal ``argpartition`` is a full stable merge sort with indices: a
block sort of 2,048-value blocks, then one partition and one merge launch per
doubling (4 doublings at 16 blocks, 5 at 32), and an index copy.  Only the
last ``k`` columns are read.

``last_k`` returns those ``k`` columns in three launches:

1. the library's own sort of each 2,048-value block (``argsort`` of the rows
   cut into blocks: its single-block kernel, the same block sort the full
   sort starts with),
2. ``keys``: each block's ``k`` best values, the only candidates, as integer
   keys in sorted order (2 KB a block, so the searches below stay in cache),
3. ``rank``: a candidate counts the candidates that beat it: the ones above it
   in its own block, and in every other block the ones found by a binary
   search of that block's keys.  A candidate beaten by fewer than ``k`` is
   written at its place.  Most candidates never search: with ``g`` the least
   count for which ``blocks * g >= k``, every block's ``g``-th best value is
   one of ``k`` values, so a candidate below the smallest of those is already
   beaten by ``k`` (one comparison).

The order is the sort's.  The library's sort is stable and puts a NaN last,
so column ``blocks - 1 - r`` holds the value beaten by exactly ``r`` others,
where a value beats another when it is larger (a NaN largest, -0 and +0
equal) or equal with the higher block number.  Between two blocks every index
of the higher block is higher, so the search needs the values only; inside a
block the order is the library's own.  Values are compared as integer keys
made from their bits, so nothing rests on how the shader compiler treats
infinities or NaN.  No threshold, no bounded buffer, no fallback: a count is
capped only where the candidate is already out (a whole block's ``k`` beat it).

``_probe`` compares the ``k`` columns with the stock statement's, bit for bit,
on random scores, scores with many exact ties (also at the cut), rows where
most blocks are masked (-inf), signed zeros and NaN, at several bank sizes, on
this GPU, before the cut serves.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import launch_cuts

CUT = "qsa_block_topk"
BLOCK = 2048  # values per block: what the library's single-block sort takes
MAX_BLOCKS = 256  # a 2,097,152-token bank at 4 tokens a block; one thread of a rank threadgroup per block
_THREADS = 256  # threads per rank threadgroup: eight simdgroups

_HEADER = """
#include <metal_stdlib>
using namespace metal;

// An integer that orders float32 values as the library's sort does: larger
// value, larger key; -0 and +0 one key; every NaN the highest key.
inline uint mtplx_sort_key(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0xFFFFFFFFu;
    }
    if ((bits << 1) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}
"""

# One thread per candidate (the j-th best of one block of one row): its key.
_KEYS = """
    const uint j = thread_position_in_grid.x;
    const uint slot = thread_position_in_grid.y;
    const size_t base = (size_t)slot * BLOCK;
    const uint local_index = local[base + (BLOCK - 1u - j)];
    keys[(size_t)slot * TOP + j] = mtplx_sort_key(scores[base + local_index]);
"""

# One thread per candidate: its rank among all candidates of its row.
# keys[block][j] descends with j (j = 0 is the block's best).
_RANK = """
    const uint j = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint slot = thread_position_in_grid.y;
    const uint row = slot / BLOCKS;
    const uint block = slot % BLOCKS;
    const device uint* row_keys = keys + (size_t)row * (BLOCKS * TOP);
    // The floor: the smallest of the blocks' PIVOT-th best keys.  BLOCKS * PIVOT
    // values (at least TOP) are that large, so a candidate below it is out.
    threadgroup uint lowest[8];
    uint pivot = 0xFFFFFFFFu;
    if (tid < BLOCKS) {
        pivot = row_keys[tid * TOP + (PIVOT - 1u)];
    }
    pivot = simd_min(pivot);
    if (thread_index_in_simdgroup == 0u) {
        lowest[simdgroup_index_in_threadgroup] = pivot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint floor_key = lowest[0];
    for (uint g = 1u; g < 8u; ++g) {
        floor_key = min(floor_key, lowest[g]);
    }
    if (j >= TOP) {
        return;
    }
    const uint mine = row_keys[block * TOP + j];
    if (mine < floor_key) {
        return;
    }
    uint rank = j;  // the candidates above it in its own block
    for (uint other = 0; other < BLOCKS; ++other) {
        if (other == block || rank >= TOP) {
            continue;
        }
        // How many of the other block's candidates beat this one: an equal
        // value beats it from a higher block only.  Their keys descend, so the
        // ones that beat it are a prefix; find its length.
        const device uint* theirs = row_keys + other * TOP;
        const bool ties_beat = other > block;
        uint low = 0u;
        uint high = TOP;
        // A candidate that stays in has few ahead of it in any one block:
        // look under 2 * PIVOT first.
        {
            const uint key = theirs[NEAR - 1u];
            if (ties_beat ? (key >= mine) : (key > mine)) {
                low = NEAR;
            } else {
                high = NEAR - 1u;
            }
        }
        for (uint step = 0; step < SEARCH_STEPS && low < high; ++step) {
            const uint middle = (low + high) >> 1;
            const uint key = theirs[middle];
            if (ties_beat ? (key >= mine) : (key > mine)) {
                low = middle + 1u;
            } else {
                high = middle;
            }
        }
        rank += low;
    }
    if (rank < TOP) {
        const uint local_index = local[(size_t)slot * BLOCK + (BLOCK - 1u - j)];
        part[(size_t)row * TOP + (TOP - 1u - rank)] = block * BLOCK + local_index;
    }
"""


def _constants(blocks: int, top: int) -> str:
    steps = max(1, (top - 1).bit_length() + 1)
    return _HEADER + (
        f"constant constexpr uint BLOCKS = {blocks}u;\n"
        f"constant constexpr uint BLOCK = {BLOCK}u;\n"
        f"constant constexpr uint TOP = {top}u;\n"
        f"constant constexpr uint SEARCH_STEPS = {steps}u;\n"
        f"constant constexpr uint PIVOT = {(top + blocks - 1) // blocks}u;\n"
        f"constant constexpr uint NEAR = {max(1, min(top, 2 * ((top + blocks - 1) // blocks)))}u;\n"
    )


@lru_cache(maxsize=None)
def _keys_kernel(blocks: int, top: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_block_keys_b{blocks}_k{top}",
        input_names=["scores", "local"],
        output_names=["keys"],
        header=_constants(blocks, top),
        source=_KEYS,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _rank_kernel(blocks: int, top: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_block_topk_b{blocks}_k{top}",
        input_names=["keys", "local"],
        output_names=["part"],
        header=_constants(blocks, top),
        source=_RANK,
        ensure_row_contiguous=True,
    )


def geometry_served(scores: mx.array, top: int) -> bool:
    if scores.ndim != 2 or scores.dtype != mx.float32:
        return False
    width = int(scores.shape[1])
    return (
        width % BLOCK == 0
        and 2 <= width // BLOCK <= MAX_BLOCKS
        and 1 <= int(top) <= BLOCK
    )


def serves(scores: mx.array, top: int) -> bool:
    return geometry_served(scores, top) and launch_cuts.serves(CUT)


def last_k(scores: mx.array, top: int) -> mx.array:
    """The last ``top`` columns of ``argpartition(scores, kth=width - top)``: ``[rows, top]`` uint32."""

    rows, width = (int(v) for v in scores.shape)
    blocks = width // BLOCK
    top = int(top)
    local = mx.argsort(scores.reshape(rows * blocks, BLOCK), axis=-1)
    (keys,) = _keys_kernel(blocks, top)(
        inputs=[scores, local],
        grid=(top, rows * blocks, 1),
        threadgroup=(min(256, top), 1, 1),
        output_shapes=[(rows * blocks, top)],
        output_dtypes=[mx.uint32],
    )
    (part,) = _rank_kernel(blocks, top)(
        inputs=[keys, local],
        grid=((top + _THREADS - 1) // _THREADS * _THREADS, rows * blocks, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, top)],
        output_dtypes=[mx.uint32],
    )
    launch_cuts.engaged(CUT)
    return part


def stock_last_k(scores: mx.array, top: int) -> mx.array:
    width = int(scores.shape[1])
    return mx.argpartition(scores, kth=width - int(top), axis=-1)[:, width - int(top) :]


def cases(rows: int, width: int, seed: int):
    """Score rows that exercise the order: ties, masks, zeros, NaN."""

    keys = mx.random.split(mx.random.key(8800 + seed), 6)
    smooth = mx.random.normal((rows, width), key=keys[0])
    blocks = mx.arange(width, dtype=mx.float32)[None, :]
    yield "random", smooth
    # What the scores kernel hands over: non-negative sums, a tiny slope by block number.
    relu = mx.maximum(smooth, 0.0) - blocks * 1e-12
    yield "relu with the block slope", relu
    yield "coarse (many exact ties)", mx.round(smooth * 3.0) / 3.0
    yield "all equal", mx.zeros((rows, width), dtype=mx.float32) + 0.25
    visible = mx.random.randint(1, 40, (rows, 1), key=keys[1]).astype(mx.float32) * 17.0
    yield "mostly masked", mx.where(blocks < visible, relu, mx.array(-mx.inf, dtype=mx.float32))
    tied = mx.where(mx.random.uniform(shape=(rows, width), key=keys[2]) < 0.02, 1.5, mx.round(smooth) * 0.5)
    yield "ties at the cut", tied
    zeros = mx.where(mx.random.uniform(shape=(rows, width), key=keys[3]) < 0.5, 0.0, -0.0)
    yield "signed zeros", zeros.astype(mx.float32)
    nan = mx.where(mx.random.uniform(shape=(rows, width), key=keys[4]) < 0.001, mx.array(float("nan")), smooth)
    yield "a few NaN", nan
    # Every selected value in one block (the last, then the first): its candidates all stay in.
    ramp = blocks / float(width)
    yield "the last block holds the best", ramp * 50.0 + smooth * 0.01
    yield "the first block holds the best", -ramp * 50.0 + mx.round(smooth) * 0.01


def check(rows: int = 4, width: int = 16 * BLOCK, top: int = 512, seed: int = 0, compiled: bool = False) -> Optional[str]:
    for name, scores in cases(rows, width, seed):
        scores = scores.astype(mx.float32)
        mx.eval(scores)
        if not geometry_served(scores, top):
            return f"geometry not served ({rows} rows, {width} blocks, top {top})"
        stock = (lambda s: stock_last_k(s, top))
        mine = (lambda s: last_k(s, top))
        want = (mx.compile(stock) if compiled else stock)(scores)
        got = (mx.compile(mine) if compiled else mine)(scores)
        mx.eval(want, got)
        if not launch_cuts.bits_equal(want, got):
            return (
                f"selected blocks differ ({name}; {rows} rows, {width} blocks, top {top}, seed {seed}, "
                f"{'compiled' if compiled else 'eager'})"
            )
    return None


def _probe() -> Optional[str]:
    for rows, width, top, seed in ((4, 16 * BLOCK, 512, 0), (4, 3 * BLOCK, 512, 1), (2, 32 * BLOCK, 512, 2), (7, 2 * BLOCK, 64, 3)):
        for compiled in (True, False):
            why = check(rows=rows, width=width, top=top, seed=seed, compiled=compiled)
            if why is not None:
                return why
    return None


launch_cuts.register(
    CUT,
    "A",
    "block selection of a long bank: the library's block sort and one rank launch instead of the full merge sort",
    _probe,
)
