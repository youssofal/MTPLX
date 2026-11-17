"""K2, the router's tail: which experts a row uses and how much of each.

The stock block turns the router's logits into the row's experts with a
precise softmax, a partition for the top ``k``, a take, a sum and a divide:
six launches or so on a few hundred numbers.  This kernel is one, a
threadgroup a row.

* The softmax is the library's: the statements of its single-row kernel are
  read from the installed header and run first, on the thread layout they are
  written for (``library_source.softmax_row``), so its reductions see the same
  values in the same lanes.
* The top ``k``.  On the GPU the library's partition is a full stable sort,
  ascending, of which the block keeps the last ``k``: the ``k`` greatest
  under the order (probability, index), least first.  A thread counts, for
  each element it owns, how many elements are greater under that order; an
  element with fewer than ``k`` above it goes to slot ``k - 1 - count``.
  (The order is total for the finite, non-negative values a softmax gives.  A
  row of logits with a NaN is not reproduced: the sort puts NaNs last.)
* The scores are renormalised as the block does it: summed in slot order,
  rounding at each add, then each divided by the sum.

Outputs: expert ids ``[rows, k]`` (uint32), scores ``[rows, k]``, and the
softmax itself ``[rows, experts]`` (the selection reads it back).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import library_source
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import Geometry

_SELECT = """
    // --- ours: the k greatest under (probability, index), least first ---
    threadgroup_barrier(mem_flags::mem_device);
    const uint eb_row = threadgroup_position_in_grid.x;
    const device T* eb_p = gates + eb_row * uint(EB_EXPERTS);
    for (uint eb_i = 0; eb_i < uint(EB_READS); ++eb_i) {
        const uint mine = thread_position_in_threadgroup.x * uint(EB_READS) + eb_i;
        if (mine >= uint(EB_EXPERTS)) {
            break;
        }
        const float value = float(eb_p[mine]);
        uint above = 0u;
        for (uint other = 0; other < uint(EB_EXPERTS); ++other) {
            const float theirs = float(eb_p[other]);
            above += (theirs > value || (theirs == value && other > mine)) ? 1u : 0u;
        }
        if (above < uint(EB_TOP_K)) {
            const uint slot = uint(EB_TOP_K) - 1u - above;
            expert_ids[eb_row * uint(EB_TOP_K) + slot] = mine;
            eb_kept[slot] = eb_p[mine];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_position_in_threadgroup.x == 0u) {
        T total = T(0);
        for (uint slot = 0; slot < uint(EB_TOP_K); ++slot) {
            total = T(float(eb_kept[slot]) + float(total));
        }
        for (uint slot = 0; slot < uint(EB_TOP_K); ++slot) {
            scores[eb_row * uint(EB_TOP_K) + slot] =
                EB_NORM != 0 ? T(float(eb_kept[slot]) / float(total)) : eb_kept[slot];
        }
    }
"""


def threads(experts: int, reads: int) -> int:
    """Threads that hold a row, ``reads`` elements each, in whole simdgroups."""

    return -(-(-(-int(experts) // reads)) // 32) * 32


@lru_cache(maxsize=None)
def _kernel(experts: int, top_k: int, norm: bool):
    softmax, why = library_source.softmax_row()
    if softmax is None:
        raise RuntimeError(why)
    if threads(experts, softmax.reads) > 1024:
        raise RuntimeError(f"{experts} experts do not fit one threadgroup")
    header = softmax.helpers + (
        f"constant int EB_EXPERTS = {experts};\n"
        f"constant int EB_TOP_K = {top_k};\n"
        f"constant int EB_READS = {softmax.reads};\n"
        f"constant int EB_NORM = {int(norm)};\n"
    )
    # The names the library's statements read, then those statements, then ours.
    # ``precise=True`` accumulates in float32 whatever the element type.
    source = (
        f"""
    threadgroup T eb_kept[{top_k}];
    typedef float AccT;
    constexpr int N_READS = {softmax.reads};
    const int axis_size = {experts};
    const uint gid = threadgroup_position_in_grid.x;
    const uint _lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const device T* in = logits;
    device T* out = gates;
"""
        + softmax.body
        + _SELECT
    )
    return mx.fast.metal_kernel(
        name=products.named("tail", header, source),
        input_names=["logits"],
        output_names=["gates", "expert_ids", "scores"],
        header=header,
        source=source,
    )


def launch(g: Geometry, logits: mx.array):
    """``(expert_ids, scores, gates)`` of ``logits`` ``[rows, experts]`` in one launch."""

    softmax, why = library_source.softmax_row()
    if softmax is None:
        raise RuntimeError(why)
    rows = int(logits.shape[0])
    width = threads(g.experts, softmax.reads)
    gates, expert_ids, scores = _kernel(g.experts, g.top_k, g.norm_topk)(
        inputs=[logits],
        template=[("T", g.dtype)],
        grid=(width * rows, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=[(rows, g.experts), (rows, g.top_k), (rows, g.top_k)],
        output_dtypes=[g.dtype, mx.uint32, g.dtype],
    )
    return expert_ids, scores, gates


def library(g: Geometry, logits: mx.array):
    """The same by the library's own launches, statement for statement as the stock block."""

    rows = int(logits.shape[0])
    gates = mx.softmax(logits.reshape(1, rows, g.experts), axis=-1, precise=True)
    k = g.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if g.norm_topk:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds.reshape(rows, k), scores.reshape(rows, k), gates.reshape(rows, g.experts)


def _cases(g: Geometry, rows: int, seed: int) -> list[mx.array]:
    """Logits that spread, logits that tie in clusters, and a row where everything ties."""

    keys = mx.random.split(mx.random.key(seed), 3)
    spread = mx.random.normal((rows, g.experts), key=keys[0]) * 3.0
    clustered = mx.round(mx.random.normal((rows, g.experts), key=keys[1]) * 2.0) * 0.5
    level = mx.zeros((rows, g.experts)) + mx.random.normal((rows, 1), key=keys[2])
    return [case.astype(g.dtype) for case in (spread, clustered, level)]


def prove(g: Geometry, rows: int, context: str, seed: int, real: Optional[mx.array] = None) -> Optional[str]:
    """None when this kernel gives the library's ids and scores, ties included; else why not.

    ``real`` is a block's own logits ``[rows, experts]`` to try besides the
    made-up rows.
    """

    cases = _cases(g, rows, seed) + ([] if real is None else [real])
    try:
        for logits in cases:
            want = tables.run(context, lambda a: library(g, a), logits)
            got = tables.run(context, lambda a: launch(g, a), logits)
            for name, left, right in zip(("the expert ids", "the scores", "the softmax"), want, got):
                if not products.same(left, right):
                    return f"{name} differ from the library's"
    except Exception as exc:  # noqa: BLE001 - a kernel that does not build here keeps the library's launches
        return f"{type(exc).__name__}: {exc}"
    return None


__all__ = ["launch", "library", "prove", "threads"]
