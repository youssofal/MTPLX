# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection read's two products on M1 and M2, for a check of 2 to 15 rows, bit for bit.

``hc_verify_read`` turns a read (about eleven launches, 81 reads a round on the
35B) into three.  It was off before M3, because its products are the library's
wide vector kernel, and the library does not use that kernel there: it runs a
matrix product, in blocks of 8 by 8.  The packs with 16-bit mixers
(Optimized-Speed, Optimized-Quality, Flash-Next) therefore paid the long chain.

EXACTNESS.  These two kernels add in the library's order: a block is summed
from zero in 32 bits by the GPU's own 8 by 8 multiply-add, input rows on the
left, eight inner columns at a time.  The down and inject products have a long
inner side, which the library cuts into ``PARTS`` equal parts and adds in turn;
the up product has a short one and is summed in one run.  Each sum is rounded to
the stream type once.  The norm, the gates, the stream sum and every other
rounding are ``hc_verify_read``'s own.  ``hc_verify_read.install`` proves every
bit on the running GPU with the model's own weights before the first use.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import one_read_rows

#: Input rows of a block.  A check of more rows runs as blocks of this many.
TILE = 8
#: Parts of the long inner side, and the simdgroups that share them.
PARTS, SIMDGROUPS = 32, 16

_BLOCK = r"""
template <typename T>
inline T hc_sigmoid(T x, const device T* table) { return table[as_type<ushort>(x)]; }

// A lane holds two neighbours of one row of an 8 by 8 block: that row and its first column.
typedef simdgroup_float8x8 Block;
inline uint2 seat(uint lane) { return uint2(((lane >> 2) & 4) + ((lane >> 1) & 3), ((lane >> 2) & 2) * 2 + (lane & 1) * 2); }
inline thread float2& held(thread Block& block) { return reinterpret_cast<thread float2&>(block.thread_elements()); }

// Eight rows of `x` from `row` - at.x on by eight outputs of `w` (past the end the last one again, a sum nobody reads), both `ld`
// apart, over the inner columns [from, to): the lane's sums of its row and of the outputs at.y and at.y + 1.  Nothing in the loop
// asks a question: a compiler that sees one cannot load ahead, and an M1 then waits for memory twice a step instead of 3 times in 8.
template <typename T>
inline float2 hc_block(const device T* x, uint row, const device T* w, uint outs, size_t ld, uint from, uint to, uint2 at) {
    Block sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device T* input = x + size_t(min(row, ROWS - 1)) * ld + at.y;
    const device T* out_a = w + size_t(min(at.y, outs - 1)) * ld + at.x;
    const device T* out_b = w + size_t(min(at.y + 1, outs - 1)) * ld + at.x;
    for (uint k = from; k < to; k += 8) {
        Block left, right;
        held(left) = float2(float(input[k]), float(input[k + 1]));
        held(right) = float2(float(out_a[k]), float(out_b[k]));
        simdgroup_multiply_accumulate(sum, left, right, sum);
    }
    return held(sum);
}
"""

# One threadgroup per eight outputs (the last one holds the inject rows) and block of input rows; its simdgroups share the parts.
_DOWN = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint2 at = seat(thread_index_in_simdgroup);
    const uint block = threadgroup_position_in_grid.x * 8;
    const uint first = threadgroup_position_in_grid.y * 8;
    const bool gates = block >= LOW;
    const device T* w = gates ? w_inject : w_down + size_t(block) * HCD;
    threadgroup float sums[PARTS][8][8];
    for (uint part = sg * EACH; part < (sg + 1) * EACH; ++part) {
        const float2 mine = hc_block(normed, first + at.x, w, gates ? HC : 8u, HCD, part * (HCD / PARTS), (part + 1) * (HCD / PARTS), at);
        sums[part][at.x][at.y] = mine.x;
        sums[part][at.x][at.y + 1] = mine.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint me = sg * 32 + thread_index_in_simdgroup, r = me / 8, o = me % 8, row = first + r;
    if (me >= 64 || row >= ROWS || (gates && o >= HC)) return;
    float total = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint part = 0; part < PARTS; ++part) total += sums[part][r][o];
    const T scaled = static_cast<T>(total) / T(HC);
    if (gates) {
        if (GATED) inject[row * HC + o] = T(2) * hc_sigmoid(scaled, sigmoid);
    } else {
        mix[row * LOW + block + o] = scaled * hc_sigmoid(scaled, sigmoid);
    }
"""

# One threadgroup per eight output columns and block of input rows; a simdgroup per stream.
_UP = r"""
    const uint stream = simdgroup_index_in_threadgroup;
    const uint2 at = seat(thread_index_in_simdgroup);
    const uint column = threadgroup_position_in_grid.x * 8;
    const uint first = threadgroup_position_in_grid.y * 8;
    threadgroup float sums[HC][8][8];
    const float2 mine = hc_block(mix, first + at.x, w_up + (size_t(stream) * D + column) * LOW, 8u, LOW, 0u, LOW, at);
    sums[stream][at.x][at.y] = mine.x;
    sums[stream][at.x][at.y + 1] = mine.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint me = stream * 32 + thread_index_in_simdgroup, r = me / 8, c = me % 8, row = first + r;
    if (me >= 64 || row >= ROWS) return;
    T total = T(0);
    for (uint s = 0; s < HC; ++s) {
        const T gate = hc_sigmoid(static_cast<T>(sums[s][r][c]), sigmoid + 65536);
        const T one = gate * normed[size_t(row) * HCD + size_t(s) * D + column + c] + T(0);  // a stream's sum starts from +0
        total = s == 0 ? one : T(one + total);
    }
    mixed[size_t(row) * D + column + c] = total * T(1.0f / HC);
"""


def serves(hc: int, width: int, lowrank: int) -> bool:
    """M1 and M2, for four streams, where the library sums the down product in ``PARTS`` equal parts.

    It cuts ``K`` inner columns for ``N`` outputs into ``K / 16 / ceil(N / 32)`` parts, rounded up to a power of two and at most
    ``PARTS``, where ``K`` is the longer side, and does not cut them where it is the shorter one (the up product).
    """

    columns = hc * width
    return (one_read_rows.library_repeats_reads() and hc == 4 and lowrank % 8 == 0 and columns % (16 * PARTS) == 0
            and columns // 16 // max(1, -(-lowrank // 32)) > PARTS // 2)


@lru_cache(maxsize=None)
def _kernels(rows: int, width: int, lowrank: int, gated: bool):
    sizes = {"ROWS": rows, "HC": 4, "D": width, "HCD": 4 * width, "LOW": lowrank, "PARTS": PARTS, "EACH": PARTS // SIMDGROUPS,
             "GATED": int(gated)}
    header = "".join(f"constant constexpr uint {name} = {value};\n" for name, value in sizes.items()) + _BLOCK
    tag = f"d{width}_l{lowrank}_r{rows}{'_i' if gated else ''}"
    return (
        mx.fast.metal_kernel(name=f"mtplx_hc_block_down_{tag}", input_names=["normed", "w_down", "w_inject", "sigmoid"],
                             output_names=["mix", "inject"], header=header, source=_DOWN),
        mx.fast.metal_kernel(name=f"mtplx_hc_block_up_{tag}", input_names=["mix", "w_up", "normed", "sigmoid"],
                             output_names=["mixed"], header=header, source=_UP),
    )


def products(normed: mx.array, w_down: mx.array, w_up: mx.array, w_inject: Optional[mx.array], sigmoid: mx.array):
    """``(mixed [rows, width], inject [rows, 4] or None)`` from the normed streams ``[rows, 4 * width]``."""

    rows, width, lowrank, dtype = int(normed.shape[0]), int(normed.shape[1]) // 4, int(w_down.shape[0]), normed.dtype
    gated = w_inject is not None
    down, up = _kernels(rows, width, lowrank, gated)
    tiles, threads = -(-rows // TILE), 32 * SIMDGROUPS
    mix, inject = down(
        inputs=[normed, w_down, w_inject if gated else w_down, sigmoid],
        template=[("T", dtype)],
        grid=((lowrank // 8 + int(gated)) * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, lowrank), (rows, 4)],
        output_dtypes=[dtype, dtype],
    )
    (mixed,) = up(
        inputs=[mix, w_up, normed, sigmoid],
        template=[("T", dtype)],
        grid=(width // 8 * 128, tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )
    return mixed, (inject if gated else None)
