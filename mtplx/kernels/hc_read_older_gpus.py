# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection read's two products on M1 and M2, for a check of 2 to 15 rows.

``hc_verify_read`` turns a read (about eleven launches, 81 reads a round on the
35B) into three.  It was off before M3, because its products are the library's
wide vector kernel and the library does not use that kernel there: those GPUs
are limited by how many loads they can issue, and the wide kernel loads every
input row again for each output row.  The packs with 16-bit mixers
(Optimized-Speed and Optimized-Quality) therefore paid the long chain.

These two kernels do the same products in tiles of four output rows by four
input rows: 16 four-wide loads feed 128 multiply-adds, against 40 in the wide
kernel.  The norm, the gates, the stream sum and every rounding to 16 bits are
``hc_verify_read``'s own.

EXACTNESS.  Float32 sums, rounded to the stream type where the library rounds
them, in another order than the library's tiled matrix product (which itself
orders them differently from plain one-row decode).  A result therefore agrees
to the last bit or lands one 16-bit step away.  ``disagreement`` holds the
install probe to that on the model's own weights: the difference may not exceed
half a 16-bit step in the mean square.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import one_read_rows

#: Input rows of a tile.  More rows run as tiles of this many over the same weights.
TILE = 4
#: Simdgroups that share the long input row (8,192 values) of the down product, so its few outputs fill the GPU.
_PARTS = 8
#: Half a 16-bit step, relative: 2^-11 for float16, 2^-8 for bfloat16 (its 8-bit significand).
_BOUND = {mx.float16: 2.0**-11, mx.bfloat16: 2.0**-8}

_TILE = r"""
template <typename T>
inline T hc_sigmoid(T x, const device T* table) { return table[as_type<ushort>(x)]; }

// Adds eight columns of a tile: four output rows of `w` (stride `ld`) by R input rows of `x` (stride `xs`, from row
// `first`; a tile past the last row reads that row again and its sums are dropped).
template <int R, typename T>
inline void hc_tile(const device T* w, size_t ld, const device T* x, size_t xs, uint first, thread float (&acc)[4][R]) {
    typedef vec<T, 4> V;
    V a[R], b[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const device T* row = x + min(first + r, ROWS - 1) * xs;
        a[r] = *(const device V*)row;
        b[r] = *(const device V*)(row + 4);
    }
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        const float4 p = float4(*(const device V*)(w + o * ld));
        const float4 q = float4(*(const device V*)(w + o * ld + 4));
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[o][r] += dot(p, float4(a[r])) + dot(q, float4(b[r]));
    }
}
"""

# One threadgroup per four output rows (the last one holds the inject rows) and tile of input rows.
_DOWN = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.x;
    const uint first = threadgroup_position_in_grid.y * TILE;
    const bool gates = block >= LOW / 4;
    const device T* w = gates ? w_inject : w_down + size_t(block) * 4 * HCD;
    threadgroup float shared[PARTS][4][TILE];
    float acc[4][TILE];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        #pragma unroll
        for (int r = 0; r < TILE; ++r) acc[o][r] = 0.0f;
    }
    for (uint col = (sg * 32 + lane) * 8; col < HCD; col += PARTS * 256) {
        hc_tile<TILE>(w + col, HCD, normed + col, HCD, first, acc);
    }
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            const float part = simd_sum(acc[o][r]);
            if (lane == 0) shared[sg][o][r] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= 4 * TILE) return;
    const uint o = lane / TILE, r = lane % TILE, row = first + r;
    if (row >= ROWS) return;
    float total = shared[0][o][r];
    for (uint p = 1; p < PARTS; ++p) total += shared[p][o][r];
    const T scaled = static_cast<T>(total) / T(HC);
    if (gates) {
        if (GATED) inject[row * HC + o] = T(2) * hc_sigmoid(scaled, sigmoid);
    } else {
        mix[row * LOW + block * 4 + o] = scaled * hc_sigmoid(scaled, sigmoid);
    }
"""

# One simdgroup per output column and tile of input rows: the column's four up rows, one from each stream.
_UP = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint first = threadgroup_position_in_grid.y * TILE;
    float acc[4][TILE];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        #pragma unroll
        for (int r = 0; r < TILE; ++r) acc[o][r] = 0.0f;
    }
    for (uint col = lane * 8; col < LOW; col += 256) {
        hc_tile<TILE>(w_up + size_t(c) * LOW + col, size_t(D) * LOW, mix + col, LOW, first, acc);
    }
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        #pragma unroll
        for (int r = 0; r < TILE; ++r) acc[o][r] = simd_sum(acc[o][r]);
    }
    const uint row = first + lane;
    if (lane >= TILE || row >= ROWS) return;
    T total = T(0);
    for (uint s = 0; s < 4; ++s) {
        const T gate = hc_sigmoid(static_cast<T>(acc[s][lane]), sigmoid + 65536);
        const T one = gate * normed[size_t(row) * HCD + size_t(s) * D + c] + T(0);  // a stream's sum starts from +0
        total = s == 0 ? one : T(one + total);
    }
    mixed[size_t(row) * D + c] = total * T(1.0f / HC);
"""


def serves(hc: int, width: int, lowrank: int) -> bool:
    """M1 and M2, for four streams.  A lane adds eight columns at a time (the 35B's rank is 256, Flash-Next's 320)."""

    return one_read_rows.library_repeats_reads() and hc == 4 and width % 8 == 0 and lowrank % 8 == 0


@lru_cache(maxsize=None)
def _kernels(rows: int, width: int, lowrank: int, gated: bool):
    sizes = {"ROWS": rows, "HC": 4, "D": width, "HCD": 4 * width, "LOW": lowrank, "PARTS": _PARTS, "TILE": min(rows, TILE), "GATED": int(gated)}
    header = "".join(f"constant constexpr uint {name} = {value};\n" for name, value in sizes.items()) + _TILE
    tag = f"d{width}_l{lowrank}_r{rows}{'_i' if gated else ''}"
    return (
        mx.fast.metal_kernel(name=f"mtplx_hc_tile_down_{tag}", input_names=["normed", "w_down", "w_inject", "sigmoid"],
                             output_names=["mix", "inject"], header=header, source=_DOWN),
        mx.fast.metal_kernel(name=f"mtplx_hc_tile_up_{tag}", input_names=["mix", "w_up", "normed", "sigmoid"],
                             output_names=["mixed"], header=header, source=_UP),
    )


def products(normed: mx.array, w_down: mx.array, w_up: mx.array, w_inject: Optional[mx.array], sigmoid: mx.array):
    """``(mixed [rows, width], inject [rows, 4] or None)`` from the normed streams ``[rows, 4 * width]``."""

    rows, width, lowrank, dtype = int(normed.shape[0]), int(normed.shape[1]) // 4, int(w_down.shape[0]), normed.dtype
    gated = w_inject is not None
    down, up = _kernels(rows, width, lowrank, gated)
    tiles, threads = -(-rows // TILE), 32 * _PARTS
    mix, inject = down(
        inputs=[normed, w_down, w_inject if gated else w_down, sigmoid],
        template=[("T", dtype)],
        grid=((lowrank // 4 + int(gated)) * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, lowrank), (rows, 4)],
        output_dtypes=[dtype, dtype],
    )
    (mixed,) = up(
        inputs=[mix, w_up, normed, sigmoid],
        template=[("T", dtype)],
        grid=(width // 4 * 128, tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )
    return mixed, (inject if gated else None)


def disagreement(want: mx.array, got: mx.array) -> Optional[str]:
    """None when ``got`` is the library's result to within half a 16-bit step in the mean square, else what differs."""

    a, b = want.astype(mx.float32), got.astype(mx.float32)
    off = mx.sqrt(mx.mean(mx.square(a - b)) / mx.maximum(mx.mean(mx.square(a)), 1e-30)).item()
    return None if off <= _BOUND[want.dtype] else f"relative difference {off:.2e}, allowed {_BOUND[want.dtype]:.2e}"
