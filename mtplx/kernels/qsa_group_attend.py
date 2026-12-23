# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attention of a round that several streams share, on the matrix units (M5 and later).

Every row attends to its own list of tokens in its stream's pages. All query heads of one K/V
head use the same tokens, so their K and V rows are fetched once and multiplied together; the
row-by-row kernels fetch the V rows once per query head. The softmax between the two launches is
the library's. The sums run in another order than there (class C): one lossless stream keeps the
row-by-row kernels.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels.first_use import Mismatch

CUT = "group_attention"
HEAD_DIM = 256
SHARED = 8  # query heads per K/V head
#: Largest distance to 32-bit arithmetic. Rounding q, K, V and the output to 16 bits alone is 0.2 to 0.4%.
MAX_ERROR = 0.01

_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using mpp::tensor_ops::matmul2d_descriptor;

// Where a listed token's row starts in a pool of pages [P, heads, page, D].
template <typename T>
inline const device T* row_of(const device T* pool, const device int* pages, uint token, uint head, uint heads, uint page) {
    return pool + ((size_t(pages[token / page]) * heads + head) * page + token % page) * 256;
}
"""

_UNIT = r"""
const uint R = token_idx_shape[1], S = token_idx_shape[2], KV = pool_shape[1], PAGE = pool_shape[2];
const uint unit = threadgroup_position_in_grid.y;  // one row of one stream under one K/V head
const uint r = unit % R, kv = unit / R % KV, b = unit / (R * KV);
const uint part = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const device int* listed = token_idx + (b * R + r) * S;
const device int* pages = page_table + b * page_table_shape[1];
"""

# 8 heads x 32 tokens a thread group; four SIMD groups take 64 of the 256 columns each.
_SCORES = _UNIT + r"""
const uint first = 32 * threadgroup_position_in_grid.x, start = min(first, S - 32), at = start + lane;
threadgroup uint4 keys[4][32][8];
const device uint4* from = (const device uint4*)(row_of(pool, pages, uint(listed[at]), kv, KV, PAGE) + 64 * part);
#pragma clang loop unroll(full)
for (uint j = 0; j < 8; ++j) keys[part][lane][j] = from[j];
simdgroup_barrier(mem_flags::mem_threadgroup);
typedef tensor<device T, dextents<int, 2>, tensor_inline> query_t;
typedef tensor<threadgroup T, extents<int, 64, 32>, tensor_inline> key_t;
query_t queries(const_cast<device T*>(q) + (b * KV + kv) * 8 * R * 256, dextents<int, 2>(int(R * 256), 8));
constexpr auto shape = matmul2d_descriptor(8, 32, 64, false, true);
mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
typedef decltype(queries.template slice<64, 8>(0, 0)) left_t;
auto got = multiply.template get_destination_cooperative_tensor<left_t, key_t, float>();
left_t left = queries.template slice<64, 8>(int(r * 256 + 64 * part), 0);
key_t right((threadgroup T*)keys[part], extents<int, 64, 32>());
multiply.run(left, right, got);
threadgroup float sums[4][8][32];
#pragma clang loop unroll(full)
for (ushort i = 0; i < got.get_capacity(); ++i) {
    if (!got.is_valid_element(i)) continue;
    const auto p = got.get_multidimensional_index(i);
    sums[part][p[1]][p[0]] = got[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool seen = token_ok[(b * R + r) * S + at];
for (uint h = part; h < 8; h += 4) {
    const float y = sums[0][h][lane] + sums[1][h][lane] + sums[2][h][lane] + sums[3][h][lane];
    if (at >= first) out[(((b * KV + kv) * 8 + h) * R + r) * S + at] = seen ? y * scale[0] : -INFINITY;
}
"""

# 8 heads x 32 columns a thread group; eight SIMD groups take every eighth run of 32 tokens.
_VALUES = _UNIT + r"""
const uint col = 32 * threadgroup_position_in_grid.x;
threadgroup uint4 stage[8][32][4];
typedef tensor<device float, dextents<int, 2>, tensor_inline> weight_t;
typedef tensor<threadgroup T, extents<int, 32, 32>, tensor_inline> value_t;
weight_t weights(const_cast<device float*>(probs) + (b * KV + kv) * 8 * R * S, dextents<int, 2>(int(R * S), 8));
constexpr auto shape = matmul2d_descriptor(8, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
typedef decltype(weights.template slice<32, 8>(0, 0)) left_t;
auto total = multiply.template get_destination_cooperative_tensor<left_t, value_t, float>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < total.get_capacity(); ++i) total[i] = 0;
#pragma clang loop unroll(disable)
for (uint first = 32 * part; first < S; first += 256) {
    const uint start = min(first, S - 32), at = start + lane;  // the last run steps back; what it has seen counts zero
    const device uint4* from = (const device uint4*)(row_of(pool, pages, uint(listed[at]), kv, KV, PAGE) + col);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) stage[part][lane][j] = at >= first ? from[j] : uint4(0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    left_t left = weights.template slice<32, 8>(int(r * S + start), 0);
    value_t right((threadgroup T*)stage[part], extents<int, 32, 32>());
    multiply.run(left, right, total);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float sums[8][8][32];
#pragma clang loop unroll(full)
for (ushort i = 0; i < total.get_capacity(); ++i) {
    if (!total.is_valid_element(i)) continue;
    const auto p = total.get_multidimensional_index(i);
    sums[part][p[1]][p[0]] = total[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float y = 0;  // each SIMD group finishes one head
#pragma clang loop unroll(full)
for (uint p = 0; p < 8; ++p) y += sums[p][part][lane];
out[(((b * KV + kv) * 8 + part) * R + r) * 256 + col + lane] = T(y);
"""


@cache
def _kernel(name: str, inputs: tuple[str, ...], source: str):
    return mx.fast.metal_kernel(
        name="mtplx_qsa_group_" + name, input_names=list(inputs), output_names=["out"], header=_HEADER, source=source)


def attention(q, k_pages, v_pages, page_table, token_idx, token_ok, scale: float) -> mx.array:
    """``[B, H, R, 256]``: every row of ``q`` over its own ``token_idx [B, R, S]`` in its stream's pages."""

    from mtplx.float32_operand import float32_operand

    (batch, heads, rows, dim), selected, kv = q.shape, token_idx.shape[-1], k_pages.shape[1]
    units, table = batch * kv * rows, page_table.astype(mx.int32)
    launch_cuts.engaged(CUT)
    (scores,) = _kernel("scores", ("q", "pool", "page_table", "token_idx", "token_ok", "scale"), _SCORES)(
        inputs=[q, k_pages, table, token_idx, token_ok, float32_operand(scale).reshape(1)], template=[("T", q.dtype)],
        grid=(128 * ((selected + 31) // 32), units, 1), threadgroup=(128, 1, 1),
        output_shapes=[(batch, kv, SHARED, rows, selected)], output_dtypes=[mx.float32])
    (out,) = _kernel("values", ("probs", "pool", "page_table", "token_idx"), _VALUES)(
        inputs=[mx.softmax(scores, axis=-1), v_pages, table, token_idx], template=[("T", q.dtype)],
        grid=(256 * (dim // 32), units, 1), threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, rows, dim)], output_dtypes=[q.dtype])
    return out


def available() -> bool:
    return mx.default_device() == mx.gpu and nax_detect.nax_available()


PROVEN: set = set()  # types this Mac attends right, see ``qwen4_qproduct.install_group_kernels``


def check(dtype) -> tuple[float | None, Mismatch | None]:
    """Its error, or why it must not serve."""

    distance = error(dtype)
    if distance <= MAX_ERROR:  # False for NaN
        return distance, None
    return None, Mismatch(f"error {distance:.4f}")


def serves(q, k_pages, token_idx) -> bool:
    from mtplx.kernels.qwen4_qproduct import in_group_round

    kv = int(k_pages.shape[1])
    return (
        in_group_round() and q.dtype in PROVEN and int(q.shape[-1]) == HEAD_DIM and int(q.shape[1]) == SHARED * kv and int(token_idx.shape[-1]) >= 32
        and token_idx.dtype == mx.int32 and q.dtype == k_pages.dtype
    )


def error(dtype, attend=None) -> float:
    """Distance to 32-bit arithmetic: two streams, three rows each, blocks of four tokens, lists that end in part of a run and hold hidden tokens."""

    batch, kv, rows, page, selected = 2, 2, 3, 64, 100
    keys = iter(mx.random.split(mx.random.key(35), 8))
    pool = lambda: mx.random.normal((10, kv, page, HEAD_DIM), key=next(keys)).astype(dtype)
    k_pages, v_pages = pool(), pool()
    q = (mx.random.normal((batch, kv * SHARED, rows, HEAD_DIM), key=next(keys))).astype(dtype)
    table = mx.random.permutation(10, key=next(keys)).reshape(batch, 5).astype(mx.int32)
    blocks = mx.sort(mx.argsort(mx.random.uniform(shape=(batch, rows, 5 * page // 4), key=next(keys)), axis=-1)[..., :selected // 4], axis=-1)
    listed = (blocks[..., None] * 4 + mx.arange(4)).reshape(batch, rows, selected).astype(mx.int32)
    seen = mx.random.uniform(shape=listed.shape, key=next(keys)) < 0.9
    got = (attend or attention)(q, k_pages, v_pages, table, listed, seen, HEAD_DIM**-0.5).astype(mx.float32)

    def rows_of(pool):  # [B, KV, R, S, D]
        where = mx.take_along_axis(mx.broadcast_to(table[:, None], (batch, rows, 5)), listed // page, axis=-1)
        return pool[where, :, listed % page].astype(mx.float32).transpose(0, 3, 1, 2, 4)

    wide = q.reshape(batch, kv, SHARED, rows, HEAD_DIM).astype(mx.float32)
    scores = (wide[..., None, :] * rows_of(k_pages)[:, :, None]).sum(-1) * HEAD_DIM**-0.5
    probs = mx.softmax(mx.where(seen[:, None, None], scores, -mx.inf), axis=-1)
    exact = (probs[..., None] * rows_of(v_pages)[:, :, None]).sum(-2).reshape(got.shape)
    return float((mx.linalg.norm(got - exact) / mx.linalg.norm(exact)).item())


launch_cuts.register(CUT, "C", "attention of a round several streams share: each value row fetched once for eight heads", None,
                     replay_markers=("mtplx_qsa_group_values",))
