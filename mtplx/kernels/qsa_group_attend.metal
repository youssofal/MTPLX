// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_group_attend.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SCORES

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

// END _SCORES

// MARK: - _VALUES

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

// END _VALUES
