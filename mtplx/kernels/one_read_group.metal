// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of one_read_group.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

const uint K = x_shape[1], N = w_shape[0], groups = K / 64;
const uint first = WALKS > 1 ? thread_position_in_grid.y * ROWS : 0;
const uint col = thread_position_in_grid.x >> 3, stream = thread_position_in_grid.x & 7;
const device uint4* codes = (const device uint4*)w;
const device uint4* values = (const device uint4*)x + first * (K / 8);
float y[ROWS] = {};
#pragma clang loop unroll(disable)
for (uint g = stream; g < groups; g += 8) {
    const uint at = col * groups + g;
    const float scale = scales[at], bias = biases[at];
    #pragma clang loop unroll(disable)
    for (uint q = 0; q < 4; ++q) {
        const uint4 packed = codes[4 * at + q];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const float4 lo = float4(as_type<uchar4>(packed[2 * j])) * scale + bias;
            const float4 hi = float4(as_type<uchar4>(packed[2 * j + 1])) * scale + bias;
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = values[r * (K / 8) + 8 * g + 2 * q + j];
                const float4 a = float4(as_type<vec<T, 4>>(v.xy)), b = float4(as_type<vec<T, 4>>(v.zw));
                float eight = 0;  // the library rounds after every eight products
                #pragma unroll
                for (uint i = 0; i < 4; ++i) eight += a[i] * lo[i];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) eight += b[i] * hi[i];
                y[r] += eight;
            }
        }
    }
}
#pragma unroll
for (ushort d = 4; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0) for (uint r = 0; r < ROWS; ++r) out[N * (first + r) + col] = T(y[r]);

// END _SOURCE
