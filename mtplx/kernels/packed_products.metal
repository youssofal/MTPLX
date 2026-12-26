// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of packed_products.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

typedef tensor<device T, dextents<int, 2>, tensor_inline> rows_t;
typedef tensor<device uchar, dextents<int, 2>, tensor_inline> codes_t;
constexpr uint TILE = ROWS <= 8 ? 8 : 16, SHARE = (ROWS + 3) / 4;  // rows of a tile, and the most one SIMD group finishes
const uint rows = x_shape[0], K = x_shape[1], N = w_shape[0], groups = K / 64, parts = N <= NARROW ? 8 : 4;
const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, part = simd % parts;
const uint begin = 32 * (8 / parts) * threadgroup_position_in_grid.x, block = 32 * (simd / parts), col = begin + block;
threadgroup float4 sums[ROWS][MAX_K / 256], squares[ROWS][MAX_K / 256];
threadgroup float pieces[8][ROWS][32];
threadgroup atomic_uint doubts;
threadgroup ushort doubtful[ROWS * 64];
if (simd + lane == 0) atomic_store_explicit(&doubts, 0, memory_order_relaxed);

// Every row's sums over 64 activations and over their squares, once for all columns of this thread group.
for (uint i = 32 * simd + lane; i < rows * groups; i += 256) {
    const device vec<T, 4>* v = (const device vec<T, 4>*)(x + i / groups * K) + 16 * (i % groups);
    float4 sum = 0, square = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 16; ++j) {
        const float4 a = float4(v[j]);
        sum += a;
        square += a * a;
    }
    ((threadgroup float*)sums[i / groups])[i % groups] = sum.x + sum.y + sum.z + sum.w;
    ((threadgroup float*)squares[i / groups])[i % groups] = square.x + square.y + square.z + square.w;
}
if (col < N) {
    rows_t a(const_cast<device T*>(x), dextents<int, 2>(int(K), int(rows)));
    codes_t b(const_cast<device uchar*>((const device uchar*)w), dextents<int, 2>(int(K), int(N)));
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(TILE, 32, 64, false, true);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    typedef decltype(a.slice(0, 0)) left_t;
    typedef decltype(b.template slice<64, 32>(0, 0)) right_t;
    auto product = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();
    auto total = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < total.get_capacity(); ++i) total[i] = 0;
    #pragma clang loop unroll(disable)
    for (uint g = part; g < groups; g += parts) {
        left_t left = a.slice(int(64 * g), 0);
        right_t right = b.template slice<64, 32>(int(64 * g), int(col));
        multiply.run(left, right, product);
        const float scale = float(scales[(col + lane) * groups + g]);
        // Every lane takes part in the shuffle, also one whose element lies past the last row.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < total.get_capacity(); ++i)
            total[i] += product[i] * simd_shuffle(scale, ushort(total.get_multidimensional_index(i)[0] & 31));
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < total.get_capacity(); ++i) {
        if (!total.is_valid_element(i)) continue;
        const auto at = total.get_multidimensional_index(i);
        if (uint(at[1]) < rows) pieces[simd][at[1]][at[0]] = total[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (col < N) {
    const device vec<T, 4>* bias = (const device vec<T, 4>*)(biases + (col + lane) * groups);
    const device vec<T, 4>* scale = (const device vec<T, 4>*)(scales + (col + lane) * groups);
    float y[SHARE] = {}, ran[SHARE] = {}, added[SHARE] = {};
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SHARE; ++i) {
        const uint r = part + i * parts;
        if (r >= rows) break;
        for (uint p = 0; p < parts; ++p) {
            const float piece = pieces[simd - part + p][r][lane];
            y[i] += piece;
            ran[i] += piece * piece;
        }
    }
    #pragma clang loop unroll(disable)
    for (uint g = 0; g < groups / 4; ++g) {
        const float4 low = float4(bias[g]), high = low + 255 * float4(scale[g]), largest = max(low * low, high * high);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < SHARE; ++i) {
            const uint r = part + i * parts;
            if (r >= rows) break;
            y[i] += dot(sums[r][g], low);
            added[i] += dot(squares[r][g], largest);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SHARE; ++i) {
        const uint r = part + i * parts;
        if (r >= rows) break;
        const float root = 0x1p-24f * sqrt(16 * (added[i] + ran[i]) + 8 * y[i] * y[i]);
        const T down = T(y[i] - 8 * root), up = T(y[i] + 8 * root);
        if (as_type<ushort>(down) == as_type<ushort>(up)) out[N * r + col + lane] = down;
        else doubtful[atomic_fetch_add_explicit(&doubts, 1, memory_order_relaxed)] = ushort(r << 8 | (block + lane));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint count = atomic_load_explicit(&doubts, memory_order_relaxed);
if (ONE_ROW) {
    // One output a SIMD group. Of every 256 products a lane adds its own eight, codes and activations apart.
    for (uint i = simd; i < count; i += 8) {
        const uint r = doubtful[i] >> 8, c = begin + (doubtful[i] & 255);
        const device uint2* codes = (const device uint2*)w + c * (K / 8) + lane;
        const device vec<T, 4>* values = (const device vec<T, 4>*)x + r * (K / 4) + 2 * lane;
        float y = 0;
        #pragma clang loop unroll(disable)
        for (uint b = 0; b < K / 256; ++b) {
            const uint2 eight = codes[32 * b];
            const uint at = c * groups + 4 * b + lane / 8;
            const float scale = scales[at], bias = biases[at];
            float both = 0, sum = 0;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                const float4 a = float4(values[64 * b + h]), q = float4(as_type<uchar4>(eight[h]));
                sum = (((sum + a.x) + a.y) + a.z) + a.w;
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 4; ++k) both = both + a[k] * q[k];
            }
            y += scale * both + sum * bias;
        }
        const float whole = simd_sum(y);
        if (lane == 0) out[N * r + c] = T(whole);
    }
} else {
    // Four outputs a SIMD group, eight lanes each. A lane adds every eighth group of 64, eight products at a time.
    const uint stream = lane & 7;
    for (uint i = 4 * simd + lane / 8; i < count; i += 32) {
        const uint r = doubtful[i] >> 8, c = begin + (doubtful[i] & 255);
        float y = 0;
        #pragma clang loop unroll(disable)
        for (uint g = stream; g < groups; g += 8) {
            const uint at = c * groups + g;
            const float scale = scales[at], bias = biases[at];
            const device uint2* codes = (const device uint2*)w + 8 * at;
            const device uint4* values = (const device uint4*)x + r * (K / 8) + 8 * g;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                const float4 lo = float4(as_type<uchar4>(codes[j].x)) * scale + bias, hi = float4(as_type<uchar4>(codes[j].y)) * scale + bias;
                const float4 a = float4(as_type<vec<T, 4>>(values[j].xy)), b = float4(as_type<vec<T, 4>>(values[j].zw));
                float eight = 0;
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 4; ++k) eight += a[k] * lo[k];
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 4; ++k) eight += b[k] * hi[k];
                y += eight;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort d = 4; d; d >>= 1) y += simd_shuffle_down(y, d);
        if (stream == 0) out[N * r + c] = T(y);
    }
}

// END _SOURCE

// MARK: - _ROUNDED

typedef tensor<device T, dextents<int, 2>, tensor_inline> rows_t;
typedef tensor<threadgroup T, extents<int, 64, 32>, tensor_inline> weights_t;
const uint rows = x_shape[0], K = x_shape[1], N = w_shape[0], groups = K / 64;
const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint col = 64 * threadgroup_position_in_grid.x + 32 * simd;
threadgroup T weights[2][2][32 * 64];  // two SIMD groups, two turns
if (col >= N) return;
rows_t a(const_cast<device T*>(x), dextents<int, 2>(int(K), int(rows)));
constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 64, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
typedef decltype(a.slice(0, 0)) left_t;
auto total = multiply.template get_destination_cooperative_tensor<left_t, weights_t, float>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < total.get_capacity(); ++i) total[i] = 0;
const device uint4* codes = (const device uint4*)w + ulong(col + lane) * (K / 16);
const device T* scale = scales + (col + lane) * groups;
const device T* bias = biases + (col + lane) * groups;
uint4 next[4];
#pragma clang loop unroll(full)
for (uint j = 0; j < 4; ++j) next[j] = codes[j];
#pragma clang loop unroll(disable)
for (uint g = 0; g < groups; ++g) {
    threadgroup vec<T, 4>* column = (threadgroup vec<T, 4>*)weights[simd][g & 1] + 16 * lane;
    const float s = float(scale[g]), b = float(bias[g]);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) column[i] = vec<T, 4>(s * float4(as_type<uchar4>(next[i / 4][i % 4])) + b);
    if (g + 1 < groups) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) next[j] = codes[4 * (g + 1) + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    left_t left = a.slice(int(64 * g), 0);
    weights_t right(weights[simd][g & 1], extents<int, 64, 32>());
    multiply.run(left, right, total);
}
#pragma clang loop unroll(full)
for (ushort i = 0; i < total.get_capacity(); ++i) {
    if (!total.is_valid_element(i)) continue;
    const auto at = total.get_multidimensional_index(i);
    if (uint(at[1]) < rows) out[N * at[1] + col + at[0]] = T(total[i]);
}

// END _ROUNDED
