// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nemochonk_trunk.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _GATES

if (tid < 96 * 32) {
    const uint channel = tid / 32;
    const uint lane = tid % 32;
    const device vec<T, 4>* inputs = (const device vec<T, 4>*)raw;
    const device vec<T, 4>* matrix = (const device vec<T, 4>*)gate_w;
    float y[ROWS] = {};
    for (uint base = lane; base < 768; base += 256) {
        float part[ROWS] = {};
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint k = base + 32 * j;
            const float4 w = float4(matrix[768 * channel + k]);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r)
                part[r] += dot(w, float4(inputs[768 * r + k]));
        }
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) y[r] += part[r];
    }
    #pragma unroll
    for (ushort d = 16; d; d >>= 1) {
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
    }
    if (lane == 0)
        for (uint r = 0; r < ROWS; ++r) gates[96 * r + channel] = T(y[r]);
    return;
}
tid -= 96 * 32;

// END _GATES

// MARK: - _AFFINE

const uint K = WIDTH ? WIDTH : x_shape[2], N = w_shape[0];
const uint col = tid >> 3;
const uint stream = tid & 7;
const device uint4* codes = (const device uint4*)w;
const device uint4* activations = (const device uint4*)x;
constexpr uint blocks = 16 / BITS;  // eight-value blocks per 128-bit load
float y[ROWS] = {};
#pragma clang loop unroll(disable)
for (uint g = stream; g < K / 64; g += 8) {
    const uint p = col * (K / 64) + g;
    const float s = scales[p], bias = biases[p];
    const float4 scale = BITS == 4 ? float4(s, s / 16, s, s / 16) : float4(s);
    #pragma clang loop unroll(disable)
    for (uint first = 0; first < 8; first += blocks) {
        const uint4 packed = codes[(p * 8 + first) / blocks];
        #pragma unroll
        for (uint j = 0; j < blocks; ++j) {
            float4 lo, hi;
            if (BITS == 4) {
                // FP16 spacing is 1 at 1024. Recover both masked bytes exactly,
                // keeping the high nibble scaled by 16 until the FP32 product.
                const uint2 q(packed[j], packed[j] >> 8);
                const half4 e = as_type<half4>((q & 0x000f000fu) | 0x64006400u) - 1024.h;
                const half4 o = as_type<half4>((q & 0x00f000f0u) | 0x64006400u) - 1024.h;
                lo = float4(e.x, o.x, e.z, o.z);
                hi = float4(e.y, o.y, e.w, o.w);
            } else {
                lo = float4(as_type<uchar4>(packed[2 * j]));
                hi = float4(as_type<uchar4>(packed[2 * j + 1]));
            }
            lo = lo * scale + bias;
            hi = hi * scale + bias;
            // Each decoded weight feeds every row before the next load.
            // Preserve the eight-product FP32 subtotal and its rounding point.
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = activations[r * (K / 8) + g * 8 + first + j];
                const float4 a = float4(as_type<vec<T, 4>>(v.xy));
                const float4 b = float4(as_type<vec<T, 4>>(v.zw));
                float part = 0;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) part += a[i] * lo[i];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) part += b[i] * hi[i];
                y[r] += part;
            }
        }
    }
}
#pragma unroll
for (ushort d = 4; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0)
    for (uint r = 0; r < ROWS; ++r) out[N * r + col] = T(y[r]);

// END _AFFINE

// MARK: - _TURN

template <typename T, bool SPLIT, bool SQUARE>
inline void nc_turn(const device T* x, const device int8_t* signs, device int8_t* planes, device float* units, device float* sums,
                    uint K, uint2 at, uint lane) {
    const uint g = at.x, row = at.y, i = 64 * g + lane;
    float2 v = float2(float(x[row * K + i]), float(x[row * K + i + 32]));
    const float2 sign = float2(signs[i], signs[i + 32]);
    if (SQUARE) {  // the feed-forward activation: 16 tanh(v / 16), negative values off, squared
        const float2 c = float2(vec<T, 2>(16 * tanh(v * 0.0625f)));
        v = select(float2(vec<T, 2>(c * c)), float2(0), v <= 0);
    }
    v *= sign;
    #pragma unroll
    for (uint bit = 1; bit < 32; bit <<= 1) {
        const float2 other = simd_shuffle_xor(v, bit);
        v = lane & bit ? other - v : v + other;
    }
    v = float2(vec<T, 2>(v * 0.17677669529663687f * sign));
    const float top = simd_max(max(abs(v.x), abs(v.y)));
    const float unit = top > 0 ? as_type<float>(as_type<uint>(top) & 0x7f800000u) * 0x1p-13f : 1;
    const int2 whole = int2(rint(v / unit)), high = (whole + 128) >> 8, low = whole - (high << 8);
    // Nibbles leave a word as four even weights, then four odd ones, so x waits in that order: 16 even, 16 odd.
    const uint to = 64 * g + (SPLIT ? 16 * (lane & 1) + lane / 2 : lane);
    #pragma unroll
    for (uint half32 = 0; half32 < 2; ++half32) {
        planes[2 * row * K + to + 32 * half32] = high[half32];
        planes[(2 * row + 1) * K + to + 32 * half32] = low[half32];
    }
    const float sum = simd_sum(v.x + v.y);
    if (lane == 0) {
        units[row * (K / 64) + g] = unit;
        sums[row * (K / 64) + g] = sum;
    }
}

// END _TURN

// MARK: - _BYTES

typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> planes_t;
typedef mpp::tensor_ops::matmul2d_descriptor plan;
constexpr uint STREAMS = 8, WORDS = BITS / 4, HALVES = TILE / 16;  // words of a column that one lane feeds into 32 weights; eight rows of x a half
const uint K = planes_shape[1], N = w_shape[0], rows = units_shape[0], groups = K / 64;
const uint col = 32 * threadgroup_position_in_grid.x, stream = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
// How a register tile lies over the lanes: this one holds weights 4 across .. + 3, and later the sums of two rows
// of x (both bytes) in every half, of the columns down, + 8, + 16 and + 24. Any other layout fails the load check.
const uint across = ((lane >> 2) & 2) | (lane & 1), down = ((lane >> 2) & 4) | ((lane >> 1) & 3), first = 2 * across;
constexpr auto shape = plan(32, TILE, 32, false, true, false, plan::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
planes_t x(const_cast<device int8_t*>(planes), dextents<int, 2>(int(K), TILE));
typedef tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline> left_t;
typedef decltype(x.template slice<32, TILE>(0, 0)) right_t;
auto codes = multiply.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto part = multiply.template get_destination_cooperative_tensor<left_t, right_t, int>();
uint ahead[4][2][WORDS];
float4 scale_ahead = 0, bias_ahead = 0;
float2 total[4][HALVES] = {};
auto fetch = [&](uint g) {
    EACH(c, 4) {
        const uint at = (col + down + 8 * c) * groups + g;
        EACH(h, 2) EACH(j, WORDS) ahead[c][h][j] = w[at * 2 * BITS + BITS * h + 4 * j + across];
        scale_ahead[c] = float(scales[at]);
        bias_ahead[c] = float(biases[at]);
    }
};
if (stream < groups) fetch(stream);
#pragma clang loop unroll(disable)
for (uint g = stream; g < groups; g += STREAMS) {
    uint now[4][2][WORDS];
    EACH(c, 4) EACH(h, 2) EACH(j, WORDS) now[c][h][j] = ahead[c][h][j];
    // An eight-bit code goes in as the signed byte q - 128; the bias takes the 128 back.
    const float4 scale = scale_ahead, bias = BITS == 4 ? bias_ahead : fma(scale_ahead, 128, bias_ahead);
    if (g + STREAMS < groups) fetch(g + STREAMS);
    EACH(i, TILE) part[i] = 0;
    EACH(h, 2) {
        EACH(c, 4) EACH(f, 2) {
            const char4 four = as_type<char4>(BITS == 4 ? (now[c][h][0] >> (4 * f)) & 0x0f0f0f0fu : now[c][h][f % WORDS] ^ 0x80808080u);
            EACH(j, 4) codes[16 * (c / 2) + 8 * f + 4 * (c % 2) + j] = four[j];
        }
        right_t bytes = x.template slice<32, TILE>(int(64 * g + 32 * h), 0);
        multiply.run(codes, bytes, part);
    }
    EACH(u, HALVES) EACH(r, 2) {
        const uint row = 8 * u + first + r;
        if (row >= rows) continue;
        const float unit = units[row * groups + g], sum = sums[row * groups + g];
        EACH(c, 4) {
            const uint i = 4 * (HALVES == 1 ? c : 4 * (c / 2) + 2 * u + c % 2) + 2 * r;
            const int whole = 256 * int(part[i]) + int(part[i + 1]);
            total[c][u][r] += float(whole) * (scale[c] * unit) + bias[c] * sum;
        }
    }
}
threadgroup float sums_of[STREAMS][8 * HALVES][32];
EACH(c, 4) EACH(u, HALVES) EACH(r, 2) sums_of[stream][8 * u + first + r][down + 8 * c] = total[c][u][r];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (stream == 0) EACH(r, 8 * HALVES) {
    if (r >= rows) break;
    float y = 0;
    EACH(s, STREAMS) y += sums_of[s][r][lane];
    out[N * r + col + lane] = T(y);
}

// END _BYTES

// MARK: - _FP8

const uint K = x_shape[2], N = w_shape[0];
const uint tid = thread_position_in_grid.x, col = tid >> 4, stream = tid & 15;
const device uint4* codes = (const device uint4*)w;
const device uint4* activations = (const device uint4*)x;
float y[ROWS] = {};
#pragma clang loop unroll(disable)
for (uint g = stream; g < K / 32; g += 16) {
    const uint p = col * (K / 32) + g;
    float part[ROWS] = {};
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < 2; ++i) {
        const uint4 packed = codes[2 * p + i];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            // FP16 holds every 8-bit float at 1/256 of its value: same sign and mantissa, wider exponent.
            const ushort4 a = ushort4(as_type<uchar4>(packed[2 * j])), b = ushort4(as_type<uchar4>(packed[2 * j + 1]));
            const float4 lo = float4(as_type<half4>(ushort4((a & 0x80) << 8 | (a & 0x7f) << 7)));
            const float4 hi = float4(as_type<half4>(ushort4((b & 0x80) << 8 | (b & 0x7f) << 7)));
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = activations[r * (K / 8) + 4 * g + 2 * i + j];
                part[r] += dot(lo, float4(as_type<vec<T, 4>>(v.xy)));
                part[r] += dot(hi, float4(as_type<vec<T, 4>>(v.zw)));
            }
        }
    }
    const float scale = as_type<float>((uint(scales[p]) + 8) << 23);
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += scale * part[r];
}
#pragma unroll
for (ushort d = 8; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0)
    for (uint r = 0; r < ROWS; ++r) out[N * r + col] = T(y[r]);

// END _FP8
