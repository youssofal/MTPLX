// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_mixer.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - unit.header
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define HC_UNROLL _Pragma("clang loop unroll(full)")

inline short2 hc_nax_coord(ushort lane) {
    const short quad = short(lane >> 2);
    const short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    const short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{col, row};
}

template <typename T>
inline T mtplx_hc_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T>
inline T mtplx_hc_silu(T v) {
    return v * mtplx_hc_exact_sigmoid(v);
}
// END unit.header

// MARK: - lanes.header
// Four lanes stand side by side on the same rows of a 16 x 16 piece, and each has read another row of weights.

// Before: e[c] is what lane c needs of my row. After: what I need of the four rows, in their order.
inline uint4 mtplx_turned(uint4 e, bool odd, bool high) {
    const uint2 keep = select(e.xz, e.yw, odd), give = select(e.yw, e.xz, odd);
    const uint2 got = simd_shuffle_xor(give, ushort(1));
    const uint4 f = select(uint4(keep.x, got.x, keep.y, got.y), uint4(got.x, keep.x, got.y, keep.y), odd);
    const uint2 stay = select(f.xy, f.zw, high), send = select(f.zw, f.xy, high);
    const uint2 came = simd_shuffle_xor(send, ushort(8));
    return select(uint4(stay, came), uint4(came, stay), high);
}

// The values of all four lanes, in the order of their rows.
inline uint4 mtplx_gathered(uint v, bool odd, bool high) {
    const uint other = simd_shuffle_xor(v, ushort(1));
    const uint2 two = select(uint2(v, other), uint2(other, v), odd);
    const uint2 far = simd_shuffle_xor(two, ushort(8));
    return select(uint4(two, far), uint4(far, two), high);
}
// END lanes.header

// MARK: - step.header
// What one lane asks memory for in one step of 32 columns: its row of weights with scale and bias, and its two rows of activations.
template <int WORDS>
struct mtplx_mixer_step {
    uint4 words[WORDS];
    uint factors;
    uint4 rows[2];
};

// Where that lane reads, as 32 bit distances from the start of each buffer. `ask` is one trip to memory: no load waits for another.
template <int WORDS, int COLUMNS_A_FACTOR>
struct mtplx_mixer_lane {
    const device uint* words;
    const device ushort* scales;
    const device ushort* biases;
    const device uint* rows;
    uint word0, factor0, row0[2];

    mtplx_mixer_step<WORDS> ask(const uint step) const thread {
        mtplx_mixer_step<WORDS> p;
        HC_UNROLL for (short j = 0; j < WORDS; ++j) p.words[j] = uint4(*reinterpret_cast<const device packed_uint4*>(words + (word0 + step * uint(4 * WORDS) + uint(4 * j))));
        const uint g = factor0 + step * 32u / uint(COLUMNS_A_FACTOR);
        p.factors = uint(scales[g]) | (uint(biases[g]) << 16);
        HC_UNROLL for (short r = 0; r < 2; ++r) p.rows[r] = uint4(*reinterpret_cast<const device packed_uint4*>(rows + (row0[r] + step * 16u)));
        return p;
    }
};

// The two rows of activations of this lane, eight columns each, in the unit's own registers.
template <typename T, typename Side>
inline void mtplx_mixer_rows(thread Side& left, const thread uint4* rows) {
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        const vec<T, 4> lo = as_type<vec<T, 4>>(rows[r].xy), hi = as_type<vec<T, 4>>(rows[r].zw);
        HC_UNROLL for (short c = 0; c < 4; ++c) { left[r * 4 + c] = lo[c]; left[8 + r * 4 + c] = hi[c]; }
    }
}

// The four rows of weights this lane feeds, eight columns each. It has read 32 columns of one of them and trades with three others.
template <typename T, int BITS, typename Side, int WORDS>
inline void mtplx_mixer_weights(thread Side& right, const mtplx_mixer_step<WORDS> here, const bool odd, const bool high) {
    uint4 low, top;  // columns 0 to 3 and 16 to 19 of this lane
    if constexpr (BITS == 8) {
        const uint4 a = here.words[0], b = here.words[WORDS - 1];
        low = mtplx_turned(uint4(a.x, a.z, b.x, b.z), odd, high);
        top = mtplx_turned(uint4(a.y, a.w, b.y, b.w), odd, high);
    } else {
        low = mtplx_turned(here.words[0], odd, high);
        top = low >> 16;
    }
    const uint4 f = mtplx_gathered(here.factors, odd, high);
    HC_UNROLL for (short m = 0; m < 4; ++m) {
        const float scale = float(as_type<T>(ushort(f[m]))), bias = float(as_type<T>(ushort(f[m] >> 16)));
        float4 first, second;
        if constexpr (BITS == 8) {
            first = scale * float4(as_type<uchar4>(low[m])) + bias;
            second = scale * float4(as_type<uchar4>(top[m])) + bias;
        } else {
            first = scale * float4((ushort4(ushort(low[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bias;
            second = scale * float4((ushort4(ushort(top[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bias;
        }
        HC_UNROLL for (short c = 0; c < 4; ++c) {
            right[m * 4 + c] = static_cast<T>(first[c]);
            right[16 + m * 4 + c] = static_cast<T>(second[c]);
        }
    }
}

// 16 rows by 32 rows of weights, 32 columns a step, sums in 32 bits.
constant constexpr auto mtplx_mixer_shape = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
// END step.header

// MARK: - down.source
    // One SIMD group takes 16 rows by 32 outputs of the narrow side of a mixer: 8,192 columns, one step after the other, because the
    // sum has an order. So its time is the number of trips to memory: one a step, begun while the step before is multiplied.
    constexpr int KD = HC * H;

    const int row0 = int(threadgroup_position_in_grid.y) * 16, out0 = int(threadgroup_position_in_grid.x) * 32;
    const int rows = metal::min(16, int(normed_shape[0]) - row0);
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));  // this lane's first column and first row in a piece of 16 x 16
    const bool odd = (at.x & 4) != 0, high = (at.x & 8) != 0;

    const uint line = uint(out0 + int(at.y) + (odd ? 8 : 0) + (high ? 16 : 0));  // one of the 32 rows of weights
    mtplx_mixer_lane<BITS / 4, GS> lane;
    lane.words = down_w;
    lane.scales = reinterpret_cast<const device ushort*>(down_scales);
    lane.biases = reinterpret_cast<const device ushort*>(down_biases);
    lane.rows = reinterpret_cast<const device uint*>(normed);
    lane.word0 = line * uint(KD * BITS / 32);
    lane.factor0 = line * uint(KD / GS);
    HC_UNROLL for (short r = 0; r < 2; ++r)  // a row past the last one repeats it: rows do not meet in a product, and only real ones are written
        lane.row0[r] = uint(row0 + metal::min(int(at.y + r * 8), rows - 1)) * uint(KD / 2) + uint(at.x);

    mpp::tensor_ops::matmul2d<mtplx_mixer_shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = product.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    HC_UNROLL for (short i = 0; i < 16; ++i) sum[i] = 0.0f;

    auto next = lane.ask(0);
    for (int step = 0; step < KD / 32; ++step) {
        const auto here = next;
        if (step + 1 < KD / 32) next = lane.ask(step + 1);
        mtplx_mixer_rows<T>(left, here.rows);
        mtplx_mixer_weights<T, BITS>(right, here, odd, high);
        product.run(left, right, sum);
    }

    const T share = T(1.0f / float(HC));
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        const int row = at.y + r * 8;
        if (row >= rows) continue;
        HC_UNROLL for (short part = 0; part < 2; ++part) {
            vec<T, 4> v;
            HC_UNROLL for (short c = 0; c < 4; ++c) v[c] = mtplx_hc_silu(T(float(static_cast<T>(sum[part * 8 + r * 4 + c])) * float(share)));
            *reinterpret_cast<device vec<T, 4>*>(small_out + size_t(row0 + row) * size_t(R) + size_t(out0 + part * 16 + at.x)) = v;
        }
    }
// END down.source

// MARK: - up.source
    // The way back: 256 narrow columns into every stream. One product a step gives 16 rows by 32 outputs, WIDE columns of each stream,
    // so one running sum is enough (two would not fit the registers beside the step that is on its way). The gate, the mean over the
    // streams and the write weights of the row follow in the same launch.
    constexpr int STEPS = R / 32;
    constexpr int WIDE = 32 / HC;

    const int row0 = int(threadgroup_position_in_grid.y) * 16, col0 = int(threadgroup_position_in_grid.x) * WIDE;
    const int rows = metal::min(16, int(small_shape[0]) - row0);
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));
    const bool odd = (at.x & 4) != 0, high = (at.x & 8) != 0;

    const int output = int(at.y) + (odd ? 8 : 0) + (high ? 16 : 0);  // of the 32, the one whose row of weights this lane reads
    const uint line = uint((output / WIDE) * H + col0 + output % WIDE);
    mtplx_mixer_lane<BITS / 4, GS> lane;
    lane.words = up_w;
    lane.scales = reinterpret_cast<const device ushort*>(up_scales);
    lane.biases = reinterpret_cast<const device ushort*>(up_biases);
    lane.rows = reinterpret_cast<const device uint*>(small);
    lane.word0 = line * uint(R * BITS / 32);
    lane.factor0 = line * uint(R / GS);
    uint row_of[2];
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        row_of[r] = uint(row0 + metal::min(int(at.y + r * 8), rows - 1));
        lane.row0[r] = row_of[r] * uint(R / 2) + uint(at.x);
    }

    mpp::tensor_ops::matmul2d<mtplx_mixer_shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = product.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    HC_UNROLL for (short i = 0; i < 16; ++i) sum[i] = 0.0f;

    auto next = lane.ask(0);
    for (int step = 0; step < STEPS; ++step) {
        const auto here = next;
        if (step + 1 < STEPS) next = lane.ask(step + 1);
        mtplx_mixer_rows<T>(left, here.rows);
        mtplx_mixer_weights<T, BITS>(right, here, odd, high);
        product.run(left, right, sum);
    }

    // This lane holds four columns of HC / 2 streams for its two rows: gate them. Each step is rounded as MLX's own chain rounds it.
    const T share = T(1.0f / float(HC));
    const int column = (at.x % WIDE), first = at.x / WIDE;  // with four streams the lane eight to the right holds the other two
    vec<T, 4> term[2][2];  // [row][stream first or first + HC / 2]
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        HC_UNROLL for (short part = 0; part < 2; ++part) {
            const vec<T, 4> value = *reinterpret_cast<const device vec<T, 4>*>(normed + ((row_of[r] * uint(HC) + uint(first + part * HC / 2)) * uint(H) + uint(col0 + column)));
            HC_UNROLL for (short c = 0; c < 4; ++c)
                term[r][part][c] = T(float(T(float(mtplx_hc_exact_sigmoid(static_cast<T>(sum[part * 8 + r * 4 + c]))) * float(value[c]))) + 0.0f);
        }
    }
    const auto add = [](const vec<T, 4> x, const vec<T, 4> so_far) {
        vec<T, 4> y;
        HC_UNROLL for (short c = 0; c < 4; ++c) y[c] = T(float(x[c]) + float(so_far[c]));
        return y;
    };
    const auto store = [&](const int row, const vec<T, 4> total) {
        if (row >= rows) return;
        vec<T, 4> mean;
        HC_UNROLL for (short c = 0; c < 4; ++c) mean[c] = T(float(total[c]) * float(share));
        *reinterpret_cast<device vec<T, 4>*>(mixed_out + (uint(row0 + row) * uint(H) + uint(col0 + column))) = mean;
    };
    if constexpr (HC == 4) {  // it finishes one of the two rows and hands the other over
        // (Values are chosen with select. Choosing between two places by index would put both in memory.)
        const uint4 upper = uint4(as_type<uint2>(term[0][0]), as_type<uint2>(term[0][1])), lower = uint4(as_type<uint2>(term[1][0]), as_type<uint2>(term[1][1]));
        const uint4 mine = select(upper, lower, high), theirs = simd_shuffle_xor(select(lower, upper, high), ushort(8));
        const uint4 even = select(mine, theirs, high), uneven = select(theirs, mine, high);  // streams 0 and 2, streams 1 and 3
        const vec<T, 4> total = add(as_type<vec<T, 4>>(uneven.xy), as_type<vec<T, 4>>(even.xy));
        store(at.y + (high ? 8 : 0), add(as_type<vec<T, 4>>(uneven.zw), add(as_type<vec<T, 4>>(even.zw), total)));
    } else {
        store(at.y, add(term[0][1], term[0][0]));
        store(at.y + 8, add(term[1][1], term[1][0]));
    }
    if constexpr (HAS_INJECT) {  // the first column's group also closes the write weights of its rows
        const int row = int(thread_index_in_simdgroup);
        if (col0 == 0 && row < rows) {
            HC_UNROLL for (int to = 0; to < HC; ++to) {
                float sum = 0.0f;
                HC_UNROLL for (int h = 0; h < HC; ++h) sum += inj_partials[(size_t(row0 + row) * size_t(HC) + size_t(h)) * size_t(HC) + size_t(to)];
                inject_out[size_t(row0 + row) * size_t(HC) + size_t(to)] = T(2.0f * float(mtplx_hc_exact_sigmoid(T(float(static_cast<T>(sum)) * float(share)))));
            }
        }
    }
// END up.source
