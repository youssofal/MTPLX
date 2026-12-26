// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_mixer.py. Each piece between MARK and END reaches Metal exactly as written.
// The header of hc_prefill_nax.py stands in front of them (the unit's lanes, the sigmoid, SiLU).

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

// MARK: - turn.header
// What one lane asks memory for in one turn: TURN columns of its own row of weights, and its columns of its rows of activations.
template <int WORDS, int FACTORS, int TM, int STEPS>
struct mtplx_mixer_turn {
    uint4 words[WORDS];
    uint factors[FACTORS];
    uint4 rows[TM][2][STEPS];
};

// The same for one step of 32 columns of the way back, two streams a product.
template <int WORDS, int PAIRS>
struct mtplx_mixer_step {
    uint4 words[PAIRS][WORDS];
    uint factors[PAIRS];
    uint4 rows[2];
};
// END turn.header

// MARK: - down.source
    // One SIMD group takes 16 * TM rows by 32 outputs of the narrow side of a mixer: 8,192 columns, one after the other, because
    // the sum has an order. So its time is the number of trips to memory. Everything a turn needs is asked for in one trip,
    // and that trip starts while the turn before is multiplied.
    constexpr int KD = HC * H;
    constexpr int TURNS = KD / TURN;
    constexpr int STEPS = TURN / 32;
    constexpr int WORDS = TURN * BITS / 128;
    constexpr int FACTORS = TURN > GS ? TURN / GS : 1;

    const int row0 = int(threadgroup_position_in_grid.y) * 16 * TM, out0 = int(threadgroup_position_in_grid.x) * 32;
    const int rows = metal::min(16 * TM, int(normed_shape[0]) - row0);
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));  // this lane's first column and first row in a piece
    const bool odd = (at.x & 4) != 0, high = (at.x & 8) != 0;

    // This lane reads one of the 32 rows of weights and trades with the three beside it.
    const size_t line = size_t(out0 + int(at.y) + (odd ? 8 : 0) + (high ? 16 : 0));
    const device packed_uint4* words = reinterpret_cast<const device packed_uint4*>(
        reinterpret_cast<const device uint8_t*>(down_w) + line * size_t(KD * BITS / 8));
    const device ushort* scale = reinterpret_cast<const device ushort*>(down_scales) + line * size_t(KD / GS);
    const device ushort* bias = reinterpret_cast<const device ushort*>(down_biases) + line * size_t(KD / GS);
    // A row past the last one repeats it: rows do not meet in a product, and only real ones are written.
    const device packed_uint4* line_of[TM][2];
    HC_UNROLL for (short i = 0; i < TM; ++i) {
        HC_UNROLL for (short r = 0; r < 2; ++r) {
            const int row = row0 + metal::min(int(i * 16 + at.y + r * 8), rows - 1);
            line_of[i][r] = reinterpret_cast<const device packed_uint4*>(normed + size_t(row) * size_t(KD) + size_t(2 * at.x));
        }
    }
    const auto ask = [&](const int t) {
        mtplx_mixer_turn<WORDS, FACTORS, TM, STEPS> p;
        HC_UNROLL for (int i = 0; i < WORDS; ++i) p.words[i] = uint4(words[t * WORDS + i]);
        HC_UNROLL for (int i = 0; i < FACTORS; ++i) {
            const int g = t * TURN / GS + i;
            p.factors[i] = uint(scale[g]) | (uint(bias[g]) << 16);
        }
        HC_UNROLL for (short i = 0; i < TM; ++i) {
            HC_UNROLL for (short r = 0; r < 2; ++r) {
                HC_UNROLL for (short s = 0; s < STEPS; ++s) p.rows[i][r][s] = uint4(line_of[i][r][4 * (t * STEPS + s)]);
            }
        }
        return p;
    };

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = product.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum0 = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto sum1 = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    HC_UNROLL for (short i = 0; i < 16; ++i) { sum0[i] = 0.0f; sum1[i] = 0.0f; }

    auto next = ask(0);
    for (int t = 0; t < TURNS; ++t) {
        const auto here = next;
        if (t + 1 < TURNS) next = ask(t + 1);
        uint4 factors[FACTORS];
        HC_UNROLL for (short i = 0; i < FACTORS; ++i) factors[i] = mtplx_gathered(here.factors[i], odd, high);
        HC_UNROLL for (short s = 0; s < STEPS; ++s) {  // 32 columns
            uint4 low, top;  // this lane's first and last four columns, in the four rows of weights it feeds
            if constexpr (BITS == 8) {
                const uint4 a = here.words[2 * s], b = here.words[2 * s + 1];
                low = mtplx_turned(uint4(a.x, a.z, b.x, b.z), odd, high);
                top = mtplx_turned(uint4(a.y, a.w, b.y, b.w), odd, high);
            } else {
                low = mtplx_turned(here.words[s], odd, high);
                top = low >> 16;
            }
            const uint4 f = factors[FACTORS > 1 ? s * 32 / GS : 0];
            HC_UNROLL for (short m = 0; m < 4; ++m) {
                const float sc = float(as_type<T>(ushort(f[m]))), bi = float(as_type<T>(ushort(f[m] >> 16)));
                float4 first, second;
                if constexpr (BITS == 8) {
                    first = sc * float4(as_type<uchar4>(low[m])) + bi;
                    second = sc * float4(as_type<uchar4>(top[m])) + bi;
                } else {
                    first = sc * float4((ushort4(ushort(low[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bi;
                    second = sc * float4((ushort4(ushort(top[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bi;
                }
                HC_UNROLL for (short c = 0; c < 4; ++c) {
                    right[m * 4 + c] = static_cast<T>(first[c]);
                    right[16 + m * 4 + c] = static_cast<T>(second[c]);
                }
            }
            HC_UNROLL for (short i = 0; i < TM; ++i) {
                HC_UNROLL for (short r = 0; r < 2; ++r) {
                    const uint4 v = here.rows[i][r][s];
                    const vec<T, 4> lo = as_type<vec<T, 4>>(v.xy), hi = as_type<vec<T, 4>>(v.zw);
                    HC_UNROLL for (short c = 0; c < 4; ++c) { left[r * 4 + c] = lo[c]; left[8 + r * 4 + c] = hi[c]; }
                }
                if (i == 0) product.run(left, right, sum0); else product.run(left, right, sum1);
            }
        }
    }

    const T share = T(1.0f / float(HC));
    HC_UNROLL for (short i = 0; i < TM; ++i) {
        HC_UNROLL for (short r = 0; r < 2; ++r) {
            const int row = i * 16 + at.y + r * 8;
            if (row >= rows) continue;
            HC_UNROLL for (short half_ = 0; half_ < 2; ++half_) {
                vec<T, 4> v;
                HC_UNROLL for (short c = 0; c < 4; ++c) {
                    const T raw = static_cast<T>(i == 0 ? sum0[half_ * 8 + r * 4 + c] : sum1[half_ * 8 + r * 4 + c]);
                    v[c] = mtplx_hc_silu(T(float(raw) * float(share)));
                }
                *reinterpret_cast<device vec<T, 4>*>(small_out + size_t(row0 + row) * size_t(R) + size_t(out0 + half_ * 16 + at.x)) = v;
            }
        }
    }
// END down.source

// MARK: - up.source
    // The way back: 256 narrow columns into 16 columns of every stream, 16 rows a SIMD group. The gate, the mean over the streams
    // and the write weights of the row follow in the same launch. Each trip to memory starts one step of 32 columns ahead.
    constexpr int STEPS = R / 32;
    constexpr int WORDS = BITS / 4;  // 16 bytes each: 32 columns of a row of weights
    constexpr int PAIRS = HC / 2;    // a product serves two streams
    constexpr int TALL = 16;

    const int row0 = int(threadgroup_position_in_grid.y) * TALL, col0 = int(threadgroup_position_in_grid.x) * 16;
    const int rows = metal::min(TALL, int(small_shape[0]) - row0);
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));
    const bool odd = (at.x & 4) != 0, high = (at.x & 8) != 0;

    const device packed_uint4* words[PAIRS];
    const device ushort* scale[PAIRS];
    const device ushort* bias[PAIRS];
    HC_UNROLL for (short p = 0; p < PAIRS; ++p) {  // of each two streams this lane reads one row of weights
        const size_t line = size_t(2 * p + (high ? 1 : 0)) * size_t(H) + size_t(col0 + int(at.y) + (odd ? 8 : 0));
        words[p] = reinterpret_cast<const device packed_uint4*>(reinterpret_cast<const device uint8_t*>(up_w) + line * size_t(R * BITS / 8));
        scale[p] = reinterpret_cast<const device ushort*>(up_scales) + line * size_t(R / GS);
        bias[p] = reinterpret_cast<const device ushort*>(up_biases) + line * size_t(R / GS);
    }
    const device packed_uint4* line_of[2];
    size_t row_of[2];
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        row_of[r] = size_t(row0 + metal::min(int(at.y + r * 8), rows - 1));
        line_of[r] = reinterpret_cast<const device packed_uint4*>(small + row_of[r] * size_t(R) + size_t(2 * at.x));
    }
    const auto ask = [&](const int s) {
        mtplx_mixer_step<WORDS, PAIRS> p;
        HC_UNROLL for (short i = 0; i < PAIRS; ++i) {
            HC_UNROLL for (int j = 0; j < WORDS; ++j) p.words[i][j] = uint4(words[i][s * WORDS + j]);
            p.factors[i] = uint(scale[i][s * 32 / GS]) | (uint(bias[i][s * 32 / GS]) << 16);
        }
        HC_UNROLL for (short r = 0; r < 2; ++r) p.rows[r] = uint4(line_of[r][4 * s]);
        return p;
    };

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = product.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum0 = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto sum1 = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    HC_UNROLL for (short i = 0; i < 16; ++i) { sum0[i] = 0.0f; sum1[i] = 0.0f; }

    vec<T, 4> stream[2][HC];  // the normed values this lane's gates are for
    auto next = ask(0);
    for (int s = 0; s < STEPS; ++s) {
        const auto here = next;
        if (s + 1 < STEPS) {
            next = ask(s + 1);
        } else {
            HC_UNROLL for (short r = 0; r < 2; ++r) {
                HC_UNROLL for (int h = 0; h < HC; ++h)
                    stream[r][h] = *reinterpret_cast<const device vec<T, 4>*>(normed + (row_of[r] * size_t(HC) + size_t(h)) * size_t(H) + size_t(col0 + at.x));
            }
        }
        HC_UNROLL for (short r = 0; r < 2; ++r) {
            const vec<T, 4> lo = as_type<vec<T, 4>>(here.rows[r].xy), hi = as_type<vec<T, 4>>(here.rows[r].zw);
            HC_UNROLL for (short c = 0; c < 4; ++c) { left[r * 4 + c] = lo[c]; left[8 + r * 4 + c] = hi[c]; }
        }
        HC_UNROLL for (short p = 0; p < PAIRS; ++p) {
            uint4 low, top;
            if constexpr (BITS == 8) {
                const uint4 a = here.words[p][0], b = here.words[p][WORDS - 1];
                low = mtplx_turned(uint4(a.x, a.z, b.x, b.z), odd, high);
                top = mtplx_turned(uint4(a.y, a.w, b.y, b.w), odd, high);
            } else {
                low = mtplx_turned(here.words[p][0], odd, high);
                top = low >> 16;
            }
            const uint4 f = mtplx_gathered(here.factors[p], odd, high);
            HC_UNROLL for (short m = 0; m < 4; ++m) {
                const float sc = float(as_type<T>(ushort(f[m]))), bi = float(as_type<T>(ushort(f[m] >> 16)));
                float4 first, second;
                if constexpr (BITS == 8) {
                    first = sc * float4(as_type<uchar4>(low[m])) + bi;
                    second = sc * float4(as_type<uchar4>(top[m])) + bi;
                } else {
                    first = sc * float4((ushort4(ushort(low[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bi;
                    second = sc * float4((ushort4(ushort(top[m])) >> ushort4(0, 4, 8, 12)) & ushort4(15)) + bi;
                }
                HC_UNROLL for (short c = 0; c < 4; ++c) {
                    right[m * 4 + c] = static_cast<T>(first[c]);
                    right[16 + m * 4 + c] = static_cast<T>(second[c]);
                }
            }
            if (p == 0) product.run(left, right, sum0); else product.run(left, right, sum1);
        }
    }

    const T share = T(1.0f / float(HC));
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        const int row = at.y + r * 8;
        if (row >= rows) continue;
        vec<T, 4> mean;
        HC_UNROLL for (int h = 0; h < HC; ++h) {
            const short base = (h & 1) * 8 + r * 4;
            HC_UNROLL for (short c = 0; c < 4; ++c) {  // each step rounded as MLX's own chain rounds it
                const T gate = mtplx_hc_exact_sigmoid(static_cast<T>(h < 2 ? sum0[base + c] : sum1[base + c]));
                const T term = T(float(T(float(gate) * float(stream[r][h][c]))) + 0.0f);
                mean[c] = h == 0 ? term : T(float(term) + float(mean[c]));
            }
        }
        HC_UNROLL for (short c = 0; c < 4; ++c) mean[c] = T(float(mean[c]) * float(share));
        *reinterpret_cast<device vec<T, 4>*>(mixed_out + size_t(row0 + row) * size_t(H) + size_t(col0 + at.x)) = mean;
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
