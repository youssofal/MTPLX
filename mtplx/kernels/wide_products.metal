// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernel of wide_products.py. Each piece between MARK and END reaches Metal exactly as written.
// "unit.header" and "lanes.header" of prompt_mixer.metal stand in front of it (the unit's lanes, trading between them).

// MARK: - product.header
// What one lane asks memory for in one turn of 32 columns: its row of weights, and its columns of its rows of activations.
struct mtplx_wide_turn {
    uint4 words[2];
    uint factor;
    uint4 rows[2][2];
};
// END product.header

// MARK: - product.source
    // One SIMD group takes 32 rows by 32 outputs and walks the columns once. It needs no thread-group memory, so many of them share
    // a core and nobody waits for a neighbour. It asks memory for 32 columns at a time, while the 32 before are multiplied, and
    // adds them up 16 at a time as the library does: a sum depends on how it is cut.
    const int M = int(x_shape[0]), K = int(x_shape[1]), turns = K / 32;
    const int row0 = int(simdgroup_index_in_threadgroup) * 32, out0 = int(threadgroup_position_in_grid.y) * 32;
    const int rows = metal::min(32, M - row0);
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));  // this lane's first column and first row in a piece
    const bool odd = (at.x & 4) != 0, high = (at.x & 8) != 0;

    // This lane reads one of the 32 rows of weights and trades with the three beside it.
    const size_t line = size_t(out0 + int(at.y) + (odd ? 8 : 0) + (high ? 16 : 0));
    const device packed_uint4* words = reinterpret_cast<const device packed_uint4*>(reinterpret_cast<const device uint8_t*>(w) + line * size_t(K));
    const device ushort* scale = reinterpret_cast<const device ushort*>(scales) + line * size_t(K / 64);
    const device ushort* bias = reinterpret_cast<const device ushort*>(biases) + line * size_t(K / 64);
    // A row past the last one repeats it: rows do not meet in a product, and only real ones are written.
    const device packed_uint2* line_of[2][2];
    HC_UNROLL for (short i = 0; i < 2; ++i) {
        HC_UNROLL for (short r = 0; r < 2; ++r) {
            const int row = row0 + metal::min(int(i * 16 + at.y + r * 8), rows - 1);
            line_of[i][r] = reinterpret_cast<const device packed_uint2*>(x + size_t(row) * size_t(K) + size_t(at.x));
        }
    }
    const auto ask = [&](const int t) {
        mtplx_wide_turn p;
        p.words[0] = uint4(words[2 * t]);
        p.words[1] = uint4(words[2 * t + 1]);
        p.factor = uint(scale[t / 2]) | (uint(bias[t / 2]) << 16);
        HC_UNROLL for (short i = 0; i < 2; ++i) {
            HC_UNROLL for (short r = 0; r < 2; ++r) p.rows[i][r] = uint4(uint2(line_of[i][r][8 * t]), uint2(line_of[i][r][8 * t + 4]));
        }
        return p;
    };

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> multiply;
    auto left = multiply.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = multiply.template get_right_input_cooperative_tensor<T, T, float>();
    typedef metal::remove_addrspace_t<decltype(left)> left_t;
    typedef metal::remove_addrspace_t<decltype(right)> right_t;
    auto sum0 = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();  // rows 0 to 15 of the tile
    auto sum1 = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();  // rows 16 to 31
    HC_UNROLL for (short i = 0; i < 16; ++i) { sum0[i] = 0.0f; sum1[i] = 0.0f; }

    auto next = ask(0);
    for (int t = 0; t < turns; ++t) {
        const auto here = next;
        if (t + 1 < turns) next = ask(t + 1);
        const uint4 factors = mtplx_gathered(here.factor, odd, high);
        HC_UNROLL for (short s = 0; s < 2; ++s) {  // 16 columns
            // This lane's four of them, in the four rows of weights it feeds.
            const uint4 codes = mtplx_turned(here.words[s], odd, high);
            HC_UNROLL for (short m = 0; m < 4; ++m) {
                const float sc = float(as_type<T>(ushort(factors[m]))), bi = float(as_type<T>(ushort(factors[m] >> 16)));
                const float4 weight = sc * float4(as_type<uchar4>(codes[m])) + bi;
                HC_UNROLL for (short c = 0; c < 4; ++c) right[m * 4 + c] = static_cast<T>(weight[c]);
            }
            const auto rows_of = [&](const short i) {
                HC_UNROLL for (short r = 0; r < 2; ++r) {
                    const uint4 both = here.rows[i][r];
                    const vec<T, 4> four = as_type<vec<T, 4>>(s == 0 ? both.xy : both.zw);
                    HC_UNROLL for (short c = 0; c < 4; ++c) left[r * 4 + c] = four[c];
                }
            };
            rows_of(0);
            multiply.run(left, right, sum0);
            rows_of(1);
            multiply.run(left, right, sum1);
        }
    }
    HC_UNROLL for (short r = 0; r < 2; ++r) {
        HC_UNROLL for (short half_ = 0; half_ < 2; ++half_) {
            const size_t column = size_t(out0 + half_ * 16 + at.x);
            const int own = at.y + r * 8;
            vec<T, 4> v;
            if (own < rows) {
                HC_UNROLL for (short c = 0; c < 4; ++c) v[c] = static_cast<T>(sum0[half_ * 8 + r * 4 + c]);
                *reinterpret_cast<device vec<T, 4>*>(out + size_t(row0 + own) * size_t(N) + column) = v;
            }
            if (own + 16 < rows) {
                HC_UNROLL for (short c = 0; c < 4; ++c) v[c] = static_cast<T>(sum1[half_ * 8 + r * 4 + c]);
                *reinterpret_cast<device vec<T, 4>*>(out + size_t(row0 + own + 16) * size_t(N) + column) = v;
            }
        }
    }
// END product.source
