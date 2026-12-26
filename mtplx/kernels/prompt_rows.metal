// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_rows.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - HEADER

namespace mtplx_prompt {

using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;  // the library's block product and its layout over the lanes
using frag2 = typename Frag::frag_type;

// Where this lane reads its row in each block of 8 rows.
template <typename T, int F>
struct Rows {
    const device T* at[F];
};

// Where the packed rows of each block of 8 neighbouring outputs start.
template <typename T, typename ST, int C>
struct Packs {
    const device uint8_t* w[C];
    const device ST* s[C];
    const device T* b[C];
};

// Two codes, one in each half of a word, as exact halves: placed under the exponent of 1024.  An M1 converts an
// integer at a quarter of the rate of an add.
inline half2 codes(uint two) { return as_type<half2>(two | 0x64006400u) - 1024.0h; }

// The codes one input has in two neighbouring rows of weights, one in each half of a word.  Of 8 bits: a byte.  Of 6: in
// two bytes, `shift` bits in.
template <int BITS>
inline uint pair(const device uint8_t* w, int row_bytes, uint shift) {
    if (BITS == 8) return as_type<uint>(ushort2(w[0], w[row_bytes]));
    const uchar2 one = *reinterpret_cast<const device packed_uchar2*>(w);
    const uchar2 other = *reinterpret_cast<const device packed_uchar2*>(w + row_bytes);
    return (as_type<uint>(uchar4(one, other)) >> shift) & 0x003f003fu;
}

// Adds rows[8 F, K] @ W[8 C, K].T to `acc`, all of it in this simdgroup.  LEVELS: a 4-bit code names one of 16 levels,
// a pair of them is read from `levels`, and there is no bias.
template <typename T, typename ST, int BITS, int GS, bool LEVELS, int F, int C>
inline void product(int K, ushort2 at, Rows<T, F> row, Packs<T, ST, C> pack, constant half2* levels, thread frag2 (&acc)[F][C]) {
    const int row_bytes = K * BITS / 8;
    const int groups = K / GS;
    // Of the 8 codes of a step, this lane's starts in this byte.  Of 6 bits it reads two bytes, never past the step.
    const int start = BITS == 8 ? int(at.y) : BITS == 6 ? min(int(at.y) * 6 / 8, 4) : 0;
    const uint shift = uint(at.y) * 6 - 8 * start;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        pack.w[c] += int(at.x) * row_bytes + start;
        pack.s[c] += int(at.x) * groups;
        if (!LEVELS) pack.b[c] += int(at.x) * groups;
    }
    const uint nibble = 4u * at.y;
    for (int g = 0; g < groups; ++g) {
        float2 s[C], b[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            s[c] = float2(float(pack.s[c][g]), float(pack.s[c][groups + g]));
            if (!LEVELS) b[c] = float2(float(pack.b[c][g]), float(pack.b[c][groups + g]));
        }
        for (int block = 0; block < GS / 32; ++block) {
            uint4 pairs[C];  // of 4-bit codes: this lane's input of each 8, for both of its outputs
            if (BITS == 4) {
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint4 lo = *reinterpret_cast<const device uint4*>(pack.w[c]) >> nibble;
                    const uint4 hi = *reinterpret_cast<const device uint4*>(pack.w[c] + row_bytes) >> nibble;
                    pairs[c] = (lo & 15u) | ((hi & 15u) << (LEVELS ? 4u : 16u));
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                frag2 x[F], w[C];
                #pragma unroll
                for (int f = 0; f < F; ++f) x[f] = frag2(float(row.at[f][8 * k]), float(row.at[f][8 * k + 1]));
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    if (LEVELS) {
                        const float2 v = s[c] * float2(levels[pairs[c][k]]);
                        w[c] = frag2(float(static_cast<T>(v.x)), float(static_cast<T>(v.y)));
                    } else {
                        const uint two = BITS == 4 ? pairs[c][k] : pair<BITS>(pack.w[c] + BITS * k, row_bytes, shift);
                        const float2 v = s[c] * float2(codes(two)) + b[c];
                        w[c] = frag2(float(static_cast<T>(v.x)), float(static_cast<T>(v.y)));
                    }
                }
                #pragma unroll
                for (int f = 0; f < F; ++f) {
                    #pragma unroll
                    for (int i = 0; i < C; ++i) {
                        const int c = (f & 1) ? C - 1 - i : i;  // there and back, so neighbours share an operand
                        Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
                    }
                }
            }
            #pragma unroll
            for (int f = 0; f < F; ++f) row.at[f] += 32;
            #pragma unroll
            for (int c = 0; c < C; ++c) pack.w[c] += 4 * BITS;
        }
    }
}

}  // namespace mtplx_prompt

// END HEADER

// MARK: - _SOURCE

    constexpr int F = ROW_BLOCKS;
    constexpr int C = COLUMN_BLOCKS;
    const int M = x_shape[0], K = x_shape[1], N = w_shape[0];
    const int row0 = int(threadgroup_position_in_grid.y) * 8 * F;
    const int column0 = int(threadgroup_position_in_grid.x) * 8 * C;
    const ushort2 at = ushort2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    mtplx_prompt::Rows<T, F> row;
    #pragma unroll
    for (int f = 0; f < F; ++f) row.at[f] = x + size_t(min(row0 + 8 * f + int(at.y), M - 1)) * K + at.x;
    mtplx_prompt::Packs<T, T, C> pack;
    size_t column[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const size_t n = column[c] = min(column0 + 8 * c, N - 8);  // past the end the last block again, with the same sums
        pack.w[c] = reinterpret_cast<const device uint8_t*>(w) + n * (K * BITS / 8);
        pack.s[c] = scales + n * (K / GS);
        pack.b[c] = biases + n * (K / GS);
    }
    mtplx_prompt::frag2 acc[F][C] = {};
    mtplx_prompt::product<T, T, BITS, GS, false, F, C>(K, at, row, pack, nullptr, acc);
    for (int f = 0; f < F; ++f) {
        const int r = row0 + 8 * f + int(at.y);
        if (r >= M) break;
        device T* out = y + size_t(r) * N + at.x;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            out[column[c]] = static_cast<T>(acc[f][c].x);
            out[column[c] + 1] = static_cast<T>(acc[f][c].y);
        }
    }

// END _SOURCE
