// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of one_read_rows.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - HEADER

namespace mtplx_one_read {

// 1024 + code, exactly, for a code below 1024: two codes per step, no conversion.
inline half2 pair(uint two) { return as_type<half2>(two | 0x64006400u) - half2(1024.0h); }

template <int BITS>
inline void decode(uint word, thread half* c) {
    if constexpr (BITS == 4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const half2 p = pair((word >> (4 * s)) & 0x000F000Fu);
            c[s] = p.x;
            c[s + 4] = p.y;
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const half2 p = pair((word >> (8 * s)) & 0x00FF00FFu);
            c[s] = p.x;
            c[s + 2] = p.y;
        }
    }
}

// What the library multiplies by for each four 6-bit codes, for two neighbouring fours at once: a code that lies in two
// bytes is added in two steps.
inline void decode_six(ushort3 at, thread half2* part) {
    const uint a = uint(at.x) | (uint(at.y) << 16), b = (uint(at.y) >> 8) | (uint(at.z) << 8);
    const uint low = (a & 0xFFFu) | ((b & 0xFFFu) << 16), high = ((a >> 12) & 0xFFFu) | (((b >> 12) & 0xFFFu) << 16);
    part[0] = pair(low & 0x003F003Fu);
    part[1] = pair((low >> 6) & 0x00030003u);
    part[2] = pair((low >> 6) & 0x003C003Cu);
    part[3] = pair(high & 0x000F000Fu);
    part[4] = pair(high & 0x00300030u);
    part[5] = pair((high >> 6) & 0x003F003Fu);
}

// One simdgroup's four output rows of x[ROWS, K] @ W[N, K].T.
template <typename T, int K, int N, int BITS, int G, int VPT, int ROWS,
          typename WP, typename SP, typename XP>
inline void product(WP w, SP scales, SP biases, XP x, device T* y, uint block, uint sg, uint lane) {
    constexpr int OUT = 4;
    constexpr int SPAN = BITS == 6 ? 8 : 32 / BITS;
    constexpr int WORDS = VPT / SPAN;
    constexpr int STEP = VPT * 32;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    const int first = int(block) * 8 + int(sg) * OUT;
    const int at = int(lane) * VPT;

    int row[OUT];
    float acc[OUT][ROWS];
    #pragma unroll
    for (int o = 0; o < OUT; ++o) {
        row[o] = (N % 8 == 0) ? first + o : min(first + o, N - 1);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[o][r] = 0.0f;
    }

    for (int k = 0; k < K; k += STEP) {
        const int col = k + at;
        float dot[OUT][ROWS];
        float tot[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            tot[r] = 0.0f;
            #pragma unroll
            for (int o = 0; o < OUT; ++o) dot[o][r] = 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < WORDS; ++h) {
            vec<T, 4> v[ROWS][SPAN / 4];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                #pragma unroll
                for (int q = 0; q < SPAN / 4; ++q) {
                    auto from = x + size_t(r) * K + col + h * SPAN + 4 * q;
                    const vec<T, 4> u = vec<T, 4>(from[0], from[1], from[2], from[3]);
                    v[r][q] = u;
                    if constexpr (BITS == 8) {
                        tot[r] = (((tot[r] + float(u[0])) + float(u[1])) + float(u[2])) + float(u[3]);
                    } else {
                        tot[r] += u[0] + u[1] + u[2] + u[3];
                    }
                }
            }
            #pragma unroll
            for (int o = 0; o < OUT; ++o) {
                if constexpr (BITS == 6) {
                    half2 part[6];
                    decode_six(ushort3(*reinterpret_cast<const device packed_ushort3*>(
                        reinterpret_cast<const device ushort*>(w) + size_t(row[o]) * (K * 3 / 8) + col * 3 / 8)), part);
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const vec<T, 4> u = v[r][q];
                            dot[o][r] += float(u[0]) * float(part[0][q]);
                            dot[o][r] += float(u[1]) * float(part[1][q]);
                            dot[o][r] += float(u[1]) * float(part[2][q]);
                            dot[o][r] += float(u[2]) * float(part[3][q]);
                            dot[o][r] += float(u[2]) * float(part[4][q]);
                            dot[o][r] += float(u[3]) * float(part[5][q]);
                        }
                    }
                    continue;
                }
                half c[SPAN];
                decode<BITS>(w[size_t(row[o]) * WPR + col * BITS / 32 + h], c);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    #pragma unroll
                    for (int q = 0; q < SPAN / 4; ++q) {
                        const thread half* d = c + 4 * q;
                        const vec<T, 4> u = v[r][q];
                        if constexpr (BITS == 4) {
                            dot[o][r] += float(u[0]) * float(d[0]) + float(u[1]) * float(d[1])
                                + float(u[2]) * float(d[2]) + float(u[3]) * float(d[3]);
                        } else {
                            dot[o][r] += float(u[0]) * float(d[0]);
                            dot[o][r] += float(u[1]) * float(d[1]);
                            dot[o][r] += float(u[2]) * float(d[2]);
                            dot[o][r] += float(u[3]) * float(d[3]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int o = 0; o < OUT; ++o) {
            const float s = scales[size_t(row[o]) * GPR + col / G];
            const float b = biases[size_t(row[o]) * GPR + col / G];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[o][r] += s * dot[o][r] + tot[r] * b;
        }
    }

    #pragma unroll
    for (int o = 0; o < OUT; ++o) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float whole = simd_sum(acc[o][r]);
            if (lane == 0 && first + o < N) y[size_t(r) * N + first + o] = static_cast<T>(whole);
        }
    }
}

// How many rows share a walk: as many as an M1's registers hold. It adds BF16 numbers in integer steps, and with four
// rows of 4-bit codes its compiler sent 55 values of every step out to memory and back.
template <typename T, int BITS>
constexpr int together() { return BITS == 4 && metal::is_same_v<T, bfloat> ? 2 : 4; }

// The same for any number of rows. The walks are a loop, not copies one after the other: an M1 or M2 keeps 12 KB of
// instructions, and two copies of a walk of four rows took an M2 Pro three times as long as one.
template <typename T, int K, int N, int BITS, int G, int VPT, int ROWS,
          typename WP, typename SP, typename XP>
inline void product_rows(WP w, SP scales, SP biases, XP x, device T* y, uint block, uint sg, uint lane) {
    constexpr int EACH = ROWS <= 3 ? ROWS : together<T, BITS>();
    constexpr int REST = ROWS % EACH;
    #pragma clang loop unroll(disable)
    for (int r = 0; r + EACH <= ROWS; r += EACH) {
        product<T, K, N, BITS, G, VPT, EACH>(w, scales, biases, x + size_t(r) * K, y + size_t(r) * N, block, sg, lane);
    }
    if constexpr (REST > 0) {
        constexpr size_t LAST = ROWS - REST;
        product<T, K, N, BITS, G, VPT, REST>(w, scales, biases, x + LAST * K, y + LAST * N, block, sg, lane);
    }
}

}  // namespace mtplx_one_read

// END HEADER
