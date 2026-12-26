// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_qproduct.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

namespace mtplx_qwen4_qproduct {

// 16^-j: exact powers of two so 4-bit codes multiply in place without right-shifts.
constant float kInvPlace[4] = {1.0f, 0.0625f, 0.00390625f, 0.000244140625f};

template <int J>
inline float in_place(uint quad) {
    return static_cast<float>(int(quad & (0xFu << (4 * J))));
}

inline uint2 load_uint2(const device uint32_t* p) {
    return *reinterpret_cast<const device uint2*>(p);
}

inline uint2 load_uint2(const constant uint32_t* p) {
    return *reinterpret_cast<const constant uint2*>(p);
}

template <typename T>
inline vec<T, 4> load_vec4(const device T* p) {
    return *reinterpret_cast<const device vec<T, 4>*>(p);
}

template <typename T>
inline vec<T, 4> load_vec4(const constant T* p) {
    return *reinterpret_cast<const constant vec<T, 4>*>(p);
}

template <int SPAN, typename T, typename XPtr>
inline void load_x_vec(XPtr src, thread T* dst) {
    if constexpr (SPAN % 4 == 0) {
        #pragma unroll
        for (int i = 0; i < SPAN / 4; ++i) {
            const vec<T, 4> v = load_vec4<T>(src + 4 * i);
            dst[4 * i + 0] = v[0];
            dst[4 * i + 1] = v[1];
            dst[4 * i + 2] = v[2];
            dst[4 * i + 3] = v[3];
        }
    } else {
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) dst[j] = src[j];
    }
}

template <typename T>
inline auto meet_half_reg(const thread T* v, thread float* out) {
    out[0] = static_cast<float>(v[0]);
    out[1] = static_cast<float>(v[1]) * kInvPlace[1];
    out[2] = static_cast<float>(v[2]) * kInvPlace[2];
    out[3] = static_cast<float>(v[3]) * kInvPlace[3];
    return v[0] + v[1] + v[2] + v[3];
}

template <int SPAN, int BITS, typename T, bool WIDE, typename XPtr>
inline float take_vec(XPtr src, thread float* out) {
    T reg[SPAN];
    load_x_vec<SPAN, T>(src, reg);
    float total = 0.0f;
    if constexpr (WIDE) {
        float wf[SPAN];
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) wf[j] = static_cast<float>(reg[j]);
        if constexpr (BITS == 4) {
            #pragma unroll
            for (int h = 0; h < SPAN; h += 4) total = total + meet_half_reg(wf + h, out + h);
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                out[j] = wf[j];
                total = total + wf[j];
            }
        }
    } else {
        if constexpr (BITS == 4) {
            #pragma unroll
            for (int h = 0; h < SPAN; h += 4) total = total + meet_half_reg(reg + h, out + h);
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                const float fj = static_cast<float>(reg[j]);
                out[j] = fj;
                total = total + fj;
            }
        }
    }
    return total;
}

template <int SPAN, int BITS, typename WPtr>
inline void unpack_block(WPtr words, thread float* out) {
    if constexpr (BITS == 4) {
        if constexpr (SPAN == 16) {
            const uint2 w2 = load_uint2(words);
            const uint q0 = w2.x & 0xFFFFu;
            const uint q1 = w2.x >> 16;
            const uint q2 = w2.y & 0xFFFFu;
            const uint q3 = w2.y >> 16;
            out[0]  = in_place<0>(q0); out[1]  = in_place<1>(q0);
            out[2]  = in_place<2>(q0); out[3]  = in_place<3>(q0);
            out[4]  = in_place<0>(q1); out[5]  = in_place<1>(q1);
            out[6]  = in_place<2>(q1); out[7]  = in_place<3>(q1);
            out[8]  = in_place<0>(q2); out[9]  = in_place<1>(q2);
            out[10] = in_place<2>(q2); out[11] = in_place<3>(q2);
            out[12] = in_place<0>(q3); out[13] = in_place<1>(q3);
            out[14] = in_place<2>(q3); out[15] = in_place<3>(q3);
        } else {
            #pragma unroll
            for (int h = 0; h < SPAN / 4; ++h) {
                const uint quad = (words[h >> 1] >> (16 * (h & 1))) & 0xFFFFu;
                out[4 * h + 0] = in_place<0>(quad);
                out[4 * h + 1] = in_place<1>(quad);
                out[4 * h + 2] = in_place<2>(quad);
                out[4 * h + 3] = in_place<3>(quad);
            }
        }
    } else {
        if constexpr (SPAN == 8) {
            const uint2 w2 = load_uint2(words);
            out[0] = static_cast<float>(uchar(w2.x));
            out[1] = static_cast<float>(uchar(w2.x >> 8));
            out[2] = static_cast<float>(uchar(w2.x >> 16));
            out[3] = static_cast<float>(uchar(w2.x >> 24));
            out[4] = static_cast<float>(uchar(w2.y));
            out[5] = static_cast<float>(uchar(w2.y >> 8));
            out[6] = static_cast<float>(uchar(w2.y >> 16));
            out[7] = static_cast<float>(uchar(w2.y >> 24));
        } else {
            #pragma unroll
            for (int j = 0; j < SPAN; ++j) {
                out[j] = static_cast<float>(uchar(words[j >> 2] >> (8 * (j & 3))));
            }
        }
    }
}

template <int SPAN, int BITS>
inline float lane_term(
    const thread float* in,
    const thread float* code,
    float scale,
    float bias,
    float tot
) {
    float dot = 0.0f;
    if constexpr (BITS == 4) {
        #pragma unroll
        for (int h = 0; h < SPAN; h += 4) {
            dot = dot + (
                in[h] * code[h]
                + in[h + 1] * code[h + 1]
                + in[h + 2] * code[h + 2]
                + in[h + 3] * code[h + 3]
            );
        }
    } else {
        #pragma unroll
        for (int j = 0; j < SPAN; ++j) {
            dot = dot + in[j] * code[j];
        }
    }
    return scale * dot + tot * bias;
}

// Compile-time fixed-CHUNK panel accumulator: zero runtime bounds branches
// inside the K-block loop so every accumulator stays in flat scalar registers.
// MODE == 1: quad-streaming (4 elements at a time, lowest register footprint).
// MODE == 0: full-block unpack (all VPT weights unpacked before iterating CHUNK).
template <
    int CHUNK, int MODE, int NR, int BITS, int G, int VPT,
    bool WIDE, bool ALIGNED_N, typename T, typename O, typename S,
    typename XPtr, typename WPtr, typename SPtr, typename BPtr
>
inline void run_chunk(
    int K, int N,
    XPtr x_chunk,
    const thread WPtr* w_row_base,
    const thread SPtr* s_row_base,
    const thread BPtr* b_row_base,
    device O* out_chunk,
    uint row0,
    uint lane
) {
    constexpr int BLOCK = VPT * 32;
    const int NB = K / BLOCK;
    constexpr int WPL = VPT * BITS / 32;
    constexpr int W_STEP = BLOCK * BITS / 32;
    constexpr int G_STEP = BLOCK / G;

    float acc[NR][CHUNK];
    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            acc[ro][r] = 0.0f;
        }
    }

    for (int b = 0; b < NB; ++b) {
        const int w_off = b * W_STEP;
        const int g_off = b * G_STEP;
        const int x_off = b * BLOCK;

        if constexpr (MODE == 1) {
            uint32_t pk[NR][WPL];
            float sc[NR], bi[NR];
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                sc[ro] = static_cast<float>(s_row_base[ro][g_off]);
                bi[ro] = static_cast<float>(b_row_base[ro][g_off]);
                WPtr wp = w_row_base[ro] + w_off;
                if constexpr (WPL == 2) {
                    const uint2 w2 = load_uint2(wp);
                    pk[ro][0] = w2.x;
                    pk[ro][1] = w2.y;
                } else {
                    pk[ro][0] = wp[0];
                }
            }

            float dot[NR][CHUNK];
            float tot[CHUNK];
            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) tot[r] = 0.0f;
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                #pragma unroll
                for (int r = 0; r < CHUNK; ++r) dot[ro][r] = 0.0f;
            }

            constexpr int NQ = VPT / 4;
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float wq[NR][4];
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    if constexpr (BITS == 4) {
                        const uint quad = (pk[ro][q >> 1] >> (16 * (q & 1))) & 0xFFFFu;
                        wq[ro][0] = in_place<0>(quad);
                        wq[ro][1] = in_place<1>(quad);
                        wq[ro][2] = in_place<2>(quad);
                        wq[ro][3] = in_place<3>(quad);
                    } else {
                        const uint32_t word = pk[ro][q];
                        wq[ro][0] = static_cast<float>(uchar(word));
                        wq[ro][1] = static_cast<float>(uchar(word >> 8));
                        wq[ro][2] = static_cast<float>(uchar(word >> 16));
                        wq[ro][3] = static_cast<float>(uchar(word >> 24));
                    }
                }
                #pragma unroll
                for (int r = 0; r < CHUNK; ++r) {
                    const vec<T, 4> xv = load_vec4<T>(
                        x_chunk + size_t(r) * K + x_off + 4 * q
                    );
                    float x0, x1, x2, x3;
                    if constexpr (BITS == 4) {
                        if constexpr (WIDE) {
                            const float f0 = static_cast<float>(xv[0]);
                            const float f1 = static_cast<float>(xv[1]);
                            const float f2 = static_cast<float>(xv[2]);
                            const float f3 = static_cast<float>(xv[3]);
                            x0 = f0;
                            x1 = f1 * kInvPlace[1];
                            x2 = f2 * kInvPlace[2];
                            x3 = f3 * kInvPlace[3];
                            tot[r] = tot[r] + (f0 + f1 + f2 + f3);
                        } else {
                            x0 = static_cast<float>(xv[0]);
                            x1 = static_cast<float>(xv[1]) * kInvPlace[1];
                            x2 = static_cast<float>(xv[2]) * kInvPlace[2];
                            x3 = static_cast<float>(xv[3]) * kInvPlace[3];
                            tot[r] = tot[r] + (xv[0] + xv[1] + xv[2] + xv[3]);
                        }
                        #pragma unroll
                        for (int ro = 0; ro < NR; ++ro) {
                            dot[ro][r] = dot[ro][r] + (
                                x0 * wq[ro][0]
                                + x1 * wq[ro][1]
                                + x2 * wq[ro][2]
                                + x3 * wq[ro][3]
                            );
                        }
                    } else {
                        x0 = static_cast<float>(xv[0]);
                        x1 = static_cast<float>(xv[1]);
                        x2 = static_cast<float>(xv[2]);
                        x3 = static_cast<float>(xv[3]);
                        tot[r] = (((tot[r] + x0) + x1) + x2) + x3;
                        #pragma unroll
                        for (int ro = 0; ro < NR; ++ro) {
                            float d = dot[ro][r];
                            d = d + x0 * wq[ro][0];
                            d = d + x1 * wq[ro][1];
                            d = d + x2 * wq[ro][2];
                            d = d + x3 * wq[ro][3];
                            dot[ro][r] = d;
                        }
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) {
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += sc[ro] * dot[ro][r] + tot[r] * bi[ro];
                }
            }
        } else {
            float wf[NR][VPT], sc[NR], bi[NR];
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                sc[ro] = static_cast<float>(s_row_base[ro][g_off]);
                bi[ro] = static_cast<float>(b_row_base[ro][g_off]);
                unpack_block<VPT, BITS>(w_row_base[ro] + w_off, wf[ro]);
            }
            #pragma unroll
            for (int r = 0; r < CHUNK; ++r) {
                XPtr xs = x_chunk + size_t(r) * K + x_off;
                float xt[VPT];
                const float tot = take_vec<VPT, BITS, T, WIDE>(xs, xt);
                #pragma unroll
                for (int ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += lane_term<VPT, BITS>(xt, wf[ro], sc[ro], bi[ro], tot);
                }
            }
        }
    }

    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            acc[ro][r] = simd_sum(acc[ro][r]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            #pragma unroll
            for (int ro = 0; ro < NR; ++ro) {
                if constexpr (ALIGNED_N) {
                    out_chunk[size_t(r) * N + row0 + uint(ro)] = static_cast<O>(acc[ro][r]);
                } else if (row0 + uint(ro) < uint(N)) {
                    out_chunk[size_t(r) * N + row0 + uint(ro)] = static_cast<O>(acc[ro][r]);
                }
            }
        }
    }
}

}  // namespace mtplx_qwen4_qproduct

// END _HEADER

// MARK: - _SOURCE

    constexpr uint NSG = THREADS / 32;
    const int WPR = K * BITS / 32;
    const int GPR = K / G;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;
    if constexpr (!ALIGNED_N) {
        if (row0 >= uint(N)) return;
    }

    const int lane_col = int(lane) * VPT;
    const int lane_w_off = lane_col * BITS / 32;
    const int lane_g_off = lane_col / G;

    metal::remove_const_t<decltype(codes)> w_row_base[NR];
    metal::remove_const_t<decltype(scales)> s_row_base[NR];
    metal::remove_const_t<decltype(biases)> b_row_base[NR];
    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        const size_t row = ALIGNED_N
            ? size_t(row0 + uint(ro))
            : size_t(min(row0 + uint(ro), uint(N - 1)));
        w_row_base[ro] = codes + row * WPR + lane_w_off;
        s_row_base[ro] = scales + row * GPR + lane_g_off;
        b_row_base[ro] = biases + row * GPR + lane_g_off;
    }

    constexpr uint N_FULL = uint(W) / uint(RCH);
    constexpr uint REM = uint(W) % uint(RCH);

    for (uint c = 0; c < N_FULL; ++c) {
        const uint rc = c * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            RCH, MODE, NR, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            K, N,
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }
    if constexpr (REM > 0) {
        constexpr uint rc = N_FULL * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            int(REM), MODE, NR, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            K, N,
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }

// END _SOURCE
