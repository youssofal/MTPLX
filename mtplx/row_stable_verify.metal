// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of row_stable_verify.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _AFFINE_LANE_HEADER

namespace mtplx_row_stable_qmv {

constant float kInvPlace[4] = {1.0f, 0.0625f, 0.00390625f, 0.000244140625f};

template <typename P>
inline auto meet_half(P v, thread float* out) {
    out[0] = static_cast<float>(v[0]);
    out[1] = static_cast<float>(v[1]) * kInvPlace[1];
    out[2] = static_cast<float>(v[2]) * kInvPlace[2];
    out[3] = static_cast<float>(v[3]) * kInvPlace[3];
    return v[0] + v[1] + v[2] + v[3];
}

template <int SPAN, int BITS, typename P>
inline float take(P v, thread float* out) {
    float total = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) total = total + meet_half(v + h, out + h);
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(v[j]);
            total = total + v[j];
        }
    }
    return total;
}

template <int SPAN, int BITS, typename P>
inline void scaled(P v, thread float* out) {
    (void)take<SPAN, BITS>(v, out);
}

template <int SPAN, int BITS, typename P>
inline float total(P v) {
    float unused[SPAN];
    return take<SPAN, BITS>(v, unused);
}

template <int J>
inline float in_place(uint quad) {
    return static_cast<float>(int(quad & (0xFu << (4 * J))));
}

template <int SPAN, int BITS>
inline void unpack(const device uint32_t* words, thread float* out) {
    if (BITS == 4) {
        for (int h = 0; h < SPAN / 4; ++h) {
            const uint quad = (words[h >> 1] >> (16 * (h & 1))) & 0xFFFFu;
            out[4 * h] = in_place<0>(quad);
            out[4 * h + 1] = in_place<1>(quad);
            out[4 * h + 2] = in_place<2>(quad);
            out[4 * h + 3] = in_place<3>(quad);
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(uchar(words[j >> 2] >> (8 * (j & 3))));
        }
    }
}

template <int SPAN, int BITS>
inline float term(
    const thread float* in,
    const thread float* code,
    float scale,
    float bias,
    float tot
) {
    float dot = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) {
            dot = dot + (
                in[h] * code[h]
                + in[h + 1] * code[h + 1]
                + in[h + 2] * code[h + 2]
                + in[h + 3] * code[h + 3]
            );
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            dot = dot + in[j] * code[j];
        }
    }
    return scale * dot + tot * bias;
}

}  // namespace mtplx_row_stable_qmv

// END _AFFINE_LANE_HEADER

// MARK: - _ROW_STABLE_QMV_SOURCE

    constexpr uint NSG = THREADS / 32;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;

    threadgroup float lsum[SUMS ? W * NB * 32 : 1];
    if (SUMS) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W) * NB * 32; idx += THREADS) {
            const uint r = idx / (NB * 32);
            const uint b = (idx / 32) % NB;
            const uint l = idx % 32;
            const device T* xv = x + size_t(r) * K + b * BLOCK + l * VPT;
            lsum[idx] = mtplx_row_stable_qmv::total<VPT, BITS>(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 >= uint(N)) return;

    for (uint rc = 0; rc < uint(W); rc += RCH) {
        float acc[NR][RCH];
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = 0.0f;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const int col = b * BLOCK + int(lane) * VPT;
            float wf[NR][VPT], sc[NR], bi[NR];
            for (uint ro = 0; ro < NR; ++ro) {
                const size_t row = min(row0 + ro, uint(N - 1));
                sc[ro] = static_cast<float>(scales[row * GPR + col / G]);
                bi[ro] = static_cast<float>(biases[row * GPR + col / G]);
                mtplx_row_stable_qmv::unpack<VPT, BITS>(
                    codes + row * WPR + col * BITS / 32, wf[ro]
                );
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= uint(W)) break;
                const device T* xs = x + size_t(rc + r) * K + col;
                float xt[VPT];
                float tot;
                if (SUMS) {
                    mtplx_row_stable_qmv::scaled<VPT, BITS>(xs, xt);
                    tot = lsum[((rc + r) * NB + b) * 32 + lane];
                } else {
                    tot = mtplx_row_stable_qmv::take<VPT, BITS>(xs, xt);
                }
                for (uint ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += mtplx_row_stable_qmv::term<VPT, BITS>(
                        xt, wf[ro], sc[ro], bi[ro], tot
                    );
                }
            }
        }
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = simd_sum(acc[ro][r]);
            }
        }
        if (lane == 0) {
            for (uint r = 0; r < RCH && rc + r < uint(W); ++r) {
                for (uint ro = 0; ro < NR; ++ro) {
                    if (row0 + ro < uint(N)) {
                        out[size_t(rc + r) * N + row0 + ro] = static_cast<T>(acc[ro][r]);
                    }
                }
            }
        }
    }

// END _ROW_STABLE_QMV_SOURCE
