// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hyper_connection_v3.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SRC_R1

    constexpr int K = HC * GROUP;
    constexpr int NGROUPS = K / QGS;
    constexpr int N_TOTAL = N_DOWN + HC;
    constexpr int NUM_SG = TG / 32;
    constexpr int NORM_PASSES = 1024 / TG;
    constexpr float INV_HC = 1.0f / float(HC);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * (uint)NUM_SG + sg;

    threadgroup float tg_sums[HC];
    threadgroup float tg_partial[32];

    // Cooperative x^2 group sums over arbitrary (HC, GROUP).
    // Virtual-32-simdgroup loop preserves exact TG=1024 reduction order when TG=512.
    for (int g = 0; g < HC; ++g) {
        for (int p = 0; p < NORM_PASSES; ++p) {
            float part = 0.0f;
            for (int d = (int)tid + p * TG; d < GROUP; d += 1024) {
                const float xv = (float)x[g * GROUP + d];
                part += xv * xv;
            }
            float v = simd_sum(part);
            if (lane == 0) tg_partial[(int)sg + p * NUM_SG] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float acc = simd_sum(tg_partial[lane]);
            if (lane == 0) tg_sums[g] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms[HC];
    for (int g = 0; g < HC; ++g) {
        rms[g] = metal::rsqrt(tg_sums[g] / (float)GROUP + 1e-6f);
    }
    if (threadgroup_position_in_grid.x == 0 && tid < (uint)HC) {
        rms_out[tid] = rms[tid];
    }
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const device T* srow = qs + (size_t)n * NGROUPS;
    const device T* brow = qb + (size_t)n * NGROUPS;
    float acc = 0.0f;
    for (int g = (int)lane; g < NGROUPS; g += 32) {
        const float s = (float)srow[g];
        const float b = (float)brow[g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        float qacc = 0.0f;
        float nsum = 0.0f;
        for (int wi = 0; wi < QGS / 4; ++wi) {
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {
                const int i = i0 + by;
                const float nx = (float)x[i] * (float)wn[i] * rms[i / GROUP];
                qacc += (float)((word >> (8 * by)) & 0xFF) * nx;
                nsum += nx;
            }
        }
        acc += s * qacc + b * nsum;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (n < (uint)N_DOWN) {
            const float v = acc * INV_HC;                  // / hc_count
            mix_out[n] = (T)(v / (1.0f + metal::exp(-v))); // silu
        } else {
            const float v = acc * INV_HC;
            inject_out[n - N_DOWN] = (T)(2.0f / (1.0f + metal::exp(-v)));
        }
    }

// END _SRC_R1

// MARK: - _SRC_R2

    constexpr int NG = KUP / QGS;
    constexpr int NUM_SG = TG / 32;
    constexpr float INV_HC = 1.0f / float(HC);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * (uint)NUM_SG + sg;
    if (d >= (uint)GROUP) return;

    float acc_mix = 0.0f;
    for (int h = 0; h < HC; ++h) {
        const uint row = (uint)h * GROUP + d;
        const device uint32_t* wrow = qw + (size_t)row * (KUP / 4);
        const device T* srow = qs + (size_t)row * NG;
        const device T* brow = qb + (size_t)row * NG;
        float dot = 0.0f;
        for (int g = 0; g < NG; ++g) {
            const float s = (float)srow[g];
            const float b = (float)brow[g];
            const device uint32_t* wg = wrow + g * (QGS / 4);
            const int base = g * QGS;
            float qacc = 0.0f;
            float msum = 0.0f;
            for (int wi = (int)lane; wi < QGS / 4; wi += 32) {
                const uint32_t word = wg[wi];
                const int i0 = base + wi * 4;
                for (int by = 0; by < 4; ++by) {
                    const float mv = (float)mixv[i0 + by];
                    qacc += (float)((word >> (8 * by)) & 0xFF) * mv;
                    msum += mv;
                }
            }
            dot += s * qacc + b * msum;
        }
        dot = simd_sum(dot);
        const float m = 1.0f / (1.0f + metal::exp(-dot));   // sigmoid
        const int i = h * GROUP + (int)d;
        const float normed = (float)x[i] * (float)wn[i] * rms_in[h];
        acc_mix += m * normed;
    }
    if (lane == 0) {
        y[d] = (T)(acc_mix * INV_HC);
    }

// END _SRC_R2
