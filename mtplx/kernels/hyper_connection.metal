// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hyper_connection.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    constexpr int HCD = HC * D;
    constexpr int NUM_SG = TG / 32;
    constexpr int NORM_PASSES = 1024 / TG;
    constexpr float EPS = 1e-6f;
    constexpr float INV_HC = 1.0f / float(HC);

    const uint row = thread_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    threadgroup float gsum[32];
    threadgroup float nrm_scale[HC];
    threadgroup T normed[HCD];
    threadgroup float mixv[R];

    device const T* xr = x + (size_t)row * HCD;

    // ---- 1) per-group sum of squares across arbitrary (HC, D) ----
    // Virtual-32-simdgroup loop preserves exact TG=1024 reduction order when TG=512.
    for (int g = 0; g < HC; ++g) {
        for (int p = 0; p < NORM_PASSES; ++p) {
            float ss = 0.0f;
            for (int d = (int)tid + p * TG; d < D; d += 1024) {
                const float v = (float)xr[g * D + d];
                ss += v * v;
            }
            ss = simd_sum(ss);
            if (lane == 0) gsum[(int)sg + p * NUM_SG] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float tot = simd_sum(gsum[lane]);
            if (lane == 0) {
                nrm_scale[g] = metal::rsqrt(tot / (float)D + EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- 2) normed = x * scale_g * gamma (bf16 boundary like the module) ----
    for (int i = (int)tid; i < HCD; i += TG) {
        const int g = i / D;
        const float nv = (float)((T)((float)xr[i] * nrm_scale[g]));
        normed[i] = (T)(nv * (float)gamma[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 3) down proj rows, /HC, silu ----
    for (int orow = (int)sg; orow < R; orow += NUM_SG) {
        float acc = 0.0f;
        device const T* wrow = wd + (size_t)orow * HCD;
        for (int i = (int)lane; i < HCD; i += 32) {
            acc += (float)normed[i] * (float)wrow[i];
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float t0 = (float)((T)acc);             // Linear out cast
            t0 = (float)((T)(t0 * INV_HC));         // /hc_count
            mixv[orow] = (float)((T)(t0 / (1.0f + metal::exp(-t0))));  // silu
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 4) inject = 2*sigmoid((Wi @ normed)/HC) -- BEFORE the mix, which
    // repurposes the `normed` staging below.
    if (HAS_INJECT) {
        for (int h = (int)sg; h < HC; h += NUM_SG) {
            float acc = 0.0f;
            device const T* irow = wi + (size_t)h * HCD;
            for (int i = (int)lane; i < HCD; i += 32) {
                acc += (float)normed[i] * (float)irow[i];
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                float t1 = (float)((T)acc);
                t1 = (float)((T)(t1 * INV_HC));
                inject[(size_t)row * HC + h] = (T)(2.0f / (1.0f + metal::exp(-t1)));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 5a) up proj + sigmoid, gated product written back over `normed`
    // (one simdgroup per output row: lanes stride R -- coalesced wu reads)
    for (int pos = (int)sg; pos < HCD; pos += NUM_SG) {
        device const T* urow = wu + (size_t)pos * R;
        float a = 0.0f;
        for (int j = (int)lane; j < R; j += 32) a += mixv[j] * (float)urow[j];
        a = simd_sum(a);
        if (lane == 0) {
            a = (float)((T)a);                                   // Linear out
            float w = 1.0f / (1.0f + metal::exp(-a));            // sigmoid
            w = (float)((T)w);
            normed[pos] = (T)(w * (float)normed[pos]);           // bf16 mul
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 5b) mean over the HC groups ----
    for (int d0 = (int)tid; d0 < D; d0 += TG) {
        float acc_mix = 0.0f;
        for (int h = 0; h < HC; ++h) {
            acc_mix += (float)normed[h * D + d0];
        }
        mixed[(size_t)row * D + d0] = (T)(acc_mix * INV_HC);
    }

// END _SOURCE
