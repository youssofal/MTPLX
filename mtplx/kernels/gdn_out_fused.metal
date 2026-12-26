// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_out_fused.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SRC

    constexpr int K = NH * HD;
    constexpr int GS = GS_C;                  // quant group size
    constexpr int NGROUPS = K / GS;
    constexpr int WPG = GS / 8;               // u32 words per group
    constexpr int NSG = NSG_C;                // simdgroups per threadgroup (8 on M1/M2, 16 on M3+)
    constexpr int TG = NSG * 32;              // 256 on M1/M2, 512 on M3+

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    threadgroup float tg_rms[NH];
    threadgroup T tg_v[K];

    // Phase 1a: per-head sum of squares.
    for (uint h = sg; h < (uint)NH; h += NSG) {
        float part = 0.0f;
        for (uint d = lane; d < (uint)HD; d += 32) {
            const float xv = (float)x[h * HD + d];
            part += xv * xv;
        }
        part = simd_sum(part);
        if (lane == 0) {
            tg_rms[h] = metal::rsqrt(part / (float)HD + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1b: gated-normed values, cast through T (supports sigmoid or silu).
    for (uint i = tid; i < (uint)K; i += TG) {
        const uint h = i / HD;
        const uint d = i % HD;
        const float normed = (float)x[i] * tg_rms[h] * (float)wn[d];
        const float zf = (float)z[i];
        const float g = GATE_SILU
            ? (zf / (1.0f + metal::exp(-zf)))
            : (1.0f / (1.0f + metal::exp(-zf)));
        tg_v[i] = (T)(g * normed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: one simdgroup per output row.
    const uint row = threadgroup_position_in_grid.x * NSG + sg;
    if (row >= (uint)DMODEL) return;
    const device uint32_t* wrow = qw + (size_t)row * (K / 8);
    // scale/bias buffers keep their own dtype (bf16/fp16 in shipped packs) —
    // never retype them through T (T follows x, which is fp32 when the
    // delta kernel hands over float state rows)
    const device auto* srow = qs + (size_t)row * NGROUPS;
    const device auto* brow = qb + (size_t)row * NGROUPS;
    float acc = 0.0f;
    for (int g = lane; g < NGROUPS; g += 32) {
        const float s = (float)srow[g];
        const float b = (float)brow[g];
        const device uint32_t* wg = wrow + g * WPG;
        const int base = g * GS;
        float qacc = 0.0f;
        float vsum = 0.0f;
        for (int wi = 0; wi < WPG; ++wi) {
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 8;
            for (int nib = 0; nib < 8; ++nib) {
                const float vv = (float)tg_v[i0 + nib];
                qacc += (float)((word >> (4 * nib)) & 0xF) * vv;
                vsum += vv;
            }
        }
        acc += s * qacc + b * vsum;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = (T)acc;
    }

// END _SRC
