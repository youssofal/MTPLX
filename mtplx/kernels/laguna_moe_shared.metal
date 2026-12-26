// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_moe_shared.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _shared_swiglu_kernel.source

        uint tg = threadgroup_position_in_grid.x;   // == token row
        uint lid = thread_position_in_threadgroup.x;

        threadgroup float xs[HIDDEN];
        threadgroup float hs[SHARED_INTER];

        // --- stage the token row in threadgroup memory (bf16/fp16 -> float) ---
        for (uint k = lid; k < HIDDEN; k += TG) {
            xs[k] = float(x[(size_t)tg * HIDDEN + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Phase 1: gate & up QMV (HIDDEN -> SHARED_INTER), fused SwiGLU ---
        for (uint m = lid; m < SHARED_INTER; m += TG) {
            const device uint*  gate_row = gate_w + (size_t)m * IN_PACKED;
            const device uint*  up_row   = up_w   + (size_t)m * IN_PACKED;
            const device float* gate_sc  = gate_s + (size_t)m * NG_IN;
            const device float* gate_bi  = gate_b + (size_t)m * NG_IN;
            const device float* up_sc    = up_s   + (size_t)m * NG_IN;
            const device float* up_bi    = up_b   + (size_t)m * NG_IN;

            float gacc = 0.0f;
            float uacc = 0.0f;
            for (uint g = 0; g < NG_IN; ++g) {
                float gsc = gate_sc[g];
                float gbi = gate_bi[g];
                float usc = up_sc[g];
                float ubi = up_bi[g];
                uint kbase = g * WPG * PACK;   // = g * 128
                uint wbase = g * WPG;
                for (uint wi = 0; wi < WPG; ++wi) {
                    uint gw = gate_row[wbase + wi];
                    uint uw = up_row[wbase + wi];
                    uint k = kbase + wi * PACK;
                    for (uint t = 0; t < PACK; ++t) {
                        float xv = xs[k + t];
                        uint gq = (gw >> (8u * t)) & 0xFFu;
                        uint uq = (uw >> (8u * t)) & 0xFFu;
                        gacc += (float(gq) * gsc + gbi) * xv;
                        uacc += (float(uq) * usc + ubi) * xv;
                    }
                }
            }
            // silu(gate) * up  ==  gate * sigmoid(gate) * up
            float sig = 1.0f / (1.0f + metal::precise::exp(-gacc));
            hs[m] = gacc * sig * uacc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Phase 2: down QMV (SHARED_INTER -> HIDDEN) into the row output ---
        size_t out_base = (size_t)tg * HIDDEN;
        for (uint n = lid; n < HIDDEN; n += TG) {
            const device uint*  dw  = down_w + (size_t)n * SI_PACKED;
            const device float* dsc = down_s + (size_t)n * NG_SI;
            const device float* dbi = down_b + (size_t)n * NG_SI;
            float acc = 0.0f;
            for (uint g = 0; g < NG_SI; ++g) {
                float sc = dsc[g];
                float bi = dbi[g];
                uint kbase = g * WPG * PACK;
                uint wbase = g * WPG;
                for (uint wi = 0; wi < WPG; ++wi) {
                    uint w = dw[wbase + wi];
                    uint k = kbase + wi * PACK;
                    for (uint t = 0; t < PACK; ++t) {
                        uint q = (w >> (8u * t)) & 0xFFu;
                        acc += (float(q) * sc + bi) * hs[k + t];
                    }
                }
            }
            out[out_base + n] = acc;
        }
    
// END _shared_swiglu_kernel.source
