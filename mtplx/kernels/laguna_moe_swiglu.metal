// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_moe_swiglu.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Adapted from the **Laguna XS2.1** fused SwiGLU design that collapses one
// routed expert's SwiGLU (``down(silu(gate(x)) * up(x))``) into a single hand QMV
// dispatch, re-expressed for **Laguna S-2.1**'s affine oQ4e bank instead of the
// challenge's NVFP4:
//
// axis (hidden)       XS2.1 2048   ->  S2.1 3072
// moe_intermediate    (donor)      ->  S2.1 1024
// experts / top_k     256 / (donor)->  256 / 10
// routed quant        NVFP4        ->  affine 4-bit, group_size 128
//                                      (w = q*scale + bias per group of 128)

// MARK: - _routed_swiglu_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;

        uint row = tg / TOP_K;
        uint slot = tg - row * TOP_K;
        uint e = uint(indices[(size_t)row * TOP_K + slot]);

        threadgroup float xs[HIDDEN];
        threadgroup float hs[MOE_INTER];

        // --- stage the token row in threadgroup memory (bf16/fp16 -> float) ---
        for (uint k = lid; k < HIDDEN; k += TG) {
            xs[k] = float(x[(size_t)row * HIDDEN + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Phase 1: gate & up QMV, then fused SwiGLU into hs[] ---
        size_t g_wbase = (size_t)e * MOE_INTER * IN_PACKED;
        size_t g_sbase = (size_t)e * MOE_INTER * NG_IN;
        for (uint m = lid; m < MOE_INTER; m += TG) {
            const device uint* gate_row = gate_w + g_wbase + (size_t)m * IN_PACKED;
            const device uint* up_row   = up_w   + g_wbase + (size_t)m * IN_PACKED;
            const device float* gate_sc = gate_s + g_sbase + (size_t)m * NG_IN;
            const device float* gate_bi = gate_b + g_sbase + (size_t)m * NG_IN;
            const device float* up_sc   = up_s   + g_sbase + (size_t)m * NG_IN;
            const device float* up_bi   = up_b   + g_sbase + (size_t)m * NG_IN;

            float gacc = 0.0f;
            float uacc = 0.0f;
            for (uint g = 0; g < NG_IN; ++g) {
                float gsc = gate_sc[g];
                float gbi = gate_bi[g];
                float usc = up_sc[g];
                float ubi = up_bi[g];
                uint kbase = g * WPG * 8u;      // = g * 128
                uint wbase = g * WPG;
                for (uint wi = 0; wi < WPG; ++wi) {
                    uint gw = gate_row[wbase + wi];
                    uint uw = up_row[wbase + wi];
                    uint k = kbase + wi * 8u;
                    for (uint t = 0; t < 8u; ++t) {
                        float xv = xs[k + t];
                        uint gq = (gw >> (4u * t)) & 0xFu;
                        uint uq = (uw >> (4u * t)) & 0xFu;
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

        // --- Phase 2: down QMV (MOE_INTER -> HIDDEN) into the expert output ---
        size_t d_wbase = (size_t)e * HIDDEN * MI_PACKED;
        size_t d_sbase = (size_t)e * HIDDEN * NG_MI;
        size_t out_base = (size_t)tg * HIDDEN;   // tg == row*TOP_K + slot
        for (uint n = lid; n < HIDDEN; n += TG) {
            const device uint* dw = down_w + d_wbase + (size_t)n * MI_PACKED;
            const device float* dsc = down_s + d_sbase + (size_t)n * NG_MI;
            const device float* dbi = down_b + d_sbase + (size_t)n * NG_MI;
            float acc = 0.0f;
            for (uint g = 0; g < NG_MI; ++g) {
                float sc = dsc[g];
                float bi = dbi[g];
                uint kbase = g * WPG * 8u;
                uint wbase = g * WPG;
                for (uint wi = 0; wi < WPG; ++wi) {
                    uint w = dw[wbase + wi];
                    uint k = kbase + wi * 8u;
                    for (uint t = 0; t < 8u; ++t) {
                        uint q = (w >> (4u * t)) & 0xFu;
                        acc += (float(q) * sc + bi) * hs[k + t];
                    }
                }
            }
            out[out_base + n] = acc;
        }
    
// END _routed_swiglu_kernel.source
