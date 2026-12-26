// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_moe_merged.py. Each piece between MARK and END reaches Metal exactly as written.
//
// The **Laguna XS2.1** "9-slot merged" MoE design: it
// fuses the token's top-8 routed experts **and** the one shared expert into a
// single dispatch (8 routed + 1 shared = 9 slots). For **Laguna S-2.1** the top-k
// is 10, so the merge is **11 slots** (top-10 routed + 1 shared); this module
// adapts the count.

// MARK: - _merged_swiglu_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;

        uint row = tg / SLOTS;
        uint slot = tg - row * SLOTS;

        threadgroup float xs[HIDDEN];
        threadgroup float hs[MAX_INTER];

        // --- stage the token row (bf16/fp16 -> float) ---
        for (uint k = lid; k < HIDDEN; k += TG) {
            xs[k] = float(x[(size_t)row * HIDDEN + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        size_t out_base = (size_t)tg * HIDDEN;   // out[row, slot, :]

        if (slot < TOP_K) {
            // ================= routed expert (affine 4-bit) =================
            uint e = uint(indices[(size_t)row * TOP_K + slot]);
            float wscale = float(weights[(size_t)row * TOP_K + slot]);

            size_t g_wbase = (size_t)e * MOE_INTER * R_IN_PACKED;
            size_t g_sbase = (size_t)e * MOE_INTER * NG_IN;
            for (uint m = lid; m < MOE_INTER; m += TG) {
                const device uint*  gate_row = gate_w4 + g_wbase + (size_t)m * R_IN_PACKED;
                const device uint*  up_row   = up_w4   + g_wbase + (size_t)m * R_IN_PACKED;
                const device float* gate_sc  = gate_s4 + g_sbase + (size_t)m * NG_IN;
                const device float* gate_bi  = gate_b4 + g_sbase + (size_t)m * NG_IN;
                const device float* up_sc    = up_s4   + g_sbase + (size_t)m * NG_IN;
                const device float* up_bi    = up_b4   + g_sbase + (size_t)m * NG_IN;

                float gacc = 0.0f;
                float uacc = 0.0f;
                for (uint g = 0; g < NG_IN; ++g) {
                    float gsc = gate_sc[g];
                    float gbi = gate_bi[g];
                    float usc = up_sc[g];
                    float ubi = up_bi[g];
                    uint kbase = g * R_WPG * 8u;   // = g * 128
                    uint wbase = g * R_WPG;
                    for (uint wi = 0; wi < R_WPG; ++wi) {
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
                float sig = 1.0f / (1.0f + metal::precise::exp(-gacc));
                hs[m] = gacc * sig * uacc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            size_t d_wbase = (size_t)e * HIDDEN * R_MI_PACKED;
            size_t d_sbase = (size_t)e * HIDDEN * R_NG_MI;
            for (uint n = lid; n < HIDDEN; n += TG) {
                const device uint*  dw  = down_w4 + d_wbase + (size_t)n * R_MI_PACKED;
                const device float* dsc = down_s4 + d_sbase + (size_t)n * R_NG_MI;
                const device float* dbi = down_b4 + d_sbase + (size_t)n * R_NG_MI;
                float acc = 0.0f;
                for (uint g = 0; g < R_NG_MI; ++g) {
                    float sc = dsc[g];
                    float bi = dbi[g];
                    uint kbase = g * R_WPG * 8u;
                    uint wbase = g * R_WPG;
                    for (uint wi = 0; wi < R_WPG; ++wi) {
                        uint w = dw[wbase + wi];
                        uint k = kbase + wi * 8u;
                        for (uint t = 0; t < 8u; ++t) {
                            uint q = (w >> (4u * t)) & 0xFu;
                            acc += (float(q) * sc + bi) * hs[k + t];
                        }
                    }
                }
                out[out_base + n] = wscale * acc;
            }
        } else {
            // ================= shared expert (affine 8-bit) =================
            for (uint m = lid; m < SHARED_INTER; m += TG) {
                const device uint*  gate_row = gate_w8 + (size_t)m * S_IN_PACKED;
                const device uint*  up_row   = up_w8   + (size_t)m * S_IN_PACKED;
                const device float* gate_sc  = gate_s8 + (size_t)m * NG_IN;
                const device float* gate_bi  = gate_b8 + (size_t)m * NG_IN;
                const device float* up_sc    = up_s8   + (size_t)m * NG_IN;
                const device float* up_bi    = up_b8   + (size_t)m * NG_IN;

                float gacc = 0.0f;
                float uacc = 0.0f;
                for (uint g = 0; g < NG_IN; ++g) {
                    float gsc = gate_sc[g];
                    float gbi = gate_bi[g];
                    float usc = up_sc[g];
                    float ubi = up_bi[g];
                    uint kbase = g * S_WPG * 4u;   // = g * 128
                    uint wbase = g * S_WPG;
                    for (uint wi = 0; wi < S_WPG; ++wi) {
                        uint gw = gate_row[wbase + wi];
                        uint uw = up_row[wbase + wi];
                        uint k = kbase + wi * 4u;
                        for (uint t = 0; t < 4u; ++t) {
                            float xv = xs[k + t];
                            uint gq = (gw >> (8u * t)) & 0xFFu;
                            uint uq = (uw >> (8u * t)) & 0xFFu;
                            gacc += (float(gq) * gsc + gbi) * xv;
                            uacc += (float(uq) * usc + ubi) * xv;
                        }
                    }
                }
                float sig = 1.0f / (1.0f + metal::precise::exp(-gacc));
                hs[m] = gacc * sig * uacc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint n = lid; n < HIDDEN; n += TG) {
                const device uint*  dw  = down_w8 + (size_t)n * S_SI_PACKED;
                const device float* dsc = down_s8 + (size_t)n * S_NG_SI;
                const device float* dbi = down_b8 + (size_t)n * S_NG_SI;
                float acc = 0.0f;
                for (uint g = 0; g < S_NG_SI; ++g) {
                    float sc = dsc[g];
                    float bi = dbi[g];
                    uint kbase = g * S_WPG * 4u;
                    uint wbase = g * S_WPG;
                    for (uint wi = 0; wi < S_WPG; ++wi) {
                        uint w = dw[wbase + wi];
                        uint k = kbase + wi * 4u;
                        for (uint t = 0; t < 4u; ++t) {
                            uint q = (w >> (8u * t)) & 0xFFu;
                            acc += (float(q) * sc + bi) * hs[k + t];
                        }
                    }
                }
                out[out_base + n] = acc;   // shared term un-scaled
            }
        }
    
// END _merged_swiglu_kernel.source
