// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_moe_gather_gemm.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Portions of this file are adapted from MLX.
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// Adapted from the **Laguna XS2.1** prefill MoE gather-GEMM design
// ``fp_gather_qmm_rhs_nax`` (Vendor/mlx-swift/.../fp_quantized_nax.cpp),
// re-expressed for **Laguna S-2.1**'s affine oQ4e bank (affine 4-bit, group_size
// 128) instead of the challenge's NVFP4 (group-16).
//
// ## What the challenge kernel actually is
//
// The challenge's own measured verdict (their notes): the prefill NVFP4 GEMM is
// the MLX builtin with "NO HEADROOM", the gather-staging levers were
// "shelved-regressed", RUNSKIP is "inert by default, prefill-only M>=64", and a
// split-K tile regroup was "+0.18%" (below their ~0.5-2.9% noise). Prefill also
// weights only 0.25 of their score.

// MARK: - _grouped_gather_kernel.source

        uint e = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;

        int cnt = row_count[e];
        if (cnt == 0) {           // RUNSKIP: skip empty expert tile
            return;
        }
        int rs = row_start[e];

        size_t w_e = (size_t)e * N_OUT * KP;
        size_t s_e = (size_t)e * N_OUT * KG;

        for (uint n = lid; n < N_OUT; n += TG) {
            const device uint*  wrow = w      + w_e + (size_t)n * KP;
            const device float* srow = scales + s_e + (size_t)n * KG;
            const device float* brow = biases + s_e + (size_t)n * KG;

            for (int r0 = 0; r0 < cnt; r0 += RT) {
                int rt = min((int)RT, cnt - r0);
                float acc[RT];
                for (uint i = 0; i < RT; ++i) acc[i] = 0.0f;

                for (uint g = 0; g < KG; ++g) {
                    float sc = srow[g];
                    float bi = brow[g];
                    uint kbase = g * WPG * 8u;
                    uint wbase = g * WPG;
                    for (uint wi = 0; wi < WPG; ++wi) {
                        uint word = wrow[wbase + wi];
                        uint k = kbase + wi * 8u;
                        for (uint t = 0; t < 8u; ++t) {
                            float wv = float((word >> (4u * t)) & 0xFu) * sc + bi;
                            uint kk = k + t;
                            for (int i = 0; i < rt; ++i) {
                                float xv = float(x[(size_t)(rs + r0 + i) * K_IN + kk]);
                                acc[i] += wv * xv;
                            }
                        }
                    }
                }
                for (int i = 0; i < rt; ++i) {
                    y[(size_t)(rs + r0 + i) * N_OUT + n] = acc[i];
                }
            }
        }
    
// END _grouped_gather_kernel.source
