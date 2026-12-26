// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of moe_shared.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _PAIR_SOURCE

        constexpr int SK = 2560;
        constexpr int SGS = 64;
        constexpr int SNG = SK / SGS;                // 40 groups a row
        constexpr int SSUB = 8;
        constexpr int SKLANES = 8;
        constexpr int SVECS = 4;
        constexpr int SI = 640;                      // pairs: gate row p, up row SI + p
        constexpr int SVL = VEC_LANES;
        constexpr int SRV = SVECS / SVL;             // vectors per lane
        constexpr int SPR = SKLANES * SVL;           // threads per pair
        constexpr int SPS = 32 / SPR;                // pairs per simdgroup

        const uint s_sgid = simdgroup_index_in_threadgroup;
        const uint s_slid = thread_index_in_simdgroup;
        const int s_row_in_tg = int(s_sgid) * SPS + int(s_slid) / SPR;
        const int s_rem = int(s_slid) % SPR;
        const int s_v_lane = s_rem / SKLANES;
        const int s_k_lane = s_rem % SKLANES;
        const int pair = int(moe_block - ROUTER_BLOCKS) * 8 + s_row_in_tg;

        const device uchar* gate_row =
            (const device uchar*)gu_weights + (size_t)pair * SK;
        const device uchar* up_row =
            (const device uchar*)gu_weights + (size_t)(SI + pair) * SK;
        const device bfloat* gate_srow = gu_scales + (size_t)pair * SNG;
        const device bfloat* gate_brow = gu_biases + (size_t)pair * SNG;
        const device bfloat* up_srow = gu_scales + (size_t)(SI + pair) * SNG;
        const device bfloat* up_brow = gu_biases + (size_t)(SI + pair) * SNG;

        float gate_result[SRV];
        float up_result[SRV];
        #pragma clang loop unroll(full)
        for (int j = 0; j < SRV; ++j) {
            gate_result[j] = 0.0f;
            up_result[j] = 0.0f;
        }

        // Each row exactly as the router rows above accumulate theirs.
        for (int g = s_k_lane; g < SNG; g += SKLANES) {
            const float gate_scale = float(gate_srow[g]);
            const float gate_bias = float(gate_brow[g]);
            const float up_scale = float(up_srow[g]);
            const float up_bias = float(up_brow[g]);
            #pragma clang loop unroll(full)
            for (int sc = 0; sc < SGS / SSUB; ++sc) {
                const int k0 = g * SGS + sc * SSUB;
                const device uchar* gate_wc = gate_row + k0;
                const device uchar* up_wc = up_row + k0;
                float gate_dq[SSUB];
                float up_dq[SSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    gate_dq[i] = float(gate_scale * gate_wc[i] + gate_bias);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    up_dq[i] = float(up_scale * up_wc[i] + up_bias);
                }
                #pragma clang loop unroll(full)
                for (int j = 0; j < SRV; ++j) {
                    const int v = s_v_lane * SRV + j;
                    const device bfloat* xc = x + (size_t)v * SK + k0;
                    float gate_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < SSUB; ++i) {
                        gate_acc += float(xc[i]) * gate_dq[i];
                    }
                    gate_result[j] += gate_acc;
                    float up_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < SSUB; ++i) {
                        up_acc += float(xc[i]) * up_dq[i];
                    }
                    up_result[j] += up_acc;
                }
            }
        }

        #pragma clang loop unroll(full)
        for (int j = 0; j < SRV; ++j) {
            gate_result[j] += simd_shuffle_down(gate_result[j], 4);
            gate_result[j] += simd_shuffle_down(gate_result[j], 2);
            gate_result[j] += simd_shuffle_down(gate_result[j], 1);
            up_result[j] += simd_shuffle_down(up_result[j], 4);
            up_result[j] += simd_shuffle_down(up_result[j], 2);
            up_result[j] += simd_shuffle_down(up_result[j], 1);
        }

        if (s_k_lane == 0) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < SRV; ++j) {
                const int v = s_v_lane * SRV + j;
                // Both products round to the element type where MLX stores
                // them; silu(gate) is the lowering's own value, from the table.
                const bfloat gate_value = bfloat(gate_result[j]);
                const bfloat up_value = bfloat(up_result[j]);
                const float silu = float(silu_table[as_type<ushort>(gate_value)]);
                shared_h[(size_t)v * SI + pair] = bfloat(silu * float(up_value));
            }
        }

// END _PAIR_SOURCE

// MARK: - _SHARED_PASS

    if (simd_group == SHARED_SIMDGROUP) {
        // The shared expert's down product for these four outputs: the 8-bit
        // group-64 product at 640 inputs, one output per lane octet.
        constexpr int DK = 640;
        constexpr int DGS = 64;
        constexpr int DNG = DK / DGS;                // 10 groups a row
        constexpr int DSUB = 8;
        constexpr int DKLANES = 8;
        const int d_out = int(lane) / DKLANES;
        const int d_k_lane = int(lane) % DKLANES;
        const size_t d_column = (size_t)(output_base + uint(d_out));
        const device uchar* d_wrow =
            (const device uchar*)shared_weights + d_column * DK;
        const device bfloat* d_srow = shared_scales + d_column * DNG;
        const device bfloat* d_brow = shared_biases + d_column * DNG;
        const device bfloat* d_x = shared_h + (size_t)row * DK;
        float d_result = 0.0f;
        for (int g = d_k_lane; g < DNG; g += DKLANES) {
            const float d_scale = float(d_srow[g]);
            const float d_bias = float(d_brow[g]);
            #pragma clang loop unroll(full)
            for (int sc = 0; sc < DGS / DSUB; ++sc) {
                const int k0 = g * DGS + sc * DSUB;
                const device uchar* d_wc = d_wrow + k0;
                float d_dq[DSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB; ++i) {
                    d_dq[i] = float(d_scale * d_wc[i] + d_bias);
                }
                const device bfloat* d_xc = d_x + k0;
                float d_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB; ++i) {
                    d_acc += float(d_xc[i]) * d_dq[i];
                }
                d_result += d_acc;
            }
        }
        d_result += simd_shuffle_down(d_result, 4);
        d_result += simd_shuffle_down(d_result, 2);
        d_result += simd_shuffle_down(d_result, 1);
        if (d_k_lane == 0) {
            shared_dots[d_out] = d_result;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

// END _SHARED_PASS
