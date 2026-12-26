// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_2pass.py. Each piece between MARK and END reaches Metal exactly as written.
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
// This is an exact-attention diagnostic kernel adapted for MTPLX's verify shapes:
// ``B=1``, GQA full-attention layers, ``q_len`` usually depth+1, and long cached
// KV.  It keeps the product path opt-in because reduction order differs from MLX's
// stock fused SDPA and must pass acceptance parity before any serving claim.

// MARK: - _reduce_kernel.source

        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int elem_per_thread = V / BD;

        auto head_idx = threadgroup_position_in_grid.x;
        auto q_seq_idx = threadgroup_position_in_grid.y;
        auto simd_gid = simdgroup_index_in_threadgroup;
        auto simd_lid = thread_index_in_simdgroup;

        const size_t q_offset = (size_t)head_idx * (size_t)M_FIXED + (size_t)q_seq_idx;
        const size_t p_head_base = q_offset * (size_t)blocks * (size_t)V;
        const size_t o_head_base = q_offset * (size_t)V;
        sums += q_offset * (size_t)blocks;
        maxs += q_offset * (size_t)blocks;

        threadgroup float outputs[BN * BD];

        float sum_exp_score = 0.0f;
        float max_score = Limits<float>::finite_min;

        for (int b = 0; b < blocks / BN; ++b) {
            max_score = metal::max(max_score, maxs[simd_lid + BN * b]);
        }
        max_score = simd_max(max_score);

        for (int b = 0; b < blocks / BN; ++b) {
            float factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
            sum_exp_score += factor * sums[simd_lid + BN * b];
        }
        sum_exp_score = simd_sum(sum_exp_score);

        if (threads_per_threadgroup.x == 1024u) {
            thread float o[elem_per_thread];
            for (int i = 0; i < elem_per_thread; ++i) {
                o[i] = 0.0f;
            }
            size_t p_idx = p_head_base + (size_t)simd_gid * (size_t)V + (size_t)simd_lid * elem_per_thread;
            for (int b = 0; b < blocks / BN; ++b) {
                float factor = fast::exp(maxs[simd_gid + BN * b] - max_score);
                for (int i = 0; i < elem_per_thread; ++i) {
                    o[i] += factor * static_cast<float>(partials[p_idx + i]);
                }
                p_idx += (size_t)BN * (size_t)V;
            }

            for (int i = 0; i < elem_per_thread; ++i) {
                outputs[simd_lid * BD + simd_gid] = o[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
                o[i] = sum_exp_score == 0.0f ? o[i] : (o[i] / sum_exp_score);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (simd_lid == 0) {
                for (int i = 0; i < elem_per_thread; ++i) {
                    out[o_head_base + (size_t)simd_gid * elem_per_thread + i] = static_cast<InT>(o[i]);
                }
            }
        } else {
            // Virtual-32-simdgroup reduction on 16 physical simdgroups (512 threads):
            // preserves exact BN=32 FP32 accumulation and simd_sum order (class A).
            constexpr int BN_PHYS = 16;
            thread float o[2][elem_per_thread];
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < elem_per_thread; ++i) {
                    o[p][i] = 0.0f;
                }
                const int v_sg = int(simd_gid) + p * BN_PHYS;
                size_t p_idx = p_head_base + (size_t)v_sg * (size_t)V + (size_t)simd_lid * elem_per_thread;
                for (int b = 0; b < blocks / BN; ++b) {
                    float factor = fast::exp(maxs[v_sg + BN * b] - max_score);
                    for (int i = 0; i < elem_per_thread; ++i) {
                        o[p][i] += factor * static_cast<float>(partials[p_idx + i]);
                    }
                    p_idx += (size_t)BN * (size_t)V;
                }
            }

            for (int i = 0; i < elem_per_thread; ++i) {
                outputs[simd_lid * BD + simd_gid] = o[0][i];
                outputs[simd_lid * BD + simd_gid + BN_PHYS] = o[1][i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int p = 0; p < 2; ++p) {
                    const int v_sg = int(simd_gid) + p * BN_PHYS;
                    float red = simd_sum(outputs[v_sg * BD + simd_lid]);
                    o[p][i] = sum_exp_score == 0.0f ? red : (red / sum_exp_score);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (simd_lid == 0) {
                for (int p = 0; p < 2; ++p) {
                    const int v_sg = int(simd_gid) + p * BN_PHYS;
                    for (int i = 0; i < elem_per_thread; ++i) {
                        out[o_head_base + (size_t)v_sg * elem_per_thread + i] = static_cast<InT>(o[p][i]);
                    }
                }
            }
        }
    
// END _reduce_kernel.source
