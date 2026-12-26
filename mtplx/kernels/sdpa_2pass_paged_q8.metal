// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_2pass_paged_q8.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Wired as the q8 kv_quant decode route (cache_state
// VllmMetalPagedKVCache._kv_quant_2pass_attention), where the alternative is the
// dequant fallback rather than the dense kernel the verdict below measured.

// MARK: - _paged_partials_kernel_q8.source

        typedef float U;
        constexpr int qk_per_thread = D / 32;
        constexpr int v_per_thread = V / 32;

        thread U q[qk_per_thread];
        thread U o[v_per_thread] = {0};

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int batch_idx = threadgroup_position_in_grid.y;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_factor = threads_per_threadgroup.y;
        const int q_seq_len = threads_per_threadgroup.z;
        const int q_seq_idx = thread_position_in_threadgroup.z;
        const int q_head_idx = gqa_factor * kv_head_idx + thread_position_in_threadgroup.y;
        const int num_kv_heads = threadgroups_per_grid.x;
        const int num_q_heads = num_kv_heads * gqa_factor;
        const int q_batch_head_idx = batch_idx * num_q_heads + q_head_idx;
        const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;

        queries += o_offset * D + thread_index_in_simdgroup * qk_per_thread;
        partials += (o_offset * blocks + block_idx) * V
            + thread_index_in_simdgroup * v_per_thread;
        sums += o_offset * blocks + block_idx;
        maxs += o_offset * blocks + block_idx;

        for (int i = 0; i < qk_per_thread; ++i) {
            q[i] = static_cast<U>(scale) * static_cast<U>(queries[i]);
        }

        U max_score = Limits<U>::finite_min;
        U sum_exp_score = 0.0f;

        const int N = int(N_tokens);
        for (int n = block_idx; n < N; n += blocks) {
            bool use_key = n <= (N - q_seq_len + q_seq_idx);
            if (use_key) {
                const int page_idx = n / PAGE_SIZE;
                const int page_offset = n - page_idx * PAGE_SIZE;
                const int tok_head = (page_idx * PAGE_SIZE + page_offset) * Hk + kv_head_idx;
                // Vectorized byte loads: qk_per_thread/v_per_thread int8s per
                // thread are read as packed char4 words (one 32-bit load per
                // 4 elements) instead of per-element byte loads.
                const device char4* key_ptr4 = (const device char4*)(key_q
                    + tok_head * D
                    + thread_index_in_simdgroup * qk_per_thread);
                const device char4* value_ptr4 = (const device char4*)(value_q
                    + tok_head * V
                    + thread_index_in_simdgroup * v_per_thread);
                const U k_scale = static_cast<U>(key_scales[tok_head]);
                const U v_scale = static_cast<U>(value_scales[tok_head]);

                U score = 0.0f;
                for (int w = 0; w < qk_per_thread / 4; ++w) {
                    const float4 kw = static_cast<float4>(key_ptr4[w]);
                    score += q[4 * w + 0] * kw.x;
                    score += q[4 * w + 1] * kw.y;
                    score += q[4 * w + 2] * kw.z;
                    score += q[4 * w + 3] * kw.w;
                }
                for (int i = 4 * (qk_per_thread / 4); i < qk_per_thread; ++i) {
                    score += q[i]
                        * static_cast<U>(((const device int8_t*)key_ptr4)[i]);
                }
                score *= k_scale;
                score = simd_sum(score);

                U new_max = metal::max(max_score, score);
                U factor = fast::exp(max_score - new_max);
                U exp_score = fast::exp(score - new_max);

                max_score = new_max;
                sum_exp_score = sum_exp_score * factor + exp_score;
                const U ev_scale = exp_score * v_scale;
                for (int w = 0; w < v_per_thread / 4; ++w) {
                    const float4 vw = static_cast<float4>(value_ptr4[w]);
                    o[4 * w + 0] = o[4 * w + 0] * factor + ev_scale * vw.x;
                    o[4 * w + 1] = o[4 * w + 1] * factor + ev_scale * vw.y;
                    o[4 * w + 2] = o[4 * w + 2] * factor + ev_scale * vw.z;
                    o[4 * w + 3] = o[4 * w + 3] * factor + ev_scale * vw.w;
                }
                for (int i = 4 * (v_per_thread / 4); i < v_per_thread; ++i) {
                    o[i] = o[i] * factor
                        + ev_scale
                        * static_cast<U>(((const device int8_t*)value_ptr4)[i]);
                }
            }
        }

        if (thread_index_in_simdgroup == 0) {
            sums[0] = sum_exp_score;
            maxs[0] = max_score;
        }
        // PartT, not InT: o[] is not yet divided by sum_exp_score
        // (see sdpa_2pass.unnormalized_partials_dtype).
        for (int i = 0; i < v_per_thread; ++i) {
            partials[i] = static_cast<PartT>(o[i]);
        }
    
// END _paged_partials_kernel_q8.source
