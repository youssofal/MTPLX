// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_2pass_paged.py. Each piece between MARK and END reaches Metal exactly as written.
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
// This is an opt-in verifier-correctness probe.  It keeps the vLLM-style physical
// page layout, but matches MLX's vector two-pass reduction topology instead of
// using the vLLM-Metal online softmax kernel.

// MARK: - _paged_partials_kernel.source

        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;

        typedef float U;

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

        __LOOP_HEADER__
            __LOOP_PREFIX__
            bool use_key = n <= (N - q_seq_len + q_seq_idx);
            if (use_key) {
                const int page_idx = n / PAGE_SIZE;
                const int page_offset = n - page_idx * PAGE_SIZE;
                const device InT* key_ptr = key_cache
                    + (((page_idx * PAGE_SIZE + page_offset) * Hk + kv_head_idx) * D)
                    + thread_index_in_simdgroup * qk_per_thread;
                const device InT* value_ptr = value_cache
                    + (((page_idx * PAGE_SIZE + page_offset) * Hk + kv_head_idx) * V)
                    + thread_index_in_simdgroup * v_per_thread;

                U score = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score += q[i] * static_cast<U>(key_ptr[i]);
                }
                score = simd_sum(score);

                U new_max = metal::max(max_score, score);
                U factor = fast::exp(max_score - new_max);
                U exp_score = fast::exp(score - new_max);

                max_score = new_max;
                sum_exp_score = sum_exp_score * factor + exp_score;
                for (int i = 0; i < v_per_thread; ++i) {
                    o[i] = o[i] * factor + exp_score * static_cast<U>(value_ptr[i]);
                }
            }
        }

        if (thread_index_in_simdgroup == 0) {
            sums[0] = sum_exp_score;
            maxs[0] = max_score;
        }
        for (int i = 0; i < v_per_thread; ++i) {
            partials[i] = static_cast<PartT>(o[i]);
        }
    
// END _paged_partials_kernel.source

// MARK: - _paged_reduce_kernel.source

        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int elem_per_thread = V / BD;

        typedef float U;

        threadgroup U outputs[BN * BD];

        const int head_idx = threadgroup_position_in_grid.x;
        const int q_seq_idx = threadgroup_position_in_grid.y;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const size_t q_offset = (size_t)head_idx * (size_t)threadgroups_per_grid.y + (size_t)q_seq_idx;
        const size_t p_head_base = q_offset * (size_t)blocks * (size_t)V;
        const size_t o_head_base = q_offset * (size_t)V;
        sums += q_offset * (size_t)blocks;
        maxs += q_offset * (size_t)blocks;

        U sum_exp_score = 0.0f;
        U max_score = Limits<U>::finite_min;

        for (int b = 0; b < blocks / BN; ++b) {
            max_score = metal::max(max_score, maxs[simd_lid + BN * b]);
        }
        max_score = simd_max(max_score);

        for (int b = 0; b < blocks / BN; ++b) {
            U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
            sum_exp_score += factor * sums[simd_lid + BN * b];
        }
        sum_exp_score = simd_sum(sum_exp_score);

        if (threads_per_threadgroup.x == 1024u) {
            thread U o[elem_per_thread] = {0};
            size_t p_idx = p_head_base + (size_t)simd_gid * (size_t)V + (size_t)simd_lid * elem_per_thread;
            for (int b = 0; b < blocks / BN; ++b) {
                U factor = fast::exp(maxs[simd_gid + BN * b] - max_score);
                for (int i = 0; i < elem_per_thread; ++i) {
                    o[i] += factor * static_cast<U>(partials[p_idx + i]);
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
            thread U o[2][elem_per_thread];
            for (int p = 0; p < 2; ++p) {
                for (int i = 0; i < elem_per_thread; ++i) {
                    o[p][i] = 0.0f;
                }
                const int v_sg = int(simd_gid) + p * BN_PHYS;
                size_t p_idx = p_head_base + (size_t)v_sg * (size_t)V + (size_t)simd_lid * elem_per_thread;
                for (int b = 0; b < blocks / BN; ++b) {
                    U factor = fast::exp(maxs[v_sg + BN * b] - max_score);
                    for (int i = 0; i < elem_per_thread; ++i) {
                        o[p][i] += factor * static_cast<U>(partials[p_idx + i]);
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
                    U red = simd_sum(outputs[v_sg * BD + simd_lid]);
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
    
// END _paged_reduce_kernel.source

// MARK: - _paged_partials_dynamic_offset_kernel.source

        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;

        typedef float U;

        thread U q[qk_per_thread];
        thread U o[v_per_thread] = {0};

        // ``offset`` is an int32 mx.array input (device pointer), not a
        // host scalar: static_cast<int>(offset) never compiled — this
        // kernel was dead on arrival behind its python mask gate
        // (found 2026-08-26 by the tailmask-elide equivalence test).
        const int N = offset[0];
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

        for (int n = block_idx; n < N; n += blocks) {
            bool use_key = n <= (N - q_seq_len + q_seq_idx);
            if (use_key) {
                const int page_idx = n / PAGE_SIZE;
                const int page_offset = n - page_idx * PAGE_SIZE;
                const device InT* key_ptr = key_cache
                    + (((page_idx * PAGE_SIZE + page_offset) * Hk + kv_head_idx) * D)
                    + thread_index_in_simdgroup * qk_per_thread;
                const device InT* value_ptr = value_cache
                    + (((page_idx * PAGE_SIZE + page_offset) * Hk + kv_head_idx) * V)
                    + thread_index_in_simdgroup * v_per_thread;

                U score = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score += q[i] * static_cast<U>(key_ptr[i]);
                }
                score = simd_sum(score);

                U new_max = metal::max(max_score, score);
                U factor = fast::exp(max_score - new_max);
                U exp_score = fast::exp(score - new_max);

                max_score = new_max;
                sum_exp_score = sum_exp_score * factor + exp_score;
                for (int i = 0; i < v_per_thread; ++i) {
                    o[i] = o[i] * factor + exp_score * static_cast<U>(value_ptr[i]);
                }
            }
        }

        if (thread_index_in_simdgroup == 0) {
            sums[0] = sum_exp_score;
            maxs[0] = max_score;
        }
        for (int i = 0; i < v_per_thread; ++i) {
            partials[i] = static_cast<PartT>(o[i]);
        }
    
// END _paged_partials_dynamic_offset_kernel.source
