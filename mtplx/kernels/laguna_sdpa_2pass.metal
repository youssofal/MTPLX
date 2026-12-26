// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_sdpa_2pass.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _pass1_kernel.source

        typedef float U;
        uint tg = threadgroup_position_in_grid.x;
        uint simd_gid = simdgroup_index_in_threadgroup;   // 0..31, strides KV chunk
        uint simd_lid = thread_index_in_simdgroup;         // 0..31, over head_dim

        threadgroup U outputs[BN * BD];
        threadgroup U max_scores[BN];
        threadgroup U sum_exp_scores[BN];

        // Decode threadgroup id -> (batch, query-group, chunk)
        uint Su = uint(S);
        uint per_batch = uint(GROUPS_PER_BATCH) * Su;
        uint b = tg / per_batch;
        uint rem = tg - b * per_batch;
        uint hg = rem / Su;
        uint s = rem - hg * Su;

        uint q_head_base = hg * uint(GROUP);
        uint kv_head = q_head_base / uint(GQA);

        // Chunk boundaries over the N keys.
        int chunk_len = (N + int(S) - 1) / int(S);
        int chunk_start = int(s) * chunk_len;
        int chunk_end = chunk_start + chunk_len;
        if (chunk_end > N) chunk_end = N;

        size_t k_base = ((size_t)(b * uint(HK) + kv_head) * (size_t)N) * (size_t)D;
        const device T* kptr = keys + k_base
            + (size_t)(chunk_start + int(simd_gid)) * (size_t)D + simd_lid * QK_PER_THREAD;
        const device T* vptr = values + k_base
            + (size_t)(chunk_start + int(simd_gid)) * (size_t)D + simd_lid * V_PER_THREAD;
        int inner_stride = BN * D;

        // Load GROUP query heads (scaled), zero GROUP output accumulators.
        thread U q[GROUP][QK_PER_THREAD];
        thread U o[GROUP][V_PER_THREAD];
        U maxs[GROUP];
        U sums[GROUP];
        for (int g = 0; g < GROUP; ++g) {
            const device T* qp = queries
                + (size_t)(b * uint(HQ) + q_head_base + uint(g)) * (size_t)D
                + simd_lid * QK_PER_THREAD;
            for (int j = 0; j < QK_PER_THREAD; ++j) {
                q[g][j] = static_cast<U>(scale) * static_cast<U>(qp[j]);
            }
            for (int j = 0; j < V_PER_THREAD; ++j) {
                o[g][j] = 0;
            }
            maxs[g] = Limits<U>::finite_min;
            sums[g] = 0;
        }

        // Scan THIS chunk only: read k and v ONCE per key, reuse across GROUP heads.
        for (int i = chunk_start + int(simd_gid); i < chunk_end; i += BN) {
            U k[QK_PER_THREAD];
            U vv[V_PER_THREAD];
            for (int j = 0; j < QK_PER_THREAD; ++j) {
                k[j] = static_cast<U>(kptr[j]);
            }
            for (int j = 0; j < V_PER_THREAD; ++j) {
                vv[j] = static_cast<U>(vptr[j]);
            }
            for (int g = 0; g < GROUP; ++g) {
                U score = 0;
                for (int j = 0; j < QK_PER_THREAD; ++j) {
                    score += q[g][j] * k[j];
                }
                score = simd_sum(score);
                U new_max = max(maxs[g], score);
                U factor = fast::exp(maxs[g] - new_max);
                U exp_score = fast::exp(score - new_max);
                maxs[g] = new_max;
                sums[g] = sums[g] * factor + exp_score;
                for (int j = 0; j < V_PER_THREAD; ++j) {
                    o[g][j] = o[g][j] * factor + exp_score * vv[j];
                }
            }
            kptr += inner_stride;
            vptr += inner_stride;
        }

        // Combine the BN simdgroup partials per head; store UN-normalized (m,l,acc).
        for (int g = 0; g < GROUP; ++g) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lid == 0) {
                max_scores[simd_gid] = maxs[g];
                sum_exp_scores[simd_gid] = sums[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U m = (simd_lid < uint(BN)) ? max_scores[simd_lid] : Limits<U>::finite_min;
            U gmax = simd_max(m);
            U factor = (simd_lid < uint(BN)) ? fast::exp(m - gmax) : U(0);
            U gsum = simd_sum((simd_lid < uint(BN)) ? (sum_exp_scores[simd_lid] * factor) : U(0));

            uint qh = q_head_base + uint(g);
            size_t ml_idx = (size_t)(b * uint(HQ) + qh) * (size_t)S + (size_t)s;
            if (simd_gid == 0 && simd_lid == 0) {
                partial_m[ml_idx] = gmax;
                partial_l[ml_idx] = gsum;
            }
            size_t out_base =
                ((size_t)(b * uint(HQ) + qh) * (size_t)S + (size_t)s) * (size_t)D;
            for (int i = 0; i < V_PER_THREAD; ++i) {
                outputs[simd_lid * uint(BN) + simd_gid] = o[g][i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint d_sg = simd_gid; d_sg < uint(BD); d_sg += uint(BN)) {
                    U val = (simd_lid < uint(BN)) ? (outputs[d_sg * uint(BN) + simd_lid] * factor) : U(0);
                    U red = simd_sum(val);
                    if (simd_lid == 0) {
                        partial_out[out_base + (size_t)(d_sg * uint(V_PER_THREAD) + uint(i))] = red;
                    }
                }
                if (i + 1 < V_PER_THREAD) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    
// END _pass1_kernel.source

// MARK: - _pass2_kernel.source

        typedef float U;
        uint tg = threadgroup_position_in_grid.x;         // which (b, query-head)
        uint t = thread_position_in_threadgroup.x;         // 0..D-1, one output component

        uint b = tg / uint(HQ);
        uint qh = tg - b * uint(HQ);
        uint Su = uint(S);

        size_t ml_base = (size_t)(b * uint(HQ) + qh) * (size_t)S;
        size_t po_base = ml_base * (size_t)D;

        // Global max over the S chunk-maxima.
        U gmax = Limits<U>::finite_min;
        for (uint c = 0; c < Su; ++c) {
            gmax = max(gmax, partial_m[ml_base + c]);
        }

        // Log-sum-exp combine of the S partials for this component.
        U L = 0;
        U acc = 0;
        for (uint c = 0; c < Su; ++c) {
            U m = partial_m[ml_base + c];
            U l = partial_l[ml_base + c];
            U f = fast::exp(m - gmax);
            L += l * f;
            acc += partial_out[po_base + (size_t)c * (size_t)D + t] * f;
        }
        U res = (L == 0) ? 0 : acc / L;
        out[(size_t)(b * uint(HQ) + qh) * (size_t)D + t] = static_cast<T>(res);
    
// END _pass2_kernel.source
