// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_gqa_packed.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _packed_partials_kernel.source

        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;
        constexpr int QH = (QL > 4) ? (QL - 4) : 0;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;

        thread U q[QL][qk_per_thread];
        thread U o[QL][v_per_thread];
        float4 max_score = Limits<U>::finite_min;
        float4 sum_exp = 0.0f;
        float4 max_score2 = Limits<U>::finite_min;
        float4 sum_exp2 = 0.0f;

        for (int j = 0; j < QL; ++j) {
            const device InT* q_ptr = queries
                + (q_head_idx * QL + j) * D + simd_lid * qk_per_thread;
            for (int i = 0; i < qk_per_thread; ++i) {
                q[j][i] = static_cast<U>(scale) * static_cast<U>(q_ptr[i]);
            }
            for (int i = 0; i < v_per_thread; ++i) {
                o[j][i] = 0.0f;
            }
        }

        const device InT* k_ptr = keys
            + (size_t)kv_head_idx * k_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * qk_per_thread;
        const device InT* v_ptr = values
            + (size_t)kv_head_idx * v_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * v_per_thread;

        // Rows visible to every query row run branch-free; the last QL-1
        // rows take the per-row causal predicate in the tail loop below.
        const int n_full = n_kv - QL;

        for (int n = block_idx; n <= n_full; n += blocks) {
            U k_vec[qk_per_thread];
            for (int i = 0; i < qk_per_thread; ++i) {
                k_vec[i] = static_cast<U>(k_ptr[i]);
            }
            float4 score = 0.0f;
            float4 score2 = 0.0f;
            for (int i = 0; i < qk_per_thread; ++i) {
                score.x += q[0][i] * k_vec[i];
                if (QL > 1) score.y += q[1][i] * k_vec[i];
                if (QL > 2) score.z += q[2][i] * k_vec[i];
                if (QL > 3) score.w += q[3][i] * k_vec[i];
                if (QH > 0) score2.x += q[4][i] * k_vec[i];
                if (QH > 1) score2.y += q[5][i] * k_vec[i];
                if (QH > 2) score2.z += q[6][i] * k_vec[i];
                if (QH > 3) score2.w += q[7][i] * k_vec[i];
            }
            score = mtplx_score_sum<StockReduction>(score);
            if (QH > 0) score2 = mtplx_score_sum<StockReduction>(score2);
            float4 new_max = metal::max(max_score, score);
            float4 factor = fast::exp(max_score - new_max);
            float4 exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            float4 factor2 = 1.0f;
            float4 exp_score2 = 0.0f;
            if (QH > 0) {
                float4 new_max2 = metal::max(max_score2, score2);
                factor2 = fast::exp(max_score2 - new_max2);
                exp_score2 = fast::exp(score2 - new_max2);
                max_score2 = new_max2;
                sum_exp2 = sum_exp2 * factor2 + exp_score2;
            }
            for (int i = 0; i < v_per_thread; ++i) {
                const U v = static_cast<U>(v_ptr[i]);
                o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
            }
            k_ptr += (size_t)blocks * D;
            v_ptr += (size_t)blocks * D;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device InT* k_tail = keys
                + (size_t)kv_head_idx * k_head_seq * D
                + (size_t)n0 * D + simd_lid * qk_per_thread;
            const device InT* v_tail = values
                + (size_t)kv_head_idx * v_head_seq * D
                + (size_t)n0 * D + simd_lid * v_per_thread;
            for (int n = n0; n < n_kv; n += blocks) {
                U k_vec[qk_per_thread];
                for (int i = 0; i < qk_per_thread; ++i) {
                    k_vec[i] = static_cast<U>(k_tail[i]);
                }
                float4 score = 0.0f;
                float4 score2 = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score.x += q[0][i] * k_vec[i];
                    if (QL > 1) score.y += q[1][i] * k_vec[i];
                    if (QL > 2) score.z += q[2][i] * k_vec[i];
                    if (QL > 3) score.w += q[3][i] * k_vec[i];
                    if (QH > 0) score2.x += q[4][i] * k_vec[i];
                    if (QH > 1) score2.y += q[5][i] * k_vec[i];
                    if (QH > 2) score2.z += q[6][i] * k_vec[i];
                    if (QH > 3) score2.w += q[7][i] * k_vec[i];
                }
                score = mtplx_score_sum<StockReduction>(score);
                if (QH > 0) score2 = mtplx_score_sum<StockReduction>(score2);
                // Query row j attends to n iff n <= n_kv - QL + j.
                float4 vis;
                vis.x = (n <= n_kv - QL + 0) ? 1.0f : 0.0f;
                vis.y = (QL > 1 && n <= n_kv - QL + 1) ? 1.0f : 0.0f;
                vis.z = (QL > 2 && n <= n_kv - QL + 2) ? 1.0f : 0.0f;
                vis.w = (QL > 3 && n <= n_kv - QL + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
                float4 new_max = metal::max(max_score, score);
                float4 factor = fast::exp(max_score - new_max);
                float4 exp_score = fast::exp(score - new_max) * vis;
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                float4 factor2 = 1.0f;
                float4 exp_score2 = 0.0f;
                if (QH > 0) {
                    float4 vis2;
                    vis2.x = (n <= n_kv - QL + 4) ? 1.0f : 0.0f;
                    vis2.y = (QH > 1 && n <= n_kv - QL + 5) ? 1.0f : 0.0f;
                    vis2.z = (QH > 2 && n <= n_kv - QL + 6) ? 1.0f : 0.0f;
                    vis2.w = (QH > 3 && n <= n_kv - QL + 7) ? 1.0f : 0.0f;
                    score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                    float4 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    const U v = static_cast<U>(v_tail[i]);
                    o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                    if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                    if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                    if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                    if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                    if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                    if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                    if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
                }
                k_tail += (size_t)blocks * D;
                v_tail += (size_t)blocks * D;
            }
        }

        for (int j = 0; j < QL; ++j) {
            const int o_offset = q_head_idx * QL + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                float numerator = o[j][i];
                // Match the stock intermediate rounding when representable.
                // The float storage still preserves large FP16 numerators.
                p[i] = (StockReduction && metal::abs(numerator) <= 65504.0f)
                    ? static_cast<PartT>(static_cast<InT>(numerator))
                    : static_cast<PartT>(numerator);
            }
            if (simd_lid == 0) {
                const float se = (j < 4) ? sum_exp[j] : sum_exp2[j - 4];
                const float ms = (j < 4) ? max_score[j] : max_score2[j - 4];
                sums[o_offset * blocks + block_idx] = se;
                maxs[o_offset * blocks + block_idx] = ms;
            }
        }
    
// END _packed_partials_kernel.source

// MARK: - _grouped_partials_kernel.source

        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int qgroup = threadgroup_position_in_grid.y;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;
        const int q0 = qgroup * 4;
        // NQ_LAST/QGROUPS are template constants: full groups fold nq to a
        // literal 4 and the tail group folds to NQ_LAST, so the dead-lane
        // predicates compile out exactly like the single-bank kernel's QL.
        // NQ_LAST may exceed 4 (mixed grouping, 2026-08-25 v3): the tail
        // group then carries QH2 = NQ_LAST - 4 rows in a small second bank.
        // QH2 <= 2 keeps register state far from the QL8 spill cliff.
        const bool is_tail = qgroup == QGROUPS - 1;
        const int nq = is_tail ? metal::min(NQ_LAST, 4) : 4;
        constexpr int QH2 = (NQ_LAST > 4) ? (NQ_LAST - 4) : 0;
        const int nq2 = is_tail ? QH2 : 0;

        thread U q[4][qk_per_thread];
        thread U o[4][v_per_thread];
        float4 max_score = Limits<U>::finite_min;
        float4 sum_exp = 0.0f;
        thread U q2[QH2 > 0 ? QH2 : 1][qk_per_thread];
        thread U o2[QH2 > 0 ? QH2 : 1][v_per_thread];
        float2 max_score2 = Limits<U>::finite_min;
        float2 sum_exp2 = 0.0f;

        for (int j = 0; j < 4; ++j) {
            const bool live = j < nq;
            const device InT* q_ptr = queries
                + ((size_t)q_head_idx * QL + q0 + (live ? j : 0)) * D
                + simd_lid * qk_per_thread;
            for (int i = 0; i < qk_per_thread; ++i) {
                q[j][i] = live ? static_cast<U>(scale) * static_cast<U>(q_ptr[i]) : U(0);
            }
            for (int i = 0; i < v_per_thread; ++i) {
                o[j][i] = 0.0f;
            }
        }
        if (QH2 > 0) {
            for (int j = 0; j < QH2; ++j) {
                const bool live = j < nq2;
                const device InT* q_ptr = queries
                    + ((size_t)q_head_idx * QL + q0 + 4 + (live ? j : 0)) * D
                    + simd_lid * qk_per_thread;
                for (int i = 0; i < qk_per_thread; ++i) {
                    q2[j][i] = live ? static_cast<U>(scale) * static_cast<U>(q_ptr[i]) : U(0);
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    o2[j][i] = 0.0f;
                }
            }
        }

        const device InT* k_ptr = keys
            + (size_t)kv_head_idx * k_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * qk_per_thread;
        const device InT* v_ptr = values
            + (size_t)kv_head_idx * v_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * v_per_thread;

        // Rows visible to every live row of this group run branch-free;
        // the per-row causal predicate only matters in the last QL rows.
        const int n_full = n_kv - QL + q0;

        for (int n = block_idx; n <= n_full; n += blocks) {
            U k_vec[qk_per_thread];
            for (int i = 0; i < qk_per_thread; ++i) {
                k_vec[i] = static_cast<U>(k_ptr[i]);
            }
            float4 score = 0.0f;
            float2 score2 = 0.0f;
            for (int i = 0; i < qk_per_thread; ++i) {
                score.x += q[0][i] * k_vec[i];
                score.y += q[1][i] * k_vec[i];
                score.z += q[2][i] * k_vec[i];
                score.w += q[3][i] * k_vec[i];
                if (QH2 > 0) score2.x += q2[0][i] * k_vec[i];
                if (QH2 > 1) score2.y += q2[QH2 > 1 ? 1 : 0][i] * k_vec[i];
            }
            for (int off = 16; off > 0; off >>= 1) {
                score += simd_shuffle_xor(score, off);
                if (QH2 > 0) score2 += simd_shuffle_xor(score2, off);
            }
            float4 vis;
            vis.x = (0 < nq) ? 1.0f : 0.0f;
            vis.y = (1 < nq) ? 1.0f : 0.0f;
            vis.z = (2 < nq) ? 1.0f : 0.0f;
            vis.w = (3 < nq) ? 1.0f : 0.0f;
            score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
            float4 new_max = metal::max(max_score, score);
            float4 factor = fast::exp(max_score - new_max);
            float4 exp_score = fast::exp(score - new_max) * vis;
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            float2 factor2 = 1.0f;
            float2 exp_score2 = 0.0f;
            if (QH2 > 0) {
                float2 vis2;
                vis2.x = (0 < nq2) ? 1.0f : 0.0f;
                vis2.y = (1 < nq2) ? 1.0f : 0.0f;
                score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                float2 new_max2 = metal::max(max_score2, score2);
                factor2 = fast::exp(max_score2 - new_max2);
                exp_score2 = fast::exp(score2 - new_max2) * vis2;
                max_score2 = new_max2;
                sum_exp2 = sum_exp2 * factor2 + exp_score2;
            }
            for (int i = 0; i < v_per_thread; ++i) {
                const U v = static_cast<U>(v_ptr[i]);
                o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                if (QH2 > 0) o2[0][i] = o2[0][i] * factor2.x + exp_score2.x * v;
                if (QH2 > 1) o2[QH2 > 1 ? 1 : 0][i]
                    = o2[QH2 > 1 ? 1 : 0][i] * factor2.y + exp_score2.y * v;
            }
            k_ptr += (size_t)blocks * D;
            v_ptr += (size_t)blocks * D;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device InT* k_tail = keys
                + (size_t)kv_head_idx * k_head_seq * D
                + (size_t)n0 * D + simd_lid * qk_per_thread;
            const device InT* v_tail = values
                + (size_t)kv_head_idx * v_head_seq * D
                + (size_t)n0 * D + simd_lid * v_per_thread;
            for (int n = n0; n < n_kv; n += blocks) {
                U k_vec[qk_per_thread];
                for (int i = 0; i < qk_per_thread; ++i) {
                    k_vec[i] = static_cast<U>(k_tail[i]);
                }
                float4 score = 0.0f;
                float2 score2 = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score.x += q[0][i] * k_vec[i];
                    score.y += q[1][i] * k_vec[i];
                    score.z += q[2][i] * k_vec[i];
                    score.w += q[3][i] * k_vec[i];
                    if (QH2 > 0) score2.x += q2[0][i] * k_vec[i];
                    if (QH2 > 1) score2.y += q2[QH2 > 1 ? 1 : 0][i] * k_vec[i];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    score += simd_shuffle_xor(score, off);
                    if (QH2 > 0) score2 += simd_shuffle_xor(score2, off);
                }
                // Row j of this group is global row q0+j: visible iff
                // n <= n_kv - QL + q0 + j (and the row exists).
                float4 vis;
                vis.x = (0 < nq && n <= n_full + 0) ? 1.0f : 0.0f;
                vis.y = (1 < nq && n <= n_full + 1) ? 1.0f : 0.0f;
                vis.z = (2 < nq && n <= n_full + 2) ? 1.0f : 0.0f;
                vis.w = (3 < nq && n <= n_full + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
                float4 new_max = metal::max(max_score, score);
                float4 factor = fast::exp(max_score - new_max);
                float4 exp_score = fast::exp(score - new_max) * vis;
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                float2 factor2 = 1.0f;
                float2 exp_score2 = 0.0f;
                if (QH2 > 0) {
                    // Bank-2 row j is global row q0+4+j.
                    float2 vis2;
                    vis2.x = (0 < nq2 && n <= n_full + 4) ? 1.0f : 0.0f;
                    vis2.y = (1 < nq2 && n <= n_full + 5) ? 1.0f : 0.0f;
                    score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                    float2 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    const U v = static_cast<U>(v_tail[i]);
                    o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                    o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                    o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                    o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                    if (QH2 > 0) o2[0][i] = o2[0][i] * factor2.x + exp_score2.x * v;
                    if (QH2 > 1) o2[QH2 > 1 ? 1 : 0][i]
                        = o2[QH2 > 1 ? 1 : 0][i] * factor2.y + exp_score2.y * v;
                }
                k_tail += (size_t)blocks * D;
                v_tail += (size_t)blocks * D;
            }
        }

        for (int j = 0; j < nq; ++j) {
            const int o_offset = q_head_idx * QL + q0 + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                p[i] = static_cast<PartT>(o[j][i]);
            }
            if (simd_lid == 0) {
                sums[o_offset * blocks + block_idx] = sum_exp[j];
                maxs[o_offset * blocks + block_idx] = max_score[j];
            }
        }
        for (int j = 0; j < nq2; ++j) {
            const int o_offset = q_head_idx * QL + q0 + 4 + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                p[i] = static_cast<PartT>(o2[j][i]);
            }
            if (simd_lid == 0) {
                sums[o_offset * blocks + block_idx] = sum_exp2[j];
                maxs[o_offset * blocks + block_idx] = max_score2[j];
            }
        }
    
// END _grouped_partials_kernel.source
