// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_gqa_packed_quant.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _quant_partials_kernel.source

        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;
        constexpr int QH = (QL > 4) ? (QL - 4) : 0;
        constexpr int k_bytes_per_thread =
            (KBITS == 8) ? qk_per_thread : (qk_per_thread / 2);
        constexpr int KROW = (KBITS == 8) ? D : (D / 2);
        constexpr size_t k_row =
            (TOKEN_MAJOR == 1) ? ((size_t)HKV * KROW) : (size_t)KROW;
        constexpr size_t s_row =
            (TOKEN_MAJOR == 1) ? (size_t)HKV : (size_t)1;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;

        // Pro-consult #3 register layout (2026-08-25): the query bank is
        // TRANSPOSED — qbank[d] holds element d across query rows 0..3 as a
        // float4, so each K element costs ONE float4 fma covering four rows
        // (the row-scalar layout paid up to 8 scalar FMAs per element).
        // Output accumulators are transposed the same way. No dequantized
        // float arrays are ever materialized: uchar4 components are consumed
        // inline. Rows 4..7 ride second banks that compile out at QL <= 4.
        float4 qbank[qk_per_thread];
        float4 qbank2[qk_per_thread];
        float4 obank[v_per_thread];
        float4 obank2[v_per_thread];
        for (int d = 0; d < qk_per_thread; ++d) {
            const int col = simd_lid * qk_per_thread + d;
            float4 qv = 0.0f;
            float4 qv2 = 0.0f;
            qv.x = static_cast<U>(queries[(q_head_idx * QL + 0) * D + col]);
            if (QL > 1) qv.y = static_cast<U>(queries[(q_head_idx * QL + 1) * D + col]);
            if (QL > 2) qv.z = static_cast<U>(queries[(q_head_idx * QL + 2) * D + col]);
            if (QL > 3) qv.w = static_cast<U>(queries[(q_head_idx * QL + 3) * D + col]);
            if (QH > 0) qv2.x = static_cast<U>(queries[(q_head_idx * QL + 4) * D + col]);
            if (QH > 1) qv2.y = static_cast<U>(queries[(q_head_idx * QL + 5) * D + col]);
            if (QH > 2) qv2.z = static_cast<U>(queries[(q_head_idx * QL + 6) * D + col]);
            if (QH > 3) qv2.w = static_cast<U>(queries[(q_head_idx * QL + 7) * D + col]);
            qbank[d] = static_cast<U>(scale) * qv;
            qbank2[d] = static_cast<U>(scale) * qv2;
            obank[d] = 0.0f;
            obank2[d] = 0.0f;
        }
        float4 max_score = Limits<float>::finite_min;
        float4 sum_exp = 0.0f;
        float4 max_score2 = Limits<float>::finite_min;
        float4 sum_exp2 = 0.0f;

        const size_t k_off0 = (TOKEN_MAJOR == 1)
            ? (size_t)kv_head_idx : (size_t)kv_head_idx * k_head_seq;
        const size_t v_off0 = (TOKEN_MAJOR == 1)
            ? (size_t)kv_head_idx : (size_t)kv_head_idx * v_head_seq;
        const device uint8_t* k_ptr = k_q
            + k_off0 * KROW + (size_t)block_idx * k_row
            + simd_lid * k_bytes_per_thread;
        const device uint8_t* v_ptr = v_q
            + v_off0 * KROW + (size_t)block_idx * k_row
            + simd_lid * k_bytes_per_thread;
        auto ks_ptr = k_scale + k_off0 + (size_t)block_idx * s_row;
        auto vs_ptr = v_scale + v_off0 + (size_t)block_idx * s_row;

        const int n_full = n_kv - QL;

        #define MTPLX_QDOT(SRC, D1, D2)             {                 if constexpr (KBITS == 8) {                     if constexpr (qk_per_thread >= 4) {                         const device uchar4* p4 =                             reinterpret_cast<const device uchar4*>(SRC);                         _Pragma("clang loop unroll(full)")                         for (int w = 0; w < qk_per_thread / 4; ++w) {                             const char4 c = as_type<char4>(p4[w]);                             const int b0 = w * 4;                             D1 = fma(qbank[b0 + 0], (U)c.x, D1);                             D1 = fma(qbank[b0 + 1], (U)c.y, D1);                             D1 = fma(qbank[b0 + 2], (U)c.z, D1);                             D1 = fma(qbank[b0 + 3], (U)c.w, D1);                             if (QH > 0) {                                 D2 = fma(qbank2[b0 + 0], (U)c.x, D2);                                 D2 = fma(qbank2[b0 + 1], (U)c.y, D2);                                 D2 = fma(qbank2[b0 + 2], (U)c.z, D2);                                 D2 = fma(qbank2[b0 + 3], (U)c.w, D2);                             }                         }                     } else {                         const device uchar2* p2 =                             reinterpret_cast<const device uchar2*>(SRC);                         const char2 c = as_type<char2>(p2[0]);                         D1 = fma(qbank[0], (U)c.x, D1);                         D1 = fma(qbank[1], (U)c.y, D1);                         if (QH > 0) {                             D2 = fma(qbank2[0], (U)c.x, D2);                             D2 = fma(qbank2[1], (U)c.y, D2);                         }                     }                 } else {                     if constexpr (k_bytes_per_thread == 4) {                         const uchar4 a =                             reinterpret_cast<const device uchar4*>(SRC)[0];                         D1 = fma(qbank[0], (U)((int)(a.x & 0x0F) - 8), D1);                         D1 = fma(qbank[1], (U)((int)(a.x >> 4) - 8), D1);                         D1 = fma(qbank[2], (U)((int)(a.y & 0x0F) - 8), D1);                         D1 = fma(qbank[3], (U)((int)(a.y >> 4) - 8), D1);                         D1 = fma(qbank[4], (U)((int)(a.z & 0x0F) - 8), D1);                         D1 = fma(qbank[5], (U)((int)(a.z >> 4) - 8), D1);                         D1 = fma(qbank[6], (U)((int)(a.w & 0x0F) - 8), D1);                         D1 = fma(qbank[7], (U)((int)(a.w >> 4) - 8), D1);                         if (QH > 0) {                             D2 = fma(qbank2[0], (U)((int)(a.x & 0x0F) - 8), D2);                             D2 = fma(qbank2[1], (U)((int)(a.x >> 4) - 8), D2);                             D2 = fma(qbank2[2], (U)((int)(a.y & 0x0F) - 8), D2);                             D2 = fma(qbank2[3], (U)((int)(a.y >> 4) - 8), D2);                             D2 = fma(qbank2[4], (U)((int)(a.z & 0x0F) - 8), D2);                             D2 = fma(qbank2[5], (U)((int)(a.z >> 4) - 8), D2);                             D2 = fma(qbank2[6], (U)((int)(a.w & 0x0F) - 8), D2);                             D2 = fma(qbank2[7], (U)((int)(a.w >> 4) - 8), D2);                         }                     } else if constexpr (k_bytes_per_thread == 2) {                         const uchar2 a =                             reinterpret_cast<const device uchar2*>(SRC)[0];                         D1 = fma(qbank[0], (U)((int)(a.x & 0x0F) - 8), D1);                         D1 = fma(qbank[1], (U)((int)(a.x >> 4) - 8), D1);                         D1 = fma(qbank[2], (U)((int)(a.y & 0x0F) - 8), D1);                         D1 = fma(qbank[3], (U)((int)(a.y >> 4) - 8), D1);                         if (QH > 0) {                             D2 = fma(qbank2[0], (U)((int)(a.x & 0x0F) - 8), D2);                             D2 = fma(qbank2[1], (U)((int)(a.x >> 4) - 8), D2);                             D2 = fma(qbank2[2], (U)((int)(a.y & 0x0F) - 8), D2);                             D2 = fma(qbank2[3], (U)((int)(a.y >> 4) - 8), D2);                         }                     } else {                         const uchar a = (SRC)[0];                         D1 = fma(qbank[0], (U)((int)(a & 0x0F) - 8), D1);                         D1 = fma(qbank[1], (U)((int)(a >> 4) - 8), D1);                         if (QH > 0) {                             D2 = fma(qbank2[0], (U)((int)(a & 0x0F) - 8), D2);                             D2 = fma(qbank2[1], (U)((int)(a >> 4) - 8), D2);                         }                     }                 }             }

        #define MTPLX_VUPD(SRC, ES1, ES2, F1, F2)             {                 for (int d = 0; d < v_per_thread; ++d) {                     obank[d] = obank[d] * F1;                     if (QH > 0) obank2[d] = obank2[d] * F2;                 }                 if constexpr (KBITS == 8) {                     if constexpr (v_per_thread >= 4) {                         const device uchar4* p4 =                             reinterpret_cast<const device uchar4*>(SRC);                         _Pragma("clang loop unroll(full)")                         for (int w = 0; w < v_per_thread / 4; ++w) {                             const char4 c = as_type<char4>(p4[w]);                             const int b0 = w * 4;                             obank[b0 + 0] = fma(ES1, (U)c.x, obank[b0 + 0]);                             obank[b0 + 1] = fma(ES1, (U)c.y, obank[b0 + 1]);                             obank[b0 + 2] = fma(ES1, (U)c.z, obank[b0 + 2]);                             obank[b0 + 3] = fma(ES1, (U)c.w, obank[b0 + 3]);                             if (QH > 0) {                                 obank2[b0 + 0] = fma(ES2, (U)c.x, obank2[b0 + 0]);                                 obank2[b0 + 1] = fma(ES2, (U)c.y, obank2[b0 + 1]);                                 obank2[b0 + 2] = fma(ES2, (U)c.z, obank2[b0 + 2]);                                 obank2[b0 + 3] = fma(ES2, (U)c.w, obank2[b0 + 3]);                             }                         }                     } else {                         const device uchar2* p2 =                             reinterpret_cast<const device uchar2*>(SRC);                         const char2 c = as_type<char2>(p2[0]);                         obank[0] = fma(ES1, (U)c.x, obank[0]);                         obank[1] = fma(ES1, (U)c.y, obank[1]);                         if (QH > 0) {                             obank2[0] = fma(ES2, (U)c.x, obank2[0]);                             obank2[1] = fma(ES2, (U)c.y, obank2[1]);                         }                     }                 } else {                     if constexpr (k_bytes_per_thread == 4) {                         const uchar4 a =                             reinterpret_cast<const device uchar4*>(SRC)[0];                         obank[0] = fma(ES1, (U)((int)(a.x & 0x0F) - 8), obank[0]);                         obank[1] = fma(ES1, (U)((int)(a.x >> 4) - 8), obank[1]);                         obank[2] = fma(ES1, (U)((int)(a.y & 0x0F) - 8), obank[2]);                         obank[3] = fma(ES1, (U)((int)(a.y >> 4) - 8), obank[3]);                         obank[4] = fma(ES1, (U)((int)(a.z & 0x0F) - 8), obank[4]);                         obank[5] = fma(ES1, (U)((int)(a.z >> 4) - 8), obank[5]);                         obank[6] = fma(ES1, (U)((int)(a.w & 0x0F) - 8), obank[6]);                         obank[7] = fma(ES1, (U)((int)(a.w >> 4) - 8), obank[7]);                         if (QH > 0) {                             obank2[0] = fma(ES2, (U)((int)(a.x & 0x0F) - 8), obank2[0]);                             obank2[1] = fma(ES2, (U)((int)(a.x >> 4) - 8), obank2[1]);                             obank2[2] = fma(ES2, (U)((int)(a.y & 0x0F) - 8), obank2[2]);                             obank2[3] = fma(ES2, (U)((int)(a.y >> 4) - 8), obank2[3]);                             obank2[4] = fma(ES2, (U)((int)(a.z & 0x0F) - 8), obank2[4]);                             obank2[5] = fma(ES2, (U)((int)(a.z >> 4) - 8), obank2[5]);                             obank2[6] = fma(ES2, (U)((int)(a.w & 0x0F) - 8), obank2[6]);                             obank2[7] = fma(ES2, (U)((int)(a.w >> 4) - 8), obank2[7]);                         }                     } else if constexpr (k_bytes_per_thread == 2) {                         const uchar2 a =                             reinterpret_cast<const device uchar2*>(SRC)[0];                         obank[0] = fma(ES1, (U)((int)(a.x & 0x0F) - 8), obank[0]);                         obank[1] = fma(ES1, (U)((int)(a.x >> 4) - 8), obank[1]);                         obank[2] = fma(ES1, (U)((int)(a.y & 0x0F) - 8), obank[2]);                         obank[3] = fma(ES1, (U)((int)(a.y >> 4) - 8), obank[3]);                         if (QH > 0) {                             obank2[0] = fma(ES2, (U)((int)(a.x & 0x0F) - 8), obank2[0]);                             obank2[1] = fma(ES2, (U)((int)(a.x >> 4) - 8), obank2[1]);                             obank2[2] = fma(ES2, (U)((int)(a.y & 0x0F) - 8), obank2[2]);                             obank2[3] = fma(ES2, (U)((int)(a.y >> 4) - 8), obank2[3]);                         }                     } else {                         const uchar a = (SRC)[0];                         obank[0] = fma(ES1, (U)((int)(a & 0x0F) - 8), obank[0]);                         obank[1] = fma(ES1, (U)((int)(a >> 4) - 8), obank[1]);                         if (QH > 0) {                             obank2[0] = fma(ES2, (U)((int)(a & 0x0F) - 8), obank2[0]);                             obank2[1] = fma(ES2, (U)((int)(a >> 4) - 8), obank2[1]);                         }                     }                 }             }

        for (int n = block_idx; n <= n_full; n += blocks) {
            const U ks = static_cast<U>(*ks_ptr);
            float4 dot1 = 0.0f;
            float4 dot2 = 0.0f;
            MTPLX_QDOT(k_ptr, dot1, dot2)
            float4 score = dot1 * ks;
            float4 score2 = dot2 * ks;
            for (int off = 16; off > 0; off >>= 1) {
                score += simd_shuffle_xor(score, off);
                if (QH > 0) score2 += simd_shuffle_xor(score2, off);
            }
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
            const U vs = static_cast<U>(*vs_ptr);
            const float4 es1 = exp_score * vs;
            const float4 es2v = exp_score2 * vs;
            MTPLX_VUPD(v_ptr, es1, es2v, factor, factor2)
            k_ptr += (size_t)blocks * k_row;
            v_ptr += (size_t)blocks * k_row;
            ks_ptr += (size_t)blocks * s_row;
            vs_ptr += (size_t)blocks * s_row;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device uint8_t* k_tail = k_q
                + k_off0 * KROW + (size_t)n0 * k_row
                + simd_lid * k_bytes_per_thread;
            const device uint8_t* v_tail = v_q
                + v_off0 * KROW + (size_t)n0 * k_row
                + simd_lid * k_bytes_per_thread;
            auto ks_tail = k_scale + k_off0 + (size_t)n0 * s_row;
            auto vs_tail = v_scale + v_off0 + (size_t)n0 * s_row;
            for (int n = n0; n < n_kv; n += blocks) {
                const U ks = static_cast<U>(*ks_tail);
                float4 dot1 = 0.0f;
                float4 dot2 = 0.0f;
                MTPLX_QDOT(k_tail, dot1, dot2)
                float4 score = dot1 * ks;
                float4 score2 = dot2 * ks;
                for (int off = 16; off > 0; off >>= 1) {
                    score += simd_shuffle_xor(score, off);
                    if (QH > 0) score2 += simd_shuffle_xor(score2, off);
                }
                float4 vis;
                vis.x = (n <= n_kv - QL + 0) ? 1.0f : 0.0f;
                vis.y = (QL > 1 && n <= n_kv - QL + 1) ? 1.0f : 0.0f;
                vis.z = (QL > 2 && n <= n_kv - QL + 2) ? 1.0f : 0.0f;
                vis.w = (QL > 3 && n <= n_kv - QL + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<float>::finite_min;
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
                    score2 = score2 * vis2
                        + (1.0f - vis2) * Limits<float>::finite_min;
                    float4 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                const U vs = static_cast<U>(*vs_tail);
                const float4 es1 = exp_score * vs;
                const float4 es2v = exp_score2 * vs;
                MTPLX_VUPD(v_tail, es1, es2v, factor, factor2)
                k_tail += (size_t)blocks * k_row;
                v_tail += (size_t)blocks * k_row;
                ks_tail += (size_t)blocks * s_row;
                vs_tail += (size_t)blocks * s_row;
            }
        }

        for (int j = 0; j < QL; ++j) {
            const int o_offset = q_head_idx * QL + j;
            // PartT, not InT: the numerator is not yet divided by sum_exp
            // (see sdpa_2pass.unnormalized_partials_dtype).
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                const float4 ob = (j < 4) ? obank[i] : obank2[i];
                const float val = (j % 4 == 0) ? ob.x
                    : (j % 4 == 1) ? ob.y : (j % 4 == 2) ? ob.z : ob.w;
                p[i] = static_cast<PartT>(val);
            }
            if (simd_lid == 0) {
                const float se = (j < 4) ? sum_exp[j] : sum_exp2[j - 4];
                const float ms = (j < 4) ? max_score[j] : max_score2[j - 4];
                sums[o_offset * blocks + block_idx] = se;
                maxs[o_offset * blocks + block_idx] = ms;
            }
        }
    
    
// END _quant_partials_kernel.source
