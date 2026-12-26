// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_qkvg_fused.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Adapted from the **Laguna XS2.1** fused QKV-gate projection design,
// re-expressed as a Python ``mx.fast.metal_kernel`` for Laguna S-2.1, which
// differs from XS2.1:
//
// * The RMSNorm half is the repo's established single-pass 3072 topology
//   (``768`` threads, ``N_READS == 4`` -> ``24`` simdgroups, the same shape
//   ``laguna_residual_router`` widened the XS2.1 512-thread donor to).  Each tile
//   recomputes it from ``residual`` into ``normalized_row`` — cheap relative to
//   the projection reads and it avoids a cross-threadgroup barrier — so the
//   normalised value equals ``mx.fast.rms_norm(hidden, w, eps)`` (verified
//   bit-exact on CPU: ``rms_norm`` and the ``float(raw*inv)`` cast agree).
//
// Single-pass 3072 norm: 768 threads == 24 simdgroups, the repo's exact-fit
// reduction topology (identical to laguna_residual_router's widened donor).
// 768
// 24

// MARK: - _qkvg_kernel.source

        uint tile = threadgroup_position_in_grid.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;

        threadgroup float local_sums[SIMD_SIZE];
        threadgroup float local_inv_mean[1];
        threadgroup T normalized_row[HIDDEN];

        // --- input RMSNorm (virtual 24 simdgroups x N_READS == 4; class-A exact at 16 or 24 simdgroups) ---
        T raw[NORM_PASSES][N_READS];
        if (simd_group == 0) {
            local_sums[simd_lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < NORM_PASSES; ++p) {
            uint v_sg = simd_group + p * NORM_SIMDS;
            if (v_sg < VIRT_SIMDS) {
                uint norm_base = (v_sg * SIMD_SIZE + simd_lane) * N_READS;
                float acc = 0.0f;
                for (uint i = 0; i < N_READS; ++i) {
                    T v = residual[norm_base + i];
                    raw[p][i] = v;
                    float fv = float(v);
                    acc += fv * fv;
                }
                acc = simd_sum(acc);
                if (simd_lane == 0) {
                    local_sums[v_sg] = acc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0) {
            float a = simd_sum(local_sums[simd_lane]);
            if (simd_lane == 0) {
                local_inv_mean[0] =
                    metal::precise::rsqrt(a / float(HIDDEN) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = local_inv_mean[0];
        for (uint p = 0; p < NORM_PASSES; ++p) {
            uint v_sg = simd_group + p * NORM_SIMDS;
            if (v_sg < VIRT_SIMDS) {
                uint norm_base = (v_sg * SIMD_SIZE + simd_lane) * N_READS;
                for (uint i = 0; i < N_READS; ++i) {
                    normalized_row[norm_base + i] =
                        norm_weight[norm_base + i] *
                        static_cast<T>(float(raw[p][i]) * inv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- projections: each simdgroup owns ROWS_PER_THREAD output rows;
        //     lane `l` walks strided columns {l, l+32, ...} of the 3072 row. ---
        uint block = tile * ROWS_PER_TILE + simd_group * ROWS_PER_THREAD;
        for (uint r = 0; r < ROWS_PER_THREAD; ++r) {
            uint g_out = block + r;
            if (g_out >= TOTAL_ROWS) {
                break;
            }

            const device uint32_t* codes;
            const device T* scales;
            const device T* biases;
            device T* out;
            uint local_row;
            if (g_out < QUERY_ROWS) {
                codes = q_codes; scales = q_scales; biases = q_biases;
                out = queries; local_row = g_out;
            } else if (g_out < QUERY_ROWS + KV_ROWS) {
                codes = k_codes; scales = k_scales; biases = k_biases;
                out = keys; local_row = g_out - QUERY_ROWS;
            } else if (g_out < QUERY_ROWS + 2 * KV_ROWS) {
                codes = v_codes; scales = v_scales; biases = v_biases;
                out = values; local_row = g_out - QUERY_ROWS - KV_ROWS;
            } else {
                codes = g_codes; scales = g_scales; biases = g_biases;
                out = gate_logits;
                local_row = g_out - QUERY_ROWS - 2 * KV_ROWS;
            }

            uint row_word_base = local_row * WORDS_PER_ROW;
            uint row_group_base = local_row * N_GROUPS;
            float dot = 0.0f;
            for (uint k = 0; k < COLS_PER_LANE; ++k) {
                uint c = simd_lane + k * SIMD_SIZE;
                // Contiguous LSB-first affine unpack (bits in {5, 8}).  A value
                // straddles two words only mid-row; the row is exactly
                // WORDS_PER_ROW words (HIDDEN*BITS a multiple of 32), so the
                // last value never straddles and word+1 stays in-row.
                uint bit_off = c * BITS;
                uint word = bit_off >> 5;
                uint shift = bit_off & 31u;
                uint lo = codes[row_word_base + word] >> shift;
                uint hi = (shift + BITS > 32u)
                    ? (codes[row_word_base + word + 1] << (32u - shift))
                    : 0u;
                uint code = (lo | hi) & CODE_MASK;
                uint grp = c / GROUP_SIZE;
                float scale = float(scales[row_group_base + grp]);
                float bias = float(biases[row_group_base + grp]);
                float w = float(code) * scale + bias;
                dot += w * float(normalized_row[c]);
            }
            for (ushort delta = 16; delta >= 1; delta >>= 1) {
                dot += metal::simd_shuffle_down(dot, delta);
            }
            if (simd_lane == 0) {
                out[local_row] = static_cast<T>(dot);
            }
        }
    
// END _qkvg_kernel.source
