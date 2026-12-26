// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_residual_router.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Adapted from the **Laguna XS2.1** fused residual-RMSNorm-router design,
// re-expressed as a Python ``mx.fast.metal_kernel`` for Laguna S-2.1, which
// differs from XS2.1:
//
// The donor kernel is a 512-thread / 16-simdgroup / ``n_reads == 4`` threadgroup,
// which is exactly ``512 * 4 == 2048`` — its hidden size.  Its own source comments
// warn that the ``(512 threads, n_reads 4)`` shape is load-bearing for the
// bit-exactness of the FP32 RMS reduction and must not be moved.  At S2.1's 3072
// that identity fails (``512 * 4 == 2048 != 3072``), so a verbatim port would
// either read out of bounds or silently regroup the reduction.
//
// ``router_blocks = 3072 / 128 == 24`` (still divisible by 4, so the donor's 4x
// weight-load unroll stays tail-free — it was 16 at 2048).

// MARK: - _residual_router_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;

        uint row = tg / TILES;
        uint tile = tg - row * TILES;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];
        threadgroup T normalized_row[AXIS];

        size_t row_offset = size_t(row) * size_t(AXIS);
        uint base = lid * N_READS;

        // --- residual add + FP32 RMS statistic (bit-exact vs _add_rmsnorm_exact) ---
        T values[N_READS];
        float acc = 0.0f;
        for (uint i = 0; i < N_READS; ++i) {
            T value = x[row_offset + base + i] + residual[row_offset + base + i];
            values[i] = value;
            float fv = float(value);
            acc += fv * fv;
        }

        acc = simd_sum(acc);
        if (simd_group == 0) {
            local_sums[simd_lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0) {
            local_sums[simd_group] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0) {
            acc = simd_sum(local_sums[simd_lane]);
            if (simd_lane == 0) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / float(AXIS) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = local_inv_mean[0];

        // --- normalize + weight; stage in threadgroup, publish once (tile 0) ---
        for (uint i = 0; i < N_READS; ++i) {
            T normed_v = weight[base + i] *
                static_cast<T>(float(values[i]) * inv);
            normalized_row[base + i] = normed_v;
            if (tile == 0) {
                summed[row_offset + base + i] = values[i];
                normalized[row_offset + base + i] = normed_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- router GEMV: one expert per active simdgroup (rows_per_thread==1) ---
        if (simd_group < ROWS_PER_GROUP) {
            uint expert = tile * ROWS_PER_GROUP + simd_group;
            const device T* w_row = router_weight + size_t(expert) * size_t(AXIS);
            float router_acc = 0.0f;
            uint column = simd_lane * N_READS;
            // 4x unrolled block loads; ROUTER_BLOCKS % 4 == 0 so no tail.
            for (uint block = 0; block < ROUTER_BLOCKS; block += 4) {
                vec<T, 4> rw[4];
                for (uint u = 0; u < 4; ++u) {
                    const device vec<T, 4>* wv =
                        (const device vec<T, 4>*)(w_row + column + u * BLOCK_WIDTH);
                    rw[u] = wv[0];
                }
                for (uint u = 0; u < 4; ++u) {
                    uint col_u = column + u * BLOCK_WIDTH;
                    for (uint i = 0; i < 4; ++i) {
                        router_acc += float(rw[u][i]) *
                            float(normalized_row[col_u + i]);
                    }
                }
                column += 4 * BLOCK_WIDTH;
            }
            for (ushort delta = 16; delta >= 1; delta >>= 1) {
                router_acc += metal::simd_shuffle_down(router_acc, delta);
            }
            if (simd_lane == 0) {
                // Round to T then widen, exactly where the stock gemv rounds.
                float logit = float(static_cast<T>(router_acc));
                router_logits[size_t(row) * size_t(EXPERTS) + size_t(expert)] =
                    logit;
            }
        }
    
// END _residual_router_kernel.source
