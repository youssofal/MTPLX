// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_prefill_prework.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _SOURCE

    // One simdgroup per (row, head).
    // For HEAD_DIM >= 96, each lane owns chunks of 4 channels strided by 128,
    // matching MLX's row_reduce_simple (N_READS=4, 32 lanes -> stride 128).
    // For HEAD_DIM <= 64, each lane owns HEAD_DIM/32 channels and reduces via
    // simd_shuffle in ascending channel order, matching MLX's row_reduce_small.
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint head_base = head * uint(HEAD_DIM);
    const size_t qkv_row_stride = size_t(qkv_strides[0]);
    const size_t qkv_col_stride = size_t(qkv_strides[1]);
    const int state_rows = KERNEL_SIZE - 1;

    if constexpr (HEAD_DIM <= 64) {
        constexpr uint ELEMS_PER_LANE = uint(HEAD_DIM) / 32u;
        const uint local0 = lane * ELEMS_PER_LANE;
        const uint c0 = head_base + local0;
        float vals[ELEMS_PER_LANE];
        for (uint j = 0u; j < ELEMS_PER_LANE; ++j) {
            const uint c = c0 + j;
            float acc = 0.0f;
            for (int t = 0; t < KERNEL_SIZE; ++t) {
                const int src = int(row) + t - state_rows;
                const float x = (src < 0)
                    ? float(conv_state[size_t(src + state_rows) * size_t(CONV_DIM) + c])
                    : float(qkv[size_t(src) * qkv_row_stride + size_t(c) * qkv_col_stride]);
                acc += x * float(conv_w[size_t(c) * size_t(KERNEL_SIZE) + t]);
            }
            const T conv = T(acc);
            vals[j] = float(silu_table[as_type<ushort>(conv)]);
        }

        if (head >= uint(QK_HEADS)) {
            device T* dst = v_out + size_t(row) * size_t(VAL_DIM) + (c0 - uint(2 * KEY_DIM));
            for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = T(vals[j]);
            return;
        }
        float sq[ELEMS_PER_LANE];
        for (uint j = 0u; j < ELEMS_PER_LANE; ++j) sq[j] = vals[j] * vals[j];
        float total = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            for (uint j = 0u; j < ELEMS_PER_LANE; ++j) {
                total += simd_shuffle(sq[j], ushort(l));
            }
        }
        const float inv = metal::precise::rsqrt(total + 1e-6f);
        if (head < uint(QK_HEADS) / 2u) {
            const T scale = T(inv_scale);
            device T* dst = q_out + size_t(row) * size_t(KEY_DIM) + c0;
            for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = scale * T(vals[j] * inv);
        } else {
            device T* dst = k_out + size_t(row) * size_t(KEY_DIM) + (c0 - uint(KEY_DIM));
            for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = T(vals[j] * inv);
        }
    } else {
        constexpr uint CHUNKS = (uint(HEAD_DIM) + 127u) / 128u;
        float vals[CHUNKS * 4u];
        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            const uint local0 = ch * 128u + lane * 4u;
            if (local0 < uint(HEAD_DIM)) {
                const uint c0 = head_base + local0;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = c0 + j;
                    float acc = 0.0f;
                    for (int t = 0; t < KERNEL_SIZE; ++t) {
                        const int src = int(row) + t - state_rows;
                        const float x = (src < 0)
                            ? float(conv_state[size_t(src + state_rows) * size_t(CONV_DIM) + c])
                            : float(qkv[size_t(src) * qkv_row_stride + size_t(c) * qkv_col_stride]);
                        acc += x * float(conv_w[size_t(c) * size_t(KERNEL_SIZE) + t]);
                    }
                    const T conv = T(acc);
                    vals[ch * 4u + j] = float(silu_table[as_type<ushort>(conv)]);
                }
            }
        }

        if (head >= uint(QK_HEADS)) {
            for (uint ch = 0u; ch < CHUNKS; ++ch) {
                const uint local0 = ch * 128u + lane * 4u;
                if (local0 < uint(HEAD_DIM)) {
                    const uint c0 = head_base + local0;
                    device T* dst = v_out + size_t(row) * size_t(VAL_DIM) + (c0 - uint(2 * KEY_DIM));
                    for (uint j = 0u; j < 4u; ++j) dst[j] = T(vals[ch * 4u + j]);
                }
            }
            return;
        }
        float part = 0.0f;
        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            const uint local0 = ch * 128u + lane * 4u;
            if (local0 < uint(HEAD_DIM)) {
                for (uint j = 0u; j < 4u; ++j) {
                    const float sq = vals[ch * 4u + j] * vals[ch * 4u + j];
                    part = sq + part;
                }
            }
        }
        const float total = simd_sum(part);
        const float inv = metal::precise::rsqrt(total + 1e-6f);
        if (head < uint(QK_HEADS) / 2u) {
            const T scale = T(inv_scale);
            for (uint ch = 0u; ch < CHUNKS; ++ch) {
                const uint local0 = ch * 128u + lane * 4u;
                if (local0 < uint(HEAD_DIM)) {
                    const uint c0 = head_base + local0;
                    device T* dst = q_out + size_t(row) * size_t(KEY_DIM) + c0;
                    for (uint j = 0u; j < 4u; ++j) dst[j] = scale * T(vals[ch * 4u + j] * inv);
                }
            }
        } else {
            for (uint ch = 0u; ch < CHUNKS; ++ch) {
                const uint local0 = ch * 128u + lane * 4u;
                if (local0 < uint(HEAD_DIM)) {
                    const uint c0 = head_base + local0;
                    device T* dst = k_out + size_t(row) * size_t(KEY_DIM) + (c0 - uint(KEY_DIM));
                    for (uint j = 0u; j < 4u; ++j) dst[j] = T(vals[ch * 4u + j] * inv);
                }
            }
        }
    }

// END _SOURCE
