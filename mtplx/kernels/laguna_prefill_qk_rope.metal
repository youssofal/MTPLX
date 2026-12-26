// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_prefill_qk_rope.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _qk_norm_rope_prefill_kernel.source

        uint tg = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        constexpr int TOTAL_HEADS = HQ + HKV;

        uint SEQ = uint(seq_len);
        uint per_b = SEQ * uint(TOTAL_HEADS);
        uint b = tg / per_b;
        uint rem = tg - b * per_b;
        uint t = rem / uint(TOTAL_HEADS);
        uint hg = rem - t * uint(TOTAL_HEADS);
        bool is_q = hg < uint(HQ);
        uint h = is_q ? hg : (hg - uint(HQ));
        uint H_this = is_q ? uint(HQ) : uint(HKV);

        // in  [B, T, H_this*HEAD_DIM] : (b,t,h,:) -> ((b*T + t)*H_this + h)*D
        // out [B, H_this, T, HEAD_DIM]: (b,h,t,:) -> ((b*H_this + h)*T + t)*D
        size_t in_base =
            ((size_t)(b * SEQ + t) * (size_t)H_this + (size_t)h) * (size_t)HEAD_DIM;
        size_t out_base =
            ((size_t)(b * H_this + h) * (size_t)SEQ + (size_t)t) * (size_t)HEAD_DIM;
        const device T* src = (is_q ? q_in : k_in) + in_base;
        const device T* w = is_q ? q_w : k_w;
        device T* dst = (is_q ? q_out : k_out) + out_base;

        // RMS statistic, exactly as MLX's rms_single_row lays it out for a
        // 128-wide axis: 32 lanes x 4 sequential float squares, one simd_sum.
        float acc = 0.0f;
        uint sbase = lane * 4;
        for (int i = 0; i < 4; ++i) {
            float xi = static_cast<float>(src[sbase + i]);
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        float inv = metal::precise::rsqrt(acc / float(HEAD_DIM) + eps);

        // Per-position rope angle: L = base_offset + t, delivered as positions[t]
        // so every row of the sequence rotates by a distinct amount.
        float L = float(positions[t]);

        if (ROT_DIMS == HEAD_DIM) {
            for (uint p = lane; p < uint(HALF_ROT); p += 32u) {
                float inv_freq;
                if (USE_FREQS) {
                    inv_freq = 1.0 / (freqs[p]);
                } else {
                    float d = float(p) / float(HALF_ROT);
                    inv_freq = metal::exp2(-d * BASE_LOG2);
                }
                float theta = L * inv_freq;
                float costheta = metal::fast::cos(theta);
                float sintheta = metal::fast::sin(theta);
                T v1 = w[p] * static_cast<T>(src[p] * inv);
                T v2 = w[p + uint(HALF_ROT)] *
                    static_cast<T>(src[p + uint(HALF_ROT)] * inv);
                if (HAS_MSCALE) {
                    v1 = static_cast<T>(MSCALE_F) * v1;
                    v2 = static_cast<T>(MSCALE_F) * v2;
                }
                float x1 = static_cast<float>(v1);
                float x2 = static_cast<float>(v2);
                dst[p] = static_cast<T>(x1 * costheta - x2 * sintheta);
                dst[p + uint(HALF_ROT)] =
                    static_cast<T>(x1 * sintheta + x2 * costheta);
            }
        } else {
            // Partial rotary: rotate pairs (p, p + HALF_ROT) inside the first
            // ROT_DIMS dims; the tail is normed output with NO mscale and NO
            // rotation, exactly what the stock partial rope produces.
            if (lane < uint(HALF_ROT)) {
                uint p = lane;
                float inv_freq;
                if (USE_FREQS) {
                    inv_freq = 1.0 / (freqs[p]);
                } else {
                    float d = float(p) / float(HALF_ROT);
                    inv_freq = metal::exp2(-d * BASE_LOG2);
                }
                float theta = L * inv_freq;
                float costheta = metal::fast::cos(theta);
                float sintheta = metal::fast::sin(theta);
                T v1 = w[p] * static_cast<T>(src[p] * inv);
                T v2 = w[p + uint(HALF_ROT)] *
                    static_cast<T>(src[p + uint(HALF_ROT)] * inv);
                if (HAS_MSCALE) {
                    v1 = static_cast<T>(MSCALE_F) * v1;
                    v2 = static_cast<T>(MSCALE_F) * v2;
                }
                float x1 = static_cast<float>(v1);
                float x2 = static_cast<float>(v2);
                dst[p] = static_cast<T>(x1 * costheta - x2 * sintheta);
                dst[p + uint(HALF_ROT)] =
                    static_cast<T>(x1 * sintheta + x2 * costheta);
            }
            constexpr int TAIL = HEAD_DIM - ROT_DIMS;
            constexpr int PER_LANE = TAIL / 32;
            for (int i = 0; i < PER_LANE; ++i) {
                uint tt = uint(ROT_DIMS) + lane * uint(PER_LANE) + uint(i);
                dst[tt] = w[tt] * static_cast<T>(src[tt] * inv);
            }
        }
    
// END _qk_norm_rope_prefill_kernel.source
