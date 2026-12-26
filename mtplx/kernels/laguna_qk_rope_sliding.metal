// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_qk_rope_sliding.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Adapted from the **Laguna XS2.1** fused sliding QK-norm + plain RoPE design,
// re-expressed as a Python ``mx.fast.metal_kernel`` for Laguna S-2.1:
//
// The 30 sliding layers carry PLAIN RoPE: the whole 128-element head rotates
// (``partial_rotary_factor 1.0``), the angle scale is one, and there is NO YaRN
// mscale — mlx-lm builds ``nn.RoPE(dims=128, base=10000)`` for them (see
// ``models/laguna.py`` ``_rope_for`` with ``swa_rope_parameters`` rope_type
// ``default``, theta 10000).  The one S-2.1 shape change is the query head count:
// 72 sliding heads vs the challenge's 64, so the kernel dispatches ``(72 + 8) * 32``
// threads instead of ``(64 + 8) * 32``.

// MARK: - _qk_rope_sliding_kernel.source

        uint head = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;

        const device T* input;
        const device T* weight;
        if (head < QUERY_HEADS) {
            input = raw_queries + head * HEAD_DIM;
            weight = query_weight;
        } else {
            input = raw_keys + (head - QUERY_HEADS) * HEAD_DIM;
            weight = key_weight;
        }

        uint base = lane * 4;
        thread T normalized[4];
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            float value = float(input[base + i]);
            sum += value * value;
        }
        sum = simd_sum(sum);
        float inverse_rms = metal::precise::rsqrt(sum / float(HEAD_DIM) + RMS_EPS);

        for (uint i = 0; i < 4; ++i) {
            normalized[i] =
                weight[base + i] *
                static_cast<T>(float(input[base + i]) * inverse_rms);
        }

        // Full rotary: element `p + 64`, the partner of pair `p`, is 16 lanes
        // away (base == lane*4, ROT_PAIRS == 64).
        thread float paired[4];
        for (uint i = 0; i < 4; ++i) {
            paired[i] = simd_shuffle(float(normalized[i]), lane ^ 16);
        }

        device T* output =
            head < QUERY_HEADS
            ? queries + head * HEAD_DIM
            : keys + (head - QUERY_HEADS) * HEAD_DIM;

        // Every element rotates: lower 16 lanes own all 64 pairs [0, 64) and
        // write both halves of each.
        if (lane < HEAD_DIM / 8u) {
            for (uint i = 0; i < 4; ++i) {
                uint pair = base + i;
                float first = float(normalized[i]);
                float second = paired[i];
                float cosine = angles[pair];
                float sine = angles[pair + ROT_PAIRS];
                output[pair] = static_cast<T>(first * cosine - second * sine);
                output[pair + ROT_PAIRS] =
                    static_cast<T>(first * sine + second * cosine);
            }
        }
    
// END _qk_rope_sliding_kernel.source
