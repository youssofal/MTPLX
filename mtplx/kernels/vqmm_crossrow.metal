// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of vqmm_crossrow.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Adapted crossrow ``affine4_g64`` QMV design (see Apple MIT license header
// above) onto an ``mx.fast.metal_kernel`` launch for the qwen4_exp family
// shapes. The technique: small-M quantized matmul is WEIGHT-bandwidth-bound,
// so one packed-weight read is dotted against TWO activation rows (float2
// accumulators) — qmv-class weight traffic per PAIR of rows instead of per
// row. Activations are pre-scaled by 1, 1/16, 1/256, 1/4096 at load so the
// nibble dot runs on masked (unshifted) weights, and the affine bias term
// rides on the raw activation sums.

// MARK: - _SRC

    constexpr int VPT = 16;                 // values per thread
    constexpr int BLOCK = 512;              // 32 lanes * VPT

    const uint tid_in_tg = thread_position_in_threadgroup.x;
    const uint sg = tid_in_tg / 32;
    const uint lane = tid_in_tg % 32;
    const int K = params[0];
    const int N = params[1];

    const int first_m = (int)threadgroup_position_in_grid.x * 2;
    if (first_m >= M) return;
    const int out_row = (int)threadgroup_position_in_grid.y * 8 + (int)sg * 4;
    const int Kb = K / 2;                   // packed bytes per row
    const int Kg = K / 64;                  // scale groups per row
    const bool has_pair = (first_m + 1) < M;

    const device uint8_t* wq8 = (const device uint8_t*)w;
    float2 pres[4];
    for (int r = 0; r < 4; ++r) pres[r] = float2(0.0f);

    for (int k = 0; k < K; k += BLOCK) {
        ushort pk[4][4];
        float sl[4];
        float bl[4];
        for (int r = 0; r < 4; ++r) {
            const int row = out_row + r;
            const device uint16_t* ws =
                (const device uint16_t*)(wq8 + (size_t)row * Kb + (k >> 1) + (int)lane * 8);
            for (int i = 0; i < 4; ++i) pk[r][i] = ws[i];
            const int gi = row * Kg + (k >> 6) + (int)lane / 4;
            sl[r] = (float)scales[gi];
            bl[r] = (float)biases[gi];
        }
        const device T* xm0 = x + (size_t)first_m * K + k + (int)lane * VPT;
        float x0[VPT];
        float x1[VPT];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int i = 0; i < VPT; i += 4) {
            sum0 += (float)xm0[i] + (float)xm0[i + 1] + (float)xm0[i + 2] + (float)xm0[i + 3];
            x0[i] = (float)xm0[i];
            x0[i + 1] = (float)xm0[i + 1] / 16.0f;
            x0[i + 2] = (float)xm0[i + 2] / 256.0f;
            x0[i + 3] = (float)xm0[i + 3] / 4096.0f;
        }
        if (has_pair) {
            const device T* xm1 = xm0 + K;
            for (int i = 0; i < VPT; i += 4) {
                sum1 += (float)xm1[i] + (float)xm1[i + 1] + (float)xm1[i + 2] + (float)xm1[i + 3];
                x1[i] = (float)xm1[i];
                x1[i + 1] = (float)xm1[i + 1] / 16.0f;
                x1[i + 2] = (float)xm1[i + 2] / 256.0f;
                x1[i + 3] = (float)xm1[i + 3] / 4096.0f;
            }
        } else {
            for (int i = 0; i < VPT; ++i) x1[i] = 0.0f;
        }
        for (int r = 0; r < 4; ++r) {
            float2 acc = float2(0.0f);
            for (int i = 0; i < 4; ++i) {
                acc += float2(x0[4 * i],     x1[4 * i])     * (float)(pk[r][i] & 0x000f);
                acc += float2(x0[4 * i + 1], x1[4 * i + 1]) * (float)(pk[r][i] & 0x00f0);
                acc += float2(x0[4 * i + 2], x1[4 * i + 2]) * (float)(pk[r][i] & 0x0f00);
                acc += float2(x0[4 * i + 3], x1[4 * i + 3]) * (float)(pk[r][i] & 0xf000);
            }
            pres[r] += sl[r] * acc + float2(sum0, sum1) * bl[r];
        }
    }

    for (int r = 0; r < 4; ++r) {
        const int row = out_row + r;
        const float red0 = simd_sum(pres[r].x);
        const float red1 = simd_sum(pres[r].y);
        if (lane == 0 && row < N) {
            y[(size_t)first_m * N + row] = (T)red0;
            if (has_pair) y[(size_t)(first_m + 1) * N + row] = (T)red1;
        }
    }

// END _SRC
