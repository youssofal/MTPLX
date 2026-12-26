// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of deepseek_v4_attn_proj_wide_m3.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _METAL_HEADER

using namespace metal;

constant constexpr int M = 3;
constant constexpr int K = 1024;
constant constexpr int VALUES_PER_THREAD = 8;
constant constexpr int BYTES_PER_PACK = 4;
constant constexpr int BLOCK_SIZE = 256;
constant constexpr int NUM_SIMDGROUPS = 2;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int ROWS_PER_THREADGROUP = 8;

template <typename T>
inline float load_vector4_exact(
    const device T* x, thread float* x_thread) {
  float sum = 0.0f;
  for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1] / 16.0f;
    x_thread[i + 2] = x[i + 2] / 256.0f;
    x_thread[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

inline float qdot4_exact(
    uint packed_weights,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
  const thread uint16_t* ws = (const thread uint16_t*)&packed_weights;
  float accum = 0.0f;
  for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
    accum +=
      (x_thread[4 * i] * float(ws[i] & 0x000f) +
       x_thread[4 * i + 1] * float(ws[i] & 0x00f0) +
       x_thread[4 * i + 2] * float(ws[i] & 0x0f00) +
       x_thread[4 * i + 3] * float(ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}

// END _METAL_HEADER

// MARK: - _affine_q4_wide_m3_kernel.source

constexpr int N = __N__;

uint out_row = threadgroup_position_in_grid.x * ROWS_PER_THREADGROUP
    + simdgroup_index_in_threadgroup * RESULTS_PER_SIMDGROUP;
uint lane = thread_index_in_simdgroup;

thread float x_thread[VALUES_PER_THREAD];
thread float result[M][RESULTS_PER_SIMDGROUP] = {{0.0f}};

for (int k_block = 0; k_block < K; k_block += BLOCK_SIZE) {
  for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
    int n = int(out_row) + row;
    const device uint8_t* row_weights = (const device uint8_t*)w
        + n * (K / 2) + k_block / 2 + lane * BYTES_PER_PACK;
    uint packed_weights = *(const device uint*)row_weights;
    float scale = float(scales[n * (K / 64) + k_block / 64 + lane / 8]);
    float bias = float(biases[n * (K / 64) + k_block / 64 + lane / 8]);
    for (int m = 0; m < M; ++m) {
      const device T* x_ptr = x + m * K + k_block
          + lane * VALUES_PER_THREAD;
      float sum = load_vector4_exact<T>(x_ptr, x_thread);
      result[m][row] += qdot4_exact(
          packed_weights, x_thread, scale, bias, sum);
    }
  }
}

for (int m = 0; m < M; ++m) {
  for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
    float reduced = simd_sum(result[m][row]);
    if (lane == 0) {
      y[m * N + out_row + row] = static_cast<T>(reduced);
    }
  }
}

// END _affine_q4_wide_m3_kernel.source
