// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of verify_qmv.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _multi3_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int NUM_SIMDGROUPS = 2;
        constant constexpr int BN = RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

        template <typename T>
        inline float load_vector4_exact(const device T* x, thread float* x_thread) {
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
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
            uint16_t packed = ws[i];
            accum +=
              x_thread[4 * i] * float(packed & 0x000f) +
              x_thread[4 * i + 1] * float(packed & 0x00f0) +
              x_thread[4 * i + 2] * float(packed & 0x0f00) +
              x_thread[4 * i + 3] * float(packed & 0xf000);
          }
          return scale * accum + sum * bias;
        }
    
// END _multi3_qmv4_kernel.header

// MARK: - _multi3_qmv4_kernel.source

        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* ws_base =
          (const device uint8_t*)w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* scales_base =
          scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* biases_base =
          biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device T* x0_base = x + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x1_base = x + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x2_base = x + 2 * K + int(simd_lid) * VALUES_PER_THREAD;

        float result0[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result1[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result2[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x0_thread[VALUES_PER_THREAD];
        float x1_thread[VALUES_PER_THREAD];
        float x2_thread[VALUES_PER_THREAD];

        const device uint8_t* ws = ws_base;
        const device T* sc = scales_base;
        const device T* bs = biases_base;
        const device T* x0 = x0_base;
        const device T* x1 = x1_base;
        const device T* x2 = x2_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum0 = load_vector4_exact<T>(x0, x0_thread);
          float sum1 = load_vector4_exact<T>(x1, x1_thread);
          float sum2 = load_vector4_exact<T>(x2, x2_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              const device T* sl = sc + row * in_vec_size_g;
              const device T* bl = bs + row * in_vec_size_g;
              float s = float(sl[0]);
              float b = float(bl[0]);
              result0[row] += qdot4_exact(wl, x0_thread, s, b, sum0);
              result1[row] += qdot4_exact(wl, x1_thread, s, b, sum1);
              result2[row] += qdot4_exact(wl, x2_thread, s, b, sum2);
            }
          }

          ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x0 += BLOCK_SIZE;
          x1 += BLOCK_SIZE;
          x2 += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float r0 = simd_sum(result0[row]);
            float r1 = simd_sum(result1[row]);
            float r2 = simd_sum(result2[row]);
            if (simd_lid == 0) {
              y[n] = T(r0);
              y[N + n] = T(r1);
              y[2 * N + n] = T(r2);
            }
          }
        }
    
// END _multi3_qmv4_kernel.source

// MARK: - _smalln_pair_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;

        template <typename T>
        inline float load_vector4_exact(const device T* x, thread float* x_thread) {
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
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
            uint16_t packed = ws[i];
            accum +=
              x_thread[4 * i] * float(packed & 0x000f) +
              x_thread[4 * i + 1] * float(packed & 0x00f0) +
              x_thread[4 * i + 2] * float(packed & 0x0f00) +
              x_thread[4 * i + 3] * float(packed & 0xf000);
          }
          return scale * accum + sum * bias;
        }
    
// END _smalln_pair_qmv4_kernel.header

// MARK: - _smalln_pair_qmv4_kernel.source

        uint out_index = threadgroup_position_in_grid.y;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        bool use_right = int(out_index) >= N;
        int n = int(out_index) - (use_right ? N : 0);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* w_base =
          (const device uint8_t*)(use_right ? w_right : w_left)
          + n * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* scales_base =
          (use_right ? scales_right : scales_left)
          + n * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* biases_base =
          (use_right ? biases_right : biases_left)
          + n * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device T* x0 = x + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x1 = x + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x2 = x + 2 * K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x3 = x + 3 * K + int(simd_lid) * VALUES_PER_THREAD;

        float result0 = 0.0f;
        float result1 = 0.0f;
        float result2 = 0.0f;
        float result3 = 0.0f;
        float x0_thread[VALUES_PER_THREAD];
        float x1_thread[VALUES_PER_THREAD];
        float x2_thread[VALUES_PER_THREAD];
        float x3_thread[VALUES_PER_THREAD];

        const device uint8_t* w = w_base;
        const device T* sc = scales_base;
        const device T* bs = biases_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum0 = load_vector4_exact<T>(x0, x0_thread);
          float sum1 = load_vector4_exact<T>(x1, x1_thread);
          float sum2 = load_vector4_exact<T>(x2, x2_thread);
          float sum3 = load_vector4_exact<T>(x3, x3_thread);
          float scale = float(sc[0]);
          float bias = float(bs[0]);
          result0 += qdot4_exact(w, x0_thread, scale, bias, sum0);
          result1 += qdot4_exact(w, x1_thread, scale, bias, sum1);
          result2 += qdot4_exact(w, x2_thread, scale, bias, sum2);
          result3 += qdot4_exact(w, x3_thread, scale, bias, sum3);

          w += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x0 += BLOCK_SIZE;
          x1 += BLOCK_SIZE;
          x2 += BLOCK_SIZE;
          x3 += BLOCK_SIZE;
        }

        device T* y = use_right ? y_right : y_left;
        float reduced0 = simd_sum(result0);
        float reduced1 = simd_sum(result1);
        float reduced2 = simd_sum(result2);
        float reduced3 = simd_sum(result3);
        if (simd_lid == 0) {
          y[n] = T(reduced0);
          y[N + n] = T(reduced1);
          y[2 * N + n] = T(reduced2);
          y[3 * N + n] = T(reduced3);
        }
    
// END _smalln_pair_qmv4_kernel.source

// MARK: - _multi3_dual_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int NUM_SIMDGROUPS = 2;
        constant constexpr int BN = RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

        template <typename T>
        inline float load_vector4_exact(const device T* x, thread float* x_thread) {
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
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
            uint16_t packed = ws[i];
            accum +=
              x_thread[4 * i] * float(packed & 0x000f) +
              x_thread[4 * i + 1] * float(packed & 0x00f0) +
              x_thread[4 * i + 2] * float(packed & 0x0f00) +
              x_thread[4 * i + 3] * float(packed & 0xf000);
          }
          return scale * accum + sum * bias;
        }
    
// END _multi3_dual_qmv4_kernel.header

// MARK: - _multi3_dual_qmv4_kernel.source

        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* wg_base =
          (const device uint8_t*)w_gate + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* sg_base =
          scales_gate + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* bg_base =
          biases_gate + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device uint8_t* wu_base =
          (const device uint8_t*)w_up + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* su_base =
          scales_up + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* bu_base =
          biases_up + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device T* x0_base = x + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x1_base = x + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x2_base = x + 2 * K + int(simd_lid) * VALUES_PER_THREAD;

        float gate0[RESULTS_PER_SIMDGROUP] = {0.0f};
        float gate1[RESULTS_PER_SIMDGROUP] = {0.0f};
        float gate2[RESULTS_PER_SIMDGROUP] = {0.0f};
        float up0[RESULTS_PER_SIMDGROUP] = {0.0f};
        float up1[RESULTS_PER_SIMDGROUP] = {0.0f};
        float up2[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x0_thread[VALUES_PER_THREAD];
        float x1_thread[VALUES_PER_THREAD];
        float x2_thread[VALUES_PER_THREAD];

        const device uint8_t* wg = wg_base;
        const device T* sg = sg_base;
        const device T* bg = bg_base;
        const device uint8_t* wu = wu_base;
        const device T* su = su_base;
        const device T* bu = bu_base;
        const device T* x0 = x0_base;
        const device T* x1 = x1_base;
        const device T* x2 = x2_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum0 = load_vector4_exact<T>(x0, x0_thread);
          float sum1 = load_vector4_exact<T>(x1, x1_thread);
          float sum2 = load_vector4_exact<T>(x2, x2_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wgl = wg + row * in_vec_size_w;
              const device T* sgl = sg + row * in_vec_size_g;
              const device T* bgl = bg + row * in_vec_size_g;
              float gs = float(sgl[0]);
              float gb = float(bgl[0]);
              gate0[row] += qdot4_exact(wgl, x0_thread, gs, gb, sum0);
              gate1[row] += qdot4_exact(wgl, x1_thread, gs, gb, sum1);
              gate2[row] += qdot4_exact(wgl, x2_thread, gs, gb, sum2);

              const device uint8_t* wul = wu + row * in_vec_size_w;
              const device T* sul = su + row * in_vec_size_g;
              const device T* bul = bu + row * in_vec_size_g;
              float us = float(sul[0]);
              float ub = float(bul[0]);
              up0[row] += qdot4_exact(wul, x0_thread, us, ub, sum0);
              up1[row] += qdot4_exact(wul, x1_thread, us, ub, sum1);
              up2[row] += qdot4_exact(wul, x2_thread, us, ub, sum2);
            }
          }

          wg += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sg += BLOCK_SIZE / GS;
          bg += BLOCK_SIZE / GS;
          wu += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          su += BLOCK_SIZE / GS;
          bu += BLOCK_SIZE / GS;
          x0 += BLOCK_SIZE;
          x1 += BLOCK_SIZE;
          x2 += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float g0 = simd_sum(gate0[row]);
            float g1 = simd_sum(gate1[row]);
            float g2 = simd_sum(gate2[row]);
            float u0 = simd_sum(up0[row]);
            float u1 = simd_sum(up1[row]);
            float u2 = simd_sum(up2[row]);
            if (simd_lid == 0) {
              y_gate[n] = T(g0);
              y_gate[N + n] = T(g1);
              y_gate[2 * N + n] = T(g2);
              y_up[n] = T(u0);
              y_up[N + n] = T(u1);
              y_up[2 * N + n] = T(u2);
            }
          }
        }
    
// END _multi3_dual_qmv4_kernel.source

// MARK: - _multi3_parallel_dual_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int SIMDGROUPS_PER_PROJECTION = 2;
        constant constexpr int BN = RESULTS_PER_SIMDGROUP * SIMDGROUPS_PER_PROJECTION;

        template <typename T>
        inline float load_vector4_exact(const device T* x, thread float* x_thread) {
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
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
            uint16_t packed = ws[i];
            accum +=
              x_thread[4 * i] * float(packed & 0x000f) +
              x_thread[4 * i + 1] * float(packed & 0x00f0) +
              x_thread[4 * i + 2] * float(packed & 0x0f00) +
              x_thread[4 * i + 3] * float(packed & 0xf000);
          }
          return scale * accum + sum * bias;
        }
    
// END _multi3_parallel_dual_qmv4_kernel.header

// MARK: - _multi3_parallel_dual_qmv4_kernel.source

        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        bool is_up = simd_gid >= SIMDGROUPS_PER_PROJECTION;
        uint local_gid = simd_gid - (is_up ? SIMDGROUPS_PER_PROJECTION : 0);

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(local_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* w_base =
          (const device uint8_t*)(is_up ? w_up : w_gate)
          + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* scales_base =
          (is_up ? scales_up : scales_gate)
          + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* biases_base =
          (is_up ? biases_up : biases_gate)
          + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device T* x0_base = x + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x1_base = x + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* x2_base = x + 2 * K + int(simd_lid) * VALUES_PER_THREAD;

        float result0[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result1[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result2[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x0_thread[VALUES_PER_THREAD];
        float x1_thread[VALUES_PER_THREAD];
        float x2_thread[VALUES_PER_THREAD];

        const device uint8_t* w = w_base;
        const device T* sc = scales_base;
        const device T* bs = biases_base;
        const device T* x0 = x0_base;
        const device T* x1 = x1_base;
        const device T* x2 = x2_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum0 = load_vector4_exact<T>(x0, x0_thread);
          float sum1 = load_vector4_exact<T>(x1, x1_thread);
          float sum2 = load_vector4_exact<T>(x2, x2_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wl = w + row * in_vec_size_w;
              const device T* sl = sc + row * in_vec_size_g;
              const device T* bl = bs + row * in_vec_size_g;
              float s = float(sl[0]);
              float b = float(bl[0]);
              result0[row] += qdot4_exact(wl, x0_thread, s, b, sum0);
              result1[row] += qdot4_exact(wl, x1_thread, s, b, sum1);
              result2[row] += qdot4_exact(wl, x2_thread, s, b, sum2);
            }
          }

          w += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x0 += BLOCK_SIZE;
          x1 += BLOCK_SIZE;
          x2 += BLOCK_SIZE;
        }

        device T* y = is_up ? y_up : y_gate;
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float r0 = simd_sum(result0[row]);
            float r1 = simd_sum(result1[row]);
            float r2 = simd_sum(result2[row]);
            if (simd_lid == 0) {
              y[n] = T(r0);
              y[N + n] = T(r1);
              y[2 * N + n] = T(r2);
            }
          }
        }
    
// END _multi3_parallel_dual_qmv4_kernel.source

// MARK: - _multi3_swiglu_down_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int NUM_SIMDGROUPS = 2;
        constant constexpr int BN = RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

        template <typename T>
        inline T sigmoid_mlx_exact(T x) {
          auto y = 1 / (1 + metal::exp(metal::abs(x)));
          return (x < T(0)) ? y : 1 - y;
        }

        template <typename T>
        inline T swiglu_mlx_exact(T gate, T up) {
          T silu = gate * sigmoid_mlx_exact<T>(gate);
          return T(silu * up);
        }

        template <typename T>
        inline float load_swiglu_vector4_exact(
            const device T* gate,
            const device T* up,
            thread float* x_thread) {
          float sum = 0.0f;
          for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
            T x0 = swiglu_mlx_exact<T>(gate[i], up[i]);
            T x1 = swiglu_mlx_exact<T>(gate[i + 1], up[i + 1]);
            T x2 = swiglu_mlx_exact<T>(gate[i + 2], up[i + 2]);
            T x3 = swiglu_mlx_exact<T>(gate[i + 3], up[i + 3]);
            sum += x0 + x1 + x2 + x3;
            x_thread[i] = x0;
            x_thread[i + 1] = x1 / 16.0f;
            x_thread[i + 2] = x2 / 256.0f;
            x_thread[i + 3] = x3 / 4096.0f;
          }
          return sum;
        }

        inline float qdot4_exact(
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); ++i) {
            uint16_t packed = ws[i];
            accum +=
              x_thread[4 * i] * float(packed & 0x000f) +
              x_thread[4 * i + 1] * float(packed & 0x00f0) +
              x_thread[4 * i + 2] * float(packed & 0x0f00) +
              x_thread[4 * i + 3] * float(packed & 0xf000);
          }
          return scale * accum + sum * bias;
        }
    
// END _multi3_swiglu_down_qmv4_kernel.header

// MARK: - _multi3_swiglu_down_qmv4_kernel.source

        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* ws_base =
          (const device uint8_t*)w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* scales_base =
          scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* biases_base =
          biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

        const device T* gate0_base = gate + int(simd_lid) * VALUES_PER_THREAD;
        const device T* gate1_base = gate + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* gate2_base = gate + 2 * K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* up0_base = up + int(simd_lid) * VALUES_PER_THREAD;
        const device T* up1_base = up + K + int(simd_lid) * VALUES_PER_THREAD;
        const device T* up2_base = up + 2 * K + int(simd_lid) * VALUES_PER_THREAD;

        float result0[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result1[RESULTS_PER_SIMDGROUP] = {0.0f};
        float result2[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x0_thread[VALUES_PER_THREAD];
        float x1_thread[VALUES_PER_THREAD];
        float x2_thread[VALUES_PER_THREAD];

        const device uint8_t* ws = ws_base;
        const device T* sc = scales_base;
        const device T* bs = biases_base;
        const device T* gate0 = gate0_base;
        const device T* gate1 = gate1_base;
        const device T* gate2 = gate2_base;
        const device T* up0 = up0_base;
        const device T* up1 = up1_base;
        const device T* up2 = up2_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum0 = load_swiglu_vector4_exact<T>(gate0, up0, x0_thread);
          float sum1 = load_swiglu_vector4_exact<T>(gate1, up1, x1_thread);
          float sum2 = load_swiglu_vector4_exact<T>(gate2, up2, x2_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              const device T* sl = sc + row * in_vec_size_g;
              const device T* bl = bs + row * in_vec_size_g;
              float s = float(sl[0]);
              float b = float(bl[0]);
              result0[row] += qdot4_exact(wl, x0_thread, s, b, sum0);
              result1[row] += qdot4_exact(wl, x1_thread, s, b, sum1);
              result2[row] += qdot4_exact(wl, x2_thread, s, b, sum2);
            }
          }

          ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          gate0 += BLOCK_SIZE;
          gate1 += BLOCK_SIZE;
          gate2 += BLOCK_SIZE;
          up0 += BLOCK_SIZE;
          up1 += BLOCK_SIZE;
          up2 += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float r0 = simd_sum(result0[row]);
            float r1 = simd_sum(result1[row]);
            float r2 = simd_sum(result2[row]);
            if (simd_lid == 0) {
              y[n] = T(r0);
              y[N + n] = T(r1);
              y[2 * N + n] = T(r2);
            }
          }
        }
    
// END _multi3_swiglu_down_qmv4_kernel.source

// MARK: - _stocklike_qmv4_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int NUM_SIMDGROUPS = 2;

        template <typename T>
        inline float load_vector4_exact(const device T* x, thread float* x_thread) {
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
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          const device uint16_t* ws = (const device uint16_t*)w;
          float accum = 0.0f;
          for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
            accum +=
              (x_thread[4 * i] * (ws[i] & 0x000f) +
               x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
               x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
               x_thread[4 * i + 3] * (ws[i] & 0xf000));
          }
          return scale * accum + sum * bias;
        }
    
// END _stocklike_qmv4_kernel.header

// MARK: - _stocklike_qmv4_kernel.source

        uint m_idx = threadgroup_position_in_grid.x;
        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

        int out_row = int(n_tile) * (NUM_SIMDGROUPS * RESULTS_PER_SIMDGROUP)
          + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* ws =
          (const device uint8_t*)w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* sc =
          scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* bs =
          biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* x_row = x + int(m_idx) * K + int(simd_lid) * VALUES_PER_THREAD;

        float result[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x_thread[VALUES_PER_THREAD];

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum = load_vector4_exact<T>(x_row, x_thread);
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
            const device uint8_t* wl = ws + row * in_vec_size_w;
            const device T* sl = sc + row * in_vec_size_g;
            const device T* bl = bs + row * in_vec_size_g;
            result[row] += qdot4_exact(wl, x_thread, float(sl[0]), float(bl[0]), sum);
          }
          ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x_row += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          int n = out_row + row;
          if (n < N) {
            float reduced = simd_sum(result[row]);
            if (simd_lid == 0) {
              y[int(m_idx) * N + n] = T(reduced);
            }
          }
        }
    
// END _stocklike_qmv4_kernel.source

// MARK: - _stocklike_qmv8_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = 8;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int NUM_SIMDGROUPS = 2;

        template <typename T>
        inline float load_vector8_exact(const device T* x, thread float* x_thread) {
          float sum = 0.0f;
          for (int i = 0; i < VALUES_PER_THREAD; ++i) {
            float xi = float(x[i]);
            sum += xi;
            x_thread[i] = xi;
          }
          return sum;
        }

        inline float qdot8_exact(
            const device uint8_t* w,
            const thread float* x_thread,
            float scale,
            float bias,
            float sum) {
          float accum = 0.0f;
          for (int i = 0; i < VALUES_PER_THREAD; ++i) {
            accum += x_thread[i] * float(w[i]);
          }
          return scale * accum + sum * bias;
        }
    
// END _stocklike_qmv8_kernel.header

// MARK: - _stocklike_qmv8_kernel.source

        uint m_idx = threadgroup_position_in_grid.x;
        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

        int out_row = int(n_tile) * (NUM_SIMDGROUPS * RESULTS_PER_SIMDGROUP)
          + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / 4;
        int in_vec_size_g = K / GS;

        const device uint8_t* ws =
          (const device uint8_t*)w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* sc =
          scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* bs =
          biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* x_row = x + int(m_idx) * K + int(simd_lid) * VALUES_PER_THREAD;

        float result[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x_thread[VALUES_PER_THREAD];

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float sum = load_vector8_exact<T>(x_row, x_thread);
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              const device T* sl = sc + row * in_vec_size_g;
              const device T* bl = bs + row * in_vec_size_g;
              result[row] += qdot8_exact(
                wl, x_thread, float(sl[0]), float(bl[0]), sum
              );
            }
          }
          ws += BLOCK_SIZE * BYTES_PER_PACK / 4;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x_row += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float reduced = simd_sum(result[row]);
            if (simd_lid == 0) {
              y[int(m_idx) * N + n] = T(reduced);
            }
          }
        }
    
// END _stocklike_qmv8_kernel.source
