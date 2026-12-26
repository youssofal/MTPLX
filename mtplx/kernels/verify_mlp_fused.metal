// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of verify_mlp_fused.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _gate_up_swiglu_qmv4_kernel.header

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
        constant constexpr int MAX_M = 6;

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
    
// END _gate_up_swiglu_qmv4_kernel.header

// MARK: - _gate_up_swiglu_qmv4_kernel.source

        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int M = int(M_size);
        int K = int(K_size);
        int N = int(N_size);
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* gate_w_base =
          (const device uint8_t*)gate_w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device uint8_t* up_w_base =
          (const device uint8_t*)up_w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* gate_scales_base =
          gate_scales + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* gate_biases_base =
          gate_biases + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* up_scales_base =
          up_scales + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* up_biases_base =
          up_biases + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;

        float gate_result[MAX_M][RESULTS_PER_SIMDGROUP];
        float up_result[MAX_M][RESULTS_PER_SIMDGROUP];
        float x_thread[MAX_M][VALUES_PER_THREAD];
        float x_sum[MAX_M];

        for (int m = 0; m < MAX_M; ++m) {
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            gate_result[m][row] = 0.0f;
            up_result[m][row] = 0.0f;
          }
        }

        for (int k_block = 0; k_block < K; k_block += BLOCK_SIZE) {
          for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
              const device T* x_m =
                x + m * K + k_block + int(simd_lid) * VALUES_PER_THREAD;
              x_sum[m] = load_vector4_exact<T>(x_m, x_thread[m]);
            }
          }

          const device uint8_t* gate_w_block =
            gate_w_base + k_block * BYTES_PER_PACK / PACK_FACTOR;
          const device uint8_t* up_w_block =
            up_w_base + k_block * BYTES_PER_PACK / PACK_FACTOR;
          const device T* gate_scales_block = gate_scales_base + k_block / GS;
          const device T* gate_biases_block = gate_biases_base + k_block / GS;
          const device T* up_scales_block = up_scales_base + k_block / GS;
          const device T* up_biases_block = up_biases_base + k_block / GS;

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* gate_w_row =
                gate_w_block + row * in_vec_size_w;
              const device uint8_t* up_w_row =
                up_w_block + row * in_vec_size_w;
              const device T* gate_sc_row =
                gate_scales_block + row * in_vec_size_g;
              const device T* gate_bs_row =
                gate_biases_block + row * in_vec_size_g;
              const device T* up_sc_row =
                up_scales_block + row * in_vec_size_g;
              const device T* up_bs_row =
                up_biases_block + row * in_vec_size_g;
              float gate_scale = float(gate_sc_row[0]);
              float gate_bias = float(gate_bs_row[0]);
              float up_scale = float(up_sc_row[0]);
              float up_bias = float(up_bs_row[0]);

              for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                  gate_result[m][row] += qdot4_exact(
                    gate_w_row, x_thread[m], gate_scale, gate_bias, x_sum[m]
                  );
                  up_result[m][row] += qdot4_exact(
                    up_w_row, x_thread[m], up_scale, up_bias, x_sum[m]
                  );
                }
              }
            }
          }
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            for (int m = 0; m < MAX_M; ++m) {
              if (m < M) {
                float gate_sum = simd_sum(gate_result[m][row]);
                float up_sum = simd_sum(up_result[m][row]);
                if (simd_lid == 0) {
                  T gate_value = T(gate_sum);
                  T up_value = T(up_sum);
                  y[m * N + n] = swiglu_mlx_exact<T>(gate_value, up_value);
                }
              }
            }
          }
        }
    
// END _gate_up_swiglu_qmv4_kernel.source

// MARK: - _gate_up_swiglu_qmv4_rowwise_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = __RESULTS_PER_SIMDGROUP__;
        constant constexpr int NUM_SIMDGROUPS = __NUM_SIMDGROUPS__;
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
    
// END _gate_up_swiglu_qmv4_rowwise_kernel.header

// MARK: - _gate_up_swiglu_qmv4_rowwise_kernel.source

        uint m_idx = threadgroup_position_in_grid.x;
        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int M = int(M_size);
        int K = int(K_size);
        int N = int(N_size);
        if (int(m_idx) >= M) {
          return;
        }

        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;

        const device uint8_t* gate_w_base =
          (const device uint8_t*)gate_w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device uint8_t* up_w_base =
          (const device uint8_t*)up_w + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* gate_scales_base =
          gate_scales + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* gate_biases_base =
          gate_biases + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* up_scales_base =
          up_scales + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* up_biases_base =
          up_biases + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* x_base =
          x + int(m_idx) * K + int(simd_lid) * VALUES_PER_THREAD;

        float gate_result[RESULTS_PER_SIMDGROUP] = {0.0f};
        float up_result[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x_thread[VALUES_PER_THREAD];

        const device uint8_t* gate_ws = gate_w_base;
        const device uint8_t* up_ws = up_w_base;
        const device T* gate_sc = gate_scales_base;
        const device T* gate_bs = gate_biases_base;
        const device T* up_sc = up_scales_base;
        const device T* up_bs = up_biases_base;
        const device T* x_ptr = x_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float x_sum = load_vector4_exact<T>(x_ptr, x_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* gate_wl = gate_ws + row * in_vec_size_w;
              const device uint8_t* up_wl = up_ws + row * in_vec_size_w;
              const device T* gate_sl = gate_sc + row * in_vec_size_g;
              const device T* gate_bl = gate_bs + row * in_vec_size_g;
              const device T* up_sl = up_sc + row * in_vec_size_g;
              const device T* up_bl = up_bs + row * in_vec_size_g;
              float gate_scale = float(gate_sl[0]);
              float gate_bias = float(gate_bl[0]);
              float up_scale = float(up_sl[0]);
              float up_bias = float(up_bl[0]);
              gate_result[row] += qdot4_exact(
                gate_wl, x_thread, gate_scale, gate_bias, x_sum
              );
              up_result[row] += qdot4_exact(
                up_wl, x_thread, up_scale, up_bias, x_sum
              );
            }
          }

          gate_ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          up_ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          gate_sc += BLOCK_SIZE / GS;
          gate_bs += BLOCK_SIZE / GS;
          up_sc += BLOCK_SIZE / GS;
          up_bs += BLOCK_SIZE / GS;
          x_ptr += BLOCK_SIZE;
        }

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float gate_sum = simd_sum(gate_result[row]);
            float up_sum = simd_sum(up_result[row]);
            if (simd_lid == 0) {
              T gate_value = T(gate_sum);
              T up_value = T(up_sum);
              y[int(m_idx) * N + n] = swiglu_mlx_exact<T>(gate_value, up_value);
            }
          }
        }
    
// END _gate_up_swiglu_qmv4_rowwise_kernel.source

// MARK: - _gate_up_swiglu_qmv4_split_kernel.header

        using namespace metal;

        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int PACK_FACTOR = 8;
        constant constexpr int PACKS_PER_THREAD = 2;
        constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constant constexpr int BYTES_PER_PACK = 4;
        constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
        constant constexpr int RESULTS_PER_SIMDGROUP = 4;
        constant constexpr int PROJECTION_SIMDGROUPS = 2;
        constant constexpr int NUM_SIMDGROUPS = 4;
        constant constexpr int BN = RESULTS_PER_SIMDGROUP * PROJECTION_SIMDGROUPS;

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
    
// END _gate_up_swiglu_qmv4_split_kernel.header

// MARK: - _gate_up_swiglu_qmv4_split_kernel.source

        uint m_idx = threadgroup_position_in_grid.x;
        uint n_tile = threadgroup_position_in_grid.y;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;

        int M = int(M_size);
        int K = int(K_size);
        int N = int(N_size);
        if (int(m_idx) >= M) {
          return;
        }

        bool up_lane = simd_gid >= PROJECTION_SIMDGROUPS;
        uint pair_gid = simd_gid - (up_lane ? PROJECTION_SIMDGROUPS : 0);
        int out_row = int(n_tile) * BN + int(pair_gid) * RESULTS_PER_SIMDGROUP;
        int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
        int in_vec_size_g = K / GS;
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

        const device uint8_t* w_base =
          (const device uint8_t*)(up_lane ? up_w : gate_w)
          + out_row * in_vec_size_w
          + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
        const device T* scales_base =
          (up_lane ? up_scales : gate_scales)
          + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* biases_base =
          (up_lane ? up_biases : gate_biases)
          + out_row * in_vec_size_g
          + int(simd_lid) / SCALE_STEP_PER_THREAD;
        const device T* x_base =
          x + int(m_idx) * K + int(simd_lid) * VALUES_PER_THREAD;

        float result[RESULTS_PER_SIMDGROUP] = {0.0f};
        float x_thread[VALUES_PER_THREAD];

        const device uint8_t* ws = w_base;
        const device T* sc = scales_base;
        const device T* bs = biases_base;
        const device T* x_ptr = x_base;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
          float x_sum = load_vector4_exact<T>(x_ptr, x_thread);

          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              const device T* sl = sc + row * in_vec_size_g;
              const device T* bl = bs + row * in_vec_size_g;
              result[row] += qdot4_exact(
                wl, x_thread, float(sl[0]), float(bl[0]), x_sum
              );
            }
          }

          ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
          sc += BLOCK_SIZE / GS;
          bs += BLOCK_SIZE / GS;
          x_ptr += BLOCK_SIZE;
        }

        threadgroup T gate_values[BN];
        threadgroup T up_values[BN];

        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
          int n = out_row + row;
          if (n < N) {
            float reduced = simd_sum(result[row]);
            if (simd_lid == 0) {
              int local_n = int(pair_gid) * RESULTS_PER_SIMDGROUP + row;
              if (up_lane) {
                up_values[local_n] = T(reduced);
              } else {
                gate_values[local_n] = T(reduced);
              }
            }
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!up_lane && simd_lid == 0) {
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = out_row + row;
            if (n < N) {
              int local_n = int(pair_gid) * RESULTS_PER_SIMDGROUP + row;
              y[int(m_idx) * N + n] = swiglu_mlx_exact<T>(
                gate_values[local_n], up_values[local_n]
              );
            }
          }
        }
    
// END _gate_up_swiglu_qmv4_split_kernel.source
