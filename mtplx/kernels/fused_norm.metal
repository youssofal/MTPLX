// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of fused_norm.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _add_rmsnorm_kernel.source

        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lsize = threads_per_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        int axis = int(axis_size);
        size_t row_offset = size_t(row) * size_t(axis);
        float acc = 0.0f;

        for (uint r = 0; r < uint(axis); r += lsize * N_READS) {
          uint base = r + lid * N_READS;
          for (int i = 0; i < N_READS; ++i) {
            uint idx = base + uint(i);
            if (idx < uint(axis)) {
              T h_val = x[row_offset + idx] + residual[row_offset + idx];
              acc += float(h_val) * float(h_val);
            }
          }
        }

        acc = simd_sum(acc);
        if (simd_group_id == 0) {
          local_sums[simd_lane_id] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane_id == 0) {
          local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / float(axis) + eps);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < uint(axis); r += lsize * N_READS) {
          uint base = r + lid * N_READS;
          for (int i = 0; i < N_READS; ++i) {
            uint idx = base + uint(i);
            if (idx < uint(axis)) {
              T h_val = x[row_offset + idx] + residual[row_offset + idx];
              h[row_offset + idx] = h_val;
              normed[row_offset + idx] =
                weight[idx] * static_cast<T>(float(h_val) * local_inv_mean[0]);
            }
          }
        }
    
// END _add_rmsnorm_kernel.source

// MARK: - _add_rmsnorm_exact_kernel.source

        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        size_t row_offset = size_t(row) * size_t(AXIS);
        uint base = lid * N_READS;

        T h_vals[N_READS];
        float acc = 0.0f;
        for (int i = 0; i < N_READS; ++i) {
          T h_val = x[row_offset + base + i] + residual[row_offset + base + i];
          h_vals[i] = h_val;
          float f = static_cast<float>(h_val);
          acc += f * f;
        }

        acc = simd_sum(acc);
        if (simd_group_id == 0) {
          local_sums[simd_lane_id] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane_id == 0) {
          local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / float(AXIS) + eps);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv = local_inv_mean[0];
        for (int i = 0; i < N_READS; ++i) {
          uint idx = base + uint(i);
          T h_val = h_vals[i];
          h[row_offset + idx] = h_val;
          normed[row_offset + idx] =
            weight[idx] * static_cast<T>(float(h_val) * inv);
        }
    
// END _add_rmsnorm_exact_kernel.source

// MARK: - _gdn_norm_gate_kernel.source

        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        int axis = int(axis_size);
        size_t row_offset = size_t(row) * size_t(axis);
        uint base = lid * N_READS;
        float acc = 0.0f;

        for (int i = 0; i < N_READS; ++i) {
          uint idx = base + uint(i);
          if (idx < uint(axis)) {
            float xi = float(x[row_offset + idx]);
            acc += xi * xi;
          }
        }

        acc = simd_sum(acc);
        if (simd_group_id == 0) {
          local_sums[simd_lane_id] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane_id == 0) {
          local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / float(axis) + eps);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < N_READS; ++i) {
          uint idx = base + uint(i);
          if (idx < uint(axis)) {
            T normed_t = weight[idx] *
              static_cast<T>(float(x[row_offset + idx]) * local_inv_mean[0]);
            float normed = float(normed_t);
            float gate_f = float(gate[row_offset + idx]);
            float silu = gate_f * sigmoid_stable(gate_f);
            y[row_offset + idx] = static_cast<T>(silu * normed);
          }
        }
    
// END _gdn_norm_gate_kernel.source
