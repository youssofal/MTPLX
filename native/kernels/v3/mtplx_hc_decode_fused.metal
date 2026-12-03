// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Class-A/C Kernel: Parameterized 2-Launch Hyper-Connections
//
// Runtime-parameterized over arbitrary:
//   - hc_count   (e.g. 4, 8, 16, or any C >= 1)
//   - hidden_dim (e.g. 2048, 2560, 4096, 5120, any multiple of 32)
//   - num_rows   (W >= 1)
// Zero closed-set shape fences.
//
// Launch 1 (mtplx_hc_pre_mix, or split_h > 1 lock-free pair for M5 Ultra W=1):
//   h_in[w, d]     = sum_{c=0..C-1} w_pre[w, c] * X[w, c, d]
//   inv_rms[w]     = rsqrt(mean_d(h_in[w, d]^2) + rms_eps)
//   branch_in[w,d] = h_in[w, d] * inv_rms[w] * norm_weight[d]
//
// Launch 2 (mtplx_hc_post_mix, 32 hidden cols/TG -> 128-160+ TGs even at W=1):
//   X_out[w, c_out, d] = sum_{c_in=0..C-1} w_res[w, c_out, c_in] * X_in[w, c_in, d]
//                        + w_post[w, c_out] * branch_out[w, d]
//
// Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling:
//   - Zero cross-die global atomics in hot loops.
//   - mtplx_hc_post_mix tiles hidden_dim in 32-col TGs (160 TGs at H=5120, W=1).
//   - mtplx_hc_pre_mix_split_stage1/2 expose runtime split_h >= 80-160 TGs at W=1.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kHcPreThreads = 256u;     // 8 simdgroups per row
constant constexpr uint32_t kHcPreNumSGs = 8u;
constant constexpr uint32_t kHcRegSlots = 32u;        // 256 * 32 = 8,192 hidden_dim in registers
constant constexpr uint32_t kHcMaxFastStreams = 16u;  // Register-cached stream count fast path
constant constexpr uint32_t kHcPostTileH = 32u;       // 32 cols/TG -> 128-160 TGs even at W=1

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1a: Single-Launch Fused Pre-Mix Contraction + RMSNorm (split_h <= 1)
//
// Grid:
//   tgid.x : row index w in [0, num_rows)
// Threadgroup: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_hc_pre_mix(
    const device uint16_t* x_streams [[buffer(0)]],   // [W, C, H] FP16 or BF16 bits
    const device float* w_pre [[buffer(1)]],          // [W, C] if flags&1 else [C]
    const device uint16_t* norm_weight [[buffer(2)]], // [H] FP16 or BF16 bits
    device uint16_t* branch_in [[buffer(3)]],         // [W, H] FP16 or BF16 bits
    device float* inv_rms_out [[buffer(4)]],          // [W] optional (written if flags&2)
    constant MtplxHcDecodeDesc& desc [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t w = tgid;
  if (w >= desc.num_rows || desc.hc_count == 0u || desc.hidden_dim == 0u) {
    return;
  }

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool per_row_weights = (desc.flags & 1u) != 0u;
  const uint32_t C = desc.hc_count;
  const uint32_t H = desc.hidden_dim;
  const uint64_t row_stream_base = uint64_t(w) * uint64_t(C) * uint64_t(H);
  const device float* wp = per_row_weights ? (w_pre + uint64_t(w) * uint64_t(C)) : w_pre;

  threadgroup float tg_wpre[kHcMaxFastStreams];
  threadgroup float tg_sg_sum[kHcPreNumSGs];

  if (C <= kHcMaxFastStreams && lid < C) {
    tg_wpre[lid] = wp[lid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t elems_per_thread = (H + kHcPreThreads - 1u) / kHcPreThreads;

  // Single-pass DRAM read when hidden_dim <= 8,192 (covers 2048, 2560, 4096, 5120, 8192).
  if (elems_per_thread <= kHcRegSlots) {
    float h_reg[kHcRegSlots];
    float local_sq = 0.0f;

    for (uint32_t slot = 0u; slot < elems_per_thread; ++slot) {
      const uint32_t d = lid + slot * kHcPreThreads;
      float acc = 0.0f;
      if (d < H) {
        if (C <= kHcMaxFastStreams) {
          for (uint32_t c = 0u; c < C; ++c) {
            const float xv = load_f16_or_bf16(
                x_streams, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
            acc = fma(tg_wpre[c], xv, acc);
          }
        } else {
          for (uint32_t c = 0u; c < C; ++c) {
            const float xv = load_f16_or_bf16(
                x_streams, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
            acc = fma(wp[c], xv, acc);
          }
        }
        local_sq = fma(acc, acc, local_sq);
      }
      h_reg[slot] = acc;
    }

    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
      tg_sg_sum[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const float v = (lane < kHcPreNumSGs) ? tg_sg_sum[lane] : 0.0f;
      const float total_sq = simd_sum(v);
      if (lane == 0u) {
        const float inv_rms = rsqrt(total_sq / float(H) + desc.rms_eps);
        tg_sg_sum[0] = inv_rms;
        if ((desc.flags & 2u) != 0u) {
          inv_rms_out[w] = inv_rms;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_sg_sum[0];
    const uint64_t out_row_base = uint64_t(w) * uint64_t(H);
    for (uint32_t slot = 0u; slot < elems_per_thread; ++slot) {
      const uint32_t d = lid + slot * kHcPreThreads;
      if (d < H) {
        const float gamma = load_f16_or_bf16(norm_weight, uint64_t(d), is_bf16);
        store_f16_or_bf16(branch_in, out_row_base + uint64_t(d), h_reg[slot] * inv_rms * gamma, is_bf16);
      }
    }
    return;
  }

  // Unbounded hidden_dim > 8,192 two-pass fallback (zero shape ceiling).
  float local_sq = 0.0f;
  for (uint32_t d = lid; d < H; d += kHcPreThreads) {
    float acc = 0.0f;
    for (uint32_t c = 0u; c < C; ++c) {
      const float w_c = (C <= kHcMaxFastStreams) ? tg_wpre[c] : wp[c];
      const float xv = load_f16_or_bf16(
          x_streams, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
      acc = fma(w_c, xv, acc);
    }
    local_sq = fma(acc, acc, local_sq);
  }

  const float sg_sq = simd_sum(local_sq);
  if (lane == 0u) {
    tg_sg_sum[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float v = (lane < kHcPreNumSGs) ? tg_sg_sum[lane] : 0.0f;
    const float total_sq = simd_sum(v);
    if (lane == 0u) {
      const float inv_rms = rsqrt(total_sq / float(H) + desc.rms_eps);
      tg_sg_sum[0] = inv_rms;
      if ((desc.flags & 2u) != 0u) {
        inv_rms_out[w] = inv_rms;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_rms = tg_sg_sum[0];
  const uint64_t out_row_base = uint64_t(w) * uint64_t(H);
  for (uint32_t d = lid; d < H; d += kHcPreThreads) {
    float acc = 0.0f;
    for (uint32_t c = 0u; c < C; ++c) {
      const float w_c = (C <= kHcMaxFastStreams) ? tg_wpre[c] : wp[c];
      const float xv = load_f16_or_bf16(
          x_streams, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
      acc = fma(w_c, xv, acc);
    }
    const float gamma = load_f16_or_bf16(norm_weight, uint64_t(d), is_bf16);
    store_f16_or_bf16(branch_in, out_row_base + uint64_t(d), acc * inv_rms * gamma, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Kernel 1b: Lock-Free Split-H Pre-Mix Stage 1 (M5 Ultra Dual-Die Saturation)
// Spawns split_h * num_rows independent threadgroups (e.g. 80-160 TGs at W=1)
// with ZERO global cross-die atomics.
//
// Grid:
//   tgid.x : h_split in [0, split_h)
//   tgid.y : row w   in [0, num_rows)
// Threadgroup: 32 threads (1 simdgroup per split).
// ---------------------------------------------------------------------------
kernel void mtplx_hc_pre_mix_split_stage1(
    const device uint16_t* x_streams [[buffer(0)]],
    const device float* w_pre [[buffer(1)]],
    device float* h_tmp [[buffer(2)]],          // [W, H] unnormalized contracted residual
    device float* partial_sq [[buffer(3)]],     // [W, split_h] lock-free FP32 partial sum_sq
    constant MtplxHcDecodeDesc& desc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t split_h = max(desc.split_h, 1u);
  const uint32_t s = tgid.x;
  const uint32_t w = tgid.y;
  if (s >= split_h || w >= desc.num_rows || desc.hc_count == 0u || desc.hidden_dim == 0u) {
    return;
  }

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool per_row_weights = (desc.flags & 1u) != 0u;
  const uint32_t C = desc.hc_count;
  const uint32_t H = desc.hidden_dim;
  const uint32_t chunk = (H + split_h - 1u) / split_h;
  const uint32_t d_begin = s * chunk;
  const uint32_t d_end = min(H, d_begin + chunk);

  const uint64_t row_stream_base = uint64_t(w) * uint64_t(C) * uint64_t(H);
  const uint64_t tmp_row_base = uint64_t(w) * uint64_t(H);
  const device float* wp = per_row_weights ? (w_pre + uint64_t(w) * uint64_t(C)) : w_pre;

  float local_sq = 0.0f;
  for (uint32_t d = d_begin + lane; d < d_end; d += 32u) {
    float acc = 0.0f;
    for (uint32_t c = 0u; c < C; ++c) {
      const float xv = load_f16_or_bf16(
          x_streams, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
      acc = fma(wp[c], xv, acc);
    }
    h_tmp[tmp_row_base + uint64_t(d)] = acc;
    local_sq = fma(acc, acc, local_sq);
  }

  const float split_sq = simd_sum(local_sq);
  if (lane == 0u) {
    partial_sq[uint64_t(w) * uint64_t(split_h) + uint64_t(s)] = split_sq;
  }
}

// ---------------------------------------------------------------------------
// Kernel 1c: Lock-Free Split-H Pre-Mix Stage 2 (Normalize Across All Cores)
//
// Grid:
//   tgid.x : hidden_dim tile in [0, ceil(H / 32))
//   tgid.y : row w           in [0, num_rows)
// Threadgroup: 32 threads (1 simdgroup).
// ---------------------------------------------------------------------------
kernel void mtplx_hc_pre_mix_split_stage2(
    const device float* h_tmp [[buffer(0)]],
    const device float* partial_sq [[buffer(1)]],
    const device uint16_t* norm_weight [[buffer(2)]],
    device uint16_t* branch_in [[buffer(3)]],
    device float* inv_rms_out [[buffer(4)]],
    constant MtplxHcDecodeDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t w = tgid.y;
  const uint32_t d = tgid.x * 32u + lane;
  const uint32_t split_h = max(desc.split_h, 1u);
  if (w >= desc.num_rows || desc.hidden_dim == 0u) {
    return;
  }

  const uint64_t psq_base = uint64_t(w) * uint64_t(split_h);
  float lane_sq = 0.0f;
  for (uint32_t s = lane; s < split_h; s += 32u) {
    lane_sq += partial_sq[psq_base + uint64_t(s)];
  }
  const float total_sq = simd_sum(lane_sq);
  const float inv_rms = rsqrt(total_sq / float(desc.hidden_dim) + desc.rms_eps);

  if (tgid.x == 0u && lane == 0u && (desc.flags & 2u) != 0u) {
    inv_rms_out[w] = inv_rms;
  }

  if (d < desc.hidden_dim) {
    const bool is_bf16 = (desc.io_is_bf16 != 0u);
    const uint64_t row_off = uint64_t(w) * uint64_t(desc.hidden_dim) + uint64_t(d);
    const float gamma = load_f16_or_bf16(norm_weight, uint64_t(d), is_bf16);
    store_f16_or_bf16(branch_in, row_off, h_tmp[row_off] * inv_rms * gamma, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Post-Mix Branch Writeback + Residual Stream Update
// Uses 32-column threadgroups (1 simdgroup): yields 128 TGs at H=4096 and
// 160 TGs at H=5120 even at W=1 decode — saturates BOTH M5 Ultra dies!
//
// Grid:
//   tgid.x : hidden_dim tile index in [0, ceil(H / 32))
//   tgid.y : row index w           in [0, num_rows)
// Threadgroup: 32 threads (1 simdgroup).
// ---------------------------------------------------------------------------
kernel void mtplx_hc_post_mix(
    const device uint16_t* x_in [[buffer(0)]],        // [W, C, H] FP16 or BF16 bits
    const device uint16_t* branch_out [[buffer(1)]],  // [W, H]    FP16 or BF16 bits
    const device float* w_res [[buffer(2)]],          // [W, C, C] if flags&1 else [C, C]
    const device float* w_post [[buffer(3)]],         // [W, C]    if flags&1 else [C]
    device uint16_t* x_out [[buffer(4)]],             // [W, C, H] FP16 or BF16 bits (aliases x_in safely for C<=16)
    constant MtplxHcDecodeDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t w = tgid.y;
  const uint32_t d_base = tgid.x * kHcPostTileH;
  if (w >= desc.num_rows || d_base >= desc.hidden_dim || desc.hc_count == 0u) {
    return;
  }

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool per_row_weights = (desc.flags & 1u) != 0u;
  const uint32_t C = desc.hc_count;
  const uint32_t H = desc.hidden_dim;
  const uint64_t row_stream_base = uint64_t(w) * uint64_t(C) * uint64_t(H);
  const uint64_t branch_base = uint64_t(w) * uint64_t(H);

  const device float* wr = per_row_weights ? (w_res + uint64_t(w) * uint64_t(C) * uint64_t(C)) : w_res;
  const device float* wp = per_row_weights ? (w_post + uint64_t(w) * uint64_t(C)) : w_post;

#if MTPLX_HAS_METAL4_MPP
  // On Metal 4.0 (M5 NAX), when 8 <= C <= 16, accelerate W_res[C, C] @ X_in[C, 32]
  // per simdgroup using exact FP32 mpp::tensor_ops::matmul2d(16, 32, 16) (only 3.2 KiB TG mem!).
  if (C >= 8u && C <= kHcMaxFastStreams) {
    threadgroup float tg_wr[16u * 16u];  // 1,024 B
    threadgroup float tg_wp[16u];        //    64 B
    threadgroup float tg_x[16u * 32u];   // 2,048 B
    threadgroup float tg_b[32u];         //   128 B (Total = 3,264 B = 3.19 KiB)

    for (uint32_t idx = lane; idx < 256u; idx += 32u) {
      const uint32_t r = idx >> 4;
      const uint32_t c = idx & 15u;
      tg_wr[idx] = (r < C && c < C) ? wr[r * C + c] : 0.0f;
    }
    if (lane < 16u) {
      tg_wp[lane] = (lane < C) ? wp[lane] : 0.0f;
    }
    const uint32_t d_col = d_base + lane;
    tg_b[lane] = (d_col < H) ? load_f16_or_bf16(branch_out, branch_base + uint64_t(d_col), is_bf16) : 0.0f;

    for (uint32_t c = 0u; c < 16u; ++c) {
      float xv = 0.0f;
      if (c < C && d_col < H) {
        xv = load_f16_or_bf16(x_in, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d_col), is_bf16);
      }
      tg_x[c * 32u + lane] = xv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16,
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

    auto tW = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>(
        tg_wr, extents<int, 16, 16>());
    auto tX = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>(
        tg_x, extents<int, 32, 16>());
    auto ct_out = mm.get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    mm.run(tW, tX, ct_out);

    #pragma unroll
    for (uint16_t i = 0; i < ct_out.get_capacity(); ++i) {
      if (ct_out.is_valid_element(i)) {
        const auto coord = ct_out.get_multidimensional_index(i);
        const uint32_t local_d = uint32_t(coord[0]);
        const uint32_t c_out = uint32_t(coord[1]);
        const uint32_t gd = d_base + local_d;
        if (c_out < C && gd < H) {
          const float val = fma(tg_wp[c_out], tg_b[local_d], ct_out[i]);
          store_f16_or_bf16(x_out, row_stream_base + uint64_t(c_out) * uint64_t(H) + uint64_t(gd), val, is_bf16);
        }
      }
    }
    return;
  }
#endif

  // Portable register-cached path (all C on Metal 2.3/3.1, and C < 8 or C > 16 on Metal 4.0).
  const uint32_t d = d_base + lane;
  if (C <= kHcMaxFastStreams) {
    threadgroup float tg_wr[kHcMaxFastStreams * kHcMaxFastStreams];
    threadgroup float tg_wp[kHcMaxFastStreams];
    const uint32_t c2 = C * C;
    for (uint32_t idx = lane; idx < c2; idx += 32u) {
      tg_wr[idx] = wr[idx];
    }
    if (lane < C) {
      tg_wp[lane] = wp[lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= H) {
      return;
    }

    const float b_val = load_f16_or_bf16(branch_out, branch_base + uint64_t(d), is_bf16);
    float x_reg[kHcMaxFastStreams];
    for (uint32_t c = 0u; c < C; ++c) {
      x_reg[c] = load_f16_or_bf16(x_in, row_stream_base + uint64_t(c) * uint64_t(H) + uint64_t(d), is_bf16);
    }

    for (uint32_t c_out = 0u; c_out < C; ++c_out) {
      float acc = tg_wp[c_out] * b_val;
      const uint32_t row_off = c_out * C;
      for (uint32_t c_in = 0u; c_in < C; ++c_in) {
        acc = fma(tg_wr[row_off + c_in], x_reg[c_in], acc);
      }
      store_f16_or_bf16(x_out, row_stream_base + uint64_t(c_out) * uint64_t(H) + uint64_t(d), acc, is_bf16);
    }
    return;
  }

  // Unbounded C > 16 general path (zero closed-set limit).
  if (d >= H) {
    return;
  }
  const float b_val = load_f16_or_bf16(branch_out, branch_base + uint64_t(d), is_bf16);
  for (uint32_t c_out = 0u; c_out < C; ++c_out) {
    float acc = wp[c_out] * b_val;
    const uint64_t row_off = uint64_t(c_out) * uint64_t(C);
    for (uint32_t c_in = 0u; c_in < C; ++c_in) {
      const float xv = load_f16_or_bf16(x_in, row_stream_base + uint64_t(c_in) * uint64_t(H) + uint64_t(d), is_bf16);
      acc = fma(wr[row_off + uint64_t(c_in)], xv, acc);
    }
    store_f16_or_bf16(x_out, row_stream_base + uint64_t(c_out) * uint64_t(H) + uint64_t(d), acc, is_bf16);
  }
}
