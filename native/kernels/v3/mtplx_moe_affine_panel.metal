// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Class-C Kernel: Descriptor-Driven Affine Grouped MoE Panel
//
// Features:
//   - Arbitrary runtime num_experts, top_k (1..16, e.g. 8 or 10 via pick / top_k),
//     hidden_dim, intermediate_dim, bits in {2, 3, 4, 5, 6, 8}, group_size in {32, 64}.
//   - Exact MLX affine dequantization: w = scale * q + bias, with fused per-group
//     bias * sum(x_group) compensation outside the inner matrix dot loop.
//   - Strict threadgroup memory budget <= 18 KiB for high occupancy on M1-M5.
//   - Dual compile paths: Metal 4.0 MPP (half x uint8_t -> float) and
//     Metal 2.3/3.1 simdgroup_matrix (FP32 accumulators always).
//   - Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling: runtime split_k >= 1
//     writes lock-free FP32 partials with zero cross-die global atomics, merged
//     by mtplx_moe_affine_splitk_reduce.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kPanelBM = 32u;
constant constexpr uint32_t kPanelBN = 64u;
constant constexpr uint32_t kPanelBK = 32u;
constant constexpr uint32_t kPanelNumSGs = 4u;

#if MTPLX_HAS_METAL4_MPP
struct MoePanelTgStorage {
  half x[kPanelBM * kPanelBK];        // 2,048 B
  uint8_t q[kPanelBN * kPanelBK];     // 2,048 B (exact unsigned integer codes)
  float x_sum[kPanelBM];              //   128 B
  float scale[kPanelBN];              //   256 B
  float bias[kPanelBN];               //   256 B
};                                    // Total = 4,736 B (4.625 KiB <= 18 KiB)
#else
struct MoePanelTgStorage {
  half x[kPanelBM * kPanelBK];        // 2,048 B
  half q[kPanelBN * kPanelBK];        // 4,096 B (exact integer codes in [0..255])
  float c8x8[kPanelNumSGs * 64u];     // 1,024 B (per-simdgroup 8x8 FP32 staging)
  float x_sum[kPanelBM];              //   128 B
  float scale[kPanelBN];              //   256 B
  float bias[kPanelBN];               //   256 B
};                                    // Total = 7,808 B (7.625 KiB <= 18 KiB)
#endif

static_assert(sizeof(MoePanelTgStorage) <= kMoePanelMaxTgBytes,
              "mtplx_moe_affine_panel exceeded 18 KiB threadgroup memory ceiling");

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: CSR-Bucketed Grouped Affine MoE Panel (Prefill & Multi-Token Verify)
//
// Grid:
//   tgid.x : N-tile index in [0, ceil(intermediate_dim / 64))
//   tgid.y : M-tile index within expert in [0, max_m_tiles)
//   tgid.z : expert_id * split_k + k_split  in [0, num_experts * split_k)
// Threadgroup: 128 threads (4 simdgroups).
//
// When split_k == 1: writes directly to out[pick, gn] (half).
// When split_k > 1:  writes lock-free FP32 partial to
//                    out_partials[(k_split * total_picks + pick) * N + gn].
// ---------------------------------------------------------------------------
kernel void mtplx_moe_affine_panel(
    const device half* x [[buffer(0)]],
    const device uint32_t* w_packed [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    const device uint32_t* sorted_picks [[buffer(4)]],
    const device uint32_t* expert_offsets [[buffer(5)]],
    const device float* router_weights [[buffer(6)]],
    device half* out [[buffer(7)]],
    device float* out_partials [[buffer(8)]],
    constant MtplxMoeAffineDesc& desc [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t expert_id = tgid.z / split_k;
  const uint32_t k_split = tgid.z - expert_id * split_k;
  if (expert_id >= desc.num_experts || desc.top_k == 0u || desc.group_size == 0u) {
    return;
  }

  const uint32_t exp_begin = expert_offsets[expert_id];
  const uint32_t exp_end = expert_offsets[expert_id + 1u];
  const uint32_t exp_count = (exp_end > exp_begin) ? (exp_end - exp_begin) : 0u;
  const uint32_t m_tile_start = tgid.y * kPanelBM;
  if (m_tile_start >= exp_count) {
    return;
  }

  const uint32_t n_tile_start = tgid.x * kPanelBN;
  if (n_tile_start >= desc.intermediate_dim) {
    return;
  }

  const uint32_t num_groups = desc.hidden_dim / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;

  const uint32_t m_valid = min(kPanelBM, exp_count - m_tile_start);
  const uint32_t n_valid = min(kPanelBN, desc.intermediate_dim - n_tile_start);
  const uint32_t packed_k = (desc.hidden_dim * desc.bits) >> 5;
  const uint32_t total_picks = desc.num_rows * desc.top_k;

  const uint64_t w_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(packed_k);
  const uint64_t sb_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(num_groups);

  threadgroup MoePanelTgStorage tg;

  // Map 4 simdgroups to a 2x2 grid of 16x32 output subtiles inside the 32x64 panel.
  const uint32_t sg_m = sg >> 1;  // 0 or 1 -> rows [sg_m*16, sg_m*16 + 16)
  const uint32_t sg_n = sg & 1u;  // 0 or 1 -> cols [sg_n*32, sg_n*32 + 32)

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kPanelBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kPanelBK], extents<int, 32, 32>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();

  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      ct_acc[i] = 0.0f;
    }
  }
#else
  float acc_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  // Loop over this split's K slice in 32-element tiles (aligned to group_size in {32, 64}).
  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kPanelBK) {
    const uint32_t g = k0 / desc.group_size;

    // 1. Coalesced load of X tile [32, 32] + simultaneous per-row FP32 sum via simd_sum.
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        // Arbitrary runtime top_k division (NEVER hardcode pick >> 3).
        const uint32_t row_idx = pick / desc.top_k;
        const uint32_t gk = k0 + lane;
        if (row_idx < desc.num_rows && gk < k_end) {
          x_val = float(x[uint64_t(row_idx) * uint64_t(desc.hidden_dim) + uint64_t(gk)]);
        }
      }
      tg.x[local_m * kPanelBK + lane] = half(x_val);
      const float row_sum = simd_sum(x_val);
      if (lane == 0u) {
        tg.x_sum[local_m] = row_sum;
      }
    }

    // 2. Unpack affine quantized weights q in [0, 2^bits - 1] (zero bias add here!)
    //    and load per-group FP32 scale & bias for the 64 output rows.
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = w_packed + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(scales[sb_idx]);
          tg.bias[local_n] = float(biases[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = half(q_val);
#endif
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Matrix multiply tile (X_tile @ Q_tile^T) + fused per-group scale & bias*sum(x_group).
#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);

    #pragma unroll
    for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        const float bias_term = tg.bias[local_n] * tg.x_sum[local_m];
        ct_acc[i] = fma(tg.scale[local_n], ct_tile[i], ct_acc[i] + bias_term);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kPanelBK; kk += 8u) {
          simdgroup_half8x8 a_blk;
          simdgroup_half8x8 b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          const float dot_val = tg.c8x8[sg * 64u + flat];
          const float bias_term = tg.bias[local_n] * tg.x_sum[local_m];
          acc_reg[tm][tn][e] = fma(tg.scale[local_n], dot_val, acc_reg[tm][tn][e] + bias_term);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Write directly (split_k == 1) or lock-free FP32 partial (split_k > 1, zero atomics).
  const bool apply_router = (desc.flags & 1u) != 0u;
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t gn = n_tile_start + local_n;
        float val = ct_acc[i];
        if (split_k == 1u) {
          if (apply_router) {
            val *= router_weights[pick];
          }
          out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = half(val);
        } else {
          const uint64_t p_off =
              (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
              uint64_t(gn);
          out_partials[p_off] = val;
        }
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    const uint32_t m_off = sg_m * 16u + tm * 8u;
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      const uint32_t n_off = sg_n * 32u + tn * 8u;
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = m_off + (flat >> 3);
        const uint32_t local_n = n_off + (flat & 7u);
        if (local_m < m_valid && local_n < n_valid) {
          const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
          const uint32_t gn = n_tile_start + local_n;
          float val = acc_reg[tm][tn][e];
          if (split_k == 1u) {
            if (apply_router) {
              val *= router_weights[pick];
            }
            out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = half(val);
          } else {
            const uint64_t p_off =
                (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
                uint64_t(gn);
            out_partials[p_off] = val;
          }
        }
      }
    }
  }
#endif
  (void)lid;
}

// ---------------------------------------------------------------------------
// Kernel 2: Direct Single-Token / Narrow-Batch Affine MoE GEMV (Split-K Capable)
// Saturates 80+ M5 Ultra cores at 1.2 TB/s via (N_blocks x picks x split_k) grid.
//
// Grid:
//   tgid.x : output channel block in [0, ceil(intermediate_dim / 4))
//   tgid.y : pick index           in [0, num_rows * top_k)
//   tgid.z : k_split index        in [0, split_k)
// Threadgroup: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_moe_affine_decode_gemv(
    const device half* x [[buffer(0)]],
    const device uint32_t* w_packed [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    const device uint32_t* topk_expert_ids [[buffer(4)]],
    const device float* router_weights [[buffer(5)]],
    device half* out [[buffer(6)]],
    device float* out_partials [[buffer(7)]],
    constant MtplxMoeAffineDesc& desc [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t pick = tgid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  if (pick >= total_picks || k_split >= split_k || desc.top_k == 0u || desc.group_size == 0u) {
    return;
  }

  const uint32_t gn = tgid.x * kPanelNumSGs + sg;
  if (gn >= desc.intermediate_dim) {
    return;
  }

  const uint32_t row_idx = pick / desc.top_k;
  const uint32_t expert_id = topk_expert_ids[pick];
  if (expert_id >= desc.num_experts || row_idx >= desc.num_rows) {
    return;
  }

  const uint32_t packed_k = (desc.hidden_dim * desc.bits) >> 5;
  const uint32_t num_groups = desc.hidden_dim / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);

  const device half* x_row = x + uint64_t(row_idx) * uint64_t(desc.hidden_dim);
  const device uint32_t* w_row =
      w_packed + (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(packed_k);
  const uint64_t sb_row =
      (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(num_groups);

  float acc = 0.0f;
  for (uint32_t g = g_begin; g < g_end; ++g) {
    const uint32_t k_base = g * desc.group_size;
    float qx_lane = 0.0f;
    float xsum_lane = 0.0f;

    for (uint32_t off = lane; off < desc.group_size; off += 32u) {
      const uint32_t gk = k_base + off;
      const float xv = float(x_row[gk]);
      const float qv = float(unpack_affine_q(w_row, gk, desc.bits));
      qx_lane = fma(xv, qv, qx_lane);
      xsum_lane += xv;
    }

    const float qx_group = simd_sum(qx_lane);
    const float x_group_sum = simd_sum(xsum_lane);
    if (lane == 0u) {
      const float s = float(scales[sb_row + uint64_t(g)]);
      const float b = float(biases[sb_row + uint64_t(g)]);
      acc = fma(s, qx_group, fma(b, x_group_sum, acc));
    }
  }

  if (lane == 0u) {
    if (split_k == 1u) {
      if ((desc.flags & 1u) != 0u) {
        acc *= router_weights[pick];
      }
      out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = half(acc);
    } else {
      const uint64_t p_off =
          (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
          uint64_t(gn);
      out_partials[p_off] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Lock-Free Split-K FP32 Reduction (Zero Cross-Die Atomics)
//
// Grid:
//   gid.x : gn   in [0, intermediate_dim)
//   gid.y : pick in [0, num_rows * top_k)
// ---------------------------------------------------------------------------
kernel void mtplx_moe_affine_splitk_reduce(
    const device float* out_partials [[buffer(0)]],
    const device float* router_weights [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant MtplxMoeAffineDesc& desc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint32_t gn = gid.x;
  const uint32_t pick = gid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || pick >= total_picks) {
    return;
  }

  const uint64_t split_stride = uint64_t(total_picks) * uint64_t(desc.intermediate_dim);
  const uint64_t elem_off = uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn);

  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  if ((desc.flags & 1u) != 0u) {
    sum *= router_weights[pick];
  }
  out[elem_off] = half(sum);
}
