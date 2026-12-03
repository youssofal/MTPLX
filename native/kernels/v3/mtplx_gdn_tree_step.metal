// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Class-C Kernel: Single-Dispatch Fused GDN Tree/Chain Verification
// & Exact Accepted-Path State Commit.
//
// Layout convention (MTPLX canonical):
//   S_base : [B, Hv, Dv, Dk] (FP32, contiguous along Dk)
//   Q, K   : [B, W, Hk, Dk]  (FP32, Hk divides Hv via hk = (hv * Hk) / Hv)
//   V      : [B, W, Hv, Dv]  (FP32)
//   decay  : [B, W, Hv]      (FP32, exp(g_t))
//   beta   : [B, W, Hv]      (FP32, update gate)
//   parent : [W]             (int32_t, -1 for root whose parent state is S_base)
//   out    : [B, W, Hv, Dv]  (FP32)
//
// Mathematical recurrence (exact backward query walk per node i):
//   z = q_i, y_i = 0
//   for j = i, parent[i], ... until root:
//     c_j = beta_j * dot(k_j, z)
//     y_i += c_j * v_j
//     z   = decay_j * (z - c_j * k_j)
//   y_i += S_base * z_root
//
// Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling:
//   - Grid spans (B * Hv) x ceil(W / 16) x (ceil(Dv / 32) * split_k).
//   - When split_k == 1: single-dispatch fused write directly to out_buf.
//   - When split_k > 1: lock-free per-split FP32 partials merged by
//     mtplx_gdn_tree_reduce (zero cross-die global atomics).

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kGdnTileM = 16u;       // Draft nodes per threadgroup tile
constant constexpr uint32_t kGdnTileDv = 32u;      // Value channels per threadgroup tile
constant constexpr uint32_t kGdnTileDk = 32u;      // Key chunk per matmul step
constant constexpr uint32_t kGdnMaxRegChunks = 8u; // Register-resident fast path up to Dk=256

struct GdnTreeTgStorage {
  float z_tile[kGdnTileM * kGdnTileDk];   // 2,048 B
  float s_tile[kGdnTileDv * kGdnTileDk];  // 4,096 B
  float y_anc[kGdnTileM * kGdnTileDv];    // 2,048 B
};                                        // Total = 8,192 B (8.0 KiB)

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Single-Dispatch Fused GDN Tree / Chain Verification (Split-Dk Capable)
//
// Grid:
//   tgid.x : b * Hv + hv                in [0, B * Hv)
//   tgid.y : node tile index            in [0, ceil(W / 16))
//   tgid.z : dv_tile * split_k + k_splt in [0, ceil(Dv / 32) * split_k)
// Threadgroup: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_gdn_tree_step(
    const device float* s_base [[buffer(0)]],
    const device float* q_buf [[buffer(1)]],
    const device float* k_buf [[buffer(2)]],
    const device float* v_buf [[buffer(3)]],
    const device float* decay_buf [[buffer(4)]],
    const device float* beta_buf [[buffer(5)]],
    const device int32_t* parent_idx [[buffer(6)]],
    device float* out_buf [[buffer(7)]],
    device float* out_partials [[buffer(8)]],
    constant MtplxGdnTreeDesc& desc [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  if (head_flat >= total_heads || desc.num_heads == 0u || desc.num_k_heads == 0u) {
    return;
  }

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t dv_tile = tgid.z / split_k;
  const uint32_t k_split = tgid.z - dv_tile * split_k;

  const uint32_t b = head_flat / desc.num_heads;
  const uint32_t hv = head_flat - b * desc.num_heads;
  const uint32_t hk = (hv * desc.num_k_heads) / desc.num_heads;

  const uint32_t node_base = tgid.y * kGdnTileM;
  const uint32_t dv_base = dv_tile * kGdnTileDv;
  if (node_base >= desc.num_nodes || dv_base >= desc.dv) {
    return;
  }

  const uint32_t m_valid = min(kGdnTileM, desc.num_nodes - node_base);
  const uint32_t dv_valid = min(kGdnTileDv, desc.dv - dv_base);
  const float q_scale = ((desc.flags & 1u) != 0u) ? rsqrt(float(desc.dk)) : 1.0f;

  const uint64_t s_head_off = uint64_t(head_flat) * uint64_t(desc.dv) * uint64_t(desc.dk);
  const uint64_t qk_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_k_heads) * uint64_t(desc.dk);
  const uint64_t v_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  const uint64_t gate_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads);
  const uint64_t out_total_stride =
      uint64_t(desc.batch_size) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  const uint64_t split_base_off = uint64_t(k_split) * out_total_stride;

  threadgroup GdnTreeTgStorage tg;

  // Fast register-resident tiled path for Dk <= 256 (covers Dk = 64, 128, 256).
  if (desc.dk <= kGdnMaxRegChunks * kGdnTileDk) {
    const uint32_t num_chunks = (desc.dk + kGdnTileDk - 1u) / kGdnTileDk;
    const uint32_t chunks_per_split = (num_chunks + split_k - 1u) / split_k;
    const uint32_t c_begin = k_split * chunks_per_split;
    const uint32_t c_end = min(num_chunks, c_begin + chunks_per_split);

    // Clear ancestor value accumulator tile [16, 32] (only k_split == 0 adds y_anc).
    for (uint32_t idx = lid; idx < kGdnTileM * kGdnTileDv; idx += 128u) {
      tg.y_anc[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 4 simdgroups computes the exact backward query recurrence for 4 nodes.
    float z_reg[4][kGdnMaxRegChunks];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_m = sg * 4u + r;
      const uint32_t node_i = node_base + local_m;

      #pragma unroll
      for (uint32_t c = 0u; c < kGdnMaxRegChunks; ++c) {
        z_reg[r][c] = 0.0f;
      }

      if (local_m < m_valid) {
        const uint64_t q_off =
            qk_batch_off + (uint64_t(node_i) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
        for (uint32_t c = 0u; c < num_chunks; ++c) {
          const uint32_t d = c * kGdnTileDk + lane;
          if (d < desc.dk) {
            z_reg[r][c] = q_buf[q_off + uint64_t(d)] * q_scale;
          }
        }

        // Exact backward walk along ancestor chain: j = node_i, parent[node_i], ... -> root (-1).
        int32_t curr = int32_t(node_i);
        uint32_t steps = 0u;
        while (curr >= 0 && uint32_t(curr) < desc.num_nodes && steps < desc.num_nodes) {
          const uint32_t j = uint32_t(curr);
          const uint64_t k_off =
              qk_batch_off + (uint64_t(j) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
          const uint64_t g_off =
              gate_batch_off + uint64_t(j) * uint64_t(desc.num_heads) + uint64_t(hv);

          float partial_dot = 0.0f;
          for (uint32_t c = 0u; c < num_chunks; ++c) {
            const uint32_t d = c * kGdnTileDk + lane;
            if (d < desc.dk) {
              partial_dot = fma(k_buf[k_off + uint64_t(d)], z_reg[r][c], partial_dot);
            }
          }
          const float dot_kz = simd_sum(partial_dot);
          const float c_j = beta_buf[g_off] * dot_kz;
          const float dec_j = decay_buf[g_off];

          // MANDATORY ancestor value accumulation: y_i += c_j * v_j (added once by k_split == 0).
          if (k_split == 0u && lane < dv_valid) {
            const uint64_t v_off =
                v_batch_off + (uint64_t(j) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
                uint64_t(dv_base + lane);
            tg.y_anc[local_m * kGdnTileDv + lane] =
                fma(c_j, v_buf[v_off], tg.y_anc[local_m * kGdnTileDv + lane]);
          }

          // Exact backward query update: z = decay_j * (z - c_j * k_j).
          for (uint32_t c = 0u; c < num_chunks; ++c) {
            const uint32_t d = c * kGdnTileDk + lane;
            if (d < desc.dk) {
              const float kj = k_buf[k_off + uint64_t(d)];
              z_reg[r][c] = dec_j * (z_reg[r][c] - c_j * kj);
            }
          }

          curr = parent_idx[j];
          ++steps;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Base state projection slice: Y_base[16, 32] += Z_root[16, Dk_slice] @ S_base[32, Dk_slice]^T.
#if MTPLX_HAS_METAL4_MPP
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm;

    auto tZ = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>(
        tg.z_tile, extents<int, 32, 16>());
    auto tS = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(
        tg.s_tile, extents<int, 32, 32>());
    auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tZ), decltype(tS), float>();

    #pragma unroll
    for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        ct_acc[i] = 0.0f;
      }
    }
#else
    const uint32_t sg_m = sg >> 1;
    const uint32_t sg_n = sg & 1u;
    simdgroup_float8x8 acc_blk[2];
    acc_blk[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_blk[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint32_t c = c_begin; c < c_end; ++c) {
      const uint32_t k0 = c * kGdnTileDk;

      #pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t local_m = sg * 4u + r;
        tg.z_tile[local_m * kGdnTileDk + lane] = z_reg[r][c];
      }

      #pragma unroll
      for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t local_dv = sg * 8u + r;
        float s_val = 0.0f;
        const uint32_t gk = k0 + lane;
        if (local_dv < dv_valid && gk < desc.dk) {
          s_val = s_base[s_head_off + uint64_t(dv_base + local_dv) * uint64_t(desc.dk) + uint64_t(gk)];
        }
        tg.s_tile[local_dv * kGdnTileDk + lane] = s_val;
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
      mm.run(tZ, tS, ct_acc);
#else
      #pragma unroll
      for (uint32_t kk = 0u; kk < kGdnTileDk; kk += 8u) {
        simdgroup_float8x8 a_blk;
        simdgroup_load(a_blk, &tg.z_tile[sg_m * 8u * kGdnTileDk + kk], kGdnTileDk, ulong2(0, 0), false);
        #pragma unroll
        for (uint32_t tn = 0u; tn < 2u; ++tn) {
          simdgroup_float8x8 b_blk;
          simdgroup_load(
              b_blk, &tg.s_tile[(sg_n * 16u + tn * 8u) * kGdnTileDk + kk], kGdnTileDk, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_blk[tn], a_blk, b_blk, acc_blk[tn]);
        }
      }
#endif

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store directly (split_k == 1) or lock-free partial (split_k > 1).
#if MTPLX_HAS_METAL4_MPP
    #pragma unroll
    for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t local_dv = uint32_t(coord[0]);
        const uint32_t local_m = uint32_t(coord[1]);
        if (local_m < m_valid && local_dv < dv_valid) {
          const uint32_t node_i = node_base + local_m;
          const float y_total = ct_acc[i] + tg.y_anc[local_m * kGdnTileDv + local_dv];
          const uint64_t out_off =
              v_batch_off + (uint64_t(node_i) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
              uint64_t(dv_base + local_dv);
          if (split_k == 1u) {
            out_buf[out_off] = y_total;
          } else {
            out_partials[split_base_off + out_off] = y_total;
          }
        }
      }
    }
#else
    #pragma unroll
    for (uint32_t tn = 0u; tn < 2u; ++tn) {
      simdgroup_store(
          acc_blk[tn],
          &tg.z_tile[sg_m * 8u * kGdnTileDv + sg_n * 16u + tn * 8u],
          kGdnTileDv,
          ulong2(0, 0),
          false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = lid; idx < m_valid * kGdnTileDv; idx += 128u) {
      const uint32_t local_m = idx / kGdnTileDv;
      const uint32_t local_dv = idx - local_m * kGdnTileDv;
      if (local_dv < dv_valid) {
        const uint32_t node_i = node_base + local_m;
        const float y_total = tg.z_tile[idx] + tg.y_anc[idx];
        const uint64_t out_off =
            v_batch_off + (uint64_t(node_i) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
            uint64_t(dv_base + local_dv);
        if (split_k == 1u) {
          out_buf[out_off] = y_total;
        } else {
          out_partials[split_base_off + out_off] = y_total;
        }
      }
    }
#endif
    return;
  }

  // Unbounded Dk > 256 fallback (up to Dk=1024 per node, zero shape fence).
  if (desc.dk <= 1024u) {
    const uint32_t d_per_split = (desc.dk + split_k - 1u) / split_k;
    const uint32_t d_begin = k_split * d_per_split;
    const uint32_t d_end = min(desc.dk, d_begin + d_per_split);

    for (uint32_t local_m = 0u; local_m < m_valid; ++local_m) {
      const uint32_t node_i = node_base + local_m;
      const uint64_t q_off =
          qk_batch_off + (uint64_t(node_i) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
      for (uint32_t d = lid; d < desc.dk; d += 128u) {
        tg.s_tile[d] = q_buf[q_off + uint64_t(d)] * q_scale;
      }
      if (lid < kGdnTileDv) {
        tg.y_anc[lid] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      int32_t curr = int32_t(node_i);
      uint32_t steps = 0u;
      while (curr >= 0 && uint32_t(curr) < desc.num_nodes && steps < desc.num_nodes) {
        const uint32_t j = uint32_t(curr);
        const uint64_t k_off =
            qk_batch_off + (uint64_t(j) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
        const uint64_t g_off =
            gate_batch_off + uint64_t(j) * uint64_t(desc.num_heads) + uint64_t(hv);

        float local_dot = 0.0f;
        for (uint32_t d = lid; d < desc.dk; d += 128u) {
          local_dot = fma(k_buf[k_off + uint64_t(d)], tg.s_tile[d], local_dot);
        }
        const float sg_dot = simd_sum(local_dot);
        if (lane == 0u) {
          tg.z_tile[sg] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dot_kz = tg.z_tile[0] + tg.z_tile[1] + tg.z_tile[2] + tg.z_tile[3];
        const float c_j = beta_buf[g_off] * dot_kz;
        const float dec_j = decay_buf[g_off];

        if (k_split == 0u && lid < dv_valid) {
          const uint64_t v_off =
              v_batch_off + (uint64_t(j) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
              uint64_t(dv_base + lid);
          tg.y_anc[lid] = fma(c_j, v_buf[v_off], tg.y_anc[lid]);
        }

        for (uint32_t d = lid; d < desc.dk; d += 128u) {
          tg.s_tile[d] = dec_j * (tg.s_tile[d] - c_j * k_buf[k_off + uint64_t(d)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        curr = parent_idx[j];
        ++steps;
      }

      for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t local_dv = sg * 8u + r;
        if (local_dv < dv_valid) {
          const uint64_t s_row = s_head_off + uint64_t(dv_base + local_dv) * uint64_t(desc.dk);
          float acc = 0.0f;
          for (uint32_t d = d_begin + lane; d < d_end; d += 32u) {
            acc = fma(s_base[s_row + uint64_t(d)], tg.s_tile[d], acc);
          }
          const float y_base = simd_sum(acc);
          if (lane == 0u) {
            const uint64_t out_off =
                v_batch_off + (uint64_t(node_i) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
                uint64_t(dv_base + local_dv);
            const float y_total = y_base + tg.y_anc[local_dv];
            if (split_k == 1u) {
              out_buf[out_off] = y_total;
            } else {
              out_partials[split_base_off + out_off] = y_total;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Lock-Free Split-Dk Reduction for mtplx_gdn_tree_step (split_k > 1)
//
// Grid: 1D over total output elements B * W * Hv * Dv.
// ---------------------------------------------------------------------------
kernel void mtplx_gdn_tree_reduce(
    const device float* out_partials [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant MtplxGdnTreeDesc& desc [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint64_t total_elems =
      uint64_t(desc.batch_size) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  if (uint64_t(gid) >= total_elems) {
    return;
  }
  const uint32_t split_k = max(desc.split_k, 1u);
  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * total_elems + uint64_t(gid)];
  }
  out_buf[gid] = sum;
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact Accepted-Path GDN State Commit
// Advances S_base[B, Hv, Dv, Dk] strictly along accepted_row_ids[b, 0..n_accepted[b]-1].
// Zero state writes on rejected branches or when n_accepted[b] == 0.
//
// Grid:
//   tgid.x : b * Hv + hv in [0, B * Hv)
//   tgid.y : Dv block    in [0, ceil(Dv / 4)) (e.g. 512-1024 TGs -> saturates M5 Ultra)
// Threadgroup: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_gdn_commit_path(
    device float* s_state [[buffer(0)]],
    const device float* k_buf [[buffer(1)]],
    const device float* v_buf [[buffer(2)]],
    const device float* decay_buf [[buffer(3)]],
    const device float* beta_buf [[buffer(4)]],
    const device int32_t* accepted_row_ids [[buffer(5)]],
    const device uint32_t* n_accepted_buf [[buffer(6)]],
    constant MtplxGdnTreeDesc& desc [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  if (head_flat >= total_heads || desc.num_heads == 0u || desc.num_k_heads == 0u) {
    return;
  }

  const uint32_t b = head_flat / desc.num_heads;
  const uint32_t n_acc = n_accepted_buf[b];
  if (n_acc == 0u) {
    return;
  }

  const uint32_t hv = head_flat - b * desc.num_heads;
  const uint32_t hk = (hv * desc.num_k_heads) / desc.num_heads;
  const uint32_t v_idx = tgid.y * 4u + sg;
  if (v_idx >= desc.dv) {
    return;
  }

  const uint64_t s_row_off =
      (uint64_t(head_flat) * uint64_t(desc.dv) + uint64_t(v_idx)) * uint64_t(desc.dk);
  const uint64_t k_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_k_heads) * uint64_t(desc.dk);
  const uint64_t v_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  const uint64_t gate_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads);
  const uint64_t acc_id_off = uint64_t(b) * uint64_t(desc.max_accepted);

  if (desc.dk <= kGdnMaxRegChunks * 32u) {
    const uint32_t num_chunks = (desc.dk + 31u) >> 5;
    float s_reg[kGdnMaxRegChunks];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      s_reg[c] = (d < desc.dk) ? s_state[s_row_off + uint64_t(d)] : 0.0f;
    }

    for (uint32_t step = 0u; step < n_acc; ++step) {
      const int32_t raw_node = accepted_row_ids[acc_id_off + uint64_t(step)];
      if (raw_node < 0 || uint32_t(raw_node) >= desc.num_nodes) {
        break;
      }
      const uint32_t node = uint32_t(raw_node);
      const uint64_t k_off =
          k_batch_off + (uint64_t(node) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
      const uint64_t g_off =
          gate_batch_off + uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv);
      const uint64_t v_off =
          v_batch_off + (uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
          uint64_t(v_idx);

      const float dec = decay_buf[g_off];
      const float bet = beta_buf[g_off];
      const float v_target = v_buf[v_off];

      float v_hat_lane = 0.0f;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = c * 32u + lane;
        if (d < desc.dk) {
          s_reg[c] *= dec;
          v_hat_lane = fma(s_reg[c], k_buf[k_off + uint64_t(d)], v_hat_lane);
        }
      }
      const float v_hat = simd_sum(v_hat_lane);
      const float delta = bet * (v_target - v_hat);

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = c * 32u + lane;
        if (d < desc.dk) {
          s_reg[c] = fma(delta, k_buf[k_off + uint64_t(d)], s_reg[c]);
        }
      }
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      if (d < desc.dk) {
        s_state[s_row_off + uint64_t(d)] = s_reg[c];
      }
    }
    return;
  }

  // Unbounded Dk > 256 in-place state update.
  for (uint32_t step = 0u; step < n_acc; ++step) {
    const int32_t raw_node = accepted_row_ids[acc_id_off + uint64_t(step)];
    if (raw_node < 0 || uint32_t(raw_node) >= desc.num_nodes) {
      break;
    }
    const uint32_t node = uint32_t(raw_node);
    const uint64_t k_off =
        k_batch_off + (uint64_t(node) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
    const uint64_t g_off =
        gate_batch_off + uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv);
    const uint64_t v_off =
        v_batch_off + (uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
        uint64_t(v_idx);

    const float dec = decay_buf[g_off];
    const float bet = beta_buf[g_off];
    const float v_target = v_buf[v_off];

    float v_hat_lane = 0.0f;
    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      const float s_dec = s_state[s_row_off + uint64_t(d)] * dec;
      s_state[s_row_off + uint64_t(d)] = s_dec;
      v_hat_lane = fma(s_dec, k_buf[k_off + uint64_t(d)], v_hat_lane);
    }
    const float v_hat = simd_sum(v_hat_lane);
    const float delta = bet * (v_target - v_hat);

    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      s_state[s_row_off + uint64_t(d)] =
          fma(delta, k_buf[k_off + uint64_t(d)], s_state[s_row_off + uint64_t(d)]);
    }
  }
}
