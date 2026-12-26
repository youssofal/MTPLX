// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_affine_panel.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _PANEL_TG_STRUCT

constant constexpr uint32_t kPanelBM = 32u;
constant constexpr uint32_t kPanelBN = 64u;
constant constexpr uint32_t kPanelBK = 32u;
constant constexpr uint32_t kPanelNumSGs = 4u;

#if MTPLX_HAS_METAL4_MPP
struct V3MoePanelTg {
  mtplx_io_t x[kPanelBM * kPanelBK];     // 2,048 B
  uint8_t q[kPanelBN * kPanelBK];        // 2,048 B (exact unsigned codes [0..255])
  float x_sum[kPanelBM];                 //   128 B
  float scale[kPanelBN];                 //   256 B
  float bias[kPanelBN];                  //   256 B
};                                       // Total = 4,736 B (4.625 KiB <= 18 KiB)
#else
struct V3MoePanelTg {
  mtplx_sg_elem_t x[kPanelBM * kPanelBK];  // 2,048 B (16-bit) or 4,096 B (M1/M2 BF16->FP32)
  mtplx_sg_elem_t q[kPanelBN * kPanelBK];  // 4,096 B (16-bit) or 8,192 B (M1/M2 BF16->FP32)
  float c8x8[kPanelNumSGs * 64u];          // 1,024 B (per-simdgroup 8x8 FP32 staging)
  float x_sum[kPanelBM];                   //   128 B
  float scale[kPanelBN];                   //   256 B
  float bias[kPanelBN];                    //   256 B
};                                         // Total = 7,808 B (7.625 KiB) or 13,952 B (13.625 KiB) <= 18 KiB
#endif

static_assert(sizeof(V3MoePanelTg) <= kMoePanelMaxTgBytes,
              "v3_affine_panel exceeded 18 KiB threadgroup memory ceiling");

// END _PANEL_TG_STRUCT

// MARK: - _PANEL_LINEAR_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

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
  const bool x_per_pick = (desc.flags & 2u) != 0u;

  const uint64_t w_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(packed_k);
  const uint64_t sb_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(num_groups);

  threadgroup V3MoePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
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
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kPanelBK) {
    const uint32_t g = k0 / desc.group_size;

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t x_row_idx = x_per_pick ? pick : (pick / desc.top_k);
        const uint32_t x_row_limit = x_per_pick ? total_picks : desc.num_rows;
        const uint32_t gk = k0 + lane;
        if (x_row_idx < x_row_limit && gk < k_end) {
          x_val = float(x[uint64_t(x_row_idx) * uint64_t(desc.hidden_dim) + uint64_t(gk)]);
        }
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[local_m * kPanelBK + lane] = mtplx_io_t(x_val);
#else
      tg.x[local_m * kPanelBK + lane] = mtplx_sg_elem_t(x_val);
#endif
      const float row_sum = simd_sum(x_val);
      if (lane == 0u) {
        tg.x_sum[local_m] = row_sum;
      }
    }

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
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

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
          mtplx_sg8x8_t a_blk;
          mtplx_sg8x8_t b_blk;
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
#if MTPLX_SPLIT_OUT == 0
        if (apply_router) {
          val *= router_weights[pick];
        }
        out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(val);
#else
        const uint64_t p_off =
            (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
            uint64_t(gn);
        out[p_off] = val;
#endif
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
#if MTPLX_SPLIT_OUT == 0
          if (apply_router) {
            val *= router_weights[pick];
          }
          out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(val);
#else
          const uint64_t p_off =
              (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
              uint64_t(gn);
          out[p_off] = val;
#endif
        }
      }
    }
  }
#endif

// END _PANEL_LINEAR_BODY

// MARK: - _PANEL_SPLITK_REDUCE_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t pick = thread_position_in_grid.y;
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
  out[elem_off] = mtplx_io_t(sum);

// END _PANEL_SPLITK_REDUCE_BODY

// MARK: - _PANEL_GATE_UP_SWIGLU_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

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

  threadgroup V3MoePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kPanelBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kPanelBK], extents<int, 32, 32>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_gate = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_up   = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();

  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      ct_gate[i] = 0.0f;
      ct_up[i] = 0.0f;
    }
  }
#else
  float gate_reg[2][4][2];
  float up_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      gate_reg[tm][tn][0] = 0.0f;
      gate_reg[tm][tn][1] = 0.0f;
      up_reg[tm][tn][0] = 0.0f;
      up_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kPanelBK) {
    const uint32_t g = k0 / desc.group_size;

    // Load X tile & compute row sums ONCE for both gate and up!
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t row_idx = pick / desc.top_k;
        const uint32_t gk = k0 + lane;
        if (row_idx < desc.num_rows && gk < k_end) {
          x_val = float(x[uint64_t(row_idx) * uint64_t(desc.hidden_dim) + uint64_t(gk)]);
        }
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[local_m * kPanelBK + lane] = mtplx_io_t(x_val);
#else
      tg.x[local_m * kPanelBK + lane] = mtplx_sg_elem_t(x_val);
#endif
      const float row_sum = simd_sum(x_val);
      if (lane == 0u) {
        tg.x_sum[local_m] = row_sum;
      }
    }

    // Pass A: Gate weights into tg.q
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = gate_w + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(gate_s[sb_idx]);
          tg.bias[local_n] = float(gate_b[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
      if (ct_gate.is_valid_element(i)) {
        const auto coord = ct_gate.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        ct_gate[i] = fma(tg.scale[local_n], ct_tile[i], ct_gate[i] + tg.bias[local_n] * tg.x_sum[local_m]);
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
          mtplx_sg8x8_t a_blk, b_blk;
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
          gate_reg[tm][tn][e] = fma(
              tg.scale[local_n], tg.c8x8[sg * 64u + flat],
              gate_reg[tm][tn][e] + tg.bias[local_n] * tg.x_sum[local_m]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: Up weights into same tg.q (reusing tg.x and tg.x_sum!)
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = up_w + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(up_s[sb_idx]);
          tg.bias[local_n] = float(up_b[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_up.get_capacity(); ++i) {
      if (ct_up.is_valid_element(i)) {
        const auto coord = ct_up.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        ct_up[i] = fma(tg.scale[local_n], ct_tile[i], ct_up[i] + tg.bias[local_n] * tg.x_sum[local_m]);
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
          mtplx_sg8x8_t a_blk, b_blk;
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
          up_reg[tm][tn][e] = fma(
              tg.scale[local_n], tg.c8x8[sg * 64u + flat],
              up_reg[tm][tn][e] + tg.bias[local_n] * tg.x_sum[local_m]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: fused silu(gate) * up (split_k == 1) or lock-free FP32 gate/up partials (split_k > 1).
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      const auto coord = ct_gate.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t gn = n_tile_start + local_n;
        const float gv = ct_gate[i];
        const float uv = ct_up[i];
#if MTPLX_SPLIT_OUT == 0
        const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
        out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);
#else
        const uint64_t base =
            ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
            uint64_t(desc.intermediate_dim) + uint64_t(gn);
        out[base] = gv;
        out[base + uint64_t(desc.intermediate_dim)] = uv;
#endif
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
          const float gv = gate_reg[tm][tn][e];
          const float uv = up_reg[tm][tn][e];
#if MTPLX_SPLIT_OUT == 0
          const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
          out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);
#else
          const uint64_t base =
              ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
              uint64_t(desc.intermediate_dim) + uint64_t(gn);
          out[base] = gv;
          out[base + uint64_t(desc.intermediate_dim)] = uv;
#endif
        }
      }
    }
  }
#endif

// END _PANEL_GATE_UP_SWIGLU_BODY

// MARK: - _SWIGLU_SPLITK_REDUCE_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t pick = thread_position_in_grid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || pick >= total_picks) {
    return;
  }
  const uint64_t split_stride = uint64_t(total_picks) * 2u * uint64_t(desc.intermediate_dim);
  const uint64_t pick_off = uint64_t(pick) * 2u * uint64_t(desc.intermediate_dim) + uint64_t(gn);
  float gv = 0.0f;
  float uv = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    const uint64_t base = uint64_t(s) * split_stride + pick_off;
    gv += out_partials[base];
    uv += out_partials[base + uint64_t(desc.intermediate_dim)];
  }
  const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
  out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);

// END _SWIGLU_SPLITK_REDUCE_BODY

// MARK: - _DECODE_GATE_UP_SWIGLU_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t pick = tgid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  if (pick >= total_picks || k_split >= split_k) {
    return;
  }

  const uint32_t gn = tgid.x * 2u + sg;
  if (gn >= desc.intermediate_dim) {
    return;
  }

  const uint32_t row_idx = pick / desc.top_k;
  const uint32_t expert_id = uint32_t(topk_expert_ids[pick]);
  if (expert_id >= desc.num_experts || row_idx >= desc.num_rows) {
    return;
  }

  const uint32_t packed_k = (desc.hidden_dim * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = desc.hidden_dim / uint32_t(GS);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  const device mtplx_io_t* x_row = x + uint64_t(row_idx) * uint64_t(desc.hidden_dim);
  const uint64_t w_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(packed_k);
  const uint64_t sb_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(num_groups);

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (BITS == 4) {
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gate_w + w_base);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(up_w + w_base);
    const uint32_t w2_begin = k_begin >> 4;
    const uint32_t w2_end = k_end >> 4;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 4;
      const uint32_t g = k0 / uint32_t(GS);
      const uint2 gw = gw2[wi];
      const uint2 uw = uw2[wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      const float4 x0 = mtplx_load4_f32(x_row + k0);
      const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
      const float4 x2 = mtplx_load4_f32(x_row + k0 + 8u);
      const float4 x3 = mtplx_load4_f32(x_row + k0 + 12u);

      const float4 gw0 = fma(float4(float(gw.x & 0xFu), float((gw.x >> 4) & 0xFu), float((gw.x >> 8) & 0xFu), float((gw.x >> 12) & 0xFu)), gs, gb);
      const float4 gw1 = fma(float4(float((gw.x >> 16) & 0xFu), float((gw.x >> 20) & 0xFu), float((gw.x >> 24) & 0xFu), float((gw.x >> 28) & 0xFu)), gs, gb);
      const float4 gw2v = fma(float4(float(gw.y & 0xFu), float((gw.y >> 4) & 0xFu), float((gw.y >> 8) & 0xFu), float((gw.y >> 12) & 0xFu)), gs, gb);
      const float4 gw3 = fma(float4(float((gw.y >> 16) & 0xFu), float((gw.y >> 20) & 0xFu), float((gw.y >> 24) & 0xFu), float((gw.y >> 28) & 0xFu)), gs, gb);

      const float4 uw0 = fma(float4(float(uw.x & 0xFu), float((uw.x >> 4) & 0xFu), float((uw.x >> 8) & 0xFu), float((uw.x >> 12) & 0xFu)), us, ub);
      const float4 uw1 = fma(float4(float((uw.x >> 16) & 0xFu), float((uw.x >> 20) & 0xFu), float((uw.x >> 24) & 0xFu), float((uw.x >> 28) & 0xFu)), us, ub);
      const float4 uw2v = fma(float4(float(uw.y & 0xFu), float((uw.y >> 4) & 0xFu), float((uw.y >> 8) & 0xFu), float((uw.y >> 12) & 0xFu)), us, ub);
      const float4 uw3 = fma(float4(float((uw.y >> 16) & 0xFu), float((uw.y >> 20) & 0xFu), float((uw.y >> 24) & 0xFu), float((uw.y >> 28) & 0xFu)), us, ub);

      g_acc += dot(x0, gw0) + dot(x1, gw1) + dot(x2, gw2v) + dot(x3, gw3);
      u_acc += dot(x0, uw0) + dot(x1, uw1) + dot(x2, uw2v) + dot(x3, uw3);
    }
  } else if (BITS == 8) {
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gate_w + w_base);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(up_w + w_base);
    const uint32_t w2_begin = k_begin >> 3;
    const uint32_t w2_end = k_end >> 3;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 3;
      const uint32_t g = k0 / uint32_t(GS);
      const uint2 gw = gw2[wi];
      const uint2 uw = uw2[wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      const float4 x0 = mtplx_load4_f32(x_row + k0);
      const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
      const float4 gw0 = fma(float4(float(gw.x & 0xFFu), float((gw.x >> 8) & 0xFFu), float((gw.x >> 16) & 0xFFu), float((gw.x >> 24) & 0xFFu)), gs, gb);
      const float4 gw1 = fma(float4(float(gw.y & 0xFFu), float((gw.y >> 8) & 0xFFu), float((gw.y >> 16) & 0xFFu), float((gw.y >> 24) & 0xFFu)), gs, gb);
      const float4 uw0 = fma(float4(float(uw.x & 0xFFu), float((uw.x >> 8) & 0xFFu), float((uw.x >> 16) & 0xFFu), float((uw.x >> 24) & 0xFFu)), us, ub);
      const float4 uw1 = fma(float4(float(uw.y & 0xFFu), float((uw.y >> 8) & 0xFFu), float((uw.y >> 16) & 0xFFu), float((uw.y >> 24) & 0xFFu)), us, ub);
      g_acc += dot(x0, gw0) + dot(x1, gw1);
      u_acc += dot(x0, uw0) + dot(x1, uw1);
    }
  } else {
    const device uint32_t* gwp = gate_w + w_base;
    const device uint32_t* uwp = up_w + w_base;
    for (uint32_t gk = k_begin + lane; gk < k_end; gk += 32u) {
      const uint32_t g = gk / uint32_t(GS);
      const float xv = float(x_row[gk]);
      const float gq = float(unpack_affine_q(gwp, gk, uint32_t(BITS)));
      const float uq = float(unpack_affine_q(uwp, gk, uint32_t(BITS)));
      g_acc = fma(xv, fma(float(gate_s[sb_base + g]), gq, float(gate_b[sb_base + g])), g_acc);
      u_acc = fma(xv, fma(float(up_s[sb_base + g]), uq, float(up_b[sb_base + g])), u_acc);
    }
  }

  g_acc = simd_sum(g_acc);
  u_acc = simd_sum(u_acc);

  if (lane == 0u) {
#if MTPLX_SPLIT_OUT == 0
    const float sv = (g_acc / (1.0f + metal::exp(-g_acc))) * u_acc;
    out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(sv);
#else
    const uint64_t base =
        ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
        uint64_t(desc.intermediate_dim);
    out[base + uint64_t(gn)] = g_acc;
    out[base + uint64_t(desc.intermediate_dim) + uint64_t(gn)] = u_acc;
#endif
  }

// END _DECODE_GATE_UP_SWIGLU_BODY

// MARK: - _DECODE_DOWN_REDUCE_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m = tgid.y;
  if (m >= desc.num_rows || k_split >= split_k) {
    return;
  }

  // Note: for down projection, desc.hidden_dim == I (input K) and desc.intermediate_dim == H (output N).
  const uint32_t gn = tgid.x * 2u + sg;
  if (gn >= desc.intermediate_dim) {
    return;
  }

  const uint32_t packed_k = (desc.hidden_dim * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = desc.hidden_dim / uint32_t(GS);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  float row_acc = 0.0f;

  // Linear accumulation across all top_k experts -> SINGLE simd_sum at the end!
  for (uint32_t slot = 0u; slot < desc.top_k; ++slot) {
    const uint32_t pick = m * desc.top_k + slot;
    const uint32_t expert_id = uint32_t(topk_expert_ids[pick]);
    if (expert_id >= desc.num_experts) {
      continue;
    }
    const float rw = ((desc.flags & 1u) != 0u) ? router_weights[pick] : 1.0f;
    const device mtplx_io_t* x_row = routed_h + uint64_t(pick) * uint64_t(desc.hidden_dim);
    const uint64_t w_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(packed_k);
    const uint64_t sb_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(num_groups);

    float slot_acc = 0.0f;

    if (BITS == 4) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_begin = k_begin >> 4;
      const uint32_t w2_end = k_end >> 4;
      for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 4;
        const uint32_t g = k0 / uint32_t(GS);
        const uint2 dw = dw2[wi];
        const float ds = float(down_s[sb_base + g]);
        const float db = float(down_b[sb_base + g]);
        const float4 x0 = mtplx_load4_f32(x_row + k0);
        const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
        const float4 x2 = mtplx_load4_f32(x_row + k0 + 8u);
        const float4 x3 = mtplx_load4_f32(x_row + k0 + 12u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFu), float((dw.x >> 4) & 0xFu), float((dw.x >> 8) & 0xFu), float((dw.x >> 12) & 0xFu)), ds, db);
        const float4 dw1 = fma(float4(float((dw.x >> 16) & 0xFu), float((dw.x >> 20) & 0xFu), float((dw.x >> 24) & 0xFu), float((dw.x >> 28) & 0xFu)), ds, db);
        const float4 dw2v = fma(float4(float(dw.y & 0xFu), float((dw.y >> 4) & 0xFu), float((dw.y >> 8) & 0xFu), float((dw.y >> 12) & 0xFu)), ds, db);
        const float4 dw3 = fma(float4(float((dw.y >> 16) & 0xFu), float((dw.y >> 20) & 0xFu), float((dw.y >> 24) & 0xFu), float((dw.y >> 28) & 0xFu)), ds, db);
        slot_acc += dot(x0, dw0) + dot(x1, dw1) + dot(x2, dw2v) + dot(x3, dw3);
      }
    } else if (BITS == 8) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_begin = k_begin >> 3;
      const uint32_t w2_end = k_end >> 3;
      for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = k0 / uint32_t(GS);
        const uint2 dw = dw2[wi];
        const float ds = float(down_s[sb_base + g]);
        const float db = float(down_b[sb_base + g]);
        const float4 x0 = mtplx_load4_f32(x_row + k0);
        const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFFu), float((dw.x >> 8) & 0xFFu), float((dw.x >> 16) & 0xFFu), float((dw.x >> 24) & 0xFFu)), ds, db);
        const float4 dw1 = fma(float4(float(dw.y & 0xFFu), float((dw.y >> 8) & 0xFFu), float((dw.y >> 16) & 0xFFu), float((dw.y >> 24) & 0xFFu)), ds, db);
        slot_acc += dot(x0, dw0) + dot(x1, dw1);
      }
    } else {
      const device uint32_t* dwp = down_w + w_base;
      for (uint32_t gk = k_begin + lane; gk < k_end; gk += 32u) {
        const uint32_t g = gk / uint32_t(GS);
        const float xv = float(x_row[gk]);
        const float qv = float(unpack_affine_q(dwp, gk, uint32_t(BITS)));
        slot_acc = fma(xv, fma(float(down_s[sb_base + g]), qv, float(down_b[sb_base + g])), slot_acc);
      }
    }

    row_acc = fma(rw, slot_acc, row_acc);
  }

  row_acc = simd_sum(row_acc);

  if (lane == 0u) {
#if MTPLX_SPLIT_OUT == 0
    const uint64_t off = uint64_t(m) * uint64_t(desc.intermediate_dim) + uint64_t(gn);
    if ((desc.flags & 4u) != 0u) {
      row_acc += float(residual[off]);
    }
    out[off] = mtplx_io_t(row_acc);
#else
    const uint64_t p_base =
        (uint64_t(k_split) * uint64_t(desc.num_rows) + uint64_t(m)) * uint64_t(desc.intermediate_dim);
    out[p_base + uint64_t(gn)] = row_acc;
#endif
  }

// END _DECODE_DOWN_REDUCE_BODY

// MARK: - _DOWN_SPLITK_REDUCE_BODY

  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t m = thread_position_in_grid.y;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || m >= desc.num_rows) {
    return;
  }
  const uint64_t split_stride = uint64_t(desc.num_rows) * uint64_t(desc.intermediate_dim);
  const uint64_t elem_off = uint64_t(m) * uint64_t(desc.intermediate_dim) + uint64_t(gn);
  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  if ((desc.flags & 4u) != 0u) {
    sum += float(residual[elem_off]);
  }
  out[elem_off] = mtplx_io_t(sum);

// END _DOWN_SPLITK_REDUCE_BODY
