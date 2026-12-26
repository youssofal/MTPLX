// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_gdn_tree.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _build_gdn_header.commit_adapter

template <typename PtrS, typename PtrK, typename PtrV, typename PtrDec,
          typename PtrBet, typename PtrAcc, typename PtrNAcc>
inline void mtplx_gdn_commit_path_functional(
    PtrS s_base,
    PtrK k_buf,
    PtrV v_buf,
    PtrDec decay_buf,
    PtrBet beta_buf,
    PtrAcc accepted_row_ids,
    PtrNAcc n_accepted_buf,
    device float* s_out,
    thread const MtplxGdnTreeDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  if (head_flat >= total_heads || desc.num_heads == 0u || desc.num_k_heads == 0u) {
    return;
  }

  const uint32_t b = head_flat / desc.num_heads;
  const uint32_t hv = head_flat - b * desc.num_heads;
  const uint32_t hk = (hv * desc.num_k_heads) / desc.num_heads;
  const uint32_t v_idx = tgid.y * 4u + sg;
  if (v_idx >= desc.dv) {
    return;
  }

  const uint64_t s_row_off =
      (uint64_t(head_flat) * uint64_t(desc.dv) + uint64_t(v_idx)) * uint64_t(desc.dk);
  const uint32_t n_acc = n_accepted_buf[b];
  if (n_acc == 0u) {
    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      s_out[s_row_off + uint64_t(d)] = s_base[s_row_off + uint64_t(d)];
    }
    return;
  }

  const uint64_t k_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_k_heads) * uint64_t(desc.dk);
  const uint64_t v_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  const uint64_t gate_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads);
  const uint64_t acc_id_off = uint64_t(b) * uint64_t(desc.max_accepted);

  if (desc.dk <= kGdnMaxRegChunks * 32u) {
    const uint32_t num_chunks = (desc.dk + 31u) >> 5;
    const bool contiguous_lanes = (desc.dk & 31u) == 0u;
    float s_reg[kGdnMaxRegChunks];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
      s_reg[c] = (d < desc.dk) ? s_base[s_row_off + uint64_t(d)] : 0.0f;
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
        const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
        if (d < desc.dk) {
          s_reg[c] = s_reg[c] * dec;
          v_hat_lane += s_reg[c] * k_buf[k_off + uint64_t(d)];
        }
      }
      const float v_hat = simd_sum(v_hat_lane);
      const float delta = (v_target - v_hat) * bet;

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
        if (d < desc.dk) {
          s_reg[c] = s_reg[c] + k_buf[k_off + uint64_t(d)] * delta;
        }
      }
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
      if (d < desc.dk) {
        s_out[s_row_off + uint64_t(d)] = s_reg[c];
      }
    }
    return;
  }

  // Unbounded Dk > 256 path: initialize s_out from s_base then replay in-place.
  for (uint32_t d = lane; d < desc.dk; d += 32u) {
    s_out[s_row_off + uint64_t(d)] = s_base[s_row_off + uint64_t(d)];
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
    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      const float s_dec = s_out[s_row_off + uint64_t(d)] * dec;
      s_out[s_row_off + uint64_t(d)] = s_dec;
      v_hat_lane = fma(s_dec, k_buf[k_off + uint64_t(d)], v_hat_lane);
    }
    const float v_hat = simd_sum(v_hat_lane);
    const float delta = bet * (v_target - v_hat);

    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      s_out[s_row_off + uint64_t(d)] =
          fma(delta, k_buf[k_off + uint64_t(d)], s_out[s_row_off + uint64_t(d)]);
    }
  }
}

template <typename PtrDesc>
inline MtplxGdnTreeDesc unpack_gdn_desc(PtrDesc d) {
  MtplxGdnTreeDesc desc;
  desc.batch_size = d[0];
  desc.num_heads = d[1];
  desc.num_k_heads = d[2];
  desc.dv = d[3];
  desc.dk = d[4];
  desc.num_nodes = d[5];
  desc.max_accepted = d[6];
  desc.flags = d[7];
  desc.split_k = d[8];
  desc._pad0 = 0u;
  desc._pad1 = 0u;
  desc._pad2 = 0u;
  return desc;
}

// END _build_gdn_header.commit_adapter
