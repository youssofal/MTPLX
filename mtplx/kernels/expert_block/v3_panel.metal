// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_panel.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _DECODE_DOWN_SHARED_BODY

  const V3DownSharedDesc desc = *reinterpret_cast<const device V3DownSharedDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t m = tgid.y;
  const uint32_t gn = tgid.x * 2u + sg;
  if (m >= desc.M || gn >= desc.N) {
    return;
  }

  const uint32_t r_packed_k = (desc.routed_K * uint32_t(R_BITS)) >> 5;
  const uint32_t r_num_groups = desc.routed_K / uint32_t(R_GS);
  float row_acc = 0.0f;

  // 1. Routed expert down projections weighted by router_weights.
  for (uint32_t slot = 0u; slot < desc.top_k; ++slot) {
    const uint32_t pick = m * desc.top_k + slot;
    const uint32_t expert_id = uint32_t(topk_expert_ids[pick]);
    if (expert_id >= desc.num_experts) {
      continue;
    }
    const float rw = float(router_weights[pick]);
    const device mtplx_io_t* x_row = routed_h + uint64_t(pick) * uint64_t(desc.routed_K);
    const uint64_t w_base = (uint64_t(expert_id) * uint64_t(desc.N) + uint64_t(gn)) * uint64_t(r_packed_k);
    const uint64_t sb_base = (uint64_t(expert_id) * uint64_t(desc.N) + uint64_t(gn)) * uint64_t(r_num_groups);
    float slot_acc = 0.0f;

    if (R_BITS == 4) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_end = desc.routed_K >> 4;
      for (uint32_t wi = lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 4;
        const uint32_t g = (R_GS == 64) ? (k0 >> 6) : (k0 >> 5);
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
    } else if (R_BITS == 8) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_end = desc.routed_K >> 3;
      for (uint32_t wi = lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = (R_GS == 64) ? (k0 >> 6) : (k0 >> 5);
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
      for (uint32_t gk = lane; gk < desc.routed_K; gk += 32u) {
        const uint32_t g = gk / uint32_t(R_GS);
        const float xv = float(x_row[gk]);
        const float qv = float(unpack_affine_q(dwp, gk, uint32_t(R_BITS)));
        slot_acc = fma(xv, fma(float(down_s[sb_base + g]), qv, float(down_b[sb_base + g])), slot_acc);
      }
    }
    row_acc = fma(rw, slot_acc, row_acc);
  }

  // 2. Fused shared expert down projection * sigmoid(shared_logit[m]) in the same launch.
  {
    const uint32_t s_packed_k = (desc.shared_K * uint32_t(S_BITS)) >> 5;
    const uint32_t s_num_groups = desc.shared_K / uint32_t(S_GS);
    const device mtplx_io_t* sx_row = shared_h + uint64_t(m) * uint64_t(desc.shared_K);
    const uint64_t sw_base = uint64_t(gn) * uint64_t(s_packed_k);
    const uint64_t ssb_base = uint64_t(gn) * uint64_t(s_num_groups);
    float shared_acc = 0.0f;

    if (S_BITS == 4) {
      const device uint2* sdw2 = reinterpret_cast<const device uint2*>(sd_w + sw_base);
      const uint32_t w2_end = desc.shared_K >> 4;
      for (uint32_t wi = lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 4;
        const uint32_t g = (S_GS == 64) ? (k0 >> 6) : (k0 >> 5);
        const uint2 dw = sdw2[wi];
        const float ds = float(sd_s[ssb_base + g]);
        const float db = float(sd_b[ssb_base + g]);
        const float4 x0 = mtplx_load4_f32(sx_row + k0);
        const float4 x1 = mtplx_load4_f32(sx_row + k0 + 4u);
        const float4 x2 = mtplx_load4_f32(sx_row + k0 + 8u);
        const float4 x3 = mtplx_load4_f32(sx_row + k0 + 12u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFu), float((dw.x >> 4) & 0xFu), float((dw.x >> 8) & 0xFu), float((dw.x >> 12) & 0xFu)), ds, db);
        const float4 dw1 = fma(float4(float((dw.x >> 16) & 0xFu), float((dw.x >> 20) & 0xFu), float((dw.x >> 24) & 0xFu), float((dw.x >> 28) & 0xFu)), ds, db);
        const float4 dw2v = fma(float4(float(dw.y & 0xFu), float((dw.y >> 4) & 0xFu), float((dw.y >> 8) & 0xFu), float((dw.y >> 12) & 0xFu)), ds, db);
        const float4 dw3 = fma(float4(float((dw.y >> 16) & 0xFu), float((dw.y >> 20) & 0xFu), float((dw.y >> 24) & 0xFu), float((dw.y >> 28) & 0xFu)), ds, db);
        shared_acc += dot(x0, dw0) + dot(x1, dw1) + dot(x2, dw2v) + dot(x3, dw3);
      }
    } else if (S_BITS == 8) {
      const device uint2* sdw2 = reinterpret_cast<const device uint2*>(sd_w + sw_base);
      const uint32_t w2_end = desc.shared_K >> 3;
      for (uint32_t wi = lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = (S_GS == 64) ? (k0 >> 6) : (k0 >> 5);
        const uint2 dw = sdw2[wi];
        const float ds = float(sd_s[ssb_base + g]);
        const float db = float(sd_b[ssb_base + g]);
        const float4 x0 = mtplx_load4_f32(sx_row + k0);
        const float4 x1 = mtplx_load4_f32(sx_row + k0 + 4u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFFu), float((dw.x >> 8) & 0xFFu), float((dw.x >> 16) & 0xFFu), float((dw.x >> 24) & 0xFFu)), ds, db);
        const float4 dw1 = fma(float4(float(dw.y & 0xFFu), float((dw.y >> 8) & 0xFFu), float((dw.y >> 16) & 0xFFu), float((dw.y >> 24) & 0xFFu)), ds, db);
        shared_acc += dot(x0, dw0) + dot(x1, dw1);
      }
    } else {
      const device uint32_t* dwp = sd_w + sw_base;
      for (uint32_t gk = lane; gk < desc.shared_K; gk += 32u) {
        const uint32_t g = gk / uint32_t(S_GS);
        const float xv = float(sx_row[gk]);
        const float qv = float(unpack_affine_q(dwp, gk, uint32_t(S_BITS)));
        shared_acc = fma(xv, fma(float(sd_s[ssb_base + g]), qv, float(sd_b[ssb_base + g])), shared_acc);
      }
    }
    const float s_gate = 1.0f / (1.0f + metal::exp(-float(shared_logit[m])));
    row_acc = fma(s_gate, shared_acc, row_acc);
  }

  row_acc = simd_sum(row_acc);
  if (lane == 0u) {
    const uint64_t off = uint64_t(m) * uint64_t(desc.N) + uint64_t(gn);
    if ((desc.flags & 1u) != 0u) {
      row_acc += float(residual[off]);
    }
    out[off] = mtplx_io_t(row_acc);
  }

// END _DECODE_DOWN_SHARED_BODY
