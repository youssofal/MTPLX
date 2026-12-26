// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of kv_tiered_rot.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _KV_QUANT_ROT_INT8_SOURCE

  const uint32_t Hkv = meta_u32[0];
  const uint32_t T = meta_u32[1];
  const uint32_t D = meta_u32[2];
  const bool is_bf16 = (meta_u32[3] != 0u);

  const uint32_t tok = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const ushort lane = ushort(thread_index_in_simdgroup);
  if (tok >= T || kv_head >= Hkv || (D != 128u && D != 256u)) {
    return;
  }

  const uint32_t epl = D >> 5;
  const uint64_t row_off = (uint64_t(kv_head) * uint64_t(T) + uint64_t(tok)) * uint64_t(D);
  const uint64_t sc_off = uint64_t(kv_head) * uint64_t(T) + uint64_t(tok);

  float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t k_nan = 0u;
  uint32_t v_nan = 0u;

  for (uint32_t e = 0u; e < epl; ++e) {
    const uint32_t d = uint32_t(lane) * epl + e;
    const float kf = mtplx::load_f16_or_bf16(k_in_u16, row_off + uint64_t(d), is_bf16);
    const float vf = mtplx::load_f16_or_bf16(v_in_u16, row_off + uint64_t(d), is_bf16);
    if (mtplx::is_nan_f32(kf)) { k_nan = 1u; }
    if (mtplx::is_nan_f32(vf)) { v_nan = 1u; }
    kv[e] = kf;
    vv[e] = vf;
  }

  k_nan = simd_or(k_nan);
  v_nan = simd_or(v_nan);

  if (k_nan != 0u) {
    if (lane == 0u) { k_scales[sc_off] = mtplx::quiet_nan_f32(); }
    for (uint32_t e = 0u; e < epl; ++e) {
      k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(0);
    }
  } else {
    if (D == 128u) {
      float k4[4] = {kv[0], kv[1], kv[2], kv[3]};
      mtplx::wht_d128_inplace(k4, lane);
      kv[0] = k4[0]; kv[1] = k4[1]; kv[2] = k4[2]; kv[3] = k4[3];
    } else {
      mtplx::wht_d256_inplace(kv, lane);
    }
    float lane_max = 0.0f;
    for (uint32_t e = 0u; e < epl; ++e) {
      lane_max = max(lane_max, abs(kv[e]));
    }
    const float amax = simd_max(lane_max);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) { k_scales[sc_off] = sc; }
    for (uint32_t e = 0u; e < epl; ++e) {
      const int32_t qi = clamp(int32_t(rint(kv[e] * inv_sc)), -127, 127);
      k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(qi);
    }
  }

  if (v_nan != 0u) {
    if (lane == 0u) { v_scales[sc_off] = mtplx::quiet_nan_f32(); }
    for (uint32_t e = 0u; e < epl; ++e) {
      v_rot_u8[row_off + uint64_t(uint32_t(lane) * epl + e)] = uint8_t(128u);
    }
  } else {
    if (D == 128u) {
      float v4[4] = {vv[0], vv[1], vv[2], vv[3]};
      mtplx::wht_d128_inplace(v4, lane);
      vv[0] = v4[0]; vv[1] = v4[1]; vv[2] = v4[2]; vv[3] = v4[3];
    } else {
      mtplx::wht_d256_inplace(vv, lane);
    }
    float lane_max = 0.0f;
    for (uint32_t e = 0u; e < epl; ++e) {
      lane_max = max(lane_max, abs(vv[e]));
    }
    const float amax = simd_max(lane_max);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) { v_scales[sc_off] = sc; }
    for (uint32_t e = 0u; e < epl; ++e) {
      const int32_t qi = clamp(int32_t(rint(vv[e] * inv_sc)), -127, 127);
      v_rot_u8[row_off + uint64_t(uint32_t(lane) * epl + e)] = uint8_t(qi + 128);
    }
  }

// END _KV_QUANT_ROT_INT8_SOURCE

// MARK: - _KV_QUANT_ROT_K5V4_SOURCE

  const uint32_t Hkv = meta_u32[0];
  const uint32_t T = meta_u32[1];
  const uint32_t D = meta_u32[2];
  const bool is_bf16 = (meta_u32[3] != 0u);
  const uint32_t gsize = (meta_u32[4] == 64u) ? 64u : 32u;

  const uint32_t tok = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const ushort lane = ushort(thread_index_in_simdgroup);
  if (tok >= T || kv_head >= Hkv || (D != 128u && D != 256u)) {
    return;
  }

  const uint32_t epl = D >> 5;
  const uint32_t num_groups = D / gsize;
  const uint32_t k_words = (D * 5u) >> 5;
  const uint32_t v_words = (D * 4u) >> 5;

  const uint64_t tok_flat = uint64_t(kv_head) * uint64_t(T) + uint64_t(tok);
  const uint64_t row_off = tok_flat * uint64_t(D);
  const uint64_t g_off = tok_flat * uint64_t(num_groups);
  const uint64_t kw_off = tok_flat * uint64_t(k_words);
  const uint64_t vw_off = tok_flat * uint64_t(v_words);

  threadgroup float tg_k[256];
  threadgroup float tg_v[256];
  threadgroup uint32_t tg_qk[256];
  threadgroup uint32_t tg_qv[256];

  float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t k_nan = 0u;
  uint32_t v_nan = 0u;

  for (uint32_t e = 0u; e < epl; ++e) {
    const uint32_t d = uint32_t(lane) * epl + e;
    const float kf = mtplx::load_f16_or_bf16(k_in_u16, row_off + uint64_t(d), is_bf16);
    const float vf = mtplx::load_f16_or_bf16(v_in_u16, row_off + uint64_t(d), is_bf16);
    if (mtplx::is_nan_f32(kf)) { k_nan = 1u; }
    if (mtplx::is_nan_f32(vf)) { v_nan = 1u; }
    kv[e] = kf;
    vv[e] = vf;
  }

  k_nan = simd_or(k_nan);
  v_nan = simd_or(v_nan);

  if (k_nan == 0u) {
    if (D == 128u) {
      float k4[4] = {kv[0], kv[1], kv[2], kv[3]};
      mtplx::wht_d128_inplace(k4, lane);
      kv[0] = k4[0]; kv[1] = k4[1]; kv[2] = k4[2]; kv[3] = k4[3];
    } else {
      mtplx::wht_d256_inplace(kv, lane);
    }
  }
  if (v_nan == 0u) {
    if (D == 128u) {
      float v4[4] = {vv[0], vv[1], vv[2], vv[3]};
      mtplx::wht_d128_inplace(v4, lane);
      vv[0] = v4[0]; vv[1] = v4[1]; vv[2] = v4[2]; vv[3] = v4[3];
    } else {
      mtplx::wht_d256_inplace(vv, lane);
    }
  }

  for (uint32_t e = 0u; e < epl; ++e) {
    const uint32_t d = uint32_t(lane) * epl + e;
    tg_k[d] = kv[e];
    tg_v[d] = vv[e];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t g = 0u; g < num_groups; ++g) {
    const uint32_t g0 = g * gsize;
    const uint32_t elems_g = gsize >> 5;
    float k_lo = 1e38f, k_hi = -1e38f;
    float v_lo = 1e38f, v_hi = -1e38f;
    for (uint32_t i = 0u; i < elems_g; ++i) {
      const uint32_t idx = g0 + uint32_t(lane) + i * 32u;
      const float kf = tg_k[idx];
      const float vf = tg_v[idx];
      k_lo = min(k_lo, kf);
      k_hi = max(k_hi, kf);
      v_lo = min(v_lo, vf);
      v_hi = max(v_hi, vf);
    }
    const float kmin = simd_min(k_lo);
    const float kmax = simd_max(k_hi);
    const float vmin = simd_min(v_lo);
    const float vmax = simd_max(v_hi);

    const half ks_h = (k_nan != 0u) ? half(mtplx::quiet_nan_f32())
                                    : half((kmax > kmin) ? ((kmax - kmin) / 31.0f) : 0.0f);
    const half kz_h = (k_nan != 0u) ? half(mtplx::quiet_nan_f32()) : half(kmin);
    const half vs_h = (v_nan != 0u) ? half(mtplx::quiet_nan_f32())
                                    : half((vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f);
    const half vz_h = (v_nan != 0u) ? half(mtplx::quiet_nan_f32()) : half(vmin);

    if (lane == 0u) {
      k_scales[g_off + uint64_t(g)] = ks_h;
      k_zeros[g_off + uint64_t(g)] = kz_h;
      v_scales[g_off + uint64_t(g)] = vs_h;
      v_zeros[g_off + uint64_t(g)] = vz_h;
    }

    const float ks_f = float(ks_h);
    const float kz_f = float(kz_h);
    const float inv_ks = (k_nan == 0u && ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
    const float vs_f = float(vs_h);
    const float vz_f = float(vz_h);
    const float inv_vs = (v_nan == 0u && vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

    for (uint32_t i = 0u; i < elems_g; ++i) {
      const uint32_t idx = g0 + uint32_t(lane) + i * 32u;
      const uint32_t qk = (k_nan != 0u)
                              ? 0u
                              : uint32_t(clamp(int32_t(rint((tg_k[idx] - kz_f) * inv_ks)), 0, 31));
      const uint32_t qv = (v_nan != 0u)
                              ? 0u
                              : uint32_t(clamp(int32_t(rint((tg_v[idx] - vz_f) * inv_vs)), 0, 15));
      tg_qk[idx] = qk;
      tg_qv[idx] = qv;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t w = uint32_t(lane); w < k_words; w += 32u) {
    const uint32_t bit_start = w * 32u;
    const uint32_t k0 = bit_start / 5u;
    const uint32_t k1 = min(D, (bit_start + 31u) / 5u + 1u);
    uint32_t word = 0u;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const uint32_t pos = kk * 5u;
      const uint32_t code = tg_qk[kk] & 0x1Fu;
      if (pos >= bit_start) {
        word |= (code << (pos - bit_start));
      } else {
        word |= (code >> (bit_start - pos));
      }
    }
    k_packed_5b[kw_off + uint64_t(w)] = word;
  }

  for (uint32_t w = uint32_t(lane); w < v_words; w += 32u) {
    const uint32_t v0 = w * 8u;
    const uint32_t word = (tg_qv[v0 + 0u] & 0xFu)
                        | ((tg_qv[v0 + 1u] & 0xFu) << 4)
                        | ((tg_qv[v0 + 2u] & 0xFu) << 8)
                        | ((tg_qv[v0 + 3u] & 0xFu) << 12)
                        | ((tg_qv[v0 + 4u] & 0xFu) << 16)
                        | ((tg_qv[v0 + 5u] & 0xFu) << 20)
                        | ((tg_qv[v0 + 6u] & 0xFu) << 24)
                        | ((tg_qv[v0 + 7u] & 0xFu) << 28);
    v_packed_4b[vw_off + uint64_t(w)] = word;
  }

// END _KV_QUANT_ROT_K5V4_SOURCE

// MARK: - _KV_DECODE_HEADER_EXTRA

namespace {
constant constexpr uint32_t kDecNumSGs = 4u;
constant constexpr float kLog2E = 1.4426950408889634f;
constant constexpr float kLn2 = 0.6931471805599453f;

// Union-style compact TG: q_h4 / q_u32 live in TG during the token loop
// (saving ~40 registers/thread and enabling Q_CHUNK=8 for D=256 GQA=8 in 1 KV read),
// then sg_o reuses the exact same 2-4 KiB TG buffer during final SG merge.
template <uint32_t D>
struct DecodeSharedTg {
  union {
    half4 q_h4[8u * (D >> 2)];     // 2 KiB (D=128) or 4 KiB (D=256)
    uint32_t q_u32[8u * (D >> 2)]; // 1 KiB (D=128) or 2 KiB (D=256)
    float sg_o[kDecNumSGs * D];    // 2 KiB (D=128) or 4 KiB (D=256)
  };
  float q_sc[8u];
  float sg_m[8u];
  float sg_l[8u];
  uint32_t sg_nan[8u];
};

static_assert(sizeof(DecodeSharedTg<128u>) <= mtplx::kMoePanelMaxTgBytes,
              "DecodeSharedTg<128> exceeded 18 KiB TG ceiling");
static_assert(sizeof(DecodeSharedTg<256u>) <= mtplx::kMoePanelMaxTgBytes,
              "DecodeSharedTg<256> exceeded 18 KiB TG ceiling");

inline half4 i8x4_to_h4(uint32_t w) {
  const vec<int8_t, 4> b = as_type<vec<int8_t, 4>>(w);
  return half4(half(b[0]), half(b[1]), half(b[2]), half(b[3]));
}

inline half4 i8x4_to_h4_norm(uint32_t w) {
  // Exact 2^-7 exponent shift -> |v| <= 1.0 -> zero FP16 overflow up to 65504 tokens/SG!
  const vec<int8_t, 4> b = as_type<vec<int8_t, 4>>(w);
  return half4(half(b[0]), half(b[1]), half(b[2]), half(b[3])) * half(0.0078125h);
}

inline int32_t dot_i8x4(uint32_t a, uint32_t b) {
  // Exact 4-element packed int8 x int8 dot: |a_i * b_i| <= 16256, pairwise short sum <= 32512.
  const vec<int8_t, 4> va = as_type<vec<int8_t, 4>>(a);
  const vec<int8_t, 4> vb = as_type<vec<int8_t, 4>>(b);
  const short s0 = short(va[0]) * short(vb[0]);
  const short s1 = short(va[1]) * short(vb[1]);
  const short s2 = short(va[2]) * short(vb[2]);
  const short s3 = short(va[3]) * short(vb[3]);
  return int32_t(s0 + s1) + int32_t(s2 + s3);
}

inline uint32_t dec_resolve_phys(
    uint32_t logical_tok,
    uint32_t page_size,
    const device int32_t* page_table) {
  if (page_size == 0u) {
    return logical_tok;
  }
  const uint32_t page_idx = logical_tok / page_size;
  const uint32_t page_off = logical_tok - page_idx * page_size;
  return uint32_t(page_table[page_idx]) * page_size + page_off;
}

inline uint32_t dec_extract_20b_pre(
    const device uint32_t* k_row,
    uint32_t w,
    uint32_t off,
    uint32_t rsh,
    bool crosses) {
  uint32_t bits = k_row[w] >> off;
  if (crosses) {
    bits |= (k_row[w + 1u] << rsh);
  }
  return bits;
}
}  // namespace

// END _KV_DECODE_HEADER_EXTRA

// MARK: - _KV_ROT_INT8_DECODE_SOURCE

  constexpr uint32_t D = uint32_t(HEAD_DIM);
  constexpr uint32_t kEpl = D >> 5;
  constexpr uint32_t kWpl = kEpl >> 2;
  constexpr uint32_t kRowW = D >> 2;
  constexpr uint32_t kQChunk = uint32_t(Q_CHUNK);
  constexpr bool kHalfAcc = (HALF_ACC != 0);
  constexpr bool kInt8Dot = (INT8_DOT != 0);

  const mtplx::MtplxSmodeKvRotDesc desc =
      *reinterpret_cast<const device mtplx::MtplxSmodeKvRotDesc*>(desc_u32);
  const uint32_t kv_cap = kv_cap_buf[0];

  const uint32_t kv_head = threadgroup_position_in_grid.x;
  const uint32_t q_chunk_idx = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);

  const uint32_t num_splits = max(desc.num_splits, 1u);
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u || split_idx >= num_splits) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  const uint32_t row_base = q_chunk_idx * kQChunk;
  if (row_base >= total_rows) {
    return;
  }
  const uint32_t q_valid = min(kQChunk, total_rows - row_base);
  const bool is_bf16 = (desc.tail_is_bf16 != 0u);
  const uint32_t total_kv_len = desc.quant_len + desc.fp16_tail_len;

  const uint32_t raw_chunk = (total_kv_len + num_splits - 1u) / num_splits;
  const uint32_t split_chunk = (raw_chunk == 0u) ? 0u : ((raw_chunk + 31u) & ~31u);
  const uint32_t kv_begin = min(total_kv_len, split_idx * split_chunk);
  const uint32_t kv_end = min(total_kv_len, kv_begin + split_chunk);
  const uint32_t q_begin = min(kv_begin, desc.quant_len);
  const uint32_t q_end = min(kv_end, desc.quant_len);
  const uint32_t t_begin = (kv_begin > desc.quant_len) ? (kv_begin - desc.quant_len) : 0u;
  const uint32_t t_end = (kv_end > desc.quant_len) ? (kv_end - desc.quant_len) : 0u;

  const uint64_t q_head_base = uint64_t(kv_head) * uint64_t(total_rows) * uint64_t(D);
  const uint64_t kv_quant_base = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(D);
  const uint64_t kv_scale_base = uint64_t(kv_head) * uint64_t(kv_cap);
  const uint64_t kv_tail_base = uint64_t(kv_head) * uint64_t(desc.fp16_tail_len) * uint64_t(D);
  const float scale_log2 = desc.softmax_scale * kLog2E;

  threadgroup DecodeSharedTg<D> tg;

  // Step 1: Collaboratively WHT-rotate Q into TG SRAM (1 SG per head -> zero redundant WHT!).
  for (uint32_t r = sg; r < kQChunk; r += kDecNumSGs) {
    if (r < q_valid) {
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + r) * uint64_t(D);
      float qf[kEpl];
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        const float qv = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
        if (mtplx::is_nan_f32(qv)) { lnan = 1u; }
        qf[e] = qv;
      }
      const uint32_t any_nan = simd_or(lnan);
      if (lane == 0u) { tg.sg_nan[r] = any_nan; }
      if (q_end > q_begin && any_nan == 0u) {
        if constexpr (HEAD_DIM == 128) {
          mtplx::wht_d128_inplace(qf, lane);
        } else {
          mtplx::wht_d256_inplace(qf, lane);
        }
        float lmax = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { lmax = max(lmax, abs(qf[e])); }
        const float amax = simd_max(lmax);
        if constexpr (kInt8Dot) {
          const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          if (lane == 0u) {
            tg.q_sc[r] = (amax > 0.0f) ? ((amax / 127.0f) * scale_log2) : 0.0f;
          }
          #pragma unroll
          for (uint32_t w = 0u; w < kWpl; ++w) {
            vec<int8_t, 4> qb;
            qb[0] = int8_t(clamp(int32_t(rint(qf[w * 4u + 0u] * inv_q)), -127, 127));
            qb[1] = int8_t(clamp(int32_t(rint(qf[w * 4u + 1u] * inv_q)), -127, 127));
            qb[2] = int8_t(clamp(int32_t(rint(qf[w * 4u + 2u] * inv_q)), -127, 127));
            qb[3] = int8_t(clamp(int32_t(rint(qf[w * 4u + 3u] * inv_q)), -127, 127));
            tg.q_u32[r * kRowW + uint32_t(lane) * kWpl + w] = as_type<uint32_t>(qb);
          }
        } else {
          const float inv_q = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
          if (lane == 0u) {
            tg.q_sc[r] = (amax > 0.0f) ? (amax * scale_log2) : 0.0f;
          }
          #pragma unroll
          for (uint32_t w = 0u; w < kWpl; ++w) {
            tg.q_h4[r * kRowW + uint32_t(lane) * kWpl + w] = half4(
                half(qf[w * 4u + 0u] * inv_q), half(qf[w * 4u + 1u] * inv_q),
                half(qf[w * 4u + 2u] * inv_q), half(qf[w * 4u + 3u] * inv_q));
          }
        }
      } else if (lane == 0u) {
        tg.q_sc[r] = 0.0f;
      }
    } else if (lane == 0u) {
      tg.sg_nan[r] = 0u;
      tg.q_sc[r] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  half4 oh_acc[kQChunk][kHalfAcc ? kWpl : 1u];
  float of_acc[kQChunk][kHalfAcc ? 1u : kEpl];
  float m_cur[kQChunk];  // log2-space max (exact exp2 merge across SGs!)
  float l_cur[kQChunk];
  uint32_t nan_cur[kQChunk];

  #pragma unroll
  for (uint32_t r = 0u; r < kQChunk; ++r) {
    m_cur[r] = -1e38f;
    l_cur[r] = 0.0f;
    nan_cur[r] = (r < q_valid) ? tg.sg_nan[r] : 0u;
    if constexpr (kHalfAcc) {
      #pragma unroll
      for (uint32_t w = 0u; w < kWpl; ++w) { oh_acc[r][w] = half4(0.0h); }
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) { of_acc[r][e] = 0.0f; }
    }
  }

  // Step 2: Compressed Rotated INT8 Prefix with Log-Space v_scale Folding (ZERO inner v_scale mul!).
  if (q_end > q_begin) {
    const device uint32_t* k_w32 = reinterpret_cast<const device uint32_t*>(k_rot_i8 + kv_quant_base);
    const device uint32_t* v_w32 = reinterpret_cast<const device uint32_t*>(v_rot_u8 + kv_quant_base);
    const bool is_paged = (desc.page_size != 0u);
    uint32_t any_kv_nan = 0u;
    uint32_t j = q_begin + sg;

    if constexpr (HEAD_DIM == 128) {
      for (; j + 12u < q_end; j += 16u) {
        const uint32_t p0 = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
        const uint32_t p1 = is_paged ? dec_resolve_phys(j + 4u, desc.page_size, page_table) : (j + 4u);
        const uint32_t p2 = is_paged ? dec_resolve_phys(j + 8u, desc.page_size, page_table) : (j + 8u);
        const uint32_t p3 = is_paged ? dec_resolve_phys(j + 12u, desc.page_size, page_table) : (j + 12u);

        const float ks0 = k_scales[kv_scale_base + uint64_t(p0)];
        const float ks1 = k_scales[kv_scale_base + uint64_t(p1)];
        const float ks2 = k_scales[kv_scale_base + uint64_t(p2)];
        const float ks3 = k_scales[kv_scale_base + uint64_t(p3)];
        const float vs0 = v_scales[kv_scale_base + uint64_t(p0)];
        const float vs1 = v_scales[kv_scale_base + uint64_t(p1)];
        const float vs2 = v_scales[kv_scale_base + uint64_t(p2)];
        const float vs3 = v_scales[kv_scale_base + uint64_t(p3)];
        any_kv_nan |= (mtplx::is_nan_f32(ks0) || mtplx::is_nan_f32(ks1) ||
                       mtplx::is_nan_f32(ks2) || mtplx::is_nan_f32(ks3) ||
                       mtplx::is_nan_f32(vs0) || mtplx::is_nan_f32(vs1) ||
                       mtplx::is_nan_f32(vs2) || mtplx::is_nan_f32(vs3)) ? 1u : 0u;

        const bool vz0 = !(vs0 > 1e-18f), vz1 = !(vs1 > 1e-18f);
        const bool vz2 = !(vs2 > 1e-18f), vz3 = !(vs3 > 1e-18f);
        const float lvs0 = vz0 ? 0.0f : log2(vs0), ivs0 = vz0 ? 1.0f : (1.0f / vs0);
        const float lvs1 = vz1 ? 0.0f : log2(vs1), ivs1 = vz1 ? 1.0f : (1.0f / vs1);
        const float lvs2 = vz2 ? 0.0f : log2(vs2), ivs2 = vz2 ? 1.0f : (1.0f / vs2);
        const float lvs3 = vz3 ? 0.0f : log2(vs3), ivs3 = vz3 ? 1.0f : (1.0f / vs3);

        const uint32_t kw0 = k_w32[uint64_t(p0) * 32ull + uint64_t(lane)];
        const uint32_t kw1 = k_w32[uint64_t(p1) * 32ull + uint64_t(lane)];
        const uint32_t kw2 = k_w32[uint64_t(p2) * 32ull + uint64_t(lane)];
        const uint32_t kw3 = k_w32[uint64_t(p3) * 32ull + uint64_t(lane)];

        const uint32_t vw0 = v_w32[uint64_t(p0) * 32ull + uint64_t(lane)] ^ 0x80808080u;
        const uint32_t vw1 = v_w32[uint64_t(p1) * 32ull + uint64_t(lane)] ^ 0x80808080u;
        const uint32_t vw2 = v_w32[uint64_t(p2) * 32ull + uint64_t(lane)] ^ 0x80808080u;
        const uint32_t vw3 = v_w32[uint64_t(p3) * 32ull + uint64_t(lane)] ^ 0x80808080u;
        const half4 vh0 = vz0 ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw0) : i8x4_to_h4(vw0));
        const half4 vh1 = vz1 ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw1) : i8x4_to_h4(vw1));
        const half4 vh2 = vz2 ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw2) : i8x4_to_h4(vw2));
        const half4 vh3 = vz3 ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw3) : i8x4_to_h4(vw3));

        half4 kh0 = half4(0.0h), kh1 = half4(0.0h), kh2 = half4(0.0h), kh3 = half4(0.0h);
        if constexpr (!kInt8Dot) {
          kh0 = i8x4_to_h4(kw0); kh1 = i8x4_to_h4(kw1);
          kh2 = i8x4_to_h4(kw2); kh3 = i8x4_to_h4(kw3);
        }

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid) { continue; }
          const float qm = tg.q_sc[r];
          float d0, d1, d2, d3;
          if constexpr (kInt8Dot) {
            const uint32_t qw = tg.q_u32[r * kRowW + uint32_t(lane)];
            d0 = float(simd_sum(dot_i8x4(qw, kw0)));
            d1 = float(simd_sum(dot_i8x4(qw, kw1)));
            d2 = float(simd_sum(dot_i8x4(qw, kw2)));
            d3 = float(simd_sum(dot_i8x4(qw, kw3)));
          } else {
            const half4 qh = tg.q_h4[r * kRowW + uint32_t(lane)];
            d0 = simd_sum(float(dot(qh, kh0)));
            d1 = simd_sum(float(dot(qh, kh1)));
            d2 = simd_sum(float(dot(qh, kh2)));
            d3 = simd_sum(float(dot(qh, kh3)));
          }
          const float vg0 = fma(d0, qm * ks0, lvs0);
          const float vg1 = fma(d1, qm * ks1, lvs1);
          const float vg2 = fma(d2, qm * ks2, lvs2);
          const float vg3 = fma(d3, qm * ks3, lvs3);
          const float m_blk = max(max(vg0, vg1), max(vg2, vg3));
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], m_blk) : m_blk;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float u0 = exp2(vg0 - m_new), u1 = exp2(vg1 - m_new);
          const float u2 = exp2(vg2 - m_new), u3 = exp2(vg3 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], fma(u0, ivs0, fma(u1, ivs1, fma(u2, ivs2, u3 * ivs3))));
          m_cur[r] = m_new;
          if constexpr (kHalfAcc) {
            const half4 dv = fma(half4(half(u0)), vh0,
                             fma(half4(half(u1)), vh1,
                             fma(half4(half(u2)), vh2, half4(half(u3)) * vh3)));
            oh_acc[r][0] = fma(half4(half(alpha)), oh_acc[r][0], dv);
          } else {
            const float4 dv = fma(float4(u0), float4(vh0),
                              fma(float4(u1), float4(vh1),
                              fma(float4(u2), float4(vh2), float4(u3) * float4(vh3))));
            of_acc[r][0] = fma(alpha, of_acc[r][0], dv.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], dv.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], dv.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], dv.w);
          }
        }
      }
    } else {
      // D=256: 2-token unroll keeps live register count low (zero spills on Q_CHUNK=8!).
      const device uint2* k_u2 = reinterpret_cast<const device uint2*>(k_w32);
      const device uint2* v_u2 = reinterpret_cast<const device uint2*>(v_w32);
      for (; j + 4u < q_end; j += 8u) {
        const uint32_t p0 = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
        const uint32_t p1 = is_paged ? dec_resolve_phys(j + 4u, desc.page_size, page_table) : (j + 4u);

        const float ks0 = k_scales[kv_scale_base + uint64_t(p0)];
        const float ks1 = k_scales[kv_scale_base + uint64_t(p1)];
        const float vs0 = v_scales[kv_scale_base + uint64_t(p0)];
        const float vs1 = v_scales[kv_scale_base + uint64_t(p1)];
        any_kv_nan |= (mtplx::is_nan_f32(ks0) || mtplx::is_nan_f32(ks1) ||
                       mtplx::is_nan_f32(vs0) || mtplx::is_nan_f32(vs1)) ? 1u : 0u;

        const bool vz0 = !(vs0 > 1e-18f), vz1 = !(vs1 > 1e-18f);
        const float lvs0 = vz0 ? 0.0f : log2(vs0), ivs0 = vz0 ? 1.0f : (1.0f / vs0);
        const float lvs1 = vz1 ? 0.0f : log2(vs1), ivs1 = vz1 ? 1.0f : (1.0f / vs1);

        const uint2 kw0 = k_u2[uint64_t(p0) * 32ull + uint64_t(lane)];
        const uint2 kw1 = k_u2[uint64_t(p1) * 32ull + uint64_t(lane)];
        const uint2 vw0 = v_u2[uint64_t(p0) * 32ull + uint64_t(lane)] ^ uint2(0x80808080u);
        const uint2 vw1 = v_u2[uint64_t(p1) * 32ull + uint64_t(lane)] ^ uint2(0x80808080u);

        const half4 vh0a = vz0 ? half4(0.0h) : i8x4_to_h4(vw0.x);
        const half4 vh0b = vz0 ? half4(0.0h) : i8x4_to_h4(vw0.y);
        const half4 vh1a = vz1 ? half4(0.0h) : i8x4_to_h4(vw1.x);
        const half4 vh1b = vz1 ? half4(0.0h) : i8x4_to_h4(vw1.y);

        half4 kh0a = half4(0.0h), kh0b = half4(0.0h), kh1a = half4(0.0h), kh1b = half4(0.0h);
        if constexpr (!kInt8Dot) {
          kh0a = i8x4_to_h4(kw0.x); kh0b = i8x4_to_h4(kw0.y);
          kh1a = i8x4_to_h4(kw1.x); kh1b = i8x4_to_h4(kw1.y);
        }

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid) { continue; }
          const float qm = tg.q_sc[r];
          float d0, d1;
          if constexpr (kInt8Dot) {
            const uint32_t qa = tg.q_u32[r * kRowW + uint32_t(lane) * 2u + 0u];
            const uint32_t qb = tg.q_u32[r * kRowW + uint32_t(lane) * 2u + 1u];
            d0 = float(simd_sum(dot_i8x4(qa, kw0.x) + dot_i8x4(qb, kw0.y)));
            d1 = float(simd_sum(dot_i8x4(qa, kw1.x) + dot_i8x4(qb, kw1.y)));
          } else {
            const half4 qa = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 0u];
            const half4 qb = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 1u];
            d0 = simd_sum(float(dot(qa, kh0a)) + float(dot(qb, kh0b)));
            d1 = simd_sum(float(dot(qa, kh1a)) + float(dot(qb, kh1b)));
          }
          const float vg0 = fma(d0, qm * ks0, lvs0);
          const float vg1 = fma(d1, qm * ks1, lvs1);
          const float m_blk = max(vg0, vg1);
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], m_blk) : m_blk;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float u0 = exp2(vg0 - m_new), u1 = exp2(vg1 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], fma(u0, ivs0, u1 * ivs1));
          m_cur[r] = m_new;
          if constexpr (kHalfAcc) {
            const half4 ha = half4(half(alpha));
            const half4 hu0 = half4(half(u0 * 0.0078125f)), hu1 = half4(half(u1 * 0.0078125f));
            oh_acc[r][0] = fma(ha, oh_acc[r][0], fma(hu0, vh0a, hu1 * vh1a));
            oh_acc[r][1] = fma(ha, oh_acc[r][1], fma(hu0, vh0b, hu1 * vh1b));
          } else {
            const float4 dva = fma(float4(u0), float4(vh0a), float4(u1) * float4(vh1a));
            const float4 dvb = fma(float4(u0), float4(vh0b), float4(u1) * float4(vh1b));
            of_acc[r][0] = fma(alpha, of_acc[r][0], dva.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], dva.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], dva.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], dva.w);
            of_acc[r][4] = fma(alpha, of_acc[r][4], dvb.x);
            of_acc[r][5] = fma(alpha, of_acc[r][5], dvb.y);
            of_acc[r][6] = fma(alpha, of_acc[r][6], dvb.z);
            of_acc[r][7] = fma(alpha, of_acc[r][7], dvb.w);
          }
        }
      }
    }

    // Remainder loop (exact same Log-Space v_scale Folding)
    for (; j < q_end; j += kDecNumSGs) {
      const uint32_t phys = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
      const float ks = k_scales[kv_scale_base + uint64_t(phys)];
      const float vs = v_scales[kv_scale_base + uint64_t(phys)];
      if (mtplx::is_nan_f32(ks) || mtplx::is_nan_f32(vs)) {
        any_kv_nan = 1u;
        continue;
      }
      const bool vz = !(vs > 1e-18f);
      const float lvs = vz ? 0.0f : log2(vs);
      const float ivs = vz ? 1.0f : (1.0f / vs);

      if constexpr (HEAD_DIM == 128) {
        const uint32_t kw = k_w32[uint64_t(phys) * 32ull + uint64_t(lane)];
        const uint32_t vw = v_w32[uint64_t(phys) * 32ull + uint64_t(lane)] ^ 0x80808080u;
        const half4 vh = vz ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw) : i8x4_to_h4(vw));
        const half4 kh = kInt8Dot ? half4(0.0h) : i8x4_to_h4(kw);

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid || nan_cur[r] != 0u) { continue; }
          float d;
          if constexpr (kInt8Dot) {
            d = float(simd_sum(dot_i8x4(tg.q_u32[r * kRowW + uint32_t(lane)], kw)));
          } else {
            d = simd_sum(float(dot(tg.q_h4[r * kRowW + uint32_t(lane)], kh)));
          }
          const float vg = fma(d, tg.q_sc[r] * ks, lvs);
          if (mtplx::is_nan_f32(vg)) { nan_cur[r] = 1u; continue; }
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], vg) : vg;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float u = exp2(vg - m_new);
          l_cur[r] = fma(alpha, l_cur[r], u * ivs);
          m_cur[r] = m_new;
          if constexpr (kHalfAcc) {
            oh_acc[r][0] = fma(half4(half(alpha)), oh_acc[r][0], half4(half(u)) * vh);
          } else {
            const float4 vf = float4(vh);
            of_acc[r][0] = fma(alpha, of_acc[r][0], u * vf.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], u * vf.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], u * vf.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], u * vf.w);
          }
        }
      } else {
        const device uint2* k_u2 = reinterpret_cast<const device uint2*>(k_w32);
        const device uint2* v_u2 = reinterpret_cast<const device uint2*>(v_w32);
        const uint2 kw = k_u2[uint64_t(phys) * 32ull + uint64_t(lane)];
        const uint2 vw = v_u2[uint64_t(phys) * 32ull + uint64_t(lane)] ^ uint2(0x80808080u);
        const half4 vha = vz ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw.x) : i8x4_to_h4(vw.x));
        const half4 vhb = vz ? half4(0.0h) : (kHalfAcc ? i8x4_to_h4_norm(vw.y) : i8x4_to_h4(vw.y));
        const half4 kha = kInt8Dot ? half4(0.0h) : i8x4_to_h4(kw.x);
        const half4 khb = kInt8Dot ? half4(0.0h) : i8x4_to_h4(kw.y);

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid || nan_cur[r] != 0u) { continue; }
          float d;
          if constexpr (kInt8Dot) {
            const uint32_t qa = tg.q_u32[r * kRowW + uint32_t(lane) * 2u + 0u];
            const uint32_t qb = tg.q_u32[r * kRowW + uint32_t(lane) * 2u + 1u];
            d = float(simd_sum(dot_i8x4(qa, kw.x) + dot_i8x4(qb, kw.y)));
          } else {
            const half4 qa = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 0u];
            const half4 qb = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 1u];
            d = simd_sum(float(dot(qa, kha)) + float(dot(qb, khb)));
          }
          const float vg = fma(d, tg.q_sc[r] * ks, lvs);
          if (mtplx::is_nan_f32(vg)) { nan_cur[r] = 1u; continue; }
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], vg) : vg;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float u = exp2(vg - m_new);
          l_cur[r] = fma(alpha, l_cur[r], u * ivs);
          m_cur[r] = m_new;
          if constexpr (kHalfAcc) {
            const half4 ha = half4(half(alpha)), hu = half4(half(u));
            oh_acc[r][0] = fma(ha, oh_acc[r][0], hu * vha);
            oh_acc[r][1] = fma(ha, oh_acc[r][1], hu * vhb);
          } else {
            const float4 vfa = float4(vha), vfb = float4(vhb);
            of_acc[r][0] = fma(alpha, of_acc[r][0], u * vfa.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], u * vfa.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], u * vfa.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], u * vfa.w);
            of_acc[r][4] = fma(alpha, of_acc[r][4], u * vfb.x);
            of_acc[r][5] = fma(alpha, of_acc[r][5], u * vfb.y);
            of_acc[r][6] = fma(alpha, of_acc[r][6], u * vfb.z);
            of_acc[r][7] = fma(alpha, of_acc[r][7], u * vfb.w);
          }
        }
      }
    }

    if (simd_or(any_kv_nan) != 0u) {
      #pragma unroll
      for (uint32_t r = 0u; r < kQChunk; ++r) {
        if (r < q_valid) { nan_cur[r] = 1u; }
      }
    }
  }

  // Ensure all SGs finish reading tg.q_h4 / tg.q_u32 before union reuse by tg.sg_o.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Single inverse WHT + optional lossless tail merge + exact log2 SG merge!
  const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);

  for (uint32_t r = 0u; r < q_valid; ++r) {
    float o_f[kEpl];
    if constexpr (kHalfAcc) {
      #pragma unroll
      for (uint32_t w = 0u; w < kWpl; ++w) {
        const float4 fw = float4(oh_acc[r][w]) * 128.0f;
        o_f[w * 4u + 0u] = fw.x;
        o_f[w * 4u + 1u] = fw.y;
        o_f[w * 4u + 2u] = fw.z;
        o_f[w * 4u + 3u] = fw.w;
      }
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) { o_f[e] = of_acc[r][e]; }
    }

    if (q_end > q_begin && nan_cur[r] == 0u && l_cur[r] > 0.0f) {
      if constexpr (HEAD_DIM == 128) {
        mtplx::wht_d128_inplace(o_f, lane);
      } else {
        mtplx::wht_d256_inplace(o_f, lane);
      }
    }

    // Optional lossless BF16/FP16 tail (entered ONLY by split(s) overlapping tail).
    if (t_end > t_begin && nan_cur[r] == 0u) {
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + r) * uint64_t(D);
      float q_unrot[kEpl];
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        q_unrot[e] = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
      }
      for (uint32_t tj = t_begin + sg; tj < t_end; tj += kDecNumSGs) {
        const uint64_t kv_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
        float kf[kEpl], vf[kEpl];
        uint32_t kn = 0u, vn = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          const float kv = mtplx::load_f16_or_bf16(k_tail, kv_off + uint64_t(d), is_bf16);
          const float vv = mtplx::load_f16_or_bf16(v_tail, kv_off + uint64_t(d), is_bf16);
          if (mtplx::is_nan_f32(kv)) { kn = 1u; }
          if (mtplx::is_nan_f32(vv)) { vn = 1u; }
          kf[e] = kv; vf[e] = vv;
        }
        if (simd_or(kn | vn) != 0u) { nan_cur[r] = 1u; break; }
        float dl = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { dl = fma(q_unrot[e], kf[e], dl); }
        const float logit2 = simd_sum(dl) * scale_log2;
        if (mtplx::is_nan_f32(logit2)) { nan_cur[r] = 1u; break; }
        const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], logit2) : logit2;
        const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
        const float w_j = exp2(logit2 - m_new);
        l_cur[r] = fma(alpha, l_cur[r], w_j);
        m_cur[r] = m_new;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { o_f[e] = fma(alpha, o_f[e], w_j * vf[e]); }
      }
    }

    if (lane == 0u) {
      // Keep sg_m in log2-space for bit-exact exp2 merge across the 4 SGs!
      tg.sg_m[sg] = (l_cur[r] > 0.0f) ? m_cur[r] : -1e38f;
      tg.sg_l[sg] = l_cur[r];
      tg.sg_nan[sg] = nan_cur[r];
    }
    #pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) {
      tg.sg_o[sg * D + uint32_t(lane) * kEpl + e] = o_f[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint32_t any_nan = tg.sg_nan[0] | tg.sg_nan[1] | tg.sg_nan[2] | tg.sg_nan[3];
      float m_tot_log2 = -1e38f;
      #pragma unroll
      for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
        if (tg.sg_l[s] > 0.0f) { m_tot_log2 = max(m_tot_log2, tg.sg_m[s]); }
      }
      float w_s[kDecNumSGs];
      float l_tot = 0.0f;
      #pragma unroll
      for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
        w_s[s] = (tg.sg_l[s] > 0.0f) ? exp2(tg.sg_m[s] - m_tot_log2) : 0.0f;
        l_tot = fma(w_s[s], tg.sg_l[s], l_tot);
      }

      const uint32_t global_row = row_base + r;
      const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(global_row);

      if (num_splits == 1u) {
        const float inv_l = (any_nan == 0u && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const uint64_t out_off = row_flat * uint64_t(D);
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          float acc = 0.0f;
          #pragma unroll
          for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
            acc = fma(w_s[s], tg.sg_o[s * D + d], acc);
          }
          out[out_off + uint64_t(d)] = (any_nan != 0u) ? mtplx::quiet_nan_f32() : (acc * inv_l);
        }
      } else {
        const uint64_t split_row_idx = uint64_t(split_idx) * total_row_slots + row_flat;
        if (lane == 0u) {
          // Convert log2 max to natural-log max for verbatim mtplx_smode_kv_rot_reduce!
          partial_m[split_row_idx] = (l_tot > 0.0f) ? (m_tot_log2 * kLn2) : -1e38f;
          partial_l[split_row_idx] = l_tot;
          partial_nan[split_row_idx] = (any_nan != 0u) ? 1u : 0u;
        }
        const uint64_t po_off = split_row_idx * uint64_t(D);
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          float acc = 0.0f;
          #pragma unroll
          for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
            acc = fma(w_s[s], tg.sg_o[s * D + d], acc);
          }
          partial_o[po_off + uint64_t(d)] = (any_nan != 0u) ? mtplx::quiet_nan_f32() : acc;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

// END _KV_ROT_INT8_DECODE_SOURCE

// MARK: - _KV_ROT_INT8_NAX_HEADER

namespace {
constant constexpr uint32_t kNaxKvM = 16u;
constant constexpr uint32_t kNaxKvK = 32u;
constant constexpr uint32_t kNaxKvD = 32u;

template <uint32_t D>
struct NaxKvLogSpaceTg {
  int8_t q_i8[kNaxKvM * D];         // 2048 B (D=128) or 4096 B (D=256)
  int8_t kv_i8[kNaxKvK * kNaxKvD];  // 1024 B (reused for K and XOR-signed V!)
  int8_t p_i8[kNaxKvM * kNaxKvK];   //  512 B (log-space folded P in [0, 127])
  int32_t sc_i32[kNaxKvM * kNaxKvK];// 2048 B (QK or PV int32 output)
  float q_sc[kNaxKvM];
  float mv[kNaxKvM];
  float l[kNaxKvM];
  float p_scale[kNaxKvM];
  uint32_t row_nan[kNaxKvM];
  uint32_t phys[kNaxKvK];
  float k_sc[kNaxKvK];
  float v_l2s[kNaxKvK];
  float v_ivs[kNaxKvK];
  uint32_t v_zero[kNaxKvK];
  uint32_t tile_nan[kNaxKvK];
};

static_assert(sizeof(NaxKvLogSpaceTg<128u>) <= mtplx::kMoePanelMaxTgBytes,
              "NaxKvLogSpaceTg<128> exceeded 18 KiB TG ceiling");
static_assert(sizeof(NaxKvLogSpaceTg<256u>) <= mtplx::kMoePanelMaxTgBytes,
              "NaxKvLogSpaceTg<256> exceeded 18 KiB TG ceiling");
}  // namespace

// END _KV_ROT_INT8_NAX_HEADER

// MARK: - _KV_ROT_INT8_NAX_SOURCE

  constexpr uint32_t D = uint32_t(HEAD_DIM);
  constexpr uint32_t kEpl = D >> 5;
  constexpr uint32_t kDChunks = D >> 5;

  const mtplx::MtplxSmodeKvRotDesc desc =
      *reinterpret_cast<const device mtplx::MtplxSmodeKvRotDesc*>(desc_u32);
  const uint32_t kv_cap = kv_cap_buf[0];

  const uint32_t kv_head = threadgroup_position_in_grid.x;
  const uint32_t row_tile = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const uint32_t lid = sg * 32u + uint32_t(lane);

  const uint32_t num_splits = max(desc.num_splits, 1u);
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u || split_idx >= num_splits) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  const uint32_t row_base = row_tile * kNaxKvM;
  if (row_base >= total_rows) {
    return;
  }
  const uint32_t m_valid = min(kNaxKvM, total_rows - row_base);
  const bool is_bf16 = (desc.tail_is_bf16 != 0u);
  const bool is_causal = (desc.causal != 0u);
  const bool is_paged = (desc.page_size != 0u);
  const uint32_t total_kv_len = desc.quant_len + desc.fp16_tail_len;

  const uint32_t raw_chunk = (total_kv_len + num_splits - 1u) / num_splits;
  const uint32_t split_chunk = (raw_chunk == 0u) ? 0u : ((raw_chunk + 31u) & ~31u);
  const uint32_t kv_begin = min(total_kv_len, split_idx * split_chunk);
  const uint32_t kv_end = min(total_kv_len, kv_begin + split_chunk);
  const uint32_t q_begin = min(kv_begin, desc.quant_len);
  const uint32_t q_end = min(kv_end, desc.quant_len);
  const uint32_t t_begin = (kv_begin > desc.quant_len) ? (kv_begin - desc.quant_len) : 0u;
  const uint32_t t_end = (kv_end > desc.quant_len) ? (kv_end - desc.quant_len) : 0u;

  const uint64_t q_head_base = uint64_t(kv_head) * uint64_t(total_rows) * uint64_t(D);
  const uint64_t kv_quant_base = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(D);
  const uint64_t kv_scale_base = uint64_t(kv_head) * uint64_t(kv_cap);
  const uint64_t kv_tail_base = uint64_t(kv_head) * uint64_t(desc.fp16_tail_len) * uint64_t(D);
  const float scale_log2 = desc.softmax_scale * kLog2E;

  threadgroup NaxKvLogSpaceTg<D> tg;

  float o_acc[4][kEpl];
  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t lm = sg * 4u + r;
    #pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) { o_acc[r][e] = 0.0f; }
    if (lane == 0u) {
      tg.mv[lm] = -1e38f;
      tg.l[lm] = 0.0f;
      tg.q_sc[lm] = 0.0f;
      tg.row_nan[lm] = 0u;
    }
    if (lm < m_valid) {
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + lm) * uint64_t(D);
      float qf[kEpl];
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        const float qv = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
        if (mtplx::is_nan_f32(qv)) { lnan = 1u; }
        qf[e] = qv;
      }
      const uint32_t any_nan = simd_or(lnan);
      if (lane == 0u) { tg.row_nan[lm] = any_nan; }
      if (q_end > q_begin && any_nan == 0u) {
        if constexpr (HEAD_DIM == 128) {
          mtplx::wht_d128_inplace(qf, lane);
        } else {
          mtplx::wht_d256_inplace(qf, lane);
        }
        float lmax = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { lmax = max(lmax, abs(qf[e])); }
        const float amax = simd_max(lmax);
        const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) {
          tg.q_sc[lm] = (amax > 0.0f) ? ((amax / 127.0f) * scale_log2) : 0.0f;
        }
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          tg.q_i8[lm * D + uint32_t(lane) * kEpl + e] =
              int8_t(clamp(int32_t(rint(qf[e] * inv_q)), -127, 127));
        }
      } else {
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          tg.q_i8[lm * D + uint32_t(lane) * kEpl + e] = int8_t(0);
        }
      }
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        tg.q_i8[lm * D + uint32_t(lane) * kEpl + e] = int8_t(0);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (q_end > q_begin) {
    const device uint32_t* k_w32 = reinterpret_cast<const device uint32_t*>(k_rot_i8 + kv_quant_base);
    const device uint32_t* v_w32 = reinterpret_cast<const device uint32_t*>(v_rot_u8 + kv_quant_base);
    threadgroup uint32_t* kv_tg_w32 = reinterpret_cast<threadgroup uint32_t*>(tg.kv_i8);

#if MTPLX_HAS_METAL4_MPP
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    auto tK = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
        tg.kv_i8, extents<int, 32, 32>());
    auto tP = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>(
        tg.p_i8, extents<int, 32, 16>());
    auto tV = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
        tg.kv_i8, extents<int, 32, 32>());
    auto tQ0 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        tg.q_i8, dextents<int, 2>(32, 16), array<int, 2>{1, int(D)});
#endif

    for (uint32_t t0 = q_begin; t0 < q_end; t0 += kNaxKvK) {
      const uint32_t k_valid = min(kNaxKvK, q_end - t0);
      if (lid < kNaxKvK) {
        if (lid < k_valid) {
          const uint32_t p = is_paged
              ? dec_resolve_phys(t0 + lid, desc.page_size, page_table)
              : (t0 + lid);
          tg.phys[lid] = p;
          const float ks = k_scales[kv_scale_base + uint64_t(p)];
          const float vs = v_scales[kv_scale_base + uint64_t(p)];
          const uint32_t nan_f = (mtplx::is_nan_f32(ks) || mtplx::is_nan_f32(vs)) ? 1u : 0u;
          const bool vz = !(vs > 1e-18f);
          tg.tile_nan[lid] = nan_f;
          tg.v_zero[lid] = vz ? 1u : 0u;
          tg.k_sc[lid] = (nan_f != 0u) ? 0.0f : ks;
          tg.v_l2s[lid] = (nan_f != 0u || vz) ? 0.0f : log2(vs);
          tg.v_ivs[lid] = (nan_f != 0u || vz) ? 1.0f : (1.0f / vs);
        } else {
          tg.phys[lid] = 0u;
          tg.tile_nan[lid] = 0u;
          tg.v_zero[lid] = 1u;
          tg.k_sc[lid] = 0.0f;
          tg.v_l2s[lid] = -1e30f;
          tg.v_ivs[lid] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
      auto ct_qk = mm_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), int32_t>();
      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) { ct_qk[i] = 0; }
      }

      for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
        const uint32_t d_w0 = dc * 8u;
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
          const uint32_t idx = lid + u * 128u;
          const uint32_t lk = idx >> 3;
          const uint32_t lw = idx & 7u;
          kv_tg_w32[idx] = (lk < k_valid)
              ? k_w32[uint64_t(tg.phys[lk]) * uint64_t(D >> 2) + uint64_t(d_w0 + lw)]
              : 0u;
        }
        auto tQ_sl = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
            &tg.q_i8[dc * kNaxKvD], dextents<int, 2>(32, 16), array<int, 2>{1, int(D)});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tQ_sl, tK, ct_qk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
          const auto coord = ct_qk.get_multidimensional_index(i);
          tg.sc_i32[uint32_t(coord[1]) * kNaxKvK + uint32_t(coord[0])] = ct_qk[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#else
      // Portable exact int8 x int8 -> int32 fallback when force_simd=True or Metal < 4.0.
      const threadgroup uint32_t* q_tg_w32 = reinterpret_cast<const threadgroup uint32_t*>(tg.q_i8);
      #pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t lm = sg * 4u + r;
        int32_t sum_i32 = 0;
        if (lm < m_valid && uint32_t(lane) < k_valid) {
          const uint32_t p = tg.phys[lane];
          for (uint32_t w = 0u; w < (D >> 2); ++w) {
            sum_i32 += dot_i8x4(q_tg_w32[lm * (D >> 2) + w],
                                k_w32[uint64_t(p) * uint64_t(D >> 2) + uint64_t(w)]);
          }
        }
        tg.sc_i32[lm * kNaxKvK + uint32_t(lane)] = sum_i32;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

      // Log-space v_scale folding -> quantize u_j in [0, 1] to int8_t [0, 127] for NAX int8xint8 PV!
      #pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t lm = sg * 4u + r;
        if (lm < m_valid) {
          const uint32_t q_pos = (desc.q_len > 1u) ? ((row_base + lm) % desc.q_len) : 0u;
          const uint32_t kv_lim = is_causal
              ? (total_kv_len - desc.q_len + q_pos + 1u)
              : total_kv_len;
          const uint32_t tok_pos = t0 + uint32_t(lane);
          const bool active = (uint32_t(lane) < k_valid) && (tok_pos < kv_lim);
          const uint32_t tnan = simd_or(active ? tg.tile_nan[lane] : 0u);
          if (tnan != 0u && lane == 0u) { tg.row_nan[lm] = 1u; }

          const float vg = active
              ? fma(float(tg.sc_i32[lm * kNaxKvK + uint32_t(lane)]),
                    tg.q_sc[lm] * tg.k_sc[lane], tg.v_l2s[lane])
              : -1e38f;
          const float tile_mv = simd_max(vg);
          const uint32_t any_act = simd_or(active ? 1u : 0u);
          if (any_act != 0u) {
            const float mv_old = tg.mv[lm];
            const float l_old = tg.l[lm];
            const float mv_new = (l_old > 0.0f) ? max(mv_old, tile_mv) : tile_mv;
            const float alpha = (l_old > 0.0f) ? exp2(mv_old - mv_new) : 0.0f;
            const float u_j = active ? exp2(vg - mv_new) : 0.0f;
            const float tile_l = simd_sum(u_j * tg.v_ivs[lane]);
            const bool active_v = active && (tg.v_zero[lane] == 0u);
            const float u_v = active_v ? u_j : 0.0f;
            const float u_tile_max = simd_max(u_v);
            const float inv_umax = (u_tile_max > 0.0f) ? (127.0f / u_tile_max) : 0.0f;
            const int32_t pq = active_v ? clamp(int32_t(rint(u_v * inv_umax)), 0, 127) : 0;
            tg.p_i8[lm * kNaxKvK + uint32_t(lane)] = int8_t(pq);
            if (lane == 0u) {
              tg.mv[lm] = mv_new;
              tg.l[lm] = fma(alpha, l_old, tile_l);
              tg.p_scale[lm] = u_tile_max * (1.0f / 127.0f);
            }
            #pragma unroll
            for (uint32_t e = 0u; e < kEpl; ++e) { o_acc[r][e] *= alpha; }
          } else {
            tg.p_i8[lm * kNaxKvK + uint32_t(lane)] = int8_t(0);
            if (lane == 0u) { tg.p_scale[lm] = 0.0f; }
          }
        } else {
          tg.p_i8[lm * kNaxKvK + uint32_t(lane)] = int8_t(0);
          if (lane == 0u) { tg.p_scale[lm] = 0.0f; }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // PV via native M5 NAX int8_t x int8_t -> int32_t (XOR-signed V: ZERO bias sub, ZERO v_scale!)
      for (uint32_t dc = 0u; dc < kDChunks; ++dc) {
        const uint32_t d_w0 = dc * 8u;
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
          const uint32_t idx = lid + u * 128u;
          const uint32_t lk = idx >> 3;
          const uint32_t lw = idx & 7u;
          const bool ok_v = (lk < k_valid) && (tg.v_zero[lk] == 0u);
          kv_tg_w32[idx] = ok_v
              ? (v_w32[uint64_t(tg.phys[lk]) * uint64_t(D >> 2) + uint64_t(d_w0 + lw)] ^ 0x80808080u)
              : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
        auto ct_pv = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), int32_t>();
        mm_pv.run(tP, tV, ct_pv);
        #pragma unroll
        for (uint16_t i = 0u; i < ct_pv.get_capacity(); ++i) {
          if (ct_pv.is_valid_element(i)) {
            const auto coord = ct_pv.get_multidimensional_index(i);
            tg.sc_i32[uint32_t(coord[1]) * kNaxKvD + uint32_t(coord[0])] = ct_pv[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t lm = sg * 4u + r;
          int32_t pvs = 0;
          if (lm < m_valid) {
            for (uint32_t lk = 0u; lk < k_valid; ++lk) {
              pvs += int32_t(tg.p_i8[lm * kNaxKvK + lk]) * int32_t(tg.kv_i8[lk * kNaxKvD + uint32_t(lane)]);
            }
          }
          tg.sc_i32[lm * kNaxKvD + uint32_t(lane)] = pvs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

        const uint32_t d0 = dc * kNaxKvD;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t lm = sg * 4u + r;
          if (lm < m_valid) {
            const float ps = tg.p_scale[lm];
            #pragma unroll
            for (uint32_t e = 0u; e < kEpl; ++e) {
              const uint32_t d = uint32_t(lane) * kEpl + e;
              if (d >= d0 && d < d0 + kNaxKvD) {
                o_acc[r][e] = fma(float(tg.sc_i32[lm * kNaxKvD + (d - d0)]), ps, o_acc[r][e]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Single inverse WHT per row
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t lm = sg * 4u + r;
      if (lm < m_valid && tg.row_nan[lm] == 0u && tg.l[lm] > 0.0f) {
        if constexpr (HEAD_DIM == 128) {
          mtplx::wht_d128_inplace(o_acc[r], lane);
        } else {
          mtplx::wht_d256_inplace(o_acc[r], lane);
        }
      }
    }
  }

  // Optional lossless BF16/FP16 tail merge
  if (t_end > t_begin) {
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t lm = sg * 4u + r;
      if (lm >= m_valid || tg.row_nan[lm] != 0u) { continue; }
      const uint32_t q_pos = (desc.q_len > 1u) ? ((row_base + lm) % desc.q_len) : 0u;
      const uint32_t kv_lim = is_causal
          ? (total_kv_len - desc.q_len + q_pos + 1u)
          : total_kv_len;
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + lm) * uint64_t(D);
      float q_u[kEpl];
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        q_u[e] = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
      }
      float mv_c = tg.mv[lm];
      float l_c = tg.l[lm];
      for (uint32_t tj = t_begin; tj < t_end; ++tj) {
        if (desc.quant_len + tj >= kv_lim) { continue; }
        const uint64_t kv_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
        float kf[kEpl], vf[kEpl];
        uint32_t kn = 0u, vn = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          const float kv = mtplx::load_f16_or_bf16(k_tail, kv_off + uint64_t(d), is_bf16);
          const float vv = mtplx::load_f16_or_bf16(v_tail, kv_off + uint64_t(d), is_bf16);
          if (mtplx::is_nan_f32(kv)) { kn = 1u; }
          if (mtplx::is_nan_f32(vv)) { vn = 1u; }
          kf[e] = kv; vf[e] = vv;
        }
        if (simd_or(kn | vn) != 0u) {
          if (lane == 0u) { tg.row_nan[lm] = 1u; }
          break;
        }
        float dl = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { dl = fma(q_u[e], kf[e], dl); }
        const float logit2 = simd_sum(dl) * scale_log2;
        if (mtplx::is_nan_f32(logit2)) {
          if (lane == 0u) { tg.row_nan[lm] = 1u; }
          break;
        }
        const float m_new = (l_c > 0.0f) ? max(mv_c, logit2) : logit2;
        const float alpha = (l_c > 0.0f) ? exp2(mv_c - m_new) : 0.0f;
        const float w_j = exp2(logit2 - m_new);
        l_c = fma(alpha, l_c, w_j);
        mv_c = m_new;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { o_acc[r][e] = fma(alpha, o_acc[r][e], w_j * vf[e]); }
      }
      if (lane == 0u) { tg.mv[lm] = mv_c; tg.l[lm] = l_c; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write final output (num_splits == 1) or Split-KV partials (num_splits > 1)
  const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);
  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t lm = sg * 4u + r;
    if (lm >= m_valid) { continue; }
    const uint32_t rnan = tg.row_nan[lm];
    const float l_tot = tg.l[lm];
    const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(row_base + lm);
    if (num_splits == 1u) {
      const float inv_l = (rnan == 0u && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      const uint64_t out_off = row_flat * uint64_t(D);
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        out[out_off + uint64_t(uint32_t(lane) * kEpl + e)] =
            (rnan != 0u) ? mtplx::quiet_nan_f32() : (o_acc[r][e] * inv_l);
      }
    } else {
      const uint64_t s_idx = uint64_t(split_idx) * total_row_slots + row_flat;
      if (lane == 0u) {
        partial_m[s_idx] = (l_tot > 0.0f) ? (tg.mv[lm] * kLn2) : -1e38f;
        partial_l[s_idx] = l_tot;
        partial_nan[s_idx] = (rnan != 0u) ? 1u : 0u;
      }
      const uint64_t po_off = s_idx * uint64_t(D);
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        partial_o[po_off + uint64_t(uint32_t(lane) * kEpl + e)] =
            (rnan != 0u) ? mtplx::quiet_nan_f32() : o_acc[r][e];
      }
    }
  }

// END _KV_ROT_INT8_NAX_SOURCE

// MARK: - _KV_ROT_K5V4_DECODE_SOURCE

  constexpr uint32_t D = uint32_t(HEAD_DIM);
  constexpr uint32_t kEpl = D >> 5;
  constexpr uint32_t kWpl = kEpl >> 2;
  constexpr uint32_t kRowW = D >> 2;
  constexpr uint32_t kWordsPerTok = (D * 5u) >> 5;
  constexpr uint32_t vWordsPerTok = (D * 4u) >> 5;
  constexpr uint32_t kQChunk = uint32_t(Q_CHUNK);
  constexpr bool kHalfAcc = (HALF_ACC != 0);

  const mtplx::MtplxSmodeKvRotDesc desc =
      *reinterpret_cast<const device mtplx::MtplxSmodeKvRotDesc*>(desc_u32);
  const uint32_t kv_cap = kv_cap_buf[0];

  const uint32_t kv_head = threadgroup_position_in_grid.x;
  const uint32_t q_chunk_idx = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);

  const uint32_t num_splits = max(desc.num_splits, 1u);
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u || split_idx >= num_splits) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  const uint32_t row_base = q_chunk_idx * kQChunk;
  if (row_base >= total_rows) {
    return;
  }
  const uint32_t q_valid = min(kQChunk, total_rows - row_base);
  const uint32_t gsize = (desc.group_size == 64u) ? 64u : 32u;
  const uint32_t num_groups = D / gsize;
  const uint32_t lane_grp = (uint32_t(lane) * kEpl) / gsize;
  const bool is_bf16 = (desc.tail_is_bf16 != 0u);
  const uint32_t total_kv_len = desc.quant_len + desc.fp16_tail_len;

  const uint32_t raw_chunk = (total_kv_len + num_splits - 1u) / num_splits;
  const uint32_t split_chunk = (raw_chunk == 0u) ? 0u : ((raw_chunk + 31u) & ~31u);
  const uint32_t kv_begin = min(total_kv_len, split_idx * split_chunk);
  const uint32_t kv_end = min(total_kv_len, kv_begin + split_chunk);
  const uint32_t q_begin = min(kv_begin, desc.quant_len);
  const uint32_t q_end = min(kv_end, desc.quant_len);
  const uint32_t t_begin = (kv_begin > desc.quant_len) ? (kv_begin - desc.quant_len) : 0u;
  const uint32_t t_end = (kv_end > desc.quant_len) ? (kv_end - desc.quant_len) : 0u;

  const uint64_t q_head_base = uint64_t(kv_head) * uint64_t(total_rows) * uint64_t(D);
  const uint64_t k_head_words = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(kWordsPerTok);
  const uint64_t v_head_words = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(vWordsPerTok);
  const uint64_t g_head_base = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(num_groups);
  const uint64_t kv_tail_base = uint64_t(kv_head) * uint64_t(desc.fp16_tail_len) * uint64_t(D);
  const float scale_log2 = desc.softmax_scale * kLog2E;

  threadgroup DecodeSharedTg<D> tg;

  // Step 1: Collaboratively WHT-rotate Q into union TG SRAM (1 SG per head!).
  for (uint32_t r = sg; r < kQChunk; r += kDecNumSGs) {
    if (r < q_valid) {
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + r) * uint64_t(D);
      float qf[kEpl];
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        const float qv = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
        if (mtplx::is_nan_f32(qv)) { lnan = 1u; }
        qf[e] = qv;
      }
      const uint32_t any_nan = simd_or(lnan);
      if (lane == 0u) { tg.sg_nan[r] = any_nan; }
      if (q_end > q_begin && any_nan == 0u) {
        if constexpr (HEAD_DIM == 128) {
          mtplx::wht_d128_inplace(qf, lane);
        } else {
          mtplx::wht_d256_inplace(qf, lane);
        }
        float lmax = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { lmax = max(lmax, abs(qf[e])); }
        const float amax = simd_max(lmax);
        const float inv_q = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
        if (lane == 0u) { tg.q_sc[r] = amax; }
        #pragma unroll
        for (uint32_t w = 0u; w < kWpl; ++w) {
          tg.q_h4[r * kRowW + uint32_t(lane) * kWpl + w] = half4(
              half(qf[w * 4u + 0u] * inv_q), half(qf[w * 4u + 1u] * inv_q),
              half(qf[w * 4u + 2u] * inv_q), half(qf[w * 4u + 3u] * inv_q));
        }
      } else if (lane == 0u) {
        tg.q_sc[r] = 0.0f;
      }
    } else if (lane == 0u) {
      tg.sg_nan[r] = 0u;
      tg.q_sc[r] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  half4 oh_acc[kQChunk][kHalfAcc ? kWpl : 1u];
  float of_acc[kQChunk][kHalfAcc ? 1u : kEpl];
  float q_sum[kQChunk];
  float z_acc[kQChunk];
  float m_cur[kQChunk];
  float l_cur[kQChunk];
  uint32_t nan_cur[kQChunk];

  #pragma unroll
  for (uint32_t r = 0u; r < kQChunk; ++r) {
    m_cur[r] = -1e38f;
    l_cur[r] = 0.0f;
    z_acc[r] = 0.0f;
    nan_cur[r] = (r < q_valid) ? tg.sg_nan[r] : 0u;
    float qs_lane = 0.0f;
    if (r < q_valid && q_end > q_begin && nan_cur[r] == 0u) {
      #pragma unroll
      for (uint32_t w = 0u; w < kWpl; ++w) {
        const half4 qh = tg.q_h4[r * kRowW + uint32_t(lane) * kWpl + w];
        qs_lane += (float(qh.x) + float(qh.y)) + (float(qh.z) + float(qh.w));
      }
    }
    q_sum[r] = qs_lane;
    if constexpr (kHalfAcc) {
      #pragma unroll
      for (uint32_t w = 0u; w < kWpl; ++w) { oh_acc[r][w] = half4(0.0h); }
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) { of_acc[r][e] = 0.0f; }
    }
  }

  // Hoist 20-bit 5-bit-K extraction word & shift constants outside token loop!
  const uint32_t bit0_a = uint32_t(lane) * ((HEAD_DIM == 128) ? 20u : 40u);
  const uint32_t wa = bit0_a >> 5, offa = bit0_a & 31u, rsha = 32u - offa;
  const bool cross_a = (offa > 12u);
  const uint32_t bit0_b = bit0_a + 20u;
  const uint32_t wb = bit0_b >> 5, offb = bit0_b & 31u, rshb = 32u - offb;
  const bool cross_b = (offb > 12u);

  if (q_end > q_begin) {
    const bool is_paged = (desc.page_size != 0u);
    uint32_t any_kv_nan = 0u;
    uint32_t j = q_begin + sg;

    if constexpr (HEAD_DIM == 128) {
      for (; j + 12u < q_end; j += 16u) {
        const uint32_t p0 = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
        const uint32_t p1 = is_paged ? dec_resolve_phys(j + 4u, desc.page_size, page_table) : (j + 4u);
        const uint32_t p2 = is_paged ? dec_resolve_phys(j + 8u, desc.page_size, page_table) : (j + 8u);
        const uint32_t p3 = is_paged ? dec_resolve_phys(j + 12u, desc.page_size, page_table) : (j + 12u);

        const uint64_t g0 = g_head_base + uint64_t(p0) * uint64_t(num_groups) + uint64_t(lane_grp);
        const uint64_t g1 = g_head_base + uint64_t(p1) * uint64_t(num_groups) + uint64_t(lane_grp);
        const uint64_t g2 = g_head_base + uint64_t(p2) * uint64_t(num_groups) + uint64_t(lane_grp);
        const uint64_t g3 = g_head_base + uint64_t(p3) * uint64_t(num_groups) + uint64_t(lane_grp);

        const float ks0 = float(k_scales[g0]), kz0 = float(k_zeros[g0]);
        const float ks1 = float(k_scales[g1]), kz1 = float(k_zeros[g1]);
        const float ks2 = float(k_scales[g2]), kz2 = float(k_zeros[g2]);
        const float ks3 = float(k_scales[g3]), kz3 = float(k_zeros[g3]);
        const float vs0 = float(v_scales[g0]), vz0 = float(v_zeros[g0]);
        const float vs1 = float(v_scales[g1]), vz1 = float(v_zeros[g1]);
        const float vs2 = float(v_scales[g2]), vz2 = float(v_zeros[g2]);
        const float vs3 = float(v_scales[g3]), vz3 = float(v_zeros[g3]);
        any_kv_nan |= (mtplx::is_nan_f32(ks0) || mtplx::is_nan_f32(kz0) ||
                       mtplx::is_nan_f32(ks1) || mtplx::is_nan_f32(kz1) ||
                       mtplx::is_nan_f32(ks2) || mtplx::is_nan_f32(kz2) ||
                       mtplx::is_nan_f32(ks3) || mtplx::is_nan_f32(kz3) ||
                       mtplx::is_nan_f32(vs0) || mtplx::is_nan_f32(vz0) ||
                       mtplx::is_nan_f32(vs1) || mtplx::is_nan_f32(vz1) ||
                       mtplx::is_nan_f32(vs2) || mtplx::is_nan_f32(vz2) ||
                       mtplx::is_nan_f32(vs3) || mtplx::is_nan_f32(vz3)) ? 1u : 0u;

        const uint32_t kb0 = dec_extract_20b_pre(k_packed_5b + k_head_words + uint64_t(p0) * uint64_t(kWordsPerTok), wa, offa, rsha, cross_a);
        const uint32_t kb1 = dec_extract_20b_pre(k_packed_5b + k_head_words + uint64_t(p1) * uint64_t(kWordsPerTok), wa, offa, rsha, cross_a);
        const uint32_t kb2 = dec_extract_20b_pre(k_packed_5b + k_head_words + uint64_t(p2) * uint64_t(kWordsPerTok), wa, offa, rsha, cross_a);
        const uint32_t kb3 = dec_extract_20b_pre(k_packed_5b + k_head_words + uint64_t(p3) * uint64_t(kWordsPerTok), wa, offa, rsha, cross_a);
        const half4 kh0 = half4(half(kb0 & 31u), half((kb0 >> 5) & 31u), half((kb0 >> 10) & 31u), half((kb0 >> 15) & 31u));
        const half4 kh1 = half4(half(kb1 & 31u), half((kb1 >> 5) & 31u), half((kb1 >> 10) & 31u), half((kb1 >> 15) & 31u));
        const half4 kh2 = half4(half(kb2 & 31u), half((kb2 >> 5) & 31u), half((kb2 >> 10) & 31u), half((kb2 >> 15) & 31u));
        const half4 kh3 = half4(half(kb3 & 31u), half((kb3 >> 5) & 31u), half((kb3 >> 10) & 31u), half((kb3 >> 15) & 31u));

        const uint32_t v0 = uint32_t(reinterpret_cast<const device uint16_t*>(v_packed_4b + v_head_words + uint64_t(p0) * uint64_t(vWordsPerTok))[uint32_t(lane)]);
        const uint32_t v1 = uint32_t(reinterpret_cast<const device uint16_t*>(v_packed_4b + v_head_words + uint64_t(p1) * uint64_t(vWordsPerTok))[uint32_t(lane)]);
        const uint32_t v2 = uint32_t(reinterpret_cast<const device uint16_t*>(v_packed_4b + v_head_words + uint64_t(p2) * uint64_t(vWordsPerTok))[uint32_t(lane)]);
        const uint32_t v3 = uint32_t(reinterpret_cast<const device uint16_t*>(v_packed_4b + v_head_words + uint64_t(p3) * uint64_t(vWordsPerTok))[uint32_t(lane)]);
        const half4 vh0 = half4(half(v0 & 15u), half((v0 >> 4) & 15u), half((v0 >> 8) & 15u), half((v0 >> 12) & 15u));
        const half4 vh1 = half4(half(v1 & 15u), half((v1 >> 4) & 15u), half((v1 >> 8) & 15u), half((v1 >> 12) & 15u));
        const half4 vh2 = half4(half(v2 & 15u), half((v2 >> 4) & 15u), half((v2 >> 8) & 15u), half((v2 >> 12) & 15u));
        const half4 vh3 = half4(half(v3 & 15u), half((v3 >> 4) & 15u), half((v3 >> 8) & 15u), half((v3 >> 12) & 15u));

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid) { continue; }
          const half4 qh = tg.q_h4[r * kRowW + uint32_t(lane)];
          const float qs = q_sum[r];
          const float qm = tg.q_sc[r] * scale_log2;
          const float lg0 = simd_sum(fma(ks0, float(dot(qh, kh0)), kz0 * qs)) * qm;
          const float lg1 = simd_sum(fma(ks1, float(dot(qh, kh1)), kz1 * qs)) * qm;
          const float lg2 = simd_sum(fma(ks2, float(dot(qh, kh2)), kz2 * qs)) * qm;
          const float lg3 = simd_sum(fma(ks3, float(dot(qh, kh3)), kz3 * qs)) * qm;
          const float m_blk = max(max(lg0, lg1), max(lg2, lg3));
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], m_blk) : m_blk;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float w0 = exp2(lg0 - m_new), w1 = exp2(lg1 - m_new);
          const float w2 = exp2(lg2 - m_new), w3 = exp2(lg3 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], (w0 + w1) + (w2 + w3));
          m_cur[r] = m_new;
          z_acc[r] = fma(alpha, z_acc[r], fma(w0, vz0, fma(w1, vz1, fma(w2, vz2, w3 * vz3))));
          if constexpr (kHalfAcc) {
            const half4 dv = fma(half4(half(w0 * vs0 * 0.0625f)), vh0,
                             fma(half4(half(w1 * vs1 * 0.0625f)), vh1,
                             fma(half4(half(w2 * vs2 * 0.0625f)), vh2, half4(half(w3 * vs3 * 0.0625f)) * vh3)));
            oh_acc[r][0] = fma(half4(half(alpha)), oh_acc[r][0], dv);
          } else {
            const float4 dv = fma(float4(w0 * vs0), float4(vh0),
                              fma(float4(w1 * vs1), float4(vh1),
                              fma(float4(w2 * vs2), float4(vh2), float4(w3 * vs3) * float4(vh3))));
            of_acc[r][0] = fma(alpha, of_acc[r][0], dv.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], dv.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], dv.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], dv.w);
          }
        }
      }
    } else {
      for (; j + 4u < q_end; j += 8u) {
        const uint32_t p0 = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
        const uint32_t p1 = is_paged ? dec_resolve_phys(j + 4u, desc.page_size, page_table) : (j + 4u);

        const uint64_t g0 = g_head_base + uint64_t(p0) * uint64_t(num_groups) + uint64_t(lane_grp);
        const uint64_t g1 = g_head_base + uint64_t(p1) * uint64_t(num_groups) + uint64_t(lane_grp);
        const float ks0 = float(k_scales[g0]), kz0 = float(k_zeros[g0]);
        const float ks1 = float(k_scales[g1]), kz1 = float(k_zeros[g1]);
        const float vs0 = float(v_scales[g0]), vz0 = float(v_zeros[g0]);
        const float vs1 = float(v_scales[g1]), vz1 = float(v_zeros[g1]);
        any_kv_nan |= (mtplx::is_nan_f32(ks0) || mtplx::is_nan_f32(kz0) ||
                       mtplx::is_nan_f32(ks1) || mtplx::is_nan_f32(kz1) ||
                       mtplx::is_nan_f32(vs0) || mtplx::is_nan_f32(vz0) ||
                       mtplx::is_nan_f32(vs1) || mtplx::is_nan_f32(vz1)) ? 1u : 0u;

        const device uint32_t* kr0 = k_packed_5b + k_head_words + uint64_t(p0) * uint64_t(kWordsPerTok);
        const device uint32_t* kr1 = k_packed_5b + k_head_words + uint64_t(p1) * uint64_t(kWordsPerTok);
        const uint32_t k0a = dec_extract_20b_pre(kr0, wa, offa, rsha, cross_a);
        const uint32_t k0b = dec_extract_20b_pre(kr0, wb, offb, rshb, cross_b);
        const uint32_t k1a = dec_extract_20b_pre(kr1, wa, offa, rsha, cross_a);
        const uint32_t k1b = dec_extract_20b_pre(kr1, wb, offb, rshb, cross_b);
        const half4 kh0a = half4(half(k0a & 31u), half((k0a >> 5) & 31u), half((k0a >> 10) & 31u), half((k0a >> 15) & 31u));
        const half4 kh0b = half4(half(k0b & 31u), half((k0b >> 5) & 31u), half((k0b >> 10) & 31u), half((k0b >> 15) & 31u));
        const half4 kh1a = half4(half(k1a & 31u), half((k1a >> 5) & 31u), half((k1a >> 10) & 31u), half((k1a >> 15) & 31u));
        const half4 kh1b = half4(half(k1b & 31u), half((k1b >> 5) & 31u), half((k1b >> 10) & 31u), half((k1b >> 15) & 31u));

        const uint32_t v0 = v_packed_4b[v_head_words + uint64_t(p0) * uint64_t(vWordsPerTok) + uint64_t(lane)];
        const uint32_t v1 = v_packed_4b[v_head_words + uint64_t(p1) * uint64_t(vWordsPerTok) + uint64_t(lane)];
        const half4 vh0a = half4(half(v0 & 15u), half((v0 >> 4) & 15u), half((v0 >> 8) & 15u), half((v0 >> 12) & 15u));
        const half4 vh0b = half4(half((v0 >> 16) & 15u), half((v0 >> 20) & 15u), half((v0 >> 24) & 15u), half((v0 >> 28) & 15u));
        const half4 vh1a = half4(half(v1 & 15u), half((v1 >> 4) & 15u), half((v1 >> 8) & 15u), half((v1 >> 12) & 15u));
        const half4 vh1b = half4(half((v1 >> 16) & 15u), half((v1 >> 20) & 15u), half((v1 >> 24) & 15u), half((v1 >> 28) & 15u));

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid) { continue; }
          const half4 qa = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 0u];
          const half4 qb = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 1u];
          const float qs = q_sum[r];
          const float qm = tg.q_sc[r] * scale_log2;
          const float d0 = float(dot(qa, kh0a)) + float(dot(qb, kh0b));
          const float d1 = float(dot(qa, kh1a)) + float(dot(qb, kh1b));
          const float lg0 = simd_sum(fma(ks0, d0, kz0 * qs)) * qm;
          const float lg1 = simd_sum(fma(ks1, d1, kz1 * qs)) * qm;
          const float m_blk = max(lg0, lg1);
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], m_blk) : m_blk;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float w0 = exp2(lg0 - m_new), w1 = exp2(lg1 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], w0 + w1);
          m_cur[r] = m_new;
          z_acc[r] = fma(alpha, z_acc[r], fma(w0, vz0, w1 * vz1));
          if constexpr (kHalfAcc) {
            const half4 ha = half4(half(alpha));
            const half4 hu0 = half4(half(w0 * vs0 * 0.0625f)), hu1 = half4(half(w1 * vs1 * 0.0625f));
            oh_acc[r][0] = fma(ha, oh_acc[r][0], fma(hu0, vh0a, hu1 * vh1a));
            oh_acc[r][1] = fma(ha, oh_acc[r][1], fma(hu0, vh0b, hu1 * vh1b));
          } else {
            const float4 dva = fma(float4(w0 * vs0), float4(vh0a), float4(w1 * vs1) * float4(vh1a));
            const float4 dvb = fma(float4(w0 * vs0), float4(vh0b), float4(w1 * vs1) * float4(vh1b));
            of_acc[r][0] = fma(alpha, of_acc[r][0], dva.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], dva.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], dva.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], dva.w);
            of_acc[r][4] = fma(alpha, of_acc[r][4], dvb.x);
            of_acc[r][5] = fma(alpha, of_acc[r][5], dvb.y);
            of_acc[r][6] = fma(alpha, of_acc[r][6], dvb.z);
            of_acc[r][7] = fma(alpha, of_acc[r][7], dvb.w);
          }
        }
      }
    }

    // Remainder loop
    for (; j < q_end; j += kDecNumSGs) {
      const uint32_t phys = is_paged ? dec_resolve_phys(j, desc.page_size, page_table) : j;
      const uint64_t g_idx = g_head_base + uint64_t(phys) * uint64_t(num_groups) + uint64_t(lane_grp);
      const float ks = float(k_scales[g_idx]), kz = float(k_zeros[g_idx]);
      const float vs = float(v_scales[g_idx]), vz = float(v_zeros[g_idx]);
      any_kv_nan |= (mtplx::is_nan_f32(ks) || mtplx::is_nan_f32(kz) ||
                     mtplx::is_nan_f32(vs) || mtplx::is_nan_f32(vz)) ? 1u : 0u;

      const device uint32_t* k_row = k_packed_5b + k_head_words + uint64_t(phys) * uint64_t(kWordsPerTok);
      const device uint32_t* v_row = v_packed_4b + v_head_words + uint64_t(phys) * uint64_t(vWordsPerTok);

      if constexpr (HEAD_DIM == 128) {
        const uint32_t kb = dec_extract_20b_pre(k_row, wa, offa, rsha, cross_a);
        const half4 kh = half4(half(kb & 31u), half((kb >> 5) & 31u), half((kb >> 10) & 31u), half((kb >> 15) & 31u));
        const uint32_t v16 = uint32_t(reinterpret_cast<const device uint16_t*>(v_row)[uint32_t(lane)]);
        const half4 vh = half4(half(v16 & 15u), half((v16 >> 4) & 15u), half((v16 >> 8) & 15u), half((v16 >> 12) & 15u));

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid || nan_cur[r] != 0u) { continue; }
          const half4 qh = tg.q_h4[r * kRowW + uint32_t(lane)];
          const float logit2 = simd_sum(fma(ks, float(dot(qh, kh)), kz * q_sum[r])) * (tg.q_sc[r] * scale_log2);
          if (mtplx::is_nan_f32(logit2)) { nan_cur[r] = 1u; continue; }
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], logit2) : logit2;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float w_j = exp2(logit2 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], w_j);
          m_cur[r] = m_new;
          z_acc[r] = fma(alpha, z_acc[r], w_j * vz);
          if constexpr (kHalfAcc) {
            oh_acc[r][0] = fma(half4(half(alpha)), oh_acc[r][0], half4(half(w_j * vs * 0.0625f)) * vh);
          } else {
            const float4 vf = float4(vh) * (w_j * vs);
            of_acc[r][0] = fma(alpha, of_acc[r][0], vf.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], vf.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], vf.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], vf.w);
          }
        }
      } else {
        const uint32_t kba = dec_extract_20b_pre(k_row, wa, offa, rsha, cross_a);
        const uint32_t kbb = dec_extract_20b_pre(k_row, wb, offb, rshb, cross_b);
        const half4 kha = half4(half(kba & 31u), half((kba >> 5) & 31u), half((kba >> 10) & 31u), half((kba >> 15) & 31u));
        const half4 khb = half4(half(kbb & 31u), half((kbb >> 5) & 31u), half((kbb >> 10) & 31u), half((kbb >> 15) & 31u));
        const uint32_t v32 = v_row[uint32_t(lane)];
        const half4 vha = half4(half(v32 & 15u), half((v32 >> 4) & 15u), half((v32 >> 8) & 15u), half((v32 >> 12) & 15u));
        const half4 vhb = half4(half((v32 >> 16) & 15u), half((v32 >> 20) & 15u), half((v32 >> 24) & 15u), half((v32 >> 28) & 15u));

        #pragma unroll
        for (uint32_t r = 0u; r < kQChunk; ++r) {
          if (r >= q_valid || nan_cur[r] != 0u) { continue; }
          const half4 qa = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 0u];
          const half4 qb = tg.q_h4[r * kRowW + uint32_t(lane) * 2u + 1u];
          const float d = float(dot(qa, kha)) + float(dot(qb, khb));
          const float logit2 = simd_sum(fma(ks, d, kz * q_sum[r])) * (tg.q_sc[r] * scale_log2);
          if (mtplx::is_nan_f32(logit2)) { nan_cur[r] = 1u; continue; }
          const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], logit2) : logit2;
          const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
          const float w_j = exp2(logit2 - m_new);
          l_cur[r] = fma(alpha, l_cur[r], w_j);
          m_cur[r] = m_new;
          z_acc[r] = fma(alpha, z_acc[r], w_j * vz);
          if constexpr (kHalfAcc) {
            const half4 ha = half4(half(alpha)), hu = half4(half(w_j * vs * 0.0625f));
            oh_acc[r][0] = fma(ha, oh_acc[r][0], hu * vha);
            oh_acc[r][1] = fma(ha, oh_acc[r][1], hu * vhb);
          } else {
            const float4 vfa = float4(vha) * (w_j * vs), vfb = float4(vhb) * (w_j * vs);
            of_acc[r][0] = fma(alpha, of_acc[r][0], vfa.x);
            of_acc[r][1] = fma(alpha, of_acc[r][1], vfa.y);
            of_acc[r][2] = fma(alpha, of_acc[r][2], vfa.z);
            of_acc[r][3] = fma(alpha, of_acc[r][3], vfa.w);
            of_acc[r][4] = fma(alpha, of_acc[r][4], vfb.x);
            of_acc[r][5] = fma(alpha, of_acc[r][5], vfb.y);
            of_acc[r][6] = fma(alpha, of_acc[r][6], vfb.z);
            of_acc[r][7] = fma(alpha, of_acc[r][7], vfb.w);
          }
        }
      }
    }

    if (simd_or(any_kv_nan) != 0u) {
      #pragma unroll
      for (uint32_t r = 0u; r < kQChunk; ++r) {
        if (r < q_valid) { nan_cur[r] = 1u; }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);
  for (uint32_t r = 0u; r < q_valid; ++r) {
    float o_f[kEpl];
    if constexpr (kHalfAcc) {
      #pragma unroll
      for (uint32_t w = 0u; w < kWpl; ++w) {
        const float4 fw = float4(oh_acc[r][w]) * 16.0f + z_acc[r];
        o_f[w * 4u + 0u] = fw.x;
        o_f[w * 4u + 1u] = fw.y;
        o_f[w * 4u + 2u] = fw.z;
        o_f[w * 4u + 3u] = fw.w;
      }
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) { o_f[e] = of_acc[r][e] + z_acc[r]; }
    }

    if (q_end > q_begin && nan_cur[r] == 0u && l_cur[r] > 0.0f) {
      if constexpr (HEAD_DIM == 128) {
        mtplx::wht_d128_inplace(o_f, lane);
      } else {
        mtplx::wht_d256_inplace(o_f, lane);
      }
    }

    if (t_end > t_begin && nan_cur[r] == 0u) {
      const uint64_t q_row_off = q_head_base + uint64_t(row_base + r) * uint64_t(D);
      float q_unrot[kEpl];
      #pragma unroll
      for (uint32_t e = 0u; e < kEpl; ++e) {
        q_unrot[e] = mtplx::load_f16_or_bf16(
            q_in, q_row_off + uint64_t(uint32_t(lane) * kEpl + e), is_bf16);
      }
      for (uint32_t tj = t_begin + sg; tj < t_end; tj += kDecNumSGs) {
        const uint64_t kv_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
        float kf[kEpl], vf[kEpl];
        uint32_t kn = 0u, vn = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          const float kv = mtplx::load_f16_or_bf16(k_tail, kv_off + uint64_t(d), is_bf16);
          const float vv = mtplx::load_f16_or_bf16(v_tail, kv_off + uint64_t(d), is_bf16);
          if (mtplx::is_nan_f32(kv)) { kn = 1u; }
          if (mtplx::is_nan_f32(vv)) { vn = 1u; }
          kf[e] = kv; vf[e] = vv;
        }
        if (simd_or(kn | vn) != 0u) { nan_cur[r] = 1u; break; }
        float dl = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { dl = fma(q_unrot[e], kf[e], dl); }
        const float logit2 = simd_sum(dl) * scale_log2;
        if (mtplx::is_nan_f32(logit2)) { nan_cur[r] = 1u; break; }
        const float m_new = (l_cur[r] > 0.0f) ? max(m_cur[r], logit2) : logit2;
        const float alpha = (l_cur[r] > 0.0f) ? exp2(m_cur[r] - m_new) : 0.0f;
        const float w_j = exp2(logit2 - m_new);
        l_cur[r] = fma(alpha, l_cur[r], w_j);
        m_cur[r] = m_new;
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) { o_f[e] = fma(alpha, o_f[e], w_j * vf[e]); }
      }
    }

    if (lane == 0u) {
      tg.sg_m[sg] = (l_cur[r] > 0.0f) ? m_cur[r] : -1e38f;
      tg.sg_l[sg] = l_cur[r];
      tg.sg_nan[sg] = nan_cur[r];
    }
    #pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) {
      tg.sg_o[sg * D + uint32_t(lane) * kEpl + e] = o_f[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint32_t any_nan = tg.sg_nan[0] | tg.sg_nan[1] | tg.sg_nan[2] | tg.sg_nan[3];
      float m_tot_log2 = -1e38f;
      #pragma unroll
      for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
        if (tg.sg_l[s] > 0.0f) { m_tot_log2 = max(m_tot_log2, tg.sg_m[s]); }
      }
      float w_s[kDecNumSGs];
      float l_tot = 0.0f;
      #pragma unroll
      for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
        w_s[s] = (tg.sg_l[s] > 0.0f) ? exp2(tg.sg_m[s] - m_tot_log2) : 0.0f;
        l_tot = fma(w_s[s], tg.sg_l[s], l_tot);
      }

      const uint32_t global_row = row_base + r;
      const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(global_row);

      if (num_splits == 1u) {
        const float inv_l = (any_nan == 0u && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const uint64_t out_off = row_flat * uint64_t(D);
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          float acc = 0.0f;
          #pragma unroll
          for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
            acc = fma(w_s[s], tg.sg_o[s * D + d], acc);
          }
          out[out_off + uint64_t(d)] = (any_nan != 0u) ? mtplx::quiet_nan_f32() : (acc * inv_l);
        }
      } else {
        const uint64_t split_row_idx = uint64_t(split_idx) * total_row_slots + row_flat;
        if (lane == 0u) {
          partial_m[split_row_idx] = (l_tot > 0.0f) ? (m_tot_log2 * kLn2) : -1e38f;
          partial_l[split_row_idx] = l_tot;
          partial_nan[split_row_idx] = (any_nan != 0u) ? 1u : 0u;
        }
        const uint64_t po_off = split_row_idx * uint64_t(D);
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
          const uint32_t d = uint32_t(lane) * kEpl + e;
          float acc = 0.0f;
          #pragma unroll
          for (uint32_t s = 0u; s < kDecNumSGs; ++s) {
            acc = fma(w_s[s], tg.sg_o[s * D + d], acc);
          }
          partial_o[po_off + uint64_t(d)] = (any_nan != 0u) ? mtplx::quiet_nan_f32() : acc;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

// END _KV_ROT_K5V4_DECODE_SOURCE
