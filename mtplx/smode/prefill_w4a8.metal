// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prefill_w4a8.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _W4A8_FAST_HEADER_EXTRA

namespace {
inline half4 sb_i8x4_to_h4(uint32_t w) {
  const vec<int8_t, 4> b = as_type<vec<int8_t, 4>>(w);
  return half4(half(b[0]), half(b[1]), half(b[2]), half(b[3]));
}

inline half4 sb_u4x4_lo_h4(uint32_t w) {
  return half4(
      half(w & 0xFu),
      half((w >> 4) & 0xFu),
      half((w >> 8) & 0xFu),
      half((w >> 12) & 0xFu));
}

inline half4 sb_u4x4_hi_h4(uint32_t w) {
  return half4(
      half((w >> 16) & 0xFu),
      half((w >> 20) & 0xFu),
      half((w >> 24) & 0xFu),
      half((w >> 28) & 0xFu));
}

inline int32_t sb_dot_i8_u8(uint32_t a_i8, uint32_t w_u8) {
  const vec<int8_t, 4> va = as_type<vec<int8_t, 4>>(a_i8);
  const vec<uint8_t, 4> vw = as_type<vec<uint8_t, 4>>(w_u8);
  return (int32_t(va[0]) * int32_t(vw[0]) + int32_t(va[1]) * int32_t(vw[1]))
       + (int32_t(va[2]) * int32_t(vw[2]) + int32_t(va[3]) * int32_t(vw[3]));
}

inline int32_t moe_dot_i8x4(uint32_t a, uint32_t b) {
  const vec<int8_t, 4> va = as_type<vec<int8_t, 4>>(a);
  const vec<int8_t, 4> vb = as_type<vec<int8_t, 4>>(b);
  const short s0 = short(va[0]) * short(vb[0]);
  const short s1 = short(va[1]) * short(vb[1]);
  const short s2 = short(va[2]) * short(vb[2]);
  const short s3 = short(va[3]) * short(vb[3]);
  return int32_t(s0 + s1) + int32_t(s2 + s3);
}
}  // namespace

// END _W4A8_FAST_HEADER_EXTRA

// MARK: - _QUANT_ACT_INT8_FAST_SOURCE

  const uint32_t M = meta[0];
  const uint32_t K = meta[1];
  const uint32_t io_dtype = meta[2];
  const uint32_t m = threadgroup_position_in_grid.x;
  const uint32_t lid = thread_index_in_threadgroup;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  if (m >= M || K == 0u) { return; }

  const uint64_t row_off = uint64_t(m) * uint64_t(K);
  threadgroup float tg_amax[8];
  threadgroup uint32_t tg_nan[8];

  float lamax = 0.0f;
  uint32_t lnan = 0u;
  const uint32_t K4 = K >> 2;
  if (io_dtype != 2u) {
    const device uint2* x_u2 = reinterpret_cast<const device uint2*>(x_16 + row_off);
    const bool is_bf16 = (io_dtype == 1u);
    for (uint32_t i = lid; i < K4; i += 256u) {
      const uint2 raw = x_u2[i];
      const uint16_t h0 = uint16_t(raw.x & 0xFFFFu), h1 = uint16_t(raw.x >> 16);
      const uint16_t h2 = uint16_t(raw.y & 0xFFFFu), h3 = uint16_t(raw.y >> 16);
      const float v0 = is_bf16 ? mtplx::bf16_bits_to_f32(h0) : float(as_type<half>(h0));
      const float v1 = is_bf16 ? mtplx::bf16_bits_to_f32(h1) : float(as_type<half>(h1));
      const float v2 = is_bf16 ? mtplx::bf16_bits_to_f32(h2) : float(as_type<half>(h2));
      const float v3 = is_bf16 ? mtplx::bf16_bits_to_f32(h3) : float(as_type<half>(h3));
      if (mtplx::is_nan_f32(v0) || mtplx::is_nan_f32(v1) ||
          mtplx::is_nan_f32(v2) || mtplx::is_nan_f32(v3)) {
        lnan = 1u;
      } else {
        lamax = max(lamax, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
      }
    }
  } else {
    const device float4* x_f4 = reinterpret_cast<const device float4*>(x_f32 + row_off);
    for (uint32_t i = lid; i < K4; i += 256u) {
      const float4 v = x_f4[i];
      if (mtplx::is_nan_f32(v.x) || mtplx::is_nan_f32(v.y) ||
          mtplx::is_nan_f32(v.z) || mtplx::is_nan_f32(v.w)) {
        lnan = 1u;
      } else {
        lamax = max(lamax, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
      }
    }
  }
  const float sg_a = simd_max(lamax);
  const uint32_t sg_n = simd_or(lnan);
  if (lane == 0u) { tg_amax[sg] = sg_a; tg_nan[sg] = sg_n; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float av = (lane < 8u) ? tg_amax[lane] : 0.0f;
    const uint32_t nv = (lane < 8u) ? tg_nan[lane] : 0u;
    const float ramax = simd_max(av);
    const uint32_t rnan = simd_or(nv);
    if (lane == 0u) {
      tg_nan[0] = rnan;
      if (rnan != 0u) {
        act_scales[m] = mtplx::quiet_nan_f32();
        tg_amax[0] = 0.0f;
      } else {
        act_scales[m] = (ramax > 0.0f) ? (ramax / 127.0f) : 0.0f;
        tg_amax[0] = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t row_nan = tg_nan[0];
  const float inv_s = tg_amax[0];
  device uint32_t* q_u32 = reinterpret_cast<device uint32_t*>(act_q + row_off);
  if (io_dtype != 2u) {
    const device uint2* x_u2 = reinterpret_cast<const device uint2*>(x_16 + row_off);
    const bool is_bf16 = (io_dtype == 1u);
    for (uint32_t i = lid; i < K4; i += 256u) {
      if (row_nan != 0u) { q_u32[i] = 0u; continue; }
      const uint2 raw = x_u2[i];
      const uint16_t h0 = uint16_t(raw.x & 0xFFFFu), h1 = uint16_t(raw.x >> 16);
      const uint16_t h2 = uint16_t(raw.y & 0xFFFFu), h3 = uint16_t(raw.y >> 16);
      const float v0 = is_bf16 ? mtplx::bf16_bits_to_f32(h0) : float(as_type<half>(h0));
      const float v1 = is_bf16 ? mtplx::bf16_bits_to_f32(h1) : float(as_type<half>(h1));
      const float v2 = is_bf16 ? mtplx::bf16_bits_to_f32(h2) : float(as_type<half>(h2));
      const float v3 = is_bf16 ? mtplx::bf16_bits_to_f32(h3) : float(as_type<half>(h3));
      vec<int8_t, 4> qb;
      qb[0] = int8_t(clamp(int32_t(rint(v0 * inv_s)), -127, 127));
      qb[1] = int8_t(clamp(int32_t(rint(v1 * inv_s)), -127, 127));
      qb[2] = int8_t(clamp(int32_t(rint(v2 * inv_s)), -127, 127));
      qb[3] = int8_t(clamp(int32_t(rint(v3 * inv_s)), -127, 127));
      q_u32[i] = as_type<uint32_t>(qb);
    }
  } else {
    const device float4* x_f4 = reinterpret_cast<const device float4*>(x_f32 + row_off);
    for (uint32_t i = lid; i < K4; i += 256u) {
      if (row_nan != 0u) { q_u32[i] = 0u; continue; }
      const float4 v = x_f4[i];
      vec<int8_t, 4> qb;
      qb[0] = int8_t(clamp(int32_t(rint(v.x * inv_s)), -127, 127));
      qb[1] = int8_t(clamp(int32_t(rint(v.y * inv_s)), -127, 127));
      qb[2] = int8_t(clamp(int32_t(rint(v.z * inv_s)), -127, 127));
      qb[3] = int8_t(clamp(int32_t(rint(v.w * inv_s)), -127, 127));
      q_u32[i] = as_type<uint32_t>(qb);
    }
  }

// END _QUANT_ACT_INT8_FAST_SOURCE

// MARK: - _QUANT_ACT_INT8_WITH_SUM32_SOURCE

  const uint32_t M = meta[0];
  const uint32_t K = meta[1];
  const uint32_t io_dtype = meta[2];
  const uint32_t m = threadgroup_position_in_grid.x;
  const uint32_t lid = thread_index_in_threadgroup;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  if (m >= M || K == 0u) { return; }

  const uint64_t row_off = uint64_t(m) * uint64_t(K);
  threadgroup float tg_amax[8];
  threadgroup uint32_t tg_nan[8];

  float lamax = 0.0f;
  uint32_t lnan = 0u;
  const uint32_t K4 = K >> 2;
  if (io_dtype != 2u) {
    const device uint2* x_u2 = reinterpret_cast<const device uint2*>(x_16 + row_off);
    const bool is_bf16 = (io_dtype == 1u);
    for (uint32_t i = lid; i < K4; i += 256u) {
      const uint2 raw = x_u2[i];
      const uint16_t h0 = uint16_t(raw.x & 0xFFFFu), h1 = uint16_t(raw.x >> 16);
      const uint16_t h2 = uint16_t(raw.y & 0xFFFFu), h3 = uint16_t(raw.y >> 16);
      const float v0 = is_bf16 ? mtplx::bf16_bits_to_f32(h0) : float(as_type<half>(h0));
      const float v1 = is_bf16 ? mtplx::bf16_bits_to_f32(h1) : float(as_type<half>(h1));
      const float v2 = is_bf16 ? mtplx::bf16_bits_to_f32(h2) : float(as_type<half>(h2));
      const float v3 = is_bf16 ? mtplx::bf16_bits_to_f32(h3) : float(as_type<half>(h3));
      if (mtplx::is_nan_f32(v0) || mtplx::is_nan_f32(v1) ||
          mtplx::is_nan_f32(v2) || mtplx::is_nan_f32(v3)) {
        lnan = 1u;
      } else {
        lamax = max(lamax, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
      }
    }
  } else {
    const device float4* x_f4 = reinterpret_cast<const device float4*>(x_f32 + row_off);
    for (uint32_t i = lid; i < K4; i += 256u) {
      const float4 v = x_f4[i];
      if (mtplx::is_nan_f32(v.x) || mtplx::is_nan_f32(v.y) ||
          mtplx::is_nan_f32(v.z) || mtplx::is_nan_f32(v.w)) {
        lnan = 1u;
      } else {
        lamax = max(lamax, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
      }
    }
  }
  const float sg_a = simd_max(lamax);
  const uint32_t sg_n = simd_or(lnan);
  if (lane == 0u) { tg_amax[sg] = sg_a; tg_nan[sg] = sg_n; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float av = (lane < 8u) ? tg_amax[lane] : 0.0f;
    const uint32_t nv = (lane < 8u) ? tg_nan[lane] : 0u;
    const float ramax = simd_max(av);
    const uint32_t rnan = simd_or(nv);
    if (lane == 0u) {
      tg_nan[0] = rnan;
      if (rnan != 0u) {
        act_scales[m] = mtplx::quiet_nan_f32();
        tg_amax[0] = 0.0f;
      } else {
        act_scales[m] = (ramax > 0.0f) ? (ramax / 127.0f) : 0.0f;
        tg_amax[0] = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t row_nan = tg_nan[0];
  const float inv_s = tg_amax[0];
  device uint32_t* q_u32 = reinterpret_cast<device uint32_t*>(act_q + row_off);
  const uint32_t num_blk32 = K >> 5;
  const uint32_t blk_per_sg = 4u;
  const uint32_t sub_b = lane >> 3;
  const uint32_t sub_l = lane & 7u;

  if (io_dtype != 2u) {
    const device uint2* x_u2 = reinterpret_cast<const device uint2*>(x_16 + row_off);
    const bool is_bf16 = (io_dtype == 1u);
    for (uint32_t b0 = sg * blk_per_sg; b0 < num_blk32; b0 += 8u * blk_per_sg) {
      const uint32_t b = b0 + sub_b;
      int32_t s4 = 0;
      if (b < num_blk32) {
        const uint32_t i4 = b * 8u + sub_l;
        if (row_nan != 0u) {
          q_u32[i4] = 0u;
        } else {
          const uint2 raw = x_u2[i4];
          const uint16_t h0 = uint16_t(raw.x & 0xFFFFu), h1 = uint16_t(raw.x >> 16);
          const uint16_t h2 = uint16_t(raw.y & 0xFFFFu), h3 = uint16_t(raw.y >> 16);
          const float v0 = is_bf16 ? mtplx::bf16_bits_to_f32(h0) : float(as_type<half>(h0));
          const float v1 = is_bf16 ? mtplx::bf16_bits_to_f32(h1) : float(as_type<half>(h1));
          const float v2 = is_bf16 ? mtplx::bf16_bits_to_f32(h2) : float(as_type<half>(h2));
          const float v3 = is_bf16 ? mtplx::bf16_bits_to_f32(h3) : float(as_type<half>(h3));
          vec<int8_t, 4> qb;
          qb[0] = int8_t(clamp(int32_t(rint(v0 * inv_s)), -127, 127));
          qb[1] = int8_t(clamp(int32_t(rint(v1 * inv_s)), -127, 127));
          qb[2] = int8_t(clamp(int32_t(rint(v2 * inv_s)), -127, 127));
          qb[3] = int8_t(clamp(int32_t(rint(v3 * inv_s)), -127, 127));
          q_u32[i4] = as_type<uint32_t>(qb);
          s4 = (int32_t(qb[0]) + int32_t(qb[1])) + (int32_t(qb[2]) + int32_t(qb[3]));
        }
      }
      s4 += simd_shuffle_xor(s4, ushort(1));
      s4 += simd_shuffle_xor(s4, ushort(2));
      s4 += simd_shuffle_xor(s4, ushort(4));
      if (sub_l == 0u && b < num_blk32) {
        act_sum32[uint64_t(m) * uint64_t(num_blk32) + uint64_t(b)] = s4;
      }
    }
  } else {
    const device float4* x_f4 = reinterpret_cast<const device float4*>(x_f32 + row_off);
    for (uint32_t b0 = sg * blk_per_sg; b0 < num_blk32; b0 += 8u * blk_per_sg) {
      const uint32_t b = b0 + sub_b;
      int32_t s4 = 0;
      if (b < num_blk32) {
        const uint32_t i4 = b * 8u + sub_l;
        if (row_nan != 0u) {
          q_u32[i4] = 0u;
        } else {
          const float4 v = x_f4[i4];
          vec<int8_t, 4> qb;
          qb[0] = int8_t(clamp(int32_t(rint(v.x * inv_s)), -127, 127));
          qb[1] = int8_t(clamp(int32_t(rint(v.y * inv_s)), -127, 127));
          qb[2] = int8_t(clamp(int32_t(rint(v.z * inv_s)), -127, 127));
          qb[3] = int8_t(clamp(int32_t(rint(v.w * inv_s)), -127, 127));
          q_u32[i4] = as_type<uint32_t>(qb);
          s4 = (int32_t(qb[0]) + int32_t(qb[1])) + (int32_t(qb[2]) + int32_t(qb[3]));
        }
      }
      s4 += simd_shuffle_xor(s4, ushort(1));
      s4 += simd_shuffle_xor(s4, ushort(2));
      s4 += simd_shuffle_xor(s4, ushort(4));
      if (sub_l == 0u && b < num_blk32) {
        act_sum32[uint64_t(m) * uint64_t(num_blk32) + uint64_t(b)] = s4;
      }
    }
  }

// END _QUANT_ACT_INT8_WITH_SUM32_SOURCE

// MARK: - _SMALL_BATCH_DENSE_FUSED_SOURCE

  constexpr uint32_t kM = uint32_t(M_FIXED);
  constexpr uint32_t kGS = uint32_t(GROUP_SIZE);
  constexpr uint32_t kWBits = uint32_t(W_BITS);
  constexpr uint32_t kIoDtype = uint32_t(IO_DTYPE);  // 0=fp16, 1=bf16, 2=fp32
  constexpr bool kSplitKOne = (SPLIT_K_ONE != 0);
  constexpr uint32_t kLanesPerGrp = kGS >> 4;  // 2 (gs=32), 4 (gs=64), 8 (gs=128)
  constexpr uint32_t kGrpsPerWave = 32u / kLanesPerGrp;
  constexpr uint32_t kRowsPerSg = 4u;
  constexpr uint32_t kNumSGs = 2u;
  constexpr bool kXorRec = (XOR_REC != 0);
  using MHalf = vec<half, kM>;
  using MFloat = vec<float, kM>;
  constexpr half4 kOddScale = half4(1.0h, 0.0625h, 1.0h, 0.0625h);

  const uint32_t N = meta[1];
  const uint32_t K = meta[2];
  const uint32_t split_k = kSplitKOne ? 1u : max(meta[4], 1u);
  const uint32_t num_groups = K / kGS;
  const uint32_t packed_16_k = K >> 4;  // 16 elements = 1 uint2 (W4) = 1 uint4 (W8)

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const uint32_t split_idx = kSplitKOne ? 0u : threadgroup_position_in_grid.z;
  const uint32_t row_base = (threadgroup_position_in_grid.x * kNumSGs + sg) * kRowsPerSg;
  if (row_base >= N || (!kSplitKOne && split_idx >= split_k)) { return; }

  const uint32_t g_chunk = kSplitKOne ? num_groups : ((num_groups + split_k - 1u) / split_k);
  const uint32_t g_begin = kSplitKOne ? 0u : min(num_groups, split_idx * g_chunk);
  const uint32_t g_end = kSplitKOne ? num_groups : min(num_groups, g_begin + g_chunk);

  const uint32_t grp_in_wave = uint32_t(lane) / kLanesPerGrp;
  const uint32_t sub_lane = uint32_t(lane) & (kLanesPerGrp - 1u);

  const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w_packed);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w_packed);

  MFloat acc[kRowsPerSg];
  #pragma unroll
  for (uint32_t r = 0u; r < kRowsPerSg; ++r) { acc[r] = MFloat(0.0f); }

  for (uint32_t g0 = g_begin; g0 < g_end; g0 += kGrpsPerWave) {
    const uint32_t g = g0 + grp_in_wave;
    if (g >= g_end) { break; }
    const uint32_t w_col = g * kLanesPerGrp + sub_lane;
    const uint32_t x_col4 = w_col * 4u;  // 4 x vec4 = 16 elements per lane

    if constexpr (kWBits == 4u) {
      uint2 ww[kRowsPerSg];
      float sw[kRowsPerSg], bw[kRowsPerSg];
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const uint32_t gn = row_base + r;
        if (gn < N) {
          uint2 wv = w_u2[uint64_t(gn) * uint64_t(packed_16_k) + uint64_t(w_col)];
          if constexpr (kXorRec) { wv ^= uint2(0x88888888u); }
          ww[r] = wv;
          const uint64_t sb_idx = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          sw[r] = float(w_scales[sb_idx]);
          bw[r] = float(w_biases[sb_idx]);
        } else {
          ww[r] = uint2(0u);
          sw[r] = 0.0f;
          bw[r] = 0.0f;
        }
      }

      // Half 0 (8 elems): transpose M rows into MHalf xv[8] (only 16 32-bit regs for M=4!).
      MHalf xv[8];
      MHalf asum_h = MHalf(0.0h);
      #pragma unroll
      for (uint32_t m = 0u; m < kM; ++m) {
        const uint64_t xb = uint64_t(m) * uint64_t(K >> 2) + uint64_t(x_col4);
        half4 f0, f1;
        if constexpr (kIoDtype == 1u) {
          const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_16);
          f0 = half4(xp[xb + 0ull]); f1 = half4(xp[xb + 1ull]);
        } else if constexpr (kIoDtype == 0u) {
          const device half4* xp = reinterpret_cast<const device half4*>(x_16);
          f0 = xp[xb + 0ull]; f1 = xp[xb + 1ull];
        } else {
          const device float4* xp = reinterpret_cast<const device float4*>(x_f32);
          f0 = half4(xp[xb + 0ull]); f1 = half4(xp[xb + 1ull]);
        }
        const half4 s = f0 + f1;
        asum_h[m] = (s.x + s.y) + (s.z + s.w);
        const half4 g0v = f0 * kOddScale;
        const half4 g1v = f1 * kOddScale;
        xv[0][m] = g0v.x; xv[1][m] = g0v.y; xv[2][m] = g0v.z; xv[3][m] = g0v.w;
        xv[4][m] = g1v.x; xv[5][m] = g1v.y; xv[6][m] = g1v.z; xv[7][m] = g1v.w;
      }
      MHalf p_acc[kRowsPerSg];
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const vec<uint8_t, 4> ev = as_type<vec<uint8_t, 4>>(ww[r].x & 0x0F0F0F0Fu);
        const vec<uint8_t, 4> od = as_type<vec<uint8_t, 4>>(ww[r].x & 0xF0F0F0F0u);
        MHalf p = xv[0] * half(ev[0]);
        p = fma(xv[1], half(od[0]), p);
        p = fma(xv[2], half(ev[1]), p);
        p = fma(xv[3], half(od[1]), p);
        p = fma(xv[4], half(ev[2]), p);
        p = fma(xv[5], half(od[2]), p);
        p = fma(xv[6], half(ev[3]), p);
        p_acc[r] = fma(xv[7], half(od[3]), p);
      }

      // Half 1 (next 8 elems): reuses exact same xv[8] registers!
      #pragma unroll
      for (uint32_t m = 0u; m < kM; ++m) {
        const uint64_t xb = uint64_t(m) * uint64_t(K >> 2) + uint64_t(x_col4 + 2u);
        half4 f0, f1;
        if constexpr (kIoDtype == 1u) {
          const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_16);
          f0 = half4(xp[xb + 0ull]); f1 = half4(xp[xb + 1ull]);
        } else if constexpr (kIoDtype == 0u) {
          const device half4* xp = reinterpret_cast<const device half4*>(x_16);
          f0 = xp[xb + 0ull]; f1 = xp[xb + 1ull];
        } else {
          const device float4* xp = reinterpret_cast<const device float4*>(x_f32);
          f0 = half4(xp[xb + 0ull]); f1 = half4(xp[xb + 1ull]);
        }
        const half4 s = f0 + f1;
        asum_h[m] += (s.x + s.y) + (s.z + s.w);
        const half4 g0v = f0 * kOddScale;
        const half4 g1v = f1 * kOddScale;
        xv[0][m] = g0v.x; xv[1][m] = g0v.y; xv[2][m] = g0v.z; xv[3][m] = g0v.w;
        xv[4][m] = g1v.x; xv[5][m] = g1v.y; xv[6][m] = g1v.z; xv[7][m] = g1v.w;
      }
      const MFloat asum = MFloat(asum_h);
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const vec<uint8_t, 4> ev = as_type<vec<uint8_t, 4>>(ww[r].y & 0x0F0F0F0Fu);
        const vec<uint8_t, 4> od = as_type<vec<uint8_t, 4>>(ww[r].y & 0xF0F0F0F0u);
        MHalf p = p_acc[r];
        p = fma(xv[0], half(ev[0]), p);
        p = fma(xv[1], half(od[0]), p);
        p = fma(xv[2], half(ev[1]), p);
        p = fma(xv[3], half(od[1]), p);
        p = fma(xv[4], half(ev[2]), p);
        p = fma(xv[5], half(od[2]), p);
        p = fma(xv[6], half(ev[3]), p);
        p = fma(xv[7], half(od[3]), p);
        acc[r] = fma(MFloat(sw[r]), MFloat(p), fma(MFloat(bw[r]), asum, acc[r]));
      }
    } else {
      // W8 split-half: uint4 (16 uint8 weights) processed in 2x8-elem halves with MFloat xv[8].
      uint4 ww[kRowsPerSg];
      float sw[kRowsPerSg], bw[kRowsPerSg];
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const uint32_t gn = row_base + r;
        if (gn < N) {
          uint4 wv = w_u4[uint64_t(gn) * uint64_t(packed_16_k) + uint64_t(w_col)];
          if constexpr (kXorRec) { wv ^= uint4(0x80808080u); }
          ww[r] = wv;
          const uint64_t sb_idx = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          sw[r] = float(w_scales[sb_idx]);
          bw[r] = float(w_biases[sb_idx]);
        } else {
          ww[r] = uint4(0u);
          sw[r] = 0.0f;
          bw[r] = 0.0f;
        }
      }

      MFloat xv[8];
      MFloat asum = MFloat(0.0f);
      #pragma unroll
      for (uint32_t m = 0u; m < kM; ++m) {
        const uint64_t xb = uint64_t(m) * uint64_t(K >> 2) + uint64_t(x_col4);
        float4 f0, f1;
        if constexpr (kIoDtype == 1u) {
          const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_16);
          f0 = float4(xp[xb + 0ull]); f1 = float4(xp[xb + 1ull]);
        } else if constexpr (kIoDtype == 0u) {
          const device half4* xp = reinterpret_cast<const device half4*>(x_16);
          f0 = float4(xp[xb + 0ull]); f1 = float4(xp[xb + 1ull]);
        } else {
          const device float4* xp = reinterpret_cast<const device float4*>(x_f32);
          f0 = xp[xb + 0ull]; f1 = xp[xb + 1ull];
        }
        const float4 s = f0 + f1;
        asum[m] = (s.x + s.y) + (s.z + s.w);
        xv[0][m] = f0.x; xv[1][m] = f0.y; xv[2][m] = f0.z; xv[3][m] = f0.w;
        xv[4][m] = f1.x; xv[5][m] = f1.y; xv[6][m] = f1.z; xv[7][m] = f1.w;
      }
      MFloat p_acc[kRowsPerSg];
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const vec<uint8_t, 4> u0 = as_type<vec<uint8_t, 4>>(ww[r].x);
        const vec<uint8_t, 4> u1 = as_type<vec<uint8_t, 4>>(ww[r].y);
        MFloat p = xv[0] * float(u0[0]);
        p = fma(xv[1], float(u0[1]), p);
        p = fma(xv[2], float(u0[2]), p);
        p = fma(xv[3], float(u0[3]), p);
        p = fma(xv[4], float(u1[0]), p);
        p = fma(xv[5], float(u1[1]), p);
        p = fma(xv[6], float(u1[2]), p);
        p_acc[r] = fma(xv[7], float(u1[3]), p);
      }

      #pragma unroll
      for (uint32_t m = 0u; m < kM; ++m) {
        const uint64_t xb = uint64_t(m) * uint64_t(K >> 2) + uint64_t(x_col4 + 2u);
        float4 f0, f1;
        if constexpr (kIoDtype == 1u) {
          const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_16);
          f0 = float4(xp[xb + 0ull]); f1 = float4(xp[xb + 1ull]);
        } else if constexpr (kIoDtype == 0u) {
          const device half4* xp = reinterpret_cast<const device half4*>(x_16);
          f0 = float4(xp[xb + 0ull]); f1 = float4(xp[xb + 1ull]);
        } else {
          const device float4* xp = reinterpret_cast<const device float4*>(x_f32);
          f0 = xp[xb + 0ull]; f1 = xp[xb + 1ull];
        }
        const float4 s = f0 + f1;
        asum[m] += (s.x + s.y) + (s.z + s.w);
        xv[0][m] = f0.x; xv[1][m] = f0.y; xv[2][m] = f0.z; xv[3][m] = f0.w;
        xv[4][m] = f1.x; xv[5][m] = f1.y; xv[6][m] = f1.z; xv[7][m] = f1.w;
      }
      #pragma unroll
      for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
        const vec<uint8_t, 4> u2 = as_type<vec<uint8_t, 4>>(ww[r].z);
        const vec<uint8_t, 4> u3 = as_type<vec<uint8_t, 4>>(ww[r].w);
        MFloat p = p_acc[r];
        p = fma(xv[0], float(u2[0]), p);
        p = fma(xv[1], float(u2[1]), p);
        p = fma(xv[2], float(u2[2]), p);
        p = fma(xv[3], float(u2[3]), p);
        p = fma(xv[4], float(u3[0]), p);
        p = fma(xv[5], float(u3[1]), p);
        p = fma(xv[6], float(u3[2]), p);
        p = fma(xv[7], float(u3[3]), p);
        acc[r] = fma(MFloat(sw[r]), p, fma(MFloat(bw[r]), asum, acc[r]));
      }
    }
  }

  const uint64_t split_stride = uint64_t(kM) * uint64_t(N);
  #pragma unroll
  for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
    const uint32_t gn = row_base + r;
    if (gn >= N) { continue; }
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
      const float tot = simd_sum(acc[r][m]);
      if (lane == 0u) {
        const uint64_t off = uint64_t(m) * uint64_t(N) + uint64_t(gn);
        if constexpr (kSplitKOne) {
          if constexpr (kIoDtype == 2u) { out_f32[off] = tot; }
          else { mtplx::store_f16_or_bf16(out_16, off, tot, kIoDtype == 1u); }
        } else {
          out_partials[uint64_t(split_idx) * split_stride + off] = tot;
        }
      }
    }
  }

// END _SMALL_BATCH_DENSE_FUSED_SOURCE

// MARK: - _SMALL_BATCH_DENSE_W4A8_SOURCE

  constexpr uint32_t kM = uint32_t(M_FIXED);
  constexpr uint32_t kGS = uint32_t(GROUP_SIZE);
  constexpr uint32_t kWBits = uint32_t(W_BITS);
  constexpr uint32_t kLanesPerGrp = kGS >> 4;  // 2 (gs=32), 4 (gs=64), 8 (gs=128)
  constexpr uint32_t kGrpsPerWave = 32u / kLanesPerGrp;
  constexpr uint32_t kRowsPerSg = 4u;
  constexpr uint32_t kNumSGs = 8u;
  constexpr bool kXorRec = (XOR_REC != 0);

  const uint32_t N = meta[1];
  const uint32_t K = meta[2];
  const uint32_t io_dtype = meta[3];
  const uint32_t split_k = max(meta[4], 1u);
  const uint32_t num_groups = K / kGS;
  const uint32_t packed_u4_k = K >> 4;  // 16 elements = 1 uint4 int8 = 1 uint2 W4 = 1 uint4 W8

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  const uint32_t row_base = (threadgroup_position_in_grid.x * kNumSGs + sg) * kRowsPerSg;
  if (row_base >= N || split_idx >= split_k) { return; }

  const uint32_t g_chunk = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = min(num_groups, split_idx * g_chunk);
  const uint32_t g_end = min(num_groups, g_begin + g_chunk);

  const uint32_t grp_in_wave = uint32_t(lane) / kLanesPerGrp;
  const uint32_t sub_lane = uint32_t(lane) & (kLanesPerGrp - 1u);

  const device uint4* act_u4 = reinterpret_cast<const device uint4*>(act_q);
  const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w_packed);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w_packed);

  float acc[kRowsPerSg][kM];
  #pragma unroll
  for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) { acc[r][m] = 0.0f; }
  }

  for (uint32_t g0 = g_begin; g0 < g_end; g0 += kGrpsPerWave) {
    const uint32_t g = g0 + grp_in_wave;
    if (g >= g_end) { break; }
    const uint32_t u4_col = g * kLanesPerGrp + sub_lane;

    uint4 a_raw[(kWBits == 8u) ? kM : 1u];
    half4 a0[(kWBits == 4u) ? kM : 1u], a1[(kWBits == 4u) ? kM : 1u];
    half4 a2[(kWBits == 4u) ? kM : 1u], a3[(kWBits == 4u) ? kM : 1u];
    float asum[kM];
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
      const uint4 av = act_u4[uint64_t(m) * uint64_t(packed_u4_k) + uint64_t(u4_col)];
      if constexpr (kWBits == 4u) {
        a0[m] = sb_i8x4_to_h4(av.x);
        a1[m] = sb_i8x4_to_h4(av.y);
        a2[m] = sb_i8x4_to_h4(av.z);
        a3[m] = sb_i8x4_to_h4(av.w);
        const half4 s = (a0[m] + a1[m]) + (a2[m] + a3[m]);
        asum[m] = (float(s.x) + float(s.y)) + (float(s.z) + float(s.w));
      } else {
        a_raw[m] = av;
        const vec<int8_t, 4> b0 = as_type<vec<int8_t, 4>>(av.x);
        const vec<int8_t, 4> b1 = as_type<vec<int8_t, 4>>(av.y);
        const vec<int8_t, 4> b2 = as_type<vec<int8_t, 4>>(av.z);
        const vec<int8_t, 4> b3 = as_type<vec<int8_t, 4>>(av.w);
        const int32_t isum =
            (int32_t(b0[0]) + int32_t(b0[1]) + int32_t(b0[2]) + int32_t(b0[3])) +
            (int32_t(b1[0]) + int32_t(b1[1]) + int32_t(b1[2]) + int32_t(b1[3])) +
            (int32_t(b2[0]) + int32_t(b2[1]) + int32_t(b2[2]) + int32_t(b2[3])) +
            (int32_t(b3[0]) + int32_t(b3[1]) + int32_t(b3[2]) + int32_t(b3[3]));
        asum[m] = float(isum);
      }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
      const uint32_t gn = row_base + r;
      if (gn >= N) { continue; }

      const uint64_t sb_idx = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
      const float sw = float(w_scales[sb_idx]);
      const float bw = float(w_biases[sb_idx]);

      if constexpr (kWBits == 4u) {
        const uint2 ww = w_u2[uint64_t(gn) * uint64_t(packed_u4_k) + uint64_t(u4_col)];
        const uint32_t w0 = kXorRec ? (ww.x ^ 0x88888888u) : ww.x;
        const uint32_t w1 = kXorRec ? (ww.y ^ 0x88888888u) : ww.y;
        const half4 wh0 = sb_u4x4_lo_h4(w0);
        const half4 wh1 = sb_u4x4_hi_h4(w0);
        const half4 wh2 = sb_u4x4_lo_h4(w1);
        const half4 wh3 = sb_u4x4_hi_h4(w1);

        #pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
          const half4 p = fma(a0[m], wh0, fma(a1[m], wh1, fma(a2[m], wh2, a3[m] * wh3)));
          const float d_lane = (float(p.x) + float(p.y)) + (float(p.z) + float(p.w));
          acc[r][m] = fma(sw, d_lane, fma(bw, asum[m], acc[r][m]));
        }
      } else {
        uint4 ww = w_u4[uint64_t(gn) * uint64_t(packed_u4_k) + uint64_t(u4_col)];
        if constexpr (kXorRec) { ww ^= uint4(0x80808080u); }
        #pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
          const int32_t id = (sb_dot_i8_u8(a_raw[m].x, ww.x) + sb_dot_i8_u8(a_raw[m].y, ww.y))
                           + (sb_dot_i8_u8(a_raw[m].z, ww.z) + sb_dot_i8_u8(a_raw[m].w, ww.w));
          acc[r][m] = fma(sw, float(id), fma(bw, asum[m], acc[r][m]));
        }
      }
    }
  }

  const uint64_t split_stride = uint64_t(kM) * uint64_t(N);
  #pragma unroll
  for (uint32_t r = 0u; r < kRowsPerSg; ++r) {
    const uint32_t gn = row_base + r;
    if (gn >= N) { continue; }
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
      const float tot = simd_sum(acc[r][m]);
      if (lane == 0u) {
        const uint64_t off = uint64_t(m) * uint64_t(N) + uint64_t(gn);
        if (split_k == 1u) {
          const float sa = act_scales[m];
          const float val = mtplx::is_nan_f32(sa) ? mtplx::quiet_nan_f32() : (sa * tot);
          if (io_dtype == 2u) { out_f32[off] = val; }
          else { mtplx::store_f16_or_bf16(out_16, off, val, io_dtype == 1u); }
        } else {
          out_partials[uint64_t(split_idx) * split_stride + off] = tot;
        }
      }
    }
  }

// END _SMALL_BATCH_DENSE_W4A8_SOURCE

// MARK: - _MOE_W4A8_HEADER_EXTRA

namespace {
constant constexpr uint32_t kMoeW4BM = 32u;
constant constexpr uint32_t kMoeW4BN = 64u;
constant constexpr uint32_t kMoeW4BK = 64u;

struct MoeW4A8Tg {
  int8_t a[kMoeW4BM * kMoeW4BK];      // 2,048 B
  int8_t w[kMoeW4BN * kMoeW4BK];      // 4,096 B
  int32_t a_sum[kMoeW4BM * 2u];       //   256 B
  float s_w[kMoeW4BN * 2u];           //   512 B
  float b_eff[kMoeW4BN * 2u];         //   512 B
  uint32_t picks[kMoeW4BM];           //   128 B
  uint32_t row_ids[kMoeW4BM];         //   128 B
};

static_assert(sizeof(MoeW4A8Tg) <= mtplx::kMoePanelMaxTgBytes,
              "MoeW4A8Tg exceeded 18 KiB TG ceiling");
}  // namespace

// END _MOE_W4A8_HEADER_EXTRA

// MARK: - _MOE_W4A8_PREFILL_SOURCE

  constexpr uint32_t kGS = uint32_t(GROUP_SIZE);  // 32, 64, or 128
  constexpr uint32_t kWBits = uint32_t(W_BITS);   // 4 or 8
  constexpr bool kXorRec = (XOR_REC != 0);
  constexpr float kWeightBiasOffset = (kWBits == 4u) ? 8.0f : 128.0f;

  const uint32_t E = meta[1];
  const uint32_t top_k = meta[2];
  const uint32_t K = meta[3];
  const uint32_t N = meta[4];
  const uint32_t io_dtype = meta[5];
  const uint32_t act_is_per_pick = meta[6];

  const uint32_t n_tile = threadgroup_position_in_grid.x * kMoeW4BN;
  const uint32_t m_tile_idx = threadgroup_position_in_grid.y;
  const uint32_t expert_id = threadgroup_position_in_grid.z;
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t lid = sg * 32u + lane;

  if (expert_id >= E || n_tile >= N) { return; }
  const uint32_t exp_begin = expert_offsets[expert_id];
  const uint32_t exp_end = expert_offsets[expert_id + 1u];
  const uint32_t exp_count = (exp_end > exp_begin) ? (exp_end - exp_begin) : 0u;
  const uint32_t m_start = m_tile_idx * kMoeW4BM;
  if (m_start >= exp_count) { return; }

  const uint32_t m_valid = min(kMoeW4BM, exp_count - m_start);
  const uint32_t n_valid = min(kMoeW4BN, N - n_tile);
  const uint32_t num_groups = K / kGS;
  const uint32_t num_blk32 = K >> 5;
  const uint32_t packed_k = (kWBits == 4u) ? (K >> 3) : (K >> 2);

  const uint64_t w_exp_base = uint64_t(expert_id) * uint64_t(N) * uint64_t(packed_k);
  const uint64_t sb_exp_base = uint64_t(expert_id) * uint64_t(N) * uint64_t(num_groups);

  threadgroup MoeW4A8Tg tg;
  if (lid < kMoeW4BM) {
    if (lid < m_valid) {
      const uint32_t pk = sorted_picks[exp_begin + m_start + lid];
      tg.picks[lid] = pk;
      tg.row_ids[lid] = (act_is_per_pick != 0u) ? pk : (pk / top_k);
    } else {
      tg.picks[lid] = 0u;
      tg.row_ids[lid] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

  const device uint4* act_u4 = reinterpret_cast<const device uint4*>(act_q);
  const uint32_t k_u4 = K >> 4;
  threadgroup uint4* tg_a_u4 = reinterpret_cast<threadgroup uint4*>(tg.a);

#if MTPLX_HAS_METAL4_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, false,
      (kGS >= 64u) ? mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
                   : mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA_proto = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
      &tg.a[sg_m * 16u * kMoeW4BK], dextents<int, 2>(32, 16), array<int, 2>{1, int(kMoeW4BK)});
  auto tW_proto = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
      &tg.w[sg_n * 32u * kMoeW4BK], dextents<int, 2>(32, 32), array<int, 2>{1, int(kMoeW4BK)});
  auto ct_dot = mm.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW_proto), int32_t>();

  constexpr uint16_t kMaxSlots = 32u;
  float acc_vals[kMaxSlots];
  #pragma unroll
  for (uint16_t i = 0u; i < kMaxSlots; ++i) { acc_vals[i] = 0.0f; }
#else
  float acc_simd[16];
  #pragma unroll
  for (uint32_t r = 0u; r < 16u; ++r) { acc_simd[r] = 0.0f; }
#endif

  for (uint32_t k0 = 0u; k0 < K; k0 += kMoeW4BK) {
    // 1. Coalesced uint4 load of act_q [32, 64] + precomputed act_sum32 (ZERO barrier #2!)
    tg_a_u4[lid] = ((lid >> 2) < m_valid)
        ? act_u4[uint64_t(tg.row_ids[lid >> 2]) * uint64_t(k_u4) + uint64_t((k0 >> 4) + (lid & 3u))]
        : uint4(0u);
    if (lid < kMoeW4BM) {
      if (lid < m_valid) {
        const uint64_t s_off = uint64_t(tg.row_ids[lid]) * uint64_t(num_blk32) + uint64_t(k0 >> 5);
        const int32_t s0 = act_sum32[s_off];
        const int32_t s1 = act_sum32[s_off + 1ull];
        if constexpr (kGS >= 64u) {
          tg.a_sum[lid] = s0 + s1;
        } else {
          tg.a_sum[lid] = s0;
          tg.a_sum[kMoeW4BM + lid] = s1;
        }
      } else {
        tg.a_sum[lid] = 0;
        if constexpr (kGS == 32u) { tg.a_sum[kMoeW4BM + lid] = 0; }
      }
    }

    // 2. Unpack W4 or W8 weights into signed int8_t tg.w [64, 64]
    if constexpr (kWBits == 4u) {
      const uint32_t w_col_base = k0 >> 3;
      for (uint32_t idx = lid; idx < kMoeW4BN * 8u; idx += 128u) {
        const uint32_t ln = idx >> 3;
        const uint32_t w_i = idx & 7u;
        threadgroup int8_t* dst = &tg.w[ln * kMoeW4BK + w_i * 8u];
        if (ln < n_valid) {
          uint32_t word = w_packed[w_exp_base + uint64_t(n_tile + ln) * uint64_t(packed_k) + uint64_t(w_col_base + w_i)];
          if constexpr (kXorRec) { word ^= 0x88888888u; }
          dst[0] = int8_t(word & 0xFu) - int8_t(8);
          dst[1] = int8_t((word >> 4) & 0xFu) - int8_t(8);
          dst[2] = int8_t((word >> 8) & 0xFu) - int8_t(8);
          dst[3] = int8_t((word >> 12) & 0xFu) - int8_t(8);
          dst[4] = int8_t((word >> 16) & 0xFu) - int8_t(8);
          dst[5] = int8_t((word >> 20) & 0xFu) - int8_t(8);
          dst[6] = int8_t((word >> 24) & 0xFu) - int8_t(8);
          dst[7] = int8_t((word >> 28) & 0xFu) - int8_t(8);
        } else {
          *reinterpret_cast<threadgroup uint2*>(dst) = uint2(0u);
        }
      }
    } else {
      const uint32_t w_col_base = k0 >> 2;
      threadgroup uint32_t* tg_w_u32 = reinterpret_cast<threadgroup uint32_t*>(tg.w);
      for (uint32_t idx = lid; idx < kMoeW4BN * 16u; idx += 128u) {
        const uint32_t ln = idx >> 4;
        const uint32_t w_i = idx & 15u;
        if (ln < n_valid) {
          uint32_t word = w_packed[w_exp_base + uint64_t(n_tile + ln) * uint64_t(packed_k) + uint64_t(w_col_base + w_i)];
          if constexpr (!kXorRec) { word ^= 0x80808080u; }
          tg_w_u32[idx] = word;
        } else {
          tg_w_u32[idx] = 0u;
        }
      }
    }

    // 3. Load scales & effective biases (b_eff = b + z_w * s_w)
    if (lid < kMoeW4BN) {
      if (lid < n_valid) {
        const uint32_t g0 = k0 / kGS;
        const uint64_t sb0 = sb_exp_base + uint64_t(n_tile + lid) * uint64_t(num_groups) + uint64_t(g0);
        const float sw0 = float(w_scales[sb0]);
        const float bw0 = float(w_biases[sb0]);
        tg.s_w[lid] = sw0;
        tg.b_eff[lid] = fma(kWeightBiasOffset, sw0, bw0);
        if constexpr (kGS == 32u) {
          const float sw1 = float(w_scales[sb0 + 1ull]);
          const float bw1 = float(w_biases[sb0 + 1ull]);
          tg.s_w[kMoeW4BN + lid] = sw1;
          tg.b_eff[kMoeW4BN + lid] = fma(kWeightBiasOffset, sw1, bw1);
        }
      } else {
        tg.s_w[lid] = 0.0f;
        tg.b_eff[lid] = 0.0f;
        if constexpr (kGS == 32u) {
          tg.s_w[kMoeW4BN + lid] = 0.0f;
          tg.b_eff[kMoeW4BN + lid] = 0.0f;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    auto tA0 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        &tg.a[sg_m * 16u * kMoeW4BK + 0u], dextents<int, 2>(32, 16), array<int, 2>{1, int(kMoeW4BK)});
    auto tA1 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        &tg.a[sg_m * 16u * kMoeW4BK + 32u], dextents<int, 2>(32, 16), array<int, 2>{1, int(kMoeW4BK)});
    auto tW0 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        &tg.w[sg_n * 32u * kMoeW4BK + 0u], dextents<int, 2>(32, 32), array<int, 2>{1, int(kMoeW4BK)});
    auto tW1 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        &tg.w[sg_n * 32u * kMoeW4BK + 32u], dextents<int, 2>(32, 32), array<int, 2>{1, int(kMoeW4BK)});

    if constexpr (kGS >= 64u) {
      #pragma unroll
      for (uint16_t i = 0u; i < ct_dot.get_capacity(); ++i) {
        if (ct_dot.is_valid_element(i)) { ct_dot[i] = 0; }
      }
      mm.run(tA0, tW0, ct_dot);
      mm.run(tA1, tW1, ct_dot);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_dot.get_capacity(); ++i) {
        if (ct_dot.is_valid_element(i)) {
          const auto coord = ct_dot.get_multidimensional_index(i);
          const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
          const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
          acc_vals[i] = fma(tg.s_w[ln], float(ct_dot[i]), fma(tg.b_eff[ln], float(tg.a_sum[lm]), acc_vals[i]));
        }
      }
    } else {
      mm.run(tA0, tW0, ct_dot);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_dot.get_capacity(); ++i) {
        if (ct_dot.is_valid_element(i)) {
          const auto coord = ct_dot.get_multidimensional_index(i);
          const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
          const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
          acc_vals[i] = fma(tg.s_w[ln], float(ct_dot[i]), fma(tg.b_eff[ln], float(tg.a_sum[lm]), acc_vals[i]));
        }
      }
      mm.run(tA1, tW1, ct_dot);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_dot.get_capacity(); ++i) {
        if (ct_dot.is_valid_element(i)) {
          const auto coord = ct_dot.get_multidimensional_index(i);
          const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
          const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
          acc_vals[i] = fma(tg.s_w[kMoeW4BN + ln], float(ct_dot[i]), fma(tg.b_eff[kMoeW4BN + ln], float(tg.a_sum[kMoeW4BM + lm]), acc_vals[i]));
        }
      }
    }
#else
    // Bit-exact packed int8x4 SIMD fallback (1 column per lane x 16 rows).
    const uint32_t ln = sg_n * 32u + lane;
    const threadgroup uint4* a_tg4 = reinterpret_cast<const threadgroup uint4*>(tg.a);
    const threadgroup uint4* w_tg4 = reinterpret_cast<const threadgroup uint4*>(tg.w);
    const uint4 w0 = w_tg4[ln * 4u + 0u];
    const uint4 w1 = w_tg4[ln * 4u + 1u];
    const uint4 w2 = w_tg4[ln * 4u + 2u];
    const uint4 w3 = w_tg4[ln * 4u + 3u];
    const float sw0 = tg.s_w[ln];
    const float be0 = tg.b_eff[ln];
    const float sw1 = (kGS == 32u) ? tg.s_w[kMoeW4BN + ln] : sw0;
    const float be1 = (kGS == 32u) ? tg.b_eff[kMoeW4BN + ln] : be0;
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t lm = sg_m * 16u + r;
      if (lm >= m_valid) { continue; }
      const uint4 a0 = a_tg4[lm * 4u + 0u];
      const uint4 a1 = a_tg4[lm * 4u + 1u];
      const uint4 a2 = a_tg4[lm * 4u + 2u];
      const uint4 a3 = a_tg4[lm * 4u + 3u];
      const int32_t d0 =
          (moe_dot_i8x4(a0.x, w0.x) + moe_dot_i8x4(a0.y, w0.y)) +
          (moe_dot_i8x4(a0.z, w0.z) + moe_dot_i8x4(a0.w, w0.w)) +
          (moe_dot_i8x4(a1.x, w1.x) + moe_dot_i8x4(a1.y, w1.y)) +
          (moe_dot_i8x4(a1.z, w1.z) + moe_dot_i8x4(a1.w, w1.w));
      const int32_t d1 =
          (moe_dot_i8x4(a2.x, w2.x) + moe_dot_i8x4(a2.y, w2.y)) +
          (moe_dot_i8x4(a2.z, w2.z) + moe_dot_i8x4(a2.w, w2.w)) +
          (moe_dot_i8x4(a3.x, w3.x) + moe_dot_i8x4(a3.y, w3.y)) +
          (moe_dot_i8x4(a3.z, w3.z) + moe_dot_i8x4(a3.w, w3.w));
      if constexpr (kGS >= 64u) {
        acc_simd[r] = fma(sw0, float(d0 + d1), fma(be0, float(tg.a_sum[lm]), acc_simd[r]));
      } else {
        acc_simd[r] = fma(sw0, float(d0), fma(be0, float(tg.a_sum[lm]), acc_simd[r]));
        acc_simd[r] = fma(sw1, float(d1), fma(be1, float(tg.a_sum[kMoeW4BM + lm]), acc_simd[r]));
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0u; i < ct_dot.get_capacity(); ++i) {
    if (ct_dot.is_valid_element(i)) {
      const auto coord = ct_dot.get_multidimensional_index(i);
      const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
      if (lm < m_valid && ln < n_valid) {
        const uint32_t pick = tg.picks[lm];
        const uint32_t row_id = tg.row_ids[lm];
        const float sa = act_scales[row_id];
        const float val = mtplx::is_nan_f32(sa) ? mtplx::quiet_nan_f32() : (sa * acc_vals[i]);
        const uint64_t out_off = uint64_t(pick) * uint64_t(N) + uint64_t(n_tile + ln);
        if (io_dtype == 2u) { out_f32[out_off] = val; }
        else { mtplx::store_f16_or_bf16(out_16, out_off, val, io_dtype == 1u); }
      }
    }
  }
#else
  const uint32_t ln = sg_n * 32u + lane;
  if (ln < n_valid) {
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t lm = sg_m * 16u + r;
      if (lm >= m_valid) { continue; }
      const uint32_t pick = tg.picks[lm];
      const uint32_t row_id = tg.row_ids[lm];
      const float sa = act_scales[row_id];
      const float val = mtplx::is_nan_f32(sa) ? mtplx::quiet_nan_f32() : (sa * acc_simd[r]);
      const uint64_t out_off = uint64_t(pick) * uint64_t(N) + uint64_t(n_tile + ln);
      if (io_dtype == 2u) { out_f32[out_off] = val; }
      else { mtplx::store_f16_or_bf16(out_16, out_off, val, io_dtype == 1u); }
    }
  }
#endif

// END _MOE_W4A8_PREFILL_SOURCE
