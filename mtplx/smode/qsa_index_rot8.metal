// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_index_rot8.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _QSA_MIRROR_QUANT_ROT8_SOURCE

  const uint32_t N = meta_u32[0];
  const uint32_t D = meta_u32[1];
  const uint32_t in_dtype = meta_u32[2];  // 0=f32, 1=bf16, 2=f16
  const uint32_t grid_stride = (meta_u32[3] > 0u) ? meta_u32[3] : N;

  const uint32_t key_idx =
      threadgroup_position_in_grid.y * grid_stride + threadgroup_position_in_grid.x;
  const ushort lane = ushort(thread_index_in_simdgroup);
  if (key_idx >= N || (D != 128u && D != 256u)) {
    return;
  }

  const uint32_t epl = D >> 5;
  const uint32_t num_groups = D >> 5;
  const uint32_t lanes_per_grp = 32u / num_groups;
  const uint32_t grp_id = uint32_t(lane) / lanes_per_grp;
  const uint32_t lane_in_grp = uint32_t(lane) & (lanes_per_grp - 1u);

  const uint64_t row_off = uint64_t(key_idx) * uint64_t(D);
  const uint64_t sc_off = uint64_t(key_idx) * uint64_t(num_groups);

  float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t lane_nan = 0u;

  for (uint32_t e = 0u; e < epl; ++e) {
    const uint32_t d = uint32_t(lane) * epl + e;
    float val = 0.0f;
    if (in_dtype == 0u) {
      val = pooled_f32[row_off + uint64_t(d)];
    } else {
      val = mtplx::load_f16_or_bf16(pooled_u16, row_off + uint64_t(d), in_dtype == 1u);
    }
    if (mtplx::is_nan_f32(val)) {
      lane_nan = 1u;
    }
    v[e] = val;
  }

  const uint32_t any_nan = simd_or(lane_nan);
  if (any_nan != 0u) {
    if (lane_in_grp == 0u) {
      k_scales_f16[sc_off + uint64_t(grp_id)] = half(mtplx::quiet_nan_f32());
    }
    for (uint32_t e = 0u; e < epl; ++e) {
      k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(0);
    }
    return;
  }

  if (D == 128u) {
    float v4[4] = {v[0], v[1], v[2], v[3]};
    mtplx::wht_d128_inplace(v4, lane);
    v[0] = v4[0]; v[1] = v4[1]; v[2] = v4[2]; v[3] = v4[3];
  } else {
    mtplx::wht_d256_inplace(v, lane);
  }

  float gmax = 0.0f;
  for (uint32_t e = 0u; e < epl; ++e) {
    gmax = max(gmax, abs(v[e]));
  }
  gmax = max(gmax, simd_shuffle_xor(gmax, ushort(1)));
  gmax = max(gmax, simd_shuffle_xor(gmax, ushort(2)));
  if (lanes_per_grp == 8u) {
    gmax = max(gmax, simd_shuffle_xor(gmax, ushort(4)));
  }

  const half scale_h = half((gmax > 0.0f) ? (gmax / 127.0f) : 0.0f);
  const float scale_f = float(scale_h);
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

  if (lane_in_grp == 0u) {
    k_scales_f16[sc_off + uint64_t(grp_id)] = scale_h;
  }

  for (uint32_t e = 0u; e < epl; ++e) {
    const int32_t qi = clamp(int32_t(rint(v[e] * inv_s)), -127, 127);
    k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(qi);
  }

// END _QSA_MIRROR_QUANT_ROT8_SOURCE

// MARK: - _QSA_SCORE_TG_HEADER_EXTRA

namespace {
// 9 half4s (72 B = 18 banks) per block-32 group -> all 8 sub_lanes hit 16 disjoint
// threadgroup memory banks (ZERO bank conflicts on Apple Silicon 32-bank TG SRAM!).
template <uint32_t H_CHUNK, uint32_t NUM_GROUPS>
struct QsaScoreSubwarpTg {
  union {
    half4 q_h4[H_CHUNK * NUM_GROUPS * 9u];     // 1.125-9.0 KiB
    uint32_t q_u32[H_CHUNK * NUM_GROUPS * 9u]; // 0.56-4.5 KiB (packed int8x4 mode)
  };
  float q_sc[H_CHUNK];                         // 16-64 B (per-head positive scale factor)
  uint32_t sg_nan[4u];                         //    16 B (per-simdgroup Q NaN flag)
};

inline half4 unpack_i8x4_h4(uint32_t w) {
  const vec<int8_t, 4> b = as_type<vec<int8_t, 4>>(w);
  return half4(half(b[0]), half(b[1]), half(b[2]), half(b[3]));
}

inline int32_t qsa_dot_i8x4(uint32_t a, uint32_t b) {
  const vec<int8_t, 4> va = as_type<vec<int8_t, 4>>(a);
  const vec<int8_t, 4> vb = as_type<vec<int8_t, 4>>(b);
  const short s0 = short(va[0]) * short(vb[0]);
  const short s1 = short(va[1]) * short(vb[1]);
  const short s2 = short(va[2]) * short(vb[2]);
  const short s3 = short(va[3]) * short(vb[3]);
  return int32_t(s0 + s1) + int32_t(s2 + s3);
}
}  // namespace

// END _QSA_SCORE_TG_HEADER_EXTRA

// MARK: - _QSA_SCORE_ROT8_SOURCE

  constexpr bool kInt8Dot = (INT8_DOT != 0);
  const uint32_t S = meta_u32[0];
  const uint32_t H = meta_u32[1];
  const uint32_t N = meta_u32[3];
  const uint32_t q_dtype = meta_u32[4];  // 0=f32, 1=bf16, 2=f16
  const bool apply_causal = (meta_u32[5] != 0u);
  const bool apply_tie_break = (meta_u32[6] != 0u);

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const uint32_t q_row = threadgroup_position_in_grid.y;

  constexpr uint32_t kKeysPerSg = 32u;
  constexpr uint32_t kKeysPerTg = 128u;
  const uint32_t tg_key_base = threadgroup_position_in_grid.x * kKeysPerTg;

  if (q_row >= S || H == 0u || tg_key_base >= N) {
    return;
  }

  constexpr uint32_t kNumGroups = HEAD_DIM >> 5;        // 4 (D=128) or 8 (D=256)
  constexpr uint32_t kLanesPerKey = kNumGroups;         // 1 lane == 1 block-32 group
  constexpr uint32_t kKeysPerWave = 32u / kLanesPerKey; // 8 (D=128) or 4 (D=256)
  constexpr uint32_t kHeadStrideH4 = kNumGroups * 9u;   // bank-conflict-free stride
  constexpr float kInvSqrtD = (HEAD_DIM == 128) ? mtplx::kInvSqrt128 : mtplx::kInvSqrt256;
  constexpr uint32_t kHeadsPerSgLoad = MAX_H_CHUNK / 4u;

  const int32_t max_allowed_blk = apply_causal ? causal_max_block[q_row] : int32_t(N);
  const uint64_t out_row_base = uint64_t(q_row) * uint64_t(N);
  const uint64_t q_row_head_base = uint64_t(q_row) * uint64_t(H);

  const uint32_t sg_global = threadgroup_position_in_grid.x * 4u + sg;
  const uint32_t key_base = sg_global * kKeysPerSg;
  const uint32_t key_end = min(N, key_base + kKeysPerSg);

  const uint32_t sub_lane = uint32_t(lane) & (kLanesPerKey - 1u);
  const uint32_t key_in_wave = uint32_t(lane) / kLanesPerKey;

  threadgroup QsaScoreSubwarpTg<MAX_H_CHUNK, kNumGroups> tg;
  const device uint4* k_u4_base = reinterpret_cast<const device uint4*>(k_rot_i8);

  for (uint32_t h0 = 0u; h0 < H; h0 += MAX_H_CHUNK) {
    const uint32_t h_chunk = min(uint32_t(MAX_H_CHUNK), H - h0);
    uint32_t sg_lnan = 0u;

    // Step 1: Collaboratively WHT-rotate this chunk of Q heads into bank-free TG SRAM.
    #pragma unroll
    for (uint32_t r = 0u; r < kHeadsPerSgLoad; ++r) {
      const uint32_t lh = sg * kHeadsPerSgLoad + r;
      if (lh < h_chunk) {
        const uint32_t h = h0 + lh;
        if constexpr (HEAD_DIM == 128) {
          const uint64_t q_off = (q_row_head_base + uint64_t(h)) * 128ull + uint64_t(lane) * 4ull;
          float v4[4];
          if (q_dtype == 0u) {
            const float4 qin = *reinterpret_cast<const device float4*>(q_f32 + q_off);
            v4[0] = qin.x; v4[1] = qin.y; v4[2] = qin.z; v4[3] = qin.w;
          } else {
            const bool is_bf16 = (q_dtype == 1u);
            v4[0] = mtplx::load_f16_or_bf16(q_u16, q_off + 0ull, is_bf16);
            v4[1] = mtplx::load_f16_or_bf16(q_u16, q_off + 1ull, is_bf16);
            v4[2] = mtplx::load_f16_or_bf16(q_u16, q_off + 2ull, is_bf16);
            v4[3] = mtplx::load_f16_or_bf16(q_u16, q_off + 3ull, is_bf16);
          }
          if (mtplx::is_nan_f32(v4[0]) || mtplx::is_nan_f32(v4[1]) ||
              mtplx::is_nan_f32(v4[2]) || mtplx::is_nan_f32(v4[3])) {
            sg_lnan = 1u;
          }
          mtplx::wht_d128_inplace(v4, lane);
          const float lmax = max(max(abs(v4[0]), abs(v4[1])), max(abs(v4[2]), abs(v4[3])));
          const float amax = simd_max(lmax);
          const uint32_t g = uint32_t(lane) >> 3;
          const uint32_t idx_in_g = uint32_t(lane) & 7u;
          if constexpr (kInt8Dot) {
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (lane == 0u) { tg.q_sc[lh] = amax * (1.0f / 127.0f); }
            vec<int8_t, 4> qb;
            qb[0] = int8_t(clamp(int32_t(rint(v4[0] * inv_sc)), -127, 127));
            qb[1] = int8_t(clamp(int32_t(rint(v4[1] * inv_sc)), -127, 127));
            qb[2] = int8_t(clamp(int32_t(rint(v4[2] * inv_sc)), -127, 127));
            qb[3] = int8_t(clamp(int32_t(rint(v4[3] * inv_sc)), -127, 127));
            tg.q_u32[lh * kHeadStrideH4 + g * 9u + idx_in_g] = as_type<uint32_t>(qb);
          } else {
            const float inv_sc = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
            if (lane == 0u) { tg.q_sc[lh] = amax; }
            tg.q_h4[lh * kHeadStrideH4 + g * 9u + idx_in_g] = half4(
                half(v4[0] * inv_sc), half(v4[1] * inv_sc),
                half(v4[2] * inv_sc), half(v4[3] * inv_sc));
          }
        } else {
          const uint64_t q_off = (q_row_head_base + uint64_t(h)) * 256ull + uint64_t(lane) * 8ull;
          float v8[8];
          if (q_dtype == 0u) {
            const float4 q0 = *reinterpret_cast<const device float4*>(q_f32 + q_off);
            const float4 q1 = *reinterpret_cast<const device float4*>(q_f32 + q_off + 4ull);
            v8[0] = q0.x; v8[1] = q0.y; v8[2] = q0.z; v8[3] = q0.w;
            v8[4] = q1.x; v8[5] = q1.y; v8[6] = q1.z; v8[7] = q1.w;
          } else {
            const bool is_bf16 = (q_dtype == 1u);
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
              v8[e] = mtplx::load_f16_or_bf16(q_u16, q_off + uint64_t(e), is_bf16);
            }
          }
          #pragma unroll
          for (uint32_t e = 0u; e < 8u; ++e) {
            if (mtplx::is_nan_f32(v8[e])) { sg_lnan = 1u; }
          }
          mtplx::wht_d256_inplace(v8, lane);
          float lmax = 0.0f;
          #pragma unroll
          for (uint32_t e = 0u; e < 8u; ++e) {
            lmax = max(lmax, abs(v8[e]));
          }
          const float amax = simd_max(lmax);
          const uint32_t g = uint32_t(lane) >> 2;
          const uint32_t idx_in_g = (uint32_t(lane) & 3u) * 2u;
          if constexpr (kInt8Dot) {
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (lane == 0u) { tg.q_sc[lh] = amax * (1.0f / 127.0f); }
            vec<int8_t, 4> qb0, qb1;
            qb0[0] = int8_t(clamp(int32_t(rint(v8[0] * inv_sc)), -127, 127));
            qb0[1] = int8_t(clamp(int32_t(rint(v8[1] * inv_sc)), -127, 127));
            qb0[2] = int8_t(clamp(int32_t(rint(v8[2] * inv_sc)), -127, 127));
            qb0[3] = int8_t(clamp(int32_t(rint(v8[3] * inv_sc)), -127, 127));
            qb1[0] = int8_t(clamp(int32_t(rint(v8[4] * inv_sc)), -127, 127));
            qb1[1] = int8_t(clamp(int32_t(rint(v8[5] * inv_sc)), -127, 127));
            qb1[2] = int8_t(clamp(int32_t(rint(v8[6] * inv_sc)), -127, 127));
            qb1[3] = int8_t(clamp(int32_t(rint(v8[7] * inv_sc)), -127, 127));
            tg.q_u32[lh * kHeadStrideH4 + g * 9u + idx_in_g] = as_type<uint32_t>(qb0);
            tg.q_u32[lh * kHeadStrideH4 + g * 9u + idx_in_g + 1u] = as_type<uint32_t>(qb1);
          } else {
            const float inv_sc = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
            if (lane == 0u) { tg.q_sc[lh] = amax; }
            tg.q_h4[lh * kHeadStrideH4 + g * 9u + idx_in_g] = half4(
                half(v8[0] * inv_sc), half(v8[1] * inv_sc),
                half(v8[2] * inv_sc), half(v8[3] * inv_sc));
            tg.q_h4[lh * kHeadStrideH4 + g * 9u + idx_in_g + 1u] = half4(
                half(v8[4] * inv_sc), half(v8[5] * inv_sc),
                half(v8[6] * inv_sc), half(v8[7] * inv_sc));
          }
        }
      }
    }

    const uint32_t sg_any_nan = simd_or(sg_lnan);
    if (lane == 0u) {
      tg.sg_nan[sg] = sg_any_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t chunk_q_nan = tg.sg_nan[0] | tg.sg_nan[1] | tg.sg_nan[2] | tg.sg_nan[3];

    // Step 2: Stream 8 keys/wave (D=128) or 4 keys/wave (D=256) with ZERO inner barriers!
    if (key_base < N) {
      const bool is_last_chunk = (h0 + uint32_t(MAX_H_CHUNK) >= H);

      for (uint32_t n0 = key_base; n0 < key_end; n0 += kKeysPerWave) {
        const uint32_t n = n0 + key_in_wave;
        const bool valid = (n < key_end);
        const bool masked = (!valid) || (apply_causal && int32_t(n) > max_allowed_blk);

        float k_sc = 0.0f;
        uint32_t key_nan = chunk_q_nan;
        uint4 kw0 = uint4(0u), kw1 = uint4(0u);
        half4 k0 = half4(0.0h), k1 = half4(0.0h), k2 = half4(0.0h), k3 = half4(0.0h);
        half4 k4 = half4(0.0h), k5 = half4(0.0h), k6 = half4(0.0h), k7 = half4(0.0h);

        if (!masked) {
          k_sc = float(k_scales_f16[uint64_t(n) * uint64_t(kNumGroups) + uint64_t(sub_lane)]);
          if (mtplx::is_nan_f32(k_sc)) { key_nan = 1u; }
          const uint64_t u4_off = uint64_t(n) * uint64_t(kNumGroups * 2u) + uint64_t(sub_lane) * 2ull;
          kw0 = k_u4_base[u4_off];
          kw1 = k_u4_base[u4_off + 1ull];
          if constexpr (!kInt8Dot) {
            k0 = unpack_i8x4_h4(kw0.x);
            k1 = unpack_i8x4_h4(kw0.y);
            k2 = unpack_i8x4_h4(kw0.z);
            k3 = unpack_i8x4_h4(kw0.w);
            k4 = unpack_i8x4_h4(kw1.x);
            k5 = unpack_i8x4_h4(kw1.y);
            k6 = unpack_i8x4_h4(kw1.z);
            k7 = unpack_i8x4_h4(kw1.w);
          }
        }

        // Subwarp-local NaN OR across only the 4 or 8 lanes of this key.
        key_nan |= simd_shuffle_xor(key_nan, ushort(1));
        key_nan |= simd_shuffle_xor(key_nan, ushort(2));
        if constexpr (HEAD_DIM == 256) {
          key_nan |= simd_shuffle_xor(key_nan, ushort(4));
        }

        float acc = 0.0f;
        for (uint32_t lh = 0u; lh < h_chunk; ++lh) {
          float gdot;
          if constexpr (kInt8Dot) {
            const threadgroup uint32_t* q_src = &tg.q_u32[lh * kHeadStrideH4 + sub_lane * 9u];
            const int32_t idot =
                (qsa_dot_i8x4(q_src[0], kw0.x) + qsa_dot_i8x4(q_src[1], kw0.y)) +
                (qsa_dot_i8x4(q_src[2], kw0.z) + qsa_dot_i8x4(q_src[3], kw0.w)) +
                (qsa_dot_i8x4(q_src[4], kw1.x) + qsa_dot_i8x4(q_src[5], kw1.y)) +
                (qsa_dot_i8x4(q_src[6], kw1.z) + qsa_dot_i8x4(q_src[7], kw1.w));
            gdot = float(idot);
          } else {
            const threadgroup half4* q_src = &tg.q_h4[lh * kHeadStrideH4 + sub_lane * 9u];
            half4 hacc0 = q_src[0] * k0;
            half4 hacc1 = q_src[1] * k1;
            hacc0 = fma(q_src[2], k2, hacc0);
            hacc1 = fma(q_src[3], k3, hacc1);
            hacc0 = fma(q_src[4], k4, hacc0);
            hacc1 = fma(q_src[5], k5, hacc1);
            hacc0 = fma(q_src[6], k6, hacc0);
            hacc1 = fma(q_src[7], k7, hacc1);
            const half4 hs = hacc0 + hacc1;
            gdot = (float(hs.x) + float(hs.y)) + (float(hs.z) + float(hs.w));
          }

          float d = gdot * k_sc;
          d += simd_shuffle_xor(d, ushort(1));
          d += simd_shuffle_xor(d, ushort(2));
          if constexpr (HEAD_DIM == 256) {
            d += simd_shuffle_xor(d, ushort(4));
          }
          acc = fma(max(d, 0.0f), tg.q_sc[lh], acc);
        }

        if (valid && sub_lane == 0u) {
          const uint64_t out_idx = out_row_base + uint64_t(n);
          const float prev = (h0 == 0u) ? 0.0f : scores[out_idx];
          if (masked) {
            scores[out_idx] = -INFINITY;
          } else if (key_nan != 0u || mtplx::is_nan_f32(prev) || mtplx::is_nan_f32(acc)) {
            scores[out_idx] = mtplx::quiet_nan_f32();
          } else {
            const float total = prev + acc;
            if (is_last_chunk) {
              float ov = total * kInvSqrtD;
              if (apply_tie_break) { ov -= float(n) * 1e-12f; }
              scores[out_idx] = ov;
            } else {
              scores[out_idx] = total;
            }
          }
        }
      }
    }
    if (h0 + uint32_t(MAX_H_CHUNK) < H) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

// END _QSA_SCORE_ROT8_SOURCE
