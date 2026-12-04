# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: INT8 Rotated QSA Pooled-Key Mirror & Scorer.

Designed specifically for QSA sparse-attention families (Flash-Next ``qwen4_exp``,
Qwen4 Dense ``qwen4``, Qwen4 MoE ``qwen4_moe``) whose main attention is bounded
by ``indexer_budget`` (2,048 tokens) while the pooled-key mirror grows linearly
across 32K-256K+ context:
  - Compresses pooled keys ``[N, D_idx]`` on Metal GPU via normalized WHT
    (``mtplx::wht_d128_inplace`` / ``mtplx::wht_d256_inplace``) + block-32 symmetric
    INT8 + FP16 scales (**~3.76x smaller than FP32 mirror**).
  - Single-launch fused WHT(Q) + subwarp block-32 INT8 pooled-key scorer supporting
    arbitrary ``(H_idx, D_idx)`` geometries (4x128, 4x256, 16x256, and general
    ``H_idx >= 1``) with bank-conflict-free 72B-strided TG SRAM (1.13-9.0 KiB),
    dual ``half4`` FMA accumulators, and zero inner barriers.
  - Reads each compressed pooled key ONCE via coalesced 128B/256B vector loads
    across all ``H_idx`` heads, fuses per-head ReLU + head sum + ``1/sqrt(D)``
    + optional causal frontier + ``-n * 1e-12`` tie-break, with IEEE-754 NaN
    propagation and zero global atomics.
  - Zero Metal pipelines compiled and zero bytes allocated when S-Mode is OFF.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import numpy as np

from mtplx.smode.profile import (
    QSA_INDEX_MODE_ROT_INT8,
    SModeProfile,
    kl_divergence_from_logits,
    load_v3_common_header,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
)

QSA_ROT8_GROUP_SIZE: int = 32
QSA_ROT8_KEYS_PER_SG: int = 32
QSA_ROT8_KEYS_PER_TG: int = 128  # 4 simdgroups x 32 keys/sg
QSA_ROT8_MAX_GRID_TGS: int = 65535  # Apple Silicon per-axis threadgroup grid bound
QSA_ROT8_MIRROR_GRID_X_CAP: int = 32768  # <= 65535; tiles 262K-1M+ pooled blocks in 2D


def qsa_rot8_mirror_grid(
    num_blocks: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Return ``(grid, threadgroup, grid_stride_x)`` for mirror quantization.

    Tiles large pooled-key counts (e.g. ``262_144`` blocks at 1M context with
    ``compress_ratio=4``, or ``1_048_576`` at ``ratio=1``) across a 2D Metal
    threadgroup grid so EVERY threadgroup dimension stays ``<= 65535``.
    """
    n = int(num_blocks)
    if n <= 0:
        raise ValueError(f"num_blocks must be positive, got {n}")
    tgs_x = min(n, QSA_ROT8_MIRROR_GRID_X_CAP)
    tgs_y = (n + tgs_x - 1) // tgs_x
    if tgs_y > QSA_ROT8_MAX_GRID_TGS:
        raise ValueError(
            f"num_blocks={n} exceeds 2D Metal grid capacity "
            f"({QSA_ROT8_MIRROR_GRID_X_CAP * QSA_ROT8_MAX_GRID_TGS})"
        )
    return (tgs_x * 32, tgs_y, 1), (32, 1, 1), tgs_x


def qsa_rot8_score_grid(
    num_blocks: int,
    num_queries: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(grid, threadgroup)`` for rotated INT8 QSA scoring (every TG axis <= 65535)."""
    n = int(num_blocks)
    s = int(num_queries)
    if n <= 0 or s <= 0:
        raise ValueError(f"num_blocks ({n}) and num_queries ({s}) must be positive")
    num_key_tiles = (n + QSA_ROT8_KEYS_PER_TG - 1) // QSA_ROT8_KEYS_PER_TG
    if num_key_tiles > QSA_ROT8_MAX_GRID_TGS:
        raise ValueError(
            f"num_blocks={n} requires {num_key_tiles} key tiles (> {QSA_ROT8_MAX_GRID_TGS})"
        )
    if s > QSA_ROT8_MAX_GRID_TGS:
        raise ValueError(
            f"num_queries={s} exceeds Metal threadgroup grid Y limit ({QSA_ROT8_MAX_GRID_TGS})"
        )
    return (num_key_tiles * 128, s, 1), (128, 1, 1)


# -------------------------------------------- Metal GPU Kernels (Clean-Room)


_QSA_MIRROR_QUANT_ROT8_SOURCE = r"""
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
"""


_QSA_SCORE_TG_HEADER_EXTRA = r"""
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
"""


# Single-launch fused WHT(Q) + subwarp block-32 INT8 rotated pooled-key scorer:
#   - Maps 1 lane <-> 1 entire block-32 quantization group (32 bytes = 2x uint4)
#     and 1 FP16 scale, so 4 lanes cooperate on 1 key (8 keys/simdgroup in D=128)
#     or 8 lanes cooperate on 1 key (4 keys/simdgroup in D=256).
#   - Supports both dual half4 FMA (INT8_DOT=0) and vectorized 4-element packed
#     int8xint8 exact integer dot (INT8_DOT=1), with zero inner barriers.
#   - Scales by k_sc ONCE per 32-element block (zero per-element scale multiplies!).
_QSA_SCORE_ROT8_SOURCE = r"""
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
"""


# ------------------------------------------------------ lazy pipeline caches


@lru_cache(maxsize=4)
def _dummy_buffers():
    import mlx.core as mx

    return {
        "f32": mx.array(np.zeros(32, dtype=np.float32)),
        "u16": mx.array(np.zeros(32, dtype=np.uint16)),
        "i32": mx.array(np.zeros(32, dtype=np.int32)),
    }


@lru_cache(maxsize=4)
def _qsa_mirror_quant_kernel():
    import mlx.core as mx

    name = "mtplx_smode_qsa_mirror_quant_rot8"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["pooled_f32", "pooled_u16", "meta_u32"],
        output_names=["k_rot_i8", "k_scales_f16"],
        header=hdr,
        source=_QSA_MIRROR_QUANT_ROT8_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _qsa_score_rot8_kernel(head_dim: int, max_h_chunk: int, int8_dot: int = 0):
    import mlx.core as mx

    dot_tag = "i8x4" if int8_dot else "h4"
    name = f"mtplx_smode_qsa_score_rot8_d{head_dim}_h{max_h_chunk}_{dot_tag}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _QSA_SCORE_TG_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_f32",
            "q_u16",
            "k_rot_i8",
            "k_scales_f16",
            "causal_max_block",
            "meta_u32",
        ],
        output_names=["scores"],
        header=hdr,
        source=_QSA_SCORE_ROT8_SOURCE,
        ensure_row_contiguous=True,
    )


def _dtype_code(arr: Any) -> int:
    import mlx.core as mx

    if arr.dtype == mx.float32:
        return 0
    if arr.dtype == mx.bfloat16:
        return 1
    if arr.dtype == mx.float16:
        return 2
    raise TypeError(f"Expected float32/bfloat16/float16, got {arr.dtype}")


@lru_cache(maxsize=64)
def _pack_u32_meta(values: tuple[int, ...]) -> Any:
    import mlx.core as mx

    padded = list(values) + [0] * max(0, 16 - len(values))
    return mx.array(np.asarray(padded, dtype=np.uint32))


def _ensure_device_min_size(arr: Any, min_elems: int = 16) -> Any:
    import mlx.core as mx

    if int(arr.size) >= min_elems:
        return arr
    flat = arr.reshape((-1,))
    pad = mx.zeros((min_elems - int(flat.size),), dtype=arr.dtype)
    return mx.concatenate([flat, pad], axis=0)


# ---------------------------------------------- QSA Rotated INT8 Mirror Class


@dataclass(frozen=True)
class QsaRot8QualityReceipt:
    """Measured top-k block-set overlap and KL divergence for QSA rot8 indexing."""

    num_pooled_blocks: int
    num_heads: int
    head_dim: int
    topk: int
    topk_jaccard_mean: float
    topk_recall_mean: float
    score_max_abs_err: float
    attention_kl_nats: float
    fp32_mirror_bytes: int
    rot8_mirror_bytes: int
    memory_reduction_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_pooled_blocks": self.num_pooled_blocks,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "topk": self.topk,
            "topk_jaccard_mean": self.topk_jaccard_mean,
            "topk_recall_mean": self.topk_recall_mean,
            "score_max_abs_err": self.score_max_abs_err,
            "attention_kl_nats": self.attention_kl_nats,
            "fp32_mirror_bytes": self.fp32_mirror_bytes,
            "rot8_mirror_bytes": self.rot8_mirror_bytes,
            "memory_reduction_ratio": self.memory_reduction_ratio,
        }


class QsaRot8Mirror:
    """Compressed WHT-rotated INT8 + block-32 FP16 scale QSA pooled-key mirror on GPU."""

    def __init__(
        self,
        profile: SModeProfile,
        *,
        head_dim: int,
        group_size: int = QSA_ROT8_GROUP_SIZE,
    ) -> None:
        profile.require_enabled("QsaRot8Mirror")
        if profile.qsa_index_mode != QSA_INDEX_MODE_ROT_INT8:
            raise ValueError(
                f"QsaRot8Mirror requires qsa_index_mode=='rot_int8', "
                f"got {profile.qsa_index_mode!r} (family={profile.model_family})"
            )
        if head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
        if group_size != QSA_ROT8_GROUP_SIZE:
            raise ValueError(f"group_size must be 32, got {group_size}")

        self.profile = profile
        self.head_dim = int(head_dim)
        self.group_size = int(group_size)
        self.num_groups = self.head_dim // self.group_size
        self.k_rot_i8: Any | None = None
        self.k_scales_f16: Any | None = None

    @property
    def num_blocks(self) -> int:
        return 0 if self.k_rot_i8 is None else int(self.k_rot_i8.shape[0])

    @property
    def memory_bytes(self) -> int:
        n = self.num_blocks
        return int(n * (self.head_dim + self.num_groups * 2))

    @property
    def fp32_equivalent_bytes(self) -> int:
        return int(self.num_blocks * self.head_dim * 4)

    @property
    def compression_ratio(self) -> float:
        if self.memory_bytes == 0:
            return 1.0
        return float(self.fp32_equivalent_bytes) / float(self.memory_bytes)

    def append(self, pooled_keys: Any) -> None:
        """Rotate and quantize incoming pooled keys ``[N_new, D]`` or ``[1, N_new, D]`` on GPU."""
        import mlx.core as mx

        if pooled_keys.ndim == 3:
            if int(pooled_keys.shape[0]) != 1:
                raise ValueError(f"Expected batch=1 for 3D pooled_keys, got {pooled_keys.shape}")
            keys_2d = pooled_keys[0]
        elif pooled_keys.ndim == 2:
            keys_2d = pooled_keys
        else:
            raise ValueError(f"pooled_keys must be 2D [N, D] or 3D [1, N, D], got {pooled_keys.shape}")

        n_new, d_dim = int(keys_2d.shape[0]), int(keys_2d.shape[1])
        if d_dim != self.head_dim:
            raise ValueError(f"head_dim mismatch: mirror={self.head_dim}, input={d_dim}")
        if n_new == 0:
            return

        dtype_c = _dtype_code(keys_2d)
        dummies = _dummy_buffers()
        p_f32 = keys_2d if dtype_c == 0 else dummies["f32"]
        p_u16 = keys_2d.view(mx.uint16) if dtype_c != 0 else dummies["u16"]
        grid, threadgroup, grid_stride = qsa_rot8_mirror_grid(n_new)
        meta = _pack_u32_meta((n_new, d_dim, dtype_c, grid_stride))

        kernel = _qsa_mirror_quant_kernel()
        ki8, ksc = kernel(
            inputs=[p_f32, p_u16, meta],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(n_new, d_dim), (n_new, self.num_groups)],
            output_dtypes=[mx.int8, mx.float16],
        )
        record_smode_dispatch(1)
        record_smode_allocation("qsa_index_rot8", n_new * (d_dim + self.num_groups * 2))

        if self.k_rot_i8 is None:
            self.k_rot_i8 = ki8
            self.k_scales_f16 = ksc
        else:
            self.k_rot_i8 = mx.concatenate([self.k_rot_i8, ki8], axis=0)
            self.k_scales_f16 = mx.concatenate([self.k_scales_f16, ksc], axis=0)

    def score(
        self,
        q: Any,
        *,
        causal_max_block: Any | None = None,
        apply_tie_break: bool = True,
        use_int8_dot: bool = False,
    ) -> Any:
        """Score queries ``q`` (``[S, H_idx, D_idx]`` or ``[1, S, H_idx, D_idx]``) on GPU."""
        import mlx.core as mx

        if self.k_rot_i8 is None or self.num_blocks == 0:
            raise ValueError("Cannot score against an empty QsaRot8Mirror")

        if q.ndim == 4:
            if int(q.shape[0]) != 1:
                raise ValueError(f"Expected batch=1 for 4D q, got {q.shape}")
            q_3d = q[0]
        elif q.ndim == 3:
            q_3d = q
        else:
            raise ValueError(f"q must be [S, H, D] or [1, S, H, D], got {q.shape}")

        s_len, h_idx, d_dim = (int(x) for x in q_3d.shape)
        if d_dim != self.head_dim:
            raise ValueError(f"head_dim mismatch: mirror={self.head_dim}, q={d_dim}")
        if s_len <= 0 or h_idx <= 0:
            raise ValueError(f"Invalid q shape: {tuple(q_3d.shape)}")

        n_blocks = self.num_blocks
        q_dtype_c = _dtype_code(q_3d)
        dummies = _dummy_buffers()
        q_f32 = q_3d if q_dtype_c == 0 else dummies["f32"]
        q_u16 = q_3d.view(mx.uint16) if q_dtype_c != 0 else dummies["u16"]

        apply_causal = causal_max_block is not None
        if apply_causal:
            cmb_raw = (
                causal_max_block
                if causal_max_block.dtype == mx.int32
                else causal_max_block.astype(mx.int32)
            )
            cmb_in = _ensure_device_min_size(cmb_raw)
        else:
            cmb_in = dummies["i32"]

        score_meta = _pack_u32_meta(
            (
                s_len,
                h_idx,
                d_dim,
                n_blocks,
                q_dtype_c,
                1 if apply_causal else 0,
                1 if apply_tie_break else 0,
            )
        )
        grid, threadgroup = qsa_rot8_score_grid(n_blocks, s_len)

        max_h_chunk = 4 if h_idx <= 4 else 16
        int8_dot = 1 if use_int8_dot else 0
        kernel = _qsa_score_rot8_kernel(d_dim, max_h_chunk=max_h_chunk, int8_dot=int8_dot)
        scores = kernel(
            inputs=[
                q_f32,
                q_u16,
                _ensure_device_min_size(self.k_rot_i8),
                _ensure_device_min_size(self.k_scales_f16),
                cmb_in,
                score_meta,
            ],
            template=[
                ("HEAD_DIM", d_dim),
                ("MAX_H_CHUNK", max_h_chunk),
                ("INT8_DOT", int8_dot),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(s_len, n_blocks)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)
        return scores

    def select_topk_blocks(
        self,
        q: Any,
        *,
        topk: int = 512,
        causal_max_block: Any | None = None,
        apply_tie_break: bool = True,
        use_int8_dot: bool = False,
    ) -> tuple[Any, Any]:
        """Score on GPU and return ``(topk_block_indices [S, K], scores [S, N])``."""
        import mlx.core as mx

        scores = self.score(
            q,
            causal_max_block=causal_max_block,
            apply_tie_break=apply_tie_break,
            use_int8_dot=use_int8_dot,
        )
        k_eff = min(int(topk), self.num_blocks)
        idx = mx.argpartition(-scores, kth=k_eff - 1, axis=-1)[:, :k_eff]
        return idx, scores


def qsa_rot8_sparse_attend(
    q_attn: Any,
    q_idx: Any,
    mirror: QsaRot8Mirror,
    k_rot_i8: Any,
    k_scales: Any,
    v_rot_u8: Any,
    v_scales: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int = 512,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    causal_max_block: Any | None = None,
    softmax_scale: float | None = None,
    use_int8_dot: bool = False,
    use_nax_int8: bool = False,
    force_simd: bool = False,
) -> tuple[Any, Any]:
    """Zero-copy rotated QSA sparse attention: rot8 block selection + Log-Space ``v_scale`` KV attention.

    Feeds the selected top-k pooled block indices directly as ``page_table`` with
    ``page_size=compress_ratio`` into :func:`smode_kv_rot_int8_attention` (zero KV
    gather copy, single-``exp2`` log-space ``v_scale`` folding, single inverse WHT).
    """
    profile.require_enabled("qsa_index_rot8.sparse_attend")
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")

    import mlx.core as mx
    from mtplx.smode.kv_tiered_rot import smode_kv_rot_int8_attention

    idx, _ = mirror.select_topk_blocks(
        q_idx,
        topk=topk_blocks,
        causal_max_block=causal_max_block,
        use_int8_dot=use_int8_dot,
    )
    k_eff = int(idx.shape[-1])
    selected_tokens = k_eff * int(compress_ratio)
    dot_mode = "int8x4" if use_int8_dot else "half4"

    q_len = int(q_attn.shape[1]) if q_attn.ndim == 3 else 1
    if q_len == 1 and int(idx.shape[0]) == 1:
        out = smode_kv_rot_int8_attention(
            q_attn,
            k_rot_i8,
            k_scales,
            v_rot_u8,
            v_scales,
            profile,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            quant_len=selected_tokens,
            k_tail=k_tail,
            v_tail=v_tail,
            page_table=idx[0].astype(mx.int32),
            page_size=int(compress_ratio),
            softmax_scale=softmax_scale,
            causal=False,
            decode_fast_path=True,
            force_simd=force_simd,
            dot_mode=dot_mode,
            use_nax_int8=use_nax_int8,
        )
        return out, idx

    outs = []
    for s in range(q_len):
        o_s = smode_kv_rot_int8_attention(
            q_attn[:, s : s + 1, :],
            k_rot_i8,
            k_scales,
            v_rot_u8,
            v_scales,
            profile,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            quant_len=selected_tokens,
            k_tail=k_tail,
            v_tail=v_tail,
            page_table=idx[s].astype(mx.int32),
            page_size=int(compress_ratio),
            softmax_scale=softmax_scale,
            causal=False,
            decode_fast_path=True,
            force_simd=force_simd,
            dot_mode=dot_mode,
            use_nax_int8=use_nax_int8,
        )
        outs.append(o_s)
    return mx.concatenate(outs, axis=1), idx


def qsa_fp32_reference_scores(
    q: Any,
    pooled_fp32: Any,
    *,
    apply_tie_break: bool = True,
) -> Any:
    """Exact FP32 MLX reference mirroring ``qsa_indexer_prefill_scores``."""
    import mlx.core as mx

    q_3d = q[0] if q.ndim == 4 else q
    k_2d = pooled_fp32[0] if pooled_fp32.ndim == 3 else pooled_fp32
    d_dim = int(q_3d.shape[-1])
    n_blocks = int(k_2d.shape[0])

    per_head = mx.matmul(q_3d.astype(mx.float32), k_2d.astype(mx.float32).T)
    scores = mx.maximum(per_head, 0.0).sum(axis=1) / math.sqrt(d_dim)
    if apply_tie_break:
        scores = scores - mx.arange(n_blocks, dtype=mx.float32)[None, :] * 1e-12
    return scores


def measure_qsa_rot8_quality(
    q: Any,
    pooled_fp32: Any,
    profile: SModeProfile,
    *,
    topk: int = 512,
    apply_tie_break: bool = True,
) -> QsaRot8QualityReceipt:
    """Compare ``QsaRot8Mirror`` GPU scores against FP32 baseline on top-k overlap & KL."""
    import mlx.core as mx

    q_3d = q[0] if q.ndim == 4 else q
    k_2d = pooled_fp32[0] if pooled_fp32.ndim == 3 else pooled_fp32
    s_len, h_idx, d_dim = (int(x) for x in q_3d.shape)
    n_blocks = int(k_2d.shape[0])
    k_eff = min(int(topk), n_blocks)

    mirror = QsaRot8Mirror(profile, head_dim=d_dim)
    mirror.append(k_2d)

    scores_rot8 = mirror.score(q_3d, apply_tie_break=apply_tie_break)
    scores_ref = qsa_fp32_reference_scores(q_3d, k_2d, apply_tie_break=apply_tie_break)
    mx.eval(scores_rot8, scores_ref)

    sr = np.asarray(scores_ref, dtype=np.float32)
    sc = np.asarray(scores_rot8, dtype=np.float32)
    max_err = float(np.max(np.abs(sr - sc)))

    jaccards: list[float] = []
    recalls: list[float] = []
    kls: list[float] = []
    for row in range(s_len):
        ref_top = set(np.argpartition(-sr[row], k_eff - 1)[:k_eff].tolist())
        cand_top = set(np.argpartition(-sc[row], k_eff - 1)[:k_eff].tolist())
        inter = len(ref_top & cand_top)
        union = len(ref_top | cand_top)
        jaccards.append(inter / max(1, union))
        recalls.append(inter / max(1, len(ref_top)))
        kls.append(kl_divergence_from_logits(sr[row], sc[row]))

    return QsaRot8QualityReceipt(
        num_pooled_blocks=n_blocks,
        num_heads=h_idx,
        head_dim=d_dim,
        topk=k_eff,
        topk_jaccard_mean=float(np.mean(jaccards)),
        topk_recall_mean=float(np.mean(recalls)),
        score_max_abs_err=max_err,
        attention_kl_nats=float(np.mean(kls)),
        fp32_mirror_bytes=mirror.fp32_equivalent_bytes,
        rot8_mirror_bytes=mirror.memory_bytes,
        memory_reduction_ratio=mirror.compression_ratio,
    )


def reset_qsa_rot8_caches() -> None:
    """Clear compiled kernel caches (for clean test isolation)."""
    _qsa_mirror_quant_kernel.cache_clear()
    _qsa_score_rot8_kernel.cache_clear()
    _pack_u32_meta.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "QSA_ROT8_GROUP_SIZE",
    "QSA_ROT8_KEYS_PER_SG",
    "QSA_ROT8_KEYS_PER_TG",
    "QSA_ROT8_MAX_GRID_TGS",
    "QSA_ROT8_MIRROR_GRID_X_CAP",
    "QsaRot8Mirror",
    "QsaRot8QualityReceipt",
    "measure_qsa_rot8_quality",
    "qsa_fp32_reference_scores",
    "qsa_rot8_mirror_grid",
    "qsa_rot8_score_grid",
    "qsa_rot8_sparse_attend",
    "reset_qsa_rot8_caches",
]
