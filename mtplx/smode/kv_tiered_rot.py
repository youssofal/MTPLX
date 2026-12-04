# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: Tiered Rotated INT8 & K5V4 KV Attention (Split-KV).

Wires ``native/kernels/v3/mtplx_smode_kv_rot.metal`` directly on Metal GPU plus
compile-time ``HEAD_DIM``-specialized, low-register, vectorized GQA Split-KV
decode kernels (sharing verbatim ``mtplx_smode_kv_rot_reduce``):
  - ``rot_int8`` (``SMODE_STANDARD``): WHT-rotated INT8 K + bias-shifted UINT8 V
    (~1.94x smaller than BF16 KV). Uses coalesced 128B/256B vector loads,
    single-cycle ``exp2`` online softmax, <= 2.1 KiB (D=128) / 4.1 KiB (D=256)
    TG SRAM, and zero register spills for decode (``q_len == 1``), and verbatim
    ``mtplx_smode_kv_rot_int8`` (Metal 4.0 MPP / portable SIMD) for multi-row
    verify/prefill (``q_len > 1``) or explicit ``decode_fast_path=False``.
  - ``rot_k5v4`` (``SMODE_EXTREME``): 5-bit rotated K + 4-bit rotated V per-group
    affine storage (~2.90x smaller than BF16 KV) with fast 20-bit/16-bit vector
    unpack for decode and verbatim ``mtplx_smode_kv_rot_k5v4`` for multi-row.
  - Tiered Crossover (P1-8): recent tokens (``<= kv_tail_tokens``) stay lossless
    BF16/FP16, and short turns below the chip crossover (``<= kv_crossover_tokens``)
    keep ``quant_len == 0`` so short turns never slow down.
  - Mathematical Invariants: exact FP32 online softmax denominator (B7), IEEE-754
    bit-level NaN propagation, exact integer V bias removal (zero multi-tile
    ``2^23`` float overflow), and M5 Ultra dual-die lock-free Split-KV LSE merge.
  - Zero Metal pipelines compiled and zero bytes allocated when S-Mode is OFF.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import struct
from typing import Any

import numpy as np

from mtplx.smode.profile import (
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    SModeProfile,
    extract_v3_metal_kernel,
    load_v3_common_header,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
    record_smode_short_turn_bypass,
    select_kv_num_splits,
)

ROT_TILE_M: int = 16
ROT_TILE_K: int = 32
DECODE_Q_CHUNK: int = 4


# ------------------------------------------- GPU WHT Rotate + Quantize Kernels


_KV_QUANT_ROT_INT8_SOURCE = r"""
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
"""


_KV_QUANT_ROT_K5V4_SOURCE = r"""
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
"""


# --------------------- High-Bandwidth Vectorized GQA Split-KV Decode Kernels
# HEAD_DIM & Q_CHUNK compile-time specialized: union TG SRAM (<= 4.2 KiB),
# single-exp2 Log-Space v_scale Folding (ZERO inner-loop v_scale dequant,
# XOR-signed V with zero -128 subtraction, single inverse-WHT at epilogue),
# optional packed 4-element int8xint8 dot path, plus native Metal 4.0 M5 NAX
# int8xint8 -> int32 attention (with portable SIMD fallback).


_KV_DECODE_HEADER_EXTRA = r"""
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
"""


_KV_ROT_INT8_DECODE_SOURCE = r"""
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
"""


_KV_ROT_INT8_NAX_HEADER = r"""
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
"""


_KV_ROT_INT8_NAX_SOURCE = r"""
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
"""


_KV_ROT_K5V4_DECODE_SOURCE = r"""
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
"""


# ---------------------------------------------------- lazy pipeline builders


@lru_cache(maxsize=4)
def _dummy_buffers():
    import mlx.core as mx

    return {
        "u16": mx.array(np.zeros(32, dtype=np.uint16)),
        "i8": mx.array(np.zeros(32, dtype=np.int8)),
        "u8": mx.array(np.zeros(32, dtype=np.uint8)),
        "i32": mx.array(np.zeros(32, dtype=np.int32)),
        "u32": mx.array(np.zeros(32, dtype=np.uint32)),
        "f16": mx.array(np.zeros(32, dtype=np.float16)),
        "f32": mx.array(np.zeros(32, dtype=np.float32)),
    }


@lru_cache(maxsize=4)
def _kv_quant_rot_int8_kernel():
    import mlx.core as mx

    name = "mtplx_smode_kv_quant_rot_int8"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["k_in_u16", "v_in_u16", "meta_u32"],
        output_names=["k_rot_i8", "k_scales", "v_rot_u8", "v_scales"],
        header=hdr,
        source=_KV_QUANT_ROT_INT8_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_quant_rot_k5v4_kernel():
    import mlx.core as mx

    name = "mtplx_smode_kv_quant_rot_k5v4"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["k_in_u16", "v_in_u16", "meta_u32"],
        output_names=[
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
        ],
        header=hdr,
        source=_KV_QUANT_ROT_K5V4_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _kv_rot_int8_decode_kernel(
    head_dim: int,
    q_chunk: int = DECODE_Q_CHUNK,
    half_acc: int = 0,
    int8_dot: int = 0,
):
    import mlx.core as mx

    dot_tag = "i8x4" if int8_dot else "h4"
    name = f"mtplx_smode_kv_rot_int8_decode_d{head_dim}_q{q_chunk}_ha{half_acc}_{dot_tag}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _KV_DECODE_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_INT8_DECODE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _kv_rot_int8_nax_kernel(head_dim: int, force_simd: bool = False):
    import mlx.core as mx

    tag = "simd" if force_simd else "nax"
    name = f"mtplx_smode_kv_rot_int8_logspace_{tag}_d{head_dim}"
    record_smode_pipeline(name)
    hdr = (
        load_v3_common_header(force_simd=force_simd)
        + "\n"
        + _KV_DECODE_HEADER_EXTRA
        + "\n"
        + _KV_ROT_INT8_NAX_HEADER
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_INT8_NAX_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _kv_rot_k5v4_decode_kernel(
    head_dim: int,
    q_chunk: int = DECODE_Q_CHUNK,
    half_acc: int = 0,
):
    import mlx.core as mx

    name = f"mtplx_smode_kv_rot_k5v4_decode_d{head_dim}_q{q_chunk}_ha{half_acc}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _KV_DECODE_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_K5V4_DECODE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_int8_attend_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_int8",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_int8_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint32_t kv_cap = kv_cap_buf[0];
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_k5v4_attend_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_k5v4",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_k5v4_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint32_t kv_cap = kv_cap_buf[0];
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_reduce_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_reduce",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_reduce_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint2 tgid = threadgroup_position_in_grid.xy;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["partial_o", "partial_m", "partial_l", "partial_nan", "desc_u32"],
        output_names=["out"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


# --------------------------------------------------------------- pack helpers


@lru_cache(maxsize=128)
def _pack_kv_desc(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    quant_len: int,
    fp16_tail_len: int,
    q_len: int,
    page_size: int,
    group_size: int,
    softmax_scale: float,
    tail_is_bf16: bool,
    causal: bool,
    num_splits: int,
) -> Any:
    import mlx.core as mx

    raw = struct.pack(
        "<8If7I",
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(quant_len),
        int(fp16_tail_len),
        int(q_len),
        int(page_size),
        int(group_size),
        float(softmax_scale),
        1 if tail_is_bf16 else 0,
        1 if causal else 0,
        max(1, int(num_splits)),
        0,
        0,
        0,
        0,
    )
    return mx.array(np.frombuffer(raw, dtype=np.uint32).copy())


@lru_cache(maxsize=128)
def _pack_u32_vec(values: tuple[int, ...]) -> Any:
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


def _as_u16_bits(arr: Any) -> tuple[Any, bool]:
    """Return ``(uint16_bit_view, is_bf16)`` for FP16/BF16/FP32 MLX arrays."""
    import mlx.core as mx

    if arr.dtype == mx.bfloat16:
        return arr.view(mx.uint16), True
    if arr.dtype == mx.float16:
        return arr.view(mx.uint16), False
    if arr.dtype == mx.float32:
        return arr.astype(mx.float16).view(mx.uint16), False
    raise TypeError(f"Expected bfloat16/float16/float32 tensor, got {arr.dtype}")


# ---------------------------------------------- public GPU quantize functions


def quantize_kv_pages_rot_int8_gpu(
    k: Any,
    v: Any,
    profile: SModeProfile,
) -> tuple[Any, Any, Any, Any]:
    """WHT-rotate and quantize KV ``[Hkv, T, D]`` on Metal GPU to ``rot_int8``."""
    profile.require_enabled("kv_tiered_rot.quantize_rot_int8")
    import mlx.core as mx

    if k.ndim != 3 or v.shape != k.shape:
        raise ValueError(f"k and v must have matching shape [Hkv, T, D], got {k.shape}, {v.shape}")
    hkv, t_len, head_dim = (int(x) for x in k.shape)
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if t_len == 0:
        return (
            mx.zeros((hkv, 0, head_dim), dtype=mx.int8),
            mx.zeros((hkv, 0), dtype=mx.float32),
            mx.zeros((hkv, 0, head_dim), dtype=mx.uint8),
            mx.zeros((hkv, 0), dtype=mx.float32),
        )

    k_u16, k_bf16 = _as_u16_bits(k)
    v_u16, v_bf16 = _as_u16_bits(v)
    if k_bf16 != v_bf16:
        v_u16 = (v.astype(mx.bfloat16) if k_bf16 else v.astype(mx.float16)).view(mx.uint16)

    meta = _pack_u32_vec((hkv, t_len, head_dim, 1 if k_bf16 else 0))
    kernel = _kv_quant_rot_int8_kernel()
    k_rot_i8, k_scales, v_rot_u8, v_scales = kernel(
        inputs=[k_u16, v_u16, meta],
        grid=(t_len * 32, hkv, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (hkv, t_len, head_dim),
            (hkv, t_len),
            (hkv, t_len, head_dim),
            (hkv, t_len),
        ],
        output_dtypes=[mx.int8, mx.float32, mx.uint8, mx.float32],
    )
    record_smode_dispatch(1)
    nbytes = hkv * t_len * (head_dim * 2 + 8)
    record_smode_allocation("kv_rot_int8", nbytes)
    return k_rot_i8, k_scales, v_rot_u8, v_scales


def quantize_kv_pages_rot_k5v4_gpu(
    k: Any,
    v: Any,
    profile: SModeProfile,
    *,
    group_size: int = 32,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """WHT-rotate and quantize KV ``[Hkv, T, D]`` on Metal GPU to ``rot_k5v4``."""
    profile.require_enabled("kv_tiered_rot.quantize_rot_k5v4")
    import mlx.core as mx

    if k.ndim != 3 or v.shape != k.shape:
        raise ValueError(f"k and v must have matching shape [Hkv, T, D], got {k.shape}, {v.shape}")
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    hkv, t_len, head_dim = (int(x) for x in k.shape)
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")

    k_words = (head_dim * 5) // 32
    v_words = (head_dim * 4) // 32
    num_groups = head_dim // group_size
    if t_len == 0:
        return (
            mx.zeros((hkv, 0, k_words), dtype=mx.uint32),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, v_words), dtype=mx.uint32),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
        )

    k_u16, k_bf16 = _as_u16_bits(k)
    v_u16, v_bf16 = _as_u16_bits(v)
    if k_bf16 != v_bf16:
        v_u16 = (v.astype(mx.bfloat16) if k_bf16 else v.astype(mx.float16)).view(mx.uint16)

    meta = _pack_u32_vec((hkv, t_len, head_dim, 1 if k_bf16 else 0, group_size))
    kernel = _kv_quant_rot_k5v4_kernel()
    k_pack, k_sc, k_zr, v_pack, v_sc, v_zr = kernel(
        inputs=[k_u16, v_u16, meta],
        grid=(t_len * 32, hkv, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (hkv, t_len, k_words),
            (hkv, t_len, num_groups),
            (hkv, t_len, num_groups),
            (hkv, t_len, v_words),
            (hkv, t_len, num_groups),
            (hkv, t_len, num_groups),
        ],
        output_dtypes=[
            mx.uint32,
            mx.float16,
            mx.float16,
            mx.uint32,
            mx.float16,
            mx.float16,
        ],
    )
    record_smode_dispatch(1)
    nbytes = hkv * t_len * (k_words * 4 + v_words * 4 + num_groups * 8)
    record_smode_allocation("kv_rot_k5v4", nbytes)
    return k_pack, k_sc, k_zr, v_pack, v_sc, v_zr


# ----------------------------------------- public GPU attention entry points


def smode_kv_rot_int8_attention(
    q: Any,
    k_rot_i8: Any,
    k_scales: Any,
    v_rot_u8: Any,
    v_scales: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    decode_fast_path: bool = True,
    force_simd: bool = False,
    dot_mode: str = "half4",
    use_nax_int8: bool = False,
) -> Any:
    """Execute S-Mode Rotated INT8 KV Attention (+ Split-KV reduce) on Metal GPU.

    Supports:
      - Single-``exp2`` Log-Space ``v_scale`` Folding (default decode fast path):
        folds ``log2(v_scale)`` into softmax logits so ``P * V`` accumulates over
        XOR-signed quantized ``V`` with ZERO inner-loop dequantization overhead and
        a single inverse WHT at epilogue.
      - ``dot_mode="int8x4"``: vectorized 4-element packed ``int8 x int8`` exact
        integer dot path for long-context decode.
      - ``use_nax_int8=True``: delegates to :func:`smode_kv_rot_int8_nax_attention`
        using native Metal 4.0 M5 NAX ``int8 x int8 -> int32`` tensor ops (with
        portable SIMD fallback when ``force_simd=True``).
    """
    profile.require_enabled("kv_tiered_rot.rot_int8_attention")
    if use_nax_int8:
        return smode_kv_rot_int8_nax_attention(
            q,
            k_rot_i8,
            k_scales,
            v_rot_u8,
            v_scales,
            profile,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            quant_len=quant_len,
            k_tail=k_tail,
            v_tail=v_tail,
            page_table=page_table,
            page_size=page_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=num_splits,
            kv_cap=kv_cap,
            force_simd=force_simd,
        )
    if dot_mode not in ("half4", "int8x4"):
        raise ValueError(f"dot_mode must be 'half4' or 'int8x4', got {dot_mode!r}")

    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        k_i8_in = dummies["i8"]
        k_sc_in = dummies["f32"]
        v_u8_in = dummies["u8"]
        v_sc_in = dummies["f32"]
        resolved_kv_cap = 0
    else:
        k_i8_in = _ensure_device_min_size(k_rot_i8)
        k_sc_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float32 else k_scales.astype(mx.float32)
        )
        v_u8_in = _ensure_device_min_size(v_rot_u8)
        v_sc_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float32 else v_scales.astype(mx.float32)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_rot_i8.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    use_decode = bool(decode_fast_path and q_len == 1 and not force_simd)
    if use_decode and head_dim == 256 and gqa_group > 4:
        q_chunk = 8
        half_acc = 1
    else:
        q_chunk = DECODE_Q_CHUNK
        half_acc = 0
    int8_dot = 1 if dot_mode == "int8x4" else 0
    tile_m = q_chunk if use_decode else ROT_TILE_M
    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=tile_m,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        profile.kv_group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_split_partials", partial_bytes)

    if use_decode:
        attend_kernel = _kv_rot_int8_decode_kernel(
            head_dim, q_chunk=q_chunk, half_acc=half_acc, int8_dot=int8_dot
        )
        row_tiles = (total_rows + q_chunk - 1) // q_chunk
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                k_i8_in,
                k_sc_in,
                v_u8_in,
                v_sc_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            template=[
                ("HEAD_DIM", head_dim),
                ("Q_CHUNK", q_chunk),
                ("HALF_ACC", half_acc),
                ("INT8_DOT", int8_dot),
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    else:
        attend_kernel = _kv_rot_int8_attend_kernel(force_simd=force_simd)
        row_tiles = (total_rows + ROT_TILE_M - 1) // ROT_TILE_M
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                k_i8_in,
                k_sc_in,
                v_u8_in,
                v_sc_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


def smode_kv_rot_int8_nax_attention(
    q: Any,
    k_rot_i8: Any,
    k_scales: Any,
    v_rot_u8: Any,
    v_scales: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    force_simd: bool = False,
) -> Any:
    """Execute Native M5 NAX ``int8 x int8 -> int32`` Rotated KV Attention with Log-Space ``v_scale`` Folding.

    Runs Metal 4.0 ``mpp::tensor_ops::matmul2d(16, 32, 32)`` on ``int8_t`` Q/K and
    log-space folded ``int8_t`` P × XOR-signed ``int8_t`` V (zero inner bias sub,
    zero inner ``v_scale`` dequant, single inverse WHT at epilogue), falling back
    cleanly to exact packed ``int8 x int8`` SIMD when ``force_simd=True``.
    """
    profile.require_enabled("kv_tiered_rot.rot_int8_nax_attention")
    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        k_i8_in = dummies["i8"]
        k_sc_in = dummies["f32"]
        v_u8_in = dummies["u8"]
        v_sc_in = dummies["f32"]
        resolved_kv_cap = 0
    else:
        k_i8_in = _ensure_device_min_size(k_rot_i8)
        k_sc_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float32 else k_scales.astype(mx.float32)
        )
        v_u8_in = _ensure_device_min_size(v_rot_u8)
        v_sc_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float32 else v_scales.astype(mx.float32)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_rot_i8.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=ROT_TILE_M,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        profile.kv_group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_nax_split_partials", partial_bytes)

    attend_kernel = _kv_rot_int8_nax_kernel(head_dim, force_simd=force_simd)
    row_tiles = (total_rows + ROT_TILE_M - 1) // ROT_TILE_M
    out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
        inputs=[
            q_u16,
            k_i8_in,
            k_sc_in,
            v_u8_in,
            v_sc_in,
            k_tail_u16,
            v_tail_u16,
            pt_in,
            desc,
            kv_cap_buf,
        ],
        template=[("HEAD_DIM", head_dim)],
        grid=(num_kv_heads * 128, row_tiles, resolved_splits),
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
    )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


def smode_kv_rot_k5v4_attention(
    q: Any,
    k_packed_5b: Any,
    k_scales: Any,
    k_zeros: Any,
    v_packed_4b: Any,
    v_scales: Any,
    v_zeros: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    group_size: int = 32,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    decode_fast_path: bool = True,
    force_simd: bool = False,
) -> Any:
    """Execute S-Mode Rotated K5V4 KV Attention (+ Split-KV reduce) on Metal GPU."""
    profile.require_enabled("kv_tiered_rot.rot_k5v4_attention")
    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        kp_in = dummies["u32"]
        ks_in = dummies["f16"]
        kz_in = dummies["f16"]
        vp_in = dummies["u32"]
        vs_in = dummies["f16"]
        vz_in = dummies["f16"]
        resolved_kv_cap = 0
    else:
        kp_in = _ensure_device_min_size(k_packed_5b)
        ks_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float16 else k_scales.astype(mx.float16)
        )
        kz_in = _ensure_device_min_size(
            k_zeros if k_zeros.dtype == mx.float16 else k_zeros.astype(mx.float16)
        )
        vp_in = _ensure_device_min_size(v_packed_4b)
        vs_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float16 else v_scales.astype(mx.float16)
        )
        vz_in = _ensure_device_min_size(
            v_zeros if v_zeros.dtype == mx.float16 else v_zeros.astype(mx.float16)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_packed_5b.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    use_decode = bool(decode_fast_path and q_len == 1 and not force_simd)
    if use_decode and head_dim == 256 and gqa_group > 4:
        q_chunk = 8
        half_acc = 1
    else:
        q_chunk = DECODE_Q_CHUNK
        half_acc = 0
    tile_m = q_chunk if use_decode else 1
    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=tile_m,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_k5v4_split_partials", partial_bytes)

    if use_decode:
        attend_kernel = _kv_rot_k5v4_decode_kernel(
            head_dim, q_chunk=q_chunk, half_acc=half_acc
        )
        row_tiles = (total_rows + q_chunk - 1) // q_chunk
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                kp_in,
                ks_in,
                kz_in,
                vp_in,
                vs_in,
                vz_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            template=[
                ("HEAD_DIM", head_dim),
                ("Q_CHUNK", q_chunk),
                ("HALF_ACC", half_acc),
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    else:
        attend_kernel = _kv_rot_k5v4_attend_kernel(force_simd=force_simd)
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                kp_in,
                ks_in,
                kz_in,
                vp_in,
                vs_in,
                vz_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            grid=(num_kv_heads * 32, total_rows, resolved_splits),
            threadgroup=(32, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


# ------------------------------------------- TieredRotKVCache State Container


@dataclass
class TieredRotKVStats:
    """Memory & tiering breakdown for a ``TieredRotKVCache`` instance."""

    total_tokens: int
    quant_len: int
    tail_len: int
    kv_mode: str
    kv_bytes: int
    bf16_equivalent_bytes: int
    compression_ratio: float
    short_turn_lossless_active: bool


class TieredRotKVCache:
    """Tiered BF16-recent + WHT-rotated INT8/K5V4 older KV cache on Metal GPU."""

    def __init__(
        self,
        profile: SModeProfile,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 0,
    ) -> None:
        profile.require_enabled("TieredRotKVCache")
        if profile.kv_mode not in (KV_MODE_ROT_INT8, KV_MODE_ROT_K5V4):
            raise ValueError(
                f"TieredRotKVCache requires kv_mode in {{'rot_int8', 'rot_k5v4'}}, "
                f"got {profile.kv_mode!r} (family={profile.model_family})"
            )
        if head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")

        self.profile = profile
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)

        self.quant_len: int = 0
        self.tail_k: Any | None = None
        self.tail_v: Any | None = None
        self.page_table: Any | None = None

        self.k_rot_i8: Any | None = None
        self.k_scales_f32: Any | None = None
        self.v_rot_u8: Any | None = None
        self.v_scales_f32: Any | None = None

        self.k_packed_5b: Any | None = None
        self.k_scales_f16: Any | None = None
        self.k_zeros_f16: Any | None = None
        self.v_packed_4b: Any | None = None
        self.v_scales_f16: Any | None = None
        self.v_zeros_f16: Any | None = None

    @property
    def tail_len(self) -> int:
        return 0 if self.tail_k is None else int(self.tail_k.shape[1])

    @property
    def total_tokens(self) -> int:
        return self.quant_len + self.tail_len

    def append(self, k_new: Any, v_new: Any) -> None:
        """Append new BF16/FP16 KV ``[Hkv, T_new, D]`` and compress older prefix past crossover."""
        import mlx.core as mx

        if k_new.ndim != 3 or v_new.shape != k_new.shape:
            raise ValueError(f"Expected [Hkv, T, D] KV tensors, got {k_new.shape}, {v_new.shape}")
        if int(k_new.shape[0]) != self.num_kv_heads or int(k_new.shape[2]) != self.head_dim:
            raise ValueError(
                f"KV geometry mismatch: expected ({self.num_kv_heads}, *, {self.head_dim}), "
                f"got {tuple(k_new.shape)}"
            )

        if self.tail_k is None:
            self.tail_k = k_new
            self.tail_v = v_new
        else:
            self.tail_k = mx.concatenate([self.tail_k, k_new], axis=1)
            self.tail_v = mx.concatenate([self.tail_v, v_new], axis=1)

        total = self.total_tokens
        if self.quant_len == 0 and total <= self.profile.kv_crossover_tokens:
            record_smode_short_turn_bypass()
            return

        target_tail = max(0, int(self.profile.kv_tail_tokens))
        overflow = self.tail_len - target_tail
        align = self.page_size if self.page_size > 0 else ROT_TILE_K
        flush_len = (overflow // align) * align if overflow >= align else 0
        if flush_len <= 0:
            return

        k_flush = self.tail_k[:, :flush_len, :]
        v_flush = self.tail_v[:, :flush_len, :]
        self.tail_k = self.tail_k[:, flush_len:, :]
        self.tail_v = self.tail_v[:, flush_len:, :]

        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            ki8, ksc, vu8, vsc = quantize_kv_pages_rot_int8_gpu(k_flush, v_flush, self.profile)
            if self.k_rot_i8 is None:
                self.k_rot_i8, self.k_scales_f32 = ki8, ksc
                self.v_rot_u8, self.v_scales_f32 = vu8, vsc
            else:
                self.k_rot_i8 = mx.concatenate([self.k_rot_i8, ki8], axis=1)
                self.k_scales_f32 = mx.concatenate([self.k_scales_f32, ksc], axis=1)
                self.v_rot_u8 = mx.concatenate([self.v_rot_u8, vu8], axis=1)
                self.v_scales_f32 = mx.concatenate([self.v_scales_f32, vsc], axis=1)
        else:
            kp, ks, kz, vp, vs, vz = quantize_kv_pages_rot_k5v4_gpu(
                k_flush, v_flush, self.profile, group_size=self.profile.kv_group_size
            )
            if self.k_packed_5b is None:
                self.k_packed_5b, self.k_scales_f16, self.k_zeros_f16 = kp, ks, kz
                self.v_packed_4b, self.v_scales_f16, self.v_zeros_f16 = vp, vs, vz
            else:
                self.k_packed_5b = mx.concatenate([self.k_packed_5b, kp], axis=1)
                self.k_scales_f16 = mx.concatenate([self.k_scales_f16, ks], axis=1)
                self.k_zeros_f16 = mx.concatenate([self.k_zeros_f16, kz], axis=1)
                self.v_packed_4b = mx.concatenate([self.v_packed_4b, vp], axis=1)
                self.v_scales_f16 = mx.concatenate([self.v_scales_f16, vs], axis=1)
                self.v_zeros_f16 = mx.concatenate([self.v_zeros_f16, vz], axis=1)

        self.quant_len += flush_len
        if self.page_size > 0:
            num_pages = self.quant_len // self.page_size
            self.page_table = mx.arange(num_pages, dtype=mx.int32)

    def attend(
        self,
        q: Any,
        *,
        softmax_scale: float | None = None,
        causal: bool = True,
        num_splits: int | None = None,
        decode_fast_path: bool = True,
        force_simd: bool = False,
        dot_mode: str = "half4",
        use_nax_int8: bool = False,
    ) -> Any:
        """Attend query ``q [Hq, q_len, D]`` over tiered quantized prefix + lossless BF16/FP16 tail."""
        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            return smode_kv_rot_int8_attention(
                q,
                self.k_rot_i8,
                self.k_scales_f32,
                self.v_rot_u8,
                self.v_scales_f32,
                self.profile,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                quant_len=self.quant_len,
                k_tail=self.tail_k,
                v_tail=self.tail_v,
                page_table=self.page_table,
                page_size=self.page_size,
                softmax_scale=softmax_scale,
                causal=causal,
                num_splits=num_splits,
                decode_fast_path=decode_fast_path,
                force_simd=force_simd,
                dot_mode=dot_mode,
                use_nax_int8=use_nax_int8,
            )

        return smode_kv_rot_k5v4_attention(
            q,
            self.k_packed_5b,
            self.k_scales_f16,
            self.k_zeros_f16,
            self.v_packed_4b,
            self.v_scales_f16,
            self.v_zeros_f16,
            self.profile,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            quant_len=self.quant_len,
            k_tail=self.tail_k,
            v_tail=self.tail_v,
            page_table=self.page_table,
            page_size=self.page_size,
            group_size=self.profile.kv_group_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=num_splits,
            decode_fast_path=decode_fast_path,
            force_simd=force_simd,
        )

    def stats(self) -> TieredRotKVStats:
        """Compute exact memory footprint & compression ratio vs BF16 KV."""
        tail_bytes = self.num_kv_heads * self.tail_len * self.head_dim * 4
        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            quant_bytes = self.num_kv_heads * self.quant_len * (self.head_dim * 2 + 8)
        else:
            k_words = (self.head_dim * 5) // 32
            v_words = (self.head_dim * 4) // 32
            ng = self.head_dim // self.profile.kv_group_size
            quant_bytes = self.num_kv_heads * self.quant_len * (k_words * 4 + v_words * 4 + ng * 8)

        total_bytes = quant_bytes + tail_bytes
        bf16_bytes = self.num_kv_heads * self.total_tokens * self.head_dim * 4
        ratio = float(bf16_bytes) / float(max(1, total_bytes)) if bf16_bytes > 0 else 1.0
        return TieredRotKVStats(
            total_tokens=self.total_tokens,
            quant_len=self.quant_len,
            tail_len=self.tail_len,
            kv_mode=self.profile.kv_mode,
            kv_bytes=total_bytes,
            bf16_equivalent_bytes=bf16_bytes,
            compression_ratio=ratio,
            short_turn_lossless_active=(self.quant_len == 0),
        )


def reset_kv_tiered_rot_caches() -> None:
    """Clear compiled kernel caches (for clean test isolation)."""
    _kv_quant_rot_int8_kernel.cache_clear()
    _kv_quant_rot_k5v4_kernel.cache_clear()
    _kv_rot_int8_decode_kernel.cache_clear()
    _kv_rot_int8_nax_kernel.cache_clear()
    _kv_rot_k5v4_decode_kernel.cache_clear()
    _kv_rot_int8_attend_kernel.cache_clear()
    _kv_rot_k5v4_attend_kernel.cache_clear()
    _kv_rot_reduce_kernel.cache_clear()
    _pack_kv_desc.cache_clear()
    _pack_u32_vec.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "DECODE_Q_CHUNK",
    "ROT_TILE_K",
    "ROT_TILE_M",
    "TieredRotKVCache",
    "TieredRotKVStats",
    "quantize_kv_pages_rot_int8_gpu",
    "quantize_kv_pages_rot_k5v4_gpu",
    "reset_kv_tiered_rot_caches",
    "smode_kv_rot_int8_attention",
    "smode_kv_rot_int8_nax_attention",
    "smode_kv_rot_k5v4_attention",
]
