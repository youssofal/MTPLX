// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Draft vocabulary for Mistral 5 Nano: score every token from one sign bit per
// weight, then read the real 4-bit rows of the few tokens that can matter.
//
// The full 4-bit table is 453 MB and a draft step used to read all of it. The
// sign table is 101 MB. Tokens are dealt into bins of 64 by token id modulo the
// bin count, so frequent tokens (which sit next to each other) spread out. Each
// bin keeps its best kKeep tokens by sign score and gives them their real FP32
// logits; a second launch sorts out the best 64. The main model still checks
// every draft against the distribution it was drawn from, so a token the
// preview misses costs a draft, never a wrong word.

#include "nemochonk_lm_head.metal"

namespace nemochonk_draft {

using namespace nemochonk_lm;

constant constexpr uint kWidth = 3072u;           // columns of the output table
constant constexpr uint kSignWords = kWidth / 32u;
constant constexpr uint kRowWords = kWidth / 8u;  // 4-bit codes, eight a word
constant constexpr uint kGroups = kWidth / 64u;
constant constexpr uint kBinRows = 64u;
constant constexpr uint kKeep = 2u;
constant constexpr uint kPlanes = 4u;             // bits kept of each hidden value
constant constexpr float kClip = 4.0f;            // in units of the hidden row's RMS

// One token's logit from its 4-bit row, summed in FP32.
template <typename PtrX, typename PtrW, typename PtrS, typename PtrB>
inline float nc_row_logit(PtrX x, PtrW w, PtrS scales, PtrB biases, uint id, bool bf16, uint lane) {
  float acc = 0.0f;
  #pragma clang loop unroll_count(4)
  for (uint i = lane; i < kRowWords; i += 32u) {
    const uint word = w[uint64_t(id) * kRowWords + i];
    const float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
    const float4 hi = float4(as_type<uchar4>((word >> 4u) & 0x0f0f0f0fu));
    const uint c = i * 8u;
    const float4 a(nc_load16(x, c, bf16), nc_load16(x, c + 1u, bf16),
                   nc_load16(x, c + 2u, bf16), nc_load16(x, c + 3u, bf16));
    const float4 b(nc_load16(x, c + 4u, bf16), nc_load16(x, c + 5u, bf16),
                   nc_load16(x, c + 6u, bf16), nc_load16(x, c + 7u, bf16));
    const float codes = dot(float4(lo.x, hi.x, lo.y, hi.y), a) + dot(float4(lo.z, hi.z, lo.w, hi.w), b);
    const uint64_t g = uint64_t(id) * kGroups + (i >> 3u);
    acc += nc_load16(scales, g, bf16) * codes + nc_load16(biases, g, bf16) * (dot(a, 1.0f) + dot(b, 1.0f));
  }
  return simd_sum(acc);
}

// One SIMD group per threadgroup, BINS bins each.
template <uint BINS, typename PtrX, typename PtrT, typename PtrG, typename PtrW, typename PtrS, typename PtrB>
inline void nc_preview_scan(
    PtrX x, PtrT signs, PtrG gains, PtrW w, PtrS scales, PtrB biases,
    device float* vals, device int32_t* ids, uint bins, bool bf16, uint group, uint lane) {
  // Four bit planes of the hidden row. Each lane packs the 96 columns it scores.
  float square = 0.0f;
  for (uint k = 0u; k < kSignWords / 32u; ++k) {
    for (uint i = 0u; i < 32u; ++i) {
      const float v = nc_load16(x, (32u * k + lane) * 32u + i, bf16);
      square = fma(v, v, square);
    }
  }
  const float rms = sqrt(simd_sum(square) / float(kWidth));
  const float step = rms > 0.0f ? float(1u << (kPlanes - 1u)) / (kClip * rms) : 0.0f;
  uint plane[kSignWords / 32u][kPlanes] = {};
  for (uint k = 0u; k < kSignWords / 32u; ++k) {
    for (uint i = 0u; i < 32u; ++i) {
      const float v = nc_load16(x, (32u * k + lane) * 32u + i, bf16);
      const uint level = uint(clamp(fma(v, step, float(1u << (kPlanes - 1u))), 0.0f, float((1u << kPlanes) - 1u)));
      #pragma unroll
      for (uint p = 0u; p < kPlanes; ++p) {
        plane[k][p] |= ((level >> p) & 1u) << i;
      }
    }
  }

  for (uint b = 0u; b < BINS; ++b) {
    const uint bin = group * BINS + b;
    if (bin >= bins) return;
    float2 best = -INFINITY;
    uint2 pick = 0u;
    for (uint r = 0u; r < kBinRows; r += 4u) {
      const uint first = bin * kBinRows + r;
      uint4 differ = 0u;
      #pragma unroll
      for (uint k = 0u; k < kSignWords / 32u; ++k) {
        const uint at = first * kSignWords + 32u * k + lane;
        const uint4 row(signs[at], signs[at + kSignWords], signs[at + 2u * kSignWords], signs[at + 3u * kSignWords]);
        #pragma unroll
        for (uint p = 0u; p < kPlanes; ++p) {
          differ += popcount(row ^ plane[k][p]) << p;
        }
      }
      differ = simd_sum(differ);
      const float4 gain(gains[first], gains[first + 1u], gains[first + 2u], gains[first + 3u]);
      const float4 score = gain * (float(((1u << kPlanes) - 1u) * kWidth) - 2.0f * float4(differ));
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        if (score[j] > best.x) {
          best = float2(score[j], best.x);
          pick = uint2(r + j, pick.x);
        } else if (score[j] > best.y) {
          best.y = score[j];
          pick.y = r + j;
        }
      }
    }
    #pragma unroll
    for (uint t = 0u; t < kKeep; ++t) {
      const uint id = bin + pick[t] * bins;
      const float logit = nc_row_logit(x, w, scales, biases, id, bf16, lane);
      if (lane == 0u) {
        vals[bin * kKeep + t] = logit;
        ids[bin * kKeep + t] = int32_t(id);
      }
    }
  }
}

// The best 64 of the scan, sorted, in one threadgroup of four SIMD groups.
template <typename PtrV, typename PtrI>
inline void nc_preview_select(
    threadgroup ShortlistMergeTgStorage& tg, PtrV vals, PtrI ids,
    device int32_t* out_ids, device float* out_vals, uint count, uint sg, uint lane) {
  Ranked64 best = {{-INFINITY, -1}, {-INFINITY, -1}};
  for (uint base = sg * 64u; base < count; base += 256u) {
    const uint i = base + lane;
    const Candidate a = nc_candidate(i < count ? vals[i] : -INFINITY, i);
    const Candidate b = nc_candidate(i + 32u < count ? vals[i + 32u] : -INFINITY, i + 32u);
    // Nothing in this chunk beats the 64th best so far.
    if (base >= 256u && simd_max(max(a.value, b.value)) <= simd_min(best.second.value)) continue;
    const Ranked64 chunk = nc_sort64(a, b, lane);
    best = base < 256u ? chunk : nc_keep64(best, nc_reverse(chunk.second), nc_reverse(chunk.first), lane);
  }
  best = nc_reduce_lists(tg, best, sg, lane);
  if (sg != 0u) return;
  out_ids[lane] = best.first.id < 0 ? -1 : ids[best.first.id];
  out_vals[lane] = best.first.value;
  out_ids[lane + 32u] = best.second.id < 0 ? -1 : ids[best.second.id];
  out_vals[lane + 32u] = best.second.value;
}

}  // namespace nemochonk_draft

// --- MTPLX_STANDALONE_ENTRY_POINTS ---

kernel void nemochonk_draft_vocab_scan(
    const device uint16_t* x [[buffer(0)]],
    const device uint32_t* signs [[buffer(1)]],
    const device float* gains [[buffer(2)]],
    const device uint32_t* w [[buffer(3)]],
    const device uint16_t* scales [[buffer(4)]],
    const device uint16_t* biases [[buffer(5)]],
    device float* vals [[buffer(6)]],
    device int32_t* ids [[buffer(7)]],
    constant uint2& bins_bf16 [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_draft::nc_preview_scan<2u>(
      x, signs, gains, w, scales, biases, vals, ids, bins_bf16.x, bins_bf16.y != 0u, group, lane);
}

kernel void nemochonk_draft_vocab_select(
    const device float* vals [[buffer(0)]],
    const device int32_t* ids [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
  nemochonk_draft::nc_preview_select(tg, vals, ids, out_ids, out_vals, count, sg, lane);
}
