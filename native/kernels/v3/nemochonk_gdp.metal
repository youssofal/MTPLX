// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Pure-Metal Kernel Family: Gated DeltaProduct (GDP H=3) & 3-Stream Wide Residual
//
// Covers:
//   1. nemochonk_gdp_gates               : Single-launch FP32 decay & sigmoid beta gates
//                                          (reads directly from packed 6-in-1 projection).
//   2. nemochonk_gdp_conv_silu_split     : Fused 4-tap causal conv1d + SiLU + Q/K/V split
//                                          with contiguous conv_state & rollback history.
//   3. nemochonk_gdp_householder_h3      : Fused single-decay + H=3 strictly ordered
//                                          Householder updates S <- S + beta*(v - S*k)*k^T,
//                                          post-update-3 scaled q read and per-token snapshot
//                                          capture (verify T=1..8).
//      nemochonk_gdp_token_keys,         : The same recurrence for prompts (T >= 32): one pass
//      nemochonk_gdp_recurrence            over a state row per token instead of four.
//   4. nemochonk_gdp_rollback_o1         : Single-launch O(1) rollback of both FP32 state S
//                                          and contiguous conv_state across batched lanes.
//   5. nemochonk_gdp_gated_norm          : Fused Mamba2 output SiLU gate THEN grouped RMSNorm.
//      nemochonk_gdp_verify              : Single-dispatch Nano decode and verify (T=1..6).
//   6. nemochonk_wide_residual_read_norm : Single-pass register-cached 3-stream independent
//                                          sigmoid read (+ optional RMSNorm) & dual-read.
//   7. nemochonk_wide_residual_write     : Fused 3-stream learned retention + gated writeback
//                                          (with optional extra_update & fused next-read).
//
// Portability: compiles cleanly under -std=macos-metal2.3, metal3.1, and metal4.0
// with -Wall -Werror, zero global atomics, <= 512 threads/TG (M1 704-thread safe),
// and zero-copy uint16_t views for both BF16 (M3-M5) and FP16 (M1-M2).

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace nemochonk_gdp {

constant constexpr uint32_t kGdpMaxRegChunks = 8u;   // Register path up to Dk = 256
constant constexpr uint32_t kWideMaxStreams = 8u;    // Register-cached residual streams
constant constexpr uint32_t kWidePreThreads = 256u;  // 8 simdgroups per row
constant constexpr uint32_t kWidePreNumSGs = 8u;
constant constexpr uint32_t kWideRegSlots = 32u;     // Up to H = 8,192 single-pass in regs

// Descriptor structs (all uint32_t fields for uniform host/MLX ABI).

struct GdpGatesDesc {
  uint32_t B;
  uint32_t T;
  uint32_t Hv;
  uint32_t H;
  uint32_t has_lower_bound;
  uint32_t lower_bound_bits;  // float bits
  uint32_t io_is_bf16;
  uint32_t decay_stride_t;    // stride between consecutive tokens in decay_logits
  uint32_t decay_offset;      // channel offset inside packed projection
  uint32_t beta_stride_t;     // stride between consecutive tokens in beta_logits
  uint32_t beta_offset;       // channel offset inside packed projection
  uint32_t _pad0;
};

struct GdpConvSplitDesc {
  uint32_t B;
  uint32_t T;
  uint32_t Hk;
  uint32_t Hv;
  uint32_t Dk;
  uint32_t Dv;
  uint32_t H;
  uint32_t conv_k;            // 4 for standard GDP
  uint32_t in_stride_t;       // >= C_qkv (supports direct packed 6-in-1 input)
  uint32_t io_is_bf16;
  uint32_t flags;             // bit 0: write conv_history [B, T + conv_k - 1, C_qkv]
  uint32_t _pad0;
};

struct GdpStepDesc {
  uint32_t B;
  uint32_t T;
  uint32_t Hv;
  uint32_t Hk;
  uint32_t Dv;
  uint32_t Dk;
  uint32_t H;
  uint32_t flags;             // bit 0: L2-norm Q/K; bit 1: scale Q; bit 2: write snapshots
  uint32_t l2_eps_bits;       // float bits (default 1e-6)
  uint32_t q_scale_bits;      // float bits (default 1/sqrt(Dk))
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

struct GdpRollbackDesc {
  uint32_t B;
  uint32_t T_snap;            // number of verified tokens T (snapshots has T+1 slots)
  uint32_t s_elem_count;      // Hv * Dv * Dk (FP32 elements per batch item)
  uint32_t conv_state_len;    // conv_k - 1
  uint32_t conv_channels;     // C_qkv
  uint32_t has_conv;          // 1 if rolling back conv_state in the same launch
  uint32_t _pad0;
  uint32_t _pad1;
};

struct GdpGatedNormDesc {
  uint32_t B;
  uint32_t T;
  uint32_t Hv;
  uint32_t Dv;
  uint32_t eps_bits;          // float bits
  uint32_t io_is_bf16;
  uint32_t gate_stride_t;     // >= Hv * Dv (supports direct packed 6-in-1 input)
  uint32_t gate_offset;       // channel offset of output gate inside packed input
};

struct WideResidualReadDesc {
  uint32_t N;                 // total token rows (B * T)
  uint32_t S;                 // number of residual streams (3)
  uint32_t H;                 // hidden_dim (3072)
  uint32_t eps_bits;          // float bits
  uint32_t io_is_bf16;
  uint32_t flags;             // bit 0: apply RMSNorm; bit 1: round factors to io dtype
  uint32_t _pad0;
  uint32_t _pad1;
};

struct WideResidualWriteDesc {
  uint32_t N;                 // total token rows
  uint32_t S;                 // number of residual streams (3)
  uint32_t H;                 // hidden_dim (3072)
  uint32_t max_forget_bits;   // float bits (0.1)
  uint32_t io_is_bf16;
  uint32_t flags;             // bit 0: add extra_update; bit 1: round write/retention weights to io dtype
  uint32_t eps_bits;          // used by fused write+read_norm
  uint32_t read_flags;        // bit 0: apply RMSNorm on fused next-read; bit 1: round next-read factors to io dtype
};

// Address-space agnostic 16-bit / FP32 scalar readers.
inline float nc_decode16(uint16_t raw, bool is_bf16) {
  return is_bf16 ? bf16_bits_to_f32(raw) : float(as_type<half>(raw));
}

template <typename Ptr>
inline float nc_load16(Ptr ptr, uint64_t idx, bool is_bf16) {
  return nc_decode16(ptr[idx], is_bf16);
}

inline void nc_store16(device uint16_t* ptr, uint64_t idx, float val, bool is_bf16) {
  if (is_bf16) {
    ptr[idx] = f32_to_bf16_bits(val);
  } else {
    ptr[idx] = as_type<uint16_t>(half(val));
  }
}

inline float nc_round_io(float val, bool is_bf16) {
  if (is_bf16) {
    return bf16_bits_to_f32(f32_to_bf16_bits(val));
  }
  return float(half(val));
}

inline float nc_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float nc_silu(float x) {
  return x * nc_sigmoid(x);
}

inline float nc_softplus(float x) {
  if (x > 20.0f) {
    return x;
  }
  if (x < -20.0f) {
    return exp(x);
  }
  return log(1.0f + exp(x));
}

inline float nc_decay(float x, float a_log, bool bounded, uint lower_bits) {
  float log_decay = -exp(a_log) * nc_softplus(x);
  if (bounded) log_decay = max(log_decay, as_type<float>(lower_bits));
  return exp(log_decay);
}

// ---------------------------------------------------------------------------
// Impl 1: Fused GDP Gates (softplus log-decay + exp + sigmoid beta)
// Grid: ceil((B * T * Hv) / 128) x 1 x 1, TG: 128 threads.
// ---------------------------------------------------------------------------
template <typename PtrD, typename PtrB, typename PtrA, typename PtrDt>
inline void gdp_gates_impl(
    PtrD decay_logits,
    PtrB beta_logits,
    PtrA a_log,
    PtrDt dt_bias,
    device float* decay_out,
    device float* beta_out,
    thread const GdpGatesDesc& desc,
    uint gid) {
  const uint32_t total = desc.B * desc.T * desc.Hv;
  if (gid >= total || desc.Hv == 0u || desc.H == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const uint32_t bt = gid / desc.Hv;
  const uint32_t hv = gid - bt * desc.Hv;

  const uint64_t d_idx = uint64_t(bt) * uint64_t(desc.decay_stride_t) +
                         uint64_t(desc.decay_offset) + uint64_t(hv);
  const float d_raw = nc_load16(decay_logits, d_idx, is_bf16);
  const float x = d_raw + float(dt_bias[hv]);
  decay_out[gid] = nc_decay(x, float(a_log[hv]), desc.has_lower_bound, desc.lower_bound_bits);

  const uint64_t b_in_base = uint64_t(bt) * uint64_t(desc.beta_stride_t) +
                             uint64_t(desc.beta_offset) + uint64_t(hv) * uint64_t(desc.H);
  const uint64_t b_out_base = uint64_t(gid) * uint64_t(desc.H);
  for (uint32_t h = 0u; h < desc.H; ++h) {
    const float b_raw = nc_load16(beta_logits, b_in_base + uint64_t(h), is_bf16);
    beta_out[b_out_base + uint64_t(h)] = nc_sigmoid(b_raw);
  }
}

// ---------------------------------------------------------------------------
// Impl 2: Fused Causal Conv1d + SiLU + Q/K/V Split + Contiguous History/State
// Grid: ceil(C_qkv / 128) x T x B, TG: 128 threads.
// ---------------------------------------------------------------------------
template <typename PtrIn, typename PtrSt, typename PtrW>
inline void gdp_conv_silu_split_impl(
    PtrIn packed_in,
    PtrSt conv_state_in,
    PtrW conv_weight,
    device uint16_t* q_out,
    device uint16_t* k_out,
    device uint16_t* v_out,
    device uint16_t* conv_state_out,
    device uint16_t* conv_history,
    thread const GdpConvSplitDesc& desc,
    uint3 gid) {
  const uint32_t q_dim = desc.Hk * desc.Dk;
  const uint32_t k_dim = desc.Hk * desc.H * desc.Dk;
  const uint32_t v_dim = desc.Hv * desc.H * desc.Dv;
  const uint32_t C = q_dim + k_dim + v_dim;
  const uint32_t c = gid.x;
  const uint32_t t = gid.y;
  const uint32_t b = gid.z;
  if (c >= C || t >= desc.T || b >= desc.B || desc.conv_k == 0u) {
    return;
  }

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool write_hist = (desc.flags & 1u) != 0u;
  const uint32_t state_len = desc.conv_k - 1u;
  const uint64_t state_batch_off = uint64_t(b) * uint64_t(state_len) * uint64_t(C);
  const uint64_t in_batch_off = uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.in_stride_t);
  const uint64_t w_base = uint64_t(c) * uint64_t(desc.conv_k);

  // Copy initial conv_state prefix into conv_history once (t == 0) if capturing rollback history.
  if (write_hist && t == 0u) {
    const uint64_t hist_batch_off = uint64_t(b) * uint64_t(desc.T + state_len) * uint64_t(C);
    for (uint32_t j = 0u; j < state_len; ++j) {
      conv_history[hist_batch_off + uint64_t(j) * uint64_t(C) + uint64_t(c)] =
          conv_state_in[state_batch_off + uint64_t(j) * uint64_t(C) + uint64_t(c)];
    }
  }

  // Record raw current input into conv_history and final contiguous conv_state_out.
  const uint16_t raw_curr =
      packed_in[in_batch_off + uint64_t(t) * uint64_t(desc.in_stride_t) + uint64_t(c)];
  if (write_hist) {
    const uint64_t hist_batch_off = uint64_t(b) * uint64_t(desc.T + state_len) * uint64_t(C);
    conv_history[hist_batch_off + uint64_t(state_len + t) * uint64_t(C) + uint64_t(c)] = raw_curr;
  }

  // Write final contiguous conv_state_out when t == desc.T - 1 (covers T < state_len cleanly).
  if (t + 1u == desc.T) {
    for (uint32_t j = 0u; j < state_len; ++j) {
      // Slot j of new state corresponds to position (T - state_len + j) relative to start of chunk.
      const int32_t src_pos = int32_t(desc.T) - int32_t(state_len) + int32_t(j);
      uint16_t val_bits = 0u;
      if (src_pos < 0) {
        const uint32_t old_slot = uint32_t(int32_t(state_len) + src_pos);
        val_bits = conv_state_in[state_batch_off + uint64_t(old_slot) * uint64_t(C) + uint64_t(c)];
      } else {
        val_bits = packed_in[in_batch_off + uint64_t(src_pos) * uint64_t(desc.in_stride_t) +
                             uint64_t(c)];
      }
      conv_state_out[state_batch_off + uint64_t(j) * uint64_t(C) + uint64_t(c)] = val_bits;
    }
  }

  // Causal depthwise conv1d: tap j in [0..conv_k-1], tap (conv_k-1) is current token t.
  float acc = 0.0f;
  for (uint32_t j = 0u; j < desc.conv_k; ++j) {
    const int32_t pos = int32_t(t) - int32_t(state_len) + int32_t(j);
    float x_tap = 0.0f;
    if (pos < 0) {
      const uint32_t old_slot = uint32_t(int32_t(state_len) + pos);
      x_tap = nc_load16(conv_state_in,
                        state_batch_off + uint64_t(old_slot) * uint64_t(C) + uint64_t(c),
                        is_bf16);
    } else {
      x_tap = nc_load16(packed_in,
                        in_batch_off + uint64_t(pos) * uint64_t(desc.in_stride_t) + uint64_t(c),
                        is_bf16);
    }
    const float w_tap = nc_load16(conv_weight, w_base + uint64_t(j), is_bf16);
    acc = fma(x_tap, w_tap, acc);
  }
  const float y = nc_silu(acc);

  const uint64_t bt = uint64_t(b) * uint64_t(desc.T) + uint64_t(t);
  if (c < q_dim) {
    nc_store16(q_out, bt * uint64_t(q_dim) + uint64_t(c), y, is_bf16);
  } else if (c < q_dim + k_dim) {
    nc_store16(k_out, bt * uint64_t(k_dim) + uint64_t(c - q_dim), y, is_bf16);
  } else {
    nc_store16(v_out, bt * uint64_t(v_dim) + uint64_t(c - q_dim - k_dim), y, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 3: Fused GDP H=3 Householder Step, Snapshot Capture & Token-Step Prefill
//
// Exact per-token recurrence (for each head hv, value channel dv):
//   1. S <- decay[b, t, hv] * S                    (single decay ONCE)
//   2. For h = 0..H-1 (strictly sequential!):
//        k_h = l2norm(k[b, t, hk, h])              (if flags & 1)
//        v_hat = dot(S[dv, :], k_h)
//        delta = beta[b, t, hv, h] * (v[b, t, hv, h, dv] - v_hat)
//        S[dv, :] <- S[dv, :] + delta * k_h
//   3. q_t = l2norm(q[b, t, hk]) * q_scale         (AFTER update H-1!)
//      y[b, t, hv, dv] = dot(S[dv, :], q_t)
//   4. Optional snapshot: state_snapshots[b, t + 1, hv, dv, :] = S[dv, :]
//
// Grid: (B * Hv) x ceil(Dv / 4) x 1, TG: 128 threads (4 simdgroups = 4 Dv rows).
// Zero threadgroup barriers, zero TG memory, S stays in 4 FP32 regs/lane at Dk=128.
// ---------------------------------------------------------------------------
template <typename PtrS, typename PtrQ, typename PtrK, typename PtrV,
          typename PtrDec, typename PtrBet>
inline void gdp_householder_h3_impl(
    PtrS s_in,
    PtrQ q_buf,
    PtrK k_buf,
    PtrV v_buf,
    PtrDec decay_buf,
    PtrBet beta_buf,
    device float* y_out,
    device float* s_out,
    device float* state_snapshots,
    thread const GdpStepDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.B * desc.Hv;
  const uint32_t dv = tgid.y * 4u + sg;
  if (head_flat >= total_heads || dv >= desc.Dv || desc.Hv == 0u || desc.Hk == 0u) {
    return;
  }

  const uint32_t b = head_flat / desc.Hv;
  const uint32_t hv = head_flat - b * desc.Hv;
  const uint32_t hk = (hv * desc.Hk) / desc.Hv;

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool do_l2norm = (desc.flags & 1u) != 0u;
  const bool do_qscale = (desc.flags & 2u) != 0u;
  const bool save_snaps = (desc.flags & 4u) != 0u;
  const float l2_eps = as_type<float>(desc.l2_eps_bits);
  const float q_scale = do_qscale ? as_type<float>(desc.q_scale_bits) : 1.0f;

  const uint64_t s_head_stride = uint64_t(desc.Hv) * uint64_t(desc.Dv) * uint64_t(desc.Dk);
  const uint64_t s_local_off =
      (uint64_t(hv) * uint64_t(desc.Dv) + uint64_t(dv)) * uint64_t(desc.Dk);
  const uint64_t s_row_off = uint64_t(b) * s_head_stride + s_local_off;

  const uint32_t num_chunks = (desc.Dk + 31u) >> 5;
  if (num_chunks > kGdpMaxRegChunks) {
    return;
  }

  float s_reg[kGdpMaxRegChunks];
  #pragma unroll
  for (uint32_t c = 0u; c < kGdpMaxRegChunks; ++c) {
    if (c < num_chunks) {
      const uint32_t d = c * 32u + lane;
      s_reg[c] = (d < desc.Dk) ? s_in[s_row_off + uint64_t(d)] : 0.0f;
    } else {
      s_reg[c] = 0.0f;
    }
  }

  // Snapshot slot 0 stores exact pre-step S_base for O(1) n_accepted == 0 rollback.
  const uint64_t snap_batch_off = uint64_t(b) * uint64_t(desc.T + 1u) * s_head_stride;
  if (save_snaps) {
    const uint64_t snap0_off = snap_batch_off + s_local_off;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      if (d < desc.Dk) {
        state_snapshots[snap0_off + uint64_t(d)] = s_reg[c];
      }
    }
  }

  const uint64_t q_batch_off = uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hk) * uint64_t(desc.Dk);
  const uint64_t k_batch_off =
      uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hk) * uint64_t(desc.H) * uint64_t(desc.Dk);
  const uint64_t v_batch_off =
      uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hv) * uint64_t(desc.H) * uint64_t(desc.Dv);
  const uint64_t dec_batch_off = uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hv);
  const uint64_t bet_batch_off = uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hv) * uint64_t(desc.H);
  const uint64_t y_batch_off = uint64_t(b) * uint64_t(desc.T) * uint64_t(desc.Hv) * uint64_t(desc.Dv);

  for (uint32_t t = 0u; t < desc.T; ++t) {
    // 1. Apply single scalar decay ONCE per token.
    const float dec = decay_buf[dec_batch_off + uint64_t(t) * uint64_t(desc.Hv) + uint64_t(hv)];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      s_reg[c] *= dec;
    }

    // 2. Apply H (typically 3) strictly ordered Householder updates.
    const uint64_t k_tok_head =
        k_batch_off + (uint64_t(t) * uint64_t(desc.Hk) + uint64_t(hk)) * uint64_t(desc.H) * uint64_t(desc.Dk);
    const uint64_t v_tok_head =
        v_batch_off + (uint64_t(t) * uint64_t(desc.Hv) + uint64_t(hv)) * uint64_t(desc.H) * uint64_t(desc.Dv);
    const uint64_t bet_tok_head =
        bet_batch_off + (uint64_t(t) * uint64_t(desc.Hv) + uint64_t(hv)) * uint64_t(desc.H);

    for (uint32_t h = 0u; h < desc.H; ++h) {
      const uint64_t k_off = k_tok_head + uint64_t(h) * uint64_t(desc.Dk);
      float k_reg[kGdpMaxRegChunks];
      float k_sq_lane = 0.0f;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = c * 32u + lane;
        const float kv = (d < desc.Dk) ? nc_load16(k_buf, k_off + uint64_t(d), is_bf16) : 0.0f;
        k_reg[c] = kv;
        k_sq_lane = fma(kv, kv, k_sq_lane);
      }
      if (do_l2norm) {
        const float inv_kn = rsqrt(simd_sum(k_sq_lane) + l2_eps);
        for (uint32_t c = 0u; c < num_chunks; ++c) {
          k_reg[c] *= inv_kn;
        }
      }

      float v_hat_lane = 0.0f;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        v_hat_lane = fma(s_reg[c], k_reg[c], v_hat_lane);
      }
      const float v_hat = simd_sum(v_hat_lane);
      const float v_target =
          nc_load16(v_buf, v_tok_head + uint64_t(h) * uint64_t(desc.Dv) + uint64_t(dv), is_bf16);
      const float bet = beta_buf[bet_tok_head + uint64_t(h)];
      const float delta = bet * (v_target - v_hat);

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        s_reg[c] = fma(delta, k_reg[c], s_reg[c]);
      }
    }

    // 3. Read output with L2-normalized scaled q strictly AFTER final Householder update.
    const uint64_t q_off =
        q_batch_off + (uint64_t(t) * uint64_t(desc.Hk) + uint64_t(hk)) * uint64_t(desc.Dk);
    float q_reg[kGdpMaxRegChunks];
    float q_sq_lane = 0.0f;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      const float qv = (d < desc.Dk) ? nc_load16(q_buf, q_off + uint64_t(d), is_bf16) : 0.0f;
      q_reg[c] = qv;
      q_sq_lane = fma(qv, qv, q_sq_lane);
    }
    const float q_factor = do_l2norm ? (rsqrt(simd_sum(q_sq_lane) + l2_eps) * q_scale) : q_scale;

    float y_lane = 0.0f;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      y_lane = fma(s_reg[c], q_reg[c], y_lane);
    }
    const float y_val = simd_sum(y_lane) * q_factor;
    if (lane == 0u) {
      y_out[y_batch_off + (uint64_t(t) * uint64_t(desc.Hv) + uint64_t(hv)) * uint64_t(desc.Dv) +
            uint64_t(dv)] = y_val;
    }

    // 4. Optional per-token state snapshot for O(1) speculative rollback.
    if (save_snaps) {
      const uint64_t snap_t_off =
          snap_batch_off + uint64_t(t + 1u) * s_head_stride + s_local_off;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = c * 32u + lane;
        if (d < desc.Dk) {
          state_snapshots[snap_t_off + uint64_t(d)] = s_reg[c];
        }
      }
    }
  }

  // Write final recurrent state S_out once.
  for (uint32_t c = 0u; c < num_chunks; ++c) {
    const uint32_t d = c * 32u + lane;
    if (d < desc.Dk) {
      s_out[s_row_off + uint64_t(d)] = s_reg[c];
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 3b: The recurrence for prompts (T >= 32, 128 key channels, three updates a token).
//
// The three updates and the read of one token depend on the state S only through S k_0, S k_1,
// S k_2 and S q. Knowing the products of the keys with each other, all four come from one pass
// over a state row, and the row is written once. The products are the same for every row of a
// head, so a first launch computes them. Same recurrence as Impl 3 in FP32, other rounding order.
// ---------------------------------------------------------------------------
struct GdpTokenKeys {
  float4 unit;   // 1 / |k_0|, 1 / |k_1|, 1 / |k_2|, q scale / |q|
  float4 cross;  // k_0 k_1, k_0 k_2, k_1 k_2, decay
  float4 read;   // q k_0, q k_1, q k_2
  float4 beta;   // beta_0, beta_1, beta_2
};

constant constexpr uint kRecurrenceRows = 4u;  // state rows in a SIMD group's registers

// The lane's four of 128 channels.
template <bool BF>
inline float4 nc_load4(const device ushort* row, uint lane) {
  const ushort4 raw = reinterpret_cast<const device ushort4*>(row)[lane];
  return BF ? as_type<float4>(uint4(raw) << 16) : float4(as_type<half4>(raw));
}

// Grid: B x T x heads SIMD groups.
template <bool BF, typename PtrDecay, typename PtrBeta>
inline void gdp_token_keys_impl(
    const device ushort* q, const device ushort* k, PtrDecay decay, PtrBeta beta,
    device GdpTokenKeys* out, float l2_eps, float q_scale, uint unit, uint lane) {
  const device ushort* key = k + unit * 384u;
  const float4 k0 = nc_load4<BF>(key, lane), k1 = nc_load4<BF>(key + 128u, lane), k2 = nc_load4<BF>(key + 256u, lane);
  const float4 qv = nc_load4<BF>(q + unit * 128u, lane);
  const float4 own = simd_sum(float4(dot(k0, k0), dot(k1, k1), dot(k2, k2), dot(qv, qv)));
  const float3 cross = simd_sum(float3(dot(k0, k1), dot(k0, k2), dot(k1, k2)));
  const float3 read = simd_sum(float3(dot(qv, k0), dot(qv, k1), dot(qv, k2)));
  if (lane != 0u) return;
  out[unit].unit = rsqrt(own + l2_eps) * float4(1.f, 1.f, 1.f, q_scale);
  out[unit].cross = float4(cross, decay[unit]);
  out[unit].read = float4(read, 0.f);
  out[unit].beta = float4(beta[unit * 3u], beta[unit * 3u + 1u], beta[unit * 3u + 2u], 0.f);
}

// What one token brings to `Rows` state rows, the lane's part of it.
template <bool BF, uint Rows>
struct NcToken {
  float4 k0, k1, k2, qv, unit, cross, read, beta;
  float3 value[Rows];

  inline void load(const device ushort* key, const device ushort* query, const device ushort* values,
                   const device GdpTokenKeys& keys, uint Dv, uint lane) {
    k0 = nc_load4<BF>(key, lane);
    k1 = nc_load4<BF>(key + 128u, lane);
    k2 = nc_load4<BF>(key + 256u, lane);
    qv = nc_load4<BF>(query, lane);
    unit = keys.unit;
    cross = keys.cross;
    read = keys.read;
    beta = keys.beta;
    #pragma unroll
    for (uint r = 0; r < Rows; ++r)
      value[r] = float3(nc_load16(values, r, BF), nc_load16(values, Dv + r, BF), nc_load16(values, 2u * Dv + r, BF));
  }
};

// Every token waits for the state of the one before, and its own numbers come from memory: they are
// asked for one token ahead, so the wait for them passes while the token before is worked out.
// Grid: B x heads by ceil(Dv / (4 kRecurrenceRows)), 128 threads.
template <bool BF, uint Dv>
inline void gdp_recurrence_impl(
    const device float* s_in, const device ushort* q, const device ushort* k, const device ushort* v,
    const device GdpTokenKeys* keys, device float* y, device float* s_out,
    uint heads, uint tokens, uint2 tgid, uint sg, uint lane) {
  constexpr uint Rows = kRecurrenceRows;
  const uint row = (tgid.y * 4u + sg) * Rows;
  if (row >= Dv) return;
  const uint first = (tgid.x / heads) * tokens * heads + tgid.x % heads;
  const device float4* from = reinterpret_cast<const device float4*>(s_in) + (tgid.x * Dv + row) * 32u;
  float4 s[Rows];
  #pragma unroll
  for (uint r = 0; r < Rows; ++r) s[r] = from[r * 32u + lane];
  NcToken<BF, Rows> now, next;
  next.load(k + first * 384u, q + first * 128u, v + first * (3u * Dv) + row, keys[first], Dv, lane);
  #pragma clang loop unroll(disable)
  for (uint t = 0; t < tokens; ++t) {
    now = next;
    const uint unit = first + t * heads, ahead = first + min(t + 1u, tokens - 1u) * heads;
    next.load(k + ahead * 384u, q + ahead * 128u, v + ahead * (3u * Dv) + row, keys[ahead], Dv, lane);
    const float4 one = now.unit, cross = now.cross, read = now.read;
    const float3 gain = one.xyz * now.beta.xyz;
    const float a = cross.w;
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
      const float4 p = a * simd_sum(float4(dot(s[r], now.k0), dot(s[r], now.k1), dot(s[r], now.k2), dot(s[r], now.qv)));
      const float w0 = gain.x * (now.value[r].x - one.x * p.x);
      const float w1 = gain.y * (now.value[r].y - one.y * fma(w0, cross.x, p.y));
      const float w2 = gain.z * (now.value[r].z - one.z * fma(w1, cross.z, fma(w0, cross.y, p.z)));
      if (lane == 0u) y[unit * Dv + row + r] = one.w * fma(w2, read.z, fma(w1, read.y, fma(w0, read.x, p.w)));
      s[r] = fma(w2, now.k2, fma(w1, now.k1, fma(w0, now.k0, a * s[r])));
    }
  }
  device float4* to = reinterpret_cast<device float4*>(s_out) + (tgid.x * Dv + row) * 32u;
  #pragma unroll
  for (uint r = 0; r < Rows; ++r) to[r * 32u + lane] = s[r];
}

// ---------------------------------------------------------------------------
// Impl 4: Single-Launch O(1) Householder State + Contiguous Conv State Rollback
// Grid: ceil((ceil(s_elem_count/4) + ceil(conv_elems/4)) / 128) x B x 1, TG: 128 threads.
// ---------------------------------------------------------------------------
template <typename PtrSnap, typename PtrHist, typename PtrNAcc>
inline void gdp_rollback_o1_impl(
    PtrSnap state_snapshots,
    PtrHist conv_history,
    PtrNAcc n_accepted_buf,
    device float* s_out,
    device uint16_t* conv_out,
    thread const GdpRollbackDesc& desc,
    uint2 gid) {
  const uint32_t b = gid.y;
  if (b >= desc.B) {
    return;
  }
  const int32_t raw_acc = n_accepted_buf[b];
  const uint32_t n_acc =
      (raw_acc < 0) ? 0u : min(uint32_t(raw_acc), desc.T_snap);

  const uint32_t s_vec4_count = (desc.s_elem_count + 3u) >> 2;
  const uint32_t work_idx = gid.x;
  if (work_idx < s_vec4_count) {
    const uint64_t s_slot_stride = uint64_t(desc.s_elem_count);
    const uint64_t snap_base =
        (uint64_t(b) * uint64_t(desc.T_snap + 1u) + uint64_t(n_acc)) * s_slot_stride;
    const uint64_t dst_base = uint64_t(b) * s_slot_stride;
    const uint32_t elem_base = work_idx * 4u;
    if (elem_base + 4u <= desc.s_elem_count) {
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        s_out[dst_base + uint64_t(elem_base + i)] =
            state_snapshots[snap_base + uint64_t(elem_base + i)];
      }
    } else {
      for (uint32_t i = 0u; i < 4u && (elem_base + i) < desc.s_elem_count; ++i) {
        s_out[dst_base + uint64_t(elem_base + i)] =
            state_snapshots[snap_base + uint64_t(elem_base + i)];
      }
    }
    return;
  }

  if (desc.has_conv == 0u || desc.conv_state_len == 0u || desc.conv_channels == 0u) {
    return;
  }
  // Each remaining thread copies 4 contiguous uint16_t channels of conv_state.
  const uint32_t conv_elem_base = (work_idx - s_vec4_count) * 4u;
  const uint32_t total_conv_elems = desc.conv_state_len * desc.conv_channels;
  if (conv_elem_base >= total_conv_elems) {
    return;
  }
  const uint64_t hist_batch_off =
      uint64_t(b) * uint64_t(desc.T_snap + desc.conv_state_len) * uint64_t(desc.conv_channels);
  const uint64_t dst_batch_off = uint64_t(b) * uint64_t(total_conv_elems);

  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t flat = conv_elem_base + i;
    if (flat < total_conv_elems) {
      const uint32_t tap = flat / desc.conv_channels;
      const uint32_t ch = flat - tap * desc.conv_channels;
      const uint64_t src_idx =
          hist_batch_off + uint64_t(n_acc + tap) * uint64_t(desc.conv_channels) + uint64_t(ch);
      conv_out[dst_batch_off + uint64_t(flat)] = conv_history[src_idx];
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 5: Fused Mamba2 Output Gate (SiLU) THEN Grouped RMSNorm (per head Dv=64)
// Grid: ceil((B * T * Hv) / 4) x 1 x 1, TG: 128 threads (4 simdgroups = 4 heads).
// ---------------------------------------------------------------------------
template <typename PtrY, typename PtrG, typename PtrW>
inline void gdp_gated_norm_impl(
    PtrY y_in,
    PtrG gate_in,
    PtrW norm_weight,
    device uint16_t* out,
    thread const GdpGatedNormDesc& desc,
    uint tgid_x,
    uint sg,
    uint lane,
    const device int8_t* signs = nullptr) {
  const uint32_t group_idx = tgid_x * 4u + sg;
  const uint32_t total_groups = desc.B * desc.T * desc.Hv;
  if (group_idx >= total_groups || desc.Hv == 0u || desc.Dv == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float eps = as_type<float>(desc.eps_bits);
  const uint32_t bt = group_idx / desc.Hv;
  const uint32_t hv = group_idx - bt * desc.Hv;

  const uint64_t y_base = uint64_t(group_idx) * uint64_t(desc.Dv);
  const uint64_t g_base = uint64_t(bt) * uint64_t(desc.gate_stride_t) +
                          uint64_t(desc.gate_offset) + uint64_t(hv) * uint64_t(desc.Dv);
  const uint64_t w_base = uint64_t(hv) * uint64_t(desc.Dv);

  // Fast register path for Dv <= 256 (Nano Dv = 64 -> 2 elems/lane).
  float gated[8];
  float sq_lane = 0.0f;
  const uint32_t chunks = (desc.Dv + 31u) >> 5;
  if (chunks <= 8u) {
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      float gv = 0.0f;
      if (d < desc.Dv) {
        const float yv = y_in[y_base + uint64_t(d)];
        const float gate_v = nc_load16(gate_in, g_base + uint64_t(d), is_bf16);
        gv = yv * nc_silu(gate_v);
        sq_lane = fma(gv, gv, sq_lane);
      }
      gated[c] = gv;
    }
    const float inv_rms = rsqrt(simd_sum(sq_lane) / float(desc.Dv) + eps);
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      if (d < desc.Dv) {
        const float gamma = nc_load16(norm_weight, w_base + uint64_t(d), is_bf16);
        float value = gated[c] * inv_rms * gamma;
        // Each 64-channel Nano head consists of two independent H32 blocks.
        // Keep the original norm rounding boundary before the butterflies.
        if (signs) {
          const float sign = float(signs[d]);
          value = nc_round_io(value, is_bf16) * sign;
          #pragma unroll
          for (uint bit = 1; bit < 32; bit <<= 1) {
            const float other = simd_shuffle_xor(value, bit);
            value = (lane & bit) ? other - value : value + other;
          }
          value = value * 0.17677669529663687f * sign;
        }
        nc_store16(out, y_base + uint64_t(d), value, is_bf16);
      }
    }
    return;
  }

  // General fallback for Dv > 256.
  for (uint32_t d = lane; d < desc.Dv; d += 32u) {
    const float yv = y_in[y_base + uint64_t(d)];
    const float gate_v = nc_load16(gate_in, g_base + uint64_t(d), is_bf16);
    const float gv = yv * nc_silu(gate_v);
    sq_lane = fma(gv, gv, sq_lane);
  }
  const float inv_rms = rsqrt(simd_sum(sq_lane) / float(desc.Dv) + eps);
  for (uint32_t d = lane; d < desc.Dv; d += 32u) {
    const float yv = y_in[y_base + uint64_t(d)];
    const float gate_v = nc_load16(gate_in, g_base + uint64_t(d), is_bf16);
    const float gamma = nc_load16(norm_weight, w_base + uint64_t(d), is_bf16);
    nc_store16(out, y_base + uint64_t(d), yv * nc_silu(gate_v) * inv_rms * gamma, is_bf16);
  }
}

// Nano decode/verify. One threadgroup per (batch, head), 16 SIMD groups
// with four value rows each. Only the convolution inputs and FP32 states
// cross the dispatch boundary for rollback. Scratch is private to the head.
struct GdpVerifyRow {
  float qkv[704];  // Q[128], K[3,128], V[3,64]
  float y[64];
  float4 gates;    // decay, beta[3]
  float q_scale;
};

// Inline the MLX template flags so decode drops every history/snapshot store.
template <typename PtrX, typename PtrG, typename PtrA, typename PtrDt,
          typename PtrW, typename PtrSt, typename PtrN, typename PtrP>
__attribute__((always_inline)) inline void gdp_verify_impl(
    PtrX proj, PtrG gates, PtrA a_log, PtrDt dt_bias, PtrW weights,
    PtrSt conv_in, PtrN norm, const device float* s_in, PtrP params,
    device uint16_t* out, device uint16_t* conv_out, device float* s_out,
    device uint16_t* history, device float* snapshots,
    threadgroup GdpVerifyRow* rows, bool bf16, bool capture,
    uint2 group, uint sg, uint lane, const device int8_t* signs = nullptr) {
  constexpr uint heads = 24, channels = heads * 704, state_size = heads * 64 * 128;
  const uint h = group.x, b = group.y, tid = sg * 32 + lane;
  const uint steps = params[0], stride = params[1], gate_stride = params[2];
  const uint decay_offset = params[3], eps_bits = params[4];
  const float l2_eps = as_type<float>(params[5]);

  // Stream each channel through a three-sample window. Keep raw bits for
  // the cache and round SiLU exactly where the split kernels store Q/K/V.
  for (uint i = tid; i < 704; i += 512) {
    const uint c = i < 128 ? h * 128 + i :
                   i < 512 ? heads * 128 + h * 384 + i - 128 :
                             heads * 512 + h * 192 + i - 512;
    const uint st = b * 3 * channels + c;
    const uint hist = b * (steps + 3) * channels + c;
    ushort3 window;
    float4 w;
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
      window[j] = conv_in[st + j * channels];
      if (capture) history[hist + j * channels] = window[j];
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) w[j] = nc_load16(weights, c * 4 + j, bf16);
    for (uint t = 0; t < steps; ++t) {
      const ushort x = proj[(b * steps + t) * stride + c];
      if (capture) history[hist + (t + 3) * channels] = x;
      const ushort4 taps(window, x);
      float acc = 0.0f;
      #pragma unroll
      for (uint j = 0; j < 4; ++j) acc = fma(nc_decode16(taps[j], bf16), w[j], acc);
      rows[t].qkv[i] = nc_round_io(nc_silu(acc), bf16);
      window = taps.yzw;
    }
    #pragma unroll
    for (uint j = 0; j < 3; ++j) conv_out[st + j * channels] = window[j];
  }
  if (tid < steps) {
    const uint base = (b * steps + tid) * gate_stride + decay_offset;
    const bool gate_bf16 = params[8] != 0;
    const float x = nc_load16(gates, base + h, gate_bf16) + dt_bias[h];
    float4 g;
    g.x = nc_decay(x, a_log[h], params[6], params[7]);
    #pragma unroll
    for (uint j = 0; j < 3; ++j)
      g[j + 1] = nc_sigmoid(nc_load16(gates, base + heads + 3 * h + j, gate_bf16));
    rows[tid].gates = g;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each Q/K norm is shared by all 64 rows. Preserve the original FP32
  // reduction order (lane + 32*j) and apply Q's scale only after its dot.
  for (uint i = sg; i < steps * 4; i += 16) {
    threadgroup float* x = rows[i / 4].qkv + (i % 4) * 128 + lane;
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) sq = fma(x[j * 32], x[j * 32], sq);
    const float inv = rsqrt(simd_sum(sq) + l2_eps);
    if (i % 4 == 0) {
      if (lane == 0) rows[i / 4].q_scale = inv * kInvSqrt128;
    } else {
      #pragma unroll
      for (uint j = 0; j < 4; ++j) x[j * 32] *= inv;
    }
  }

  const uint dv = 4 * sg;
  const uint offset = (h * 64 + dv) * 128 + lane;
  const uint state = b * state_size + offset;
  const uint snap = b * (steps + 1) * state_size + offset;
  float4 s[4];  // four K stripes, each a vector of independent value rows
  #pragma unroll
  for (uint j = 0; j < 4; ++j) {
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
      const uint d = r * 128 + j * 32;
      s[j][r] = s_in[state + d];
      if (capture) snapshots[snap + d] = s[j][r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < steps; ++t) {
    const float4 g = rows[t].gates;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) s[j] *= g.x;
    #pragma unroll
    for (uint u = 0; u < 3; ++u) {
      threadgroup const float* k = rows[t].qkv + (u + 1) * 128 + lane;
      threadgroup const float* v = rows[t].qkv + 512 + u * 64 + dv;
      float4 pred = 0.0f;
      #pragma unroll
      for (uint j = 0; j < 4; ++j) pred = fma(s[j], k[j * 32], pred);
      const float4 delta = g[u + 1] * (float4(v[0], v[1], v[2], v[3]) - simd_sum(pred));
      #pragma unroll
      for (uint j = 0; j < 4; ++j) s[j] = fma(delta, k[j * 32], s[j]);
    }
    float4 y = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) y = fma(s[j], rows[t].qkv[j * 32 + lane], y);
    y = simd_sum(y) * rows[t].q_scale;
    if (lane == 0) {
      #pragma unroll
      for (uint r = 0; r < 4; ++r) rows[t].y[dv + r] = y[r];
    }
    if (capture) {
      #pragma unroll
      for (uint j = 0; j < 4; ++j)
        for (uint r = 0; r < 4; ++r)
          snapshots[snap + (t + 1) * state_size + r * 128 + j * 32] = s[j][r];
    }
  }
  // Keep the committed state independent of the transient rollback buffers.
  #pragma unroll
  for (uint j = 0; j < 4; ++j)
    for (uint r = 0; r < 4; ++r) s_out[state + r * 128 + j * 32] = s[j][r];

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < steps) {
    const uint bt = b * steps + sg;
    const GdpGatedNormDesc desc = {1, 1, 1, 64, eps_bits, uint(bf16), 0, 0};
    gdp_gated_norm_impl(rows[sg].y, proj + bt * stride + channels + h * 64,
                        norm + h * 64, out + (bt * heads + h) * 64, desc, 0, 0, lane,
                        signs ? signs + h * 64 : nullptr);
  }
}

// ---------------------------------------------------------------------------
// Impl 6a: Single-Pass Register-Cached 3-Stream Wide Residual Read (+ RMSNorm)
// factors[s] = sigmoid(read_logit[s]) (independent sigmoids, NOT softmax!)
// Grid: N x 1 x 1, TG: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrLogit, typename PtrNW>
inline void wide_residual_read_norm_impl(
    threadgroup float* tg_sg_sum,
    PtrX x_streams,
    PtrLogit read_logit,
    PtrNW norm_weight,
    device uint16_t* out,
    thread const WideResidualReadDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t row = tgid_x;
  if (row >= desc.N || desc.S == 0u || desc.H == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool apply_norm = (desc.flags & 1u) != 0u;
  const bool round_factors = (desc.flags & 2u) != 0u;
  const float eps = as_type<float>(desc.eps_bits);
  const uint32_t S = min(desc.S, kWideMaxStreams);

  float f_reg[kWideMaxStreams];
  for (uint32_t s = 0u; s < S; ++s) {
    float f = nc_sigmoid(float(read_logit[s]));
    f_reg[s] = round_factors ? nc_round_io(f, is_bf16) : f;
  }

  const uint64_t row_stream_base = uint64_t(row) * uint64_t(desc.S) * uint64_t(desc.H);
  const uint64_t out_row_base = uint64_t(row) * uint64_t(desc.H);

  if (!apply_norm) {
    for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
      float acc = 0.0f;
      for (uint32_t s = 0u; s < S; ++s) {
        acc = fma(f_reg[s],
                  nc_load16(x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16),
                  acc);
      }
      nc_store16(out, out_row_base + uint64_t(d), acc, is_bf16);
    }
    return;
  }

  const uint32_t slots = (desc.H + kWidePreThreads - 1u) / kWidePreThreads;
  if (slots <= kWideRegSlots) {
    float h_reg[kWideRegSlots];
    float sq_local = 0.0f;
    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      float acc = 0.0f;
      if (d < desc.H) {
        for (uint32_t s = 0u; s < S; ++s) {
          acc = fma(f_reg[s],
                    nc_load16(x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16),
                    acc);
        }
        acc = nc_round_io(acc, is_bf16);
        sq_local = fma(acc, acc, sq_local);
      }
      h_reg[slot] = acc;
    }

    const float sg_sq = simd_sum(sq_local);
    if (lane == 0u) {
      tg_sg_sum[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float v = (lane < kWidePreNumSGs) ? tg_sg_sum[lane] : 0.0f;
      const float tot = simd_sum(v);
      if (lane == 0u) {
        tg_sg_sum[0] = rsqrt(tot / float(desc.H) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sg_sum[0];

    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      if (d < desc.H) {
        const float gamma = nc_load16(norm_weight, uint64_t(d), is_bf16);
        nc_store16(out, out_row_base + uint64_t(d), h_reg[slot] * inv_rms * gamma, is_bf16);
      }
    }
    return;
  }

  // Two-pass fallback for H > 8,192.
  float sq_local = 0.0f;
  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      acc = fma(f_reg[s],
                nc_load16(x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16),
                acc);
    }
    acc = nc_round_io(acc, is_bf16);
    sq_local = fma(acc, acc, sq_local);
  }
  const float sg_sq = simd_sum(sq_local);
  if (lane == 0u) {
    tg_sg_sum[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float v = (lane < kWidePreNumSGs) ? tg_sg_sum[lane] : 0.0f;
    const float tot = simd_sum(v);
    if (lane == 0u) {
      tg_sg_sum[0] = rsqrt(tot / float(desc.H) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = tg_sg_sum[0];

  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      acc = fma(f_reg[s],
                nc_load16(x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16),
                acc);
    }
    acc = nc_round_io(acc, is_bf16);
    const float gamma = nc_load16(norm_weight, uint64_t(d), is_bf16);
    nc_store16(out, out_row_base + uint64_t(d), acc * inv_rms * gamma, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 6b: Single-Pass Dual Wide Residual Read + Dual RMSNorm (Shortcut MoE)
// Reads the 3 streams ONCE from DRAM to produce both FFN input u and shortcut x.
// Grid: N x 1 x 1, TG: 256 threads.
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrLA, typename PtrLB, typename PtrNWA, typename PtrNWB>
inline void wide_residual_read2_norm_impl(
    threadgroup float* tg_sg_a,
    threadgroup float* tg_sg_b,
    PtrX x_streams,
    PtrLA read_logit_a,
    PtrLB read_logit_b,
    PtrNWA norm_weight_a,
    PtrNWB norm_weight_b,
    device uint16_t* out_a,
    device uint16_t* out_b,
    thread const WideResidualReadDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t row = tgid_x;
  if (row >= desc.N || desc.S == 0u || desc.H == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool round_factors = (desc.flags & 2u) != 0u;
  const float eps = as_type<float>(desc.eps_bits);
  const uint32_t S = min(desc.S, kWideMaxStreams);

  float fa[kWideMaxStreams];
  float fb[kWideMaxStreams];
  for (uint32_t s = 0u; s < S; ++s) {
    const float va = nc_sigmoid(float(read_logit_a[s]));
    const float vb = nc_sigmoid(float(read_logit_b[s]));
    fa[s] = round_factors ? nc_round_io(va, is_bf16) : va;
    fb[s] = round_factors ? nc_round_io(vb, is_bf16) : vb;
  }

  const uint64_t row_stream_base = uint64_t(row) * uint64_t(desc.S) * uint64_t(desc.H);
  const uint64_t out_row_base = uint64_t(row) * uint64_t(desc.H);
  const uint32_t slots = (desc.H + kWidePreThreads - 1u) / kWidePreThreads;

  if (slots <= 16u) {
    float ha[16];
    float hb[16];
    float sq_a = 0.0f;
    float sq_b = 0.0f;
    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      if (d < desc.H) {
        for (uint32_t s = 0u; s < S; ++s) {
          const float xv = nc_load16(
              x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16);
          acc_a = fma(fa[s], xv, acc_a);
          acc_b = fma(fb[s], xv, acc_b);
        }
        acc_a = nc_round_io(acc_a, is_bf16);
        acc_b = nc_round_io(acc_b, is_bf16);
        sq_a = fma(acc_a, acc_a, sq_a);
        sq_b = fma(acc_b, acc_b, sq_b);
      }
      ha[slot] = acc_a;
      hb[slot] = acc_b;
    }
    const float sg_a = simd_sum(sq_a);
    const float sg_b = simd_sum(sq_b);
    if (lane == 0u) {
      tg_sg_a[sg] = sg_a;
      tg_sg_b[sg] = sg_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot_a = simd_sum((lane < kWidePreNumSGs) ? tg_sg_a[lane] : 0.0f);
      const float tot_b = simd_sum((lane < kWidePreNumSGs) ? tg_sg_b[lane] : 0.0f);
      if (lane == 0u) {
        tg_sg_a[0] = rsqrt(tot_a / float(desc.H) + eps);
        tg_sg_b[0] = rsqrt(tot_b / float(desc.H) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = tg_sg_a[0];
    const float inv_b = tg_sg_b[0];
    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      if (d < desc.H) {
        const float ga = nc_load16(norm_weight_a, uint64_t(d), is_bf16);
        const float gb = nc_load16(norm_weight_b, uint64_t(d), is_bf16);
        nc_store16(out_a, out_row_base + uint64_t(d), ha[slot] * inv_a * ga, is_bf16);
        nc_store16(out_b, out_row_base + uint64_t(d), hb[slot] * inv_b * gb, is_bf16);
      }
    }
    return;
  }

  // Fallback for H > 4,096.
  float sq_a = 0.0f;
  float sq_b = 0.0f;
  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      const float xv = nc_load16(
          x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16);
      acc_a = fma(fa[s], xv, acc_a);
      acc_b = fma(fb[s], xv, acc_b);
    }
    acc_a = nc_round_io(acc_a, is_bf16);
    acc_b = nc_round_io(acc_b, is_bf16);
    sq_a = fma(acc_a, acc_a, sq_a);
    sq_b = fma(acc_b, acc_b, sq_b);
  }
  const float sg_a = simd_sum(sq_a);
  const float sg_b = simd_sum(sq_b);
  if (lane == 0u) {
    tg_sg_a[sg] = sg_a;
    tg_sg_b[sg] = sg_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot_a = simd_sum((lane < kWidePreNumSGs) ? tg_sg_a[lane] : 0.0f);
    const float tot_b = simd_sum((lane < kWidePreNumSGs) ? tg_sg_b[lane] : 0.0f);
    if (lane == 0u) {
      tg_sg_a[0] = rsqrt(tot_a / float(desc.H) + eps);
      tg_sg_b[0] = rsqrt(tot_b / float(desc.H) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_a = tg_sg_a[0];
  const float inv_b = tg_sg_b[0];
  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      const float xv = nc_load16(
          x_streams, row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d), is_bf16);
      acc_a = fma(fa[s], xv, acc_a);
      acc_b = fma(fb[s], xv, acc_b);
    }
    acc_a = nc_round_io(acc_a, is_bf16);
    acc_b = nc_round_io(acc_b, is_bf16);
    const float ga = nc_load16(norm_weight_a, uint64_t(d), is_bf16);
    const float gb = nc_load16(norm_weight_b, uint64_t(d), is_bf16);
    nc_store16(out_a, out_row_base + uint64_t(d), acc_a * inv_a * ga, is_bf16);
    nc_store16(out_b, out_row_base + uint64_t(d), acc_b * inv_b * gb, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 7a: Fused 3-Stream Wide Residual Write
//   write[s]     = 2 * sigmoid(write_logit[s])
//   retention[s] = 1 - max_forget * sigmoid(-retention_logit[s])
//   out[n, s, d] = retention[s] * in[n, s, d] + write[s] * (update[n, d] + extra[n, d])
// Grid: ceil(H / 64) x N x 1, TG: 64 threads (48 TGs/row at H=3072 -> saturates M5 Max at N=1!).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrU, typename PtrE, typename PtrWL, typename PtrRL>
inline void wide_residual_write_impl(
    PtrX x_streams,
    PtrU update,
    PtrE extra_update,
    PtrWL write_logit,
    PtrRL retention_logit,
    device uint16_t* x_out,
    thread const WideResidualWriteDesc& desc,
    uint2 gid) {
  const uint32_t d = gid.x;
  const uint32_t row = gid.y;
  if (d >= desc.H || row >= desc.N || desc.S == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool has_extra = (desc.flags & 1u) != 0u;
  const bool round_w = (desc.flags & 2u) != 0u;
  const float max_forget = as_type<float>(desc.max_forget_bits);

  const uint64_t u_idx = uint64_t(row) * uint64_t(desc.H) + uint64_t(d);
  float u_val = nc_load16(update, u_idx, is_bf16);
  if (has_extra) {
    u_val += nc_load16(extra_update, u_idx, is_bf16);
  }
  const uint64_t row_stream_base = uint64_t(row) * uint64_t(desc.S) * uint64_t(desc.H);
  for (uint32_t s = 0u; s < desc.S; ++s) {
    float w = 2.0f * nc_sigmoid(float(write_logit[s]));
    float r = 1.0f - max_forget * nc_sigmoid(-float(retention_logit[s]));
    if (round_w) {
      w = nc_round_io(w, is_bf16);
      r = nc_round_io(r, is_bf16);
    }
    const uint64_t idx = row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d);
    const float xv = nc_load16(x_streams, idx, is_bf16);
    nc_store16(x_out, idx, fma(w, u_val, r * xv), is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 7b: Fused Wide Residual Write + Next Sublayer Read + RMSNorm (1 Pass!)
// Eliminates re-reading the 3 streams from DRAM between consecutive sublayers.
// Grid: N x 1 x 1, TG: 256 threads.
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrU, typename PtrE,
          typename PtrWL, typename PtrRL, typename PtrNextL, typename PtrNW>
inline void wide_residual_write_read_norm_impl(
    threadgroup float* tg_sg_sum,
    PtrX x_streams,
    PtrU update,
    PtrE extra_update,
    PtrWL write_logit,
    PtrRL retention_logit,
    PtrNextL next_read_logit,
    PtrNW next_norm_weight,
    device uint16_t* x_out,
    device uint16_t* next_out,
    thread const WideResidualWriteDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t row = tgid_x;
  if (row >= desc.N || desc.S == 0u || desc.H == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool has_extra = (desc.flags & 1u) != 0u;
  const bool round_w = (desc.flags & 2u) != 0u;
  const bool apply_norm = (desc.read_flags & 1u) != 0u;
  const bool round_read = (desc.read_flags & 2u) != 0u;
  const float max_forget = as_type<float>(desc.max_forget_bits);
  const float eps = as_type<float>(desc.eps_bits);
  const uint32_t S = min(desc.S, kWideMaxStreams);

  float w_reg[kWideMaxStreams];
  float r_reg[kWideMaxStreams];
  float f_reg[kWideMaxStreams];
  for (uint32_t s = 0u; s < S; ++s) {
    float w = 2.0f * nc_sigmoid(float(write_logit[s]));
    float r = 1.0f - max_forget * nc_sigmoid(-float(retention_logit[s]));
    float f = nc_sigmoid(float(next_read_logit[s]));
    w_reg[s] = round_w ? nc_round_io(w, is_bf16) : w;
    r_reg[s] = round_w ? nc_round_io(r, is_bf16) : r;
    f_reg[s] = round_read ? nc_round_io(f, is_bf16) : f;
  }

  const uint64_t row_stream_base = uint64_t(row) * uint64_t(desc.S) * uint64_t(desc.H);
  const uint64_t row_base = uint64_t(row) * uint64_t(desc.H);
  const uint32_t slots = (desc.H + kWidePreThreads - 1u) / kWidePreThreads;

  if (slots <= kWideRegSlots) {
    float h_reg[kWideRegSlots];
    float sq_local = 0.0f;
    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      float h_acc = 0.0f;
      if (d < desc.H) {
        float u_val = nc_load16(update, row_base + uint64_t(d), is_bf16);
        if (has_extra) {
          u_val += nc_load16(extra_update, row_base + uint64_t(d), is_bf16);
        }
        for (uint32_t s = 0u; s < S; ++s) {
          const uint64_t idx = row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d);
          const float xv = nc_load16(x_streams, idx, is_bf16);
          const float updated = fma(w_reg[s], u_val, r_reg[s] * xv);
          nc_store16(x_out, idx, updated, is_bf16);
          const float stored_val = nc_round_io(updated, is_bf16);
          h_acc = fma(f_reg[s], stored_val, h_acc);
        }
        h_acc = nc_round_io(h_acc, is_bf16);
        sq_local = fma(h_acc, h_acc, sq_local);
      }
      h_reg[slot] = h_acc;
    }

    if (!apply_norm) {
      for (uint32_t slot = 0u; slot < slots; ++slot) {
        const uint32_t d = lid + slot * kWidePreThreads;
        if (d < desc.H) {
          nc_store16(next_out, row_base + uint64_t(d), h_reg[slot], is_bf16);
        }
      }
      return;
    }

    const float sg_sq = simd_sum(sq_local);
    if (lane == 0u) {
      tg_sg_sum[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot = simd_sum((lane < kWidePreNumSGs) ? tg_sg_sum[lane] : 0.0f);
      if (lane == 0u) {
        tg_sg_sum[0] = rsqrt(tot / float(desc.H) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sg_sum[0];

    for (uint32_t slot = 0u; slot < slots; ++slot) {
      const uint32_t d = lid + slot * kWidePreThreads;
      if (d < desc.H) {
        const float gamma = nc_load16(next_norm_weight, uint64_t(d), is_bf16);
        nc_store16(next_out, row_base + uint64_t(d), h_reg[slot] * inv_rms * gamma, is_bf16);
      }
    }
    return;
  }

  // Two-pass fallback for H > 8,192.
  float sq_local = 0.0f;
  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float u_val = nc_load16(update, row_base + uint64_t(d), is_bf16);
    if (has_extra) {
      u_val += nc_load16(extra_update, row_base + uint64_t(d), is_bf16);
    }
    float h_acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      const uint64_t idx = row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d);
      const float xv = nc_load16(x_streams, idx, is_bf16);
      const float updated = fma(w_reg[s], u_val, r_reg[s] * xv);
      nc_store16(x_out, idx, updated, is_bf16);
      h_acc = fma(f_reg[s], nc_round_io(updated, is_bf16), h_acc);
    }
    h_acc = nc_round_io(h_acc, is_bf16);
    sq_local = fma(h_acc, h_acc, sq_local);
  }
  if (!apply_norm) {
    for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
      float h_acc = 0.0f;
      for (uint32_t s = 0u; s < S; ++s) {
        const uint64_t idx = row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d);
        h_acc = fma(f_reg[s], nc_load16(x_out, idx, is_bf16), h_acc);
      }
      nc_store16(next_out, row_base + uint64_t(d), h_acc, is_bf16);
    }
    return;
  }
  const float sg_sq = simd_sum(sq_local);
  if (lane == 0u) {
    tg_sg_sum[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < kWidePreNumSGs) ? tg_sg_sum[lane] : 0.0f);
    if (lane == 0u) {
      tg_sg_sum[0] = rsqrt(tot / float(desc.H) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = tg_sg_sum[0];
  for (uint32_t d = lid; d < desc.H; d += kWidePreThreads) {
    float h_acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      const uint64_t idx = row_stream_base + uint64_t(s) * uint64_t(desc.H) + uint64_t(d);
      h_acc = fma(f_reg[s], nc_load16(x_out, idx, is_bf16), h_acc);
    }
    h_acc = nc_round_io(h_acc, is_bf16);
    const float gamma = nc_load16(next_norm_weight, uint64_t(d), is_bf16);
    nc_store16(next_out, row_base + uint64_t(d), h_acc * inv_rms * gamma, is_bf16);
  }
}

// Nano decode/verify: keep the 256-lane reduction order of the individual
// reads. Each lane owns 12 columns and both mixers use the exact stored bits.
// The single-input specialization drops the second mixer and its output.
template <uint Reads, bool AddShared, typename PtrX, typename PtrU, typename PtrW, typename PtrR,
          typename PtrA, typename PtrB, typename PtrNorm, typename PtrP>
__attribute__((always_inline)) inline void wide_nano_inputs_impl(
    PtrX streams, PtrU update, PtrU shared, PtrW write_logit, PtrR retention_logit,
    PtrA read_a, PtrNorm norm_a, device ushort* out_a,
    PtrB read_b, PtrNorm norm_b, device ushort* out_b,
    PtrP params, device ushort* written, threadgroup float* sums,
    bool bf16, uint row, uint tid, uint sg, uint lane) {
  constexpr uint width = 3072, slots = width / kWidePreThreads;
  const float max_forget = as_type<float>(params[0]);
  const float eps = as_type<float>(params[1]);
  float w[3], r[3], f[Reads][3];
  #pragma unroll
  for (uint s = 0; s < 3; ++s) {
    w[s] = 2.0f * nc_sigmoid(write_logit[s]);
    r[s] = 1.0f - max_forget * nc_sigmoid(-retention_logit[s]);
    #pragma unroll
    for (uint j = 0; j < Reads; ++j)
      f[j][s] = nc_round_io(nc_sigmoid(j == 0 ? read_a[s] : read_b[s]), bf16);
  }

  float mixed[Reads][slots], sq[Reads] = {};
  #pragma unroll
  for (uint i = 0; i < slots; ++i) {
    const uint d = tid + i * kWidePreThreads;
    float u = nc_load16(update, row * width + d, bf16);
    // Match the rounded sum of the routed and shared expert branches.
    if (AddShared)
      u = nc_round_io(u + nc_load16(shared, row * width + d, bf16), bf16);
    float acc[Reads] = {};
    #pragma unroll
    for (uint s = 0; s < 3; ++s) {
      const uint idx = (row * 3 + s) * width + d;
      const float v = fma(w[s], u, r[s] * nc_load16(streams, idx, bf16));
      const ushort bits = bf16 ? f32_to_bf16_bits(v) : as_type<ushort>(half(v));
      written[idx] = bits;
      const float stored = nc_decode16(bits, bf16);
      #pragma unroll
      for (uint j = 0; j < Reads; ++j) acc[j] = fma(f[j][s], stored, acc[j]);
    }
    #pragma unroll
    for (uint j = 0; j < Reads; ++j) {
      mixed[j][i] = nc_round_io(acc[j], bf16);
      sq[j] = fma(mixed[j][i], mixed[j][i], sq[j]);
    }
  }
  #pragma unroll
  for (uint j = 0; j < Reads; ++j) {
    const float partial = simd_sum(sq[j]);
    if (lane == 0) sums[j * kWidePreNumSGs + sg] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each SIMD group can finish the same eight partials without a second barrier.
  #pragma unroll
  for (uint j = 0; j < Reads; ++j) {
    const float total = simd_sum(lane < kWidePreNumSGs ? sums[j * kWidePreNumSGs + lane] : 0.0f);
    // Match the standalone runtime division, including fast-math rounding.
    const float inv = rsqrt(total / float(params[2]) + eps);
    #pragma unroll
    for (uint i = 0; i < slots; ++i) {
      const uint d = tid + i * kWidePreThreads;
      const float gamma = nc_load16(j == 0 ? norm_a : norm_b, d, bf16);
      nc_store16(j == 0 ? out_a : out_b, row * width + d, mixed[j][i] * inv * gamma, bf16);
    }
  }
}

}  // namespace nemochonk_gdp

// --- MTPLX_STANDALONE_ENTRY_POINTS ---

kernel void nemochonk_gdp_gates(
    const device uint16_t* decay_logits [[buffer(0)]],
    const device uint16_t* beta_logits [[buffer(1)]],
    const device float* a_log [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    device float* decay_out [[buffer(4)]],
    device float* beta_out [[buffer(5)]],
    constant nemochonk_gdp::GdpGatesDesc& desc [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  nemochonk_gdp::GdpGatesDesc d = desc;
  nemochonk_gdp::gdp_gates_impl(
      decay_logits, beta_logits, a_log, dt_bias, decay_out, beta_out, d, gid);
}

kernel void nemochonk_gdp_conv_silu_split(
    const device uint16_t* packed_in [[buffer(0)]],
    const device uint16_t* conv_state_in [[buffer(1)]],
    const device uint16_t* conv_weight [[buffer(2)]],
    device uint16_t* q_out [[buffer(3)]],
    device uint16_t* k_out [[buffer(4)]],
    device uint16_t* v_out [[buffer(5)]],
    device uint16_t* conv_state_out [[buffer(6)]],
    device uint16_t* conv_history [[buffer(7)]],
    constant nemochonk_gdp::GdpConvSplitDesc& desc [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]) {
  nemochonk_gdp::GdpConvSplitDesc d = desc;
  nemochonk_gdp::gdp_conv_silu_split_impl(
      packed_in, conv_state_in, conv_weight,
      q_out, k_out, v_out, conv_state_out, conv_history, d, gid);
}

kernel void nemochonk_gdp_householder_h3(
    const device float* s_in [[buffer(0)]],
    const device uint16_t* q_buf [[buffer(1)]],
    const device uint16_t* k_buf [[buffer(2)]],
    const device uint16_t* v_buf [[buffer(3)]],
    const device float* decay_buf [[buffer(4)]],
    const device float* beta_buf [[buffer(5)]],
    device float* y_out [[buffer(6)]],
    device float* s_out [[buffer(7)]],
    device float* state_snapshots [[buffer(8)]],
    constant nemochonk_gdp::GdpStepDesc& desc [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_gdp::GdpStepDesc d = desc;
  nemochonk_gdp::gdp_householder_h3_impl(
      s_in, q_buf, k_buf, v_buf, decay_buf, beta_buf,
      y_out, s_out, state_snapshots, d, tgid, sg, lane);
}

template <bool BF>
kernel void nemochonk_gdp_token_keys(
    const device ushort* q [[buffer(0)]],
    const device ushort* k [[buffer(1)]],
    const device float* decay [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    device nemochonk_gdp::GdpTokenKeys* keys [[buffer(4)]],
    constant float2& eps_scale [[buffer(5)]],
    uint unit [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_gdp::gdp_token_keys_impl<BF>(q, k, decay, beta, keys, eps_scale.x, eps_scale.y, unit, lane);
}

template <bool BF>
kernel void nemochonk_gdp_recurrence(
    const device float* s_in [[buffer(0)]],
    const device ushort* q [[buffer(1)]],
    const device ushort* k [[buffer(2)]],
    const device ushort* v [[buffer(3)]],
    const device nemochonk_gdp::GdpTokenKeys* keys [[buffer(4)]],
    device float* y [[buffer(5)]],
    device float* s_out [[buffer(6)]],
    constant uint2& heads_tokens [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_gdp::gdp_recurrence_impl<BF, 64u>(
      s_in, q, k, v, keys, y, s_out, heads_tokens.x, heads_tokens.y, tgid, sg, lane);
}
#define NC_RECURRENCE(tail, BF) \
  template [[host_name("nemochonk_gdp_token_keys_" tail)]] kernel void nemochonk_gdp_token_keys<BF>( \
      const device ushort*, const device ushort*, const device float*, const device float*, \
      device nemochonk_gdp::GdpTokenKeys*, constant float2&, uint, uint); \
  template [[host_name("nemochonk_gdp_recurrence_" tail)]] kernel void nemochonk_gdp_recurrence<BF>( \
      const device float*, const device ushort*, const device ushort*, const device ushort*, \
      const device nemochonk_gdp::GdpTokenKeys*, device float*, device float*, constant uint2&, uint2, uint, uint);
NC_RECURRENCE("bf16", true)
NC_RECURRENCE("fp16", false)
#undef NC_RECURRENCE

kernel void nemochonk_gdp_rollback_o1(
    const device float* state_snapshots [[buffer(0)]],
    const device uint16_t* conv_history [[buffer(1)]],
    const device int32_t* n_accepted_buf [[buffer(2)]],
    device float* s_out [[buffer(3)]],
    device uint16_t* conv_out [[buffer(4)]],
    constant nemochonk_gdp::GdpRollbackDesc& desc [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  nemochonk_gdp::GdpRollbackDesc d = desc;
  nemochonk_gdp::gdp_rollback_o1_impl(
      state_snapshots, conv_history, n_accepted_buf, s_out, conv_out, d, gid);
}

kernel void nemochonk_gdp_gated_norm(
    const device float* y_in [[buffer(0)]],
    const device uint16_t* gate_in [[buffer(1)]],
    const device uint16_t* norm_weight [[buffer(2)]],
    device uint16_t* out [[buffer(3)]],
    constant nemochonk_gdp::GdpGatedNormDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_gdp::GdpGatedNormDesc d = desc;
  nemochonk_gdp::gdp_gated_norm_impl(y_in, gate_in, norm_weight, out, d, tgid_x, sg, lane);
}

kernel void nemochonk_gdp_verify(
    const device uint16_t* proj [[buffer(0)]],
    const device uint16_t* gates [[buffer(1)]],
    const device float* a_log [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    const device uint16_t* weights [[buffer(4)]],
    const device uint16_t* conv_in [[buffer(5)]],
    const device uint16_t* norm [[buffer(6)]],
    const device float* s_in [[buffer(7)]],
    constant uint* params [[buffer(8)]],
    device uint16_t* out [[buffer(9)]],
    device uint16_t* conv_out [[buffer(10)]],
    device float* s_out [[buffer(11)]],
    device uint16_t* history [[buffer(12)]],
    device float* snapshots [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_gdp::GdpVerifyRow rows[6];
  nemochonk_gdp::gdp_verify_impl(
      proj, gates, a_log, dt_bias, weights, conv_in, norm, s_in, params,
      out, conv_out, s_out, history, snapshots, rows, params[9], params[10], group, sg, lane);
}

kernel void nemochonk_wide_residual_read_norm(
    const device uint16_t* x_streams [[buffer(0)]],
    const device float* read_logit [[buffer(1)]],
    const device uint16_t* norm_weight [[buffer(2)]],
    device uint16_t* out [[buffer(3)]],
    constant nemochonk_gdp::WideResidualReadDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
  nemochonk_gdp::WideResidualReadDesc d = desc;
  nemochonk_gdp::wide_residual_read_norm_impl(
      tg_sg_sum, x_streams, read_logit, norm_weight, out, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_wide_residual_read2_norm(
    const device uint16_t* x_streams [[buffer(0)]],
    const device float* read_logit_a [[buffer(1)]],
    const device float* read_logit_b [[buffer(2)]],
    const device uint16_t* norm_weight_a [[buffer(3)]],
    const device uint16_t* norm_weight_b [[buffer(4)]],
    device uint16_t* out_a [[buffer(5)]],
    device uint16_t* out_b [[buffer(6)]],
    constant nemochonk_gdp::WideResidualReadDesc& desc [[buffer(7)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_sg_a[nemochonk_gdp::kWidePreNumSGs];
  threadgroup float tg_sg_b[nemochonk_gdp::kWidePreNumSGs];
  nemochonk_gdp::WideResidualReadDesc d = desc;
  nemochonk_gdp::wide_residual_read2_norm_impl(
      tg_sg_a, tg_sg_b, x_streams, read_logit_a, read_logit_b,
      norm_weight_a, norm_weight_b, out_a, out_b, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_wide_residual_write(
    const device uint16_t* x_streams [[buffer(0)]],
    const device uint16_t* update [[buffer(1)]],
    const device uint16_t* extra_update [[buffer(2)]],
    const device float* write_logit [[buffer(3)]],
    const device float* retention_logit [[buffer(4)]],
    device uint16_t* x_out [[buffer(5)]],
    constant nemochonk_gdp::WideResidualWriteDesc& desc [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  nemochonk_gdp::WideResidualWriteDesc d = desc;
  nemochonk_gdp::wide_residual_write_impl(
      x_streams, update, extra_update, write_logit, retention_logit, x_out, d, gid);
}

kernel void nemochonk_wide_residual_write_read_norm(
    const device uint16_t* x_streams [[buffer(0)]],
    const device uint16_t* update [[buffer(1)]],
    const device uint16_t* extra_update [[buffer(2)]],
    const device float* write_logit [[buffer(3)]],
    const device float* retention_logit [[buffer(4)]],
    const device float* next_read_logit [[buffer(5)]],
    const device uint16_t* next_norm_weight [[buffer(6)]],
    device uint16_t* x_out [[buffer(7)]],
    device uint16_t* next_out [[buffer(8)]],
    constant nemochonk_gdp::WideResidualWriteDesc& desc [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
  nemochonk_gdp::WideResidualWriteDesc d = desc;
  nemochonk_gdp::wide_residual_write_read_norm_impl(
      tg_sg_sum, x_streams, update, extra_update,
      write_logit, retention_logit, next_read_logit, next_norm_weight,
      x_out, next_out, d, tgid_x, lid, sg, lane);
}
