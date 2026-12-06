"""Clean-room Metal kernels for block-drafter proposal execution.

Three fused kernels eliminate the ring-copy, boolean-mask, decomposed-SDPA,
and Python-loop convolution overhead inside ``FastBlockDrafterRuntime.propose``:

1. ``ring_gqa_attention``: single-launch GQA FlashAttention reading valid
   logical positions directly out of a circular ``StaticContextRing`` plus the
   current block's keys/values, honoring per-layer sliding windows and causal
   or bidirectional block masks with zero ring copies and zero mask buffers.
2. ``qkv_split_norm_rope``: single-launch split of a fused QKV projection into
   ``(q, k, v)`` with per-head RMSNorm on Q and K plus NeoX rotary embedding
   at runtime tensor position ``pos``.
3. ``gated_conv_causal``: single-launch causal dynamic-kernel convolution over
   a block's rows, optionally fusing the residual addition on the post-sublayer
   side.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

_RING_GQA_SRC = r"""
    // Grid: (NUM_HEADS * 256, ROW_TILES, 1), TG: (256, 1, 1) = 8 simdgroups.
    // Intra-TG Split-K (8 SGs) + 2 query rows per TG sharing K/V loads.
    // Zero ring copies, zero mask buffers, single launch, hardware exp2.
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    const uint head = threadgroup_position_in_grid.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (head >= uint(NUM_HEADS)) return;

    const uint q_row0 = tile * 2u;
    const uint q_row1 = q_row0 + 1u;
    if (q_row0 >= uint(BLOCK_SIZE)) return;
    const bool has_r1 = (q_row1 < uint(BLOCK_SIZE));

    const uint kv_head = head / uint(GQA_RATIO);
    const float scale_log2e = float(SCALE_LIT) * LOG2E;
    constexpr bool CONTIG_V = (uint(HEAD_DIM) % 32u) == 0u;

    float q0[V], q1[V];
    float acc0[V], acc1[V];
    const uint q0_base = (q_row0 * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
    const uint q1_base = (q_row1 * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < V; ++i) {
        const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
        if (d < uint(HEAD_DIM)) {
            q0[i] = float(q[q0_base + d]) * scale_log2e;
            q1[i] = has_r1 ? (float(q[q1_base + d]) * scale_log2e) : 0.0f;
        } else {
            q0[i] = 0.0f;
            q1[i] = 0.0f;
        }
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    float m0 = -1e38f;
    float l0 = 0.0f;
    float m1 = -1e38f;
    float l1 = 0.0f;

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    const int p = pos[0];
    int win_start0 = r_start;
    int win_start1 = r_start;
    if (WINDOW > 0) {
        const int w0 = (p + int(q_row0)) - int(WINDOW) + 1;
        if (w0 > win_start0) win_start0 = w0;
        const int w1 = (p + int(q_row1)) - int(WINDOW) + 1;
        if (w1 > win_start1) win_start1 = w1;
    }

    const uint ring_head_base = kv_head * uint(RING_CAP) * uint(HEAD_DIM);
    if (win_start0 < r_end) {
        const int n_ctx = r_end - win_start0;
        const int chunk = (n_ctx + int(NSG) - 1) / int(NSG);
        const int s_begin = int(sg) * chunk;
        const int s_end = min(n_ctx, s_begin + chunk);
        if (s_begin < s_end) {
            int k_pos = win_start0 + s_begin;
            int slot = k_pos % int(RING_CAP);
            if (slot < 0) slot += int(RING_CAP);
            for (int step = s_begin; step < s_end; ++step, ++k_pos) {
                const uint k_base = ring_head_base + uint(slot) * uint(HEAD_DIM);
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < V; ++i) {
                    const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                    if (d < uint(HEAD_DIM)) {
                        const float kv = float(ring_k[k_base + d]);
                        dot0 += q0[i] * kv;
                        if (has_r1) dot1 += q1[i] * kv;
                    }
                }
                const float sc0 = simd_sum(dot0);
                const float m0_new = (l0 == 0.0f) ? sc0 : max(m0, sc0);
                const float a0 = (l0 == 0.0f) ? 0.0f : metal::exp2(m0 - m0_new);
                const float b0 = metal::exp2(sc0 - m0_new);
                l0 = l0 * a0 + b0;
                m0 = m0_new;

                const bool r1_valid = has_r1 && (k_pos >= win_start1);
                float a1 = 1.0f;
                float b1 = 0.0f;
                if (r1_valid) {
                    const float sc1 = simd_sum(dot1);
                    const float m1_new = (l1 == 0.0f) ? sc1 : max(m1, sc1);
                    a1 = (l1 == 0.0f) ? 0.0f : metal::exp2(m1 - m1_new);
                    b1 = metal::exp2(sc1 - m1_new);
                    l1 = l1 * a1 + b1;
                    m1 = m1_new;
                }

                #pragma clang loop unroll(full)
                for (uint i = 0u; i < V; ++i) {
                    const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                    if (d < uint(HEAD_DIM)) {
                        const float vv = float(ring_v[k_base + d]);
                        acc0[i] = acc0[i] * a0 + b0 * vv;
                        if (r1_valid) {
                            acc1[i] = acc1[i] * a1 + b1 * vv;
                        }
                    }
                }
                ++slot;
                if (slot == int(RING_CAP)) slot = 0;
            }
        }
    }

    if (sg == 0u) {
        const uint b_limit0 = (CAUSAL != 0) ? (q_row0 + 1u) : uint(BLOCK_SIZE);
        const uint b_limit1 = has_r1 ? ((CAUSAL != 0) ? (q_row1 + 1u) : uint(BLOCK_SIZE)) : 0u;
        const uint b_max = max(b_limit0, b_limit1);
        for (uint b = 0u; b < b_max; ++b) {
            const uint b_base = (b * uint(NUM_KV_HEADS) + kv_head) * uint(HEAD_DIM);
            float dot0 = 0.0f;
            float dot1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < V; ++i) {
                const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                if (d < uint(HEAD_DIM)) {
                    const float kv = float(block_k[b_base + d]);
                    dot0 += q0[i] * kv;
                    if (has_r1) dot1 += q1[i] * kv;
                }
            }
            const bool r0_v = (b < b_limit0);
            const bool r1_v = has_r1 && (b < b_limit1);
            float a0 = 1.0f, b0 = 0.0f;
            if (r0_v) {
                const float sc0 = simd_sum(dot0);
                const float m0_new = (l0 == 0.0f) ? sc0 : max(m0, sc0);
                a0 = (l0 == 0.0f) ? 0.0f : metal::exp2(m0 - m0_new);
                b0 = metal::exp2(sc0 - m0_new);
                l0 = l0 * a0 + b0;
                m0 = m0_new;
            }
            float a1 = 1.0f, b1 = 0.0f;
            if (r1_v) {
                const float sc1 = simd_sum(dot1);
                const float m1_new = (l1 == 0.0f) ? sc1 : max(m1, sc1);
                a1 = (l1 == 0.0f) ? 0.0f : metal::exp2(m1 - m1_new);
                b1 = metal::exp2(sc1 - m1_new);
                l1 = l1 * a1 + b1;
                m1 = m1_new;
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < V; ++i) {
                const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                if (d < uint(HEAD_DIM)) {
                    const float vv = float(block_v[b_base + d]);
                    if (r0_v) acc0[i] = acc0[i] * a0 + b0 * vv;
                    if (r1_v) acc1[i] = acc1[i] * a1 + b1 * vv;
                }
            }
        }
    }

    threadgroup float tg_m[2][NSG];
    threadgroup float tg_l[2][NSG];
    threadgroup float tg_o[2][NSG][HEAD_DIM];
    if (lane == 0u) {
        tg_m[0][sg] = m0;
        tg_l[0][sg] = l0;
        tg_m[1][sg] = m1;
        tg_l[1][sg] = l1;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < V; ++i) {
        const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
        if (d < uint(HEAD_DIM)) {
            tg_o[0][sg][d] = acc0[i];
            if (has_r1) tg_o[1][sg][d] = acc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u || (sg == 1u && has_r1)) {
        const uint ri = sg;
        const uint q_row = (ri == 0u) ? q_row0 : q_row1;
        float m_all = -1e38f;
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[ri][s] > 0.0f) {
                m_all = any_valid ? max(m_all, tg_m[ri][s]) : tg_m[ri][s];
                any_valid = true;
            }
        }
        float w_s[NSG];
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[ri][s] > 0.0f) {
                w_s[s] = metal::exp2(tg_m[ri][s] - m_all);
                l_all += tg_l[ri][s] * w_s[s];
            } else {
                w_s[s] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const uint o_base = (q_row * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
            if (d < uint(HEAD_DIM)) {
                float sum_v = 0.0f;
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < NSG; ++s) {
                    if (w_s[s] != 0.0f) {
                        sum_v += tg_o[ri][s][d] * w_s[s];
                    }
                }
                out[o_base + d] = T(sum_v * inv_l);
            }
        }
    }
"""

_QKV_SPLIT_NORM_ROPE_SRC = r"""
    // Grid: ((NUM_HEADS + 2 * NUM_KV_HEADS) * 32, BLOCK_SIZE, 1), TG: (32, 1, 1).
    const uint h_idx = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint Q_DIM = uint(NUM_HEADS) * uint(HEAD_DIM);
    constexpr uint KV_DIM = uint(NUM_KV_HEADS) * uint(HEAD_DIM);
    constexpr uint TOTAL_DIM = Q_DIM + 2u * KV_DIM;
    constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    if (row >= uint(BLOCK_SIZE)) return;

    if (h_idx >= uint(NUM_HEADS) + uint(NUM_KV_HEADS)) {
        const uint vh = h_idx - uint(NUM_HEADS) - uint(NUM_KV_HEADS);
        if (vh >= uint(NUM_KV_HEADS)) return;
        const uint in_base = row * TOTAL_DIM + Q_DIM + KV_DIM + vh * uint(HEAD_DIM);
        const uint out_base = (row * uint(NUM_KV_HEADS) + vh) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = lane + i * 32u;
            if (d < uint(HEAD_DIM)) {
                v_out[out_base + d] = qkv[in_base + d];
            }
        }
        return;
    }

    const bool is_q = (h_idx < uint(NUM_HEADS));
    const uint local_h = is_q ? h_idx : (h_idx - uint(NUM_HEADS));
    const uint in_base = row * TOTAL_DIM + (is_q ? 0u : Q_DIM) + local_h * uint(HEAD_DIM);

    constexpr uint VP = (HALF_D + 31u) / 32u;
    float x0[VP];
    float x1[VP];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float a = float(qkv[in_base + p_idx]);
            const float b = float(qkv[in_base + p_idx + HALF_D]);
            x0[i] = a;
            x1[i] = b;
            ss += a * a + b * b;
        } else {
            x0[i] = 0.0f;
            x1[i] = 0.0f;
        }
    }
    const float inv_rms = metal::rsqrt(simd_sum(ss) / float(HEAD_DIM) + float(RMS_EPS_LIT));
    const float position = float(pos[0] + int(row));
    const float neg_log_base = -2.0f * metal::log(float(ROPE_BASE_LIT)) / float(HEAD_DIM);

    const uint out_base = is_q
        ? ((row * uint(NUM_HEADS) + local_h) * uint(HEAD_DIM))
        : ((row * uint(NUM_KV_HEADS) + local_h) * uint(HEAD_DIM));

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float w0 = is_q ? float(q_norm_w[p_idx]) : float(k_norm_w[p_idx]);
            const float w1 = is_q ? float(q_norm_w[p_idx + HALF_D]) : float(k_norm_w[p_idx + HALF_D]);
            const float n0 = float(T(x0[i] * inv_rms * w0));
            const float n1 = float(T(x1[i] * inv_rms * w1));
            const float theta = position * metal::exp(float(p_idx) * neg_log_base);
            float c_val;
            const float s_val = metal::sincos(theta, c_val);
            const T r0 = T(n0 * c_val - n1 * s_val);
            const T r1 = T(n1 * c_val + n0 * s_val);
            if (is_q) {
                q_out[out_base + p_idx] = r0;
                q_out[out_base + p_idx + HALF_D] = r1;
            } else {
                k_out[out_base + p_idx] = r0;
                k_out[out_base + p_idx + HALF_D] = r1;
            }
        }
    }
"""

_GATED_CONV_BODY = r"""
    // Grid: (WIDTH, ROWS, 1)
    const uint w = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (w >= uint(WIDTH) || r >= uint(ROWS)) return;

    constexpr uint GROUPS = uint(WIDTH) / uint(GROUP);
    const uint g = w / uint(GROUP);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint o = 0u; o < uint(KERNEL); ++o) {
        if (r >= o) {
            const float b_val = float(base[(uint(SIDE) * uint(KERNEL) + o) * uint(WIDTH) + w]);
            const float d_val = float(
                kernels[((r * 2u + uint(SIDE)) * uint(KERNEL) + o) * GROUPS + g]
            );
            const float xv = float(x[(r - o) * uint(WIDTH) + w]);
            acc += (b_val + d_val) * xv;
        }
    }
    const T conv_out = T(acc);
"""

_GATED_CONV_TAIL_PLAIN = r"""
    out[r * uint(WIDTH) + w] = conv_out;
"""

_GATED_CONV_TAIL_RES = r"""
    out[r * uint(WIDTH) + w] = T(float(residual[r * uint(WIDTH) + w]) + float(conv_out));
"""

_KV_SPLIT_NORM_ROPE_SRC = r"""
    // Grid: ((2 * NUM_KV_HEADS) * 32, ROWS, 1), TG: (32, 1, 1).
    // Splits fused [K | V] into ring-ordered [1, NUM_KV_HEADS, ROWS, HEAD_DIM]
    // with per-head RMSNorm + NeoX RoPE on K in one single Metal launch.
    const uint h_idx = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint KV_DIM = uint(NUM_KV_HEADS) * uint(HEAD_DIM);
    constexpr uint TOTAL_DIM = 2u * KV_DIM;
    constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    if (row >= uint(ROWS)) return;

    if (h_idx >= uint(NUM_KV_HEADS)) {
        const uint vh = h_idx - uint(NUM_KV_HEADS);
        if (vh >= uint(NUM_KV_HEADS)) return;
        const uint in_base = row * TOTAL_DIM + KV_DIM + vh * uint(HEAD_DIM);
        const uint out_base = (vh * uint(ROWS) + row) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = lane + i * 32u;
            if (d < uint(HEAD_DIM)) {
                v_out[out_base + d] = kv[in_base + d];
            }
        }
        return;
    }

    const uint kh = h_idx;
    const uint in_base = row * TOTAL_DIM + kh * uint(HEAD_DIM);
    constexpr uint VP = (HALF_D + 31u) / 32u;
    float x0[VP];
    float x1[VP];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float a = float(kv[in_base + p_idx]);
            const float b = float(kv[in_base + p_idx + HALF_D]);
            x0[i] = a;
            x1[i] = b;
            ss += a * a + b * b;
        } else {
            x0[i] = 0.0f;
            x1[i] = 0.0f;
        }
    }
    const float inv_rms = metal::rsqrt(simd_sum(ss) / float(HEAD_DIM) + float(RMS_EPS_LIT));
    const float position = float(pos[0] + int(row));
    const float neg_log_base = -2.0f * metal::log(float(ROPE_BASE_LIT)) / float(HEAD_DIM);
    const uint out_base = (kh * uint(ROWS) + row) * uint(HEAD_DIM);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float n0 = float(T(x0[i] * inv_rms * float(k_norm_w[p_idx])));
            const float n1 = float(T(x1[i] * inv_rms * float(k_norm_w[p_idx + HALF_D])));
            const float theta = position * metal::exp(float(p_idx) * neg_log_base);
            float c_val;
            const float s_val = metal::sincos(theta, c_val);
            k_out[out_base + p_idx] = T(n0 * c_val - n1 * s_val);
            k_out[out_base + p_idx + HALF_D] = T(n1 * c_val + n0 * s_val);
        }
    }
"""

_GREEDY_CHAIN_WALK_SRC = r"""
    // Grid: (32, 1, 1), TG: (32, 1, 1) -> single simdgroup walks the D-step
    // greedy transition chain in registers with exact first-index argmax tie-breaking.
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0u) {
        block_ids[0] = anchor_id[0];
    }
    int sender = 0;
    for (int r = 0; r < DRAFTS; ++r) {
        const int row_base = (r * WIDTH + sender) * WIDTH;
        float bv = -INFINITY;
        int bi = WIDTH;
        for (int w = int(lane); w < WIDTH; w += 32) {
            const float v = table[row_base + w];
            if (v > bv || (v == bv && w < bi)) {
                bv = v;
                bi = w;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi >= WIDTH) bi = 0;
        if (lane == 0u) {
            block_ids[r + 1] = candidate_ids[r * WIDTH + bi];
        }
        sender = bi;
    }
"""


_SAMPLED_CHAIN_WALK_SRC = r"""
    // Single-simdgroup sampled chain walk over [DRAFTS, WIDTH, WIDTH] float32 logits.
    // Matches Python draft_chain (temperature softmax, optional top-p nucleus,
    // exact CDF draw from uniforms[r]), returning block_ids [1, DRAFTS+1] and
    // q_probs [DRAFTS, WIDTH] so target verify runs in the exact same single CB.
    const uint lane = thread_index_in_simdgroup;
    threadgroup float s_p[64];
    threadgroup int s_ord[64];

    if (lane == 0u) {
        block_ids[0] = anchor_id[0];
    }
    const float inv_temp = sampler_params[0];
    const float top_p = sampler_params[1];
    const bool do_nucleus = (sampler_params[2] > 0.5f) && (top_p > 0.0f) && (top_p < 1.0f);

    int sender = 0;
    for (int r = 0; r < DRAFTS; ++r) {
        const int eff_sender = (INDEPENDENT != 0) ? 0 : sender;
        const int row_base = (r * WIDTH + eff_sender) * WIDTH;

        float l0 = -1e38f;
        float l1 = -1e38f;
        const int w0 = int(lane);
        const int w1 = int(lane) + 32;
        if (w0 < WIDTH) {
            const float raw = table[row_base + w0];
            if (metal::isfinite(raw)) l0 = raw;
        }
        if (w1 < WIDTH) {
            const float raw = table[row_base + w1];
            if (metal::isfinite(raw)) l1 = raw;
        }
        float max_l = simd_max(metal::max(l0, l1));

        float e0 = (w0 < WIDTH && l0 > -1e37f) ? metal::exp((l0 - max_l) * inv_temp) : 0.0f;
        float e1 = (w1 < WIDTH && l1 > -1e37f) ? metal::exp((l1 - max_l) * inv_temp) : 0.0f;
        if (!metal::isfinite(e0)) e0 = 0.0f;
        if (!metal::isfinite(e1)) e1 = 0.0f;
        const float sum_e = simd_sum(e0 + e1);
        const bool bad_sum = (!(sum_e > 0.0f) || !metal::isfinite(sum_e));
        const float inv_sum = bad_sum ? (1.0f / float(WIDTH)) : (1.0f / sum_e);

        if (w0 < WIDTH) s_p[w0] = bad_sum ? inv_sum : (e0 * inv_sum);
        if (w1 < WIDTH) s_p[w1] = bad_sum ? inv_sum : (e1 * inv_sum);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int pick = 0;
        if (lane == 0u) {
            if (do_nucleus) {
                for (int i = 0; i < WIDTH; ++i) {
                    s_ord[i] = i;
                }
                for (int i = 1; i < WIDTH; ++i) {
                    const int key_idx = s_ord[i];
                    const float key_p = s_p[key_idx];
                    int j = i - 1;
                    while (j >= 0 && (s_p[s_ord[j]] < key_p || (s_p[s_ord[j]] == key_p && s_ord[j] > key_idx))) {
                        s_ord[j + 1] = s_ord[j];
                        --j;
                    }
                    s_ord[j + 1] = key_idx;
                }
                float cum_before = 0.0f;
                float kept_sum = 0.0f;
                for (int i = 0; i < WIDTH; ++i) {
                    const int idx = s_ord[i];
                    const float pw = s_p[idx];
                    if (i == 0 || cum_before < top_p) {
                        kept_sum += pw;
                    } else {
                        s_p[idx] = 0.0f;
                    }
                    cum_before += pw;
                }
                if (kept_sum > 0.0f && metal::isfinite(kept_sum)) {
                    const float inv_k = 1.0f / kept_sum;
                    for (int i = 0; i < WIDTH; ++i) {
                        s_p[i] *= inv_k;
                    }
                }
            }
            const float u = uniforms[r];
            float cdf = 0.0f;
            int chosen = -1;
            int last_nz = 0;
            for (int w = 0; w < WIDTH; ++w) {
                const float pw = s_p[w];
                if (pw > 0.0f) {
                    last_nz = w;
                    cdf += pw;
                    if (chosen < 0 && cdf > u) {
                        chosen = w;
                    }
                }
            }
            pick = (chosen >= 0) ? chosen : last_nz;
            block_ids[r + 1] = candidate_ids[r * WIDTH + pick];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (w0 < WIDTH) q_probs[r * WIDTH + w0] = s_p[w0];
        if (w1 < WIDTH) q_probs[r * WIDTH + w1] = s_p[w1];
        sender = simd_broadcast_first(pick);
    }
"""


@lru_cache(maxsize=64)
def _ring_gqa_kernel(scale_lit: str):
    src = _RING_GQA_SRC.replace("SCALE_LIT", scale_lit)
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_ring_gqa",
        input_names=["q", "ring_k", "ring_v", "block_k", "block_v", "ring_start", "ring_end", "pos"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=64)
def _qkv_split_norm_rope_kernel(rms_eps_lit: str, rope_base_lit: str):
    src = _QKV_SPLIT_NORM_ROPE_SRC.replace("RMS_EPS_LIT", rms_eps_lit).replace(
        "ROPE_BASE_LIT", rope_base_lit
    )
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_qkv_norm_rope",
        input_names=["qkv", "q_norm_w", "k_norm_w", "pos"],
        output_names=["q_out", "k_out", "v_out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=8)
def _gated_conv_kernel(with_residual: bool):
    inputs = ["x", "base", "kernels", "residual"] if with_residual else ["x", "base", "kernels"]
    src = _GATED_CONV_BODY + (_GATED_CONV_TAIL_RES if with_residual else _GATED_CONV_TAIL_PLAIN)
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_gated_conv_res" if with_residual else "mtplx_block_draft_gated_conv",
        input_names=inputs,
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=64)
def _kv_split_norm_rope_kernel(rms_eps_lit: str, rope_base_lit: str):
    src = _KV_SPLIT_NORM_ROPE_SRC.replace("RMS_EPS_LIT", rms_eps_lit).replace(
        "ROPE_BASE_LIT", rope_base_lit
    )
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_kv_norm_rope",
        input_names=["kv", "k_norm_w", "pos"],
        output_names=["k_out", "v_out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=1)
def _greedy_chain_walk_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_greedy_chain_walk",
        input_names=["anchor_id", "candidate_ids", "table"],
        output_names=["block_ids"],
        header=_METAL_HEADER,
        source=_GREEDY_CHAIN_WALK_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _sampled_chain_walk_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_sampled_chain_walk",
        input_names=["anchor_id", "candidate_ids", "table", "uniforms", "sampler_params"],
        output_names=["block_ids", "q_probs"],
        header=_METAL_HEADER,
        source=_SAMPLED_CHAIN_WALK_SRC,
        ensure_row_contiguous=True,
    )


_RING_GQA_SHARED4_SRC = r"""
    // Grid: ((NUM_HEADS / 4) * 256, BLOCK_SIZE, 1), TG: (256, 1, 1) = 8 SGs.
    // 4 Q heads sharing 1 KV head x 1 Q row per TG -> 4x less KV DRAM traffic,
    // vectorized uint2 (4 bf16/fp16 per lane via vec<T, 4>) loads, 1-barrier
    // parallel 4-SG reduction.
    constexpr uint NSG = 8u;
    constexpr uint HPT = 4u;
    constexpr uint HEAD_DIM = 128u;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = float(SCALE_LIT) * LOG2E;

    const uint head_group = threadgroup_position_in_grid.x;
    const uint q_row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint head0 = head_group * HPT;
    if (head0 >= uint(NUM_HEADS) || q_row >= uint(BLOCK_SIZE)) return;

    const uint kv_head = head0 / uint(GQA_RATIO);
    const uint d0 = lane * 4u;

    float4 qv[HPT];
    float4 acc[HPT];
    float mv[HPT];
    float lv[HPT];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < HPT; ++g) {
        const uint qb = (q_row * uint(NUM_HEADS) + (head0 + g)) * HEAD_DIM + d0;
        qv[g] = float4(as_type<vec<T, 4>>(*(const device uint2*)(q + qb))) * scale_log2e;
        acc[g] = float4(0.0f);
        mv[g] = -1e38f;
        lv[g] = 0.0f;
    }

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    const int p = pos[0];
    int win_start = r_start;
    if (WINDOW > 0) {
        const int w0 = (p + int(q_row)) - int(WINDOW) + 1;
        if (w0 > win_start) win_start = w0;
    }

    const uint ring_head_base = kv_head * uint(RING_CAP) * HEAD_DIM;
    if (win_start < r_end) {
        const int n_ctx = r_end - win_start;
        const int chunk = (n_ctx + int(NSG) - 1) / int(NSG);
        const int s_begin = int(sg) * chunk;
        const int s_end = min(n_ctx, s_begin + chunk);
        if (s_begin < s_end) {
            int k_pos = win_start + s_begin;
            int slot = k_pos % int(RING_CAP);
            if (slot < 0) slot += int(RING_CAP);
            for (int step = s_begin; step < s_end; ++step) {
                const uint kb = ring_head_base + uint(slot) * HEAD_DIM + d0;
                const float4 kf = float4(as_type<vec<T, 4>>(*(const device uint2*)(ring_k + kb)));
                const float4 vf = float4(as_type<vec<T, 4>>(*(const device uint2*)(ring_v + kb)));
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < HPT; ++g) {
                    const float4 prod = qv[g] * kf;
                    const float sc = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                    const float mn = (lv[g] == 0.0f) ? sc : max(mv[g], sc);
                    const float a = (lv[g] == 0.0f) ? 0.0f : metal::exp2(mv[g] - mn);
                    const float b = metal::exp2(sc - mn);
                    lv[g] = lv[g] * a + b;
                    mv[g] = mn;
                    acc[g] = acc[g] * a + b * vf;
                }
                ++slot;
                if (slot == int(RING_CAP)) slot = 0;
            }
        }
    }

    if (sg == 0u) {
        const uint b_limit = (CAUSAL != 0) ? (q_row + 1u) : uint(BLOCK_SIZE);
        for (uint b = 0u; b < b_limit; ++b) {
            const uint bb = (b * uint(NUM_KV_HEADS) + kv_head) * HEAD_DIM + d0;
            const float4 kf = float4(as_type<vec<T, 4>>(*(const device uint2*)(block_k + bb)));
            const float4 vf = float4(as_type<vec<T, 4>>(*(const device uint2*)(block_v + bb)));
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < HPT; ++g) {
                const float4 prod = qv[g] * kf;
                const float sc = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                const float mn = (lv[g] == 0.0f) ? sc : max(mv[g], sc);
                const float a = (lv[g] == 0.0f) ? 0.0f : metal::exp2(mv[g] - mn);
                const float b_w = metal::exp2(sc - mn);
                lv[g] = lv[g] * a + b_w;
                mv[g] = mn;
                acc[g] = acc[g] * a + b_w * vf;
            }
        }
    }

    threadgroup float tg_m[HPT][NSG];
    threadgroup float tg_l[HPT][NSG];
    threadgroup float tg_o[HPT][NSG][HEAD_DIM];
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < HPT; ++g) {
            tg_m[g][sg] = mv[g];
            tg_l[g][sg] = lv[g];
        }
    }
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < HPT; ++g) {
        tg_o[g][sg][d0 + 0u] = acc[g].x;
        tg_o[g][sg][d0 + 1u] = acc[g].y;
        tg_o[g][sg][d0 + 2u] = acc[g].z;
        tg_o[g][sg][d0 + 3u] = acc[g].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < HPT) {
        const uint g = sg;
        float m_all = -1e38f;
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[g][s] > 0.0f) {
                m_all = any_valid ? max(m_all, tg_m[g][s]) : tg_m[g][s];
                any_valid = true;
            }
        }
        float w_s[NSG];
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[g][s] > 0.0f) {
                w_s[s] = metal::exp2(tg_m[g][s] - m_all);
                l_all += tg_l[g][s] * w_s[s];
            } else {
                w_s[s] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4 sum_v = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (w_s[s] != 0.0f) {
                sum_v.x += tg_o[g][s][d0 + 0u] * w_s[s];
                sum_v.y += tg_o[g][s][d0 + 1u] * w_s[s];
                sum_v.z += tg_o[g][s][d0 + 2u] * w_s[s];
                sum_v.w += tg_o[g][s][d0 + 3u] * w_s[s];
            }
        }
        const uint ob = (q_row * uint(NUM_HEADS) + (head0 + g)) * HEAD_DIM + d0;
        const vec<T, 4> res = vec<T, 4>(sum_v * inv_l);
        *(device uint2*)(out + ob) = as_type<uint2>(res);
    }
"""


@lru_cache(maxsize=16)
def _ring_gqa_shared4_kernel(scale_lit: str):
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_ring_gqa_s4",
        input_names=[
            "q",
            "ring_k",
            "ring_v",
            "block_k",
            "block_v",
            "ring_start",
            "ring_end",
            "pos",
        ],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_RING_GQA_SHARED4_SRC.replace("SCALE_LIT", scale_lit),
        ensure_row_contiguous=True,
    )


def ring_gqa_attention(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    block_k: mx.array,
    block_v: mx.array,
    ring_start: mx.array,
    ring_end: mx.array,
    pos: mx.array,
    *,
    window: int | None,
    causal: bool,
    scale: float | None = None,
) -> mx.array:
    """Single-launch FlashAttention over circular ``(ring_k, ring_v)`` + ``(block_k, block_v)``."""

    block_size = int(q.shape[1])
    num_heads = int(q.shape[2])
    head_dim = int(q.shape[3])
    num_kv_heads = int(ring_k.shape[1])
    ring_cap = int(ring_k.shape[2])
    gqa_ratio = num_heads // num_kv_heads
    eff_scale = float(head_dim**-0.5) if scale is None else float(scale)
    dtype = q.dtype

    k_in = ring_k if ring_k.dtype == dtype else ring_k.astype(dtype)
    v_in = ring_v if ring_v.dtype == dtype else ring_v.astype(dtype)
    bk_in = block_k if block_k.dtype == dtype else block_k.astype(dtype)
    bv_in = block_v if block_v.dtype == dtype else block_v.astype(dtype)

    if dtype in (mx.bfloat16, mx.float16) and head_dim == 128 and gqa_ratio >= 4 and (gqa_ratio % 4) == 0:
        head_groups = num_heads // 4
        return _ring_gqa_shared4_kernel(f"{eff_scale:.9e}f")(
            inputs=[q, k_in, v_in, bk_in, bv_in, ring_start, ring_end, pos],
            template=[
                ("T", dtype),
                ("NUM_HEADS", num_heads),
                ("NUM_KV_HEADS", num_kv_heads),
                ("GQA_RATIO", gqa_ratio),
                ("BLOCK_SIZE", block_size),
                ("RING_CAP", ring_cap),
                ("WINDOW", 0 if window is None else int(window)),
                ("CAUSAL", 1 if causal else 0),
            ],
            grid=(head_groups * 256, block_size, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, block_size, num_heads * head_dim)],
            output_dtypes=[dtype],
        )[0]

    row_tiles = (block_size + 1) // 2
    return _ring_gqa_kernel(f"{eff_scale:.9e}f")(
        inputs=[q, k_in, v_in, bk_in, bv_in, ring_start, ring_end, pos],
        template=[
            ("T", dtype),
            ("NUM_HEADS", num_heads),
            ("NUM_KV_HEADS", num_kv_heads),
            ("GQA_RATIO", gqa_ratio),
            ("HEAD_DIM", head_dim),
            ("BLOCK_SIZE", block_size),
            ("RING_CAP", ring_cap),
            ("WINDOW", 0 if window is None else int(window)),
            ("CAUSAL", 1 if causal else 0),
        ],
        grid=(num_heads * 256, row_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, block_size, num_heads * head_dim)],
        output_dtypes=[dtype],
    )[0]


def qkv_split_norm_rope(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    pos: mx.array,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_base: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Split fused ``qkv [1, R, (HQ+2*HKV)*D]`` with Q/K RMSNorm + NeoX RoPE."""

    block_size = int(qkv.shape[1])
    dtype = qkv.dtype
    total_heads = int(num_heads) + 2 * int(num_kv_heads)
    qw = q_norm_w if q_norm_w.dtype == dtype else q_norm_w.astype(dtype)
    kw = k_norm_w if k_norm_w.dtype == dtype else k_norm_w.astype(dtype)
    q_out, k_out, v_out = _qkv_split_norm_rope_kernel(
        f"{float(rms_eps):.9e}f",
        f"{float(rope_base):.9e}f",
    )(
        inputs=[qkv, qw, kw, pos],
        template=[
            ("T", dtype),
            ("NUM_HEADS", int(num_heads)),
            ("NUM_KV_HEADS", int(num_kv_heads)),
            ("HEAD_DIM", int(head_dim)),
            ("BLOCK_SIZE", block_size),
        ],
        grid=(total_heads * 32, block_size, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, block_size, int(num_heads), int(head_dim)),
            (1, block_size, int(num_kv_heads), int(head_dim)),
            (1, block_size, int(num_kv_heads), int(head_dim)),
        ],
        output_dtypes=[dtype, dtype, dtype],
    )
    return q_out, k_out, v_out


def gated_conv_causal(
    x: mx.array,
    base: mx.array,
    kernels: mx.array,
    *,
    side: int,
    kernel_size: int,
    group_size: int,
    residual: mx.array | None = None,
) -> mx.array:
    """Single-launch causal gated convolution over block rows (optional residual add)."""

    rows = int(x.shape[1])
    width = int(x.shape[2])
    dtype = x.dtype
    b_in = base if base.dtype == dtype else base.astype(dtype)
    k_in = kernels if kernels.dtype == dtype else kernels.astype(dtype)
    with_res = residual is not None
    inputs = [x, b_in, k_in]
    if with_res:
        assert residual is not None
        r_in = residual if residual.dtype == dtype else residual.astype(dtype)
        inputs.append(r_in)

    tg_x = min(256, max(32, width))
    return _gated_conv_kernel(with_res)(
        inputs=inputs,
        template=[
            ("T", dtype),
            ("ROWS", rows),
            ("WIDTH", width),
            ("KERNEL", int(kernel_size)),
            ("GROUP", int(group_size)),
            ("SIDE", int(side)),
        ],
        grid=(width, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[dtype],
    )[0]


def kv_split_norm_rope(
    kv: mx.array,
    k_norm_w: mx.array,
    pos: mx.array,
    *,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_base: float,
) -> tuple[mx.array, mx.array]:
    """Split fused ``kv [1, R, 2*HKV*D]`` into ring-ordered ``(k, v)`` with K RMSNorm + RoPE."""

    rows = int(kv.shape[1])
    dtype = kv.dtype
    kw = k_norm_w if k_norm_w.dtype == dtype else k_norm_w.astype(dtype)
    k_out, v_out = _kv_split_norm_rope_kernel(
        f"{float(rms_eps):.9e}f",
        f"{float(rope_base):.9e}f",
    )(
        inputs=[kv, kw, pos],
        template=[
            ("T", dtype),
            ("NUM_KV_HEADS", int(num_kv_heads)),
            ("HEAD_DIM", int(head_dim)),
            ("ROWS", rows),
        ],
        grid=(2 * int(num_kv_heads) * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, int(num_kv_heads), rows, int(head_dim)),
            (1, int(num_kv_heads), rows, int(head_dim)),
        ],
        output_dtypes=[dtype, dtype],
    )
    return k_out, v_out


def greedy_chain_walk(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
) -> mx.array:
    """Single-launch 32-thread greedy transition chain walk returning ``[1, D+1]`` int32."""

    drafts = int(candidate_ids.shape[0])
    width = int(candidate_ids.shape[1])
    a_in = anchor_id.astype(mx.int32) if anchor_id.dtype != mx.int32 else anchor_id
    c_in = candidate_ids.astype(mx.int32) if candidate_ids.dtype != mx.int32 else candidate_ids
    t_in = table.astype(mx.float32) if table.dtype != mx.float32 else table
    return _greedy_chain_walk_kernel()(
        inputs=[a_in, c_in, t_in],
        template=[("DRAFTS", drafts), ("WIDTH", width)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, drafts + 1)],
        output_dtypes=[mx.int32],
    )[0]


def sampled_chain_walk(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
    uniforms: mx.array,
    sampler_params: mx.array,
    *,
    independent: bool = False,
) -> tuple[mx.array, mx.array]:
    """Single-launch 32-thread sampled transition chain walk for 1-CB fused sampled rounds.

    Returns ``(block_ids [1, D+1] int32, q_probs [D, W] float32)`` matching Python
    ``draft_chain`` semantics for ``WIDTH <= 64``.
    """

    drafts = int(candidate_ids.shape[0])
    width = int(candidate_ids.shape[1])
    if width <= 0 or width > 64:
        raise ValueError(f"sampled_chain_walk supports 1 <= width <= 64, got {width}")
    a_in = anchor_id.astype(mx.int32) if anchor_id.dtype != mx.int32 else anchor_id
    c_in = candidate_ids.astype(mx.int32) if candidate_ids.dtype != mx.int32 else candidate_ids
    t_in = table.astype(mx.float32) if table.dtype != mx.float32 else table
    u_in = uniforms.astype(mx.float32) if uniforms.dtype != mx.float32 else uniforms
    p_in = sampler_params.astype(mx.float32) if sampler_params.dtype != mx.float32 else sampler_params
    block_ids, q_probs = _sampled_chain_walk_kernel()(
        inputs=[a_in, c_in, t_in, u_in, p_in],
        template=[
            ("DRAFTS", drafts),
            ("WIDTH", width),
            ("INDEPENDENT", 1 if independent else 0),
        ],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, drafts + 1), (drafts, width)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return block_ids, q_probs


_BATCHED_SPARSE_ACCEPT_SRC = r"""
    // Single-simdgroup (32 threads <= 704 M1 ceiling) batched speculative
    // rejection sampler over sparse filtered top-k distributions.
    // Inputs:
    //   draft_ids [D]          int32
    //   q_ids     [D, W_Q]     int32
    //   q_probs   [D, W_Q]     float32
    //   p_ids     [D + 1, W_P] int32
    //   p_probs   [D + 1, W_P] float32 (already temperature/top-p/top-k filtered)
    //   u_accept  [D]          float32
    //   u_sample  [1]          float32
    // Outputs:
    //   decision     [2] int32   (accepted, next_token)
    //   accept_probs [D] float32 (min(1, p/q) per draft row)
    const uint lane = thread_index_in_simdgroup;
    int accepted = int(DRAFTS);
    bool rejected_yet = false;

    for (uint r = 0u; r < uint(DRAFTS); ++r) {
        const int tok = draft_ids[r];
        float p_local = 0.0f;
        for (uint j = lane; j < uint(W_P); j += 32u) {
            const uint off = r * uint(W_P) + j;
            if (p_ids[off] == tok) {
                p_local += p_probs[off];
            }
        }
        float q_local = 0.0f;
        for (uint j = lane; j < uint(W_Q); j += 32u) {
            const uint off = r * uint(W_Q) + j;
            if (q_ids[off] == tok) {
                q_local += q_probs[off];
            }
        }
        const float pt = simd_sum(p_local);
        const float qt = simd_sum(q_local);
        float alpha = 0.0f;
        if (qt > 0.0f) {
            alpha = min(1.0f, pt / qt);
        } else if (pt > 0.0f) {
            alpha = 1.0f;
        }
        if (lane == 0u) {
            accept_probs[r] = alpha;
        }
        if (!rejected_yet && u_accept[r] >= alpha) {
            accepted = int(r);
            rejected_yet = true;
        }
    }

    // Build replacement residual max(p - q, 0) (or bonus row p[D]) on lane 0..31.
    threadgroup float tg_w[W_P];
    threadgroup int tg_id[W_P];
    const uint row = uint(accepted);
    float w_sum_local = 0.0f;
    for (uint j = lane; j < uint(W_P); j += 32u) {
        const uint poff = row * uint(W_P) + j;
        const int tid_v = p_ids[poff];
        const float pv = p_probs[poff];
        tg_id[j] = tid_v;
        float wv = pv;
        if (accepted < int(DRAFTS) && pv > 0.0f) {
            float qv = 0.0f;
            const uint qbase = row * uint(W_Q);
            for (uint qi = 0u; qi < uint(W_Q); ++qi) {
                if (q_ids[qbase + qi] == tid_v) {
                    qv += q_probs[qbase + qi];
                }
            }
            wv = max(pv - qv, 0.0f);
        }
        tg_w[j] = wv;
        w_sum_local += wv;
    }
    const float w_sum = simd_sum(w_sum_local);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        const float u = u_sample[0];
        float total = w_sum;
        const bool use_raw_p = (accepted < int(DRAFTS)) && !(total > 0.0f);
        if (use_raw_p) {
            total = 0.0f;
            for (uint j = 0u; j < uint(W_P); ++j) {
                const float pv = p_probs[row * uint(W_P) + j];
                tg_w[j] = pv;
                total += pv;
            }
        }
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        float cdf = 0.0f;
        int chosen = tg_id[0];
        int last_nz = tg_id[0];
        bool picked = false;
        for (uint j = 0u; j < uint(W_P); ++j) {
            const float pr = tg_w[j] * inv;
            if (pr > 0.0f) {
                last_nz = tg_id[j];
                cdf += pr;
                if (!picked && cdf > u) {
                    chosen = tg_id[j];
                    picked = true;
                }
            }
        }
        decision[0] = accepted;
        decision[1] = picked ? chosen : last_nz;
    }
"""


@lru_cache(maxsize=1)
def _batched_sparse_accept_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_batched_sparse_accept",
        input_names=[
            "draft_ids",
            "q_ids",
            "q_probs",
            "p_ids",
            "p_probs",
            "u_accept",
            "u_sample",
        ],
        output_names=["decision", "accept_probs"],
        header=_METAL_HEADER,
        source=_BATCHED_SPARSE_ACCEPT_SRC,
        ensure_row_contiguous=True,
    )


def batched_sparse_accept(
    draft_ids: mx.array,
    q_ids: mx.array,
    q_probs: mx.array,
    p_ids: mx.array,
    p_probs: mx.array,
    u_accept: mx.array,
    u_sample: mx.array,
) -> tuple[mx.array, mx.array]:
    """Single-launch 32-thread GPU stochastic rejection sampling for a block chain.

    Returns ``(decision [2] int32 = (accepted, next_token), accept_probs [D] float32)``
    with zero per-position host synchronizations (Class B distribution-exact).
    """
    drafts = int(draft_ids.shape[0])
    w_q = int(q_ids.shape[1])
    w_p = int(p_ids.shape[1])
    if drafts <= 0 or w_q <= 0 or w_p <= 0 or w_q > 128 or w_p > 128:
        raise ValueError(
            f"batched_sparse_accept unsupported shapes: D={drafts}, W_Q={w_q}, W_P={w_p}"
        )
    u_s = u_sample.reshape(1).astype(mx.float32)
    decision, accept_probs = _batched_sparse_accept_kernel()(
        inputs=[
            draft_ids.reshape(drafts).astype(mx.int32),
            q_ids.reshape(drafts, w_q).astype(mx.int32),
            q_probs.reshape(drafts, w_q).astype(mx.float32),
            p_ids.reshape(drafts + 1, w_p).astype(mx.int32),
            p_probs.reshape(drafts + 1, w_p).astype(mx.float32),
            u_accept.reshape(drafts).astype(mx.float32),
            u_s,
        ],
        template=[("DRAFTS", drafts), ("W_Q", w_q), ("W_P", w_p)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(2,), (drafts,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return decision, accept_probs


def metal_propose_kernels_available(
    head_dim: int,
    dtype: mx.Dtype,
) -> bool:
    """Whether the fused block-drafter Metal kernels support ``(head_dim, dtype)``."""

    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and dtype in _SUPPORTED_DTYPES
        and int(head_dim) >= 2
        and (int(head_dim) % 2) == 0
        and int(head_dim) <= 256
    )


__all__ = [
    "batched_sparse_accept",
    "gated_conv_causal",
    "greedy_chain_walk",
    "kv_split_norm_rope",
    "metal_propose_kernels_available",
    "qkv_split_norm_rope",
    "ring_gqa_attention",
    "sampled_chain_walk",
]
