// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_batched_commit.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _GDN_BATCHED_COMMIT_SOURCE

    const uint B = meta[0];
    const uint S = meta[1];
    const uint Hk = meta[2];
    const uint Hv = meta[3];
    const uint Dk = meta[4];
    const uint Dv = meta[5];
    const uint conv_dim = meta[6];
    const uint n_keep = meta[7];
    const uint flags = meta[8];

    const bool has_ssm_pre   = (flags & 1u) != 0u;
    const bool has_ssm_post  = (flags & 2u) != 0u;
    const bool has_conv_pre  = (flags & 4u) != 0u;
    const bool has_conv_post = (flags & 8u) != 0u;

    const uint z = thread_position_in_grid.z;
    const uint ssm_slices = B * Hv;

    // Tail z-slices [B * Hv .. B * (Hv + 1) - 1] commit the depthwise conv tail.
    if (z >= ssm_slices) {
        const uint b_idx = z - ssm_slices;
        if (b_idx >= B || n_keep == 0u || conv_dim == 0u) {
            return;
        }
        const uint keep_b = (uint)max(0, min((int)S, keep_counts[b_idx]));
        const size_t total = (size_t)n_keep * (size_t)conv_dim;
        const size_t stride = (size_t)threads_per_grid.x * (size_t)threads_per_grid.y;
        const size_t linear_tid =
            (size_t)thread_position_in_grid.y * (size_t)threads_per_grid.x
            + (size_t)thread_position_in_grid.x;
        const size_t conv_slot_stride = total;
        const size_t qkv_slot_stride = (size_t)S * (size_t)conv_dim;

        device InT* c_out = conv_out + (size_t)b_idx * conv_slot_stride;
        if (has_conv_post && keep_b >= S) {
            auto c_post = conv_post + (size_t)b_idx * conv_slot_stride;
            for (size_t idx = linear_tid; idx < total; idx += stride) {
                c_out[idx] = c_post[idx];
            }
            return;
        }
        auto c_pre = conv_pre + (size_t)b_idx * conv_slot_stride;
        auto qkv_b = qkv + (size_t)b_idx * qkv_slot_stride;
        for (size_t idx = linear_tid; idx < total; idx += stride) {
            const uint r = (uint)(idx / (size_t)conv_dim);
            const uint c = (uint)(idx % (size_t)conv_dim);
            const uint src_pos = keep_b + r;
            if (src_pos < n_keep) {
                c_out[idx] = has_conv_pre
                    ? c_pre[(size_t)src_pos * (size_t)conv_dim + (size_t)c]
                    : static_cast<InT>(0.0f);
            } else {
                const uint qkv_t = src_pos - n_keep;
                c_out[idx] = qkv_b[(size_t)qkv_t * (size_t)conv_dim + (size_t)c];
            }
        }
        return;
    }

    // SSM slices [0 .. B * Hv - 1]: one simdgroup (32 lanes) per (b, hv, dv).
    const uint dv_idx = thread_position_in_grid.y;
    if (dv_idx >= Dv) {
        return;
    }
    const uint dk_lane = thread_position_in_threadgroup.x;
    const uint b_idx = z / Hv;
    const uint hv_idx = z % Hv;
    const uint hk_idx = hv_idx / (Hv / Hk);

    const uint keep_b = (uint)max(0, min((int)S, keep_counts[b_idx]));
    const size_t state_off = ((size_t)z * (size_t)Dv + (size_t)dv_idx) * (size_t)Dk;
    device StT* o_state = ssm_out + state_off;

    // Simdgroup-uniform fast skip for all-accepted slots (keep_b == S).
    if (has_ssm_post && keep_b >= S) {
        // Only checked replay can put the verified state directly in
        // ssm_out. Ordinary MLX execution always has a separate destination.
        if (flags & 16u) return;
        auto p_state = ssm_post + state_off;
        for (int i = 0; i < N_PER_T; ++i) {
            const uint s_idx = (uint)(N_PER_T * (int)dk_lane + i);
            if (s_idx < Dk) {
                o_state[s_idx] = p_state[s_idx];
            }
        }
        return;
    }

    float state[N_PER_T];
    auto i_state = ssm_pre + state_off;
    for (int i = 0; i < N_PER_T; ++i) {
        const uint s_idx = (uint)(N_PER_T * (int)dk_lane + i);
        state[i] = (has_ssm_pre && s_idx < Dk)
            ? static_cast<float>(i_state[s_idx])
            : 0.0f;
    }

    if (keep_b > 0u) {
        const size_t k_base =
            ((size_t)b_idx * (size_t)S * (size_t)Hk + (size_t)hk_idx) * (size_t)Dk;
        const size_t k_step = (size_t)Hk * (size_t)Dk;
        const size_t v_base =
            ((size_t)b_idx * (size_t)S * (size_t)Hv + (size_t)hv_idx) * (size_t)Dv
            + (size_t)dv_idx;
        const size_t v_step = (size_t)Hv * (size_t)Dv;
        const size_t g_base = (size_t)b_idx * (size_t)S * (size_t)Hv + (size_t)hv_idx;
        const size_t g_step = (size_t)Hv;

        for (uint t = 0u; t < keep_b; ++t) {
            const float g_t = static_cast<float>(g[g_base + (size_t)t * g_step]);
            const float beta_t = static_cast<float>(beta[g_base + (size_t)t * g_step]);

            auto k_t = k + k_base + (size_t)t * k_step;
            float kv_mem = 0.0f;
            for (int i = 0; i < N_PER_T; ++i) {
                const uint s_idx = (uint)(N_PER_T * (int)dk_lane + i);
                if (s_idx < Dk) {
                    state[i] = state[i] * g_t;
                    kv_mem += state[i] * static_cast<float>(k_t[s_idx]);
                }
            }
            kv_mem = simd_sum(kv_mem);

            const float v_val = static_cast<float>(v[v_base + (size_t)t * v_step]);
            const float delta = (v_val - kv_mem) * beta_t;

            for (int i = 0; i < N_PER_T; ++i) {
                const uint s_idx = (uint)(N_PER_T * (int)dk_lane + i);
                if (s_idx < Dk) {
                    state[i] = state[i] + static_cast<float>(k_t[s_idx]) * delta;
                }
            }
        }
    }

    for (int i = 0; i < N_PER_T; ++i) {
        const uint s_idx = (uint)(N_PER_T * (int)dk_lane + i);
        if (s_idx < Dk) {
            o_state[s_idx] = static_cast<StT>(state[i]);
        }
    }

// END _GDN_BATCHED_COMMIT_SOURCE
