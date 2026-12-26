// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_recurrence_wide.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    constexpr int COLUMNS = 32;
    constexpr int LANES = Dk / COLUMNS;
    constexpr int ROWS = 32 / LANES;

    const int lane = int(thread_position_in_threadgroup.x);
    const int row_in_group = lane / LANES;
    const int col0 = (lane % LANES) * COLUMNS;
    const int group = int(thread_position_in_grid.y);
    const int n = int(thread_position_in_grid.z);
    const int b_idx = n / Hv;
    const int hv_idx = n % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    const int dv_idx = group * ROWS + row_in_group;
    const int rows = int(T);

    // q, k: [B, T, Hk, Dk]; v, y: [B, T, Hv, Dv]; g, beta: [B, T, Hv];
    // state: [B, Hv, Dv, Dk].  One 64-bit base each, 32-bit steps from it.
    const device InT* k_ = k + ((size_t(b_idx) * rows * Hk + hk_idx) * Dk + col0);
    const device InT* q_ = q + ((size_t(b_idx) * rows * Hk + hk_idx) * Dk + col0);
    const device InT* v_ = v + ((size_t(b_idx) * rows * Hv + hv_idx) * Dv + dv_idx);
    device InT* y_ = y + ((size_t(b_idx) * rows * Hv + hv_idx) * Dv + dv_idx);
    const device GateT* g_ = g + (size_t(b_idx) * rows * Hv + hv_idx);
    const device BetaT* beta_ = beta + (size_t(b_idx) * rows * Hv + hv_idx);
    const size_t state_at = (size_t(n) * Dv + dv_idx) * Dk + col0;

    float state[COLUMNS];
    GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
        state[c] = float(state_in[state_at + c]);
    }

    const uint key_step = uint(Hk * Dk);
    const uint value_step = uint(Hv * Dv);
    const uint gate_step = uint(Hv);
    uint key_at = 0u;
    uint value_at = 0u;
    uint gate_at = 0u;
    for (int t = 0; t < rows; ++t) {
        // The stock kernel's statements, a column at a time.
        float key[COLUMNS];
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            key[c] = float(k_[key_at + c]);
        }
        const float gate = float(g_[gate_at]);
        float kv_mem = 0.0f;
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            state[c] = state[c] * gate;
            kv_mem += state[c] * key[c];
        }
        // The lanes of this value row are neighbours: lane ^ 1, ^ 2, ...
        GDN_WIDE_UNROLL for (int step = 1; step < LANES; step *= 2) {
            kv_mem += simd_shuffle_xor(kv_mem, ushort(step));
        }
        const float delta = (float(v_[value_at]) - kv_mem) * float(beta_[gate_at]);
        float out = 0.0f;
        GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
            state[c] = state[c] + key[c] * delta;
            out += state[c] * float(q_[key_at + c]);
        }
        GDN_WIDE_UNROLL for (int step = 1; step < LANES; step *= 2) {
            out += simd_shuffle_xor(out, ushort(step));
        }
        if (col0 == 0) {
            y_[value_at] = InT(out);
        }
        key_at += key_step;
        value_at += value_step;
        gate_at += gate_step;
    }
    GDN_WIDE_UNROLL for (int c = 0; c < COLUMNS; ++c) {
        state_out[state_at + c] = StT(state[c]);
    }

// END _SOURCE
