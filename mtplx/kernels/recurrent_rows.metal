// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of recurrent_rows.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per q/k channel

    threadgroup float qn[S * HD];
    threadgroup float kn[S * HD];
    threadgroup float vn[S * HD];
    threadgroup float outv[S * HD];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < KEEP is convolution state row t, else this forward's row t - KEEP
    #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])

    // ---- convolution and activation over this head's q, k and v channels, every row;
    //      each row's convolution state and activated row for the commit ----
    for (uint task = tid; task < 3u * uint(HD) * uint(S); task += uint(THREADS)) {
        const uint i = task % (3u * uint(HD));
        const int s = int(task / (3u * uint(HD)));
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const bool writes = i >= 2u * (uint)HD || owner;
%(conv)s
        const T activated = silu_table[as_type<ushort>(conv)];
        const float value = static_cast<float>(activated);
        if (i < (uint)HD) {
            qn[s * HD + (int)i] = value;
        } else if (i < 2u * (uint)HD) {
            kn[s * HD + (int)(i - (uint)HD)] = value;
        } else {
            vn[s * HD + (int)(i - 2u * (uint)HD)] = value;
        }
        if (writes) {
            conv_out[(size_t)s * C + g] = activated;
            for (int k = 0; k < KEEP; ++k) {
                const T retained = RR_STREAM(s + 1 + k, g);
                conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
            }
        }
    }
    #undef RR_STREAM
    // the two gates of each row, one thread a row
    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * HV + hv];
        const T b = brow[(size_t)tid * HV + hv];
        const float rate = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        decay[tid] = rate;
        beta[tid] = static_cast<float>(beta_table[as_type<ushort>(b)]);
        g_out[(size_t)tid * HV + hv] = rate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- key and query norms: simdgroup 0 the query head, simdgroup 1 the key head;
    //      a lane owns four consecutive columns ----
    const float inv_scale = 1.0f / metal::sqrt(float(HD));
    const float q_scale = inv_scale * inv_scale;
    const float k_scale = static_cast<float>(static_cast<T>(inv_scale));
    for (int job = int(sg); job < 2 * S; job += NSG) {
        const int s = job / 2;
        const bool query = job % 2 == 0;
        float raw[4];
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int at = s * HD + 4 * (int)lane + i;
            raw[i] = query ? qn[at] : kn[at];
            sum += raw[i] * raw[i];
        }
        sum = simd_sum(sum);
        const float inv = metal::precise::rsqrt(sum / float(HD) + 1.0e-6f);
        for (int i = 0; i < 4; ++i) {
            const int at = s * HD + 4 * (int)lane + i;
            const T normed = static_cast<T>(raw[i] * inv);
            if (query) {
                qn[at] = static_cast<float>(static_cast<T>(static_cast<float>(normed) * q_scale));
            } else {
                kn[at] = static_cast<float>(static_cast<T>(static_cast<float>(normed) * k_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence: a simdgroup owns state rows sg, sg + NSG, ...;
    //      a lane owns four consecutive key columns of each ----
    // Wide verifies read the current row from shared memory. Keeping all
    // eight queries and keys in each lane's registers reduces occupancy.
    #if RR_WIDE
    #define RR_KEY(t, i) kn[(t) * HD + 4u * lane + (i)]
    #define RR_QUERY(t, i) qn[(t) * HD + 4u * lane + (i)]
    #else
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = kn[t * HD + 4 * (int)lane + i];
            qr[t][i] = qn[t * HD + 4 * (int)lane + i];
        }
    }
    #define RR_KEY(t, i) kr[t][i]
    #define RR_QUERY(t, i) qr[t][i]
    #endif
    for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
        const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
        float st[4];
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(dstate[srow + (size_t)i]);
        }
        #if RR_WIDE
        #pragma clang loop unroll(disable)
        #endif
        for (int t = 0; t < S; ++t) {
            const float g_t = decay[t];
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] * g_t;
                kv_mem += st[i] * RR_KEY(t, i);
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = (vn[t * HD + (int)dv] - kv_mem) * beta[t];

            float out = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] + RR_KEY(t, i) * delta;
                out += st[i] * RR_QUERY(t, i);
            }
            out = simd_sum(out);
            if (lane == 0u) {
                outv[t * HD + (int)dv] = static_cast<float>(static_cast<T>(out));
                tape[((size_t)t * HV + hv) * HD + dv] = delta;
            }
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(static_cast<StT>(st[i]));
            }
        }
        for (int i = 0; i < 4; ++i) {
            final_state[srow + (size_t)i] = static_cast<StT>(st[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #undef RR_KEY
    #undef RR_QUERY
    // ---- RMS norm of each row's 128 outputs and the output gate: simdgroup s owns row s ----
    if (sg < (uint)S) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = static_cast<T>(outv[sg * (uint)HD + 4u * lane + i]);
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = zrow[(size_t)sg * (HV * HD) + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(size_t)sg * (HV * HD) + hv * (uint)HD + e] = static_cast<T>(gate * float(normed));
        }
    }

// END _SOURCE

// MARK: - _SPLIT_SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const uint local = thread_position_in_threadgroup.y;
    const uint tid = local * 32u + lane;
    const uint dv = thread_position_in_grid.y;
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool first = threadgroup_position_in_grid.y == 0u;      // one writer per head's gates
    const bool owner = first && (hv % (uint)HV_PER_HK) == 0u;     // one writer per q/k channel

    threadgroup float qn[S * HD];
    threadgroup float kn[S * HD];
    threadgroup float vn[S * TGY];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < KEEP is convolution state row t, else this forward's row t - KEEP
    #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])

    // ---- convolution and activation of the key head's q and k channels, every row ----
    for (uint i = tid; i < 2u * (uint)HD; i += 32u * (uint)TGY) {
        const uint g = i < (uint)HD ? hk * (uint)HD + i : (uint)QK + hk * (uint)HD + (i - (uint)HD);
        for (int s = 0; s < S; ++s) {
%(conv)s
            const T activated = silu_table[as_type<ushort>(conv)];
            if (i < (uint)HD) {
                qn[s * HD + (int)i] = static_cast<float>(activated);
            } else {
                kn[s * HD + (int)(i - (uint)HD)] = static_cast<float>(activated);
            }
            if (owner) {
                conv_out[(size_t)s * C + g] = activated;
                for (int k = 0; k < KEEP; ++k) {
                    const T retained = RR_STREAM(s + 1 + k, g);
                    conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                    if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
                }
            }
        }
    }
    // ---- this state row's value channel, every row: the simdgroup's first lane ----
    if (lane == 0u) {
        const uint g = 2u * (uint)QK + hv * (uint)HD + dv;
        for (int s = 0; s < S; ++s) {
%(conv)s
            const T activated = silu_table[as_type<ushort>(conv)];
            vn[s * TGY + (int)local] = static_cast<float>(activated);
            conv_out[(size_t)s * C + g] = activated;
            for (int k = 0; k < KEEP; ++k) {
                const T retained = RR_STREAM(s + 1 + k, g);
                conv_states[((size_t)s * KEEP + (size_t)k) * C + g] = retained;
                if (s == S - 1) conv_last[(size_t)k * C + g] = retained;
            }
        }
    }
    #undef RR_STREAM
    // ---- the two gates of each row, one thread a row ----
    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * HV + hv];
        const T b = brow[(size_t)tid * HV + hv];
        const float rate = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        decay[tid] = rate;
        beta[tid] = static_cast<float>(beta_table[as_type<ushort>(b)]);
        if (first) {
            g_out[(size_t)tid * HV + hv] = rate;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- key and query norms of every row: the first simdgroup, as the layer's recurrence kernel ----
    const float inv_scale = 1.0f / metal::sqrt(float(HD));
    const float q_scale = inv_scale * inv_scale;
    const float k_scale = static_cast<float>(static_cast<T>(inv_scale));
    if (local == 0u) {
        for (int s = 0; s < S; ++s) {
            float q_sum = 0.0f;
            float k_sum = 0.0f;
            float q_raw[4];
            float k_raw[4];
            for (int i = 0; i < 4; ++i) {
                const int at = s * HD + 4 * (int)lane + i;
                q_raw[i] = qn[at];
                k_raw[i] = kn[at];
                q_sum += q_raw[i] * q_raw[i];
                k_sum += k_raw[i] * k_raw[i];
            }
            q_sum = simd_sum(q_sum);
            k_sum = simd_sum(k_sum);
            const float q_inv = metal::precise::rsqrt(q_sum / float(HD) + 1.0e-6f);
            const float k_inv = metal::precise::rsqrt(k_sum / float(HD) + 1.0e-6f);
            for (int i = 0; i < 4; ++i) {
                const int at = s * HD + 4 * (int)lane + i;
                const T q_norm = static_cast<T>(q_raw[i] * q_inv);
                const T k_norm = static_cast<T>(k_raw[i] * k_inv);
                qn[at] = static_cast<float>(static_cast<T>(static_cast<float>(q_norm) * q_scale));
                kn[at] = static_cast<float>(static_cast<T>(static_cast<float>(k_norm) * k_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence over this simdgroup's state row; a lane owns four consecutive key columns ----
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = kn[t * HD + 4 * (int)lane + i];
            qr[t][i] = qn[t * HD + 4 * (int)lane + i];
        }
    }
    const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
    float st[4];
    for (int i = 0; i < 4; ++i) {
        st[i] = static_cast<float>(dstate[srow + (size_t)i]);
    }
    for (int t = 0; t < S; ++t) {
        const float g_t = decay[t];
        float kv_mem = 0.0f;
        for (int i = 0; i < 4; ++i) {
            st[i] = st[i] * g_t;
            kv_mem += st[i] * kr[t][i];
        }
        kv_mem = simd_sum(kv_mem);

        const float delta = (vn[t * TGY + (int)local] - kv_mem) * beta[t];

        float out = 0.0f;
        for (int i = 0; i < 4; ++i) {
            st[i] = st[i] + kr[t][i] * delta;
            out += st[i] * qr[t][i];
        }
        out = simd_sum(out);
        if (lane == 0u) {
            out_rows[((size_t)t * HV + hv) * HD + dv] = static_cast<T>(out);
            tape[((size_t)t * HV + hv) * HD + dv] = delta;
        }
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(static_cast<StT>(st[i]));
        }
    }
    for (int i = 0; i < 4; ++i) {
        final_state[srow + (size_t)i] = static_cast<StT>(st[i]);
    }

// END _SPLIT_SOURCE

// MARK: - _GATE_SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const uint row = thread_position_in_grid.y;
    const uint hv = thread_position_in_grid.z;
    const size_t base = ((size_t)row * HV + hv) * HD;
    T values[4];
    float total = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const T value = out_rows[base + 4u * lane + i];
        values[i] = value;
        const float f = float(value);
        total += f * f;
    }
    const float sum = simd_sum(total);
    const float inv = metal::precise::rsqrt(metal::precise::divide(sum, float(HD)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint e = 4u * lane + i;
        const T unit = static_cast<T>(float(values[i]) * inv);
        const T normed = norm_w[e] * unit;
        const float gate = gate_table[as_type<ushort>(zrow[base + e])];
        y[base + e] = static_cast<T>(gate * float(normed));
    }

// END _GATE_SOURCE

// MARK: - _prepare_kernel.source

        const uint g = thread_position_in_grid.x;
        const int s = thread_position_in_grid.y;
        const size_t at = (size_t)s * C + g;
        #define RR_STREAM(t, g) ((t) < KEEP ? state[(size_t)(t) * C + (g)] : xnew[(size_t)((t) - KEEP) * C + (g)])
        %(conv)s
        conv_out[at] = silu_table[as_type<ushort>(conv)];
        if (s == ROWS - 1) {
            for (int k = 0; k < KEEP; ++k) conv_last[k * C + g] = RR_STREAM(s + 1 + k, g);
        }
        #undef RR_STREAM
        state_tape[at + (KEEP - 1) * C] = xnew[at];
        if (s == 0) {
            for (int i = 1; i < KEEP; ++i) {
                state_tape[(i - 1) * C + g] = state[i * C + g];
            }
        }
        if (g < HV) {
            const size_t gate = (size_t)s * HV + g;
            decay[gate] = gdn_rows_decay(float(A_log[g]), arow[gate], dt_bias[g]);
            beta[gate] = beta_table[as_type<ushort>(brow[gate])];
        }
    
// END _prepare_kernel.source
