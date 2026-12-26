// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_deferred_verify.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _FUSED_PROJ_PREAMBLE

    const size_t PKS = (size_t)prev_k_strides[0];
    const size_t PVS = (size_t)prev_v_strides[0];
    const size_t CPS = (size_t)cur_proj_strides[0];
    #define CUR_QKV_AT(r, c_idx) cur_proj[(size_t)(r) * CPS + (size_t)(c_idx)]
    #define CUR_Z_AT(r, v_idx)   cur_proj[(size_t)(r) * CPS + (size_t)C + (size_t)(v_idx)]
    #define CUR_B_AT(r, h_idx)   cur_proj[(size_t)(r) * CPS + (size_t)(C + V_DIM) + (size_t)(h_idx)]
    #define CUR_A_AT(r, h_idx)   cur_proj[(size_t)(r) * CPS + (size_t)(C + V_DIM + HV) + (size_t)(h_idx)]

// END _FUSED_PROJ_PREAMBLE

// MARK: - _SEPARATE_PROJ_PREAMBLE

    const size_t PKS = (size_t)QK;
    const size_t PVS = (size_t)V_DIM;
    const size_t CXS = (size_t)cur_qkv_strides[0];
    const size_t CZS = (size_t)cur_z_strides[0];
    const size_t CAS = (size_t)cur_a_strides[0];
    const size_t CBS = (size_t)cur_b_strides[0];
    #define CUR_QKV_AT(r, c_idx) cur_qkv[(size_t)(r) * CXS + (size_t)(c_idx)]
    #define CUR_Z_AT(r, v_idx)   cur_z[(size_t)(r) * CZS + (size_t)(v_idx)]
    #define CUR_B_AT(r, h_idx)   cur_b[(size_t)(r) * CBS + (size_t)(h_idx)]
    #define CUR_A_AT(r, h_idx)   cur_a[(size_t)(r) * CAS + (size_t)(h_idx)]

// END _SEPARATE_PROJ_PREAMBLE

// MARK: - _SOURCE

    constexpr int NSG = THREADS / 32;
    constexpr int PBUF = PREV_MAX > 0 ? PREV_MAX : 1;
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;

    const size_t DS = (size_t)base_dstate_strides[0];
    const size_t SS = (size_t)base_conv_strides[0];
%(prev_preamble)s
%(proj_preamble)s

    const int pk_raw = prev_keep[0];
    const int pk = pk_raw < 0 ? 0 : (pk_raw > PREV_MAX ? PREV_MAX : pk_raw);

    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup T pkn[PBUF * HD];
    threadgroup T pvn[PBUF * HD];
    threadgroup float part[S * 8];
    threadgroup float decay[S];
    threadgroup float beta[S];
    threadgroup float pdecay[PBUF];
    threadgroup float pbeta[PBUF];

    // ---- Step A (conv) + Step C (conv + silu) over this head's 3*HD channels ----
    // When pk == 0, t in {0, 1, 2} is strictly < 3 so prev_qkv/prev_proj is never touched.
    #define PREV_CONV_STREAM(t, g) \
        ((t) < 3 ? base_conv[((size_t)(t) * (size_t)C + (size_t)(g)) * SS] \
                 : PREV_QKV_AT((t) - 3, g))

    float own[S];
    for (int s = 0; s < S; ++s) {
        own[s] = 0.0f;
    }
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const T c0 = PREV_CONV_STREAM(pk + 0, g);
        const T c1 = PREV_CONV_STREAM(pk + 1, g);
        const T c2 = PREV_CONV_STREAM(pk + 2, g);
        if (i >= 2u * (uint)HD || owner) {
#if !FUSED_PROJ && EMIT_SPEC_STATE
            conv_both[(size_t)0 * (size_t)C + (size_t)g] = c0;
            conv_both[(size_t)1 * (size_t)C + (size_t)g] = c1;
            conv_both[(size_t)2 * (size_t)C + (size_t)g] = c2;
#else
            committed_conv[(size_t)0 * (size_t)C + (size_t)g] = c0;
            committed_conv[(size_t)1 * (size_t)C + (size_t)g] = c1;
            committed_conv[(size_t)2 * (size_t)C + (size_t)g] = c2;
#endif
        }
        const float w0 = (float)cw[(size_t)g * 4u + 0u];
        const float w1 = (float)cw[(size_t)g * 4u + 1u];
        const float w2 = (float)cw[(size_t)g * 4u + 2u];
        const float w3 = (float)cw[(size_t)g * 4u + 3u];
        float x0 = (float)c0;
        float x1 = (float)c1;
        float x2 = (float)c2;
#if EMIT_SPEC_STATE
        T t0 = c0;
        T t1 = c1;
        T t2 = c2;
#endif
        for (int s = 0; s < S; ++s) {
            const T cur_val = CUR_QKV_AT(s, g);
            const float x3 = (float)cur_val;
            float acc = 0.0f;
            acc = metal::fma(w0, x0, acc);
            acc = metal::fma(w1, x1, acc);
            acc = metal::fma(w2, x2, acc);
            acc = metal::fma(w3, x3, acc);
            const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
            if (i >= 2u * (uint)HD) {
                const T v_val = (T)sv;
                vn[s * HD + (int)(i - 2u * (uint)HD)] = v_val;
#if !FUSED_PROJ && EMIT_SPEC_STATE
                yv_out[(size_t)(S + s) * (size_t)V_DIM + (size_t)(g - 2u * (uint)QK)] = v_val;
#else
                v_out[(size_t)s * (size_t)V_DIM + (size_t)(g - 2u * (uint)QK)] = v_val;
#endif
            } else {
                own[s] = sv;
            }
            x0 = x1;
            x1 = x2;
            x2 = x3;
#if EMIT_SPEC_STATE
            t0 = t1;
            t1 = t2;
            t2 = cur_val;
#endif
        }
#if EMIT_SPEC_STATE
        if (i >= 2u * (uint)HD || owner) {
#if !FUSED_PROJ
            conv_both[(size_t)3 * (size_t)C + (size_t)g] = t0;
            conv_both[(size_t)4 * (size_t)C + (size_t)g] = t1;
            conv_both[(size_t)5 * (size_t)C + (size_t)g] = t2;
#else
            spec_conv[(size_t)0 * (size_t)C + (size_t)g] = t0;
            spec_conv[(size_t)1 * (size_t)C + (size_t)g] = t1;
            spec_conv[(size_t)2 * (size_t)C + (size_t)g] = t2;
#endif
        }
#endif
    }
    #undef PREV_CONV_STREAM

    // q/k: simdgroups 0..3 hold the q head, 4..7 the k head, 32 channels each
    for (int s = 0; s < S; ++s) {
        const float p = simd_sum(own[s] * own[s]);
        if (lane == 0u && sg < 8u) {
            part[s * 8 + (int)sg] = p;
        }
    }
    // Current round gates: decay[0..S-1], beta[0..S-1]
    if (tid < (uint)S) {
        const T a = CUR_A_AT(tid, hv);
        const T b = CUR_B_AT(tid, hv);
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = tables[(size_t)as_type<ushort>(b)];
    }
    // Previous round gates and captured (k, v) prefix rows (skipped completely when pk == 0)
    if (pk > 0) {
        if (tid < (uint)pk) {
            const T pa = PREV_A_AT(tid, hv);
            const T pb = PREV_B_AT(tid, hv);
            pdecay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), pa, dt_bias[hv]);
            pbeta[tid] = tables[(size_t)as_type<ushort>(pb)];
        }
        const uint pk_hd = (uint)pk * (uint)HD;
        for (uint idx = tid; idx < pk_hd; idx += (uint)THREADS) {
            const uint p = idx / (uint)HD;
            const uint d = idx % (uint)HD;
            pkn[idx] = prev_k[(size_t)p * PKS + (size_t)hk * (size_t)HD + (size_t)d];
            pvn[idx] = prev_v[(size_t)p * PVS + (size_t)hv * (size_t)HD + (size_t)d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- per-head L2-norm of current q and k ----
    if (tid < 2u * (uint)HD) {
        const uint h0 = (sg / 4u) * 4u;
        for (int s = 0; s < S; ++s) {
            float ssum = 0.0f;
            for (uint hsg = 0u; hsg < 4u; ++hsg) {
                ssum = metal::fma(1.0f, part[s * 8 + (int)(h0 + hsg)], ssum);
            }
            const float inv = metal::precise::rsqrt(ssum + 1e-6f);
            const float normed = own[s] * inv;
            if (tid < (uint)HD) {
                const T value = (T)(normed * inv_scale);
                qn[s * HD + (int)tid] = value;
            } else {
                const T value = (T)normed;
                const uint d = tid - (uint)HD;
                kn[s * HD + (int)d] = value;
                if (owner) {
                    k_out[(size_t)s * (size_t)QK + (size_t)hk * (size_t)HD + (size_t)d] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Fused Step A (commit prev) -> Step B (store committed) -> Step C (verify cur) ----
    // A simdgroup owns state rows sg, sg + NSG, ... processed DV_UNROLL (2) rows at a time
    // to pipeline simd_sum reductions and reuse key/query vectors across rows; a lane owns
    // 4 consecutive key columns.
    constexpr int DV_UNROLL = 2;
#if !WIDE_S
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = static_cast<float>(kn[t * HD + 4 * (int)lane + i]);
            qr[t][i] = static_cast<float>(qn[t * HD + 4 * (int)lane + i]);
        }
    }
#endif

    const bool vec4_load = (DS == 1u) && (sizeof(StT) == 4u) && (((size_t)base_dstate & 15u) == 0u);
    const bool vec4_store = (sizeof(StT) == 4u) && (((size_t)committed_dstate & 15u) == 0u);
#if EMIT_SPEC_STATE
    const bool vec4_spec_store = (sizeof(StT) == 4u) && (((size_t)spec_dstate & 15u) == 0u);
#endif

    for (uint dv_base = sg; dv_base < (uint)HD; dv_base += (uint)(DV_UNROLL * NSG)) {
        float st[DV_UNROLL][4];
        size_t srows[DV_UNROLL];
        for (int u = 0; u < DV_UNROLL; ++u) {
            const uint dv = dv_base + (uint)(u * NSG);
            const size_t srow = ((size_t)hv * (size_t)HD + (size_t)dv) * (size_t)HD + 4u * (size_t)lane;
            srows[u] = srow;
            if (vec4_load) {
                const float4 v4 = *(const device float4*)((const device float*)base_dstate + srow);
                st[u][0] = v4.x;
                st[u][1] = v4.y;
                st[u][2] = v4.z;
                st[u][3] = v4.w;
            } else {
                const auto drow = base_dstate + srow * DS;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = static_cast<float>(drow[(size_t)i * DS]);
                }
            }
        }

        // Step A: replay previous round's accepted prefix [0 .. pk - 1] in registers
        for (int p = 0; p < pk; ++p) {
            const float g_p = pdecay[p];
            const float b_p = pbeta[p];
            float pk4[4];
            for (int i = 0; i < 4; ++i) {
                pk4[i] = static_cast<float>(pkn[p * HD + 4 * (int)lane + i]);
            }
            float kv[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] * g_p;
                    kv_mem += st[u][i] * pk4[i];
                }
                kv[u] = kv_mem;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                kv[u] = simd_sum(kv[u]);
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                const uint dv = dv_base + (uint)(u * NSG);
                const float delta = (static_cast<float>(pvn[p * HD + (int)dv]) - kv[u]) * b_p;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] + pk4[i] * delta;
                }
            }
        }

        // Step B: write committed state ONCE to DRAM
        for (int u = 0; u < DV_UNROLL; ++u) {
            if (vec4_store) {
                *(device float4*)((device float*)committed_dstate + srows[u]) =
                    float4(st[u][0], st[u][1], st[u][2], st[u][3]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    const StT committed_v = static_cast<StT>(st[u][i]);
                    committed_dstate[srows[u] + (size_t)i] = committed_v;
                    st[u][i] = static_cast<float>(committed_v);
                }
            }
        }

        // Step C: speculatively verify current round's S rows directly from registers
#if WIDE_S
        #pragma clang loop unroll(disable)
#endif
        for (int t = 0; t < S; ++t) {
            const float g_t = decay[t];
            const float b_t = beta[t];
#if WIDE_S
            float k4[4];
            for (int i = 0; i < 4; ++i) {
                k4[i] = static_cast<float>(kn[t * HD + 4 * (int)lane + i]);
            }
#endif
            float kv[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] * g_t;
#if WIDE_S
                    kv_mem += st[u][i] * k4[i];
#else
                    kv_mem += st[u][i] * kr[t][i];
#endif
                }
                kv[u] = kv_mem;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                kv[u] = simd_sum(kv[u]);
            }
#if WIDE_S
            float q4[4];
            for (int i = 0; i < 4; ++i) {
                q4[i] = static_cast<float>(qn[t * HD + 4 * (int)lane + i]);
            }
#endif
            float outs[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                const uint dv = dv_base + (uint)(u * NSG);
                const float delta = (static_cast<float>(vn[t * HD + (int)dv]) - kv[u]) * b_t;
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
#if WIDE_S
                    st[u][i] = st[u][i] + k4[i] * delta;
                    out += st[u][i] * q4[i];
#else
                    st[u][i] = st[u][i] + kr[t][i] * delta;
                    out += st[u][i] * qr[t][i];
#endif
                }
                outs[u] = out;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                outs[u] = simd_sum(outs[u]);
            }
            if (lane == 0u) {
                for (int u = 0; u < DV_UNROLL; ++u) {
                    const uint dv = dv_base + (uint)(u * NSG);
                    outv[t * HD + (int)dv] = static_cast<T>(outs[u]);
                }
            }
        }
#if EMIT_SPEC_STATE
        for (int u = 0; u < DV_UNROLL; ++u) {
            if (vec4_spec_store) {
                *(device float4*)((device float*)spec_dstate + srows[u]) =
                    float4(st[u][0], st[u][1], st[u][2], st[u][3]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    spec_dstate[srows[u] + (size_t)i] = static_cast<StT>(st[u][i]);
                }
            }
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and output gate (sigmoid or silu) ----
    for (uint row = sg; row < (uint)S; row += (uint)NSG) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = outv[row * (uint)HD + 4u * lane + i];
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(
            metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = CUR_Z_AT(row, hv * (uint)HD + e);
            const float gate = tables[65536u + (size_t)as_type<ushort>(z)];
            const T yval = (T)(gate * float(normed));
#if !FUSED_PROJ && EMIT_SPEC_STATE
            yv_out[(size_t)row * (size_t)V_DIM + (size_t)hv * (size_t)HD + (size_t)e] = yval;
#else
            y[(size_t)row * (size_t)V_DIM + (size_t)hv * (size_t)HD + (size_t)e] = yval;
#endif
        }
    }
    #undef PREV_QKV_AT
    #undef PREV_B_AT
    #undef PREV_A_AT
    #undef CUR_QKV_AT
    #undef CUR_Z_AT
    #undef CUR_B_AT
    #undef CUR_A_AT

// END _SOURCE
