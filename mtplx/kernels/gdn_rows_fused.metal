// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_rows_fused.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _DECAY

template <typename T>
inline float gdn_rows_decay(float a_log, T a, T dt_bias) {
    const float rate = GdnRowsExp()(a_log);
    const float negative = -rate;
    const T shifted = a + dt_bias;
    const T soft = GdnRowsLogAddExp()(shifted, T(0));
    const float scaled = negative * static_cast<float>(soft);
    return GdnRowsExp()(scaled);
}

// Pure Metal 3.1 (C++14) template dispatch: S <= 6 keeps k/q in registers for
// peak reuse; S = 7..16 streams k/q from threadgroup SRAM per step instead of
// pinning 56..128 FP32 registers per thread (exact same arithmetic order).
// Timed in pairs on an M5 Max, as itself and with the kernels of M3 and M1: held
// in registers 7 and 8 rows took 1.4 to 2.6 times as long, streamed 5 and 6 rows
// take a tenth longer.
template <typename T, typename StT, int S, int HD, int NSG, bool CacheKQ>
struct GdnDeltaRecurrence {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float k_cur[4];
                float q_cur[4];
                for (int i = 0; i < 4; ++i) {
                    k_cur[i] = (float)kn[t * HD + 4 * (int)lane + i];
                    q_cur[i] = (float)qn[t * HD + 4 * (int)lane + i];
                }
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * k_cur[i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + k_cur[i] * delta;
                    out += st[i] * q_cur[i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};

template <typename T, typename StT, int S, int HD, int NSG>
struct GdnDeltaRecurrence<T, StT, S, HD, NSG, true> {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        float kr[S][4];
        float qr[S][4];
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < 4; ++i) {
                kr[t][i] = (float)kn[t * HD + 4 * (int)lane + i];
                qr[t][i] = (float)qn[t * HD + 4 * (int)lane + i];
            }
        }
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * kr[t][i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + kr[t][i] * delta;
                    out += st[i] * qr[t][i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};

// END _DECAY

// MARK: - _SOURCE

    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per q/k channel
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t ZS = (size_t)zrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];        // the flat states' steps: 1 for every
    const size_t DS = (size_t)dstate_strides[0];       // state a layer writes (see rows_step)

    // Store already-rounded T (bf16/fp16) entries in threadgroup memory to halve
    // static TG allocation (17,024 B at S=16 vs 33,408 B > 32 KiB limit in fp32)
    // with bit-identical widening to float on read.
    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup float part[S * 8];
    threadgroup float decay[S];
    threadgroup float beta[S];

    // stream(t): t < 3 is conv state row t, else this forward's row t - 3
    #define GDN_STREAM(t, g) ((t) < 3 ? (float)state[(size_t)((t) * C + (g)) * SS] : (float)xnew[(size_t)((t) - 3) * XS + (g)])

    // ---- conv + silu over this head's q, k and v channels, every row ----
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
        const float w0 = (float)cw[g * 4 + 0];
        const float w1 = (float)cw[g * 4 + 1];
        const float w2 = (float)cw[g * 4 + 2];
        const float w3 = (float)cw[g * 4 + 3];
        for (int s = 0; s < S; ++s) {
            // Exact sequential FMA + precise SiLU matching gdn_conv_norm._SRC_ROWS
            // bit-for-bit across all 36 Flash-Next / 30 35B GDN layers (prevents
            // fast-math tree reassociation / exp-rcp 1-ULP flips that rejected 2/36 layers).
            float acc = 0.0f;
            acc = metal::fma(w0, GDN_STREAM(s, g), acc);
            acc = metal::fma(w1, GDN_STREAM(s + 1, g), acc);
            acc = metal::fma(w2, GDN_STREAM(s + 2, g), acc);
            acc = metal::fma(w3, GDN_STREAM(s + 3, g), acc);
            const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
            if (i >= 2u * (uint)HD) {
                const T v_val = (T)sv;
                vn[s * HD + (i - 2u * (uint)HD)] = v_val;
                v_out[(size_t)s * (C - 2 * QK) + (g - 2u * (uint)QK)] = v_val;
            } else {
                own[s] = sv;
            }
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[0 * C + g] = (T)GDN_STREAM(S + 0, g);
            state_out[1 * C + g] = (T)GDN_STREAM(S + 1, g);
            state_out[2 * C + g] = (T)GDN_STREAM(S + 2, g);
        }
    }
    #undef GDN_STREAM
    // q/k: simdgroups 0..3 hold the q head, 4..7 the k head, 32 channels each
    for (int s = 0; s < S; ++s) {
        const float p = simd_sum(own[s] * own[s]);
        if (lane == 0u && sg < 8u) {
            part[s * 8 + sg] = p;
        }
    }
    // the two gates of each row, one thread a row
    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * AS + hv];
        const T b = brow[(size_t)tid * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(b)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- per-head l2norm of q and k ----
    if (tid < 2u * (uint)HD) {
        const uint h0 = (sg / 4u) * 4u;
        for (int s = 0; s < S; ++s) {
            float ssum = 0.0f;
            for (uint hsg = 0u; hsg < 4u; ++hsg) {
                ssum = metal::fma(1.0f, part[s * 8 + h0 + hsg], ssum);
            }
            const float inv = metal::precise::rsqrt(ssum + 1e-6f);
            const float normed = own[s] * inv;
            if (tid < (uint)HD) {
                const T value = (T)(normed * inv_scale);
                qn[s * HD + tid] = value;
                if (owner) {
                    q_out[(size_t)s * QK + hk * (uint)HD + tid] = value;
                }
            } else {
                const T value = (T)normed;
                kn[s * HD + (tid - (uint)HD)] = value;
                if (owner) {
                    k_out[(size_t)s * QK + hk * (uint)HD + (tid - (uint)HD)] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence: a simdgroup owns state rows sg, sg + NSG, ...;
    //      a lane owns four consecutive key columns of each ----
    GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 6)>::run(
        hv, sg, lane, DS, dstate, dstate_out, qn, kn, vn, outv, decay, beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and the sigmoid output gate:
    //      simdgroup sg owns rows sg, sg + NSG, ... ----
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
            const T z = zrow[(size_t)row * ZS + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(size_t)row * (HV * HD) + hv * (uint)HD + e] = (T)(gate * float(normed));
        }
    }

// END _SOURCE

// MARK: - _SOURCE_STOCK_CONV

    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint bhv = threadgroup_position_in_grid.z;
    const uint b = bhv / (uint)HV;
    const uint hv = bhv % (uint)HV;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per (b, hk) channel
    const size_t row0 = (size_t)b * (size_t)S;
    const size_t st0 = (size_t)b * 3u;
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t ZS = (size_t)zrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];
    const size_t DS = (size_t)dstate_strides[0];

    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup float decay[S];
    threadgroup float beta[S];

    #define GDN_STREAM(t, g) ((t) < 3 ? (float)state[((st0 + (size_t)(t)) * (size_t)C + (g)) * SS] : (float)xnew[(row0 + (size_t)((t) - 3)) * XS + (g)])

    // ---- stock depthwise conv1d (rounded to T) + live nn.silu table ----
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const float w0 = (float)cw[g * 4 + 0];
        const float w1 = (float)cw[g * 4 + 1];
        const float w2 = (float)cw[g * 4 + 2];
        const float w3 = (float)cw[g * 4 + 3];
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            acc = metal::fma(GDN_STREAM(s + 0, g), w0, acc);
            acc = metal::fma(GDN_STREAM(s + 1, g), w1, acc);
            acc = metal::fma(GDN_STREAM(s + 2, g), w2, acc);
            acc = metal::fma(GDN_STREAM(s + 3, g), w3, acc);
            const T conv = (T)acc;
#if USE_INLINE_SILU
            const T sv = gdn_rows_silu(conv);
#else
            const T sv = silu_table[as_type<ushort>(conv)];
#endif
            if (i < (uint)HD) {
                qn[s * HD + i] = sv;
            } else if (i < 2u * (uint)HD) {
                kn[s * HD + (i - (uint)HD)] = sv;
            } else {
                vn[s * HD + (i - 2u * (uint)HD)] = sv;
                v_out[(row0 + (size_t)s) * (size_t)(C - 2 * QK) + (g - 2u * (uint)QK)] = sv;
            }
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[(st0 + 0u) * (size_t)C + g] = (T)GDN_STREAM(S + 0, g);
            state_out[(st0 + 1u) * (size_t)C + g] = (T)GDN_STREAM(S + 1, g);
            state_out[(st0 + 2u) * (size_t)C + g] = (T)GDN_STREAM(S + 2, g);
        }
    }
    #undef GDN_STREAM

    if (tid < (uint)S) {
        const T a = arow[(row0 + (size_t)tid) * AS + hv];
        const T bv = brow[(row0 + (size_t)tid) * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(bv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- exact MLX row_reduce_simple L2-norm over HD=128 (1 SG per (row, Q/K)) ----
    const T q_scale = (T)inv_scale;
    for (uint vec = sg; vec < 2u * (uint)S; vec += (uint)NSG) {
        const bool is_q = (vec < (uint)S);
        const uint s = is_q ? vec : (vec - (uint)S);
        threadgroup T* buf = is_q ? (qn + s * (uint)HD) : (kn + s * (uint)HD);
        float vals[4];
        float part = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            const float v = float(buf[4u * lane + j]);
            vals[j] = v;
            const float sq = v * v;
            part = sq + part;
        }
        const float total = simd_sum(part);
        const float inv = metal::precise::rsqrt(total + 1e-6f);
        if (is_q) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = q_scale * (T)(vals[j] * inv);
                buf[e] = value;
                if (owner) {
                    q_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + e] = value;
                }
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = (T)(vals[j] * inv);
                buf[e] = value;
                if (owner) {
                    k_out[(row0 + (size_t)s) * (size_t)QK + hk * (uint)HD + e] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence (identical arithmetic order to _SOURCE) ----
    GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 6)>::run(
        bhv, sg, lane, DS, dstate, dstate_out, qn, kn, vn, outv, decay, beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and the sigmoid output gate ----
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
            const T z = zrow[(row0 + (size_t)row) * ZS + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(row0 + (size_t)row) * (size_t)(HV * HD) + hv * (uint)HD + e] = (T)(gate * float(normed));
        }
    }

// END _SOURCE_STOCK_CONV
