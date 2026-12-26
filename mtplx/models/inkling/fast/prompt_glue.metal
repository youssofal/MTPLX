// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_glue.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _COMMON_HEADER

inline float mtplx_sq4(float4 v) {
    float acc = 0.0f;
    acc += v.x * v.x;
    acc += v.y * v.y;
    acc += v.z * v.z;
    acc += v.w * v.w;
    return acc;
}

inline void mtplx_share_four(thread float (&slot)[4]) {
    float top = -FLT_MAX;
    for (uint k = 0u; k < 4u; ++k) {
        top = slot[k] > top ? slot[k] : top;
    }
    top = simd_max(top);
    float mass = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        slot[k] = metal::fast::exp(slot[k] - top);
        mass = mass + slot[k];
    }
    const float inv = 1.0f / simd_sum(mass);
    for (uint k = 0u; k < 4u; ++k) {
        slot[k] = slot[k] * inv;
    }
}

template <typename E>
inline bool mtplx_aligned4(const device E* ptr) {
    return (reinterpret_cast<ulong>(const_cast<device E*>(ptr)) & (ulong(alignof(vec<E, 4>)) - 1ul)) == 0ul;
}

template <typename E>
inline vec<E, 4> mtplx_load4_raw(const device E* row, uint col) {
    return *reinterpret_cast<const device vec<E, 4>*>(row + col);
}

template <typename E>
inline float4 mtplx_load4_f32(const device E* row, uint col) {
    const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(row + col);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

template <typename E>
inline float4 mtplx_load4_strided_f32(const device E* base, size_t row_off, uint col, int64_t col_stride) {
    if (col_stride == 1) {
        const device E* ptr = base + row_off + size_t(col);
        if (mtplx_aligned4(ptr)) {
            const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(ptr);
            return float4(float(v.x), float(v.y), float(v.z), float(v.w));
        }
        return float4(
            static_cast<float>(ptr[0]),
            static_cast<float>(ptr[1]),
            static_cast<float>(ptr[2]),
            static_cast<float>(ptr[3]));
    }
    const size_t cs = size_t(col_stride);
    return float4(
        static_cast<float>(base[row_off + size_t(col) * cs]),
        static_cast<float>(base[row_off + size_t(col + 1u) * cs]),
        static_cast<float>(base[row_off + size_t(col + 2u) * cs]),
        static_cast<float>(base[row_off + size_t(col + 3u) * cs]));
}

template <uint SIZE>
struct MtplxLoadConvW4 {
    static inline void load(const device float* weight, int64_t ws0, int64_t ws1, uint c0,
                            thread float4 (&w)[SIZE]) {
        if (ws1 == 1) {
            for (uint j = 0u; j < SIZE; ++j) {
                const device float* ptr = weight + size_t(j) * size_t(ws0) + size_t(c0);
                if (mtplx_aligned4(ptr)) {
                    w[j] = *reinterpret_cast<const device float4*>(ptr);
                } else {
                    w[j] = float4(ptr[0], ptr[1], ptr[2], ptr[3]);
                }
            }
        } else {
            for (uint j = 0u; j < SIZE; ++j) {
                w[j] = float4(
                    weight[size_t(j) * size_t(ws0) + size_t(c0) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 1u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 2u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 3u) * size_t(ws1)]);
            }
        }
    }
};

template <>
struct MtplxLoadConvW4<4u> {
    static inline void load(const device float* weight, int64_t ws0, int64_t ws1, uint c0,
                            thread float4 (&w)[4u]) {
        if (ws1 == 1) {
            for (uint j = 0u; j < 4u; ++j) {
                const device float* ptr = weight + size_t(j) * size_t(ws0) + size_t(c0);
                if (mtplx_aligned4(ptr)) {
                    w[j] = *reinterpret_cast<const device float4*>(ptr);
                } else {
                    w[j] = float4(ptr[0], ptr[1], ptr[2], ptr[3]);
                }
            }
        } else if (ws0 == 1 && ws1 == 4) {
            const device float* p0 = weight + size_t(c0) * 4ul;
            if (mtplx_aligned4(p0)) {
                const float4 ch0 = *reinterpret_cast<const device float4*>(p0);
                const float4 ch1 = *reinterpret_cast<const device float4*>(p0 + 4ul);
                const float4 ch2 = *reinterpret_cast<const device float4*>(p0 + 8ul);
                const float4 ch3 = *reinterpret_cast<const device float4*>(p0 + 12ul);
                w[0] = float4(ch0.x, ch1.x, ch2.x, ch3.x);
                w[1] = float4(ch0.y, ch1.y, ch2.y, ch3.y);
                w[2] = float4(ch0.z, ch1.z, ch2.z, ch3.z);
                w[3] = float4(ch0.w, ch1.w, ch2.w, ch3.w);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    w[j] = float4(
                        weight[size_t(j) + size_t(c0) * 4ul],
                        weight[size_t(j) + size_t(c0 + 1u) * 4ul],
                        weight[size_t(j) + size_t(c0 + 2u) * 4ul],
                        weight[size_t(j) + size_t(c0 + 3u) * 4ul]);
                }
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                w[j] = float4(
                    weight[size_t(j) * size_t(ws0) + size_t(c0) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 1u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 2u) * size_t(ws1)],
                    weight[size_t(j) * size_t(ws0) + size_t(c0 + 3u) * size_t(ws1)]);
            }
        }
    }
};

// END _COMMON_HEADER

// MARK: - INPUT_NORM_NOREAD

    // Layer 0 read-free input RMS norm: 192 threads at D=2304 (6 simdgroups x 3 chunks, <= 256),
    // 1 barrier total, coalesced float4/vec4 loads and vec<T16,4> stores, bit-identical to MLX.
    constexpr uint NG = uint(D) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));

    threadgroup float totals[32];
    const device PT* prow = partial + size_t(r) * uint(D);
    float4 xv[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            xv[k] = mtplx_load4_f32(prow, col);
            const float acc = simd_sum(mtplx_sq4(xv[k]));
            if (lane == 0u) {
                totals[g] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < NG ? totals[lane] : 0.0f);
    const float iv = metal::precise::rsqrt(total / float(D) + eps);
    device T16* dst = out + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 gv = mtplx_load4_f32(gain, col);
            const vec<T16, 4> y(
                static_cast<T16>(gv.x * (xv[k].x * iv)),
                static_cast<T16>(gv.y * (xv[k].y * iv)),
                static_cast<T16>(gv.z * (xv[k].z * iv)),
                static_cast<T16>(gv.w * (xv[k].w * iv)));
            *reinterpret_cast<device vec<T16, 4>*>(dst + col) = y;
        }
    }

// END INPUT_NORM_NOREAD

// MARK: - INPUT_NORM

    // Depth-read + input RMS norm: 256 threads (8 simdgroups == 8 bn8 slices), single DRAM read
    // kept in compact vec<T16,4>/vec<PT,4> registers across RMS -> exact bn8 gemv -> register
    // share_four softmax -> exact gemv_t mix -> output RMS with gain -> coalesced vec<T16,4> store
    // (3 barriers total, 8 buffers, 800 B threadgroup memory).
    constexpr uint NG = uint(D) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    constexpr uint NC = (uint(S) > 1u) ? (uint(S) - 1u) : 1u;
    constexpr uint LEFT = uint(D) % 1024u;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    if (S == 1) {
        (void)c0;
        (void)c1;
        (void)c2;
        (void)c3;
    }

    threadgroup float totals[S][32];
    threadgroup float dots[S][8];

    vec<T16, 4> xc[NC][CHUNKS];
    vec<PT, 4> xp[CHUNKS];
    const device PT* prow = partial + size_t(r) * uint(D);

    // 1. Single coalesced pass over all S sources + MLX rms_single_row partials.
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            if (S > 1) {
                for (uint s = 0u; s < uint(S) - 1u; ++s) {
                    const device T16* crow = (s == 0u ? c0 : (s == 1u ? c1 : (s == 2u ? c2 : c3)))
                                             + size_t(r) * uint(D);
                    const vec<T16, 4> raw = mtplx_load4_raw(crow, col);
                    xc[s][k] = raw;
                    const float4 fv(float(raw.x), float(raw.y), float(raw.z), float(raw.w));
                    const float acc = simd_sum(mtplx_sq4(fv));
                    if (lane == 0u) {
                        totals[s][g] = acc;
                    }
                }
            }
            const vec<PT, 4> praw = mtplx_load4_raw(prow, col);
            xp[k] = praw;
            const float4 pfv(float(praw.x), float(praw.y), float(praw.z), float(praw.w));
            const float pacc = simd_sum(mtplx_sq4(pfv));
            if (lane == 0u) {
                totals[S - 1][g] = pacc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv[S];
    for (uint s = 0u; s < uint(S); ++s) {
        const float total = simd_sum(lane < NG ? totals[s][lane] : 0.0f);
        inv[s] = metal::precise::rsqrt(total / float(D) + eps);
    }

    // 2. Exact MLX 1-query bn8 gemv (NSG == 8 -> sg is slice 0..7, k is 1024-col block).
    float p[S];
    for (uint s = 0u; s < uint(S); ++s) {
        p[s] = 0.0f;
    }
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 qv = mtplx_load4_f32(queries, col);
            if (S > 1) {
                for (uint s = 0u; s < uint(S) - 1u; ++s) {
                    const float is = inv[s];
                    const vec<T16, 4> raw = xc[s][k];
                    const float4 fv(float(raw.x), float(raw.y), float(raw.z), float(raw.w));
                    for (uint co = 0u; co < 4u; ++co) {
                        const float key = 1.0f * (fv[co] * is);
                        p[s] += key * qv[co];
                    }
                }
            }
            {
                const float is = inv[S - 1];
                const vec<PT, 4> praw = xp[k];
                const float4 fv(float(praw.x), float(praw.y), float(praw.z), float(praw.w));
                for (uint co = 0u; co < 4u; ++co) {
                    const float key = 1.0f * (fv[co] * is);
                    p[S - 1] += key * qv[co];
                }
            }
        } else if (LEFT > 0u) {
            for (uint s = 0u; s < uint(S); ++s) {
                for (uint co = 0u; co < 4u; ++co) {
                    p[s] += 0.0f * 0.0f;
                }
            }
        }
    }
    for (uint s = 0u; s < uint(S); ++s) {
        for (ushort hop = 16u; hop != 0u; hop /= 2u) {
            p[s] += simd_shuffle_down(p[s], hop);
        }
        if (lane == 0u) {
            dots[s][sg] = p[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact share_four softmax in every simdgroup (eliminates the post-softmax barrier).
    float slot[4];
    for (uint i = 0u; i < 4u; ++i) {
        const uint s = lane * 4u + i;
        if (s < uint(S)) {
            float score = dots[s][0];
            for (uint v = 1u; v < 8u; ++v) {
                score += dots[s][v];
            }
            slot[i] = score * as_type<float>(uint(SCALE));
        } else {
            slot[i] = -INFINITY;
        }
    }
    mtplx_share_four(slot);
    float prob[S];
    for (uint s = 0u; s < uint(S); ++s) {
        prob[s] = simd_broadcast(slot[s & 3u], ushort(s >> 2u));
    }

    // 4. Exact MLX gemv_t mix + output RMS partials (reusing totals[0] safely after barrier #2).
    float4 mixed[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            float4 mv;
            for (uint i = 0u; i < 4u; ++i) {
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (S > 1) {
                    for (uint s = 0u; s < uint(S) - 1u; ++s) {
                        const float xv = static_cast<float>(xc[s][k][i]);
                        const float key = 1.0f * (xv * inv[s]);
                        v0 += prob[s] * key;
                    }
                }
                {
                    const float xv = static_cast<float>(xp[k][i]);
                    const float key = 1.0f * (xv * inv[S - 1]);
                    if (S <= 4) {
                        v0 += prob[S - 1] * key;
                    } else {
                        v1 += prob[S - 1] * key;
                    }
                }
                const float w0 = v0 + 0.0f;
                const float w1 = v1 + 0.0f;
                const float x0 = w0 + 0.0f;
                const float x1 = w1 + 0.0f;
                mv[i] = x0 + x1;
            }
            mixed[k] = mv;
            const float acc = simd_sum(mtplx_sq4(mv));
            if (lane == 0u) {
                totals[0][g] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Output RMS norm with gain + coalesced vec<T16,4> store.
    const float out_total = simd_sum(lane < NG ? totals[0][lane] : 0.0f);
    const float out_iv = metal::precise::rsqrt(out_total / float(D) + eps);
    device T16* dst = out + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = k * NSG + sg;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 gv = mtplx_load4_f32(gain, col);
            const vec<T16, 4> y(
                static_cast<T16>(gv.x * (mixed[k].x * out_iv)),
                static_cast<T16>(gv.y * (mixed[k].y * out_iv)),
                static_cast<T16>(gv.z * (mixed[k].z * out_iv)),
                static_cast<T16>(gv.w * (mixed[k].w * out_iv)));
            *reinterpret_cast<device vec<T16, 4>*>(dst + col) = y;
        }
    }

// END INPUT_NORM

// MARK: - _CONV_HEADS_BODY

    // Single-launch k_sconv + v_sconv + Q/Rel/K L2 clips + V RMS norm + global tau + 3-row tails.
    // Grid: x = ceil(rows / (NSG * RB)) * (NSG * 32) threads, y = QH + 2 * KH head slots.
    // Threadgroup: (NSG * 32, 1, 1) = 128 threads (4 simdgroups).
    // Each simdgroup slides across RB consecutive rows of one head slot: loads weights/scales once,
    // reads only 1 new row of k_lin/v_lin per step (4x fewer loads), keeps k_conv/v_conv strictly in
    // registers (zero intermediate DRAM round-trip), reads strided projection slices directly (zero
    // hidden MLX copies), and writes fresh float32 conv tails on the final row.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * uint(RB);
    const uint slot = threadgroup_position_in_grid.y;
    const uint rows = uint(qlin_shape[0]);
    if (r0 >= rows) {
        return;
    }
    if (!GLOBAL) {
        (void)offset;
    }
    if (!HAS_KPREV) {
        (void)kprev;
        (void)kprev_strides;
    }
    if (!HAS_VPREV) {
        (void)vprev;
        (void)vprev_strides;
    }

    if (slot < uint(QH)) {
        const uint h = slot;
        const int64_t qs0 = qlin_strides[0];
        const int64_t qs1 = qlin_strides[1];
        const int64_t rs0 = rlin_strides[0];
        const int64_t rs1 = rlin_strides[1];
        const float4 qscale_v = mtplx_load4_f32(qscale, h * uint(HD) + lane * 4u);
        const float qk_lim = as_type<float>(uint(QK_LIMIT));
        const float rel_lim = as_type<float>(uint(REL_LIMIT));
        const float clip_eps = as_type<float>(uint(CLIP_EPS));
        const uint q_col = h * uint(HD) + lane * 4u;
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            float tau = 1.0f;
            if (GLOBAL) {
                const float place = static_cast<float>(int(offset[0]) + int(r) + 1);
                const float over = place / as_type<float>(uint(LOG_FLOOR));
                const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
                tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
            }
            const float4 ql = mtplx_load4_strided_f32(qlin, size_t(r) * size_t(qs0), q_col, qs1);
            float v4[4];
            float part = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                v4[j] = ql[j] * qscale_v[j];
                const float squared = v4[j] * v4[j];
                part = squared + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = qk_lim / (length + clip_eps);
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            vec<T, 4> q_out;
            for (uint j = 0u; j < 4u; ++j) {
                T y = static_cast<T>(v4[j] * factor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                q_out[j] = y;
            }
            *reinterpret_cast<device vec<T, 4>*>(q + (size_t(r) * uint(QH) + h) * uint(HD) + lane * 4u) = q_out;
            if (lane == 0u) {
                float rv[RD];
                float total = 0.0f;
                const size_t r_base = size_t(r) * size_t(rs0);
                for (uint j = 0u; j < uint(RD); ++j) {
                    rv[j] = static_cast<float>(rlin[r_base + size_t(h * uint(RD) + j) * size_t(rs1)])
                            * static_cast<float>(rscale[h * uint(RD) + j]);
                    const float squared = rv[j] * rv[j];
                    total = squared + total;
                }
                const float rlength = metal::precise::sqrt(total);
                const float rratio = rel_lim / (rlength + clip_eps);
                const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
                for (uint j = 0u; j < uint(RD); ++j) {
                    T y = static_cast<T>(rv[j] * rfactor);
                    if (GLOBAL) {
                        y = static_cast<T>(static_cast<float>(y) * tau);
                    }
                    rel[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
                }
            }
        }
        return;
    }

    constexpr uint keep = uint(SIZE) - 1u;
    const float div = as_type<float>(uint(DIVISOR));

    if (slot < uint(QH + KH)) {
        const uint h = slot - uint(QH);
        const uint c0 = h * uint(HD) + lane * 4u;
        const int64_t ks0 = klin_strides[0];
        const int64_t ks1 = klin_strides[1];
        float4 w[SIZE];
        MtplxLoadConvW4<uint(SIZE)>::load(kw, kw_strides[0], kw_strides[1], c0, w);

        float4 hist[SIZE];
        for (uint j = 0u; j < keep; ++j) {
            const uint i = r0 + j;
            if (i < keep) {
                if (HAS_KPREV) {
                    hist[j] = mtplx_load4_strided_f32(
                        kprev, size_t(i) * size_t(kprev_strides[0]), c0, kprev_strides[1]);
                } else {
                    hist[j] = float4(0.0f);
                }
            } else {
                hist[j] = mtplx_load4_strided_f32(klin, size_t(i - keep) * size_t(ks0), c0, ks1);
            }
        }

        const float qk_lim = as_type<float>(uint(QK_LIMIT));
        const float clip_eps = as_type<float>(uint(CLIP_EPS));
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            hist[keep] = mtplx_load4_strided_f32(klin, size_t(r) * size_t(ks0), c0, ks1);
            float4 acc = float4(0.0f);
            /*K_CONV_ACC*/
            float v4[4];
            float part = 0.0f;
            for (uint e = 0u; e < 4u; ++e) {
                const float total = hist[keep][e] + acc[e];
                const float value = total / div;
                const float kc_val = static_cast<float>(static_cast<T>(value));
                v4[e] = kc_val;
                const float squared = kc_val * kc_val;
                part = squared + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = qk_lim / (length + clip_eps);
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            const vec<T, 4> k_out(
                static_cast<T>(v4[0] * factor),
                static_cast<T>(v4[1] * factor),
                static_cast<T>(v4[2] * factor),
                static_cast<T>(v4[3] * factor));
            *reinterpret_cast<device vec<T, 4>*>(k + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = k_out;
            if (r + 1u == rows) {
                for (uint tr = 0u; tr < keep; ++tr) {
                    *reinterpret_cast<device float4*>(ktail + size_t(tr) * uint(KH * HD) + c0) = hist[tr + 1u];
                }
            }
            for (uint j = 0u; j < keep; ++j) {
                hist[j] = hist[j + 1u];
            }
        }
    } else {
        const uint h = slot - uint(QH + KH);
        const uint c0 = h * uint(HD) + lane * 4u;
        const int64_t vs0 = vlin_strides[0];
        const int64_t vs1 = vlin_strides[1];
        float4 w[SIZE];
        MtplxLoadConvW4<uint(SIZE)>::load(vw, vw_strides[0], vw_strides[1], c0, w);

        float4 hist[SIZE];
        for (uint j = 0u; j < keep; ++j) {
            const uint i = r0 + j;
            if (i < keep) {
                if (HAS_VPREV) {
                    hist[j] = mtplx_load4_strided_f32(
                        vprev, size_t(i) * size_t(vprev_strides[0]), c0, vprev_strides[1]);
                } else {
                    hist[j] = float4(0.0f);
                }
            } else {
                hist[j] = mtplx_load4_strided_f32(vlin, size_t(i - keep) * size_t(vs0), c0, vs1);
            }
        }

        const float norm_eps = as_type<float>(uint(NORM_EPS));
        for (uint step = 0u; step < uint(RB); ++step) {
            const uint r = r0 + step;
            if (r >= rows) {
                break;
            }
            hist[keep] = mtplx_load4_strided_f32(vlin, size_t(r) * size_t(vs0), c0, vs1);
            float4 acc = float4(0.0f);
            /*V_CONV_ACC*/
            float v4[4];
            float sum_sq = 0.0f;
            for (uint e = 0u; e < 4u; ++e) {
                const float total = hist[keep][e] + acc[e];
                const float value = total / div;
                const float vc_val = static_cast<float>(static_cast<T>(value));
                v4[e] = vc_val;
                sum_sq += vc_val * vc_val;
            }
            const float inverse = VNORM
                ? metal::precise::rsqrt(simd_sum(sum_sq) / float(HD) + norm_eps)
                : 1.0f;
            const vec<T, 4> v_out(
                VNORM ? static_cast<T>(v4[0] * inverse) : static_cast<T>(v4[0]),
                VNORM ? static_cast<T>(v4[1] * inverse) : static_cast<T>(v4[1]),
                VNORM ? static_cast<T>(v4[2] * inverse) : static_cast<T>(v4[2]),
                VNORM ? static_cast<T>(v4[3] * inverse) : static_cast<T>(v4[3]));
            *reinterpret_cast<device vec<T, 4>*>(v + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = v_out;
            if (r + 1u == rows) {
                for (uint tr = 0u; tr < keep; ++tr) {
                    *reinterpret_cast<device float4*>(vtail + size_t(tr) * uint(KH * HD) + c0) = hist[tr + 1u];
                }
            }
            for (uint j = 0u; j < keep; ++j) {
                hist[j] = hist[j + 1u];
            }
        }
    }

// END _CONV_HEADS_BODY

// MARK: - _SHORT_CONV_BODY

    // Coalesced vec<T,4>/float4 sliding-window static short convolution (+ optional residual add)
    // and fresh float32 3-row tail in one launch.
    // Each thread owns 4 consecutive channels c0..c0+3 and slides across RB consecutive rows:
    // weights loaded once via aligned float4 (both col-major [1,4] and row-major [W,1]), 1 vec4
    // load of x per row (4x fewer loads than scalar), coalesced vec<U,4> stores, 128 threads/TG.
    const uint col4 = thread_position_in_grid.x;
    const uint width = uint(x_shape[1]);
    const uint w4 = width >> 2u;
    const uint rows = uint(x_shape[0]);
    const uint r0 = thread_position_in_grid.y * uint(RB);
    if (col4 >= w4 || r0 >= rows) {
        return;
    }
    const uint c0 = col4 << 2u;
    constexpr uint keep = uint(SIZE) - 1u;
    const int64_t xs0 = x_strides[0];
    const int64_t xs1 = x_strides[1];

    float4 w[SIZE];
    MtplxLoadConvW4<uint(SIZE)>::load(weight, weight_strides[0], weight_strides[1], c0, w);

    float4 hist[SIZE];
    if (!HAS_PREV) {
        (void)prev;
        (void)prev_strides;
    }
    for (uint j = 0u; j < keep; ++j) {
        const uint i = r0 + j;
        if (i < keep) {
            if (HAS_PREV) {
                hist[j] = mtplx_load4_strided_f32(
                    prev, size_t(i) * size_t(prev_strides[0]), c0, prev_strides[1]);
            } else {
                hist[j] = float4(0.0f);
            }
        } else {
            hist[j] = mtplx_load4_strided_f32(x, size_t(i - keep) * size_t(xs0), c0, xs1);
        }
    }

    const float div = as_type<float>(uint(DIVISOR));
    for (uint step = 0u; step < uint(RB); ++step) {
        const uint r = r0 + step;
        if (r >= rows) {
            break;
        }
        hist[keep] = mtplx_load4_strided_f32(x, size_t(r) * size_t(xs0), c0, xs1);
        float4 acc = float4(0.0f);
        if (FORM == 0) {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                for (uint e = 0u; e < 4u; ++e) {
                    acc[e] += hist[j][e] * w[j][e];
                }
            }
        } else {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                for (uint e = 0u; e < 4u; ++e) {
                    acc[e] = metal::fma(hist[j][e], w[j][e], acc[e]);
                }
            }
        }
        vec<U, 4> out_v;
        /*SHORT_CONV_OUT*/
        *reinterpret_cast<device vec<U, 4>*>(out + size_t(r) * size_t(width) + size_t(c0)) = out_v;
        if (r + 1u == rows) {
            for (uint tr = 0u; tr < keep; ++tr) {
                *reinterpret_cast<device float4*>(tail + size_t(tr) * size_t(width) + size_t(c0)) = hist[tr + 1u];
            }
        }
        for (uint j = 0u; j < keep; ++j) {
            hist[j] = hist[j + 1u];
        }
    }

// END _SHORT_CONV_BODY

// MARK: - _SHORT_CONV_RESIDUAL_OUT

        float4 add_v = float4(0.0f);
        if (HAS_ADD) {
            add_v = mtplx_load4_strided_f32(add, size_t(r) * size_t(add_strides[0]), c0, add_strides[1]);
        } else {
            (void)add;
            (void)add_strides;
        }
        for (uint e = 0u; e < 4u; ++e) {
            const float total = hist[keep][e] + acc[e];
            const float value = total / div;
            float joined = static_cast<float>(static_cast<T>(value));
            if (HAS_ADD) {
                joined = joined + add_v[e];
            }
            out_v[e] = static_cast<U>(joined);
        }

// END _SHORT_CONV_RESIDUAL_OUT

// MARK: - HEADS

    // T: the stream's type; QH query heads, KH key heads, HD head width, RD relative width;
    // GLOBAL: the position scale applies; VNORM: the values are normed. One simdgroup a row
    // and head slot (query heads, then key heads, then value heads); lane l owns columns 4l .. 4l + 3.
    // Reads strided projection slices directly (ensure_row_contiguous=False) with coalesced vec4 I/O.
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint slots = uint(QH + 2 * KH);
    const uint rows = uint(qlin_shape[0]);
    if (unit >= rows * slots) {
        return;
    }
    const uint r = unit / slots;
    const uint slot = unit % slots;
    float tau = 1.0f;
    if (GLOBAL) {
        // the prompt path's arange(rows) + offset + 1 in int32, over the floor, at least 1, its log
        const float place = static_cast<float>(int(offset[0]) + int(r) + 1);
        const float over = place / as_type<float>(uint(LOG_FLOOR));
        const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
    } else {
        (void)offset;
    }
    if (slot < uint(QH + KH)) {
        // A clipped head: (scaled) values, their squares summed four a lane then across the simdgroup (the
        // library's row reduction over 128), precise square root, the limit over it, at most one.
        const bool query = slot < uint(QH);
        const uint h = query ? slot : slot - uint(QH);
        float4 raw;
        if (query) {
            const float4 ql = mtplx_load4_strided_f32(
                qlin, size_t(r) * size_t(qlin_strides[0]), h * uint(HD) + lane * 4u, qlin_strides[1]);
            const float4 qs = mtplx_load4_f32(qscale, h * uint(HD) + lane * 4u);
            raw = ql * qs;
        } else {
            raw = mtplx_load4_strided_f32(
                kc, size_t(r) * size_t(kc_strides[0]), h * uint(HD) + lane * 4u, kc_strides[1]);
        }
        float v4[4];
        float part = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            v4[j] = raw[j];
            const float squared = v4[j] * v4[j];
            part = squared + part;
        }
        const float length = metal::precise::sqrt(simd_sum(part));
        const float ratio = as_type<float>(uint(QK_LIMIT)) / (length + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        vec<T, 4> out_v;
        for (uint j = 0u; j < 4u; ++j) {
            T y = static_cast<T>(v4[j] * factor);
            if (query) {
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
            }
            out_v[j] = y;
        }
        if (query) {
            *reinterpret_cast<device vec<T, 4>*>(q + (size_t(r) * uint(QH) + h) * uint(HD) + lane * 4u) = out_v;
        } else {
            *reinterpret_cast<device vec<T, 4>*>(k + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = out_v;
        }
        if (query && lane == 0u) {
            // The relative head (RD wide): one thread sums its squares in order (the library's small row).
            float rv[RD];
            float total = 0.0f;
            const size_t r_base = size_t(r) * size_t(rlin_strides[0]);
            const size_t r_cs = size_t(rlin_strides[1]);
            for (uint j = 0u; j < uint(RD); ++j) {
                rv[j] = static_cast<float>(rlin[r_base + size_t(h * uint(RD) + j) * r_cs])
                        * static_cast<float>(rscale[h * uint(RD) + j]);
                const float squared = rv[j] * rv[j];
                total = squared + total;
            }
            const float rlength = metal::precise::sqrt(total);
            const float rratio = as_type<float>(uint(REL_LIMIT)) / (rlength + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0u; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else {
        // A value head: its root mean square over 128 (four a lane fused-added from zero, then the simdgroup),
        // precise reciprocal square root, or the values as they are.
        const uint h = slot - uint(QH + KH);
        const float4 raw = mtplx_load4_strided_f32(
            vc, size_t(r) * size_t(vc_strides[0]), h * uint(HD) + lane * 4u, vc_strides[1]);
        float v4[4];
        float acc = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            v4[j] = raw[j];
            acc += v4[j] * v4[j];
        }
        const float inverse = VNORM
            ? metal::precise::rsqrt(simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS)))
            : 1.0f;
        const vec<T, 4> v_out(
            VNORM ? static_cast<T>(v4[0] * inverse) : static_cast<T>(v4[0]),
            VNORM ? static_cast<T>(v4[1] * inverse) : static_cast<T>(v4[1]),
            VNORM ? static_cast<T>(v4[2] * inverse) : static_cast<T>(v4[2]),
            VNORM ? static_cast<T>(v4[3] * inverse) : static_cast<T>(v4[3]));
        *reinterpret_cast<device vec<T, 4>*>(v + (size_t(r) * uint(KH) + h) * uint(HD) + lane * 4u) = v_out;
    }

// END HEADS

// MARK: - GATE

    // x[r, c] = T(float(h[0, head, r, d]) * sigmoid(float(g[0, r, c]))), c = head * HD + d: Layer.attention's
    // `(h.astype(float32) * sigmoid(gate_lin.astype(float32))).astype(h.dtype)` with h read where attend left it
    // (heads first, at its own strides), so neither the transpose's copy nor the casts are written.
    const uint idx = thread_position_in_grid.x;
    const uint rows = uint(g_shape[1]);
    const uint width = uint(QH * HD);
    if (idx >= rows * width)
        return;
    const uint r = idx / width;
    const uint c = idx - r * width;
    const uint head = c / uint(HD);
    const uint d = c - head * uint(HD);
    const float z = float(g[size_t(r) * g_strides[1] + size_t(c) * g_strides[2]]);
    const float y = 1 / (1 + metal::precise::exp(metal::abs(z)));
    const float open = (z < 0) ? y : 1 - y;
    const float value = float(h[size_t(head) * h_strides[1] + size_t(r) * h_strides[2] + size_t(d) * h_strides[3]]);
    x[idx] = static_cast<T>(value * open);

// END GATE
