// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of fast_verify.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _TREE_SHORT_CONV_SOURCE

    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint C = uint(x_shape[2]);
    const uint W = uint(x_shape[1]);
    if (c >= C || r >= W) return;

    constexpr uint keep = uint(SIZE - 1);
    const float x_cur = static_cast<float>(x[b * x_strides[0] + r * x_strides[1] + c * x_strides[2]]);

    float acc = 0.0f;
    if (DYNAMIC) {
        const uint head = c / (C / uint(HEADS));
        for (uint lag = 0; lag < uint(SIZE); ++lag) {
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            float h_val;
            if (idx < int(keep)) {
                if (HAS_PREV) {
                    h_val = prev[b * prev_strides[0] + uint(idx) * prev_strides[1] + c * prev_strides[2]];
                } else {
                    h_val = 0.0f;
                }
            } else {
                h_val = static_cast<float>(
                    x[b * x_strides[0] + uint(idx - int(keep)) * x_strides[1] + c * x_strides[2]]
                );
            }
            const float offset = static_cast<float>(
                change[b * change_strides[0] + r * change_strides[1] + (head * uint(SIZE) + lag) * change_strides[2]]
            );
            const float coeff = weight[lag * weight_strides[0] + c * weight_strides[1]] + offset;
            const float product = h_val * coeff;
            acc = acc + product;
        }
    } else {
        // Static: oldest tap first (j = 0 .. SIZE - 1, lag = SIZE - 1 - j), exact match to short_conv.
        for (uint j = 0; j < uint(SIZE); ++j) {
            const uint lag = uint(SIZE - 1) - j;
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            float h_val;
            if (idx < int(keep)) {
                if (HAS_PREV) {
                    h_val = prev[b * prev_strides[0] + uint(idx) * prev_strides[1] + c * prev_strides[2]];
                } else {
                    h_val = 0.0f;
                }
            } else {
                h_val = static_cast<float>(
                    x[b * x_strides[0] + uint(idx - int(keep)) * x_strides[1] + c * x_strides[2]]
                );
            }
            const float w_val = weight[j * weight_strides[0] + c * weight_strides[1]];
            if (FORM == 0) {
                acc += h_val * w_val;
            } else {
                acc = metal::fma(h_val, w_val, acc);
            }
        }
    }

    const float value = (x_cur + acc) / as_type<float>(uint(DIVISOR));
    const T conv_t = static_cast<T>(value);
    const size_t out_at = (size_t(b) * size_t(W) + size_t(r)) * size_t(C) + size_t(c);
    if (OUT_RESIDUAL) {
        float joined = static_cast<float>(conv_t);
        if (HAS_ADD) {
            joined = joined + static_cast<float>(add[b * add_strides[0] + r * add_strides[1] + c * add_strides[2]]);
        }
        out[out_at] = static_cast<U>(joined);
    } else {
        out[out_at] = static_cast<U>(conv_t);
    }

    if (WRITE_HIST) {
        const size_t hist_rows = size_t(keep + W);
        if (r == 0u) {
            for (uint t = 0; t < keep; ++t) {
                float pv = 0.0f;
                if (HAS_PREV) {
                    pv = prev[b * prev_strides[0] + t * prev_strides[1] + c * prev_strides[2]];
                }
                hist[(size_t(b) * hist_rows + size_t(t)) * size_t(C) + size_t(c)] = pv;
            }
        }
        hist[(size_t(b) * hist_rows + size_t(keep + r)) * size_t(C) + size_t(c)] = x_cur;
    } else {
        hist[out_at] = x_cur;
    }

// END _TREE_SHORT_CONV_SOURCE

// MARK: - _TREE_HEADS_PREP_SOURCE

    // Grid: x = (QH + 2 * KH) * 32, y = W; Threadgroup = (32, 1, 1).
    // One simdgroup per (head_unit, tree_row). Reads 3D strided (1, W, C) inputs and native-dtype
    // q_scale/r_scale directly with zero copy or cast launches!
    const uint unit = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint W = uint(q_in_shape[1]);
    if (r >= W) return;

    constexpr uint DPT = uint(HD) / 32u;
    float tau = 1.0f;
    if (GLOBAL) {
        const float p = static_cast<float>(int(pos[0]) + depths[r * depths_strides[0]] + 1);
        const float d = p / as_type<float>(uint(LOG_FLOOR));
        const float m = (d > 1.0f) ? d : 1.0f;
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(m);
    }

    if (unit < uint(QH)) {
        const uint h = unit;
        float val[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            const float x = static_cast<float>(
                q_in[r * q_in_strides[1] + (h * uint(HD) + d) * q_in_strides[2]]
            );
            const float sc = static_cast<float>(
                q_scale[h * q_scale_strides[0] + d * q_scale_strides[1]]
            );
            val[j] = x * sc;
            sq += val[j] * val[j];
        }
        const float norm = metal::precise::sqrt(simd_sum(sq));
        const float ratio = as_type<float>(uint(QK_CLIP)) / (norm + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            T y = static_cast<T>(val[j] * factor);
            if (GLOBAL) {
                y = static_cast<T>(static_cast<float>(y) * tau);
            }
            q_out[(size_t(r) * uint(QH) + h) * uint(HD) + d] = y;
        }
        if (lane == 0u) {
            float rv[RD];
            float rsq = 0.0f;
            for (uint j = 0; j < uint(RD); ++j) {
                const float x = static_cast<float>(
                    r_in[r * r_in_strides[1] + (h * uint(RD) + j) * r_in_strides[2]]
                );
                const float sc = static_cast<float>(
                    r_scale[h * r_scale_strides[0] + j * r_scale_strides[1]]
                );
                rv[j] = x * sc;
                rsq += rv[j] * rv[j];
            }
            const float rnorm = metal::precise::sqrt(rsq);
            const float rratio = as_type<float>(uint(REL_CLIP)) / (rnorm + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel_out[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else if (unit < uint(QH + KH)) {
        const uint g = unit - uint(QH);
        float kv[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            kv[j] = static_cast<float>(
                k_in[r * k_in_strides[1] + (g * uint(HD) + d) * k_in_strides[2]]
            );
            sq += kv[j] * kv[j];
        }
        const float norm = metal::precise::sqrt(simd_sum(sq));
        const float ratio = as_type<float>(uint(QK_CLIP)) / (norm + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            k_out[(size_t(g) * size_t(W) + size_t(r)) * uint(HD) + d] = static_cast<T>(kv[j] * factor);
        }
    } else {
        const uint g = unit - uint(QH + KH);
        float vv[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            vv[j] = static_cast<float>(
                v_in[r * v_in_strides[1] + (g * uint(HD) + d) * v_in_strides[2]]
            );
            sq += vv[j] * vv[j];
        }
        float inv = 1.0f;
        if (VNORM) {
            const float total = simd_sum(sq);
            inv = metal::precise::rsqrt(total / float(HD) + as_type<float>(uint(NORM_EPS)));
        }
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            v_out[(size_t(g) * size_t(W) + size_t(r)) * uint(HD) + d] = static_cast<T>(vv[j] * inv);
        }
    }

// END _TREE_HEADS_PREP_SOURCE

// MARK: - _TREE_LOAD_X4_HEADER

inline void tree_load_x4(const device bfloat16_t* ptr, thread float* out) {
    const uint2 b_ = *reinterpret_cast<const device uint2*>(ptr);
    out[0] = as_type<float>(b_.x << 16);
    out[1] = as_type<float>(b_.x & 0xffff0000u);
    out[2] = as_type<float>(b_.y << 16);
    out[3] = as_type<float>(b_.y & 0xffff0000u);
}

inline void tree_load_x4(const device half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const device half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}

inline void tree_load_x4(const device float* ptr, thread float* out) {
    const float4 f_ = *reinterpret_cast<const device float4*>(ptr);
    out[0] = f_.x;
    out[1] = f_.y;
    out[2] = f_.z;
    out[3] = f_.w;
}

inline void tree_load_x4_tg(const threadgroup bfloat16_t* ptr, thread float* out) {
    const uint2 b_ = *reinterpret_cast<const threadgroup uint2*>(ptr);
    out[0] = as_type<float>(b_.x << 16);
    out[1] = as_type<float>(b_.x & 0xffff0000u);
    out[2] = as_type<float>(b_.y << 16);
    out[3] = as_type<float>(b_.y & 0xffff0000u);
}

inline void tree_load_x4_tg(const threadgroup half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const threadgroup half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}

inline void tree_load_x4_tg(const threadgroup float* ptr, thread float* out) {
    const float4 f_ = *reinterpret_cast<const threadgroup float4*>(ptr);
    out[0] = f_.x;
    out[1] = f_.y;
    out[2] = f_.z;
    out[3] = f_.w;
}

// END _TREE_LOAD_X4_HEADER

// MARK: - _TREE_PROJECT_HEADER

template <typename H>
inline void tp_lane_round(const float xv[8], thread H* v) {
    for (uint t = 0; t < 8u; ++t) v[t] = static_cast<H>(xv[t]);
}

template <typename H>
inline float tp_lane_take(const float xv[8], thread float* xt, uint bits) {
    H v[8];
    tp_lane_round(xv, v);
    return bits == 4u ? affine_lane::take<8, 4>(v, xt) : affine_lane::take<8, 8>(v, xt);
}

template <typename H>
inline float tp_lane_total(const float xv[8], uint bits) {
    H v[8];
    tp_lane_round(xv, v);
    return bits == 4u ? affine_lane::total<8, 4>(v) : affine_lane::total<8, 8>(v);
}

template <typename H>
inline void tp_lane_scaled(const float xv[8], thread float* xt, uint bits) {
    H v[8];
    tp_lane_round(xv, v);
    if (bits == 4u) {
        affine_lane::scaled<8, 4>(v, xt);
    } else {
        affine_lane::scaled<8, 8>(v, xt);
    }
}

inline void tp_lane_unpack(const device uint32_t* words, thread float* wf, uint bits) {
    if (bits == 4u) {
        affine_lane::unpack<8, 4>(words, wf);
    } else {
        affine_lane::unpack<8, 8>(words, wf);
    }
}

inline float tp_lane_term(const thread float* xt, const thread float* wf, float scale, float bias, float tot, uint bits) {
    return bits == 4u ? affine_lane::term<8, 4>(xt, wf, scale, bias, tot)
                      : affine_lane::term<8, 8>(xt, wf, scale, bias, tot);
}

#define TP_FETCH4(r, col, xv)                                                                     \
    if (STAGE) {                                                                                  \
        tree_load_x4_tg(&stage_in[(r) * uint(D) + (col)], xv);                                    \
    } else {                                                                                      \
        tree_load_x4(xin + (size_t(r) * uint(NS) + src) * uint(D) + (col), xv);                   \
    }

// END _TREE_PROJECT_HEADER

// MARK: - _TREE_PROJECT_SOURCE

    // Fused Stage A for DFlash2 tree verify (modeled on fast/attn_input.py, 27 buffers <= 31):
    // Chunked RCH <= 8 projections of Q, Rel, sink, gate, K, V, and global dynamic conv taps
    // (16-bit BF16/FP16 or 4/8-bit affine codes, zero bm64 cliff at W=16!), followed by
    // tree-aware 4-tap K/V short_conv along hist_idx[W, 4], Q/Rel/K L2 clips, global
    // tree-depth tau(pos[0] + depths[r] + 1), gain-free V-norm, and KV transpose.
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NSG = uint(THREADS) / 32u;
    constexpr uint STEPS = uint(D) / 128u;
    constexpr uint FULL = uint(D) / 1024u;
    constexpr uint DPT = uint(HD) / 32u;
    constexpr uint OQ = uint(HD + RD + 1);
    constexpr uint OK = uint(HD + TAPS);
    constexpr uint OUTS = (OQ > OK ? OQ : OK) * uint(W);

    threadgroup float outs[OUTS];
    threadgroup uint2 stage_u2[STAGE ? (uint(W) * uint(D) / 4u) : 1u];
    threadgroup T16* stage_in = reinterpret_cast<threadgroup T16*>(stage_u2);

    uint kind, h;
    if (tg < uint(QH)) { kind = 0u; h = tg; }
    else if (tg < uint(QH + KH)) { kind = 1u; h = tg - uint(QH); }
    else if (tg < uint(QH + 2 * KH)) { kind = 2u; h = tg - uint(QH + KH); }
    else { kind = 3u; h = tg - uint(QH + 2 * KH); }
    const uint src = (NS == 3) ? (kind == 1u ? 1u : (kind == 2u ? 2u : 0u)) : 0u;

    if (STAGE) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W) * (uint(D) / 4u); idx += uint(THREADS)) {
            const uint rr = idx / (uint(D) / 4u);
            const uint c = (idx % (uint(D) / 4u)) * 4u;
            *reinterpret_cast<threadgroup uint2*>(&stage_in[rr * uint(D) + c]) =
                *reinterpret_cast<const device uint2*>(xin + (size_t(rr) * uint(NS) + src) * uint(D) + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float asum[AFFSUM ? (uint(W) * (uint(D) / 256u) * 32u) : 1u];
    if (AFFSUM) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W) * (uint(D) / 256u) * 32u; idx += uint(THREADS)) {
            const uint rr = idx / ((uint(D) / 256u) * 32u);
            const uint cb = (idx / 32u) % (uint(D) / 256u);
            const uint ll = idx % 32u;
            const uint col = cb * 256u + ll * 8u;
            float xv[8], xh[4];
            TP_FETCH4(rr, col, xv);
            TP_FETCH4(rr, col + 4u, xh);
            for (uint t_ = 0u; t_ < 4u; ++t_) xv[4u + t_] = xh[t_];
            asum[idx] = tp_lane_total<T16>(xv, 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device uchar* mat = reinterpret_cast<const device uchar*>(wq);
    uint bits = 16u, gsize = 64u;
    const device T16* scl = sb;
    const device T16* bia = sb;
#define TP_AS_T16(p) reinterpret_cast<const device T16*>(p)
#define TP_AS_CODES(p) reinterpret_cast<const device uint32_t*>(p)
#define TP_SB(OFF, ROWS, G) scl = sb + uint(OFF); bia = sb + uint(OFF) + size_t(ROWS) * (uint(D) / uint(G));
#define TP_SELECT_BLOCK(blk)                                                                      \
    if (kind == 0u) {                                                                             \
        if ((blk) < uint(HD) / 4u) {                                                              \
            mat = reinterpret_cast<const device uchar*>(wq); bits = uint(QB); gsize = uint(QG);   \
            TP_SB(QSO, QH * HD, QG); m0 = h * uint(HD) + 4u * (blk); slot = 4u * (blk);           \
        } else {                                                                                  \
            mat = reinterpret_cast<const device uchar*>(wr); bits = uint(RB); gsize = uint(RG);   \
            TP_SB(RSO, QH * RD, RG); m0 = h * uint(RD) + 4u * ((blk) - uint(HD) / 4u);            \
            slot = uint(HD) + 4u * ((blk) - uint(HD) / 4u);                                       \
        }                                                                                         \
    } else if (kind == 1u) {                                                                      \
        mat = reinterpret_cast<const device uchar*>(wk); bits = uint(KB); gsize = uint(KG);       \
        TP_SB(KSO, KN, KG); m0 = h * uint(HD) + 4u * (blk); slot = 4u * (blk);                    \
    } else if (kind == 2u) {                                                                      \
        mat = reinterpret_cast<const device uchar*>(wv); bits = uint(VB); gsize = uint(VG);       \
        TP_SB(VSO, KN, VG); m0 = h * uint(HD) + 4u * (blk); slot = 4u * (blk);                    \
    } else {                                                                                      \
        mat = reinterpret_cast<const device uchar*>(wg); bits = uint(GB); gsize = uint(GG);       \
        TP_SB(GSO, GN, GG); m0 = h * uint(GROWS) + 4u * (blk); slot = 0u;                         \
    }

    uint nblocks = 0u;
    if (kind == 0u) nblocks = uint(HD) / 4u + uint(RD) / 4u;
    else if (kind == 3u) nblocks = uint(GROWS) / 4u;
    else nblocks = uint(HD) / 4u;

    constexpr bool FULL_CHUNK = (W % RCH) == 0;
    const device T16* xsrc = xin + size_t(src) * uint(D);
    constexpr size_t X_ROW_STRIDE = size_t(NS) * size_t(D);

    for (uint blk = sg; blk < nblocks; blk += NSG) {
        uint m0 = 0u;
        uint slot = 0u;
        TP_SELECT_BLOCK(blk);
        if (AFFINE && bits != 16u) {
            const device uint32_t* cw = TP_AS_CODES(mat);
            const uint wpr = uint(D) * bits / 32u;
            const uint gpr = uint(D) / gsize;
            for (uint rc = 0u; rc < uint(W); rc += uint(RCH)) {
                float acc[4][RCH];
                for (uint ro = 0u; ro < 4u; ++ro)
                    for (uint r = 0u; r < uint(RCH); ++r) acc[ro][r] = 0.0f;
                for (uint b = 0u; b < uint(D) / 256u; ++b) {
                    const uint col = b * 256u + lane * 8u;
                    float sc[4], bi[4], wf[4][8];
                    for (uint ro = 0u; ro < 4u; ++ro) {
                        sc[ro] = static_cast<float>(scl[size_t(m0 + ro) * gpr + col / gsize]);
                        bi[ro] = static_cast<float>(bia[size_t(m0 + ro) * gpr + col / gsize]);
                        tp_lane_unpack(cw + size_t(m0 + ro) * wpr + col * bits / 32u, wf[ro], bits);
                    }
                    for (uint r = 0u; r < uint(RCH); ++r) {
                        if (FULL_CHUNK || rc + r < uint(W)) {
                            float xv[8], xh[4];
                            TP_FETCH4(rc + r, col, xv);
                            TP_FETCH4(rc + r, col + 4u, xh);
                            for (uint t_ = 0u; t_ < 4u; ++t_) xv[4u + t_] = xh[t_];
                            float xt[8];
                            float tot;
                            if (AFFSUM && bits == 4u) {
                                tp_lane_scaled<T16>(xv, xt, bits);
                                tot = asum[((rc + r) * (uint(D) / 256u) + b) * 32u + lane];
                            } else {
                                tot = tp_lane_take<T16>(xv, xt, bits);
                            }
                            for (uint ro = 0u; ro < 4u; ++ro)
                                acc[ro][r] += tp_lane_term(xt, wf[ro], sc[ro], bi[ro], tot, bits);
                        }
                    }
                }
                for (uint ro = 0u; ro < 4u; ++ro)
                    for (uint r = 0u; r < uint(RCH); ++r) acc[ro][r] = simd_sum(acc[ro][r]);
                if (lane == 0u) {
                    for (uint r = 0u; r < uint(RCH) && (FULL_CHUNK || rc + r < uint(W)); ++r) {
                        for (uint ro = 0u; ro < 4u; ++ro) {
                            const T16 y = static_cast<T16>(acc[ro][r]);
                            if (kind == 3u) {
                                gate[size_t(rc + r) * uint(GN) + m0 + ro] = y;
                            } else {
                                const uint stride = (kind == 0u) ? OQ : OK;
                                outs[(rc + r) * stride + slot + ro] = static_cast<float>(y);
                            }
                        }
                    }
                }
            }
            continue;
        }
        const device T16* wrow = TP_AS_T16(mat) + size_t(m0) * uint(D) + lane * 4u;
        for (uint rc = 0u; rc < uint(W); rc += uint(RCH)) {
            float acc[4][RCH];
            for (uint ro = 0u; ro < 4u; ++ro)
                for (uint r = 0u; r < uint(RCH); ++r) acc[ro][r] = 0.0f;
            for (uint i = 0u; i < STEPS; ++i) {
                const uint col = i * 128u + lane * 4u;
                vec<T16, 4> wt[4];
                for (uint ro = 0u; ro < 4u; ++ro) {
                    wt[ro] = *reinterpret_cast<const device vec<T16, 4>*>(wrow + size_t(ro) * uint(D) + i * 128u);
                }
                for (uint r = 0u; r < uint(RCH); ++r) {
                    if (FULL_CHUNK || rc + r < uint(W)) {
                        float xv[4];
                        if (STAGE) {
                            tree_load_x4_tg(&stage_in[(rc + r) * uint(D) + col], xv);
                        } else {
                            tree_load_x4(xsrc + size_t(rc + r) * X_ROW_STRIDE + col, xv);
                        }
                        for (uint ro = 0u; ro < 4u; ++ro) {
                            acc[ro][r] += static_cast<float>(wt[ro][0]) * xv[0];
                            acc[ro][r] += static_cast<float>(wt[ro][1]) * xv[1];
                            acc[ro][r] += static_cast<float>(wt[ro][2]) * xv[2];
                            acc[ro][r] += static_cast<float>(wt[ro][3]) * xv[3];
                        }
                    }
                }
            }
            for (uint ro = 0u; ro < 4u; ++ro)
                for (uint r = 0u; r < uint(RCH); ++r)
                    for (ushort hop = 16u; hop != 0u; hop /= 2u)
                        acc[ro][r] += simd_shuffle_down(acc[ro][r], hop);
            if (lane == 0u) {
                for (uint r = 0u; r < uint(RCH) && (FULL_CHUNK || rc + r < uint(W)); ++r) {
                    for (uint ro = 0u; ro < 4u; ++ro) {
                        const T16 y = static_cast<T16>(acc[ro][r]);
                        if (kind == 3u) {
                            gate[size_t(rc + r) * uint(GN) + m0 + ro] = y;
                        } else {
                            const uint stride = (kind == 0u) ? OQ : OK;
                            outs[(rc + r) * stride + slot + ro] = static_cast<float>(y);
                        }
                    }
                }
            }
        }
    }

    // bn8 rows: sink row on query unit, dynamic conv taps on global K/V units (spread across sg 0..TAPS-1).
    // Looping ro outside rc cuts bn8 register footprint from 64 floats ([4][RCH] x 2) to 16 floats ([RCH] x 2)!
    const bool bn8_sink = (kind == 0u) && (sg == NSG - 1u);
    const bool bn8_taps = (kind == 1u || kind == 2u) && (TAPS > 0) && (TSPREAD ? (sg < uint(TAPS)) : (sg == 0u));
    const uint tap0 = TSPREAD ? sg : 0u;
    if (bn8_sink || bn8_taps) {
        const device T16* bm = bn8_sink ? wsink : (kind == 1u ? wkt : wvt);
        constexpr uint BN8_NR = (TSPREAD || TAPS == 0) ? 1u : uint(TAPS);
        const uint nr = bn8_sink ? 1u : BN8_NR;
        const uint b0 = bn8_sink ? h : (h * uint(TAPS) + tap0);
        for (uint ro = 0u; ro < BN8_NR; ++ro) {
            if (ro >= nr) break;
            const device T16* bmrow = bm + size_t(b0 + ro) * uint(D);
            for (uint rc = 0u; rc < uint(W); rc += uint(RCH)) {
                float total[RCH];
                for (uint r = 0u; r < uint(RCH); ++r) total[r] = 0.0f;
                for (uint v = 0u; v < 8u; ++v) {
                    float p[RCH];
                    for (uint r = 0u; r < uint(RCH); ++r) p[r] = 0.0f;
                    for (uint b = 0u; b <= FULL; ++b) {
                        const uint col = b * 1024u + v * 128u + lane * 4u;
                        if (b == FULL && uint(D) == FULL * 1024u) break;
                        if (col + 4u <= uint(D)) {
                            float wt[4];
                            tree_load_x4(bmrow + col, wt);
                            for (uint r = 0u; r < uint(RCH); ++r) {
                                if (FULL_CHUNK || rc + r < uint(W)) {
                                    float xv[4];
                                    TP_FETCH4(rc + r, col, xv);
                                    for (uint co = 0u; co < 4u; ++co) p[r] += wt[co] * xv[co];
                                }
                            }
                        }
                    }
                    for (uint r = 0u; r < uint(RCH); ++r) {
                        for (ushort hop = 16u; hop != 0u; hop /= 2u) {
                            p[r] += simd_shuffle_down(p[r], hop);
                        }
                        total[r] = (v == 0u) ? p[r] : (total[r] + p[r]);
                    }
                }
                if (lane == 0u) {
                    for (uint r = 0u; r < uint(RCH) && (FULL_CHUNK || rc + r < uint(W)); ++r) {
                        const float y = static_cast<float>(static_cast<T16>(total[r]));
                        if (bn8_sink) outs[(rc + r) * OQ + uint(HD + RD)] = y;
                        else outs[(rc + r) * OK + uint(HD) + tap0 + ro] = y;
                    }
                }
            }
        }
    }

#undef TP_SELECT_BLOCK
#undef TP_SB
#undef TP_AS_CODES
#undef TP_AS_T16

    if (kind == 3u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogues: Q/Rel clips + global tree-depth tau(pos[0] + depths[r] + 1), or
    // tree-aware 4-tap K/V short_conv along hist_idx[W, 4] + K clip / V norm.
    for (uint r = sg; r < uint(W); r += NSG) {
        float tau = 1.0f;
        if (GLOBAL) {
            const float p = static_cast<float>(int(pos[0]) + depths[r] + 1);
            const float d = p / as_type<float>(uint(LOG_FLOOR));
            const float m = metal::isnan(d) ? d : ((d > 1.0f) ? d : 1.0f);
            const float l = metal::precise::log(m);
            const float a = as_type<float>(uint(LOG_ALPHA)) * l;
            tau = 1.0f + a;
        }
        if (kind == 0u) {
            float value[DPT];
            float square[DPT];
            for (uint j = 0u; j < DPT; ++j) {
                const uint d = lane * DPT + j;
                value[j] = outs[r * OQ + d] * static_cast<float>(q_scale[h * uint(HD) + d]);
                square[j] = value[j] * value[j];
            }
            float part = 0.0f;
            for (uint j = 0u; j < DPT; ++j) part = square[j] + part;
            const float norm = metal::precise::sqrt(simd_sum(part));
            const float denom = norm + as_type<float>(uint(CLIP_EPS));
            const float ratio = as_type<float>(uint(QK_CLIP)) / denom;
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            for (uint j = 0u; j < DPT; ++j) {
                const uint d = lane * DPT + j;
                T16 y = static_cast<T16>(value[j] * factor);
                if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                q[(size_t(r) * uint(QH) + h) * uint(HD) + d] = y;
            }
            if (lane == 0u) {
                float rv[RD];
                float total = 0.0f;
                for (uint j = 0u; j < uint(RD); ++j) {
                    rv[j] = outs[r * OQ + uint(HD) + j] * static_cast<float>(r_scale[h * uint(RD) + j]);
                    const float sq = rv[j] * rv[j];
                    total = sq + total;
                }
                const float rnorm = metal::precise::sqrt(total);
                const float rden = rnorm + as_type<float>(uint(CLIP_EPS));
                const float rratio = as_type<float>(uint(REL_CLIP)) / rden;
                const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
                for (uint j = 0u; j < uint(RD); ++j) {
                    T16 y = static_cast<T16>(rv[j] * rfactor);
                    if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                    rel[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
                }
                sink[size_t(r) * uint(QH) + h] = static_cast<T16>(outs[r * OQ + uint(HD + RD)]);
            }
        } else {
            const bool keys = (kind == 1u);
            const device float* tail = keys ? k_tail : v_tail;
            const device float* cw = keys ? k_conv : v_conv;
            const uint cw0 = CONV_CM ? 1u : uint(KN);
            const uint cw1 = CONV_CM ? 4u : 1u;
            device float* conv_in = keys ? k_conv_in : v_conv_in;
            device T16* rows_out = keys ? k_rows : v_rows;
            // Tree-ancestor indices for row r (oldest tap t=0 -> lag=3, newest t=3 -> lag=0).
            int tidx[4];
            for (uint t = 0u; t < 4u; ++t) {
                tidx[t] = hist_idx[size_t(r) * 4u + (3u - t)];
            }
            float y[DPT];
            for (uint j = 0u; j < DPT; ++j) {
                const uint c = lane * DPT + j;
                const uint ch = h * uint(HD) + c;
                conv_in[size_t(r) * uint(KN) + ch] = outs[r * OK + c];
                float hh[4];
                for (uint t = 0u; t < 4u; ++t) {
                    const int idx = tidx[t];
                    if (idx < 3) hh[t] = HAS_TAIL ? tail[size_t(idx) * uint(KN) + ch] : 0.0f;
                    else hh[t] = outs[size_t(idx - 3) * OK + c];
                }
                float acc = 0.0f;
                if (TAPS > 0) {
                    for (uint lag = 0u; lag < 4u; ++lag) {
                        const float offset = outs[r * OK + uint(HD) + lag];
                        const float coefficient = cw[lag * cw0 + ch * cw1] + offset;
                        const float product = hh[3u - lag] * coefficient;
                        acc = acc + product;
                    }
                } else if (FORM == 0) {
                    for (uint t = 0u; t < 4u; ++t) {
                        acc += hh[t] * cw[t * cw0 + ch * cw1];
                    }
                } else {
                    for (uint t = 0u; t < 4u; ++t) {
                        acc = metal::fma(hh[t], cw[t * cw0 + ch * cw1], acc);
                    }
                }
                const float total = hh[3] + acc;
                const float value = total / as_type<float>(uint(DIVISOR));
                y[j] = static_cast<float>(static_cast<T16>(value));
            }
            if (keys) {
                float square[DPT];
                for (uint j = 0u; j < DPT; ++j) square[j] = y[j] * y[j];
                float part = 0.0f;
                for (uint j = 0u; j < DPT; ++j) part = square[j] + part;
                const float norm = metal::precise::sqrt(simd_sum(part));
                const float denom = norm + as_type<float>(uint(CLIP_EPS));
                const float ratio = as_type<float>(uint(QK_CLIP)) / denom;
                const float factor = (1.0f < ratio) ? 1.0f : ratio;
                for (uint j = 0u; j < DPT; ++j) {
                    rows_out[(size_t(h) * uint(W) + r) * uint(HD) + lane * DPT + j] = static_cast<T16>(y[j] * factor);
                }
            } else if (VNORM) {
                float acc = 0.0f;
                for (uint j = 0u; j < DPT; ++j) acc += y[j] * y[j];
                acc = simd_sum(acc);
                const float inverse = metal::precise::rsqrt(acc / float(HD) + as_type<float>(uint(NORM_EPS)));
                for (uint j = 0u; j < DPT; ++j) {
                    rows_out[(size_t(h) * uint(W) + r) * uint(HD) + lane * DPT + j] = static_cast<T16>(y[j] * inverse);
                }
            } else {
                for (uint j = 0u; j < DPT; ++j) {
                    rows_out[(size_t(h) * uint(W) + r) * uint(HD) + lane * DPT + j] = static_cast<T16>(y[j]);
                }
            }
        }
    }

// END _TREE_PROJECT_SOURCE

// MARK: - _TREE_REL_ATTEND_HEADER

template <int DPT, typename T>
struct TreeVecLoad {
    static inline void load(const device T* ptr, thread float (&out)[DPT]) {
        for (int d = 0; d < DPT; ++d) {
            out[d] = static_cast<float>(ptr[d]);
        }
    }
};

template <typename T>
struct TreeVecLoad<4, T> {
    static inline void load(const device T* ptr, thread float (&out)[4]) {
        tree_load_x4(ptr, out);
    }
};

template <typename T>
struct TreeVecLoad<8, T> {
    static inline void load(const device T* ptr, thread float (&out)[8]) {
        tree_load_x4(ptr, out);
        tree_load_x4(ptr + 4, out + 4);
    }
};

template <int DPT, typename T>
inline void tree_load_vec(const device T* ptr, thread float (&out)[DPT]) {
    TreeVecLoad<DPT, T>::load(ptr, out);
}

template <int DPT>
inline float tree_qk_dot(thread const float (&qv)[DPT], thread const float (&kv)[DPT], float bias) {
    float part = 0.0f;
    for (int d = 0; d < DPT; ++d) {
        part = metal::fma(qv[d], kv[d], part);
    }
    return simd_sum(part) + bias;
}

template <int DPT>
inline void tree_softmax_take(
    thread float& m_run,
    thread float& l_run,
    thread float (&acc)[DPT],
    float logit,
    thread const float (&vv)[DPT]
) {
    if (logit <= m_run) {
        if (m_run == -INFINITY) return;
        const float w = metal::fast::exp(logit - m_run);
        for (int d = 0; d < DPT; ++d) {
            acc[d] = metal::fma(w, vv[d], acc[d]);
        }
        l_run += w;
    } else {
        const float keep = (m_run == -INFINITY) ? 0.0f : metal::fast::exp(m_run - logit);
        for (int d = 0; d < DPT; ++d) {
            acc[d] = metal::fma(acc[d], keep, vv[d]);
        }
        l_run = metal::fma(l_run, keep, 1.0f);
        m_run = logit;
    }
}

template <int DPT>
inline void tree_softmax_take2(
    thread float& m_run,
    thread float& l_run,
    thread float (&acc)[DPT],
    float l0,
    thread const float (&v0)[DPT],
    float l1,
    thread const float (&v1)[DPT]
) {
    const float m_pair = metal::max(l0, l1);
    if (m_pair <= m_run) {
        if (m_run == -INFINITY) return;
        const float w0 = metal::fast::exp(l0 - m_run);
        const float w1 = metal::fast::exp(l1 - m_run);
        for (int d = 0; d < DPT; ++d) {
            acc[d] = metal::fma(w1, v1[d], metal::fma(w0, v0[d], acc[d]));
        }
        l_run += (w0 + w1);
    } else {
        const float keep = (m_run == -INFINITY) ? 0.0f : metal::fast::exp(m_run - m_pair);
        const float w0 = (l0 == m_pair) ? 1.0f : metal::fast::exp(l0 - m_pair);
        const float w1 = (l1 == m_pair) ? 1.0f : metal::fast::exp(l1 - m_pair);
        for (int d = 0; d < DPT; ++d) {
            acc[d] = metal::fma(w1, v1[d], metal::fma(w0, v0[d], acc[d] * keep));
        }
        l_run = metal::fma(l_run, keep, w0 + w1);
        m_run = m_pair;
    }
}

inline float tree_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

// END _TREE_REL_ATTEND_HEADER

// MARK: - _TREE_REL_ATTEND_SINGLE_SOURCE

    // Single-dispatch mask-free row-shared tree relative attention over in-place committed KV + tree KV.
    // Shares each committed KV row across RG <= 8 tree rows and GROUP query heads in lockstep!
    // Grid: x = NG * (32 * RG), y = KH; Threadgroup = (32 * RG, 1, 1).
    constexpr int DPT = HD / 32;
    const int rgroup = int(threadgroup_position_in_grid.x);
    const int g = int(threadgroup_position_in_grid.y);
    const int rl = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rows = int(q_shape[1]);
    const int r = rgroup * RG + rl;
    if (r >= rows) return;

    const int ctx_len = int(params[0]);
    const int valid_cnt = int(params[1]);
    const int newest = int(params[2]);
    const int win = int(params[3]);
    const int cap = int(kc_shape[2]);
    const int depth_r = depths[r];
    const uint mask_r = anc_masks[r];
    const int h0 = g * GROUP;
    const float scale = as_type<float>(uint(SCALE));

    float qs[GROUP][DPT];
    float m_run[GROUP];
    float l_run[GROUP];
    float acc[GROUP][DPT];
    for (int h3 = 0; h3 < GROUP; ++h3) {
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            qs[h3][d] = scale * static_cast<float>(
                q[int64_t(r) * q_strides[1] + int64_t(h0 + h3) * q_strides[2] + int64_t(dim) * q_strides[3]]
            );
            acc[h3][d] = 0.0f;
        }
        m_run[h3] = -INFINITY;
        l_run[h3] = 0.0f;
    }

    const device T* kc_g = kc + int64_t(g) * kc_strides[1];
    const device T* vc_g = vc + int64_t(g) * vc_strides[1];
    const int64_t kc_s2 = kc_strides[2];
    const int64_t vc_s2 = vc_strides[2];
    const bool kv_vec = (kc_strides[3] == 1) && (vc_strides[3] == 1)
        && ((kc_strides[1] & 3) == 0) && ((vc_strides[1] & 3) == 0)
        && ((kc_s2 & 3) == 0) && ((vc_s2 & 3) == 0);
    const device T* kr_g = kr + int64_t(g) * kr_strides[1];
    const device T* vr_g = vr + int64_t(g) * vr_strides[1];
    const int64_t kr_s2 = kr_strides[2];
    const int64_t vr_s2 = vr_strides[2];
    const bool kr_vec = (kr_strides[3] == 1) && (vr_strides[3] == 1)
        && ((kr_strides[1] & 3) == 0) && ((vr_strides[1] & 3) == 0)
        && ((kr_s2 & 3) == 0) && ((vr_s2 & 3) == 0);
    const device T* prof_r = prof + int64_t(r) * prof_strides[1] + int64_t(h0) * prof_strides[2];
    const int64_t prof_s2 = prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];

    // 1. Committed history read in place in chronological oldest-to-newest order,
    //    shared in lockstep across all RG tree rows in this threadgroup!
    const int n_keys = WINDOW ? valid_cnt : ctx_len;
    const int p_lo = WINDOW ? metal::max(0, valid_cnt + depth_r - win + 1) : 0;
    if (p_lo < n_keys) {
        if (WINDOW) {
            int age = (valid_cnt - 1) - p_lo;
            int dist = (age + 1) + depth_r;
            int slot = newest - age;
            if (slot < 0) slot += cap;
            for (int p = p_lo; p < n_keys; ++p) {
                float kv[DPT], vv[DPT];
                if (kv_vec) {
                    tree_load_vec<DPT>(kc_g + int64_t(slot) * kc_s2 + lane * DPT, kv);
                    tree_load_vec<DPT>(vc_g + int64_t(slot) * vc_s2 + lane * DPT, vv);
                } else {
                    const device T* kp = kc_g + int64_t(slot) * kc_s2;
                    const device T* vp = vc_g + int64_t(slot) * vc_s2;
                    for (int d = 0; d < DPT; ++d) {
                        const int dim = lane * DPT + d;
                        kv[d] = static_cast<float>(kp[int64_t(dim) * kc_strides[3]]);
                        vv[d] = static_cast<float>(vp[int64_t(dim) * vc_strides[3]]);
                    }
                }
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float bias = (dist < EXTENT)
                        ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                        : 0.0f;
                    const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                    tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                }
                if (++slot == cap) slot = 0;
                --dist;
            }
        } else {
            for (int p = p_lo; p < n_keys; ++p) {
                const int dist = (ctx_len - p) + depth_r;
                float kv[DPT], vv[DPT];
                if (kv_vec) {
                    tree_load_vec<DPT>(kc_g + int64_t(p) * kc_s2 + lane * DPT, kv);
                    tree_load_vec<DPT>(vc_g + int64_t(p) * vc_s2 + lane * DPT, vv);
                } else {
                    const device T* kp = kc_g + int64_t(p) * kc_s2;
                    const device T* vp = vc_g + int64_t(p) * vc_s2;
                    for (int d = 0; d < DPT; ++d) {
                        const int dim = lane * DPT + d;
                        kv[d] = static_cast<float>(kp[int64_t(dim) * kc_strides[3]]);
                        vv[d] = static_cast<float>(vp[int64_t(dim) * vc_strides[3]]);
                    }
                }
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float bias = (dist < EXTENT)
                        ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                        : 0.0f;
                    const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                    tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                }
            }
        }
    }

    // 2. Visible tree ancestor keys in chronological root-to-node depth order (0 .. depth_r).
    //    Because tree rows are in preorder (parent < child), ascending set bits of mask_r
    //    are strictly ascending by depth; masked siblings are skipped so FP32 accumulation
    //    order is invariant to siblings and bit-identical to serial 1-token AR!
    uint rem_mask = mask_r;
    while (rem_mask != 0u) {
        const int j = int(metal::ctz(rem_mask));
        rem_mask &= (rem_mask - 1u);
        if (j >= rows) break;
        const int dist = depth_r - depths[j];
        if (WINDOW && (dist < 0 || dist >= win)) continue;
        float kv[DPT], vv[DPT];
        if (kr_vec) {
            tree_load_vec<DPT>(kr_g + int64_t(j) * kr_s2 + lane * DPT, kv);
            tree_load_vec<DPT>(vr_g + int64_t(j) * vr_s2 + lane * DPT, vv);
        } else {
            for (int d = 0; d < DPT; ++d) {
                const int dim = lane * DPT + d;
                kv[d] = static_cast<float>(kr_g[int64_t(j) * kr_s2 + int64_t(dim) * kr_strides[3]]);
                vv[d] = static_cast<float>(vr_g[int64_t(j) * vr_s2 + int64_t(dim) * vr_strides[3]]);
            }
        }
        for (int h3 = 0; h3 < GROUP; ++h3) {
            const float bias = (dist >= 0 && dist < EXTENT)
                ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                : 0.0f;
            const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
            tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
        }
    }

    // 3. Fold per-(row, head) attention sink logit (value = 0) + optional exact inline sigmoid(gate).
    float zero_v[DPT];
    for (int d = 0; d < DPT; ++d) zero_v[d] = 0.0f;
    for (int h3 = 0; h3 < GROUP; ++h3) {
        const int h = h0 + h3;
        const float sink_l = static_cast<float>(
            sink[int64_t(r) * sink_strides[1] + int64_t(h) * sink_strides[2]]
        );
        tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], sink_l, zero_v);
        const float inv_l = (l_run[h3] > 0.0f) ? (1.0f / l_run[h3]) : 0.0f;
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            const float raw_o = acc[h3][d] * inv_l;
            const size_t at = (size_t(r) * size_t(QH) + size_t(h)) * size_t(HD) + size_t(dim);
            if (HAS_GATE) {
                const float hv = static_cast<float>(static_cast<T>(raw_o));
                const float gx = static_cast<float>(
                    gate[int64_t(r) * gate_strides[1] + int64_t(h * HD + dim) * gate_strides[2]]
                );
                out[at] = static_cast<T>(hv * tree_precise_sigmoid(gx));
            } else {
                out[at] = static_cast<T>(raw_o);
            }
        }
    }

// END _TREE_REL_ATTEND_SINGLE_SOURCE

// MARK: - _TREE_REL_ATTEND_SPLIT_PARTIALS_SOURCE

    // Split-K row-shared tree relative attention partials (both sliding-window rings & global banks!).
    // Shares each committed KV row across RG <= 8 tree rows and GROUP query heads in lockstep
    // while splitting committed keys across n_splits (32 window, 16..128 global) threadgroups!
    // Uses 64-bit vectorized KV loads, fast::exp, single-exp softmax updates, incremental ring
    // indexing, and 2-key far-key pipelining on global banks.
    // Grid: x = n_splits * NG * (32 * RG), y = KH; Threadgroup = (32 * RG, 1, 1).
    constexpr int DPT = HD / 32;
    constexpr int n_splits = NSPLITS;
    const int tg_x = int(threadgroup_position_in_grid.x);
    const int split = tg_x / NG;
    const int rgroup = tg_x % NG;
    const int g = int(threadgroup_position_in_grid.y);
    const int rl = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rows = int(q_shape[1]);
    const int r = rgroup * RG + rl;
    if (r >= rows || split >= n_splits) return;

    const int ctx_len = int(params[0]);
    const int valid_cnt = int(params[1]);
    const int newest = int(params[2]);
    const int win = int(params[3]);
    const int cap = int(kc_shape[2]);
    const int depth_r = depths[r];
    const uint mask_r = anc_masks[r];
    const int h0 = g * GROUP;
    const float scale = as_type<float>(uint(SCALE));

    float qs[GROUP][DPT];
    float m_run[GROUP];
    float l_run[GROUP];
    float acc[GROUP][DPT];
    for (int h3 = 0; h3 < GROUP; ++h3) {
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            qs[h3][d] = scale * static_cast<float>(
                q[int64_t(r) * q_strides[1] + int64_t(h0 + h3) * q_strides[2] + int64_t(dim) * q_strides[3]]
            );
            acc[h3][d] = 0.0f;
        }
        m_run[h3] = -INFINITY;
        l_run[h3] = 0.0f;
    }

    const device T* kc_g = kc + int64_t(g) * kc_strides[1];
    const device T* vc_g = vc + int64_t(g) * vc_strides[1];
    const int64_t kc_s2 = kc_strides[2];
    const int64_t vc_s2 = vc_strides[2];
    const bool kv_vec = (kc_strides[3] == 1) && (vc_strides[3] == 1)
        && ((kc_strides[1] & 3) == 0) && ((vc_strides[1] & 3) == 0)
        && ((kc_s2 & 3) == 0) && ((vc_s2 & 3) == 0);
    const device T* kr_g = kr + int64_t(g) * kr_strides[1];
    const device T* vr_g = vr + int64_t(g) * vr_strides[1];
    const int64_t kr_s2 = kr_strides[2];
    const int64_t vr_s2 = vr_strides[2];
    const bool kr_vec = (kr_strides[3] == 1) && (vr_strides[3] == 1)
        && ((kr_strides[1] & 3) == 0) && ((vr_strides[1] & 3) == 0)
        && ((kr_s2 & 3) == 0) && ((vr_s2 & 3) == 0);
    const device T* prof_r = prof + int64_t(r) * prof_strides[1] + int64_t(h0) * prof_strides[2];
    const int64_t prof_s2 = prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];

    const int n_keys = WINDOW ? valid_cnt : ctx_len;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int p_beg = split * chunk;
    const int p_end = metal::min(p_beg + chunk, n_keys);

    if (WINDOW) {
        const int p_lo = metal::max(p_beg, valid_cnt + depth_r - win + 1);
        if (p_lo < p_end) {
            const int age0 = (valid_cnt - 1) - p_lo;
            int dist = (age0 + 1) + depth_r;
            int slot = newest - age0;
            if (slot < 0) slot += cap;
            if (kv_vec) {
                for (int p = p_lo; p < p_end; ++p) {
                    float kv[DPT], vv[DPT];
                    tree_load_vec<DPT>(kc_g + int64_t(slot) * kc_s2 + lane * DPT, kv);
                    tree_load_vec<DPT>(vc_g + int64_t(slot) * vc_s2 + lane * DPT, vv);
                    for (int h3 = 0; h3 < GROUP; ++h3) {
                        const float bias = (dist < EXTENT)
                            ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                            : 0.0f;
                        const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                        tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                    }
                    if (++slot == cap) slot = 0;
                    --dist;
                }
            } else {
                for (int p = p_lo; p < p_end; ++p) {
                    float kv[DPT], vv[DPT];
                    const device T* kp = kc_g + int64_t(slot) * kc_s2;
                    const device T* vp = vc_g + int64_t(slot) * vc_s2;
                    for (int d = 0; d < DPT; ++d) {
                        const int dim = lane * DPT + d;
                        kv[d] = static_cast<float>(kp[int64_t(dim) * kc_strides[3]]);
                        vv[d] = static_cast<float>(vp[int64_t(dim) * vc_strides[3]]);
                    }
                    for (int h3 = 0; h3 < GROUP; ++h3) {
                        const float bias = (dist < EXTENT)
                            ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                            : 0.0f;
                        const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                        tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                    }
                    if (++slot == cap) slot = 0;
                    --dist;
                }
            }
        }
    } else if (p_beg < p_end) {
        // Global bank: split into far keys (dist >= EXTENT -> bias == 0, 2-key pipelined!)
        // and near keys (dist < EXTENT -> read relative bias profile).
        const int p_bias_beg = ctx_len + depth_r - EXTENT + 1;
        const int p_far_end = metal::min(p_end, metal::max(p_beg, p_bias_beg));
        int p = p_beg;
        if (kv_vec) {
            for (; p + 1 < p_far_end; p += 2) {
                float kv0[DPT], vv0[DPT], kv1[DPT], vv1[DPT];
                tree_load_vec<DPT>(kc_g + int64_t(p) * kc_s2 + lane * DPT, kv0);
                tree_load_vec<DPT>(vc_g + int64_t(p) * vc_s2 + lane * DPT, vv0);
                tree_load_vec<DPT>(kc_g + int64_t(p + 1) * kc_s2 + lane * DPT, kv1);
                tree_load_vec<DPT>(vc_g + int64_t(p + 1) * vc_s2 + lane * DPT, vv1);
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float l0 = tree_qk_dot<DPT>(qs[h3], kv0, 0.0f);
                    const float l1 = tree_qk_dot<DPT>(qs[h3], kv1, 0.0f);
                    tree_softmax_take2<DPT>(m_run[h3], l_run[h3], acc[h3], l0, vv0, l1, vv1);
                }
            }
            for (; p < p_far_end; ++p) {
                float kv[DPT], vv[DPT];
                tree_load_vec<DPT>(kc_g + int64_t(p) * kc_s2 + lane * DPT, kv);
                tree_load_vec<DPT>(vc_g + int64_t(p) * vc_s2 + lane * DPT, vv);
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float logit = tree_qk_dot<DPT>(qs[h3], kv, 0.0f);
                    tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                }
            }
            for (; p < p_end; ++p) {
                const int dist = (ctx_len - p) + depth_r;
                float kv[DPT], vv[DPT];
                tree_load_vec<DPT>(kc_g + int64_t(p) * kc_s2 + lane * DPT, kv);
                tree_load_vec<DPT>(vc_g + int64_t(p) * vc_s2 + lane * DPT, vv);
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float bias = static_cast<float>(
                        prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3]
                    );
                    const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                    tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                }
            }
        } else {
            for (; p < p_end; ++p) {
                const int dist = (ctx_len - p) + depth_r;
                float kv[DPT], vv[DPT];
                const device T* kp = kc_g + int64_t(p) * kc_s2;
                const device T* vp = vc_g + int64_t(p) * vc_s2;
                for (int d = 0; d < DPT; ++d) {
                    const int dim = lane * DPT + d;
                    kv[d] = static_cast<float>(kp[int64_t(dim) * kc_strides[3]]);
                    vv[d] = static_cast<float>(vp[int64_t(dim) * vc_strides[3]]);
                }
                for (int h3 = 0; h3 < GROUP; ++h3) {
                    const float bias = (dist < EXTENT)
                        ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                        : 0.0f;
                    const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                    tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
                }
            }
        }
    }

    if (split == n_splits - 1) {
        uint rem_mask = mask_r;
        while (rem_mask != 0u) {
            const int j = int(metal::ctz(rem_mask));
            rem_mask &= (rem_mask - 1u);
            if (j >= rows) break;
            const int dist = depth_r - depths[j];
            if (WINDOW && (dist < 0 || dist >= win)) continue;
            float kv[DPT], vv[DPT];
            if (kr_vec) {
                tree_load_vec<DPT>(kr_g + int64_t(j) * kr_s2 + lane * DPT, kv);
                tree_load_vec<DPT>(vr_g + int64_t(j) * vr_s2 + lane * DPT, vv);
            } else {
                for (int d = 0; d < DPT; ++d) {
                    const int dim = lane * DPT + d;
                    kv[d] = static_cast<float>(kr_g[int64_t(j) * kr_s2 + int64_t(dim) * kr_strides[3]]);
                    vv[d] = static_cast<float>(vr_g[int64_t(j) * vr_s2 + int64_t(dim) * vr_strides[3]]);
                }
            }
            for (int h3 = 0; h3 < GROUP; ++h3) {
                const float bias = (dist >= 0 && dist < EXTENT)
                    ? static_cast<float>(prof_r[int64_t(h3) * prof_s2 + int64_t(dist) * prof_s3])
                    : 0.0f;
                const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
            }
        }
    }

    for (int h3 = 0; h3 < GROUP; ++h3) {
        const size_t idx = (size_t(r) * size_t(QH) + size_t(h0 + h3)) * size_t(n_splits) + size_t(split);
        for (int d = 0; d < DPT; ++d) {
            po[idx * size_t(HD) + size_t(lane * DPT + d)] = acc[h3][d];
        }
        if (lane == 0) {
            pm[idx] = m_run[h3];
            pl[idx] = l_run[h3];
        }
    }

// END _TREE_REL_ATTEND_SPLIT_PARTIALS_SOURCE

// MARK: - _TREE_REL_ATTEND_SPLIT_MERGE_SOURCE

    // Merge n_splits tree attention partials (cooperative up to 128 splits + fallback for >128)
    // + fold sink + exact inline sigmoid(gate).
    // Grid: x = HD * QH, y = W; Threadgroup = (HD, 1, 1).
    constexpr int MAX_TG_SPLITS = 128;
    constexpr int NSG = (HD + 31) / 32;
    constexpr int n_splits = NSPLITS;
    (void)params;
    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= HD) return;

    const size_t base = (size_t(r) * size_t(QH) + size_t(h)) * size_t(n_splits);
    const float sink_logit = static_cast<float>(sink[int64_t(r) * sink_strides[1] + int64_t(h) * sink_strides[2]]);

    threadgroup float tg_w[MAX_TG_SPLITS];
    threadgroup float tg_red_m[NSG];
    threadgroup float tg_red_l[NSG];

    float denom = 0.0f;
    float acc = 0.0f;
    if (n_splits <= MAX_TG_SPLITS && (HD % 32) == 0) {
        const int sg = d >> 5;
        const int lane = d & 31;
        float local_m = -INFINITY;
        for (int s = d; s < n_splits; s += HD) {
            local_m = metal::max(local_m, pm[base + size_t(s)]);
        }
        local_m = simd_max(local_m);
        if (lane == 0) tg_red_m[sg] = local_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float big = sink_logit;
        for (int g = 0; g < NSG; ++g) {
            big = metal::max(big, tg_red_m[g]);
        }

        float local_l = 0.0f;
        for (int s = d; s < n_splits; s += HD) {
            const float ms = pm[base + size_t(s)];
            const float w = (ms == -INFINITY) ? 0.0f : metal::fast::exp(ms - big);
            tg_w[s] = w;
            local_l = metal::fma(pl[base + size_t(s)], w, local_l);
        }
        local_l = simd_sum(local_l);
        if (lane == 0) tg_red_l[sg] = local_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        denom = metal::fast::exp(sink_logit - big);
        for (int g = 0; g < NSG; ++g) {
            denom += tg_red_l[g];
        }
        for (int s = 0; s < n_splits; ++s) {
            acc = metal::fma(po[(base + size_t(s)) * size_t(HD) + size_t(d)], tg_w[s], acc);
        }
    } else {
        float big = sink_logit;
        for (int s = 0; s < n_splits; ++s) {
            big = metal::max(big, pm[base + size_t(s)]);
        }
        denom = metal::fast::exp(sink_logit - big);
        for (int s = 0; s < n_splits; ++s) {
            const float ms = pm[base + size_t(s)];
            const float w = (ms == -INFINITY) ? 0.0f : metal::fast::exp(ms - big);
            denom = metal::fma(pl[base + size_t(s)], w, denom);
            acc = metal::fma(po[(base + size_t(s)) * size_t(HD) + size_t(d)], w, acc);
        }
    }

    const float raw_o = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t at = (size_t(r) * size_t(QH) + size_t(h)) * size_t(HD) + size_t(d);
    if (HAS_GATE) {
        const float hv = static_cast<float>(static_cast<T>(raw_o));
        const float gx = static_cast<float>(
            gate[int64_t(r) * gate_strides[1] + int64_t(h * HD + d) * gate_strides[2]]
        );
        out[at] = static_cast<T>(hv * tree_precise_sigmoid(gx));
    } else {
        out[at] = static_cast<T>(raw_o);
    }

// END _TREE_REL_ATTEND_SPLIT_MERGE_SOURCE

// MARK: - _TREE_REL_ATTEND_HEADER_C
#include <metal_simdgroup_matrix>
inline void tree_unpack_8(const device bfloat16_t* /*tag*/, uint4 w, threadgroup float* dst) {
    dst[0] = as_type<float>(w.x << 16); dst[1] = as_type<float>(w.x & 0xffff0000u);
    dst[2] = as_type<float>(w.y << 16); dst[3] = as_type<float>(w.y & 0xffff0000u);
    dst[4] = as_type<float>(w.z << 16); dst[5] = as_type<float>(w.z & 0xffff0000u);
    dst[6] = as_type<float>(w.w << 16); dst[7] = as_type<float>(w.w & 0xffff0000u);
}
inline void tree_unpack_8(const device half* /*tag*/, uint4 w, threadgroup float* dst) {
    const float2 h0 = float2(as_type<half2>(w.x)), h1 = float2(as_type<half2>(w.y));
    const float2 h2 = float2(as_type<half2>(w.z)), h3 = float2(as_type<half2>(w.w));
    dst[0] = h0.x; dst[1] = h0.y; dst[2] = h1.x; dst[3] = h1.y;
    dst[4] = h2.x; dst[5] = h2.y; dst[6] = h3.x; dst[7] = h3.y;
}

// END _TREE_REL_ATTEND_HEADER_C

// MARK: - _TREE_REL_ATTEND_PARTIALS_C_SOURCE

    // Class C tiled matrix-unit global tree attention partials (modeled on fast/attend.py:_PARTIALS_C).
    // All committed global keys 0 .. ctx_len-1 are 100% visible to every tree row (no ancestor mask
    // needed until the <=W tree tail in merge_c!). Uses simdgroup_float8x8 8-key tiled scores,
    // 1-per-8-key online softmax, O += P @ V, and double-buffered 16-byte uint4 KV prefetch shared
    // across all GROUP * W queries of each KV head. Grid depends ONLY on kc.shape[2] (never ctx_len).
    // Grid: (32 * QB * nch, KH, groups); Threadgroup: (32 * QB, 1, 1).
    const int c = int(threadgroup_position_in_grid.x);
    const int g = int(threadgroup_position_in_grid.y);
    const int sgi = int(simdgroup_index_in_threadgroup);
    const int qb = QB * int(threadgroup_position_in_grid.z) + sgi;
    const int lane = int(thread_index_in_simdgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int nthreads = 32 * QB;
    const int rows = int(q_shape[1]);
    const int nq = GROUP * rows;
    const int ctx_len = int(params[0]);
    const int lo_pos = c * CHUNK;
    if (lo_pos >= ctx_len) {
        return;                                // whole threadgroup leaves together; never read by merge_c
    }
    const int hi_pos = min(lo_pos + CHUNK - 1, ctx_len - 1);
    const float scale = as_type<float>(uint(SCALE));
    const bool block_live = (8 * qb) < nq;     // padding simdgroups still join threadgroup barriers

    threadgroup float ks[8 * 128];
    threadgroup float vs[8 * 128];
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    // Softmax lanes: query (lane / 4) of the block, keys 2 * (lane % 4) and the next.
    const int qi = lane / 4;
    const int kp2 = 2 * (lane % 4);
    const int qq = 8 * qb + qi;
    const bool live = block_live && (qq < nq);
    const int qrow = live ? (qq / GROUP) : 0;
    const int qhead = GROUP * g + (live ? (qq % GROUP) : 0);
    const int depth_q = live ? depths[qrow] : 0;
    const device T* pr = prof + int64_t(qrow) * prof_strides[1] + int64_t(qhead) * prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];
    float m_run = -INFINITY;
    float l_run = 0.0f;

    // Q^T blocks (128 dims x 8 queries), scaled by 1/sqrt(128), staged through ks.
    simdgroup_float8x8 qt[16];
    for (int s2 = 0; s2 < QB; ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < 8 * 128; i += nthreads) {
            const int qi2 = i / 128;
            const int d = i % 128;
            const int q2 = 8 * (QB * int(threadgroup_position_in_grid.z) + s2) + qi2;
            ks[i] = (q2 < nq) ? (scale * static_cast<float>(
                q[int64_t(q2 / GROUP) * q_strides[1] + int64_t(GROUP * g + (q2 % GROUP)) * q_strides[2] + int64_t(d) * q_strides[3]]
            )) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (int b = 0; b < 16; ++b) {
                simdgroup_load(qt[b], ks + 8 * b, 128, ulong2(0, 0), true);
            }
        }
    }
    simdgroup_float8x8 acc_o[16];
    for (int b = 0; b < 16; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }

    const device T* kg = kc + int64_t(g) * kc_strides[1];
    const device T* vg = vc + int64_t(g) * vc_strides[1];
    const int64_t kc_s2 = kc_strides[2];
    const int64_t vc_s2 = vc_strides[2];
    // Because depth_q >= 0 for every tree node, dist = (ctx_len - p) + depth_q >= ctx_len - hi_pos
    // across the whole chunk: skip profile loads completely on 99%+ of chunks at long context!
    const bool chunk_far = (ctx_len - hi_pos) >= EXTENT;

    constexpr int PIECES = 256;
    constexpr int PER = (PIECES + 32 * QB - 1) / (32 * QB);
    uint4 pre[PER];
    #define TREE_C_FETCH(T0)                                                                      \
    for (int u = 0; u < PER; ++u) {                                                               \
        const int piece = tid + u * nthreads;                                                     \
        pre[u] = uint4(0);                                                                        \
        if (piece < PIECES) {                                                                     \
            const int is_v = piece >> 7, key = (piece >> 4) & 7, part = piece & 15;               \
            const int p = (T0) + key;                                                             \
            if (p <= hi_pos) {                                                                    \
                const device T* src = (is_v ? vg : kg) + int64_t(p) * (is_v ? vc_s2 : kc_s2);     \
                pre[u] = *(const device uint4*)(src + 8 * part);                                  \
            }                                                                                     \
        }                                                                                         \
    }

    TREE_C_FETCH(lo_pos)
    for (int t0 = lo_pos; t0 <= hi_pos; t0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = 0; u < PER; ++u) {
            const int piece = tid + u * nthreads;
            if (piece < PIECES) {
                const int is_v = piece >> 7, key = (piece >> 4) & 7, part = piece & 15;
                threadgroup float* dst = (is_v ? vs : ks) + key * 128 + 8 * part;
                const uint4 w = pre[u];
                tree_unpack_8((const device T*)nullptr, w, dst);
            }
        }
        if (t0 + 8 <= hi_pos) {
            TREE_C_FETCH(t0 + 8)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!block_live) {
            continue;
        }

        // Scores S^T (8 keys x 8 queries) on matrix units, 16 blocks of 8 dims in order.
        simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
        for (int b = 0; b < 16; ++b) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, ks + 8 * b, 128);
            simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
        }
        simdgroup_store(s_t, tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Tile softmax: 4 lanes a query, 2 keys a lane, combined pairwise (xor 1, 2).
        float e0 = -INFINITY;
        float e1 = -INFINITY;
        {
            const int p0 = t0 + kp2;
            const int p1 = p0 + 1;
            if (live && p0 <= hi_pos) {
                float b0 = 0.0f;
                if (!chunk_far) {
                    const int dist0 = (ctx_len - p0) + depth_q;
                    if (dist0 < EXTENT) b0 = static_cast<float>(pr[int64_t(dist0) * prof_s3]);
                }
                e0 = tl[kp2 * 8 + qi] + b0;
            }
            if (live && p1 <= hi_pos) {
                float b1 = 0.0f;
                if (!chunk_far) {
                    const int dist1 = (ctx_len - p1) + depth_q;
                    if (dist1 < EXTENT) b1 = static_cast<float>(pr[int64_t(dist1) * prof_s3]);
                }
                e1 = tl[(kp2 + 1) * 8 + qi] + b1;
            }
        }
        float tile_max = metal::max(e0, e1);
        tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
        const float m_new = metal::max(m_run, tile_max);
        const float alpha = (m_run == -INFINITY)
            ? 0.0f
            : ((m_new == -INFINITY) ? 1.0f : metal::fast::exp(m_run - m_new));
        e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
        e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
        float part_sum = e0 + e1;
        part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
        part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
        l_run = l_run * alpha + part_sum;
        m_run = m_new;
        pt[qi * 8 + kp2] = e0;
        pt[qi * 8 + kp2 + 1] = e1;
        fc[qi * 8 + kp2] = alpha;
        fc[qi * 8 + kp2 + 1] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 p8, f8;
        simdgroup_load(p8, pt, 8);
        simdgroup_load(f8, fc, 8);
        for (int b = 0; b < 16; ++b) {
            simdgroup_float8x8 vb;
            simdgroup_load(vb, vs + 8 * b, 128);
            acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
            acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
            simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
        }
    }
    #undef TREE_C_FETCH
    if (!block_live) {
        return;
    }
    const int nqpad = 8 * ((nq + 7) / 8);
    const size_t row0 = (size_t(c) * size_t(KH) + size_t(g)) * size_t(nqpad) + size_t(8 * qb);
    for (int b = 0; b < 16; ++b) {
        simdgroup_store(acc_o[b], po + row0 * 128u + 8 * b, 128);
    }
    if (live && (lane % 4) == 0) {
        pm[row0 + size_t(qi)] = m_run;
        pl[row0 + size_t(qi)] = l_run;
    }

// END _TREE_REL_ATTEND_PARTIALS_C_SOURCE

// MARK: - _TREE_REL_ATTEND_MERGE_C_SOURCE

    // Merge Class C committed global chunks 0 .. (ctx_len - 1) / CHUNK (skipping cleanly when
    // ctx_len == 0 so uninitialized chunks are NEVER read!), fold visible tree ancestor rows
    // kr/vr in exact preorder anc_masks[r] bit order via 4-simdgroup TG dot-product reduction,
    // fold sink[r, h], and apply optional exact inline sigmoid(gate).
    // Grid: (128 * QH, W, 1); Threadgroup: (128, 1, 1).
    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_threadgroup.x);
    const int sg = d >> 5;
    const int lane = d & 31;
    const int rows = int(q_shape[1]);
    const int nqpad = 8 * ((GROUP * rows + 7) / 8);
    const int g = h / GROUP;
    const int q2 = GROUP * r + (h % GROUP);
    const int ctx_len = int(params[0]);
    const int n_chunks = (ctx_len > 0) ? ((ctx_len - 1) / CHUNK + 1) : 0;

    float big = -INFINITY;
    float denom = 0.0f;
    float acc = 0.0f;

    // 1. Reduce committed global chunks 0 .. n_chunks - 1 (exact same order as attend.py:_MERGE_C).
    if (n_chunks > 0) {
        for (int c = 0; c < n_chunks; ++c) {
            const size_t at = (size_t(c) * size_t(KH) + size_t(g)) * size_t(nqpad) + size_t(q2);
            big = metal::max(big, pm[at]);
        }
        for (int c = 0; c < n_chunks; ++c) {
            const size_t at = (size_t(c) * size_t(KH) + size_t(g)) * size_t(nqpad) + size_t(q2);
            const float mc = pm[at];
            const float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - big);
            denom = metal::fma(pl[at], w, denom);
            acc = metal::fma(po[at * 128u + size_t(d)], w, acc);
        }
    }

    // 2. Fold visible tree ancestor keys kr/vr in exact preorder anc_masks[r] bit order.
    const float scale = as_type<float>(uint(SCALE));
    const float q_d = scale * static_cast<float>(
        q[int64_t(r) * q_strides[1] + int64_t(h) * q_strides[2] + int64_t(d) * q_strides[3]]
    );
    const device T* kr_g = kr + int64_t(g) * kr_strides[1];
    const device T* vr_g = vr + int64_t(g) * vr_strides[1];
    const int64_t kr_s2 = kr_strides[2];
    const int64_t vr_s2 = vr_strides[2];
    const int64_t kr_s3 = kr_strides[3];
    const int64_t vr_s3 = vr_strides[3];
    const device T* prof_rh = prof + int64_t(r) * prof_strides[1] + int64_t(h) * prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];
    const int depth_r = depths[r];

    threadgroup float tg_dot[4];
    uint rem_mask = anc_masks[r];
    while (rem_mask != 0u) {
        const int j = int(metal::ctz(rem_mask));
        rem_mask &= (rem_mask - 1u);
        if (j >= rows) break;

        const float k_d = static_cast<float>(kr_g[int64_t(j) * kr_s2 + int64_t(d) * kr_s3]);
        const float v_d = static_cast<float>(vr_g[int64_t(j) * vr_s2 + int64_t(d) * vr_s3]);

        const float sg_sum = simd_sum(q_d * k_d);
        if (lane == 0) {
            tg_dot[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qk = (tg_dot[0] + tg_dot[1]) + (tg_dot[2] + tg_dot[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int dist = depth_r - depths[j];
        const float bias = (dist >= 0 && dist < EXTENT)
            ? static_cast<float>(prof_rh[int64_t(dist) * prof_s3])
            : 0.0f;
        const float logit = qk + bias;

        if (logit <= big) {
            if (big != -INFINITY) {
                const float w = metal::fast::exp(logit - big);
                acc = metal::fma(w, v_d, acc);
                denom += w;
            }
        } else {
            const float keep = (big == -INFINITY) ? 0.0f : metal::fast::exp(big - logit);
            acc = metal::fma(acc, keep, v_d);
            denom = metal::fma(denom, keep, 1.0f);
            big = logit;
        }
    }

    // 3. Fold per-(row, head) attention sink logit (value = 0) + optional exact inline sigmoid(gate).
    const float sink_logit = static_cast<float>(
        sink[int64_t(r) * sink_strides[1] + int64_t(h) * sink_strides[2]]
    );
    if (sink_logit <= big) {
        if (big != -INFINITY) {
            denom += metal::fast::exp(sink_logit - big);
        }
    } else {
        const float keep = (big == -INFINITY) ? 0.0f : metal::fast::exp(big - sink_logit);
        acc = acc * keep;
        denom = metal::fma(denom, keep, 1.0f);
        big = sink_logit;
    }

    const float raw_o = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t at = (size_t(r) * size_t(QH) + size_t(h)) * 128u + size_t(d);
    if (HAS_GATE) {
        const float hv = static_cast<float>(static_cast<T>(raw_o));
        const float gx = static_cast<float>(
            gate[int64_t(r) * gate_strides[1] + int64_t(h * 128 + d) * gate_strides[2]]
        );
        out[at] = static_cast<T>(hv * tree_precise_sigmoid(gx));
    } else {
        out[at] = static_cast<T>(raw_o);
    }

// END _TREE_REL_ATTEND_MERGE_C_SOURCE

// MARK: - _TREE_ATTN_OUTPUT_SOURCE

    // Fused Stage C for DFlash2 tree verify (modeled on fast/attn_output.py):
    // Chunked exact-divisor RCH (4 for W=4/12, 8 for W=8/16/32) projection hg @ wo.T
    // with compile-time UNIT_STRIDE dead-branch elimination (zero register bloat/spills!),
    // vectorized 8-byte loads for hg (tree_load_x4) & wo (vec<T, 4> = 2x32-bit regs matching
    // fast/attn_output.py lines 76-95), fused with tree-aware 4-tap static attn_sconv
    // indexed by hist_idx[W, 4] + optional residual add.
    // Grid: ((OUT_DIM / 8) * 128, 1, 1); Threadgroup: (128, 1, 1) (2 output rows per simdgroup).
    const int group = int(threadgroup_position_in_grid.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int hidden = int(wo_shape[1]);
    const int width = int(wo_shape[0]);
    const int first = group * 8 + sg * 2;
    const size_t wo_s0 = size_t(wo_strides[0]);
    const size_t hg_s1 = size_t(hg_strides[1]);
    constexpr bool unit_stride = UNIT_STRIDE;
    const device T* weights = wo + size_t(first) * wo_s0;

    threadgroup float tg_hist[8][W + 3];
    if (lane == 0) {
        for (int o = 0; o < 2; ++o) {
            const int c = first + o;
            const int lo_idx = sg * 2 + o;
            for (int t = 0; t < 3; ++t) {
                tg_hist[lo_idx][t] = HAS_TAIL
                    ? tail[int64_t(t) * tail_strides[1] + int64_t(c) * tail_strides[2]]
                    : 0.0f;
            }
        }
    }

    constexpr bool FULL_CHUNK = (W % RCH) == 0;
    const int n_spans = hidden / 128;
    for (int r0 = 0; r0 < W; r0 += RCH) {
        float sum[RCH][2];
        for (int w = 0; w < RCH; ++w) {
            for (int o = 0; o < 2; ++o) {
                sum[w][o] = 0.0f;
            }
        }
        if (unit_stride) {
            const device T* hg_base = hg + size_t(r0) * hg_s1 + size_t(4 * lane);
            const device T* wo_base = weights + size_t(4 * lane);
            for (int span = 0; span < n_spans; ++span) {
                const size_t soff = size_t(span) * 128u;
                float gated[RCH][4];
                for (int w = 0; w < RCH; ++w) {
                    if (FULL_CHUNK || (r0 + w) < W) {
                        tree_load_x4(hg_base + size_t(w) * hg_s1 + soff, gated[w]);
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            gated[w][k] = 0.0f;
                        }
                    }
                }
                for (int o = 0; o < 2; ++o) {
                    const vec<T, 4> wt = *reinterpret_cast<const device vec<T, 4>*>(
                        wo_base + size_t(o) * wo_s0 + soff
                    );
                    for (int w = 0; w < RCH; ++w) {
                        for (int k = 0; k < 4; ++k) {
                            sum[w][o] += static_cast<float>(wt[k]) * gated[w][k];
                        }
                    }
                }
            }
        } else {
            const int64_t wo_s1 = wo_strides[1];
            const int64_t hg_s2 = hg_strides[2];
            for (int span = 0; span < n_spans; ++span) {
                const int col = span * 128 + 4 * lane;
                float gated[RCH][4];
                for (int w = 0; w < RCH; ++w) {
                    if (FULL_CHUNK || (r0 + w) < W) {
                        const device T* hp = hg + int64_t(r0 + w) * int64_t(hg_s1);
                        for (int k = 0; k < 4; ++k) {
                            gated[w][k] = static_cast<float>(hp[int64_t(col + k) * hg_s2]);
                        }
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            gated[w][k] = 0.0f;
                        }
                    }
                }
                for (int o = 0; o < 2; ++o) {
                    const device T* wp = weights + int64_t(o) * int64_t(wo_s0);
                    T wt[4];
                    for (int k = 0; k < 4; ++k) {
                        wt[k] = wp[int64_t(col + k) * wo_s1];
                    }
                    for (int w = 0; w < RCH; ++w) {
                        for (int k = 0; k < 4; ++k) {
                            sum[w][o] += static_cast<float>(wt[k]) * gated[w][k];
                        }
                    }
                }
            }
        }
        for (int w = 0; w < RCH; ++w) {
            for (int o = 0; o < 2; ++o) {
                for (ushort hop = 16; hop != 0; hop /= 2) {
                    sum[w][o] += simd_shuffle_down(sum[w][o], hop);
                }
            }
        }
        if (lane == 0) {
            for (int o = 0; o < 2; ++o) {
                const int c = first + o;
                const int lo_idx = sg * 2 + o;
                for (int w = 0; w < RCH; ++w) {
                    if (FULL_CHUNK || (r0 + w) < W) {
                        const float y = static_cast<float>(static_cast<T>(sum[w][o]));
                        tg_hist[lo_idx][3 + r0 + w] = y;
                        rows[size_t(r0 + w) * size_t(width) + size_t(c)] = y;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        const float divisor = as_type<float>(uint(DIVISOR));
        const int64_t h_s0 = hist_idx_strides[0];
        const int64_t h_s1 = hist_idx_strides[1];
        for (int o = 0; o < 2; ++o) {
            const int c = first + o;
            const int lo_idx = sg * 2 + o;
            float w_c[4];
            for (int j = 0; j < 4; ++j) {
                w_c[j] = cw[int64_t(j) * cw_strides[0] + int64_t(c) * cw_strides[1]];
            }
            for (int r = 0; r < W; ++r) {
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int lag = 3 - j;
                    const int idx = hist_idx[int64_t(r) * h_s0 + int64_t(lag) * h_s1];
                    const float h_val = tg_hist[lo_idx][idx];
                    if (FORM == 0) {
                        acc += h_val * w_c[j];
                    } else {
                        acc = metal::fma(h_val, w_c[j], acc);
                    }
                }
                const float x_cur = tg_hist[lo_idx][3 + r];
                const float value = (x_cur + acc) / divisor;
                const float conv = static_cast<float>(static_cast<T>(value));
                const size_t at = size_t(r) * size_t(width) + size_t(c);
                if (BOUNDARY) {
                    partial[at] = conv;
                } else {
                    partial[at] = conv + static_cast<float>(
                        x[int64_t(r) * x_strides[1] + int64_t(c) * x_strides[2]]
                    );
                }
            }
        }
    }

// END _TREE_ATTN_OUTPUT_SOURCE

// MARK: - _TREE_MOE_COMBINE_CONV_SOURCE

    // One thread per hidden column c in 0..HIDDEN-1.
    // Combines TOP_K expert down-projections per tree row, then runs tree-aware 4-tap
    // static mlp_sconv along hist_idx[W, 4] and adds residual partial in one dispatch.
    const uint c = thread_position_in_grid.x;
    if (c >= uint(HIDDEN)) return;
    const uint W = uint(partial_shape[0]);

    float xrow[MAX_W];
    for (uint r = 0; r < W; ++r) {
        float acc = 0.0f;
        for (uint k = 0; k < uint(TOP_K); ++k) {
            const uint p = r * uint(TOP_K) + k;
            const float v = raw[size_t(p) * size_t(HIDDEN) + size_t(c)];
            T q;
            if (FP4) {
                const float scale = mid_outer[p] * expert_outer[experts[p]];
                q = static_cast<T>(v * scale);
            } else {
                q = static_cast<T>(v);
            }
            const float w = static_cast<float>(q) * prob[p];
            const float u = w + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        xrow[r] = x3;
        taps[size_t(r) * size_t(HIDDEN) + size_t(c)] = x3;
    }

    float tprev[3];
    for (uint t = 0; t < 3u; ++t) {
        tprev[t] = tail[t * tail_strides[0] + c * tail_strides[1]];
    }
    float cw[4];
    for (uint j = 0; j < 4u; ++j) {
        cw[j] = conv_w[j * conv_w_strides[0] + c * conv_w_strides[1]];
    }
    const float divisor = as_type<float>(uint(DIVISOR));

    for (uint r = 0; r < W; ++r) {
        float cacc = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            const uint lag = 3u - j;
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            const float h_val = (idx < 3) ? tprev[idx] : xrow[idx - 3];
            if (CONV_FORM == 0) {
                cacc += h_val * cw[j];
            } else {
                cacc = metal::fma(h_val, cw[j], cacc);
            }
        }
        const float value = (xrow[r] + cacc) / divisor;
        const T conv = static_cast<T>(value);
        const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + static_cast<float>(conv);
        out[size_t(r) * size_t(HIDDEN) + size_t(c)] = static_cast<T>(sum);
    }

// END _TREE_MOE_COMBINE_CONV_SOURCE

// MARK: - _TREE_COMPACT_KV_CONV_SOURCE

    // Single-dispatch gather of winning path_rows for K/V and all 4 float32 conv tails.
    // dims = [W_TREE, KEPT].
    const uint gid = thread_position_in_grid.x;
    const uint w_tree = dims[0];
    const uint kept = dims[1];
    const uint n_kv = uint(KH) * kept * uint(HD);
    const uint n0 = uint(KEEP) * uint(W0);
    const uint n1 = uint(KEEP) * uint(W1);
    const uint n2 = uint(KEEP) * uint(W2);
    const uint n3 = uint(KEEP) * uint(W3);

    if (gid < n_kv) {
        const uint d = gid % uint(HD);
        const uint i = (gid / uint(HD)) % kept;
        const uint h = gid / (uint(HD) * kept);
        const uint src_r = uint(path_rows[i]);
        sel_k[gid] = k_rows[(size_t(h) * size_t(w_tree) + size_t(src_r)) * size_t(HD) + size_t(d)];
        return;
    }
    uint off = gid - n_kv;
    if (off < n_kv) {
        const uint d = off % uint(HD);
        const uint i = (off / uint(HD)) % kept;
        const uint h = off / (uint(HD) * kept);
        const uint src_r = uint(path_rows[i]);
        sel_v[off] = v_rows[(size_t(h) * size_t(w_tree) + size_t(src_r)) * size_t(HD) + size_t(d)];
        return;
    }
    off -= n_kv;
    if (off < n0) {
        const uint r = off / uint(W0);
        const uint c = off % uint(W0);
        const uint seq = kept + r;
        o0[off] = (seq < uint(KEEP))
            ? t0[size_t(seq) * size_t(W0) + size_t(c)]
            : p0[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W0) + size_t(c)];
        return;
    }
    off -= n0;
    if (off < n1) {
        const uint r = off / uint(W1);
        const uint c = off % uint(W1);
        const uint seq = kept + r;
        o1[off] = (seq < uint(KEEP))
            ? t1[size_t(seq) * size_t(W1) + size_t(c)]
            : p1[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W1) + size_t(c)];
        return;
    }
    off -= n1;
    if (off < n2) {
        const uint r = off / uint(W2);
        const uint c = off % uint(W2);
        const uint seq = kept + r;
        o2[off] = (seq < uint(KEEP))
            ? t2[size_t(seq) * size_t(W2) + size_t(c)]
            : p2[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W2) + size_t(c)];
        return;
    }
    off -= n2;
    if (off < n3) {
        const uint r = off / uint(W3);
        const uint c = off % uint(W3);
        const uint seq = kept + r;
        o3[off] = (seq < uint(KEEP))
            ? t3[size_t(seq) * size_t(W3) + size_t(c)]
            : p3[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W3) + size_t(c)];
    }

// END _TREE_COMPACT_KV_CONV_SOURCE
