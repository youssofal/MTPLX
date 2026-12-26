// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of attend_nax.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _NAX_HEADER

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline float mtplx_nax_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float mtplx_nax_depth_tau(int pos_plus_1, float log_floor, float log_alpha) {
    const float d = static_cast<float>(pos_plus_1) / log_floor;
    const float m = (d > 1.0f) ? d : 1.0f;
    return 1.0f + log_alpha * metal::precise::log(m);
}

// END _NAX_HEADER

// MARK: - _NAX_ATTEND_CORE

    constexpr int BK_TILE = 32;
    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int qhead = kv_head * G + sg;

    // Apple NAX 16x32 / 16x128 cooperative-tensor lane coordinates:
    // lane holds rows (fm, fm + 8) and 4 consecutive columns (fn .. fn + 3) per 16-wide tile.
    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const bool oka = (ra < W);
    const bool okb = (rb < W);

    int ctx_len = 0;
    int valid_count = 0;
    int newest = 0;
    int win = 0;
    if constexpr (PACKED_PARAMS) {
        (void)pos_in;
        (void)cnt_in;
        (void)nw_in;
        (void)WINDOW_SIZE;
        const int pbase = b * PARAM_STRIDE;
        ctx_len = int(params[pbase + 0]);
        valid_count = int(params[pbase + 1]);
        newest = int(params[pbase + 2]);
        win = int(params[pbase + 3]);
    } else {
        (void)params;
        (void)PARAM_STRIDE;
        ctx_len = int(pos_in[0]);
        valid_count = int(cnt_in[0]);
        newest = int(nw_in[0]);
        win = WINDOW_SIZE;
    }

    const int cap = int(kc_shape[2]);
    // The global bank starts after each slot's left padding. Rebase both physical
    // pointers once so near/far tiles and relative distances stay in logical space.
    const int base = HAS_BANK_START ? metal::clamp(int(nw_in[b]), 0, cap) : 0;
    valid_count = metal::clamp(valid_count, 0, cap - base);

    // Per-lane tree / causal metadata and global log-scaling tau.
    const float base_scale_log2 = as_type<float>(uint(SCALE_LOG2));
    const float log2e = as_type<float>(uint(LOG2E_BITS));
    if constexpr (!(APPLY_TAU && GLOBAL)) {
        (void)ctx_len;
        (void)LOG_FLOOR;
        (void)LOG_ALPHA;
    }
    if constexpr (!TREE) {
        (void)anc_masks;
        (void)depths;
    }

    int dep[2] = {0, 0};
    uint amask[2] = {0u, 0u};
    if constexpr (TREE) {
        if (oka) { dep[0] = int(depths[b * W + ra]); amask[0] = anc_masks[b * W + ra]; }
        if (okb) { dep[1] = int(depths[b * W + rb]); amask[1] = anc_masks[b * W + rb]; }
    } else {
        dep[0] = oka ? ra : 0;
        dep[1] = okb ? rb : 0;
    }

    float qk_scale[2] = {base_scale_log2, base_scale_log2};
    float b_scale[2] = {log2e, log2e};
    if constexpr (APPLY_TAU && GLOBAL) {
        const float log_floor = as_type<float>(uint(LOG_FLOOR));
        const float log_alpha = as_type<float>(uint(LOG_ALPHA));
        if (oka) {
            const float tau0 = mtplx_nax_depth_tau(ctx_len + dep[0] + 1, log_floor, log_alpha);
            qk_scale[0] = base_scale_log2 * tau0;
            b_scale[0] = log2e * tau0;
        }
        if (okb) {
            const float tau1 = mtplx_nax_depth_tau(ctx_len + dep[1] + 1, log_floor, log_alpha);
            qk_scale[1] = base_scale_log2 * tau1;
            b_scale[1] = log2e * tau1;
        }
    }

    // Online softmax state in registers (finite floor -1e30f prevents -inf - (-inf) = NaN on masked tiles).
    float m[2] = {-1e30f, -1e30f};
    float den[2] = {0.0f, 0.0f};
    if (split == 0) {
        if (oka) {
            m[0] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(ra) * sink_strides[1] + int64_t(qhead) * sink_strides[2]]
            ) * log2e;
            den[0] = 1.0f;
        }
        if (okb) {
            m[1] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(rb) * sink_strides[1] + int64_t(qhead) * sink_strides[2]]
            ) * log2e;
            den[1] = 1.0f;
        }
    }

    // Zero-TG register-resident Q cooperative tensor & NAX matmul2d ops (reduced_precision=true).
    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const device T* q_bh = q + int64_t(b) * q_strides[0] + int64_t(qhead) * q_strides[2];
    dtensor tQ(const_cast<device T*>(q_bh), ext2{D, W}, str2{int32_t(q_strides[3]), int32_t(q_strides[1])});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK_TILE, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    if constexpr (W == 16) {
        Qc.load(tQ.template slice<D, 16>(0, 0));
    } else {
        Qc.load(tQ.slice(0, 0));
    }
    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(tQ.template slice<D, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, kslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    // Ring-buffer contiguous segment decomposition for committed keys [0 .. valid_count - 1].
    const int ring_start = (!GLOBAL && cap > 0 && valid_count > 0)
        ? (((newest + 1 - valid_count) % cap + cap) % cap)
        : 0;
    const int seg1_len = (valid_count > 0)
        ? (GLOBAL ? valid_count : metal::min(valid_count, cap - ring_start))
        : 0;
    const int seg2_len = valid_count - seg1_len;

    const int raw_chunk = (valid_count + NSPLITS - 1) / NSPLITS;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int kbeg = split * chunk_c;
    const int kend = metal::min(kbeg + chunk_c, valid_count);

    const device T* k_head = kc + int64_t(b) * kc_strides[0] + int64_t(kv_head) * kc_strides[1] + int64_t(base) * kc_strides[2];
    const device T* v_head = vc + int64_t(b) * vc_strides[0] + int64_t(kv_head) * vc_strides[1] + int64_t(base) * vc_strides[2];
    const int32_t k_s2 = int32_t(kc_strides[2]);
    const int32_t k_s3 = int32_t(kc_strides[3]);
    const int32_t v_s2 = int32_t(vc_strides[2]);
    const int32_t v_s3 = int32_t(vc_strides[3]);

    // 1A. Dedicated bias-free far-plain loop on global layers (zero rel registers, zero branches!).
    int seg0_off = 0;
    if constexpr (GLOBAL) {
        const int s_beg = kbeg;
        const int s_end = metal::min(kend, seg1_len);
        const int seg_len = s_end - s_beg;
        if (seg_len > 0) {
            const int plain_keys = metal::min(seg_len, metal::max(0, (valid_count - EXTENT + 1) - s_beg));
            const int plain_end = (plain_keys / BK_TILE) * BK_TILE;
            if (plain_end > 0) {
                dtensor tK(const_cast<device T*>(k_head + int64_t(s_beg) * int64_t(k_s2)),
                           ext2{D, seg_len}, str2{k_s3, k_s2});
                dtensor tV(const_cast<device T*>(v_head + int64_t(s_beg) * int64_t(v_s2)),
                           ext2{D, seg_len}, str2{v_s3, v_s2});
                for (; seg0_off < plain_end; seg0_off += BK_TILE) {
                    auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                    {
                        auto ks = tK.template slice<D, BK_TILE>(0, seg0_off);
                        qk_op.run(Qc, ks, Sc);
                    }
                    float mx_[2] = {m[0], m[1]};
                    float f[2];
                    float sum[2] = {0.0f, 0.0f};
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const bool okr = (h != 0) ? okb : oka;
                        const float e = okr ? (Sc[i] * qk_scale[h]) : -INFINITY;
                        Sc[i] = e;
                        mx_[h] = metal::max(mx_[h], e);
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                        f[r] = metal::fast::exp2(m[r] - mx_[r]);
                        m[r] = mx_[r];
                    }
                    auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                        Ph[i] = T(p);
                        sum[h] += p;
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        sum[r] += simd_shuffle_xor(sum[r], 1);
                        sum[r] += simd_shuffle_xor(sum[r], 8);
                        den[r] = metal::fma(den[r], f[r], sum[r]);
                    }
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < D / 2; ++i) {
                        Oc[i] *= f[(i >> 2) & 1];
                    }
                    auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                    {
                        auto vs = tV.template slice<D, BK_TILE>(0, seg0_off);
                        pv_op.run(Pc, vs, Oc);
                    }
                }
            }
        }
    }

    // Check if this split still has near / sliding / tail committed keys or own/tree rows.
    const bool has_near_seg0 = (metal::min(kend, seg1_len) - kbeg) > seg0_off;
    const bool has_near_seg1 = (!GLOBAL) && (seg2_len > 0) && (metal::min(kend, valid_count) > metal::max(kbeg, seg1_len));
    const bool has_own_rows = (split == NSPLITS - 1);

    if (has_near_seg0 || has_near_seg1 || has_own_rows) {
        const int64_t rop_s0 = rel_or_prof_strides[0];
        const int64_t rop_s1 = rel_or_prof_strides[1];
        const int64_t rop_s2 = rel_or_prof_strides[2];
        const int64_t rop_s3 = rel_or_prof_strides[3];
        const device T* rop_bh = rel_or_prof + int64_t(b) * rop_s0 + int64_t(qhead) * rop_s2;
        const device T* rop_a = rop_bh + int64_t(oka ? ra : 0) * rop_s1;
        const device T* rop_b = rop_bh + int64_t(okb ? rb : 0) * rop_s1;

        // Register-cached rel_h[2][RD] for on-the-fly relative bias (only live in near loop!).
        float rel_a[USE_REL_ONFLY ? RD : 1];
        float rel_b[USE_REL_ONFLY ? RD : 1];
        if constexpr (USE_REL_ONFLY) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                rel_a[rd] = oka ? static_cast<float>(rop_a[int64_t(rd) * rop_s3]) : 0.0f;
                rel_b[rd] = okb ? static_cast<float>(rop_b[int64_t(rd) * rop_s3]) : 0.0f;
            }
        } else {
            (void)rel_a;
            (void)rel_b;
            (void)rel_basis;
            (void)rel_basis_strides;
            (void)REL_BASIS_T;
        }

        auto eval_rel_bias = [&](int h, int dist) -> float {
            if (dist < 0 || dist >= EXTENT) return 0.0f;
            if constexpr (USE_REL_ONFLY) {
                const int64_t rb_s_rd = REL_BASIS_T ? rel_basis_strides[1] : rel_basis_strides[0];
                const int64_t rb_s_dist = REL_BASIS_T ? rel_basis_strides[0] : rel_basis_strides[1];
                const device TB* rbc = rel_basis + int64_t(dist) * rb_s_dist;
                float b_acc = 0.0f;
                if constexpr (REL_BASIS_T && (RD % 4 == 0)) {
                    if (rb_s_rd == 1 && ((rb_s_dist & 3) == 0)) {
                        const device vec<TB, 4>* rb4 = reinterpret_cast<const device vec<TB, 4>*>(rbc);
                        #pragma clang loop unroll(full)
                        for (int rd4 = 0; rd4 < RD / 4; ++rd4) {
                            const float4 rv4 = (h != 0)
                                ? float4(rel_b[rd4 * 4 + 0], rel_b[rd4 * 4 + 1], rel_b[rd4 * 4 + 2], rel_b[rd4 * 4 + 3])
                                : float4(rel_a[rd4 * 4 + 0], rel_a[rd4 * 4 + 1], rel_a[rd4 * 4 + 2], rel_a[rd4 * 4 + 3]);
                            b_acc += metal::dot(rv4, float4(rb4[rd4]));
                        }
                        return b_acc;
                    }
                }
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const float rv = (h != 0) ? rel_b[rd] : rel_a[rd];
                    b_acc = metal::fma(rv, static_cast<float>(rbc[int64_t(rd) * rb_s_rd]), b_acc);
                }
                return b_acc;
            } else {
                const device T* pr = (h != 0) ? rop_b : rop_a;
                return static_cast<float>(pr[int64_t(dist) * rop_s3]);
            }
        };

        // 1B. Near / Sliding committed segments.
        constexpr int N_SEGS = GLOBAL ? 1 : 2;
        for (int seg_id = 0; seg_id < N_SEGS; ++seg_id) {
            if (seg_id == 1 && seg2_len <= 0) break;
            const int s_beg = (seg_id == 0) ? kbeg : metal::max(kbeg, seg1_len);
            const int s_end = (seg_id == 0) ? metal::min(kend, seg1_len) : metal::min(kend, valid_count);
            const int seg_len = s_end - s_beg;
            int off = (seg_id == 0) ? seg0_off : 0;
            if (off >= seg_len) continue;

            const int phys_start = (seg_id == 0) ? (ring_start + s_beg) : (s_beg - seg1_len);
            dtensor tK(const_cast<device T*>(k_head + int64_t(phys_start) * int64_t(k_s2)),
                       ext2{D, seg_len}, str2{k_s3, k_s2});
            dtensor tV(const_cast<device T*>(v_head + int64_t(phys_start) * int64_t(v_s2)),
                       ext2{D, seg_len}, str2{v_s3, v_s2});

            for (; off < seg_len; off += BK_TILE) {
                const bool full = (off + BK_TILE <= seg_len);
                const int tile_len = full ? BK_TILE : (seg_len - off);
                const int log_k0 = s_beg + off;
                auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                if (full) {
                    auto ks = tK.template slice<D, BK_TILE>(0, off);
                    qk_op.run(Qc, ks, Sc);
                } else {
                    auto ks = tK.slice(0, off);
                    qk_op.run(Qc, ks, Sc);
                }

                float mx_[2] = {m[0], m[1]};
                float f[2];
                float sum[2] = {0.0f, 0.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const bool okr = (h != 0) ? okb : oka;
                    const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                    float e = -INFINITY;
                    if (okr && (full || k_local < tile_len)) {
                        const int dist = (valid_count - (log_k0 + k_local)) + dep[h];
                        if (GLOBAL || (dist >= 0 && dist < win)) {
                            const float bias = eval_rel_bias(h, dist);
                            e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                        }
                    }
                    Sc[i] = e;
                    mx_[h] = metal::max(mx_[h], e);
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                    f[r] = metal::fast::exp2(m[r] - mx_[r]);
                    m[r] = mx_[r];
                }
                auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                    Ph[i] = T(p);
                    sum[h] += p;
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    sum[r] += simd_shuffle_xor(sum[r], 1);
                    sum[r] += simd_shuffle_xor(sum[r], 8);
                    den[r] = metal::fma(den[r], f[r], sum[r]);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < D / 2; ++i) {
                    Oc[i] *= f[(i >> 2) & 1];
                }
                auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                if (full) {
                    auto vs = tV.template slice<D, BK_TILE>(0, off);
                    pv_op.run(Pc, vs, Oc);
                } else {
                    auto vs = tV.slice(0, off);
                    pv_op.run(Pc, vs, Oc);
                }
            }
        }

        // 2. Own / Tree rows [0 .. W - 1] (single dynamic tile since W <= 16 < BK_TILE = 32).
        if (has_own_rows) {
            const device T* kr_head = kr + int64_t(b) * kr_strides[0] + int64_t(kv_head) * kr_strides[1];
            const device T* vr_head = vr + int64_t(b) * vr_strides[0] + int64_t(kv_head) * vr_strides[1];
            dtensor tKR(const_cast<device T*>(kr_head),
                        ext2{D, W}, str2{int32_t(kr_strides[3]), int32_t(kr_strides[2])});
            dtensor tVR(const_cast<device T*>(vr_head),
                        ext2{D, W}, str2{int32_t(vr_strides[3]), int32_t(vr_strides[2])});
            auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
            {
                auto ks = tKR.slice(0, 0);
                qk_op.run(Qc, ks, Sc);
            }

            float mx_[2] = {m[0], m[1]};
            float f[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int kc_idx = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && kc_idx < W) {
                    bool vis = false;
                    int dist = 0;
                    if constexpr (TREE) {
                        vis = (((amask[h] >> uint(kc_idx)) & 1u) != 0u);
                        if (vis) {
                            dist = dep[h] - int(depths[b * W + kc_idx]);
                            if (!GLOBAL && (dist < 0 || dist >= win)) vis = false;
                        }
                    } else {
                        dist = dep[h] - kc_idx;
                        vis = (dist >= 0) && (GLOBAL || dist < win);
                    }
                    if (vis) {
                        const float bias = eval_rel_bias(h, dist);
                        e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                    }
                }
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                f[r] = metal::fast::exp2(m[r] - mx_[r]);
                m[r] = mx_[r];
            }
            auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                Ph[i] = T(p);
                sum[h] += p;
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                sum[r] += simd_shuffle_xor(sum[r], 1);
                sum[r] += simd_shuffle_xor(sum[r], 8);
                den[r] = metal::fma(den[r], f[r], sum[r]);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < D / 2; ++i) {
                Oc[i] *= f[(i >> 2) & 1];
            }
            auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
            {
                auto vs = tVR.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }
    }

// END _NAX_ATTEND_CORE

// MARK: - _NAX_EPILOGUE_DIRECT

    // Direct epilogue (`NSPLITS == 1`): normalize in registers, apply optional inline sigmoid(gate),
    // and store directly as coalesced vec<T, 4> to OUT [B, W, QH * D] (avoids Metal 4.0
    // cooperative_tensor<bfloat>::load/store compiler bug on dynamic W in 9..15).
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    device T* out_bh = out
        + size_t(b) * size_t(W) * size_t(QH * D)
        + size_t(qhead) * size_t(D);
    device T* out_ra = out_bh + size_t(oka ? ra : 0) * size_t(QH * D);
    device T* out_rb = out_bh + size_t(okb ? rb : 0) * size_t(QH * D);

    if constexpr (HAS_GATE) {
        const int64_t g_s1 = gate_strides[1];
        const int64_t g_s2 = gate_strides[2];
        const device T* g_bh = gate
            + int64_t(b) * gate_strides[0]
            + int64_t(qhead * D) * g_s2;
        const device T* g_ra = g_bh + int64_t(oka ? ra : 0) * g_s1;
        const device T* g_rb = g_bh + int64_t(okb ? rb : 0) * g_s1;
        #pragma clang loop unroll(full)
        for (int t = 0; t < D / 16; ++t) {
            const int col0 = t * 16 + int(fn);
            if (oka) {
                vec<T, 4> va;
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                    const float gv = static_cast<float>(g_ra[int64_t(col0 + e) * g_s2]);
                    const float hv = static_cast<float>(static_cast<T>(Oc[t * 8 + e] * inv[0]));
                    va[e] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gv));
                }
                *reinterpret_cast<device vec<T, 4>*>(out_ra + size_t(col0)) = va;
            }
            if (okb) {
                vec<T, 4> vb;
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                    const float gv = static_cast<float>(g_rb[int64_t(col0 + e) * g_s2]);
                    const float hv = static_cast<float>(static_cast<T>(Oc[t * 8 + 4 + e] * inv[1]));
                    vb[e] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gv));
                }
                *reinterpret_cast<device vec<T, 4>*>(out_rb + size_t(col0)) = vb;
            }
        }
    } else {
        (void)gate;
        (void)gate_strides;
        #pragma clang loop unroll(full)
        for (int t = 0; t < D / 16; ++t) {
            const int col0 = t * 16 + int(fn);
            if (oka) {
                const vec<T, 4> va(
                    static_cast<T>(Oc[t * 8 + 0] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 1] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 2] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 3] * inv[0])
                );
                *reinterpret_cast<device vec<T, 4>*>(out_ra + size_t(col0)) = va;
            }
            if (okb) {
                const vec<T, 4> vb(
                    static_cast<T>(Oc[t * 8 + 4] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 5] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 6] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 7] * inv[1])
                );
                *reinterpret_cast<device vec<T, 4>*>(out_rb + size_t(col0)) = vb;
            }
        }
    }

// END _NAX_EPILOGUE_DIRECT

// MARK: - _NAX_EPILOGUE_SPLIT

    // Split-K epilogue (`NSPLITS > 1`): hardware-vectorized cooperative Oc.store to PART
    // [B, NSPLITS, W, QH, D] + race-free float2(m, den) writes from fn==0 lanes to ML.
    using ftensor = metal::tensor<device float, ext2, metal::tensor_inline>;
    device float* p_base = part
        + ((size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W) * size_t(QH) + size_t(qhead)) * size_t(D);
    ftensor tPart(p_base, ext2{D, W}, str2{1, QH * D});
    if constexpr (W == 16) {
        auto ps = tPart.template slice<D, 16>(0, 0);
        Oc.store(ps);
    } else {
        auto ps = tPart.slice(0, 0);
        Oc.store(ps);
    }
    if (fn == 0) {
        const size_t split_base = (size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W);
        if (oka) {
            const size_t idx0 = (split_base + size_t(ra)) * size_t(QH) + size_t(qhead);
            *reinterpret_cast<device float2*>(ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const size_t idx1 = (split_base + size_t(rb)) * size_t(QH) + size_t(qhead);
            *reinterpret_cast<device float2*>(ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }

// END _NAX_EPILOGUE_SPLIT

// MARK: - _NAX_MERGE_SOURCE

    // Cooperative 1-launch merge over all NSPLITS partials (log2-domain LSE + inline sigmoid(gate)).
    // Grid: (D * QH, W, B); Threadgroup: (D, 1, 1) (D = 128 -> 4 simdgroups).
    constexpr int MAX_TG_SPLITS = 128;
    constexpr int NSG = (D + 31) / 32;
    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= D) return;

    if (!HAS_GATE) {
        (void)gate;
        (void)gate_strides;
    }

    const size_t stride_s = size_t(W) * size_t(QH);
    const size_t base_bh = (size_t(b) * size_t(NSPLITS)) * stride_s
                         + size_t(r) * size_t(QH) + size_t(h);

    threadgroup float tg_w[MAX_TG_SPLITS];
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];

    float denom = 0.0f;
    float acc = 0.0f;

    if (NSPLITS <= MAX_TG_SPLITS && (D % 32) == 0) {
        const int sg = d >> 5;
        const int lane = d & 31;
        float local_m = -INFINITY;
        for (int s = d; s < NSPLITS; s += D) {
            local_m = metal::max(local_m, ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        local_m = simd_max(local_m);
        if (lane == 0) tg_m[sg] = local_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float big = -INFINITY;
        for (int g = 0; g < NSG; ++g) {
            big = metal::max(big, tg_m[g]);
        }

        float local_l = 0.0f;
        for (int s = d; s < NSPLITS; s += D) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            tg_w[s] = w;
            local_l = metal::fma(ms.y, w, local_l);
        }
        local_l = simd_sum(local_l);
        if (lane == 0) tg_l[sg] = local_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < NSG; ++g) {
            denom += tg_l[g];
        }
        for (int s = 0; s < NSPLITS; ++s) {
            const float w = tg_w[s];
            if (w != 0.0f) {
                acc = metal::fma(part[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    } else {
        float big = -INFINITY;
        for (int s = 0; s < NSPLITS; ++s) {
            big = metal::max(big, ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        for (int s = 0; s < NSPLITS; ++s) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            if (w != 0.0f) {
                denom = metal::fma(ms.y, w, denom);
                acc = metal::fma(part[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    }

    const float raw_o = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t at = (size_t(b) * size_t(W) + size_t(r)) * size_t(QH * D) + size_t(h) * size_t(D) + size_t(d);
    if (HAS_GATE) {
        const float hv = static_cast<float>(static_cast<T>(raw_o));
        const float gx = static_cast<float>(
            gate[int64_t(b) * gate_strides[0] + int64_t(r) * gate_strides[1] + int64_t(h * D + d) * gate_strides[2]]
        );
        out[at] = static_cast<T>(hv * mtplx_nax_merge_precise_sigmoid(gx));
    } else {
        out[at] = static_cast<T>(raw_o);
    }

// END _NAX_MERGE_SOURCE

// MARK: - _NAX_21ROW_CORE

    constexpr int BK_TILE = 32;
    constexpr int M_TOTAL = G * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 15) / 16;
    constexpr int Z_GROUPS = (Q_BLOCKS + NSG - 1) / NSG;

    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int b = bz / Z_GROUPS;
    const int zg = bz - b * Z_GROUPS;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    const int qb = zg * NSG + sg;
    const int m_base = qb * 16;

    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const int ma = m_base + ra;
    const int mb = m_base + rb;
    const bool oka = (ma < M_TOTAL);
    const bool okb = (mb < M_TOTAL);

    const int qhead_a = kv_head * G + (oka ? (ma / W) : 0);
    const int qhead_b = kv_head * G + (okb ? (mb / W) : 0);
    const int row_a = oka ? (ma % W) : 0;
    const int row_b = okb ? (mb % W) : 0;

    int ctx_len = 0;
    int valid_count = 0;
    int newest = 0;
    int win = 0;
    if constexpr (PACKED_PARAMS) {
        (void)pos_in;
        (void)cnt_in;
        (void)nw_in;
        (void)WINDOW_SIZE;
        const int pbase = b * PARAM_STRIDE;
        ctx_len = int(params[pbase + 0]);
        valid_count = int(params[pbase + 1]);
        newest = int(params[pbase + 2]);
        win = int(params[pbase + 3]);
    } else {
        (void)params;
        (void)PARAM_STRIDE;
        ctx_len = int(pos_in[0]);
        valid_count = int(cnt_in[0]);
        newest = int(nw_in[0]);
        win = WINDOW_SIZE;
    }

    const int cap = int(kc_shape[2]);
    valid_count = metal::min(valid_count, cap);
    if (valid_count < 0) valid_count = 0;

    const float base_scale_log2 = as_type<float>(uint(SCALE_LOG2));
    const float log2e = as_type<float>(uint(LOG2E_BITS));
    if constexpr (!(APPLY_TAU && GLOBAL)) {
        (void)ctx_len;
        (void)LOG_FLOOR;
        (void)LOG_ALPHA;
    }
    if constexpr (!TREE) {
        (void)anc_masks;
    }
    if constexpr (!(TREE || HAS_CHILD_POS)) {
        (void)depths;
    }

    int dep[2] = {0, 0};
    uint amask[2] = {0u, 0u};
    if constexpr (TREE) {
        if (oka) { dep[0] = int(depths[b * W + row_a]); amask[0] = anc_masks[b * W + row_a]; }
        if (okb) { dep[1] = int(depths[b * W + row_b]); amask[1] = anc_masks[b * W + row_b]; }
    } else if constexpr (HAS_CHILD_POS) {
        dep[0] = oka ? int(depths[b * W + row_a]) : 0;
        dep[1] = okb ? int(depths[b * W + row_b]) : 0;
    } else {
        dep[0] = oka ? row_a : 0;
        dep[1] = okb ? row_b : 0;
    }

    float qk_scale[2] = {base_scale_log2, base_scale_log2};
    float b_scale[2] = {log2e, log2e};
    if constexpr (APPLY_TAU && GLOBAL) {
        const float log_floor = as_type<float>(uint(LOG_FLOOR));
        const float log_alpha = as_type<float>(uint(LOG_ALPHA));
        if (oka) {
            const float tau0 = mtplx_nax_depth_tau(ctx_len + dep[0] + 1, log_floor, log_alpha);
            qk_scale[0] = base_scale_log2 * tau0;
            b_scale[0] = log2e * tau0;
        }
        if (okb) {
            const float tau1 = mtplx_nax_depth_tau(ctx_len + dep[1] + 1, log_floor, log_alpha);
            qk_scale[1] = base_scale_log2 * tau1;
            b_scale[1] = log2e * tau1;
        }
    }

    float m[2] = {-1e30f, -1e30f};
    float den[2] = {0.0f, 0.0f};
    if (split == 0) {
        if (oka) {
            m[0] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(row_a) * sink_strides[1] + int64_t(qhead_a) * sink_strides[2]]
            ) * log2e;
            den[0] = 1.0f;
        }
        if (okb) {
            m[1] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(row_b) * sink_strides[1] + int64_t(qhead_b) * sink_strides[2]]
            ) * log2e;
            den[1] = 1.0f;
        }
    }

    // Stage packed 16 x D queries once per simdgroup (NSG <= 4 -> <= 16 KiB total TG memory!).
    threadgroup T q_tg[NSG][16 * D];
    for (int idx = int(lane); idx < 16 * D; idx += 32) {
        const int r_loc = idx / D;
        const int d_loc = idx - r_loc * D;
        const int m_idx = m_base + r_loc;
        T qv = T(0);
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * G + (m_idx / W);
            const int qr = m_idx % W;
            qv = q[int64_t(b) * q_strides[0]
                 + int64_t(qr) * q_strides[1]
                 + int64_t(qh) * q_strides[2]
                 + int64_t(d_loc) * q_strides[3]];
        }
        q_tg[sg][idx] = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;
    using ttensor = metal::tensor<threadgroup T, ext2, metal::tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK_TILE, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    ttensor tQ_tg(q_tg[sg], ext2{D, 16}, str2{1, D});
    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    Qc.load(tQ_tg.template slice<D, 16>(0, 0));

    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(dtensor(const_cast<device T*>(kc), ext2{D, BK_TILE}, str2{1, D})
                              .template slice<D, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, kslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    const int ring_start = (!GLOBAL && cap > 0 && valid_count > 0)
        ? (((newest + 1 - valid_count) % cap + cap) % cap)
        : 0;
    const int seg1_len = (valid_count > 0)
        ? (GLOBAL ? valid_count : metal::min(valid_count, cap - ring_start))
        : 0;
    const int seg2_len = valid_count - seg1_len;

    const int raw_chunk = (valid_count + NSPLITS - 1) / NSPLITS;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int kbeg = split * chunk_c;
    const int kend = metal::min(kbeg + chunk_c, valid_count);

    const device T* k_head = kc + int64_t(b) * kc_strides[0] + int64_t(kv_head) * kc_strides[1];
    const device T* v_head = vc + int64_t(b) * vc_strides[0] + int64_t(kv_head) * vc_strides[1];
    const int32_t k_s2 = int32_t(kc_strides[2]);
    const int32_t k_s3 = int32_t(kc_strides[3]);
    const int32_t v_s2 = int32_t(vc_strides[2]);
    const int32_t v_s3 = int32_t(vc_strides[3]);

    // 1A. Bias-free far-plain loop on global layers.
    int seg0_off = 0;
    if constexpr (GLOBAL) {
        const int s_beg = kbeg;
        const int s_end = metal::min(kend, seg1_len);
        const int seg_len = s_end - s_beg;
        if (seg_len > 0) {
            const int plain_keys = metal::min(seg_len, metal::max(0, (valid_count - EXTENT + 1) - s_beg));
            const int plain_end = (plain_keys / BK_TILE) * BK_TILE;
            if (plain_end > 0) {
                dtensor tK(const_cast<device T*>(k_head + int64_t(s_beg) * int64_t(k_s2)),
                           ext2{D, seg_len}, str2{k_s3, k_s2});
                dtensor tV(const_cast<device T*>(v_head + int64_t(s_beg) * int64_t(v_s2)),
                           ext2{D, seg_len}, str2{v_s3, v_s2});
                for (; seg0_off < plain_end; seg0_off += BK_TILE) {
                    auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                    {
                        auto ks = tK.template slice<D, BK_TILE>(0, seg0_off);
                        qk_op.run(Qc, ks, Sc);
                    }
                    float mx_[2] = {m[0], m[1]};
                    float f[2];
                    float sum[2] = {0.0f, 0.0f};
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const bool okr = (h != 0) ? okb : oka;
                        const float e = okr ? (Sc[i] * qk_scale[h]) : -INFINITY;
                        Sc[i] = e;
                        mx_[h] = metal::max(mx_[h], e);
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                        f[r] = metal::fast::exp2(m[r] - mx_[r]);
                        m[r] = mx_[r];
                    }
                    auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                        Ph[i] = T(p);
                        sum[h] += p;
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        sum[r] += simd_shuffle_xor(sum[r], 1);
                        sum[r] += simd_shuffle_xor(sum[r], 8);
                        den[r] = metal::fma(den[r], f[r], sum[r]);
                    }
                    if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < D / 2; ++i) {
                            Oc[i] *= f[(i >> 2) & 1];
                        }
                    }
                    auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                    {
                        auto vs = tV.template slice<D, BK_TILE>(0, seg0_off);
                        pv_op.run(Pc, vs, Oc);
                    }
                }
            }
        }
    }

    const bool has_near_seg0 = (metal::min(kend, seg1_len) - kbeg) > seg0_off;
    const bool has_near_seg1 = (!GLOBAL) && (seg2_len > 0) && (metal::min(kend, valid_count) > metal::max(kbeg, seg1_len));
    const bool has_own_rows = (split == NSPLITS - 1);

    if (has_near_seg0 || has_near_seg1 || has_own_rows) {
        const int64_t rop_s0 = rel_or_prof_strides[0];
        const int64_t rop_s1 = rel_or_prof_strides[1];
        const int64_t rop_s2 = rel_or_prof_strides[2];
        const int64_t rop_s3 = rel_or_prof_strides[3];
        const device T* rop_a = rel_or_prof
            + int64_t(b) * rop_s0 + int64_t(row_a) * rop_s1 + int64_t(qhead_a) * rop_s2;
        const device T* rop_b = rel_or_prof
            + int64_t(b) * rop_s0 + int64_t(row_b) * rop_s1 + int64_t(qhead_b) * rop_s2;

        float rel_a[USE_REL_ONFLY ? RD : 1];
        float rel_b[USE_REL_ONFLY ? RD : 1];
        if constexpr (USE_REL_ONFLY) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                rel_a[rd] = oka ? static_cast<float>(rop_a[int64_t(rd) * rop_s3]) : 0.0f;
                rel_b[rd] = okb ? static_cast<float>(rop_b[int64_t(rd) * rop_s3]) : 0.0f;
            }
        } else {
            (void)rel_a;
            (void)rel_b;
            (void)rel_basis;
            (void)rel_basis_strides;
            (void)REL_BASIS_T;
        }

        auto eval_rel_bias = [&](int h, int dist) -> float {
            if (dist < 0 || dist >= EXTENT) return 0.0f;
            if constexpr (USE_REL_ONFLY) {
                const int64_t rb_s_rd = REL_BASIS_T ? rel_basis_strides[1] : rel_basis_strides[0];
                const int64_t rb_s_dist = REL_BASIS_T ? rel_basis_strides[0] : rel_basis_strides[1];
                const device TB* rbc = rel_basis + int64_t(dist) * rb_s_dist;
                float b_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const float rv = (h != 0) ? rel_b[rd] : rel_a[rd];
                    b_acc = metal::fma(rv, static_cast<float>(rbc[int64_t(rd) * rb_s_rd]), b_acc);
                }
                return b_acc;
            } else {
                const device T* pr = (h != 0) ? rop_b : rop_a;
                return static_cast<float>(pr[int64_t(dist) * rop_s3]);
            }
        };

        constexpr int N_SEGS = GLOBAL ? 1 : 2;
        for (int seg_id = 0; seg_id < N_SEGS; ++seg_id) {
            if (seg_id == 1 && seg2_len <= 0) break;
            const int s_beg = (seg_id == 0) ? kbeg : metal::max(kbeg, seg1_len);
            const int s_end = (seg_id == 0) ? metal::min(kend, seg1_len) : metal::min(kend, valid_count);
            const int seg_len = s_end - s_beg;
            int off = (seg_id == 0) ? seg0_off : 0;
            if (off >= seg_len) continue;

            const int phys_start = (seg_id == 0) ? (ring_start + s_beg) : (s_beg - seg1_len);
            dtensor tK(const_cast<device T*>(k_head + int64_t(phys_start) * int64_t(k_s2)),
                       ext2{D, seg_len}, str2{k_s3, k_s2});
            dtensor tV(const_cast<device T*>(v_head + int64_t(phys_start) * int64_t(v_s2)),
                       ext2{D, seg_len}, str2{v_s3, v_s2});

            for (; off < seg_len; off += BK_TILE) {
                const bool full = (off + BK_TILE <= seg_len);
                const int tile_len = full ? BK_TILE : (seg_len - off);
                const int log_k0 = s_beg + off;
                auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                if (full) {
                    auto ks = tK.template slice<D, BK_TILE>(0, off);
                    qk_op.run(Qc, ks, Sc);
                } else {
                    auto ks = tK.slice(0, off);
                    qk_op.run(Qc, ks, Sc);
                }

                float mx_[2] = {m[0], m[1]};
                float f[2];
                float sum[2] = {0.0f, 0.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const bool okr = (h != 0) ? okb : oka;
                    const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                    float e = -INFINITY;
                    if (okr && (full || k_local < tile_len)) {
                        const int dist = (valid_count - (log_k0 + k_local)) + dep[h];
                        if (GLOBAL || (dist >= 0 && dist < win)) {
                            const float bias = eval_rel_bias(h, dist);
                            e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                        }
                    }
                    Sc[i] = e;
                    mx_[h] = metal::max(mx_[h], e);
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                    f[r] = metal::fast::exp2(m[r] - mx_[r]);
                    m[r] = mx_[r];
                }
                auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                    Ph[i] = T(p);
                    sum[h] += p;
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    sum[r] += simd_shuffle_xor(sum[r], 1);
                    sum[r] += simd_shuffle_xor(sum[r], 8);
                    den[r] = metal::fma(den[r], f[r], sum[r]);
                }
                if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < D / 2; ++i) {
                        Oc[i] *= f[(i >> 2) & 1];
                    }
                }
                auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                if (full) {
                    auto vs = tV.template slice<D, BK_TILE>(0, off);
                    pv_op.run(Pc, vs, Oc);
                } else {
                    auto vs = tV.slice(0, off);
                    pv_op.run(Pc, vs, Oc);
                }
            }
        }

        // 2. Own / Tree rows [0 .. W - 1] (W <= 32 == BK_TILE fits in one NAX tile!).
        if (has_own_rows) {
            const device T* kr_head = kr + int64_t(b) * kr_strides[0] + int64_t(kv_head) * kr_strides[1];
            const device T* vr_head = vr + int64_t(b) * vr_strides[0] + int64_t(kv_head) * vr_strides[1];
            dtensor tKR(const_cast<device T*>(kr_head),
                        ext2{D, W}, str2{int32_t(kr_strides[3]), int32_t(kr_strides[2])});
            dtensor tVR(const_cast<device T*>(vr_head),
                        ext2{D, W}, str2{int32_t(vr_strides[3]), int32_t(vr_strides[2])});
            auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
            if constexpr (W == BK_TILE) {
                auto ks = tKR.template slice<D, BK_TILE>(0, 0);
                qk_op.run(Qc, ks, Sc);
            } else {
                auto ks = tKR.slice(0, 0);
                qk_op.run(Qc, ks, Sc);
            }

            float mx_[2] = {m[0], m[1]};
            float f[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int kc_idx = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && kc_idx < W) {
                    bool vis = false;
                    int dist = 0;
                    if constexpr (TREE) {
                        vis = (((amask[h] >> uint(kc_idx)) & 1u) != 0u);
                        if (vis) {
                            dist = dep[h] - int(depths[b * W + kc_idx]);
                            if (!GLOBAL && (dist < 0 || dist >= win)) vis = false;
                        }
                    } else if constexpr (HAS_CHILD_POS) {
                        dist = dep[h] - int(depths[b * W + kc_idx]);
                        vis = (kc_idx <= ((h != 0) ? row_b : row_a)) && (dist >= 0) && (GLOBAL || dist < win);
                    } else {
                        dist = dep[h] - kc_idx;
                        vis = (dist >= 0) && (GLOBAL || dist < win);
                    }
                    if (vis) {
                        const float bias = eval_rel_bias(h, dist);
                        e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                    }
                }
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                f[r] = metal::fast::exp2(m[r] - mx_[r]);
                m[r] = mx_[r];
            }
            auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                Ph[i] = T(p);
                sum[h] += p;
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                sum[r] += simd_shuffle_xor(sum[r], 1);
                sum[r] += simd_shuffle_xor(sum[r], 8);
                den[r] = metal::fma(den[r], f[r], sum[r]);
            }
            if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < D / 2; ++i) {
                    Oc[i] *= f[(i >> 2) & 1];
                }
            }
            auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
            if constexpr (W == BK_TILE) {
                auto vs = tVR.template slice<D, BK_TILE>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tVR.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }
    }

// END _NAX_21ROW_CORE

// MARK: - _NAX_21ROW_EPILOGUE_DIRECT

    // Direct epilogue: strictly guarded by oka/okb so padded slot (e.g. slot 63 in 63->64)
    // never touches OUT (zero padded-row WAW!).
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    if constexpr (!HAS_GATE) {
        (void)gate;
        (void)gate_strides;
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int qr = (h != 0) ? row_b : row_a;
            const int qh = (h != 0) ? qhead_b : qhead_a;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = (size_t(b) * size_t(W) + size_t(qr)) * size_t(QH * D)
                            + size_t(qh) * size_t(D) + size_t(col);
            const float val = Oc[i] * inv[h];
            if constexpr (HAS_GATE) {
                const float hv = static_cast<float>(static_cast<T>(val));
                const float gx = static_cast<float>(
                    gate[int64_t(b) * gate_strides[0]
                       + int64_t(qr) * gate_strides[1]
                       + int64_t(qh * D + col) * gate_strides[2]]
                );
                out[at] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gx));
            } else {
                out[at] = static_cast<T>(val);
            }
        }
    }

// END _NAX_21ROW_EPILOGUE_DIRECT

// MARK: - _NAX_21ROW_EPILOGUE_SPLIT

    // Split-K epilogue: strictly guarded by oka/okb (zero padded-row WAW!).
    const size_t split_base = (size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W);
    #pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int qr = (h != 0) ? row_b : row_a;
            const int qh = (h != 0) ? qhead_b : qhead_a;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = ((split_base + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(D)
                            + size_t(col);
            part[at] = Oc[i];
        }
    }
    if (fn == 0) {
        if (oka) {
            const size_t idx0 = (split_base + size_t(row_a)) * size_t(QH) + size_t(qhead_a);
            *reinterpret_cast<device float2*>(ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const size_t idx1 = (split_base + size_t(row_b)) * size_t(QH) + size_t(qhead_b);
            *reinterpret_cast<device float2*>(ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }

// END _NAX_21ROW_EPILOGUE_SPLIT

// MARK: - _BFLOAT_MMA_NAX_SOURCE

    // Metal 4.0 NAX/MPP native bfloat x bfloat -> float matmul (reduced_precision=false: FP32 accum).
    // C[M, N] = A[M, K] @ B[N, K]^T, tiled 16 x 32 per simdgroup.
    const int n_tile = int(threadgroup_position_in_grid.x);
    const int m_tile = int(threadgroup_position_in_grid.y);
    const int m0 = m_tile * 16;
    const int n0 = n_tile * 32;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using btensor = metal::tensor<device bfloat16_t, ext2, metal::tensor_inline>;
    using ftensor = metal::tensor<device float, ext2, metal::tensor_inline>;

    constexpr auto mm_desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, metal::execution_simdgroup> mm_op;

    const int m_rem = metal::min(16, M_len - m0);
    const int n_rem = metal::min(32, N_len - n0);
    btensor tA(const_cast<device bfloat16_t*>(a + size_t(m0) * size_t(K_len)),
               ext2{K_len, m_rem}, str2{1, K_len});
    btensor tB(const_cast<device bfloat16_t*>(b + size_t(n0) * size_t(K_len)),
               ext2{K_len, n_rem}, str2{1, K_len});

    using aslice_t = decltype(tA.template slice<32, 16>(0, 0));
    using bslice_t = decltype(tB.template slice<32, 32>(0, 0));
    auto Cc = mm_op.template get_destination_cooperative_tensor<aslice_t, bslice_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Cc.get_capacity(); ++i) {
        Cc[i] = 0.0f;
    }

    for (int k0 = 0; k0 < K_len; k0 += 32) {
        if (m_rem == 16 && n_rem == 32 && k0 + 32 <= K_len) {
            auto as = tA.template slice<32, 16>(k0, 0);
            auto bs = tB.template slice<32, 32>(k0, 0);
            mm_op.run(as, bs, Cc);
        } else {
            auto as = tA.slice(k0, 0);
            auto bs = tB.slice(k0, 0);
            mm_op.run(as, bs, Cc);
        }
    }

    ftensor tO(out + size_t(m0) * size_t(N_len) + size_t(n0),
               ext2{n_rem, m_rem}, str2{1, N_len});
    if (m_rem == 16 && n_rem == 32) {
        auto os = tO.template slice<32, 16>(0, 0);
        Cc.store(os);
    } else {
        auto os = tO.slice(0, 0);
        Cc.store(os);
    }

// END _BFLOAT_MMA_NAX_SOURCE

// MARK: - _BFLOAT_MMA_SG_SOURCE

    // Metal 3.1+ Apple9+ (M3/M4/M5) native simdgroup_bfloat8x8 -> simdgroup_float8x8 (FP32 accum).
    // C[M, N] = A[M, K] @ B[N, K]^T, tiled 8 x 8 per simdgroup.
    const int n0 = int(threadgroup_position_in_grid.x) * 8;
    const int m0 = int(threadgroup_position_in_grid.y) * 8;
    const uint lane = thread_index_in_simdgroup;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    threadgroup bfloat16_t a_tg[64];
    threadgroup bfloat16_t b_tg[64];
    threadgroup float c_tg[64];

    simdgroup_float8x8 acc(0.0f);
    for (int k0 = 0; k0 < K_len; k0 += 8) {
        for (int idx = int(lane); idx < 64; idx += 32) {
            const int r = idx >> 3;
            const int c = idx & 7;
            a_tg[idx] = (m0 + r < M_len && k0 + c < K_len)
                ? a[size_t(m0 + r) * size_t(K_len) + size_t(k0 + c)]
                : bfloat16_t(0.0f);
            // Store B[n0 + c, k0 + r] directly transposed as [K=8, N=8] in b_tg.
            b_tg[idx] = (n0 + c < N_len && k0 + r < K_len)
                ? b[size_t(n0 + c) * size_t(K_len) + size_t(k0 + r)]
                : bfloat16_t(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_bfloat8x8 ma, mb;
        simdgroup_load(ma, a_tg, 8);
        simdgroup_load(mb, b_tg, 8);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, c_tg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 64; idx += 32) {
        const int r = idx >> 3;
        const int c = idx & 7;
        if (m0 + r < M_len && n0 + c < N_len) {
            out[size_t(m0 + r) * size_t(N_len) + size_t(n0 + c)] = c_tg[idx];
        }
    }

// END _BFLOAT_MMA_SG_SOURCE

// MARK: - _BFLOAT_MMA_FP32_FALLBACK_SOURCE

    // M1/M2 portable fallback: exact BF16->FP32 bit-shift unpack into simdgroup_float8x8 (FP32 accum).
    const int n0 = int(threadgroup_position_in_grid.x) * 8;
    const int m0 = int(threadgroup_position_in_grid.y) * 8;
    const uint lane = thread_index_in_simdgroup;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    const device uint16_t* a_u16 = reinterpret_cast<const device uint16_t*>(a);
    const device uint16_t* b_u16 = reinterpret_cast<const device uint16_t*>(b);

    threadgroup float a_tg[64];
    threadgroup float b_tg[64];
    threadgroup float c_tg[64];

    simdgroup_float8x8 acc(0.0f);
    for (int k0 = 0; k0 < K_len; k0 += 8) {
        for (int idx = int(lane); idx < 64; idx += 32) {
            const int r = idx >> 3;
            const int c = idx & 7;
            a_tg[idx] = (m0 + r < M_len && k0 + c < K_len)
                ? as_type<float>(uint32_t(a_u16[size_t(m0 + r) * size_t(K_len) + size_t(k0 + c)]) << 16)
                : 0.0f;
            b_tg[idx] = (n0 + c < N_len && k0 + r < K_len)
                ? as_type<float>(uint32_t(b_u16[size_t(n0 + c) * size_t(K_len) + size_t(k0 + r)]) << 16)
                : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, a_tg, 8);
        simdgroup_load(mb, b_tg, 8);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, c_tg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 64; idx += 32) {
        const int r = idx >> 3;
        const int c = idx & 7;
        if (m0 + r < M_len && n0 + c < N_len) {
            out[size_t(m0 + r) * size_t(N_len) + size_t(n0 + c)] = c_tg[idx];
        }
    }

// END _BFLOAT_MMA_FP32_FALLBACK_SOURCE
