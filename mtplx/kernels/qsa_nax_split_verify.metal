// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_nax_split_verify.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _PASS1_HEADER

#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#ifndef QSV_NDH
#define QSV_NDH 2
#endif
#ifndef QSV_USE_TREE
#define QSV_USE_TREE 0
#endif
#ifndef QSV_NT_KV
#define QSV_NT_KV false
#endif

#define QSV_UNROLL _Pragma("clang loop unroll(full)")

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSV_HAS_NT 1
#endif
#endif

inline short2 qsv_lane_coord(ushort lane) {
    const short q = short(lane >> 2);
    const short r = (q & 4) | ((short(lane) >> 1) & 3);
    const short c = ((q & 2) | (short(lane) & 1)) * 4;
    return short2{c, r};
}

template <typename E>
struct QsvVec8 {
    vec<E, 8> e;
};

template <typename E>
inline bool qsv_is_16b_aligned(const device E* ptr) {
    return (reinterpret_cast<size_t>(ptr) & 15u) == 0u;
}

template <typename E>
inline bool qsv_is_16b_aligned(const constant E* ptr) {
    return (reinterpret_cast<size_t>(ptr) & 15u) == 0u;
}

template <typename E, bool NT = false>
inline QsvVec8<E> qsv_load16b(const device E* p) {
#if defined(QSV_HAS_NT)
    const uint4 raw = NT
        ? __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p))
        : *reinterpret_cast<const device uint4*>(p);
#else
    const uint4 raw = *reinterpret_cast<const device uint4*>(p);
#endif
    QsvVec8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSV_UNROLL for (short i = 0; i < 4; ++i) {
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }
    return out;
}

template <typename E, bool NT = false>
inline QsvVec8<E> qsv_load16b(const constant E* p) {
    const uint4 raw = *reinterpret_cast<const constant uint4*>(p);
    QsvVec8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSV_UNROLL for (short i = 0; i < 4; ++i) {
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }
    return out;
}

template <typename E, bool NT = false, typename Ptr>
inline QsvVec8<E> qsv_load8(Ptr base, size_t at, size_t d_stride, bool vec16) {
    if (vec16) {
        return qsv_load16b<E, NT>(base + at);
    }
    QsvVec8<E> out;
    if (d_stride == 1u) {
        QSV_UNROLL for (short i = 0; i < 8; ++i) {
            out.e[i] = base[at + size_t(i)];
        }
        return out;
    }
    QSV_UNROLL for (short i = 0; i < 8; ++i) {
        out.e[i] = base[at + size_t(i) * d_stride];
    }
    return out;
}

#if QSV_USE_TREE
#define QSV_APPLY_TREE_MASK(_OK, _TOK)                                                  \
    if ((_OK) && (_TOK) >= tree_anchor) {                                               \
        const uint _rel = uint((_TOK) - tree_anchor);                                   \
        if (_rel >= uint(rows) || _rel >= 32u || (((tree_anc >> _rel) & 1u) == 0u)) {   \
            (_OK) = false;                                                              \
        }                                                                               \
    }
#else
#define QSV_APPLY_TREE_MASK(_OK, _TOK)
#endif

#define QSV_RESOLVE_STEP(ST, OUT_MASK, OUT_TOK)                                         \
    {                                                                                   \
        bool _ok = false;                                                               \
        int _tok = last_valid_cap;                                                      \
        if constexpr (MODE == 0) {                                                      \
            if ((ST) == num_blk_steps) {                                                \
                const int _t = tail_start + int(lane);                                  \
                if (int(lane) < tail_count && _t >= 0 && _t < total_toks && _t < cap) { \
                    _ok = true;                                                         \
                    _tok = _t;                                                          \
                }                                                                       \
            } else {                                                                    \
                const int _lb = int(lane) >> 2;                                         \
                const int _wi = int(lane) & 3;                                          \
                const int _bs = (ST) * 8 + _lb;                                         \
                if (_bs < sel_len) {                                                    \
                    if (bool(idx_valid[ok_row_base + size_t(_bs) * ok_st])) {           \
                        const int _bid = int(idx_buf[id_row_base + size_t(_bs) * id_st]); \
                        if (_bid >= 0 && _bid < complete_blocks) {                      \
                            const int _t = _bid * 4 + _wi;                              \
                            if (_t < cap) {                                             \
                                _ok = true;                                             \
                                _tok = _t;                                              \
                            }                                                           \
                        }                                                               \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        } else if constexpr (MODE == 1) {                                               \
            const int _slot = (ST) * 32 + int(lane);                                    \
            if (_slot < sel_len) {                                                      \
                if (bool(idx_valid[ok_row_base + size_t(_slot) * ok_st])) {             \
                    const int _t = int(idx_buf[id_row_base + size_t(_slot) * id_st]);   \
                    if (_t >= 0 && _t < cap) {                                          \
                        _ok = true;                                                     \
                        _tok = _t;                                                      \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        } else {                                                                        \
            const int _t = (ST) * 32 + int(lane);                                       \
            if (_t < dense_valid_end && _t < cap) {                                     \
                _ok = true;                                                             \
                _tok = _t;                                                              \
            }                                                                           \
        }                                                                               \
        QSV_APPLY_TREE_MASK(_ok, _tok)                                                  \
        const uint _bm = uint(simd_vote::vote_t(simd_ballot(_ok)));                     \
        (OUT_MASK) = _bm;                                                               \
        if (_bm != 0u) {                                                                \
            const int _first = simd_shuffle(_tok, ushort(metal::ctz(_bm)));             \
            (OUT_TOK) = _ok ? _tok : _first;                                            \
        } else {                                                                        \
            (OUT_TOK) = last_valid_cap;                                                 \
        }                                                                               \
    }

#define QSV_PV_GROUP(GRP, DEST)                                                         \
    {                                                                                   \
        const size_t _goff = size_t((GRP) * 32) * v_d_st;                               \
        const QsvVec8<T> _v0 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at0 + _goff, v_d_st, v_vec16); \
        const QsvVec8<T> _v1 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at1 + _goff, v_d_st, v_vec16); \
        QSV_UNROLL for (short _e = 0; _e < 8; ++_e) {                                   \
            const short _at = (_e >> 2) * 8 + (_e & 3);                                 \
            pv_b[_at] = _v0.e[_e];                                                      \
            pv_b[_at + 4] = _v1.e[_e];                                                  \
            pv_b[16 + _at] = _v0.e[_e];                                                 \
            pv_b[16 + _at + 4] = _v1.e[_e];                                             \
            pv_a[_e] = p_hi[_e];                                                        \
            pv_a[8 + _e] = p_lo[_e];                                                    \
        }                                                                               \
        mm_pv.run(pv_a, pv_b, DEST);                                                    \
        if (has_hi_half) {                                                              \
            const QsvVec8<T> _v2 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at2 + _goff, v_d_st, v_vec16); \
            const QsvVec8<T> _v3 = qsv_load8<T, QSV_NT_KV>(v_lane, v_at3 + _goff, v_d_st, v_vec16); \
            QSV_UNROLL for (short _e = 0; _e < 8; ++_e) {                               \
                const short _at = (_e >> 2) * 8 + (_e & 3);                             \
                pv_b[_at] = _v2.e[_e];                                                  \
                pv_b[_at + 4] = _v3.e[_e];                                              \
                pv_b[16 + _at] = _v2.e[_e];                                             \
                pv_b[16 + _at + 4] = _v3.e[_e];                                         \
                pv_a[_e] = p_hi[8 + _e];                                                \
                pv_a[8 + _e] = p_lo[8 + _e];                                            \
            }                                                                           \
            mm_pv.run(pv_a, pv_b, DEST);                                                \
        }                                                                               \
    }

#define QSV_RESCALE(DEST)                                                               \
    QSV_UNROLL for (short _c = 0; _c < 4; ++_c) {                                       \
        DEST[_c] *= factor[0];                                                          \
        DEST[4 + _c] *= factor[1];                                                      \
        DEST[8 + _c] *= factor[0];                                                      \
        DEST[12 + _c] *= factor[1];                                                     \
    }

#define QSV_STORE_PART(GRP, DEST)                                                       \
    {                                                                                   \
        float4 _lo, _hi;                                                                \
        QSV_UNROLL for (short _c = 0; _c < 4; ++_c) {                                   \
            _lo[_c] = DEST[rp * 4 + _c];                                                \
            _hi[_c] = DEST[8 + rp * 4 + _c];                                            \
        }                                                                               \
        device float* _dst = pacc + part_base + size_t((GRP) * 32 + 2 * int(sc.x));     \
        *reinterpret_cast<device float4*>(_dst) = _lo;                                  \
        *reinterpret_cast<device float4*>(_dst + 4) = _hi;                              \
    }

// END _PASS1_HEADER

// MARK: - _PASS1_SOURCE

    constexpr int D = 256;
    constexpr int PART_D = D / QSV_NDH;       // 128 (NDH=2) or 64 (NDH=4)
    constexpr int QK_ITERS = PART_D / 32;     // 4 (NDH=2) or 2 (NDH=4)
    constexpr int NGROUPS = PART_D / 32;      // 4 (NDH=2) or 2 (NDH=4)

    // Grid layout: (S * (32 * QSV_NDH), KVH, NSPLIT) with TG = (32 * QSV_NDH, 1, 1).
    const uint tid = thread_position_in_threadgroup.x;
    const uint dh = tid >> 5;                 // 0..QSV_NDH-1
    const ushort lane = ushort(tid & 31u);
    const int part_base_d = int(dh) * PART_D;

    const int row = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int split = int(threadgroup_position_in_grid.z);

    const int q_heads = int(q_shape[1]);
    const int rows = int(q_shape[2]);
    const int cap = int(k_shape[2]);
    const int last_valid_cap = (cap > 0) ? (cap - 1) : 0;
    const int q_head_base = kvh * GQA;
    const short2 sc = qsv_lane_coord(lane);

    int sel_len = 0;
    int complete_blocks = 0;
    int tail_start = 0;
    int tail_count = 0;
    int total_toks = 0;
    int num_blk_steps = 0;
    int dense_valid_end = 0;
    int nsteps = 0;
#if QSV_USE_TREE
    int tree_anchor = 0;
    const uint tree_anc = (row < rows) ? ancestors_u32[size_t(row) * size_t(ancestors_u32_strides[0])] : 0u;
#endif

    if constexpr (MODE == 0) {
        sel_len = int(idx_buf_shape[1]);
        const int pos_start = int(params[0]);
        total_toks = int(params[1]);
#if QSV_USE_TREE
        tree_anchor = int(params[2]);
        const int qpos = pos_start + rows - 1;
#else
        const int qpos = pos_start + row;
#endif
        complete_blocks = (qpos >= 0) ? ((qpos + 1) / 4) : 0;
        tail_start = complete_blocks * 4;
        tail_count = metal::max(0, metal::min(qpos + 1, total_toks) - tail_start);
        num_blk_steps = (sel_len + 7) / 8;
        nsteps = num_blk_steps + (tail_count > 0 ? 1 : 0);
    } else if constexpr (MODE == 1) {
        sel_len = int(idx_buf_shape[1]);
#if QSV_USE_TREE
        tree_anchor = int(params[0]);
#endif
        nsteps = (sel_len + 31) / 32;
    } else {
        const int kv_len = metal::min(int(params[0]), cap);
#if QSV_USE_TREE
        tree_anchor = (int(params[1]) != 0) ? int(params[2]) : (kv_len - rows);
        dense_valid_end = metal::max(0, kv_len);
#else
        const int q_max_t = kv_len - rows + row;
        dense_valid_end = (q_max_t < 0) ? 0 : metal::min(q_max_t + 1, kv_len);
#endif
        nsteps = (dense_valid_end + 31) / 32;
    }

    const int s_lo = (split * nsteps) / NSPLIT;
    const int s_hi = ((split + 1) * nsteps) / NSPLIT;

    // Fast empty-split exit: avoid loading Q fragments when this split has no steps.
    if (s_lo >= s_hi) {
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            if (m_row >= GQA) continue;
            const int qh = q_head_base + m_row;
            const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split);
            if (dh == 0u && sc.x == 0) {
                pml[ml_slot * 2u + 0u] = -INFINITY;
                pml[ml_slot * 2u + 1u] = 0.0f;
            }
            const size_t part_base = ml_slot * size_t(D) + size_t(part_base_d) + size_t(2 * int(sc.x));
            QSV_UNROLL for (int g = 0; g < NGROUPS; ++g) {
                device float* dst = pacc + part_base + size_t(g * 32);
                *reinterpret_cast<device float4*>(dst) = float4(0.0f);
                *reinterpret_cast<device float4*>(dst + 4) = float4(0.0f);
            }
        }
        return;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();

    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#if QSV_NDH == 2
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
    QSV_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
#if QSV_NDH == 2
        out_2[e] = 0.0f;
        out_3[e] = 0.0f;
#endif
    }

    const size_t q_d_st = size_t(q_strides[3]);
    const size_t k_d_st = size_t(k_strides[3]);
    const size_t v_d_st = size_t(v_strides[3]);
    const size_t k_r_st = size_t(k_strides[2]);
    const size_t v_r_st = size_t(v_strides[2]);

    const bool q_vec16 = (q_d_st == 1u)
        && ((size_t(q_strides[1]) & 7u) == 0u)
        && ((size_t(q_strides[2]) & 7u) == 0u)
        && qsv_is_16b_aligned(q);
    const bool k_vec16 = (k_d_st == 1u)
        && ((size_t(k_strides[1]) & 7u) == 0u)
        && ((k_r_st & 7u) == 0u)
        && qsv_is_16b_aligned(k);
    const bool v_vec16 = (v_d_st == 1u)
        && ((size_t(v_strides[1]) & 7u) == 0u)
        && ((v_r_st & 7u) == 0u)
        && qsv_is_16b_aligned(v);

    const int lane_dim = part_base_d + 2 * int(sc.x);
    auto k_lane = k + size_t(kvh) * size_t(k_strides[1]) + size_t(lane_dim) * k_d_st;
    auto v_lane = v + size_t(kvh) * size_t(v_strides[1]) + size_t(lane_dim) * v_d_st;

    // Load lane-permuted Q fragments once for this (row, kv_head, split).
    T q_frag[QK_ITERS][16];
    QSV_UNROLL for (int it = 0; it < QK_ITERS; ++it) {
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            QsvVec8<T> qv;
            if (m_row < GQA) {
                const int qh = q_head_base + m_row;
                auto q_ptr = q + size_t(qh) * size_t(q_strides[1])
                               + size_t(row) * size_t(q_strides[2])
                               + size_t(lane_dim) * q_d_st;
                qv = qsv_load8<T>(q_ptr, size_t(it * 32) * q_d_st, q_d_st, q_vec16);
            } else {
                QSV_UNROLL for (short e = 0; e < 8; ++e) {
                    qv.e[e] = T(0);
                }
            }
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[it][(e >> 2) * 8 + rp * 4 + (e & 3)] = qv.e[e];
            }
        }
    }

    const size_t id_row_base = (MODE < 2) ? (size_t(row) * size_t(idx_buf_strides[0])) : 0u;
    const size_t ok_row_base = (MODE < 2) ? (size_t(row) * size_t(idx_valid_strides[0])) : 0u;
    const size_t id_st = (MODE < 2) ? size_t(idx_buf_strides[1]) : 0u;
    const size_t ok_st = (MODE < 2) ? size_t(idx_valid_strides[1]) : 0u;

#if QSV_NDH == 2
    // Compact 2,048 B cross-simdgroup score exchange (preserves max TG residency).
    threadgroup float xchg[2][8 * 32];
#else
    // Double-buffered 16 KiB cross-simdgroup score exchange: 1 barrier per 32-key tile.
    threadgroup float xchg[2][QSV_NDH][16 * 32];
    uint xchg_par = 0u;
#endif

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // 1-step-ahead metadata prefetch.
    uint cur_mask = 0u;
    int cur_tok = last_valid_cap;
    QSV_RESOLVE_STEP(s_lo, cur_mask, cur_tok)

    for (int st = s_lo; st < s_hi; ++st) {
        uint next_mask = 0u;
        int next_tok = last_valid_cap;
        if (st + 1 < s_hi) {
            QSV_RESOLVE_STEP(st + 1, next_mask, next_tok)
        }

        const uint tile_mask = cur_mask;
        const int safe_tok = cur_tok;
        cur_mask = next_mask;
        cur_tok = next_tok;

        if (tile_mask == 0u) {
            continue;
        }

        const int tok0 = simd_shuffle(safe_tok, ushort(sc.y));
        const int tok1 = simd_shuffle(safe_tok, ushort(sc.y + 8));
        const int tok2 = simd_shuffle(safe_tok, ushort(16 + sc.y));
        const int tok3 = simd_shuffle(safe_tok, ushort(16 + sc.y + 8));

        const size_t k_at0 = size_t(tok0) * k_r_st;
        const size_t k_at1 = size_t(tok1) * k_r_st;
        const size_t k_at2 = size_t(tok2) * k_r_st;
        const size_t k_at3 = size_t(tok3) * k_r_st;
        const size_t v_at0 = size_t(tok0) * v_r_st;
        const size_t v_at1 = size_t(tok1) * v_r_st;
        const size_t v_at2 = size_t(tok2) * v_r_st;
        const size_t v_at3 = size_t(tok3) * v_r_st;

        // 4 iterations of 16x32x32 NAX matmul2d across 128 head dims.
        QSV_UNROLL for (short e = 0; e < 16; ++e) {
            qk_c[e] = 0.0f;
        }
        QSV_UNROLL for (int it = 0; it < QK_ITERS; ++it) {
            QSV_UNROLL for (short e = 0; e < 16; ++e) {
                qk_a[e] = q_frag[it][e];
            }
            const size_t d_off = size_t(it * 32) * k_d_st;
            const QsvVec8<T> l0 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at0 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l1 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at1 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l2 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at2 + d_off, k_d_st, k_vec16);
            const QsvVec8<T> l3 = qsv_load8<T, QSV_NT_KV>(k_lane, k_at3 + d_off, k_d_st, k_vec16);
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                const short dst_base = (e >> 2) * 16 + (e & 3);
                qk_b[dst_base + 0] = l0.e[e];
                qk_b[dst_base + 4] = l1.e[e];
                qk_b[dst_base + 8] = l2.e[e];
                qk_b[dst_base + 12] = l3.e[e];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const bool has_hi_half = ((tile_mask >> 16u) != 0u);
        float scores[16];
#if QSV_NDH == 2
        const uint my_off = uint(lane) * 8u;
        const uint other = 1u - dh;
        QSV_UNROLL for (short e = 0; e < 8; ++e) {
            xchg[dh][my_off + uint(e)] = qk_c[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        QSV_UNROLL for (short e = 0; e < 8; ++e) {
            scores[e] = qk_c[e] + xchg[other][my_off + uint(e)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_hi_half) {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                xchg[dh][my_off + uint(e)] = qk_c[8 + e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = qk_c[8 + e] + xchg[other][my_off + uint(e)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = -INFINITY;
            }
        }
#else
        const uint my_off = uint(lane) * 16u;
        threadgroup float* my_xchg = &xchg[xchg_par][dh][my_off];
        QSV_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<threadgroup float4*>(my_xchg + uint(q4) * 4u) = float4(
                qk_c[q4 * 4 + 0], qk_c[q4 * 4 + 1], qk_c[q4 * 4 + 2], qk_c[q4 * 4 + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Deterministic ascending sum across od=0..QSV_NDH-1 so every SG observes identical bits.
        QSV_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            float4 acc4 = *reinterpret_cast<const threadgroup float4*>(&xchg[xchg_par][0][my_off + uint(q4) * 4u]);
            QSV_UNROLL for (uint od = 1u; od < uint(QSV_NDH); ++od) {
                acc4 += *reinterpret_cast<const threadgroup float4*>(&xchg[xchg_par][od][my_off + uint(q4) * 4u]);
            }
            scores[q4 * 4 + 0] = acc4.x;
            scores[q4 * 4 + 1] = acc4.y;
            scores[q4 * 4 + 2] = acc4.z;
            scores[q4 * 4 + 3] = acc4.w;
        }
        if (!has_hi_half) {
            QSV_UNROLL for (short e = 0; e < 8; ++e) {
                scores[8 + e] = -INFINITY;
            }
        }
        xchg_par ^= 1u;
#endif

        // Online base-2 FP32 softmax with NaN-safe empty/masked guard.
        float probs[16];
        float factor[2];
        QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * 8;
            const bool live_row = (m_row < GQA);
            float tile_max = -INFINITY;
            QSV_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSV_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live_row && (((tile_mask >> bit) & 1u) != 0u);
                    float sc_val = -INFINITY;
                    if (ok) {
                        float raw_score = scores[at];
                        if constexpr (MODE == 1) {
                            // Match stock _qsa_rows_gather_attention: matmul(q, k^T) rounds raw dots
                            // to T (e.g. BF16 256 and 257 both round to 256) before FP32 scaling.
                            raw_score = float(static_cast<T>(raw_score));
                        }
                        sc_val = raw_score * scale_log2;
                    }
                    probs[at] = sc_val;
                    tile_max = metal::max(tile_max, sc_val);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));

            const bool had_prev = (row_sum[rp] > 0.0f);
            const bool has_tile = (tile_max > -INFINITY);
            const float new_max = had_prev ? metal::max(row_max[rp], tile_max) : tile_max;
            const float corr = (had_prev && new_max > row_max[rp])
                ? fast::exp2(row_max[rp] - new_max)
                : 1.0f;
            factor[rp] = corr;

            float tile_sum = 0.0f;
            QSV_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSV_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live_row && has_tile && (((tile_mask >> bit) & 1u) != 0u);
                    const float p = ok ? fast::exp2(probs[at] - new_max) : 0.0f;
                    probs[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            if (has_tile) {
                row_max[rp] = new_max;
                row_sum[rp] = metal::fma(row_sum[rp], corr, tile_sum);
            }
        }

        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            QSV_RESCALE(out_0)
            QSV_RESCALE(out_1)
#if QSV_NDH == 2
            QSV_RESCALE(out_2)
            QSV_RESCALE(out_3)
#endif
        }

        // Two-term FP16 (hi + lo) probability split packed into a single 16x32x32 NAX PV op.
        half p_hi[16];
        half p_lo[16];
        QSV_UNROLL for (short e = 0; e < 16; ++e) {
            const half hi = half(probs[e]);
            p_hi[e] = hi;
            p_lo[e] = half(probs[e] - float(hi));
        }

        QSV_PV_GROUP(0, out_0)
        QSV_PV_GROUP(1, out_1)
#if QSV_NDH == 2
        QSV_PV_GROUP(2, out_2)
        QSV_PV_GROUP(3, out_3)
#endif
    }

    // Store unnormalized FP32 partials [H, S, NSPLIT, 256] and stats [H, S, NSPLIT, 2].
    (void)q_heads;
    QSV_UNROLL for (short rp = 0; rp < 2; ++rp) {
        const int m_row = int(sc.y) + int(rp) * 8;
        if (m_row >= GQA) continue;
        const int qh = q_head_base + m_row;
        const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split);
        if (dh == 0u && sc.x == 0) {
            pml[ml_slot * 2u + 0u] = row_max[rp];
            pml[ml_slot * 2u + 1u] = row_sum[rp];
        }
        const size_t part_base = ml_slot * size_t(D) + size_t(part_base_d);
        QSV_STORE_PART(0, out_0)
        QSV_STORE_PART(1, out_1)
#if QSV_NDH == 2
        QSV_STORE_PART(2, out_2)
        QSV_STORE_PART(3, out_3)
#endif
    }

// END _PASS1_SOURCE

// MARK: - _MERGE_PLAIN_SOURCE

    const uint d = thread_position_in_threadgroup.x;
    const size_t slot = size_t(threadgroup_position_in_grid.y);
    auto ml_base = pml + slot * size_t(NSPLIT) * 2u;
    const device float* o_base = pacc + slot * size_t(NSPLIT) * 256u + size_t(d);

    float m_max = -INFINITY;
    for (int sp = 0; sp < NSPLIT; ++sp) {
        if (ml_base[sp * 2 + 1] > 0.0f) {
            m_max = metal::max(m_max, ml_base[sp * 2 + 0]);
        }
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::precise::exp2(ml_base[sp * 2 + 0] - m_max);
                l_tot = metal::fma(l_sp, w, l_tot);
                acc = metal::fma(w, o_base[size_t(sp) * 256u], acc);
            }
        }
    }
    const float norm_val = (l_tot > 0.0f) ? metal::precise::divide(acc, l_tot) : 0.0f;
    out[slot * 256u + size_t(d)] = OUT_T(norm_val);

// END _MERGE_PLAIN_SOURCE

// MARK: - _MERGE_GATED_SOURCE

    const uint d = thread_position_in_threadgroup.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint qh = slot / uint(ROWS);
    const uint row = slot - qh * uint(ROWS);

    auto ml_base = pml + size_t(slot) * size_t(NSPLIT) * 2u;
    const device float* o_base = pacc + size_t(slot) * size_t(NSPLIT) * 256u + size_t(d);

    float m_max = -INFINITY;
    for (int sp = 0; sp < NSPLIT; ++sp) {
        if (ml_base[sp * 2 + 1] > 0.0f) {
            m_max = metal::max(m_max, ml_base[sp * 2 + 0]);
        }
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::precise::exp2(ml_base[sp * 2 + 0] - m_max);
                l_tot = metal::fma(l_sp, w, l_tot);
                acc = metal::fma(w, o_base[size_t(sp) * 256u], acc);
            }
        }
    }
    const float norm_val = (l_tot > 0.0f) ? metal::precise::divide(acc, l_tot) : 0.0f;
    const T attn_val = static_cast<T>(norm_val);
    const size_t g_off = size_t(row) * size_t(gate_strides[1])
                       + size_t(qh) * size_t(gate_strides[2])
                       + size_t(d) * size_t(gate_strides[3]);
    const T gv = gate[g_off];
#if QSV_HAS_TABLE
    const T sig = gate_table[as_type<ushort>(gv)];
#else
    const T sig = qsv_exact_sigmoid(gv);
#endif
    const size_t out_off = (size_t(row) * size_t(HQ) + size_t(qh)) * 256u + size_t(d);
    out[out_off] = static_cast<T>(float(attn_val) * float(sig));

// END _MERGE_GATED_SOURCE
