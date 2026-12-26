// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of batch_kernels.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _BATCH_SHORT_CONV_BODY

    // One thread per (channel c, batch row b); streams w = 0..W-1 in registers so
    // static weights and the prior tail are loaded from device memory once per row.
    const uint c = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint width = uint(x_shape[2]);
    if (c >= width || b >= uint(x_shape[0])) return;

    constexpr uint keep = uint(SIZE - 1);
    float sw[SIZE];
    for (uint j = 0u; j < uint(SIZE); ++j) {
        sw[j] = weight[size_t(j) * weight_strides[0] + size_t(c) * weight_strides[1]];
    }

    float h[SIZE];
    for (uint j = 0u; j < keep; ++j) {
        if (HAS_PREV) {
            h[j] = prev[size_t(b) * prev_strides[0] + size_t(j) * prev_strides[1] + size_t(c) * prev_strides[2]];
        } else {
            h[j] = 0.0f;
        }
#if WRITE_TAPE
        tape[(size_t(b) * (uint(W) + keep) + j) * width + c] = h[j];
#endif
    }

    const float divisor = as_type<float>(uint(DIVISOR));
    const uint head = DYNAMIC ? (c / (width / uint(HEADS))) : 0u;
    for (uint t = 0u; t < uint(W); ++t) {
        const float xval = static_cast<float>(
            x[size_t(b) * x_strides[0] + size_t(t) * x_strides[1] + size_t(c) * x_strides[2]]
        );
        h[keep] = xval;
#if WRITE_TAPE
        tape[(size_t(b) * (uint(W) + keep) + keep + t) * width + c] = xval;
#endif

        float acc = 0.0f;
        if (DYNAMIC) {
            for (uint lag = 0u; lag < uint(SIZE); ++lag) {
                const float offset = static_cast<float>(
                    change[size_t(b) * change_strides[0] + size_t(t) * change_strides[1]
                           + size_t(head * uint(SIZE) + lag) * change_strides[2]]
                );
                const float coeff = sw[lag] + offset;
                const float prod = h[keep - lag] * coeff;
                acc = acc + prod;
            }
        } else {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                acc += h[j] * sw[j];
            }
        }

        const float value = (xval + acc) / divisor;
        const size_t out_idx = (size_t(b) * uint(W) + t) * width + c;
#if HAS_RESIDUAL
        float joined = static_cast<float>(static_cast<T>(value));
        if (HAS_ADD) {
            joined = joined + static_cast<float>(
                add[size_t(b) * add_strides[0] + size_t(t) * add_strides[1] + size_t(c) * add_strides[2]]
            );
        }
        out[out_idx] = static_cast<U>(joined);
#else
        out[out_idx] = static_cast<T>(value);
#endif

        for (uint j = 0u; j < keep; ++j) {
            h[j] = h[j + 1u];
        }
    }

#if WRITE_TAIL
    for (uint r = 0u; r < keep; ++r) {
        tail[(size_t(b) * keep + r) * width + c] = h[r];
    }
#endif

// END _BATCH_SHORT_CONV_BODY

// MARK: - _BATCH_TREE_SHORT_CONV_BODY

    // Per-slot tree-aware static or dynamic short convolution across [B, W, C].
    // Uses independent 3D hist_idx[b, r, lag] (values < keep read prev[b, idx, c],
    // values >= keep read x[b, idx - keep, c]) so every batch slot has its own tree.
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint width = uint(x_shape[2]);
    const uint W = uint(x_shape[1]);
    if (c >= width || r >= W || b >= uint(x_shape[0])) return;

    constexpr uint keep = uint(SIZE - 1);
    const float xval = static_cast<float>(
        x[size_t(b) * x_strides[0] + size_t(r) * x_strides[1] + size_t(c) * x_strides[2]]
    );

    float acc = 0.0f;
    if (DYNAMIC) {
        const uint head = c / (width / uint(HEADS));
        for (uint lag = 0u; lag < uint(SIZE); ++lag) {
            const int idx = hist_idx[
                size_t(b) * hist_idx_strides[0]
                + size_t(r) * hist_idx_strides[1]
                + size_t(lag) * hist_idx_strides[2]
            ];
            float hv;
            if (idx < int(keep)) {
                hv = HAS_PREV
                    ? prev[size_t(b) * prev_strides[0] + size_t(idx) * prev_strides[1] + size_t(c) * prev_strides[2]]
                    : 0.0f;
            } else {
                hv = static_cast<float>(
                    x[size_t(b) * x_strides[0] + size_t(idx - int(keep)) * x_strides[1] + size_t(c) * x_strides[2]]
                );
            }
            const float offset = static_cast<float>(
                change[size_t(b) * change_strides[0] + size_t(r) * change_strides[1]
                       + size_t(head * uint(SIZE) + lag) * change_strides[2]]
            );
            const float coeff = weight[size_t(lag) * weight_strides[0] + size_t(c) * weight_strides[1]] + offset;
            const float prod = hv * coeff;
            acc = acc + prod;
        }
    } else {
        for (uint j = 0u; j < uint(SIZE); ++j) {
            const uint lag = uint(SIZE - 1) - j;
            const int idx = hist_idx[
                size_t(b) * hist_idx_strides[0]
                + size_t(r) * hist_idx_strides[1]
                + size_t(lag) * hist_idx_strides[2]
            ];
            float hv;
            if (idx < int(keep)) {
                hv = HAS_PREV
                    ? prev[size_t(b) * prev_strides[0] + size_t(idx) * prev_strides[1] + size_t(c) * prev_strides[2]]
                    : 0.0f;
            } else {
                hv = static_cast<float>(
                    x[size_t(b) * x_strides[0] + size_t(idx - int(keep)) * x_strides[1] + size_t(c) * x_strides[2]]
                );
            }
            acc += hv * weight[size_t(j) * weight_strides[0] + size_t(c) * weight_strides[1]];
        }
    }

    const float value = (xval + acc) / as_type<float>(uint(DIVISOR));
    const size_t out_idx = (size_t(b) * size_t(W) + size_t(r)) * size_t(width) + size_t(c);
#if HAS_RESIDUAL
    float joined = static_cast<float>(static_cast<T>(value));
    if (HAS_ADD) {
        joined = joined + static_cast<float>(
            add[size_t(b) * add_strides[0] + size_t(r) * add_strides[1] + size_t(c) * add_strides[2]]
        );
    }
    out[out_idx] = static_cast<U>(joined);
#else
    out[out_idx] = static_cast<T>(value);
#endif

// END _BATCH_TREE_SHORT_CONV_BODY

// MARK: - _BATCH_HEADS_BODY

    // One simdgroup per (batch b, row w, head slot).
    // Slots 0..QH-1: Q clip (+ global tau) and Rel clip (+ global tau on lane 0).
    // Slots QH..QH+KH-1: K clip -> written directly in [B, KH, W, HD] KV layout.
    // Slots QH+KH..QH+2*KH-1: V RMS norm -> written directly in [B, KH, W, HD] KV layout.
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint slots = uint(QH + 2 * KH);
    const uint total_bw = uint(B * W);
    if (unit >= total_bw * slots) return;

    const uint bw = unit / slots;
    const uint slot = unit % slots;
    const uint b = bw / uint(W);
    const uint w = bw % uint(W);

    float tau = 1.0f;
    if (GLOBAL) {
        const int off_b = offsets[size_t(b) * offsets_strides[0]];
#if TREE_MODE
        const int dep_bw = depths[size_t(b) * uint(W) + w];
        const float place = static_cast<float>(off_b + dep_bw + 1);
#else
        const float place = static_cast<float>(off_b + int(w) + 1);
#endif
        const float over = place / as_type<float>(uint(LOG_FLOOR));
        const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
    }

    constexpr uint DPL = (uint(HD) + 31u) / 32u;

    if (slot < uint(QH + KH)) {
        const bool is_q = slot < uint(QH);
        const uint h = is_q ? slot : (slot - uint(QH));
        float v[DPL];
        float part = 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                if (is_q) {
                    const size_t q_off = size_t(b) * qlin_strides[0] + size_t(w) * qlin_strides[1]
                                         + size_t(h * uint(HD) + d) * qlin_strides[2];
                    const size_t s_off = size_t(h) * qscale_strides[0] + size_t(d) * qscale_strides[1];
                    v[j] = static_cast<float>(qlin[q_off]) * static_cast<float>(qscale[s_off]);
                } else {
                    const size_t k_off = size_t(b) * kc_strides[0] + size_t(w) * kc_strides[1]
                                         + size_t(h * uint(HD) + d) * kc_strides[2];
                    v[j] = static_cast<float>(kc[k_off]);
                }
                const float sq = v[j] * v[j];
                part = sq + part;
            } else {
                v[j] = 0.0f;
            }
        }
        const float length = metal::precise::sqrt(simd_sum(part));
        const float ratio = as_type<float>(uint(QK_LIMIT)) / (length + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                T y = static_cast<T>(v[j] * factor);
                if (is_q) {
                    if (GLOBAL) {
                        y = static_cast<T>(static_cast<float>(y) * tau);
                    }
                    q_out[((size_t(b) * uint(W) + w) * uint(QH) + h) * uint(HD) + d] = y;
                } else {
                    k_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + d] = y;
                }
            }
        }
        if (is_q && lane == 0u) {
            float rv[RD];
            float total = 0.0f;
            for (uint j = 0u; j < uint(RD); ++j) {
                const size_t r_off = size_t(b) * rlin_strides[0] + size_t(w) * rlin_strides[1]
                                     + size_t(h * uint(RD) + j) * rlin_strides[2];
                const size_t rs_off = size_t(h) * rscale_strides[0] + size_t(j) * rscale_strides[1];
                rv[j] = static_cast<float>(rlin[r_off]) * static_cast<float>(rscale[rs_off]);
                const float sq = rv[j] * rv[j];
                total = sq + total;
            }
            const float rlength = metal::precise::sqrt(total);
            const float rratio = as_type<float>(uint(REL_LIMIT)) / (rlength + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0u; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel_out[((size_t(b) * uint(W) + w) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else {
        const uint h = slot - uint(QH + KH);
        float v[DPL];
        float acc = 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const size_t v_off = size_t(b) * vc_strides[0] + size_t(w) * vc_strides[1]
                                     + size_t(h * uint(HD) + d) * vc_strides[2];
                v[j] = static_cast<float>(vc[v_off]);
                acc += v[j] * v[j];
            } else {
                v[j] = 0.0f;
            }
        }
        const float inverse = VNORM
            ? metal::precise::rsqrt(simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS)))
            : 1.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                v_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + d] =
                    VNORM ? static_cast<T>(v[j] * inverse) : static_cast<T>(v[j]);
            }
        }
    }

// END _BATCH_HEADS_BODY

// MARK: - _BATCH_REL_ATTEND_HEADER

inline float batch_fast_sigmoid(float z) {
    const float az = metal::abs(z);
    const float y = (az > 88.0f) ? 0.0f : (1.0f / (1.0f + metal::fast::exp(az)));
    return (z < 0.0f) ? y : (1.0f - y);
}

template <uint DPL_N, bool FAST4, typename TT>
struct BrelSmemLoad {
    static inline void load(const threadgroup TT* row_ptr, uint lane, uint hd, thread float* out) {
        for (uint j = 0u; j < DPL_N; ++j) {
            const uint d = lane * DPL_N + j;
            out[j] = (d < hd) ? static_cast<float>(row_ptr[d]) : 0.0f;
        }
    }
};

template <>
struct BrelSmemLoad<4u, true, half> {
    static inline void load(const threadgroup half* row_ptr, uint lane, uint, thread float* out) {
        const half4 h_ = *reinterpret_cast<const threadgroup half4*>(row_ptr + lane * 4u);
        out[0] = static_cast<float>(h_.x);
        out[1] = static_cast<float>(h_.y);
        out[2] = static_cast<float>(h_.z);
        out[3] = static_cast<float>(h_.w);
    }
};

template <>
struct BrelSmemLoad<4u, true, bfloat16_t> {
    static inline void load(const threadgroup bfloat16_t* row_ptr, uint lane, uint, thread float* out) {
        const ushort4 v_ = *reinterpret_cast<const threadgroup ushort4*>(row_ptr + lane * 4u);
        out[0] = as_type<float>(uint(v_.x) << 16);
        out[1] = as_type<float>(uint(v_.y) << 16);
        out[2] = as_type<float>(uint(v_.z) << 16);
        out[3] = as_type<float>(uint(v_.w) << 16);
    }
};

template <>
struct BrelSmemLoad<4u, true, float> {
    static inline void load(const threadgroup float* row_ptr, uint lane, uint, thread float* out) {
        const float4 f_ = *reinterpret_cast<const threadgroup float4*>(row_ptr + lane * 4u);
        out[0] = f_.x;
        out[1] = f_.y;
        out[2] = f_.z;
        out[3] = f_.w;
    }
};

template <uint DPL_N, bool FAST4>
struct BrelPoLoad {
    static inline void load(const device float* row_ptr, uint lane, uint hd, thread float* out) {
        for (uint j = 0u; j < DPL_N; ++j) {
            const uint d = lane * DPL_N + j;
            out[j] = (d < hd) ? row_ptr[d] : 0.0f;
        }
    }
};

template <>
struct BrelPoLoad<4u, true> {
    static inline void load(const device float* row_ptr, uint lane, uint, thread float* out) {
        const float4 f_ = *reinterpret_cast<const device float4*>(row_ptr + lane * 4u);
        out[0] = f_.x;
        out[1] = f_.y;
        out[2] = f_.z;
        out[3] = f_.w;
    }
};

// END _BATCH_REL_ATTEND_HEADER

// MARK: - _BATCH_REL_ATTEND_PARTIALS_BODY

    // Threadgroup processes one (split, batch b, kv_head kh, row_group rg).
    // Each of the RG simdgroups owns one query row w = r0 + sg (and all GROUP query heads).
    // All RG simdgroups cooperatively stage TILE_K=16 historical keys & values into threadgroup
    // memory once from kc/vc in-place, reusing every DRAM byte across all W rows & GROUP heads.
    const uint split = threadgroup_position_in_grid.x;
    const uint bkh = threadgroup_position_in_grid.y;
    const uint rgrp = threadgroup_position_in_grid.z;
    const uint b = bkh / uint(KH);
    const uint kh = bkh % uint(KH);
    const uint r0 = rgrp * uint(RG);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint w = r0 + sg;
    const bool active_row = (w < uint(W));

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_SMEM4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);
    constexpr uint TILE_K = 16u;
    constexpr uint NT = uint(RG) * 32u;

    const float scale = as_type<float>(uint(SCALE));
    const int cap = int(kc_shape[2]);
    const int raw_h_start = hist_start[size_t(b) * hist_start_strides[0]];
    const int h_start = (WINDOW > 0 && cap > 0) ? (raw_h_start % cap) : raw_h_start;
    const int h_count = hist_count[size_t(b) * hist_count_strides[0]];

    float qs[GROUP][DPL];
    float peak[GROUP];
    float mass[GROUP];
    float acc[GROUP][DPL];
    size_t prof_base[GROUP];
    const size_t ps3 = size_t(prof_strides[3]);
    const size_t prof_bw = size_t(b) * prof_strides[0] + size_t(w) * prof_strides[1];
    for (uint g = 0u; g < uint(GROUP); ++g) {
        peak[g] = -FLT_MAX;
        mass[g] = 0.0f;
        const uint qh = kh * uint(GROUP) + g;
        prof_base[g] = prof_bw + size_t(qh) * prof_strides[2];
        for (uint j = 0u; j < DPL; ++j) {
            acc[g][j] = 0.0f;
            const uint d = lane * DPL + j;
            if (active_row && (HD % 32 == 0 || d < uint(HD))) {
                const size_t q_off = size_t(b) * q_strides[0] + size_t(w) * q_strides[1]
                                     + size_t(qh) * q_strides[2] + size_t(d) * q_strides[3];
                qs[g][j] = scale * static_cast<float>(q[q_off]);
            } else {
                qs[g][j] = 0.0f;
            }
        }
    }

    // Uniform historical key range for this (b, rgrp, split) across all threads in the TG.
    const int tg_c0 = (WINDOW > 0) ? max(0, h_count + int(r0) - WINDOW + 1) : 0;
    const int tg_n = max(0, h_count - tg_c0);
    const int chunk = (tg_n + NSPLITS - 1) / NSPLITS;
    const int s_begin = tg_c0 + int(split) * chunk;
    const int s_end = min(h_count, s_begin + chunk);

    alignas(16) threadgroup T k_smem[TILE_K * HD];
    alignas(16) threadgroup T v_smem[TILE_K * HD];

    const size_t k_base = size_t(b) * kc_strides[0] + size_t(kh) * kc_strides[1];
    const size_t v_base = size_t(b) * vc_strides[0] + size_t(kh) * vc_strides[1];
    const size_t ks2 = size_t(kc_strides[2]);
    const size_t ks3 = size_t(kc_strides[3]);
    const size_t vs2 = size_t(vc_strides[2]);
    const size_t vs3 = size_t(vc_strides[3]);

    // Vectorized 16-byte uint4 staging (8 bf16/fp16 or 4 fp32 elements per load) when
    // contiguous along HD and 16-byte aligned, keeping TG memory at 8 KB (TILE_K=16).
    constexpr uint EPV = 16u / uint(sizeof(T));
    constexpr uint VECS_PER_K = (uint(HD) >= EPV) ? (uint(HD) / EPV) : 1u;
    const bool vec16_ok = (uint(HD) >= EPV) && ((uint(HD) % EPV) == 0u)
                          && (ks3 == 1u) && (vs3 == 1u)
                          && ((ks2 & size_t(EPV - 1u)) == 0u)
                          && ((vs2 & size_t(EPV - 1u)) == 0u)
                          && (((reinterpret_cast<uintptr_t>(kc + k_base)
                                | reinterpret_cast<uintptr_t>(vc + v_base)) & 15u) == 0u);

    for (int tile_c = s_begin; tile_c < s_end; tile_c += int(TILE_K)) {
        const uint tile_len = uint(min(int(TILE_K), s_end - tile_c));
        if (vec16_ok) {
            const uint total_vecs = tile_len * VECS_PER_K;
            threadgroup uint4* k_smem_v = reinterpret_cast<threadgroup uint4*>(k_smem);
            threadgroup uint4* v_smem_v = reinterpret_cast<threadgroup uint4*>(v_smem);
            for (uint vidx = tid; vidx < total_vecs; vidx += NT) {
                const uint tk = vidx / VECS_PER_K;
                const uint dv = vidx % VECS_PER_K;
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                const device uint4* k_row = reinterpret_cast<const device uint4*>(kc + k_base + size_t(phys) * ks2);
                const device uint4* v_row = reinterpret_cast<const device uint4*>(vc + v_base + size_t(phys) * vs2);
                k_smem_v[vidx] = k_row[dv];
                v_smem_v[vidx] = v_row[dv];
            }
        } else {
            const uint total_elems = tile_len * uint(HD);
            for (uint idx = tid; idx < total_elems; idx += NT) {
                const uint tk = idx / uint(HD);
                const uint dd = idx % uint(HD);
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                k_smem[idx] = kc[k_base + size_t(phys) * ks2 + size_t(dd) * ks3];
                v_smem[idx] = vc[v_base + size_t(phys) * vs2 + size_t(dd) * vs3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_row) {
            const int min_dist_tile = (h_count - (tile_c + int(tile_len) - 1)) + int(w);
            const bool tile_skip = (WINDOW > 0 && min_dist_tile >= WINDOW);
            const bool tile_has_bias = (min_dist_tile < EXTENT);
            if (!tile_skip) {
                for (uint tk = 0u; tk < tile_len; ++tk) {
                    const int c = tile_c + int(tk);
                    const int dist = (h_count - c) + int(w);
                    if (WINDOW > 0 && dist >= WINDOW) {
                        continue;
                    }
                    float kv[DPL];
                    float vv[DPL];
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(k_smem + tk * uint(HD), lane, uint(HD), kv);
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(v_smem + tk * uint(HD), lane, uint(HD), vv);
                    for (uint g = 0u; g < uint(GROUP); ++g) {
                        float dot_p = 0.0f;
                        for (uint j = 0u; j < DPL; ++j) {
                            if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                                dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                            }
                        }
                        const float bias = (tile_has_bias && dist < EXTENT)
                            ? static_cast<float>(prof[prof_base[g] + size_t(dist) * ps3])
                            : 0.0f;
                        const float logit = simd_sum(dot_p) + bias;
                        if (mass[g] > 0.0f && logit <= peak[g]) {
                            const float wt = metal::fast::exp(logit - peak[g]);
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                            }
                            mass[g] += wt;
                        } else {
                            const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                            }
                            mass[g] = mass[g] * keep + 1.0f;
                            peak[g] = logit;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Current-panel causal keys j = 0..w are folded by the last split (or the only split when NSPLITS==1).
    if (active_row && int(split) == NSPLITS - 1) {
        const size_t kr_base = size_t(b) * kr_strides[0] + size_t(kh) * kr_strides[1];
        const size_t vr_base = size_t(b) * vr_strides[0] + size_t(kh) * vr_strides[1];
        for (uint jj = 0u; jj <= w; ++jj) {
            const int dist = int(w - jj);
            if (WINDOW > 0 && dist >= WINDOW) {
                continue;
            }
            float kv[DPL];
            float vv[DPL];
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                if (HD % 32 == 0 || d < uint(HD)) {
                    kv[j] = static_cast<float>(kr[kr_base + size_t(jj) * kr_strides[2] + size_t(d) * kr_strides[3]]);
                    vv[j] = static_cast<float>(vr[vr_base + size_t(jj) * vr_strides[2] + size_t(d) * vr_strides[3]]);
                } else {
                    kv[j] = 0.0f;
                    vv[j] = 0.0f;
                }
            }
            for (uint g = 0u; g < uint(GROUP); ++g) {
                float dot_p = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                        dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                    }
                }
                const float bias = (dist < EXTENT)
                    ? static_cast<float>(prof[prof_base[g] + size_t(dist) * ps3])
                    : 0.0f;
                const float logit = simd_sum(dot_p) + bias;
                if (mass[g] > 0.0f && logit <= peak[g]) {
                    const float wt = metal::fast::exp(logit - peak[g]);
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                    }
                    mass[g] += wt;
                } else {
                    const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                    }
                    mass[g] = mass[g] * keep + 1.0f;
                    peak[g] = logit;
                }
            }
        }
    }

    if (!active_row) return;

#if SINGLE_PASS
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                              + size_t(qh) * sink_strides[2];
        const float s_logit = static_cast<float>(sink[sk_off]);
        const float new_peak = (mass[g] > 0.0f) ? max(peak[g], s_logit) : s_logit;
        const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - new_peak) : 0.0f;
        const float sw = metal::fast::exp(s_logit - new_peak);
        const float denom = mass[g] * keep + sw;
        const float inv_denom = denom > 0.0f ? (keep / denom) : 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const float hv = static_cast<float>(static_cast<T>(acc[g][j] * inv_denom));
                const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                     + size_t(qh * uint(HD) + d) * gate_strides[2];
                const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
                hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
            }
        }
    }
#else
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t meta_idx = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS) + split);
        if (lane == 0u) {
            pm[meta_idx] = peak[g];
            pl[meta_idx] = mass[g];
        }
        const size_t vec_base = meta_idx * uint(HD);
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                po[vec_base + d] = acc[g][j];
            }
        }
    }
#endif

// END _BATCH_REL_ATTEND_PARTIALS_BODY

// MARK: - _BATCH_REL_ATTEND_MERGE_BODY

    // One simdgroup per (batch b, row w, query head qh).
    // Reduces NSPLITS partials, folds query-dependent sink, divides by mass, applies
    // inline precise sigmoid(gate), and writes contiguous hg [B, W, QH*HD].
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint total_units = uint(B * W * QH);
    if (unit >= total_units) return;

    const uint qh = unit % uint(QH);
    const uint bw = unit / uint(QH);
    const uint b = bw / uint(W);
    const uint w = bw % uint(W);

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_PO4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);

    const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                          + size_t(qh) * sink_strides[2];
    const float s_logit = static_cast<float>(sink[sk_off]);
    const size_t base_meta = ((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS);

    float global_peak = s_logit;
    for (uint s = 0u; s < uint(NSPLITS); ++s) {
        const float l_s = pl[base_meta + s];
        if (l_s > 0.0f) {
            global_peak = max(global_peak, pm[base_meta + s]);
        }
    }

    float total_mass = metal::fast::exp(s_logit - global_peak);
    float acc[DPL];
    for (uint j = 0u; j < DPL; ++j) acc[j] = 0.0f;

    for (uint s = 0u; s < uint(NSPLITS); ++s) {
        const float l_s = pl[base_meta + s];
        if (l_s > 0.0f) {
            const float rescale = metal::fast::exp(pm[base_meta + s] - global_peak);
            total_mass += l_s * rescale;
            const size_t vec_base = (base_meta + s) * uint(HD);
            float pv[DPL];
            BrelPoLoad<DPL, FAST_PO4>::load(po + vec_base, lane, uint(HD), pv);
            for (uint j = 0u; j < DPL; ++j) {
                acc[j] = metal::fma(pv[j], rescale, acc[j]);
            }
        }
    }

    const float inv_mass = total_mass > 0.0f ? (1.0f / total_mass) : 0.0f;
    for (uint j = 0u; j < DPL; ++j) {
        const uint d = lane * DPL + j;
        if (HD % 32 == 0 || d < uint(HD)) {
            const float hv = static_cast<float>(static_cast<T>(acc[j] * inv_mass));
            const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                 + size_t(qh * uint(HD) + d) * gate_strides[2];
            const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
            hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
        }
    }

// END _BATCH_REL_ATTEND_MERGE_BODY

// MARK: - _BATCH_TREE_REL_ATTEND_PARTIALS_BODY

    // Zero-copy batched tree relative attention (single-pass or split-K partials):
    // Shares TILE_K=16 historical KV rows in threadgroup memory across RG query rows and GROUP
    // query heads, applies per-slot tree depths[b, w] and ancestor bitmasks anc_masks[b, w],
    // folds query-dependent sink and inline sigmoid(gate) (single-pass) or emits split-K partials
    // compatible with mtplx_inkling_batch_rel_attend_merge.
    const uint split = threadgroup_position_in_grid.x;
    const uint bkh = threadgroup_position_in_grid.y;
    const uint rgrp = threadgroup_position_in_grid.z;
    const uint b = bkh / uint(KH);
    const uint kh = bkh % uint(KH);
    const uint r0 = rgrp * uint(RG);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint w = r0 + sg;
    const bool active_row = (w < uint(W));

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_SMEM4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);
    constexpr uint TILE_K = 16u;
    constexpr uint NT = uint(RG) * 32u;

    const float scale = as_type<float>(uint(SCALE));
    const int cap = int(kc_shape[2]);
    const int raw_h_start = hist_start[b];
    const int h_start = (WINDOW > 0 && cap > 0) ? (raw_h_start % cap) : raw_h_start;
    const int h_count = hist_count[b];
    const int depth_w = active_row ? depths[size_t(b) * uint(W) + w] : 0;
    const uint anc_w = active_row ? anc_masks[size_t(b) * uint(W) + w] : 0u;

    float qs[GROUP][DPL];
    float peak[GROUP];
    float mass[GROUP];
    float acc[GROUP][DPL];
    size_t prof_base[GROUP];
    const size_t prof_bw = (size_t(b) * uint(W) + w) * uint(QH);
    for (uint g = 0u; g < uint(GROUP); ++g) {
        peak[g] = -FLT_MAX;
        mass[g] = 0.0f;
        const uint qh = kh * uint(GROUP) + g;
        prof_base[g] = (prof_bw + size_t(qh)) * uint(EXTENT);
        for (uint j = 0u; j < DPL; ++j) {
            acc[g][j] = 0.0f;
            const uint d = lane * DPL + j;
            if (active_row && (HD % 32 == 0 || d < uint(HD))) {
                const size_t q_off = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d);
                qs[g][j] = scale * static_cast<float>(q[q_off]);
            } else {
                qs[g][j] = 0.0f;
            }
        }
    }

    // Tree nodes at any row index w can have depth >= 0 (including depth 0 on padded rows),
    // so cover all historical keys visible to depth 0 within WINDOW.
    const int tg_c0 = (WINDOW > 0) ? max(0, h_count - WINDOW + 1) : 0;
    const int tg_n = max(0, h_count - tg_c0);
    const int chunk = (tg_n + NSPLITS - 1) / NSPLITS;
    const int s_begin = tg_c0 + int(split) * chunk;
    const int s_end = min(h_count, s_begin + chunk);

    alignas(16) threadgroup T k_smem[TILE_K * HD];
    alignas(16) threadgroup T v_smem[TILE_K * HD];

    const size_t k_base = size_t(b) * kc_strides[0] + size_t(kh) * kc_strides[1];
    const size_t v_base = size_t(b) * vc_strides[0] + size_t(kh) * vc_strides[1];
    const size_t ks2 = size_t(kc_strides[2]);
    const size_t ks3 = size_t(kc_strides[3]);
    const size_t vs2 = size_t(vc_strides[2]);
    const size_t vs3 = size_t(vc_strides[3]);

    constexpr uint EPV = 16u / uint(sizeof(T));
    constexpr uint VECS_PER_K = (uint(HD) >= EPV) ? (uint(HD) / EPV) : 1u;
    const bool vec16_ok = (uint(HD) >= EPV) && ((uint(HD) % EPV) == 0u)
                          && (ks3 == 1u) && (vs3 == 1u)
                          && ((ks2 & size_t(EPV - 1u)) == 0u)
                          && ((vs2 & size_t(EPV - 1u)) == 0u)
                          && (((reinterpret_cast<uintptr_t>(kc + k_base)
                                | reinterpret_cast<uintptr_t>(vc + v_base)) & 15u) == 0u);

    for (int tile_c = s_begin; tile_c < s_end; tile_c += int(TILE_K)) {
        const uint tile_len = uint(min(int(TILE_K), s_end - tile_c));
        if (vec16_ok) {
            const uint total_vecs = tile_len * VECS_PER_K;
            threadgroup uint4* k_smem_v = reinterpret_cast<threadgroup uint4*>(k_smem);
            threadgroup uint4* v_smem_v = reinterpret_cast<threadgroup uint4*>(v_smem);
            for (uint vidx = tid; vidx < total_vecs; vidx += NT) {
                const uint tk = vidx / VECS_PER_K;
                const uint dv = vidx % VECS_PER_K;
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                const device uint4* k_row = reinterpret_cast<const device uint4*>(kc + k_base + size_t(phys) * ks2);
                const device uint4* v_row = reinterpret_cast<const device uint4*>(vc + v_base + size_t(phys) * vs2);
                k_smem_v[vidx] = k_row[dv];
                v_smem_v[vidx] = v_row[dv];
            }
        } else {
            const uint total_elems = tile_len * uint(HD);
            for (uint idx = tid; idx < total_elems; idx += NT) {
                const uint tk = idx / uint(HD);
                const uint dd = idx % uint(HD);
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                k_smem[idx] = kc[k_base + size_t(phys) * ks2 + size_t(dd) * ks3];
                v_smem[idx] = vc[v_base + size_t(phys) * vs2 + size_t(dd) * vs3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_row) {
            const int min_dist_tile = (h_count - (tile_c + int(tile_len) - 1)) + depth_w;
            const bool tile_skip = (WINDOW > 0 && min_dist_tile >= WINDOW);
            const bool tile_has_bias = (min_dist_tile < EXTENT);
            if (!tile_skip) {
                for (uint tk = 0u; tk < tile_len; ++tk) {
                    const int c = tile_c + int(tk);
                    const int dist = (h_count - c) + depth_w;
                    if (WINDOW > 0 && dist >= WINDOW) {
                        continue;
                    }
                    float kv[DPL];
                    float vv[DPL];
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(k_smem + tk * uint(HD), lane, uint(HD), kv);
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(v_smem + tk * uint(HD), lane, uint(HD), vv);
                    for (uint g = 0u; g < uint(GROUP); ++g) {
                        float dot_p = 0.0f;
                        for (uint j = 0u; j < DPL; ++j) {
                            if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                                dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                            }
                        }
                        const float bias = (tile_has_bias && dist < EXTENT)
                            ? static_cast<float>(prof[prof_base[g] + size_t(dist)])
                            : 0.0f;
                        const float logit = simd_sum(dot_p) + bias;
                        if (mass[g] > 0.0f && logit <= peak[g]) {
                            const float wt = metal::fast::exp(logit - peak[g]);
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                            }
                            mass[g] += wt;
                        } else {
                            const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                            }
                            mass[g] = mass[g] * keep + 1.0f;
                            peak[g] = logit;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Current-panel tree ancestor keys (bitmask anc_w) are folded by the last split.
    if (active_row && int(split) == NSPLITS - 1) {
        const size_t kr_base = (size_t(b) * uint(KH) + kh) * uint(W) * uint(HD);
        uint rem_mask = anc_w;
        while (rem_mask != 0u) {
            const uint jj = metal::ctz(rem_mask);
            rem_mask &= (rem_mask - 1u);
            if (jj >= uint(W)) break;
            const int dist = depth_w - depths[size_t(b) * uint(W) + jj];
            if (dist < 0 || (WINDOW > 0 && dist >= WINDOW)) {
                continue;
            }
            float kv[DPL];
            float vv[DPL];
            const size_t krow = kr_base + size_t(jj) * uint(HD);
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                if (HD % 32 == 0 || d < uint(HD)) {
                    kv[j] = static_cast<float>(kr[krow + d]);
                    vv[j] = static_cast<float>(vr[krow + d]);
                } else {
                    kv[j] = 0.0f;
                    vv[j] = 0.0f;
                }
            }
            for (uint g = 0u; g < uint(GROUP); ++g) {
                float dot_p = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                        dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                    }
                }
                const float bias = (dist < EXTENT)
                    ? static_cast<float>(prof[prof_base[g] + size_t(dist)])
                    : 0.0f;
                const float logit = simd_sum(dot_p) + bias;
                if (mass[g] > 0.0f && logit <= peak[g]) {
                    const float wt = metal::fast::exp(logit - peak[g]);
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                    }
                    mass[g] += wt;
                } else {
                    const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                    }
                    mass[g] = mass[g] * keep + 1.0f;
                    peak[g] = logit;
                }
            }
        }
    }

    if (!active_row) return;

#if SINGLE_PASS
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                              + size_t(qh) * sink_strides[2];
        const float s_logit = static_cast<float>(sink[sk_off]);
        const float new_peak = (mass[g] > 0.0f) ? max(peak[g], s_logit) : s_logit;
        const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - new_peak) : 0.0f;
        const float sw = metal::fast::exp(s_logit - new_peak);
        const float denom = mass[g] * keep + sw;
        const float inv_denom = denom > 0.0f ? (keep / denom) : 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const float hv = static_cast<float>(static_cast<T>(acc[g][j] * inv_denom));
                const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                     + size_t(qh * uint(HD) + d) * gate_strides[2];
                const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
                hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
            }
        }
    }
#else
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t meta_idx = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS) + split);
        if (lane == 0u) {
            pm[meta_idx] = peak[g];
            pl[meta_idx] = mass[g];
        }
        const size_t vec_base = meta_idx * uint(HD);
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                po[vec_base + d] = acc[g][j];
            }
        }
    }
#endif

// END _BATCH_TREE_REL_ATTEND_PARTIALS_BODY

// MARK: - _BATCH_EXPERT_COMBINE_CONV_BODY

    // Fuses 8-way NVFP4/MXFP8 expert combine + per-batch static 4-tap mlp_sconv + residual add.
    // One thread per (channel c, batch row b), walking w = 0..W-1 with independent per-batch tail.
    const uint c = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    if (c >= uint(H) || b >= uint(B)) return;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (HAS_PREV) {
        h0 = tail[size_t(b) * tail_strides[0] + size_t(0) * tail_strides[1] + size_t(c) * tail_strides[2]];
        h1 = tail[size_t(b) * tail_strides[0] + size_t(1) * tail_strides[1] + size_t(c) * tail_strides[2]];
        h2 = tail[size_t(b) * tail_strides[0] + size_t(2) * tail_strides[1] + size_t(c) * tail_strides[2]];
    }
    const float w0 = conv_w[size_t(0) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w1 = conv_w[size_t(1) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w2 = conv_w[size_t(2) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w3 = conv_w[size_t(3) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float divisor = as_type<float>(uint(DIVISOR));

#if TREE_MODE
    float xrow[W];
    for (uint ww = 0u; ww < uint(W); ++ww) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        xrow[ww] = x3;
        taps[size_t(r) * uint(H) + c] = x3;
    }
    const float tprev[3] = {h0, h1, h2};
    const float cw_arr[4] = {w0, w1, w2, w3};
    for (uint ww = 0u; ww < uint(W); ++ww) {
        float cacc = 0.0f;
        for (uint t = 0u; t < 4u; ++t) {
            const uint lag = 3u - t;
            const int hidx = hist_idx[(size_t(b) * uint(W) + ww) * 4u + lag];
            const float hv = (hidx < 3) ? tprev[hidx] : xrow[hidx - 3];
            cacc += hv * cw_arr[t];
        }
        const T conv = static_cast<T>((xrow[ww] + cacc) / divisor);
        const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                                   + size_t(c) * partial_strides[2]];
        out[size_t(b * uint(W) + ww) * uint(H) + c] = static_cast<T>(pval + static_cast<float>(conv));
    }
#else
    for (uint ww = 0u; ww < uint(W); ++ww) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        const size_t out_idx = size_t(r) * uint(H) + c;
        taps[out_idx] = x3;

        float cacc = 0.0f;
        cacc += h0 * w0;
        cacc += h1 * w1;
        cacc += h2 * w2;
        cacc += x3 * w3;
        const T conv = static_cast<T>((x3 + cacc) / divisor);
        const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                                   + size_t(c) * partial_strides[2]];
        out[out_idx] = static_cast<T>(pval + static_cast<float>(conv));
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
#endif

// END _BATCH_EXPERT_COMBINE_CONV_BODY

// MARK: - _BATCH_EXPERT_COMBINE_CONV_ROWS_BODY

    // Row-parallel fused 8-way NVFP4/MXFP8 expert combine + 4-tap mlp_sconv + residual add.
    // Threadgroup handles 32 contiguous channels x W rows (32*W <= 256 threads; 288 TGs at
    // H=2304, B=4, W=4 -> 8x TG concurrency and 4x parallel expert combine):
    // Phase 1 computes all W rows' expert combine in parallel and stages x3 into TG mem;
    // Phase 2 computes all W rows' 4-tap static conv (linear or per-slot tree) + residual add.
    const uint tid = thread_position_in_threadgroup.x;
    const uint c_local = tid & 31u;
    const uint ww = tid >> 5;
    const uint c = threadgroup_position_in_grid.x * 32u + c_local;
    const uint b = threadgroup_position_in_grid.y;

    threadgroup float xs[W][32];

    const bool valid = (c < uint(H)) && (b < uint(B)) && (ww < uint(W));
    float x3 = 0.0f;
    if (valid) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        x3 = static_cast<float>(routed);
        taps[size_t(r) * uint(H) + c] = x3;
        xs[ww][c_local] = x3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;

    const float w0 = conv_w[size_t(0) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w1 = conv_w[size_t(1) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w2 = conv_w[size_t(2) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w3 = conv_w[size_t(3) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float divisor = as_type<float>(uint(DIVISOR));

    float cacc = 0.0f;
#if TREE_MODE
    const float cw_arr[4] = {w0, w1, w2, w3};
    for (uint t = 0u; t < 4u; ++t) {
        const uint lag = 3u - t;
        const int hidx = hist_idx[(size_t(b) * uint(W) + ww) * 4u + lag];
        float hv;
        if (hidx < 3) {
            hv = HAS_PREV
                ? tail[size_t(b) * tail_strides[0] + size_t(hidx) * tail_strides[1] + size_t(c) * tail_strides[2]]
                : 0.0f;
        } else {
            hv = xs[uint(hidx - 3)][c_local];
        }
        cacc += hv * cw_arr[t];
    }
#else
    float h[3];
    for (uint t = 0u; t < 3u; ++t) {
        const uint idx = ww + t;
        if (idx < 3u) {
            h[t] = HAS_PREV
                ? tail[size_t(b) * tail_strides[0] + size_t(idx) * tail_strides[1] + size_t(c) * tail_strides[2]]
                : 0.0f;
        } else {
            h[t] = xs[idx - 3u][c_local];
        }
    }
    cacc += h[0] * w0;
    cacc += h[1] * w1;
    cacc += h[2] * w2;
    cacc += x3 * w3;
#endif
    const T conv = static_cast<T>((x3 + cacc) / divisor);
    const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                               + size_t(c) * partial_strides[2]];
    const size_t out_idx = size_t(b * uint(W) + ww) * uint(H) + c;
    out[out_idx] = static_cast<T>(pval + static_cast<float>(conv));

// END _BATCH_EXPERT_COMBINE_CONV_ROWS_BODY

// MARK: - _BATCH_ROLLBACK_CONV_BODY

    // Single-dispatch ragged rollback of all 4 convolution tails of a visit across B rows.
    // For batch row b keeping k = kept[b] (1 <= k <= R) tokens, output slot s row r (0..KEEP-1)
    // picks logical position pos = k + r from [prev_s[b, 0..KEEP-1], x_s[b, 0..R-1]].
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint total_cols = uint(W0 + W1 + W2 + W3);
    if (b >= uint(B) || gid >= uint(KEEP) * total_cols) return;

    const uint r = gid / total_cols;
    const uint col_all = gid % total_cols;
#if TREE_MODE
    const uint pos = uint(tail_src[size_t(b) * uint(KEEP) + r]);
#else
    const uint k = uint(kept[size_t(b) * kept_strides[0]]);
    const uint pos = k + r;
#endif

    if (col_all < uint(W0)) {
        const uint c = col_all;
        const float val = (pos < uint(KEEP))
            ? (HAS_P0 ? p0[size_t(b) * p0_strides[0] + size_t(pos) * p0_strides[1] + size_t(c) * p0_strides[2]] : 0.0f)
            : static_cast<float>(x0[size_t(b) * x0_strides[0] + size_t(pos - uint(KEEP)) * x0_strides[1] + size_t(c) * x0_strides[2]]);
        o0[(size_t(b) * uint(KEEP) + r) * uint(W0) + c] = val;
    } else if (col_all < uint(W0 + W1)) {
        const uint c = col_all - uint(W0);
        const float val = (pos < uint(KEEP))
            ? (HAS_P1 ? p1[size_t(b) * p1_strides[0] + size_t(pos) * p1_strides[1] + size_t(c) * p1_strides[2]] : 0.0f)
            : static_cast<float>(x1[size_t(b) * x1_strides[0] + size_t(pos - uint(KEEP)) * x1_strides[1] + size_t(c) * x1_strides[2]]);
        o1[(size_t(b) * uint(KEEP) + r) * uint(W1) + c] = val;
    } else if (col_all < uint(W0 + W1 + W2)) {
        const uint c = col_all - uint(W0 + W1);
        const float val = (pos < uint(KEEP))
            ? (HAS_P2 ? p2[size_t(b) * p2_strides[0] + size_t(pos) * p2_strides[1] + size_t(c) * p2_strides[2]] : 0.0f)
            : static_cast<float>(x2[size_t(b) * x2_strides[0] + size_t(pos - uint(KEEP)) * x2_strides[1] + size_t(c) * x2_strides[2]]);
        o2[(size_t(b) * uint(KEEP) + r) * uint(W2) + c] = val;
    } else {
        const uint c = col_all - uint(W0 + W1 + W2);
        const float val = (pos < uint(KEEP))
            ? (HAS_P3 ? p3[size_t(b) * p3_strides[0] + size_t(pos) * p3_strides[1] + size_t(c) * p3_strides[2]] : 0.0f)
            : static_cast<float>(x3[size_t(b) * x3_strides[0] + size_t(pos - uint(KEEP)) * x3_strides[1] + size_t(c) * x3_strides[2]]);
        o3[(size_t(b) * uint(KEEP) + r) * uint(W3) + c] = val;
    }

// END _BATCH_ROLLBACK_CONV_BODY

// MARK: - _BATCH_ROLLBACK_CONV_PAIR_BODY

    // Single-dispatch ragged rollback of two visits' 4 convolution tails (8 outputs total,
    // 30 Metal buffers <= 31). Prior tails ap0..3/bp0..3 and ax2/ax3/bx2/bx3 are row-contiguous;
    // ax0/ax1/bx0/bx1 and kept support strided views directly via *_strides.
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint a_cols = uint(AW0 + AW1 + AW2 + AW3);
    const uint b_cols = uint(BW0 + BW1 + BW2 + BW3);
    const uint total_cols = a_cols + b_cols;
    if (b >= uint(B) || gid >= uint(KEEP) * total_cols) return;

    const uint r = gid / total_cols;
    const uint col_all = gid % total_cols;
#if TREE_MODE
    const uint pos = uint(tail_src[size_t(b) * uint(KEEP) + r]);
#else
    const uint k = uint(kept[size_t(b) * kept_strides[0]]);
    const uint pos = k + r;
#endif

    if (col_all < a_cols) {
        if (col_all < uint(AW0)) {
            const uint c = col_all;
            const float val = (pos < uint(KEEP))
                ? ap0[(size_t(b) * uint(KEEP) + pos) * uint(AW0) + c]
                : static_cast<float>(ax0[size_t(b) * ax0_strides[0] + size_t(pos - uint(KEEP)) * ax0_strides[1] + size_t(c) * ax0_strides[2]]);
            ao0[(size_t(b) * uint(KEEP) + r) * uint(AW0) + c] = val;
        } else if (col_all < uint(AW0 + AW1)) {
            const uint c = col_all - uint(AW0);
            const float val = (pos < uint(KEEP))
                ? ap1[(size_t(b) * uint(KEEP) + pos) * uint(AW1) + c]
                : static_cast<float>(ax1[size_t(b) * ax1_strides[0] + size_t(pos - uint(KEEP)) * ax1_strides[1] + size_t(c) * ax1_strides[2]]);
            ao1[(size_t(b) * uint(KEEP) + r) * uint(AW1) + c] = val;
        } else if (col_all < uint(AW0 + AW1 + AW2)) {
            const uint c = col_all - uint(AW0 + AW1);
            const float val = (pos < uint(KEEP))
                ? ap2[(size_t(b) * uint(KEEP) + pos) * uint(AW2) + c]
                : static_cast<float>(ax2[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(AW2) + c]);
            ao2[(size_t(b) * uint(KEEP) + r) * uint(AW2) + c] = val;
        } else {
            const uint c = col_all - uint(AW0 + AW1 + AW2);
            const float val = (pos < uint(KEEP))
                ? ap3[(size_t(b) * uint(KEEP) + pos) * uint(AW3) + c]
                : static_cast<float>(ax3[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(AW3) + c]);
            ao3[(size_t(b) * uint(KEEP) + r) * uint(AW3) + c] = val;
        }
    } else {
        const uint bcol = col_all - a_cols;
        if (bcol < uint(BW0)) {
            const uint c = bcol;
            const float val = (pos < uint(KEEP))
                ? bp0[(size_t(b) * uint(KEEP) + pos) * uint(BW0) + c]
                : static_cast<float>(bx0[size_t(b) * bx0_strides[0] + size_t(pos - uint(KEEP)) * bx0_strides[1] + size_t(c) * bx0_strides[2]]);
            bo0[(size_t(b) * uint(KEEP) + r) * uint(BW0) + c] = val;
        } else if (bcol < uint(BW0 + BW1)) {
            const uint c = bcol - uint(BW0);
            const float val = (pos < uint(KEEP))
                ? bp1[(size_t(b) * uint(KEEP) + pos) * uint(BW1) + c]
                : static_cast<float>(bx1[size_t(b) * bx1_strides[0] + size_t(pos - uint(KEEP)) * bx1_strides[1] + size_t(c) * bx1_strides[2]]);
            bo1[(size_t(b) * uint(KEEP) + r) * uint(BW1) + c] = val;
        } else if (bcol < uint(BW0 + BW1 + BW2)) {
            const uint c = bcol - uint(BW0 + BW1);
            const float val = (pos < uint(KEEP))
                ? bp2[(size_t(b) * uint(KEEP) + pos) * uint(BW2) + c]
                : static_cast<float>(bx2[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(BW2) + c]);
            bo2[(size_t(b) * uint(KEEP) + r) * uint(BW2) + c] = val;
        } else {
            const uint c = bcol - uint(BW0 + BW1 + BW2);
            const float val = (pos < uint(KEEP))
                ? bp3[(size_t(b) * uint(KEEP) + pos) * uint(BW3) + c]
                : static_cast<float>(bx3[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(BW3) + c]);
            bo3[(size_t(b) * uint(KEEP) + r) * uint(BW3) + c] = val;
        }
    }

// END _BATCH_ROLLBACK_CONV_PAIR_BODY

// MARK: - _BATCH_MARKOV_RNN_BODY

    // Batched 1-launch Markov RNN step across B rows:
    // Gathers table[prev[b]], multiplies stored 16-bit/32-bit rnn_w[:, :2*R] in FP32,
    // adds cond[b], and computes gate/cand/state_out/signal for all B rows in parallel.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint j = threadgroup_position_in_grid.x * 8u + sg;
    const uint b = threadgroup_position_in_grid.y;
    if (b >= uint(B)) return;

    threadgroup float xbuf[2 * R];
    const size_t tok = size_t(prev[b]);
    const size_t sb = size_t(b) * uint(R);
    for (uint c = tid; c < uint(2 * R); c += 256u) {
        xbuf[c] = (c < uint(R))
            ? static_cast<float>(state[sb + c])
            : static_cast<float>(table[tok * uint(R) + (c - uint(R))]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= uint(R)) return;

    const device WT* wg = rnn_w + size_t(j) * uint(W_STRIDE);
    const device WT* wc = rnn_w + size_t(uint(R) + j) * uint(W_STRIDE);
    const device WT* wo = rnn_w + size_t(2u * uint(R) + j) * uint(W_STRIDE);
    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    for (uint c = lane; c < uint(2 * R); c += 32u) {
        const float xv = xbuf[c];
        dg = metal::fma(static_cast<float>(wg[c]), xv, dg);
        dc = metal::fma(static_cast<float>(wc[c]), xv, dc);
        do_ = metal::fma(static_cast<float>(wo[c]), xv, do_);
    }
    dg = simd_sum(dg);
    dc = simd_sum(dc);
    do_ = simd_sum(do_);
    if (lane == 0u) {
        const size_t c_row = size_t(b) * cond_strides[0];
        const size_t c_col = size_t(cond_strides[1]);
        const T ug = static_cast<T>(dg + cond[c_row + size_t(j) * c_col]);
        const T uc = static_cast<T>(dc + cond[c_row + size_t(uint(R) + j) * c_col]);
        const T uo = static_cast<T>(do_ + cond[c_row + size_t(2u * uint(R) + j) * c_col]);
        const T gate = static_cast<T>(bm_sigmoid(static_cast<float>(ug)));
        const T cand = static_cast<T>(metal::precise::tanh(static_cast<float>(uc)));
        const T st = state[sb + j];
        const T one = static_cast<T>(1.0f);
        state_out[sb + j] = static_cast<T>(gate * st + (one - gate) * cand);
        signal[sb + j] = static_cast<T>(metal::precise::tanh(static_cast<float>(uo)));
    }

// END _BATCH_MARKOV_RNN_BODY

// MARK: - _BATCH_MARKOV_FOLD_Q8_BODY

    // Batched 1-launch SLC-resident Q8 (g64) Markov fold + fbias + base_step add:
    // Reads the 54.4 MB Q8 codes/scales/biases ONCE across all B rows (1 <= B <= 8).
    // Supports strided base_rows (e.g. base[:, i]) directly via base_rows_strides.
    // 4 simdgroups (128 threads) per threadgroup; each simdgroup computes NR=4 vocab rows.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint v0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;

    constexpr uint BLKS = uint(R) / 256u;
    constexpr uint WORDS_ROW = uint(R) / 4u;
    constexpr uint GROUPS_ROW = uint(R) / 64u;

    threadgroup float sig_smem[B * R];
    for (uint idx = tid; idx < uint(B * R); idx += 128u) {
        const uint sb_ = idx / uint(R);
        const uint sc_ = idx % uint(R);
        sig_smem[idx] = static_cast<float>(
            signal[size_t(sb_) * signal_strides[0] + size_t(sc_) * signal_strides[1]]
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float xsum[B][BLKS];
    for (uint b = 0u; b < uint(B); ++b) {
        for (uint blk = 0u; blk < BLKS; ++blk) {
            const uint base_c = b * uint(R) + blk * 256u + lane * 8u;
            float s = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                s += sig_smem[base_c + e];
            }
            xsum[b][blk] = s;
        }
    }

    const uint g_off = lane >> 3;
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint v = v0 + rr;
        if (v >= uint(V)) break;
        const device uint* wrow = codes + size_t(v) * WORDS_ROW;
        const device ST* srow = scales + size_t(v) * GROUPS_ROW;
        const device ST* brow = biases + size_t(v) * GROUPS_ROW;

        float acc[B];
        for (uint b = 0u; b < uint(B); ++b) acc[b] = 0.0f;

        for (uint blk = 0u; blk < BLKS; ++blk) {
            const uint2 w = *reinterpret_cast<const device uint2*>(wrow + blk * 64u + lane * 2u);
            const uint gi = blk * 4u + g_off;
            const float sc = static_cast<float>(srow[gi]);
            const float bi = static_cast<float>(brow[gi]);
            const float w0 = float(w.x & 0xFFu);
            const float w1 = float((w.x >> 8) & 0xFFu);
            const float w2 = float((w.x >> 16) & 0xFFu);
            const float w3 = float(w.x >> 24);
            const float w4 = float(w.y & 0xFFu);
            const float w5 = float((w.y >> 8) & 0xFFu);
            const float w6 = float((w.y >> 16) & 0xFFu);
            const float w7 = float(w.y >> 24);
            for (uint b = 0u; b < uint(B); ++b) {
                const uint base_c = b * uint(R) + blk * 256u + lane * 8u;
                float qdot = sig_smem[base_c + 0u] * w0;
                qdot = metal::fma(sig_smem[base_c + 1u], w1, qdot);
                qdot = metal::fma(sig_smem[base_c + 2u], w2, qdot);
                qdot = metal::fma(sig_smem[base_c + 3u], w3, qdot);
                qdot = metal::fma(sig_smem[base_c + 4u], w4, qdot);
                qdot = metal::fma(sig_smem[base_c + 5u], w5, qdot);
                qdot = metal::fma(sig_smem[base_c + 6u], w6, qdot);
                qdot = metal::fma(sig_smem[base_c + 7u], w7, qdot);
                acc[b] += metal::fma(sc, qdot, bi * xsum[b][blk]);
            }
        }

        const float fb_v = static_cast<float>(fbias[v]);
        for (uint b = 0u; b < uint(B); ++b) {
            const float total = simd_sum(acc[b]);
            if (lane == 0u) {
                const size_t b_idx = size_t(b) * base_rows_strides[0] + size_t(v) * base_rows_strides[1];
                const size_t out_idx = size_t(b) * uint(V) + v;
                out[out_idx] = static_cast<OT>(static_cast<float>(base_rows[b_idx]) + (fb_v + total));
            }
        }
    }

// END _BATCH_MARKOV_FOLD_Q8_BODY

// MARK: - _BATCH_SKINNY_LINEAR_HEADER

inline void bsl_load4(const device half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const device half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}
inline void bsl_load4(const device bfloat16_t* ptr, thread float* out) {
    const ushort4 v_ = *reinterpret_cast<const device ushort4*>(ptr);
    out[0] = as_type<float>(uint(v_.x) << 16);
    out[1] = as_type<float>(uint(v_.y) << 16);
    out[2] = as_type<float>(uint(v_.z) << 16);
    out[3] = as_type<float>(uint(v_.w) << 16);
}

// END _BATCH_SKINNY_LINEAR_HEADER

// MARK: - _BATCH_SKINNY_LINEAR_BODY

    // Single-launch register-tiled BF16/FP16 projection out[M, N] = x[M, K] @ w[N, K]^T
    // tailored to 13 <= M <= 32 (eliminates the 64-row NAX tile cliff at M=16):
    // 4 simdgroups (128 threads) per TG, 2 output rows per simdgroup (8 outputs/TG),
    // RCH = M for M <= 16 (single weight pass) and RCH = ceil(M / 2) for 17 <= M <= 32.
    const uint group = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first = group * 8u + sg * 2u;
    const uint N = uint(w_shape[0]);
    const uint K = uint(w_shape[1]);
    if (first >= N) return;
    const bool has_second = (first + 1u) < N;

    const device T* w0 = w + size_t(first) * size_t(K);
    const device T* w1 = has_second ? (w0 + size_t(K)) : w0;

    for (uint r0 = 0u; r0 < uint(M); r0 += uint(RCH)) {
        float sum0[RCH];
        float sum1[RCH];
        for (uint r = 0u; r < uint(RCH); ++r) {
            sum0[r] = 0.0f;
            sum1[r] = 0.0f;
        }
        for (uint col = 4u * lane; col < K; col += 128u) {
            float wt0[4];
            float wt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bsl_load4(w0 + col, wt0);
            if (has_second) {
                bsl_load4(w1 + col, wt1);
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const uint row = (r0 + r < uint(M)) ? (r0 + r) : (uint(M) - 1u);
                float xv[4];
                bsl_load4(x + size_t(row) * size_t(K) + col, xv);
                sum0[r] = metal::fma(wt0[0], xv[0], sum0[r]);
                sum0[r] = metal::fma(wt0[1], xv[1], sum0[r]);
                sum0[r] = metal::fma(wt0[2], xv[2], sum0[r]);
                sum0[r] = metal::fma(wt0[3], xv[3], sum0[r]);
                if (has_second) {
                    sum1[r] = metal::fma(wt1[0], xv[0], sum1[r]);
                    sum1[r] = metal::fma(wt1[1], xv[1], sum1[r]);
                    sum1[r] = metal::fma(wt1[2], xv[2], sum1[r]);
                    sum1[r] = metal::fma(wt1[3], xv[3], sum1[r]);
                }
            }
        }
        for (uint r = 0u; r < uint(RCH); ++r) {
            const float tot0 = simd_sum(sum0[r]);
            const float tot1 = has_second ? simd_sum(sum1[r]) : 0.0f;
            if (lane == 0u && (r0 + r) < uint(M)) {
                const size_t base = size_t(r0 + r) * size_t(N) + size_t(first);
                out[base] = static_cast<T>(tot0);
                if (has_second) {
                    out[base + 1u] = static_cast<T>(tot1);
                }
            }
        }
    }

// END _BATCH_SKINNY_LINEAR_BODY

// MARK: - _BATCH_PROJECT_BASE_HEADER

inline void bp_load4(const device half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const device half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}
inline void bp_load4(const device bfloat16_t* ptr, thread float* out) {
    const ushort4 v_ = *reinterpret_cast<const device ushort4*>(ptr);
    out[0] = as_type<float>(uint(v_.x) << 16);
    out[1] = as_type<float>(uint(v_.y) << 16);
    out[2] = as_type<float>(uint(v_.z) << 16);
    out[3] = as_type<float>(uint(v_.w) << 16);
}

// END _BATCH_PROJECT_BASE_HEADER

// MARK: - _BATCH_PROJECT_AFFINE_HELPERS

template <typename H>
inline float bp_lane_take(const thread float* xv, thread float* xt, uint bits) {
    H v[8];
    for (uint t = 0u; t < 8u; ++t) v[t] = static_cast<H>(xv[t]);
    return (bits == 4u) ? affine_lane::take<8, 4>(v, xt) : affine_lane::take<8, 8>(v, xt);
}
inline void bp_lane_unpack(const device uint32_t* words, thread float* wf, uint bits) {
    if (bits == 4u) {
        affine_lane::unpack<8, 4>(words, wf);
    } else {
        affine_lane::unpack<8, 8>(words, wf);
    }
}
inline float bp_lane_term(const thread float* xt, const thread float* wf, float scale, float bias,
                          float tot, uint bits) {
    return (bits == 4u) ? affine_lane::term<8, 4>(xt, wf, scale, bias, tot)
                        : affine_lane::term<8, 8>(xt, wf, scale, bias, tot);
}

// END _BATCH_PROJECT_AFFINE_HELPERS

// MARK: - _BATCH_PROJECT_BODY

    // Single-dispatch fused batched Stage A2+A3+A4 across B*W = M rows (1 <= M <= 32):
    // Projects Q/Rel/sink (QH units), K/+taps (KH units), V/+taps (KH units), and Gate
    // (GN/GROWS units) using 2 output rows/simdgroup and RCH = M (for M <= 16, 1x weight
    // read, 32 acc regs/thread, 0 spills), then runs per-batch isolated K/V 4-tap short
    // conv, Q/Rel/K L2 clips, per-batch global tau, V RMS norm, and direct [B,KH,W,HD] KV write.
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NSG = 8u;
    constexpr uint OQ = uint(HD + RD + 1);
    constexpr uint OK = uint(HD + TAPS);
    constexpr uint OUTS = (OQ > OK ? OQ : OK) * uint(M);
    constexpr uint DPL = uint(HD) / 32u;

    threadgroup float outs[OUTS];

    uint kind, h;
    if (tg < uint(QH)) { kind = 0u; h = tg; }
    else if (tg < uint(QH + KH)) { kind = 1u; h = tg - uint(QH); }
    else if (tg < uint(QH + 2 * KH)) { kind = 2u; h = tg - uint(QH + KH); }
    else { kind = 3u; h = tg - uint(QH + 2 * KH); }

    const device T16* xsrc = (kind == 1u) ? xk : ((kind == 2u) ? xv : xq);
    const uint nblocks = (kind == 0u) ? (uint(HD + RD) / 2u)
                       : ((kind == 3u) ? (uint(GROWS) / 2u) : (uint(HD) / 2u));

    for (uint blk = sg; blk < nblocks; blk += NSG) {
        uint m0 = 0u, slot = 0u;
#if AFFINE
        const device uchar* mat = reinterpret_cast<const device uchar*>(wq);
        uint bits = 16u, gsize = 64u;
        const device T16* scl = sb;
        const device T16* bia = sb;
        if (kind == 0u) {
            if (blk < uint(HD) / 2u) {
                mat = reinterpret_cast<const device uchar*>(wq);
                bits = uint(QB); gsize = uint(QG);
                scl = sb + size_t(QSO);
                bia = scl + size_t(QH * HD) * (uint(D) / uint(QG));
                m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
            } else {
                const uint rblk = blk - uint(HD) / 2u;
                mat = reinterpret_cast<const device uchar*>(wr);
                bits = uint(RB); gsize = uint(RG);
                scl = sb + size_t(RSO);
                bia = scl + size_t(QH * RD) * (uint(D) / uint(RG));
                m0 = h * uint(RD) + 2u * rblk; slot = uint(HD) + 2u * rblk;
            }
        } else if (kind == 1u) {
            mat = reinterpret_cast<const device uchar*>(wk);
            bits = uint(KB); gsize = uint(KG);
            scl = sb + size_t(KSO);
            bia = scl + size_t(KN) * (uint(D) / uint(KG));
            m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else if (kind == 2u) {
            mat = reinterpret_cast<const device uchar*>(wv);
            bits = uint(VB); gsize = uint(VG);
            scl = sb + size_t(VSO);
            bia = scl + size_t(KN) * (uint(D) / uint(VG));
            m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else {
            mat = reinterpret_cast<const device uchar*>(wg);
            bits = uint(GB); gsize = uint(GG);
            scl = sb + size_t(GSO);
            bia = scl + size_t(GN) * (uint(D) / uint(GG));
            m0 = h * uint(GROWS) + 2u * blk; slot = 0u;
        }
        if (bits != 16u) {
            const device uint32_t* cw = reinterpret_cast<const device uint32_t*>(mat);
            const uint wpr = uint(D) * bits / 32u;
            const uint gpr = uint(D) / gsize;
            for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
                float acc0[RCH];
                float acc1[RCH];
                for (uint r = 0u; r < uint(RCH); ++r) {
                    acc0[r] = 0.0f;
                    acc1[r] = 0.0f;
                }
                for (uint blk256 = 0u; blk256 < uint(D) / 256u; ++blk256) {
                    const uint col = blk256 * 256u + lane * 8u;
                    const uint gidx = col / gsize;
                    const float sc0 = static_cast<float>(scl[size_t(m0) * gpr + gidx]);
                    const float bi0 = static_cast<float>(bia[size_t(m0) * gpr + gidx]);
                    const float sc1 = static_cast<float>(scl[size_t(m0 + 1u) * gpr + gidx]);
                    const float bi1 = static_cast<float>(bia[size_t(m0 + 1u) * gpr + gidx]);
                    float wf0[8], wf1[8];
                    bp_lane_unpack(cw + size_t(m0) * wpr + col * bits / 32u, wf0, bits);
                    bp_lane_unpack(cw + size_t(m0 + 1u) * wpr + col * bits / 32u, wf1, bits);
                    for (uint r = 0u; r < uint(RCH); ++r) {
                        const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                        float xv8[8];
                        bp_load4(xsrc + size_t(row) * uint(D) + col, xv8);
                        bp_load4(xsrc + size_t(row) * uint(D) + col + 4u, xv8 + 4u);
                        float xt[8];
                        const float tot = bp_lane_take<T16>(xv8, xt, bits);
                        acc0[r] += bp_lane_term(xt, wf0, sc0, bi0, tot, bits);
                        acc1[r] += bp_lane_term(xt, wf1, sc1, bi1, tot, bits);
                    }
                }
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const float t0 = simd_sum(acc0[r]);
                    const float t1 = simd_sum(acc1[r]);
                    if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                        const uint row = rc + r;
                        const T16 y0 = static_cast<T16>(t0);
                        const T16 y1 = static_cast<T16>(t1);
                        if (kind == 3u) {
                            const size_t gbase = size_t(row) * uint(GN) + m0;
                            gate_out[gbase] = y0;
                            gate_out[gbase + 1u] = y1;
                        } else {
                            const uint stride = (kind == 0u) ? OQ : OK;
                            outs[row * stride + slot] = static_cast<float>(y0);
                            outs[row * stride + slot + 1u] = static_cast<float>(y1);
                        }
                    }
                }
            }
            continue;
        }
        const device T16* w0 = reinterpret_cast<const device T16*>(mat) + size_t(m0) * uint(D);
        const device T16* w1 = w0 + uint(D);
#else
        const device T16* mat;
        if (kind == 0u) {
            if (blk < uint(HD) / 2u) {
                mat = wq; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
            } else {
                const uint rblk = blk - uint(HD) / 2u;
                mat = wr; m0 = h * uint(RD) + 2u * rblk; slot = uint(HD) + 2u * rblk;
            }
        } else if (kind == 1u) {
            mat = wk; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else if (kind == 2u) {
            mat = wv; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else {
            mat = wg; m0 = h * uint(GROWS) + 2u * blk; slot = 0u;
        }
        const device T16* w0 = mat + size_t(m0) * uint(D);
        const device T16* w1 = w0 + uint(D);
#endif
        for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
            float acc0[RCH];
            float acc1[RCH];
            for (uint r = 0u; r < uint(RCH); ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
            for (uint col = 4u * lane; col < uint(D); col += 128u) {
                float wt0[4], wt1[4];
                bp_load4(w0 + col, wt0);
                bp_load4(w1 + col, wt1);
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                    float xv4[4];
                    bp_load4(xsrc + size_t(row) * uint(D) + col, xv4);
                    acc0[r] = metal::fma(wt0[0], xv4[0], acc0[r]);
                    acc0[r] = metal::fma(wt0[1], xv4[1], acc0[r]);
                    acc0[r] = metal::fma(wt0[2], xv4[2], acc0[r]);
                    acc0[r] = metal::fma(wt0[3], xv4[3], acc0[r]);
                    acc1[r] = metal::fma(wt1[0], xv4[0], acc1[r]);
                    acc1[r] = metal::fma(wt1[1], xv4[1], acc1[r]);
                    acc1[r] = metal::fma(wt1[2], xv4[2], acc1[r]);
                    acc1[r] = metal::fma(wt1[3], xv4[3], acc1[r]);
                }
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const float t0 = simd_sum(acc0[r]);
                const float t1 = simd_sum(acc1[r]);
                if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                    const uint row = rc + r;
                    const T16 y0 = static_cast<T16>(t0);
                    const T16 y1 = static_cast<T16>(t1);
                    if (kind == 3u) {
                        const size_t gbase = size_t(row) * uint(GN) + m0;
                        gate_out[gbase] = y0;
                        gate_out[gbase + 1u] = y1;
                    } else {
                        const uint stride = (kind == 0u) ? OQ : OK;
                        outs[row * stride + slot] = static_cast<float>(y0);
                        outs[row * stride + slot + 1u] = static_cast<float>(y1);
                    }
                }
            }
        }
    }

    // Sink row (query units, sg == NSG - 1) and dynamic conv taps (global K/V units, sg < TAPS).
    const bool do_sink = (kind == 0u && sg == NSG - 1u);
    const bool do_tap = ((kind == 1u || kind == 2u) && TAPS > 0 && sg < uint(TAPS));
    if (do_sink || do_tap) {
        const device T16* bm = do_sink
            ? (wsink + size_t(h) * uint(D))
            : ((kind == 1u ? wkt : wvt) + size_t(h * uint(TAPS) + sg) * uint(D));
        for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
            float sacc[RCH];
            for (uint r = 0u; r < uint(RCH); ++r) sacc[r] = 0.0f;
            for (uint col = 4u * lane; col < uint(D); col += 128u) {
                float wt[4];
                bp_load4(bm + col, wt);
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                    float xv4[4];
                    bp_load4(xsrc + size_t(row) * uint(D) + col, xv4);
                    sacc[r] = metal::fma(wt[0], xv4[0], sacc[r]);
                    sacc[r] = metal::fma(wt[1], xv4[1], sacc[r]);
                    sacc[r] = metal::fma(wt[2], xv4[2], sacc[r]);
                    sacc[r] = metal::fma(wt[3], xv4[3], sacc[r]);
                }
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const float tot = simd_sum(sacc[r]);
                if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                    const float y = static_cast<float>(static_cast<T16>(tot));
                    if (do_sink) {
                        outs[(rc + r) * OQ + uint(HD + RD)] = y;
                    } else {
                        outs[(rc + r) * OK + uint(HD) + sg] = y;
                    }
                }
            }
        }
    }

    if (kind == 3u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-batch epilogues: Q/Rel L2 clips + global tau, or K/V isolated 4-tap conv + clip/norm.
    for (uint r = sg; r < uint(M); r += NSG) {
        const uint b = r / uint(W);
        const uint w = r % uint(W);
        float tau = 1.0f;
        if (GLOBAL) {
#if TREE_MODE
            const float place = static_cast<float>(offsets[b] + depths[size_t(b) * uint(W) + w] + 1);
#else
            const float place = static_cast<float>(offsets[b] + int(w) + 1);
#endif
            const float over = place / as_type<float>(uint(LOG_FLOOR));
            const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
            tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
        }
        if (kind == 0u) {
            float val[DPL];
            float part = 0.0f;
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                val[j] = outs[r * OQ + d] * static_cast<float>(q_scale[size_t(h) * uint(HD) + d]);
                const float sq = val[j] * val[j];
                part = sq + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = as_type<float>(uint(QK_CLIP)) / (length + as_type<float>(uint(CLIP_EPS)));
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                T16 y = static_cast<T16>(val[j] * factor);
                if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                q_out[(size_t(r) * uint(QH) + h) * uint(HD) + d] = y;
            }
            if (lane == 0u) {
                float rv[RD];
                float total = 0.0f;
                for (uint j = 0u; j < uint(RD); ++j) {
                    rv[j] = outs[r * OQ + uint(HD) + j] * static_cast<float>(r_scale[size_t(h) * uint(RD) + j]);
                    const float sq = rv[j] * rv[j];
                    total = sq + total;
                }
                const float rlen = metal::precise::sqrt(total);
                const float rratio = as_type<float>(uint(REL_CLIP)) / (rlen + as_type<float>(uint(CLIP_EPS)));
                const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
                for (uint j = 0u; j < uint(RD); ++j) {
                    T16 y = static_cast<T16>(rv[j] * rfactor);
                    if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                    rel_out[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
                }
                sink_out[size_t(r) * uint(QH) + h] = static_cast<T16>(outs[r * OQ + uint(HD + RD)]);
            }
        } else {
            const bool is_k = (kind == 1u);
            const device float* tail = is_k ? k_tail : v_tail;
            const device float* cw = is_k ? k_conv : v_conv;
            const uint cw0 = CONV_CM ? 1u : uint(KN);
            const uint cw1 = CONV_CM ? 4u : 1u;
            device T16* conv_in = is_k ? k_conv_in : v_conv_in;
            device T16* rows_out = is_k ? k_rows : v_rows;
            const float divisor = as_type<float>(uint(DIVISOR));
            float y[DPL];
            for (uint j = 0u; j < DPL; ++j) {
                const uint c = lane * DPL + j;
                const uint ch = h * uint(HD) + c;
                const float xval = outs[r * OK + c];
                conv_in[size_t(r) * uint(KN) + ch] = static_cast<T16>(xval);
                float hh[4];
                for (uint t = 0u; t < 4u; ++t) {
#if TREE_MODE
                    const int idx = hist_idx[(size_t(b) * uint(W) + w) * 4u + (3u - t)];
                    if (idx < 3) {
                        hh[t] = HAS_TAIL ? tail[(size_t(b) * 3u + uint(idx)) * uint(KN) + ch] : 0.0f;
                    } else {
                        hh[t] = outs[(b * uint(W) + uint(idx - 3)) * OK + c];
                    }
#else
                    const uint idx = w + t;
                    if (idx < 3u) {
                        hh[t] = HAS_TAIL ? tail[(size_t(b) * 3u + idx) * uint(KN) + ch] : 0.0f;
                    } else {
                        hh[t] = outs[(b * uint(W) + (idx - 3u)) * OK + c];
                    }
#endif
                }
                float acc = 0.0f;
                if (TAPS > 0) {
                    for (uint lag = 0u; lag < 4u; ++lag) {
                        const float offset = outs[r * OK + uint(HD) + lag];
                        const float coeff = cw[size_t(lag) * cw0 + size_t(ch) * cw1] + offset;
                        const float prod = hh[3u - lag] * coeff;
                        acc = acc + prod;
                    }
                } else {
                    for (uint t = 0u; t < 4u; ++t) {
                        acc += hh[t] * cw[size_t(t) * cw0 + size_t(ch) * cw1];
                    }
                }
                y[j] = static_cast<float>(static_cast<T16>((xval + acc) / divisor));
            }
            if (is_k) {
                float part = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    const float sq = y[j] * y[j];
                    part = sq + part;
                }
                const float length = metal::precise::sqrt(simd_sum(part));
                const float ratio = as_type<float>(uint(QK_CLIP)) / (length + as_type<float>(uint(CLIP_EPS)));
                const float factor = (1.0f < ratio) ? 1.0f : ratio;
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j] * factor);
                }
            } else if (VNORM) {
                float acc = 0.0f;
                for (uint j = 0u; j < DPL; ++j) acc += y[j] * y[j];
                const float inv = metal::precise::rsqrt(
                    simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS))
                );
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j] * inv);
                }
            } else {
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j]);
                }
            }
        }
    }

// END _BATCH_PROJECT_BODY

// MARK: - _BATCH_ATTN_OUTPUT_BODY

    // Single-dispatch fused Stage C across [B, W, K] -> (partial [B, W, N] f32, taps [B, W, N] T):
    // 4 simdgroups (128 threads) per TG, 2 output rows per simdgroup (288 TGs for N=2304),
    // whole-batch chunking B_CHUNK with RCH = B_CHUNK * W <= 16 (single pass over wo for
    // B=1..4, W=4), 0 TG mem, 0 barriers, and per-batch isolated 4-tap attn_sconv + residual add.
    const uint group = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first = group * 8u + sg * 2u;
    if (first >= uint(N)) return;
    const bool has_second = (first + 1u) < uint(N);

    const device T* w0_ptr = wo + size_t(first) * uint(K);
    const device T* w1_ptr = has_second ? (w0_ptr + uint(K)) : w0_ptr;

    constexpr uint RCH = uint(B_CHUNK * W);
    constexpr uint M = uint(B * W);
    const float divisor = as_type<float>(uint(DIVISOR));
    const uint cw0 = CONV_CM ? 1u : uint(N);
    const uint cw1 = CONV_CM ? 4u : 1u;

    float cw_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cw_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane == 0u) {
        for (uint t = 0u; t < 4u; ++t) {
            cw_a[t] = cw[size_t(t) * cw0 + size_t(first) * cw1];
            cw_b[t] = has_second ? cw[size_t(t) * cw0 + size_t(first + 1u) * cw1] : 0.0f;
        }
    }

    for (uint b0 = 0u; b0 < uint(B); b0 += uint(B_CHUNK)) {
        const uint r0 = b0 * uint(W);
        float sum0[RCH];
        float sum1[RCH];
        for (uint r = 0u; r < RCH; ++r) {
            sum0[r] = 0.0f;
            sum1[r] = 0.0f;
        }
        for (uint col = 4u * lane; col < uint(K); col += 128u) {
            float wt0[4];
            float wt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bsl_load4(w0_ptr + col, wt0);
            if (has_second) {
                bsl_load4(w1_ptr + col, wt1);
            }
            for (uint r = 0u; r < RCH; ++r) {
                const uint row = FULL_B ? (r0 + r) : ((r0 + r < M) ? (r0 + r) : (M - 1u));
                float xv[4];
                bsl_load4(hg + size_t(row) * uint(K) + col, xv);
                sum0[r] = metal::fma(wt0[0], xv[0], sum0[r]);
                sum0[r] = metal::fma(wt0[1], xv[1], sum0[r]);
                sum0[r] = metal::fma(wt0[2], xv[2], sum0[r]);
                sum0[r] = metal::fma(wt0[3], xv[3], sum0[r]);
                if (has_second) {
                    sum1[r] = metal::fma(wt1[0], xv[0], sum1[r]);
                    sum1[r] = metal::fma(wt1[1], xv[1], sum1[r]);
                    sum1[r] = metal::fma(wt1[2], xv[2], sum1[r]);
                    sum1[r] = metal::fma(wt1[3], xv[3], sum1[r]);
                }
            }
        }
        for (uint r = 0u; r < RCH; ++r) {
            sum0[r] = simd_sum(sum0[r]);
            sum1[r] = has_second ? simd_sum(sum1[r]) : 0.0f;
        }
        if (lane == 0u) {
            for (uint bo = 0u; bo < uint(B_CHUNK); ++bo) {
                const uint b = b0 + bo;
                if (!FULL_B && b >= uint(B)) break;
#if TREE_MODE
                for (uint w = 0u; w < uint(W); ++w) {
                    const uint r = bo * uint(W) + w;
                    const T attn_t = static_cast<T>(sum0[r]);
                    sum0[r] = static_cast<float>(attn_t);
                    taps[(size_t(b) * uint(W) + w) * uint(N) + first] = attn_t;
                }
                for (uint w = 0u; w < uint(W); ++w) {
                    const size_t hbase = (size_t(b) * uint(W) + w) * 4u;
                    float cacc = 0.0f;
                    for (uint t = 0u; t < 4u; ++t) {
                        const int hidx = hist_idx[hbase + (3u - t)];
                        const float hv = (hidx < 3)
                            ? (HAS_TAIL ? tail[(size_t(b) * 3u + uint(hidx)) * uint(N) + first] : 0.0f)
                            : sum0[bo * uint(W) + uint(hidx - 3)];
                        cacc += hv * cw_a[t];
                    }
                    const float xval = sum0[bo * uint(W) + w];
                    const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                    const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + first;
                    partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                }
                if (has_second) {
                    const uint c1 = first + 1u;
                    for (uint w = 0u; w < uint(W); ++w) {
                        const uint r = bo * uint(W) + w;
                        const T attn_t = static_cast<T>(sum1[r]);
                        sum1[r] = static_cast<float>(attn_t);
                        taps[(size_t(b) * uint(W) + w) * uint(N) + c1] = attn_t;
                    }
                    for (uint w = 0u; w < uint(W); ++w) {
                        const size_t hbase = (size_t(b) * uint(W) + w) * 4u;
                        float cacc = 0.0f;
                        for (uint t = 0u; t < 4u; ++t) {
                            const int hidx = hist_idx[hbase + (3u - t)];
                            const float hv = (hidx < 3)
                                ? (HAS_TAIL ? tail[(size_t(b) * 3u + uint(hidx)) * uint(N) + c1] : 0.0f)
                                : sum1[bo * uint(W) + uint(hidx - 3)];
                            cacc += hv * cw_b[t];
                        }
                        const float xval = sum1[bo * uint(W) + w];
                        const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                        const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + c1;
                        partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                    }
                }
#else
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
                if (HAS_TAIL) {
                    const size_t tb = size_t(b) * 3u * uint(N) + first;
                    h0 = tail[tb];
                    h1 = tail[tb + uint(N)];
                    h2 = tail[tb + 2u * uint(N)];
                }
                for (uint w = 0u; w < uint(W); ++w) {
                    const uint r = bo * uint(W) + w;
                    const T attn_t = static_cast<T>(sum0[r]);
                    const float xval = static_cast<float>(attn_t);
                    const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + first;
                    taps[idx] = attn_t;
                    float cacc = 0.0f;
                    cacc += h0 * cw_a[0];
                    cacc += h1 * cw_a[1];
                    cacc += h2 * cw_a[2];
                    cacc += xval * cw_a[3];
                    const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                    partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                    h0 = h1; h1 = h2; h2 = xval;
                }
                if (has_second) {
                    const uint c1 = first + 1u;
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                    if (HAS_TAIL) {
                        const size_t tb = size_t(b) * 3u * uint(N) + c1;
                        g0 = tail[tb];
                        g1 = tail[tb + uint(N)];
                        g2 = tail[tb + 2u * uint(N)];
                    }
                    for (uint w = 0u; w < uint(W); ++w) {
                        const uint r = bo * uint(W) + w;
                        const T attn_t = static_cast<T>(sum1[r]);
                        const float xval = static_cast<float>(attn_t);
                        const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + c1;
                        taps[idx] = attn_t;
                        float cacc = 0.0f;
                        cacc += g0 * cw_b[0];
                        cacc += g1 * cw_b[1];
                        cacc += g2 * cw_b[2];
                        cacc += xval * cw_b[3];
                        const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                        partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                        g0 = g1; g1 = g2; g2 = xval;
                    }
                }
#endif
            }
        }
    }

// END _BATCH_ATTN_OUTPUT_BODY
