// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of round_program.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ATTEND

    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32, lane = tid % 32;
    const uint QV = G * R;
    const uint NHIST = (S + CHUNK - 1) / CHUNK;
    const uint C = NHIST + 1;
    threadgroup float qs[QV * D];
    threadgroup T kt[TK * D];
    threadgroup T vt[TK * D];
    const float scale = metal::rsqrt(float(D));
    for (uint i = tid; i < QV * D; i += 256) {
        uint qv = i / D, d = i % D;
        qs[i] = float(q[((h * G + qv / R) * R + qv % R) * D + d]) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = meta[0], newest = meta[1];
    const bool own = c == NHIST;
    const uint start = own ? 0 : c * CHUNK;
    // a bank's rows past the count are not history: a chunk wholly past it reads nothing
    const uint end = own ? R : metal::min(metal::min(start + CHUNK, (uint)S), RING ? (uint)S : metal::max(count, start));
    float m[QPS], l[QPS], acc[QPS][D / 32];
    for (uint a = 0; a < QPS; ++a) {
        m[a] = -INFINITY; l[a] = 0.0f;
        for (uint e = 0; e < D / 32; ++e) acc[a][e] = 0.0f;
    }
    for (uint base = start; base < end; base += TK) {
        uint n = metal::min((uint)TK, end - base);
        for (uint i = tid; i < n * D; i += 256) {
            uint j = base + i / D, d = i % D;
            kt[i] = own ? ok[(h * R + j) * D + d] : hk[(h * S + j) * D + d];
            vt[i] = own ? ov[(h * R + j) * D + d] : hv[(h * S + j) * D + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < n; ++t) {
            uint j = base + t;
            bool valid = own || (RING ? (((newest + S - j) % S) < count) : (j < count));
            if (!valid) continue;
            float kd[D / 32], vd[D / 32];
            for (uint e = 0; e < D / 32; ++e) {
                kd[e] = float(kt[t * D + lane * (D / 32) + e]);
                vd[e] = float(vt[t * D + lane * (D / 32) + e]);
            }
            for (uint a = 0; a < QPS; ++a) {
                uint qv = sg * QPS + a;
                float part = 0.0f;
                for (uint e = 0; e < D / 32; ++e) part += qs[qv * D + lane * (D / 32) + e] * kd[e];
                float sc = simd_sum(part);
                float mn = metal::max(m[a], sc);
                float corr = metal::exp(m[a] - mn);
                float p = metal::exp(sc - mn);
                l[a] = l[a] * corr + p;
                for (uint e = 0; e < D / 32; ++e) acc[a][e] = acc[a][e] * corr + p * vd[e];
                m[a] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint a = 0; a < QPS; ++a) {
        uint qv = sg * QPS + a;
        uint pi = (h * C + c) * QV + qv;
        if (lane == 0) { pm[pi] = m[a]; pl[pi] = l[a]; }
        for (uint e = 0; e < D / 32; ++e) pacc[pi * D + lane * (D / 32) + e] = acc[a][e];
    }

// END _ATTEND

// MARK: - _MERGE

    uint qv = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x;
    const uint QV = G * R;
    const uint C = (S + CHUNK - 1) / CHUNK + 1;
    float mx_ = -INFINITY;
    for (uint c = 0; c < C; ++c) mx_ = metal::max(mx_, pm[(h * C + c) * QV + qv]);
    float lsum = 0.0f, o = 0.0f;
    for (uint c = 0; c < C; ++c) {
        uint pi = (h * C + c) * QV + qv;
        float w = metal::exp(pm[pi] - mx_);
        lsum += pl[pi] * w;
        o += pacc[pi * D + d] * w;
    }
    out[((h * G + qv / R) * R + qv % R) * D + d] = static_cast<T>(o / lsum);

// END _MERGE

// MARK: - _ATTEND_LONG_HEADER
#include <metal_simdgroup_matrix>
inline void draft_unpack_8(const device bfloat16_t* /*tag*/, uint4 w, threadgroup float* dst) {
    threadgroup float4* d4 = reinterpret_cast<threadgroup float4*>(dst);
    d4[0] = float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                   as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
    d4[1] = float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                   as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
}
inline void draft_unpack_8(const device half* /*tag*/, uint4 w, threadgroup float* dst) {
    threadgroup float4* d4 = reinterpret_cast<threadgroup float4*>(dst);
    d4[0] = float4(float2(as_type<half2>(w.x)), float2(as_type<half2>(w.y)));
    d4[1] = float4(float2(as_type<half2>(w.z)), float2(as_type<half2>(w.w)));
}

// END _ATTEND_LONG_HEADER

// MARK: - _ATTEND_LONG

    const uint c = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint zg = threadgroup_position_in_grid.z;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr uint NTHREADS = 32u * uint(QB);
    constexpr uint QV = uint(G) * uint(R);
    const uint S = uint(hk_shape[2]);
    const uint NHIST = (S + uint(CHUNK) - 1u) / uint(CHUNK);
    const uint C = NHIST + 1u;
    const uint qb = uint(QB) * zg + sgi;
    const bool block_live = (8u * qb) < QV;

    const uint valid_cnt = metal::min(cnt[0], S);
    const bool own = (c == NHIST);
    const uint start = own ? 0u : c * uint(CHUNK);
    const uint end = own ? uint(R) : metal::min(start + uint(CHUNK), valid_cnt);
    if (!own && start >= end) {
        return;
    }

    threadgroup float ks[8 * 128];
    threadgroup float vs[8 * 128];
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale = as_type<float>(uint(SCALE));

    simdgroup_float8x8 qt[16];
    for (uint s2 = 0u; s2 < uint(QB); ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint qb2 = uint(QB) * zg + s2;
        for (uint i = tid; i < 8u * 128u; i += NTHREADS) {
            const uint qi2 = i >> 7;
            const uint d = i & 127u;
            const uint qv2 = 8u * qb2 + qi2;
            ks[i] = (qv2 < QV)
                ? scale * float(q[((size_t(h) * uint(G) + (qv2 / uint(R))) * uint(R) + (qv2 % uint(R))) * 128u + d])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_load(qt[b], ks + 8u * b, 128, ulong2(0, 0), true);
            }
        }
    }

    simdgroup_float8x8 acc_o[16];
    for (uint b = 0u; b < 16u; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }
    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    constexpr uint PIECES = 256u;
    constexpr uint PER = (PIECES + NTHREADS - 1u) / NTHREADS;
    uint4 pre[PER];

    if (!own) {
        const device T* kg = hk + size_t(h) * size_t(S) * 128u;
        const device T* vg = hv + size_t(h) * size_t(S) * 128u;
        const uint full_end = start + ((end - start) & ~7u);

        for (uint u = 0u; u < PER; ++u) {
            const uint piece = tid + u * NTHREADS;
            pre[u] = uint4(0);
            if (piece < PIECES) {
                const uint is_v = piece >> 7;
                const uint key = (piece >> 4) & 7u;
                const uint part = piece & 15u;
                const uint j = start + key;
                if (j < end) {
                    const device T* src = (is_v ? vg : kg) + size_t(j) * 128u;
                    pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                }
            }
        }

        for (uint t0 = start; t0 < full_end; t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), pre[u], dst);
                }
            }
            const uint next_t0 = t0 + 8u;
            if (next_t0 < full_end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const device T* src = (is_v ? vg : kg) + size_t(next_t0 + key) * 128u;
                        pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                }
            } else if (next_t0 < end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    pre[u] = uint4(0);
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const uint j = next_t0 + key;
                        if (j < end) {
                            const device T* src = (is_v ? vg : kg) + size_t(j) * 128u;
                            pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) {
                continue;
            }
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = tl[kp2 * 8u + qi];
            float e1 = tl[(kp2 + 1u) * 8u + qi];
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = e0;
            pt[qi * 8u + kp2 + 1u] = e1;
            const bool skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 p8;
            simdgroup_load(p8, pt, 8);
            if (skip_scale) {
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            } else {
                simdgroup_float8x8 f8;
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }

        if (full_end < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), pre[u], dst);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, ks + 8u * b, 128);
                    simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
                }
                simdgroup_store(s_t, tl, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint rem = end - full_end;
                float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
                float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
                float tile_max = metal::max(e0, e1);
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
                const float m_new = metal::max(m_run, tile_max);
                const float alpha = (m_run == -INFINITY) ? 0.0f
                                  : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
                e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
                e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
                float part_sum = e0 + e1;
                part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
                part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
                l_run = l_run * alpha + part_sum;
                m_run = m_new;
                pt[qi * 8u + kp2] = e0;
                pt[qi * 8u + kp2 + 1u] = e1;
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 p8, f8;
                simdgroup_load(p8, pt, 8);
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }
    } else {
        for (uint t0 = 0u; t0 < uint(R); t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    const uint j = t0 + key;
                    uint4 w = uint4(0);
                    if (j < uint(R)) {
                        const device T* src = is_v
                            ? (OV_ROWS ? (ov + (size_t(j) * uint(HK) + size_t(h)) * 128u)
                                       : (ov + (size_t(h) * uint(R) + size_t(j)) * 128u))
                            : (ok + (size_t(h) * uint(R) + size_t(j)) * 128u);
                        w = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                    threadgroup float* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    draft_unpack_8(static_cast<const device T*>(nullptr), w, dst);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) {
                continue;
            }
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint rem = metal::min(8u, uint(R) - t0);
            float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
            float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
            part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = e0;
            pt[qi * 8u + kp2 + 1u] = e1;
            fc[qi * 8u + kp2] = alpha;
            fc[qi * 8u + kp2 + 1u] = alpha;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 p8, f8;
            simdgroup_load(p8, pt, 8);
            simdgroup_load(f8, fc, 8);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, vs + 8u * b, 128);
                acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
            }
        }
    }

    if (!block_live) {
        return;
    }
    const size_t row0 = (size_t(h) * size_t(C) + size_t(c)) * size_t(QV) + size_t(8u * qb);
    for (uint b = 0u; b < 16u; ++b) {
        simdgroup_store(acc_o[b], pacc + row0 * 128u + 8u * b, 128);
    }
    if ((lane & 3u) == 0u) {
        pm[row0 + qi] = m_run;
        pl[row0 + qi] = l_run;
    }

// END _ATTEND_LONG

// MARK: - _MERGE_LONG

    const uint qv = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_threadgroup.x;
    constexpr uint QV = uint(G) * uint(R);
    const uint C = uint(pm_shape[1]);
    const uint NHIST = C - 1u;
    const uint valid_cnt = metal::min(cnt[0], NHIST * uint(CHUNK));
    const uint active_hist = (valid_cnt + uint(CHUNK) - 1u) / uint(CHUNK);
    const size_t head_base = size_t(h) * size_t(C) * size_t(QV) + size_t(qv);
    const size_t own_pi = head_base + size_t(NHIST) * size_t(QV);

    float mx_ = pm[own_pi];
    for (uint c = 0u; c < active_hist; ++c) {
        mx_ = metal::max(mx_, pm[head_base + size_t(c) * size_t(QV)]);
    }
    float lsum = 0.0f;
    float o = 0.0f;
    for (uint c = 0u; c < active_hist; ++c) {
        const size_t pi = head_base + size_t(c) * size_t(QV);
        const float mc = pm[pi];
        const float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - mx_);
        lsum = metal::fma(pl[pi], w, lsum);
        o = metal::fma(pacc[pi * 128u + d], w, o);
    }
    {
        const float mc = pm[own_pi];
        const float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - mx_);
        lsum = metal::fma(pl[own_pi], w, lsum);
        o = metal::fma(pacc[own_pi * 128u + d], w, o);
    }
    const T val = static_cast<T>(o / lsum);
    if (OUT_ROWS) {
        out[((size_t(qv % uint(R)) * (uint(HK) * uint(G)) + size_t(h) * uint(G) + size_t(qv / uint(R))) * 128u + d)] = val;
    } else {
        out[((size_t(h) * uint(G) + size_t(qv / uint(R))) * uint(R) + size_t(qv % uint(R))) * 128u + d] = val;
    }

// END _MERGE_LONG

// MARK: - _ATTEND_LONG_BF16_MMA

    const uint c = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint zg = threadgroup_position_in_grid.z;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr uint NTHREADS = 32u * uint(QB);
    constexpr uint QV = uint(G) * uint(R);
    const uint S = uint(hk_shape[2]);
    const uint NHIST = (S + uint(CHUNK) - 1u) / uint(CHUNK);
    const uint C = NHIST + 1u;
    const uint qb = uint(QB) * zg + sgi;
    const bool block_live = (8u * qb) < QV;

    const uint valid_cnt = metal::min(cnt[0], S);
    const bool own = (c == NHIST);
    const uint start = own ? 0u : c * uint(CHUNK);
    const uint end = own ? uint(R) : metal::min(start + uint(CHUNK), valid_cnt);
    if (!own && start >= end) {
        return;
    }

    // Halved TG footprint vs _ATTEND_LONG: 4 KiB for K/V bfloat16 staging (zero unpack!).
    threadgroup bfloat16_t ks[8 * 128];
    threadgroup bfloat16_t vs[8 * 128];
    threadgroup float tile_all[QB][64];
    threadgroup bfloat16_t prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup bfloat16_t* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale = as_type<float>(uint(SCALE));

    simdgroup_bfloat8x8 qt[16];
    for (uint s2 = 0u; s2 < uint(QB); ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint qb2 = uint(QB) * zg + s2;
        for (uint i = tid; i < 8u * 128u; i += NTHREADS) {
            const uint qi2 = i >> 7;
            const uint d = i & 127u;
            const uint qv2 = 8u * qb2 + qi2;
            ks[i] = (qv2 < QV)
                ? bfloat16_t(scale * float(q[((size_t(h) * uint(G) + (qv2 / uint(R))) * uint(R) + (qv2 % uint(R))) * 128u + d]))
                : bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_load(qt[b], ks + 8u * b, 128, ulong2(0, 0), true);
            }
        }
    }

    // Strictly FP32 accumulator policy!
    simdgroup_float8x8 acc_o[16];
    for (uint b = 0u; b < 16u; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }
    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    constexpr uint PIECES = 256u;
    constexpr uint PER = (PIECES + NTHREADS - 1u) / NTHREADS;
    uint4 pre[PER];

    if (!own) {
        const device bfloat16_t* kg = hk + size_t(h) * size_t(S) * 128u;
        const device bfloat16_t* vg = hv + size_t(h) * size_t(S) * 128u;
        const uint full_end = start + ((end - start) & ~7u);

        for (uint u = 0u; u < PER; ++u) {
            const uint piece = tid + u * NTHREADS;
            pre[u] = uint4(0);
            if (piece < PIECES) {
                const uint is_v = piece >> 7;
                const uint key = (piece >> 4) & 7u;
                const uint part = piece & 15u;
                const uint j = start + key;
                if (j < end) {
                    const device bfloat16_t* src = (is_v ? vg : kg) + size_t(j) * 128u;
                    pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                }
            }
        }

        for (uint t0 = start; t0 < full_end; t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = pre[u];
                }
            }
            const uint next_t0 = t0 + 8u;
            if (next_t0 < full_end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const device bfloat16_t* src = (is_v ? vg : kg) + size_t(next_t0 + key) * 128u;
                        pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                }
            } else if (next_t0 < end) {
                for (uint u = 0u; u < PER; ++u) {
                    const uint piece = tid + u * NTHREADS;
                    pre[u] = uint4(0);
                    if (piece < PIECES) {
                        const uint is_v = piece >> 7;
                        const uint key = (piece >> 4) & 7u;
                        const uint part = piece & 15u;
                        const uint j = next_t0 + key;
                        if (j < end) {
                            const device bfloat16_t* src = (is_v ? vg : kg) + size_t(j) * 128u;
                            pre[u] = *reinterpret_cast<const device uint4*>(src + 8u * part);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) continue;

            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = tl[kp2 * 8u + qi];
            float e1 = tl[(kp2 + 1u) * 8u + qi];
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (m_new == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = bfloat16_t(e0);
            pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
            const bool skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_bfloat8x8 p8;
            simdgroup_load(p8, pt, 8);
            if (skip_scale) {
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            } else {
                simdgroup_float8x8 f8;
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }

        if (full_end < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = pre[u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 kb;
                    simdgroup_load(kb, ks + 8u * b, 128);
                    simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
                }
                simdgroup_store(s_t, tl, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint rem = end - full_end;
                float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
                float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
                float tile_max = metal::max(e0, e1);
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
                const float m_new = metal::max(m_run, tile_max);
                const float alpha = (m_run == -INFINITY) ? 0.0f
                                  : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
                e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
                e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
                float part_sum = e0 + e1;
                part_sum += simd_shuffle_xor(part_sum, ushort(1));
                part_sum += simd_shuffle_xor(part_sum, ushort(2));
                l_run = l_run * alpha + part_sum;
                m_run = m_new;
                pt[qi * 8u + kp2] = bfloat16_t(e0);
                pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_bfloat8x8 p8;
                simdgroup_float8x8 f8;
                simdgroup_load(p8, pt, 8);
                simdgroup_load(f8, fc, 8);
                for (uint b = 0u; b < 16u; ++b) {
                    simdgroup_bfloat8x8 vb;
                    simdgroup_load(vb, vs + 8u * b, 128);
                    acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                    acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                    simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
                }
            }
        }
    } else {
        for (uint t0 = 0u; t0 < uint(R); t0 += 8u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < PER; ++u) {
                const uint piece = tid + u * NTHREADS;
                if (piece < PIECES) {
                    const uint is_v = piece >> 7;
                    const uint key = (piece >> 4) & 7u;
                    const uint part = piece & 15u;
                    const uint j = t0 + key;
                    uint4 w = uint4(0);
                    if (j < uint(R)) {
                        const device bfloat16_t* src = is_v
                            ? (OV_ROWS ? (ov + (size_t(j) * uint(HK) + size_t(h)) * 128u)
                                       : (ov + (size_t(h) * uint(R) + size_t(j)) * 128u))
                            : (ok + (size_t(h) * uint(R) + size_t(j)) * 128u);
                        w = *reinterpret_cast<const device uint4*>(src + 8u * part);
                    }
                    threadgroup bfloat16_t* dst = (is_v ? vs : ks) + key * 128u + 8u * part;
                    *reinterpret_cast<threadgroup uint4*>(dst) = w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!block_live) continue;
            simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 kb;
                simdgroup_load(kb, ks + 8u * b, 128);
                simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
            }
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint rem = metal::min(8u, uint(R) - t0);
            float e0 = (kp2 < rem) ? tl[kp2 * 8u + qi] : -INFINITY;
            float e1 = (kp2 + 1u < rem) ? tl[(kp2 + 1u) * 8u + qi] : -INFINITY;
            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_run == m_new) ? 1.0f : metal::fast::exp(m_run - m_new));
            e0 = (e0 == -INFINITY) ? 0.0f : metal::fast::exp(e0 - m_new);
            e1 = (e1 == -INFINITY) ? 0.0f : metal::fast::exp(e1 - m_new);
            float part_sum = e0 + e1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = l_run * alpha + part_sum;
            m_run = m_new;
            pt[qi * 8u + kp2] = bfloat16_t(e0);
            pt[qi * 8u + kp2 + 1u] = bfloat16_t(e1);
            fc[qi * 8u + kp2] = alpha;
            fc[qi * 8u + kp2 + 1u] = alpha;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_bfloat8x8 p8;
            simdgroup_float8x8 f8;
            simdgroup_load(p8, pt, 8);
            simdgroup_load(f8, fc, 8);
            for (uint b = 0u; b < 16u; ++b) {
                simdgroup_bfloat8x8 vb;
                simdgroup_load(vb, vs + 8u * b, 128);
                acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
                acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
                simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
            }
        }
    }

    if (!block_live) return;
    const size_t row0 = (size_t(h) * size_t(C) + size_t(c)) * size_t(QV) + size_t(8u * qb);
    for (uint b = 0u; b < 16u; ++b) {
        simdgroup_store(acc_o[b], pacc + row0 * 128u + 8u * b, 128);
    }
    if ((lane & 3u) == 0u) {
        pm[row0 + qi] = m_run;
        pl[row0 + qi] = l_run;
    }

// END _ATTEND_LONG_BF16_MMA

// MARK: - _TAILS

    uint gid = thread_position_in_grid.x;
    const uint n0 = KEEP * W0, n1 = KEEP * W1, n2 = KEEP * W2, n3 = KEEP * W3;
    if (gid >= n0 + n1 + n2 + n3) return;
    const uint k = kept[0];
    if (gid < n0) { uint r = gid / W0, c = gid % W0, s = r + k;
        o0[gid] = s < KEEP ? t0[s * W0 + c] : p0[(s - KEEP) * W0 + c]; return; }
    gid -= n0;
    if (gid < n1) { uint r = gid / W1, c = gid % W1, s = r + k;
        o1[gid] = s < KEEP ? t1[s * W1 + c] : p1[(s - KEEP) * W1 + c]; return; }
    gid -= n1;
    if (gid < n2) { uint r = gid / W2, c = gid % W2, s = r + k;
        o2[gid] = s < KEEP ? t2[s * W2 + c] : p2[(s - KEEP) * W2 + c]; return; }
    gid -= n2;
    { uint r = gid / W3, c = gid % W3, s = r + k;
        o3[gid] = s < KEEP ? t3[s * W3 + c] : p3[(s - KEEP) * W3 + c]; }

// END _TAILS
