// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of fast_sampling.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _V3_PHILOX_HEADER

#include <metal_stdlib>
using namespace metal;

inline uint4 mtplx_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(M0, ctr.x);
        uint lo0 = M0 * ctr.x;
        uint hi1 = mulhi(M1, ctr.z);
        uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline float mtplx_u32_to_uniform_f32(uint r0) {
    return float(r0 >> 8u) * (1.0f / 16777216.0f);
}

// END _V3_PHILOX_HEADER

// MARK: - _v3_philox_u32x4_kernel.source

        const uint i = thread_position_in_grid.x;
        const uint n = count_arr[0];
        if (i >= n) return;
        const ulong s = seeds[i];
        const ulong p = positions[i];
        const uint d = draws[i];
        const uint sub = substreams[i];
        const uint4 r = mtplx_philox4x32_10(
            uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
            uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
        );
        const size_t base = (size_t)i * 4u;
        out[base + 0u] = r.x;
        out[base + 1u] = r.y;
        out[base + 2u] = r.z;
        out[base + 3u] = r.w;
        
// END _v3_philox_u32x4_kernel.source

// MARK: - _v3_row_argmax_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_val[256];
        threadgroup uint s_idx[256];
        threadgroup uint s_bad[256];

        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        uint lbad = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isnan(x) || (isinf(x) && x > 0.0f)) {
                lbad = 1u;
            } else if (isfinite(x)) {
                if (li == 0xFFFFFFFFu || x > lv || (x == lv && j < li)) {
                    lv = x;
                    li = j;
                }
            }
        }
        s_val[tid] = lv;
        s_idx[tid] = li;
        s_bad[tid] = lbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const uint oi = s_idx[tid + stride];
                const uint ob = s_bad[tid + stride];
                s_bad[tid] |= ob;
                if (oi != 0xFFFFFFFFu) {
                    const uint ci = s_idx[tid];
                    const float cv = s_val[tid];
                    if (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci)) {
                        s_val[tid] = ov;
                        s_idx[tid] = oi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            if (s_bad[0] != 0u || s_idx[0] == 0xFFFFFFFFu) {
                status[row] = 1u;
                best_id[row] = -1;
                best_val[row] = NAN;
            } else {
                status[row] = 0u;
                best_id[row] = int(s_idx[0]);
                best_val[row] = s_val[0];
            }
        }
        
// END _v3_row_argmax_kernel.source

// MARK: - _v3_row_softmax_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const float scale = inv_temp[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_buf[256];
        threadgroup uint s_bad[256];

        float lmax = -INFINITY;
        uint lbad = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isnan(x) || (isinf(x) && x > 0.0f)) {
                lbad = 1u;
            } else if (isfinite(x)) {
                lmax = max(lmax, x);
            }
        }
        s_buf[tid] = lmax;
        s_bad[tid] = lbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] = max(s_buf[tid], s_buf[tid + stride]);
                s_bad[tid] |= s_bad[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float rmax = s_buf[0];
        const uint rbad = s_bad[0];
        // Slot 0 takes a sum next: no thread may still be about to read the maximum there.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rbad != 0u || !isfinite(rmax)) {
            for (uint j = tid; j < vocab; j += 256u) {
                probs[base + j] = 0.0f;
            }
            if (tid == 0u) {
                row_max_out[row] = NAN;
                row_lse_out[row] = NAN;
                status[row] = 1u;
            }
            return;
        }

        float lsum = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            if (isfinite(x)) {
                lsum += exp((x - rmax) * scale);
            }
        }
        s_buf[tid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float rsum = s_buf[0];
        if (!(rsum > 0.0f) || !isfinite(rsum)) {
            for (uint j = tid; j < vocab; j += 256u) {
                probs[base + j] = 0.0f;
            }
            if (tid == 0u) {
                row_max_out[row] = rmax;
                row_lse_out[row] = NAN;
                status[row] = 1u;
            }
            return;
        }

        const float inv_sum = 1.0f / rsum;
        for (uint j = tid; j < vocab; j += 256u) {
            const float x = logits[base + j];
            probs[base + j] = isfinite(x) ? (exp((x - rmax) * scale) * inv_sum) : 0.0f;
        }
        if (tid == 0u) {
            row_max_out[row] = rmax;
            row_lse_out[row] = rmax * scale + log(rsum);
            status[row] = 0u;
        }
        
// END _v3_row_softmax_kernel.source

// MARK: - _v3_row_min_p_renorm_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const float min_p = min_p_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_buf[256];
        threadgroup uint s_cnt[256];

        float lmax = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            lmax = max(lmax, probs[base + j]);
        }
        s_buf[tid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] = max(s_buf[tid], s_buf[tid + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float pmax = s_buf[0];
        // Slot 0 takes a sum next: no thread may still be about to read the maximum there.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float thresh = min_p * pmax;

        float lsum = 0.0f;
        uint lcnt = 0u;
        for (uint j = tid; j < vocab; j += 256u) {
            const float p = probs[base + j];
            const bool keep = (p > 0.0f) && (min_p <= 0.0f || p >= thresh);
            if (keep) {
                lsum += p;
                lcnt += 1u;
            }
        }
        s_buf[tid] = lsum;
        s_cnt[tid] = lcnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float rsum = s_buf[0];
        const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float p = probs[base + j];
            const bool keep = (p > 0.0f) && (min_p <= 0.0f || p >= thresh);
            out_probs[base + j] = keep ? (p * inv_sum) : 0.0f;
        }
        if (tid == 0u) {
            support_size[row] = s_cnt[0];
        }
        
// END _v3_row_min_p_renorm_kernel.source

// MARK: - _v3_row_filter_renorm_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = params_u32[0];
        const uint top_k = params_u32[1];
        const float top_p = params_f32[0];
        const float min_p = params_f32[1];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup float s_buf[256];
        threadgroup uint s_cnt[256];

        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        const float p_max = probs[base + order[base + 0u]];

        float running_cum = 0.0f;
        float local_sum = 0.0f;
        uint local_cnt = 0u;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint rank = chunk + tid;
            const uint tok = (rank < vocab) ? order[base + rank] : 0u;
            const float p = (rank < vocab) ? probs[base + tok] : 0.0f;

            const float lane_scan = simd_prefix_inclusive_sum(p);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint w = 0u; w < 8u; ++w) {
                    s_woff[w] = acc;
                    acc += s_warp[w];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cum_before = running_cum + (lane_scan + s_woff[simd_id] - p);
            bool keep = false;
            if (rank < vocab && p > 0.0f) {
                const bool ok_k = (top_k == 0u) || (rank < top_k);
                const bool ok_p = (top_p >= 1.0f) || (rank == 0u) || (cum_before < top_p);
                const bool ok_m = (min_p <= 0.0f) || (rank == 0u) || (p >= min_p * p_max);
                keep = ok_k && ok_p && ok_m;
            }
            if (rank < vocab) {
                out_probs[base + tok] = keep ? p : 0.0f;
            }
            if (keep) {
                local_sum += p;
                local_cnt += 1u;
            }
            running_cum += s_chunk_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        s_buf[tid] = local_sum;
        s_cnt[tid] = local_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_device);
        const float rsum = s_buf[0];
        const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            out_probs[base + j] *= inv_sum;
        }
        if (tid == 0u) {
            support_size[row] = s_cnt[0];
        }
        
// END _v3_row_filter_renorm_kernel.source

// MARK: - _v3_row_categorical_sample_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_u;
        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup uint s_hit[256];
        threadgroup int s_nz[256];
        threadgroup uint s_found;

        if (tid == 0u) {
            const ulong s = seeds[row];
            const ulong p = positions[row];
            const uint d = draws[row];
            const uint sub = substreams[row];
            const uint4 r = mtplx_philox4x32_10(
                uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
                uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
            );
            s_u = mtplx_u32_to_uniform_f32(r.x);
            s_found = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float u = s_u;
        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        float running = 0.0f;
        int last_nz = -1;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint col = chunk + tid;
            const float p = (col < vocab) ? probs[base + col] : 0.0f;
            if (col < vocab && p > 0.0f) {
                last_nz = int(col);
            }

            const float lane_scan = simd_prefix_inclusive_sum(p);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint w = 0u; w < 8u; ++w) {
                    s_woff[w] = acc;
                    acc += s_warp[w];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cdf = running + lane_scan + s_woff[simd_id];
            const bool hit = (col < vocab) && (p > 0.0f) && (cdf > u);
            s_hit[tid] = hit ? col : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_hit[tid] = min(s_hit[tid], s_hit[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u && s_hit[0] != 0xFFFFFFFFu) {
                s_found = s_hit[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_found != 0xFFFFFFFFu) {
                break;
            }
            running += s_chunk_sum;
        }

        if (s_found == 0xFFFFFFFFu) {
            s_nz[tid] = last_nz;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_nz[tid] = max(s_nz[tid], s_nz[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                out_token[row] = (s_nz[0] >= 0) ? s_nz[0] : 0;
                out_u[row] = u;
            }
        } else if (tid == 0u) {
            out_token[row] = int(s_found);
            out_u[row] = u;
        }
        
// END _v3_row_categorical_sample_kernel.source

// MARK: - _v3_row_residual_sample_kernel.source

        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint vocab = vocab_arr[0];
        const size_t base = (size_t)row * vocab;

        threadgroup float s_u;
        threadgroup float s_buf[256];
        threadgroup float s_warp[8];
        threadgroup float s_woff[8];
        threadgroup float s_chunk_sum;
        threadgroup uint s_hit[256];
        threadgroup int s_nz[256];
        threadgroup uint s_found;

        if (tid == 0u) {
            const ulong s = seeds[row];
            const ulong p = positions[row];
            const uint d = draws[row];
            const uint sub = substreams[row];
            const uint4 r = mtplx_philox4x32_10(
                uint4(uint(p & 0xFFFFFFFFull), uint(p >> 32), d, sub),
                uint2(uint(s & 0xFFFFFFFFull), uint(s >> 32))
            );
            s_u = mtplx_u32_to_uniform_f32(r.x);
            s_found = 0xFFFFFFFFu;
        }

        // Pass 1: exact full-support residual mass Z = sum_v max(0, p_target[v] - p_draft[v]).
        float lsum = 0.0f;
        for (uint j = tid; j < vocab; j += 256u) {
            const float diff = p_target[base + j] - p_draft[base + j];
            if (diff > 0.0f) {
                lsum += diff;
            }
        }
        s_buf[tid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_buf[tid] += s_buf[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float z = s_buf[0];
        const bool use_residual = (z > 0.0f) && isfinite(z);
        const float target_mass = use_residual ? (s_u * z) : s_u;

        const uint simd_id = tid >> 5u;
        const uint lane_id = tid & 31u;
        float running = 0.0f;
        int last_nz = -1;

        for (uint chunk = 0u; chunk < vocab; chunk += 256u) {
            const uint col = chunk + tid;
            float w = 0.0f;
            if (col < vocab) {
                if (use_residual) {
                    const float diff = p_target[base + col] - p_draft[base + col];
                    w = (diff > 0.0f) ? diff : 0.0f;
                } else {
                    w = p_target[base + col];
                }
                if (w > 0.0f) {
                    last_nz = int(col);
                }
            }

            const float lane_scan = simd_prefix_inclusive_sum(w);
            if (lane_id == 31u) {
                s_warp[simd_id] = lane_scan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float acc = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    s_woff[k] = acc;
                    acc += s_warp[k];
                }
                s_chunk_sum = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float cdf = running + lane_scan + s_woff[simd_id];
            const bool hit = (col < vocab) && (w > 0.0f) && (cdf > target_mass);
            s_hit[tid] = hit ? col : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_hit[tid] = min(s_hit[tid], s_hit[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u && s_hit[0] != 0xFFFFFFFFu) {
                s_found = s_hit[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_found != 0xFFFFFFFFu) {
                break;
            }
            running += s_chunk_sum;
        }

        if (s_found == 0xFFFFFFFFu) {
            s_nz[tid] = last_nz;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_nz[tid] = max(s_nz[tid], s_nz[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                out_token[row] = (s_nz[0] >= 0) ? s_nz[0] : 0;
                out_z[row] = z;
            }
        } else if (tid == 0u) {
            out_token[row] = int(s_found);
            out_z[row] = z;
        }
        
// END _v3_row_residual_sample_kernel.source
