// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of metal_topk_logprobs.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER_COMMON

#include <metal_stdlib>
using namespace metal;

// Bit-level IEEE-754 predicates that cannot be folded away under fast-math.
inline bool mtplx_is_nan(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Total-order key for float32 values:
//   0x00000000u : empty / out-of-bounds / consumed sentinel
//   0x00000001u : NaN (sorts below -inf, above empty sentinel)
//   0x007FFFFFu : -inf
//   0x00800000u..0xFF7FFFFFu : finite floats (-0.0f and +0.0f share 0x80000000u)
//   0xFF800000u : +inf
inline uint mtplx_float_key(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 1u;
    }
    if ((bits << 1) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

inline float mtplx_key_to_float(uint key) {
    if (key <= 1u) {
        return (key == 1u) ? NAN : -INFINITY;
    }
    uint bits = (key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key;
    return as_type<float>(bits);
}

// END _HEADER_COMMON

// MARK: - _STAGE1_SOURCE

    const uint chunk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const uint vocab = meta[0];
    const uint num_chunks = meta[1];
    const float inv_t = params[0];
    const size_t row_base = (size_t)row * (size_t)vocab;
    const uint base_idx = chunk * CHUNK_SIZE + tid;

    float vals[S1_ELEMS];
    uint keys[S1_ELEMS];
    uint local_max_key = 0u;
    uint local_nan = 0u;

    #pragma unroll
    for (uint e = 0u; e < S1_ELEMS; ++e) {
        const uint idx = base_idx + e * S1_TG;
        const bool valid = (idx < vocab);
        const float v = valid ? (float(logits[row_base + idx]) * inv_t) : -INFINITY;
        vals[e] = v;
        const uint k = valid ? mtplx_float_key(v) : 0u;
        keys[e] = k;
        local_max_key = max(local_max_key, k);
        if (valid && mtplx_is_nan(v)) {
            local_nan = 1u;
        }
    }

    const uint sg_max = simd_max(local_max_key);
    const uint sg_nan = simd_or(local_nan);

    threadgroup uint tg_max[S1_SGS];
    threadgroup uint tg_nan[S1_SGS];
    if (lane == 0u) {
        tg_max[sg] = sg_max;
        tg_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cmax_key = tg_max[0];
    uint any_nan = tg_nan[0];
    #pragma unroll
    for (uint s = 1u; s < S1_SGS; ++s) {
        cmax_key = max(cmax_key, tg_max[s]);
        any_nan |= tg_nan[s];
    }

    const size_t out_idx = (size_t)row * (size_t)num_chunks + (size_t)chunk;
    if (any_nan != 0u) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = NAN;
        }
        return;
    }
    if (cmax_key <= 0x007FFFFFu) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = 0.0f;
        }
        return;
    }
    if (cmax_key == 0xFF800000u) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = INFINITY;
        }
        return;
    }

    const float cmax = mtplx_key_to_float(cmax_key);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint e = 0u; e < S1_ELEMS; ++e) {
        if (keys[e] > 0x007FFFFFu) {
            local_sum += precise::exp(vals[e] - cmax);
        }
    }

    const float sg_sum = simd_sum(local_sum);
    threadgroup float tg_sum[S1_SGS];
    if (lane == 0u) {
        tg_sum[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = tg_sum[0];
        #pragma unroll
        for (uint s = 1u; s < S1_SGS; ++s) {
            tot += tg_sum[s];
        }
        chunk_key[out_idx] = cmax_key;
        chunk_sum[out_idx] = tot;
    }

// END _STAGE1_SOURCE

// MARK: - _STAGE2_BODY_PREFIX

    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const uint vocab = meta[0];
    const uint num_chunks = meta[1];
    const uint top_k = meta[2];
    const float inv_t = params[0];

    const size_t c_base = (size_t)row * (size_t)num_chunks;
    const size_t row_base = (size_t)row * (size_t)vocab;
    const size_t out_base = (size_t)row * (size_t)top_k;

    threadgroup uint tg_u32[8];
    threadgroup uint tg_nan_arr[8];
    threadgroup float tg_f32[8];
    threadgroup uint tg_keys[2][8];
    threadgroup uint tg_idxs[2][8];
    threadgroup uint chosen_chunks[64];

    // Phase A1: load chunk keys into registers & reduce global_max_key + any_nan.
    uint reg_ckey[CHUNK_CAP];
    uint local_max_key = 0u;
    uint local_nan = 0u;
    uint my_key = 0u;
    uint my_c = 0xFFFFFFFFu;
    uint my_slot = 0u;

    #pragma unroll
    for (uint j = 0u; j < CHUNK_CAP; ++j) {
        const uint c = j * 256u + tid;
        uint kc = 0u;
        if (c < num_chunks) {
            kc = chunk_key[c_base + c];
            const float sc = chunk_sum[c_base + c];
            if (mtplx_is_nan(sc) || kc == 1u) {
                local_nan = 1u;
            }
            // c increases strictly with j, so strict '>' breaks ties by lowest c.
            if (kc > my_key) {
                my_key = kc;
                my_c = c;
                my_slot = j;
            }
            local_max_key = max(local_max_key, kc);
        }
        reg_ckey[j] = kc;
    }

    const uint sg_max = simd_max(local_max_key);
    const uint sg_nan = simd_or(local_nan);
    if (lane == 0u) {
        tg_u32[sg] = sg_max;
        tg_nan_arr[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint global_max_key = tg_u32[0];
    uint any_nan = tg_nan_arr[0];
    #pragma unroll
    for (uint s = 1u; s < 8u; ++s) {
        global_max_key = max(global_max_key, tg_u32[s]);
        any_nan |= tg_nan_arr[s];
    }

    // Phase A2: exact global logsumexp = global_max + log_total_sum.
    // Keeping global_max and log_total_sum separate avoids catastrophic
    // cancellation in (val - global_max) - log_total_sum at extreme ranges.
    const float global_max = mtplx_key_to_float(global_max_key);
    float log_total_sum = 0.0f;
    if (any_nan == 0u && global_max_key > 0x007FFFFFu && global_max_key < 0xFF800000u) {
        float local_sum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < CHUNK_CAP; ++j) {
            const uint c = j * 256u + tid;
            const uint kc = reg_ckey[j];
            if (kc > 0x007FFFFFu) {
                const float sc = chunk_sum[c_base + c];
                if (sc > 0.0f) {
                    local_sum += sc * precise::exp(mtplx_key_to_float(kc) - global_max);
                }
            }
        }
        const float sg_sum = simd_sum(local_sum);
        if (lane == 0u) {
            tg_f32[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_sum = ((tg_f32[0] + tg_f32[1]) + (tg_f32[2] + tg_f32[3]))
                              + ((tg_f32[4] + tg_f32[5]) + (tg_f32[6] + tg_f32[7]));
        log_total_sum = precise::log(total_sum);
    }

    // Phase B: select the M = min(top_k, num_chunks) highest-max chunks.
    // Double-buffered tg_keys[r & 1] / tg_idxs[r & 1] with a barrier every round
    // guarantees all 8 simdgroups finish reading slot (r - 1) & 1 before slot r & 1
    // is reused two rounds later.
    const uint num_chosen = min(top_k, num_chunks);
    if (num_chunks <= top_k) {
        if (tid < num_chunks) {
            chosen_chunks[tid] = tid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint r = 0u; r < num_chosen; ++r) {
            const uint buf = r & 1u;
            const uint sg_k = simd_max(my_key);
            const uint sg_c = simd_min(my_key == sg_k ? my_c : 0xFFFFFFFFu);
            if (lane == 0u) {
                tg_keys[buf][sg] = sg_k;
                tg_idxs[buf][sg] = sg_c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint win_key = tg_keys[buf][0];
            uint win_c = tg_idxs[buf][0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                const uint ks = tg_keys[buf][s];
                const uint cs = tg_idxs[buf][s];
                if (ks > win_key || (ks == win_key && cs < win_c)) {
                    win_key = ks;
                    win_c = cs;
                }
            }
            if (tid == 0u) {
                chosen_chunks[r] = win_c;
            }
            if (r + 1u < num_chosen && my_key != 0u && my_c == win_c) {
                uint next_k = 0u;
                uint next_c = 0xFFFFFFFFu;
                uint next_s = 0u;
                #pragma unroll
                for (uint j = 0u; j < CHUNK_CAP; ++j) {
                    if (j == my_slot) {
                        reg_ckey[j] = 0u;
                    }
                    const uint kj = reg_ckey[j];
                    if (kj > next_k) {
                        next_k = kj;
                        next_c = j * 256u + tid;
                        next_s = j;
                    }
                }
                my_key = next_k;
                my_c = next_c;
                my_slot = next_s;
            }
        }
        // Ensure tid==0's writes to chosen_chunks and all reads of tg_keys/tg_idxs
        // complete before Phase C reads chosen_chunks and reuses tg_keys/tg_idxs.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase C: scan only the num_chosen winning chunks directly from logits.
    const uint total_cands = num_chosen * CHUNK_SIZE;
    uint reg_ekey[ELEM_CAP];
    my_key = 0u;
    uint my_tok = 0xFFFFFFFFu;
    my_slot = 0u;

    #pragma unroll
    for (uint j = 0u; j < ELEM_CAP; ++j) {
        const uint flat = j * 256u + tid;
        uint ke = 0u;
        if (flat < total_cands) {
            const uint tok = (chosen_chunks[flat >> CHUNK_SHIFT] << CHUNK_SHIFT) | (flat & CHUNK_MASK);
            if (tok < vocab) {
                const float v = float(logits[row_base + tok]) * inv_t;
                ke = mtplx_float_key(v);
                if (ke > my_key || (ke == my_key && tok < my_tok)) {
                    my_key = ke;
                    my_tok = tok;
                    my_slot = j;
                }
            }
        }
        reg_ekey[j] = ke;
    }

// END _STAGE2_BODY_PREFIX

// MARK: - _STAGE2_LOGPROBS_SUFFIX

    for (uint r = 0u; r < top_k; ++r) {
        const uint buf = r & 1u;
        const uint sg_k = simd_max(my_key);
        const uint sg_t = simd_min(my_key == sg_k ? my_tok : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_keys[buf][sg] = sg_k;
            tg_idxs[buf][sg] = sg_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_key = tg_keys[buf][0];
        uint win_tok = tg_idxs[buf][0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            const uint ks = tg_keys[buf][s];
            const uint ts = tg_idxs[buf][s];
            if (ks > win_key || (ks == win_key && ts < win_tok)) {
                win_key = ks;
                win_tok = ts;
            }
        }

        if (tid == 0u) {
            const float win_val = mtplx_key_to_float(win_key);
            float lp;
            if (any_nan != 0u || global_max_key <= 0x007FFFFFu) {
                lp = NAN;
            } else if (global_max_key == 0xFF800000u) {
                lp = (win_key == 0xFF800000u) ? NAN : -INFINITY;
            } else if (win_key <= 0x007FFFFFu) {
                lp = (win_key == 1u) ? NAN : -INFINITY;
            } else {
                lp = (win_val - global_max) - log_total_sum;
            }
            top_ids[out_base + r] = int(win_tok);
            top_logprobs[out_base + r] = lp;
            top_logits[out_base + r] = win_val;
        }

        if (r + 1u < top_k && my_key != 0u && my_tok == win_tok) {
            uint next_k = 0u;
            uint next_t = 0xFFFFFFFFu;
            uint next_s = 0u;
            #pragma unroll
            for (uint j = 0u; j < ELEM_CAP; ++j) {
                if (j == my_slot) {
                    reg_ekey[j] = 0u;
                }
                const uint kj = reg_ekey[j];
                if (kj != 0u) {
                    const uint flat = j * 256u + tid;
                    const uint tok = (chosen_chunks[flat >> CHUNK_SHIFT] << CHUNK_SHIFT) | (flat & CHUNK_MASK);
                    if (kj > next_k || (kj == next_k && tok < next_t)) {
                        next_k = kj;
                        next_t = tok;
                        next_s = j;
                    }
                }
            }
            my_key = next_k;
            my_tok = next_t;
            my_slot = next_s;
        }
    }

// END _STAGE2_LOGPROBS_SUFFIX

// MARK: - _STAGE2_PROBS_SUFFIX

    threadgroup int tg_top_ids[64];
    threadgroup float tg_top_lp[64];
    threadgroup float tg_probs[64];

    for (uint r = 0u; r < top_k; ++r) {
        const uint buf = r & 1u;
        const uint sg_k = simd_max(my_key);
        const uint sg_t = simd_min(my_key == sg_k ? my_tok : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_keys[buf][sg] = sg_k;
            tg_idxs[buf][sg] = sg_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_key = tg_keys[buf][0];
        uint win_tok = tg_idxs[buf][0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            const uint ks = tg_keys[buf][s];
            const uint ts = tg_idxs[buf][s];
            if (ks > win_key || (ks == win_key && ts < win_tok)) {
                win_key = ks;
                win_tok = ts;
            }
        }

        if (tid == 0u) {
            const float win_val = mtplx_key_to_float(win_key);
            float lp;
            if (any_nan != 0u || global_max_key <= 0x007FFFFFu) {
                lp = NAN;
            } else if (global_max_key == 0xFF800000u) {
                lp = (win_key == 0xFF800000u) ? NAN : -INFINITY;
            } else if (win_key <= 0x007FFFFFu) {
                lp = (win_key == 1u) ? NAN : -INFINITY;
            } else {
                lp = (win_val - global_max) - log_total_sum;
            }
            tg_top_ids[r] = int(win_tok);
            tg_top_lp[r] = lp;
        }

        if (r + 1u < top_k && my_key != 0u && my_tok == win_tok) {
            uint next_k = 0u;
            uint next_t = 0xFFFFFFFFu;
            uint next_s = 0u;
            #pragma unroll
            for (uint j = 0u; j < ELEM_CAP; ++j) {
                if (j == my_slot) {
                    reg_ekey[j] = 0u;
                }
                const uint kj = reg_ekey[j];
                if (kj != 0u) {
                    const uint flat = j * 256u + tid;
                    const uint tok = (chosen_chunks[flat >> CHUNK_SHIFT] << CHUNK_SHIFT) | (flat & CHUNK_MASK);
                    if (kj > next_k || (kj == next_k && tok < next_t)) {
                        next_k = kj;
                        next_t = tok;
                        next_s = j;
                    }
                }
            }
            my_key = next_k;
            my_tok = next_t;
            my_slot = next_s;
        }
    }

    if (tid == 0u) {
        const float p_top_p = params[1];
        const float p_min_p = params[2];
        const bool is_greedy = (params[3] != 0.0f);
        const bool use_top_p = (p_top_p > 0.0f && p_top_p < 1.0f);
        const bool use_min_p = (p_min_p > 0.0f);

        if (is_greedy) {
            if (any_nan != 0u) {
                for (uint r = 0u; r < top_k; ++r) {
                    tg_probs[r] = NAN;
                }
            } else {
                tg_probs[0] = 1.0f;
                for (uint r = 1u; r < top_k; ++r) {
                    tg_probs[r] = 0.0f;
                }
            }
        } else if (any_nan != 0u || global_max_key <= 0x007FFFFFu || global_max_key == 0xFF800000u) {
            for (uint r = 0u; r < top_k; ++r) {
                tg_probs[r] = NAN;
            }
        } else {
            // Exact full-vocabulary nucleus (top_p) filter over the top-k support.
            float cum = 0.0f;
            float total = 0.0f;
            for (uint r = 0u; r < top_k; ++r) {
                const float p_raw = precise::exp(tg_top_lp[r]);
                const float p = (use_top_p && !(cum < p_top_p)) ? 0.0f : p_raw;
                cum += p_raw;
                tg_probs[r] = p;
                total += p;
            }

            if (total > 0.0f && !mtplx_is_nan(total)) {
                const float inv_total = 1.0f / total;
                for (uint r = 0u; r < top_k; ++r) {
                    tg_probs[r] *= inv_total;
                }
            } else {
                // Fallback matching mtplx.sampling.apply_top_p_top_k when mass underflows.
                tg_probs[0] = 1.0f;
                for (uint r = 1u; r < top_k; ++r) {
                    tg_probs[r] = 0.0f;
                }
            }

            // min_p filter applied after top-k / top-p (matches mtplx.sampling.min_p_filter).
            if (use_min_p) {
                const float thresh = p_min_p * tg_probs[0];
                float total2 = 0.0f;
                for (uint r = 0u; r < top_k; ++r) {
                    if (!(tg_probs[r] >= thresh)) {
                        tg_probs[r] = 0.0f;
                    }
                    total2 += tg_probs[r];
                }
                if (total2 > 0.0f && !mtplx_is_nan(total2)) {
                    const float inv_total2 = 1.0f / total2;
                    for (uint r = 0u; r < top_k; ++r) {
                        tg_probs[r] *= inv_total2;
                    }
                } else {
                    tg_probs[0] = 1.0f;
                    for (uint r = 1u; r < top_k; ++r) {
                        tg_probs[r] = 0.0f;
                    }
                }
            }
        }

        for (uint r = 0u; r < top_k; ++r) {
            top_ids[out_base + r] = tg_top_ids[r];
            top_probs[out_base + r] = tg_probs[r];
        }
    }

// END _STAGE2_PROBS_SUFFIX
