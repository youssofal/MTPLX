// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_draft_program.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ARGMAX_IDS_SOURCE

    const uint tid = thread_position_in_threadgroup.x;
    float best_val = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    bool has_val = false;
    for (uint i = tid; i < N_ROWS; i += 256u) {
        const float v = (float)logits[i];
        const uint id = (uint)ids[i];
        if (!isnan(v)) {
            if (!has_val || v > best_val || (v == best_val && id < best_id)) {
                best_val = v;
                best_id = id;
                has_val = true;
            }
        } else if (!has_val && id < best_id) {
            best_id = id;
        }
    }
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const float ov = simd_shuffle_down(best_val, offset);
        const uint oid = simd_shuffle_down(best_id, offset);
        const uint ohas = simd_shuffle_down(has_val ? 1u : 0u, offset);
        if (ohas != 0u) {
            if (!has_val || ov > best_val || (ov == best_val && oid < best_id)) {
                best_val = ov;
                best_id = oid;
                has_val = true;
            }
        } else if (!has_val && oid < best_id) {
            best_id = oid;
        }
    }
    threadgroup float sg_val[8];
    threadgroup uint sg_id[8];
    threadgroup uint sg_has[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    if (lane == 0u) {
        sg_val[sg] = best_val;
        sg_id[sg] = best_id;
        sg_has[sg] = has_val ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_val[0];
        uint bid = sg_id[0];
        uint bhas = sg_has[0];
        for (uint s = 1u; s < 8u; ++s) {
            const float ov = sg_val[s];
            const uint oid = sg_id[s];
            const uint ohas = sg_has[s];
            if (ohas != 0u) {
                if (bhas == 0u || ov > bv || (ov == bv && oid < bid)) {
                    bv = ov;
                    bid = oid;
                    bhas = 1u;
                }
            } else if (bhas == 0u && oid < bid) {
                bid = oid;
            }
        }
        token[0] = (int)bid;
    }

// END _ARGMAX_IDS_SOURCE
