// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of read.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SHARE

// Softmax over a row of up to 128 scores held four to a lane across one simdgroup (slots past the
// row's end hold -inf), with MLX's arithmetic for rows that short: the largest score by comparison
// from -FLT_MAX, then the simdgroup's largest; each slot's weight fast::exp(score - top), added up
// in slot order and summed across the simdgroup; every weight times one reciprocal of that sum.
// The weights replace the scores.
inline void share_four(thread float (&slot)[4]) {
    float top = -FLT_MAX;
    for (uint k = 0; k < 4; ++k) top = slot[k] > top ? slot[k] : top;
    top = simd_max(top);
    float mass = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        slot[k] = metal::fast::exp(slot[k] - top);
        mass = mass + slot[k];
    }
    const float inv = 1.0f / simd_sum(mass);
    for (uint k = 0; k < 4; ++k) slot[k] = slot[k] * inv;
}

// END _SHARE

// MARK: - _READ

    constexpr uint NSG = TPG / 32;
    constexpr uint FULL = D / 1024;
    constexpr uint LEFT = D - FULL * 1024;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    // CTRL: g = (row * NC + ctrl) * CHUNKS + chunk; otherwise g = row.
    const uint chunk = MODE == 2 ? g % CHUNKS : 0;
    const uint ctrl = MODE == 2 ? (g / CHUNKS) % NC : 0;
    const uint r = MODE == 2 ? g / (CHUNKS * NC) : g;
    // The in-kernel read is one query (window and MLP reads); mode 0 also norms NQ sources.
    const uint q_first = 0;
    const uint q_count = MODE == 2 ? 1 : NQ;

    threadgroup float sums[(S > 2 ? S : 2) + 2][32];   // per-source rms partials (+2 for later norms)
    threadgroup float inv[(S > 2 ? S : 2) + 2];
    threadgroup float dots[4 * 5][8];                  // (query, source) x bn8 slice
    threadgroup float prob[4][8];
    threadgroup T16 mixed[MODE == 2 ? 2 * D : 1];        // T16: the stream's 16-bit type
    threadgroup float down_part[2][8][4];

    const bool in_row = t * 4 < D;                     // threads past D/4 hold no columns
    const uint c4 = t * 4;

    float out[3][4];
    if (NOREAD) {
        // Layer 0 has no depth read: RC6 takes x itself (read = x[..., None, :]).
        for (uint i = 0; i < 4; ++i) out[0][i] = in_row ? SOURCE(S - 1, r, c4 + i) : 0.0f;
    } else if (READ_IN) {
        // Global visits on passes 2 and 3: RC6's three-query read, computed by MLX's own products
        // outside this launch; controller ctrl takes source ctrl.
        for (uint i = 0; i < 4; ++i) out[0][i] = in_row ? rin[(size_t(r) * 3 + ctrl) * D + c4 + i] : 0.0f;
    } else {
    // ---- 1. MLX rms_single_row over each source (closed blocks, then the partial): its inverse RMS.
    for (uint s = 0; s < S; ++s) {
        float acc = 0;
        for (uint i = 0; i < 4; ++i) {
            const float xval = in_row ? SOURCE(s, r, c4 + i) : 0.0f;
            acc += xval * xval;
        }
        acc = simd_sum(acc);
        if (lane == 0) sums[s][sg] = acc;
    }
    if (sg == 0) {
        for (uint s = 0; s < S; ++s) {
            if (lane >= NSG) sums[s][lane] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint s = 0; s < S; ++s) {
            const float total = simd_sum(sums[s][lane]);
            if (lane == 0) inv[s] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (MODE == 3) {
        // The keys of a three-query read: mx.fast.rms_norm of each source without a weight
        // (RC6 read_blocks), float32, (W, S, D) as RC6 stacks them.
        if (in_row)
            for (uint s = 0; s < S; ++s)
                for (uint i = 0; i < 4; ++i)
                    o0[(size_t(r) * S + s) * D + c4 + i] = static_cast<OUT0>(1.0f * (SOURCE(s, r, c4 + i) * inv[s]));
        return;
    }

    // ---- 2. One-query gemv (bn8) of each query with each normalized source: q . (x * inv).
    if (sg < 8) {
        for (uint qi = q_first; qi < q_first + q_count; ++qi) {
            for (uint s = 0; s < S; ++s) {
                const float is = inv[s];
                float p = 0.0f;
                for (uint b = 0; b < FULL; ++b) {
                    for (uint co = 0; co < 4; ++co) {
                        const uint c = b * 1024 + sg * 128 + lane * 4 + co;
                        const float key = 1.0f * (SOURCE(s, r, c) * is);
                        p += key * queries[qi * D + c];
                    }
                }
                if (LEFT > 0) {
                    const uint c0_ = FULL * 1024 + sg * 128 + lane * 4;
                    for (uint co = 0; co < 4; ++co) {
                        const uint c = c0_ + co;
                        const float key = (c < D) ? 1.0f * (SOURCE(s, r, c) * is) : 0.0f;
                        const float qv = (c < D) ? queries[qi * D + c] : 0.0f;
                        p += key * qv;
                    }
                }
                for (ushort hop = 16; hop != 0; hop /= 2) p += simd_shuffle_down(p, hop);
                if (lane == 0) dots[(qi - q_first) * S + s][sg] = p;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 3. Scale and softmax over the sources (share_four), one simdgroup per query.
    if (sg < q_count) {
        const uint qn = sg;
        float slot[4];
        for (uint i = 0; i < 4; ++i) {
            const uint s = lane * 4 + i;
            if (s < S) {
                float score = dots[qn * S + s][0];
                for (uint v = 1; v < 8; ++v) score += dots[qn * S + s][v];
                slot[i] = score * as_type<float>(uint(SCALE));
            } else {
                slot[i] = -INFINITY;
            }
        }
        share_four(slot);
        for (uint i = 0; i < 4; ++i) {
            const uint s = lane * 4 + i;
            if (s < S) prob[qn][s] = slot[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 4. gemv_t mix (bn16 sm8 sn4): sources 0..3 in one lane, 4..7 in the next row group,
    // then MLX's three shuffle steps (16, 8, 4) that add the empty row groups.
    for (uint qn = 0; qn < q_count; ++qn) {
        for (uint i = 0; i < 4; ++i) {
            const uint c = c4 + i;
            float v0 = 0.0f, v1 = 0.0f;
            if (in_row) {
                for (uint s = 0; s < S && s < 4; ++s) {
                    const float key = 1.0f * (SOURCE(s, r, c) * inv[s]);
                    v0 += prob[qn][s] * key;
                }
                for (uint s = 4; s < S; ++s) {
                    const float key = 1.0f * (SOURCE(s, r, c) * inv[s]);
                    v1 += prob[qn][s] * key;
                }
            }
            const float w0 = v0 + 0.0f, w1 = v1 + 0.0f;
            const float x0 = w0 + 0.0f, x1 = w1 + 0.0f;
            out[qn][i] = x0 + x1;
        }
    }
    }   // NOREAD

    if (MODE == 1) {
        // The MLP source: the read itself, float32.
        if (in_row)
            for (uint i = 0; i < 4; ++i) o0[size_t(r) * D + c4 + i] = static_cast<OUT0>(out[0][i]);
        return;
    }

    if (MODE == 0) {
        // ---- 5. Input norm(s): MLX rms_single_row with the layer's gain, then the cast to the stream's type.
        for (uint qn = 0; qn < NQ; ++qn) {
            float acc = 0;
            for (uint i = 0; i < 4; ++i) acc += out[qn][i] * out[qn][i];
            acc = simd_sum(acc);
            if (lane == 0) sums[S + (qn & 1)][sg] = acc;
            if (sg == 0 && lane >= NSG) sums[S + (qn & 1)][lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float total = simd_sum(sums[S + (qn & 1)][lane]);
                if (lane == 0) inv[S + (qn & 1)] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float iv = inv[S + (qn & 1)];
            const device T16* gain = qn == 0 ? g0 : (qn == 1 ? g1 : g2);
            if (in_row) {
                for (uint i = 0; i < 4; ++i) {
                    const float w = static_cast<float>(gain[c4 + i]);
                    o0[(size_t(r) * NQ + qn) * D + c4 + i] = static_cast<OUT0>(static_cast<T16>(w * (out[qn][i] * iv)));
                }
            }
        }
        return;
    }

    // ---- MODE 2: one controller (index ctrl) for this row.
    // 5a. Its cross-pass message: RC6's four-query message read of this row (MLX's own products,
    // computed outside this launch), query MSG_BASE + ctrl. MSEP: one (1, 1, 4, D) array a row.
    const device float* mrow = MSEP
        ? (r == 0 ? m0 : r == 1 ? m1 : r == 2 ? m2 : r == 3 ? m3 : r == 4 ? m4 : r == 5 ? m5 : r == 6 ? m6 : m7)
        : m0 + size_t(r) * 4 * D;
    const uint mq = MSG_BASE + ctrl;
    float msg[4];
    for (uint i = 0; i < 4; ++i) msg[i] = in_row ? mrow[size_t(mq) * D + c4 + i] : 0.0f;

    // 5b. The controller's two gain-free norms (MLX rms_single_row), concatenated, cast to the down
    // weights' type (the stream's).
    {
        float ax = 0, am = 0;
        for (uint i = 0; i < 4; ++i) ax += out[0][i] * out[0][i];
        for (uint i = 0; i < 4; ++i) am += msg[i] * msg[i];
        ax = simd_sum(ax);
        am = simd_sum(am);
        if (lane == 0) { sums[S][sg] = ax; sums[S + 1][sg] = am; }
        if (sg == 0 && lane >= NSG) { sums[S][lane] = 0.0f; sums[S + 1][lane] = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float sum_x = simd_sum(sums[S][lane]);
            const float sum_m = simd_sum(sums[S + 1][lane]);
            if (lane == 0) {
                inv[S] = metal::precise::rsqrt(sum_x / float(D) + as_type<float>(uint(EPS)));
                inv[S + 1] = metal::precise::rsqrt(sum_m / float(D) + as_type<float>(uint(EPS)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (in_row) {
            for (uint i = 0; i < 4; ++i) {
                mixed[c4 + i] = static_cast<T16>(1.0f * (out[0][i] * inv[S]));
                mixed[D + c4 + i] = static_cast<T16>(1.0f * (msg[i] * inv[S + 1]));
            }
            if (chunk == 0) {
                for (uint i = 0; i < 4; ++i) {
                    o1[(size_t(r) * NC + ctrl) * D + c4 + i] = out[0][i];
                    o2[(size_t(r) * NC + ctrl) * D + c4 + i] = msg[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5c. Rows chunk*8 .. +7 of the controller's down product (64 x 2D, the stream's type), MLX gemv bn8.
    if (sg < 16) {
        const uint blk = sg / 8;           // which 4-row block of the slice
        const uint v = sg % 8;             // bn8 slice
        const device T16* dw = ctrl == 0 ? d0 : (ctrl == 1 ? d1 : d2);
        const uint row0 = chunk * DROWS + blk * 4;
        constexpr uint K2 = 2 * D;
        constexpr uint FULL2 = K2 / 1024;
        constexpr uint LEFT2 = K2 - FULL2 * 1024;
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint b = 0; b < FULL2; ++b) {
            const uint c = b * 1024 + v * 128 + lane * 4;
            float xv[4];
            for (uint co = 0; co < 4; ++co) xv[co] = static_cast<float>(mixed[c + co]);
            for (uint ro = 0; ro < 4; ++ro)
                for (uint co = 0; co < 4; ++co)
                    p[ro] += static_cast<float>(dw[size_t(row0 + ro) * K2 + c + co]) * xv[co];
        }
        if (LEFT2 > 0) {
            const uint c = FULL2 * 1024 + v * 128 + lane * 4;
            float xv[4];
            for (uint co = 0; co < 4; ++co) xv[co] = (c + co < K2) ? static_cast<float>(mixed[c + co]) : 0.0f;
            for (uint ro = 0; ro < 4; ++ro)
                for (uint co = 0; co < 4; ++co) {
                    const float w = (c + co < K2) ? static_cast<float>(dw[size_t(row0 + ro) * K2 + c + co]) : 0.0f;
                    p[ro] += w * xv[co];
                }
        }
        for (uint ro = 0; ro < 4; ++ro)
            for (ushort hop = 16; hop != 0; hop /= 2) p[ro] += simd_shuffle_down(p[ro], hop);
        if (lane == 0)
            for (uint ro = 0; ro < 4; ++ro) down_part[blk][v][ro] = p[ro];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < DROWS) {
        const uint blk = t / 4, ro = t % 4;
        float total = down_part[blk][0][ro];
        for (uint v = 1; v < 8; ++v) total += down_part[blk][v][ro];
        o0[(size_t(r) * NC + ctrl) * 64 + chunk * DROWS + t] =
            static_cast<OUT0>(static_cast<float>(static_cast<T16>(total)));
    }

// END _READ

// MARK: - _PROBS

    // One simdgroup per (panel row, query): RC6's multiply by the scale (rounded on its own), then
    // the softmax over the S scores (share_four; MLX takes one 32-thread threadgroup for S <= 128).
    // A score array under 8 values arrives in the constant address space and a larger one in device
    // memory, so rows are read by value, never through one pointer.
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x;
    const uint r = g / NQ, qn = g % NQ;
    const uint which = SEP ? r : 0;
    float slot[4];
    for (uint i = 0; i < 4; ++i) {
        const uint s = lane * 4 + i;
        if (s < S) {
            // SEP: one (1, 1, Q, S) array a row; JOINED: one (Q, W * S) array (rows' keys as columns);
            // otherwise one (1, W, Q, S) array.
            const uint at = SEP ? qn * S + s : (JOINED ? qn * (W * S) + r * S + s : (r * NQ + qn) * S + s);
            float v;
            switch (which) {
                case 0: v = s0[at]; break;
                case 1: v = s1[at]; break;
                case 2: v = s2[at]; break;
                case 3: v = s3[at]; break;
                case 4: v = s4[at]; break;
                case 5: v = s5[at]; break;
                case 6: v = s6[at]; break;
                default: v = s7[at]; break;
            }
            slot[i] = v * as_type<float>(uint(SCALE));
        } else {
            slot[i] = -INFINITY;
        }
    }
    share_four(slot);
    for (uint i = 0; i < 4; ++i) {
        const uint s = lane * 4 + i;
        if (s < S) p[(size_t(r) * NQ + qn) * S + s] = slot[i];
    }

// END _PROBS

// MARK: - _MIX

    // One threadgroup: controller ctrl, output columns col0 .. col0+127, every panel row.
    constexpr uint NSG = 8;
    constexpr uint RC = W < 8 ? W : 8;       // panel rows per pass
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    constexpr uint SLICES = D / 128;
    const uint ctrl = g / SLICES;
    const uint col0 = (g % SLICES) * 128;
    threadgroup float fg[2][RC][128];

    const uint lane_row = lane / 4, lane_col = lane % 4;
    const bool gain_rows = sg >= 4;
    const uint row0 = col0 + (sg % 4) * 32 + lane_row * 4;
    const device WT* fw = ctrl == 0 ? f0 : (ctrl == 1 ? f1 : f2);
    const device WT* gw = ctrl == 0 ? h0 : (ctrl == 1 ? h1 : h2);
    const device WT* mat = gain_rows ? gw : fw;

    for (uint rc = 0; rc < W; rc += RC) {
        // MLX gemv sm8 sn4 (K = 64): a simdgroup covers 32 rows, lane (lane_row, lane_col) rows 4 lane_row..+3,
        // columns 16 i + 4 lane_col + co; then shuffles by 2 and 1 across lane_col.
        // WT is the stored weight dtype (bfloat16, float16, or float32), widened directly on load
        // into float32 registers (exact IEEE-754 widening: bit-identical to pre-widened float32).
        float acc[4][RC];
        for (uint ro = 0; ro < 4; ++ro)
            for (uint rr = 0; rr < RC; ++rr) acc[ro][rr] = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint c = 16 * i + 4 * lane_col;
            float4 wt[4];
            for (uint ro = 0; ro < 4; ++ro) {
                const vec<WT, 4> wv = *reinterpret_cast<const device vec<WT, 4>*>(
                    mat + size_t(row0 + ro) * 64 + c
                );
                wt[ro] = float4(
                    static_cast<float>(wv[0]),
                    static_cast<float>(wv[1]),
                    static_cast<float>(wv[2]),
                    static_cast<float>(wv[3])
                );
            }
            for (uint rr = 0; rr < RC; ++rr) {
                if (rc + rr < W) {
                    const float4 sv = *reinterpret_cast<const device float4*>(
                        state + (size_t(rc + rr) * NC + ctrl) * 64 + c
                    );
                    for (uint ro = 0; ro < 4; ++ro) {
                        acc[ro][rr] += wt[ro].x * sv.x;
                        acc[ro][rr] += wt[ro].y * sv.y;
                        acc[ro][rr] += wt[ro].z * sv.z;
                        acc[ro][rr] += wt[ro].w * sv.w;
                    }
                }
            }
        }
        for (uint ro = 0; ro < 4; ++ro)
            for (uint rr = 0; rr < RC; ++rr)
                for (ushort hop = 2; hop != 0; hop /= 2) acc[ro][rr] += simd_shuffle_down(acc[ro][rr], hop);
        if (lane_col == 0)
            for (uint ro = 0; ro < 4; ++ro)
                for (uint rr = 0; rr < RC; ++rr)
                    fg[gain_rows ? 1 : 0][rr][(sg % 4) * 32 + lane_row * 4 + ro] = acc[ro][rr];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (1 - tanh(f)) * x + tanh(g) * message, each operation rounded on its own as RC6's launches are.
        for (uint idx = t; idx < RC * 128; idx += 256) {
            const uint rr = idx / 128, c = idx % 128;
            if (rc + rr < W) {
                const size_t at = (size_t(rc + rr) * NC + ctrl) * D + col0 + c;
                const float t1 = metal::precise::tanh(fg[0][rr][c]);
                const float a = 1.0f - t1;
                const float b = a * xs[at];
                const float t2 = metal::precise::tanh(fg[1][rr][c]);
                const float m = t2 * ms[at];
                const float hval = b + m;
                hout[at] = hval;
                fg[0][rr][c] = hval;
            }
        }
        if (PARTS_OUT) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The following norm's partial for these 128 columns: one simdgroup of MLX rms_single_row.
            for (uint rr = sg; rr < RC; rr += NSG) {
                if (rc + rr < W) {
                    float acc2 = 0;
                    for (uint i = 0; i < 4; ++i) {
                        const float x = fg[0][rr][lane * 4 + i];
                        acc2 += x * x;
                    }
                    acc2 = simd_sum(acc2);
                    if (lane == 0) parts[(size_t(rc + rr) * NC + ctrl) * SLICES + col0 / 128] = acc2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END _MIX

// MARK: - _CTRL_PREP

    constexpr uint NSG = TPG / 32;
    constexpr uint FULL = D / 1024;
    constexpr uint LEFT = D - FULL * 1024;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    const uint ctrl = g % NC;
    const uint r = g / NC;

    threadgroup float sums[(S > 2 ? S : 2) + 2][32];
    threadgroup float inv[(S > 2 ? S : 2) + 2];
    threadgroup float dots[4 * 5][8];
    threadgroup float prob[4][8];

    const bool in_row = t * 4 < D;
    const uint c4 = t * 4;

    float out[4];
    if (NOREAD) {
        for (uint i = 0; i < 4; ++i) out[i] = in_row ? SOURCE(S - 1, r, c4 + i) : 0.0f;
    } else if (READ_IN) {
        for (uint i = 0; i < 4; ++i) out[i] = in_row ? rin[(size_t(r) * 3 + ctrl) * D + c4 + i] : 0.0f;
    } else {
        for (uint s = 0; s < S; ++s) {
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                const float xval = in_row ? SOURCE(s, r, c4 + i) : 0.0f;
                acc += xval * xval;
            }
            acc = simd_sum(acc);
            if (lane == 0) sums[s][sg] = acc;
        }
        if (sg == 0) {
            for (uint s = 0; s < S; ++s) {
                if (lane >= NSG) sums[s][lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint s = 0; s < S; ++s) {
                const float total = simd_sum(sums[s][lane]);
                if (lane == 0) inv[s] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 8) {
            for (uint s = 0; s < S; ++s) {
                const float is = inv[s];
                float p = 0.0f;
                for (uint b = 0; b < FULL; ++b) {
                    for (uint co = 0; co < 4; ++co) {
                        const uint c = b * 1024 + sg * 128 + lane * 4 + co;
                        const float key = 1.0f * (SOURCE(s, r, c) * is);
                        p += key * queries[c];
                    }
                }
                if (LEFT > 0) {
                    const uint c0_ = FULL * 1024 + sg * 128 + lane * 4;
                    for (uint co = 0; co < 4; ++co) {
                        const uint c = c0_ + co;
                        const float key = (c < D) ? 1.0f * (SOURCE(s, r, c) * is) : 0.0f;
                        const float qv = (c < D) ? queries[c] : 0.0f;
                        p += key * qv;
                    }
                }
                for (ushort hop = 16; hop != 0; hop /= 2) p += simd_shuffle_down(p, hop);
                if (lane == 0) dots[s][sg] = p;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float slot[4];
            for (uint i = 0; i < 4; ++i) {
                const uint s = lane * 4 + i;
                if (s < S) {
                    float score = dots[s][0];
                    for (uint v = 1; v < 8; ++v) score += dots[s][v];
                    slot[i] = score * as_type<float>(uint(SCALE));
                } else {
                    slot[i] = -INFINITY;
                }
            }
            share_four(slot);
            for (uint i = 0; i < 4; ++i) {
                const uint s = lane * 4 + i;
                if (s < S) prob[0][s] = slot[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 4; ++i) {
            const uint c = c4 + i;
            float v0 = 0.0f, v1 = 0.0f;
            if (in_row) {
                for (uint s = 0; s < S && s < 4; ++s) {
                    const float key = 1.0f * (SOURCE(s, r, c) * inv[s]);
                    v0 += prob[0][s] * key;
                }
                for (uint s = 4; s < S; ++s) {
                    const float key = 1.0f * (SOURCE(s, r, c) * inv[s]);
                    v1 += prob[0][s] * key;
                }
            }
            const float w0 = v0 + 0.0f, w1 = v1 + 0.0f;
            const float x0 = w0 + 0.0f, x1 = w1 + 0.0f;
            out[i] = x0 + x1;
        }
    }

    const device float* mrow = MSEP
        ? (r == 0 ? m0 : r == 1 ? m1 : r == 2 ? m2 : r == 3 ? m3 : r == 4 ? m4 : r == 5 ? m5 : r == 6 ? m6 : m7)
        : m0 + size_t(r) * 4 * D;
    const uint mq = MSG_BASE + ctrl;
    float msg[4];
    for (uint i = 0; i < 4; ++i) msg[i] = in_row ? mrow[size_t(mq) * D + c4 + i] : 0.0f;

    float ax = 0.0f, am = 0.0f;
    for (uint i = 0; i < 4; ++i) ax += out[i] * out[i];
    for (uint i = 0; i < 4; ++i) am += msg[i] * msg[i];
    ax = simd_sum(ax);
    am = simd_sum(am);
    if (lane == 0) { sums[S][sg] = ax; sums[S + 1][sg] = am; }
    if (sg == 0 && lane >= NSG) { sums[S][lane] = 0.0f; sums[S + 1][lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float sum_x = simd_sum(sums[S][lane]);
        const float sum_m = simd_sum(sums[S + 1][lane]);
        if (lane == 0) {
            inv[S] = metal::precise::rsqrt(sum_x / float(D) + as_type<float>(uint(EPS)));
            inv[S + 1] = metal::precise::rsqrt(sum_m / float(D) + as_type<float>(uint(EPS)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_row) {
        const size_t rc_idx = size_t(r) * NC + ctrl;
        const size_t xbase = rc_idx * D + c4;
        const size_t mbase = rc_idx * (2u * D) + c4;
        vec<T16, 4> mx0, mx1;
        for (uint i = 0; i < 4; ++i) {
            mx0[i] = static_cast<T16>(1.0f * (out[i] * inv[S]));
            mx1[i] = static_cast<T16>(1.0f * (msg[i] * inv[S + 1]));
        }
        *reinterpret_cast<device vec<T16, 4>*>(mixed_out + mbase) = mx0;
        *reinterpret_cast<device vec<T16, 4>*>(mixed_out + mbase + D) = mx1;
        *reinterpret_cast<device float4*>(xs_out + xbase) = float4(out[0], out[1], out[2], out[3]);
        *reinterpret_cast<device float4*>(ms_out + xbase) = float4(msg[0], msg[1], msg[2], msg[3]);
    }

// END _CTRL_PREP

// MARK: - _CTRL_DOWN_PANEL

    // Shared-weight vectorized bn8 controller down product: reads each 64 x 2D down matrix ONCE
    // across RC = min(W, 8) panel rows simultaneously, bit-identical to _READ mode=2.
    // Grid: (NC * CHUNKS * 256, 1, 1); Threadgroup: (256, 1, 1) (8 simdgroups = 4 rows x 8 bn8 slices).
    constexpr uint K2 = 2u * uint(D);
    constexpr uint FULL2 = K2 / 1024u;
    constexpr uint LEFT2 = K2 - FULL2 * 1024u;
    constexpr uint RC = W < 8 ? uint(W) : 8u;
    const uint v = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    const uint chunk = g % uint(CHUNKS);
    const uint ctrl = g / uint(CHUNKS);
    const uint row0 = chunk * 4u;
    const device T16* dw = ctrl == 0u ? d0 : (ctrl == 1u ? d1 : d2);

    threadgroup float down_part[RC][8][4];

    for (uint rc = 0u; rc < uint(W); rc += RC) {
        float p[4][RC];
        for (uint ro = 0u; ro < 4u; ++ro)
            for (uint rr = 0u; rr < RC; ++rr) p[ro][rr] = 0.0f;

        for (uint b = 0u; b < FULL2; ++b) {
            const uint c = b * 1024u + v * 128u + lane * 4u;
            float4 wt[4];
            for (uint ro = 0u; ro < 4u; ++ro) {
                const vec<T16, 4> wv = *reinterpret_cast<const device vec<T16, 4>*>(
                    dw + size_t(row0 + ro) * K2 + c
                );
                wt[ro] = float4(
                    static_cast<float>(wv[0]),
                    static_cast<float>(wv[1]),
                    static_cast<float>(wv[2]),
                    static_cast<float>(wv[3])
                );
            }
            for (uint rr = 0u; rr < RC; ++rr) {
                if (rc + rr < uint(W)) {
                    const vec<T16, 4> xv = *reinterpret_cast<const device vec<T16, 4>*>(
                        mixed_in + (size_t(rc + rr) * uint(NC) + ctrl) * K2 + c
                    );
                    const float4 xf(
                        static_cast<float>(xv[0]),
                        static_cast<float>(xv[1]),
                        static_cast<float>(xv[2]),
                        static_cast<float>(xv[3])
                    );
                    for (uint ro = 0u; ro < 4u; ++ro) {
                        p[ro][rr] += wt[ro].x * xf.x;
                        p[ro][rr] += wt[ro].y * xf.y;
                        p[ro][rr] += wt[ro].z * xf.z;
                        p[ro][rr] += wt[ro].w * xf.w;
                    }
                }
            }
        }
        if (LEFT2 > 0u) {
            const uint c = FULL2 * 1024u + v * 128u + lane * 4u;
            if (c < K2) {
                float4 wt[4];
                for (uint ro = 0u; ro < 4u; ++ro) {
                    const vec<T16, 4> wv = *reinterpret_cast<const device vec<T16, 4>*>(
                        dw + size_t(row0 + ro) * K2 + c
                    );
                    wt[ro] = float4(
                        static_cast<float>(wv[0]),
                        static_cast<float>(wv[1]),
                        static_cast<float>(wv[2]),
                        static_cast<float>(wv[3])
                    );
                }
                for (uint rr = 0u; rr < RC; ++rr) {
                    if (rc + rr < uint(W)) {
                        const vec<T16, 4> xv = *reinterpret_cast<const device vec<T16, 4>*>(
                            mixed_in + (size_t(rc + rr) * uint(NC) + ctrl) * K2 + c
                        );
                        const float4 xf(
                            static_cast<float>(xv[0]),
                            static_cast<float>(xv[1]),
                            static_cast<float>(xv[2]),
                            static_cast<float>(xv[3])
                        );
                        for (uint ro = 0u; ro < 4u; ++ro) {
                            p[ro][rr] += wt[ro].x * xf.x;
                            p[ro][rr] += wt[ro].y * xf.y;
                            p[ro][rr] += wt[ro].z * xf.z;
                            p[ro][rr] += wt[ro].w * xf.w;
                        }
                    }
                }
            }
        }
        for (uint ro = 0u; ro < 4u; ++ro)
            for (uint rr = 0u; rr < RC; ++rr)
                for (ushort hop = 16u; hop != 0u; hop /= 2u) p[ro][rr] += simd_shuffle_down(p[ro][rr], hop);
        if (lane == 0u) {
            for (uint rr = 0u; rr < RC; ++rr)
                for (uint ro = 0u; ro < 4u; ++ro)
                    down_part[rr][v][ro] = p[ro][rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = t; idx < RC * 4u; idx += 256u) {
            const uint rr = idx / 4u;
            const uint ro_ = idx % 4u;
            if (rc + rr < uint(W)) {
                float total = down_part[rr][0][ro_];
                for (uint vv = 1u; vv < 8u; ++vv) total += down_part[rr][vv][ro_];
                state_out[(size_t(rc + rr) * uint(NC) + ctrl) * 64u + row0 + ro_] =
                    static_cast<float>(static_cast<T16>(total));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END _CTRL_DOWN_PANEL

// MARK: - _READ_CTRL_MIX

    constexpr uint NSG = TPG / 32;
    constexpr uint FULL = D / 1024;
    constexpr uint LEFT = D - FULL * 1024;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x;
    const uint ctrl = g % NC;
    const uint r = g / NC;

    threadgroup float sums[(S > 2 ? S : 2) + 3][32];
    threadgroup float inv[(S > 2 ? S : 2) + 3];
    threadgroup float dots[4 * 5][8];
    threadgroup float prob[4][8];
    threadgroup T16 mixed[2 * D];
    threadgroup float down_part[2][8][4];
    threadgroup float state_tg[64];

    const bool in_row = t * 4 < D;
    const uint c4 = t * 4;

    float out[4];
    if (NOREAD) {
        for (uint i = 0; i < 4; ++i) out[i] = in_row ? SOURCE(S - 1, r, c4 + i) : 0.0f;
    } else if (READ_IN) {
        for (uint i = 0; i < 4; ++i) out[i] = in_row ? rin[(size_t(r) * 3 + ctrl) * D + c4 + i] : 0.0f;
    } else {
        float xs_reg[S][4];
        for (uint s = 0; s < S; ++s) {
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                const float xval = in_row ? SOURCE(s, r, c4 + i) : 0.0f;
                xs_reg[s][i] = xval;
                acc += xval * xval;
            }
            acc = simd_sum(acc);
            if (lane == 0) sums[s][sg] = acc;
        }
        if (sg == 0) {
            for (uint s = 0; s < S; ++s) {
                if (lane >= NSG) sums[s][lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint s = 0; s < S; ++s) {
                const float total = simd_sum(sums[s][lane]);
                if (lane == 0) inv[s] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sgi = sg; sgi < 8u; sgi += NSG) {
            float p[S];
            for (uint s = 0; s < S; ++s) p[s] = 0.0f;
            for (uint b = 0; b < FULL; ++b) {
                for (uint co = 0; co < 4; ++co) {
                    const uint c = b * 1024 + sgi * 128 + lane * 4 + co;
                    const float qv = queries[c];
                    for (uint s = 0; s < S; ++s) {
                        const float key = (b == 0 && sgi == sg)
                            ? 1.0f * (xs_reg[s][co] * inv[s])
                            : 1.0f * (SOURCE(s, r, c) * inv[s]);
                        p[s] += key * qv;
                    }
                }
            }
            if (LEFT > 0) {
                const uint c0_ = FULL * 1024 + sgi * 128 + lane * 4;
                for (uint co = 0; co < 4; ++co) {
                    const uint c = c0_ + co;
                    const float qv = (c < D) ? queries[c] : 0.0f;
                    for (uint s = 0; s < S; ++s) {
                        const float key = (c < D) ? 1.0f * (SOURCE(s, r, c) * inv[s]) : 0.0f;
                        p[s] += key * qv;
                    }
                }
            }
            for (ushort hop = 16; hop != 0; hop /= 2)
                for (uint s = 0; s < S; ++s) p[s] += simd_shuffle_down(p[s], hop);
            if (lane == 0)
                for (uint s = 0; s < S; ++s) dots[s][sgi] = p[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float slot[4];
            for (uint i = 0; i < 4; ++i) {
                const uint s = lane * 4 + i;
                if (s < S) {
                    float score = dots[s][0];
                    for (uint v = 1; v < 8; ++v) score += dots[s][v];
                    slot[i] = score * as_type<float>(uint(SCALE));
                } else {
                    slot[i] = -INFINITY;
                }
            }
            share_four(slot);
            for (uint i = 0; i < 4; ++i) {
                const uint s = lane * 4 + i;
                if (s < S) prob[0][s] = slot[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 4; ++i) {
            float v0 = 0.0f, v1 = 0.0f;
            if (in_row) {
                for (uint s = 0; s < S && s < 4; ++s) {
                    const float key = 1.0f * (xs_reg[s][i] * inv[s]);
                    v0 += prob[0][s] * key;
                }
                for (uint s = 4; s < S; ++s) {
                    const float key = 1.0f * (xs_reg[s][i] * inv[s]);
                    v1 += prob[0][s] * key;
                }
            }
            const float w0 = v0 + 0.0f, w1 = v1 + 0.0f;
            const float x0 = w0 + 0.0f, x1 = w1 + 0.0f;
            out[i] = x0 + x1;
        }
    }

    // Load cross-pass message for (r, MSG_BASE + ctrl).
    const device float* mrow = MSEP
        ? (r == 0 ? m0 : r == 1 ? m1 : r == 2 ? m2 : r == 3 ? m3 : r == 4 ? m4 : r == 5 ? m5 : r == 6 ? m6 : m7)
        : m0 + size_t(r) * 4 * D;
    const uint mq = MSG_BASE + ctrl;
    float msg[4];
    for (uint i = 0; i < 4; ++i) msg[i] = in_row ? mrow[size_t(mq) * D + c4 + i] : 0.0f;

    // Two gain-free unit-RMS norms into threadgroup T16 mixed[2 * D].
    {
        float ax = 0, am = 0;
        for (uint i = 0; i < 4; ++i) ax += out[i] * out[i];
        for (uint i = 0; i < 4; ++i) am += msg[i] * msg[i];
        ax = simd_sum(ax);
        am = simd_sum(am);
        if (lane == 0) { sums[S][sg] = ax; sums[S + 1][sg] = am; }
        if (sg == 0 && lane >= NSG) { sums[S][lane] = 0.0f; sums[S + 1][lane] = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float sum_x = simd_sum(sums[S][lane]);
            const float sum_m = simd_sum(sums[S + 1][lane]);
            if (lane == 0) {
                inv[S] = metal::precise::rsqrt(sum_x / float(D) + as_type<float>(uint(EPS)));
                inv[S + 1] = metal::precise::rsqrt(sum_m / float(D) + as_type<float>(uint(EPS)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (in_row) {
            for (uint i = 0; i < 4; ++i) {
                mixed[c4 + i] = static_cast<T16>(1.0f * (out[i] * inv[S]));
                mixed[D + c4 + i] = static_cast<T16>(1.0f * (msg[i] * inv[S + 1]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // All 64 rows of controller down product (64 x 2D, T16) in exact bn8 order -> state_tg[64].
    const device T16* dw = ctrl == 0 ? d0 : (ctrl == 1 ? d1 : d2);
    constexpr uint K2 = 2 * D;
    constexpr uint FULL2 = K2 / 1024;
    constexpr uint LEFT2 = K2 - FULL2 * 1024;
    for (uint chunk = 0; chunk < 8u; ++chunk) {
        for (uint sgi = sg; sgi < 16u; sgi += NSG) {
            const uint blk = sgi / 8u;
            const uint v = sgi % 8u;
            const uint row0 = chunk * 8u + blk * 4u;
            float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint b = 0; b < FULL2; ++b) {
                const uint c = b * 1024 + v * 128 + lane * 4;
                float xv[4];
                for (uint co = 0; co < 4; ++co) xv[co] = static_cast<float>(mixed[c + co]);
                for (uint ro = 0; ro < 4; ++ro)
                    for (uint co = 0; co < 4; ++co)
                        p[ro] += static_cast<float>(dw[size_t(row0 + ro) * K2 + c + co]) * xv[co];
            }
            if (LEFT2 > 0) {
                const uint c = FULL2 * 1024 + v * 128 + lane * 4;
                float xv[4];
                for (uint co = 0; co < 4; ++co) xv[co] = (c + co < K2) ? static_cast<float>(mixed[c + co]) : 0.0f;
                for (uint ro = 0; ro < 4; ++ro)
                    for (uint co = 0; co < 4; ++co) {
                        const float w = (c + co < K2) ? static_cast<float>(dw[size_t(row0 + ro) * K2 + c + co]) : 0.0f;
                        p[ro] += w * xv[co];
                    }
            }
            for (uint ro = 0; ro < 4; ++ro)
                for (ushort hop = 16; hop != 0; hop /= 2) p[ro] += simd_shuffle_down(p[ro], hop);
            if (lane == 0)
                for (uint ro = 0; ro < 4; ++ro) down_part[blk][v][ro] = p[ro];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 8u) {
            const uint blk = t / 4u, ro = t % 4u;
            float total = down_part[blk][0][ro];
            for (uint v = 1; v < 8u; ++v) total += down_part[blk][v][ro];
            state_tg[chunk * 8u + t] = static_cast<float>(static_cast<T16>(total));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Inline forget + gain (WT widened directly to FP32, exact 4-lane tree of _MIX sm8 sn4) + tanh mix.
    const device WT* fw = ctrl == 0 ? f0 : (ctrl == 1 ? f1 : f2);
    const device WT* gw = ctrl == 0 ? h0 : (ctrl == 1 ? h1 : h2);
    float hval[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (in_row) {
        for (uint ci = 0; ci < 4; ++ci) {
            const uint col = c4 + ci;
            const device WT* frow = fw + size_t(col) * 64u;
            const device WT* grow = gw + size_t(col) * 64u;
            float fl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float gl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = 0; i < 4; ++i) {
                for (uint lc = 0; lc < 4; ++lc) {
                    const uint kbase = 16u * i + 4u * lc;
                    for (uint co = 0; co < 4; ++co) {
                        const float sv = state_tg[kbase + co];
                        fl[lc] += static_cast<float>(frow[kbase + co]) * sv;
                        gl[lc] += static_cast<float>(grow[kbase + co]) * sv;
                    }
                }
            }
            const float fsum = (fl[0] + fl[2]) + (fl[1] + fl[3]);
            const float gsum = (gl[0] + gl[2]) + (gl[1] + gl[3]);
            const float t1 = metal::precise::tanh(fsum);
            const float a = 1.0f - t1;
            const float b = a * out[ci];
            const float t2 = metal::precise::tanh(gsum);
            const float m = t2 * msg[ci];
            hval[ci] = b + m;
        }
    }

    if (NORM_OUT) {
        float acc = 0.0f;
        for (uint i = 0; i < 4; ++i) acc += hval[i] * hval[i];
        acc = simd_sum(acc);
        if (lane == 0) sums[S + 2][sg] = acc;
        if (sg == 0 && lane >= NSG) sums[S + 2][lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float total = simd_sum(sums[S + 2][lane]);
            if (lane == 0) inv[S + 2] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float iv = inv[S + 2];
        const device T16* gain = ctrl == 0 ? g0 : (ctrl == 1 ? g1 : g2);
        if (in_row) {
            for (uint i = 0; i < 4; ++i) {
                const float w = static_cast<float>(gain[c4 + i]);
                hout[(size_t(r) * NC + ctrl) * D + c4 + i] = static_cast<OUT_T>(static_cast<T16>(w * (hval[i] * iv)));
            }
        }
    } else if (in_row) {
        for (uint i = 0; i < 4; ++i) {
            hout[(size_t(r) * NC + ctrl) * D + c4 + i] = static_cast<OUT_T>(hval[i]);
        }
    }

// END _READ_CTRL_MIX

// MARK: - _ATTEND

    // softmax(q . keys^T * SCALE) @ keys for one panel row and one query, in this kernel's own
    // fixed order (the same on every Mac): per-thread float4 partial dots, simd_sum, the simdgroup
    // totals added in order; max-subtracted softmax in one simdgroup; the mix per column.
    constexpr uint NSG = TPG / 32;
    const uint g = threadgroup_position_in_grid.x;
    const uint r = g / NQ, qn = g % NQ;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float red[NSG * S];
    threadgroup float p[S];
    const device float* krow = keys + size_t(r) * S * D;
    const uint c = t * 4;
    float part[S];
    for (uint s = 0; s < S; ++s) part[s] = 0.0f;
    if (c < D) {
        const float4 qv = *reinterpret_cast<const device float4*>(q + size_t(qn) * D + c);
        for (uint s = 0; s < S; ++s) {
            const float4 kv = *reinterpret_cast<const device float4*>(krow + s * D + c);
            part[s] = ((qv[0] * kv[0] + qv[1] * kv[1]) + qv[2] * kv[2]) + qv[3] * kv[3];
        }
    }
    for (uint s = 0; s < S; ++s) {
        const float v = simd_sum(part[s]);
        if (lane == 0) red[sg * S + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = -INFINITY;
        if (lane < S) {
            float total = 0.0f;
            for (uint k = 0; k < NSG; ++k) total += red[k * S + lane];
            v = total * as_type<float>(uint(SCALE));
        }
        const float m = simd_max(v);
        const float e = lane < S ? metal::precise::exp(v - m) : 0.0f;
        const float z = simd_sum(e);
        if (lane < S) p[lane] = e / z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c < D) {
        float4 acc = float4(0.0f);
        for (uint s = 0; s < S; ++s) acc += p[s] * *reinterpret_cast<const device float4*>(krow + s * D + c);
        *reinterpret_cast<device float4*>(out + (size_t(r) * NQ + qn) * D + c) = acc;
    }

// END _ATTEND

// MARK: - _EXACT

    // One threadgroup per (visit v, panel row r, column group g); a depth read is one visit (V = 1), a
    // loop pass's message reads are its V visits' queries against the same stack. The three products of a
    // read run here as
    // the library's own code (``fast.library_gemm``), each called the way the library's
    // launch for that product's shape calls it, so every value is the library's:
    //   scores  = queries . keys_r^T: the split-K product on the matrix units (each K partition one
    //             tile loop from zero; the partitions then added in order from zero, as the library's
    //             accumulate launch adds them), or, for a single key, the library's mat-vec;
    //   weights = RC6's multiply by the scale, then its softmax (share_four), as the probs kernel;
    //   mix     = weights . keys_r, for this group's 32-column chunks, one tile loop each.
    // Results pass between the steps through device scratch inside this threadgroup.
    using namespace mlx::steel;
    const uint grp = threadgroup_position_in_grid.x;
    const uint v = grp / (ROWS * G), r = (grp / G) % ROWS, g = grp % G;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const device float* kr = keys + size_t(r) * N * D;
    const device float* qs = queries + size_t(v) * Q * D;          // this visit's Q queries
    device float* sk = scratch + size_t(grp) * (PARTS + 1) * Q * N;   // PARTS partials, then weights
    device float* wt = sk + PARTS * Q * N;

    if constexpr (N == 1) {
        // The library's mat-vec, launched by it as one threadgroup of 8 x 32 threads (this one); VT
        // query rows a thread (4, or 1 for fewer than 4 queries).
        threadgroup float reduce[8 * (VT + VT)];
        using MatVec = GEMVKernel<float, 1, 8, 1, 32, VT, 4, false, float>;
        const constant int& k_len = width[0];       // the keys' width: the mat-vec's input length
        const constant int& q_len = nq[0];          // the queries: its output length
        const constant float& none = zero[0];       // no bias term (alpha, beta unused)
        const uint3 first_group = uint3(0, 0, 0);
        const uint3 thread_at = uint3(lane, sg, 0);
        MatVec::run(qs, kr, qs /* no bias */, sk, k_len, q_len, k_len /* row stride */, none, none,
                    q_len, &reduce[0], first_group, thread_at, uint(sg), uint(lane));
    } else {
        // Split-K tiles of 64 x 64 over simdgroups 0-3 (2 x 2, 32 x 32 each); simdgroups 4-7 hold a tile
        // past the last query, so they own no values but meet every barrier of the tile loop.
        const short row0 = sg < 4 ? short(32 * (sg >> 1)) : short(64);
        const short col0 = sg < 4 ? short(32 * (sg & 1)) : short(0);
        const short rows_here = short(min(32, Q - int(row0)));
        const short cols_here = short(min(32, N - int(col0)));
        for (int part = 0; part < PARTS; ++part) {
            const int kbeg = PART * part;
            const int klen = min(kbeg + PART, D) - kbeg;
            NAXTile<float, 2, 2> tile;
            dispatch_bool(klen % KB == 0, [&](auto whole_k) {
              dispatch_bool(rows_here == 32, [&](auto whole_m) {
                dispatch_bool(cols_here == 32, [&](auto whole_n) {
                  tile = gemm_loop<float, 32, 32, 32, KB, false, true, whole_m.value, whole_n.value,
                                   whole_k.value, float>(qs + kbeg + int(row0) * D, kr + kbeg + int(col0) * D,
                                                         D, D, klen, klen / KB, rows_here, cols_here);
                });
              });
            });
            if (rows_here > 0 && cols_here > 0)
                tile.store_safe(sk + part * Q * N + int(row0) * N + int(col0), N, short2(cols_here, rows_here));
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (sg < uint(Q)) {
        float slot[4];
        for (uint i = 0; i < 4; ++i) {
            const uint s = lane * 4 + i;
            float v = -INFINITY;
            if (s < uint(N)) {
                float total = 0.0f;                       // the accumulate launch starts from zero
                if constexpr (N == 1) {
                    total = sk[sg];
                } else {
                    for (int part = 0; part < PARTS; ++part) total += sk[part * Q * N + sg * N + s];
                }
                v = total * as_type<float>(uint(SCALE));
            }
            slot[i] = v;
        }
        share_four(slot);
        for (uint i = 0; i < 4; ++i)
            if (lane * 4 + i < uint(N)) wt[sg * N + lane * 4 + i] = slot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    constexpr uint CHUNKS = D / 32;
    constexpr uint PER_GROUP = CHUNKS / G;
    for (uint c = g * PER_GROUP + sg; c < (g + 1) * PER_GROUP; c += 8) {
        const int col = int(c) * 32;
        NAXTile<float, 2, 2> tile = gemm_loop<float, 32, 32, 32, 256, false, false, false, true, false, float>(
            wt, kr + col, N, D, N, 0, short(Q), short(32));
        tile.store_safe(out + (size_t(v) * ROWS + r) * Q * D + col, D, short2(32, Q));
    }

// END _EXACT
