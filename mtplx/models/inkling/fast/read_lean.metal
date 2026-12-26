// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of read_lean.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _GEMV_NEW
    if (sg < 8) {
        // lane F1: every (query, source) dot in one pass over this lane's columns, each adding its
        // terms in the same column order (its own block from registers), then the same trees.
        constexpr uint QC = MODE == 2 ? 1 : NQ;
        float p[QC][S];
        for (uint qi = 0; qi < QC; ++qi)
            for (uint s = 0; s < S; ++s) p[qi][s] = 0.0f;
        for (uint b = 0; b < FULL; ++b) {
            for (uint co = 0; co < 4; ++co) {
                const uint c = b * 1024 + sg * 128 + lane * 4 + co;
                float key[S];
                for (uint s = 0; s < S; ++s)
                    key[s] = b == 0 ? 1.0f * (xs[s][co] * inv[s]) : 1.0f * (SOURCE(s, r, c) * inv[s]);
                for (uint qi = 0; qi < QC; ++qi) {
                    const float qv = queries[qi * D + c];
                    for (uint s = 0; s < S; ++s) p[qi][s] += key[s] * qv;
                }
            }
        }
        if (LEFT > 0) {
            const uint c0_ = FULL * 1024 + sg * 128 + lane * 4;
            for (uint co = 0; co < 4; ++co) {
                const uint c = c0_ + co;
                float key[S];
                for (uint s = 0; s < S; ++s) key[s] = (c < D) ? 1.0f * (SOURCE(s, r, c) * inv[s]) : 0.0f;
                for (uint qi = 0; qi < QC; ++qi) {
                    const float qv = (c < D) ? queries[qi * D + c] : 0.0f;
                    for (uint s = 0; s < S; ++s) p[qi][s] += key[s] * qv;
                }
            }
        }
        for (ushort hop = 16; hop != 0; hop /= 2)
            for (uint qi = 0; qi < QC; ++qi)
                for (uint s = 0; s < S; ++s) p[qi][s] += simd_shuffle_down(p[qi][s], hop);
        if (lane == 0)
            for (uint qi = 0; qi < QC; ++qi)
                for (uint s = 0; s < S; ++s) dots[qi * S + s][sg] = p[qi][s];
    }
// END _GEMV_NEW

// MARK: - _NORMS_NEW
        // ---- 5. (lane F1) Input norm(s): every query's partial sums, one barrier, each query's MLX
        // rms_single_row total in its own simdgroup, one barrier, the gains and the casts to T16.
        for (uint qn = 0; qn < NQ; ++qn) {
            float acc = 0;
            for (uint i = 0; i < 4; ++i) acc += out[qn][i] * out[qn][i];
            acc = simd_sum(acc);
            if (lane == 0) sums[S + qn][sg] = acc;
            if (sg == 0 && lane >= NSG) sums[S + qn][lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < NQ) {
            const float total = simd_sum(sums[S + sg][lane]);
            if (lane == 0) inv[S + sg] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qn = 0; qn < NQ; ++qn) {
            const float iv = inv[S + qn];
            const device T16* gain = qn == 0 ? g0 : (qn == 1 ? g1 : g2);
            if (in_row) {
                for (uint i = 0; i < 4; ++i) {
                    const float w = static_cast<float>(gain[c4 + i]);
                    o0[(size_t(r) * NQ + qn) * D + c4 + i] = static_cast<OUT0>(static_cast<T16>(w * (out[qn][i] * iv)));
                }
            }
        }

// END _NORMS_NEW
