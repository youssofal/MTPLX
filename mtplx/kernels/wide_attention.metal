// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of wide_attention.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _scores.source

            const uint lane = thread_index_in_simdgroup;
            const uint col = (threadgroup_position_in_grid.x * SUBGROUPS + simdgroup_index_in_threadgroup)
                             * (32 / K_LANES) + lane / K_LANES;
            if (col >= N) return;
            const uint chunk = threadgroup_position_in_grid.y * VECS;
            const uint hk = threadgroup_position_in_grid.z;
            const uint k_lane = lane % K_LANES;
            const uint first = hk * GQA * ROWS + chunk;
            const float q_scale = float(scale);
            bool keep[VECS], any_visible = false;
            for (uint v = 0; v < VECS; ++v) {
                keep[v] = chunk + v < GQA * ROWS && visible[((chunk + v) % ROWS) * N + col];
                any_visible |= keep[v];
            }
            float acc[VECS] = {};
            if (any_visible) {
                for (uint i = k_lane * 4; i < D; i += K_LANES * 4) {
                    const device T *k = keys + (hk * N + col) * D + i;
                    const float4 w = float4(float(k[0]), float(k[1]), float(k[2]), float(k[3]));
                    for (uint v = 0; v < VECS; ++v) {
                        if (keep[v]) {
                            const device T *q = query + (first + v) * D + i;
                            const float4 x = float4(float(T(float(q[0]) * q_scale)), float(T(float(q[1]) * q_scale)),
                                                    float(T(float(q[2]) * q_scale)), float(T(float(q[3]) * q_scale)));
                            acc[v] += dot(w, x);
                        }
                    }
                }
                for (uint v = 0; v < VECS; ++v) {
                    for (ushort stride = K_LANES / 2; stride > 0; stride >>= 1)
                        acc[v] += simd_shuffle_down(acc[v], stride);
                }
            }
            if (k_lane == 0) {
                for (uint v = 0; v < VECS && chunk + v < GQA * ROWS; ++v)
                    scores[(first + v) * N + col] = keep[v] ? T(acc[v]) : Limits<T>::finite_min;
            }
        
// END _scores.source
