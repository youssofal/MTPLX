// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_gated_norm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _RMS_NORM_GATED_SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const uint vec_idx = thread_position_in_grid.y;
    const uint n_vecs = uint(x_shape[0]);
    if (vec_idx >= n_vecs) {
        return;
    }
    const size_t base = size_t(vec_idx) * size_t(HEAD_DIM);
    const float eps = as_type<float>(uint(EPS_BITS));

    if constexpr (HEAD_DIM == 128) {
        float fx[4];
        float ss = 0.0f;
        const uint j0 = lane * 4u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float v = float(x[base + j0 + k]);
            fx[k] = v;
            ss += v * v;
        }
        const float inv_rms = metal::precise::rsqrt(simd_sum(ss) / float(HEAD_DIM) + eps);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint j = j0 + k;
            const float g = gate_table[as_type<ushort>(gate[base + j])];
            const float normed = float(NormT(fx[k] * inv_rms) * NormT(weight[j]));
            out[base + j] = OutT(g * normed);
        }
    } else {
        // Match stock MLX single-row rms_norm reduction order for general Dv
        // (e.g. Dv=64, 96, 192, 256, 512): virtual lanes of 4 consecutive
        // elements summed in order, simd_sum per 32 virtual lanes (128 elems),
        // then simd_sum over the virtual-simdgroup partial sums, followed by
        // IEEE division by HEAD_DIM and precise rsqrt.
        constexpr uint n_chunks = (uint(HEAD_DIM) + 3u) / 4u;
        constexpr uint n_sg = (n_chunks + 31u) / 32u;
        float sg_acc = 0.0f;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            const uint j0 = (sg * 32u + lane) * 4u;
            float local_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = j0 + k;
                if (j < uint(HEAD_DIM)) {
                    const float v = float(x[base + j]);
                    local_ss += v * v;
                }
            }
            const float sg_sum = simd_sum(local_ss);
            if (n_sg <= 32u) {
                if (lane == sg) {
                    sg_acc = sg_sum;
                }
            } else {
                sg_acc += (lane == 0u ? sg_sum : 0.0f);
            }
        }
        const float total_ss = simd_sum(sg_acc);
        const float inv_rms = metal::precise::rsqrt(total_ss / float(HEAD_DIM) + eps);
        for (uint sg = 0u; sg < n_sg; ++sg) {
            const uint j0 = (sg * 32u + lane) * 4u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = j0 + k;
                if (j < uint(HEAD_DIM)) {
                    const float v = float(x[base + j]);
                    const float g = gate_table[as_type<ushort>(gate[base + j])];
                    const float normed = float(NormT(v * inv_rms) * NormT(weight[j]));
                    out[base + j] = OutT(g * normed);
                }
            }
        }
    }

// END _RMS_NORM_GATED_SOURCE
