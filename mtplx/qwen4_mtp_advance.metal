// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_mtp_advance.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _k_norm_partial_rope_kernel.source

        const uint slot = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        if (slot >= ROWS * HK) {
            return;
        }
        const uint row = slot / HK;
        const uint kh = slot - row * HK;

        const device T* src = k
            + (size_t)row * (size_t)k_strides[1]
            + (size_t)kh * (size_t)k_strides[2];
        const size_t d_stride = (size_t)k_strides[3];
        const size_t nw_stride = (size_t)k_nw_strides[0];
        device T* dst = k_out + ((size_t)kh * ROWS + row) * HEAD_DIM;

        float square_sum = 0.0f;
        for (uint chunk = 0u; chunk < HEAD_DIM; chunk += 128u) {
            float acc = 0.0f;
            const uint lane_base = chunk + lane * 4u;
            if (d_stride == 1u) {
                for (uint i = 0u; i < 4u; ++i) {
                    const uint dim = lane_base + i;
                    if (dim < HEAD_DIM) {
                        const float v = float(src[dim]);
                        acc += v * v;
                    }
                }
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    const uint dim = lane_base + i;
                    if (dim < HEAD_DIM) {
                        const float v = float(src[(size_t)dim * d_stride]);
                        acc += v * v;
                    }
                }
            }
            square_sum += simd_sum(acc);
        }
        const float inv_rms = metal::precise::rsqrt(square_sum / float(HEAD_DIM) + RMS_EPS);
        const float position = float(pos_start[0] + (int)row);

        for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
            const T first_norm =
                k_nw[(size_t)pair * nw_stride] *
                static_cast<T>(float(src[(size_t)pair * d_stride]) * inv_rms);
            const T second_norm =
                k_nw[(size_t)(pair + HALF_ROTARY) * nw_stride] *
                static_cast<T>(float(src[(size_t)(pair + HALF_ROTARY) * d_stride]) * inv_rms);

            const float theta =
                position * float(inv_freq[(size_t)pair * inv_freq_strides[0]]);
            const float cosine = metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
            const float sine = metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;

            // Distinct fp32 products prevent FMA contraction drift on bf16/f16 cutoffs.
            const float first = float(first_norm);
            const float second = float(second_norm);
            const float fc = first * cosine;
            const float ss = second * sine;
            const float sc = second * cosine;
            const float fs = first * sine;
            dst[pair] = static_cast<T>(fc - ss);
            dst[pair + HALF_ROTARY] = static_cast<T>(sc + fs);
        }

        for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
            dst[dim] =
                k_nw[(size_t)dim * nw_stride] *
                static_cast<T>(float(src[(size_t)dim * d_stride]) * inv_rms);
        }
    
// END _k_norm_partial_rope_kernel.source
