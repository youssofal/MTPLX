// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_m4_rope.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ROTATE

    for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
        const float theta = position *
            float(inv_freq[(size_t)pair * inv_freq_strides[0]]);
        const float cosine =
            metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
        const float sine =
            metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;
        const float first = float(src[(size_t)pair * d_stride]);
        const float second =
            float(src[(size_t)(pair + HALF_ROTARY) * d_stride]);
        // Distinct fp32 products: the stock graph rounds both multiplies
        // before its add/subtract, and letting Metal contract this into an
        // FMA moves a handful of bf16 cutoff values.
        const float first_cosine = first * cosine;
        const float second_sine = second * sine;
        const float second_cosine = second * cosine;
        const float first_sine = first * sine;
        dst[pair] = static_cast<T>(first_cosine - second_sine);
        dst[pair + HALF_ROTARY] = static_cast<T>(second_cosine + first_sine);
    }

    // The pass-through half is a copy in the stock chain too (the third
    // operand of its concatenate), so this is exact by inspection.
    for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
        dst[dim] = src[(size_t)dim * d_stride];
    }

// END _ROTATE

// MARK: - _SOURCE_QK

    const uint unit = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint PER_ROW = HQ + HK;
    const uint row = unit / PER_ROW;
    const uint slot = unit - row * PER_ROW;

    // int32 first, then float: the stock chain is
    // (pos_start + arange(S)).astype(float32).
    const float position = float(pos_start[0] + int(row));

    device const T* src;
    device T* dst;
    size_t d_stride;
    if (slot < HQ) {
        src = q + (size_t)row * (size_t)q_strides[1]
                + (size_t)slot * (size_t)q_strides[2];
        dst = q_out + ((size_t)row * HQ + slot) * HEAD_DIM;
        d_stride = (size_t)q_strides[3];
    } else {
        const uint head = slot - HQ;
        src = k + (size_t)row * (size_t)k_strides[1]
                + (size_t)head * (size_t)k_strides[2];
        dst = k_out + ((size_t)row * HK + head) * HEAD_DIM;
        d_stride = (size_t)k_strides[3];
    }

// END _SOURCE_QK
