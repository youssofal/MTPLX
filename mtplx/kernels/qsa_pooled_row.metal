// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_pooled_row.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const int b = int(threadgroup_position_in_grid.y);
    threadgroup T normed_row[D];
    const int block_index = block[0];
    // The bank's capacity is read from its shape, so one build serves every
    // bank size.  When NUM_BLOCKS > 1, one simdgroup per y-group covers each
    // consecutive slot starting at clamp(block_index, 0, cap - NUM_BLOCKS).
    const int cap = int(pooled_shape[1]);
    const int base = max(0, min(block_index, cap - NUM_BLOCKS));
    const int blk = base + b;
    const int start = blk * RATIO;

    // The block's mean, per value, then its sum of squares in lane order.
    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw[(size_t)(start + r) * D + d]) + even;
            odd = float(raw[(size_t)(start + r + 1) * D + d]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw[(size_t)(start + r) * D + d]) + sum;
        }
#endif
        cand[i] = static_cast<T>(sum * MEAN_SCALE);
        const float f = float(cand[i]);
        squares += f * f;
    }
    // One simdgroup covers the row: its sum, then the sum of that one partial
    // with the idle partial slots (+0).
    const float first = simd_sum(squares);
    const float total = simd_sum(lane == 0 ? first : 0.0f);
    const float inv = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const T unit = static_cast<T>(float(cand[i]) * inv);
        normed_row[d] = gamma[d] * unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float position = float(start + delta[0]);
    const int eff_idx = (blk == cap - 1) ? max(block_index, blk) : blk;
    const bool completed = (eff_idx >= block_index) && (nb_total[0] > eff_idx);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        T value = normed_row[d];
        if (d < 2u * HALF) {
            const uint j = d < HALF ? d : d - HALF;
            const float angle = position * inv_freq[j];
#if POOL_AMP
            const float c = metal::precise::cos(angle) * amp[0];
            const float s = metal::precise::sin(angle) * amp[0];
#else
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
#endif
            // First half: x1 * cos + (-x2) * sin; second: x2 * cos + x1 * sin.
            const float a = float(normed_row[d]);
            const float b_val = d < HALF ? float(-normed_row[d + HALF]) : float(normed_row[j]);
#if POOL_ROTATION == 1
            const float rotated = metal::fma(a, c, b_val * s);
#elif POOL_ROTATION == 2
            const float rotated = metal::fma(b_val, s, a * c);
#else
            const float cos_part = a * c;
            const float sin_part = b_val * s;
            const float rotated = cos_part + sin_part;
#endif
            value = static_cast<T>(rotated);
        }
        row[(size_t)b * D + d] = completed ? value : pooled[(size_t)blk * D + d];
    }

// END _SOURCE

// MARK: - _BATCHED_SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y;
    threadgroup T normed_row[D];
    const int blk = block[(size_t)b * (size_t)block_strides[0]];
    const int start = blk * RATIO;
    const int raw_cap = int(raw_shape[1]);
    const int safe_start = max(0, min(start, max(0, raw_cap - RATIO)));
    const size_t raw_b_off = (size_t)b * (size_t)raw_strides[0];
    const size_t raw_t_stride = (size_t)raw_strides[1];
    const size_t raw_d_stride = (size_t)raw_strides[2];
    const size_t gamma_stride = (size_t)gamma_strides[0];
    const size_t freq_stride = (size_t)inv_freq_strides[0];

    // The block's mean, per value, then its sum of squares in lane order.
    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const size_t d_off = (size_t)d * raw_d_stride;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw[raw_b_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + even;
            odd = float(raw[raw_b_off + (size_t)(safe_start + r + 1) * raw_t_stride + d_off]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw[raw_b_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + sum;
        }
#endif
        cand[i] = static_cast<T>(sum * MEAN_SCALE);
        const float f = float(cand[i]);
        squares += f * f;
    }
    const float first = simd_sum(squares);
    const float total = simd_sum(lane == 0 ? first : 0.0f);
    const float inv = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const T unit = static_cast<T>(float(cand[i]) * inv);
        normed_row[d] = gamma[(size_t)d * gamma_stride] * unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if POOL_DELTA
    const int pos_i = start + delta[(size_t)b * (size_t)delta_strides[0]];
#else
    const int pos_i = start;
#endif
    const float position = float(pos_i);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        T value = normed_row[d];
        if (d < 2u * HALF) {
            const uint j = d < HALF ? d : d - HALF;
            const float angle = position * inv_freq[(size_t)j * freq_stride];
#if POOL_AMP
            const float c = metal::precise::cos(angle) * amp[0];
            const float s = metal::precise::sin(angle) * amp[0];
#else
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
#endif
            const float a = float(normed_row[d]);
            const float b_val = d < HALF ? float(-normed_row[d + HALF]) : float(normed_row[j]);
#if POOL_ROTATION == 1
            const float rotated = metal::fma(a, c, b_val * s);
#elif POOL_ROTATION == 2
            const float rotated = metal::fma(b_val, s, a * c);
#else
            const float cos_part = a * c;
            const float sin_part = b_val * s;
            const float rotated = cos_part + sin_part;
#endif
            value = static_cast<T>(rotated);
        }
        row[(size_t)b * (size_t)D + (size_t)d] = value;
    }

// END _BATCHED_SOURCE
