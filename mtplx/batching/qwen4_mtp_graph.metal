// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_mtp_graph.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _PAGED_SCATTER_INDICES_SOURCE

    const uint idx = thread_position_in_grid.x;
    if (idx >= (uint)(BATCH * H_KV * WIDTH)) {
        return;
    }
    const uint w = idx % (uint)WIDTH;
    const uint bh = idx / (uint)WIDTH;
    const uint h = bh % (uint)H_KV;
    const uint b = bh / (uint)H_KV;

    const int base_off = offsets[(size_t)b * (size_t)offsets_strides[0]];
    const int col = base_off + (int)w;
    const int lp = col / PAGE_SIZE;
    const int ip = col - lp * PAGE_SIZE;
    const int pid0 = write_pid_0[(size_t)b * (size_t)write_pid_0_strides[0]];
#if HAS_PID1
    const int base_lp = base_off / PAGE_SIZE;
    const int pid = (lp == base_lp) ? pid0 : write_pid_1[(size_t)b * (size_t)write_pid_1_strides[0]];
#else
    const int pid = pid0;
#endif

    kv_idx[(size_t)idx] = uint(((size_t)pid * (size_t)H_KV + (size_t)h) * (size_t)PAGE_SIZE + (size_t)ip);
    if (h == 0u) {
        raw_idx[(size_t)b * (size_t)WIDTH + (size_t)w] = uint((size_t)pid * (size_t)PAGE_SIZE + (size_t)ip);
        if (w == 0u) {
            const int blk = base_off / RATIO;
            const int bp = blk - (blk / BPP) * BPP;
            pool_idx[(size_t)b] = uint((size_t)pid0 * (size_t)BPP + (size_t)bp);
        }
    }

// END _PAGED_SCATTER_INDICES_SOURCE

// MARK: - _PAGED_POOLED_ROW_SOURCE

    const uint lane = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y;
    threadgroup T normed_row[D];
    const int pid = write_pid_0[(size_t)b * (size_t)write_pid_0_strides[0]];
    const int off = offsets[(size_t)b * (size_t)offsets_strides[0]];
    const int blk = off / RATIO;
    const int bp = blk - (blk / BPP) * BPP;
    const int start_in_page = bp * RATIO;
    const int start = blk * RATIO;
    const int page_cap = int(raw_pages_shape[1]);
    const int safe_start = max(0, min(start_in_page, max(0, page_cap - RATIO)));
    const size_t raw_p_off = (size_t)pid * (size_t)raw_pages_strides[0];
    const size_t raw_t_stride = (size_t)raw_pages_strides[1];
    const size_t raw_d_stride = (size_t)raw_pages_strides[2];
    const size_t gamma_stride = (size_t)gamma_strides[0];
    const size_t freq_stride = (size_t)inv_freq_strides[0];

    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const size_t d_off = (size_t)d * raw_d_stride;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw_pages[raw_p_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + even;
            odd = float(raw_pages[raw_p_off + (size_t)(safe_start + r + 1) * raw_t_stride + d_off]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw_pages[raw_p_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + sum;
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

// END _PAGED_POOLED_ROW_SOURCE

// MARK: - _packet_kernel.source

            const int b = int(thread_position_in_grid.x);
            if (b >= N) return;
            const int p = b * (W + 5);
            const int budget = meta[b * COLS], prior = meta[b * COLS + 1];
            if (budget <= 0) {
                keeps[b] = 0;
                packet[p] = 0;
                packet[p + 1] = 0;
                packet[p + 2] = 0;
                packet[p + 3] = -1;
                packet[p + 4] = -1;
                for (int j = 0; j < W; ++j) packet[p + 5 + j] = -1;
                positions[4 * b] = 0;
                positions[4 * b + 1] = cursor[4 * b + 1];
                positions[4 * b + 2] = cursor[4 * b + 2];
                positions[4 * b + 3] = cursor[4 * b + 3];
                return;
            }
            const int raw = accepted[b], limit = min(budget, raw + 1);
            int count = 0;
            for (int j = 0; j < W; ++j) {
                int token = -1;
                if (j == count && j < limit) {
                    token = prior && j == raw ? sampled[b] : ids[b * W + j + prior];
                    for (int i = 2; i < COLS; ++i)
                        if (token == meta[b * COLS + i]) token = -1;
                    if (token >= 0) ++count;
                }
                packet[p + 5 + j] = token;
            }
            const int keep = 1 + min(raw, max(0, count + prior - 1));
            keeps[b] = keep;
            packet[p] = raw;
            packet[p + 1] = keep;
            packet[p + 2] = count;
            packet[p + 3] = count < limit ? 1 : (count == budget ? 2 : 0);
            packet[p + 4] = sampled[b];
            positions[4 * b] = sampled[b];
            positions[4 * b + 1] = cursor[4 * b + 1] + keep;
            positions[4 * b + 2] = cursor[4 * b + 2] + (W == 1 ? 0 : keep);
            positions[4 * b + 3] = cursor[4 * b + 3];
        
// END _packet_kernel.source
