// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_flash_skip.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SRC

    constexpr int ELEMS_PER_LANE = HD / 32;

    const uint hq = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    const int t_total = params[0];            // valid kv length T
    const int tail_start = params[1];         // first tail token
    const int nsel = params[2];               // selected block count
    const int cap = params[3];                // kv allocation stride (dim2)

    threadgroup float q_s[HD];
    for (uint d = tid; d < (uint)HD; d += 256u) {
        q_s[d] = (float)q[hq * HD + d] * scale[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hkv = hq / GQA;
    device const T* kh = k + (size_t)hkv * (size_t)cap * HD;
    device const T* vh = v + (size_t)hkv * (size_t)cap * HD;

    float m = -3.0e38f;
    float l = 0.0f;
    float o[ELEMS_PER_LANE];
    for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = 0.0f;
    const uint dbase = lane * ELEMS_PER_LANE;

    // selected complete blocks, striped across the 8 simdgroups
    for (int bi = (int)sg; bi < nsel; bi += 8) {
        const int t0 = blocks[bi] * BLK;
        for (int j = 0; j < BLK; ++j) {
            const size_t t = (size_t)(t0 + j);
            float part = 0.0f;
            device const T* kr = kh + t * HD + dbase;
            for (int d = 0; d < ELEMS_PER_LANE; ++d) part += q_s[dbase + d] * (float)kr[d];
            const float s = simd_sum(part);
            const float mn = metal::max(m, s);
            const float c = metal::exp(m - mn);
            const float p = metal::exp(s - mn);
            l = l * c + p;
            device const T* vr = vh + t * HD + dbase;
            for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = o[d] * c + p * (float)vr[d];
            m = mn;
        }
    }
    // visible tail keys, same striping
    for (int t = tail_start + (int)sg; t < t_total; t += 8) {
        float part = 0.0f;
        device const T* kr = kh + (size_t)t * HD + dbase;
        for (int d = 0; d < ELEMS_PER_LANE; ++d) part += q_s[dbase + d] * (float)kr[d];
        const float s = simd_sum(part);
        const float mn = metal::max(m, s);
        const float c = metal::exp(m - mn);
        const float p = metal::exp(s - mn);
        l = l * c + p;
        device const T* vr = vh + (size_t)t * HD + dbase;
        for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = o[d] * c + p * (float)vr[d];
        m = mn;
    }

    // two-level merge across the 8 simdgroups
    threadgroup float m_tg[8];
    threadgroup float l_tg[8];
    threadgroup float o_tg[8 * HD];
    if (lane == 0) { m_tg[sg] = m; l_tg[sg] = l; }
    for (int d = 0; d < ELEMS_PER_LANE; ++d) o_tg[sg * HD + dbase + d] = o[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads stride output dims (1 pass for HD <= 256, 2 for 512)
    float M = m_tg[0];
    for (int s2 = 1; s2 < 8; ++s2) M = metal::max(M, m_tg[s2]);
    for (uint d = tid; d < (uint)HD; d += 256u) {
        float L = 0.0f;
        float acc = 0.0f;
        for (int s2 = 0; s2 < 8; ++s2) {
            const float w = metal::exp(m_tg[s2] - M);
            L += l_tg[s2] * w;
            acc += o_tg[s2 * HD + d] * w;
        }
        out[hq * HD + d] = (T)(acc / L);
    }

// END _SRC
