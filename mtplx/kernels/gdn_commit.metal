// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_commit.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per q/k channel
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t KS = (size_t)krow_strides[0];
    const size_t VS = (size_t)vrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];        // the flat states' steps: 1 for every
    const size_t DS = (size_t)dstate_strides[0];       // state a layer writes (see replay_step)

    threadgroup float decay[KEEP];
    threadgroup float beta[KEEP];

    // ---- the conv window after the kept rows: stream(t) is window row t
    //      for t < 3, else kept row t - 3 ----
    #define GDN_STREAM(t, g) ((t) < 3 ? state[(size_t)((t) * C + (g)) * SS] : xnew[(size_t)((t) - 3) * XS + (g)])
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[0 * C + g] = GDN_STREAM(KEEP + 0, g);
            state_out[1 * C + g] = GDN_STREAM(KEEP + 1, g);
            state_out[2 * C + g] = GDN_STREAM(KEEP + 2, g);
        }
    }
    #undef GDN_STREAM
    // the two gates of each kept row, one thread a row
    if (tid < (uint)KEEP) {
        const T a = arow[(size_t)tid * AS + hv];
        const T b = brow[(size_t)tid * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(b)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence over the kept rows: a simdgroup owns state rows
    //      sg, sg + NSG, ...; a lane owns four consecutive key columns ----
    float kr[KEEP][4];
    for (int t = 0; t < KEEP; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = (float)krow[(size_t)t * KS + hk * (uint)HD + 4u * lane + (uint)i];
        }
    }
    for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
        const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
        float st[4];
        const auto drow = dstate + srow * DS;          // this lane's four columns, DS apart
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(drow[(size_t)i * DS]);
        }
        for (int t = 0; t < KEEP; ++t) {
            const float g_t = decay[t];
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] * g_t;
                kv_mem += st[i] * kr[t][i];
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = ((float)vrow[(size_t)t * VS + hv * (uint)HD + dv] - kv_mem) * beta[t];

            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] + kr[t][i] * delta;
            }
        }
        for (int i = 0; i < 4; ++i) {
            dstate_out[srow + i] = static_cast<StT>(st[i]);
        }
    }

// END _SOURCE
