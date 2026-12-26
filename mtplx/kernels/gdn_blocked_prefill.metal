// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_blocked_prefill.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Ported from omlx (jundot/omlx, omlx/custom_kernels/qwen35_prefill/gdn.py,
// kernel S / ``gated_delta_blocked_seq``, v0.5.4rc1, Apache-2.0). The algorithm
// is the exact mlx-lm sequential recurrence, restructured for Apple-GPU memory
// traffic:

// MARK: - _KERNEL_S_SRC

    constexpr int TB = 32;                             // time block
    constexpr int DB = 32;                             // dv rows per threadgroup
    const int tid = thread_position_in_threadgroup.x;  // 0..255
    const int blk = threadgroup_position_in_grid.x;    // Dv/DB block
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int hk  = hv / (Hv / Hk);
    const int dv0 = blk * DB;

    // thread -> (dv row, 16-wide d segment); 8 threads per dv row, all in
    // the same simdgroup (lane = (dv%4)*8 + seg).
    const int dv  = tid / 8;            // 0..31
    const int seg = tid % 8;            // 0..7
    const int d0  = seg * 16;

    threadgroup InT k_s[TB][Dk + 8];
    threadgroup InT q_s[TB][Dk + 8];
    threadgroup InT v_s[TB][DB + 8];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    const size_t krow = (size_t)Hk * Dk;

    // state fragment in registers: [dv0+dv][d0..d0+16]
    float4 st[4];
    {
        const device float4* S_in = (const device float4*)(
            state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
        for (int i = 0; i < 4; ++i) st[i] = S_in[i];
    }

    device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tt = min(TB, T - t0);
        // cooperative staging (coalesced): k/q rows, v slice, g/beta
        for (int p = tid; p < tt * Dk; p += 256) {
            const int r = p / Dk, d = p % Dk;
            k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
            q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
        }
        for (int p = tid; p < tt * DB; p += 256) {
            const int r = p / DB, d = p % DB;
            v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
        }
        for (int p = tid; p < tt; p += 256) {
            g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
            b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < tt; ++t) {
            const float gt = g_s[t];
            const float bt = b_s[t];
            const threadgroup vec<InT,4>* k4 =
                (const threadgroup vec<InT,4>*)&k_s[t][d0];
            const threadgroup vec<InT,4>* q4 =
                (const threadgroup vec<InT,4>*)&q_s[t][d0];
            float4 kf[4];
            for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
            // kv_mem = (g*state) . k ; decay applied to state first
            float4 p4 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] *= gt;
                p4 += st[i] * kf[i];
            }
            float part = p4.x + p4.y + p4.z + p4.w;
            // reduce across the 8 segment-threads of this dv row
            part += simd_shuffle_down(part, 4);
            part += simd_shuffle_down(part, 2);
            part += simd_shuffle_down(part, 1);
            const float kv_mem = simd_shuffle(part, (tid % 32) / 8 * 8);
            const float delta = ((float)v_s[t][dv] - kv_mem) * bt;

            float4 o4 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] += kf[i] * delta;
                o4 += st[i] * float4(q4[i]);
            }
            float out = o4.x + o4.y + o4.z + o4.w;
            out += simd_shuffle_down(out, 4);
            out += simd_shuffle_down(out, 2);
            out += simd_shuffle_down(out, 1);
            if (seg == 0) {
                y_base[(size_t)(t0 + t) * Hv * Dv + dv] = (InT)out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        device float4* S_out = (device float4*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
        for (int i = 0; i < 4; ++i) S_out[i] = st[i];
    }

// END _KERNEL_S_SRC

// MARK: - _KERNEL_PIPELINED_SRC

    constexpr int TB = 12;                             // time block
    constexpr int DB = 16;                             // dv rows per threadgroup
    constexpr int NT = 128;                            // threads per threadgroup
    const int tid = thread_position_in_threadgroup.x;  // 0..127
    const int blk = threadgroup_position_in_grid.x;    // Dv/DB block
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int hk  = hv / (Hv / Hk);
    const int dv0 = blk * DB;

    // 8 threads per dv-row inside one simdgroup (4 dv-rows per simdgroup).
    const int dv_local = tid >> 3;                     // 0..15
    const int seg      = tid & 7;                      // 0..7
    const int d0       = seg * 16;

    // Coalesced vec4 loader coordinates for 12 x 128 k/q blocks (32 lanes/row x 4 rows).
    const int row_grp = tid >> 5;                      // 0..3
    const int col4    = (tid & 31) * 4;                // 0, 4, ..., 124

    // Threadgroup staging buffers (7.8 KB bf16/fp16, 13.9 KB fp32).
    alignas(16) threadgroup InT   k_buf[TB * Dk];
    alignas(16) threadgroup InT   q_buf[TB * Dk];
    threadgroup float v_buf[TB * DB];
    threadgroup float g_buf[TB];
    threadgroup float b_buf[TB];
    threadgroup float y_buf[TB * DB];

    const size_t krow = (size_t)Hk * Dk;
    const size_t vrow = (size_t)Hv * Dv;
    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    device InT*       y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

    // Recurrent state fragment in registers: 16 fp32 elements as 8 float2 pairs.
    float2 st[8];
    {
        const device float2* S_in = (const device float2*)(
            state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv_local) * Dk + d0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) st[i] = S_in[i];
    }

    const int n_full = T / TB;
    const int t_rem  = n_full * TB;
    const int rem    = T - t_rem;

    if (n_full > 0) {
        // Prologue: stage block 0 into threadgroup memory.
        #pragma clang loop unroll(full)
        for (int p = 0; p < 3; ++p) {
            const int r = p * 4 + row_grp;
            *(threadgroup vec<InT, 4>*)(k_buf + r * Dk + col4) =
                *(const device vec<InT, 4>*)(k_base + (size_t)r * krow + col4);
            *(threadgroup vec<InT, 4>*)(q_buf + r * Dk + col4) =
                *(const device vec<InT, 4>*)(q_base + (size_t)r * krow + col4);
        }
        v_buf[tid] = float(v_base[(size_t)(tid >> 4) * vrow + (tid & 15)]);
        if (tid < 64) {
            v_buf[128 + tid] = float(v_base[(size_t)(8 + (tid >> 4)) * vrow + (tid & 15)]);
        }
        if (tid < TB) {
            const size_t g_idx = ((size_t)b * T + tid) * Hv + hv;
            g_buf[tid] = float(g[g_idx]);
            b_buf[tid] = float(beta[g_idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int blk_i = 0; blk_i < n_full; ++blk_i) {
            const int t0 = blk_i * TB;
            const bool has_next = (blk_i + 1) < n_full;

            // Software prefetch next full block into thread-private registers
            // so device latency overlaps the 12 unrolled FMA steps below.
            vec<InT, 4> pk[3];
            vec<InT, 4> pq[3];
            float pv0 = 0.0f;
            float pv1 = 0.0f;
            float pg  = 0.0f;
            float pb  = 0.0f;
            if (has_next) {
                const int tn = t0 + TB;
                #pragma clang loop unroll(full)
                for (int p = 0; p < 3; ++p) {
                    const int r = p * 4 + row_grp;
                    pk[p] = *(const device vec<InT, 4>*)(k_base + (size_t)(tn + r) * krow + col4);
                    pq[p] = *(const device vec<InT, 4>*)(q_base + (size_t)(tn + r) * krow + col4);
                }
                pv0 = float(v_base[(size_t)(tn + (tid >> 4)) * vrow + (tid & 15)]);
                if (tid < 64) {
                    pv1 = float(v_base[(size_t)(tn + 8 + (tid >> 4)) * vrow + (tid & 15)]);
                }
                if (tid < TB) {
                    const size_t g_idx = ((size_t)b * T + tn + tid) * Hv + hv;
                    pg = float(g[g_idx]);
                    pb = float(beta[g_idx]);
                }
            }

            // 3 groups x 4 tokens = 12 unrolled recurrence steps.
            #pragma clang loop unroll(full)
            for (int grp = 0; grp < 3; ++grp) {
                float4 o_part = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int sub = 0; sub < 4; ++sub) {
                    const int t = grp * 4 + sub;
                    const float gt = g_buf[t];
                    const float bt = b_buf[t];
                    const threadgroup vec<InT, 2>* k2 =
                        (const threadgroup vec<InT, 2>*)(k_buf + t * Dk + d0);
                    const threadgroup vec<InT, 2>* q2 =
                        (const threadgroup vec<InT, 2>*)(q_buf + t * Dk + d0);

                    float2 kf[8];
                    float2 kv_acc = float2(0.0f);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) {
                        kf[i] = float2(k2[i]);
                        st[i] *= gt;
                        kv_acc = fma(st[i], kf[i], kv_acc);
                    }
                    float kv_mem = kv_acc.x + kv_acc.y;
                    kv_mem += simd_shuffle_xor(kv_mem, ushort(4));
                    kv_mem += simd_shuffle_xor(kv_mem, ushort(2));
                    kv_mem += simd_shuffle_xor(kv_mem, ushort(1));

                    const float delta = (v_buf[t * DB + dv_local] - kv_mem) * bt;

                    float2 o_acc = float2(0.0f);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) {
                        st[i] = fma(kf[i], delta, st[i]);
                        o_acc = fma(st[i], float2(q2[i]), o_acc);
                    }
                    o_part[sub] = o_acc.x + o_acc.y;
                }
                o_part += simd_shuffle_xor(o_part, ushort(4));
                o_part += simd_shuffle_xor(o_part, ushort(2));
                o_part += simd_shuffle_xor(o_part, ushort(1));
                if (seg == 0) {
                    const int t_base = grp * 4;
                    y_buf[(t_base + 0) * DB + dv_local] = o_part.x;
                    y_buf[(t_base + 1) * DB + dv_local] = o_part.y;
                    y_buf[(t_base + 2) * DB + dv_local] = o_part.z;
                    y_buf[(t_base + 3) * DB + dv_local] = o_part.w;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Coalesced vec4 writeback of the 12 x 16 output tile (48 vec4s).
            if (tid < 48) {
                const int yr = tid >> 2;
                const int yd = (tid & 3) * 4;
                const int yb = yr * DB + yd;
                *(device vec<InT, 4>*)(y_base + (size_t)(t0 + yr) * vrow + yd) =
                    vec<InT, 4>(
                        (InT)y_buf[yb + 0],
                        (InT)y_buf[yb + 1],
                        (InT)y_buf[yb + 2],
                        (InT)y_buf[yb + 3]);
            }

            if (has_next) {
                #pragma clang loop unroll(full)
                for (int p = 0; p < 3; ++p) {
                    const int r = p * 4 + row_grp;
                    *(threadgroup vec<InT, 4>*)(k_buf + r * Dk + col4) = pk[p];
                    *(threadgroup vec<InT, 4>*)(q_buf + r * Dk + col4) = pq[p];
                }
                v_buf[tid] = pv0;
                if (tid < 64) {
                    v_buf[128 + tid] = pv1;
                }
                if (tid < TB) {
                    g_buf[tid] = pg;
                    b_buf[tid] = pb;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Remainder tail (0 < rem < 12).
    if (rem > 0) {
        for (int p = tid; p < rem * (Dk / 4); p += NT) {
            const int r = p / (Dk / 4);
            const int c4 = (p % (Dk / 4)) * 4;
            *(threadgroup vec<InT, 4>*)(k_buf + r * Dk + c4) =
                *(const device vec<InT, 4>*)(k_base + (size_t)(t_rem + r) * krow + c4);
            *(threadgroup vec<InT, 4>*)(q_buf + r * Dk + c4) =
                *(const device vec<InT, 4>*)(q_base + (size_t)(t_rem + r) * krow + c4);
        }
        for (int p = tid; p < rem * DB; p += NT) {
            const int r = p / DB;
            const int d = p % DB;
            v_buf[r * DB + d] = float(v_base[(size_t)(t_rem + r) * vrow + d]);
        }
        if (tid < rem) {
            const size_t g_idx = ((size_t)b * T + t_rem + tid) * Hv + hv;
            g_buf[tid] = float(g[g_idx]);
            b_buf[tid] = float(beta[g_idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < rem; ++t) {
            const float gt = g_buf[t];
            const float bt = b_buf[t];
            const threadgroup vec<InT, 2>* k2 =
                (const threadgroup vec<InT, 2>*)(k_buf + t * Dk + d0);
            const threadgroup vec<InT, 2>* q2 =
                (const threadgroup vec<InT, 2>*)(q_buf + t * Dk + d0);

            float2 kf[8];
            float2 kv_acc = float2(0.0f);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                kf[i] = float2(k2[i]);
                st[i] *= gt;
                kv_acc = fma(st[i], kf[i], kv_acc);
            }
            float kv_mem = kv_acc.x + kv_acc.y;
            kv_mem += simd_shuffle_xor(kv_mem, ushort(4));
            kv_mem += simd_shuffle_xor(kv_mem, ushort(2));
            kv_mem += simd_shuffle_xor(kv_mem, ushort(1));

            const float delta = (v_buf[t * DB + dv_local] - kv_mem) * bt;

            float2 o_acc = float2(0.0f);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                st[i] = fma(kf[i], delta, st[i]);
                o_acc = fma(st[i], float2(q2[i]), o_acc);
            }
            float out = o_acc.x + o_acc.y;
            out += simd_shuffle_xor(out, ushort(4));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(1));
            if (seg == 0) {
                y_base[(size_t)(t_rem + t) * vrow + dv_local] = (InT)out;
            }
        }
    }

    {
        device float2* S_out = (device float2*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv_local) * Dk + d0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) S_out[i] = st[i];
    }

// END _KERNEL_PIPELINED_SRC
