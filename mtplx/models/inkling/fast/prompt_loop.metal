// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_loop.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _RMS

inline float mtplx_sq4(float4 v) {
    float acc = 0.0f;
    acc += v.x * v.x;
    acc += v.y * v.y;
    acc += v.z * v.z;
    acc += v.w * v.w;
    return acc;
}

inline float mtplx_rms_finish(const threadgroup float (*totals)[32], uint slot, uint lane,
                              uint ng, uint width, float eps) {
    const float total = simd_sum(lane < ng ? totals[slot][lane] : 0.0f);
    return metal::precise::rsqrt(total / float(width) + eps);
}

template <typename E>
inline float4 mtplx_load4_f32(const device E* row, uint col, uint width) {
    if (col + 4u <= width) {
        const vec<E, 4> v = *reinterpret_cast<const device vec<E, 4>*>(row + col);
        return float4(float(v.x), float(v.y), float(v.z), float(v.w));
    }
    float4 out = float4(0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        if (col + i < width)
            out[i] = float(row[col + i]);
    }
    return out;
}

template <typename O>
inline void mtplx_store4_norm(device O* dst, uint col, uint width, float4 v, float inv) {
    if (col + 4u <= width) {
        const vec<O, 4> out(
            static_cast<O>(1.0f * (v.x * inv)),
            static_cast<O>(1.0f * (v.y * inv)),
            static_cast<O>(1.0f * (v.z * inv)),
            static_cast<O>(1.0f * (v.w * inv)));
        *reinterpret_cast<device vec<O, 4>*>(dst + col) = out;
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            if (col + i < width)
                dst[col + i] = static_cast<O>(1.0f * (v[i] * inv));
        }
    }
}

// END _RMS

// MARK: - CONTROLLER_INPUTS

    // One threadgroup (TPG <= 256 threads) a row: source SRC of x (rows, NS, D) and message MSG
    // of msg (rows, NM, D), both float32, into mixed (rows, 2D) in the down product's type M.
    // Coalesced float4 loads, coalesced vec<M,4> stores, 1 barrier total, bit-identical to MLX rms_norm.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[2][32];
    const device float* x_row = x + (size_t(r) * NS + SRC) * D;
    const device float* m_row = msg + (size_t(r) * NM + MSG) * D;
    float4 xv[CHUNKS];
    float4 mv[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            xv[k] = mtplx_load4_f32(x_row, col, uint(D));
            mv[k] = mtplx_load4_f32(m_row, col, uint(D));
            const float sx = simd_sum(mtplx_sq4(xv[k]));
            const float sm = simd_sum(mtplx_sq4(mv[k]));
            if (lane == 0u) {
                totals[0][g] = sx;
                totals[1][g] = sm;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float eps = as_type<float>(uint(EPS));
    const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
    const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
    device M* dst_x = mixed + size_t(r) * (2u * uint(D));
    device M* dst_m = dst_x + uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            mtplx_store4_norm(dst_x, col, uint(D), xv[k], inv_x);
            mtplx_store4_norm(dst_m, col, uint(D), mv[k], inv_m);
        }
    }

// END CONTROLLER_INPUTS

// MARK: - CONTROLLER_RMS_INV

    // One threadgroup (TPG <= 256 threads) a row: exact reciprocal RMS (inv_x, inv_m) of source SRC
    // of x (rows, NS, D) and message MSG of msg (rows, NM, D), both float32, into inv (rows, 2) float32.
    // Coalesced float4 loads, 1 barrier total, zero register retention across the barrier, bit-identical
    // to MLX rms_single_row.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[2][32];
    const device float* x_row = x + (size_t(r) * uint(NS) + uint(SRC)) * uint(D);
    const device float* m_row = msg + (size_t(r) * uint(NM) + uint(MSG)) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            const float4 xv = mtplx_load4_f32(x_row, col, uint(D));
            const float4 mv = mtplx_load4_f32(m_row, col, uint(D));
            const float sx = simd_sum(mtplx_sq4(xv));
            const float sm = simd_sum(mtplx_sq4(mv));
            if (lane == 0u) {
                totals[0][g] = sx;
                totals[1][g] = sm;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float eps = as_type<float>(uint(EPS));
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        if (lane == 0u)
            *reinterpret_cast<device float2*>(inv + size_t(r) * 2u) = float2(inv_x, inv_m);
    }

// END CONTROLLER_RMS_INV

// MARK: - CONTROLLER_MIX

    // One thread a value: (1 - tanh(forget)) * x + tanh(gain) * message, each operation rounded on its own.
    const uint at = thread_position_in_grid.x;
    const uint total = uint(forget_shape[0]) * uint(D);
    if (at >= total)
        return;
    const uint r = at / uint(D);
    const uint c = at % uint(D);
    const float t1 = metal::precise::tanh(forget[at]);
    const float a = 1.0f - t1;
    const float b = a * x[(size_t(r) * NS + SRC) * D + c];
    const float t2 = metal::precise::tanh(gain[at]);
    const float m = t2 * msg[(size_t(r) * NM + MSG) * D + c];
    h[at] = b + m;

// END CONTROLLER_MIX

// MARK: - CONTROLLER_FG_MIX

    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint RANK = 64;
    const uint rows = uint(state_shape[0]);
    const uint row0 = threadgroup_position_in_grid.y * BM;
    const uint col0 = threadgroup_position_in_grid.x * BN;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_r = (sg >> 1) * 16;
    const uint sg_c = (sg & 1) * 32;

    threadgroup float st_tile[BM * RANK];    // 8 KB: [32, 64]
    threadgroup float w_tile[BK * BN];       // 8 KB: [32, 64] transposed weights, later gain tile [32, 64]
    threadgroup float f_out[BM * BN];        // 8 KB: [32, 64] forget tile

    // Stage state[row0..row0+31, 0..63] once for both forget and gain products.
    for (uint i = tid; i < BM * RANK; i += 128) {
        const uint lr = i / RANK;
        const uint lk = i % RANK;
        const uint gr = row0 + lr;
        st_tile[i] = gr < rows ? static_cast<float>(state[size_t(gr) * RANK + lk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 f_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            f_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(fw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(f_acc[0][c], a0, b, f_acc[0][c]);
                simdgroup_multiply_accumulate(f_acc[1][c], a1, b, f_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(f_acc[r][c], f_out + (sg_r + r * 8) * BN + sg_c + c * 8, BN);

    simdgroup_float8x8 g_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            g_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(gw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(g_acc[0][c], a0, b, g_acc[0][c]);
                simdgroup_multiply_accumulate(g_acc[1][c], a1, b, g_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(g_acc[r][c], w_tile + (sg_r + r * 8) * BN + sg_c + c * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 128) {
        const uint lr = i / BN;
        const uint lc = i % BN;
        const uint gr = row0 + lr;
        if (gr < rows) {
            const uint gc = col0 + lc;
            const float t1 = metal::precise::tanh(f_out[i]);
            const float a = 1.0f - t1;
            const float b = a * x[(size_t(gr) * NS + SRC) * D + gc];
            const float t2 = metal::precise::tanh(w_tile[i]);
            const float m = t2 * msg[(size_t(gr) * NM + MSG) * D + gc];
            h[size_t(gr) * D + gc] = b + m;
        }
    }

// END CONTROLLER_FG_MIX

// MARK: - INPUT_NORMS

    // One threadgroup (TPG <= 256 threads) a row and source: source s normed with its gain gs into
    // outs (the stream's type T). The sources are h0, h1, h2 ((rows, D) float32 each) or, PACKED,
    // the NS rows of h0 ((rows, NS, D)). Coalesced float4/vec4 loads & stores, 1 barrier, bit-exact.
    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint r = threadgroup_position_in_grid.x / uint(NS);
    const uint s = threadgroup_position_in_grid.x % uint(NS);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float totals[1][32];
    const auto src = PACKED ? h0 + size_t(s) * D : (s == 0u ? h0 : s == 1u ? h1 : h2);
    const size_t stride = PACKED ? size_t(NS) * D : size_t(D);
    const auto src_row = src + size_t(r) * stride;
    float4 v[CHUNKS];
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            v[k] = mtplx_load4_f32(src_row, col, uint(D));
            const float acc = simd_sum(mtplx_sq4(v[k]));
            if (lane == 0u)
                totals[0][g] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), as_type<float>(uint(EPS)));
    const auto gain = s == 0u ? g0 : s == 1u ? g1 : g2;
    device T* dst_row = (s == 0u ? out0 : s == 1u ? out1 : out2) + size_t(r) * uint(D);
    for (uint k = 0u; k < CHUNKS; ++k) {
        const uint g = sg + k * NSG;
        if (g < NG) {
            const uint col = g * 128u + lane * 4u;
            if (col + 4u <= uint(D)) {
                const float4 gv = mtplx_load4_f32(gain, col, uint(D));
                const vec<T, 4> out(
                    static_cast<T>(gv.x * (v[k].x * inv)),
                    static_cast<T>(gv.y * (v[k].y * inv)),
                    static_cast<T>(gv.z * (v[k].z * inv)),
                    static_cast<T>(gv.w * (v[k].w * inv)));
                *reinterpret_cast<device vec<T, 4>*>(dst_row + col) = out;
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    if (col + i < uint(D))
                        dst_row[col + i] = static_cast<T>(static_cast<float>(gain[col + i]) * (v[k][i] * inv));
                }
            }
        }
    }

// END INPUT_NORMS

// MARK: - CONTROLLER_INPUTS_3

    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    threadgroup float totals[4][32];
    if (NS == 1) {
        const uint r = threadgroup_position_in_grid.x;
        const device float* x_row = x + size_t(r) * uint(D);
        const device float* msg_base = msg + size_t(r) * uint(NM) * uint(D);
        const device float* msg0 = msg_base;
        const device float* msg1 = msg_base + uint(D);
        const device float* msg2 = msg_base + 2u * uint(D);
        device M* dst0 = m0 + size_t(r) * (2u * uint(D));
        device M* dst1 = m1 + size_t(r) * (2u * uint(D));
        device M* dst2 = m2 + size_t(r) * (2u * uint(D));
        float4 av[CHUNKS];
        float4 bv[CHUNKS];
        // Phase 1: shared x + msg[0] -> totals[0..1], 1 barrier -> store x to m0/m1/m2 & msg[0] to m0.
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                av[k] = mtplx_load4_f32(x_row, col, uint(D));
                bv[k] = mtplx_load4_f32(msg0, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(av[k]));
                const float sm0 = simd_sum(mtplx_sq4(bv[k]));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m0 = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                if (col + 4u <= uint(D)) {
                    const vec<M, 4> ox(
                        static_cast<M>(1.0f * (av[k].x * inv_x)),
                        static_cast<M>(1.0f * (av[k].y * inv_x)),
                        static_cast<M>(1.0f * (av[k].z * inv_x)),
                        static_cast<M>(1.0f * (av[k].w * inv_x)));
                    *reinterpret_cast<device vec<M, 4>*>(dst0 + col) = ox;
                    *reinterpret_cast<device vec<M, 4>*>(dst1 + col) = ox;
                    *reinterpret_cast<device vec<M, 4>*>(dst2 + col) = ox;
                } else {
                    for (uint i = 0u; i < 4u; ++i) {
                        if (col + i < uint(D)) {
                            const M ox = static_cast<M>(1.0f * (av[k][i] * inv_x));
                            dst0[col + i] = ox;
                            dst1[col + i] = ox;
                            dst2[col + i] = ox;
                        }
                    }
                }
                mtplx_store4_norm(dst0 + uint(D), col, uint(D), bv[k], inv_m0);
            }
        }
        // Phase 2: msg[1] + msg[2] -> disjoint totals[2..3] (no WAR barrier needed!), 1 barrier -> store.
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                av[k] = mtplx_load4_f32(msg1, col, uint(D));
                bv[k] = mtplx_load4_f32(msg2, col, uint(D));
                const float sm1 = simd_sum(mtplx_sq4(av[k]));
                const float sm2 = simd_sum(mtplx_sq4(bv[k]));
                if (lane == 0u) {
                    totals[2][g] = sm1;
                    totals[3][g] = sm2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_m1 = mtplx_rms_finish(totals, 2u, lane, NG, uint(D), eps);
        const float inv_m2 = mtplx_rms_finish(totals, 3u, lane, NG, uint(D), eps);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                mtplx_store4_norm(dst1 + uint(D), col, uint(D), av[k], inv_m1);
                mtplx_store4_norm(dst2 + uint(D), col, uint(D), bv[k], inv_m2);
            }
        }
    } else {
        const uint g_id = threadgroup_position_in_grid.x;
        const uint r = g_id / 3u;
        const uint c = g_id % 3u;
        const device float* x_row = x + (size_t(r) * NS + c) * D;
        const device float* m_row = msg + (size_t(r) * NM + c) * D;
        float4 xv[CHUNKS];
        float4 mv[CHUNKS];
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                xv[k] = mtplx_load4_f32(x_row, col, uint(D));
                mv[k] = mtplx_load4_f32(m_row, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(xv[k]));
                const float sm = simd_sum(mtplx_sq4(mv[k]));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
        const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
        device M* dst = (c == 0u ? m0 : (c == 1u ? m1 : m2)) + size_t(r) * (2u * uint(D));
        device M* dst_m = dst + uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                mtplx_store4_norm(dst, col, uint(D), xv[k], inv_x);
                mtplx_store4_norm(dst_m, col, uint(D), mv[k], inv_m);
            }
        }
    }

// END CONTROLLER_INPUTS_3

// MARK: - CONTROLLER_RMS_INV_3

    constexpr uint NG = (uint(D) + 127u) / 128u;
    constexpr uint NSG = uint(TPG) / 32u;
    constexpr uint CHUNKS = (NG + NSG - 1u) / NSG;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const float eps = as_type<float>(uint(EPS));
    threadgroup float totals[4][32];
    if (NS == 1) {
        const uint r = threadgroup_position_in_grid.x;
        const device float* x_row = x + size_t(r) * uint(D);
        const device float* msg_base = msg + size_t(r) * uint(NM) * uint(D);
        const device float* msg0 = msg_base;
        const device float* msg1 = msg_base + uint(D);
        const device float* msg2 = msg_base + 2u * uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                const float4 vx = mtplx_load4_f32(x_row, col, uint(D));
                const float4 vm0 = mtplx_load4_f32(msg0, col, uint(D));
                const float4 vm1 = mtplx_load4_f32(msg1, col, uint(D));
                const float4 vm2 = mtplx_load4_f32(msg2, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(vx));
                const float sm0 = simd_sum(mtplx_sq4(vm0));
                const float sm1 = simd_sum(mtplx_sq4(vm1));
                const float sm2 = simd_sum(mtplx_sq4(vm2));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm0;
                    totals[2][g] = sm1;
                    totals[3][g] = sm2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
            const float inv_m0 = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
            const float inv_m1 = mtplx_rms_finish(totals, 2u, lane, NG, uint(D), eps);
            const float inv_m2 = mtplx_rms_finish(totals, 3u, lane, NG, uint(D), eps);
            if (lane == 0u) {
                device float* dst = inv + size_t(r) * 6u;
                *reinterpret_cast<device float2*>(dst + 0u) = float2(inv_x, inv_m0);
                *reinterpret_cast<device float2*>(dst + 2u) = float2(inv_x, inv_m1);
                *reinterpret_cast<device float2*>(dst + 4u) = float2(inv_x, inv_m2);
            }
        }
    } else {
        const uint g_id = threadgroup_position_in_grid.x;
        const uint r = g_id / 3u;
        const uint c = g_id % 3u;
        const device float* x_row = x + (size_t(r) * uint(NS) + c) * uint(D);
        const device float* m_row = msg + (size_t(r) * uint(NM) + c) * uint(D);
        for (uint k = 0u; k < CHUNKS; ++k) {
            const uint g = sg + k * NSG;
            if (g < NG) {
                const uint col = g * 128u + lane * 4u;
                const float4 xv = mtplx_load4_f32(x_row, col, uint(D));
                const float4 mv = mtplx_load4_f32(m_row, col, uint(D));
                const float sx = simd_sum(mtplx_sq4(xv));
                const float sm = simd_sum(mtplx_sq4(mv));
                if (lane == 0u) {
                    totals[0][g] = sx;
                    totals[1][g] = sm;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float inv_x = mtplx_rms_finish(totals, 0u, lane, NG, uint(D), eps);
            const float inv_m = mtplx_rms_finish(totals, 1u, lane, NG, uint(D), eps);
            if (lane == 0u) {
                device float* dst = inv + size_t(r) * 6u + size_t(c) * 2u;
                *reinterpret_cast<device float2*>(dst) = float2(inv_x, inv_m);
            }
        }
    }

// END CONTROLLER_RMS_INV_3

// MARK: - CONTROLLER_FG_MIX_3

    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint RANK = 64;
    const uint rows = uint(s0_shape[0]);
    const uint row0 = threadgroup_position_in_grid.y * BM;
    const uint col0 = threadgroup_position_in_grid.x * BN;
    const uint ctrl = threadgroup_position_in_grid.z;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_r = (sg >> 1) * 16;
    const uint sg_c = (sg & 1) * 32;

    const auto st = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);
    const auto fw = ctrl == 0u ? fw0 : (ctrl == 1u ? fw1 : fw2);
    const auto gw = ctrl == 0u ? gw0 : (ctrl == 1u ? gw1 : gw2);
    auto h = ctrl == 0u ? h0 : (ctrl == 1u ? h1 : h2);
    const uint src = NS == 1 ? 0u : ctrl;

    threadgroup float st_tile[BM * RANK];
    threadgroup float w_tile[BK * BN];
    threadgroup float f_out[BM * BN];

    for (uint i = tid; i < BM * RANK; i += 128) {
        const uint lr = i / RANK;
        const uint lk = i % RANK;
        const uint gr = row0 + lr;
        st_tile[i] = gr < rows ? static_cast<float>(st[size_t(gr) * RANK + lk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 f_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            f_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(fw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(f_acc[0][c], a0, b, f_acc[0][c]);
                simdgroup_multiply_accumulate(f_acc[1][c], a1, b, f_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(f_acc[r][c], f_out + (sg_r + r * 8) * BN + sg_c + c * 8, BN);

    simdgroup_float8x8 g_acc[2][4];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            g_acc[r][c] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < RANK; k0 += BK) {
        for (uint i = tid; i < BK * BN; i += 128) {
            const uint lc = i / BK;
            const uint lk = i % BK;
            w_tile[lk * BN + lc] = static_cast<float>(gw[size_t(col0 + lc) * RANK + k0 + lk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1;
            simdgroup_load(a0, st_tile + sg_r * RANK + k0 + kk, RANK);
            simdgroup_load(a1, st_tile + (sg_r + 8) * RANK + k0 + kk, RANK);
            for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + kk * BN + sg_c + c * 8, BN);
                simdgroup_multiply_accumulate(g_acc[0][c], a0, b, g_acc[0][c]);
                simdgroup_multiply_accumulate(g_acc[1][c], a1, b, g_acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(g_acc[r][c], w_tile + (sg_r + r * 8) * BN + sg_c + c * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 128) {
        const uint lr = i / BN;
        const uint lc = i % BN;
        const uint gr = row0 + lr;
        if (gr < rows) {
            const uint gc = col0 + lc;
            const float t1 = metal::precise::tanh(f_out[i]);
            const float a = 1.0f - t1;
            const float b = a * x[(size_t(gr) * NS + src) * D + gc];
            const float t2 = metal::precise::tanh(w_tile[i]);
            const float m = t2 * msg[(size_t(gr) * NM + ctrl) * D + gc];
            h[size_t(gr) * D + gc] = b + m;
        }
    }

// END CONTROLLER_FG_MIX_3
