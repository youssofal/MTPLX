// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of moe_rows.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - routed_glu_single_pass_source.dot_helpers

    inline float sp_load_xv_xsum(const device bfloat* x, thread float* xv) {
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {
            const bfloat v0 = x[i], v1 = x[i + 1], v2 = x[i + 2], v3 = x[i + 3];
            xsum += v0 + v1 + v2 + v3;
            xv[i]     = v0;
            xv[i + 1] = v1 / 16.0f;
            xv[i + 2] = v2 / 256.0f;
            xv[i + 3] = v3 / 4096.0f;
        }
        return xsum;
    }
    inline float sp_qdot(const device uchar* w, const thread float* xv, float sc, float bi, float xsum) {
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        const ushort ws[4] = {
            ushort(w2.x & 0xffffu), ushort(w2.x >> 16),
            ushort(w2.y & 0xffffu), ushort(w2.y >> 16),
        };
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            acc += (xv[4 * i]     * (ws[i] & 0x000fu) +
                    xv[4 * i + 1] * (ws[i] & 0x00f0u) +
                    xv[4 * i + 2] * (ws[i] & 0x0f00u) +
                    xv[4 * i + 3] * (ws[i] & 0xf000u));
        }
        return sc * acc + xsum * bi;
    }

// END routed_glu_single_pass_source.dot_helpers

// MARK: - routed_glu_single_pass_source.dot_helpers.2

    inline float sp_load_xv_xsum(const device bfloat* x, thread float* xv) {
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            xv[i] = x[i];
            xsum += x[i];
        }
        return xsum;
    }
    inline float sp_qdot(const device uchar* w, const thread float* xv, float sc, float bi, float xsum) {
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        float acc = 0.0f;
        acc += xv[0] * uchar(w2.x & 0xffu);
        acc += xv[1] * uchar((w2.x >> 8) & 0xffu);
        acc += xv[2] * uchar((w2.x >> 16) & 0xffu);
        acc += xv[3] * uchar((w2.x >> 24) & 0xffu);
        acc += xv[4] * uchar(w2.y & 0xffu);
        acc += xv[5] * uchar((w2.y >> 8) & 0xffu);
        acc += xv[6] * uchar((w2.y >> 16) & 0xffu);
        acc += xv[7] * uchar((w2.y >> 24) & 0xffu);
        return sc * acc + xsum * bi;
    }

// END routed_glu_single_pass_source.dot_helpers.2

// MARK: - routed_glu_single_pass_source.src

    const uint out_tile = threadgroup_position_in_grid.x;
    const uint selected = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint out_base = out_tile * 8u + sg * 4u;
    const uint row = selected / SP_TOP_K;
    const uint expert = expert_ids[selected];

    const device bfloat* x = value + (size_t)row * SP_HIDDEN + lane * SP_VPT;
    const size_t ew = (size_t)expert * SP_FUSED * SP_WBYTES;
    const size_t em = (size_t)expert * SP_FUSED * SP_GPROW;
    const device uchar* gw = (const device uchar*)weights + ew + (size_t)out_base * SP_WBYTES + lane * 8u;
    const device uchar* uw = (const device uchar*)weights + ew + (size_t)(SP_INTER + out_base) * SP_WBYTES + lane * 8u;
    const device bfloat* gs_p = scales + em + (size_t)out_base * SP_GPROW + lane / SP_SDIV;
    const device bfloat* gb_p = biases + em + (size_t)out_base * SP_GPROW + lane / SP_SDIV;
    const device bfloat* us_p = scales + em + (size_t)(SP_INTER + out_base) * SP_GPROW + lane / SP_SDIV;
    const device bfloat* ub_p = biases + em + (size_t)(SP_INTER + out_base) * SP_GPROW + lane / SP_SDIV;

    float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < SP_HIDDEN; k += SP_BLK) {
        float xv[SP_VPT];
        const float xsum = sp_load_xv_xsum(x, xv);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            g_res[j] += sp_qdot(gw + j * SP_WBYTES, xv, float(gs_p[j * SP_GPROW]), float(gb_p[j * SP_GPROW]), xsum);
            u_res[j] += sp_qdot(uw + j * SP_WBYTES, xv, float(us_p[j * SP_GPROW]), float(ub_p[j * SP_GPROW]), xsum);
        }
        x += SP_BLK;
        gw += SP_STEP_W; uw += SP_STEP_W;
        gs_p += SP_STEP_S; gb_p += SP_STEP_S;
        us_p += SP_STEP_S; ub_p += SP_STEP_S;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        g_res[j] = simd_sum(g_res[j]);
        u_res[j] = simd_sum(u_res[j]);
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const bfloat gv = bfloat(g_res[j]);
            const bfloat uv = bfloat(u_res[j]);
            const float silu = float(silu_table[as_type<ushort>(gv)]);
            routed_h[(size_t)selected * SP_INTER + out_base + j] = bfloat(silu * float(uv));
        }
    }

// END routed_glu_single_pass_source.src

// MARK: - _JOINED_PAIR_4_SOURCE
        const uint first = pair * 8u + sg * 4u;
        const uint j_wbytes = (uint)JOINED_IN / 2u;
        const uint j_gprow = (uint)JOINED_IN / (uint)JOINED_GROUP;
        const uint j_sdiv = (uint)JOINED_GROUP / 16u;
        const device T* xp = x + lane * 16u;
        const device uchar* gw = (const device uchar*)gu_weights + (size_t)first * j_wbytes + lane * 8u;
        const device uchar* uw = (const device uchar*)gu_weights + (size_t)(JOINED_SI + first) * j_wbytes + lane * 8u;
        const device T* gs_p = gu_scales + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* gb_p = gu_biases + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* us_p = gu_scales + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        const device T* ub_p = gu_biases + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < (uint)JOINED_IN; k += 512u) {
            float xv[16];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; i += 4u) {
                const T v0 = xp[i], v1 = xp[i + 1u], v2 = xp[i + 2u], v3 = xp[i + 3u];
                xsum += v0 + v1 + v2 + v3;
                xv[i]      = v0;
                xv[i + 1u] = v1 / 16.0f;
                xv[i + 2u] = v2 / 256.0f;
                xv[i + 3u] = v3 / 4096.0f;
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint2 gw2 = mtplx_stream_load((const device uint2*)(gw + j * j_wbytes));
                const uint2 uw2 = mtplx_stream_load((const device uint2*)(uw + j * j_wbytes));
                const ushort gws[4] = {
                    ushort(gw2.x & 0xffffu), ushort(gw2.x >> 16),
                    ushort(gw2.y & 0xffffu), ushort(gw2.y >> 16),
                };
                const ushort uws[4] = {
                    ushort(uw2.x & 0xffffu), ushort(uw2.x >> 16),
                    ushort(uw2.y & 0xffffu), ushort(uw2.y >> 16),
                };
                float ga = 0.0f, ua = 0.0f;
                #pragma clang loop unroll(full)
                for (uint p = 0u; p < 4u; ++p) {
                    ga += (xv[4u * p]      * (gws[p] & 0x000fu) +
                           xv[4u * p + 1u] * (gws[p] & 0x00f0u) +
                           xv[4u * p + 2u] * (gws[p] & 0x0f00u) +
                           xv[4u * p + 3u] * (gws[p] & 0xf000u));
                    ua += (xv[4u * p]      * (uws[p] & 0x000fu) +
                           xv[4u * p + 1u] * (uws[p] & 0x00f0u) +
                           xv[4u * p + 2u] * (uws[p] & 0x0f00u) +
                           xv[4u * p + 3u] * (uws[p] & 0xf000u));
                }
                g_res[j] += float(gs_p[j * j_gprow]) * ga + xsum * float(gb_p[j * j_gprow]);
                u_res[j] += float(us_p[j * j_gprow]) * ua + xsum * float(ub_p[j * j_gprow]);
            }
            xp += 512u;
            gw += 256u;
            uw += 256u;
            gs_p += 512u / (uint)JOINED_GROUP;
            gb_p += 512u / (uint)JOINED_GROUP;
            us_p += 512u / (uint)JOINED_GROUP;
            ub_p += 512u / (uint)JOINED_GROUP;
        }
// END _JOINED_PAIR_4_SOURCE

// MARK: - _JOINED_PAIR_8_SOURCE
        const uint first = pair * 8u + sg * 4u;
        const uint j_wbytes = (uint)JOINED_IN;
        const uint j_gprow = (uint)JOINED_IN / (uint)JOINED_GROUP;
        const uint j_sdiv = (uint)JOINED_GROUP / 8u;
        const device T* xp = x + lane * 8u;
        const device uchar* gw = (const device uchar*)gu_weights + (size_t)first * j_wbytes + lane * 8u;
        const device uchar* uw = (const device uchar*)gu_weights + (size_t)(JOINED_SI + first) * j_wbytes + lane * 8u;
        const device T* gs_p = gu_scales + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* gb_p = gu_biases + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* us_p = gu_scales + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        const device T* ub_p = gu_biases + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < (uint)JOINED_IN; k += 256u) {
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                xv[i] = xp[i];
                xsum += xp[i];
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint2 gw2 = mtplx_stream_load((const device uint2*)(gw + j * j_wbytes));
                const uint2 uw2 = mtplx_stream_load((const device uint2*)(uw + j * j_wbytes));
                float ga = 0.0f, ua = 0.0f;
                ga += xv[0] * uchar(gw2.x & 0xffu);
                ga += xv[1] * uchar((gw2.x >> 8) & 0xffu);
                ga += xv[2] * uchar((gw2.x >> 16) & 0xffu);
                ga += xv[3] * uchar((gw2.x >> 24) & 0xffu);
                ga += xv[4] * uchar(gw2.y & 0xffu);
                ga += xv[5] * uchar((gw2.y >> 8) & 0xffu);
                ga += xv[6] * uchar((gw2.y >> 16) & 0xffu);
                ga += xv[7] * uchar((gw2.y >> 24) & 0xffu);
                ua += xv[0] * uchar(uw2.x & 0xffu);
                ua += xv[1] * uchar((uw2.x >> 8) & 0xffu);
                ua += xv[2] * uchar((uw2.x >> 16) & 0xffu);
                ua += xv[3] * uchar((uw2.x >> 24) & 0xffu);
                ua += xv[4] * uchar(uw2.y & 0xffu);
                ua += xv[5] * uchar((uw2.y >> 8) & 0xffu);
                ua += xv[6] * uchar((uw2.y >> 16) & 0xffu);
                ua += xv[7] * uchar((uw2.y >> 24) & 0xffu);
                g_res[j] += float(gs_p[j * j_gprow]) * ga + xsum * float(gb_p[j * j_gprow]);
                u_res[j] += float(us_p[j * j_gprow]) * ua + xsum * float(ub_p[j * j_gprow]);
            }
            xp += 256u;
            gw += 256u;
            uw += 256u;
            gs_p += 256u / (uint)JOINED_GROUP;
            gb_p += 256u / (uint)JOINED_GROUP;
            us_p += 256u / (uint)JOINED_GROUP;
            ub_p += 256u / (uint)JOINED_GROUP;
        }
// END _JOINED_PAIR_8_SOURCE

// MARK: - _JOINED_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    if (block < JOINED_ROUTER_BLOCKS) {
        qmv_fast_impl<T, JOINED_GROUP, JOINED_BITS>(
            router_weights, router_scales, router_biases, x, logits,
            JOINED_IN, JOINED_ROUTER, uint3(0, block, 0), sg, lane);
    } else if (block < JOINED_ROUTER_BLOCKS + JOINED_PAIR_BLOCKS) {
        const uint pair = block - JOINED_ROUTER_BLOCKS;
        // Single-pass shared gate+up+SwiGLU: compute pre-scaled (xv, xsum)
        // ONCE per K-block across all 4 gate rows and all 4 paired up rows,
        // eliminating 2x x loads and the intermediate gu_raw DRAM round-trip.
__JOINED_PAIR_LOOP__
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            g_res[j] = simd_sum(g_res[j]);
            u_res[j] = simd_sum(u_res[j]);
        }
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const T gate_value = T(g_res[j]);
                const T up_value = T(u_res[j]);
                const float silu = float(silu_table[as_type<ushort>(gate_value)]);
                shared_h[first + j] = T(silu * float(up_value));
            }
        }
    } else {
        qmv_impl<T, JOINED_GROUP, JOINED_BITS>(
            gate_weights, gate_scales, gate_biases, x, shared_logits,
            JOINED_IN, JOINED_ONE, uint3(0, 0, 0), sg, lane);
    }

// END _JOINED_SOURCE

// MARK: - _ONE_ROW_SHARED_PASS

    if (simd_group == SHARED_SIMDGROUP) {
        qmv_impl<bfloat, JOINED_GROUP, JOINED_BITS>(
            (const device uint32_t*)shared_weights, shared_scales, shared_biases, shared_h, shared_raw,
            JOINED_DK, JOINED_DOUT, uint3(0, output_base / 8u, 0), (output_base % 8u) / 4u, lane);
        if (lane == 0u) {
            for (uint j = 0; j < OUTPUTS_PER_SIMD; ++j) {
                shared_dots[j] = float(shared_raw[output_base + j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

// END _ONE_ROW_SHARED_PASS
