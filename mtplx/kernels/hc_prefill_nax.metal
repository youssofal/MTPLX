// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_prefill_nax.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _MPP_DENSE_HEADER

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
inline T mtplx_hc_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T>
inline T mtplx_hc_silu(T v) {
    return v * mtplx_hc_exact_sigmoid(v);
}

// END _MPP_DENSE_HEADER

// MARK: - _NORM_INJECT_SOURCE

    constexpr uint TG_THREADS = 128u;
    constexpr uint NUM_SGS = 4u;
    constexpr uint WIDTH = uint(HC) * uint(H);
    constexpr uint CHUNKS = (uint(H) + 511u) / 512u;
    constexpr bool REG_CACHE = (H <= 5120);

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / uint(HC);
    const uint s = slot % uint(HC);
    const size_t base = (size_t(row) * uint(HC) + size_t(s)) * uint(H);

    threadgroup float partial[NUM_SGS];

    float sum_sq = 0.0f;
    const T pinj = HAS_PENDING ? pending_inject[size_t(row) * uint(HC) + size_t(s)] : T(0);

    vec<T, 4> vals[REG_CACHE ? CHUNKS : 1u];
    if constexpr (REG_CACHE) {
        HC_L1_UNROLL
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint e = (tid + c * TG_THREADS) * 4u;
            if (e < uint(H)) {
                vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base + e);
                if constexpr (HAS_PENDING) {
                    const vec<T, 4> b = *reinterpret_cast<const device vec<T, 4>*>(
                        pending_block_out + size_t(row) * uint(H) + e);
                    HC_L1_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const T delta = T(float(b[i]) * float(pinj));
                        v[i] = T(float(v[i]) + float(delta));
                    }
                    *reinterpret_cast<device vec<T, 4>*>(stream_out + base + e) = v;
                }
                vals[c] = v;
                const float4 fv = float4(v);
                sum_sq += dot(fv, fv);
            }
        }
    } else {
        for (uint e = tid * 4u; e < uint(H); e += TG_THREADS * 4u) {
            vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base + e);
            if constexpr (HAS_PENDING) {
                const vec<T, 4> b = *reinterpret_cast<const device vec<T, 4>*>(
                    pending_block_out + size_t(row) * uint(H) + e);
                HC_L1_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const T delta = T(float(b[i]) * float(pinj));
                    v[i] = T(float(v[i]) + float(delta));
                }
                *reinterpret_cast<device vec<T, 4>*>(stream_out + base + e) = v;
            }
            const float4 fv = float4(v);
            sum_sq += dot(fv, fv);
        }
    }

    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partial[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum(lane < NUM_SGS ? partial[lane] : 0.0f);
    const float inv = metal::precise::rsqrt(tot / float(H) + eps_buf[0]);

    float inj_acc[HC];
    if constexpr (HAS_INJECT) {
        HC_L1_UNROLL
        for (int oc = 0; oc < HC; ++oc) {
            inj_acc[oc] = 0.0f;
        }
    }
    const size_t nw_base = size_t(s) * uint(H);
    const size_t k_groups = size_t(WIDTH) / uint(INJ_GS);
    const size_t k_bytes = (size_t(WIDTH) * uint(INJ_BITS)) / 8u;

    #define HC_L1_STORE_AND_INJECT(E_IDX, V_VAL)                                        \
        {                                                                               \
            const vec<T, 4> gw = *reinterpret_cast<const device vec<T, 4>*>(            \
                norm_w + nw_base + (E_IDX));                                            \
            vec<T, 4> nv;                                                               \
            HC_L1_UNROLL                                                                \
            for (int i = 0; i < 4; ++i) {                                               \
                const T normalized = T(float((V_VAL)[i]) * inv);                        \
                nv[i] = T(float(normalized) * float(gw[i]));                            \
            }                                                                           \
            *reinterpret_cast<device vec<T, 4>*>(normed_out + base + (E_IDX)) = nv;     \
            if constexpr (HAS_INJECT) {                                                 \
                const float4 fnv = float4(nv);                                          \
                const size_t col_off = nw_base + size_t(E_IDX);                         \
                HC_L1_UNROLL                                                            \
                for (int oc = 0; oc < HC; ++oc) {                                       \
                    if constexpr (INJ_BITS == 0) {                                      \
                        const vec<T, 4> iw = *reinterpret_cast<const device vec<T, 4>*>(\
                            reinterpret_cast<const device T*>(inj_w)                    \
                            + size_t(oc) * WIDTH + col_off);                            \
                        inj_acc[oc] += dot(fnv, float4(iw));                            \
                    } else {                                                            \
                        const device uint8_t* iw_bytes =                                \
                            reinterpret_cast<const device uint8_t*>(inj_w);             \
                        const size_t g_idx = size_t(oc) * k_groups + (col_off / uint(INJ_GS)); \
                        const float sc = float(inj_scales[g_idx]);                      \
                        const float bi = float(inj_biases[g_idx]);                      \
                        float4 iwf;                                                     \
                        if constexpr (INJ_BITS == 8) {                                  \
                            const uint32_t word = *reinterpret_cast<const device uint32_t*>( \
                                iw_bytes + size_t(oc) * k_bytes + col_off);             \
                            iwf = float4(                                               \
                                sc * float(word & 0xFFu) + bi,                          \
                                sc * float((word >> 8) & 0xFFu) + bi,                   \
                                sc * float((word >> 16) & 0xFFu) + bi,                  \
                                sc * float((word >> 24) & 0xFFu) + bi);                 \
                        } else {                                                        \
                            const uint16_t hw = *reinterpret_cast<const device uint16_t*>( \
                                iw_bytes + size_t(oc) * k_bytes + (col_off >> 1));      \
                            iwf = float4(                                               \
                                sc * float(hw & 0xFu) + bi,                             \
                                sc * float((hw >> 4) & 0xFu) + bi,                      \
                                sc * float((hw >> 8) & 0xFu) + bi,                      \
                                sc * float((hw >> 12) & 0xFu) + bi);                    \
                        }                                                               \
                        inj_acc[oc] += dot(fnv, iwf);                                   \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        }

    if constexpr (REG_CACHE) {
        HC_L1_UNROLL
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint e = (tid + c * TG_THREADS) * 4u;
            if (e < uint(H)) {
                HC_L1_STORE_AND_INJECT(e, vals[c])
            }
        }
    } else {
        const device T* src_ptr = HAS_PENDING ? stream_out : x;
        for (uint e = tid * 4u; e < uint(H); e += TG_THREADS * 4u) {
            const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(src_ptr + base + e);
            HC_L1_STORE_AND_INJECT(e, v)
        }
    }
    #undef HC_L1_STORE_AND_INJECT

    if constexpr (HAS_INJECT) {
        threadgroup float inj_tg[HC][NUM_SGS];
        HC_L1_UNROLL
        for (int oc = 0; oc < HC; ++oc) {
            const float s_oc = simd_sum(inj_acc[oc]);
            if (lane == 0u) {
                inj_tg[oc][sg] = s_oc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            HC_L1_UNROLL
            for (int oc = 0; oc < HC; ++oc) {
                const float tot_oc = simd_sum(lane < NUM_SGS ? inj_tg[oc][lane] : 0.0f);
                if (lane == 0u) {
                    inj_partials[size_t(slot) * uint(HC) + size_t(oc)] = tot_oc;
                }
            }
        }
    }

// END _NORM_INJECT_SOURCE

// MARK: - _DOWN_SILU_DENSE_SOURCE

    constexpr int K_DIM = HC * H;
    const int L = int(normed_shape[0]);
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (col0 >= R || row0 >= L) {
        return;
    }

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const int live_m = metal::min(BM, L - row0);
    const int live_n = metal::min(BN, R - col0);
    dtensor tA(
        const_cast<device T*>(normed + size_t(row0) * size_t(K_DIM)),
        ext2{K_DIM, live_m},
        str2{1, K_DIM});
    dtensor tB(
        const_cast<device T*>(down_w + size_t(col0) * size_t(K_DIM)),
        ext2{K_DIM, live_n},
        str2{1, K_DIM});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, acc);

    auto out_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
    const T inv_hc = T(1.0f / float(HC));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        const T scaled = T(float(static_cast<T>(acc[i])) * float(inv_hc));
        out_ct[i] = mtplx_hc_silu(scaled);
    }
    dtensor tC(small_out + size_t(row0) * size_t(R) + size_t(col0), ext2{live_n, live_m}, str2{1, R});
    out_ct.store(tC);

// END _DOWN_SILU_DENSE_SOURCE

// MARK: - _UP_TAIL_DENSE_SOURCE

    constexpr int BM = 64;
    constexpr int BN_H = 32;
    const int L = int(small_shape[0]);
    const int h_tile = int(threadgroup_position_in_grid.x);
    const int h0 = h_tile * BN_H;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (h0 >= H || row0 >= L) {
        return;
    }

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const int live_m = metal::min(BM, L - row0);
    const int live_n = metal::min(BN_H, H - h0);
    dtensor tA(
        const_cast<device T*>(small + size_t(row0) * size_t(R)),
        ext2{R, live_m},
        str2{1, R});
    dtensor tB0(
        const_cast<device T*>(up_w + size_t(h0) * size_t(R)),
        ext2{R, live_n},
        str2{1, R});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN_H, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto norm_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), T>();
    auto mix_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), T>();

    #pragma clang loop unroll(full)
    for (int s = 0; s < HC; ++s) {
        dtensor tBs(
            const_cast<device T*>(up_w + (size_t(s) * size_t(H) + size_t(h0)) * size_t(R)),
            ext2{R, live_n},
            str2{1, R});
        op.run(tA, tBs, acc);
        dtensor tNs(
            const_cast<device T*>(normed + (size_t(row0) * size_t(HC) + size_t(s)) * size_t(H) + size_t(h0)),
            ext2{live_n, live_m},
            str2{1, HC * H});
        norm_ct.load(tNs);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const T gate = mtplx_hc_exact_sigmoid(static_cast<T>(acc[i]));
            const T prod = T(float(gate) * float(norm_ct[i]));
            const T term = T(float(prod) + 0.0f);
            mix_ct[i] = (s == 0) ? term : T(float(term) + float(mix_ct[i]));
        }
    }

    const T inv_hc = T(1.0f / float(HC));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < mix_ct.get_capacity(); ++i) {
        mix_ct[i] = T(float(mix_ct[i]) * float(inv_hc));
    }
    dtensor tOut(mixed_out + size_t(row0) * size_t(H) + size_t(h0), ext2{live_n, live_m}, str2{1, H});
    mix_ct.store(tOut);

    if constexpr (HAS_INJECT) {
        if (h_tile == 0) {
            const int lid = int(thread_position_in_threadgroup.x);
            if (lid < live_m) {
                const size_t gr = size_t(row0 + lid);
                #pragma clang loop unroll(full)
                for (int oc = 0; oc < HC; ++oc) {
                    float sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < HC; ++s) {
                        sum += inj_partials[(gr * size_t(HC) + size_t(s)) * size_t(HC) + size_t(oc)];
                    }
                    const T logit = static_cast<T>(sum);
                    const T scaled = T(float(logit) * float(inv_hc));
                    inject_out[gr * size_t(HC) + size_t(oc)] =
                        T(2.0f * float(mtplx_hc_exact_sigmoid(scaled)));
                }
            }
        }
    }

// END _UP_TAIL_DENSE_SOURCE
