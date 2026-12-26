# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""3-launch M5 NAX Hyper-Connection prefill read+mix (``MTPLX_HC_PREFILL_NAX``).

Collapses multi-stream Hyper-Connection (HC) prefill read+mix from 6+ launches
and huge ``[L, HC * H]`` ``up`` DRAM intermediates into **3 pure-Metal M5 NAX
dispatches** (with safe non-NAX fallback for M1-M4 GPUs and CPU):

1. **Launch 1 (``norm_inject``):** 128-thread (4-simdgroup) single-pass kernel
   that reads the ``HC`` residual streams once into registers (optionally
   folding a pending residual write ``x + block_out * pending_inject``),
   normalizes all streams into ``normed``, and computes per-stream
   ``block_inject_weight`` dot partials ``inj_partials [L, HC, HC]`` in the
   same pass (supporting both dense BF16/FP16 and affine Q8/Q4 inject weights).
2. **Launch 2 (``down_silu``):** Hardware M5 NAX GEMM
   (``mpp::tensor_ops::matmul2d`` with ``execution_simdgroups<4>`` on
   ``64x64`` / ``128x64`` / ``32x64`` tiles for dense weights, and zero-TG
   register-dequant ``16x32x32`` NAX for affine Q8/Q4 weights) computing the
   low-rank ``down`` projection with fused ``/ HC`` scaling + exact ``SiLU``
   epilogue directly in registers into ``small [L, r]``.
3. **Launch 3 (``up_tail``):** Hardware M5 NAX GEMM
   (``mpp::tensor_ops::matmul2d`` with ``execution_simdgroups<4>`` holding
   ``64 x 32`` hidden columns across all ``HC`` streams in registers, plus
   zero-TG register-dequant ``16x32x32`` NAX for Q8/Q4 weights) fusing
   ``sigmoid`` + stream-mix weighted mean + ``inj_partials`` reduction directly
   in the epilogue — **NEVER materializing ``[L, HC * H]`` ``up`` output to
   DRAM!**

Parameterized cleanly over:
- ``(H=2048, r=256, HC=4)`` (Qwen4-35B-A3B)
- ``(H=2560, r=320, HC=4)`` (Qwen3.8-Flash-Next)
- ``(H=5120, r=640, HC=4)`` (Qwen4 Dense)
with BF16 & FP16 weights, optional Q8/Q4 affine HC weights, ``L = 1..16384``,
with or without ``block_inject_weight``, and with or without a pending
residual write.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from threading import Lock
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels import prompt_mixer

__all__ = [
    "ENV_SWITCH",
    "QuantWeight",
    "available",
    "enabled",
    "hc_prefill_nax",
    "hc_prefill_nax_read",
    "hc_prefill_reference",
    "stats",
    "supported",
]

ENV_SWITCH = "MTPLX_HC_PREFILL_NAX"
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
_SUPPORTED_HC = (2, 4)
_SUPPORTED_BITS = (4, 8)
_SUPPORTED_GROUPS = (32, 64, 128)
_MAX_ROWS = 16384

_LOCK = Lock()
_STATS: dict[str, int] = {
    "nax_calls": 0,
    "fallback_calls": 0,
    "dense_calls": 0,
    "quant_calls": 0,
    "pending_folded": 0,
}


def stats() -> dict[str, int]:
    """Return process-lifetime dispatch statistics for ``hc_prefill_nax``."""
    with _LOCK:
        return dict(_STATS)


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


def enabled() -> bool:
    """Whether the 3-launch NAX HC prefill path is enabled (default ON)."""
    raw = (os.environ.get(ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def available() -> bool:
    """True when Metal GPU + M5+ tensor units are available and enabled."""
    if not enabled():
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    return bool(nax_detect.nax_available())


@dataclass(frozen=True)
class QuantWeight:
    """Affine quantized linear weight bundle matching ``nn.QuantizedLinear``."""

    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int


def _extract_weight(
    proj_or_weight: Any,
    quant: QuantWeight | None = None,
) -> tuple[mx.array, mx.array | None, mx.array | None, int, int]:
    """Return ``(weight, scales, biases, bits, group_size)`` (``bits=0`` for dense)."""
    if quant is not None:
        return quant.weight, quant.scales, quant.biases, int(quant.bits), int(quant.group_size)
    if isinstance(proj_or_weight, QuantWeight):
        return (
            proj_or_weight.weight,
            proj_or_weight.scales,
            proj_or_weight.biases,
            int(proj_or_weight.bits),
            int(proj_or_weight.group_size),
        )
    if hasattr(proj_or_weight, "scales") and hasattr(proj_or_weight, "weight"):
        biases = getattr(proj_or_weight, "biases", None)
        bits = int(getattr(proj_or_weight, "bits", 0))
        gs = int(getattr(proj_or_weight, "group_size", 0))
        return proj_or_weight.weight, proj_or_weight.scales, biases, bits, gs
    if hasattr(proj_or_weight, "weight"):
        return proj_or_weight.weight, None, None, 0, 64
    return proj_or_weight, None, None, 0, 64


def _weight_shape_ok(
    w: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    bits: int,
    gs: int,
    out_dim: int,
    in_dim: int,
    act_dtype: mx.Dtype,
) -> bool:
    if not isinstance(w, mx.array) or w.ndim != 2:
        return False
    if bits == 0:
        return (
            w.dtype == act_dtype
            and int(w.shape[0]) == out_dim
            and int(w.shape[1]) == in_dim
        )
    if bits not in _SUPPORTED_BITS or gs not in _SUPPORTED_GROUPS:
        return False
    if in_dim % gs != 0 or (in_dim * bits) % 32 != 0:
        return False
    if w.dtype != mx.uint32:
        return False
    if not isinstance(scales, mx.array) or not isinstance(biases, mx.array):
        return False
    if scales.dtype != act_dtype or biases.dtype != act_dtype:
        return False
    packed_cols = (in_dim * bits) // 32
    groups = in_dim // gs
    return (
        tuple(int(d) for d in w.shape) == (out_dim, packed_cols)
        and tuple(int(d) for d in scales.shape) == (out_dim, groups)
        and tuple(int(d) for d in biases.shape) == (out_dim, groups)
    )


def _select_dense_down_tile(rows: int, rank: int) -> tuple[int, int]:
    """Choose ``(BM, BN)`` for hardware ``execution_simdgroups<4>`` dense Launch 2."""
    bn = 64 if rank % 64 == 0 else 32
    if rows <= 512:
        return 32, bn
    if rows <= 2048:
        return 64, bn
    return 128, bn


def _select_quant_down_tile(rows: int, rank: int) -> tuple[int, int]:
    if rows <= 16:
        return 16, 32
    if rows <= 512:
        return 32, 32
    return 64, (64 if rank % 64 == 0 else 32)


def _select_quant_up_bm(rows: int) -> int:
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    return 64


# ---------------------------------------------------------------------------
# Pure-Metal Helpers and Kernels (3 Dispatches)
# ---------------------------------------------------------------------------

_MPP_DENSE_HEADER = r"""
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
"""

_MPP_QUANT_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define HC_UNROLL _Pragma("clang loop unroll(full)")

inline short2 hc_nax_coord(ushort lane) {
    const short quad = short(lane >> 2);
    const short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    const short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{col, row};
}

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

template <typename T>
struct HCWide8 {
    vec<T, 4> lo;
    vec<T, 4> hi;
};

template <typename T>
inline HCWide8<T> hc_load8_dense(const device T* ptr) {
    HCWide8<T> out;
    out.lo = *reinterpret_cast<const device vec<T, 4>*>(ptr);
    out.hi = *reinterpret_cast<const device vec<T, 4>*>(ptr + 4);
    return out;
}

template <typename T, int BITS>
inline HCWide8<T> hc_load8_quant(const device uint8_t* ptr, float sc, float bi) {
    HCWide8<T> out;
    if constexpr (BITS == 4) {
        const uint32_t word = *reinterpret_cast<const device uint32_t*>(ptr);
        out.lo = vec<T, 4>(
            static_cast<T>(sc * float(word & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 4) & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 8) & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 12) & 0xFu) + bi));
        out.hi = vec<T, 4>(
            static_cast<T>(sc * float((word >> 16) & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 20) & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 24) & 0xFu) + bi),
            static_cast<T>(sc * float((word >> 28) & 0xFu) + bi));
    } else {
        const uint32_t w0 = *reinterpret_cast<const device uint32_t*>(ptr);
        const uint32_t w1 = *reinterpret_cast<const device uint32_t*>(ptr + 4);
        out.lo = vec<T, 4>(
            static_cast<T>(sc * float(w0 & 0xFFu) + bi),
            static_cast<T>(sc * float((w0 >> 8) & 0xFFu) + bi),
            static_cast<T>(sc * float((w0 >> 16) & 0xFFu) + bi),
            static_cast<T>(sc * float((w0 >> 24) & 0xFFu) + bi));
        out.hi = vec<T, 4>(
            static_cast<T>(sc * float(w1 & 0xFFu) + bi),
            static_cast<T>(sc * float((w1 >> 8) & 0xFFu) + bi),
            static_cast<T>(sc * float((w1 >> 16) & 0xFFu) + bi),
            static_cast<T>(sc * float((w1 >> 24) & 0xFFu) + bi));
    }
    return out;
}
"""

_NORM_INJECT_HEADER = """
#include <metal_stdlib>
using namespace metal;
#define HC_L1_UNROLL _Pragma("clang loop unroll(full)")
"""

# Launch 1: 128-thread (4-simdgroup) single-pass grouped RMSNorm + optional
# pending residual write + inject dot partials.
_NORM_INJECT_SOURCE = r"""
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
"""

# Launch 2A (Dense BF16/FP16): Hardware execution_simdgroups<4> matmul2d(BM, BN, dynamic)
# with fused /HC scaling + exact SiLU directly in cooperative tensor registers.
_DOWN_SILU_DENSE_SOURCE = r"""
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
"""

# Launch 2B (Quantized Q8/Q4): Zero-TG, zero-barrier 16x32x32 NAX GEMM reading
# normed directly and dequantizing down_w straight into registers + fused /HC + SiLU.
_DOWN_SILU_QUANT_SOURCE = r"""
    constexpr int SM = (BM == 16) ? 16 : 32;
    constexpr int SN = 32;
    constexpr int TM = SM / 16;
    constexpr int WN = BN / SN;
    constexpr int K_DIM = HC * H;

    const int L = int(normed_shape[0]);
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (col0 >= R || row0 >= L) {
        return;
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 sc = hc_nax_coord(lane);

    const int sg_m = sg / WN;
    const int sg_n = sg % WN;
    const int m_base = row0 + sg_m * SM;
    const int n_base = col0 + sg_n * SN;
    if (m_base >= L || n_base >= R) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    auto acc0 = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto acc1 = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    HC_UNROLL for (short e = 0; e < 16; ++e) {
        acc0[e] = 0.0f;
        if constexpr (TM == 2) {
            acc1[e] = 0.0f;
        }
    }

    const device T* n_ptrs[TM][2];
    bool row_live[TM][2];
    HC_UNROLL for (int mf = 0; mf < TM; ++mf) {
        HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
            const int gr = m_base + mf * 16 + int(sc.y) + rp * 8;
            const bool ok = gr < L;
            row_live[mf][rp] = ok;
            n_ptrs[mf][rp] = normed + size_t(ok ? gr : 0) * size_t(K_DIM) + size_t(2 * int(sc.x));
        }
    }

    const size_t K_groups = size_t(K_DIM / GS);
    const size_t K_bytes = (size_t(K_DIM) * size_t(BITS)) / 8u;
    int col_n[4];
    bool col_live[4];
    HC_UNROLL for (int p = 0; p < 4; ++p) {
        const int gc = n_base + (p >> 1) * 16 + int(sc.y) + (p & 1) * 8;
        col_live[p] = gc < R;
        col_n[p] = col_live[p] ? gc : 0;
    }

    const device uint8_t* dw_u8 = reinterpret_cast<const device uint8_t*>(down_w);

    for (int k = 0; k < K_DIM; k += 32) {
        HC_UNROLL for (int p = 0; p < 4; ++p) {
            HCWide8<T> w8;
            if (col_live[p]) {
                const size_t g_idx = size_t(col_n[p]) * K_groups + size_t(k / GS);
                const float sc_q = float(down_scales[g_idx]);
                const float bi_q = float(down_biases[g_idx]);
                const size_t col_byte = (size_t(k + 2 * int(sc.x)) * size_t(BITS)) / 8u;
                w8 = hc_load8_quant<T, BITS>(
                    dw_u8 + size_t(col_n[p]) * K_bytes + col_byte, sc_q, bi_q);
            } else {
                w8.lo = vec<T, 4>(T(0));
                w8.hi = vec<T, 4>(T(0));
            }
            HC_UNROLL for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = w8.lo[c];
                ct_b[16 + p * 4 + c] = w8.hi[c];
            }
        }

        HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
            if (row_live[0][rp]) {
                const HCWide8<T> nv = hc_load8_dense(n_ptrs[0][rp] + k);
                HC_UNROLL for (short c = 0; c < 4; ++c) {
                    ct_a[rp * 4 + c] = nv.lo[c];
                    ct_a[8 + rp * 4 + c] = nv.hi[c];
                }
            } else {
                HC_UNROLL for (short c = 0; c < 4; ++c) {
                    ct_a[rp * 4 + c] = T(0);
                    ct_a[8 + rp * 4 + c] = T(0);
                }
            }
        }
        mm.run(ct_a, ct_b, acc0);

        if constexpr (TM == 2) {
            HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
                if (row_live[1][rp]) {
                    const HCWide8<T> nv = hc_load8_dense(n_ptrs[1][rp] + k);
                    HC_UNROLL for (short c = 0; c < 4; ++c) {
                        ct_a[rp * 4 + c] = nv.lo[c];
                        ct_a[8 + rp * 4 + c] = nv.hi[c];
                    }
                } else {
                    HC_UNROLL for (short c = 0; c < 4; ++c) {
                        ct_a[rp * 4 + c] = T(0);
                        ct_a[8 + rp * 4 + c] = T(0);
                    }
                }
            }
            mm.run(ct_a, ct_b, acc1);
        }
    }

    const T inv_hc = T(1.0f / float(HC));
    #define HC_QDOWN_STORE(MF, ACC)                                                 \
        HC_UNROLL for (int rp = 0; rp < 2; ++rp) {                                  \
            if (!row_live[(MF)][rp]) {                                              \
                continue;                                                           \
            }                                                                       \
            const int gr = m_base + (MF) * 16 + int(sc.y) + rp * 8;                 \
            HC_UNROLL for (int nh = 0; nh < 2; ++nh) {                              \
                const int gc = n_base + nh * 16 + int(sc.x);                        \
                if (gc < R) {                                                       \
                    vec<T, 4> outv;                                                 \
                    HC_UNROLL for (short c = 0; c < 4; ++c) {                       \
                        const T raw = static_cast<T>((ACC)[nh * 8 + rp * 4 + c]);   \
                        const T scaled = T(float(raw) * float(inv_hc));             \
                        outv[c] = mtplx_hc_silu(scaled);                            \
                    }                                                               \
                    *reinterpret_cast<device vec<T, 4>*>(                           \
                        small_out + size_t(gr) * size_t(R) + size_t(gc)) = outv;    \
                }                                                                   \
            }                                                                       \
        }

    HC_QDOWN_STORE(0, acc0)
    if constexpr (TM == 2) {
        HC_QDOWN_STORE(1, acc1)
    }
    #undef HC_QDOWN_STORE
"""

# Launch 3A (Dense BF16/FP16): Hardware execution_simdgroups<4> matmul2d(64, 32, dynamic)
# streaming all HC streams through cooperative tensor registers, fusing sigmoid + stream-mix
# weighted mean + inject reduce directly in the epilogue (NEVER writing [L, HC*H] up to DRAM).
_UP_TAIL_DENSE_SOURCE = r"""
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
"""

# Launch 3B (Quantized Q8/Q4): Zero-TG, zero-barrier 64x64 NAX GEMM holding 16 hidden cols
# x all HC streams in registers, reading normed directly and dequantizing up_w in registers.
_UP_TAIL_QUANT_SOURCE = r"""
    constexpr int BN_H = 16;
    constexpr int SM = (BM == 16) ? 16 : 32;
    constexpr int TM = SM / 16;

    const int L = int(small_shape[0]);
    const int h_tile = int(threadgroup_position_in_grid.x);
    const int h0 = h_tile * BN_H;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (h0 >= H || row0 >= L) {
        return;
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int lid = sg * 32 + int(lane);
    const short2 sc = hc_nax_coord(lane);
    const int m_base = row0 + sg * SM;

    if (m_base < L) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 32, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
        auto ct_a0 = mm.get_left_input_cooperative_tensor<T, T, float>();
        auto ct_a1 = mm.get_left_input_cooperative_tensor<T, T, float>();
        auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();

        auto acc0_01 = mm.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a0)>,
            metal::remove_addrspace_t<decltype(ct_b)>, float>();
        auto acc0_23 = mm.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a0)>,
            metal::remove_addrspace_t<decltype(ct_b)>, float>();
        auto acc1_01 = mm.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a0)>,
            metal::remove_addrspace_t<decltype(ct_b)>, float>();
        auto acc1_23 = mm.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a0)>,
            metal::remove_addrspace_t<decltype(ct_b)>, float>();

        HC_UNROLL for (short e = 0; e < 16; ++e) {
            acc0_01[e] = 0.0f;
            if constexpr (HC == 4) {
                acc0_23[e] = 0.0f;
            }
            if constexpr (TM == 2) {
                acc1_01[e] = 0.0f;
                if constexpr (HC == 4) {
                    acc1_23[e] = 0.0f;
                }
            }
        }

        const device T* s_ptrs[TM][2];
        bool row_live[TM][2];
        HC_UNROLL for (int mf = 0; mf < TM; ++mf) {
            HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
                const int gr = m_base + mf * 16 + int(sc.y) + rp * 8;
                const bool ok = gr < L;
                row_live[mf][rp] = ok;
                s_ptrs[mf][rp] = small + size_t(ok ? gr : 0) * size_t(R) + size_t(2 * int(sc.x));
            }
        }

        const size_t R_groups = size_t(R / GS);
        const size_t R_bytes = (size_t(R) * size_t(BITS)) / 8u;
        const device uint8_t* uw_u8 = reinterpret_cast<const device uint8_t*>(up_w);

        #define HC_QUP_LOAD_B_PAIR(S_BASE, K_OFF)                                   \
            HC_UNROLL for (int p = 0; p < 4; ++p) {                                 \
                const int s_id = (S_BASE) + (p >> 1);                               \
                const int h_col = h0 + int(sc.y) + (p & 1) * 8;                     \
                const size_t w_row = size_t(s_id) * size_t(H) + size_t(h_col);      \
                const size_t g_idx = w_row * R_groups + size_t((K_OFF) / GS);       \
                const float sc_q = float(up_scales[g_idx]);                         \
                const float bi_q = float(up_biases[g_idx]);                         \
                const size_t col_byte =                                             \
                    (size_t((K_OFF) + 2 * int(sc.x)) * size_t(BITS)) / 8u;          \
                const HCWide8<T> w8 = hc_load8_quant<T, BITS>(                      \
                    uw_u8 + w_row * R_bytes + col_byte, sc_q, bi_q);                \
                HC_UNROLL for (short c = 0; c < 4; ++c) {                           \
                    ct_b[p * 4 + c] = w8.lo[c];                                     \
                    ct_b[16 + p * 4 + c] = w8.hi[c];                                \
                }                                                                   \
            }

        for (int k = 0; k < R; k += 32) {
            HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
                if (row_live[0][rp]) {
                    const HCWide8<T> sv = hc_load8_dense(s_ptrs[0][rp] + k);
                    HC_UNROLL for (short c = 0; c < 4; ++c) {
                        ct_a0[rp * 4 + c] = sv.lo[c];
                        ct_a0[8 + rp * 4 + c] = sv.hi[c];
                    }
                } else {
                    HC_UNROLL for (short c = 0; c < 4; ++c) {
                        ct_a0[rp * 4 + c] = T(0);
                        ct_a0[8 + rp * 4 + c] = T(0);
                    }
                }
            }
            if constexpr (TM == 2) {
                HC_UNROLL for (int rp = 0; rp < 2; ++rp) {
                    if (row_live[1][rp]) {
                        const HCWide8<T> sv = hc_load8_dense(s_ptrs[1][rp] + k);
                        HC_UNROLL for (short c = 0; c < 4; ++c) {
                            ct_a1[rp * 4 + c] = sv.lo[c];
                            ct_a1[8 + rp * 4 + c] = sv.hi[c];
                        }
                    } else {
                        HC_UNROLL for (short c = 0; c < 4; ++c) {
                            ct_a1[rp * 4 + c] = T(0);
                            ct_a1[8 + rp * 4 + c] = T(0);
                        }
                    }
                }
            }

            HC_QUP_LOAD_B_PAIR(0, k)
            mm.run(ct_a0, ct_b, acc0_01);
            if constexpr (TM == 2) {
                mm.run(ct_a1, ct_b, acc1_01);
            }
            if constexpr (HC == 4) {
                HC_QUP_LOAD_B_PAIR(2, k)
                mm.run(ct_a0, ct_b, acc0_23);
                if constexpr (TM == 2) {
                    mm.run(ct_a1, ct_b, acc1_23);
                }
            }
        }
        #undef HC_QUP_LOAD_B_PAIR

        const int col0 = h0 + int(sc.x);
        const T inv_hc = T(1.0f / float(HC));
        #define HC_QUP_EPILOGUE(MF, A01, A23)                                       \
            HC_UNROLL for (int rp = 0; rp < 2; ++rp) {                              \
                if (!row_live[(MF)][rp]) {                                          \
                    continue;                                                       \
                }                                                                   \
                const size_t gr = size_t(m_base + (MF) * 16 + int(sc.y) + rp * 8);  \
                vec<T, 4> mix_acc;                                                  \
                HC_UNROLL for (int s = 0; s < HC; ++s) {                            \
                    const vec<T, 4> nv = *reinterpret_cast<const device vec<T, 4>*>(\
                        normed + (gr * size_t(HC) + size_t(s)) * size_t(H) + size_t(col0)); \
                    const short base_e = (s & 1) * 8 + rp * 4;                      \
                    HC_UNROLL for (short c = 0; c < 4; ++c) {                       \
                        const float up_f = (s < 2) ? (A01)[base_e + c] : (A23)[base_e + c]; \
                        const T gate = mtplx_hc_exact_sigmoid(static_cast<T>(up_f));\
                        const T prod = T(float(gate) * float(nv[c]));               \
                        const T term = T(float(prod) + 0.0f);                       \
                        mix_acc[c] = (s == 0) ? term : T(float(term) + float(mix_acc[c])); \
                    }                                                               \
                }                                                                   \
                HC_UNROLL for (short c = 0; c < 4; ++c) {                           \
                    mix_acc[c] = T(float(mix_acc[c]) * float(inv_hc));              \
                }                                                                   \
                *reinterpret_cast<device vec<T, 4>*>(                               \
                    mixed_out + gr * size_t(H) + size_t(col0)) = mix_acc;           \
            }

        HC_QUP_EPILOGUE(0, acc0_01, acc0_23)
        if constexpr (TM == 2) {
            HC_QUP_EPILOGUE(1, acc1_01, acc1_23)
        }
        #undef HC_QUP_EPILOGUE
    }

    if constexpr (HAS_INJECT) {
        if (h_tile == 0 && lid < BM) {
            const int gr = row0 + lid;
            if (gr < L) {
                const T inv_hc = T(1.0f / float(HC));
                HC_UNROLL for (int oc = 0; oc < HC; ++oc) {
                    float sum = 0.0f;
                    HC_UNROLL for (int s = 0; s < HC; ++s) {
                        sum += inj_partials[(size_t(gr) * size_t(HC) + size_t(s)) * size_t(HC) + size_t(oc)];
                    }
                    const T logit = static_cast<T>(sum);
                    const T scaled = T(float(logit) * float(inv_hc));
                    inject_out[size_t(gr) * size_t(HC) + size_t(oc)] =
                        T(2.0f * float(mtplx_hc_exact_sigmoid(scaled)));
                }
            }
        }
    }
"""


@lru_cache(maxsize=2)
def _norm_inject_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_norm_inject",
        input_names=[
            "x",
            "norm_w",
            "eps_buf",
            "pending_block_out",
            "pending_inject",
            "inj_w",
            "inj_scales",
            "inj_biases",
        ],
        output_names=["normed_out", "inj_partials", "stream_out"],
        header=_NORM_INJECT_HEADER,
        source=_NORM_INJECT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _down_silu_dense_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_down_silu_dense",
        input_names=["normed", "down_w"],
        output_names=["small_out"],
        header=_MPP_DENSE_HEADER,
        source=_DOWN_SILU_DENSE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _down_silu_quant_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_down_silu_quant",
        input_names=["normed", "down_w", "down_scales", "down_biases"],
        output_names=["small_out"],
        header=_MPP_QUANT_HEADER,
        source=_DOWN_SILU_QUANT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _up_tail_dense_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_up_tail_dense",
        input_names=["small", "up_w", "normed", "inj_partials"],
        output_names=["mixed_out", "inject_out"],
        header=_MPP_DENSE_HEADER,
        source=_UP_TAIL_DENSE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _up_tail_quant_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_up_tail_quant",
        input_names=["small", "up_w", "up_scales", "up_biases", "normed", "inj_partials"],
        output_names=["mixed_out", "inject_out"],
        header=_MPP_QUANT_HEADER,
        source=_UP_TAIL_QUANT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _dummy_array(dtype: mx.Dtype) -> mx.array:
    # > 4 bytes ensures MLX binds the buffer in device (not constant) address space.
    return mx.zeros((8,), dtype=dtype)


# ---------------------------------------------------------------------------
# Reference / Non-NAX Fallback (M1-M4 & CPU Safe)
# ---------------------------------------------------------------------------


def _apply_linear(
    x: mx.array,
    w: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    bits: int,
    gs: int,
) -> mx.array:
    if bits == 0:
        return x @ w.T
    return mx.quantized_matmul(
        x,
        w,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=gs,
        bits=bits,
    )


def hc_prefill_reference(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
) -> mx.array | tuple[mx.array, mx.array, mx.array]:
    """Pure-MLX reference and M1-M4 fallback for Hyper-Connection prefill read+mix."""
    hc = int(hc_count)
    width = int(hyper_input.shape[-1])
    hidden = int(hidden_size) if hidden_size is not None else (width // hc)
    if width != hc * hidden:
        raise ValueError(f"hyper_input last dim {width} != hc_count({hc}) * hidden_size({hidden})")
    lead = tuple(int(d) for d in hyper_input.shape[:-1])

    stream = hyper_input
    if pending is not None:
        block_out, pending_inj = pending
        delta = (
            block_out[..., None, :] * pending_inj[..., :, None]
        ).reshape(hyper_input.shape)
        stream = hyper_input + delta

    grouped = stream.reshape(*lead, hc, hidden)
    normed = (
        mx.fast.rms_norm(grouped, None, float(eps)).reshape(stream.shape)
        * norm_weight
    )

    dw, ds, db, d_bits, d_gs = _extract_weight(down_weight, down_quant)
    uw, us, ub, u_bits, u_gs = _extract_weight(up_weight, up_quant)

    small = nn.silu(_apply_linear(normed, dw, ds, db, d_bits, d_gs) / hc)
    up = mx.sigmoid(_apply_linear(small, uw, us, ub, u_bits, u_gs))
    mixed = mx.mean(
        up.reshape(*lead, hc, hidden) * normed.reshape(*lead, hc, hidden),
        axis=-2,
    )

    if inject_weight is None and inject_quant is None:
        return mixed
    iw, isc, ibi, i_bits, i_gs = _extract_weight(inject_weight, inject_quant)
    logits = _apply_linear(normed, iw, isc, ibi, i_bits, i_gs)
    inject_out = 2.0 * mx.sigmoid(logits / hc)
    return mixed, stream, inject_out


# ---------------------------------------------------------------------------
# Admission & 3-Launch M5 NAX Entry Points
# ---------------------------------------------------------------------------


def supported(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
    check_device: bool = True,
) -> bool:
    """Return True when the 3-launch NAX path can serve these operands."""
    if check_device and not available():
        return False
    if not isinstance(hyper_input, mx.array) or not isinstance(norm_weight, mx.array):
        return False
    if hyper_input.ndim < 2:
        return False
    dtype = hyper_input.dtype
    if dtype not in _SUPPORTED_DTYPES or norm_weight.dtype != dtype:
        return False

    hc = int(hc_count)
    if hc not in _SUPPORTED_HC:
        return False
    width = int(hyper_input.shape[-1])
    hidden = int(hidden_size) if hidden_size is not None else (width // hc)
    if hidden <= 0 or width != hc * hidden or hidden % 32 != 0:
        return False
    if tuple(int(d) for d in norm_weight.shape) != (width,):
        return False

    rows = int(hyper_input.size // width)
    if rows <= 0 or rows > _MAX_ROWS:
        return False

    dw, ds, db, d_bits, d_gs = _extract_weight(down_weight, down_quant)
    uw, us, ub, u_bits, u_gs = _extract_weight(up_weight, up_quant)
    if not isinstance(dw, mx.array) or dw.ndim != 2:
        return False
    rank = int(dw.shape[0])
    if rank <= 0 or rank % 32 != 0:
        return False
    if not _weight_shape_ok(dw, ds, db, d_bits, d_gs, rank, width, dtype):
        return False
    if not _weight_shape_ok(uw, us, ub, u_bits, u_gs, width, rank, dtype):
        return False
    if d_bits != 0 and hidden % d_gs != 0:
        return False

    has_inject = inject_weight is not None or inject_quant is not None
    if has_inject:
        iw, isc, ibi, i_bits, i_gs = _extract_weight(inject_weight, inject_quant)
        if not _weight_shape_ok(iw, isc, ibi, i_bits, i_gs, hc, width, dtype):
            return False
        if i_bits != 0 and hidden % i_gs != 0:
            return False

    if pending is not None:
        block_out, pending_inj = pending
        lead = tuple(int(d) for d in hyper_input.shape[:-1])
        if (
            not isinstance(block_out, mx.array)
            or not isinstance(pending_inj, mx.array)
            or block_out.dtype != dtype
            or pending_inj.dtype != dtype
            or tuple(int(d) for d in block_out.shape) != lead + (hidden,)
            or tuple(int(d) for d in pending_inj.shape) != lead + (hc,)
        ):
            return False

    return True


def _down_quant_before(normed: mx.array, dw: mx.array, ds: mx.array, db: mx.array, *, hc: int, hidden: int, bits: int, group_size: int) -> mx.array:
    rows, rank, dtype = int(normed.shape[0]), int(dw.shape[0]), normed.dtype
    down_bm, down_bn = _select_quant_down_tile(rows, rank)
    down_sm = 16 if down_bm == 16 else 32
    down_threads = (down_bm // down_sm) * (down_bn // 32) * 32
    (small,) = _down_silu_quant_kernel()(
        inputs=[normed, dw, ds, db],
        template=[
            ("T", dtype),
            ("HC", hc),
            ("H", hidden),
            ("R", rank),
            ("BM", down_bm),
            ("BN", down_bn),
            ("BITS", bits),
            ("GS", group_size),
        ],
        grid=(
            ((rank + down_bn - 1) // down_bn) * down_threads,
            (rows + down_bm - 1) // down_bm,
            1,
        ),
        threadgroup=(down_threads, 1, 1),
        output_shapes=[(rows, rank)],
        output_dtypes=[dtype],
    )
    return small


def _up_quant_before(small, uw, us, ub, normed, inj_partials, *, hc: int, hidden: int, bits: int, group_size: int, inject: bool):
    rows, rank, dtype = int(small.shape[0]), int(small.shape[1]), small.dtype
    up_bm = _select_quant_up_bm(rows)
    up_sm = 16 if up_bm == 16 else 32
    up_threads = (up_bm // up_sm) * 32
    return _up_tail_quant_kernel()(
        inputs=[small, uw, us, ub, normed, inj_partials],
        template=[
            ("T", dtype),
            ("HC", hc),
            ("H", hidden),
            ("R", rank),
            ("BM", up_bm),
            ("BITS", bits),
            ("GS", group_size),
            ("HAS_INJECT", inject),
        ],
        grid=(
            (hidden // 16) * up_threads,
            (rows + up_bm - 1) // up_bm,
            1,
        ),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[
            (rows, hidden),
            (rows, hc) if inject else (1,),
        ],
        output_dtypes=[dtype, dtype],
    )


#: The two products over quantized weights. Same bits either way.
_down_quant, _up_quant = prompt_mixer.down, prompt_mixer.up


def hc_prefill_nax(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
    allow_fallback: bool = True,
) -> mx.array | tuple[mx.array, mx.array, mx.array]:
    """3-launch M5 NAX Hyper-Connection prefill read+mix with M1-M4 fallback.

    Returns ``(mixed, stream, inject)`` when ``inject_weight`` (or
    ``inject_quant``) is supplied, or ``mixed`` alone for a final mixer without
    a combine projection.
    """
    if not supported(
        hyper_input,
        norm_weight,
        down_weight,
        up_weight,
        inject_weight,
        hc_count=hc_count,
        hidden_size=hidden_size,
        pending=pending,
        down_quant=down_quant,
        up_quant=up_quant,
        inject_quant=inject_quant,
        check_device=True,
    ):
        if not allow_fallback:
            raise ValueError("hc_prefill_nax cannot serve the given operands or device")
        _bump("fallback_calls")
        return hc_prefill_reference(
            hyper_input,
            norm_weight,
            down_weight,
            up_weight,
            inject_weight,
            hc_count=hc_count,
            hidden_size=hidden_size,
            eps=eps,
            pending=pending,
            down_quant=down_quant,
            up_quant=up_quant,
            inject_quant=inject_quant,
        )

    hc = int(hc_count)
    width = int(hyper_input.shape[-1])
    hidden = int(hidden_size) if hidden_size is not None else (width // hc)
    lead = tuple(int(d) for d in hyper_input.shape[:-1])
    rows = int(hyper_input.size // width)
    dtype = hyper_input.dtype

    dw, ds, db, d_bits, d_gs = _extract_weight(down_weight, down_quant)
    uw, us, ub, u_bits, u_gs = _extract_weight(up_weight, up_quant)
    rank = int(dw.shape[0])

    has_inject = inject_weight is not None or inject_quant is not None
    if has_inject:
        iw, isc, ibi, i_bits, i_gs = _extract_weight(inject_weight, inject_quant)
    else:
        iw, isc, ibi, i_bits, i_gs = _dummy_array(dtype), None, None, 0, 64

    has_pending = pending is not None
    dummy_t = _dummy_array(dtype)
    eps_arr = mx.array([float(eps)], dtype=mx.float32)

    x_2d = hyper_input.reshape(rows, width)
    p_blk = pending[0].reshape(rows, hidden) if has_pending else dummy_t
    p_inj = pending[1].reshape(rows, hc) if has_pending else dummy_t

    # --- Launch 1: norm_inject ------------------------------------------------
    normed, inj_partials, stream_out = _norm_inject_kernel()(
        inputs=[
            x_2d,
            norm_weight,
            eps_arr,
            p_blk,
            p_inj,
            iw,
            isc if isc is not None else dummy_t,
            ibi if ibi is not None else dummy_t,
        ],
        template=[
            ("T", dtype),
            ("HC", hc),
            ("H", hidden),
            ("HAS_PENDING", has_pending),
            ("HAS_INJECT", has_inject),
            ("INJ_BITS", i_bits),
            ("INJ_GS", i_gs),
        ],
        grid=(rows * hc * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (rows, width),
            (rows, hc, hc) if has_inject else (1,),
            (rows, width) if has_pending else (1,),
        ],
        output_dtypes=[dtype, mx.float32, dtype],
    )
    active_x = stream_out if has_pending else x_2d

    # --- Launch 2: down_silu --------------------------------------------------
    if d_bits == 0:
        down_bm, down_bn = _select_dense_down_tile(rows, rank)
        (small,) = _down_silu_dense_kernel()(
            inputs=[normed, dw],
            template=[
                ("T", dtype),
                ("HC", hc),
                ("H", hidden),
                ("R", rank),
                ("BM", down_bm),
                ("BN", down_bn),
            ],
            grid=(
                ((rank + down_bn - 1) // down_bn) * 128,
                (rows + down_bm - 1) // down_bm,
                1,
            ),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, rank)],
            output_dtypes=[dtype],
        )
    else:
        small = _down_quant(normed, dw, ds, db, hc=hc, hidden=hidden, bits=d_bits, group_size=d_gs)

    # --- Launch 3: up_tail (NEVER materializes [L, HC*H] up to DRAM!) ---------
    if u_bits == 0:
        mixed_2d, inject_2d = _up_tail_dense_kernel()(
            inputs=[small, uw, normed, inj_partials],
            template=[
                ("T", dtype),
                ("HC", hc),
                ("H", hidden),
                ("R", rank),
                ("HAS_INJECT", has_inject),
            ],
            grid=(
                ((hidden + 31) // 32) * 128,
                (rows + 63) // 64,
                1,
            ),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (rows, hidden),
                (rows, hc) if has_inject else (1,),
            ],
            output_dtypes=[dtype, dtype],
        )
    else:
        mixed_2d, inject_2d = _up_quant(small, uw, us, ub, normed, inj_partials, hc=hc, hidden=hidden, bits=u_bits, group_size=u_gs, inject=has_inject)

    _bump("nax_calls")
    if d_bits != 0 or u_bits != 0 or i_bits != 0:
        _bump("quant_calls")
    else:
        _bump("dense_calls")
    if has_pending:
        _bump("pending_folded")

    mixed = mixed_2d.reshape(*lead, hidden)
    if not has_inject:
        return mixed
    stream = active_x.reshape(hyper_input.shape)
    inject_out = inject_2d.reshape(*lead, hc)
    return mixed, stream, inject_out


def hc_prefill_nax_read(
    owner: Any,
    hyper_input: mx.array,
    pending: tuple[mx.array, mx.array] | None = None,
    *,
    allow_fallback: bool = False,
) -> mx.array | tuple[mx.array, mx.array, mx.array] | None:
    """Drop-in ``GatedResidual`` prefill read hook (returns ``None`` if ineligible)."""
    if not enabled():
        return None
    hc = int(getattr(owner, "hc_count", 0))
    hidden = int(getattr(owner, "hidden_size", 0))
    norm = getattr(owner, "hc_norm", None)
    down = getattr(owner, "input_mix_weight_down", None)
    up = getattr(owner, "input_mix_weight_up", None)
    if norm is None or down is None or up is None:
        return None
    if getattr(down, "bias", None) is not None or getattr(up, "bias", None) is not None:
        return None
    if getattr(norm, "group_size", hidden) != hidden:
        return None

    has_inject = "block_inject_weight" in owner
    inject = owner.block_inject_weight if has_inject else None
    if inject is not None and getattr(inject, "bias", None) is not None:
        return None

    if not supported(
        hyper_input,
        norm.weight,
        down,
        up,
        inject,
        hc_count=hc,
        hidden_size=hidden,
        pending=pending,
        check_device=not allow_fallback,
    ):
        return None

    return hc_prefill_nax(
        hyper_input,
        norm.weight,
        down,
        up,
        inject,
        hc_count=hc,
        hidden_size=hidden,
        eps=float(norm.eps),
        pending=pending,
        allow_fallback=allow_fallback,
    )
