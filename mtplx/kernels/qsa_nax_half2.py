# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP16 Hi+Lo (``half2``) M5 NAX QSA Sparse Attention + ``simd_ballot``/``ctz`` Masked SDPA.

Provides clean-room, fully parameterized sparse QSA attention kernels targeting
Apple M5+ tensor units (``MTPLX_QSA_NAX_HALF2``) with safe M1-M4 / FP32 SIMD
support:

1. **``half2`` (FP16 Hi+Lo) Packed-K NAX Attention (``qsa_nax_half2`` &
   ``qsa_nax_half2_tokens``):**
   - M5 tensor units truncate FP32 MMA operands to TF32 (10-bit mantissa), while
     single-BF16 probability casts drop to 7-bit mantissa.  Here each FP32
     softmax probability ``P`` is decomposed into ``hi = half(P)`` and
     ``lo = half(P - float(hi))`` (accurate to ``2^-24``) and packed along the
     K axis into ONE ``16x32x32`` ``mpp::tensor_ops::matmul2d`` operation while
     duplicating the already-loaded ``V`` tile into both K halves in registers
     (zero extra DRAM traffic).
   - Double-buffered ping-pong score exchange cuts threadgroup barriers in half
     (1 barrier per 32-token tile vs 2).
   - Coalesced 32-lane token resolution + ``simd_ballot`` tile skip bypasses
     empty/masked 32-token tiles in one instruction and resolves out-of-mask
     lanes to a live token via ``ctz`` so uninitialized KV slots can never
     poison outputs.
   - ``simd_any(correction != 1.0f)`` lazy O-rescaling skips rescaling output
     accumulators whenever no live query head's running maximum increased.
   - Static Split-K (``N_SPLITS > 1`` when ``M * Hkv * GQA_tiles < 64``) keeps
     all GPU cores saturated even at ``M = 1, 4, 13, 15``, with a lightweight
     FP32 merge pass.  At prefill widths (``M >= 64``), ``N_SPLITS = 1`` runs
     as a single direct launch.
2. **``simd_ballot`` / ``ctz`` Masked Decode/Verify SDPA
   (``qsa_masked_sdpa_ballot``):**
   - Scans boolean masks (either dense ``[S, T]`` masks or indexed sparse
     ``[S, K_sel]`` masks) in 32-key stripes via ``simd_ballot(ok)`` — skipping
     all 32 masked keys in a single instruction when the ballot is zero, and
     stepping strictly over valid keys via ``metal::ctz``.
   - Shares each K/V load across up to 4 query heads in a simdgroup and runs on
     all Metal GPUs (M1-M5) for BF16, FP16, and FP32.

Parameterized cleanly over all GQA/KV/head-dim/selection geometries — including
Qwen4-35B-A3B (``Hq=16, Hkv=2, D=256``), Qwen3.8-Flash-Next
(``Hq=24, Hkv=2, D=256``), and Qwen4 Dense (``Hq=32/64, Hkv=4/8, D=256``),
arbitrary ``K_sel`` (512, 1024, 2048, 2052, ...), and ``L = 1..4096+`` — with
full ``mx.compile`` and native ``ReplaySite`` compatibility (zero host syncs,
static grids, device-array scalar support).
"""

from __future__ import annotations

from functools import lru_cache
import math
import operator
import os
import struct
from threading import Lock

import mlx.core as mx
import numpy as np

from mtplx import nax_detect

__all__ = [
    "DSPLIT4_ENV_SWITCH",
    "DSPLIT4_UNPAIRED_ENV_SWITCH",
    "ENV_SWITCH",
    "PAIR_ENV_SWITCH",
    "dsplit4_enabled",
    "dsplit4_unpaired_enabled",
    "available",
    "choose_n_splits",
    "enabled",
    "pair_enabled",
    "qsa_masked_sdpa_ballot",
    "qsa_nax_half2",
    "qsa_nax_half2_supported",
    "qsa_nax_half2_tokens",
    "qsa_reference_blocks",
    "qsa_reference_tokens",
    "stats",
]

ENV_SWITCH = "MTPLX_QSA_NAX_HALF2"
PAIR_ENV_SWITCH = "MTPLX_QSA_NAX_HALF2_PAIR"
DSPLIT4_ENV_SWITCH = "MTPLX_QSA_NAX_DSPLIT4"
DSPLIT4_UNPAIRED_ENV_SWITCH = "MTPLX_QSA_NAX_DSPLIT4_UNPAIRED"
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_ON_VALUES = frozenset({"1", "on", "true", "yes"})
_LOG2E = 1.4426950408889634
_NAX_DTYPES = (mx.bfloat16, mx.float16)
_ALL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_LOCK = Lock()
_STATS: dict[str, int] = {
    "nax_block_calls": 0,
    "nax_paired_calls": 0,
    "nax_dsplit4_pair_calls": 0,
    "nax_dsplit4_direct_calls": 0,
    "nax_token_calls": 0,
    "ballot_calls": 0,
    "splitk_calls": 0,
    "fallback_calls": 0,
}


def stats() -> dict[str, int]:
    """Return process-lifetime dispatch statistics for ``qsa_nax_half2``."""
    with _LOCK:
        return dict(_STATS)


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


def enabled() -> bool:
    """Whether the ``half2`` NAX QSA path is enabled (default ON)."""
    raw = (os.environ.get(ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def pair_enabled() -> bool:
    """Whether paired-query NAX QSA prefill (``GQA <= 8``) is enabled (default ON)."""
    raw = (os.environ.get(PAIR_ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def dsplit4_enabled() -> bool:
    """Whether 4-way head-dim-split single-half NAX prefill (D=256) is enabled (default ON)."""
    raw = (os.environ.get(DSPLIT4_ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def dsplit4_unpaired_enabled() -> bool:
    """Whether the unpaired direct dsplit4 lane (e.g. GQA > 8) is enabled.

    Default OFF (unmeasured live lane; explicit ``MTPLX_QSA_NAX_DSPLIT4_UNPAIRED=1``
    opt-in for A/B gating).
    """
    raw = (os.environ.get(DSPLIT4_UNPAIRED_ENV_SWITCH) or "0").strip().lower()
    return raw in _ON_VALUES


def available() -> bool:
    """True when Metal GPU + M5+ tensor units are available and enabled."""
    if not enabled():
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    return bool(nax_detect.nax_available())


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _pack_pos_total(pos_start: int | mx.array, total_tokens: int | mx.array) -> mx.array:
    """Build an ``int32[2]`` ``[pos_start, total_tokens]`` buffer without host sync."""
    if isinstance(pos_start, mx.array) or isinstance(total_tokens, mx.array):
        p0 = (
            pos_start.astype(mx.int32).reshape((1,))
            if isinstance(pos_start, mx.array)
            else mx.array([operator.index(pos_start)], dtype=mx.int32)
        )
        p1 = (
            total_tokens.astype(mx.int32).reshape((1,))
            if isinstance(total_tokens, mx.array)
            else mx.array([operator.index(total_tokens)], dtype=mx.int32)
        )
        return mx.concatenate([p0, p1], axis=0)
    return mx.array([operator.index(pos_start), operator.index(total_tokens)], dtype=mx.int32)


def _ensure_3d_sel(arr: mx.array, batch: int, rows: int, name: str) -> mx.array:
    """Normalize ``[S, K]`` (when ``B == 1``) or ``[B, S, K]`` to ``[B, S, K]``."""
    if arr.ndim == 2:
        if batch != 1 or int(arr.shape[0]) != rows:
            raise ValueError(
                f"{name} 2D shape {tuple(arr.shape)} requires B=1 and S={rows}"
            )
        return arr.reshape((1, rows, int(arr.shape[1])))
    if arr.ndim == 3:
        if int(arr.shape[0]) != batch or int(arr.shape[1]) != rows:
            raise ValueError(
                f"{name} 3D shape {tuple(arr.shape)} does not match (B={batch}, S={rows})"
            )
        return arr
    raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(arr.shape)}")


def choose_n_splits(
    rows: int,
    kv_heads: int,
    gqa_tiles: int,
    num_tiles: int,
    *,
    batch: int = 1,
    target_tgs: int = 128,
    max_splits: int | None = None,
) -> int:
    """Static Split-K schedule depending ONLY on static tensor shapes (ReplaySite-safe)."""
    base_tgs = max(1, int(batch) * int(rows) * int(kv_heads) * int(gqa_tiles))
    tiles = max(1, int(num_tiles))
    if base_tgs >= target_tgs or tiles < 4:
        return 1
    default_max = 16 if base_tgs <= 4 else 8
    cap_splits = min(int(max_splits) if max_splits is not None else default_max, tiles // 2)
    splits = 1
    while splits * 2 <= cap_splits and base_tgs * splits < target_tgs:
        splits *= 2
    return splits


# ---------------------------------------------------------------------------
# Kernel 1: Parameterized FP16 Hi+Lo (half2) NAX QSA Sparse Attention
# ---------------------------------------------------------------------------

def _build_nax_half2_header(
    head_dim: int,
    split_mode: bool,
    pair_mode: bool = False,
) -> str:
    num_sgs = 2 if head_dim >= 128 else 1
    half_dim = head_dim // num_sgs
    out_groups = half_dim // 32
    split_flag = 1 if split_mode else 0
    pair_flag = 1 if pair_mode else 0
    if out_groups not in (2, 4, 8):
        raise ValueError(f"unsupported head_dim={head_dim} for NAX half2 (out_groups={out_groups})")
    return f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define QSA_H2_UNROLL _Pragma("clang loop unroll(full)")
#define QSA_H2_HEAD_DIM {head_dim}
#define QSA_H2_NUM_SGS {num_sgs}
#define QSA_H2_HALF_DIM {half_dim}
#define QSA_H2_OUT_GROUPS {out_groups}
#define QSA_H2_SPLIT {split_flag}
#define QSA_H2_PAIR {pair_flag}

inline short2 qsa_h2_nax_coord(ushort lane) {{
    const short quad = short(lane >> 2);
    const short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    const short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{{col, row}};
}}

template <typename E>
struct QSAH2Wide8 {{
    vec<E, 8> e;
}};

template <typename E>
inline bool qsa_h2_is_16b_aligned(const device E* p) {{
    return (reinterpret_cast<size_t>(p) & 15u) == 0u;
}}

template <typename E>
inline bool qsa_h2_is_16b_aligned(const constant E* p) {{
    return (reinterpret_cast<size_t>(p) & 15u) == 0u;
}}

template <typename E>
inline vec<E, 4> qsa_h2_load4(const device E* p) {{
    return *reinterpret_cast<const device vec<E, 4>*>(p);
}}

template <typename E>
inline vec<E, 4> qsa_h2_load4(const constant E* p) {{
    return *reinterpret_cast<const constant vec<E, 4>*>(p);
}}

template <typename E>
inline QSAH2Wide8<E> qsa_h2_load16b(const device E* p) {{
    const uint4 raw = *reinterpret_cast<const device uint4*>(p);
    QSAH2Wide8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSA_H2_UNROLL for (short i = 0; i < 4; ++i) {{
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }}
    return out;
}}

template <typename E>
inline QSAH2Wide8<E> qsa_h2_load16b(const constant E* p) {{
    const uint4 raw = *reinterpret_cast<const constant uint4*>(p);
    QSAH2Wide8<E> out;
    const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
    const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
    QSA_H2_UNROLL for (short i = 0; i < 4; ++i) {{
        out.e[i] = lo[i];
        out.e[4 + i] = hi[i];
    }}
    return out;
}}

template <typename E, typename Ptr>
inline QSAH2Wide8<E> qsa_h2_load8(Ptr base, uint at, uint stride, bool unit_aligned) {{
    if (unit_aligned) {{
        if (qsa_h2_is_16b_aligned<E>(base + at)) {{
            return qsa_h2_load16b<E>(base + at);
        }}
        QSAH2Wide8<E> out;
        const vec<E, 4> lo = qsa_h2_load4<E>(base + at);
        const vec<E, 4> hi = qsa_h2_load4<E>(base + at + 4u);
        QSA_H2_UNROLL for (short i = 0; i < 4; ++i) {{
            out.e[i] = lo[i];
            out.e[4 + i] = hi[i];
        }}
        return out;
    }}
    QSAH2Wide8<E> out;
    QSA_H2_UNROLL for (short i = 0; i < 8; ++i) {{
        out.e[i] = base[at + uint(i) * stride];
    }}
    return out;
}}

#if QSA_H2_PAIR
inline uint qsa_h2_lower_bound_bid(const threadgroup uint* arr, uint len, uint target_bid) {{
    uint lo = 0u;
    uint hi = len;
    while (lo < hi) {{
        const uint mid = (lo + hi) >> 1;
        if ((arr[mid] & 0x00ffffffu) < target_bid) {{
            lo = mid + 1u;
        }} else {{
            hi = mid;
        }}
    }}
    return lo;
}}
#endif

#if QSA_H2_PAIR
#define QSA_H2_PAIR_ADVANCE(BASE, REM, CID, CURB, OK_BASE, ID_BASE, COMP)         \\
    {{                                                                            \\
        while ((REM) == 0u && (BASE) < k_len) {{                                  \\
            const int slot_i = (BASE) + int(lane);                                \\
            bool ok = false;                                                      \\
            int cand = 0x7fffffff;                                                \\
            if (slot_i < k_len) {{                                                \\
                if (bool(idx_valid[(OK_BASE) + size_t(slot_i) * ok_k_stride])) {{ \\
                    const int v = int(idx_buf[(ID_BASE) + size_t(slot_i) * id_k_stride]); \\
                    if (v >= 0 && v < (COMP) && v * BLOCK_TOKENS < cap) {{        \\
                        ok = true;                                                \\
                        cand = v;                                                 \\
                    }}                                                            \\
                }}                                                                \\
            }}                                                                    \\
            (CID) = cand;                                                         \\
            (REM) = uint(simd_vote::vote_t(simd_ballot(ok)));                     \\
            (BASE) += 32;                                                         \\
        }}                                                                        \\
        if ((REM) != 0u) {{                                                       \\
            const uint lsb = metal::ctz(REM);                                     \\
            (REM) &= ((REM) - 1u);                                                \\
            (CURB) = simd_shuffle((CID), ushort(lsb));                            \\
        }} else {{                                                                \\
            (CURB) = 0x7fffffff;                                                  \\
        }}                                                                        \\
    }}
#endif

#define QSA_H2_PV_GROUP(GROUP, DEST)                                                \\
    {{                                                                              \\
        const uint g_at = uint((GROUP) * 32) * v_step;                              \\
        const QSAH2Wide8<T> v0 = qsa_h2_load8<T>(v_lane, v_at0 + g_at, v_step, v_vec); \\
        const QSAH2Wide8<T> v1 = qsa_h2_load8<T>(v_lane, v_at1 + g_at, v_step, v_vec); \\
        QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {{                     \\
            const short at = (elem >> 2) * 8 + (elem & 3);                          \\
            pv_b[at] = v0.e[elem];                                                  \\
            pv_b[at + 4] = v1.e[elem];                                              \\
            pv_b[16 + at] = v0.e[elem];                                             \\
            pv_b[16 + at + 4] = v1.e[elem];                                         \\
            pv_a[elem] = p_hi[elem];                                                \\
            pv_a[8 + elem] = p_lo[elem];                                            \\
        }}                                                                          \\
        mm_pv.run(pv_a, pv_b, DEST);                                                \\
        if (has_hi_half) {{                                                         \\
            const QSAH2Wide8<T> v2 = qsa_h2_load8<T>(v_lane, v_at2 + g_at, v_step, v_vec); \\
            const QSAH2Wide8<T> v3 = qsa_h2_load8<T>(v_lane, v_at3 + g_at, v_step, v_vec); \\
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {{                 \\
                const short at = (elem >> 2) * 8 + (elem & 3);                      \\
                pv_b[at] = v2.e[elem];                                              \\
                pv_b[at + 4] = v3.e[elem];                                          \\
                pv_b[16 + at] = v2.e[elem];                                         \\
                pv_b[16 + at + 4] = v3.e[elem];                                     \\
                pv_a[elem] = p_hi[8 + elem];                                        \\
                pv_a[8 + elem] = p_lo[8 + elem];                                    \\
            }}                                                                      \\
            mm_pv.run(pv_a, pv_b, DEST);                                            \\
        }}                                                                          \\
    }}

#define QSA_H2_RESCALE(DEST)                                                        \\
    QSA_H2_UNROLL for (short col = 0; col < 4; ++col) {{                            \\
        DEST[col] *= correction[0];                                                 \\
        DEST[4 + col] *= correction[1];                                             \\
        DEST[8 + col] *= correction[0];                                             \\
        DEST[12 + col] *= correction[1];                                            \\
    }}

#define QSA_H2_STORE_DIRECT(GROUP, DEST)                                            \\
    {{                                                                              \\
        vec<OUT_T, 4> lo_v, hi_v;                                                   \\
        QSA_H2_UNROLL for (short c = 0; c < 4; ++c) {{                              \\
            lo_v[c] = OUT_T(DEST[row_part * 4 + c] * inv_sum);                      \\
            hi_v[c] = OUT_T(DEST[8 + row_part * 4 + c] * inv_sum);                  \\
        }}                                                                          \\
        device OUT_T* dst = out + out_base + size_t((GROUP) * 32 + 2 * int(sc.x));  \\
        *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;                       \\
        *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;                   \\
    }}

#define QSA_H2_STORE_SPLIT(GROUP, DEST)                                             \\
    {{                                                                              \\
        float4 lo_v, hi_v;                                                          \\
        QSA_H2_UNROLL for (short c = 0; c < 4; ++c) {{                              \\
            lo_v[c] = DEST[row_part * 4 + c];                                       \\
            hi_v[c] = DEST[8 + row_part * 4 + c];                                   \\
        }}                                                                          \\
        device float* dst = o_part + part_base + size_t((GROUP) * 32 + 2 * int(sc.x)); \\
        *reinterpret_cast<device float4*>(dst) = lo_v;                              \\
        *reinterpret_cast<device float4*>(dst + 4) = hi_v;                          \\
    }}
"""


_NAX_HALF2_SOURCE = r"""
    constexpr int HEAD_DIM = QSA_H2_HEAD_DIM;
    constexpr int NUM_SGS = QSA_H2_NUM_SGS;
    constexpr int HALF_DIM = QSA_H2_HALF_DIM;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int TILE_BLOCKS = 32 / BLOCK_TOKENS;
    constexpr int EXCHANGE = 32 * 16;

    const uint thread_at = thread_position_in_threadgroup.x;
    const int dim_half_owned = (NUM_SGS == 2) ? int(thread_at >> 5) : 0;
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;

    const int split = int(threadgroup_position_in_grid.x);
    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);

    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int k_len = int(idx_buf_shape[2]);

#if QSA_H2_PAIR
    (void)split;
    const int kv_head = work % kv_heads;
    const int pair_idx = work / kv_heads;
    const int r0 = pair_idx * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int q_head_base = kv_head * GQA;

    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos0 = pos_start + r0;
    const int complete_blocks0 = (query_pos0 + 1) / BLOCK_TOKENS;
    const int tail_start0 = complete_blocks0 * BLOCK_TOKENS;
    const int tail_count0 = metal::max(0, metal::min(query_pos0 + 1, total_tokens) - tail_start0);
    const int query_pos1 = pos_start + r1;
    const int complete_blocks1 = has_r1 ? ((query_pos1 + 1) / BLOCK_TOKENS) : 0;
    const int tail_start1 = complete_blocks1 * BLOCK_TOKENS;
    const int tail_count1 = has_r1
        ? metal::max(0, metal::min(query_pos1 + 1, total_tokens) - tail_start1)
        : 0;
#else
    const int gqa_tiles = (GQA + 15) / 16;

    const int gqa_tile = work % gqa_tiles;
    const int work_no_gt = work / gqa_tiles;
    const int kv_head = work_no_gt % kv_heads;
    const int row = work_no_gt / kv_heads;
    const int q_head_base = kv_head * GQA + gqa_tile * 16;
    const int live_heads = metal::min(16, GQA - gqa_tile * 16);

    int complete_blocks = 0;
    int tail_start = 0;
    int tail_count = 0;
    int total_tokens = 0;
    int num_selected_tiles = 0;
    int total_tiles = 0;
    if constexpr (TOKEN_MODE == 0) {
        const int pos_start = int(params[0]);
        total_tokens = int(params[1]);
        const int query_pos = pos_start + row;
        complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
        tail_start = complete_blocks * BLOCK_TOKENS;
        tail_count = metal::max(0, metal::min(query_pos + 1, total_tokens) - tail_start);
        num_selected_tiles = (k_len + TILE_BLOCKS - 1) / TILE_BLOCKS;
        total_tiles = num_selected_tiles + 1;
    } else {
        (void)params;
        total_tiles = (k_len + 31) / 32;
    }

    const int t_beg = (N_SPLITS == 1) ? 0 : ((split * total_tiles) / N_SPLITS);
    const int t_end = (N_SPLITS == 1) ? total_tiles : (((split + 1) * total_tiles) / N_SPLITS);
#endif

    const short2 sc = qsa_h2_nax_coord(lane);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();

    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#if QSA_H2_OUT_GROUPS >= 4
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
#if QSA_H2_OUT_GROUPS >= 8
    auto out_4 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_5 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_6 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_7 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
    QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
        out_0[elem] = 0.0f;
        out_1[elem] = 0.0f;
#if QSA_H2_OUT_GROUPS >= 4
        out_2[elem] = 0.0f;
        out_3[elem] = 0.0f;
#endif
#if QSA_H2_OUT_GROUPS >= 8
        out_4[elem] = 0.0f;
        out_5[elem] = 0.0f;
        out_6[elem] = 0.0f;
        out_7[elem] = 0.0f;
#endif
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);
    const bool q_vec = (q_step == 1u) && ((uint(q_strides[0]) & 3u) == 0u) && ((uint(q_strides[1]) & 3u) == 0u) && ((uint(q_strides[2]) & 3u) == 0u);
    const bool k_vec = (k_step == 1u) && ((uint(k_strides[0]) & 3u) == 0u) && ((uint(k_strides[1]) & 3u) == 0u) && ((uint(k_strides[2]) & 3u) == 0u);
    const bool v_vec = (v_step == 1u) && ((uint(v_strides[0]) & 3u) == 0u) && ((uint(v_strides[1]) & 3u) == 0u) && ((uint(v_strides[2]) & 3u) == 0u);

    const int lane_dim = half_base + 2 * int(sc.x);
    auto k_lane = k + (size_t(batch) * size_t(k_strides[0]) +
        size_t(kv_head) * size_t(k_strides[1]) +
        size_t(lane_dim) * size_t(k_strides[3]));
    auto v_lane = v + (size_t(batch) * size_t(v_strides[0]) +
        size_t(kv_head) * size_t(v_strides[1]) +
        size_t(lane_dim) * size_t(v_strides[3]));

    T q_frag[QK_STEPS][16];
#if QSA_H2_PAIR
    const int h_local = int(sc.y);
    QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const bool active = (h_local < GQA) && (row_part == 0 || has_r1);
            QSAH2Wide8<T> loaded;
            if (active) {
                const int q_head = q_head_base + h_local;
                const int q_row = (row_part == 0) ? r0 : r1;
                auto q_lane = q + (size_t(batch) * size_t(q_strides[0]) +
                    size_t(q_head) * size_t(q_strides[1]) +
                    size_t(q_row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_h2_load8<T>(q_lane, uint(step * 32) * q_step, q_step, q_vec);
            } else {
                QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] = loaded.e[elem];
            }
        }
    }
#else
    QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * 8;
            QSAH2Wide8<T> loaded;
            if (m_row < live_heads) {
                const int q_head = q_head_base + m_row;
                auto q_lane = q + (size_t(batch) * size_t(q_strides[0]) +
                    size_t(q_head) * size_t(q_strides[1]) +
                    size_t(row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_h2_load8<T>(q_lane, uint(step * 32) * q_step, q_step, q_vec);
            } else {
                QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] = loaded.e[elem];
            }
        }
    }
#endif

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // Compact 4 KiB TG exchange maximizes resident TGs per GPU core on Apple Silicon.
    threadgroup float exchange[2 * EXCHANGE];

#if QSA_H2_PAIR
    const int safe_r1 = has_r1 ? r1 : r0;
    const size_t id_row0_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(r0) * size_t(idx_buf_strides[1]);
    const size_t ok_row0_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(r0) * size_t(idx_valid_strides[1]);
    const size_t id_row1_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(safe_r1) * size_t(idx_buf_strides[1]);
    const size_t ok_row1_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(safe_r1) * size_t(idx_valid_strides[1]);
    const size_t id_k_stride = size_t(idx_buf_strides[2]);
    const size_t ok_k_stride = size_t(idx_valid_strides[2]);

    const int local_blk = int(lane) / BLOCK_TOKENS;
    const int within = int(lane) - local_blk * BLOCK_TOKENS;

    // Parallel 64-thread ascending union merge in TG memory for BLOCK_TOKENS==4,
    // k_len<=512, and 2 simdgroups: packs each union entry into one uint32
    //   block_idx (24b) | vis_row0 (3b << 24) | vis_row1 (3b << 27)
    // so the inner attention loop reads O(1) metadata with zero serial ballots.
    const bool use_tg_union = (BLOCK_TOKENS == 4) && (NUM_SGS == 2)
        && (k_len <= 512) && (cap <= (1 << 24) * 4);
    threadgroup uint tg_a[514];
    threadgroup uint tg_b[514];
    threadgroup uint tg_uni[1026];
    threadgroup ushort tg_dpre[514];
    threadgroup uint tg_sg_tot[2];
    threadgroup uint tg_len_a;
    threadgroup uint tg_len_b;
    threadgroup uint tg_len_u;

    int union_step = 0;
    int union_steps = 0;
    int base0 = 0;
    uint rem0 = 0u;
    int cid0 = 0x7fffffff;
    int b0 = 0x7fffffff;
    int base1 = has_r1 ? 0 : k_len;
    uint rem1 = 0u;
    int cid1 = 0x7fffffff;
    int b1 = 0x7fffffff;
    bool pair_done = false;

    if (use_tg_union) {
        const uint tid64 = thread_at;
        const uint sg_id = tid64 >> 5;
        const uint run_k = uint((k_len + 63) / 64);
        const uint ks0 = tid64 * run_k;
        const uint ks1 = metal::min(uint(k_len), ks0 + run_k);

        // Compact valid ascending complete blocks of row 0 into tg_a.
        uint a_vals[9];
        uint a_cnt = 0u;
        for (uint s = ks0; s < ks1; ++s) {
            if (bool(idx_valid[ok_row0_base + size_t(s) * ok_k_stride])) {
                const int v = int(idx_buf[id_row0_base + size_t(s) * id_k_stride]);
                if (v >= 0 && v < complete_blocks0 && v * 4 < cap) {
                    const uint vis0 = uint(metal::min(4, cap - v * 4));
                    a_vals[a_cnt++] = uint(v) | (vis0 << 24u);
                }
            }
        }
        const uint a_ex = simd_prefix_exclusive_sum(a_cnt);
        const uint a_ss = simd_sum(a_cnt);
        if (lane == 0u) tg_sg_tot[sg_id] = a_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint a_off = a_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        for (uint i = 0u; i < a_cnt; ++i) {
            tg_a[a_off + i] = a_vals[i];
        }
        if (tid64 == 0u) {
            uint la = tg_sg_tot[0] + tg_sg_tot[1];
            if (tail_count0 > 0 && tail_start0 >= 0 && tail_start0 < cap) {
                const uint tv0 = uint(metal::min(tail_count0, cap - tail_start0));
                if (tv0 > 0u) {
                    tg_a[la++] = uint(complete_blocks0) | (tv0 << 24u);
                }
            }
            tg_len_a = la;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact valid ascending complete blocks of row 1 into tg_b.
        uint b_vals[9];
        uint b_cnt = 0u;
        if (has_r1) {
            for (uint s = ks0; s < ks1; ++s) {
                if (bool(idx_valid[ok_row1_base + size_t(s) * ok_k_stride])) {
                    const int v = int(idx_buf[id_row1_base + size_t(s) * id_k_stride]);
                    if (v >= 0 && v < complete_blocks1 && v * 4 < cap) {
                        const uint vis1 = uint(metal::min(4, cap - v * 4));
                        b_vals[b_cnt++] = uint(v) | (vis1 << 27u);
                    }
                }
            }
        }
        const uint b_ex = simd_prefix_exclusive_sum(b_cnt);
        const uint b_ss = simd_sum(b_cnt);
        if (lane == 0u) tg_sg_tot[sg_id] = b_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b_off = b_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        for (uint i = 0u; i < b_cnt; ++i) {
            tg_b[b_off + i] = b_vals[i];
        }
        if (tid64 == 0u) {
            uint lb = tg_sg_tot[0] + tg_sg_tot[1];
            if (has_r1 && tail_count1 > 0 && tail_start1 >= 0 && tail_start1 < cap) {
                const uint tv1 = uint(metal::min(tail_count1, cap - tail_start1));
                if (tv1 > 0u) {
                    tg_b[lb++] = uint(complete_blocks1) | (tv1 << 27u);
                }
            }
            tg_len_b = lb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel binary-search ascending union merge into tg_uni[0..U-1].
        const uint LA = tg_len_a;
        const uint LB = tg_len_b;
        const uint run_b = (LB + 63u) / 64u;
        const uint jb0 = tid64 * run_b;
        const uint jb1 = metal::min(LB, jb0 + run_b);
        ushort saved_loA[9];
        uint dup_mask = 0u;
        uint local_dups = 0u;
        for (uint j = jb0; j < jb1; ++j) {
            const uint bj = tg_b[j];
            const uint bid_b = bj & 0x00ffffffu;
            const uint lo = qsa_h2_lower_bound_bid(tg_a, LA, bid_b);
            saved_loA[j - jb0] = ushort(lo);
            if (lo < LA && (tg_a[lo] & 0x00ffffffu) == bid_b) {
                dup_mask |= (1u << (j - jb0));
                local_dups += 1u;
            }
        }
        const uint d_ex = simd_prefix_exclusive_sum(local_dups);
        const uint d_ss = simd_sum(local_dups);
        if (lane == 0u) tg_sg_tot[sg_id] = d_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_base = d_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        const uint total_dups = tg_sg_tot[0] + tg_sg_tot[1];
        uint d_run = 0u;
        for (uint j = jb0; j < jb1; ++j) {
            const uint off_j = j - jb0;
            tg_dpre[j] = ushort(d_base + d_run);
            if (((dup_mask >> off_j) & 1u) != 0u) {
                // Disjoint write after all binary-search reads of tg_a finish.
                tg_a[saved_loA[off_j]] |= (tg_b[j] & (7u << 27u));
                d_run += 1u;
            }
        }
        if (tid64 == 0u) {
            tg_dpre[LB] = ushort(total_dups);
            tg_len_u = LA + LB - total_dups;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid64; i < LA; i += 64u) {
            const uint ai = tg_a[i];
            const uint loB = qsa_h2_lower_bound_bid(tg_b, LB, ai & 0x00ffffffu);
            const uint dst = i + loB - uint(tg_dpre[loB]);
            tg_uni[dst] = ai;
        }
        for (uint j = jb0; j < jb1; ++j) {
            if (((dup_mask >> (j - jb0)) & 1u) == 0u) {
                const uint dst = j - uint(tg_dpre[j]) + uint(saved_loA[j - jb0]);
                tg_uni[dst] = tg_b[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        union_steps = int((tg_len_u + 7u) / 8u);
        pair_done = (union_steps == 0);
    } else {
        QSA_H2_PAIR_ADVANCE(base0, rem0, cid0, b0, ok_row0_base, id_row0_base, complete_blocks0)
        if (has_r1) {
            QSA_H2_PAIR_ADVANCE(base1, rem1, cid1, b1, ok_row1_base, id_row1_base, complete_blocks1)
        }
    }

    while (!pair_done) {
        bool slot_ok0 = false;
        bool slot_ok1 = false;
        int slot_tok = 0;
        if (use_tg_union) {
            const uint u_idx = uint(union_step * 8 + local_blk);
            if (u_idx < tg_len_u) {
                const uint entry = tg_uni[u_idx];
                const int bid = int(entry & 0x00ffffffu);
                const int v0 = int((entry >> 24u) & 7u);
                const int v1 = int((entry >> 27u) & 7u);
                const int t = bid * 4 + within;
                if (t < cap) {
                    slot_ok0 = (within < v0);
                    slot_ok1 = (within < v1);
                    slot_tok = t;
                }
            }
            union_step += 1;
            if (union_step >= union_steps) {
                pair_done = true;
            }
        } else if (b0 != 0x7fffffff || b1 != 0x7fffffff) {
            for (int s = 0; s < TILE_BLOCKS; ++s) {
                if (b0 == 0x7fffffff && b1 == 0x7fffffff) {
                    break;
                }
                const int bid = metal::min(b0, b1);
                const bool in0 = (b0 == bid);
                const bool in1 = (b1 == bid);
                if (local_blk == s) {
                    const int t = bid * BLOCK_TOKENS + within;
                    if (t < cap) {
                        slot_ok0 = in0;
                        slot_ok1 = in1;
                        slot_tok = t;
                    }
                }
                if (in0) {
                    QSA_H2_PAIR_ADVANCE(base0, rem0, cid0, b0, ok_row0_base, id_row0_base, complete_blocks0)
                }
                if (in1) {
                    QSA_H2_PAIR_ADVANCE(base1, rem1, cid1, b1, ok_row1_base, id_row1_base, complete_blocks1)
                }
            }
        } else {
            pair_done = true;
            const int t = tail_start0 + int(lane);
            if (t >= 0 && t < total_tokens && t < cap) {
                if (int(lane) < tail_count0) {
                    slot_ok0 = true;
                    slot_tok = t;
                }
                if (has_r1 && complete_blocks1 == complete_blocks0 && int(lane) < tail_count1) {
                    slot_ok1 = true;
                    slot_tok = t;
                }
            }
        }

        const uint tile_mask0 = uint(simd_vote::vote_t(simd_ballot(slot_ok0)));
        const uint tile_mask1 = uint(simd_vote::vote_t(simd_ballot(slot_ok1)));
        const uint tile_mask = tile_mask0 | tile_mask1;
        if (tile_mask == 0u) {
            continue;
        }
        const int first_valid_tok = simd_shuffle(slot_tok, ushort(metal::ctz(tile_mask)));
        const int safe_tok = (slot_ok0 || slot_ok1) ? slot_tok : first_valid_tok;
#else
    const size_t id_row_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(row) * size_t(idx_buf_strides[1]);
    const size_t ok_row_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(row) * size_t(idx_valid_strides[1]);
    const size_t id_k_stride = size_t(idx_buf_strides[2]);
    const size_t ok_k_stride = size_t(idx_valid_strides[2]);

    for (int tile_index = t_beg; tile_index < t_end; ++tile_index) {
        bool slot_ok = false;
        int slot_tok = 0;
        if constexpr (TOKEN_MODE == 0) {
            const bool tail_tile = (tile_index == num_selected_tiles);
            if (tail_tile) {
                const int t = tail_start + int(lane);
                if (int(lane) < tail_count && t >= 0 && t < total_tokens && t < cap) {
                    slot_ok = true;
                    slot_tok = t;
                }
            } else {
                const int local_blk = int(lane) / BLOCK_TOKENS;
                const int within = int(lane) - local_blk * BLOCK_TOKENS;
                const int blk_slot = tile_index * TILE_BLOCKS + local_blk;
                if (blk_slot < k_len) {
                    if (bool(idx_valid[ok_row_base + size_t(blk_slot) * ok_k_stride])) {
                        const int bid = int(idx_buf[id_row_base + size_t(blk_slot) * id_k_stride]);
                        if (bid >= 0 && bid < complete_blocks) {
                            const int t = bid * BLOCK_TOKENS + within;
                            if (t < cap) {
                                slot_ok = true;
                                slot_tok = t;
                            }
                        }
                    }
                }
            }
        } else {
            const int slot = tile_index * 32 + int(lane);
            if (slot < k_len) {
                if (bool(idx_valid[ok_row_base + size_t(slot) * ok_k_stride])) {
                    const int t = int(idx_buf[id_row_base + size_t(slot) * id_k_stride]);
                    if (t >= 0 && t < cap) {
                        slot_ok = true;
                        slot_tok = t;
                    }
                }
            }
        }

        const uint tile_mask = uint(simd_vote::vote_t(simd_ballot(slot_ok)));
        if (tile_mask == 0u) {
            continue;
        }
        const int first_valid_tok = simd_shuffle(slot_tok, ushort(metal::ctz(tile_mask)));
        const int safe_tok = slot_ok ? slot_tok : first_valid_tok;
#endif

        const uint tok0 = uint(simd_shuffle(safe_tok, ushort(sc.y)));
        const uint tok1 = uint(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const uint tok2 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const uint tok3 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y + 8)));

        const uint k_at0 = tok0 * k_row;
        const uint k_at1 = tok1 * k_row;
        const uint k_at2 = tok2 * k_row;
        const uint k_at3 = tok3 * k_row;
        const uint v_at0 = tok0 * v_row;
        const uint v_at1 = tok1 * v_row;
        const uint v_at2 = tok2 * v_row;
        const uint v_at3 = tok3 * v_row;

        // QK over this half of HEAD_DIM: [16, HALF_DIM] x [32, HALF_DIM]^T -> [16, 32].
        QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
            qk_c[elem] = 0.0f;
        }
        QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                qk_a[elem] = q_frag[step][elem];
            }
            const uint d_off = uint(step * 32) * k_step;
            const QSAH2Wide8<T> l0 = qsa_h2_load8<T>(k_lane, k_at0 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l1 = qsa_h2_load8<T>(k_lane, k_at1 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l2 = qsa_h2_load8<T>(k_lane, k_at2 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l3 = qsa_h2_load8<T>(k_lane, k_at3 + d_off, k_step, k_vec);
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                const short dst_base = (elem >> 2) * 16 + (elem & 3);
                qk_b[dst_base + 0] = l0.e[elem];
                qk_b[dst_base + 4] = l1.e[elem];
                qk_b[dst_base + 8] = l2.e[elem];
                qk_b[dst_base + 12] = l3.e[elem];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        // Compact 4 KiB partial score sum between the two dim-half simdgroups.
        float scores[16];
        if constexpr (NUM_SGS == 2) {
            threadgroup float* mine = exchange + (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs = exchange + ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem];
            }
        }

        // Exact FP32 online softmax in log2 space.
        float probabilities[16];
        float correction[2];
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
#if QSA_H2_PAIR
            const bool live_row = (int(sc.y) < GQA) && (row_part == 0 || has_r1);
            const uint row_tile_mask = (row_part == 0) ? tile_mask0 : tile_mask1;
#else
            const int m_row = int(sc.y) + int(row_part) * 8;
            const bool live_row = m_row < live_heads;
            const uint row_tile_mask = tile_mask;
#endif
            float tile_max = -1.0e38f;
            QSA_H2_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_H2_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = n_half * 8 + row_part * 4 + col;
                    const uint bit = uint(n_half) * 16u + uint(sc.x) + uint(col);
                    const bool tok_ok = ((row_tile_mask >> bit) & 1u) != 0u;
                    const float score = (live_row && tok_ok)
                        ? (scores[at] * score_scale_log2)
                        : -1.0e38f;
                    probabilities[at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            const float corr = (row_max[row_part] > -1.0e37f)
                ? metal::exp2(row_max[row_part] - new_max)
                : 0.0f;
            correction[row_part] = (new_max == row_max[row_part]) ? 1.0f : corr;
            float tile_sum = 0.0f;
            QSA_H2_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_H2_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = n_half * 8 + row_part * 4 + col;
                    const float score = probabilities[at];
                    const float p = (score > -1.0e37f)
                        ? metal::exp2(score - new_max)
                        : 0.0f;
                    probabilities[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = metal::fma(row_sum[row_part], correction[row_part], tile_sum);
        }

        // Lazy O-rescaling: skip all output multiplies if no live head's max moved.
        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_H2_RESCALE(out_0)
            QSA_H2_RESCALE(out_1)
#if QSA_H2_OUT_GROUPS >= 4
            QSA_H2_RESCALE(out_2)
            QSA_H2_RESCALE(out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
            QSA_H2_RESCALE(out_4)
            QSA_H2_RESCALE(out_5)
            QSA_H2_RESCALE(out_6)
            QSA_H2_RESCALE(out_7)
#endif
        }

        // FP16 Hi+Lo (half2) decomposition: hi + lo approximates P to ~2^-24.
        half p_hi[16];
        half p_lo[16];
        QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
            const half hi = half(probabilities[elem]);
            p_hi[elem] = hi;
            p_lo[elem] = half(probabilities[elem] - float(hi));
        }

        const bool has_hi_half = ((tile_mask >> 16u) != 0u);
        QSA_H2_PV_GROUP(0, out_0)
        QSA_H2_PV_GROUP(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_PV_GROUP(2, out_2)
        QSA_H2_PV_GROUP(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_PV_GROUP(4, out_4)
        QSA_H2_PV_GROUP(5, out_5)
        QSA_H2_PV_GROUP(6, out_6)
        QSA_H2_PV_GROUP(7, out_7)
#endif
    }

    const int q_heads = int(q_shape[1]);
#if QSA_H2_PAIR
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int h_local = int(sc.y);
        if (h_local >= GQA || (row_part == 1 && !has_r1)) {
            continue;
        }
        const int q_head = q_head_base + h_local;
        const int out_row = (row_part == 0) ? r0 : r1;
        const float inv_sum = (row_sum[row_part] > 0.0f) ? (1.0f / row_sum[row_part]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(out_row))
                * size_t(HEAD_DIM))
            + size_t(half_base);
        QSA_H2_STORE_DIRECT(0, out_0)
        QSA_H2_STORE_DIRECT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_DIRECT(2, out_2)
        QSA_H2_STORE_DIRECT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_DIRECT(4, out_4)
        QSA_H2_STORE_DIRECT(5, out_5)
        QSA_H2_STORE_DIRECT(6, out_6)
        QSA_H2_STORE_DIRECT(7, out_7)
#endif
    }
#elif !QSA_H2_SPLIT
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * 8;
        if (m_row >= live_heads) {
            continue;
        }
        const int q_head = q_head_base + m_row;
        const float inv_sum = (row_sum[row_part] > 0.0f) ? (1.0f / row_sum[row_part]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(HEAD_DIM))
            + size_t(half_base);
        QSA_H2_STORE_DIRECT(0, out_0)
        QSA_H2_STORE_DIRECT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_DIRECT(2, out_2)
        QSA_H2_STORE_DIRECT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_DIRECT(4, out_4)
        QSA_H2_STORE_DIRECT(5, out_5)
        QSA_H2_STORE_DIRECT(6, out_6)
        QSA_H2_STORE_DIRECT(7, out_7)
#endif
    }
#else
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * 8;
        if (m_row >= live_heads) {
            continue;
        }
        const int q_head = q_head_base + m_row;
        const size_t ml_idx =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(N_SPLITS) + size_t(split));
        if (dim_half_owned == 0 && sc.x == 0) {
            ml_part[ml_idx * 2u + 0u] = row_max[row_part];
            ml_part[ml_idx * 2u + 1u] = row_sum[row_part];
        }
        const size_t part_base = ml_idx * size_t(HEAD_DIM) + size_t(half_base);
        QSA_H2_STORE_SPLIT(0, out_0)
        QSA_H2_STORE_SPLIT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_SPLIT(2, out_2)
        QSA_H2_STORE_SPLIT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_SPLIT(4, out_4)
        QSA_H2_STORE_SPLIT(5, out_5)
        QSA_H2_STORE_SPLIT(6, out_6)
        QSA_H2_STORE_SPLIT(7, out_7)
#endif
    }
#endif
"""


# ---------------------------------------------------------------------------
# Kernel 2: Split-K FP32 Log2-Space Merge
# ---------------------------------------------------------------------------

_MERGE_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_MERGE_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const size_t work = size_t(threadgroup_position_in_grid.x);
    const uint d0 = tid * 4u;
    if (d0 >= uint(HEAD_DIM)) {
        return;
    }

    const device float* ml_base = ml_part + work * size_t(N_SPLITS) * 2u;
    const device float* o_base = o_part + work * size_t(N_SPLITS) * size_t(HEAD_DIM) + size_t(d0);

    float max_m = -1.0e38f;
    for (int sp = 0; sp < N_SPLITS; ++sp) {
        const float l_sp = ml_base[sp * 2 + 1];
        if (l_sp > 0.0f) {
            max_m = metal::max(max_m, ml_base[sp * 2 + 0]);
        }
    }

    float tot_l = 0.0f;
    float4 acc = float4(0.0f);
    if (max_m > -1.0e37f) {
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::exp2(ml_base[sp * 2 + 0] - max_m);
                tot_l = metal::fma(l_sp, w, tot_l);
                const float4 ov = *reinterpret_cast<const device float4*>(
                    o_base + size_t(sp) * size_t(HEAD_DIM));
                acc = metal::fma(float4(w), ov, acc);
            }
        }
    }

    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    vec<OUT_T, 4> res;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        res[i] = OUT_T(acc[i] * inv_l);
    }
    *reinterpret_cast<device vec<OUT_T, 4>*>(
        out + work * size_t(HEAD_DIM) + size_t(d0)) = res;
"""


# ---------------------------------------------------------------------------
# Kernel 3: simd_ballot / ctz Masked QSA Decode/Verify SDPA (M1-M5 + FP32)
# ---------------------------------------------------------------------------

_BALLOT_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""

_BALLOT_SOURCE = r"""
    constexpr int ELEMS = HEAD_DIM / 32;
    const uint lane = thread_index_in_simdgroup;
    const int split = int(threadgroup_position_in_grid.x);
    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);

    const int q_heads = int(q_shape[1]);
    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int k_len = int(mask_shape[2]);
    const int gqa_groups = (GQA + GQA_SUB - 1) / GQA_SUB;

    const int g_grp = work % gqa_groups;
    const int work_no_g = work / gqa_groups;
    const int kv_head = work_no_g % kv_heads;
    const int row = work_no_g / kv_heads;
    const int q_head0 = kv_head * GQA + g_grp * GQA_SUB;
    const int live_sub = metal::min(GQA_SUB, GQA - g_grp * GQA_SUB);

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));
    const uint dbase = lane * uint(ELEMS);

    float q_reg[GQA_SUB][ELEMS];
    float o_reg[GQA_SUB][ELEMS];
    float m_reg[GQA_SUB];
    float l_reg[GQA_SUB];

    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        m_reg[g] = -1.0e38f;
        l_reg[g] = 0.0f;
        const bool ok_g = (g < live_sub);
        const size_t q_base = size_t(batch) * size_t(q_strides[0]) +
            size_t(ok_g ? (q_head0 + g) : 0) * size_t(q_strides[1]) +
            size_t(row) * size_t(q_strides[2]);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[g][e] = ok_g
                ? (float(q[q_base + size_t(dbase + uint(e)) * size_t(q_strides[3])]) * scale_log2)
                : 0.0f;
            o_reg[g][e] = 0.0f;
        }
    }

    const int total_stripes = (k_len + 31) / 32;
    const int s_beg = (N_SPLITS == 1) ? 0 : ((split * total_stripes) / N_SPLITS);
    const int s_end = (N_SPLITS == 1) ? total_stripes : (((split + 1) * total_stripes) / N_SPLITS);

    const size_t k_head_base = size_t(batch) * size_t(k_strides[0]) + size_t(kv_head) * size_t(k_strides[1]);
    const size_t v_head_base = size_t(batch) * size_t(v_strides[0]) + size_t(kv_head) * size_t(v_strides[1]);
    const size_t k_r_str = size_t(k_strides[2]);
    const size_t v_r_str = size_t(v_strides[2]);
    const size_t k_d_str = size_t(k_strides[3]);
    const size_t v_d_str = size_t(v_strides[3]);

    const size_t m_row_base = size_t(batch) * size_t(mask_strides[0]) + size_t(row) * size_t(mask_strides[1]);
    const size_t m_k_str = size_t(mask_strides[2]);
    const size_t i_row_base = HAS_TOKEN_IDX
        ? (size_t(batch) * size_t(token_idx_strides[0]) + size_t(row) * size_t(token_idx_strides[1]))
        : 0u;
    const size_t i_k_str = HAS_TOKEN_IDX ? size_t(token_idx_strides[2]) : 0u;

    for (int stripe = s_beg; stripe < s_end; ++stripe) {
        const int k_slot = stripe * 32 + int(lane);
        bool ok = false;
        int tok = 0;
        if (k_slot < k_len) {
            if (bool(mask[m_row_base + size_t(k_slot) * m_k_str])) {
                if constexpr (HAS_TOKEN_IDX) {
                    tok = int(token_idx[i_row_base + size_t(k_slot) * i_k_str]);
                    ok = (tok >= 0 && tok < cap);
                } else {
                    tok = k_slot;
                    ok = (tok < cap);
                }
            }
        }
        // Skip 32 masked keys in ONE instruction via simd_ballot + ctz!
        uint bits = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (bits == 0u) {
            continue;
        }
        while (bits != 0u) {
            const uint b = metal::ctz(bits);
            bits &= (bits - 1u);
            const int t = simd_shuffle(tok, ushort(b));
            const size_t kt_base = k_head_base + size_t(t) * k_r_str;
            const size_t vt_base = v_head_base + size_t(t) * v_r_str;

            float kv[ELEMS];
            float vv[ELEMS];
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                kv[e] = float(k[kt_base + size_t(dbase + uint(e)) * k_d_str]);
                vv[e] = float(v[vt_base + size_t(dbase + uint(e)) * v_d_str]);
            }

            #pragma clang loop unroll(full)
            for (int g = 0; g < GQA_SUB; ++g) {
                if (g >= live_sub) {
                    continue;
                }
                float part = 0.0f;
                #pragma clang loop unroll(full)
                for (int e = 0; e < ELEMS; ++e) {
                    part = metal::fma(q_reg[g][e], kv[e], part);
                }
                const float s = simd_sum(part);
                const float nm = metal::max(m_reg[g], s);
                const float c = (m_reg[g] > -1.0e37f) ? metal::exp2(m_reg[g] - nm) : 0.0f;
                const float factor = (nm == m_reg[g]) ? 1.0f : c;
                const float p = metal::exp2(s - nm);
                l_reg[g] = metal::fma(l_reg[g], factor, p);
                if (factor != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < ELEMS; ++e) {
                        o_reg[g][e] = metal::fma(o_reg[g][e], factor, p * vv[e]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < ELEMS; ++e) {
                        o_reg[g][e] = metal::fma(p, vv[e], o_reg[g][e]);
                    }
                }
                m_reg[g] = nm;
            }
        }
    }

#if !QSA_BALLOT_SPLIT
    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        if (g >= live_sub) {
            continue;
        }
        const int q_head = q_head0 + g;
        const float inv_l = (l_reg[g] > 0.0f) ? (1.0f / l_reg[g]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(HEAD_DIM))
            + size_t(dbase);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            out[out_base + size_t(e)] = OUT_T(o_reg[g][e] * inv_l);
        }
    }
#else
    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        if (g >= live_sub) {
            continue;
        }
        const int q_head = q_head0 + g;
        const size_t ml_idx =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(N_SPLITS) + size_t(split));
        if (lane == 0u) {
            ml_part[ml_idx * 2u + 0u] = m_reg[g];
            ml_part[ml_idx * 2u + 1u] = l_reg[g];
        }
        const size_t p_base = ml_idx * size_t(HEAD_DIM) + size_t(dbase);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            o_part[p_base + size_t(e)] = o_reg[g][e];
        }
    }
#endif
"""


@lru_cache(maxsize=16)
def _nax_half2_kernel(head_dim: int, split_mode: bool, pair_mode: bool = False):
    suffix = "split" if split_mode else ("pair" if pair_mode else "direct")
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_nax_half2_d{head_dim}_{suffix}",
        input_names=["q", "k", "v", "idx_buf", "idx_valid", "params"],
        output_names=["o_part", "ml_part"] if split_mode else ["out"],
        header=_build_nax_half2_header(head_dim, split_mode, pair_mode=pair_mode),
        source=_NAX_HALF2_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_splitk_merge",
        input_names=["o_part", "ml_part"],
        output_names=["out"],
        header=_MERGE_HEADER,
        source=_MERGE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _ballot_kernel(split_mode: bool):
    suffix = "split" if split_mode else "direct"
    flag = 1 if split_mode else 0
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_masked_sdpa_ballot_{suffix}",
        input_names=["q", "k", "v", "mask", "token_idx"],
        output_names=["o_part", "ml_part"] if split_mode else ["out"],
        header=_BALLOT_HEADER + f"#define QSA_BALLOT_SPLIT {flag}\n",
        source=_BALLOT_SOURCE,
        ensure_row_contiguous=False,
    )




# ---------------------------------------------------------------------------
# Kernel 4: 4-Way Head-Dim Split (DH=64) Single-Half NAX QSA Prefill (D=256)
# ---------------------------------------------------------------------------
# Splits D=256 across 4 simdgroups (64 dims/SG -> 2 output cooperative tiles =
# 32 floats/lane, eliminating register pressure) with double-buffered 1-barrier
# ping-pong score exchange and single-half (FP16, 10-bit mantissa) 32-token PV.
# Paired mode (GQA <= 8) runs a lightweight 128-thread ascending 2-row merge
# pre-pass so the attention kernel keeps zero union buffers in threadgroup memory.

_DSPLIT4_MERGE2_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""

_DSPLIT4_MERGE2_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint g = threadgroup_position_in_grid.x;
    const uint batch = threadgroup_position_in_grid.y;

    const int rows = int(idx_buf_shape[1]);
    const int k_len = int(idx_buf_shape[2]);
    const int pos_start = int(params[0]);
    const int cap = int(params[2]);
    const int max_out = int(params[3]);

    const int r0 = int(g) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int comp0 = (pos_start + r0 + 1) / 4;
    const int comp1 = has_r1 ? ((pos_start + r1 + 1) / 4) : 0;

    threadgroup uint tg_a[514];
    threadgroup uint tg_b[514];
    threadgroup ushort tg_dpre[514];
    threadgroup uint tg_sg_tot[4];

    const size_t id_b = size_t(batch) * size_t(idx_buf_strides[0]);
    const size_t ok_b = size_t(batch) * size_t(idx_valid_strides[0]);
    const size_t id_s1 = size_t(idx_buf_strides[1]);
    const size_t id_s2 = size_t(idx_buf_strides[2]);
    const size_t ok_s1 = size_t(idx_valid_strides[1]);
    const size_t ok_s2 = size_t(idx_valid_strides[2]);
    const size_t id0 = id_b + size_t(r0) * id_s1;
    const size_t ok0 = ok_b + size_t(r0) * ok_s1;
    const size_t id1 = id_b + size_t(has_r1 ? r1 : r0) * id_s1;
    const size_t ok1 = ok_b + size_t(has_r1 ? r1 : r0) * ok_s1;

    const uint run_k = uint((k_len + 127) / 128);
    const uint ks0 = tid * run_k;
    const uint ks1 = metal::min(uint(k_len), ks0 + run_k);

    uint av[5];
    uint ac = 0u;
    for (uint s = ks0; s < ks1; ++s) {
        if (bool(idx_valid[ok0 + size_t(s) * ok_s2])) {
            const int v = int(idx_buf[id0 + size_t(s) * id_s2]);
            if (v >= 0 && v < comp0 && v * 4 < cap) {
                av[ac++] = (uint(v) << 8u) | 1u;
            }
        }
    }
    const uint aex = simd_prefix_exclusive_sum(ac);
    const uint ass = simd_sum(ac);
    if (lane == 0u) tg_sg_tot[sg] = ass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint aoff = aex;
    uint LA = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) aoff += tg_sg_tot[s];
        LA += tg_sg_tot[s];
    }
    for (uint i = 0u; i < ac; ++i) tg_a[aoff + i] = av[i];

    uint bv[5];
    uint bc = 0u;
    if (has_r1) {
        for (uint s = ks0; s < ks1; ++s) {
            if (bool(idx_valid[ok1 + size_t(s) * ok_s2])) {
                const int v = int(idx_buf[id1 + size_t(s) * id_s2]);
                if (v >= 0 && v < comp1 && v * 4 < cap) {
                    bv[bc++] = (uint(v) << 8u) | 2u;
                }
            }
        }
    }
    const uint bex = simd_prefix_exclusive_sum(bc);
    const uint bss = simd_sum(bc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_sg_tot[sg] = bss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint boff = bex;
    uint LB = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) boff += tg_sg_tot[s];
        LB += tg_sg_tot[s];
    }
    for (uint i = 0u; i < bc; ++i) tg_b[boff + i] = bv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint run_b = (LB + 127u) / 128u;
    const uint jb0 = tid * run_b;
    const uint jb1 = metal::min(LB, jb0 + run_b);
    ushort saved_lo[5];
    uint dmask = 0u;
    uint ldups = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint bid_b = tg_b[j] >> 8u;
        uint lo = 0u;
        uint hi = LA;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_a[mid] >> 8u) < bid_b) lo = mid + 1u; else hi = mid;
        }
        saved_lo[j - jb0] = ushort(lo);
        if (lo < LA && (tg_a[lo] >> 8u) == bid_b) {
            dmask |= (1u << (j - jb0));
            ldups += 1u;
        }
    }
    const uint dex = simd_prefix_exclusive_sum(ldups);
    const uint dss = simd_sum(ldups);
    if (lane == 0u) tg_sg_tot[sg] = dss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dbase = dex;
    uint tot_dups = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) dbase += tg_sg_tot[s];
        tot_dups += tg_sg_tot[s];
    }
    uint drun = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint oj = j - jb0;
        tg_dpre[j] = ushort(dbase + drun);
        if (((dmask >> oj) & 1u) != 0u) {
            tg_a[saved_lo[oj]] |= 2u;
            drun += 1u;
        }
    }
    const size_t n_groups = size_t((rows + 1) / 2);
    const size_t g_flat = size_t(batch) * n_groups + size_t(g);
    if (tid == 0u) {
        tg_dpre[LB] = ushort(tot_dups);
        out_counts[g_flat] = metal::min(int(LA + LB - tot_dups), max_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t ob = g_flat * size_t(max_out);
    for (uint i = tid; i < LA; i += 128u) {
        const uint ai = tg_a[i];
        const uint bid_a = ai >> 8u;
        uint lo = 0u;
        uint hi = LB;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_b[mid] >> 8u) < bid_a) lo = mid + 1u; else hi = mid;
        }
        const uint dst = i + lo - uint(tg_dpre[lo]);
        if (int(dst) < max_out) out_entries[ob + size_t(dst)] = ai;
    }
    for (uint j = jb0; j < jb1; ++j) {
        if (((dmask >> (j - jb0)) & 1u) == 0u) {
            const uint dst = j - uint(tg_dpre[j]) + uint(saved_lo[j - jb0]);
            if (int(dst) < max_out) out_entries[ob + size_t(dst)] = tg_b[j];
        }
    }
"""


def _build_dsplit4_header(pair_mode: bool) -> str:
    pair_flag = 1 if pair_mode else 0
    return f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define QSA_DSPLIT4_UNROLL _Pragma("clang loop unroll(full)")
#define QSA_DSPLIT4_PAIR {pair_flag}

inline short2 qsa_dsplit4_coord(ushort lane) {{
    const short quad = short(lane >> 2);
    const short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    const short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{{col, row}};
}}

template <typename E>
struct QSADsplit4Wide8 {{
    vec<E, 8> e;
}};

template <typename E>
inline bool qsa_dsplit4_is_16b_aligned(const device E* p) {{
    return (reinterpret_cast<size_t>(p) & 15u) == 0u;
}}

template <typename E>
inline QSADsplit4Wide8<E> qsa_dsplit4_load8(const device E* base, size_t at, uint stride, bool unit_aligned) {{
    if (unit_aligned) {{
        const device E* p = base + at;
        if (qsa_dsplit4_is_16b_aligned<E>(p)) {{
            const uint4 raw = *reinterpret_cast<const device uint4*>(p);
            QSADsplit4Wide8<E> out;
            const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
            const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
            QSA_DSPLIT4_UNROLL for (short i = 0; i < 4; ++i) {{
                out.e[i] = lo[i];
                out.e[4 + i] = hi[i];
            }}
            return out;
        }}
        QSADsplit4Wide8<E> out;
        const vec<E, 4> lo = *reinterpret_cast<const device vec<E, 4>*>(p);
        const vec<E, 4> hi = *reinterpret_cast<const device vec<E, 4>*>(p + 4);
        QSA_DSPLIT4_UNROLL for (short i = 0; i < 4; ++i) {{
            out.e[i] = lo[i];
            out.e[4 + i] = hi[i];
        }}
        return out;
    }}
    QSADsplit4Wide8<E> out;
    QSA_DSPLIT4_UNROLL for (short i = 0; i < 8; ++i) {{
        out.e[i] = base[at + size_t(uint(i) * stride)];
    }}
    return out;
}}

#define QSA_DSPLIT4_RESCALE(DEST)                                               \\
    QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {{                         \\
        DEST[c] *= corr[0];                                                 \\
        DEST[4 + c] *= corr[1];                                             \\
        DEST[8 + c] *= corr[0];                                             \\
        DEST[12 + c] *= corr[1];                                            \\
    }}

#define QSA_DSPLIT4_PV_GROUP(GRP, DEST)                                         \\
    {{                                                                      \\
        const size_t ga = size_t(uint((GRP) * 32) * v_step);                \\
        const QSADsplit4Wide8<T> v0 = qsa_dsplit4_load8<T>(v_lane, v_at0 + ga, v_step, v_vec); \\
        const QSADsplit4Wide8<T> v1 = qsa_dsplit4_load8<T>(v_lane, v_at1 + ga, v_step, v_vec); \\
        const QSADsplit4Wide8<T> v2 = qsa_dsplit4_load8<T>(v_lane, v_at2 + ga, v_step, v_vec); \\
        const QSADsplit4Wide8<T> v3 = qsa_dsplit4_load8<T>(v_lane, v_at3 + ga, v_step, v_vec); \\
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {{                     \\
            const short at = (e >> 2) * 8 + (e & 3);                        \\
            pv_b[at] = v0.e[e];                                             \\
            pv_b[at + 4] = v1.e[e];                                         \\
            pv_b[16 + at] = v2.e[e];                                        \\
            pv_b[20 + at] = v3.e[e];                                        \\
        }}                                                                  \\
        mm_pv.run(pv_a, pv_b, DEST);                                        \\
    }}
"""


_DSPLIT4_SOURCE = r"""
    constexpr int HEAD_DIM = 256;
    constexpr int DH = 64;
    constexpr int EXCHANGE = 32 * 16;

    const uint tid = thread_position_in_threadgroup.x;
    const int sg_d = int(tid >> 5); // 0..3
    const ushort lane = ushort(tid & 31u);
    const int dh_base = sg_d * DH;

    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);
    const int q_heads = int(q_shape[1]);
    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const short2 sc = qsa_dsplit4_coord(lane);
    const int lane_dim = dh_base + 2 * int(sc.x);

#if QSA_DSPLIT4_PAIR
    const int max_u = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 7) / 8;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int g = w2 / kv_heads;
    const int r_base = g * 2;
    const size_t u_row_base = (size_t(batch) * size_t(u_entries_shape[1]) + size_t(g)) * size_t(max_u);
    const int u_cnt = metal::min(u_counts[size_t(batch) * size_t(u_counts_shape[1]) + size_t(g)], max_u);
    const int n_blk_tiles = (u_cnt + 7) / 8;
    const int base_tail = ((pos_start + r_base) / 4) * 4;
    const int n_tiles = n_blk_tiles;
#else
    const int k_len = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 15) / 16;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int row = w2 / kv_heads;
    const int q_pos = pos_start + row;
    const int comp_blk = (q_pos + 1) / 4;
    const int tail_start = comp_blk * 4;
    const int tail_cnt = metal::max(0, metal::min(q_pos + 1, total_tokens) - tail_start);
    const int n_sel_tiles = (k_len + 7) / 8;
    const size_t id_rb = size_t(batch) * size_t(u_entries_strides[0]) + size_t(row) * size_t(u_entries_strides[1]);
    const size_t ok_rb = size_t(batch) * size_t(u_counts_strides[0]) + size_t(row) * size_t(u_counts_strides[1]);
    const size_t id_ks = size_t(u_entries_strides[2]);
    const size_t ok_ks = size_t(u_counts_strides[2]);
    const int n_tiles = n_sel_tiles;
#endif

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();
    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const size_t k_row = size_t(k_strides[2]);
    const size_t v_row = size_t(v_strides[2]);
    const bool q_vec = (q_step == 1u) && ((uint(q_strides[0]) & 3u) == 0u) && ((uint(q_strides[1]) & 3u) == 0u) && ((uint(q_strides[2]) & 3u) == 0u);
    const bool k_vec = (k_step == 1u) && ((uint(k_strides[0]) & 3u) == 0u) && ((uint(k_strides[1]) & 3u) == 0u) && ((uint(k_strides[2]) & 3u) == 0u);
    const bool v_vec = (v_step == 1u) && ((uint(v_strides[0]) & 3u) == 0u) && ((uint(v_strides[1]) & 3u) == 0u) && ((uint(v_strides[2]) & 3u) == 0u);

    int my_qh[2], my_qr[2];
    bool my_live[2];
    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
#if QSA_DSPLIT4_PAIR
        const int hl = h_tile * 8 + int(sc.y);
        my_qr[rp] = r_base + int(rp);
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA) && (my_qr[rp] < rows);
#else
        const int hl = h_tile * 16 + int(sc.y) + int(rp) * 8;
        my_qr[rp] = row;
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA);
#endif
    }

    T q_frag[2][16];
    QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            QSADsplit4Wide8<T> ld;
            if (my_live[rp]) {
                const device T* q_lane = q + (size_t(batch) * size_t(q_strides[0])
                    + size_t(my_qh[rp]) * size_t(q_strides[1])
                    + size_t(my_qr[rp]) * size_t(q_strides[2])
                    + size_t(lane_dim) * size_t(q_step));
                ld = qsa_dsplit4_load8<T>(q_lane, size_t(uint(step * 32) * q_step), q_step, q_vec);
            } else {
                QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) ld.e[e] = T(0);
            }
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[step][(e >> 2) * 8 + rp * 4 + (e & 3)] = ld.e[e];
            }
        }
    }

    const device T* k_lane = k + (size_t(batch) * size_t(k_strides[0])
        + size_t(kv_head) * size_t(k_strides[1])
        + size_t(lane_dim) * size_t(k_step));
    const device T* v_lane = v + (size_t(batch) * size_t(v_strides[0])
        + size_t(kv_head) * size_t(v_strides[1])
        + size_t(lane_dim) * size_t(v_step));

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // Double-buffered ping-pong score exchange (16 KB): 1 barrier per 32-token tile.
    threadgroup float exchange[2 * 4 * EXCHANGE];
    int ping = 0;

    for (int tile = 0; tile <= n_tiles; ++tile) {
#if QSA_DSPLIT4_PAIR
        int tok = 0;
        uint rmask = 0u;
        if (tile < n_blk_tiles) {
            const int u_i = tile * 8 + int(lane >> 2);
            const int wi = int(lane & 3u);
            if (u_i < u_cnt) {
                const uint entry = u_entries[u_row_base + size_t(u_i)];
                const int t = int(entry >> 8u) * 4 + wi;
                if (t >= 0 && t < cap) {
                    tok = t;
                    rmask = entry & 3u;
                }
            }
        } else {
            const int t = base_tail + int(lane);
            if (int(lane) < 8 && t >= 0 && t < total_tokens && t < cap) {
                uint m = 0u;
                for (int qi = 0; qi < 2; ++qi) {
                    const int qr = r_base + qi;
                    if (qr < rows) {
                        const int qp = pos_start + qr;
                        const int ts = ((qp + 1) / 4) * 4;
                        if (t >= ts && t <= qp) m |= (1u << uint(qi));
                    }
                }
                if (m != 0u) {
                    tok = t;
                    rmask = m;
                }
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(rmask != 0u)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = (rmask != 0u) ? tok : first_t;
        const uint qm0 = uint(simd_vote::vote_t(simd_ballot((rmask & 1u) != 0u)));
        const uint qm1 = uint(simd_vote::vote_t(simd_ballot((rmask & 2u) != 0u)));
#else
        bool ok = false;
        int tok = 0;
        if (tile < n_sel_tiles) {
            const int bs = tile * 8 + int(lane >> 2);
            if (bs < k_len && bool(u_counts[ok_rb + size_t(bs) * ok_ks])) {
                const int bid = int(u_entries[id_rb + size_t(bs) * id_ks]);
                if (bid >= 0 && bid < comp_blk) {
                    const int t = bid * 4 + int(lane & 3u);
                    if (t < cap) {
                        ok = true;
                        tok = t;
                    }
                }
            }
        } else {
            const int t = tail_start + int(lane);
            if (int(lane) < tail_cnt && t >= 0 && t < total_tokens && t < cap) {
                ok = true;
                tok = t;
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = ok ? tok : first_t;
        const uint qm0 = any_m;
        const uint qm1 = any_m;
#endif
        const uint tok0 = uint(simd_shuffle(safe_tok, ushort(sc.y)));
        const uint tok1 = uint(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const uint tok2 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const uint tok3 = uint(simd_shuffle(safe_tok, ushort(24 + sc.y)));
        const size_t k_at0 = size_t(tok0) * k_row;
        const size_t k_at1 = size_t(tok1) * k_row;
        const size_t k_at2 = size_t(tok2) * k_row;
        const size_t k_at3 = size_t(tok3) * k_row;
        const size_t v_at0 = size_t(tok0) * v_row;
        const size_t v_at1 = size_t(tok1) * v_row;
        const size_t v_at2 = size_t(tok2) * v_row;
        const size_t v_at3 = size_t(tok3) * v_row;

        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_c[e] = 0.0f;
        QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_a[e] = q_frag[step][e];
            const size_t d_off = size_t(uint(step * 32) * k_step);
            const QSADsplit4Wide8<T> l0 = qsa_dsplit4_load8<T>(k_lane, k_at0 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l1 = qsa_dsplit4_load8<T>(k_lane, k_at1 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l2 = qsa_dsplit4_load8<T>(k_lane, k_at2 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l3 = qsa_dsplit4_load8<T>(k_lane, k_at3 + d_off, k_step, k_vec);
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                const short db = (e >> 2) * 16 + (e & 3);
                qk_b[db] = l0.e[e];
                qk_b[db + 4] = l1.e[e];
                qk_b[db + 8] = l2.e[e];
                qk_b[db + 12] = l3.e[e];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const int ex_base = ping * 4 * EXCHANGE;
        threadgroup float* mine = exchange + (ex_base + sg_d * EXCHANGE + int(lane) * 16);
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) mine[e] = qk_c[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* p0 = exchange + (ex_base + 0 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p1 = exchange + (ex_base + 1 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p2 = exchange + (ex_base + 2 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p3 = exchange + (ex_base + 3 * EXCHANGE + int(lane) * 16);
        float scores[16];
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
            scores[e] = (p0[e] + p1[e]) + (p2[e] + p3[e]);
        }
        ping ^= 1;

        float probs[16];
        float corr[2];
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const uint rtm = (rp == 0) ? qm0 : qm1;
            float tmax = -1.0e38f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(col);
                    const bool ok_t = my_live[rp] && (((rtm >> bit) & 1u) != 0u);
                    const float sc_v = ok_t ? (scores[at] * score_scale_log2) : -1.0e38f;
                    probs[at] = sc_v;
                    tmax = metal::max(tmax, sc_v);
                }
            }
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            const float nmax = metal::max(row_max[rp], tmax);
            const float c_v = (row_max[rp] > -1.0e37f) ? metal::exp2(row_max[rp] - nmax) : 0.0f;
            corr[rp] = (nmax == row_max[rp]) ? 1.0f : c_v;
            float tsum = 0.0f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const float p = (probs[at] > -1.0e37f) ? metal::exp2(probs[at] - nmax) : 0.0f;
                    probs[at] = p;
                    tsum += p;
                }
            }
            tsum += simd_shuffle_xor(tsum, ushort(1));
            tsum += simd_shuffle_xor(tsum, ushort(8));
            row_max[rp] = nmax;
            row_sum[rp] = metal::fma(row_sum[rp], corr[rp], tsum);
        }

        if (simd_any(corr[0] != 1.0f || corr[1] != 1.0f)) {
            QSA_DSPLIT4_RESCALE(out_0)
            QSA_DSPLIT4_RESCALE(out_1)
        }
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) pv_a[e] = half(probs[e]);
        QSA_DSPLIT4_PV_GROUP(0, out_0)
        QSA_DSPLIT4_PV_GROUP(1, out_1)
    }

    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
        if (!my_live[rp]) continue;
        const float inv_s = (row_sum[rp] > 0.0f) ? (1.0f / row_sum[rp]) : 0.0f;
        const size_t ob =
            (((size_t(batch) * size_t(q_heads) + size_t(my_qh[rp])) * size_t(rows) + size_t(my_qr[rp]))
                * size_t(HEAD_DIM))
            + size_t(dh_base);
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_0[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_0[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_1[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_1[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(32 + 2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
    }
"""


@lru_cache(maxsize=2)
def _dsplit4_merge2_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_dsplit4_merge2",
        input_names=["idx_buf", "idx_valid", "params"],
        output_names=["out_entries", "out_counts"],
        header=_DSPLIT4_MERGE2_HEADER,
        source=_DSPLIT4_MERGE2_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=4)
def _dsplit4_nax_kernel(pair_mode: bool):
    suffix = "pair" if pair_mode else "direct"
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_nax_dsplit4_{suffix}",
        input_names=["q", "k", "v", "u_entries", "u_counts", "params"],
        output_names=["out"],
        header=_build_dsplit4_header(pair_mode),
        source=_DSPLIT4_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _dummy_i32() -> mx.array:
    return mx.zeros((1, 1, 1), dtype=mx.int32)


def _run_merge(
    o_part: mx.array,
    ml_part: mx.array,
    *,
    batch: int,
    q_heads: int,
    rows: int,
    head_dim: int,
    n_splits: int,
    out_dtype: mx.Dtype,
) -> mx.array:
    threads = max(32, ((head_dim // 4 + 31) // 32) * 32)
    work = batch * q_heads * rows
    (out,) = _merge_kernel()(
        inputs=[o_part, ml_part],
        template=[
            ("OUT_T", out_dtype),
            ("HEAD_DIM", head_dim),
            ("N_SPLITS", n_splits),
        ],
        grid=(work * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, q_heads, rows, head_dim)],
        output_dtypes=[out_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def qsa_nax_half2_supported(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    compress_ratio: int = 4,
    check_device: bool = True,
) -> bool:
    """Return True when the M5 NAX ``half2`` kernel can serve ``(queries, keys, values)``."""
    if check_device and not available():
        return False
    if not (
        isinstance(queries, mx.array)
        and isinstance(keys, mx.array)
        and isinstance(values, mx.array)
    ):
        return False
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return False
    if queries.dtype not in _NAX_DTYPES or keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return False
    b, hq, rows, hd = (int(x) for x in queries.shape)
    kb, hkv, cap, kd = (int(x) for x in keys.shape)
    if b <= 0 or rows <= 0 or hkv <= 0 or hq <= 0 or hq % hkv != 0:
        return False
    if kb != b or kd != hd or cap <= 0 or tuple(int(x) for x in values.shape) != (kb, hkv, cap, kd):
        return False
    if hd not in (64, 128, 256, 512):
        return False
    r = int(compress_ratio)
    if r <= 0 or 32 % r != 0:
        return False
    return True


def _dispatch_nax_half2(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    idx_3d: mx.array,
    valid_3d: mx.array,
    params: mx.array,
    *,
    scale: float,
    token_mode: int,
    compress_ratio: int,
    output_dtype: mx.Dtype,
    n_splits: int | None,
    paired: bool | None = None,
) -> mx.array:
    b, hq, rows, hd = (int(x) for x in queries.shape)
    hkv = int(keys.shape[1])
    gqa = hq // hkv
    gqa_tiles = (gqa + 15) // 16
    k_len = int(idx_3d.shape[2])
    tile_blocks = 32 // compress_ratio
    total_tiles = ((k_len + tile_blocks - 1) // tile_blocks + 1) if token_mode == 0 else ((k_len + 31) // 32)
    pair_eligible = (token_mode == 0) and (gqa <= 8) and (rows >= 2)
    pair_rows = (rows + 1) // 2
    if paired is True:
        use_pair = pair_eligible
    elif paired is False:
        use_pair = False
    elif pair_eligible and pair_enabled():
        if n_splits is not None:
            use_pair = int(n_splits) <= 1
        else:
            auto_splits = choose_n_splits(rows, hkv, gqa_tiles, total_tiles, batch=b)
            use_pair = (auto_splits == 1) or (b * pair_rows * hkv >= 32)
    else:
        use_pair = False

    threads = 64 if hd >= 128 else 32
    scale_log2_bits = _f32_bits(float(scale) * _LOG2E)

    # Prefill 4-way head-dim-split single-half NAX fast path (D=256, ratio=4, rows>=64).
    # Keeps small decode/verify windows (rows<64) and Split-K paths on existing half2 kernels.
    # Unpaired direct lane (GQA > 8, e.g. Flash-Next) stays OFF by default until live-gated.
    if (
        dsplit4_enabled()
        and token_mode == 0
        and hd == 256
        and compress_ratio == 4
        and rows >= 64
        and (n_splits is None or int(n_splits) <= 1)
    ):
        cap = int(keys.shape[2])
        if use_pair and k_len <= 512 and cap <= (1 << 24) * 4:
            _bump("nax_paired_calls")
            _bump("nax_dsplit4_pair_calls")
            max_u = max(1, min(k_len * 2, (cap + 3) // 4))
            m_params = mx.concatenate(
                [params.astype(mx.int32).reshape((2,)), mx.array([cap, max_u], dtype=mx.int32)],
                axis=0,
            )
            u_entries, u_counts = _dsplit4_merge2_kernel()(
                inputs=[idx_3d, valid_3d, m_params],
                grid=(pair_rows * 128, b, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(b, pair_rows, max_u), (b, pair_rows)],
                output_dtypes=[mx.uint32, mx.int32],
            )
            h_tiles_p = (gqa + 7) // 8
            (out,) = _dsplit4_nax_kernel(True)(
                inputs=[queries, keys, values, u_entries, u_counts, params],
                template=[
                    ("T", queries.dtype),
                    ("OUT_T", output_dtype),
                    ("GQA", gqa),
                    ("SCALE_LOG2_BITS", scale_log2_bits),
                ],
                grid=(128, pair_rows * hkv * h_tiles_p, b),
                threadgroup=(128, 1, 1),
                output_shapes=[(b, hq, rows, hd)],
                output_dtypes=[output_dtype],
            )
            return out
        if dsplit4_unpaired_enabled():
            _bump("nax_dsplit4_direct_calls")
            (out,) = _dsplit4_nax_kernel(False)(
                inputs=[queries, keys, values, idx_3d, valid_3d, params],
                template=[
                    ("T", queries.dtype),
                    ("OUT_T", output_dtype),
                    ("GQA", gqa),
                    ("SCALE_LOG2_BITS", scale_log2_bits),
                ],
                grid=(128, rows * hkv * gqa_tiles, b),
                threadgroup=(128, 1, 1),
                output_shapes=[(b, hq, rows, hd)],
                output_dtypes=[output_dtype],
            )
            return out

    if use_pair:
        _bump("nax_paired_calls")
        template = [
            ("T", queries.dtype),
            ("OUT_T", output_dtype),
            ("GQA", gqa),
            ("BLOCK_TOKENS", compress_ratio),
            ("TOKEN_MODE", 0),
            ("N_SPLITS", 1),
            ("SCALE_LOG2_BITS", scale_log2_bits),
        ]
        grid = (threads, pair_rows * hkv, b)
        tg = (threads, 1, 1)
        (out,) = _nax_half2_kernel(hd, False, pair_mode=True)(
            inputs=[queries, keys, values, idx_3d, valid_3d, params],
            template=template,
            grid=grid,
            threadgroup=tg,
            output_shapes=[(b, hq, rows, hd)],
            output_dtypes=[output_dtype],
        )
        return out

    splits = (
        int(n_splits)
        if n_splits is not None
        else choose_n_splits(rows, hkv, gqa_tiles, total_tiles, batch=b)
    )
    splits = max(1, min(splits, max(1, total_tiles)))

    template = [
        ("T", queries.dtype),
        ("OUT_T", output_dtype),
        ("GQA", gqa),
        ("BLOCK_TOKENS", compress_ratio),
        ("TOKEN_MODE", token_mode),
        ("N_SPLITS", splits),
        ("SCALE_LOG2_BITS", scale_log2_bits),
    ]
    grid = (splits * threads, rows * hkv * gqa_tiles, b)
    tg = (threads, 1, 1)

    if splits == 1:
        (out,) = _nax_half2_kernel(hd, False, pair_mode=False)(
            inputs=[queries, keys, values, idx_3d, valid_3d, params],
            template=template,
            grid=grid,
            threadgroup=tg,
            output_shapes=[(b, hq, rows, hd)],
            output_dtypes=[output_dtype],
        )
        return out

    _bump("splitk_calls")
    o_part, ml_part = _nax_half2_kernel(hd, True, pair_mode=False)(
        inputs=[queries, keys, values, idx_3d, valid_3d, params],
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=[
            (b, hq, rows, splits, hd),
            (b, hq, rows, splits, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _run_merge(
        o_part,
        ml_part,
        batch=b,
        q_heads=hq,
        rows=rows,
        head_dim=hd,
        n_splits=splits,
        out_dtype=output_dtype,
    )


def qsa_masked_sdpa_ballot(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    mask: mx.array,
    *,
    token_idx: mx.array | None = None,
    scale: float,
    output_dtype: mx.Dtype | None = None,
    n_splits: int | None = None,
) -> mx.array:
    """Masked QSA decode/verify SDPA with ``simd_ballot`` / ``ctz`` 32-key skip.

    Supports both dense boolean masks ``mask[S, T]`` (``token_idx=None``) and
    indexed sparse masks ``mask[S, K_sel]`` paired with ``token_idx[S, K_sel]``.
    Runs on M1-M5 Metal GPUs for BF16, FP16, and FP32, and is 100% compatible
    with ``mx.compile`` and ``ReplaySite``.
    """
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        raise ValueError("queries, keys, and values must be rank-4 [B, H, S/T, D]")
    b, hq, rows, hd = (int(x) for x in queries.shape)
    kb, hkv, cap, kd = (int(x) for x in keys.shape)
    if kb != b or kd != hd or hkv <= 0 or hq % hkv != 0 or hd % 32 != 0:
        raise ValueError(f"invalid Q/K shapes: q={tuple(queries.shape)}, k={tuple(keys.shape)}")
    if tuple(int(x) for x in values.shape) != (kb, hkv, cap, kd):
        raise ValueError("values shape must match keys shape")
    if queries.dtype not in _ALL_DTYPES or keys.dtype != queries.dtype or values.dtype != queries.dtype:
        raise ValueError(f"unsupported Q/K/V dtypes: {queries.dtype}, {keys.dtype}, {values.dtype}")

    out_dtype = output_dtype if output_dtype is not None else queries.dtype
    mask_3d = _ensure_3d_sel(mask, b, rows, "mask").astype(mx.bool_)
    k_len = int(mask_3d.shape[2])
    has_idx = token_idx is not None
    if has_idx:
        idx_3d = _ensure_3d_sel(token_idx, b, rows, "token_idx").astype(mx.int32)
        if int(idx_3d.shape[2]) != k_len:
            raise ValueError(f"token_idx K={idx_3d.shape[2]} != mask K={k_len}")
    else:
        idx_3d = _dummy_i32()

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        _bump("fallback_calls")
        if has_idx:
            return qsa_reference_tokens(
                queries, keys, values, idx_3d, mask_3d, scale=scale, output_dtype=out_dtype
            )
        idx_dense = mx.broadcast_to(
            mx.arange(k_len, dtype=mx.int32)[None, None, :], (b, rows, k_len)
        )
        return qsa_reference_tokens(
            queries, keys, values, idx_dense, mask_3d, scale=scale, output_dtype=out_dtype
        )

    gqa = hq // hkv
    gqa_sub = 4 if (gqa % 4 == 0 and hd <= 256) else (2 if gqa % 2 == 0 else 1)
    gqa_groups = (gqa + gqa_sub - 1) // gqa_sub
    total_stripes = max(1, (k_len + 31) // 32)
    splits = (
        int(n_splits)
        if n_splits is not None
        else choose_n_splits(rows, hkv, gqa_groups, total_stripes, batch=b)
    )
    splits = max(1, min(splits, total_stripes))
    scale_log2_bits = _f32_bits(float(scale) * _LOG2E)

    template = [
        ("T", queries.dtype),
        ("OUT_T", out_dtype),
        ("HEAD_DIM", hd),
        ("GQA", gqa),
        ("GQA_SUB", gqa_sub),
        ("HAS_TOKEN_IDX", has_idx),
        ("N_SPLITS", splits),
        ("SCALE_LOG2_BITS", scale_log2_bits),
    ]
    grid = (splits * 32, rows * hkv * gqa_groups, b)
    tg = (32, 1, 1)
    _bump("ballot_calls")

    if splits == 1:
        (out,) = _ballot_kernel(False)(
            inputs=[queries, keys, values, mask_3d, idx_3d],
            template=template,
            grid=grid,
            threadgroup=tg,
            output_shapes=[(b, hq, rows, hd)],
            output_dtypes=[out_dtype],
        )
        return out

    _bump("splitk_calls")
    o_part, ml_part = _ballot_kernel(True)(
        inputs=[queries, keys, values, mask_3d, idx_3d],
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=[
            (b, hq, rows, splits, hd),
            (b, hq, rows, splits, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _run_merge(
        o_part,
        ml_part,
        batch=b,
        q_heads=hq,
        rows=rows,
        head_dim=hd,
        n_splits=splits,
        out_dtype=out_dtype,
    )


def _blocks_to_token_list(
    block_ids_3d: mx.array,
    block_valid_3d: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    compress_ratio: int,
) -> tuple[mx.array, mx.array]:
    """Expand ``[B, S, K_blk]`` block selections + causal tail into ``[B, S, K_blk*R + R]``."""
    b, rows, _ = (int(x) for x in block_ids_3d.shape)
    r = int(compress_ratio)
    p0 = (
        pos_start.astype(mx.int32).reshape(())
        if isinstance(pos_start, mx.array)
        else mx.array(int(pos_start), dtype=mx.int32)
    )
    tot = (
        total_tokens.astype(mx.int32).reshape(())
        if isinstance(total_tokens, mx.array)
        else mx.array(int(total_tokens), dtype=mx.int32)
    )
    qpos = p0 + mx.arange(rows, dtype=mx.int32)
    complete = (qpos + 1) // r
    ar = mx.arange(r, dtype=mx.int32)

    blk_ok = block_valid_3d & (block_ids_3d >= 0) & (block_ids_3d < complete[None, :, None])
    tok_blocks = (block_ids_3d.astype(mx.int32)[..., None] * r + ar).reshape((b, rows, -1))
    blocks_ok = mx.repeat(blk_ok, r, axis=2)

    tail_tok = complete[:, None] * r + ar[None, :]
    tail_ok = (tail_tok <= qpos[:, None]) & (tail_tok < tot)
    tail_tok_3d = mx.broadcast_to(tail_tok[None, :, :], (b, rows, r))
    tail_ok_3d = mx.broadcast_to(tail_ok[None, :, :], (b, rows, r))

    tok_idx = mx.concatenate([tok_blocks, tail_tok_3d], axis=2)
    tok_ok = mx.concatenate([blocks_ok, tail_ok_3d], axis=2)
    tok_idx = mx.where(tok_ok, tok_idx, mx.array(0, dtype=mx.int32))
    return tok_idx, tok_ok


def qsa_nax_half2(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    scale: float,
    compress_ratio: int = 4,
    output_dtype: mx.Dtype | None = None,
    n_splits: int | None = None,
    paired: bool | None = None,
    allow_fallback: bool = True,
) -> mx.array:
    """Block-sparse QSA attention using FP16 Hi+Lo (``half2``) packed-K NAX MMA.

    Supports arbitrary ``(B, Hq, Hkv, D, K_blk, compress_ratio)`` geometries,
    both host-int and device-array ``pos_start``/``total_tokens``, ``mx.compile``,
    and ``ReplaySite``.  When ``GQA <= 8`` and ``rows >= 2`` at prefill widths,
    automatically packs two adjacent query tokens into rows ``0..7`` and ``8..15``
    of one 16-row NAX tile and walks the sorted union of their block selections
    on the fly.  Falls back cleanly to ``qsa_masked_sdpa_ballot`` on M1-M4 GPUs
    or FP32 inputs.
    """
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    b, _, rows, _ = (int(x) for x in queries.shape)
    out_dtype = output_dtype if output_dtype is not None else queries.dtype
    ids_3d = _ensure_3d_sel(block_ids, b, rows, "block_ids").astype(mx.int32)
    val_3d = _ensure_3d_sel(block_valid, b, rows, "block_valid").astype(mx.bool_)
    if tuple(int(x) for x in ids_3d.shape) != tuple(int(x) for x in val_3d.shape):
        raise ValueError("block_ids and block_valid shapes must match")

    if qsa_nax_half2_supported(
        queries, keys, values, compress_ratio=compress_ratio, check_device=True
    ):
        params = _pack_pos_total(pos_start, total_tokens)
        _bump("nax_block_calls")
        return _dispatch_nax_half2(
            queries,
            keys,
            values,
            ids_3d,
            val_3d,
            params,
            scale=scale,
            token_mode=0,
            compress_ratio=int(compress_ratio),
            output_dtype=out_dtype,
            n_splits=n_splits,
            paired=paired,
        )

    if not allow_fallback:
        raise ValueError("qsa_nax_half2 cannot serve the given operands or device")

    tok_idx, tok_ok = _blocks_to_token_list(
        ids_3d,
        val_3d,
        pos_start=pos_start,
        total_tokens=total_tokens,
        compress_ratio=int(compress_ratio),
    )
    return qsa_masked_sdpa_ballot(
        queries,
        keys,
        values,
        tok_ok,
        token_idx=tok_idx,
        scale=scale,
        output_dtype=out_dtype,
        n_splits=n_splits,
    )


def qsa_nax_half2_tokens(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    *,
    scale: float,
    output_dtype: mx.Dtype | None = None,
    n_splits: int | None = None,
    allow_fallback: bool = True,
) -> mx.array:
    """Token-list sparse QSA attention using FP16 Hi+Lo (``half2``) packed-K NAX MMA.

    Direct drop-in replacement for per-row token-list attention
    (``token_idx [S, K_sel]``, ``token_ok [S, K_sel]``) across decode,
    speculative verify (``M = 1..16``), and prefill (``L = 64..4096``), with
    zero gathered K/V copies and full ``mx.compile`` / ``ReplaySite`` support.
    """
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    b, _, rows, _ = (int(x) for x in queries.shape)
    out_dtype = output_dtype if output_dtype is not None else queries.dtype
    idx_3d = _ensure_3d_sel(token_idx, b, rows, "token_idx").astype(mx.int32)
    ok_3d = _ensure_3d_sel(token_ok, b, rows, "token_ok").astype(mx.bool_)
    if tuple(int(x) for x in idx_3d.shape) != tuple(int(x) for x in ok_3d.shape):
        raise ValueError("token_idx and token_ok shapes must match")

    if qsa_nax_half2_supported(queries, keys, values, compress_ratio=1, check_device=True):
        if n_splits is None:
            from mtplx.kernels import qsa_nax_split_verify

            if qsa_nax_split_verify.serves_tokens(
                queries, keys, values, idx_3d, ok_3d, check_device=True
            ):
                _bump("nax_token_calls")
                _bump("splitk_calls")
                return qsa_nax_split_verify.qsa_nax_split_verify_tokens(
                    queries,
                    keys,
                    values,
                    idx_3d,
                    ok_3d,
                    scale=scale,
                    output_dtype=out_dtype,
                )
        _bump("nax_token_calls")
        return _dispatch_nax_half2(
            queries,
            keys,
            values,
            idx_3d,
            ok_3d,
            _dummy_i32(),
            scale=scale,
            token_mode=1,
            compress_ratio=1,
            output_dtype=out_dtype,
            n_splits=n_splits,
        )

    if not allow_fallback:
        raise ValueError("qsa_nax_half2_tokens cannot serve the given operands or device")

    return qsa_masked_sdpa_ballot(
        queries,
        keys,
        values,
        ok_3d,
        token_idx=idx_3d,
        scale=scale,
        output_dtype=out_dtype,
        n_splits=n_splits,
    )


# ---------------------------------------------------------------------------
# Exact FP32 Reference Implementations (Parity Testing & CPU Fallback)
# ---------------------------------------------------------------------------


def qsa_reference_tokens(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    *,
    scale: float,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Pure-FP32 exact reference attention over ``token_idx`` / ``token_ok``."""
    b, hq, rows, hd = (int(x) for x in queries.shape)
    hkv = int(keys.shape[1])
    cap = int(keys.shape[2])
    gqa = hq // hkv
    out_dtype = output_dtype if output_dtype is not None else queries.dtype

    idx_3d = _ensure_3d_sel(token_idx, b, rows, "token_idx").astype(mx.int32)
    ok_3d = _ensure_3d_sel(token_ok, b, rows, "token_ok").astype(mx.bool_)
    valid = ok_3d & (idx_3d >= 0) & (idx_3d < cap)
    safe_idx = mx.where(valid, idx_3d, mx.array(0, dtype=mx.int32))

    qf = queries.astype(mx.float32)
    kf = keys.astype(mx.float32)
    vf = values.astype(mx.float32)

    outs = []
    for bi in range(b):
        # Gather [Hkv, S, K, D]
        k_sel = mx.take(kf[bi], safe_idx[bi], axis=1)
        v_sel = mx.take(vf[bi], safe_idx[bi], axis=1)
        qv = qf[bi].reshape((hkv, gqa, rows, 1, hd))
        kv = k_sel.swapaxes(-1, -2)[:, None, :, :, :]  # [Hkv, 1, S, D, K]
        scores = mx.matmul(qv, kv).squeeze(-2) * float(scale)  # [Hkv, gqa, S, K]
        v_mask = valid[bi][None, None, :, :]
        scores = mx.where(v_mask, scores, mx.array(-1.0e38, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1)
        any_valid = mx.any(v_mask, axis=-1, keepdims=True)
        probs = mx.where(any_valid, probs, mx.array(0.0, dtype=mx.float32))
        vv = v_sel[:, None, :, :, :]  # [Hkv, 1, S, K, D]
        ob = mx.matmul(probs[..., None, :], vv).squeeze(-2).reshape((1, hq, rows, hd))
        outs.append(ob)
    res = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    return res.astype(out_dtype)


def qsa_reference_blocks(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    scale: float,
    compress_ratio: int = 4,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Pure-FP32 exact reference attention over block selections + causal tail."""
    b, _, rows, _ = (int(x) for x in queries.shape)
    ids_3d = _ensure_3d_sel(block_ids, b, rows, "block_ids").astype(mx.int32)
    val_3d = _ensure_3d_sel(block_valid, b, rows, "block_valid").astype(mx.bool_)
    tok_idx, tok_ok = _blocks_to_token_list(
        ids_3d,
        val_3d,
        pos_start=pos_start,
        total_tokens=total_tokens,
        compress_ratio=compress_ratio,
    )
    return qsa_reference_tokens(
        queries,
        keys,
        values,
        tok_idx,
        tok_ok,
        scale=scale,
        output_dtype=output_dtype,
    )
