# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal Capability-Checked QSA Pooled-Key Score & Top-K Indexer (Class C).

Clean-room high-throughput tiled pure-Metal QSA pooled-key scoring + lock-free
split-blocks hierarchical top-k selection covering ALL legal QSA geometries
``(H_idx, D_idx, compress_ratio, indexer_budget)`` with zero closed-set shape
fences:
  - Qwen4 Dense: ``H_idx=16, D_idx=256`` (~8x Flash-Next per layer!) — native
    ``bfloat``/``half``/``float`` 16x32x32 Metal 4.0 MPP NAX tiles with FP32
    accumulators (only 12 KiB TG SRAM for BF16/FP16 -> high core occupancy!)
    keeping ``Q`` resident in threadgroup SRAM across all pooled-key tiles!
  - Qwen4 MoE: ``H_idx=4, D_idx=256`` (``ratio=2`` or ``4``)
  - Flash-Next: ``H_idx=4, D_idx=128`` (``ratio=4``)
  - Arbitrary legal ``(H_idx >= 1, D_idx >= 1, compress_ratio >= 1, block_topk >= 1)``

Hardware scaling:
  - M5 NAX (Metal 4.0+ MPP): native ``T x T -> float`` ``matmul2d(16, 32, 32)``
    cooperative tensor tiles + zero-barrier ``vec<T, 4>`` coalesced register
    streaming for ``S=1, H_idx<=8`` decode (1 coalesced cacheline load per key
    at ``D=128``, 2 at ``D=256``).
  - M1-M4 fallback: portable ``simdgroup_float8x8`` MMA tiles (honoring
    ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` and ``force_simd=True``).
  - M5 Ultra dual-die (1.2 TB/s UltraFusion): runtime ``split_blocks`` across
    BOTH scoring AND lock-free two-stage hierarchical top-k selection with ZERO
    cross-die global atomics!
  - Adaptive 3-pass (11+11+10-bit) + conditional tie-break 64-bit composite-key
    radix selection with hierarchical 48-step bin scan guaranteeing exact global
    top-k set equality (Jaccard == 1.0) even under heavy ReLU-zero ties.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import weakref
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator, Literal, Optional

import mlx.core as mx
import numpy as np

from mtplx.nax_detect import dual_die_gpu, nax_available

_LOG = logging.getLogger(__name__)

__all__ = [
    "ENV_SMODE_KV_QUANT",
    "ENV_SMODE_QSA_ROT8",
    "ENV_SMODE_QSA_ROT8_INT8_DOT",
    "ENV_SMODE_QSA_ROT8_MIN_BLOCKS",
    "MAX_METAL_GRID_TGS",
    "QSAV3Mode",
    "QsaRot8IndexAdapter",
    "get_cache_rot8_adapter",
    "qsa_block_set_parity",
    "qsa_index_select",
    "qsa_oracle_fp32",
    "qsa_rot8_causal_max_blocks",
    "qsa_score_rot8",
    "qsa_score_v3",
    "qsa_topk_v3",
    "qsa_v3_dispatch_geometry",
    "qsa_v3_supported",
    "reset_route_counters",
    "resolve_smode_rot8_kv_hook",
    "route_counters",
    "select_qsa_split_blocks",
    "smode_qsa_rot8_active",
    "smode_qsa_rot8_enabled",
    "smode_qsa_rot8_scope",
    "smode_qsa_rot8_supported",
]

QSAV3Mode = Literal["blocks", "dense_mask", "row_tokens"]
MAX_METAL_GRID_TGS: int = 65535  # Apple Silicon per-axis Metal threadgroup bound

ENV_SMODE_QSA_ROT8: str = "MTPLX_SMODE_QSA_ROT8"
ENV_SMODE_QSA_ROT8_INT8_DOT: str = "MTPLX_SMODE_QSA_ROT8_INT8_DOT"
ENV_SMODE_QSA_ROT8_MIN_BLOCKS: str = "MTPLX_SMODE_QSA_ROT8_MIN_BLOCKS"
ENV_SMODE_KV_QUANT: str = "MTPLX_SMODE_KV_QUANT"

_ROT8_HEAD_DIMS = (128, 256)
_ROT8_DEFAULT_MIN_BLOCKS = 512
_FALSY = frozenset({"0", "false", "no", "off", "disabled", "none"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_SMODE_QSA_ROT8_ACTIVE: ContextVar[bool] = ContextVar(
    "mtplx_smode_qsa_rot8_active", default=False
)
_SMODE_QSA_ROT8_PROFILE: ContextVar[Any | None] = ContextVar(
    "mtplx_smode_qsa_rot8_profile", default=None
)
_SMODE_QSA_ROT8_KV_QUANT: ContextVar[str | None] = ContextVar(
    "mtplx_smode_qsa_rot8_kv_quant", default=None
)

_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16, mx.float32)

_ROUTE_COUNTERS: dict[str, int] = {
    "score_tiled_mpp": 0,
    "score_tiled_simd": 0,
    "score_decode_vec": 0,
    "score_rot8": 0,
    "score_rot8_fallback": 0,
    "score_rot8_traced_len": 0,
    "topk_single": 0,
    "topk_split_blocks": 0,
    "topk_large_k": 0,
    "mode_blocks": 0,
    "mode_dense_mask": 0,
    "mode_row_tokens": 0,
    "capability_declined": 0,
}


def route_counters() -> dict[str, int]:
    """Return explicit V3 QSA indexer route engagement counters."""

    return dict(_ROUTE_COUNTERS)


def _should_warn_rot8(count: int) -> bool:
    """Log first decline and powers of two up to 64, then every 256 occurrences."""

    return count <= 1 or (count <= 64 and (count & (count - 1)) == 0) or (count % 256 == 0)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""

    for key in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[key] = 0


def _next_power_of_two(v: int) -> int:
    return 1 << (max(1, int(v)) - 1).bit_length()


def qsa_v3_supported(
    q: mx.array,
    pooled: mx.array,
    *,
    block_topk: int,
    compress_ratio: int,
) -> bool:
    """Capability predicate covering ALL legal QSA geometries (zero closed-set fences)."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if q.dtype not in _SUPPORTED_DTYPES or pooled.dtype not in _SUPPORTED_DTYPES:
        return False
    if q.ndim != 4 or pooled.ndim != 3:
        return False
    if int(q.shape[0]) != 1 or int(pooled.shape[0]) != 1:
        return False
    rows, heads, head_dim = (int(d) for d in q.shape[1:])
    blocks, p_dim = (int(d) for d in pooled.shape[1:])
    if rows <= 0 or heads <= 0 or head_dim <= 0 or blocks <= 0 or p_dim != head_dim:
        return False
    if int(block_topk) <= 0 or int(compress_ratio) <= 0:
        return False
    return True


def select_qsa_split_blocks(
    num_queries: int,
    num_blocks: int,
    block_topk: int,
    *,
    for_topk: bool = False,
    split_blocks: Optional[int] = None,
    is_dual_die: Optional[bool] = None,
) -> int:
    """Choose lock-free block-axis parallelism for M5 Max / M5 Ultra saturation.

    Clamped strictly to ``[1, MAX_METAL_GRID_TGS]`` (65,535) so 1M+ context
    dispatches (``262,144`` pooled blocks at ``compress_ratio=4``) never overflow
    any Metal threadgroup grid dimension.
    """

    n = max(1, int(num_blocks))
    s = max(1, int(num_queries))
    k = max(1, int(block_topk))
    dual = dual_die_gpu() if is_dual_die is None else bool(is_dual_die)
    if for_topk:
        if split_blocks is not None:
            req = max(1, int(split_blocks))
            if req == 1:
                return 1
            return max(1, min(req, n // max(1, k), MAX_METAL_GRID_TGS))
        # For large S >= 16, S threadgroups already cover all GPU cores in 1 launch.
        if s >= 16 or n < 8 * k:
            return 1
        # At small S (decode/verify) and large N (16K..262K+ blocks for 64K..1M+ ctx),
        # split N lock-free across cores without exceeding MAX_METAL_GRID_TGS.
        if n >= 131_072:
            target = 64 if dual else 32
        else:
            target = 32 if dual else 16
        max_useful = max(1, n // max(2 * k, 1024))
        return max(1, min(target, max_useful, MAX_METAL_GRID_TGS))

    # Score stage: saturate all cores on M5 Max (40 cores -> 160-320 TGs) and M5 Ultra (80 cores -> 320-512 TGs).
    n_tiles = max(1, (n + 31) // 32)
    if split_blocks is not None:
        return max(1, min(int(split_blocks), n_tiles, MAX_METAL_GRID_TGS))
    target_tgs = 320 if dual else 160
    per_row_target = max(1, (target_tgs + s - 1) // s)
    return max(1, min(n_tiles, max(per_row_target, min(n_tiles, 256)), MAX_METAL_GRID_TGS))


def qsa_v3_dispatch_geometry(
    *,
    kv_len: int,
    num_queries: int,
    num_heads: int,
    head_dim: int,
    block_topk: int,
    compress_ratio: int,
    split_blocks: Optional[int] = None,
    topk_split_blocks: Optional[int] = None,
    is_dual_die: Optional[bool] = None,
) -> dict[str, Any]:
    """Pure-arithmetic Metal grid/split geometry for V3 QSA indexing (zero GPU allocation).

    Verifies exact pooled block math, split counts, and ``<= MAX_METAL_GRID_TGS``
    (65,535) bounds on every Metal threadgroup axis up through 1M+ context.
    """

    total_tokens = max(1, int(kv_len))
    s = max(1, int(num_queries))
    h = max(1, int(num_heads))
    d = max(1, int(head_dim))
    k = max(1, int(block_topk))
    ratio = max(1, int(compress_ratio))
    n_blocks = max(1, total_tokens // ratio)

    score_splits = select_qsa_split_blocks(
        s, n_blocks, 1, for_topk=False, split_blocks=split_blocks, is_dual_die=is_dual_die
    )
    use_decode_vec = s == 1 and h <= 8 and d <= 256
    if use_decode_vec:
        vec_splits = (
            score_splits
            if split_blocks is not None
            else min(max(1, (n_blocks + 7) // 8), max(160, score_splits), MAX_METAL_GRID_TGS)
        )
        score_tg = (256, 1, 1)
        score_tgs = (vec_splits, 1, 1)
        score_grid = (vec_splits * 256, 1, 1)
        q_per_tile = 1
    else:
        q_per_tile = (16 // h) if (d <= 256 and h <= 16 and (16 % h) == 0) else 1
        q_tiles = (s + q_per_tile - 1) // q_per_tile
        score_tg = (128, 1, 1)
        score_tgs = (score_splits, q_tiles, 1)
        score_grid = (score_splits * 128, q_tiles, 1)

    topk_splits = select_qsa_split_blocks(
        s, n_blocks, k, for_topk=True, split_blocks=topk_split_blocks, is_dual_die=is_dual_die
    )
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    tg_cap = max(256, int(device_high_register_threadgroup_cap()))
    if k <= min(1024, tg_cap):
        sort_width = _next_power_of_two(max(256, k))
        final_threads = sort_width
    else:
        sort_width = 0
        final_threads = min(512, tg_cap)
    topk_split_tgs = (topk_splits, s, 1) if topk_splits > 1 else None
    topk_final_tgs = (1, s, 1)

    row_width = k * ratio + ratio
    row_tg_x = min(256, max(32, row_width))
    row_tgs_x = (row_width + row_tg_x - 1) // row_tg_x
    row_tokens_tgs = (row_tgs_x, s, 1)
    dense_mask_tgs = (1, s, 1)

    all_tgs = [score_tgs, topk_final_tgs, row_tokens_tgs, dense_mask_tgs]
    if topk_split_tgs is not None:
        all_tgs.append(topk_split_tgs)
    max_tg_dim = max(max(t) for t in all_tgs)

    return {
        "kv_len": total_tokens,
        "pooled_blocks": n_blocks,
        "compress_ratio": ratio,
        "block_topk": k,
        "num_queries": s,
        "num_heads": h,
        "head_dim": d,
        "use_decode_vec": use_decode_vec,
        "q_per_tile": q_per_tile,
        "score_splits": score_tgs[0],
        "score_grid": score_grid,
        "score_threadgroup": score_tg,
        "score_tgs": score_tgs,
        "topk_splits": topk_splits,
        "topk_split_tgs": topk_split_tgs,
        "topk_final_tgs": topk_final_tgs,
        "topk_final_threads": final_threads,
        "row_width": row_width,
        "row_tokens_tgs": row_tokens_tgs,
        "dense_mask_tgs": dense_mask_tgs,
        "max_tg_dim": max_tg_dim,
        "fits_metal_grid_limits": max_tg_dim <= MAX_METAL_GRID_TGS,
    }


def _as_i32_scalar(value: int | mx.array, name: str) -> mx.array:
    if isinstance(value, mx.array):
        if value.dtype != mx.int32 or int(value.size) != 1:
            raise TypeError(f"{name} must be a 1-element int32 tensor")
        return value.reshape((1,))
    return mx.array([int(value)], dtype=mx.int32)


_COMMON_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__) && !defined(MTPLX_QSA_FORCE_SIMD)
#define MTPLX_QSA_HAS_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_QSA_HAS_MPP 0
#endif

#if defined(__HAVE_SIMDGROUP_MATRIX__) || (defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230))
#include <metal_simdgroup_matrix>
#endif

// Monotonic IEEE-754 float32 -> uint32 order key (+0.0 and -0.0 normalized).
inline uint32_t qsa_float_order_key(float value) {
  if (value == 0.0f) {
    value = 0.0f;
  }
  const uint32_t bits = as_type<uint32_t>(value);
  return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

// Strict unique 64-bit composite key matching MLX's stable ascending argpartition tail slice.
inline uint64_t qsa_composite_key(float adjusted_score, uint32_t block_id) {
  return (uint64_t(qsa_float_order_key(adjusted_score)) << 32) | uint64_t(block_id);
}

struct MtplxQsaDesc {
  uint32_t num_queries;     // S
  uint32_t num_heads;       // H_idx
  uint32_t head_dim;        // D_idx
  uint32_t num_blocks;      // backing N
  uint32_t block_topk;      // K
  uint32_t compress_ratio;  // r
  uint32_t split_blocks;    // lock-free splits along N
  uint32_t q_per_tile;      // queries per 16-row tile
  uint32_t total_tokens;    // T (for epilogues)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

template <typename PtrD>
inline MtplxQsaDesc unpack_qsa_desc(PtrD d) {
  MtplxQsaDesc desc;
  desc.num_queries = d[0];
  desc.num_heads = d[1];
  desc.head_dim = d[2];
  desc.num_blocks = d[3];
  desc.block_topk = d[4];
  desc.compress_ratio = d[5];
  desc.split_blocks = d[6];
  desc.q_per_tile = d[7];
  desc.total_tokens = d[8];
  desc._pad0 = 0u;
  desc._pad1 = 0u;
  desc._pad2 = 0u;
  return desc;
}

// Fast 48-step hierarchical descending rank search over 2048 or 1024 radix bins.
inline void qsa_radix_find_digit(
    threadgroup atomic_uint* hist,
    threadgroup uint32_t* coarse,
    threadgroup uint32_t* sg_totals,
    threadgroup uint32_t& out_digit,
    threadgroup uint32_t& out_count,
    threadgroup uint32_t& io_rank,
    uint32_t num_bins,
    uint32_t tid) {
  const uint32_t bin_stride = num_bins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
  if (tid < 256u) {
    uint32_t c_sum = 0u;
    const uint32_t b0 = tid * bin_stride;
    for (uint32_t i = 0u; i < bin_stride; ++i) {
      c_sum += atomic_load_explicit(&hist[b0 + i], memory_order_relaxed);
    }
    coarse[tid] = c_sum;
    const uint32_t sg_s = simd_sum(c_sum);
    if ((tid & 31u) == 0u) {
      sg_totals[tid >> 5] = sg_s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint32_t rank = io_rank;
    uint32_t win_sg = 0u;
    for (int s = 7; s >= 0; --s) {
      const uint32_t cnt = sg_totals[uint32_t(s)];
      if (rank < cnt) {
        win_sg = uint32_t(s);
        break;
      }
      rank -= cnt;
    }
    uint32_t win_c = win_sg * 32u;
    for (int c = int(win_sg * 32u + 31u); c >= int(win_sg * 32u); --c) {
      const uint32_t cnt = coarse[uint32_t(c)];
      if (rank < cnt) {
        win_c = uint32_t(c);
        break;
      }
      rank -= cnt;
    }
    uint32_t win_b = win_c * bin_stride;
    uint32_t win_cnt = 0u;
    for (int b = int(win_c * bin_stride + bin_stride - 1u);
         b >= int(win_c * bin_stride); --b) {
      const uint32_t cnt = atomic_load_explicit(&hist[uint32_t(b)], memory_order_relaxed);
      if (rank < cnt) {
        win_b = uint32_t(b);
        win_cnt = cnt;
        break;
      }
      rank -= cnt;
    }
    out_digit = win_b;
    out_count = win_cnt;
    io_rank = rank;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Total order for ascending block_id epilogue (valid blocks ascending, then invalid).
inline bool qsa_v3_block_before(uint32_t a_id, bool a_ok, uint32_t b_id, bool b_ok) {
  if (a_ok != b_ok) {
    return a_ok;
  }
  return a_id < b_id;
}
"""


# ---------------------------------------------------------------------------
# Score Kernel A: Native-Type Tiled MPP (M5 NAX) / simdgroup_float8x8 (M1-M4)
#
# For BF16/FP16 on M5 NAX:
#   - tg_q_all: 8 * 16 * 32 * 2 = 8 KiB (Q resident across ALL key tiles!)
#   - tg_k    : 32 * 32 * 2     = 2 KiB (coalesced vec<T, 4> loads!)
#   - tg_dots : 16 * 32 * 4     = 2 KiB (FP32 head reduction!)
#   Total TG SRAM = 12 KiB (< half of 32 KiB -> 2-3x occupancy!)
#   Exact FP32 accumulation inside MPP matmul2d(16, 32, 32)!
# ---------------------------------------------------------------------------

_SCORE_TILED_SOURCE = r"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t lid = thread_position_in_threadgroup.x;
  const uint32_t sg = lid >> 5;
  const uint32_t lane = lid & 31u;

  const uint32_t S = desc.num_queries;
  const uint32_t H = desc.num_heads;
  const uint32_t D = desc.head_dim;
  const uint32_t N = desc.num_blocks;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  const uint32_t q_per_tile = max(desc.q_per_tile, 1u);

  const uint32_t b_split = threadgroup_position_in_grid.x;
  const uint32_t q_tile = threadgroup_position_in_grid.y;
  const uint32_t q_row0 = q_tile * q_per_tile;
  if (b_split >= split_blocks || q_row0 >= S) {
    return;
  }

  const int32_t pos0 = pos_start_buf[0];
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const float sqrt_d = metal::sqrt(float(D));

  const uint32_t total_k_tiles = (N + 31u) >> 5;
  const uint32_t tiles_per_split = (total_k_tiles + split_blocks - 1u) / split_blocks;
  const uint32_t tile_begin = b_split * tiles_per_split;
  const uint32_t tile_end = min(total_k_tiles, tile_begin + tiles_per_split);
  if (tile_begin >= tile_end) {
    return;
  }

  const uint32_t q_valid_rows = min(q_per_tile, S - q_row0);
  const int32_t max_qpos = pos0 + int32_t(q_row0 + q_valid_rows - 1u);
  const uint32_t max_complete = (max_qpos + 1 > 0) ? uint32_t((max_qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t max_valid_blocks = min(logical, max_complete);

  const uint32_t num_k_chunks = (D + 31u) >> 5;
  const bool fast_resident_q = (D <= 256u) && (H <= 16u) && ((16u % H) == 0u) && (q_per_tile == (16u / H));
  const bool vec4_ok = ((D & 3u) == 0u);

#if MTPLX_QSA_HAS_MPP
  using StageT = T;
#else
  using StageT = float;
#endif

  // 12 KiB total for BF16/FP16 on M5 NAX (22 KiB for FP32 / SIMD fallback).
  threadgroup StageT tg_q_all[8u * 16u * 32u];
  threadgroup StageT tg_k[32u * 32u];
  threadgroup float tg_dots[16u * 32u];

  if (fast_resident_q) {
    const uint32_t q_rows_active = q_valid_rows * H;
    for (uint32_t c = 0u; c < num_k_chunks; ++c) {
      const uint32_t k0 = c * 32u;
      const uint32_t chunk_off = c * 512u;
      for (uint32_t idx = lid; idx < 512u; idx += 128u) {
        const uint32_t m = idx >> 5;
        const uint32_t kd = idx & 31u;
        StageT val = StageT(0);
        const uint32_t gd = k0 + kd;
        if (m < q_rows_active && gd < D) {
          const uint32_t q_local = m / H;
          const uint32_t h = m - q_local * H;
          const uint64_t q_off = (uint64_t(q_row0 + q_local) * uint64_t(H) + uint64_t(h)) * uint64_t(D) + uint64_t(gd);
          val = StageT(q_buf[q_off]);
        }
        tg_q_all[chunk_off + idx] = val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_QSA_HAS_MPP
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm;
    auto tK = tensor<threadgroup StageT, extents<int, 32, 32>, tensor_inline>(
        tg_k, extents<int, 32, 32>());
#else
    const uint32_t sg_m = sg >> 1;
    const uint32_t sg_n = sg & 1u;
#endif

    // Coalesced vec4 load coordinates: 8 threads/row x 16 rows = 128 threads, 2 passes -> 32 rows.
    const uint32_t load_row_base = lid >> 3;      // 0..15
    const uint32_t load_col4 = (lid & 7u) << 2;   // 0, 4, 8, ..., 28

    for (uint32_t kt = tile_begin; kt < tile_end; ++kt) {
      const uint32_t b0 = kt * 32u;
      if (b0 >= max_valid_blocks) {
        if (sg < q_valid_rows) {
          const uint32_t blk = b0 + lane;
          if (blk < N) {
            scores_out[uint64_t(q_row0 + sg) * uint64_t(N) + uint64_t(blk)] = -INFINITY;
          }
        }
        continue;
      }

#if MTPLX_QSA_HAS_MPP
      auto tQ0 = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
          tg_q_all, extents<int, 32, 16>());
      auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          ct_acc[i] = 0.0f;
        }
      }
#else
      simdgroup_float8x8 acc_blk[2];
      acc_blk[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_blk[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

      for (uint32_t c = 0u; c < num_k_chunks; ++c) {
        const uint32_t k0 = c * 32u;
        if (vec4_ok && (k0 + 32u) <= D) {
          #pragma unroll
          for (uint32_t half_r = 0u; half_r < 2u; ++half_r) {
            const uint32_t lb = half_r * 16u + load_row_base;
            const uint32_t blk = b0 + lb;
            const uint32_t gd = k0 + load_col4;
            vec<StageT, 4> v4 = vec<StageT, 4>(StageT(0));
            if (blk < max_valid_blocks) {
              const uint64_t off = uint64_t(blk) * uint64_t(D) + uint64_t(gd);
              const vec<T, 4> raw4 = *reinterpret_cast<const device vec<T, 4>*>(pooled_buf + off);
              v4 = vec<StageT, 4>(raw4);
            }
            *reinterpret_cast<threadgroup vec<StageT, 4>*>(&tg_k[lb * 32u + load_col4]) = v4;
          }
        } else {
          #pragma unroll
          for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t lb = sg * 8u + r;
            const uint32_t blk = b0 + lb;
            const uint32_t gd = k0 + lane;
            StageT kv = StageT(0);
            if (blk < max_valid_blocks && gd < D) {
              kv = StageT(pooled_buf[uint64_t(blk) * uint64_t(D) + uint64_t(gd)]);
            }
            tg_k[lb * 32u + lane] = kv;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_QSA_HAS_MPP
        auto tQ = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
            &tg_q_all[c * 512u], extents<int, 32, 16>());
        mm.run(tQ, tK, ct_acc);
#else
        threadgroup float* q_ptr = &tg_q_all[c * 512u];
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_load(a_blk, &q_ptr[sg_m * 8u * 32u + kk], 32u, ulong2(0, 0), false);
          #pragma unroll
          for (uint32_t tn = 0u; tn < 2u; ++tn) {
            simdgroup_float8x8 b_blk;
            simdgroup_load(b_blk, &tg_k[(sg_n * 16u + tn * 8u) * 32u + kk], 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_blk[tn], a_blk, b_blk, acc_blk[tn]);
          }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

#if MTPLX_QSA_HAS_MPP
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          const auto coord = ct_acc.get_multidimensional_index(i);
          tg_dots[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] = ct_acc[i];
        }
      }
#else
      #pragma unroll
      for (uint32_t tn = 0u; tn < 2u; ++tn) {
        simdgroup_store(
            acc_blk[tn],
            &tg_dots[sg_m * 8u * 32u + sg_n * 16u + tn * 8u],
            32u,
            ulong2(0, 0),
            false);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint32_t ql = sg; ql < q_valid_rows; ql += 4u) {
        const uint32_t q_row = q_row0 + ql;
        const uint32_t blk = b0 + lane;
        if (blk < N) {
          const int32_t qpos = pos0 + int32_t(q_row);
          const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
          const uint32_t q_valid = min(logical, comp);
          float out_val = -INFINITY;
          if (blk < q_valid) {
            float sum = 0.0f;
            const uint32_t row_off = ql * H * 32u + lane;
            for (uint32_t h = 0u; h < H; ++h) {
              const float dval = tg_dots[row_off + h * 32u];
              sum += (dval > 0.0f) ? dval : 0.0f;
            }
            const float sc = metal::precise::divide(sum, sqrt_d);
            out_val = sc - float(blk) * 1.0e-12f;
          }
          scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = out_val;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  // Unbounded general fallback (arbitrary H_idx > 16, non-divisor H_idx, or D_idx > 256).
  threadgroup float tg_acc_score[32u];
  const uint32_t q_row = q_row0;
  const int32_t qpos = pos0 + int32_t(q_row);
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t q_valid = min(logical, comp);

#if MTPLX_QSA_HAS_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm;
  auto tQ = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
      tg_q_all, extents<int, 32, 16>());
  auto tK = tensor<threadgroup StageT, extents<int, 32, 32>, tensor_inline>(
      tg_k, extents<int, 32, 32>());
#else
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;
#endif

  for (uint32_t kt = tile_begin; kt < tile_end; ++kt) {
    const uint32_t b0 = kt * 32u;
    if (b0 >= q_valid) {
      if (sg == 0u) {
        const uint32_t blk = b0 + lane;
        if (blk < N) {
          scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = -INFINITY;
        }
      }
      continue;
    }

    if (lid < 32u) {
      tg_acc_score[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t h0 = 0u; h0 < H; h0 += 16u) {
      const uint32_t h_cnt = min(16u, H - h0);
#if MTPLX_QSA_HAS_MPP
      auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) ct_acc[i] = 0.0f;
      }
#else
      simdgroup_float8x8 acc_blk[2];
      acc_blk[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_blk[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
      for (uint32_t c = 0u; c < num_k_chunks; ++c) {
        const uint32_t k0 = c * 32u;
        for (uint32_t idx = lid; idx < 512u; idx += 128u) {
          const uint32_t lh = idx >> 5;
          const uint32_t kd = idx & 31u;
          const uint32_t gd = k0 + kd;
          StageT qv = StageT(0);
          if (lh < h_cnt && gd < D) {
            const uint64_t q_off = (uint64_t(q_row) * uint64_t(H) + uint64_t(h0 + lh)) * uint64_t(D) + uint64_t(gd);
            qv = StageT(q_buf[q_off]);
          }
          tg_q_all[idx] = qv;
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const uint32_t lb = sg * 8u + r;
          const uint32_t blk = b0 + lb;
          const uint32_t gd = k0 + lane;
          StageT kv = StageT(0);
          if (blk < q_valid && gd < D) {
            kv = StageT(pooled_buf[uint64_t(blk) * uint64_t(D) + uint64_t(gd)]);
          }
          tg_k[lb * 32u + lane] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MTPLX_QSA_HAS_MPP
        mm.run(tQ, tK, ct_acc);
#else
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_load(a_blk, &tg_q_all[sg_m * 8u * 32u + kk], 32u, ulong2(0, 0), false);
          #pragma unroll
          for (uint32_t tn = 0u; tn < 2u; ++tn) {
            simdgroup_float8x8 b_blk;
            simdgroup_load(b_blk, &tg_k[(sg_n * 16u + tn * 8u) * 32u + kk], 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_blk[tn], a_blk, b_blk, acc_blk[tn]);
          }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

#if MTPLX_QSA_HAS_MPP
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          const auto coord = ct_acc.get_multidimensional_index(i);
          tg_dots[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] = ct_acc[i];
        }
      }
#else
      #pragma unroll
      for (uint32_t tn = 0u; tn < 2u; ++tn) {
        simdgroup_store(
            acc_blk[tn],
            &tg_dots[sg_m * 8u * 32u + sg_n * 16u + tn * 8u],
            32u,
            ulong2(0, 0),
            false);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 0u) {
        float part = tg_acc_score[lane];
        for (uint32_t lh = 0u; lh < h_cnt; ++lh) {
          const float dv = tg_dots[lh * 32u + lane];
          part += (dv > 0.0f) ? dv : 0.0f;
        }
        tg_acc_score[lane] = part;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
      const uint32_t blk = b0 + lane;
      if (blk < N) {
        float out_val = -INFINITY;
        if (blk < q_valid) {
          const float sc = metal::precise::divide(tg_acc_score[lane], sqrt_d);
          out_val = sc - float(blk) * 1.0e-12f;
        }
        scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = out_val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""


# ---------------------------------------------------------------------------
# Score Kernel B: Zero-Barrier Coalesced vec<T, 4> Streaming Scorer (S=1, H<=8, D<=256)
# At D=128: 32 lanes x vec<T,4> = ONE single coalesced cacheline load per key!
# At D=256: 32 lanes x 2*vec<T,4> = TWO coalesced loads per key!
# ---------------------------------------------------------------------------

_SCORE_DECODE_VEC_SOURCE = r"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t lid = thread_position_in_threadgroup.x;
  const uint32_t sg = lid >> 5;
  const uint32_t lane = lid & 31u;

  const uint32_t H = desc.num_heads;
  const uint32_t D = desc.head_dim;
  const uint32_t N = desc.num_blocks;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  const uint32_t b_split = threadgroup_position_in_grid.x;
  if (b_split >= split_blocks) {
    return;
  }

  const int32_t pos0 = pos_start_buf[0];
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const uint32_t comp = (pos0 + 1 > 0) ? uint32_t((pos0 + 1) / int32_t(ratio)) : 0u;
  const uint32_t q_valid = min(logical, comp);
  const float sqrt_d = metal::sqrt(float(D));

  const uint32_t blocks_per_split = (N + split_blocks - 1u) / split_blocks;
  const uint32_t b_begin = b_split * blocks_per_split;
  const uint32_t b_end = min(N, b_begin + blocks_per_split);
  if (b_begin >= b_end) {
    return;
  }

  // Fast coalesced vec<T, 4> path for D in {128, 256} (or any multiple of 128 <= 256).
  if ((D == 128u || D == 256u) && H <= 8u) {
    const uint32_t v4_iters = D >> 7;  // 1 for D=128, 2 for D=256
    float4 q_reg[8][2];
    for (uint32_t h = 0u; h < H; ++h) {
      const uint64_t q_base = uint64_t(h) * uint64_t(D);
      for (uint32_t c = 0u; c < v4_iters; ++c) {
        const uint32_t d4 = c * 128u + lane * 4u;
        q_reg[h][c] = float4(
            float(q_buf[q_base + d4 + 0u]),
            float(q_buf[q_base + d4 + 1u]),
            float(q_buf[q_base + d4 + 2u]),
            float(q_buf[q_base + d4 + 3u]));
      }
    }

    for (uint32_t blk = b_begin + sg; blk < b_end; blk += 8u) {
      if (blk >= q_valid) {
        if (lane == 0u) {
          scores_out[blk] = -INFINITY;
        }
        continue;
      }
      float dots[8];
      for (uint32_t h = 0u; h < H; ++h) {
        dots[h] = 0.0f;
      }
      const device vec<T, 4>* k_row4 =
          reinterpret_cast<const device vec<T, 4>*>(pooled_buf + uint64_t(blk) * uint64_t(D));
      for (uint32_t c = 0u; c < v4_iters; ++c) {
        const float4 kv = float4(k_row4[c * 32u + lane]);
        for (uint32_t h = 0u; h < H; ++h) {
          const float4 qv = q_reg[h][c];
          dots[h] = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dots[h]))));
        }
      }
      float total = 0.0f;
      for (uint32_t h = 0u; h < H; ++h) {
        const float dh = simd_sum(dots[h]);
        total += (dh > 0.0f) ? dh : 0.0f;
      }
      if (lane == 0u) {
        const float sc = metal::precise::divide(total, sqrt_d);
        scores_out[blk] = sc - float(blk) * 1.0e-12f;
      }
    }
    return;
  }

  // General register-streaming fallback for arbitrary D <= 256 (e.g. 32, 64, 96, 192).
  const uint32_t chunks = (D + 31u) >> 5;
  float q_reg[8][8];
  for (uint32_t h = 0u; h < H; ++h) {
    const uint64_t q_base = uint64_t(h) * uint64_t(D);
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      q_reg[h][c] = (d < D) ? float(q_buf[q_base + uint64_t(d)]) : 0.0f;
    }
  }

  for (uint32_t blk = b_begin + sg; blk < b_end; blk += 8u) {
    if (blk >= q_valid) {
      if (lane == 0u) {
        scores_out[blk] = -INFINITY;
      }
      continue;
    }
    float dots[8];
    for (uint32_t h = 0u; h < H; ++h) {
      dots[h] = 0.0f;
    }
    const uint64_t k_base = uint64_t(blk) * uint64_t(D);
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      if (d < D) {
        const float kv = float(pooled_buf[k_base + uint64_t(d)]);
        for (uint32_t h = 0u; h < H; ++h) {
          dots[h] = fma(q_reg[h][c], kv, dots[h]);
        }
      }
    }
    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
      const float dh = simd_sum(dots[h]);
      total += (dh > 0.0f) ? dh : 0.0f;
    }
    if (lane == 0u) {
      const float sc = metal::precise::divide(total, sqrt_d);
      scores_out[blk] = sc - float(blk) * 1.0e-12f;
    }
  }
"""


# ---------------------------------------------------------------------------
# Top-K Kernel 2a: Lock-Free Split-Blocks Local Top-K Extractor
# ---------------------------------------------------------------------------

_TOPK_SPLIT_SOURCE = r"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t split_id = threadgroup_position_in_grid.x;
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t threads = threads_per_threadgroup.x;

  const uint32_t N = desc.num_blocks;
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  if (split_id >= split_blocks || row >= desc.num_queries) {
    return;
  }

  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_count = min(logical, comp);

  const uint32_t slice_len = (N + split_blocks - 1u) / split_blocks;
  const uint32_t b_begin = split_id * slice_len;
  const uint32_t b_end = min(valid_count, min(N, b_begin + slice_len));
  const uint32_t local_valid = (b_end > b_begin) ? (b_end - b_begin) : 0u;
  const uint32_t k_local = min(K, local_valid);

  const uint64_t score_row_base = uint64_t(row) * uint64_t(N);
  const uint64_t out_base = (uint64_t(row) * uint64_t(split_blocks) + uint64_t(split_id)) * uint64_t(K);

  if (local_valid <= K) {
    for (uint32_t slot = tid; slot < K; slot += threads) {
      if (slot < local_valid) {
        const uint32_t blk = b_begin + slot;
        cand_ids[out_base + slot] = int32_t(blk);
        cand_scores[out_base + slot] = scores_in[score_row_base + blk];
        cand_valid[out_base + slot] = true;
      } else {
        cand_ids[out_base + slot] = 0;
        cand_scores[out_base + slot] = -INFINITY;
        cand_valid[out_base + slot] = false;
      }
    }
    return;
  }

  threadgroup atomic_uint hist[2048];
  threadgroup uint32_t coarse[256];
  threadgroup uint32_t sg_totals[8];
  threadgroup uint32_t win_digit;
  threadgroup uint32_t win_count;
  threadgroup uint32_t radix_rank;
  threadgroup uint64_t radix_prefix;
  threadgroup uint64_t threshold_key;
  threadgroup atomic_uint out_cursor;

  if (tid == 0u) {
    radix_prefix = 0ull;
    radix_rank = k_local - 1u;
    threshold_key = 0ull;
    atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint32_t kShifts[6] = {53u, 42u, 32u, 21u, 10u, 0u};
  constexpr uint32_t kWidths[6] = {11u, 11u, 10u, 11u, 11u, 10u};

  for (uint32_t pass = 0u; pass < 6u; ++pass) {
    const uint32_t shift = kShifts[pass];
    const uint32_t width = kWidths[pass];
    const uint32_t num_bins = 1u << width;
    const uint32_t bin_mask = num_bins - 1u;

    for (uint32_t b = tid; b < num_bins; b += threads) {
      atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t prefix = radix_prefix;
    const uint32_t prev_shift = (pass > 0u) ? kShifts[pass - 1u] : 0u;
    for (uint32_t blk = b_begin + tid; blk < b_end; blk += threads) {
      const float sc = scores_in[score_row_base + blk];
      const uint64_t key = qsa_composite_key(sc, blk);
      if (pass == 0u || ((key >> prev_shift) == prefix)) {
        const uint32_t digit = uint32_t((key >> shift) & uint64_t(bin_mask));
        atomic_fetch_add_explicit(&hist[digit], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_radix_find_digit(hist, coarse, sg_totals, win_digit, win_count, radix_rank, num_bins, tid);
    if (tid == 0u) {
      radix_prefix = (radix_prefix << width) | uint64_t(win_digit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pass == 2u && (win_count == 1u || radix_rank == (win_count - 1u))) {
      if (tid == 0u) {
        threshold_key = radix_prefix << 32;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      break;
    }
    if (pass == 5u) {
      if (tid == 0u) {
        threshold_key = radix_prefix;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint64_t thresh = threshold_key;
  for (uint32_t blk = b_begin + tid; blk < b_end; blk += threads) {
    const float sc = scores_in[score_row_base + blk];
    const uint64_t key = qsa_composite_key(sc, blk);
    if (key >= thresh) {
      const uint32_t slot = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
      if (slot < K) {
        cand_ids[out_base + slot] = int32_t(blk);
        cand_scores[out_base + slot] = sc;
        cand_valid[out_base + slot] = true;
      }
    }
  }
"""


def _topk_final_source(*, is_merge: bool, sort_width: int) -> str:
    if is_merge:
        count_expr = "const uint32_t total_items = desc.split_blocks * desc.block_topk;"
        row_base_expr = "const uint64_t item_base = uint64_t(row) * uint64_t(total_items);"
        valid_item_check = "if (!cand_valid[item_base + idx]) continue;"
        load_item = (
            "const uint32_t blk = uint32_t(cand_ids[item_base + idx]);\n"
            "      const float sc = cand_scores[item_base + idx];"
        )
    else:
        count_expr = "const uint32_t total_items = valid_count;"
        row_base_expr = "const uint64_t item_base = uint64_t(row) * uint64_t(N);"
        valid_item_check = ""
        load_item = (
            "const uint32_t blk = idx;\n"
            "      const float sc = scores_in[item_base + idx];"
        )

    if sort_width > 0:
        compact_and_emit = f"""
  constexpr uint32_t SORT_W = {sort_width}u;
  threadgroup uint32_t ex_ids[SORT_W];
  threadgroup float ex_scores[SORT_W];
  threadgroup uint8_t ex_valid[SORT_W];

  for (uint32_t i = tid; i < SORT_W; i += threads) {{
    ex_ids[i] = 0xffffffffu;
    ex_scores[i] = -INFINITY;
    ex_valid[i] = 0u;
  }}
  if (tid == 0u) {{
    atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (k_eff > 0u) {{
    const uint64_t thresh = threshold_key;
    for (uint32_t idx = tid; idx < total_items; idx += threads) {{
      {valid_item_check}
      {load_item}
      if (qsa_composite_key(sc, blk) >= thresh) {{
        const uint32_t slot = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
        if (slot < K) {{
          ex_ids[slot] = blk;
          ex_scores[slot] = sc;
          ex_valid[slot] = 1u;
        }}
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t my_id = ex_ids[tid];
  float my_sc = ex_scores[tid];
  bool my_ok = ex_valid[tid] != 0u;
  for (uint32_t seq = 2u; seq <= SORT_W; seq <<= 1) {{
    for (uint32_t stride = seq >> 1; stride > 0u; stride >>= 1) {{
      ex_ids[tid] = my_id;
      ex_scores[tid] = my_sc;
      ex_valid[tid] = my_ok ? 1u : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint32_t partner = tid ^ stride;
      const uint32_t o_id = ex_ids[partner];
      const float o_sc = ex_scores[partner];
      const bool o_ok = ex_valid[partner] != 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool is_lower = (tid & stride) == 0u;
      const uint32_t a_id = is_lower ? my_id : o_id;
      const float a_sc = is_lower ? my_sc : o_sc;
      const bool a_ok = is_lower ? my_ok : o_ok;
      const uint32_t b_id = is_lower ? o_id : my_id;
      const float b_sc = is_lower ? o_sc : my_sc;
      const bool b_ok = is_lower ? o_ok : my_ok;

      const bool lower_wants_before = (tid & seq) == 0u;
      const bool swap = lower_wants_before
          ? qsa_v3_block_before(b_id, b_ok, a_id, a_ok)
          : qsa_v3_block_before(a_id, a_ok, b_id, b_ok);
      if (swap) {{
        my_id = is_lower ? b_id : a_id;
        my_sc = is_lower ? b_sc : a_sc;
        my_ok = is_lower ? b_ok : a_ok;
      }}
    }}
  }}

  const uint64_t out_row = uint64_t(row) * uint64_t(K);
  if (tid < K) {{
    block_ids_out[out_row + tid] = my_ok ? int32_t(my_id) : 0;
    block_valid_out[out_row + tid] = my_ok;
    block_scores_out[out_row + tid] = my_ok ? my_sc : -INFINITY;
  }}
"""
    else:
        compact_and_emit = f"""
  const uint64_t out_row = uint64_t(row) * uint64_t(K);
  for (uint32_t slot = tid; slot < K; slot += threads) {{
    block_ids_out[out_row + slot] = 0;
    block_valid_out[out_row + slot] = false;
    block_scores_out[out_row + slot] = -INFINITY;
  }}
  if (tid == 0u) {{
    atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  if (k_eff > 0u) {{
    const uint64_t thresh = threshold_key;
    for (uint32_t idx = tid; idx < total_items; idx += threads) {{
      {valid_item_check}
      {load_item}
      if (qsa_composite_key(sc, blk) >= thresh) {{
        const uint32_t slot = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
        if (slot < K) {{
          block_ids_out[out_row + slot] = int32_t(blk);
          block_valid_out[out_row + slot] = true;
          block_scores_out[out_row + slot] = sc;
        }}
      }}
    }}
  }}
"""

    return f"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t threads = threads_per_threadgroup.x;
  if (row >= desc.num_queries) {{
    return;
  }}

  const uint32_t N = desc.num_blocks;
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_count = min(logical, comp);
  const uint32_t k_eff = min(K, valid_count);
  {count_expr}
  {row_base_expr}

  threadgroup atomic_uint hist[2048];
  threadgroup uint32_t coarse[256];
  threadgroup uint32_t sg_totals[8];
  threadgroup uint32_t win_digit;
  threadgroup uint32_t win_count;
  threadgroup uint32_t radix_rank;
  threadgroup uint64_t radix_prefix;
  threadgroup uint64_t threshold_key;
  threadgroup atomic_uint out_cursor;

  if (tid == 0u) {{
    radix_prefix = 0ull;
    radix_rank = (k_eff > 0u) ? (k_eff - 1u) : 0u;
    threshold_key = 0ull;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (k_eff > 0u && valid_count > K) {{
    constexpr uint32_t kShifts[6] = {{53u, 42u, 32u, 21u, 10u, 0u}};
    constexpr uint32_t kWidths[6] = {{11u, 11u, 10u, 11u, 11u, 10u}};

    for (uint32_t pass = 0u; pass < 6u; ++pass) {{
      const uint32_t shift = kShifts[pass];
      const uint32_t width = kWidths[pass];
      const uint32_t num_bins = 1u << width;
      const uint32_t bin_mask = num_bins - 1u;

      for (uint32_t b = tid; b < num_bins; b += threads) {{
        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint64_t prefix = radix_prefix;
      const uint32_t prev_shift = (pass > 0u) ? kShifts[pass - 1u] : 0u;
      for (uint32_t idx = tid; idx < total_items; idx += threads) {{
        {valid_item_check}
        {load_item}
        const uint64_t key = qsa_composite_key(sc, blk);
        if (pass == 0u || ((key >> prev_shift) == prefix)) {{
          const uint32_t digit = uint32_t((key >> shift) & uint64_t(bin_mask));
          atomic_fetch_add_explicit(&hist[digit], 1u, memory_order_relaxed);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_radix_find_digit(hist, coarse, sg_totals, win_digit, win_count, radix_rank, num_bins, tid);
      if (tid == 0u) {{
        radix_prefix = (radix_prefix << width) | uint64_t(win_digit);
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (pass == 2u && (win_count == 1u || radix_rank == (win_count - 1u))) {{
        if (tid == 0u) {{
          threshold_key = radix_prefix << 32;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        break;
      }}
      if (pass == 5u) {{
        if (tid == 0u) {{
          threshold_key = radix_prefix;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}
{compact_and_emit}
"""


_EPILOGUE_DENSE_MASK_SOURCE = r"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t threads = threads_per_threadgroup.x;
  if (row >= desc.num_queries) {
    return;
  }
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t out_T = desc.total_tokens;
  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), desc.num_blocks) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_blocks = min(logical, comp);
  const uint32_t tail_start = valid_blocks * ratio;

  const uint64_t mask_base = uint64_t(row) * uint64_t(out_T);
  for (uint32_t t = tid; t < out_T; t += threads) {
    const bool in_tail = (t >= tail_start);
    const bool causal = (int32_t(t) <= qpos);
    dense_mask[mask_base + t] = in_tail && causal;
  }
  threadgroup_barrier(mem_flags::mem_device);

  const uint64_t blk_base = uint64_t(row) * uint64_t(K);
  for (uint32_t j = tid; j < K; j += threads) {
    if (block_valid[blk_base + j]) {
      const uint32_t b = uint32_t(block_ids[blk_base + j]);
      const uint32_t t0 = b * ratio;
      for (uint32_t r = 0u; r < ratio; ++r) {
        const uint32_t tok = t0 + r;
        if (tok < out_T && int32_t(tok) <= qpos) {
          dense_mask[mask_base + tok] = true;
        }
      }
    }
  }
"""

_EPILOGUE_ROW_TOKENS_SOURCE = r"""
  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t row = thread_position_in_grid.y;
  const uint32_t slot = thread_position_in_grid.x;
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t block_slots = K * ratio;
  const uint32_t row_width = block_slots + ratio;
  if (row >= desc.num_queries || slot >= row_width) {
    return;
  }

  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), desc.num_blocks) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_blocks = min(logical, comp);

  int32_t tok = 0;
  bool ok = false;
  if (slot < block_slots) {
    const uint32_t bslot = slot / ratio;
    const uint32_t within = slot - bslot * ratio;
    const uint64_t b_idx = uint64_t(row) * uint64_t(K) + uint64_t(bslot);
    if (block_valid[b_idx]) {
      tok = block_ids[b_idx] * int32_t(ratio) + int32_t(within);
      ok = (tok <= qpos);
    }
  } else {
    const uint32_t within = slot - block_slots;
    tok = int32_t(valid_blocks * ratio + within);
    ok = (tok <= qpos);
  }
  const uint64_t out_off = uint64_t(row) * uint64_t(row_width) + uint64_t(slot);
  token_ids[out_off] = ok ? tok : 0;
  token_valid[out_off] = ok;
"""


@lru_cache(maxsize=2)
def _score_tiled_kernel(force_simd: bool):
    tag = "simd" if force_simd else "mpp"
    hdr = ("#define MTPLX_QSA_FORCE_SIMD 1\n" if force_simd else "") + _COMMON_HEADER
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_qsa_score_tiled_nat_{tag}",
        input_names=["q_buf", "pooled_buf", "pos_start_buf", "logical_blocks_buf", "desc_u32"],
        output_names=["scores_out"],
        header=hdr,
        source=_SCORE_TILED_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _score_decode_vec_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_qsa_score_decode_vec_nat",
        input_names=["q_buf", "pooled_buf", "pos_start_buf", "logical_blocks_buf", "desc_u32"],
        output_names=["scores_out"],
        header=_COMMON_HEADER,
        source=_SCORE_DECODE_VEC_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _topk_split_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_qsa_topk_split",
        input_names=["scores_in", "pos_start_buf", "logical_blocks_buf", "desc_u32"],
        output_names=["cand_ids", "cand_scores", "cand_valid"],
        header=_COMMON_HEADER,
        source=_TOPK_SPLIT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _topk_final_kernel(is_merge: bool, sort_width: int):
    kind = "merge" if is_merge else "single"
    inputs = (
        ["cand_ids", "cand_scores", "cand_valid", "pos_start_buf", "logical_blocks_buf", "desc_u32"]
        if is_merge
        else ["scores_in", "pos_start_buf", "logical_blocks_buf", "desc_u32"]
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_qsa_topk_{kind}_w{sort_width}",
        input_names=inputs,
        output_names=["block_ids_out", "block_valid_out", "block_scores_out"],
        header=_COMMON_HEADER,
        source=_topk_final_source(is_merge=is_merge, sort_width=sort_width),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _epilogue_dense_mask_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_qsa_epilogue_dense_mask",
        input_names=["block_ids", "block_valid", "pos_start_buf", "logical_blocks_buf", "desc_u32"],
        output_names=["dense_mask"],
        header=_COMMON_HEADER,
        source=_EPILOGUE_DENSE_MASK_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _epilogue_row_tokens_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_qsa_epilogue_row_tokens",
        input_names=["block_ids", "block_valid", "pos_start_buf", "logical_blocks_buf", "desc_u32"],
        output_names=["token_ids", "token_valid"],
        header=_COMMON_HEADER,
        source=_EPILOGUE_ROW_TOKENS_SOURCE,
        ensure_row_contiguous=True,
    )


def _make_qsa_desc(
    *,
    num_queries: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    block_topk: int,
    compress_ratio: int,
    split_blocks: int,
    q_per_tile: int,
    total_tokens: int = 0,
) -> mx.array:
    return mx.array(
        [
            int(num_queries),
            int(num_heads),
            int(head_dim),
            int(num_blocks),
            int(block_topk),
            int(compress_ratio),
            int(split_blocks),
            int(q_per_tile),
            int(total_tokens),
            0,
            0,
            0,
        ],
        dtype=mx.uint32,
    )


def qsa_score_v3(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    split_blocks: Optional[int] = None,
    force_simd: Optional[bool] = None,
    rot8_mirror: Any | None = None,
    use_rot8: Optional[bool] = None,
) -> mx.array:
    """Compute exact causally-masked, tie-adjusted QSA block scores ``[S, N]`` FP32.

    Uses zero-barrier ``vec<T, 4>`` coalesced register streaming for ``S=1, H_idx<=8``
    (Flash-Next / Qwen4 MoE decode) and native-type ``16x32x32`` tiled Metal 4 MPP
    (or M1-M4 ``simdgroup_float8x8``) with resident ``Q`` for Qwen4 Dense
    (``H_idx=16, D_idx=256``) and all verify/prefill widths.

    Strictly inside opt-in S-Mode (``smode_qsa_rot8_scope(True)`` with
    ``MTPLX_SMODE_QSA_ROT8=1``, or explicit ``rot8_mirror`` / ``use_rot8=True``),
    routes eligible head dims (128, 256) through :class:`QsaRot8Mirror` rotated
    INT8 scoring. Default lossless mode is 100% untouched.
    """

    if not qsa_v3_supported(q, pooled, block_topk=1, compress_ratio=compress_ratio):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_qsa_score unsupported: q={tuple(q.shape)} {q.dtype}, "
            f"pooled={tuple(pooled.shape)} {pooled.dtype}, ratio={compress_ratio}"
        )

    want_rot8 = (
        bool(use_rot8)
        if use_rot8 is not None
        else (rot8_mirror is not None or smode_qsa_rot8_enabled())
    )
    if want_rot8:
        d_q = int(q.shape[3])
        d_p = int(pooled.shape[2])
        n_cap = int(pooled.shape[1])
        resolved_lb = _resolve_logical_blocks_int(logical_blocks, n_cap)
        if resolved_lb is None and d_q in _ROT8_HEAD_DIMS and d_p == d_q:
            _ROUTE_COUNTERS["score_rot8_traced_len"] += 1
            _ROUTE_COUNTERS["score_rot8_fallback"] += 1
            _ROUTE_COUNTERS["capability_declined"] += 1
            cnt = _ROUTE_COUNTERS["score_rot8_traced_len"]
            if _should_warn_rot8(cnt):
                _LOG.warning(
                    "[mtplx] S-Mode QSA rotated INT8 scorer declined "
                    "(traced logical_blocks tensor cannot sync QsaRot8Mirror; count=%d); "
                    "falling back to exact pooled scorer",
                    cnt,
                )
        elif smode_qsa_rot8_supported(q, pooled, logical_blocks=resolved_lb):
            try:
                from mtplx.compile_state import in_compiled_step_body

                can_run_rot8 = (rot8_mirror is not None) or (not in_compiled_step_body())
            except Exception:
                can_run_rot8 = True
            if not can_run_rot8:
                _ROUTE_COUNTERS["score_rot8_fallback"] += 1
                _ROUTE_COUNTERS["capability_declined"] += 1
                cnt = _ROUTE_COUNTERS["score_rot8_fallback"]
                if _should_warn_rot8(cnt):
                    _LOG.warning(
                        "[mtplx] S-Mode QSA rotated INT8 scorer declined "
                        "(compiled step body without persistent rot8_mirror; count=%d); "
                        "falling back to exact pooled scorer",
                        cnt,
                    )
            else:
                try:
                    return qsa_score_rot8(
                        q,
                        pooled,
                        pos_start=pos_start,
                        compress_ratio=compress_ratio,
                        logical_blocks=resolved_lb,
                        rot8_mirror=rot8_mirror,
                    )
                except Exception as exc:
                    _ROUTE_COUNTERS["score_rot8_fallback"] += 1
                    _ROUTE_COUNTERS["capability_declined"] += 1
                    cnt = _ROUTE_COUNTERS["score_rot8_fallback"]
                    if _should_warn_rot8(cnt):
                        _LOG.warning(
                            "[mtplx] S-Mode QSA rotated INT8 scorer declined (%s: %s; count=%d); "
                            "falling back to exact pooled scorer",
                            type(exc).__name__,
                            exc,
                            cnt,
                        )

    S, H, D = (int(d) for d in q.shape[1:])
    N = int(pooled.shape[1])
    eff_splits = select_qsa_split_blocks(S, N, 1, for_topk=False, split_blocks=split_blocks)
    use_simd = (not nax_available()) if force_simd is None else bool(force_simd)

    # Match dtypes without casting the large pooled key table when q differs.
    if q.dtype != pooled.dtype:
        q_in = q.astype(pooled.dtype)
        k_in = pooled
    else:
        q_in = q
        k_in = pooled
    io_dtype = k_in.dtype

    pos_arr = _as_i32_scalar(pos_start, "pos_start")
    log_arr = _as_i32_scalar(N if logical_blocks is None else logical_blocks, "logical_blocks")

    # Zero-barrier coalesced vec<T,4> streaming path for S=1 decode with H <= 8 and D <= 256.
    if S == 1 and H <= 8 and D <= 256:
        vec_splits = (
            eff_splits
            if split_blocks is not None
            else min(max(1, (N + 7) // 8), max(160, eff_splits), MAX_METAL_GRID_TGS)
        )
        desc = _make_qsa_desc(
            num_queries=1,
            num_heads=H,
            head_dim=D,
            num_blocks=N,
            block_topk=1,
            compress_ratio=int(compress_ratio),
            split_blocks=vec_splits,
            q_per_tile=1,
        )
        _ROUTE_COUNTERS["score_decode_vec"] += 1
        (scores,) = _score_decode_vec_kernel()(
            inputs=[q_in, k_in, pos_arr, log_arr, desc],
            template=[("T", io_dtype)],
            grid=(vec_splits * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, N)],
            output_dtypes=[mx.float32],
        )
        return scores

    q_per_tile = (16 // H) if (D <= 256 and H <= 16 and (16 % H) == 0) else 1
    q_tiles = (S + q_per_tile - 1) // q_per_tile
    if q_tiles > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"q_tiles={q_tiles} (S={S}, q_per_tile={q_per_tile}) exceeds Metal grid Y limit ({MAX_METAL_GRID_TGS})"
        )
    desc = _make_qsa_desc(
        num_queries=S,
        num_heads=H,
        head_dim=D,
        num_blocks=N,
        block_topk=1,
        compress_ratio=int(compress_ratio),
        split_blocks=eff_splits,
        q_per_tile=q_per_tile,
    )
    _ROUTE_COUNTERS["score_tiled_simd" if use_simd else "score_tiled_mpp"] += 1
    (scores,) = _score_tiled_kernel(use_simd)(
        inputs=[q_in, k_in, pos_arr, log_arr, desc],
        template=[("T", io_dtype)],
        grid=(eff_splits * 128, q_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(S, N)],
        output_dtypes=[mx.float32],
    )
    return scores


def qsa_topk_v3(
    scores: mx.array,
    *,
    pos_start: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    split_blocks: Optional[int] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Lock-free adaptive radix top-k selection over ``scores [S, N]`` FP32.

    Returns ``(block_ids [S, K], block_valid [S, K], block_scores [S, K])``
    sorted by ascending ``block_id`` for valid entries.
    """

    if scores.ndim != 2 or scores.dtype != mx.float32:
        raise ValueError(f"scores must be 2D float32 [S, N], got {tuple(scores.shape)} {scores.dtype}")
    S, N = int(scores.shape[0]), int(scores.shape[1])
    if S > MAX_METAL_GRID_TGS:
        raise ValueError(f"num_queries={S} exceeds Metal grid Y limit ({MAX_METAL_GRID_TGS})")
    K = int(block_topk)
    ratio = int(compress_ratio)
    if K <= 0 or ratio <= 0:
        raise ValueError(f"block_topk={K} and compress_ratio={ratio} must be positive")

    pos_arr = _as_i32_scalar(pos_start, "pos_start")
    log_arr = _as_i32_scalar(N if logical_blocks is None else logical_blocks, "logical_blocks")
    eff_splits = select_qsa_split_blocks(S, N, K, for_topk=True, split_blocks=split_blocks)

    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    tg_cap = max(256, int(device_high_register_threadgroup_cap()))
    if K <= min(1024, tg_cap):
        sort_width = _next_power_of_two(max(256, K))
        threads = sort_width
    else:
        sort_width = 0
        threads = min(512, tg_cap)
        _ROUTE_COUNTERS["topk_large_k"] += 1

    desc = _make_qsa_desc(
        num_queries=S,
        num_heads=1,
        head_dim=1,
        num_blocks=N,
        block_topk=K,
        compress_ratio=ratio,
        split_blocks=eff_splits,
        q_per_tile=1,
    )

    if eff_splits <= 1:
        _ROUTE_COUNTERS["topk_single"] += 1
        block_ids, block_valid, block_scores = _topk_final_kernel(False, sort_width)(
            inputs=[scores, pos_arr, log_arr, desc],
            grid=(threads, S, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(S, K), (S, K), (S, K)],
            output_dtypes=[mx.int32, mx.bool_, mx.float32],
        )
    else:
        _ROUTE_COUNTERS["topk_split_blocks"] += 1
        split_threads = 256
        cand_ids, cand_scores, cand_valid = _topk_split_kernel()(
            inputs=[scores, pos_arr, log_arr, desc],
            grid=(eff_splits * split_threads, S, 1),
            threadgroup=(split_threads, 1, 1),
            output_shapes=[(S, eff_splits * K), (S, eff_splits * K), (S, eff_splits * K)],
            output_dtypes=[mx.int32, mx.float32, mx.bool_],
        )
        block_ids, block_valid, block_scores = _topk_final_kernel(True, sort_width)(
            inputs=[cand_ids, cand_scores, cand_valid, pos_arr, log_arr, desc],
            grid=(threads, S, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(S, K), (S, K), (S, K)],
            output_dtypes=[mx.int32, mx.bool_, mx.float32],
        )

    if sort_width == 0:
        sentinel = mx.where(block_valid, block_ids, mx.array(0x7FFFFFFF, dtype=mx.int32))
        order = mx.argsort(sentinel, axis=-1)
        block_ids = mx.take_along_axis(block_ids, order, axis=-1)
        block_valid = mx.take_along_axis(block_valid, order, axis=-1)
        block_scores = mx.take_along_axis(block_scores, order, axis=-1)
        block_ids = mx.where(block_valid, block_ids, mx.array(0, dtype=mx.int32))
        block_scores = mx.where(block_valid, block_scores, mx.array(-mx.inf, dtype=mx.float32))

    return block_ids, block_valid, block_scores


def qsa_index_select(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    output_total_tokens: Optional[int] = None,
    mode: QSAV3Mode = "blocks",
    split_blocks: Optional[int] = None,
    topk_split_blocks: Optional[int] = None,
    force_simd: Optional[bool] = None,
    rot8_mirror: Any | None = None,
    use_rot8: Optional[bool] = None,
):
    """End-to-end pure-Metal QSA pooled-key scoring + top-k block selection."""

    if mode not in ("blocks", "dense_mask", "row_tokens"):
        raise ValueError(f"Unknown QSA V3 mode: {mode!r}")
    if not qsa_v3_supported(q, pooled, block_topk=block_topk, compress_ratio=compress_ratio):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError("v3_qsa_index unsupported on current device/shape")

    scores = qsa_score_v3(
        q,
        pooled,
        pos_start=pos_start,
        compress_ratio=compress_ratio,
        logical_blocks=logical_blocks,
        split_blocks=split_blocks,
        force_simd=force_simd,
        rot8_mirror=rot8_mirror,
        use_rot8=use_rot8,
    )
    block_ids, block_valid, block_scores = qsa_topk_v3(
        scores,
        pos_start=pos_start,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
        logical_blocks=logical_blocks,
        split_blocks=topk_split_blocks,
    )

    if mode == "blocks":
        _ROUTE_COUNTERS["mode_blocks"] += 1
        return block_ids, block_valid, block_scores

    S = int(q.shape[1])
    N = int(pooled.shape[1])
    K = int(block_topk)
    ratio = int(compress_ratio)
    pos_arr = _as_i32_scalar(pos_start, "pos_start")
    log_arr = _as_i32_scalar(N if logical_blocks is None else logical_blocks, "logical_blocks")

    if mode == "dense_mask":
        _ROUTE_COUNTERS["mode_dense_mask"] += 1
        if output_total_tokens is not None:
            out_t = int(output_total_tokens)
        elif isinstance(total_tokens, mx.array):
            raise ValueError("output_total_tokens required for tensor total_tokens in dense_mask mode")
        else:
            out_t = int(total_tokens)
        desc = _make_qsa_desc(
            num_queries=S,
            num_heads=1,
            head_dim=1,
            num_blocks=N,
            block_topk=K,
            compress_ratio=ratio,
            split_blocks=1,
            q_per_tile=1,
            total_tokens=out_t,
        )
        (mask,) = _epilogue_dense_mask_kernel()(
            inputs=[block_ids, block_valid, pos_arr, log_arr, desc],
            grid=(256, S, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, S, out_t)],
            output_dtypes=[mx.bool_],
        )
        return mask

    _ROUTE_COUNTERS["mode_row_tokens"] += 1
    row_width = K * ratio + ratio
    desc = _make_qsa_desc(
        num_queries=S,
        num_heads=1,
        head_dim=1,
        num_blocks=N,
        block_topk=K,
        compress_ratio=ratio,
        split_blocks=1,
        q_per_tile=1,
        total_tokens=0,
    )
    tg_x = min(256, max(32, row_width))
    grid_x = ((row_width + tg_x - 1) // tg_x) * tg_x
    token_ids, token_valid = _epilogue_row_tokens_kernel()(
        inputs=[block_ids, block_valid, pos_arr, log_arr, desc],
        grid=(grid_x, S, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(S, row_width), (S, row_width)],
        output_dtypes=[mx.int32, mx.bool_],
    )
    return token_ids, token_valid


# ---------------------------------------------------------------------------
# FP32 MLX Oracle & Discrete Top-K Block-Set Parity Verifier
# ---------------------------------------------------------------------------


def qsa_oracle_fp32(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: Optional[int] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Reference FP32 MLX QSA scorer & top-k block selector.

    Returns ``(block_ids [S, K], block_valid [S, K], adjusted_scores [S, N])``
    with valid selected block IDs sorted ascending per row.
    """

    S, _, D = (int(d) for d in q.shape[1:])
    N = int(pooled.shape[1]) if logical_blocks is None else int(logical_blocks)
    K = int(block_topk)
    ratio = int(compress_ratio)
    p_view = pooled[:, :N, :].astype(mx.float32)
    pooled_t = mx.swapaxes(p_view, 1, 2)[:, None]  # [1, 1, D, N]

    raw = mx.matmul(q.astype(mx.float32), pooled_t)  # [1, S, H, N]
    scores = mx.maximum(raw, 0.0).sum(axis=2) / mx.array(math.sqrt(D), dtype=mx.float32)
    scores = scores[0]  # [S, N]

    qpos = int(pos_start) + mx.arange(S, dtype=mx.int32)
    nb_q = (qpos + 1) // ratio
    blk = mx.arange(N, dtype=mx.int32)
    valid = blk[None, :] < nb_q[:, None]
    masked = mx.where(valid, scores, mx.array(-mx.inf, dtype=mx.float32))
    adjusted = masked - blk.astype(mx.float32)[None, :] * 1e-12

    k_eff = min(K, N)
    top_idx = mx.argpartition(adjusted, kth=N - k_eff, axis=-1)[:, N - k_eff :]
    top_idx = mx.sort(top_idx.astype(mx.int32), axis=-1)
    top_valid = mx.take_along_axis(valid, top_idx.astype(mx.int64), axis=-1)
    top_idx = mx.where(top_valid, top_idx, mx.array(0, dtype=mx.int32))
    if k_eff < K:
        pad_i = mx.zeros((S, K - k_eff), dtype=mx.int32)
        pad_v = mx.zeros((S, K - k_eff), dtype=mx.bool_)
        top_idx = mx.concatenate([top_idx, pad_i], axis=-1)
        top_valid = mx.concatenate([top_valid, pad_v], axis=-1)
    return top_idx, top_valid, adjusted


def qsa_block_set_parity(
    got_ids: mx.array | np.ndarray,
    got_valid: mx.array | np.ndarray,
    ref_ids: mx.array | np.ndarray,
    ref_valid: mx.array | np.ndarray,
    *,
    got_scores: mx.array | np.ndarray | None = None,
    ref_scores: mx.array | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute discrete top-k selected block-set equality & Jaccard parity."""

    g_ids = np.asarray(got_ids)
    g_val = np.asarray(got_valid, dtype=bool)
    r_ids = np.asarray(ref_ids)
    r_val = np.asarray(ref_valid, dtype=bool)
    if g_ids.shape != r_ids.shape or g_val.shape != r_val.shape:
        raise ValueError(
            f"Shape mismatch: got {g_ids.shape}/{g_val.shape} vs ref {r_ids.shape}/{r_val.shape}"
        )

    rows = int(g_ids.shape[0])
    jaccards: list[float] = []
    mismatched_rows = 0
    for r in range(rows):
        g_set = set(int(x) for x in g_ids[r][g_val[r]].tolist())
        r_set = set(int(x) for x in r_ids[r][r_val[r]].tolist())
        if g_set != r_set:
            mismatched_rows += 1
        union = len(g_set | r_set)
        jaccards.append(1.0 if union == 0 else len(g_set & r_set) / union)

    max_score_err: Optional[float] = None
    if got_scores is not None and ref_scores is not None:
        gs = np.asarray(got_scores, dtype=np.float32)
        rs = np.asarray(ref_scores, dtype=np.float32)
        finite = np.isfinite(gs) & np.isfinite(rs)
        if np.any(finite):
            max_score_err = float(np.max(np.abs(gs[finite] - rs[finite])))
        else:
            max_score_err = 0.0

    return {
        "rows": rows,
        "exact_set_match": mismatched_rows == 0,
        "mismatched_rows": mismatched_rows,
        "min_jaccard": float(min(jaccards)) if jaccards else 1.0,
        "mean_jaccard": float(sum(jaccards) / len(jaccards)) if jaccards else 1.0,
        "max_score_err": max_score_err,
    }


# ---------------------------------------------------------------------------
# Opt-In S-Mode Rotated INT8 QSA Indexer (QsaRot8Mirror) & Rot8 KV Hook
# ---------------------------------------------------------------------------


def smode_qsa_rot8_active() -> bool:
    """True strictly inside :func:`smode_qsa_rot8_scope`."""
    return bool(_SMODE_QSA_ROT8_ACTIVE.get())


@contextlib.contextmanager
def smode_qsa_rot8_scope(
    active: bool = True,
    *,
    profile: Any | None = None,
    kv_quant: str | None = None,
) -> Iterator[None]:
    """Activate S-Mode ``QsaRot8Mirror`` INT8 QSA indexing strictly for this block."""
    tok_a = _SMODE_QSA_ROT8_ACTIVE.set(bool(active))
    tok_p = _SMODE_QSA_ROT8_PROFILE.set(profile)
    tok_k = _SMODE_QSA_ROT8_KV_QUANT.set(kv_quant)
    try:
        yield
    finally:
        _SMODE_QSA_ROT8_KV_QUANT.reset(tok_k)
        _SMODE_QSA_ROT8_PROFILE.reset(tok_p)
        _SMODE_QSA_ROT8_ACTIVE.reset(tok_a)


def smode_qsa_rot8_enabled() -> bool:
    """True when rotated INT8 QSA indexing is armed (NEVER in default lossless).

    - Inside ``smode_qsa_rot8_scope(True)``: ON by default unless
      ``MTPLX_SMODE_QSA_ROT8=0`` disables it for ablation.
    - Outside ``smode_qsa_rot8_scope``: ON only when ``MTPLX_SMODE_QSA_ROT8=1``
      is explicitly set.
    """
    raw = (os.environ.get(ENV_SMODE_QSA_ROT8) or "").strip().lower()
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    return smode_qsa_rot8_active()


def _rot8_min_blocks() -> int:
    raw = (os.environ.get(ENV_SMODE_QSA_ROT8_MIN_BLOCKS) or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _ROT8_DEFAULT_MIN_BLOCKS


def _rot8_use_int8_dot() -> bool:
    raw = (os.environ.get(ENV_SMODE_QSA_ROT8_INT8_DOT) or "").strip().lower()
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    return nax_available()


def smode_qsa_rot8_supported(
    q: Any,
    pooled: Any,
    *,
    logical_blocks: int | mx.array | None = None,
    min_blocks: Optional[int] = None,
) -> bool:
    """Metadata-only capability predicate for ``QsaRot8Mirror`` scoring."""
    if not mx.metal.is_available():
        return False
    try:
        if mx.default_device() != mx.gpu:
            return False
    except Exception:
        return False
    if getattr(q, "ndim", 0) != 4 or getattr(pooled, "ndim", 0) != 3:
        return False
    if int(q.shape[0]) != 1 or int(pooled.shape[0]) != 1:
        return False
    d_dim = int(q.shape[3])
    if d_dim not in _ROT8_HEAD_DIMS or int(pooled.shape[2]) != d_dim:
        return False
    n_cap = int(pooled.shape[1])
    resolved = _resolve_logical_blocks_int(logical_blocks, n_cap)
    if resolved is None:
        return False
    floor = _rot8_min_blocks() if min_blocks is None else max(1, int(min_blocks))
    return resolved >= floor


def _resolve_logical_blocks_int(
    logical_blocks: int | mx.array | None,
    n_cap: int,
) -> Optional[int]:
    """Resolve committed block count in ``[0, n_cap]``, or ``None`` for traced tensors."""
    cap = max(0, int(n_cap))
    if logical_blocks is None:
        return cap
    if isinstance(logical_blocks, (bool, int, np.integer)):
        return max(0, min(cap, int(logical_blocks)))
    if isinstance(logical_blocks, mx.array):
        if int(logical_blocks.size) != 1:
            raise ValueError(
                f"logical_blocks tensor must be scalar, got shape {tuple(logical_blocks.shape)}"
            )
        try:
            from mtplx.compile_state import in_compiled_step_body

            if in_compiled_step_body():
                return None
        except Exception:
            pass
        try:
            val = int(logical_blocks.reshape(()).item())
        except (ValueError, RuntimeError):
            return None
        return max(0, min(cap, val))
    return max(0, min(cap, int(logical_blocks)))


def qsa_rot8_causal_max_blocks(
    num_queries: int,
    *,
    pos_start: int | mx.array,
    compress_ratio: int,
    logical_blocks: int | mx.array,
) -> mx.array:
    """Compute inclusive ``causal_max_block [S] int32`` matching ``QsaRot8Mirror.score``.

    A block ``b`` is causally visible to query ``qpos = pos_start + r`` iff
    ``b < min(logical_blocks, (qpos + 1) // compress_ratio)``. Because
    ``QsaRot8Mirror.score`` masks ``b > causal_max_block[r]``, this returns
    ``min(logical_blocks, (qpos + 1) // compress_ratio) - 1`` (``-1`` when no
    complete block is visible).
    """
    s = int(num_queries)
    ratio = int(compress_ratio)
    if s <= 0 or ratio <= 0:
        raise ValueError(f"num_queries={s} and compress_ratio={ratio} must be positive")
    pos_arr = _as_i32_scalar(pos_start, "pos_start")
    log_arr = _as_i32_scalar(logical_blocks, "logical_blocks")
    qpos = pos_arr[0] + mx.arange(s, dtype=mx.int32)
    comp = mx.maximum((qpos + 1) // ratio, mx.array(0, dtype=mx.int32))
    valid_blocks = mx.minimum(comp, mx.maximum(log_arr[0], mx.array(0, dtype=mx.int32)))
    return (valid_blocks - 1).astype(mx.int32)


def _default_rot8_profile(
    profile: Any | None = None,
    *,
    model_type: str = "qwen4_moe",
    indexer_n_heads: int = 4,
) -> Any:
    if profile is not None:
        return profile
    scoped = _SMODE_QSA_ROT8_PROFILE.get()
    if scoped is not None:
        return scoped
    from mtplx.engine.contracts import ComputeMode
    from mtplx.smode.profile import build_smode_profile

    return build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type=model_type,
        has_qsa=True,
        indexer_n_heads=max(1, int(indexer_n_heads)),
    )


class QsaRot8IndexAdapter:
    """Incremental per-layer wrapper around :class:`mtplx.smode.qsa_index_rot8.QsaRot8Mirror`."""

    def __init__(
        self,
        *,
        head_dim: int,
        profile: Any | None = None,
        model_type: str = "qwen4_moe",
        indexer_n_heads: int = 4,
    ) -> None:
        if int(head_dim) not in _ROT8_HEAD_DIMS:
            raise ValueError(f"QsaRot8IndexAdapter head_dim must be in {_ROT8_HEAD_DIMS}, got {head_dim}")
        self.head_dim = int(head_dim)
        self._profile = profile
        self._model_type = str(model_type)
        self._indexer_n_heads = max(1, int(indexer_n_heads))
        self._mirror: Any | None = None
        self._committed_blocks: int = 0
        self.appends: int = 0
        self.resets: int = 0

    def _ensure_mirror(self) -> Any:
        if self._mirror is None:
            from mtplx.smode.qsa_index_rot8 import QsaRot8Mirror

            self._mirror = QsaRot8Mirror(
                _default_rot8_profile(
                    self._profile,
                    model_type=self._model_type,
                    indexer_n_heads=self._indexer_n_heads,
                ),
                head_dim=self.head_dim,
            )
            self._committed_blocks = 0
        return self._mirror

    @property
    def num_blocks(self) -> int:
        return 0 if self._mirror is None else int(self._mirror.num_blocks)

    @property
    def committed_blocks(self) -> int:
        return int(self._committed_blocks)

    @property
    def memory_bytes(self) -> int:
        return 0 if self._mirror is None else int(self._mirror.memory_bytes)

    def reset(self) -> None:
        if self._mirror is not None:
            self._mirror = None
            self.resets += 1
        self._committed_blocks = 0

    def sync_from_pooled(
        self, pooled: mx.array, *, logical_blocks: int | mx.array | None = None
    ) -> int:
        """Incrementally quantize & append newly committed pooled blocks ``[1, N, D]``."""
        n_cap = int(pooled.shape[1])
        target_n = _resolve_logical_blocks_int(logical_blocks, n_cap)
        if target_n is None:
            raise RuntimeError(
                "cannot sync QsaRot8IndexAdapter from traced logical_blocks tensor"
            )
        if target_n == 0:
            self.reset()
            return 0
        mirror = self._ensure_mirror()
        mirror_n = int(mirror.num_blocks)
        cur = min(self._committed_blocks, mirror_n) if self._committed_blocks > 0 else mirror_n
        if target_n < cur or mirror_n > cur:
            self.reset()
            mirror = self._ensure_mirror()
            cur = 0
        if target_n > cur:
            mirror.append(pooled[:, cur:target_n, :])
            self.appends += 1
        self._committed_blocks = int(mirror.num_blocks)
        return self._committed_blocks

    def score(
        self,
        q: mx.array,
        *,
        pos_start: int | mx.array,
        compress_ratio: int,
        logical_blocks: int | mx.array | None = None,
        output_blocks: Optional[int] = None,
        apply_tie_break: bool = True,
        use_int8_dot: Optional[bool] = None,
    ) -> mx.array:
        """Score ``q [1, S, H, D]`` against the rotated INT8 mirror -> ``[S, N]`` FP32."""
        s_len = int(q.shape[1])
        m_blocks = self.num_blocks
        out_n = m_blocks if output_blocks is None else int(output_blocks)
        if m_blocks == 0:
            return mx.full((s_len, out_n), -mx.inf, dtype=mx.float32)
        mirror = self._ensure_mirror()
        eff_log = m_blocks if logical_blocks is None else logical_blocks
        cmb = qsa_rot8_causal_max_blocks(
            s_len,
            pos_start=pos_start,
            compress_ratio=compress_ratio,
            logical_blocks=eff_log,
        )
        int8_dot = _rot8_use_int8_dot() if use_int8_dot is None else bool(use_int8_dot)
        scores = mirror.score(
            q,
            causal_max_block=cmb,
            apply_tie_break=apply_tie_break,
            use_int8_dot=int8_dot,
        )
        if out_n > m_blocks:
            pad = mx.full((s_len, out_n - m_blocks), -mx.inf, dtype=mx.float32)
            scores = mx.concatenate([scores, pad], axis=1)
        elif out_n < m_blocks:
            scores = scores[:, :out_n]
        return scores


def get_cache_rot8_adapter(
    cache: Any,
    *,
    layer: Any | None = None,
    layer_key: Any = None,
    head_dim: int,
    indexer_n_heads: int = 4,
    dtype: Any | None = None,
    profile: Any | None = None,
    model_type: str = "qwen4_moe",
) -> Optional[QsaRot8IndexAdapter]:
    """Return a cache-retained :class:`QsaRot8IndexAdapter` for incremental mirroring.

    Keyed on ``(layer_key, head_dim, indexer_n_heads, dtype)`` inside
    ``cache._rot8_adapters`` and validated against ``cache._rot8_generation``,
    active S-Mode profile, and a weakref to ``layer`` (when weakrefable) so a
    new cache, restored snapshot, rollback, or replaced layer resets cleanly
    while consecutive appends quantize only newly committed blocks.
    """
    hd = int(head_dim)
    if cache is None or hd not in _ROT8_HEAD_DIMS:
        return None
    eff_profile = profile if profile is not None else _SMODE_QSA_ROT8_PROFILE.get()
    gen = int(getattr(cache, "_rot8_generation", 0) or 0)
    adapters = getattr(cache, "_rot8_adapters", None)
    if not isinstance(adapters, dict):
        adapters = {}
        try:
            setattr(cache, "_rot8_adapters", adapters)
        except (AttributeError, TypeError):
            return None
    l_key = id(layer) if (layer_key is None and layer is not None) else layer_key
    key = (l_key, hd, max(1, int(indexer_n_heads)), dtype)
    entry = adapters.get(key)
    if entry is not None:
        adapter, saved_gen, saved_prof, layer_ref = entry
        same_layer = layer is None or layer_ref is None or layer_ref() is layer
        same_prof = saved_prof is eff_profile or saved_prof == eff_profile
        if saved_gen == gen and same_prof and same_layer:
            return adapter
        adapter.reset()
    layer_ref = None
    if layer is not None:
        try:
            layer_ref = weakref.ref(layer)
        except TypeError:
            layer_ref = None
    adapter = QsaRot8IndexAdapter(
        head_dim=hd,
        profile=eff_profile,
        model_type=model_type,
        indexer_n_heads=indexer_n_heads,
    )
    adapters[key] = (adapter, gen, eff_profile, layer_ref)
    return adapter


def qsa_score_rot8(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    rot8_mirror: Any | None = None,
    profile: Any | None = None,
    model_type: str = "qwen4_moe",
    apply_tie_break: bool = True,
    use_int8_dot: Optional[bool] = None,
) -> mx.array:
    """Compute S-Mode rotated INT8 QSA block scores ``[S, N]`` FP32 via ``QsaRot8Mirror``."""
    s_len = int(q.shape[1])
    h_idx = int(q.shape[2])
    d_dim = int(q.shape[3])
    n_cap = int(pooled.shape[1])
    target_n = _resolve_logical_blocks_int(logical_blocks, n_cap)
    if target_n is None:
        raise RuntimeError(
            "qsa_score_rot8 requires a concrete (non-traced) logical_blocks length "
            "to keep QsaRot8Mirror synchronized across cache growth"
        )

    if isinstance(rot8_mirror, QsaRot8IndexAdapter):
        rot8_mirror.sync_from_pooled(pooled, logical_blocks=target_n)
        scores = rot8_mirror.score(
            q,
            pos_start=pos_start,
            compress_ratio=compress_ratio,
            logical_blocks=target_n,
            output_blocks=n_cap,
            apply_tie_break=apply_tie_break,
            use_int8_dot=use_int8_dot,
        )
    elif rot8_mirror is not None and callable(getattr(rot8_mirror, "score", None)):
        m_blocks = int(getattr(rot8_mirror, "num_blocks", 0) or 0)
        if target_n < m_blocks:
            reset_fn = getattr(rot8_mirror, "reset", None)
            if callable(reset_fn):
                reset_fn()
            elif hasattr(rot8_mirror, "k_rot_i8") and hasattr(rot8_mirror, "k_scales_f16"):
                rot8_mirror.k_rot_i8 = None
                rot8_mirror.k_scales_f16 = None
            else:
                raise RuntimeError(
                    f"rot8_mirror rewound from {m_blocks} to {target_n} blocks without reset()"
                )
            m_blocks = int(getattr(rot8_mirror, "num_blocks", 0) or 0)
        if target_n > m_blocks:
            rot8_mirror.append(pooled[:, m_blocks:target_n, :])
            m_blocks = int(rot8_mirror.num_blocks)
        if m_blocks == 0:
            scores = mx.full((s_len, n_cap), -mx.inf, dtype=mx.float32)
        else:
            cmb = qsa_rot8_causal_max_blocks(
                s_len,
                pos_start=pos_start,
                compress_ratio=compress_ratio,
                logical_blocks=target_n,
            )
            int8_dot = _rot8_use_int8_dot() if use_int8_dot is None else bool(use_int8_dot)
            scores = rot8_mirror.score(
                q,
                causal_max_block=cmb,
                apply_tie_break=apply_tie_break,
                use_int8_dot=int8_dot,
            )
            if n_cap > m_blocks:
                pad = mx.full((s_len, n_cap - m_blocks), -mx.inf, dtype=mx.float32)
                scores = mx.concatenate([scores, pad], axis=1)
            elif n_cap < m_blocks:
                scores = scores[:, :n_cap]
    else:
        adapter = QsaRot8IndexAdapter(
            head_dim=d_dim,
            profile=profile,
            model_type=model_type,
            indexer_n_heads=h_idx,
        )
        adapter.sync_from_pooled(pooled, logical_blocks=target_n)
        scores = adapter.score(
            q,
            pos_start=pos_start,
            compress_ratio=compress_ratio,
            logical_blocks=target_n,
            output_blocks=n_cap,
            apply_tie_break=apply_tie_break,
            use_int8_dot=use_int8_dot,
        )
    _ROUTE_COUNTERS["score_rot8"] += 1
    return scores


def resolve_smode_rot8_kv_hook(
    *,
    prompt_len: int,
    max_tokens: int = 0,
    kv_quant: str | None = None,
    compute_mode: Any | None = None,
    profile: Any | None = None,
    tail_tokens: int = 128,
    env: Any | None = None,
) -> dict[str, Any]:
    """Return a clean hook descriptor for opt-in long-context rotated INT8 KV (``kv_quant='q8'``).

    Integrates with :func:`mtplx.backends.family_settings.smode_long_context_rot8_kv_config`
    and exposes ``apply_to_cache(cache, smode_session=None)`` for S-Mode prefill
    callers requesting ``kv_quant='q8'``. Always disabled in default lossless mode.
    """
    from mtplx.backends.family_settings import smode_long_context_rot8_kv_config

    eff_profile = profile if profile is not None else _SMODE_QSA_ROT8_PROFILE.get()
    eff_mode = (
        compute_mode
        if compute_mode is not None
        else (
            eff_profile
            if eff_profile is not None
            else ("smode_std" if smode_qsa_rot8_active() else "lossless")
        )
    )
    eff_kv_quant = kv_quant if kv_quant is not None else _SMODE_QSA_ROT8_KV_QUANT.get()
    cfg = smode_long_context_rot8_kv_config(
        prompt_len=prompt_len,
        max_tokens=max_tokens,
        kv_quant=eff_kv_quant,
        compute_mode=eff_mode,
        profile=eff_profile,
        tail_tokens=tail_tokens,
        env=env,
    )

    def _apply_to_cache(cache: list[Any], *, smode_session: Any | None = None) -> bool:
        if not cfg.get("enabled"):
            return False
        if smode_session is not None:
            fn = getattr(smode_session, "maybe_convert_cache_to_tiered_rot_kv", None)
            if callable(fn):
                fn(cache)
                return True
        return False

    return {
        **cfg,
        "qsa_rot8_enabled": smode_qsa_rot8_enabled(),
        "apply_to_cache": _apply_to_cache,
    }
