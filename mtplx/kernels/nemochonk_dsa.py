# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal V3 Kernels for Mistral 5 Nano DSA (H=4 d=128 FP8 Indexer & 16:1 d=256 NoPE MQA).

Wraps ``native/kernels/v3/nemochonk_dsa.metal`` through ``mx.fast.metal_kernel``
with zero full-history BF16 KV expansion and zero global atomics:

  - Native FP8 cache geometry (``5,280 B/tok`` across 8 DSA trunk layers):
      * KV FP8 row      : ``528 B/tok`` = ``[K e4m3 (256) | V e4m3 (256) | 4x FP32 scales]``
      * Indexer K row   : ``132 B/tok`` = ``[K_idx e4m3 (128) | 1x FP32 scale]``
  - :func:`dsa_layernorm` : Fused single-pass LayerNorm (mean + var + weight + bias).
  - :func:`dsa_indexer_q_quant` : Per-head UE8M0 FP8 Q quant + scaled head weights.
  - :func:`dsa_indexer_k_norm_quant` : Fused K LayerNorm + FP8 quant -> ``[T, 132]`` uint8.
  - :func:`dsa_kv_fp8_quant` : Fused K/V group-128 FP8 quant -> ``[T, 528]`` uint8.
  - :func:`dsa_indexer_scores` : Tiled ``H=4 d=128`` FP8 Lightning indexer w/ early causal skip.
  - :func:`dsa_topk_select` : Atomic-free exact radix ``topk=2048`` selection.
  - :func:`dsa_indexer_select_topk` : Q-tiled streaming top-k selection (bounded workspace).
  - :func:`dsa_sparse_mqa_decode` : ``16:1 d=256`` NoPE sparse/dense MQA decode + lock-free split-KV.
  - :func:`dsa_sparse_mqa_prefill` : Dual-path MMA prefill (M5 Metal 4.0 MPP + M1-M4 SIMD).
"""

from __future__ import annotations

import math
import struct
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mlx.core as mx

from mtplx import nax_detect

__all__ = [
    "DSA_BYTES_PER_LAYER_PER_TOKEN",
    "IDX_FP8_ROW_BYTES",
    "INDEXER_Q_TILE_DEFAULT",
    "KV_FP8_ROW_BYTES",
    "dsa_indexer_k_norm_quant",
    "dsa_indexer_q_quant",
    "dsa_indexer_scores",
    "dsa_indexer_select_topk",
    "dsa_kv_fp8_quant",
    "dsa_prepare_qkv",
    "dsa_layernorm",
    "dsa_sparse_mqa_attend",
    "dsa_sparse_mqa_decode",
    "dsa_sparse_mqa_prefill",
    "dsa_topk_select",
    "reset_route_counters",
    "route_counters",
    "shader_path",
]

KV_FP8_ROW_BYTES = 528
IDX_FP8_ROW_BYTES = 132
DSA_BYTES_PER_LAYER_PER_TOKEN = KV_FP8_ROW_BYTES + IDX_FP8_ROW_BYTES  # 660 B -> 5,280 B for 8L
INDEXER_Q_TILE_DEFAULT = 512

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "nemochonk_dsa.metal").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)
_STANDALONE_MARKER = "// --- MTPLX_STANDALONE_ENTRY_POINTS ---"

# Up to four lists of history, multiplying every query with every row is less work on tensor
# units than fetching each query's own 2,048 rows.
_SHARED_MAX_ROWS = 8192

_ROUTE_COUNTERS: dict[str, int] = {
    "dsa_layernorm": 0,
    "dsa_indexer_q_quant": 0,
    "dsa_indexer_k_norm_quant": 0,
    "dsa_kv_fp8_quant": 0,
    "dsa_indexer_scores": 0,
    "dsa_topk_select": 0,
    "dsa_topk_select_multi_tg": 0,
    "dsa_sparse_mqa_decode": 0,
    "dsa_sparse_mqa_decode_splitk": 0,
    "dsa_sparse_mqa_prefill_mpp": 0,
    "dsa_sparse_mqa_prefill_simd": 0,
    "dsa_shared_attend": 0,
}


def shader_path() -> Path:
    """Return canonical path to ``native/kernels/v3/nemochonk_dsa.metal``."""
    return _V3_SHADER_DIR / "nemochonk_dsa.metal"


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for Nemochonk DSA kernels."""
    return dict(_ROUTE_COUNTERS)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""
    for k in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[k] = 0


def _float_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _io_is_bf16(dtype: mx.Dtype) -> int:
    if dtype == mx.bfloat16:
        return 1
    if dtype == mx.float16:
        return 0
    raise TypeError(f"Expected bfloat16 or float16, got {dtype}")


def _as_u16_contiguous(arr: mx.array, dtype: mx.Dtype) -> mx.array:
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr.view(mx.uint16)


def _validate_kv_len(physical_rows: int, kv_len: Optional[int], *, name: str) -> int:
    if physical_rows < 0:
        raise ValueError(f"{name} physical rows must be >= 0, got {physical_rows}")
    eff_kv = physical_rows if kv_len is None else int(kv_len)
    if eff_kv < 0 or eff_kv > physical_rows:
        raise ValueError(
            f"kv_len={eff_kv} out of bounds for {name} physical capacity {physical_rows} "
            f"(must satisfy 0 <= kv_len <= {physical_rows})"
        )
    return eff_kv


def _validate_idx_cache_fp8(k_idx_cache: mx.array) -> int:
    if k_idx_cache.dtype != mx.uint8:
        raise TypeError(
            f"FP8 index cache must have dtype uint8, got {k_idx_cache.dtype}"
        )
    if k_idx_cache.ndim != 2 or int(k_idx_cache.shape[1]) != IDX_FP8_ROW_BYTES:
        raise ValueError(
            f"FP8 index cache must have shape [capacity, {IDX_FP8_ROW_BYTES}], "
            f"got {k_idx_cache.shape}"
        )
    return int(k_idx_cache.shape[0])


def _validate_kv_cache(kv_cache: mx.array, *, kv_is_fp8: bool) -> int:
    if kv_is_fp8:
        if kv_cache.dtype != mx.uint8:
            raise TypeError(
                f"FP8 KV cache (kv_is_fp8=True) must have dtype uint8, got {kv_cache.dtype}. "
                "Pass kv_is_fp8=False for 16-bit MTP KV caches."
            )
        if kv_cache.ndim != 2 or int(kv_cache.shape[1]) != KV_FP8_ROW_BYTES:
            raise ValueError(
                f"FP8 KV cache must have shape [capacity, {KV_FP8_ROW_BYTES}], "
                f"got {kv_cache.shape}"
            )
        return int(kv_cache.shape[0])
    if kv_cache.dtype not in (mx.bfloat16, mx.float16):
        raise TypeError(
            f"16-bit KV cache (kv_is_fp8=False) must have dtype bfloat16 or float16, "
            f"got {kv_cache.dtype}"
        )
    if kv_cache.ndim == 2 and int(kv_cache.shape[1]) == 512:
        return int(kv_cache.shape[0])
    if kv_cache.ndim == 3 and int(kv_cache.shape[1]) == 2 and int(kv_cache.shape[2]) == 256:
        return int(kv_cache.shape[0])
    raise ValueError(
        f"16-bit KV cache must have shape [capacity, 512] or [capacity, 2, 256], "
        f"got {kv_cache.shape}"
    )


@lru_cache(maxsize=2)
def _load_dsa_header(force_simd: bool) -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    metal_path = _V3_SHADER_DIR / "nemochonk_dsa.metal"
    if not common_path.is_file():
        raise FileNotFoundError(f"Missing v3 common header: {common_path}")
    if not metal_path.is_file():
        raise FileNotFoundError(f"Missing Nemochonk DSA shader: {metal_path}")
    common_src = common_path.read_text(encoding="utf-8")
    if force_simd:
        common_src = common_src.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
            1,
        )
    metal_src = metal_path.read_text(encoding="utf-8")
    idx = metal_src.find(_STANDALONE_MARKER)
    if idx < 0:
        raise RuntimeError(f"Missing standalone marker in {metal_path}")
    impl_src = metal_src[:idx].replace('#include "mtplx_v3_common.h"', "")
    return common_src + "\n" + impl_src


@lru_cache(maxsize=1)
def _kernel_dsa_layernorm():
    return mx.fast.metal_kernel(
        name="nc_dsa_layernorm",
        input_names=["x_in", "weight", "bias", "params"],
        output_names=["out"],
        header=_load_dsa_header(True),
        source="""
          threadgroup float tg_mean[nemochonk_dsa::kLnNumSGs];
          threadgroup float tg_var[nemochonk_dsa::kLnNumSGs];
          nemochonk_dsa::DsaLayerNormDesc desc;
          desc.N = params[0];
          desc.D = params[1];
          desc.eps_bits = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_dsa::dsa_layernorm_impl(
              tg_mean, tg_var, x_in, weight, bias, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_indexer_q_quant():
    return mx.fast.metal_kernel(
        name="nc_dsa_indexer_q_quant",
        input_names=["q_in", "weights_in", "params"],
        output_names=["q_fp8_out", "weights_out"],
        header=_load_dsa_header(True),
        source="""
          nemochonk_dsa::DsaIndexerQQuantDesc desc;
          desc.T = params[0];
          desc.n_heads = params[1];
          desc.head_dim = params[2];
          desc.weights_scale_bits = params[3];
          desc.amax_floor_bits = params[4];
          desc.io_is_bf16 = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_dsa::dsa_indexer_q_quant_impl(
              q_in, weights_in, q_fp8_out, weights_out, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_indexer_k_norm_write():
    return mx.fast.metal_kernel(
        name="nc_dsa_indexer_k_norm_write",
        input_names=["k_in", "ln_weight", "ln_bias", "params"],
        output_names=["k_idx_cache"],
        header=_load_dsa_header(True),
        source="""
          nemochonk_dsa::DsaIndexerKWriteDesc desc;
          desc.T = params[0];
          desc.head_dim = params[1];
          desc.eps_bits = params[2];
          desc.amax_floor_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_indexer_k_norm_write_impl(
              k_in, ln_weight, ln_bias, 0u, k_idx_cache, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_kv_fp8_write():
    return mx.fast.metal_kernel(
        name="nc_dsa_kv_fp8_write",
        input_names=["k_in", "v_in", "params"],
        output_names=["kv_cache"],
        header=_load_dsa_header(True),
        source="""
          nemochonk_dsa::DsaKvWriteDesc desc;
          desc.T = params[0];
          desc.head_dim = params[1];
          desc.amax_floor_bits = params[2];
          desc.io_is_bf16 = params[3];
          nemochonk_dsa::dsa_kv_fp8_write_impl(
              k_in, v_in, 0u, kv_cache, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_prepare_qkv():
    return mx.fast.metal_kernel(
        name="nc_dsa_prepare_qkv",
        input_names=["qkv_in", "start", "params"],
        output_names=["q_out", "kv_rows", "positions", "next_offset"],
        header=_load_dsa_header(True),
        source="""
          const uint t = threadgroup_position_in_grid.y;
          const uint group = threadgroup_position_in_grid.x;
          const device uint16_t* row = qkv_in + t * 4608u;
          if (group < 8u) {
            // Eight groups copy the 16 query heads without converting any bits.
            const uint i = group * 128u + thread_index_in_threadgroup;
            reinterpret_cast<device ushort4*>(q_out)[t * 1024u + i] =
                reinterpret_cast<const device ushort4*>(row)[i];
          } else {
            // The existing four SIMD groups see one contiguous K/V pair.
            nemochonk_dsa::DsaKvWriteDesc desc = {1u, 256u, params[1], params[2]};
            nemochonk_dsa::dsa_kv_fp8_write_impl(
                row + 4096u, row + 4352u, t, kv_rows, desc, 0u,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            if (thread_index_in_threadgroup == 0u) {
              positions[t] = start + int(t);
              if (t == 0u) next_offset[0] = start + int(params[0]);
            }
          }
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_indexer_scores():
    return mx.fast.metal_kernel(
        name="nc_dsa_indexer_scores",
        input_names=["q_fp8", "weights_scaled", "k_idx_cache", "q_positions", "params"],
        output_names=["scores_out"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaIndexerTgStorage tg;
          nemochonk_dsa::DsaIndexerScoresDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.n_heads = params[2];
          desc.head_dim = params[3];
          desc.k_block = params[4];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_indexer_scores_impl(
              tg, q_fp8, weights_scaled, k_idx_cache, q_positions, scores_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_topk_select():
    return mx.fast.metal_kernel(
        name="nc_dsa_topk_select",
        input_names=["scores", "q_positions", "params"],
        output_names=["topk_indices"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaTopkTgStorage tg;
          nemochonk_dsa::DsaTopkDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.topk = params[2];
          desc.score_stride = params[3];
          nemochonk_dsa::dsa_topk_select_impl(
              tg, scores, q_positions, topk_indices, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup, params[4] > 1u);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_topk_part_hist():
    return mx.fast.metal_kernel(
        name="nc_dsa_topk_part_hist",
        input_names=["scores", "q_positions", "state_in", "params"],
        output_names=["part_hist"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaTopkPartHistTgStorage tg;
          nemochonk_dsa::DsaTopkPartDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.topk = params[2];
          desc.score_stride = params[3];
          desc.split_k = params[4];
          desc.shift = params[5];
          desc.num_bins = params[6];
          desc.is_first_pass = params[7];
          nemochonk_dsa::dsa_topk_part_hist_impl(
              tg, scores, q_positions, state_in, part_hist, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_topk_reduce_pass():
    return mx.fast.metal_kernel(
        name="nc_dsa_topk_reduce_pass",
        input_names=["part_hist", "state_in", "params"],
        output_names=["state_out"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaTopkReduceTgStorage tg;
          nemochonk_dsa::DsaTopkPartDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.topk = params[2];
          desc.score_stride = params[3];
          desc.split_k = params[4];
          desc.shift = params[5];
          desc.num_bins = params[6];
          desc.is_first_pass = params[7];
          nemochonk_dsa::dsa_topk_reduce_pass_impl(
              tg, part_hist, state_in, state_out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_topk_part_count():
    return mx.fast.metal_kernel(
        name="nc_dsa_topk_part_count",
        input_names=["scores", "q_positions", "state_in", "params"],
        output_names=["part_gt", "part_eq"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaTopkPartGatherTgStorage tg;
          nemochonk_dsa::DsaTopkPartDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.topk = params[2];
          desc.score_stride = params[3];
          desc.split_k = params[4];
          desc.shift = 0u;
          desc.num_bins = 0u;
          desc.is_first_pass = 0u;
          nemochonk_dsa::dsa_topk_part_count_impl(
              tg, scores, q_positions, state_in, part_gt, part_eq, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_topk_part_gather():
    return mx.fast.metal_kernel(
        name="nc_dsa_topk_part_gather",
        input_names=["scores", "q_positions", "state_in", "part_gt", "part_eq", "params"],
        output_names=["topk_indices"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaTopkPartGatherTgStorage tg;
          nemochonk_dsa::DsaTopkPartDesc desc;
          desc.Q = params[0];
          desc.kv_len = params[1];
          desc.topk = params[2];
          desc.score_stride = params[3];
          desc.split_k = params[4];
          desc.shift = 0u;
          desc.num_bins = 0u;
          desc.is_first_pass = 0u;
          nemochonk_dsa::dsa_topk_part_gather_impl(
              tg, scores, q_positions, state_in, part_gt, part_eq, topk_indices, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_mqa_decode():
    return mx.fast.metal_kernel(
        name="nc_dsa_sparse_mqa_decode",
        input_names=["q_in", "kv_fp8_cache", "kv_f16_cache", "topk_indices", "q_positions", "params"],
        output_names=["out_direct", "partial_out", "partial_lse"],
        header=_load_dsa_header(True),
        source="""
          threadgroup nemochonk_dsa::DsaMqaDecodeTgStorage tg;
          nemochonk_dsa::DsaMqaDecodeDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.kv_len = params[3];
          desc.topk = params[4];
          desc.use_topk = params[5];
          desc.kv_is_fp8 = params[6];
          desc.split_kv = params[7];
          desc.softmax_scale_bits = params[8];
          desc.io_is_bf16 = params[9];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_dsa::dsa_sparse_mqa_decode_impl(
              tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions,
              out_direct, partial_out, partial_lse, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_mqa_split_reduce():
    return mx.fast.metal_kernel(
        name="nc_dsa_mqa_split_reduce",
        input_names=["partial_out", "partial_lse", "params"],
        output_names=["out"],
        header=_load_dsa_header(True),
        source="""
          nemochonk_dsa::DsaMqaSplitReduceDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.split_kv = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_mqa_split_reduce_impl(
              partial_out, partial_lse, out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=2)
def _kernel_dsa_mqa_prefill(force_simd: bool):
    suffix = "simd" if force_simd else "mpp"
    return mx.fast.metal_kernel(
        name=f"nc_dsa_sparse_mqa_prefill_{suffix}",
        input_names=["q_in", "kv_fp8_cache", "kv_f16_cache", "topk_indices", "q_positions", "params"],
        output_names=["out"],
        header=_load_dsa_header(force_simd),
        source="""
          threadgroup nemochonk_dsa::DsaMqaPrefillTgStorage tg;
          nemochonk_dsa::DsaMqaPrefillDesc desc;
          desc.Q = params[0];
          desc.Hq = params[1];
          desc.D = params[2];
          desc.kv_len = params[3];
          desc.topk = params[4];
          desc.use_topk = params[5];
          desc.kv_is_fp8 = params[6];
          desc.softmax_scale_bits = params[7];
          desc.io_is_bf16 = params[8];
          desc._pad0 = 0u;
          nemochonk_dsa::dsa_sparse_mqa_prefill_impl(
              tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_unpack_rows():
    return mx.fast.metal_kernel(
        name="nc_dsa_unpack_rows",
        input_names=["cache", "size"],
        output_names=["out"],
        header=_load_dsa_header(True),
        source="""
          nemochonk_dsa::dsa_unpack_rows_impl(
              cache, out, size[0], threadgroup_position_in_grid.x, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_allowed_rows():
    return mx.fast.metal_kernel(
        name="nc_dsa_allowed_rows",
        input_names=["picks", "positions", "size"],
        output_names=["out"],
        header=_load_dsa_header(True),
        source=f"""
          threadgroup atomic_uint bits[{_SHARED_MAX_ROWS // 32}];
          nemochonk_dsa::dsa_allowed_rows_impl<LISTED>(
              bits, picks, positions, out, size[2], size[0], size[1],
              threadgroup_position_in_grid.x, thread_index_in_threadgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_dsa_shared_attend():
    return mx.fast.metal_kernel(
        name="nc_dsa_shared_attend",
        input_names=["q", "kv", "allowed", "size"],
        output_names=["out"],
        header=_load_dsa_header(False),
        source="""
          threadgroup nemochonk_dsa::DsaSharedTgStorage tg;
          nemochonk_dsa::dsa_shared_attend_impl(
              tg, q, kv, allowed, out, size[0], size[1], as_type<float>(uint(SCALE)),
              threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def dsa_layernorm(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    *,
    eps: float = 1e-6,
) -> mx.array:
    """Single-pass LayerNorm with mean subtraction, learned weight, and learned bias."""
    dtype = x.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x.shape[:-1]
    D = int(x.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    params = mx.array([N, D, _float_to_u32(eps), io_bf16], dtype=mx.uint32)
    out_u16 = _kernel_dsa_layernorm()(
        inputs=[
            _as_u16_contiguous(x.reshape(N, D), dtype),
            _as_u16_contiguous(weight.reshape(D), dtype),
            _as_u16_contiguous(bias.reshape(D), dtype),
            params,
        ],
        grid=(N * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["dsa_layernorm"] += 1
    return out_u16.view(dtype).reshape(*lead_shape, D)


def dsa_indexer_q_quant(
    q: mx.array,
    weights: mx.array,
    *,
    amax_floor: float = 1e-10,
) -> tuple[mx.array, mx.array]:
    """Quantize indexer ``q [T, 4, 128]`` to FP8 E4M3 with UE8M0 scales folded into ``weights [T, 4]``."""
    dtype = q.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, n_heads, head_dim = (int(v) for v in q.shape)
    if n_heads != 4 or head_dim != 128:
        raise ValueError(f"Expected indexer q [T, 4, 128], got {q.shape}")
    weights_scale = (float(head_dim) ** -0.5) * (float(n_heads) ** -0.5)
    params = mx.array(
        [T, n_heads, head_dim, _float_to_u32(weights_scale), _float_to_u32(amax_floor), io_bf16],
        dtype=mx.uint32,
    )
    q_fp8, w_out = _kernel_dsa_indexer_q_quant()(
        inputs=[
            _as_u16_contiguous(q, dtype),
            _as_u16_contiguous(weights.reshape(T, n_heads), dtype),
            params,
        ],
        grid=(T * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, n_heads, head_dim), (T, n_heads)],
        output_dtypes=[mx.uint8, mx.float32],
    )
    _ROUTE_COUNTERS["dsa_indexer_q_quant"] += 1
    return q_fp8, w_out


def dsa_indexer_k_norm_quant(
    k: mx.array,
    ln_weight: mx.array,
    ln_bias: mx.array,
    *,
    eps: float = 1e-6,
    amax_floor: float = 1e-10,
) -> mx.array:
    """Fused indexer K LayerNorm + FP8 quant -> packed ``[T, 132]`` uint8 rows."""
    dtype = k.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, head_dim = int(k.shape[0]), int(k.shape[1])
    if head_dim != 128:
        raise ValueError(f"Expected indexer k [T, 128], got {k.shape}")
    params = mx.array(
        [T, head_dim, _float_to_u32(eps), _float_to_u32(amax_floor), io_bf16],
        dtype=mx.uint32,
    )
    num_tgs = (T + 3) // 4
    rows = _kernel_dsa_indexer_k_norm_write()(
        inputs=[
            _as_u16_contiguous(k, dtype),
            _as_u16_contiguous(ln_weight.reshape(head_dim), dtype),
            _as_u16_contiguous(ln_bias.reshape(head_dim), dtype),
            params,
        ],
        grid=(num_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, IDX_FP8_ROW_BYTES)],
        output_dtypes=[mx.uint8],
    )[0]
    _ROUTE_COUNTERS["dsa_indexer_k_norm_quant"] += 1
    return rows


def dsa_kv_fp8_quant(
    k: mx.array,
    v: mx.array,
    *,
    amax_floor: float = 1e-10,
) -> mx.array:
    """Fused K/V group-128 FP8 quant -> packed ``[T, 528]`` uint8 rows."""
    dtype = k.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, head_dim = int(k.shape[0]), int(k.shape[1])
    if head_dim != 256 or v.shape != (T, 256):
        raise ValueError(f"Expected k, v [T, 256], got {k.shape} and {v.shape}")
    params = mx.array([T, head_dim, _float_to_u32(amax_floor), io_bf16], dtype=mx.uint32)
    rows = _kernel_dsa_kv_fp8_write()(
        inputs=[
            _as_u16_contiguous(k, dtype),
            _as_u16_contiguous(v, dtype),
            params,
        ],
        grid=(T * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, KV_FP8_ROW_BYTES)],
        output_dtypes=[mx.uint8],
    )[0]
    _ROUTE_COUNTERS["dsa_kv_fp8_quant"] += 1
    return rows


def dsa_prepare_qkv(
    qkv: mx.array, offset: mx.array, *, amax_floor: float = 1e-10,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Prepare packed single-sequence Q, FP8 rows and both device positions."""
    T = int(qkv.shape[1])
    if qkv.shape != (1, T, 4608) or offset.shape != () or offset.dtype != mx.int32:
        raise ValueError("Expected packed [1, T, 4608] QKV and a scalar int32 offset")
    params = mx.array([T, _float_to_u32(amax_floor), _io_is_bf16(qkv.dtype)], dtype=mx.uint32)
    q, rows, positions, next_offset = _kernel_dsa_prepare_qkv()(
        inputs=[qkv.view(mx.uint16), offset, params],
        grid=(9 * 128, T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 16, 256), (1, T, KV_FP8_ROW_BYTES), (T,), ()],
        output_dtypes=[mx.uint16, mx.uint8, mx.int32, mx.int32],
    )
    _ROUTE_COUNTERS["dsa_kv_fp8_quant"] += 1
    return q.view(qkv.dtype), rows, positions, next_offset


def dsa_indexer_scores(
    q_fp8: mx.array,
    weights_scaled: mx.array,
    k_idx_cache: mx.array,
    q_positions: mx.array,
    *,
    kv_len: Optional[int] = None,
    k_block: int = 64,
) -> mx.array:
    """Compute tiled H=4 d=128 FP8 Lightning indexer causal scores ``[Q, kv_len]``."""
    if q_fp8.dtype != mx.uint8:
        raise TypeError(f"Expected uint8 q_fp8, got {q_fp8.dtype}")
    if q_fp8.ndim != 3 or int(q_fp8.shape[1]) != 4 or int(q_fp8.shape[2]) != 128:
        raise ValueError(f"Expected q_fp8 [Q, 4, 128], got {q_fp8.shape}")
    Q = int(q_fp8.shape[0])
    if weights_scaled.shape != (Q, 4):
        raise ValueError(f"Expected weights_scaled {(Q, 4)}, got {weights_scaled.shape}")
    physical_rows = _validate_idx_cache_fp8(k_idx_cache)
    eff_kv = _validate_kv_len(physical_rows, kv_len, name="k_idx_cache")
    if Q == 0 or eff_kv == 0:
        return mx.zeros((Q, eff_kv), dtype=mx.float32)
    kb = max(16, int(k_block))
    params = mx.array([Q, eff_kv, 4, 128, kb], dtype=mx.uint32)
    k_tgs = (eff_kv + kb - 1) // kb
    q_tgs = (Q + 7) // 8
    scores = _kernel_dsa_indexer_scores()(
        inputs=[
            q_fp8,
            weights_scaled if weights_scaled.dtype == mx.float32 else weights_scaled.astype(mx.float32),
            k_idx_cache,
            q_positions.reshape(Q) if q_positions.dtype == mx.int32 else q_positions.reshape(Q).astype(mx.int32),
            params,
        ],
        grid=(k_tgs * 128, q_tgs, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(Q, eff_kv)],
        output_dtypes=[mx.float32],
    )[0]
    _ROUTE_COUNTERS["dsa_indexer_scores"] += 1
    return scores


def dsa_topk_select(
    scores: mx.array,
    q_positions: mx.array,
    *,
    topk: int = 2048,
    kv_len: Optional[int] = None,
    split_k: Optional[int] = None,
) -> mx.array:
    """Exact radix top-k selection ``[Q, topk]`` (int32), 100% atomic-free.

    Short rows and wide prefills select and gather in one launch. For longer
    decode/verify rows the stable gather runs in parallel partitions. Above
    64K the threshold search itself also splits across threadgroups.
    """
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D scores [Q, score_stride], got {scores.shape}")
    Q = int(scores.shape[0])
    score_stride = int(scores.shape[1])
    eff_kv = _validate_kv_len(score_stride, kv_len, name="scores")
    k_val = int(topk)
    if k_val < 0:
        raise ValueError(f"topk must be >= 0, got {k_val}")
    if Q == 0 or k_val == 0 or eff_kv == 0:
        return mx.full((Q, k_val), -1, dtype=mx.int32)
    scores_f32 = scores if scores.dtype == mx.float32 else scores.astype(mx.float32)
    q_pos_i32 = (
        q_positions.reshape(Q)
        if q_positions.dtype == mx.int32
        else q_positions.reshape(Q).astype(mx.int32)
    )

    if split_k is not None:
        eff_split = max(1, min(32, int(split_k)))
    elif Q < 32 and eff_kv > 4096 and eff_kv > k_val:
        eff_split = min(32, max(2, (eff_kv + 2047) // 2048))
    else:
        eff_split = 1

    if eff_kv <= k_val:
        eff_split = 1
    params = mx.array([Q, eff_kv, k_val, score_stride, eff_split], dtype=mx.uint32)
    if eff_split == 1 or eff_kv <= 65536:
        # One group per row through 64K (at most 256 keys per lane).
        # For split gathers, emit the same four-word state as the last radix pass.
        selected = _kernel_dsa_topk_select()(
            inputs=[scores_f32, q_pos_i32, params],
            grid=(Q * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(Q, k_val if eff_split == 1 else 4)],
            output_dtypes=[mx.int32],
        )[0]
        if eff_split == 1:
            _ROUTE_COUNTERS["dsa_topk_select"] += 1
            return selected
        state = selected.view(mx.uint32)
    else:
        state = mx.zeros((Q, 4), dtype=mx.uint32)
        for pass_idx, shift in enumerate((24, 16, 8, 0)):
            num_bins = 256
            p_arr = mx.array(
                [Q, eff_kv, k_val, score_stride, eff_split, shift, num_bins, 1 if pass_idx == 0 else 0],
                dtype=mx.uint32,
            )
            part_hist = _kernel_dsa_topk_part_hist()(
                inputs=[scores_f32, q_pos_i32, state, p_arr],
                grid=(eff_split * 32, Q, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(Q, eff_split, num_bins)],
                output_dtypes=[mx.uint32],
            )[0]
            state = _kernel_dsa_topk_reduce_pass()(
                inputs=[part_hist, state, p_arr],
                grid=(Q * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(Q, 4)],
                output_dtypes=[mx.uint32],
            )[0]

    part_gt, part_eq = _kernel_dsa_topk_part_count()(
        inputs=[scores_f32, q_pos_i32, state, params],
        grid=(eff_split * 256, Q, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(Q, eff_split), (Q, eff_split)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    indices = _kernel_dsa_topk_part_gather()(
        inputs=[scores_f32, q_pos_i32, state, part_gt, part_eq, params],
        grid=(eff_split * 256, Q, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(Q, k_val)],
        output_dtypes=[mx.int32],
    )[0]
    _ROUTE_COUNTERS["dsa_topk_select"] += 1
    _ROUTE_COUNTERS["dsa_topk_select_multi_tg"] += 1
    return indices


def dsa_indexer_select_topk(
    q_fp8: mx.array,
    weights_scaled: mx.array,
    k_idx_cache: mx.array,
    q_positions: mx.array,
    *,
    kv_len: Optional[int] = None,
    topk: int = 2048,
    q_tile: int = INDEXER_Q_TILE_DEFAULT,
    k_block: int = 64,
) -> mx.array:
    """Stream FP8 indexer scoring + exact top-k in bounded Q-tiles (<= 32 MB workspace)."""
    if q_fp8.dtype != mx.uint8:
        raise TypeError(f"Expected uint8 q_fp8, got {q_fp8.dtype}")
    if q_fp8.ndim != 3 or int(q_fp8.shape[1]) != 4 or int(q_fp8.shape[2]) != 128:
        raise ValueError(f"Expected q_fp8 [Q, 4, 128], got {q_fp8.shape}")
    Q = int(q_fp8.shape[0])
    if weights_scaled.shape != (Q, 4):
        raise ValueError(f"Expected weights_scaled {(Q, 4)}, got {weights_scaled.shape}")
    physical_rows = _validate_idx_cache_fp8(k_idx_cache)
    eff_kv = _validate_kv_len(physical_rows, kv_len, name="k_idx_cache")
    k_val = int(topk)
    if k_val < 0:
        raise ValueError(f"topk must be >= 0, got {k_val}")
    if Q == 0 or k_val == 0 or eff_kv == 0:
        return mx.full((Q, k_val), -1, dtype=mx.int32)
    if eff_kv <= k_val:
        # Fast dense causal indices clamped to min(pos + 1, kv_len) without computing scores.
        q_pos = q_positions.reshape(Q, 1).astype(mx.int32)
        valid_limit = mx.minimum(
            q_pos + mx.array(1, dtype=mx.int32),
            mx.array(eff_kv, dtype=mx.int32),
        )
        idx = mx.arange(k_val, dtype=mx.int32).reshape(1, k_val)
        return mx.where(idx < valid_limit, idx, mx.array(-1, dtype=mx.int32))

    # Bound score buffer <= ~32 MB: Q_chunk * eff_kv * 4 <= 32 MiB
    max_q_for_mem = max(1, (8 * 1024 * 1024) // max(1, eff_kv))
    chunk = min(int(q_tile), max_q_for_mem, Q)
    if chunk >= Q:
        scores = dsa_indexer_scores(
            q_fp8, weights_scaled, k_idx_cache, q_positions, kv_len=eff_kv, k_block=k_block
        )
        return dsa_topk_select(scores, q_positions, topk=k_val, kv_len=eff_kv)

    parts: list[mx.array] = []
    for start in range(0, Q, chunk):
        end = min(Q, start + chunk)
        sc = dsa_indexer_scores(
            q_fp8[start:end],
            weights_scaled[start:end],
            k_idx_cache,
            q_positions[start:end],
            kv_len=eff_kv,
            k_block=k_block,
        )
        parts.append(dsa_topk_select(sc, q_positions[start:end], topk=k_val, kv_len=eff_kv))
    return mx.concatenate(parts, axis=0)


def _choose_split_kv(Q: int, total_items: int, split_kv: Optional[int]) -> int:
    if split_kv is not None:
        return max(1, int(split_kv))
    if total_items < 256:
        return 1
    target_tgs = 64 if nax_detect.dual_die_gpu() else 32
    needed = max(1, (target_tgs + max(1, Q) - 1) // max(1, Q))
    # Keep >= 64 items per split so each split amortizes reduction cleanly.
    max_splits = max(1, total_items // 64)
    return min(needed, max_splits, 32)


def dsa_sparse_mqa_decode(
    q: mx.array,
    kv_cache: mx.array,
    q_positions: mx.array,
    *,
    topk_indices: Optional[mx.array] = None,
    kv_len: Optional[int] = None,
    kv_is_fp8: bool = True,
    softmax_scale: Optional[float] = None,
    split_kv: Optional[int] = None,
) -> mx.array:
    """Fused 16:1 d=256 NoPE sparse/dense MQA decode reading native 528 B/tok FP8 KV (or BF16/FP16)."""
    dtype = q.dtype
    io_bf16 = _io_is_bf16(dtype)
    if q.ndim != 3:
        raise ValueError(f"Expected q [Q, 16, 256], got {q.shape}")
    Q, Hq, D = (int(v) for v in q.shape)
    if Hq != 16 or D != 256:
        raise ValueError(f"Expected q [Q, 16, 256], got {q.shape}")
    physical_rows = _validate_kv_cache(kv_cache, kv_is_fp8=kv_is_fp8)
    eff_kv = _validate_kv_len(physical_rows, kv_len, name="kv_cache")
    use_topk = topk_indices is not None
    if use_topk:
        if topk_indices.ndim != 2 or int(topk_indices.shape[0]) != Q:
            raise ValueError(
                f"Expected topk_indices [Q={Q}, topk], got {topk_indices.shape}"
            )
        topk = int(topk_indices.shape[1])
    else:
        topk = 0
    if Q == 0 or eff_kv == 0 or (use_topk and topk == 0):
        return mx.zeros((Q, Hq, D), dtype=dtype)
    total_items = topk if use_topk else eff_kv
    sp = _choose_split_kv(Q, total_items, split_kv)
    sm_scale = (1.0 / math.sqrt(float(D))) if softmax_scale is None else float(softmax_scale)

    if kv_is_fp8:
        kv_fp8_buf = kv_cache
        kv_f16_buf = mx.zeros((1,), dtype=mx.uint16)
    else:
        # The packed row loader takes a device pointer. MLX binds smaller
        # placeholders in constant memory, even on the 16-bit draft path.
        kv_fp8_buf = mx.zeros((8,), dtype=mx.uint8)
        kv_f16_buf = _as_u16_contiguous(kv_cache.reshape(physical_rows, 512), dtype)

    topk_buf = (
        (
            topk_indices.reshape(Q, topk)
            if topk_indices.dtype == mx.int32
            else topk_indices.reshape(Q, topk).astype(mx.int32)
        )
        if use_topk
        else mx.zeros((1,), dtype=mx.int32)
    )
    params = mx.array(
        [
            Q,
            Hq,
            D,
            eff_kv,
            topk,
            1 if use_topk else 0,
            1 if kv_is_fp8 else 0,
            sp,
            _float_to_u32(sm_scale),
            io_bf16,
        ],
        dtype=mx.uint32,
    )
    out_direct_shape = (Q, Hq, D) if sp == 1 else (1,)
    p_out_shape = (Q, sp, Hq, D) if sp > 1 else (1,)
    p_lse_shape = (Q, sp, Hq) if sp > 1 else (1,)

    out_direct_u16, partial_out, partial_lse = _kernel_dsa_mqa_decode()(
        inputs=[
            _as_u16_contiguous(q, dtype),
            kv_fp8_buf,
            kv_f16_buf,
            topk_buf,
            q_positions.reshape(Q) if q_positions.dtype == mx.int32 else q_positions.reshape(Q).astype(mx.int32),
            params,
        ],
        grid=(sp * 256, Q, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_direct_shape, p_out_shape, p_lse_shape],
        output_dtypes=[mx.uint16, mx.float32, mx.float32],
    )
    if sp == 1:
        _ROUTE_COUNTERS["dsa_sparse_mqa_decode"] += 1
        return out_direct_u16.view(dtype)

    red_params = mx.array([Q, Hq, D, sp, io_bf16], dtype=mx.uint32)
    out_u16 = _kernel_dsa_mqa_split_reduce()(
        inputs=[partial_out, partial_lse, red_params],
        grid=(Q * 128, (Hq + 3) // 4, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(Q, Hq, D)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["dsa_sparse_mqa_decode_splitk"] += 1
    return out_u16.view(dtype)


def _shared_attend(
    q: mx.array, kv_cache: mx.array, positions: mx.array, picks: Optional[mx.array], kv_len: int, scale: float
) -> mx.array:
    """The rows each query picked, read once for 32 queries (Impl 10 of the shader)."""
    Q, missing = int(q.shape[0]), -int(q.shape[0]) % 32
    rows = (kv_len + 127) // 128 * 128
    words = rows // 32
    size = mx.array([kv_len, words, 0 if picks is None else int(picks.shape[1])], dtype=mx.uint32)
    kv = _kernel_dsa_unpack_rows()(
        inputs=[kv_cache, size], grid=(rows * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, 512)], output_dtypes=[mx.uint16],
    )[0]
    allowed = _kernel_dsa_allowed_rows()(
        inputs=[mx.zeros((8,), dtype=mx.int32) if picks is None else picks, positions, size],
        template=[("LISTED", picks is not None)],
        grid=(Q * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(Q, words)], output_dtypes=[mx.uint32],
    )[0]
    if missing:
        q = mx.concatenate([q, mx.zeros((missing, *q.shape[1:]), dtype=q.dtype)])
        allowed = mx.concatenate([allowed, mx.zeros((missing, words), dtype=mx.uint32)])
    out = _kernel_dsa_shared_attend()(
        inputs=[q, kv.view(mx.bfloat16), allowed, size],
        template=[("SCALE", _float_to_u32(scale))],
        grid=((Q + missing) // 32 * 128, 16, 1), threadgroup=(128, 1, 1),
        output_shapes=[q.shape], output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["dsa_shared_attend"] += 1
    return out[:Q].view(q.dtype)


def dsa_sparse_mqa_prefill(
    q: mx.array,
    kv_cache: mx.array,
    q_positions: mx.array,
    *,
    topk_indices: Optional[mx.array] = None,
    kv_len: Optional[int] = None,
    kv_is_fp8: bool = True,
    softmax_scale: Optional[float] = None,
    use_mpp: Optional[bool] = None,
) -> mx.array:
    """Dual-path MMA 16:1 d=256 NoPE sparse/dense MQA prefill (M5 MPP + M1-M4 SIMD)."""
    dtype = q.dtype
    io_bf16 = _io_is_bf16(dtype)
    if q.ndim != 3:
        raise ValueError(f"Expected q [Q, 16, 256], got {q.shape}")
    Q, Hq, D = (int(v) for v in q.shape)
    if Hq != 16 or D != 256:
        raise ValueError(f"Expected q [Q, 16, 256], got {q.shape}")
    physical_rows = _validate_kv_cache(kv_cache, kv_is_fp8=kv_is_fp8)
    eff_kv = _validate_kv_len(physical_rows, kv_len, name="kv_cache")
    use_topk = topk_indices is not None
    if use_topk:
        if topk_indices.ndim != 2 or int(topk_indices.shape[0]) != Q:
            raise ValueError(
                f"Expected topk_indices [Q={Q}, topk], got {topk_indices.shape}"
            )
        topk = int(topk_indices.shape[1])
    else:
        topk = 0
    if Q == 0 or eff_kv == 0 or (use_topk and topk == 0):
        return mx.zeros((Q, Hq, D), dtype=dtype)
    sm_scale = (1.0 / math.sqrt(float(D))) if softmax_scale is None else float(softmax_scale)
    want_mpp = nax_detect.nax_available() if use_mpp is None else bool(use_mpp)
    q_positions = q_positions.reshape(Q).astype(mx.int32)
    if want_mpp and kv_is_fp8 and eff_kv <= _SHARED_MAX_ROWS:
        picks = topk_indices.astype(mx.int32) if use_topk else None
        return _shared_attend(q, kv_cache, q_positions, picks, eff_kv, sm_scale)

    if kv_is_fp8:
        kv_fp8_buf = kv_cache
        kv_f16_buf = mx.zeros((1,), dtype=mx.uint16)
    else:
        kv_fp8_buf = mx.zeros((1,), dtype=mx.uint8)
        kv_f16_buf = _as_u16_contiguous(kv_cache.reshape(physical_rows, 512), dtype)

    topk_buf = (
        (
            topk_indices.reshape(Q, topk)
            if topk_indices.dtype == mx.int32
            else topk_indices.reshape(Q, topk).astype(mx.int32)
        )
        if use_topk
        else mx.zeros((1,), dtype=mx.int32)
    )
    force_simd = not want_mpp
    params = mx.array(
        [
            Q,
            Hq,
            D,
            eff_kv,
            topk,
            1 if use_topk else 0,
            1 if kv_is_fp8 else 0,
            _float_to_u32(sm_scale),
            io_bf16,
        ],
        dtype=mx.uint32,
    )
    out_u16 = _kernel_dsa_mqa_prefill(force_simd)(
        inputs=[
            _as_u16_contiguous(q, dtype),
            kv_fp8_buf,
            kv_f16_buf,
            topk_buf,
            q_positions,
            params,
        ],
        grid=(Q * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(Q, Hq, D)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["dsa_sparse_mqa_prefill_simd" if force_simd else "dsa_sparse_mqa_prefill_mpp"] += 1
    return out_u16.view(dtype)


def dsa_sparse_mqa_attend(
    q: mx.array,
    kv_cache: mx.array,
    q_positions: mx.array,
    *,
    topk_indices: Optional[mx.array] = None,
    kv_len: Optional[int] = None,
    kv_is_fp8: bool = True,
    softmax_scale: Optional[float] = None,
    use_mpp: Optional[bool] = None,
    split_kv: Optional[int] = None,
) -> mx.array:
    """Auto-dispatching 16:1 d=256 NoPE MQA (split-KV decode for Q<=16, MMA prefill for Q>16)."""
    Q = int(q.shape[0])
    if Q <= 16:
        return dsa_sparse_mqa_decode(
            q,
            kv_cache,
            q_positions,
            topk_indices=topk_indices,
            kv_len=kv_len,
            kv_is_fp8=kv_is_fp8,
            softmax_scale=softmax_scale,
            split_kv=split_kv,
        )
    return dsa_sparse_mqa_prefill(
        q,
        kv_cache,
        q_positions,
        topk_indices=topk_indices,
        kv_len=kv_len,
        kv_is_fp8=kv_is_fp8,
        softmax_scale=softmax_scale,
        use_mpp=use_mpp,
    )
