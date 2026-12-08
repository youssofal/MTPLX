# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple M5+ NAX symmetric INT8 Split-KV Flash Attention.

Class C exactness: zero-rotation per-(token, kv_head) symmetric INT8 K and V
with FP32 online softmax (lazy base-2 rescaling) and deterministic FP32
Split-KV log-sum-exp combine.

Kernels:
  1. ``quantize_kv_sym_int8``: single-launch symmetric INT8 quantizer for
     ``K, V: [1, Hkv, T, D]`` (full prefill or incremental append slices
     ``[1, Hkv, S, D]``) producing ``[Hkv, T, D] int8`` + ``[Hkv, T] float32``.
  2. ``quantize_q_sym_int8``: lightweight prologue quantizer that fuses
     ``(query_row, gqa_head)`` straight from ``[1, Hq, q_len, D]`` into
     contiguous (optionally ``BM``-padded) ``[Hkv, PADDED_M, D] int8`` +
     ``[Hkv, PADDED_M] float32`` once across all KV splits.
  3. ``kv_int8_nax_attend``: fused ``FUSED_M = q_len * gqa`` Split-KV Flash
     Attention (``BM = 32`` when ``FUSED_M <= 32``, ``BM = 64`` when
     ``FUSED_M > 32``; ``BK_TOK = 32``; ``256`` threads / ``8`` simdgroups).
     - Double-staged ``k_stage`` + ``v_stage`` with software-pipelined
       ``uint4`` (16 B/thread) coalesced DRAM loads overlapped with NAX math.
     - Per-row disjoint ``scores`` (``float``) / ``probs_padded`` (``half``)
       reuse guarded by an intra-simdgroup barrier.
     - Exactly ``3`` ``threadgroup_barrier``s per 32 KV tokens (down from 18).
     - Metal 4.0 MPP path: ``int8_t x int8_t -> int32_t`` QK and native mixed
       ``half x int8_t -> float`` PV (zero V dequantization pass).
     - Metal 3.1 portable SIMD fallback (``#if !MTPLX_HAS_METAL4_MPP``) with
       identical threadgroup memory footprint (``<= 25.44 KiB <= 28 KiB``).
     - Supports dense causal, non-causal, branching tree ancestor bitmasks
       (``ancestors_u32[q_len]``), and sparse block lists
       (``block_ids[num_blocks]``, ``block_size`` dividing ``32``).
  4. ``kv_int8_nax_attend_tokens``: per-row sparse token-list Split-KV Flash
     Attention over ``tok_idx: [S, K_sel] int32`` and ``tok_ok: [S, K_sel] bool``
     (``TOK_BM = 16``, ``BK_TOK = 32``, ``128`` threads / ``4`` simdgroups,
     ``<= 18.64 KiB <= 28 KiB`` SRAM, ``3`` barriers per 32-token tile) so
     QSA ``rows_gather`` verify runs on INT8 KV with exact per-row mask
     fidelity and zero gathered K/V copies.
  5. ``kv_int8_nax_combine``: single-launch deterministic FP32 Split-KV
     log-sum-exp combine writing directly to ``[1, Hq, q_len, D]``. Bypassed
     entirely when ``num_splits == 1``.

Dynamic graph tensors (``mx.compile`` + single-CB ``ReplaySite``):
  - ``kv_int8_nax_attend`` and ``kv_int8_nax_attend_tokens`` accept scalar
    ``()`` or 1-element ``(1,)`` ``int32`` / ``uint32`` ``mx.array`` values for
    ``kv_len`` (and ``anchor_pos``), building the ``[16] uint32`` ``params``
    tensor via pure MLX graph ops (zero ``.item()`` / host sync). When
    ``params[8] == 0``, the Metal kernels derive 32-token-aligned
    ``chunk_tokens`` at runtime from the live active token count so a single
    compiled graph for a bucketed ``T_cap`` scans only live tokens.
  - ``append_kv_sym_int8`` accepts scalar/1-element ``mx.array`` ``offset``
    using pure functional ``mx.slice_update(..., axes=(1,))`` (zero ``.item()``),
    matching MLX's native buffer-donation contract for fixed-bank replay leaves.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
import struct
import threading
from typing import Any

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels.v3_affine_panel import _v3_preamble

__all__ = [
    "ATTEND_THREADS",
    "BARRIERS_PER_KV_TILE",
    "BK_TOK",
    "ENV_INLINE_Q",
    "ENV_NONTEMPORAL_KV",
    "EXACTNESS_CLASS",
    "M1_MAX_THREADS",
    "MAX_GQA",
    "MAX_Q_LEN",
    "MAX_SPLITS",
    "MAX_TG_BYTES",
    "MAX_TREE_Q_LEN",
    "NONTEMPORAL_MIN_KV",
    "QUANT_THREADS",
    "SUPPORTED_ATTEND_DTYPES",
    "SUPPORTED_BLOCK_SIZES",
    "SUPPORTED_HEAD_DIMS",
    "SUPPORTED_QUANT_DTYPES",
    "TOK_ATTEND_THREADS",
    "TOK_BM",
    "OfflineKernelSpec",
    "append_kv_sym_int8",
    "attend_tg_bytes",
    "build_attend_params",
    "build_tree_ancestors_u32",
    "choose_num_splits",
    "combine_tg_bytes",
    "dispatch_geometry",
    "eval_key_visible",
    "inline_q_enabled",
    "kernel_specs_for_offline_compile",
    "kv_int8_attend_reference_np",
    "kv_int8_attend_tokens_reference_np",
    "kv_int8_nax_attend",
    "kv_int8_nax_attend_tokens",
    "kv_int8_nax_combine",
    "nax_mpp_enabled",
    "nontemporal_kv_enabled",
    "quant_kv_tg_bytes",
    "quant_q_tg_bytes",
    "quantize_kv_sym_int8",
    "quantize_q_sym_int8",
    "quantize_sym_int8_np",
    "reset_stats",
    "runtime_chunk_tokens",
    "select_bm",
    "stats",
    "tok_attend_fq_tg_bytes",
    "tok_attend_tg_bytes",
    "tok_dispatch_geometry",
]

EXACTNESS_CLASS = "C"

SUPPORTED_HEAD_DIMS: tuple[int, ...] = (128, 256)
SUPPORTED_BLOCK_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
SUPPORTED_ATTEND_DTYPES: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16)
SUPPORTED_QUANT_DTYPES: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16, mx.float32)

MAX_GQA = 16
MAX_Q_LEN = 64
MAX_TREE_Q_LEN = 32
MAX_SPLITS = 64
BK_TOK = 32
ATTEND_THREADS = 256
TOK_ATTEND_THREADS = 128
TOK_BM = 16
QUANT_THREADS = 128
_INDEX_ARRAY_DTYPES: tuple[mx.Dtype, ...] = (mx.int32, mx.uint32)
MAX_TG_BYTES = 28 * 1024
M1_MAX_THREADS = 704
BARRIERS_PER_KV_TILE = 3
LAZY_RESCALE_LOG2_DELTA = 8.0
DEFAULT_TARGET_TGS = 128
NONTEMPORAL_MIN_KV = 8192
ENV_NONTEMPORAL_KV = "MTPLX_KV_I8_NONTEMPORAL"
ENV_INLINE_Q = "MTPLX_KV_I8_INLINE_Q"
_OFF_ENV_VALUES = frozenset({"0", "off", "false", "no", "disabled"})
_ON_ENV_VALUES = frozenset({"1", "on", "true", "yes"})
_LOG2E = 1.4426950408889634
_NEG_FLT_MAX_LIT = "-3.402823466e+38f"
_PARAMS_LEN = 16

_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "quant_kv_calls": 0,
    "quant_q_calls": 0,
    "attend_calls": 0,
    "attend_mpp_calls": 0,
    "attend_simd_calls": 0,
    "attend_direct_calls": 0,
    "attend_split_calls": 0,
    "attend_sparse_calls": 0,
    "attend_tokens_calls": 0,
    "attend_tokens_inline_q_calls": 0,
    "attend_nontemporal_calls": 0,
    "attend_tree_calls": 0,
    "attend_gated_calls": 0,
    "combine_calls": 0,
}


def nontemporal_kv_enabled(t_cap: int, override: bool | None = None) -> bool:
    """True when cold KV streaming loads should use ``__builtin_nontemporal_load``."""
    if override is not None:
        return bool(override)
    raw = (os.environ.get(ENV_NONTEMPORAL_KV) or "auto").strip().lower()
    if raw in _OFF_ENV_VALUES:
        return False
    if raw in _ON_ENV_VALUES:
        return True
    return int(t_cap) >= NONTEMPORAL_MIN_KV


def inline_q_enabled() -> bool:
    """True when ``kv_int8_nax_attend_tokens`` fuses Q quantization into TG SRAM."""
    raw = (os.environ.get(ENV_INLINE_Q) or "1").strip().lower()
    return raw not in _OFF_ENV_VALUES


def stats() -> dict[str, int]:
    """Return a snapshot of kernel dispatch counters."""
    with _LOCK:
        return dict(_STATS)


def reset_stats() -> None:
    """Reset kernel dispatch counters."""
    with _LOCK:
        for k in _STATS:
            _STATS[k] = 0


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


@dataclass(frozen=True)
class OfflineKernelSpec:
    """Exact Metal kernel header, signature, and source for offline compilation."""

    name: str
    header: str
    input_params: tuple[tuple[str, str], ...]
    output_params: tuple[tuple[str, str], ...]
    source: str
    threads: int
    tg_bytes: int
    use_mpp: bool


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _i32_bits(value: int) -> int:
    return int(value) & 0xFFFFFFFF


def _validate_scalar_index_array(val: mx.array, name: str) -> mx.array:
    """Validate a scalar ``()`` or 1-element ``(1,)`` ``int32``/``uint32`` tensor.

    Inspects only static MLX shape/dtype metadata (zero ``.item()`` / sync).
    Returns a 1-element ``(1,)`` view preserving the input dtype.
    """
    if val.dtype not in _INDEX_ARRAY_DTYPES:
        raise ValueError(
            f"{name} mx.array must have dtype int32 or uint32, got {val.dtype}"
        )
    if val.ndim > 1 or int(val.size) != 1:
        raise ValueError(
            f"{name} mx.array must be scalar () or 1-element (1,), got shape {val.shape}"
        )
    return val.reshape((1,))


def _clamp_kv_len_u32(kv_arr: mx.array, t_cap: int) -> mx.array:
    """Clamp a validated ``(1,)`` ``int32``/``uint32`` ``kv_len`` to ``[0, t_cap]``."""
    if kv_arr.dtype == mx.int32:
        return mx.clip(kv_arr, 0, int(t_cap)).astype(mx.uint32)
    return mx.minimum(kv_arr, mx.array([int(t_cap)], dtype=mx.uint32))


def _check_not_bool_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be an int or scalar mx.array, not bool")
    return int(val)


def _metal_type_name(dtype: mx.Dtype) -> str:
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float16:
        return "half"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype: {dtype}")


def _dtype_tag(dtype: mx.Dtype) -> str:
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float16:
        return "fp16"
    if dtype == mx.float32:
        return "fp32"
    raise ValueError(f"Unsupported dtype: {dtype}")


def _require_metal_gpu(op_name: str) -> None:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            f"{op_name} requires Metal GPU default device "
            f"(got default_device={mx.default_device()}, metal_available={mx.metal.is_available()})"
        )


def nax_mpp_enabled(use_mpp: bool | None = None) -> bool:
    """True when Metal 4.0 MPP tensor ops should be selected."""
    if use_mpp is not None:
        return bool(use_mpp)
    return bool(nax_detect.nax_available())


def select_bm(fused_m: int) -> int:
    """Choose row tile ``BM`` (``32`` for ``fused_m <= 32``, else ``64``)."""
    fm = int(fused_m)
    if fm < 1:
        raise ValueError(f"fused_m must be >= 1, got {fm}")
    return 32 if fm <= 32 else 64


def quant_kv_tg_bytes() -> int:
    """Exact threadgroup SRAM bytes for ``quantize_kv_sym_int8``."""
    # float tg_max[2][2] (16 B) + uint32_t tg_nan[2][2] (16 B)
    return 32


def quant_q_tg_bytes() -> int:
    """Exact threadgroup SRAM bytes for ``quantize_q_sym_int8``."""
    # float tg_max[4] (16 B) + uint32_t tg_nan[4] (16 B)
    return 32


def combine_tg_bytes() -> int:
    """Exact threadgroup SRAM bytes for ``kv_int8_nax_combine``."""
    # float tg_w[64] (256 B) + tg_m2[2] (8 B) + tg_l2[2] (8 B)
    # + tg_nan2[2] (8 B) + tg_any2[2] (8 B) = 288 B (16-byte aligned).
    return 288


def attend_tg_bytes(bm: int, head_dim: int) -> int:
    """Exact ``sizeof(AttendTgMem)`` in bytes for ``(bm, head_dim)``."""
    b = int(bm)
    d = int(head_dim)
    if b not in (32, 64):
        raise ValueError(f"bm must be 32 or 64, got {b}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    # k_stage[32*D] + v_stage[32*D] + union(scores[BM*32], probs_padded[BM*64])
    # + q_sc_scaled[BM] + k_sc[32] + v_sc[32] + row_m[BM] + row_l[BM]
    # + row_alpha[BM] + key_pos[32] + row_nan[BM]
    total = 2 * BK_TOK * d + b * BK_TOK * 4 + b * 4 * 4 + 3 * BK_TOK * 4 + b
    assert total % 16 == 0
    return total


def tok_attend_tg_bytes(head_dim: int) -> int:
    """Exact ``sizeof(TokAttendTgMem)`` in bytes for per-row token-list attend."""
    d = int(head_dim)
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    b = TOK_BM
    total = 2 * BK_TOK * d + b * BK_TOK * 4 + b * 4 * 4 + 3 * BK_TOK * 4 + b
    assert total % 16 == 0
    return total


def tok_attend_fq_tg_bytes(head_dim: int) -> int:
    """Exact ``sizeof(TokAttendTgMem)`` with inline TG-staged ``q_stage[16*D]``."""
    d = int(head_dim)
    total = tok_attend_tg_bytes(d) + TOK_BM * d
    assert total % 16 == 0
    assert total <= MAX_TG_BYTES
    return total


def choose_num_splits(
    kv_len: int,
    hkv: int,
    row_tiles: int,
    *,
    target_tgs: int = DEFAULT_TARGET_TGS,
    max_splits: int = MAX_SPLITS,
) -> int:
    """Pick Split-KV partition count in ``1..max_splits`` aligned to 32-token tiles.

    Targets ``80..160`` active threadgroups (default ``128``) across a 40-core
    Apple GPU while avoiding excessive partial-output bandwidth on short KV
    sequences and eliminating empty trailing splits.
    """
    n_kv = int(kv_len)
    n_hkv = int(hkv)
    n_rt = int(row_tiles)
    cap = int(max_splits)
    if n_hkv < 1:
        raise ValueError(f"hkv must be >= 1, got {n_hkv}")
    if n_rt < 1:
        raise ValueError(f"row_tiles must be >= 1, got {n_rt}")
    if not (1 <= cap <= MAX_SPLITS):
        raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}], got {cap}")
    if n_kv <= 4 * BK_TOK:
        return 1

    base_tgs = n_hkv * n_rt
    tgt = max(1, int(target_tgs))
    if base_tgs >= tgt:
        return 1

    num_kv_tiles = (n_kv + BK_TOK - 1) // BK_TOK
    # Keep each split's work well above partial-write overhead when row_tiles >= 2.
    min_tiles_per_split = 2 if n_rt == 1 else 4
    max_by_len = max(1, num_kv_tiles // min_tiles_per_split)
    desired = (tgt + base_tgs - 1) // base_tgs
    raw_splits = max(1, min(cap, max_by_len, desired))

    tiles_per_split = (num_kv_tiles + raw_splits - 1) // raw_splits
    actual_splits = (num_kv_tiles + tiles_per_split - 1) // tiles_per_split
    return max(1, min(cap, actual_splits))


def _chunk_tokens_for_splits(total_tokens: int, num_splits: int) -> int:
    if total_tokens <= 0:
        return BK_TOK
    num_tiles = ((total_tokens - 1) // BK_TOK) + 1
    tiles_per_split = (num_tiles + num_splits - 1) // num_splits
    return tiles_per_split * BK_TOK


def runtime_chunk_tokens(active_tokens: int, num_splits: int) -> int:
    """Mirror the Metal kernel's ``params[8] == 0`` runtime chunk formula."""
    ns = int(num_splits)
    if not (1 <= ns <= MAX_SPLITS):
        raise ValueError(f"num_splits must be in [1, {MAX_SPLITS}], got {ns}")
    return _chunk_tokens_for_splits(max(0, int(active_tokens)), ns)


def build_attend_params(
    *,
    hkv: int,
    gqa: int,
    q_len: int,
    fused_m: int,
    padded_m: int,
    kv_len: int | mx.array,
    t_cap: int,
    num_splits: int,
    chunk_tokens: int,
    causal: bool,
    anchor_pos: int | mx.array | None,
    scale: float,
    num_blocks: int = 0,
    block_size: int = 0,
    kv_len_bias: int = 0,
) -> mx.array:
    """Pack the ``[16] uint32`` kernel descriptor with zero host syncs.

    When ``kv_len`` and ``anchor_pos`` are Python ``int``s, packs directly on
    the host. When either is a scalar/1-element ``mx.array`` (``int32`` or
    ``uint32``), packs via a single pure-graph ``mx.concatenate`` without
    calling ``.item()``. Negative ``int32`` ``anchor_pos`` values preserve
    their exact two's-complement bit pattern via ``.view(mx.uint32)``.
    """
    kv_is_arr = isinstance(kv_len, mx.array)
    anc_is_arr = isinstance(anchor_pos, mx.array)
    scale_bits = _f32_bits(float(scale) * _LOG2E)
    causal_u32 = 1 if causal else 0

    if not kv_is_arr and not anc_is_arr:
        n_kv = _check_not_bool_int(kv_len, "kv_len")
        eff_anc = (
            (n_kv - int(q_len))
            if anchor_pos is None
            else _check_not_bool_int(anchor_pos, "anchor_pos")
        )
        params_list = [
            int(hkv),
            int(gqa),
            int(q_len),
            int(fused_m),
            int(padded_m),
            n_kv,
            int(t_cap),
            int(num_splits),
            int(chunk_tokens),
            causal_u32,
            _i32_bits(eff_anc),
            scale_bits,
            int(num_blocks),
            int(block_size),
            _i32_bits(int(kv_len_bias)),
            0,
        ]
        assert len(params_list) == _PARAMS_LEN
        return mx.array(params_list, dtype=mx.uint32)

    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        return _pack_params_metal(
            hkv=int(hkv),
            gqa=int(gqa),
            q_len=int(q_len),
            fused_m=int(fused_m),
            padded_m=int(padded_m),
            kv_len=kv_len,
            t_cap=int(t_cap),
            num_splits=int(num_splits),
            chunk_tokens=int(chunk_tokens),
            causal_u32=causal_u32,
            anchor_pos=anchor_pos,
            scale_bits=scale_bits,
            num_blocks=int(num_blocks),
            block_size=int(block_size),
        )

    if kv_is_arr:
        kv_u32 = _clamp_kv_len_u32(
            _validate_scalar_index_array(kv_len, "kv_len"), int(t_cap)
        )
    else:
        n_kv = _check_not_bool_int(kv_len, "kv_len")
        kv_u32 = mx.array([max(0, min(n_kv, int(t_cap)))], dtype=mx.uint32)

    if anc_is_arr:
        anc_u32 = _validate_scalar_index_array(anchor_pos, "anchor_pos").view(mx.uint32)
    elif anchor_pos is None:
        anc_u32 = (
            kv_u32.astype(mx.int32) - mx.array([int(q_len)], dtype=mx.int32)
        ).view(mx.uint32)
    else:
        anc_u32 = mx.array(
            [_i32_bits(_check_not_bool_int(anchor_pos, "anchor_pos"))],
            dtype=mx.uint32,
        )

    head = mx.array(
        [int(hkv), int(gqa), int(q_len), int(fused_m), int(padded_m)],
        dtype=mx.uint32,
    )
    mid = mx.array(
        [int(t_cap), int(num_splits), int(chunk_tokens), causal_u32],
        dtype=mx.uint32,
    )
    tail = mx.array(
        [scale_bits, int(num_blocks), int(block_size), 0, 0],
        dtype=mx.uint32,
    )
    return mx.concatenate([head, kv_u32, mid, anc_u32, tail], axis=0)


@lru_cache(maxsize=8)
def _get_pack_params_kernel(kv_signed: bool, anc_mode: int):
    # anc_mode: 0 = derive (kv_clamped - q_len), 1 = read dynamic anc_in, 2 = keep base[10]
    kv_expr = (
        "uint32_t(clamp(kv_in[0], int32_t(0), int32_t(T_CAP)))"
        if kv_signed
        else "min(kv_in[0], uint32_t(T_CAP))"
    )
    if anc_mode == 1:
        anc_expr = "uint32_t(anc_in[0])"
        in_names = ["base", "kv_in", "anc_in"]
    elif anc_mode == 0:
        anc_expr = f"uint32_t(int32_t({kv_expr}) - int32_t(Q_LEN))"
        in_names = ["base", "kv_in"]
    else:
        anc_expr = "base[10]"
        in_names = ["base", "kv_in"]
    src = f"""
  const uint tid = thread_position_in_grid.x;
  if (tid >= 16u) return;
  uint32_t v = base[tid];
  if (tid == 5u) {{
    v = {kv_expr};
  }} else if (tid == 10u) {{
    v = {anc_expr};
  }}
  out[tid] = v;
"""
    tag = "i32" if kv_signed else "u32"
    return mx.fast.metal_kernel(
        name=f"mtplx_kv_i8_pack_params_{tag}_a{anc_mode}",
        input_names=in_names,
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )


def _pack_params_metal(
    *,
    hkv: int,
    gqa: int,
    q_len: int,
    fused_m: int,
    padded_m: int,
    kv_len: int | mx.array,
    t_cap: int,
    num_splits: int,
    chunk_tokens: int,
    causal_u32: int,
    anchor_pos: int | mx.array | None,
    scale_bits: int,
    num_blocks: int,
    block_size: int,
) -> mx.array:
    kv_is_arr = isinstance(kv_len, mx.array)
    if kv_is_arr:
        kv_arr = _validate_scalar_index_array(kv_len, "kv_len")
        kv_signed = kv_arr.dtype == mx.int32
    else:
        kv_arr = mx.array([max(0, min(_check_not_bool_int(kv_len, "kv_len"), t_cap))], dtype=mx.uint32)
        kv_signed = False
    if isinstance(anchor_pos, mx.array):
        anc_arr = _validate_scalar_index_array(anchor_pos, "anchor_pos").view(mx.uint32)
        anc_mode = 1
        anc_static = 0
    elif anchor_pos is None:
        anc_arr = None
        anc_mode = 0
        anc_static = 0
    else:
        anc_arr = None
        anc_mode = 2
        anc_static = _i32_bits(_check_not_bool_int(anchor_pos, "anchor_pos"))
    base = mx.array(
        [
            hkv, gqa, q_len, fused_m, padded_m,
            0, t_cap, num_splits, chunk_tokens, causal_u32,
            anc_static, scale_bits, num_blocks, block_size, 0, 0,
        ],
        dtype=mx.uint32,
    )
    kern = _get_pack_params_kernel(kv_signed, anc_mode)
    inputs = [base, kv_arr] if anc_arr is None else [base, kv_arr, anc_arr]
    return kern(
        inputs=inputs,
        template=[("T_CAP", int(t_cap)), ("Q_LEN", int(q_len))],
        grid=(16, 1, 1),
        threadgroup=(16, 1, 1),
        output_shapes=[(16,)],
        output_dtypes=[mx.uint32],
    )[0]


def tok_dispatch_geometry(
    *,
    hq: int,
    hkv: int,
    q_len: int,
    head_dim: int,
    k_sel: int,
    num_splits: int | None = None,
    target_tgs: int = DEFAULT_TARGET_TGS,
) -> dict[str, Any]:
    """Pure-arithmetic dispatch and SRAM audit for ``kv_int8_nax_attend_tokens``."""
    n_hq = int(hq)
    n_hkv = int(hkv)
    ql = int(q_len)
    d = int(head_dim)
    ks = int(k_sel)
    if n_hkv < 1 or n_hq < 1 or (n_hq % n_hkv) != 0:
        raise ValueError(f"hq ({n_hq}) must be a positive multiple of hkv ({n_hkv})")
    gqa = n_hq // n_hkv
    if not (1 <= gqa <= MAX_GQA):
        raise ValueError(f"gqa must be in [1, {MAX_GQA}], got {gqa}")
    if not (1 <= ql <= MAX_Q_LEN):
        raise ValueError(f"q_len must be in [1, {MAX_Q_LEN}], got {ql}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if ks < 0:
        raise ValueError(f"k_sel must be >= 0, got {ks}")

    fused_m = ql * gqa
    padded_m = (ql - 1) * gqa + TOK_BM
    if num_splits is None:
        ns = choose_num_splits(ks, n_hkv, ql, target_tgs=target_tgs)
    else:
        ns = int(num_splits)
        if not (1 <= ns <= MAX_SPLITS):
            raise ValueError(f"num_splits must be in [1, {MAX_SPLITS}], got {ns}")

    chunk_tokens = _chunk_tokens_for_splits(ks, ns)
    tg_bytes = tok_attend_tg_bytes(d)
    return {
        "hq": n_hq,
        "hkv": n_hkv,
        "gqa": gqa,
        "q_len": ql,
        "head_dim": d,
        "fused_m": fused_m,
        "padded_m": padded_m,
        "bm": TOK_BM,
        "bk_tok": BK_TOK,
        "k_sel": ks,
        "num_splits": ns,
        "chunk_tokens": chunk_tokens,
        "attend_threads": TOK_ATTEND_THREADS,
        "quant_threads": QUANT_THREADS,
        "combine_threads": d,
        "attend_tgs": (ql, n_hkv, ns),
        "attend_total_tgs": ql * n_hkv * ns,
        "attend_tg_bytes": tg_bytes,
        "quant_q_tg_bytes": quant_q_tg_bytes(),
        "combine_tg_bytes": combine_tg_bytes(),
        "barriers_per_kv_tile": BARRIERS_PER_KV_TILE,
        "uses_combine": ns > 1,
        "dispatches": 3 if ns > 1 else 2,
    }


def dispatch_geometry(
    *,
    hq: int,
    hkv: int,
    q_len: int,
    head_dim: int,
    kv_len: int,
    num_blocks: int | None = None,
    block_size: int = 4,
    num_splits: int | None = None,
    target_tgs: int = DEFAULT_TARGET_TGS,
) -> dict[str, Any]:
    """Pure-arithmetic dispatch and SRAM geometry audit (zero GPU work)."""
    n_hq = int(hq)
    n_hkv = int(hkv)
    ql = int(q_len)
    d = int(head_dim)
    if n_hkv < 1 or n_hq < 1 or (n_hq % n_hkv) != 0:
        raise ValueError(f"hq ({n_hq}) must be a positive multiple of hkv ({n_hkv})")
    gqa = n_hq // n_hkv
    if not (1 <= gqa <= MAX_GQA):
        raise ValueError(f"gqa must be in [1, {MAX_GQA}], got {gqa}")
    if not (1 <= ql <= MAX_Q_LEN):
        raise ValueError(f"q_len must be in [1, {MAX_Q_LEN}], got {ql}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if num_blocks is not None:
        if int(block_size) not in SUPPORTED_BLOCK_SIZES:
            raise ValueError(
                f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}"
            )
        if int(num_blocks) < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
        eff_tokens = int(num_blocks) * int(block_size)
    else:
        if int(kv_len) < 0:
            raise ValueError(f"kv_len must be >= 0, got {kv_len}")
        eff_tokens = int(kv_len)

    fused_m = ql * gqa
    bm = select_bm(fused_m)
    row_tiles = (fused_m + bm - 1) // bm
    padded_m = row_tiles * bm
    if num_splits is None:
        ns = choose_num_splits(eff_tokens, n_hkv, row_tiles, target_tgs=target_tgs)
    else:
        ns = int(num_splits)
        if not (1 <= ns <= MAX_SPLITS):
            raise ValueError(f"num_splits must be in [1, {MAX_SPLITS}], got {ns}")

    chunk_tokens = _chunk_tokens_for_splits(eff_tokens, ns)
    tg_bytes = attend_tg_bytes(bm, d)
    return {
        "hq": n_hq,
        "hkv": n_hkv,
        "gqa": gqa,
        "q_len": ql,
        "head_dim": d,
        "fused_m": fused_m,
        "padded_m": padded_m,
        "bm": bm,
        "bk_tok": BK_TOK,
        "row_tiles": row_tiles,
        "eff_tokens": eff_tokens,
        "num_splits": ns,
        "chunk_tokens": chunk_tokens,
        "attend_threads": ATTEND_THREADS,
        "quant_threads": QUANT_THREADS,
        "combine_threads": d,
        "attend_tgs": (row_tiles, n_hkv, ns),
        "attend_total_tgs": row_tiles * n_hkv * ns,
        "attend_tg_bytes": tg_bytes,
        "quant_kv_tg_bytes": quant_kv_tg_bytes(),
        "quant_q_tg_bytes": quant_q_tg_bytes(),
        "combine_tg_bytes": combine_tg_bytes(),
        "barriers_per_kv_tile": BARRIERS_PER_KV_TILE,
        "uses_combine": ns > 1,
        "dispatches": 3 if ns > 1 else 2,
    }


# ---------------------------------------------------------------------------
# Pure NumPy Reference & Mask Helpers (CPU tests and parity verification)
# ---------------------------------------------------------------------------


def build_tree_ancestors_u32(attn_mask: np.ndarray) -> np.ndarray:
    """Pack a ``[q_len, q_len]`` boolean ancestor matrix into ``[q_len] uint32``.

    Bit ``j`` of ``out[q_row]`` is ``1`` when ``attn_mask[q_row, j]`` is truthy.
    """
    mask = np.asarray(attn_mask, dtype=np.bool_)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError(f"attn_mask must be square 2D, got shape {mask.shape}")
    ql = int(mask.shape[0])
    if not (1 <= ql <= MAX_TREE_Q_LEN):
        raise ValueError(f"tree q_len must be in [1, {MAX_TREE_Q_LEN}], got {ql}")
    bits = (np.uint32(1) << np.arange(ql, dtype=np.uint32))[None, :]
    return np.sum(np.where(mask, bits, np.uint32(0)), axis=1, dtype=np.uint32)


def eval_key_visible(
    key_pos: int,
    q_row: int,
    *,
    kv_len: int,
    q_len: int,
    anchor_pos: int,
    causal: bool = True,
    ancestor_mask: int | None = None,
) -> bool:
    """Exact scalar visibility rule mirrored in the Metal softmax stage."""
    kp = int(key_pos)
    if kp < 0 or kp >= int(kv_len):
        return False
    if ancestor_mask is not None:
        if kp < int(anchor_pos):
            return True
        rel = kp - int(anchor_pos)
        if rel < int(q_len) and rel < MAX_TREE_Q_LEN:
            return ((int(ancestor_mask) >> rel) & 1) != 0
        return False
    if causal:
        return kp <= int(anchor_pos) + int(q_row)
    return True


def quantize_sym_int8_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-row symmetric INT8 quantizer matching the Metal kernels.

    - Normal finite row: ``amax = max_d |x[d]|``, ``scale = amax / 127.0``,
      ``code = clamp(rint(x / scale), -127, 127)``.
    - Zero row: ``scale = 0.0``, ``code = 0``.
    - Non-finite row (NaN or Inf): ``scale = NaN``, ``code = 0``.
    """
    xf = np.asarray(x, dtype=np.float32)
    if xf.ndim < 1:
        raise ValueError(f"x must have ndim >= 1, got shape {xf.shape}")
    bad = ~np.all(np.isfinite(xf), axis=-1)
    safe = np.where(bad[..., None], np.float32(0.0), xf)
    amax = np.max(np.abs(safe), axis=-1).astype(np.float32)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inv = np.where(amax > np.float32(0.0), np.float32(127.0) / amax, np.float32(0.0))
        use_div = (amax > np.float32(0.0)) & ~np.isfinite(inv)
        scaled = np.where(
            use_div[..., None],
            np.where(scale[..., None] > np.float32(0.0), safe / np.maximum(scale[..., None], np.float32(1e-45)), np.float32(0.0)),
            safe * np.where(np.isfinite(inv), inv, np.float32(0.0))[..., None],
        )
    codes = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
    codes = np.where((bad | (amax == np.float32(0.0)))[..., None], np.int8(0), codes)
    scale = np.where(bad, np.float32(np.nan), np.where(amax > np.float32(0.0), scale, np.float32(0.0)))
    return codes, scale.astype(np.float32)


def kv_int8_attend_reference_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
    kv_len: int | None = None,
    causal: bool = True,
    anchor_pos: int | None = None,
    ancestors_u32: np.ndarray | None = None,
    block_ids: np.ndarray | None = None,
    block_size: int = 4,
    quantized: bool = False,
    simulate_kernel: bool = False,
    num_splits: int = 1,
) -> np.ndarray:
    """Reference attention in FP32, optionally simulating INT8 kernel math."""
    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    b, hq, ql, d = qf.shape
    kb, hkv, t_cap, kd = kf.shape
    assert b == 1 and kb == 1 and kd == d and vf.shape == kf.shape
    gqa = hq // hkv
    n_kv = t_cap if kv_len is None else int(kv_len)
    eff_scale = np.float32((d ** -0.5) if scale is None else float(scale))
    eff_anchor = (n_kv - ql) if anchor_pos is None else int(anchor_pos)
    anc = None if ancestors_u32 is None else np.asarray(ancestors_u32, dtype=np.uint32)

    if n_kv == 0:
        return np.zeros((1, hq, ql, d), dtype=np.float32)

    if block_ids is not None:
        bids = np.asarray(block_ids, dtype=np.int64).reshape(-1)
        if bids.size == 0:
            return np.zeros((1, hq, ql, d), dtype=np.float32)
        offsets = np.arange(int(block_size), dtype=np.int64)[None, :]
        cand = (bids[:, None] * int(block_size) + offsets).reshape(-1)
        cand_valid = (np.repeat(bids, int(block_size)) >= 0) & (cand >= 0) & (cand < n_kv) & (cand < t_cap)
        key_positions = np.where(cand_valid, cand, -1)
    else:
        key_positions = np.arange(n_kv, dtype=np.int64)

    n_cand = int(key_positions.shape[0])
    out = np.zeros((1, hq, ql, d), dtype=np.float32)

    if quantized or simulate_kernel:
        k_i8, k_sc = quantize_sym_int8_np(kf[0])
        v_i8, v_sc = quantize_sym_int8_np(vf[0])
        q_i8, q_sc = quantize_sym_int8_np(qf[0])

    vis_mat = np.zeros((ql, n_cand), dtype=np.bool_)
    for qr in range(ql):
        am = None if anc is None else int(anc[qr])
        for ci in range(n_cand):
            vis_mat[qr, ci] = eval_key_visible(
                int(key_positions[ci]),
                qr,
                kv_len=n_kv,
                q_len=ql,
                anchor_pos=eff_anchor,
                causal=causal,
                ancestor_mask=am,
            )

    safe_pos = np.maximum(key_positions, 0)
    for kvh in range(hkv):
        if quantized or simulate_kernel:
            ki = np.where(key_positions[:, None] >= 0, k_i8[kvh, safe_pos], np.int8(0))
            vi = np.where(key_positions[:, None] >= 0, v_i8[kvh, safe_pos], np.int8(0))
            ks = np.where(key_positions >= 0, k_sc[kvh, safe_pos], np.float32(0.0))
            vs = np.where(key_positions >= 0, v_sc[kvh, safe_pos], np.float32(0.0))
        else:
            ksel = np.where(key_positions[:, None] >= 0, kf[0, kvh, safe_pos], np.float32(0.0))
            vsel = np.where(key_positions[:, None] >= 0, vf[0, kvh, safe_pos], np.float32(0.0))

        for g in range(gqa):
            qh = kvh * gqa + g
            if simulate_kernel:
                ns = max(1, int(num_splits))
                chunk = _chunk_tokens_for_splits(n_cand, ns)
                log2e = np.float32(_LOG2E)
                pm = np.full((ql, ns), np.float32(-3.402823466e38), dtype=np.float32)
                pl = np.zeros((ql, ns), dtype=np.float32)
                po = np.zeros((ql, ns, d), dtype=np.float32)
                for qr in range(ql):
                    q_nan = not np.isfinite(q_sc[qh, qr])
                    q_scale2 = np.float32(0.0) if q_nan else np.float32(q_sc[qh, qr] * eff_scale * log2e)
                    for sp in range(ns):
                        s0 = sp * chunk
                        s1 = min(s0 + chunk, n_cand)
                        rm = np.float32(-3.402823466e38)
                        rl = np.float32(0.0)
                        rnan = q_nan
                        oa = np.zeros((d,), dtype=np.float32)
                        for t0 in range(s0, s1, BK_TOK):
                            t1 = min(t0 + BK_TOK, s1)
                            vis_t = vis_mat[qr, t0:t1]
                            if not np.any(vis_t):
                                continue
                            dot_i32 = (q_i8[qh, qr].astype(np.int32)[None, :] * ki[t0:t1].astype(np.int32)).sum(axis=-1)
                            ks_t = ks[t0:t1]
                            vs_t = vs[t0:t1]
                            sv = dot_i32.astype(np.float32) * (q_scale2 * ks_t)
                            if np.any(np.isnan(ks_t[vis_t])) or np.any(np.isnan(vs_t[vis_t])) or np.any(np.isnan(sv[vis_t])):
                                rnan = True
                            if rnan:
                                continue
                            tmax = np.float32(np.max(sv[vis_t]))
                            tvmax = np.float32(np.max(np.abs(vs_t[vis_t])))
                            if rl == np.float32(0.0):
                                rm = tmax
                                alpha = np.float32(1.0)
                            else:
                                delta = float(tmax - rm)
                                pv_risk = (
                                    delta > 0.0
                                    and float(tvmax) > 64.0
                                    and float(np.exp2(min(delta, 30.0))) * float(tvmax) > 16384.0
                                )
                                if delta > LAZY_RESCALE_LOG2_DELTA or pv_risk:
                                    mdiff = float(rm - tmax)
                                    alpha = np.float32(np.exp2(mdiff) if mdiff > -126.0 else 0.0)
                                    rm = tmax
                                else:
                                    alpha = np.float32(1.0)
                            diff = sv - rm
                            p = np.where(vis_t & (diff > np.float32(-126.0)), np.exp2(np.maximum(diff, np.float32(-126.0))), np.float32(0.0)).astype(np.float32)
                            rl = np.float32(alpha * rl + np.sum(p, dtype=np.float32))
                            if alpha != np.float32(1.0):
                                oa = (oa * alpha).astype(np.float32)
                            ph = (p * vs_t).astype(np.float16).astype(np.float32)
                            oa = (oa + ph @ vi[t0:t1].astype(np.float32)).astype(np.float32)
                        if rnan:
                            pm[qr, sp] = np.float32(np.nan)
                            pl[qr, sp] = np.float32(np.nan)
                        elif rl > np.float32(0.0):
                            pm[qr, sp] = rm
                            pl[qr, sp] = rl
                            po[qr, sp] = oa
                    if np.any(np.isnan(pm[qr])) or np.any(np.isnan(pl[qr])):
                        out[0, qh, qr] = np.float32(np.nan)
                    else:
                        has = pl[qr] > np.float32(0.0)
                        if np.any(has):
                            gmax = np.float32(np.max(pm[qr, has]))
                            md = pm[qr] - gmax
                            w = np.where(has & (md > np.float32(-126.0)), np.exp2(np.maximum(md, np.float32(-126.0))), np.float32(0.0)).astype(np.float32)
                            tot_l = np.sum(w * pl[qr], dtype=np.float32)
                            out[0, qh, qr] = (np.sum(w[:, None] * po[qr], axis=0, dtype=np.float32) / tot_l).astype(np.float32)
            else:
                for qr in range(ql):
                    vis_r = vis_mat[qr]
                    if not np.any(vis_r):
                        if quantized and np.isnan(q_sc[qh, qr]):
                            out[0, qh, qr] = np.float32(np.nan)
                        elif not quantized and not np.all(np.isfinite(qf[0, qh, qr])):
                            out[0, qh, qr] = np.float32(np.nan)
                        continue
                    if quantized:
                        if np.isnan(q_sc[qh, qr]) or np.any(np.isnan(ks[vis_r])) or np.any(np.isnan(vs[vis_r])):
                            out[0, qh, qr] = np.float32(np.nan)
                            continue
                        dots = (q_i8[qh, qr].astype(np.int32)[None, :] * ki[vis_r].astype(np.int32)).sum(axis=-1).astype(np.float32)
                        logits = dots * (q_sc[qh, qr] * ks[vis_r] * eff_scale)
                        v_use = vi[vis_r].astype(np.float32) * vs[vis_r, None]
                    else:
                        logits = (qf[0, qh, qr] @ ksel[vis_r].T) * eff_scale
                        v_use = vsel[vis_r]
                    if np.any(np.isnan(logits)) or np.any(np.isnan(v_use)):
                        out[0, qh, qr] = np.float32(np.nan)
                        continue
                    logits = logits - np.max(logits)
                    w = np.exp(logits).astype(np.float32)
                    w = w / np.sum(w, dtype=np.float32)
                    out[0, qh, qr] = (w @ v_use).astype(np.float32)
    return out


def kv_int8_attend_tokens_reference_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    tok_idx: np.ndarray,
    tok_ok: np.ndarray,
    *,
    scale: float | None = None,
    kv_len: int | None = None,
    anchor_pos: int | None = None,
    ancestors_u32: np.ndarray | None = None,
    quantized: bool = False,
) -> np.ndarray:
    """FP32 reference for per-row sparse token-list attention."""
    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    b, hq, ql, d = qf.shape
    kb, hkv, t_cap, kd = kf.shape
    assert b == 1 and kb == 1 and kd == d and vf.shape == kf.shape
    gqa = hq // hkv
    n_kv = t_cap if kv_len is None else max(0, min(int(kv_len), t_cap))
    eff_scale = np.float32((d ** -0.5) if scale is None else float(scale))
    eff_anchor = (n_kv - ql) if anchor_pos is None else int(anchor_pos)
    anc = None if ancestors_u32 is None else np.asarray(ancestors_u32, dtype=np.uint32)

    idx_arr = np.asarray(tok_idx, dtype=np.int64)
    ok_arr = np.asarray(tok_ok, dtype=np.bool_)
    if idx_arr.ndim == 3 and idx_arr.shape[0] == 1:
        idx_arr = idx_arr[0]
    if ok_arr.ndim == 3 and ok_arr.shape[0] == 1:
        ok_arr = ok_arr[0]
    assert idx_arr.shape == ok_arr.shape and idx_arr.ndim == 2 and idx_arr.shape[0] == ql

    if quantized:
        k_i8, k_sc = quantize_sym_int8_np(kf[0])
        v_i8, v_sc = quantize_sym_int8_np(vf[0])
        q_i8, q_sc = quantize_sym_int8_np(qf[0])

    out = np.zeros((1, hq, ql, d), dtype=np.float32)
    for qr in range(ql):
        row_idx = idx_arr[qr]
        vis = ok_arr[qr] & (row_idx >= 0) & (row_idx < n_kv)
        if anc is not None:
            am = int(anc[qr])
            rel = row_idx - eff_anchor
            in_tail = row_idx >= eff_anchor
            in_tree = (rel >= 0) & (rel < min(ql, MAX_TREE_Q_LEN))
            safe_rel = np.where(in_tree, rel, 0)
            bit_ok = ((np.uint32(am) >> safe_rel.astype(np.uint32)) & np.uint32(1)) != 0
            vis = vis & (~in_tail | (in_tree & bit_ok))
        sel = row_idx[vis]
        for kvh in range(hkv):
            for g in range(gqa):
                qh = kvh * gqa + g
                if sel.size == 0:
                    if (quantized and np.isnan(q_sc[qh, qr])) or (
                        not quantized and not np.all(np.isfinite(qf[0, qh, qr]))
                    ):
                        out[0, qh, qr] = np.float32(np.nan)
                    continue
                if quantized:
                    if (
                        np.isnan(q_sc[qh, qr])
                        or np.any(np.isnan(k_sc[kvh, sel]))
                        or np.any(np.isnan(v_sc[kvh, sel]))
                    ):
                        out[0, qh, qr] = np.float32(np.nan)
                        continue
                    dots = (
                        q_i8[qh, qr].astype(np.int32)[None, :]
                        * k_i8[kvh, sel].astype(np.int32)
                    ).sum(axis=-1).astype(np.float32)
                    logits = dots * (q_sc[qh, qr] * k_sc[kvh, sel] * eff_scale)
                    v_use = v_i8[kvh, sel].astype(np.float32) * v_sc[kvh, sel, None]
                else:
                    logits = (qf[0, qh, qr] @ kf[0, kvh, sel].T) * eff_scale
                    v_use = vf[0, kvh, sel]
                if np.any(np.isnan(logits)) or np.any(np.isnan(v_use)):
                    out[0, qh, qr] = np.float32(np.nan)
                    continue
                logits = logits - np.max(logits)
                w = np.exp(logits).astype(np.float32)
                w = w / np.sum(w, dtype=np.float32)
                out[0, qh, qr] = (w @ v_use).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Metal Shader Source Builders (Single Source of Truth for MLX & Offline Tests)
# ---------------------------------------------------------------------------


_STRIDED_AND_NT_HDR = """
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_KV_I8_HAS_NT 1
#endif
#endif

inline uint4 mtplx_load_u4_kv(const device int8_t* base, uint64_t byte_off) {
#if defined(MTPLX_KV_I8_NT) && (MTPLX_KV_I8_NT == 1) && defined(MTPLX_KV_I8_HAS_NT)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(base + byte_off));
#else
  return *reinterpret_cast<const device uint4*>(base + byte_off);
#endif
}

inline uint4 mtplx_load_u4_kv(const constant int8_t* base, uint64_t byte_off) {
  return *reinterpret_cast<const constant uint4*>(base + byte_off);
}

template <typename T>
inline T mtplx_exact_sigmoid(T v) {
  const T one = static_cast<T>(1.0f);
  const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
  return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const device T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const device vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const constant T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const constant vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}
"""


def _quant_header(dtype: mx.Dtype, *, include_strided: bool = False) -> str:
    # _v3_preamble gives mtplx::is_nan_f32 / is_finite_f32 / quiet_nan_f32.
    base_dt = mx.bfloat16 if dtype == mx.bfloat16 else mx.float16
    in_t = _metal_type_name(dtype)
    extra = _STRIDED_AND_NT_HDR if include_strided else ""
    return (
        _v3_preamble(use_mpp=False, dtype=base_dt)
        + f"\ntypedef {in_t} mtplx_q_in_t;\n"
        + extra
    )


def _build_quant_kv_source(head_dim: int, *, strided: bool = False) -> str:
    # 128 threads/TG (4 simdgroups): SGs 0..1 quantize K, SGs 2..3 quantize V.
    # 64 threads/vector: D=256 -> 4 elems/thread (char4 = 128 B/SG coalesced),
    #                    D=128 -> 2 elems/thread (char2 =  64 B/SG coalesced).
    elems = head_dim // 64
    tg_bytes = quant_kv_tg_bytes()
    if strided:
        load_stmt = f"""
  const vec<mtplx_q_in_t, {elems}> raw = (is_v == 0u)
      ? mtplx_load_vec_strided<mtplx_q_in_t, {elems}>(
            k_in,
            size_t(kv_head) * size_t(k_in_strides[1]) + size_t(tok) * size_t(k_in_strides[2]),
            d0,
            size_t(k_in_strides[3]))
      : mtplx_load_vec_strided<mtplx_q_in_t, {elems}>(
            v_in,
            size_t(kv_head) * size_t(v_in_strides[1]) + size_t(tok) * size_t(v_in_strides[2]),
            d0,
            size_t(v_in_strides[3]));"""
    else:
        load_stmt = f"""
  const device mtplx_q_in_t* src_ptr = (is_v == 0u) ? k_in : v_in;
  const vec<mtplx_q_in_t, {elems}> raw =
      *reinterpret_cast<const device vec<mtplx_q_in_t, {elems}>*>(src_ptr + row_off + d0);"""
    return f"""
  const uint32_t Hkv = params[0];
  const uint32_t T = params[1];
  const uint32_t tok = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  if (tok >= T || kv_head >= Hkv) {{
    return;
  }}

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t is_v = sg >> 1u;
  const uint32_t local_sg = sg & 1u;
  const uint32_t local_t = (local_sg << 5u) + lane;
  const uint32_t d0 = local_t * {elems}u;

  const uint64_t sc_off = uint64_t(kv_head) * uint64_t(T) + uint64_t(tok);
  const uint64_t row_off = sc_off * {head_dim}u;

  struct alignas(16) QuantKvTg {{
    float max_val[2][2];
    uint32_t nan_flag[2][2];
  }};
  static_assert(sizeof(QuantKvTg) == {tg_bytes}u, "QuantKvTg size mismatch");
  threadgroup QuantKvTg tg;
{load_stmt}

  float vals[{elems}];
  float lmax = 0.0f;
  uint32_t lnan = 0u;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    const float fv = float(raw[e]);
    vals[e] = fv;
    if (!mtplx::is_finite_f32(fv)) {{
      lnan = 1u;
    }} else {{
      lmax = max(lmax, fabs(fv));
    }}
  }}

  const float sg_max = simd_max(lmax);
  const uint32_t sg_nan = simd_or(lnan);
  if (lane == 0u) {{
    tg.max_val[is_v][local_sg] = sg_max;
    tg.nan_flag[is_v][local_sg] = sg_nan;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float amax = max(tg.max_val[is_v][0], tg.max_val[is_v][1]);
  const bool bad = ((tg.nan_flag[is_v][0] | tg.nan_flag[is_v][1]) != 0u) || !mtplx::is_finite_f32(amax);
  const bool nonzero = (!bad) && (amax > 0.0f);
  const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
  const float inv = nonzero ? (127.0f / amax) : 0.0f;
  const bool use_div = nonzero && !mtplx::is_finite_f32(inv);

  vec<int8_t, {elems}> qvec = vec<int8_t, {elems}>(int8_t(0));
  if (nonzero) {{
    #pragma unroll
    for (uint32_t e = 0u; e < {elems}u; ++e) {{
      const float scaled = use_div ? (vals[e] / sc) : (vals[e] * inv);
      qvec[e] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
    }}
  }}

  device int8_t* dst_i8 = (is_v == 0u) ? k_i8 : v_i8;
  *reinterpret_cast<device vec<int8_t, {elems}>*>(dst_i8 + row_off + d0) = qvec;
  if (local_t == 0u) {{
    device float* dst_sc = (is_v == 0u) ? k_sc : v_sc;
    dst_sc[sc_off] = sc;
  }}
"""


def _build_quant_q_source(head_dim: int) -> str:
    # 128 threads/TG (4 simdgroups), 1 fused row r = q_row * gqa + g per TG.
    # D=256 -> 2 elems/thread; D=128 -> 1 elem/thread.
    elems = head_dim // QUANT_THREADS
    tg_bytes = quant_q_tg_bytes()
    if elems == 1:
        load_code = "const float v0 = float(q_in[src_row_off + tid]);\n  float vals[1] = {v0};"
        store_code = "q_i8[dst_row_off + tid] = q0;"
        zero_code = "q_i8[dst_row_off + tid] = int8_t(0);"
        quant_code = """
  int8_t q0 = int8_t(0);
  if (nonzero) {
    const float scaled = use_div ? (vals[0] / sc) : (vals[0] * inv);
    q0 = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
  }"""
    else:
        load_code = (
            f"const vec<mtplx_q_in_t, {elems}> raw = "
            f"*reinterpret_cast<const device vec<mtplx_q_in_t, {elems}>*>(q_in + src_row_off + tid * {elems}u);\n"
            f"  float vals[{elems}];\n"
            f"  #pragma unroll\n"
            f"  for (uint32_t e = 0u; e < {elems}u; ++e) {{ vals[e] = float(raw[e]); }}"
        )
        store_code = (
            f"*reinterpret_cast<device vec<int8_t, {elems}>*>(q_i8 + dst_row_off + tid * {elems}u) = qvec;"
        )
        zero_code = (
            f"*reinterpret_cast<device vec<int8_t, {elems}>*>(q_i8 + dst_row_off + tid * {elems}u) = "
            f"vec<int8_t, {elems}>(int8_t(0));"
        )
        quant_code = f"""
  vec<int8_t, {elems}> qvec = vec<int8_t, {elems}>(int8_t(0));
  if (nonzero) {{
    #pragma unroll
    for (uint32_t e = 0u; e < {elems}u; ++e) {{
      const float scaled = use_div ? (vals[e] / sc) : (vals[e] * inv);
      qvec[e] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
    }}
  }}"""

    return f"""
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t q_len = params[2];
  const uint32_t fused_m = params[3];
  const uint32_t padded_m = params[4];

  const uint32_t r = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  if (r >= padded_m || kv_head >= Hkv) {{
    return;
  }}

  const uint64_t dst_sc_off = uint64_t(kv_head) * uint64_t(padded_m) + uint64_t(r);
  const uint64_t dst_row_off = dst_sc_off * {head_dim}u;

  if (r >= fused_m) {{
    {zero_code}
    if (tid == 0u) {{
      q_sc[dst_sc_off] = 0.0f;
    }}
    return;
  }}

  const uint32_t q_row = r / gqa;
  const uint32_t g = r - q_row * gqa;
  const uint32_t qh = kv_head * gqa + g;
  const uint64_t src_row_off =
      (uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * {head_dim}u;

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;

  struct alignas(16) QuantQTg {{
    float max_val[4];
    uint32_t nan_flag[4];
  }};
  static_assert(sizeof(QuantQTg) == {tg_bytes}u, "QuantQTg size mismatch");
  threadgroup QuantQTg tg;

  {load_code}

  float lmax = 0.0f;
  uint32_t lnan = 0u;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    if (!mtplx::is_finite_f32(vals[e])) {{
      lnan = 1u;
    }} else {{
      lmax = max(lmax, fabs(vals[e]));
    }}
  }}

  const float sg_max = simd_max(lmax);
  const uint32_t sg_nan = simd_or(lnan);
  if (lane == 0u) {{
    tg.max_val[sg] = sg_max;
    tg.nan_flag[sg] = sg_nan;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float amax = max(max(tg.max_val[0], tg.max_val[1]), max(tg.max_val[2], tg.max_val[3]));
  const uint32_t any_nan = tg.nan_flag[0] | tg.nan_flag[1] | tg.nan_flag[2] | tg.nan_flag[3];
  const bool bad = (any_nan != 0u) || !mtplx::is_finite_f32(amax);
  const bool nonzero = (!bad) && (amax > 0.0f);
  const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
  const float inv = nonzero ? (127.0f / amax) : 0.0f;
  const bool use_div = nonzero && !mtplx::is_finite_f32(inv);

  {quant_code}
  {store_code}
  if (tid == 0u) {{
    q_sc[dst_sc_off] = sc;
  }}
"""


_TOK_ATTEND_HELPERS_HDR = """
template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_row,
    OkPtr tok_ok_row,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_row[slot]) {
    return -1;
  }
  const int32_t tok = tok_idx_row[slot];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}

template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok_strided(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_base,
    size_t idx_s1,
    OkPtr tok_ok_base,
    size_t ok_s1,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_base[size_t(slot) * ok_s1]) {
    return -1;
  }
  const int32_t tok = tok_idx_base[size_t(slot) * idx_s1];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}
"""


_ATTEND_HELPERS_HDR = """
template <typename IdxPtr>
inline int32_t mtplx_resolve_sparse_tok(
    uint32_t cand,
    uint32_t eff_end,
    IdxPtr block_ids,
    uint32_t num_blocks,
    uint32_t block_size,
    uint32_t kv_len,
    uint32_t t_cap) {
  if (cand >= eff_end) {
    return -1;
  }
  const uint32_t b_idx = cand / block_size;
  if (b_idx >= num_blocks) {
    return -1;
  }
  const int32_t bid = block_ids[b_idx];
  if (bid < 0) {
    return -1;
  }
  const uint32_t in_b = cand - b_idx * block_size;
  const int64_t phys = int64_t(bid) * int64_t(block_size) + int64_t(in_b);
  if (phys < 0 || uint64_t(phys) >= uint64_t(kv_len) || uint64_t(phys) >= uint64_t(t_cap)) {
    return -1;
  }
  return int32_t(phys);
}
"""


def _build_attend_source(
    *,
    head_dim: int,
    bm: int,
    use_sparse: bool,
    use_tree: bool,
    split_out: bool,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
) -> str:
    d = int(head_dim)
    expected_tg = attend_tg_bytes(bm, d)
    load_passes = (BK_TOK * d) // (ATTEND_THREADS * 16)  # 2 for D=256, 1 for D=128
    tok_shift = 4 if d == 256 else 3
    col_mask = 15 if d == 256 else 7
    tok_stride = 16 if d == 256 else 32

    qk_sg_m = 16 if bm == 64 else 8
    sm_row_shift = 2 if bm == 64 else 3
    sm_sub_mask = 3 if bm == 64 else 7
    sm_elems = 8 if bm == 64 else 4

    if bm == 64:
        pv_sg_m_expr = "sg >> 1u"
        pv_sg_d_expr = "sg & 1u"
        pv_sg_d = d // 2
        sm_xor_max = (
            "tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));\n"
            "    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));\n"
            "    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));\n"
            "    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));\n"
            "    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));\n"
            "    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));\n"
            "    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));\n"
            "    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));"
        )
        sm_xor_sum = (
            "tsum += simd_shuffle_xor(tsum, ushort(1));\n"
            "    tsum += simd_shuffle_xor(tsum, ushort(2));"
        )
    else:
        pv_sg_m_expr = "sg >> 2u"
        pv_sg_d_expr = "sg & 3u"
        pv_sg_d = d // 4
        sm_xor_max = (
            "tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));\n"
            "    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));\n"
            "    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));\n"
            "    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));\n"
            "    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));\n"
            "    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(4)));\n"
            "    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));\n"
            "    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));\n"
            "    tile_vis |= simd_shuffle_xor(tile_vis, ushort(4));\n"
            "    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));\n"
            "    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));\n"
            "    tile_nan |= simd_shuffle_xor(tile_nan, ushort(4));"
        )
        sm_xor_sum = (
            "tsum += simd_shuffle_xor(tsum, ushort(1));\n"
            "    tsum += simd_shuffle_xor(tsum, ushort(2));\n"
            "    tsum += simd_shuffle_xor(tsum, ushort(4));"
        )

    pv_subs = pv_sg_d // 32  # 4 (64,256), 2 (32,256)/(64,128), 1 (32,128)
    fb_rows = bm if d == 256 else (bm // 2)

    def _phys_expr(cand_var: str) -> str:
        if use_sparse:
            return (
                f"mtplx_resolve_sparse_tok({cand_var}, eff_end, block_ids, "
                "num_blocks, block_size, kv_len, t_cap)"
            )
        return f"({cand_var} < eff_end) ? int32_t({cand_var}) : -1"

    def _emit_load_regs(reg_name: str, src_ptr: str, base_tok: str) -> str:
        lines = [f"uint4 {reg_name}[{load_passes}];"]
        for p in range(load_passes):
            tok_e = f"(ld_tok0 + {p * tok_stride}u)" if p > 0 else "ld_tok0"
            lines.append(
                f"{{ const uint32_t c_idx = {base_tok} + {tok_e};\n"
                f"      const int32_t ph = {_phys_expr('c_idx')};\n"
                f"      {reg_name}[{p}] = (ph >= 0) ? "
                f"mtplx_load_u4_kv({src_ptr}, uint64_t(ph) * {d}u + ld_col16) : uint4(0u); }}"
            )
        return "\n    ".join(lines)

    def _emit_store_regs(reg_name: str, dst_arr: str) -> str:
        lines = []
        for p in range(load_passes):
            tok_e = f"(ld_tok0 + {p * tok_stride}u)" if p > 0 else "ld_tok0"
            lines.append(
                f"*reinterpret_cast<threadgroup uint4*>(&{dst_arr}[{tok_e} * {d}u + ld_col16]) = {reg_name}[{p}];"
            )
        return "\n    ".join(lines)

    if use_sparse:
        sparse_params = (
            "const uint32_t num_blocks = params[12];\n"
            "  const uint32_t block_size = params[13];\n"
            "  const uint32_t total_cand = num_blocks * block_size;\n"
            "  uint32_t chunk_tokens = params[8];\n"
            "  if (chunk_tokens == 0u) {\n"
            "    const uint32_t total_kv_tiles = (total_cand > 0u) ? (((total_cand - 1u) >> 5u) + 1u) : 0u;\n"
            "    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;\n"
            "    chunk_tokens = dyn_tps << 5u;\n"
            "  }\n"
            "  const uint32_t split_start = split_idx * chunk_tokens;\n"
            "  const uint32_t eff_end = (kv_len == 0u) ? 0u : min(split_start + chunk_tokens, total_cand);"
        )
    else:
        if use_tree:
            active_end_code = (
                "const int64_t tile_end = int64_t(anchor_pos) + int64_t(q_len);\n"
                "  const uint32_t active_end = (tile_end <= 0) ? 0u : uint32_t(min(int64_t(kv_len), tile_end));"
            )
        else:
            active_end_code = (
                "uint32_t active_end = kv_len;\n"
                "  if (causal != 0u) {\n"
                "    const uint32_t last_q_row = (m_tile + m_valid - 1u) / gqa;\n"
                "    const int64_t tile_end = int64_t(anchor_pos) + int64_t(last_q_row) + 1;\n"
                "    active_end = (tile_end <= 0) ? 0u : uint32_t(min(int64_t(kv_len), tile_end));\n"
                "  }"
            )
        sparse_params = (
            f"{active_end_code}\n"
            "  uint32_t chunk_tokens = params[8];\n"
            "  if (chunk_tokens == 0u) {\n"
            "    const uint32_t total_kv_tiles = (active_end > 0u) ? (((active_end - 1u) >> 5u) + 1u) : 0u;\n"
            "    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;\n"
            "    chunk_tokens = dyn_tps << 5u;\n"
            "  }\n"
            "  const uint32_t split_start = split_idx * chunk_tokens;\n"
            "  const uint32_t eff_end = min(split_start + chunk_tokens, active_end);"
        )

    tree_init = (
        "const uint32_t my_anc = (sm_row < m_valid && sm_q_row < q_len) ? ancestors_u32[sm_q_row] : 0u;"
        if use_tree
        else "const int32_t my_max_k = anchor_pos + int32_t(sm_q_row);"
    )

    if use_tree:
        vis_expr = (
            "(sm_row < m_valid) && (kp >= 0) && (uint32_t(kp) < kv_len) && "
            "((kp < anchor_pos) || "
            "((uint32_t(kp - anchor_pos) < q_len) && "
            "(uint32_t(kp - anchor_pos) < 32u) && "
            "(((my_anc >> uint32_t(kp - anchor_pos)) & 1u) != 0u)))"
        )
    else:
        vis_expr = (
            "(sm_row < m_valid) && (kp >= 0) && (uint32_t(kp) < kv_len) && "
            "((causal == 0u) || (kp <= my_max_k))"
        )

    sv_decls = "\n".join(
        f"  auto sV{c} = tV_full.slice<32, 32>(int(pv_d_base + {c * 32}u), 0);"
        for c in range(pv_subs)
    )
    ct_decls = "\n".join(
        f"  auto ct_o{c} = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();"
        for c in range(pv_subs)
    )
    ct_zeros = " ".join(f"ct_o{c}[i] = 0.0f;" for c in range(pv_subs))
    ct_scales = " ".join(f"ct_o{c}[i] *= a;" for c in range(pv_subs))
    ct_runs = "\n    ".join(f"mm_pv.run(tP, sV{c}, ct_o{c});" for c in range(pv_subs))

    if not split_out:
        if use_gate:
            empty_store = (
                f"const uint32_t hq_tot = Hkv * gqa;\n"
                f"      const mtplx_io_t aval = mtplx_io_t(oval);\n"
                f"      const size_t goff = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(col) * size_t(gate_strides[3]);\n"
                f"      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);\n"
                f"      out[(uint64_t(qr) * uint64_t(hq_tot) + uint64_t(qh)) * {d}u + col] = mtplx_io_t(float(aval) * float(sig));"
            )
            mpp_stores = "\n        ".join(
                f"{{ const uint32_t dc = pv_d_base + {c * 32}u + col;\n"
                f"          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o{c}[i] * inv_l) : 0.0f));\n"
                f"          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);\n"
                f"          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }}"
                for c in range(pv_subs)
            )
            mpp_row_off_code = (
                f"const uint64_t out_row_off = (uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u;\n"
                f"        const size_t g_row_off = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]);"
            )
            fb_store = (
                f"const mtplx_io_t aval = mtplx_io_t(oval);\n"
                f"      const size_t goff = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(fb_d) * size_t(gate_strides[3]);\n"
                f"      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);\n"
                f"      out[(uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u + fb_d] = mtplx_io_t(float(aval) * float(sig));"
            )
        else:
            empty_store = (
                f"out[(uint64_t(qh) * uint64_t(q_len) + uint64_t(qr)) * {d}u + col] = mtplx_io_t(oval);"
            )
            mpp_stores = "\n        ".join(
                f"out[out_row_off + pv_d_base + {c * 32}u + col] = "
                f"mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o{c}[i] * inv_l) : 0.0f));"
                for c in range(pv_subs)
            )
            mpp_row_off_code = (
                f"const uint64_t out_row_off = (uint64_t(qh) * uint64_t(q_len) + uint64_t(qr)) * {d}u;"
            )
            fb_store = (
                f"out[(uint64_t(qh) * uint64_t(q_len) + uint64_t(qr)) * {d}u + fb_d] = mtplx_io_t(oval);"
            )
        empty_epilogue = f"""
    for (uint32_t idx = tid; idx < m_valid * {d}u; idx += {ATTEND_THREADS}u) {{
      const uint32_t r = idx / {d}u;
      const uint32_t col = idx - r * {d}u;
      const uint32_t gr = m_tile + r;
      const uint32_t qr = gr / gqa;
      const uint32_t g = gr - qr * gqa;
      const uint32_t qh = kv_head * gqa + g;
      const float qs_check = q_sc[q_sc_base + gr];
      const float oval = mtplx::is_nan_f32(qs_check) ? mtplx::quiet_nan_f32() : 0.0f;
      {empty_store}
    }}
    return;"""

        mpp_epilogue = f"""
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = pv_m_base + uint32_t(coord[1]);
      if (r < m_valid) {{
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t gr = m_tile + r;
        const uint32_t qr = gr / gqa;
        const uint32_t g = gr - qr * gqa;
        const uint32_t qh = kv_head * gqa + g;
        {mpp_row_off_code}
        const bool r_nan = (tg.row_nan[r] != 0u);
        const float r_l = tg.row_l[r];
        const float inv_l = (r_l > 0.0f) ? (1.0f / r_l) : 0.0f;
        {mpp_stores}
      }}
    }}
  }}"""
        fb_epilogue = f"""
  for (uint32_t ri = 0u; ri < {fb_rows}u; ++ri) {{
    const uint32_t r = fb_row_base + ri;
    if (r < m_valid) {{
      const uint32_t gr = m_tile + r;
      const uint32_t qr = gr / gqa;
      const uint32_t g = gr - qr * gqa;
      const uint32_t qh = kv_head * gqa + g;
      const bool r_nan = (tg.row_nan[r] != 0u);
      const float r_l = tg.row_l[r];
      const float oval = r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (o_fb[ri] / r_l) : 0.0f);
      {fb_store}
    }}
  }}"""
    else:
        empty_epilogue = f"""
    if (tid < m_valid) {{
      const uint32_t gr = m_tile + tid;
      const uint64_t ml_off =
          (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
      const float qs_check = q_sc[q_sc_base + gr];
      if (mtplx::is_nan_f32(qs_check)) {{
        part_m[ml_off] = mtplx::quiet_nan_f32();
        part_l[ml_off] = mtplx::quiet_nan_f32();
      }} else {{
        part_m[ml_off] = {_NEG_FLT_MAX_LIT};
        part_l[ml_off] = 0.0f;
      }}
    }}
    return;"""

        mpp_stores = "\n        ".join(
            f"part_o[p_row_off + pv_d_base + {c * 32}u + col] = ct_o{c}[i];"
            for c in range(pv_subs)
        )
        mpp_epilogue = f"""
  if (tid < m_valid) {{
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {{
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    }} else if (tg.row_l[tid] > 0.0f) {{
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    }} else {{
      part_m[ml_off] = {_NEG_FLT_MAX_LIT};
      part_l[ml_off] = 0.0f;
    }}
  }}
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = pv_m_base + uint32_t(coord[1]);
      if (r < m_valid && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {{
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t gr = m_tile + r;
        const uint64_t p_row_off =
            ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * {d}u;
        {mpp_stores}
      }}
    }}
  }}"""
        fb_epilogue = f"""
  if (tid < m_valid) {{
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {{
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    }} else if (tg.row_l[tid] > 0.0f) {{
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    }} else {{
      part_m[ml_off] = {_NEG_FLT_MAX_LIT};
      part_l[ml_off] = 0.0f;
    }}
  }}
  for (uint32_t ri = 0u; ri < {fb_rows}u; ++ri) {{
    const uint32_t r = fb_row_base + ri;
    if (r < m_valid && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {{
      const uint32_t gr = m_tile + r;
      const uint64_t p_row_off =
          ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * {d}u;
      part_o[p_row_off + fb_d] = o_fb[ri];
    }}
  }}"""

    need_q_len = use_tree or (not split_out and not use_gate) or anc_mode == "derive"
    q_len_decl = "\n  const uint32_t q_len = params[2];" if need_q_len else ""
    causal_decl = "" if use_tree else "\n  const uint32_t causal = params[9];"
    fb_d_expr = "tid" if d == 256 else "(tid & 127u)"
    fb_row_base_expr = "0u" if d == 256 else f"((tid >> 7u) * {fb_rows}u)"
    if dyn_kv_len:
        if kv_signed:
            kv_len_expr = "uint32_t(clamp(int64_t(kv_len_in[0]) + int64_t(int32_t(params[14])), int64_t(0), int64_t(t_cap)))"
        else:
            kv_len_expr = "uint32_t(clamp(int64_t(uint64_t(kv_len_in[0])) + int64_t(int32_t(params[14])), int64_t(0), int64_t(t_cap)))"
    else:
        kv_len_expr = "min(params[5], t_cap)"
    kv_len_stmt = f"const uint32_t kv_len = {kv_len_expr};"
    if anc_mode == "dyn":
        anc_stmt = "const int32_t anchor_pos = int32_t(anc_in[0]);"
    elif anc_mode == "derive":
        anc_stmt = "const int32_t anchor_pos = int32_t(kv_len) - int32_t(q_len);"
    else:
        anc_stmt = "const int32_t anchor_pos = int32_t(params[10]);"

    return f"""
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];{q_len_decl}
  const uint32_t fused_m = params[3];
  const uint32_t padded_m = params[4];
  const uint32_t t_cap = params[6];
  {kv_len_stmt}
  const uint32_t num_splits = params[7];{causal_decl}
  {anc_stmt}
  const float scale_log2 = as_type<float>(params[11]);

  const uint32_t m_tile = threadgroup_position_in_grid.x * {bm}u;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  if (m_tile >= fused_m || kv_head >= Hkv || split_idx >= num_splits) {{
    return;
  }}

  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t m_valid = min({bm}u, fused_m - m_tile);
  const uint64_t q_sc_base = uint64_t(kv_head) * uint64_t(padded_m);
  const uint64_t kv_sc_base = uint64_t(kv_head) * uint64_t(t_cap);
  const device int8_t* q_tile_ptr = q_i8 + (q_sc_base + uint64_t(m_tile)) * {d}u;
  auto k_head_ptr = k_i8 + kv_sc_base * {d}u;
  auto v_head_ptr = v_i8 + kv_sc_base * {d}u;

  {sparse_params}
  const uint32_t num_tiles = (eff_end > split_start) ? ((eff_end - split_start + 31u) >> 5u) : 0u;
  if (num_tiles == 0u) {{
    {empty_epilogue}
  }}

  struct alignas(16) AttendTgMem {{
    int8_t k_stage[{BK_TOK * d}];
    int8_t v_stage[{BK_TOK * d}];
    union {{
      float scores[{bm * BK_TOK}];
      half probs_padded[{bm * 64}];
    }} sp;
    float q_sc_scaled[{bm}];
    float k_sc[{BK_TOK}];
    float v_sc[{BK_TOK}];
    float row_m[{bm}];
    float row_l[{bm}];
    float row_alpha[{bm}];
    int32_t key_pos[{BK_TOK}];
    uint8_t row_nan[{bm}];
  }};
  static_assert(sizeof(AttendTgMem) == {expected_tg}u, "AttendTgMem byte budget drift");
  static_assert(sizeof(AttendTgMem) <= {MAX_TG_BYTES}u, "AttendTgMem exceeded 28 KiB ceiling");
  threadgroup AttendTgMem tg;

  const uint32_t sm_row = tid >> {sm_row_shift}u;
  const uint32_t sm_sub = tid & {sm_sub_mask}u;
  const uint32_t sm_q_row = (sm_row < m_valid) ? ((m_tile + sm_row) / gqa) : 0u;
  {tree_init}

  float my_m = {_NEG_FLT_MAX_LIT};
  float my_l = 0.0f;
  uint32_t my_nan = 0u;
  if (sm_row < m_valid) {{
    const float qs_raw = q_sc[q_sc_base + uint64_t(m_tile + sm_row)];
    if (mtplx::is_nan_f32(qs_raw)) {{
      my_nan = 1u;
    }}
    if (sm_sub == 0u) {{
      tg.q_sc_scaled[sm_row] = (my_nan == 0u) ? (qs_raw * scale_log2) : 0.0f;
    }}
  }} else if (sm_sub == 0u) {{
    tg.q_sc_scaled[sm_row] = 0.0f;
  }}

  const uint32_t ld_tok0 = tid >> {tok_shift}u;
  const uint32_t ld_col16 = (tid & {col_mask}u) << 4u;

#if MTPLX_HAS_METAL4_MPP
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t qk_sg_m = sg >> 1u;
  const uint32_t qk_sg_n = sg & 1u;
  const uint32_t qk_m_base = qk_sg_m * {qk_sg_m}u;
  const uint32_t qk_n_base = qk_sg_n * 16u;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      {qk_sg_m}, 16, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
  auto tQ = tensor<device int8_t, extents<int, {d}, {qk_sg_m}>, tensor_inline>(
      const_cast<device int8_t*>(q_tile_ptr + uint64_t(qk_m_base) * {d}u),
      extents<int, {d}, {qk_sg_m}>());
  auto tK = tensor<threadgroup int8_t, extents<int, {d}, 16>, tensor_inline>(
      &tg.k_stage[qk_n_base * {d}u],
      extents<int, {d}, 16>());
  auto sQ_proto = tQ.slice<32, {qk_sg_m}>(0, 0);
  auto sK_proto = tK.slice<32, 16>(0, 0);
  auto ct_qk = mm_qk.get_destination_cooperative_tensor<
      decltype(sQ_proto), decltype(sK_proto), int32_t>();

  const uint32_t pv_sg_m = {pv_sg_m_expr};
  const uint32_t pv_sg_d = {pv_sg_d_expr};
  const uint32_t pv_m_base = pv_sg_m * 16u;
  const uint32_t pv_d_base = pv_sg_d * {pv_sg_d}u;

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, false, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
  auto tP_full = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(
      &tg.sp.probs_padded[pv_m_base * 64u],
      extents<int, 64, 16>());
  auto tP = tP_full.slice<32, 16>(0, 0);
  auto tV_full = tensor<threadgroup int8_t, extents<int, {d}, 32>, tensor_inline>(
      &tg.v_stage[0],
      extents<int, {d}, 32>());
{sv_decls}
{ct_decls}
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      {ct_zeros}
    }}
  }}
#else
  const uint32_t fb_d = {fb_d_expr};
  const uint32_t fb_row_base = {fb_row_base_expr};
  float o_fb[{fb_rows}];
  #pragma unroll
  for (uint32_t ri = 0u; ri < {fb_rows}u; ++ri) {{
    o_fb[ri] = 0.0f;
  }}
#endif

  // Prologue load: tile 0 keys + k_sc into tg.k_stage.
  {{
    {_emit_load_regs('k0_reg', 'k_head_ptr', 'split_start')}
    {_emit_store_regs('k0_reg', 'tg.k_stage')}
    if (tid < {BK_TOK}u) {{
      const uint32_t c0 = split_start + tid;
      const int32_t ph0 = {_phys_expr('c0')};
      tg.k_sc[tid] = (ph0 >= 0) ? k_sc[kv_sc_base + uint64_t(ph0)] : 0.0f;
    }}
  }}

  for (uint32_t ti = 0u; ti < num_tiles; ++ti) {{
    const uint32_t t0 = split_start + (ti << 5u);

    // Barrier 1 of 3: publish K[ti] & k_sc[ti] (and wait for PV[ti-1] reads).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: prefetch V[ti] into registers while computing QK[ti].
    {_emit_load_regs('v_reg', 'v_head_ptr', 't0')}
    int32_t ph_cur = -1;
    float vs_cur = 0.0f;
    if (tid < {BK_TOK}u) {{
      const uint32_t cc = t0 + tid;
      ph_cur = {_phys_expr('cc')};
      vs_cur = (ph_cur >= 0) ? v_sc[kv_sc_base + uint64_t(ph_cur)] : 0.0f;
    }}

#if MTPLX_HAS_METAL4_MPP
    #pragma unroll
    for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
      if (ct_qk.is_valid_element(i)) {{
        ct_qk[i] = 0;
      }}
    }}
    #pragma unroll
    for (int d0 = 0; d0 < {d}; d0 += 32) {{
      auto sQ = tQ.slice<32, {qk_sg_m}>(d0, 0);
      auto sK = tK.slice<32, 16>(d0, 0);
      mm_qk.run(sQ, sK, ct_qk);
    }}
    #pragma unroll
    for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
      if (ct_qk.is_valid_element(i)) {{
        const auto coord = ct_qk.get_multidimensional_index(i);
        const uint32_t r = qk_m_base + uint32_t(coord[1]);
        const uint32_t t = qk_n_base + uint32_t(coord[0]);
        const float ks = tg.k_sc[t];
        tg.sp.scores[r * {BK_TOK}u + t] = mtplx::is_nan_f32(ks)
            ? mtplx::quiet_nan_f32()
            : (float(ct_qk[i]) * (tg.q_sc_scaled[r] * ks));
      }}
    }}
#else
    for (uint32_t idx = tid; idx < {bm * BK_TOK}u; idx += {ATTEND_THREADS}u) {{
      const uint32_t r = idx >> 5u;
      const uint32_t t = idx & 31u;
      if (r < m_valid) {{
        const float ks = tg.k_sc[t];
        if (mtplx::is_nan_f32(ks)) {{
          tg.sp.scores[idx] = mtplx::quiet_nan_f32();
        }} else {{
          const device vec<int8_t, 4>* qp =
              reinterpret_cast<const device vec<int8_t, 4>*>(q_tile_ptr + uint64_t(r) * {d}u);
          const threadgroup vec<int8_t, 4>* kp =
              reinterpret_cast<const threadgroup vec<int8_t, 4>*>(&tg.k_stage[t * {d}u]);
          int32_t acc_i32 = 0;
          for (uint32_t dd = 0u; dd < {d // 4}u; ++dd) {{
            const vec<int8_t, 4> qv = qp[dd];
            const vec<int8_t, 4> kv = kp[dd];
            acc_i32 += int32_t(qv.x) * int32_t(kv.x)
                     + int32_t(qv.y) * int32_t(kv.y)
                     + int32_t(qv.z) * int32_t(kv.z)
                     + int32_t(qv.w) * int32_t(kv.w);
          }}
          tg.sp.scores[idx] = float(acc_i32) * (tg.q_sc_scaled[r] * ks);
        }}
      }} else {{
        tg.sp.scores[idx] = 0.0f;
      }}
    }}
#endif

    {_emit_store_regs('v_reg', 'tg.v_stage')}
    if (tid < {BK_TOK}u) {{
      tg.v_sc[tid] = vs_cur;
      tg.key_pos[tid] = ph_cur;
    }}

    // Barrier 2 of 3: publish scores[ti], V[ti], v_sc[ti], key_pos[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 1:1 online base-2 softmax with lazy rescale + V-scale fusion.
    float sv[{sm_elems}];
    float vsv[{sm_elems}];
    bool vis[{sm_elems}];
    float tmax = {_NEG_FLT_MAX_LIT};
    float tvmax = 0.0f;
    uint32_t tile_vis = 0u;
    uint32_t tile_nan = my_nan;
    const uint32_t sm_t_base = sm_sub * {sm_elems}u;

    #pragma unroll
    for (uint32_t e = 0u; e < {sm_elems}u; ++e) {{
      const uint32_t t = sm_t_base + e;
      const int32_t kp = tg.key_pos[t];
      const bool v_ok = {vis_expr};
      vis[e] = v_ok;
      const float s_val = tg.sp.scores[sm_row * {BK_TOK}u + t];
      const float vs_val = tg.v_sc[t];
      sv[e] = s_val;
      vsv[e] = vs_val;
      if (v_ok) {{
        tile_vis = 1u;
        if (mtplx::is_nan_f32(s_val) || mtplx::is_nan_f32(vs_val)) {{
          tile_nan = 1u;
        }} else {{
          tmax = max(tmax, s_val);
          tvmax = max(tvmax, fabs(vs_val));
        }}
      }}
    }}

    {sm_xor_max}

    float alpha = 1.0f;
    float pv_out[{sm_elems}];
    if (tile_nan != 0u) {{
      my_nan = 1u;
      #pragma unroll
      for (uint32_t e = 0u; e < {sm_elems}u; ++e) {{
        pv_out[e] = 0.0f;
      }}
    }} else if (tile_vis != 0u) {{
      if (my_l == 0.0f) {{
        my_m = tmax;
        alpha = 1.0f;
      }} else {{
        const float delta = tmax - my_m;
        const bool pv_risk = (delta > 0.0f) && (tvmax > 64.0f) &&
            (fast::exp2(min(delta, 30.0f)) * tvmax > 16384.0f);
        if ((delta > {LAZY_RESCALE_LOG2_DELTA}f) || pv_risk) {{
          const float m_diff = my_m - tmax;
          alpha = (m_diff > -126.0f) ? fast::exp2(m_diff) : 0.0f;
          my_m = tmax;
        }}
      }}
      float tsum = 0.0f;
      #pragma unroll
      for (uint32_t e = 0u; e < {sm_elems}u; ++e) {{
        const float diff = sv[e] - my_m;
        const float p = (vis[e] && (diff > -126.0f)) ? fast::exp2(diff) : 0.0f;
        tsum += p;
        pv_out[e] = (p != 0.0f) ? (p * vsv[e]) : 0.0f;
      }}
      {sm_xor_sum}
      my_l = fma(alpha, my_l, tsum);
    }} else {{
      #pragma unroll
      for (uint32_t e = 0u; e < {sm_elems}u; ++e) {{
        pv_out[e] = 0.0f;
      }}
    }}

    // Disjoint 128 B row slots allow safe intra-simdgroup scores -> probs reuse.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint32_t e = 0u; e < {sm_elems}u; ++e) {{
      tg.sp.probs_padded[sm_row * 64u + sm_t_base + e] = half(pv_out[e]);
    }}
    if (sm_sub == 0u) {{
      tg.row_alpha[sm_row] = alpha;
    }}

    // Barrier 3 of 3: publish probs[ti] & row_alpha[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: prefetch K[ti+1] into registers while accumulating PV[ti].
    const bool has_next = (ti + 1u) < num_tiles;
    const uint32_t t_next = t0 + {BK_TOK}u;
    uint4 kn_reg[{load_passes}];
    float ks_next = 0.0f;
    if (has_next) {{
      {_emit_load_regs('kn_tmp', 'k_head_ptr', 't_next')}
      #pragma unroll
      for (uint32_t p = 0u; p < {load_passes}u; ++p) {{
        kn_reg[p] = kn_tmp[p];
      }}
      if (tid < {BK_TOK}u) {{
        const uint32_t cn = t_next + tid;
        const int32_t phn = {_phys_expr('cn')};
        ks_next = (phn >= 0) ? k_sc[kv_sc_base + uint64_t(phn)] : 0.0f;
      }}
    }}

#if MTPLX_HAS_METAL4_MPP
    bool any_rescale = false;
    #pragma unroll
    for (uint32_t rr = 0u; rr < 16u; ++rr) {{
      if (tg.row_alpha[pv_m_base + rr] != 1.0f) {{
        any_rescale = true;
      }}
    }}
    if (any_rescale) {{
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
        if (ct_o0.is_valid_element(i)) {{
          const auto coord = ct_o0.get_multidimensional_index(i);
          const float a = tg.row_alpha[pv_m_base + uint32_t(coord[1])];
          {ct_scales}
        }}
      }}
    }}
    {ct_runs}
#else
    for (uint32_t ri = 0u; ri < {fb_rows}u; ++ri) {{
      const uint32_t r = fb_row_base + ri;
      const float a = tg.row_alpha[r];
      if (a != 1.0f) {{
        o_fb[ri] *= a;
      }}
      if (r < m_valid) {{
        float acc_v = o_fb[ri];
        const threadgroup half* pr = &tg.sp.probs_padded[r * 64u];
        for (uint32_t t = 0u; t < {BK_TOK}u; ++t) {{
          acc_v = fma(float(pr[t]), float(tg.v_stage[t * {d}u + fb_d]), acc_v);
        }}
        o_fb[ri] = acc_v;
      }}
    }}
#endif

    if (has_next) {{
      {_emit_store_regs('kn_reg', 'tg.k_stage')}
      if (tid < {BK_TOK}u) {{
        tg.k_sc[tid] = ks_next;
      }}
    }}
  }}

  if (sm_sub == 0u) {{
    tg.row_m[sm_row] = my_m;
    tg.row_l[sm_row] = my_l;
    tg.row_nan[sm_row] = uint8_t(my_nan);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
  {mpp_epilogue}
#else
  {fb_epilogue}
#endif
"""


def _build_tok_attend_source(
    *,
    head_dim: int,
    split_out: bool,
    inline_q: bool = False,
    strided_sel: bool = False,
    use_tree: bool = False,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
) -> str:
    """Per-row sparse token-list Split-KV Flash Attention (128 threads, TOK_BM=16).

    Each threadgroup owns one ``(q_row, kv_head, split_idx)`` covering all
    ``gqa <= 16`` query heads for ``q_row`` against ``tok_idx[q_row, :]`` and
    ``tok_ok[q_row, :]``. Reuses the exact 3-barrier double-pipelined tile loop,
    ``int8 x int8 -> int32`` QK, native mixed ``half x int8 -> float`` PV,
    Metal 3.1 portable SIMD fallback, and existing ``kv_int8_nax_combine``.
    """
    d = int(head_dim)
    expected_tg = tok_attend_fq_tg_bytes(d) if inline_q else tok_attend_tg_bytes(d)
    load_passes = (BK_TOK * d) // (TOK_ATTEND_THREADS * 16)  # 4 for D=256, 2 for D=128
    tok_shift = 4 if d == 256 else 3
    col_mask = 15 if d == 256 else 7
    tok_stride = 8 if d == 256 else 16
    pv_sg_d = d // 4
    pv_subs = pv_sg_d // 32  # 2 for D=256, 1 for D=128
    fb_d_passes = d // TOK_ATTEND_THREADS  # 2 for D=256, 1 for D=128
    q_elems_per_lane = d // 32  # 8 for D=256, 4 for D=128
    q_chunks = q_elems_per_lane // 4  # 2 for D=256, 1 for D=128 (MSL vec max N=4)

    def _phys_expr(slot_var: str) -> str:
        if strided_sel:
            return (
                f"mtplx_resolve_row_tok_strided({slot_var}, eff_end, "
                "tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len)"
            )
        return (
            f"mtplx_resolve_row_tok({slot_var}, eff_end, tok_idx_row, tok_ok_row, kv_len)"
        )

    def _emit_load_regs(reg_name: str, src_ptr: str, base_tok: str) -> str:
        lines = [f"uint4 {reg_name}[{load_passes}];"]
        for p in range(load_passes):
            tok_e = f"(ld_tok0 + {p * tok_stride}u)" if p > 0 else "ld_tok0"
            lines.append(
                f"{{ const uint32_t c_idx = {base_tok} + {tok_e};\n"
                f"      const int32_t ph = {_phys_expr('c_idx')};\n"
                f"      {reg_name}[{p}] = (ph >= 0) ? "
                f"mtplx_load_u4_kv({src_ptr}, uint64_t(ph) * {d}u + ld_col16) : uint4(0u); }}"
            )
        return "\n    ".join(lines)

    def _emit_store_regs(reg_name: str, dst_arr: str) -> str:
        lines = []
        for p in range(load_passes):
            tok_e = f"(ld_tok0 + {p * tok_stride}u)" if p > 0 else "ld_tok0"
            lines.append(
                f"*reinterpret_cast<threadgroup uint4*>(&{dst_arr}[{tok_e} * {d}u + ld_col16]) = {reg_name}[{p}];"
            )
        return "\n    ".join(lines)

    sv_decls = "\n".join(
        f"  auto sV{c} = tV_full.slice<32, 32>(int(pv_d_base + {c * 32}u), 0);"
        for c in range(pv_subs)
    )
    ct_decls = "\n".join(
        f"  auto ct_o{c} = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();"
        for c in range(pv_subs)
    )
    ct_zeros = " ".join(f"ct_o{c}[i] = 0.0f;" for c in range(pv_subs))
    ct_scales = " ".join(f"ct_o{c}[i] *= a;" for c in range(pv_subs))
    ct_runs = "\n    ".join(f"mm_pv.run(tP, sV{c}, ct_o{c});" for c in range(pv_subs))

    if inline_q:
        empty_nan_check_direct = f"""
    const uint32_t e_sg = simdgroup_index_in_threadgroup;
    const uint32_t e_lane = thread_index_in_simdgroup;
    for (uint32_t g = e_sg; g < gqa; g += 4u) {{
      const uint32_t qh = kv_head * gqa + g;
      const size_t qb = size_t(qh) * size_t(q_in_strides[1]) + size_t(q_row) * size_t(q_in_strides[2]);
      const size_t qds = size_t(q_in_strides[3]);
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t ch = 0u; ch < {q_chunks}u; ++ch) {{
        const vec<mtplx_io_t, 4> qv =
            mtplx_load_vec_strided<mtplx_io_t, 4>(q_in, qb, e_lane * {q_elems_per_lane}u + ch * 4u, qds);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {{
          if (!mtplx::is_finite_f32(float(qv[i]))) {{ lnan = 1u; }}
        }}
      }}
      const bool bad = (simd_or(lnan) != 0u);
      const float oval = bad ? mtplx::quiet_nan_f32() : 0.0f;
      #pragma unroll
      for (uint32_t e = 0u; e < {q_elems_per_lane}u; ++e) {{
        const uint32_t col = e_lane * {q_elems_per_lane}u + e;
        {"{ const mtplx_io_t aval = mtplx_io_t(oval); const size_t goff = size_t(q_row) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(col) * size_t(gate_strides[3]); const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]); out[(uint64_t(q_row) * uint64_t(Hkv * gqa) + uint64_t(qh)) * " + str(d) + "u + col] = mtplx_io_t(float(aval) * float(sig)); }" if use_gate else "out[(uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * " + str(d) + "u + col] = mtplx_io_t(oval);"}
      }}
    }}
    return;"""
        empty_nan_check_split = f"""
    const uint32_t e_sg = simdgroup_index_in_threadgroup;
    const uint32_t e_lane = thread_index_in_simdgroup;
    for (uint32_t g = e_sg; g < gqa; g += 4u) {{
      const uint32_t qh = kv_head * gqa + g;
      const size_t qb = size_t(qh) * size_t(q_in_strides[1]) + size_t(q_row) * size_t(q_in_strides[2]);
      const size_t qds = size_t(q_in_strides[3]);
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t ch = 0u; ch < {q_chunks}u; ++ch) {{
        const vec<mtplx_io_t, 4> qv =
            mtplx_load_vec_strided<mtplx_io_t, 4>(q_in, qb, e_lane * {q_elems_per_lane}u + ch * 4u, qds);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {{
          if (!mtplx::is_finite_f32(float(qv[i]))) {{ lnan = 1u; }}
        }}
      }}
      const bool bad = (simd_or(lnan) != 0u);
      if (e_lane == 0u) {{
        const uint32_t gr = m_tile + g;
        const uint64_t ml_off =
            (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
        if (bad) {{
          part_m[ml_off] = mtplx::quiet_nan_f32();
          part_l[ml_off] = mtplx::quiet_nan_f32();
        }} else {{
          part_m[ml_off] = {_NEG_FLT_MAX_LIT};
          part_l[ml_off] = 0.0f;
        }}
      }}
    }}
    return;"""
    else:
        empty_direct_store = (
            f"const mtplx_io_t aval = mtplx_io_t(oval);\n"
            f"      const size_t goff = size_t(q_row) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(col) * size_t(gate_strides[3]);\n"
            f"      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);\n"
            f"      out[(uint64_t(q_row) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u + col] = mtplx_io_t(float(aval) * float(sig));"
            if use_gate
            else f"out[(uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * {d}u + col] = mtplx_io_t(oval);"
        )
        empty_nan_check_direct = f"""
    for (uint32_t idx = tid; idx < gqa * {d}u; idx += {TOK_ATTEND_THREADS}u) {{
      const uint32_t g = idx / {d}u;
      const uint32_t col = idx - g * {d}u;
      const uint32_t qh = kv_head * gqa + g;
      const float qs_check = q_sc[q_sc_base + uint64_t(m_tile + g)];
      const float oval = mtplx::is_nan_f32(qs_check) ? mtplx::quiet_nan_f32() : 0.0f;
      {empty_direct_store}
    }}
    return;"""
        empty_nan_check_split = f"""
    if (tid < gqa) {{
      const uint32_t gr = m_tile + tid;
      const uint64_t ml_off =
          (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
      const float qs_check = q_sc[q_sc_base + uint64_t(gr)];
      if (mtplx::is_nan_f32(qs_check)) {{
        part_m[ml_off] = mtplx::quiet_nan_f32();
        part_l[ml_off] = mtplx::quiet_nan_f32();
      }} else {{
        part_m[ml_off] = {_NEG_FLT_MAX_LIT};
        part_l[ml_off] = 0.0f;
      }}
    }}
    return;"""

    if not split_out:
        empty_epilogue = empty_nan_check_direct
        if use_gate:
            mpp_row_off = (
                f"const uint64_t out_row_off = (uint64_t(q_row) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u;\n"
                f"        const size_t g_row_off = size_t(q_row) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]);"
            )
            mpp_stores = "\n        ".join(
                f"{{ const uint32_t dc = pv_d_base + {c * 32}u + col;\n"
                f"          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o{c}[i] * inv_l) : 0.0f));\n"
                f"          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);\n"
                f"          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }}"
                for c in range(pv_subs)
            )
            fb_row_off = (
                f"const uint64_t out_row_off = (uint64_t(q_row) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u;\n"
                f"    const size_t g_row_off = size_t(q_row) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]);"
            )
            fb_store = (
                f"const uint32_t dc = tid + dp * {TOK_ATTEND_THREADS}u;\n"
                f"      const mtplx_io_t aval = mtplx_io_t(oval);\n"
                f"      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);\n"
                f"      out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig));"
            )
        else:
            mpp_row_off = (
                f"const uint64_t out_row_off = (uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * {d}u;"
            )
            mpp_stores = "\n        ".join(
                f"out[out_row_off + pv_d_base + {c * 32}u + col] = "
                f"mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o{c}[i] * inv_l) : 0.0f));"
                for c in range(pv_subs)
            )
            fb_row_off = (
                f"const uint64_t out_row_off = (uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * {d}u;"
            )
            fb_store = (
                f"out[out_row_off + tid + dp * {TOK_ATTEND_THREADS}u] = mtplx_io_t(oval);"
            )

        mpp_epilogue = f"""
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = uint32_t(coord[1]);
      if (r < gqa) {{
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t qh = kv_head * gqa + r;
        {mpp_row_off}
        const bool r_nan = (tg.row_nan[r] != 0u);
        const float r_l = tg.row_l[r];
        const float inv_l = (r_l > 0.0f) ? (1.0f / r_l) : 0.0f;
        {mpp_stores}
      }}
    }}
  }}"""
        fb_epilogue = f"""
  for (uint32_t ri = 0u; ri < gqa; ++ri) {{
    const uint32_t qh = kv_head * gqa + ri;
    {fb_row_off}
    const bool r_nan = (tg.row_nan[ri] != 0u);
    const float r_l = tg.row_l[ri];
    #pragma unroll
    for (uint32_t dp = 0u; dp < {fb_d_passes}u; ++dp) {{
      const float oval = r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (o_fb[ri * {fb_d_passes}u + dp] / r_l) : 0.0f);
      {fb_store}
    }}
  }}"""
    else:
        empty_epilogue = empty_nan_check_split

        mpp_stores = "\n        ".join(
            f"part_o[p_row_off + pv_d_base + {c * 32}u + col] = ct_o{c}[i];"
            for c in range(pv_subs)
        )
        mpp_epilogue = f"""
  if (tid < gqa) {{
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {{
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    }} else if (tg.row_l[tid] > 0.0f) {{
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    }} else {{
      part_m[ml_off] = {_NEG_FLT_MAX_LIT};
      part_l[ml_off] = 0.0f;
    }}
  }}
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = uint32_t(coord[1]);
      if (r < gqa && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {{
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t gr = m_tile + r;
        const uint64_t p_row_off =
            ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * {d}u;
        {mpp_stores}
      }}
    }}
  }}"""
        fb_epilogue = f"""
  if (tid < gqa) {{
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {{
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    }} else if (tg.row_l[tid] > 0.0f) {{
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    }} else {{
      part_m[ml_off] = {_NEG_FLT_MAX_LIT};
      part_l[ml_off] = 0.0f;
    }}
  }}
  for (uint32_t ri = 0u; ri < gqa; ++ri) {{
    if (tg.row_nan[ri] == 0u && tg.row_l[ri] > 0.0f) {{
      const uint32_t gr = m_tile + ri;
      const uint64_t p_row_off =
          ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * {d}u;
      #pragma unroll
      for (uint32_t dp = 0u; dp < {fb_d_passes}u; ++dp) {{
        part_o[p_row_off + tid + dp * {TOK_ATTEND_THREADS}u] = o_fb[ri * {fb_d_passes}u + dp];
      }}
    }}
  }}"""

    fused_m_decl = "\n  const uint32_t fused_m = params[3];" if split_out else ""
    padded_m_decl = "" if inline_q else "\n  const uint32_t padded_m = params[4];"
    if dyn_kv_len:
        if kv_signed:
            kv_len_expr = "uint32_t(clamp(int64_t(kv_len_in[0]) + int64_t(int32_t(params[14])), int64_t(0), int64_t(t_cap)))"
        else:
            kv_len_expr = "uint32_t(clamp(int64_t(uint64_t(kv_len_in[0])) + int64_t(int32_t(params[14])), int64_t(0), int64_t(t_cap)))"
    else:
        kv_len_expr = "min(params[5], t_cap)"
    kv_len_stmt = f"const uint32_t kv_len = {kv_len_expr};"
    if use_tree:
        if anc_mode == "dyn":
            anc_decl = "\n  const int32_t anchor_pos = int32_t(anc_in[0]);"
        elif anc_mode == "derive":
            anc_decl = "\n  const int32_t anchor_pos = int32_t(kv_len) - int32_t(q_len);"
        else:
            anc_decl = "\n  const int32_t anchor_pos = int32_t(params[10]);"
    else:
        anc_decl = ""
    q_ptr_decl = (
        ""
        if inline_q
        else (
            "const uint64_t q_sc_base = uint64_t(kv_head) * uint64_t(padded_m);\n"
            f"  const device int8_t* q_tile_ptr = q_i8 + (q_sc_base + uint64_t(m_tile)) * {d}u;\n"
        )
    )
    m_tile_decl = "const uint32_t m_tile = q_row * gqa;\n  " if (split_out or not inline_q) else ""
    if strided_sel:
        sel_ptr_decl = (
            "const size_t idx_s1 = size_t(tok_idx_strides[1]);\n"
            "  const size_t ok_s1 = size_t(tok_ok_strides[1]);\n"
            "  auto tok_idx_row = tok_idx + size_t(q_row) * size_t(tok_idx_strides[0]);\n"
            "  auto tok_ok_row = tok_ok + size_t(q_row) * size_t(tok_ok_strides[0]);"
        )
    else:
        sel_ptr_decl = (
            "const uint64_t sel_off = uint64_t(q_row) * uint64_t(k_sel);\n"
            "  auto tok_idx_row = tok_idx + sel_off;\n"
            "  auto tok_ok_row = tok_ok + sel_off;"
        )
    q_stage_field = f"\n    int8_t q_stage[{TOK_BM * d}];" if inline_q else ""
    if inline_q:
        q_init_code = f"""
  {{
    const uint32_t q_sg = simdgroup_index_in_threadgroup;
    const uint32_t q_lane = thread_index_in_simdgroup;
    const uint32_t d0 = q_lane * {q_elems_per_lane}u;
    for (uint32_t qr_h = q_sg; qr_h < {TOK_BM}u; qr_h += 4u) {{
      if (qr_h < gqa) {{
        const uint32_t qh = kv_head * gqa + qr_h;
        const size_t qb = size_t(qh) * size_t(q_in_strides[1]) + size_t(q_row) * size_t(q_in_strides[2]);
        const size_t qds = size_t(q_in_strides[3]);
        float vals[{q_elems_per_lane}];
        float lmax = 0.0f;
        uint32_t lnan = 0u;
        #pragma unroll
        for (uint32_t ch = 0u; ch < {q_chunks}u; ++ch) {{
          const vec<mtplx_io_t, 4> raw =
              mtplx_load_vec_strided<mtplx_io_t, 4>(q_in, qb, d0 + ch * 4u, qds);
          #pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {{
            const float fv = float(raw[i]);
            vals[ch * 4u + i] = fv;
            if (!mtplx::is_finite_f32(fv)) {{
              lnan = 1u;
            }} else {{
              lmax = max(lmax, fabs(fv));
            }}
          }}
        }}
        const float amax = simd_max(lmax);
        const uint32_t any_nan = simd_or(lnan);
        const bool bad = (any_nan != 0u) || !mtplx::is_finite_f32(amax);
        const bool nonzero = (!bad) && (amax > 0.0f);
        const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
        const float inv = nonzero ? (127.0f / amax) : 0.0f;
        const bool use_div = nonzero && !mtplx::is_finite_f32(inv);
        #pragma unroll
        for (uint32_t ch = 0u; ch < {q_chunks}u; ++ch) {{
          vec<int8_t, 4> qvec = vec<int8_t, 4>(int8_t(0));
          if (nonzero) {{
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {{
              const float ev = vals[ch * 4u + i];
              const float scaled = use_div ? (ev / sc) : (ev * inv);
              qvec[i] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
            }}
          }}
          *reinterpret_cast<threadgroup vec<int8_t, 4>*>(&tg.q_stage[qr_h * {d}u + d0 + ch * 4u]) = qvec;
        }}
        if (q_lane == 0u) {{
          tg.q_sc_scaled[qr_h] = bad ? 0.0f : (sc * scale_log2);
          tg.row_nan[qr_h] = bad ? uint8_t(1u) : uint8_t(0u);
        }}
      }} else {{
        #pragma unroll
        for (uint32_t ch = 0u; ch < {q_chunks}u; ++ch) {{
          *reinterpret_cast<threadgroup vec<int8_t, 4>*>(&tg.q_stage[qr_h * {d}u + d0 + ch * 4u]) =
              vec<int8_t, 4>(int8_t(0));
        }}
        if (q_lane == 0u) {{
          tg.q_sc_scaled[qr_h] = 0.0f;
          tg.row_nan[qr_h] = uint8_t(0u);
        }}
      }}
    }}
  }}"""
        tQ_decl = (
            f"auto tQ = tensor<threadgroup int8_t, extents<int, {d}, 8>, tensor_inline>(\n"
            f"      &tg.q_stage[qk_m_base * {d}u],\n"
            f"      extents<int, {d}, 8>());"
        )
        fb_qp_decl = (
            f"const threadgroup vec<int8_t, 4>* qp =\n"
            f"              reinterpret_cast<const threadgroup vec<int8_t, 4>*>(&tg.q_stage[r * {d}u]);"
        )
        init_nan_in_loop = "\n    if (ti == 0u && row_active) { my_nan = uint32_t(tg.row_nan[sm_row]); }"
    else:
        q_init_code = """
  if (row_active) {
    const float qs_raw = q_sc[q_sc_base + uint64_t(m_tile + sm_row)];
    if (mtplx::is_nan_f32(qs_raw)) {
      my_nan = 1u;
    }
    if (sm_sub == 0u) {
      tg.q_sc_scaled[sm_row] = (my_nan == 0u) ? (qs_raw * scale_log2) : 0.0f;
    }
  } else if (sm_sub == 0u) {
    tg.q_sc_scaled[sm_row] = 0.0f;
  }"""
        tQ_decl = (
            f"auto tQ = tensor<device int8_t, extents<int, {d}, 8>, tensor_inline>(\n"
            f"      const_cast<device int8_t*>(q_tile_ptr + uint64_t(qk_m_base) * {d}u),\n"
            f"      extents<int, {d}, 8>());"
        )
        fb_qp_decl = (
            f"const device vec<int8_t, 4>* qp =\n"
            f"              reinterpret_cast<const device vec<int8_t, 4>*>(q_tile_ptr + uint64_t(r) * {d}u);"
        )
        init_nan_in_loop = ""

    if use_tree:
        tree_anc_init = "\n  const uint32_t my_anc = (q_row < q_len) ? ancestors_u32[q_row] : 0u;"
        tok_vis_expr = (
            "const int32_t kp = tg.key_pos[t];\n"
            "      const bool tree_ok = (kp < anchor_pos) || "
            "((uint32_t(kp - anchor_pos) < q_len) && (uint32_t(kp - anchor_pos) < 32u) && "
            "(((my_anc >> uint32_t(kp - anchor_pos)) & 1u) != 0u));\n"
            "      const bool v_ok = row_active && (kp >= 0) && tree_ok;"
        )
    else:
        tree_anc_init = ""
        tok_vis_expr = "const bool v_ok = row_active && (tg.key_pos[t] >= 0);"

    return f"""
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t q_len = params[2];{fused_m_decl}{padded_m_decl}
  const uint32_t t_cap = params[6];
  {kv_len_stmt}
  const uint32_t num_splits = params[7];{anc_decl}
  const float scale_log2 = as_type<float>(params[11]);
  const uint32_t k_sel = params[12];

  const uint32_t q_row = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  if (q_row >= q_len || kv_head >= Hkv || split_idx >= num_splits) {{
    return;
  }}

  const uint32_t tid = thread_position_in_threadgroup.x;
  {m_tile_decl}const uint64_t kv_sc_base = uint64_t(kv_head) * uint64_t(t_cap);
  {q_ptr_decl}auto k_head_ptr = k_i8 + kv_sc_base * {d}u;
  auto v_head_ptr = v_i8 + kv_sc_base * {d}u;
  {sel_ptr_decl}

  uint32_t chunk_tokens = params[8];
  if (chunk_tokens == 0u) {{
    const uint32_t total_kv_tiles = (k_sel > 0u) ? (((k_sel - 1u) >> 5u) + 1u) : 0u;
    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;
    chunk_tokens = dyn_tps << 5u;
  }}
  const uint32_t split_start = split_idx * chunk_tokens;
  const uint32_t eff_end = (kv_len == 0u) ? 0u : min(split_start + chunk_tokens, k_sel);
  const uint32_t num_tiles = (eff_end > split_start) ? ((eff_end - split_start + 31u) >> 5u) : 0u;
  if (num_tiles == 0u) {{
    {empty_epilogue}
  }}

  struct alignas(16) TokAttendTgMem {{{q_stage_field}
    int8_t k_stage[{BK_TOK * d}];
    int8_t v_stage[{BK_TOK * d}];
    union {{
      float scores[{TOK_BM * BK_TOK}];
      half probs_padded[{TOK_BM * 64}];
    }} sp;
    float q_sc_scaled[{TOK_BM}];
    float k_sc[{BK_TOK}];
    float v_sc[{BK_TOK}];
    float row_m[{TOK_BM}];
    float row_l[{TOK_BM}];
    float row_alpha[{TOK_BM}];
    int32_t key_pos[{BK_TOK}];
    uint8_t row_nan[{TOK_BM}];
  }};
  static_assert(sizeof(TokAttendTgMem) == {expected_tg}u, "TokAttendTgMem byte budget drift");
  static_assert(sizeof(TokAttendTgMem) <= {MAX_TG_BYTES}u, "TokAttendTgMem exceeded 28 KiB ceiling");
  threadgroup TokAttendTgMem tg;

  const uint32_t sm_row = tid >> 3u;
  const uint32_t sm_sub = tid & 7u;
  const bool row_active = (sm_row < gqa);{tree_anc_init}

  float my_m = {_NEG_FLT_MAX_LIT};
  float my_l = 0.0f;
  uint32_t my_nan = 0u;{q_init_code}

  const uint32_t ld_tok0 = tid >> {tok_shift}u;
  const uint32_t ld_col16 = (tid & {col_mask}u) << 4u;

#if MTPLX_HAS_METAL4_MPP
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t qk_sg_m = sg >> 1u;
  const uint32_t qk_sg_n = sg & 1u;
  const uint32_t qk_m_base = qk_sg_m * 8u;
  const uint32_t qk_n_base = qk_sg_n * 16u;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      8, 16, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
  {tQ_decl}
  auto tK = tensor<threadgroup int8_t, extents<int, {d}, 16>, tensor_inline>(
      &tg.k_stage[qk_n_base * {d}u],
      extents<int, {d}, 16>());
  auto sQ_proto = tQ.slice<32, 8>(0, 0);
  auto sK_proto = tK.slice<32, 16>(0, 0);
  auto ct_qk = mm_qk.get_destination_cooperative_tensor<
      decltype(sQ_proto), decltype(sK_proto), int32_t>();

  const uint32_t pv_d_base = sg * {pv_sg_d}u;
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, false, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
  auto tP_full = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(
      &tg.sp.probs_padded[0],
      extents<int, 64, 16>());
  auto tP = tP_full.slice<32, 16>(0, 0);
  auto tV_full = tensor<threadgroup int8_t, extents<int, {d}, 32>, tensor_inline>(
      &tg.v_stage[0],
      extents<int, {d}, 32>());
{sv_decls}
{ct_decls}
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
    if (ct_o0.is_valid_element(i)) {{
      {ct_zeros}
    }}
  }}
#else
  float o_fb[{TOK_BM * fb_d_passes}];
  #pragma unroll
  for (uint32_t i = 0u; i < {TOK_BM * fb_d_passes}u; ++i) {{
    o_fb[i] = 0.0f;
  }}
#endif

  // Prologue load: tile 0 keys + k_sc into tg.k_stage.
  {{
    {_emit_load_regs('k0_reg', 'k_head_ptr', 'split_start')}
    {_emit_store_regs('k0_reg', 'tg.k_stage')}
    if (tid < {BK_TOK}u) {{
      const uint32_t c0 = split_start + tid;
      const int32_t ph0 = {_phys_expr('c0')};
      tg.k_sc[tid] = (ph0 >= 0) ? k_sc[kv_sc_base + uint64_t(ph0)] : 0.0f;
    }}
  }}

  for (uint32_t ti = 0u; ti < num_tiles; ++ti) {{
    const uint32_t t0 = split_start + (ti << 5u);

    // Barrier 1 of 3: publish K[ti] & k_sc[ti] (and wait for PV[ti-1] reads).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: prefetch V[ti] into registers while computing QK[ti].
    {_emit_load_regs('v_reg', 'v_head_ptr', 't0')}
    int32_t ph_cur = -1;
    float vs_cur = 0.0f;
    if (tid < {BK_TOK}u) {{
      const uint32_t cc = t0 + tid;
      ph_cur = {_phys_expr('cc')};
      vs_cur = (ph_cur >= 0) ? v_sc[kv_sc_base + uint64_t(ph_cur)] : 0.0f;
    }}

#if MTPLX_HAS_METAL4_MPP
    if (qk_m_base < gqa) {{
      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
        if (ct_qk.is_valid_element(i)) {{
          ct_qk[i] = 0;
        }}
      }}
      #pragma unroll
      for (int d0 = 0; d0 < {d}; d0 += 32) {{
        auto sQ = tQ.slice<32, 8>(d0, 0);
        auto sK = tK.slice<32, 16>(d0, 0);
        mm_qk.run(sQ, sK, ct_qk);
      }}
      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
        if (ct_qk.is_valid_element(i)) {{
          const auto coord = ct_qk.get_multidimensional_index(i);
          const uint32_t r = qk_m_base + uint32_t(coord[1]);
          const uint32_t t = qk_n_base + uint32_t(coord[0]);
          const float ks = tg.k_sc[t];
          tg.sp.scores[r * {BK_TOK}u + t] = mtplx::is_nan_f32(ks)
              ? mtplx::quiet_nan_f32()
              : (float(ct_qk[i]) * (tg.q_sc_scaled[r] * ks));
        }}
      }}
    }}
#else
    for (uint32_t idx = tid; idx < {TOK_BM * BK_TOK}u; idx += {TOK_ATTEND_THREADS}u) {{
      const uint32_t r = idx >> 5u;
      const uint32_t t = idx & 31u;
      if (r < gqa) {{
        const float ks = tg.k_sc[t];
        if (mtplx::is_nan_f32(ks)) {{
          tg.sp.scores[idx] = mtplx::quiet_nan_f32();
        }} else {{
          {fb_qp_decl}
          const threadgroup vec<int8_t, 4>* kp =
              reinterpret_cast<const threadgroup vec<int8_t, 4>*>(&tg.k_stage[t * {d}u]);
          int32_t acc_i32 = 0;
          for (uint32_t dd = 0u; dd < {d // 4}u; ++dd) {{
            const vec<int8_t, 4> qv = qp[dd];
            const vec<int8_t, 4> kv = kp[dd];
            acc_i32 += int32_t(qv.x) * int32_t(kv.x)
                     + int32_t(qv.y) * int32_t(kv.y)
                     + int32_t(qv.z) * int32_t(kv.z)
                     + int32_t(qv.w) * int32_t(kv.w);
          }}
          tg.sp.scores[idx] = float(acc_i32) * (tg.q_sc_scaled[r] * ks);
        }}
      }} else {{
        tg.sp.scores[idx] = 0.0f;
      }}
    }}
#endif

    {_emit_store_regs('v_reg', 'tg.v_stage')}
    if (tid < {BK_TOK}u) {{
      tg.v_sc[tid] = vs_cur;
      tg.key_pos[tid] = ph_cur;
    }}

    // Barrier 2 of 3: publish scores[ti], V[ti], v_sc[ti], key_pos[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 1:1 online base-2 softmax with lazy rescale + V-scale fusion.
    float sv[4];
    float vsv[4];
    bool vis[4];
    float tmax = {_NEG_FLT_MAX_LIT};
    float tvmax = 0.0f;
    uint32_t tile_vis = 0u;{init_nan_in_loop}
    uint32_t tile_nan = my_nan;
    const uint32_t sm_t_base = sm_sub * 4u;

    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {{
      const uint32_t t = sm_t_base + e;
      {tok_vis_expr}
      vis[e] = v_ok;
      const float s_val = row_active ? tg.sp.scores[sm_row * {BK_TOK}u + t] : 0.0f;
      const float vs_val = row_active ? tg.v_sc[t] : 0.0f;
      sv[e] = s_val;
      vsv[e] = vs_val;
      if (v_ok) {{
        tile_vis = 1u;
        if (mtplx::is_nan_f32(s_val) || mtplx::is_nan_f32(vs_val)) {{
          tile_nan = 1u;
        }} else {{
          tmax = max(tmax, s_val);
          tvmax = max(tvmax, fabs(vs_val));
        }}
      }}
    }}

    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(4)));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(4));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(4));

    float alpha = 1.0f;
    float pv_out[4];
    if (tile_nan != 0u) {{
      my_nan = 1u;
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {{
        pv_out[e] = 0.0f;
      }}
    }} else if (tile_vis != 0u) {{
      if (my_l == 0.0f) {{
        my_m = tmax;
        alpha = 1.0f;
      }} else {{
        const float delta = tmax - my_m;
        const bool pv_risk = (delta > 0.0f) && (tvmax > 64.0f) &&
            (fast::exp2(min(delta, 30.0f)) * tvmax > 16384.0f);
        if ((delta > {LAZY_RESCALE_LOG2_DELTA}f) || pv_risk) {{
          const float m_diff = my_m - tmax;
          alpha = (m_diff > -126.0f) ? fast::exp2(m_diff) : 0.0f;
          my_m = tmax;
        }}
      }}
      float tsum = 0.0f;
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {{
        const float diff = sv[e] - my_m;
        const float p = (vis[e] && (diff > -126.0f)) ? fast::exp2(diff) : 0.0f;
        tsum += p;
        pv_out[e] = (p != 0.0f) ? (p * vsv[e]) : 0.0f;
      }}
      tsum += simd_shuffle_xor(tsum, ushort(1));
      tsum += simd_shuffle_xor(tsum, ushort(2));
      tsum += simd_shuffle_xor(tsum, ushort(4));
      my_l = fma(alpha, my_l, tsum);
    }} else {{
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {{
        pv_out[e] = 0.0f;
      }}
    }}

    // Disjoint 128 B row slots allow safe intra-simdgroup scores -> probs reuse.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {{
      tg.sp.probs_padded[sm_row * 64u + sm_t_base + e] = half(pv_out[e]);
    }}
    if (sm_sub == 0u) {{
      tg.row_alpha[sm_row] = alpha;
    }}

    // Barrier 3 of 3: publish probs[ti] & row_alpha[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: prefetch K[ti+1] into registers while accumulating PV[ti].
    const bool has_next = (ti + 1u) < num_tiles;
    const uint32_t t_next = t0 + {BK_TOK}u;
    uint4 kn_reg[{load_passes}];
    float ks_next = 0.0f;
    if (has_next) {{
      {_emit_load_regs('kn_tmp', 'k_head_ptr', 't_next')}
      #pragma unroll
      for (uint32_t p = 0u; p < {load_passes}u; ++p) {{
        kn_reg[p] = kn_tmp[p];
      }}
      if (tid < {BK_TOK}u) {{
        const uint32_t cn = t_next + tid;
        const int32_t phn = {_phys_expr('cn')};
        ks_next = (phn >= 0) ? k_sc[kv_sc_base + uint64_t(phn)] : 0.0f;
      }}
    }}

#if MTPLX_HAS_METAL4_MPP
    bool any_rescale = false;
    #pragma unroll
    for (uint32_t rr = 0u; rr < {TOK_BM}u; ++rr) {{
      if (tg.row_alpha[rr] != 1.0f) {{
        any_rescale = true;
      }}
    }}
    if (any_rescale) {{
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
        if (ct_o0.is_valid_element(i)) {{
          const auto coord = ct_o0.get_multidimensional_index(i);
          const float a = tg.row_alpha[uint32_t(coord[1])];
          {ct_scales}
        }}
      }}
    }}
    {ct_runs}
#else
    for (uint32_t ri = 0u; ri < gqa; ++ri) {{
      const float a = tg.row_alpha[ri];
      const threadgroup half* pr = &tg.sp.probs_padded[ri * 64u];
      #pragma unroll
      for (uint32_t dp = 0u; dp < {fb_d_passes}u; ++dp) {{
        float acc_v = (a != 1.0f) ? (o_fb[ri * {fb_d_passes}u + dp] * a) : o_fb[ri * {fb_d_passes}u + dp];
        const uint32_t col = tid + dp * {TOK_ATTEND_THREADS}u;
        for (uint32_t t = 0u; t < {BK_TOK}u; ++t) {{
          acc_v = fma(float(pr[t]), float(tg.v_stage[t * {d}u + col]), acc_v);
        }}
        o_fb[ri * {fb_d_passes}u + dp] = acc_v;
      }}
    }}
#endif

    if (has_next) {{
      {_emit_store_regs('kn_reg', 'tg.k_stage')}
      if (tid < {BK_TOK}u) {{
        tg.k_sc[tid] = ks_next;
      }}
    }}
  }}

  if (sm_sub == 0u) {{
    tg.row_m[sm_row] = my_m;
    tg.row_l[sm_row] = my_l;
    tg.row_nan[sm_row] = uint8_t(my_nan);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
  {mpp_epilogue}
#else
  {fb_epilogue}
#endif
"""


def _build_combine_source(head_dim: int, *, use_gate: bool = False) -> str:
    d = int(head_dim)
    tg_bytes = combine_tg_bytes()
    q_len_decl = "" if use_gate else "\n  const uint32_t q_len = params[2];"
    if use_gate:
        store_stmt = f"""const mtplx_io_t aval = mtplx_io_t(out_val);
  const size_t goff = size_t(qr) * size_t(gate_strides[1])
      + size_t(qh) * size_t(gate_strides[2])
      + size_t(d) * size_t(gate_strides[3]);
  const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);
  out[(uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * {d}u + uint64_t(d)] =
      mtplx_io_t(float(aval) * float(sig));"""
    else:
        store_stmt = (
            f"out[(uint64_t(qh) * uint64_t(q_len) + uint64_t(qr)) * {d}u + uint64_t(d)] = mtplx_io_t(out_val);"
        )
    return f"""
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];{q_len_decl}
  const uint32_t fused_m = params[3];
  const uint32_t num_splits = params[4];

  const uint32_t r = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t d = thread_position_in_threadgroup.x;
  if (r >= fused_m || kv_head >= Hkv || d >= {d}u) {{
    return;
  }}

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint64_t row_flat = uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(r);
  const uint64_t ml_base = row_flat * uint64_t(num_splits);

  struct alignas(16) CombineTg {{
    float w[{MAX_SPLITS}];
    float m2[2];
    float l2[2];
    uint32_t nan2[2];
    uint32_t any2[2];
  }};
  static_assert(sizeof(CombineTg) == {tg_bytes}u, "CombineTg size mismatch");
  threadgroup CombineTg tg;

  if (sg < 2u) {{
    const bool active_s = (d < num_splits);
    const float ms = active_s ? part_m[ml_base + uint64_t(d)] : {_NEG_FLT_MAX_LIT};
    const float ls = active_s ? part_l[ml_base + uint64_t(d)] : 0.0f;
    const uint32_t snan = (active_s && (mtplx::is_nan_f32(ms) || mtplx::is_nan_f32(ls))) ? 1u : 0u;
    const bool has_data = active_s && (snan == 0u) && (ls > 0.0f);

    const float sg_m = simd_max(has_data ? ms : {_NEG_FLT_MAX_LIT});
    const uint32_t sg_nan = simd_or(snan);
    const uint32_t sg_any = simd_or(has_data ? 1u : 0u);
    if (lane == 0u) {{
      tg.m2[sg] = sg_m;
      tg.nan2[sg] = sg_nan;
      tg.any2[sg] = sg_any;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t any_nan = tg.nan2[0] | tg.nan2[1];
  const uint32_t any_data = tg.any2[0] | tg.any2[1];
  const float gmax = (tg.any2[0] != 0u && tg.any2[1] != 0u)
      ? max(tg.m2[0], tg.m2[1])
      : ((tg.any2[0] != 0u) ? tg.m2[0] : tg.m2[1]);

  if (sg < 2u) {{
    const bool active_s = (d < num_splits);
    float ws = 0.0f;
    float wl = 0.0f;
    if (active_s && any_nan == 0u && any_data != 0u) {{
      const float ms = part_m[ml_base + uint64_t(d)];
      const float ls = part_l[ml_base + uint64_t(d)];
      if (ls > 0.0f) {{
        const float diff = ms - gmax;
        ws = (diff > -126.0f) ? fast::exp2(diff) : 0.0f;
        wl = ws * ls;
      }}
    }}
    if (active_s) {{
      tg.w[d] = ws;
    }}
    const float sg_l = simd_sum(wl);
    if (lane == 0u) {{
      tg.l2[sg] = sg_l;
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float out_val = 0.0f;
  if (any_nan != 0u) {{
    out_val = mtplx::quiet_nan_f32();
  }} else if (any_data != 0u) {{
    const float total_l = tg.l2[0] + tg.l2[1];
    if (total_l > 0.0f) {{
      float acc = 0.0f;
      const uint64_t po_base = ml_base * {d}u + uint64_t(d);
      for (uint32_t s = 0u; s < num_splits; ++s) {{
        const float w = tg.w[s];
        if (w != 0.0f) {{
          acc = fma(w, part_o[po_base + uint64_t(s) * {d}u], acc);
        }}
      }}
      out_val = acc / total_l;
    }}
  }}

  const uint32_t qr = r / gqa;
  const uint32_t g = r - qr * gqa;
  const uint32_t qh = kv_head * gqa + g;
  {store_stmt}
"""


def _attend_header(
    dtype: mx.Dtype,
    *,
    use_mpp: bool,
    use_sparse: bool,
    nontemporal_kv: bool = False,
) -> str:
    nt_def = f"\n#define MTPLX_KV_I8_NT {1 if nontemporal_kv else 0}\n"
    hdr = _v3_preamble(use_mpp=use_mpp, dtype=dtype) + nt_def + _STRIDED_AND_NT_HDR
    if use_sparse:
        hdr += _ATTEND_HELPERS_HDR
    return hdr


def _tok_attend_header(
    dtype: mx.Dtype,
    *,
    use_mpp: bool,
    nontemporal_kv: bool = False,
) -> str:
    nt_def = f"\n#define MTPLX_KV_I8_NT {1 if nontemporal_kv else 0}\n"
    return (
        _v3_preamble(use_mpp=use_mpp, dtype=dtype)
        + nt_def
        + _STRIDED_AND_NT_HDR
        + _TOK_ATTEND_HELPERS_HDR
    )


def _tok_attend_io_params(
    dtype: mx.Dtype,
    *,
    split_out: bool,
    inline_q: bool = False,
    use_tree: bool = False,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    io_t = _metal_type_name(dtype)
    inputs: list[tuple[str, str]] = (
        [("q_in", io_t)] if inline_q else [("q_i8", "int8_t"), ("q_sc", "float")]
    )
    inputs.extend(
        [
            ("k_i8", "int8_t"),
            ("k_sc", "float"),
            ("v_i8", "int8_t"),
            ("v_sc", "float"),
            ("params", "uint32_t"),
            ("tok_idx", "int32_t"),
            ("tok_ok", "bool"),
        ]
    )
    if use_tree:
        inputs.append(("ancestors_u32", "uint32_t"))
    if dyn_kv_len:
        inputs.append(("kv_len_in", "int32_t" if kv_signed else "uint32_t"))
    if use_tree and anc_mode == "dyn":
        inputs.append(("anc_in", "uint32_t"))
    if use_gate and not split_out:
        inputs.append(("gate", io_t))
    if split_out:
        outputs: tuple[tuple[str, str], ...] = (
            ("part_o", "float"),
            ("part_m", "float"),
            ("part_l", "float"),
        )
    else:
        outputs = (("out", io_t),)
    return tuple(inputs), outputs


def _attend_io_params(
    dtype: mx.Dtype,
    *,
    use_sparse: bool,
    use_tree: bool,
    split_out: bool,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    io_t = _metal_type_name(dtype)
    inputs: list[tuple[str, str]] = [
        ("q_i8", "int8_t"),
        ("q_sc", "float"),
        ("k_i8", "int8_t"),
        ("k_sc", "float"),
        ("v_i8", "int8_t"),
        ("v_sc", "float"),
        ("params", "uint32_t"),
    ]
    if use_sparse:
        inputs.append(("block_ids", "int32_t"))
    if use_tree:
        inputs.append(("ancestors_u32", "uint32_t"))
    if dyn_kv_len:
        inputs.append(("kv_len_in", "int32_t" if kv_signed else "uint32_t"))
    if anc_mode == "dyn":
        inputs.append(("anc_in", "uint32_t"))
    if use_gate and not split_out:
        inputs.append(("gate", io_t))

    if split_out:
        outputs: list[tuple[str, str]] = [
            ("part_o", "float"),
            ("part_m", "float"),
            ("part_l", "float"),
        ]
    else:
        outputs = [("out", io_t)]
    return tuple(inputs), tuple(outputs)


def kernel_specs_for_offline_compile(
    *,
    use_mpp: bool = True,
    dtypes: tuple[mx.Dtype, ...] = SUPPORTED_ATTEND_DTYPES,
    head_dims: tuple[int, ...] = SUPPORTED_HEAD_DIMS,
) -> list[OfflineKernelSpec]:
    """Return exact Metal shader specs for offline ``xcrun metal`` compilation."""
    specs: list[OfflineKernelSpec] = []
    quant_dtypes = tuple(dict.fromkeys((*dtypes, mx.float32)))
    for d in head_dims:
        for dt in quant_dtypes:
            mt = _metal_type_name(dt)
            tag = _dtype_tag(dt)
            hdr = _quant_header(dt)
            specs.append(
                OfflineKernelSpec(
                    name=f"mtplx_quant_kv_sym_i8_{tag}_d{d}",
                    header=hdr,
                    input_params=(("k_in", mt), ("v_in", mt), ("params", "uint32_t")),
                    output_params=(
                        ("k_i8", "int8_t"),
                        ("k_sc", "float"),
                        ("v_i8", "int8_t"),
                        ("v_sc", "float"),
                    ),
                    source=_build_quant_kv_source(d),
                    threads=QUANT_THREADS,
                    tg_bytes=quant_kv_tg_bytes(),
                    use_mpp=False,
                )
            )
            specs.append(
                OfflineKernelSpec(
                    name=f"mtplx_quant_q_sym_i8_{tag}_d{d}",
                    header=hdr,
                    input_params=(("q_in", mt), ("params", "uint32_t")),
                    output_params=(("q_i8", "int8_t"), ("q_sc", "float")),
                    source=_build_quant_q_source(d),
                    threads=QUANT_THREADS,
                    tg_bytes=quant_q_tg_bytes(),
                    use_mpp=False,
                )
            )

        for dt in dtypes:
            mt = _metal_type_name(dt)
            tag = _dtype_tag(dt)
            specs.append(
                OfflineKernelSpec(
                    name=f"mtplx_kv_i8_nax_combine_{tag}_d{d}",
                    header=_v3_preamble(use_mpp=False, dtype=dt),
                    input_params=(
                        ("part_o", "float"),
                        ("part_m", "float"),
                        ("part_l", "float"),
                        ("params", "uint32_t"),
                    ),
                    output_params=(("out", mt),),
                    source=_build_combine_source(d),
                    threads=d,
                    tg_bytes=combine_tg_bytes(),
                    use_mpp=False,
                )
            )
            for bm in (32, 64):
                for use_sparse in (False, True):
                    for use_tree in (False, True):
                        for split_out in (False, True):
                            in_p, out_p = _attend_io_params(
                                dt,
                                use_sparse=use_sparse,
                                use_tree=use_tree,
                                split_out=split_out,
                            )
                            mtag = "mpp" if use_mpp else "simd"
                            stag = "sp" if use_sparse else "dn"
                            ttag = "tr" if use_tree else "ca"
                            otag = "sk" if split_out else "dr"
                            specs.append(
                                OfflineKernelSpec(
                                    name=f"mtplx_kv_i8_nax_attend_{tag}_d{d}_bm{bm}_{stag}_{ttag}_{otag}_{mtag}",
                                    header=_attend_header(dt, use_mpp=use_mpp, use_sparse=use_sparse),
                                    input_params=in_p,
                                    output_params=out_p,
                                    source=_build_attend_source(
                                        head_dim=d,
                                        bm=bm,
                                        use_sparse=use_sparse,
                                        use_tree=use_tree,
                                        split_out=split_out,
                                    ),
                                    threads=ATTEND_THREADS,
                                    tg_bytes=attend_tg_bytes(bm, d),
                                    use_mpp=use_mpp,
                                )
                            )
            for split_out in (False, True):
                in_p, out_p = _tok_attend_io_params(dt, split_out=split_out)
                mtag = "mpp" if use_mpp else "simd"
                otag = "sk" if split_out else "dr"
                specs.append(
                    OfflineKernelSpec(
                        name=f"mtplx_kv_i8_nax_tok_attend_{tag}_d{d}_{otag}_{mtag}",
                        header=_tok_attend_header(dt, use_mpp=use_mpp),
                        input_params=in_p,
                        output_params=out_p,
                        source=_build_tok_attend_source(
                            head_dim=d,
                            split_out=split_out,
                        ),
                        threads=TOK_ATTEND_THREADS,
                        tg_bytes=tok_attend_tg_bytes(d),
                        use_mpp=use_mpp,
                    )
                )
    return specs


# ---------------------------------------------------------------------------
# Cached MLX Metal Kernel Factories
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _quant_kv_kernel(dtype: mx.Dtype, head_dim: int):
    tag = _dtype_tag(dtype)
    return mx.fast.metal_kernel(
        name=f"mtplx_quant_kv_sym_i8_{tag}_d{head_dim}_st",
        input_names=["k_in", "v_in", "params"],
        output_names=["k_i8", "k_sc", "v_i8", "v_sc"],
        header=_quant_header(dtype, include_strided=True),
        source=_build_quant_kv_source(head_dim, strided=True),
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=16)
def _quant_q_kernel(dtype: mx.Dtype, head_dim: int):
    tag = _dtype_tag(dtype)
    return mx.fast.metal_kernel(
        name=f"mtplx_quant_q_sym_i8_{tag}_d{head_dim}",
        input_names=["q_in", "params"],
        output_names=["q_i8", "q_sc"],
        header=_quant_header(dtype),
        source=_build_quant_q_source(head_dim),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _combine_kernel(dtype: mx.Dtype, head_dim: int, use_gate: bool = False):
    tag = _dtype_tag(dtype)
    gtag = "_gt" if use_gate else ""
    inputs = ["part_o", "part_m", "part_l", "params"]
    if use_gate:
        inputs.append("gate")
    hdr = _v3_preamble(use_mpp=False, dtype=dtype) + (
        _STRIDED_AND_NT_HDR if use_gate else ""
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_kv_i8_nax_combine_{tag}_d{head_dim}{gtag}",
        input_names=inputs,
        output_names=["out"],
        header=hdr,
        source=_build_combine_source(head_dim, use_gate=use_gate),
        ensure_row_contiguous=not use_gate,
    )


@lru_cache(maxsize=256)
def _attend_kernel(
    dtype: mx.Dtype,
    head_dim: int,
    bm: int,
    use_sparse: bool,
    use_tree: bool,
    split_out: bool,
    use_mpp: bool,
    nontemporal_kv: bool = False,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
):
    in_p, out_p = _attend_io_params(
        dtype,
        use_sparse=use_sparse,
        use_tree=use_tree,
        split_out=split_out,
        dyn_kv_len=dyn_kv_len,
        kv_signed=kv_signed,
        anc_mode=anc_mode,
        use_gate=use_gate,
    )
    tag = _dtype_tag(dtype)
    mtag = "mpp" if use_mpp else "simd"
    stag = "sp" if use_sparse else "dn"
    ttag = "tr" if use_tree else "ca"
    otag = "sk" if split_out else "dr"
    ext = ""
    if nontemporal_kv:
        ext += "_nt"
    if dyn_kv_len:
        ext += "_dki" if kv_signed else "_dku"
    if anc_mode != "static":
        ext += f"_a{anc_mode[0]}"
    if use_gate and not split_out:
        ext += "_gt"
    return mx.fast.metal_kernel(
        name=f"mtplx_kv_i8_nax_attend_{tag}_d{head_dim}_bm{bm}_{stag}_{ttag}_{otag}_{mtag}{ext}",
        input_names=[name for name, _ in in_p],
        output_names=[name for name, _ in out_p],
        header=_attend_header(
            dtype,
            use_mpp=use_mpp,
            use_sparse=use_sparse,
            nontemporal_kv=nontemporal_kv,
        ),
        source=_build_attend_source(
            head_dim=head_dim,
            bm=bm,
            use_sparse=use_sparse,
            use_tree=use_tree,
            split_out=split_out,
            dyn_kv_len=dyn_kv_len,
            kv_signed=kv_signed,
            anc_mode=anc_mode,
            use_gate=use_gate,
        ),
        ensure_row_contiguous=not (use_gate and not split_out),
    )


@lru_cache(maxsize=256)
def _tok_attend_kernel(
    dtype: mx.Dtype,
    head_dim: int,
    split_out: bool,
    use_mpp: bool,
    nontemporal_kv: bool = False,
    inline_q: bool = False,
    strided_sel: bool = False,
    use_tree: bool = False,
    dyn_kv_len: bool = False,
    kv_signed: bool = True,
    anc_mode: str = "static",
    use_gate: bool = False,
):
    in_p, out_p = _tok_attend_io_params(
        dtype,
        split_out=split_out,
        inline_q=inline_q,
        use_tree=use_tree,
        dyn_kv_len=dyn_kv_len,
        kv_signed=kv_signed,
        anc_mode=anc_mode,
        use_gate=use_gate,
    )
    tag = _dtype_tag(dtype)
    mtag = "mpp" if use_mpp else "simd"
    otag = "sk" if split_out else "dr"
    ext = ""
    if nontemporal_kv:
        ext += "_nt"
    if inline_q:
        ext += "_iq"
    if strided_sel:
        ext += "_ss"
    if use_tree:
        ext += "_tr"
    if dyn_kv_len:
        ext += "_dki" if kv_signed else "_dku"
    if use_tree and anc_mode != "static":
        ext += f"_a{anc_mode[0]}"
    if use_gate and not split_out:
        ext += "_gt"
    return mx.fast.metal_kernel(
        name=f"mtplx_kv_i8_nax_tok_attend_{tag}_d{head_dim}_{otag}_{mtag}{ext}",
        input_names=[name for name, _ in in_p],
        output_names=[name for name, _ in out_p],
        header=_tok_attend_header(
            dtype,
            use_mpp=use_mpp,
            nontemporal_kv=nontemporal_kv,
        ),
        source=_build_tok_attend_source(
            head_dim=head_dim,
            split_out=split_out,
            inline_q=inline_q,
            strided_sel=strided_sel,
            use_tree=use_tree,
            dyn_kv_len=dyn_kv_len,
            kv_signed=kv_signed,
            anc_mode=anc_mode,
            use_gate=use_gate,
        ),
        ensure_row_contiguous=not (inline_q or strided_sel or (use_gate and not split_out)),
    )


# ---------------------------------------------------------------------------
# Public Runtime API
# ---------------------------------------------------------------------------


def quantize_kv_sym_int8(
    k: mx.array,
    v: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize ``K, V: [1, Hkv, T, D]`` to symmetric INT8 in a single Metal launch.

    Works identically for full KV tensors and incremental append slices
    ``[1, Hkv, S, D]``.

    Returns:
        ``(k_i8, k_sc, v_i8, v_sc)`` with shapes ``[Hkv, T, D] int8`` and
        ``[Hkv, T] float32``.
    """
    if not (isinstance(k, mx.array) and isinstance(v, mx.array)):
        raise TypeError("k and v must be mx.array instances")
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"k and v must be 4D [1, Hkv, T, D], got {k.shape} and {v.shape}")
    if tuple(int(x) for x in k.shape) != tuple(int(x) for x in v.shape):
        raise ValueError(f"k shape {k.shape} != v shape {v.shape}")
    if k.dtype not in SUPPORTED_QUANT_DTYPES or v.dtype != k.dtype:
        raise ValueError(
            f"k and v must share a dtype in {SUPPORTED_QUANT_DTYPES}, got {k.dtype} and {v.dtype}"
        )
    b, hkv, t_len, d = (int(x) for x in k.shape)
    if b != 1:
        raise ValueError(f"batch size must be 1, got {b}")
    if hkv < 1:
        raise ValueError(f"hkv must be >= 1, got {hkv}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if t_len == 0:
        return (
            mx.zeros((hkv, 0, d), dtype=mx.int8),
            mx.zeros((hkv, 0), dtype=mx.float32),
            mx.zeros((hkv, 0, d), dtype=mx.int8),
            mx.zeros((hkv, 0), dtype=mx.float32),
        )

    _require_metal_gpu("quantize_kv_sym_int8")
    params = mx.array([hkv, t_len], dtype=mx.uint32)
    kern = _quant_kv_kernel(k.dtype, d)
    k_i8, k_sc, v_i8, v_sc = kern(
        inputs=[k, v, params],
        grid=(t_len * QUANT_THREADS, hkv, 1),
        threadgroup=(QUANT_THREADS, 1, 1),
        output_shapes=[(hkv, t_len, d), (hkv, t_len), (hkv, t_len, d), (hkv, t_len)],
        output_dtypes=[mx.int8, mx.float32, mx.int8, mx.float32],
    )
    _bump("quant_kv_calls")
    return k_i8, k_sc, v_i8, v_sc


def append_kv_sym_int8(
    k_new: mx.array,
    v_new: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
    offset: int | mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize incremental ``[1, Hkv, S, D]`` K/V slice and write at ``offset``.

    Supports two modes:
      - Python ``int`` ``offset``: validates bounds on the host and writes in
        place via slice assignment (zero whole-buffer reallocation on eager
        calls).
      - Scalar ``()`` or 1-element ``(1,)`` ``int32``/``uint32`` ``mx.array``
        ``offset``: pure functional ``mx.slice_update(..., axes=(1,))`` with
        zero ``.item()`` / host sync so ``mx.compile`` + ``ReplaySite`` donate
        the four fixed-bank leaf buffers in place (no whole-buffer copies when
        the bank owns the sole reference and uses page-aligned capacities).
    """
    if not all(isinstance(x, mx.array) for x in (k_new, v_new, k_i8, k_sc, v_i8, v_sc)):
        raise TypeError("k_new, v_new, and cache tensors must be mx.array instances")
    if k_new.ndim != 4 or v_new.ndim != 4:
        raise ValueError(f"k_new and v_new must be 4D [1, Hkv, S, D], got {k_new.shape} and {v_new.shape}")
    if tuple(int(x) for x in k_new.shape) != tuple(int(x) for x in v_new.shape):
        raise ValueError(f"k_new shape {k_new.shape} != v_new shape {v_new.shape}")
    if k_new.dtype not in SUPPORTED_QUANT_DTYPES or v_new.dtype != k_new.dtype:
        raise ValueError(
            f"k_new and v_new must share a dtype in {SUPPORTED_QUANT_DTYPES}, "
            f"got {k_new.dtype} and {v_new.dtype}"
        )
    if k_i8.ndim != 3 or v_i8.ndim != 3 or k_sc.ndim != 2 or v_sc.ndim != 2:
        raise ValueError("cache tensors must have shapes [Hkv, T_cap, D] and [Hkv, T_cap]")
    if k_i8.dtype != mx.int8 or v_i8.dtype != mx.int8:
        raise ValueError(f"k_i8 and v_i8 must be int8, got {k_i8.dtype} and {v_i8.dtype}")
    if k_sc.dtype != mx.float32 or v_sc.dtype != mx.float32:
        raise ValueError(f"k_sc and v_sc must be float32, got {k_sc.dtype} and {v_sc.dtype}")
    b, hkv, s_len, d = (int(x) for x in k_new.shape)
    c_hkv, t_cap, c_d = (int(x) for x in k_i8.shape)
    if b != 1 or hkv != c_hkv or d != c_d:
        raise ValueError(f"slice shape {k_new.shape} incompatible with cache shape {k_i8.shape}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if tuple(int(x) for x in v_i8.shape) != (c_hkv, t_cap, c_d):
        raise ValueError(f"v_i8 shape {v_i8.shape} != k_i8 shape {k_i8.shape}")
    if tuple(int(x) for x in k_sc.shape) != (c_hkv, t_cap) or tuple(int(x) for x in v_sc.shape) != (c_hkv, t_cap):
        raise ValueError(f"scale shapes {k_sc.shape}/{v_sc.shape} != ({c_hkv}, {t_cap})")

    if isinstance(offset, mx.array):
        start = _validate_scalar_index_array(offset, "offset")
        if s_len > t_cap:
            raise ValueError(
                f"append length ({s_len}) exceeds cache capacity ({t_cap})"
            )
        if s_len == 0:
            return k_i8, k_sc, v_i8, v_sc
        kn_i8, kn_sc, vn_i8, vn_sc = quantize_kv_sym_int8(k_new, v_new)
        k_i8 = mx.slice_update(k_i8, kn_i8, start, axes=(1,))
        k_sc = mx.slice_update(k_sc, kn_sc, start, axes=(1,))
        v_i8 = mx.slice_update(v_i8, vn_i8, start, axes=(1,))
        v_sc = mx.slice_update(v_sc, vn_sc, start, axes=(1,))
        return k_i8, k_sc, v_i8, v_sc

    off = _check_not_bool_int(offset, "offset")
    if off < 0 or off + s_len > t_cap:
        raise ValueError(f"append range [{off}, {off + s_len}) out of bounds for capacity {t_cap}")
    if s_len == 0:
        return k_i8, k_sc, v_i8, v_sc

    kn_i8, kn_sc, vn_i8, vn_sc = quantize_kv_sym_int8(k_new, v_new)
    end = off + s_len
    k_i8[:, off:end, :] = kn_i8
    k_sc[:, off:end] = kn_sc
    v_i8[:, off:end, :] = vn_i8
    v_sc[:, off:end] = vn_sc
    return k_i8, k_sc, v_i8, v_sc


def quantize_q_sym_int8(
    q: mx.array,
    hkv: int,
    *,
    pad_to_multiple: int = 1,
    min_padded_m: int = 0,
) -> tuple[mx.array, mx.array]:
    """Fuse ``(query_row, gqa_head)`` and quantize ``q: [1, Hq, q_len, D]`` to INT8.

    Row index in the returned ``[Hkv, PADDED_M, D] int8`` and ``[Hkv, PADDED_M] float32``
    tensors is ``r = q_row * gqa + g``. Any padding rows ``[fused_m, padded_m)`` are
    zero-filled with zero scale so device tensor slices in ``kv_int8_nax_attend`` and
    ``kv_int8_nax_attend_tokens`` are always strictly in bounds.
    """
    if not isinstance(q, mx.array):
        raise TypeError("q must be an mx.array instance")
    if q.ndim != 4:
        raise ValueError(f"q must be 4D [1, Hq, q_len, D], got {q.shape}")
    if q.dtype not in SUPPORTED_QUANT_DTYPES:
        raise ValueError(f"q.dtype must be in {SUPPORTED_QUANT_DTYPES}, got {q.dtype}")
    b, hq, q_len, d = (int(x) for x in q.shape)
    n_hkv = int(hkv)
    pad_m = int(pad_to_multiple)
    min_pm = int(min_padded_m)
    if b != 1:
        raise ValueError(f"batch size must be 1, got {b}")
    if n_hkv < 1 or hq < 1 or (hq % n_hkv) != 0:
        raise ValueError(f"hq ({hq}) must be a positive multiple of hkv ({n_hkv})")
    gqa = hq // n_hkv
    if not (1 <= gqa <= MAX_GQA):
        raise ValueError(f"gqa must be in [1, {MAX_GQA}], got {gqa}")
    if not (1 <= q_len <= MAX_Q_LEN):
        raise ValueError(f"q_len must be in [1, {MAX_Q_LEN}], got {q_len}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if pad_m < 1:
        raise ValueError(f"pad_to_multiple must be >= 1, got {pad_m}")
    if min_pm < 0:
        raise ValueError(f"min_padded_m must be >= 0, got {min_pm}")

    fused_m = q_len * gqa
    target_m = max(fused_m, min_pm)
    padded_m = ((target_m + pad_m - 1) // pad_m) * pad_m

    _require_metal_gpu("quantize_q_sym_int8")
    params = mx.array([n_hkv, gqa, q_len, fused_m, padded_m], dtype=mx.uint32)
    kern = _quant_q_kernel(q.dtype, d)
    q_i8, q_sc = kern(
        inputs=[q, params],
        grid=(padded_m * QUANT_THREADS, n_hkv, 1),
        threadgroup=(QUANT_THREADS, 1, 1),
        output_shapes=[(n_hkv, padded_m, d), (n_hkv, padded_m)],
        output_dtypes=[mx.int8, mx.float32],
    )
    _bump("quant_q_calls")
    return q_i8, q_sc


def kv_int8_nax_combine(
    part_o: mx.array,
    part_m: mx.array,
    part_l: mx.array,
    *,
    hkv: int,
    gqa: int,
    q_len: int,
    head_dim: int,
    out_dtype: mx.Dtype,
    gate: mx.array | None = None,
) -> mx.array:
    """Deterministic FP32 Split-KV log-sum-exp combine.

    Returns ``[1, Hq, q_len, D]`` when ``gate is None`` or ``[1, q_len, Hq, D]``
    multiplied by exact ``sigmoid(gate)`` when ``gate: [1, q_len, Hq, D]`` is given.
    """
    n_hkv = int(hkv)
    n_gqa = int(gqa)
    ql = int(q_len)
    d = int(head_dim)
    if out_dtype not in SUPPORTED_ATTEND_DTYPES:
        raise ValueError(f"out_dtype must be in {SUPPORTED_ATTEND_DTYPES}, got {out_dtype}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    fused_m = ql * n_gqa
    if part_o.ndim != 4 or part_m.ndim != 3 or part_l.ndim != 3:
        raise ValueError(
            f"Expected part_o 4D and part_m/part_l 3D, got {part_o.shape}, {part_m.shape}, {part_l.shape}"
        )
    ns = int(part_o.shape[2])
    if not (1 <= ns <= MAX_SPLITS):
        raise ValueError(f"num_splits must be in [1, {MAX_SPLITS}], got {ns}")
    if tuple(int(x) for x in part_o.shape) != (n_hkv, fused_m, ns, d):
        raise ValueError(f"part_o shape {part_o.shape} != {(n_hkv, fused_m, ns, d)}")
    if tuple(int(x) for x in part_m.shape) != (n_hkv, fused_m, ns) or tuple(int(x) for x in part_l.shape) != (n_hkv, fused_m, ns):
        raise ValueError(f"part_m/part_l shape mismatch for {(n_hkv, fused_m, ns)}")
    if part_o.dtype != mx.float32 or part_m.dtype != mx.float32 or part_l.dtype != mx.float32:
        raise ValueError("part_o, part_m, and part_l must all be float32")
    use_gate = gate is not None
    hq_tot = n_hkv * n_gqa
    if use_gate:
        assert gate is not None
        if not isinstance(gate, mx.array):
            raise TypeError("gate must be an mx.array")
        if tuple(int(x) for x in gate.shape) != (1, ql, hq_tot, d):
            raise ValueError(f"gate must have shape {(1, ql, hq_tot, d)}, got {gate.shape}")
        if gate.dtype != out_dtype:
            raise ValueError(f"gate dtype {gate.dtype} != out_dtype {out_dtype}")

    _require_metal_gpu("kv_int8_nax_combine")
    params = mx.array([n_hkv, n_gqa, ql, fused_m, ns], dtype=mx.uint32)
    kern = _combine_kernel(out_dtype, d, use_gate=use_gate)
    if use_gate:
        assert gate is not None
        # _combine_kernel(use_gate=True) disables ensure_row_contiguous so gate
        # can stay strided; ensure unstrided partial inputs are row-contiguous
        # (zero-launch no-op when already contiguous).
        inputs: list[mx.array] = [
            mx.contiguous(part_o),
            mx.contiguous(part_m),
            mx.contiguous(part_l),
            params,
            gate,
        ]
    else:
        inputs = [part_o, part_m, part_l, params]
    out_shape = (1, ql, hq_tot, d) if use_gate else (1, hq_tot, ql, d)
    out = kern(
        inputs=inputs,
        grid=(fused_m * d, n_hkv, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )[0]
    _bump("combine_calls")
    return out


def _validate_gate(gate: mx.array, q_len: int, hq: int, d: int, out_dtype: mx.Dtype) -> None:
    if not isinstance(gate, mx.array):
        raise TypeError("gate must be an mx.array")
    if tuple(int(x) for x in gate.shape) != (1, q_len, hq, d):
        raise ValueError(f"gate must have shape {(1, q_len, hq, d)}, got {gate.shape}")
    if gate.dtype != out_dtype:
        raise ValueError(f"gate dtype {gate.dtype} != out_dtype {out_dtype}")


def _validate_prequant_kv_q_shapes(
    q_i8: mx.array,
    q_sc: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
    *,
    hq: int | None,
    q_len: int | None,
    out_dtype: mx.Dtype | None,
) -> tuple[int, int, int, int, int, int, int, mx.Dtype]:
    if not all(isinstance(x, mx.array) for x in (q_i8, q_sc, k_i8, k_sc, v_i8, v_sc)):
        raise TypeError("q_i8, q_sc, k_i8, k_sc, v_i8, and v_sc must be mx.array")
    if q_i8.ndim != 3 or q_sc.ndim != 2:
        raise ValueError(f"pre-quantized q must be [Hkv, PADDED_M, D] and [Hkv, PADDED_M], got {q_i8.shape}, {q_sc.shape}")
    if q_i8.dtype != mx.int8 or q_sc.dtype != mx.float32:
        raise ValueError(f"q_i8 must be int8 and q_sc float32, got {q_i8.dtype}, {q_sc.dtype}")
    if k_i8.ndim != 3 or v_i8.ndim != 3 or k_sc.ndim != 2 or v_sc.ndim != 2:
        raise ValueError("cache tensors must be [Hkv, T_cap, D] and [Hkv, T_cap]")
    if k_i8.dtype != mx.int8 or v_i8.dtype != mx.int8 or k_sc.dtype != mx.float32 or v_sc.dtype != mx.float32:
        raise ValueError("cache leaf dtype mismatch")
    hkv, t_cap, d = (int(x) for x in k_i8.shape)
    qhkv, padded_m, qd = (int(x) for x in q_i8.shape)
    if d not in SUPPORTED_HEAD_DIMS or qhkv != hkv or qd != d:
        raise ValueError(f"q_i8 shape {q_i8.shape} incompatible with k_i8 {k_i8.shape}")
    if tuple(int(x) for x in q_sc.shape) != (hkv, padded_m):
        raise ValueError(f"q_sc shape {q_sc.shape} != {(hkv, padded_m)}")
    if tuple(int(x) for x in v_i8.shape) != (hkv, t_cap, d):
        raise ValueError(f"v_i8 shape {v_i8.shape} != k_i8 {k_i8.shape}")
    if tuple(int(x) for x in k_sc.shape) != (hkv, t_cap) or tuple(int(x) for x in v_sc.shape) != (hkv, t_cap):
        raise ValueError("k_sc/v_sc shape mismatch")
    if out_dtype not in SUPPORTED_ATTEND_DTYPES:
        raise ValueError(f"out_dtype must be in {SUPPORTED_ATTEND_DTYPES} when q_sc is passed, got {out_dtype}")
    if hq is None or q_len is None:
        raise ValueError("hq and q_len must be provided (or inferable) when q_sc is passed")
    n_hq = int(hq)
    ql = int(q_len)
    if hkv < 1 or n_hq < 1 or (n_hq % hkv) != 0:
        raise ValueError(f"hq ({n_hq}) must be a positive multiple of hkv ({hkv})")
    gqa = n_hq // hkv
    if not (1 <= gqa <= MAX_GQA) or not (1 <= ql <= MAX_Q_LEN):
        raise ValueError(f"invalid gqa={gqa} or q_len={ql}")
    return n_hq, hkv, gqa, ql, t_cap, d, padded_m, out_dtype


def _empty_attend_output_gated(
    q: mx.array,
    hq: int,
    q_len: int,
    d: int,
    *,
    out_dtype: mx.Dtype,
    q_sc: mx.array | None = None,
    gate: mx.array | None = None,
) -> mx.array:
    if q_sc is None:
        base = _empty_attend_output(q, hq, q_len, d)
    else:
        hkv = int(q_sc.shape[0])
        gqa = hq // hkv
        fused_m = q_len * gqa
        rf = mx.isfinite(q_sc[:, :fused_m]).reshape((hkv, q_len, gqa)).transpose(0, 2, 1).reshape((1, hq, q_len, 1))
        zeros = mx.zeros((1, hq, q_len, d), dtype=out_dtype)
        nans = mx.full((1, hq, q_len, d), float("nan"), dtype=out_dtype)
        base = mx.where(rf, zeros, nans)
    if gate is None:
        return base
    return (base.transpose(0, 2, 1, 3) * mx.sigmoid(gate)).astype(out_dtype)


def _empty_attend_output(q: mx.array, hq: int, q_len: int, d: int) -> mx.array:
    """Return zeros matching ``q`` while propagating NaN on non-finite query rows."""
    row_finite = mx.all(mx.isfinite(q), axis=-1, keepdims=True)
    zeros = mx.zeros((1, hq, q_len, d), dtype=q.dtype)
    nans = mx.full((1, hq, q_len, d), float("nan"), dtype=q.dtype)
    return mx.where(row_finite, zeros, nans)


def _validate_kv_q_shapes(
    q: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
) -> tuple[int, int, int, int, int, int]:
    if not all(isinstance(x, mx.array) for x in (q, k_i8, k_sc, v_i8, v_sc)):
        raise TypeError("q, k_i8, k_sc, v_i8, and v_sc must be mx.array instances")
    if q.ndim != 4:
        raise ValueError(f"q must be 4D [1, Hq, q_len, D], got {q.shape}")
    if q.dtype not in SUPPORTED_ATTEND_DTYPES:
        raise ValueError(f"q.dtype must be in {SUPPORTED_ATTEND_DTYPES}, got {q.dtype}")
    if k_i8.ndim != 3 or v_i8.ndim != 3:
        raise ValueError(f"k_i8 and v_i8 must be 3D [Hkv, T_cap, D], got {k_i8.shape} and {v_i8.shape}")
    if k_sc.ndim != 2 or v_sc.ndim != 2:
        raise ValueError(f"k_sc and v_sc must be 2D [Hkv, T_cap], got {k_sc.shape} and {v_sc.shape}")
    if k_i8.dtype != mx.int8 or v_i8.dtype != mx.int8:
        raise ValueError(f"k_i8 and v_i8 must be int8, got {k_i8.dtype} and {v_i8.dtype}")
    if k_sc.dtype != mx.float32 or v_sc.dtype != mx.float32:
        raise ValueError(f"k_sc and v_sc must be float32, got {k_sc.dtype} and {v_sc.dtype}")

    b, hq, q_len, d = (int(x) for x in q.shape)
    hkv, t_cap, kd = (int(x) for x in k_i8.shape)
    if b != 1:
        raise ValueError(f"batch size must be 1, got {b}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {d}")
    if kd != d:
        raise ValueError(f"k_i8 head_dim ({kd}) != q head_dim ({d})")
    if tuple(int(x) for x in v_i8.shape) != (hkv, t_cap, d):
        raise ValueError(f"v_i8 shape {v_i8.shape} != k_i8 shape {k_i8.shape}")
    if tuple(int(x) for x in k_sc.shape) != (hkv, t_cap) or tuple(int(x) for x in v_sc.shape) != (hkv, t_cap):
        raise ValueError(f"k_sc/v_sc must have shape {(hkv, t_cap)}, got {k_sc.shape} and {v_sc.shape}")
    if hkv < 1 or hq < 1 or (hq % hkv) != 0:
        raise ValueError(f"hq ({hq}) must be a positive multiple of hkv ({hkv})")
    gqa = hq // hkv
    if not (1 <= gqa <= MAX_GQA):
        raise ValueError(f"gqa must be in [1, {MAX_GQA}], got {gqa}")
    if not (1 <= q_len <= MAX_Q_LEN):
        raise ValueError(f"q_len must be in [1, {MAX_Q_LEN}], got {q_len}")
    return hq, hkv, gqa, q_len, t_cap, d


def _validate_attend_args(
    q: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
    *,
    scale: float | None,
    kv_len: int | mx.array | None,
    causal: bool,
    anchor_pos: int | mx.array | None,
    ancestors_u32: mx.array | None,
    block_ids: mx.array | None,
    block_size: int,
    num_splits: int | None,
    kv_len_bias: int = 0,
) -> dict[str, Any]:
    hq, hkv, _gqa, q_len, t_cap, d = _validate_kv_q_shapes(q, k_i8, k_sc, v_i8, v_sc)

    kv_is_arr = isinstance(kv_len, mx.array)
    if kv_is_arr:
        kv_val: int | mx.array = _validate_scalar_index_array(kv_len, "kv_len")
        static_kv_len = t_cap
    else:
        n_kv = t_cap if kv_len is None else _check_not_bool_int(kv_len, "kv_len")
        if not (0 <= n_kv <= t_cap):
            raise ValueError(f"kv_len ({n_kv}) must be in [0, t_cap={t_cap}]")
        if kv_len_bias != 0:
            n_kv = max(0, min(n_kv + kv_len_bias, t_cap))
        kv_val = n_kv
        static_kv_len = n_kv

    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {eff_scale}")

    anc_is_arr = isinstance(anchor_pos, mx.array)
    if anc_is_arr:
        anc_val: int | mx.array | None = _validate_scalar_index_array(anchor_pos, "anchor_pos")
    elif anchor_pos is None:
        if kv_is_arr:
            anc_val = None
        else:
            eff_anchor = static_kv_len - q_len
            if not (-(1 << 31) <= eff_anchor <= (1 << 31) - 1):
                raise ValueError(f"anchor_pos ({eff_anchor}) out of int32 range")
            anc_val = eff_anchor
    else:
        eff_anchor = _check_not_bool_int(anchor_pos, "anchor_pos")
        if not (-(1 << 31) <= eff_anchor <= (1 << 31) - 1):
            raise ValueError(f"anchor_pos ({eff_anchor}) out of int32 range")
        anc_val = eff_anchor

    use_tree = ancestors_u32 is not None
    if use_tree:
        if not isinstance(ancestors_u32, mx.array):
            raise TypeError("ancestors_u32 must be an mx.array")
        if q_len > MAX_TREE_Q_LEN:
            raise ValueError(
                f"uint32 ancestors_u32 supports q_len <= {MAX_TREE_Q_LEN}, got {q_len}"
            )
        if ancestors_u32.ndim != 1 or int(ancestors_u32.shape[0]) != q_len:
            raise ValueError(
                f"ancestors_u32 must have shape ({q_len},), got {ancestors_u32.shape}"
            )
        if ancestors_u32.dtype != mx.uint32:
            raise ValueError(f"ancestors_u32 must be uint32, got {ancestors_u32.dtype}")

    use_sparse = block_ids is not None
    num_blocks = 0
    bsz = int(block_size)
    if use_sparse:
        if not isinstance(block_ids, mx.array):
            raise TypeError("block_ids must be an mx.array")
        if block_ids.ndim != 1:
            raise ValueError(f"block_ids must be 1D [num_blocks], got {block_ids.shape}")
        if block_ids.dtype != mx.int32:
            raise ValueError(f"block_ids must be int32, got {block_ids.dtype}")
        if bsz not in SUPPORTED_BLOCK_SIZES:
            raise ValueError(
                f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {bsz}"
            )
        num_blocks = int(block_ids.shape[0])

    geom = dispatch_geometry(
        hq=hq,
        hkv=hkv,
        q_len=q_len,
        head_dim=d,
        kv_len=static_kv_len,
        num_blocks=num_blocks if use_sparse else None,
        block_size=bsz,
        num_splits=num_splits,
    )
    use_runtime_chunk = (not use_sparse) and (
        kv_is_arr or (anc_is_arr and (bool(causal) or use_tree))
    )
    geom.update(
        {
            "t_cap": t_cap,
            "kv_len": kv_val,
            "kv_is_dynamic": kv_is_arr,
            "anchor_is_dynamic": anc_is_arr,
            "use_runtime_chunk": use_runtime_chunk,
            "chunk_tokens_param": 0 if use_runtime_chunk else geom["chunk_tokens"],
            "scale": eff_scale,
            "causal": bool(causal),
            "anchor_pos": anc_val,
            "use_tree": use_tree,
            "use_sparse": use_sparse,
            "num_blocks": num_blocks,
            "block_size": bsz,
        }
    )
    return geom


def kv_int8_nax_attend(
    q: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
    *,
    scale: float | None = None,
    kv_len: int | mx.array | None = None,
    causal: bool = True,
    anchor_pos: int | mx.array | None = None,
    ancestors_u32: mx.array | None = None,
    block_ids: mx.array | None = None,
    block_size: int = 4,
    num_splits: int | None = None,
    use_mpp: bool | None = None,
    gate: mx.array | None = None,
    nontemporal_kv: bool | None = None,
    kv_len_bias: int = 0,
    q_sc: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    q_len: int | None = None,
    hq: int | None = None,
) -> mx.array:
    """Fused ``M = q_len * gqa`` symmetric INT8 Split-KV Flash Attention.

    Args:
        q: ``[1, Hq, q_len, D]`` query tensor in ``bfloat16`` or ``float16``, or
            pre-quantized ``[Hkv, PADDED_M, D] int8`` when ``q_sc`` is supplied.
        k_i8: ``[Hkv, T_cap, D]`` symmetric quantized ``int8`` keys.
        k_sc: ``[Hkv, T_cap]`` ``float32`` per-(head, token) key scales.
        v_i8: ``[Hkv, T_cap, D]`` symmetric quantized ``int8`` values.
        v_sc: ``[Hkv, T_cap]`` ``float32`` per-(head, token) value scales.
        scale: Attention logit scale (defaults to ``D ** -0.5``).
        kv_len: Valid logical KV token count ``<= T_cap`` (defaults to ``T_cap``).
            May be a Python ``int`` or a scalar ``()`` / 1-element ``(1,)``
            ``int32`` or ``uint32`` ``mx.array`` (read directly by the attend
            kernel with zero ``pack_params`` launch).
        causal: Apply causal mask ``t <= anchor_pos + q_row`` (when ``ancestors_u32`` is None).
        anchor_pos: Logical KV position of query row 0 (defaults to ``kv_len - q_len``).
        ancestors_u32: Optional ``[q_len] uint32`` tree ancestor bitmask (``q_len <= 32``).
        block_ids: Optional ``[num_blocks] int32`` sparse physical block indices.
        block_size: Tokens per sparse block (default ``4``, must divide ``32``).
        num_splits: Optional explicit Split-KV partition count in ``1..64``.
        use_mpp: Optional override selecting Metal 4.0 MPP (``True``) or Metal 3.1
            portable SIMD path (``False``).
        gate: Optional ``[1, q_len, Hq, D]`` gate tensor matching output dtype.
            When provided, fuses exact ``sigmoid(gate)`` multiplication and
            returns ``[1, q_len, Hq, D]``.
        nontemporal_kv: Optional override for ``__builtin_nontemporal_load`` on
            cold KV streaming reads (auto-ON for ``T_cap >= 8192``).
        kv_len_bias: Constant signed integer added to dynamic ``kv_len`` inside
            the kernel (e.g. ``S`` when passing pre-append ``pos``).
        q_sc: Optional ``[Hkv, PADDED_M] float32`` pre-quantized query scales
            (pairs with ``quantize_q_sym_int8``).
        out_dtype: Output dtype when ``q_sc`` is supplied (inferred from
            ``gate.dtype`` if omitted).
        q_len: Logical query length when ``q_sc`` is supplied (inferred from
            ``gate.shape[1]`` if omitted).
        hq: Query head count when ``q_sc`` is supplied (inferred from
            ``gate.shape[2]`` if omitted).

    Returns:
        ``[1, Hq, q_len, D]`` when ``gate is None``, or ``[1, q_len, Hq, D]``
        when ``gate`` is supplied.
    """
    bias = _check_not_bool_int(kv_len_bias, "kv_len_bias")
    if not (-(1 << 31) <= bias <= (1 << 31) - 1):
        raise ValueError(f"kv_len_bias ({bias}) out of int32 range")
    if q_sc is None:
        geom = _validate_attend_args(
            q,
            k_i8,
            k_sc,
            v_i8,
            v_sc,
            scale=scale,
            kv_len=kv_len,
            causal=causal,
            anchor_pos=anchor_pos,
            ancestors_u32=ancestors_u32,
            block_ids=block_ids,
            block_size=block_size,
            num_splits=num_splits,
            kv_len_bias=bias,
        )
        eff_dtype = q.dtype
        preq_padded_m = 0
    else:
        eff_hq = hq if hq is not None else (int(gate.shape[2]) if gate is not None else None)
        eff_ql = q_len if q_len is not None else (int(gate.shape[1]) if gate is not None else None)
        eff_od = out_dtype if out_dtype is not None else (gate.dtype if gate is not None else None)
        p_hq, p_hkv, p_gqa, p_ql, p_cap, p_d, preq_padded_m, eff_dtype = (
            _validate_prequant_kv_q_shapes(
                q, q_sc, k_i8, k_sc, v_i8, v_sc, hq=eff_hq, q_len=eff_ql, out_dtype=eff_od
            )
        )
        kv_is_arr = isinstance(kv_len, mx.array)
        if kv_is_arr:
            kv_val_p: int | mx.array = _validate_scalar_index_array(kv_len, "kv_len")
            static_kv = p_cap
        else:
            n_kv = p_cap if kv_len is None else _check_not_bool_int(kv_len, "kv_len")
            if not (0 <= n_kv <= p_cap):
                raise ValueError(f"kv_len ({n_kv}) must be in [0, t_cap={p_cap}]")
            if bias != 0:
                n_kv = max(0, min(n_kv + bias, p_cap))
            kv_val_p = n_kv
            static_kv = n_kv
        eff_scale_p = (1.0 / math.sqrt(float(p_d))) if scale is None else float(scale)
        if not math.isfinite(eff_scale_p):
            raise ValueError(f"scale must be finite, got {eff_scale_p}")
        anc_is_arr = isinstance(anchor_pos, mx.array)
        if anc_is_arr:
            anc_val_p: int | mx.array | None = _validate_scalar_index_array(anchor_pos, "anchor_pos")
        elif anchor_pos is None:
            anc_val_p = None if kv_is_arr else (static_kv - p_ql)
        else:
            anc_val_p = _check_not_bool_int(anchor_pos, "anchor_pos")
        use_tree_p = ancestors_u32 is not None
        if use_tree_p:
            assert ancestors_u32 is not None
            if not isinstance(ancestors_u32, mx.array) or ancestors_u32.dtype != mx.uint32 or ancestors_u32.shape != (p_ql,) or p_ql > MAX_TREE_Q_LEN:
                raise ValueError("invalid ancestors_u32")
        use_sparse_p = block_ids is not None
        nb_p = 0
        bsz_p = int(block_size)
        if use_sparse_p:
            assert block_ids is not None
            if not isinstance(block_ids, mx.array) or block_ids.ndim != 1 or block_ids.dtype != mx.int32 or bsz_p not in SUPPORTED_BLOCK_SIZES:
                raise ValueError("invalid block_ids or block_size")
            nb_p = int(block_ids.shape[0])
        geom = dispatch_geometry(
            hq=p_hq,
            hkv=p_hkv,
            q_len=p_ql,
            head_dim=p_d,
            kv_len=static_kv,
            num_blocks=nb_p if use_sparse_p else None,
            block_size=bsz_p,
            num_splits=num_splits,
        )
        if preq_padded_m < geom["padded_m"]:
            raise ValueError(
                f"pre-quantized q_i8 padded_m ({preq_padded_m}) < required ({geom['padded_m']})"
            )
        use_rc = (not use_sparse_p) and (kv_is_arr or (anc_is_arr and (bool(causal) or use_tree_p)))
        geom.update(
            {
                "t_cap": p_cap,
                "kv_len": kv_val_p,
                "kv_is_dynamic": kv_is_arr,
                "anchor_is_dynamic": anc_is_arr,
                "use_runtime_chunk": use_rc,
                "chunk_tokens_param": 0 if use_rc else geom["chunk_tokens"],
                "scale": eff_scale_p,
                "causal": bool(causal),
                "anchor_pos": anc_val_p,
                "use_tree": use_tree_p,
                "use_sparse": use_sparse_p,
                "num_blocks": nb_p,
                "block_size": bsz_p,
            }
        )

    hq_v = geom["hq"]
    hkv = geom["hkv"]
    gqa = geom["gqa"]
    ql_v = geom["q_len"]
    d = geom["head_dim"]
    fused_m = geom["fused_m"]
    padded_m = preq_padded_m if q_sc is not None else geom["padded_m"]
    bm = geom["bm"]
    row_tiles = geom["row_tiles"]
    ns = geom["num_splits"]
    kv_val = geom["kv_len"]
    t_cap = geom["t_cap"]
    use_sparse = geom["use_sparse"]
    use_tree = geom["use_tree"]
    num_blocks = geom["num_blocks"]
    bsz = geom["block_size"]
    use_gate = gate is not None
    if use_gate:
        assert gate is not None
        _validate_gate(gate, ql_v, hq_v, d, eff_dtype)

    dyn_kv = geom["kv_is_dynamic"]

    if (
        t_cap == 0
        or (not dyn_kv and kv_val == 0)
        or (use_sparse and num_blocks == 0)
    ):
        return _empty_attend_output_gated(
            q, hq_v, ql_v, d, out_dtype=eff_dtype, q_sc=q_sc, gate=gate
        )

    _require_metal_gpu("kv_int8_nax_attend")
    eff_mpp = nax_mpp_enabled(use_mpp)
    eff_nt = nontemporal_kv_enabled(t_cap, nontemporal_kv)
    if q_sc is None:
        q_i8_buf, q_sc_buf = quantize_q_sym_int8(q, hkv, pad_to_multiple=bm)
    else:
        q_i8_buf, q_sc_buf = q, q_sc

    anc_val = geom["anchor_pos"]
    if geom["anchor_is_dynamic"]:
        anc_mode = "dyn"
        anc_param = 0
    elif anc_val is None:
        anc_mode = "derive"
        anc_param = 0
    else:
        anc_mode = "static"
        anc_param = int(anc_val)

    params = build_attend_params(
        hkv=hkv,
        gqa=gqa,
        q_len=ql_v,
        fused_m=fused_m,
        padded_m=padded_m,
        kv_len=0 if dyn_kv else int(kv_val),
        t_cap=t_cap,
        num_splits=ns,
        chunk_tokens=geom["chunk_tokens_param"],
        causal=geom["causal"],
        anchor_pos=anc_param,
        scale=geom["scale"],
        num_blocks=num_blocks,
        block_size=bsz,
        kv_len_bias=bias if dyn_kv else 0,
    )

    kv_signed = (kv_val.dtype == mx.int32) if dyn_kv else True
    split_out = ns > 1
    direct_gated = use_gate and not split_out

    if direct_gated:
        # _attend_kernel(use_gate=True, split_out=False) sets
        # ensure_row_contiguous=False so gate can stay strided; ensure every
        # unstrided input is row-contiguous (zero-launch no-op if already so).
        inputs: list[mx.array] = [
            mx.contiguous(q_i8_buf),
            mx.contiguous(q_sc_buf),
            mx.contiguous(k_i8),
            mx.contiguous(k_sc),
            mx.contiguous(v_i8),
            mx.contiguous(v_sc),
            params,
        ]
    else:
        inputs = [q_i8_buf, q_sc_buf, k_i8, k_sc, v_i8, v_sc, params]
    if use_sparse:
        assert block_ids is not None
        inputs.append(mx.contiguous(block_ids) if direct_gated else block_ids)
    if use_tree:
        assert ancestors_u32 is not None
        inputs.append(mx.contiguous(ancestors_u32) if direct_gated else ancestors_u32)
    if dyn_kv:
        assert isinstance(kv_val, mx.array)
        inputs.append(mx.contiguous(kv_val) if direct_gated else kv_val)
    if anc_mode == "dyn":
        assert isinstance(anc_val, mx.array)
        inputs.append(mx.contiguous(anc_val) if direct_gated else anc_val)
    if direct_gated:
        assert gate is not None
        inputs.append(gate)

    kern = _attend_kernel(
        eff_dtype,
        d,
        bm,
        use_sparse,
        use_tree,
        split_out,
        eff_mpp,
        nontemporal_kv=eff_nt,
        dyn_kv_len=dyn_kv,
        kv_signed=kv_signed,
        anc_mode=anc_mode,
        use_gate=direct_gated,
    )
    grid = (row_tiles * ATTEND_THREADS, hkv, ns)
    tg = (ATTEND_THREADS, 1, 1)

    _bump("attend_calls")
    _bump("attend_mpp_calls" if eff_mpp else "attend_simd_calls")
    if eff_nt:
        _bump("attend_nontemporal_calls")
    if use_sparse:
        _bump("attend_sparse_calls")
    if use_tree:
        _bump("attend_tree_calls")
    if use_gate:
        _bump("attend_gated_calls")

    if not split_out:
        _bump("attend_direct_calls")
        out_shape = (1, ql_v, hq_v, d) if use_gate else (1, hq_v, ql_v, d)
        return kern(
            inputs=inputs,
            grid=grid,
            threadgroup=tg,
            output_shapes=[out_shape],
            output_dtypes=[eff_dtype],
        )[0]

    _bump("attend_split_calls")
    part_o, part_m, part_l = kern(
        inputs=inputs,
        grid=grid,
        threadgroup=tg,
        output_shapes=[
            (hkv, fused_m, ns, d),
            (hkv, fused_m, ns),
            (hkv, fused_m, ns),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return kv_int8_nax_combine(
        part_o,
        part_m,
        part_l,
        hkv=hkv,
        gqa=gqa,
        q_len=ql_v,
        head_dim=d,
        out_dtype=eff_dtype,
        gate=gate,
    )


def _normalize_row_sel(arr: mx.array, q_len: int, name: str) -> mx.array:
    if not isinstance(arr, mx.array):
        raise TypeError(f"{name} must be an mx.array instance")
    if arr.ndim == 2 and int(arr.shape[0]) == q_len:
        return arr
    if arr.ndim == 3 and int(arr.shape[0]) == 1 and int(arr.shape[1]) == q_len:
        return arr.reshape((q_len, int(arr.shape[2])))
    raise ValueError(
        f"{name} must have shape ({q_len}, K_sel) or (1, {q_len}, K_sel), got {arr.shape}"
    )


def kv_int8_nax_attend_tokens(
    q: mx.array,
    k_i8: mx.array,
    k_sc: mx.array,
    v_i8: mx.array,
    v_sc: mx.array,
    tok_idx: mx.array,
    tok_ok: mx.array,
    *,
    scale: float | None = None,
    kv_len: int | mx.array | None = None,
    num_splits: int | None = None,
    use_mpp: bool | None = None,
    anchor_pos: int | mx.array | None = None,
    ancestors_u32: mx.array | None = None,
    gate: mx.array | None = None,
    nontemporal_kv: bool | None = None,
    kv_len_bias: int = 0,
    q_sc: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    q_len: int | None = None,
    hq: int | None = None,
    inline_q: bool | None = None,
) -> mx.array:
    """Per-row sparse token-list symmetric INT8 Split-KV Flash Attention.

    Directly consumes QSA ``rows_gather`` token lists (``tok_idx: [S, K_sel]``
    ``int32``, ``tok_ok: [S, K_sel]`` ``bool``, also accepting ``[1, S, K_sel]``,
    including broadcast/strided views with zero copy launch) with exact per-row
    mask fidelity and zero gathered K/V copies.

    Optional ``ancestors_u32: [S] uint32`` applies tree visibility on top of
    ``tok_ok`` for ``t >= anchor_pos`` (zero cost when ``None``). Optional
    ``gate: [1, S, Hq, D]`` fuses exact ``sigmoid(gate)`` multiplication and
    returns ``[1, S, Hq, D]``.
    """
    bias = _check_not_bool_int(kv_len_bias, "kv_len_bias")
    if not (-(1 << 31) <= bias <= (1 << 31) - 1):
        raise ValueError(f"kv_len_bias ({bias}) out of int32 range")
    if q_sc is None:
        hq_v, hkv, gqa, ql_v, t_cap, d = _validate_kv_q_shapes(q, k_i8, k_sc, v_i8, v_sc)
        eff_dtype = q.dtype
        preq_padded_m = 0
    else:
        inferred_ql = q_len
        if inferred_ql is None:
            if isinstance(tok_idx, mx.array) and tok_idx.ndim == 2:
                inferred_ql = int(tok_idx.shape[0])
            elif isinstance(tok_idx, mx.array) and tok_idx.ndim == 3 and int(tok_idx.shape[0]) == 1:
                inferred_ql = int(tok_idx.shape[1])
        eff_hq = hq if hq is not None else (int(gate.shape[2]) if gate is not None else None)
        eff_od = out_dtype if out_dtype is not None else (gate.dtype if gate is not None else None)
        hq_v, hkv, gqa, ql_v, t_cap, d, preq_padded_m, eff_dtype = (
            _validate_prequant_kv_q_shapes(
                q, q_sc, k_i8, k_sc, v_i8, v_sc, hq=eff_hq, q_len=inferred_ql, out_dtype=eff_od
            )
        )

    idx_2d = _normalize_row_sel(tok_idx, ql_v, "tok_idx")
    ok_2d = _normalize_row_sel(tok_ok, ql_v, "tok_ok")
    if idx_2d.dtype != mx.int32:
        raise ValueError(f"tok_idx must be int32, got {idx_2d.dtype}")
    if ok_2d.dtype != mx.bool_:
        raise ValueError(f"tok_ok must be bool, got {ok_2d.dtype}")
    if tuple(int(x) for x in idx_2d.shape) != tuple(int(x) for x in ok_2d.shape):
        raise ValueError(f"tok_idx shape {idx_2d.shape} != tok_ok shape {ok_2d.shape}")
    k_sel = int(idx_2d.shape[1])

    use_gate = gate is not None
    if use_gate:
        assert gate is not None
        _validate_gate(gate, ql_v, hq_v, d, eff_dtype)

    kv_is_arr = isinstance(kv_len, mx.array)
    if kv_is_arr:
        kv_val: int | mx.array = _validate_scalar_index_array(kv_len, "kv_len")
    else:
        n_kv = t_cap if kv_len is None else _check_not_bool_int(kv_len, "kv_len")
        if not (0 <= n_kv <= t_cap):
            raise ValueError(f"kv_len ({n_kv}) must be in [0, t_cap={t_cap}]")
        kv_val = max(0, min(n_kv + bias, t_cap)) if bias != 0 else n_kv

    use_tree = ancestors_u32 is not None
    anc_mode = "static"
    anc_param = 0
    anc_arr: mx.array | None = None
    if use_tree:
        if not isinstance(ancestors_u32, mx.array):
            raise TypeError("ancestors_u32 must be an mx.array")
        if ql_v > MAX_TREE_Q_LEN:
            raise ValueError(
                f"uint32 ancestors_u32 supports q_len <= {MAX_TREE_Q_LEN}, got {ql_v}"
            )
        if ancestors_u32.ndim != 1 or int(ancestors_u32.shape[0]) != ql_v:
            raise ValueError(
                f"ancestors_u32 must have shape ({ql_v},), got {ancestors_u32.shape}"
            )
        if ancestors_u32.dtype != mx.uint32:
            raise ValueError(f"ancestors_u32 must be uint32, got {ancestors_u32.dtype}")
        if isinstance(anchor_pos, mx.array):
            anc_arr = _validate_scalar_index_array(anchor_pos, "anchor_pos")
            anc_mode = "dyn"
        elif anchor_pos is None:
            if kv_is_arr:
                anc_mode = "derive"
            else:
                anc_param = int(kv_val) - ql_v
        else:
            anc_param = _check_not_bool_int(anchor_pos, "anchor_pos")
            if not (-(1 << 31) <= anc_param <= (1 << 31) - 1):
                raise ValueError(f"anchor_pos ({anc_param}) out of int32 range")

    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {eff_scale}")

    geom = tok_dispatch_geometry(
        hq=hq_v,
        hkv=hkv,
        q_len=ql_v,
        head_dim=d,
        k_sel=k_sel,
        num_splits=num_splits,
    )
    if k_sel == 0 or t_cap == 0 or (not kv_is_arr and kv_val == 0):
        return _empty_attend_output_gated(
            q, hq_v, ql_v, d, out_dtype=eff_dtype, q_sc=q_sc, gate=gate
        )

    _require_metal_gpu("kv_int8_nax_attend_tokens")
    eff_mpp = nax_mpp_enabled(use_mpp)
    eff_nt = nontemporal_kv_enabled(t_cap, nontemporal_kv)
    fused_m = geom["fused_m"]
    padded_m = preq_padded_m if q_sc is not None else geom["padded_m"]
    ns = geom["num_splits"]
    use_inline_q = (
        False
        if q_sc is not None
        else (inline_q_enabled() if inline_q is None else bool(inline_q))
    )
    if q_sc is not None and preq_padded_m < geom["padded_m"]:
        raise ValueError(
            f"pre-quantized q_i8 padded_m ({preq_padded_m}) < required ({geom['padded_m']})"
        )

    params = build_attend_params(
        hkv=hkv,
        gqa=gqa,
        q_len=ql_v,
        fused_m=fused_m,
        padded_m=padded_m,
        kv_len=0 if kv_is_arr else int(kv_val),
        t_cap=t_cap,
        num_splits=ns,
        chunk_tokens=geom["chunk_tokens"],
        causal=False,
        anchor_pos=anc_param,
        scale=eff_scale,
        num_blocks=k_sel,
        block_size=1,
        kv_len_bias=bias if kv_is_arr else 0,
    )

    kv_signed = (kv_val.dtype == mx.int32) if kv_is_arr else True
    split_out = ns > 1

    # _tok_attend_kernel runs with strided_sel=True (ensure_row_contiguous=False)
    # so q (inline_q), tok_idx, tok_ok, and gate avoid copy launches. Ensure all
    # unstrided inputs (KV banks, pre-quantized Q, ancestors_u32, scalar tensors)
    # are row-contiguous (zero-launch no-op when already contiguous).
    k_i8_c = mx.contiguous(k_i8)
    k_sc_c = mx.contiguous(k_sc)
    v_i8_c = mx.contiguous(v_i8)
    v_sc_c = mx.contiguous(v_sc)
    if use_inline_q:
        inputs: list[mx.array] = [q, k_i8_c, k_sc_c, v_i8_c, v_sc_c, params, idx_2d, ok_2d]
    elif q_sc is not None:
        inputs = [
            mx.contiguous(q),
            mx.contiguous(q_sc),
            k_i8_c,
            k_sc_c,
            v_i8_c,
            v_sc_c,
            params,
            idx_2d,
            ok_2d,
        ]
    else:
        q_i8_buf, q_sc_buf = quantize_q_sym_int8(
            q, hkv, pad_to_multiple=1, min_padded_m=padded_m
        )
        inputs = [q_i8_buf, q_sc_buf, k_i8_c, k_sc_c, v_i8_c, v_sc_c, params, idx_2d, ok_2d]

    if use_tree:
        assert ancestors_u32 is not None
        inputs.append(mx.contiguous(ancestors_u32))
    if kv_is_arr:
        assert isinstance(kv_val, mx.array)
        inputs.append(mx.contiguous(kv_val))
    if use_tree and anc_mode == "dyn":
        assert anc_arr is not None
        inputs.append(mx.contiguous(anc_arr))
    if use_gate and not split_out:
        assert gate is not None
        inputs.append(gate)

    kern = _tok_attend_kernel(
        eff_dtype,
        d,
        split_out,
        eff_mpp,
        nontemporal_kv=eff_nt,
        inline_q=use_inline_q,
        strided_sel=True,
        use_tree=use_tree,
        dyn_kv_len=kv_is_arr,
        kv_signed=kv_signed,
        anc_mode=anc_mode,
        use_gate=use_gate and not split_out,
    )
    grid = (ql_v * TOK_ATTEND_THREADS, hkv, ns)
    tg = (TOK_ATTEND_THREADS, 1, 1)

    _bump("attend_calls")
    _bump("attend_tokens_calls")
    _bump("attend_mpp_calls" if eff_mpp else "attend_simd_calls")
    if use_inline_q:
        _bump("attend_tokens_inline_q_calls")
    if eff_nt:
        _bump("attend_nontemporal_calls")
    if use_tree:
        _bump("attend_tree_calls")
    if use_gate:
        _bump("attend_gated_calls")

    if not split_out:
        _bump("attend_direct_calls")
        out_shape = (1, ql_v, hq_v, d) if use_gate else (1, hq_v, ql_v, d)
        return kern(
            inputs=inputs,
            grid=grid,
            threadgroup=tg,
            output_shapes=[out_shape],
            output_dtypes=[eff_dtype],
        )[0]

    _bump("attend_split_calls")
    part_o, part_m, part_l = kern(
        inputs=inputs,
        grid=grid,
        threadgroup=tg,
        output_shapes=[
            (hkv, fused_m, ns, d),
            (hkv, fused_m, ns),
            (hkv, fused_m, ns),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return kv_int8_nax_combine(
        part_o,
        part_m,
        part_l,
        hkv=hkv,
        gqa=gqa,
        q_len=ql_v,
        head_dim=d,
        out_dtype=eff_dtype,
        gate=gate,
    )


def _probe_kv_int8_nax_attend() -> str | None:
    if not mx.metal.is_available():
        return "metal unavailable"
    return None


from mtplx.kernels import launch_cuts as _launch_cuts

_launch_cuts.register(
    "kv_int8_nax_attend",
    EXACTNESS_CLASS,
    "symmetric INT8 Split-KV NAX QSA verify attention (S-Mode)",
    _probe_kv_int8_nax_attend,
    replay_markers=("mtplx_kv_i8_nax_attend_", "mtplx_kv_i8_nax_tok_attend_"),
)
