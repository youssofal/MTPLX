# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: Tiered Rotated INT8 & K5V4 KV Attention (Split-KV).

Wires ``native/kernels/v3/mtplx_smode_kv_rot.metal`` directly on Metal GPU plus
compile-time ``HEAD_DIM``-specialized, low-register, vectorized GQA Split-KV
decode kernels (sharing verbatim ``mtplx_smode_kv_rot_reduce``):
  - ``rot_int8`` (``SMODE_STANDARD``): WHT-rotated INT8 K + bias-shifted UINT8 V
    (~1.94x smaller than BF16 KV). Uses coalesced 128B/256B vector loads,
    single-cycle ``exp2`` online softmax, <= 2.1 KiB (D=128) / 4.1 KiB (D=256)
    TG SRAM, and zero register spills for decode (``q_len == 1``), and verbatim
    ``mtplx_smode_kv_rot_int8`` (Metal 4.0 MPP / portable SIMD) for multi-row
    verify/prefill (``q_len > 1``) or explicit ``decode_fast_path=False``.
  - ``rot_k5v4`` (``SMODE_EXTREME``): 5-bit rotated K + 4-bit rotated V per-group
    affine storage (~2.90x smaller than BF16 KV) with fast 20-bit/16-bit vector
    unpack for decode and verbatim ``mtplx_smode_kv_rot_k5v4`` for multi-row.
  - Tiered Crossover (P1-8): recent tokens (``<= kv_tail_tokens``) stay lossless
    BF16/FP16, and short turns below the chip crossover (``<= kv_crossover_tokens``)
    keep ``quant_len == 0`` so short turns never slow down.
  - Mathematical Invariants: exact FP32 online softmax denominator (B7), IEEE-754
    bit-level NaN propagation, exact integer V bias removal (zero multi-tile
    ``2^23`` float overflow), and M5 Ultra dual-die lock-free Split-KV LSE merge.
  - Zero Metal pipelines compiled and zero bytes allocated when S-Mode is OFF.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import struct
from typing import Any

import numpy as np

from mtplx.metal_files import metal_beside
from mtplx.smode.profile import (
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    SModeProfile,
    extract_v3_metal_kernel,
    load_v3_common_header,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
    record_smode_short_turn_bypass,
    select_kv_num_splits,
)

_METAL = metal_beside(__file__)

ROT_TILE_M: int = 16
ROT_TILE_K: int = 32
DECODE_Q_CHUNK: int = 4


# ------------------------------------------- GPU WHT Rotate + Quantize Kernels


_KV_QUANT_ROT_INT8_SOURCE = _METAL["_KV_QUANT_ROT_INT8_SOURCE"]


_KV_QUANT_ROT_K5V4_SOURCE = _METAL["_KV_QUANT_ROT_K5V4_SOURCE"]


# --------------------- High-Bandwidth Vectorized GQA Split-KV Decode Kernels
# HEAD_DIM & Q_CHUNK compile-time specialized: union TG SRAM (<= 4.2 KiB),
# single-exp2 Log-Space v_scale Folding (ZERO inner-loop v_scale dequant,
# XOR-signed V with zero -128 subtraction, single inverse-WHT at epilogue),
# optional packed 4-element int8xint8 dot path, plus native Metal 4.0 M5 NAX
# int8xint8 -> int32 attention (with portable SIMD fallback).


_KV_DECODE_HEADER_EXTRA = _METAL["_KV_DECODE_HEADER_EXTRA"]


_KV_ROT_INT8_DECODE_SOURCE = _METAL["_KV_ROT_INT8_DECODE_SOURCE"]


_KV_ROT_INT8_NAX_HEADER = _METAL["_KV_ROT_INT8_NAX_HEADER"]


_KV_ROT_INT8_NAX_SOURCE = _METAL["_KV_ROT_INT8_NAX_SOURCE"]


_KV_ROT_K5V4_DECODE_SOURCE = _METAL["_KV_ROT_K5V4_DECODE_SOURCE"]


# ---------------------------------------------------- lazy pipeline builders


@lru_cache(maxsize=4)
def _dummy_buffers():
    import mlx.core as mx

    return {
        "u16": mx.array(np.zeros(32, dtype=np.uint16)),
        "i8": mx.array(np.zeros(32, dtype=np.int8)),
        "u8": mx.array(np.zeros(32, dtype=np.uint8)),
        "i32": mx.array(np.zeros(32, dtype=np.int32)),
        "u32": mx.array(np.zeros(32, dtype=np.uint32)),
        "f16": mx.array(np.zeros(32, dtype=np.float16)),
        "f32": mx.array(np.zeros(32, dtype=np.float32)),
    }


@lru_cache(maxsize=4)
def _kv_quant_rot_int8_kernel():
    import mlx.core as mx

    name = "mtplx_smode_kv_quant_rot_int8"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["k_in_u16", "v_in_u16", "meta_u32"],
        output_names=["k_rot_i8", "k_scales", "v_rot_u8", "v_scales"],
        header=hdr,
        source=_KV_QUANT_ROT_INT8_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_quant_rot_k5v4_kernel():
    import mlx.core as mx

    name = "mtplx_smode_kv_quant_rot_k5v4"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["k_in_u16", "v_in_u16", "meta_u32"],
        output_names=[
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
        ],
        header=hdr,
        source=_KV_QUANT_ROT_K5V4_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _kv_rot_int8_decode_kernel(
    head_dim: int,
    q_chunk: int = DECODE_Q_CHUNK,
    half_acc: int = 0,
    int8_dot: int = 0,
):
    import mlx.core as mx

    dot_tag = "i8x4" if int8_dot else "h4"
    name = f"mtplx_smode_kv_rot_int8_decode_d{head_dim}_q{q_chunk}_ha{half_acc}_{dot_tag}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _KV_DECODE_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_INT8_DECODE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _kv_rot_int8_nax_kernel(head_dim: int, force_simd: bool = False):
    import mlx.core as mx

    tag = "simd" if force_simd else "nax"
    name = f"mtplx_smode_kv_rot_int8_logspace_{tag}_d{head_dim}"
    record_smode_pipeline(name)
    hdr = (
        load_v3_common_header(force_simd=force_simd)
        + "\n"
        + _KV_DECODE_HEADER_EXTRA
        + "\n"
        + _KV_ROT_INT8_NAX_HEADER
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_INT8_NAX_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _kv_rot_k5v4_decode_kernel(
    head_dim: int,
    q_chunk: int = DECODE_Q_CHUNK,
    half_acc: int = 0,
):
    import mlx.core as mx

    name = f"mtplx_smode_kv_rot_k5v4_decode_d{head_dim}_q{q_chunk}_ha{half_acc}"
    record_smode_pipeline(name)
    hdr = load_v3_common_header(force_simd=False) + "\n" + _KV_DECODE_HEADER_EXTRA
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=_KV_ROT_K5V4_DECODE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_int8_attend_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_int8",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_int8_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint32_t kv_cap = kv_cap_buf[0];
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_rot_i8",
            "k_scales",
            "v_rot_u8",
            "v_scales",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_k5v4_attend_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_k5v4",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_k5v4_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint32_t kv_cap = kv_cap_buf[0];
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q_in",
            "k_packed_5b",
            "k_scales",
            "k_zeros",
            "v_packed_4b",
            "v_scales",
            "v_zeros",
            "k_tail",
            "v_tail",
            "page_table",
            "desc_u32",
            "kv_cap_buf",
        ],
        output_names=["out", "partial_o", "partial_m", "partial_l", "partial_nan"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _kv_rot_reduce_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_kv_rot_reduce",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_kv_rot_reduce_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeKvRotDesc desc = *reinterpret_cast<const device MtplxSmodeKvRotDesc*>(desc_u32);
    const uint2 tgid = threadgroup_position_in_grid.xy;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["partial_o", "partial_m", "partial_l", "partial_nan", "desc_u32"],
        output_names=["out"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


# --------------------------------------------------------------- pack helpers


@lru_cache(maxsize=128)
def _pack_kv_desc(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    quant_len: int,
    fp16_tail_len: int,
    q_len: int,
    page_size: int,
    group_size: int,
    softmax_scale: float,
    tail_is_bf16: bool,
    causal: bool,
    num_splits: int,
) -> Any:
    import mlx.core as mx

    raw = struct.pack(
        "<8If7I",
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(quant_len),
        int(fp16_tail_len),
        int(q_len),
        int(page_size),
        int(group_size),
        float(softmax_scale),
        1 if tail_is_bf16 else 0,
        1 if causal else 0,
        max(1, int(num_splits)),
        0,
        0,
        0,
        0,
    )
    return mx.array(np.frombuffer(raw, dtype=np.uint32).copy())


@lru_cache(maxsize=128)
def _pack_u32_vec(values: tuple[int, ...]) -> Any:
    import mlx.core as mx

    padded = list(values) + [0] * max(0, 16 - len(values))
    return mx.array(np.asarray(padded, dtype=np.uint32))


def _ensure_device_min_size(arr: Any, min_elems: int = 16) -> Any:
    import mlx.core as mx

    if int(arr.size) >= min_elems:
        return arr
    flat = arr.reshape((-1,))
    pad = mx.zeros((min_elems - int(flat.size),), dtype=arr.dtype)
    return mx.concatenate([flat, pad], axis=0)


def _as_u16_bits(arr: Any) -> tuple[Any, bool]:
    """Return ``(uint16_bit_view, is_bf16)`` for FP16/BF16/FP32 MLX arrays."""
    import mlx.core as mx

    if arr.dtype == mx.bfloat16:
        return arr.view(mx.uint16), True
    if arr.dtype == mx.float16:
        return arr.view(mx.uint16), False
    if arr.dtype == mx.float32:
        return arr.astype(mx.float16).view(mx.uint16), False
    raise TypeError(f"Expected bfloat16/float16/float32 tensor, got {arr.dtype}")


# ---------------------------------------------- public GPU quantize functions


def quantize_kv_pages_rot_int8_gpu(
    k: Any,
    v: Any,
    profile: SModeProfile,
) -> tuple[Any, Any, Any, Any]:
    """WHT-rotate and quantize KV ``[Hkv, T, D]`` on Metal GPU to ``rot_int8``."""
    profile.require_enabled("kv_tiered_rot.quantize_rot_int8")
    import mlx.core as mx

    if k.ndim != 3 or v.shape != k.shape:
        raise ValueError(f"k and v must have matching shape [Hkv, T, D], got {k.shape}, {v.shape}")
    hkv, t_len, head_dim = (int(x) for x in k.shape)
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if t_len == 0:
        return (
            mx.zeros((hkv, 0, head_dim), dtype=mx.int8),
            mx.zeros((hkv, 0), dtype=mx.float32),
            mx.zeros((hkv, 0, head_dim), dtype=mx.uint8),
            mx.zeros((hkv, 0), dtype=mx.float32),
        )

    k_u16, k_bf16 = _as_u16_bits(k)
    v_u16, v_bf16 = _as_u16_bits(v)
    if k_bf16 != v_bf16:
        v_u16 = (v.astype(mx.bfloat16) if k_bf16 else v.astype(mx.float16)).view(mx.uint16)

    meta = _pack_u32_vec((hkv, t_len, head_dim, 1 if k_bf16 else 0))
    kernel = _kv_quant_rot_int8_kernel()
    k_rot_i8, k_scales, v_rot_u8, v_scales = kernel(
        inputs=[k_u16, v_u16, meta],
        grid=(t_len * 32, hkv, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (hkv, t_len, head_dim),
            (hkv, t_len),
            (hkv, t_len, head_dim),
            (hkv, t_len),
        ],
        output_dtypes=[mx.int8, mx.float32, mx.uint8, mx.float32],
    )
    record_smode_dispatch(1)
    nbytes = hkv * t_len * (head_dim * 2 + 8)
    record_smode_allocation("kv_rot_int8", nbytes)
    return k_rot_i8, k_scales, v_rot_u8, v_scales


def quantize_kv_pages_rot_k5v4_gpu(
    k: Any,
    v: Any,
    profile: SModeProfile,
    *,
    group_size: int = 32,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """WHT-rotate and quantize KV ``[Hkv, T, D]`` on Metal GPU to ``rot_k5v4``."""
    profile.require_enabled("kv_tiered_rot.quantize_rot_k5v4")
    import mlx.core as mx

    if k.ndim != 3 or v.shape != k.shape:
        raise ValueError(f"k and v must have matching shape [Hkv, T, D], got {k.shape}, {v.shape}")
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    hkv, t_len, head_dim = (int(x) for x in k.shape)
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")

    k_words = (head_dim * 5) // 32
    v_words = (head_dim * 4) // 32
    num_groups = head_dim // group_size
    if t_len == 0:
        return (
            mx.zeros((hkv, 0, k_words), dtype=mx.uint32),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, v_words), dtype=mx.uint32),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
            mx.zeros((hkv, 0, num_groups), dtype=mx.float16),
        )

    k_u16, k_bf16 = _as_u16_bits(k)
    v_u16, v_bf16 = _as_u16_bits(v)
    if k_bf16 != v_bf16:
        v_u16 = (v.astype(mx.bfloat16) if k_bf16 else v.astype(mx.float16)).view(mx.uint16)

    meta = _pack_u32_vec((hkv, t_len, head_dim, 1 if k_bf16 else 0, group_size))
    kernel = _kv_quant_rot_k5v4_kernel()
    k_pack, k_sc, k_zr, v_pack, v_sc, v_zr = kernel(
        inputs=[k_u16, v_u16, meta],
        grid=(t_len * 32, hkv, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (hkv, t_len, k_words),
            (hkv, t_len, num_groups),
            (hkv, t_len, num_groups),
            (hkv, t_len, v_words),
            (hkv, t_len, num_groups),
            (hkv, t_len, num_groups),
        ],
        output_dtypes=[
            mx.uint32,
            mx.float16,
            mx.float16,
            mx.uint32,
            mx.float16,
            mx.float16,
        ],
    )
    record_smode_dispatch(1)
    nbytes = hkv * t_len * (k_words * 4 + v_words * 4 + num_groups * 8)
    record_smode_allocation("kv_rot_k5v4", nbytes)
    return k_pack, k_sc, k_zr, v_pack, v_sc, v_zr


# ----------------------------------------- public GPU attention entry points


def smode_kv_rot_int8_attention(
    q: Any,
    k_rot_i8: Any,
    k_scales: Any,
    v_rot_u8: Any,
    v_scales: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    decode_fast_path: bool = True,
    force_simd: bool = False,
    dot_mode: str = "half4",
    use_nax_int8: bool = False,
) -> Any:
    """Execute S-Mode Rotated INT8 KV Attention (+ Split-KV reduce) on Metal GPU.

    Supports:
      - Single-``exp2`` Log-Space ``v_scale`` Folding (default decode fast path):
        folds ``log2(v_scale)`` into softmax logits so ``P * V`` accumulates over
        XOR-signed quantized ``V`` with ZERO inner-loop dequantization overhead and
        a single inverse WHT at epilogue.
      - ``dot_mode="int8x4"``: vectorized 4-element packed ``int8 x int8`` exact
        integer dot path for long-context decode.
      - ``use_nax_int8=True``: delegates to :func:`smode_kv_rot_int8_nax_attention`
        using native Metal 4.0 M5 NAX ``int8 x int8 -> int32`` tensor ops (with
        portable SIMD fallback when ``force_simd=True``).
    """
    profile.require_enabled("kv_tiered_rot.rot_int8_attention")
    if use_nax_int8:
        return smode_kv_rot_int8_nax_attention(
            q,
            k_rot_i8,
            k_scales,
            v_rot_u8,
            v_scales,
            profile,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            quant_len=quant_len,
            k_tail=k_tail,
            v_tail=v_tail,
            page_table=page_table,
            page_size=page_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=num_splits,
            kv_cap=kv_cap,
            force_simd=force_simd,
        )
    if dot_mode not in ("half4", "int8x4"):
        raise ValueError(f"dot_mode must be 'half4' or 'int8x4', got {dot_mode!r}")

    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        k_i8_in = dummies["i8"]
        k_sc_in = dummies["f32"]
        v_u8_in = dummies["u8"]
        v_sc_in = dummies["f32"]
        resolved_kv_cap = 0
    else:
        k_i8_in = _ensure_device_min_size(k_rot_i8)
        k_sc_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float32 else k_scales.astype(mx.float32)
        )
        v_u8_in = _ensure_device_min_size(v_rot_u8)
        v_sc_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float32 else v_scales.astype(mx.float32)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_rot_i8.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    use_decode = bool(decode_fast_path and q_len == 1 and not force_simd)
    if use_decode and head_dim == 256 and gqa_group > 4:
        q_chunk = 8
        half_acc = 1
    else:
        q_chunk = DECODE_Q_CHUNK
        half_acc = 0
    int8_dot = 1 if dot_mode == "int8x4" else 0
    tile_m = q_chunk if use_decode else ROT_TILE_M
    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=tile_m,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        profile.kv_group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_split_partials", partial_bytes)

    if use_decode:
        attend_kernel = _kv_rot_int8_decode_kernel(
            head_dim, q_chunk=q_chunk, half_acc=half_acc, int8_dot=int8_dot
        )
        row_tiles = (total_rows + q_chunk - 1) // q_chunk
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                k_i8_in,
                k_sc_in,
                v_u8_in,
                v_sc_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            template=[
                ("HEAD_DIM", head_dim),
                ("Q_CHUNK", q_chunk),
                ("HALF_ACC", half_acc),
                ("INT8_DOT", int8_dot),
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    else:
        attend_kernel = _kv_rot_int8_attend_kernel(force_simd=force_simd)
        row_tiles = (total_rows + ROT_TILE_M - 1) // ROT_TILE_M
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                k_i8_in,
                k_sc_in,
                v_u8_in,
                v_sc_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


def smode_kv_rot_int8_nax_attention(
    q: Any,
    k_rot_i8: Any,
    k_scales: Any,
    v_rot_u8: Any,
    v_scales: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    force_simd: bool = False,
) -> Any:
    """Execute Native M5 NAX ``int8 x int8 -> int32`` Rotated KV Attention with Log-Space ``v_scale`` Folding.

    Runs Metal 4.0 ``mpp::tensor_ops::matmul2d(16, 32, 32)`` on ``int8_t`` Q/K and
    log-space folded ``int8_t`` P × XOR-signed ``int8_t`` V (zero inner bias sub,
    zero inner ``v_scale`` dequant, single inverse WHT at epilogue), falling back
    cleanly to exact packed ``int8 x int8`` SIMD when ``force_simd=True``.
    """
    profile.require_enabled("kv_tiered_rot.rot_int8_nax_attention")
    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        k_i8_in = dummies["i8"]
        k_sc_in = dummies["f32"]
        v_u8_in = dummies["u8"]
        v_sc_in = dummies["f32"]
        resolved_kv_cap = 0
    else:
        k_i8_in = _ensure_device_min_size(k_rot_i8)
        k_sc_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float32 else k_scales.astype(mx.float32)
        )
        v_u8_in = _ensure_device_min_size(v_rot_u8)
        v_sc_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float32 else v_scales.astype(mx.float32)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_rot_i8.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=ROT_TILE_M,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        profile.kv_group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_nax_split_partials", partial_bytes)

    attend_kernel = _kv_rot_int8_nax_kernel(head_dim, force_simd=force_simd)
    row_tiles = (total_rows + ROT_TILE_M - 1) // ROT_TILE_M
    out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
        inputs=[
            q_u16,
            k_i8_in,
            k_sc_in,
            v_u8_in,
            v_sc_in,
            k_tail_u16,
            v_tail_u16,
            pt_in,
            desc,
            kv_cap_buf,
        ],
        template=[("HEAD_DIM", head_dim)],
        grid=(num_kv_heads * 128, row_tiles, resolved_splits),
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
    )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


def smode_kv_rot_k5v4_attention(
    q: Any,
    k_packed_5b: Any,
    k_scales: Any,
    k_zeros: Any,
    v_packed_4b: Any,
    v_scales: Any,
    v_zeros: Any,
    profile: SModeProfile,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    quant_len: int,
    k_tail: Any | None = None,
    v_tail: Any | None = None,
    page_table: Any | None = None,
    page_size: int = 0,
    group_size: int = 32,
    softmax_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    kv_cap: int | None = None,
    decode_fast_path: bool = True,
    force_simd: bool = False,
) -> Any:
    """Execute S-Mode Rotated K5V4 KV Attention (+ Split-KV reduce) on Metal GPU."""
    profile.require_enabled("kv_tiered_rot.rot_k5v4_attention")
    import mlx.core as mx

    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(f"Invalid GQA heads: Hq={num_q_heads}, Hkv={num_kv_heads}")
    gqa_group = num_q_heads // num_kv_heads

    orig_shape = tuple(int(x) for x in q.shape)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [Hq, q_len, D] or [Hkv, gqa*q_len, D], got {orig_shape}")
    head_dim = orig_shape[2]
    if head_dim not in (128, 256):
        raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")
    if orig_shape[0] == num_q_heads:
        q_len = orig_shape[1]
        q_flat = q.reshape((num_kv_heads, gqa_group * q_len, head_dim))
    elif orig_shape[0] == num_kv_heads and (orig_shape[1] % gqa_group) == 0:
        q_len = orig_shape[1] // gqa_group
        q_flat = q
    else:
        raise ValueError(
            f"q shape {orig_shape} incompatible with Hq={num_q_heads}, Hkv={num_kv_heads}"
        )

    total_rows = gqa_group * q_len
    q_u16, is_bf16 = _as_u16_bits(q_flat)
    dummies = _dummy_buffers()

    fp16_tail_len = 0
    if k_tail is not None and v_tail is not None and int(k_tail.shape[1]) > 0:
        fp16_tail_len = int(k_tail.shape[1])
        k_tail_u16, k_t_bf16 = _as_u16_bits(k_tail)
        v_tail_u16, v_t_bf16 = _as_u16_bits(v_tail)
        if k_t_bf16 != is_bf16:
            k_tail_u16 = (
                k_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
        if v_t_bf16 != is_bf16:
            v_tail_u16 = (
                v_tail.astype(mx.bfloat16 if is_bf16 else mx.float16).view(mx.uint16)
            )
    else:
        k_tail_u16 = dummies["u16"]
        v_tail_u16 = dummies["u16"]

    if quant_len == 0:
        kp_in = dummies["u32"]
        ks_in = dummies["f16"]
        kz_in = dummies["f16"]
        vp_in = dummies["u32"]
        vs_in = dummies["f16"]
        vz_in = dummies["f16"]
        resolved_kv_cap = 0
    else:
        kp_in = _ensure_device_min_size(k_packed_5b)
        ks_in = _ensure_device_min_size(
            k_scales if k_scales.dtype == mx.float16 else k_scales.astype(mx.float16)
        )
        kz_in = _ensure_device_min_size(
            k_zeros if k_zeros.dtype == mx.float16 else k_zeros.astype(mx.float16)
        )
        vp_in = _ensure_device_min_size(v_packed_4b)
        vs_in = _ensure_device_min_size(
            v_scales if v_scales.dtype == mx.float16 else v_scales.astype(mx.float16)
        )
        vz_in = _ensure_device_min_size(
            v_zeros if v_zeros.dtype == mx.float16 else v_zeros.astype(mx.float16)
        )
        resolved_kv_cap = int(kv_cap) if kv_cap is not None else int(k_packed_5b.shape[1])

    pt_in = (
        _ensure_device_min_size(
            page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
        )
        if (page_size > 0 and page_table is not None)
        else dummies["i32"]
    )

    use_decode = bool(decode_fast_path and q_len == 1 and not force_simd)
    if use_decode and head_dim == 256 and gqa_group > 4:
        q_chunk = 8
        half_acc = 1
    else:
        q_chunk = DECODE_Q_CHUNK
        half_acc = 0
    tile_m = q_chunk if use_decode else 1
    total_kv_len = int(quant_len) + int(fp16_tail_len)
    scale_val = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(head_dim))
    resolved_splits = (
        max(1, int(num_splits))
        if num_splits is not None
        else select_kv_num_splits(
            total_kv_len,
            num_kv_heads,
            total_rows,
            chip_tier=profile.chip_tier,
            is_dual_die=profile.is_dual_die,
            tile_m=tile_m,
        )
    )

    desc = _pack_kv_desc(
        num_q_heads,
        num_kv_heads,
        head_dim,
        quant_len,
        fp16_tail_len,
        q_len,
        page_size,
        group_size,
        scale_val,
        is_bf16,
        causal,
        resolved_splits,
    )
    kv_cap_buf = _pack_u32_vec((resolved_kv_cap,))

    if resolved_splits == 1:
        out_shapes = [(num_kv_heads, total_rows, head_dim), (32,), (32,), (32,), (32,)]
    else:
        out_shapes = [
            (32,),
            (resolved_splits, num_kv_heads, total_rows, head_dim),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
            (resolved_splits, num_kv_heads, total_rows),
        ]
        partial_bytes = (
            resolved_splits * num_kv_heads * total_rows * (head_dim * 4 + 12)
        )
        record_smode_allocation("kv_rot_k5v4_split_partials", partial_bytes)

    if use_decode:
        attend_kernel = _kv_rot_k5v4_decode_kernel(
            head_dim, q_chunk=q_chunk, half_acc=half_acc
        )
        row_tiles = (total_rows + q_chunk - 1) // q_chunk
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                kp_in,
                ks_in,
                kz_in,
                vp_in,
                vs_in,
                vz_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            template=[
                ("HEAD_DIM", head_dim),
                ("Q_CHUNK", q_chunk),
                ("HALF_ACC", half_acc),
            ],
            grid=(num_kv_heads * 128, row_tiles, resolved_splits),
            threadgroup=(128, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    else:
        attend_kernel = _kv_rot_k5v4_attend_kernel(force_simd=force_simd)
        out, partial_o, partial_m, partial_l, partial_nan = attend_kernel(
            inputs=[
                q_u16,
                kp_in,
                ks_in,
                kz_in,
                vp_in,
                vs_in,
                vz_in,
                k_tail_u16,
                v_tail_u16,
                pt_in,
                desc,
                kv_cap_buf,
            ],
            grid=(num_kv_heads * 32, total_rows, resolved_splits),
            threadgroup=(32, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.uint32],
        )
    record_smode_dispatch(1)

    if resolved_splits > 1:
        reduce_kernel = _kv_rot_reduce_kernel(force_simd=force_simd)
        out = reduce_kernel(
            inputs=[partial_o, partial_m, partial_l, partial_nan, desc],
            grid=(num_kv_heads * 32, total_rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(num_kv_heads, total_rows, head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        record_smode_dispatch(1)

    return out.reshape(orig_shape)


# ------------------------------------------- TieredRotKVCache State Container


@dataclass
class TieredRotKVStats:
    """Memory & tiering breakdown for a ``TieredRotKVCache`` instance."""

    total_tokens: int
    quant_len: int
    tail_len: int
    kv_mode: str
    kv_bytes: int
    bf16_equivalent_bytes: int
    compression_ratio: float
    short_turn_lossless_active: bool


class TieredRotKVCache:
    """Tiered BF16-recent + WHT-rotated INT8/K5V4 older KV cache on Metal GPU."""

    def __init__(
        self,
        profile: SModeProfile,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 0,
    ) -> None:
        profile.require_enabled("TieredRotKVCache")
        if profile.kv_mode not in (KV_MODE_ROT_INT8, KV_MODE_ROT_K5V4):
            raise ValueError(
                f"TieredRotKVCache requires kv_mode in {{'rot_int8', 'rot_k5v4'}}, "
                f"got {profile.kv_mode!r} (family={profile.model_family})"
            )
        if head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256, got {head_dim}")

        self.profile = profile
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)

        self.quant_len: int = 0
        self.tail_k: Any | None = None
        self.tail_v: Any | None = None
        self.page_table: Any | None = None

        self.k_rot_i8: Any | None = None
        self.k_scales_f32: Any | None = None
        self.v_rot_u8: Any | None = None
        self.v_scales_f32: Any | None = None

        self.k_packed_5b: Any | None = None
        self.k_scales_f16: Any | None = None
        self.k_zeros_f16: Any | None = None
        self.v_packed_4b: Any | None = None
        self.v_scales_f16: Any | None = None
        self.v_zeros_f16: Any | None = None

    @property
    def tail_len(self) -> int:
        return 0 if self.tail_k is None else int(self.tail_k.shape[1])

    @property
    def total_tokens(self) -> int:
        return self.quant_len + self.tail_len

    def append(self, k_new: Any, v_new: Any) -> None:
        """Append new BF16/FP16 KV ``[Hkv, T_new, D]`` and compress older prefix past crossover."""
        import mlx.core as mx

        if k_new.ndim != 3 or v_new.shape != k_new.shape:
            raise ValueError(f"Expected [Hkv, T, D] KV tensors, got {k_new.shape}, {v_new.shape}")
        if int(k_new.shape[0]) != self.num_kv_heads or int(k_new.shape[2]) != self.head_dim:
            raise ValueError(
                f"KV geometry mismatch: expected ({self.num_kv_heads}, *, {self.head_dim}), "
                f"got {tuple(k_new.shape)}"
            )

        if self.tail_k is None:
            self.tail_k = k_new
            self.tail_v = v_new
        else:
            self.tail_k = mx.concatenate([self.tail_k, k_new], axis=1)
            self.tail_v = mx.concatenate([self.tail_v, v_new], axis=1)

        total = self.total_tokens
        if self.quant_len == 0 and total <= self.profile.kv_crossover_tokens:
            record_smode_short_turn_bypass()
            return

        target_tail = max(0, int(self.profile.kv_tail_tokens))
        overflow = self.tail_len - target_tail
        align = self.page_size if self.page_size > 0 else ROT_TILE_K
        flush_len = (overflow // align) * align if overflow >= align else 0
        if flush_len <= 0:
            return

        k_flush = self.tail_k[:, :flush_len, :]
        v_flush = self.tail_v[:, :flush_len, :]
        self.tail_k = self.tail_k[:, flush_len:, :]
        self.tail_v = self.tail_v[:, flush_len:, :]

        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            ki8, ksc, vu8, vsc = quantize_kv_pages_rot_int8_gpu(k_flush, v_flush, self.profile)
            if self.k_rot_i8 is None:
                self.k_rot_i8, self.k_scales_f32 = ki8, ksc
                self.v_rot_u8, self.v_scales_f32 = vu8, vsc
            else:
                self.k_rot_i8 = mx.concatenate([self.k_rot_i8, ki8], axis=1)
                self.k_scales_f32 = mx.concatenate([self.k_scales_f32, ksc], axis=1)
                self.v_rot_u8 = mx.concatenate([self.v_rot_u8, vu8], axis=1)
                self.v_scales_f32 = mx.concatenate([self.v_scales_f32, vsc], axis=1)
        else:
            kp, ks, kz, vp, vs, vz = quantize_kv_pages_rot_k5v4_gpu(
                k_flush, v_flush, self.profile, group_size=self.profile.kv_group_size
            )
            if self.k_packed_5b is None:
                self.k_packed_5b, self.k_scales_f16, self.k_zeros_f16 = kp, ks, kz
                self.v_packed_4b, self.v_scales_f16, self.v_zeros_f16 = vp, vs, vz
            else:
                self.k_packed_5b = mx.concatenate([self.k_packed_5b, kp], axis=1)
                self.k_scales_f16 = mx.concatenate([self.k_scales_f16, ks], axis=1)
                self.k_zeros_f16 = mx.concatenate([self.k_zeros_f16, kz], axis=1)
                self.v_packed_4b = mx.concatenate([self.v_packed_4b, vp], axis=1)
                self.v_scales_f16 = mx.concatenate([self.v_scales_f16, vs], axis=1)
                self.v_zeros_f16 = mx.concatenate([self.v_zeros_f16, vz], axis=1)

        self.quant_len += flush_len
        if self.page_size > 0:
            num_pages = self.quant_len // self.page_size
            self.page_table = mx.arange(num_pages, dtype=mx.int32)

    def attend(
        self,
        q: Any,
        *,
        softmax_scale: float | None = None,
        causal: bool = True,
        num_splits: int | None = None,
        decode_fast_path: bool = True,
        force_simd: bool = False,
        dot_mode: str = "half4",
        use_nax_int8: bool = False,
    ) -> Any:
        """Attend query ``q [Hq, q_len, D]`` over tiered quantized prefix + lossless BF16/FP16 tail."""
        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            return smode_kv_rot_int8_attention(
                q,
                self.k_rot_i8,
                self.k_scales_f32,
                self.v_rot_u8,
                self.v_scales_f32,
                self.profile,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                quant_len=self.quant_len,
                k_tail=self.tail_k,
                v_tail=self.tail_v,
                page_table=self.page_table,
                page_size=self.page_size,
                softmax_scale=softmax_scale,
                causal=causal,
                num_splits=num_splits,
                decode_fast_path=decode_fast_path,
                force_simd=force_simd,
                dot_mode=dot_mode,
                use_nax_int8=use_nax_int8,
            )

        return smode_kv_rot_k5v4_attention(
            q,
            self.k_packed_5b,
            self.k_scales_f16,
            self.k_zeros_f16,
            self.v_packed_4b,
            self.v_scales_f16,
            self.v_zeros_f16,
            self.profile,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            quant_len=self.quant_len,
            k_tail=self.tail_k,
            v_tail=self.tail_v,
            page_table=self.page_table,
            page_size=self.page_size,
            group_size=self.profile.kv_group_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=num_splits,
            decode_fast_path=decode_fast_path,
            force_simd=force_simd,
        )

    def stats(self) -> TieredRotKVStats:
        """Compute exact memory footprint & compression ratio vs BF16 KV."""
        tail_bytes = self.num_kv_heads * self.tail_len * self.head_dim * 4
        if self.profile.kv_mode == KV_MODE_ROT_INT8:
            quant_bytes = self.num_kv_heads * self.quant_len * (self.head_dim * 2 + 8)
        else:
            k_words = (self.head_dim * 5) // 32
            v_words = (self.head_dim * 4) // 32
            ng = self.head_dim // self.profile.kv_group_size
            quant_bytes = self.num_kv_heads * self.quant_len * (k_words * 4 + v_words * 4 + ng * 8)

        total_bytes = quant_bytes + tail_bytes
        bf16_bytes = self.num_kv_heads * self.total_tokens * self.head_dim * 4
        ratio = float(bf16_bytes) / float(max(1, total_bytes)) if bf16_bytes > 0 else 1.0
        return TieredRotKVStats(
            total_tokens=self.total_tokens,
            quant_len=self.quant_len,
            tail_len=self.tail_len,
            kv_mode=self.profile.kv_mode,
            kv_bytes=total_bytes,
            bf16_equivalent_bytes=bf16_bytes,
            compression_ratio=ratio,
            short_turn_lossless_active=(self.quant_len == 0),
        )


def reset_kv_tiered_rot_caches() -> None:
    """Clear compiled kernel caches (for clean test isolation)."""
    _kv_quant_rot_int8_kernel.cache_clear()
    _kv_quant_rot_k5v4_kernel.cache_clear()
    _kv_rot_int8_decode_kernel.cache_clear()
    _kv_rot_int8_nax_kernel.cache_clear()
    _kv_rot_k5v4_decode_kernel.cache_clear()
    _kv_rot_int8_attend_kernel.cache_clear()
    _kv_rot_k5v4_attend_kernel.cache_clear()
    _kv_rot_reduce_kernel.cache_clear()
    _pack_kv_desc.cache_clear()
    _pack_u32_vec.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "DECODE_Q_CHUNK",
    "ROT_TILE_K",
    "ROT_TILE_M",
    "TieredRotKVCache",
    "TieredRotKVStats",
    "quantize_kv_pages_rot_int8_gpu",
    "quantize_kv_pages_rot_k5v4_gpu",
    "reset_kv_tiered_rot_caches",
    "smode_kv_rot_int8_attention",
    "smode_kv_rot_int8_nax_attention",
    "smode_kv_rot_k5v4_attention",
]
