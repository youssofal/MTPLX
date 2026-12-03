# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: Block-32 Dv-Axis GatedDeltaNet State Compression.

Wires ``native/kernels/v3/mtplx_smode_gdn_dv.metal`` directly on Metal GPU via
MLX custom Metal kernels for MTPLX's canonical ``[B, Hv, Dv, Dk]`` recurrent
state layout:
  - Quantization blocks are strictly 32 consecutive VALUE indices at each fixed
    key channel ``k``: ``S[b, h, v0:v0+32, k]`` (stride = ``Dk`` in memory,
    NEVER contiguous ``Dk`` — eliminates multi-channel key anisotropy error!).
  - Supports INT8 (``SMODE_STANDARD``) and packed INT4 (``SMODE_EXTREME``)
    across FP32, BF16, and FP16 states, with IEEE-754 NaN block isolation.
  - Zero Metal pipelines compiled and zero bytes allocated when S-Mode is OFF.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import struct
from typing import Any

import numpy as np

from mtplx.smode.profile import (
    SModeProfile,
    extract_v3_metal_kernel,
    record_smode_allocation,
    record_smode_dispatch,
    record_smode_pipeline,
)

GDN_DV_BLOCK_SIZE: int = 32
GDN_DK_TILE: int = 16


@dataclass(frozen=True)
class GdnDvCompressedState:
    """Block-32 Dv-axis quantized GDN recurrent state on Metal GPU."""

    q_data: Any  # mx.array: int8 [B, Hv, Dv, Dk] (bits=8) or uint8 [B, Hv, Dv//2, Dk] (bits=4)
    scales: Any  # mx.array: float32 [B, Hv, Dv//32, Dk]
    shape: tuple[int, int, int, int]
    bits: int
    state_dtype_code: int  # 0=fp32, 1=bf16, 2=fp16
    profile_digest: str

    @property
    def compressed_bytes(self) -> int:
        b, hv, dv, dk = self.shape
        q_bytes = (b * hv * dv * dk) if self.bits == 8 else (b * hv * (dv // 2) * dk)
        scale_bytes = b * hv * (dv // GDN_DV_BLOCK_SIZE) * dk * 4
        return int(q_bytes + scale_bytes)

    @property
    def uncompressed_bytes(self) -> int:
        b, hv, dv, dk = self.shape
        elem_bytes = 4 if self.state_dtype_code == 0 else 2
        return int(b * hv * dv * dk * elem_bytes)

    @property
    def compression_ratio(self) -> float:
        return float(self.uncompressed_bytes) / float(max(1, self.compressed_bytes))


@lru_cache(maxsize=4)
def _dummy_buffers():
    import mlx.core as mx

    # >= 32 elements non-broadcast ensures MLX binds as `device` address space.
    return {
        "f32": mx.array(np.zeros(32, dtype=np.float32)),
        "u16": mx.array(np.zeros(32, dtype=np.uint16)),
        "i8": mx.array(np.zeros(32, dtype=np.int8)),
        "u8": mx.array(np.zeros(32, dtype=np.uint8)),
    }


@lru_cache(maxsize=4)
def _gdn_dv_quant_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_gdn_dv.metal",
        "mtplx_smode_gdn_dv_quant",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_gdn_dv_quant_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeGdnDvDesc desc = *reinterpret_cast<const device MtplxSmodeGdnDvDesc*>(desc_u32);
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["s_in_f32", "s_in_16", "desc_u32"],
        output_names=["q_out_i8", "q_out_4b", "scales_out"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _gdn_dv_dequant_kernel(force_simd: bool = False):
    import mlx.core as mx

    hdr, body = extract_v3_metal_kernel(
        "mtplx_smode_gdn_dv.metal",
        "mtplx_smode_gdn_dv_dequant",
        force_simd=force_simd,
    )
    tag = "simd" if force_simd else "mpp"
    name = f"mtplx_smode_gdn_dv_dequant_{tag}"
    record_smode_pipeline(name)
    preamble = """
    const MtplxSmodeGdnDvDesc desc = *reinterpret_cast<const device MtplxSmodeGdnDvDesc*>(desc_u32);
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q_in_i8", "q_in_4b", "scales_in", "desc_u32"],
        output_names=["s_out_f32", "s_out_16"],
        header=hdr,
        source=preamble + body,
        ensure_row_contiguous=True,
    )


def _state_dtype_code(arr: Any) -> int:
    import mlx.core as mx

    if arr.dtype == mx.float32:
        return 0
    if arr.dtype == mx.bfloat16:
        return 1
    if arr.dtype == mx.float16:
        return 2
    raise TypeError(f"GDN state must be float32, bfloat16, or float16; got {arr.dtype}")


def _pack_gdn_desc(
    b: int,
    hv: int,
    dv: int,
    dk: int,
    bits: int,
    state_dtype: int,
) -> Any:
    import mlx.core as mx

    # Pack 8 uint32 descriptor fields + 8 pad uint32s (= 64B >= device threshold).
    raw = struct.pack(
        "<16I",
        int(b),
        int(hv),
        int(dv),
        int(dk),
        int(bits),
        int(state_dtype),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    return mx.array(np.frombuffer(raw, dtype=np.uint32).copy())


def quantize_gdn_state_dv(
    state: Any,
    profile: SModeProfile,
    *,
    bits: int | None = None,
    force_simd: bool = False,
) -> GdnDvCompressedState:
    """Quantize GDN recurrent state ``S[B, Hv, Dv, Dk]`` strictly along Dv (block-32) on Metal GPU."""
    profile.require_enabled("gdn_state_dv.quantize")
    q_bits = int(bits) if bits is not None else int(profile.gdn_state_bits)
    if q_bits not in (4, 8):
        raise ValueError(
            f"GDN Dv compression requires bits in {{4, 8}}, got {q_bits} "
            f"(profile.gdn_state_bits={profile.gdn_state_bits})"
        )

    import mlx.core as mx

    if state.ndim != 4:
        raise ValueError(f"GDN state must have shape [B, Hv, Dv, Dk], got {tuple(state.shape)}")
    b, hv, dv, dk = (int(x) for x in state.shape)
    if dv <= 0 or (dv % GDN_DV_BLOCK_SIZE) != 0:
        raise ValueError(f"Dv must be a positive multiple of 32, got {dv}")
    if dk <= 0:
        raise ValueError(f"Dk must be positive, got {dk}")

    dtype_code = _state_dtype_code(state)
    dummies = _dummy_buffers()
    if dtype_code == 0:
        s_in_f32 = state
        s_in_16 = dummies["u16"]
    else:
        s_in_f32 = dummies["f32"]
        s_in_16 = state.view(mx.uint16)

    desc = _pack_gdn_desc(b, hv, dv, dk, q_bits, dtype_code)
    kernel = _gdn_dv_quant_kernel(force_simd=force_simd)

    grid = (
        b * hv * 128,
        dv // GDN_DV_BLOCK_SIZE,
        (dk + GDN_DK_TILE - 1) // GDN_DK_TILE,
    )
    out_i8_shape = (b, hv, dv, dk) if q_bits == 8 else (32,)
    out_4b_shape = (b, hv, dv // 2, dk) if q_bits == 4 else (32,)
    scales_shape = (b, hv, dv // GDN_DV_BLOCK_SIZE, dk)

    q_out_i8, q_out_4b, scales_out = kernel(
        inputs=[s_in_f32, s_in_16, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[out_i8_shape, out_4b_shape, scales_shape],
        output_dtypes=[mx.int8, mx.uint8, mx.float32],
    )
    record_smode_dispatch(1)

    compressed = GdnDvCompressedState(
        q_data=q_out_i8 if q_bits == 8 else q_out_4b,
        scales=scales_out,
        shape=(b, hv, dv, dk),
        bits=q_bits,
        state_dtype_code=dtype_code,
        profile_digest=profile.profile_digest,
    )
    record_smode_allocation("gdn_state_dv", compressed.compressed_bytes)
    return compressed


def dequantize_gdn_state_dv(
    compressed: GdnDvCompressedState,
    profile: SModeProfile,
    *,
    force_simd: bool = False,
) -> Any:
    """Dequantize a ``GdnDvCompressedState`` back to ``[B, Hv, Dv, Dk]`` on Metal GPU."""
    profile.require_enabled("gdn_state_dv.dequantize")
    import mlx.core as mx

    b, hv, dv, dk = compressed.shape
    dummies = _dummy_buffers()
    q_in_i8 = compressed.q_data if compressed.bits == 8 else dummies["i8"]
    q_in_4b = compressed.q_data if compressed.bits == 4 else dummies["u8"]
    desc = _pack_gdn_desc(b, hv, dv, dk, compressed.bits, compressed.state_dtype_code)

    kernel = _gdn_dv_dequant_kernel(force_simd=force_simd)
    grid = (
        b * hv * 128,
        dv // GDN_DV_BLOCK_SIZE,
        (dk + GDN_DK_TILE - 1) // GDN_DK_TILE,
    )
    f32_shape = (b, hv, dv, dk) if compressed.state_dtype_code == 0 else (32,)
    u16_shape = (b, hv, dv, dk) if compressed.state_dtype_code != 0 else (32,)

    s_out_f32, s_out_16 = kernel(
        inputs=[q_in_i8, q_in_4b, compressed.scales, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[f32_shape, u16_shape],
        output_dtypes=[mx.float32, mx.uint16],
    )
    record_smode_dispatch(1)

    if compressed.state_dtype_code == 0:
        return s_out_f32
    if compressed.state_dtype_code == 1:
        return s_out_16.view(mx.bfloat16)
    return s_out_16.view(mx.float16)


def reset_gdn_dv_caches() -> None:
    """Clear compiled kernel cache (for clean test isolation)."""
    _gdn_dv_quant_kernel.cache_clear()
    _gdn_dv_dequant_kernel.cache_clear()
    _dummy_buffers.cache_clear()


__all__ = [
    "GDN_DK_TILE",
    "GDN_DV_BLOCK_SIZE",
    "GdnDvCompressedState",
    "dequantize_gdn_state_dv",
    "quantize_gdn_state_dv",
    "reset_gdn_dv_caches",
]
