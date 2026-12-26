# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Class-C Clean-Room Pure-Metal Fused Dense SwiGLU MLP.

Pure-Metal affine kernels (zero private MLX header dependencies) covering
Qwen 4B, 9B, 27B, and Qwen4 Dense (``H in [2048..5120]``, ``I in [6144..17408]``,
``bits in {4, 5, 6, 8}``, ``group_size in {32, 64}``, ``dtype in {float16, bfloat16}``):

1. ``dense_gate_up_swiglu``: fused ``silu(gate(x)) * up(x)`` in ONE launch
   (when ``split_k == 1``), streaming up to 8 verify rows over a single weight
   load in decode/verify GEMV mode and using M5 NAX/MPP or M1-M4 SIMD 32x64x32
   tiled panels (<= 18 KiB TG) for prefill/wide batches.
2. ``dense_down_residual``: fused ``down(h) + residual`` in ONE launch
   (when ``split_k == 1``), with matching decode/verify multi-row GEMV and
   M5 NAX/MPP or M1-M4 SIMD tiled panel paths.
3. Runtime lock-free ``split_k`` (zero cross-die global atomics) auto-scaled
   from device GPU core count to saturate M5 Ultra's dual-die 1.2 TB/s fabric.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx.kernels import launch_cuts
from mtplx.kernels.v3_affine_panel import (
    V3DeviceProfile,
    _dtype_tag,
    _load_v3_common_header,
    _v3_preamble,
    detect_device_profile,
    select_split_k,
    supports_simdgroup_bfloat8x8,
)
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "v3_dense_mlp"

SUPPORTED_BITS = (4, 5, 6, 8)
SUPPORTED_GROUP_SIZES = (32, 64)
SUPPORTED_DTYPES = (mx.float16, mx.bfloat16)

_DENSE_PANEL_TG = _METAL["_DENSE_PANEL_TG"]

_DENSE_DESC_ONLY = _METAL["_DENSE_DESC_ONLY"]


# ---------------------------------------------------------------------------
# Kernel 1: Multi-Row Vectorized Decode/Verify Gate+Up+SwiGLU GEMV (split_k>=1)
# ---------------------------------------------------------------------------

_GEMV_GATE_UP_SWIGLU_BODY = _METAL["_GEMV_GATE_UP_SWIGLU_BODY"]


# ---------------------------------------------------------------------------
# Kernel 2: Multi-Row Coalesced 32-Lane-Per-Channel Down+Residual GEMV
# ---------------------------------------------------------------------------

_GEMV_DOWN_RESIDUAL_BODY = _METAL["_GEMV_DOWN_RESIDUAL_BODY"]


# ---------------------------------------------------------------------------
# Kernel 3 & 4: Tiled 32x64x32 Panel Dense Gate+Up+SwiGLU & Down+Residual
#   - M5 NAX/MPP (4.6 KiB TG) AND M1-M4 SIMD (7.6 KiB TG), both <= 18 KiB!
# ---------------------------------------------------------------------------

_PANEL_DENSE_GATE_UP_BODY = _METAL["_PANEL_DENSE_GATE_UP_BODY"]

_PANEL_DENSE_DOWN_BODY = _METAL["_PANEL_DENSE_DOWN_BODY"]


# ---------------------------------------------------------------------------
# Lock-Free Split-K Reducers (Zero Cross-Die Atomics)
# ---------------------------------------------------------------------------

_DENSE_SWIGLU_REDUCE_BODY = _METAL["_DENSE_SWIGLU_REDUCE_BODY"]

_DENSE_DOWN_REDUCE_BODY = _METAL["_DENSE_DOWN_REDUCE_BODY"]


# ---------------------------------------------------------------------------
# Cached Kernel Registry
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _gemv_gate_up_kernel(dtype: mx.Dtype, bits: int, gs: int, rows_tile: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{bits}_g{gs}_r{rows_tile}_sp{split_out}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_gemv_swiglu_{tag}",
        input_names=["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_GEMV_GATE_UP_SWIGLU_BODY,
    )


@lru_cache(maxsize=128)
def _gemv_down_kernel(dtype: mx.Dtype, bits: int, gs: int, rows_tile: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{bits}_g{gs}_r{rows_tile}_sp{split_out}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_gemv_down_{tag}",
        input_names=["x", "down_w", "down_s", "down_b", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_GEMV_DOWN_RESIDUAL_BODY,
    )


@lru_cache(maxsize=64)
def _panel_gate_up_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{split_out}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _DENSE_PANEL_TG
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_panel_swiglu_{tag}",
        input_names=["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_PANEL_DENSE_GATE_UP_BODY,
    )


@lru_cache(maxsize=64)
def _panel_down_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{split_out}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _DENSE_PANEL_TG
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_panel_down_{tag}",
        input_names=["x", "down_w", "down_s", "down_b", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_PANEL_DENSE_DOWN_BODY,
    )


@lru_cache(maxsize=8)
def _dense_swiglu_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_swiglu_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["partials", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_DENSE_SWIGLU_REDUCE_BODY,
    )


@lru_cache(maxsize=8)
def _dense_down_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_down_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["partials", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_DENSE_DOWN_REDUCE_BODY,
    )


@lru_cache(maxsize=256)
def _make_dense_desc(m: int, k: int, n: int, bits: int, gs: int, split_k: int, flags: int = 0) -> mx.array:
    return mx.array([int(m), int(k), int(n), int(bits), int(gs), int(split_k), int(flags), 0], dtype=mx.uint32)


@lru_cache(maxsize=4)
def _dummy_res_buf(dtype: mx.Dtype) -> mx.array:
    return mx.zeros((1,), dtype=dtype)


def _validate_dense_args(dtype: mx.Dtype, bits: int, group_size: int, k_dim: int) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"v3_dense_mlp supports float16/bfloat16, got {dtype}")
    if int(bits) not in SUPPORTED_BITS:
        raise ValueError(f"v3_dense_mlp supports bits in {SUPPORTED_BITS}, got {bits}")
    if int(group_size) not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"v3_dense_mlp supports group_size in {SUPPORTED_GROUP_SIZES}, got {group_size}")
    if int(k_dim) % int(group_size) != 0:
        raise ValueError(f"k_dim ({k_dim}) must be divisible by group_size ({group_size})")


def _unpack_linear(mod_or_tuple: Any) -> tuple[mx.array, mx.array, mx.array, int, int]:
    if isinstance(mod_or_tuple, tuple):
        if len(mod_or_tuple) == 5:
            return mod_or_tuple
        raise TypeError("Expected (weight, scales, biases, bits, group_size) tuple or QuantizedLinear")
    return (
        mod_or_tuple.weight,
        mod_or_tuple.scales,
        mod_or_tuple.biases,
        int(mod_or_tuple.bits),
        int(mod_or_tuple.group_size),
    )


# ---------------------------------------------------------------------------
# Public High-Level Pure-Metal Dense SwiGLU MLP APIs
# ---------------------------------------------------------------------------


def dense_gate_up_swiglu(
    x: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal ``silu(gate(x)) * up(x)`` for affine quantized dense MLP."""
    dtype = x.dtype
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    k_dim = int(x.shape[-1])
    n_dim = int(gate_w.shape[0])
    m_rows = int(x.size // k_dim)
    _validate_dense_args(dtype, bits, group_size, k_dim)

    # Avoid explicit mx.contiguous(): MLX emits a spurious g1_copy even on
    # already row-contiguous arrays whenever a recycled Metal buffer has >16 KiB
    # trailing slack (e.g. 61,440 B GDN conv_state recycled for (4, 5120) BF16
    # = 40,960 B), causing ReplaySite signature_unstable refusals. All dense
    # Metal kernels below use mx.fast.metal_kernel's default
    # ensure_row_contiguous=True, which copies genuinely strided views safely.
    x_2d = x.reshape(m_rows, k_dim)
    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = k_dim // int(group_size)
    use_panel = (mode == "panel") or (mode == "auto" and m_rows > 8)

    if not use_panel:
        rows_tile = min(m_rows, 8)
        m_blocks = (m_rows + rows_tile - 1) // rows_tile
        n_blocks = (n_dim + 3) // 4
        eff_split_k = select_split_k(
            n_blocks * m_blocks,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k)
        grid = (n_blocks * 128, m_blocks, eff_split_k)
        if eff_split_k == 1:
            out_2d = _gemv_gate_up_kernel(dtype, int(bits), int(group_size), rows_tile, 0)(
                inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_rows, n_dim)],
                output_dtypes=[dtype],
            )[0]
            return out_2d.reshape(*lead_shape, n_dim)

        partials = _gemv_gate_up_kernel(dtype, int(bits), int(group_size), rows_tile, 1)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(eff_split_k, m_rows, 2, n_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((n_dim + 63) // 64) * 64
        out_2d = _dense_swiglu_reduce_kernel(dtype)(
            inputs=[partials, desc],
            grid=(red_x, m_rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    n_tiles = (n_dim + 63) // 64
    m_tiles = (m_rows + 31) // 32
    eff_split_k = select_split_k(
        n_tiles * m_tiles,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )
    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k)
    grid = (n_tiles * 128, m_tiles, eff_split_k)
    if eff_split_k == 1:
        out_2d = _panel_gate_up_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    partials = _panel_gate_up_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, m_rows, 2, n_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((n_dim + 63) // 64) * 64
    out_2d = _dense_swiglu_reduce_kernel(dtype)(
        inputs=[partials, desc],
        grid=(red_x, m_rows, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_2d.reshape(*lead_shape, n_dim)


def dense_down_residual(
    x: mx.array,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array,
    residual: mx.array | None = None,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal ``down(x) + residual`` for affine quantized dense MLP."""
    dtype = x.dtype
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    k_dim = int(x.shape[-1])
    n_dim = int(down_w.shape[0])
    m_rows = int(x.size // k_dim)
    _validate_dense_args(dtype, bits, group_size, k_dim)

    # Same as dense_gate_up_swiglu: avoid explicit mx.contiguous() buffer-slack copies.
    x_2d = x.reshape(m_rows, k_dim)
    has_res = residual is not None
    if has_res:
        res_cast = residual if residual.dtype == dtype else residual.astype(dtype)
        res_buf = res_cast.reshape(m_rows, n_dim)
    else:
        res_buf = _dummy_res_buf(dtype)
    flags = 1 if has_res else 0

    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = k_dim // int(group_size)
    use_panel = (mode == "panel") or (mode == "auto" and m_rows > 8)

    if not use_panel:
        rows_tile = min(m_rows, 8)
        m_blocks = (m_rows + rows_tile - 1) // rows_tile
        n_blocks = (n_dim + 7) // 8
        eff_split_k = select_split_k(
            n_blocks * m_blocks,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k, flags=flags)
        grid = (n_blocks * 128, m_blocks, eff_split_k)
        if eff_split_k == 1:
            out_2d = _gemv_down_kernel(dtype, int(bits), int(group_size), rows_tile, 0)(
                inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_rows, n_dim)],
                output_dtypes=[dtype],
            )[0]
            return out_2d.reshape(*lead_shape, n_dim)

        partials = _gemv_down_kernel(dtype, int(bits), int(group_size), rows_tile, 1)(
            inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(eff_split_k, m_rows, n_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((n_dim + 63) // 64) * 64
        out_2d = _dense_down_reduce_kernel(dtype)(
            inputs=[partials, res_buf, desc],
            grid=(red_x, m_rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    n_tiles = (n_dim + 63) // 64
    m_tiles = (m_rows + 31) // 32
    eff_split_k = select_split_k(
        n_tiles * m_tiles,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )
    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k, flags=flags)
    grid = (n_tiles * 128, m_tiles, eff_split_k)
    if eff_split_k == 1:
        out_2d = _panel_down_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    partials = _panel_down_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, m_rows, n_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((n_dim + 63) // 64) * 64
    out_2d = _dense_down_reduce_kernel(dtype)(
        inputs=[partials, res_buf, desc],
        grid=(red_x, m_rows, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_2d.reshape(*lead_shape, n_dim)


def dense_mlp_forward(
    x: mx.array,
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
    residual: mx.array | None = None,
    *,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Full dense SwiGLU MLP + optional residual add in 2 pure-Metal launches (``split_k == 1``)."""
    gw, gs, gb, g_bits, g_group = _unpack_linear(gate_proj)
    uw, us, ub, u_bits, u_group = _unpack_linear(up_proj)
    dw, ds, db, d_bits, d_group = _unpack_linear(down_proj)
    if (g_bits, g_group) != (u_bits, u_group):
        raise ValueError(f"gate_proj ({g_bits}-bit/g{g_group}) and up_proj ({u_bits}-bit/g{u_group}) packings differ")

    hidden = dense_gate_up_swiglu(
        x,
        gw,
        gs,
        gb,
        uw,
        us,
        ub,
        bits=g_bits,
        group_size=g_group,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )
    out = dense_down_residual(
        hidden,
        dw,
        ds,
        db,
        residual=residual,
        bits=d_bits,
        group_size=d_group,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )
    launch_cuts.engaged(CUT)
    return out


def _probe_v3_dense_mlp() -> str | None:
    """Real 1-tile compile+eval parity probe across GEMV and panel dense MLP paths."""
    import mlx.nn as nn

    try:
        _load_v3_common_header()
        m, k_dim, inter = 4, 64, 64
        bits, gs = 4, 32
        keys = mx.random.split(mx.random.key(6302), 5)
        gate_f = mx.random.normal((inter, k_dim), key=keys[0]) * 0.25
        up_f = mx.random.normal((inter, k_dim), key=keys[1]) * 0.25
        down_f = mx.random.normal((k_dim, inter), key=keys[2]) * 0.25
        x_f = mx.random.normal((m, k_dim), key=keys[3]) * 0.5
        res_f = mx.random.normal((m, k_dim), key=keys[4]) * 0.25

        for dtype in SUPPORTED_DTYPES:
            gw, gs_a, gb = mx.quantize(gate_f.astype(dtype), group_size=gs, bits=bits)
            uw, us_a, ub = mx.quantize(up_f.astype(dtype), group_size=gs, bits=bits)
            dw, ds_a, db = mx.quantize(down_f.astype(dtype), group_size=gs, bits=bits)
            x_d = x_f.astype(dtype)
            res_d = res_f.astype(dtype)
            g_ref = mx.quantized_matmul(x_d, gw, gs_a, gb, transpose=True, group_size=gs, bits=bits, mode="affine")
            u_ref = mx.quantized_matmul(x_d, uw, us_a, ub, transpose=True, group_size=gs, bits=bits, mode="affine")
            h_ref = (nn.silu(g_ref) * u_ref).astype(dtype)
            want = (
                mx.quantized_matmul(h_ref, dw, ds_a, db, transpose=True, group_size=gs, bits=bits, mode="affine")
                + res_d
            ).astype(dtype)
            for mode in ("decode", "panel"):
                got = dense_mlp_forward(
                    x_d,
                    (gw, gs_a, gb, bits, gs),
                    (uw, us_a, ub, bits, gs),
                    (dw, ds_a, db, bits, gs),
                    residual=res_d,
                    mode=mode,
                    split_k=1,
                )
                mx.eval(want, got)
                if not bool(mx.all(mx.isfinite(got)).item()):
                    return f"v3_dense_mlp probe non-finite output ({dtype}, {mode})"
                diff = float(mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item())
                if diff > 0.125:
                    return f"v3_dense_mlp probe parity error={diff:.4g} ({dtype}, {mode})"
        return None
    except Exception as exc:
        return f"v3 dense MLP probe failed: {type(exc).__name__}: {exc}"


launch_cuts.register(
    CUT,
    "C",
    "clean-room pure-Metal fused dense SwiGLU MLP + residual (M5 MPP & M1-M4 SIMD, M5 Ultra split-K)",
    _probe_v3_dense_mlp,
)

__all__ = [
    "CUT",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUP_SIZES",
    "dense_down_residual",
    "dense_gate_up_swiglu",
    "dense_mlp_forward",
]
