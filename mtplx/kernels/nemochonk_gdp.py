# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal V3 Kernels for Mistral 5 Nano GDP (H=3) & 3-Stream Wide Residual.

Wraps ``native/kernels/v3/nemochonk_gdp.metal`` through ``mx.fast.metal_kernel``
with a single source of truth (zero duplicated shader math, zero Python hot loops):

  - :func:`gdp_gates`: single-launch FP32 softplus decay & sigmoid beta gates.
  - :func:`gdp_conv_silu_split`: fused 4-tap causal conv1d + SiLU + Q/K/V split
    with contiguous ``conv_state_out`` (preventing MLX view-retention OOM) and
    optional ``conv_history`` capture for O(1) rollback.
  - :func:`gdp_householder_h3`: single-decay + H=3 strictly ordered Householder
    updates ``S <- S + beta * (v - S k) k^T``, scaled ``q`` read strictly after
    update 3, and optional per-token snapshot capture.
  - :func:`gdp_rollback_o1`: single-launch O(1) rollback of both FP32 state ``S``
    and contiguous ``conv_state`` across batched lanes.
  - :func:`gdp_gated_norm`: Mamba2 output SiLU gate THEN grouped RMSNorm.
  - :func:`gdp_fused_step`: 6-in-1 packed projection end-to-end GDP step.
  - :func:`wide_residual_read_norm`, :func:`wide_residual_read2_norm`,
    :func:`wide_residual_write`, :func:`wide_residual_write_read_norm`: fused
    3-stream wide-residual read/write with independent sigmoid read factors and
    learned retention.
"""

from __future__ import annotations

import math
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

__all__ = [
    "gdp_conv_silu_split",
    "gdp_fused_step",
    "gdp_gated_norm",
    "gdp_gates",
    "gdp_householder_h3",
    "gdp_rollback_o1",
    "reset_route_counters",
    "route_counters",
    "shader_path",
    "wide_residual_read2_norm",
    "wide_residual_read_norm",
    "wide_residual_write",
    "wide_residual_write_read_norm",
]

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "nemochonk_gdp.metal").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)
_STANDALONE_MARKER = "// --- MTPLX_STANDALONE_ENTRY_POINTS ---"

_CONV_TOKENS = 16  # kConvTokens of the shader
_RECURRENCE_ROWS = 4  # kRecurrenceRows of the shader

_ROUTE_COUNTERS: dict[str, int] = {
    "gdp_gates": 0,
    "gdp_conv_silu_split": 0,
    "gdp_householder_h3": 0,
    "gdp_recurrence": 0,
    "gdp_rollback_o1": 0,
    "gdp_gated_norm": 0,
    "gdp_fused_step": 0,
    "gdp_verify": 0,
    "wide_residual_read_norm": 0,
    "wide_residual_read2_norm": 0,
    "wide_residual_write": 0,
    "wide_residual_write_read_norm": 0,
    "wide_residual_write_read2_norm": 0,
}


def shader_path() -> Path:
    """Return canonical path to ``native/kernels/v3/nemochonk_gdp.metal``."""
    return _V3_SHADER_DIR / "nemochonk_gdp.metal"


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for Nemochonk GDP/wide-residual kernels."""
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


def _as_f32(arr: mx.array) -> mx.array:
    return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)


@lru_cache(maxsize=1)
def _load_gdp_header() -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    metal_path = _V3_SHADER_DIR / "nemochonk_gdp.metal"
    if not common_path.is_file():
        raise FileNotFoundError(f"Missing v3 common header: {common_path}")
    if not metal_path.is_file():
        raise FileNotFoundError(f"Missing Nemochonk GDP shader: {metal_path}")
    common_src = common_path.read_text(encoding="utf-8")
    metal_src = metal_path.read_text(encoding="utf-8")
    idx = metal_src.find(_STANDALONE_MARKER)
    if idx < 0:
        raise RuntimeError(f"Missing standalone marker in {metal_path}")
    impl_src = metal_src[:idx].replace('#include "mtplx_v3_common.h"', "")
    return common_src + "\n" + impl_src


@lru_cache(maxsize=1)
def _kernel_gdp_gates():
    return mx.fast.metal_kernel(
        name="nc_gdp_gates",
        input_names=["decay_logits", "beta_logits", "a_log", "dt_bias", "params"],
        output_names=["decay_out", "beta_out"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::GdpGatesDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.H = params[3];
          desc.has_lower_bound = params[4];
          desc.lower_bound_bits = params[5];
          desc.io_is_bf16 = params[6];
          desc.decay_stride_t = params[7];
          desc.decay_offset = params[8];
          desc.beta_stride_t = params[9];
          desc.beta_offset = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_gates_impl(
              decay_logits, beta_logits, a_log, dt_bias,
              decay_out, beta_out, desc, thread_position_in_grid.x);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_conv_split():
    return mx.fast.metal_kernel(
        name="nc_gdp_conv_silu_split",
        input_names=["packed_in", "conv_state_in", "conv_weight", "params"],
        output_names=["q_out", "k_out", "v_out", "conv_state_out", "conv_history"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::GdpConvSplitDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hk = params[2];
          desc.Hv = params[3];
          desc.Dk = params[4];
          desc.Dv = params[5];
          desc.H = params[6];
          desc.conv_k = params[7];
          desc.in_stride_t = params[8];
          desc.io_is_bf16 = params[9];
          desc.flags = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_conv_silu_split_impl(
              packed_in, conv_state_in, conv_weight,
              q_out, k_out, v_out, conv_state_out, conv_history,
              desc, thread_position_in_grid);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_householder_h3():
    return mx.fast.metal_kernel(
        name="nc_gdp_householder_h3",
        input_names=["s_in", "q_buf", "k_buf", "v_buf", "decay_buf", "beta_buf", "params"],
        output_names=["y_out", "s_out", "state_snapshots"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::GdpStepDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.Hk = params[3];
          desc.Dv = params[4];
          desc.Dk = params[5];
          desc.H = params[6];
          desc.flags = params[7];
          desc.l2_eps_bits = params[8];
          desc.q_scale_bits = params[9];
          desc.io_is_bf16 = params[10];
          desc._pad0 = 0u;
          nemochonk_gdp::gdp_householder_h3_impl(
              s_in, q_buf, k_buf, v_buf, decay_buf, beta_buf,
              y_out, s_out, state_snapshots, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_token_keys():
    return mx.fast.metal_kernel(
        name="nc_gdp_token_keys",
        input_names=["q", "k", "decay", "beta", "eps_scale"],
        output_names=["keys"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::gdp_token_keys_impl<BF>(
              q, k, decay, beta, reinterpret_cast<device nemochonk_gdp::GdpTokenKeys*>(keys),
              eps_scale[0], eps_scale[1], threadgroup_position_in_grid.x, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_recurrence():
    return mx.fast.metal_kernel(
        name="nc_gdp_recurrence",
        input_names=["s_in", "q", "k", "v", "keys"],
        output_names=["y", "s_out"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::gdp_recurrence_impl<BF, DV>(
              s_in, q, k, v, reinterpret_cast<const device nemochonk_gdp::GdpTokenKeys*>(keys), y, s_out,
              v_shape[2], v_shape[1], threadgroup_position_in_grid.xy,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_rollback_o1():
    return mx.fast.metal_kernel(
        name="nc_gdp_rollback_o1",
        input_names=["state_snapshots", "conv_history", "n_accepted_buf", "params"],
        output_names=["s_out", "conv_out"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::GdpRollbackDesc desc;
          desc.B = params[0];
          desc.T_snap = params[1];
          desc.s_elem_count = params[2];
          desc.conv_state_len = params[3];
          desc.conv_channels = params[4];
          desc.has_conv = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::gdp_rollback_o1_impl(
              state_snapshots, conv_history, n_accepted_buf,
              s_out, conv_out, desc,
              uint2(thread_position_in_grid.x, thread_position_in_grid.y));
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gdp_gated_norm():
    return mx.fast.metal_kernel(
        name="nc_gdp_gated_norm",
        input_names=["y_in", "gate_in", "norm_weight", "params"],
        output_names=["out"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::GdpGatedNormDesc desc;
          desc.B = params[0];
          desc.T = params[1];
          desc.Hv = params[2];
          desc.Dv = params[3];
          desc.eps_bits = params[4];
          desc.io_is_bf16 = params[5];
          desc.gate_stride_t = params[6];
          desc.gate_offset = params[7];
          nemochonk_gdp::gdp_gated_norm_impl(
              y_in, gate_in, norm_weight, out, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=2)
def _kernel_gdp_verify(rotate: bool = False):
    return mx.fast.metal_kernel(
        name="nc_gdp_verify",
        input_names=[
            "proj", "gates", "a_log", "dt_bias", "weights", "conv_in", "norm", "s_in", "params",
        ] + (["signs"] if rotate else []),
        output_names=["out", "conv_out", "s_out", "history", "snapshots"],
        header=_load_gdp_header(),
        source=f"""
          threadgroup nemochonk_gdp::GdpVerifyRow rows[6];
          nemochonk_gdp::gdp_verify_impl(
              proj, gates, a_log, dt_bias, weights, conv_in, norm, s_in, params,
              out, conv_out, s_out, history, snapshots, rows, IO_BF16, CAPTURE,
              threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup, {"signs" if rotate else "nullptr"});
        """,
    )


@lru_cache(maxsize=1)
def _kernel_wide_read_norm():
    return mx.fast.metal_kernel(
        name="nc_wide_residual_read_norm",
        input_names=["x_streams", "read_logit", "norm_weight", "params"],
        output_names=["out"],
        header=_load_gdp_header(),
        source="""
          threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualReadDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.eps_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::wide_residual_read_norm_impl(
              tg_sg_sum, x_streams, read_logit, norm_weight, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_wide_read2_norm():
    return mx.fast.metal_kernel(
        name="nc_wide_residual_read2_norm",
        input_names=[
            "x_streams",
            "read_logit_a",
            "read_logit_b",
            "norm_weight_a",
            "norm_weight_b",
            "params",
        ],
        output_names=["out_a", "out_b"],
        header=_load_gdp_header(),
        source="""
          threadgroup float tg_sg_a[nemochonk_gdp::kWidePreNumSGs];
          threadgroup float tg_sg_b[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualReadDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.eps_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_gdp::wide_residual_read2_norm_impl(
              tg_sg_a, tg_sg_b, x_streams,
              read_logit_a, read_logit_b, norm_weight_a, norm_weight_b,
              out_a, out_b, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_wide_write():
    return mx.fast.metal_kernel(
        name="nc_wide_residual_write",
        input_names=[
            "x_streams",
            "update",
            "extra_update",
            "write_logit",
            "retention_logit",
            "params",
        ],
        output_names=["x_out"],
        header=_load_gdp_header(),
        source="""
          nemochonk_gdp::WideResidualWriteDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.max_forget_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc.eps_bits = 0u;
          desc.read_flags = 0u;
          nemochonk_gdp::wide_residual_write_impl(
              x_streams, update, extra_update, write_logit, retention_logit, x_out, desc,
              threadgroup_position_in_grid.x, thread_index_in_threadgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_wide_write_read_norm():
    return mx.fast.metal_kernel(
        name="nc_wide_residual_write_read_norm",
        input_names=[
            "x_streams",
            "update",
            "extra_update",
            "write_logit",
            "retention_logit",
            "next_read_logit",
            "next_norm_weight",
            "params",
        ],
        output_names=["x_out", "next_out"],
        header=_load_gdp_header(),
        source="""
          threadgroup float tg_sg_sum[nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::WideResidualWriteDesc desc;
          desc.N = params[0];
          desc.S = params[1];
          desc.H = params[2];
          desc.max_forget_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc.flags = params[5];
          desc.eps_bits = params[6];
          desc.read_flags = params[7];
          nemochonk_gdp::wide_residual_write_read_norm_impl(
              tg_sg_sum, x_streams, update, extra_update,
              write_logit, retention_logit, next_read_logit, next_norm_weight,
              x_out, next_out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=4)
def _kernel_wide_nano_inputs(dual: bool, add_shared: bool):
    # The single-read specialization compiles away all uses of the second set.
    reads = 2 if dual else 1
    second = "shortcut_logit, shortcut_weight, shortcut_out" if dual else "read_logit, norm, out"
    return mx.fast.metal_kernel(
        name="nc_wide_residual_write_read2_norm" if dual else "nc_wide_residual_write_read_norm_nano",
        input_names=[
            "streams", "update", "write_logit", "retention_logit", "read_logit", "norm", "params",
        ] + (["shortcut_logit", "shortcut_weight"] if dual else []) + (["shared"] if add_shared else []),
        output_names=["written", "out"] + (["shortcut_out"] if dual else []),
        header=_load_gdp_header(),
        source=f"""
          threadgroup float sums[{reads} * nemochonk_gdp::kWidePreNumSGs];
          nemochonk_gdp::wide_nano_inputs_impl<{reads}, {int(add_shared)}>(
              streams, update, {"shared" if add_shared else "update"}, write_logit, retention_logit,
              read_logit, norm, out, {second}, params, written, sums,
              IO_BF16, threadgroup_position_in_grid.x,
              thread_index_in_threadgroup, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def gdp_gates(
    decay_logits: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    *,
    num_householder: int = 3,
    lower_bound: Optional[float] = None,
    n_v_heads: Optional[int] = None,
    decay_stride_t: Optional[int] = None,
    decay_offset: int = 0,
    beta_stride_t: Optional[int] = None,
    beta_offset: int = 0,
) -> tuple[mx.array, mx.array]:
    """Compute exact FP32 ``(decay [B, T, Hv], beta [B, T, Hv, H])`` in 1 Metal launch."""
    dtype = decay_logits.dtype
    io_bf16 = _io_is_bf16(dtype)
    if decay_logits.ndim == 2:
        B, T = 1, int(decay_logits.shape[0])
        d_stride = int(decay_logits.shape[1]) if decay_stride_t is None else int(decay_stride_t)
        Hv = int(a_log.shape[0]) if n_v_heads is None else int(n_v_heads)
    elif decay_logits.ndim == 3:
        B, T = int(decay_logits.shape[0]), int(decay_logits.shape[1])
        d_stride = int(decay_logits.shape[2]) if decay_stride_t is None else int(decay_stride_t)
        Hv = int(a_log.shape[0]) if n_v_heads is None else int(n_v_heads)
    else:
        raise ValueError(f"decay_logits must be 2D or 3D, got {decay_logits.shape}")

    H = int(num_householder)
    if beta_stride_t is not None:
        b_stride = int(beta_stride_t)
    elif beta_logits.ndim == 4:
        b_stride = int(beta_logits.shape[2]) * int(beta_logits.shape[3])
    else:
        b_stride = int(beta_logits.shape[-1])

    has_lb = 1 if lower_bound is not None else 0
    lb_bits = _float_to_u32(float(lower_bound)) if lower_bound is not None else 0
    params = mx.array(
        [B, T, Hv, H, has_lb, lb_bits, io_bf16, d_stride, int(decay_offset), b_stride, int(beta_offset)],
        dtype=mx.uint32,
    )
    total = B * T * Hv
    tg = 128
    grid_x = ((total + tg - 1) // tg) * tg

    decay_out, beta_out = _kernel_gdp_gates()(
        inputs=[
            _as_u16_contiguous(decay_logits, dtype),
            _as_u16_contiguous(beta_logits, dtype),
            _as_f32(a_log),
            _as_f32(dt_bias),
            params,
        ],
        grid=(max(grid_x, tg), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, T, Hv), (B, T, Hv, H)],
        output_dtypes=[mx.float32, mx.float32],
    )
    _ROUTE_COUNTERS["gdp_gates"] += 1
    return decay_out, beta_out


def gdp_conv_silu_split(
    packed_qkv: mx.array,
    conv_state: mx.array,
    conv_weight: mx.array,
    *,
    n_qk_heads: int = 24,
    n_v_heads: int = 24,
    qk_head_dim: int = 128,
    v_head_dim: int = 64,
    num_householder: int = 3,
    capture_history: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
    """Fused 4-tap causal conv1d + SiLU + Q/K/V split + contiguous state/history capture.

    Accepts either exact QKV width ``[B, T, C_qkv]`` or a wider 6-in-1 packed
    projection ``[B, T, C_total]`` (reads leading ``C_qkv`` channels directly).
    """
    dtype = packed_qkv.dtype
    io_bf16 = _io_is_bf16(dtype)
    if packed_qkv.ndim != 3:
        raise ValueError(f"packed_qkv must be [B, T, C], got {packed_qkv.shape}")
    B, T, in_stride = int(packed_qkv.shape[0]), int(packed_qkv.shape[1]), int(packed_qkv.shape[2])
    Hk, Hv, Dk, Dv, H = (
        int(n_qk_heads),
        int(n_v_heads),
        int(qk_head_dim),
        int(v_head_dim),
        int(num_householder),
    )
    q_dim = Hk * Dk
    k_dim = Hk * H * Dk
    v_dim = Hv * H * Dv
    c_qkv = q_dim + k_dim + v_dim
    conv_k = int(conv_weight.shape[1])
    state_len = conv_k - 1
    if in_stride < c_qkv:
        raise ValueError(f"packed_qkv last dim {in_stride} < required C_qkv {c_qkv}")
    if conv_state.shape != (B, state_len, c_qkv):
        raise ValueError(f"conv_state must be {(B, state_len, c_qkv)}, got {conv_state.shape}")
    if conv_weight.shape != (c_qkv, 4) or any(dim % 4 for dim in (q_dim, k_dim, v_dim)):
        raise ValueError(f"conv_weight must be {(c_qkv, 4)} over multiples of 4 channels, got {conv_weight.shape}")

    flags = 1 if capture_history else 0
    hist_shape = (B, T + state_len, c_qkv) if capture_history else (1,)
    params = mx.array(
        [B, T, Hk, Hv, Dk, Dv, H, conv_k, in_stride, io_bf16, flags],
        dtype=mx.uint32,
    )
    q_u16, k_u16, v_u16, st_u16, hist_u16 = _kernel_gdp_conv_split()(
        inputs=[
            _as_u16_contiguous(packed_qkv, dtype),
            _as_u16_contiguous(conv_state, dtype),
            _as_u16_contiguous(conv_weight, dtype),
            params,
        ],
        grid=(c_qkv // 4, (T + _CONV_TOKENS - 1) // _CONV_TOKENS, B),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (B, T, Hk, Dk),
            (B, T, Hk, H, Dk),
            (B, T, Hv, H, Dv),
            (B, state_len, c_qkv),
            hist_shape,
        ],
        output_dtypes=[mx.uint16, mx.uint16, mx.uint16, mx.uint16, mx.uint16],
    )
    _ROUTE_COUNTERS["gdp_conv_silu_split"] += 1
    return (
        q_u16.view(dtype),
        k_u16.view(dtype),
        v_u16.view(dtype),
        st_u16.view(dtype),
        hist_u16.view(dtype) if capture_history else None,
    )


def gdp_householder_h3(
    s_in: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    *,
    l2_norm_qk: bool = True,
    l2_eps: float = 1e-6,
    q_scale: Optional[float] = None,
    capture_snapshots: bool = False,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    """Fused GDP H=3 Householder recurrence (single decay -> H ordered updates -> scaled q read).

    Shapes:
      - ``s_in`` : ``[B, Hv, Dv, Dk]`` (FP32)
      - ``q``    : ``[B, T, Hk, Dk]`` (BF16/FP16)
      - ``k``    : ``[B, T, Hk, H, Dk]`` (BF16/FP16)
      - ``v``    : ``[B, T, Hv, H, Dv]`` (BF16/FP16)
      - ``decay``: ``[B, T, Hv]`` (FP32)
      - ``beta`` : ``[B, T, Hv, H]`` (FP32)

    Returns ``(y_f32 [B, T, Hv, Dv], s_out [B, Hv, Dv, Dk], state_snapshots)``.
    When ``capture_snapshots=True``, ``state_snapshots`` has shape
    ``[B, T + 1, Hv, Dv, Dk]`` with slot 0 = ``s_in`` and slot ``t + 1`` = state
    after token ``t`` for O(1) rollback via :func:`gdp_rollback_o1`.
    """
    dtype = q.dtype
    io_bf16 = _io_is_bf16(dtype)
    B, Hv, Dv, Dk = (int(x) for x in s_in.shape)
    T = int(q.shape[1])
    Hk = int(q.shape[2])
    H = int(k.shape[3])
    if Dk > 256:
        raise ValueError(f"gdp_householder_h3 register fast path supports Dk <= 256, got {Dk}")
    if Hv % Hk != 0:
        raise ValueError(f"Hk={Hk} must divide Hv={Hv}")

    scale_val = (1.0 / math.sqrt(float(Dk))) if q_scale is None else float(q_scale)
    flags = (1 if l2_norm_qk else 0) | 2 | (4 if capture_snapshots else 0)
    params = mx.array(
        [
            B,
            T,
            Hv,
            Hk,
            Dv,
            Dk,
            H,
            flags,
            _float_to_u32(l2_eps),
            _float_to_u32(scale_val),
            io_bf16,
        ],
        dtype=mx.uint32,
    )
    snap_shape = (B, T + 1, Hv, Dv, Dk) if capture_snapshots else (1,)
    dv_tiles = (Dv + 3) // 4
    if (
        T >= 32 and not capture_snapshots and l2_norm_qk
        and (Dk, H) == (128, 3) and Hk == Hv and Dv % _RECURRENCE_ROWS == 0
    ):
        bits = ("BF", bool(io_bf16))
        qb, kb, vb = (_as_u16_contiguous(a, dtype) for a in (q, k, v))
        keys = _kernel_gdp_token_keys()(
            inputs=[qb, kb, _as_f32(decay), _as_f32(beta), mx.array([l2_eps, scale_val], dtype=mx.float32)],
            grid=(B * T * Hv * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(B * T * Hv, 16)],
            output_dtypes=[mx.float32],
            template=[bits],
        )[0]
        y_out, s_out = _kernel_gdp_recurrence()(
            inputs=[_as_f32(s_in), qb, kb, vb, keys],
            grid=(B * Hv * 128, (Dv + 4 * _RECURRENCE_ROWS - 1) // (4 * _RECURRENCE_ROWS), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
            output_dtypes=[mx.float32, mx.float32],
            template=[bits, ("DV", Dv)],
        )
        _ROUTE_COUNTERS["gdp_householder_h3"] += 1
        _ROUTE_COUNTERS["gdp_recurrence"] += 1
        return y_out, s_out, None
    y_out, s_out, snaps = _kernel_gdp_householder_h3()(
        inputs=[
            _as_f32(s_in),
            _as_u16_contiguous(q, dtype),
            _as_u16_contiguous(k, dtype),
            _as_u16_contiguous(v, dtype),
            _as_f32(decay),
            _as_f32(beta),
            params,
        ],
        grid=(B * Hv * 128, dv_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), snap_shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    _ROUTE_COUNTERS["gdp_householder_h3"] += 1
    return y_out, s_out, (snaps if capture_snapshots else None)


def gdp_rollback_o1(
    state_snapshots: mx.array,
    n_accepted: mx.array | int,
    *,
    conv_history: Optional[mx.array] = None,
    conv_state_len: int = 3,
) -> tuple[mx.array, Optional[mx.array]]:
    """Single-launch O(1) rollback of FP32 Householder state ``S`` and contiguous ``conv_state``."""
    B, T_plus_1, Hv, Dv, Dk = (int(x) for x in state_snapshots.shape)
    T_snap = T_plus_1 - 1
    if isinstance(n_accepted, int):
        n_acc_arr = mx.full((B,), n_accepted, dtype=mx.int32)
    else:
        n_acc_arr = (
            n_accepted.reshape(B)
            if n_accepted.dtype == mx.int32
            else n_accepted.reshape(B).astype(mx.int32)
        )

    s_elem_count = Hv * Dv * Dk
    s_vec4 = (s_elem_count + 3) // 4

    has_conv = 1 if conv_history is not None else 0
    if conv_history is not None:
        conv_dtype = conv_history.dtype
        _io_is_bf16(conv_dtype)
        c_qkv = int(conv_history.shape[2])
        conv_hist_u16 = _as_u16_contiguous(conv_history, conv_dtype)
        conv_vec4 = (conv_state_len * c_qkv + 3) // 4
        conv_out_shape = (B, conv_state_len, c_qkv)
    else:
        conv_dtype = mx.bfloat16
        c_qkv = 0
        conv_hist_u16 = mx.zeros((1,), dtype=mx.uint16)
        conv_vec4 = 0
        conv_out_shape = (1,)

    params = mx.array(
        [B, T_snap, s_elem_count, int(conv_state_len), c_qkv, has_conv],
        dtype=mx.uint32,
    )
    tg = 128
    total_work = s_vec4 + conv_vec4
    grid_x = ((total_work + tg - 1) // tg) * tg

    snaps_f32 = (
        state_snapshots
        if state_snapshots.dtype == mx.float32
        else state_snapshots.astype(mx.float32)
    )
    s_out, conv_out_u16 = _kernel_gdp_rollback_o1()(
        inputs=[
            snaps_f32,
            conv_hist_u16,
            n_acc_arr,
            params,
        ],
        grid=(max(grid_x, tg), B, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, Hv, Dv, Dk), conv_out_shape],
        output_dtypes=[mx.float32, mx.uint16],
    )
    _ROUTE_COUNTERS["gdp_rollback_o1"] += 1
    return s_out, (conv_out_u16.view(conv_dtype) if has_conv else None)


def gdp_gated_norm(
    y: mx.array,
    gate: mx.array,
    norm_weight: mx.array,
    *,
    eps: float = 1e-5,
    gate_stride_t: Optional[int] = None,
    gate_offset: int = 0,
) -> mx.array:
    """Fused Mamba2 output SiLU gate THEN grouped RMSNorm (per value head ``Dv``)."""
    dtype = gate.dtype
    io_bf16 = _io_is_bf16(dtype)
    B, T, Hv, Dv = (int(x) for x in y.shape)
    g_stride = (Hv * Dv) if gate_stride_t is None else int(gate_stride_t)
    params = mx.array(
        [B, T, Hv, Dv, _float_to_u32(eps), io_bf16, g_stride, int(gate_offset)],
        dtype=mx.uint32,
    )
    total_groups = B * T * Hv
    num_tgs = (total_groups + 3) // 4
    out_u16 = _kernel_gdp_gated_norm()(
        inputs=[
            _as_f32(y),
            _as_u16_contiguous(gate, dtype),
            _as_u16_contiguous(norm_weight.reshape(-1), dtype),
            params,
        ],
        grid=(num_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, T, Hv, Dv)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["gdp_gated_norm"] += 1
    return out_u16.view(dtype)


def gdp_fused_step(
    packed_proj: mx.array,
    conv_state: mx.array,
    s_in: mx.array,
    conv_weight: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    norm_weight: mx.array,
    *,
    packed_gates: Optional[mx.array] = None,
    output_signs: Optional[mx.array] = None,
    n_qk_heads: int = 24,
    n_v_heads: int = 24,
    qk_head_dim: int = 128,
    v_head_dim: int = 64,
    num_householder: int = 3,
    eps: float = 1e-5,
    l2_eps: float = 1e-6,
    lower_bound: Optional[float] = None,
    capture_rollback: bool = False,
    boundary_rows: tuple[int, ...] = (),
) -> dict[str, Any]:
    """End-to-end 6-in-1 (or 4-in-1 + 2-in-1) fused GDP step consuming packed projections.

    ``boundary_rows`` (ascending, inside the step) asks for the layer's state after that many
    tokens: ``boundaries[row] = (state, conv_state)``. The recurrence runs token by token, so
    stopping it there and going on is the same arithmetic; the rest of the step stays whole.

    Packed channel layout:
      - 6-in-1 (``packed_gates is None``): ``packed_proj`` has
        ``[q (Hk*Dk) | k (Hk*H*Dk) | v (Hv*H*Dv) | o_gate (Hv*Dv) | decay (Hv) | beta (Hv*H)]``
      - 4+2 (``packed_gates is not None``): ``packed_proj`` has ``[q | k | v | o_gate]``
        and ``packed_gates`` has ``[decay (Hv) | beta (Hv*H)]`` (e.g. quantized trunk + dense gates).
    Zero intermediate tensor slices or copies on the hot path.
    """
    q_dim = n_qk_heads * qk_head_dim
    k_dim = n_qk_heads * num_householder * qk_head_dim
    v_dim = n_v_heads * num_householder * v_head_dim
    c_qkv = q_dim + k_dim + v_dim
    out_dim = n_v_heads * v_head_dim
    c_total = int(packed_proj.shape[-1])
    if packed_gates is None:
        decay_off = c_qkv + out_dim
        beta_off = decay_off + n_v_heads
        expected_min = beta_off + n_v_heads * num_householder
        if c_total < expected_min:
            raise ValueError(f"packed_proj width {c_total} < expected {expected_min}")
        gates_src = packed_proj
        gates_stride = c_total
    else:
        expected_qkvg = c_qkv + out_dim
        if c_total < expected_qkvg:
            raise ValueError(f"packed_proj width {c_total} < expected {expected_qkvg}")
        decay_off = 0
        beta_off = n_v_heads
        gates_src = packed_gates
        gates_stride = int(packed_gates.shape[-1])
        expected_gates = n_v_heads + n_v_heads * num_householder
        if gates_stride < expected_gates:
            raise ValueError(f"packed_gates width {gates_stride} < expected {expected_gates}")

    B, T, _ = packed_proj.shape
    if (
        1 <= T <= 6
        and not boundary_rows
        and (n_qk_heads, n_v_heads, qk_head_dim, v_head_dim, num_householder) == (24, 24, 128, 64, 3)
        and conv_weight.shape == (c_qkv, 4)
        and conv_state.shape == (B, 3, c_qkv)
        and s_in.shape == (B, 24, 64, 128)
        and gates_src.shape == (B, T, gates_stride)
    ):
        dtype = packed_proj.dtype
        proj = _as_u16_contiguous(packed_proj, dtype)
        gates = proj if packed_gates is None else _as_u16_contiguous(gates_src, gates_src.dtype)
        params = mx.array(
            [
                T, c_total, gates_stride, decay_off, _float_to_u32(eps), _float_to_u32(l2_eps),
                int(lower_bound is not None), _float_to_u32(lower_bound or 0.0),
                _io_is_bf16(gates_src.dtype),
            ],
            dtype=mx.uint32,
        )
        if output_signs is not None and (output_signs.shape != (out_dim,) or output_signs.dtype != mx.int8):
            raise ValueError("Expected one int8 sign per GDP output channel")
        out, conv, state, history, snapshots = _kernel_gdp_verify(output_signs is not None)(
            inputs=[
                proj, gates, _as_f32(a_log), _as_f32(dt_bias),
                _as_u16_contiguous(conv_weight, dtype), _as_u16_contiguous(conv_state, dtype),
                _as_u16_contiguous(norm_weight, dtype), _as_f32(s_in), params,
            ] + ([output_signs] if output_signs is not None else []),
            template=[("IO_BF16", bool(_io_is_bf16(dtype))), ("CAPTURE", capture_rollback)],
            grid=(24 * 512, B, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[
                (B, T, out_dim), conv_state.shape, s_in.shape,
                (B, T + 3, c_qkv) if capture_rollback else (1,),
                (B, T + 1, 24, 64, 128) if capture_rollback else (1,),
            ],
            output_dtypes=[mx.uint16, mx.uint16, mx.float32, mx.uint16, mx.float32],
        )
        _ROUTE_COUNTERS["gdp_fused_step"] += 1
        _ROUTE_COUNTERS["gdp_verify"] += 1
        return {
            "rotated_out" if output_signs is not None else "out": out.view(dtype),
            "s_out": state,
            "conv_state_out": conv.view(dtype),
            "state_snapshots": snapshots if capture_rollback else None,
            "conv_history": history.view(dtype) if capture_rollback else None,
        }

    q, k, v, conv_state_out, conv_hist = gdp_conv_silu_split(
        packed_proj,
        conv_state,
        conv_weight,
        n_qk_heads=n_qk_heads,
        n_v_heads=n_v_heads,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        num_householder=num_householder,
        capture_history=capture_rollback,
    )
    decay, beta = gdp_gates(
        gates_src,
        gates_src,
        a_log,
        dt_bias,
        num_householder=num_householder,
        lower_bound=lower_bound,
        n_v_heads=n_v_heads,
        decay_stride_t=gates_stride,
        decay_offset=decay_off,
        beta_stride_t=gates_stride,
        beta_offset=beta_off,
    )
    parts, boundaries, s_out, snaps = [], {}, s_in, None
    for start, end in zip((0, *boundary_rows), (*boundary_rows, T)):
        rows = slice(None), slice(start, end)
        y_part, s_out, snaps = gdp_householder_h3(
            s_out,
            *((a[rows] for a in (q, k, v, decay, beta)) if boundary_rows else (q, k, v, decay, beta)),
            l2_norm_qk=True,
            l2_eps=l2_eps,
            capture_snapshots=capture_rollback,
        )
        parts.append(y_part)
        if end < T:
            boundaries[end] = (s_out, _conv_state_after(packed_proj, conv_state, end, c_qkv))
    y_f32 = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    out = gdp_gated_norm(
        y_f32,
        packed_proj,
        norm_weight,
        eps=eps,
        gate_stride_t=c_total,
        gate_offset=c_qkv,
    )
    _ROUTE_COUNTERS["gdp_fused_step"] += 1
    return {
        "out": out.reshape(B, T, out_dim),
        "s_out": s_out,
        "conv_state_out": conv_state_out,
        "state_snapshots": snaps,
        "conv_history": conv_hist,
        "boundaries": boundaries,
    }


def _conv_state_after(packed_proj: mx.array, conv_state: mx.array, rows: int, channels: int) -> mx.array:
    """The convolution's memory after ``rows`` tokens of a step, copied out of it."""
    keep = int(conv_state.shape[1])
    if rows >= keep:
        return mx.contiguous(packed_proj[:, rows - keep : rows, :channels])
    return mx.concatenate([conv_state[:, rows:], packed_proj[:, :rows, :channels]], axis=1)


def wide_residual_read_norm(
    x_streams: mx.array,
    read_logit: mx.array,
    norm_weight: Optional[mx.array] = None,
    *,
    eps: float = 1e-5,
    round_factors: bool = True,
) -> mx.array:
    """Single-pass 3-stream independent-sigmoid read (+ optional fused RMSNorm).

    ``x_streams`` has shape ``[..., S, H]`` (e.g. ``[B, T, 3, 3072]`` or ``[N, 3, 3072]``).
    Returns ``[..., H]`` in the same dtype as ``x_streams``.
    """
    dtype = x_streams.dtype
    io_bf16 = _io_is_bf16(dtype)
    if x_streams.ndim < 2:
        raise ValueError(f"x_streams must have shape [..., S, H], got {x_streams.shape}")
    lead_shape = x_streams.shape[:-2]
    S, H = int(x_streams.shape[-2]), int(x_streams.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    apply_norm = norm_weight is not None
    flags = (1 if apply_norm else 0) | (2 if round_factors else 0)
    nw_u16 = (
        _as_u16_contiguous(norm_weight.reshape(H), dtype)
        if apply_norm
        else mx.zeros((1,), dtype=mx.uint16)
    )
    params = mx.array([N, S, H, _float_to_u32(eps), io_bf16, flags], dtype=mx.uint32)
    out_u16 = _kernel_wide_read_norm()(
        inputs=[
            _as_u16_contiguous(x_streams.reshape(N, S, H), dtype),
            _as_f32(read_logit.reshape(S)),
            nw_u16,
            params,
        ],
        grid=(N * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N, H)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["wide_residual_read_norm"] += 1
    return out_u16.view(dtype).reshape(*lead_shape, H)


def wide_residual_read2_norm(
    x_streams: mx.array,
    read_logit_a: mx.array,
    read_logit_b: mx.array,
    norm_weight_a: mx.array,
    norm_weight_b: mx.array,
    *,
    eps: float = 1e-5,
    round_factors: bool = True,
) -> tuple[mx.array, mx.array]:
    """Single-pass dual wide-residual read + dual RMSNorm (Shortcut MoE FFN + router input)."""
    dtype = x_streams.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x_streams.shape[:-2]
    S, H = int(x_streams.shape[-2]), int(x_streams.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    flags = 1 | (2 if round_factors else 0)
    params = mx.array([N, S, H, _float_to_u32(eps), io_bf16, flags], dtype=mx.uint32)
    out_a, out_b = _kernel_wide_read2_norm()(
        inputs=[
            _as_u16_contiguous(x_streams.reshape(N, S, H), dtype),
            _as_f32(read_logit_a.reshape(S)),
            _as_f32(read_logit_b.reshape(S)),
            _as_u16_contiguous(norm_weight_a.reshape(H), dtype),
            _as_u16_contiguous(norm_weight_b.reshape(H), dtype),
            params,
        ],
        grid=(N * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N, H), (N, H)],
        output_dtypes=[mx.uint16, mx.uint16],
    )
    _ROUTE_COUNTERS["wide_residual_read2_norm"] += 1
    return (
        out_a.view(dtype).reshape(*lead_shape, H),
        out_b.view(dtype).reshape(*lead_shape, H),
    )


def wide_residual_write(
    x_streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    *,
    extra_update: Optional[mx.array] = None,
    max_forget: float = 0.1,
    round_weights: bool = False,
) -> mx.array:
    """Fused 3-stream learned-retention + gated residual writeback."""
    dtype = x_streams.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x_streams.shape[:-2]
    S, H = int(x_streams.shape[-2]), int(x_streams.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    has_extra = extra_update is not None
    flags = (1 if has_extra else 0) | (2 if round_weights else 0)
    extra_u16 = (
        _as_u16_contiguous(extra_update.reshape(N, H), dtype)
        if has_extra
        else mx.zeros((1,), dtype=mx.uint16)
    )
    params = mx.array([N, S, H, _float_to_u32(max_forget), io_bf16, flags], dtype=mx.uint32)
    if H % 4 or S > 4:
        raise ValueError(f"Expected at most 4 streams of a multiple of 4 channels, got {(S, H)}")
    out_u16 = _kernel_wide_write()(
        inputs=[
            _as_u16_contiguous(x_streams.reshape(N, S, H), dtype),
            _as_u16_contiguous(update.reshape(N, H), dtype),
            extra_u16,
            _as_f32(write_logit.reshape(S)),
            _as_f32(retention_logit.reshape(S)),
            params,
        ],
        grid=(N * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(N, S, H)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["wide_residual_write"] += 1
    return out_u16.view(dtype).reshape(*lead_shape, S, H)


def wide_residual_write_read_norm(
    x_streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    next_read_logit: mx.array,
    next_norm_weight: Optional[mx.array] = None,
    *,
    extra_update: Optional[mx.array] = None,
    max_forget: float = 0.1,
    eps: float = 1e-5,
    round_weights: bool = False,
    round_read_factors: bool = True,
    shortcut: Optional[tuple[mx.array, mx.array]] = None,
    shared_update: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, mx.array]:
    """Write and read the next input. A shortcut (logit, norm weight) adds a third output."""
    dtype = x_streams.dtype
    io_bf16 = _io_is_bf16(dtype)
    lead_shape = x_streams.shape[:-2]
    S, H = int(x_streams.shape[-2]), int(x_streams.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    has_extra = extra_update is not None
    apply_norm = next_norm_weight is not None
    if (
        (S, H) == (3, 3072) and N <= 32 and next_norm_weight is not None
        and not has_extra and not round_weights and round_read_factors
    ):
        dual = shortcut is not None
        inputs = [
            _as_u16_contiguous(x_streams, dtype), _as_u16_contiguous(update.reshape(N, H), dtype),
            _as_f32(write_logit.reshape(S)), _as_f32(retention_logit.reshape(S)),
            _as_f32(next_read_logit.reshape(S)), _as_u16_contiguous(next_norm_weight.reshape(H), dtype),
            mx.array([_float_to_u32(max_forget), _float_to_u32(eps), H], dtype=mx.uint32),
        ]
        shapes = [x_streams.shape, (*lead_shape, H)]
        if shortcut is not None:
            logit, weight = shortcut
            inputs.extend([_as_f32(logit.reshape(S)), _as_u16_contiguous(weight.reshape(H), dtype)])
            shapes.append((*lead_shape, H))
        if shared_update is not None:
            inputs.append(_as_u16_contiguous(shared_update.reshape(N, H), dtype))
        outputs = _kernel_wide_nano_inputs(dual, shared_update is not None)(
            inputs=inputs,
            template=[("IO_BF16", bool(io_bf16))],
            grid=(N * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=shapes,
            output_dtypes=[mx.uint16] * len(shapes),
        )
        written, next_in = outputs[0].view(dtype), outputs[1].view(dtype)
        if dual:
            _ROUTE_COUNTERS["wide_residual_write_read2_norm"] += 1
            return written, next_in, outputs[2].view(dtype)
        _ROUTE_COUNTERS["wide_residual_write_read_norm"] += 1
        return written, next_in

    if shared_update is not None:
        update = update + shared_update
    flags = (1 if has_extra else 0) | (2 if round_weights else 0)
    read_flags = (1 if apply_norm else 0) | (2 if round_read_factors else 0)
    extra_u16 = (
        _as_u16_contiguous(extra_update.reshape(N, H), dtype)
        if has_extra
        else mx.zeros((1,), dtype=mx.uint16)
    )
    nw_u16 = (
        _as_u16_contiguous(next_norm_weight.reshape(H), dtype)
        if apply_norm
        else mx.zeros((1,), dtype=mx.uint16)
    )
    params = mx.array(
        [
            N,
            S,
            H,
            _float_to_u32(max_forget),
            io_bf16,
            flags,
            _float_to_u32(eps),
            read_flags,
        ],
        dtype=mx.uint32,
    )
    x_out_u16, next_u16 = _kernel_wide_write_read_norm()(
        inputs=[
            _as_u16_contiguous(x_streams.reshape(N, S, H), dtype),
            _as_u16_contiguous(update.reshape(N, H), dtype),
            extra_u16,
            _as_f32(write_logit.reshape(S)),
            _as_f32(retention_logit.reshape(S)),
            _as_f32(next_read_logit.reshape(S)),
            nw_u16,
            params,
        ],
        grid=(N * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N, S, H), (N, H)],
        output_dtypes=[mx.uint16, mx.uint16],
    )
    _ROUTE_COUNTERS["wide_residual_write_read_norm"] += 1
    written = x_out_u16.view(dtype).reshape(*lead_shape, S, H)
    next_in = next_u16.view(dtype).reshape(*lead_shape, H)
    if shortcut is not None:
        return written, next_in, wide_residual_read_norm(
            written, *shortcut, eps=eps, round_factors=round_read_factors
        )
    return written, next_in
