"""Exact fixed-M4 paired routed gate/up producer for Qwen4 Flash-Next.

The kernel specializes MLX 0.32.2's affine q4/group-32
``gather_qmv_fast`` arithmetic for the installed physical-M4 pack.  Each
threadgroup pairs fused-pack rows ``j`` and ``640 + j`` so the hidden-input
tile is loaded once, then applies the stock BF16 sigmoid/SILU/product
boundaries and emits only the existing routed activation tensor.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import mlx.core as mx

ROWS = 4
TOP_K = 10
HIDDEN = 2560
INTERMEDIATE = 640
GROUP_SIZE = 32
THREADS = 64
OUTPUTS_PER_SIMD = 4
OUTPUTS_PER_THREADGROUP = 8

_SUPPORTED_GROUP_SIZES = (32, 64)
_VALUES_PER_THREAD = 16
_BLOCK_SIZE = _VALUES_PER_THREAD * 32
_KERNEL: Any | None = None


def _metal_dtype(dtype: mx.Dtype) -> tuple[str, str]:
    if dtype == mx.bfloat16:
        return ("bfloat", "bf16")
    if dtype == mx.float16:
        return ("half", "fp16")
    raise ValueError(
        f"qwen4_m4_routed_glu: unsupported dtype {dtype} "
        "(want bfloat16 or float16)"
    )


def _validate_params(
    rows: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    group_size: int,
    dtype: mx.Dtype,
) -> tuple[str, str]:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_glu: rows={rows} must be positive")
    if top_k <= 0:
        raise ValueError(f"qwen4_m4_routed_glu: top_k={top_k} must be positive")
    if hidden <= 0 or hidden % _BLOCK_SIZE != 0:
        raise ValueError(
            f"qwen4_m4_routed_glu: hidden={hidden} must be a positive "
            f"multiple of {_BLOCK_SIZE}"
        )
    if intermediate <= 0 or intermediate % OUTPUTS_PER_THREADGROUP != 0:
        raise ValueError(
            f"qwen4_m4_routed_glu: intermediate={intermediate} must be a "
            f"positive multiple of {OUTPUTS_PER_THREADGROUP}"
        )
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"qwen4_m4_routed_glu: group_size={group_size} "
            f"(want one of {_SUPPORTED_GROUP_SIZES})"
        )
    return _metal_dtype(dtype)


def _build_header(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    ctype, _ = _validate_params(
        rows, top_k, hidden, intermediate, group_size, dtype
    )
    return f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    constant constexpr uint ROWS = {rows};
    constant constexpr uint TOP_K = {top_k};
    constant constexpr uint HIDDEN = {hidden};
    constant constexpr uint INTERMEDIATE = {intermediate};
    constant constexpr uint FUSED_OUTPUTS = 2 * INTERMEDIATE;
    constant constexpr uint GROUP_SIZE = {group_size};
    constant constexpr uint VALUES_PER_THREAD = 16;
    constant constexpr uint BLOCK_SIZE = VALUES_PER_THREAD * 32;
    constant constexpr uint OUTPUTS_PER_SIMD = 4;
    constant constexpr uint OUTPUTS_PER_THREADGROUP = 8;
    constant constexpr uint WEIGHT_BYTES_PER_ROW = HIDDEN / 2;
    constant constexpr uint GROUPS_PER_ROW = HIDDEN / GROUP_SIZE;

    inline float load_q4_vector(
        const device {ctype}* x,
        thread float* x_thread) {{
        float sum = 0.0f;
        for (int i = 0; i < VALUES_PER_THREAD; i += 4) {{
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 16.0f;
            x_thread[i + 2] = x[i + 2] / 256.0f;
            x_thread[i + 3] = x[i + 3] / 4096.0f;
        }}
        return sum;
    }}

    inline float qdot_q4(
        const device uchar* w,
        const thread float* x_thread,
        float scale,
        float bias,
        float sum) {{
        float accum = 0.0f;
        const device ushort* ws = (const device ushort*)w;
        for (int i = 0; i < VALUES_PER_THREAD / 4; ++i) {{
            accum +=
                (x_thread[4 * i] * (ws[i] & 0x000f) +
                 x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
                 x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
                 x_thread[4 * i + 3] * (ws[i] & 0xf000));
        }}
        return scale * accum + sum * bias;
    }}
"""


def _build_source(*, dtype: mx.Dtype = mx.bfloat16) -> str:
    ctype, _ = _metal_dtype(dtype)
    return f"""
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint selected = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base =
        output_tile * OUTPUTS_PER_THREADGROUP
        + simd_group * OUTPUTS_PER_SIMD;
    const uint row = selected / TOP_K;
    const uint expert = expert_ids[selected];

    const device {ctype}* x = value + row * HIDDEN
        + lane * VALUES_PER_THREAD;
    const size_t expert_weight_base =
        (size_t)expert * FUSED_OUTPUTS * WEIGHT_BYTES_PER_ROW;
    const size_t expert_metadata_base =
        (size_t)expert * FUSED_OUTPUTS * GROUPS_PER_ROW;
    const device uchar* gate_weights = (const device uchar*)weights
        + expert_weight_base
        + (size_t)output_base * WEIGHT_BYTES_PER_ROW
        + lane * (VALUES_PER_THREAD / 2);
    const device uchar* up_weights = (const device uchar*)weights
        + expert_weight_base
        + (size_t)(INTERMEDIATE + output_base) * WEIGHT_BYTES_PER_ROW
        + lane * (VALUES_PER_THREAD / 2);
    const device {ctype}* gate_scales = scales
        + expert_metadata_base
        + (size_t)output_base * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device {ctype}* gate_biases = biases
        + expert_metadata_base
        + (size_t)output_base * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device {ctype}* up_scales = scales
        + expert_metadata_base
        + (size_t)(INTERMEDIATE + output_base) * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device {ctype}* up_biases = biases
        + expert_metadata_base
        + (size_t)(INTERMEDIATE + output_base) * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);

    float gate_result[OUTPUTS_PER_SIMD] = {{0.0f}};
    float up_result[OUTPUTS_PER_SIMD] = {{0.0f}};
    for (uint k = 0; k < HIDDEN; k += BLOCK_SIZE) {{
        float x_thread[VALUES_PER_THREAD];
        const float sum = load_q4_vector(x, x_thread);
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
            gate_result[out] += qdot_q4(
                gate_weights + out * WEIGHT_BYTES_PER_ROW,
                x_thread,
                float(gate_scales[out * GROUPS_PER_ROW]),
                float(gate_biases[out * GROUPS_PER_ROW]),
                sum);
            up_result[out] += qdot_q4(
                up_weights + out * WEIGHT_BYTES_PER_ROW,
                x_thread,
                float(up_scales[out * GROUPS_PER_ROW]),
                float(up_biases[out * GROUPS_PER_ROW]),
                sum);
        }}
        x += BLOCK_SIZE;
        gate_weights += BLOCK_SIZE / 2;
        up_weights += BLOCK_SIZE / 2;
        gate_scales += BLOCK_SIZE / GROUP_SIZE;
        gate_biases += BLOCK_SIZE / GROUP_SIZE;
        up_scales += BLOCK_SIZE / GROUP_SIZE;
        up_biases += BLOCK_SIZE / GROUP_SIZE;
    }}

    for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
        gate_result[out] = simd_sum(gate_result[out]);
        up_result[out] = simd_sum(up_result[out]);
    }}
    if (lane == 0) {{
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
            {ctype} gate_value = {ctype}(gate_result[out]);
            {ctype} up_value = {ctype}(up_result[out]);
            auto sigmoid_y = 1 / (1 + metal::exp(metal::abs(gate_value)));
            {ctype} sigmoid_value = gate_value < {ctype}(0.0f)
                ? {ctype}(sigmoid_y) : {ctype}(1 - sigmoid_y);
            {ctype} silu = {ctype}(gate_value * sigmoid_value);
            routed_h[selected * INTERMEDIATE + output_base + out] =
                {ctype}(silu * up_value);
        }}
    }}
"""


_HEADER = _build_header()
_SOURCE = _build_source()


def source(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """Return the exact paired q4 QMV and GLU source."""

    return _build_header(
        rows=rows,
        top_k=top_k,
        hidden=hidden,
        intermediate=intermediate,
        group_size=group_size,
        dtype=dtype,
    ) + _build_source(dtype=dtype)


def launch_geometry(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    intermediate: int = INTERMEDIATE,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the paired routed-GLU grid and threadgroup geometry."""

    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_glu: rows={rows} must be positive")
    if top_k <= 0:
        raise ValueError(f"qwen4_m4_routed_glu: top_k={top_k} must be positive")
    if intermediate <= 0 or intermediate % OUTPUTS_PER_THREADGROUP != 0:
        raise ValueError(
            f"qwen4_m4_routed_glu: intermediate={intermediate} must be a "
            f"positive multiple of {OUTPUTS_PER_THREADGROUP}"
        )
    return (
        (intermediate // OUTPUTS_PER_THREADGROUP * THREADS, rows * top_k, 1),
        (THREADS, 1, 1),
    )


def _build_routed_glu_kernel(
    rows: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    group_size: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _validate_params(
        rows, top_k, hidden, intermediate, group_size, dtype
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_m4_paired_routed_glu"
            f"_r{rows}_k{top_k}_h{hidden}_i{intermediate}_g{group_size}_{tag}"
        ),
        input_names=[
            "value",
            "weights",
            "scales",
            "biases",
            "expert_ids",
        ],
        output_names=["routed_h"],
        header=_build_header(
            rows=rows,
            top_k=top_k,
            hidden=hidden,
            intermediate=intermediate,
            group_size=group_size,
            dtype=dtype,
        ),
        source=_build_source(dtype=dtype),
        ensure_row_contiguous=True,
    )


@cache
def _routed_glu_kernel(
    rows: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    group_size: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_routed_glu_kernel(
        rows, top_k, hidden, intermediate, group_size, dtype
    )


def bind(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[..., mx.array]:
    """Bind the construction-validated paired routed-GU producer."""

    global _KERNEL
    if (rows, top_k, hidden, intermediate, group_size, dtype) == (
        ROWS,
        TOP_K,
        HIDDEN,
        INTERMEDIATE,
        GROUP_SIZE,
        mx.bfloat16,
    ):
        if _KERNEL is None:
            _KERNEL = _build_routed_glu_kernel(
                rows, top_k, hidden, intermediate, group_size, dtype
            )
        kernel = _KERNEL
    else:
        kernel = _routed_glu_kernel(
            rows, top_k, hidden, intermediate, group_size, dtype
        )
    grid, threadgroup = launch_geometry(
        rows=rows, top_k=top_k, intermediate=intermediate
    )

    def routed_glu(value, weights, scales, biases, expert_ids):
        (routed_h,) = kernel(
            inputs=[value, weights, scales, biases, expert_ids],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, top_k, intermediate)],
            output_dtypes=[dtype],
        )
        return routed_h

    return routed_glu


__all__ = ["bind", "launch_geometry", "source"]
