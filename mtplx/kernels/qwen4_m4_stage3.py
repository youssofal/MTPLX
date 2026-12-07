"""Physical-M4 stock-QMM combine tail for Qwen4 Flash-Next."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import mlx.core as mx

ROWS = 4
HIDDEN = 2560
TOP_K = 10
HC = 4
THREADS = 256

_SUPPORTED_TOP_K = (8, 10)
_KERNEL: Any | None = None
_RESIDUAL_KERNEL: Any | None = None


def _metal_dtype(dtype: mx.Dtype) -> tuple[str, str]:
    if dtype == mx.bfloat16:
        return ("bfloat", "bf16")
    if dtype == mx.float16:
        return ("half", "fp16")
    raise ValueError(
        f"qwen4_m4_stage3: unsupported dtype {dtype} (want bfloat16 or float16)"
    )


def _validate_params(
    rows: int,
    hidden: int,
    top_k: int,
    hc: int,
    dtype: mx.Dtype,
) -> tuple[str, str]:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_stage3: rows={rows} must be positive")
    if hidden <= 0:
        raise ValueError(f"qwen4_m4_stage3: hidden={hidden} must be positive")
    if top_k not in _SUPPORTED_TOP_K:
        raise ValueError(
            f"qwen4_m4_stage3: top_k={top_k} (want one of {_SUPPORTED_TOP_K})"
        )
    if hc <= 0:
        raise ValueError(f"qwen4_m4_stage3: hc={hc} must be positive")
    return _metal_dtype(dtype)


def source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    ctype, _ = _validate_params(rows, hidden, top_k, HC, dtype)
    if top_k == 10:
        reduction = f"""
        // Match MLX col_reduce_small for a ten-row BF16 strided reduction:
        // lanes 0 and 1 first fold rows 8 and 9, then lane 0 folds 1..7.
        {ctype} routed_value = {ctype}(
            float(routed_products[0]) + float(routed_products[8]));
        {ctype} second = {ctype}(
            float(routed_products[1]) + float(routed_products[9]));
        routed_value = {ctype}(float(second) + float(routed_value));
        for (uint slot = 2; slot < 8; ++slot) {{
            routed_value = {ctype}(
                float(routed_products[slot]) + float(routed_value));
        }}"""
    else:
        reduction = f"""
        // Match MLX col_reduce_small for an eight-row strided reduction:
        // lane 0 folds slots 0..7 sequentially.
        {ctype} routed_value = routed_products[0];
        for (uint slot = 1; slot < 8; ++slot) {{
            routed_value = {ctype}(
                float(routed_products[slot]) + float(routed_value));
        }}"""
    return f"""
        using namespace metal;
        constexpr uint ROWS = {rows};
        constexpr uint HIDDEN = {hidden};
        constexpr uint TOP_K = {top_k};

        uint index = thread_position_in_grid.x;
        if (index >= ROWS * HIDDEN) {{
            return;
        }}
        uint row = index / HIDDEN;
        uint column = index - row * HIDDEN;

        {ctype} routed_products[TOP_K];
        for (uint slot = 0; slot < TOP_K; ++slot) {{
            {ctype} down_value = routed_down[
                (row * TOP_K + slot) * HIDDEN + column];
            routed_products[slot] = {ctype}(
                float(down_value) * float(route_scores[row * TOP_K + slot]));
        }}
{reduction}

        {ctype} gated_shared = {ctype}(
            float(shared_factor[row])
            * float(shared_down[row * HIDDEN + column]));
        output[index] = {ctype}(float(routed_value) + float(gated_shared));
    """


def residual_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    hc: int = HC,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """Return the exact combine tail with the decoder residual store fused."""

    ctype, _ = _validate_params(rows, hidden, top_k, hc, dtype)
    base = source(rows=rows, hidden=hidden, top_k=top_k, dtype=dtype)
    stock_store = (
        f"output[index] = {ctype}(float(routed_value) + float(gated_shared));"
    )
    residual_store = f"""{ctype} block_out = {ctype}(
            float(routed_value) + float(gated_shared));
        for (uint stream = 0; stream < {hc}; ++stream) {{
            uint hidden_index =
                (row * {hc} + stream) * HIDDEN + column;
            {ctype} inject_value = inject[row * {hc} + stream];
            {ctype} product = {ctype}(
                float(block_out) * float(inject_value));
            output[hidden_index] = {ctype}(
                float(hyper[hidden_index]) + float(product));
        }}"""
    fused = base.replace(stock_store, residual_store)
    if fused == base:
        raise RuntimeError("Qwen4 M4 residual-tail store substitution failed")
    return fused


def launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return ((rows * hidden, 1, 1), (THREADS, 1, 1))


def residual_launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return launch_geometry(rows=rows, hidden=hidden)


def _build_combine_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _validate_params(rows, hidden, top_k, HC, dtype)
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_m4_combine_tail_r{rows}_h{hidden}_k{top_k}_{tag}",
        input_names=[
            "routed_down",
            "shared_down",
            "route_scores",
            "shared_factor",
        ],
        output_names=["output"],
        source=source(rows=rows, hidden=hidden, top_k=top_k, dtype=dtype),
        ensure_row_contiguous=True,
    )


@cache
def _combine_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_combine_kernel(rows, hidden, top_k, dtype)


def _build_residual_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    hc: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _validate_params(rows, hidden, top_k, hc, dtype)
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_m4_combine_residual_tail"
            f"_r{rows}_h{hidden}_k{top_k}_hc{hc}_{tag}"
        ),
        input_names=[
            "routed_down",
            "shared_down",
            "route_scores",
            "shared_factor",
            "hyper",
            "inject",
        ],
        output_names=["output"],
        source=residual_source(
            rows=rows, hidden=hidden, top_k=top_k, hc=hc, dtype=dtype
        ),
        ensure_row_contiguous=True,
    )


@cache
def _residual_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    hc: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_residual_kernel(rows, hidden, top_k, hc, dtype)


def bind(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[[Any, Any, Any, Any], mx.array]:
    global _KERNEL
    if (rows, hidden, top_k, dtype) == (ROWS, HIDDEN, TOP_K, mx.bfloat16):
        if _KERNEL is None:
            _KERNEL = _build_combine_kernel(rows, hidden, top_k, dtype)
        kernel = _KERNEL
    else:
        kernel = _combine_kernel(rows, hidden, top_k, dtype)
    grid, threadgroup = launch_geometry(rows=rows, hidden=hidden)

    def combine(routed_down, shared_down, route_scores, shared_factor):
        (output,) = kernel(
            inputs=[routed_down, shared_down, route_scores, shared_factor],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, hidden)],
            output_dtypes=[dtype],
        )
        return output

    return combine


def bind_residual_tail(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    hc: int = HC,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[[Any, Any, Any, Any, Any, Any], mx.array]:
    """Bind the combine plus exact decoder residual store."""

    global _RESIDUAL_KERNEL
    if (rows, hidden, top_k, hc, dtype) == (
        ROWS,
        HIDDEN,
        TOP_K,
        HC,
        mx.bfloat16,
    ):
        if _RESIDUAL_KERNEL is None:
            _RESIDUAL_KERNEL = _build_residual_kernel(
                rows, hidden, top_k, hc, dtype
            )
        kernel = _RESIDUAL_KERNEL
    else:
        kernel = _residual_kernel(rows, hidden, top_k, hc, dtype)
    grid, threadgroup = residual_launch_geometry(rows=rows, hidden=hidden)

    def residual_tail(
        routed_down,
        shared_down,
        route_scores,
        shared_factor,
        hyper,
        inject,
    ):
        (output,) = kernel(
            inputs=[
                routed_down,
                shared_down,
                route_scores,
                shared_factor,
                hyper,
                inject,
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, hc * hidden)],
            output_dtypes=[dtype],
        )
        return output.reshape(*hyper.shape)

    return residual_tail


__all__ = [
    "bind",
    "bind_residual_tail",
    "launch_geometry",
    "residual_launch_geometry",
    "residual_source",
    "source",
]
