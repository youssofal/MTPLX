# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Physical-M4 stock-QMM combine tail for Qwen4 Flash-Next."""

from __future__ import annotations

from typing import Any, Callable

import mlx.core as mx

from .qwen4_stream_dtype import kernel_suffix, specialize


ROWS = 4
HIDDEN = 2560
TOP_K = 10
THREADS = 256

#: Compiled kernels per (kernel, stream dtype); BF16 keeps the original names.
_KERNELS: dict[tuple[str, Any], Any] = {}


def _kernel(name: str, dtype, *, input_names, source_text):
    key = (name, dtype)
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name + kernel_suffix(dtype),
            input_names=input_names,
            output_names=["output"],
            source=specialize(source_text, dtype),
            ensure_row_contiguous=True,
        )
        _KERNELS[key] = kernel
    return kernel


def source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
) -> str:
    rows_i = int(rows)
    hidden_i = int(hidden)
    topk_i = int(top_k)
    if topk_i == 10:
        reduce_block = """        // Match MLX col_reduce_small for a ten-row BF16 strided reduction:
        // lanes 0 and 1 first fold rows 8 and 9, then lane 0 folds 1..7.
        bfloat routed_value = bfloat(
            float(routed_products[0]) + float(routed_products[8]));
        bfloat second = bfloat(
            float(routed_products[1]) + float(routed_products[9]));
        routed_value = bfloat(float(second) + float(routed_value));
        for (uint slot = 2; slot < 8; ++slot) {
            routed_value = bfloat(
                float(routed_products[slot]) + float(routed_value));
        }"""
    else:
        reduce_block = """        bfloat routed_value = routed_products[0];
        for (uint slot = 1; slot < TOP_K; ++slot) {
            routed_value = bfloat(
                float(routed_products[slot]) + float(routed_value));
        }"""
    return f"""
        using namespace metal;
        constexpr uint ROWS = {rows_i};
        constexpr uint HIDDEN = {hidden_i};
        constexpr uint TOP_K = {topk_i};

        uint index = thread_position_in_grid.x;
        if (index >= ROWS * HIDDEN) {{
            return;
        }}
        uint row = index / HIDDEN;
        uint column = index - row * HIDDEN;

        bfloat routed_products[TOP_K];
        for (uint slot = 0; slot < TOP_K; ++slot) {{
            bfloat down_value = routed_down[
                (row * TOP_K + slot) * HIDDEN + column];
            routed_products[slot] = bfloat(
                float(down_value) * float(route_scores[row * TOP_K + slot]));
        }}

{reduce_block}

        bfloat gated_shared = bfloat(
            float(shared_factor[row])
            * float(shared_down[row * HIDDEN + column]));
        output[index] = bfloat(float(routed_value) + float(gated_shared));
    """


def residual_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    hc_count: int = 4,
) -> str:
    """Return the exact combine tail with the decoder residual store fused."""

    hc_i = int(hc_count)
    base = source(rows=rows, hidden=hidden, top_k=top_k)
    stock_store = (
        "output[index] = bfloat(float(routed_value) + float(gated_shared));"
    )
    residual_store = f"""bfloat block_out = bfloat(
            float(routed_value) + float(gated_shared));
        for (uint stream = 0; stream < {hc_i}; ++stream) {{
            uint hidden_index =
                (row * {hc_i} + stream) * HIDDEN + column;
            bfloat inject_value = inject[row * {hc_i} + stream];
            bfloat product = bfloat(
                float(block_out) * float(inject_value));
            output[hidden_index] = bfloat(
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
    return ((int(rows) * int(hidden), 1, 1), (THREADS, 1, 1))


def residual_launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return launch_geometry(rows=rows, hidden=hidden)


def bind(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
) -> Callable[[Any, Any, Any, Any], mx.array]:
    rows_i, hidden_i, topk_i = int(rows), int(hidden), int(top_k)
    grid, threadgroup = launch_geometry(rows=rows_i, hidden=hidden_i)
    is_default = (rows_i, hidden_i, topk_i) == (ROWS, HIDDEN, TOP_K)
    tag = "" if is_default else f"_r{rows_i}_h{hidden_i}_k{topk_i}"

    def combine(routed_down, shared_down, route_scores, shared_factor):
        dtype = routed_down.dtype
        kernel = _kernel(
            "mtplx_qwen4_m4_combine_tail" + tag,
            dtype,
            input_names=[
                "routed_down",
                "shared_down",
                "route_scores",
                "shared_factor",
            ],
            source_text=source(rows=rows_i, hidden=hidden_i, top_k=topk_i),
        )
        (output,) = kernel(
            inputs=[routed_down, shared_down, route_scores, shared_factor],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows_i, hidden_i)],
            output_dtypes=[dtype],
        )
        return output

    return combine


def bind_residual_tail(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    hc_count: int = 4,
) -> Callable[[Any, Any, Any, Any, Any, Any], mx.array]:
    """Bind the physical-M4 combine plus exact decoder residual store (BF16 or FP16 stream)."""

    rows_i, hidden_i, topk_i, hc_i = int(rows), int(hidden), int(top_k), int(hc_count)
    grid, threadgroup = residual_launch_geometry(rows=rows_i, hidden=hidden_i)
    is_default = (rows_i, hidden_i, topk_i, hc_i) == (ROWS, HIDDEN, TOP_K, 4)
    tag = "" if is_default else f"_r{rows_i}_h{hidden_i}_k{topk_i}_hc{hc_i}"

    def residual_tail(
        routed_down,
        shared_down,
        route_scores,
        shared_factor,
        hyper,
        inject,
    ):
        dtype = hyper.dtype
        kernel = _kernel(
            "mtplx_qwen4_m4_combine_residual_tail" + tag,
            dtype,
            input_names=[
                "routed_down",
                "shared_down",
                "route_scores",
                "shared_factor",
                "hyper",
                "inject",
            ],
            source_text=residual_source(
                rows=rows_i, hidden=hidden_i, top_k=topk_i, hc_count=hc_i
            ),
        )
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
            output_shapes=[(rows_i, hc_i * hidden_i)],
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
