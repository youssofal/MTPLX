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

from . import qwen4_m4_routed_down as _down
from .qwen4_stream_dtype import kernel_suffix, specialize


ROWS = 4
HIDDEN = 2560
TOP_K = 10
THREADS = 256

#: Compiled kernels per (kernel, stream dtype); BF16 keeps the original names.
_KERNELS: dict[tuple[str, Any], Any] = {}


def _kernel(
    name: str,
    dtype,
    *,
    input_names,
    source_text,
    header_text: str | None = None,
):
    key = (name, dtype)
    kernel = _KERNELS.get(key)
    if kernel is None:
        kwargs: dict[str, Any] = {
            "name": name + kernel_suffix(dtype),
            "input_names": input_names,
            "output_names": ["output"],
            "source": specialize(source_text, dtype),
            "ensure_row_contiguous": True,
        }
        if header_text is not None:
            kwargs["header"] = specialize(header_text, dtype)
        kernel = mx.fast.metal_kernel(**kwargs)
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
        reduce_block = """        // Match MLX col_reduce_small: 8 strided partial sums initialized to
        // +0.0 (normalizing -0.0), then folded in ascending lane order.
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0; first < min(TOP_K, 8u); ++first) {
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {
                part = bfloat(float(routed_products[slot]) + float(part));
            }
            routed_value = (first == 0u)
                ? part
                : bfloat(float(part) + float(routed_value));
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


# ---------------------------------------------------------------------------
# Routed-down parallel reduction helpers (shared by stage3, moe_shared, and
# moe_rows).  When ``k % 512 == 0`` and ``hidden % 8 == 0`` (e.g. Qwen4-35B-A3B
# with ``k=512, hidden=2048``), MLX's affine q4 ``gather_qmm`` dispatches
# ``qmv_fast_impl`` (16 values/thread, 512-element block) rather than guarded
# ``qmv_impl`` (8 values/thread, 256-element block).  These helpers emit the
# matching fast path for ``k % 512 == 0`` and delegate to ``qwen4_m4_routed_down``
# otherwise so Flash-Next (``k=640``) keeps its shipped sources byte for byte.
# ---------------------------------------------------------------------------

_COL_REDUCE_SMALL_FOLD = """    bfloat routed_value = bfloat(0.0f);
    for (uint first = 0; first < min(TOP_K, 8u); ++first) {
        bfloat part = bfloat(0.0f);
        for (uint slot = first; slot < TOP_K; slot += 8u) {
            bfloat down_value = bfloat(dots[slot][out]);
            bfloat product = bfloat(
                float(down_value) * float(route_scores[row * TOP_K + slot]));
            part = bfloat(float(product) + float(part));
        }
        routed_value = (first == 0u)
            ? part
            : bfloat(float(part) + float(routed_value));
    }"""

_DOWN_NAIVE_FOLD = """    bfloat routed_value = bfloat(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        bfloat down_value = bfloat(dots[slot][out]);
        bfloat product = bfloat(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
        routed_value = (order_index == 0)
            ? product
            : bfloat(float(product) + float(routed_value));
    }"""


def routed_down_uses_fast(k: int, hidden: int) -> bool:
    """True when MLX's 4-bit affine ``gather_qmm`` picks ``qmv_fast_impl``."""

    return int(k) % 512 == 0 and int(hidden) % 8 == 0


def routed_down_parallel_simdgroups(top_k: int) -> int:
    """Simdgroups per threadgroup for the parallel routed-down slots."""

    return _down._parallel_simdgroups(int(top_k))


def routed_down_header(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = _down.K,
    hidden: int = HIDDEN,
) -> str:
    """Return the exact 4-bit routed-down header matching MLX's kernel choice."""

    gs = int(group_size)
    if gs not in _down.GROUP_SIZES:
        raise ValueError(
            f"routed down kernel: group size {gs} is not one of {_down.GROUP_SIZES}"
        )
    rows_i, topk_i, k_i, hidden_i = int(rows), int(top_k), int(k), int(hidden)
    if not routed_down_uses_fast(k_i, hidden_i):
        return _down._header_for(
            rows=rows_i, top_k=topk_i, k=k_i, hidden=hidden_i, group_size=gs
        )
    return f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    constant constexpr uint ROWS = {rows_i};
    constant constexpr uint TOP_K = {topk_i};
    constant constexpr uint K = {k_i};
    constant constexpr uint HIDDEN = {hidden_i};
    constant constexpr uint GROUP_SIZE = {gs};
    constant constexpr uint VALUES_PER_THREAD = 16;
    constant constexpr uint BLOCK_SIZE = VALUES_PER_THREAD * 32;
    constant constexpr uint OUTPUTS_PER_SIMD = 4;
    constant constexpr uint OUTPUTS_PER_THREADGROUP = 8;
    constant constexpr uint WEIGHT_BYTES_PER_ROW = K / 2;
    constant constexpr uint GROUPS_PER_ROW = K / GROUP_SIZE;

    inline float load_q4_vector(
        const device bfloat* x,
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


def routed_down_parallel_body(
    *,
    top_k: int = TOP_K,
    k: int = _down.K,
    hidden: int = HIDDEN,
    hc_count: int = 4,
    residual: bool = True,
) -> str:
    """Return the parallel routed-down body matching MLX's 4-bit ``gather_qmm``."""

    topk_i, k_i, hidden_i, hc_i = int(top_k), int(k), int(hidden), int(hc_count)
    if not routed_down_uses_fast(k_i, hidden_i):
        base = _down._PARALLEL_RESIDUAL_SOURCE if residual else _down._PARALLEL_SHARED_SOURCE
        if topk_i == TOP_K and hc_i == 4:
            return base
        body = _down._specialize_parallel_body(base, top_k=topk_i, hc_count=hc_i)
        if topk_i != 10 and _DOWN_NAIVE_FOLD in body:
            body = body.replace(_DOWN_NAIVE_FOLD, _COL_REDUCE_SMALL_FOLD, 1)
        return body

    psg = routed_down_parallel_simdgroups(topk_i)
    if residual:
        tail_store = f"""    bfloat block_out = bfloat(
        float(routed_value) + float(gated_shared));
    for (uint stream = 0; stream < {hc_i}; ++stream) {{
        uint hidden_index = row * {hc_i} * HIDDEN + stream * HIDDEN + column;
        bfloat inject_value = inject[row * {hc_i} + stream];
        bfloat product = bfloat(
            float(block_out) * float(inject_value));
        output[hidden_index] = bfloat(
            float(hyper[hidden_index]) + float(product));
    }}"""
    else:
        tail_store = """    output[index] = bfloat(
        float(routed_value) + float(gated_shared));"""

    return f"""
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base = output_tile * OUTPUTS_PER_SIMD;
    threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];

    for (uint pass = 0; pass < TOP_K / {psg}; ++pass) {{
        const uint slot = simd_group + pass * {psg};
        const uint expert = expert_ids[row * TOP_K + slot];
        const device bfloat* x =
            routed_h + (size_t)(row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * (VALUES_PER_THREAD / 2);
        const device bfloat* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device bfloat* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {{0.0f}};
        for (uint kk = 0; kk < K; kk += BLOCK_SIZE) {{
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector(x, x_thread);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                result[out] += qdot_q4(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum);
            }}
            w += BLOCK_SIZE / 2;
            scale += BLOCK_SIZE / GROUP_SIZE;
            bias += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }}
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
            result[out] = simd_sum(result[out]);
        }}
        if (lane == 0) {{
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                dots[slot][out] = result[out];
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = simd_group * 32 + lane;
    if (out >= OUTPUTS_PER_SIMD) {{
        return;
    }}
{_COL_REDUCE_SMALL_FOLD}

    const uint column = output_base + out;
    const uint index = row * HIDDEN + column;
    bfloat gated_shared = bfloat(
        float(shared_factor[row]) * float(shared_down[index]));
{tail_store}
"""


def bind_routed_down_reduce(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = _down.K,
    hidden: int = HIDDEN,
) -> Callable[..., mx.array]:
    """Bind the exact parallel routed-down + shared-add tail (fast or guarded)."""

    group_size_i = int(group_size)
    rows_i, topk_i, k_i, hidden_i = int(rows), int(top_k), int(k), int(hidden)
    if not _down.routed_down_supported(
        hidden_i, k_i, topk_i, rows=rows_i, group_size=group_size_i
    ):
        raise ValueError(
            f"unsupported routed_down geometry: rows={rows_i}, top_k={topk_i}, "
            f"k={k_i}, hidden={hidden_i}, group_size={group_size_i}"
        )
    if not routed_down_uses_fast(k_i, hidden_i) and topk_i == TOP_K:
        return _down.bind(
            group_size_i, rows=rows_i, top_k=topk_i, k=k_i, hidden=hidden_i
        )
    grid, threadgroup = _down.parallel_launch_geometry(
        rows=rows_i, hidden=hidden_i, top_k=topk_i
    )
    fast_tag = "_fast" if routed_down_uses_fast(k_i, hidden_i) else ""
    kname = (
        _down.kernel_name(
            f"mtplx_qwen4_m4_routed_down_parallel_shared_tail{fast_tag}",
            group_size_i,
        )
        + f"_r{rows_i}_k{topk_i}_d{k_i}_h{hidden_i}"
    )
    hdr = routed_down_header(
        group_size_i, rows=rows_i, top_k=topk_i, k=k_i, hidden=hidden_i
    )
    src = routed_down_parallel_body(
        top_k=topk_i, k=k_i, hidden=hidden_i, residual=False
    )

    def routed_down_reduce(
        routed_h,
        weights,
        scales,
        biases,
        expert_ids,
        route_scores,
        shared_down,
        shared_factor,
    ):
        dtype = routed_h.dtype
        kernel = _kernel(
            kname,
            dtype,
            input_names=[
                "routed_h",
                "weights",
                "scales",
                "biases",
                "expert_ids",
                "route_scores",
                "shared_down",
                "shared_factor",
            ],
            header_text=hdr,
            source_text=src,
        )
        (output,) = kernel(
            inputs=[
                routed_h,
                weights,
                scales,
                biases,
                expert_ids,
                route_scores,
                shared_down,
                shared_factor,
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows_i, hidden_i)],
            output_dtypes=[dtype],
        )
        return output

    return routed_down_reduce


def bind_routed_down_residual_tail(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = _down.K,
    hidden: int = HIDDEN,
    hc_count: int = 4,
) -> Callable[..., mx.array]:
    """Bind the exact parallel routed-down + residual tail (fast or guarded)."""

    group_size_i = int(group_size)
    rows_i, topk_i, k_i, hidden_i, hc_i = (
        int(rows),
        int(top_k),
        int(k),
        int(hidden),
        int(hc_count),
    )
    if not _down.routed_down_supported(
        hidden_i, k_i, topk_i, rows=rows_i, hc_count=hc_i, group_size=group_size_i
    ):
        raise ValueError(
            f"unsupported routed_down_residual_tail geometry: rows={rows_i}, "
            f"top_k={topk_i}, k={k_i}, hidden={hidden_i}, hc_count={hc_i}, "
            f"group_size={group_size_i}"
        )
    if not routed_down_uses_fast(k_i, hidden_i) and topk_i == TOP_K:
        return _down.bind_residual_tail(
            group_size_i,
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            hc_count=hc_i,
        )
    grid, threadgroup = _down.parallel_launch_geometry(
        rows=rows_i, hidden=hidden_i, top_k=topk_i
    )
    fast_tag = "_fast" if routed_down_uses_fast(k_i, hidden_i) else ""
    kname = (
        _down.kernel_name(
            f"mtplx_qwen4_m4_routed_down_parallel_residual_tail{fast_tag}",
            group_size_i,
        )
        + f"_r{rows_i}_k{topk_i}_d{k_i}_h{hidden_i}_hc{hc_i}"
    )
    hdr = routed_down_header(
        group_size_i, rows=rows_i, top_k=topk_i, k=k_i, hidden=hidden_i
    )
    src = routed_down_parallel_body(
        top_k=topk_i, k=k_i, hidden=hidden_i, hc_count=hc_i, residual=True
    )

    def routed_down_residual_tail(
        routed_h,
        weights,
        scales,
        biases,
        expert_ids,
        route_scores,
        shared_down,
        shared_factor,
        hyper,
        inject,
    ):
        dtype = hyper.dtype
        kernel = _kernel(
            kname,
            dtype,
            input_names=[
                "routed_h",
                "weights",
                "scales",
                "biases",
                "expert_ids",
                "route_scores",
                "shared_down",
                "shared_factor",
                "hyper",
                "inject",
            ],
            header_text=hdr,
            source_text=src,
        )
        (output,) = kernel(
            inputs=[
                routed_h,
                weights,
                scales,
                biases,
                expert_ids,
                route_scores,
                shared_down,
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

    return routed_down_residual_tail


__all__ = [
    "bind",
    "bind_residual_tail",
    "bind_routed_down_reduce",
    "bind_routed_down_residual_tail",
    "launch_geometry",
    "residual_launch_geometry",
    "residual_source",
    "routed_down_header",
    "routed_down_parallel_body",
    "routed_down_parallel_simdgroups",
    "routed_down_uses_fast",
    "source",
]
