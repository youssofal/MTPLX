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

from functools import lru_cache
import os
import struct
from typing import Any, Callable

import mlx.core as mx

from . import qwen4_m4_routed_down as _down
from .moe_persistent_m27 import agx3_or_newer, stream_load_metal_header, stream_weight_hint_enabled
from .qwen4_stream_dtype import kernel_suffix, specialize


ROWS = 4
HIDDEN = 2560
TOP_K = 10
THREADS = 256
M1_MAX_THREADS = 704
MAX_METAL_GRID_TGS = 65535

#: Env gate for fused deferred HC residual combine + grouped RMSNorm (default ON).
DEFERRED_COMBINE_ENV = "MTPLX_QWEN4_DEFERRED_COMBINE"
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_SUPPORTED_STREAM_DTYPES = (mx.bfloat16, mx.float16)

_DEFERRED_COMBINE_STATS: dict[str, int] = {
    "hits": 0,
    "skips_disabled": 0,
    "skips_unsupported": 0,
    "flushes_ple": 0,
    "flushes_tap": 0,
    "flushes_final": 0,
    "flushes_boundary": 0,
}


def deferred_combine_enabled() -> bool:
    """Return True unless ``MTPLX_QWEN4_DEFERRED_COMBINE`` explicitly disables it."""

    raw = os.environ.get(DEFERRED_COMBINE_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _OFF_VALUES


def deferred_combine_explicitly_enabled() -> bool:
    """Return True when ``MTPLX_QWEN4_DEFERRED_COMBINE`` is explicitly set truthy."""

    raw = os.environ.get(DEFERRED_COMBINE_ENV)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() not in _OFF_VALUES


def deferred_combine_stats() -> dict[str, int]:
    """Return process-lifetime deferred combine + HC RMSNorm dispatch counters."""

    return dict(_DEFERRED_COMBINE_STATS)


def reset_deferred_combine_stats() -> None:
    """Zero deferred combine + HC RMSNorm dispatch counters (tests & diagnostics)."""

    for key in _DEFERRED_COMBINE_STATS:
        _DEFERRED_COMBINE_STATS[key] = 0


def record_deferred_combine_event(key: str) -> None:
    """Increment one module-level deferred combine counter (trace/dispatch time only)."""

    _DEFERRED_COMBINE_STATS[key] = _DEFERRED_COMBINE_STATS.get(key, 0) + 1


def deferred_combine_supported(
    hyper: Any,
    branch: Any,
    inject: Any,
    gamma: Any,
    *,
    hidden: int,
    hc_count: int,
) -> bool:
    """Check shape, dtype, threadgroup ceiling, and Metal grid bounds for deferred combine."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    hidden_i, hc_i = int(hidden), int(hc_count)
    if hidden_i <= 0 or hc_i < 1 or (hidden_i + THREADS - 1) // THREADS > 32:
        return False
    if THREADS > M1_MAX_THREADS:
        return False
    dtype = getattr(hyper, "dtype", None)
    if dtype not in _SUPPORTED_STREAM_DTYPES:
        return False
    if (
        getattr(branch, "dtype", None) != dtype
        or getattr(inject, "dtype", None) != dtype
        or getattr(gamma, "dtype", None) != dtype
    ):
        return False
    stream_width = hc_i * hidden_i
    total = int(hyper.size)
    if total <= 0 or total % stream_width != 0:
        return False
    rows_i = total // stream_width
    if rows_i > MAX_METAL_GRID_TGS or hc_i > MAX_METAL_GRID_TGS:
        return False
    return (
        int(branch.size) == rows_i * hidden_i
        and int(inject.size) == rows_i * hc_i
        and int(gamma.size) == stream_width
    )

#: Compiled kernels per (kernel, stream dtype); BF16 keeps the original names.
_KERNELS: dict[tuple[str, Any], Any] = {}


def _kernel(
    name: str,
    dtype,
    *,
    input_names,
    source_text,
    header_text: str | None = None,
    output_names: list[str] | None = None,
    cache_tag: Any = None,
):
    key = (name, dtype, cache_tag) if cache_tag is not None else (name, dtype)
    kernel = _KERNELS.get(key)
    if kernel is None:
        kwargs: dict[str, Any] = {
            "name": name + kernel_suffix(dtype),
            "input_names": input_names,
            "output_names": output_names or ["output"],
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
    stream_hint: bool | None = None,
) -> str:
    """Return the exact 4-bit routed-down header matching MLX's kernel choice."""

    gs = int(group_size)
    if gs not in _down.GROUP_SIZES:
        raise ValueError(
            f"routed down kernel: group size {gs} is not one of {_down.GROUP_SIZES}"
        )
    rows_i, topk_i, k_i, hidden_i = int(rows), int(top_k), int(k), int(hidden)
    use_hint = stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    if not routed_down_uses_fast(k_i, hidden_i):
        return _down._header_for(
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            group_size=gs,
            stream_hint=use_hint,
        )
    return f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {stream_load_metal_header(use_hint)}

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
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        const ushort ws[4] = {{
            ushort(w2.x & 0xffffu),
            ushort(w2.x >> 16),
            ushort(w2.y & 0xffffu),
            ushort(w2.y >> 16),
        }};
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
        use_hint = stream_weight_hint_enabled()
        st_tag = "" if use_hint == agx3_or_newer() else ("_stream" if use_hint else "_nostream")
        hdr = routed_down_header(
            group_size_i,
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            stream_hint=use_hint,
        )
        kernel = _kernel(
            kname + st_tag,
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
            cache_tag=use_hint,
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
        use_hint = stream_weight_hint_enabled()
        st_tag = "" if use_hint == agx3_or_newer() else ("_stream" if use_hint else "_nostream")
        hdr = routed_down_header(
            group_size_i,
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            stream_hint=use_hint,
        )
        kernel = _kernel(
            kname + st_tag,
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
            cache_tag=use_hint,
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


# ---------------------------------------------------------------------------
# Fused post-FFN epilogue helpers (Class-A bit-exact, BF16 & FP16, TG = 256):
#
# 1. ``add_residual_source`` / ``bind_add_residual``: fuses
#    ``block_out = T(routed_out + shared_out)`` with the multi-stream
#    hyper-connection residual update in 1 launch (replaces 2 separate
#    launches on unfused-shared blocks).
# 2. ``deferred_combine_hc_norm_source`` / ``bind_deferred_combine_hc_norm``:
#    fuses a deferred post-FFN (or post-mixer) residual combine
#    ``hyper' = T(hyper + T(branch * inject))`` directly into the next
#    sublayer's per-stream grouped RMSNorm (``normed = T(T(hyper' * rsqrt) * gamma)``)
#    while keeping every updated stream element in registers -- cutting 1 full
#    Metal dispatch (-40 on 40L 35B, -48 on 48L Flash-Next) AND 1 full
#    ``[rows, hc_count, hidden]`` DRAM read per layer!
# ---------------------------------------------------------------------------


def add_residual_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    hc_count: int = 4,
) -> str:
    """Fused ``(routed_out + shared_out)`` + multi-stream HC residual write."""

    rows_i, hidden_i, hc_i = int(rows), int(hidden), int(hc_count)
    return f"""
    using namespace metal;
    constexpr uint ROWS = {rows_i}u;
    constexpr uint HIDDEN = {hidden_i}u;
    constexpr uint HC = {hc_i}u;

    const uint index = thread_position_in_grid.x;
    if (index >= ROWS * HIDDEN) {{
        return;
    }}
    const uint row = index / HIDDEN;
    const uint col = index - row * HIDDEN;
    const bfloat block_out = bfloat(float(routed_out[index]) + float(shared_out[index]));
    #pragma clang loop unroll(full)
    for (uint stream = 0u; stream < HC; ++stream) {{
        const size_t h_idx = ((size_t)row * HC + stream) * HIDDEN + col;
        const bfloat prod = bfloat(float(block_out) * float(inject[row * HC + stream]));
        output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
    }}
    """


def bind_add_residual(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    hc_count: int = 4,
) -> Callable[[Any, Any, Any, Any], mx.array]:
    """Bind fused ``routed_out + shared_out`` + exact HC residual write (1 dispatch)."""

    rows_i, hidden_i, hc_i = int(rows), int(hidden), int(hc_count)
    grid, threadgroup = launch_geometry(rows=rows_i, hidden=hidden_i)
    kname = f"mtplx_qwen4_add_residual_r{rows_i}_h{hidden_i}_hc{hc_i}"
    src = add_residual_source(rows=rows_i, hidden=hidden_i, hc_count=hc_i)

    def add_residual(routed_out, shared_out, hyper, inject):
        dtype = hyper.dtype
        kernel = _kernel(
            kname,
            dtype,
            input_names=["routed_out", "shared_out", "hyper", "inject"],
            source_text=src,
        )
        (output,) = kernel(
            inputs=[
                routed_out.reshape(rows_i, hidden_i),
                shared_out.reshape(rows_i, hidden_i),
                hyper,
                inject,
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows_i, hc_i * hidden_i)],
            output_dtypes=[dtype],
        )
        return output.reshape(*hyper.shape)

    return add_residual


def deferred_combine_hc_norm_source(
    *,
    hidden: int = HIDDEN,
    hc_count: int = 4,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> str:
    """Fused deferred residual combine + next-sublayer grouped HC RMSNorm (Class A).

    One threadgroup of 256 threads (8 simdgroups, well below M1's 704-thread
    ceiling) owns one ``(stream, row)`` pair, updates ``updated_hyper`` with
    exact two-rounding 16-bit parity, keeps the updated values in registers,
    reduces ``sum(v * v)`` in MLX's exact 4-wide virtual-lane single-row
    RMSNorm order (for ``hidden <= 4096`` divisible by 4, covering 35B
    ``2048`` and Flash-Next ``2560``) with ``metal::precise::divide`` and
    ``metal::precise::rsqrt``, and emits ``normed`` in the same single dispatch
    (zero extra read of ``[rows, hc_count, hidden]``).
    """

    hidden_i, hc_i = int(hidden), int(hc_count)
    if hidden_i <= 0 or hc_i < 1:
        raise ValueError(f"invalid deferred combine shape: hidden={hidden_i}, hc_count={hc_i}")
    if THREADS > M1_MAX_THREADS:
        raise ValueError(f"threadgroup {THREADS} exceeds M1 ceiling {M1_MAX_THREADS}")
    if hidden_i <= 4096 and hidden_i % 4 == 0:
        vlanes = hidden_i // 4
        rounds = (vlanes + THREADS - 1) // THREADS
        vsgs = (vlanes + 31) // 32
        gamma_expr = (
            f"(float(gamma[(size_t)stream * HIDDEN + e]) + float({float(weight_offset)!r}f))"
            if float(weight_offset) != 0.0
            else "float(gamma[(size_t)stream * HIDDEN + e])"
        )
        return f"""
    using namespace metal;
    constexpr uint HIDDEN = {hidden_i}u;
    constexpr uint HC = {hc_i}u;
    constexpr uint TG = {THREADS}u;
    constexpr uint VL = {vlanes}u;
    constexpr uint ROUNDS = {rounds}u;
    constexpr uint VS = {vsgs}u;
    constexpr float EPS = {float(eps)!r}f;

    const uint stream = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float partial[32];
    threadgroup float inv_scale[1];

    const float inj = float(inject[(size_t)row * HC + stream]);
    const size_t stream_base = ((size_t)row * HC + stream) * HIDDEN;
    const size_t branch_base = (size_t)row * HIDDEN;

    bfloat vals[ROUNDS][4];
    float sums[ROUNDS];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        float total = 0.0f;
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat prod = bfloat(float(branch[branch_base + e]) * inj);
                const bfloat upd = bfloat(float(hyper[stream_base + e]) + float(prod));
                updated_hyper[stream_base + e] = upd;
                vals[k][i] = upd;
                const float fv = float(upd);
                total += fv * fv;
            }}
        }}
        sums[k] = total;
    }}

    if (sg == 0u) {{
        partial[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const float s = simd_sum(sums[k]);
        const uint vs = sg + (TG / 32u) * k;
        if (lane == 0u && vs < VS) {{
            partial[vs] = s;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const float total_ss = simd_sum(partial[lane]);
        if (lane == 0u) {{
            inv_scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total_ss, float(HIDDEN)) + EPS
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_scale[0];

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat scaled = bfloat(float(vals[k][i]) * inv_rms);
                normed[stream_base + e] = bfloat(float(scaled) * {gamma_expr});
            }}
        }}
    }}
    """

    if hidden_i <= 8192 and hidden_i % 4 == 0:
        pass_values = 4096
        passes = (hidden_i + pass_values - 1) // pass_values
        rounds = 4  # 256 threads x 4 rounds = 1,024 virtual lanes matching looped RMSNorm
        gamma_expr = (
            f"(float(gamma[(size_t)stream * HIDDEN + e]) + float({float(weight_offset)!r}f))"
            if float(weight_offset) != 0.0
            else "float(gamma[(size_t)stream * HIDDEN + e])"
        )
        return f"""
    using namespace metal;
    constexpr uint HIDDEN = {hidden_i}u;
    constexpr uint HC = {hc_i}u;
    constexpr uint TG = {THREADS}u;
    constexpr uint PASS_VALUES = {pass_values}u;
    constexpr uint PASSES = {passes}u;
    constexpr uint ROUNDS = {rounds}u;
    constexpr float EPS = {float(eps)!r}f;

    const uint stream = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float partial[32];
    threadgroup float inv_scale[1];

    const float inj = float(inject[(size_t)row * HC + stream]);
    const size_t stream_base = ((size_t)row * HC + stream) * HIDDEN;
    const size_t branch_base = (size_t)row * HIDDEN;

    bfloat vals[ROUNDS][PASSES][4];
    float sums[ROUNDS];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < PASSES; ++p) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < HIDDEN) {{
                    const bfloat prod = bfloat(float(branch[branch_base + e]) * inj);
                    const bfloat upd = bfloat(float(hyper[stream_base + e]) + float(prod));
                    updated_hyper[stream_base + e] = upd;
                    vals[k][p][i] = upd;
                    const float fv = float(upd);
                    total += fv * fv;
                }}
            }}
        }}
        sums[k] = total;
    }}

    if (sg == 0u) {{
        partial[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const float s = simd_sum(sums[k]);
        if (lane == 0u) {{
            partial[sg + (TG / 32u) * k] = s;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const float total_ss = simd_sum(partial[lane]);
        if (lane == 0u) {{
            inv_scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total_ss, float(HIDDEN)) + EPS
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_scale[0];

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < PASSES; ++p) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < HIDDEN) {{
                    const bfloat scaled = bfloat(float(vals[k][p][i]) * inv_rms);
                    normed[stream_base + e] = bfloat(float(scaled) * {gamma_expr});
                }}
            }}
        }}
    }}
    """

    elems_per_thread = (hidden_i + THREADS - 1) // THREADS
    if elems_per_thread > 32:
        raise ValueError(
            f"hidden={hidden_i} exceeds register tile capacity ({32 * THREADS})"
        )
    gamma_expr = (
        f"(float(gamma[(size_t)stream * HIDDEN + d]) + float({float(weight_offset)!r}f))"
        if float(weight_offset) != 0.0
        else "float(gamma[(size_t)stream * HIDDEN + d])"
    )
    return f"""
    using namespace metal;
    constexpr uint HIDDEN = {hidden_i}u;
    constexpr uint HC = {hc_i}u;
    constexpr uint TG = {THREADS}u;
    constexpr uint NSG = TG / 32u;
    constexpr uint EPT = {elems_per_thread}u;
    constexpr float EPS = {float(eps)!r}f;

    const uint stream = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float sg_sum[NSG];

    const float inj = float(inject[(size_t)row * HC + stream]);
    const size_t stream_base = ((size_t)row * HC + stream) * HIDDEN;
    const size_t branch_base = (size_t)row * HIDDEN;

    float vals[EPT];
    float local_ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < EPT; ++i) {{
        const uint d = tid + i * TG;
        if (d < HIDDEN) {{
            const bfloat prod = bfloat(float(branch[branch_base + d]) * inj);
            const bfloat upd = bfloat(float(hyper[stream_base + d]) + float(prod));
            updated_hyper[stream_base + d] = upd;
            const float fv = float(upd);
            vals[i] = fv;
            local_ss += fv * fv;
        }} else {{
            vals[i] = 0.0f;
        }}
    }}

    const float warp_ss = simd_sum(local_ss);
    if (lane == 0u) {{
        sg_sum[sg] = warp_ss;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float cand = (lane < NSG) ? sg_sum[lane] : 0.0f;
    const float total_ss = simd_sum(cand);
    const float inv_rms = metal::precise::rsqrt(
        metal::precise::divide(total_ss, float(HIDDEN)) + EPS
    );

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < EPT; ++i) {{
        const uint d = tid + i * TG;
        if (d < HIDDEN) {{
            const bfloat scaled = bfloat(vals[i] * inv_rms);
            normed[stream_base + d] = bfloat(float(scaled) * {gamma_expr});
        }}
    }}
    """


def deferred_combine_hc_norm_launch_geometry(
    *,
    rows: int = ROWS,
    hc_count: int = 4,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(grid, threadgroup)`` in threads (1 TG of 256 threads per ``(stream, row)``)."""

    return ((int(hc_count) * THREADS, int(rows), 1), (THREADS, 1, 1))


def bind_deferred_combine_hc_norm(
    *,
    hidden: int = HIDDEN,
    hc_count: int = 4,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> Callable[[Any, Any, Any, Any], tuple[mx.array, mx.array]]:
    """Bind the fused deferred post-FFN combine + next-layer grouped HC RMSNorm kernel.

    Returns ``(updated_hyper, normed)`` in a single Metal dispatch (both shaped
    to match ``hyper.shape``).
    """

    hidden_i, hc_i = int(hidden), int(hc_count)
    eps_f, off_f = float(eps), float(weight_offset)
    src = deferred_combine_hc_norm_source(
        hidden=hidden_i, hc_count=hc_i, eps=eps_f, weight_offset=off_f
    )
    hdr = "#include <metal_simdgroup>\n#include <metal_stdlib>\n"
    off_tag = (
        ""
        if off_f == 0.0
        else f"_off{str(off_f).replace('-', 'm').replace('.', 'p')}"
    )
    eps_tag = (
        ""
        if eps_f == 1e-6
        else f"_e{struct.unpack('<I', struct.pack('<f', eps_f))[0]:08x}"
    )
    kname = f"mtplx_qwen4_deferred_combine_hc_norm_h{hidden_i}_hc{hc_i}{off_tag}{eps_tag}"

    def run(branch, hyper, inject, gamma):
        dtype = hyper.dtype
        rows_i = int(hyper.size // (hc_i * hidden_i))
        if rows_i == 0:
            return hyper, hyper
        if rows_i > MAX_METAL_GRID_TGS or hc_i > MAX_METAL_GRID_TGS:
            raise ValueError(
                f"deferred_combine_hc_norm grid ({hc_i}, {rows_i}) exceeds Metal {MAX_METAL_GRID_TGS} TG limit"
            )
        grid, threadgroup = deferred_combine_hc_norm_launch_geometry(
            rows=rows_i, hc_count=hc_i
        )
        kernel = _kernel(
            kname,
            dtype,
            input_names=["branch", "hyper", "inject", "gamma"],
            output_names=["updated_hyper", "normed"],
            header_text=hdr,
            source_text=src,
            cache_tag=(eps_f, off_f),
        )
        updated_hyper, normed = kernel(
            inputs=[branch.reshape(rows_i, hidden_i), hyper, inject, gamma],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows_i, hc_i * hidden_i), (rows_i, hc_i * hidden_i)],
            output_dtypes=[dtype, dtype],
        )
        return updated_hyper.reshape(*hyper.shape), normed.reshape(*hyper.shape)

    return run


@lru_cache(maxsize=64)
def cached_deferred_combine_hc_norm(
    hidden: int,
    hc_count: int = 4,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> Callable[[Any, Any, Any, Any], tuple[mx.array, mx.array]]:
    """Cached wrapper around :func:`bind_deferred_combine_hc_norm` (zero per-call formatting)."""

    return bind_deferred_combine_hc_norm(
        hidden=int(hidden),
        hc_count=int(hc_count),
        eps=float(eps),
        weight_offset=float(weight_offset),
    )


__all__ = [
    "DEFERRED_COMBINE_ENV",
    "M1_MAX_THREADS",
    "add_residual_source",
    "bind",
    "bind_add_residual",
    "bind_deferred_combine_hc_norm",
    "bind_residual_tail",
    "bind_routed_down_reduce",
    "bind_routed_down_residual_tail",
    "cached_deferred_combine_hc_norm",
    "deferred_combine_enabled",
    "deferred_combine_explicitly_enabled",
    "deferred_combine_hc_norm_launch_geometry",
    "deferred_combine_hc_norm_source",
    "deferred_combine_stats",
    "deferred_combine_supported",
    "launch_geometry",
    "record_deferred_combine_event",
    "reset_deferred_combine_stats",
    "residual_launch_geometry",
    "residual_source",
    "routed_down_header",
    "routed_down_parallel_body",
    "routed_down_parallel_simdgroups",
    "routed_down_uses_fast",
    "source",
]
