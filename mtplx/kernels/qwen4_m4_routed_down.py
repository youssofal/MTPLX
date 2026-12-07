"""Exact fixed-M4 q4 routed-down reduction for Qwen4 Flash-Next."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import mlx.core as mx

ROWS = 4
TOP_K = 10
K = 640
HIDDEN = 2560
GROUP_SIZE = 32
HC = 4
THREADS = 64
OUTPUTS_PER_THREADGROUP = 8

_ROUTED_KERNEL: Any | None = None
_TAIL_KERNEL: Any | None = None
_RESIDUAL_TAIL_KERNEL: Any | None = None
_PARALLEL_RESIDUAL_KERNEL: Any | None = None

#: The routed reduction and the residual tail in one dispatch, with the
#: selected slots' dot products in parallel simdgroups: each (slot, output)
#: dot is _ROUTED_SOURCE's code, lane for lane, so it keeps its bits; the
#: combine then runs in SLOT_ORDER with the same dtype boundaries, and the
#: tail is _RESIDUAL_TAIL_SOURCE's arithmetic. Default Flash-Next uses five
#: simdgroups owning two slots each; TOP_K=8 defaults to eight simdgroups
#: owning one slot each (TG=256, M1-safe).
PARALLEL_SIMDGROUPS = 5
PARALLEL_THREADS = 32 * PARALLEL_SIMDGROUPS

_SUPPORTED_TOP_K = (8, 10)
_SUPPORTED_GROUP_SIZES = (32, 64)


def _metal_dtype(dtype: mx.Dtype) -> tuple[str, str]:
    if dtype == mx.bfloat16:
        return ("bfloat", "bf16")
    if dtype == mx.float16:
        return ("half", "fp16")
    raise ValueError(
        f"qwen4_m4_routed_down: unsupported dtype {dtype} "
        "(want bfloat16 or float16)"
    )


def default_parallel_simdgroups(top_k: int) -> int:
    """Return the default M1-safe simdgroup count (TG <= 256) for ``top_k``."""

    if top_k == 10:
        return 5
    if top_k == 8:
        return 8
    raise ValueError(
        f"qwen4_m4_routed_down: top_k={top_k} (want one of {_SUPPORTED_TOP_K})"
    )


def _resolve_parallel_simdgroups(
    top_k: int,
    parallel_simdgroups: int | None,
) -> int:
    if top_k not in _SUPPORTED_TOP_K:
        raise ValueError(
            f"qwen4_m4_routed_down: top_k={top_k} "
            f"(want one of {_SUPPORTED_TOP_K})"
        )
    sg = (
        default_parallel_simdgroups(top_k)
        if parallel_simdgroups is None
        else parallel_simdgroups
    )
    if sg <= 0 or top_k % sg != 0:
        raise ValueError(
            f"qwen4_m4_routed_down: parallel_simdgroups={sg} must evenly "
            f"divide top_k={top_k}"
        )
    if sg * 32 > 256:
        raise ValueError(
            f"qwen4_m4_routed_down: parallel_simdgroups={sg} exceeds "
            "256 threads per threadgroup"
        )
    return sg


def _validate_routed_params(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    hc: int,
    dtype: mx.Dtype,
) -> tuple[str, str]:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_down: rows={rows} must be positive")
    if top_k not in _SUPPORTED_TOP_K:
        raise ValueError(
            f"qwen4_m4_routed_down: top_k={top_k} "
            f"(want one of {_SUPPORTED_TOP_K})"
        )
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"qwen4_m4_routed_down: group_size={group_size} "
            f"(want one of {_SUPPORTED_GROUP_SIZES})"
        )
    if k_inter <= 0 or k_inter % group_size != 0:
        raise ValueError(
            f"qwen4_m4_routed_down: k_inter={k_inter} must be a positive "
            f"multiple of group_size={group_size}"
        )
    if hidden <= 0 or hidden % OUTPUTS_PER_THREADGROUP != 0:
        raise ValueError(
            f"qwen4_m4_routed_down: hidden={hidden} must be a positive "
            f"multiple of {OUTPUTS_PER_THREADGROUP}"
        )
    if hc <= 0:
        raise ValueError(f"qwen4_m4_routed_down: hc={hc} must be positive")
    return _metal_dtype(dtype)


def _build_header(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    ctype, _ = _validate_routed_params(
        rows, top_k, k_inter, hidden, group_size, HC, dtype
    )
    if top_k == 10:
        slot_order = "{0, 8, 1, 9, 2, 3, 4, 5, 6, 7}"
    else:
        slot_order = "{0, 1, 2, 3, 4, 5, 6, 7}"
    values_per_thread = 16 if (k_inter % 512 == 0) else 8
    return f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    constant constexpr uint ROWS = {rows};
    constant constexpr uint TOP_K = {top_k};
    constant constexpr uint K = {k_inter};
    constant constexpr uint HIDDEN = {hidden};
    constant constexpr uint GROUP_SIZE = {group_size};
    constant constexpr uint VALUES_PER_THREAD = {values_per_thread};
    constant constexpr uint BLOCK_SIZE = VALUES_PER_THREAD * 32;
    constant constexpr uint OUTPUTS_PER_SIMD = 4;
    constant constexpr uint OUTPUTS_PER_THREADGROUP = 8;
    constant constexpr uint WEIGHT_BYTES_PER_ROW = K / 2;
    constant constexpr uint GROUPS_PER_ROW = K / GROUP_SIZE;
    constant constexpr ushort SLOT_ORDER[TOP_K] = {slot_order};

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

    inline float load_q4_vector_safe(
        const device {ctype}* x,
        thread float* x_thread,
        int count) {{
        float sum = 0.0f;
        for (int i = 0; i < count; i += 4) {{
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 16.0f;
            x_thread[i + 2] = x[i + 2] / 256.0f;
            x_thread[i + 3] = x[i + 3] / 4096.0f;
        }}
        for (int i = count; i < VALUES_PER_THREAD; ++i) {{
            x_thread[i] = 0.0f;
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

    inline float qdot_q4_safe(
        const device uchar* w,
        const thread float* x_thread,
        float scale,
        float bias,
        float sum,
        int count) {{
        float accum = 0.0f;
        const device ushort* ws = (const device ushort*)w;
        for (int i = 0; i < count / 4; ++i) {{
            accum +=
                (x_thread[4 * i] * (ws[i] & 0x000f) +
                 x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
                 x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
                 x_thread[4 * i + 3] * (ws[i] & 0xf000));
        }}
        return scale * accum + sum * bias;
    }}
"""


def _build_routed_source(
    *,
    top_k: int = TOP_K,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    if top_k not in _SUPPORTED_TOP_K:
        raise ValueError(
            f"qwen4_m4_routed_down: top_k={top_k} "
            f"(want one of {_SUPPORTED_TOP_K})"
        )
    ctype, _ = _metal_dtype(dtype)
    if top_k == 10:
        fold_body = f"""                if (order_index == 0 || order_index == 2) {{
                    pending[out] = product;
                }} else if (order_index == 1) {{
                    routed_value[out] = {ctype}(float(pending[out]) + float(product));
                }} else if (order_index == 3) {{
                    {ctype} second = {ctype}(float(pending[out]) + float(product));
                    routed_value[out] = {ctype}(float(second) + float(routed_value[out]));
                }} else {{
                    routed_value[out] = {ctype}(float(product) + float(routed_value[out]));
                }}"""
    else:
        fold_body = f"""                if (order_index == 0) {{
                    routed_value[out] = product;
                }} else {{
                    routed_value[out] = {ctype}(float(product) + float(routed_value[out]));
                }}"""
    return f"""
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base =
        output_tile * OUTPUTS_PER_THREADGROUP
        + simd_group * OUTPUTS_PER_SIMD;

    {ctype} pending[OUTPUTS_PER_SIMD];
    {ctype} routed_value[OUTPUTS_PER_SIMD];

    for (uint order_index = 0; order_index < TOP_K; ++order_index) {{
        const uint slot = SLOT_ORDER[order_index];
        const uint expert = expert_ids[row * TOP_K + slot];
        const device {ctype}* x =
            routed_h + (row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * (VALUES_PER_THREAD / 2);
        const device {ctype}* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device {ctype}* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {{0.0f}};
        int k = 0;
        for (; k <= int(K) - int(BLOCK_SIZE); k += BLOCK_SIZE) {{
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector(x, x_thread);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                const device uchar* output_w =
                    w + out * WEIGHT_BYTES_PER_ROW;
                const device {ctype}* output_scale =
                    scale + out * GROUPS_PER_ROW;
                const device {ctype}* output_bias =
                    bias + out * GROUPS_PER_ROW;
                result[out] += qdot_q4(
                    output_w,
                    x_thread,
                    float(output_scale[0]),
                    float(output_bias[0]),
                    sum);
            }}
            w += BLOCK_SIZE / 2;
            scale += BLOCK_SIZE / GROUP_SIZE;
            bias += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }}

        const int remaining = clamp(
            int(K) - k - int(lane * VALUES_PER_THREAD),
            0,
            int(VALUES_PER_THREAD));
        if (remaining > 0) {{
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector_safe(x, x_thread, remaining);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                const device uchar* output_w =
                    w + out * WEIGHT_BYTES_PER_ROW;
                const device {ctype}* output_scale =
                    scale + out * GROUPS_PER_ROW;
                const device {ctype}* output_bias =
                    bias + out * GROUPS_PER_ROW;
                result[out] += qdot_q4_safe(
                    output_w,
                    x_thread,
                    float(output_scale[0]),
                    float(output_bias[0]),
                    sum,
                    remaining);
            }}
        }}

        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
            result[out] = simd_sum(result[out]);
        }}
        if (lane == 0) {{
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                {ctype} down_value = {ctype}(result[out]);
                {ctype} product = {ctype}(
                    float(down_value) * float(route_scores[row * TOP_K + slot]));
{fold_body}
            }}
        }}
    }}

    if (lane == 0) {{
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
            routed_down[row * HIDDEN + output_base + out] = routed_value[out];
        }}
    }}
"""


def _build_tail_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_down: rows={rows} must be positive")
    if hidden <= 0:
        raise ValueError(
            f"qwen4_m4_routed_down: hidden={hidden} must be positive"
        )
    ctype, _ = _metal_dtype(dtype)
    return f"""
    using namespace metal;
    constexpr uint ROWS = {rows};
    constexpr uint HIDDEN = {hidden};

    uint index = thread_position_in_grid.x;
    if (index >= ROWS * HIDDEN) {{
        return;
    }}
    uint row = index / HIDDEN;
    {ctype} gated_shared = {ctype}(
        float(shared_factor[row]) * float(shared_down[index]));
    output[index] =
        {ctype}(float(routed_down[index]) + float(gated_shared));
"""


def _build_residual_tail_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    hc: int = HC,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_down: rows={rows} must be positive")
    if hidden <= 0:
        raise ValueError(
            f"qwen4_m4_routed_down: hidden={hidden} must be positive"
        )
    if hc <= 0:
        raise ValueError(f"qwen4_m4_routed_down: hc={hc} must be positive")
    ctype, _ = _metal_dtype(dtype)
    return f"""
    using namespace metal;
    constexpr uint ROWS = {rows};
    constexpr uint HIDDEN = {hidden};
    constexpr uint HYPER_STREAMS = {hc};

    uint index = thread_position_in_grid.x;
    if (index >= ROWS * HIDDEN) {{
        return;
    }}
    uint row = index / HIDDEN;
    uint column = index % HIDDEN;
    {ctype} gated_shared = {ctype}(
        float(shared_factor[row]) * float(shared_down[index]));
    {ctype} block_out = {ctype}(
        float(routed_down[index]) + float(gated_shared));
    for (uint stream = 0; stream < HYPER_STREAMS; ++stream) {{
        uint hidden_index =
            row * HYPER_STREAMS * HIDDEN + stream * HIDDEN + column;
        {ctype} inject_value = inject[row * HYPER_STREAMS + stream];
        {ctype} product = {ctype}(
            float(block_out) * float(inject_value));
        output[hidden_index] = {ctype}(
            float(hyper[hidden_index]) + float(product));
    }}
"""


def _build_parallel_residual_source(
    *,
    top_k: int = TOP_K,
    hc: int = HC,
    parallel_simdgroups: int | None = None,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    sg = _resolve_parallel_simdgroups(top_k, parallel_simdgroups)
    if hc <= 0:
        raise ValueError(f"qwen4_m4_routed_down: hc={hc} must be positive")
    ctype, _ = _metal_dtype(dtype)
    if top_k == 10:
        fold_body = f"""        if (order_index == 0 || order_index == 2) {{
            pending = product;
        }} else if (order_index == 1) {{
            routed_value = {ctype}(float(pending) + float(product));
        }} else if (order_index == 3) {{
            {ctype} second = {ctype}(float(pending) + float(product));
            routed_value = {ctype}(float(second) + float(routed_value));
        }} else {{
            routed_value = {ctype}(float(product) + float(routed_value));
        }}"""
    else:
        fold_body = f"""        if (order_index == 0) {{
            routed_value = product;
        }} else {{
            routed_value = {ctype}(float(product) + float(routed_value));
        }}"""
    return f"""
    constexpr uint PARALLEL_SIMDGROUPS = {sg};
    constexpr uint HYPER_STREAMS = {hc};
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base = output_tile * OUTPUTS_PER_SIMD;
    threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];

    for (uint pass = 0; pass < TOP_K / PARALLEL_SIMDGROUPS; ++pass) {{
        const uint slot = simd_group + pass * PARALLEL_SIMDGROUPS;
        const uint expert = expert_ids[row * TOP_K + slot];
        const device {ctype}* x =
            routed_h + (row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * (VALUES_PER_THREAD / 2);
        const device {ctype}* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device {ctype}* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {{0.0f}};
        int k = 0;
        for (; k <= int(K) - int(BLOCK_SIZE); k += BLOCK_SIZE) {{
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
        const int remaining = clamp(
            int(K) - k - int(lane * VALUES_PER_THREAD),
            0,
            int(VALUES_PER_THREAD));
        if (remaining > 0) {{
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector_safe(x, x_thread, remaining);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {{
                result[out] += qdot_q4_safe(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum,
                    remaining);
            }}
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
    {ctype} pending = {ctype}(0.0f);
    {ctype} routed_value = {ctype}(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {{
        const uint slot = SLOT_ORDER[order_index];
        {ctype} down_value = {ctype}(dots[slot][out]);
        {ctype} product = {ctype}(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
{fold_body}
    }}

    const uint column = output_base + out;
    const uint index = row * HIDDEN + column;
    {ctype} gated_shared = {ctype}(
        float(shared_factor[row]) * float(shared_down[index]));
    {ctype} block_out = {ctype}(
        float(routed_value) + float(gated_shared));
    for (uint stream = 0; stream < HYPER_STREAMS; ++stream) {{
        uint hidden_index =
            row * HYPER_STREAMS * HIDDEN + stream * HIDDEN + column;
        {ctype} inject_value = inject[row * HYPER_STREAMS + stream];
        {ctype} product = {ctype}(
            float(block_out) * float(inject_value));
        output[hidden_index] = {ctype}(
            float(hyper[hidden_index]) + float(product));
    }}
"""


_HEADER = _build_header()
_ROUTED_SOURCE = _build_routed_source()
_TAIL_SOURCE = _build_tail_source()
_RESIDUAL_TAIL_SOURCE = _build_residual_tail_source()
_PARALLEL_RESIDUAL_SOURCE = _build_parallel_residual_source()


def parallel_residual_source(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    hc: int = HC,
    parallel_simdgroups: int | None = None,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """The one-dispatch routed reduction plus residual tail."""

    return _build_header(
        rows=rows,
        top_k=top_k,
        k_inter=k_inter,
        hidden=hidden,
        group_size=group_size,
        dtype=dtype,
    ) + _build_parallel_residual_source(
        top_k=top_k,
        hc=hc,
        parallel_simdgroups=parallel_simdgroups,
        dtype=dtype,
    )


def parallel_launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    parallel_simdgroups: int | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Threadgroups of four outputs per row, ``parallel_simdgroups`` each."""

    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_down: rows={rows} must be positive")
    if hidden <= 0 or hidden % 4 != 0:
        raise ValueError(
            f"qwen4_m4_routed_down: hidden={hidden} must be a positive "
            "multiple of 4"
        )
    sg = _resolve_parallel_simdgroups(top_k, parallel_simdgroups)
    threads = 32 * sg
    return (
        (hidden // 4 * threads, rows, 1),
        (threads, 1, 1),
    )


def source(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """Return the exact fixed-shape q4 QMV plus routed-reduction source."""

    return _build_header(
        rows=rows,
        top_k=top_k,
        k_inter=k_inter,
        hidden=hidden,
        group_size=group_size,
        dtype=dtype,
    ) + _build_routed_source(top_k=top_k, dtype=dtype)


def tail_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """Return the separate exact shared-branch addition tail."""

    return _build_tail_source(rows=rows, hidden=hidden, dtype=dtype)


def residual_tail_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    hc: int = HC,
    dtype: mx.Dtype = mx.bfloat16,
) -> str:
    """Return the exact shared-add plus hyper-residual tail source."""

    return _build_residual_tail_source(
        rows=rows, hidden=hidden, hc=hc, dtype=dtype
    )


def launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if rows <= 0:
        raise ValueError(f"qwen4_m4_routed_down: rows={rows} must be positive")
    if hidden <= 0 or hidden % OUTPUTS_PER_THREADGROUP != 0:
        raise ValueError(
            f"qwen4_m4_routed_down: hidden={hidden} must be a positive "
            f"multiple of {OUTPUTS_PER_THREADGROUP}"
        )
    return (
        (hidden // OUTPUTS_PER_THREADGROUP * THREADS, rows, 1),
        (THREADS, 1, 1),
    )


def _build_routed_kernel(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _validate_routed_params(
        rows, top_k, k_inter, hidden, group_size, HC, dtype
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_m4_routed_down_reduce"
            f"_r{rows}_k{top_k}_i{k_inter}_h{hidden}_g{group_size}_{tag}"
        ),
        input_names=[
            "routed_h",
            "weights",
            "scales",
            "biases",
            "expert_ids",
            "route_scores",
        ],
        output_names=["routed_down"],
        header=_build_header(
            rows=rows,
            top_k=top_k,
            k_inter=k_inter,
            hidden=hidden,
            group_size=group_size,
            dtype=dtype,
        ),
        source=_build_routed_source(top_k=top_k, dtype=dtype),
        ensure_row_contiguous=True,
    )


@cache
def _routed_kernel(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_routed_kernel(
        rows, top_k, k_inter, hidden, group_size, dtype
    )


def _build_tail_kernel(
    rows: int,
    hidden: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _metal_dtype(dtype)
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_m4_routed_shared_tail_r{rows}_h{hidden}_{tag}",
        input_names=[
            "routed_down",
            "shared_down",
            "shared_factor",
        ],
        output_names=["output"],
        source=_build_tail_source(rows=rows, hidden=hidden, dtype=dtype),
        ensure_row_contiguous=True,
    )


@cache
def _tail_kernel(
    rows: int,
    hidden: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_tail_kernel(rows, hidden, dtype)


def _build_residual_tail_kernel(
    rows: int,
    hidden: int,
    hc: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _metal_dtype(dtype)
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_m4_routed_shared_residual_tail"
            f"_r{rows}_h{hidden}_hc{hc}_{tag}"
        ),
        input_names=[
            "routed_down",
            "shared_down",
            "shared_factor",
            "hyper",
            "inject",
        ],
        output_names=["output"],
        source=_build_residual_tail_source(
            rows=rows, hidden=hidden, hc=hc, dtype=dtype
        ),
        ensure_row_contiguous=True,
    )


@cache
def _residual_tail_kernel(
    rows: int,
    hidden: int,
    hc: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_residual_tail_kernel(rows, hidden, hc, dtype)


def _build_parallel_residual_kernel(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    hc: int,
    parallel_simdgroups: int,
    dtype: mx.Dtype,
) -> Any:
    _, tag = _validate_routed_params(
        rows, top_k, k_inter, hidden, group_size, hc, dtype
    )
    sg = _resolve_parallel_simdgroups(top_k, parallel_simdgroups)
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_m4_routed_down_parallel_residual_tail"
            f"_r{rows}_k{top_k}_i{k_inter}_h{hidden}_g{group_size}"
            f"_hc{hc}_sg{sg}_{tag}"
        ),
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
        output_names=["output"],
        header=_build_header(
            rows=rows,
            top_k=top_k,
            k_inter=k_inter,
            hidden=hidden,
            group_size=group_size,
            dtype=dtype,
        ),
        source=_build_parallel_residual_source(
            top_k=top_k,
            hc=hc,
            parallel_simdgroups=sg,
            dtype=dtype,
        ),
        ensure_row_contiguous=True,
    )


@cache
def _parallel_residual_kernel(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    hc: int,
    parallel_simdgroups: int,
    dtype: mx.Dtype,
) -> Any:
    return _build_parallel_residual_kernel(
        rows, top_k, k_inter, hidden, group_size, hc, parallel_simdgroups, dtype
    )


def _get_routed_kernel(
    rows: int,
    top_k: int,
    k_inter: int,
    hidden: int,
    group_size: int,
    dtype: mx.Dtype,
) -> Any:
    global _ROUTED_KERNEL
    if (rows, top_k, k_inter, hidden, group_size, dtype) == (
        ROWS,
        TOP_K,
        K,
        HIDDEN,
        GROUP_SIZE,
        mx.bfloat16,
    ):
        if _ROUTED_KERNEL is None:
            _ROUTED_KERNEL = _build_routed_kernel(
                rows, top_k, k_inter, hidden, group_size, dtype
            )
        return _ROUTED_KERNEL
    return _routed_kernel(rows, top_k, k_inter, hidden, group_size, dtype)


def bind(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[..., mx.array]:
    """Bind the routed-only reduction and separate shared-add tail."""

    global _TAIL_KERNEL
    routed_kernel = _get_routed_kernel(
        rows, top_k, k_inter, hidden, group_size, dtype
    )
    if (rows, hidden, dtype) == (ROWS, HIDDEN, mx.bfloat16):
        if _TAIL_KERNEL is None:
            _TAIL_KERNEL = _build_tail_kernel(rows, hidden, dtype)
        tail_kernel = _TAIL_KERNEL
    else:
        tail_kernel = _tail_kernel(rows, hidden, dtype)
    grid, threadgroup = launch_geometry(rows=rows, hidden=hidden)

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
        (routed_down,) = routed_kernel(
            inputs=[
                routed_h,
                weights,
                scales,
                biases,
                expert_ids,
                route_scores,
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, hidden)],
            output_dtypes=[dtype],
        )
        (output,) = tail_kernel(
            inputs=[routed_down, shared_down, shared_factor],
            grid=(rows * hidden, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, hidden)],
            output_dtypes=[dtype],
        )
        return output

    return routed_down_reduce


def bind_residual_tail(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    hc: int = HC,
    parallel_simdgroups: int | None = None,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[..., mx.array]:
    """Bind the routed reduction and the combined shared and residual tail.

    One dispatch (_PARALLEL_RESIDUAL_SOURCE): the two-kernel spelling below it
    in the file computes the same bits with a second launch and serial slot
    passes per simdgroup.
    """

    global _PARALLEL_RESIDUAL_KERNEL
    sg = _resolve_parallel_simdgroups(top_k, parallel_simdgroups)
    if (rows, top_k, k_inter, hidden, group_size, hc, sg, dtype) == (
        ROWS,
        TOP_K,
        K,
        HIDDEN,
        GROUP_SIZE,
        HC,
        PARALLEL_SIMDGROUPS,
        mx.bfloat16,
    ):
        if _PARALLEL_RESIDUAL_KERNEL is None:
            _PARALLEL_RESIDUAL_KERNEL = _build_parallel_residual_kernel(
                rows, top_k, k_inter, hidden, group_size, hc, sg, dtype
            )
        kernel = _PARALLEL_RESIDUAL_KERNEL
    else:
        kernel = _parallel_residual_kernel(
            rows, top_k, k_inter, hidden, group_size, hc, sg, dtype
        )
    grid, threadgroup = parallel_launch_geometry(
        rows=rows, hidden=hidden, top_k=top_k, parallel_simdgroups=sg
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
            output_shapes=[(rows, hc * hidden)],
            output_dtypes=[dtype],
        )
        return output.reshape(*hyper.shape)

    return routed_down_residual_tail


def bind_residual_tail_two_dispatch(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k_inter: int = K,
    hidden: int = HIDDEN,
    group_size: int = GROUP_SIZE,
    hc: int = HC,
    dtype: mx.Dtype = mx.bfloat16,
) -> Callable[..., mx.array]:
    """The two-dispatch spelling of ``bind_residual_tail`` (its parent)."""

    global _RESIDUAL_TAIL_KERNEL
    routed_kernel = _get_routed_kernel(
        rows, top_k, k_inter, hidden, group_size, dtype
    )
    if (rows, hidden, hc, dtype) == (ROWS, HIDDEN, HC, mx.bfloat16):
        if _RESIDUAL_TAIL_KERNEL is None:
            _RESIDUAL_TAIL_KERNEL = _build_residual_tail_kernel(
                rows, hidden, hc, dtype
            )
        residual_tail_kernel = _RESIDUAL_TAIL_KERNEL
    else:
        residual_tail_kernel = _residual_tail_kernel(rows, hidden, hc, dtype)
    grid, threadgroup = launch_geometry(rows=rows, hidden=hidden)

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
        (routed_down,) = routed_kernel(
            inputs=[
                routed_h,
                weights,
                scales,
                biases,
                expert_ids,
                route_scores,
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, hidden)],
            output_dtypes=[dtype],
        )
        (output,) = residual_tail_kernel(
            inputs=[routed_down, shared_down, shared_factor, hyper, inject],
            grid=(rows * hidden, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, hc * hidden)],
            output_dtypes=[dtype],
        )
        return output.reshape(*hyper.shape)

    return routed_down_residual_tail


__all__ = [
    "bind",
    "bind_residual_tail",
    "bind_residual_tail_two_dispatch",
    "default_parallel_simdgroups",
    "launch_geometry",
    "parallel_launch_geometry",
    "parallel_residual_source",
    "residual_tail_source",
    "source",
    "tail_source",
]
