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

"""Exact fixed-M4 q4 routed-down reduction for Qwen4 Flash-Next.

The dot products transcribe MLX 0.32.2's affine q4 ``gather_qmv`` (640 inputs
is not a whole number of 512-value blocks, so the library takes the guarded
mat-vec with its remainder pass) at the routed experts' group size: 32
(Optimized Speed) or 64 (Bare Speed).  ``qmv_impl`` takes the group size only
in where a lane reads its scale and how far the scale pointer steps per block,
so every 64 kernel is the 32 one with that header constant changed; the 32
sources are the shipped ones, byte for byte.
"""

from __future__ import annotations

from typing import Any, Callable

import mlx.core as mx

from .moe_persistent_m27 import agx3_or_newer, stream_load_metal_header, stream_weight_hint_enabled
from .qwen4_stream_dtype import kernel_suffix, specialize


ROWS = 4
TOP_K = 10
K = 640
HIDDEN = 2560
THREADS = 64
OUTPUTS_PER_THREADGROUP = 8
#: Group sizes of the routed experts' 4-bit down packs these kernels are written for.
GROUP_SIZES = (32, 64)

#: Compiled kernels per (kernel, stream dtype); BF16 keeps the original names.
_KERNELS: dict[tuple[str, Any], Any] = {}


def _stream_name_suffix(use_hint: bool) -> str:
    default_hint = agx3_or_newer()
    if use_hint == default_hint:
        return ""
    return "_stream" if use_hint else "_nostream"


def _kernel(name: str, dtype, **spec):
    use_hint = stream_weight_hint_enabled() if "header" in spec else None
    key = (name, dtype) if use_hint is None else (name, dtype, use_hint)
    kernel = _KERNELS.get(key)
    if kernel is None:
        if "header" in spec:
            spec["header"] = specialize(spec["header"], dtype)
        spec["source"] = specialize(spec["source"], dtype)
        st_tag = "" if use_hint is None else _stream_name_suffix(use_hint)
        kernel = mx.fast.metal_kernel(
            name=name + st_tag + kernel_suffix(dtype), ensure_row_contiguous=True, **spec
        )
        _KERNELS[key] = kernel
    return kernel


_HEADER = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    constant constexpr uint ROWS = {ROWS};
    constant constexpr uint TOP_K = {TOP_K};
    constant constexpr uint K = {K};
    constant constexpr uint HIDDEN = {HIDDEN};
    constant constexpr uint GROUP_SIZE = 32;
    constant constexpr uint VALUES_PER_THREAD = 8;
    constant constexpr uint BLOCK_SIZE = VALUES_PER_THREAD * 32;
    constant constexpr uint OUTPUTS_PER_SIMD = 4;
    constant constexpr uint OUTPUTS_PER_THREADGROUP = 8;
    constant constexpr uint WEIGHT_BYTES_PER_ROW = K / 2;
    constant constexpr uint GROUPS_PER_ROW = K / GROUP_SIZE;
    constant constexpr ushort SLOT_ORDER[TOP_K] = {{0, 8, 1, 9, 2, 3, 4, 5, 6, 7}};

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

    inline float load_q4_vector_safe(
        const device bfloat* x,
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
        const uint w1 = mtplx_stream_load((const device uint*)w);
        const ushort ws[2] = {{
            ushort(w1 & 0xffffu),
            ushort(w1 >> 16),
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

    inline float qdot_q4_safe(
        const device uchar* w,
        const thread float* x_thread,
        float scale,
        float bias,
        float sum,
        int count) {{
        if (count >= 8) {{
            return qdot_q4(w, x_thread, scale, bias, sum);
        }}
        float accum = 0.0f;
        const device ushort* ws = (const device ushort*)w;
        for (int i = 0; i < count / 4; ++i) {{
            const ushort wi = mtplx_stream_load(ws + i);
            accum +=
                (x_thread[4 * i] * (wi & 0x000f) +
                 x_thread[4 * i + 1] * (wi & 0x00f0) +
                 x_thread[4 * i + 2] * (wi & 0x0f00) +
                 x_thread[4 * i + 3] * (wi & 0xf000));
        }}
        return scale * accum + sum * bias;
    }}
"""


_ROUTED_SOURCE = """
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base =
        output_tile * OUTPUTS_PER_THREADGROUP
        + simd_group * OUTPUTS_PER_SIMD;

    bfloat pending[OUTPUTS_PER_SIMD];
    bfloat routed_value[OUTPUTS_PER_SIMD];

    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        const uint expert = expert_ids[row * TOP_K + slot];
        const device bfloat* x =
            routed_h + (row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * sizeof(uint);
        const device bfloat* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device bfloat* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {0.0f};
        int k = 0;
        for (; k < int(K - BLOCK_SIZE); k += BLOCK_SIZE) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector(x, x_thread);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                const device uchar* output_w =
                    w + out * WEIGHT_BYTES_PER_ROW;
                const device bfloat* output_scale =
                    scale + out * GROUPS_PER_ROW;
                const device bfloat* output_bias =
                    bias + out * GROUPS_PER_ROW;
                result[out] += qdot_q4(
                    output_w,
                    x_thread,
                    float(output_scale[0]),
                    float(output_bias[0]),
                    sum);
            }
            w += BLOCK_SIZE / 2;
            scale += BLOCK_SIZE / GROUP_SIZE;
            bias += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }

        const int remaining = clamp(
            int(K) - k - int(lane * VALUES_PER_THREAD),
            0,
            int(VALUES_PER_THREAD));
        if (remaining > 0) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector_safe(x, x_thread, remaining);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                const device uchar* output_w =
                    w + out * WEIGHT_BYTES_PER_ROW;
                const device bfloat* output_scale =
                    scale + out * GROUPS_PER_ROW;
                const device bfloat* output_bias =
                    bias + out * GROUPS_PER_ROW;
                result[out] += qdot_q4_safe(
                    output_w,
                    x_thread,
                    float(output_scale[0]),
                    float(output_bias[0]),
                    sum,
                    remaining);
            }
        }

        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            result[out] = simd_sum(result[out]);
        }
        if (lane == 0) {
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                bfloat down_value = bfloat(result[out]);
                bfloat product = bfloat(
                    float(down_value) * float(route_scores[row * TOP_K + slot]));
                if (order_index == 0 || order_index == 2) {
                    pending[out] = product;
                } else if (order_index == 1) {
                    routed_value[out] = bfloat(float(pending[out]) + float(product));
                } else if (order_index == 3) {
                    bfloat second = bfloat(float(pending[out]) + float(product));
                    routed_value[out] = bfloat(float(second) + float(routed_value[out]));
                } else {
                    routed_value[out] = bfloat(float(product) + float(routed_value[out]));
                }
            }
        }
    }

    if (lane == 0) {
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            routed_down[row * HIDDEN + output_base + out] = routed_value[out];
        }
    }
"""


_TAIL_SOURCE = f"""
    using namespace metal;
    constexpr uint ROWS = {ROWS};
    constexpr uint HIDDEN = {HIDDEN};

    uint index = thread_position_in_grid.x;
    if (index >= ROWS * HIDDEN) {{
        return;
    }}
    uint row = index / HIDDEN;
    bfloat gated_shared = bfloat(
        float(shared_factor[row]) * float(shared_down[index]));
    output[index] =
        bfloat(float(routed_down[index]) + float(gated_shared));
"""


_RESIDUAL_TAIL_SOURCE = f"""
    using namespace metal;
    constexpr uint ROWS = {ROWS};
    constexpr uint HIDDEN = {HIDDEN};
    constexpr uint HYPER_STREAMS = 4;

    uint index = thread_position_in_grid.x;
    if (index >= ROWS * HIDDEN) {{
        return;
    }}
    uint row = index / HIDDEN;
    uint column = index % HIDDEN;
    bfloat gated_shared = bfloat(
        float(shared_factor[row]) * float(shared_down[index]));
    bfloat block_out = bfloat(
        float(routed_down[index]) + float(gated_shared));
    for (uint stream = 0; stream < HYPER_STREAMS; ++stream) {{
        uint hidden_index =
            row * HYPER_STREAMS * HIDDEN + stream * HIDDEN + column;
        bfloat inject_value = inject[row * HYPER_STREAMS + stream];
        bfloat product = bfloat(
            float(block_out) * float(inject_value));
        output[hidden_index] = bfloat(
            float(hyper[hidden_index]) + float(product));
    }}
"""


#: The routed reduction and the residual tail in one dispatch, with the ten
#: slots' dot products in parallel simdgroups: each (slot, output) dot is
#: _ROUTED_SOURCE's code, lane for lane, so it keeps its bits; the combine
#: then runs in SLOT_ORDER with the same bfloat16 boundaries, and the tail is
#: _RESIDUAL_TAIL_SOURCE's arithmetic. Five simdgroups own two slots each.
PARALLEL_SIMDGROUPS = 5
PARALLEL_THREADS = 32 * PARALLEL_SIMDGROUPS

_PARALLEL_RESIDUAL_SOURCE = """
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base = output_tile * OUTPUTS_PER_SIMD;
    threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];

    for (uint pass = 0; pass < TOP_K / 5; ++pass) {
        const uint slot = simd_group + pass * 5;
        const uint expert = expert_ids[row * TOP_K + slot];
        const device bfloat* x =
            routed_h + (row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * sizeof(uint);
        const device bfloat* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device bfloat* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {0.0f};
        int k = 0;
        for (; k < int(K - BLOCK_SIZE); k += BLOCK_SIZE) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector(x, x_thread);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                result[out] += qdot_q4(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum);
            }
            w += BLOCK_SIZE / 2;
            scale += BLOCK_SIZE / GROUP_SIZE;
            bias += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }
        const int remaining = clamp(
            int(K) - k - int(lane * VALUES_PER_THREAD),
            0,
            int(VALUES_PER_THREAD));
        if (remaining > 0) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector_safe(x, x_thread, remaining);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                result[out] += qdot_q4_safe(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum,
                    remaining);
            }
        }
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            result[out] = simd_sum(result[out]);
        }
        if (lane == 0) {
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                dots[slot][out] = result[out];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = simd_group * 32 + lane;
    if (out >= OUTPUTS_PER_SIMD) {
        return;
    }
    bfloat pending = bfloat(0.0f);
    bfloat routed_value = bfloat(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        bfloat down_value = bfloat(dots[slot][out]);
        bfloat product = bfloat(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
        if (order_index == 0 || order_index == 2) {
            pending = product;
        } else if (order_index == 1) {
            routed_value = bfloat(float(pending) + float(product));
        } else if (order_index == 3) {
            bfloat second = bfloat(float(pending) + float(product));
            routed_value = bfloat(float(second) + float(routed_value));
        } else {
            routed_value = bfloat(float(product) + float(routed_value));
        }
    }

    const uint column = output_base + out;
    const uint index = row * HIDDEN + column;
    bfloat gated_shared = bfloat(
        float(shared_factor[row]) * float(shared_down[index]));
    bfloat block_out = bfloat(
        float(routed_value) + float(gated_shared));
    for (uint stream = 0; stream < 4; ++stream) {
        uint hidden_index = row * 4 * HIDDEN + stream * HIDDEN + column;
        bfloat inject_value = inject[row * 4 + stream];
        bfloat product = bfloat(
            float(block_out) * float(inject_value));
        output[hidden_index] = bfloat(
            float(hyper[hidden_index]) + float(product));
    }
"""


_PARALLEL_SHARED_SOURCE = """
    const uint output_tile = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base = output_tile * OUTPUTS_PER_SIMD;
    threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];

    for (uint pass = 0; pass < TOP_K / 5; ++pass) {
        const uint slot = simd_group + pass * 5;
        const uint expert = expert_ids[row * TOP_K + slot];
        const device bfloat* x =
            routed_h + (row * TOP_K + slot) * K + lane * VALUES_PER_THREAD;
        const device uchar* w = (const device uchar*)weights
            + ((size_t)expert * HIDDEN + output_base) * WEIGHT_BYTES_PER_ROW
            + lane * sizeof(uint);
        const device bfloat* scale = scales
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);
        const device bfloat* bias = biases
            + ((size_t)expert * HIDDEN + output_base) * GROUPS_PER_ROW
            + lane / (GROUP_SIZE / VALUES_PER_THREAD);

        float result[OUTPUTS_PER_SIMD] = {0.0f};
        int k = 0;
        for (; k < int(K - BLOCK_SIZE); k += BLOCK_SIZE) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector(x, x_thread);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                result[out] += qdot_q4(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum);
            }
            w += BLOCK_SIZE / 2;
            scale += BLOCK_SIZE / GROUP_SIZE;
            bias += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }
        const int remaining = clamp(
            int(K) - k - int(lane * VALUES_PER_THREAD),
            0,
            int(VALUES_PER_THREAD));
        if (remaining > 0) {
            float x_thread[VALUES_PER_THREAD];
            float sum = load_q4_vector_safe(x, x_thread, remaining);
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                result[out] += qdot_q4_safe(
                    w + out * WEIGHT_BYTES_PER_ROW,
                    x_thread,
                    float(scale[out * GROUPS_PER_ROW]),
                    float(bias[out * GROUPS_PER_ROW]),
                    sum,
                    remaining);
            }
        }
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            result[out] = simd_sum(result[out]);
        }
        if (lane == 0) {
            for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
                dots[slot][out] = result[out];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = simd_group * 32 + lane;
    if (out >= OUTPUTS_PER_SIMD) {
        return;
    }
    bfloat pending = bfloat(0.0f);
    bfloat routed_value = bfloat(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        bfloat down_value = bfloat(dots[slot][out]);
        bfloat product = bfloat(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
        if (order_index == 0 || order_index == 2) {
            pending = product;
        } else if (order_index == 1) {
            routed_value = bfloat(float(pending) + float(product));
        } else if (order_index == 3) {
            bfloat second = bfloat(float(pending) + float(product));
            routed_value = bfloat(float(second) + float(routed_value));
        } else {
            routed_value = bfloat(float(product) + float(routed_value));
        }
    }

    const uint column = output_base + out;
    const uint index = row * HIDDEN + column;
    bfloat gated_shared = bfloat(
        float(shared_factor[row]) * float(shared_down[index]));
    output[index] = bfloat(
        float(routed_value) + float(gated_shared));
"""


_GROUP_LINE = "    constant constexpr uint GROUP_SIZE = 32;\n"


def header(group_size: int = 32, *, stream_hint: bool | None = None) -> str:
    """The kernels' header at the routed packs' group size with optional AGX3 load hint."""

    if int(group_size) not in GROUP_SIZES:
        raise ValueError(f"routed down kernel: group size {group_size} is not one of {GROUP_SIZES}")
    if _HEADER.count(_GROUP_LINE) != 1:
        raise RuntimeError("routed down kernel: the header's group-size line changed")
    use_hint = stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    out = _HEADER.replace(_GROUP_LINE, f"    constant constexpr uint GROUP_SIZE = {int(group_size)};\n")
    return out.replace(
        "    using namespace metal;\n",
        "    using namespace metal;\n" + stream_load_metal_header(use_hint),
        1,
    )


def kernel_name(base: str, group_size: int = 32) -> str:
    """``base`` for the shipped group-32 kernel, ``base_g64`` for the other."""

    return base if int(group_size) == 32 else f"{base}_g{int(group_size)}"


def routed_down_supported(
    hidden: int,
    k: int,
    top_k: int,
    *,
    rows: int = ROWS,
    hc_count: int = 4,
    group_size: int = 32,
    bits: int = 4,
) -> bool:
    """Hardware capability gate for the q4 routed-down reduction kernels."""

    h = int(hidden)
    ki = int(k)
    tk = int(top_k)
    r = int(rows)
    hc = int(hc_count)
    gs = int(group_size)
    if int(bits) != 4 or gs not in GROUP_SIZES:
        return False
    if r <= 0 or h <= 0 or ki <= 0 or tk <= 0 or hc < 1:
        return False
    return h % OUTPUTS_PER_THREADGROUP == 0 and ki % gs == 0


def _parallel_simdgroups(top_k: int) -> int:
    tk = int(top_k)
    for sg in (5, 4, 2, 1):
        if tk % sg == 0:
            return sg
    return 1


def _header_for(
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
    group_size: int = 32,
    stream_hint: bool | None = None,
) -> str:
    base = header(group_size, stream_hint=stream_hint)
    if (rows, top_k, k, hidden) == (ROWS, TOP_K, K, HIDDEN):
        return base
    slot_order = (
        "{0, 8, 1, 9, 2, 3, 4, 5, 6, 7}"
        if int(top_k) == 10
        else "{" + ", ".join(str(i) for i in range(int(top_k))) + "}"
    )
    return (
        base.replace(f"ROWS = {ROWS};", f"ROWS = {int(rows)};", 1)
        .replace(f"TOP_K = {TOP_K};", f"TOP_K = {int(top_k)};", 1)
        .replace(f"K = {K};", f"K = {int(k)};", 1)
        .replace(f"HIDDEN = {HIDDEN};", f"HIDDEN = {int(hidden)};", 1)
        .replace(
            "{0, 8, 1, 9, 2, 3, 4, 5, 6, 7}",
            slot_order,
            1,
        )
    )


def _specialize_parallel_body(
    body: str,
    *,
    top_k: int = TOP_K,
    hc_count: int = 4,
) -> str:
    if int(top_k) == TOP_K and int(hc_count) == 4:
        return body
    psg = _parallel_simdgroups(top_k)
    out = body.replace("TOP_K / 5", f"TOP_K / {psg}").replace(
        "pass * 5", f"pass * {psg}"
    )
    if int(top_k) != 10:
        old_fold = """    bfloat pending = bfloat(0.0f);
    bfloat routed_value = bfloat(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        bfloat down_value = bfloat(dots[slot][out]);
        bfloat product = bfloat(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
        if (order_index == 0 || order_index == 2) {
            pending = product;
        } else if (order_index == 1) {
            routed_value = bfloat(float(pending) + float(product));
        } else if (order_index == 3) {
            bfloat second = bfloat(float(pending) + float(product));
            routed_value = bfloat(float(second) + float(routed_value));
        } else {
            routed_value = bfloat(float(product) + float(routed_value));
        }
    }"""
        new_fold = """    bfloat routed_value = bfloat(0.0f);
    for (uint order_index = 0; order_index < TOP_K; ++order_index) {
        const uint slot = SLOT_ORDER[order_index];
        bfloat down_value = bfloat(dots[slot][out]);
        bfloat product = bfloat(
            float(down_value) * float(route_scores[row * TOP_K + slot]));
        routed_value = (order_index == 0)
            ? product
            : bfloat(float(product) + float(routed_value));
    }"""
        out = out.replace(old_fold, new_fold, 1)
    if int(hc_count) != 4:
        out = (
            out.replace("stream < 4;", f"stream < {int(hc_count)};")
            .replace("row * 4 * HIDDEN", f"row * {int(hc_count)} * HIDDEN")
            .replace("inject[row * 4 + stream]", f"inject[row * {int(hc_count)} + stream]")
        )
    return out


def parallel_source(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
    stream_hint: bool | None = None,
) -> str:
    """The one-dispatch routed reduction plus shared-branch addition tail."""

    return _header_for(
        rows=rows, top_k=top_k, k=k, hidden=hidden, group_size=group_size, stream_hint=stream_hint
    ) + _specialize_parallel_body(_PARALLEL_SHARED_SOURCE, top_k=top_k)


def parallel_residual_source(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
    hc_count: int = 4,
    stream_hint: bool | None = None,
) -> str:
    """The one-dispatch routed reduction plus residual tail."""

    return _header_for(
        rows=rows, top_k=top_k, k=k, hidden=hidden, group_size=group_size, stream_hint=stream_hint
    ) + _specialize_parallel_body(
        _PARALLEL_RESIDUAL_SOURCE, top_k=top_k, hc_count=hc_count
    )


def parallel_launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Threadgroups of four outputs per row across parallel simdgroups."""

    pthreads = 32 * _parallel_simdgroups(top_k)
    return (
        (int(hidden) // 4 * pthreads, int(rows), 1),
        (pthreads, 1, 1),
    )


def source(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
) -> str:
    """Return the exact q4 QMV plus routed-reduction source."""

    return _header_for(
        rows=rows, top_k=top_k, k=k, hidden=hidden, group_size=group_size
    ) + _ROUTED_SOURCE


def tail_source(*, rows: int = ROWS, hidden: int = HIDDEN) -> str:
    """Return the separate exact shared-branch addition tail."""

    if (rows, hidden) == (ROWS, HIDDEN):
        return _TAIL_SOURCE
    return (
        _TAIL_SOURCE.replace(f"ROWS = {ROWS};", f"ROWS = {int(rows)};", 1)
        .replace(f"HIDDEN = {HIDDEN};", f"HIDDEN = {int(hidden)};", 1)
    )


def residual_tail_source(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    hc_count: int = 4,
) -> str:
    """Return the exact shared-add plus hyper-residual tail source."""

    if (rows, hidden, hc_count) == (ROWS, HIDDEN, 4):
        return _RESIDUAL_TAIL_SOURCE
    return (
        _RESIDUAL_TAIL_SOURCE.replace(f"ROWS = {ROWS};", f"ROWS = {int(rows)};", 1)
        .replace(f"HIDDEN = {HIDDEN};", f"HIDDEN = {int(hidden)};", 1)
        .replace("HYPER_STREAMS = 4;", f"HYPER_STREAMS = {int(hc_count)};", 1)
    )


def launch_geometry(
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (
        (int(hidden) // OUTPUTS_PER_THREADGROUP * THREADS, int(rows), 1),
        (THREADS, 1, 1),
    )


def bind(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
) -> Callable[..., mx.array]:
    """Bind the routed reduction and shared-add tail in one parallel dispatch.

    One dispatch (_PARALLEL_SHARED_SOURCE): parallel simdgroups own slots and
    emit the exact same bits as ``bind_two_dispatch()`` without the
    intermediate ``routed_down`` buffer or second launch.
    """

    group_size_i = int(group_size)
    rows_i, topk_i, k_i, hidden_i = int(rows), int(top_k), int(k), int(hidden)
    if not routed_down_supported(
        hidden_i, k_i, topk_i, rows=rows_i, group_size=group_size_i
    ):
        raise ValueError(
            f"unsupported routed_down geometry: rows={rows_i}, top_k={topk_i}, "
            f"k={k_i}, hidden={hidden_i}, group_size={group_size_i}"
        )
    grid, threadgroup = parallel_launch_geometry(
        rows=rows_i, hidden=hidden_i, top_k=topk_i
    )
    is_default = (rows_i, topk_i, k_i, hidden_i) == (ROWS, TOP_K, K, HIDDEN)
    tag = "" if is_default else f"_r{rows_i}_k{topk_i}_d{k_i}_h{hidden_i}"
    kname = kernel_name("mtplx_qwen4_m4_routed_down_parallel_shared_tail", group_size_i) + tag
    src = _specialize_parallel_body(_PARALLEL_SHARED_SOURCE, top_k=topk_i)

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
        live_hdr = _header_for(
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            group_size=group_size_i,
            stream_hint=stream_weight_hint_enabled(),
        )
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
            output_names=["output"],
            header=live_hdr,
            source=src,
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


def bind_two_dispatch(group_size: int = 32) -> Callable[..., mx.array]:
    """The two-dispatch spelling of ``bind`` (its parent)."""

    group_size = int(group_size)
    hdr = header(group_size)
    kname = kernel_name("mtplx_qwen4_m4_routed_down_reduce", group_size)
    grid, threadgroup = launch_geometry()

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
        routed_kernel = _kernel(
            kname,
            dtype,
            input_names=[
                "routed_h",
                "weights",
                "scales",
                "biases",
                "expert_ids",
                "route_scores",
            ],
            output_names=["routed_down"],
            header=hdr,
            source=_ROUTED_SOURCE,
        )
        tail_kernel = _kernel(
            "mtplx_qwen4_m4_routed_shared_tail",
            dtype,
            input_names=[
                "routed_down",
                "shared_down",
                "shared_factor",
            ],
            output_names=["output"],
            source=_TAIL_SOURCE,
        )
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
            output_shapes=[(ROWS, HIDDEN)],
            output_dtypes=[dtype],
        )
        (output,) = tail_kernel(
            inputs=[routed_down, shared_down, shared_factor],
            grid=(ROWS * HIDDEN, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(ROWS, HIDDEN)],
            output_dtypes=[dtype],
        )
        return output

    return routed_down_reduce


def bind_residual_tail(
    group_size: int = 32,
    *,
    rows: int = ROWS,
    top_k: int = TOP_K,
    k: int = K,
    hidden: int = HIDDEN,
    hc_count: int = 4,
) -> Callable[..., mx.array]:
    """Bind the routed reduction and the combined shared and residual tail.

    One dispatch (_PARALLEL_RESIDUAL_SOURCE): the two-kernel spelling below it
    in the file computes the same bits with a second launch and serial slot
    passes per simdgroup.
    """

    group_size_i = int(group_size)
    rows_i, topk_i, k_i, hidden_i, hc_i = (
        int(rows),
        int(top_k),
        int(k),
        int(hidden),
        int(hc_count),
    )
    if not routed_down_supported(
        hidden_i, k_i, topk_i, rows=rows_i, hc_count=hc_i, group_size=group_size_i
    ):
        raise ValueError(
            f"unsupported routed_down_residual_tail geometry: rows={rows_i}, "
            f"top_k={topk_i}, k={k_i}, hidden={hidden_i}, hc_count={hc_i}, "
            f"group_size={group_size_i}"
        )
    grid, threadgroup = parallel_launch_geometry(
        rows=rows_i, hidden=hidden_i, top_k=topk_i
    )
    is_default = (rows_i, topk_i, k_i, hidden_i, hc_i) == (ROWS, TOP_K, K, HIDDEN, 4)
    tag = "" if is_default else f"_r{rows_i}_k{topk_i}_d{k_i}_h{hidden_i}_hc{hc_i}"
    kname = kernel_name("mtplx_qwen4_m4_routed_down_parallel_residual_tail", group_size_i) + tag
    src = _specialize_parallel_body(
        _PARALLEL_RESIDUAL_SOURCE, top_k=topk_i, hc_count=hc_i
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
        live_hdr = _header_for(
            rows=rows_i,
            top_k=topk_i,
            k=k_i,
            hidden=hidden_i,
            group_size=group_size_i,
            stream_hint=stream_weight_hint_enabled(),
        )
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
            output_names=["output"],
            header=live_hdr,
            source=src,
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


def bind_residual_tail_two_dispatch(group_size: int = 32) -> Callable[..., mx.array]:
    """The two-dispatch spelling of ``bind_residual_tail`` (its parent)."""

    group_size = int(group_size)
    hdr = header(group_size)
    kname = kernel_name("mtplx_qwen4_m4_routed_down_reduce", group_size)
    grid, threadgroup = launch_geometry()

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
        routed_kernel = _kernel(
            kname,
            dtype,
            input_names=[
                "routed_h",
                "weights",
                "scales",
                "biases",
                "expert_ids",
                "route_scores",
            ],
            output_names=["routed_down"],
            header=hdr,
            source=_ROUTED_SOURCE,
        )
        residual_tail_kernel = _kernel(
            "mtplx_qwen4_m4_routed_shared_residual_tail",
            dtype,
            input_names=[
                "routed_down",
                "shared_down",
                "shared_factor",
                "hyper",
                "inject",
            ],
            output_names=["output"],
            source=_RESIDUAL_TAIL_SOURCE,
        )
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
            output_shapes=[(ROWS, HIDDEN)],
            output_dtypes=[dtype],
        )
        (output,) = residual_tail_kernel(
            inputs=[routed_down, shared_down, shared_factor, hyper, inject],
            grid=(ROWS * HIDDEN, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(ROWS, 4 * HIDDEN)],
            output_dtypes=[dtype],
        )
        return output.reshape(*hyper.shape)

    return routed_down_residual_tail


__all__ = [
    "GROUP_SIZES",
    "bind",
    "bind_residual_tail",
    "bind_residual_tail_two_dispatch",
    "bind_two_dispatch",
    "header",
    "kernel_name",
    "launch_geometry",
    "parallel_launch_geometry",
    "parallel_residual_source",
    "parallel_source",
    "residual_tail_source",
    "routed_down_supported",
    "source",
    "tail_source",
]
