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


def _kernel(name: str, dtype, **spec):
    key = (name, dtype)
    kernel = _KERNELS.get(key)
    if kernel is None:
        if "header" in spec:
            spec["header"] = specialize(spec["header"], dtype)
        spec["source"] = specialize(spec["source"], dtype)
        kernel = mx.fast.metal_kernel(
            name=name + kernel_suffix(dtype), ensure_row_contiguous=True, **spec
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


def header(group_size: int = 32) -> str:
    """The kernels' header at the routed packs' group size (32 is the shipped text)."""

    if int(group_size) not in GROUP_SIZES:
        raise ValueError(f"routed down kernel: group size {group_size} is not one of {GROUP_SIZES}")
    if _HEADER.count(_GROUP_LINE) != 1:
        raise RuntimeError("routed down kernel: the header's group-size line changed")
    return _HEADER.replace(_GROUP_LINE, f"    constant constexpr uint GROUP_SIZE = {int(group_size)};\n")


def kernel_name(base: str, group_size: int = 32) -> str:
    """``base`` for the shipped group-32 kernel, ``base_g64`` for the other."""

    return base if int(group_size) == 32 else f"{base}_g{int(group_size)}"


def parallel_source(group_size: int = 32) -> str:
    """The one-dispatch routed reduction plus shared-add tail."""

    return header(group_size) + _PARALLEL_SHARED_SOURCE


def parallel_residual_source(group_size: int = 32) -> str:
    """The one-dispatch routed reduction plus residual tail."""

    return header(group_size) + _PARALLEL_RESIDUAL_SOURCE


def parallel_launch_geometry() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """640 threadgroups of four outputs per row, five simdgroups each."""

    return (
        (HIDDEN // 4 * PARALLEL_THREADS, ROWS, 1),
        (PARALLEL_THREADS, 1, 1),
    )


def source(group_size: int = 32) -> str:
    """Return the exact fixed-shape q4 QMV plus routed-reduction source."""

    return header(group_size) + _ROUTED_SOURCE


def tail_source() -> str:
    """Return the separate exact shared-branch addition tail."""

    return _TAIL_SOURCE


def residual_tail_source() -> str:
    """Return the exact shared-add plus hyper-residual tail source."""

    return _RESIDUAL_TAIL_SOURCE


def launch_geometry() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (
        (HIDDEN // OUTPUTS_PER_THREADGROUP * THREADS, ROWS, 1),
        (THREADS, 1, 1),
    )


def bind(group_size: int = 32) -> Callable[..., mx.array]:
    """Bind the routed reduction and shared-add tail in one parallel dispatch.

    One dispatch (_PARALLEL_SHARED_SOURCE): five simdgroups own two slots each
    and emit the exact same bits as ``bind_two_dispatch()`` without the
    intermediate ``routed_down`` buffer or second launch.
    """

    group_size = int(group_size)
    hdr = header(group_size)
    kname = kernel_name("mtplx_qwen4_m4_routed_down_parallel_shared_tail", group_size)
    grid, threadgroup = parallel_launch_geometry()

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
            output_names=["output"],
            header=hdr,
            source=_PARALLEL_SHARED_SOURCE,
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
            output_shapes=[(ROWS, HIDDEN)],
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


def bind_residual_tail(group_size: int = 32) -> Callable[..., mx.array]:
    """Bind the routed reduction and the combined shared and residual tail.

    One dispatch (_PARALLEL_RESIDUAL_SOURCE): the two-kernel spelling below it
    in the file computes the same bits with a second launch and ten serial
    slot passes per simdgroup.
    """

    group_size = int(group_size)
    hdr = header(group_size)
    kname = kernel_name("mtplx_qwen4_m4_routed_down_parallel_residual_tail", group_size)
    grid, threadgroup = parallel_launch_geometry()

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
            output_names=["output"],
            header=hdr,
            source=_PARALLEL_RESIDUAL_SOURCE,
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
            output_shapes=[(ROWS, 4 * HIDDEN)],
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
    "source",
    "tail_source",
]
