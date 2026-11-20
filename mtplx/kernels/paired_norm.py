"""RMS-normalize two independent sets of heads and place both in the consumer's layout."""

from functools import lru_cache
import math

import mlx.core as mx


_NORM_WRITE = """
    for (uint i = 0; i < 4; ++i) {
        dst[base + i] = weight[base + i] * T(float(x[i]) * partials[0]);
    }
"""

_ROTARY_WRITE = """
    for (uint i = 0; i < 4; ++i) {
        const uint j = base + i;
        const T normed = weight[j] * T(float(x[i]) * partials[0]);
        if (j >= ROT) {
            dst[j] = normed;
            continue;
        }
        const uint p = j % (ROT / 2);
        const uint partner = j < ROT / 2 ? j + ROT / 2 : j - ROT / 2;
        const T other = weight[partner] * T(float(src[partner]) * partials[0]);
        const float inverse = metal::exp2(-(float(p) / float(ROT / 2)) * log_base);
        // The stock single-row and multi-row kernels use signed and unsigned positions respectively.
        const float position = ROWS == 1 ? float(offset) : float(uint(offset) + row);
        const float theta = (position * scale) * inverse;
        const float cosine = metal::fast::cos(theta);
        const float sine = metal::fast::sin(theta);
        dst[j] = j < ROT / 2 ? T(float(normed) * cosine - float(other) * sine)
                             : T(float(other) * sine + float(normed) * cosine);
    }
"""


@lru_cache(maxsize=None)
def _kernel(name, rotate):
    return mx.fast.metal_kernel(
        name=name,
        input_names=["first", "second", "first_weight", "second_weight", "eps"] +
                    (["offset", "log_base", "scale"] if rotate else []),
        output_names=["joined"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool query = group < HQ;
            const device T *src = query ? first + (row * HQ + group) * FIRST_STRIDE
                                        : second + (row * HK + group - HQ) * D;
            const device T *weight = query ? first_weight : second_weight;
            const uint output_head = HEAD_MAJOR ? group * ROWS + row : row * (HQ + HK) + group;
            device T *dst = joined + output_head * D;
            threadgroup float partials[32];
            const uint base = lane * 4;
            T x[4];
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                x[i] = src[base + i];
                const float value = float(x[i]);
                acc += value * value;
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < D / 128 ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """ + (_ROTARY_WRITE if rotate else _NORM_WRITE),
    )


def join(name, first, second, first_weight, second_weight, eps, hq, hk, *, first_stride, head_major, rotary=None):
    rows, width = first.shape[1], first_weight.size
    if width % 128 or not 128 <= width <= 4096:
        raise ValueError("paired normalization requires 128 to 4096 features in complete SIMD groups")
    output = (1, hq + hk, rows, width) if head_major else (1, rows, (hq + hk) * width)
    extra_inputs = []
    extra_template = []
    if rotary is not None:
        rope, offset = rotary
        extra_inputs = [offset, float(math.log2(rope.base)), float(rope.scale)]
        extra_template = [("ROT", int(rope.dims))]
    (joined,) = _kernel(name, rotary is not None)(
        inputs=[first, second, first_weight, second_weight, float(eps), *extra_inputs],
        template=[("T", first.dtype), ("D", width), ("HQ", hq), ("HK", hk), ("ROWS", rows),
                  ("FIRST_STRIDE", first_stride), ("HEAD_MAJOR", int(head_major)), *extra_template],
        grid=(width // 4, rows, hq + hk), threadgroup=(width // 4, 1, 1),
        output_shapes=[output], output_dtypes=[first.dtype],
    )
    return joined
