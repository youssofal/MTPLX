"""RMS-normalize two independent sets of heads and place both in the consumer's layout."""

from functools import lru_cache
import math

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


_NORM_WRITE = """
    for (uint i = 0; i < 4; ++i) {
        dst[base + i] = weight[base + i] * T(float(x[i]) * partials[0]);
    }
"""

_ROTARY_WRITE = _METAL["_ROTARY_WRITE"]


@lru_cache(maxsize=None)
def _kernel(name, rotate):
    return mx.fast.metal_kernel(
        name=name,
        input_names=["first", "second", "first_weight", "second_weight", "eps"] +
                    (["offset", "log_base", "scale"] if rotate else []),
        output_names=["joined"],
        source=_METAL["_kernel.source"] + (_ROTARY_WRITE if rotate else _NORM_WRITE),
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
