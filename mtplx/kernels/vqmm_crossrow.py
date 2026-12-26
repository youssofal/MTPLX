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

"""Crossrow multi-row QMV for 4-bit/g64 verify widths (M 2..9).

Adapted crossrow ``affine4_g64`` QMV design (see Apple MIT license header
above) onto an ``mx.fast.metal_kernel`` launch for the qwen4_exp family
shapes. The technique: small-M quantized matmul is WEIGHT-bandwidth-bound,
so one packed-weight read is dotted against TWO activation rows (float2
accumulators) — qmv-class weight traffic per PAIR of rows instead of per
row. Activations are pre-scaled by 1, 1/16, 1/256, 1/4096 at load so the
nibble dot runs on masked (unshifted) weights, and the affine bias term
rides on the raw activation sums.

Routing law (4 falsifications strong): this replaces library calls ONLY
where a microbench on the exact shape shows a win; everything else stays
stock. Use ``vqmm_crossrow_eligible`` + measured shape allowlists.
"""

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# One threadgroup = 64 threads = 2 simdgroups x 4 output rows; tg.x picks
# the input-row PAIR (ceil(M/2) groups), tg.y the 8-row output tile.
# 32 lanes x 16 values = one 512-wide k block per iteration; each 4-lane
# cluster shares one g64 scale group. Odd-M tail pairs a zeroed second row
# (identical output; the unused half rides arithmetic the weight-bound
# kernel has free).
_SRC = _METAL["_SRC"]


@lru_cache(maxsize=16)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_vqmm_crossrow_g64",
        input_names=["x", "w", "scales", "biases", "params"],
        output_names=["y"],
        header=_HEADER,
        source=_SRC,
    )


def vqmm_crossrow_eligible(x, module) -> bool:
    if x.ndim < 2 or not (2 <= int(x.shape[-2]) <= 9):
        return False
    if getattr(module, "bits", None) != 4 or getattr(module, "group_size", None) != 64:
        return False
    w = getattr(module, "weight", None)
    if w is None or w.dtype != mx.uint32:
        return False
    k = int(x.shape[-1])
    if k % 512 != 0 or int(w.shape[1]) * 8 != k:
        return False
    if getattr(module, "scales", None) is None or module.scales.dtype != x.dtype:
        return False
    if getattr(module, "bias", None) is not None:
        return False
    return True


def vqmm_crossrow(x, module):
    """x [.., M, K] (M 2..9), module a 4-bit/g64 QuantizedLinear.
    Returns x @ W.T like mx.quantized_matmul(transpose=True)."""
    if not vqmm_crossrow_eligible(x, module):
        return mx.quantized_matmul(
            x, module.weight, module.scales, module.biases,
            transpose=True, group_size=module.group_size, bits=module.bits,
        )
    lead = x.shape[:-2]
    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(module.weight.shape[0])
    x2 = x.reshape(m, k)
    params = mx.array([k, n], dtype=mx.int32)
    kern = _kernel()
    (y,) = kern(
        inputs=[x2, module.weight, module.scales, module.biases, params],
        template=[("T", x.dtype), ("M", m)],
        grid=(((m + 1) // 2) * 64, (n + 7) // 8, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(*lead, m, n)
