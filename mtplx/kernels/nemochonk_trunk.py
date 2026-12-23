# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Three- and four-row affine projections for Nano blocks and target verification."""

from functools import cache

import mlx.core as mx

from mtplx.attention_context import row_stable_verify_required
from mtplx.nax_detect import nax_available


VERIFY_SHAPES = ((1, 3), (1, 4))

# The 96 dense GDP gates read the original input. Give each one a SIMD group
# ahead of the quantized work, keeping its three ordered sums of eight dot4s.
_GATES = r"""
if (tid < 96 * 32) {
    const uint channel = tid / 32;
    const uint lane = tid % 32;
    const device vec<T, 4>* inputs = (const device vec<T, 4>*)raw;
    const device vec<T, 4>* matrix = (const device vec<T, 4>*)gate_w;
    vec<float, ROWS> y = 0;
    for (uint base = lane; base < 768; base += 256) {
        vec<float, ROWS> part = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint k = base + 32 * j;
            const float4 w = float4(matrix[768 * channel + k]);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r)
                part[r] += dot(w, float4(inputs[768 * r + k]));
        }
        y += part;
    }
    #pragma unroll
    for (ushort d = 16; d; d >>= 1) y += simd_shuffle_down(y, d);
    if (lane == 0)
        for (uint r = 0; r < ROWS; ++r) gates[96 * r + channel] = T(y[r]);
    return;
}
tid -= 96 * 32;
"""

_AFFINE = r"""
const uint col = tid >> 3;
const uint stream = tid & 7;
const device uint4* codes = (const device uint4*)w;
const device uint4* activations = (const device uint4*)x;
constexpr uint blocks = 16 / BITS;  // eight-value blocks per 128-bit load
vec<float, ROWS> y = 0;
#pragma clang loop unroll(disable)
for (uint g = stream; g < K / 64; g += 8) {
    const uint p = col * (K / 64) + g;
    const float s = scales[p], bias = biases[p];
    const float4 scale = BITS == 4 ? float4(s, s / 16, s, s / 16) : float4(s);
    #pragma clang loop unroll(disable)
    for (uint first = 0; first < 8; first += blocks) {
        const uint4 packed = codes[(p * 8 + first) / blocks];
        #pragma unroll
        for (uint j = 0; j < blocks; ++j) {
            float4 lo, hi;
            if (BITS == 4) {
                // FP16 spacing is 1 at 1024. Recover both masked bytes exactly,
                // keeping the high nibble scaled by 16 until the FP32 product.
                const uint2 q(packed[j], packed[j] >> 8);
                const half4 e = as_type<half4>((q & 0x000f000fu) | 0x64006400u) - 1024.h;
                const half4 o = as_type<half4>((q & 0x00f000f0u) | 0x64006400u) - 1024.h;
                lo = float4(e.x, o.x, e.z, o.z);
                hi = float4(e.y, o.y, e.w, o.w);
            } else {
                lo = float4(as_type<uchar4>(packed[2 * j]));
                hi = float4(as_type<uchar4>(packed[2 * j + 1]));
            }
            lo = lo * scale + bias;
            hi = hi * scale + bias;
            // Each decoded weight feeds every row before the next load.
            // Preserve the eight-product FP32 subtotal and its rounding point.
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = activations[r * (K / 8) + g * 8 + first + j];
                const float4 a = float4(as_type<vec<T, 4>>(v.xy));
                const float4 b = float4(as_type<vec<T, 4>>(v.zw));
                float part = 0;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) part += a[i] * lo[i];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) part += b[i] * hi[i];
                y[r] += part;
            }
        }
    }
}
#pragma unroll
for (ushort d = 4; d; d >>= 1) y += simd_shuffle_down(y, d);
if (stream == 0)
    for (uint r = 0; r < ROWS; ++r) out[N * r + col] = T(y[r]);
"""


@cache
def _kernel(rows, gated):
    body = (_GATES if gated else "") + _AFFINE
    return mx.fast.metal_kernel(
        name=f"nc_trunk{rows}" + ("_gdp" if gated else ""),
        input_names=["x", "w", "scales", "biases"] + (["raw", "gate_w"] if gated else []),
        output_names=["out", "gates"] if gated else ["out"],
        source=f"constexpr uint ROWS = {rows};\nuint tid = thread_position_in_grid.x;\n" + body,
    )


@cache
def _tested_gpu():
    return mx.__version__ == "0.32.2" and mx.device_info(mx.gpu).get("device_name") == "Apple M5 Max"


def supported(x, w, scales, biases, group_size, bits, mode):
    # Both widths use the same reduction. Greedy verification needs the
    # single-row order enforced by the quantized_matmul hook.
    return (
        x.shape[:2] in VERIFY_SHAPES and x.ndim == 3
        and not row_stable_verify_required()
        and mode == "affine" and group_size == 64 and bits in (4, 8)
        and (x.shape[1] == 3 or bits == 4)
        and w.ndim == 2 and w.dtype == mx.uint32
        and (x.shape[-1], w.shape[0]) in (
            (3072, 18432), (3072, 4608), (3072, 4096), (3072, 12288),
            (1536, 3072), (4096, 3072), (12288, 3072), (3072, 262144),
        )
        and w.shape[1] == x.shape[-1] * bits // 32
        and biases is not None and scales.shape == biases.shape == (w.shape[0], x.shape[-1] // 64)
        and x.dtype == scales.dtype == biases.dtype and x.dtype in (mx.bfloat16, mx.float16)
        and mx.default_device() == mx.gpu and nax_available() and _tested_gpu()
    )


def project(x, w, scales, biases, bits, *, gates=None):
    """Input is already rotated. Optional gates take (unrotated input, dense weights)."""
    rows, n = x.shape[1], w.shape[0]
    extra = [] if gates is None else list(gates)
    return _kernel(rows, gates is not None)(
        inputs=[x, w, scales, biases, *extra],
        template=[("T", x.dtype), ("K", x.shape[-1]), ("N", n), ("BITS", bits)],
        grid=(8 * n + (3072 if gates is not None else 0), 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, n)] + ([(1, rows, 96)] if gates is not None else []),
        output_dtypes=[x.dtype] * (2 if gates is not None else 1),
    )
