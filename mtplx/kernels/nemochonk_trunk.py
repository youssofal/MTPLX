# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Nano's dense multiplies for decode: every weight is read once, whatever the number of checked rows.

``_AFFINE`` (class A) has the bits of ``mx.quantized_matmul`` on every Mac from M3 on and serves the
rows where it is faster (``FASTER``). M1 and M2 keep ``one_read_rows``, which has their bits.

``_TURN`` and ``_BYTES`` (class C, off until the switch names ``nemochonk_bytes``) give the
work to the tensor units of an M5. Those take whole bytes at twice the pace of 16-bit floats,
so x goes in as two bytes a value and the weights as the codes they are stored in. Eight rows
then cost what one costs; sixteen, a round that several chats share, read the weights once too.
The error against exact arithmetic is that of ``_AFFINE``; one to four outputs in a hundred round
the other way. A row gets the same bits at any width.

At temperature 0 a check must repeat the bits of one-word steps, so it stays with ``row_stable_verify``.

Shapes are read at run time, so few pipelines serve every layer, and :func:`prove` checks
each against exact arithmetic on this Mac when a pack loads.
"""

from functools import cache
import logging
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from mtplx.attention_context import row_stable_verify_required
from mtplx.kernels import launch_cuts
from mtplx.kernels.one_read_rows import _generation
from mtplx.nax_detect import nax_available
from mtplx.quant_hadamard import fwht32_pair, fwht_block


logger = logging.getLogger(__name__)

#: Rows where one read beat MLX on an M5 Max, by the bits of a weight: MLX reads the weights again every five rows.
FASTER = {4: (3, 4, 5, 6), 8: (3, 6), "fp8": (3, 4, 5, 6)}
BYTE_ROWS = 16
_BYTE_CHECKS = (3, 8, BYTE_ROWS)  # both tiles, one of them partly filled
BYTES = "nemochonk_bytes"
launch_cuts.register(BYTES, "C", "Mistral 5 Nano's checks go to the tensor units as whole bytes", None)
_PROVEN: set[tuple] = set()


class Bytes(NamedTuple):
    """A rotated x for the tensor units: row r is ``units[r] * (256 * planes[2r] + planes[2r + 1])`` in every group of 64."""

    planes: mx.array
    units: mx.array
    sums: mx.array  # of x over each group, for the biases


# The 96 dense GDP gates read the original input. Give each one a SIMD group
# ahead of the quantized work, keeping its three ordered sums of eight dot4s.
_GATES = r"""
if (tid < 96 * 32) {
    const uint channel = tid / 32;
    const uint lane = tid % 32;
    const device vec<T, 4>* inputs = (const device vec<T, 4>*)raw;
    const device vec<T, 4>* matrix = (const device vec<T, 4>*)gate_w;
    float y[ROWS] = {};
    for (uint base = lane; base < 768; base += 256) {
        float part[ROWS] = {};
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint k = base + 32 * j;
            const float4 w = float4(matrix[768 * channel + k]);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r)
                part[r] += dot(w, float4(inputs[768 * r + k]));
        }
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) y[r] += part[r];
    }
    #pragma unroll
    for (ushort d = 16; d; d >>= 1) {
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
    }
    if (lane == 0)
        for (uint r = 0; r < ROWS; ++r) gates[96 * r + channel] = T(y[r]);
    return;
}
tid -= 96 * 32;
"""

_AFFINE = r"""
const uint K = WIDTH ? WIDTH : x_shape[2], N = w_shape[0];
const uint col = tid >> 3;
const uint stream = tid & 7;
const device uint4* codes = (const device uint4*)w;
const device uint4* activations = (const device uint4*)x;
constexpr uint blocks = 16 / BITS;  // eight-value blocks per 128-bit load
float y[ROWS] = {};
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
for (ushort d = 4; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0)
    for (uint r = 0; r < ROWS; ++r) out[N * r + col] = T(y[r]);
"""

_TENSOR_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define EACH(i, n) _Pragma("clang loop unroll(full)") for (uint i = 0; i < (n); ++i)
"""

# One group of 64 values of one row: the signed Hadamard rotation over 32, rounded to 16 bits as every
# Mac multiplies it, then 15-bit whole numbers in a unit of the group's own (a power of two).
_TURN = r"""
template <typename T, bool SPLIT, bool SQUARE>
inline void nc_turn(const device T* x, const device int8_t* signs, device int8_t* planes, device float* units, device float* sums,
                    uint K, uint2 at, uint lane) {
    const uint g = at.x, row = at.y, i = 64 * g + lane;
    float2 v = float2(float(x[row * K + i]), float(x[row * K + i + 32]));
    const float2 sign = float2(signs[i], signs[i + 32]);
    if (SQUARE) {  // the feed-forward activation: 16 tanh(v / 16), negative values off, squared
        const float2 c = float2(vec<T, 2>(16 * tanh(v * 0.0625f)));
        v = select(float2(vec<T, 2>(c * c)), float2(0), v <= 0);
    }
    v *= sign;
    #pragma unroll
    for (uint bit = 1; bit < 32; bit <<= 1) {
        const float2 other = simd_shuffle_xor(v, bit);
        v = lane & bit ? other - v : v + other;
    }
    v = float2(vec<T, 2>(v * 0.17677669529663687f * sign));
    const float top = simd_max(max(abs(v.x), abs(v.y)));
    const float unit = top > 0 ? as_type<float>(as_type<uint>(top) & 0x7f800000u) * 0x1p-13f : 1;
    const int2 whole = int2(rint(v / unit)), high = (whole + 128) >> 8, low = whole - (high << 8);
    // Nibbles leave a word as four even weights, then four odd ones, so x waits in that order: 16 even, 16 odd.
    const uint to = 64 * g + (SPLIT ? 16 * (lane & 1) + lane / 2 : lane);
    #pragma unroll
    for (uint half32 = 0; half32 < 2; ++half32) {
        planes[2 * row * K + to + 32 * half32] = high[half32];
        planes[(2 * row + 1) * K + to + 32 * half32] = low[half32];
    }
    const float sum = simd_sum(v.x + v.y);
    if (lane == 0) {
        units[row * (K / 64) + g] = unit;
        sums[row * (K / 64) + g] = sum;
    }
}
"""

# x (q s + b) = s unit (256 (high q) + low q) + b (sum of x), where the tensor units add up high q and
# low q for 64 weights as whole numbers. The weights go from memory through registers straight into the
# units: no threadgroup memory, no barrier, and the next group travels while this one is multiplied.
_BYTES = r"""
typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> planes_t;
typedef mpp::tensor_ops::matmul2d_descriptor plan;
constexpr uint STREAMS = 8, WORDS = BITS / 4, HALVES = TILE / 16;  // words of a column that one lane feeds into 32 weights; eight rows of x a half
const uint K = planes_shape[1], N = w_shape[0], rows = units_shape[0], groups = K / 64;
const uint col = 32 * threadgroup_position_in_grid.x, stream = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
// How a register tile lies over the lanes: this one holds weights 4 across .. + 3, and later the sums of two rows
// of x (both bytes) in every half, of the columns down, + 8, + 16 and + 24. Any other layout fails the load check.
const uint across = ((lane >> 2) & 2) | (lane & 1), down = ((lane >> 2) & 4) | ((lane >> 1) & 3), first = 2 * across;
constexpr auto shape = plan(32, TILE, 32, false, true, false, plan::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
planes_t x(const_cast<device int8_t*>(planes), dextents<int, 2>(int(K), TILE));
typedef tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline> left_t;
typedef decltype(x.template slice<32, TILE>(0, 0)) right_t;
auto codes = multiply.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto part = multiply.template get_destination_cooperative_tensor<left_t, right_t, int>();
uint ahead[4][2][WORDS];
float4 scale_ahead = 0, bias_ahead = 0;
float2 total[4][HALVES] = {};
auto fetch = [&](uint g) {
    EACH(c, 4) {
        const uint at = (col + down + 8 * c) * groups + g;
        EACH(h, 2) EACH(j, WORDS) ahead[c][h][j] = w[at * 2 * BITS + BITS * h + 4 * j + across];
        scale_ahead[c] = float(scales[at]);
        bias_ahead[c] = float(biases[at]);
    }
};
if (stream < groups) fetch(stream);
#pragma clang loop unroll(disable)
for (uint g = stream; g < groups; g += STREAMS) {
    uint now[4][2][WORDS];
    EACH(c, 4) EACH(h, 2) EACH(j, WORDS) now[c][h][j] = ahead[c][h][j];
    // An eight-bit code goes in as the signed byte q - 128; the bias takes the 128 back.
    const float4 scale = scale_ahead, bias = BITS == 4 ? bias_ahead : fma(scale_ahead, 128, bias_ahead);
    if (g + STREAMS < groups) fetch(g + STREAMS);
    EACH(i, TILE) part[i] = 0;
    EACH(h, 2) {
        EACH(c, 4) EACH(f, 2) {
            const char4 four = as_type<char4>(BITS == 4 ? (now[c][h][0] >> (4 * f)) & 0x0f0f0f0fu : now[c][h][f % WORDS] ^ 0x80808080u);
            EACH(j, 4) codes[16 * (c / 2) + 8 * f + 4 * (c % 2) + j] = four[j];
        }
        right_t bytes = x.template slice<32, TILE>(int(64 * g + 32 * h), 0);
        multiply.run(codes, bytes, part);
    }
    EACH(u, HALVES) EACH(r, 2) {
        const uint row = 8 * u + first + r;
        if (row >= rows) continue;
        const float unit = units[row * groups + g], sum = sums[row * groups + g];
        EACH(c, 4) {
            const uint i = 4 * (HALVES == 1 ? c : 4 * (c / 2) + 2 * u + c % 2) + 2 * r;
            const int whole = 256 * int(part[i]) + int(part[i + 1]);
            total[c][u][r] += float(whole) * (scale[c] * unit) + bias[c] * sum;
        }
    }
}
threadgroup float sums_of[STREAMS][8 * HALVES][32];
EACH(c, 4) EACH(u, HALVES) EACH(r, 2) sums_of[stream][8 * u + first + r][down + 8 * c] = total[c][u][r];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (stream == 0) EACH(r, 8 * HALVES) {
    if (r >= rows) break;
    float y = 0;
    EACH(s, STREAMS) y += sums_of[s][r][lane];
    out[N * r + col + lane] = T(y);
}
"""

# Optimized-Quality keeps its shared experts and dense layers in 8-bit float, one power of two per 32 weights.
# MLX adds up a whole group before it applies the scale, four products at a time, and gives a column sixteen lanes.
_FP8 = r"""
const uint K = x_shape[2], N = w_shape[0];
const uint tid = thread_position_in_grid.x, col = tid >> 4, stream = tid & 15;
const device uint4* codes = (const device uint4*)w;
const device uint4* activations = (const device uint4*)x;
float y[ROWS] = {};
#pragma clang loop unroll(disable)
for (uint g = stream; g < K / 32; g += 16) {
    const uint p = col * (K / 32) + g;
    float part[ROWS] = {};
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < 2; ++i) {
        const uint4 packed = codes[2 * p + i];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            // FP16 holds every 8-bit float at 1/256 of its value: same sign and mantissa, wider exponent.
            const ushort4 a = ushort4(as_type<uchar4>(packed[2 * j])), b = ushort4(as_type<uchar4>(packed[2 * j + 1]));
            const float4 lo = float4(as_type<half4>(ushort4((a & 0x80) << 8 | (a & 0x7f) << 7)));
            const float4 hi = float4(as_type<half4>(ushort4((b & 0x80) << 8 | (b & 0x7f) << 7)));
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = activations[r * (K / 8) + 4 * g + 2 * i + j];
                part[r] += dot(lo, float4(as_type<vec<T, 4>>(v.xy)));
                part[r] += dot(hi, float4(as_type<vec<T, 4>>(v.zw)));
            }
        }
    }
    const float scale = as_type<float>((uint(scales[p]) + 8) << 23);
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += scale * part[r];
}
#pragma unroll
for (ushort d = 8; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0)
    for (uint r = 0; r < ROWS; ++r) out[N * r + col] = T(y[r]);
"""


@cache
def _affine_kernel(gated):
    return mx.fast.metal_kernel(
        name="nc_trunk" + ("_gdp" if gated else ""),
        input_names=["x", "w", "scales", "biases"] + (["raw", "gate_w"] if gated else []),
        output_names=["out", "gates"] if gated else ["out"],
        source="uint tid = thread_position_in_grid.x;\n" + (_GATES if gated else "") + _AFFINE,
    )


@cache
def _turn_kernel(pair):
    call = "nc_turn<T, SPLIT{0}, SQUARE>(x{0}, signs{0}, planes{0}, units{0}, sums{0}, x{0}_shape[2], threadgroup_position_in_grid.xy, thread_index_in_simdgroup);"
    names = lambda *of: [n + i for i in ("", "2")[: 1 + pair] for n in of]
    return mx.fast.metal_kernel(
        name="nc_trunk_turn" + ("_pair" if pair else ""), input_names=names("x", "signs"), output_names=names("planes", "units", "sums"),
        header=_TURN, source=f"if (threadgroup_position_in_grid.z) {call.format('2')} else {call.format('')}" if pair else call.format(""),
    )


@cache
def _bytes_kernel():
    return mx.fast.metal_kernel(
        name="nc_trunk_bytes", input_names=["planes", "units", "sums", "w", "scales", "biases"], output_names=["out"],
        header=_TENSOR_HEADER, source=_BYTES,
    )


@cache
def _fp8_kernel():
    return mx.fast.metal_kernel(name="nc_trunk_fp8", input_names=["x", "w", "scales"], output_names=["out"], source=_FP8)


def affine(x, w, scales, biases, bits, gates=None):
    rows, n = x.shape[1], w.shape[0]
    return _affine_kernel(gates is not None)(
        inputs=[x, w, scales, biases, *(gates or ())],
        # Four fifths of the weights stand behind the model width: fixing it makes the set-up of a thread an eighth shorter.
        template=[("T", x.dtype), ("ROWS", rows), ("BITS", bits), ("WIDTH", 3072 * (x.shape[2] == 3072))],
        grid=(8 * n + (3072 if gates else 0), 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, n)] + ([(1, rows, 96)] if gates else []),
        output_dtypes=[x.dtype] * (2 if gates else 1),
    )


def turn(*inputs, square=False):
    """One launch for one or two (x, signs, bits of the weights) of the same shape. Returns their :class:`Bytes`."""
    (_, rows, k), dtype = inputs[0][0].shape, inputs[0][0].dtype
    tile = 16 if rows <= 8 else 32
    out = _turn_kernel(len(inputs) == 2)(
        inputs=[a for x, signs, _ in inputs for a in (x, signs)],
        template=[("T", dtype), ("SQUARE", square)] + [("SPLIT" + i, bits == 4) for i, (_, _, bits) in zip(("", "2"), inputs)],
        grid=(k // 2, rows, len(inputs)), threadgroup=(32, 1, 1),
        output_shapes=[(tile, k), (rows, k // 64), (rows, k // 64)] * len(inputs), output_dtypes=[mx.int8, mx.float32, mx.float32] * len(inputs),
    )
    return [Bytes(*out[i : i + 3]) for i in range(0, len(out), 3)]


def times(x, w, scales, biases, bits):
    rows, n = x.units.shape[0], w.shape[0]
    return _bytes_kernel()(
        inputs=[*x, w, scales, biases], template=[("T", scales.dtype), ("BITS", bits), ("TILE", x.planes.shape[0])],
        grid=(8 * n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, rows, n)], output_dtypes=[scales.dtype],
    )[0]


def fp8(x, w, scales):
    rows, n = x.shape[1], w.shape[0]
    return _fp8_kernel()(
        inputs=[x, w, scales], template=[("T", x.dtype), ("ROWS", rows)],
        grid=(16 * n, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, rows, n)], output_dtypes=[x.dtype],
    )[0]


def _error(kind, dtype, bits, rows, k=3072):
    """Largest error against 64-bit arithmetic on small fixed weights, relative to each output's size plus the rms."""
    n, rng = 64, np.random.default_rng(rows)
    exact = lambda a: np.array(a.astype(mx.float32), np.float64)
    off = lambda got, want: float((np.abs(exact(got) - want) / (np.abs(want) + want.std())).max())
    if bits == "fp8":
        code, power = rng.integers(0, 127, (n, k)) | rng.integers(0, 2, (n, k)) << 7, rng.integers(112, 124, (n, k // 32))
        mantissa, exponent = code & 7, code >> 3 & 15
        value = np.where(exponent > 0, (8 + mantissa) * 2.0 ** (exponent - 10.0), mantissa * 2.0**-9)
        x = mx.array(rng.standard_normal((1, rows, k)).astype(np.float32)).astype(dtype)
        out = fp8(x, mx.array(code.astype(np.uint8)).view(mx.uint32), mx.array(power.astype(np.uint8)))
        return off(out[0], exact(x[0]) @ (np.where(code >> 7, -value, value) * np.repeat(2.0 ** (power - 127.0), 32, 1)).T)
    q = rng.integers(0, 1 << bits, (n, k))
    packed = (q[:, ::2] | q[:, 1::2] << 4 if bits == 4 else q).astype(np.uint8)
    scales = rng.uniform(0.018, 0.095, (n, k // 64)) * rng.choice((-1, 1), (n, k // 64)) / (1 << bits)
    biases = scales * rng.uniform(-0.65, -0.35, scales.shape) * (1 << bits)
    x, scales, biases, gate = (
        mx.array(a.astype(np.float32)).astype(dtype)
        for a in (rng.standard_normal((1, rows, k)), scales, biases, rng.normal(0, 0.02, (96, k)))
    )
    args = (mx.array(packed).view(mx.uint32), scales, biases, bits)
    turned = exact(x[0])
    if kind == "bytes":
        signs = rng.choice((-1, 1), k)
        got = [times(turn((x, mx.array(signs.astype(np.int8)), bits))[0], *args)]
        order = np.arange(32)
        hadamard = 1.0 - 2.0 * (np.bitwise_count(order[:, None] & order) & 1)
        turned = ((turned * signs).reshape(rows, -1, 32) @ hadamard).reshape(rows, k) * signs / 32**0.5
    else:
        got = affine(x, *args, (x, gate)) if kind == "gates" else affine(x, *args)
    weights = q * np.repeat(exact(scales), 64, 1) + np.repeat(exact(biases), 64, 1)
    return max(off(out[0], at @ matrix.T) for out, at, matrix in zip(got, (turned, exact(x[0])), (weights, exact(gate))))


@cache
def prove(dtype, bits):
    """Check each kernel once at load for a format of this pack (4, 8 or "fp8") and return what failed. Later loads read the stored verdict."""
    from mtplx.engine.selfcheck_cache import run_cached_selfcheck

    if bits not in FASTER:
        return ()
    failed = []

    def check(kind, widths):
        bad = []
        for rows in widths:
            ok, error, _ = run_cached_selfcheck(
                check_id=f"nemochonk_trunk_{kind}_{rows}", dtype_sig=f"{dtype}:q{bits}",
                tolerance=0.01,  # 16-bit x and outputs cost up to 0.006; one wrong scale of 3,072 shows as 0.17
                probe=lambda: max(_error(kind, dtype, bits, rows, k) for k in ((1536, 3072) if kind == "affine" else (3072,))),
                source_paths=[__file__],
            )
            if ok:
                _PROVEN.add((kind, dtype, bits, rows))
            else:
                bad.append(f"{kind} at {rows} rows ({error:.3g})")
        failed.extend(bad)
        return not bad

    whole = False
    if bits != "fp8" and launch_cuts.requested(BYTES):
        whole = nax_available() and check("bytes", _BYTE_CHECKS)
        launch_cuts.model_verdict(BYTES, None if whole else "; ".join(failed) or "this Mac has no tensor units")
    if not whole and (_generation() or 0) >= 15:  # M1 and M2: MLX's product has other bits there, and one_read_rows serves it
        check("affine", FASTER[bits])
        if bits != "fp8":
            check("gates", [rows for rows in FASTER[bits] if rows < 6])  # from six rows on MLX adds the gates up in another order
    if failed:
        logger.warning("[mtplx] Nano multiplies that failed their load check and stay off: %s", ", ".join(failed))
    return tuple(failed)


def in_bytes(dtype, bits):
    """Whether the tensor units take the products of this format."""
    return all(("bytes", dtype, bits, rows) in _PROVEN for rows in _BYTE_CHECKS)


def supported(x, w, scales, biases, group_size, bits, mode):
    """True when this module serves the product: :func:`rotate` and :func:`project`, or :func:`fp8` for 8-bit float weights."""
    if mode == "mxfp8":
        bits, fits = "fp8", group_size == 32 and biases is None
    else:
        fits = mode == "affine" and group_size == 64 and biases is not None and x.dtype == scales.dtype == biases.dtype
    if not (
        fits and x.ndim == 3 and x.shape[0] == 1 and w.ndim == 2 and w.shape[0] % 32 == 0
        and x.shape[2] % 64 == 0 and mx.default_device() == mx.gpu
    ):
        return False
    rows = x.shape[1]
    if row_stable_verify_required():  # temperature 0
        return False
    return 1 < rows <= BYTE_ROWS if in_bytes(x.dtype, bits) else ("affine", x.dtype, bits, rows) in _PROVEN


def rotate(x, signs, bits):
    """``x`` rotated for a supported layer, in the form :func:`project` multiplies fastest on this Mac."""
    return turn((x, signs, bits))[0] if in_bytes(x.dtype, bits) else fwht_block(x, 32, signs)


def rotate_pair(a, b):
    """:func:`rotate` for two (x, signs, bits) of the same shape in one launch."""
    whole = all(in_bytes(x.dtype, bits) for x, _, bits in (a, b))
    return turn(a, b) if whole else fwht32_pair(*a[:2], *b[:2])


def project(x, w, scales, biases, bits, *, gates=None):
    """Product of a rotated ``x``. Optional gates take (unrotated input, dense weights) and ride along where they fit."""
    if isinstance(x, Bytes):
        out = times(x, w, scales, biases, bits)
    elif (
        gates is not None and ("gates", x.dtype, bits, x.shape[1]) in _PROVEN
        and gates[1].shape == (96, 3072) and gates[1].dtype == x.dtype
    ):
        return tuple(affine(x, w, scales, biases, bits, gates))
    else:
        out = affine(x, w, scales, biases, bits)[0]
    return out, None if gates is None else gates[0] @ gates[1].T
