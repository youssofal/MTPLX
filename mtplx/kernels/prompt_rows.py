# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A prompt's rows times packed weights, on M1 and M2.

Reading a prompt is thousands of rows times every packed matrix of the model.  The library cuts such a product
into tiles of 32 rows by 32 outputs and gives each to four simdgroups, 16 rows by 16 outputs apiece.  On an M1
that leaves 16 multiplying instructions among the 96 of its inner loop.  The others copy the rows, unpack the
weights (again for every 32 rows) and load both back, and two barriers every 32 inputs make the four wait for
each other.

Here one simdgroup holds 64 rows by 24 outputs in its registers and reads rows and weights where they lie.  48 of
the 136 instructions of its loop multiply on the same M1, a weight is unpacked once for 64 rows, nothing is
copied and nobody waits for another.  With 32 outputs the registers are full: the loop then cannot load ahead and
waits for memory 20 times for 64 products, here 7 times for 48.

The sums are the library's: its own 8 by 8 block product, over the inputs in ascending order, in 32 bits, rounded
once at the end, on weights unpacked with its rounding.  So the bits are the same, and ``proven`` checks that on
the running GPU before the first use.  A product that does not match stays with the library, with a warning, and
``/health`` names it.

No M1 or M2 has timed this for us.  An M5 that plays one gains only 5%, because it runs the extra instructions
beside the multiplying ones, which an M1 cannot.  So each Mac times both forms once and keeps the faster (``timed``).

``install`` puts the kernel behind ``mx.quantized_matmul`` for prompts, so every model family gets it.
``prefill_moe_tiles`` builds the routed experts of M1 to M4 on the same ``HEADER``.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx.attention_context import current_attention_phase
from mtplx.kernels import launch_cuts, library_headers, one_read_rows

log = logging.getLogger(__name__)

CUT = "prompt_rows"
_NAME = "mtplx_prompt_rows"
#: One simdgroup's tile, in blocks of 8: 64 rows by 24 outputs.
_ROW_BLOCKS, _COLUMN_BLOCKS = 8, 3
_ROWS, _COLUMNS = 8 * _ROW_BLOCKS, 8 * _COLUMN_BLOCKS
_LIBRARY_TILE = 32
_BITS = (4, 6, 8)
_GROUPS = (32, 64, 128)
_DTYPES = (mx.float16, mx.bfloat16)

HEADER = r"""
namespace mtplx_prompt {

using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;  // the library's block product and its layout over the lanes
using frag2 = typename Frag::frag_type;

// Where this lane reads its row in each block of 8 rows.
template <typename T, int F>
struct Rows {
    const device T* at[F];
};

// Where the packed rows of each block of 8 neighbouring outputs start.
template <typename T, typename ST, int C>
struct Packs {
    const device uint8_t* w[C];
    const device ST* s[C];
    const device T* b[C];
};

// Two codes, one in each half of a word, as exact halves: placed under the exponent of 1024.  An M1 converts an
// integer at a quarter of the rate of an add.
inline half2 codes(uint two) { return as_type<half2>(two | 0x64006400u) - 1024.0h; }

// The codes one input has in two neighbouring rows of weights, one in each half of a word.  Of 8 bits: a byte.  Of 6: in
// two bytes, `shift` bits in.
template <int BITS>
inline uint pair(const device uint8_t* w, int row_bytes, uint shift) {
    if (BITS == 8) return as_type<uint>(ushort2(w[0], w[row_bytes]));
    const uchar2 one = *reinterpret_cast<const device packed_uchar2*>(w);
    const uchar2 other = *reinterpret_cast<const device packed_uchar2*>(w + row_bytes);
    return (as_type<uint>(uchar4(one, other)) >> shift) & 0x003f003fu;
}

// Adds rows[8 F, K] @ W[8 C, K].T to `acc`, all of it in this simdgroup.  LEVELS: a 4-bit code names one of 16 levels,
// a pair of them is read from `levels`, and there is no bias.
template <typename T, typename ST, int BITS, int GS, bool LEVELS, int F, int C>
inline void product(int K, ushort2 at, Rows<T, F> row, Packs<T, ST, C> pack, constant half2* levels, thread frag2 (&acc)[F][C]) {
    const int row_bytes = K * BITS / 8;
    const int groups = K / GS;
    // Of the 8 codes of a step, this lane's starts in this byte.  Of 6 bits it reads two bytes, never past the step.
    const int start = BITS == 8 ? int(at.y) : BITS == 6 ? min(int(at.y) * 6 / 8, 4) : 0;
    const uint shift = uint(at.y) * 6 - 8 * start;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        pack.w[c] += int(at.x) * row_bytes + start;
        pack.s[c] += int(at.x) * groups;
        if (!LEVELS) pack.b[c] += int(at.x) * groups;
    }
    const uint nibble = 4u * at.y;
    for (int g = 0; g < groups; ++g) {
        float2 s[C], b[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            s[c] = float2(float(pack.s[c][g]), float(pack.s[c][groups + g]));
            if (!LEVELS) b[c] = float2(float(pack.b[c][g]), float(pack.b[c][groups + g]));
        }
        for (int block = 0; block < GS / 32; ++block) {
            uint4 pairs[C];  // of 4-bit codes: this lane's input of each 8, for both of its outputs
            if (BITS == 4) {
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint4 lo = *reinterpret_cast<const device uint4*>(pack.w[c]) >> nibble;
                    const uint4 hi = *reinterpret_cast<const device uint4*>(pack.w[c] + row_bytes) >> nibble;
                    pairs[c] = (lo & 15u) | ((hi & 15u) << (LEVELS ? 4u : 16u));
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                frag2 x[F], w[C];
                #pragma unroll
                for (int f = 0; f < F; ++f) x[f] = frag2(float(row.at[f][8 * k]), float(row.at[f][8 * k + 1]));
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    if (LEVELS) {
                        const float2 v = s[c] * float2(levels[pairs[c][k]]);
                        w[c] = frag2(float(static_cast<T>(v.x)), float(static_cast<T>(v.y)));
                    } else {
                        const uint two = BITS == 4 ? pairs[c][k] : pair<BITS>(pack.w[c] + BITS * k, row_bytes, shift);
                        const float2 v = s[c] * float2(codes(two)) + b[c];
                        w[c] = frag2(float(static_cast<T>(v.x)), float(static_cast<T>(v.y)));
                    }
                }
                #pragma unroll
                for (int f = 0; f < F; ++f) {
                    #pragma unroll
                    for (int i = 0; i < C; ++i) {
                        const int c = (f & 1) ? C - 1 - i : i;  // there and back, so neighbours share an operand
                        Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
                    }
                }
            }
            #pragma unroll
            for (int f = 0; f < F; ++f) row.at[f] += 32;
            #pragma unroll
            for (int c = 0; c < C; ++c) pack.w[c] += 4 * BITS;
        }
    }
}

}  // namespace mtplx_prompt
"""

_SOURCE = r"""
    constexpr int F = ROW_BLOCKS;
    constexpr int C = COLUMN_BLOCKS;
    const int M = x_shape[0], K = x_shape[1], N = w_shape[0];
    const int row0 = int(threadgroup_position_in_grid.y) * 8 * F;
    const int column0 = int(threadgroup_position_in_grid.x) * 8 * C;
    const ushort2 at = ushort2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    mtplx_prompt::Rows<T, F> row;
    #pragma unroll
    for (int f = 0; f < F; ++f) row.at[f] = x + size_t(min(row0 + 8 * f + int(at.y), M - 1)) * K + at.x;
    mtplx_prompt::Packs<T, T, C> pack;
    size_t column[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const size_t n = column[c] = min(column0 + 8 * c, N - 8);  // past the end the last block again, with the same sums
        pack.w[c] = reinterpret_cast<const device uint8_t*>(w) + n * (K * BITS / 8);
        pack.s[c] = scales + n * (K / GS);
        pack.b[c] = biases + n * (K / GS);
    }
    mtplx_prompt::frag2 acc[F][C] = {};
    mtplx_prompt::product<T, T, BITS, GS, false, F, C>(K, at, row, pack, nullptr, acc);
    for (int f = 0; f < F; ++f) {
        const int r = row0 + 8 * f + int(at.y);
        if (r >= M) break;
        device T* out = y + size_t(r) * N + at.x;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            out[column[c]] = static_cast<T>(acc[f][c].x);
            out[column[c] + 1] = static_cast<T>(acc[f][c].y);
        }
    }
"""


@lru_cache(maxsize=1)
def header() -> str:
    """The installed library's block product with ``HEADER`` on top of it."""

    body, why = library_headers.text("simd_tiles")
    if why is not None:
        raise RuntimeError(f"the installed library's block product cannot be read ({why})")
    return body + HEADER


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name=_NAME, input_names=["x", "w", "scales", "biases"], output_names=["y"], header=header(), source=_SOURCE,
    )


def product(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group: int) -> mx.array:
    """``x @ W.T`` for contiguous rows ``x[M, K]`` and packed ``W[N, K]``, ``N`` a multiple of 8."""

    rows, n = int(x.shape[0]), int(w.shape[0])
    return _kernel()(
        inputs=[x, w, scales, biases],
        template=[("T", x.dtype), ("BITS", bits), ("GS", group), ("ROW_BLOCKS", _ROW_BLOCKS), ("COLUMN_BLOCKS", _COLUMN_BLOCKS)],
        grid=(32 * -(-n // _COLUMNS), -(-rows // _ROWS), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x.dtype],
    )[0]


# ------------------------------------------------------------------ which products, and the check on this GPU

_LIBRARY = mx.quantized_matmul
#: Class of product -> None when its bits are the library's here, else why the library serves it.
_PROVEN: dict[tuple, str | None] = {}
#: Class of product -> the best milliseconds of the library and of this kernel on this Mac.
_TIMED: dict[tuple, tuple[float, float]] = {}
_TRIES = 5
_SERVED = {"products": 0}


def one_sum(rows: int, k: int, n: int, group: int) -> bool:
    """True where the library adds a product's inputs in one go.  It adds a small product in slices of the inputs, which rounds otherwise."""

    tiles = -(-n // _LIBRARY_TILE) * -(-rows // _LIBRARY_TILE)
    step = max(group, _LIBRARY_TILE)
    slices = min(512 // tiles, k // step)
    return all(k % (cut * step) for cut in range(2, slices + 1))


def _drawn(rows: int, k: int, n: int, bits: int, group: int, dtype: mx.Dtype) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
    keys = mx.random.split(mx.random.key(89 * bits + group), 4)
    w = mx.random.randint(0, 2**32 - 1, (n, k * bits // 32), dtype=mx.uint32, key=keys[0])
    s = (mx.random.normal((n, k // group), key=keys[1]) * 0.01).astype(dtype)
    b = (mx.random.normal((n, k // group), key=keys[2]) * 0.1).astype(dtype)
    return mx.random.normal((rows, k), key=keys[3]).astype(dtype), (w, s, b)


def _differs(bits: int, group: int, dtype: mx.Dtype) -> str | None:
    """None when random rows and rows whose sums nearly cancel (they show another order of adding) give the library's bits."""

    from mtplx.kernels.expert_block import products
    from mtplx.kernels.expert_block.geometry import Packing, Product

    rows, k, n = 837, 512, 320  # the fewest tiles the library adds in one go, with a short last tile
    random, pack = _drawn(rows, k, n, bits, group, dtype)
    sharp = products.sharp_rows(pack, Product(k, n, Packing(group, bits)), dtype, 8, 89 * bits + group)
    if sharp is None:
        return "no sharp row could be made"
    for kind, x in (("random", random), ("sharp", mx.tile(sharp, (105, 1))[:rows])):
        x = mx.contiguous(x)
        want = _LIBRARY(x, *pack, transpose=True, group_size=group, bits=bits)
        if not launch_cuts.bits_equal(product(x, *pack, bits=bits, group=group), want):
            return f"{kind} rows give other bits than the library"
    return None


def proven(bits: int, group: int, dtype: mx.Dtype) -> bool:
    """The library's bits on this GPU, checked once per class of product on small arrays of its own."""

    key = (bits, group, dtype)
    if key not in _PROVEN:
        try:
            why = _differs(*key)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves the library serving
            why = f"{type(exc).__name__}: {exc}"
        _PROVEN[key] = why and f"{bits}-bit g{group} {str(dtype).rpartition('.')[2]}: {why}"
        launch_cuts.model_verdict(CUT, _PROVEN[key])
        if why:
            log.warning("[prompt-rows] refused, so the library reads prompts through these weights: %s", _PROVEN[key])
    return _PROVEN[key] is None


def timed(bits: int, group: int, dtype: mx.Dtype) -> tuple[float, float]:
    """The best milliseconds of the library and of this kernel for a prompt's product, taken once on this Mac, in turns."""

    key = (bits, group, dtype)
    if key not in _TIMED:
        x, pack = _drawn(2048, 2048, 2048, bits, group, dtype)
        mx.eval(x, pack)
        forms = (
            lambda: _LIBRARY(x, *pack, transpose=True, group_size=group, bits=bits),
            lambda: product(x, *pack, bits=bits, group=group),
        )
        best = [float("inf"), float("inf")]
        for _ in range(_TRIES):
            for at, form in enumerate(forms):
                started = time.perf_counter()
                mx.eval(form())
                best[at] = min(best[at], 1000 * (time.perf_counter() - started))
        _TIMED[key] = best[0], best[1]
    return _TIMED[key]


def serves(rows: int, k: int, n: int, bits: int, group: int, dtype: mx.Dtype) -> bool:
    """True for a product of a prompt that this kernel gives the library's bits for, in less time."""

    return (
        rows > _LIBRARY_TILE and bits in _BITS and group in _GROUPS and dtype in _DTYPES
        and k % max(group, _LIBRARY_TILE) == 0 and n % _LIBRARY_TILE == 0 and one_sum(rows, k, n, group)
        and launch_cuts.requested(CUT) and proven(bits, group, dtype)
        and timed(bits, group, dtype)[1] < timed(bits, group, dtype)[0]
    )


def _quantized_matmul(x, w, scales, biases=None, transpose=True, group_size=None, bits=None, mode="affine", **stream):
    if (
        transpose and mode == "affine" and biases is not None and stream.get("stream") is None and current_attention_phase() == "prefill"
        and x.ndim > 1 and w.ndim == 2 and x.dtype == scales.dtype == biases.dtype
    ):
        k, n = int(x.shape[-1]), int(w.shape[0])
        rows, bits_, group = x.size // k, int(bits or 4), int(group_size or 64)
        if serves(rows, k, n, bits_, group, x.dtype):
            _SERVED["products"] += 1
            launch_cuts.engaged(CUT)
            flat = mx.contiguous(x.reshape(rows, k))
            return product(flat, w, scales, biases, bits=bits_, group=group).reshape(*x.shape[:-1], n)
    return _LIBRARY(x, w, scales, biases, transpose=transpose, group_size=group_size, bits=bits, mode=mode, **stream)


def install() -> bool:
    """Serve the packed products of every prompt.  Does nothing from M3 on."""

    global _LIBRARY
    if not one_read_rows.library_repeats_reads() or not launch_cuts.on_gpu():
        return False
    if CUT not in launch_cuts.CUTS:
        launch_cuts.register(CUT, "A", "M1 and M2: a prompt's packed products in tiles of 64 rows that never wait", None, replay_markers=(_NAME,))
        _LIBRARY = mx.quantized_matmul
        mx.quantized_matmul = _quantized_matmul
    return True


def prove_at_load(model) -> None:
    """Prove and time what this model's packed products need, so that the first prompt does not wait for it."""

    if CUT not in launch_cuts.CUTS or not launch_cuts.requested(CUT):
        return
    classes = set()
    for _name, layer in model.named_modules():
        w, scales, bits = (getattr(layer, name, None) for name in ("weight", "scales", "bits"))
        if isinstance(w, mx.array) and w.ndim == 2 and isinstance(scales, mx.array) and isinstance(bits, int) and getattr(layer, "mode", "affine") == "affine":
            classes.add((bits, int(layer.group_size), scales.dtype))
    for bits, group, dtype in classes:
        if bits in _BITS and group in _GROUPS and dtype in _DTYPES and proven(bits, group, dtype):
            timed(bits, group, dtype)


def report() -> dict[str, Any]:
    """What is served here, for the request rows.  Empty from M3 on."""

    if CUT not in launch_cuts.CUTS:
        return {}
    return {
        "products": _SERVED["products"],
        "proven": sum(why is None for why in _PROVEN.values()),
        "refused": [why for why in _PROVEN.values() if why],
        "library_and_ours_ms": {f"{bits}-bit g{group}": [round(ms, 2) for ms in both] for (bits, group, _), both in _TIMED.items()},
    }
