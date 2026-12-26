# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Several rows over one read of the weights, on M1 and M2.

A draft check multiplies several rows by the same packed matrix: two to eight,
nine or thirteen while it copies, sixteen for four agents at once.  From GPU
generation 15 (M3) on, the library streams the rows over one decode of the
weights.  On generations 13 and 14 it does not: it runs one product per row, and
every row reads and decodes the whole matrix again.  A four-row check of a 35B
then moves about four times the dense weights of one token.

Here the rows share one walk over the weights.  Each row keeps the one-row
product's own arithmetic, lane for lane and in the same order of sums, so
every bit equals what the library gives on these GPUs today (and what plain
one-token decode gives).  ``proven`` checks that on the running GPU before the
first use; a class of product that does not match stays with the library, with a
warning, and ``/health`` and every request row name it.

The kernel is written for these chips.  A code becomes a half by placing it
under the exponent of 1024, two codes per integer step, because an M1 runs an
integer-to-float conversion at a quarter of the rate of an add; inputs stay in
16-bit registers; four output rows share each load of the inputs.

Two callers:

* ``install`` puts it behind ``mx.quantized_matmul`` for the widths the library
  would run row by row, so every model family and the block drafter get it;
* ``walk`` and ``HEADER`` give the same walk to a launch that fuses several
  products (``expert_block/products.py``).

Every Mac from M3 on is untouched: ``library_repeats_reads`` is false there and
nothing is installed.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache, partial
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.attention_context import current_attention_phase
from mtplx.kernels import launch_cuts

log = logging.getLogger(__name__)

SWITCH = "MTPLX_OLDER_GPU_KERNELS"
#: Its name among the launch cuts.  ``install`` registers it, so a Mac from M3 on never lists it.
CUT = "one_read_rows"
_NAME = "mtplx_one_read_rows_"
#: Rows that share one walk.  More rows run as walks of this many.
CHUNK = 4
#: The widest draft check served.  Many products leave the library's row by row loop before that (``_library_rows``).
MAX_ROWS = 16
#: Output rows a 64-thread group owns, four per simdgroup, as in the library's one-row product.
_BLOCK = 8
_THREADS = 64
_BITS = (4, 8)
_GROUPS = (32, 64, 128)
_DTYPES = (mx.float16, mx.bfloat16)

HEADER = r"""
namespace mtplx_one_read {

// 1024 + code, exactly, for a code below 1024: two codes per step, no conversion.
inline half2 pair(uint two) { return as_type<half2>(two | 0x64006400u) - half2(1024.0h); }

template <int BITS>
inline void decode(uint word, thread half* c) {
    if constexpr (BITS == 4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const half2 p = pair((word >> (4 * s)) & 0x000F000Fu);
            c[s] = p.x;
            c[s + 4] = p.y;
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const half2 p = pair((word >> (8 * s)) & 0x00FF00FFu);
            c[s] = p.x;
            c[s + 2] = p.y;
        }
    }
}

// One simdgroup's four output rows of x[ROWS, K] @ W[N, K].T.
template <typename T, int K, int N, int BITS, int G, int VPT, int ROWS,
          typename WP, typename SP, typename XP>
inline void product(WP w, SP scales, SP biases, XP x, device T* y, uint block, uint sg, uint lane) {
    constexpr int OUT = 4;
    constexpr int SPAN = 32 / BITS;
    constexpr int WORDS = VPT / SPAN;
    constexpr int STEP = VPT * 32;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    const int first = int(block) * 8 + int(sg) * OUT;
    const int at = int(lane) * VPT;

    int row[OUT];
    float acc[OUT][ROWS];
    #pragma unroll
    for (int o = 0; o < OUT; ++o) {
        row[o] = (N % 8 == 0) ? first + o : min(first + o, N - 1);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[o][r] = 0.0f;
    }

    for (int k = 0; k < K; k += STEP) {
        const int col = k + at;
        float dot[OUT][ROWS];
        float tot[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            tot[r] = 0.0f;
            #pragma unroll
            for (int o = 0; o < OUT; ++o) dot[o][r] = 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < WORDS; ++h) {
            vec<T, 4> v[ROWS][SPAN / 4];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                #pragma unroll
                for (int q = 0; q < SPAN / 4; ++q) {
                    auto from = x + size_t(r) * K + col + h * SPAN + 4 * q;
                    const vec<T, 4> u = vec<T, 4>(from[0], from[1], from[2], from[3]);
                    v[r][q] = u;
                    if constexpr (BITS == 4) {
                        tot[r] += u[0] + u[1] + u[2] + u[3];
                    } else {
                        tot[r] = (((tot[r] + float(u[0])) + float(u[1])) + float(u[2])) + float(u[3]);
                    }
                }
            }
            #pragma unroll
            for (int o = 0; o < OUT; ++o) {
                half c[SPAN];
                decode<BITS>(w[size_t(row[o]) * WPR + col * BITS / 32 + h], c);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    #pragma unroll
                    for (int q = 0; q < SPAN / 4; ++q) {
                        const thread half* d = c + 4 * q;
                        const vec<T, 4> u = v[r][q];
                        if constexpr (BITS == 4) {
                            dot[o][r] += float(u[0]) * float(d[0]) + float(u[1]) * float(d[1])
                                + float(u[2]) * float(d[2]) + float(u[3]) * float(d[3]);
                        } else {
                            dot[o][r] += float(u[0]) * float(d[0]);
                            dot[o][r] += float(u[1]) * float(d[1]);
                            dot[o][r] += float(u[2]) * float(d[2]);
                            dot[o][r] += float(u[3]) * float(d[3]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int o = 0; o < OUT; ++o) {
            const float s = scales[size_t(row[o]) * GPR + col / G];
            const float b = biases[size_t(row[o]) * GPR + col / G];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[o][r] += s * dot[o][r] + tot[r] * b;
        }
    }

    #pragma unroll
    for (int o = 0; o < OUT; ++o) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float whole = simd_sum(acc[o][r]);
            if (lane == 0 && first + o < N) y[size_t(r) * N + first + o] = static_cast<T>(whole);
        }
    }
}

}  // namespace mtplx_one_read
"""


def _generation() -> int | None:
    found = re.search(r"(\d{2})[a-z]$", nax_detect.gpu_architecture() or "")
    return int(found.group(1)) if found else None


@lru_cache(maxsize=1)
def library_repeats_reads() -> bool:
    """True on GPU generations 13 and 14 (M1, M2), where the library decodes the weights once per row.

    ``MLX_METAL_GPU_ARCH=applegpu_g13s`` rehearses it on a newer Mac, the library's own choice included.
    ``SWITCH=0`` turns this and ``hc_read_older_gpus`` off, so an owner of such a Mac can time both ways with
    ``scripts/older_mac_check.py``.
    """

    return _generation() in (13, 14) and os.environ.get(SWITCH, "1").strip() != "0"


def _library_rows(k: int, n: int) -> int:
    """The first row count at which the library leaves its row by row product for a matrix kernel here."""

    dual = (nax_detect.gpu_architecture() or "").endswith("d")
    if k <= 2048 and n <= 2048:
        return 32 if dual else 14
    if k <= 4096 and n <= 4096:
        return 18 if dual else 10
    return 12 if dual else 6


def lanes(bits: int, k: int, n: int) -> int:
    """How many inputs a lane of the library's one-row product takes per step for this shape (0: another kernel)."""

    if bits not in _BITS or k <= 128:  # 64 and 128 inputs take a third library kernel
        return 0
    word = 32 // bits
    lane = 2 * word if n % _BLOCK == 0 and k % (word * 64) == 0 else word
    return lane if k % (lane * 32) == 0 else 0


def walk(
    bits: int, group: int, k: int, n: int, lane: int, pack: tuple[str, str, str], x: str, y: str, block: str, rows: int
) -> str:
    """The Metal statement that writes one threadgroup's eight output values of every row."""

    out = []
    for start in range(0, rows, CHUNK):
        take = min(CHUNK, rows - start)
        out.append(
            f"mtplx_one_read::product<T, {k}, {n}, {bits}, {group}, {lane}, {take}>("
            f"{', '.join(pack)}, {x} + {start * k}, {y} + {start * n}, {block}, sg, lane);"
        )
    return "{ " + " ".join(out) + " }"


@lru_cache(maxsize=None)
def _kernel(bits: int, group: int, k: int, n: int, lane: int, rows: int):
    return mx.fast.metal_kernel(
        name=f"{_NAME}b{bits}g{group}_{k}x{n}_l{lane}_r{rows}",
        input_names=["x", "w", "s", "b"],
        output_names=["y"],
        header=HEADER,
        source=(
            "const uint sg = simdgroup_index_in_threadgroup;\n"
            "const uint lane = thread_index_in_simdgroup;\n"
            "const uint block = threadgroup_position_in_grid.x;\n"
            + walk(bits, group, k, n, lane, ("w", "s", "b"), "x", "y", "block", rows)
        ),
    )


def product(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group: int) -> mx.array:
    """``x @ W.T`` for a contiguous ``x[rows, k]`` and a shape ``lanes`` accepts."""

    rows, k, n = int(x.shape[0]), int(x.shape[1]), int(w.shape[0])
    return _kernel(bits, group, k, n, lanes(bits, k, n), rows)(
        inputs=[x, w, scales, biases],
        template=[("T", x.dtype)],
        grid=(-(-n // _BLOCK) * _THREADS, 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x.dtype],
    )[0]


# ------------------------------------------------------------------ the check on this GPU

_LIBRARY = mx.quantized_matmul
#: Class of product -> None when its bits are the library's here, else why the library serves it.
_PROVEN: dict[tuple, str | None] = {}
_SERVED = {"products": 0}


def _differs(bits: int, group: int, fast: bool, dtype: mx.Dtype) -> str | None:
    """None when random rows and sharp rows (which show another order of sums) give the library's one-row bits."""

    from mtplx.kernels.expert_block import products  # it builds on this module
    from mtplx.kernels.expert_block.geometry import Packing, Product

    k, n, rows = 1024, 64 if fast else 60, CHUNK + 1
    keys = mx.random.split(mx.random.key(97 * bits + group), 4)
    w = mx.random.randint(0, 2**32 - 1, (n, k * bits // 32), dtype=mx.uint32, key=keys[0])
    s = (mx.random.normal((n, k // group), key=keys[1]) * 0.01).astype(dtype)
    b = (mx.random.normal((n, k // group), key=keys[2]) * 0.1).astype(dtype)
    random = mx.random.normal((rows, k), key=keys[3]).astype(dtype)
    sharp = products.sharp_rows((w, s, b), Product(k, n, Packing(group, bits)), dtype, rows, 97 * bits + group)
    for kind, x in (("random", random), ("sharp", sharp)):
        if x is None:
            return "no sharp row could be made"
        x = mx.contiguous(x)
        one = [_LIBRARY(x[r : r + 1], w, s, b, transpose=True, group_size=group, bits=bits) for r in range(rows)]
        if not launch_cuts.bits_equal(product(x, w, s, b, bits=bits, group=group), mx.concatenate(one)):
            return f"{kind} rows give other bits than the library"
    return None


def race(multiply, bits: int, group: int, dtype: mx.Dtype, rows: int):
    """``multiply(x, w, scales, biases)`` beside the library, on dense matrices of the 35B's sizes. Each has its own
    memory, more in all than a cache holds, as the layers of a model have."""

    from mtplx.kernels.first_use import gpu_minima

    sizes, packs = ((4096, 2048), (2048, 4096)), []
    for at in range(64 // bits):
        k, n = sizes[at % 2]
        keys = mx.random.split(mx.random.key(at), 3)
        w = mx.random.randint(0, 2**31 - 1, (n, k * bits // 32), dtype=mx.uint32, key=keys[0])
        packs.append((w, *((mx.random.normal((n, k // group), key=key) * 0.01).astype(dtype) for key in keys[1:])))
    x = [mx.random.normal((rows, k), key=mx.random.key(k)).astype(dtype) for k, _ in sizes]
    library = partial(_LIBRARY, transpose=True, group_size=group, bits=bits)

    def arm(multiply):
        return lambda *x: [multiply(x[at % 2], *pack) for at, pack in enumerate(packs)]

    return gpu_minima(arm(library), arm(multiply), x, pinned=[array for pack in packs for array in pack])


def settle(model: Any, proofs: Any) -> None:
    """Leave the library the products of a pack that this Mac has timed as slower here (``ProofCache.unless_slower``)."""

    if CUT not in launch_cuts.CUTS or proofs is None:
        return
    for _name, module in model.named_modules():
        bits, group, scales = (getattr(module, name, None) for name in ("bits", "group_size", "scales"))
        key = (bits, group, True, getattr(scales, "dtype", None))
        if bits not in _BITS or group not in _GROUPS or key[-1] not in _DTYPES or getattr(module, "mode", "affine") != "affine":
            continue
        if _PROVEN.get(key) is None and not proofs.unless_slower(
            CUT, [bits, group, str(key[-1])], lambda _, bits=bits, group=group, dtype=key[-1]: race(
                partial(product, bits=bits, group=group), bits, group, dtype, CHUNK)
        ):
            _PROVEN[key] = f"{bits}-bit g{group} {str(key[-1]).rpartition('.')[2]}: slower than the library on this Mac"
            launch_cuts.model_verdict(CUT, _PROVEN[key])


def proven(bits: int, group: int, fast: bool, dtype: mx.Dtype) -> bool:
    """The library's one-row bits on this GPU, checked once per class of product (its own small arrays, no model)."""

    key = (bits, group, fast, dtype)
    if key not in _PROVEN:
        try:
            why = _differs(*key)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves the library serving
            why = f"{type(exc).__name__}: {exc}"
        _PROVEN[key] = why and f"{bits}-bit g{group} {str(dtype).rpartition('.')[2]}{'' if fast else ', uneven size'}: {why}"
        launch_cuts.model_verdict(CUT, _PROVEN[key])
        if why:
            log.warning("[one-read-rows] refused, so a check reads these weights once per row: %s", _PROVEN[key])
    return _PROVEN[key] is None


def serves(bits: int, group: int, k: int, n: int, dtype: mx.Dtype) -> bool:
    """True when several rows of this product should share one read here."""

    lane = lanes(bits, k, n)
    if not lane or group not in _GROUPS or k % group or dtype not in _DTYPES or not launch_cuts.requested(CUT):
        return False
    return proven(bits, group, lane == 64 // bits, dtype)


# ------------------------------------------------------------------ behind mx.quantized_matmul


def _quantized_matmul(x, w, scales, biases=None, transpose=True, group_size=None, bits=None, mode="affine", **stream):
    if (
        transpose and mode == "affine" and biases is not None and stream.get("stream") is None
        and x.ndim > 1 and w.ndim == 2 and x.dtype == scales.dtype == biases.dtype
    ):
        k, n = int(x.shape[-1]), int(w.shape[0])
        rows, bits_, group = x.size // k, int(bits or 4), int(group_size or 64)
        # A prompt's last few rows stay with the library: their count varies, and each count would build kernels.
        if (
            1 < rows <= min(MAX_ROWS, _library_rows(k, n) - 1)
            and serves(bits_, group, k, n, x.dtype) and current_attention_phase() != "prefill"
        ):
            _SERVED["products"] += 1
            flat = mx.contiguous(x.reshape(rows, k))
            return product(flat, w, scales, biases, bits=bits_, group=group).reshape(*x.shape[:-1], n)
    return _LIBRARY(x, w, scales, biases, transpose=transpose, group_size=group_size, bits=bits, mode=mode, **stream)


def install() -> bool:
    """Serve the library's few-row products from one read of the weights. Does nothing from M3 on."""

    global _LIBRARY
    if not library_repeats_reads():
        return False
    if CUT not in launch_cuts.CUTS:
        launch_cuts.register(
            CUT, "A", "M1 and M2: a check of several rows reads the weights once, not once per row", None, replay_markers=(_NAME,)
        )
        _LIBRARY = mx.quantized_matmul
        mx.quantized_matmul = _quantized_matmul
    return True


def report() -> dict[str, Any]:
    """What is served here, for the request rows. Empty from M3 on, where nothing is installed."""

    if CUT not in launch_cuts.CUTS:
        return {}
    return {
        "products": _SERVED["products"],
        "proven": sum(why is None for why in _PROVEN.values()),
        "refused": [why for why in _PROVEN.values() if why],
    }
