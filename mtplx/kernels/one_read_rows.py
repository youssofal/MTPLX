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
from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.attention_context import current_attention_phase
from mtplx.kernels import launch_cuts
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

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
_BITS = (4, 6, 8)
_GROUPS = (32, 64, 128)
_DTYPES = (mx.float16, mx.bfloat16)

HEADER = _METAL["HEADER"]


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


def packed(bits: int) -> int:
    """Codes the library unpacks together: a word of them, or the four 6-bit codes in three bytes."""

    return 4 if bits == 6 else 32 // bits


def lanes(bits: int, k: int, n: int) -> int:
    """How many inputs a lane of the library's one-row product takes per step for this shape (0: another kernel)."""

    if bits not in _BITS or k <= 128:  # 64 and 128 inputs take a third library kernel
        return 0
    word = packed(bits)
    lane = 2 * word if n % _BLOCK == 0 and k % (word * 64) == 0 else word
    if bits == 6 and lane == word:  # no pack of ours has 6 bits in such a shape
        return 0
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
    return proven(bits, group, lane == 2 * packed(bits), dtype)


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
