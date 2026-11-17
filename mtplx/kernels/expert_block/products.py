"""The library's quantized products, called inside a launch of ours.

MLX runs a quantized matrix-vector product through one of three templates,
chosen by shape:

* ``fast``: one input row, whole blocks of inputs, eight output rows a
  threadgroup;
* ``plain``: one input row, any size (the guarded form with a remainder pass);
* ``wide``: several input rows streamed over one decode of the weights.

The three sum in different orders, so a launch of ours that stands in for a
library product has to call the same one.  Which one the library picks is not
written down anywhere a caller can read, so it is found by trial: a kernel
keeps, next to its fused result, the raw rows of every product it runs, its
proof compares them with the library's own launch on the same operands, and
``settle`` moves a product whose rows differ to the next form.  The forms a
shape settled on are remembered for the process.

Every form here owns eight output rows a threadgroup of 64 threads, four a
simdgroup, which is the layout all four kernels of this package are built on.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Optional

import mlx.core as mx

from mtplx.kernels import library_source
from mtplx.kernels.expert_block.geometry import Product

FAST, PLAIN, WIDE = "fast", "plain", "wide"

#: Threads of a threadgroup: the two simdgroups every mat-vec template is written for.
THREADS = 64
#: Output rows a threadgroup owns; a simdgroup's first lane stores four of them.
BLOCK = 8
#: Lanes that share one output row in the wide form (32 / 8 = four rows a simdgroup).
WIDE_LANES = 8

_TEMPLATE = {FAST: "qmv_fast_impl", PLAIN: "qmv_impl"}
#: Inputs one pass of the ``fast`` form's loop consumes, by bit width.
_FAST_BLOCK = {2: 512, 3: 512, 4: 512, 5: 512, 6: 256, 8: 256}

#: (product, several input rows) -> the form that gave the library's bits.
_SETTLED: dict[tuple[Product, bool], str] = {}


def blocks(outputs: int) -> int:
    """Threadgroups that cover ``outputs`` rows."""

    return -(-int(outputs) // BLOCK)


def candidates(product: Product, rows: int) -> tuple[str, ...]:
    """The forms to try for ``product`` at ``rows`` input rows, likeliest first."""

    templates, _why = library_source.products()
    one = [PLAIN]
    if product.inputs % _FAST_BLOCK[product.packing.bits] == 0 and product.inputs % 512 == 0 and product.outputs % BLOCK == 0:
        one.insert(0, FAST)
    forms = list(one)
    if rows > 1 and templates is not None and templates.wide and product.packing.group % 8 == 0:
        forms.insert(0, WIDE)
    known = _SETTLED.get((product, rows > 1))
    if known in forms:
        forms.remove(known)
        forms.insert(0, known)
    return tuple(forms)


def settle(
    products_: dict[str, tuple[Product, int]],
    attempt: Callable[[dict[str, str]], list[str]],
) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """One form per named product such that every raw row equals the library's.

    ``products_`` maps a name to the product and the number of input rows the
    library gives it in one launch (one for a gathered product, whatever the
    width).  ``attempt(forms)`` builds and runs the launch with these forms
    and returns the names of the products whose raw rows differ from the
    library's own launch.  Returns ``(forms, None)`` or ``(None, why)``.
    """

    options = {name: candidates(product, rows) for name, (product, rows) in products_.items()}
    forms = {name: choice[0] for name, choice in options.items()}
    while True:
        try:
            wrong = attempt(dict(forms))
        except Exception as exc:  # noqa: BLE001 - a kernel that does not build here keeps the library's launches
            return None, f"{type(exc).__name__}: {exc}"
        if not wrong:
            for name, form in forms.items():
                product, rows = products_[name]
                _SETTLED[(product, rows > 1)] = form
            return forms, None
        for name in wrong:
            later = options[name][options[name].index(forms[name]) + 1 :]
            if not later:
                return None, f"no library form gives the bits of {name}"
            forms[name] = later[0]


def header(constants: dict[str, int], sized: dict[str, Product]) -> str:
    """The library's templates, then this kernel's sizes as program constants.

    The templates take their sizes by reference to a constant, so each
    product's two sizes are named ``EB_<TAG>_IN`` and ``EB_<TAG>_OUT``.
    """

    templates, why = library_source.products()
    if templates is None:
        raise RuntimeError(why)
    lines = [templates.text, "constant int EB_UNBOUNDED = 1 << 30;"]
    for tag, product in sized.items():
        lines.append(f"constant int EB_{tag}_IN = {product.inputs};")
        lines.append(f"constant int EB_{tag}_OUT = {product.outputs};")
    lines.extend(f"constant int EB_{name} = {int(value)};" for name, value in constants.items())
    return "\n".join(lines) + "\n"


def call(
    form: str,
    product: Product,
    tag: str,
    pack: tuple[str, str, str],
    x: str,
    y: str,
    block: str,
    *,
    vector: str = "0u",
    vecs: int = 1,
    bound: str = "EB_UNBOUNDED",
) -> str:
    """The statement that runs ``product`` for one threadgroup.

    ``pack`` names the weights, scales and biases (already moved to the
    expert, for a routed product); ``x`` and ``y`` are the first input row and
    the first output row; ``block`` is which eight output rows this
    threadgroup owns and ``vector`` which input row (the wide form streams
    ``vecs`` of them from there and never past ``bound``).  Reads ``sg`` and
    ``lane``, the thread's simdgroup and its lane in it.
    """

    group, bits = product.packing.group, product.packing.bits
    weights, scales, biases = pack
    operands = f"{weights}, {scales}, {biases}, {x}, {y}, EB_{tag}_IN, EB_{tag}_OUT"
    where = f"uint3({vector}, {block}, 0u), sg, lane"
    if form == WIDE:
        return f"qmv_wide_impl<T, {group}, {bits}, {int(vecs)}, {WIDE_LANES}>({operands}, {bound}, {where});"
    return f"{_TEMPLATE[form]}<T, {group}, {bits}>({operands}, {where});"


def every_row(
    form: str, product: Product, tag: str, pack: tuple[str, str, str], x: str, y: str, block: str, rows: int
) -> str:
    """``product`` for all ``rows`` input rows inside one threadgroup."""

    if form == WIDE:
        return call(form, product, tag, pack, x, y, block, vecs=rows, bound="EB_ROWS")
    one = call(form, product, tag, pack, x, y, block, vector="v")
    return f"for (uint v = 0; v < {int(rows)}u; ++v) {{ {one} }}"


def named(kind: str, *text: str) -> str:
    """A kernel name that is unique to its source (MLX caches a build by name)."""

    digest = hashlib.sha1("\0".join(text).encode()).hexdigest()[:12]
    return f"mtplx_expert_block_{kind}_{digest}"


def same(a: mx.array, b: mx.array) -> bool:
    """Same shape, same type, same bytes."""

    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    if a.size == 0:
        return True
    unsigned = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.dtype.size]
    return bool(mx.all(a.view(unsigned) == b.view(unsigned)).item())


__all__ = [
    "BLOCK",
    "FAST",
    "PLAIN",
    "THREADS",
    "WIDE",
    "blocks",
    "call",
    "candidates",
    "every_row",
    "header",
    "named",
    "same",
    "settle",
]
