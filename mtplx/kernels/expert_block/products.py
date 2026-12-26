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

The trial needs operands on which a wrong form shows.  On random rows it
mostly does not: two orders of the same sum differ in the last bits of a
float, which the element type rounds away.  So every proof also runs each
product on sharp rows (``sharp``), built from the pack's own codes so that a
different order of the sum changes bits the element type keeps.

Every form here owns eight output rows a threadgroup of 64 threads, four a
simdgroup, which is the layout all four kernels of this package are built on.
"""

from __future__ import annotations

import hashlib
import random
from typing import Callable, Optional

import mlx.core as mx

from mtplx.kernels import library_source, one_read_rows
from mtplx.kernels.first_use import Incomplete, Mismatch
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
#: Element type -> (log2 of the largest value of a cancelling pair in a sharp row, the size of the row's other
#: values).  The pairs' values span a factor of eight below the largest.  The ratio of the two is what makes a
#: row sharp: a float's last bit at the size of a large term has to be several of the element type's last bits
#: at the size of the product (2^22 for both types here); the large value has to fit the type with room for
#: a product's row built from it.
_SHARP = {mx.bfloat16: (18, 2.0**-4), mx.float16: (10, 2.0**-12)}


def blocks(outputs: int) -> int:
    """Threadgroups that cover ``outputs`` rows."""

    return -(-int(outputs) // BLOCK)


def candidates(product: Product, rows: int) -> tuple[str, ...]:
    """The forms to try for ``product`` at ``rows`` input rows, likeliest first."""

    templates, _why = library_source.products()
    one = [PLAIN]
    # The fast form reads whole blocks of this bit width (256 inputs at 6 and 8 bits, 512 below).  Which of the
    # two one-vector forms the library takes for a size is not assumed: both are tried and the proof decides.
    if product.inputs % _FAST_BLOCK[product.packing.bits] == 0 and product.outputs % BLOCK == 0:
        one.insert(0, FAST)
    forms = list(one)
    if templates is not None and templates.wide and product.packing.group % 8 == 0:
        if rows > 1 and not one_read_rows.library_repeats_reads():
            forms.insert(0, WIDE)  # several rows: the library streams them over one decode of the weights
        else:
            # One row (or several on an M1 or M2, which the library runs one by one): last.  Sharp rows showed a
            # one-row product that is neither one-vector form (an 8-bit router of 1,280 inputs in groups of 32).
            forms.append(WIDE)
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
        except Exception as exc:  # keep the direct caller's refusal and retry after this load
            return None, Incomplete(f"{type(exc).__name__}: {exc}")
        if not wrong:
            for name, form in forms.items():
                product, rows = products_[name]
                _SETTLED[(product, rows > 1)] = form
            return forms, None
        for name in wrong:
            later = options[name][options[name].index(forms[name]) + 1 :]
            if not later:
                return None, Mismatch(f"no library form gives the bits of {name}")
            forms[name] = later[0]


def codes(pack: tuple[mx.array, mx.array, mx.array], product: Product, row: int, expert: Optional[int] = None) -> list[int]:
    """The quantized codes of one output row of a pack (one expert's, for a routed pack), read on the host."""

    weight, scales, _biases = pack
    words = weight[row] if expert is None else weight[expert, row]
    one = mx.ones((1, product.inputs // product.packing.group), dtype=scales.dtype)
    values = mx.dequantize(
        words.reshape(1, -1), one, mx.zeros_like(one), group_size=product.packing.group, bits=product.packing.bits
    )
    return [int(round(value)) for value in values.astype(mx.float32).reshape(-1).tolist()]


def sharp(row_codes: list[int], group: int, dtype: mx.Dtype, seed: int) -> Optional[mx.array]:
    """An input row on which forms of a product that sum in different orders give different results.

    Random operands do not tell such forms apart reliably: their sums differ
    in the last bits of a float and the element type rounds those away (the
    one-vector fast and guarded forms gave the same bfloat16 rows on every
    random operand tried, and a product of one output row has one value to
    differ in).  This row does.  Inputs of one group that carry the same code
    have exactly the same weight, so a pair of them set to ``+a`` and ``-a``
    adds nothing to the exact product.  In floating point each of the two
    terms is large (``a`` is 2^15 to 2^18 for bfloat16), and until the two meet in a sum
    they decide where every small term added to them is rounded.  Forms that
    bring them together at different points round differently, in bits the
    element type keeps.

    None when no group of the row holds two equal codes.
    """

    rng = random.Random(seed)
    pairs = []
    for start in range(0, len(row_codes), group):
        seen: dict[int, int] = {}
        for at in range(start, min(start + group, len(row_codes))):
            first = seen.pop(row_codes[at], None)
            if first is None:
                seen[row_codes[at]] = at
            else:
                pairs.append((first, at))
    if not pairs:
        return None
    rng.shuffle(pairs)
    largest, small = _SHARP[dtype]
    values = [rng.gauss(0.0, 1.0) * small for _ in row_codes]
    for n, (first, second) in enumerate(pairs[: max(1, len(row_codes) // 8)]):
        size = float(2 ** (largest - n % 4)) * (1.0 if rng.random() < 0.5 else -1.0)
        values[first], values[second] = size, -size
    return mx.array(values, dtype=mx.float32).astype(dtype)


def sharp_rows(
    pack: tuple[mx.array, mx.array, mx.array],
    product: Product,
    dtype: mx.Dtype,
    rows: int,
    seed: int,
    experts: Optional[list[int]] = None,
) -> Optional[mx.array]:
    """``rows`` sharp input rows ``[rows, inputs]`` for ``product``.

    Row ``v`` is sharp for one output row of the pack (a different one each
    row and each seed), of expert ``experts[v]`` for a routed pack.  None when
    a row cannot be made.
    """

    out = []
    for v in range(rows):
        target = (seed + v) % product.outputs
        expert = None if experts is None else int(experts[v])
        row = sharp(codes(pack, product, target, expert), product.packing.group, dtype, seed * 131 + v)
        if row is None:
            return None
        out.append(row)
    return mx.stack(out)


def sharp_cases(rows: int) -> int:
    """How many sharp cases a proof at ``rows`` rows runs for each product: four sharp rows or more in all."""

    return max(1, -(-4 // int(rows)))


def header(constants: dict[str, int], sized: dict[str, Product]) -> str:
    """The library's templates, then this kernel's sizes as program constants.

    The templates take their sizes by reference to a constant, so each
    product's two sizes are named ``EB_<TAG>_IN`` and ``EB_<TAG>_OUT``.
    """

    templates, why = library_source.products()
    if templates is None:
        raise RuntimeError(why)
    lines = [templates.text, "constant int EB_UNBOUNDED = 1 << 30;"]
    if one_read_rows.library_repeats_reads():
        lines.append(one_read_rows.HEADER)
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
    if rows > 1 and one_read_rows.library_repeats_reads():
        shared = _one_read(form, product, pack, x, y, block, rows)
        if shared is not None:
            return shared
    one = call(form, product, tag, pack, x, y, block, vector="v")
    return f"for (uint v = 0; v < {int(rows)}u; ++v) {{ {one} }}"


def _one_read(form: str, product: Product, pack: tuple[str, str, str], x: str, y: str, block: str, rows: int):
    """M1 and M2: the same one-row arithmetic for every row, over one read of the weights (``one_read_rows``)."""

    bits, group = product.packing.bits, product.packing.group
    lane = one_read_rows.lanes(bits, product.inputs, product.outputs)
    if lane != (2 if form == FAST else 1) * one_read_rows.packed(bits) or not all(
        one_read_rows.serves(bits, group, product.inputs, product.outputs, dtype) for dtype in (mx.float16, mx.bfloat16)
    ):
        return None
    return one_read_rows.walk(bits, group, product.inputs, product.outputs, lane, pack, x, y, block, rows)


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
    "codes",
    "every_row",
    "header",
    "named",
    "same",
    "settle",
    "sharp",
    "sharp_cases",
    "sharp_rows",
]
