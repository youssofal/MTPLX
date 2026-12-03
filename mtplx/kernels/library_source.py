"""Kernel text of the installed MLX, read when a launch of ours is built.

A launch of ours that stands in for several of the library's must give the
library's bits.  The products and reductions inside it are therefore the
library's own: this module reads their text from the headers MLX installs
beside itself and hands it to ``mx.fast.metal_kernel``, which compiles it on
this Mac together with the rest of the launch.

Nothing of that text lives in this tree.  A new MLX brings its own arithmetic
with it, and a header these readers do not recognise makes the caller keep the
library's own launches (each reader returns the reason instead of the text).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import mlx.core as mx

_KERNELS = "include/mlx/backend/metal/kernels"


def _header(name: str) -> str:
    return (Path(mx.__file__).resolve().parent / _KERNELS / name).read_text()


class Products(NamedTuple):
    """The quantized matrix-vector templates and the helpers they call."""

    text: str
    #: The product that streams several input rows over one decode of the weights.
    wide: bool


@lru_cache(maxsize=1)
def products() -> tuple[Optional[Products], Optional[str]]:
    """``(templates, None)``, or ``(None, why)`` when the header cannot be used.

    The slice runs from the header's first constant to the last mat-vec
    template: ``qmv_fast_impl`` (one input row, whole blocks), ``qmv_impl``
    (one input row, any size), ``qmv_wide_impl`` (several rows) and what they
    call.  It holds no entry point, so it can sit in front of a kernel of ours.
    """

    try:
        text = _header("quantized.h")
        define = text.index("#define MLX_MTL_CONST")
        macro = text[define : text.index("\n", define) + 1]
        start = text.index("MLX_MTL_CONST int SIMD_SIZE")
        stop = text.rindex("template <", 0, text.index("METAL_FUNC void qvm_impl("))
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX has no readable quantized products ({type(exc).__name__}: {exc})"
    body = macro + text[start:stop]
    for needle in ("METAL_FUNC void qmv_fast_impl(", "METAL_FUNC void qmv_impl(", "const constant int& in_vec_size"):
        if needle not in body:
            return None, f"the installed quantized header has no {needle!r}"
    if "#include" in body or "function_constant" in body or "[[kernel]]" in body or "\\" in macro:
        return None, "the installed quantized product templates are not self-contained"
    return Products(body, "METAL_FUNC void qmv_wide_impl(" in body), None


class SoftmaxRow(NamedTuple):
    """The library's softmax of one row: a whole threadgroup reduces it."""

    #: Functions the body calls, to sit in front of the kernel.
    helpers: str
    #: The statements of the entry point.  They read ``in``, ``out``,
    #: ``axis_size``, ``gid``, ``_lid``, ``simd_lane_id``, ``simd_group_id`` and
    #: the types ``T`` and ``AccT``, and the constant ``N_READS``.
    body: str
    #: Elements a thread owns: the threadgroup is ``ceil(axis / reads)`` wide.
    reads: int


_SOFTMAX_NAMES = (
    "const device T* in",
    "device T* out",
    "axis_size",
    "uint gid",
    "uint _lid",
    "uint simd_lane_id",
    "uint simd_group_id",
)


@lru_cache(maxsize=1)
def softmax_row() -> tuple[Optional[SoftmaxRow], Optional[str]]:
    """``(softmax, None)``, or ``(None, why)`` when the header cannot be used."""

    try:
        text = _header("softmax.h")
        entry = text.index("[[kernel]] void softmax_single_row(")
        template = text.rindex("template <", 0, entry)
        opening = text.index("{", text.index(")", entry))
        closing = _closing_brace(text, opening)
        reads = re.search(r"\bSOFTMAX_N_READS\s*=\s*(\d+)\s*;", _header("defines.h"))
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX has no readable softmax ({type(exc).__name__}: {exc})"
    signature = text[template:opening]
    helpers = text[text.index("template <") : template] if text.index("template <") < template else ""
    body = text[opening + 1 : closing]
    if reads is None or "N_READS = SOFTMAX_N_READS" not in signature or "typename AccT" not in signature:
        return None, "the installed softmax takes other template arguments"
    for name in _SOFTMAX_NAMES:
        if name not in signature:
            return None, f"the installed softmax has no argument {name!r}"
    if re.search(r"\breturn\b", body) or "#include" in helpers + body or "[[kernel]]" in helpers:
        return None, "the installed softmax body cannot be continued by a caller"
    return SoftmaxRow(helpers, body, int(reads.group(1))), None


def _closing_brace(text: str, opening: int) -> int:
    depth = 0
    for at in range(opening, len(text)):
        if text[at] == "{":
            depth += 1
        elif text[at] == "}":
            depth -= 1
            if depth == 0:
                return at
    raise ValueError("unbalanced braces")


__all__ = ["Products", "SoftmaxRow", "products", "softmax_row"]
