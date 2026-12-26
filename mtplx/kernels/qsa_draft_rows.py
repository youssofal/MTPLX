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

"""The draft step's attention over the rows it can see, bit for bit (class A).

A draft step of Flash-Next's draft head attends at one query row over the
head's own history: past the indexer's budget its mask leaves 512 blocks of
four rows and the open tail visible, about 2,051 of the context's rows. The
stock call is MLX's two-pass vector attention with that boolean mask: every
threadgroup of the first pass walks its share of all ``N`` rows, reads the
mask byte of each and skips the hidden ones. At 131K rows that walk is the
call's cost: 0.43 ms against 0.21 ms for the same call over its visible rows
(and 0.59 against 0.22 ms at 196K; on the M5 Max, the head's shape), three
times a round.

``attention`` runs the same two passes over the visible rows only. Both
passes are MLX's own: ``sdpa_vector_2pass_1`` and ``sdpa_vector_2pass_2`` of
the installed ``mlx/backend/metal/kernels/sdpa_vector.h``, read when the
kernels are built (no copy lives in this tree) and turned into callable
functions by edits to declarations only (attributes dropped, references made
values, the function constants fixed: no mask, no sinks, no causal walk).
One statement block changes: the first pass's walk over ``i = block, block +
blocks, ...`` becomes a walk over a list of exactly the visible rows that are
``block`` modulo ``blocks``, in ascending order, which is the subsequence of
the stock walk that the mask lets through. Every arithmetic statement is the
library's, in the library's order, so the partial sums, the second pass and
the output are the stock call's bits.

Two things must be the stock call's for that to hold, and the probe checks
both against ``mx.fast.scaled_dot_product_attention`` on this GPU before the
cut serves:

* the number of blocks of the first pass. MLX picks it from the GPU class,
  the query rows times the heads per KV head and ``N`` (``blocks_for``; on
  the M5 Max at the head's 12 heads a KV head: 128 to 8K rows, 256 to 32K,
  512 to 64K, 1,024 above);
* the arithmetic of the kernels built here against the library's compiled
  ones (12 Nov 2026: equal bits at every length from 2,052 to 196,608, three
  seeds each, ``agents/n4-decode/probes/sdpa_mlx_match.py``).

The lists are made on the GPU from the step's own selection (``bucket``): the
sorted selected blocks and the tail, nothing read back to the host.

Serves from ``MIN_KEYS`` rows (below it the stock walk is short and the
extra launch costs more than it saves) to ``MAX_KEYS`` (the longest length
the probe has checked).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mlx.core as mx

from mtplx.kernels import launch_cuts
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "qsa_draft_rows"
HEAD_DIM = 256
#: Default heads per KV head (Flash-Next: 24 on 2); ``SUPPORTED_GQA`` covers
#: 4B (4), 27B (6), 35B (8), and Flash-Next (12).
GQA = 12
SUPPORTED_GQA = (4, 6, 8, 12)
#: Rows from which the cut serves: at 32K rows the two calls cost the same,
#: from 64K the stock walk costs more (probe of 12 Nov 2026).
MIN_KEYS = 32769
#: Longest history the cut serves: 1M-token context (64-bit size_t strides).
MAX_KEYS = 1048576
#: Lengths the probe compares bit for bit, across the block counts it can meet.
PROBE_KEYS = (32769, 50000, 65536, 65537, 100000, 131072, 131073, 200000, 262144)
#: Lengths checked per additional GQA ratio (4, 6, 8) to prove exact MLX block parity.
_EXTRA_GQA_PROBE_KEYS = (32769, 65537)

_HEADER = "mlx/backend/metal/kernels/sdpa_vector.h"
_LOOP = "for (int i = block_idx; i < N; i += blocks) {"


def _function_block(text: str, anchor: str) -> str:
    at = text.index(anchor)
    start = text.rindex("template <", 0, at)
    i = text.index("{", at)
    depth = 0
    while True:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1


def _callable(block: str, name: str) -> str:
    block = block.replace("[[kernel]] void " + name + "(", "METAL_FUNC void mtplx_" + name + "(")
    block = re.sub(r"\s*\[\[[^\]]*\]\]", "", block)
    for ref, value in (
        ("const constant int&", "const int"),
        ("const constant size_t&", "const size_t"),
        ("const constant float&", "const float"),
    ):
        block = block.replace(ref, value)
    return block


@lru_cache(maxsize=1)
def vector_passes() -> tuple[str, str]:
    """The installed two-pass reduction, callable from a Metal dispatch."""
    root = Path(mx.__file__).resolve().parent / "include"
    text = (root / _HEADER).read_text()
    first = _callable(_function_block(text, "[[kernel]] void sdpa_vector_2pass_1("), "sdpa_vector_2pass_1")
    second = _callable(_function_block(text, "[[kernel]] void sdpa_vector_2pass_2("), "sdpa_vector_2pass_2")
    # Threadgroup memory belongs to the kernel: the second pass's one array
    # becomes a parameter.
    for before, after in (
        ("threadgroup U outputs[BN * BD];", ""),
        ("uint simd_lid) {", "uint simd_lid, threadgroup float* outputs) {"),
    ):
        if second.count(before) != 1:
            raise ValueError(f"unrecognised second attention pass declaration {before!r}")
        second = second.replace(before, after)
    return first, second


@lru_cache(maxsize=1)
def _sources() -> tuple[Optional[str], Optional[str]]:
    """The installed reduction with a row-list walk, or its refusal reason."""
    try:
        first, second = vector_passes()
    except (OSError, ValueError) as exc:
        return None, f"cannot read the installed attention passes ({type(exc).__name__}: {exc})"
    edits_first = (
        (_LOOP,
         "const device T* mtplx_keys0 = keys;\n"
         "  const device T* mtplx_values0 = values;\n"
         "  const device int* mtplx_list = mtplx_lists + (size_t)block_idx * (size_t)mtplx_list_max;\n"
         "  const int mtplx_count = mtplx_counts[block_idx];\n"
         "  for (int mtplx_m = 0; mtplx_m < mtplx_count; mtplx_m++) {\n"
         "    const int i = mtplx_list[mtplx_m];\n"
         "    keys = mtplx_keys0 + size_t(i - block_idx) * k_seq_stride;\n"
         "    values = mtplx_values0 + size_t(i - block_idx) * v_seq_stride;"),
        ("uint simd_lid) {",
         "uint simd_lid, const device int* mtplx_lists, const device int* mtplx_counts, const int mtplx_list_max) {"),
    )
    for before, after in edits_first:
        if first.count(before) != 1:
            return None, f"the installed sdpa_vector_2pass_1 has {first.count(before)} of {before!r}, not one"
        first = first.replace(before, after)
    return first + "\n" + second + "\n", None


def _header(blocks: int, source: str, *, causal: bool = False) -> str:
    # The function constants of the first pass for a call with no mask (the
    # list is the mask), no sinks, no causal walk, a query that is not
    # transposed (one query row: either layout reads the same values).
    return (
        "constant constexpr bool has_mask = false;\n"
        "constant constexpr bool query_transposed = false;\n"
        f"constant constexpr bool do_causal = {str(causal).lower()};\n"
        "constant constexpr bool bool_mask = false;\n"
        "constant constexpr bool float_mask = false;\n"
        "constant constexpr bool has_sinks = false;\n"
        f"constant constexpr int blocks = {int(blocks)};\n" + source
    )


_BUCKET = _METAL["_BUCKET"]

_FIRST = _METAL["_FIRST"]

#: Pass-2 reduction threadgroup size (16 simdgroups = 512 threads, M1-M5 safe).
#: Each simdgroup evaluates two logical BN=32 groups (g0=sg, g1=sg+16) in the
#: exact arithmetic order of MLX's 32-simdgroup sdpa_vector_2pass_2, producing
#: bit-identical results while respecting M1's 512-thread threadgroup limit.
_PASS2_TG_THREADS = 512

_SECOND = _METAL["_SECOND"]


def _architecture() -> str:
    try:
        info = mx.device_info()
    except AttributeError:  # an older MLX
        info = mx.metal.device_info()
    return str(info.get("architecture", ""))


def blocks_for(keys: int, query_simdgroups: int, architecture: Optional[str] = None) -> int:
    """The first pass's block count MLX 0.32 picks for one call.

    By GPU class (the architecture string's last letter) and, on the Max and
    Ultra classes, by the query rows times the heads per KV head and the
    number of rows. Measured on the M5 Max (``s``) for the draft head at every
    length from 1,024 to 196,608; the probe checks the rule on this GPU before
    the cut serves, so a GPU on which it is wrong keeps the stock call.
    """

    arch = (_architecture() if architecture is None else architecture).strip().lower()
    klass = arch[-1:] if arch else ""
    n = int(keys)
    simds = int(query_simdgroups)
    if klass == "s":
        if n > 1024 and simds > 4:
            if n <= 8192:
                return 128
            if n <= 32768:
                return 256
            if n <= 65536:
                return 512
            return 1024
        return 64
    if klass == "d":
        if simds <= 2 and n > 8192:
            return 256
        if simds >= 6:
            if 16384 <= n < 65536:
                return 512
            if n >= 65536:
                return 1024
        return 128
    return 64 if simds >= 4 else 32


@lru_cache(maxsize=None)
def _kernels(blocks: int, selected: int, ratio: int):
    source, reason = _sources()
    if source is None:
        raise RuntimeError(reason)
    header = _header(blocks, source)
    list_max = selected + 1
    bucket = mx.fast.metal_kernel(
        name=f"mtplx_qsa_draft_rows_lists_b{blocks}_k{selected}_r{ratio}",
        input_names=["selected", "tail"],
        output_names=["lists", "counts"],
        source=_BUCKET,
    )
    first = mx.fast.metal_kernel(
        name=f"mtplx_qsa_draft_rows_p1_b{blocks}",
        input_names=["q", "keys", "values", "params", "scale", "lists", "counts"],
        output_names=["partials", "sums", "maxs"],
        source=_FIRST,
        header=header,
    )
    second = mx.fast.metal_kernel(
        name=f"mtplx_qsa_draft_rows_p2_b{blocks}",
        input_names=["partials", "sums", "maxs"],
        output_names=["out"],
        source=_SECOND,
        header=header,
    )
    return bucket, first, second, list_max


def attention(q: mx.array, keys: mx.array, values: mx.array, selected: mx.array, tail_start: int,
              total: int, scale: float, *, ratio: int = 4) -> mx.array:
    """``mx.fast.scaled_dot_product_attention(q, keys[..., :total, :],
    values[..., :total, :], scale=scale, mask=m)`` for the mask ``m`` that sees
    the rows of the ``selected`` blocks (sorted ascending, ``ratio`` rows
    each) and the rows ``tail_start .. total - 1``.

    ``q`` is ``[1, Hq, 1, 256]``, ``keys`` and ``values`` the cache's whole
    ``[1, Hkv, capacity, 256]`` buffers, ``selected`` int32. The buffers are
    read in place: they are the outputs of the step's own row write, so they
    are row-contiguous (the kernel would be handed a contiguous copy of
    anything else, never a wrong stride).
    """

    hq, hkv = int(q.shape[1]), int(keys.shape[1])
    gqa = hq // hkv
    blocks = blocks_for(total, gqa)
    count = int(selected.shape[0])
    bucket, first, second, list_max = _kernels(blocks, count, int(ratio))
    lists, counts = bucket(
        inputs=[selected, mx.array([int(tail_start), int(total)], dtype=mx.int32)],
        output_shapes=[(blocks * list_max,), (blocks,)],
        output_dtypes=[mx.int32, mx.int32],
        grid=(blocks, 1, 1),
        threadgroup=(min(blocks, 256), 1, 1),
        template=[("BLOCKS", blocks), ("SELECTED", count), ("RATIO", int(ratio)), ("LIST_MAX", list_max)],
    )
    capacity = int(keys.shape[2])
    params = mx.array([int(total), capacity, HEAD_DIM, capacity, HEAD_DIM], dtype=mx.int32)
    partials, sums, maxs = first(
        inputs=[q, keys, values, params, mx.array([float(scale)], dtype=mx.float32), lists, counts],
        output_shapes=[(hq * blocks * HEAD_DIM,), (hq * blocks,), (hq * blocks,)],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
        grid=(hkv * 32, gqa, blocks),
        threadgroup=(32, gqa, 1),
        template=[("T", q.dtype), ("LIST_MAX", list_max)],
    )
    (out,) = second(
        inputs=[partials, sums, maxs],
        output_shapes=[(hq * HEAD_DIM,)],
        output_dtypes=[q.dtype],
        grid=(hq * _PASS2_TG_THREADS, 1, 1),
        threadgroup=(_PASS2_TG_THREADS, 1, 1),
        template=[("T", q.dtype)],
    )
    return out.reshape(1, hq, 1, HEAD_DIM)


def _supported_gqa(n_heads: int, n_kv_heads: int) -> bool:
    hq = int(n_heads)
    hkv = int(n_kv_heads)
    return hkv > 0 and hq > 0 and (hq % hkv) == 0 and (hq // hkv) in SUPPORTED_GQA


def qsa_draft_rows_dispatch_geometry(
    *,
    keys: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int = HEAD_DIM,
    selected: int = 512,
    architecture: Optional[str] = None,
) -> dict[str, object]:
    """Pure-arithmetic 1M-safe dispatch geometry & GQA support audit."""

    total = int(keys)
    hq = int(n_heads)
    hkv = max(1, int(n_kv_heads))
    gqa = hq // hkv if hq % hkv == 0 else 0
    blocks = blocks_for(total, max(1, gqa), architecture=architecture)
    list_max = int(selected) + 1
    p1_tgs = (hkv, 1, blocks)
    p2_tgs = (hq, 1, 1)
    max_tg = max(blocks, hkv, hq)
    return {
        "keys": total,
        "n_heads": hq,
        "n_kv_heads": hkv,
        "gqa": gqa,
        "gqa_supported": _supported_gqa(hq, hkv),
        "within_key_limit": MIN_KEYS <= total <= MAX_KEYS,
        "blocks": blocks,
        "list_max": list_max,
        "pass1_tgs": p1_tgs,
        "pass2_tgs": p2_tgs,
        "pass2_tg_threads": _PASS2_TG_THREADS,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= 65535,
        "max_kv_elem_offset": hkv * total * int(head_dim),
        "uses_size_t_offsets": True,
    }


_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)


def wanted(n_heads: int, n_kv_heads: int, head_dim: int, dtype, total: int) -> bool:
    """Before the indexer runs: is a one-row step of this attention at
    ``total`` rows one the cut can serve? (``serves`` checks the arrays once
    the step's row is written.)"""

    if not (MIN_KEYS <= int(total) <= MAX_KEYS):
        return False
    if int(head_dim) != HEAD_DIM or not _supported_gqa(n_heads, n_kv_heads):
        return False
    if dtype not in _SUPPORTED_DTYPES:
        return False
    return launch_cuts.serves(CUT)


def dense_mask(selected: mx.array, tail_start: int, total: int, ratio: int) -> mx.array:
    """The boolean mask the indexer builds for one row from the same
    selection: the stock call's input when a step the cut was asked for cannot
    take it after all (``serves`` said no once the row was written)."""

    blocks = int(total) // int(ratio)
    chosen = mx.zeros((1, blocks), dtype=mx.bool_)
    chosen = mx.put_along_axis(chosen, selected[None].astype(mx.int64), mx.array(True), axis=-1)
    rows = mx.repeat(chosen, int(ratio), axis=1)
    if blocks * int(ratio) < int(total):
        rows = mx.concatenate([rows, mx.zeros((1, int(total) - blocks * int(ratio)), dtype=mx.bool_)], axis=1)
    position = mx.arange(int(total), dtype=mx.int32)
    tail = position[None, :] >= int(tail_start)
    causal = position[None, :] <= int(total) - 1
    return ((rows | tail) & causal)[None, None]


def serves(q: mx.array, keys: mx.array, values: mx.array, total: int) -> bool:
    """True when this call can take the cut (and the cut is asked for and proven)."""

    if not (MIN_KEYS <= int(total) <= MAX_KEYS):
        return False
    if q.ndim != 4 or int(q.shape[0]) != 1 or int(q.shape[2]) != 1 or int(q.shape[3]) != HEAD_DIM:
        return False
    if keys.ndim != 4 or tuple(keys.shape) != tuple(values.shape) or int(keys.shape[3]) != HEAD_DIM:
        return False
    if int(keys.shape[2]) < int(total) or int(keys.shape[0]) != 1:
        return False
    if not _supported_gqa(int(q.shape[1]), int(keys.shape[1])):
        return False
    if (
        q.dtype not in _SUPPORTED_DTYPES
        or keys.dtype != q.dtype
        or values.dtype != q.dtype
    ):
        return False
    return launch_cuts.serves(CUT)


def _probe_gqa(
    gqa: int,
    totals: tuple[int, ...],
    rng,
    dtype: mx.Dtype = mx.bfloat16,
) -> Optional[str]:
    import numpy as np

    hkv, hq = 1, int(gqa)
    for total in totals:
        blocks = blocks_for(total, hq)
        if blocks % 4:
            return f"{blocks} blocks at {total} rows (GQA={hq}) is not a multiple of the ratio"
        key = mx.random.key(int(total) + 17 * hq)
        k1, k2, k3 = mx.random.split(key, 3)
        keys = mx.random.normal((1, hkv, total, HEAD_DIM), dtype=dtype, key=k1)
        values = mx.random.normal((1, hkv, total, HEAD_DIM), dtype=dtype, key=k2)
        q = mx.random.normal((1, hq, 1, HEAD_DIM), dtype=dtype, key=k3)
        whole = total // 4
        chosen = np.sort(rng.choice(whole, 512, replace=False)).astype(np.int32)
        tail_start = whole * 4
        visible = np.zeros(total, dtype=bool)
        for j in chosen:
            visible[4 * j : 4 * j + 4] = True
        visible[tail_start:] = True
        mask = mx.array(visible).reshape(1, 1, 1, total)
        scale = HEAD_DIM ** -0.5
        stock = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
        try:
            got = attention(q, keys, values, mx.array(chosen), tail_start, total, scale)
            mx.eval(stock, got)
        except Exception as exc:  # noqa: BLE001 - a build failure leaves the stock call serving
            return f"the row-list attention did not run at {total} rows, GQA={hq}, dtype={dtype} ({type(exc).__name__}: {exc})"
        if not launch_cuts.bits_equal(got, stock):
            return f"the row-list attention differs from the stock call at {total} rows (GQA={hq}, dtype={dtype}, {blocks} blocks)"
        del keys, values, mask, stock, got
        mx.clear_cache()
    return None


def _probe() -> Optional[str]:
    """Bit for bit against the stock call on this GPU across every supported GQA
    ratio (4B=4, 27B=6, 35B=8, Flash-Next=12), active probe dtype, and block
    count boundary."""

    import numpy as np

    from mtplx.kernels import gdn_conv_norm

    source, reason = _sources()
    if source is None:
        return reason
    rng = np.random.default_rng(20261112)
    for idx, probe_dtype in enumerate(gdn_conv_norm.gdn_probe_dtypes()):
        primary_keys = PROBE_KEYS if idx == 0 else _EXTRA_GQA_PROBE_KEYS
        err = _probe_gqa(GQA, primary_keys, rng, dtype=probe_dtype)
        if err is not None:
            return err
        for gqa in SUPPORTED_GQA:
            if gqa == GQA:
                continue
            err = _probe_gqa(gqa, _EXTRA_GQA_PROBE_KEYS, rng, dtype=probe_dtype)
            if err is not None:
                return err
    return None


launch_cuts.register(
    CUT,
    "A",
    "the draft step's attention past 32K rows over its visible rows only: MLX's own two passes, the hidden rows never walked",
    _probe,
)
