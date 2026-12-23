# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Draft vocabulary of Mistral 5 Nano: one sign bit per weight, then the real rows.

:func:`build` packs the output table's signs once at load (101 MB for 262,144
tokens). :func:`top64` scores every token from them and returns the 64 best with
their real 4-bit logits. See ``native/kernels/v3/nemochonk_draft_vocab.metal``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx

from .nemochonk_lm_head import _STANDALONE_MARKER, _V3_SHADER_DIR, _as_u16_contiguous, _load_lm_header

WIDTH = 3072
BIN_ROWS = 64
KEEP = 2
_BINS_PER_GROUP = 2
_CHUNK = 4096  # rows unpacked at a time while the table is built (50 MB)


class SignTable(NamedTuple):
    """Rows in bin order: row ``64 * b + j`` is token ``b + j * bins``."""

    signs: mx.array  # uint32 [tokens, 96]
    gains: mx.array  # float32 [tokens]


@lru_cache(maxsize=1)
def _header() -> str:
    source = (_V3_SHADER_DIR / "nemochonk_draft_vocab.metal").read_text(encoding="utf-8")
    body, marker, _ = source.partition(_STANDALONE_MARKER)
    if not marker:
        raise RuntimeError("nemochonk_draft_vocab.metal lost its entry point marker")
    return _load_lm_header(True) + "\n" + body.replace('#include "nemochonk_lm_head.metal"', "")


@lru_cache(maxsize=1)
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="nc_draft_vocab_scan",
        input_names=["x", "signs", "gains", "w", "scales", "biases"],
        output_names=["vals", "ids"],
        header=_header(),
        source="""
          nemochonk_draft::nc_preview_scan<BINS>(
              x, signs, gains, w, scales, biases, vals, ids, gains_shape[0] / 64u, BF16 != 0,
              threadgroup_position_in_grid.x, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _select_kernel():
    return mx.fast.metal_kernel(
        name="nc_draft_vocab_select",
        input_names=["vals", "ids"],
        output_names=["out_ids", "out_vals"],
        header=_header(),
        source="""
          threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
          nemochonk_draft::nc_preview_select(tg, vals, ids, out_ids, out_vals, vals_shape[0],
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


def supported(weight: mx.array, scales: mx.array, biases: mx.array, group_size: int, bits: int) -> bool:
    """The packed layouts the scan reads: 3,072 columns at 4 bits in groups of 64."""
    tokens = int(weight.shape[0])
    return bool(
        bits == 4
        and group_size == 64
        and weight.dtype == mx.uint32
        and weight.shape == (tokens, WIDTH // 8)
        and scales.shape == biases.shape == (tokens, WIDTH // 64)
        and scales.dtype == biases.dtype
        and scales.dtype in (mx.bfloat16, mx.float16)
        and tokens >= 64 * BIN_ROWS
        and tokens % BIN_ROWS == 0
    )


def build(weight: mx.array, scales: mx.array, biases: mx.array) -> SignTable:
    """Sign and gain of every row around the table's mean row."""
    tokens = int(weight.shape[0])

    def rows(start: int) -> mx.array:
        part = slice(start, start + _CHUNK)
        return mx.dequantize(weight[part], scales[part], biases[part], group_size=64, bits=4).astype(mx.float32)

    total = mx.zeros((WIDTH,), dtype=mx.float32)
    for start in range(0, tokens, _CHUNK):
        total = total + mx.sum(rows(start), axis=0)
        mx.eval(total)
    mean = total / tokens
    place = mx.left_shift(mx.array(1, dtype=mx.uint32), mx.arange(32, dtype=mx.uint32))
    signs, gains = [], []
    for start in range(0, tokens, _CHUNK):
        part = rows(start) - mean
        # A row is about gain * sign, scaled so that the estimate of its logit is unbiased.
        gain = mx.sum(part * part, axis=1) / mx.maximum(mx.sum(mx.abs(part), axis=1), 1e-30)
        bits = mx.sum((part >= 0).reshape(-1, WIDTH // 32, 32) * place, axis=-1).astype(mx.uint32)
        mx.eval(bits, gain)
        signs.append(bits)
        gains.append(gain)
    bins = tokens // BIN_ROWS
    table = mx.concatenate(signs).reshape(BIN_ROWS, bins, -1).transpose(1, 0, 2).reshape(tokens, -1)
    gain = mx.concatenate(gains).reshape(BIN_ROWS, bins).T.reshape(tokens)
    table, gain = mx.contiguous(table), mx.contiguous(gain)
    mx.eval(table, gain)
    return SignTable(table, gain)


def top64(
    x: mx.array, table: SignTable, weight: mx.array, scales: mx.array, biases: mx.array
) -> tuple[mx.array, mx.array]:
    """The 64 best tokens for one hidden row, best first: ``(ids [64], logits [64])``."""
    bins = int(table.gains.shape[0]) // BIN_ROWS
    kept = (bins * KEEP,)
    vals, ids = _scan_kernel()(
        inputs=[
            _as_u16_contiguous(x.reshape(-1), scales.dtype), table.signs, table.gains, weight,
            scales.view(mx.uint16), biases.view(mx.uint16),
        ],
        template=[("BINS", _BINS_PER_GROUP), ("BF16", int(scales.dtype == mx.bfloat16))],
        grid=(-(-bins // _BINS_PER_GROUP) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[kept, kept],
        output_dtypes=[mx.float32, mx.int32],
    )
    return tuple(_select_kernel()(
        inputs=[vals, ids],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(64,), (64,)],
        output_dtypes=[mx.int32, mx.float32],
    ))
