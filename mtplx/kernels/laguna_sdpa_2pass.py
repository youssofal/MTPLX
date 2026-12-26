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

"""Two-pass (KV-split / flash-decode) GQA decode attention, parameterized by
the KV-reuse GROUP factor.

## Why this file exists (the fair-vehicle re-test)

An earlier probe put GQA KV-reuse inside a *single-pass* decode SDPA
(``laguna_sdpa_pair.py``): one threadgroup per query group scans the ENTIRE KV
sequence.  It lost to stock ``mx.fast.scaled_dot_product_attention`` at long
context.  But that was an unfair vehicle: MLX's production SDPA switches to a
**2-pass KV-split** (flash-decode) path at long N -- many threadgroups each own
a KV chunk, then a combine pass reduces them.  The single-pass kernel can only
ever launch ``HQ`` (48-72) threadgroups, so it is GPU-starved at long N no
matter how good its KV-reuse is.  The old "no-go" therefore confounded two
different things:

    (a) "KV-reuse doesn't help"                 <- the theory under test
    (b) "single-pass under-parallelizes at long N"  <- a vehicle artifact

This file removes (b).  It puts KV-reuse INSIDE a 2-pass kernel so both arms use
the *same tiling*; only the GROUP knob changes.  Then the delta isolates
KV-reuse cleanly.

## The two passes

Pass 1 (partial): split the N keys into ``S`` chunks.  Launch
``(B * HQ/GROUP * S)`` threadgroups.  Each threadgroup owns GROUP query heads
that share one KV head AND one KV chunk.  It reads that KV chunk ONCE and
produces GROUP online-softmax partial states ``(m, l, acc)`` for its chunk --
exactly the per-key math of ``laguna_sdpa_pair.py``, just restricted to a chunk
and left UN-normalized.

Pass 2 (combine): for each (b, query-head), reduce the ``S`` partials with the
standard flash-decode log-sum-exp combine into the final output.

## The knob

``GROUP`` is the only thing that changes between arms:

    GROUP == 1     : per-head 2-pass control.  Each query head re-reads its KV
                     chunk (this is MLX's approach).  Max threadgroups, max KV
                     bandwidth.
    GROUP == gqa   : read each KV chunk once per KV head.  Max reuse, fewest
                     threadgroups.

Same 2-pass tiling across arms, so ``GROUP>1`` vs ``GROUP==1`` at fixed ``S`` is
a clean isolation of the KV-reuse term.

GROUP must divide gqa so every group stays inside one KV head.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import device_threadgroup_cap

_METAL = metal_beside(__file__)


_HEAD_DIM = 128


def is_two_pass_eligible(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    group: int,
    mask=None,
) -> bool:
    if not mx.metal.is_available():
        return False
    if mask is not None:
        return False
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return False
    b, hq, ql, d = (int(v) for v in queries.shape)
    if ql != 1 or d != _HEAD_DIM:
        return False
    bk, hk, n, dk = (int(v) for v in keys.shape)
    if bk != b or dk != d:
        return False
    if tuple(values.shape) != (b, hk, n, d):
        return False
    if hk <= 0 or hq % hk != 0:
        return False
    gqa = hq // hk
    if group <= 0 or gqa % group != 0:
        return False
    if n <= 0:
        return False
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return False
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return False
    return True


@lru_cache(maxsize=None)
def _pass1_kernel(d: int, group: int, gqa: int, hq: int, hk: int, bn: int = 32):
    header = f"""
        using namespace metal;
        constant constexpr int D = {d};
        constant constexpr int GROUP = {group};
        constant constexpr int GQA = {gqa};
        constant constexpr int HQ = {hq};
        constant constexpr int HK = {hk};
        constant constexpr int BN = {int(bn)};
        constant constexpr int BD = 32;
        constant constexpr int QK_PER_THREAD = D / BD;
        constant constexpr int V_PER_THREAD = D / BD;
        constant constexpr int GROUPS_PER_BATCH = HQ / GROUP;
    """

    source = _METAL["_pass1_kernel.source"]
    suffix = "" if int(bn) == 32 else f"_bn{int(bn)}"
    return mx.fast.metal_kernel(
        name=f"mtplx_2pass_p1_gqa{gqa}_group{group}_d{d}_hq{hq}{suffix}",
        input_names=["queries", "keys", "values", "scale", "N", "S"],
        output_names=["partial_out", "partial_m", "partial_l"],
        header=header,
        source=source,
    )


@lru_cache(maxsize=None)
def _pass2_kernel(d: int, hq: int):
    header = f"""
        using namespace metal;
        constant constexpr int D = {d};
        constant constexpr int HQ = {hq};
    """
    source = _METAL["_pass2_kernel.source"]
    return mx.fast.metal_kernel(
        name=f"mtplx_2pass_p2_d{d}_hq{hq}",
        input_names=["partial_out", "partial_m", "partial_l", "S"],
        output_names=["out"],
        header=header,
        source=source,
    )


def two_pass_gqa_sdpa_decode(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    scale: float,
    group: int,
    chunks: int,
    mask=None,
) -> mx.array | None:
    """Two-pass KV-split decode SDPA with KV-reuse factor ``group`` and ``chunks``
    KV chunks. Returns ``None`` on unsupported shapes.

    ``queries`` is ``[B, HQ, 1, D]``; ``keys``/``values`` are ``[B, HK, N, D]``.
    Output matches ``scaled_dot_product_attention``'s ``[B, HQ, 1, D]``.
    """

    if not is_two_pass_eligible(queries, keys, values, group=group, mask=mask):
        return None

    b, hq, _, d = (int(v) for v in queries.shape)
    hk = int(keys.shape[1])
    n = int(keys.shape[2])
    gqa = hq // hk
    s = int(chunks)
    if s <= 0:
        return None

    groups_per_batch = hq // group

    tg = 1024 if device_threadgroup_cap() >= 1024 else 512
    k1 = _pass1_kernel(d, group, gqa, hq, hk, bn=tg // 32)
    partial_out, partial_m, partial_l = k1(
        inputs=[queries, keys, values, float(scale), int(n), int(s)],
        template=[("T", queries.dtype)],
        grid=(b * groups_per_batch * s * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, hq, s, d), (b, hq, s), (b, hq, s)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )

    k2 = _pass2_kernel(d, hq)
    (out,) = k2(
        inputs=[partial_out, partial_m, partial_l, int(s)],
        template=[("T", queries.dtype)],
        grid=(b * hq * d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(b, hq, 1, d)],
        output_dtypes=[queries.dtype],
    )
    return out
