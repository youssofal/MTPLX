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

"""Group-3 GQA decode attention for Laguna S-2.1.

Adapted from the **Laguna XS2.1** ``sdpa_vector`` paired-head design (its
``DARKBLOOM_GQA_PAIR_HEADS`` fast path), re-expressed as a Python
``mx.fast.metal_kernel`` and *adapted* to Laguna S-2.1's head geometry.

## The adaptation that matters (why this is not a verbatim port)

The challenge kernel shares each K/V device read across **two** adjacent query
heads that map to the same KV head, then keeps independent online-softmax state
per head.  Its own predicate is ``gqa_factor == 8 || gqa_factor == 6`` and it
documents that *both factors must be even* so no adjacent pair straddles a
KV-head ownership boundary.

Laguna S-2.1 has TWO attention geometries:

    full-attention layers  : 48 q-heads / 8 kv-heads -> gqa_factor 6  (even)
    sliding-attention layers: 72 q-heads / 8 kv-heads -> gqa_factor 9  (ODD)

The challenge's pair-of-2 is *silently wrong* on the sliding layers: with
``gqa_factor == 9`` the adjacent pair ``(8, 9)`` spans query heads owned by KV
heads 0 and 1, so a verbatim port would read the wrong KV rows for one head of
every ninth pair.  A brain-dead port would corrupt 36 of the 48 layers.

The correct, unified adaptation is **group-of-3**: ``3`` divides both ``6`` and
``9``, so one kernel serves both layer families, every group stays inside one
KV head (``GQA % 3 == 0``), and each K/V row is now shared across **three**
query heads instead of two — a larger decode KV-bandwidth reduction than the
donor's, which is exactly the term that dominates long-context decode attention
(the stock vector kernel launches one threadgroup per query head and re-reads
the KV rows once per head).

## Topology (mirrors the stock sdpa_vector)

1024-thread threadgroup = 32 simdgroups x 32 lanes.  ``simd_gid`` strides over
the KV sequence; the 32 lanes of a simdgroup cooperate on one 128-wide QK dot
(``qk_per_thread == 4``) via ``simd_sum``.  Each threadgroup owns GROUP=3 query
heads sharing one KV head, reads each K and V row once, and updates three
independent online-softmax accumulators from the shared registers.  The
cross-simdgroup combine is the stock single-plane reduction, run once per head.

Only the KV-reuse is ported here; the challenge's exchange-plane barrier trick
(measured +0.60% there) is intentionally left out of this first cut — it is a
separate, smaller optimisation and the win here is the 3x KV read reduction.

Eligibility is narrow and matches the decode fast path: single query token, no
mask (the sliding RotatingKVCache returns no mask at decode; full layers are
non-causal at q_len==1), head_dim 128, ``gqa_factor`` a multiple of 3.  The
public helper returns ``None`` on anything else so callers fall back to stock
``scaled_dot_product_attention``.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import device_threadgroup_cap

_METAL = metal_beside(__file__)


_GROUP = 3
_HEAD_DIM = 128


def is_grouped_gqa_sdpa_eligible(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    mask=None,
) -> bool:
    """Whether the group-3 decode SDPA kernel covers this exact shape."""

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
    if gqa % _GROUP != 0:
        return False
    if n <= 0:
        return False
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return False
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return False
    return True


@lru_cache(maxsize=None)
def _grouped_gqa_sdpa_kernel(d: int, group: int, gqa: int, hq: int, hk: int, bn: int = 32):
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

    source = _METAL["_grouped_gqa_sdpa_kernel.source"]
    suffix = "" if int(bn) == 32 else f"_bn{int(bn)}"
    return mx.fast.metal_kernel(
        name=f"mtplx_laguna_gqa{gqa}_group{group}_sdpa_d{d}_hq{hq}{suffix}",
        input_names=["queries", "keys", "values", "scale", "N"],
        output_names=["out"],
        header=header,
        source=source,
    )


def grouped_gqa_sdpa_decode(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    scale: float,
    mask=None,
) -> mx.array | None:
    """Group-3 GQA decode attention. Returns ``None`` on unsupported shapes.

    ``queries`` is ``[B, HQ, 1, D]``; ``keys``/``values`` are the contiguous
    ``[B, HK, N, D]`` cache buffers.  Output matches
    ``scaled_dot_product_attention``'s ``[B, HQ, 1, D]``.
    """

    if not is_grouped_gqa_sdpa_eligible(queries, keys, values, mask=mask):
        return None

    b, hq, _, d = (int(v) for v in queries.shape)
    hk = int(keys.shape[1])
    n = int(keys.shape[2])
    gqa = hq // hk

    # metal_kernel's ensure_row_contiguous (default) copies non-contiguous
    # inputs itself; an explicit mx.contiguous here only adds graph nodes to
    # the per-step decode path, so pass the buffers straight through.
    tg = 1024 if device_threadgroup_cap() >= 1024 else 512
    num_groups = b * (hq // _GROUP)
    kernel = _grouped_gqa_sdpa_kernel(d, _GROUP, gqa, hq, hk, bn=tg // 32)
    (out,) = kernel(
        inputs=[queries, keys, values, float(scale), int(n)],
        template=[("T", queries.dtype)],
        grid=(num_groups * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, hq, 1, d)],
        output_dtypes=[queries.dtype],
    )
    return out
