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

"""Two-pass paged SDPA reading q8-quantized KV pages directly.

Wired as the q8 kv_quant decode route (cache_state
VllmMetalPagedKVCache._kv_quant_2pass_attention), where the alternative is the
dequant fallback rather than the dense kernel the verdict below measured.

CLOSED LANE (2026-06-12, [CONFIDENT DOES NOT WORK as a kernel-variant
family]) as a replacement for the dense kernel. Three numerically
verified variants (per-token scales, char4-vectorized loads, per-page
scales) all measured ~0.8x vs the dense two-pass kernel at the target
8k-32k contexts on M5 (short-context 1k reached 1.72x with vectorization,
but short context is not where KV bytes matter). Conclusion: int8 loads +
inline conversion cannot beat the GPU's native bf16 vector-load FMA path at
these shapes; the kernel is not purely KV-DRAM-bound the way the premise
assumed. Re-litigation bar: a threadgroup-staged page-dequant redesign or
different silicon must beat dense at 8k+ in the kill-test microbench
(see LOG.md 2026-06-12 15:10-15:14 entries) before any wiring work.

self_test() remains the numeric gate (worst 0.00195 across 7 shape/edge
configs vs the dense kernel on identically-dequantized pages). Causal mask
only, batch 1, no sliding window.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import M1_MAX_THREADS, device_threadgroup_cap
from .sdpa_2pass_paged import (  # reuse the proven pieces
    _compute_blocks,
    _paged_reduce_kernel,
    sdpa_2pass_paged_tail,
    unnormalized_partials_dtype,
)

_METAL = metal_beside(__file__)


@lru_cache(maxsize=1)
def _paged_partials_kernel_q8():
    source = _METAL["_paged_partials_kernel_q8.source"]
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_2pass_paged_q8_partials",
        input_names=[
            "queries",
            "key_q",
            "key_scales",
            "value_q",
            "value_scales",
            "N_tokens",
            "scale",
            "blocks",
        ],
        output_names=["partials", "sums", "maxs"],
        source=source,
    )


def quantize_pages_q8(cache: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric per-(token, head) q8 of a (pages, block, Hk, D) cache."""
    amax = mx.max(mx.abs(cache.astype(mx.float32)), axis=-1, keepdims=True)
    scales = mx.maximum(amax / 127.0, 1e-8)
    q = mx.round(cache.astype(mx.float32) / scales)
    q = mx.clip(q, -127, 127).astype(mx.int8)
    return q, scales.squeeze(-1).astype(mx.float32)


def sdpa_2pass_paged_q8_tail(
    *,
    queries: mx.array,
    key_q: mx.array,
    key_scales: mx.array,
    value_q: mx.array,
    value_scales: mx.array,
    offset: int,
    block_size: int,
    scale: float,
    max_q_len: int = 16,
) -> mx.array | None:
    """q8-KV variant of sdpa_2pass_paged_tail. Causal, batch 1, no window."""
    if not mx.metal.is_available():
        return None
    if queries.ndim != 4 or key_q.ndim != 4 or value_q.ndim != 4:
        return None
    bsz, hq, q_len, d = queries.shape
    if int(bsz) != 1 or q_len <= 0 or q_len > int(max_q_len):
        return None
    hk = int(key_q.shape[2])
    vdim = int(value_q.shape[3])
    if int(key_q.shape[3]) != int(d) or int(d) != vdim:
        return None
    if int(d) not in {64, 96, 128, 256}:
        return None
    if hk <= 0 or int(hq) % hk:
        return None
    if key_q.dtype != mx.int8 or value_q.dtype != mx.int8:
        return None
    if int(offset) <= 0 or int(offset) > int(key_q.shape[0]) * int(block_size):
        return None

    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    queries = mx.contiguous(queries)
    gqa_factor = int(hq) // hk
    if 32 * gqa_factor * int(q_len) > max_partials_tg:
        return None
    blocks = _compute_blocks(gqa_factor * int(q_len), int(offset))
    if blocks <= 0 or blocks % 32:
        return None

    kernel = _paged_partials_kernel_q8()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return None

    partial_shape = (int(bsz), int(hq), int(q_len), int(blocks), int(vdim))
    stats_shape = (int(bsz), int(hq), int(q_len), int(blocks))
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partials, sums, maxs = kernel(
        inputs=[
            queries,
            mx.contiguous(key_q),
            mx.contiguous(key_scales.astype(mx.float32)),
            mx.contiguous(value_q),
            mx.contiguous(value_scales.astype(mx.float32)),
            int(offset),
            float(scale),
            int(blocks),
        ],
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("D", int(d)),
            ("V", int(vdim)),
            ("Hk", int(hk)),
            ("PAGE_SIZE", int(block_size)),
        ],
        grid=(hk * 32, int(bsz) * gqa_factor, int(blocks) * int(q_len)),
        threadgroup=(32, gqa_factor, int(q_len)),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )
    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[("InT", queries.dtype), ("V", int(vdim))],
        grid=(int(bsz) * int(hq) * reduce_tg, int(q_len), 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[(int(bsz), int(hq), int(q_len), int(vdim))],
        output_dtypes=[queries.dtype],
    )
    return out


def self_test(verbose: bool = True) -> dict[str, float]:
    """Numeric gate: q8 kernel vs dense kernel run on the dequantized pages.

    Both arms see the SAME quantization error, so they must agree to kernel
    arithmetic precision, isolating kernel correctness from quantization
    quality. Sweeps product-shape GQA configs and page-boundary edges.
    """
    mx.random.seed(20260612)
    configs = [
        # (hq, hk, d, block, pages, offset, q_len, label)
        (8, 2, 128, 16, 16, 230, 4, "smoke"),
        (16, 4, 128, 16, 64, 1009, 4, "deep offset, mid-page"),
        (16, 4, 128, 16, 64, 1024, 4, "offset page-aligned"),
        (16, 4, 128, 16, 4, 15, 1, "tiny prefix, q1"),
        (16, 4, 128, 16, 4, 16, 2, "prefix=one page, q2"),
        (32, 8, 128, 16, 128, 2041, 4, "2k-deep, q4"),
        (8, 8, 64, 16, 32, 333, 3, "MHA d64, q3"),
    ]
    worst = 0.0
    for hq, hk, d, block, pages, offset, q_len, label in configs:
        q = (mx.random.normal((1, hq, q_len, d)) * 0.3).astype(mx.bfloat16)
        kc = (mx.random.normal((pages, block, hk, d)) * 0.5).astype(mx.bfloat16)
        vc = (mx.random.normal((pages, block, hk, d)) * 0.5).astype(mx.bfloat16)
        kq, ks = quantize_pages_q8(kc)
        vq, vs = quantize_pages_q8(vc)
        kd = (kq.astype(mx.float32) * ks[..., None]).astype(mx.bfloat16)
        vd = (vq.astype(mx.float32) * vs[..., None]).astype(mx.bfloat16)
        dense = sdpa_2pass_paged_tail(
            queries=q, key_cache=kd, value_cache=vd,
            offset=offset, block_size=block, scale=d ** -0.5, mask="causal",
        )
        quant = sdpa_2pass_paged_q8_tail(
            queries=q, key_q=kq, key_scales=ks, value_q=vq, value_scales=vs,
            offset=offset, block_size=block, scale=d ** -0.5,
        )
        assert dense is not None and quant is not None, f"kernel refused: {label}"
        mx.eval(dense, quant)
        diff = float(mx.abs(dense.astype(mx.float32) - quant.astype(mx.float32)).max())
        worst = max(worst, diff)
        if verbose:
            print(f"{label:28s} max_abs_diff={diff:.5f}")
    if verbose:
        print(f"worst across {len(configs)} configs: {worst:.5f}")
    return {"max_abs_diff": worst, "configs": float(len(configs))}


if __name__ == "__main__":
    r = self_test()
    raise SystemExit(0 if r["max_abs_diff"] < 0.05 else 1)
