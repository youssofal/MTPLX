"""D12 -- Laguna S-2.1 fused MoE router: sigmoid + e_score_correction_bias +
top-k, selected by the challenge's **bitonic sort network** (not MTPLX's
tree-reduction selector).

Adapted from the *Laguna XS2.1* bitonic-sort decode router design, reshaped
from 256-expert / **top-8** selection to Laguna **S-2.1**'s 256-expert /
**top-10** selection.

## What the challenge kernel is

One threadgroup per token row, ``NUM_EXPERTS`` lanes (one lane per expert). Each
lane:

    x       = float(logits[e])
    score   = numerically-stable sigmoid(x)     # y=1/(1+exp(|x|)); x<0 ? y : 1-y
    key     = -(score + correction_bias[e])     # negate so "smaller key = better"
    index   = e

then the whole ``NUM_EXPERTS``-element vector is sorted by a **full Batcher
bitonic network** carrying ``(key, index, score)``, with a total-order
comparator (``key`` ascending, ties broken by original expert index; NaN sorts
last). The lower half of every merged sequence keeps the better entries, so
after the sort ranks ``0..NUM_EXPERTS`` live in lanes ``0..NUM_EXPERTS`` and the
first ``TOP_K`` lanes hold exactly the top-k experts, already in choice order.

Sorting all 256 then reading the first ``TOP_K`` lanes is the same SET as
``argpartition(-(sigmoid+bias), top_k-1)[:top_k]`` -- it just also orders them
and gives a stable, index-based tie-break the unordered argpartition does not
promise. That set-identity is the correctness contract this port is validated to
(``router_topk_reference`` below + the CPU check).

Intra-simdgroup stages (``stride < 32``) exchange operands through
``simd_shuffle_xor`` in registers (no threadgroup memory, no barrier); the
``stride >= 32`` stages cross a simdgroup boundary and go through threadgroup
scratch with barriers -- byte-for-byte the challenge's schedule.

## S-2.1 shaping / drop-in contract

This is a drop-in for ``mtplx.kernels.laguna_decode.fused_router_topk`` -- same
signature, same output contract ``(indices[rows, top_k] uint32,
weights[rows, top_k] float32)`` -- so it can be swapped in wherever the MTPLX
router is installed. The *selection* is the challenge's bitonic network; the
*output epilogue* keeps MTPLX's contract: ``normalize`` folds in the top-k
renormalization and ``scale`` folds in ``moe_routed_scaling_factor`` (2.5 for
S-2.1), so the returned weights are already ``score/sum * scale``. (The
challenge decode router leaves normalize/scale to downstream kernels; S-2.1's
stock path folds them into the weights before the combine, so this port folds
them here to stay a true drop-in -- documented deviation, same numbers.)

Falls back to the exact stock op chain (``sigmoid -> +bias -> argpartition ->
gather -> normalize -> scale``) on any shape/dtype/device the kernel does not
cover, so callers never own a correctness branch. On a CPU device the fallback
is always taken (``mx.fast.metal_kernel`` is GPU-only).
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

# S-2.1 real router shape (documentation / default guard bounds).
LAGUNA_S21_NUM_EXPERTS = 256
LAGUNA_S21_TOP_K = 10

DEFAULT_ROUTER_MAX_ROWS = 512


def _router_max_rows() -> int:
    raw = os.environ.get("MTPLX_LAGUNA_BITONIC_ROUTER_MAX_ROWS")
    if raw is None:
        return DEFAULT_ROUTER_MAX_ROWS
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_ROUTER_MAX_ROWS


def _on_metal_device() -> bool:
    """Metal AVAILABLE is not Metal being the device in use.

    ``mx.fast.metal_kernel`` raises "Only supports the GPU" when the default
    device is the CPU, so eligibility must fail closed to the stock chain there.
    """

    if not mx.metal.is_available():
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def is_router_bitonic_eligible(
    logits: mx.array, correction_bias: mx.array, top_k: int
) -> bool:
    """The bitonic network requires a power-of-two expert count and a top_k that
    fits inside the first simdgroup (so the normalizing ``simd_shuffle`` sum over
    lanes ``0..top_k-1`` stays intra-simdgroup)."""

    if not _on_metal_device():
        return False
    if logits.ndim != 2 or correction_bias.ndim != 1:
        return False
    if logits.dtype != mx.float32 or correction_bias.dtype != mx.float32:
        return False
    experts = int(logits.shape[1])
    if experts != int(correction_bias.shape[0]):
        return False
    if not _is_pow2(experts) or not (32 <= experts <= 1024):
        return False
    if not (0 < top_k <= 32) or top_k > experts:
        return False
    if int(logits.shape[0]) > _router_max_rows():
        return False
    return True


_BITONIC_HEADER = _METAL["_BITONIC_HEADER"]


@lru_cache(maxsize=None)
def _router_bitonic_kernel(experts: int, top_k: int):
    header = _BITONIC_HEADER + f"""
        constant constexpr uint NUM_EXPERTS = {experts};
        constant constexpr uint TOP_K = {top_k};
    """

    # One threadgroup per row, NUM_EXPERTS lanes. Carries (key, index, score)
    # through the full bitonic network -- lane e ends holding rank-e, so lane
    # e's score is rank-e's score directly (no recompute needed in the
    # epilogue). `scale` / `normalize` are scalar inputs (MTPLX contract).
    source = _METAL["_router_bitonic_kernel.source"]

    return mx.fast.metal_kernel(
        name=f"mtplx_laguna_router_bitonic_e{experts}_k{top_k}",
        input_names=["logits", "correction_bias", "scale", "normalize"],
        output_names=["router_indices", "router_scores"],
        header=header,
        source=source,
    )


def _stable_sigmoid(logits: mx.array) -> mx.array:
    """The kernel's exact numerically-stable sigmoid form (y=1/(1+exp(|x|)))."""

    y = 1.0 / (1.0 + mx.exp(mx.abs(logits)))
    return mx.where(logits < 0, y, 1.0 - y)


def router_topk_reference(
    logits: mx.array,
    correction_bias: mx.array,
    top_k: int,
    *,
    normalize: bool,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """Pure-mx mirror of the bitonic kernel's SELECTION + epilogue.

    Sorts all experts by choice score descending (tie-break: lower expert index,
    which is what the bitonic total order gives), returns the sorted top-k
    indices (uint32) and their (optionally normalized, scaled) sigmoid weights.
    Used to prove the kernel's selection equals argpartition's set. Runs on any
    device (no Metal), so it doubles as the CPU oracle.
    """

    scores = _stable_sigmoid(logits)
    choice = scores + correction_bias
    # Full sort by choice descending (argsort of -choice is ascending). Ties on
    # real-valued logits do not occur; the kernel's total order breaks any tie by
    # lower expert index, and set-identity is what this reference is checked to.
    order = mx.argsort(-choice, axis=-1)[..., :top_k]
    indices = order.astype(mx.uint32)
    weights = mx.take_along_axis(scores, order, axis=-1)
    if normalize:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    weights = weights * scale
    return indices, weights


def _stock_router_topk(
    logits: mx.array,
    correction_bias: mx.array,
    top_k: int,
    *,
    normalize: bool,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """The exact stock op chain -- also the guarded fallback."""

    scores = mx.sigmoid(logits)
    choice = scores + correction_bias
    indices = mx.argpartition(-choice, kth=top_k - 1, axis=-1)[..., :top_k]
    weights = mx.take_along_axis(scores, indices, axis=-1)
    if normalize:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    return indices, weights * scale


def fused_router_topk_bitonic(
    logits: mx.array,
    correction_bias: mx.array,
    top_k: int,
    *,
    normalize: bool,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """Bitonic-selected ``(indices[rows, top_k] uint32, weights[rows, top_k]
    float32)`` for one MoE routing decision per row.

    Drop-in for ``laguna_decode.fused_router_topk``. Falls back to the stock
    chain on any unsupported shape/dtype/device.
    """

    if not is_router_bitonic_eligible(logits, correction_bias, top_k):
        return _stock_router_topk(
            logits, correction_bias, top_k, normalize=normalize, scale=scale
        )

    rows, experts = int(logits.shape[0]), int(logits.shape[1])
    kernel = _router_bitonic_kernel(experts, top_k)
    indices, weights = kernel(
        inputs=[logits, correction_bias, float(scale), bool(normalize)],
        grid=(experts * rows, 1, 1),
        threadgroup=(experts, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    # Fake-speedup / miswire guard: exactly one (index, weight) pair per
    # (row, selected-slot).
    assert tuple(indices.shape) == (rows, top_k), (
        f"router bitonic produced indices {tuple(indices.shape)}, "
        f"expected {(rows, top_k)}"
    )
    assert tuple(weights.shape) == (rows, top_k), (
        f"router bitonic produced weights {tuple(weights.shape)}, "
        f"expected {(rows, top_k)}"
    )
    return indices, weights
