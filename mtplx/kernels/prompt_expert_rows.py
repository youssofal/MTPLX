# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The experts of a very short prompt piece, every row added up in MLX's own order.

Below four rows an expert (128 tokens of the 35B) MLX multiplies each routed row by itself on the ordinary units, and
reads and unpacks an expert's weights again for every one of them. The tiles of ``prefill_moe_tiles`` add in another
order, so there they would round differently. This kernel keeps MLX's order, number by number, and loads and unpacks a
row of weights once for up to four rows of the same expert. No row knows of the others, so every bit is MLX's.

The first launch of every shape is compared with MLX's product; a difference puts that shape back on MLX, loudly.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)
#: Rows of one expert, and rows of its weights, that a SIMD group multiplies at once: what the registers of a lane hold.
ROWS, OUTS = 4, 8
#: Fewer routed rows than this never get sorted.
MIN_ROWS = 64


class Stretches(NamedTuple):
    """The sorted rows of a piece, cut into stretches of up to ``ROWS`` rows of one expert."""

    listed: mx.array  # [most, 2]: first row, expert | rows << 16
    count: mx.array
    rows: int
    experts: int


@lru_cache(maxsize=1)
def _kernels():
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    return (
        mx.fast.metal_kernel(
            name="mtplx_prompt_expert_stretches", input_names=["experts"], output_names=["stretches", "stretch_count"], source=_METAL["stretches.source"]
        ),
        mx.fast.metal_kernel(
            name="mtplx_prompt_expert_rows",
            input_names=["x", "w", "scales", "biases", "stretches", "stretch_count", "row_map", "row_weights"],
            output_names=["y"],
            source=_METAL["rows.source"],
            header=headers,
        ),
    )  # fmt: skip


def stretches_of(sorted_experts: mx.array, experts: int) -> Stretches | None:
    """The list both products of a piece share, or None where MLX multiplies on tiles (four rows an expert and more) or
    this kernel does not serve: outside a prompt, without tensor units, with an MLX that tiles short runs itself."""

    from mtplx import nax_detect
    from mtplx.kernels.prefill_moe_tiles import _prefill_forward
    from mtplx.moe_sorted_gather import mlx_release_affected

    rows = int(sorted_experts.size)
    if not (MIN_ROWS <= rows < 4 * int(experts)) or sorted_experts.ndim != 1 or sorted_experts.dtype != mx.uint32:
        return None
    if not (_prefill_forward() and mx.default_device() == mx.gpu and nax_detect.nax_available() and mlx_release_affected(mx.__version__) and _kernels()):
        return None
    return _cut(sorted_experts, experts)


def _cut(sorted_experts: mx.array, experts: int) -> Stretches:
    rows = int(sorted_experts.size)
    listed, count = _kernels()[0](
        inputs=[sorted_experts],
        template=[("ROWS", ROWS)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(min(rows, int(experts) + rows // ROWS), 2), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return Stretches(listed, count, rows, int(experts))


def _serves(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array | None, stretches: Stretches, *, group_size: int, bits: int, mode: str, outs: int) -> bool:
    k = int(w.shape[2]) * 32 // int(bits)
    return (
        str(mode) == "affine"
        and int(bits) in (4, 8)
        and int(group_size) in (32, 64, 128)
        and k % 512 == 0  # MLX's order for wide inputs; it adds narrow ones differently
        and outs % 32 == 0
        and int(w.shape[0]) == stretches.experts
        and x.dtype in (mx.bfloat16, mx.float16)
        and int(x.shape[-1]) == k
        and biases is not None
        and scales.dtype == biases.dtype == x.dtype
    )


def launch(
    x: mx.array, row_map: mx.array | None, w: mx.array, scales: mx.array, biases: mx.array, stretches: Stretches, *,
    group_size: int, bits: int, paired: bool, row_weights: mx.array | None = None,
) -> mx.array:  # fmt: skip
    """``[rows, 1, columns]``: a product of the expert-sorted rows, or (``paired``) ``silu(gate) * up`` of the fused
    ``[gate | up]`` weights, times ``row_weights`` when given."""

    from mtplx.kernels.prefill_moe_tiles import _no_bias, _no_map, one_expert_view_if_aliased

    n, k = int(w.shape[1]), int(w.shape[2]) * 32 // int(bits)
    columns, span = (n // 2, OUTS // 2) if paired else (n, OUTS)
    bound, _keep = one_expert_view_if_aliased(w)
    (y,) = _kernels()[1](
        inputs=[
            x.reshape(-1, k), bound, scales, biases, stretches.listed, stretches.count,
            row_map if row_map is not None else _no_map(), row_weights if row_weights is not None else _no_bias(x.dtype),
        ],
        template=[
            ("T", x.dtype), ("BITS", int(bits)), ("GS", int(group_size)), ("KD", k), ("ND", n), ("ROWS", ROWS), ("OUTS", OUTS),
            ("PAIR", bool(paired)), ("MAPPED", row_map is not None), ("WEIGHTED", row_weights is not None),
        ],
        grid=(columns // span * 32, int(stretches.listed.shape[0]), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(stretches.rows, 1, columns)],
        output_dtypes=[x.dtype],
    )  # fmt: skip
    return y


def _proved(name: str, dtype: mx.Dtype, how: dict, bank: tuple, weighted: bool, ours, mlx_s) -> mx.array | None:
    """Our product, or None once its first launch for weights of this kind differed from MLX's."""

    from mtplx.kernels.prefill_moe_tiles import _checked

    passed, first = _checked((name, dtype, how["group_size"], how["bits"], bank, weighted), ours, mlx_s)
    return first if first is not None else ours() if passed else None


def gate_up(module: Any, tokens: mx.array, row_map: mx.array, sorted_experts: mx.array, stretches: Stretches | None, row_weights: mx.array | None) -> mx.array | None:
    """``silu(gate) * up`` of the fused block's sorted rows, or None: MLX multiplies."""

    from mtplx import moe_sorted_gather
    from mtplx.kernels.prefill_moe_tiles import gate_up_enabled

    if stretches is None or not gate_up_enabled(mode="affine"):
        return None
    w, scales, biases, how = module.gu_weight, module.gu_scales, module.gu_biases, dict(group_size=int(module.group_size), bits=int(module.bits))
    if not _serves(tokens, w, scales, biases, stretches, **how, mode=module.mode, outs=int(w.shape[1]) // 2) or (row_weights is not None and row_weights.dtype != tokens.dtype):
        return None
    return _proved(
        "rows gate_up", tokens.dtype, how, tuple(w.shape), row_weights is not None,
        lambda: launch(tokens, row_map, w, scales, biases, stretches, **how, paired=True, row_weights=row_weights),
        lambda: moe_sorted_gather.swiglu_rows(tokens, row_map, w, scales, biases, sorted_experts, **how, mode="affine", row_weights=row_weights),
    )  # fmt: skip


def down(down_proj: Any, h: mx.array, sorted_experts: mx.array, stretches: Stretches | None) -> mx.array | None:
    """The down product of the sorted rows, or None: MLX multiplies."""

    from mtplx import moe_sorted_gather
    from mtplx.kernels.prefill_moe_tiles import down_enabled

    if stretches is None or "bias" in down_proj or not down_enabled(mode="affine"):
        return None
    w, scales, biases, how = down_proj.weight, down_proj.scales, down_proj.get("biases"), dict(group_size=int(down_proj.group_size), bits=int(down_proj.bits))
    if not _serves(h, w, scales, biases, stretches, **how, mode=getattr(down_proj, "mode", "affine"), outs=int(w.shape[1])):
        return None
    return _proved(
        "rows down", h.dtype, how, tuple(w.shape), False,
        lambda: launch(h, None, w, scales, biases, stretches, **how, paired=False),
        lambda: moe_sorted_gather.switch_linear(down_proj, h, sorted_experts, sorted_indices=True),
    )  # fmt: skip


def warm(*, dtype: mx.Dtype, group_size: int, bits: int, experts: int, columns: int, outs: int, paired: bool) -> int:
    """The proofs for weights of this shape, on four experts of random ones, before a prompt asks. Returns how many passed."""

    from mtplx import moe_sorted_gather, nax_detect
    from mtplx.moe_sorted_gather import mlx_release_affected

    how, keys = dict(group_size=int(group_size), bits=int(bits)), mx.random.split(mx.random.key(5), 5)
    idx = mx.array([0] * 6 + [1] * 5 + [2] * 3 + [3], dtype=mx.uint32)
    if not (nax_detect.nax_available() and mlx_release_affected(mx.__version__) and _kernels()) or int(columns) % 512 or int(outs) % 32:
        return 0
    w = mx.random.randint(0, 1 << 31, (4, outs, columns * bits // 32), key=keys[0]).astype(mx.uint32)
    scales = (0.001 + 0.01 * mx.random.uniform(shape=(4, outs, columns // group_size), key=keys[1])).astype(dtype)
    biases = (-0.02 * mx.random.uniform(shape=scales.shape, key=keys[2])).astype(dtype)
    x, factor = mx.random.normal((15, 1, columns), key=keys[3]).astype(dtype), mx.random.uniform(shape=(15,), key=keys[4]).astype(dtype)
    cut, row_map, bank, passed = _cut(idx, 4), mx.arange(15, dtype=mx.uint32), (int(experts), int(outs), int(columns) * int(bits) // 32), 0
    if not paired:
        return int(_proved("rows down", dtype, how, bank, False, lambda: launch(x, None, w, scales, biases, cut, **how, paired=False),
                           lambda: moe_sorted_gather.gather_qmm(x, w, scales, biases, rhs_indices=idx, transpose=True, **how, mode="affine", sorted_indices=True)) is not None)  # fmt: skip
    for weights in (None, factor):
        passed += int(_proved("rows gate_up", dtype, how, bank, weights is not None, lambda: launch(x, row_map, w, scales, biases, cut, **how, paired=True, row_weights=weights),
                              lambda: moe_sorted_gather.swiglu_rows(x, row_map, w, scales, biases, idx, **how, mode="affine", row_weights=weights)) is not None)  # fmt: skip
    return passed
