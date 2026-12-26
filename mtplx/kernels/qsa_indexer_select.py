"""Exact fused Metal selector for the Qwen sparse-attention indexer.

The v2.10 QSA indexer scores a pooled key block by summing the positive
per-head query/key dot products, masks blocks which are not complete at the
query position, and keeps the highest ``block_topk`` adjusted scores.  The
adjustment ``score - block_id * 1e-12`` is part of the model contract: it
makes the common all-zero ReLU tie prefer lower block ids.

This module performs that complete score/mask/tie-break/select sequence in
one custom-kernel dispatch per query chunk (one threadgroup per query row).
The lanes stream an arbitrary logical history into a float32 scratch output,
then run an eight-pass byte-radix selection over a strict 64-bit composite
key.  Work is ``O(N)`` for the scores plus ``O(8N)`` integer selection, not
an insertion-style ``O(N * K)`` scan.  A small bitonic network orders only
the at-most-512 winners by block id for deterministic epilogues.

There is deliberately no eager or CPU fallback here.  Callers decide whether
an unsupported geometry/device should use the stock MLX path; silently taking
a different selector would make graph-capture and performance receipts
ambiguous.
"""

from __future__ import annotations

import math
import os
import platform
import re
from functools import lru_cache
from typing import Literal

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

QSASelectMode = Literal["blocks", "dense_mask", "row_tokens"]

# MLX's NAX Metal float32 GEMM uses TF32-style operands, while its GEMV route is
# full fp32. The Metal source below mirrors that runtime split; float16/bfloat16
# conversions already have the truncated low bits either way.
_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16, mx.float32)
_MAX_TOPK = 512
_MAX_WIDTH = 512  # Apple M1 (Apple7) <= 704-thread ceiling for non-NAX path
_REG_MAX_BLOCKS = 32768
_REG_MAX_ROWS = 16
_IQ_STAGE_MAX_BYTES = 8192
ENV_SINGLE_PASS = "MTPLX_QSA_INDEXER_SINGLE_PASS"

__all__ = [
    "qsa_indexer_select_blocks_metal",
    "qsa_indexer_select_dense_mask_metal",
    "qsa_indexer_select_metal",
    "qsa_indexer_select_nax_available",
    "qsa_indexer_select_row_tokens_metal",
]


def _next_power_of_two(value: int) -> int:
    return 1 << (max(1, int(value)) - 1).bit_length()


def _dtype_tag(dtype: mx.Dtype) -> str:
    return {
        mx.float16: "f16",
        mx.bfloat16: "bf16",
        mx.float32: "f32",
    }[dtype]


# One detector for every lane (``mtplx.nax_detect``). ``_mlx_nax_available``
# is the HARDWARE truth: the TF32 mirror below must match what MLX's own
# float32 GEMM does on this machine, and MLX does not know our rehearsal
# switch. Route gates read ``qsa_indexer_select_nax_available`` instead.
from mtplx.nax_detect import (  # noqa: E402
    nax_available as _nax_route_available,
    nax_available_for_platform as _nax_available_for_platform,
    nax_hardware_available as _mlx_nax_available,
)


@lru_cache(maxsize=1)
def _mlx_tf32_enabled() -> bool:
    """Mirror MLX's NAX + ``enable_tf32`` conjunction for float32 GEMM."""

    if not _mlx_nax_available():
        return False

    raw = os.environ.get("MLX_ENABLE_TF32")
    if raw is None:
        return True
    match = re.match(r"^\s*([+-]?\d+)", raw)
    # C atoi returns zero when no numeric prefix exists. Environment mutation
    # after MLX's first matmul is unsupported by MLX itself.
    return bool(match and int(match.group(1)) != 0)


def qsa_indexer_select_nax_available() -> bool:
    """Whether the NAX lanes may route on this host.

    Integration should fail closed to the eager selector for float32 inputs
    when this is false. Half and bfloat inputs do not need this restriction.

    This is the ROUTE gate (the sparse prefill producer and flash consumer,
    the MPP score kernel, the float32 selector): it honors the rehearsal
    switch ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` per call, so an M5 can run
    the exact Flash-Next prefill path an M1 to M4 gets. Before 2.12.0 only
    the 27B verify lanes honored the switch.
    """

    return _nax_route_available()


def _require_metal() -> None:
    if not mx.metal.is_available():
        raise RuntimeError("QSA fused selection requires an available Metal GPU")
    if mx.default_device() != mx.gpu:
        raise RuntimeError(
            "QSA fused selection requires the MLX default device to be the GPU"
        )


def _as_i32_scalar(value: int | mx.array, name: str) -> mx.array:
    """Return an int32 device scalar without synchronizing a traced value."""

    if isinstance(value, mx.array):
        if value.dtype != mx.int32 or int(value.size) != 1:
            raise TypeError(f"{name} tensor must be one int32 value")
        # MLX generates a 0-D custom-kernel input as a constant reference,
        # while the Metal body intentionally reads all dynamic scalars through
        # device pointers. Normalize both 0-D and size-one views to [1].
        return value.reshape((1,))
    return mx.array([int(value)], dtype=mx.int32)


def _static_int(value: int | mx.array | None) -> int | None:
    return None if value is None or isinstance(value, mx.array) else int(value)


def _validate(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    logical_blocks: int | mx.array | None,
    block_topk: int,
    compress_ratio: int,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(S, H, D, backing_N, K, WIDTH)`` after static validation.

    The kernel indexes through MLX-provided strides, so a cache-capacity slice
    or query chunk remains correct without an implicit contiguous-copy launch.
    """

    _require_metal()
    if q.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(f"q must have shape [1,S,H,D], got {tuple(q.shape)}")
    if pooled.ndim != 3 or int(pooled.shape[0]) != 1:
        raise ValueError(f"pooled must have shape [1,N,D], got {tuple(pooled.shape)}")
    if q.dtype not in _SUPPORTED_DTYPES or pooled.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "q and pooled must be float16, bfloat16, or float32; "
            f"got {q.dtype} and {pooled.dtype}"
        )

    rows, heads, head_dim = map(int, q.shape[1:])
    backing_blocks, pooled_dim = map(int, pooled.shape[1:])
    if rows <= 0 or heads <= 0 or head_dim <= 0:
        raise ValueError(f"q dimensions must be positive, got {tuple(q.shape)}")
    if pooled_dim != head_dim:
        raise ValueError(
            f"q head dim {head_dim} does not match pooled dim {pooled_dim}"
        )

    topk = int(block_topk)
    ratio = int(compress_ratio)
    if not (1 <= topk <= _MAX_TOPK):
        raise ValueError(f"block_topk must be in [1,{_MAX_TOPK}], got {topk}")
    if ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {ratio}")
    start = _static_int(pos_start)
    total = _static_int(total_tokens)
    logical = backing_blocks if logical_blocks is None else _static_int(logical_blocks)
    if start is not None and start < 0:
        raise ValueError(f"pos_start must be non-negative, got {start}")
    if total is not None and total < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total}")
    if start is not None and total is not None and total < start + rows:
        raise ValueError(
            "total_tokens must include every query row: "
            f"got total_tokens={total}, pos_start={start}, S={rows}"
        )
    if logical is not None:
        if not (0 <= logical <= backing_blocks):
            raise ValueError(
                f"logical_blocks must be in [0,{backing_blocks}], got {logical}"
            )
        if total is not None and logical != total // ratio:
            raise ValueError(
                "logical_blocks must equal total_tokens // compress_ratio: "
                f"got logical_blocks={logical}, T={total}, ratio={ratio}"
            )

    # WIDTH is independent of history length. A 256-bin radix histogram needs
    # at least 256 lanes; the final selected-set sort needs at least K lanes.
    width = _next_power_of_two(max(256, topk))
    if width > _MAX_WIDTH:
        raise ValueError(
            f"selector WIDTH={width} exceeds the Metal guard {_MAX_WIDTH} (K={topk})"
        )
    return rows, heads, head_dim, backing_blocks, topk, width


_HEADER = _METAL["_HEADER"]


def _epilogue(mode: QSASelectMode) -> tuple[list[str], str]:
    if mode == "blocks":
        return (
            ["block_ids", "block_valid", "adjusted_scores"],
            r"""
        if (lane < TOP_K) {
            const bool ok = my_valid;
            const size_t out_at = (size_t)row * TOP_K + lane;
            block_ids[out_at] = ok ? int(my_index) : 0;
            block_valid[out_at] = ok;
            adjusted_scores[out_at] = ok ? my_score : -INFINITY;
        }
        """,
        )
    if mode == "dense_mask":
        return (
            ["dense_mask"],
            _METAL["_epilogue"],
        )
    if mode == "row_tokens":
        return (
            ["token_ids", "token_valid"],
            _METAL["_epilogue.2"],
        )
    raise AssertionError(f"unknown QSA selector mode {mode!r}")


@lru_cache(maxsize=256)
def _selector_kernel(
    mode: QSASelectMode,
    heads: int,
    head_dim: int,
    blocks: int,
    topk: int,
    ratio: int,
    width: int,
    output_tokens: int,
    enable_tf32: bool,
    q_dtype: mx.Dtype,
    pooled_dtype: mx.Dtype,
):
    output_names, epilogue = _epilogue(mode)
    output_names = [*output_names, "score_scratch"]
    sqrt_dim = math.sqrt(head_dim)
    static_blocks = int(blocks) > 0
    runtime_output_tokens = mode == "dense_mask" and int(output_tokens) <= 0
    blocks_decl = (
        f"constant constexpr uint BACKING_BLOCKS = {int(blocks)};"
        if static_blocks
        else "// BACKING_BLOCKS read from pooled_shape[1] at run time."
    )
    output_tokens_decl = (
        "// OUTPUT_TOKENS read from output_tokens_in[0] at run time."
        if runtime_output_tokens
        else f"constant constexpr uint OUTPUT_TOKENS = {int(output_tokens)};"
    )
    header = (
        _HEADER
        + f"""
constant constexpr uint HEADS = {heads};
constant constexpr uint HEAD_DIM = {head_dim};
{blocks_decl}
constant constexpr uint TOP_K = {topk};
constant constexpr uint RATIO = {ratio};
constant constexpr uint WIDTH = {width};
constant constexpr uint RADIX_BINS = 256;
{output_tokens_decl}
constant constexpr bool ENABLE_TF32 = {str(enable_tf32).lower()};
constant constexpr bool ROW_TOKEN_MODE = {str(mode == "row_tokens").lower()};
constant constexpr bool Q_INPUT_IS_FLOAT32 = {str(q_dtype == mx.float32).lower()};
constant constexpr bool POOLED_INPUT_IS_FLOAT32 = {str(pooled_dtype == mx.float32).lower()};
constant constexpr float SQRT_HEAD_DIM = {sqrt_dim!r}f;
"""
    )

    runtime_preamble = ""
    if not static_blocks:
        runtime_preamble += "\n        const uint BACKING_BLOCKS = uint(pooled_shape[1]);"
    if runtime_output_tokens:
        runtime_preamble += "\n        const uint OUTPUT_TOKENS = uint(output_tokens_in[0]);"
    source = (
        runtime_preamble
        + _METAL["_selector_kernel.source"]
        + epilogue
    )

    blocks_tag = f"n{blocks}" if static_blocks else "nrt"
    tokens_tag = "trt" if runtime_output_tokens else f"t{output_tokens}"
    name = (
        f"mtplx_qsa_select_{mode}_h{heads}_d{head_dim}_{blocks_tag}_"
        f"k{topk}_r{ratio}_w{width}_{tokens_tag}_tf{int(enable_tf32)}_"
        f"{_dtype_tag(q_dtype)}_"
        f"{_dtype_tag(pooled_dtype)}"
    )
    input_names = [
        "q",
        "pooled",
        "pos_start",
        "total_tokens",
        "logical_blocks",
    ]
    if runtime_output_tokens:
        input_names.append("output_tokens_in")
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=output_names,
        header=header,
        source=source,
        # q_strides/pooled_strides are consumed in the source. Avoid allowing
        # the wrapper to insert a hidden contiguous-copy dispatch.
        ensure_row_contiguous=False,
    )


def _single_pass_reg_enabled() -> bool:
    raw = (os.environ.get(ENV_SINGLE_PASS) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _reg_max_tg_for_device() -> int:
    """Return max register-selector TG: 256 on M1/M2, 512 on M3/M4, 1024 on M5 NAX."""
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    if int(device_high_register_threadgroup_cap()) < 1024:
        return 256
    return 1024 if _nax_route_available() else 512


def _reg_tg_and_per(blocks: int) -> tuple[int, int]:
    """Select ``(tg, per)`` respecting M1/M2 ``<= 256``, M3/M4 ``<= 512``, M5 ``<= 1024``."""
    n = max(1, int(blocks))
    max_tg = _reg_max_tg_for_device()
    if max_tg <= 256:
        tg = 256
    else:
        tg = 1024 if (n > 16384 and max_tg >= 1024) else 512
    return tg, max(1, (n + tg - 1) // tg)


@lru_cache(maxsize=256)
def _reg_selector_kernel(
    mode: QSASelectMode,
    heads: int,
    head_dim: int,
    blocks: int,
    topk: int,
    ratio: int,
    tg_size: int,
    per: int,
    output_tokens: int,
    enable_tf32: bool,
    q_dtype: mx.Dtype,
    pooled_dtype: mx.Dtype,
):
    """Zero-DRAM-scratch inline-score + 4-pass MSB radix selector for M <= 16, N <= 32,768."""
    sqrt_dim = math.sqrt(head_dim)
    stage_iq = 1 if (heads * head_dim * 4) <= _IQ_STAGE_MAX_BYTES else 0
    out_names = ["block_ids", "block_valid", "adjusted_scores"] if mode == "blocks" else ["dense_mask"]
    static_blocks = int(blocks) > 0
    runtime_output_tokens = mode == "dense_mask" and int(output_tokens) <= 0
    blocks_decl = (
        f"constant constexpr uint BACKING_BLOCKS = {int(blocks)}u;"
        if static_blocks
        else "// BACKING_BLOCKS read from pooled_shape[1] at run time."
    )
    output_tokens_decl = (
        "// OUTPUT_TOKENS read from output_tokens_in[0] at run time."
        if runtime_output_tokens
        else f"constant constexpr uint OUTPUT_TOKENS = {int(output_tokens)}u;"
    )
    header = (
        _HEADER
        + f"""
constant constexpr uint HEADS = {heads}u;
constant constexpr uint HEAD_DIM = {head_dim}u;
{blocks_decl}
constant constexpr uint TOP_K = {topk}u;
constant constexpr uint RATIO = {ratio}u;
constant constexpr uint TG_SIZE = {tg_size}u;
constant constexpr uint NUM_SG = {tg_size // 32}u;
constant constexpr uint PER = {per}u;
{output_tokens_decl}
constant constexpr bool ENABLE_TF32 = {str(enable_tf32).lower()};
constant constexpr bool Q_INPUT_IS_FLOAT32 = {str(q_dtype == mx.float32).lower()};
constant constexpr bool POOLED_INPUT_IS_FLOAT32 = {str(pooled_dtype == mx.float32).lower()};
constant constexpr float SQRT_HEAD_DIM = {sqrt_dim!r}f;
#define QSA_REG_STAGE_IQ {stage_iq}
#define QSA_REG_BLOCKS_MODE {1 if mode == "blocks" else 0}
"""
    )
    runtime_preamble = ""
    if not static_blocks:
        runtime_preamble += "\n        const uint BACKING_BLOCKS = uint(pooled_shape[1]);"
    if runtime_output_tokens:
        runtime_preamble += "\n        const uint OUTPUT_TOKENS = uint(output_tokens_in[0]);"
    source = runtime_preamble + _METAL["_reg_selector_kernel.source"]
    blocks_tag = f"n{blocks}" if static_blocks else "nrt"
    tokens_tag = "trt" if runtime_output_tokens else f"t{output_tokens}"
    name = (
        f"mtplx_qsa_reg_select_{mode}_h{heads}_d{head_dim}_{blocks_tag}_"
        f"k{topk}_r{ratio}_tg{tg_size}_p{per}_{tokens_tag}_tf{int(enable_tf32)}_"
        f"{_dtype_tag(q_dtype)}_{_dtype_tag(pooled_dtype)}"
    )
    input_names = ["q", "pooled", "pos_start", "total_tokens", "logical_blocks"]
    if runtime_output_tokens:
        input_names.append("output_tokens_in")
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=out_names,
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def qsa_indexer_select_metal(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    output_total_tokens: int | None = None,
    mode: QSASelectMode = "blocks",
):
    """Run one exact fused selector dispatch in the requested output mode.

    Args:
        q: Post-normalization/post-RoPE queries ``[1,S,H,D]``.
        pooled: Pooled indexer backing keys ``[1,capacity,D]``.
        pos_start: Absolute position of query row zero, either a Python int or
            a one-element int32 MLX array. ``total_tokens`` may extend beyond
            this query chunk, which preserves chunked operation.
        total_tokens: Logical KV length, with the same scalar forms.
        block_topk: Fixed complete-block budget, guarded at ``<= 512``.
        compress_ratio: Tokens represented by one pooled block.
        logical_blocks: Valid pooled prefix. Defaults to the full backing
            shape. A one-element int32 array keeps this frontier dynamic under
            ``mx.compile`` without a host synchronization.
        output_total_tokens: Static dense-mask output width when
            ``total_tokens`` is a tensor. It is a capacity: runtime positions
            at or beyond ``total_tokens`` are written false. Omit it when a
            Python ``total_tokens`` should define the exact output width.
        mode: ``"blocks"`` returns ascending selected block ids, validity,
            and adjusted scores; ``"dense_mask"`` returns
            ``[1,1,S,output_total_tokens]``;
            ``"row_tokens"`` returns fixed ``[S,K*r+r]`` token ids/validity.

    The three modes all fuse scoring, ReLU, causal complete-block masking,
    tie adjustment, and exact top-k selection into their single dispatch.
    """

    if mode not in ("blocks", "dense_mask", "row_tokens"):
        raise ValueError(f"unknown QSA selector mode {mode!r}")
    rows, heads, head_dim, blocks, topk, width = _validate(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        logical_blocks=logical_blocks,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
    )
    ratio = int(compress_ratio)
    kernel_output_tokens = 0

    if mode == "blocks":
        output_shapes = [(rows, topk), (rows, topk), (rows, topk)]
        output_dtypes = [mx.int32, mx.bool_, mx.float32]
    elif mode == "dense_mask":
        static_total = _static_int(total_tokens)
        dense_width = (
            static_total if output_total_tokens is None else int(output_total_tokens)
        )
        if dense_width is None:
            raise ValueError(
                "output_total_tokens is required for a tensor total_tokens "
                "in dense_mask mode"
            )
        if dense_width < 0:
            raise ValueError(
                f"output_total_tokens must be non-negative, got {dense_width}"
            )
        if static_total is not None and dense_width < static_total:
            raise ValueError(
                f"output_total_tokens={dense_width} is smaller than "
                f"total_tokens={static_total}"
            )
        kernel_output_tokens = dense_width
        output_shapes = [(1, 1, rows, dense_width)]
        output_dtypes = [mx.bool_]
    else:
        token_width = topk * ratio + ratio
        output_shapes = [(rows, token_width), (rows, token_width)]
        output_dtypes = [mx.int32, mx.bool_]

    pos_scalar = _as_i32_scalar(pos_start, "pos_start")
    total_scalar = _as_i32_scalar(total_tokens, "total_tokens")
    logical_scalar = _as_i32_scalar(
        blocks if logical_blocks is None else logical_blocks,
        "logical_blocks",
    )

    kernel_inputs = [q, pooled, pos_scalar, total_scalar, logical_scalar]
    if mode == "dense_mask":
        kernel_inputs.append(_as_i32_scalar(kernel_output_tokens, "output_tokens"))

    reg_max_blocks = min(_REG_MAX_BLOCKS, _reg_max_tg_for_device() * 64)
    if (
        _single_pass_reg_enabled()
        and mode in ("blocks", "dense_mask")
        and 1 <= rows <= _REG_MAX_ROWS
        and 1 <= heads <= 32
        and 1 <= blocks <= reg_max_blocks
    ):
        tg, per = _reg_tg_and_per(blocks)
        reg_kernel = _reg_selector_kernel(
            mode,
            heads,
            head_dim,
            0,
            topk,
            ratio,
            tg,
            per,
            0,
            _mlx_tf32_enabled(),
            q.dtype,
            pooled.dtype,
        )
        reg_outputs = reg_kernel(
            inputs=kernel_inputs,
            grid=(rows * tg, 1, 1),
            threadgroup=(min(tg, 512) if tg <= 512 else tg, 1, 1),
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
        )
        return reg_outputs[0] if mode == "dense_mask" else tuple(reg_outputs)

    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    if width > int(device_high_register_threadgroup_cap()):
        from mtplx.kernels.v3_qsa_index import qsa_index_select

        effective_logical = blocks if logical_blocks is None else logical_blocks
        if mode == "dense_mask":
            v3_out = qsa_index_select(
                q,
                pooled,
                pos_start=pos_start,
                total_tokens=total_tokens,
                block_topk=topk,
                compress_ratio=ratio,
                logical_blocks=effective_logical,
                mode="dense_mask",
                output_total_tokens=(
                    kernel_output_tokens if kernel_output_tokens > 0 else None
                ),
            )
            if kernel_output_tokens > 0:
                cur_w = int(v3_out.shape[-1])
                if cur_w < kernel_output_tokens:
                    pad = mx.zeros(
                        (1, 1, rows, kernel_output_tokens - cur_w), dtype=mx.bool_
                    )
                    v3_out = mx.concatenate([v3_out, pad], axis=-1)
                elif cur_w > kernel_output_tokens:
                    v3_out = v3_out[..., :kernel_output_tokens]
                token_positions = mx.arange(kernel_output_tokens, dtype=mx.int32)[
                    None, None, None, :
                ]
                v3_out = mx.logical_and(v3_out, token_positions < total_scalar)
            return v3_out

        if mode == "row_tokens":
            block_ids, block_valid, block_scores = qsa_index_select(
                q,
                pooled,
                pos_start=pos_start,
                total_tokens=total_tokens,
                block_topk=topk,
                compress_ratio=ratio,
                logical_blocks=effective_logical,
                mode="blocks",
            )
            # Preserve the legacy row_tokens slot contract: masked fillers before
            # winners within min(K, logical), winners sorted by ascending adjusted
            # score (tie-broken by ascending block_id), trailing padding after
            # min(K, logical), and causal incomplete tail in the final `ratio` slots.
            sort_key = mx.where(
                block_valid,
                block_scores.astype(mx.float32),
                mx.array(-mx.inf, dtype=mx.float32),
            )
            order = mx.argsort(sort_key, axis=-1)
            sorted_ids = mx.take_along_axis(block_ids.astype(mx.int32), order, axis=-1)
            sorted_valid = mx.take_along_axis(block_valid, order, axis=-1)

            logical_clamped = mx.maximum(mx.array(0, dtype=mx.int32), logical_scalar)
            selected_slots = mx.minimum(mx.array(topk, dtype=mx.int32), logical_clamped)
            shift = mx.array(topk, dtype=mx.int32) - selected_slots
            slot_idx = mx.arange(topk, dtype=mx.int32)
            src_idx = mx.minimum(slot_idx + shift, mx.array(topk - 1, dtype=mx.int32))
            in_selected = slot_idx < selected_slots

            ordered_ids = mx.take(sorted_ids, src_idx, axis=-1)
            ordered_valid = mx.logical_and(
                mx.take(sorted_valid, src_idx, axis=-1), in_selected[None, :]
            )
            ordered_ids = mx.where(ordered_valid, ordered_ids, mx.array(0, dtype=mx.int32))

            qpos = pos_scalar + mx.arange(rows, dtype=mx.int32)
            in_block = mx.arange(ratio, dtype=mx.int32)
            block_tok_ids = (
                ordered_ids[:, :, None] * ratio + in_block[None, None, :]
            ).reshape(rows, topk * ratio)
            block_tok_valid = mx.broadcast_to(
                ordered_valid[:, :, None], (rows, topk, ratio)
            ).reshape(rows, topk * ratio)
            block_tok_valid = mx.logical_and(
                block_tok_valid,
                mx.logical_and(
                    block_tok_ids <= qpos[:, None],
                    block_tok_ids < total_scalar,
                ),
            )
            block_tok_ids = mx.where(
                block_tok_valid, block_tok_ids, mx.array(0, dtype=mx.int32)
            )

            complete = mx.minimum(
                logical_clamped,
                mx.maximum(mx.array(0, dtype=mx.int32), (qpos + 1) // ratio),
            )
            tail_tok_ids = complete[:, None] * ratio + in_block[None, :]
            tail_tok_valid = mx.logical_and(
                tail_tok_ids <= qpos[:, None],
                tail_tok_ids < total_scalar,
            )
            tail_tok_ids = mx.where(
                tail_tok_valid, tail_tok_ids, mx.array(0, dtype=mx.int32)
            )
            return (
                mx.concatenate([block_tok_ids, tail_tok_ids], axis=-1),
                mx.concatenate([block_tok_valid, tail_tok_valid], axis=-1),
            )

        return qsa_index_select(
            q,
            pooled,
            pos_start=pos_start,
            total_tokens=total_tokens,
            block_topk=topk,
            compress_ratio=ratio,
            logical_blocks=effective_logical,
            mode=mode,
        )

    kernel = _selector_kernel(
        mode,
        heads,
        head_dim,
        0,
        topk,
        ratio,
        width,
        0,
        _mlx_tf32_enabled(),
        q.dtype,
        pooled.dtype,
    )
    output_shapes.append((rows, blocks))
    output_dtypes.append(mx.float32)
    outputs = kernel(
        inputs=kernel_inputs,
        grid=(rows * width, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    # The final output is device scratch owned by this single dispatch. It is
    # intentionally not part of the public selection contract.
    return outputs[0] if mode == "dense_mask" else tuple(outputs[:-1])


def qsa_indexer_select_blocks_metal(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return ascending block ids, validity, and adjusted scores ``[S,K]``."""

    return qsa_indexer_select_metal(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
        logical_blocks=logical_blocks,
        mode="blocks",
    )


def qsa_indexer_select_dense_mask_metal(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    output_total_tokens: int | None = None,
) -> mx.array:
    """Return the exact sparse-plus-tail causal mask ``[1,1,S,T]``."""

    return qsa_indexer_select_metal(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
        logical_blocks=logical_blocks,
        output_total_tokens=output_total_tokens,
        mode="dense_mask",
    )


def qsa_indexer_select_row_tokens_metal(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Return fixed-width per-row token ids/validity ``[S,K*r+r]``."""

    return qsa_indexer_select_metal(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
        logical_blocks=logical_blocks,
        mode="row_tokens",
    )
