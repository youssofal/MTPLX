"""Compiled Metal batched fast-verify engine for concurrent Inkling 2 Mini decoding.

When ``B >= 2`` concurrent requests decode together (or a continuous batch tapers to
a final active slot), stock eager ``Model.forward`` falls off every Metal fast path:
depth reads run per-row Python loops, loop controllers widen 16-bit weights to FP32 on
every round, attention projections skip 64-row joined matrices, short convolutions do
redundant memory passes, batched attention copies the full KV history and materializes
``[B, H, W, K+1]`` additive masks, and ragged rollback shifts entire global KV banks
and copies full sliding rings on every round.

This module replaces that path with a clean-room compiled-Metal batched engine:

1. **Row-independent flattening ``[B, W, D] -> [1, B*W, D]``** across all 48 visits:
   - Depth reads reuse ``fast.read`` / ``fast.read_lean``;
   - Cross-pass messages reuse ``fast.pass_messages.batched_rows`` (one shot per pass);
   - Loop controllers reuse 16-bit-weight ``fast.read`` (mode=2) + ``fast.read.mix`` +
     ``fast.prompt_loop.input_norms``;
   - Attention projections use 64-row aligned joined buffers (``_joined_all``,
     ``_joined_affine_all``, ``_joined_qgrs``, ``_joined_affine_qgr``);
   - Routed MoE blocks reuse ``fast.experts`` expert-grouped ``PANEL`` across all
     ``M = B * W`` rows (one shared weight read per active expert across all users and
     speculative positions) followed by ``mtplx_inkling_batch_expert_combine_conv``;
   - Final depth read + norm and LM head reuse ``fast.read`` + ``head.head_logits``.
2. **Compiled Metal batched kernels** (all threadgroups <= 256 threads, M1-M5 safe):
   - ``mtplx_inkling_batch_short_conv``: register-tiled static & dynamic short conv
     across ``[B, W, C]`` with independent per-row tails, optional fused residual add,
     optional tail/tape output, and zero cross-user contamination;
   - ``mtplx_inkling_batch_heads``: fused Q/R/K L2 clip, V RMS norm, per-batch GPU
     log-position scaling, writing K/V directly in ``[B, KH, W, HD]`` layout;
   - ``mtplx_inkling_batch_rel_attend`` (single-pass & split-K + merge): zero-copy
     in-place relative attention over ``BatchRotatingKVCache`` and ``BatchKVCache``
     with per-row ring/bank cursors, threadgroup-tiled KV reuse across all ``W`` rows
     and ``GROUP`` query heads, query-dependent sink, and inline ``sigmoid(gate)``;
   - ``mtplx_inkling_batch_expert_combine_conv``: fused 8-way NVFP4/MXFP8 expert
     combine + per-batch ``mlp_sconv`` + residual add;
   - ``mtplx_inkling_batch_rollback_conv``: single-dispatch ragged rollback of all 4
     short-convolution tails per visit across all ``B`` batch rows;
   - ``mtplx_inkling_batch_markov_rnn_step`` & ``mtplx_inkling_batch_markov_fold_q8_add``:
     batched fused Markov RNN update + SLC-resident Q8 g64 fold+bias+base scoring
     reading the 54.4 MB folded table once across all ``B`` rows.

Rollback switch: ``MTPLX_INKLING_BATCH_FAST_VERIFY=0`` disables the fast batched path
and falls back cleanly to stock ``InklingRuntime.verify_batch`` / ``commit_batch``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
import struct
import time
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, BatchRotatingKVCache

from .. import expert_fusion, head as inkling_head, launch_limits
from ..cache import (
    commit_fast_batch_kv,
    ensure_fast_batch_kv,
    materialize_batch_kv_cache,
)
from ..model import clip_heads, norm, read_blocks, stock_linear, temporal_order_kv
from ..precision import AffineWeight
from ..projection import stock_messages

try:
    from . import attend_nax as _attend_nax
except ImportError:
    _attend_nax = None

BATCH_FAST_VERIFY_ENV = "MTPLX_INKLING_BATCH_FAST_VERIFY"
BATCH_NATIVE_REPLAY_ENV = "MTPLX_INKLING_BATCH_NATIVE_REPLAY"
BATCH_SKINNY_LINEAR_ENV = "MTPLX_INKLING_BATCH_SKINNY_LINEAR"
BATCH_FUSED_STAGE_A_ENV = "MTPLX_INKLING_BATCH_FUSED_STAGE_A"
BATCH_FUSED_STAGE_C_ENV = "MTPLX_INKLING_BATCH_FUSED_STAGE_C"
BATCH_VERIFY_SITE_NAME = "inkling.batch_verify"
_BATCH_VERIFY_SITE_ATTR = "_mtplx_inkling_batch_verify_site"
BATCH_TREE_VERIFY_SITE_NAME = "inkling.batch_tree_verify"
_BATCH_TREE_VERIFY_SITE_ATTR = "_mtplx_inkling_batch_tree_verify_site"
MAX_FAST_BATCH_ROWS = 64
_SKINNY_LINEAR_MIN_M = 13
_SKINNY_LINEAR_MAX_M = 32
_FUSED_STAGE_A_MAX_M = 32
_STREAM_DTYPES = (mx.bfloat16, mx.float16)


def batch_fast_verify_enabled() -> bool:
    """Whether the compiled-Metal batched fast-verify engine is enabled (default ON)."""
    raw = os.environ.get(BATCH_FAST_VERIFY_ENV, "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def batch_fast_verify_forced() -> bool:
    """Explicit test/diagnostic override allowing the fast-verify orchestration on CPU."""
    return os.environ.get(BATCH_FAST_VERIFY_ENV, "").strip().lower() == "force"


def batch_native_replay_enabled() -> bool:
    """Whether native ``ReplaySite`` 1-CB replay is enabled for ``batch_verify_step`` (default ON)."""
    raw = os.environ.get(BATCH_NATIVE_REPLAY_ENV, "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def batch_skinny_linear_enabled() -> bool:
    """Whether the compiled-Metal skinny BF16/FP16 linear kernel is enabled for ``13 <= M <= 32``."""
    raw = os.environ.get(BATCH_SKINNY_LINEAR_ENV, "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def batch_fused_stage_a_enabled() -> bool:
    """Whether single-dispatch fused Stage A (``mtplx_inkling_batch_project``) is enabled (default ON)."""
    raw = os.environ.get(BATCH_FUSED_STAGE_A_ENV, "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def batch_fused_stage_c_enabled() -> bool:
    """Whether single-dispatch fused Stage C (``mtplx_inkling_batch_attn_output``) is enabled (default ON)."""
    raw = os.environ.get(BATCH_FUSED_STAGE_C_ENV, "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _batch_commit_async_enabled() -> bool:
    raw = os.environ.get("MTPLX_INKLING_COMMIT_ASYNC", "1").strip().lower()
    return raw not in ("0", "off", "false", "no", "")


def _metal_gpu_active() -> bool:
    return (
        os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() != "cpu"
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


# Load the compiled native replay engine before any batch Metal kernel compiles on GPU
# so every custom kernel is known to the recorder. Never touch Metal on CPU-only runs.
if _metal_gpu_active():
    from mtplx.engine.site import load_early as _engine_load_early

    _engine_load_early()


@lru_cache(maxsize=1)
def _dummy_f32_3d() -> mx.array:
    return mx.zeros((1, 1, 1), dtype=mx.float32)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


@lru_cache(maxsize=16)
def _conv_divisor_bits(size: int, dynamic: bool) -> int:
    value = math.sqrt((2 * size + 1) if dynamic else (size + 1))
    return _f32_bits(value)


# ---------------------------------------------------------------------------
# 1. Compiled Metal Batched Short Convolution
# ---------------------------------------------------------------------------

_BATCH_SHORT_CONV_BODY = """
    // One thread per (channel c, batch row b); streams w = 0..W-1 in registers so
    // static weights and the prior tail are loaded from device memory once per row.
    const uint c = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint width = uint(x_shape[2]);
    if (c >= width || b >= uint(x_shape[0])) return;

    constexpr uint keep = uint(SIZE - 1);
    float sw[SIZE];
    for (uint j = 0u; j < uint(SIZE); ++j) {
        sw[j] = weight[size_t(j) * weight_strides[0] + size_t(c) * weight_strides[1]];
    }

    float h[SIZE];
    for (uint j = 0u; j < keep; ++j) {
        if (HAS_PREV) {
            h[j] = prev[size_t(b) * prev_strides[0] + size_t(j) * prev_strides[1] + size_t(c) * prev_strides[2]];
        } else {
            h[j] = 0.0f;
        }
#if WRITE_TAPE
        tape[(size_t(b) * (uint(W) + keep) + j) * width + c] = h[j];
#endif
    }

    const float divisor = as_type<float>(uint(DIVISOR));
    const uint head = DYNAMIC ? (c / (width / uint(HEADS))) : 0u;
    for (uint t = 0u; t < uint(W); ++t) {
        const float xval = static_cast<float>(
            x[size_t(b) * x_strides[0] + size_t(t) * x_strides[1] + size_t(c) * x_strides[2]]
        );
        h[keep] = xval;
#if WRITE_TAPE
        tape[(size_t(b) * (uint(W) + keep) + keep + t) * width + c] = xval;
#endif

        float acc = 0.0f;
        if (DYNAMIC) {
            for (uint lag = 0u; lag < uint(SIZE); ++lag) {
                const float offset = static_cast<float>(
                    change[size_t(b) * change_strides[0] + size_t(t) * change_strides[1]
                           + size_t(head * uint(SIZE) + lag) * change_strides[2]]
                );
                const float coeff = sw[lag] + offset;
                const float prod = h[keep - lag] * coeff;
                acc = acc + prod;
            }
        } else {
            for (uint j = 0u; j < uint(SIZE); ++j) {
                acc += h[j] * sw[j];
            }
        }

        const float value = (xval + acc) / divisor;
        const size_t out_idx = (size_t(b) * uint(W) + t) * width + c;
#if HAS_RESIDUAL
        float joined = static_cast<float>(static_cast<T>(value));
        if (HAS_ADD) {
            joined = joined + static_cast<float>(
                add[size_t(b) * add_strides[0] + size_t(t) * add_strides[1] + size_t(c) * add_strides[2]]
            );
        }
        out[out_idx] = static_cast<U>(joined);
#else
        out[out_idx] = static_cast<T>(value);
#endif

        for (uint j = 0u; j < keep; ++j) {
            h[j] = h[j + 1u];
        }
    }

#if WRITE_TAIL
    for (uint r = 0u; r < keep; ++r) {
        tail[(size_t(b) * keep + r) * width + c] = h[r];
    }
#endif
"""


def _short_conv_header(write_tail: bool, write_tape: bool, has_residual: bool) -> str:
    return (
        f"#define WRITE_TAIL {int(write_tail)}\n"
        f"#define WRITE_TAPE {int(write_tape)}\n"
        f"#define HAS_RESIDUAL {int(has_residual)}\n"
    )


@lru_cache(maxsize=16)
def _batch_short_conv_kernel(
    write_tail: bool,
    write_tape: bool,
    has_residual: bool,
):
    in_names = ["x", "prev", "weight", "change"] + (["add"] if has_residual else [])
    out_names = ["out"]
    if write_tail:
        out_names.append("tail")
    if write_tape:
        out_names.append("tape")
    suffix = (
        ("_tail" if write_tail else "")
        + ("_tape" if write_tape else "")
        + ("_res" if has_residual else "")
    )
    return launch_limits.kernel(
        name=f"mtplx_inkling_batch_short_conv{suffix}",
        input_names=in_names,
        output_names=out_names,
        header=_short_conv_header(write_tail, write_tape, has_residual),
        source=_BATCH_SHORT_CONV_BODY,
        ensure_row_contiguous=False,
    )


def batch_short_conv(
    x: mx.array,
    prev: mx.array | None,
    weight: mx.array,
    change: mx.array | None = None,
    *,
    add: mx.array | None = None,
    out_dtype=None,
    write_tail: bool = False,
    write_tape: bool = False,
    use_metal: bool | None = None,
):
    """Batched static or dynamic short convolution across ``[B, W, C]``.

    Returns ``out`` when ``not write_tail and not write_tape``, else a tuple
    ``(out, tail_or_none, tape_or_none)``.
    """
    B, W, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    size = int(weight.shape[0])
    keep = size - 1
    dynamic = change is not None
    heads = int(change.shape[-1]) // size if dynamic else 1
    has_residual = out_dtype is not None
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)

    if (
        gpu
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and weight.dtype == mx.float32
        and size >= 2
        and W >= 1
        and (prev is None or (prev.dtype == mx.float32 and prev.shape == (B, keep, C)))
    ):
        prev_in = prev if prev is not None else _dummy_f32_3d()
        change_in = change if dynamic else x
        inputs = [x, prev_in, weight, change_in]
        template: list[tuple[str, Any]] = [
            ("T", x.dtype),
            ("U", out_dtype if has_residual else x.dtype),
            ("SIZE", size),
            ("W", W),
            ("HEADS", heads),
            ("DYNAMIC", dynamic),
            ("HAS_PREV", prev is not None),
            ("HAS_ADD", add is not None),
            ("DIVISOR", _conv_divisor_bits(size, dynamic)),
        ]
        if has_residual:
            inputs.append(add if add is not None else x)
        out_shapes = [(B, W, C)]
        out_dtypes = [out_dtype if has_residual else x.dtype]
        if write_tail:
            out_shapes.append((B, keep, C))
            out_dtypes.append(mx.float32)
        if write_tape:
            out_shapes.append((B, keep + W, C))
            out_dtypes.append(mx.float32)
        tpg_x = min(128, C)
        outs = _batch_short_conv_kernel(bool(write_tail), bool(write_tape), has_residual)(
            inputs=inputs,
            template=template,
            grid=(C, B, 1),
            threadgroup=(tpg_x, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
        if not write_tail and not write_tape:
            return outs[0]
        idx = 1
        tail_out = outs[idx] if write_tail else None
        if write_tail:
            idx += 1
        tape_out = outs[idx] if write_tape else None
        return outs[0], tail_out, tape_out

    # Exact CPU / fallback implementation matching model.Convolution bit-for-bit.
    xf = x.astype(mx.float32)
    prev_f = mx.zeros((B, keep, C), dtype=mx.float32) if prev is None else prev
    history = mx.concatenate([prev_f, xf], axis=1)
    if not dynamic:
        weighted = mx.conv1d(history, weight.T[:, :, None], groups=C)
        divisor = math.sqrt(size + 1)
    else:
        offsets = change.astype(mx.float32).reshape(B, W, heads, size)
        weighted = mx.zeros((B, W, heads, C // heads), dtype=mx.float32)
        for lag in range(size):
            current = history[:, keep - lag : keep - lag + W].reshape(weighted.shape)
            coeff = weight[lag].reshape(heads, -1) + offsets[..., lag, None]
            weighted = weighted + current * coeff
        weighted = weighted.reshape(B, W, C)
        divisor = math.sqrt(2 * size + 1)
    out = ((xf + weighted) / divisor).astype(x.dtype)
    if has_residual:
        joined = out.astype(mx.float32)
        if add is not None:
            joined = joined + add.astype(mx.float32)
        out = joined.astype(out_dtype)
    if not write_tail and not write_tape:
        return out
    tail_out = history[:, -keep:] if write_tail else None
    tape_out = history if write_tape else None
    return out, tail_out, tape_out


_BATCH_TREE_SHORT_CONV_BODY = """
    // Per-slot tree-aware static or dynamic short convolution across [B, W, C].
    // Uses independent 3D hist_idx[b, r, lag] (values < keep read prev[b, idx, c],
    // values >= keep read x[b, idx - keep, c]) so every batch slot has its own tree.
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint width = uint(x_shape[2]);
    const uint W = uint(x_shape[1]);
    if (c >= width || r >= W || b >= uint(x_shape[0])) return;

    constexpr uint keep = uint(SIZE - 1);
    const float xval = static_cast<float>(
        x[size_t(b) * x_strides[0] + size_t(r) * x_strides[1] + size_t(c) * x_strides[2]]
    );

    float acc = 0.0f;
    if (DYNAMIC) {
        const uint head = c / (width / uint(HEADS));
        for (uint lag = 0u; lag < uint(SIZE); ++lag) {
            const int idx = hist_idx[
                size_t(b) * hist_idx_strides[0]
                + size_t(r) * hist_idx_strides[1]
                + size_t(lag) * hist_idx_strides[2]
            ];
            float hv;
            if (idx < int(keep)) {
                hv = HAS_PREV
                    ? prev[size_t(b) * prev_strides[0] + size_t(idx) * prev_strides[1] + size_t(c) * prev_strides[2]]
                    : 0.0f;
            } else {
                hv = static_cast<float>(
                    x[size_t(b) * x_strides[0] + size_t(idx - int(keep)) * x_strides[1] + size_t(c) * x_strides[2]]
                );
            }
            const float offset = static_cast<float>(
                change[size_t(b) * change_strides[0] + size_t(r) * change_strides[1]
                       + size_t(head * uint(SIZE) + lag) * change_strides[2]]
            );
            const float coeff = weight[size_t(lag) * weight_strides[0] + size_t(c) * weight_strides[1]] + offset;
            const float prod = hv * coeff;
            acc = acc + prod;
        }
    } else {
        for (uint j = 0u; j < uint(SIZE); ++j) {
            const uint lag = uint(SIZE - 1) - j;
            const int idx = hist_idx[
                size_t(b) * hist_idx_strides[0]
                + size_t(r) * hist_idx_strides[1]
                + size_t(lag) * hist_idx_strides[2]
            ];
            float hv;
            if (idx < int(keep)) {
                hv = HAS_PREV
                    ? prev[size_t(b) * prev_strides[0] + size_t(idx) * prev_strides[1] + size_t(c) * prev_strides[2]]
                    : 0.0f;
            } else {
                hv = static_cast<float>(
                    x[size_t(b) * x_strides[0] + size_t(idx - int(keep)) * x_strides[1] + size_t(c) * x_strides[2]]
                );
            }
            acc += hv * weight[size_t(j) * weight_strides[0] + size_t(c) * weight_strides[1]];
        }
    }

    const float value = (xval + acc) / as_type<float>(uint(DIVISOR));
    const size_t out_idx = (size_t(b) * size_t(W) + size_t(r)) * size_t(width) + size_t(c);
#if HAS_RESIDUAL
    float joined = static_cast<float>(static_cast<T>(value));
    if (HAS_ADD) {
        joined = joined + static_cast<float>(
            add[size_t(b) * add_strides[0] + size_t(r) * add_strides[1] + size_t(c) * add_strides[2]]
        );
    }
    out[out_idx] = static_cast<U>(joined);
#else
    out[out_idx] = static_cast<T>(value);
#endif
"""


@lru_cache(maxsize=4)
def _batch_tree_short_conv_kernel(has_residual: bool):
    in_names = ["x", "prev", "weight", "change", "hist_idx"] + (["add"] if has_residual else [])
    return launch_limits.kernel(
        name=f"mtplx_inkling_batch_tree_short_conv{'_res' if has_residual else ''}",
        input_names=in_names,
        output_names=["out"],
        header=f"#define HAS_RESIDUAL {int(has_residual)}\n",
        source=_BATCH_TREE_SHORT_CONV_BODY,
        ensure_row_contiguous=False,
    )


def batch_tree_short_conv(
    x: mx.array,
    prev: mx.array | None,
    weight: mx.array,
    hist_idx: mx.array,
    change: mx.array | None = None,
    *,
    add: mx.array | None = None,
    out_dtype=None,
    use_metal: bool | None = None,
) -> mx.array:
    """Batched per-slot tree-aware static or dynamic short convolution across ``[B, W, C]``."""
    B, W, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    size = int(weight.shape[0])
    keep = size - 1
    dynamic = change is not None
    heads = int(change.shape[-1]) // size if dynamic else 1
    has_residual = out_dtype is not None
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    h_idx = hist_idx if hist_idx.dtype == mx.int32 else hist_idx.astype(mx.int32)

    if (
        gpu
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and weight.dtype == mx.float32
        and size >= 2
        and W >= 1
        and h_idx.shape == (B, W, size)
        and (prev is None or (prev.dtype == mx.float32 and prev.shape == (B, keep, C)))
    ):
        prev_in = prev if prev is not None else _dummy_f32_3d()
        change_in = change if dynamic else x
        inputs = [x, prev_in, weight, change_in, h_idx]
        if has_residual:
            inputs.append(add if add is not None else x)
        (out,) = _batch_tree_short_conv_kernel(has_residual)(
            inputs=inputs,
            template=[
                ("T", x.dtype),
                ("U", out_dtype if has_residual else x.dtype),
                ("SIZE", size),
                ("HEADS", heads),
                ("DYNAMIC", dynamic),
                ("HAS_PREV", prev is not None),
                ("HAS_ADD", add is not None),
                ("DIVISOR", _conv_divisor_bits(size, dynamic)),
            ],
            grid=(C, W, B),
            threadgroup=(min(256, max(1, C)), 1, 1),
            output_shapes=[(B, W, C)],
            output_dtypes=[out_dtype if has_residual else x.dtype],
        )
        return out

    # Exact CPU / fallback path matching dflash2.bridge.tree_short_conv per slot b.
    xf = x.astype(mx.float32)
    prev_f = mx.zeros((B, keep, C), dtype=mx.float32) if prev is None else prev.astype(mx.float32)
    history = mx.concatenate([prev_f, xf], axis=1)  # [B, keep + W, C]
    if not dynamic:
        weighted = mx.zeros((B, W, C), dtype=mx.float32)
        for j in range(size):
            lag = size - 1 - j
            idx_lag = h_idx[:, :, lag]  # [B, W]
            rows_lag = mx.take_along_axis(history, idx_lag[:, :, None], axis=1)
            coeff = weight[j].astype(mx.float32)
            weighted = weighted + rows_lag * coeff[None, None, :]
        divisor = math.sqrt(size + 1)
    else:
        offsets = change.astype(mx.float32).reshape(B, W, heads, size)
        head_ch = C // heads
        weighted = mx.zeros((B, W, heads, head_ch), dtype=mx.float32)
        for lag in range(size):
            idx_lag = h_idx[:, :, lag]  # [B, W]
            rows_lag = mx.take_along_axis(history, idx_lag[:, :, None], axis=1).reshape(
                B, W, heads, head_ch
            )
            coeff = weight[lag].astype(mx.float32).reshape(heads, head_ch) + offsets[..., lag, None]
            weighted = weighted + rows_lag * coeff
        weighted = weighted.reshape(B, W, C)
        divisor = math.sqrt(2 * size + 1)
    out = ((xf + weighted) / divisor).astype(x.dtype)
    if has_residual:
        joined = out.astype(mx.float32)
        if add is not None:
            joined = joined + add.astype(mx.float32)
        out = joined.astype(out_dtype)
    return out


# ---------------------------------------------------------------------------
# 2. Compiled Metal Batched Heads (Clip + Value Norm + Global Log Scaling)
# ---------------------------------------------------------------------------

_BATCH_HEADS_BODY = """
    // One simdgroup per (batch b, row w, head slot).
    // Slots 0..QH-1: Q clip (+ global tau) and Rel clip (+ global tau on lane 0).
    // Slots QH..QH+KH-1: K clip -> written directly in [B, KH, W, HD] KV layout.
    // Slots QH+KH..QH+2*KH-1: V RMS norm -> written directly in [B, KH, W, HD] KV layout.
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint slots = uint(QH + 2 * KH);
    const uint total_bw = uint(B * W);
    if (unit >= total_bw * slots) return;

    const uint bw = unit / slots;
    const uint slot = unit % slots;
    const uint b = bw / uint(W);
    const uint w = bw % uint(W);

    float tau = 1.0f;
    if (GLOBAL) {
        const int off_b = offsets[size_t(b) * offsets_strides[0]];
#if TREE_MODE
        const int dep_bw = depths[size_t(b) * uint(W) + w];
        const float place = static_cast<float>(off_b + dep_bw + 1);
#else
        const float place = static_cast<float>(off_b + int(w) + 1);
#endif
        const float over = place / as_type<float>(uint(LOG_FLOOR));
        const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
    }

    constexpr uint DPL = (uint(HD) + 31u) / 32u;

    if (slot < uint(QH + KH)) {
        const bool is_q = slot < uint(QH);
        const uint h = is_q ? slot : (slot - uint(QH));
        float v[DPL];
        float part = 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                if (is_q) {
                    const size_t q_off = size_t(b) * qlin_strides[0] + size_t(w) * qlin_strides[1]
                                         + size_t(h * uint(HD) + d) * qlin_strides[2];
                    const size_t s_off = size_t(h) * qscale_strides[0] + size_t(d) * qscale_strides[1];
                    v[j] = static_cast<float>(qlin[q_off]) * static_cast<float>(qscale[s_off]);
                } else {
                    const size_t k_off = size_t(b) * kc_strides[0] + size_t(w) * kc_strides[1]
                                         + size_t(h * uint(HD) + d) * kc_strides[2];
                    v[j] = static_cast<float>(kc[k_off]);
                }
                const float sq = v[j] * v[j];
                part = sq + part;
            } else {
                v[j] = 0.0f;
            }
        }
        const float length = metal::precise::sqrt(simd_sum(part));
        const float ratio = as_type<float>(uint(QK_LIMIT)) / (length + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                T y = static_cast<T>(v[j] * factor);
                if (is_q) {
                    if (GLOBAL) {
                        y = static_cast<T>(static_cast<float>(y) * tau);
                    }
                    q_out[((size_t(b) * uint(W) + w) * uint(QH) + h) * uint(HD) + d] = y;
                } else {
                    k_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + d] = y;
                }
            }
        }
        if (is_q && lane == 0u) {
            float rv[RD];
            float total = 0.0f;
            for (uint j = 0u; j < uint(RD); ++j) {
                const size_t r_off = size_t(b) * rlin_strides[0] + size_t(w) * rlin_strides[1]
                                     + size_t(h * uint(RD) + j) * rlin_strides[2];
                const size_t rs_off = size_t(h) * rscale_strides[0] + size_t(j) * rscale_strides[1];
                rv[j] = static_cast<float>(rlin[r_off]) * static_cast<float>(rscale[rs_off]);
                const float sq = rv[j] * rv[j];
                total = sq + total;
            }
            const float rlength = metal::precise::sqrt(total);
            const float rratio = as_type<float>(uint(REL_LIMIT)) / (rlength + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0u; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel_out[((size_t(b) * uint(W) + w) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else {
        const uint h = slot - uint(QH + KH);
        float v[DPL];
        float acc = 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const size_t v_off = size_t(b) * vc_strides[0] + size_t(w) * vc_strides[1]
                                     + size_t(h * uint(HD) + d) * vc_strides[2];
                v[j] = static_cast<float>(vc[v_off]);
                acc += v[j] * v[j];
            } else {
                v[j] = 0.0f;
            }
        }
        const float inverse = VNORM
            ? metal::precise::rsqrt(simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS)))
            : 1.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                v_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + d] =
                    VNORM ? static_cast<T>(v[j] * inverse) : static_cast<T>(v[j]);
            }
        }
    }
"""


@lru_cache(maxsize=2)
def _batch_heads_kernel(tree_mode: bool = False):
    in_names = ["qlin", "rlin", "kc", "vc", "qscale", "rscale", "offsets"] + (
        ["depths"] if tree_mode else []
    )
    return launch_limits.kernel(
        name="mtplx_inkling_batch_tree_heads" if tree_mode else "mtplx_inkling_batch_heads",
        input_names=in_names,
        output_names=["q_out", "rel_out", "k_out", "v_out"],
        header=f"#define TREE_MODE {int(tree_mode)}\n",
        source=_BATCH_HEADS_BODY,
        ensure_row_contiguous=False,
    )


def batch_heads(
    layer,
    q_lin: mx.array,
    r_lin: mx.array,
    k_conv: mx.array,
    v_conv: mx.array,
    offsets_b: mx.array,
    *,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Return ``(q [B,W,QH,HD], rel [B,W,QH,RD], k_rows [B,KH,W,HD], v_rows [B,KH,W,HD])``."""
    B, W = int(q_lin.shape[0]), int(q_lin.shape[1])
    cfg = layer.cfg
    q_heads, head_dim = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
    rel_dim = int(layer.r_scale.shape[1])
    kv_heads = int(k_conv.shape[-1]) // head_dim
    glob = not layer.sliding
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)

    if (
        gpu
        and q_lin.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and r_lin.dtype == q_lin.dtype
        and k_conv.dtype == q_lin.dtype
        and v_conv.dtype == q_lin.dtype
        and head_dim <= 128
        and rel_dim <= 64
    ):
        slots = q_heads + 2 * kv_heads
        per_group = 8
        groups = -(-(B * W * slots) // per_group)
        if isinstance(offsets_b, mx.array):
            offsets_i32 = (
                offsets_b
                if offsets_b.dtype == mx.int32 and offsets_b.shape == (B,)
                else offsets_b.astype(mx.int32).reshape(B)
            )
        else:
            offsets_i32 = mx.array([int(x) for x in offsets_b], dtype=mx.int32)
        return tuple(
            _batch_heads_kernel()(
                inputs=[q_lin, r_lin, k_conv, v_conv, layer.q_scale, layer.r_scale, offsets_i32],
                template=[
                    ("T", q_lin.dtype),
                    ("B", B),
                    ("W", W),
                    ("QH", q_heads),
                    ("KH", kv_heads),
                    ("HD", head_dim),
                    ("RD", rel_dim),
                    ("GLOBAL", glob),
                    ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
                    ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])),
                    ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
                    ("CLIP_EPS", _f32_bits(1e-6)),
                    ("NORM_EPS", _f32_bits(layer.eps)),
                    ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])),
                    ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
                ],
                grid=(groups * per_group * 32, 1, 1),
                threadgroup=(per_group * 32, 1, 1),
                output_shapes=[
                    (B, W, q_heads, head_dim),
                    (B, W, q_heads, rel_dim),
                    (B, kv_heads, W, head_dim),
                    (B, kv_heads, W, head_dim),
                ],
                output_dtypes=[q_lin.dtype] * 4,
            )
        )

    # Exact CPU / fallback path.
    q = clip_heads(q_lin.reshape(B, W, q_heads, head_dim), cfg["qk_l2_clip_threshold"], layer.q_scale)
    rel = clip_heads(r_lin.reshape(B, W, q_heads, rel_dim), cfg["rel_l2_clip_threshold"], layer.r_scale)
    k = clip_heads(k_conv.reshape(B, W, kv_heads, head_dim), cfg["qk_l2_clip_threshold"])
    v = v_conv.reshape(B, W, kv_heads, head_dim)
    if cfg["use_value_norm_no_gamma"]:
        v = norm(v, None, layer.eps).astype(v_conv.dtype)
    if glob:
        off_arr = (
            offsets_b.astype(mx.int32).reshape(B)
            if isinstance(offsets_b, mx.array)
            else mx.array([int(x) for x in offsets_b], dtype=mx.int32)
        )
        pos = mx.arange(W, dtype=mx.int32)[None, :] + off_arr[:, None] + 1
        tau = 1 + cfg["log_scaling_alpha"] * mx.log(mx.maximum(pos / cfg["log_scaling_n_floor"], 1))
        q = (q.astype(mx.float32) * tau[:, :, None, None]).astype(q.dtype)
        rel = (rel.astype(mx.float32) * tau[:, :, None, None]).astype(rel.dtype)
    return q, rel, k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


def batch_tree_heads(
    layer,
    q_lin: mx.array,
    r_lin: mx.array,
    k_conv: mx.array,
    v_conv: mx.array,
    offsets_b: mx.array,
    depths_bxw: mx.array,
    *,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Tree-aware ``batch_heads`` applying global ``tau(offsets[b] + depths[b, w] + 1)``."""
    B, W = int(q_lin.shape[0]), int(q_lin.shape[1])
    cfg = layer.cfg
    q_heads, head_dim = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
    rel_dim = int(layer.r_scale.shape[1])
    kv_heads = int(k_conv.shape[-1]) // head_dim
    glob = not layer.sliding
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    dep_i32 = (
        mx.contiguous(depths_bxw)
        if depths_bxw.dtype == mx.int32 and depths_bxw.shape == (B, W)
        else mx.contiguous(depths_bxw.astype(mx.int32).reshape(B, W))
    )

    if (
        gpu
        and q_lin.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and r_lin.dtype == q_lin.dtype
        and k_conv.dtype == q_lin.dtype
        and v_conv.dtype == q_lin.dtype
        and head_dim <= 128
        and rel_dim <= 64
    ):
        slots = q_heads + 2 * kv_heads
        per_group = 8
        groups = -(-(B * W * slots) // per_group)
        if isinstance(offsets_b, mx.array):
            offsets_i32 = (
                offsets_b
                if offsets_b.dtype == mx.int32 and offsets_b.shape == (B,)
                else offsets_b.astype(mx.int32).reshape(B)
            )
        else:
            offsets_i32 = mx.array([int(x) for x in offsets_b], dtype=mx.int32)
        return tuple(
            _batch_heads_kernel(True)(
                inputs=[
                    q_lin,
                    r_lin,
                    k_conv,
                    v_conv,
                    layer.q_scale,
                    layer.r_scale,
                    offsets_i32,
                    dep_i32,
                ],
                template=[
                    ("T", q_lin.dtype),
                    ("B", B),
                    ("W", W),
                    ("QH", q_heads),
                    ("KH", kv_heads),
                    ("HD", head_dim),
                    ("RD", rel_dim),
                    ("GLOBAL", glob),
                    ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
                    ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])),
                    ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
                    ("CLIP_EPS", _f32_bits(1e-6)),
                    ("NORM_EPS", _f32_bits(layer.eps)),
                    ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])),
                    ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
                ],
                grid=(groups * per_group * 32, 1, 1),
                threadgroup=(per_group * 32, 1, 1),
                output_shapes=[
                    (B, W, q_heads, head_dim),
                    (B, W, q_heads, rel_dim),
                    (B, kv_heads, W, head_dim),
                    (B, kv_heads, W, head_dim),
                ],
                output_dtypes=[q_lin.dtype] * 4,
            )
        )

    q = clip_heads(q_lin.reshape(B, W, q_heads, head_dim), cfg["qk_l2_clip_threshold"], layer.q_scale)
    rel = clip_heads(r_lin.reshape(B, W, q_heads, rel_dim), cfg["rel_l2_clip_threshold"], layer.r_scale)
    k = clip_heads(k_conv.reshape(B, W, kv_heads, head_dim), cfg["qk_l2_clip_threshold"])
    v = v_conv.reshape(B, W, kv_heads, head_dim)
    if cfg["use_value_norm_no_gamma"]:
        v = norm(v, None, layer.eps).astype(v_conv.dtype)
    if glob:
        off_arr = (
            offsets_b.astype(mx.int32).reshape(B)
            if isinstance(offsets_b, mx.array)
            else mx.array([int(x) for x in offsets_b], dtype=mx.int32)
        )
        pos = dep_i32 + off_arr[:, None] + 1
        tau = 1 + cfg["log_scaling_alpha"] * mx.log(mx.maximum(pos / cfg["log_scaling_n_floor"], 1))
        q = (q.astype(mx.float32) * tau[:, :, None, None]).astype(q.dtype)
        rel = (rel.astype(mx.float32) * tau[:, :, None, None]).astype(rel.dtype)
    return q, rel, k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# 3. Compiled Metal Batched Relative Attention (Single-Pass & Split-K + Merge)
# ---------------------------------------------------------------------------

_BATCH_REL_ATTEND_HEADER = """
inline float batch_fast_sigmoid(float z) {
    const float az = metal::abs(z);
    const float y = (az > 88.0f) ? 0.0f : (1.0f / (1.0f + metal::fast::exp(az)));
    return (z < 0.0f) ? y : (1.0f - y);
}

template <uint DPL_N, bool FAST4, typename TT>
struct BrelSmemLoad {
    static inline void load(const threadgroup TT* row_ptr, uint lane, uint hd, thread float* out) {
        for (uint j = 0u; j < DPL_N; ++j) {
            const uint d = lane * DPL_N + j;
            out[j] = (d < hd) ? static_cast<float>(row_ptr[d]) : 0.0f;
        }
    }
};

template <>
struct BrelSmemLoad<4u, true, half> {
    static inline void load(const threadgroup half* row_ptr, uint lane, uint, thread float* out) {
        const half4 h_ = *reinterpret_cast<const threadgroup half4*>(row_ptr + lane * 4u);
        out[0] = static_cast<float>(h_.x);
        out[1] = static_cast<float>(h_.y);
        out[2] = static_cast<float>(h_.z);
        out[3] = static_cast<float>(h_.w);
    }
};

template <>
struct BrelSmemLoad<4u, true, bfloat16_t> {
    static inline void load(const threadgroup bfloat16_t* row_ptr, uint lane, uint, thread float* out) {
        const ushort4 v_ = *reinterpret_cast<const threadgroup ushort4*>(row_ptr + lane * 4u);
        out[0] = as_type<float>(uint(v_.x) << 16);
        out[1] = as_type<float>(uint(v_.y) << 16);
        out[2] = as_type<float>(uint(v_.z) << 16);
        out[3] = as_type<float>(uint(v_.w) << 16);
    }
};

template <>
struct BrelSmemLoad<4u, true, float> {
    static inline void load(const threadgroup float* row_ptr, uint lane, uint, thread float* out) {
        const float4 f_ = *reinterpret_cast<const threadgroup float4*>(row_ptr + lane * 4u);
        out[0] = f_.x;
        out[1] = f_.y;
        out[2] = f_.z;
        out[3] = f_.w;
    }
};

template <uint DPL_N, bool FAST4>
struct BrelPoLoad {
    static inline void load(const device float* row_ptr, uint lane, uint hd, thread float* out) {
        for (uint j = 0u; j < DPL_N; ++j) {
            const uint d = lane * DPL_N + j;
            out[j] = (d < hd) ? row_ptr[d] : 0.0f;
        }
    }
};

template <>
struct BrelPoLoad<4u, true> {
    static inline void load(const device float* row_ptr, uint lane, uint, thread float* out) {
        const float4 f_ = *reinterpret_cast<const device float4*>(row_ptr + lane * 4u);
        out[0] = f_.x;
        out[1] = f_.y;
        out[2] = f_.z;
        out[3] = f_.w;
    }
};
"""

_BATCH_REL_ATTEND_PARTIALS_BODY = """
    // Threadgroup processes one (split, batch b, kv_head kh, row_group rg).
    // Each of the RG simdgroups owns one query row w = r0 + sg (and all GROUP query heads).
    // All RG simdgroups cooperatively stage TILE_K=16 historical keys & values into threadgroup
    // memory once from kc/vc in-place, reusing every DRAM byte across all W rows & GROUP heads.
    const uint split = threadgroup_position_in_grid.x;
    const uint bkh = threadgroup_position_in_grid.y;
    const uint rgrp = threadgroup_position_in_grid.z;
    const uint b = bkh / uint(KH);
    const uint kh = bkh % uint(KH);
    const uint r0 = rgrp * uint(RG);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint w = r0 + sg;
    const bool active_row = (w < uint(W));

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_SMEM4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);
    constexpr uint TILE_K = 16u;
    constexpr uint NT = uint(RG) * 32u;

    const float scale = as_type<float>(uint(SCALE));
    const int cap = int(kc_shape[2]);
    const int raw_h_start = hist_start[size_t(b) * hist_start_strides[0]];
    const int h_start = (WINDOW > 0 && cap > 0) ? (raw_h_start % cap) : raw_h_start;
    const int h_count = hist_count[size_t(b) * hist_count_strides[0]];

    float qs[GROUP][DPL];
    float peak[GROUP];
    float mass[GROUP];
    float acc[GROUP][DPL];
    size_t prof_base[GROUP];
    const size_t ps3 = size_t(prof_strides[3]);
    const size_t prof_bw = size_t(b) * prof_strides[0] + size_t(w) * prof_strides[1];
    for (uint g = 0u; g < uint(GROUP); ++g) {
        peak[g] = -FLT_MAX;
        mass[g] = 0.0f;
        const uint qh = kh * uint(GROUP) + g;
        prof_base[g] = prof_bw + size_t(qh) * prof_strides[2];
        for (uint j = 0u; j < DPL; ++j) {
            acc[g][j] = 0.0f;
            const uint d = lane * DPL + j;
            if (active_row && (HD % 32 == 0 || d < uint(HD))) {
                const size_t q_off = size_t(b) * q_strides[0] + size_t(w) * q_strides[1]
                                     + size_t(qh) * q_strides[2] + size_t(d) * q_strides[3];
                qs[g][j] = scale * static_cast<float>(q[q_off]);
            } else {
                qs[g][j] = 0.0f;
            }
        }
    }

    // Uniform historical key range for this (b, rgrp, split) across all threads in the TG.
    const int tg_c0 = (WINDOW > 0) ? max(0, h_count + int(r0) - WINDOW + 1) : 0;
    const int tg_n = max(0, h_count - tg_c0);
    const int chunk = (tg_n + NSPLITS - 1) / NSPLITS;
    const int s_begin = tg_c0 + int(split) * chunk;
    const int s_end = min(h_count, s_begin + chunk);

    alignas(16) threadgroup T k_smem[TILE_K * HD];
    alignas(16) threadgroup T v_smem[TILE_K * HD];

    const size_t k_base = size_t(b) * kc_strides[0] + size_t(kh) * kc_strides[1];
    const size_t v_base = size_t(b) * vc_strides[0] + size_t(kh) * vc_strides[1];
    const size_t ks2 = size_t(kc_strides[2]);
    const size_t ks3 = size_t(kc_strides[3]);
    const size_t vs2 = size_t(vc_strides[2]);
    const size_t vs3 = size_t(vc_strides[3]);

    // Vectorized 16-byte uint4 staging (8 bf16/fp16 or 4 fp32 elements per load) when
    // contiguous along HD and 16-byte aligned, keeping TG memory at 8 KB (TILE_K=16).
    constexpr uint EPV = 16u / uint(sizeof(T));
    constexpr uint VECS_PER_K = (uint(HD) >= EPV) ? (uint(HD) / EPV) : 1u;
    const bool vec16_ok = (uint(HD) >= EPV) && ((uint(HD) % EPV) == 0u)
                          && (ks3 == 1u) && (vs3 == 1u)
                          && ((ks2 & size_t(EPV - 1u)) == 0u)
                          && ((vs2 & size_t(EPV - 1u)) == 0u)
                          && (((reinterpret_cast<uintptr_t>(kc + k_base)
                                | reinterpret_cast<uintptr_t>(vc + v_base)) & 15u) == 0u);

    for (int tile_c = s_begin; tile_c < s_end; tile_c += int(TILE_K)) {
        const uint tile_len = uint(min(int(TILE_K), s_end - tile_c));
        if (vec16_ok) {
            const uint total_vecs = tile_len * VECS_PER_K;
            threadgroup uint4* k_smem_v = reinterpret_cast<threadgroup uint4*>(k_smem);
            threadgroup uint4* v_smem_v = reinterpret_cast<threadgroup uint4*>(v_smem);
            for (uint vidx = tid; vidx < total_vecs; vidx += NT) {
                const uint tk = vidx / VECS_PER_K;
                const uint dv = vidx % VECS_PER_K;
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                const device uint4* k_row = reinterpret_cast<const device uint4*>(kc + k_base + size_t(phys) * ks2);
                const device uint4* v_row = reinterpret_cast<const device uint4*>(vc + v_base + size_t(phys) * vs2);
                k_smem_v[vidx] = k_row[dv];
                v_smem_v[vidx] = v_row[dv];
            }
        } else {
            const uint total_elems = tile_len * uint(HD);
            for (uint idx = tid; idx < total_elems; idx += NT) {
                const uint tk = idx / uint(HD);
                const uint dd = idx % uint(HD);
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                k_smem[idx] = kc[k_base + size_t(phys) * ks2 + size_t(dd) * ks3];
                v_smem[idx] = vc[v_base + size_t(phys) * vs2 + size_t(dd) * vs3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_row) {
            const int min_dist_tile = (h_count - (tile_c + int(tile_len) - 1)) + int(w);
            const bool tile_skip = (WINDOW > 0 && min_dist_tile >= WINDOW);
            const bool tile_has_bias = (min_dist_tile < EXTENT);
            if (!tile_skip) {
                for (uint tk = 0u; tk < tile_len; ++tk) {
                    const int c = tile_c + int(tk);
                    const int dist = (h_count - c) + int(w);
                    if (WINDOW > 0 && dist >= WINDOW) {
                        continue;
                    }
                    float kv[DPL];
                    float vv[DPL];
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(k_smem + tk * uint(HD), lane, uint(HD), kv);
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(v_smem + tk * uint(HD), lane, uint(HD), vv);
                    for (uint g = 0u; g < uint(GROUP); ++g) {
                        float dot_p = 0.0f;
                        for (uint j = 0u; j < DPL; ++j) {
                            if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                                dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                            }
                        }
                        const float bias = (tile_has_bias && dist < EXTENT)
                            ? static_cast<float>(prof[prof_base[g] + size_t(dist) * ps3])
                            : 0.0f;
                        const float logit = simd_sum(dot_p) + bias;
                        if (mass[g] > 0.0f && logit <= peak[g]) {
                            const float wt = metal::fast::exp(logit - peak[g]);
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                            }
                            mass[g] += wt;
                        } else {
                            const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                            }
                            mass[g] = mass[g] * keep + 1.0f;
                            peak[g] = logit;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Current-panel causal keys j = 0..w are folded by the last split (or the only split when NSPLITS==1).
    if (active_row && int(split) == NSPLITS - 1) {
        const size_t kr_base = size_t(b) * kr_strides[0] + size_t(kh) * kr_strides[1];
        const size_t vr_base = size_t(b) * vr_strides[0] + size_t(kh) * vr_strides[1];
        for (uint jj = 0u; jj <= w; ++jj) {
            const int dist = int(w - jj);
            if (WINDOW > 0 && dist >= WINDOW) {
                continue;
            }
            float kv[DPL];
            float vv[DPL];
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                if (HD % 32 == 0 || d < uint(HD)) {
                    kv[j] = static_cast<float>(kr[kr_base + size_t(jj) * kr_strides[2] + size_t(d) * kr_strides[3]]);
                    vv[j] = static_cast<float>(vr[vr_base + size_t(jj) * vr_strides[2] + size_t(d) * vr_strides[3]]);
                } else {
                    kv[j] = 0.0f;
                    vv[j] = 0.0f;
                }
            }
            for (uint g = 0u; g < uint(GROUP); ++g) {
                float dot_p = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                        dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                    }
                }
                const float bias = (dist < EXTENT)
                    ? static_cast<float>(prof[prof_base[g] + size_t(dist) * ps3])
                    : 0.0f;
                const float logit = simd_sum(dot_p) + bias;
                if (mass[g] > 0.0f && logit <= peak[g]) {
                    const float wt = metal::fast::exp(logit - peak[g]);
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                    }
                    mass[g] += wt;
                } else {
                    const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                    }
                    mass[g] = mass[g] * keep + 1.0f;
                    peak[g] = logit;
                }
            }
        }
    }

    if (!active_row) return;

#if SINGLE_PASS
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                              + size_t(qh) * sink_strides[2];
        const float s_logit = static_cast<float>(sink[sk_off]);
        const float new_peak = (mass[g] > 0.0f) ? max(peak[g], s_logit) : s_logit;
        const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - new_peak) : 0.0f;
        const float sw = metal::fast::exp(s_logit - new_peak);
        const float denom = mass[g] * keep + sw;
        const float inv_denom = denom > 0.0f ? (keep / denom) : 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const float hv = static_cast<float>(static_cast<T>(acc[g][j] * inv_denom));
                const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                     + size_t(qh * uint(HD) + d) * gate_strides[2];
                const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
                hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
            }
        }
    }
#else
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t meta_idx = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS) + split);
        if (lane == 0u) {
            pm[meta_idx] = peak[g];
            pl[meta_idx] = mass[g];
        }
        const size_t vec_base = meta_idx * uint(HD);
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                po[vec_base + d] = acc[g][j];
            }
        }
    }
#endif
"""

_BATCH_REL_ATTEND_MERGE_BODY = """
    // One simdgroup per (batch b, row w, query head qh).
    // Reduces NSPLITS partials, folds query-dependent sink, divides by mass, applies
    // inline precise sigmoid(gate), and writes contiguous hg [B, W, QH*HD].
    const uint lane = thread_index_in_simdgroup;
    const uint per_group = threads_per_threadgroup.x / 32u;
    const uint unit = threadgroup_position_in_grid.x * per_group + simdgroup_index_in_threadgroup;
    const uint total_units = uint(B * W * QH);
    if (unit >= total_units) return;

    const uint qh = unit % uint(QH);
    const uint bw = unit / uint(QH);
    const uint b = bw / uint(W);
    const uint w = bw % uint(W);

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_PO4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);

    const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                          + size_t(qh) * sink_strides[2];
    const float s_logit = static_cast<float>(sink[sk_off]);
    const size_t base_meta = ((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS);

    float global_peak = s_logit;
    for (uint s = 0u; s < uint(NSPLITS); ++s) {
        const float l_s = pl[base_meta + s];
        if (l_s > 0.0f) {
            global_peak = max(global_peak, pm[base_meta + s]);
        }
    }

    float total_mass = metal::fast::exp(s_logit - global_peak);
    float acc[DPL];
    for (uint j = 0u; j < DPL; ++j) acc[j] = 0.0f;

    for (uint s = 0u; s < uint(NSPLITS); ++s) {
        const float l_s = pl[base_meta + s];
        if (l_s > 0.0f) {
            const float rescale = metal::fast::exp(pm[base_meta + s] - global_peak);
            total_mass += l_s * rescale;
            const size_t vec_base = (base_meta + s) * uint(HD);
            float pv[DPL];
            BrelPoLoad<DPL, FAST_PO4>::load(po + vec_base, lane, uint(HD), pv);
            for (uint j = 0u; j < DPL; ++j) {
                acc[j] = metal::fma(pv[j], rescale, acc[j]);
            }
        }
    }

    const float inv_mass = total_mass > 0.0f ? (1.0f / total_mass) : 0.0f;
    for (uint j = 0u; j < DPL; ++j) {
        const uint d = lane * DPL + j;
        if (HD % 32 == 0 || d < uint(HD)) {
            const float hv = static_cast<float>(static_cast<T>(acc[j] * inv_mass));
            const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                 + size_t(qh * uint(HD) + d) * gate_strides[2];
            const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
            hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
        }
    }
"""


@lru_cache(maxsize=4)
def _batch_rel_attend_kernel(single_pass: bool):
    hdr = _BATCH_REL_ATTEND_HEADER + f"#define SINGLE_PASS {int(single_pass)}\n"
    if single_pass:
        return launch_limits.kernel(
            name="mtplx_inkling_batch_rel_attend_single",
            input_names=["q", "kc", "vc", "kr", "vr", "prof", "sink", "gate", "hist_start", "hist_count"],
            output_names=["hg"],
            header=hdr,
            source=_BATCH_REL_ATTEND_PARTIALS_BODY,
            ensure_row_contiguous=False,
        )
    return launch_limits.kernel(
        name="mtplx_inkling_batch_rel_attend_partials",
        input_names=["q", "kc", "vc", "kr", "vr", "prof", "hist_start", "hist_count"],
        output_names=["po", "pm", "pl"],
        header=hdr,
        source=_BATCH_REL_ATTEND_PARTIALS_BODY,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _batch_rel_attend_merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_batch_rel_attend_merge",
        input_names=["po", "pm", "pl", "sink", "gate"],
        output_names=["hg"],
        header=_BATCH_REL_ATTEND_HEADER,
        source=_BATCH_REL_ATTEND_MERGE_BODY,
        ensure_row_contiguous=False,
    )


def _choose_attention_splits(
    max_hist: int,
    window: int,
    *,
    batch_size: int | None = None,
) -> int:
    effective = min(max_hist, window) if window > 0 else max_hist
    if batch_size is not None:
        # High-occupancy 5-tier bucketing for batched decode (grid.y = B * KH):
        # at B=4, KH=8 (32 y-slices), splits=8 yields 256 TGs for window=1024 and
        # splits=16 yields 512 TGs for global ctx<=4096, saturating 40+ GPU cores.
        if effective <= 128:
            return 1
        if effective <= 1024:
            return 8
        if effective <= 4096:
            return 16
        if effective <= 16384:
            return 32
        return 64
    if effective <= 128:
        return 1
    if effective <= 1024:
        return 4
    if effective <= 4096:
        return 8
    if effective <= 16384:
        return 16
    return 32


def batch_rel_attend(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    prof: mx.array,
    sink: mx.array,
    gate: mx.array,
    hist_start: mx.array | list[int],
    hist_count: mx.array | list[int],
    *,
    window: int,
    max_hist: int | None = None,
    nsplits: int | None = None,
    use_metal: bool | None = None,
) -> mx.array:
    """Zero-copy batched relative attention + sink + inline ``sigmoid(gate)``.

    Args:
        q: ``[B, W, QH, HD]`` queries (post-clip & global tau).
        kc, vc: ``[B, KH, CAP, HD]`` committed KV buffers read in-place.
        kr, vr: ``[B, KH, W, HD]`` current-panel keys/values.
        prof: ``[B, W, QH, EXTENT]`` relative profiles.
        sink: ``[B, W, QH]`` query-dependent sink logits.
        gate: ``[B, W, QH*HD]`` gate logits (strided views allowed).
        hist_start, hist_count: ``[B]`` int32 physical start and valid key count per row.
        window: sliding window size (``> 0``) or ``0`` for global attention.

    Returns:
        Gated attention output ``hg`` of shape ``[B, W, QH * HD]`` in ``q.dtype``.
    """
    B, W, q_heads, head_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(q.shape[3]),
    )
    kv_heads = int(kr.shape[1])
    group = q_heads // kv_heads
    extent = int(prof.shape[3])
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)

    if isinstance(hist_start, mx.array):
        hs_arr = (
            hist_start
            if hist_start.dtype == mx.int32 and hist_start.shape == (B,)
            else hist_start.astype(mx.int32).reshape(B)
        )
    else:
        hs_arr = mx.array([int(x) for x in hist_start], dtype=mx.int32)
    if isinstance(hist_count, mx.array):
        hc_arr = (
            hist_count
            if hist_count.dtype == mx.int32 and hist_count.shape == (B,)
            else hist_count.astype(mx.int32).reshape(B)
        )
        if gpu and nsplits is None and max_hist is None:
            max_hist = int(mx.max(hc_arr).item()) if B > 0 else 0
    else:
        hc_list = [int(x) for x in hist_count]
        hc_arr = mx.array(hc_list, dtype=mx.int32)
        if max_hist is None:
            max_hist = max(hc_list) if hc_list else 0

    if (
        gpu
        and q.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and head_dim <= 128
        and q_heads % kv_heads == 0
    ):
        splits = (
            int(nsplits)
            if nsplits is not None
            else _choose_attention_splits(max_hist, int(window), batch_size=B)
        )
        splits = max(1, splits)
        rg = max(1, min(W, 8))
        r_groups = -(-W // rg)
        kc_in = kc if int(kc.shape[2]) > 0 else kr
        vc_in = vc if int(vc.shape[2]) > 0 else vr
        single_pass = splits == 1
        template = [
            ("T", q.dtype),
            ("B", B),
            ("W", W),
            ("QH", q_heads),
            ("KH", kv_heads),
            ("GROUP", group),
            ("HD", head_dim),
            ("EXTENT", extent),
            ("WINDOW", int(window)),
            ("NSPLITS", splits),
            ("RG", rg),
            ("SCALE", _f32_bits(head_dim**-0.5)),
        ]
        if single_pass:
            (hg,) = _batch_rel_attend_kernel(True)(
                inputs=[q, kc_in, vc_in, kr, vr, prof, sink, gate, hs_arr, hc_arr],
                template=template,
                grid=(rg * 32, B * kv_heads, r_groups),
                threadgroup=(rg * 32, 1, 1),
                output_shapes=[(B, W, q_heads * head_dim)],
                output_dtypes=[q.dtype],
            )
            return hg

        po, pm, pl = _batch_rel_attend_kernel(False)(
            inputs=[q, kc_in, vc_in, kr, vr, prof, hs_arr, hc_arr],
            template=template,
            grid=(splits * rg * 32, B * kv_heads, r_groups),
            threadgroup=(rg * 32, 1, 1),
            output_shapes=[
                (B, W, q_heads, splits, head_dim),
                (B, W, q_heads, splits),
                (B, W, q_heads, splits),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        per_group = 4
        merge_groups = -(-(B * W * q_heads) // per_group)
        (hg,) = _batch_rel_attend_merge_kernel()(
            inputs=[po, pm, pl, sink, gate],
            template=[
                ("T", q.dtype),
                ("B", B),
                ("W", W),
                ("QH", q_heads),
                ("HD", head_dim),
                ("NSPLITS", splits),
            ],
            grid=(merge_groups * per_group * 32, 1, 1),
            threadgroup=(per_group * 32, 1, 1),
            output_shapes=[(B, W, q_heads * head_dim)],
            output_dtypes=[q.dtype],
        )
        return hg

    # Exact CPU / reference path matching _batched_attention + inline output gate.
    from ..attention import relative_bias

    hs_list = [int(x) for x in hs_arr.tolist()]
    hc_list = [int(x) for x in hc_arr.tolist()]
    cap = int(kc.shape[2])
    outs = []
    scale = head_dim**-0.5
    for b in range(B):
        cnt = hc_list[b]
        if cnt > 0:
            if window > 0:
                slots = (mx.arange(cnt, dtype=mx.int32) + hs_list[b]) % cap
                kb = mx.take(kc[b : b + 1], slots, axis=2)
                vb = mx.take(vc[b : b + 1], slots, axis=2)
            else:
                kb = kc[b : b + 1, :, hs_list[b] : hs_list[b] + cnt, :]
                vb = vc[b : b + 1, :, hs_list[b] : hs_list[b] + cnt, :]
            k_full = mx.concatenate([kb, kr[b : b + 1]], axis=2)
            v_full = mx.concatenate([vb, vr[b : b + 1]], axis=2)
        else:
            k_full = kr[b : b + 1]
            v_full = vr[b : b + 1]
        total_k = cnt + W
        zero = mx.zeros((1, kv_heads, 1, head_dim), dtype=k_full.dtype)
        k_aug = mx.concatenate([k_full, zero], axis=2)
        v_aug = mx.concatenate([v_full, zero], axis=2)
        bias = relative_bias(
            prof[b : b + 1],
            sink[b : b + 1],
            total_k,
            cnt,
            int(window),
            metal=False,
        )
        qb = q[b : b + 1].transpose(0, 2, 1, 3)
        part = mx.fast.scaled_dot_product_attention(qb, k_aug, v_aug, scale=scale, mask=bias)
        hb = part.transpose(0, 2, 1, 3).reshape(1, W, q_heads * head_dim)
        gb = mx.sigmoid(gate[b : b + 1].astype(mx.float32))
        outs.append((hb.astype(mx.float32) * gb).astype(q.dtype))
    return outs[0] if B == 1 else mx.concatenate(outs, axis=0)


_BATCH_TREE_REL_ATTEND_PARTIALS_BODY = """
    // Zero-copy batched tree relative attention (single-pass or split-K partials):
    // Shares TILE_K=16 historical KV rows in threadgroup memory across RG query rows and GROUP
    // query heads, applies per-slot tree depths[b, w] and ancestor bitmasks anc_masks[b, w],
    // folds query-dependent sink and inline sigmoid(gate) (single-pass) or emits split-K partials
    // compatible with mtplx_inkling_batch_rel_attend_merge.
    const uint split = threadgroup_position_in_grid.x;
    const uint bkh = threadgroup_position_in_grid.y;
    const uint rgrp = threadgroup_position_in_grid.z;
    const uint b = bkh / uint(KH);
    const uint kh = bkh % uint(KH);
    const uint r0 = rgrp * uint(RG);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint w = r0 + sg;
    const bool active_row = (w < uint(W));

    constexpr uint DPL = (uint(HD) + 31u) / 32u;
    constexpr bool FAST_SMEM4 = (DPL == 4u) && ((uint(HD) % 32u) == 0u);
    constexpr uint TILE_K = 16u;
    constexpr uint NT = uint(RG) * 32u;

    const float scale = as_type<float>(uint(SCALE));
    const int cap = int(kc_shape[2]);
    const int raw_h_start = hist_start[b];
    const int h_start = (WINDOW > 0 && cap > 0) ? (raw_h_start % cap) : raw_h_start;
    const int h_count = hist_count[b];
    const int depth_w = active_row ? depths[size_t(b) * uint(W) + w] : 0;
    const uint anc_w = active_row ? anc_masks[size_t(b) * uint(W) + w] : 0u;

    float qs[GROUP][DPL];
    float peak[GROUP];
    float mass[GROUP];
    float acc[GROUP][DPL];
    size_t prof_base[GROUP];
    const size_t prof_bw = (size_t(b) * uint(W) + w) * uint(QH);
    for (uint g = 0u; g < uint(GROUP); ++g) {
        peak[g] = -FLT_MAX;
        mass[g] = 0.0f;
        const uint qh = kh * uint(GROUP) + g;
        prof_base[g] = (prof_bw + size_t(qh)) * uint(EXTENT);
        for (uint j = 0u; j < DPL; ++j) {
            acc[g][j] = 0.0f;
            const uint d = lane * DPL + j;
            if (active_row && (HD % 32 == 0 || d < uint(HD))) {
                const size_t q_off = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d);
                qs[g][j] = scale * static_cast<float>(q[q_off]);
            } else {
                qs[g][j] = 0.0f;
            }
        }
    }

    // Tree nodes at any row index w can have depth >= 0 (including depth 0 on padded rows),
    // so cover all historical keys visible to depth 0 within WINDOW.
    const int tg_c0 = (WINDOW > 0) ? max(0, h_count - WINDOW + 1) : 0;
    const int tg_n = max(0, h_count - tg_c0);
    const int chunk = (tg_n + NSPLITS - 1) / NSPLITS;
    const int s_begin = tg_c0 + int(split) * chunk;
    const int s_end = min(h_count, s_begin + chunk);

    alignas(16) threadgroup T k_smem[TILE_K * HD];
    alignas(16) threadgroup T v_smem[TILE_K * HD];

    const size_t k_base = size_t(b) * kc_strides[0] + size_t(kh) * kc_strides[1];
    const size_t v_base = size_t(b) * vc_strides[0] + size_t(kh) * vc_strides[1];
    const size_t ks2 = size_t(kc_strides[2]);
    const size_t ks3 = size_t(kc_strides[3]);
    const size_t vs2 = size_t(vc_strides[2]);
    const size_t vs3 = size_t(vc_strides[3]);

    constexpr uint EPV = 16u / uint(sizeof(T));
    constexpr uint VECS_PER_K = (uint(HD) >= EPV) ? (uint(HD) / EPV) : 1u;
    const bool vec16_ok = (uint(HD) >= EPV) && ((uint(HD) % EPV) == 0u)
                          && (ks3 == 1u) && (vs3 == 1u)
                          && ((ks2 & size_t(EPV - 1u)) == 0u)
                          && ((vs2 & size_t(EPV - 1u)) == 0u)
                          && (((reinterpret_cast<uintptr_t>(kc + k_base)
                                | reinterpret_cast<uintptr_t>(vc + v_base)) & 15u) == 0u);

    for (int tile_c = s_begin; tile_c < s_end; tile_c += int(TILE_K)) {
        const uint tile_len = uint(min(int(TILE_K), s_end - tile_c));
        if (vec16_ok) {
            const uint total_vecs = tile_len * VECS_PER_K;
            threadgroup uint4* k_smem_v = reinterpret_cast<threadgroup uint4*>(k_smem);
            threadgroup uint4* v_smem_v = reinterpret_cast<threadgroup uint4*>(v_smem);
            for (uint vidx = tid; vidx < total_vecs; vidx += NT) {
                const uint tk = vidx / VECS_PER_K;
                const uint dv = vidx % VECS_PER_K;
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                const device uint4* k_row = reinterpret_cast<const device uint4*>(kc + k_base + size_t(phys) * ks2);
                const device uint4* v_row = reinterpret_cast<const device uint4*>(vc + v_base + size_t(phys) * vs2);
                k_smem_v[vidx] = k_row[dv];
                v_smem_v[vidx] = v_row[dv];
            }
        } else {
            const uint total_elems = tile_len * uint(HD);
            for (uint idx = tid; idx < total_elems; idx += NT) {
                const uint tk = idx / uint(HD);
                const uint dd = idx % uint(HD);
                const int raw_p = h_start + tile_c + int(tk);
                const int phys = (WINDOW > 0) ? (raw_p >= cap ? (raw_p - cap) : raw_p) : raw_p;
                k_smem[idx] = kc[k_base + size_t(phys) * ks2 + size_t(dd) * ks3];
                v_smem[idx] = vc[v_base + size_t(phys) * vs2 + size_t(dd) * vs3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_row) {
            const int min_dist_tile = (h_count - (tile_c + int(tile_len) - 1)) + depth_w;
            const bool tile_skip = (WINDOW > 0 && min_dist_tile >= WINDOW);
            const bool tile_has_bias = (min_dist_tile < EXTENT);
            if (!tile_skip) {
                for (uint tk = 0u; tk < tile_len; ++tk) {
                    const int c = tile_c + int(tk);
                    const int dist = (h_count - c) + depth_w;
                    if (WINDOW > 0 && dist >= WINDOW) {
                        continue;
                    }
                    float kv[DPL];
                    float vv[DPL];
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(k_smem + tk * uint(HD), lane, uint(HD), kv);
                    BrelSmemLoad<DPL, FAST_SMEM4, T>::load(v_smem + tk * uint(HD), lane, uint(HD), vv);
                    for (uint g = 0u; g < uint(GROUP); ++g) {
                        float dot_p = 0.0f;
                        for (uint j = 0u; j < DPL; ++j) {
                            if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                                dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                            }
                        }
                        const float bias = (tile_has_bias && dist < EXTENT)
                            ? static_cast<float>(prof[prof_base[g] + size_t(dist)])
                            : 0.0f;
                        const float logit = simd_sum(dot_p) + bias;
                        if (mass[g] > 0.0f && logit <= peak[g]) {
                            const float wt = metal::fast::exp(logit - peak[g]);
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                            }
                            mass[g] += wt;
                        } else {
                            const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                            for (uint j = 0u; j < DPL; ++j) {
                                acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                            }
                            mass[g] = mass[g] * keep + 1.0f;
                            peak[g] = logit;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Current-panel tree ancestor keys (bitmask anc_w) are folded by the last split.
    if (active_row && int(split) == NSPLITS - 1) {
        const size_t kr_base = (size_t(b) * uint(KH) + kh) * uint(W) * uint(HD);
        uint rem_mask = anc_w;
        while (rem_mask != 0u) {
            const uint jj = metal::ctz(rem_mask);
            rem_mask &= (rem_mask - 1u);
            if (jj >= uint(W)) break;
            const int dist = depth_w - depths[size_t(b) * uint(W) + jj];
            if (dist < 0 || (WINDOW > 0 && dist >= WINDOW)) {
                continue;
            }
            float kv[DPL];
            float vv[DPL];
            const size_t krow = kr_base + size_t(jj) * uint(HD);
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                if (HD % 32 == 0 || d < uint(HD)) {
                    kv[j] = static_cast<float>(kr[krow + d]);
                    vv[j] = static_cast<float>(vr[krow + d]);
                } else {
                    kv[j] = 0.0f;
                    vv[j] = 0.0f;
                }
            }
            for (uint g = 0u; g < uint(GROUP); ++g) {
                float dot_p = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    if (HD % 32 == 0 || lane * DPL + j < uint(HD)) {
                        dot_p = metal::fma(qs[g][j], kv[j], dot_p);
                    }
                }
                const float bias = (dist < EXTENT)
                    ? static_cast<float>(prof[prof_base[g] + size_t(dist)])
                    : 0.0f;
                const float logit = simd_sum(dot_p) + bias;
                if (mass[g] > 0.0f && logit <= peak[g]) {
                    const float wt = metal::fast::exp(logit - peak[g]);
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(wt, vv[j], acc[g][j]);
                    }
                    mass[g] += wt;
                } else {
                    const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - logit) : 0.0f;
                    for (uint j = 0u; j < DPL; ++j) {
                        acc[g][j] = metal::fma(acc[g][j], keep, vv[j]);
                    }
                    mass[g] = mass[g] * keep + 1.0f;
                    peak[g] = logit;
                }
            }
        }
    }

    if (!active_row) return;

#if SINGLE_PASS
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t sk_off = size_t(b) * sink_strides[0] + size_t(w) * sink_strides[1]
                              + size_t(qh) * sink_strides[2];
        const float s_logit = static_cast<float>(sink[sk_off]);
        const float new_peak = (mass[g] > 0.0f) ? max(peak[g], s_logit) : s_logit;
        const float keep = (mass[g] > 0.0f) ? metal::fast::exp(peak[g] - new_peak) : 0.0f;
        const float sw = metal::fast::exp(s_logit - new_peak);
        const float denom = mass[g] * keep + sw;
        const float inv_denom = denom > 0.0f ? (keep / denom) : 0.0f;
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                const float hv = static_cast<float>(static_cast<T>(acc[g][j] * inv_denom));
                const size_t g_off = size_t(b) * gate_strides[0] + size_t(w) * gate_strides[1]
                                     + size_t(qh * uint(HD) + d) * gate_strides[2];
                const float gv = batch_fast_sigmoid(static_cast<float>(gate[g_off]));
                hg[((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(HD) + d] = static_cast<T>(hv * gv);
            }
        }
    }
#else
    for (uint g = 0u; g < uint(GROUP); ++g) {
        const uint qh = kh * uint(GROUP) + g;
        const size_t meta_idx = (((size_t(b) * uint(W) + w) * uint(QH) + qh) * uint(NSPLITS) + split);
        if (lane == 0u) {
            pm[meta_idx] = peak[g];
            pl[meta_idx] = mass[g];
        }
        const size_t vec_base = meta_idx * uint(HD);
        for (uint j = 0u; j < DPL; ++j) {
            const uint d = lane * DPL + j;
            if (HD % 32 == 0 || d < uint(HD)) {
                po[vec_base + d] = acc[g][j];
            }
        }
    }
#endif
"""


@lru_cache(maxsize=4)
def _batch_tree_rel_attend_kernel(single_pass: bool):
    hdr = _BATCH_REL_ATTEND_HEADER + f"#define SINGLE_PASS {int(single_pass)}\n"
    if single_pass:
        return launch_limits.kernel(
            name="mtplx_inkling_batch_tree_rel_attend_single",
            input_names=[
                "q", "kc", "vc", "kr", "vr", "prof", "sink", "gate",
                "hist_start", "hist_count", "anc_masks", "depths",
            ],
            output_names=["hg"],
            header=hdr,
            source=_BATCH_TREE_REL_ATTEND_PARTIALS_BODY,
            ensure_row_contiguous=False,
        )
    return launch_limits.kernel(
        name="mtplx_inkling_batch_tree_rel_attend_partials",
        input_names=[
            "q", "kc", "vc", "kr", "vr", "prof",
            "hist_start", "hist_count", "anc_masks", "depths",
        ],
        output_names=["po", "pm", "pl"],
        header=hdr,
        source=_BATCH_TREE_REL_ATTEND_PARTIALS_BODY,
        ensure_row_contiguous=False,
    )


def _attend_nax_multi_slot_ready(batch_size: int, rows: int, *, gpu: bool) -> bool:
    """Check the same slot/row envelope before packing, profiling and dispatch."""
    return bool(
        gpu
        and _attend_nax is not None
        and (1 <= batch_size <= 4 or (
            batch_size > 4 and hasattr(_attend_nax, "tree_slot_limit")
            and batch_size <= _attend_nax.tree_slot_limit(rows)
        ))
        and hasattr(_attend_nax, "attend_nax_multi_slot")
        and callable(getattr(_attend_nax, "available", None))
        and _attend_nax.available()
    )


def _try_attend_nax_multi_slot(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    prof: mx.array | None,
    sink: mx.array,
    gate: mx.array,
    hist_start: mx.array,
    hist_count: mx.array,
    anc_masks: mx.array,
    depths: mx.array,
    *,
    window: int,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    max_hist: int | None = None,
    nsplits: int | None = None,
    gpu: bool,
    nax_params: mx.array | None = None,
) -> mx.array | None:
    """Try multi-slot NAX tree attention when available for this shape."""
    B = int(q.shape[0])
    if not _attend_nax_multi_slot_ready(B, q.shape[1], gpu=gpu):
        return None
    elig = getattr(_attend_nax, "eligible", None)
    if callable(elig) and not elig(
        q,
        kc,
        vc,
        kr,
        vr,
        rel=rel,
        rel_basis=rel_basis,
        profiles=prof,
        min_rows=2,
        max_rows=16,
        max_slots=8,
    ):
        return None
    win = int(window)
    params_mx = nax_params
    if params_mx is None:
        hc_i = mx.maximum(hist_count.astype(mx.int32).reshape(B), 0)
        hc_u = hc_i.astype(mx.uint32)
        if win > 0:
            cap = max(1, int(kc.shape[2]))
            hs_i = hist_start.astype(mx.int32).reshape(B)
            newest_i = mx.where(hc_i > 0, (hs_i + hc_i - 1) % cap, 0)
            win_u = mx.full((B,), win, dtype=mx.uint32)
            params_mx = mx.stack([hc_u, hc_u, newest_i.astype(mx.uint32), win_u], axis=-1)
        else:
            zeros_u = mx.zeros((B,), dtype=mx.uint32)
            params_mx = mx.stack([hc_u, hc_u, zeros_u, zeros_u], axis=-1)
    try:
        out = _attend_nax.attend_nax_multi_slot(
            q,
            kc,
            vc,
            kr,
            vr,
            sink,
            params_mx,
            rel=rel,
            rel_basis=rel_basis,
            profiles=prof,
            gate_logits=gate,
            bank_start_mx=hist_start if not win else None,
            tree=True,
            global_visit=(win == 0),
            apply_tau=False,
            anc_masks_mx=anc_masks,
            depths_mx=depths,
            max_hist=max_hist,
            n_splits=nsplits,
        )
        if out is not None:
            return out
    except (NotImplementedError, launch_limits.GroupRefused, RuntimeError):
        return None
    return None


def batch_tree_rel_attend(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    prof: mx.array | None,
    sink: mx.array,
    gate: mx.array,
    hist_start: mx.array | list[int],
    hist_count: mx.array | list[int],
    anc_masks: mx.array,
    depths: mx.array,
    *,
    window: int,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    max_hist: int | None = None,
    nsplits: int | None = None,
    use_metal: bool | None = None,
    nax_params: mx.array | None = None,
) -> mx.array:
    """Zero-copy batched tree relative attention + sink + inline ``sigmoid(gate)``.

    Dispatches ``attend_nax.attend_nax_multi_slot(..., tree=True)`` when available
    for supported tree shapes (computing relative bias from ``rel + rel_basis`` when supplied),
    otherwise runs the compiled-Metal single-pass / split-K batched tree kernel on GPU
    or exact per-slot ``tree_relative_bias`` attention on CPU.
    """
    B, W, q_heads, head_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(q.shape[3]),
    )
    kv_heads = int(kr.shape[1])
    group = q_heads // kv_heads
    if prof is not None:
        extent = int(prof.shape[3])
    elif rel_basis is not None:
        rd = int(rel.shape[3]) if rel is not None else 16
        extent = int(rel_basis.shape[0]) if int(rel_basis.shape[1]) == rd else int(rel_basis.shape[1])
    else:
        raise ValueError("batch_tree_rel_attend requires prof or (rel, rel_basis)")
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)

    if isinstance(hist_start, mx.array):
        hs_arr = mx.contiguous(
            hist_start
            if hist_start.dtype == mx.int32 and hist_start.shape == (B,)
            else hist_start.astype(mx.int32).reshape(B)
        )
    else:
        hs_arr = mx.array([int(x) for x in hist_start], dtype=mx.int32)
    if isinstance(hist_count, mx.array):
        hc_arr = mx.contiguous(
            hist_count
            if hist_count.dtype == mx.int32 and hist_count.shape == (B,)
            else hist_count.astype(mx.int32).reshape(B)
        )
        if gpu and nsplits is None and max_hist is None:
            max_hist = int(mx.max(hc_arr).item()) if B > 0 else 0
    else:
        hc_list = [int(x) for x in hist_count]
        hc_arr = mx.array(hc_list, dtype=mx.int32)
        if max_hist is None:
            max_hist = max(hc_list) if hc_list else 0

    anc_arr = mx.contiguous(
        anc_masks
        if anc_masks.dtype == mx.uint32 and anc_masks.shape == (B, W)
        else anc_masks.astype(mx.uint32).reshape(B, W)
    )
    dep_arr = mx.contiguous(
        depths
        if depths.dtype == mx.int32 and depths.shape == (B, W)
        else depths.astype(mx.int32).reshape(B, W)
    )
    kc_in = kc if int(kc.shape[2]) > 0 else kr
    vc_in = vc if int(vc.shape[2]) > 0 else vr

    nax_out = _try_attend_nax_multi_slot(
        q,
        kc_in,
        vc_in,
        kr,
        vr,
        prof,
        sink,
        gate,
        hs_arr,
        hc_arr,
        anc_arr,
        dep_arr,
        window=int(window),
        rel=rel,
        rel_basis=rel_basis,
        max_hist=max_hist,
        nsplits=nsplits,
        gpu=gpu,
        nax_params=nax_params,
    )
    if nax_out is not None:
        return nax_out

    if prof is None:
        if rel is None or rel_basis is None:
            raise ValueError("batch_tree_rel_attend fallback requires prof or (rel, rel_basis)")
        rb_mat = rel_basis.T if int(rel_basis.shape[1]) == int(rel.shape[3]) else rel_basis
        prof = rel @ rb_mat.astype(rel.dtype)

    if (
        gpu
        and q.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and head_dim <= 128
        and q_heads % kv_heads == 0
    ):
        splits = (
            int(nsplits)
            if nsplits is not None
            else _choose_attention_splits(max_hist or 0, int(window), batch_size=B)
        )
        splits = max(1, splits)
        rg = max(1, min(W, 8))
        r_groups = -(-W // rg)
        q_c = mx.contiguous(q)
        kr_c = mx.contiguous(kr)
        vr_c = mx.contiguous(vr)
        prof_c = mx.contiguous(prof)
        single_pass = splits == 1
        template = [
            ("T", q_c.dtype),
            ("B", B),
            ("W", W),
            ("QH", q_heads),
            ("KH", kv_heads),
            ("GROUP", group),
            ("HD", head_dim),
            ("EXTENT", extent),
            ("WINDOW", int(window)),
            ("NSPLITS", splits),
            ("RG", rg),
            ("SCALE", _f32_bits(head_dim**-0.5)),
        ]
        if single_pass:
            (hg,) = _batch_tree_rel_attend_kernel(True)(
                inputs=[
                    q_c, kc_in, vc_in, kr_c, vr_c, prof_c, sink, gate,
                    hs_arr, hc_arr, anc_arr, dep_arr,
                ],
                template=template,
                grid=(rg * 32, B * kv_heads, r_groups),
                threadgroup=(rg * 32, 1, 1),
                output_shapes=[(B, W, q_heads * head_dim)],
                output_dtypes=[q_c.dtype],
            )
            return hg

        po, pm, pl = _batch_tree_rel_attend_kernel(False)(
            inputs=[
                q_c, kc_in, vc_in, kr_c, vr_c, prof_c,
                hs_arr, hc_arr, anc_arr, dep_arr,
            ],
            template=template,
            grid=(splits * rg * 32, B * kv_heads, r_groups),
            threadgroup=(rg * 32, 1, 1),
            output_shapes=[
                (B, W, q_heads, splits, head_dim),
                (B, W, q_heads, splits),
                (B, W, q_heads, splits),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        per_group = 4
        merge_groups = -(-(B * W * q_heads) // per_group)
        (hg,) = _batch_rel_attend_merge_kernel()(
            inputs=[po, pm, pl, sink, gate],
            template=[
                ("T", q_c.dtype),
                ("B", B),
                ("W", W),
                ("QH", q_heads),
                ("HD", head_dim),
                ("NSPLITS", splits),
            ],
            grid=(merge_groups * per_group * 32, 1, 1),
            threadgroup=(per_group * 32, 1, 1),
            output_shapes=[(B, W, q_heads * head_dim)],
            output_dtypes=[q_c.dtype],
        )
        return hg

    # Exact CPU / reference path matching dflash2.bridge.tree_relative_bias per slot b.
    import numpy as np

    hs_list = [int(x) for x in hs_arr.tolist()]
    hc_list = [int(x) for x in hc_arr.tolist()]
    anc_np = np.asarray(anc_arr, dtype=np.uint32)
    dep_np = np.asarray(dep_arr, dtype=np.int32)
    cap = int(kc.shape[2])
    outs = []
    scale = head_dim**-0.5
    dtype = q.dtype
    neg_inf = mx.array(-float("inf"), dtype=dtype)
    zero_s = mx.array(0.0, dtype=dtype)
    win = int(window)
    for b in range(B):
        cnt = hc_list[b]
        if cnt > 0:
            if win > 0:
                slots = (mx.arange(cnt, dtype=mx.int32) + hs_list[b]) % cap
                kb = mx.take(kc[b : b + 1], slots, axis=2)
                vb = mx.take(vc[b : b + 1], slots, axis=2)
            else:
                kb = kc[b : b + 1, :, hs_list[b] : hs_list[b] + cnt, :]
                vb = vc[b : b + 1, :, hs_list[b] : hs_list[b] + cnt, :]
            k_full = mx.concatenate([kb, kr[b : b + 1]], axis=2)
            v_full = mx.concatenate([vb, vr[b : b + 1]], axis=2)
        else:
            k_full = kr[b : b + 1]
            v_full = vr[b : b + 1]

        total_k = cnt + W
        dist_np = np.full((W, total_k), -1, dtype=np.int32)
        valid_np = np.zeros((W, total_k), dtype=bool)
        if cnt > 0:
            c_idx = np.arange(cnt, dtype=np.int32)[None, :]
            d_ctx = (cnt - c_idx) + dep_np[b][:, None]
            dist_np[:, :cnt] = d_ctx
            valid_np[:, :cnt] = (d_ctx < win) if win > 0 else True
        for r in range(W):
            bits = int(anc_np[b, r])
            dr = int(dep_np[b, r])
            for j in range(W):
                if (bits >> j) & 1:
                    dj = dr - int(dep_np[b, j])
                    dist_np[r, cnt + j] = dj
                    if dj >= 0 and (win <= 0 or dj < win):
                        valid_np[r, cnt + j] = True
        dist_mx = mx.array(dist_np, dtype=mx.int32)
        valid_mx = mx.array(valid_np, dtype=mx.bool_)
        clipped = mx.clip(dist_mx, 0, extent - 1)[None, None, :, :]
        vals = mx.take_along_axis(prof[b : b + 1].transpose(0, 2, 1, 3), clipped, axis=-1)
        vals = mx.where(dist_mx[None, None, :, :] >= extent, zero_s, vals)
        key_bias = mx.where(valid_mx[None, None, :, :], vals, neg_inf)
        sink_col = sink[b : b + 1].transpose(0, 2, 1)[..., None]
        bias = mx.concatenate([key_bias, sink_col], axis=-1)

        zero_kv = mx.zeros((1, kv_heads, 1, head_dim), dtype=k_full.dtype)
        k_aug = mx.concatenate([k_full, zero_kv], axis=2)
        v_aug = mx.concatenate([v_full, zero_kv], axis=2)
        qb = q[b : b + 1].transpose(0, 2, 1, 3)
        part = mx.fast.scaled_dot_product_attention(qb, k_aug, v_aug, scale=scale, mask=bias)
        hb = part.transpose(0, 2, 1, 3).reshape(1, W, q_heads * head_dim)
        gb = mx.sigmoid(gate[b : b + 1].astype(mx.float32))
        outs.append((hb.astype(mx.float32) * gb).astype(dtype))
    return outs[0] if B == 1 else mx.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# 4. Compiled Metal Batched Expert Combine + MLP Short Conv + Residual
# ---------------------------------------------------------------------------

_BATCH_EXPERT_COMBINE_CONV_BODY = """
    // Fuses 8-way NVFP4/MXFP8 expert combine + per-batch static 4-tap mlp_sconv + residual add.
    // One thread per (channel c, batch row b), walking w = 0..W-1 with independent per-batch tail.
    const uint c = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    if (c >= uint(H) || b >= uint(B)) return;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (HAS_PREV) {
        h0 = tail[size_t(b) * tail_strides[0] + size_t(0) * tail_strides[1] + size_t(c) * tail_strides[2]];
        h1 = tail[size_t(b) * tail_strides[0] + size_t(1) * tail_strides[1] + size_t(c) * tail_strides[2]];
        h2 = tail[size_t(b) * tail_strides[0] + size_t(2) * tail_strides[1] + size_t(c) * tail_strides[2]];
    }
    const float w0 = conv_w[size_t(0) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w1 = conv_w[size_t(1) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w2 = conv_w[size_t(2) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w3 = conv_w[size_t(3) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float divisor = as_type<float>(uint(DIVISOR));

#if TREE_MODE
    float xrow[W];
    for (uint ww = 0u; ww < uint(W); ++ww) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        xrow[ww] = x3;
        taps[size_t(r) * uint(H) + c] = x3;
    }
    const float tprev[3] = {h0, h1, h2};
    const float cw_arr[4] = {w0, w1, w2, w3};
    for (uint ww = 0u; ww < uint(W); ++ww) {
        float cacc = 0.0f;
        for (uint t = 0u; t < 4u; ++t) {
            const uint lag = 3u - t;
            const int hidx = hist_idx[(size_t(b) * uint(W) + ww) * 4u + lag];
            const float hv = (hidx < 3) ? tprev[hidx] : xrow[hidx - 3];
            cacc += hv * cw_arr[t];
        }
        const T conv = static_cast<T>((xrow[ww] + cacc) / divisor);
        const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                                   + size_t(c) * partial_strides[2]];
        out[size_t(b * uint(W) + ww) * uint(H) + c] = static_cast<T>(pval + static_cast<float>(conv));
    }
#else
    for (uint ww = 0u; ww < uint(W); ++ww) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        const size_t out_idx = size_t(r) * uint(H) + c;
        taps[out_idx] = x3;

        float cacc = 0.0f;
        cacc += h0 * w0;
        cacc += h1 * w1;
        cacc += h2 * w2;
        cacc += x3 * w3;
        const T conv = static_cast<T>((x3 + cacc) / divisor);
        const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                                   + size_t(c) * partial_strides[2]];
        out[out_idx] = static_cast<T>(pval + static_cast<float>(conv));
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
#endif
"""


_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY = """
    // Row-parallel fused 8-way NVFP4/MXFP8 expert combine + 4-tap mlp_sconv + residual add.
    // Threadgroup handles 32 contiguous channels x W rows (32*W <= 256 threads; 288 TGs at
    // H=2304, B=4, W=4 -> 8x TG concurrency and 4x parallel expert combine):
    // Phase 1 computes all W rows' expert combine in parallel and stages x3 into TG mem;
    // Phase 2 computes all W rows' 4-tap static conv (linear or per-slot tree) + residual add.
    const uint tid = thread_position_in_threadgroup.x;
    const uint c_local = tid & 31u;
    const uint ww = tid >> 5;
    const uint c = threadgroup_position_in_grid.x * 32u + c_local;
    const uint b = threadgroup_position_in_grid.y;

    threadgroup float xs[W][32];

    const bool valid = (c < uint(H)) && (b < uint(B)) && (ww < uint(W));
    float x3 = 0.0f;
    if (valid) {
        const uint r = b * uint(W) + ww;
        float acc = 0.0f;
        for (uint k = 0u; k < uint(K); ++k) {
            const uint p = r * uint(K) + k;
            const float v = raw[size_t(p) * uint(H) + c];
            T qv;
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            qv = static_cast<T>(v * scale);
#else
            qv = static_cast<T>(v);
#endif
            const float term = static_cast<float>(qv) * prob[p];
            const float u = term + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        x3 = static_cast<float>(routed);
        taps[size_t(r) * uint(H) + c] = x3;
        xs[ww][c_local] = x3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;

    const float w0 = conv_w[size_t(0) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w1 = conv_w[size_t(1) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w2 = conv_w[size_t(2) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float w3 = conv_w[size_t(3) * conv_w_strides[0] + size_t(c) * conv_w_strides[1]];
    const float divisor = as_type<float>(uint(DIVISOR));

    float cacc = 0.0f;
#if TREE_MODE
    const float cw_arr[4] = {w0, w1, w2, w3};
    for (uint t = 0u; t < 4u; ++t) {
        const uint lag = 3u - t;
        const int hidx = hist_idx[(size_t(b) * uint(W) + ww) * 4u + lag];
        float hv;
        if (hidx < 3) {
            hv = HAS_PREV
                ? tail[size_t(b) * tail_strides[0] + size_t(hidx) * tail_strides[1] + size_t(c) * tail_strides[2]]
                : 0.0f;
        } else {
            hv = xs[uint(hidx - 3)][c_local];
        }
        cacc += hv * cw_arr[t];
    }
#else
    float h[3];
    for (uint t = 0u; t < 3u; ++t) {
        const uint idx = ww + t;
        if (idx < 3u) {
            h[t] = HAS_PREV
                ? tail[size_t(b) * tail_strides[0] + size_t(idx) * tail_strides[1] + size_t(c) * tail_strides[2]]
                : 0.0f;
        } else {
            h[t] = xs[idx - 3u][c_local];
        }
    }
    cacc += h[0] * w0;
    cacc += h[1] * w1;
    cacc += h[2] * w2;
    cacc += x3 * w3;
#endif
    const T conv = static_cast<T>((x3 + cacc) / divisor);
    const float pval = partial[size_t(b) * partial_strides[0] + size_t(ww) * partial_strides[1]
                               + size_t(c) * partial_strides[2]];
    const size_t out_idx = size_t(b * uint(W) + ww) * uint(H) + c;
    out[out_idx] = static_cast<T>(pval + static_cast<float>(conv));
"""


@lru_cache(maxsize=8)
def _batch_expert_combine_conv_kernel(fp4: bool, tree_mode: bool = False):
    inputs = [
        "raw",
        *(["mid_outer", "expert_outer"] if fp4 else []),
        "experts",
        "prob",
        "conv_w",
        "tail",
        "partial",
        *(["hist_idx"] if tree_mode else []),
    ]
    return launch_limits.kernel(
        name=f"mtplx_inkling_batch_{'tree_' if tree_mode else ''}expert_combine_conv_{'nvfp4' if fp4 else 'mxfp8'}",
        input_names=inputs,
        output_names=["out", "taps"],
        header=f"#define FP4 {int(fp4)}\n#define TREE_MODE {int(tree_mode)}\n",
        source=_BATCH_EXPERT_COMBINE_CONV_BODY,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=8)
def _batch_expert_combine_conv_rows_kernel(fp4: bool, tree_mode: bool = False):
    inputs = [
        "raw",
        *(["mid_outer", "expert_outer"] if fp4 else []),
        "experts",
        "prob",
        "conv_w",
        "tail",
        "partial",
        *(["hist_idx"] if tree_mode else []),
    ]
    return launch_limits.kernel(
        name=f"mtplx_inkling_batch_{'tree_' if tree_mode else ''}expert_combine_conv_rows_{'nvfp4' if fp4 else 'mxfp8'}",
        input_names=inputs,
        output_names=["out", "taps"],
        header=f"#define FP4 {int(fp4)}\n#define TREE_MODE {int(tree_mode)}\n",
        source=_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY,
        ensure_row_contiguous=False,
    )


def batch_expert_combine_conv(
    raw: mx.array,
    mid_outer: mx.array | None,
    expert_outer: mx.array | None,
    experts: mx.array,
    prob: mx.array,
    conv_w: mx.array,
    tail: mx.array | None,
    partial: mx.array,
    *,
    fp4: bool,
    top_k: int,
    dtype,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """Fused batched expert combine + ``mlp_sconv`` + residual add -> ``(out [B,W,H], taps [B,W,H])``."""
    B, W, H = int(partial.shape[0]), int(partial.shape[1]), int(partial.shape[2])
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    has_prev = tail is not None
    if gpu:
        tail_in = tail if has_prev else _dummy_f32_3d()
        inputs = [
            raw,
            *([mid_outer, expert_outer] if fp4 else []),
            experts,
            prob,
            conv_w,
            tail_in,
            partial,
        ]
        template = [
            ("T", dtype),
            ("B", B),
            ("W", W),
            ("H", H),
            ("K", int(top_k)),
            ("HAS_PREV", has_prev),
            ("DIVISOR", _conv_divisor_bits(int(conv_w.shape[0]), False)),
        ]
        if 1 <= W <= 8:
            cols = 32
            col_groups = -(-H // cols)
            tpg = cols * W
            out, taps = _batch_expert_combine_conv_rows_kernel(bool(fp4))(
                inputs=inputs,
                template=template,
                grid=(col_groups * tpg, B, 1),
                threadgroup=(tpg, 1, 1),
                output_shapes=[(B, W, H), (B, W, H)],
                output_dtypes=[dtype, mx.float32],
            )
            return out, taps
        out, taps = _batch_expert_combine_conv_kernel(bool(fp4))(
            inputs=inputs,
            template=template,
            grid=(H, B, 1),
            threadgroup=(min(64, H), 1, 1),
            output_shapes=[(B, W, H), (B, W, H)],
            output_dtypes=[dtype, mx.float32],
        )
        return out, taps

    # Exact CPU / reference path matching the compiled Metal kernels bit-tightly.
    M = B * W
    raw_k = raw.reshape(M, int(top_k), H)
    if fp4:
        scales = (mid_outer.reshape(M, int(top_k)) * expert_outer[experts.reshape(M, int(top_k))])[:, :, None]
        qv = (raw_k * scales).astype(dtype).astype(mx.float32)
    else:
        qv = raw_k.astype(dtype).astype(mx.float32)
    routed = mx.sum(qv * prob.reshape(M, int(top_k), 1), axis=1).astype(dtype).reshape(B, W, H)
    taps = routed.astype(mx.float32)
    out = batch_short_conv(
        routed,
        tail,
        conv_w,
        None,
        add=partial,
        out_dtype=dtype,
        use_metal=False,
    )
    return out, taps


def batch_tree_expert_combine_conv(
    raw: mx.array,
    mid_outer: mx.array | None,
    expert_outer: mx.array | None,
    experts: mx.array,
    prob: mx.array,
    conv_w: mx.array,
    tail: mx.array | None,
    partial: mx.array,
    hist_idx: mx.array,
    *,
    fp4: bool,
    top_k: int,
    dtype,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """Fused batched expert combine + tree-aware ``mlp_sconv`` + residual add."""
    B, W, H = int(partial.shape[0]), int(partial.shape[1]), int(partial.shape[2])
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    has_prev = tail is not None
    h_idx = mx.contiguous(
        hist_idx if hist_idx.dtype == mx.int32 else hist_idx.astype(mx.int32)
    )
    if gpu:
        tail_in = tail if has_prev else _dummy_f32_3d()
        inputs = [
            raw,
            *([mid_outer, expert_outer] if fp4 else []),
            experts,
            prob,
            conv_w,
            tail_in,
            partial,
            h_idx,
        ]
        template = [
            ("T", dtype),
            ("B", B),
            ("W", W),
            ("H", H),
            ("K", int(top_k)),
            ("HAS_PREV", has_prev),
            ("DIVISOR", _conv_divisor_bits(int(conv_w.shape[0]), False)),
        ]
        if 1 <= W <= 8:
            cols = 32
            col_groups = -(-H // cols)
            tpg = cols * W
            out, taps = _batch_expert_combine_conv_rows_kernel(bool(fp4), True)(
                inputs=inputs,
                template=template,
                grid=(col_groups * tpg, B, 1),
                threadgroup=(tpg, 1, 1),
                output_shapes=[(B, W, H), (B, W, H)],
                output_dtypes=[dtype, mx.float32],
            )
            return out, taps
        out, taps = _batch_expert_combine_conv_kernel(bool(fp4), True)(
            inputs=inputs,
            template=template,
            grid=(H, B, 1),
            threadgroup=(min(64, H), 1, 1),
            output_shapes=[(B, W, H), (B, W, H)],
            output_dtypes=[dtype, mx.float32],
        )
        return out, taps

    M = B * W
    raw_k = raw.reshape(M, int(top_k), H)
    if fp4:
        scales = (mid_outer.reshape(M, int(top_k)) * expert_outer[experts.reshape(M, int(top_k))])[:, :, None]
        qv = (raw_k * scales).astype(dtype).astype(mx.float32)
    else:
        qv = raw_k.astype(dtype).astype(mx.float32)
    routed = mx.sum(qv * prob.reshape(M, int(top_k), 1), axis=1).astype(dtype).reshape(B, W, H)
    taps = routed.astype(mx.float32)
    out = batch_tree_short_conv(
        routed,
        tail,
        conv_w,
        h_idx,
        None,
        add=partial,
        out_dtype=dtype,
        use_metal=False,
    )
    return out, taps


# ---------------------------------------------------------------------------
# 5. Compiled Metal Batched Ragged Conv Rollback (All 4 Slots in 1 Dispatch)
# ---------------------------------------------------------------------------

_BATCH_ROLLBACK_CONV_BODY = """
    // Single-dispatch ragged rollback of all 4 convolution tails of a visit across B rows.
    // For batch row b keeping k = kept[b] (1 <= k <= R) tokens, output slot s row r (0..KEEP-1)
    // picks logical position pos = k + r from [prev_s[b, 0..KEEP-1], x_s[b, 0..R-1]].
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint total_cols = uint(W0 + W1 + W2 + W3);
    if (b >= uint(B) || gid >= uint(KEEP) * total_cols) return;

    const uint r = gid / total_cols;
    const uint col_all = gid % total_cols;
#if TREE_MODE
    const uint pos = uint(tail_src[size_t(b) * uint(KEEP) + r]);
#else
    const uint k = uint(kept[size_t(b) * kept_strides[0]]);
    const uint pos = k + r;
#endif

    if (col_all < uint(W0)) {
        const uint c = col_all;
        const float val = (pos < uint(KEEP))
            ? (HAS_P0 ? p0[size_t(b) * p0_strides[0] + size_t(pos) * p0_strides[1] + size_t(c) * p0_strides[2]] : 0.0f)
            : static_cast<float>(x0[size_t(b) * x0_strides[0] + size_t(pos - uint(KEEP)) * x0_strides[1] + size_t(c) * x0_strides[2]]);
        o0[(size_t(b) * uint(KEEP) + r) * uint(W0) + c] = val;
    } else if (col_all < uint(W0 + W1)) {
        const uint c = col_all - uint(W0);
        const float val = (pos < uint(KEEP))
            ? (HAS_P1 ? p1[size_t(b) * p1_strides[0] + size_t(pos) * p1_strides[1] + size_t(c) * p1_strides[2]] : 0.0f)
            : static_cast<float>(x1[size_t(b) * x1_strides[0] + size_t(pos - uint(KEEP)) * x1_strides[1] + size_t(c) * x1_strides[2]]);
        o1[(size_t(b) * uint(KEEP) + r) * uint(W1) + c] = val;
    } else if (col_all < uint(W0 + W1 + W2)) {
        const uint c = col_all - uint(W0 + W1);
        const float val = (pos < uint(KEEP))
            ? (HAS_P2 ? p2[size_t(b) * p2_strides[0] + size_t(pos) * p2_strides[1] + size_t(c) * p2_strides[2]] : 0.0f)
            : static_cast<float>(x2[size_t(b) * x2_strides[0] + size_t(pos - uint(KEEP)) * x2_strides[1] + size_t(c) * x2_strides[2]]);
        o2[(size_t(b) * uint(KEEP) + r) * uint(W2) + c] = val;
    } else {
        const uint c = col_all - uint(W0 + W1 + W2);
        const float val = (pos < uint(KEEP))
            ? (HAS_P3 ? p3[size_t(b) * p3_strides[0] + size_t(pos) * p3_strides[1] + size_t(c) * p3_strides[2]] : 0.0f)
            : static_cast<float>(x3[size_t(b) * x3_strides[0] + size_t(pos - uint(KEEP)) * x3_strides[1] + size_t(c) * x3_strides[2]]);
        o3[(size_t(b) * uint(KEEP) + r) * uint(W3) + c] = val;
    }
"""


_BATCH_ROLLBACK_CONV_PAIR_BODY = """
    // Single-dispatch ragged rollback of two visits' 4 convolution tails (8 outputs total,
    // 30 Metal buffers <= 31). Prior tails ap0..3/bp0..3 and ax2/ax3/bx2/bx3 are row-contiguous;
    // ax0/ax1/bx0/bx1 and kept support strided views directly via *_strides.
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint a_cols = uint(AW0 + AW1 + AW2 + AW3);
    const uint b_cols = uint(BW0 + BW1 + BW2 + BW3);
    const uint total_cols = a_cols + b_cols;
    if (b >= uint(B) || gid >= uint(KEEP) * total_cols) return;

    const uint r = gid / total_cols;
    const uint col_all = gid % total_cols;
#if TREE_MODE
    const uint pos = uint(tail_src[size_t(b) * uint(KEEP) + r]);
#else
    const uint k = uint(kept[size_t(b) * kept_strides[0]]);
    const uint pos = k + r;
#endif

    if (col_all < a_cols) {
        if (col_all < uint(AW0)) {
            const uint c = col_all;
            const float val = (pos < uint(KEEP))
                ? ap0[(size_t(b) * uint(KEEP) + pos) * uint(AW0) + c]
                : static_cast<float>(ax0[size_t(b) * ax0_strides[0] + size_t(pos - uint(KEEP)) * ax0_strides[1] + size_t(c) * ax0_strides[2]]);
            ao0[(size_t(b) * uint(KEEP) + r) * uint(AW0) + c] = val;
        } else if (col_all < uint(AW0 + AW1)) {
            const uint c = col_all - uint(AW0);
            const float val = (pos < uint(KEEP))
                ? ap1[(size_t(b) * uint(KEEP) + pos) * uint(AW1) + c]
                : static_cast<float>(ax1[size_t(b) * ax1_strides[0] + size_t(pos - uint(KEEP)) * ax1_strides[1] + size_t(c) * ax1_strides[2]]);
            ao1[(size_t(b) * uint(KEEP) + r) * uint(AW1) + c] = val;
        } else if (col_all < uint(AW0 + AW1 + AW2)) {
            const uint c = col_all - uint(AW0 + AW1);
            const float val = (pos < uint(KEEP))
                ? ap2[(size_t(b) * uint(KEEP) + pos) * uint(AW2) + c]
                : static_cast<float>(ax2[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(AW2) + c]);
            ao2[(size_t(b) * uint(KEEP) + r) * uint(AW2) + c] = val;
        } else {
            const uint c = col_all - uint(AW0 + AW1 + AW2);
            const float val = (pos < uint(KEEP))
                ? ap3[(size_t(b) * uint(KEEP) + pos) * uint(AW3) + c]
                : static_cast<float>(ax3[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(AW3) + c]);
            ao3[(size_t(b) * uint(KEEP) + r) * uint(AW3) + c] = val;
        }
    } else {
        const uint bcol = col_all - a_cols;
        if (bcol < uint(BW0)) {
            const uint c = bcol;
            const float val = (pos < uint(KEEP))
                ? bp0[(size_t(b) * uint(KEEP) + pos) * uint(BW0) + c]
                : static_cast<float>(bx0[size_t(b) * bx0_strides[0] + size_t(pos - uint(KEEP)) * bx0_strides[1] + size_t(c) * bx0_strides[2]]);
            bo0[(size_t(b) * uint(KEEP) + r) * uint(BW0) + c] = val;
        } else if (bcol < uint(BW0 + BW1)) {
            const uint c = bcol - uint(BW0);
            const float val = (pos < uint(KEEP))
                ? bp1[(size_t(b) * uint(KEEP) + pos) * uint(BW1) + c]
                : static_cast<float>(bx1[size_t(b) * bx1_strides[0] + size_t(pos - uint(KEEP)) * bx1_strides[1] + size_t(c) * bx1_strides[2]]);
            bo1[(size_t(b) * uint(KEEP) + r) * uint(BW1) + c] = val;
        } else if (bcol < uint(BW0 + BW1 + BW2)) {
            const uint c = bcol - uint(BW0 + BW1);
            const float val = (pos < uint(KEEP))
                ? bp2[(size_t(b) * uint(KEEP) + pos) * uint(BW2) + c]
                : static_cast<float>(bx2[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(BW2) + c]);
            bo2[(size_t(b) * uint(KEEP) + r) * uint(BW2) + c] = val;
        } else {
            const uint c = bcol - uint(BW0 + BW1 + BW2);
            const float val = (pos < uint(KEEP))
                ? bp3[(size_t(b) * uint(KEEP) + pos) * uint(BW3) + c]
                : static_cast<float>(bx3[(size_t(b) * uint(W) + (pos - uint(KEEP))) * uint(BW3) + c]);
            bo3[(size_t(b) * uint(KEEP) + r) * uint(BW3) + c] = val;
        }
    }
"""


@lru_cache(maxsize=2)
def _batch_rollback_conv_kernel(tree_mode: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_batch_tree_rollback_conv" if tree_mode else "mtplx_inkling_batch_rollback_conv",
        input_names=[
            "p0", "p1", "p2", "p3", "x0", "x1", "x2", "x3",
            "tail_src" if tree_mode else "kept",
        ],
        output_names=["o0", "o1", "o2", "o3"],
        header=f"#define TREE_MODE {int(tree_mode)}\n",
        source=_BATCH_ROLLBACK_CONV_BODY,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _batch_rollback_conv_pair_kernel(tree_mode: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_batch_tree_rollback_conv_pair" if tree_mode else "mtplx_inkling_batch_rollback_conv_pair",
        input_names=[
            "ap0", "ap1", "ap2", "ap3", "ax0", "ax1", "ax2", "ax3",
            "bp0", "bp1", "bp2", "bp3", "bx0", "bx1", "bx2", "bx3",
            "tail_src" if tree_mode else "kept",
        ],
        output_names=["ao0", "ao1", "ao2", "ao3", "bo0", "bo1", "bo2", "bo3"],
        header=f"#define TREE_MODE {int(tree_mode)}\n",
        source=_BATCH_ROLLBACK_CONV_PAIR_BODY,
        ensure_row_contiguous=False,
    )


def batch_rollback_conv(
    prevs: list[mx.array | None],
    taps: tuple[mx.array, mx.array, mx.array, mx.array],
    kept_arr: mx.array,
    keep: int,
    *,
    use_metal: bool | None = None,
) -> list[mx.array]:
    """Commit/roll back all 4 short-convolution tails for ``B`` rows in one dispatch."""
    B = int(taps[0].shape[0])
    widths = [int(t.shape[2]) for t in taps]
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    if gpu and len(prevs) == 4 and len(taps) == 4:
        p_in = [p if p is not None else _dummy_f32_3d() for p in prevs]
        total_work = keep * sum(widths)
        tpg = min(256, total_work)
        outs = _batch_rollback_conv_kernel()(
            inputs=[*p_in, *taps, kept_arr],
            template=[
                ("B", B),
                ("KEEP", int(keep)),
                ("W0", widths[0]),
                ("W1", widths[1]),
                ("W2", widths[2]),
                ("W3", widths[3]),
                ("HAS_P0", prevs[0] is not None),
                ("HAS_P1", prevs[1] is not None),
                ("HAS_P2", prevs[2] is not None),
                ("HAS_P3", prevs[3] is not None),
            ],
            grid=(total_work, B, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(B, keep, w) for w in widths],
            output_dtypes=[mx.float32] * 4,
        )
        return list(outs)

    # Vectorized CPU fallback.
    kept_list = [int(k) for k in kept_arr.tolist()]
    uniform = len(set(kept_list)) == 1
    result = []
    for p, x, w in zip(prevs, taps, widths):
        pf = mx.zeros((B, keep, w), dtype=mx.float32) if p is None else p
        hist = mx.concatenate([pf, x.astype(mx.float32)], axis=1)
        if uniform:
            k0 = kept_list[0]
            result.append(hist[:, k0 : k0 + keep, :])
        else:
            idx = kept_arr[:, None] + mx.arange(keep, dtype=mx.int32)[None, :]
            result.append(mx.take_along_axis(hist, idx[:, :, None], axis=1))
    return result


def batch_rollback_conv_pair(
    prevs_a: list[mx.array],
    taps_a: tuple[mx.array, mx.array, mx.array, mx.array],
    prevs_b: list[mx.array],
    taps_b: tuple[mx.array, mx.array, mx.array, mx.array],
    kept_arr: mx.array,
    keep: int,
    *,
    use_metal: bool | None = None,
) -> tuple[list[mx.array], list[mx.array]]:
    """Commit/roll back 2 visits' 4 short-conv tails in 1 Metal dispatch (29 buffers <= 31).

    Requires contiguous ``prevs_a``, ``prevs_b``, ``taps_a[2:4]``, ``taps_b[2:4]``, and
    ``kept_arr``; ``taps_*[0:2]`` may be strided views (e.g. from joined QKV projections).
    """
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    if (
        gpu
        and len(prevs_a) == 4
        and len(taps_a) == 4
        and len(prevs_b) == 4
        and len(taps_b) == 4
        and all(p is not None for p in prevs_a)
        and all(p is not None for p in prevs_b)
    ):
        B = int(taps_a[0].shape[0])
        W = int(taps_a[0].shape[1])
        aw = [int(t.shape[2]) for t in taps_a]
        bw = [int(t.shape[2]) for t in taps_b]
        total_work = int(keep) * (sum(aw) + sum(bw))
        tpg = min(256, total_work)
        outs = _batch_rollback_conv_pair_kernel()(
            inputs=[*prevs_a, *taps_a, *prevs_b, *taps_b, kept_arr],
            template=[
                ("B", B),
                ("W", W),
                ("KEEP", int(keep)),
                ("AW0", aw[0]),
                ("AW1", aw[1]),
                ("AW2", aw[2]),
                ("AW3", aw[3]),
                ("BW0", bw[0]),
                ("BW1", bw[1]),
                ("BW2", bw[2]),
                ("BW3", bw[3]),
            ],
            grid=(total_work, B, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[*[(B, keep, w) for w in aw], *[(B, keep, w) for w in bw]],
            output_dtypes=[mx.float32] * 8,
        )
        return list(outs[:4]), list(outs[4:])

    return (
        batch_rollback_conv(prevs_a, taps_a, kept_arr, keep, use_metal=gpu),
        batch_rollback_conv(prevs_b, taps_b, kept_arr, keep, use_metal=gpu),
    )


def batch_tree_rollback_conv(
    prevs: list[mx.array | None],
    taps: tuple[mx.array, mx.array, mx.array, mx.array],
    tail_src: mx.array,
    keep: int,
    *,
    use_metal: bool | None = None,
) -> list[mx.array]:
    """Commit/roll back all 4 short-conv tails along arbitrary tree paths in 1 dispatch.

    ``tail_src`` has shape ``[B, keep]`` (int32) with indices into
    ``[prev[b, 0..keep-1], tap[b, 0..W-1]]``.
    """
    B = int(taps[0].shape[0])
    widths = [int(t.shape[2]) for t in taps]
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    idx_mx = mx.contiguous(
        tail_src if tail_src.dtype == mx.int32 else tail_src.astype(mx.int32)
    )
    if gpu and len(prevs) == 4 and len(taps) == 4:
        p_in = [p if p is not None else _dummy_f32_3d() for p in prevs]
        total_work = keep * sum(widths)
        tpg = min(256, total_work)
        outs = _batch_rollback_conv_kernel(True)(
            inputs=[*p_in, *taps, idx_mx],
            template=[
                ("B", B),
                ("KEEP", int(keep)),
                ("W0", widths[0]),
                ("W1", widths[1]),
                ("W2", widths[2]),
                ("W3", widths[3]),
                ("HAS_P0", prevs[0] is not None),
                ("HAS_P1", prevs[1] is not None),
                ("HAS_P2", prevs[2] is not None),
                ("HAS_P3", prevs[3] is not None),
            ],
            grid=(total_work, B, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(B, keep, w) for w in widths],
            output_dtypes=[mx.float32] * 4,
        )
        return list(outs)

    result = []
    for p, x, w in zip(prevs, taps, widths):
        pf = mx.zeros((B, keep, w), dtype=mx.float32) if p is None else p.astype(mx.float32)
        hist = mx.concatenate([pf, x.astype(mx.float32)], axis=1)
        result.append(mx.take_along_axis(hist, idx_mx[:, :, None], axis=1))
    return result


def batch_tree_rollback_conv_pair(
    prevs_a: list[mx.array],
    taps_a: tuple[mx.array, mx.array, mx.array, mx.array],
    prevs_b: list[mx.array],
    taps_b: tuple[mx.array, mx.array, mx.array, mx.array],
    tail_src: mx.array,
    keep: int,
    *,
    use_metal: bool | None = None,
) -> tuple[list[mx.array], list[mx.array]]:
    """Commit/roll back 2 visits' 4 tree short-conv tails in 1 Metal dispatch (29 buffers <= 31)."""
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    idx_mx = mx.contiguous(
        tail_src if tail_src.dtype == mx.int32 else tail_src.astype(mx.int32)
    )
    if (
        gpu
        and len(prevs_a) == 4
        and len(taps_a) == 4
        and len(prevs_b) == 4
        and len(taps_b) == 4
        and all(p is not None for p in prevs_a)
        and all(p is not None for p in prevs_b)
    ):
        B = int(taps_a[0].shape[0])
        W = int(taps_a[0].shape[1])
        aw = [int(t.shape[2]) for t in taps_a]
        bw = [int(t.shape[2]) for t in taps_b]
        total_work = int(keep) * (sum(aw) + sum(bw))
        tpg = min(256, total_work)
        outs = _batch_rollback_conv_pair_kernel(True)(
            inputs=[*prevs_a, *taps_a, *prevs_b, *taps_b, idx_mx],
            template=[
                ("B", B),
                ("W", W),
                ("KEEP", int(keep)),
                ("AW0", aw[0]),
                ("AW1", aw[1]),
                ("AW2", aw[2]),
                ("AW3", aw[3]),
                ("BW0", bw[0]),
                ("BW1", bw[1]),
                ("BW2", bw[2]),
                ("BW3", bw[3]),
            ],
            grid=(total_work, B, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[*[(B, keep, w) for w in aw], *[(B, keep, w) for w in bw]],
            output_dtypes=[mx.float32] * 8,
        )
        return list(outs[:4]), list(outs[4:])

    return (
        batch_tree_rollback_conv(prevs_a, taps_a, idx_mx, keep, use_metal=gpu),
        batch_tree_rollback_conv(prevs_b, taps_b, idx_mx, keep, use_metal=gpu),
    )


# ---------------------------------------------------------------------------
# 6. Compiled Metal Batched Markov Drafter Kernels (RNN Step + Q8 SLC Fold)
# ---------------------------------------------------------------------------

_BATCH_MARKOV_RNN_HEADER = """
inline float bm_sigmoid(float z) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    return (z < 0.0f) ? y : (1.0f - y);
}
"""

_BATCH_MARKOV_RNN_BODY = """
    // Batched 1-launch Markov RNN step across B rows:
    // Gathers table[prev[b]], multiplies stored 16-bit/32-bit rnn_w[:, :2*R] in FP32,
    // adds cond[b], and computes gate/cand/state_out/signal for all B rows in parallel.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint j = threadgroup_position_in_grid.x * 8u + sg;
    const uint b = threadgroup_position_in_grid.y;
    if (b >= uint(B)) return;

    threadgroup float xbuf[2 * R];
    const size_t tok = size_t(prev[b]);
    const size_t sb = size_t(b) * uint(R);
    for (uint c = tid; c < uint(2 * R); c += 256u) {
        xbuf[c] = (c < uint(R))
            ? static_cast<float>(state[sb + c])
            : static_cast<float>(table[tok * uint(R) + (c - uint(R))]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= uint(R)) return;

    const device WT* wg = rnn_w + size_t(j) * uint(W_STRIDE);
    const device WT* wc = rnn_w + size_t(uint(R) + j) * uint(W_STRIDE);
    const device WT* wo = rnn_w + size_t(2u * uint(R) + j) * uint(W_STRIDE);
    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    for (uint c = lane; c < uint(2 * R); c += 32u) {
        const float xv = xbuf[c];
        dg = metal::fma(static_cast<float>(wg[c]), xv, dg);
        dc = metal::fma(static_cast<float>(wc[c]), xv, dc);
        do_ = metal::fma(static_cast<float>(wo[c]), xv, do_);
    }
    dg = simd_sum(dg);
    dc = simd_sum(dc);
    do_ = simd_sum(do_);
    if (lane == 0u) {
        const size_t c_row = size_t(b) * cond_strides[0];
        const size_t c_col = size_t(cond_strides[1]);
        const T ug = static_cast<T>(dg + cond[c_row + size_t(j) * c_col]);
        const T uc = static_cast<T>(dc + cond[c_row + size_t(uint(R) + j) * c_col]);
        const T uo = static_cast<T>(do_ + cond[c_row + size_t(2u * uint(R) + j) * c_col]);
        const T gate = static_cast<T>(bm_sigmoid(static_cast<float>(ug)));
        const T cand = static_cast<T>(metal::precise::tanh(static_cast<float>(uc)));
        const T st = state[sb + j];
        const T one = static_cast<T>(1.0f);
        state_out[sb + j] = static_cast<T>(gate * st + (one - gate) * cand);
        signal[sb + j] = static_cast<T>(metal::precise::tanh(static_cast<float>(uo)));
    }
"""

_BATCH_MARKOV_FOLD_Q8_BODY = """
    // Batched 1-launch SLC-resident Q8 (g64) Markov fold + fbias + base_step add:
    // Reads the 54.4 MB Q8 codes/scales/biases ONCE across all B rows (1 <= B <= 8).
    // Supports strided base_rows (e.g. base[:, i]) directly via base_rows_strides.
    // 4 simdgroups (128 threads) per threadgroup; each simdgroup computes NR=4 vocab rows.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint v0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;

    constexpr uint BLKS = uint(R) / 256u;
    constexpr uint WORDS_ROW = uint(R) / 4u;
    constexpr uint GROUPS_ROW = uint(R) / 64u;

    threadgroup float sig_smem[B * R];
    for (uint idx = tid; idx < uint(B * R); idx += 128u) {
        const uint sb_ = idx / uint(R);
        const uint sc_ = idx % uint(R);
        sig_smem[idx] = static_cast<float>(
            signal[size_t(sb_) * signal_strides[0] + size_t(sc_) * signal_strides[1]]
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float xsum[B][BLKS];
    for (uint b = 0u; b < uint(B); ++b) {
        for (uint blk = 0u; blk < BLKS; ++blk) {
            const uint base_c = b * uint(R) + blk * 256u + lane * 8u;
            float s = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                s += sig_smem[base_c + e];
            }
            xsum[b][blk] = s;
        }
    }

    const uint g_off = lane >> 3;
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint v = v0 + rr;
        if (v >= uint(V)) break;
        const device uint* wrow = codes + size_t(v) * WORDS_ROW;
        const device ST* srow = scales + size_t(v) * GROUPS_ROW;
        const device ST* brow = biases + size_t(v) * GROUPS_ROW;

        float acc[B];
        for (uint b = 0u; b < uint(B); ++b) acc[b] = 0.0f;

        for (uint blk = 0u; blk < BLKS; ++blk) {
            const uint2 w = *reinterpret_cast<const device uint2*>(wrow + blk * 64u + lane * 2u);
            const uint gi = blk * 4u + g_off;
            const float sc = static_cast<float>(srow[gi]);
            const float bi = static_cast<float>(brow[gi]);
            const float w0 = float(w.x & 0xFFu);
            const float w1 = float((w.x >> 8) & 0xFFu);
            const float w2 = float((w.x >> 16) & 0xFFu);
            const float w3 = float(w.x >> 24);
            const float w4 = float(w.y & 0xFFu);
            const float w5 = float((w.y >> 8) & 0xFFu);
            const float w6 = float((w.y >> 16) & 0xFFu);
            const float w7 = float(w.y >> 24);
            for (uint b = 0u; b < uint(B); ++b) {
                const uint base_c = b * uint(R) + blk * 256u + lane * 8u;
                float qdot = sig_smem[base_c + 0u] * w0;
                qdot = metal::fma(sig_smem[base_c + 1u], w1, qdot);
                qdot = metal::fma(sig_smem[base_c + 2u], w2, qdot);
                qdot = metal::fma(sig_smem[base_c + 3u], w3, qdot);
                qdot = metal::fma(sig_smem[base_c + 4u], w4, qdot);
                qdot = metal::fma(sig_smem[base_c + 5u], w5, qdot);
                qdot = metal::fma(sig_smem[base_c + 6u], w6, qdot);
                qdot = metal::fma(sig_smem[base_c + 7u], w7, qdot);
                acc[b] += metal::fma(sc, qdot, bi * xsum[b][blk]);
            }
        }

        const float fb_v = static_cast<float>(fbias[v]);
        for (uint b = 0u; b < uint(B); ++b) {
            const float total = simd_sum(acc[b]);
            if (lane == 0u) {
                const size_t b_idx = size_t(b) * base_rows_strides[0] + size_t(v) * base_rows_strides[1];
                const size_t out_idx = size_t(b) * uint(V) + v;
                out[out_idx] = static_cast<OT>(static_cast<float>(base_rows[b_idx]) + (fb_v + total));
            }
        }
    }
"""


@lru_cache(maxsize=1)
def _batch_markov_kernels():
    rnn = launch_limits.kernel(
        name="mtplx_inkling_batch_markov_rnn_step",
        input_names=["state", "table", "prev", "rnn_w", "cond"],
        output_names=["state_out", "signal"],
        header=_BATCH_MARKOV_RNN_HEADER,
        source=_BATCH_MARKOV_RNN_BODY,
        ensure_row_contiguous=False,
    )
    fold_q8 = launch_limits.kernel(
        name="mtplx_inkling_batch_markov_fold_q8_add",
        input_names=["signal", "base_rows", "codes", "scales", "biases", "fbias"],
        output_names=["out"],
        source=_BATCH_MARKOV_FOLD_Q8_BODY,
        ensure_row_contiguous=False,
    )
    return rnn, fold_q8


def batch_markov_rnn_step(
    state: mx.array,
    table: mx.array,
    prev: mx.array,
    rnn_w: mx.array,
    cond: mx.array,
    *,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array] | None:
    """1-launch batched Markov RNN step for ``[B, R]``, or ``None`` if unserved."""
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    B, rank = int(state.shape[0]), int(state.shape[1])
    if (
        not gpu
        or state.dtype not in _STREAM_DTYPES
        or table.dtype != state.dtype
        or rnn_w.dtype not in (*_STREAM_DTYPES, mx.float32)
        or cond.dtype != mx.float32
        or rank % 8
        or rank > 1024
        or B < 1
    ):
        return None
    w_stride = int(rnn_w.shape[1])
    tgs = -(-rank // 8)
    cond_2d = cond if cond.shape == (B, 3 * rank) else cond.reshape(B, 3 * rank)
    prev_1d = prev.astype(mx.int32)
    if prev_1d.shape != (B,):
        prev_1d = prev_1d.reshape(B)
    state_out, signal = _batch_markov_kernels()[0](
        inputs=[
            mx.contiguous(state),
            table,
            mx.contiguous(prev_1d),
            rnn_w,
            cond_2d,
        ],
        template=[
            ("T", state.dtype),
            ("WT", rnn_w.dtype),
            ("B", B),
            ("R", rank),
            ("W_STRIDE", w_stride),
        ],
        grid=(tgs * 256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, rank), (B, rank)],
        output_dtypes=[state.dtype, state.dtype],
    )
    return state_out, signal


def batch_markov_fold_q8_add(
    signal: mx.array,
    base_rows: mx.array,
    fq: AffineWeight,
    fb: mx.array,
    *,
    use_metal: bool | None = None,
) -> mx.array | None:
    """1-launch batched Q8 g64 Markov fold + bias + base add reading codes once across ``B`` rows."""
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    B, rank = int(signal.shape[0]), int(signal.shape[1])
    vocab = int(base_rows.shape[-1])
    out_dtype = base_rows.dtype
    if (
        not gpu
        or not (1 <= B <= 8)
        or rank % 256
        or rank > 1024
        or B * rank > 4096
        or signal.dtype not in _STREAM_DTYPES
        or out_dtype not in (*_STREAM_DTYPES, mx.float32)
        or fq.bits != 8
        or fq.group_size != 64
        or int(fq.codes.shape[0]) != vocab
        or int(fb.shape[0]) != vocab
    ):
        return None
    tgs = -(-vocab // 16)
    (out,) = _batch_markov_kernels()[1](
        inputs=[signal, base_rows, fq.codes, fq.scales, fq.biases, fb],
        template=[
            ("ST", fq.scales.dtype),
            ("OT", out_dtype),
            ("B", B),
            ("R", rank),
            ("V", vocab),
        ],
        grid=(tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, vocab)],
        output_dtypes=[out_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 6b. Compiled Metal Skinny BF16/FP16 Linear Projection (13 <= M <= 32)
# ---------------------------------------------------------------------------

_BATCH_SKINNY_LINEAR_HEADER = """
inline void bsl_load4(const device half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const device half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}
inline void bsl_load4(const device bfloat16_t* ptr, thread float* out) {
    const ushort4 v_ = *reinterpret_cast<const device ushort4*>(ptr);
    out[0] = as_type<float>(uint(v_.x) << 16);
    out[1] = as_type<float>(uint(v_.y) << 16);
    out[2] = as_type<float>(uint(v_.z) << 16);
    out[3] = as_type<float>(uint(v_.w) << 16);
}
"""

_BATCH_SKINNY_LINEAR_BODY = """
    // Single-launch register-tiled BF16/FP16 projection out[M, N] = x[M, K] @ w[N, K]^T
    // tailored to 13 <= M <= 32 (eliminates the 64-row NAX tile cliff at M=16):
    // 4 simdgroups (128 threads) per TG, 2 output rows per simdgroup (8 outputs/TG),
    // RCH = M for M <= 16 (single weight pass) and RCH = ceil(M / 2) for 17 <= M <= 32.
    const uint group = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first = group * 8u + sg * 2u;
    const uint N = uint(w_shape[0]);
    const uint K = uint(w_shape[1]);
    if (first >= N) return;
    const bool has_second = (first + 1u) < N;

    const device T* w0 = w + size_t(first) * size_t(K);
    const device T* w1 = has_second ? (w0 + size_t(K)) : w0;

    for (uint r0 = 0u; r0 < uint(M); r0 += uint(RCH)) {
        float sum0[RCH];
        float sum1[RCH];
        for (uint r = 0u; r < uint(RCH); ++r) {
            sum0[r] = 0.0f;
            sum1[r] = 0.0f;
        }
        for (uint col = 4u * lane; col < K; col += 128u) {
            float wt0[4];
            float wt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bsl_load4(w0 + col, wt0);
            if (has_second) {
                bsl_load4(w1 + col, wt1);
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const uint row = (r0 + r < uint(M)) ? (r0 + r) : (uint(M) - 1u);
                float xv[4];
                bsl_load4(x + size_t(row) * size_t(K) + col, xv);
                sum0[r] = metal::fma(wt0[0], xv[0], sum0[r]);
                sum0[r] = metal::fma(wt0[1], xv[1], sum0[r]);
                sum0[r] = metal::fma(wt0[2], xv[2], sum0[r]);
                sum0[r] = metal::fma(wt0[3], xv[3], sum0[r]);
                if (has_second) {
                    sum1[r] = metal::fma(wt1[0], xv[0], sum1[r]);
                    sum1[r] = metal::fma(wt1[1], xv[1], sum1[r]);
                    sum1[r] = metal::fma(wt1[2], xv[2], sum1[r]);
                    sum1[r] = metal::fma(wt1[3], xv[3], sum1[r]);
                }
            }
        }
        for (uint r = 0u; r < uint(RCH); ++r) {
            const float tot0 = simd_sum(sum0[r]);
            const float tot1 = has_second ? simd_sum(sum1[r]) : 0.0f;
            if (lane == 0u && (r0 + r) < uint(M)) {
                const size_t base = size_t(r0 + r) * size_t(N) + size_t(first);
                out[base] = static_cast<T>(tot0);
                if (has_second) {
                    out[base + 1u] = static_cast<T>(tot1);
                }
            }
        }
    }
"""


@lru_cache(maxsize=1)
def _batch_skinny_linear_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_batch_skinny_linear",
        input_names=["x", "w"],
        output_names=["out"],
        header=_BATCH_SKINNY_LINEAR_HEADER,
        source=_BATCH_SKINNY_LINEAR_BODY,
        ensure_row_contiguous=True,
    )


def batch_skinny_linear(
    x: mx.array,
    weight,
    *,
    use_metal: bool | None = None,
) -> mx.array:
    """Single-launch register-tiled BF16/FP16 linear projection for ``13 <= M <= 32``.

    Eliminates MLX's ``steel_gemm_fused_nax_bm64_bn128`` 64-row tile waste at ``M = 16``
    (``B=4, W=4``) by reading the weight matrix once for ``M <= 16`` (``RCH = M``) or
    twice for ``17 <= M <= 32`` (``RCH = ceil(M / 2)``). Falls back cleanly to
    ``stock_linear`` for ``AffineWeight``, CPU, disabled env switch, or shapes outside
    the skinny band.
    """
    if isinstance(weight, AffineWeight) or not isinstance(weight, mx.array) or weight.ndim != 2:
        return stock_linear(x, weight)
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    if not gpu or not batch_skinny_linear_enabled():
        return stock_linear(x, weight)
    if x.dtype not in _STREAM_DTYPES or weight.dtype != x.dtype:
        return stock_linear(x, weight)
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N < 64 or K < 4 or (K % 4) != 0 or int(x.shape[-1]) != K:
        return stock_linear(x, weight)
    M = x.size // K
    if not (_SKINNY_LINEAR_MIN_M <= M <= _SKINNY_LINEAR_MAX_M):
        return stock_linear(x, weight)
    rch = M if M <= 16 else ((M + 1) // 2)
    x2d = x.reshape(M, K)
    groups = -(-N // 8)
    (out,) = _batch_skinny_linear_kernel()(
        inputs=[x2d, weight],
        template=[("T", x.dtype), ("M", M), ("RCH", rch)],
        grid=(groups * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(*x.shape[:-1], N)


# ---------------------------------------------------------------------------
# 6c. Compiled Metal Single-Dispatch Fused Stage A (Project + K/V Conv + Heads)
# ---------------------------------------------------------------------------

_BATCH_PROJECT_BASE_HEADER = """
inline void bp_load4(const device half* ptr, thread float* out) {
    const half4 h_ = *reinterpret_cast<const device half4*>(ptr);
    out[0] = static_cast<float>(h_.x);
    out[1] = static_cast<float>(h_.y);
    out[2] = static_cast<float>(h_.z);
    out[3] = static_cast<float>(h_.w);
}
inline void bp_load4(const device bfloat16_t* ptr, thread float* out) {
    const ushort4 v_ = *reinterpret_cast<const device ushort4*>(ptr);
    out[0] = as_type<float>(uint(v_.x) << 16);
    out[1] = as_type<float>(uint(v_.y) << 16);
    out[2] = as_type<float>(uint(v_.z) << 16);
    out[3] = as_type<float>(uint(v_.w) << 16);
}
"""

_BATCH_PROJECT_AFFINE_HELPERS = """
template <typename H>
inline float bp_lane_take(const thread float* xv, thread float* xt, uint bits) {
    H v[8];
    for (uint t = 0u; t < 8u; ++t) v[t] = static_cast<H>(xv[t]);
    return (bits == 4u) ? affine_lane::take<8, 4>(v, xt) : affine_lane::take<8, 8>(v, xt);
}
inline void bp_lane_unpack(const device uint32_t* words, thread float* wf, uint bits) {
    if (bits == 4u) {
        affine_lane::unpack<8, 4>(words, wf);
    } else {
        affine_lane::unpack<8, 8>(words, wf);
    }
}
inline float bp_lane_term(const thread float* xt, const thread float* wf, float scale, float bias,
                          float tot, uint bits) {
    return (bits == 4u) ? affine_lane::term<8, 4>(xt, wf, scale, bias, tot)
                        : affine_lane::term<8, 8>(xt, wf, scale, bias, tot);
}
"""

_BATCH_PROJECT_BODY = """
    // Single-dispatch fused batched Stage A2+A3+A4 across B*W = M rows (1 <= M <= 32):
    // Projects Q/Rel/sink (QH units), K/+taps (KH units), V/+taps (KH units), and Gate
    // (GN/GROWS units) using 2 output rows/simdgroup and RCH = M (for M <= 16, 1x weight
    // read, 32 acc regs/thread, 0 spills), then runs per-batch isolated K/V 4-tap short
    // conv, Q/Rel/K L2 clips, per-batch global tau, V RMS norm, and direct [B,KH,W,HD] KV write.
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NSG = 8u;
    constexpr uint OQ = uint(HD + RD + 1);
    constexpr uint OK = uint(HD + TAPS);
    constexpr uint OUTS = (OQ > OK ? OQ : OK) * uint(M);
    constexpr uint DPL = uint(HD) / 32u;

    threadgroup float outs[OUTS];

    uint kind, h;
    if (tg < uint(QH)) { kind = 0u; h = tg; }
    else if (tg < uint(QH + KH)) { kind = 1u; h = tg - uint(QH); }
    else if (tg < uint(QH + 2 * KH)) { kind = 2u; h = tg - uint(QH + KH); }
    else { kind = 3u; h = tg - uint(QH + 2 * KH); }

    const device T16* xsrc = (kind == 1u) ? xk : ((kind == 2u) ? xv : xq);
    const uint nblocks = (kind == 0u) ? (uint(HD + RD) / 2u)
                       : ((kind == 3u) ? (uint(GROWS) / 2u) : (uint(HD) / 2u));

    for (uint blk = sg; blk < nblocks; blk += NSG) {
        uint m0 = 0u, slot = 0u;
#if AFFINE
        const device uchar* mat = reinterpret_cast<const device uchar*>(wq);
        uint bits = 16u, gsize = 64u;
        const device T16* scl = sb;
        const device T16* bia = sb;
        if (kind == 0u) {
            if (blk < uint(HD) / 2u) {
                mat = reinterpret_cast<const device uchar*>(wq);
                bits = uint(QB); gsize = uint(QG);
                scl = sb + size_t(QSO);
                bia = scl + size_t(QH * HD) * (uint(D) / uint(QG));
                m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
            } else {
                const uint rblk = blk - uint(HD) / 2u;
                mat = reinterpret_cast<const device uchar*>(wr);
                bits = uint(RB); gsize = uint(RG);
                scl = sb + size_t(RSO);
                bia = scl + size_t(QH * RD) * (uint(D) / uint(RG));
                m0 = h * uint(RD) + 2u * rblk; slot = uint(HD) + 2u * rblk;
            }
        } else if (kind == 1u) {
            mat = reinterpret_cast<const device uchar*>(wk);
            bits = uint(KB); gsize = uint(KG);
            scl = sb + size_t(KSO);
            bia = scl + size_t(KN) * (uint(D) / uint(KG));
            m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else if (kind == 2u) {
            mat = reinterpret_cast<const device uchar*>(wv);
            bits = uint(VB); gsize = uint(VG);
            scl = sb + size_t(VSO);
            bia = scl + size_t(KN) * (uint(D) / uint(VG));
            m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else {
            mat = reinterpret_cast<const device uchar*>(wg);
            bits = uint(GB); gsize = uint(GG);
            scl = sb + size_t(GSO);
            bia = scl + size_t(GN) * (uint(D) / uint(GG));
            m0 = h * uint(GROWS) + 2u * blk; slot = 0u;
        }
        if (bits != 16u) {
            const device uint32_t* cw = reinterpret_cast<const device uint32_t*>(mat);
            const uint wpr = uint(D) * bits / 32u;
            const uint gpr = uint(D) / gsize;
            for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
                float acc0[RCH];
                float acc1[RCH];
                for (uint r = 0u; r < uint(RCH); ++r) {
                    acc0[r] = 0.0f;
                    acc1[r] = 0.0f;
                }
                for (uint blk256 = 0u; blk256 < uint(D) / 256u; ++blk256) {
                    const uint col = blk256 * 256u + lane * 8u;
                    const uint gidx = col / gsize;
                    const float sc0 = static_cast<float>(scl[size_t(m0) * gpr + gidx]);
                    const float bi0 = static_cast<float>(bia[size_t(m0) * gpr + gidx]);
                    const float sc1 = static_cast<float>(scl[size_t(m0 + 1u) * gpr + gidx]);
                    const float bi1 = static_cast<float>(bia[size_t(m0 + 1u) * gpr + gidx]);
                    float wf0[8], wf1[8];
                    bp_lane_unpack(cw + size_t(m0) * wpr + col * bits / 32u, wf0, bits);
                    bp_lane_unpack(cw + size_t(m0 + 1u) * wpr + col * bits / 32u, wf1, bits);
                    for (uint r = 0u; r < uint(RCH); ++r) {
                        const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                        float xv8[8];
                        bp_load4(xsrc + size_t(row) * uint(D) + col, xv8);
                        bp_load4(xsrc + size_t(row) * uint(D) + col + 4u, xv8 + 4u);
                        float xt[8];
                        const float tot = bp_lane_take<T16>(xv8, xt, bits);
                        acc0[r] += bp_lane_term(xt, wf0, sc0, bi0, tot, bits);
                        acc1[r] += bp_lane_term(xt, wf1, sc1, bi1, tot, bits);
                    }
                }
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const float t0 = simd_sum(acc0[r]);
                    const float t1 = simd_sum(acc1[r]);
                    if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                        const uint row = rc + r;
                        const T16 y0 = static_cast<T16>(t0);
                        const T16 y1 = static_cast<T16>(t1);
                        if (kind == 3u) {
                            const size_t gbase = size_t(row) * uint(GN) + m0;
                            gate_out[gbase] = y0;
                            gate_out[gbase + 1u] = y1;
                        } else {
                            const uint stride = (kind == 0u) ? OQ : OK;
                            outs[row * stride + slot] = static_cast<float>(y0);
                            outs[row * stride + slot + 1u] = static_cast<float>(y1);
                        }
                    }
                }
            }
            continue;
        }
        const device T16* w0 = reinterpret_cast<const device T16*>(mat) + size_t(m0) * uint(D);
        const device T16* w1 = w0 + uint(D);
#else
        const device T16* mat;
        if (kind == 0u) {
            if (blk < uint(HD) / 2u) {
                mat = wq; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
            } else {
                const uint rblk = blk - uint(HD) / 2u;
                mat = wr; m0 = h * uint(RD) + 2u * rblk; slot = uint(HD) + 2u * rblk;
            }
        } else if (kind == 1u) {
            mat = wk; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else if (kind == 2u) {
            mat = wv; m0 = h * uint(HD) + 2u * blk; slot = 2u * blk;
        } else {
            mat = wg; m0 = h * uint(GROWS) + 2u * blk; slot = 0u;
        }
        const device T16* w0 = mat + size_t(m0) * uint(D);
        const device T16* w1 = w0 + uint(D);
#endif
        for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
            float acc0[RCH];
            float acc1[RCH];
            for (uint r = 0u; r < uint(RCH); ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
            for (uint col = 4u * lane; col < uint(D); col += 128u) {
                float wt0[4], wt1[4];
                bp_load4(w0 + col, wt0);
                bp_load4(w1 + col, wt1);
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                    float xv4[4];
                    bp_load4(xsrc + size_t(row) * uint(D) + col, xv4);
                    acc0[r] = metal::fma(wt0[0], xv4[0], acc0[r]);
                    acc0[r] = metal::fma(wt0[1], xv4[1], acc0[r]);
                    acc0[r] = metal::fma(wt0[2], xv4[2], acc0[r]);
                    acc0[r] = metal::fma(wt0[3], xv4[3], acc0[r]);
                    acc1[r] = metal::fma(wt1[0], xv4[0], acc1[r]);
                    acc1[r] = metal::fma(wt1[1], xv4[1], acc1[r]);
                    acc1[r] = metal::fma(wt1[2], xv4[2], acc1[r]);
                    acc1[r] = metal::fma(wt1[3], xv4[3], acc1[r]);
                }
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const float t0 = simd_sum(acc0[r]);
                const float t1 = simd_sum(acc1[r]);
                if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                    const uint row = rc + r;
                    const T16 y0 = static_cast<T16>(t0);
                    const T16 y1 = static_cast<T16>(t1);
                    if (kind == 3u) {
                        const size_t gbase = size_t(row) * uint(GN) + m0;
                        gate_out[gbase] = y0;
                        gate_out[gbase + 1u] = y1;
                    } else {
                        const uint stride = (kind == 0u) ? OQ : OK;
                        outs[row * stride + slot] = static_cast<float>(y0);
                        outs[row * stride + slot + 1u] = static_cast<float>(y1);
                    }
                }
            }
        }
    }

    // Sink row (query units, sg == NSG - 1) and dynamic conv taps (global K/V units, sg < TAPS).
    const bool do_sink = (kind == 0u && sg == NSG - 1u);
    const bool do_tap = ((kind == 1u || kind == 2u) && TAPS > 0 && sg < uint(TAPS));
    if (do_sink || do_tap) {
        const device T16* bm = do_sink
            ? (wsink + size_t(h) * uint(D))
            : ((kind == 1u ? wkt : wvt) + size_t(h * uint(TAPS) + sg) * uint(D));
        for (uint rc = 0u; rc < uint(M); rc += uint(RCH)) {
            float sacc[RCH];
            for (uint r = 0u; r < uint(RCH); ++r) sacc[r] = 0.0f;
            for (uint col = 4u * lane; col < uint(D); col += 128u) {
                float wt[4];
                bp_load4(bm + col, wt);
                for (uint r = 0u; r < uint(RCH); ++r) {
                    const uint row = FULL_CHUNK ? (rc + r) : ((rc + r < uint(M)) ? (rc + r) : (uint(M) - 1u));
                    float xv4[4];
                    bp_load4(xsrc + size_t(row) * uint(D) + col, xv4);
                    sacc[r] = metal::fma(wt[0], xv4[0], sacc[r]);
                    sacc[r] = metal::fma(wt[1], xv4[1], sacc[r]);
                    sacc[r] = metal::fma(wt[2], xv4[2], sacc[r]);
                    sacc[r] = metal::fma(wt[3], xv4[3], sacc[r]);
                }
            }
            for (uint r = 0u; r < uint(RCH); ++r) {
                const float tot = simd_sum(sacc[r]);
                if (lane == 0u && (FULL_CHUNK || (rc + r) < uint(M))) {
                    const float y = static_cast<float>(static_cast<T16>(tot));
                    if (do_sink) {
                        outs[(rc + r) * OQ + uint(HD + RD)] = y;
                    } else {
                        outs[(rc + r) * OK + uint(HD) + sg] = y;
                    }
                }
            }
        }
    }

    if (kind == 3u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-batch epilogues: Q/Rel L2 clips + global tau, or K/V isolated 4-tap conv + clip/norm.
    for (uint r = sg; r < uint(M); r += NSG) {
        const uint b = r / uint(W);
        const uint w = r % uint(W);
        float tau = 1.0f;
        if (GLOBAL) {
#if TREE_MODE
            const float place = static_cast<float>(offsets[b] + depths[size_t(b) * uint(W) + w] + 1);
#else
            const float place = static_cast<float>(offsets[b] + int(w) + 1);
#endif
            const float over = place / as_type<float>(uint(LOG_FLOOR));
            const float kept = metal::isnan(over) ? over : (over > 1.0f ? over : 1.0f);
            tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(kept);
        }
        if (kind == 0u) {
            float val[DPL];
            float part = 0.0f;
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                val[j] = outs[r * OQ + d] * static_cast<float>(q_scale[size_t(h) * uint(HD) + d]);
                const float sq = val[j] * val[j];
                part = sq + part;
            }
            const float length = metal::precise::sqrt(simd_sum(part));
            const float ratio = as_type<float>(uint(QK_CLIP)) / (length + as_type<float>(uint(CLIP_EPS)));
            const float factor = (1.0f < ratio) ? 1.0f : ratio;
            for (uint j = 0u; j < DPL; ++j) {
                const uint d = lane * DPL + j;
                T16 y = static_cast<T16>(val[j] * factor);
                if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                q_out[(size_t(r) * uint(QH) + h) * uint(HD) + d] = y;
            }
            if (lane == 0u) {
                float rv[RD];
                float total = 0.0f;
                for (uint j = 0u; j < uint(RD); ++j) {
                    rv[j] = outs[r * OQ + uint(HD) + j] * static_cast<float>(r_scale[size_t(h) * uint(RD) + j]);
                    const float sq = rv[j] * rv[j];
                    total = sq + total;
                }
                const float rlen = metal::precise::sqrt(total);
                const float rratio = as_type<float>(uint(REL_CLIP)) / (rlen + as_type<float>(uint(CLIP_EPS)));
                const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
                for (uint j = 0u; j < uint(RD); ++j) {
                    T16 y = static_cast<T16>(rv[j] * rfactor);
                    if (GLOBAL) y = static_cast<T16>(static_cast<float>(y) * tau);
                    rel_out[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
                }
                sink_out[size_t(r) * uint(QH) + h] = static_cast<T16>(outs[r * OQ + uint(HD + RD)]);
            }
        } else {
            const bool is_k = (kind == 1u);
            const device float* tail = is_k ? k_tail : v_tail;
            const device float* cw = is_k ? k_conv : v_conv;
            const uint cw0 = CONV_CM ? 1u : uint(KN);
            const uint cw1 = CONV_CM ? 4u : 1u;
            device T16* conv_in = is_k ? k_conv_in : v_conv_in;
            device T16* rows_out = is_k ? k_rows : v_rows;
            const float divisor = as_type<float>(uint(DIVISOR));
            float y[DPL];
            for (uint j = 0u; j < DPL; ++j) {
                const uint c = lane * DPL + j;
                const uint ch = h * uint(HD) + c;
                const float xval = outs[r * OK + c];
                conv_in[size_t(r) * uint(KN) + ch] = static_cast<T16>(xval);
                float hh[4];
                for (uint t = 0u; t < 4u; ++t) {
#if TREE_MODE
                    const int idx = hist_idx[(size_t(b) * uint(W) + w) * 4u + (3u - t)];
                    if (idx < 3) {
                        hh[t] = HAS_TAIL ? tail[(size_t(b) * 3u + uint(idx)) * uint(KN) + ch] : 0.0f;
                    } else {
                        hh[t] = outs[(b * uint(W) + uint(idx - 3)) * OK + c];
                    }
#else
                    const uint idx = w + t;
                    if (idx < 3u) {
                        hh[t] = HAS_TAIL ? tail[(size_t(b) * 3u + idx) * uint(KN) + ch] : 0.0f;
                    } else {
                        hh[t] = outs[(b * uint(W) + (idx - 3u)) * OK + c];
                    }
#endif
                }
                float acc = 0.0f;
                if (TAPS > 0) {
                    for (uint lag = 0u; lag < 4u; ++lag) {
                        const float offset = outs[r * OK + uint(HD) + lag];
                        const float coeff = cw[size_t(lag) * cw0 + size_t(ch) * cw1] + offset;
                        const float prod = hh[3u - lag] * coeff;
                        acc = acc + prod;
                    }
                } else {
                    for (uint t = 0u; t < 4u; ++t) {
                        acc += hh[t] * cw[size_t(t) * cw0 + size_t(ch) * cw1];
                    }
                }
                y[j] = static_cast<float>(static_cast<T16>((xval + acc) / divisor));
            }
            if (is_k) {
                float part = 0.0f;
                for (uint j = 0u; j < DPL; ++j) {
                    const float sq = y[j] * y[j];
                    part = sq + part;
                }
                const float length = metal::precise::sqrt(simd_sum(part));
                const float ratio = as_type<float>(uint(QK_CLIP)) / (length + as_type<float>(uint(CLIP_EPS)));
                const float factor = (1.0f < ratio) ? 1.0f : ratio;
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j] * factor);
                }
            } else if (VNORM) {
                float acc = 0.0f;
                for (uint j = 0u; j < DPL; ++j) acc += y[j] * y[j];
                const float inv = metal::precise::rsqrt(
                    simd_sum(acc) / float(HD) + as_type<float>(uint(NORM_EPS))
                );
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j] * inv);
                }
            } else {
                for (uint j = 0u; j < DPL; ++j) {
                    const uint c = lane * DPL + j;
                    rows_out[((size_t(b) * uint(KH) + h) * uint(W) + w) * uint(HD) + c] =
                        static_cast<T16>(y[j]);
                }
            }
        }
    }
"""


def _batch_project_header(affine: bool, tree_mode: bool = False) -> str:
    tdef = f"#define TREE_MODE {int(tree_mode)}\n"
    if affine:
        from .affine_lane import AFFINE_LANE

        return (
            "#define AFFINE 1\n"
            + tdef
            + AFFINE_LANE
            + _BATCH_PROJECT_BASE_HEADER
            + _BATCH_PROJECT_AFFINE_HELPERS
        )
    return "#define AFFINE 0\n" + tdef + _BATCH_PROJECT_BASE_HEADER


@lru_cache(maxsize=8)
def _batch_project_kernel(affine: bool, tree_mode: bool = False):
    in_names = [
        "xq", "xk", "xv",
        "wq", "wr", "wsink", "wg", "wk", "wv", "wkt", "wvt",
        *(["sb"] if affine else []),
        "q_scale", "r_scale", "k_conv", "v_conv", "k_tail", "v_tail", "offsets",
        *(["hist_idx", "depths"] if tree_mode else []),
    ]
    return launch_limits.kernel(
        name=f"mtplx_inkling_batch_{'tree_' if tree_mode else ''}project_{'affine' if affine else 'dense'}",
        input_names=in_names,
        output_names=[
            "q_out", "rel_out", "sink_out", "gate_out",
            "k_rows", "v_rows", "k_conv_in", "v_conv_in",
        ],
        header=_batch_project_header(affine, tree_mode),
        source=_BATCH_PROJECT_BODY,
        ensure_row_contiguous=True,
    )


def _bp_affine_eligible(m, dtype) -> bool:
    if m.bits == 16:
        return m.data.dtype == dtype
    return (
        m.bits in (4, 8)
        and m.group in (32, 64, 128)
        and (m.cols % m.group) == 0
        and (m.cols % 256) == 0
        and m.scales is not None
        and m.biases is not None
        and m.scales.dtype == dtype
        and m.biases.dtype == dtype
    )


def batch_project(
    layer,
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    k_tail: mx.array | None,
    v_tail: mx.array | None,
    offsets_b: mx.array,
    *,
    B: int,
    W: int,
    use_metal: bool | None = None,
    allow_cpu_fallback: bool = False,
):
    """Single-dispatch fused Stage A2+A3+A4 for ``[B, W, D]``.

    Returns ``(q_heads [B,W,QH,HD], rel [B,W,QH,RD], sink [B,W,QH], gate [B,W,GN],
    k_rows [B,KH,W,HD], v_rows [B,KH,W,HD], k_conv_in [B,W,KN], v_conv_in [B,W,KN])``,
    or ``None`` when unserved (CPU unless ``allow_cpu_fallback=True``, disabled env switch,
    or non-standard dimensions).
    """
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    if not gpu:
        if not allow_cpu_fallback:
            return None
        q_lin, gate_lin, r_lin, sink_lin, k_lin, v_lin = _batch_project_qkv(
            layer, q_in, k_in, v_in, gpu=False
        )
        k_lin_bxw = k_lin.reshape(B, W, -1)
        v_lin_bxw = v_lin.reshape(B, W, -1)
        change_k = (
            None
            if layer.convs[0].dynamic is None
            else stock_linear(k_in, layer.convs[0].dynamic).reshape(B, W, -1)
        )
        change_v = (
            None
            if layer.convs[1].dynamic is None
            else stock_linear(v_in, layer.convs[1].dynamic).reshape(B, W, -1)
        )
        k_conv = batch_short_conv(
            k_lin_bxw, k_tail, layer.convs[0].weight, change_k, use_metal=False
        )
        v_conv = batch_short_conv(
            v_lin_bxw, v_tail, layer.convs[1].weight, change_v, use_metal=False
        )
        q_heads, rel, k_rows, v_rows = batch_heads(
            layer,
            q_lin.reshape(B, W, -1),
            r_lin.reshape(B, W, -1),
            k_conv,
            v_conv,
            offsets_b,
            use_metal=False,
        )
        return (
            q_heads,
            rel,
            sink_lin.reshape(B, W, -1),
            gate_lin.reshape(B, W, -1),
            k_rows,
            v_rows,
            k_lin_bxw,
            v_lin_bxw,
        )

    if not batch_fused_stage_a_enabled():
        return None
    dtype = q_in.dtype
    if dtype not in _STREAM_DTYPES or k_in.dtype != dtype or v_in.dtype != dtype:
        return None
    M = int(B) * int(W)
    if B < 1 or W < 1 or M > _FUSED_STAGE_A_MAX_M:
        return None
    if int(layer.convs[0].size) != 4 or int(layer.convs[1].size) != 4:
        return None
    if layer.q_scale.dtype != dtype or layer.r_scale.dtype != dtype:
        return None
    if layer.convs[0].weight.dtype != mx.float32 or layer.convs[1].weight.dtype != mx.float32:
        return None

    from .attn_input import joined_scales, matrix

    mq, mr, mg, mk, mv = (
        matrix(w) for w in (layer.q, layer.r, layer.gate, layer.k, layer.v)
    )
    D = int(mq.cols)
    if D < 128 or (D % 128) != 0 or int(q_in.shape[-1]) != D:
        return None
    q_heads, head_dim = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
    rel_dim = int(layer.r_scale.shape[1])
    kv_width = int(mk.rows)
    if head_dim > 128 or (head_dim % 32) != 0 or (kv_width % head_dim) != 0:
        return None
    kv_heads = kv_width // head_dim
    if rel_dim < 2 or rel_dim > 64 or (rel_dim % 2) != 0:
        return None
    gate_rows = int(mg.rows)
    grows = 0
    for cand in (64, 32, 16):
        if gate_rows % cand == 0:
            grows = cand
            break
    if grows == 0:
        return None

    if any(
        isinstance(w, AffineWeight) or not isinstance(w, mx.array) or w.dtype != dtype
        for w in (layer.sink, layer.convs[0].dynamic, layer.convs[1].dynamic)
        if w is not None
    ):
        return None
    if not all(_bp_affine_eligible(m, dtype) for m in (mq, mr, mg, mk, mv)):
        return None

    global_visit = not layer.sliding
    taps = 0
    if layer.convs[0].dynamic is not None:
        if layer.convs[1].dynamic is None:
            return None
        taps = int(layer.convs[0].dynamic.shape[0]) // kv_heads
        if taps != 4 or int(layer.convs[1].dynamic.shape[0]) != kv_heads * taps:
            return None
    elif layer.convs[1].dynamic is not None:
        return None

    out_bytes = max(head_dim + rel_dim + 1, head_dim + taps) * M * 4
    if out_bytes > 30 * 1024:
        return None

    has_tail = k_tail is not None and v_tail is not None
    if (k_tail is None) != (v_tail is None):
        return None
    if has_tail and (
        k_tail.dtype != mx.float32
        or v_tail.dtype != mx.float32
        or k_tail.shape != (B, 3, kv_width)
        or v_tail.shape != (B, 3, kv_width)
    ):
        return None

    affine = any(m.bits != 16 for m in (mq, mr, mg, mk, mv))
    if affine:
        rch = min(M, 8)
        sb, (qso, rso, gso, kso, vso) = joined_scales(layer, (mq, mr, mg, mk, mv))
        if sb is None:
            sb = layer.sink
    else:
        rch = M if M <= 16 else ((M + 1) // 2)
        sb = None
        qso = rso = gso = kso = vso = 0

    conv_cm = layer.convs[0].dynamic is None
    k_conv = layer.convs[0].weight.T if conv_cm else layer.convs[0].weight
    v_conv = layer.convs[1].weight.T if conv_cm else layer.convs[1].weight
    wkt = layer.convs[0].dynamic if taps else layer.sink
    wvt = layer.convs[1].dynamic if taps else layer.sink
    k_tail_in = k_tail if has_tail else k_conv
    v_tail_in = v_tail if has_tail else v_conv
    if isinstance(offsets_b, mx.array):
        offsets_i32 = (
            offsets_b
            if offsets_b.dtype == mx.int32 and offsets_b.shape == (B,)
            else offsets_b.astype(mx.int32).reshape(B)
        )
    else:
        offsets_i32 = mx.array([int(x) for x in offsets_b], dtype=mx.int32)

    xq = q_in.reshape(M, D)
    xk = xq if k_in is q_in else k_in.reshape(M, D)
    xv = xq if v_in is q_in else (xk if v_in is k_in else v_in.reshape(M, D))
    cfg = layer.cfg
    groups = q_heads + 2 * kv_heads + gate_rows // grows
    inputs = [
        xq, xk, xv,
        mq.data, mr.data, layer.sink, mg.data, mk.data, mv.data, wkt, wvt,
        *([sb] if affine else []),
        layer.q_scale, layer.r_scale, k_conv, v_conv, k_tail_in, v_tail_in, offsets_i32,
    ]
    template: list[tuple[str, Any]] = [
        ("T16", dtype),
        ("B", B),
        ("W", W),
        ("M", M),
        ("RCH", rch),
        ("FULL_CHUNK", (M % rch) == 0),
        ("GLOBAL", global_visit),
        ("D", D),
        ("QH", q_heads),
        ("HD", head_dim),
        ("RD", rel_dim),
        ("KH", kv_heads),
        ("KN", kv_width),
        ("GN", gate_rows),
        ("GROWS", grows),
        ("TAPS", taps),
        ("HAS_TAIL", has_tail),
        ("CONV_CM", conv_cm),
        ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("QK_CLIP", _f32_bits(cfg["qk_l2_clip_threshold"])),
        ("REL_CLIP", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)),
        ("NORM_EPS", _f32_bits(layer.eps)),
        ("DIVISOR", _conv_divisor_bits(4, taps > 0)),
        ("LOG_FLOOR", _f32_bits(float(cfg["log_scaling_n_floor"]))),
        ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    if affine:
        template.extend([
            ("QB", mq.bits), ("QG", mq.group),
            ("RB", mr.bits), ("RG", mr.group),
            ("GB", mg.bits), ("GG", mg.group),
            ("KB", mk.bits), ("KG", mk.group),
            ("VB", mv.bits), ("VG", mv.group),
            ("QSO", qso), ("RSO", rso), ("GSO", gso), ("KSO", kso), ("VSO", vso),
        ])
    return tuple(
        _batch_project_kernel(affine)(
            inputs=inputs,
            template=template,
            grid=(groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (B, W, q_heads, head_dim),
                (B, W, q_heads, rel_dim),
                (B, W, q_heads),
                (B, W, gate_rows),
                (B, kv_heads, W, head_dim),
                (B, kv_heads, W, head_dim),
                (B, W, kv_width),
                (B, W, kv_width),
            ],
            output_dtypes=[dtype] * 8,
        )
    )


def batch_tree_project(
    layer,
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    k_tail: mx.array | None,
    v_tail: mx.array | None,
    offsets_b: mx.array,
    hist_idx: mx.array,
    depths: mx.array,
    *,
    B: int,
    W: int,
    use_metal: bool | None = None,
    allow_cpu_fallback: bool = False,
):
    """Single-dispatch fused tree-aware Stage A2+A3+A4 for ``[B, W, D]`` (<= 29 Metal buffers)."""
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    h_idx = mx.contiguous(hist_idx if hist_idx.dtype == mx.int32 else hist_idx.astype(mx.int32))
    dep_arr = mx.contiguous(depths if depths.dtype == mx.int32 else depths.astype(mx.int32))
    if not gpu:
        if not allow_cpu_fallback:
            return None
        q_lin, gate_lin, r_lin, sink_lin, k_lin, v_lin = _batch_project_qkv(
            layer, q_in, k_in, v_in, gpu=False
        )
        k_lin_bxw = k_lin.reshape(B, W, -1)
        v_lin_bxw = v_lin.reshape(B, W, -1)
        change_k = (
            None
            if layer.convs[0].dynamic is None
            else stock_linear(k_in, layer.convs[0].dynamic).reshape(B, W, -1)
        )
        change_v = (
            None
            if layer.convs[1].dynamic is None
            else stock_linear(v_in, layer.convs[1].dynamic).reshape(B, W, -1)
        )
        k_conv = batch_tree_short_conv(
            k_lin_bxw, k_tail, layer.convs[0].weight, h_idx, change_k, use_metal=False
        )
        v_conv = batch_tree_short_conv(
            v_lin_bxw, v_tail, layer.convs[1].weight, h_idx, change_v, use_metal=False
        )
        q_heads, rel, k_rows, v_rows = batch_tree_heads(
            layer,
            q_lin.reshape(B, W, -1),
            r_lin.reshape(B, W, -1),
            k_conv,
            v_conv,
            offsets_b,
            dep_arr,
            use_metal=False,
        )
        return (
            q_heads,
            rel,
            sink_lin.reshape(B, W, -1),
            gate_lin.reshape(B, W, -1),
            k_rows,
            v_rows,
            k_lin_bxw,
            v_lin_bxw,
        )

    if not batch_fused_stage_a_enabled():
        return None
    dtype = q_in.dtype
    if dtype not in _STREAM_DTYPES or k_in.dtype != dtype or v_in.dtype != dtype:
        return None
    M = int(B) * int(W)
    if B < 1 or W < 1 or M > _FUSED_STAGE_A_MAX_M:
        return None
    if int(layer.convs[0].size) != 4 or int(layer.convs[1].size) != 4:
        return None
    if h_idx.shape != (B, W, 4) or dep_arr.shape != (B, W):
        return None
    if layer.q_scale.dtype != dtype or layer.r_scale.dtype != dtype:
        return None
    if layer.convs[0].weight.dtype != mx.float32 or layer.convs[1].weight.dtype != mx.float32:
        return None

    from .attn_input import joined_scales, matrix

    mq, mr, mg, mk, mv = (
        matrix(w) for w in (layer.q, layer.r, layer.gate, layer.k, layer.v)
    )
    D = int(mq.cols)
    if D < 128 or (D % 128) != 0 or int(q_in.shape[-1]) != D:
        return None
    q_heads, head_dim = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
    rel_dim = int(layer.r_scale.shape[1])
    kv_width = int(mk.rows)
    if head_dim > 128 or (head_dim % 32) != 0 or (kv_width % head_dim) != 0:
        return None
    kv_heads = kv_width // head_dim
    if rel_dim < 2 or rel_dim > 64 or (rel_dim % 2) != 0:
        return None
    gate_rows = int(mg.rows)
    grows = 0
    for cand in (64, 32, 16):
        if gate_rows % cand == 0:
            grows = cand
            break
    if grows == 0:
        return None

    if any(
        isinstance(w, AffineWeight) or not isinstance(w, mx.array) or w.dtype != dtype
        for w in (layer.sink, layer.convs[0].dynamic, layer.convs[1].dynamic)
        if w is not None
    ):
        return None
    if not all(_bp_affine_eligible(m, dtype) for m in (mq, mr, mg, mk, mv)):
        return None

    global_visit = not layer.sliding
    taps = 0
    if layer.convs[0].dynamic is not None:
        if layer.convs[1].dynamic is None:
            return None
        taps = int(layer.convs[0].dynamic.shape[0]) // kv_heads
        if taps != 4 or int(layer.convs[1].dynamic.shape[0]) != kv_heads * taps:
            return None
    elif layer.convs[1].dynamic is not None:
        return None

    out_bytes = max(head_dim + rel_dim + 1, head_dim + taps) * M * 4
    if out_bytes > 30 * 1024:
        return None

    has_tail = k_tail is not None and v_tail is not None
    if (k_tail is None) != (v_tail is None):
        return None
    if has_tail and (
        k_tail.dtype != mx.float32
        or v_tail.dtype != mx.float32
        or k_tail.shape != (B, 3, kv_width)
        or v_tail.shape != (B, 3, kv_width)
    ):
        return None

    affine = any(m.bits != 16 for m in (mq, mr, mg, mk, mv))
    if affine:
        rch = min(M, 8)
        sb, (qso, rso, gso, kso, vso) = joined_scales(layer, (mq, mr, mg, mk, mv))
        if sb is None:
            sb = layer.sink
    else:
        rch = M if M <= 16 else ((M + 1) // 2)
        sb = None
        qso = rso = gso = kso = vso = 0

    conv_cm = layer.convs[0].dynamic is None
    k_conv = layer.convs[0].weight.T if conv_cm else layer.convs[0].weight
    v_conv = layer.convs[1].weight.T if conv_cm else layer.convs[1].weight
    wkt = layer.convs[0].dynamic if taps else layer.sink
    wvt = layer.convs[1].dynamic if taps else layer.sink
    k_tail_in = k_tail if has_tail else k_conv
    v_tail_in = v_tail if has_tail else v_conv
    if isinstance(offsets_b, mx.array):
        offsets_i32 = (
            offsets_b
            if offsets_b.dtype == mx.int32 and offsets_b.shape == (B,)
            else offsets_b.astype(mx.int32).reshape(B)
        )
    else:
        offsets_i32 = mx.array([int(x) for x in offsets_b], dtype=mx.int32)

    xq = q_in.reshape(M, D)
    xk = xq if k_in is q_in else k_in.reshape(M, D)
    xv = xq if v_in is q_in else (xk if v_in is k_in else v_in.reshape(M, D))
    cfg = layer.cfg
    groups = q_heads + 2 * kv_heads + gate_rows // grows
    inputs = [
        xq, xk, xv,
        mq.data, mr.data, layer.sink, mg.data, mk.data, mv.data, wkt, wvt,
        *([sb] if affine else []),
        layer.q_scale, layer.r_scale, k_conv, v_conv, k_tail_in, v_tail_in, offsets_i32,
        h_idx, dep_arr,
    ]
    template: list[tuple[str, Any]] = [
        ("T16", dtype),
        ("B", B),
        ("W", W),
        ("M", M),
        ("RCH", rch),
        ("FULL_CHUNK", (M % rch) == 0),
        ("GLOBAL", global_visit),
        ("D", D),
        ("QH", q_heads),
        ("HD", head_dim),
        ("RD", rel_dim),
        ("KH", kv_heads),
        ("KN", kv_width),
        ("GN", gate_rows),
        ("GROWS", grows),
        ("TAPS", taps),
        ("HAS_TAIL", has_tail),
        ("CONV_CM", conv_cm),
        ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("QK_CLIP", _f32_bits(cfg["qk_l2_clip_threshold"])),
        ("REL_CLIP", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)),
        ("NORM_EPS", _f32_bits(layer.eps)),
        ("DIVISOR", _conv_divisor_bits(4, taps > 0)),
        ("LOG_FLOOR", _f32_bits(float(cfg["log_scaling_n_floor"]))),
        ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    if affine:
        template.extend([
            ("QB", mq.bits), ("QG", mq.group),
            ("RB", mr.bits), ("RG", mr.group),
            ("GB", mg.bits), ("GG", mg.group),
            ("KB", mk.bits), ("KG", mk.group),
            ("VB", mv.bits), ("VG", mv.group),
            ("QSO", qso), ("RSO", rso), ("GSO", gso), ("KSO", kso), ("VSO", vso),
        ])
    return tuple(
        _batch_project_kernel(affine, True)(
            inputs=inputs,
            template=template,
            grid=(groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (B, W, q_heads, head_dim),
                (B, W, q_heads, rel_dim),
                (B, W, q_heads),
                (B, W, gate_rows),
                (B, kv_heads, W, head_dim),
                (B, kv_heads, W, head_dim),
                (B, W, kv_width),
                (B, W, kv_width),
            ],
            output_dtypes=[dtype] * 8,
        )
    )


# ---------------------------------------------------------------------------
# 6d. Compiled Metal Single-Dispatch Fused Stage C (Out Proj + Attn Conv + Add)
# ---------------------------------------------------------------------------

_BATCH_ATTN_OUTPUT_BODY = """
    // Single-dispatch fused Stage C across [B, W, K] -> (partial [B, W, N] f32, taps [B, W, N] T):
    // 4 simdgroups (128 threads) per TG, 2 output rows per simdgroup (288 TGs for N=2304),
    // whole-batch chunking B_CHUNK with RCH = B_CHUNK * W <= 16 (single pass over wo for
    // B=1..4, W=4), 0 TG mem, 0 barriers, and per-batch isolated 4-tap attn_sconv + residual add.
    const uint group = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first = group * 8u + sg * 2u;
    if (first >= uint(N)) return;
    const bool has_second = (first + 1u) < uint(N);

    const device T* w0_ptr = wo + size_t(first) * uint(K);
    const device T* w1_ptr = has_second ? (w0_ptr + uint(K)) : w0_ptr;

    constexpr uint RCH = uint(B_CHUNK * W);
    constexpr uint M = uint(B * W);
    const float divisor = as_type<float>(uint(DIVISOR));
    const uint cw0 = CONV_CM ? 1u : uint(N);
    const uint cw1 = CONV_CM ? 4u : 1u;

    float cw_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cw_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane == 0u) {
        for (uint t = 0u; t < 4u; ++t) {
            cw_a[t] = cw[size_t(t) * cw0 + size_t(first) * cw1];
            cw_b[t] = has_second ? cw[size_t(t) * cw0 + size_t(first + 1u) * cw1] : 0.0f;
        }
    }

    for (uint b0 = 0u; b0 < uint(B); b0 += uint(B_CHUNK)) {
        const uint r0 = b0 * uint(W);
        float sum0[RCH];
        float sum1[RCH];
        for (uint r = 0u; r < RCH; ++r) {
            sum0[r] = 0.0f;
            sum1[r] = 0.0f;
        }
        for (uint col = 4u * lane; col < uint(K); col += 128u) {
            float wt0[4];
            float wt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bsl_load4(w0_ptr + col, wt0);
            if (has_second) {
                bsl_load4(w1_ptr + col, wt1);
            }
            for (uint r = 0u; r < RCH; ++r) {
                const uint row = FULL_B ? (r0 + r) : ((r0 + r < M) ? (r0 + r) : (M - 1u));
                float xv[4];
                bsl_load4(hg + size_t(row) * uint(K) + col, xv);
                sum0[r] = metal::fma(wt0[0], xv[0], sum0[r]);
                sum0[r] = metal::fma(wt0[1], xv[1], sum0[r]);
                sum0[r] = metal::fma(wt0[2], xv[2], sum0[r]);
                sum0[r] = metal::fma(wt0[3], xv[3], sum0[r]);
                if (has_second) {
                    sum1[r] = metal::fma(wt1[0], xv[0], sum1[r]);
                    sum1[r] = metal::fma(wt1[1], xv[1], sum1[r]);
                    sum1[r] = metal::fma(wt1[2], xv[2], sum1[r]);
                    sum1[r] = metal::fma(wt1[3], xv[3], sum1[r]);
                }
            }
        }
        for (uint r = 0u; r < RCH; ++r) {
            sum0[r] = simd_sum(sum0[r]);
            sum1[r] = has_second ? simd_sum(sum1[r]) : 0.0f;
        }
        if (lane == 0u) {
            for (uint bo = 0u; bo < uint(B_CHUNK); ++bo) {
                const uint b = b0 + bo;
                if (!FULL_B && b >= uint(B)) break;
#if TREE_MODE
                for (uint w = 0u; w < uint(W); ++w) {
                    const uint r = bo * uint(W) + w;
                    const T attn_t = static_cast<T>(sum0[r]);
                    sum0[r] = static_cast<float>(attn_t);
                    taps[(size_t(b) * uint(W) + w) * uint(N) + first] = attn_t;
                }
                for (uint w = 0u; w < uint(W); ++w) {
                    const size_t hbase = (size_t(b) * uint(W) + w) * 4u;
                    float cacc = 0.0f;
                    for (uint t = 0u; t < 4u; ++t) {
                        const int hidx = hist_idx[hbase + (3u - t)];
                        const float hv = (hidx < 3)
                            ? (HAS_TAIL ? tail[(size_t(b) * 3u + uint(hidx)) * uint(N) + first] : 0.0f)
                            : sum0[bo * uint(W) + uint(hidx - 3)];
                        cacc += hv * cw_a[t];
                    }
                    const float xval = sum0[bo * uint(W) + w];
                    const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                    const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + first;
                    partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                }
                if (has_second) {
                    const uint c1 = first + 1u;
                    for (uint w = 0u; w < uint(W); ++w) {
                        const uint r = bo * uint(W) + w;
                        const T attn_t = static_cast<T>(sum1[r]);
                        sum1[r] = static_cast<float>(attn_t);
                        taps[(size_t(b) * uint(W) + w) * uint(N) + c1] = attn_t;
                    }
                    for (uint w = 0u; w < uint(W); ++w) {
                        const size_t hbase = (size_t(b) * uint(W) + w) * 4u;
                        float cacc = 0.0f;
                        for (uint t = 0u; t < 4u; ++t) {
                            const int hidx = hist_idx[hbase + (3u - t)];
                            const float hv = (hidx < 3)
                                ? (HAS_TAIL ? tail[(size_t(b) * 3u + uint(hidx)) * uint(N) + c1] : 0.0f)
                                : sum1[bo * uint(W) + uint(hidx - 3)];
                            cacc += hv * cw_b[t];
                        }
                        const float xval = sum1[bo * uint(W) + w];
                        const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                        const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + c1;
                        partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                    }
                }
#else
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
                if (HAS_TAIL) {
                    const size_t tb = size_t(b) * 3u * uint(N) + first;
                    h0 = tail[tb];
                    h1 = tail[tb + uint(N)];
                    h2 = tail[tb + 2u * uint(N)];
                }
                for (uint w = 0u; w < uint(W); ++w) {
                    const uint r = bo * uint(W) + w;
                    const T attn_t = static_cast<T>(sum0[r]);
                    const float xval = static_cast<float>(attn_t);
                    const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + first;
                    taps[idx] = attn_t;
                    float cacc = 0.0f;
                    cacc += h0 * cw_a[0];
                    cacc += h1 * cw_a[1];
                    cacc += h2 * cw_a[2];
                    cacc += xval * cw_a[3];
                    const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                    partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                    h0 = h1; h1 = h2; h2 = xval;
                }
                if (has_second) {
                    const uint c1 = first + 1u;
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                    if (HAS_TAIL) {
                        const size_t tb = size_t(b) * 3u * uint(N) + c1;
                        g0 = tail[tb];
                        g1 = tail[tb + uint(N)];
                        g2 = tail[tb + 2u * uint(N)];
                    }
                    for (uint w = 0u; w < uint(W); ++w) {
                        const uint r = bo * uint(W) + w;
                        const T attn_t = static_cast<T>(sum1[r]);
                        const float xval = static_cast<float>(attn_t);
                        const size_t idx = (size_t(b) * uint(W) + w) * uint(N) + c1;
                        taps[idx] = attn_t;
                        float cacc = 0.0f;
                        cacc += g0 * cw_b[0];
                        cacc += g1 * cw_b[1];
                        cacc += g2 * cw_b[2];
                        cacc += xval * cw_b[3];
                        const float conv = static_cast<float>(static_cast<T>((xval + cacc) / divisor));
                        partial[idx] = BOUNDARY ? conv : (conv + static_cast<float>(x[idx]));
                        g0 = g1; g1 = g2; g2 = xval;
                    }
                }
#endif
            }
        }
    }
"""


@lru_cache(maxsize=2)
def _batch_attn_output_kernel(tree_mode: bool = False):
    in_names = ["hg", "wo", "cw", "tail", "x"] + (["hist_idx"] if tree_mode else [])
    return launch_limits.kernel(
        name="mtplx_inkling_batch_tree_attn_output" if tree_mode else "mtplx_inkling_batch_attn_output",
        input_names=in_names,
        output_names=["partial", "taps"],
        header=f"#define TREE_MODE {int(tree_mode)}\n" + _BATCH_SKINNY_LINEAR_HEADER,
        source=_BATCH_ATTN_OUTPUT_BODY,
        ensure_row_contiguous=True,
    )


def batch_attn_output(
    hg: mx.array,
    out_weight,
    conv_weight: mx.array,
    tail: mx.array | None,
    x: mx.array,
    *,
    boundary: bool,
    use_metal: bool | None = None,
    allow_cpu_fallback: bool = False,
) -> tuple[mx.array, mx.array] | None:
    """Single-dispatch fused Stage C: ``hg @ wo.T`` + per-batch ``attn_sconv`` + residual add.

    Returns ``(partial [B, W, N] float32, attn_taps [B, W, N] T)`` or ``None`` if unserved.
    """
    B, W, K = int(hg.shape[0]), int(hg.shape[1]), int(hg.shape[2])
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    if not gpu:
        if not allow_cpu_fallback:
            return None
        attn_taps = stock_linear(hg, out_weight)
        partial = batch_short_conv(
            attn_taps,
            tail,
            conv_weight,
            None,
            add=None if boundary else x,
            out_dtype=mx.float32,
            use_metal=False,
        )
        return partial, attn_taps

    if not batch_fused_stage_c_enabled():
        return None
    if isinstance(out_weight, AffineWeight) or not isinstance(out_weight, mx.array) or out_weight.ndim != 2:
        return None
    dtype = hg.dtype
    if dtype not in _STREAM_DTYPES or out_weight.dtype != dtype or x.dtype != dtype:
        return None
    N = int(out_weight.shape[0])
    if (
        int(out_weight.shape[1]) != K
        or K < 128
        or (K % 128) != 0
        or N < 8
        or B < 1
        or not (1 <= W <= 16)
        or conv_weight.dtype != mx.float32
        or conv_weight.shape != (4, N)
        or x.shape != (B, W, N)
    ):
        return None
    has_tail = tail is not None
    if has_tail and (tail.dtype != mx.float32 or tail.shape != (B, 3, N)):
        return None

    max_bc = max(1, 16 // W)
    n_passes = -(-B // max_bc)
    b_chunk = -(-B // n_passes)
    groups = -(-N // 8)
    cw_cm = conv_weight.T
    tail_in = tail if has_tail else _dummy_f32_3d()
    partial, taps = _batch_attn_output_kernel()(
        inputs=[hg.reshape(B * W, K), out_weight, cw_cm, tail_in, x.reshape(B * W, N)],
        template=[
            ("T", dtype),
            ("B", B),
            ("W", W),
            ("N", N),
            ("K", K),
            ("B_CHUNK", b_chunk),
            ("FULL_B", (B % b_chunk) == 0),
            ("HAS_TAIL", has_tail),
            ("BOUNDARY", bool(boundary)),
            ("CONV_CM", True),
            ("DIVISOR", _conv_divisor_bits(4, False)),
        ],
        grid=(groups * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, W, N), (B, W, N)],
        output_dtypes=[mx.float32, dtype],
    )
    return partial, taps


def batch_tree_attn_output(
    hg: mx.array,
    out_weight,
    conv_weight: mx.array,
    tail: mx.array | None,
    x: mx.array,
    hist_idx: mx.array,
    *,
    boundary: bool,
    use_metal: bool | None = None,
    allow_cpu_fallback: bool = False,
) -> tuple[mx.array, mx.array] | None:
    """Single-dispatch fused tree-aware Stage C: ``hg @ wo.T`` + tree ``attn_sconv`` + residual."""
    B, W, K = int(hg.shape[0]), int(hg.shape[1]), int(hg.shape[2])
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    h_idx = mx.contiguous(hist_idx if hist_idx.dtype == mx.int32 else hist_idx.astype(mx.int32))
    if not gpu:
        if not allow_cpu_fallback:
            return None
        attn_taps = stock_linear(hg, out_weight)
        partial = batch_tree_short_conv(
            attn_taps,
            tail,
            conv_weight,
            h_idx,
            None,
            add=None if boundary else x,
            out_dtype=mx.float32,
            use_metal=False,
        )
        return partial, attn_taps

    if not batch_fused_stage_c_enabled():
        return None
    if isinstance(out_weight, AffineWeight) or not isinstance(out_weight, mx.array) or out_weight.ndim != 2:
        return None
    dtype = hg.dtype
    if dtype not in _STREAM_DTYPES or out_weight.dtype != dtype or x.dtype != dtype:
        return None
    N = int(out_weight.shape[0])
    if (
        int(out_weight.shape[1]) != K
        or K < 128
        or (K % 128) != 0
        or N < 8
        or B < 1
        or not (1 <= W <= 16)
        or conv_weight.dtype != mx.float32
        or conv_weight.shape != (4, N)
        or x.shape != (B, W, N)
        or h_idx.shape != (B, W, 4)
    ):
        return None
    has_tail = tail is not None
    if has_tail and (tail.dtype != mx.float32 or tail.shape != (B, 3, N)):
        return None

    max_bc = max(1, 16 // W)
    n_passes = -(-B // max_bc)
    b_chunk = -(-B // n_passes)
    groups = -(-N // 8)
    cw_cm = conv_weight.T
    tail_in = tail if has_tail else _dummy_f32_3d()
    partial, taps = _batch_attn_output_kernel(True)(
        inputs=[hg.reshape(B * W, K), out_weight, cw_cm, tail_in, x.reshape(B * W, N), h_idx],
        template=[
            ("T", dtype),
            ("B", B),
            ("W", W),
            ("N", N),
            ("K", K),
            ("B_CHUNK", b_chunk),
            ("FULL_B", (B % b_chunk) == 0),
            ("HAS_TAIL", has_tail),
            ("BOUNDARY", bool(boundary)),
            ("CONV_CM", True),
            ("DIVISOR", _conv_divisor_bits(4, False)),
        ],
        grid=(groups * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, W, N), (B, W, N)],
        output_dtypes=[mx.float32, dtype],
    )
    return partial, taps


# ---------------------------------------------------------------------------
# 7. Batched Fast-Verify Forward & Deferred Commit Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class BatchVerifyPending:
    """Deferred KV & short-convolution panel data emitted by ``batch_verify_step``."""

    k_rows: list[mx.array]
    v_rows: list[mx.array]
    conv_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]]
    total_width: int
    batch_size: int
    conv_keep: int = 3
    taps_23_contiguous: bool = False


@dataclass
class BatchVerifyPrepared:
    """Host-prepared pure-array inputs and static replay key for ``batch_verify_step``."""

    flat_inputs: list[mx.array]
    geometry: tuple[Any, ...]
    family: tuple[Any, ...]
    kin: tuple[Any, ...]
    kv_caps: tuple[int, ...]
    nsplits_per_visit: tuple[int, ...]
    capture_tuple: tuple[int, ...]
    batch_size: int
    total_width: int
    n_visits: int
    conv_keep: int


def _can_use_fast_read(x_flat: mx.array, closed_flat: list[mx.array], gain: mx.array, *, gpu: bool) -> bool:
    if not gpu:
        return False
    width = int(x_flat.shape[-1])
    if len(closed_flat) > 4 or width % 128 or width > 4096:
        return False
    if gain.dtype not in _STREAM_DTYPES:
        return False
    if x_flat.dtype not in (gain.dtype, mx.float32):
        return False
    return all(c.dtype == gain.dtype for c in closed_flat)


def _controllers_fast_eligible(controllers, stream_dtype, width: int) -> bool:
    for c in controllers:
        if not isinstance(c.down, mx.array) or c.down.dtype != stream_dtype or tuple(c.down.shape) != (64, 2 * width):
            return False
        if not isinstance(c.forget, mx.array) or tuple(c.forget.shape) != (width, 64):
            return False
        if not isinstance(c.gain, mx.array) or tuple(c.gain.shape) != (width, 64):
            return False
        if c.forget.dtype not in (*_STREAM_DTYPES, mx.float32) or c.gain.dtype not in (*_STREAM_DTYPES, mx.float32):
            return False
    return True


def _run_controller_fallback(ctrl, x_f32: mx.array, msg_f32: mx.array, eps: float) -> mx.array:
    mixed = mx.concatenate([norm(x_f32, None, eps), norm(msg_f32, None, eps)], axis=-1)
    state = stock_linear(mixed.astype(ctrl.down.dtype), ctrl.down).astype(mx.float32)
    fw = ctrl.forget if ctrl.forget.dtype == mx.float32 else ctrl.forget.astype(mx.float32)
    gw = ctrl.gain if ctrl.gain.dtype == mx.float32 else ctrl.gain.astype(mx.float32)
    forget = stock_linear(state, fw)
    gain = stock_linear(state, gw)
    return (1 - mx.tanh(forget)) * x_f32 + mx.tanh(gain) * msg_f32


def _batch_attn_inputs(
    layer,
    x_flat: mx.array,
    closed_flat: list[mx.array],
    msg_flat: mx.array | None,
    *,
    gpu: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pre-attention depth read + optional controllers + input norms on flattened ``(1, M, D)``."""
    M, D = int(x_flat.shape[1]), int(x_flat.shape[2])
    stream = x_flat.dtype
    norm_vals = bool(layer.cfg["attn_res_normalize_values"])

    if gpu and norm_vals and _can_use_fast_read(x_flat, closed_flat, layer.qkv_norm[0], gpu=True):
        from . import prompt_loop, read as fast_read

        try:
            x2 = x_flat.reshape(M, D)
            c2 = [c.reshape(M, D) for c in closed_flat]
            if layer.sliding and msg_flat is None:
                (normed,) = fast_read.read(
                    x2,
                    c2,
                    layer.attn_query,
                    layer.eps,
                    mode=0,
                    gains=[layer.qkv_norm[0]],
                    f32_stand_in=layer.mlp_query,
                )
                qkv = normed.reshape(1, M, D)
                return qkv, qkv, qkv

            if not layer.sliding and msg_flat is None:
                keys = fast_read.depth_keys(x2, c2, layer.attn_query, layer.eps)
                exact = fast_read.depth_read(layer.attn_query, keys).reshape(M, 3, D)
                outs = prompt_loop.input_norms(exact, list(layer.qkv_norm), layer.eps, stream)
                return tuple(o.reshape(1, M, D) for o in outs)

            if msg_flat is not None and _controllers_fast_eligible(layer.controllers[:3], stream, D):
                exact = None
                if not layer.sliding:
                    keys = fast_read.depth_keys(x2, c2, layer.attn_query, layer.eps)
                    exact = fast_read.depth_read(layer.attn_query, keys).reshape(M, 3, D)
                ctrls = layer.controllers[:3]
                gains = [layer.qkv_norm[0]] * 3 if layer.sliding else list(layer.qkv_norm)
                if not isinstance(layer.q, AffineWeight):
                    fused_ctrl = fast_read.read_ctrl_mix(
                        x2,
                        c2,
                        layer.attn_query,
                        layer.eps,
                        messages=msg_flat,
                        downs=[c.down for c in ctrls],
                        forgets=[c.forget for c in ctrls],
                        gains_fg=[c.gain for c in ctrls],
                        msg_base=0,
                        controllers=3,
                        read_in=exact,
                        norm_gains=gains,
                        norm_out=True,
                        f32_stand_in=layer.mlp_query,
                    )
                    if fused_ctrl is not None:
                        return (
                            fused_ctrl[:, 0, :].reshape(1, M, D),
                            fused_ctrl[:, 1, :].reshape(1, M, D),
                            fused_ctrl[:, 2, :].reshape(1, M, D),
                        )
                state, xs, ms = fast_read.read(
                    x2,
                    c2,
                    layer.attn_query,
                    layer.eps,
                    mode=2,
                    messages=msg_flat,
                    read_in=exact,
                    downs=[c.down for c in ctrls],
                    msg_base=0,
                    controllers=3,
                )
                (h,) = fast_read.mix(
                    state,
                    xs,
                    ms,
                    [c.forget for c in ctrls],
                    [c.gain for c in ctrls],
                    parts=False,
                )
                outs = prompt_loop.input_norms(h, gains, layer.eps, stream)
                return tuple(o.reshape(1, M, D) for o in outs)
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    # Vectorized fallback (works on CPU and non-standard test dimensions).
    read_out = (
        read_blocks(closed_flat, x_flat, layer.attn_query, layer.eps, norm_vals)
        if layer.attn_query is not None
        else x_flat[..., None, :]
    )
    if layer.sliding and msg_flat is None:
        qkv = norm(read_out[..., 0, :], layer.qkv_norm[0], layer.eps).astype(stream)
        return qkv, qkv, qkv
    sources = [read_out[..., 0 if layer.sliding else i, :] for i in range(3)]
    if msg_flat is not None:
        sources = [
            _run_controller_fallback(layer.controllers[i], h, msg_flat[..., i, :], layer.eps)
            for i, h in enumerate(sources)
        ]
    q_in, k_in, v_in = [
        norm(h, layer.qkv_norm[0 if layer.sliding else i], layer.eps).astype(stream)
        for i, h in enumerate(sources)
    ]
    return q_in, k_in, v_in


def _batch_project_qkv(
    layer,
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    *,
    gpu: bool | None = None,
):
    """64-row NAX joined attention projections on flattened ``(1, M, D)``."""
    joined_all = getattr(layer, "_joined_all", None)
    joined_affine_all = getattr(layer, "_joined_affine_all", None)
    joined_qgrs = getattr(layer, "_joined_qgrs", None)
    joined_affine_qgr = getattr(layer, "_joined_affine_qgr", None)

    if q_in is k_in and k_in is v_in:
        if joined_all is not None:
            nq, ngate, nr, nsink, pad, nk, nv = layer._joined_splits
            proj = batch_skinny_linear(q_in, joined_all, use_metal=gpu)
            o1 = nq
            o2 = o1 + ngate
            o3 = o2 + nr
            o4 = o3 + nsink
            o5 = o4 + pad
            o6 = o5 + nk
            return (
                proj[..., :o1],
                proj[..., o1:o2],
                proj[..., o2:o3],
                proj[..., o3:o4],
                proj[..., o5:o6],
                proj[..., o6 : o6 + nv],
            )
        if joined_affine_all is not None:
            nq, ngate, nr, _nsink, _pad, nk, nv = layer._joined_splits
            proj = stock_linear(q_in, joined_affine_all)
            sink = stock_linear(q_in, layer.sink)
            o1 = nq
            o2 = o1 + ngate
            o3 = o2 + nr
            o4 = o3 + nk
            return (
                proj[..., :o1],
                proj[..., o1:o2],
                proj[..., o2:o3],
                sink,
                proj[..., o3:o4],
                proj[..., o4 : o4 + nv],
            )
        return (
            batch_skinny_linear(q_in, layer.q, use_metal=gpu),
            batch_skinny_linear(q_in, layer.gate, use_metal=gpu),
            batch_skinny_linear(q_in, layer.r, use_metal=gpu),
            stock_linear(q_in, layer.sink),
            batch_skinny_linear(k_in, layer.k, use_metal=gpu),
            batch_skinny_linear(v_in, layer.v, use_metal=gpu),
        )

    if joined_qgrs is not None:
        nq, ngate, nr, nsink, _pad, _nk, _nv = layer._joined_splits
        proj = batch_skinny_linear(q_in, joined_qgrs, use_metal=gpu)
        o1 = nq
        o2 = o1 + ngate
        o3 = o2 + nr
        q_lin, gate_lin, r_lin, sink = (
            proj[..., :o1],
            proj[..., o1:o2],
            proj[..., o2:o3],
            proj[..., o3 : o3 + nsink],
        )
    elif joined_affine_qgr is not None:
        nq, ngate, nr, _nsink, _pad, _nk, _nv = layer._joined_splits
        proj = stock_linear(q_in, joined_affine_qgr)
        sink = stock_linear(q_in, layer.sink)
        o1 = nq
        o2 = o1 + ngate
        q_lin, gate_lin, r_lin = proj[..., :o1], proj[..., o1:o2], proj[..., o2 : o2 + nr]
    else:
        q_lin = batch_skinny_linear(q_in, layer.q, use_metal=gpu)
        gate_lin = batch_skinny_linear(q_in, layer.gate, use_metal=gpu)
        r_lin = batch_skinny_linear(q_in, layer.r, use_metal=gpu)
        sink = stock_linear(q_in, layer.sink)
    k_lin = batch_skinny_linear(k_in, layer.k, use_metal=gpu)
    v_lin = batch_skinny_linear(v_in, layer.v, use_metal=gpu)
    return q_lin, gate_lin, r_lin, sink, k_lin, v_lin


def _batch_ffn_source(
    layer,
    residual_flat: mx.array,
    closed_flat: list[mx.array],
    msg_flat: mx.array | None,
    stream_dtype,
    *,
    gpu: bool,
) -> mx.array:
    """Pre-FFN depth read + optional MLP controller -> ``(1, M, D)`` float32."""
    M, D = int(residual_flat.shape[1]), int(residual_flat.shape[2])
    norm_vals = bool(layer.cfg["attn_res_normalize_values"])
    if gpu and norm_vals and _can_use_fast_read(residual_flat, closed_flat, layer.ffn_norm, gpu=True):
        from . import read as fast_read

        try:
            r2 = residual_flat.reshape(M, D)
            c2 = [c.reshape(M, D) for c in closed_flat]
            if msg_flat is None:
                (out,) = fast_read.read(r2, c2, layer.mlp_query, layer.eps, mode=1)
                return out.reshape(1, M, D)
            ctrl = layer.controllers[3]
            if _controllers_fast_eligible([ctrl], stream_dtype, D):
                fused_mlp = fast_read.read_ctrl_mix(
                    r2,
                    c2,
                    layer.mlp_query,
                    layer.eps,
                    messages=msg_flat,
                    downs=[ctrl.down],
                    forgets=[ctrl.forget],
                    gains_fg=[ctrl.gain],
                    msg_base=3,
                    controllers=1,
                    norm_out=False,
                )
                if fused_mlp is not None:
                    return fused_mlp.reshape(1, M, D)
                state, xs, ms = fast_read.read(
                    r2,
                    c2,
                    layer.mlp_query,
                    layer.eps,
                    mode=2,
                    messages=msg_flat,
                    downs=[ctrl.down],
                    msg_base=3,
                    controllers=1,
                )
                (h,) = fast_read.mix(state, xs, ms, [ctrl.forget], [ctrl.gain], parts=False)
                return h.reshape(1, M, D)
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    ffn = read_blocks(closed_flat, residual_flat, layer.mlp_query, layer.eps, norm_vals)[..., 0, :]
    if msg_flat is not None:
        ffn = _run_controller_fallback(layer.controllers[3], ffn, msg_flat[..., 3, :], layer.eps)
    return ffn


def _batch_expert_products(
    layer,
    ffn_source_flat: mx.array,
    M: int,
    D: int,
    stream_dtype,
):
    """Run shared-expert MoE products across ``M = B * W`` stacked rows via ``fast.experts``.

    Consults ``fast_experts.products_for(M)`` and prefers ``_collapsed_panel_visit`` when
    available so W8-1's ``PANEL_V2`` (``BM=8`` for ``M <= 32``) engages automatically once
    merged while standing cleanly on the base ``PANEL`` / ``PANEL_WIDE`` / ``mlx`` paths.
    """
    from . import experts as fast_experts

    if fast_experts.unserved(layer.experts, M, dtype=stream_dtype) is not None:
        return None
    block = layer.experts
    fp4 = block.gate_up.mode == "nvfp4"
    src = ffn_source_flat.reshape(M, D)
    prod = fast_experts.products_for(M)
    if prod != "mlx" and hasattr(fast_experts, "_collapsed_panel_visit"):
        collapsed = fast_experts._collapsed_panel_visit(
            block, layer.ffn_norm, src, fp4, M, float(layer.eps), None, stream_dtype
        )
        if collapsed is not None:
            _logits, _vals, _outer, raw2, mid_outer_m, experts_idx, prob, _h, _peaks = collapsed
            return fp4, raw2, mid_outer_m, experts_idx, prob

    rows_form = fast_experts.inputs_rows_at(M)
    half_values = fp4 and fast_experts.HALF_ACTIVATIONS and prod != "mlx"
    logits, values, *outer = fast_experts._kernel(
        "inputs_rows" if rows_form else "inputs", fp4
    )(
        inputs=[src, layer.ffn_norm, block.router, fast_experts._consts(float(layer.eps))],
        template=[("W", M), ("T", stream_dtype)],
        grid=(32 * 256, 1 if rows_form else M, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, fast_experts.EXPERTS), (M, D), *([(M,)] if fp4 else [])],
        output_dtypes=[mx.float32, mx.float16 if half_values else mx.float32]
        + ([mx.float32] if fp4 else []),
    )
    if prod == "mlx" and hasattr(fast_experts, "_mlx_products"):
        raw2, mid_outer_m, experts_idx, prob = fast_experts._mlx_products(
            block, fp4, M, logits, values, outer[0] if fp4 else None, dtype=stream_dtype
        )
    else:
        raw2, mid_outer_m, experts_idx, prob = fast_experts._panel_products(
            block, fp4, M, logits, values, outer[0] if fp4 else None, dtype=stream_dtype
        )
    return fp4, raw2, mid_outer_m, experts_idx, prob


def _batch_experts_and_conv(
    layer,
    ffn_source_flat: mx.array,
    residual_bxw: mx.array,
    prev_tail_3: mx.array | None,
    stream_dtype,
    *,
    gpu: bool,
) -> tuple[mx.array, mx.array]:
    """Routed MoE block + batched ``mlp_sconv`` + residual -> ``(out [B,W,D], taps [B,W,D])``."""
    B, W, D = int(residual_bxw.shape[0]), int(residual_bxw.shape[1]), int(residual_bxw.shape[2])
    M = B * W

    if (
        gpu
        and int(layer.convs[3].weight.shape[0]) == 4
        and (
            prev_tail_3 is None
            or (prev_tail_3.dtype == mx.float32 and prev_tail_3.shape == (B, 3, D))
        )
    ):
        try:
            res = _batch_expert_products(layer, ffn_source_flat, M, D, stream_dtype)
            if res is not None:
                fp4, raw2, mid_outer_m, experts_idx, prob = res
                block = layer.experts
                return batch_expert_combine_conv(
                    raw2,
                    mid_outer_m if fp4 else None,
                    block.down.outer if fp4 else None,
                    experts_idx,
                    prob,
                    layer.convs[3].weight,
                    prev_tail_3,
                    residual_bxw,
                    fp4=fp4,
                    top_k=block.count,
                    dtype=stream_dtype,
                    use_metal=gpu,
                )
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    ffn_in = norm(ffn_source_flat, layer.ffn_norm, layer.eps).astype(stream_dtype)
    routed_flat = layer.experts(ffn_in, prompt=False)
    routed_bxw = routed_flat.reshape(B, W, D)
    out = batch_short_conv(
        routed_bxw,
        prev_tail_3,
        layer.convs[3].weight,
        None,
        add=residual_bxw,
        out_dtype=stream_dtype,
        use_metal=gpu,
    )
    return out, routed_bxw


def _batch_tree_experts_and_conv(
    layer,
    ffn_source_flat: mx.array,
    residual_bxw: mx.array,
    prev_tail_3: mx.array | None,
    hist_idx: mx.array,
    stream_dtype,
    *,
    gpu: bool,
) -> tuple[mx.array, mx.array]:
    """Routed MoE block + tree-aware batched ``mlp_sconv`` + residual."""
    B, W, D = int(residual_bxw.shape[0]), int(residual_bxw.shape[1]), int(residual_bxw.shape[2])
    M = B * W

    if (
        gpu
        and int(layer.convs[3].weight.shape[0]) == 4
        and (
            prev_tail_3 is None
            or (prev_tail_3.dtype == mx.float32 and prev_tail_3.shape == (B, 3, D))
        )
    ):
        try:
            res = _batch_expert_products(layer, ffn_source_flat, M, D, stream_dtype)
            if res is not None:
                fp4, raw2, mid_outer_m, experts_idx, prob = res
                block = layer.experts
                return batch_tree_expert_combine_conv(
                    raw2,
                    mid_outer_m if fp4 else None,
                    block.down.outer if fp4 else None,
                    experts_idx,
                    prob,
                    layer.convs[3].weight,
                    prev_tail_3,
                    residual_bxw,
                    hist_idx,
                    fp4=fp4,
                    top_k=block.count,
                    dtype=stream_dtype,
                    use_metal=gpu,
                )
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    ffn_in = norm(ffn_source_flat, layer.ffn_norm, layer.eps).astype(stream_dtype)
    routed_flat = layer.experts(ffn_in, prompt=False)
    routed_bxw = routed_flat.reshape(B, W, D)
    out = batch_tree_short_conv(
        routed_bxw,
        prev_tail_3,
        layer.convs[3].weight,
        hist_idx,
        None,
        add=residual_bxw,
        out_dtype=stream_dtype,
        use_metal=gpu,
    )
    return out, routed_bxw


def _batch_head_logits(model, hidden_bxw: mx.array, *, gpu: bool) -> mx.array:
    """Compute soft-capped vocabulary logits for ``[B, W, D]`` sharing LM head reads."""
    B, W, D = int(hidden_bxw.shape[0]), int(hidden_bxw.shape[1]), int(hidden_bxw.shape[2])
    M = B * W
    vocab = int(model.config["unpadded_vocab_size"])
    cap = model.config["final_logit_softcapping"]
    embed_dtype = model.embed_tokens.weight.dtype
    h_flat = hidden_bxw.reshape(1, M, D).astype(embed_dtype)

    if isinstance(model.unembed, AffineWeight):
        logits = model.unembed.product(h_flat.astype(mx.float32))[..., :vocab]
        if cap:
            logits = mx.tanh(logits / cap) * cap
        return logits.reshape(B, W, vocab)

    if gpu and M <= inkling_head.MAX_PANEL_ROWS:
        logits_flat, _ = inkling_head.head_logits(
            h_flat,
            model.unembed,
            vocab,
            cap,
            pack=getattr(model, "proof_pack", None),
        )
        return logits_flat.reshape(B, W, vocab)

    if gpu and M > inkling_head.MAX_PANEL_ROWS:
        parts = []
        step = inkling_head.MAX_PANEL_ROWS
        for start in range(0, M, step):
            chunk_logits, _ = inkling_head.head_logits(
                h_flat[:, start : min(M, start + step), :],
                model.unembed,
                vocab,
                cap,
                pack=getattr(model, "proof_pack", None),
            )
            parts.append(chunk_logits)
        return mx.concatenate(parts, axis=1).reshape(B, W, vocab)

    return model.head(hidden_bxw)


def _batch_verify_weights(model: Any) -> list[mx.array]:
    """All model parameters plus non-parameter joined projection arrays to pin for replay."""
    if model is None:
        return []
    from mtplx.engine import sites

    arrays = sites.module_weights(model)
    seen = {id(a) for a in arrays}
    for layer in getattr(model, "layers", ()):
        for attr in ("_joined_all", "_joined_qgrs"):
            arr = getattr(layer, attr, None)
            if isinstance(arr, mx.array) and id(arr) not in seen:
                seen.add(id(arr))
                arrays.append(arr)
        for attr in ("_joined_affine_all", "_joined_affine_qgr"):
            aff = getattr(layer, attr, None)
            if isinstance(aff, AffineWeight):
                for arr in (aff.codes, aff.scales, aff.biases):
                    if isinstance(arr, mx.array) and id(arr) not in seen:
                        seen.add(id(arr))
                        arrays.append(arr)
    return arrays


def _batch_verify_named_weights(model: Any) -> list[tuple[str, Any]]:
    if model is None or not hasattr(model, "parameters"):
        return []
    from mlx.utils import tree_flatten

    return [
        (name, value)
        for name, value in tree_flatten(model.parameters())
        if hasattr(value, "nbytes")
    ]


def _batch_verify_extra_tables() -> list[mx.array]:
    """Process-lifetime tables created outside ``model.parameters()`` (``_joined_sb`` and
    ``_joined_proj_tables``), matching ``engine_site.weight_tables()`` without triggering
    ``engine_site.load_early()`` during CPU-only runs."""
    from ..model import _joined_proj_tables
    from .attn_input import _joined_sb

    tables: list[mx.array] = []
    seen: set[int] = set()
    for _ref, (table, _offsets) in list(_joined_sb.values()):
        if table is not None and id(table) not in seen:
            seen.add(id(table))
            tables.append(table)
    for _ref, arrays in list(_joined_proj_tables.values()):
        for array in arrays:
            if array is not None and id(array) not in seen:
                seen.add(id(array))
                tables.append(array)
    return tables


def _make_batch_output_namer(n_captures: int):
    def _output_name(index: int) -> str:
        if index == 0:
            return "logits"
        if index <= n_captures:
            return f"capture[{index - 1}]"
        visit, part = divmod(index - 1 - n_captures, 6)
        return f"visit[{visit}].{('k_rows', 'v_rows', 'k_taps', 'v_taps', 'attn_taps', 'mlp_taps')[part]}"

    return _output_name


def batch_verify_site(model: Any):
    """The process's native ``ReplaySite`` for ``batch_verify_step`` attached to ``model``.

    Uses ``fence_strided=False`` (all inputs are read-only) and ``split=0`` so every
    replayed batch verify step executes across all 48 visits in 1 Metal command buffer.
    """
    replay = getattr(model, _BATCH_VERIFY_SITE_ATTR, None)
    if replay is None:
        from mtplx.engine import sites

        n_captures = len(getattr(model, "capture_ids", ()))
        replay = sites.site_for(
            model,
            _BATCH_VERIFY_SITE_ATTR,
            BATCH_VERIFY_SITE_NAME,
            weights=_batch_verify_weights,
            pin_operands=True,
            names=_batch_verify_named_weights,
            output_names=_make_batch_output_namer(n_captures),
            fence_strided=False,
            split=0,
        )
        replay.pin_before_each_recording(_batch_verify_extra_tables)
    return replay


def batch_verify_program_key(
    batch_size: int,
    total_width: int,
    stream_dtype,
    kv_caps: tuple[int, ...],
    nsplits_per_visit: tuple[int, ...],
    capture_ids: tuple[int, ...] = (),
) -> tuple[Any, ...]:
    """Stable ``ReplaySite`` geometry key for ``batch_verify_step``.

    Buckets attention splits strictly into the 5 fixed tiers ``(1, 4, 8, 16, 32)`` across
    0..200K context so program cache cardinality stays bounded.
    """
    return (
        int(batch_size),
        int(total_width),
        str(stream_dtype),
        tuple(int(c) for c in kv_caps),
        tuple(int(s) for s in nsplits_per_visit),
        tuple(int(c) for c in capture_ids),
    )


def prepare_batch_verify_inputs(
    model,
    ids_bxw,
    batch_cache: list[Any],
    *,
    capture_ids=(),
) -> BatchVerifyPrepared:
    """Prepare pure-array flat inputs and static ``ReplaySite`` keys OUTSIDE the recorded graph.

    Flat input order (``4 + 6 * n_visits`` arrays, zero buffer aliasing across visits):
      ``[ids, off_all, hs_all, hc_all, kv0.k, kv0.v, c0_0..c0_3, ...]``

    where ``off_all``, ``hs_all``, and ``hc_all`` are compact ``[n_visits, B]`` int32 arrays
    built from host cursor lists (zero GPU syncs on steady-state rounds), and every ``nsplits``
    tier is bucketed outside the recorded closure into ``(1, 4, 8, 16, 32)``.
    """
    if isinstance(ids_bxw, mx.array):
        ids = ids_bxw if ids_bxw.dtype == mx.int32 else ids_bxw.astype(mx.int32)
    else:
        ids = mx.array(ids_bxw, dtype=mx.int32)
    if ids.ndim != 2:
        raise ValueError(f"batch_verify_step expects [B, W] token ids; got {tuple(ids.shape)}")
    B, W = int(ids.shape[0]), int(ids.shape[1])
    n_visits = len(model.visit_order)
    if len(batch_cache) < 2 * n_visits:
        raise ValueError("Inkling batch_verify_step requires attention and conv state per visit")

    cfg = model.config
    first_layer = model.layers[0]
    head_dim = int(cfg.get("head_dim") or first_layer.q_scale.shape[1])
    kv_heads = int(
        cfg.get("num_key_value_heads")
        or (int(first_layer.convs[0].weight.shape[1]) // head_dim)
    )
    window_size = int(cfg["sliding_window_size"])
    stream_dtype = model.embed_tokens.weight.dtype
    conv_keep = int(first_layer.convs[0].size) - 1 if model.layers else 3
    capture_tuple = tuple(int(c) for c in capture_ids)

    hs_rows: list[list[int]] = []
    hc_rows: list[list[int]] = []
    off_rows: list[list[int]] = []
    kv_caps: list[int] = []
    nsplits_list: list[int] = []
    visit_arrays: list[mx.array] = []

    for visit, index in enumerate(model.visit_order):
        layer = model.layers[index]
        kv = batch_cache[2 * visit]
        conv = batch_cache[2 * visit + 1]

        hs_list, hc_list, off_list = ensure_fast_batch_kv(
            kv, B, kv_heads, head_dim, stream_dtype
        )
        hs_rows.append(hs_list)
        hc_rows.append(hc_list)
        off_rows.append(off_list)
        kv_caps.append(int(kv.keys.shape[2]))
        max_hist = max(hc_list) if hc_list else 0
        win = window_size if layer.sliding else 0
        nsplits_list.append(_choose_attention_splits(max_hist, win, batch_size=B))

        visit_arrays.append(kv.keys)
        visit_arrays.append(kv.values)
        for s in range(4):
            tail = conv[s]
            if tail is None:
                width = int(layer.convs[s].weight.shape[1])
                tail = mx.zeros((B, conv_keep, width), dtype=mx.float32)
            visit_arrays.append(tail)

    off_all = mx.array(off_rows, dtype=mx.int32)
    hs_all = mx.array(hs_rows, dtype=mx.int32)
    hc_all = mx.array(hc_rows, dtype=mx.int32)
    flat_inputs = [ids, off_all, hs_all, hc_all, *visit_arrays]

    kv_caps_tuple = tuple(kv_caps)
    nsplits_tuple = tuple(nsplits_list)
    geometry = batch_verify_program_key(
        B, W, stream_dtype, kv_caps_tuple, nsplits_tuple, capture_tuple
    )
    family = (B, W, str(stream_dtype), capture_tuple)
    kin = (B, W, str(stream_dtype), nsplits_tuple, capture_tuple)
    return BatchVerifyPrepared(
        flat_inputs=flat_inputs,
        geometry=geometry,
        family=family,
        kin=kin,
        kv_caps=kv_caps_tuple,
        nsplits_per_visit=nsplits_tuple,
        capture_tuple=capture_tuple,
        batch_size=B,
        total_width=W,
        n_visits=n_visits,
        conv_keep=conv_keep,
    )


def flatten_batch_verify_outputs(
    logits: mx.array,
    features: list[mx.array],
    pending: BatchVerifyPending,
) -> list[mx.array]:
    """Pack ``(logits, features, pending)`` into the flat output list for ``ReplaySite``."""
    out: list[mx.array] = [logits, *features]
    for k_row, v_row, taps in zip(pending.k_rows, pending.v_rows, pending.conv_taps):
        out.extend((k_row, v_row, taps[0], taps[1], taps[2], taps[3]))
    return out


def unflatten_batch_verify_outputs(
    flat_outputs: list[mx.array],
    n_captures: int,
    n_visits: int,
    batch_size: int,
    total_width: int,
    conv_keep: int,
) -> tuple[mx.array, list[mx.array], BatchVerifyPending]:
    """Unpack ``ReplaySite`` flat outputs back into ``(logits, features, BatchVerifyPending)``."""
    logits = flat_outputs[0]
    features = list(flat_outputs[1 : 1 + n_captures])
    rest = flat_outputs[1 + n_captures :]
    expected = 6 * n_visits
    if len(rest) != expected:
        raise ValueError(
            f"batch_verify_step flat outputs length mismatch: got {len(rest)}, expected {expected}"
        )
    pending_k: list[mx.array] = []
    pending_v: list[mx.array] = []
    pending_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
    for base in range(0, expected, 6):
        k_row, v_row, k_tap, v_tap, attn_tap, mlp_tap = rest[base : base + 6]
        pending_k.append(k_row)
        pending_v.append(v_row)
        pending_taps.append((k_tap, v_tap, attn_tap, mlp_tap))
    pending = BatchVerifyPending(
        k_rows=pending_k,
        v_rows=pending_v,
        conv_taps=pending_taps,
        total_width=total_width,
        batch_size=batch_size,
        conv_keep=conv_keep,
        taps_23_contiguous=True,
    )
    return logits, features, pending


def _batch_verify_flat_forward(
    model,
    flat_inputs: list[mx.array],
    *,
    B: int,
    W: int,
    capture_tuple: tuple[int, ...],
    nsplits_per_visit: tuple[int, ...],
    gpu: bool,
) -> list[mx.array]:
    """Pure-array forward body recorded & replayed by ``ReplaySite`` (``inkling.batch_verify``).

    On the GPU path this closure executes ZERO Python scalar reads, ZERO ``.item()``,
    ZERO ``.tolist()``, and ZERO mid-forward ``mx.eval()`` calls so every Metal launch
    shape and count is 100% static for single-command-buffer native replay.
    """
    M = B * W
    n_visits = len(model.visit_order)
    cfg = model.config
    window_size = int(cfg["sliding_window_size"])

    ids = flat_inputs[0]
    off_all = flat_inputs[1]
    hs_all = flat_inputs[2]
    hc_all = flat_inputs[3]

    x_bxw = model.embed_tokens(ids)
    stream_dtype = x_bxw.dtype
    D = int(x_bxw.shape[2])
    x_flat = x_bxw.reshape(1, M, D)

    closed_flat: list[mx.array] = []
    captured: dict[int, mx.array] = {}
    capture_set = set(capture_tuple)

    entry = None
    entry_blocks: list[mx.array] = []
    pass_msgs: list[mx.array] | None = None

    pending_k: list[mx.array] = []
    pending_v: list[mx.array] = []
    pending_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []

    for visit, index in enumerate(model.visit_order):
        if index == model.start:
            if visit == model.start:
                entry = x_flat
                entry_blocks = list(closed_flat)
                pass_msgs = None
            else:
                prior = [*closed_flat[len(entry_blocks) + 1 :], x_flat]
                messages_stack = None
                if (
                    gpu
                    and stream_dtype in _STREAM_DTYPES
                    and len(prior) <= 5
                    and D % 128 == 0
                    and D <= 4096
                ):
                    from . import read as fast_read

                    try:
                        dummy_q = model.final_query.reshape(-1)[:D].reshape(1, D)
                        messages_stack = fast_read.depth_keys(prior[-1], list(prior[:-1]), dummy_q, model.eps)
                    except (launch_limits.GroupRefused, RuntimeError):
                        messages_stack = None
                if messages_stack is None:
                    messages_stack = mx.fast.rms_norm(
                        mx.stack(prior, axis=-2).astype(mx.float32), None, model.eps
                    )
                if gpu and int(messages_stack.shape[2]) <= 128:
                    from . import pass_messages as fast_pass_messages

                    try:
                        pass_msgs = fast_pass_messages.batched_rows(messages_stack, model.message_queries)
                    except (launch_limits.GroupRefused, RuntimeError):
                        pass_msgs = [
                            stock_messages(model.message_queries[k], messages_stack, D**-0.5)
                            for k in range(int(model.message_queries.shape[0]))
                        ]
                else:
                    pass_msgs = [
                        stock_messages(model.message_queries[k], messages_stack, D**-0.5)
                        for k in range(int(model.message_queries.shape[0]))
                    ]
                x_flat = entry
                x_bxw = x_flat.reshape(B, W, D)
                closed_flat = list(entry_blocks)

        if visit in capture_set:
            captured[visit] = x_bxw

        msg_flat = (
            pass_msgs[index - model.start]
            if (model.start <= index < model.end and pass_msgs is not None)
            else None
        )

        layer = model.layers[index]
        base = 4 + 6 * visit
        kv_keys = flat_inputs[base]
        kv_values = flat_inputs[base + 1]
        conv0 = flat_inputs[base + 2]
        conv1 = flat_inputs[base + 3]
        conv2 = flat_inputs[base + 4]
        conv3 = flat_inputs[base + 5]

        # Zero-copy slice views into compact [n_visits, B] cursor buffers (no Gather launches).
        off_arr = off_all[visit : visit + 1].reshape(B)
        hs_arr = hs_all[visit : visit + 1].reshape(B)
        hc_arr = hc_all[visit : visit + 1].reshape(B)

        # Stage A: Pre-attention depth read + controllers + input norms (flattened [1, M, D]).
        q_in, k_in, v_in = _batch_attn_inputs(layer, x_flat, closed_flat, msg_flat, gpu=gpu)

        # Stage A2+A3+A4: Single-dispatch fused Q/Rel/sink/gate/K/V + K/V short conv + heads
        # (cuts 216 launches/step across 48 visits vs unfused projections + 2x sconv + heads).
        proj_fused = batch_project(
            layer, q_in, k_in, v_in, conv0, conv1, off_arr, B=B, W=W, use_metal=gpu
        )
        if proj_fused is not None:
            (
                q_heads_bxw,
                rel_bxw,
                sink_bxw,
                gate_bxw,
                k_rows,
                v_rows,
                k_lin_bxw,
                v_lin_bxw,
            ) = proj_fused
        else:
            q_lin, gate_lin, r_lin, sink_lin, k_lin, v_lin = _batch_project_qkv(
                layer, q_in, k_in, v_in, gpu=gpu
            )
            k_lin_bxw = k_lin.reshape(B, W, -1)
            v_lin_bxw = v_lin.reshape(B, W, -1)
            change_k = None if layer.convs[0].dynamic is None else stock_linear(k_in, layer.convs[0].dynamic).reshape(B, W, -1)
            change_v = None if layer.convs[1].dynamic is None else stock_linear(v_in, layer.convs[1].dynamic).reshape(B, W, -1)

            k_conv = batch_short_conv(
                k_lin_bxw, conv0, layer.convs[0].weight, change_k, use_metal=gpu
            )
            v_conv = batch_short_conv(
                v_lin_bxw, conv1, layer.convs[1].weight, change_v, use_metal=gpu
            )

            q_heads_bxw, rel_bxw, k_rows, v_rows = batch_heads(
                layer,
                q_lin.reshape(B, W, -1),
                r_lin.reshape(B, W, -1),
                k_conv,
                v_conv,
                off_arr,
                use_metal=gpu,
            )
            sink_bxw = sink_lin.reshape(B, W, -1)
            gate_bxw = gate_lin.reshape(B, W, -1)

        # Stage B1: Relative profile projection (reuses NAX profile kernel on M5 when eligible).
        if gpu and rel_bxw.dtype == mx.bfloat16:
            from . import nax_profile

            prof_bxw = nax_profile.profile(
                rel_bxw.reshape(1, M, int(rel_bxw.shape[2]), int(rel_bxw.shape[3])),
                layer.rel_basis,
                lambda: rel_bxw @ layer.rel_basis.astype(rel_bxw.dtype),
            ).reshape(B, W, int(rel_bxw.shape[2]), -1)
        else:
            prof_bxw = rel_bxw @ layer.rel_basis.astype(rel_bxw.dtype)

        # Stage B2: Zero-copy in-place relative attention + sink + inline sigmoid(gate).
        hg_bxw = batch_rel_attend(
            q_heads_bxw,
            kv_keys,
            kv_values,
            k_rows,
            v_rows,
            prof_bxw,
            sink_bxw,
            gate_bxw,
            hs_arr,
            hc_arr,
            window=window_size if layer.sliding else 0,
            nsplits=nsplits_per_visit[visit],
            use_metal=gpu,
        )

        # Stage C: Single-dispatch fused output projection + attention short conv + residual
        # (cuts 48 launches/step across 48 visits and eliminates [B, W, D] intermediate DRAM round-trip).
        stage_c = batch_attn_output(
            hg_bxw,
            layer.out,
            layer.convs[2].weight,
            conv2,
            x_bxw,
            boundary=bool(layer.boundary),
            use_metal=gpu,
        )
        if stage_c is not None:
            residual_bxw, attn_bxw = stage_c
        else:
            attn_bxw = batch_skinny_linear(
                hg_bxw.reshape(1, M, -1), layer.out, use_metal=gpu
            ).reshape(B, W, D)
            residual_bxw = batch_short_conv(
                attn_bxw,
                conv2,
                layer.convs[2].weight,
                None,
                add=None if layer.boundary else x_bxw,
                out_dtype=mx.float32,
                use_metal=gpu,
            )
        if layer.boundary:
            closed_flat.append(x_flat)

        # Stage D: Pre-FFN depth read + MLP controller (flattened [1, M, D]).
        ffn_source_flat = _batch_ffn_source(
            layer, residual_bxw.reshape(1, M, D), closed_flat, msg_flat, stream_dtype, gpu=gpu
        )

        # Stage E: Routed MoE block + batched MLP short conv + residual.
        x_bxw, mlp_taps = _batch_experts_and_conv(
            layer, ffn_source_flat, residual_bxw, conv3, stream_dtype, gpu=gpu
        )
        x_flat = x_bxw.reshape(1, M, D)

        pending_k.append(k_rows)
        pending_v.append(v_rows)
        pending_taps.append((k_lin_bxw, v_lin_bxw, attn_bxw, mlp_taps))

    # Final depth read + final norm.
    hidden_flat = None
    if (
        gpu
        and bool(cfg["attn_res_normalize_values"])
        and _can_use_fast_read(x_flat, closed_flat, model.final_norm, gpu=True)
    ):
        from . import read as fast_read

        try:
            (out,) = fast_read.read(
                x_flat.reshape(M, D),
                [c.reshape(M, D) for c in closed_flat],
                model.final_query,
                model.eps,
                mode=0,
                gains=[model.final_norm],
            )
            hidden_flat = out.reshape(1, M, D)
        except (launch_limits.GroupRefused, RuntimeError):
            hidden_flat = None
    if hidden_flat is None:
        last = read_blocks(
            closed_flat,
            x_flat,
            model.final_query,
            model.eps,
            cfg["attn_res_normalize_values"],
        )[..., 0, :]
        hidden_flat = norm(last, model.final_norm, model.eps).astype(stream_dtype)
    hidden_bxw = hidden_flat.reshape(B, W, D)

    if n_visits in capture_set:
        captured[n_visits] = hidden_bxw

    logits = _batch_head_logits(model, hidden_bxw, gpu=gpu)
    features = [captured[i] for i in capture_tuple]
    out: list[mx.array] = [logits, *features]
    for k_row, v_row, taps in zip(pending_k, pending_v, pending_taps):
        out.extend((k_row, v_row, taps[0], taps[1], taps[2], taps[3]))
    return out


def batch_verify_step(
    model,
    ids_bxw,
    batch_cache: list[Any],
    *,
    capture_ids=(),
    use_metal: bool | None = None,
    _replay_site=None,
) -> tuple[mx.array, list[mx.array], BatchVerifyPending]:
    """Compiled-Metal batched speculative verify forward across all 48 Inkling visits.

    Reads committed KV caches and short-convolution tails **in-place without mutating
    them**; call ``batch_commit_step`` afterwards to commit each row's accepted prefix.

    When running on Metal GPU with the native replay engine enabled (default ON;
    ``MTPLX_INKLING_BATCH_NATIVE_REPLAY=0`` rolls back to eager Metal MLX), routes
    through ``ReplaySite("inkling.batch_verify", fence_strided=False, split=0)`` so
    every steady-state verify step executes all 48 visits in 1 Metal command buffer.
    """
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    prepared = prepare_batch_verify_inputs(
        model, ids_bxw, batch_cache, capture_ids=capture_ids
    )
    B = prepared.batch_size
    W = prepared.total_width
    n_visits = prepared.n_visits
    n_captures = len(prepared.capture_tuple)
    conv_keep = prepared.conv_keep

    replay = _replay_site
    if replay is None and gpu and B >= 2 and batch_native_replay_enabled():
        from mtplx.engine import runtime as engine_runtime

        if engine_runtime.enabled():
            replay = batch_verify_site(model)

    if replay is not None and not replay.declined():
        started = time.perf_counter()
        if replay.plan(prepared.geometry, family=prepared.family):
            flat_inputs = prepared.flat_inputs
            ticket = replay.begin(
                prepared.geometry,
                flat_inputs,
                planned=True,
                started=started,
                kin=prepared.kin,
            )
            if ticket.native:
                outputs = ticket.outputs
                ticket.finish(outputs)
                del flat_inputs
                return unflatten_batch_verify_outputs(
                    outputs, n_captures, n_visits, B, W, conv_keep
                )
            # Keep compact cursor buffers alive across ticket.finish(mx.eval) so MLX never
            # recycles them as temporary working buffers (keeping clobbered == ()).
            cursor_keep = flat_inputs[:4]
            try:
                flat_outputs = _batch_verify_flat_forward(
                    model,
                    flat_inputs,
                    B=B,
                    W=W,
                    capture_tuple=prepared.capture_tuple,
                    nsplits_per_visit=prepared.nsplits_per_visit,
                    gpu=gpu,
                )
                del flat_inputs
                ticket.finish(flat_outputs)
            except BaseException as exc:
                ticket.abandon("forward_error", repr(exc))
                raise
            finally:
                del cursor_keep
            return unflatten_batch_verify_outputs(
                flat_outputs, n_captures, n_visits, B, W, conv_keep
            )

    flat_outputs = _batch_verify_flat_forward(
        model,
        prepared.flat_inputs,
        B=B,
        W=W,
        capture_tuple=prepared.capture_tuple,
        nsplits_per_visit=prepared.nsplits_per_visit,
        gpu=gpu,
    )
    return unflatten_batch_verify_outputs(
        flat_outputs, n_captures, n_visits, B, W, conv_keep
    )


def pregrow_fast_batch_kv(
    batch_cache: list[Any] | None,
    grow_tokens: int,
    *,
    bank_step: int = 512,
) -> int:
    """Pre-grow any global ``BatchKVCache`` banks that lack room for ``grow_tokens``.

    Called AFTER memory headroom is approved by ``_prepare_decode_round_memory`` and BEFORE
    ``batch_verify_step`` so ``ReplaySite("inkling.batch_verify")`` warms and compiles a
    single steady-state program instead of recompiling when global KV banks grow mid-decode.
    Uses the exact rounding step priced by ``estimate_batch_kv_growth_bytes`` and kicks off
    an asynchronous GPU evaluation (``mx.async_eval``) with zero host syncs.
    """
    if not batch_cache:
        return 0
    step_tokens = max(1, int(grow_tokens))
    default_step = max(1, int(bank_step))
    grown_count = 0
    grown_arrays: list[mx.array] = []
    for entry in batch_cache:
        if not isinstance(entry, BatchKVCache):
            continue
        keys = getattr(entry, "keys", None)
        values = getattr(entry, "values", None)
        if keys is None or values is None:
            continue
        cap = int(keys.shape[2])
        if hasattr(entry, "_mtplx_bank_end"):
            be = entry._mtplx_bank_end
            cur_end = max(be) if be else 0
            step = default_step
        else:
            cur_end = int(getattr(entry, "_idx", 0) or 0)
            step = max(1, int(getattr(entry, "step", 256) or 256))
        need = cur_end + step_tokens
        if need <= cap:
            continue
        new_cap = -(-need // step) * step
        pad_shape = (int(keys.shape[0]), int(keys.shape[1]), new_cap - cap, int(keys.shape[3]))
        entry.keys = mx.concatenate([keys, mx.zeros(pad_shape, keys.dtype)], axis=2)
        entry.values = mx.concatenate([values, mx.zeros(pad_shape, values.dtype)], axis=2)
        grown_arrays.append(entry.keys)
        grown_arrays.append(entry.values)
        grown_count += 1
    if grown_arrays and _metal_gpu_active() and _batch_commit_async_enabled():
        mx.async_eval(*grown_arrays)
    return grown_count


def _write_prefix(kv, k_rows, v_rows, start, n, offsets, pair, *, ring):
    """Write only accepted rows, after all stop and cancellation cuts."""
    if (
        pair is None
        or k_rows.shape[2] > kv.keys.shape[2]
        or k_rows.shape[-1] % 4
        or k_rows.dtype not in _STREAM_DTYPES
        or not (kv.keys.dtype == kv.values.dtype == k_rows.dtype == v_rows.dtype)
    ):
        kv.keys[:, :, start : start + n, :] = k_rows[:, :, :n, :]
        kv.values[:, :, start : start + n, :] = v_rows[:, :, :n, :]
        return

    write, count = pair
    # The native writer takes the newest ring row, or the next free bank row.
    base = (start - 1) % kv.keys.shape[2] if ring else start
    at = offsets.get(base)
    if at is None:
        at = offsets[base] = mx.array([base], mx.uint32)
    kv.keys, kv.values = write(kv.keys, kv.values, k_rows, v_rows, at, count, count, ring)


def _commit_fast_batch_kv_step(
    kv,
    k_rows: mx.array,
    v_rows: mx.array,
    kept: list[int],
    *,
    scatter_cache: dict,
    offset_cache: dict,
    bank_step: int = 512,
    pair=None,
) -> None:
    """Commit aligned prefixes by slice or paired write, scattering independent cursors."""
    B = len(kept)
    uniform_kept = len(set(kept)) == 1
    if uniform_kept:
        k0 = kept[0]
        if isinstance(kv, BatchRotatingKVCache) and hasattr(kv, "_mtplx_ring_write"):
            max_size = int(kv.max_size)
            rw = kv._mtplx_ring_write
            rc = kv._mtplx_ring_count
            offs = kv._mtplx_offset_list
            if len(set(rw)) == 1 and k0 <= max_size and rw[0] + k0 <= max_size:
                w0 = rw[0]
                _write_prefix(kv, k_rows, v_rows, w0, k0, offset_cache, pair, ring=True)
                new_w = (w0 + k0) % max_size
                for b in range(B):
                    rw[b] = new_w
                    rc[b] = min(max_size, rc[b] + k0)
                    offs[b] += k0
                off_key = (tuple(offs), kv.offset.dtype)
                off_arr = offset_cache.get(off_key)
                if off_arr is None:
                    off_arr = offset_cache[off_key] = mx.array(offs, dtype=kv.offset.dtype)
                kv.offset = off_arr
                return
        elif isinstance(kv, BatchKVCache) and hasattr(kv, "_mtplx_bank_start"):
            be = kv._mtplx_bank_end
            offs = kv._mtplx_offset_list
            if len(set(be)) == 1:
                e0 = be[0]
                need = e0 + k0
                cap = int(kv.keys.shape[2])
                if need > cap:
                    new_cap = -(-need // bank_step) * bank_step
                    pad_shape = (B, int(k_rows.shape[1]), new_cap - cap, int(kv.keys.shape[3]))
                    kv.keys = mx.concatenate([kv.keys, mx.zeros(pad_shape, kv.keys.dtype)], axis=2)
                    kv.values = mx.concatenate([kv.values, mx.zeros(pad_shape, kv.values.dtype)], axis=2)
                _write_prefix(kv, k_rows, v_rows, e0, k0, offset_cache, pair, ring=False)
                for b in range(B):
                    be[b] = need
                    offs[b] += k0
                off_key = (tuple(offs), kv.offset.dtype)
                off_arr = offset_cache.get(off_key)
                if off_arr is None:
                    off_arr = offset_cache[off_key] = mx.array(offs, dtype=kv.offset.dtype)
                kv.offset = off_arr
                kv._idx = need
                return

    commit_fast_batch_kv(
        kv,
        k_rows,
        v_rows,
        kept,
        scatter_cache=scatter_cache,
        bank_step=bank_step,
    )


def _collect_nested_arrays(tree, out: list[mx.array]) -> None:
    stack = [tree]
    while stack:
        item = stack.pop()
        if isinstance(item, mx.array):
            out.append(item)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)


def batch_commit_step(
    batch_cache: list[Any],
    features: list[mx.array],
    pending: BatchVerifyPending,
    kept_by_row,
    *,
    drafter=None,
    trunk_entries: int | None = None,
    use_metal: bool | None = None,
) -> None:
    """Commit per-row ragged verified prefixes from ``batch_verify_step``.

    Updates every visit's KV cache with zero host syncs (contiguous 2-launch slice fast
    path when uniform & aligned, else shared-index O(sum(kept)) scatter), batches paired
    visits' short-conv rollbacks into 1 dispatch per 2 visits (24 Metal launches instead of
    48 when prior tails are known contiguous), advances the drafter, and kicks off
    asynchronous GPU evaluation (``mx.async_eval``) so commit work overlaps host bookkeeping.
    """
    kept = [int(k) for k in kept_by_row]
    total = int(pending.total_width)
    if not kept or len(kept) != pending.batch_size or any(not 1 <= k <= total for k in kept):
        raise ValueError(
            f"batch_commit_step requires {pending.batch_size} keep counts in 1..{total}; got {kept}"
        )
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    kept_arr = mx.array(kept, dtype=mx.int32)
    scatter_cache: dict = {}
    offset_cache: dict = {}
    n_visits = len(pending.k_rows)
    async_arrays: list[mx.array] = []
    want_async = gpu and _batch_commit_async_enabled()

    for visit in range(n_visits):
        kv = batch_cache[2 * visit]
        _commit_fast_batch_kv_step(
            kv,
            pending.k_rows[visit],
            pending.v_rows[visit],
            kept,
            scatter_cache=scatter_cache,
            offset_cache=offset_cache,
        )
        if want_async and kv.keys is not None and kv.values is not None:
            async_arrays.append(kv.keys)
            async_arrays.append(kv.values)

    can_pair = gpu and bool(pending.taps_23_contiguous)
    visit = 0
    while visit < n_visits:
        conv_a = batch_cache[2 * visit + 1]
        prevs_a = [conv_a[s] for s in range(4)]
        keep_a = int(prevs_a[0].shape[1]) if prevs_a[0] is not None else int(pending.conv_keep)
        a_contig = (
            can_pair
            and keep_a >= 1
            and all(p is not None for p in prevs_a)
            and getattr(conv_a, "_mtplx_contiguous_tail_ids", None) == tuple(id(p) for p in prevs_a)
        )
        if a_contig and visit + 1 < n_visits:
            conv_b = batch_cache[2 * (visit + 1) + 1]
            prevs_b = [conv_b[s] for s in range(4)]
            keep_b = int(prevs_b[0].shape[1]) if prevs_b[0] is not None else int(pending.conv_keep)
            b_contig = (
                keep_b == keep_a
                and all(p is not None for p in prevs_b)
                and getattr(conv_b, "_mtplx_contiguous_tail_ids", None) == tuple(id(p) for p in prevs_b)
            )
            if b_contig:
                new_a, new_b = batch_rollback_conv_pair(
                    prevs_a,
                    pending.conv_taps[visit],
                    prevs_b,
                    pending.conv_taps[visit + 1],
                    kept_arr,
                    keep_a,
                    use_metal=True,
                )
                for s in range(4):
                    conv_a[s] = new_a[s]
                    conv_b[s] = new_b[s]
                object.__setattr__(conv_a, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_a))
                object.__setattr__(conv_b, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_b))
                if want_async:
                    async_arrays.extend(new_a)
                    async_arrays.extend(new_b)
                visit += 2
                continue

        new_tails = batch_rollback_conv(
            prevs_a, pending.conv_taps[visit], kept_arr, keep_a, use_metal=gpu
        )
        for s in range(4):
            conv_a[s] = new_tails[s]
        if gpu:
            object.__setattr__(conv_a, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_tails))
        if want_async:
            async_arrays.extend(new_tails)
        visit += 1

    if drafter is not None:
        offset = 2 * n_visits if trunk_entries is None else int(trunk_entries)
        drafter_caches = batch_cache[offset:]
        drafter.observe_batch(features, drafter_caches, kept, total)
        if want_async:
            for c in drafter_caches:
                if hasattr(c, "state"):
                    _collect_nested_arrays(c.state, async_arrays)

    if want_async and async_arrays:
        mx.async_eval(*async_arrays)


# ---------------------------------------------------------------------------
# 7b. Batched DFlash2 Tree Verify Forward & Deferred Ragged Tree Commit
# ---------------------------------------------------------------------------

@dataclass
class BatchTreeVerifyPending:
    """Deferred KV & short-convolution panel data emitted by ``batch_tree_verify_step``."""

    k_rows: list[mx.array]
    v_rows: list[mx.array]
    conv_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]]
    total_width: int
    batch_size: int
    tree_widths: tuple[int, ...]
    conv_keep: int = 3
    taps_23_contiguous: bool = False


@dataclass
class BatchTreeVerifyPrepared:
    """Host-prepared pure-array inputs and static replay key for ``batch_tree_verify_step``."""

    flat_inputs: list[mx.array]
    geometry: tuple[Any, ...]
    family: tuple[Any, ...]
    kin: tuple[Any, ...]
    kv_caps: tuple[int, ...]
    nsplits_per_visit: tuple[int, ...]
    capture_tuple: tuple[int, ...]
    batch_size: int
    total_width: int
    tree_widths: tuple[int, ...]
    n_visits: int
    conv_keep: int


def _pack_batch_trees(
    trees: Sequence[Any],
    conv_size: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, int, tuple[int, ...]]:
    """Pack ``B`` heterogeneous ``DraftTree`` objects into padded ``[B, W]`` arrays.

    Padded tail rows ``w >= tree.width`` are isolated (depth 0, self-only ancestor mask,
    valid root token) so they never influence any real node ``0 .. tree.width - 1``.
    """
    import numpy as np

    if not trees:
        raise ValueError("batch_tree_verify_step requires at least one DraftTree")
    B = len(trees)
    tree_widths = tuple(int(t.width) for t in trees)
    W = max(tree_widths)
    if W < 1 or W > 32:
        raise ValueError(f"Batched tree verify width must be in 1..32; got {W}")
    ksize = int(conv_size)
    keep = ksize - 1

    ids_np = np.zeros((B, W), dtype=np.int32)
    anc_np = np.zeros((B, W), dtype=np.uint32)
    dep_np = np.zeros((B, W), dtype=np.int32)
    hidx_np = np.zeros((B, W, ksize), dtype=np.int32)

    for b, tree in enumerate(trees):
        tw = tree_widths[b]
        ids_np[b, :tw] = np.asarray(tree.tokens[:tw], dtype=np.int32)
        anc_np[b, :tw] = np.asarray(tree.ancestor_masks[:tw], dtype=np.uint32)
        dep_np[b, :tw] = np.asarray(tree.depths[:tw], dtype=np.int32)
        anc_conv = tree.conv_ancestor_indices(ksize)
        hidx_np[b, :tw, :] = np.clip(keep + anc_conv[:tw], 0, keep + tw - 1).astype(np.int32)
        if tw < W:
            ids_np[b, tw:] = ids_np[b, 0]
            dep_np[b, tw:] = 0
            for w in range(tw, W):
                anc_np[b, w] = np.uint32(1 << w)
                hidx_np[b, w, :] = hidx_np[b, 0, :]

    return (
        mx.array(ids_np, dtype=mx.int32),
        mx.array(anc_np, dtype=mx.uint32),
        mx.array(dep_np, dtype=mx.int32),
        mx.array(hidx_np, dtype=mx.int32),
        W,
        tree_widths,
    )


def batch_tree_verify_site(model: Any):
    """The process's native ``ReplaySite`` for ``batch_tree_verify_step`` attached to ``model``."""
    replay = getattr(model, _BATCH_TREE_VERIFY_SITE_ATTR, None)
    if replay is None:
        from mtplx.engine import sites

        n_captures = len(getattr(model, "capture_ids", ()))
        replay = sites.site_for(
            model,
            _BATCH_TREE_VERIFY_SITE_ATTR,
            BATCH_TREE_VERIFY_SITE_NAME,
            weights=_batch_verify_weights,
            pin_operands=True,
            names=_batch_verify_named_weights,
            output_names=_make_batch_output_namer(n_captures),
            fence_strided=False,
            settle_copies=True,
            split=0,
        )
        replay.pin_before_each_recording(_batch_verify_extra_tables)
    return replay


def batch_tree_verify_program_key(
    batch_size: int,
    total_width: int,
    stream_dtype,
    kv_caps: tuple[int, ...],
    nsplits_per_visit: tuple[int, ...],
    capture_ids: tuple[int, ...] = (),
) -> tuple[Any, ...]:
    """Stable ``ReplaySite`` geometry key for ``batch_tree_verify_step``."""
    return (
        "tree",
        int(batch_size),
        int(total_width),
        str(stream_dtype),
        tuple(int(c) for c in kv_caps),
        tuple(int(s) for s in nsplits_per_visit),
        tuple(int(c) for c in capture_ids),
    )


def prepare_batch_tree_verify_inputs(
    model,
    trees: Sequence[Any],
    batch_cache: list[Any],
    *,
    capture_ids=(),
    pack_nax: bool = False,
) -> BatchTreeVerifyPrepared:
    """Prepare pure-array flat inputs and static ``ReplaySite`` keys for batched tree verify.

    Flat input order (``7 + 6 * n_visits`` arrays):
      ``[ids, anc_masks, depths, hist_idx, off_all, hs_all, hc_all, kv0.k, kv0.v, c0_0..c0_3, ...]``
    """
    n_visits = len(model.visit_order)
    if len(batch_cache) < 2 * n_visits:
        raise ValueError("Inkling batch_tree_verify_step requires attention and conv state per visit")

    cfg = model.config
    first_layer = model.layers[0]
    head_dim = int(cfg.get("head_dim") or first_layer.q_scale.shape[1])
    kv_heads = int(
        cfg.get("num_key_value_heads")
        or (int(first_layer.convs[0].weight.shape[1]) // head_dim)
    )
    window_size = int(cfg["sliding_window_size"])
    stream_dtype = model.embed_tokens.weight.dtype
    conv_size = int(first_layer.convs[0].size) if model.layers else 4
    conv_keep = conv_size - 1
    capture_tuple = tuple(int(c) for c in capture_ids)

    ids, anc_masks, depths, hist_idx, W, tree_widths = _pack_batch_trees(trees, conv_size)
    B = len(trees)
    # Keep contiguous counts for the ordinary attention kernel on root-only and wide trees.
    pack_nax = pack_nax and 2 <= W <= 16

    hs_rows: list[list[int]] = []
    nax_rows = []
    hc_rows: list[list[int]] = []
    off_rows: list[list[int]] = []
    kv_caps: list[int] = []
    nsplits_list: list[int] = []
    visit_arrays: list[mx.array] = []

    for visit, index in enumerate(model.visit_order):
        layer = model.layers[index]
        kv = batch_cache[2 * visit]
        conv = batch_cache[2 * visit + 1]

        hs_list, hc_list, off_list = ensure_fast_batch_kv(
            kv, B, kv_heads, head_dim, stream_dtype
        )
        hs_rows.append(hs_list)
        hc_rows.append(hc_list)
        off_rows.append(off_list)
        kv_caps.append(int(kv.keys.shape[2]))
        max_hist = max(hc_list) if hc_list else 0
        win = window_size if layer.sliding else 0
        nsplits_list.append(_choose_attention_splits(max_hist, win, batch_size=B))
        if pack_nax:
            # History already lives on the host. Bind the final cursor as data instead of
            # recording scalar maximum/subtract/remainder operations at every visit.
            cap = max(1, kv_caps[-1])
            nax_rows.append([
                (count, count, (start + count - 1) % cap if win and count else 0, win)
                for start, count in zip(hs_list, hc_list)
            ])

        visit_arrays.append(kv.keys)
        visit_arrays.append(kv.values)
        for s in range(4):
            tail = conv[s]
            if tail is None:
                width = int(layer.convs[s].weight.shape[1])
                tail = mx.zeros((B, conv_keep, width), dtype=mx.float32)
            visit_arrays.append(tail)

    off_all = mx.array(off_rows, dtype=mx.int32)
    hs_all = mx.array(hs_rows, dtype=mx.int32)
    hc_all = mx.array(nax_rows, dtype=mx.uint32) if pack_nax else mx.array(hc_rows, dtype=mx.int32)
    flat_inputs = [ids, anc_masks, depths, hist_idx, off_all, hs_all, hc_all, *visit_arrays]

    kv_caps_tuple = tuple(kv_caps)
    nsplits_tuple = tuple(nsplits_list)
    geometry = batch_tree_verify_program_key(
        B, W, stream_dtype, kv_caps_tuple, nsplits_tuple, capture_tuple
    )
    family = ("tree", B, W, str(stream_dtype), capture_tuple)
    kin = ("tree", B, W, str(stream_dtype), nsplits_tuple, capture_tuple)
    return BatchTreeVerifyPrepared(
        flat_inputs=flat_inputs,
        geometry=geometry,
        family=family,
        kin=kin,
        kv_caps=kv_caps_tuple,
        nsplits_per_visit=nsplits_tuple,
        capture_tuple=capture_tuple,
        batch_size=B,
        total_width=W,
        tree_widths=tree_widths,
        n_visits=n_visits,
        conv_keep=conv_keep,
    )


def flatten_batch_tree_verify_outputs(
    logits: mx.array,
    features: list[mx.array],
    pending: BatchTreeVerifyPending,
) -> list[mx.array]:
    """Pack ``(logits, features, pending)`` into the flat output list for ``ReplaySite``."""
    out: list[mx.array] = [logits, *features]
    for k_row, v_row, taps in zip(pending.k_rows, pending.v_rows, pending.conv_taps):
        out.extend((k_row, v_row, taps[0], taps[1], taps[2], taps[3]))
    return out


def unflatten_batch_tree_verify_outputs(
    flat_outputs: list[mx.array],
    n_captures: int,
    n_visits: int,
    batch_size: int,
    total_width: int,
    tree_widths: tuple[int, ...],
    conv_keep: int,
) -> tuple[mx.array, list[mx.array], BatchTreeVerifyPending]:
    """Unpack ``ReplaySite`` flat outputs back into ``(logits, features, BatchTreeVerifyPending)``."""
    logits = flat_outputs[0]
    features = list(flat_outputs[1 : 1 + n_captures])
    rest = flat_outputs[1 + n_captures :]
    expected = 6 * n_visits
    if len(rest) != expected:
        raise ValueError(
            f"batch_tree_verify_step flat outputs length mismatch: got {len(rest)}, expected {expected}"
        )
    pending_k: list[mx.array] = []
    pending_v: list[mx.array] = []
    pending_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
    for base in range(0, expected, 6):
        k_row, v_row, k_tap, v_tap, attn_tap, mlp_tap = rest[base : base + 6]
        pending_k.append(k_row)
        pending_v.append(v_row)
        pending_taps.append((k_tap, v_tap, attn_tap, mlp_tap))
    pending = BatchTreeVerifyPending(
        k_rows=pending_k,
        v_rows=pending_v,
        conv_taps=pending_taps,
        total_width=total_width,
        batch_size=batch_size,
        tree_widths=tree_widths,
        conv_keep=conv_keep,
        taps_23_contiguous=True,
    )
    return logits, features, pending


def _batch_tree_verify_flat_forward(
    model,
    flat_inputs: list[mx.array],
    *,
    B: int,
    W: int,
    capture_tuple: tuple[int, ...],
    nsplits_per_visit: tuple[int, ...],
    gpu: bool,
) -> list[mx.array]:
    """Pure-array batched tree verify forward recorded & replayed by ``ReplaySite``."""
    M = B * W
    n_visits = len(model.visit_order)
    cfg = model.config
    window_size = int(cfg["sliding_window_size"])

    ids = flat_inputs[0]
    anc_masks = flat_inputs[1]
    depths = flat_inputs[2]
    hist_idx = flat_inputs[3]
    off_all = flat_inputs[4]
    hs_all = flat_inputs[5]
    hc_all = flat_inputs[6]

    x_bxw = model.embed_tokens(ids)
    stream_dtype = x_bxw.dtype
    D = int(x_bxw.shape[2])
    x_flat = x_bxw.reshape(1, M, D)

    closed_flat: list[mx.array] = []
    captured: dict[int, mx.array] = {}
    capture_set = set(capture_tuple)

    entry = None
    entry_blocks: list[mx.array] = []
    pass_msgs: list[mx.array] | None = None

    pending_k: list[mx.array] = []
    pending_v: list[mx.array] = []
    pending_taps: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []

    for visit, index in enumerate(model.visit_order):
        if index == model.start:
            if visit == model.start:
                entry = x_flat
                entry_blocks = list(closed_flat)
                pass_msgs = None
            else:
                prior = [*closed_flat[len(entry_blocks) + 1 :], x_flat]
                messages_stack = None
                if (
                    gpu
                    and stream_dtype in _STREAM_DTYPES
                    and len(prior) <= 5
                    and D % 128 == 0
                    and D <= 4096
                ):
                    from . import read as fast_read

                    try:
                        dummy_q = model.final_query.reshape(-1)[:D].reshape(1, D)
                        messages_stack = fast_read.depth_keys(
                            prior[-1], list(prior[:-1]), dummy_q, model.eps
                        )
                    except (launch_limits.GroupRefused, RuntimeError):
                        messages_stack = None
                if messages_stack is None:
                    messages_stack = mx.fast.rms_norm(
                        mx.stack(prior, axis=-2).astype(mx.float32), None, model.eps
                    )
                if gpu and int(messages_stack.shape[2]) <= 128:
                    from . import pass_messages as fast_pass_messages

                    try:
                        pass_msgs = fast_pass_messages.batched_rows(
                            messages_stack, model.message_queries
                        )
                    except (launch_limits.GroupRefused, RuntimeError):
                        pass_msgs = [
                            stock_messages(model.message_queries[k], messages_stack, D**-0.5)
                            for k in range(int(model.message_queries.shape[0]))
                        ]
                else:
                    pass_msgs = [
                        stock_messages(model.message_queries[k], messages_stack, D**-0.5)
                        for k in range(int(model.message_queries.shape[0]))
                    ]
                x_flat = entry
                x_bxw = x_flat.reshape(B, W, D)
                closed_flat = list(entry_blocks)

        if visit in capture_set:
            captured[visit] = x_bxw

        msg_flat = (
            pass_msgs[index - model.start]
            if (model.start <= index < model.end and pass_msgs is not None)
            else None
        )

        layer = model.layers[index]
        base = 7 + 6 * visit
        kv_keys = flat_inputs[base]
        kv_values = flat_inputs[base + 1]
        conv0 = flat_inputs[base + 2]
        conv1 = flat_inputs[base + 3]
        conv2 = flat_inputs[base + 4]
        conv3 = flat_inputs[base + 5]

        off_arr = off_all[visit : visit + 1].reshape(B)
        hs_arr = hs_all[visit : visit + 1].reshape(B)
        nax_params = hc_all[visit] if hc_all.ndim == 3 else None
        hc_arr = nax_params[:, 1].view(mx.int32) if nax_params is not None else hc_all[visit]

        # Stage A: Pre-attention depth read + controllers + input norms (flattened [1, M, D]).
        q_in, k_in, v_in = _batch_attn_inputs(layer, x_flat, closed_flat, msg_flat, gpu=gpu)

        # Stage A2+A3+A4: Single-dispatch fused tree-aware projections + K/V tree conv + heads.
        proj_fused = batch_tree_project(
            layer,
            q_in,
            k_in,
            v_in,
            conv0,
            conv1,
            off_arr,
            hist_idx,
            depths,
            B=B,
            W=W,
            use_metal=gpu,
        )
        if proj_fused is not None:
            (
                q_heads_bxw,
                rel_bxw,
                sink_bxw,
                gate_bxw,
                k_rows,
                v_rows,
                k_lin_bxw,
                v_lin_bxw,
            ) = proj_fused
        else:
            q_lin, gate_lin, r_lin, sink_lin, k_lin, v_lin = _batch_project_qkv(
                layer, q_in, k_in, v_in, gpu=gpu
            )
            k_lin_bxw = k_lin.reshape(B, W, -1)
            v_lin_bxw = v_lin.reshape(B, W, -1)
            change_k = (
                None
                if layer.convs[0].dynamic is None
                else stock_linear(k_in, layer.convs[0].dynamic).reshape(B, W, -1)
            )
            change_v = (
                None
                if layer.convs[1].dynamic is None
                else stock_linear(v_in, layer.convs[1].dynamic).reshape(B, W, -1)
            )
            k_conv = batch_tree_short_conv(
                k_lin_bxw, conv0, layer.convs[0].weight, hist_idx, change_k, use_metal=gpu
            )
            v_conv = batch_tree_short_conv(
                v_lin_bxw, conv1, layer.convs[1].weight, hist_idx, change_v, use_metal=gpu
            )
            q_heads_bxw, rel_bxw, k_rows, v_rows = batch_tree_heads(
                layer,
                q_lin.reshape(B, W, -1),
                r_lin.reshape(B, W, -1),
                k_conv,
                v_conv,
                off_arr,
                depths,
                use_metal=gpu,
            )
            sink_bxw = sink_lin.reshape(B, W, -1)
            gate_bxw = gate_lin.reshape(B, W, -1)

        # Stage B1+B2: When Metal 4.0 NAX multi-slot is active, pass rel_bxw +
        # cached transposed rel_basis_t directly to skip all 48 profile matmuls per round!
        rb_nax = getattr(layer, "_rel_basis_t", None)
        if (
            rb_nax is None
            or rb_nax.dtype != rel_bxw.dtype
            or rb_nax.shape != (int(layer.rel_basis.shape[1]), int(layer.rel_basis.shape[0]))
        ):
            rb_nax = mx.contiguous(layer.rel_basis.astype(rel_bxw.dtype).T)
            object.__setattr__(layer, "_rel_basis_t", rb_nax)
        use_nax_onfly = (
            _attend_nax_multi_slot_ready(B, W, gpu=gpu)
            and callable(getattr(_attend_nax, "eligible", None))
            and _attend_nax.eligible(
                q_heads_bxw,
                kv_keys if int(kv_keys.shape[2]) > 0 else k_rows,
                kv_values if int(kv_values.shape[2]) > 0 else v_rows,
                k_rows,
                v_rows,
                rel=rel_bxw,
                rel_basis=rb_nax,
                min_rows=2,
                max_rows=16,
                max_slots=8,
            )
        )
        if use_nax_onfly:
            prof_bxw = None
        elif gpu and rel_bxw.dtype == mx.bfloat16:
            from . import nax_profile

            prof_bxw = nax_profile.profile(
                rel_bxw.reshape(1, M, int(rel_bxw.shape[2]), int(rel_bxw.shape[3])),
                layer.rel_basis,
                lambda: rel_bxw @ layer.rel_basis.astype(rel_bxw.dtype),
            ).reshape(B, W, int(rel_bxw.shape[2]), -1)
        else:
            prof_bxw = rel_bxw @ layer.rel_basis.astype(rel_bxw.dtype)

        # Stage B2: Zero-copy in-place batched tree attention + sink + inline sigmoid(gate).
        hg_bxw = batch_tree_rel_attend(
            q_heads_bxw,
            kv_keys,
            kv_values,
            k_rows,
            v_rows,
            prof_bxw,
            sink_bxw,
            gate_bxw,
            hs_arr,
            hc_arr,
            anc_masks,
            depths,
            window=window_size if layer.sliding else 0,
            rel=rel_bxw if use_nax_onfly else None,
            rel_basis=rb_nax if use_nax_onfly else None,
            nsplits=nsplits_per_visit[visit],
            use_metal=gpu,
            nax_params=nax_params,
        )

        # Stage C: Single-dispatch fused output projection + tree attn_sconv + residual.
        stage_c = batch_tree_attn_output(
            hg_bxw,
            layer.out,
            layer.convs[2].weight,
            conv2,
            x_bxw,
            hist_idx,
            boundary=bool(layer.boundary),
            use_metal=gpu,
        )
        if stage_c is not None:
            residual_bxw, attn_bxw = stage_c
        else:
            attn_bxw = batch_skinny_linear(
                hg_bxw.reshape(1, M, -1), layer.out, use_metal=gpu
            ).reshape(B, W, D)
            residual_bxw = batch_tree_short_conv(
                attn_bxw,
                conv2,
                layer.convs[2].weight,
                hist_idx,
                None,
                add=None if layer.boundary else x_bxw,
                out_dtype=mx.float32,
                use_metal=gpu,
            )
        if layer.boundary:
            closed_flat.append(x_flat)

        # Stage D: Pre-FFN depth read + MLP controller (flattened [1, M, D]).
        ffn_source_flat = _batch_ffn_source(
            layer, residual_bxw.reshape(1, M, D), closed_flat, msg_flat, stream_dtype, gpu=gpu
        )

        # Stage E: Shared-expert MoE (BM=8 PANEL_V2 ready) + tree mlp_sconv + residual.
        x_bxw, mlp_taps = _batch_tree_experts_and_conv(
            layer, ffn_source_flat, residual_bxw, conv3, hist_idx, stream_dtype, gpu=gpu
        )
        x_flat = x_bxw.reshape(1, M, D)

        pending_k.append(k_rows)
        pending_v.append(v_rows)
        pending_taps.append((k_lin_bxw, v_lin_bxw, attn_bxw, mlp_taps))

    # Final depth read + final norm.
    hidden_flat = None
    if (
        gpu
        and bool(cfg["attn_res_normalize_values"])
        and _can_use_fast_read(x_flat, closed_flat, model.final_norm, gpu=True)
    ):
        from . import read as fast_read

        try:
            (out,) = fast_read.read(
                x_flat.reshape(M, D),
                [c.reshape(M, D) for c in closed_flat],
                model.final_query,
                model.eps,
                mode=0,
                gains=[model.final_norm],
            )
            hidden_flat = out.reshape(1, M, D)
        except (launch_limits.GroupRefused, RuntimeError):
            hidden_flat = None
    if hidden_flat is None:
        last = read_blocks(
            closed_flat,
            x_flat,
            model.final_query,
            model.eps,
            cfg["attn_res_normalize_values"],
        )[..., 0, :]
        hidden_flat = norm(last, model.final_norm, model.eps).astype(stream_dtype)
    hidden_bxw = hidden_flat.reshape(B, W, D)

    if n_visits in capture_set:
        captured[n_visits] = hidden_bxw

    logits = _batch_head_logits(model, hidden_bxw, gpu=gpu)
    features = [captured[i] for i in capture_tuple]
    out: list[mx.array] = [logits, *features]
    for k_row, v_row, taps in zip(pending_k, pending_v, pending_taps):
        out.extend((k_row, v_row, taps[0], taps[1], taps[2], taps[3]))
    return out


def batch_tree_verify_step(
    model,
    trees: Sequence[Any],
    batch_cache: list[Any],
    *,
    capture_ids=(),
    use_metal: bool | None = None,
    _replay_site=None,
) -> tuple[mx.array, list[mx.array], BatchTreeVerifyPending]:
    """Compiled-Metal batched DFlash2 tree verify forward across all Inkling visits.

    Reads committed KV caches and short-convolution tails **in-place without mutating
    them**; call ``batch_tree_commit_step`` afterwards to commit each slot's arbitrary
    accepted ``path_rows``.
    """
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    prepared = prepare_batch_tree_verify_inputs(
        model, trees, batch_cache, capture_ids=capture_ids,
        pack_nax=_attend_nax_multi_slot_ready(
            len(trees), max((t.width for t in trees), default=0), gpu=gpu,
        ),
    )
    B = prepared.batch_size
    W = prepared.total_width
    n_visits = prepared.n_visits
    n_captures = len(prepared.capture_tuple)
    conv_keep = prepared.conv_keep

    replay = _replay_site
    # The last stream keeps its merged cache. Its B=1 tree is a distinct checked
    # program, and can continue replaying after peers retire without a cache conversion.
    if replay is None and gpu and batch_native_replay_enabled():
        from mtplx.engine import runtime as engine_runtime

        if engine_runtime.enabled():
            replay = batch_tree_verify_site(model)

    if replay is not None and not replay.declined():
        started = time.perf_counter()
        if replay.plan(prepared.geometry, family=prepared.family):
            flat_inputs = prepared.flat_inputs
            ticket = replay.begin(
                prepared.geometry,
                flat_inputs,
                planned=True,
                started=started,
                kin=prepared.kin,
            )
            if ticket.native:
                outputs = ticket.outputs
                ticket.finish(outputs)
                del flat_inputs
                return unflatten_batch_tree_verify_outputs(
                    outputs, n_captures, n_visits, B, W, prepared.tree_widths, conv_keep
                )
            cursor_keep = flat_inputs[:7]
            try:
                flat_outputs = _batch_tree_verify_flat_forward(
                    model,
                    flat_inputs,
                    B=B,
                    W=W,
                    capture_tuple=prepared.capture_tuple,
                    nsplits_per_visit=prepared.nsplits_per_visit,
                    gpu=gpu,
                )
                del flat_inputs
                ticket.finish(flat_outputs)
            except BaseException as exc:
                ticket.abandon("forward_error", repr(exc))
                raise
            finally:
                del cursor_keep
            return unflatten_batch_tree_verify_outputs(
                flat_outputs, n_captures, n_visits, B, W, prepared.tree_widths, conv_keep
            )

    flat_outputs = _batch_tree_verify_flat_forward(
        model,
        prepared.flat_inputs,
        B=B,
        W=W,
        capture_tuple=prepared.capture_tuple,
        nsplits_per_visit=prepared.nsplits_per_visit,
        gpu=gpu,
    )
    return unflatten_batch_tree_verify_outputs(
        flat_outputs, n_captures, n_visits, B, W, prepared.tree_widths, conv_keep
    )


def _build_tree_scatter_indices(
    batch_slots: list[tuple[int, int, int]],
    kv_heads: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build 3D scatter index arrays ``(b_idx, h_idx, dst_pos, src_row)`` for ``(B, H, CAP, D)``."""
    n = len(batch_slots)
    b_arr = mx.array([x[0] for x in batch_slots], dtype=mx.int32)
    p_arr = mx.array([x[1] for x in batch_slots], dtype=mx.int32)
    t_arr = mx.array([x[2] for x in batch_slots], dtype=mx.int32)
    b_e = mx.repeat(b_arr, kv_heads)
    h_e = mx.tile(mx.arange(kv_heads, dtype=mx.int32), (n,))
    p_e = mx.repeat(p_arr, kv_heads)
    t_e = mx.repeat(t_arr, kv_heads)
    return b_e, h_e, p_e, t_e


def _commit_fast_batch_tree_kv_step(
    kv,
    k_rows: mx.array,
    v_rows: mx.array,
    path_rows_by_row: list[list[int]],
    *,
    scatter_cache: dict,
    offset_cache: dict,
    bank_step: int = 512,
) -> None:
    """Zero-sync O(sum(kept_b)) KV commit along arbitrary per-slot tree ``path_rows``."""
    B = len(path_rows_by_row)
    kv_heads = int(k_rows.shape[1])
    path_key = tuple(tuple(rows) for rows in path_rows_by_row)

    if isinstance(kv, BatchRotatingKVCache) and hasattr(kv, "_mtplx_ring_write"):
        max_size = int(kv.max_size)
        rw = kv._mtplx_ring_write
        rc = kv._mtplx_ring_count
        offs = kv._mtplx_offset_list
        key = ("tree_rot", max_size, kv_heads, tuple(rw), path_key)
        indices = scatter_cache.get(key)
        if indices is None:
            slots: list[tuple[int, int, int]] = []
            for b, rows in enumerate(path_rows_by_row):
                k = len(rows)
                t0 = max(0, k - max_size)
                w0 = rw[b]
                for t in range(t0, k):
                    slots.append((b, (w0 + t) % max_size, rows[t]))
            indices = _build_tree_scatter_indices(slots, kv_heads)
            scatter_cache[key] = indices
        b_e, h_e, p_e, t_e = indices
        kv.keys[b_e, h_e, p_e] = k_rows[b_e, h_e, t_e]
        kv.values[b_e, h_e, p_e] = v_rows[b_e, h_e, t_e]
        for b, rows in enumerate(path_rows_by_row):
            k = len(rows)
            rw[b] = (rw[b] + k) % max_size
            rc[b] = min(max_size, rc[b] + k)
            offs[b] += k
        off_key = (tuple(offs), kv.offset.dtype)
        off_arr = offset_cache.get(off_key)
        if off_arr is None:
            off_arr = offset_cache[off_key] = mx.array(offs, dtype=kv.offset.dtype)
        kv.offset = off_arr
        return

    if isinstance(kv, BatchKVCache) and hasattr(kv, "_mtplx_bank_start"):
        be = kv._mtplx_bank_end
        offs = kv._mtplx_offset_list
        need = max(e + len(rows) for e, rows in zip(be, path_rows_by_row))
        cap = int(kv.keys.shape[2])
        if need > cap:
            new_cap = -(-need // bank_step) * bank_step
            pad_shape = (B, kv_heads, new_cap - cap, int(kv.keys.shape[3]))
            kv.keys = mx.concatenate([kv.keys, mx.zeros(pad_shape, kv.keys.dtype)], axis=2)
            kv.values = mx.concatenate([kv.values, mx.zeros(pad_shape, kv.values.dtype)], axis=2)
        key = ("tree_bank", kv_heads, tuple(be), path_key)
        indices = scatter_cache.get(key)
        if indices is None:
            slots = []
            for b, rows in enumerate(path_rows_by_row):
                e0 = be[b]
                for t, src_r in enumerate(rows):
                    slots.append((b, e0 + t, src_r))
            indices = _build_tree_scatter_indices(slots, kv_heads)
            scatter_cache[key] = indices
        b_e, h_e, p_e, t_e = indices
        kv.keys[b_e, h_e, p_e] = k_rows[b_e, h_e, t_e]
        kv.values[b_e, h_e, p_e] = v_rows[b_e, h_e, t_e]
        for b, rows in enumerate(path_rows_by_row):
            k = len(rows)
            be[b] += k
            offs[b] += k
        off_key = (tuple(offs), kv.offset.dtype)
        off_arr = offset_cache.get(off_key)
        if off_arr is None:
            off_arr = offset_cache[off_key] = mx.array(offs, dtype=kv.offset.dtype)
        kv.offset = off_arr
        kv._idx = max(be)
        return

    # Fallback if cache was not in fast cursor mode: pack per-row accepted prefixes.
    max_k = max(len(rows) for rows in path_rows_by_row)
    padded_k = []
    padded_v = []
    for b, rows in enumerate(path_rows_by_row):
        idx = mx.array(rows + [rows[-1]] * (max_k - len(rows)), dtype=mx.int32)
        padded_k.append(k_rows[b : b + 1, :, idx, :])
        padded_v.append(v_rows[b : b + 1, :, idx, :])
    commit_fast_batch_kv(
        kv,
        mx.concatenate(padded_k, axis=0),
        mx.concatenate(padded_v, axis=0),
        [len(rows) for rows in path_rows_by_row],
        scatter_cache=scatter_cache,
        bank_step=bank_step,
    )


def _observe_dflash2_batch_committed(
    dflash2,
    captures: list[mx.array],
    dflash_ctxs: Sequence[Any],
    path_rows_by_row: list[list[int]],
) -> list[mx.array]:
    """Project all ``B`` slots' accepted target taps in ONE shared ``fc`` + ``k_proj`` + ``v_proj`` pass.

    Applies each slot's exact absolute RoPE offset ``ctx.logical_len`` and appends into
    each slot's independent ``ContextKv`` ring (zero cross-slot contamination).
    Returns updated ``ContextKv`` buffers for optional ``mx.async_eval``.
    """
    drafter = getattr(dflash2, "drafter", dflash2)
    B = len(dflash_ctxs)
    if B == 0 or not captures:
        return []

    b_idx: list[int] = []
    r_idx: list[int] = []
    slices: list[tuple[int, int]] = []
    cursor = 0
    for b, rows in enumerate(path_rows_by_row):
        start = cursor
        for r in rows:
            b_idx.append(b)
            r_idx.append(int(r))
            cursor += 1
        slices.append((start, cursor))

    total_kept = cursor
    if total_kept <= 0:
        return []

    b_arr = mx.array(b_idx, dtype=mx.int32)
    r_arr = mx.array(r_idx, dtype=mx.int32)
    packed_taps = [cap[b_arr, r_arr, :][None, :, :] for cap in captures]
    enc = drafter.encode_context(packed_taps)  # [1, total_kept, H]

    slot_layer_kvs: list[list[tuple[mx.array, mx.array]]] = [[] for _ in range(B)]
    for layer in drafter.layers:
        k_raw = layer.k_proj(enc).reshape(1, total_kept, layer.n_kv_heads, layer.head_dim)
        k_normed = mx.fast.rms_norm(k_raw, layer.k_norm, layer.eps).transpose(0, 2, 1, 3)
        v_all = layer._project_v(enc)
        for b, (start, end) in enumerate(slices):
            if end <= start:
                continue
            pos_b = int(dflash_ctxs[b].logical_len)
            k_b = mx.fast.rope(
                k_normed[:, :, start:end, :],
                layer.head_dim,
                traditional=False,
                base=layer.rope_theta,
                scale=1.0,
                offset=pos_b,
            )
            v_b = v_all[:, :, start:end, :]
            slot_layer_kvs[b].append((k_b, v_b))

    updated_bufs: list[mx.array] = []
    for b, ctx in enumerate(dflash_ctxs):
        start, end = slices[b]
        if end > start:
            ctx.append(slot_layer_kvs[b], record_undo=False)
            for k_buf, v_buf in zip(ctx._keys, ctx._values):
                if k_buf is not None:
                    updated_bufs.append(k_buf)
                if v_buf is not None:
                    updated_bufs.append(v_buf)
    return updated_bufs


def batch_tree_commit_step(
    batch_cache: list[Any],
    features: list[mx.array],
    pending: BatchTreeVerifyPending,
    path_rows_by_row: Sequence[Sequence[int]],
    *,
    dflash2=None,
    dflash_ctxs: Sequence[Any] | None = None,
    use_metal: bool | None = None,
    extra_async_arrays: Sequence[mx.array] = (),
) -> None:
    """Commit per-slot arbitrary accepted tree ``path_rows`` from ``batch_tree_verify_step``.

    Updates every visit's KV cache (prefix fast path or O(sum(kept)) scatter), updates
    every visit's 4 short-conv tails along the exact winning tree paths (paired 2 visits
    per Metal dispatch), projects all slots' accepted DFlash2 taps in ONE shared pass
    into per-slot ``ContextKv`` rings, and triggers asynchronous GPU evaluation.
    """
    paths = [[int(r) for r in rows] for rows in path_rows_by_row]
    total = int(pending.total_width)
    if (
        not paths
        or len(paths) != pending.batch_size
        or any(
            not (1 <= len(rows) <= total) or any(not (0 <= r < total) for r in rows)
            for rows in paths
        )
    ):
        raise ValueError(
            f"batch_tree_commit_step requires {pending.batch_size} valid paths in 0..{total - 1}; got {paths}"
        )
    gpu = _metal_gpu_active() if use_metal is None else bool(use_metal)
    n_visits = len(pending.k_rows)
    async_arrays: list[mx.array] = []
    want_async = gpu and _batch_commit_async_enabled()

    # All visits share the same accepted paths. Classify them once per round.
    commit, rows = _commit_fast_batch_tree_kv_step, paths
    options = dict(scatter_cache={}, offset_cache={})
    if all(path == list(range(len(path))) for path in paths):
        commit, rows = _commit_fast_batch_kv_step, [len(path) for path in paths]
        if (
            gpu
            and len(set(rows)) == 1
            and os.environ.get("MTPLX_INKLING_ROW_WRITER", "").strip().lower() == "force"
        ):
            from mtplx.engine import runtime

            if runtime.enabled() and runtime.mode() != "shadow":
                options["pair"] = (runtime.native_module().commit_kv_pair, mx.array([rows[0]], mx.uint32))
    for visit in range(n_visits):
        kv = batch_cache[2 * visit]
        commit(kv, pending.k_rows[visit], pending.v_rows[visit], rows, **options)
        if want_async and kv.keys is not None and kv.values is not None:
            async_arrays.append(kv.keys)
            async_arrays.append(kv.values)

    tail_src_cache: dict[int, mx.array] = {}

    def _tail_src_for_keep(keep_n: int) -> mx.array:
        arr = tail_src_cache.get(keep_n)
        if arr is None:
            rows_idx = [
                (list(range(keep_n)) + [keep_n + r for r in rows])[-keep_n:]
                for rows in paths
            ]
            arr = tail_src_cache[keep_n] = mx.array(rows_idx, dtype=mx.int32)
        return arr

    can_pair = gpu and bool(pending.taps_23_contiguous)
    visit = 0
    while visit < n_visits:
        conv_a = batch_cache[2 * visit + 1]
        prevs_a = [conv_a[s] for s in range(4)]
        keep_a = int(prevs_a[0].shape[1]) if prevs_a[0] is not None else int(pending.conv_keep)
        tail_src_a = _tail_src_for_keep(keep_a)
        a_contig = (
            can_pair
            and keep_a >= 1
            and all(p is not None for p in prevs_a)
            and getattr(conv_a, "_mtplx_contiguous_tail_ids", None) == tuple(id(p) for p in prevs_a)
        )
        if a_contig and visit + 1 < n_visits:
            conv_b = batch_cache[2 * (visit + 1) + 1]
            prevs_b = [conv_b[s] for s in range(4)]
            keep_b = int(prevs_b[0].shape[1]) if prevs_b[0] is not None else int(pending.conv_keep)
            b_contig = (
                keep_b == keep_a
                and all(p is not None for p in prevs_b)
                and getattr(conv_b, "_mtplx_contiguous_tail_ids", None) == tuple(id(p) for p in prevs_b)
            )
            if b_contig:
                new_a, new_b = batch_tree_rollback_conv_pair(
                    prevs_a,
                    pending.conv_taps[visit],
                    prevs_b,
                    pending.conv_taps[visit + 1],
                    tail_src_a,
                    keep_a,
                    use_metal=True,
                )
                for s in range(4):
                    conv_a[s] = new_a[s]
                    conv_b[s] = new_b[s]
                object.__setattr__(conv_a, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_a))
                object.__setattr__(conv_b, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_b))
                if want_async:
                    async_arrays.extend(new_a)
                    async_arrays.extend(new_b)
                visit += 2
                continue

        new_tails = batch_tree_rollback_conv(
            prevs_a, pending.conv_taps[visit], tail_src_a, keep_a, use_metal=gpu
        )
        for s in range(4):
            conv_a[s] = new_tails[s]
        if gpu:
            object.__setattr__(conv_a, "_mtplx_contiguous_tail_ids", tuple(id(x) for x in new_tails))
        if want_async:
            async_arrays.extend(new_tails)
        visit += 1

    if dflash2 is not None and dflash_ctxs is not None:
        ctx_bufs = _observe_dflash2_batch_committed(dflash2, features, dflash_ctxs, paths)
        if want_async and ctx_bufs:
            async_arrays.extend(ctx_bufs)

    if extra_async_arrays:
        # Bundled history is submitted even when the target uses a synchronous commit.
        async_arrays.extend(extra_async_arrays)
    if async_arrays:
        mx.async_eval(*async_arrays)


# ---------------------------------------------------------------------------
# 8. Offline Metal Shader Syntax Validation Export
# ---------------------------------------------------------------------------

def all_metal_shaders() -> list[tuple[str, str]]:
    """Return standalone Metal 3.1 translation units for every custom kernel in this module.

    Used by offline ``xcrun -sdk macosx metal -std=metal3.1 -fsyntax-only`` validation.
    """
    preamble = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "using bfloat16_t = bfloat;\n"
    )
    shaders: list[tuple[str, str]] = []

    # 1a. mtplx_inkling_batch_short_conv (static + tail + tape, no residual)
    shaders.append((
        "mtplx_inkling_batch_short_conv_tail_tape",
        preamble + _short_conv_header(True, True, False) + f"""
template <typename T, typename U, int SIZE, int W, int HEADS, bool DYNAMIC, bool HAS_PREV,
          bool HAS_ADD, uint DIVISOR>
kernel void mtplx_inkling_batch_short_conv_tail_tape_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int* prev_shape [[buffer(4)]],
    const constant int64_t* prev_strides [[buffer(5)]],
    const device float* weight [[buffer(6)]],
    const constant int* weight_shape [[buffer(7)]],
    const constant int64_t* weight_strides [[buffer(8)]],
    const device T* change [[buffer(9)]],
    const constant int* change_shape [[buffer(10)]],
    const constant int64_t* change_strides [[buffer(11)]],
    device U* out [[buffer(12)]],
    device float* tail [[buffer(13)]],
    device float* tape [[buffer(14)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_SHORT_CONV_BODY}
}}
template [[host_name("sconv_static_bf16")]] kernel void mtplx_inkling_batch_short_conv_tail_tape_impl<bfloat16_t, bfloat16_t, 4, 4, 1, false, true, false, 0x400f34d6u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    device bfloat16_t*, device float*, device float*, uint3);
""",
    ))

    # 1b. mtplx_inkling_batch_short_conv (dynamic + residual, no tail/tape)
    shaders.append((
        "mtplx_inkling_batch_short_conv_res",
        preamble + _short_conv_header(False, False, True) + f"""
template <typename T, typename U, int SIZE, int W, int HEADS, bool DYNAMIC, bool HAS_PREV,
          bool HAS_ADD, uint DIVISOR>
kernel void mtplx_inkling_batch_short_conv_res_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int* prev_shape [[buffer(4)]],
    const constant int64_t* prev_strides [[buffer(5)]],
    const device float* weight [[buffer(6)]],
    const constant int* weight_shape [[buffer(7)]],
    const constant int64_t* weight_strides [[buffer(8)]],
    const device T* change [[buffer(9)]],
    const constant int* change_shape [[buffer(10)]],
    const constant int64_t* change_strides [[buffer(11)]],
    const device float* add [[buffer(12)]],
    const constant int* add_shape [[buffer(13)]],
    const constant int64_t* add_strides [[buffer(14)]],
    device U* out [[buffer(15)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_SHORT_CONV_BODY}
}}
template [[host_name("sconv_dynamic_res_fp16")]] kernel void mtplx_inkling_batch_short_conv_res_impl<half, float, 4, 4, 8, true, true, true, 0x40400000u>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    device float*, uint3);
""",
    ))

    # 2. mtplx_inkling_batch_heads
    shaders.append((
        "mtplx_inkling_batch_heads",
        preamble + "#define TREE_MODE 0\n" + f"""
template <typename T, int B, int W, int QH, int KH, int HD, int RD, bool GLOBAL, bool VNORM,
          uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS, uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_batch_heads_impl(
    const device T* qlin [[buffer(0)]], const constant int* qlin_shape [[buffer(1)]], const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]], const constant int* rlin_shape [[buffer(4)]], const constant int64_t* rlin_strides [[buffer(5)]],
    const device T* kc [[buffer(6)]], const constant int* kc_shape [[buffer(7)]], const constant int64_t* kc_strides [[buffer(8)]],
    const device T* vc [[buffer(9)]], const constant int* vc_shape [[buffer(10)]], const constant int64_t* vc_strides [[buffer(11)]],
    const device T* qscale [[buffer(12)]], const constant int* qscale_shape [[buffer(13)]], const constant int64_t* qscale_strides [[buffer(14)]],
    const device T* rscale [[buffer(15)]], const constant int* rscale_shape [[buffer(16)]], const constant int64_t* rscale_strides [[buffer(17)]],
    const device int* offsets [[buffer(18)]], const constant int* offsets_shape [[buffer(19)]], const constant int64_t* offsets_strides [[buffer(20)]],
    device T* q_out [[buffer(21)]], device T* rel_out [[buffer(22)]], device T* k_out [[buffer(23)]], device T* v_out [[buffer(24)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_HEADS_BODY}
}}
template [[host_name("bheads_bf16_global")]] kernel void mtplx_inkling_batch_heads_impl<bfloat16_t, 4, 4, 24, 8, 128, 16, true, true, 0x41b4cccd, 0x41000000, 0x358637bd, 0x358637bd, 0x44800000, 0x3e19999a>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint3, uint, uint);
""",
    ))

    # 3a. mtplx_inkling_batch_rel_attend_single
    shaders.append((
        "mtplx_inkling_batch_rel_attend_single",
        preamble + _BATCH_REL_ATTEND_HEADER + "#define SINGLE_PASS 1\n" + f"""
template <typename T, int B, int W, int QH, int KH, int GROUP, int HD, int EXTENT,
          int WINDOW, int NSPLITS, int RG, uint SCALE>
kernel void mtplx_inkling_batch_rel_attend_single_impl(
    const device T* q [[buffer(0)]], const constant int* q_shape [[buffer(1)]], const constant int64_t* q_strides [[buffer(2)]],
    const device T* kc [[buffer(3)]], const constant int* kc_shape [[buffer(4)]], const constant int64_t* kc_strides [[buffer(5)]],
    const device T* vc [[buffer(6)]], const constant int* vc_shape [[buffer(7)]], const constant int64_t* vc_strides [[buffer(8)]],
    const device T* kr [[buffer(9)]], const constant int* kr_shape [[buffer(10)]], const constant int64_t* kr_strides [[buffer(11)]],
    const device T* vr [[buffer(12)]], const constant int* vr_shape [[buffer(13)]], const constant int64_t* vr_strides [[buffer(14)]],
    const device T* prof [[buffer(15)]], const constant int* prof_shape [[buffer(16)]], const constant int64_t* prof_strides [[buffer(17)]],
    const device T* sink [[buffer(18)]], const constant int* sink_shape [[buffer(19)]], const constant int64_t* sink_strides [[buffer(20)]],
    const device T* gate [[buffer(21)]], const constant int* gate_shape [[buffer(22)]], const constant int64_t* gate_strides [[buffer(23)]],
    const device int* hist_start [[buffer(24)]], const constant int* hist_start_shape [[buffer(25)]], const constant int64_t* hist_start_strides [[buffer(26)]],
    const device int* hist_count [[buffer(27)]], const constant int* hist_count_shape [[buffer(28)]], const constant int64_t* hist_count_strides [[buffer(29)]],
    device T* hg [[buffer(30)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_REL_ATTEND_PARTIALS_BODY}
}}
template [[host_name("brel_single_win")]] kernel void mtplx_inkling_batch_rel_attend_single_impl<bfloat16_t, 4, 4, 24, 8, 3, 128, 1024, 1024, 1, 4, 0x3db504f3u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3, uint3, uint, uint);
template [[host_name("brel_single_f32")]] kernel void mtplx_inkling_batch_rel_attend_single_impl<float, 4, 4, 4, 2, 2, 16, 16, 6, 1, 4, 0x3e800000u>(
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device float*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    device float*, uint3, uint3, uint, uint);
template [[host_name("brel_single_w9_rg8")]] kernel void mtplx_inkling_batch_rel_attend_single_impl<bfloat16_t, 2, 9, 24, 8, 3, 128, 1024, 1024, 1, 8, 0x3db504f3u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3, uint3, uint, uint);
""",
    ))

    # 3b. mtplx_inkling_batch_rel_attend_partials + merge
    shaders.append((
        "mtplx_inkling_batch_rel_attend_splitk",
        preamble + _BATCH_REL_ATTEND_HEADER + "#define SINGLE_PASS 0\n" + f"""
template <typename T, int B, int W, int QH, int KH, int GROUP, int HD, int EXTENT,
          int WINDOW, int NSPLITS, int RG, uint SCALE>
kernel void mtplx_inkling_batch_rel_attend_partials_impl(
    const device T* q [[buffer(0)]], const constant int* q_shape [[buffer(1)]], const constant int64_t* q_strides [[buffer(2)]],
    const device T* kc [[buffer(3)]], const constant int* kc_shape [[buffer(4)]], const constant int64_t* kc_strides [[buffer(5)]],
    const device T* vc [[buffer(6)]], const constant int* vc_shape [[buffer(7)]], const constant int64_t* vc_strides [[buffer(8)]],
    const device T* kr [[buffer(9)]], const constant int* kr_shape [[buffer(10)]], const constant int64_t* kr_strides [[buffer(11)]],
    const device T* vr [[buffer(12)]], const constant int* vr_shape [[buffer(13)]], const constant int64_t* vr_strides [[buffer(14)]],
    const device T* prof [[buffer(15)]], const constant int* prof_shape [[buffer(16)]], const constant int64_t* prof_strides [[buffer(17)]],
    const device int* hist_start [[buffer(18)]], const constant int* hist_start_shape [[buffer(19)]], const constant int64_t* hist_start_strides [[buffer(20)]],
    const device int* hist_count [[buffer(21)]], const constant int* hist_count_shape [[buffer(22)]], const constant int64_t* hist_count_strides [[buffer(23)]],
    device float* po [[buffer(24)]], device float* pm [[buffer(25)]], device float* pl [[buffer(26)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_REL_ATTEND_PARTIALS_BODY}
}}
template [[host_name("brel_partials_global")]] kernel void mtplx_inkling_batch_rel_attend_partials_impl<half, 4, 4, 24, 8, 3, 128, 1024, 0, 16, 4, 0x3db504f3u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    const device int*, const constant int*, const constant int64_t*,
    device float*, device float*, device float*, uint3, uint3, uint, uint);

template <typename T, int B, int W, int QH, int HD, int NSPLITS>
kernel void mtplx_inkling_batch_rel_attend_merge_impl(
    const device float* po [[buffer(0)]],
    const device float* pm [[buffer(1)]],
    const device float* pl [[buffer(2)]],
    const device T* sink [[buffer(3)]], const constant int* sink_shape [[buffer(4)]], const constant int64_t* sink_strides [[buffer(5)]],
    const device T* gate [[buffer(6)]], const constant int* gate_shape [[buffer(7)]], const constant int64_t* gate_strides [[buffer(8)]],
    device T* hg [[buffer(9)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_REL_ATTEND_MERGE_BODY}
}}
template [[host_name("brel_merge_bf16")]] kernel void mtplx_inkling_batch_rel_attend_merge_impl<bfloat16_t, 4, 4, 24, 128, 16>(
    const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3, uint3, uint, uint);
template [[host_name("brel_merge_bf16_s64")]] kernel void mtplx_inkling_batch_rel_attend_merge_impl<bfloat16_t, 4, 4, 24, 128, 64>(
    const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3, uint3, uint, uint);
""",
    ))

    # 4a. mtplx_inkling_batch_expert_combine_conv (NVFP4)
    shaders.append((
        "mtplx_inkling_batch_expert_combine_conv_nvfp4",
        preamble + "#define FP4 1\n#define TREE_MODE 0\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_expert_combine_conv_nvfp4_impl(
    const device float* raw [[buffer(0)]],
    const device float* mid_outer [[buffer(1)]],
    const device float* expert_outer [[buffer(2)]],
    const device uint* experts [[buffer(3)]],
    const device float* prob [[buffer(4)]],
    const device float* conv_w [[buffer(5)]], const constant int64_t* conv_w_strides [[buffer(6)]],
    const device float* tail [[buffer(7)]], const constant int64_t* tail_strides [[buffer(8)]],
    const device float* partial [[buffer(9)]], const constant int64_t* partial_strides [[buffer(10)]],
    device T* out [[buffer(11)]],
    device float* taps [[buffer(12)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_EXPERT_COMBINE_CONV_BODY}
}}
template [[host_name("bexp_combine_nvfp4")]] kernel void mtplx_inkling_batch_expert_combine_conv_nvfp4_impl<bfloat16_t, 4, 4, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device float*, const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, device bfloat16_t*, device float*, uint3);
""",
    ))

    # 4b. mtplx_inkling_batch_expert_combine_conv (MXFP8)
    shaders.append((
        "mtplx_inkling_batch_expert_combine_conv_mxfp8",
        preamble + "#define FP4 0\n#define TREE_MODE 0\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_expert_combine_conv_mxfp8_impl(
    const device float* raw [[buffer(0)]],
    const device uint* experts [[buffer(1)]],
    const device float* prob [[buffer(2)]],
    const device float* conv_w [[buffer(3)]], const constant int64_t* conv_w_strides [[buffer(4)]],
    const device float* tail [[buffer(5)]], const constant int64_t* tail_strides [[buffer(6)]],
    const device float* partial [[buffer(7)]], const constant int64_t* partial_strides [[buffer(8)]],
    device T* out [[buffer(9)]],
    device float* taps [[buffer(10)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_EXPERT_COMBINE_CONV_BODY}
}}
template [[host_name("bexp_combine_mxfp8")]] kernel void mtplx_inkling_batch_expert_combine_conv_mxfp8_impl<half, 4, 4, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, device half*, device float*, uint3);
""",
    ))

    # 5. mtplx_inkling_batch_rollback_conv
    shaders.append((
        "mtplx_inkling_batch_rollback_conv",
        preamble + "#define TREE_MODE 0\n" + f"""
template <int B, int KEEP, int W0, int W1, int W2, int W3,
          bool HAS_P0, bool HAS_P1, bool HAS_P2, bool HAS_P3>
kernel void mtplx_inkling_batch_rollback_conv_impl(
    const device float* p0 [[buffer(0)]], const constant int64_t* p0_strides [[buffer(1)]],
    const device float* p1 [[buffer(2)]], const constant int64_t* p1_strides [[buffer(3)]],
    const device float* p2 [[buffer(4)]], const constant int64_t* p2_strides [[buffer(5)]],
    const device float* p3 [[buffer(6)]], const constant int64_t* p3_strides [[buffer(7)]],
    const device bfloat16_t* x0 [[buffer(8)]], const constant int64_t* x0_strides [[buffer(9)]],
    const device bfloat16_t* x1 [[buffer(10)]], const constant int64_t* x1_strides [[buffer(11)]],
    const device bfloat16_t* x2 [[buffer(12)]], const constant int64_t* x2_strides [[buffer(13)]],
    const device float* x3 [[buffer(14)]], const constant int64_t* x3_strides [[buffer(15)]],
    const device int* kept [[buffer(16)]], const constant int64_t* kept_strides [[buffer(17)]],
    device float* o0 [[buffer(18)]], device float* o1 [[buffer(19)]],
    device float* o2 [[buffer(20)]], device float* o3 [[buffer(21)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_ROLLBACK_CONV_BODY}
}}
template [[host_name("brollback_conv")]] kernel void mtplx_inkling_batch_rollback_conv_impl<4, 3, 1024, 1024, 2304, 2304, true, true, true, true>(
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*, const device float*, const constant int64_t*,
    const device int*, const constant int64_t*, device float*, device float*, device float*, device float*, uint3);
""",
    ))

    # 5b. mtplx_inkling_batch_rollback_conv_pair
    shaders.append((
        "mtplx_inkling_batch_rollback_conv_pair",
        preamble + "#define TREE_MODE 0\n" + f"""
template <int B, int W, int KEEP, int AW0, int AW1, int AW2, int AW3,
          int BW0, int BW1, int BW2, int BW3>
kernel void mtplx_inkling_batch_rollback_conv_pair_impl(
    const device float* ap0 [[buffer(0)]],
    const device float* ap1 [[buffer(1)]],
    const device float* ap2 [[buffer(2)]],
    const device float* ap3 [[buffer(3)]],
    const device bfloat16_t* ax0 [[buffer(4)]], const constant int64_t* ax0_strides [[buffer(5)]],
    const device bfloat16_t* ax1 [[buffer(6)]], const constant int64_t* ax1_strides [[buffer(7)]],
    const device bfloat16_t* ax2 [[buffer(8)]],
    const device float* ax3 [[buffer(9)]],
    const device float* bp0 [[buffer(10)]],
    const device float* bp1 [[buffer(11)]],
    const device float* bp2 [[buffer(12)]],
    const device float* bp3 [[buffer(13)]],
    const device bfloat16_t* bx0 [[buffer(14)]], const constant int64_t* bx0_strides [[buffer(15)]],
    const device bfloat16_t* bx1 [[buffer(16)]], const constant int64_t* bx1_strides [[buffer(17)]],
    const device bfloat16_t* bx2 [[buffer(18)]],
    const device float* bx3 [[buffer(19)]],
    const device int* kept [[buffer(20)]], const constant int64_t* kept_strides [[buffer(21)]],
    device float* ao0 [[buffer(22)]], device float* ao1 [[buffer(23)]],
    device float* ao2 [[buffer(24)]], device float* ao3 [[buffer(25)]],
    device float* bo0 [[buffer(26)]], device float* bo1 [[buffer(27)]],
    device float* bo2 [[buffer(28)]], device float* bo3 [[buffer(29)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_ROLLBACK_CONV_PAIR_BODY}
}}
template [[host_name("brollback_conv_pair")]] kernel void mtplx_inkling_batch_rollback_conv_pair_impl<4, 4, 3, 1024, 1024, 2304, 2304, 1024, 1024, 2304, 2304>(
    const device float*, const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device float*,
    const device float*, const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device float*,
    const device int*, const constant int64_t*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*, uint3);
""",
    ))

    # 6. mtplx_inkling_batch_markov_rnn_step + mtplx_inkling_batch_markov_fold_q8_add
    shaders.append((
        "mtplx_inkling_batch_markov",
        preamble + _BATCH_MARKOV_RNN_HEADER + f"""
template <typename T, typename WT, int B, int R, int W_STRIDE>
kernel void mtplx_inkling_batch_markov_rnn_step_impl(
    const device T* state [[buffer(0)]],
    const device T* table [[buffer(1)]],
    const device int* prev [[buffer(2)]],
    const device WT* rnn_w [[buffer(3)]],
    const device float* cond [[buffer(4)]], const constant int64_t* cond_strides [[buffer(5)]],
    device T* state_out [[buffer(6)]],
    device T* signal [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_MARKOV_RNN_BODY}
}}
template [[host_name("bmarkov_rnn_bf16")]] kernel void mtplx_inkling_batch_markov_rnn_step_impl<bfloat16_t, bfloat16_t, 4, 256, 5120>(
    const device bfloat16_t*, const device bfloat16_t*, const device int*, const device bfloat16_t*,
    const device float*, const constant int64_t*, device bfloat16_t*, device bfloat16_t*, uint3, uint3, uint, uint);

template <typename ST, typename OT, int B, int R, int V>
kernel void mtplx_inkling_batch_markov_fold_q8_add_impl(
    const device bfloat16_t* signal [[buffer(0)]], const constant int64_t* signal_strides [[buffer(1)]],
    const device OT* base_rows [[buffer(2)]], const constant int64_t* base_rows_strides [[buffer(3)]],
    const device uint* codes [[buffer(4)]],
    const device ST* scales [[buffer(5)]],
    const device ST* biases [[buffer(6)]],
    const device ST* fbias [[buffer(7)]],
    device OT* out [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_MARKOV_FOLD_Q8_BODY}
}}
template [[host_name("bmarkov_fold_q8_bf16")]] kernel void mtplx_inkling_batch_markov_fold_q8_add_impl<bfloat16_t, bfloat16_t, 4, 256, 200704>(
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device uint*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    device bfloat16_t*, uint3, uint3, uint, uint);
""",
    ))

    # 7. mtplx_inkling_batch_skinny_linear
    shaders.append((
        "mtplx_inkling_batch_skinny_linear",
        preamble + _BATCH_SKINNY_LINEAR_HEADER + f"""
template <typename T, int M, int RCH>
kernel void mtplx_inkling_batch_skinny_linear_impl(
    const device T* x [[buffer(0)]],
    const device T* w [[buffer(1)]], const constant int* w_shape [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_SKINNY_LINEAR_BODY}
}}
template [[host_name("bskinny_linear_bf16_m16")]] kernel void mtplx_inkling_batch_skinny_linear_impl<bfloat16_t, 16, 16>(
    const device bfloat16_t*, const device bfloat16_t*, const constant int*,
    device bfloat16_t*, uint3, uint, uint);
template [[host_name("bskinny_linear_fp16_m24")]] kernel void mtplx_inkling_batch_skinny_linear_impl<half, 24, 12>(
    const device half*, const device half*, const constant int*,
    device half*, uint3, uint, uint);
template [[host_name("bskinny_linear_bf16_m19")]] kernel void mtplx_inkling_batch_skinny_linear_impl<bfloat16_t, 19, 10>(
    const device bfloat16_t*, const device bfloat16_t*, const constant int*,
    device bfloat16_t*, uint3, uint, uint);
""",
    ))

    # 4c. mtplx_inkling_batch_expert_combine_conv_rows (NVFP4 & MXFP8)
    shaders.append((
        "mtplx_inkling_batch_expert_combine_conv_rows_nvfp4",
        preamble + "#define FP4 1\n#define TREE_MODE 0\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_expert_combine_conv_rows_nvfp4_impl(
    const device float* raw [[buffer(0)]],
    const device float* mid_outer [[buffer(1)]],
    const device float* expert_outer [[buffer(2)]],
    const device uint* experts [[buffer(3)]],
    const device float* prob [[buffer(4)]],
    const device float* conv_w [[buffer(5)]], const constant int64_t* conv_w_strides [[buffer(6)]],
    const device float* tail [[buffer(7)]], const constant int64_t* tail_strides [[buffer(8)]],
    const device float* partial [[buffer(9)]], const constant int64_t* partial_strides [[buffer(10)]],
    device T* out [[buffer(11)]],
    device float* taps [[buffer(12)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]])
{{
{_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY}
}}
template [[host_name("bexp_combine_rows_nvfp4")]] kernel void mtplx_inkling_batch_expert_combine_conv_rows_nvfp4_impl<bfloat16_t, 4, 4, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device float*, const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, device bfloat16_t*, device float*, uint3, uint3);
""",
    ))

    shaders.append((
        "mtplx_inkling_batch_expert_combine_conv_rows_mxfp8",
        preamble + "#define FP4 0\n#define TREE_MODE 0\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_expert_combine_conv_rows_mxfp8_impl(
    const device float* raw [[buffer(0)]],
    const device uint* experts [[buffer(1)]],
    const device float* prob [[buffer(2)]],
    const device float* conv_w [[buffer(3)]], const constant int64_t* conv_w_strides [[buffer(4)]],
    const device float* tail [[buffer(5)]], const constant int64_t* tail_strides [[buffer(6)]],
    const device float* partial [[buffer(7)]], const constant int64_t* partial_strides [[buffer(8)]],
    device T* out [[buffer(9)]],
    device float* taps [[buffer(10)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]])
{{
{_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY}
}}
template [[host_name("bexp_combine_rows_mxfp8")]] kernel void mtplx_inkling_batch_expert_combine_conv_rows_mxfp8_impl<half, 4, 4, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, device half*, device float*, uint3, uint3);
""",
    ))

    # 8. mtplx_inkling_batch_project_dense
    shaders.append((
        "mtplx_inkling_batch_project_dense",
        preamble + _batch_project_header(False) + f"""
template <typename T16, int B, int W, int M, int RCH, bool FULL_CHUNK, bool GLOBAL,
          int D, int QH, int HD, int RD, int KH, int KN, int GN, int GROWS, int TAPS,
          bool HAS_TAIL, bool CONV_CM, bool VNORM,
          uint QK_CLIP, uint REL_CLIP, uint CLIP_EPS, uint NORM_EPS, uint DIVISOR,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_batch_project_dense_impl(
    const device T16* xq [[buffer(0)]],
    const device T16* xk [[buffer(1)]],
    const device T16* xv [[buffer(2)]],
    const device T16* wq [[buffer(3)]],
    const device T16* wr [[buffer(4)]],
    const device T16* wsink [[buffer(5)]],
    const device T16* wg [[buffer(6)]],
    const device T16* wk [[buffer(7)]],
    const device T16* wv [[buffer(8)]],
    const device T16* wkt [[buffer(9)]],
    const device T16* wvt [[buffer(10)]],
    const device T16* q_scale [[buffer(11)]],
    const device T16* r_scale [[buffer(12)]],
    const device float* k_conv [[buffer(13)]],
    const device float* v_conv [[buffer(14)]],
    const device float* k_tail [[buffer(15)]],
    const device float* v_tail [[buffer(16)]],
    const device int* offsets [[buffer(17)]],
    device T16* q_out [[buffer(18)]],
    device T16* rel_out [[buffer(19)]],
    device T16* sink_out [[buffer(20)]],
    device T16* gate_out [[buffer(21)]],
    device T16* k_rows [[buffer(22)]],
    device T16* v_rows [[buffer(23)]],
    device T16* k_conv_in [[buffer(24)]],
    device T16* v_conv_in [[buffer(25)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_PROJECT_BODY}
}}
template [[host_name("bproj_dense_bf16_global_m16")]] kernel void mtplx_inkling_batch_project_dense_impl<
    bfloat16_t, 4, 4, 16, 16, true, true, 2304, 24, 128, 16, 8, 1024, 3072, 64, 4, true, false, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x40400000u, 0x44800000u, 0x3e19999au>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint, uint);
template [[host_name("bproj_dense_fp16_slide_m18_nonfull")]] kernel void mtplx_inkling_batch_project_dense_impl<
    half, 3, 6, 18, 10, false, false, 2304, 24, 128, 16, 8, 1024, 3072, 64, 0, true, true, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x400f34d6u, 0x44800000u, 0x3e19999au>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    uint3, uint, uint);
""",
    ))

    # 9. mtplx_inkling_batch_project_affine
    shaders.append((
        "mtplx_inkling_batch_project_affine",
        preamble + _batch_project_header(True) + f"""
template <typename T16, int B, int W, int M, int RCH, bool FULL_CHUNK, bool GLOBAL,
          int D, int QH, int HD, int RD, int KH, int KN, int GN, int GROWS, int TAPS,
          bool HAS_TAIL, bool CONV_CM, bool VNORM,
          uint QK_CLIP, uint REL_CLIP, uint CLIP_EPS, uint NORM_EPS, uint DIVISOR,
          uint LOG_FLOOR, uint LOG_ALPHA,
          int QB, int QG, int RB, int RG, int GB, int GG, int KB, int KG, int VB, int VG,
          int QSO, int RSO, int GSO, int KSO, int VSO>
kernel void mtplx_inkling_batch_project_affine_impl(
    const device T16* xq [[buffer(0)]],
    const device T16* xk [[buffer(1)]],
    const device T16* xv [[buffer(2)]],
    const device uint32_t* wq [[buffer(3)]],
    const device uint32_t* wr [[buffer(4)]],
    const device T16* wsink [[buffer(5)]],
    const device uint32_t* wg [[buffer(6)]],
    const device uint32_t* wk [[buffer(7)]],
    const device uint32_t* wv [[buffer(8)]],
    const device T16* wkt [[buffer(9)]],
    const device T16* wvt [[buffer(10)]],
    const device T16* sb [[buffer(11)]],
    const device T16* q_scale [[buffer(12)]],
    const device T16* r_scale [[buffer(13)]],
    const device float* k_conv [[buffer(14)]],
    const device float* v_conv [[buffer(15)]],
    const device float* k_tail [[buffer(16)]],
    const device float* v_tail [[buffer(17)]],
    const device int* offsets [[buffer(18)]],
    device T16* q_out [[buffer(19)]],
    device T16* rel_out [[buffer(20)]],
    device T16* sink_out [[buffer(21)]],
    device T16* gate_out [[buffer(22)]],
    device T16* k_rows [[buffer(23)]],
    device T16* v_rows [[buffer(24)]],
    device T16* k_conv_in [[buffer(25)]],
    device T16* v_conv_in [[buffer(26)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_PROJECT_BODY}
}}
template [[host_name("bproj_affine4_bf16_global_m16")]] kernel void mtplx_inkling_batch_project_affine_impl<
    bfloat16_t, 4, 4, 16, 8, true, true, 2304, 24, 128, 16, 8, 1024, 3072, 64, 4, true, false, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x40400000u, 0x44800000u, 0x3e19999au,
    4, 64, 4, 64, 4, 64, 4, 64, 4, 64, 0, 221184, 248832, 470016, 543744>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device uint32_t*, const device uint32_t*, const device bfloat16_t*,
    const device uint32_t*, const device uint32_t*, const device uint32_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint, uint);
template [[host_name("bproj_affine8_fp16_slide_m16")]] kernel void mtplx_inkling_batch_project_affine_impl<
    half, 4, 4, 16, 8, true, false, 2304, 24, 128, 16, 8, 1024, 3072, 64, 0, true, true, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x400f34d6u, 0x44800000u, 0x3e19999au,
    8, 64, 8, 64, 8, 64, 8, 64, 8, 64, 0, 221184, 248832, 470016, 543744>(
    const device half*, const device half*, const device half*,
    const device uint32_t*, const device uint32_t*, const device half*,
    const device uint32_t*, const device uint32_t*, const device uint32_t*,
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    uint3, uint, uint);
""",
    ))

    # 10. mtplx_inkling_batch_attn_output
    shaders.append((
        "mtplx_inkling_batch_attn_output",
        preamble + "#define TREE_MODE 0\n" + _BATCH_SKINNY_LINEAR_HEADER + f"""
template <typename T, int B, int W, int N, int K, int B_CHUNK, bool FULL_B,
          bool HAS_TAIL, bool BOUNDARY, bool CONV_CM, uint DIVISOR>
kernel void mtplx_inkling_batch_attn_output_impl(
    const device T* hg [[buffer(0)]],
    const device T* wo [[buffer(1)]],
    const device float* cw [[buffer(2)]],
    const device float* tail [[buffer(3)]],
    const device T* x [[buffer(4)]],
    device float* partial [[buffer(5)]],
    device T* taps [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_ATTN_OUTPUT_BODY}
}}
template [[host_name("battn_out_bf16_b4w4")]] kernel void mtplx_inkling_batch_attn_output_impl<
    bfloat16_t, 4, 4, 2304, 3072, 4, true, true, false, true, 0x400f34d6u>(
    const device bfloat16_t*, const device bfloat16_t*, const device float*,
    const device float*, const device bfloat16_t*, device float*, device bfloat16_t*,
    uint3, uint, uint);
template [[host_name("battn_out_fp16_b5w4_bnd")]] kernel void mtplx_inkling_batch_attn_output_impl<
    half, 5, 4, 2304, 3072, 3, false, false, true, true, 0x400f34d6u>(
    const device half*, const device half*, const device float*,
    const device float*, const device half*, device float*, device half*,
    uint3, uint, uint);
""",
    ))

    # 11. mtplx_inkling_batch_tree_short_conv (plain & residual)
    shaders.append((
        "mtplx_inkling_batch_tree_short_conv",
        preamble + "#define HAS_RESIDUAL 0\n" + f"""
template <typename T, typename U, int SIZE, int HEADS, bool DYNAMIC, bool HAS_PREV,
          bool HAS_ADD, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_short_conv_impl(
    const device T* x [[buffer(0)]], const constant int* x_shape [[buffer(1)]], const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]], const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]], const constant int64_t* weight_strides [[buffer(6)]],
    const device T* change [[buffer(7)]], const constant int64_t* change_strides [[buffer(8)]],
    const device int* hist_idx [[buffer(9)]], const constant int64_t* hist_idx_strides [[buffer(10)]],
    device T* out [[buffer(11)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_TREE_SHORT_CONV_BODY}
}}
template [[host_name("bt_sconv_static_bf16")]] kernel void mtplx_inkling_batch_tree_short_conv_impl<bfloat16_t, bfloat16_t, 4, 1, false, true, false, 0x400f34d6u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device int*, const constant int64_t*,
    device bfloat16_t*, uint3);
template [[host_name("bt_sconv_dyn_fp16")]] kernel void mtplx_inkling_batch_tree_short_conv_impl<half, half, 4, 8, true, true, false, 0x40400000u>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device int*, const constant int64_t*,
    device half*, uint3);
""",
    ))

    shaders.append((
        "mtplx_inkling_batch_tree_short_conv_res",
        preamble + "#define HAS_RESIDUAL 1\n" + f"""
template <typename T, typename U, int SIZE, int HEADS, bool DYNAMIC, bool HAS_PREV,
          bool HAS_ADD, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_short_conv_res_impl(
    const device T* x [[buffer(0)]], const constant int* x_shape [[buffer(1)]], const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]], const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]], const constant int64_t* weight_strides [[buffer(6)]],
    const device T* change [[buffer(7)]], const constant int64_t* change_strides [[buffer(8)]],
    const device int* hist_idx [[buffer(9)]], const constant int64_t* hist_idx_strides [[buffer(10)]],
    const device float* add [[buffer(11)]], const constant int64_t* add_strides [[buffer(12)]],
    device U* out [[buffer(13)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_TREE_SHORT_CONV_BODY}
}}
template [[host_name("bt_sconv_res_bf16")]] kernel void mtplx_inkling_batch_tree_short_conv_res_impl<bfloat16_t, float, 4, 1, false, true, true, 0x400f34d6u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device float*, uint3);
""",
    ))

    # 12. mtplx_inkling_batch_tree_heads
    shaders.append((
        "mtplx_inkling_batch_tree_heads",
        preamble + "#define TREE_MODE 1\n" + f"""
template <typename T, int B, int W, int QH, int KH, int HD, int RD, bool GLOBAL, bool VNORM,
          uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS, uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_batch_tree_heads_impl(
    const device T* qlin [[buffer(0)]], const constant int64_t* qlin_strides [[buffer(1)]],
    const device T* rlin [[buffer(2)]], const constant int64_t* rlin_strides [[buffer(3)]],
    const device T* kc [[buffer(4)]], const constant int64_t* kc_strides [[buffer(5)]],
    const device T* vc [[buffer(6)]], const constant int64_t* vc_strides [[buffer(7)]],
    const device T* qscale [[buffer(8)]], const constant int64_t* qscale_strides [[buffer(9)]],
    const device T* rscale [[buffer(10)]], const constant int64_t* rscale_strides [[buffer(11)]],
    const device int* offsets [[buffer(12)]], const constant int64_t* offsets_strides [[buffer(13)]],
    const device int* depths [[buffer(14)]],
    device T* q_out [[buffer(15)]], device T* rel_out [[buffer(16)]], device T* k_out [[buffer(17)]], device T* v_out [[buffer(18)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_HEADS_BODY}
}}
template [[host_name("bt_heads_bf16_global")]] kernel void mtplx_inkling_batch_tree_heads_impl<bfloat16_t, 4, 6, 24, 8, 128, 16, true, true, 0x41b4cccd, 0x41000000, 0x358637bd, 0x358637bd, 0x44800000, 0x3e19999a>(
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device int*, const constant int64_t*,
    const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint3, uint, uint);
""",
    ))

    # 13a. mtplx_inkling_batch_tree_rel_attend_single (18 buffers <= 31)
    shaders.append((
        "mtplx_inkling_batch_tree_rel_attend_single",
        preamble + _BATCH_REL_ATTEND_HEADER + "#define SINGLE_PASS 1\n" + f"""
template <typename T, int B, int W, int QH, int KH, int GROUP, int HD, int EXTENT,
          int WINDOW, int NSPLITS, int RG, uint SCALE>
kernel void mtplx_inkling_batch_tree_rel_attend_single_impl(
    const device T* q [[buffer(0)]],
    const device T* kc [[buffer(1)]], const constant int* kc_shape [[buffer(2)]], const constant int64_t* kc_strides [[buffer(3)]],
    const device T* vc [[buffer(4)]], const constant int64_t* vc_strides [[buffer(5)]],
    const device T* kr [[buffer(6)]],
    const device T* vr [[buffer(7)]],
    const device T* prof [[buffer(8)]],
    const device T* sink [[buffer(9)]], const constant int64_t* sink_strides [[buffer(10)]],
    const device T* gate [[buffer(11)]], const constant int64_t* gate_strides [[buffer(12)]],
    const device int* hist_start [[buffer(13)]],
    const device int* hist_count [[buffer(14)]],
    const device uint* anc_masks [[buffer(15)]],
    const device int* depths [[buffer(16)]],
    device T* hg [[buffer(17)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_TREE_REL_ATTEND_PARTIALS_BODY}
}}
template [[host_name("bt_rel_single_b4w6")]] kernel void mtplx_inkling_batch_tree_rel_attend_single_impl<bfloat16_t, 4, 6, 24, 8, 3, 128, 1024, 1024, 1, 6, 0x3db504f3u>(
    const device bfloat16_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device int*, const device int*, const device uint*, const device int*,
    device bfloat16_t*, uint3, uint3, uint, uint);
""",
    ))

    # 13b. mtplx_inkling_batch_tree_rel_attend_splitk (16 buffers <= 31)
    shaders.append((
        "mtplx_inkling_batch_tree_rel_attend_splitk",
        preamble + _BATCH_REL_ATTEND_HEADER + "#define SINGLE_PASS 0\n" + f"""
template <typename T, int B, int W, int QH, int KH, int GROUP, int HD, int EXTENT,
          int WINDOW, int NSPLITS, int RG, uint SCALE>
kernel void mtplx_inkling_batch_tree_rel_attend_partials_impl(
    const device T* q [[buffer(0)]],
    const device T* kc [[buffer(1)]], const constant int* kc_shape [[buffer(2)]], const constant int64_t* kc_strides [[buffer(3)]],
    const device T* vc [[buffer(4)]], const constant int64_t* vc_strides [[buffer(5)]],
    const device T* kr [[buffer(6)]],
    const device T* vr [[buffer(7)]],
    const device T* prof [[buffer(8)]],
    const device int* hist_start [[buffer(9)]],
    const device int* hist_count [[buffer(10)]],
    const device uint* anc_masks [[buffer(11)]],
    const device int* depths [[buffer(12)]],
    device float* po [[buffer(13)]], device float* pm [[buffer(14)]], device float* pl [[buffer(15)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_TREE_REL_ATTEND_PARTIALS_BODY}
}}
template [[host_name("bt_rel_partials_global_b4w6")]] kernel void mtplx_inkling_batch_tree_rel_attend_partials_impl<half, 4, 6, 24, 8, 3, 128, 1024, 0, 16, 6, 0x3db504f3u>(
    const device half*,
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const device half*, const device half*,
    const device int*, const device int*, const device uint*, const device int*,
    device float*, device float*, device float*, uint3, uint3, uint, uint);
""",
    ))

    # 14. mtplx_inkling_batch_tree_expert_combine_conv (column & rows, NVFP4 & MXFP8)
    shaders.append((
        "mtplx_inkling_batch_tree_expert_combine_conv_nvfp4",
        preamble + "#define FP4 1\n#define TREE_MODE 1\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_expert_combine_conv_nvfp4_impl(
    const device float* raw [[buffer(0)]],
    const device float* mid_outer [[buffer(1)]],
    const device float* expert_outer [[buffer(2)]],
    const device uint* experts [[buffer(3)]],
    const device float* prob [[buffer(4)]],
    const device float* conv_w [[buffer(5)]], const constant int64_t* conv_w_strides [[buffer(6)]],
    const device float* tail [[buffer(7)]], const constant int64_t* tail_strides [[buffer(8)]],
    const device float* partial [[buffer(9)]], const constant int64_t* partial_strides [[buffer(10)]],
    const device int* hist_idx [[buffer(11)]],
    device T* out [[buffer(12)]],
    device float* taps [[buffer(13)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_EXPERT_COMBINE_CONV_BODY}
}}
template [[host_name("bt_exp_combine_nvfp4")]] kernel void mtplx_inkling_batch_tree_expert_combine_conv_nvfp4_impl<bfloat16_t, 4, 6, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device float*, const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device int*, device bfloat16_t*, device float*, uint3);
""",
    ))

    shaders.append((
        "mtplx_inkling_batch_tree_expert_combine_conv_mxfp8",
        preamble + "#define FP4 0\n#define TREE_MODE 1\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_expert_combine_conv_mxfp8_impl(
    const device float* raw [[buffer(0)]],
    const device uint* experts [[buffer(1)]],
    const device float* prob [[buffer(2)]],
    const device float* conv_w [[buffer(3)]], const constant int64_t* conv_w_strides [[buffer(4)]],
    const device float* tail [[buffer(5)]], const constant int64_t* tail_strides [[buffer(6)]],
    const device float* partial [[buffer(7)]], const constant int64_t* partial_strides [[buffer(8)]],
    const device int* hist_idx [[buffer(9)]],
    device T* out [[buffer(10)]],
    device float* taps [[buffer(11)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_EXPERT_COMBINE_CONV_BODY}
}}
template [[host_name("bt_exp_combine_mxfp8")]] kernel void mtplx_inkling_batch_tree_expert_combine_conv_mxfp8_impl<half, 4, 6, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device int*, device half*, device float*, uint3);
""",
    ))

    shaders.append((
        "mtplx_inkling_batch_tree_expert_combine_conv_rows_nvfp4",
        preamble + "#define FP4 1\n#define TREE_MODE 1\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_expert_combine_conv_rows_nvfp4_impl(
    const device float* raw [[buffer(0)]],
    const device float* mid_outer [[buffer(1)]],
    const device float* expert_outer [[buffer(2)]],
    const device uint* experts [[buffer(3)]],
    const device float* prob [[buffer(4)]],
    const device float* conv_w [[buffer(5)]], const constant int64_t* conv_w_strides [[buffer(6)]],
    const device float* tail [[buffer(7)]], const constant int64_t* tail_strides [[buffer(8)]],
    const device float* partial [[buffer(9)]], const constant int64_t* partial_strides [[buffer(10)]],
    const device int* hist_idx [[buffer(11)]],
    device T* out [[buffer(12)]],
    device float* taps [[buffer(13)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]])
{{
{_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY}
}}
template [[host_name("bt_exp_combine_rows_nvfp4")]] kernel void mtplx_inkling_batch_tree_expert_combine_conv_rows_nvfp4_impl<bfloat16_t, 4, 6, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device float*, const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device int*, device bfloat16_t*, device float*, uint3, uint3);
""",
    ))

    shaders.append((
        "mtplx_inkling_batch_tree_expert_combine_conv_rows_mxfp8",
        preamble + "#define FP4 0\n#define TREE_MODE 1\n" + f"""
template <typename T, int B, int W, int H, int K, bool HAS_PREV, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_expert_combine_conv_rows_mxfp8_impl(
    const device float* raw [[buffer(0)]],
    const device uint* experts [[buffer(1)]],
    const device float* prob [[buffer(2)]],
    const device float* conv_w [[buffer(3)]], const constant int64_t* conv_w_strides [[buffer(4)]],
    const device float* tail [[buffer(5)]], const constant int64_t* tail_strides [[buffer(6)]],
    const device float* partial [[buffer(7)]], const constant int64_t* partial_strides [[buffer(8)]],
    const device int* hist_idx [[buffer(9)]],
    device T* out [[buffer(10)]],
    device float* taps [[buffer(11)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]])
{{
{_BATCH_EXPERT_COMBINE_CONV_ROWS_BODY}
}}
template [[host_name("bt_exp_combine_rows_mxfp8")]] kernel void mtplx_inkling_batch_tree_expert_combine_conv_rows_mxfp8_impl<half, 4, 6, 2304, 8, true, 0x400f34d6u>(
    const device float*, const device uint*, const device float*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device int*, device half*, device float*, uint3, uint3);
""",
    ))

    # 15a. mtplx_inkling_batch_tree_rollback_conv
    shaders.append((
        "mtplx_inkling_batch_tree_rollback_conv",
        preamble + "#define TREE_MODE 1\n" + f"""
template <int B, int KEEP, int W0, int W1, int W2, int W3,
          bool HAS_P0, bool HAS_P1, bool HAS_P2, bool HAS_P3>
kernel void mtplx_inkling_batch_tree_rollback_conv_impl(
    const device float* p0 [[buffer(0)]], const constant int64_t* p0_strides [[buffer(1)]],
    const device float* p1 [[buffer(2)]], const constant int64_t* p1_strides [[buffer(3)]],
    const device float* p2 [[buffer(4)]], const constant int64_t* p2_strides [[buffer(5)]],
    const device float* p3 [[buffer(6)]], const constant int64_t* p3_strides [[buffer(7)]],
    const device bfloat16_t* x0 [[buffer(8)]], const constant int64_t* x0_strides [[buffer(9)]],
    const device bfloat16_t* x1 [[buffer(10)]], const constant int64_t* x1_strides [[buffer(11)]],
    const device bfloat16_t* x2 [[buffer(12)]], const constant int64_t* x2_strides [[buffer(13)]],
    const device float* x3 [[buffer(14)]], const constant int64_t* x3_strides [[buffer(15)]],
    const device int* tail_src [[buffer(16)]],
    device float* o0 [[buffer(17)]], device float* o1 [[buffer(18)]],
    device float* o2 [[buffer(19)]], device float* o3 [[buffer(20)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_ROLLBACK_CONV_BODY}
}}
template [[host_name("bt_rollback_conv")]] kernel void mtplx_inkling_batch_tree_rollback_conv_impl<4, 3, 1024, 1024, 2304, 2304, true, true, true, true>(
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device float*, const constant int64_t*, const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*, const device float*, const constant int64_t*,
    const device int*, device float*, device float*, device float*, device float*, uint3);
""",
    ))

    # 15b. mtplx_inkling_batch_tree_rollback_conv_pair (29 buffers <= 31)
    shaders.append((
        "mtplx_inkling_batch_tree_rollback_conv_pair",
        preamble + "#define TREE_MODE 1\n" + f"""
template <int B, int W, int KEEP, int AW0, int AW1, int AW2, int AW3,
          int BW0, int BW1, int BW2, int BW3>
kernel void mtplx_inkling_batch_tree_rollback_conv_pair_impl(
    const device float* ap0 [[buffer(0)]],
    const device float* ap1 [[buffer(1)]],
    const device float* ap2 [[buffer(2)]],
    const device float* ap3 [[buffer(3)]],
    const device bfloat16_t* ax0 [[buffer(4)]], const constant int64_t* ax0_strides [[buffer(5)]],
    const device bfloat16_t* ax1 [[buffer(6)]], const constant int64_t* ax1_strides [[buffer(7)]],
    const device bfloat16_t* ax2 [[buffer(8)]],
    const device float* ax3 [[buffer(9)]],
    const device float* bp0 [[buffer(10)]],
    const device float* bp1 [[buffer(11)]],
    const device float* bp2 [[buffer(12)]],
    const device float* bp3 [[buffer(13)]],
    const device bfloat16_t* bx0 [[buffer(14)]], const constant int64_t* bx0_strides [[buffer(15)]],
    const device bfloat16_t* bx1 [[buffer(16)]], const constant int64_t* bx1_strides [[buffer(17)]],
    const device bfloat16_t* bx2 [[buffer(18)]],
    const device float* bx3 [[buffer(19)]],
    const device int* tail_src [[buffer(20)]],
    device float* ao0 [[buffer(21)]], device float* ao1 [[buffer(22)]],
    device float* ao2 [[buffer(23)]], device float* ao3 [[buffer(24)]],
    device float* bo0 [[buffer(25)]], device float* bo1 [[buffer(26)]],
    device float* bo2 [[buffer(27)]], device float* bo3 [[buffer(28)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{_BATCH_ROLLBACK_CONV_PAIR_BODY}
}}
template [[host_name("bt_rollback_conv_pair")]] kernel void mtplx_inkling_batch_tree_rollback_conv_pair_impl<4, 6, 3, 1024, 1024, 2304, 2304, 1024, 1024, 2304, 2304>(
    const device float*, const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device float*,
    const device float*, const device float*, const device float*, const device float*,
    const device bfloat16_t*, const constant int64_t*, const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device float*,
    const device int*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*, uint3);
""",
    ))

    # 16a. mtplx_inkling_batch_tree_project_dense (28 buffers <= 31)
    shaders.append((
        "mtplx_inkling_batch_tree_project_dense",
        preamble + _batch_project_header(False, True) + f"""
template <typename T16, int B, int W, int M, int RCH, bool FULL_CHUNK, bool GLOBAL,
          int D, int QH, int HD, int RD, int KH, int KN, int GN, int GROWS, int TAPS,
          bool HAS_TAIL, bool CONV_CM, bool VNORM,
          uint QK_CLIP, uint REL_CLIP, uint CLIP_EPS, uint NORM_EPS, uint DIVISOR,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_batch_tree_project_dense_impl(
    const device T16* xq [[buffer(0)]],
    const device T16* xk [[buffer(1)]],
    const device T16* xv [[buffer(2)]],
    const device T16* wq [[buffer(3)]],
    const device T16* wr [[buffer(4)]],
    const device T16* wsink [[buffer(5)]],
    const device T16* wg [[buffer(6)]],
    const device T16* wk [[buffer(7)]],
    const device T16* wv [[buffer(8)]],
    const device T16* wkt [[buffer(9)]],
    const device T16* wvt [[buffer(10)]],
    const device T16* q_scale [[buffer(11)]],
    const device T16* r_scale [[buffer(12)]],
    const device float* k_conv [[buffer(13)]],
    const device float* v_conv [[buffer(14)]],
    const device float* k_tail [[buffer(15)]],
    const device float* v_tail [[buffer(16)]],
    const device int* offsets [[buffer(17)]],
    const device int* hist_idx [[buffer(18)]],
    const device int* depths [[buffer(19)]],
    device T16* q_out [[buffer(20)]],
    device T16* rel_out [[buffer(21)]],
    device T16* sink_out [[buffer(22)]],
    device T16* gate_out [[buffer(23)]],
    device T16* k_rows [[buffer(24)]],
    device T16* v_rows [[buffer(25)]],
    device T16* k_conv_in [[buffer(26)]],
    device T16* v_conv_in [[buffer(27)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_PROJECT_BODY}
}}
template [[host_name("bt_proj_dense_bf16_global_m24")]] kernel void mtplx_inkling_batch_tree_project_dense_impl<
    bfloat16_t, 4, 6, 24, 12, true, true, 2304, 24, 128, 16, 8, 1024, 3072, 64, 4, true, false, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x40400000u, 0x44800000u, 0x3e19999au>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    const device int*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint, uint);
""",
    ))

    # 16b. mtplx_inkling_batch_tree_project_affine (29 buffers <= 31)
    shaders.append((
        "mtplx_inkling_batch_tree_project_affine",
        preamble + _batch_project_header(True, True) + f"""
template <typename T16, int B, int W, int M, int RCH, bool FULL_CHUNK, bool GLOBAL,
          int D, int QH, int HD, int RD, int KH, int KN, int GN, int GROWS, int TAPS,
          bool HAS_TAIL, bool CONV_CM, bool VNORM,
          uint QK_CLIP, uint REL_CLIP, uint CLIP_EPS, uint NORM_EPS, uint DIVISOR,
          uint LOG_FLOOR, uint LOG_ALPHA,
          int QB, int QG, int RB, int RG, int GB, int GG, int KB, int KG, int VB, int VG,
          int QSO, int RSO, int GSO, int KSO, int VSO>
kernel void mtplx_inkling_batch_tree_project_affine_impl(
    const device T16* xq [[buffer(0)]],
    const device T16* xk [[buffer(1)]],
    const device T16* xv [[buffer(2)]],
    const device uint32_t* wq [[buffer(3)]],
    const device uint32_t* wr [[buffer(4)]],
    const device T16* wsink [[buffer(5)]],
    const device uint32_t* wg [[buffer(6)]],
    const device uint32_t* wk [[buffer(7)]],
    const device uint32_t* wv [[buffer(8)]],
    const device T16* wkt [[buffer(9)]],
    const device T16* wvt [[buffer(10)]],
    const device T16* sb [[buffer(11)]],
    const device T16* q_scale [[buffer(12)]],
    const device T16* r_scale [[buffer(13)]],
    const device float* k_conv [[buffer(14)]],
    const device float* v_conv [[buffer(15)]],
    const device float* k_tail [[buffer(16)]],
    const device float* v_tail [[buffer(17)]],
    const device int* offsets [[buffer(18)]],
    const device int* hist_idx [[buffer(19)]],
    const device int* depths [[buffer(20)]],
    device T16* q_out [[buffer(21)]],
    device T16* rel_out [[buffer(22)]],
    device T16* sink_out [[buffer(23)]],
    device T16* gate_out [[buffer(24)]],
    device T16* k_rows [[buffer(25)]],
    device T16* v_rows [[buffer(26)]],
    device T16* k_conv_in [[buffer(27)]],
    device T16* v_conv_in [[buffer(28)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_PROJECT_BODY}
}}
template [[host_name("bt_proj_affine4_bf16_slide_m24")]] kernel void mtplx_inkling_batch_tree_project_affine_impl<
    bfloat16_t, 4, 6, 24, 8, true, false, 2304, 24, 128, 16, 8, 1024, 3072, 64, 0, true, true, true,
    0x41a00000u, 0x41000000u, 0x358637bdu, 0x358637bdu, 0x400f34d6u, 0x44800000u, 0x3e19999au,
    4, 64, 4, 64, 4, 64, 4, 64, 4, 64, 0, 221184, 248832, 470016, 543744>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device uint32_t*, const device uint32_t*, const device bfloat16_t*,
    const device uint32_t*, const device uint32_t*, const device uint32_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    const device int*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint, uint);
""",
    ))

    # 17. mtplx_inkling_batch_tree_attn_output
    shaders.append((
        "mtplx_inkling_batch_tree_attn_output",
        preamble + "#define TREE_MODE 1\n" + _BATCH_SKINNY_LINEAR_HEADER + f"""
template <typename T, int B, int W, int N, int K, int B_CHUNK, bool FULL_B,
          bool HAS_TAIL, bool BOUNDARY, bool CONV_CM, uint DIVISOR>
kernel void mtplx_inkling_batch_tree_attn_output_impl(
    const device T* hg [[buffer(0)]],
    const device T* wo [[buffer(1)]],
    const device float* cw [[buffer(2)]],
    const device float* tail [[buffer(3)]],
    const device T* x [[buffer(4)]],
    const device int* hist_idx [[buffer(5)]],
    device float* partial [[buffer(6)]],
    device T* taps [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{_BATCH_ATTN_OUTPUT_BODY}
}}
template [[host_name("bt_attn_out_bf16_b4w6")]] kernel void mtplx_inkling_batch_tree_attn_output_impl<
    bfloat16_t, 4, 6, 2304, 3072, 2, true, true, false, true, 0x400f34d6u>(
    const device bfloat16_t*, const device bfloat16_t*, const device float*,
    const device float*, const device bfloat16_t*, const device int*,
    device float*, device bfloat16_t*, uint3, uint, uint);
""",
    ))

    return shaders


__all__ = [
    "BATCH_FAST_VERIFY_ENV",
    "BATCH_FUSED_STAGE_A_ENV",
    "BATCH_FUSED_STAGE_C_ENV",
    "BATCH_NATIVE_REPLAY_ENV",
    "BATCH_SKINNY_LINEAR_ENV",
    "BATCH_TREE_VERIFY_SITE_NAME",
    "BATCH_VERIFY_SITE_NAME",
    "BatchTreeVerifyPending",
    "BatchTreeVerifyPrepared",
    "BatchVerifyPending",
    "BatchVerifyPrepared",
    "MAX_FAST_BATCH_ROWS",
    "all_metal_shaders",
    "batch_attn_output",
    "batch_commit_step",
    "batch_expert_combine_conv",
    "batch_fast_verify_enabled",
    "batch_fast_verify_forced",
    "batch_fused_stage_a_enabled",
    "batch_fused_stage_c_enabled",
    "batch_heads",
    "batch_markov_fold_q8_add",
    "batch_markov_rnn_step",
    "batch_native_replay_enabled",
    "batch_project",
    "batch_rel_attend",
    "batch_rollback_conv",
    "batch_rollback_conv_pair",
    "batch_short_conv",
    "batch_skinny_linear",
    "batch_skinny_linear_enabled",
    "batch_tree_attn_output",
    "batch_tree_commit_step",
    "batch_tree_expert_combine_conv",
    "batch_tree_heads",
    "batch_tree_project",
    "batch_tree_rel_attend",
    "batch_tree_rollback_conv",
    "batch_tree_rollback_conv_pair",
    "batch_tree_short_conv",
    "batch_tree_verify_program_key",
    "batch_tree_verify_site",
    "batch_tree_verify_step",
    "batch_verify_program_key",
    "batch_verify_site",
    "batch_verify_step",
    "flatten_batch_tree_verify_outputs",
    "flatten_batch_verify_outputs",
    "pregrow_fast_batch_kv",
    "prepare_batch_tree_verify_inputs",
    "prepare_batch_verify_inputs",
    "unflatten_batch_tree_verify_outputs",
    "unflatten_batch_verify_outputs",
]
