"""Compiled Metal target tree-verify engine for Inkling 2 Mini DFlash2 decode.

Runs all 48 Inkling layer visits over a speculative draft tree (``W = 1..32`` rows,
typically ``1..16``) through compiled Metal kernels, 64-row NAX-aligned joined
projections, ``fast.read`` / ``fast.read_lean`` / ``fast.attn_input`` / ``fast.experts``
``PANEL`` MoE, and in-place KV + short-conv compaction — completely avoiding eager
Python MLX fallback overhead.

Compiled Metal kernels (all offline-verified via ``xcrun -sdk macosx metal``):
1. ``mtplx_inkling_tree_short_conv``: single-dispatch static AND dynamic 4-tap short
   convolution along ``conv_ancestor_indices[W, 4]`` with optional fused residual add.
2. ``mtplx_inkling_tree_heads_prep``: single-dispatch Q/Rel scaled L2 clip + global
   tree-depth ``tau(pos0 + depths[r] + 1)`` + K L2 clip + V gain-free RMS norm + transpose.
3. ``mtplx_inkling_tree_rel_attend`` (single-dispatch for sliding rings & short global;
   split-K 2-pass with cross-row KV reuse for long global contexts up to 200K+):
   mask-free relative attention over in-place committed KV + ancestor-bitmask tree KV,
   folding per-head ``sink`` and exact inline ``sigmoid(gate)``.
4. ``mtplx_inkling_tree_moe_combine_conv``: single-dispatch 8-way MoE combine +
   tree-aware ``mlp_sconv`` + residual add paired directly with ``fast.experts`` ``PANEL``.
5. ``mtplx_inkling_tree_compact_kv_conv``: single-dispatch winning-path K/V gather +
   4-slot conv-tail compaction along ``path_rows``, paired with in-place KV ring/bank
   writes (zero full-cache reallocation or temporal-order copy).

Set ``MTPLX_INKLING_DFLASH2_FAST_VERIFY=0`` to route through ``bridge.py``'s exact MLX
reference path for bit/Class-C parity auditing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import struct
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache
import numpy as np

from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites

from .. import launch_limits
from .. import model as ref
from ..cache import WindowCache
from ..fast import attend as fast_attend
from ..fast import attn_input as fast_attn_input
from ..fast import engine_site
from ..fast import experts as fast_experts
from ..fast import read as fast_read
from ..fast import step as fast_step
from ..fast.decoder import fast_enabled
from ..fast.frame_reads import final_hidden, pass_stack
from ..fast.pass_messages import attach as attach_message, pass_rows
from ..fast.state import BANK_STEP, MAX_PANEL, DecodeState, _row_writer, round_up
from ..precision import AffineWeight
from .bridge import compact_tree_kv_and_conv, tree_relative_bias, tree_short_conv
from .tree import DraftTree

FAST_VERIFY_ENV = "MTPLX_INKLING_DFLASH2_FAST_VERIFY"
NATIVE_REPLAY_ENV = "MTPLX_INKLING_DFLASH2_NATIVE_REPLAY"
NAME = "inkling.dflash2_verify"
_ATTRIBUTE = "_mtplx_inkling_dflash2_verify_site"
_REPLAY_BUCKETS = (4, 8, 12, 16, 32)
_WARM_TRIES = 10
_OFF_VALUES = ("0", "off", "false", "no")
_METAL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_SPLIT_K_FROM = 256
_LONG_GLOBAL_SPLIT_FROM = 2048


def fast_tree_verify_enabled() -> bool:
    """Whether the compiled Metal target tree-verify engine is enabled (default True)."""
    return os.environ.get(FAST_VERIFY_ENV, "1").strip().lower() not in _OFF_VALUES


def native_replay_enabled() -> bool:
    """Whether native ReplaySite acceleration for DFlash2 tree verify is enabled (default True)."""
    return os.environ.get(NATIVE_REPLAY_ENV, "1").strip().lower() not in _OFF_VALUES


def _gpu_ready(use_metal: bool) -> bool:
    return bool(use_metal and mx.default_device() == mx.gpu and mx.metal.is_available())


def _replay_ready(use_metal: bool) -> bool:
    return _gpu_ready(use_metal)


def _replay_bucket(rows: int) -> int:
    """Return the smallest fixed native-replay width bucket ``>= rows``."""
    r = int(rows)
    for bucket in _REPLAY_BUCKETS:
        if r <= bucket:
            return bucket
    return int(_REPLAY_BUCKETS[-1])


def _row_group_layout(rows: int) -> tuple[int, int]:
    """Return balanced ``(RG, NG)`` row-sharing layout with ``RG <= 8`` and minimal ``NG = ceil(rows / 8)``."""
    r = max(1, int(rows))
    ng = (r + 7) // 8
    rg = (r + ng - 1) // ng
    return rg, ng


def _window_n_splits(valid_count: int, split_threshold: int = _SPLIT_K_FROM) -> int:
    """Bucket sliding-window split-K count so row-shared attention saturates all GPU cores at >= 256 keys."""
    return 1 if int(valid_count) < int(split_threshold) else 8


def _global_n_splits(ctx_len: int, split_threshold: int = _SPLIT_K_FROM) -> int:
    """Bucket global split-K count so native replay grids stay constant across wide context bands."""
    n = int(ctx_len)
    if n < int(split_threshold):
        return 1
    if n <= _LONG_GLOBAL_SPLIT_FROM:
        return 8
    if n <= 16384:
        return 16
    if n <= 65536:
        return 32
    return 64


def _weights(rt: Any) -> list:
    return sites.module_weights(getattr(rt, "model", None))


def _named_weights(rt: Any) -> list:
    return sites.named_model_arrays(rt)


def _output_name(index: int, n_captures: int = 4) -> str:
    if index == 0:
        return "logits"
    if index <= n_captures:
        return f"capture[{index - 1}]"
    visit, part = divmod(index - 1 - n_captures, 6)
    return f"visit[{visit}].{('keys', 'values', 'k_taps', 'v_taps', 'attn_taps', 'mlp_taps')[part]}"


def site(rt: Any):
    """The process-lifetime ReplaySite for DFlash2 tree verify stored on ``rt`` (created lazily)."""
    replay = getattr(rt, _ATTRIBUTE, None)
    if replay is None:
        n_cap = len(getattr(getattr(rt, "model", None), "capture_ids", (5, 23, 41, 48)))
        replay = sites.site_for(
            rt,
            _ATTRIBUTE,
            NAME,
            weights=_weights,
            pin_operands=True,
            names=_named_weights,
            output_names=lambda idx, nc=n_cap: _output_name(idx, nc),
            # Tree verify only reads its inputs (state commits happen after verify), so strided
            # views (conv tails cut from a longer buffer, prefill windows) replay directly.
            fence_strided=False,
            split=0,
        )
        replay.pin_before_each_recording(engine_site.weight_tables)
    return replay


def _pad_tree_inputs(
    tree: DraftTree,
    target_width: int,
    conv_size: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, DraftTree]:
    """Pad per-round tree inputs from ``tree.width`` to fixed bucket ``target_width``.

    Dummy rows ``[rows .. target_width - 1]`` mirror root node 0 (token ``tree.tokens[0]``,
    depth ``0``, ancestor mask ``1u``, and root conv taps ``[keep, keep - 1, ..., 0]`` — all
    strictly in ``0 .. size - 1 < keep + rows``). Real rows ``0 .. rows - 1`` have zero
    dependence on dummy rows in any kernel, and mirroring root 0 ensures dummy rows route to
    the exact same 8 MoE experts as row 0 (zero extra distinct expert weight loads).
    """
    rows = int(tree.width)
    w_pad = int(target_width)
    if w_pad < rows:
        raise ValueError(f"target_width ({w_pad}) < tree.width ({rows})")
    size = int(conv_size)
    keep = size - 1
    anc_real = tree.conv_ancestor_indices(size)
    hist_real = np.clip(keep + anc_real, 0, keep + rows - 1).astype(np.int32)

    if w_pad == rows:
        return (
            mx.array(tree.tokens, dtype=mx.int32),
            mx.array(hist_real, dtype=mx.int32),
            mx.array(tree.ancestor_masks, dtype=mx.uint32),
            mx.array(tree.depths, dtype=mx.int32),
            tree,
        )

    pad = w_pad - rows
    tokens_np = np.empty(w_pad, dtype=np.int32)
    tokens_np[:rows] = tree.tokens
    tokens_np[rows:] = int(tree.tokens[0])

    hist_np = np.empty((w_pad, size), dtype=np.int32)
    hist_np[:rows] = hist_real
    # Root conv lag indices [keep, keep - 1, ..., 0]: every entry is in 0..size-1 (< keep + rows)
    # and reproduces row 0's exact convolution taps for dummy rows.
    hist_np[rows:] = np.arange(size - 1, -1, -1, dtype=np.int32)[None, :]

    anc_masks_np = np.ones(w_pad, dtype=np.uint32)
    anc_masks_np[:rows] = tree.ancestor_masks

    depths_np = np.zeros(w_pad, dtype=np.int32)
    depths_np[:rows] = tree.depths

    parents_np = np.full(w_pad, -1, dtype=np.int32)
    parents_np[:rows] = tree.parents
    children_of = [list(ch) for ch in tree.children_of] + [[] for _ in range(pad)]
    padded_tree = DraftTree(
        tokens=tokens_np,
        parents=parents_np,
        depths=depths_np,
        ancestor_masks=anc_masks_np,
        children_of=children_of,
        parent_candidates=tree.parent_candidates,
        parent_q_base=tree.parent_q_base,
        node_q_cond=np.pad(tree.node_q_cond, (0, pad), constant_values=0.0),
        node_cal_prob=np.pad(tree.node_cal_prob, (0, pad), constant_values=0.0),
        node_is_copy=np.pad(tree.node_is_copy, (0, pad), constant_values=False),
        is_stochastic=tree.is_stochastic,
    )
    return (
        mx.array(tokens_np, dtype=mx.int32),
        mx.array(hist_np, dtype=mx.int32),
        mx.array(anc_masks_np, dtype=mx.uint32),
        mx.array(depths_np, dtype=mx.int32),
        padded_tree,
    )


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _divisor_bits(size: int, dynamic: bool) -> int:
    return _f32_bits(math.sqrt((2 * size + 1) if dynamic else (size + 1)))


# ---------------------------------------------------------------------------
# 1. Compiled Metal Tree Short Convolution (Static & Dynamic + Optional Residual)
# ---------------------------------------------------------------------------

_TREE_SHORT_CONV_SOURCE = r"""
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint C = uint(x_shape[2]);
    const uint W = uint(x_shape[1]);
    if (c >= C || r >= W) return;

    constexpr uint keep = uint(SIZE - 1);
    const float x_cur = static_cast<float>(x[b * x_strides[0] + r * x_strides[1] + c * x_strides[2]]);

    float acc = 0.0f;
    if (DYNAMIC) {
        const uint head = c / (C / uint(HEADS));
        for (uint lag = 0; lag < uint(SIZE); ++lag) {
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            float h_val;
            if (idx < int(keep)) {
                if (HAS_PREV) {
                    h_val = prev[b * prev_strides[0] + uint(idx) * prev_strides[1] + c * prev_strides[2]];
                } else {
                    h_val = 0.0f;
                }
            } else {
                h_val = static_cast<float>(
                    x[b * x_strides[0] + uint(idx - int(keep)) * x_strides[1] + c * x_strides[2]]
                );
            }
            const float offset = static_cast<float>(
                change[b * change_strides[0] + r * change_strides[1] + (head * uint(SIZE) + lag) * change_strides[2]]
            );
            const float coeff = weight[lag * weight_strides[0] + c * weight_strides[1]] + offset;
            const float product = h_val * coeff;
            acc = acc + product;
        }
    } else {
        // Static: oldest tap first (j = 0 .. SIZE - 1, lag = SIZE - 1 - j), exact match to short_conv.
        for (uint j = 0; j < uint(SIZE); ++j) {
            const uint lag = uint(SIZE - 1) - j;
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            float h_val;
            if (idx < int(keep)) {
                if (HAS_PREV) {
                    h_val = prev[b * prev_strides[0] + uint(idx) * prev_strides[1] + c * prev_strides[2]];
                } else {
                    h_val = 0.0f;
                }
            } else {
                h_val = static_cast<float>(
                    x[b * x_strides[0] + uint(idx - int(keep)) * x_strides[1] + c * x_strides[2]]
                );
            }
            const float w_val = weight[j * weight_strides[0] + c * weight_strides[1]];
            if (FORM == 0) {
                acc += h_val * w_val;
            } else {
                acc = metal::fma(h_val, w_val, acc);
            }
        }
    }

    const float value = (x_cur + acc) / as_type<float>(uint(DIVISOR));
    const T conv_t = static_cast<T>(value);
    const size_t out_at = (size_t(b) * size_t(W) + size_t(r)) * size_t(C) + size_t(c);
    if (OUT_RESIDUAL) {
        float joined = static_cast<float>(conv_t);
        if (HAS_ADD) {
            joined = joined + static_cast<float>(add[b * add_strides[0] + r * add_strides[1] + c * add_strides[2]]);
        }
        out[out_at] = static_cast<U>(joined);
    } else {
        out[out_at] = static_cast<U>(conv_t);
    }

    if (WRITE_HIST) {
        const size_t hist_rows = size_t(keep + W);
        if (r == 0u) {
            for (uint t = 0; t < keep; ++t) {
                float pv = 0.0f;
                if (HAS_PREV) {
                    pv = prev[b * prev_strides[0] + t * prev_strides[1] + c * prev_strides[2]];
                }
                hist[(size_t(b) * hist_rows + size_t(t)) * size_t(C) + size_t(c)] = pv;
            }
        }
        hist[(size_t(b) * hist_rows + size_t(keep + r)) * size_t(C) + size_t(c)] = x_cur;
    } else {
        hist[out_at] = x_cur;
    }
"""


@lru_cache(maxsize=1)
def _tree_short_conv_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_short_conv",
        input_names=["x", "prev", "weight", "change", "hist_idx", "add"],
        output_names=["out", "hist"],
        source=_TREE_SHORT_CONV_SOURCE,
        ensure_row_contiguous=False,
    )


def tree_conv_hist_indices(tree: DraftTree, size: int = 4) -> mx.array:
    """Compute ``[W, size]`` int32 indices into ``[prev_tail, x]`` for tree short convolution."""
    keep = int(size) - 1
    anc = tree.conv_ancestor_indices(int(size))
    idx = np.clip(keep + anc, 0, keep + tree.width - 1).astype(np.int32)
    return mx.array(idx, dtype=mx.int32)


def tree_short_conv_fast(
    x: mx.array,
    prev_tail: mx.array | None,
    weight: mx.array,
    tree: DraftTree,
    *,
    hist_idx: mx.array | None = None,
    dynamic_weight: Any = None,
    dynamic_change: mx.array | None = None,
    drive: mx.array | None = None,
    add: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    write_history: bool = True,
    form: int = 0,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Compiled Metal static/dynamic short convolution along tree ancestors (with exact fallback).

    When ``write_history=True``, returns ``(out, combined_history [B, keep + W, C])`` matching
    ``bridge.tree_short_conv`` identically. When ``write_history=False``, returns
    ``(out, taps [B, W, C])`` float32 for ``TreeVisitDelta``.
    """
    bsz, width, channels = x.shape
    size = int(weight.shape[0])
    keep = size - 1
    dynamic = dynamic_change is not None or dynamic_weight is not None

    change = dynamic_change
    if dynamic and change is None:
        if drive is None:
            raise ValueError("Dynamic tree short convolution requires drive or dynamic_change")
        change = (
            dynamic_weight.product(drive)
            if isinstance(dynamic_weight, AffineWeight)
            else drive.astype(dynamic_weight.dtype) @ dynamic_weight.T
        )

    if (
        _gpu_ready(use_metal)
        and x.ndim == 3
        and x.dtype in _METAL_DTYPES
        and weight.ndim == 2
        and weight.dtype == mx.float32
        and size >= 2
        and int(weight.shape[1]) == channels
        and (out_dtype is None or out_dtype in _METAL_DTYPES)
        and (add is None or add.dtype in _METAL_DTYPES)
        and (change is None or change.dtype in _METAL_DTYPES)
    ):
        heads = int(change.shape[-1]) // size if dynamic else 1
        if not dynamic or (heads > 0 and int(change.shape[-1]) == heads * size and channels % heads == 0):
            h_idx = tree_conv_hist_indices(tree, size) if hist_idx is None else hist_idx
            h_idx_c = h_idx if h_idx.dtype == mx.int32 else h_idx.astype(mx.int32)
            prev_in = (
                mx.zeros((1, 1, 1), dtype=mx.float32)
                if prev_tail is None
                else (prev_tail if prev_tail.dtype == mx.float32 else prev_tail.astype(mx.float32))
            )
            change_in = x if not dynamic else change
            add_in = x if add is None else add
            res_dtype = x.dtype if out_dtype is None else out_dtype
            hist_rows = (keep + width) if write_history else width
            try:
                out, hist = _tree_short_conv_kernel()(
                    inputs=[x, prev_in, weight, change_in, h_idx_c, add_in],
                    template=[
                        ("T", x.dtype),
                        ("U", res_dtype),
                        ("SIZE", size),
                        ("HEADS", heads),
                        ("DYNAMIC", dynamic),
                        ("HAS_PREV", prev_tail is not None),
                        ("OUT_RESIDUAL", out_dtype is not None),
                        ("HAS_ADD", add is not None),
                        ("WRITE_HIST", bool(write_history)),
                        ("FORM", int(form)),
                        ("DIVISOR", _divisor_bits(size, dynamic)),
                    ],
                    grid=(channels, width, bsz),
                    threadgroup=(min(256, max(1, channels)), 1, 1),
                    output_shapes=[(bsz, width, channels), (bsz, hist_rows, channels)],
                    output_dtypes=[res_dtype, mx.float32],
                )
                return out, hist
            except launch_limits.GroupRefused:
                pass

    out, full_hist = tree_short_conv(
        x,
        prev_tail,
        weight,
        tree,
        dynamic_weight=dynamic_weight,
        drive=drive,
        add=add,
        out_dtype=out_dtype,
    )
    if not write_history:
        return out, x.astype(mx.float32)
    return out, full_hist


# ---------------------------------------------------------------------------
# 2. Compiled Metal Tree Heads Prep (Clips + Tree-Depth Global Tau + V-Norm + Transpose)
# ---------------------------------------------------------------------------

_TREE_HEADS_PREP_SOURCE = r"""
    // Grid: x = (QH + 2 * KH) * 32, y = W; Threadgroup = (32, 1, 1).
    // One simdgroup per (head_unit, tree_row). Reads 3D strided (1, W, C) inputs and native-dtype
    // q_scale/r_scale directly with zero copy or cast launches!
    const uint unit = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint W = uint(q_in_shape[1]);
    if (r >= W) return;

    constexpr uint DPT = uint(HD) / 32u;
    float tau = 1.0f;
    if (GLOBAL) {
        const float p = static_cast<float>(int(pos[0]) + depths[r * depths_strides[0]] + 1);
        const float d = p / as_type<float>(uint(LOG_FLOOR));
        const float m = (d > 1.0f) ? d : 1.0f;
        tau = 1.0f + as_type<float>(uint(LOG_ALPHA)) * metal::precise::log(m);
    }

    if (unit < uint(QH)) {
        const uint h = unit;
        float val[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            const float x = static_cast<float>(
                q_in[r * q_in_strides[1] + (h * uint(HD) + d) * q_in_strides[2]]
            );
            const float sc = static_cast<float>(
                q_scale[h * q_scale_strides[0] + d * q_scale_strides[1]]
            );
            val[j] = x * sc;
            sq += val[j] * val[j];
        }
        const float norm = metal::precise::sqrt(simd_sum(sq));
        const float ratio = as_type<float>(uint(QK_CLIP)) / (norm + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            T y = static_cast<T>(val[j] * factor);
            if (GLOBAL) {
                y = static_cast<T>(static_cast<float>(y) * tau);
            }
            q_out[(size_t(r) * uint(QH) + h) * uint(HD) + d] = y;
        }
        if (lane == 0u) {
            float rv[RD];
            float rsq = 0.0f;
            for (uint j = 0; j < uint(RD); ++j) {
                const float x = static_cast<float>(
                    r_in[r * r_in_strides[1] + (h * uint(RD) + j) * r_in_strides[2]]
                );
                const float sc = static_cast<float>(
                    r_scale[h * r_scale_strides[0] + j * r_scale_strides[1]]
                );
                rv[j] = x * sc;
                rsq += rv[j] * rv[j];
            }
            const float rnorm = metal::precise::sqrt(rsq);
            const float rratio = as_type<float>(uint(REL_CLIP)) / (rnorm + as_type<float>(uint(CLIP_EPS)));
            const float rfactor = (1.0f < rratio) ? 1.0f : rratio;
            for (uint j = 0; j < uint(RD); ++j) {
                T y = static_cast<T>(rv[j] * rfactor);
                if (GLOBAL) {
                    y = static_cast<T>(static_cast<float>(y) * tau);
                }
                rel_out[(size_t(r) * uint(QH) + h) * uint(RD) + j] = y;
            }
        }
    } else if (unit < uint(QH + KH)) {
        const uint g = unit - uint(QH);
        float kv[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            kv[j] = static_cast<float>(
                k_in[r * k_in_strides[1] + (g * uint(HD) + d) * k_in_strides[2]]
            );
            sq += kv[j] * kv[j];
        }
        const float norm = metal::precise::sqrt(simd_sum(sq));
        const float ratio = as_type<float>(uint(QK_CLIP)) / (norm + as_type<float>(uint(CLIP_EPS)));
        const float factor = (1.0f < ratio) ? 1.0f : ratio;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            k_out[(size_t(g) * size_t(W) + size_t(r)) * uint(HD) + d] = static_cast<T>(kv[j] * factor);
        }
    } else {
        const uint g = unit - uint(QH + KH);
        float vv[DPT];
        float sq = 0.0f;
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            vv[j] = static_cast<float>(
                v_in[r * v_in_strides[1] + (g * uint(HD) + d) * v_in_strides[2]]
            );
            sq += vv[j] * vv[j];
        }
        float inv = 1.0f;
        if (VNORM) {
            const float total = simd_sum(sq);
            inv = metal::precise::rsqrt(total / float(HD) + as_type<float>(uint(NORM_EPS)));
        }
        for (uint j = 0; j < DPT; ++j) {
            const uint d = lane * DPT + j;
            v_out[(size_t(g) * size_t(W) + size_t(r)) * uint(HD) + d] = static_cast<T>(vv[j] * inv);
        }
    }
"""


@lru_cache(maxsize=1)
def _tree_heads_prep_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_heads_prep",
        input_names=["q_in", "r_in", "k_in", "v_in", "q_scale", "r_scale", "depths", "pos"],
        output_names=["q_out", "rel_out", "k_out", "v_out"],
        source=_TREE_HEADS_PREP_SOURCE,
        ensure_row_contiguous=False,
    )


def tree_heads_prep_fast(
    layer: Any,
    q_lin: mx.array,
    r_lin: mx.array,
    k_conv: mx.array,
    v_conv: mx.array,
    depths_mx: mx.array,
    pos_u32: mx.array,
    *,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Single-dispatch Metal head clip + global tree-depth tau + V-norm + KV transpose."""
    cfg = layer.cfg
    rows = int(q_lin.shape[1])
    qh, hd = int(layer.q_scale.shape[0]), int(layer.q_scale.shape[1])
    rd = int(layer.r_scale.shape[1])
    kh = int(k_conv.shape[-1]) // hd
    dtype = q_lin.dtype
    global_visit = not layer.sliding

    if (
        _gpu_ready(use_metal)
        and q_lin.ndim == 3
        and r_lin.ndim == 3
        and k_conv.ndim == 3
        and v_conv.ndim == 3
        and int(q_lin.shape[0]) == 1
        and int(q_lin.shape[2]) == qh * hd
        and int(r_lin.shape[2]) == qh * rd
        and int(k_conv.shape[2]) == kh * hd
        and int(v_conv.shape[2]) == kh * hd
        and dtype in _METAL_DTYPES
        and r_lin.dtype == dtype
        and k_conv.dtype == dtype
        and v_conv.dtype == dtype
        and layer.q_scale.dtype in _METAL_DTYPES
        and layer.r_scale.dtype in _METAL_DTYPES
        and hd % 32 == 0
        and 32 <= hd <= 256
        and 1 <= rd <= 64
    ):
        try:
            q_out, rel_out, k_out, v_out = _tree_heads_prep_kernel()(
                inputs=[
                    q_lin,
                    r_lin,
                    k_conv,
                    v_conv,
                    layer.q_scale,
                    layer.r_scale,
                    depths_mx if depths_mx.dtype == mx.int32 else depths_mx.astype(mx.int32),
                    (pos_u32 if pos_u32.dtype == mx.uint32 else pos_u32.astype(mx.uint32)).reshape(1),
                ],
                template=[
                    ("T", dtype),
                    ("SQ", layer.q_scale.dtype),
                    ("SR", layer.r_scale.dtype),
                    ("QH", qh),
                    ("KH", kh),
                    ("HD", hd),
                    ("RD", rd),
                    ("GLOBAL", global_visit),
                    ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
                    ("QK_CLIP", _f32_bits(cfg["qk_l2_clip_threshold"])),
                    ("REL_CLIP", _f32_bits(cfg["rel_l2_clip_threshold"])),
                    ("CLIP_EPS", _f32_bits(1e-6)),
                    ("NORM_EPS", _f32_bits(layer.eps)),
                    ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])),
                    ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
                ],
                grid=((qh + 2 * kh) * 32, rows, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[
                    (1, rows, qh, hd),
                    (1, rows, qh, rd),
                    (1, kh, rows, hd),
                    (1, kh, rows, hd),
                ],
                output_dtypes=[dtype, dtype, dtype, dtype],
            )
            return q_out, rel_out, k_out, v_out
        except launch_limits.GroupRefused:
            pass

    q = ref.clip_heads(q_lin.reshape(1, rows, qh, hd), cfg["qk_l2_clip_threshold"], layer.q_scale)
    rel = ref.clip_heads(r_lin.reshape(1, rows, qh, rd), cfg["rel_l2_clip_threshold"], layer.r_scale)
    k = ref.clip_heads(k_conv.reshape(1, rows, kh, hd), cfg["qk_l2_clip_threshold"])
    v = v_conv.reshape(1, rows, kh, hd)
    if cfg["use_value_norm_no_gamma"]:
        v = ref.norm(v, None, layer.eps).astype(dtype)
    if global_visit:
        pos = depths_mx.astype(mx.int32) + pos_u32.astype(mx.int32).reshape(()) + 1
        tau = 1 + cfg["log_scaling_alpha"] * mx.log(mx.maximum(pos / cfg["log_scaling_n_floor"], 1))
        q = (q.astype(mx.float32) * tau[:, None, None]).astype(q.dtype)
        rel = (rel.astype(mx.float32) * tau[:, None, None]).astype(rel.dtype)
    return q, rel, k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# 3. Compiled Metal Tree Relative Attention (Zero Mask Materialization + Sink + Gate)
# ---------------------------------------------------------------------------

_TREE_REL_ATTEND_HEADER = r"""
template <int DPT>
inline float tree_qk_dot(thread const float (&qv)[DPT], thread const float (&kv)[DPT], float bias) {
    float part = 0.0f;
    for (int d = 0; d < DPT; ++d) {
        part += qv[d] * kv[d];
    }
    return simd_sum(part) + bias;
}

template <int DPT>
inline void tree_softmax_take(
    thread float& m_run,
    thread float& l_run,
    thread float (&acc)[DPT],
    float logit,
    thread const float (&vv)[DPT]
) {
    const float m_new = metal::max(m_run, logit);
    const float keep = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
    const float w = metal::exp(logit - m_new);
    for (int d = 0; d < DPT; ++d) {
        acc[d] = acc[d] * keep + w * vv[d];
    }
    l_run = l_run * keep + w;
    m_run = m_new;
}

inline float tree_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
"""

_TREE_REL_ATTEND_SINGLE_SOURCE = r"""
    // Single-dispatch mask-free row-shared tree relative attention over in-place committed KV + tree KV.
    // Shares each committed KV row across RG <= 8 tree rows and GROUP query heads in lockstep!
    // Grid: x = NG * (32 * RG), y = KH; Threadgroup = (32 * RG, 1, 1).
    constexpr int DPT = HD / 32;
    const int rgroup = int(threadgroup_position_in_grid.x);
    const int g = int(threadgroup_position_in_grid.y);
    const int rl = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rows = int(q_shape[1]);
    const int r = rgroup * RG + rl;
    if (r >= rows) return;

    const int ctx_len = int(params[0]);
    const int valid_cnt = int(params[1]);
    const int newest = int(params[2]);
    const int win = int(params[3]);
    const int cap = int(kc_shape[2]);
    const int depth_r = depths[r];
    const uint mask_r = anc_masks[r];
    const int h0 = g * GROUP;
    const float scale = as_type<float>(uint(SCALE));

    float qs[GROUP][DPT];
    float m_run[GROUP];
    float l_run[GROUP];
    float acc[GROUP][DPT];
    for (int h3 = 0; h3 < GROUP; ++h3) {
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            qs[h3][d] = scale * static_cast<float>(
                q[r * q_strides[1] + (h0 + h3) * q_strides[2] + dim * q_strides[3]]
            );
            acc[h3][d] = 0.0f;
        }
        m_run[h3] = -INFINITY;
        l_run[h3] = 0.0f;
    }

    const device T* kc_g = kc + g * kc_strides[1];
    const device T* vc_g = vc + g * vc_strides[1];
    const int64_t kc_s2 = kc_strides[2];
    const int64_t vc_s2 = vc_strides[2];
    const bool kv_unit = (kc_strides[3] == 1 && vc_strides[3] == 1);
    const device T* prof_r = prof + r * prof_strides[1] + h0 * prof_strides[2];
    const int64_t prof_s2 = prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];

    // 1. Committed history read in place in chronological oldest-to-newest order,
    //    shared in lockstep across all RG tree rows in this threadgroup!
    const int n_keys = WINDOW ? valid_cnt : ctx_len;
    for (int p = 0; p < n_keys; ++p) {
        int slot;
        int dist;
        if (WINDOW) {
            const int age = (valid_cnt - 1) - p;
            dist = (age + 1) + depth_r;
            if (dist >= win) continue;
            slot = newest - age;
            if (slot < 0) slot += cap;
        } else {
            slot = p;
            dist = (ctx_len - p) + depth_r;
        }
        float kv[DPT], vv[DPT];
        if (kv_unit) {
            const device T* kp = kc_g + slot * kc_s2 + lane * DPT;
            const device T* vp = vc_g + slot * vc_s2 + lane * DPT;
            for (int d = 0; d < DPT; ++d) {
                kv[d] = static_cast<float>(kp[d]);
                vv[d] = static_cast<float>(vp[d]);
            }
        } else {
            const device T* kp = kc_g + slot * kc_s2;
            const device T* vp = vc_g + slot * vc_s2;
            for (int d = 0; d < DPT; ++d) {
                const int dim = lane * DPT + d;
                kv[d] = static_cast<float>(kp[dim * kc_strides[3]]);
                vv[d] = static_cast<float>(vp[dim * vc_strides[3]]);
            }
        }
        for (int h3 = 0; h3 < GROUP; ++h3) {
            float bias = 0.0f;
            if (dist < EXTENT) {
                bias = static_cast<float>(prof_r[h3 * prof_s2 + dist * prof_s3]);
            }
            const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
            tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
        }
    }

    // 2. Visible tree ancestor keys in chronological root-to-node depth order (0 .. depth_r).
    //    Because tree rows are in preorder (parent < child), ascending set bits of mask_r
    //    are strictly ascending by depth; masked siblings are skipped so FP32 accumulation
    //    order is invariant to siblings and bit-identical to serial 1-token AR!
    uint rem_mask = mask_r;
    while (rem_mask != 0u) {
        const int j = int(metal::ctz(rem_mask));
        rem_mask &= (rem_mask - 1u);
        if (j >= rows) break;
        const int dist = depth_r - depths[j];
        if (WINDOW && (dist < 0 || dist >= win)) continue;
        float kv[DPT], vv[DPT];
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            kv[d] = static_cast<float>(kr[g * kr_strides[1] + j * kr_strides[2] + dim * kr_strides[3]]);
            vv[d] = static_cast<float>(vr[g * vr_strides[1] + j * vr_strides[2] + dim * vr_strides[3]]);
        }
        for (int h3 = 0; h3 < GROUP; ++h3) {
            float bias = 0.0f;
            if (dist >= 0 && dist < EXTENT) {
                bias = static_cast<float>(prof_r[h3 * prof_s2 + dist * prof_s3]);
            }
            const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
            tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
        }
    }

    // 3. Fold per-(row, head) attention sink logit (value = 0) + optional exact inline sigmoid(gate).
    float zero_v[DPT];
    for (int d = 0; d < DPT; ++d) zero_v[d] = 0.0f;
    for (int h3 = 0; h3 < GROUP; ++h3) {
        const int h = h0 + h3;
        const float sink_l = static_cast<float>(
            sink[r * sink_strides[1] + h * sink_strides[2]]
        );
        tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], sink_l, zero_v);
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            const float raw_o = (l_run[h3] > 0.0f) ? (acc[h3][d] / l_run[h3]) : 0.0f;
            const size_t at = (size_t(r) * size_t(QH) + size_t(h)) * size_t(HD) + size_t(dim);
            if (HAS_GATE) {
                const float hv = static_cast<float>(static_cast<T>(raw_o));
                const float gx = static_cast<float>(
                    gate[r * gate_strides[1] + (h * HD + dim) * gate_strides[2]]
                );
                out[at] = static_cast<T>(hv * tree_precise_sigmoid(gx));
            } else {
                out[at] = static_cast<T>(raw_o);
            }
        }
    }
"""

_TREE_REL_ATTEND_SPLIT_PARTIALS_SOURCE = r"""
    // Split-K row-shared tree relative attention partials (both sliding-window rings & global banks!).
    // Shares each committed KV row across RG <= 8 tree rows and GROUP query heads in lockstep
    // while splitting committed keys across n_splits threadgroups to saturate all GPU cores!
    // Grid: x = n_splits * NG * (32 * RG), y = KH; Threadgroup = (32 * RG, 1, 1).
    constexpr int DPT = HD / 32;
    const int tg_x = int(threadgroup_position_in_grid.x);
    const int split = tg_x / NG;
    const int rgroup = tg_x % NG;
    const int g = int(threadgroup_position_in_grid.y);
    const int rl = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rows = int(q_shape[1]);
    const int r = rgroup * RG + rl;
    if (r >= rows) return;

    const int ctx_len = int(params[0]);
    const int valid_cnt = int(params[1]);
    const int newest = int(params[2]);
    const int win = int(params[3]);
    const int n_splits = int(params[4]);
    const int cap = int(kc_shape[2]);
    const int depth_r = depths[r];
    const uint mask_r = anc_masks[r];
    const int h0 = g * GROUP;
    const float scale = as_type<float>(uint(SCALE));

    float qs[GROUP][DPT];
    float m_run[GROUP];
    float l_run[GROUP];
    float acc[GROUP][DPT];
    for (int h3 = 0; h3 < GROUP; ++h3) {
        for (int d = 0; d < DPT; ++d) {
            const int dim = lane * DPT + d;
            qs[h3][d] = scale * static_cast<float>(
                q[r * q_strides[1] + (h0 + h3) * q_strides[2] + dim * q_strides[3]]
            );
            acc[h3][d] = 0.0f;
        }
        m_run[h3] = -INFINITY;
        l_run[h3] = 0.0f;
    }

    const device T* kc_g = kc + g * kc_strides[1];
    const device T* vc_g = vc + g * vc_strides[1];
    const int64_t kc_s2 = kc_strides[2];
    const int64_t vc_s2 = vc_strides[2];
    const bool kv_unit = (kc_strides[3] == 1 && vc_strides[3] == 1);
    const device T* prof_r = prof + r * prof_strides[1] + h0 * prof_strides[2];
    const int64_t prof_s2 = prof_strides[2];
    const int64_t prof_s3 = prof_strides[3];

    const int n_keys = WINDOW ? valid_cnt : ctx_len;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int p_beg = split * chunk;
    const int p_end = metal::min(p_beg + chunk, n_keys);

    for (int p = p_beg; p < p_end; ++p) {
        int slot;
        int dist;
        if (WINDOW) {
            const int age = (valid_cnt - 1) - p;
            dist = (age + 1) + depth_r;
            if (dist >= win) continue;
            slot = newest - age;
            if (slot < 0) slot += cap;
        } else {
            slot = p;
            dist = (ctx_len - p) + depth_r;
        }
        float kv[DPT], vv[DPT];
        if (kv_unit) {
            const device T* kp = kc_g + slot * kc_s2 + lane * DPT;
            const device T* vp = vc_g + slot * vc_s2 + lane * DPT;
            for (int d = 0; d < DPT; ++d) {
                kv[d] = static_cast<float>(kp[d]);
                vv[d] = static_cast<float>(vp[d]);
            }
        } else {
            const device T* kp = kc_g + slot * kc_s2;
            const device T* vp = vc_g + slot * vc_s2;
            for (int d = 0; d < DPT; ++d) {
                const int dim = lane * DPT + d;
                kv[d] = static_cast<float>(kp[dim * kc_strides[3]]);
                vv[d] = static_cast<float>(vp[dim * vc_strides[3]]);
            }
        }
        for (int h3 = 0; h3 < GROUP; ++h3) {
            float bias = 0.0f;
            if (dist < EXTENT) {
                bias = static_cast<float>(prof_r[h3 * prof_s2 + dist * prof_s3]);
            }
            const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
            tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
        }
    }

    if (split == n_splits - 1) {
        uint rem_mask = mask_r;
        while (rem_mask != 0u) {
            const int j = int(metal::ctz(rem_mask));
            rem_mask &= (rem_mask - 1u);
            if (j >= rows) break;
            const int dist = depth_r - depths[j];
            if (WINDOW && (dist < 0 || dist >= win)) continue;
            float kv[DPT], vv[DPT];
            for (int d = 0; d < DPT; ++d) {
                const int dim = lane * DPT + d;
                kv[d] = static_cast<float>(kr[g * kr_strides[1] + j * kr_strides[2] + dim * kr_strides[3]]);
                vv[d] = static_cast<float>(vr[g * vr_strides[1] + j * vr_strides[2] + dim * vr_strides[3]]);
            }
            for (int h3 = 0; h3 < GROUP; ++h3) {
                float bias = 0.0f;
                if (dist >= 0 && dist < EXTENT) {
                    bias = static_cast<float>(prof_r[h3 * prof_s2 + dist * prof_s3]);
                }
                const float logit = tree_qk_dot<DPT>(qs[h3], kv, bias);
                tree_softmax_take<DPT>(m_run[h3], l_run[h3], acc[h3], logit, vv);
            }
        }
    }

    for (int h3 = 0; h3 < GROUP; ++h3) {
        const size_t idx = (size_t(r) * size_t(QH) + size_t(h0 + h3)) * size_t(n_splits) + size_t(split);
        for (int d = 0; d < DPT; ++d) {
            po[idx * size_t(HD) + size_t(lane * DPT + d)] = acc[h3][d];
        }
        if (lane == 0) {
            pm[idx] = m_run[h3];
            pl[idx] = l_run[h3];
        }
    }
"""

_TREE_REL_ATTEND_SPLIT_MERGE_SOURCE = r"""
    // Merge n_splits global tree attention partials + fold sink + exact inline sigmoid(gate).
    // Grid: x = HD * QH, y = W; Threadgroup = (HD, 1, 1).
    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= HD) return;

    const int n_splits = int(params[4]);
    const size_t base = (size_t(r) * size_t(QH) + size_t(h)) * size_t(n_splits);
    const float sink_logit = static_cast<float>(sink[r * sink_strides[1] + h * sink_strides[2]]);

    float big = sink_logit;
    for (int s = 0; s < n_splits; ++s) {
        big = metal::max(big, pm[base + size_t(s)]);
    }
    float denom = metal::exp(sink_logit - big);
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = pm[base + size_t(s)];
        const float w = (ms == -INFINITY) ? 0.0f : metal::exp(ms - big);
        denom = metal::fma(pl[base + size_t(s)], w, denom);
        acc = metal::fma(po[(base + size_t(s)) * size_t(HD) + size_t(d)], w, acc);
    }
    const float raw_o = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t at = (size_t(r) * size_t(QH) + size_t(h)) * size_t(HD) + size_t(d);
    if (HAS_GATE) {
        const float hv = static_cast<float>(static_cast<T>(raw_o));
        const float gx = static_cast<float>(gate[r * gate_strides[1] + (h * HD + d) * gate_strides[2]]);
        out[at] = static_cast<T>(hv * tree_precise_sigmoid(gx));
    } else {
        out[at] = static_cast<T>(raw_o);
    }
"""


@lru_cache(maxsize=1)
def _tree_rel_attend_single_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_rel_attend",
        input_names=["q", "kc", "vc", "kr", "vr", "prof", "sink", "gate", "anc_masks", "depths", "params"],
        output_names=["out"],
        header=_TREE_REL_ATTEND_HEADER,
        source=_TREE_REL_ATTEND_SINGLE_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _tree_rel_attend_split_partials_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_rel_attend_split_partials",
        input_names=["q", "kc", "vc", "kr", "vr", "prof", "anc_masks", "depths", "params"],
        output_names=["po", "pm", "pl"],
        header=_TREE_REL_ATTEND_HEADER,
        source=_TREE_REL_ATTEND_SPLIT_PARTIALS_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _tree_rel_attend_split_merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_rel_attend_split_merge",
        input_names=["po", "pm", "pl", "sink", "gate", "params"],
        output_names=["out"],
        header=_TREE_REL_ATTEND_HEADER,
        source=_TREE_REL_ATTEND_SPLIT_MERGE_SOURCE,
        ensure_row_contiguous=False,
    )


def tree_rel_attend_fast(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    profiles: mx.array,
    sink: mx.array,
    tree: DraftTree,
    *,
    ctx_len: int,
    valid_count: int,
    newest: int,
    window: int,
    gate_logits: mx.array | None = None,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    params_mx: mx.array | None = None,
    n_splits_override: int | None = None,
    use_metal: bool = True,
    split_threshold: int = _SPLIT_K_FROM,
) -> mx.array:
    """Mask-free compiled Metal relative tree attention over committed KV + tree KV.

    Args:
        q: ``(1, W, QH, HD)``
        kc, vc: committed KV cache in-place ``(1, KH, CAP, HD)`` (sliding ring or global bank)
        kr, vr: tree KV rows ``(1, KH, W, HD)``
        profiles: ``(1, W, QH, EXTENT)``
        sink: ``(1, W, QH)``
        gate_logits: optional ``(1, W, QH * HD)`` for inline ``sigmoid(gate)`` fusion.
        params_mx: optional prebuilt ``uint32[5]`` ``[ctx_len, valid_count, newest, window, n_splits]``
            input array so traced native replay graphs bake zero host scalars.
        n_splits_override: optional fixed split-K count (``1`` forces single-dispatch row-shared;
            ``> 1`` forces split-K row-shared with fixed grid for either sliding or global).
    Returns:
        ``(1, W, QH * HD)`` in ``q.dtype``.
    """
    rows = int(q.shape[1])
    qh, hd = int(q.shape[2]), int(q.shape[3])
    kh = int(kr.shape[1])
    extent = int(profiles.shape[3])
    dtype = q.dtype
    group = qh // kh if kh > 0 else 0
    has_gate = gate_logits is not None
    is_window = int(window) > 0

    if (
        _gpu_ready(use_metal)
        and int(q.shape[0]) == 1
        and dtype in _METAL_DTYPES
        and kh > 0
        and qh == kh * group
        and 1 <= group <= 8
        and hd % 32 == 0
        and 32 <= hd <= 256
        and 1 <= rows <= MAX_PANEL
    ):
        masks_a = (
            mx.array(tree.ancestor_masks, dtype=mx.uint32)
            if anc_masks_mx is None
            else anc_masks_mx
        )
        depths_a = (
            mx.array(tree.depths, dtype=mx.int32)
            if depths_mx is None
            else depths_mx
        )
        gate_in = q.reshape(1, rows, qh * hd) if gate_logits is None else gate_logits
        scale_bits = _f32_bits(hd ** -0.5)
        rg, ng = _row_group_layout(rows)

        if n_splits_override is not None:
            n_splits = max(1, int(n_splits_override))
        elif is_window:
            n_splits = _window_n_splits(valid_count, split_threshold=split_threshold)
        else:
            n_splits = _global_n_splits(ctx_len, split_threshold=split_threshold)
        use_split = n_splits > 1

        if use_split:
            params = (
                params_mx
                if params_mx is not None
                else mx.array(
                    [int(ctx_len), int(valid_count), int(newest), int(window), n_splits],
                    dtype=mx.uint32,
                )
            )
            chains = rows * qh * n_splits
            try:
                po, pm, pl = _tree_rel_attend_split_partials_kernel()(
                    inputs=[q, kc, vc, kr, vr, profiles, masks_a, depths_a, params],
                    template=[
                        ("T", dtype),
                        ("QH", qh),
                        ("GROUP", group),
                        ("HD", hd),
                        ("EXTENT", extent),
                        ("WINDOW", is_window),
                        ("RG", rg),
                        ("NG", ng),
                        ("SCALE", scale_bits),
                    ],
                    grid=(n_splits * ng * (32 * rg), kh, 1),
                    threadgroup=(32 * rg, 1, 1),
                    output_shapes=[(chains * hd,), (chains,), (chains,)],
                    output_dtypes=[mx.float32, mx.float32, mx.float32],
                )
                (out,) = _tree_rel_attend_split_merge_kernel()(
                    inputs=[po, pm, pl, sink, gate_in, params],
                    template=[
                        ("T", dtype),
                        ("QH", qh),
                        ("HD", hd),
                        ("HAS_GATE", has_gate),
                    ],
                    grid=(hd * qh, rows, 1),
                    threadgroup=(hd, 1, 1),
                    output_shapes=[(1, rows, qh * hd)],
                    output_dtypes=[dtype],
                )
                return out
            except launch_limits.GroupRefused:
                pass
        else:
            params = (
                params_mx
                if params_mx is not None
                else mx.array(
                    [int(ctx_len), int(valid_count), int(newest), int(window), 1], dtype=mx.uint32
                )
            )
            try:
                (out,) = _tree_rel_attend_single_kernel()(
                    inputs=[q, kc, vc, kr, vr, profiles, sink, gate_in, masks_a, depths_a, params],
                    template=[
                        ("T", dtype),
                        ("QH", qh),
                        ("GROUP", group),
                        ("HD", hd),
                        ("EXTENT", extent),
                        ("WINDOW", is_window),
                        ("HAS_GATE", has_gate),
                        ("RG", rg),
                        ("SCALE", scale_bits),
                    ],
                    grid=(ng * (32 * rg), kh, 1),
                    threadgroup=(32 * rg, 1, 1),
                    output_shapes=[(1, rows, qh * hd)],
                    output_dtypes=[dtype],
                )
                return out
            except launch_limits.GroupRefused:
                pass

    # Exact reference fallback (CPU or refused GPU pipeline):
    # Reconstruct chronological committed KV view -> tree_relative_bias -> SDPA -> optional gate.
    if is_window:
        cnt = min(int(valid_count), int(window) - 1) if int(window) > 1 else 0
        cap = int(kc.shape[2])
        if cnt > 0:
            slots = (mx.arange(cnt, dtype=mx.int32) + (int(newest) + 1 - cnt)) % cap
            k_pre = mx.take(kc, slots, axis=2)
            v_pre = mx.take(vc, slots, axis=2)
        else:
            k_pre = mx.zeros((1, kh, 0, hd), dtype=dtype)
            v_pre = mx.zeros((1, kh, 0, hd), dtype=dtype)
    else:
        cnt = int(valid_count)
        k_pre = kc[:, :, :cnt, :] if cnt > 0 else mx.zeros((1, kh, 0, hd), dtype=dtype)
        v_pre = vc[:, :, :cnt, :] if cnt > 0 else mx.zeros((1, kh, 0, hd), dtype=dtype)

    zero_kv = mx.zeros((1, kh, 1, hd), dtype=dtype)
    all_k = mx.concatenate([k_pre, kr, zero_kv], axis=2)
    all_v = mx.concatenate([v_pre, vr, zero_kv], axis=2)
    bias = tree_relative_bias(profiles, sink, cnt, tree, int(window))
    h = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3), all_k, all_v, scale=hd ** -0.5, mask=bias
    )
    flat = h.transpose(0, 2, 1, 3).reshape(1, rows, qh * hd)
    if gate_logits is None:
        return flat
    gate = fast_step.exact_sigmoid(gate_logits.astype(mx.float32))
    return (flat.astype(mx.float32) * gate).astype(dtype)


# ---------------------------------------------------------------------------
# 4. Compiled Metal Tree MoE Combine + Tree Short Conv + Residual
# ---------------------------------------------------------------------------

_TREE_MOE_COMBINE_CONV_SOURCE = r"""
    // One thread per hidden column c in 0..HIDDEN-1.
    // Combines TOP_K expert down-projections per tree row, then runs tree-aware 4-tap
    // static mlp_sconv along hist_idx[W, 4] and adds residual partial in one dispatch.
    const uint c = thread_position_in_grid.x;
    if (c >= uint(HIDDEN)) return;
    const uint W = uint(partial_shape[0]);

    float xrow[MAX_W];
    for (uint r = 0; r < W; ++r) {
        float acc = 0.0f;
        for (uint k = 0; k < uint(TOP_K); ++k) {
            const uint p = r * uint(TOP_K) + k;
            const float v = raw[size_t(p) * size_t(HIDDEN) + size_t(c)];
            T q;
            if (FP4) {
                const float scale = mid_outer[p] * expert_outer[experts[p]];
                q = static_cast<T>(v * scale);
            } else {
                q = static_cast<T>(v);
            }
            const float w = static_cast<float>(q) * prob[p];
            const float u = w + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = static_cast<float>(routed);
        xrow[r] = x3;
        taps[size_t(r) * size_t(HIDDEN) + size_t(c)] = x3;
    }

    float tprev[3];
    for (uint t = 0; t < 3u; ++t) {
        tprev[t] = tail[t * tail_strides[0] + c * tail_strides[1]];
    }
    float cw[4];
    for (uint j = 0; j < 4u; ++j) {
        cw[j] = conv_w[j * conv_w_strides[0] + c * conv_w_strides[1]];
    }
    const float divisor = as_type<float>(uint(DIVISOR));

    for (uint r = 0; r < W; ++r) {
        float cacc = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            const uint lag = 3u - j;
            const int idx = hist_idx[r * hist_idx_strides[0] + lag * hist_idx_strides[1]];
            const float h_val = (idx < 3) ? tprev[idx] : xrow[idx - 3];
            if (CONV_FORM == 0) {
                cacc += h_val * cw[j];
            } else {
                cacc = metal::fma(h_val, cw[j], cacc);
            }
        }
        const float value = (xrow[r] + cacc) / divisor;
        const T conv = static_cast<T>(value);
        const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + static_cast<float>(conv);
        out[size_t(r) * size_t(HIDDEN) + size_t(c)] = static_cast<T>(sum);
    }
"""


@lru_cache(maxsize=1)
def _tree_moe_combine_conv_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_moe_combine_conv",
        input_names=[
            "raw", "mid_outer", "experts", "prob", "expert_outer",
            "conv_w", "tail", "partial", "hist_idx",
        ],
        output_names=["out", "taps"],
        source=_TREE_MOE_COMBINE_CONV_SOURCE,
        ensure_row_contiguous=False,
    )


def tree_moe_combine_conv_fast(
    raw: mx.array,
    mid_outer: mx.array | None,
    experts: mx.array,
    prob: mx.array,
    expert_outer: mx.array | None,
    conv_w: mx.array,
    tail: mx.array,
    partial: mx.array,
    hist_idx: mx.array,
    *,
    dtype: mx.Dtype,
    fp4: bool,
    top_k: int = 8,
    conv_form: int = 0,
) -> tuple[mx.array, mx.array]:
    """Single-dispatch Metal 8-way MoE combine + tree-aware mlp_sconv + residual."""
    rows = int(partial.shape[1])
    hidden = int(partial.shape[2])
    dummy_f32 = prob
    out, taps = _tree_moe_combine_conv_kernel()(
        inputs=[
            raw.reshape(rows * top_k, hidden),
            dummy_f32 if mid_outer is None else mid_outer.reshape(-1),
            experts.reshape(-1),
            prob.reshape(-1),
            dummy_f32 if expert_outer is None else expert_outer.reshape(-1),
            conv_w,
            tail.reshape(3, hidden),
            partial.reshape(rows, hidden),
            hist_idx if hist_idx.dtype == mx.int32 else hist_idx.astype(mx.int32),
        ],
        template=[
            ("T", dtype),
            ("MAX_W", MAX_PANEL),
            ("HIDDEN", hidden),
            ("TOP_K", top_k),
            ("FP4", bool(fp4)),
            ("CONV_FORM", int(conv_form)),
            ("DIVISOR", _divisor_bits(4, False)),
        ],
        grid=(hidden, 1, 1),
        threadgroup=(min(64, max(1, hidden)), 1, 1),
        output_shapes=[(rows, hidden), (rows, hidden)],
        output_dtypes=[dtype, mx.float32],
    )
    return out.reshape(1, rows, hidden), taps.reshape(1, rows, hidden)


# ---------------------------------------------------------------------------
# 5. Compiled Metal Tree KV Gather + 4-Slot Conv Tail Compaction
# ---------------------------------------------------------------------------

_TREE_COMPACT_KV_CONV_SOURCE = r"""
    // Single-dispatch gather of winning path_rows for K/V and all 4 float32 conv tails.
    // dims = [W_TREE, KEPT].
    const uint gid = thread_position_in_grid.x;
    const uint w_tree = dims[0];
    const uint kept = dims[1];
    const uint n_kv = uint(KH) * kept * uint(HD);
    const uint n0 = uint(KEEP) * uint(W0);
    const uint n1 = uint(KEEP) * uint(W1);
    const uint n2 = uint(KEEP) * uint(W2);
    const uint n3 = uint(KEEP) * uint(W3);

    if (gid < n_kv) {
        const uint d = gid % uint(HD);
        const uint i = (gid / uint(HD)) % kept;
        const uint h = gid / (uint(HD) * kept);
        const uint src_r = uint(path_rows[i]);
        sel_k[gid] = k_rows[(size_t(h) * size_t(w_tree) + size_t(src_r)) * size_t(HD) + size_t(d)];
        return;
    }
    uint off = gid - n_kv;
    if (off < n_kv) {
        const uint d = off % uint(HD);
        const uint i = (off / uint(HD)) % kept;
        const uint h = off / (uint(HD) * kept);
        const uint src_r = uint(path_rows[i]);
        sel_v[off] = v_rows[(size_t(h) * size_t(w_tree) + size_t(src_r)) * size_t(HD) + size_t(d)];
        return;
    }
    off -= n_kv;
    if (off < n0) {
        const uint r = off / uint(W0);
        const uint c = off % uint(W0);
        const uint seq = kept + r;
        o0[off] = (seq < uint(KEEP))
            ? t0[size_t(seq) * size_t(W0) + size_t(c)]
            : p0[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W0) + size_t(c)];
        return;
    }
    off -= n0;
    if (off < n1) {
        const uint r = off / uint(W1);
        const uint c = off % uint(W1);
        const uint seq = kept + r;
        o1[off] = (seq < uint(KEEP))
            ? t1[size_t(seq) * size_t(W1) + size_t(c)]
            : p1[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W1) + size_t(c)];
        return;
    }
    off -= n1;
    if (off < n2) {
        const uint r = off / uint(W2);
        const uint c = off % uint(W2);
        const uint seq = kept + r;
        o2[off] = (seq < uint(KEEP))
            ? t2[size_t(seq) * size_t(W2) + size_t(c)]
            : p2[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W2) + size_t(c)];
        return;
    }
    off -= n2;
    if (off < n3) {
        const uint r = off / uint(W3);
        const uint c = off % uint(W3);
        const uint seq = kept + r;
        o3[off] = (seq < uint(KEEP))
            ? t3[size_t(seq) * size_t(W3) + size_t(c)]
            : p3[size_t(uint(path_rows[seq - uint(KEEP)])) * size_t(W3) + size_t(c)];
    }
"""


@lru_cache(maxsize=1)
def _tree_compact_kv_conv_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_tree_compact_kv_conv",
        input_names=[
            "k_rows", "v_rows",
            "t0", "t1", "t2", "t3",
            "p0", "p1", "p2", "p3",
            "path_rows", "dims",
        ],
        output_names=["sel_k", "sel_v", "o0", "o1", "o2", "o3"],
        source=_TREE_COMPACT_KV_CONV_SOURCE,
    )


def compact_tree_kv_conv_fast(
    k_rows: mx.array,
    v_rows: mx.array,
    tails: Sequence[mx.array],
    taps: Sequence[mx.array],
    path_rows: Sequence[int] | mx.array,
    *,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
    """Gather winning ``path_rows`` of K/V and build all 4 new conv tails in one Metal dispatch."""
    kh, w_tree, hd = int(k_rows.shape[1]), int(k_rows.shape[2]), int(k_rows.shape[3])
    if isinstance(path_rows, mx.array):
        path_a = mx.contiguous(path_rows.astype(mx.int32).reshape(-1))
        kept = int(path_a.shape[0])
    else:
        rows_list = [int(r) for r in path_rows]
        kept = len(rows_list)
        path_a = mx.array(rows_list, dtype=mx.int32)
    keep = int(tails[0].shape[1])
    widths = [int(t.shape[2]) for t in tails]
    dtype = k_rows.dtype

    if (
        _gpu_ready(use_metal)
        and len(tails) == 4
        and len(taps) == 4
        and dtype in _METAL_DTYPES
        and all(t.dtype == mx.float32 and int(t.shape[1]) == keep for t in tails)
        and all(p.dtype == mx.float32 and int(p.shape[1]) == w_tree for p in taps)
    ):
        total = 2 * kh * kept * hd + keep * sum(widths)
        dims = mx.array([w_tree, kept], dtype=mx.uint32)
        try:
            sel_k, sel_v, o0, o1, o2, o3 = _tree_compact_kv_conv_kernel()(
                inputs=[
                    mx.contiguous(k_rows),
                    mx.contiguous(v_rows),
                    mx.contiguous(tails[0]),
                    mx.contiguous(tails[1]),
                    mx.contiguous(tails[2]),
                    mx.contiguous(tails[3]),
                    mx.contiguous(taps[0]),
                    mx.contiguous(taps[1]),
                    mx.contiguous(taps[2]),
                    mx.contiguous(taps[3]),
                    path_a,
                    dims,
                ],
                template=[
                    ("T", dtype),
                    ("KH", kh),
                    ("HD", hd),
                    ("KEEP", keep),
                    ("W0", widths[0]),
                    ("W1", widths[1]),
                    ("W2", widths[2]),
                    ("W3", widths[3]),
                ],
                grid=(total, 1, 1),
                threadgroup=(min(256, max(1, total)), 1, 1),
                output_shapes=[
                    (1, kh, kept, hd),
                    (1, kh, kept, hd),
                    (1, keep, widths[0]),
                    (1, keep, widths[1]),
                    (1, keep, widths[2]),
                    (1, keep, widths[3]),
                ],
                output_dtypes=[dtype, dtype, mx.float32, mx.float32, mx.float32, mx.float32],
            )
            return sel_k, sel_v, (o0, o1, o2, o3)
        except launch_limits.GroupRefused:
            pass

    sel_k = mx.contiguous(k_rows[:, :, path_a, :])
    sel_v = mx.contiguous(v_rows[:, :, path_a, :])
    new_tails: list[mx.array] = []
    for tail, tap in zip(tails, taps):
        if kept >= keep:
            tail_idx = path_a[kept - keep : kept]
            new_tails.append(mx.contiguous(tap[:, tail_idx, :]))
        else:
            new_tails.append(mx.contiguous(mx.concatenate([tail[:, kept:, :], tap[:, path_a, :]], axis=1)))
    return sel_k, sel_v, (new_tails[0], new_tails[1], new_tails[2], new_tails[3])


@dataclass
class TreeVisitDelta:
    """Read-only per-visit tree verify outputs committed along winning ``path_rows``."""

    keys: mx.array  # (1, KH, W, HD)
    values: mx.array  # (1, KH, W, HD)
    taps: tuple[mx.array, mx.array, mx.array, mx.array]  # 4 x (1, W, C_s) float32

    def arrays(self) -> list[mx.array]:
        return [self.keys, self.values, *self.taps]


def _flatten_outputs(
    logits: mx.array,
    captures: Sequence[mx.array],
    deltas: Sequence[TreeVisitDelta],
) -> list[mx.array]:
    out: list[mx.array] = [logits, *captures]
    for delta in deltas:
        out.extend(delta.arrays())
    return out


def _unflatten_outputs(
    outputs: Sequence[mx.array],
    n_captures: int,
) -> tuple[mx.array, list[mx.array], list[TreeVisitDelta]]:
    logits = outputs[0]
    captures = list(outputs[1 : 1 + n_captures])
    deltas: list[TreeVisitDelta] = []
    rest = outputs[1 + n_captures :]
    for start in range(0, len(rest), 6):
        k, v, kt, vt, at, mt = rest[start : start + 6]
        deltas.append(TreeVisitDelta(k, v, (kt, vt, at, mt)))
    return logits, captures, deltas


def compact_tree_kv_conv_into_state(
    state: DecodeState,
    deltas: Sequence[TreeVisitDelta],
    path_rows: Sequence[int],
    *,
    use_metal: bool = True,
) -> None:
    """In-place commit of winning ``path_rows`` into ``DecodeState`` KV rings/banks & conv tails.

    Zero full-cache reallocation or temporal-order ring copy on every round!
    """
    rows = [int(r) for r in path_rows]
    kept = len(rows)
    if kept <= 0 or kept > MAX_PANEL:
        raise ValueError(f"Invalid tree commit path length {kept} (expected 1..{MAX_PANEL})")

    end = state.length + kept
    path_mx = mx.array(rows, dtype=mx.int32)
    is_contiguous_prefix = rows == list(range(kept))
    write = _row_writer(deltas[0].keys) if (use_metal and deltas) else None
    offsets: dict[Any, mx.array] = {}

    for visit, delta in enumerate(deltas):
        kv, conv = state.cache[2 * visit], state.cache[2 * visit + 1]
        tails = [conv[slot] for slot in range(4)]

        if is_contiguous_prefix and not _gpu_ready(use_metal):
            sel_k = delta.keys[:, :, :kept, :]
            sel_v = delta.values[:, :, :kept, :]
            new_tails = []
            for tail, tap in zip(tails, delta.taps):
                if kept >= state.keep:
                    new_tails.append(mx.contiguous(tap[:, kept - state.keep : kept, :]))
                else:
                    new_tails.append(mx.contiguous(mx.concatenate([tail[:, kept:, :], tap[:, :kept, :]], axis=1)))
            o_tails = tuple(new_tails)
        else:
            sel_k, sel_v, o_tails = compact_tree_kv_conv_fast(
                delta.keys, delta.values, tails, delta.taps, path_mx, use_metal=use_metal
            )

        if write is not None and (kv.keys.dtype != sel_k.dtype or kv.keys.ndim != 4):
            write = None

        if state.local[visit]:
            first = kv._idx % state.window
            head = min(kept, state.window - first)
            if write is not None:
                at = offsets.get(first)
                if at is None:
                    at = offsets[first] = mx.array(first, mx.int32)
                kv.keys = write(kv.keys, sel_k[:, :, :head, :], at)
                kv.values = write(kv.values, sel_v[:, :, :head, :], at)
                if head < kept:
                    zero = offsets.get(0)
                    if zero is None:
                        zero = offsets[0] = mx.array(0, mx.int32)
                    kv.keys = write(kv.keys, sel_k[:, :, head:, :], zero)
                    kv.values = write(kv.values, sel_v[:, :, head:, :], zero)
            else:
                kv.keys[:, :, first : first + head, :] = sel_k[:, :, :head, :]
                kv.values[:, :, first : first + head, :] = sel_v[:, :, :head, :]
                if head < kept:
                    kv.keys[:, :, : kept - head, :] = sel_k[:, :, head:, :]
                    kv.values[:, :, : kept - head, :] = sel_v[:, :, head:, :]
            kv._idx = (kv._idx + kept - 1) % state.window + 1
        else:
            if end > int(kv.keys.shape[2]):
                state._grow(kv, end)
            if write is not None:
                at = offsets.get(("bank", state.length))
                if at is None:
                    at = offsets[("bank", state.length)] = mx.array(state.length, mx.int32)
                kv.keys = write(kv.keys, sel_k, at)
                kv.values = write(kv.values, sel_v, at)
            else:
                kv.keys[:, :, state.length : end, :] = sel_k
                kv.values[:, :, state.length : end, :] = sel_v
        kv.offset = end
        for slot in range(4):
            conv[slot] = o_tails[slot]

    state.length = end
    state.pos = mx.array(end, mx.uint32)


# ---------------------------------------------------------------------------
# 6. FastTreeVerifier: Full 48-Visit Compiled Metal Target Tree Verifier
# ---------------------------------------------------------------------------


def _project_qkv_joined(
    layer: Any,
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Project (q, gate, r, sink, k, v) using 64-row NAX-aligned joined weights when present."""
    joined_all = getattr(layer, "_joined_all", None)
    joined_affine_all = getattr(layer, "_joined_affine_all", None)
    joined_qgrs = getattr(layer, "_joined_qgrs", None)
    joined_affine_qgr = getattr(layer, "_joined_affine_qgr", None)
    splits = getattr(layer, "_joined_splits", None)

    if q_in is k_in and k_in is v_in:
        if joined_all is not None and splits is not None:
            nq, ngate, nr, nsink, pad, nk, nv = splits
            proj = q_in @ joined_all.T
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
        if joined_affine_all is not None and splits is not None:
            nq, ngate, nr, _nsink, _pad, nk, nv = splits
            proj = joined_affine_all.product(q_in)
            sink = ref.stock_linear(q_in, layer.sink)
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
            ref.stock_linear(q_in, layer.q),
            ref.stock_linear(q_in, layer.gate),
            ref.stock_linear(q_in, layer.r),
            ref.stock_linear(q_in, layer.sink),
            ref.stock_linear(k_in, layer.k),
            ref.stock_linear(v_in, layer.v),
        )

    if joined_qgrs is not None and splits is not None:
        nq, ngate, nr, nsink, _pad, _nk, _nv = splits
        proj = q_in @ joined_qgrs.T
        o1 = nq
        o2 = o1 + ngate
        o3 = o2 + nr
        q_lin, gate_lin, r_lin, sink = (
            proj[..., :o1],
            proj[..., o1:o2],
            proj[..., o2:o3],
            proj[..., o3 : o3 + nsink],
        )
    elif joined_affine_qgr is not None and splits is not None:
        nq, ngate, nr, _nsink, _pad, _nk, _nv = splits
        proj = joined_affine_qgr.product(q_in)
        sink = ref.stock_linear(q_in, layer.sink)
        o1 = nq
        o2 = o1 + ngate
        q_lin, gate_lin, r_lin = proj[..., :o1], proj[..., o1:o2], proj[..., o2 : o2 + nr]
    else:
        q_lin = ref.stock_linear(q_in, layer.q)
        gate_lin = ref.stock_linear(q_in, layer.gate)
        r_lin = ref.stock_linear(q_in, layer.r)
        sink = ref.stock_linear(q_in, layer.sink)

    k_lin = ref.stock_linear(k_in, layer.k)
    v_lin = ref.stock_linear(v_in, layer.v)
    return q_lin, gate_lin, r_lin, sink, k_lin, v_lin


def _can_use_fast_read_stage_a(
    layer: Any,
    closed: list[mx.array],
    dtype: mx.Dtype,
    message: Any,
    use_metal: bool,
) -> bool:
    if not _gpu_ready(use_metal) or dtype not in fast_attn_input.STREAM_TYPES:
        return False
    if layer.attn_query is None or len(closed) > 4:
        return False
    if not layer.cfg.get("attn_res_normalize_values", True):
        return False
    if any(w.dtype != dtype for w in layer.qkv_norm):
        return False
    if message is not None:
        for c in layer.controllers[:3]:
            if isinstance(c.down, AffineWeight) or c.down.dtype != dtype:
                return False
    return True


def _stage_a_normed_inputs(
    layer: Any,
    x: mx.array,
    closed: list[mx.array],
    message: Any,
    *,
    use_metal: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    """Depth read + optional cross-pass controllers + Q/K/V input norms."""
    rows, width = int(x.shape[1]), int(x.shape[2])
    dtype = x.dtype

    if _can_use_fast_read_stage_a(layer, closed, dtype, message, use_metal):
        try:
            x2 = x.reshape(rows, width)
            closed2 = [c.reshape(rows, width) for c in closed]
            if layer.sliding and message is None:
                (normed,) = fast_read.read(
                    x2, closed2, layer.attn_query, layer.eps,
                    mode=0, gains=[layer.qkv_norm[0]], f32_stand_in=layer.mlp_query,
                )
                n3 = normed.reshape(1, rows, width)
                return n3, n3, n3

            exact = None
            if not layer.sliding:
                keys = fast_read.depth_keys(x2, closed2, layer.attn_query, layer.eps)
                exact = fast_read.depth_read(layer.attn_query, keys).reshape(rows, 3, width)
                if message is None:
                    normed = fast_attn_input.norm_sources(exact, None, list(layer.qkv_norm), layer.eps)
                    return (
                        normed[:, 0, :].reshape(1, rows, width),
                        normed[:, 1, :].reshape(1, rows, width),
                        normed[:, 2, :].reshape(1, rows, width),
                    )

            msg_rows = fast_read.message_rows_of(message)
            ctrls = layer.controllers[:3]
            state_c, xs_c, ms_c = fast_read.read(
                x2, closed2, layer.attn_query, layer.eps,
                mode=2, messages=msg_rows, read_in=exact,
                downs=[c.down for c in ctrls], msg_base=0, controllers=3,
            )
            h_c, parts_c = fast_read.mix(
                state_c, xs_c, ms_c,
                [c.forget for c in ctrls], [c.gain for c in ctrls], parts=True,
            )
            gains = [layer.qkv_norm[0]] * 3 if layer.sliding else list(layer.qkv_norm)
            normed = fast_attn_input.norm_sources(h_c, parts_c, gains, layer.eps)
            return (
                normed[:, 0, :].reshape(1, rows, width),
                normed[:, 1, :].reshape(1, rows, width),
                normed[:, 2, :].reshape(1, rows, width),
            )
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    # Reference fallback for CPU / non-16-bit / refused pipeline.
    if layer.attn_query is not None:
        read = ref.read_blocks(
            closed, x, layer.attn_query, layer.eps, layer.cfg["attn_res_normalize_values"]
        )
    else:
        read = x[..., None, :]
    if layer.sliding and message is None:
        n3 = ref.norm(read[..., 0, :], layer.qkv_norm[0], layer.eps).astype(dtype)
        return n3, n3, n3
    sources = [read[..., 0 if layer.sliding else i, :] for i in range(3)]
    if message is not None:
        sources = [layer.controllers[i](h, message.read[..., i, :], layer.eps) for i, h in enumerate(sources)]
    q_in, k_in, v_in = [
        ref.norm(h, layer.qkv_norm[0 if layer.sliding else i], layer.eps).astype(dtype)
        for i, h in enumerate(sources)
    ]
    return q_in, k_in, v_in


def _stage_d_expert_input(
    layer: Any,
    partial: mx.array,
    closed: list[mx.array],
    message: Any,
    dtype: mx.Dtype,
    *,
    use_metal: bool,
) -> mx.array:
    """MLP depth read + optional MLP controller (reuses fast.read / fast.read_lean on GPU)."""
    if (
        _gpu_ready(use_metal)
        and fast_step.expert_input_reason(layer, message is not None, dtype) is None
        and layer.cfg.get("attn_res_normalize_values", True)
    ):
        try:
            msg_rows = None if message is None else fast_read.message_rows_of(message)
            return fast_read.mlp_source(layer, partial, closed, rows=msg_rows)
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    source = ref.read_blocks(
        closed, partial, layer.mlp_query, layer.eps, layer.cfg["attn_res_normalize_values"]
    )[..., 0, :]
    if message is not None:
        source = layer.controllers[3](source, message.read[..., 3, :], layer.eps)
    return source


def _stage_e_tree_experts(
    layer: Any,
    source: mx.array,
    partial: mx.array,
    mlp_tail: mx.array,
    tree: DraftTree,
    hist_idx: mx.array,
    dtype: mx.Dtype,
    *,
    use_metal: bool,
) -> tuple[mx.array, mx.array]:
    """MoE experts + tree-aware mlp_sconv + residual using fast.experts PANEL on GPU."""
    rows = int(source.shape[1])
    block = layer.experts

    if _gpu_ready(use_metal) and fast_experts.unserved(block, rows, dtype) is None:
        try:
            fp4 = block.gate_up.mode == "nvfp4"
            src = source.reshape(rows, fast_experts.HIDDEN)
            rows_form = fast_experts.inputs_rows_at(rows)
            half_values = fp4 and fast_experts.HALF_ACTIVATIONS
            logits, values, *outer = fast_experts._kernel("inputs_rows" if rows_form else "inputs", fp4)(
                inputs=[src, layer.ffn_norm, block.router, fast_experts._consts(float(layer.eps))],
                template=[("W", rows), ("T", dtype)],
                grid=(32 * 256, 1 if rows_form else rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (rows, fast_experts.EXPERTS),
                    (rows, fast_experts.HIDDEN),
                    *([(rows,)] if fp4 else []),
                ],
                output_dtypes=[mx.float32, mx.float16 if half_values else mx.float32]
                + ([mx.float32] if fp4 else []),
            )
            raw, mid_outer, experts, prob = fast_experts._panel_products(
                block,
                fp4,
                rows,
                logits,
                values,
                outer[0] if fp4 else None,
                dtype=dtype,
            )
            return tree_moe_combine_conv_fast(
                raw,
                mid_outer,
                experts,
                prob,
                block.down.outer if fp4 else None,
                layer.convs[3].weight,
                mlp_tail,
                partial,
                hist_idx,
                dtype=dtype,
                fp4=fp4,
                top_k=block.count,
                conv_form=0,
            )
        except (launch_limits.GroupRefused, RuntimeError):
            pass

    normed = ref.norm(source, layer.ffn_norm, layer.eps).astype(dtype)
    routed = layer.experts(normed)
    out, taps = tree_short_conv_fast(
        routed,
        mlp_tail,
        layer.convs[3].weight,
        tree,
        hist_idx=hist_idx,
        add=partial,
        out_dtype=dtype,
        write_history=False,
        use_metal=use_metal,
    )
    return out, taps


def _run_verify_body(
    model: Any,
    ids: mx.array,
    hist_idx: mx.array,
    anc_masks_mx: mx.array,
    depths_mx: mx.array,
    params_win: mx.array | None,
    params_glob: mx.array | None,
    state: Any,
    tree: DraftTree,
    cap_ids: tuple[int, ...],
    *,
    ctx_len: int,
    n_splits_win: int | None = None,
    n_splits_glob: int | None = None,
    metal_on: bool,
) -> tuple[mx.array, list[mx.array], list[TreeVisitDelta]]:
    """Pure read-only 48-visit tree verify body (suitable for native ReplaySite recording)."""
    rows = int(ids.shape[0])
    pos_u32 = state.pos
    panel = fast_step.Panel(rows, pos_u32, True if rows > 1 else None)

    x = fast_step.embed(model, ids.reshape(1, rows)) if metal_on else model.embed_tokens(ids.reshape(1, rows))
    dtype = x.dtype

    closed: list[mx.array] = []
    captured: dict[int, mx.array] = {}
    deltas: list[TreeVisitDelta] = []
    stack = entry = entry_blocks = pass_reads = None

    for visit, index in enumerate(model.visit_order):
        if index == model.start:
            if visit == model.start:
                entry, entry_blocks = x, list(closed)
                stack = None
            else:
                prior = [*closed[len(entry_blocks) + 1 :], x]
                stack = (
                    pass_stack(prior, model.eps, model.message_queries)
                    if metal_on
                    else mx.fast.rms_norm(mx.stack(prior, axis=-2).astype(mx.float32), None, model.eps)
                )
                x, closed = entry, list(entry_blocks)
                pass_reads = pass_rows(stack, model.message_queries, rows > 1) if metal_on else None
        if visit in cap_ids:
            captured[visit] = x

        message = None
        if model.start <= index < model.end and stack is not None:
            message = fast_step.Message(stack, model.message_queries[index - model.start], rows > 1)
            if pass_reads is not None:
                attach_message(message, pass_reads[index - model.start])

        layer = model.layers[index]

        # Stage A: Depth read + controllers + input norms + 64-row NAX joined projections.
        q_in, k_in, v_in = _stage_a_normed_inputs(layer, x, closed, message, use_metal=metal_on)
        q_lin, gate_lin, r_lin, sink, k_lin, v_lin = _project_qkv_joined(layer, q_in, k_in, v_in)

        k_change = None if layer.convs[0].dynamic is None else ref.stock_linear(k_in, layer.convs[0].dynamic)
        v_change = None if layer.convs[1].dynamic is None else ref.stock_linear(v_in, layer.convs[1].dynamic)
        k_conv, k_taps = tree_short_conv_fast(
            k_lin,
            state.tail(visit, 0),
            layer.convs[0].weight,
            tree,
            hist_idx=hist_idx,
            dynamic_weight=layer.convs[0].dynamic,
            dynamic_change=k_change,
            drive=k_in,
            write_history=False,
            use_metal=metal_on,
        )
        v_conv, v_taps = tree_short_conv_fast(
            v_lin,
            state.tail(visit, 1),
            layer.convs[1].weight,
            tree,
            hist_idx=hist_idx,
            dynamic_weight=layer.convs[1].dynamic,
            dynamic_change=v_change,
            drive=v_in,
            write_history=False,
            use_metal=metal_on,
        )
        q_h, rel_h, k_rows, v_rows = tree_heads_prep_fast(
            layer, q_lin, r_lin, k_conv, v_conv, depths_mx, pos_u32, use_metal=metal_on
        )

        # Stage B: Mask-free compiled Metal tree relative attention + sink + inline gate.
        profs = (
            fast_attend.profiles(rel_h, layer.rel_basis)
            if metal_on
            else (rel_h @ layer.rel_basis.astype(rel_h.dtype))
        )
        kv = state.cache[2 * visit]
        kc, vc = kv.keys, kv.values
        if layer.sliding:
            valid_cnt = min(ctx_len, state.window)
            newest = (kv._idx - 1) % state.window if valid_cnt > 0 else 0
            win_sz = state.window
            p_mx = params_win
            ns_ov = n_splits_win
        else:
            valid_cnt = ctx_len
            newest = 0
            win_sz = 0
            p_mx = params_glob
            ns_ov = n_splits_glob

        hg = tree_rel_attend_fast(
            q_h,
            kc,
            vc,
            k_rows,
            v_rows,
            profs,
            sink,
            tree,
            ctx_len=ctx_len,
            valid_count=valid_cnt,
            newest=newest,
            window=win_sz,
            gate_logits=gate_lin,
            anc_masks_mx=anc_masks_mx,
            depths_mx=depths_mx,
            params_mx=p_mx,
            n_splits_override=ns_ov,
            use_metal=metal_on,
        )

        # Stage C: Output projection + tree-aware attn_sconv + residual.
        if metal_on and isinstance(layer.out, AffineWeight):
            attn_out = fast_step.packed_linear(hg, layer.out)
        else:
            attn_out = ref.stock_linear(hg, layer.out)
        partial, attn_taps = tree_short_conv_fast(
            attn_out,
            state.tail(visit, 2),
            layer.convs[2].weight,
            tree,
            hist_idx=hist_idx,
            add=None if layer.boundary else x,
            out_dtype=mx.float32,
            write_history=False,
            use_metal=metal_on,
        )
        if layer.boundary:
            closed.append(x)

        # Stage D: MLP depth read + controller.
        source = _stage_d_expert_input(layer, partial, closed, message, dtype, use_metal=metal_on)

        # Stage E: MoE experts (PANEL on GPU) + tree-aware mlp_sconv + residual.
        x, mlp_taps = _stage_e_tree_experts(
            layer, source, partial, state.tail(visit, 3), tree, hist_idx, dtype, use_metal=metal_on
        )
        deltas.append(TreeVisitDelta(k_rows, v_rows, (k_taps, v_taps, attn_taps, mlp_taps)))

    def _ref_final_hidden() -> mx.array:
        last = ref.read_blocks(
            closed, x, model.final_query, model.eps, model.config["attn_res_normalize_values"]
        )[..., 0, :]
        return ref.norm(last, model.final_norm, model.eps).astype(dtype)

    hidden = final_hidden(model, panel, closed, x, _ref_final_hidden) if metal_on else _ref_final_hidden()
    if len(model.visit_order) in cap_ids:
        captured[len(model.visit_order)] = hidden

    logits = fast_step.row_stable_head(model, hidden) if metal_on else model.head(hidden)
    captures = [captured[i] for i in cap_ids]
    return logits, captures, deltas


class FastTreeVerifier:
    """Fast compiled-Metal target tree-verify engine for Inkling 2 Mini.

    Runs all 48 visits over ``tree`` (``W = 1..32``) reading committed KV rings/banks
    and conv tails in place, returning ``(target_logits [W, V], captures, commit_fn)``.
    Supports native ``ReplaySite`` acceleration (``inkling.dflash2_verify``, ``split=0``)
    over fixed width buckets ``(4, 8, 12, 16, 32)``, with ``MTPLX_INKLING_DFLASH2_NATIVE_REPLAY=0``
    rollback to eager ``fast_metal`` and ``MTPLX_INKLING_DFLASH2_FAST_VERIFY=0`` rollback to
    ``bridge.py`` reference.
    """

    def __init__(self, runtime_or_model: Any):
        if hasattr(runtime_or_model, "model"):
            self.rt = runtime_or_model
            self.model = runtime_or_model.model
            self.trunk_entries = int(getattr(runtime_or_model, "trunk_entries", 2 * len(self.model.visit_order)))
        else:
            self.rt = None
            self.model = runtime_or_model
            self.trunk_entries = 2 * len(self.model.visit_order)
        self.native_rounds = 0
        self.mlx_replay_rounds = 0
        self.fast_rounds = 0
        self.reference_rounds = 0
        self.w1_native_rounds = 0
        self.last_route = "uninitialized"
        self.last_decline: str | None = None
        self.replay_buckets: Counter[int] = Counter()

    def decline_reason(self, tree: DraftTree, cache: Sequence[Any]) -> str | None:
        if not fast_tree_verify_enabled():
            return "disabled_by_env"
        if not 1 <= tree.width <= MAX_PANEL:
            return "width"
        if cache is None or len(cache) < self.trunk_entries:
            return "cache"
        for visit, layer_idx in enumerate(self.model.visit_order):
            kv, conv = cache[2 * visit], cache[2 * visit + 1]
            want = WindowCache if self.model.layers[layer_idx].sliding else KVCache
            if type(kv) is not want or not isinstance(conv, ArraysCache):
                return "layout"
            if kv.keys is not None and int(kv.keys.shape[0]) != 1:
                return "batch"
        return None

    def verify_decode_state(
        self,
        tree: DraftTree,
        cache: list[Any],
        *,
        capture_ids: Sequence[int] | None = None,
        use_metal: bool = True,
    ) -> tuple[mx.array, list[mx.array], Callable[[Sequence[int]], None]]:
        """Run all visits over ``DecodeState`` in-place (native ReplaySite / Metal on GPU, exact on CPU)."""
        model = self.model
        cap_ids = tuple(model.capture_ids if capture_ids is None else capture_ids)
        rows = tree.width

        state = DecodeState(model, cache[: self.trunk_entries])
        state.prepare()

        # Width-1 trivial tree: reuse Inkling's native 1-CB replayed step when on GPU!
        if (
            rows == 1
            and _gpu_ready(use_metal)
            and self.rt is not None
            and getattr(self.rt, "fast", None) is not None
            and fast_enabled()
            and self.rt.fast.decline(1, cache) is None
        ):
            ids = mx.array(tree.tokens, dtype=mx.int32)
            logits, captures, deltas = self.rt.fast.step(ids, state)
            self.w1_native_rounds += 1
            self.last_route = "fast_w1_native"
            self.last_decline = None

            def _commit_w1(path_rows: Sequence[int]) -> None:
                if list(path_rows) != [0]:
                    raise ValueError(f"Expected path_rows=[0] for width-1 tree, got {path_rows}")
                state.commit(deltas, 1)

            return logits[0], captures, _commit_w1

        metal_on = _gpu_ready(use_metal)
        conv_size = int(model.config["sconv_kernel_size"])
        ctx_len = int(state.length)

        # Native ReplaySite path (fixed width buckets 8/16/32, split=0, zero host scalars in trace).
        native_decline: str | None = None
        replay = None
        round_state = None
        state_in: Any = None
        if _replay_ready(use_metal) and 2 <= rows <= MAX_PANEL and self.rt is not None:
            if not native_replay_enabled():
                native_decline = "native_disabled_by_env"
            elif engine_runtime.mode() == "0":
                native_decline = "engine_disabled"
            else:
                replay = site(self.rt)
                if replay.declined():
                    native_decline = "engine_unavailable"
                    replay = None
                else:
                    round_state, state_in = engine_site.state_inputs(state)
                    if round_state is None:
                        native_decline = str(state_in)
                        replay.refuse(native_decline)
                        replay = None

        if replay is not None and round_state is not None:
            w_pad = _replay_bucket(rows)
            self.replay_buckets[w_pad] += 1
            ids_pad, hist_idx_pad, anc_masks_pad, depths_pad, padded_tree = _pad_tree_inputs(
                tree, w_pad, conv_size
            )
            valid_cnt_win = min(ctx_len, state.window)
            first_local = next((v for v, loc in enumerate(state.local) if loc), None)
            newest_win = (
                (state.cache[2 * first_local]._idx - 1) % state.window
                if (first_local is not None and valid_cnt_win > 0)
                else 0
            )
            n_splits_win = _window_n_splits(valid_cnt_win)
            n_splits_glob = _global_n_splits(ctx_len)
            params_win = mx.array(
                [ctx_len, valid_cnt_win, newest_win, state.window, n_splits_win], dtype=mx.uint32
            )
            params_glob = mx.array([ctx_len, ctx_len, 0, 0, n_splits_glob], dtype=mx.uint32)

            # state_in is [pos, newest_a, count_a, kv0.k, kv0.v, t0..t3, ...].
            # _run_verify_body passes params_win / params_glob instead of newest_a / count_a;
            # omitting unused scalars keeps every ir.inputs[i].buffer >= 0 (fixing site._dump KeyError(-1)).
            has_sliding = any(state.local)
            has_global = any(not loc for loc in state.local)
            inputs = [ids_pad, hist_idx_pad, anc_masks_pad, depths_pad]
            if has_sliding:
                inputs.append(params_win)
            if has_global:
                inputs.append(params_glob)
                inputs.append(state_in[0])
            inputs.extend(state_in[3:])
            del state_in
            geometry = (w_pad, n_splits_win, n_splits_glob, cap_ids, engine_site.identity(self.rt))
            started = time.perf_counter()
            if not replay.plan(geometry, family=geometry):
                reason = replay.last_decline or "declined"
                del inputs
                logits, captures, deltas = _run_verify_body(
                    model,
                    ids_pad,
                    hist_idx_pad,
                    anc_masks_pad,
                    depths_pad,
                    params_win,
                    params_glob,
                    round_state,
                    padded_tree,
                    cap_ids,
                    ctx_len=ctx_len,
                    n_splits_win=n_splits_win,
                    n_splits_glob=n_splits_glob,
                    metal_on=metal_on,
                )
                self.mlx_replay_rounds += 1
                self.last_route = f"fast_replay_mlx:{reason}"
                self.last_decline = reason
            else:
                ticket = replay.begin(geometry, inputs, planned=True, started=started)
                del inputs
                if ticket.native:
                    outputs = ticket.outputs
                    ticket.finish(outputs)
                    logits, captures, deltas = _unflatten_outputs(outputs, len(cap_ids))
                    self.native_rounds += 1
                    self.last_route = f"fast_native_w{w_pad}"
                    self.last_decline = None
                else:
                    logits, captures, deltas = _run_verify_body(
                        model,
                        ids_pad,
                        hist_idx_pad,
                        anc_masks_pad,
                        depths_pad,
                        params_win,
                        params_glob,
                        round_state,
                        padded_tree,
                        cap_ids,
                        ctx_len=ctx_len,
                        n_splits_win=n_splits_win,
                        n_splits_glob=n_splits_glob,
                        metal_on=metal_on,
                    )
                    ticket.finish(_flatten_outputs(logits, captures, deltas))
                    reason = ticket.reason or ticket.kind
                    self.mlx_replay_rounds += 1
                    self.last_route = f"fast_replay_{ticket.kind}"
                    self.last_decline = reason if ticket.kind == "fallback" else None

            logits_out = logits[0, :rows, :] if w_pad != rows else logits[0]
            captures_out = [c[:, :rows, :] if w_pad != rows else c for c in captures]

            def _commit_padded(path_rows: Sequence[int]) -> None:
                compact_tree_kv_conv_into_state(state, deltas, path_rows, use_metal=metal_on)

            return logits_out, captures_out, _commit_padded

        ids = mx.array(tree.tokens, dtype=mx.int32)
        hist_idx = tree_conv_hist_indices(tree, conv_size)
        anc_masks_mx = mx.array(tree.ancestor_masks, dtype=mx.uint32)
        depths_mx = mx.array(tree.depths, dtype=mx.int32)
        logits, captures, deltas = _run_verify_body(
            model,
            ids,
            hist_idx,
            anc_masks_mx,
            depths_mx,
            None,
            None,
            state,
            tree,
            cap_ids,
            ctx_len=ctx_len,
            n_splits_win=None,
            n_splits_glob=None,
            metal_on=metal_on,
        )

        self.fast_rounds += 1
        self.last_route = "fast_metal" if metal_on else "fast_decode_state_cpu"
        self.last_decline = native_decline

        def _commit(path_rows: Sequence[int]) -> None:
            compact_tree_kv_conv_into_state(state, deltas, path_rows, use_metal=metal_on)

        return logits[0], captures, _commit

    def verify_reference(
        self,
        tree: DraftTree,
        cache: list[Any],
        *,
        capture_ids: Sequence[int] | None = None,
    ) -> tuple[mx.array, list[mx.array], Callable[[Sequence[int]], None]]:
        """Exact ``bridge.py`` + ``Model.forward(..., tree=tree)`` reference path."""
        model = self.model
        cap_ids = tuple(model.capture_ids if capture_ids is None else capture_ids)
        tapes: list[dict[int, mx.array]] = [{} for _ in model.visit_order]
        ids = mx.array(tree.tokens, dtype=mx.int32)[None]
        h, captures = model.forward(
            ids,
            cache[: self.trunk_entries],
            capture_ids=cap_ids,
            tapes=tapes,
            tree=tree,
        )
        logits = model.head(h)[0]
        self.reference_rounds += 1

        def _commit(path_rows: Sequence[int]) -> None:
            compact_tree_kv_and_conv(cache[: self.trunk_entries], tapes, path_rows, tree.width)

        return logits, captures, _commit

    def verify(
        self,
        tree: DraftTree,
        cache: list[Any],
        *,
        capture_ids: Sequence[int] | None = None,
        force_reference: bool = False,
    ) -> tuple[mx.array, list[mx.array], Callable[[Sequence[int]], None]]:
        """Dispatch to compiled Metal fast verifier, or exact ``bridge.py`` reference on rollback."""
        if force_reference:
            self.last_route = "reference"
            self.last_decline = "forced_reference"
            return self.verify_reference(tree, cache, capture_ids=capture_ids)

        reason = self.decline_reason(tree, cache)
        if reason is not None:
            self.last_route = "reference"
            self.last_decline = reason
            return self.verify_reference(tree, cache, capture_ids=capture_ids)

        if not _gpu_ready(True):
            # Off GPU (e.g., CPU test mode): still exercise the exact DecodeState pipeline when
            # fast verify is enabled so CPU tests validate FastTreeVerifier end-to-end!
            return self.verify_decode_state(tree, cache, capture_ids=capture_ids, use_metal=False)

        return self.verify_decode_state(tree, cache, capture_ids=capture_ids, use_metal=True)

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": fast_tree_verify_enabled(),
            "native_replay_enabled": native_replay_enabled(),
            "native_rounds": self.native_rounds,
            "mlx_replay_rounds": self.mlx_replay_rounds,
            "fast_rounds": self.fast_rounds,
            "w1_native_rounds": self.w1_native_rounds,
            "reference_rounds": self.reference_rounds,
            "last_route": self.last_route,
            "last_decline": self.last_decline,
            "replay_buckets": dict(self.replay_buckets),
        }


def warm(
    rt: Any,
    widths: Sequence[int] = (4, 8, 12, 16),
    *,
    length: int = 1100,
    seed: int = 20261121,
) -> dict[str, Any]:
    """Record, bit-check, and time native ReplaySite programs for DFlash2 verify buckets before first request.

    Runs on a synthetic state (random contents, ``length`` committed tokens: past the window,
    inside the first capacity step). Nothing of any request is touched. After each bucket goes
    live, executes 2 timed native replays and records ``report["verify_ms"][width]`` (in ms) so
    ``AdaptiveTreeBudget.calibrate_from_buckets`` can calibrate with real measured GPU costs.
    """
    from ..fast.step import set_activation_dtype

    set_activation_dtype(rt.model.embed_tokens.weight.dtype)
    report: dict[str, Any] = {"widths": {}, "verify_ms": {}, "mode": engine_runtime.mode()}
    if not fast_tree_verify_enabled() or not native_replay_enabled() or engine_runtime.mode() == "0":
        report["skipped"] = "disabled"
        return report
    if not _replay_ready(True):
        report["skipped"] = "no_gpu"
        return report
    if not engine_runtime.available():
        report["skipped"] = engine_runtime.unavailable() or "unavailable"
        return report

    started = time.perf_counter()
    cache = engine_site._synthetic_cache(rt, length, seed)
    verifier = FastTreeVerifier(rt)
    replay = site(rt)
    vocab = int(rt.model.embed_tokens.weight.shape[0])
    dflash2 = getattr(rt, "dflash2", None)
    cap_ids = tuple(dflash2.capture_ids) if dflash2 is not None else None
    rng = np.random.default_rng(seed + 1)
    verify_ms: dict[int, float] = {}

    for raw_width in widths:
        width = _replay_bucket(int(raw_width))
        if width in report["widths"]:
            continue
        entry_started = time.perf_counter()
        native = 0
        tries = 0
        last_tree: DraftTree | None = None
        while tries < _WARM_TRIES and native < 1:
            tries += 1
            toks = rng.integers(0, vocab, size=width, dtype=np.int32)
            parents = np.full(width, -1, dtype=np.int32)
            depths = np.zeros(width, dtype=np.int32)
            masks = np.zeros(width, dtype=np.uint32)
            masks[0] = np.uint32(1)
            children_of: list[list[int]] = [[] for _ in range(width)]
            for i in range(1, width):
                p = 0 if i <= 3 else (i - 1)
                parents[i] = p
                depths[i] = depths[p] + 1
                masks[i] = masks[p] | np.uint32(1 << i)
                children_of[p].append(i)
            tree = DraftTree(
                tokens=toks,
                parents=parents,
                depths=depths,
                ancestor_masks=masks,
                children_of=children_of,
                node_q_cond=np.full(width, 0.5, dtype=np.float32),
                node_cal_prob=np.full(width, 0.5, dtype=np.float32),
                node_is_copy=np.zeros(width, dtype=bool),
            )
            last_tree = tree
            before = replay.counters["native"]
            logits, captures, _commit = verifier.verify_decode_state(
                tree, cache, capture_ids=cap_ids, use_metal=True
            )
            mx.eval(logits, *captures)
            native += replay.counters["native"] - before
            del logits, captures, _commit

        measured_ms: float | None = None
        if native > 0 and last_tree is not None:
            samples_ms: list[float] = []
            for _ in range(2):
                before_t = replay.counters["native"]
                t0 = time.perf_counter()
                logits, captures, _commit = verifier.verify_decode_state(
                    last_tree, cache, capture_ids=cap_ids, use_metal=True
                )
                mx.eval(logits, *captures)
                dt_ms = (time.perf_counter() - t0) * 1e3
                was_native = (replay.counters["native"] - before_t) > 0
                del logits, captures, _commit
                if was_native and math.isfinite(dt_ms) and dt_ms > 0.0:
                    samples_ms.append(dt_ms)
            if samples_ms:
                measured_ms = round(min(samples_ms), 3)
                verify_ms[width] = measured_ms

        report["widths"][width] = {
            "calls": tries,
            "live": native > 0,
            "verify_ms": measured_ms,
            "seconds": round(time.perf_counter() - entry_started, 3),
        }
    del cache, verifier
    report["verify_ms"] = verify_ms
    report["context_tokens"] = length
    report["seconds"] = round(time.perf_counter() - started, 3)
    report["site"] = replay.report()
    return report


def fast_verify_metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal compiler syntax validation."""
    return {
        "tree_short_conv": ("", _TREE_SHORT_CONV_SOURCE),
        "tree_heads_prep": ("", _TREE_HEADS_PREP_SOURCE),
        "tree_rel_attend_single": (_TREE_REL_ATTEND_HEADER, _TREE_REL_ATTEND_SINGLE_SOURCE),
        "tree_rel_attend_split_partials": (_TREE_REL_ATTEND_HEADER, _TREE_REL_ATTEND_SPLIT_PARTIALS_SOURCE),
        "tree_rel_attend_split_merge": (_TREE_REL_ATTEND_HEADER, _TREE_REL_ATTEND_SPLIT_MERGE_SOURCE),
        "tree_moe_combine_conv": ("", _TREE_MOE_COMBINE_CONV_SOURCE),
        "tree_compact_kv_conv": ("", _TREE_COMPACT_KV_CONV_SOURCE),
    }


__all__ = [
    "FAST_VERIFY_ENV",
    "NAME",
    "NATIVE_REPLAY_ENV",
    "FastTreeVerifier",
    "TreeVisitDelta",
    "compact_tree_kv_conv_fast",
    "compact_tree_kv_conv_into_state",
    "fast_tree_verify_enabled",
    "fast_verify_metal_sources_for_syntax_check",
    "native_replay_enabled",
    "site",
    "tree_conv_hist_indices",
    "tree_heads_prep_fast",
    "tree_moe_combine_conv_fast",
    "tree_rel_attend_fast",
    "tree_short_conv_fast",
    "warm",
]
