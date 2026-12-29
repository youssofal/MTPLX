# Copyright © 2026 MTPLX.
#
# Qwen4-Exp (Qwen3.8-Flash-Next) — MTPLX-owned MLX backend.
#
# The pinned mlx-lm has no implementation for model_type "qwen4_exp"
# (Qwen4ExpForConditionalGeneration). This module implements the text trunk
# natively, reusing the pinned mlx-lm building blocks where the architecture
# genuinely overlaps (GatedDeltaNet, the qwen3_next MoE block) and adding the
# four genuinely new pieces:
#
#   * Gated Residual ("hyper-connections"): hc_count widened residual streams
#     with a learned low-rank read mix and per-stream scalar write gates.
#     There are NO input/post-attention layernorms and no final model.norm in
#     this family — the per-block hc_norm and the final hyper_connection_mixer
#     play those roles.
#   * QSA (Qwen Sparse Attention): standard gated GQA whose causal mask is
#     intersected with a per-query token selection produced by a
#     DeepSeek-V3.2-class indexer (relu-scored mean-pooled key blocks,
#     top-(budget/ratio) blocks + the incomplete tail block).
#   * PLE (Per-Layer Embedding): a hashed n-gram lookup memory (~51B params,
#     320M rows x 160) injected on one early linear-attention layer through a
#     per-stream sigmoid gate and a dilated depthwise convolution. The table
#     is deliberately NEVER materialized: it stays an SSD-resident sidecar
#     (ngram-table.safetensors) gathered row-wise through numpy memmaps, so
#     the OS page cache is the hot-row cache.
#   * mrope carried by the family config; for text-only serving with equal
#     t/h/w positions the interleaved mrope is numerically identical to the
#     standard partial rotary embedding, which is what this module applies
#     (same treatment the pinned mlx-lm gives qwen3_5).
#
# Reference: transformers' modular_qwen4_exp.py (read 2026-08-26, T+9h after
# the weight drop). Norm convention: the Qwen4ExpTextRMSNorm family is stored
# zero-centered ((1+w) convention) in HF checkpoints and shifted by +1.0 in
# sanitize; the GDN gated norm is stored one-centered and is NOT shifted.

from __future__ import annotations

import contextlib
import contextvars
import inspect
import itertools
import json
import math
import os
import re
import struct
import sys
import time
import weakref
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import mlx.core as mx

from mtplx.progress_heartbeat import tick as _owner_progress_tick
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.attention_context import vision_rope_state
from mtplx.backends import qwen4_defaults as _q4d
from mtplx.demotions import note as _note_demotion
from mlx_lm.models.qwen3_5 import GatedDeltaNet as _Qwen3_5GatedDeltaNet
from mlx_lm.models.qwen3_next import (
    Qwen3NextMLP as _DenseMLP,
    Qwen3NextSparseMoeBlock as _Qwen3NextSparseMoeBlock,
)

from mtplx import moe_sorted_gather, nax_detect
from mtplx.backends import fences as _fences
from mtplx.attention_context import attention_phase, current_attention_phase
from mtplx.attention_context import exact_verify_required, row_stable_verify_required
from mtplx.batching.layer_slices import LayerSlices, current_slices, run_to_end
from mtplx.compile_state import compiled_step_body, in_compiled_step_body, in_wide_round, reads_like_a_prompt
from mtplx.kernels import hc_verify_read
from mtplx.kernels.launch_cuts import traced_body as _launch_cuts_traced_body
from mtplx.attention_math import attention_gate
from mtplx.float32_operand import float32_operand
from mtplx.runtime_options import qwen4_opdiet_enabled, qwen4_verify_glue_enabled


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    layer_types: Optional[List[str]] = None
    full_attention_interval: int = 4

    # GatedDeltaNet (names shared with qwen3_5 so the mlx-lm module reads them)
    linear_num_value_heads: int = 48
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    hidden_act: str = "silu"
    output_gate_type: Optional[str] = "sigmoid"

    # Dense MLP (used when num_experts == 0) and MoE (names shared with qwen3_next's SparseMoeBlock)
    intermediate_size: Optional[int] = None
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    decoder_sparse_step: int = 1
    # Dense MLP width, for a trunk without routed experts (num_experts 0).
    intermediate_size: Optional[int] = None

    # Gated Residual / hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 320

    # QSA indexer
    indexer_n_heads: Optional[int] = 4
    indexer_kv_heads: Optional[int] = 1
    indexer_head_dim: Optional[int] = 128
    indexer_budget: Optional[int] = 2048
    indexer_compress_ratio: Optional[int] = 4

    # PLE / n-gram embedding
    ple_layer_ids: Optional[List[int]] = None  # ONE-indexed, per the HF config
    ple_embed_dim: Optional[int] = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    seed: int = 1234
    split_ngram_parts: int = 512
    eos_token_id: Union[int, List[int], None] = None
    # True in MTPLX packs: the table ships as ngram-table.safetensors and is
    # gathered lazily from SSD — no weight parameter is ever constructed.
    ngram_sidecar: bool = False
    # Optional explicit packed-expert orientation override ("hf_linear" or "bmm_transposed").
    expert_layout: Optional[str] = None
    # Optional frequency-split mixed-precision vocabulary metadata (embed_tokens / lm_head)
    # and block-Hadamard rotation metadata written by Forge v5 recipes.
    split_vocab: Optional[Dict[str, Any]] = None
    hadamard: Optional[Dict[str, Any]] = None

    # Rope
    rope_parameters: Optional[Dict[str, Any]] = None
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    # M-RoPE contract (vision): per-axis frequency counts over the rotary
    # pairs and the interleaved layout flag. Text-only requests are exactly
    # plain rope under it (equal t/h/w axes), so these only change behavior
    # when a vision request supplies a position table.
    mrope_section: Optional[list] = None
    mrope_interleaved: bool = False

    # The draft head as the upstream config declares it: ``mtp`` is its own
    # sub-config (num_hidden_layers, layer_types), the count is repeated flat.
    mtp: Optional[Dict[str, Any]] = None
    mtp_num_hidden_layers: Optional[int] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "TextArgs":
        # The defaults above are Flash-Next's. Recognized Qwen4 variants get
        # their own HF-matched defaults and fail-closed architecture validation;
        # configs under another name leave absent optional blocks off
        # (mtplx/backends/signature.py).
        from mtplx.backends import signature

        raw = dict(params or {})
        resolved = signature.explicit_blocks(raw)
        variant = _q4d.qwen4_variant(raw)
        if variant is not None:
            _q4d.validate_qwen4_architecture(resolved, variant=variant)
        return super().from_dict(resolved)

    def __post_init__(self):
        variant = _q4d.qwen4_variant(self.model_type)
        if self.rope_parameters:
            self.partial_rotary_factor = self.rope_parameters.get(
                "partial_rotary_factor", self.partial_rotary_factor
            )
            self.rope_theta = self.rope_parameters.get("rope_theta", self.rope_theta)
            section = self.rope_parameters.get("mrope_section")
            if isinstance(section, (list, tuple)) and section:
                self.mrope_section = [int(x) for x in section]
            self.mrope_interleaved = bool(
                self.rope_parameters.get("mrope_interleaved", self.mrope_interleaved)
            )
        self.output_gate_type = _q4d.resolve_output_gate_type(
            self.output_gate_type,
            hidden_act=self.hidden_act,
            variant=variant,
            explicitly_provided=True,
        )
        self.layer_types = _q4d.normalize_qwen4_layer_types(
            self.layer_types,
            num_hidden_layers=self.num_hidden_layers,
            full_attention_interval=self.full_attention_interval,
            variant=variant,
        )
        # Both "full_attention" and "indexed_attention" layers carry the QSA
        # indexer whenever indexer_n_heads is set.
        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if not self.num_experts and self.intermediate_size is None:
            self.intermediate_size = int(
                _q4d.QWEN4_DENSE_TEXT_DEFAULTS["intermediate_size"]
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def draft_head_layers(self) -> int:
        """Decoder layers of the MTP head (one unless the config says more)."""

        declared = (self.mtp or {}).get("num_hidden_layers") or self.mtp_num_hidden_layers
        return max(1, int(declared or 1))

    @property
    def eos_id(self) -> int:
        eos = self.eos_token_id
        if isinstance(eos, list):
            return int(eos[0])
        return int(eos if eos is not None else 0)


def _rope_inv_freq_and_scaling(args: TextArgs) -> tuple[mx.array, float]:
    """Build the exact Transformers RoPE parameters used by Qwen4-Exp.

    The released checkpoint is native at 262,144 tokens.  Qwen's documented
    one-million-token configuration switches ``rope_type`` to static YaRN.
    Static matters here: the same corrected frequencies and attention scale
    apply at every position, including short rows in a long-context run.
    """

    rotary_dim = int(args.rotary_dim)
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")

    parameters = args.rope_parameters or {}
    rope_type = str(parameters.get("rope_type") or "default").strip().lower()
    base = float(parameters.get("rope_theta", args.rope_theta))
    if not math.isfinite(base) or base <= 1.0:
        raise ValueError(f"rope_theta must be finite and greater than 1, got {base}")

    positions = mx.arange(0, rotary_dim, 2, dtype=mx.float32)
    position_frequencies = base ** (positions / rotary_dim)
    if rope_type == "default":
        return 1.0 / position_frequencies, 1.0
    if rope_type != "yarn":
        raise ValueError(
            "Qwen4-Exp supports rope_type 'default' and static 'yarn'; "
            f"got {rope_type!r}"
        )

    try:
        factor = float(parameters["factor"])
        original_max = int(parameters["original_max_position_embeddings"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "static YaRN requires numeric factor and "
            "original_max_position_embeddings"
        ) from exc
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError(f"YaRN factor must be finite and >= 1, got {factor}")
    if original_max <= 0:
        raise ValueError(
            "YaRN original_max_position_embeddings must be positive, "
            f"got {original_max}"
        )

    def mscale(scale: float, multiplier: float = 1.0) -> float:
        if scale <= 1.0:
            return 1.0
        return 0.1 * multiplier * math.log(scale) + 1.0

    configured_attention_scale = parameters.get("attention_factor")
    if configured_attention_scale is None:
        mscale_value = parameters.get("mscale")
        mscale_all_dim = parameters.get("mscale_all_dim")
        if mscale_value and mscale_all_dim:
            attention_scaling = mscale(factor, float(mscale_value)) / mscale(
                factor,
                float(mscale_all_dim),
            )
        else:
            attention_scaling = mscale(factor)
    else:
        attention_scaling = float(configured_attention_scale)
    if not math.isfinite(attention_scaling) or attention_scaling <= 0.0:
        raise ValueError(
            "YaRN attention_factor must be finite and positive, "
            f"got {attention_scaling}"
        )

    beta_fast = float(parameters.get("beta_fast") or 32.0)
    beta_slow = float(parameters.get("beta_slow") or 1.0)
    if beta_fast < beta_slow:
        raise ValueError(
            f"YaRN beta_fast must be >= beta_slow, got {beta_fast} < {beta_slow}"
        )

    def correction_dimension(rotations: float) -> float:
        return (
            rotary_dim
            * math.log(original_max / (rotations * 2.0 * math.pi))
            / (2.0 * math.log(base))
        )

    low = correction_dimension(beta_fast)
    high = correction_dimension(beta_slow)
    if bool(parameters.get("truncate", True)):
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0.0)
    high = min(high, float(rotary_dim - 1))
    if low == high:
        high += 0.001

    ramp = mx.clip(
        (mx.arange(rotary_dim // 2, dtype=mx.float32) - low) / (high - low),
        0.0,
        1.0,
    )
    inv_freq_extrapolation = 1.0 / position_frequencies
    inv_freq_interpolation = inv_freq_extrapolation / factor
    extrapolation_factor = 1.0 - ramp
    inv_freq = (
        inv_freq_interpolation * (1.0 - extrapolation_factor)
        + inv_freq_extrapolation * extrapolation_factor
    )
    return inv_freq.astype(mx.float32), float(attention_scaling)


def _rope_cos_sin(
    positions: mx.array,
    inv_freq: mx.array,
    attention_scaling: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Non-interleaved RoPE tables, including static-YaRN amplitude scaling."""

    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    emb = mx.concatenate([angles, angles], axis=-1)
    return _yarn_amplitude(mx.cos(emb), attention_scaling), _yarn_amplitude(
        mx.sin(emb), attention_scaling
    )


def _yarn_amplitude(table: mx.array, attention_scaling: float) -> mx.array:
    """A float32 rotary table times the static-YaRN amplitude.

    The amplitude (0.1 * ln(factor) + 1, 1.1386294 at factor 4) is read from
    memory, not written into a fused kernel of the compiled verifier with 7
    significant digits (mtplx/float32_operand.py). 1.0 leaves the table as is.
    """

    if attention_scaling == 1.0:
        return table
    return table * float32_operand(attention_scaling)


def _build_mrope_axes(
    section: list,
    interleaved: bool,
    rotary_pairs: Optional[int] = None,
) -> list[int]:
    """Per-frequency axis assignment (0=t, 1=h, 2=w) over the rotary pairs.

    Interleaved layout is round-robin t,h,w while each axis has budget left
    ([11,11,10] -> t@0,3..30, h@1,4..31, w@2,5..29); non-interleaved is
    contiguous section blocks. When ``rotary_pairs`` exceeds ``sum(section)``
    (e.g. ``partial_rotary_factor=1.0, head_dim=256`` -> 128 pairs with
    32-pair ``mrope_section=[11,11,10]``), the remaining frequency pairs keep
    axis 0 (temporal), matching upstream ``recomposition_frequencies``.
    """
    remaining = [int(x) for x in section]
    axes: list[int] = []
    if interleaved:
        axis = 0
        while sum(remaining) > 0:
            if remaining[axis] > 0:
                axes.append(axis)
                remaining[axis] -= 1
            axis = (axis + 1) % len(remaining)
    else:
        for axis, count in enumerate(remaining):
            axes.extend([axis] * count)
    if rotary_pairs is not None and int(rotary_pairs) > len(axes):
        axes.extend([0] * (int(rotary_pairs) - len(axes)))
    return axes


def _mrope_cos_sin(
    positions3: mx.array, inv_freq: mx.array, axes: mx.array
) -> tuple[mx.array, mx.array]:
    """Rope tables for 3-axis (t, h, w) positions.

    ``positions3`` is [3, S] int32; ``axes`` maps each of the len(inv_freq)
    frequencies to its position axis. With equal axes this reduces exactly
    to ``_rope_cos_sin`` (the text case), which is why text-only serving
    never needs it.
    """
    pos = mx.take(positions3.astype(mx.float32), axes, axis=0)  # [F, S]
    angles = pos.transpose(1, 0) * inv_freq[None, :]  # [S, F]
    emb = mx.concatenate([angles, angles], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def vision_qsa_enabled() -> bool:
    return os.environ.get("MTPLX_QWEN4_VISION_QSA", "1") != "0"


def _vision_rope_table_len(vrope: Optional[tuple[object, int]]) -> int:
    """Return the M-RoPE table token span length for an active vision_rope_state."""
    if vrope is None:
        return 0
    table, _delta = vrope
    if table is None:
        return 0
    return int(table.shape[1]) if getattr(table, "ndim", 0) >= 2 else 0


def _vision_position_cos_sin(positions, inv_freq, axes, scaling=1.0):
    """Share image positions between attention and its QSA indexer.

    Reference: transformers/models/qwen4_exp/modeling_qwen4_exp.py,
    Qwen4ExpTextQSAIndexer: pooled keys rotate at each block's FIRST token.
    Decode positions beyond the prompt use equal axes plus the image delta.
    """
    table, delta = vision_rope_state()
    positions3 = mx.broadcast_to((positions + delta)[None, :], (3, positions.size))
    if table is not None and table.shape[1]:
        prompt_positions = mx.take(table, mx.clip(positions, 0, table.shape[1] - 1), axis=1)
        positions3 = mx.where((positions < table.shape[1])[None, :], prompt_positions, positions3)
    cos, sin = _mrope_cos_sin(positions3, inv_freq, axes)
    return _yarn_amplitude(cos, scaling), _yarn_amplitude(sin, scaling)


def _vision_chunk_cos_sin(
    table: mx.array | None,
    delta: int,
    pos_start: int,
    rows: int,
    inv_freq: mx.array,
    axes: mx.array,
    attention_scaling: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Attention rope tables for rows ``[pos_start, pos_start + rows)`` of an
    image request on a stock cache.

    The rule is per row. A row inside the request's M-RoPE table rotates at
    its (t, h, w) table position; a row past the table is equal-axes at
    ``index + delta``, which is plain rope shifted by the delta. One forward
    can hold both: a chunk that straddles the end of the table, which is what
    a state rebase feeds when it re-prefills the prompt together with the
    tokens generated so far. Choosing one rule for the whole chunk (the code
    before this function did, by ``end <= table length``) put every table row
    of such a chunk at ``index + delta``, the image rows included.

    A chunk wholly inside the table, or wholly past it, builds exactly the
    table it always built (same call, same operands), so nothing changes for
    a request that never straddles. The straddling chunk is the row-wise
    concatenation of those same two tables, a copy, so each of its rows holds
    the bits the unstraddled forward of that row would have held. The QSA
    indexer makes the same per-row choice (``_vision_position_cos_sin``).

    The amplitude scaling of a scaled rope type applies to every row, as in
    the reference rotary embedding and as the indexer does; the table rows
    used to miss it. The shipped packs are ``rope_type: default`` (1.0), for
    which the multiplication is not built at all.
    """

    table_len = int(table.shape[1]) if table is not None else 0
    inside = max(0, min(pos_start + rows, table_len) - pos_start)
    past = rows - inside
    cos_in = sin_in = None
    if inside:
        cos_in, sin_in = _mrope_cos_sin(
            table[:, pos_start : pos_start + inside], inv_freq, axes
        )
        cos_in = _yarn_amplitude(cos_in, attention_scaling)
        sin_in = _yarn_amplitude(sin_in, attention_scaling)
        if not past:
            return cos_in, sin_in
    first_past = pos_start + inside + delta
    positions = mx.arange(first_past, first_past + past, dtype=mx.int32)
    cos_past, sin_past = _rope_cos_sin(positions, inv_freq, attention_scaling)
    if not inside:
        return cos_past, sin_past
    return (
        mx.concatenate([cos_in, cos_past], axis=0),
        mx.concatenate([sin_in, sin_past], axis=0),
    )


def _apply_partial_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate the first `2 * inv_freq.size` features of the last axis of
    x[..., S, H, D] with per-position tables cos/sin of shape [S, rot]."""
    rot = cos.shape[-1]
    x_rope = x[..., :rot]
    x_pass = x[..., rot:]
    half = rot // 2
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    x_rope = (x_rope.astype(mx.float32) * cos + rotated.astype(mx.float32) * sin).astype(
        x.dtype
    )
    return mx.concatenate([x_rope, x_pass], axis=-1)


# ---------------------------------------------------------------------------
# MTPLX_QWEN4_OPDIET - exact-preserving op diet for the compiled verifier.
#
# Every helper below is a VALUE-IDENTICAL twin of the expression it replaces:
# same arithmetic on the same operands in the same order, only the op graph is
# smaller. Nothing here is reachable with the flag off.
# ---------------------------------------------------------------------------


def _rope_cos_sin_half(
    positions: mx.array,
    inv_freq: mx.array,
    attention_scaling: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """``_rope_cos_sin`` without the duplicated half.

    ``_rope_cos_sin`` builds ``emb = concatenate([angles, angles])`` and takes
    cos/sin of the doubled table. Both halves are therefore bit-identical
    (elementwise cos of the same numbers), so the second half is pure copy +
    transcendental work: two concatenate copies and 2x the cos/sin width per
    call. ``_apply_partial_rope_half`` consumes the [S, rot // 2] table
    directly.
    """

    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    return _yarn_amplitude(mx.cos(angles), attention_scaling), _yarn_amplitude(
        mx.sin(angles), attention_scaling
    )


def _apply_partial_rope_half(
    x: mx.array, cos_h: mx.array, sin_h: mx.array
) -> mx.array:
    """``_apply_partial_rope`` on half-width tables, bitwise-identically.

    The stock form materializes ``rotated = concatenate([-x2, x1])`` (a
    standalone negate plus two copies) so the rotation can be written as one
    full-width multiply-add. Splitting the multiply-add per half removes both:
    the negate folds into the fused elementwise kernel and the rotated buffer
    never exists. Per element the arithmetic is unchanged --
    ``lo = x1*cos + (-x2)*sin`` and ``hi = x2*cos + x1*sin`` are exactly the
    two halves the full-width expression computes, and ``cos``/``sin`` repeat
    across the halves.
    """

    half = cos_h.shape[-1]
    rot = 2 * half
    x_rope = x[..., :rot]
    x_pass = x[..., rot:]
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    cos_h = cos_h[:, None, :]
    sin_h = sin_h[:, None, :]
    lo = (x1.astype(mx.float32) * cos_h + (-x2).astype(mx.float32) * sin_h).astype(
        x.dtype
    )
    hi = (x2.astype(mx.float32) * cos_h + x1.astype(mx.float32) * sin_h).astype(
        x.dtype
    )
    if x_pass.shape[-1] == 0:
        return mx.concatenate([lo, hi], axis=-1)
    return mx.concatenate([lo, hi, x_pass], axis=-1)


def _apply_partial_rope_batched(
    x: mx.array,
    positions: mx.array,
    inv_freq: mx.array,
    attention_scaling: float = 1.0,
) -> mx.array:
    """Bit-identical partial RoPE for ragged per-slot positions ``[B, S]``.

    ``x`` has shape ``[B, S, H, D]`` (4D) or ``[B, S, D]`` (3D).
    """

    angles = positions.astype(mx.float32)[..., None] * inv_freq[None, None, :]
    cos_h = _yarn_amplitude(mx.cos(angles), attention_scaling)
    sin_h = _yarn_amplitude(mx.sin(angles), attention_scaling)
    half = int(inv_freq.shape[0])
    rot = 2 * half
    if x.ndim == 4:
        cos_h = cos_h[:, :, None, :]
        sin_h = sin_h[:, :, None, :]
    x_rope = x[..., :rot]
    x_pass = x[..., rot:]
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    lo = (x1.astype(mx.float32) * cos_h + (-x2).astype(mx.float32) * sin_h).astype(
        x.dtype
    )
    hi = (x2.astype(mx.float32) * cos_h + x1.astype(mx.float32) * sin_h).astype(
        x.dtype
    )
    if x_pass.shape[-1] == 0:
        return mx.concatenate([lo, hi], axis=-1)
    return mx.concatenate([lo, hi, x_pass], axis=-1)


#: Block threshold (>= 16K tokens at ratio 4) from which _verify_select_fused
#: and _select_eager bypass pooled_f32_view via BF16-direct pooled_block_scores
#: + hierarchical block_topk_select + dense_mask_for_context (5.12x DRAM cut).
# Above 16K context (4,096 pooled blocks), switch from pooled_f32_view +
# tensor-unit matmul to the BF16-direct pooled_block_scores kernel on all Macs
# so write_pooled never allocates or maintains an eager FP32 mirror at long
# contexts (5.12x DRAM cut; Class A bit-identical).
_QSA_POOLED_DIRECT_MIN_BLOCKS = 4096
_QSA_POOLED_DIRECT_MIN_BLOCKS_SMALL_RAM = 4096
_QSA_POOLED_DIRECT_MIN_BLOCKS_MID_RAM = 4096


def _qsa_pooled_direct_min_blocks(total_ram_bytes: Optional[int] = None) -> int:
    del total_ram_bytes
    raw = os.environ.get("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS")
    if raw is not None and raw.strip():
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _QSA_POOLED_DIRECT_MIN_BLOCKS


def _qsa_pooled_direct_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QWEN4_QSA_POOLED_DIRECT") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _gdn_batched_commit_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QWEN4_GDN_BATCHED_COMMIT") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


#: Per-forward RoPE table memo. The tables depend only on (pos_start, S,
#: inv_freq, scaling); a QSA layer builds the same one twice (indexer queries
#: and attention q/k) and, whenever ``pos_start`` is a plain int, every QSA
#: layer of the forward builds the same one again. Keyed on OBJECT IDENTITY of
#: the two array operands (never on values, which would need a device sync)
#: and the memo keeps them alive so an id can never be recycled underneath it.
_ROPE_TABLE_MEMO: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "mtplx_rope_table_memo", default=None
)


@contextlib.contextmanager
def _rope_table_scope():
    """Scope one forward's RoPE table memo (trace-time only under compile)."""

    token = _ROPE_TABLE_MEMO.set({})
    try:
        yield
    finally:
        _ROPE_TABLE_MEMO.reset(token)


def _shared_rope_cos_sin_half(
    pos_start,
    length: int,
    inv_freq: mx.array,
    attention_scaling: float,
) -> tuple[mx.array, mx.array]:
    """Half-width RoPE tables for ``pos_start + arange(length)``, memoized."""

    memo = _ROPE_TABLE_MEMO.get()
    if isinstance(pos_start, mx.array):
        start_key = ("array", id(pos_start))
    else:
        start_key = ("int", int(pos_start))
    key = (start_key, int(length), id(inv_freq), float(attention_scaling))
    if memo is not None:
        hit = memo.get(key)
        if hit is not None:
            return hit[0]
    positions = pos_start + mx.arange(length, dtype=mx.int32)
    tables = _rope_cos_sin_half(positions, inv_freq, attention_scaling)
    if memo is not None:
        # Hold the keyed objects so their ids stay unique for the scope.
        memo[key] = (tables, pos_start, inv_freq)
    return tables


#: One ``_rope_inv_freq_and_scaling`` result per TextArgs object. Sharing the
#: array OBJECT across the indexer and the attention of every layer is what
#: lets the identity-keyed table memo hit; the values were already identical
#: (same pure function, same args), so nothing numeric changes.
_INV_FREQ_MEMO: dict[int, tuple[Any, tuple[mx.array, float]]] = {}


def _rope_inv_freq_and_scaling_shared(args: TextArgs) -> tuple[mx.array, float]:
    cached = _INV_FREQ_MEMO.get(id(args))
    if cached is not None and cached[0] is args:
        return cached[1]
    value = _rope_inv_freq_and_scaling(args)
    _INV_FREQ_MEMO[id(args)] = (args, value)
    return value


def _rope_inv_freq_and_scaling_for(args: TextArgs) -> tuple[mx.array, float]:
    if qwen4_opdiet_enabled("rope"):
        return _rope_inv_freq_and_scaling_shared(args)
    return _rope_inv_freq_and_scaling(args)


# ---------------------------------------------------------------------------
# MTPLX v3 Wave 2-3 kernel gates & explicit route counters (zero silent fallbacks)
# ---------------------------------------------------------------------------

def _v3_flag_enabled(env_name: str, default: str = "1") -> bool:
    raw = (os.environ.get(env_name) or default).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _v3_gdn_tree_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_GDN_TREE", "1")


def _v3_hc_decode_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_HC_DECODE", "1")


def _v3_qsa_index_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_QSA_INDEX", "1")


def _v3_ple_segmented_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_PLE_SEGMENTED", "1")


def _v3_dense_mlp_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_DENSE_MLP", "1")


def _v3_affine_panel_enabled() -> bool:
    return _v3_flag_enabled("MTPLX_V3_MOE_PANEL", "1")


def _is_gpu_metal_context() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


_V3_ROUTE_COUNTERS: dict[str, int] = {
    "gdn_v3_tree_verify": 0,
    "gdn_v3_commit_path": 0,
    "gdn_v3_fallback": 0,
    "hc_v3_pre_mix": 0,
    "hc_v3_post_mix": 0,
    "hc_v3_fallback": 0,
    "qsa_v3_score_select": 0,
    "qsa_v3_tree_select": 0,
    "qsa_v3_fallback": 0,
    "qsa_atomic_mrope_rollback": 0,
    "qsa_atomic_path_commit": 0,
    "ple_segmented_attach": 0,
    "ple_segmented_gather": 0,
    "ple_revision_verified": 0,
    "dense_mlp_v3_verify": 0,
    "dense_mlp_stock_m1": 0,
    "dense_mlp_stock_wide": 0,
    "dense_mlp_v3_fallback": 0,
    "moe_v3_affine_panel": 0,
    "moe_v3_affine_panel_fallback": 0,
}


def _v3_route_count(name: str, delta: int = 1) -> None:
    _V3_ROUTE_COUNTERS[name] = _V3_ROUTE_COUNTERS.get(name, 0) + int(delta)


def v3_route_counters() -> dict[str, int]:
    """Snapshot of explicit V3 GDN / HC / QSA / PLE route engagement counters."""

    return dict(_V3_ROUTE_COUNTERS)


def reset_v3_route_counters() -> None:
    """Reset explicit V3 route counters (tests & diagnostics)."""

    for key in _V3_ROUTE_COUNTERS:
        _V3_ROUTE_COUNTERS[key] = 0


def _hyper_residual_write(
    hyper: mx.array, block_out: mx.array, inject: mx.array
) -> mx.array:
    """``hyper + (block_out[..., None, :] * inject[..., :, None])``.

    The stock spelling reshapes the broadcast product back to ``hyper``'s
    flat [.., hc * hidden] layout before adding, and that reshape sits between
    two elementwise ops, so mx.compile cannot fuse them: the product is
    materialized (one kernel) and then added (a second kernel). Adding on the
    [.., hc, hidden] VIEW of ``hyper`` instead -- a free reshape of a
    contiguous array on both sides -- lets the multiply and the add fuse into
    one kernel. Same operands, same order, same result.
    """

    if (
        _v3_hc_decode_enabled()
        and _is_gpu_metal_context()
        and not in_compiled_step_body()
        and not qwen4_opdiet_enabled("resid")
    ):
        rows = 1
        for dim in hyper.shape[:-1]:
            rows *= int(dim)
        if 1 <= rows < _HC_COMPILE_MIN_ROWS:
            from mtplx.kernels.v3_hc_decode import (
                hc_decode_supported,
                hc_residual_write,
            )

            hc_count = int(inject.shape[-1])
            hidden_dim = int(block_out.shape[-1])
            if (
                block_out.dtype == hyper.dtype
                and inject.dtype == hyper.dtype
                and int(hyper.shape[-1]) == hc_count * hidden_dim
                and hc_decode_supported(hc_count, hidden_dim, hyper.dtype)
            ):
                _v3_route_count("hc_v3_post_mix")
                return hc_residual_write(hyper, block_out, inject)
            _v3_route_count("hc_v3_fallback")
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"v3_hc_post_mix declined hc={hc_count}, H={hidden_dim}, "
                f"dtype={hyper.dtype}, out_dtype={block_out.dtype}",
            )

    if not qwen4_opdiet_enabled("resid"):
        return hyper + (block_out[..., None, :] * inject[..., :, None]).reshape(
            *hyper.shape
        )
    if _hc_write_compile_applies(hyper):
        return _hc_compiled_write(int(inject.shape[-1]), int(block_out.shape[-1]))(
            hyper, block_out, inject
        )
    grouped = hyper.reshape(
        *hyper.shape[:-1], inject.shape[-1], block_out.shape[-1]
    )
    return (
        grouped + block_out[..., None, :] * inject[..., :, None]
    ).reshape(*hyper.shape)


#: Forwards at least this wide take the compiled write. Decode and verify
#: widths (1 to 8 rows) keep their own lanes: the compiled verifier already
#: fuses these ops itself, which is what the view spelling above is for.
_HC_COMPILE_MIN_ROWS = 32


def _hc_write_compile_applies(hyper: mx.array) -> bool:
    raw = (os.environ.get("MTPLX_QWEN4_HC_PREFILL_COMPILE") or "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    # Half-width dtypes only. There each op's result is rounded to 16 bits
    # before the next op reads it, fused or not, so the fused kernel cannot
    # differ from the two eager ones. In float32 nothing sits between the ops
    # and a fused kernel may contract them, so the float32 path (the CPU-exact
    # bisection path) stays eager.
    if hyper.dtype not in (mx.bfloat16, mx.float16):
        return False
    rows = 1
    for dim in hyper.shape[:-1]:
        rows *= int(dim)
    return rows >= _HC_COMPILE_MIN_ROWS


def _hc_prefill_read_enabled() -> bool:
    """The fused hyper-connection READ at prefill width (mtplx.kernels.hc_prefill).

    On by default; ``MTPLX_QWEN4_HC_PREFILL_READ=0`` restores the eager chain
    (the rollback and the A/B arm), and so does a failed load-time self-check
    on this GPU.  The kernel admits only the family's own geometry and bf16
    weights, so everything else keeps the eager chain.
    """

    from mtplx.kernels import hc_prefill

    return hc_prefill.enabled()


@lru_cache(maxsize=None)
def _hc_compiled_write(hc_count: int, hidden_size: int):
    """The hyper-connection write as one fused kernel at prefill width.

    In an eager prefill forward the multiply and the add are two kernels over
    a [rows, hc * hidden] stream, 96 times per token. Fused: 0.14 microseconds
    per token per write against 0.22 at 4,096 rows, 0.17 against 0.23 at 2,048
    (kernel alone, M5 Max, 2026-09-18), about 7 microseconds of a 545
    microsecond token. Every output bit is unchanged (the test compares bits;
    182 million values compared at the real geometry). The trace is shapeless
    (unflatten / flatten are the same views as the reshapes above), so one
    trace serves every layer and every forward width.

    The READ was tried the same way and gains nothing: it is bound by its two
    GEMMs and its two reductions, not by its elementwise ops (0.76 compiled
    against 0.75 eager), so it stays eager.
    """

    def write(hyper, block_out, inject):
        grouped = mx.unflatten(hyper, -1, (hc_count, hidden_size))
        return mx.flatten(
            grouped + block_out[..., None, :] * inject[..., :, None], -2, -1
        )

    return mx.compile(write, shapeless=True)


class GroupedRMSNorm(nn.Module):
    """RMSNorm normalized per contiguous group of `group_size` features, with a
    full-width weight. Used by every hc_norm and the PLE norms (weight arrives
    +1-shifted from sanitize)."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6):
        super().__init__()
        if dims % group_size:
            raise ValueError(f"dims ({dims}) not divisible by group_size ({group_size})")
        self.weight = mx.ones((dims,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        grouped = x.reshape(*shape[:-1], -1, self.group_size)
        normed = mx.fast.rms_norm(grouped, None, self.eps)
        return normed.reshape(shape) * self.weight


class SigmoidRMSNormGated(nn.Module):
    """GDN output norm with a sigmoid gate (``output_gate_type='sigmoid'``).
    Stored one-centered; NOT +1-shifted in sanitize."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = eps

    def __call__(self, hidden_states: mx.array, gate: Optional[mx.array] = None):
        if gate is not None and _gdn_rms_norm_gated_fused_applies(
            hidden_states, self.weight, gate
        ):
            # Prefill width: single-pass fused RMSNorm + LUT sigmoid gate
            # (mtplx.kernels.gdn_gated_norm.rms_norm_gated).
            from mtplx.kernels.gdn_gated_norm import rms_norm_gated

            return rms_norm_gated(
                hidden_states,
                self.weight,
                gate,
                eps=self.eps,
                activation="sigmoid",
            )
        x = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return x.astype(hidden_states.dtype)
        if _gdn_gated_norm_fused_applies(hidden_states, x, gate):
            # Prefill width fallback: the gate below as one bit-identical pass
            # (mtplx.kernels.gdn_gated_norm).
            from mtplx.kernels.gdn_gated_norm import sigmoid_gate

            return sigmoid_gate(x, gate)
        g = mx.sigmoid(gate.astype(mx.float32))
        return (g * x.astype(mx.float32)).astype(hidden_states.dtype)


class SiLURMSNormGated(nn.Module):
    """GDN output norm with a SiLU gate (released Qwen4 default when
    ``output_gate_type`` is ``None`` / ``'silu'`` / ``'swish'``).
    Stored one-centered; NOT +1-shifted in sanitize."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = eps

    def __call__(self, hidden_states: mx.array, gate: Optional[mx.array] = None):
        if gate is not None and _gdn_rms_norm_gated_fused_applies(
            hidden_states, self.weight, gate
        ):
            from mtplx.kernels.gdn_gated_norm import rms_norm_gated

            return rms_norm_gated(
                hidden_states,
                self.weight,
                gate,
                eps=self.eps,
                activation="silu",
            )
        x = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return x.astype(hidden_states.dtype)
        if _gdn_gated_norm_fused_applies(hidden_states, x, gate):
            from mtplx.kernels.gdn_gated_norm import silu_gate

            return silu_gate(x, gate)
        g = nn.silu(gate.astype(mx.float32))
        return (g * x.astype(mx.float32)).astype(hidden_states.dtype)


#: GDN norms over at least this many rows take the fused sigmoid gate.
_GDN_GATED_NORM_MIN_ROWS = 32


def _gdn_rms_norm_gated_fused_applies(hidden_states, weight, gate) -> bool:
    """Single-pass fused RMSNorm + sigmoid/silu gate for prefill-width GDN norms
    (on by default; ``MTPLX_QWEN4_GDN_GATED_NORM=0`` keeps the stock expression)."""

    from mtplx.kernels import gdn_gated_norm

    if not gdn_gated_norm.enabled():
        return False
    if (
        hidden_states.dtype not in (mx.bfloat16, mx.float16)
        or gate.dtype != hidden_states.dtype
        or hidden_states.ndim < 3
    ):
        return False
    rows = 1
    for dim in hidden_states.shape[:-2]:
        rows *= int(dim)
    if rows < _GDN_GATED_NORM_MIN_ROWS or current_attention_phase() != "prefill":
        return False
    return gdn_gated_norm.rms_norm_gated_eligible(hidden_states, weight, gate)


def _gdn_gated_norm_fused_applies(hidden_states, x, gate) -> bool:
    """The fused output gate for prefill-width GDN norms (on by default;
    ``MTPLX_QWEN4_GDN_GATED_NORM=0`` keeps the stock expression, and so does
    a failed load-time self-check on this GPU)."""

    from mtplx.kernels import gdn_gated_norm

    if not gdn_gated_norm.enabled():
        return False
    if (
        hidden_states.dtype not in (mx.bfloat16, mx.float16)
        or gate.dtype != hidden_states.dtype
        or hidden_states.ndim < 3
    ):
        return False
    rows = 1
    for dim in hidden_states.shape[:-2]:
        rows *= int(dim)
    if rows < _GDN_GATED_NORM_MIN_ROWS or current_attention_phase() != "prefill":
        return False
    return gdn_gated_norm.gated_eligible(x, gate)


#: GDN forwards at least this wide run the fused prefill prework.
_GDN_PREFILL_PREWORK_MIN_ROWS = 32


def _gdn_prefill_prework_enabled() -> bool:
    # On by default; MTPLX_QWEN4_GDN_PREFILL_PREWORK=0 or a failed load-time
    # self-check on this GPU keeps the staged chain.
    from mtplx.kernels import gdn_prefill_prework

    return gdn_prefill_prework.enabled()


class GatedDeltaNet(_Qwen3_5GatedDeltaNet):
    """qwen3_5's GDN with the family's output gate activation (sigmoid) and
    the reference q/k normalization.

    mlx-lm folds the attention scale through mx.fast.rms_norm, whose eps sits
    on mean(x²) — an effective d²·1e-6 on Σx² versus the reference FLA
    l2norm's d·1e-6 (transformers qwen3_5 l2norm: x·rsqrt(Σx²+1e-6)). At
    d=128 that skew is a measured, systematic ~1e-4-class divergence per
    layer (pinned by CPU-exact stage bisection, 2026-08-26), so this forward
    is mlx-lm's verbatim except the two q/k lines reproduce l2norm exactly.
    """

    def __init__(self, args: TextArgs):
        super().__init__(args)
        gate_type = _q4d.resolve_output_gate_type(
            getattr(args, "output_gate_type", None),
            hidden_act=getattr(args, "hidden_act", "silu"),
            variant=_q4d.qwen4_variant(getattr(args, "model_type", None)),
            explicitly_provided=True,
        )
        self.output_gate_type = gate_type
        if gate_type == "sigmoid":
            self.norm = SigmoidRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        elif gate_type == "silu":
            self.norm = SiLURMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        else:
            raise ValueError(f"Unsupported GatedDeltaNet output_gate_type: {gate_type!r}")

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        # mlx-lm's recurrence, served at prefill width by the 32-column
        # kernel where it applies (mtplx.kernels.gdn_recurrence_wide, class C
        # against the stock kernel: float32 sums in another order).
        from mtplx.kernels.gdn_recurrence_wide import gated_delta_update

        B, S, _ = inputs.shape

        fused_in = getattr(self, "in_proj_fused", None)
        if fused_in is not None:
            prev_keep = _DEFERRED_GDN_PREV_KEEP.get()
            if (
                prev_keep is not None
                and B == 1
                and S > 1
                and cache is not None
                and mask is None
                and not self.training
            ):
                prev_cap = getattr(cache, "_mtplx_deferred_prev", None)
                if prev_cap is not None and cache[0] is not None and cache[1] is not None:
                    from mtplx.kernels import gdn_deferred_verify

                    hv = int(self.num_v_heads)
                    hk = int(self.num_k_heads)
                    hd = int(self.head_v_dim)
                    if gdn_deferred_verify.geometry_supported(hv, hk, hd):
                        v_dim = hv * hd
                        c = int(self.conv_dim)
                        packed_layout_ok = (
                            hasattr(fused_in, "weight")
                            and hasattr(fused_in, "scales")
                            and hasattr(fused_in, "biases")
                            and list(getattr(fused_in, "_splits", ()))
                            == [c, c + v_dim, c + v_dim + hv]
                            and int(fused_in.weight.shape[0]) == c + v_dim + 2 * hv
                        )
                        if packed_layout_ok:
                            fwd_unsplit = getattr(fused_in, "forward_unsplit", None)
                            if callable(fwd_unsplit):
                                cur_proj = fwd_unsplit(inputs)
                            else:
                                cur_proj = _projection(
                                    inputs,
                                    fused_in.weight,
                                    fused_in.scales,
                                    fused_in.biases,
                                    group_size=fused_in.group_size,
                                    bits=fused_in.bits,
                                    mode=fused_in.mode,
                                )
                            res = gdn_deferred_verify.deferred_gdn_verify_step(
                                cache[1],
                                cache[0],
                                prev_cap,
                                prev_keep,
                                cur_proj=cur_proj,
                                conv_w=self.conv1d.weight,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                norm_w=self.norm.weight,
                                eps=float(self.norm.eps),
                                output_gate_type=getattr(
                                    self, "output_gate_type", "sigmoid"
                                ),
                                emit_spec_state=False,
                            )
                        else:
                            qkv, z, b, a = fused_in(inputs)
                            res = gdn_deferred_verify.deferred_gdn_verify_step(
                                cache[1],
                                cache[0],
                                prev_cap,
                                prev_keep,
                                cur_qkv=qkv,
                                cur_z=z,
                                cur_a=a,
                                cur_b=b,
                                conv_w=self.conv1d.weight,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                norm_w=self.norm.weight,
                                eps=float(self.norm.eps),
                                output_gate_type=getattr(
                                    self, "output_gate_type", "sigmoid"
                                ),
                                emit_spec_state=False,
                            )
                        cache[0] = res.committed_conv_state
                        cache[1] = res.committed_state
                        if _VERIFY_CAPTURE.get():
                            if isinstance(
                                res.capture,
                                gdn_deferred_verify.DeferredGDNPackedCapture,
                            ):
                                cache._mtplx_verify_rows = (
                                    res.capture.proj,
                                    res.capture.k,
                                    res.capture.k,
                                    res.capture.v,
                                    res.capture.proj,
                                    res.capture.proj,
                                )
                            else:
                                cache._mtplx_verify_rows = (
                                    res.capture.qkv,
                                    res.capture.k,
                                    res.capture.k,
                                    res.capture.v,
                                    res.capture.a,
                                    res.capture.b,
                                )
                        cache.advance(S)
                        return _linear(self.out_proj, res.y.reshape(B, S, -1))
            qkv, z, b, a = fused_in(inputs)
            if (S > 1 and getattr(self, "_mtplx_gdn_rows", None)) or (
                B > 1 and getattr(self, "_mtplx_gdn_rows_batched", None)
            ):
                # Launch cut gdn_rows (class A, proved on this layer's own
                # weights at install): the conv, both gates, the recurrence,
                # the norm and the output gate of single- or multi-stream rows
                # in one launch, reading strided fused-projection views in place.
                from mtplx.kernels import gdn_rows_fused

                served = gdn_rows_fused.forward(self, inputs, qkv, z, a, b, mask, cache)
                if served is not None:
                    return served
            z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
        else:
            qkv = _linear(self.in_proj_qkv, inputs)
            z = _linear(self.in_proj_z, inputs).reshape(
                B, S, self.num_v_heads, self.head_v_dim
            )
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)
            prev_keep = _DEFERRED_GDN_PREV_KEEP.get()
            if (
                prev_keep is not None
                and B == 1
                and S > 1
                and cache is not None
                and mask is None
                and not self.training
            ):
                prev_cap = getattr(cache, "_mtplx_deferred_prev", None)
                if prev_cap is not None and cache[0] is not None and cache[1] is not None:
                    from mtplx.kernels import gdn_deferred_verify

                    if gdn_deferred_verify.geometry_supported(
                        self.num_v_heads, self.num_k_heads, self.head_v_dim
                    ):
                        res = gdn_deferred_verify.deferred_gdn_verify_step(
                            cache[1],
                            cache[0],
                            prev_cap,
                            prev_keep,
                            cur_qkv=qkv,
                            cur_z=z,
                            cur_a=a,
                            cur_b=b,
                            conv_w=self.conv1d.weight,
                            A_log=self.A_log,
                            dt_bias=self.dt_bias,
                            norm_w=self.norm.weight,
                            eps=float(self.norm.eps),
                            output_gate_type=getattr(
                                self, "output_gate_type", "sigmoid"
                            ),
                            emit_spec_state=False,
                        )
                        cache[0] = res.committed_conv_state
                        cache[1] = res.committed_state
                        if _VERIFY_CAPTURE.get():
                            cache._mtplx_verify_rows = (
                                res.capture.qkv,
                                res.capture.k,
                                res.capture.k,
                                res.capture.v,
                                res.capture.a,
                                res.capture.b,
                            )
                        cache.advance(S)
                        return _linear(self.out_proj, res.y.reshape(B, S, -1))

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        # The pre-conv stream [conv tail, this forward's rows]: built by the
        # stock branch below, and only on demand by a boundary capture when a
        # fused branch served the conv.
        conv_input = None
        if self._fused_step_applies(B, S, mask, cache):
            # One-dispatch GDN step: conv+silu+l2norm + g/beta + delta +
            # gated norm in a single kernel between the two library GEMVs.
            # Verify rows (S>1) never take this branch, so capture-commit's
            # stash contract below is untouched.
            from mtplx.kernels.gdn_step_fused import fused_gdn_step

            y, new_conv, new_delta = fused_gdn_step(
                qkv.reshape(-1),
                z.reshape(-1),
                a.reshape(-1),
                b.reshape(-1),
                conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                cache[1],
                self.norm.weight,
                num_k_heads=self.num_k_heads,
                output_gate_type=self.output_gate_type,
            )
            cache[0] = new_conv.reshape(B, self.conv_kernel_size - 1, self.conv_dim)
            cache[1] = new_delta.reshape(
                B, self.num_v_heads, self.head_v_dim, self.head_k_dim
            )
            cache.advance(S)
            return _linear(self.out_proj, y.reshape(B, S, -1))
        if self._fused_conv_norm_applies(B, S, mask, cache):
            from mtplx.kernels.gdn_conv_norm import fused_gdn_conv_norm

            q_f, k_f, v_f, new_state = fused_gdn_conv_norm(
                qkv.reshape(-1),
                conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                self.conv1d.weight,
                key_dim=self.key_dim,
                head_dim=self.head_k_dim,
            )
            cache[0] = new_state.reshape(B, self.conv_kernel_size - 1, self.conv_dim)
            q = q_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            k = k_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            v = v_f.reshape(B, S, self.num_v_heads, self.head_v_dim)
            state = cache[1] if cache else None
        elif self._fused_conv_norm_rows_applies(B, S, mask, cache):
            from mtplx.kernels import gdn_conv_norm, launch_cuts

            if launch_cuts.serves("gdn_qkv_view"):
                # The rows as the fused projection wrote them (a column slice,
                # not contiguous at more than one row): read in place, no
                # flattening copy.  Same kernel arithmetic, same bits.
                launch_cuts.engaged("gdn_qkv_view")
                q_f, k_f, v_f, new_state = gdn_conv_norm.fused_gdn_conv_norm_rows(
                    qkv.squeeze(0),
                    conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                    self.conv1d.weight,
                    in_place=True,
                    key_dim=self.key_dim,
                    head_dim=self.head_k_dim,
                )
            else:
                q_f, k_f, v_f, new_state = gdn_conv_norm.fused_gdn_conv_norm_rows(
                    qkv.reshape(S, -1),
                    conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                    self.conv1d.weight,
                    key_dim=self.key_dim,
                    head_dim=self.head_k_dim,
                )
            cache[0] = new_state.reshape(B, self.conv_kernel_size - 1, self.conv_dim)
            q = q_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            k = k_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            v = v_f.reshape(B, S, self.num_v_heads, self.head_v_dim)
            state = cache[1] if cache else None
        elif self._prefill_prework_applies(B, S, mask, cache, qkv, conv_state):
            # Prefill width: conv + silu + q/k l2norm as one kernel over the
            # q|k|v stream, bit-identical to the chain below
            # (mtplx.kernels.gdn_prefill_prework).  The pre-conv stream is
            # never built; a boundary capture builds it on demand.
            from mtplx.kernels.gdn_prefill_prework import gdn_prefill_prework

            q, k, v = gdn_prefill_prework(
                qkv,
                conv_state,
                self.conv1d.weight,
                self.head_k_dim**-0.5,
                key_dim=self.key_dim,
                head_dim=self.head_k_dim,
            )
            if cache is not None:
                # The last kernel - 1 rows of [conv_state, qkv].
                cache[0] = mx.contiguous(qkv[:, -(self.conv_kernel_size - 1) :, :])
            state = cache[1] if cache else None
        else:
            conv_input = mx.concatenate([conv_state, qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                if cache.lengths is not None:
                    ends = mx.clip(cache.lengths, 0, S)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            conv_out = nn.silu(self.conv1d(conv_input))

            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                    [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                    [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                )
            ]

            state = cache[1] if cache else None
            inv_scale = k.shape[-1] ** -0.5

            def _l2norm(x: mx.array) -> mx.array:
                xf = x.astype(mx.float32)
                return (
                    xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)
                ).astype(x.dtype)

            q = inv_scale * _l2norm(q)
            k = _l2norm(k)

        if cache is not None and _VERIFY_CAPTURE.get():
            # Family capture-commit: retain the exact rows gated_delta_update
            # consumed (plus the pre-conv stream for the conv-state tail) so a
            # rejected speculative window commits by replaying ONLY this
            # recurrence from the pre-verify state — no trunk re-forward.
            # These references are already materialized by this forward; at
            # mx.compile trace time they are tracers the compiled step
            # surfaces as extra outputs.
            cache._mtplx_verify_rows = (qkv, q, k, v, a, b)

        capture_at = _boundary_capture_offsets(S, B, cache, mask)
        if capture_at:
            # Same recurrence, run in segments: the state after row p - 1 is
            # the boundary at p. The conv tail at p is the last kernel - 1
            # rows of the pre-conv stream before p. The stock branch already
            # built that stream; a second concatenate would be a second copy
            # of the chunk's widest GDN tensor.
            n_keep = self.conv_kernel_size - 1
            conv_stream = (
                conv_input
                if conv_input is not None
                else mx.concatenate([conv_state, qkv], axis=1)
            )
            pieces = []
            seg_start = 0
            for edge in (*capture_at, S):
                piece, state = gated_delta_update(
                    q[:, seg_start:edge],
                    k[:, seg_start:edge],
                    v[:, seg_start:edge],
                    a[:, seg_start:edge],
                    b[:, seg_start:edge],
                    self.A_log,
                    self.dt_bias,
                    state,
                    None,
                    use_kernel=not self.training,
                )
                pieces.append(piece)
                if edge < S:
                    _record_boundary_capture(
                        cache,
                        edge,
                        "gdn",
                        (mx.contiguous(conv_stream[:, edge : edge + n_keep, :]), state),
                    )
                seg_start = edge
            out = mx.concatenate(pieces, axis=1)
        else:
            out, state = gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                use_kernel=not self.training,
            )

        if cache is not None:
            cache[1] = state
            cache.advance(S)

        if self._fused_out_applies(B, S):
            from mtplx.kernels.gdn_out_fused import fused_gdn_out

            proj = self.out_proj
            y = fused_gdn_out(
                out.reshape(-1),
                z.reshape(-1),
                self.norm.weight,
                proj.weight,
                proj.scales,
                proj.biases,
                group_size=int(proj.group_size),
                output_gate_type=self.output_gate_type,
            )
            return y.reshape(B, S, -1)

        out = self.norm(out, z)
        return _linear(self.out_proj, out.reshape(B, S, -1))

    def _run_recurrence_from_projs(
        self,
        qkv: mx.array,
        b: mx.array,
        a: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
    ) -> mx.array:
        """Per-request conv1d + L2-norm + GDN recurrence on pre-projected ``qkv/b/a``."""
        from mtplx.kernels.gdn_recurrence_wide import gated_delta_update

        B, S, _ = qkv.shape
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=qkv.dtype
            )
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = None
        if self._fused_conv_norm_applies(B, S, mask, cache):
            from mtplx.kernels.gdn_conv_norm import fused_gdn_conv_norm

            q_f, k_f, v_f, new_state = fused_gdn_conv_norm(
                qkv.reshape(-1),
                conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                self.conv1d.weight,
                key_dim=self.key_dim,
                head_dim=self.head_k_dim,
            )
            cache[0] = new_state.reshape(B, self.conv_kernel_size - 1, self.conv_dim)
            q = q_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            k = k_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            v = v_f.reshape(B, S, self.num_v_heads, self.head_v_dim)
            state = cache[1] if cache else None
        elif self._fused_conv_norm_rows_applies(B, S, mask, cache):
            from mtplx.kernels import gdn_conv_norm

            q_f, k_f, v_f, new_state = gdn_conv_norm.fused_gdn_conv_norm_rows(
                qkv.reshape(S, -1),
                conv_state.reshape(self.conv_kernel_size - 1, self.conv_dim),
                self.conv1d.weight,
                key_dim=self.key_dim,
                head_dim=self.head_k_dim,
            )
            cache[0] = new_state.reshape(B, self.conv_kernel_size - 1, self.conv_dim)
            q = q_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            k = k_f.reshape(B, S, self.num_k_heads, self.head_k_dim)
            v = v_f.reshape(B, S, self.num_v_heads, self.head_v_dim)
            state = cache[1] if cache else None
        elif self._prefill_prework_applies(B, S, mask, cache, qkv, conv_state):
            from mtplx.kernels.gdn_prefill_prework import gdn_prefill_prework

            q, k, v = gdn_prefill_prework(
                qkv,
                conv_state,
                self.conv1d.weight,
                self.head_k_dim**-0.5,
                key_dim=self.key_dim,
                head_dim=self.head_k_dim,
            )
            if cache is not None:
                cache[0] = mx.contiguous(qkv[:, -(self.conv_kernel_size - 1) :, :])
            state = cache[1] if cache else None
        else:
            conv_input = mx.concatenate([conv_state, qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                if cache.lengths is not None:
                    ends = mx.clip(cache.lengths, 0, S)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            conv_out = nn.silu(self.conv1d(conv_input))
            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                    [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                    [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                )
            ]
            state = cache[1] if cache else None
            inv_scale = k.shape[-1] ** -0.5

            def _l2norm(x: mx.array) -> mx.array:
                xf = x.astype(mx.float32)
                return (
                    xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)
                ).astype(x.dtype)

            q = inv_scale * _l2norm(q)
            k = _l2norm(k)

        capture_at = _boundary_capture_offsets(S, B, cache, mask)
        if capture_at:
            n_keep = self.conv_kernel_size - 1
            conv_stream = (
                conv_input
                if conv_input is not None
                else mx.concatenate([conv_state, qkv], axis=1)
            )
            pieces = []
            seg_start = 0
            for edge in (*capture_at, S):
                piece, state = gated_delta_update(
                    q[:, seg_start:edge],
                    k[:, seg_start:edge],
                    v[:, seg_start:edge],
                    a[:, seg_start:edge],
                    b[:, seg_start:edge],
                    self.A_log,
                    self.dt_bias,
                    state,
                    None,
                    use_kernel=not self.training,
                )
                pieces.append(piece)
                if edge < S:
                    _record_boundary_capture(
                        cache,
                        edge,
                        "gdn",
                        (mx.contiguous(conv_stream[:, edge : edge + n_keep, :]), state),
                    )
                seg_start = edge
            out = mx.concatenate(pieces, axis=1)
        else:
            out, state = gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                use_kernel=not self.training,
            )

        if cache is not None:
            cache[1] = state
            cache.advance(S)
        return out

    def forward_packed(
        self,
        inputs: mx.array,
        spans: Sequence[tuple[int, int]],
        caches: Sequence[Optional[Any]],
    ) -> mx.array:
        """Packed multi-request GDN: 1x shared input/output GEMMs, per-span recurrence."""
        B, T_total, _ = inputs.shape
        if B != 1:
            raise ValueError(f"GatedDeltaNet.forward_packed expects B=1 packed sequence, got B={B}")
        fused_in = getattr(self, "in_proj_fused", None)
        if fused_in is not None:
            qkv_all, z_all, b_all, a_all = fused_in(inputs)
            z_all = z_all.reshape(1, T_total, self.num_v_heads, self.head_v_dim)
        else:
            qkv_all = _linear(self.in_proj_qkv, inputs)
            z_all = _linear(self.in_proj_z, inputs).reshape(
                1, T_total, self.num_v_heads, self.head_v_dim
            )
            b_all = self.in_proj_b(inputs)
            a_all = self.in_proj_a(inputs)

        out_parts: list[mx.array] = []
        capture = _PACKED_CAPTURE.get() or ((),) * len(spans)
        for (s_r, e_r), c_r, offsets in zip(spans, caches, capture):
            with boundary_capture_scope(offsets):
                out_r = self._run_recurrence_from_projs(
                    qkv_all[:, s_r:e_r, :],
                    b_all[:, s_r:e_r, :],
                    a_all[:, s_r:e_r, :],
                    None,
                    c_r,
                )
            out_parts.append(out_r)
        out_all = out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=1)
        out_all = self.norm(out_all, z_all)
        return _linear(self.out_proj, out_all.reshape(1, T_total, -1))

    def _fused_conv_norm_applies(self, B, S, mask, cache) -> bool:
        if B != 1 or S != 1 or mask is not None or cache is None:
            return False
        if not _fused_gdn_conv_norm_enabled() or self.training:
            return False
        if getattr(cache, "lengths", None) is not None:
            return False
        if getattr(self.conv1d, "bias", None) is not None:
            return False
        from mtplx.kernels.gdn_conv_norm import (
            device_supports_gdn_conv_norm,
            gdn_conv_norm_supported,
        )

        if self.head_k_dim != self.head_v_dim or not gdn_conv_norm_supported(
            self.conv_dim, self.key_dim, self.head_k_dim, self.conv_kernel_size
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"gdn_conv_norm declined C={self.conv_dim}, QK={self.key_dim}, "
                f"Dk={self.head_k_dim}, Dv={self.head_v_dim}, K={self.conv_kernel_size}",
            )
            return False
        return device_supports_gdn_conv_norm(self.conv1d.weight.dtype)

    def _prefill_prework_applies(self, B, S, mask, cache, qkv, conv_state) -> bool:
        if B != 1 or S < _GDN_PREFILL_PREWORK_MIN_ROWS or mask is not None:
            return False
        if self.training or not _gdn_prefill_prework_enabled():
            return False
        if current_attention_phase() != "prefill" or _VERIFY_CAPTURE.get():
            return False
        if cache is not None and getattr(cache, "lengths", None) is not None:
            return False
        if getattr(self.conv1d, "bias", None) is not None:
            return False
        from mtplx.kernels.gdn_prefill_prework import (
            prework_eligible,
            prework_geometry_supported,
        )

        if self.head_k_dim != self.head_v_dim or not prework_geometry_supported(
            self.conv_dim, self.key_dim, self.head_k_dim, self.conv_kernel_size
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"gdn_prefill_prework declined C={self.conv_dim}, QK={self.key_dim}, "
                f"Dk={self.head_k_dim}, Dv={self.head_v_dim}, K={self.conv_kernel_size}",
            )
            return False
        return prework_eligible(
            qkv,
            conv_state,
            self.conv1d.weight,
            key_dim=self.key_dim,
            head_dim=self.head_k_dim,
        )

    def _fused_conv_norm_rows_applies(self, B, S, mask, cache) -> bool:
        if (
            B != 1
            or S < 2
            or S > _fused_conv_norm_rows_max_s()
            or mask is not None
            or cache is None
        ):
            return False
        if not _fused_conv_norm_rows_enabled() or self.training:
            return False
        if getattr(cache, "lengths", None) is not None:
            return False
        if getattr(self.conv1d, "bias", None) is not None:
            return False
        from mtplx.kernels.gdn_conv_norm import (
            device_supports_gdn_conv_norm_rows,
            gdn_conv_norm_supported,
        )

        if self.head_k_dim != self.head_v_dim or not gdn_conv_norm_supported(
            self.conv_dim, self.key_dim, self.head_k_dim, self.conv_kernel_size
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"gdn_conv_norm_rows declined C={self.conv_dim}, QK={self.key_dim}, "
                f"Dk={self.head_k_dim}, Dv={self.head_v_dim}, K={self.conv_kernel_size}",
            )
            return False
        return device_supports_gdn_conv_norm_rows(self.conv1d.weight.dtype)

    def _fused_step_applies(self, B, S, mask, cache) -> bool:
        if B != 1 or S != 1 or mask is not None or cache is None:
            return False
        if not _fused_gdn_step_enabled() or self.training:
            return False
        if _VERIFY_CAPTURE.get():
            return False
        if getattr(cache, "lengths", None) is not None:
            return False
        if cache[1] is None or cache[1].dtype != mx.float32:
            return False
        if getattr(self.conv1d, "bias", None) is not None:
            return False
        if not isinstance(self.norm, (SigmoidRMSNormGated, SiLURMSNormGated)):
            return False
        from mtplx.kernels.gdn_step_fused import gdn_step_supported

        if self.head_k_dim != self.head_v_dim or not gdn_step_supported(
            self.conv_dim,
            self.key_dim,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.conv_kernel_size,
            output_gate_type=self.output_gate_type,
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"gdn_step_fused declined C={self.conv_dim}, Hk={self.num_k_heads}, "
                f"Hv={self.num_v_heads}, Dk={self.head_k_dim}, Dv={self.head_v_dim}, "
                f"gate={self.output_gate_type}",
            )
            return False
        return True

    def _fused_out_applies(self, B: int, S: int) -> bool:
        if B * S != 1 or not _fused_gdn_out_enabled():
            return False
        if not isinstance(self.norm, (SigmoidRMSNormGated, SiLURMSNormGated)):
            return False
        proj = self.out_proj
        bits = getattr(proj, "bits", None)
        gs = getattr(proj, "group_size", None)
        weight = getattr(proj, "weight", None)
        if bits != 4 or gs is None or weight is None or weight.dtype != mx.uint32:
            return False
        from mtplx.kernels.gdn_out_fused import gdn_out_supported

        if not gdn_out_supported(
            self.num_v_heads,
            self.head_v_dim,
            int(weight.shape[0]),
            group_size=int(gs),
            bits=4,
            output_gate_type=self.output_gate_type,
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"gdn_out_fused declined Hv={self.num_v_heads}, Dv={self.head_v_dim}, "
                f"Dmodel={int(weight.shape[0])}, gs={int(gs)}, gate={self.output_gate_type}",
            )
            return False
        return True

    def _tree_causal_conv1d(
        self,
        qkv: mx.array,
        conv_state: mx.array,
        parents: Sequence[int],
    ) -> mx.array:
        """Exact ancestor-chain causal depthwise conv1d over tree nodes (zero sibling bleed)."""
        B, W, C = (int(d) for d in qkv.shape)
        K = int(self.conv_kernel_size)
        n_keep = K - 1
        # Concatenate [conv_state (n_keep rows), qkv (W rows)] -> index table [B, n_keep + W, C].
        stream = mx.concatenate([conv_state, qkv], axis=1)
        idx_rows: list[list[int]] = []
        for w in range(W):
            chain: list[int] = []
            cur = w
            seen: set[int] = set()
            while 0 <= cur < W and cur not in seen and len(chain) < K:
                seen.add(cur)
                chain.append(n_keep + cur)
                p = int(parents[cur])
                if p < 0:
                    break
                cur = p
            chain.reverse()
            pad_len = K - len(chain)
            prefix = list(range(n_keep - pad_len, n_keep)) if pad_len > 0 else []
            idx_rows.append(prefix + chain)
        gather_idx = mx.array(idx_rows, dtype=mx.int32).reshape(-1)
        windows = mx.take(stream, gather_idx, axis=1).reshape(B, W, K, C)
        # MLX nn.Conv1d stores depthwise weight as [C, K, 1] -> transpose to [1, 1, K, C].
        w_conv = self.conv1d.weight.reshape(C, K).T[None, None, :, :]
        conv_out = (windows.astype(mx.float32) * w_conv.astype(mx.float32)).sum(axis=2)
        if getattr(self.conv1d, "bias", None) is not None:
            conv_out = conv_out + self.conv1d.bias.astype(mx.float32)
        return nn.silu(conv_out).astype(qkv.dtype)

    def verify_tree(
        self,
        inputs: mx.array,
        parent_idx: Optional[Sequence[int] | mx.array] = None,
        *,
        cache: Optional[Any] = None,
        conv_state: Optional[mx.array] = None,
        delta_state: Optional[mx.array] = None,
        split_k: Optional[int] = None,
        force_simd: Optional[bool] = None,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Non-destructive speculative tree/chain verification for GatedDeltaNet.

        Runs single-dispatch pure-Metal ``mtplx_gdn_tree_step`` (Class C) on GPU
        across both chains (``W=1..16``) and arbitrary branching trees
        (``parent_idx[W]``), never mutating ``cache`` so rejected branches
        cannot bleed into recurrent state. Returns ``(out, commit_payload)``;
        hand ``commit_payload`` to :meth:`commit_tree_path` once the accepted
        path is chosen.
        """
        from mtplx.kernels.v3_gdn_tree import (
            gdn_compute_decay_beta,
            gdn_tree_supported,
            gdn_tree_verify_gated,
        )

        B, W, _ = (int(d) for d in inputs.shape)
        if parent_idx is None:
            parents = [w - 1 for w in range(W)]
        elif isinstance(parent_idx, mx.array):
            parents = [int(x) for x in parent_idx.reshape(-1).tolist()]
        else:
            parents = [int(x) for x in parent_idx]
        if len(parents) != W:
            raise ValueError(f"parent_idx length {len(parents)} != W={W}")

        fused_in = getattr(self, "in_proj_fused", None)
        if fused_in is not None:
            qkv, z, b, a = fused_in(inputs)
            z = z.reshape(B, W, self.num_v_heads, self.head_v_dim)
        else:
            qkv = _linear(self.in_proj_qkv, inputs)
            z = _linear(self.in_proj_z, inputs).reshape(
                B, W, self.num_v_heads, self.head_v_dim
            )
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)

        if conv_state is None:
            if cache is not None and cache[0] is not None:
                conv_state = cache[0]
            else:
                conv_state = mx.zeros(
                    (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
                )
        if delta_state is None:
            if cache is not None and cache[1] is not None:
                delta_state = cache[1]
            else:
                delta_state = mx.zeros(
                    (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                    dtype=mx.float32,
                )

        conv_out = self._tree_causal_conv1d(qkv, conv_state, parents)
        q, k, v = [
            t.reshape(B, W, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        inv_scale = self.head_k_dim**-0.5

        def _l2norm(x: mx.array) -> mx.array:
            xf = x.astype(mx.float32)
            return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)).astype(
                x.dtype
            )

        q = inv_scale * _l2norm(q)
        k = _l2norm(k)

        use_v3 = (
            _v3_gdn_tree_enabled()
            and not self.training
            and _is_gpu_metal_context()
            and gdn_tree_supported(
                num_heads=self.num_v_heads,
                num_k_heads=self.num_k_heads,
                dv=self.head_v_dim,
                dk=self.head_k_dim,
                num_nodes=W,
            )
        )
        if use_v3:
            _v3_route_count("gdn_v3_tree_verify")
            gated, decay, beta = gdn_tree_verify_gated(
                delta_state,
                q,
                k,
                v,
                a,
                b,
                z,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                parents,
                output_gate_type=self.output_gate_type,
                rms_norm_eps=self.layer_norm_epsilon,
                scale_q=False,
                split_k=split_k,
                force_simd=force_simd,
            )
        else:
            if _is_gpu_metal_context():
                _v3_route_count("gdn_v3_fallback")
                _note_demotion(
                    "qwen4_kernel_capability_fallback",
                    f"v3_gdn_tree_verify declined Hv={self.num_v_heads}, "
                    f"Hk={self.num_k_heads}, Dv={self.head_v_dim}, "
                    f"Dk={self.head_k_dim}, W={W}",
                )
            decay, beta = gdn_compute_decay_beta(a, b, self.A_log, self.dt_bias)
            # Exact ancestor-wise recurrence reference (CPU or declined GPU shape).
            repeat = self.num_v_heads // self.num_k_heads
            q_exp = mx.repeat(q.astype(mx.float32), repeat, axis=2) if repeat > 1 else q.astype(mx.float32)
            k_exp = mx.repeat(k.astype(mx.float32), repeat, axis=2) if repeat > 1 else k.astype(mx.float32)
            v_f32 = v.astype(mx.float32)
            node_states: list[mx.array] = []
            node_outs: list[mx.array] = []
            for w in range(W):
                p = parents[w]
                s_prev = delta_state.astype(mx.float32) if p < 0 else node_states[p]
                s_dec = s_prev * decay[:, w, :, None, None]
                k_w = k_exp[:, w, :, None, :]
                kv_mem = (s_dec * k_w).sum(axis=-1)
                delta_w = (v_f32[:, w] - kv_mem) * beta[:, w, :, None]
                s_new = s_dec + delta_w[..., None] * k_w
                q_w = q_exp[:, w, :, None, :]
                y_w = (s_new * q_w).sum(axis=-1)
                node_states.append(s_new)
                node_outs.append(y_w)
            y_all = mx.stack(node_outs, axis=1)
            gated = self.norm(y_all.astype(z.dtype), z)

        out = _linear(self.out_proj, gated.reshape(B, W, -1))
        payload = {
            "qkv": qkv,
            "k": k,
            "v": v,
            "decay": decay,
            "beta": beta,
            "conv_state": conv_state,
            "delta_state": delta_state,
            "parent_idx": parents,
        }
        return out, payload

    def commit_tree_path(
        self,
        commit_payload: dict[str, Any],
        accepted_row_ids: Sequence[int] | mx.array,
        *,
        cache: Optional[Any] = None,
    ) -> tuple[mx.array, mx.array]:
        """Advance GDN ``(conv_state, delta_state)`` strictly along ``accepted_row_ids``.

        Guarantees zero rejected-branch bleed: when no rows are accepted
        (empty or all ``-1``), returns the exact pre-verify ``(conv_state,
        delta_state)`` bit-identically.
        """
        from mtplx.kernels.v3_gdn_tree import gdn_commit_path, gdn_tree_supported

        qkv = commit_payload["qkv"]
        k = commit_payload["k"]
        v = commit_payload["v"]
        decay = commit_payload["decay"]
        beta = commit_payload["beta"]
        conv_pre = commit_payload["conv_state"]
        s_base = commit_payload["delta_state"]
        B, W = int(qkv.shape[0]), int(qkv.shape[1])

        if isinstance(accepted_row_ids, mx.array):
            raw_ids = [int(x) for x in accepted_row_ids.reshape(-1).tolist()]
        else:
            raw_ids = [int(x) for x in accepted_row_ids]
        valid_ids = [idx for idx in raw_ids if idx >= 0]
        n_acc = len(valid_ids)
        for idx in valid_ids:
            if idx >= W:
                raise IndexError(
                    f"accepted_row_id {idx} out of bounds for tree width W={W}"
                )

        if n_acc == 0:
            conv_tail = conv_pre
            s_out = s_base
        else:
            idx_arr = mx.array(valid_ids, dtype=mx.int32)
            sel_qkv = mx.take(qkv, idx_arr, axis=1)
            conv_stream = mx.concatenate([conv_pre, sel_qkv], axis=1)
            conv_tail = mx.contiguous(conv_stream[:, -(self.conv_kernel_size - 1) :, :])

            use_v3 = (
                _v3_gdn_tree_enabled()
                and not self.training
                and _is_gpu_metal_context()
                and gdn_tree_supported(
                    num_heads=self.num_v_heads,
                    num_k_heads=self.num_k_heads,
                    dv=self.head_v_dim,
                    dk=self.head_k_dim,
                    num_nodes=W,
                )
            )
            if use_v3:
                _v3_route_count("gdn_v3_commit_path")
                acc_batch = [valid_ids for _ in range(B)]
                s_out = gdn_commit_path(
                    s_base,
                    k,
                    v,
                    decay,
                    beta,
                    acc_batch,
                    n_acc,
                )
            else:
                if _is_gpu_metal_context():
                    _v3_route_count("gdn_v3_fallback")
                    _note_demotion(
                        "qwen4_kernel_capability_fallback",
                        f"v3_gdn_commit_path declined Hv={self.num_v_heads}, "
                        f"Hk={self.num_k_heads}, Dv={self.head_v_dim}, "
                        f"Dk={self.head_k_dim}, W={W}",
                    )
                repeat = self.num_v_heads // self.num_k_heads
                k_exp = mx.repeat(k.astype(mx.float32), repeat, axis=2) if repeat > 1 else k.astype(mx.float32)
                v_f32 = v.astype(mx.float32)
                s_cur = s_base.astype(mx.float32)
                for row_id in valid_ids:
                    s_dec = s_cur * decay[:, row_id, :, None, None]
                    k_w = k_exp[:, row_id, :, None, :]
                    kv_mem = (s_dec * k_w).sum(axis=-1)
                    delta_w = (v_f32[:, row_id] - kv_mem) * beta[:, row_id, :, None]
                    s_cur = s_dec + delta_w[..., None] * k_w
                s_out = s_cur

        if cache is not None:
            cache[0] = conv_tail
            cache[1] = s_out
            if n_acc > 0:
                cache.advance(n_acc)
        return conv_tail, s_out


@mx.compile
def _verify_inject(logits: mx.array, hc_count: int) -> mx.array:
    # The inject gate as the compiled verifier computes it. Inside a verify
    # trace the divide, the sigmoid and the multiply fuse into one kernel,
    # and MLX 0.32.2's fused sigmoid (fast exp) differs from its standalone
    # kernel (precise exp) at some inputs, in bfloat16 at -6.84375 after the
    # divide. The eager verify forward runs this same fused expression, the
    # contract mtplx/attention_math.py sets for the attention output gate.
    return 2.0 * mx.sigmoid(logits / hc_count)


@mx.compile
def _verify_silu_div(logits: mx.array, hc_count: int) -> mx.array:
    # Fuses divide + sigmoid + multiply into one dispatch for eager
    # decode_verify fallback reads (e.g. M=16 block-drafter verify or non-wide
    # GPUs), matching the compiled verifier's exact fast-exp SiLU lowering.
    return nn.silu(logits / hc_count)


def _deferred_combine_enabled() -> bool:
    from mtplx.kernels.qwen4_m4_stage3 import deferred_combine_enabled

    return deferred_combine_enabled()


def _record_deferred_combine_event(key: str) -> None:
    from mtplx.kernels.qwen4_m4_stage3 import record_deferred_combine_event

    record_deferred_combine_event(key)


class GatedResidual(nn.Module):
    """The Gated Residual read/write mixer (hyper-connections)."""

    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_hidden, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(hc_hidden, self.hc_count, bias=False)
        # The one-row read kernels have these three sizes compiled in (the
        # prefill reads check an owner themselves and are asked every time);
        # asked once, here: a module of other sizes is counted and keeps its chain.
        self._stream_kernels_fit = _fences.STREAM_KERNELS.admits(
            width=args.hidden_size, streams=args.hc_count, stream_rank=args.hc_lowrank
        )

    def _fused_read_applies(self, hyper_input: mx.array) -> bool:
        if not _fused_hc_enabled():
            return False
        rows = 1
        for s in hyper_input.shape[:-1]:
            rows *= s
        if not (1 <= rows <= 8):
            return False
        down = self.input_mix_weight_down
        if hasattr(down, "scales") or down.weight.dtype != hyper_input.dtype:
            return False
        from mtplx.kernels.hyper_connection import hyper_read_supported

        elem_bytes = 2 if hyper_input.dtype in (mx.bfloat16, mx.float16) else 4
        lowrank = int(down.weight.shape[0])
        if not hyper_read_supported(
            self.hc_count, self.hidden_size, lowrank, elem_bytes=elem_bytes
        ):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"hyper_connection declined hc={self.hc_count}, D={self.hidden_size}, "
                f"R={lowrank}, elem_bytes={elem_bytes}",
            )
            return False
        return True

    def _v3_read_applies(self, hyper_input: mx.array) -> bool:
        if not _fused_hc_v3_enabled():
            return False
        if "block_inject_weight" not in self:
            return False
        if hasattr(self.input_mix_weight_down, "scales"):
            return False
        rows = 1
        for s in hyper_input.shape[:-1]:
            rows *= s
        if rows != 1:
            return False
        from mtplx.kernels.hyper_connection_v3 import (
            device_supports_hyper_v3,
            hyper_v3_supported,
            prepare_v3_pack,
        )

        lowrank = int(self.input_mix_weight_down.weight.shape[0])
        if not hyper_v3_supported(self.hc_count, self.hidden_size, lowrank):
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"hyper_connection_v3 declined hc={self.hc_count}, D={self.hidden_size}, "
                f"R={lowrank}",
            )
            return False
        # G14 device gate before paying for the pack (issue #400).
        if not device_supports_hyper_v3():
            return False
        if getattr(self, "_v3_pack", None) is None:
            self._v3_pack = prepare_v3_pack(self)
        return True

    def _r09_read_applies(self, hyper_input: mx.array, pending=None) -> bool:
        # R09: the same gate as v3 (one row, v3 pack), half-width stream, and
        # a pending write of the stream dtype and of one row.
        if hyper_input.dtype not in (mx.bfloat16, mx.float16):
            return False
        if self.hidden_size % 256 or self.hc_norm.eps != 1e-6:
            return False
        if self.hc_norm.weight.shape != (self.hc_count * self.hidden_size,):
            return False
        if pending is not None:
            block_out, inject = pending
            if block_out.dtype != hyper_input.dtype or inject.dtype != hyper_input.dtype:
                return False
            if block_out.size != self.hidden_size or inject.size != self.hc_count:
                return False
        return self._v3_read_applies(hyper_input)

    def _r10_rows_read_applies(self, hyper_input: mx.array, pending=None) -> bool:
        # R10: the v3 gate without its one-row rule. Verify phase only, 2 to 4
        # rows, half-width stream, a pending write of the stream dtype.
        if current_attention_phase() != "decode_verify":
            return False
        if hyper_input.dtype not in (mx.bfloat16, mx.float16):
            return False
        if self.hidden_size % 256 or self.hc_norm.eps != 1e-6:
            return False
        if self.hc_norm.weight.shape != (self.hc_count * self.hidden_size,):
            return False
        lead = tuple(hyper_input.shape[:-1])
        rows = 1
        for s in lead:
            rows *= s
        if not 2 <= rows <= 4:
            return False
        if pending is not None:
            block_out, inject = pending
            if block_out.dtype != hyper_input.dtype or inject.dtype != hyper_input.dtype:
                return False
            if tuple(block_out.shape) != lead + (self.hidden_size,):
                return False
            if tuple(inject.shape) != lead + (self.hc_count,):
                return False
        if not _fused_hc_v3_enabled() or "block_inject_weight" not in self:
            return False
        down = self.input_mix_weight_down
        if hasattr(down, "scales"):
            return False
        lowrank = int(down.weight.shape[0])
        from mtplx.kernels.hyper_connection_v3 import (
            device_supports_hyper_v3,
            hyper_v3_supported,
            prepare_v3_pack,
        )

        if not hyper_v3_supported(self.hc_count, self.hidden_size, lowrank):
            return False
        # Same call as _v3_read_applies, so the three gates share one cache entry.
        if not device_supports_hyper_v3():
            return False
        if getattr(self, "_v3_pack", None) is None:
            self._v3_pack = prepare_v3_pack(self)
        return True

    def _v3_pending_read(self, hyper_input: mx.array, pending):
        """The one-row read with the pending write inside it (launch cut
        hc_v3_pending, class A), or None when the write runs first."""

        from mtplx.kernels import hyper_connection_v3 as v3
        from mtplx.kernels import launch_cuts

        block_out, inject = pending
        dtype = hyper_input.dtype
        if hyper_input.size != self.hc_count * self.hidden_size or not _fused_hc_v3_enabled():
            return None
        if not launch_cuts.requested(v3.PENDING_CUT):
            return None
        if block_out.dtype != dtype or inject.dtype != dtype or self.hc_norm.weight.dtype != dtype:
            # A block output of another element type promotes the stock write.
            return None
        if block_out.size != self.hidden_size or inject.size != self.hc_count:
            return None
        if not self._v3_read_applies(hyper_input) or not launch_cuts.serves(v3.PENDING_CUT):
            return None
        mixed, inject_out, written = v3.fused_hyper_read_v3_pending(
            hyper_input.reshape(-1),
            self.hc_norm.weight,
            self._v3_pack,
            block_out.reshape(-1),
            inject.reshape(-1),
        )
        launch_cuts.engaged(v3.PENDING_CUT)
        lead = hyper_input.shape[:-1]
        return (
            mixed.reshape(*lead, self.hidden_size),
            written.reshape(hyper_input.shape),
            inject_out.reshape(*lead, self.hc_count),
        )

    def _verify_rows_read_context(self, hyper_input: mx.array, pending=None):
        # The verify-width read (mtplx.kernels.hc_verify_read) reproduces the
        # stock chain bit for bit in the contexts its probes proved on this
        # GPU, each at its own widths: a compiled step body (the fused
        # lowering), the eager verify forward (single-stream and batched B > 1
        # up to 64 rows), and the eager one-row decode forward (whose inject
        # gate is the standalone sigmoid).  Returns the context that serves
        # this call, or None.
        if not hc_verify_read.switched_on():
            return None
        rows = 1
        for s in hyper_input.shape[:-1]:
            rows *= int(s)
        if not hc_verify_read.MIN_ROWS <= rows <= hc_verify_read.MAX_ROWS:
            return None
        context = hc_verify_read.call_context()
        # Unlock hc_verify_read for concurrent batched forwards
        # (B > 1, 2 <= B*S <= EAGER_MAX_ROWS) outside prefill (both decode and
        # decode_verify); rows above EAGER_MAX_ROWS fall back cleanly to stock.
        is_batched_decode_or_verify = (
            hyper_input.ndim >= 3
            and int(hyper_input.shape[0]) > 1
            and 2 <= rows <= hc_verify_read.EAGER_MAX_ROWS
            and current_attention_phase() != "prefill"
        )
        if is_batched_decode_or_verify and context in (None, hc_verify_read.EAGER_PLAIN):
            context = hc_verify_read.EAGER_VERIFY
        if context is None:
            return None
        if context == hc_verify_read.EAGER_PLAIN and rows > 1:
            # The plain inject gate in hc_verify_read.read_rows is a 1-row lowering.
            return None
        if rows == 1 and self._stream_kernels_fit and (_fused_hc_enabled() or _fused_hc_v3_enabled()):
            # The pack's own one-row read keeps one row: it is what ships
            # there.  (A pack its kernels do not fit has none, and takes this
            # read at one row where the probes proved it.)
            return None
        if context != hc_verify_read.COMPILED and _fused_hc_enabled() and rows <= 8:
            # An operator's eager read (1 to 8 rows) keeps its eager calls.
            return None
        return context if self._verify_rows_read_applies(hyper_input, pending, context, rows) else None

    def _verify_rows_read_applies(self, hyper_input: mx.array, pending, context: str, rows: int) -> bool:
        if hc_verify_read.is_probing():
            return False
        if pending is not None:
            # The kernels write the stream in its own dtype. A block output
            # or inject of another dtype promotes the stock write (a float32
            # block output makes a float32 stream), so it keeps that write.
            block_out, inject = pending
            lead = tuple(hyper_input.shape[:-1])
            if block_out.dtype != hyper_input.dtype or inject.dtype != hyper_input.dtype:
                return False
            if tuple(block_out.shape) != lead + (self.hidden_size,):
                return False
            if tuple(inject.shape) != lead + (self.hc_count,):
                return False
        q4_pack = getattr(self, "_q4_verify_pack", None)
        if q4_pack is not None:
            from mtplx.kernels.hc_verify_read_q4 import (
                hc_verify_q4_enabled,
                hc_verify_q4_supported,
            )
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            if smode_nax_verify_active() or hc_verify_q4_enabled():
                down = getattr(self, "input_mix_weight_down", None)
                if down is not None:
                    q4_gs = int(getattr(self, "_q4_verify_group_size", 64))
                    if hc_verify_q4_supported(
                        self.hc_count,
                        self.hidden_size,
                        int(down.weight.shape[0]),
                        rows,
                        hyper_input.dtype,
                        group_size=q4_gs,
                    ):
                        return True
        q8_pack = getattr(self, "_q8_verify_pack", None)
        if q8_pack is not None:
            from mtplx.kernels.hc_verify_read_q8 import (
                hc_verify_q8_requant_enabled,
                hc_verify_q8_supported,
            )

            if hc_verify_read.serves(self, hyper_input.dtype, rows, context, q8=True) or (
                hc_verify_q8_requant_enabled()
                and not getattr(self, "_q8_verify_prequantized", False)
                and hc_verify_read._module_geometry(self) is not None
            ):
                down = getattr(self, "input_mix_weight_down", None)
                if down is not None and hc_verify_q8_supported(
                    self.hc_count,
                    self.hidden_size,
                    int(down.weight.shape[0]),
                    rows,
                    hyper_input.dtype,
                ):
                    return True
        return hc_verify_read.serves(self, hyper_input.dtype, rows, context)

    def _verify_rows_read(self, hyper_input: mx.array, pending, context: str = hc_verify_read.COMPILED):
        lead = hyper_input.shape[:-1]
        rows = 1
        for s in lead:
            rows *= s
        combine = "block_inject_weight" in self
        block_out = inject_in = None
        if pending is not None:
            block_out = pending[0].reshape(rows, self.hidden_size)
            inject_in = pending[1].reshape(rows, self.hc_count)
        q4_pack = getattr(self, "_q4_verify_pack", None)
        if q4_pack is not None:
            from mtplx.kernels.hc_verify_read_q4 import (
                hc_final_mix_q4,
                hc_verify_q4_enabled,
                hc_verify_q4_supported,
                hc_verify_read_q4,
            )
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            if not (smode_nax_verify_active() or hc_verify_q4_enabled()):
                q4_pack = None
        if q4_pack is not None:
            lowrank = int(self.input_mix_weight_down.weight.shape[0])
            q4_gs = int(getattr(self, "_q4_verify_group_size", 64))
            if hc_verify_q4_supported(
                self.hc_count, self.hidden_size, lowrank, rows, hyper_input.dtype, group_size=q4_gs
            ):
                if combine:
                    mixed, written, inject = hc_verify_read_q4(
                        hyper_input.reshape(rows, self.hc_count * self.hidden_size),
                        self.hc_norm.weight,
                        q4_pack,
                        hc=self.hc_count,
                        hidden=self.hidden_size,
                        lowrank=lowrank,
                        eps=self.hc_norm.eps,
                        group_size=q4_gs,
                        pending_block_out=block_out,
                        pending_inject=inject_in,
                    )
                    hc_verify_read.note_engaged(rows, context)
                    return (
                        mixed.reshape(*lead, self.hidden_size),
                        written.reshape(hyper_input.shape),
                        inject.reshape(*lead, self.hc_count),
                    )
                mixed = hc_final_mix_q4(
                    hyper_input.reshape(rows, self.hc_count * self.hidden_size),
                    self.hc_norm.weight,
                    q4_pack,
                    hc=self.hc_count,
                    hidden=self.hidden_size,
                    lowrank=lowrank,
                    eps=self.hc_norm.eps,
                    group_size=q4_gs,
                    pending_block_out=block_out,
                    pending_inject=inject_in,
                )
                hc_verify_read.note_engaged(rows, context)
                return mixed.reshape(*lead, self.hidden_size)
        q8_pack = getattr(self, "_q8_verify_pack", None)
        if q8_pack is not None:
            from mtplx.kernels.hc_verify_read_q8 import (
                hc_final_mix_q8,
                hc_verify_q8_requant_enabled,
                hc_verify_q8_supported,
                hc_verify_read_q8,
            )

            q8_ok = hc_verify_read.serves(self, hyper_input.dtype, rows, context, q8=True)
            if (
                not q8_ok
                and hc_verify_q8_requant_enabled()
                and not getattr(self, "_q8_verify_prequantized", False)
            ):
                q8_ok = hc_verify_read._module_geometry(self) is not None
            lowrank = int(self.input_mix_weight_down.weight.shape[0])
            if q8_ok and hc_verify_q8_supported(
                self.hc_count, self.hidden_size, lowrank, rows, hyper_input.dtype
            ):
                if combine:
                    mixed, written, inject = hc_verify_read_q8(
                        hyper_input.reshape(rows, self.hc_count * self.hidden_size),
                        self.hc_norm.weight,
                        q8_pack,
                        hc=self.hc_count,
                        hidden=self.hidden_size,
                        lowrank=lowrank,
                        eps=self.hc_norm.eps,
                        pending_block_out=block_out,
                        pending_inject=inject_in,
                    )
                    hc_verify_read.note_engaged(rows, context)
                    return (
                        mixed.reshape(*lead, self.hidden_size),
                        written.reshape(hyper_input.shape),
                        inject.reshape(*lead, self.hc_count),
                    )
                mixed = hc_final_mix_q8(
                    hyper_input.reshape(rows, self.hc_count * self.hidden_size),
                    self.hc_norm.weight,
                    q8_pack,
                    hc=self.hc_count,
                    hidden=self.hidden_size,
                    lowrank=lowrank,
                    eps=self.hc_norm.eps,
                    pending_block_out=block_out,
                    pending_inject=inject_in,
                )
                hc_verify_read.note_engaged(rows, context)
                return mixed.reshape(*lead, self.hidden_size)
        # Flatten [B, S, hc*H] -> [1, B*S, hc*H] -> [rows, hc*H] for the
        # batched verify read and reshape back to (*lead, ...).
        # plain_inject is strictly a 1-row lowering in hc_verify_read.read_rows;
        # multi-row EAGER_VERIFY (including batched B > 1 in decode &
        # decode_verify) uses the fused verify inject gate (plain_inject=False).
        flat_hyper = hyper_input.reshape(1, rows, self.hc_count * self.hidden_size)
        plain_inject = context == hc_verify_read.EAGER_PLAIN and rows == 1
        mixed, written, inject = hc_verify_read.read_rows(
            flat_hyper.reshape(rows, self.hc_count * self.hidden_size),
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            self.block_inject_weight.weight if combine else None,
            block_out,
            inject_in,
            hc=self.hc_count,
            eps=self.hc_norm.eps,
            sigmoid=hc_verify_read.installed_sigmoid(),
            plain_inject=plain_inject,
        )
        hc_verify_read.note_engaged(rows, context)
        mixed = mixed.reshape(*lead, self.hidden_size)
        if not combine:
            return mixed
        return (
            mixed,
            written.reshape(hyper_input.shape),
            inject.reshape(*lead, self.hc_count),
        )

    def __call__(self, hyper_input: mx.array, pending=None):
        """Read the hyper-connection streams.

        ``pending`` is the previous block's residual write, ``(block_out,
        inject)``, handed over instead of written first: the verify-width read
        folds it into its norm pass, and every other path writes it with
        ``_hyper_residual_write`` before reading. Either way the stream that
        comes back as the second output is the written one.
        """

        context = self._verify_rows_read_context(hyper_input, pending)
        if context is not None:
            return self._verify_rows_read(hyper_input, pending, context)
        if not hc_verify_read.is_probing():
            if _r10_verify_enabled() and self._r10_rows_read_applies(hyper_input, pending):
                from mtplx.kernels.r10_hc_rows import r10_read

                lead = hyper_input.shape[:-1]
                rows = 1
                for s in lead:
                    rows *= s
                pend = None
                if pending is not None:
                    pend = (
                        pending[0].reshape(rows, self.hidden_size),
                        pending[1].reshape(rows, self.hc_count),
                    )
                mixed, inject, written = r10_read(
                    hyper_input.reshape(rows, self.hc_count * self.hidden_size),
                    self.hc_norm.weight,
                    self._v3_pack,
                    self.hc_count,
                    self.hidden_size,
                    int(self.input_mix_weight_down.weight.shape[0]),
                    pend,
                )
                return (
                    mixed.reshape(*lead, self.hidden_size),
                    hyper_input if pending is None else written.reshape(hyper_input.shape),
                    inject.reshape(*lead, self.hc_count),
                )
            if _r09_hc_enabled() and self._r09_read_applies(hyper_input, pending):
                from mtplx.kernels.r09_hc import r09_read2

                pend = None
                if pending is not None:
                    # The launch cut hc_v3_pending keeps its one-row read when it serves.
                    served = self._v3_pending_read(hyper_input, pending)
                    if served is not None:
                        return served
                    pend = (pending[0].reshape(-1), pending[1].reshape(-1))
                mixed, inject, written = r09_read2(
                    hyper_input.reshape(-1),
                    self.hc_norm.weight,
                    self._v3_pack,
                    self.hc_count,
                    self.hidden_size,
                    int(self.input_mix_weight_down.weight.shape[0]),
                    pend,
                )
                lead = hyper_input.shape[:-1]
                return (
                    mixed.reshape(*lead, self.hidden_size),
                    # Same as v3: with no pending write the stream is the input object.
                    hyper_input if pending is None else written.reshape(hyper_input.shape),
                    inject.reshape(*lead, self.hc_count),
                )
        if pending is None and "block_inject_weight" not in self:
            # A mixer at one row (launch cut hc_mixer_row): three launches
            # where it was bound on its own weights, None everywhere else.
            mixed = hc_verify_read.mixer_row(self, hyper_input)
            if mixed is not None:
                return mixed
        if hyper_input.ndim == 3 and (hyper_input.shape[-2] >= _HC_COMPILE_MIN_ROWS or in_wide_round()):
            # 3-launch M5 NAX HC prefill when explicitly armed (stamped ON by
            # fast_lane_env_stamp for Qwen4 serving; unset keeps bare unit tests
            # on the Class-A shipped/prefill_hc_read path).
            if (
                reads_like_a_prompt()
                and os.environ.get("MTPLX_HC_PREFILL_NAX", "").strip().lower()
                in {"1", "on", "true", "yes"}
            ):
                from mtplx.kernels import hc_prefill_nax

                nax_fused = hc_prefill_nax.hc_prefill_nax_read(self, hyper_input, pending)
                if nax_fused is not None:
                    return nax_fused
            # Prefill chunks: the read with fewer passes over its stream when a
            # switch is set (mtplx.kernels.prefill_hc_read; None otherwise).
            from mtplx.kernels import prefill_hc_read

            fused = prefill_hc_read.switch_read(self, hyper_input, pending)
            if fused is not None:
                return fused
        normed = None
        if pending is not None:
            served = self._v3_pending_read(hyper_input, pending)
            if served is not None:
                return served
            will_take_full_read = (
                self._v3_read_applies(hyper_input)
                or self._fused_read_applies(hyper_input)
                or (
                    hyper_input.ndim == 3
                    and hyper_input.shape[-2] >= _HC_COMPILE_MIN_ROWS
                    and hyper_input.dtype in (mx.bfloat16, mx.float16)
                    and not hasattr(self.input_mix_weight_down, "scales")
                    and _hc_prefill_read_enabled()
                )
            )
            if not will_take_full_read and not hc_verify_read.is_probing():
                from mtplx.kernels import qwen4_m4_stage3 as _stage3_k

                phase_active = (
                    in_compiled_step_body()
                    or current_attention_phase() in ("ar_decode", "decode_verify", "prefill")
                    or _stage3_k.deferred_combine_explicitly_enabled()
                )
                if phase_active:
                    if _stage3_k.deferred_combine_enabled():
                        branch_in, inject_in = pending
                        if isinstance(self.hc_norm, GroupedRMSNorm) and _stage3_k.deferred_combine_supported(
                            hyper_input,
                            branch_in,
                            inject_in,
                            self.hc_norm.weight,
                            hidden=self.hidden_size,
                            hc_count=self.hc_count,
                        ):
                            hyper_input, normed = _stage3_k.cached_deferred_combine_hc_norm(
                                self.hidden_size,
                                self.hc_count,
                                eps=float(self.hc_norm.eps),
                            )(branch_in, hyper_input, inject_in, self.hc_norm.weight)
                            _stage3_k.record_deferred_combine_event("hits")
                        else:
                            _stage3_k.record_deferred_combine_event("skips_unsupported")
                    else:
                        _stage3_k.record_deferred_combine_event("skips_disabled")
            if normed is None:
                hyper_input = _hyper_residual_write(hyper_input, *pending)
        if normed is None and self._v3_read_applies(hyper_input):
            from mtplx.kernels.hyper_connection_v3 import fused_hyper_read_v3

            x2 = hyper_input.reshape(-1)
            mixed, inject = fused_hyper_read_v3(
                x2,
                self.hc_norm.weight,
                self._v3_pack,
                hc=self.hc_count,
                hidden=self.hidden_size,
                lowrank=int(self.input_mix_weight_down.weight.shape[0]),
            )
            mixed = mixed.reshape(*hyper_input.shape[:-1], self.hidden_size)
            inject = inject.reshape(*hyper_input.shape[:-1], self.hc_count)
            return mixed, hyper_input, inject
        if normed is None and self._fused_read_applies(hyper_input):
            from mtplx.kernels.hyper_connection import fused_hyper_read

            combine = "block_inject_weight" in self
            x2 = hyper_input.reshape(-1, self.hc_count * self.hidden_size)
            mixed, inject = fused_hyper_read(
                x2,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.block_inject_weight.weight if combine else None,
                hc=self.hc_count,
                hidden=self.hidden_size,
            )
            mixed = mixed.reshape(*hyper_input.shape[:-1], self.hidden_size)
            if not combine:
                return mixed
            inject = inject.reshape(*hyper_input.shape[:-1], self.hc_count)
            return mixed, hyper_input, inject
        if (
            normed is None
            and hyper_input.ndim == 3
            and hyper_input.shape[-2] >= _HC_COMPILE_MIN_ROWS
            and _hc_prefill_read_enabled()
        ):
            from mtplx.kernels.hc_prefill import hc_prefill_read

            prefill = hc_prefill_read(self, hyper_input)
            if prefill is not None:
                return prefill
        if normed is None:
            normed = self.hc_norm(hyper_input)
        down_out = self.input_mix_weight_down(normed)
        if (
            current_attention_phase() == "decode_verify"
            and not in_compiled_step_body()
            and not hc_verify_read.is_probing()
        ):
            mix = _verify_silu_div(down_out, self.hc_count)
        else:
            mix = nn.silu(down_out / self.hc_count)
        up = self.input_mix_weight_up(mix)
        mixed_input = None
        if in_compiled_step_body() and current_attention_phase() == "decode_verify":
            mixed_input = hc_verify_read.wide_verify_mix(self, up, normed)
        if mixed_input is None:
            mix = mx.sigmoid(up).reshape(*up.shape[:-1], self.hc_count, self.hidden_size)
            grouped = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
            mixed_input = mx.mean(mix * grouped, axis=-2)
        if "block_inject_weight" not in self:
            return mixed_input
        logits = self.block_inject_weight(normed)
        if current_attention_phase() == "decode_verify" or (
            hyper_input.ndim >= 3
            and int(hyper_input.shape[0]) > 1
            and current_attention_phase() != "prefill"
        ):
            inject = _verify_inject(logits, self.hc_count)
        else:
            inject = 2.0 * mx.sigmoid(logits / self.hc_count)
        return mixed_input, hyper_input, inject

    def pre_mix_v3(
        self,
        hyper_input: mx.array,
        w_pre: mx.array,
        norm_weight: Optional[mx.array] = None,
        *,
        split_h: Optional[int] = None,
        return_inv_rms: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Pure-Metal parameterized HC Launch 1 (stream contraction + RMSNorm).

        Supports arbitrary ``hc_count`` (4, 8, ...) and ``hidden_size``
        (2048, 2560, 4096, 5120, any multiple of 32) with lock-free ``split_h``
        dual-die scaling and zero closed-set fences.
        """
        from mtplx.kernels.v3_hc_decode import hc_decode_supported, hc_pre_mix

        lead = hyper_input.shape[:-1]
        if int(hyper_input.shape[-1]) == self.hc_count * self.hidden_size:
            x_streams = hyper_input.reshape(*lead, self.hc_count, self.hidden_size)
        else:
            x_streams = hyper_input
        nw = (
            self.hc_norm.weight[: self.hidden_size]
            if norm_weight is None
            else norm_weight
        )
        if (
            _v3_hc_decode_enabled()
            and _is_gpu_metal_context()
            and hc_decode_supported(self.hc_count, self.hidden_size, x_streams.dtype)
            and nw.dtype == x_streams.dtype
        ):
            _v3_route_count("hc_v3_pre_mix")
            return hc_pre_mix(
                x_streams,
                w_pre,
                nw,
                rms_eps=self.hc_norm.eps,
                split_h=split_h,
                return_inv_rms=return_inv_rms,
            )
        if _is_gpu_metal_context():
            _v3_route_count("hc_v3_fallback")
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"v3_hc_pre_mix declined hc={self.hc_count}, H={self.hidden_size}, "
                f"dtype={x_streams.dtype}",
            )
        wp = w_pre.astype(mx.float32)
        if wp.ndim == 1:
            wp = wp.reshape((1,) * len(x_streams.shape[:-2]) + (self.hc_count, 1))
        else:
            wp = wp[..., None]
        h_f32 = (x_streams.astype(mx.float32) * wp).sum(axis=-2)
        inv_rms = mx.rsqrt(mx.mean(h_f32 * h_f32, axis=-1, keepdims=True) + self.hc_norm.eps)
        branch_in = (h_f32 * inv_rms * nw.astype(mx.float32)).astype(x_streams.dtype)
        if return_inv_rms:
            return branch_in, inv_rms[..., 0]
        return branch_in

    def post_mix_v3(
        self,
        hyper_input: mx.array,
        branch_out: mx.array,
        w_post: mx.array,
        w_res: Optional[mx.array] = None,
        *,
        force_simd: Optional[bool] = None,
    ) -> mx.array:
        """Pure-Metal parameterized HC Launch 2 (residual stream mix + writeback)."""
        from mtplx.kernels.v3_hc_decode import hc_decode_supported, hc_post_mix

        flat_in = int(hyper_input.shape[-1]) == self.hc_count * self.hidden_size
        lead = hyper_input.shape[:-1] if flat_in else hyper_input.shape[:-2]
        x_streams = (
            hyper_input.reshape(*lead, self.hc_count, self.hidden_size)
            if flat_in
            else hyper_input
        )
        wr = mx.eye(self.hc_count, dtype=mx.float32) if w_res is None else w_res
        if (
            _v3_hc_decode_enabled()
            and _is_gpu_metal_context()
            and hc_decode_supported(self.hc_count, self.hidden_size, x_streams.dtype)
            and branch_out.dtype == x_streams.dtype
        ):
            _v3_route_count("hc_v3_post_mix")
            out_streams = hc_post_mix(
                x_streams, branch_out, wr, w_post, force_simd=force_simd
            )
            return out_streams.reshape(hyper_input.shape) if flat_in else out_streams
        if _is_gpu_metal_context():
            _v3_route_count("hc_v3_fallback")
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"v3_hc_post_mix declined hc={self.hc_count}, H={self.hidden_size}, "
                f"dtype={x_streams.dtype}",
            )
        wr_f32 = wr.astype(mx.float32)
        wp_f32 = w_post.astype(mx.float32)
        x_f32 = x_streams.astype(mx.float32)
        b_f32 = branch_out.astype(mx.float32)
        if wr_f32.ndim == 2:
            mixed = mx.matmul(wr_f32, x_f32)
        else:
            mixed = mx.matmul(wr_f32, x_f32)
        if wp_f32.ndim == 1:
            wp_b = wp_f32.reshape((1,) * len(lead) + (self.hc_count, 1))
        else:
            wp_b = wp_f32[..., None]
        out_streams = (mixed + wp_b * b_f32[..., None, :]).astype(x_streams.dtype)
        return out_streams.reshape(hyper_input.shape) if flat_in else out_streams



def _named_gated_residuals(owner: Any):
    """``(attribute name, module)`` for every GatedResidual ``owner`` holds."""

    for name in dir(owner):
        if name.startswith("__"):
            continue
        try:
            value = getattr(owner, name)
        except Exception:  # pragma: no cover - defensive: properties may raise
            continue
        if isinstance(value, GatedResidual):
            yield name, value


class DenseMLP(nn.Module):
    """Plain SwiGLU MLP for dense Qwen4 (``model_type='qwen4'`` / ``num_experts=0``).

    Applies strict Law 2 cell-fenced pure-Metal ``v3_dense_mlp`` GEMV on
    verify batches ``4 <= M <= 8`` across any aligned geometry (including
    ``H=5120``, ``I=17408`` / ``12288`` and batched ``B*S in [4, 8]``), while
    strictly preserving stock MLX on ``M == 1`` decode and ``M > 8`` prefill.
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        inter = int(
            args.intermediate_size
            or _q4d.QWEN4_DENSE_TEXT_DEFAULTS["intermediate_size"]
        )
        self.gate_proj = nn.Linear(args.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, args.hidden_size, bias=False)

    def _v3_dense_spec(self):
        gate, up, down = self.gate_proj, self.up_proj, self.down_proj
        if not (
            isinstance(gate, nn.QuantizedLinear)
            and isinstance(up, nn.QuantizedLinear)
            and isinstance(down, nn.QuantizedLinear)
        ):
            return None
        for proj in (gate, up, down):
            if getattr(proj, "mode", "affine") != "affine":
                return None
            if getattr(proj, "scales", None) is None or getattr(proj, "biases", None) is None:
                return None
            if getattr(proj, "bias", None) is not None:
                return None
        g_bits, g_gs = int(gate.bits), int(gate.group_size)
        u_bits, u_gs = int(up.bits), int(up.group_size)
        d_bits, d_gs = int(down.bits), int(down.group_size)
        if (g_bits, g_gs) != (u_bits, u_gs):
            return None
        w_dtype = gate.scales.dtype
        if up.scales.dtype != w_dtype or down.scales.dtype != w_dtype:
            return None
        i_dim = int(gate.weight.shape[0])
        h_dim = int(down.weight.shape[0])
        return h_dim, i_dim, g_bits, g_gs, w_dtype, d_bits, d_gs

    def __call__(self, x: mx.array) -> mx.array:
        m_rows = int(x.size // int(x.shape[-1])) if x.ndim >= 2 else 1
        if m_rows == 1:
            _v3_route_count("dense_mlp_stock_m1")
        elif m_rows > _fences.V3_DENSE_MLP_MAX_ROWS:
            _v3_route_count("dense_mlp_stock_wide")
        elif (
            _v3_dense_mlp_enabled()
            and _is_gpu_metal_context()
            and _fences.V3_DENSE_MLP_MIN_ROWS <= m_rows <= _fences.V3_DENSE_MLP_MAX_ROWS
        ):
            spec = self._v3_dense_spec()
            if spec is not None:
                h_dim, i_dim, g_bits, g_gs, w_dtype, d_bits, d_gs = spec
                if x.dtype == w_dtype:
                    ok_g, _ = _fences.v3_dense_mlp_admitted(
                        m_rows,
                        h_dim,
                        i_dim,
                        bits=g_bits,
                        group_size=g_gs,
                        dtype=w_dtype,
                        record_decline=False,
                    )
                    ok_d, _ = _fences.v3_dense_mlp_admitted(
                        m_rows,
                        i_dim,
                        h_dim,
                        bits=d_bits,
                        group_size=d_gs,
                        dtype=w_dtype,
                        record_decline=False,
                    )
                    if ok_g and ok_d:
                        from mtplx.kernels.v3_dense_mlp import dense_mlp_forward

                        _v3_route_count("dense_mlp_v3_verify")
                        return dense_mlp_forward(
                            x,
                            self.gate_proj,
                            self.up_proj,
                            self.down_proj,
                            residual=None,
                            mode="gemv",
                        )
            _v3_route_count("dense_mlp_v3_fallback")
        return _linear(
            self.down_proj,
            nn.silu(_linear(self.gate_proj, x)) * _linear(self.up_proj, x),
        )


class SparseMoeBlock(_Qwen3NextSparseMoeBlock):
    def _v3_affine_panel_projections(self, x: mx.array):
        """Return unpacked affine SwitchGLU projections when V3 affine panel applies, else None."""
        if (
            not _v3_affine_panel_enabled()
            or not _is_gpu_metal_context()
            or getattr(self, "sharding_group", None) is not None
            or current_attention_phase() == "prefill"
            or x.ndim < 2
            or x.dtype not in (mx.float16, mx.bfloat16)
        ):
            return None
        sw = getattr(self, "switch_mlp", None)
        if sw is None or isinstance(sw, _FusedGateUpSwitchGLU):
            return None
        gate_p = getattr(sw, "gate_proj", None)
        up_p = getattr(sw, "up_proj", None)
        down_p = getattr(sw, "down_proj", None)
        if gate_p is None or up_p is None or down_p is None:
            return None
        from mtplx.kernels import v3_affine_panel as _v3_ap

        for proj in (gate_p, up_p, down_p):
            if hasattr(proj, "hadamard_in_signs") or hasattr(proj, "lut4_weight"):
                return None
            if getattr(proj, "mode", "affine") != "affine":
                return None
            if (
                getattr(proj, "weight", None) is None
                or getattr(proj, "scales", None) is None
                or getattr(proj, "biases", None) is None
                or getattr(proj, "bias", None) is not None
            ):
                return None
            if proj.scales.dtype != x.dtype:
                return None
        g_bits = int(getattr(gate_p, "bits", 0) or 0)
        g_gs = int(getattr(gate_p, "group_size", 0) or 0)
        u_bits = int(getattr(up_p, "bits", 0) or 0)
        u_gs = int(getattr(up_p, "group_size", 0) or 0)
        d_bits = int(getattr(down_p, "bits", 0) or 0)
        d_gs = int(getattr(down_p, "group_size", 0) or 0)
        if (g_bits, g_gs) != (u_bits, u_gs):
            return None
        if g_bits not in _v3_ap.SUPPORTED_BITS or d_bits not in _v3_ap.SUPPORTED_BITS:
            return None
        if g_gs not in _v3_ap.SUPPORTED_GROUP_SIZES or d_gs not in _v3_ap.SUPPORTED_GROUP_SIZES:
            return None
        k_in = int(x.shape[-1])
        n_inter = int(gate_p.weight.shape[1])
        if k_in <= 0 or n_inter <= 0 or (k_in % g_gs) != 0 or (n_inter % d_gs) != 0:
            return None
        return (
            (gate_p.weight, gate_p.scales, gate_p.biases),
            (up_p.weight, up_p.scales, up_p.biases),
            (down_p.weight, down_p.scales, down_p.biases),
            g_bits,
            g_gs,
            d_bits,
            d_gs,
        )

    def _v3_affine_panel_call(self, x: mx.array, proj_spec) -> mx.array:
        from mtplx.kernels import v3_affine_panel as _v3_ap

        gate_t, up_t, down_t, g_bits, g_gs, d_bits, d_gs = proj_spec
        is_verify = current_attention_phase() == "decode_verify"
        if is_verify:
            inds, scores = self._verify_route(x, getattr(self, "_mtplx_route_tail", None))
        else:
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            k = self.top_k
            inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
        rows = int(x.size // int(x.shape[-1]))
        flat_x = x.reshape(rows, int(x.shape[-1]))
        routed = _v3_ap.moe_affine_swiglu_block(
            flat_x,
            gate_proj=gate_t,
            up_proj=up_t,
            down_proj=down_t,
            topk_expert_ids=inds.reshape(rows, self.top_k),
            router_weights=scores.reshape(rows, self.top_k),
            bits=g_bits,
            group_size=g_gs,
            down_bits=d_bits,
            down_group_size=d_gs,
        ).reshape(x.shape)
        if is_verify:
            shared = attention_gate(self.shared_expert(x), self.shared_expert_gate(x))
        else:
            shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        _v3_route_count("moe_v3_affine_panel")
        return (routed + shared).astype(x.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        # Fused decode path (MTPLX_FUSED_MOE_DECODE=1 + sanitize-fused gu
        # weights): collapses gate_up -> GLU -> down -> weighted-sum into two
        # dispatches. Requires 4-bit affine at a shipped forge group size
        # (32 or 64 — the 2026-08-27 01:35 reforge moved the pack to g64);
        # anything else runs the stock chain.
        sw = self.switch_mlp
        if getattr(sw, "stream", None) is not None:  # the routes below index the weights by expert number
            if _moe_prefill_combine_applies(self, x) and not sw.stream.serves_round(x.size // x.shape[-1] * self.top_k):
                return self._prefill_call(x)
            return self._verify_call(x) if current_attention_phase() == "decode_verify" else super().__call__(x)
        if (
            x.shape[-2] == 1
            and x.size == x.shape[-1]  # B*S == 1
            and _fused_moe_decode_enabled()
            and isinstance(sw, _FusedGateUpSwitchGLU)
            and getattr(sw, "mode", "affine") == "affine"
            and getattr(sw.down_proj, "mode", "affine") == "affine"
            and sw.bits == 4
            and getattr(sw.down_proj, "bits", None) == 4
            and getattr(sw.down_proj, "group_size", None) is not None
        ):
            from mtplx.kernels.moe_glu_decode import moe_glu_decode, moe_glu_supported

            k_dim = int(x.shape[-1])
            n_inter = int(sw.gu_weight.shape[1]) // 2
            gu_gs = int(sw.group_size)
            dn_gs = int(sw.down_proj.group_size)
            if moe_glu_supported(k_dim, n_inter, gu_group_size=gu_gs, dn_group_size=dn_gs):
                flat = x.reshape(-1)
                gates = mx.softmax(self.gate(x), axis=-1, precise=True)
                idx = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
                w = mx.take_along_axis(gates, idx, axis=-1)
                if self.norm_topk_prob:
                    w = w / w.sum(axis=-1, keepdims=True)
                dn = sw.down_proj
                y = moe_glu_decode(
                    flat,
                    sw.gu_weight,
                    sw.gu_scales,
                    sw.gu_biases,
                    dn.weight,
                    dn.scales,
                    dn.biases,
                    idx.reshape(-1).astype(mx.uint32),
                    w.reshape(-1).astype(mx.float32),
                    gu_group_size=gu_gs,
                    dn_group_size=dn_gs,
                ).reshape(x.shape)
                shared = attention_gate(self.shared_expert(x), self.shared_expert_gate(x))
                return (y + shared).astype(x.dtype)
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"moe_glu_decode declined K={k_dim}, n_inter={n_inter}, gu_gs={gu_gs}, dn_gs={dn_gs}",
            )
        if (
            x.ndim >= 2
            and 2 <= x.shape[-2] <= 4
            and x.size == x.shape[-2] * x.shape[-1]  # B == 1
            and _fused_moe_verify_enabled()
            and isinstance(sw, _FusedGateUpSwitchGLU)
            and getattr(sw, "mode", "affine") == "affine"
            and getattr(sw.down_proj, "mode", "affine") == "affine"
            and sw.bits == 4
            and getattr(sw.down_proj, "bits", None) == 4
            and getattr(sw.down_proj, "group_size", None) is not None
        ):
            from mtplx.kernels.moe_glu_decode import moe_glu_supported, moe_glu_verify

            k_dim = int(x.shape[-1])
            n_inter = int(sw.gu_weight.shape[1]) // 2
            gu_gs = int(sw.group_size)
            dn_gs = int(sw.down_proj.group_size)
            if moe_glu_supported(k_dim, n_inter, gu_group_size=gu_gs, dn_group_size=dn_gs):
                x2 = x.reshape(-1, k_dim)
                gates = mx.softmax(self.gate(x), axis=-1, precise=True)
                idx = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
                w = mx.take_along_axis(gates, idx, axis=-1)
                if self.norm_topk_prob:
                    w = w / w.sum(axis=-1, keepdims=True)
                dn = sw.down_proj
                y = moe_glu_verify(
                    x2,
                    sw.gu_weight,
                    sw.gu_scales,
                    sw.gu_biases,
                    dn.weight,
                    dn.scales,
                    dn.biases,
                    idx.reshape(-1).astype(mx.uint32),
                    w.reshape(-1).astype(mx.float32),
                    gu_group_size=gu_gs,
                    dn_group_size=dn_gs,
                ).reshape(x.shape)
                shared = attention_gate(self.shared_expert(x), self.shared_expert_gate(x))
                return (y + shared).astype(x.dtype)
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"moe_glu_verify declined K={k_dim}, n_inter={n_inter}, gu_gs={gu_gs}, dn_gs={dn_gs}",
            )
        if _moe_prefill_combine_applies(self, x):
            return self._prefill_call(x)
        v3_panel_proj = self._v3_affine_panel_projections(x)
        if v3_panel_proj is not None:
            return self._v3_affine_panel_call(x, v3_panel_proj)
        if _v3_affine_panel_enabled() and _is_gpu_metal_context() and current_attention_phase() != "prefill":
            _v3_route_count("moe_v3_affine_panel_fallback")
        if (
            current_attention_phase() == "decode_verify"
            and getattr(self, "sharding_group", None) is None
        ):
            return self._verify_call(x)
        return super().__call__(x)

    def _verify_call(self, x: mx.array) -> mx.array:
        """The parent's forward with the shared-expert gate under the verify
        gate contract.

        mlx_lm's Qwen3NextSparseMoeBlock computes
        ``sigmoid(shared_expert_gate(x)) * shared_expert(x)``. Inside the
        compiled verifier's trace that sigmoid fuses with the multiply and the
        add, and MLX 0.32.2's fused sigmoid differs from its standalone kernel
        at some inputs (bfloat16 -6.84375), so the eager verify forward takes
        the same lowering through attention_gate (mtplx/attention_math.py).
        Routing and experts are the parent's own ops, in its order.
        """

        inds, scores = self._verify_route(x, getattr(self, "_mtplx_route_tail", None))
        if (
            x.ndim == 3 and x.shape[0] in (6, 7, 8) and x.shape[1:] == (3, 2048)
            and self.top_k == 8 and x.dtype in (mx.bfloat16, mx.float16)
            and getattr(self, "_mtplx_moe_grouped_verify", None)
            and type(self.switch_mlp) is _FusedGateUpSwitchGLU
            and self.switch_mlp.mode == "lut4_lm"
            and self.gate.weight.shape[0] == self.switch_mlp.gu_lut4_weight.shape[0] == 256
            and in_compiled_step_body() and _is_gpu_metal_context() and nax_detect.nax_available()
        ):
            from mtplx.kernels.moe_grouped_verify import wide_schedule

            # Keep both wide matrix products and the router's choice order.
            sorted_y, inverse = self.switch_mlp._sorted(x, inds, ordered=wide_schedule(inds))
            if _moe_prefill_combine_enabled() and scores.dtype == x.dtype:
                from mtplx.kernels.qwen4_moe_prefill_combine import moe_prefill_combine

                # Read sorted outputs directly. Weight after down, never before.
                shared = attention_gate(self.shared_expert(x), self.shared_expert_gate(x))
                return moe_prefill_combine(
                    sorted_y.reshape(inds.size, -1), inverse,
                    scores.reshape(-1, self.top_k), shared.reshape(-1, x.shape[-1]),
                ).reshape(x.shape)
            y = sorted_y[inverse].reshape(*inds.shape, -1)
        else:
            y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared_y = attention_gate(self.shared_expert(x), self.shared_expert_gate(x))
        return y + shared_y

    def _verify_route(self, x: mx.array, tail=None) -> tuple[mx.array, mx.array]:
        logits = self.gate(x)
        k = self.top_k
        if (
            tail is not None
            and logits.dtype in (mx.bfloat16, mx.float16)
            and x.size == 4 * x.shape[-1]
            and in_compiled_step_body()
        ):
            inds, scores = tail(logits.reshape(4, -1))
            return inds.reshape(*x.shape[:-1], k), scores.reshape(*x.shape[:-1], k)
        gates = mx.softmax(logits, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def _prefill_call(self, x: mx.array) -> mx.array:
        """The parent's forward with the combine tail as one kernel.

        Routing, experts and the shared expert are the parent's own ops
        (mlx_lm Qwen3NextSparseMoeBlock).  When pre-weighted MoE applies on
        tensor-unit GPUs (``MTPLX_QWEN4_PREWEIGHTED_MOE``, default on), routing
        weights fold into the NAX SwiGLU epilogue before ``down_proj`` and
        ``qwen4_moe_prefill_combine`` runs in its pre-weighted (``scores=None``)
        mode; otherwise ``qwen4_moe_prefill_combine`` multiplies by ``scores``
        during the combine tail.
        """

        from mtplx.kernels.qwen4_moe_prefill_combine import moe_prefill_combine

        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        # Opt-in S-Mode W4A8 prefill wraps switch_mlp.__call__ via a scoped
        # dynamic subclass (*_SModeMoEPrefillW4A8). Calling sorted_experts()
        # directly would silently bypass that wrapper. Default lossless mode
        # never wraps switch_mlp, so its fused sorted_experts + combine path
        # stays 100% untouched.
        if _smode_moe_prefill_w4a8_active(self.switch_mlp):
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)
            shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            return y + shared
        preweighted = _preweighted_moe_applies(self, x, inds, scores)
        y_sorted, inv_order = self.switch_mlp.sorted_experts(
            x, inds, scores=scores if preweighted else None
        )
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        rows = inds.size // k
        out = moe_prefill_combine(
            y_sorted,
            inv_order,
            None if preweighted else scores.reshape(rows, k),
            shared.reshape(rows, -1),
        )
        return out.reshape(x.shape)


def _smode_moe_prefill_w4a8_active(switch_mlp: Any) -> bool:
    """True strictly while an opt-in S-Mode W4A8 prefill wrapper is active on ``switch_mlp``."""
    if current_attention_phase() != "prefill" or switch_mlp is None:
        return False
    return type(switch_mlp).__name__.endswith("_SModeMoEPrefillW4A8") or bool(
        getattr(switch_mlp, "_mtplx_smode_w4a8_prefill_active", False)
    )


#: Forwards at least this wide (prefill chunks) take the fused MoE combine;
#: decode and verify widths keep their own routes.
_MOE_PREFILL_COMBINE_MIN_ROWS = 32


def _moe_prefill_combine_enabled() -> bool:
    # On by default; MTPLX_QWEN4_MOE_PREFILL_COMBINE=0 or a failed load-time
    # self-check on this GPU keeps the stock tail.
    from mtplx.kernels import qwen4_moe_prefill_combine

    return qwen4_moe_prefill_combine.enabled()


def _preweighted_moe_enabled() -> bool:
    """Fold routing weights into the NAX SwiGLU epilogue before ``down_proj``.

    Default ON; ``MTPLX_QWEN4_PREWEIGHTED_MOE=0`` restores post-down weighting
    inside ``qwen4_moe_prefill_combine``.
    """

    raw = (os.environ.get("MTPLX_QWEN4_PREWEIGHTED_MOE") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _preweighted_moe_applies(
    block, x: mx.array, inds: mx.array, scores: mx.array
) -> bool:
    """Whether prefill MoE can apply routing weights in the NAX SwiGLU epilogue
    and run ``moe_prefill_combine(..., scores=None)``.

    Linearity of ``down_proj`` (when bias-free) commutes with per-row scalar
    routing weights: ``(SwiGLU(x) * w) @ W_down`` equals
    ``(SwiGLU(x) @ W_down) * w`` up to 16-bit rounding.  Because ``scores`` are
    softmax probabilities in ``[0, 1]``, scaling before ``down_proj`` shrinks
    activation magnitude and cannot overflow BF16 or FP16.  Engages only where
    the NAX sorted-gather hardware, header, dtype, and row-count contract holds,
    so M1-M4 and narrow chunks never pay a standalone multiply dispatch.
    """

    if not _preweighted_moe_enabled():
        return False
    sw = getattr(block, "switch_mlp", None)
    if not isinstance(sw, _FusedGateUpSwitchGLU):
        return False
    if "bias" in sw.down_proj:
        return False
    if (
        sw.mode != "affine"
        or getattr(sw.down_proj, "mode", "affine") != "affine"
        or sw.bits not in (4, 8)
        or sw.group_size not in (32, 64, 128)
    ):
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    if scores.dtype not in (x.dtype, mx.float32):
        return False
    if (
        sw.gu_scales.dtype != x.dtype
        or sw.gu_biases is None
        or sw.gu_biases.dtype != x.dtype
    ):
        return False
    if sw.gu_weight.ndim != 3 or sw.gu_weight.dtype != mx.uint32:
        return False
    top_k = int(getattr(block, "top_k", 0))
    if not 0 < top_k <= 32:
        return False
    from mtplx.kernels import moe_sorted_gather_nax as nax_gather

    routed_rows = int(inds.size)
    if routed_rows < nax_gather.min_rows() or int(scores.size) != routed_rows:
        return False
    n = int(sw.gu_weight.shape[1])
    k = int(sw.gu_weight.shape[2]) * 32 // int(sw.bits)
    if n % nax_gather.BN or k % nax_gather.BK or int(x.shape[-1]) != k or k % int(sw.group_size):
        return False
    if not nax_detect.nax_available() or nax_gather._mlx_headers() is None:
        return False
    return True


def _moe_prefill_combine_applies(block, x: mx.array) -> bool:
    """The fused MoE combine for prefill-width forwards (on by default;
    ``MTPLX_QWEN4_MOE_PREFILL_COMBINE=0`` keeps the stock tail, and so does a
    failed load-time self-check on this GPU)."""

    if x.ndim < 2 or x.dtype not in (mx.bfloat16, mx.float16):
        return False
    rows = x.size // x.shape[-1]
    if rows < _MOE_PREFILL_COMBINE_MIN_ROWS or rows * block.top_k < 64:
        return False
    if getattr(block, "sharding_group", None) is not None:
        return False
    if not isinstance(block.switch_mlp, _FusedGateUpSwitchGLU):
        return False
    return _moe_prefill_combine_enabled()


_LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)
_LUT4_SUPPORTED_GROUPS: tuple[int, ...] = (32, 64)
_LUT4_WEIGHT_KEY = "lut4_weight"
_LUT4_SIGNS_KEY = "hadamard_in_signs"


def _validate_lut4_signs(signs: mx.array, expected_dim: int, label: str) -> bytes:
    """Validate 1D ``int8`` ``{-1, +1}`` Hadamard sign vector and return its raw bytes."""
    import numpy as np

    if signs.dtype != mx.int8:
        raise ValueError(f"{label}: hadamard_in_signs dtype must be int8, got {signs.dtype}")
    if tuple(int(d) for d in signs.shape) != (int(expected_dim),):
        raise ValueError(
            f"{label}: hadamard_in_signs shape {tuple(signs.shape)} != ({int(expected_dim)},)"
        )
    with mx.stream(mx.cpu):
        arr = np.asarray(signs, dtype=np.int8)
    if not bool(np.all((arr == -1) | (arr == 1))):
        raise ValueError(f"{label}: hadamard_in_signs must contain strictly {{-1, +1}}")
    return arr.tobytes()


def _assert_lut4_signs_equal(
    gate_signs: Optional[mx.array],
    up_signs: Optional[mx.array],
    expected_dim: int,
    label: str,
) -> Optional[mx.array]:
    """Assert gate_proj and up_proj carry byte-identical ``hadamard_in_signs`` (or both None)."""
    if (gate_signs is None) != (up_signs is None):
        raise ValueError(
            f"{label}: gate_proj and up_proj must both provide or both omit hadamard_in_signs"
        )
    if gate_signs is None:
        return None
    assert up_signs is not None
    gb = _validate_lut4_signs(gate_signs, expected_dim, f"{label}.gate_proj")
    ub = _validate_lut4_signs(up_signs, expected_dim, f"{label}.up_proj")
    if gb != ub:
        raise ValueError(
            f"{label}: gate_proj and up_proj hadamard_in_signs are not byte-identical"
        )
    return gate_signs


def _lut4_fwht32_f32(
    x: mx.array, signs: Optional[mx.array], *, sign_mode: str = "pre"
) -> mx.array:
    """Exact float32 orthonormal block-32 Sylvester Walsh-Hadamard transform."""
    y = x.astype(mx.float32)
    if signs is not None and sign_mode == "pre":
        y = y * signs.astype(mx.float32)
    dim = int(y.shape[-1])
    if dim % 32 != 0:
        raise ValueError(f"lut4_lm H32 requires last dim divisible by 32, got {dim}")
    lead = y.shape[:-1]
    nb = dim // 32
    y = y.reshape(*lead, nb, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(*lead, nb, 32 // (2 * stride), 2, stride)
        left, right = y[..., 0, :], y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(*lead, nb, 32)
        stride *= 2
    y = y.reshape(x.shape) * (1.0 / math.sqrt(32.0))
    if signs is not None and sign_mode == "post":
        y = y * signs.astype(mx.float32)
    return y


def _lut4_dequant_f32(
    lut4_weight: mx.array,
    scales: mx.array,
    group_size: int,
    *,
    signs: Optional[mx.array] = None,
    hadamard_block: int = 0,
    unrotate: bool = False,
) -> mx.array:
    """Exact float32 dequantizer for ``lut4_lm`` matching Seam 4B bit-for-bit."""
    mag = mx.array(_LM4_MAG_EXACT, dtype=mx.float16).astype(mx.float32)
    lut = mx.concatenate([mag, -mag], axis=0)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    codes = ((lut4_weight[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).astype(mx.int32)
    lead = lut4_weight.shape[:-1]
    k = int(lut4_weight.shape[-1]) * 8
    gs = int(group_size)
    w_rot = (
        mx.take(lut, codes.reshape(*lead, k), axis=0).reshape(*lead, k // gs, gs)
        * scales.astype(mx.float32)[..., None]
    ).reshape(*lead, k)
    if unrotate and int(hadamard_block) == 32:
        return _lut4_fwht32_f32(w_rot, signs, sign_mode="post")
    return w_rot


def _lut4_indexed_mm_ref(
    x_2d: mx.array,
    lut4_weight: mx.array,
    scales: mx.array,
    idx_1d: mx.array,
    *,
    group_size: int,
    signs: Optional[mx.array],
    hadamard_block: int,
    sign_mode: str,
    row_map: Optional[mx.array] = None,
    expert_chunk: int = 8,
) -> mx.array:
    """Bounded-memory exact float32 ``lut4_lm`` expert gather-matmul (never calls mx.gather_qmm)."""
    if int(hadamard_block) == 32:
        if str(sign_mode) != "pre":
            raise ValueError(f"lut4_lm requires sign_mode='pre', got {sign_mode!r}")
        x_rot = _lut4_fwht32_f32(x_2d, signs, sign_mode="pre")
    else:
        x_rot = x_2d.astype(mx.float32)
    eids = [int(v) for v in idx_1d.tolist()]
    rmap = [int(v) for v in row_map.tolist()] if row_map is not None else list(range(len(eids)))
    out_dim = int(lut4_weight.shape[1])
    if not eids:
        return mx.zeros((0, out_dim), dtype=x_2d.dtype)
    by_expert: dict[int, list[int]] = {}
    for pos, e in enumerate(eids):
        by_expert.setdefault(e, []).append(pos)
    uniq = sorted(by_expert.keys())
    out_rows: list[Optional[mx.array]] = [None] * len(eids)
    for c0 in range(0, len(uniq), expert_chunk):
        sub = uniq[c0 : c0 + expert_chunk]
        u_idx = mx.array(sub, dtype=mx.int32)
        w_sub = _lut4_dequant_f32(lut4_weight[u_idx], scales[u_idx], int(group_size))
        for li, e in enumerate(sub):
            ps = by_expert[e]
            toks = mx.array([rmap[p] for p in ps], dtype=mx.int32)
            yp = (x_rot[toks] @ w_sub[li].T).astype(x_2d.dtype)
            for j, p in enumerate(ps):
                out_rows[p] = yp[j]
    return mx.stack(out_rows, axis=0)


class Lut4SwitchLinear(nn.Module):
    """Scale-only Gaussian Lloyd-Max 4-bit (``lut4_lm``) routed SwitchLinear.

    Honors the Seam 4B distinct-key contract: stores packed ``uint32`` codes
    under ``lut4_weight`` (NEVER ``weight``), strictly non-negative FP16/BF16
    ``scales``, NO ``biases`` (``biases = None``), and optional ``int8``
    ``hadamard_in_signs`` (``Q = H_32 D_s``, ``sign_mode = "pre"``). Any affine
    loader or helper probing ``.weight`` fails loudly with ``AttributeError``.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        group_size: int = 32,
        scale_dtype: mx.Dtype = mx.float16,
        hadamard_block: int = 32,
        sign_mode: str = "pre",
        has_signs: bool = True,
        lut4_weight: Optional[mx.array] = None,
        scales: Optional[mx.array] = None,
        hadamard_in_signs: Optional[mx.array] = None,
    ):
        super().__init__()
        in_d, out_d, n_exp = int(input_dims), int(output_dims), int(num_experts)
        gs = int(group_size)
        hb = int(hadamard_block)
        if gs not in _LUT4_SUPPORTED_GROUPS:
            raise ValueError(f"Lut4SwitchLinear unsupported group_size={gs}; want {_LUT4_SUPPORTED_GROUPS}")
        if in_d <= 0 or in_d % gs != 0 or in_d % 8 != 0:
            raise ValueError(f"Lut4SwitchLinear input_dims={in_d} incompatible with group_size={gs}")
        if hb not in (0, 32):
            raise ValueError(f"Lut4SwitchLinear unsupported hadamard_block={hb}; want 0 or 32")
        if hb == 32 and in_d % 32 != 0:
            raise ValueError(f"Lut4SwitchLinear input_dims={in_d} not divisible by 32 for H32")
        if str(sign_mode) != "pre":
            raise ValueError(f"Lut4SwitchLinear unsupported sign_mode={sign_mode!r}; want 'pre'")
        if scale_dtype not in (mx.float16, mx.bfloat16):
            raise ValueError(f"Lut4SwitchLinear scale_dtype={scale_dtype} must be float16 or bfloat16")

        self.input_dims = in_d
        self.output_dims = out_d
        self.num_experts = n_exp
        self.bits = 4
        self.group_size = gs
        self.mode = "lut4_lm"
        self.hadamard_block = hb
        self.sign_mode = str(sign_mode)
        self.weight_key = _LUT4_WEIGHT_KEY
        self.biases = None

        self.lut4_weight = (
            lut4_weight
            if lut4_weight is not None
            else mx.zeros((n_exp, out_d, in_d // 8), dtype=mx.uint32)
        )
        self.scales = (
            scales
            if scales is not None
            else mx.zeros((n_exp, out_d, in_d // gs), dtype=scale_dtype)
        )
        if hadamard_in_signs is not None:
            if hb != 32:
                raise ValueError("Lut4SwitchLinear cannot hold hadamard_in_signs when hadamard_block=0")
            self.hadamard_in_signs: Optional[mx.array] = hadamard_in_signs
        elif has_signs and hb == 32:
            self.hadamard_in_signs = mx.ones((in_d,), dtype=mx.int8)
        else:
            self.hadamard_in_signs = None

    def to_quantized(
        self,
        group_size: Optional[int] = None,
        bits: Optional[int] = None,
        mode: str = "lut4_lm",
        **kwargs: Any,
    ) -> "Lut4SwitchLinear":
        """Idempotent hook for ``mlx.nn.quantize`` when ``config.json`` carries ``lut4_lm`` metadata."""
        if str(mode) != "lut4_lm":
            raise ValueError(f"Lut4SwitchLinear refuses re-quantization to mode={mode!r}")
        if bits is not None and int(bits) != 4:
            raise ValueError(f"Lut4SwitchLinear requires bits=4, got {bits!r}")
        if group_size is not None and int(group_size) != self.group_size:
            raise ValueError(
                f"Lut4SwitchLinear group_size mismatch: module={self.group_size}, config={group_size}"
            )
        wkey = kwargs.get("weight_key", _LUT4_WEIGHT_KEY)
        if str(wkey) != _LUT4_WEIGHT_KEY:
            raise ValueError(f"Lut4SwitchLinear requires weight_key='lut4_weight', got {wkey!r}")
        hb = kwargs.get("hadamard_block", self.hadamard_block)
        if int(hb) not in (0, 32):
            raise ValueError(f"Lut4SwitchLinear unsupported hadamard_block={hb!r}")
        sm = kwargs.get("sign_mode", self.sign_mode)
        if str(sm) != "pre":
            raise ValueError(f"Lut4SwitchLinear requires sign_mode='pre', got {sm!r}")
        return self

    def dequantize_experts(
        self,
        expert_indices: Optional[mx.array] = None,
        *,
        unrotate: bool = False,
    ) -> mx.array:
        """Return exact float32 dequantized expert weights (optionally unrotated)."""
        w = self.lut4_weight if expert_indices is None else self.lut4_weight[expert_indices]
        s = self.scales if expert_indices is None else self.scales[expert_indices]
        return _lut4_dequant_f32(
            w,
            s,
            self.group_size,
            signs=self.hadamard_in_signs,
            hadamard_block=self.hadamard_block,
            unrotate=unrotate,
        )

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        """Execute routed projection via native Metal ``prefill_moe_tiles`` (never ``mx.gather_qmm``)."""
        from mtplx.kernels import prefill_moe_tiles

        on_gpu = _is_gpu_metal_context()
        aligned = (
            self.output_dims % prefill_moe_tiles.BN == 0
            and self.input_dims % prefill_moe_tiles.BK == 0
            and x.dtype in (mx.float16, mx.bfloat16)
        )
        if sorted_indices:
            if on_gpu and aligned:
                idx_u32 = indices.astype(mx.uint32) if indices.dtype != mx.uint32 else indices
                x3 = x.reshape(int(idx_u32.shape[0]), 1, self.input_dims)
                y = prefill_moe_tiles.switch_down(self, x3, idx_u32)
                if y is None:
                    raise RuntimeError(
                        "Lut4SwitchLinear failed to dispatch prefill_moe_tiles; refusing affine fallback"
                    )
                return y.reshape(*x.shape[:-1], self.output_dims)
            y2 = _lut4_indexed_mm_ref(
                x.reshape(-1, self.input_dims),
                self.lut4_weight,
                self.scales,
                indices.reshape(-1),
                group_size=self.group_size,
                signs=self.hadamard_in_signs,
                hadamard_block=self.hadamard_block,
                sign_mode=self.sign_mode,
            )
            return y2.reshape(*x.shape[:-1], self.output_dims)

        if on_gpu and aligned:
            from mlx_lm.models.switch_layers import _scatter_unsort

            n_pairs = int(indices.size)
            n_rows = int(x.size) // self.input_dims
            if n_rows == n_pairs:
                # Pair-shaped activations (e.g. unfused SwitchGLU down_proj with one row
                # per routed expert): map each sorted position to its own pair index.
                flat = indices.reshape(-1)
                order = mx.argsort(flat)
                inv_order = moe_sorted_gather.inverse_permutation(order)
                row_map = order.astype(mx.uint32)
                idx_u32 = flat[order]
                tokens = x.reshape(n_rows, 1, self.input_dims)
            else:
                tokens, row_map, idx_u32, inv_order = moe_sorted_gather.sort_rows(x, indices)
            y = prefill_moe_tiles.down(
                tokens,
                self.lut4_weight,
                self.scales,
                None,
                idx_u32,
                group_size=self.group_size,
                bits=4,
                mode="lut4_lm",
                row_map=row_map,
                signs=self.hadamard_in_signs,
                hadamard_block=self.hadamard_block,
                sign_mode=self.sign_mode,
            )
            if y is None:
                raise RuntimeError(
                    "Lut4SwitchLinear failed to dispatch prefill_moe_tiles (unsorted); refusing affine fallback"
                )
            return _scatter_unsort(y, inv_order, indices.shape)

        flat_idx = indices.reshape(-1)
        x_flat = x.reshape(-1, self.input_dims)
        if int(x_flat.shape[0]) == int(flat_idx.shape[0]):
            rmap = None
        else:
            k_rep = int(flat_idx.shape[0]) // int(x_flat.shape[0])
            rmap = mx.repeat(mx.arange(int(x_flat.shape[0]), dtype=mx.uint32), k_rep)
        y2 = _lut4_indexed_mm_ref(
            x_flat,
            self.lut4_weight,
            self.scales,
            flat_idx,
            group_size=self.group_size,
            signs=self.hadamard_in_signs,
            hadamard_block=self.hadamard_block,
            sign_mode=self.sign_mode,
            row_map=rmap,
        )
        return y2.reshape(*indices.shape, 1, self.output_dims)


class _FusedGateUpSwitchGLU(nn.Module):
    """SwitchGLU with gate_proj and up_proj concatenated into ONE
    gather_qmm (N=2*moe_intermediate) for the small-M decode/verify regime.

    Supports both ``mode="affine"`` (``gu_weight``, ``gu_scales``, ``gu_biases``)
    and ``mode="lut4_lm"`` (distinct ``gu_lut4_weight`` without ``gu_weight``,
    ``gu_scales``, ``gu_biases=None``, optional shared ``gu_hadamard_in_signs``).
    """

    # Set when the pack does not fit in memory: mtplx.expert_stream_qwen4.RoutedExperts.
    stream: Any = None

    def __init__(
        self,
        down_proj,
        gu_weight,
        gu_scales,
        gu_biases,
        group_size,
        bits,
        mode,
        *,
        gu_hadamard_in_signs: Optional[mx.array] = None,
        hadamard_block: int = 0,
        sign_mode: str = "pre",
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = str(mode)
        self.down_proj = down_proj
        if self.mode == "lut4_lm":
            if self.bits != 4 or self.group_size not in _LUT4_SUPPORTED_GROUPS:
                raise ValueError(
                    f"lut4_lm _FusedGateUpSwitchGLU invalid bits={self.bits}/group_size={self.group_size}"
                )
            if gu_biases is not None:
                raise ValueError("lut4_lm _FusedGateUpSwitchGLU requires gu_biases=None")
            hb = int(hadamard_block)
            if hb not in (0, 32):
                raise ValueError(f"lut4_lm _FusedGateUpSwitchGLU invalid hadamard_block={hb}")
            if str(sign_mode) != "pre":
                raise ValueError(f"lut4_lm _FusedGateUpSwitchGLU invalid sign_mode={sign_mode!r}")
            if gu_hadamard_in_signs is not None and hb != 32:
                raise ValueError("lut4_lm _FusedGateUpSwitchGLU has signs with hadamard_block=0")
            self.gu_lut4_weight = gu_weight
            self.gu_scales = gu_scales
            self.gu_biases = None
            self.gu_hadamard_in_signs = gu_hadamard_in_signs
            self.hadamard_block = hb
            self.sign_mode = str(sign_mode)
        else:
            self.gu_weight = gu_weight
            self.gu_scales = gu_scales
            self.gu_biases = gu_biases
        # Built ONLY at sanitize time with placeholder params that strict
        # load_weights replaces by the lazily concatenated pack tensors.

    def _gu(self, x, idx, sorted_indices=False):
        if self.mode == "lut4_lm":
            raise RuntimeError(
                "lut4_lm _FusedGateUpSwitchGLU refused affine gather_qmm path"
            )
        # Expert-sorted (prefill-width) calls take the sorted-rows guard; the
        # decode and verify widths keep calling MLX directly.
        gather = moe_sorted_gather.gather_qmm if sorted_indices else mx.gather_qmm
        gu = gather(
            x,
            self.gu_weight,
            self.gu_scales,
            self.gu_biases,
            rhs_indices=idx,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )
        return mx.split(gu, 2, axis=-1)

    def __call__(self, x, indices) -> mx.array:
        from mlx_lm.models.switch_layers import _scatter_unsort

        if self.stream is not None:
            return self._from_slots(x, indices)
        has_lut4 = self.mode == "lut4_lm" or str(getattr(self.down_proj, "mode", "affine")) == "lut4_lm"
        if indices.size < 64 and not has_lut4:
            # Decode and verify widths: unsorted, straight to MLX.
            x = mx.expand_dims(x, (-2, -3))
            gate, up = self._gu(x, indices, sorted_indices=False)
            x = self.down_proj(nn.silu(gate) * up, indices, sorted_indices=False)
            return x.squeeze(-2)
        y, inv_order = self._sorted(x, indices)
        return _scatter_unsort(y, inv_order, indices.shape).squeeze(-2)

    def _from_slots(self, x, indices) -> mx.array:
        """``__call__`` with part of the experts on the SSD."""

        if not self.stream.serves_round(indices.size):
            out, back = self.stream.prompt(self, x, indices, None)
            return out[back].reshape(*indices.shape, -1)
        _jobs, slots = self.stream.place(indices.reshape(-1), indices)
        x = mx.expand_dims(x, (-2, -3))
        gate, up = self._gu(x, slots)
        return self.stream.ran(self.down_proj(nn.silu(gate) * up, slots)).squeeze(-2)

    def _sorted(self, x, indices, *, scores: Optional[mx.array] = None, ordered=None):
        """Expert outputs ``[rows * top_k, 1, hidden]`` in expert-sorted order and
        the permutation that unsorts them.  The rows are sorted the way mlx-lm's
        gather-sort sorts them; on a tensor-unit GPU one kernel reads each token
        row in place through the sort's row map and writes ``silu(gate) * up``
        (optionally pre-weighted by ``scores`` in the same epilogue).
        """

        from mtplx.kernels import prefill_moe_tiles, prompt_expert_rows

        schedule = None
        if scores is not None:
            tokens, row_map, idx, inv_order, sorted_scores = (
                moe_sorted_gather.sort_rows_weighted(x, indices, scores)
            )
            h = prefill_moe_tiles.switch_gate_up(self, tokens, row_map, idx)
            if h is not None:
                rw = sorted_scores.reshape(-1, 1, 1)
                if sorted_scores.dtype == mx.float32:
                    h = (h.astype(mx.float32) * rw).astype(tokens.dtype)
                else:
                    h = h * rw
        else:
            if ordered is None:
                tokens, row_map, idx, inv_order = moe_sorted_gather.sort_rows(x, indices)
            else:
                tokens = x.reshape(-1, 1, x.shape[-1])
                row_map, idx, inv_order, schedule = ordered
            sorted_scores = None
            # Prefill chunks: either product on per-expert tiles when its switch is
            # set (mtplx.kernels.prefill_moe_tiles; None, the shipped call, otherwise).
            h = prefill_moe_tiles.switch_gate_up(self, tokens, row_map, idx, verify_schedule=schedule)
        # Below four rows an expert MLX adds every row up by itself; the same sums, several rows at a time.
        plain = self.mode != "lut4_lm" or str(getattr(self.down_proj, "mode", "affine")) != "lut4_lm"
        few = prompt_expert_rows.stretches_of(idx, int(self.down_proj.num_experts)) if plain else None
        if h is None and self.mode != "lut4_lm":
            h = prompt_expert_rows.gate_up(self, tokens, row_map, idx, few, sorted_scores)
        if h is None:
            if self.mode == "lut4_lm":
                k_dim = int(self.gu_lut4_weight.shape[2]) * 8
                n_dim = int(self.gu_lut4_weight.shape[1])
                aligned = (
                    n_dim % prefill_moe_tiles.BN == 0
                    and k_dim % prefill_moe_tiles.BK == 0
                    and tokens.dtype in (mx.float16, mx.bfloat16)
                )
                if _is_gpu_metal_context() and aligned:
                    raise RuntimeError(
                        "lut4_lm switch_gate_up failed to dispatch prefill_moe_tiles; refusing affine fallback"
                    )
                gu_2d = _lut4_indexed_mm_ref(
                    tokens.reshape(-1, k_dim),
                    self.gu_lut4_weight,
                    self.gu_scales,
                    idx,
                    group_size=self.group_size,
                    signs=self.gu_hadamard_in_signs,
                    hadamard_block=self.hadamard_block,
                    sign_mode=self.sign_mode,
                    row_map=row_map,
                )
                g_t, u_t = mx.split(gu_2d, 2, axis=-1)
                h = (nn.silu(g_t) * u_t).reshape(int(idx.shape[0]), 1, n_dim // 2)
                if sorted_scores is not None:
                    rw = sorted_scores.reshape(-1, 1, 1)
                    if sorted_scores.dtype == mx.float32:
                        h = (h.astype(mx.float32) * rw).astype(tokens.dtype)
                    else:
                        h = h * rw
            else:
                h = moe_sorted_gather.swiglu_rows(
                    tokens,
                    row_map,
                    self.gu_weight,
                    self.gu_scales,
                    self.gu_biases,
                    idx,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode=self.mode,
                    row_weights=sorted_scores,
                )
        y = prefill_moe_tiles.switch_down(self.down_proj, h, idx, verify_schedule=schedule)
        if y is None:
            if str(getattr(self.down_proj, "mode", "affine")) == "lut4_lm":
                y = self.down_proj(h, idx, sorted_indices=True)
            else:
                y = prompt_expert_rows.down(self.down_proj, h, idx, few)
                if y is None:
                    y = moe_sorted_gather.switch_linear(self.down_proj, h, idx, sorted_indices=True)
        return y, inv_order

    def sorted_experts(self, x, indices, *, scores: Optional[mx.array] = None):
        """The expert outputs in expert-sorted order, ``[rows * top_k, hidden]``,
        with the inverse permutation that unsorts them: ``__call__`` for the
        sorted regime (64 or more routed rows) minus its final unsort."""

        if self.stream is not None:
            return self.stream.prompt(self, x, indices, scores)
        y, inv_order = self._sorted(x, indices, scores=scores)
        return y.reshape(y.shape[0], -1), inv_order


#: Prefill forwards at least this wide run their dense quantized projections as
#: one dequantize plus a dense GEMM (MTPLX_QWEN4_PREFILL_DQ_GEMM).  Lowered
#: from 2048 to 512 so tail prefill chunks (e.g. 593 or 1,582 tokens) stay on
#: the fast dense GEMM lane on M5+ tensor-unit GPUs (bit-identical to stock
#: quantized_matmul at 512..4096 rows, transient single-layer weight copy only).
_PREFILL_DQ_GEMM_MIN_ROWS = 512


def _prefill_dq_gemm_applies(x: mx.array) -> bool:
    """Dequantize-then-GEMM for the wide prefill projections, on M5-class GPUs.

    On a tensor-unit (NAX) GPU at 2,048 rows and more, MLX's quantized matmul
    and a dense GEMM over the dequantized matrix are bit-identical on the
    Flash-Next projection shapes (4-bit g32 and 8-bit g64, 2,048 and 4,096
    rows; tests/test_qwen4_prefill_dq_gemm.py pins it), and taking the dense
    GEMM lets MLX schedule the one-off dequantize apart from the matmul, which
    measured 1-4% faster through mtplx serve on an M5 Max.

    Both halves of that are M5 receipts.  An M1 to M4 runs other kernels on
    each side (MLX's non-tensor-unit quantized matmul against its steel
    GEMM), writes a bf16 copy of every weight per call (84 MB for a GDN
    in_proj), and ``mx.dequantize`` rounds through a bf16 fused multiply-add
    that the GPU compiler may split into two roundings, where the quantized
    matmul rounds once from float.  So unset means on only where
    ``mtplx.nax_detect.nax_available()`` holds (read per call, so
    ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` rehearses the other Macs).  Decode
    and verify widths always keep the quantized matmul.
    ``MTPLX_QWEN4_PREFILL_DQ_GEMM=1`` forces the lane on any Mac (the A/B
    arm); ``=0`` turns it off everywhere.
    """

    raw = (os.environ.get("MTPLX_QWEN4_PREFILL_DQ_GEMM") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    if rows < _PREFILL_DQ_GEMM_MIN_ROWS or current_attention_phase() != "prefill":
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return nax_detect.nax_available()


def _projection(x, weight, scales, biases, *, group_size, bits, mode):
    """``x @ W.T`` for a quantized W, through prefill or S-Mode NAX verify lanes."""

    if _prefill_dq_gemm_applies(x):
        dense = mx.dequantize(
            weight, scales, biases, group_size=group_size, bits=bits, mode=mode
        )
        return mx.matmul(x, dense.T)
    if current_attention_phase() == "decode_verify":
        if bits == 4:
            from mtplx.kernels.nax_verify_qmm import (
                nax_q4_lossless_enabled,
                nax_q4_matmul,
                nax_q4_supported,
                resolve_q4_nontemporal,
                smode_nax_verify_active,
            )

            _lossless_q4 = (not smode_nax_verify_active()) and nax_q4_lossless_enabled()
            _q4_min_n = 2048 if (_lossless_q4 and os.environ.get("MTPLX_NAX_VERIFY_MIN_N") is None) else None
            if (smode_nax_verify_active() or _lossless_q4) and nax_q4_supported(
                x, weight, scales, biases, group_size=group_size, bits=bits, mode=mode, min_n=_q4_min_n
            ):
                _nt = resolve_q4_nontemporal(int(weight.shape[0]), int(x.shape[-1]), target_model=True)
                return nax_q4_matmul(x, weight, scales, biases, group_size=group_size, nontemporal_w=_nt)
        elif (
            bits == 8
            and int(group_size) == 64
            and str(mode or "affine") == "affine"
            and biases is not None
            and scales.dtype == x.dtype
            and biases.dtype == x.dtype
            and (os.environ.get("MTPLX_SMODE_DENSE_W8A8") or "1").strip().lower()
            not in {"0", "false", "no", "off"}
        ):
            from mtplx.kernels import nax_q8_matmul as _nq8
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            if smode_nax_verify_active() and _nq8.smode_enabled():
                in_k = int(x.shape[-1])
                rows_m = int(x.size // max(1, in_k))
                out_n = int(weight.shape[0])
                if _nq8.wins_smode_fence(
                    rows_m,
                    in_k,
                    out_n,
                    bits=8,
                    group_size=64,
                    mode="affine",
                    dtype=x.dtype,
                ):
                    out = _nq8.nax_q8_matmul(
                        mx.contiguous(x),
                        weight,
                        scales,
                        biases,
                        group_size=64,
                        nontemporal_w=True,
                    )
                    if out is not None:
                        return out
    return mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


def _linear(module, x):
    """``module(x)``, with prefill and opt-in S-Mode NAX verify lanes."""

    if current_attention_phase() == "decode_verify":
        from mtplx.kernels.nax_verify_qmm import (
            nax_q4_lossless_enabled,
            nax_q4_matmul,
            nax_q4_supported,
            resolve_q4_nontemporal,
            smode_nax_verify_active,
            smode_verify_q4_linear,
        )

        if smode_nax_verify_active():
            smode_pack = getattr(module, "_mtplx_smode_q4_pack", None)
            if smode_pack is not None:
                # Measured M5 Max batched-30L fastest route per (M, N, K):
                # - lm_head (N >= 65536): stock qmm4 wins at M<=4 (0.78 vs 1.27 ms) and M>=16 (1.06 vs 1.25 ms);
                #   nax_q4_matmul wins M=5..15 (1.20 vs 1.31 ms @ M=8, 1.47 vs 1.86 ms @ M=12).
                # - N >= 8192 (q_proj/qkv): qmm4 wins M<=4 (0.86 vs 1.18 ms); nax_q4_matmul wins M=5..16 (1.31 vs 3.00 ms @ M=16).
                # - 2048 <= N < 8192 (out_proj/o_proj): nax_q4_matmul wins M=5..8 (0.76-0.82 ms) and M<=4 when K>=4096;
                #   W4A8 INT8 NAX wins M=15..16 (1.10 vs 1.38 ms).
                w4, s4, b4, gs4 = smode_pack
                rows_m = int(x.size // max(1, int(x.shape[-1])))
                out_n = int(w4.shape[0])
                in_k = int(x.shape[-1])
                if (
                    os.environ.get("MTPLX_NAX_VERIFY_INT8") is None
                    and os.environ.get("MTPLX_NAX_VERIFY_MIN_N") is None
                    and os.environ.get("MTPLX_NAX_VERIFY_MIN_ROWS") is None
                    and mx.metal.is_available()
                    and mx.default_device() == mx.gpu
                ):
                    if out_n >= 65536 and rows_m <= 4:
                        return mx.quantized_matmul(
                            x, w4, s4, b4, transpose=True, group_size=gs4, bits=4
                        )
                    if out_n >= 8192 and rows_m <= 4:
                        return mx.quantized_matmul(
                            x, w4, s4, b4, transpose=True, group_size=gs4, bits=4
                        )
                    if 2048 <= out_n < 8192:
                        if rows_m >= 15:
                            from mtplx.kernels.nax_verify_qmm import (
                                nax_a8_verify_matmul,
                                nax_a8_verify_supported,
                            )

                            if nax_a8_verify_supported(
                                x, w4, s4, b4, group_size=gs4, bits=4, mode="affine", min_n=2048
                            ):
                                return nax_a8_verify_matmul(
                                    x, w4, s4, b4, group_size=gs4, bits=4
                                )
                        elif (5 <= rows_m <= 8) or (2 <= rows_m <= 4 and in_k >= 4096):
                            return smode_verify_q4_linear(x, smode_pack, min_n=2048)
                return smode_verify_q4_linear(x, smode_pack)
            if (
                hasattr(module, "weight")
                and hasattr(module, "scales")
                and not hasattr(module, "hadamard_in_signs")
                and "bias" not in module
                and int(getattr(module, "bits", 0) or 0) == 8
                and int(getattr(module, "group_size", 0) or 0) == 64
                and str(getattr(module, "mode", "affine") or "affine") == "affine"
                and (os.environ.get("MTPLX_SMODE_DENSE_W8A8") or "1").strip().lower()
                not in {"0", "false", "no", "off"}
            ):
                # Prefer single-SG device-A / wide-vocab nax_q8_matmul (1.46x-1.89x faster
                # than two-launch W8A8 INT8 NAX on M=10..16, e.g. lm_head 1.12 vs 1.92 ms,
                # gdn_in 0.072 vs 0.137 ms); fall back to nax_a8 only if MTPLX_NAX_Q8_MATMUL=0.
                rows_m = int(x.size // max(1, int(x.shape[-1])))
                in_k = int(x.shape[-1])
                out_n = int(module.weight.shape[0])
                biases8 = getattr(module, "biases", None)
                if (
                    biases8 is not None
                    and module.scales.dtype == x.dtype
                    and biases8.dtype == x.dtype
                ):
                    from mtplx.kernels import nax_q8_matmul as _nq8

                    if _nq8.smode_enabled() and _nq8.wins_smode_fence(
                        rows_m, in_k, out_n, bits=8, group_size=64, mode="affine", dtype=x.dtype
                    ):
                        return _nq8.nax_q8_matmul(
                            mx.contiguous(x),
                            module.weight,
                            module.scales,
                            biases8,
                            group_size=64,
                            nontemporal_w=True,
                        )
                if rows_m >= 10 and out_n >= 8192:
                    from mtplx.kernels.nax_verify_qmm import (
                        nax_a8_verify_matmul,
                        nax_a8_verify_supported,
                    )

                    if nax_a8_verify_supported(
                        x,
                        module.weight,
                        module.scales,
                        getattr(module, "biases", None),
                        group_size=64,
                        bits=8,
                        mode="affine",
                        min_n=8192,
                    ):
                        return nax_a8_verify_matmul(
                            x,
                            module.weight,
                            module.scales,
                            module.biases,
                            group_size=64,
                            bits=8,
                        )
            if (
                hasattr(module, "weight")
                and hasattr(module, "scales")
                and not hasattr(module, "hadamard_in_signs")
                and "bias" not in module
                and int(getattr(module, "bits", 0) or 0) == 4
                and nax_q4_supported(
                    x,
                    module.weight,
                    module.scales,
                    getattr(module, "biases", None),
                    group_size=int(getattr(module, "group_size", 64) or 64),
                    bits=4,
                    mode=str(getattr(module, "mode", "affine") or "affine"),
                )
            ):
                return nax_q4_matmul(
                    x,
                    module.weight,
                    module.scales,
                    module.biases,
                    group_size=int(getattr(module, "group_size", 64) or 64),
                    nontemporal_w=resolve_q4_nontemporal(
                        int(module.weight.shape[0]), int(x.shape[-1]), target_model=True
                    ),
                )
        elif (
            nax_q4_lossless_enabled()
            and hasattr(module, "weight")
            and hasattr(module, "scales")
            and not hasattr(module, "hadamard_in_signs")
            and "bias" not in module
            and int(getattr(module, "bits", 0) or 0) == 4
            and nax_q4_supported(
                x,
                module.weight,
                module.scales,
                getattr(module, "biases", None),
                group_size=int(getattr(module, "group_size", 64) or 64),
                bits=4,
                mode=str(getattr(module, "mode", "affine") or "affine"),
                min_n=2048 if os.environ.get("MTPLX_NAX_VERIFY_MIN_N") is None else None,
            )
        ):
            return nax_q4_matmul(
                x,
                module.weight,
                module.scales,
                module.biases,
                group_size=int(getattr(module, "group_size", 64) or 64),
                nontemporal_w=resolve_q4_nontemporal(
                    int(module.weight.shape[0]), int(x.shape[-1]), target_model=True
                ),
            )
    if (
        isinstance(module, nn.QuantizedLinear)
        and "bias" not in module
        and _prefill_dq_gemm_applies(x)
    ):
        return _projection(
            x,
            module.weight,
            module.scales,
            module.get("biases"),
            group_size=module.group_size,
            bits=module.bits,
            mode=getattr(module, "mode", "affine"),
        )
    return module(x)


class _FusedGateUpMLP(nn.Module):
    """Shared-expert MLP with gate_proj+up_proj as one quantized matmul
    (same fusion rationale and build-time contract as
    _FusedGateUpSwitchGLU; N=640 -> 1280)."""

    def __init__(self, down_proj, gu_weight, gu_scales, gu_biases, group_size, bits, mode):
        super().__init__()
        self.gu_weight = gu_weight
        self.gu_scales = gu_scales
        self.gu_biases = gu_biases
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.down_proj = down_proj

    def __call__(self, x) -> mx.array:
        gu = _projection(
            x,
            self.gu_weight,
            self.gu_scales,
            self.gu_biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        gate, up = mx.split(gu, 2, axis=-1)
        return _linear(self.down_proj, nn.silu(gate) * up)


class _FusedGDNInProj(nn.Module):
    """GDN qkv/z/b/a input projections as ONE quantized matmul.

    All four share the layer input row; at qL=1 they are four separate GEMV
    dispatches per GDN layer (35 layers = 140 dispatches/step). Row-axis
    concat of quantized packs is bit-exact per output row — each row's dot
    and its quant groups are unchanged — so the fused output just splits at
    the recorded row offsets. Same placeholder-at-build/load-fills contract
    as _FusedGateUpSwitchGLU."""

    def __init__(self, weight, scales, biases, group_size, bits, mode, splits):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self._splits = list(splits)  # cumulative row offsets: qkv|z|b|a

    def __call__(self, x):
        if current_attention_phase() == "decode_verify":
            smode_pack = getattr(self, "_mtplx_smode_q4_pack", None)
            if smode_pack is not None:
                from mtplx.kernels.nax_verify_qmm import (
                    smode_nax_verify_active,
                    smode_verify_q4_linear,
                )

                if smode_nax_verify_active():
                    y = smode_verify_q4_linear(x, smode_pack)
                    return mx.split(y, self._splits, axis=-1)
        y = _projection(
            x,
            self.weight,
            self.scales,
            self.biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return mx.split(y, self._splits, axis=-1)


def _trunk_width(model) -> int:
    """The hidden size every input projection of ``model``'s trunk reads.

    The sanitize-time fusions below recover a pack's bits and group size
    from its packed shapes, which takes the input width: Flash-Next's 2,560
    written here as a number would unpack any other trunk at the wrong bits
    without an error.
    """

    return int(model.language_model.args.hidden_size)


_LAYER_GDN_RE = re.compile(
    r"^(.*\.layers\.(\d+)\.linear_attn)\.in_proj_qkv\.weight$"
)
_GDN_IN_PROJS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


def _fuse_gdn_in_proj_sanitize(model, out: dict) -> dict:
    """Sanitize-time GDN input fusion (MTPLX_FUSED_GDN_INPROJ=1).

    Concatenates the four quantized input projections of every GDN layer
    along the output-rows axis on the LAZY weight dict (originals never
    materialize) and swaps in a _FusedGDNInProj child. Fuses only when all
    four are affine-quantized at one (group_size, bits); anything else keeps
    the stock modules."""
    if not _fused_gdn_in_proj_enabled():
        return out
    fused = 0
    hits = [
        (m.group(1), int(m.group(2)))
        for m in (_LAYER_GDN_RE.match(k) for k in list(out))
        if m is not None
    ]
    for prefix, idx in hits:
        parts = []
        for sub in _GDN_IN_PROJS:
            w = out.get(f"{prefix}.{sub}.weight")
            s = out.get(f"{prefix}.{sub}.scales")
            b = out.get(f"{prefix}.{sub}.biases")
            if w is None or s is None or b is None:
                parts = None
                break
            parts.append((w, s, b))
        if parts is None:
            continue
        k_words = parts[0][0].shape[-1]
        n_groups = parts[0][1].shape[-1]
        if any(w.shape[-1] != k_words or s.shape[-1] != n_groups for w, s, _ in parts):
            continue  # mixed packing: stay stock
        gdn = model.layers[idx].linear_attn
        k_in = _trunk_width(model)  # in_proj input dim = hidden (same contract as gate_up)
        if k_in % n_groups != 0:
            continue
        group_size = k_in // n_groups
        bits = (k_words * 32) // k_in
        if bits not in (4, 8):
            continue
        rows = [w.shape[0] for w, _, _ in parts]
        splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
        f_w = mx.concatenate([w for w, _, _ in parts], axis=0)
        f_s = mx.concatenate([s for _, s, _ in parts], axis=0)
        f_b = mx.concatenate([b for _, _, b in parts], axis=0)
        gdn.in_proj_fused = _FusedGDNInProj(
            mx.zeros(f_w.shape, dtype=f_w.dtype),
            mx.zeros(f_s.shape, dtype=f_s.dtype),
            mx.zeros(f_b.shape, dtype=f_b.dtype),
            group_size,
            bits,
            "affine",
            splits,
        )
        for sub in _GDN_IN_PROJS:
            gdn.pop(sub, None)
        out[f"{prefix}.in_proj_fused.weight"] = f_w
        out[f"{prefix}.in_proj_fused.scales"] = f_s
        out[f"{prefix}.in_proj_fused.biases"] = f_b
        for sub in _GDN_IN_PROJS:
            for part in ("weight", "scales", "biases"):
                out.pop(f"{prefix}.{sub}.{part}", None)
        fused += 1
    if fused:
        print(f"[qwen4_exp] sanitize fused GDN in_proj: {fused} layers", flush=True)
    return out


_LAYER_ATTN_RE = re.compile(r"^(.*\.layers\.(\d+)\.self_attn)\.q_proj\.weight$")
_QSA_QKV_PROJS = ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")


def _qsa_proj_quant_mode(qcfg: Any, full_key: str) -> str:
    """Resolve quantization mode for ``full_key`` from model quantization metadata."""
    default_mode = "affine"
    if isinstance(qcfg, dict):
        if qcfg.get("mode"):
            default_mode = str(qcfg["mode"]).lower()
        entry = qcfg.get(full_key)
        if entry is None and full_key.startswith("language_model."):
            entry = qcfg.get(full_key[len("language_model.") :])
        if isinstance(entry, dict) and entry.get("mode"):
            return str(entry["mode"]).lower()
    return default_mode


def _fuse_qsa_qkv_sanitize(model, out: dict) -> dict:
    """Sanitize-time QSA attention input fusion (MTPLX_FUSED_QSA_QKV, default ON).

    q/k/v and the indexer's qk projection all consume the layer input row;
    row-axis concat of the quantized packs is bit-exact per output row (same
    contract as the GDN in_proj fusion), so QSA attention layers run one
    shared-input projection instead of four. Biased, rotated, non-affine, or
    mixed-(bits, group_size, mode, dtype) projections stay unfused."""
    if not _fused_qsa_qkv_enabled():
        return out
    hits = [
        (m.group(1), int(m.group(2)))
        for m in (_LAYER_ATTN_RE.match(k) for k in list(out))
        if m is not None
    ]
    if not hits:
        return out
    qcfg = getattr(getattr(model, "args", None), "quantization", None) or getattr(
        getattr(getattr(model, "language_model", None), "args", None),
        "quantization",
        None,
    )
    k_in = _trunk_width(model)  # attention input dim = hidden (same contract as gate_up)
    if k_in <= 0:
        return out

    def _pack_spec(prefix: str, sub: str):
        key = f"{prefix}.{sub}"
        if (
            f"{key}.bias" in out
            or f"{key}.{_LUT4_WEIGHT_KEY}" in out
            or f"{key}.{_LUT4_SIGNS_KEY}" in out
        ):
            return None
        w = out.get(f"{key}.weight")
        s = out.get(f"{key}.scales")
        b = out.get(f"{key}.biases")
        if w is None or s is None or b is None:
            return None
        if w.ndim != 2 or s.ndim != 2 or b.ndim != 2:
            return None
        if w.dtype != mx.uint32 or s.dtype != b.dtype:
            return None
        if s.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            return None
        if w.shape[0] != s.shape[0] or s.shape != b.shape:
            return None
        k_words = int(w.shape[1])
        n_groups = int(s.shape[1])
        if n_groups <= 0 or k_in % n_groups != 0:
            return None
        group_size = k_in // n_groups
        if group_size not in (32, 64, 128):
            return None
        if (k_words * 32) % k_in != 0:
            return None
        bits = (k_words * 32) // k_in
        if bits not in (4, 8):
            return None
        mode = _qsa_proj_quant_mode(qcfg, key)
        if mode != "affine":
            return None
        return (w, s, b, (bits, group_size, mode, s.dtype))

    fused = 0
    for prefix, idx in hits:
        if ".mtp." in prefix or idx < 0 or idx >= len(model.layers):
            continue
        # An attention layer without an indexer keeps its three products: the
        # fused form is proven on layers that have one, and a trunk of
        # ordinary attention is outside the verify lane that asks for it.
        attn = getattr(model.layers[idx], "self_attn", None)
        if attn is None or getattr(attn, "indexer", None) is None:
            continue
        qkv_specs = [_pack_spec(prefix, sub) for sub in _QSA_QKV_PROJS[:3]]
        if any(spec is None for spec in qkv_specs):
            continue
        base_spec = qkv_specs[0][3]
        if any(spec[3] != base_spec for spec in qkv_specs[1:]):
            continue
        parts = [spec[:3] for spec in qkv_specs]
        fused_subs = list(_QSA_QKV_PROJS[:3])
        # Include the indexer projection only when its actual pack geometry,
        # mode, and scale/bias dtype match q/k/v; never infer bits/group_size
        # from names or config.
        idx_spec = _pack_spec(prefix, _QSA_QKV_PROJS[3])
        if idx_spec is not None and idx_spec[3] == base_spec:
            parts.append(idx_spec[:3])
            fused_subs.append(_QSA_QKV_PROJS[3])
        bits, group_size, mode, _scale_dtype = base_spec
        rows = [w.shape[0] for w, _, _ in parts]
        splits = [sum(rows[: i + 1]) for i in range(len(rows) - 1)]
        f_w = mx.concatenate([w for w, _, _ in parts], axis=0)
        f_s = mx.concatenate([s for _, s, _ in parts], axis=0)
        f_b = mx.concatenate([b for _, _, b in parts], axis=0)
        attn.qkv_fused = _FusedGDNInProj(
            mx.zeros(f_w.shape, dtype=f_w.dtype),
            mx.zeros(f_s.shape, dtype=f_s.dtype),
            mx.zeros(f_b.shape, dtype=f_b.dtype),
            group_size,
            bits,
            mode,
            splits,
        )
        for name in ("q_proj", "k_proj", "v_proj"):
            attn.pop(name, None)
        if "indexer.index_qk_proj" in fused_subs:
            attn.indexer.pop("index_qk_proj", None)
        out[f"{prefix}.qkv_fused.weight"] = f_w
        out[f"{prefix}.qkv_fused.scales"] = f_s
        out[f"{prefix}.qkv_fused.biases"] = f_b
        for sub in fused_subs:
            for part in ("weight", "scales", "biases"):
                out.pop(f"{prefix}.{sub}.{part}", None)
        fused += 1
    if fused:
        print(f"[qwen4_exp] sanitize fused QSA qkv: {fused} layers", flush=True)
    return out


def _fused_gate_up_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_GATE_UP") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_qsa_qkv_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_QSA_QKV") or "").strip().lower()
    return True if not raw else raw in {"1", "true", "yes", "on"}


def _ple_fast_decode_enabled() -> bool:
    raw = (os.environ.get("MTPLX_PLE_FAST_DECODE") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _qsa_dense_verify_fused_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QSA_DENSE_VERIFY_FUSED") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_gdn_in_proj_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_GDN_INPROJ") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_gdn_out_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_GDN_OUT") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_gdn_conv_norm_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_GDN_CONVNORM") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_gdn_step_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_GDN_STEP") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_conv_norm_rows_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_CONVNORM_VERIFY") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_conv_norm_rows_max_s() -> int:
    """Upper verify/copy row count for fused conv+silu+l2norm (default 6).

    Rounding-order lowering (Class B/C vs eager conv+silu+l2norm chain).
    Default stays at 6 (exact shipped Lossless ceiling) until teacher-anchored
    BF16/FP16 KL is verified for 7..16 rows; set ``MTPLX_GDN_CONV_NORM_MAX_S=16``
    for explicit opt-in or strict A/B ms/rd and KL checks.
    """
    raw = (os.environ.get("MTPLX_GDN_CONV_NORM_MAX_S") or "").strip()
    if not raw:
        return 6
    try:
        return max(1, min(16, int(raw)))
    except ValueError:
        return 6


def _qsa_gather_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QSA_GATHER") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _qsa_gather_decode_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QSA_GATHER_DECODE") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _qsa_gather_min_context() -> int:
    """Rows-gather engages only at/past this KV length. Below it the fused
    dense SDPA over full KV is cheaper (the gather trades one shared O(T)
    read for per-row O(S*K) materialized copies, and the S=1 lane's own
    receipt measured the copy overhead at -5.25% on short contexts). The
    break-even for verify widths lands in the tens of thousands of tokens,
    where the dense mask chain is also the within-request growth term."""
    try:
        return max(0, int(os.environ.get("MTPLX_QSA_GATHER_MIN_CONTEXT") or 16384))
    except ValueError:
        return 16384


def _qsa_gather_max_rows() -> int:
    """Rows-gather serves query widths 2..this (default 16: AR pipelining and
    batched/block-draft verify widths up to M=16). Copy-block rounds (25+ rows)
    multiply the gathered working set by S and stay on the dense path until measured."""
    try:
        return max(2, int(os.environ.get("MTPLX_QSA_GATHER_MAX_ROWS") or 16))
    except ValueError:
        return 16


def _qsa_flash_enabled() -> bool:
    raw = (os.environ.get("MTPLX_QSA_FLASH") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _qsa_score_tile_rows() -> int:
    """Prefill indexer scoring tile (MTPLX_QSA_SCORE_TILE_ROWS, 0 = off).

    The whole-chunk scores matmul stages [1, S, H, nb] fp32 plus its relu
    twin — ~2.1 GB per layer per 2048-chunk at 262K context, the dominant
    term in the #393 prefill transient. Tiling the query rows caps the live
    fp32 at tile/S of that with per-row-identical selection math (each
    row's dot, relu-sum, mask and top-k never see other rows). Opt-in
    until the per-tile eval sync cost is measured on GPU (no default flip
    without a receipt)."""
    try:
        return max(0, int(os.environ.get("MTPLX_QSA_SCORE_TILE_ROWS") or 0))
    except ValueError:
        return 0


def _fused_qsa_indexer_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_QSA_INDEXER") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_qsa_indexer_explicitly_disabled() -> bool:
    raw = os.environ.get("MTPLX_FUSED_QSA_INDEXER")
    return raw is not None and raw.strip().lower() in {"0", "false", "no", "off"}


def _compiled_qsa_indexer_enabled() -> bool:
    raw = (os.environ.get("MTPLX_COMPILED_QSA_INDEXER") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# Conservative (M1/M2 Apple7-8 <= 704-thread, CPU, and long-KV > 8192 OOM
# safety) small-q_len head-chunk budget. On M3-M6 GPUs with bounded dense KV
# banks (<= 8192 / <= 4096), ``vector_sdpa_qlen_heads_limit`` raises this
# cleanly (128 / 384, Class A exact) to eliminate Flash-Next GQA=12 chunking
# overhead (+36 launches/rd at M=4, +84 at M=9, +276 at q_len=32).
_VECTOR_SDPA_QLEN_HEADS_LIMIT = 32
_VECTOR_SDPA_MAX_QLEN = 32


def _verify_sdpa_head_chunk_enabled() -> bool:
    """MTPLX_QWEN4_VERIFY_SDPA_HEAD_CHUNK: keep the small-q_len verify SDPA on
    the fused kernel by splitting query heads.  Default ON; ``0``/``off`` opts
    out.  Resolved AT USE so the server's auto-arm/setdefault sequence (which
    can stamp env after this module imports) is honored, and tests can flip it.
    """

    raw = (os.environ.get("MTPLX_QWEN4_VERIFY_SDPA_HEAD_CHUNK") or "").strip().lower()
    return raw not in {"0", "off", "false", "no"}


# First-engagement receipt (host-only; printed once and surfaced in /health).
_VERIFY_SDPA_HEAD_CHUNK_ENGAGED: Optional[dict] = None


def _record_verify_sdpa_head_chunk(
    q_len: int, heads_per_chunk: int, chunks: int, n_kv_heads: int
) -> None:
    global _VERIFY_SDPA_HEAD_CHUNK_ENGAGED
    if _VERIFY_SDPA_HEAD_CHUNK_ENGAGED is not None:
        return
    _VERIFY_SDPA_HEAD_CHUNK_ENGAGED = {
        "engaged": True,
        "q_len": int(q_len),
        "heads_per_chunk": int(heads_per_chunk),
        "chunks": int(chunks),
        "n_kv_heads": int(n_kv_heads),
    }
    try:
        print(
            f"[mtplx] verify SDPA head-chunked: q_len={int(q_len)} "
            f"heads_per_chunk={int(heads_per_chunk)} chunks={int(chunks)}",
            flush=True,
        )
    except Exception:
        pass


def verify_sdpa_head_chunk_report() -> Optional[dict]:
    """Engagement receipt for /health, or None if the lane has not fired."""

    return (
        dict(_VERIFY_SDPA_HEAD_CHUNK_ENGAGED)
        if _VERIFY_SDPA_HEAD_CHUNK_ENGAGED is not None
        else None
    )


def reset_verify_sdpa_head_chunk_engagement() -> None:
    """Test hook: clear the one-shot engagement latch."""

    global _VERIFY_SDPA_HEAD_CHUNK_ENGAGED
    _VERIFY_SDPA_HEAD_CHUNK_ENGAGED = None


def _verify_sdpa_head_chunk_plan(
    q_len: int,
    n_q_heads: int,
    n_kv_heads: int,
    *,
    kv_len: Optional[int] = None,
    limit: Optional[int] = None,
    chip_tier: Optional[str] = None,
):
    """(heads_per_chunk, chunks) for the head-chunk band, or None to pass through.

    Chunk only the small-q_len band (``q_len <= _VECTOR_SDPA_MAX_QLEN``) whose
    ``q_len * gqa`` exceeds the effective per-tier limit (32 on M1/M2/CPU or
    ``kv_len > 8192``; 128 on M3-M6 for ``kv_len <= 8192``; 384 on M3-M6 for
    short dense banks ``kv_len <= 4096``). Wide prefill chunks (``q_len > 32``)
    always keep their single flash/dense-band call.
    """

    if n_kv_heads <= 0 or n_q_heads % n_kv_heads != 0:
        return None
    gqa = n_q_heads // n_kv_heads
    if gqa <= 0 or q_len <= 0:
        return None
    if limit is None:
        from mtplx.kernels.qsa_dense_band_sdpa import vector_sdpa_qlen_heads_limit

        eff_limit = vector_sdpa_qlen_heads_limit(kv_len=kv_len, chip_tier=chip_tier)
    else:
        eff_limit = max(_VECTOR_SDPA_QLEN_HEADS_LIMIT, int(limit))
    if not (q_len * gqa > eff_limit and q_len <= _VECTOR_SDPA_MAX_QLEN):
        return None
    heads_per_chunk = max(1, min(gqa, eff_limit // max(1, q_len)))
    chunks = n_kv_heads * ((gqa + heads_per_chunk - 1) // heads_per_chunk)
    return heads_per_chunk, chunks


def _sdpa_head_chunked(q, k, v, *, scale, mask, heads_per_chunk: int):
    """Fused SDPA over query-head chunks, each paired with its own single kv
    head so k/v is never GQA-expanded and no [n_heads, q_len, T] plane forms.

    Every chunk's ``q_len * (heads_in_chunk / 1) <= 32`` so it stays on the
    fused vector kernel.  The heads in one chunk all belong to the same kv
    head, so the per-head arithmetic is exactly the full GQA attention's;
    outputs concatenate back in head order.
    """

    B, n_q_heads, S, D = q.shape
    n_kv_heads = k.shape[1]
    gqa = n_q_heads // n_kv_heads
    qg = q.reshape(B, n_kv_heads, gqa, S, D)
    outs = []
    for j in range(n_kv_heads):
        kj = k[:, j : j + 1]
        vj = v[:, j : j + 1]
        for hs in range(0, gqa, heads_per_chunk):
            he = min(hs + heads_per_chunk, gqa)
            qc = qg[:, j, hs:he]  # [B, he-hs, S, D]
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    qc, kj, vj, scale=scale, mask=mask
                )
            )
    return mx.concatenate(outs, axis=1)


#: Prefill forwards at least this wide take the fused masked-softmax route
#: for their dense-band attention.
_QSA_DENSE_BAND_SDPA_MIN_ROWS = 32


def _qsa_dense_band_sdpa_applies(q: mx.array, k: mx.array, mask) -> bool:
    """The dense band's SDPA with the mask inside the score GEMM, opt-in.

    Only prefill forwards of 32 rows or more whose stock call is MLX's unfused
    fallback (head dim 256, boolean ``[1, 1, S, T]`` mask; see
    ``qsa_dense_band_sdpa.dense_band_eligible``).  Bit-identical to the stock
    call in the unit tests and at the stock call's peak memory plus one
    ``[S, T]`` bf16 plane; it stays opt-in until a whole-model parity run on
    real prompts confirms it.  ``MTPLX_QSA_DENSE_BAND_SDPA=1`` turns it on.
    """

    raw = (os.environ.get("MTPLX_QSA_DENSE_BAND_SDPA") or "0").strip().lower()
    if raw not in {"1", "true", "yes", "on"}:
        return False
    if q.ndim != 4 or int(q.shape[2]) < _QSA_DENSE_BAND_SDPA_MIN_ROWS:
        return False
    if current_attention_phase() != "prefill":
        return False
    from mtplx.kernels.qsa_dense_band_sdpa import dense_band_eligible

    return dense_band_eligible(q, k, mask)


#: One key of a row's mask while it is made from the chosen blocks (``_qsa_blocks_to_dense_mask``): the blocks, the keys they
#: stand for and what those are compared with.
_DENSE_MASK_BYTES_PER_KEY = 3


def _dense_row_bytes(heads: int, shared: int, keys: int, most_blocks: Optional[int], dtype: mx.Dtype) -> int:
    """What one row of a prompt piece holds while it reads the whole chat of ``keys`` keys through a mask.

    On an M1 to M4 both tables of ``prompt_attention`` and its own row of the mask.  Where the library multiplies every key:
    one table as wide as the chat, which it turns from scores into probabilities in place."""

    from mtplx.kernels import prefill_dense_rows, prompt_attention

    tables = prompt_attention.table_bytes(heads, shared, keys, most_blocks, dtype)
    if tables is None:
        return prefill_dense_rows.score_plane_bytes(heads, 1, keys, dtype.size)
    return tables + _DENSE_MASK_BYTES_PER_KEY * keys


def _prefill_dense_row_slices_apply(q: mx.array, k: mx.array, mask, most_blocks: Optional[int] = None) -> bool:
    """Dense prefill attention in query-row slices (mtplx.kernels.prefill_dense_rows).

    The module decides: with ``MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE`` unset the
    slices are on where this Mac has little memory beside the model and off
    elsewhere, a number is that slice height on any Mac and ``0`` is the
    single call.  This guard used to return early while the switch was unset,
    so the automatic rule never ran and the wide-chunk memory bill, which
    follows the module, charged a slice for a plane that was whole.
    Prefill forwards only: the slices are evaluated one at a time, which a
    compiled verify trace must never do.
    """

    if current_attention_phase() != "prefill" or in_compiled_step_body():
        return False
    from mtplx.kernels import prefill_dense_rows

    row_bytes = _dense_row_bytes(int(q.shape[1]), int(k.shape[1]), int(k.shape[2]), most_blocks, q.dtype)
    return prefill_dense_rows.applies(q, k, mask, row_bytes)


_PREFILL_DENSE_F32_SLICE_ROWS = 512


def _prefill_dense_float32_applies(q: mx.array, mask) -> bool:
    """``MTPLX_QWEN4_PREFILL_DENSE_F32=1``: a measuring instrument.

    The dense prefill lane computes its scores and probabilities in the cache
    dtype (bf16: 8 bits of mantissa on every score).  With this switch a dense
    prefill forward computes them in float32 instead, 512 query rows at a
    time, and rounds only the result.  A run with the sparse lanes held off
    (``MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=0`` and a prompt under the general
    crossover) is then the exactness yardstick for both lanes: the logits
    either lane should be compared WITH, where comparing the lanes with each
    other only says that one of them moved.  Slow and memory-hungry by
    design; nothing reads it unless the switch is set.
    """

    if not os.environ.get("MTPLX_QWEN4_PREFILL_DENSE_F32"):
        return False
    if current_attention_phase() != "prefill" or in_compiled_step_body():
        return False
    return (
        mask is not None
        and q.ndim == 4
        and int(q.shape[2]) >= 32
        and q.dtype in (mx.bfloat16, mx.float16)
    )


def _prefill_dense_float32(q, k, v, *, scale, mask):
    """Dense masked attention with float32 arithmetic, in the input dtype."""

    keys = k.astype(mx.float32)
    values = v.astype(mx.float32)
    rows = int(q.shape[2])
    pieces = []
    for start in range(0, rows, _PREFILL_DENSE_F32_SLICE_ROWS):
        stop = min(rows, start + _PREFILL_DENSE_F32_SLICE_ROWS)
        piece = mx.fast.scaled_dot_product_attention(
            q[:, :, start:stop].astype(mx.float32),
            keys,
            values,
            scale=scale,
            mask=mask[..., start:stop, :],
        ).astype(q.dtype)
        # One slice's score plane alive at a time.
        mx.eval(piece)
        pieces.append(piece)
    return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=2)


def _prefill_dense_slice(q, k, v, *, scale, mask, most_blocks=None):
    """A dense prefill attention over the rows of one slice, or of the whole
    forward: MLX's fallback in the cheapest form with its bits.
    ``most_blocks``: no row of the mask sees more blocks of 4 keys than that."""

    if _qsa_dense_band_sdpa_applies(q, k, mask):
        from mtplx.kernels.qsa_dense_band_sdpa import dense_band_sdpa

        return dense_band_sdpa(q, k, v, scale=scale, mask=mask)
    if current_attention_phase() == "prefill" and not in_compiled_step_body():
        from mtplx.kernels import prompt_attention

        # M1 to M4: only the tiles a row sees
        out = prompt_attention.prompt(q, k, v, scale=scale, mask=mask, most_blocks=most_blocks)
        if out is not None:
            return out
    return _verify_sdpa(q, k, v, scale=scale, mask=mask)


def verify_route_max_rows() -> int:
    """The widest forward that takes a verify window's routes in every layer.

    Below every prefill-width threshold a forward keeps the per-row routes of
    a verify window, whose eager spelling is the compiled verifier's (the
    shared-expert, attention output and inject gates under the verify gate
    contract of mtplx/attention_math.py). From the narrowest threshold up it
    takes prefill routes instead: the fused MoE combine (its shared-expert
    sigmoid is the stock one), the hyper-connection prefill read and compiled
    write, the GDN prefill kernels and the dense-band SDPA. None of those was
    proven equal to a compiled trace, so a compiled replay of a wider window
    would not be the eager forward it replaces.
    """

    return (
        min(
            _HC_COMPILE_MIN_ROWS,
            _GDN_GATED_NORM_MIN_ROWS,
            _GDN_PREFILL_PREWORK_MIN_ROWS,
            _MOE_PREFILL_COMBINE_MIN_ROWS,
            _QSA_DENSE_BAND_SDPA_MIN_ROWS,
        )
        - 1
    )


def _expert_count_harvest(cache) -> None:
    """MTPLX_QWEN4_EXPERT_COUNT (a measuring switch, off by default): write the
    round's routing before its captures are dropped (kernels/expert_count.py)."""

    from mtplx.kernels import expert_count

    if expert_count.enabled():
        expert_count.harvest_cache(cache)


#: Set by the dense attention exit while launch cut ``qsa_epilogue`` will take
#: the SDPA head chunks: ``_verify_sdpa`` then returns them unconcatenated.
_VERIFY_SDPA_AS_PARTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qwen4_exp_verify_sdpa_as_parts", default=False
)


def _sdpa_causal_maybe_pad16(q, k, v, *, scale, mask):
    """Route narrow causal verify SDPA (D=256) onto M5 NAX Steel Flash-Attn via
    zero-copy-KV left-padding of ``q`` to 16 rows.

    For ``mask == "causal"``, row ``r`` attends to keys ``<= (kv_len - q_len) + r``.
    Placing the ``S`` live query rows at ``[16 - S .. 15]`` preserves the exact
    causal endpoint ``(kv_len - 16) + (16 - S) + i == (kv_len - S) + i`` with zero
    K/V copy and zero mask tensor allocation.
    """
    if (
        isinstance(mask, str)
        and mask == "causal"
        and q.ndim == 4
        and q.dtype in (mx.bfloat16, mx.float16)
        and int(q.shape[3]) == 256
        and int(k.shape[2]) >= 16
        and (os.environ.get("MTPLX_QWEN4_SDPA_PAD16") or "1").strip().lower()
        not in {"0", "false", "no", "off"}
    ):
        s_len = int(q.shape[2])
        kv_len = int(k.shape[2])
        want = (5 <= s_len <= 15) or (2 <= s_len <= 4 and kv_len <= 4096)
        if want:
            from mtplx import nax_detect

            if mx.metal.is_available() and mx.default_device() == mx.gpu and nax_detect.nax_available():
                pad_n = 16 - s_len
                qp = mx.pad(q, [(0, 0), (0, 0), (pad_n, 0), (0, 0)])
                out_p = mx.fast.scaled_dot_product_attention(
                    qp, k, v, scale=scale, mask="causal"
                )
                return out_p[:, :, pad_n:, :]
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def _verify_sdpa_parts(q, k, v, *, scale, mask) -> list:
    """``_verify_sdpa`` before its concatenation: the head chunks, in head order.

    One element when the call is not chunked.  The attention epilogue reads
    the chunks where SDPA wrote them (launch cut ``qsa_epilogue``).
    """

    n_q_heads = q.shape[1]
    S = q.shape[2]
    n_kv_heads = k.shape[1]
    kv_len = int(k.shape[2])
    if _verify_sdpa_head_chunk_enabled():
        plan = _verify_sdpa_head_chunk_plan(S, n_q_heads, n_kv_heads, kv_len=kv_len)
        if plan is not None:
            heads_per_chunk, chunks = plan
            _record_verify_sdpa_head_chunk(S, heads_per_chunk, chunks, n_kv_heads)
            B, _, _, D = q.shape
            gqa = n_q_heads // n_kv_heads
            qg = q.reshape(B, n_kv_heads, gqa, S, D)
            outs = []
            for j in range(n_kv_heads):
                kj = k[:, j : j + 1]
                vj = v[:, j : j + 1]
                for hs in range(0, gqa, heads_per_chunk):
                    he = min(hs + heads_per_chunk, gqa)
                    outs.append(
                        mx.fast.scaled_dot_product_attention(
                            qg[:, j, hs:he], kj, vj, scale=scale, mask=mask
                        )
                    )
            return outs
    return [_sdpa_causal_maybe_pad16(q, k, v, scale=scale, mask=mask)]


def _attention_epilogue_takes_parts(gate_heads: mx.array) -> bool:
    """True when launch cut ``qsa_epilogue`` is on for this forward (it reads
    the SDPA head chunks one by one; otherwise SDPA concatenates them itself,
    as shipped)."""

    if current_attention_phase() != "decode_verify" or not (
        gate_heads.dtype in (mx.bfloat16, mx.float16) or in_compiled_step_body()
    ):
        return False
    from mtplx.kernels import launch_cuts, qsa_epilogue

    return launch_cuts.serves(qsa_epilogue.CUT)


def _attention_epilogue_row_applies(gate_heads: mx.array) -> bool:
    """True for an eager call outside a verify forward where launch cut
    ``qsa_epilogue_row`` is on: there the gate is the standalone sigmoid and a
    separate multiply (``attention_gate``), which the cut's table holds.  A
    compiled body fuses the two another way and keeps the stock chain."""

    if gate_heads.dtype != mx.bfloat16 and gate_heads.dtype != mx.float16:
        return False
    if current_attention_phase() not in ("unknown", "ar_decode"):
        return False
    from mtplx.compile_state import compile_trace_active
    from mtplx.kernels import launch_cuts, qsa_epilogue

    if compile_trace_active() or launch_cuts.call_context() == launch_cuts.COMPILED:
        return False
    return launch_cuts.serves(qsa_epilogue.ROW_CUT)


def _attention_epilogue(
    parts: list, gate_heads: mx.array, gate: mx.array, B: int, S: int
) -> mx.array:
    """``[B, S, heads * dim]``: the attention output in row layout, gated.

    ``parts`` are SDPA outputs ``[B, heads_i, S, dim]`` in head order,
    ``gate_heads`` is the gate as the projection wrote it, ``[B, S, heads,
    dim]``, and ``gate`` its ``[B, S, heads * dim]`` reshape.  On a verify
    forward the launch cut ``qsa_epilogue`` does the concatenation, the
    transpose, the gate's reshape and the gate multiply in one launch, bit for
    bit; everything else runs the chain below, which is the shipped one.
    """

    if _attention_epilogue_takes_parts(gate_heads):
        from mtplx.kernels import launch_cuts, qsa_epilogue

        why = qsa_epilogue.serves(parts, gate_heads)
        if why is None:
            launch_cuts.engaged(qsa_epilogue.CUT)
            return qsa_epilogue.gated_output(parts, gate_heads)
        launch_cuts.declined(qsa_epilogue.CUT, why)
    elif S == 1 and B == 1 and _attention_epilogue_row_applies(gate_heads):
        # One row outside a verify forward (a draft step, the eager one-row
        # decode forward): launch cut qsa_epilogue_row, the same kernel with
        # the standalone sigmoid's table.
        from mtplx.kernels import launch_cuts, qsa_epilogue

        why = qsa_epilogue.serves_row(parts, gate_heads)
        if why is None:
            launch_cuts.engaged(qsa_epilogue.ROW_CUT)
            return qsa_epilogue.gated_output(
                parts, gate_heads, qsa_epilogue.plain_table(gate_heads.dtype)
            )
        launch_cuts.declined(qsa_epilogue.ROW_CUT, why)
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
    return attention_gate(out, gate)


def _verify_sdpa(q, k, v, *, scale, mask):
    """SDPA that stays on the fused kernel across the small-q_len verify band.

    MLX's fused vector-attention kernel requires ``q_len * (n_q_heads /
    n_kv_heads) <= 32``; a multi-row speculative verify over a long KV
    (q_len 3-8 x GQA 12) exceeds it and falls to an unfused path that
    materializes the ``[n_q_heads, q_len, T]`` fp32 score plane (O(T)) and
    GQA-expands k/v -- the term that tips a 262K-context decode over the Metal
    limit (kIOGPUCommandBufferCallbackErrorOutOfMemory).  Splitting the query
    heads keeps every dispatch on the bounded fused kernel with no O(T) plane.

    This is the one function every dense attention exit calls.  When the exit
    has set ``_VERIFY_SDPA_AS_PARTS`` (launch cut ``qsa_epilogue`` is about to
    read the head chunks where SDPA wrote them) it returns the list of chunks
    instead of their concatenation; the SDPA calls are the same.
    """

    if _VERIFY_SDPA_AS_PARTS.get():
        return _verify_sdpa_parts(q, k, v, scale=scale, mask=mask)
    n_q_heads = q.shape[1]
    S = q.shape[2]
    n_kv_heads = k.shape[1]
    kv_len = int(k.shape[2])
    if _verify_sdpa_head_chunk_enabled():
        plan = _verify_sdpa_head_chunk_plan(S, n_q_heads, n_kv_heads, kv_len=kv_len)
        if plan is not None:
            heads_per_chunk, chunks = plan
            _record_verify_sdpa_head_chunk(S, heads_per_chunk, chunks, n_kv_heads)
            return _sdpa_head_chunked(
                q, k, v, scale=scale, mask=mask, heads_per_chunk=heads_per_chunk
            )
    return _sdpa_causal_maybe_pad16(q, k, v, scale=scale, mask=mask)


def qsa_prefill_lane_auto_supported() -> bool:
    """Device gate for the auto default: the lane's fast consumer must exist.

    The producer only emits the ``("flash_prefill", ids, valid)`` tuple when
    this returns True, so it must name EVERY fast consumer of that tuple.
    Two exist:

    * Metal 4 TensorOps (NAX) machines take ``qsa_prefill_flash``: GPU
      generation 17 or newer on macOS 26.2 or newer, which today means M5.
      An M4 reports generation 16 (``applegpu_g16s``) and is NOT one.
    * M1 to M4 machines have no tensor units and can never take that
      kernel, but they can take the vendored Steel sparse-GQA kernel when it
      is built and probed.

    Machines with neither would ride the eager selector into the dense-mask
    reconstruction — pure tax — so auto stays off there until the portable
    gather tier carries its own receipts on that hardware class.

    ``MTPLX_QSA_PREFILL=0`` remains the master kill switch above this, and
    ``MTPLX_QSA_PREFILL_DIRECT=0`` (honored inside
    ``qsa_prefill_direct_ready``) removes the direct consumer from this
    answer, so killing the direct lane on an M3 also disarms the producer
    instead of leaving it selecting for nobody.
    """

    try:
        import mlx.core as _mx

        if not _mx.metal.is_available() or _mx.default_device() != _mx.gpu:
            return False
        from mtplx.kernels.qsa_indexer_select import (
            qsa_indexer_select_nax_available,
        )

        if bool(qsa_indexer_select_nax_available()):
            return True
        from mtplx.kernels.qsa_prefill_direct import qsa_prefill_direct_ready

        return bool(qsa_prefill_direct_ready())
    except Exception:
        return False


def _qsa_prefill_enabled() -> bool:
    """Large-S score -> top-k -> sparse-attention pipeline resolution.

    Explicit env wins both ways. Unset resolves AUTO: on where the NAX flash
    kernel is supported (2026-08-30 ABBA receipts, Flash-Next M5 Max 128GB:
    flat at/below the 32K crossover both orders, +34.8% paired at 98K,
    810 tok/s at 131K, and 262K cold prefill completing at 87.4 GB peak on
    the machine class that previously wedged — issue #393), off elsewhere.
    """

    raw = (os.environ.get("MTPLX_QSA_PREFILL") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        # Even an explicit ON must fail closed to dense when the Metal SDK
        # cannot compile the MPP pipelines (macOS 27, issue #404): honoring
        # the env verbatim there turns into a guaranteed mid-request 500.
        # The probe prints its own diagnostic when it says no.
        return _qsa_prefill_producer_compile_ok()
    return qsa_prefill_lane_auto_supported() and _qsa_prefill_producer_compile_ok()


def _qsa_prefill_producer_compile_ok() -> bool:
    from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available

    # The portable producer uses bounded MLX score tiles when NAX is absent
    # (qsa_indexer_prefill_metal). It never dispatches the MPP score kernel.
    # Requiring that unrelated kernel to compile disables the Steel consumer
    # on M1-M4 even after a valid native extension has been installed.
    return not qsa_indexer_select_nax_available() or _qsa_prefill_mpp_compile_ok()


def _qsa_prefill_mpp_compile_ok() -> bool:
    try:
        from mtplx.kernels.qsa_prefill_probe import (
            qsa_prefill_mpp_compile_supported,
        )

        return bool(qsa_prefill_mpp_compile_supported())
    except Exception:
        return False


def _qsa_prefill_min_rows() -> int:
    """Keep decode/short verify lanes separate from matrix-shaped prefill."""

    try:
        return max(2, int(os.environ.get("MTPLX_QSA_PREFILL_MIN_ROWS") or 32))
    except ValueError:
        return 32


def _qsa_prefill_min_context() -> int:
    """History crossover for the matrix indexer/selector pipeline.

    The exact Metal selector has a fixed dispatch/radix cost.  Production A/B
    on this machine showed that cost does not amortize against v2.10's eager
    matmul/argpartition path until roughly 32K tokens, so chunks whose earliest
    query is below that history remain entirely on the stock path.
    """

    try:
        return max(
            2049,
            int(os.environ.get("MTPLX_QSA_PREFILL_MIN_CONTEXT") or 32768),
        )
    except ValueError:
        return 32768


def _qsa_prefill_flash_min_context() -> int:
    """Crossover for the direct block-sparse attention consumer.

    32768 matches the selector crossover: the 2026-08-30 ABBA battery ran the
    flash consumer from 32K history and measured flat at the 32K rung (both
    orders) with the full win from there up, so the earlier conservative
    65536 default gave away the 32-64K span for nothing.
    """

    try:
        return max(
            2049,
            int(os.environ.get("MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT") or 32768),
        )
    except ValueError:
        return 32768


def _qsa_prefill_direct_min_context() -> int:
    """Crossover for the vendored Steel sparse-GQA consumer (M3 lane).

    Defaults to the flash consumer's 32768 so the two direct consumers share
    one story until an operator turns the knob. An M3 Ultra 256GB sequential
    A/B of this consumer (2026-09-01) saw the 32k TTFT win with
    ``MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT=2049``.
    """

    try:
        return max(
            2049,
            int(os.environ.get("MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT") or 32768),
        )
    except ValueError:
        return 32768


def _qsa_prefill_score_workspace_bytes() -> int:
    """Byte budget for per-head float32 logits plus the reduced score plane."""

    try:
        mib = max(1, int(os.environ.get("MTPLX_QSA_PREFILL_SCORE_MB") or 128))
    except ValueError:
        mib = 128
    return mib * 1024 * 1024


def _qsa_prefill_compile_rows() -> int:
    """Canonical large prefill width captured by the graph bank.

    Normal prefill uses 2,048-token chunks.  Restricting graph capture to one
    operator-selected width prevents every arbitrary final/restored suffix
    from creating another shape-specialized ``mx.compile`` trace.  The Metal
    prefill path still serves non-canonical tails without graph capture.
    """

    try:
        return max(2, int(os.environ.get("MTPLX_QSA_PREFILL_COMPILE_ROWS") or 2048))
    except ValueError:
        return 2048


_QSA_PREFILL_WIDE_ROWS = 2048


def _qsa_prefill_wide_min_context() -> int:
    """The lowered sparse crossover (0 = the general one).

    The selector's fixed cost is paid per forward, so it amortizes sooner over
    a wide forward than over a warm turn's short suffix.  Flash-Next on an M5
    Max, 2026-09-18, 4,096-row chunks: the masked dense lane runs 1,132 tok/s
    at 16K of history, 817 at 20K and 695 at 28K, while the block-sparse lane
    holds 1,125 from 16K up.  It serves forwards of 2,048 rows or more
    (``_qsa_prefill_lowered_min_rows``); narrow forwards keep the 32,768
    crossover their own A/B chose.  A wide forward is past this crossover when
    its history is, and also when the context it reaches is
    (``_qsa_prefill_reaches_wide_crossover``).
    """

    try:
        return max(0, int(os.environ.get("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT") or 0))
    except ValueError:
        return 0


def _qsa_prefill_lowered_min_rows() -> int:
    """Rows from which a prefill forward takes the lowered sparse crossover.

    2,048, the wide forwards the crossover was measured for: a warm turn's
    suffix keeps the dense lane below 32,768 tokens of context.

    ``MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS`` is an A/B switch for the next step,
    off by default: set to 64 it sends a suffix of 64 rows or more to the
    sparse lane from the lowered crossover.  Measured on the kernels only, one
    attention layer, dense lane (stock selection and MLX's masked attention)
    against sparse lane (indexer kernels and the split attention kernel),
    milliseconds, interleaved in one process on an M5 Max (receipts
    narrow-crossover-1 and narrow-crossover-low-1 of 2026-11-11, taken while
    another job used the GPU, so the pairs count and the absolute values do
    not): 64 rows 1.01 against 0.78 at 4K of context, 1.36 against 0.72 at 8K,
    1.56 against 0.58 at 16K, 2.69 against 0.71 at 32K; 1,024 rows 4.11
    against 3.34, 7.58 against 3.79, 15.07 against 4.65, 32.78 against 5.82;
    32 rows is a tie (0.49 against 0.46 at 4K).  What decides the default:
    first text per warm turn of a real client session, both arms.
    """

    try:
        raw = int(os.environ.get("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS") or 0)
    except ValueError:
        raw = 0
    return raw if raw >= 2 else _QSA_PREFILL_WIDE_ROWS


def _qsa_prefill_crossover(rows: int, general: int) -> int:
    wide = _qsa_prefill_wide_min_context()
    if wide >= 2049 and int(rows) >= _qsa_prefill_lowered_min_rows():
        return min(int(general), wide)
    return int(general)


def _qsa_prefill_reaches_wide_crossover(rows: int, total_tokens: int) -> bool:
    """A forward of 2,048 rows or more that ENDS at or past the wide crossover.

    The history floors below read a forward's EARLIEST query, so that a narrow
    restored suffix straddling a crossover does not pay the selector for rows
    with little to skip.  A wide forward spreads the selector over all of its
    rows, and the dense lane it would otherwise take scores every row against
    every key: so a wide forward is past the crossover as soon as the context
    it reaches is.  With the crossover at 4,096 that includes the forward that
    opens a prompt (its rows under 2,052 tokens of context select every block,
    which the selector and the sparse kernel both serve).  It can only admit a
    forward the history floor would not, never refuse one.
    """

    wide = _qsa_prefill_wide_min_context()
    return (
        wide >= 2049
        and int(rows) >= _QSA_PREFILL_WIDE_ROWS
        and int(total_tokens) >= wide
    )


def _qsa_prefill_floor(rows: int) -> int:
    """Selector crossover for a forward of ``rows`` rows."""

    return _qsa_prefill_crossover(rows, _qsa_prefill_min_context())


def _qsa_prefill_flash_floor(rows: int) -> int:
    """Block-sparse consumer crossover for a forward of ``rows`` rows."""

    return _qsa_prefill_crossover(rows, _qsa_prefill_flash_min_context())


def _qsa_prefill_compile_row_set() -> tuple[int, ...]:
    """The canonical width plus the family's wide prefill rungs, when armed.

    MTPLX_QWEN4_PREFILL_WIDE_CHUNK is granted per request against memory, a
    rung at a time (``generation._wide_prefill_rungs``: 4,096, then 3,072
    where MTPLX_QWEN4_PREFILL_MID_RUNG offers it), and falls back to the
    2,048 plan, so every rung offered is a full chunk of real prompts and
    earns a captured graph.  One trace per rung, never one per tail.
    """

    rows = {_qsa_prefill_compile_rows()}
    try:
        wide = int(os.environ.get("MTPLX_QWEN4_PREFILL_WIDE_CHUNK") or 0)
    except ValueError:
        wide = 0
    if wide > 2048:
        from mtplx.generation import _wide_prefill_rungs

        rows.update(_wide_prefill_rungs(wide))
    return tuple(sorted(rows))


_QSA_PREFILL_LANE_OFF_REASON = (
    "the sparse prefill lane is off on this Mac: no tensor units (GPU "
    "generation 17) and no Steel extension, or MTPLX_QSA_PREFILL=0, or the "
    "Metal SDK could not compile the score kernel"
)
_QSA_PREFILL_DENSE_MASK_REASON = (
    "blocks were selected but the flash, Steel and gather consumers all "
    "declined this chunk, so the dense mask was rebuilt"
)


def _qsa_large_prefill_enabled(rows: int, total_tokens: int) -> bool:
    # S>1 is not sufficient: MTP target verification also uses multiple rows.
    # The request-scoped phase signal keeps speculative verify/rollback on its
    # existing exact cache path and reserves this matrix-shaped lane for the
    # prompt/SSD-restored prefill it was designed to accelerate.
    if not (
        current_attention_phase() == "prefill"
        and int(rows) >= _qsa_prefill_min_rows()
        # Gate on the earliest query in the chunk, not its final T.  A large
        # restored/SSD chunk may straddle the crossover; routing it by final T
        # would make its early rows pay the exact fixed-cost pathology this
        # guard exists to avoid.  A wide forward is the exception, see the
        # helper.
        and (
            int(total_tokens) - int(rows) >= _qsa_prefill_floor(rows)
            or _qsa_prefill_reaches_wide_crossover(rows, total_tokens)
        )
    ):
        return False
    # Capability/pipeline resolution is only useful for eligible prefill
    # chunks. Never pay its imports and native readiness checks on every
    # AR or speculative decode layer, especially on portable consumers.
    if _qsa_prefill_enabled():
        return True
    # An eligible chunk on a Mac whose sparse lane is off runs the dense
    # path at every length: say so (demotion ledger, /health).
    _note_demotion("qsa_prefill_lane_off", _QSA_PREFILL_LANE_OFF_REASON)
    return False


def _qsa_prefill_flash_attention_enabled(rows: int, total_tokens: int) -> bool:
    """Whether compact block selections should bypass stock dense SDPA."""

    return _qsa_large_prefill_enabled(rows, total_tokens) and (
        int(total_tokens) - int(rows) >= _qsa_prefill_flash_floor(rows)
        or _qsa_prefill_reaches_wide_crossover(rows, total_tokens)
    )


def _qsa_prefill_direct_attention_enabled(rows: int, total_tokens: int) -> bool:
    """Whether the vendored Steel sparse-GQA consumer may serve this chunk."""

    return (
        _qsa_large_prefill_enabled(rows, total_tokens)
        and int(total_tokens) - int(rows) >= _qsa_prefill_direct_min_context()
    )


_QSA_PREFILL_COUNTS: Dict[str, int] = {}
_QSA_PREFILL_DEBUG_ARMED = False


def _qsa_prefill_count(lane: str) -> None:
    """Engagement receipt for the large-prefill lanes (A/B law: never read a
    benchmark without proof the arm's code actually ran)."""

    global _QSA_PREFILL_DEBUG_ARMED
    _QSA_PREFILL_COUNTS[lane] = _QSA_PREFILL_COUNTS.get(lane, 0) + 1
    receipt = (os.environ.get("MTPLX_QSA_PREFILL_ENGAGEMENT_FILE") or "").strip()
    if receipt:
        try:
            Path(receipt).write_text(
                json.dumps(dict(_QSA_PREFILL_COUNTS), sort_keys=True) + "\n"
            )
        except OSError:
            pass
    if not _QSA_PREFILL_DEBUG_ARMED:
        _QSA_PREFILL_DEBUG_ARMED = True
        raw = (os.environ.get("MTPLX_QSA_PREFILL_DEBUG") or "0").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            import atexit
            import sys

            atexit.register(
                lambda: print(
                    f"qsa_prefill_engagement={_QSA_PREFILL_COUNTS}",
                    file=sys.stderr,
                    flush=True,
                )
            )


def qsa_prefill_engagement() -> Dict[str, int]:
    """Snapshot of per-lane large-prefill engagement counters."""

    return dict(_QSA_PREFILL_COUNTS)


def _qsa_flash_serves(
    q, keys, values, block_ids, block_valid, *, pos_start: int, total_tokens: int, scale: float, compress_ratio: int
) -> bool:
    """Whether a tensor-unit kernel (M5) reads this prompt piece through its chosen blocks. Reads shapes and types only."""

    if not _qsa_prefill_flash_attention_enabled(int(q.shape[2]), total_tokens):
        return False
    from mtplx.kernels import qsa_nax_half2
    from mtplx.kernels.qsa_prefill_flash import qsa_prefill_flash_supported

    if qsa_nax_half2.qsa_nax_half2_supported(q, keys, values, compress_ratio=compress_ratio, check_device=True):
        return True
    return bool(
        qsa_prefill_flash_supported(
            q,
            keys,
            values,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
            compress_ratio=compress_ratio,
        )
    )


def _qsa_direct_serves(
    q, k, v, block_ids, block_valid, *, pos_start: int, total_tokens: int, scale: float, compress_ratio: int, block_topk: int
) -> bool:
    """The same question for the kernel of M1 to M4, which takes 24 query heads: Flash-Next, not the 35B's 16."""

    if not _qsa_prefill_direct_attention_enabled(int(q.shape[2]), total_tokens):
        return False
    from mtplx.kernels.qsa_prefill_direct import qsa_prefill_direct_supported

    return bool(
        qsa_prefill_direct_supported(
            q,
            k,
            v,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
            compress_ratio=compress_ratio,
            block_topk=block_topk,
        )
    )


def prompt_piece_selector_crossover(rows: int) -> int | None:
    """Tokens of history from which on the blocks of a piece are chosen in small tiles; None: never on this Mac."""

    return _qsa_prefill_floor(rows) if rows >= _qsa_prefill_min_rows() and _qsa_prefill_enabled() else None


def prompt_piece_crossover(
    rows: int, *, heads: int, kv_heads: int, head_dim: int, ratio: int = 4, block_topk: int = 512, dtype: mx.Dtype = mx.bfloat16
) -> int | None:
    """Tokens of history from which on a prompt piece of ``rows`` rows is read through its chosen blocks alone.

    None: never. No kernel of this Mac takes the pack, so every piece meets the whole history and needs tables over it
    (the 35B on an M1 to M4). The memory bill asks this before a prompt (``generation._qwen4_dense_attention_keys``). It
    is the reader's own question, put to the reader's own functions with arrays nobody fills: they look at shapes.
    """

    rows = int(rows)
    if rows < _qsa_prefill_min_rows() or not _qsa_prefill_enabled():
        return None
    chosen = dict(scale=head_dim**-0.5, compress_ratio=ratio)
    for floor, serves in (
        (_qsa_prefill_flash_floor(rows), _qsa_flash_serves),
        (_qsa_prefill_direct_min_context(), partial(_qsa_direct_serves, block_topk=block_topk)),
    ):
        start = max(_qsa_prefill_floor(rows), floor)
        q = mx.zeros((1, heads, rows, head_dim), dtype)
        k = mx.zeros((1, kv_heads, start + rows, head_dim), dtype)
        ids, valid = mx.zeros((rows, block_topk), mx.int32), mx.zeros((rows, block_topk), mx.bool_)
        with attention_phase("prefill"):
            if serves(q, k, k, ids, valid, pos_start=start, total_tokens=start + rows, **chosen):
                return start
    return _qsa_prefill_floor(rows) if _qsa_prefill_gather_enabled() else None


def prompt_piece_bytes(
    rows: int, keys: int, *, heads: int, kv_heads: int, block_topk: int = 512, dtype: mx.Dtype = mx.bfloat16
) -> int:
    """What a prompt piece of ``rows`` rows holds in one attention layer while it reads ``keys`` keys through a mask, beside
    the choice of its blocks. The memory bill's second question, answered by the kernels that serve such a piece here."""

    from mtplx.kernels import prefill_dense_rows, prompt_seen

    one = prompt_seen.table_bytes(heads, kv_heads, rows, keys, block_topk + 1, dtype)
    if one is not None:
        return rows * one
    one = _dense_row_bytes(heads, kv_heads, keys, block_topk + 1, dtype)
    return one * prefill_dense_rows.billed_rows(rows, one)


def _qsa_prefill_dispatch_tier(
    *,
    flash_supported,
    flash_call,
    direct_supported,
    direct_call,
    gather_enabled: bool,
    gather_call,
):
    """Pick the one consumer of the ``("flash_prefill", ids, valid)`` tuple.

    Order is flash (MPP, GPU generation 17 or newer: M5 today, not M4) ->
    direct (Steel, the M1 to M4 lane) -> gather (portable) -> dense. Each predicate is called at most once and only
    until one answers True. Returns the attention output, or ``None`` to
    mean "no tier dispatched; rebuild the dense mask". There is no retry:
    once a tier is entered its failure propagates.
    """

    if flash_supported():
        out = flash_call()
        _qsa_prefill_count("flash_kernel")
        return out
    if direct_supported():
        out = direct_call()
        _qsa_prefill_count("direct_kernel")
        return out
    if gather_enabled:
        out = gather_call()
        _qsa_prefill_count("gather_tier")
        return out
    _qsa_prefill_count("dense_fallback")
    _note_demotion("qsa_prefill_dense_mask", _QSA_PREFILL_DENSE_MASK_REASON)
    return None


def _qsa_prefill_gather_enabled() -> bool:
    """Portable gathered-attention tier for the flash_prefill block contract.

    Serves the same compact per-row block selections as the NAX flash kernel,
    on any Metal device, by gathering the bounded visible set (top-k blocks +
    causal tail, <= budget + ratio - 1 rows per query) and running a bounded
    fp32 softmax over it. Without
    this tier a non-NAX machine that armed MTPLX_QSA_PREFILL would fall back
    to reconstructing the dense [S, T] mask, paying the whale the lane exists
    to remove."""

    raw = (os.environ.get("MTPLX_QSA_PREFILL_GATHER") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _qsa_prefill_gather_tile_rows() -> int:
    """Query-row tile for the portable gathered tier (bounds gathered K/V)."""

    try:
        return max(8, int(os.environ.get("MTPLX_QSA_PREFILL_GATHER_TILE") or 64))
    except ValueError:
        return 64


def _fused_hc_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_HC") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_hc_v3_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_HC_V3") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def _is_apple_m1_or_m2() -> bool:
    """CPU-safe check for Apple M1/M2 chips via sysctl (zero GPU allocation)."""
    from mtplx.hardware import chip_generation_number, detect_apple_silicon

    info = detect_apple_silicon()
    return chip_generation_number(info.get("chip")) in {1, 2}


def _env_flag_default_m1_m2(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return _is_apple_m1_or_m2()
    lowered = raw.strip().lower()
    if lowered in {"0", "false", "no", "off"}:
        return False
    return lowered in {"1", "true", "yes", "on"}


def _r09_hc_enabled() -> bool:
    # R09 width-1 HC read (default on for Apple M1/M2, off elsewhere).
    return _env_flag_default_m1_m2("MTPLX_R09_HC")


def _r10_verify_enabled() -> bool:
    # R10 verify-width HC read. Default off on all chips, opt in with
    # MTPLX_R10_VERIFY=1.
    raw = (os.environ.get("MTPLX_R10_VERIFY") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _r05_attn_split_enabled() -> bool:
    # R05 attention-split compiled decode (default on for Apple M1/M2, off elsewhere).
    return _env_flag_default_m1_m2("MTPLX_R05_ATTN_SPLIT")


def _fused_moe_decode_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_MOE_DECODE") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fused_moe_verify_enabled() -> bool:
    raw = (os.environ.get("MTPLX_FUSED_MOE_VERIFY") or "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


_LAYER_MLP_RE = re.compile(
    r"^(.*\.layers\.(\d+)\.mlp)\.switch_mlp\.gate_proj\.(?:weight|lut4_weight)$"
)
_LUT4_SWITCH_PROJ_RE = re.compile(
    r"^(.*\.layers\.(\d+)\.mlp)\.switch_mlp\.(gate_proj|up_proj|down_proj)\.lut4_weight$"
)


def _lut4_meta_for_module(
    model: Any, mod_key: str, *, has_signs: bool
) -> tuple[int, str]:
    """Resolve ``(hadamard_block, sign_mode)`` from model config metadata for ``mod_key``."""
    args = getattr(model, "args", None)
    qcfg = getattr(args, "quantization", None)
    had_cfg = getattr(args, "hadamard", None) or getattr(
        getattr(getattr(model, "language_model", None), "args", None), "hadamard", None
    )
    entry = qcfg.get(mod_key) if isinstance(qcfg, dict) else None
    if isinstance(entry, dict) and entry.get("mode") == "lut4_lm":
        hb = int(entry.get("hadamard_block", 32 if has_signs else 0))
        sm = str(entry.get("sign_mode", "pre"))
        return hb, sm
    if isinstance(had_cfg, dict) and had_cfg.get("enabled"):
        hb = int(had_cfg.get("block_size", 32))
        sm = str(had_cfg.get("sign_mode", "pre"))
        return hb, sm
    return (32 if has_signs else 32), "pre"


def _install_lut4_switch_linears(model: Any, weights_map: dict[str, mx.array]) -> int:
    """Replace any remaining ``switch_mlp.{gate,up,down}_proj`` with ``Lut4SwitchLinear``.

    Runs unconditionally on ``.lut4_weight`` keys (for ``down_proj`` on fused
    gate+up packs, and for all three projections when ``MTPLX_FUSED_GATE_UP=0``).
    Fails closed if forbidden ``.weight`` or ``.biases`` keys coexist with
    ``.lut4_weight``.
    """
    installed = 0
    for key in sorted(list(weights_map.keys())):
        m = _LUT4_SWITCH_PROJ_RE.match(key)
        if m is None:
            continue
        mlp_prefix, idx_s, proj_name = m.group(1), m.group(2), m.group(3)
        idx = int(idx_s)
        mod_key = f"{mlp_prefix}.switch_mlp.{proj_name}"
        if f"{mod_key}.weight" in weights_map:
            raise ValueError(f"Forbidden .weight key coexists with .lut4_weight on {mod_key}")
        if f"{mod_key}.biases" in weights_map:
            raise ValueError(f"Forbidden .biases key on scale-only lut4_lm module {mod_key}")
        lw = weights_map[key]
        sc = weights_map.get(f"{mod_key}.scales")
        if sc is None:
            raise ValueError(f"Missing .scales tensor for lut4_lm module {mod_key}")
        if lw.dtype != mx.uint32 or lw.ndim != 3:
            raise ValueError(
                f"{key}: expected 3D uint32 lut4_weight, got {tuple(lw.shape)} {lw.dtype}"
            )
        if sc.dtype not in (mx.float16, mx.bfloat16) or sc.ndim != 3:
            raise ValueError(
                f"{mod_key}.scales: expected 3D float16/bfloat16, got {tuple(sc.shape)} {sc.dtype}"
            )
        n_exp, out_d, packed_k = (int(d) for d in lw.shape)
        in_d = packed_k * 8
        if int(sc.shape[0]) != n_exp or int(sc.shape[1]) != out_d or in_d % int(sc.shape[2]) != 0:
            raise ValueError(
                f"{mod_key}: incompatible scales shape {tuple(sc.shape)} for lut4_weight {tuple(lw.shape)}"
            )
        gs = in_d // int(sc.shape[2])
        if gs not in _LUT4_SUPPORTED_GROUPS:
            raise ValueError(f"{mod_key}: unsupported lut4_lm group_size={gs}")
        signs = weights_map.get(f"{mod_key}.{_LUT4_SIGNS_KEY}")
        if signs is not None:
            _validate_lut4_signs(signs, in_d, mod_key)
        hb, sm = _lut4_meta_for_module(model, mod_key, has_signs=(signs is not None))
        sw = model.layers[idx].mlp.switch_mlp
        existing = getattr(sw, proj_name, None)
        if (
            isinstance(existing, Lut4SwitchLinear)
            and existing.input_dims == in_d
            and existing.output_dims == out_d
            and existing.num_experts == n_exp
            and existing.group_size == gs
            and existing.hadamard_block == hb
            and (existing.hadamard_in_signs is not None) == (signs is not None)
        ):
            continue
        setattr(
            sw,
            proj_name,
            Lut4SwitchLinear(
                in_d,
                out_d,
                n_exp,
                group_size=gs,
                scale_dtype=sc.dtype,
                hadamard_block=hb,
                sign_mode=sm,
                has_signs=(signs is not None),
            ),
        )
        installed += 1
    return installed


def _install_lut4_from_config(model: Any, quant_cfg: dict[str, Any], had_cfg: Any = None) -> int:
    """Instantiate ``Lut4SwitchLinear`` from ``config.json`` ``quantization`` overrides if not yet swapped."""
    installed = 0
    signless_default = bool(isinstance(had_cfg, dict) and had_cfg.get("signless"))
    for mod_key, entry in sorted(quant_cfg.items()):
        if not isinstance(entry, dict) or entry.get("mode") != "lut4_lm":
            continue
        m = re.match(
            r"^.*\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)$",
            mod_key,
        )
        if m is None:
            continue
        idx, proj_name = int(m.group(1)), m.group(2)
        if idx >= len(model.layers):
            continue
        sw = model.layers[idx].mlp.switch_mlp
        if isinstance(sw, _FusedGateUpSwitchGLU) and proj_name in ("gate_proj", "up_proj"):
            continue
        cur = getattr(sw, proj_name, None)
        if cur is None or isinstance(cur, Lut4SwitchLinear):
            continue
        w = getattr(cur, "weight", None)
        if w is None or w.ndim != 3:
            continue
        n_exp, out_d, in_d = (int(d) for d in w.shape)
        gs = int(entry.get("group_size", 32))
        hb = int(entry.get("hadamard_block", 32))
        sm = str(entry.get("sign_mode", "pre"))
        if str(entry.get("weight_key", _LUT4_WEIGHT_KEY)) != _LUT4_WEIGHT_KEY:
            raise ValueError(f"{mod_key}: invalid weight_key={entry.get('weight_key')!r}")
        setattr(
            sw,
            proj_name,
            Lut4SwitchLinear(
                in_d,
                out_d,
                n_exp,
                group_size=gs,
                scale_dtype=mx.float16,
                hadamard_block=hb,
                sign_mode=sm,
                has_signs=(hb == 32 and not signless_default),
            ),
        )
        installed += 1
    return installed


def _fuse_gate_up_sanitize(model, out: dict) -> dict:
    """Sanitize-time MoE gate+up fusion (MTPLX_FUSED_GATE_UP=1).

    Runs on the LAZY, file-backed weight dict before quantize/load: swaps
    each layer's switch_mlp and shared_expert modules for the fused
    variants (placeholder params), moves the pack tensors into the dict as
    lazy concatenations under the fused names, and drops the per-projection
    keys. Supports both affine packs (``.weight``/``.scales``/``.biases``) and
    ``lut4_lm`` packs (``.lut4_weight``/``.scales`` + shared byte-identical
    ``.hadamard_in_signs``, NO ``.biases``)."""
    raw_fuse_env = os.environ.get("MTPLX_FUSED_GATE_UP")
    explicit_off = (
        raw_fuse_env is not None
        and raw_fuse_env.strip().lower() in {"0", "false", "no", "off"}
    )
    has_lut4_keys = any(k.endswith(f".{_LUT4_WEIGHT_KEY}") for k in out)
    streamed = getattr(model, "expert_stream", None) is not None  # its slots hold gate over up
    if not _fused_gate_up_enabled() and not (has_lut4_keys and not explicit_off) and not streamed:
        return out
    fused = 0
    seen_layers: set[tuple[str, int]] = set()
    layer_hits: list[tuple[str, int]] = []
    for k in list(out):
        m = _LAYER_MLP_RE.match(k)
        if m is not None:
            pair = (m.group(1), int(m.group(2)))
            if pair not in seen_layers:
                seen_layers.add(pair)
                layer_hits.append(pair)
    for prefix, idx in layer_hits:
        layer = model.layers[idx]
        for sub, cat_axis in (("switch_mlp", 1), ("shared_expert", 0)):
            base = f"{prefix}.{sub}"
            g_lut = out.get(f"{base}.gate_proj.{_LUT4_WEIGHT_KEY}")
            u_lut = out.get(f"{base}.up_proj.{_LUT4_WEIGHT_KEY}")
            if sub == "switch_mlp" and (g_lut is not None or u_lut is not None):
                if g_lut is None or u_lut is None:
                    raise ValueError(
                        f"{base}: gate_proj and up_proj must both use lut4_weight"
                    )
                for proj in ("gate_proj", "up_proj"):
                    if f"{base}.{proj}.weight" in out:
                        raise ValueError(
                            f"{base}.{proj}: forbidden .weight key coexists with .lut4_weight"
                        )
                    if f"{base}.{proj}.biases" in out:
                        raise ValueError(
                            f"{base}.{proj}: forbidden .biases key on scale-only lut4_lm module"
                        )
                gs = out.get(f"{base}.gate_proj.scales")
                us = out.get(f"{base}.up_proj.scales")
                if gs is None or us is None:
                    raise ValueError(f"{base}: missing .scales on lut4_lm gate_proj/up_proj")
                if (
                    g_lut.dtype != mx.uint32
                    or u_lut.dtype != mx.uint32
                    or tuple(g_lut.shape) != tuple(u_lut.shape)
                    or tuple(gs.shape) != tuple(us.shape)
                    or gs.dtype != us.dtype
                    or gs.dtype not in (mx.float16, mx.bfloat16)
                ):
                    raise ValueError(
                        f"{base}: mismatched lut4_lm gate_proj/up_proj tensor shapes or dtypes"
                    )
                k_in = int(g_lut.shape[-1]) * 8
                if k_in % int(gs.shape[-1]) != 0:
                    raise ValueError(f"{base}: input dim {k_in} not divisible by scales groups {gs.shape[-1]}")
                group_size = k_in // int(gs.shape[-1])
                if group_size not in _LUT4_SUPPORTED_GROUPS:
                    raise ValueError(f"{base}: unsupported lut4_lm group_size={group_size}")
                g_signs = out.get(f"{base}.gate_proj.{_LUT4_SIGNS_KEY}")
                u_signs = out.get(f"{base}.up_proj.{_LUT4_SIGNS_KEY}")
                shared_signs = _assert_lut4_signs_equal(g_signs, u_signs, k_in, base)
                hb, sm = _lut4_meta_for_module(
                    model, f"{base}.gate_proj", has_signs=(shared_signs is not None)
                )
                mod = getattr(layer.mlp, sub)
                gu_w = mx.concatenate([g_lut, u_lut], axis=cat_axis)
                gu_s = mx.concatenate([gs, us], axis=cat_axis)
                sign_placeholder = (
                    mx.ones((k_in,), dtype=mx.int8) if shared_signs is not None else None
                )
                setattr(
                    layer.mlp,
                    sub,
                    _FusedGateUpSwitchGLU(
                        mod.down_proj,
                        mx.zeros(gu_w.shape, dtype=gu_w.dtype),
                        mx.zeros(gu_s.shape, dtype=gu_s.dtype),
                        None,
                        group_size,
                        4,
                        "lut4_lm",
                        gu_hadamard_in_signs=sign_placeholder,
                        hadamard_block=hb,
                        sign_mode=sm,
                    ),
                )
                out[f"{base}.gu_lut4_weight"] = gu_w
                out[f"{base}.gu_scales"] = gu_s
                if shared_signs is not None:
                    out[f"{base}.gu_hadamard_in_signs"] = shared_signs
                for proj in ("gate_proj", "up_proj"):
                    for part in (_LUT4_WEIGHT_KEY, "scales", _LUT4_SIGNS_KEY):
                        out.pop(f"{base}.{proj}.{part}", None)
                fused += 1
                continue

            gw = out.get(f"{base}.gate_proj.weight")
            uw = out.get(f"{base}.up_proj.weight")
            gs = out.get(f"{base}.gate_proj.scales")
            us = out.get(f"{base}.up_proj.scales")
            gb = out.get(f"{base}.gate_proj.biases")
            ub = out.get(f"{base}.up_proj.biases")
            if gw is None or uw is None or gs is None or us is None:
                continue  # bf16/tiny checkpoints: stock path
            if (gb is None) != (ub is None):
                continue
            k_in = _trunk_width(model)  # gate/up input dim = hidden for both blocks
            if k_in % gs.shape[-1] != 0:
                continue
            group_size = k_in // gs.shape[-1]
            bits = (gw.shape[-1] * 32) // k_in
            if gb is None:
                continue  # non-affine packing: unknown mode, stay stock
            mod = getattr(layer.mlp, sub)
            cls = _FusedGateUpSwitchGLU if sub == "switch_mlp" else _FusedGateUpMLP
            gu_w = mx.concatenate([gw, uw], axis=cat_axis)
            gu_s = mx.concatenate([gs, us], axis=cat_axis)
            gu_b = mx.concatenate([gb, ub], axis=cat_axis)
            setattr(
                layer.mlp,
                sub,
                cls(
                    mod.down_proj,
                    mx.zeros(gu_w.shape, dtype=gu_w.dtype),
                    mx.zeros(gu_s.shape, dtype=gu_s.dtype),
                    mx.zeros(gu_b.shape, dtype=gu_b.dtype),
                    group_size,
                    bits,
                    "affine",
                ),
            )
            out[f"{base}.gu_weight"] = gu_w
            out[f"{base}.gu_scales"] = gu_s
            out[f"{base}.gu_biases"] = gu_b
            for proj in ("gate_proj", "up_proj"):
                for part in ("weight", "scales", "biases"):
                    out.pop(f"{base}.{proj}.{part}", None)
            fused += 1
    if fused:
        print(f"[qwen4_exp] sanitize fused gate+up: {fused} modules", flush=True)
    return out


def _fuse_mtp_gate_up(mtp, out: dict) -> int:
    """The draft head's expert block with gate and up as one pack each, as the trunk's blocks have them.

    ``out`` is the head's weight dict before it is loaded (``attach_mtp``:
    keys without the ``mtp.`` prefix, arrays still lazy), ``mtp`` the module
    they will be loaded into.  Same swap as ``_fuse_gate_up_sanitize`` and
    under the same switch: the routed and the shared expert modules of the
    head's one layer become the fused variants with placeholder parameters,
    the dict gets the lazily concatenated packs under the fused names, and
    the per-projection keys go.  A row of a concatenated pack is the row it
    was, so every product keeps its bits; what the fused layout buys is the
    one-row expert lane (``kernels/moe_rows.install_draft_layer``), which a
    draft step then takes in 4 launches instead of 26.  It is part of launch
    cut ``moe_draft_row``: with the cut switched off the head is loaded as it
    always was.  Returns the number of modules fused (0: the head keeps the
    split layout and the stock chain).
    """

    raw_fuse_env = os.environ.get("MTPLX_FUSED_GATE_UP")
    explicit_off = (
        raw_fuse_env is not None
        and raw_fuse_env.strip().lower() in {"0", "false", "no", "off"}
    )
    if not _fused_gate_up_enabled() and explicit_off:
        return 0
    from mtplx.kernels import launch_cuts, moe_rows

    if not launch_cuts.requested(moe_rows.DRAFT_CUT):
        # The cut's rollback is the whole parent path: split packs, the
        # original modules, the stock chain.
        return 0
    fused = 0
    for index, layer in enumerate(getattr(mtp, "layers", ())):
        block = getattr(layer, "mlp", None)
        if block is None:
            continue
        for sub, cat_axis in (("switch_mlp", 1), ("shared_expert", 0)):
            base = f"layers.{index}.mlp.{sub}"
            gw = out.get(f"{base}.gate_proj.weight")
            uw = out.get(f"{base}.up_proj.weight")
            gs = out.get(f"{base}.gate_proj.scales")
            us = out.get(f"{base}.up_proj.scales")
            gb = out.get(f"{base}.gate_proj.biases")
            ub = out.get(f"{base}.up_proj.biases")
            if gw is None or uw is None or gs is None or us is None or gb is None or ub is None:
                continue  # unquantized or non-affine packs: the stock chain
            if gw.dtype != mx.uint32 or tuple(gw.shape) != tuple(uw.shape) or tuple(gs.shape) != tuple(us.shape):
                continue
            k_in = int(mtp.hyper_connection_mixer.hidden_size)  # gate/up input dim = hidden for both blocks
            group_size = k_in // gs.shape[-1]
            bits = (gw.shape[-1] * 32) // k_in
            mod = getattr(block, sub)
            cls = _FusedGateUpSwitchGLU if sub == "switch_mlp" else _FusedGateUpMLP
            gu_w = mx.concatenate([gw, uw], axis=cat_axis)
            gu_s = mx.concatenate([gs, us], axis=cat_axis)
            gu_b = mx.concatenate([gb, ub], axis=cat_axis)
            setattr(
                block,
                sub,
                cls(
                    mod.down_proj,
                    mx.zeros(gu_w.shape, dtype=gu_w.dtype),
                    mx.zeros(gu_s.shape, dtype=gu_s.dtype),
                    mx.zeros(gu_b.shape, dtype=gu_b.dtype),
                    group_size,
                    bits,
                    "affine",
                ),
            )
            out[f"{base}.gu_weight"] = gu_w
            out[f"{base}.gu_scales"] = gu_s
            out[f"{base}.gu_biases"] = gu_b
            for proj in ("gate_proj", "up_proj"):
                for part in ("weight", "scales", "biases"):
                    out.pop(f"{base}.{proj}.{part}", None)
            fused += 1
    if fused:
        print(f"[qwen4_exp] draft head: fused gate+up in {fused} modules", flush=True)
    return fused


# Armed around a speculative verify forward: GDN layers retain the exact
# recurrence rows so a rejected window commits by replaying only the
# gated-delta recurrence (see Qwen4ExpTextModel.commit_verified_window).
#
# The layer that carries the n-gram embedding is a GDN layer too and retains
# the same rows. Its commit replays the whole layer over the kept rows (the
# n-gram injection, the hyper-connection read, the input projection, the
# convolution, the recurrence). The other form, True here: its recurrent state
# is committed from its rows like every other GDN layer's and only the n-gram
# injection is replayed, for the two slots it owns (its convolution state and
# the n-gram context). The same statements on the same values;
# ``tests/engine/test_commit_site_tiny.py`` holds the two forms to the same
# tokens and logits.
#
# OFF, and not exact on the real pack. Measured there on 11 November 2026:
# with it on the answer at seed 17 parted from the baseline's at about token
# 40 (windows n3i2 and n3i3, text hash 7c7ad8dd against d0c6c4aa), and with it
# off the baseline's text came back (window n3l4). The cause is not found.
# The tiny pack holds the two forms to the same tokens and logits, and still
# does in the product's shape (a table with values read on the host, the
# sampled draft chain, this capture-commit: the pack of
# tests/engine/test_product_shape_tiny.py, 137 rounds on 11 November), so
# where the n-gram history is kept is not the cause. What the real pack runs
# and no tiny pack can: the kernels bound to the production head geometry,
# among them the fused row kernels of the verify forward that capture these
# rows and the one-launch commit kernel, and a 4-bit table dequantized after
# the gather. It also bought nothing: the next verify call's wait for its
# inputs stayed at 1.0 ms a round. It stays off until the difference is
# reproduced and found.
_PLE_COMMIT_FROM_ROWS = False
_VERIFY_CAPTURE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qwen4_exp_verify_capture", default=False
)
_COMPILED_VERIFY_PLE: contextvars.ContextVar[Optional[mx.array]] = (
    contextvars.ContextVar("qwen4_exp_compiled_verify_ple", default=None)
)


# Cache-only history append for the draft head (prefill). Appending prompt
# history to the draft head ran its whole decoder layer over every chunk --
# block selection, attention, the routed experts, both hyper-connection
# writes -- and the prefill loop then threw the output away: it evaluates it
# and returns the elapsed time. The only thing the pass leaves behind is the
# head's QSA cache (keys, values, raw indexer keys, pooled blocks and their
# float32 mirror), and those are written before any of that work starts.
# Tonight's traces: 0.09 to 0.12 s per 4,096-row chunk, 3.26 s of a 103.8 s
# 128K prefill, 1.48 s of 50.6 s at 64K, 0.35 s of 11.4 s at 16K.
# Armed, Attention and the indexer return right after their cache writes, so
# the writes are the same lines of code on the same inputs and the rest is
# never built. Every cache leaf is bit-identical (the test compares bits).
_QSA_HISTORY_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qwen4_exp_qsa_history_only", default=False
)

# Launch cut ``qsa_draft_rows`` (mtplx/kernels/qsa_draft_rows.py): armed by
# ``Attention._indexer_select`` around the indexer for a one-row step the cut
# can serve. The eager selector then returns its selection (the sorted blocks
# and the tail's start) instead of the boolean mask over every row it would
# build from it, and the attention runs over exactly the rows that mask lets
# through.
_QSA_DRAFT_ROWS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qwen4_exp_qsa_draft_rows", default=False
)


def _mtp_history_cache_only_enabled() -> bool:
    """``MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY=0`` restores the full layer pass."""

    raw = (os.environ.get("MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


#: Lossless ultra-long-context (> 128K) attention history window for QSA MTP
#: draft heads. Trunk layers never read this scope and always verify against
#: the full KV cache, so output distribution exactness is strictly Class A.
_MTP_ATTN_WINDOW_MIN_CONTEXT = 131_072
_MTP_ATTN_WINDOW_TOKENS = 8_192
_MTP_ATTN_WINDOW: contextvars.ContextVar[Optional[tuple[int, int]]] = (
    contextvars.ContextVar("qwen4_exp_mtp_attn_window", default=None)
)


def _mtp_attention_window_config() -> Optional[tuple[int, int]]:
    """Return ``(min_context, window_tokens)`` for MTP draft attention, or None if disabled."""
    raw_win = (os.environ.get("MTPLX_QWEN4_MTP_ATTN_WINDOW") or "").strip()
    if raw_win:
        try:
            win = int(raw_win)
        except ValueError:
            win = _MTP_ATTN_WINDOW_TOKENS
    else:
        win = _MTP_ATTN_WINDOW_TOKENS
    if win <= 0:
        return None
    raw_min = (os.environ.get("MTPLX_QWEN4_MTP_ATTN_WINDOW_MIN_CONTEXT") or "").strip()
    if raw_min:
        try:
            min_ctx = max(0, int(raw_min))
        except ValueError:
            min_ctx = _MTP_ATTN_WINDOW_MIN_CONTEXT
    else:
        min_ctx = _MTP_ATTN_WINDOW_MIN_CONTEXT
    return (min_ctx, win)


def _active_mtp_attention_window(total_tokens: int, query_rows: int = 1) -> Optional[int]:
    """Effective trailing KV window length inside an MTP draft forward, or None."""
    cfg = _MTP_ATTN_WINDOW.get()
    if cfg is None:
        return None
    min_ctx, win = cfg
    t_len = int(total_tokens)
    q_len = max(1, int(query_rows))
    if t_len <= min_ctx or win <= 0:
        return None
    eff_win = max(q_len, int(win))
    return eff_win if eff_win < t_len else None


def _resolve_mtp_attention_window_fixed(
    pos_start: Any,
    query_rows: int,
    capacity: int,
) -> Optional[tuple[str, int, int]]:
    """Resolve the MTP trailing draft window on a fixed-capacity cache bank.

    Returns:
      - ``None`` outside ``mtp_attention_window_scope()`` (trunk unaffected) or
        when the threshold ``kv_len > min_context`` does not apply.
      - ``("eager", start, end)`` when ``pos_start`` is a concrete integer or
        eager scalar array with ``t_live = pos_start + query_rows > min_context``.
      - ``("traced", eff_win, min_ctx)`` when ``pos_start`` is a traced graph tensor
        inside ``mx.compile`` on a bank whose static capacity exceeds ``min_context``;
        the caller guards activation dynamically on ``pos_start + query_rows > min_ctx``.
    """
    cfg = _MTP_ATTN_WINDOW.get()
    if cfg is None:
        return None
    min_ctx, win = cfg
    q_len = max(1, int(query_rows))
    cap_i = int(capacity)
    if win <= 0 or cap_i <= min_ctx:
        return None
    eff_win = max(q_len, int(win))
    if eff_win >= cap_i:
        return None

    pos_int: Optional[int] = None
    if isinstance(pos_start, mx.array):
        if int(pos_start.size) == 1 and not in_compiled_step_body():
            try:
                pos_int = int(pos_start.reshape(()).item())
            except (ValueError, RuntimeError):
                pos_int = None
    else:
        pos_int = int(pos_start)

    if pos_int is not None:
        t_live = pos_int + q_len
        if t_live <= min_ctx or eff_win >= t_live:
            return None
        end_i = min(t_live, cap_i)
        start_i = max(0, end_i - eff_win)
        if start_i <= 0 and end_i >= cap_i:
            return None
        return ("eager", start_i, end_i)

    return ("traced", eff_win, int(min_ctx))


@contextlib.contextmanager
def mtp_attention_window_scope(
    *,
    min_context: Optional[int] = None,
    window_tokens: Optional[int] = None,
):
    """Activate the lossless trailing MTP attention window for ``T > min_context``."""
    if min_context is None and window_tokens is None:
        cfg = _mtp_attention_window_config()
    else:
        default_cfg = _mtp_attention_window_config()
        base_min = default_cfg[0] if default_cfg is not None else _MTP_ATTN_WINDOW_MIN_CONTEXT
        base_win = default_cfg[1] if default_cfg is not None else _MTP_ATTN_WINDOW_TOKENS
        eff_win = base_win if window_tokens is None else int(window_tokens)
        eff_min = base_min if min_context is None else max(0, int(min_context))
        cfg = (eff_min, eff_win) if eff_win > 0 else None
    if cfg is None:
        yield
        return
    token = _MTP_ATTN_WINDOW.set(cfg)
    try:
        yield
    finally:
        _MTP_ATTN_WINDOW.reset(token)


def _qsa_cache_arrays(cache: "QSACache") -> list:
    """Every array a history append leaves on a QSA cache entry."""

    kv = cache.kv
    return [
        value
        for value in (
            getattr(kv, "keys", None),
            getattr(kv, "values", None),
            cache.raw_keys,
            cache.pooled,
            cache.pooled_f32_t,
        )
        if isinstance(value, mx.array)
    ]


def _after_index_block_writes(rows: mx.array, cache: "QSACache") -> mx.array:
    """``rows`` ordered after the index-block writes held on ``cache``.

    ``pooled`` and its fp32 mirror take one lazy slice update per completed
    index block, but a forward reads them only past the selection budget, and
    then only one of the two: the eager selector reads the mirror, the fused
    selector reads ``pooled``, and a draft-head history append reads neither.
    An unread buffer stacks its updates into one unevaluated graph for as long
    as the cache lives. That graph keeps every written block alive, and with
    it the Metal shared event of the ``mx.async_eval`` that computed the
    block (MLX releases an event only when its array is read, reused as an
    input after the event signalled, or freed). The session bank snapshots
    lazily, so each banked final state kept one event per index write of its
    request, and a long-running server ran out of Metal shared events (#544).

    A forward's new KV rows are always evaluated: attention reads the KV,
    and a lazy draft-history append is evaluated by the next draft forward,
    or by the generation before its next append when no draft reads it
    (``generate_mtpk``). Making the rows depend on these buffers therefore
    evaluates the block maintenance with the forward that did it. Values
    are unchanged; only the evaluation order moves.

    ``raw_keys`` stays out: the next completed block's pooling reads it, so
    its backlog never outgrows one block, and a dependency would cost its
    in-place update whenever a lazy history append and a draft forward are
    evaluated together.
    """

    pending = [
        value
        for value in (cache.pooled, cache.pooled_f32_t)
        if isinstance(value, mx.array)
    ]
    return mx.depends(rows, pending) if pending else rows


# In-forward boundary capture (prefill). A restore boundary at prompt position
# p needs the recurrent state AFTER token p - 1. Until now the only way to get
# it was to END a forward at p, so the prefill loop cut the last chunk into
# extra forwards, and on this family every forward of 64 rows or more reads
# nearly all 512 experts of every layer once: about 0.1 s of fixed cost per
# forward on an M5 Max (one pass over 60 GB of expert weights), whatever its
# width. Everything a boundary needs can be taken INSIDE one wide forward: the
# gated-delta recurrence is sequential in the token, so running it as
# [0, p) then [p, S) from the returned state is the same arithmetic as running
# it once, and the conv tails and the n-gram context are slices of streams the
# layer already holds. The offsets are rows of the CURRENT forward.
_BOUNDARY_CAPTURE: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar(
    "qwen4_exp_boundary_capture", default=None
)
_BOUNDARY_CAPTURE_ATTR = "_mtplx_boundary_captures"


#: The offsets each prompt of a packed read asks for, one tuple a span.
_PACKED_CAPTURE: contextvars.ContextVar = contextvars.ContextVar(
    "qwen4_exp_packed_capture", default=None
)


@contextlib.contextmanager
def boundary_capture_scope(offsets):
    """Ask the recurrent layers of the next forward to record their state at
    each row offset (0 < offset < rows) on their cache entry."""

    cleaned = tuple(sorted({int(offset) for offset in offsets if int(offset) > 0}))
    token = _BOUNDARY_CAPTURE.set(cleaned or None)
    try:
        yield
    finally:
        _BOUNDARY_CAPTURE.reset(token)


def _boundary_capture_offsets(rows: int, batch: int, cache: Any, mask: Any = None) -> tuple:
    offsets = _BOUNDARY_CAPTURE.get()
    if not offsets or cache is None or mask is not None or int(batch) != 1:
        return ()
    return tuple(offset for offset in offsets if 0 < offset < int(rows))


def _record_boundary_capture(cache: Any, offset: int, kind: str, arrays: tuple) -> None:
    store = getattr(cache, _BOUNDARY_CAPTURE_ATTR, None)
    if store is None:
        store = {}
        setattr(cache, _BOUNDARY_CAPTURE_ATTR, store)
    store.setdefault(int(offset), {})[kind] = arrays


# Mid-loop evals in a wide prefill forward. One eval at the end of a forward
# puts every root at the END of MLX's tape, so the 3-row conv tail each
# recurrent layer stores (a lazy slice of its [rows + 3, 10,240] pre-conv
# stream) is materialized last and all 37 streams stay alive to the end of the
# forward: 3.1 GB at 4,096 rows on Flash-Next, on top of the forward's own
# intermediates. Measured 2026-09-20 on a 128 GB M5 Max: naming the states in
# the chunk's eval took 3.0 GB off ACTIVE memory between chunks and nothing
# off the PEAK (128K cold, 4,096-row chunks: process peak 100.8 GB, 4.8 GB
# over active memory, against a 100.0 GB line). Scheduling the stream and the
# states every few layers lets each stream die as soon as its layer is done.
# Same graph, same kernels, same inputs to every kernel: only when work is
# handed to the GPU changes, so every output bit is unchanged (the test
# compares bits). It also hands the GPU its first layers while Python is
# still building the last ones.
_PREFILL_MIDLOOP_MIN_ROWS = 1024
_PREFILL_MIDLOOP_DEFAULT_LAYERS = 4
_PREFILL_MIDLOOP_WATCHDOG_MIN_ROWS = 128


def _qwen4_gpu_generation() -> int:
    """Return Apple Silicon GPU generation (13=M1, 14=M2, 15=M3, 16=M4, 17=M5), or 0."""
    try:
        from mtplx.attention_split import _gpu_generation

        return _gpu_generation()
    except Exception:
        return 0


def _cache_kv_offset_int(cache: Any) -> int:
    for entry in cache or ():
        if entry is None:
            continue
        off = getattr(entry, "offset", None)
        if isinstance(off, int):
            return max(0, int(off))
    return 0


def _prefill_midloop_sync_required(*, kv_offset: int = 0) -> bool:
    """Whether mid-loop prefill flushes must synchronously retire Metal CBs (#422).

    ``mx.async_eval`` queues work onto the same Metal command stream without
    yielding to WindowServer, which still triggers ``Impacting Interactivity``
    watchdog kills on M1/M2 (and M3 at >= 64K context). Synchronous ``mx.eval``
    retires each layer group cleanly on M1-M3 while leaving M4/M5+ async.
    """
    raw = (os.environ.get("MTPLX_QWEN4_PREFILL_MIDLOOP_SYNC") or "").strip().lower()
    if raw:
        return raw not in {"0", "false", "no", "off"}
    gen = _qwen4_gpu_generation()
    if 0 < gen <= 14:
        return True
    if gen == 15 and int(kv_offset) >= 65536:
        return True
    return False


def _prefill_midloop_eval_layers(rows: int, *, kv_offset: int = 0) -> int:
    """Layers between mid-loop evals of a prefill forward; 0 means none.

    ``MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL`` is that number of layers (default 4,
    one attention group of this family); ``0`` restores the single eval at
    the end. Decode, verify and narrow forwards never take it (except long-KV
    prefill chunks on M1/M2 and M3 >= 64K where smaller chunks can still
    exceed the macOS interactive GPU watchdog).
    """

    if current_attention_phase() != "prefill":
        return 0
    setting = prefill_midloop_eval_setting()
    if setting <= 0:
        return 0
    gen = _qwen4_gpu_generation()
    kv_off = max(0, int(kv_offset))
    min_rows = _PREFILL_MIDLOOP_MIN_ROWS
    if (0 < gen <= 14 and kv_off >= 32768) or (gen == 15 and kv_off >= 65536):
        min_rows = min(min_rows, _PREFILL_MIDLOOP_WATCHDOG_MIN_ROWS)
    if int(rows) < min_rows:
        return 0
    if (
        0 < gen <= 14
        and kv_off >= 65536
        and not (os.environ.get("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL") or "").strip()
    ):
        return min(setting, 2)
    return setting


#: Layers a short prompt piece builds between two hand-overs.
_PREFILL_SHORT_LAYERS = 2


def _early_hand_over(rows: int) -> int:
    """How often a prompt piece hands finished layers to the GPU without waiting, counted from the start of its
    forward or, beside writers, of each stretch: the first layer always, then every so many. 0 means never.

    Python takes 40 to 130 ms to build the forty layers of a piece (512 tokens of the 35B on a hot M5 Max, 26 December
    2026). A short piece used to reach the GPU when the last one was built, a wide one and each stretch between two
    pauses after four. No launch changes: the same graph starts earlier."""

    if current_attention_phase() != "prefill" or in_compiled_step_body() or prefill_midloop_eval_setting() <= 0:
        return 0
    return _PREFILL_SHORT_LAYERS if int(rows) < _PREFILL_MIDLOOP_MIN_ROWS else 1 << 30


def prefill_midloop_eval_setting() -> int:
    """The switch alone (the wide-chunk memory gate bills by it)."""

    raw = (os.environ.get("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL") or "").strip().lower()
    if not raw:
        return _PREFILL_MIDLOOP_DEFAULT_LAYERS
    if raw in {"off", "false", "no"}:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return _PREFILL_MIDLOOP_DEFAULT_LAYERS


def _walk_arrays(node, found: list) -> None:
    if isinstance(node, mx.array):
        found.append(node)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _walk_arrays(item, found)
    elif isinstance(node, dict):
        for item in node.values():
            _walk_arrays(item, found)


def _midloop_state_arrays(entries) -> list:
    """The lazy arrays a finished layer group leaves on its cache entries:
    the recurrent states and any in-forward boundary captures. KV entries are
    consumed by their own layer's attention and need no naming.

    The walker is a module function: a closure that calls itself is a
    reference cycle, and it kept every group's list of states alive until
    the cyclic collector ran (the SSD decoder's 4.17 GB, 2026-10-01)."""

    found: list = []
    for entry in entries:
        if not isinstance(entry, ArraysCache):
            continue
        _walk_arrays(getattr(entry, "cache", None), found)
        _walk_arrays(getattr(entry, _BOUNDARY_CAPTURE_ATTR, None), found)
    return found


def take_boundary_captures(cache: list) -> dict:
    """Pop what the last forward captured: ``{offset: [state list or None per
    cache entry]}``, each state list laid out exactly as that entry's
    ``state`` (GDN: conv tail, delta state; with PLE: plus the PLE conv tail
    and the n-gram context ids). An offset is returned only when EVERY
    recurrent entry captured it, so a partial capture can never become a
    boundary."""

    per_entry = []
    offsets: Optional[set] = None
    for entry in cache:
        store = getattr(entry, _BOUNDARY_CAPTURE_ATTR, None)
        if store is not None:
            setattr(entry, _BOUNDARY_CAPTURE_ATTR, None)
        recurrent = isinstance(entry, ArraysCache)
        per_entry.append((entry, store or {}, recurrent))
        if recurrent:
            slots = len(entry.state)
            complete = {
                offset
                for offset, kinds in (store or {}).items()
                if "gdn" in kinds and (slots <= 2 or "ple" in kinds)
            }
            offsets = complete if offsets is None else offsets & complete
    result: dict = {}
    for offset in sorted(offsets or ()):
        states = []
        for entry, store, recurrent in per_entry:
            if not recurrent:
                states.append(None)
                continue
            kinds = store[offset]
            state = list(kinds["gdn"])
            if len(entry.state) > 2:
                state.extend(kinds["ple"])
            states.append(state)
        result[offset] = states
    return result


@contextlib.contextmanager
def verify_capture_scope():
    token = _VERIFY_CAPTURE.set(True)
    try:
        yield
    finally:
        _VERIFY_CAPTURE.reset(token)


_DEFERRED_GDN_PREV_KEEP: contextvars.ContextVar[Optional[mx.array]] = (
    contextvars.ContextVar("mtplx_deferred_gdn_prev_keep", default=None)
)


@contextlib.contextmanager
def deferred_gdn_verify_scope(prev_keep: Optional[mx.array]):
    token = _DEFERRED_GDN_PREV_KEEP.set(prev_keep)
    try:
        yield
    finally:
        _DEFERRED_GDN_PREV_KEEP.reset(token)


#: Which rows of a check count, an int32 for each that its compiled step takes as an input. The others are there
#: for the step's shape: nobody reads what they give, so they read no experts.
_LIVE_ROWS: contextvars.ContextVar[Optional[mx.array]] = contextvars.ContextVar("mtplx_live_rows", default=None)


@contextlib.contextmanager
def live_rows_scope(live: Optional[mx.array]):
    token = _LIVE_ROWS.set(live)
    try:
        yield
    finally:
        _LIVE_ROWS.reset(token)


@contextlib.contextmanager
def compiled_verify_ple_scope(embedding: Optional[mx.array]):
    token = _COMPILED_VERIFY_PLE.set(embedding)
    try:
        yield
    finally:
        _COMPILED_VERIFY_PLE.reset(token)


def _qsa_stock_rows_gather_kv(
    keys: mx.array, values: mx.array, token_idx: mx.array
) -> tuple[mx.array, mx.array]:
    """Materialize per-row QSA K/V with the two stock gather dispatches."""

    h_kv = int(keys.shape[1])
    rows, selected = token_idx.shape
    head_dim = int(keys.shape[-1])
    flat = token_idx.reshape(-1)
    return (
        mx.take(keys, flat, axis=2).reshape(
            1, h_kv, int(rows), int(selected), head_dim
        ),
        mx.take(values, flat, axis=2).reshape(
            1, h_kv, int(rows), int(selected), head_dim
        ),
    )


def _qsa_rows_gather_kv_route(cache: Any, rows: int) -> Any:
    """Select the construction-bound gather only for its physical M=4 lane."""

    if int(rows) == 4 and cache.rows_gather_kv_m4 is not None:
        return cache.rows_gather_kv_m4
    return _qsa_stock_rows_gather_kv


_QSA_ROWS_TARGET: contextvars.ContextVar[int] = contextvars.ContextVar(
    "mtplx_qsa_rows_target", default=0
)


@contextlib.contextmanager
def qsa_rows_target(rows: int | None):
    """Size every QSA buffer that grows inside this scope to ``rows`` at once.

    The fixed-M4 verifier keeps the conversation in fixed banks of a planned
    number of rows. A prefill that grows its stock buffers step by step ends
    at a different size, so the bank used to be built as a second, padded
    copy of the whole history, and the stock growth itself re-copied the
    history on every chunk. Inside this scope the first write that needs
    more room allocates exactly ``rows`` for the attention keys and values,
    the raw index keys and the pooled keys, so the buffers the prefill fills
    are the buffers the verifier adopts (graphbank's from_qsa_cache). Only
    growth consults it: a buffer that already holds ``rows`` is untouched,
    and a write past ``rows`` grows the stock way. ``None`` or 0 is a no-op.
    """

    token = _QSA_ROWS_TARGET.set(max(0, int(rows or 0)))
    try:
        yield
    finally:
        _QSA_ROWS_TARGET.reset(token)


def qsa_rows_target_value() -> int:
    """Rows the current scope asks QSA growth to allocate, or 0."""

    return int(_QSA_ROWS_TARGET.get())


def bank_rows(rows: int) -> int:
    """Rows a stream's own bank is given: up to a sixteenth more than it holds.

    A tool result then fits into the bank its agent left with, and banks come in few sizes, so
    the memory of one that has just joined a group serves the next one that leaves it.
    """
    quantum = max(256, 1 << max(0, int(rows).bit_length() - 5))
    return -(-int(rows) // quantum) * quantum


class QSAKVCache(KVCache):
    """The stock KV cache of one QSA layer, sized once to the rows target.

    Identical to ``KVCache`` except when a write needs more room while a
    ``qsa_rows_target`` scope is active and the target covers the write: the
    buffers then grow straight to the target (the history kept, the rest
    zeros) instead of by one step. The write itself and the views it returns
    are the stock ones, so attention reads exactly the same rows.
    """

    def update_and_fetch(self, keys, values):
        prev = int(self.offset)
        needed = prev + int(keys.shape[2])
        if self.keys is None or needed > int(self.keys.shape[2]):
            target = qsa_rows_target_value()
            if target >= needed:
                self._grow_to(target, keys, values)
        return super().update_and_fetch(keys, values)

    def _grow_to(self, rows: int, keys: mx.array, values: mx.array) -> None:
        batch, heads, _steps, key_dim = keys.shape
        value_dim = values.shape[3]
        prev = int(self.offset)
        if self.keys is None or prev == 0:
            self.keys = mx.zeros((batch, heads, rows, key_dim), keys.dtype)
            self.values = mx.zeros((batch, heads, rows, value_dim), values.dtype)
            return
        self.keys = mx.concatenate(
            [
                self.keys[..., :prev, :],
                mx.zeros((batch, heads, rows - prev, key_dim), self.keys.dtype),
            ],
            axis=2,
        )
        self.values = mx.concatenate(
            [
                self.values[..., :prev, :],
                mx.zeros((batch, heads, rows - prev, value_dim), self.values.dtype),
            ],
            axis=2,
        )


class QSACache:
    """Cache for one QSA layer: the attention KV plus the indexer's raw key
    stream and the incrementally maintained pooled (mean->norm->rope) block
    keys. Single-sequence.

    The raw/pooled streams are POSITIONAL buffers keyed to ``kv.offset``, not
    append-only logs: every write lands at the absolute row range of the
    tokens being forwarded and the valid lengths derive from ``kv.offset``.
    That keeps the indexer streams in lockstep with the KV through every
    mutation the runtime performs — per-round speculative rollback,
    verified-window trims, and session-bank ``state`` round-trips — which
    also makes the layer trimmable like a plain ``KVCache`` instead of being
    deep-cloned every verify round. (Append-only streams desynced from the
    KV on the first rollback and, past the indexer's engage threshold, built
    a selection mask longer than the KV: the 2026-08-27 OpenCode
    ``broadcast_shapes (1,1,4,3719) vs (1,24,4,3715)`` crash.)"""

    step = 256

    def __init__(self, compress_ratio: int = 4):
        self.kv = QSAKVCache()
        self.ratio = max(1, int(compress_ratio))
        self.rows_gather_kv_m4 = _qsa_stock_rows_gather_kv
        self.raw_keys: Optional[mx.array] = None  # [1, cap, index_head_dim]
        self.pooled: Optional[mx.array] = None  # [1, cap_blocks, index_head_dim]
        self.pooled_len = 0  # valid pooled blocks
        # Exact 3-axis M-RoPE coordinates [3, cap] int32 for every raw key row
        # when vision/M-RoPE is active (None for plain text sequential rope).
        # Preserved across speculative rollback and overwritten-group restore
        # so re-pooling an incomplete group after rejection uses each block's
        # original group-start (t, h, w) coordinates.
        self.position_ids: Optional[mx.array] = None
        # Highest token offset backed by non-sequential 3-axis M-RoPE coordinates
        # (from vision_rope_state table or explicit positions3), so compiled
        # decode never pools a block straddling the image-table boundary with
        # sequential 1D coordinates.
        self._vision_table_end: int = 0
        # Bounded speculative-round boundary snapshots (O(ratio) tail state per
        # open round) so rollback across group boundaries or crop-to-0 restores
        # exact raw keys, M-RoPE positions, and pooled blocks.
        self._spec_stack: list[dict[str, Any]] = []
        # fp32-transposed mirror of ``pooled`` [1, 1, D, cap_blocks], kept in
        # lockstep by write_pooled. The indexer used to upcast + transpose the
        # ENTIRE pooled table on every forward of every QSA layer — 33.5 MB
        # allocated and freed per layer per decoded token at 262K context
        # (#393 audit). Same values (astype of the same bf16 blocks), so
        # selection is bit-identical; this is allocation hygiene only.
        self.pooled_f32_t: Optional[mx.array] = None
        # Host-planned graph buckets can be reserved before the first array
        # write, when dtype/head width are not known yet.  The next write
        # materializes the pending capacity with the actual projected dtype.
        self._reserved_raw_capacity = 0
        self._reserved_pooled_capacity = 0
        # Optional symmetric INT8 KV bank (SymInt8KVBank) for S-Mode QSA layers.
        # Strictly None in default Lossless BF16/FP16 mode and on dense batches.
        self.kv_i8: Any = None
        self._kv_dtype: Any = None
        self._cow_prefix_pages: Optional[tuple[Any, ...]] = None
        self._cow_parked_tail_only: bool = False

    requires_restore_meta = True

    @property
    def uses_kv_int8(self) -> bool:
        return self.kv_i8 is not None

    def materialize_if_parked(self) -> None:
        """Expand a page-backed parked slot (shared pages + private tail) back to dense buffers."""
        if not self._cow_parked_tail_only:
            return
        pages = self._cow_prefix_pages
        if not pages:
            self._cow_parked_tail_only = False
            return
        pg = int(pages[0].page_size)
        bpp = pg // max(1, int(self.ratio))
        off = int(self.kv.offset)
        nb = min(int(self.pooled_len), off // max(1, int(self.ratio)))
        prefix_toks = len(pages) * pg
        prefix_blks = len(pages) * bpp
        tail_toks = max(0, off - prefix_toks)
        tail_blks = max(0, nb - prefix_blks)

        k_parts = [p.keys for p in pages]
        v_parts = [p.values for p in pages]
        r_parts = [p.raw_keys for p in pages]
        p_parts = [p.pooled for p in pages]
        if tail_toks > 0:
            if self.kv.keys is not None and int(self.kv.keys.shape[2]) >= tail_toks:
                k_parts.append(self.kv.keys[0, :, :tail_toks, :])
            if self.kv.values is not None and int(self.kv.values.shape[2]) >= tail_toks:
                v_parts.append(self.kv.values[0, :, :tail_toks, :])
            if self.raw_keys is not None and int(self.raw_keys.shape[1]) >= tail_toks:
                r_parts.append(self.raw_keys[0, :tail_toks, :])
        if tail_blks > 0 and self.pooled is not None and int(self.pooled.shape[1]) >= tail_blks:
            p_parts.append(self.pooled[0, :tail_blks, :])

        self.kv.keys = mx.concatenate(k_parts, axis=1)[None, :, :off, :]
        self.kv.values = mx.concatenate(v_parts, axis=1)[None, :, :off, :]
        self.kv.offset = off
        self.raw_keys = mx.concatenate(r_parts, axis=0)[None, :off, :]
        self.pooled = mx.concatenate(p_parts, axis=0)[None, :nb, :] if nb > 0 else None
        self.pooled_len = nb
        self.pooled_f32_t = None
        self._reserved_raw_capacity = int(self.raw_keys.shape[1]) if self.raw_keys is not None else 0
        self._reserved_pooled_capacity = int(self.pooled.shape[1]) if self.pooled is not None else 0
        self._cow_parked_tail_only = False

    def compact_to_parked_tail(self) -> bool:
        """Drop redundant dense shared-prefix rows once immutable COW pages are bound."""
        if self._cow_parked_tail_only or not self._cow_prefix_pages or self.kv_i8 is not None:
            return False
        # Pages it has by name alone are no copy: those rows are the ones this chat reads.
        pages = tuple(itertools.takewhile(lambda page: page.keys is not None, self._cow_prefix_pages))
        if not pages:
            return False
        pg = int(pages[0].page_size)
        ratio = max(1, int(self.ratio))
        bpp = pg // ratio
        off = int(self.kv.offset)
        nb = min(int(self.pooled_len), off // ratio)
        prefix_toks = len(pages) * pg
        prefix_blks = len(pages) * bpp
        if prefix_toks <= 0 or prefix_toks > off or prefix_blks > nb:
            return False
        if self.kv.keys is None or self.kv.values is None or self.raw_keys is None:
            return False
        tail_toks = off - prefix_toks
        tail_blks = nb - prefix_blks
        self.kv.keys = (
            mx.array(self.kv.keys[:, :, prefix_toks:off, :])
            if tail_toks > 0
            else mx.zeros((1, int(self.kv.keys.shape[1]), 0, int(self.kv.keys.shape[3])), dtype=self.kv.keys.dtype)
        )
        self.kv.values = (
            mx.array(self.kv.values[:, :, prefix_toks:off, :])
            if tail_toks > 0
            else mx.zeros((1, int(self.kv.values.shape[1]), 0, int(self.kv.values.shape[3])), dtype=self.kv.values.dtype)
        )
        self.raw_keys = (
            mx.array(self.raw_keys[:, prefix_toks:off, :])
            if tail_toks > 0
            else mx.zeros((1, 0, int(self.raw_keys.shape[2])), dtype=self.raw_keys.dtype)
        )
        if self.pooled is not None:
            self.pooled = (
                mx.array(self.pooled[:, prefix_blks:nb, :])
                if tail_blks > 0
                else mx.zeros((1, 0, int(self.pooled.shape[2])), dtype=self.pooled.dtype)
            )
        self.kv.offset = off
        self.pooled_len = nb
        self.pooled_f32_t = None
        self._cow_prefix_pages, self._cow_parked_tail_only = pages, True
        return True

    def estimated_materialized_nbytes(self) -> int:
        """Projected dense byte footprint once any parked COW prefix pages materialize."""
        total = int(self.nbytes)
        if not self._cow_parked_tail_only or not self._cow_prefix_pages:
            return total
        for page in self._cow_prefix_pages:
            for buf in (page.keys, page.values, page.raw_keys, page.pooled):
                if buf is not None:
                    total += int(buf.nbytes)
        return total

    @property
    def offset(self) -> int:
        return self.kv.offset

    @staticmethod
    def _grown_cap(end: int, current: int, step: int) -> int:
        """Geometric (doubling) growth, step-aligned.

        The previous fixed +``step`` growth full-copied the buffer every 256
        rows: Θ(N²) memcpy — ~34 GB of pure copy traffic per QSA layer over
        a 262K decode, times 13 caches (#393 audit). Doubling bounds total
        copy traffic at O(N) with at most 2x capacity overshoot; ``nbytes``
        keeps reporting real capacity so memory accounting stays honest."""
        cap = ((end + step - 1) // step) * step
        return max(cap, 2 * current)

    def _growth_rows(self, end: int, current: int, reserved: int, per_row: int = 1) -> int:
        """Rows a growing raw (per_row 1) or pooled (per_row = ratio) buffer takes.

        Inside a ``qsa_rows_target`` scope that covers the write, the target
        (in this buffer's own rows), so the index buffers stay the same size
        as the attention buffers; otherwise the geometric growth above. A
        staged host reservation (compiled-indexer graph buckets) may demand a
        wider backing in either case.
        """

        target = qsa_rows_target_value() // max(1, int(per_row))
        if target >= end:
            return max(target, reserved)
        return max(self._grown_cap(end, current, self.step), reserved)

    def _ensure_position_ids_capacity(self, end: int) -> None:
        if self.position_ids is None or end > int(self.position_ids.shape[1]):
            current = 0 if self.position_ids is None else int(self.position_ids.shape[1])
            cap = self._growth_rows(end, current, self._reserved_raw_capacity)
            grown = mx.zeros((3, cap), mx.int32)
            if self.position_ids is not None:
                grown[:, :current] = self.position_ids
            self.position_ids = grown

    @staticmethod
    def _positions3_for_span(
        start: int,
        length: int,
        vrope: Optional[tuple[Optional[mx.array], int]] = None,
    ) -> mx.array:
        positions = mx.arange(start, start + length, dtype=mx.int32)
        if vrope is None:
            return mx.broadcast_to(positions[None, :], (3, length))
        table, delta = vrope
        shifted = mx.broadcast_to((positions + int(delta))[None, :], (3, length))
        if table is not None and int(table.shape[1]) > 0:
            tlen = int(table.shape[1])
            prompt_pos = mx.take(table, mx.clip(positions, 0, tlen - 1), axis=1)
            return mx.where((positions < tlen)[None, :], prompt_pos, shifted).astype(mx.int32)
        return shifted.astype(mx.int32)

    def write_raw(
        self,
        keys: mx.array,
        positions3: Optional[mx.array] = None,
        *,
        start_override: Optional[int] = None,
    ) -> None:
        """Store this forward's indexer keys (and optional 3-axis M-RoPE
        positions) at their absolute positions.

        Called before ``kv.update_and_fetch`` advances the offset, so
        ``kv.offset`` IS the absolute position of ``keys[:, 0]``. After a
        trim or speculative rollback the same positions are overwritten cleanly
        without losing pre-round tail keys or spatial M-RoPE coordinates."""
        if self._cow_parked_tail_only:
            self.materialize_if_parked()
        start = self.kv.offset if start_override is None else int(start_override)
        length = int(keys.shape[1])
        end = start + length
        # If an active speculative round has a caller overwriting tokens inside
        # the pre-round committed region, preserve those exact pre-round rows.
        if self._spec_stack and self.raw_keys is not None:
            snap = self._spec_stack[-1]
            overlap_end = min(end, int(snap["base_offset"]))
            if start < overlap_end:
                saved = snap["overwritten_raw"]
                if start not in saved:
                    saved[start] = (
                        overlap_end,
                        mx.array(self.raw_keys[:, start:overlap_end, :]),
                        None
                        if self.position_ids is None
                        else mx.array(self.position_ids[:, start:overlap_end]),
                    )
        if self.raw_keys is None or end > self.raw_keys.shape[1]:
            current = 0 if self.raw_keys is None else self.raw_keys.shape[1]
            cap = self._growth_rows(end, current, self._reserved_raw_capacity)
            grown = mx.zeros((1, cap, keys.shape[2]), keys.dtype)
            if self.raw_keys is not None:
                grown[:, : self.raw_keys.shape[1], :] = self.raw_keys
            self.raw_keys = grown
        self.raw_keys[:, start:end, :] = keys
        if self._cow_prefix_pages:
            pg_sz = self._cow_prefix_pages[0].page_size
            if start < len(self._cow_prefix_pages) * pg_sz:
                keep_p = max(0, int(start) // pg_sz)
                self._cow_prefix_pages = self._cow_prefix_pages[:keep_p] or None
        self.record_position_ids(start, length, positions3=positions3)

    def record_position_ids(
        self,
        start: int,
        length: int,
        positions3: Optional[mx.array] = None,
    ) -> None:
        """Maintain tracked 3-axis M-RoPE position IDs for ``[start, start + length)``.

        Called by both eager ``write_raw`` and compiled indexer commits so
        compiled decode past an image with zero RoPE delta never leaves
        ``[0, 0, 0]`` holes in ``self.position_ids`` for a later eager prefill.
        """
        start = int(start)
        length = int(length)
        if length <= 0:
            return
        end = start + length
        vrope = vision_rope_state() if positions3 is None else None
        if positions3 is not None:
            if end > self._vision_table_end:
                self._vision_table_end = end
        elif vrope is not None:
            tlen = _vision_rope_table_len(vrope)
            if tlen > self._vision_table_end:
                self._vision_table_end = tlen
        if positions3 is None and vrope is None and self.position_ids is None:
            return
        if self.position_ids is None and start > 0:
            # Backfill any earlier sequential prefix before the first media span.
            self._ensure_position_ids_capacity(end)
            self.position_ids[:, :start] = self._positions3_for_span(0, start, vrope)
        else:
            self._ensure_position_ids_capacity(end)
        if positions3 is not None:
            pos_arr = positions3.astype(mx.int32)
            if pos_arr.ndim == 3:
                pos_arr = pos_arr[:, 0, :]
            self.position_ids[:, start:end] = pos_arr
        else:
            self.position_ids[:, start:end] = self._positions3_for_span(start, length, vrope)

    def _invalidate_rot8_adapters(self, *, from_block: int = 0) -> None:
        adapters = self.__dict__.get("_rot8_adapters")
        if not adapters:
            return
        if from_block <= 0:
            for entry in adapters.values():
                entry[0].reset()
            adapters.clear()
            self._rot8_generation = int(self.__dict__.get("_rot8_generation", 0)) + 1
            return
        for key, entry in list(adapters.items()):
            adapter = entry[0]
            if adapter.committed_blocks > from_block:
                adapter.reset()
                del adapters[key]

    def write_pooled(self, blocks: mx.array, nb_start: int, nb_total: int) -> None:
        self._invalidate_rot8_adapters(from_block=int(nb_start))
        if self._spec_stack and self.pooled is not None:
            snap = self._spec_stack[-1]
            overlap_end = min(int(nb_total), int(snap["base_pooled_len"]))
            if int(nb_start) < overlap_end:
                saved_p = snap.setdefault("overwritten_pooled", {})
                if int(nb_start) not in saved_p:
                    saved_p[int(nb_start)] = (
                        overlap_end,
                        mx.array(self.pooled[:, int(nb_start) : overlap_end, :]),
                    )
        if self.pooled is None or nb_total > self.pooled.shape[1]:
            current = 0 if self.pooled is None else self.pooled.shape[1]
            cap = self._growth_rows(
                nb_total, current, self._reserved_pooled_capacity, self.ratio
            )
            grown = mx.zeros((1, cap, blocks.shape[2]), blocks.dtype)
            if self.pooled is not None:
                grown[:, : self.pooled.shape[1], :] = self.pooled
            self.pooled = grown
        self.pooled[:, nb_start:nb_total, :] = blocks
        # Skip the eager fp32-transposed mirror once direct Metal scoring owns
        # the layer (nb_total >= _qsa_pooled_direct_min_blocks()); pooled_f32_view
        # still rebuilds it lazily if any fallback consumer requests it.
        if (
            _qsa_pooled_direct_enabled()
            and _is_gpu_metal_context()
            and int(nb_total) >= _qsa_pooled_direct_min_blocks()
        ):
            self.pooled_f32_t = None
        else:
            cap_blocks = self.pooled.shape[1]
            if self.pooled_f32_t is None:
                self.pooled_f32_t = mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[
                    :, None
                ]
            elif self.pooled_f32_t.shape[3] < cap_blocks:
                grown_t = mx.zeros((1, 1, blocks.shape[2], cap_blocks), mx.float32)
                grown_t[..., : self.pooled_f32_t.shape[3]] = self.pooled_f32_t
                self.pooled_f32_t = grown_t
                self.pooled_f32_t[..., nb_start:nb_total] = mx.swapaxes(
                    blocks.astype(mx.float32), 1, 2
                )[:, None]
            else:
                self.pooled_f32_t[..., nb_start:nb_total] = mx.swapaxes(
                    blocks.astype(mx.float32), 1, 2
                )[:, None]
        self.pooled_len = nb_total

    def pooled_f32_view(self, nb: int) -> mx.array:
        """[1, 1, D, nb] fp32 view of the valid pooled blocks.

        Rebuilds the mirror from ``pooled`` after a state restore (setter
        drops it) or a compiled-indexer commit (which replaces ``pooled``
        wholesale and nulls the mirror); otherwise a zero-copy slice of the
        maintained buffer."""
        if self.pooled_f32_t is None or self.pooled_f32_t.shape[3] < nb:
            self.pooled_f32_t = mx.swapaxes(
                self.pooled.astype(mx.float32), 1, 2
            )[:, None]
        return self.pooled_f32_t[..., :nb]

    def reserve_indexer_capacity(
        self,
        *,
        raw_capacity: int,
        pooled_capacity: int,
    ) -> None:
        """Reserve fixed backing shapes before an indexer graph is traced.

        The MTP replay planner calls this on the host.  Existing allocations
        grow immediately and retain their active prefix; a pristine cache
        records the request until its first projected rows establish dtype and
        head width.  No reservation may truncate a live logical frontier.
        """

        raw_requested = int(raw_capacity)
        pooled_requested = int(pooled_capacity)
        if raw_requested < 0 or pooled_requested < 0:
            raise ValueError(
                "QSA reserved capacities must be non-negative; got "
                f"raw={raw_requested}, pooled={pooled_requested}"
            )

        raw_existing = 0 if self.raw_keys is None else int(self.raw_keys.shape[1])
        pooled_existing = 0 if self.pooled is None else int(self.pooled.shape[1])
        raw_target = max(
            raw_requested,
            raw_existing,
            self._reserved_raw_capacity,
        )
        pooled_target = max(
            pooled_requested,
            pooled_existing,
            self._reserved_pooled_capacity,
        )
        if raw_target < self.offset:
            raise ValueError(
                f"raw capacity {raw_target} cannot cover QSA offset {self.offset}"
            )
        if pooled_target < self.pooled_len:
            raise ValueError(
                "pooled capacity cannot truncate the valid QSA frontier: "
                f"{pooled_target} < {self.pooled_len}"
            )

        self._reserved_raw_capacity = raw_target
        self._reserved_pooled_capacity = pooled_target
        if self.raw_keys is not None and raw_target > raw_existing:
            grown = mx.zeros(
                (1, raw_target, self.raw_keys.shape[2]),
                self.raw_keys.dtype,
            )
            grown[:, :raw_existing, :] = self.raw_keys
            self.raw_keys = grown
        if self.pooled is not None and pooled_target > pooled_existing:
            grown = mx.zeros(
                (1, pooled_target, self.pooled.shape[2]),
                self.pooled.dtype,
            )
            grown[:, :pooled_existing, :] = self.pooled
            self.pooled = grown

    def begin_speculative_round(self) -> int:
        """Bookmark the committed QSA frontier before a speculative round.

        Captures O(ratio) tail state (incomplete group raw keys, 3-axis M-RoPE
        positions, and the boundary pooled block) so rolling back across a
        group boundary, rolling back multiple rounds, or cropping to 0 leaves
        zero residual state from rejected tokens.
        """
        base_offset = int(self.kv.offset)
        base_pooled = min(int(self.pooled_len), base_offset // self.ratio)
        tail_start = base_pooled * self.ratio
        tail_raw = (
            None
            if self.raw_keys is None or base_offset <= tail_start
            else mx.array(self.raw_keys[:, tail_start:base_offset, :])
        )
        tail_pos = (
            None
            if self.position_ids is None or base_offset <= tail_start
            else mx.array(self.position_ids[:, tail_start:base_offset])
        )
        boundary_pooled = (
            None
            if self.pooled is None or base_pooled == 0
            else mx.array(self.pooled[:, base_pooled - 1 : base_pooled, :])
        )
        self._spec_stack.append(
            {
                "base_offset": base_offset,
                "base_pooled_len": base_pooled,
                "tail_start": tail_start,
                "tail_raw": tail_raw,
                "tail_pos": tail_pos,
                "boundary_pooled": boundary_pooled,
                "overwritten_raw": {},
                "overwritten_pooled": {},
                "had_position_ids": self.position_ids is not None,
            }
        )
        return base_offset

    def _clear_rejected_tail(self, target_offset: int, target_pooled: int) -> None:
        if self.raw_keys is not None and target_offset < int(self.raw_keys.shape[1]):
            cap = int(self.raw_keys.shape[1])
            self.raw_keys[:, target_offset:cap, :] = 0
        if self.position_ids is not None and target_offset < int(self.position_ids.shape[1]):
            cap = int(self.position_ids.shape[1])
            self.position_ids[:, target_offset:cap] = 0
        if self.pooled is not None and target_pooled < int(self.pooled.shape[1]):
            cap_b = int(self.pooled.shape[1])
            self.pooled[:, target_pooled:cap_b, :] = 0
            if self.pooled_f32_t is not None:
                self.pooled_f32_t[..., target_pooled:cap_b] = 0

    def rollback_speculative_round(self, keep_tokens: int = 0) -> int:
        """Roll back the most recent speculative round, keeping ``keep_tokens``.

        Restores exact pre-round tail raw keys, exact M-RoPE positions, and
        clears all rejected raw/pooled slots beyond ``base_offset + keep_tokens``.
        Returns the number of trimmed tokens.
        """
        if self._cow_parked_tail_only:
            self.materialize_if_parked()
        if not self._spec_stack:
            return 0
        snap = self._spec_stack.pop()
        base_offset = int(snap["base_offset"])
        base_pooled = int(snap["base_pooled_len"])
        target_offset = max(0, base_offset + max(0, int(keep_tokens)))
        trim_n = max(0, int(self.kv.offset) - target_offset)
        if trim_n > 0:
            self.kv.trim(trim_n)

        # Restore any pre-round committed rows that were overwritten during the round.
        for ov_start, (ov_end, saved_raw, saved_pos) in snap["overwritten_raw"].items():
            if self.raw_keys is not None:
                self.raw_keys[:, ov_start:ov_end, :] = saved_raw
            if self.position_ids is not None and saved_pos is not None:
                self.position_ids[:, ov_start:ov_end] = saved_pos
        inv_from: Optional[int] = None
        for ov_b_start, (ov_b_end, saved_pooled) in snap.get("overwritten_pooled", {}).items():
            if self.pooled is not None:
                self.pooled[:, ov_b_start:ov_b_end, :] = saved_pooled
                inv_from = int(ov_b_start) if inv_from is None else min(inv_from, int(ov_b_start))
                if self.pooled_f32_t is not None:
                    self.pooled_f32_t[..., ov_b_start:ov_b_end] = mx.swapaxes(
                        saved_pooled.astype(mx.float32), 1, 2
                    )[:, None]

        tail_start = int(snap["tail_start"])
        if snap["tail_raw"] is not None and self.raw_keys is not None:
            restore_end = min(base_offset, target_offset)
            if restore_end > tail_start:
                self.raw_keys[:, tail_start:restore_end, :] = snap["tail_raw"][
                    :, : restore_end - tail_start, :
                ]
        if snap["tail_pos"] is not None and self.position_ids is not None:
            restore_end = min(base_offset, target_offset)
            if restore_end > tail_start:
                self.position_ids[:, tail_start:restore_end] = snap["tail_pos"][
                    :, : restore_end - tail_start
                ]
        if (
            snap["boundary_pooled"] is not None
            and self.pooled is not None
            and base_pooled > 0
            and target_offset >= base_pooled * self.ratio
        ):
            self.pooled[:, base_pooled - 1 : base_pooled, :] = snap["boundary_pooled"]
            b_idx = base_pooled - 1
            inv_from = b_idx if inv_from is None else min(inv_from, b_idx)
            if self.pooled_f32_t is not None:
                self.pooled_f32_t[..., base_pooled - 1 : base_pooled] = mx.swapaxes(
                    snap["boundary_pooled"].astype(mx.float32), 1, 2
                )[:, None]

        # Kept speculative tokens may have completed new blocks beyond base_pooled.
        target_pooled = min(int(self.pooled_len), target_offset // self.ratio)
        if keep_tokens == 0:
            target_pooled = min(target_pooled, base_pooled)
        self.pooled_len = target_pooled
        self._invalidate_rot8_adapters(
            from_block=target_pooled if inv_from is None else min(inv_from, target_pooled)
        )
        self._clear_rejected_tail(target_offset, target_pooled)
        if self._cow_prefix_pages:
            pg_sz = self._cow_prefix_pages[0].page_size
            keep_p = max(0, int(target_offset) // pg_sz)
            if keep_p < len(self._cow_prefix_pages):
                self._cow_prefix_pages = self._cow_prefix_pages[:keep_p] or None
        if keep_tokens == 0 and target_offset == 0 and not snap.get("had_position_ids", True):
            self.position_ids = None
        _v3_route_count("qsa_atomic_mrope_rollback")
        return trim_n

    def commit_speculative_path(
        self,
        accepted_tree_indices: Sequence[int] | mx.array,
        *,
        tree_k: mx.array,
        tree_v: mx.array,
        tree_raw_keys: mx.array,
        tree_positions3: Optional[mx.array] = None,
        indexer: Optional["QSAIndexer"] = None,
    ) -> int:
        """Atomically commit only the accepted tree-verify path into this cache.

        Ignores any negative padding sentinels (e.g. ``-1``) in
        ``accepted_tree_indices``. Validates every index BEFORE mutating any
        buffer, reconciles any open speculative bookmark so rejected sibling
        writes cannot bleed, and updates KV, raw indexer keys, 3-axis M-RoPE
        positions, and newly completed pooled blocks in lockstep.
        """
        if isinstance(accepted_tree_indices, mx.array):
            raw_ids = [int(x) for x in accepted_tree_indices.reshape(-1).tolist()]
        else:
            raw_ids = [int(x) for x in accepted_tree_indices]
        valid_ids = [idx for idx in raw_ids if idx >= 0]
        tree_len = min(
            int(tree_k.shape[2]),
            int(tree_v.shape[2]),
            int(tree_raw_keys.shape[1]),
        )
        if tree_positions3 is not None:
            tree_len = min(tree_len, int(tree_positions3.shape[-1]))
        for idx in valid_ids:
            if idx >= tree_len:
                raise IndexError(
                    f"accepted tree index {idx} out of bounds for tree_len={tree_len}"
                )
        if not valid_ids:
            if self._spec_stack:
                self.rollback_speculative_round(keep_tokens=0)
            _v3_route_count("qsa_atomic_path_commit")
            return 0
        if self._spec_stack:
            self.rollback_speculative_round(keep_tokens=0)
        idx_arr = mx.array(valid_ids, dtype=mx.int32)
        sel_k = mx.take(tree_k, idx_arr, axis=2)
        sel_v = mx.take(tree_v, idx_arr, axis=2)
        sel_raw = mx.take(tree_raw_keys, idx_arr, axis=1)
        sel_pos3 = (
            None
            if tree_positions3 is None
            else mx.take(tree_positions3, idx_arr, axis=-1)
        )
        self.write_raw(sel_raw, positions3=sel_pos3)
        if self.kv_i8 is not None:
            pos0 = int(self.kv.offset)
            self.kv_i8.append(sel_k, sel_v, pos0)
            self.kv.offset = pos0 + int(sel_k.shape[2])
        else:
            self.kv.update_and_fetch(sel_k, sel_v)
        if indexer is not None:
            indexer._extend_pooled(self, int(self.kv.offset))
        _v3_route_count("qsa_atomic_path_commit")
        return len(valid_ids)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        if self._cow_parked_tail_only:
            self.materialize_if_parked()
        trimmed = self.kv.trim(n)
        target_offset = int(self.kv.offset)
        # If trimming crosses an active speculative bookmark, restore the saved
        # pre-round tail, overwritten pooled blocks & M-RoPE positions before truncating.
        inv_from: Optional[int] = None
        while self._spec_stack and target_offset <= int(self._spec_stack[-1]["base_offset"]):
            snap = self._spec_stack.pop()
            for ov_start, (ov_end, saved_raw, saved_pos) in snap["overwritten_raw"].items():
                end_keep = min(ov_end, target_offset)
                if end_keep > ov_start:
                    if self.raw_keys is not None:
                        self.raw_keys[:, ov_start:end_keep, :] = saved_raw[
                            :, : end_keep - ov_start, :
                        ]
                    if self.position_ids is not None and saved_pos is not None:
                        self.position_ids[:, ov_start:end_keep] = saved_pos[
                            :, : end_keep - ov_start
                        ]
            target_pooled_cap = target_offset // self.ratio
            for ov_b_start, (ov_b_end, saved_pooled) in snap.get("overwritten_pooled", {}).items():
                end_b = min(ov_b_end, target_pooled_cap)
                if end_b > ov_b_start and self.pooled is not None:
                    sliced = saved_pooled[:, : end_b - ov_b_start, :]
                    self.pooled[:, ov_b_start:end_b, :] = sliced
                    inv_from = int(ov_b_start) if inv_from is None else min(inv_from, int(ov_b_start))
                    if self.pooled_f32_t is not None:
                        self.pooled_f32_t[..., ov_b_start:end_b] = mx.swapaxes(
                            sliced.astype(mx.float32), 1, 2
                        )[:, None]
            base_pooled = int(snap["base_pooled_len"])
            if (
                snap["boundary_pooled"] is not None
                and self.pooled is not None
                and base_pooled > 0
                and target_offset >= base_pooled * self.ratio
            ):
                self.pooled[:, base_pooled - 1 : base_pooled, :] = snap["boundary_pooled"]
                b_idx = base_pooled - 1
                inv_from = b_idx if inv_from is None else min(inv_from, b_idx)
                if self.pooled_f32_t is not None:
                    self.pooled_f32_t[..., base_pooled - 1 : base_pooled] = mx.swapaxes(
                        snap["boundary_pooled"].astype(mx.float32), 1, 2
                    )[:, None]
            tail_start = int(snap["tail_start"])
            restore_end = min(int(snap["base_offset"]), target_offset)
            if snap["tail_raw"] is not None and self.raw_keys is not None and restore_end > tail_start:
                self.raw_keys[:, tail_start:restore_end, :] = snap["tail_raw"][
                    :, : restore_end - tail_start, :
                ]
            if snap["tail_pos"] is not None and self.position_ids is not None and restore_end > tail_start:
                self.position_ids[:, tail_start:restore_end] = snap["tail_pos"][
                    :, : restore_end - tail_start
                ]
        self.pooled_len = min(self.pooled_len, target_offset // self.ratio)
        self._invalidate_rot8_adapters(
            from_block=self.pooled_len if inv_from is None else min(inv_from, self.pooled_len)
        )
        self._clear_rejected_tail(target_offset, self.pooled_len)
        if self._cow_prefix_pages:
            pg_sz = self._cow_prefix_pages[0].page_size
            keep_p = max(0, int(target_offset) // pg_sz)
            if keep_p < len(self._cow_prefix_pages):
                self._cow_prefix_pages = self._cow_prefix_pages[:keep_p] or None
        return trimmed

    @property
    def nbytes(self) -> int:
        total = self.kv.nbytes + (self.kv_i8.nbytes if self.kv_i8 is not None else 0)
        for buffer in (self.raw_keys, self.pooled, self.pooled_f32_t):
            if buffer is not None:
                total += buffer.nbytes
        return total

    @property
    def meta_state(self) -> tuple[str, ...] | None:
        if self.kv_i8 is None:
            return None
        dtype_name = "float16" if self._kv_dtype == mx.float16 else "bfloat16"
        return ("qsa_sym_int8_v1", dtype_name, str(int(self.step)))

    @meta_state.setter
    def meta_state(self, value: Any) -> None:
        if value is None:
            self._kv_dtype = None
            return
        if not isinstance(value, (tuple, list)) or len(value) < 2:
            raise ValueError(f"invalid QSACache.meta_state: {value!r}")
        tag = str(value[0])
        if tag != "qsa_sym_int8_v1":
            raise ValueError(f"unsupported QSACache.meta_state tag: {tag!r}")
        dtype_name = str(value[1]).strip().lower()
        if dtype_name == "float16":
            self._kv_dtype = mx.float16
        elif dtype_name == "bfloat16":
            self._kv_dtype = mx.bfloat16
        else:
            raise ValueError(f"unsupported QSACache INT8 kv_dtype: {dtype_name!r}")
        if len(value) >= 3:
            step = int(value[2])
            if step >= 1:
                self.step = step
                if self.kv_i8 is not None:
                    self.kv_i8.step = step

    @property
    def state(self):
        if self._cow_parked_tail_only:
            self.materialize_if_parked()
        off = int(self.kv.offset)
        nb = min(self.pooled_len, off // self.ratio)
        raw = None if self.raw_keys is None else self.raw_keys[:, :off, :]
        pooled = None if self.pooled is None or nb == 0 else self.pooled[:, :nb, :]
        if self.kv_i8 is not None:
            return (
                self.kv_i8.k_i8[:, :off, :],
                self.kv_i8.k_sc[:, :off],
                self.kv_i8.v_i8[:, :off, :],
                self.kv_i8.v_sc[:, :off],
                raw,
                pooled,
            )
        return (*self.kv.state, raw, pooled)

    def state_for_writing(self) -> tuple:
        """The state for the SSD writer. A chat that waited for its write in a group's pages may have had to
        leave them, and is an ordinary cache by then."""

        return self.state

    @state.setter
    def state(self, v):
        if isinstance(v, HeldQSACache):
            v.name_pages()
            v.lend_to(self)
            return
        if isinstance(v, QSACache):  # it was saved in a group's pages and has had to leave them since
            v = tuple(None if leaf is None else leaf[...] for leaf in v.state)
        if len(v) == 6:
            from mtplx.kernels.qsa_kv_int8_cache import SymInt8KVBank

            k_i8, k_sc, v_i8, v_sc, raw, pooled = v
            self.kv_i8 = SymInt8KVBank(k_i8, k_sc, v_i8, v_sc, step=self.step)
            self.kv.keys = None
            self.kv.values = None
            self.kv.offset = int(k_i8.shape[1])
            if self._kv_dtype is None:
                self._kv_dtype = raw.dtype if isinstance(raw, mx.array) else mx.bfloat16
        elif len(v) == 4:
            keys, values, raw, pooled = v
            self.kv_i8 = None
            self._kv_dtype = None
            self.kv.state = (keys, values)
        else:
            raise ValueError(
                "QSACache.state expects 4 dense leaves (keys, values, raw_keys, pooled) "
                "or 6 sym-INT8 leaves (k_i8, k_sc, v_i8, v_sc, raw_keys, pooled); got "
                f"{len(v)} leaves"
            )
        self.raw_keys = raw
        self.pooled = pooled
        # The valid pooled blocks are those the restored KV covers. A snapshot
        # decoded for a sub-prefix restore (cold tier, ``decode_payload_prefix``)
        # cuts keys and values to the restore point but hands over the donor's
        # whole pooled table: trusting its length made the indexer skip the
        # blocks of every later token and score against the donor's keys.
        self.pooled_len = (
            0
            if pooled is None
            else min(pooled.shape[1], int(self.kv.offset) // self.ratio)
        )
        # Derived mirror: rebuilt lazily on the first pooled_f32_view read.
        self.pooled_f32_t = None
        self._invalidate_rot8_adapters(from_block=0)
        self.position_ids = None
        self._vision_table_end = 0
        self._spec_stack = []
        self._reserved_raw_capacity = 0 if raw is None else int(raw.shape[1])
        self._reserved_pooled_capacity = 0 if pooled is None else int(pooled.shape[1])
        self._cow_prefix_pages = None
        self._cow_parked_tail_only = False


class BatchedQSACache:
    """0-indexed ragged-offset multi-sequence cache for one QSA layer (``B = 1..24``).

    Each active request slot ``b in [0, B)`` stores its live KV tokens at
    ``[0 .. offsets[b] - 1]`` and its pooled indexer blocks at
    ``[0 .. pooled_lens[b] - 1]`` with zero left-padding. That layout feeds
    ``qsa_verify_select.pooled_block_scores``, ``qsa_verify_select.token_lists``,
    ``qsa_rows_attend.batched_attention``, and ``qsa_dense_verify_fused`` directly
    with 64-bit ``size_t`` addressing and strict per-slot isolation.
    """

    step = 256
    is_batched_qsa = True
    is_paged = False

    def __init__(self, batch_size: int, compress_ratio: int = 4):
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"BatchedQSACache batch_size must be positive, got {b}")
        self.batch_size = b
        self.ratio = max(1, int(compress_ratio))
        self.offsets: list[int] = [0] * b
        self.pooled_lens: list[int] = [0] * b
        self.keys: Optional[mx.array] = None  # [B, H_kv, cap, D]
        self.values: Optional[mx.array] = None  # [B, H_kv, cap, D]
        self.raw_keys: Optional[mx.array] = None  # [B, cap, D_idx]
        self.pooled: Optional[mx.array] = None  # [B, cap_blocks, D_idx]
        self.indexer_budget: int = 0
        self.rope_delta: Optional[mx.array] = None
        self._vision_rows = None
        self._slot_cow_prefix_pages: list[Optional[tuple[Any, ...]]] = [None] * b

    def _valid_slot_cow_pages(self, slot_idx: int) -> tuple[Any, ...]:
        """Return still-valid full immutable COW prefix pages retained for ``slot_idx``."""
        if not (0 <= slot_idx < len(self._slot_cow_prefix_pages)):
            return ()
        raw = self._slot_cow_prefix_pages[slot_idx]
        if not raw:
            return ()
        off = int(self.offsets[slot_idx])
        nb = min(int(self.pooled_lens[slot_idx]), off // self.ratio)
        valid: list[Any] = []
        for p in raw:
            pg = int(p.page_size)
            if pg <= 0 or (pg % self.ratio) != 0:
                break
            bpp = pg // self.ratio
            if (
                int(p.valid_tokens) == pg
                and (len(valid) + 1) * pg <= off
                and (len(valid) + 1) * bpp <= nb
            ):
                valid.append(p)
            else:
                break
        return tuple(valid)

    def _bind_vision_rows(self, rows) -> None:
        # Prompt tables are immutable. Keep only references across joins,
        # permutations and extraction. Never shift logical cache offsets.
        if any(row is not None for row in rows):
            self._vision_rows = rows
            self.rope_delta = mx.array(
                [0 if row is None else row[1] for row in rows], dtype=mx.int32
            )

    @property
    def offset(self) -> int:
        return max(self.offsets) if self.offsets else 0

    @property
    def max_offset(self) -> int:
        return max(self.offsets) if self.offsets else 0

    @property
    def min_offset(self) -> int:
        return min(self.offsets) if self.offsets else 0

    def offsets_array(self) -> mx.array:
        return mx.array(self.offsets, dtype=mx.int32)

    def _aligned_cap(self, needed: int, current: int, align: int) -> int:
        from mtplx.batching.admission import qwen4_capacity_rows

        step = max(int(align), self.ratio)
        cap = ((max(1, int(needed)) + step - 1) // step) * step
        return max(cap, min(2 * int(current), qwen4_capacity_rows(needed)))

    def _ensure_kv_capacity(self, needed: int, keys: mx.array, values: mx.array) -> None:
        cur = 0 if self.keys is None else int(self.keys.shape[2])
        if self.keys is not None and needed <= cur and (cur % self.ratio == 0):
            return
        cap = self._aligned_cap(needed, cur, self.step)
        if cap % self.ratio != 0:
            cap = ((cap + self.ratio - 1) // self.ratio) * self.ratio
        b, hkv, _, kd = (int(d) for d in keys.shape)
        vd = int(values.shape[3])
        new_k = mx.zeros((b, hkv, cap, kd), dtype=keys.dtype)
        new_v = mx.zeros((b, hkv, cap, vd), dtype=values.dtype)
        if self.keys is not None and cur > 0:
            new_k[:, :, :cur, :] = self.keys
            new_v[:, :, :cur, :] = self.values
        self.keys = new_k
        self.values = new_v
        if cur > 0:
            mx.eval(new_k, new_v)  # the old copy goes before the next layer grows

    def _ensure_raw_capacity(self, needed: int, raw: mx.array) -> None:
        cur = 0 if self.raw_keys is None else int(self.raw_keys.shape[1])
        if self.raw_keys is not None and needed <= cur:
            return
        cap = self._aligned_cap(needed, cur, self.step)
        b, _, d_idx = (int(d) for d in raw.shape)
        grown = mx.zeros((b, cap, d_idx), dtype=raw.dtype)
        if self.raw_keys is not None and cur > 0:
            grown[:, :cur, :] = self.raw_keys
        self.raw_keys = grown
        if cur > 0:
            mx.eval(grown)

    def _ensure_pooled_capacity(self, needed_blocks: int, blocks: mx.array) -> None:
        cur = 0 if self.pooled is None else int(self.pooled.shape[1])
        if self.pooled is not None and needed_blocks <= cur:
            return
        b_step = max(64, self.step // self.ratio)
        cap = self._aligned_cap(needed_blocks * self.ratio, cur * self.ratio, b_step * self.ratio) // self.ratio
        b, _, d_idx = (int(d) for d in blocks.shape)
        grown = mx.zeros((b, cap, d_idx), dtype=blocks.dtype)
        if self.pooled is not None and cur > 0:
            grown[:, :cur, :] = self.pooled
        self.pooled = grown

    def write_raw_batched(self, raw: mx.array) -> None:
        """Write ``raw`` of shape ``[B, S, D_idx]`` at each slot's ``offsets[b]``."""

        b, s, _ = (int(d) for d in raw.shape)
        if b != self.batch_size:
            raise ValueError(f"BatchedQSACache expected B={self.batch_size}, got {b}")
        max_end = max(off + s for off in self.offsets)
        self._ensure_raw_capacity(max_end, raw)
        if self.min_offset == self.max_offset:
            off0 = self.offsets[0]
            self.raw_keys[:, off0 : off0 + s, :] = raw
            return
        b_idx = mx.arange(b, dtype=mx.int32)[:, None]
        t_idx = mx.array(self.offsets, dtype=mx.int32)[:, None] + mx.arange(s, dtype=mx.int32)[None, :]
        self.raw_keys[b_idx, t_idx, :] = raw

    def update_kv_batched(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Write ``k, v`` of shape ``[B, H_kv, S, D]`` at each slot's ``offsets[b]`` and advance."""

        b, hkv, s, _ = (int(d) for d in k.shape)
        if b != self.batch_size:
            raise ValueError(f"BatchedQSACache expected B={self.batch_size}, got {b}")
        max_end = max(off + s for off in self.offsets)
        self._ensure_kv_capacity(max_end, k, v)
        if self.min_offset == self.max_offset:
            off0 = self.offsets[0]
            self.keys[:, :, off0 : off0 + s, :] = k
            self.values[:, :, off0 : off0 + s, :] = v
        else:
            b_idx = mx.arange(b, dtype=mx.int32)[:, None, None]
            h_idx = mx.arange(hkv, dtype=mx.int32)[None, :, None]
            t_idx = (
                mx.array(self.offsets, dtype=mx.int32)[:, None, None]
                + mx.arange(s, dtype=mx.int32)[None, None, :]
            )
            self.keys[b_idx, h_idx, t_idx, :] = k
            self.values[b_idx, h_idx, t_idx, :] = v
        self.offsets = [off + s for off in self.offsets]
        return self.keys, self.values

    def trim_slots(self, trim_counts: Sequence[int]) -> None:
        """Roll back each slot ``b`` by ``trim_counts[b]`` tokens (e.g. rejected MTP drafts)."""

        if len(trim_counts) != self.batch_size:
            raise ValueError(
                f"trim_slots length {len(trim_counts)} != batch_size {self.batch_size}"
            )
        for b, n in enumerate(trim_counts):
            t = max(0, int(n))
            if t > 0:
                self.offsets[b] = max(0, self.offsets[b] - t)
                self.pooled_lens[b] = min(self.pooled_lens[b], self.offsets[b] // self.ratio)
                pages = self._slot_cow_prefix_pages[b] if b < len(self._slot_cow_prefix_pages) else None
                if pages and self.offsets[b] < len(pages) * int(pages[0].page_size):  # asked in every round
                    self._slot_cow_prefix_pages[b] = self._valid_slot_cow_pages(b) or None

    def is_trimmable(self) -> bool:
        return True

    @classmethod
    def from_single_caches(
        cls, caches: Sequence[QSACache], *, existing: BatchedQSACache | None = None,
        reserved: int = 0, verify_width: int = 1,
    ) -> "BatchedQSACache":
        """Merge live prefixes directly into one zero-padded destination per buffer."""
        if not caches:
            raise ValueError("from_single_caches requires at least one QSACache")
        for c in caches:
            if getattr(c, "_cow_parked_tail_only", False):
                c.materialize_if_parked()
        ratio = int(caches[0].ratio)
        previous = existing.batch_size if existing is not None else 0
        batch = cls(previous + len(caches), compress_ratio=ratio)
        vision = existing._vision_rows if existing is not None else None
        if existing is not None:
            batch.offsets[:previous] = existing.offsets
            batch.pooled_lens[:previous] = existing.pooled_lens
            batch.indexer_budget = existing.indexer_budget
        batch._bind_vision_rows(
            (vision or [None] * previous) + [getattr(c, "_mtplx_vision_rope", None) for c in caches]
        )
        batch.offsets[previous:] = [int(c.offset) for c in caches]
        batch.pooled_lens[previous:] = [min(int(c.pooled_len), int(c.offset) // ratio) for c in caches]
        batch.indexer_budget = max(
            batch.indexer_budget, max(int(getattr(c, "indexer_budget", 0)) for c in caches)
        )
        cap = batch._batch_cap(reserved, verify_width)

        # Never silently leave packed sym-INT8 slots as all-zero dense rows:
        # dequantize only each packed slot's live prefix [0, live) directly into
        # the already-priced dense destination (works for mixed and all-packed).
        packed_kv: dict[int, tuple[mx.array, mx.array]] = {}
        if any(getattr(c, "kv_i8", None) is not None for c in caches):
            target_dtype = None
            if existing is not None and existing.keys is not None:
                target_dtype = existing.keys.dtype
            if target_dtype is None:
                for c in caches:
                    if getattr(c, "kv_i8", None) is None and c.kv.keys is not None:
                        target_dtype = c.kv.keys.dtype
                        break
            if target_dtype is None:
                for c in caches:
                    cand_dt = getattr(c, "_kv_dtype", None) or getattr(c.raw_keys, "dtype", None)
                    if cand_dt in (mx.bfloat16, mx.float16):
                        target_dtype = cand_dt
                        break
            if target_dtype is None:
                target_dtype = mx.bfloat16
            for idx, c in enumerate(caches):
                kv_i8 = getattr(c, "kv_i8", None)
                live = int(batch.offsets[previous + idx])
                if kv_i8 is not None and live > 0:
                    packed_kv[idx] = kv_i8.dequant_slice(0, live, target_dtype)

        def merge(name, lengths, rows):
            old = getattr(existing, name, None)
            if name == "keys":
                inputs = [
                    packed_kv[idx][0] if idx in packed_kv else c.kv.keys
                    for idx, c in enumerate(caches)
                ]
            elif name == "values":
                inputs = [
                    packed_kv[idx][1] if idx in packed_kv else c.kv.values
                    for idx, c in enumerate(caches)
                ]
            else:
                inputs = [getattr(c, name) for c in caches]
            sample = old if old is not None else next((a for a in inputs if a is not None), None)
            if sample is None:
                return None
            shape = (batch.batch_size, *sample.shape[1:-2], rows, sample.shape[-1])
            out = mx.zeros(shape, dtype=sample.dtype)
            if old is not None:
                used = min(rows, old.shape[-2])
                out[:previous, ..., :used, :] = old[..., :used, :]
            for i, src in enumerate(inputs, previous):
                live = lengths[i]
                if src is not None and live:
                    out[i:i + 1, ..., :live, :] = src[..., :live, :]
            return out

        batch.keys = merge("keys", batch.offsets, cap)
        batch.values = merge("values", batch.offsets, cap)
        batch.raw_keys = merge("raw_keys", batch.offsets, cap)
        batch.pooled = merge("pooled", batch.pooled_lens, cap // ratio)
        if existing is not None and not isinstance(existing, PagedBatchedQSACache):
            for b_prev in range(previous):
                valid_prev = existing._valid_slot_cow_pages(b_prev)
                if valid_prev:
                    batch._slot_cow_prefix_pages[b_prev] = valid_prev
        for i, c in enumerate(caches, previous):
            raw_cow = getattr(c, "_cow_prefix_pages", None)
            if raw_cow:
                batch._slot_cow_prefix_pages[i] = tuple(page.name() for page in raw_cow)
                batch._slot_cow_prefix_pages[i] = batch._valid_slot_cow_pages(i) or None
        return batch

    def _batch_cap(self, reserved: int, verify_width: int) -> int:
        from mtplx.batching.admission import qwen4_batch_rows

        if reserved:
            # The longest row and widest verifier can belong to different slots.
            needed = min(reserved, self.max_offset + verify_width)
            return max(self.max_offset, qwen4_batch_rows(needed, reserved))
        cap = self._aligned_cap(max(self.max_offset + 1, self.ratio), 0, self.step)
        return ((cap + self.ratio - 1) // self.ratio) * self.ratio

    def extract_slot(self, slot_idx: int) -> QSACache:
        """Extract slot ``slot_idx`` back into a standalone single-sequence ``QSACache``."""

        idx = int(slot_idx)
        if not (0 <= idx < self.batch_size):
            raise IndexError(f"slot_idx {idx} out of range [0, {self.batch_size})")
        out = QSACache(compress_ratio=self.ratio)
        if self._vision_rows is not None:
            out._mtplx_vision_rope = self._vision_rows[idx]
        off = self.offsets[idx]
        nb = min(self.pooled_lens[idx], off // self.ratio)
        if self.batch_size == 1 and off > 0:
            out.kv.keys, out.kv.values, out.kv.offset = self.keys, self.values, off
            out.raw_keys = self.raw_keys
            out.pooled, out.pooled_len = (self.pooled, nb) if nb > 0 else (None, 0)
            out.indexer_budget = self.indexer_budget
            out._cow_prefix_pages = self._valid_slot_cow_pages(idx) or None
            return out
        # Even contiguous slices may keep the complete cohort alive.
        row = mx.array([idx], dtype=mx.int32)
        if self.keys is not None and off > 0:
            out.kv.keys = mx.take(self.keys[:, :, :off], row, axis=0)
            out.kv.values = mx.take(self.values[:, :, :off], row, axis=0)
            out.kv.offset = off
        if self.raw_keys is not None and off > 0:
            out.raw_keys = mx.take(self.raw_keys[:, :off, :], row, axis=0)
        if self.pooled is not None and nb > 0:
            out.pooled = mx.take(self.pooled[:, :nb, :], row, axis=0)
            out.pooled_len = nb
            out.pooled_f32_t = None
        out.indexer_budget = self.indexer_budget
        cow_pages = self._valid_slot_cow_pages(idx)
        if cow_pages:
            out._cow_prefix_pages = cow_pages
        return out

    def drop_slots(
        self, keep_indices: Sequence[int], *, reserved: int = 0, verify_width: int = 1,
    ) -> "BatchedQSACache":
        """Compact this cache to retain only ``keep_indices``."""

        keep = [int(i) for i in keep_indices]
        if not keep:
            raise ValueError("keep_indices must be non-empty")
        out = BatchedQSACache(len(keep), compress_ratio=self.ratio)
        if self._vision_rows is not None:
            out._bind_vision_rows([self._vision_rows[i] for i in keep])
        out.offsets = [self.offsets[i] for i in keep]
        out.pooled_lens = [self.pooled_lens[i] for i in keep]
        out.indexer_budget = self.indexer_budget
        idx_arr = mx.array(keep, dtype=mx.int32)
        # Release padding owned by a departing long row before the scheduler
        # credits its reservation back to a waiting request.
        from mtplx.batching.admission import qwen4_capacity_rows

        cap = (out._batch_cap(reserved, verify_width) if reserved
               else qwen4_capacity_rows(out.max_offset + 1))
        if self.keys is not None:
            out.keys = mx.take(self.keys[:, :, :cap], idx_arr, axis=0)
            out.values = mx.take(self.values[:, :, :cap], idx_arr, axis=0)
        if self.raw_keys is not None:
            out.raw_keys = mx.take(self.raw_keys[:, :cap], idx_arr, axis=0)
        if self.pooled is not None:
            out.pooled = mx.take(self.pooled[:, :cap // self.ratio], idx_arr, axis=0)
        for new_i, old_i in enumerate(keep):
            cow_pages = self._valid_slot_cow_pages(old_i)
            if cow_pages:
                out._slot_cow_prefix_pages[new_i] = cow_pages
        return out

    def append_single_caches(
        self,
        new_caches: Sequence[QSACache],
        *,
        paged: Optional[bool] = None,
        **limits: int,
    ) -> "BatchedQSACache":
        """Join newly prefilled single-sequence ``QSACache`` slots into this batched cache."""

        if not new_caches:
            return self
        if paged is True or (paged is None and _should_use_paged_qsa(new_caches, existing=self)):
            return PagedBatchedQSACache.from_single_caches(new_caches, existing=self, **limits)
        return BatchedQSACache.from_single_caches(new_caches, existing=self, **limits)

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (self.keys, self.values, self.raw_keys, self.pooled):
            if buf is not None:
                total += buf.nbytes
        return total


_HELD_SINCE = itertools.count()
_PAGE_NAMES = itertools.count()


class _HeldKV(QSAKVCache):
    """The length of a held chat. Asking for its keys or values brings the rows home."""

    def __init__(self, chat: "HeldQSACache", rows: int):
        super().__init__()
        del self.keys, self.values
        self.offset, self._chat = int(rows), weakref.ref(chat)

    def __getattr__(self, name: str) -> Any:
        chat = self.__dict__["_chat"]() if name in ("keys", "values") and "_chat" in self.__dict__ else None
        if chat is None:
            raise AttributeError(name)
        chat.bring_home()
        return self.__dict__[name]


class HeldQSACache(QSACache):
    """One layer of a chat that left its group, with its rows still in the group's page pool.

    Leaving copies nothing and nobody waits: the pool writes around the pages held here. The first
    reader of the rows (the chat's next turn, the SSD store) gets them copied out, and from then on
    this is an ordinary ``QSACache``. Joining the same pool again hands the pages back uncopied, and
    dropping the chat frees them.
    """

    def __init__(self, pool: "PagedBatchedQSACache", slot_idx: int):
        super().__init__(compress_ratio=pool.ratio)
        rows = int(pool.offsets[slot_idx])
        self.pooled_len = min(int(pool.pooled_lens[slot_idx]), rows // self.ratio)
        self._hold(pool, pool._slot_pages[slot_idx][: -(-rows // pool.page_size)], rows)

    def _hold(self, pool: "PagedBatchedQSACache", pids: Sequence[int], rows: int) -> None:
        del self.raw_keys, self.pooled
        self.kv, self._pids, self._pool = _HeldKV(self, rows), tuple(pids), pool
        for pid in self._pids:
            pool._page_refcounts[pid] += 1
        self._since = next(_HELD_SINCE)
        pool._held.add(self)

    def name_pages(self) -> None:
        """Whoever goes on from this chat finds its whole pages again by their names, and shares them when it joins.

        Five agents that began with the same 11,822 tokens each brought a copy of them into the pool, 1.3 GB too
        many on the 35B (26 December 2026). A named page is never written again, only copied.
        """

        pool, names = self._pool, []
        for pid in self._pids[: min(int(self.kv.offset) // pool.page_size, self.pooled_len // pool.bpp)]:
            key = pool._pid_to_shared_key.get(pid)
            if key is None:
                key = "page", next(_PAGE_NAMES)
                pool._page_immutable[pid] = True
                pool._shared_key_to_pid[key], pool._pid_to_shared_key[pid] = pid, key
                pool._shared_key_to_page[key] = PagedQSAPage(key=key, page_size=pool.page_size, valid_tokens=pool.page_size)
            names.append(pool._shared_key_to_page[key])
        self._cow_prefix_pages = tuple(names) or None

    def lend_to(self, other: QSACache) -> None:
        """``other`` starts from this chat, in the same pages. Its first write copies them, once and with
        room for its whole prompt; this one stays as it is."""

        other.__class__ = HeldQSACache
        other._hold(self._pool, self._pids, int(self.kv.offset))
        other.pooled_len, other.indexer_budget = self.pooled_len, self.indexer_budget
        other._cow_prefix_pages = self._cow_prefix_pages  # so it shares them again when it joins
        other._came_back = True

    def lend(self) -> "HeldQSACache":
        """A second hold on the same rows, for a reader that must not see what becomes of this one."""

        self.lend_to(other := QSACache(compress_ratio=self.ratio))
        return other

    def __getattr__(self, name: str) -> Any:
        if name not in ("raw_keys", "pooled") or "_pool" not in self.__dict__:
            raise AttributeError(name)
        self.bring_home()
        return self.__dict__[name]

    def __del__(self) -> None:
        if (pool := self.__dict__.get("_pool")) is not None:
            pool._given_back.append(self._pids)

    def _let_go(self) -> tuple[int, ...]:
        """From here on an ordinary, empty cache. The caller owns the pages."""

        pids = self._pids
        self._pool._held.discard(self)
        del self._pool, self._pids, self.kv._chat
        self.__class__, self.kv.__class__ = QSACache, QSAKVCache
        self.kv.keys = self.kv.values = self.raw_keys = self.pooled = None
        return pids

    def copy_out(self, *, room: bool = False) -> QSACache:
        """The rows in a cache of their own, not computed yet. The pages stay with this one."""

        out = QSACache(compress_ratio=self.ratio)
        self._pool._copy_rows_out(out, self._pids, int(self.kv.offset), self.pooled_len, room=room)
        return out

    def state_for_writing(self) -> tuple:
        """This layer's state in arrays of its own. The pages stay with this one."""

        mx.eval(qwen4_cache_arrays(out := self.copy_out()))
        return out.state

    def bring_home(self, *, room: bool = True) -> None:
        """Copy the rows out of the pool, which gets its pages back."""

        bring_chats_home([self], room=room)

    def hand_over(self) -> list[int]:
        """The pages themselves, for the group that owns this pool."""

        return list(self._let_go())

    def __reduce_ex__(self, protocol: Any) -> Any:
        self.bring_home()  # two copies may not both give the pages back
        return self.__reduce_ex__(protocol)

    def trim(self, n: int) -> int:
        n = self.kv.trim(n)
        self.pooled_len = min(self.pooled_len, int(self.kv.offset) // self.ratio)
        if self._cow_prefix_pages:
            self._cow_prefix_pages = self._cow_prefix_pages[: self.kv.offset // self._cow_prefix_pages[0].page_size] or None
        pages = max(1, -(-int(self.kv.offset) // self._pool.page_size))
        if behind := self._pids[pages:]:
            self._pids = self._pids[:pages]
            self._pool._given_back.append(behind)
        return n

    @property
    def nbytes(self) -> int:
        return self._pool.nbytes * len(self._pids) // max(1, self._pool.pool_cap)


def bring_chats_home(*caches: Optional[Sequence[Any]], room: bool = True) -> None:
    """Give every layer of ``caches`` that still lives in a group's page pool rows of its own, all in one go.

    That is one wait for the GPU, and it has to be one: a read that is still pending would make the group's
    next write copy the whole pool.
    """

    held = [layer for cache in caches for layer in cache or () if isinstance(layer, HeldQSACache)]
    if not held:
        return
    longest = _longest_states(held)
    homes = {layer: layer.copy_out(room=room) for layer in dict.fromkeys(longest.values())}
    mx.eval([a for home in homes.values() for a in qwen4_cache_arrays(home)])
    views: list[mx.array] = []
    for layer in held:
        home = homes[longest[layer]]
        rows = (home.kv.keys, home.kv.values, home.raw_keys, home.pooled)
        if longest[layer] is not layer:
            rows = tuple(None if leaf is None else leaf[...] for leaf in rows)
            views += [leaf for leaf in rows if leaf is not None]
        layer._pool._given_back.append(layer._let_go())
        layer.kv.keys, layer.kv.values, layer.raw_keys, layer.pooled = rows
    if views:
        mx.eval(views)  # they take no memory, and whoever reads them may be on another thread


def _longest_states(held: Iterable[HeldQSACache]) -> dict[HeldQSACache, HeldQSACache]:
    """Whose rows each of ``held`` can read. The saved states of one chat hold the same first pages, so the
    longest of them has the rows of all."""

    longest: dict[HeldQSACache, HeldQSACache] = {}
    for state in sorted(held, key=lambda state: -int(state.kv.offset)):
        longest[state] = next(
            (c for c in longest.values() if c._pool is state._pool and c._pids[: len(state._pids)] == state._pids), state)
    return longest


@dataclass(frozen=True)
class PagedQSAPage:
    """Immutable physical COW prefix page for one QSA layer (default 256 tokens).

    A group that has the rows keeps only the page's name, and so do the chats that leave it. They share the page
    by that name in the next pool too, and have its rows themselves.
    """

    key: tuple[Any, ...]
    page_size: int
    valid_tokens: int
    keys: Optional[mx.array] = None  # [H_kv, page_size, D]
    values: Optional[mx.array] = None  # [H_kv, page_size, D]
    raw_keys: Optional[mx.array] = None  # [page_size, D_idx]
    pooled: Optional[mx.array] = None  # [page_size // ratio, D_idx]
    handed_over: bool = False  # it came in the copy a first agent leaves for the others

    @property
    def rows(self) -> tuple[Optional[mx.array], ...]:
        return self.keys, self.values, self.raw_keys, self.pooled

    @property
    def nbytes(self) -> int:
        return sum(int(leaf.nbytes) for leaf in self.rows if leaf is not None)

    def name(self) -> "PagedQSAPage":
        if self.keys is None:
            return self
        return PagedQSAPage(self.key, self.page_size, self.valid_tokens, handed_over=self.handed_over)


def pack_qsa_cow_pages(
    cache: QSACache,
    *,
    checkpoint_id: int,
    prefix_tokens: int,
    page_size: int = 256,
) -> tuple[PagedQSAPage, ...]:
    """Snapshot aligned immutable COW prefix pages from a single-slot ``QSACache``.

    Copies full pages ``[0 .. prefix_tokens // page_size)`` into independent
    tensors so subsequent leader mutations cannot alias published pages.
    """

    pg = int(page_size)
    ratio = max(1, int(cache.ratio))
    if pg <= 0 or (pg % ratio) != 0:
        raise ValueError(f"QSA page_size {pg} must be a positive multiple of ratio {ratio}")
    usable = min(int(prefix_tokens), int(cache.offset))
    full_pages = usable // pg
    if full_pages <= 0:
        return ()
    if cache.kv.keys is None or cache.kv.values is None or cache.raw_keys is None or cache.pooled is None:
        return ()
    bpp = pg // ratio
    if int(cache.pooled_len) < full_pages * bpp:
        return ()
    out: list[PagedQSAPage] = []
    cid = int(checkpoint_id)
    for pidx in range(full_pages):
        t0 = pidx * pg
        t1 = t0 + pg
        b0 = pidx * bpp
        b1 = b0 + bpp
        out.append(
            PagedQSAPage(
                key=(cid, pidx),
                page_size=pg,
                valid_tokens=pg,
                keys=mx.array(cache.kv.keys[0, :, t0:t1, :]),
                values=mx.array(cache.kv.values[0, :, t0:t1, :]),
                raw_keys=mx.array(cache.raw_keys[0, t0:t1, :]),
                pooled=mx.array(cache.pooled[0, b0:b1, :]),
                handed_over=True,
            )
        )
    return tuple(out)


def name_rows(cache: Sequence[Any], known: Sequence[Any] = (), *, page_size: int = 256) -> list[tuple[PagedQSAPage, ...]]:
    """Name the whole pages of a chat that has rows of its own, and return all names, layer by layer.

    A group's pool takes a page it knows by name once, whoever brings it. So the names stay with the saved chat
    (``HistoryRows.names``), and an agent that goes on from it takes them along as ``known``. Five agents that began
    with the same 11,822 tokens, each from the chat its neighbour had just saved, brought them five times.
    """

    fresh: list[PagedQSAPage] = []
    told = []
    for at, layer in enumerate(cache):
        names = tuple(known[at]) if at < len(known) else ()
        if type(layer) is QSACache and layer.kv_i8 is None and not layer._cow_parked_tail_only:
            names = layer._cow_prefix_pages or names
            whole = min(int(layer.offset) // page_size, int(layer.pooled_len) * int(layer.ratio) // page_size)
            while len(fresh) < whole:
                fresh.append(PagedQSAPage(key=("rows", next(_PAGE_NAMES)), page_size=page_size, valid_tokens=page_size))
            names = (*names, *fresh[len(names) : whole])
            layer._cow_prefix_pages = names[:whole] or None
        # Who goes on from this chat gets its rows, and no copy that a first agent left.
        told.append(tuple(
            PagedQSAPage(page.key, page.page_size, page.valid_tokens) if page.handed_over else page for page in names
        ))
    return told


def attach_qsa_cow_pages(
    cache: QSACache,
    pages: Sequence[PagedQSAPage],
    *,
    prefix_tokens: int,
) -> int:
    """Attach immutable COW prefix pages onto a single-slot ``QSACache`` for suffix prefill.

    Populates the single-slot buffers up to ``aligned_tokens = min(prefix_tokens,
    full_pages * page_size)`` and records ``cache._cow_prefix_pages`` so merging
    into a ``B >= 2`` cohort deduplicates shared prefix pages into one physical
    copy inside ``PagedBatchedQSACache``. Solo ``B = 1`` continues running the
    untouched contiguous single-sequence path.
    """

    if not pages or int(prefix_tokens) <= 0:
        return 0
    pg = int(pages[0].page_size)
    ratio = max(1, int(cache.ratio))
    if pg <= 0 or (pg % ratio) != 0:
        return 0
    max_pages = int(prefix_tokens) // pg
    usable: list[PagedQSAPage] = []
    for p in pages[:max_pages]:
        if p.page_size != pg or p.valid_tokens != pg:
            break
        usable.append(p)
    if not usable:
        return 0
    aligned_tokens = len(usable) * pg
    bpp = pg // ratio
    keys_cat = mx.concatenate([p.keys for p in usable], axis=1)[None]
    vals_cat = mx.concatenate([p.values for p in usable], axis=1)[None]
    raw_cat = mx.concatenate([p.raw_keys for p in usable], axis=0)[None]
    pooled_cat = mx.concatenate([p.pooled for p in usable], axis=0)[None]
    cache.state = (keys_cat, vals_cat, raw_cat, pooled_cat)
    cache.pooled_len = len(usable) * bpp
    cache._cow_prefix_pages = tuple(usable)
    return aligned_tokens


def _page_runs(pids: Sequence[int]) -> list[tuple[int, int, int]]:
    """``(first position, first page, pages)`` of every stretch of neighbouring pages.

    A context's pages mostly sit side by side, so a stretch moves as one copy.
    Page by page, an 80K-token context is 13,000 copies.
    """

    runs: list[tuple[int, int, int]] = []
    for at, pid in enumerate(pids):
        if runs and pid == runs[-1][1] + runs[-1][2]:
            first, start, n = runs[-1]
            runs[-1] = (first, start, n + 1)
        else:
            runs.append((at, pid, 1))
    return runs


def _pages_to_rows(pool: mx.array, pids: Sequence[int]) -> mx.array:
    """The rows ``[..., T, D]`` that ``pids`` of a pool ``[P, ..., per_page, D]`` hold, copied out of it."""

    lead, (per_page, width) = pool.shape[1:-2], pool.shape[-2:]
    parts = [mx.moveaxis(pool[pid : pid + n], 0, -3) for _, pid, n in _page_runs(pids)]
    rows = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-3)
    return mx.contiguous(rows).reshape(*lead, len(pids) * per_page, width)


def _rows_into_pages(pool: mx.array, pids: Sequence[int], rows: mx.array) -> None:
    """Write rows ``[..., T, D]`` into ``pids`` of a pool ``[P, ..., per_page, D]``."""

    lead, (per_page, width) = pool.shape[1:-2], pool.shape[-2:]
    total = int(rows.shape[-2])
    for at, pid, n in _page_runs(pids[: (total + per_page - 1) // per_page]):
        start = at * per_page
        full = min(n, (total - start) // per_page)
        if full > 0:
            whole = rows[..., start : start + full * per_page, :].reshape(*lead, full, per_page, width)
            pool[pid : pid + full] = mx.moveaxis(whole, -3, 0)
        if full < n:
            pool[pid + full, ..., : total - start - full * per_page, :] = rows[..., start + full * per_page :, :]


def _bucket_pool_cap(needed: int, *, min_bucket: int = 64) -> int:
    """Round paged pool capacity up in bounded 64-page steps (matching admission pricing)."""
    from mtplx.batching.admission import qwen4_paged_pool_cap

    return qwen4_paged_pool_cap(needed, min_bucket=min_bucket)


def _stable_pool_cap(needed: int, *, native_bucketed: bool = False) -> int:
    """Stable bucketed pool cap avoiding exact->bucket double-copies on build/join.

    Uses 64-page steps matching ``qwen4_paged_pool_cap`` once ``needed > 32`` or
    ``native_bucketed`` is set, and small power-of-2 buckets (8, 16, 32) for tiny
    short-context cohorts so paged pools still stay smaller than dense slabs.
    """
    n = max(1, int(needed))
    if native_bucketed or n > 32:
        return _bucket_pool_cap(n)
    cap = 8
    while cap < n:
        cap <<= 1
    return cap


# A pool gets at most this many pages early (3.6 GB on the 35B, four agents with 35,000 tokens), and
# only as many as nobody has set aside for something else.
_POOL_AHEAD_PAGES = 512


def _bucket_max_pages(needed: int, *, min_bucket: int = 64) -> int:
    """Width of a group's page table: 64 pages (16K tokens), then 128, 256 and so on.

    Every width is another compiled round. Scoring 64 pages of blocks costs a
    short group nothing it could notice."""
    n = max(1, int(needed))
    cap = max(1, int(min_bucket))
    while cap < n:
        cap <<= 1
    return cap


class PagedBatchedQSACache(BatchedQSACache):
    """Page-table-indexed COW batched QSA cache (``B = 1..64``).

    Stores physical KV and indexer pages in shared pools:
      - ``k_pages, v_pages``: ``[POOL_CAP, H_kv, P, D]``
      - ``raw_pages``: ``[POOL_CAP, P, D_idx]``
      - ``pooled_pages``: ``[POOL_CAP, P // ratio, D_idx]``
      - ``page_table``: ``[B, MAX_PAGES]`` int32 mapping logical -> physical pages

    Immutable shared COW prefix pages (keyed by ``(checkpoint_id, page_idx)``)
    exist ONCE in physical memory across all concurrent slots sharing that prefix.
    Any write or rollback into a shared page copies only that single page to a
    private mutable physical page (copy-on-write), keeping all other slots and
    immutable shared pages completely isolated.
    """

    step = 256
    is_batched_qsa = True
    is_paged = True

    def __init__(self, batch_size: int, compress_ratio: int = 4, page_size: int = 256):
        super().__init__(batch_size, compress_ratio=compress_ratio)
        pg = int(page_size)
        if pg <= 0 or (pg % self.ratio) != 0:
            raise ValueError(f"PagedBatchedQSACache page_size {pg} must be a multiple of ratio {self.ratio}")
        self.page_size = pg
        self.bpp = pg // self.ratio
        self.k_pages: Optional[mx.array] = None
        self.v_pages: Optional[mx.array] = None
        self.raw_pages: Optional[mx.array] = None
        self.pooled_pages: Optional[mx.array] = None
        self._pool_cap: int = 0
        self._pool_used: int = 0
        self._free_pages: list[int] = []
        self._page_refcounts: list[int] = []
        self._page_immutable: list[bool] = []
        self._shared_key_to_pid: dict[tuple[int, int], int] = {}
        self._pid_to_shared_key: dict[int, tuple[int, int]] = {}
        self._shared_key_to_page: dict[tuple[int, int], PagedQSAPage] = {}
        self._slot_pages: list[list[int]] = [[] for _ in range(self.batch_size)]
        self._page_table_cache: Optional[mx.array] = None
        self._page_table_bucket_cache: dict[tuple[int, int, tuple[int, ...]], mx.array] = {}
        self._scratch_pids: list[int] = []
        self._native_bucketed: bool = False
        self._awaited: int = 0  # free pages that prompts now being read take when they join
        self._held: weakref.WeakSet[HeldQSACache] = weakref.WeakSet()  # chats that left and still have rows here
        self._given_back: deque[tuple[int, ...]] = deque()  # their pages, once they are done with them

    @property
    def pool_cap(self) -> int:
        return int(self._pool_cap)

    def _take_over_held(self, old: "PagedBatchedQSACache") -> None:
        """This group now owns the pool, so the chats that left ``old`` read their rows here."""

        self._held, self._given_back = old._held, old._given_back
        for chat in list(self._held):
            chat._pool = self
        self._take_back_pages()

    def _take_back_pages(self) -> None:
        # A chat can be dropped on any thread; only the group's own thread touches the page counts.
        while self._given_back:
            for pid in self._given_back.popleft():
                self._release_page_ref(pid)

    @property
    def free_pages(self) -> int:
        return len(self._free_pages) + self._pool_cap - self._pool_used

    def has_pages(self, rows: Sequence[int], joining: Sequence[int] = ()) -> bool:
        """Whether every stream here can have so many ``rows``, and those ``joining`` theirs, in the pages there are."""

        self._take_back_pages()
        pages = lambda n: -(-int(n) // self.page_size)  # noqa: E731
        more = sum(map(pages, joining)) + bool(joining)  # one for the empty lanes of a wider group
        for wanted, offset, own in zip(rows, self.offsets, self._slot_pages):
            more += max(0, pages(wanted) - len(own))
            # A page that somebody else has as well is copied before the next row goes into it.
            more += any(self._page_immutable[pid] or self._page_refcounts[pid] > 1 for pid in own[offset // self.page_size :])
        return more <= self.free_pages

    def writes_on(self, chat: HeldQSACache, paused: Sequence[Any] = ()) -> bool:
        """Whether a stream here, or one that is ``paused``, has the rows of ``chat`` as well: then they stay, whatever
        becomes of ``chat``. Any thread may ask."""

        pids, full = chat.__dict__.get("_pids", ()), int(chat.kv.offset) // self.page_size
        if not 0 < full <= len(pids):
            return False
        streams = (*self._slot_pages, *(p.__dict__.get("_pids", ()) for p in paused if isinstance(p, HeldQSACache)))
        return any(len(pages) >= full and pages[full - 1] == pids[full - 1] for pages in streams)

    def keep_prompt(self, slot_idx: int, saved: Sequence[Optional[mx.array]], rows: int) -> Optional[HeldQSACache]:
        """The saved prompt of a stream that writes here, on the stream's own pages: its first ``rows`` rows, of which
        ``saved`` is a second copy. The stream writes on in the last of those pages, so the saved prompt gets that one
        as a copy. None when no page is free for it."""

        full, rest = divmod(int(rows), self.page_size)
        self._take_back_pages()
        if self.offsets[slot_idx] < rows or (rest and not self.free_pages):
            return None
        chat = self.extract_slot(slot_idx, parked=True)
        chat.trim(int(chat.kv.offset) - int(rows))
        chat.pooled_len = min(chat.pooled_len, 0 if saved[3] is None else int(saved[3].shape[1]))
        if rest:
            last, stream = self._alloc_page(), chat._pids[-1]
            for name, leaf in zip(("k_pages", "v_pages", "raw_pages", "pooled_pages"), saved):
                if (pool := getattr(self, name)) is not None and leaf is not None:
                    tail = leaf[0, ..., full * int(pool.shape[-2]) :, :]
                    if tail.shape[-2]:
                        _rows_into_pages(pool, [last], tail)
            chat._pids = (*chat._pids[:-1], last)
            self._release_page_ref(stream)
        return chat

    def _in_the_way(self, pages: int, staying: Sequence[Any]) -> list[HeldQSACache]:
        """The chats that left and have to take rows of their own for ``pages`` to be free, the longest gone first.
        None when there is room, or when the pool would grow by fewer pages than they take along."""

        free = self.free_pages
        if free >= pages:
            return []
        step = _bucket_pool_cap(self._pool_used - len(self._free_pages) + pages) - self._pool_cap
        moving, refs = [], Counter()
        chats: dict[HeldQSACache, list[HeldQSACache]] = {}  # the saved states of a chat, under its longest one
        left = (c for c in list(self._held) if not any(c is s for s in staying) and not self.writes_on(c, staying))
        for state, chat in _longest_states(left).items():
            chats.setdefault(chat, []).append(state)
        for chat, states in sorted(chats.items(), key=lambda item: min(state._since for state in item[1])):
            if len(chat._pids) > step:
                continue
            step -= len(chat._pids)
            moving += states
            for state in states:
                refs.update(state._pids)
            free += sum(refs[pid] == self._page_refcounts[pid] for pid in set(chat._pids))
            if free >= pages:
                return moving
        return []

    def _make_room(self, pages: int, joining: Sequence[Any] = ()) -> None:
        """Free ``pages`` where that takes less than a larger pool: chats that left get rows of their own.
        A long one stays where it is, and the caller grows the pool."""

        self._take_back_pages()
        if moving := self._in_the_way(pages, joining):
            bring_chats_home(moving, room=False)
            self._take_back_pages()

    def _saved_pages(self, live: Sequence[Any]) -> int:
        """Pages that only chats that left still have here. ``live`` are paused streams."""

        refs = Counter(pid for c in list(self._held) if not any(c is s for s in live) for pid in c._pids)
        return sum(self._page_refcounts[pid] == n for pid, n in refs.items())

    def _larger_cap(self, needed: int, pages_ahead: int, pages_early: int, live: Sequence[Any] = ()) -> int:
        """Pages of a pool that has to grow to ``needed``: at once what everybody let in will take next to the chats
        that left, but at most ``pages_early`` more than it needs now."""

        return max(needed, min(int(pages_ahead) + self._saved_pages(live), needed + int(pages_early)))

    def widen(self, pages: int, *, pages_ahead: int = 0, pages_early: int = 0) -> bool:
        """Grow now if ``pages`` more would not fit. Whether this pool had to."""

        self._take_back_pages()
        needed = self._pool_used - len(self._free_pages) + pages
        if needed <= self._pool_cap:
            return False
        self._native_bucketed = True
        self._grow_pool(_bucket_pool_cap(self._larger_cap(needed, pages_ahead, pages_early)), exact=True)
        return True

    @classmethod
    def ready_for(cls, rows: QSACache, pages: int, **room: int) -> "PagedBatchedQSACache":
        """A pool with room for ``pages`` that nobody writes in yet, for rows like these."""

        pool = cls(1, compress_ratio=int(rows.ratio))
        pool.retire()
        pool.widen(pages, **room)
        pool._ensure_buffer_shapes(
            k_sample=rows.kv.keys, v_sample=rows.kv.values, raw_sample=rows.raw_keys, pooled_sample=rows.pooled
        )
        mx.eval(qwen4_cache_arrays(pool))
        return pool

    def room_price(self, pages: int, live: Sequence[Any]) -> tuple[int, bool]:
        """What it takes for the streams here to have ``pages`` while chats that left live here too: how many pages,
        and whether the pool grows, which has its old ones a second time meanwhile. ``live`` are paused streams."""

        self._take_back_pages()
        saved = self._saved_pages(live)
        more = pages + saved - (self._pool_used - len(self._free_pages))
        if more <= self.free_pages:
            return 0, False
        if moving := self._in_the_way(more, live):
            return sum(len(c._pids) for c in set(_longest_states(moving).values())), False
        return _bucket_pool_cap(pages + saved) - self._pool_cap, True

    def retire(self) -> None:
        """Nobody writes here any more. The pool stays the home of the chats that left it, and the next group
        that one of them joins gets it back."""

        self._take_back_pages()
        for pids in self._slot_pages:
            for pid in pids:
                self._release_page_ref(pid)
        self.batch_size, self.offsets, self.pooled_lens, self._slot_pages, self._vision_rows = 0, [], [], [], None

    def shrink(self, *, tight: bool = False) -> int:
        """Move the pages in use to a smaller pool, in place, and return the bytes that frees."""

        if self.spare_pages(tight=tight) <= 0:
            return 0
        before, made = self.nbytes, self._compact_slots(range(self.batch_size), tight=tight)
        mx.eval(qwen4_cache_arrays(made))
        self.__dict__.update(made.__dict__)
        self._take_over_held(made)
        return before - self.nbytes

    @property
    def slot_offsets(self) -> list[int]:
        return self.offsets

    @property
    def slot_num_pages(self) -> list[int]:
        return [len(p) for p in self._slot_pages]

    @property
    def page_table(self) -> mx.array:
        return self.page_table_array()

    def _invalidate_page_table(self) -> None:
        self._page_table_cache = None
        self._page_table_bucket_cache.clear()

    def page_table_array(
        self,
        *,
        min_pages: int = 0,
        pad_batch: Optional[int] = None,
        pad_pids: Optional[Sequence[int]] = None,
    ) -> mx.array:
        if min_pages <= 0 and pad_batch is None and pad_pids is None:
            if self._page_table_cache is not None:
                return self._page_table_cache
            max_pages = max((len(p) for p in self._slot_pages), default=0)
            max_pages = max(1, max_pages)
            rows: list[list[int]] = []
            for b in range(self.batch_size):
                p_list = self._slot_pages[b]
                pad_pid = p_list[-1] if p_list else 0
                if len(p_list) < max_pages:
                    rows.append(list(p_list) + [pad_pid] * (max_pages - len(p_list)))
                else:
                    rows.append(list(p_list))
            self._page_table_cache = mx.array(rows, dtype=mx.int32)
            return self._page_table_cache
        raw_max = max((len(p) for p in self._slot_pages), default=0)
        max_pages = max(1, raw_max, int(min_pages))
        target_b = max(self.batch_size, int(pad_batch)) if pad_batch is not None else self.batch_size
        pad_tuple = tuple(int(p) for p in (pad_pids or ()))
        ckey = (max_pages, target_b, pad_tuple)
        cached = self._page_table_bucket_cache.get(ckey)
        if cached is not None:
            return cached
        rows = []
        for b in range(self.batch_size):
            p_list = self._slot_pages[b]
            pad_pid = p_list[-1] if p_list else 0
            if len(p_list) < max_pages:
                rows.append(list(p_list) + [pad_pid] * (max_pages - len(p_list)))
            else:
                rows.append(list(p_list))
        for k in range(target_b - self.batch_size):
            if k < len(pad_tuple):
                spid = pad_tuple[k]
            elif self._scratch_pids:
                spid = self._scratch_pids[min(k // self.bpp, len(self._scratch_pids) - 1)]
            else:
                spid = 0
            rows.append([spid] * max_pages)
        arr = mx.array(rows, dtype=mx.int32)
        self._page_table_bucket_cache[ckey] = arr
        return arr

    def ensure_tail_pages_writable(
        self,
        width: int = 1,
        *,
        bucket_pool: bool = True,
        pad_batch: Optional[int] = None,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Host pre-step for native replay: allocate or COW-copy shared/page-crossing tail pages.

        Returns ``write_pid_0`` (``[B]`` int32) when ``width == 1``, or
        ``(write_pid_0, write_pid_1)`` when ``width > 1``. When ``bucket_pool`` is
        True, the first write brings the pool to a usual size, and one that has too few
        pages grows to the next: a step is built for each size. One trimmed for lack of
        memory stays as it is until it needs a page: grown again at once, it would be
        trimmed again before every round.
        """
        w = max(1, int(width))
        pg = self.page_size
        if w > pg:
            raise ValueError(f"ensure_tail_pages_writable width {w} exceeds page_size {pg}")
        self._take_back_pages()
        target_b = max(self.batch_size, int(pad_batch)) if pad_batch is not None else self.batch_size
        n_pad = target_b - self.batch_size
        needed_scratch = (n_pad + self.bpp - 1) // self.bpp if n_pad > 0 else 0

        # Pre-count exact new pages (missing tails + COW copies + scratch pages)
        # so any pool growth jumps directly to the next geometric bucket in 1 step.
        new_pages = max(0, needed_scratch - len(self._scratch_pids))
        for b in range(self.batch_size):
            t0 = int(self.offsets[b])
            lp0 = t0 // pg
            lp1 = (t0 + w - 1) // pg
            slot_list = self._slot_pages[b]
            n_have = len(slot_list)
            if lp1 >= n_have:
                new_pages += (lp1 + 1) - n_have
            if lp0 < n_have:
                pid0 = slot_list[lp0]
                if self._page_immutable[pid0] or self._page_refcounts[pid0] > 1:
                    new_pages += 1
            if lp1 != lp0 and lp1 < n_have:
                pid1 = slot_list[lp1]
                if self._page_immutable[pid1] or self._page_refcounts[pid1] > 1:
                    new_pages += 1

        if new_pages > len(self._free_pages) + self._pool_cap - self._pool_used:
            self._make_room(new_pages)
        extra_beyond_free = max(0, new_pages - len(self._free_pages))
        needed_pool = max(1, self._pool_used + extra_beyond_free)
        if bucket_pool:
            first_write, self._native_bucketed = not self._native_bucketed, True
            grow = first_write or needed_pool > self._pool_cap
            target_cap = _bucket_pool_cap(max(self._pool_cap, needed_pool)) if grow else self._pool_cap
        else:
            target_cap = max(self._pool_cap, needed_pool)
        if target_cap > self._pool_cap:
            self._grow_pool(target_cap, exact=True)

        w0: list[int] = []
        w1: list[int] = []
        for b in range(self.batch_size):
            t0 = int(self.offsets[b])
            lp0 = t0 // pg
            lp1 = (t0 + w - 1) // pg
            p0 = self._ensure_writable_page(b, lp0)
            p1 = self._ensure_writable_page(b, lp1) if lp1 != lp0 else p0
            w0.append(p0)
            w1.append(p1)

        while len(self._scratch_pids) < needed_scratch:
            self._scratch_pids.append(self._alloc_page(immutable=False))
        for k in range(n_pad):
            spid = self._scratch_pids[k // self.bpp]
            w0.append(spid)
            w1.append(spid)

        p0_arr = mx.array(w0, dtype=mx.int32)
        if w <= 1:
            return p0_arr
        return p0_arr, mx.array(w1, dtype=mx.int32)

    def replay_page_table(
        self,
        *,
        bucket_pages: bool = True,
        pad_batch: Optional[int] = None,
    ) -> mx.array:
        """Bucketed ``[B_bucket, MAX_PAGES]`` int32 page table for pinned native replay."""
        raw_max = max((len(p) for p in self._slot_pages), default=0)
        min_p = _bucket_max_pages(max(1, raw_max)) if bucket_pages else max(1, raw_max)
        target_b = max(self.batch_size, int(pad_batch)) if pad_batch is not None else self.batch_size
        n_pad = target_b - self.batch_size
        pad_pids = (
            [self._scratch_pids[min(k // self.bpp, len(self._scratch_pids) - 1)] for k in range(n_pad)]
            if (n_pad > 0 and self._scratch_pids)
            else None
        )
        return self.page_table_array(min_pages=min_p, pad_batch=pad_batch, pad_pids=pad_pids)

    def open_like(self, other: "PagedBatchedQSACache") -> None:
        """Give a pool the arrays that its streams have no rows for yet, shaped like ``other``'s."""

        for name in ("k_pages", "v_pages", "raw_pages", "pooled_pages"):
            if getattr(self, name) is None:
                like = getattr(other, name)
                setattr(self, name, mx.zeros((self._pool_cap, *like.shape[1:]), dtype=like.dtype))

    def repeat_first_page(self, times: int) -> None:
        """Make every slot ``times`` pages longer by naming its first page again: the page table
        and the offsets of a long chat without its memory (``batching/group_rehearsal.py``)."""

        for slot, pages in enumerate(self._slot_pages):
            pages[:0] = pages[:1] * times
            self._page_refcounts[pages[0]] += times
            self.offsets[slot] += times * self.page_size
            self.pooled_lens[slot] = self.offsets[slot] // self.ratio
        self._invalidate_page_table()

    def _grow_pool(self, needed_pages: int, *, exact: bool = False) -> None:
        need = max(1, int(needed_pages))
        if need <= self._pool_cap:
            return
        cur = self._pool_cap
        if exact or cur <= 0:
            new_cap = need
        else:
            extra = min(max(self.batch_size, 4), 16)
            new_cap = min(_bucket_pool_cap(need), max(need, cur + extra))
        larger: dict[str, mx.array] = {}
        for name in ("k_pages", "v_pages", "raw_pages", "pooled_pages"):
            if (old := getattr(self, name)) is not None:
                larger[name] = mx.zeros((new_cap, *old.shape[1:]), dtype=old.dtype)
                if cur > 0:
                    larger[name][:cur] = old
        if cur > 0:
            mx.eval(list(larger.values()))  # the old copy goes before the next layer grows, and stays if this fails
        self.__dict__.update(larger)
        self._pool_cap = new_cap

    def _ensure_buffer_shapes(
        self,
        *,
        k_sample: Optional[mx.array] = None,
        v_sample: Optional[mx.array] = None,
        raw_sample: Optional[mx.array] = None,
        pooled_sample: Optional[mx.array] = None,
    ) -> None:
        cap = max(1, self._pool_cap, self._pool_used)
        if cap > self._pool_cap:
            self._grow_pool(cap)
        if k_sample is not None and self.k_pages is None:
            hkv = int(k_sample.shape[1]) if k_sample.ndim == 4 else int(k_sample.shape[0])
            kd = int(k_sample.shape[-1])
            self.k_pages = mx.zeros((self._pool_cap, hkv, self.page_size, kd), dtype=k_sample.dtype)
        if v_sample is not None and self.v_pages is None:
            hkv = int(v_sample.shape[1]) if v_sample.ndim == 4 else int(v_sample.shape[0])
            vd = int(v_sample.shape[-1])
            self.v_pages = mx.zeros((self._pool_cap, hkv, self.page_size, vd), dtype=v_sample.dtype)
        if raw_sample is not None and self.raw_pages is None:
            d_idx = int(raw_sample.shape[-1])
            self.raw_pages = mx.zeros((self._pool_cap, self.page_size, d_idx), dtype=raw_sample.dtype)
        if pooled_sample is not None and self.pooled_pages is None:
            d_idx = int(pooled_sample.shape[-1])
            self.pooled_pages = mx.zeros((self._pool_cap, self.bpp, d_idx), dtype=pooled_sample.dtype)

    def _alloc_page(
        self,
        *,
        immutable: bool = False,
        shared_key: Optional[tuple[int, int]] = None,
    ) -> int:
        if self._free_pages:
            pid = self._free_pages.pop()
            self._page_refcounts[pid] = 1
            self._page_immutable[pid] = bool(immutable)
        else:
            pid = self._pool_used
            self._pool_used += 1
            if self._pool_used > self._pool_cap:
                self._grow_pool(self._pool_used)
            self._page_refcounts.append(1)
            self._page_immutable.append(bool(immutable))
        if shared_key is not None:
            self._shared_key_to_pid[shared_key] = pid
            self._pid_to_shared_key[pid] = shared_key
        return pid

    def _alloc_private_pages(self, count: int) -> list[int]:
        """``count`` writable pages, in ascending order so a context lands in few runs."""

        self._free_pages.sort(reverse=True)
        return sorted(self._alloc_page(immutable=False) for _ in range(count))

    def _release_page_ref(self, pid: int) -> None:
        if pid < 0 or pid >= len(self._page_refcounts):
            return
        if self._page_refcounts[pid] <= 0:
            return
        self._page_refcounts[pid] -= 1
        if self._page_refcounts[pid] == 0:
            self._page_immutable[pid] = False
            old_key = self._pid_to_shared_key.pop(pid, None)
            if old_key is not None and self._shared_key_to_pid.get(old_key) == pid:
                del self._shared_key_to_pid[old_key]
                self._shared_key_to_page.pop(old_key, None)
            self._free_pages.append(pid)

    def _copy_page_contents(self, src_pid: int, dst_pid: int) -> None:
        if self.k_pages is not None:
            self.k_pages[dst_pid] = self.k_pages[src_pid]
        if self.v_pages is not None:
            self.v_pages[dst_pid] = self.v_pages[src_pid]
        if self.raw_pages is not None:
            self.raw_pages[dst_pid] = self.raw_pages[src_pid]
        if self.pooled_pages is not None:
            self.pooled_pages[dst_pid] = self.pooled_pages[src_pid]

    def _ensure_writable_page(self, b: int, lp: int) -> int:
        slot_list = self._slot_pages[b]
        while len(slot_list) <= lp:
            new_pid = self._alloc_page(immutable=False)
            slot_list.append(new_pid)
            self._invalidate_page_table()
        pid = slot_list[lp]
        if self._page_immutable[pid] or self._page_refcounts[pid] > 1:
            new_pid = self._alloc_page(immutable=False)
            self._copy_page_contents(pid, new_pid)
            self._release_page_ref(pid)
            slot_list[lp] = new_pid
            self._invalidate_page_table()
            return new_pid
        return pid

    def write_raw_batched(self, raw: mx.array) -> None:
        """Write ``raw [B, S, D_idx]`` into per-slot writable pages via COW."""

        b, s, _ = (int(d) for d in raw.shape)
        if b != self.batch_size:
            raise ValueError(f"PagedBatchedQSACache expected B={self.batch_size}, got {b}")
        pg = self.page_size
        for slot in range(b):
            t0 = self.offsets[slot]
            t1 = t0 + s - 1
            for lp in range(t0 // pg, t1 // pg + 1):
                self._ensure_writable_page(slot, lp)
        self._ensure_buffer_shapes(raw_sample=raw)
        pt = self.page_table_array()
        pos = mx.array(self.offsets, dtype=mx.int32)[:, None] + mx.arange(s, dtype=mx.int32)[None, :]
        lp_arr = pos // pg
        ip_arr = pos - lp_arr * pg
        b_idx = mx.arange(b, dtype=mx.int32)[:, None]
        pids = pt[b_idx, lp_arr]
        self.raw_pages[pids, ip_arr, :] = raw

    def read_raw_blocks_batched(self, blk_ids: mx.array) -> mx.array:
        """Gather ``[B, max_delta, ratio, D_idx]`` raw indexer keys from physical pages."""

        b = int(blk_ids.shape[0])
        ratio = self.ratio
        pg = self.page_size
        tok_ids = blk_ids[:, :, None] * ratio + mx.arange(ratio, dtype=mx.int32)[None, None, :]
        lp_arr = tok_ids // pg
        ip_arr = tok_ids - lp_arr * pg
        pt = self.page_table_array()
        b_idx = mx.arange(b, dtype=mx.int32)[:, None, None]
        pids = pt[b_idx, lp_arr]
        return self.raw_pages[pids, ip_arr, :]

    def write_pooled_blocks_batched(
        self,
        blk_ids_rows: list[list[int]],
        blk_valid_rows: list[list[bool]],
        rotated: mx.array,
    ) -> None:
        """Scatter only valid newly pooled blocks into per-slot writable pages."""

        src_b: list[int] = []
        src_d: list[int] = []
        dst_pid: list[int] = []
        dst_bp: list[int] = []
        bpp = self.bpp
        for b, (row_ids, row_ok) in enumerate(zip(blk_ids_rows, blk_valid_rows)):
            for d, (blk, ok) in enumerate(zip(row_ids, row_ok)):
                if not ok:
                    continue
                lp = int(blk) // bpp
                bp = int(blk) - lp * bpp
                pid = self._ensure_writable_page(b, lp)
                src_b.append(b)
                src_d.append(d)
                dst_pid.append(pid)
                dst_bp.append(bp)
        self._ensure_buffer_shapes(pooled_sample=rotated)
        if not src_b:
            return
        self.pooled_pages[
            mx.array(dst_pid, dtype=mx.int32),
            mx.array(dst_bp, dtype=mx.int32),
            :,
        ] = rotated[
            mx.array(src_b, dtype=mx.int32),
            mx.array(src_d, dtype=mx.int32),
            :,
        ]

    def update_kv_batched(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Write ``k, v [B, H_kv, S, D]`` into per-slot writable pages and advance offsets."""

        b, hkv, s, _ = (int(d) for d in k.shape)
        if b != self.batch_size:
            raise ValueError(f"PagedBatchedQSACache expected B={self.batch_size}, got {b}")
        pg = self.page_size
        for slot in range(b):
            t0 = self.offsets[slot]
            t1 = t0 + s - 1
            for lp in range(t0 // pg, t1 // pg + 1):
                self._ensure_writable_page(slot, lp)
        self._ensure_buffer_shapes(k_sample=k, v_sample=v)
        pt = self.page_table_array()
        pos = mx.array(self.offsets, dtype=mx.int32)[:, None] + mx.arange(s, dtype=mx.int32)[None, :]
        lp_arr = pos // pg
        ip_arr = pos - lp_arr * pg
        b_idx = mx.arange(b, dtype=mx.int32)[:, None]
        pids = pt[b_idx, lp_arr]  # [B, S]
        h_idx = mx.arange(hkv, dtype=mx.int32)[None, :, None]
        self.k_pages[pids[:, None, :], h_idx, ip_arr[:, None, :], :] = k
        self.v_pages[pids[:, None, :], h_idx, ip_arr[:, None, :], :] = v
        self.offsets = [off + s for off in self.offsets]
        return self.k_pages, self.v_pages

    def materialize_dense_kv(self, t_max: int) -> tuple[mx.array, mx.array]:
        """Gather dense ``[B, H_kv, t_max, D]`` for short-context dense crossover (``<= 2048``)."""

        t_n = max(1, int(t_max))
        pg = self.page_size
        t_arr = mx.arange(t_n, dtype=mx.int32)
        lp = t_arr // pg
        ip = t_arr - lp * pg
        pt = self.page_table_array()
        pids = pt[:, lp]  # [B, t_n]
        hkv = int(self.k_pages.shape[1])
        h_idx = mx.arange(hkv, dtype=mx.int32)[None, :, None]
        k_dense = self.k_pages[pids[:, None, :], h_idx, ip[None, None, :], :]
        v_dense = self.v_pages[pids[:, None, :], h_idx, ip[None, None, :], :]
        return k_dense, v_dense

    def materialize_pooled_cpu(self, max_nb: int) -> mx.array:
        """Gather ``[B, max_nb, D_idx]`` pooled blocks for non-Metal CPU fallback."""

        nb = max(1, int(max_nb))
        bpp = self.bpp
        blk = mx.arange(nb, dtype=mx.int32)
        lp = blk // bpp
        bp = blk - lp * bpp
        pt = self.page_table_array()
        pids = pt[:, lp]
        return self.pooled_pages[pids, bp[None, :], :]

    def _populate_single_slot(self, slot_idx: int, src: QSACache) -> None:
        pg = self.page_size
        bpp = self.bpp
        off = int(src.offset)
        nb = min(int(src.pooled_len), off // self.ratio)
        self.offsets[slot_idx] = off
        self.pooled_lens[slot_idx] = nb
        self.indexer_budget = max(self.indexer_budget, int(getattr(src, "indexer_budget", 0)))
        if src in self._held:
            self._slot_pages[slot_idx] = src.hand_over()
            self._invalidate_page_table()
            return

        shared_raw = getattr(src, "_cow_prefix_pages", None) or ()
        n_shared = 0
        for p in shared_raw:
            if (
                p.page_size == pg
                and p.valid_tokens == pg
                and (n_shared + 1) * pg <= off
                and (n_shared + 1) * bpp <= nb
            ):
                n_shared += 1
            else:
                break

        k_s = src.kv.keys
        v_s = src.kv.values
        kv_i8 = getattr(src, "kv_i8", None)
        if kv_i8 is not None and off > 0:
            target_dtype = (
                self.k_pages.dtype
                if self.k_pages is not None
                else (
                    getattr(src, "_kv_dtype", None)
                    or getattr(src.raw_keys, "dtype", None)
                    or mx.bfloat16
                )
            )
            if target_dtype not in (mx.bfloat16, mx.float16):
                target_dtype = mx.bfloat16
            k_s, v_s = kv_i8.dequant_slice(0, off, target_dtype)
        r_s = src.raw_keys
        p_s = src.pooled
        if n_shared > 0 and shared_raw[0].keys is not None:
            p0 = shared_raw[0]
            self._ensure_buffer_shapes(
                k_sample=p0.keys,
                v_sample=p0.values,
                raw_sample=p0.raw_keys,
                pooled_sample=p0.pooled,
            )
        else:
            self._ensure_buffer_shapes(
                k_sample=k_s,
                v_sample=v_s,
                raw_sample=r_s,
                pooled_sample=p_s,
            )

        slot_pages: list[int] = []
        unknown: list[tuple[int, PagedQSAPage]] = []  # shared pages this pool does not have yet
        named: list[int] = []  # the same, and only their names came: their places among this chat's own rows
        self._free_pages.sort(reverse=True)
        for at, page in enumerate(shared_raw[:n_shared]):
            if page.handed_over or page.key not in self._shared_key_to_page:
                self._shared_key_to_page[page.key] = page.name()
            pid = self._shared_key_to_pid.get(page.key)
            if pid is not None:
                self._page_refcounts[pid] += 1
            else:
                pid = self._alloc_page(immutable=True, shared_key=page.key)
                if page.keys is None:
                    named.append(at)
                else:
                    unknown.append((pid, page))
            slot_pages.append(pid)
        # Neighbours in one write. Page by page every write waits for the one before it, 2,320 of them for a start of 15,000 tokens.
        for at, pid, n in _page_runs([pid for pid, _ in unknown]):
            pages = [page for _, page in unknown[at : at + n]]
            self.k_pages[pid : pid + n] = mx.stack([page.keys for page in pages])
            self.v_pages[pid : pid + n] = mx.stack([page.values for page in pages])
            self.raw_pages[pid : pid + n] = mx.stack([page.raw_keys for page in pages])
            self.pooled_pages[pid : pid + n] = mx.stack([page.pooled for page in pages])
        for _, first, n in _page_runs(named):
            for pool, rows, per_page in (
                (self.k_pages, k_s, pg), (self.v_pages, v_s, pg), (self.raw_pages, r_s, pg), (self.pooled_pages, p_s, bpp),
            ):
                stretch = rows[0, ..., first * per_page : (first + n) * per_page, :]
                _rows_into_pages(pool, slot_pages[first : first + n], stretch)

        # Rows ahead of the private pages: a parked slot holds only what follows its shared prefix.
        tail_only = bool(getattr(src, "_cow_parked_tail_only", False))
        held_toks, held_blks = (n_shared * pg, n_shared * bpp) if tail_only else (0, 0)
        total_pages = (off + pg - 1) // pg if off > 0 else 1
        private = self._alloc_private_pages(total_pages - n_shared)
        self._ensure_buffer_shapes(
            k_sample=k_s,
            v_sample=v_s,
            raw_sample=r_s,
            pooled_sample=p_s,
        )
        for pool, rows, per_page, end, held in (
            (self.k_pages, k_s, pg, off, held_toks),
            (self.v_pages, v_s, pg, off, held_toks),
            (self.raw_pages, r_s, pg, off, held_toks),
            (self.pooled_pages, p_s, bpp, nb, held_blks),
        ):
            start = n_shared * per_page
            if rows is not None and pool is not None and end > start:
                _rows_into_pages(pool, private, rows[0, ..., start - held : end - held, :])
        slot_pages.extend(private)
        self._slot_pages[slot_idx] = slot_pages
        self._invalidate_page_table()

    @classmethod
    def from_single_caches(
        cls,
        caches: Sequence[QSACache],
        *,
        existing: Optional[BatchedQSACache] = None,
        page_size: int = 256,
        reserved: int = 0,
        verify_width: int = 1,
        pages_ahead: int = 0,
        pages_early: int = 0,
    ) -> "PagedBatchedQSACache":
        """Build or extend a ``PagedBatchedQSACache`` with shared COW prefix deduplication.

        A pool that has to grow takes ``pages_ahead`` at once, the size everybody admitted will need, so
        that it is not moved again for each of them, but at most ``pages_early`` more than it needs now.
        """

        if not caches:
            raise ValueError("PagedBatchedQSACache.from_single_caches requires at least one QSACache")
        ratio = int(caches[0].ratio)
        pg = int(getattr(existing, "page_size", page_size)) if existing is not None else int(page_size)
        previous = existing.batch_size if existing is not None else 0
        out = cls(previous + len(caches), compress_ratio=ratio, page_size=pg)

        vision_prev = existing._vision_rows if existing is not None else None
        out._bind_vision_rows(
            (vision_prev or [None] * previous)
            + [getattr(c, "_mtplx_vision_rope", None) for c in caches]
        )

        # Pre-calculate exact page demand so initial builds never over-allocate pool slack.
        seen_shared: set[tuple[int, int]] = set()
        needed_pages = 0
        if existing is not None:
            out.indexer_budget = existing.indexer_budget
            if isinstance(existing, PagedBatchedQSACache):
                existing._take_back_pages()  # it stays as it is when there is no room here
                out.k_pages = existing.k_pages
                out.v_pages = existing.v_pages
                out.raw_pages = existing.raw_pages
                out.pooled_pages = existing.pooled_pages
                out._pool_cap = existing._pool_cap
                out._pool_used = existing._pool_used
                out._free_pages = list(existing._free_pages)
                out._page_refcounts = list(existing._page_refcounts)
                out._page_immutable = list(existing._page_immutable)
                out._shared_key_to_pid = dict(existing._shared_key_to_pid)
                out._pid_to_shared_key = dict(existing._pid_to_shared_key)
                out._shared_key_to_page = dict(existing._shared_key_to_page)
                out.offsets[:previous] = list(existing.offsets)
                out.pooled_lens[:previous] = list(existing.pooled_lens)
                out._slot_pages[:previous] = [list(p) for p in existing._slot_pages]
                out._scratch_pids = list(existing._scratch_pids)
                out._native_bucketed = bool(existing._native_bucketed)
                out._take_over_held(existing)
                seen_shared.update(out._shared_key_to_pid.keys())
                needed_pages = out._pool_used - len(out._free_pages)
            else:
                bpp_prev = out.bpp
                for b_prev in range(previous):
                    off_p = int(existing.offsets[b_prev])
                    nb_p = min(int(existing.pooled_lens[b_prev]), off_p // ratio)
                    shared_p = existing._valid_slot_cow_pages(b_prev)
                    n_shared_p = 0
                    for p in shared_p:
                        if (
                            int(p.page_size) == pg
                            and int(p.valid_tokens) == pg
                            and (n_shared_p + 1) * pg <= off_p
                            and (n_shared_p + 1) * bpp_prev <= nb_p
                        ):
                            if p.key not in seen_shared:
                                seen_shared.add(p.key)
                                needed_pages += 1
                            n_shared_p += 1
                        else:
                            break
                    total_p = (off_p + pg - 1) // pg if off_p > 0 else 1
                    needed_pages += max(0, total_p - n_shared_p)

        bpp = out.bpp
        for src in caches:
            if src in out._held:
                continue
            off_s = int(src.offset)
            nb_s = min(int(src.pooled_len), off_s // ratio)
            shared_raw = getattr(src, "_cow_prefix_pages", None) or ()
            n_shared = 0
            for p in shared_raw:
                if (
                    p.page_size == pg
                    and p.valid_tokens == pg
                    and (n_shared + 1) * pg <= off_s
                    and (n_shared + 1) * bpp <= nb_s
                ):
                    if p.key not in seen_shared:
                        seen_shared.add(p.key)
                        needed_pages += 1
                    n_shared += 1
                else:
                    break
            total_s = (off_s + pg - 1) // pg if off_s > 0 else 1
            needed_pages += max(0, total_s - n_shared)
        if needed_pages > out._pool_cap and out._held:
            live = out._pool_used - len(out._free_pages)
            out._make_room(needed_pages - live, caches)
            needed_pages += out._pool_used - len(out._free_pages) - live
        if needed_pages > out._pool_cap and previous == 0 and existing is not None and not any(c in out._held for c in caches):
            # No room in a pool that only departed chats live in: moving it would cost more than a new one.
            existing._take_over_held(out)
            return cls.from_single_caches(caches, page_size=pg, pages_ahead=pages_ahead, pages_early=pages_early)
        if needed_pages > out._pool_cap:
            use_native_bucket = bool(
                out._native_bucketed
                or (existing is not None and isinstance(existing, PagedBatchedQSACache))
            )
            target_cap = _stable_pool_cap(
                out._larger_cap(needed_pages, pages_ahead, pages_early, caches), native_bucketed=use_native_bucket
            )
            if target_cap >= 64:
                out._native_bucketed = True
            out._grow_pool(target_cap, exact=True)

        if existing is not None and not isinstance(existing, PagedBatchedQSACache):
            for b_prev in range(previous):
                out._populate_single_slot(b_prev, existing.extract_slot(b_prev))

        for offset_idx, src in enumerate(caches):
            out._populate_single_slot(previous + offset_idx, src)
        return out

    def extract_slot(self, slot_idx: int, *, parked: bool = False) -> QSACache:
        """Extract slot ``slot_idx`` into a standalone ``QSACache`` (tail-only when ``parked=True``)."""

        idx = int(slot_idx)
        if not (0 <= idx < self.batch_size):
            raise IndexError(f"slot_idx {idx} out of range [0, {self.batch_size})")
        off = self.offsets[idx]
        out = HeldQSACache(self, idx) if parked and off > 0 else QSACache(compress_ratio=self.ratio)
        if self._vision_rows is not None:
            out._mtplx_vision_rope = self._vision_rows[idx]
        nb = min(self.pooled_lens[idx], off // self.ratio)
        pids = self._slot_pages[idx]
        pg = self.page_size
        bpp = self.bpp
        if off > 0 and pids:
            n_pg_tok = (off + pg - 1) // pg
            used_pids = pids[:n_pg_tok]
            cow_pages: list[PagedQSAPage] = []
            for lp, pid in enumerate(used_pids):
                key = self._pid_to_shared_key.get(pid)
                if (
                    key is not None
                    and self._page_immutable[pid]
                    and (lp + 1) * pg <= off
                    and (lp + 1) * bpp <= nb
                    and self.k_pages is not None
                    and self.v_pages is not None
                    and self.raw_pages is not None
                    and self.pooled_pages is not None
                ):
                    existing_page = self._shared_key_to_page.get(key)
                    if existing_page is not None:
                        cow_pages.append(existing_page)
                    elif parked:
                        break  # a page read here would tie up the whole pool
                    else:
                        pg_obj = PagedQSAPage(
                            key=key,
                            page_size=pg,
                            valid_tokens=pg,
                            keys=mx.array(self.k_pages[pid]),
                            values=mx.array(self.v_pages[pid]),
                            raw_keys=mx.array(self.raw_pages[pid]),
                            pooled=mx.array(self.pooled_pages[pid]),
                        )
                        self._shared_key_to_page[key] = pg_obj
                        cow_pages.append(pg_obj)
                else:
                    break
            out._cow_prefix_pages = tuple(cow_pages) if cow_pages else None
            if not parked:
                self._copy_rows_out(out, used_pids, off, nb)
        out.indexer_budget = self.indexer_budget
        cow_pages = self._valid_slot_cow_pages(idx)
        if cow_pages:
            out._cow_prefix_pages = cow_pages
        return out

    def _copy_rows_out(self, out: QSACache, pids: Sequence[int], off: int, nb: int, *, room: bool = True) -> None:
        """Give ``out`` rows of its own: the ones ``pids`` hold, and ``room`` for the next turn behind them."""

        # What the rows past the offset hold is never read.
        rows = max(bank_rows(off), qsa_rows_target_value()) if room else off
        room = max(0, min(-(-rows // self.page_size) - len(pids), self._pool_cap))
        pids = [*pids, *range(room)]
        if self.k_pages is not None and self.v_pages is not None:
            out.kv.keys = _pages_to_rows(self.k_pages, pids)[None]
            out.kv.values = _pages_to_rows(self.v_pages, pids)[None]
            out.kv.offset = off
        if self.raw_pages is not None:
            out.raw_keys = _pages_to_rows(self.raw_pages, pids)[None]
        if nb > 0 and self.pooled_pages is not None:
            out.pooled = _pages_to_rows(self.pooled_pages, pids)[None]
            out.pooled_len = nb
            out.pooled_f32_t = None

    def _compact_slots(
        self,
        keep: Sequence[int],
        *,
        bucket_pool: Optional[bool] = None,
        tight: bool = False,
    ) -> "PagedBatchedQSACache":
        """Physically compact pool buffers to retain only pages referenced by ``keep``, or held by chats that left."""
        out = PagedBatchedQSACache(max(1, len(keep)), compress_ratio=self.ratio, page_size=self.page_size)
        out.batch_size = len(keep)  # none in a pool that nobody writes in
        if self._vision_rows is not None:
            out._bind_vision_rows([self._vision_rows[i] for i in keep])
        out.offsets = [self.offsets[i] for i in keep]
        out.pooled_lens = [self.pooled_lens[i] for i in keep]
        out.indexer_budget = self.indexer_budget

        old_to_new: dict[int, int] = {}
        ordered_old: list[int] = []
        new_slot_pages: list[list[int]] = []
        for old_b in keep:
            mapped: list[int] = []
            for old_pid in self._slot_pages[old_b]:
                new_pid = old_to_new.get(old_pid)
                if new_pid is None:
                    new_pid = len(ordered_old)
                    old_to_new[old_pid] = new_pid
                    ordered_old.append(old_pid)
                mapped.append(new_pid)
            new_slot_pages.append(mapped)
        # The list first: a chat that is dropped on another thread from here on has pages of the new pool.
        held = list(self._held)
        self._take_back_pages()
        for chat in held:
            for old_pid in chat._pids:
                if old_pid not in old_to_new:
                    old_to_new[old_pid] = len(ordered_old)
                    ordered_old.append(old_pid)

        if ordered_old:
            idx_arr = mx.array(ordered_old, dtype=mx.int32)
            n_kept = len(ordered_old)
            use_bucket = (self._native_bucketed and bool(keep)) if bucket_pool is None else bool(bucket_pool)
            target_cap = self._cap_for(n_kept, tight) if use_bucket else n_kept
            pad_pages = max(0, target_cap - n_kept)
            for attr in ("k_pages", "v_pages", "raw_pages", "pooled_pages"):
                src_buf = getattr(self, attr)
                if src_buf is not None:
                    taken = mx.take(src_buf, idx_arr, axis=0)
                    if pad_pages > 0:
                        pad_width = [(0, pad_pages)] + [(0, 0)] * (taken.ndim - 1)
                        setattr(out, attr, mx.pad(taken, pad_width))
                    else:
                        setattr(out, attr, taken)
            out._pool_cap = target_cap
            out._pool_used = n_kept
            out._native_bucketed = bool(use_bucket)
            out._awaited = self._awaited
            out._page_refcounts = [0] * n_kept
            out._page_immutable = [False] * n_kept
            for new_pid, old_pid in enumerate(ordered_old):
                out._page_immutable[new_pid] = bool(self._page_immutable[old_pid])
                skey = self._pid_to_shared_key.get(old_pid)
                if skey is not None:
                    out._shared_key_to_pid[skey] = new_pid
                    out._pid_to_shared_key[new_pid] = skey
                    saved_pg = self._shared_key_to_page.get(skey)
                    if saved_pg is not None:
                        out._shared_key_to_page[skey] = saved_pg
            for chat in held:
                chat._pids = tuple(old_to_new[pid] for pid in chat._pids)
            for mapped in (*new_slot_pages, *(chat._pids for chat in held)):
                for new_pid in mapped:
                    out._page_refcounts[new_pid] += 1
            out._take_over_held(self)
        out._slot_pages = new_slot_pages
        out._invalidate_page_table()
        return out

    def compact(self, *, bucket_pool: Optional[bool] = None) -> "PagedBatchedQSACache":
        """Explicitly compact pool backing tensors (for memory-pressure reclaim)."""
        return self._compact_slots(list(range(self.batch_size)), bucket_pool=bucket_pool)

    def drop_slots(
        self,
        keep_indices: Sequence[int],
        *,
        reserved: int = 0,
        verify_width: int = 1,
        compact: bool = False,
    ) -> "PagedBatchedQSACache":
        """Drop finished slots in O(1) via free-list recycling with stable ``pool_cap``.

        Returns dropped slots' private pages to ``_free_pages`` and decrements
        refcounts on shared COW pages without copying or compacting ``k_pages`` /
        ``v_pages`` / ``raw_pages`` / ``pooled_pages``. Pass ``compact=True`` (or
        call ``compact()``) only when explicitly reclaiming memory under pressure.
        """

        keep = [int(i) for i in keep_indices]
        if not keep:
            raise ValueError("keep_indices must be non-empty")
        if any(i < 0 or i >= self.batch_size for i in keep):
            raise IndexError(f"keep_indices {keep} out of range [0, {self.batch_size})")
        if compact:
            return self._compact_slots(keep)

        out = PagedBatchedQSACache(len(keep), compress_ratio=self.ratio, page_size=self.page_size)
        if self._vision_rows is not None:
            out._bind_vision_rows([self._vision_rows[i] for i in keep])
        out.offsets = [self.offsets[i] for i in keep]
        out.pooled_lens = [self.pooled_lens[i] for i in keep]
        out.indexer_budget = self.indexer_budget

        # Reuse backing pool arrays in O(1) with stable _pool_cap (zero tensor copies).
        out.k_pages = self.k_pages
        out.v_pages = self.v_pages
        out.raw_pages = self.raw_pages
        out.pooled_pages = self.pooled_pages
        out._pool_cap = self._pool_cap
        out._pool_used = self._pool_used
        out._native_bucketed = bool(self._native_bucketed)
        out._free_pages = list(self._free_pages)
        out._page_refcounts = list(self._page_refcounts)
        out._page_immutable = list(self._page_immutable)
        out._shared_key_to_pid = dict(self._shared_key_to_pid)
        out._pid_to_shared_key = dict(self._pid_to_shared_key)
        out._shared_key_to_page = dict(self._shared_key_to_page)
        out._scratch_pids = list(self._scratch_pids)
        out._slot_pages = [list(self._slot_pages[i]) for i in keep]
        out._take_over_held(self)

        keep_counts: dict[int, int] = {}
        for i in keep:
            keep_counts[i] = keep_counts.get(i, 0) + 1
        for b in range(self.batch_size):
            delta = keep_counts.get(b, 0) - 1
            if delta < 0:
                for pid in self._slot_pages[b]:
                    for _ in range(-delta):
                        out._release_page_ref(pid)
            elif delta > 0:
                for pid in self._slot_pages[b]:
                    if 0 <= pid < len(out._page_refcounts):
                        out._page_refcounts[pid] += delta
        out._invalidate_page_table()
        return out

    def append_single_caches(
        self,
        new_caches: Sequence[QSACache],
        *,
        paged: Optional[bool] = None,
        **limits: int,
    ) -> "BatchedQSACache":
        """Join newly prefilled ``QSACache`` slots, deduplicating shared COW prefix pages."""

        if not new_caches:
            return self
        if paged is False:
            existing_single = [self.extract_slot(b) for b in range(self.batch_size)]
            return BatchedQSACache.from_single_caches([*existing_single, *new_caches], **limits)
        return PagedBatchedQSACache.from_single_caches(
            new_caches, existing=self, page_size=self.page_size, **limits
        )

    @property
    def total_live_pages(self) -> int:
        """Pages somebody still has. Any thread may ask, so chats it dropped count as gone already."""

        live = self._pool_used - len(self._free_pages) - len(self._scratch_pids)
        if self._given_back:
            counts, back = self._page_refcounts, Counter(pid for pids in list(self._given_back) for pid in pids)
            live -= sum(pid < len(counts) and counts[pid] == n for pid, n in back.items())
        return live

    @property
    def shared_page_count(self) -> int:
        return sum(
            1
            for pid, rc in enumerate(self._page_refcounts)
            if rc > 0 and (self._page_immutable[pid] or rc > 1)
        )

    @property
    def private_page_count(self) -> int:
        return self.total_live_pages - self.shared_page_count

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages):
            if buf is not None:
                total += buf.nbytes
        return total

    @property
    def live_nbytes(self) -> int:
        """Resident byte share backing live + scratch pages (excluding retained free-list slack)."""
        cap = int(self._pool_cap)
        if cap <= 0:
            return 0
        live = min(cap, int(self.total_live_pages) + len(self._scratch_pids))
        return int(self.nbytes) * live // cap

    def _cap_for(self, live: int, tight: bool = False) -> int:
        """Pages of a pool with ``live`` in use: the next of the usual sizes. ``tight``, when memory is short,
        leaves only two for each writer to go on in, so that one chat less is always memory back. Pages that a
        prompt takes in a few seconds stay as well: taken away now, everybody would wait for them at its join."""
        if live <= 0:
            return 0
        if not (self._native_bucketed and self.batch_size):
            return live
        usual = _bucket_pool_cap(max(live, min(live + self._awaited, int(self._pool_cap))))
        return min(usual, live + max(self._awaited, 2 * self.batch_size)) if tight else usual

    @property
    def compacted_pool_cap(self) -> int:
        """Pool page capacity after ``compact()``."""
        return self._cap_for(int(self.total_live_pages))

    def spare_pages(self, *, tight: bool = False) -> int:
        """Pages that ``shrink`` would give back right now."""
        return max(0, int(self._pool_cap) - self._cap_for(int(self.total_live_pages), tight))

    def spare_nbytes(self, *, tight: bool = False) -> int:
        """The bytes of ``spare_pages``."""
        return int(self.nbytes) * self.spare_pages(tight=tight) // max(1, int(self._pool_cap))

    @property
    def reclaimable_free_pages(self) -> int:
        """Number of backing pages that ``compact()`` can reclaim right now."""
        return self.spare_pages()

    @property
    def reclaimable_compact_nbytes(self) -> int:
        """Byte savings recoverable by calling ``compact()``."""
        return self.spare_nbytes()

    @property
    def compact_transient_nbytes(self) -> int:
        """Peak extra bytes required while compacting one layer (output + gather/pad scratch)."""
        cap = int(self._pool_cap)
        if cap <= 0 or int(self.reclaimable_free_pages) <= 0:
            return 0
        live = int(self.total_live_pages)
        target = int(self.compacted_pool_cap)
        if target <= 0:
            return 0
        pad_pages = max(0, target - live)
        accum_out = 0
        peak = 0
        for buf in (self.k_pages, self.v_pages, self.raw_pages, self.pooled_pages):
            if buf is None:
                continue
            buf_b = int(buf.nbytes)
            out_b = buf_b * target // cap
            if pad_pages > 0:
                taken_b = buf_b * live // cap
                peak = max(peak, accum_out + taken_b + out_b)
            else:
                peak = max(peak, accum_out + out_b)
            accum_out += out_b
        return peak


def qwen4_cache_arrays(entry: Any) -> list[mx.array]:
    """Every array one layer of a request's or a group's cache holds."""
    if isinstance(entry, HeldQSACache):
        return []
    if getattr(entry, "is_paged", False):
        arrays = (entry.k_pages, entry.v_pages, entry.raw_pages, entry.pooled_pages)
    elif hasattr(entry, "kv") or getattr(entry, "is_batched_qsa", False):
        packed = getattr(entry, "kv_i8", None)
        kv = getattr(entry, "kv", entry)
        rows = (kv.keys, kv.values) if packed is None else packed.leaves()
        arrays = (*rows, entry.raw_keys, entry.pooled)
    else:
        arrays = getattr(entry, "state", ())
    return [a for a in arrays if a is not None]


def free_list_room(nbytes: int) -> None:
    """Have MLX keep the next ``nbytes`` that are freed, for whoever needs that size next.

    A full free list hands freed memory back to macOS, however old what lies in the list, and the next
    array of that size waits until new memory is cleared. The oldest free buffers go instead.
    """

    limit = mx.set_cache_limit(1 << 60)  # the only way to read it; no other thread may meet a low one
    keep = max(limit - nbytes, nbytes)
    if nbytes < limit and mx.get_cache_memory() > keep:
        mx.set_cache_limit(keep)
        mx.array([0])  # the list is cut when memory is taken
    mx.set_cache_limit(limit)


def recurrent_bytes(cache: Sequence[Any]) -> int:
    """The state a group's step writes anew each round, 2 MB a layer and agent on the 35B."""

    return sum(a.nbytes for entry in cache if isinstance(entry, ArraysCache) for a in entry.state if a is not None)


def start_cache_copies(*caches: Optional[list[Any]]) -> None:
    """Send every pending copy of ``caches`` to the GPU in one go. The next round queues behind it; nobody waits here."""

    entries = [entry for cache in caches for entry in cache or ()]
    free_list_room(recurrent_bytes(entries))  # the banks these copies replace are freed all at once
    mx.async_eval([a for entry in entries for a in qwen4_cache_arrays(entry)])


# New banks that may be in flight at once while the old ones are still there. A layer of long
# conversations is larger, so those are still moved one layer at a time.
_REGROUP_IN_FLIGHT_BYTES = 128 << 20


def regroup_by_layer(change: Callable[..., list[Any]], *sources: list[Any]) -> list[list[Any]]:
    """Rebuild caches one layer at a time and empty ``sources`` on the way.

    ``change`` gets one layer of every source, each as a list of one entry, and returns
    that layer of every new cache. The source is let go before its layer is computed, so pages
    that stay are written in place, and rows that join them are copied while the next round is
    prepared. Only banks that are new wait for the GPU, once ``_REGROUP_IN_FLIGHT_BYTES`` of them
    are held next to the old ones.
    """
    layers, in_flight = [], 0
    for i in range(len(sources[0])):
        stays = getattr(sources[0][i], "_pool_cap", None)
        made = change(*([source[i]] for source in sources))
        for source in sources:
            source[i] = None
        layers.append(made)
        arrays = [a for entry in made for a in qwen4_cache_arrays(entry)]
        mx.async_eval(arrays)
        if stays is None or any(getattr(entry, "_pool_cap", stays) != stays for entry in made):
            in_flight += sum(a.nbytes for a in arrays)
        if in_flight > _REGROUP_IN_FLIGHT_BYTES:
            mx.eval(arrays)
            in_flight = 0
    return [list(cache) for cache in zip(*layers)]


def _merge_arrays_caches(caches: Sequence[ArraysCache]) -> ArraysCache:
    size = len(caches[0].state)
    merged = ArraysCache(size=size)
    for slot in range(size):
        present = [c[slot] for c in caches if c[slot] is not None]
        if not present:
            merged[slot] = None
            continue
        proto = present[0]
        parts = [
            c[slot] if c[slot] is not None else mx.zeros_like(proto)
            for c in caches
        ]
        merged[slot] = mx.concatenate(parts, axis=0)
    return merged


def _join_arrays_cache(
    bank: ArraysCache, new: Sequence[ArraysCache], agents: int, seats: int = 0
) -> ArraysCache:
    """Chats that join a bank of ``agents`` rows, which has ``seats`` rows afterwards, spare ones included.

    A bank that already has room is written in place. Any other size is fresh memory, 2 MB a layer and
    agent, and macOS clears it page by page while the GPU waits.
    """
    size, end = len(bank.state), agents + len(new)
    out = ArraysCache(size=size)
    for slot in range(size):
        old, rows = bank[slot], [c[slot] for c in new]
        proto = next((r for r in (old, *rows) if r is not None), None)
        if proto is None:
            continue
        blank = mx.zeros_like(proto[:1])
        rows = [blank if r is None else r for r in rows]
        if old is not None and old.shape[0] >= max(end, seats) and all(r.dtype == old.dtype for r in rows):
            old[agents:end] = rows[0] if len(rows) == 1 else mx.concatenate(rows, axis=0)
            out[slot] = old
            continue
        mine = [blank] * agents if old is None else [old[:agents]]
        out[slot] = mx.concatenate([*mine, *rows, *rows[:1] * (seats - end)], axis=0)
    return out


def _extract_arrays_cache_slot(cache: ArraysCache, slot_idx: int) -> ArraysCache:
    return _drop_arrays_cache_slots(cache, [slot_idx])


def _drop_arrays_cache_slots(cache: ArraysCache, keep_indices: Sequence[int], seats: int = 0) -> ArraysCache:
    """``seats`` gives the bank that stays the size its plain step wants: spare rows repeat the first one."""
    size = len(cache.state)
    out = ArraysCache(size=size)
    keep = [int(i) for i in keep_indices]
    idx_arr = mx.array(keep + keep[:1] * (seats - len(keep)), dtype=mx.int32)
    for s in range(size):
        arr = cache[s]
        out[s] = None if arr is None else mx.take(arr, idx_arr, axis=0)
    return out


def _should_use_paged_qsa(
    caches: Sequence[QSACache],
    *,
    existing: Optional[BatchedQSACache] = None,
    paged: Optional[bool] = None,
) -> bool:
    if paged is not None:
        return bool(paged)
    existing_count = existing.batch_size if existing is not None else 0
    if existing_count + len(caches) < 2:
        return False
    if isinstance(existing, PagedBatchedQSACache):
        return True
    seen_keys: set[tuple[int, int]] = set()
    if existing is not None:
        for b_prev in range(existing.batch_size):
            slot_keys = {p.key for p in existing._valid_slot_cow_pages(b_prev)}
            if slot_keys & seen_keys:
                return True
            seen_keys.update(slot_keys)
    for c in caches:
        slot_keys = {p.key for p in (getattr(c, "_cow_prefix_pages", None) or ())}
        if slot_keys & seen_keys:
            return True
        seen_keys.update(slot_keys)
    return False


def merge_qwen4_caches(
    caches_per_slot: Sequence[list[Any]],
    *,
    paged: Optional[bool] = None,
    page_size: int = 256,
    pools: Optional[list[Any]] = None,
    **limits: int,
) -> list[Any]:
    """Merge ``B`` per-slot Qwen4 model/MTP cache lists into one batched cache list.

    ``pools`` names, layer by layer, a page pool that nobody writes in but departed chats still live in.
    """

    if not caches_per_slot:
        raise ValueError("merge_qwen4_caches requires at least one slot cache")
    n_layers = len(caches_per_slot[0])
    merged: list[Any] = []
    for layer_idx in range(n_layers):
        layer_entries = [slot_cache[layer_idx] for slot_cache in caches_per_slot]
        first = layer_entries[0]
        if isinstance(first, QSACache):
            if _should_use_paged_qsa(layer_entries, paged=paged):
                merged.append(
                    PagedBatchedQSACache.from_single_caches(
                        layer_entries, existing=pools[layer_idx] if pools else None, page_size=page_size, **limits
                    )
                )
            else:
                merged.append(BatchedQSACache.from_single_caches(layer_entries, **limits))
        elif isinstance(first, ArraysCache):
            merged.append(_merge_arrays_caches(layer_entries))
        elif first is None:
            merged.append(None)
        else:
            raise TypeError(f"Unsupported cache entry type for Qwen4 batching: {type(first).__name__}")
    return merged


def extract_qwen4_slot_cache(
    batched_cache: list[Any], slot_idx: int, *, parked: bool = False
) -> list[Any]:
    """Extract one slot from a batched Qwen4 cache back into a standalone ``B=1`` cache."""

    out: list[Any] = []
    for entry in batched_cache:
        if isinstance(entry, PagedBatchedQSACache):
            out.append(entry.extract_slot(slot_idx, parked=parked))
        elif isinstance(entry, BatchedQSACache):
            out.append(entry.extract_slot(slot_idx))
        elif isinstance(entry, ArraysCache):
            out.append(_extract_arrays_cache_slot(entry, slot_idx))
        elif entry is None:
            out.append(None)
        else:
            raise TypeError(f"Unsupported batched cache entry type: {type(entry).__name__}")
    return out


def drop_qwen4_batch_slots(
    batched_cache: list[Any],
    keep_indices: Sequence[int],
    *,
    paged: Optional[bool] = None,
    seats: int = 0,
    **limits: int,
) -> list[Any]:
    """Drop finished slots from a batched Qwen4 cache, keeping ``keep_indices``. The recurrent state keeps
    at least ``seats`` rows, spare ones included."""

    keep = [int(i) for i in keep_indices]
    out: list[Any] = []
    for entry in batched_cache:
        if isinstance(entry, PagedBatchedQSACache):
            # The last one of a group keeps its pages too: rows of its own would be a copy of
            # its whole context, and the next agent to join would have to copy them back.
            if paged is not False:
                out.append(entry.drop_slots(keep, **limits))
            else:
                out.append(
                    BatchedQSACache.from_single_caches(
                        [entry.extract_slot(i) for i in keep], **limits
                    )
                )
        elif isinstance(entry, BatchedQSACache):
            out.append(entry.drop_slots(keep, **limits))
        elif isinstance(entry, ArraysCache):
            out.append(_drop_arrays_cache_slots(entry, keep, seats))
        elif entry is None:
            out.append(None)
        else:
            raise TypeError(f"Unsupported batched cache entry type: {type(entry).__name__}")
    return out


def append_qwen4_slot_caches(
    batched_cache: list[Any],
    new_slot_caches: Sequence[list[Any]],
    *,
    agents: Optional[int] = None,
    seats: int = 0,
    paged: Optional[bool] = None,
    **limits: int,
) -> list[Any]:
    """Join newly prefilled ``B=1`` slot caches into an active batched Qwen4 cache. Behind the rows of its
    ``agents`` the recurrent state may hold spare ones, and it keeps at least ``seats`` rows."""

    if not new_slot_caches:
        return batched_cache
    out: list[Any] = []
    for layer_idx, entry in enumerate(batched_cache):
        new_entries = [slot_cache[layer_idx] for slot_cache in new_slot_caches]
        if isinstance(entry, BatchedQSACache):
            out.append(entry.append_single_caches(new_entries, paged=paged, **limits))
        elif isinstance(entry, ArraysCache):
            out.append(
                _merge_arrays_caches([entry, *new_entries]) if agents is None
                else _join_arrays_cache(entry, new_entries, agents, seats)
            )
        elif entry is None:
            out.append(None)
        else:
            raise TypeError(f"Unsupported batched cache entry type: {type(entry).__name__}")
    return out


def snapshot_qwen4_batch_states(batched_cache: list[Any]) -> list[Any]:
    """Capture pre-verify GDN/PLE recurrent snapshots (and QSA offsets) for batched rollback."""

    snaps: list[Any] = []
    for entry in batched_cache:
        if isinstance(entry, BatchedQSACache):
            snaps.append((list(entry.offsets), list(entry.pooled_lens)))
        elif isinstance(entry, ArraysCache):
            snaps.append(tuple(None if a is None else mx.array(a) for a in entry.state))
        else:
            snaps.append(None)
    return snaps


def trim_qwen4_batch_qsa_slots(
    batched_cache: list[Any], trim_counts: Sequence[int]
) -> None:
    """Trim QSA layers in a batched cache by ``trim_counts[b]`` per slot."""

    for entry in batched_cache:
        if isinstance(entry, BatchedQSACache):
            entry.trim_slots(trim_counts)


class QSAIndexer(nn.Module):
    """Vectorized exact port of the reference indexer for the single-sequence
    causal case (B=1, no padding): every query selects its top
    (budget/compress_ratio) complete key blocks by relu-scored pooled keys,
    plus the visible incomplete tail."""

    # The selector carries one private float32 score row per pooled backing
    # block. Bound that hidden output per Metal dispatch without imposing any
    # cap on logical history length. An irreducible one-row dispatch can exceed
    # the target at extreme capacities; MLX may also retain multiple lazy
    # chunks until their concatenated consumer is evaluated, so this is not a
    # claim about graph-wide peak memory.
    _fused_score_scratch_bytes = 32 * 1024 * 1024

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.kv_heads = args.indexer_kv_heads
        self.head_dim = args.indexer_head_dim
        self.budget = args.indexer_budget
        self.ratio = args.indexer_compress_ratio
        self.block_topk = self.budget // self.ratio
        self.rms_norm_eps = float(args.rms_norm_eps)
        self.index_qk_proj = nn.Linear(
            args.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False
        )
        self.q_layernorm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self._inv_freq, self._rope_attention_scaling = (
            _rope_inv_freq_and_scaling_for(args)
        )
        # Kept outside the nn.Module parameter tree.  The graph bank is built
        # lazily on the first eligible inference call, after checkpoint load
        # and sanitize-time projection fusion have finalized every weight.
        object.__setattr__(self, "_compiled_indexer_core", None)
        object.__setattr__(self, "_compiled_indexer_parameter_signature", None)
        rotary_pairs = int(args.rotary_dim) // 2
        self._mrope_axes = (
            mx.array(
                _build_mrope_axes(
                    args.mrope_section,
                    args.mrope_interleaved,
                    rotary_pairs=rotary_pairs,
                ),
                dtype=mx.int32,
            )
            if args.mrope_section and sum(args.mrope_section) <= rotary_pairs
            else None
        )

    def _score_divisor(self) -> mx.array:
        """The block-score divisor float32(sqrt(head_dim)), read from memory.

        The fixed-bank verify lane records ``_select_eager`` into the compiled
        verifier. As a Python float, sqrt(head_dim) would be a constant of the
        fused kernel the division joins, written with 7 significant digits:
        sqrt(128) = 11.3137083 reads back as 11.31371, which turns distinct
        scores such as 1.5000001 / sqrt(128) and 1.5000002 / sqrt(128) into a
        tie that the top-k cutoff breaks by block id (mtplx/float32_operand.py).
        The operand is the float32 the eager division and the Metal selectors
        (SQRT_HEAD_DIM) use.
        """

        return float32_operand(math.sqrt(self.head_dim))

    def _uses_vision_positions(self, pos_start: Optional[int] = None) -> bool:
        if not (vision_qsa_enabled() and self._mrope_axes is not None):
            return False
        vrope = vision_rope_state()
        if vrope is None:
            return False
        if pos_start is None:
            return True
        return int(pos_start) < _vision_rope_table_len(vrope)

    def _vision_rope_delta_for_span(self, pos_start: int) -> int:
        """Equal-axes M-RoPE delta once ``pos_start`` is strictly past the image table."""
        if not (vision_qsa_enabled() and self._mrope_axes is not None):
            return 0
        vrope = vision_rope_state()
        if vrope is None:
            return 0
        if int(pos_start) >= _vision_rope_table_len(vrope):
            return int(vrope[1])
        return 0

    def _pool_keys_eager(
        self,
        fresh: mx.array,
        nb_old: int,
        nb_total: int,
        *,
        cache: Optional[QSACache] = None,
    ) -> mx.array:
        """Stock completed-block preparation kept as the numeric oracle."""

        fresh = fresh.reshape(1, nb_total - nb_old, self.ratio, self.head_dim)
        pooled = mx.mean(fresh.astype(mx.float32), axis=2).astype(fresh.dtype)
        pooled = self.k_layernorm(pooled)
        starts = mx.arange(nb_old, nb_total, dtype=mx.int32) * self.ratio
        span_start = nb_old * self.ratio
        if (
            cache is not None
            and cache.position_ids is not None
            and self._mrope_axes is not None
            and vision_qsa_enabled()
        ):
            pos3 = mx.take(cache.position_ids, starts, axis=1)
            cos, sin = _mrope_cos_sin(pos3, self._inv_freq, self._mrope_axes)
            cos = _yarn_amplitude(cos, self._rope_attention_scaling)
            sin = _yarn_amplitude(sin, self._rope_attention_scaling)
        elif self._uses_vision_positions(span_start):
            cos, sin = _vision_position_cos_sin(
                starts, self._inv_freq, self._mrope_axes, self._rope_attention_scaling,
            )
        else:
            rope_delta = self._vision_rope_delta_for_span(span_start)
            rope_starts = starts + rope_delta if rope_delta else starts
            cos, sin = _rope_cos_sin(rope_starts, self._inv_freq, self._rope_attention_scaling)
        return _apply_partial_rope(pooled[:, :, None, :], cos, sin)[:, :, 0, :]

    def select_tree_mask(
        self,
        q: mx.array,
        tree_raw_keys: mx.array,
        cache: QSACache,
        *,
        parent_ids: Sequence[int] | mx.array,
        tree_positions3: Optional[mx.array] = None,
        valid_mask: Optional[Sequence[bool] | mx.array] = None,
    ) -> mx.array:
        """Exact per-branch QSA selection for speculative tree verification (#51651).

        When divergent sibling branches complete the same QSA group (for
        example committed tail ``[A, B, C]`` plus siblings ``D1`` and ``D2``
        with ``ratio=4``), each branch pools its own newly completed blocks
        using the exact group-start M-RoPE ``(t, h, w)`` coordinate, scores
        committed + branch-local pooled blocks, and masks invalid or ``-1``
        padded nodes without ever indexing at ``-1``.

        Returns a boolean attention mask ``[1, 1, M, base_offset + M]`` over
        ``[committed_0..base_offset-1, tree_0..M-1]``.
        """
        import numpy as np

        M = int(q.shape[1])
        base_offset = int(cache.offset)
        total_cols = base_offset + M
        ratio = self.ratio
        base_nb = base_offset // ratio
        tail_start = base_nb * ratio
        tail_len = base_offset - tail_start

        if isinstance(parent_ids, mx.array):
            parents = [int(x) for x in parent_ids.reshape(-1).tolist()]
        else:
            parents = [int(x) for x in parent_ids]
        if valid_mask is None:
            valid_nodes = [p >= -1 for p in parents]
        elif isinstance(valid_mask, mx.array):
            valid_nodes = [bool(x) for x in valid_mask.reshape(-1).tolist()]
        else:
            valid_nodes = [bool(x) for x in valid_mask]

        # Prepare committed complete pooled blocks [base_nb, D] in fp32.
        committed_pooled = None
        if base_nb > 0:
            committed_pooled = self._extend_pooled(cache, base_offset)
        committed_raw_tail = (
            None
            if tail_len == 0 or cache.raw_keys is None
            else cache.raw_keys[:, tail_start:base_offset, :]
        )
        committed_pos_tail = None
        if tail_len > 0:
            if cache.position_ids is not None:
                committed_pos_tail = cache.position_ids[:, tail_start:base_offset]
            else:
                committed_pos_tail = QSACache._positions3_for_span(
                    tail_start, tail_len, vision_rope_state() if self._uses_vision_positions() else None
                )

        # Normalize optional tree_positions3 [3, M].
        if tree_positions3 is not None:
            tpos3 = tree_positions3.astype(mx.int32)
            if tpos3.ndim == 3:
                tpos3 = tpos3[:, 0, :]
        else:
            tpos3 = None

        mask_np = np.zeros((M, total_cols), dtype=bool)
        divisor = float(math.sqrt(self.head_dim))

        for u in range(M):
            if not valid_nodes[u]:
                continue
            # Walk ancestor chain safely (never indexing negative sentinels).
            path: list[int] = []
            cur = u
            seen: set[int] = set()
            while 0 <= cur < M and cur not in seen:
                seen.add(cur)
                path.append(cur)
                p = parents[cur]
                if p == -1:
                    break
                cur = p
            path.reverse()
            path_len = len(path)
            branch_total = base_offset + path_len
            branch_nb = branch_total // ratio
            new_nb = branch_nb - base_nb

            # Map each logical branch position [0..branch_total-1] to column in [0..base_offset+M-1].
            # Logical idx < base_offset -> same col; logical base_offset + j -> base_offset + path[j].
            branch_cols = list(range(base_offset)) + [base_offset + nid for nid in path]

            if branch_nb <= self.block_topk:
                # Every token on this branch fits inside the budget.
                mask_np[u, branch_cols] = True
                continue

            # Assemble pooled blocks for this branch: committed + branch-newly-completed.
            blocks_list: list[mx.array] = []
            if committed_pooled is not None and base_nb > 0:
                blocks_list.append(committed_pooled[:, :base_nb, :])
            if new_nb > 0:
                path_idx = mx.array(path, dtype=mx.int32)
                branch_raw = mx.take(tree_raw_keys, path_idx, axis=1)
                if committed_raw_tail is not None:
                    combined_raw = mx.concatenate([committed_raw_tail, branch_raw], axis=1)
                else:
                    combined_raw = branch_raw
                fresh_blocks = combined_raw[:, : new_nb * ratio, :].reshape(
                    1, new_nb, ratio, self.head_dim
                )
                pooled_new = mx.mean(fresh_blocks.astype(mx.float32), axis=2).astype(
                    fresh_blocks.dtype
                )
                pooled_new = self.k_layernorm(pooled_new)

                # Group-start M-RoPE coordinates for each newly completed block.
                if tpos3 is not None:
                    branch_pos = mx.take(tpos3, path_idx, axis=1)
                else:
                    # Sequential positions along this branch's depth.
                    depth_pos = mx.arange(base_offset, base_offset + path_len, dtype=mx.int32)
                    branch_pos = mx.broadcast_to(depth_pos[None, :], (3, path_len))
                if committed_pos_tail is not None:
                    combined_pos = mx.concatenate([committed_pos_tail, branch_pos], axis=1)
                else:
                    combined_pos = branch_pos
                start_rel = mx.arange(new_nb, dtype=mx.int32) * ratio
                blk_pos3 = mx.take(combined_pos, start_rel, axis=1)
                if self._mrope_axes is not None and (
                    cache.position_ids is not None
                    or tpos3 is not None
                    or self._uses_vision_positions()
                ):
                    cos, sin = _mrope_cos_sin(blk_pos3, self._inv_freq, self._mrope_axes)
                    cos = _yarn_amplitude(cos, self._rope_attention_scaling)
                    sin = _yarn_amplitude(sin, self._rope_attention_scaling)
                else:
                    cos, sin = _rope_cos_sin(
                        blk_pos3[0], self._inv_freq, self._rope_attention_scaling
                    )
                pooled_new = _apply_partial_rope(pooled_new[:, :, None, :], cos, sin)[
                    :, :, 0, :
                ]
                blocks_list.append(pooled_new)

            all_pooled = (
                blocks_list[0]
                if len(blocks_list) == 1
                else mx.concatenate(blocks_list, axis=1)
            )
            # Score query u [1, 1, H, D] against all_pooled [1, branch_nb, D].
            qu_raw = q[:, u : u + 1, :, :]
            use_v3_tree = False
            if _v3_qsa_index_enabled() and _is_gpu_metal_context():
                from mtplx.kernels.v3_qsa_index import (
                    qsa_index_select,
                    qsa_v3_supported,
                )

                ap_match = (
                    all_pooled
                    if all_pooled.dtype == qu_raw.dtype
                    else all_pooled.astype(qu_raw.dtype)
                )
                if qsa_v3_supported(
                    qu_raw,
                    ap_match,
                    block_topk=self.block_topk,
                    compress_ratio=ratio,
                ):
                    use_v3_tree = True
                    _v3_route_count("qsa_v3_tree_select")
                    block_ids_u, block_valid_u, _ = qsa_index_select(
                        qu_raw,
                        ap_match,
                        pos_start=branch_total - 1,
                        total_tokens=branch_total,
                        block_topk=self.block_topk,
                        compress_ratio=ratio,
                        logical_blocks=branch_nb,
                        mode="blocks",
                    )
                    mx.eval(block_ids_u, block_valid_u)
                    for bid, is_val in zip(
                        block_ids_u[0].tolist(), block_valid_u[0].tolist()
                    ):
                        if not is_val:
                            continue
                        b_start = int(bid) * ratio
                        for off in range(ratio):
                            mask_np[u, branch_cols[b_start + off]] = True
                else:
                    _v3_route_count("qsa_v3_fallback")
                    _note_demotion(
                        "qwen4_kernel_capability_fallback",
                        f"v3_qsa_tree_select declined H={self.n_heads}, D={self.head_dim}, "
                        f"K={self.block_topk}, r={ratio}, dtype={qu_raw.dtype}",
                    )
            if not use_v3_tree:
                qu = qu_raw.astype(mx.float32)  # [1, 1, H, D]
                pt = mx.swapaxes(all_pooled.astype(mx.float32), 1, 2)[:, None]  # [1, 1, D, branch_nb]
                sc = mx.matmul(qu, pt)
                sc = mx.maximum(sc, 0.0).sum(axis=2)[0, 0] / divisor  # [branch_nb]
                blk_ids = mx.arange(branch_nb, dtype=mx.float32)
                sc = sc - blk_ids * 1e-12
                k_eff = min(self.block_topk, branch_nb)
                top = mx.argpartition(sc, kth=branch_nb - k_eff)[branch_nb - k_eff :]
                mx.eval(top)
                for bid in top.tolist():
                    b_start = int(bid) * ratio
                    for off in range(ratio):
                        mask_np[u, branch_cols[b_start + off]] = True
            # Always include this branch's incomplete tail tokens [branch_nb*ratio .. branch_total-1].
            for pos in range(branch_nb * ratio, branch_total):
                mask_np[u, branch_cols[pos]] = True

        return mx.array(mask_np)[None, None]

    def _prepare_kernel_supported(
        self,
        values: mx.array,
        norm_weight: mx.array,
        *,
        expected_ndim: int,
        pos_start: Optional[int] = None,
    ) -> bool:
        if self._uses_vision_positions(pos_start) or not _fused_qsa_indexer_enabled():
            return False
        from mtplx.kernels.qsa_indexer_prepare import (
            qsa_indexer_prepare_supported,
        )

        return qsa_indexer_prepare_supported(
            values,
            norm_weight,
            self._inv_freq,
            expected_ndim=expected_ndim,
        )

    def _extend_pooled(self, cache: QSACache, total: int) -> Optional[mx.array]:
        if getattr(cache, "fixed_capacity", False):
            return self._extend_pooled_fixed(cache, total)
        nb_total = total // self.ratio
        nb_old = min(cache.pooled_len, nb_total)
        if nb_total > nb_old:
            fresh = cache.raw_keys[:, nb_old * self.ratio : nb_total * self.ratio, :]
            span_start = nb_old * self.ratio
            rope_delta = self._vision_rope_delta_for_span(span_start)
            if (
                cache.position_ids is None
                and (rope_delta == 0 or (rope_delta % self.ratio) == 0)
                and self._prepare_kernel_supported(
                    fresh,
                    self.k_layernorm.weight,
                    expected_ndim=3,
                    pos_start=span_start,
                )
            ):
                from mtplx.kernels.qsa_indexer_prepare import (
                    qsa_indexer_pool_keys_metal,
                )

                pooled = qsa_indexer_pool_keys_metal(
                    fresh,
                    self.k_layernorm.weight,
                    self._inv_freq,
                    block_start=nb_old + (rope_delta // self.ratio),
                    compress_ratio=self.ratio,
                    eps=self.rms_norm_eps,
                    attention_scaling=self._rope_attention_scaling,
                )
            else:
                pooled = self._pool_keys_eager(fresh, nb_old, nb_total, cache=cache)
            cache.write_pooled(pooled, nb_old, nb_total)
        if nb_total == 0:
            return None
        return cache.pooled[:, :nb_total, :]

    def _pooled_row_applies(self, cache, pooled: mx.array) -> bool:
        # The one-kernel pooled-key row reproduces the compiled update (its
        # rotation and sum spellings were matched against that lowering at
        # install), so it engages only inside a compiled step body.
        if not in_compiled_step_body():
            return False
        from mtplx.kernels import qsa_pooled_row

        return qsa_pooled_row.serves(self, pooled, cache.raw_keys)

    def _extend_pooled_fixed(self, cache: QSACache, total) -> mx.array:
        """Update only newly completed blocks in a fixed QSA bank.

        Verify width is static at trace time.  At the production M4/ratio-4
        shape at most one block completes, so this is one gather, one pooled
        projection, and one conditional fixed-shape slice update.

        A pooled key rotates at its block's FIRST token. For an image request
        that position is the block start plus the bank's rotary delta, which
        holds for every block that starts after the last image; a block that
        would start on an image row is kept off this lane at admission
        (``generation._qwen4_vision_compiled_verify_admission``). The block
        INDEX, the gather and the slice update stay on the logical offset.
        """
        step_rows = int(getattr(cache, "_last_write_rows", 1))
        nb_old = cache.offset // self.ratio
        max_new = max(1, (step_rows + self.ratio - 1) // self.ratio)
        pooled = cache.pooled
        pooled_capacity = int(pooled.shape[1])
        # (``_call_rows`` has already read ``cache.rope_offset`` strictly by
        # the time a forward gets here.)
        rope_delta = getattr(cache, "rope_delta", None)
        fused_row = self._pooled_row_applies(cache, pooled)
        partial_inplace = False
        if (
            in_compiled_step_body()
            and pooled_capacity >= max_new
            and step_rows > self.ratio
            and max_new > step_rows // self.ratio
        ):
            from mtplx.kernels import launch_cuts

            # Partial multi-block verify windows (e.g. M=6 at ratio=4: max_new=2,
            # floor(6/4)=1) always complete the first ``step_rows // ratio`` blocks
            # and leave at most one trailing slot (``nb_old + max_new - 1``)
            # incomplete (``>= total // ratio``) on low-phase offsets. Every QSA
            # reader masks ``block >= visible <= total // ratio`` to -inf, demotion
            # truncates ``pooled_len = offset // ratio``, and the next completing
            # step overwrites that slot before it can become visible. Writing all
            # ``max_new`` rows unconditionally skips reading ``pooled`` so MLX
            # donates the bank in place (dropping the per-layer full-bank copy and
            # ``total // ratio`` divide: -20 launches across 10 QSA layers at M=6,
            # Class A bit-exact on every visible/committed block).
            partial_inplace = launch_cuts.serves("qsa_pooled_inplace")
        if fused_row and pooled_capacity >= max_new:
            # Fuse all ``max_new`` candidate blocks into ONE qsa_pooled_row
            # dispatch (grid y = max_new) and ONE slice_update, saving 6
            # launches/layer per extra block (-60 at M=8, -180 at M=16 across
            # 10 QSA layers).  When all ``max_new`` blocks can be written
            # unconditionally (multiples of ratio or ``partial_inplace``), the
            # kernel skips reading ``pooled`` and MLX writes in place without
            # copying the bank or emitting the unused ``total // ratio`` divide.
            from mtplx.kernels import launch_cuts, qsa_pooled_row

            all_certain = (
                (max_new <= step_rows // self.ratio or partial_inplace)
                and launch_cuts.serves("qsa_pooled_inplace")
            )
            if all_certain:
                launch_cuts.engaged("qsa_pooled_inplace")
            nb_total_arg = None if all_certain else (total // self.ratio)
            safe_base = mx.minimum(
                nb_old, mx.array(pooled_capacity - max_new, dtype=nb_old.dtype)
            )
            merged = qsa_pooled_row.pooled_row(
                cache.raw_keys,
                pooled,
                nb_old,
                nb_total_arg,
                rope_delta,
                self.k_layernorm.weight,
                self._inv_freq,
                ratio=self.ratio,
                eps=self.k_layernorm.eps,
                amplitude=self._rope_attention_scaling,
                always=all_certain,
                num_blocks=max_new,
            )
            qsa_pooled_row.note_engaged()
            pooled = mx.slice_update(pooled, merged, safe_base, axes=(1,))
            cache.pooled = pooled
            return pooled
        nb_total = None if partial_inplace else (total // self.ratio)
        safe_base_loop = (
            mx.minimum(nb_old, mx.array(pooled_capacity - max_new, dtype=nb_old.dtype))
            if partial_inplace
            else None
        )
        for rel in range(max_new):
            block = nb_old + rel
            safe_block = (
                safe_base_loop + rel
                if safe_base_loop is not None
                else mx.minimum(
                    block, mx.array(pooled_capacity - 1, dtype=block.dtype)
                )
            )
            if fused_row:
                # Tiny degenerate bank (pooled_capacity < max_new): per-block fused fallback.
                from mtplx.kernels import launch_cuts, qsa_pooled_row

                certain = rel < step_rows // self.ratio and launch_cuts.serves(
                    "qsa_pooled_inplace"
                )
                if certain:
                    launch_cuts.engaged("qsa_pooled_inplace")
                merged = qsa_pooled_row.pooled_row(
                    cache.raw_keys,
                    pooled,
                    block,
                    nb_total,
                    rope_delta,
                    self.k_layernorm.weight,
                    self._inv_freq,
                    ratio=self.ratio,
                    eps=self.k_layernorm.eps,
                    amplitude=self._rope_attention_scaling,
                    always=certain,
                )
                qsa_pooled_row.note_engaged()
                pooled = mx.slice_update(pooled, merged, safe_block, axes=(1,))
                continue
            start = safe_block * self.ratio
            fresh = mx.slice(
                cache.raw_keys,
                start,
                axes=(1,),
                slice_size=(1, self.ratio, self.head_dim),
            )
            fresh = fresh.reshape(1, 1, self.ratio, self.head_dim)
            candidate = mx.mean(fresh.astype(mx.float32), axis=2).astype(fresh.dtype)
            candidate = self.k_layernorm(candidate)
            starts = safe_block.reshape(1).astype(mx.int32) * self.ratio
            if rope_delta is not None:
                starts = starts + rope_delta
            if qwen4_opdiet_enabled("rope"):
                cos, sin = _rope_cos_sin_half(
                    starts,
                    self._inv_freq,
                    self._rope_attention_scaling,
                )
                candidate = _apply_partial_rope_half(
                    candidate[:, :, None, :], cos, sin
                )[:, :, 0, :]
            else:
                cos, sin = _rope_cos_sin(
                    starts,
                    self._inv_freq,
                    self._rope_attention_scaling,
                )
                candidate = _apply_partial_rope(
                    candidate[:, :, None, :], cos, sin
                )[:, :, 0, :]
            if partial_inplace:
                pooled = mx.slice_update(
                    pooled, candidate.astype(pooled.dtype), safe_block, axes=(1,)
                )
            elif qwen4_opdiet_enabled("bank"):
                # One conditional pass over the bank instead of two, and that
                # pass stays a CONTIGUOUS copy.
                #
                # The stock pair rewrites the whole fixed bank twice to store
                # one block row: mx.slice_update copies it (the leaf is held
                # by the caller, so MLX cannot donate it) and mx.where then
                # reads both copies to pick one. Resolving the condition on
                # the touched ROW instead leaves exactly one full-bank pass --
                # the slice_update copy -- and makes the conditional work
                # head_dim wide instead of capacity x head_dim.
                #
                # Selecting over the whole bank on a row-id mask also removes
                # a pass, and measured -20% against stock; but both of its
                # operands broadcast, so MLX emits a general (strided) select
                # whose per-element index arithmetic gives most of the win
                # back. This spelling measured -49%
                # (the PR #391 harness micro_opdiet.py, compiled lane, 2026-09-01:
                # 0.492 -> 0.392 -> 0.253 ms per 12 QSA layers), which is why
                # it ships despite issuing MORE dispatches than either.
                #
                # mx.slice_update casts the update to the bank dtype; mx.where
                # would PROMOTE instead. Cast first so the two spellings agree
                # even when a caller's norm weights widen the candidate (a
                # no-op, and free, whenever they already match).
                old_row = mx.slice(
                    pooled,
                    safe_block,
                    axes=(1,),
                    slice_size=(1, 1, pooled.shape[2]),
                )
                merged = mx.where(
                    nb_total > block, candidate.astype(pooled.dtype), old_row
                )
                pooled = mx.slice_update(pooled, merged, safe_block, axes=(1,))
            else:
                updated = mx.slice_update(pooled, candidate, safe_block, axes=(1,))
                pooled = mx.where(nb_total > block, updated, pooled)
        cache.pooled = pooled
        return pooled

    def _tiled_topk(
        self,
        q: mx.array,
        pooled_t: mx.array,
        nb_q: mx.array,
        blk: mx.array,
        neg: mx.array,
        k_eff: int,
        nb_total: int,
        tile: int,
    ) -> mx.array:
        """Per-tile scoring + top-k; concatenated [S, k_eff] indices.

        Row math is identical to the whole-chunk path (each row's dot,
        relu-sum, validity mask, tie-break and top-k involve no other row);
        the per-tile mx.eval is the point — it retires each tile's fp32
        score intermediates before the next tile is built, so the live
        transient is bounded by ONE tile instead of the whole chunk."""
        parts = []
        S = q.shape[1]
        tie = blk.astype(mx.float32)[None, :] * 1e-12
        for s0 in range(0, S, tile):
            s1 = min(s0 + tile, S)
            sc = mx.matmul(q[:, s0:s1].astype(mx.float32), pooled_t)
            sc = mx.maximum(sc, 0.0).sum(axis=2) / self._score_divisor()
            sc = sc[0]  # [s1-s0, nb]
            valid_t = blk[None, :] < nb_q[s0:s1, None]
            masked_t = mx.where(valid_t, sc, neg) - tie
            top_t = mx.argpartition(masked_t, kth=nb_total - k_eff, axis=-1)[
                :, nb_total - k_eff :
            ]
            mx.eval(top_t)
            # Each settled tile is owner progress; a 100k+ sparse prefill
            # otherwise looks frozen to the stream stall watchdog (#448).
            _owner_progress_tick()
            parts.append(top_t)
        return mx.concatenate(parts, axis=0)

    def _verify_select_fused(
        self,
        q: mx.array,
        pos_start,
        cache,
        pooled: mx.array,
        nb_total: int,
        k_eff: int,
        tile: int,
    ):
        """A fixed bank's selection in fused Metal kernels around top-k
        (mtplx.kernels.qsa_verify_select); None keeps the stock chain below.

        Below ``_QSA_POOLED_DIRECT_MIN_BLOCKS`` (4,096 blocks = 16K tokens),
        keeps the two-kernel ``block_scores`` + ``dense_mask``/``token_lists``
        chain around the score GEMM and ``argpartition``. At ``>= 4,096`` blocks
        (16K..1M tokens), bypasses ``cache.pooled_f32_view(nb_total)`` entirely
        via BF16/FP16-direct ``pooled_block_scores`` + hierarchical
        ``block_topk_select`` + ``dense_mask_for_context`` / ``token_lists``
        (5.12x DRAM cut, safe past 1M context and inside ``mx.compile``).
        """

        from mtplx.kernels import qsa_verify_select

        if not in_compiled_step_body():
            # The kernels spell the division and the tie-break the way the
            # compiled graph's fused kernels evaluate them; an eager call has
            # the library's standalone kernels as its parent.
            return None
        S = int(q.shape[1])
        rows_gather = (
            (
                S > 1
                and bool(getattr(cache, "fixed_rows_gather", False))
            )
            or (
                getattr(cache, "kv_i8", None) is not None
                and 1 <= S <= _qsa_gather_max_rows()
            )
        ) and not (0 < tile < S)
        min_direct_blocks = _qsa_pooled_direct_min_blocks()
        if (
            not (os.environ.get("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS") or "").strip()
            and pooled is not None
            and qsa_verify_select.pooled_nax_auto_active(
                q, pooled, nb=nb_total, check_device=False
            )
        ):
            min_direct_blocks = min(
                min_direct_blocks, qsa_verify_select._POOLED_NAX_MIN_BLOCKS_SMODE
            )
        use_pooled_direct = (
            _qsa_pooled_direct_enabled()
            and int(nb_total) >= min_direct_blocks
            and pooled is not None
            and pooled.ndim == 3
            and int(pooled.shape[0]) == 1
            and int(pooled.shape[1]) >= int(nb_total)
            and _is_gpu_metal_context()
        )
        if not qsa_verify_select.serves(
            self,
            S,
            nb_total,
            dense=(not rows_gather and not use_pooled_direct),
        ):
            return None
        if not rows_gather and int(cache.raw_keys.shape[1]) != nb_total * self.ratio:
            return None

        if use_pooled_direct:
            # Skip cache.pooled_f32_view(nb_total) completely: read BF16/FP16
            # pooled blocks directly, skip invisible blocks >= max_visible,
            # and select top-k hierarchically without a 262K global merge sort.
            masked = qsa_verify_select.pooled_block_scores(
                q,
                pooled,
                pos_start,
                self._score_divisor(),
                ratio=self.ratio,
                nb=nb_total,
            )
            if rows_gather:
                from mtplx.kernels import qsa_block_topk

                scores_2d = masked.reshape(S, nb_total)
                if k_eff == self.block_topk and qsa_block_topk.serves(scores_2d, k_eff):
                    part = qsa_block_topk.last_k(scores_2d, k_eff)
                else:
                    part = qsa_verify_select.block_topk_select(masked, k_eff)
                qsa_verify_select.note_engaged(S, "rows-gather")
                token_idx, token_ok = qsa_verify_select.token_lists(
                    part, pos_start, ratio=self.ratio, topk=self.block_topk
                )
                return ("gather_rows", token_idx, token_ok)
            part = qsa_verify_select.block_topk_select(masked, k_eff)
            qsa_verify_select.note_engaged(S, "dense")
            return qsa_verify_select.dense_mask_for_context(
                part,
                pos_start,
                ratio=self.ratio,
                topk=self.block_topk,
                total_blocks=nb_total,
            )

        pooled_t = cache.pooled_f32_view(nb_total)  # [1,1,D,nb]
        raw = mx.matmul(q.astype(mx.float32), pooled_t)  # [1, S, H, nb]
        masked = qsa_verify_select.block_scores(
            raw,
            pos_start,
            self._score_divisor(),
            ratio=self.ratio,
            topk=self.block_topk,
        )
        if rows_gather:
            from mtplx.kernels import qsa_block_topk

            # Launch cut qsa_block_topk: the token lists read only the last
            # k_eff columns of the sort; a long bank gets them from the
            # library's block sort and one rank launch (same columns, same
            # order) instead of the full merge sort.
            scores_2d = masked.reshape(S, nb_total)
            if k_eff == self.block_topk and qsa_block_topk.serves(scores_2d, k_eff):
                part = qsa_block_topk.last_k(scores_2d, k_eff)
            else:
                part = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)
            qsa_verify_select.note_engaged(S, "rows-gather")
            token_idx, token_ok = qsa_verify_select.token_lists(
                part, pos_start, ratio=self.ratio, topk=self.block_topk
            )
            return ("gather_rows", token_idx, token_ok)
        part = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)
        qsa_verify_select.note_engaged(S, "dense")
        return qsa_verify_select.dense_mask(
            part, pos_start, ratio=self.ratio, topk=self.block_topk
        )

    def _select_eager(
        self,
        q: mx.array,
        pos_start: int,
        cache: QSACache,
        pooled: mx.array,
        total: int,
    ):
        """Stock MLX selector kept as the correctness oracle and kill-switch."""

        S = q.shape[1]
        nb_total = pooled.shape[1]
        # Fixed compiled-verify bank (PR #391 step 2): ``pos_start``/``total``
        # are graph tensors, so every host comparison on them is skipped and
        # the lane decisions come from the bank's promotion-time flags.
        fixed_capacity = bool(getattr(cache, "fixed_capacity", False))
        k_eff = min(self.block_topk, nb_total)
        tile = _qsa_score_tile_rows()
        if fixed_capacity:
            fused = self._verify_select_fused(
                q, pos_start, cache, pooled, nb_total, k_eff, tile
            )
            if fused is not None:
                return fused

        qpos = pos_start + mx.arange(S, dtype=mx.int32)  # abs position
        nb_q = (qpos + 1) // self.ratio  # complete blocks visible per query [S]
        blk = mx.arange(nb_total, dtype=mx.int32)
        valid = blk[None, :] < nb_q[:, None]  # [S, nb]
        neg = mx.array(-mx.inf, dtype=mx.float32)

        use_pooled_direct = (
            _qsa_pooled_direct_enabled()
            and int(nb_total) >= _qsa_pooled_direct_min_blocks()
            and 1 <= int(S) <= 32
            and not (0 < tile < S)
            and pooled is not None
            and pooled.ndim == 3
            and int(pooled.shape[0]) == 1
            and int(pooled.shape[1]) >= int(nb_total)
            and _is_gpu_metal_context()
        )
        if use_pooled_direct:
            from mtplx.kernels import qsa_verify_select

            # Skip cache.pooled_f32_view(nb_total) at >= 16K context (5.12x DRAM cut).
            masked_scores = qsa_verify_select.pooled_block_scores(
                q,
                pooled,
                pos_start,
                self._score_divisor(),
                ratio=self.ratio,
                nb=nb_total,
            )
            top_idx = qsa_verify_select.block_topk_select(masked_scores, k_eff)
        else:
            # Cached fp32-transposed pooled view: same values as the old per-call
            # astype+swapaxes of the whole table (astype of the same bf16 blocks
            # -> bit-identical scores), without re-materializing 33.5 MB per
            # layer per token at 262K (#393).
            pooled_t = cache.pooled_f32_view(nb_total)  # [1,1,D,nb]
            if S > 1 and not fixed_capacity and 0 < tile < S:
                # Tiled scoring (see _qsa_score_tile_rows): bounds the live fp32
                # score transient at one tile; per-row selection math identical.
                top_idx = self._tiled_topk(
                    q, pooled_t, nb_q, blk, neg, k_eff, nb_total, tile
                )
            else:
                scores = mx.matmul(q.astype(mx.float32), pooled_t)  # [1,S,H,nb]
                scores = (
                    mx.maximum(scores, 0.0).sum(axis=2) / self._score_divisor()
                )
                scores = scores[0]  # [S, nb]
                masked_scores = mx.where(valid, scores, neg)
                # torch.topk tie-break (lowest index wins). Exact ties are
                # common: a block whose every head-dot is negative relu-scores
                # exactly 0.0.
                masked_scores = masked_scores - blk.astype(mx.float32)[None, :] * 1e-12
                top_idx = mx.argpartition(masked_scores, kth=nb_total - k_eff, axis=-1)[
                    :, nb_total - k_eff :
                ]

        if S > 1 and not fixed_capacity and _qsa_large_prefill_enabled(S, total):
            # Preserve the eager score/top-k expression as an independently
            # selectable oracle while handing attention the compact block set.
            # IDs are chronological so the online-softmax consumer has a
            # deterministic traversal; validity distinguishes the padded
            # top-k slots on early rows whose complete prefix has < K blocks.
            block_ids = mx.sort(top_idx.astype(mx.int32), axis=-1)
            block_valid = mx.take_along_axis(
                valid,
                block_ids.astype(mx.int64),
                axis=-1,
            )
            block_ids = mx.where(
                block_valid,
                block_ids,
                mx.array(0, dtype=mx.int32),
            )
            _qsa_prefill_count("eager_selector")
            return ("flash_prefill", block_ids, block_valid)

        if (
            S == 1
            and not fixed_capacity
            and _QSA_DRAFT_ROWS.get()
            and not _qsa_flash_enabled()
            and not _qsa_gather_decode_enabled()
        ):
            # Launch cut qsa_draft_rows, asked for by the caller: the same
            # selection, handed over as blocks instead of a mask. One row's
            # complete blocks are all valid here (the selection runs past the
            # budget only), so the visible rows are the chosen blocks' rows and
            # the open tail: what the mask below would hold.
            blk_ids = mx.sort(top_idx[0].astype(mx.int32))
            tail_start = ((pos_start + 1) // self.ratio) * self.ratio
            return ("draft_rows", blk_ids, tail_start)

        selected = mx.zeros((S, nb_total), dtype=mx.bool_)
        selected = mx.put_along_axis(
            selected, top_idx.astype(mx.int64), mx.array(True), axis=-1
        )
        selected = selected & valid  # -inf padding rows never select

        packed_kv_i8 = getattr(cache, "kv_i8", None) is not None
        if (
            S == 1
            and not fixed_capacity
            and (_qsa_flash_enabled() or packed_kv_i8)
        ):
            # Flash-skip lane (MTPLX_QSA_FLASH): hand attention the sorted
            # selected BLOCK ids + host-side tail bounds; the block-sparse
            # flash kernel iterates exactly that visible set in place — no
            # dense mask staged, no gathered copies (both measured slower:
            # dense = full-context reads, gather = -5.25% from two
            # materialized copies per layer per token, d6171d2c).
            _qsa_prefill_count("decode_flash_skip")
            blk_idx = mx.sort(top_idx[0].astype(mx.int32))
            tail_start = ((pos_start + 1) // self.ratio) * self.ratio
            return ("flash", blk_idx, tail_start)

        if (
            S == 1
            and not fixed_capacity
            and _qsa_gather_decode_enabled()
        ):
            # Decode gather lane (MTPLX_QSA_GATHER_DECODE, dormant opt-in —
            # FALSIFIED d6171d2c, clean A/B/A -5.25% at 22.9k, so the
            # rows-gather family default must never arm it): return the
            # selected TOKEN INDICES instead of a dense [T] mask so
            # attention reads only budget+tail keys/values. Every returned
            # token is visible by construction (complete selected blocks
            # are < the tail start; the tail runs to the current position),
            # so the gathered SDPA needs no mask — identical math to the
            # masked dense product over the same visible set.
            blk_idx = mx.sort(top_idx[0].astype(mx.int32))
            tok_from_blocks = (
                blk_idx[:, None] * self.ratio + mx.arange(self.ratio, dtype=mx.int32)
            ).reshape(-1)
            # Host-side int (no .item() sync — a per-layer eval would stall
            # the AR pipeline): for the single decode row qpos == pos_start,
            # so the visible-complete-block count is (pos_start+1) // ratio.
            _qsa_prefill_count("decode_gather")
            tail_start = ((pos_start + 1) // self.ratio) * self.ratio
            tail_ids = mx.arange(tail_start, total, dtype=mx.int32)
            return mx.concatenate([tok_from_blocks, tail_ids])

        rows_gather = (
            # The fixed bank decided its lane once at promotion (host ints);
            # inside the trace ``total`` is a tensor and must not be compared.
            (
                bool(getattr(cache, "fixed_rows_gather", False))
                or (getattr(cache, "kv_i8", None) is not None and S <= _qsa_gather_max_rows())
            )
            if fixed_capacity
            else (
                _qsa_gather_enabled()
                and S <= _qsa_gather_max_rows()
                and total >= _qsa_gather_min_context()
            )
        )
        if (
            (S > 1 or (fixed_capacity and getattr(cache, "kv_i8", None) is not None))
            and not (0 < tile < S)  # tiled branch produced no top_idx
            and rows_gather
        ):
            # Rows-gather lane (MTPLX_QSA_GATHER at S>1), adapting the
            # per-query gather + GQA-broadcast attention from community PR
            # #380 by @maceip. Every S>1 forward previously staged a dense
            # [S, T] bool mask and read the FULL KV through fused SDPA in
            # each of the 12 QSA layers, an O(T)-per-round chain that grows
            # with the generation. Here each row hands attention its own
            # token list instead: k_eff selected blocks plus its visible
            # tail, padded to one constant width (k_eff*ratio + ratio) so
            # gather shapes stay stable across the whole generation.
            # Selected blocks are complete blocks strictly below each row's
            # tail start, so the lists never double-count a token; invalid
            # slots carry valid=False and are re-pointed at token 0 for the
            # take.
            blk_ok = mx.take_along_axis(valid, top_idx.astype(mx.int64), axis=-1)
            tok_blocks = (
                top_idx.astype(mx.int32)[:, :, None] * self.ratio
                + mx.arange(self.ratio, dtype=mx.int32)
            ).reshape(S, -1)
            blocks_ok = mx.repeat(blk_ok, self.ratio, axis=1)
            tail_tok = nb_q[:, None] * self.ratio + mx.arange(
                self.ratio, dtype=mx.int32
            )
            tail_ok = tail_tok <= qpos[:, None]
            token_idx = mx.concatenate([tok_blocks, tail_tok], axis=1)
            token_ok = mx.concatenate([blocks_ok, tail_ok], axis=1)
            token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
            return ("gather_rows", token_idx, token_ok)

        if not fixed_capacity and packed_kv_i8 and S > 1:
            # Packed sym-INT8 warm suffix past the selection budget: hand
            # attention compact per-row block selections so the tiled INT8
            # consumer runs directly instead of expanding a dense [S, T] mask
            # and dequantizing the entire prefix history.
            block_ids = mx.sort(top_idx.astype(mx.int32), axis=-1)
            block_valid = mx.take_along_axis(
                valid,
                block_ids.astype(mx.int64),
                axis=-1,
            )
            block_ids = mx.where(
                block_valid,
                block_ids,
                mx.array(0, dtype=mx.int32),
            )
            _qsa_prefill_count("eager_selector")
            return ("flash_prefill", block_ids, block_valid)

        # Blocks -> tokens, plus the visible tail, intersected with causal.
        if S == 1:
            _qsa_prefill_count("decode_dense_mask")
        if use_pooled_direct:
            from mtplx.kernels import qsa_verify_select

            mask = qsa_verify_select.dense_mask_for_context(
                top_idx,
                pos_start,
                ratio=self.ratio,
                topk=self.block_topk,
                total_blocks=nb_total,
            )
            if not fixed_capacity and nb_total * self.ratio < total:
                extra_tpos = mx.arange(nb_total * self.ratio, total, dtype=mx.int32)
                extra_tail = (extra_tpos[None, :] >= (nb_q[:, None] * self.ratio)) & (
                    extra_tpos[None, :] <= qpos[:, None]
                )
                mask = mx.concatenate([mask, extra_tail[None, None, :, :]], axis=-1)
            return mask
        tok_sel = mx.repeat(selected, self.ratio, axis=1)
        if fixed_capacity:
            # Fixed bank: the mask spans the static raw-key capacity so the
            # compiled graph keeps one shape; ``causal`` below hides every
            # column past the live frontier, so the math matches the stock
            # mask over the visible set.
            mask_width = int(pooled.shape[1]) * self.ratio
        else:
            if nb_total * self.ratio < total:
                pad = mx.zeros((S, total - nb_total * self.ratio), dtype=mx.bool_)
                tok_sel = mx.concatenate([tok_sel, pad], axis=1)
            mask_width = total
        tpos = mx.arange(mask_width, dtype=mx.int32)
        tail = tpos[None, :] >= (nb_q[:, None] * self.ratio)
        causal = tpos[None, :] <= qpos[:, None]
        mask = (tok_sel | tail) & causal
        return mask[None, None]

    def _fused_selector_supported(self, q: mx.array, pooled: mx.array) -> bool:
        """Static fail-closed eligibility; kernel failures remain visible."""

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return False
        supported_dtypes = (mx.float16, mx.bfloat16, mx.float32)
        if q.dtype not in supported_dtypes or pooled.dtype not in supported_dtypes:
            return False
        if q.ndim != 4 or pooled.ndim != 3:
            return False
        if q.shape[0] != 1 or pooled.shape[0] != 1:
            return False
        if q.shape[1] <= 0 or q.shape[2] <= 0 or q.shape[3] <= 0:
            return False
        if pooled.shape[1] <= 0 or pooled.shape[2] != q.shape[3]:
            return False
        if not (1 <= self.block_topk <= 512) or self.ratio <= 0:
            return False
        if q.dtype == mx.float32 or pooled.dtype == mx.float32:
            from mtplx.kernels.qsa_indexer_select import (
                qsa_indexer_select_nax_available,
            )

            if not qsa_indexer_select_nax_available():
                return False
        return True

    def _prefill_selector_supported(self, q: mx.array, pooled: mx.array) -> bool:
        """Fail-closed eligibility for the vectorized large-S selector."""

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return False
        supported_dtypes = (mx.float16, mx.bfloat16, mx.float32)
        if q.dtype not in supported_dtypes or pooled.dtype not in supported_dtypes:
            return False
        if q.ndim != 4 or pooled.ndim != 3:
            return False
        if int(q.shape[0]) != 1 or int(pooled.shape[0]) != 1:
            return False
        if int(q.shape[1]) <= 1 or int(q.shape[2]) <= 0 or int(q.shape[3]) <= 0:
            return False
        if int(pooled.shape[1]) <= 0 or int(pooled.shape[2]) != int(q.shape[3]):
            return False
        return 1 <= self.block_topk <= 1024 and self.ratio > 0

    def _fused_query_chunk_rows(self, rows: int, backing_blocks: int) -> int:
        scratch_per_row = max(1, int(backing_blocks)) * 4
        return min(
            int(rows),
            max(1, self._fused_score_scratch_bytes // scratch_per_row),
        )

    def _select_fused(
        self,
        q: mx.array,
        pos_start: int,
        pooled_backing: mx.array,
        logical_blocks: int,
        total: int,
        mode: str,
    ):
        """Dispatch the selector, chunking query rows but never history."""

        from mtplx.kernels.qsa_indexer_select import (
            qsa_indexer_select_blocks_metal,
            qsa_indexer_select_dense_mask_metal,
            qsa_indexer_select_row_tokens_metal,
        )

        rows = int(q.shape[1])
        chunk_rows = self._fused_query_chunk_rows(rows, pooled_backing.shape[1])
        # Keep the custom-kernel output specialization stable while a pooled
        # cache allocation remains in place. A logical prefix can occupy all
        # backing blocks and still have up to ratio-1 visible tail tokens, so
        # one extra ratio-sized block is the smallest safe capacity.
        dense_output_capacity = (
            (int(pooled_backing.shape[1]) + 1) * self.ratio
            if mode == "dense_mask"
            else None
        )
        chunks = []
        for row_start in range(0, rows, chunk_rows):
            q_chunk = q[:, row_start : row_start + chunk_rows]
            kwargs = {
                "pos_start": pos_start + row_start,
                "total_tokens": total,
                "block_topk": self.block_topk,
                "compress_ratio": self.ratio,
                "logical_blocks": logical_blocks,
            }
            if mode == "blocks":
                chunk = qsa_indexer_select_blocks_metal(
                    q_chunk, pooled_backing, **kwargs
                )
            elif mode == "row_tokens":
                chunk = qsa_indexer_select_row_tokens_metal(
                    q_chunk, pooled_backing, **kwargs
                )
            elif mode == "dense_mask":
                chunk = qsa_indexer_select_dense_mask_metal(
                    q_chunk,
                    pooled_backing,
                    output_total_tokens=dense_output_capacity,
                    **kwargs,
                )
            else:
                raise ValueError(f"unknown fused QSA selector mode {mode!r}")
            chunks.append(chunk)

        if mode == "dense_mask":
            mask = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
            return mask[..., :total]
        if len(chunks) == 1:
            return chunks[0]
        return tuple(
            mx.concatenate([chunk[leaf] for chunk in chunks], axis=0)
            for leaf in range(len(chunks[0]))
        )

    def _verify_glue_rope_idx(self) -> bool:
        """True when ``MTPLX_QWEN4_VERIFY_GLUE``'s ``qsa_rope_idx`` serves.

        Host-only, and read from the verdict the install probe recorded at
        model build outside any trace, so two traces of the same compiled
        verify graph cannot disagree about which preparation they contain.
        A False here is routing (the item is not armed, or its probe
        disabled it); a contract miss raised at install and never gets here.
        """

        if not qwen4_verify_glue_enabled("qsa_rope_idx"):
            return False
        from mtplx import qwen4_verify_glue as _glue

        if not _glue.qsa_rope_idx_installed():
            return False
        _glue.note_prep_call()
        return True

    def _prepare_queries_m4(
        self, q: mx.array, pos_start, *, float32_out: bool = False
    ) -> mx.array:
        """RMSNorm + partial RoPE in one dispatch, instead of twelve.

        This is the SHIPPED ``qsa_indexer_prepare_queries_metal``, whose
        bit-exactness against ``_prepare_queries_eager`` is pinned for
        bf16/f16 in tests/test_qsa_indexer_prepare_metal.py.  The fixed lane
        skipped it only because ``_prepare_queries`` gates on
        MTPLX_QSA_FUSED_INDEXER; the kernel itself already accepts a tensor
        ``pos_start``, which is exactly what a tensor-offset cache needs.
        """

        from mtplx.kernels.qsa_indexer_prepare import (
            qsa_indexer_prepare_queries_metal,
        )

        return qsa_indexer_prepare_queries_metal(
            q,
            self.q_layernorm.weight,
            self._inv_freq,
            pos_start=pos_start,
            eps=self.rms_norm_eps,
            attention_scaling=self._rope_attention_scaling,
            float32_out=float32_out,
        )

    def _prepare_queries_eager(self, q: mx.array, pos_start: int) -> mx.array:
        """Stock query preparation kept as the numeric oracle.

        Reads the request context: inside an image request's scope the
        queries rotate at the request's table positions. Stock caches only;
        the fixed lane calls ``_prepare_queries_plain`` directly.
        """

        if self._uses_vision_positions(pos_start):
            q = self.q_layernorm(q)
            positions = pos_start + mx.arange(q.shape[1], dtype=mx.int32)
            cos, sin = _vision_position_cos_sin(
                positions, self._inv_freq, self._mrope_axes, self._rope_attention_scaling,
            )
            return _apply_partial_rope(q, cos, sin)
        rope_start = pos_start + self._vision_rope_delta_for_span(pos_start)
        return self._prepare_queries_plain(q, rope_start)

    def _prepare_queries_plain(self, q: mx.array, pos_start) -> mx.array:
        """RMSNorm and partial RoPE at ``pos_start + row``. Reads no context.

        The fixed compiled-verify lane rotates at its bank's own origin
        (``TensorOffsetQSACache.rope_offset``) and must never read
        ``vision_rope_state()``: inside a verify trace that read would bake
        one request's table or delta into a graph every request replays.
        This is the text arithmetic of ``_prepare_queries_eager``, unchanged,
        with that read left out.
        """

        q = self.q_layernorm(q)
        if qwen4_opdiet_enabled("rope"):
            cos, sin = _shared_rope_cos_sin_half(
                pos_start,
                int(q.shape[1]),
                self._inv_freq,
                self._rope_attention_scaling,
            )
            return _apply_partial_rope_half(q, cos, sin)
        positions = pos_start + mx.arange(q.shape[1], dtype=mx.int32)
        cos, sin = _rope_cos_sin(
            positions,
            self._inv_freq,
            self._rope_attention_scaling,
        )
        return _apply_partial_rope(q, cos, sin)

    def _prepare_queries(self, q: mx.array, pos_start: int) -> mx.array:
        if not self._prepare_kernel_supported(
            q,
            self.q_layernorm.weight,
            expected_ndim=4,
            pos_start=pos_start,
        ):
            return self._prepare_queries_eager(q, pos_start)

        from mtplx.kernels.qsa_indexer_prepare import (
            qsa_indexer_prepare_queries_metal,
        )

        rope_start = pos_start + self._vision_rope_delta_for_span(pos_start)
        return qsa_indexer_prepare_queries_metal(
            q,
            self.q_layernorm.weight,
            self._inv_freq,
            pos_start=rope_start,
            eps=self.rms_norm_eps,
            attention_scaling=self._rope_attention_scaling,
        )

    def _compiled_mode(
        self,
        *,
        decode: bool,
        rows: int,
        total: int,
        last_nb: int,
        packed_kv_i8: bool = False,
    ) -> str:
        """Choose one fixed-shape graph/output contract on the host."""

        if _active_mtp_attention_window(int(total), int(rows)) is not None:
            # Ultra-long (> 128K) MTP draft window: maintain raw/pooled cache
            # state inside the compiled graph and skip O(T) block scoring.
            return "update_only"
        if last_nb <= self.block_topk:
            # Cache maintenance still belongs to the captured indexer even
            # while sparse selection is mathematically the dense causal mask.
            return "update_only"
        if decode and _qsa_flash_enabled():
            return "blocks"
        if not decode and _qsa_large_prefill_enabled(rows, total):
            return "prefill_blocks"
        if (
            not decode
            and _qsa_gather_enabled()
            and rows <= _qsa_gather_max_rows()
            and total >= _qsa_gather_min_context()
        ):
            return "row_tokens"
        if packed_kv_i8:
            return "blocks" if decode else "prefill_blocks"
        return "dense_mask"

    def _projection_output_matches_dtype(self, dtype: mx.Dtype) -> bool:
        """Fail closed when a hidden-source projection may promote dtype."""

        projection = getattr(self, "index_qk_proj", None)
        if projection is None or not callable(projection):
            return False
        weight = getattr(projection, "weight", None)
        if not isinstance(weight, mx.array):
            return False
        expected_width = (self.n_heads + self.kv_heads) * self.head_dim
        if weight.ndim != 2 or int(weight.shape[0]) != expected_width:
            return False

        # QuantizedLinear's U32 packed weight does not determine the output
        # dtype; its scales/biases do.  Dense Linear uses weight dtype.
        scales = getattr(projection, "scales", None)
        if isinstance(scales, mx.array):
            if scales.dtype != dtype:
                return False
            biases = getattr(projection, "biases", None)
            return not isinstance(biases, mx.array) or biases.dtype == dtype
        return weight.dtype == dtype

    def _compiled_route_supported(
        self,
        source: mx.array,
        cache: QSACache,
        *,
        pos_start: int,
        qk_rows_supplied: bool,
        decode: bool,
        mode: str,
    ) -> bool:
        """Static eligibility check; dispatched graph failures are not hidden."""

        if (
            self._uses_vision_positions(pos_start)
            or self._vision_rope_delta_for_span(pos_start) != 0
            or not (_fused_qsa_indexer_enabled() and _compiled_qsa_indexer_enabled())
        ):
            return False
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return False
        if source.ndim != 3 or int(source.shape[0]) != 1:
            return False
        if int(source.shape[1]) <= 0 or self.kv_heads != 1:
            return False
        rows = int(source.shape[1])
        # Capturing cache maintenance at the dense==sparse boundary created a
        # fresh graph per layer/capacity bucket without doing any selection.
        # Keep prefill update-only work eager; decode retains its established
        # compiled cache lane.
        if (
            not decode
            and mode == "update_only"
            and current_attention_phase() == "prefill"
        ):
            return False
        # Never send a matrix-shaped prefill through the legacy
        # one-threadgroup-per-row scorer.  The dedicated mode is captured only
        # at the canonical chunk width; arbitrary suffix tails use the same
        # Metal prefill selector outside mx.compile, avoiding a new trace for
        # every tail shape.
        if (
            not decode
            and rows >= _qsa_prefill_min_rows()
            and (
                mode not in ("prefill_blocks", "update_only")
                or rows not in _qsa_prefill_compile_row_set()
            )
        ):
            return False
        if cache.ratio != self.ratio or pos_start != cache.offset:
            return False
        supported_dtypes = (mx.float16, mx.bfloat16, mx.float32)
        if source.dtype not in supported_dtypes:
            return False
        from mtplx.kernels.qsa_indexer_prepare import (
            qsa_indexer_prepare_head_dim_supported,
        )

        if not qsa_indexer_prepare_head_dim_supported(self.head_dim):
            return False
        rotary_dim = 2 * int(self._inv_freq.shape[0])
        if (
            self._inv_freq.ndim != 1
            or self._inv_freq.dtype != mx.float32
            or rotary_dim <= 0
            or rotary_dim > self.head_dim
            or rotary_dim % 2
        ):
            return False
        max_topk = 1024 if mode == "prefill_blocks" else 512
        if not (1 <= self.block_topk <= max_topk) or self.ratio <= 0:
            return False
        if self.q_layernorm.weight.dtype != source.dtype:
            return False
        if self.k_layernorm.weight.dtype != source.dtype:
            return False
        if tuple(self.q_layernorm.weight.shape) != (self.head_dim,):
            return False
        if tuple(self.k_layernorm.weight.shape) != (self.head_dim,):
            return False

        if qk_rows_supplied:
            expected_width = (self.n_heads + self.kv_heads) * self.head_dim
            if int(source.shape[2]) != expected_width:
                return False
        elif not self._projection_output_matches_dtype(source.dtype):
            return False

        for backing in (cache.raw_keys, cache.pooled):
            if backing is None:
                continue
            if (
                backing.ndim != 3
                or int(backing.shape[0]) != 1
                or int(backing.shape[2]) != self.head_dim
                or backing.dtype != source.dtype
            ):
                return False
        if pos_start > 0 and (
            cache.raw_keys is None or int(cache.raw_keys.shape[1]) < pos_start
        ):
            return False
        if cache.pooled is None:
            if cache.pooled_len != 0:
                return False
        elif not 0 <= cache.pooled_len <= int(cache.pooled.shape[1]):
            return False
        logical_blocks = (pos_start + int(source.shape[1])) // self.ratio
        pooled_frontier = min(cache.pooled_len, logical_blocks)
        max_new_blocks = (int(source.shape[1]) + self.ratio - 1) // self.ratio
        if logical_blocks - pooled_frontier > max_new_blocks:
            return False
        # The compiled indexer re-pools a fixed trailing window starting at
        # block_start = min(max(logical_blocks - max_new_blocks, 0), pooled_frontier)
        # using sequential 1D RoPE. Keep eager whenever that rewrite window
        # starts inside the M-RoPE image table (protecting both straddling
        # blocks and the last image-table block from 1D-RoPE overwrite).
        rewrite_block_start = min(
            max(logical_blocks - max_new_blocks, 0), pooled_frontier
        )
        rewrite_first_tok = rewrite_block_start * self.ratio
        if self._uses_vision_positions(rewrite_first_tok) or rewrite_first_tok < int(
            getattr(cache, "_vision_table_end", 0) or 0
        ):
            return False

        # Preserve the variable-width decode-gather experiment in the eager
        # oracle.  When flash is also enabled it wins first and its fixed block
        # output is safe for the compiled path.
        if (
            decode
            and mode != "update_only"
            and mode != "blocks"
            and _qsa_gather_decode_enabled()
        ):
            return False

        if mode not in ("update_only", "prefill_blocks") and source.dtype == mx.float32:
            from mtplx.kernels.qsa_indexer_select import (
                qsa_indexer_select_nax_available,
            )

            if not qsa_indexer_select_nax_available():
                return False
        return True

    def _ensure_compiled_backings(
        self,
        cache: QSACache,
        *,
        dtype: mx.Dtype,
        pos_start: int,
        rows: int,
    ) -> tuple[mx.array, mx.array]:
        """Reserve/materialize shape-stable raw and pooled cache leaves."""

        from mtplx.qsa_mtp_precompute import (
            precompute_qsa_replay_capacity,
            qsa_indexer_capacity_bucket,
        )

        raw_existing = 0 if cache.raw_keys is None else int(cache.raw_keys.shape[1])
        pooled_existing = 0 if cache.pooled is None else int(cache.pooled.shape[1])
        # Phase-3 staging can reserve a wider pristine cache before dtype/head
        # width are known.  Include those pending extents rather than
        # accidentally materializing the smaller immediate-call plan.
        raw_existing = max(raw_existing, cache._reserved_raw_capacity)
        pooled_existing = max(pooled_existing, cache._reserved_pooled_capacity)
        plan = precompute_qsa_replay_capacity(
            start_offset=pos_start,
            window_tokens=rows,
            compress_ratio=self.ratio,
            allocation_step=cache.step,
            current_raw_capacity=raw_existing,
            current_pooled_capacity=pooled_existing,
        )
        # The compiled pool stage has one fixed ceil(S/ratio)-block window.
        # For an unaligned first prefill that can be one row wider than the
        # logical complete-block frontier (for example S=1025, ratio=4:
        # logical=256 but staging=257). Bucket the physical requirement itself,
        # rather than taking max() after bucketing 256, which would stay 256.
        max_new_blocks = (rows + self.ratio - 1) // self.ratio
        pooled_capacity = qsa_indexer_capacity_bucket(
            max(
                1,
                plan.complete_blocks,
                pooled_existing,
                max_new_blocks,
            ),
            minimum=cache.step,
        )
        cache.reserve_indexer_capacity(
            raw_capacity=plan.raw_capacity,
            pooled_capacity=pooled_capacity,
        )
        if cache.raw_keys is None:
            cache.raw_keys = mx.zeros(
                (1, cache._reserved_raw_capacity, self.head_dim),
                dtype=dtype,
            )
        if cache.pooled is None:
            cache.pooled = mx.zeros(
                (1, cache._reserved_pooled_capacity, self.head_dim),
                dtype=dtype,
            )
        return cache.raw_keys, cache.pooled

    def _compiled_parameter_signature(self) -> tuple[int, ...]:
        """Identity seal for arrays captured by the lazy graph manager."""

        projection = getattr(self, "index_qk_proj", None)
        leaves = [
            self.q_layernorm.weight,
            self.k_layernorm.weight,
            self._inv_freq,
            getattr(projection, "weight", None),
            getattr(projection, "scales", None),
            getattr(projection, "biases", None),
        ]
        return tuple(id(leaf) for leaf in leaves if isinstance(leaf, mx.array))

    def _get_compiled_indexer_core(self):
        """Build the graph bank only after final checkpoint weights exist."""

        signature = self._compiled_parameter_signature()
        core = self._compiled_indexer_core
        if core is not None and signature == self._compiled_indexer_parameter_signature:
            return core

        from mtplx.kernels.qsa_indexer_compile import QSACompiledIndexerCore

        projection = getattr(self, "index_qk_proj", None)
        core = QSACompiledIndexerCore(
            n_heads=self.n_heads,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            block_topk=self.block_topk,
            compress_ratio=self.ratio,
            q_norm_weight=self.q_layernorm.weight,
            k_norm_weight=self.k_layernorm.weight,
            inv_freq=self._inv_freq,
            rms_norm_eps=self.rms_norm_eps,
            rope_attention_scaling=self._rope_attention_scaling,
            project_qk=projection if callable(projection) else None,
            selector_scratch_bytes=self._fused_score_scratch_bytes,
            prefill_score_workspace_bytes=_qsa_prefill_score_workspace_bytes(),
        )
        object.__setattr__(self, "_compiled_indexer_core", core)
        object.__setattr__(
            self,
            "_compiled_indexer_parameter_signature",
            signature,
        )
        return core

    def _call_rows_compiled(
        self,
        hidden: mx.array,
        pos_start: int,
        cache: QSACache,
        qk_rows: Optional[mx.array],
        *,
        mode: str,
    ):
        """Run and commit one pure explicit-state compiled indexer graph."""

        rows = int(hidden.shape[1])
        total = pos_start + rows
        logical_blocks = total // self.ratio
        source = hidden if qk_rows is None else qk_rows
        raw_keys, pooled = self._ensure_compiled_backings(
            cache,
            dtype=source.dtype,
            pos_start=pos_start,
            rows=rows,
        )
        core = self._get_compiled_indexer_core()
        kwargs = {
            "pos_start": pos_start,
            "total_tokens": total,
            "logical_blocks": logical_blocks,
            "pooled_len": min(cache.pooled_len, logical_blocks),
            "mode": mode,
        }
        if qk_rows is None:
            result = core.select_hidden(hidden, raw_keys, pooled, **kwargs)
        else:
            result = core.select_qk_rows(qk_rows, raw_keys, pooled, **kwargs)

        # The graph is pure: updated cache arrays are explicit outputs.  The
        # host already knows the logical frontier, so committing it needs no
        # .item() synchronization. Attention advances cache.kv.offset later.
        cache.raw_keys = result.raw_keys
        cache.pooled = result.pooled
        cache.pooled_len = logical_blocks
        # Keep tracked 3-axis M-RoPE coordinates in lockstep with compiled raw
        # key writes so a subsequent eager prefill never reads stale [0,0,0]
        # coordinates after compiled decode with zero RoPE delta.
        cache.record_position_ids(pos_start, rows)
        # The compiled graph rebuilt ``pooled`` wholesale, so the eager lane's
        # fp32-transposed mirror is stale; drop it and let pooled_f32_view
        # rebuild lazily on the next eager read.
        cache.pooled_f32_t = None

        if mode == "update_only":
            return None
        if mode == "blocks":
            block_ids, _, _ = result.selection
            tail_start = ((pos_start + 1) // self.ratio) * self.ratio
            return ("flash", block_ids[0], tail_start)
        if mode == "prefill_blocks":
            block_ids, block_valid, _ = result.selection
            _qsa_prefill_count("compiled_selector")
            return ("flash_prefill", block_ids, block_valid)
        if mode == "row_tokens":
            token_idx, token_ok = result.selection
            return ("gather_rows", token_idx, token_ok)
        if mode == "dense_mask":
            return result.selection[..., :total]
        raise ValueError(f"unknown compiled QSA indexer mode {mode!r}")

    def _call_rows(
        self,
        hidden: mx.array,
        pos_start: int,
        cache: QSACache,
        qk_rows: Optional[mx.array],
        *,
        decode: bool,
    ) -> Optional[mx.array]:
        """Shared arithmetic behind the explicit prefill/decode entry points."""

        B, S, _ = hidden.shape
        cache.indexer_budget = self.block_topk * self.ratio
        if decode != (S == 1):
            raise ValueError(
                f"QSA decode route requires S=1 and prefill requires S>1; got S={S}"
            )
        T = pos_start + S  # == the KV length after this forward's update
        last_nb = T // self.ratio
        # Fixed compiled-verify bank (PR #391 step 2, TensorOffsetQSACache):
        # the offset is a graph tensor, so the host-planned compiled indexer,
        # the Metal preparation/selectors and the dense==sparse shortcut
        # cannot run; the stock eager arithmetic is what the trace records.
        fixed_capacity = bool(getattr(cache, "fixed_capacity", False))
        if not fixed_capacity:
            # The cache's own pooled blocks end where its keys do. A forward
            # that raised after pooling its blocks, before attention wrote its
            # keys, left the count past them; this forward writes those rows
            # again and pools their blocks again, on every route.
            cache.pooled_len = min(cache.pooled_len, cache.kv.offset // self.ratio)
            mtp_win_compiled = _active_mtp_attention_window(int(T), int(S))
            packed_kv_i8 = getattr(cache, "kv_i8", None) is not None
            compiled_mode = self._compiled_mode(
                decode=decode,
                rows=S,
                total=T,
                last_nb=last_nb,
                packed_kv_i8=packed_kv_i8,
            )
            compiled_source = hidden if qk_rows is None else qk_rows
            if self._compiled_route_supported(
                compiled_source,
                cache,
                pos_start=pos_start,
                qk_rows_supplied=qk_rows is not None,
                decode=decode,
                mode=compiled_mode,
            ):
                compiled_sel = self._call_rows_compiled(
                    hidden,
                    pos_start,
                    cache,
                    qk_rows,
                    mode=compiled_mode,
                )
                if mtp_win_compiled is not None and not _QSA_HISTORY_ONLY.get():
                    return ("mtp_window", max(0, int(T) - int(mtp_win_compiled)))
                return compiled_sel

        # qk_rows: the layer's fused shared-input GEMV already produced this
        # projection (MTPLX_FUSED_QSA_QKV) — same rows bit-exactly. Keeping
        # projection outside the Metal preparation kernel keeps the prepare
        # boundary clean and preserves packed/quantized Linear dispatches.
        qk = self.index_qk_proj(hidden) if qk_rows is None else qk_rows
        q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = q.reshape(B, S, self.n_heads, self.head_dim)
        k = k.reshape(B, S, self.head_dim)
        if fixed_capacity:
            # Ultra-long (> 128K) lossless MTP draft window on fixed-capacity
            # banks: check BEFORE dense_causal_fused and _select_eager early
            # returns while keeping raw_keys and pooled blocks fully updated.
            attn_cap_fn = getattr(cache, "attention_capacity", None)
            if callable(attn_cap_fn):
                fixed_cap = int(attn_cap_fn(S))
            elif cache.raw_keys is not None:
                fixed_cap = int(cache.raw_keys.shape[1])
            elif cache.pooled is not None:
                fixed_cap = int(cache.pooled.shape[1]) * self.ratio
            else:
                fixed_cap = 0
            fixed_mtp_win = _resolve_mtp_attention_window_fixed(pos_start, int(S), fixed_cap)
            if _QSA_HISTORY_ONLY.get() or (
                fixed_mtp_win is not None and fixed_mtp_win[0] == "eager"
            ):
                cache.write_raw(k)
                cache._last_write_rows = int(S)
                self._extend_pooled(cache, T)
                if _QSA_HISTORY_ONLY.get():
                    return None
                assert fixed_mtp_win is not None
                return ("mtp_window", fixed_mtp_win[1], fixed_mtp_win[2])
            # Dense QSA shortcut (MTPLX_QSA_DENSE_VERIFY_FUSED=1): when the
            # fixed bank's total pooled capacity fits inside block_topk (e.g.
            # <= 2048 tokens for block_topk=512, ratio=4), every complete block
            # is mathematically selected, so indexer Q norm/RoPE, pooled score
            # GEMM, argpartition, and dense mask build are redundant. Still
            # maintain raw_keys and pooled blocks so later capacity growth past
            # the budget starts from exact state.
            if (
                (_qsa_dense_verify_fused_enabled() or getattr(cache, "kv_i8", None) is not None)
                and not bool(getattr(cache, "fixed_rows_gather", False))
                and cache.pooled is not None
                and int(cache.pooled.shape[1]) <= self.block_topk
                and _is_gpu_metal_context()
            ):
                cache.write_raw(k)
                cache._last_write_rows = int(S)
                self._extend_pooled(cache, T)
                base_sel: Any = ("dense_causal_fused",)
                if fixed_mtp_win is not None:
                    return ("mtp_window_fixed", fixed_mtp_win[1], fixed_mtp_win[2], base_sel)
                return base_sel
            # The bank's rotary origin: the logical offset for text (the same
            # array object), offset + the image delta otherwise. ``pos_start``
            # keeps driving the selection below; it is a KV index.
            rope_start = cache.rope_offset
            if self._verify_glue_rope_idx():
                # MTPLX_QWEN4_VERIFY_GLUE item 'qsa_rope_idx': RMSNorm and
                # partial RoPE through the shipped fused preparation kernel.
                # Launch cut qsa_idx_f32: every consumer below reads these
                # queries as float32 (the block-score product), so the kernel
                # stores them as float32 and the cast that followed is gone.
                from mtplx.kernels import launch_cuts

                as_float32 = q.dtype != mx.float32 and launch_cuts.serves("qsa_idx_f32")
                if as_float32:
                    launch_cuts.engaged("qsa_idx_f32")
                q = self._prepare_queries_m4(q, rope_start, float32_out=as_float32)
            else:
                q = self._prepare_queries_plain(q, rope_start)
            cache.write_raw(k)
            cache._last_write_rows = int(S)
            pooled = cache.selector_pooled(self._extend_pooled(cache, T), S)
            base_sel = self._select_eager(q, pos_start, cache, pooled, T)
            if fixed_mtp_win is not None:
                return ("mtp_window_fixed", fixed_mtp_win[1], fixed_mtp_win[2], base_sel)
            return base_sel
        q = self._prepare_queries(q, pos_start)

        cache.write_raw(k)
        pooled = self._extend_pooled(cache, T)
        if _QSA_HISTORY_ONLY.get():
            # Draft-head history append: the keys and the pooled blocks are
            # in the cache; nobody will read a selection.
            return None
        mtp_win = _active_mtp_attention_window(int(T), int(S))
        if mtp_win is not None:
            # Ultra-long (> 128K) lossless MTP draft window: cache raw/pooled
            # buffers remain fully populated, while draft attention scans only
            # the trailing ``mtp_win`` (default 8192) KV rows (skipping O(T)
            # indexer scoring). Trunk still verifies against full KV (Class A).
            return ("mtp_window", max(0, int(T) - int(mtp_win)))
        nb_total = 0 if pooled is None else pooled.shape[1]

        # Per-query complete-block counts. If every visible prefix fits inside
        # the budget the selection is the full causal mask — skip the work.
        if last_nb <= self.block_topk:
            return None  # dense == sparse in this regime

        packed_kv_i8 = getattr(cache, "kv_i8", None) is not None
        pooled_backing = cache.pooled
        large_prefill = not decode and _qsa_large_prefill_enabled(S, T)
        if large_prefill and self._prefill_selector_supported(q, pooled):
            # The selector behind its first-use proof (the simd selector
            # against the network one, once per process).
            from mtplx.kernels import qsa_indexer_prefill_proof

            block_ids, block_valid, _ = qsa_indexer_prefill_proof.blocks_metal(
                q,
                pooled,
                pos_start=pos_start,
                total_tokens=T,
                block_topk=self.block_topk,
                compress_ratio=self.ratio,
                logical_blocks=nb_total,
                score_workspace_bytes=_qsa_prefill_score_workspace_bytes(),
            )
            _qsa_prefill_count("metal_selector")
            if os.environ.get("MTPLX_QWEN4_PREFILL_ATTENTION_DUMP"):
                # Diagnostic only (mtplx.kernels.qsa_prefill_dump).
                from mtplx.kernels import qsa_prefill_dump

                qsa_prefill_dump.note_indexer(
                    q, pooled[:, :nb_total], pos_start=pos_start, total_tokens=T
                )
            return ("flash_prefill", block_ids, block_valid)

        # Explicit legacy fused selector opt-in (MTPLX_FUSED_QSA_INDEXER=1)
        # preserves the exact single-TG argpartition slot layout and backing
        # capacity contract tested by callers that arm that switch.
        legacy_fused = (
            _fused_qsa_indexer_enabled()
            and pooled_backing is not None
            and (decode or S < _qsa_prefill_min_rows())
            # Preserve the dormant variable-width decode-gather lane only in
            # the eager oracle. Flash still wins there when both knobs are on.
            and not (decode and _qsa_gather_decode_enabled())
            and self._fused_selector_supported(q, pooled_backing)
        )
        if legacy_fused:
            if decode and _qsa_flash_enabled():
                block_ids, _, _ = self._select_fused(
                    q,
                    pos_start,
                    pooled_backing,
                    nb_total,
                    T,
                    "blocks",
                )
                tail_start = ((pos_start + 1) // self.ratio) * self.ratio
                return ("flash", block_ids[0], tail_start)

            if (
                not decode
                and _qsa_gather_enabled()
                and S <= _qsa_gather_max_rows()
                and T >= _qsa_gather_min_context()
            ):
                token_idx, token_ok = self._select_fused(
                    q,
                    pos_start,
                    pooled_backing,
                    nb_total,
                    T,
                    "row_tokens",
                )
                return ("gather_rows", token_idx, token_ok)

            if packed_kv_i8:
                block_ids, block_valid, _ = self._select_fused(
                    q,
                    pos_start,
                    pooled_backing,
                    nb_total,
                    T,
                    "blocks",
                )
                if decode:
                    tail_start = ((pos_start + 1) // self.ratio) * self.ratio
                    return ("flash", block_ids[0], tail_start)
                _qsa_prefill_count("fused_selector")
                return ("flash_prefill", block_ids, block_valid)

            return self._select_fused(
                q,
                pos_start,
                pooled_backing,
                nb_total,
                T,
                "dense_mask",
            )

        # V3 clean-room tiled pure-Metal QSA pooled-key scorer + lock-free
        # split-blocks top-k selector (Class C). Covers ALL legal (H_idx,
        # D_idx, compress_ratio, indexer_budget) with D >= 32 (one 32-wide K
        # tile) including Qwen4 Dense 16x256, Qwen4 MoE 4x256, and Flash-Next
        # 4x128 with zero closed-set fences, while honoring explicit eager
        # kill-switches (MTPLX_FUSED_QSA_INDEXER=0) and row-tiling guards.
        tile_rows = _qsa_score_tile_rows()
        tile_guard_active = 0 < tile_rows < S
        if (
            _v3_qsa_index_enabled()
            and _is_gpu_metal_context()
            and pooled is not None
            and nb_total > 0
            and int(q.shape[3]) >= 32
            and not _fused_qsa_indexer_explicitly_disabled()
            and not tile_guard_active
            and not (decode and _qsa_gather_decode_enabled())
        ):
            from mtplx.kernels.v3_qsa_index import (
                get_cache_rot8_adapter,
                qsa_index_select,
                qsa_v3_supported,
                smode_qsa_rot8_enabled,
            )

            pooled_v3 = pooled if pooled.dtype == q.dtype else pooled.astype(q.dtype)
            if qsa_v3_supported(
                q,
                pooled_v3,
                block_topk=self.block_topk,
                compress_ratio=self.ratio,
            ):
                _v3_route_count("qsa_v3_score_select")
                rot8_adapter = (
                    get_cache_rot8_adapter(
                        cache,
                        layer=self,
                        layer_key=id(self),
                        head_dim=int(q.shape[3]),
                        indexer_n_heads=int(q.shape[2]),
                        dtype=pooled_v3.dtype,
                        model_type="qwen4_exp",
                    )
                    if smode_qsa_rot8_enabled()
                    else None
                )
                if large_prefill:
                    block_ids, block_valid, _ = qsa_index_select(
                        q,
                        pooled_v3,
                        pos_start=pos_start,
                        total_tokens=T,
                        block_topk=self.block_topk,
                        compress_ratio=self.ratio,
                        logical_blocks=nb_total,
                        mode="blocks",
                        rot8_mirror=rot8_adapter,
                    )
                    _qsa_prefill_count("v3_metal_selector")
                    return ("flash_prefill", block_ids, block_valid)
                if decode and _qsa_flash_enabled():
                    block_ids, _, _ = qsa_index_select(
                        q,
                        pooled_v3,
                        pos_start=pos_start,
                        total_tokens=T,
                        block_topk=self.block_topk,
                        compress_ratio=self.ratio,
                        logical_blocks=nb_total,
                        mode="blocks",
                        rot8_mirror=rot8_adapter,
                    )
                    tail_start = ((pos_start + 1) // self.ratio) * self.ratio
                    return ("flash", block_ids[0], tail_start)
                if (
                    decode
                    and _QSA_DRAFT_ROWS.get()
                    and not _qsa_flash_enabled()
                    and not _qsa_gather_decode_enabled()
                ):
                    block_ids, _, _ = qsa_index_select(
                        q,
                        pooled_v3,
                        pos_start=pos_start,
                        total_tokens=T,
                        block_topk=self.block_topk,
                        compress_ratio=self.ratio,
                        logical_blocks=nb_total,
                        mode="blocks",
                        rot8_mirror=rot8_adapter,
                    )
                    tail_start = ((pos_start + 1) // self.ratio) * self.ratio
                    return ("draft_rows", block_ids[0], tail_start)
                if (
                    not decode
                    and _qsa_gather_enabled()
                    and S <= _qsa_gather_max_rows()
                    and T >= _qsa_gather_min_context()
                ):
                    token_idx, token_ok = qsa_index_select(
                        q,
                        pooled_v3,
                        pos_start=pos_start,
                        total_tokens=T,
                        block_topk=self.block_topk,
                        compress_ratio=self.ratio,
                        logical_blocks=nb_total,
                        mode="row_tokens",
                        rot8_mirror=rot8_adapter,
                    )
                    return ("gather_rows", token_idx, token_ok)
                if packed_kv_i8:
                    block_ids, block_valid, _ = qsa_index_select(
                        q,
                        pooled_v3,
                        pos_start=pos_start,
                        total_tokens=T,
                        block_topk=self.block_topk,
                        compress_ratio=self.ratio,
                        logical_blocks=nb_total,
                        mode="blocks",
                        rot8_mirror=rot8_adapter,
                    )
                    if decode:
                        tail_start = ((pos_start + 1) // self.ratio) * self.ratio
                        return ("flash", block_ids[0], tail_start)
                    _qsa_prefill_count("v3_metal_selector")
                    return ("flash_prefill", block_ids, block_valid)
                return qsa_index_select(
                    q,
                    pooled_v3,
                    pos_start=pos_start,
                    total_tokens=T,
                    block_topk=self.block_topk,
                    compress_ratio=self.ratio,
                    logical_blocks=nb_total,
                    mode="dense_mask",
                    rot8_mirror=rot8_adapter,
                )
            _v3_route_count("qsa_v3_fallback")
            _note_demotion(
                "qwen4_kernel_capability_fallback",
                f"v3_qsa_index declined H={self.n_heads}, D={self.head_dim}, "
                f"K={self.block_topk}, r={self.ratio}, dtype={q.dtype}",
            )

        return self._select_eager(q, pos_start, cache, pooled, T)

    def _call_decode(
        self,
        hidden: mx.array,
        pos_start: int,
        cache: QSACache,
        qk_rows: Optional[mx.array],
    ) -> Optional[mx.array]:
        return self._call_rows(hidden, pos_start, cache, qk_rows, decode=True)

    def _call_prefill(
        self,
        hidden: mx.array,
        pos_start: int,
        cache: QSACache,
        qk_rows: Optional[mx.array],
    ) -> Optional[mx.array]:
        return self._call_rows(hidden, pos_start, cache, qk_rows, decode=False)

    def _extend_pooled_batched(
        self,
        cache: BatchedQSACache,
        end_offsets: list[int],
    ) -> Optional[mx.array]:
        """Pool any newly completed blocks across ragged batch slots, bit-identical to single-seq."""

        B = cache.batch_size
        ratio = self.ratio
        old_nbs = [min(cache.pooled_lens[b], cache.offsets[b] // ratio) for b in range(B)]
        new_nbs = [int(end_b) // ratio for end_b in end_offsets]
        max_new_nb = max(new_nbs)
        if max_new_nb <= 0:
            cache.pooled_lens = new_nbs
            return None
        deltas = [max(0, new_nbs[b] - old_nbs[b]) for b in range(B)]
        max_delta = max(deltas)
        if max_delta > 0:
            blk_ids_rows = []
            blk_valid_rows = []
            for b in range(B):
                row_ids = []
                row_ok = []
                for d in range(max_delta):
                    if d < deltas[b]:
                        row_ids.append(old_nbs[b] + d)
                        row_ok.append(True)
                    else:
                        row_ids.append(0)
                        row_ok.append(False)
                blk_ids_rows.append(row_ids)
                blk_valid_rows.append(row_ok)
            blk_ids = mx.array(blk_ids_rows, dtype=mx.int32)  # [B, max_delta]
            blk_valid = mx.array(blk_valid_rows, dtype=mx.bool_)  # [B, max_delta]
            if getattr(cache, "is_paged", False):
                raw_blocks = cache.read_raw_blocks_batched(blk_ids)
            else:
                tok_ids = (
                    blk_ids[:, :, None] * ratio + mx.arange(ratio, dtype=mx.int32)[None, None, :]
                )  # [B, max_delta, ratio]
                b_idx_3d = mx.arange(B, dtype=mx.int32)[:, None, None]
                raw_blocks = cache.raw_keys[b_idx_3d, tok_ids, :]  # [B, max_delta, ratio, D]
            pooled_new = raw_blocks.astype(mx.float32).mean(axis=2).astype(raw_blocks.dtype)
            pooled_new = self.k_layernorm(pooled_new)
            starts = blk_ids * ratio
            shifted = cache.rope_delta is not None and self._mrope_axes is not None and vision_qsa_enabled()
            if shifted:
                starts = starts + cache.rope_delta[:, None]
            rotated = _apply_partial_rope_batched(
                pooled_new,
                starts,
                self._inv_freq,
                self._rope_attention_scaling,
            )
            # The first block completed by decode may START inside an image.
            # That one key uses the exact three prompt coordinates even after
            # rollback. All subsequent blocks use the scalar per-row delta.
            if shifted:
                for b, row in enumerate(cache._vision_rows):
                    start = old_nbs[b] * ratio
                    if not deltas[b] or row is None or start >= _vision_rope_table_len(row):
                        continue
                    cos, sin = _mrope_cos_sin(row[0][:, start:start+1], self._inv_freq, self._mrope_axes)
                    rotated[b, :1] = _apply_partial_rope(
                        pooled_new[b, :1, None, :],
                        _yarn_amplitude(cos, self._rope_attention_scaling),
                        _yarn_amplitude(sin, self._rope_attention_scaling),
                    )[:, 0, :]
            if getattr(cache, "is_paged", False):
                cache.write_pooled_blocks_batched(blk_ids_rows, blk_valid_rows, rotated)
            else:
                cache._ensure_pooled_capacity(max_new_nb, pooled_new)
                b_idx_2d = mx.arange(B, dtype=mx.int32)[:, None]
                existing = cache.pooled[b_idx_2d, blk_ids, :]
                cache.pooled[b_idx_2d, blk_ids, :] = mx.where(
                    blk_valid[:, :, None], rotated, existing
                )
        cache.pooled_lens = new_nbs
        if getattr(cache, "is_paged", False):
            return cache.pooled_pages
        return cache.pooled[:, :max_new_nb, :]

    def _call_batched(
        self,
        hidden: mx.array,
        cache: BatchedQSACache,
        qk_rows: Optional[mx.array],
    ):
        """Ragged multi-sequence QSA selection for ``B = 1..24`` (AR and MTP verify)."""

        B, S, _ = hidden.shape
        cache.indexer_budget = self.block_topk * self.ratio
        pos_arr = getattr(cache, "compiled_offsets", None)
        if pos_arr is None:
            pos_arr = mx.array(cache.offsets, dtype=mx.int32)
            end_offsets = [p + int(S) for p in cache.offsets]
            max_nb = max(end_offsets) // self.ratio
        else:
            end_offsets = None
            max_nb = cache.compiled_blocks

        qk = self.index_qk_proj(hidden) if qk_rows is None else qk_rows
        q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = q.reshape(B, S, self.n_heads, self.head_dim)
        k = k.reshape(B, S, self.head_dim)

        cache.write_raw_batched(k)
        pooled = (
            cache.compiled_pool(self, int(S)) if end_offsets is None
            else self._extend_pooled_batched(cache, end_offsets)
        )
        if _QSA_HISTORY_ONLY.get():
            return None
        if max_nb <= self.block_topk or pooled is None:
            return ("batched_dense", pos_arr)

        q = self.q_layernorm(q)
        positions = pos_arr[:, None] + mx.arange(S, dtype=mx.int32)[None, :]
        rope_positions = positions
        if cache.rope_delta is not None and self._mrope_axes is not None and vision_qsa_enabled():
            rope_positions = positions + cache.rope_delta[:, None]
        q = _apply_partial_rope_batched(
            q, rope_positions, self._inv_freq, self._rope_attention_scaling
        )

        from mtplx.kernels import qsa_verify_select

        k_eff = min(self.block_topk, max_nb)
        if getattr(cache, "is_paged", False):
            if _is_gpu_metal_context() and q.dtype in (mx.bfloat16, mx.float16, mx.float32):
                masked = qsa_verify_select.paged_pooled_block_scores(
                    q,
                    cache.pooled_pages,
                    cache.page_table_array(),
                    pos_arr,
                    self._score_divisor(),
                    ratio=self.ratio,
                    nb=max_nb,
                )
                if masked.ndim == 2:
                    masked = masked[None, :, :]
            else:
                pooled_dense = cache.materialize_pooled_cpu(max_nb)
                pooled_t = mx.swapaxes(pooled_dense.astype(mx.float32), 1, 2)[:, None, :, :]
                raw = mx.matmul(q.astype(mx.float32), pooled_t)
                scores = mx.maximum(raw, 0.0).sum(axis=2) / self._score_divisor()
                nb_q = (positions + 1) // self.ratio
                blk = mx.arange(max_nb, dtype=mx.int32)[None, None, :]
                masked = mx.where(
                    blk < nb_q[:, :, None],
                    scores,
                    mx.array(-mx.inf, dtype=mx.float32),
                )
                masked = masked - blk.astype(mx.float32) * 1e-12
        elif _is_gpu_metal_context() and q.dtype in (mx.bfloat16, mx.float16, mx.float32):
            masked = qsa_verify_select.pooled_block_scores(
                q,
                pooled,
                pos_arr,
                self._score_divisor(),
                ratio=self.ratio,
                nb=max_nb,
            )  # [B, S, max_nb] (or [S, max_nb] if B == 1)
            if masked.ndim == 2:
                masked = masked[None, :, :]
        else:
            pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None, :, :]
            raw = mx.matmul(q.astype(mx.float32), pooled_t)  # [B, S, H, max_nb]
            scores = mx.maximum(raw, 0.0).sum(axis=2) / self._score_divisor()
            nb_q = (positions + 1) // self.ratio  # [B, S]
            blk = mx.arange(max_nb, dtype=mx.int32)[None, None, :]
            masked = mx.where(
                blk < nb_q[:, :, None],
                scores,
                mx.array(-mx.inf, dtype=mx.float32),
            )
            masked = masked - blk.astype(mx.float32) * 1e-12

        top_blocks = qsa_verify_select.block_topk_select(masked, k_eff)  # [B, S, k_eff]
        if _is_gpu_metal_context():
            token_idx, token_ok = qsa_verify_select.token_lists(
                top_blocks, pos_arr, ratio=self.ratio, topk=self.block_topk
            )
        else:
            nb_q = (positions + 1) // self.ratio
            blk_i32 = top_blocks.astype(mx.int32)
            blk_ok = blk_i32 < nb_q[:, :, None]
            tok_blocks = (
                blk_i32[:, :, :, None] * self.ratio
                + mx.arange(self.ratio, dtype=mx.int32)[None, None, None, :]
            ).reshape(B, S, -1)
            blocks_ok = mx.repeat(blk_ok, self.ratio, axis=2)
            tail_tok = (
                nb_q[:, :, None] * self.ratio
                + mx.arange(self.ratio, dtype=mx.int32)[None, None, :]
            )
            tail_ok = tail_tok <= positions[:, :, None]
            token_idx = mx.concatenate([tok_blocks, tail_tok], axis=2)
            token_ok = mx.concatenate([blocks_ok, tail_ok], axis=2)
            token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
        return ("batched_gather_rows", token_idx, token_ok, pos_arr)

    def __call__(
        self,
        hidden: mx.array,
        pos_start: int,
        cache: QSACache,
        qk_rows: Optional[mx.array] = None,
    ) -> Optional[mx.array]:
        B, S, _ = hidden.shape
        if isinstance(cache, BatchedQSACache):
            return self._call_batched(hidden, cache, qk_rows)
        if B != 1:
            raise ValueError(
                f"qwen4_exp QSA B={B} > 1 requires a BatchedQSACache (got {type(cache).__name__})"
            )
        if S == 1:
            return self._call_decode(hidden, pos_start, cache, qk_rows)
        return self._call_prefill(hidden, pos_start, cache, qk_rows)


def _qsa_draft_rows_wanted(attention: "Attention", x: mx.array, total: int) -> bool:
    from mtplx.kernels import qsa_draft_rows

    return qsa_draft_rows.wanted(
        attention.n_heads, attention.n_kv_heads, attention.head_dim, x.dtype, total
    )


def _qsa_rows_gather_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
    gather_kv: Any,
) -> mx.array:
    """Attention over per-row gathered tokens (rows-gather lane).

    Adapting the per-query single-take gather + GQA head-group broadcast
    from community PR #380 by @maceip, minus its mask re-gather (the
    selection itself carries validity here, so no second gathered copy is
    ever built — the S=1 lane's receipt priced each extra copy at -5.25%).

    q is [1, H, S, D]; k/v are the cache's [1, H_kv, T, D] slices;
    token_idx/token_ok are [S, K]. Keys differ per row, so fused SDPA over
    a shared KV sequence cannot serve this; the whole S stays in-graph as
    one broadcast GEMM pair, and the 12x-repeated K/V working set is never
    materialized: q is viewed [1, H_kv, rep, S, 1, D] against
    [1, H_kv, 1, S, D, K]. Invalid slots score -inf before the fp32
    softmax, identical math to the dense bool-mask product over the same
    visible set. The float32 scores take the softmax scale from memory, not
    as a 7-digit constant of a fused kernel (mtplx/float32_operand.py): the
    shipping head size 256 gives 0.0625, exact either way, but 128 or 32 would
    not.
    """
    B, H, S, D = q.shape
    H_kv = int(k.shape[1])
    K = int(token_idx.shape[-1])
    k_sel, v_sel = gather_kv(k, v, token_idx)
    neg = mx.array(-mx.inf, dtype=mx.float32)
    if H != H_kv:
        rep = H // H_kv
        q_view = q.reshape(1, H_kv, rep, S, 1, D)
        k_view = k_sel.swapaxes(-1, -2).reshape(1, H_kv, 1, S, D, K)
        scores = mx.matmul(q_view, k_view).squeeze(-2).astype(mx.float32) * float32_operand(
            scale
        )
        scores = mx.where(token_ok[None, None, None], scores, neg)
        probs = mx.softmax(scores, axis=-1).astype(q.dtype)
        v_view = v_sel.reshape(1, H_kv, 1, S, K, D)
        out = mx.matmul(probs[..., None, :], v_view).squeeze(-2)
        return out.reshape(1, H, S, D)
    scores = mx.matmul(q[..., None, :], k_sel.swapaxes(-1, -2)).squeeze(-2).astype(
        mx.float32
    ) * float32_operand(scale)
    scores = mx.where(token_ok[None, None], scores, neg)
    probs = mx.softmax(scores, axis=-1).astype(q.dtype)
    return mx.matmul(probs[..., None, :], v_sel).squeeze(-2)


def _qsa_prefill_gather_attention(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    compress_ratio: int,
    scale: float,
    tile_rows: int,
) -> mx.array:
    """Portable bounded attention over the flash_prefill block contract.

    The universal tier between the NAX flash kernel and the dense-mask
    reconstruction, implemented directly on our block/validity contract:
    each query row attends to
    its selected complete blocks plus its visible tail — a constant
    ``topk*ratio + ratio`` token width — instead of the full [S, T] masked
    context. Row tiles bound the gathered K/V working set; a per-tile eval
    retires each tile's gathered copies before the next tile is built.

    q is [1, H, S, D]; keys/values are the FULL cache backings
    [1, H_kv, cap, D] (never sliced-contiguous — gathers index absolute
    rows, all < total_tokens). Selection semantics match the dense mask
    exactly: selected blocks are complete (< each row's tail start), the
    tail runs to the row's own position, and invalid slots score -inf.
    """

    S = int(q.shape[2])
    ratio = int(compress_ratio)
    arange_ratio = mx.arange(ratio, dtype=mx.int32)
    outputs = []
    for r0 in range(0, S, tile_rows):
        r1 = min(r0 + tile_rows, S)
        qpos = mx.arange(pos_start + r0, pos_start + r1, dtype=mx.int32)
        nb_q = (qpos + 1) // ratio
        ids_t = block_ids[r0:r1]
        ok_t = block_valid[r0:r1]
        tok_blocks = (
            ids_t.astype(mx.int32)[:, :, None] * ratio + arange_ratio
        ).reshape(r1 - r0, -1)
        blocks_ok = mx.repeat(ok_t, ratio, axis=1)
        tail_tok = nb_q[:, None] * ratio + arange_ratio
        tail_ok = tail_tok <= qpos[:, None]
        token_idx = mx.concatenate([tok_blocks, tail_tok], axis=1)
        token_ok = mx.concatenate([blocks_ok, tail_ok], axis=1)
        token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
        from mtplx.kernels import launch_cuts, qsa_rows_attend

        q_t = q[:, :, r0:r1]
        if (
            qsa_rows_attend.paired_prefill_enabled()
            and launch_cuts.serves(qsa_rows_attend.CUT)
            and qsa_rows_attend.paired_geometry_served(q_t, keys, token_idx, ratio)
        ):
            out_t = qsa_rows_attend.paired_prefill_token_attention(
                q_t, keys, values, token_idx, token_ok, scale
            )
        else:
            out_t = _qsa_rows_gather_attention(
                q_t,
                keys,
                values,
                token_idx,
                token_ok,
                scale,
                _qsa_stock_rows_gather_kv,
            )
        mx.eval(out_t)
        _owner_progress_tick()
        outputs.append(out_t)
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _qsa_blocks_to_dense_mask(
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    compress_ratio: int,
) -> mx.array:
    """The dense mask of a selection, for a pack or a Mac without a kernel that
    reads the chosen blocks themselves (the 35B on an M1 to M4).

    A row sees its chosen blocks, of those that are complete before it, and its
    own open one up to itself.  An invalid or padded slot marks a column past
    the last block, which is cut off.  While it is made the mask takes two bytes
    a row and key, and it grows with the chat: a caller that reads its rows in
    slices asks for the mask of each slice alone.
    """

    rows, ratio, total = int(block_ids.shape[0]), int(compress_ratio), int(total_tokens)
    qpos = mx.arange(pos_start, pos_start + rows, dtype=mx.int32)[:, None]
    own = (qpos + 1) // ratio  # blocks complete for the row, and so the place of its open one
    blocks = -(-total // ratio)
    chosen = block_valid & (block_ids >= 0) & (block_ids < own)
    lit = mx.concatenate([mx.where(chosen, block_ids, mx.array(blocks, dtype=mx.int32)), own], axis=1)
    seen = mx.zeros((rows, blocks + 1), dtype=mx.bool_)
    seen = mx.put_along_axis(seen, lit, mx.array(True), axis=-1)[:, :-1]
    seen = mx.repeat(seen, ratio, axis=-1)[:, :total]
    return (seen & (mx.arange(total, dtype=mx.int32) <= qpos))[None, None]


def _qsa_blocks_to_token_lists(
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    compress_ratio: int,
) -> tuple[mx.array, mx.array]:
    """Expand per-row block selections + causal tail into ``(tok_idx, tok_ok)``."""
    rows = int(block_ids.shape[0])
    ratio = max(1, int(compress_ratio))
    logical_blocks = int(total_tokens) // ratio
    qpos = mx.arange(int(pos_start), int(pos_start) + rows, dtype=mx.int32)
    complete_for_row = (qpos + 1) // ratio
    in_range = (
        (block_ids >= 0)
        & (block_ids < logical_blocks)
        & (block_ids < complete_for_row[:, None])
    )
    valid_blk = block_valid.astype(mx.bool_) & in_range
    sub = mx.arange(ratio, dtype=mx.int32)
    blk_tok = (
        block_ids[:, :, None].astype(mx.int32) * ratio + sub[None, None, :]
    ).reshape(rows, -1)
    blk_ok = mx.repeat(valid_blk, ratio, axis=1) & (blk_tok <= qpos[:, None])
    tail_start = complete_for_row * ratio
    tail_tok = tail_start[:, None] + sub[None, :]
    tail_ok = (tail_tok <= qpos[:, None]) & (tail_tok < int(total_tokens))
    tok_idx = mx.concatenate([blk_tok, tail_tok], axis=1)
    tok_ok = mx.concatenate([blk_ok, tail_ok], axis=1)
    safe_idx = mx.where(tok_ok, tok_idx, mx.zeros_like(tok_idx))
    return safe_idx, tok_ok


def _qsa_single_row_blocks_to_token_lists(
    blk_ids: mx.array,
    tail_start: int,
    total_tokens: int,
    compress_ratio: int,
) -> tuple[mx.array, mx.array]:
    """Expand a 1D block-id vector + trailing ``[tail_start, total_tokens)`` to ``[1, K]``."""
    ratio = max(1, int(compress_ratio))
    t_start = max(0, min(int(tail_start), int(total_tokens)))
    max_blk = t_start // ratio
    flat_blk = blk_ids.reshape(-1).astype(mx.int32)
    valid_blk = (flat_blk >= 0) & (flat_blk < max_blk)
    sub = mx.arange(ratio, dtype=mx.int32)
    blk_tok = (flat_blk[:, None] * ratio + sub[None, :]).reshape(1, -1)
    blk_ok = mx.repeat(valid_blk, ratio, axis=0).reshape(1, -1)
    if t_start < int(total_tokens):
        tail_tok = mx.arange(t_start, int(total_tokens), dtype=mx.int32).reshape(1, -1)
        tail_ok = mx.ones_like(tail_tok, dtype=mx.bool_)
        tok_idx = mx.concatenate([blk_tok, tail_tok], axis=1)
        tok_ok = mx.concatenate([blk_ok, tail_ok], axis=1)
    else:
        tok_idx = blk_tok
        tok_ok = blk_ok
    safe_idx = mx.where(tok_ok, tok_idx, mx.zeros_like(tok_idx))
    return safe_idx, tok_ok


def _qsa_batched_rows_gather_attention_fallback(
    q: mx.array,
    bank_k: mx.array,
    bank_v: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
) -> mx.array:
    """Portable vectorized batched rows-gather attention for geometries outside Metal fast path."""

    B, H_q, S, D = (int(d) for d in q.shape)
    H_kv = int(bank_k.shape[1])
    rep = H_q // H_kv
    b_idx = mx.arange(B, dtype=mx.int32)[:, None, None, None]
    h_idx = mx.arange(H_kv, dtype=mx.int32)[None, :, None, None]
    t_idx = token_idx[:, None, :, :]  # [B, 1, S, W]
    k_sel = bank_k[b_idx, h_idx, t_idx, :]  # [B, H_kv, S, W, D]
    v_sel = bank_v[b_idx, h_idx, t_idx, :]  # [B, H_kv, S, W, D]
    q_g = q.reshape(B, H_kv, rep, S, 1, D)
    scores = (
        mx.matmul(
            q_g.astype(mx.float32),
            mx.swapaxes(k_sel.astype(mx.float32), -1, -2)[:, :, None, :, :, :],
        )
        * float(scale)
    )  # [B, H_kv, rep, S, 1, W]
    scores = mx.where(
        token_ok[:, None, None, :, None, :],
        scores,
        mx.array(-mx.inf, dtype=mx.float32),
    )
    probs = mx.softmax(scores, axis=-1).astype(q.dtype)
    out = mx.matmul(probs, v_sel[:, :, None, :, :, :])  # [B, H_kv, rep, S, 1, D]
    return out.reshape(B, H_q, S, D)


def _qsa_paged_batched_rows_gather_attention_fallback(
    q: mx.array,
    k_pages: mx.array,
    v_pages: mx.array,
    page_table: mx.array,
    token_idx: mx.array,
    token_ok: mx.array,
    scale: float,
    *,
    page_size: int = 256,
) -> mx.array:
    """Portable vectorized page-table rows-gather attention for CPU/fallback geometries."""

    B, H_q, S, D = (int(d) for d in q.shape)
    H_kv = int(k_pages.shape[1])
    rep = H_q // H_kv
    pg = int(page_size)
    max_pages = int(page_table.shape[1])
    tok_clamped = mx.maximum(token_idx.astype(mx.int32), 0)
    lp = mx.minimum(tok_clamped // pg, max_pages - 1)
    ip = tok_clamped - lp * pg
    b_idx = mx.arange(B, dtype=mx.int32)[:, None, None]
    pids = mx.maximum(page_table[b_idx, lp], 0)  # [B, S, W]
    h_idx = mx.arange(H_kv, dtype=mx.int32)[None, :, None, None]
    k_sel = k_pages[pids[:, None, :, :], h_idx, ip[:, None, :, :], :]  # [B, H_kv, S, W, D]
    v_sel = v_pages[pids[:, None, :, :], h_idx, ip[:, None, :, :], :]  # [B, H_kv, S, W, D]
    q_g = q.reshape(B, H_kv, rep, S, 1, D)
    scores = (
        mx.matmul(
            q_g.astype(mx.float32),
            mx.swapaxes(k_sel.astype(mx.float32), -1, -2)[:, :, None, :, :, :],
        )
        * float(scale)
    )
    scores = mx.where(
        token_ok[:, None, None, :, None, :],
        scores,
        mx.array(-mx.inf, dtype=mx.float32),
    )
    probs = mx.softmax(scores, axis=-1).astype(q.dtype)
    out = mx.matmul(probs, v_sel[:, :, None, :, :, :])
    return out.reshape(B, H_q, S, D)


class Attention(nn.Module):
    """Gated GQA (qwen3_5 style: double-width q_proj, sigmoid output gate,
    per-head q/k RMSNorm, partial rotary) masked by the QSA indexer.

    Every lane applies the output gate through attention_gate: on a verify
    forward an eager call takes the same sigmoid lowering as the compiled
    verifier's trace (in bfloat16 MLX 0.32.2's fused and standalone sigmoid
    differ at -6.84375; mtplx/attention_math.py); elsewhere it is
    ``out * mx.sigmoid(gate)``. This class never reaches the dense attention
    hook of mtplx/attention_split.py, which applies the same contract."""

    # The QSA indexer mask is part of this module's semantics (and __call__
    # takes (x, cache)): any generic dense-SDPA rewrite that replaces
    # __call__ would silently drop the sparse selection. attention_split
    # honors this and never hooks the class.
    _mtplx_generic_sdpa_rewrites_unsupported = True

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            args.hidden_size, self.n_heads * self.head_dim * 2, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = QSAIndexer(args) if args.indexer_n_heads else None
        self._inv_freq, self._rope_attention_scaling = (
            _rope_inv_freq_and_scaling_for(args)
        )
        rotary_pairs = int(args.rotary_dim) // 2
        self._mrope_axes = (
            mx.array(
                _build_mrope_axes(
                    args.mrope_section,
                    args.mrope_interleaved,
                    rotary_pairs=rotary_pairs,
                ),
                dtype=mx.int32,
            )
            if args.mrope_section and sum(args.mrope_section) <= rotary_pairs
            else None
        )

    def _indexer_select(self, x, pos_start, cache, qk_rows, draft_rows: bool):
        """The indexer's answer for this forward; its selection itself when
        ``draft_rows`` (launch cut qsa_draft_rows)."""

        if not draft_rows:
            return self.indexer(x, pos_start, cache, qk_rows=qk_rows)
        token = _QSA_DRAFT_ROWS.set(True)
        try:
            return self.indexer(x, pos_start, cache, qk_rows=qk_rows)
        finally:
            _QSA_DRAFT_ROWS.reset(token)

    def _verify_glue_rope(self, rows: int) -> bool:
        """True when ``MTPLX_QWEN4_VERIFY_GLUE``'s ``qsa_rope`` serves this call.

        Host-only, from the verdict the install probe recorded at model build
        outside any trace.  Width is a NARROWING, not a failure: the kernel is
        a latency play on the 1..8-row decode/verify window and prefill is a
        regime nothing here has measured, so prefill keeps the stock chain.
        """

        if not qwen4_verify_glue_enabled("qsa_rope"):
            return False
        from mtplx import qwen4_verify_glue as _glue

        if not _glue.serves_rows(rows):
            return False
        return _glue.qsa_rope_installed()

    def _call_batched(self, x: mx.array, cache: BatchedQSACache) -> mx.array:
        """Concurrent ragged-offset batched QSA attention (``B = 1..24``, AR and MTP verify)."""

        B, S, _ = x.shape
        pos_arr = getattr(cache, "compiled_offsets", None)
        if pos_arr is None:
            pos_arr = mx.array(cache.offsets, dtype=mx.int32)
            kv_lens = [p + int(S) for p in cache.offsets]
            kv_len_arr = mx.array(kv_lens, dtype=mx.int32)
        else:
            if getattr(cache, "is_paged", False):
                kv_lens = [
                    int(
                        getattr(
                            cache,
                            "compiled_kv_cap",
                            int(cache.page_table_array().shape[1]) * int(cache.page_size),
                        )
                    )
                ]
            else:
                kv_lens = [int(cache.keys.shape[2])]
            kv_len_arr = pos_arr + int(S)
        rope_starts = pos_arr
        if cache.rope_delta is not None and self._mrope_axes is not None:
            rope_starts = pos_arr + cache.rope_delta

        fused = getattr(self, "qkv_fused", None)
        if fused is not None:
            outs = fused(x)
            if len(outs) == 4:
                q, k, v, idx_rows = outs
            else:
                q, k, v = outs
                idx_rows = None
            sel_mask = (
                self.indexer._call_batched(x, cache, idx_rows)
                if self.indexer is not None
                else ("batched_dense", pos_arr)
            )
        else:
            sel_mask = (
                self.indexer._call_batched(x, cache, None)
                if self.indexer is not None
                else ("batched_dense", pos_arr)
            )
            q = _linear(self.q_proj, x)
            k = _linear(self.k_proj, x)
            v = _linear(self.v_proj, x)

        q, gate_heads = mx.split(q.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate_heads.reshape(B, S, -1)
        k = k.reshape(B, S, self.n_kv_heads, -1)
        v = v.reshape(B, S, self.n_kv_heads, -1)

        if (
            _qsa_dense_verify_fused_enabled()
            and 1 <= int(S) <= 16
            and not self.training
            and _is_gpu_metal_context()
            and self.head_dim in (128, 256)
            and q.dtype in (mx.bfloat16, mx.float16)
            and k.dtype == q.dtype
            and self.q_norm.weight.dtype == q.dtype
            and self.k_norm.weight.dtype == q.dtype
        ):
            from mtplx.kernels.qsa_dense_verify_fused import fused_qk_norm_mrope

            q, k = fused_qk_norm_mrope(
                q,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self._inv_freq,
                pos_start=rope_starts,
                eps=float(self.q_norm.eps),
                attention_scaling=float(self._rope_attention_scaling),
                head_major=True,
            )
            v = v.transpose(0, 2, 1, 3)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
            positions = rope_starts[:, None] + mx.arange(S, dtype=mx.int32)[None, :]
            q = _apply_partial_rope_batched(
                q, positions, self._inv_freq, self._rope_attention_scaling
            )
            k = _apply_partial_rope_batched(
                k, positions, self._inv_freq, self._rope_attention_scaling
            )
            q = q.transpose(0, 2, 1, 3)
            k = k.transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)

        bank_k, bank_v = cache.update_kv_batched(k, v)
        if _QSA_HISTORY_ONLY.get():
            return None

        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "batched_gather_rows":
            _, tok_idx, tok_ok, _ = sel_mask
            from mtplx.kernels import qsa_rows_attend

            if getattr(cache, "is_paged", False):
                pt = cache.page_table_array()
                if _is_gpu_metal_context() and qsa_rows_attend.paged_batched_geometry_served(
                    q, bank_k, pt, tok_idx, self.indexer.ratio, page_size=cache.page_size
                ):
                    out = qsa_rows_attend.paged_batched_attention(
                        q, bank_k, bank_v, pt, tok_idx, tok_ok, self.scale, page_size=cache.page_size
                    )
                else:
                    out = _qsa_paged_batched_rows_gather_attention_fallback(
                        q, bank_k, bank_v, pt, tok_idx, tok_ok, self.scale, page_size=cache.page_size
                    )
            elif _is_gpu_metal_context() and qsa_rows_attend.batched_geometry_served(
                q, bank_k, tok_idx, self.indexer.ratio
            ):
                out = qsa_rows_attend.batched_attention(
                    q, bank_k, bank_v, tok_idx, tok_ok, self.scale
                )
            else:
                out = _qsa_batched_rows_gather_attention_fallback(
                    q, bank_k, bank_v, tok_idx, tok_ok, self.scale
                )
            out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
            return _linear(self.o_proj, attention_gate(out, gate))

        # Batched dense causal (all slots within QSA budget): use fused Metal
        # ragged-kv_len kernel when geometry matches, else portable SDPA.
        t_max = max(kv_lens)
        if getattr(cache, "is_paged", False):
            dense_k, dense_v = cache.materialize_dense_kv(t_max)
        else:
            dense_k, dense_v = bank_k, bank_v
        if (
            _qsa_dense_verify_fused_enabled()
            and 1 <= int(S) <= 16
            and not self.training
            and _is_gpu_metal_context()
        ):
            from mtplx.kernels.qsa_dense_verify_fused import (
                qsa_dense_verify_fused,
                qsa_dense_verify_supported,
            )

            if qsa_dense_verify_supported(q, dense_k, dense_v, gate_heads):
                out = qsa_dense_verify_fused(
                    q,
                    dense_k,
                    dense_v,
                    gate_heads,
                    scale=self.scale,
                    kv_len=kv_len_arr,
                )
                return _linear(self.o_proj, out)

        k_live = dense_k[:, :, :t_max, :]
        v_live = dense_v[:, :, :t_max, :]
        qpos = pos_arr[:, None] + mx.arange(S, dtype=mx.int32)[None, :]  # [B, S]
        tpos = mx.arange(t_max, dtype=mx.int32)[None, None, :]  # [1, 1, t_max]
        mask = (tpos <= qpos[:, :, None])[:, None, :, :]  # [B, 1, S, t_max]
        out = mx.fast.scaled_dot_product_attention(
            q, k_live, v_live, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return _linear(self.o_proj, attention_gate(out, gate))

    def __call__(self, x: mx.array, cache: QSACache) -> mx.array:
        if isinstance(cache, BatchedQSACache):
            return self._call_batched(x, cache)
        pre = self._call_single_pre_o_proj(x, cache)
        return None if pre is None else _linear(self.o_proj, pre)

    def forward_packed(
        self,
        x: mx.array,
        spans: Sequence[tuple[int, int]],
        caches: Sequence[QSACache],
        *,
        rows_targets: Optional[Sequence[int]] = None,
    ) -> mx.array:
        """Packed multi-request QSA: 1x shared QKV/indexer/O GEMMs, per-span attention & cache."""
        B, T_total, _ = x.shape
        if B != 1:
            raise ValueError(f"Attention.forward_packed expects B=1 packed sequence, got B={B}")
        fused = getattr(self, "qkv_fused", None)
        if fused is not None:
            outs = fused(x)
            if len(outs) == 4:
                q_all, k_all, v_all, idx_rows_all = outs
            else:
                q_all, k_all, v_all = outs
                idx_rows_all = None
        else:
            q_all = _linear(self.q_proj, x)
            k_all = _linear(self.k_proj, x)
            v_all = _linear(self.v_proj, x)
            idx_rows_all = None
        if self.indexer is not None and idx_rows_all is None:
            idx_rows_all = self.indexer.index_qk_proj(x)

        pre_parts: list[mx.array] = []
        for idx_r, ((s_r, e_r), c_r) in enumerate(zip(spans, caches)):
            idx_r_arr = None if idx_rows_all is None else idx_rows_all[:, s_r:e_r, :]
            if rows_targets is not None:
                row_tgt = max(0, int(rows_targets[idx_r]))
                row_scope = qsa_rows_target(row_tgt)
            else:
                row_scope = contextlib.nullcontext()
            with row_scope:
                pre_r = self._call_single_pre_o_proj(
                    x[:, s_r:e_r, :],
                    c_r,
                    pre_qkv=(
                        q_all[:, s_r:e_r, :],
                        k_all[:, s_r:e_r, :],
                        v_all[:, s_r:e_r, :],
                        idx_r_arr,
                    ),
                )
            pre_parts.append(pre_r)
        pre_all = pre_parts[0] if len(pre_parts) == 1 else mx.concatenate(pre_parts, axis=1)
        return _linear(self.o_proj, pre_all)

    def _call_single_pre_o_proj(
        self,
        x: mx.array,
        cache: QSACache,
        *,
        pre_qkv: Optional[tuple[mx.array, mx.array, mx.array, Optional[mx.array]]] = None,
    ) -> Optional[mx.array]:
        B, S, _ = x.shape
        pos_start = cache.offset
        # A fixed-capacity bank (the compiled verify lane) owns its rotary
        # origin: the logical offset for a text request, offset + the image
        # delta otherwise. On that lane the request context is never read: a
        # table or a delta read here would be baked into a verify trace that
        # every request of the process replays. ``pos_start`` stays the KV
        # index for the masks, the selection and the writes below.
        fixed = bool(getattr(cache, "fixed_capacity", False))
        vrope = None if fixed else vision_rope_state()
        vrope_overlaps = (
            vrope is not None
            and self._mrope_axes is not None
            and int(pos_start) < _vision_rope_table_len(vrope)
        )
        if fixed:
            rope_start = cache.rope_offset
        elif vrope is not None and self._mrope_axes is not None and not vrope_overlaps:
            rope_start = pos_start + int(vrope[1])
        else:
            rope_start = pos_start
        # Launch cut qsa_draft_rows: a one-row step past 32K rows asks the
        # indexer for its selection instead of a mask.
        draft_rows = (
            S == 1
            and not fixed
            and self.indexer is not None
            and _qsa_draft_rows_wanted(self, x, pos_start + 1)
        )

        if pre_qkv is not None:
            q, k, v, idx_rows = pre_qkv
            sel_mask = (
                self._indexer_select(x, pos_start, cache, idx_rows, draft_rows)
                if self.indexer is not None
                else None
            )
        else:
            fused = getattr(self, "qkv_fused", None)
            if fused is not None:
                # One shared-input GEMV replaces q/k/v (+ indexer qk when its
                # pack precision matches; the v2.10 artifact's 4-bit group-64
                # indexer can therefore join this dispatch). Row-concat is
                # bit-exact per row; MTPLX_FUSED_QSA_QKV sanitize fusion.
                outs = fused(x)
                if len(outs) == 4:
                    q, k, v, idx_rows = outs
                else:
                    q, k, v = outs
                    idx_rows = None
                sel_mask = (
                    self._indexer_select(x, pos_start, cache, idx_rows, draft_rows)
                    if self.indexer is not None
                    else None
                )
            else:
                sel_mask = None
                if self.indexer is not None:
                    sel_mask = self._indexer_select(x, pos_start, cache, None, draft_rows)
                q = _linear(self.q_proj, x)
                k = _linear(self.k_proj, x)
                v = _linear(self.v_proj, x)

        q, gate_heads = mx.split(q.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate_heads.reshape(B, S, -1)
        k = k.reshape(B, S, self.n_kv_heads, -1)
        v = v.reshape(B, S, self.n_kv_heads, -1)

        q_head_major = False
        k_head_major = False
        if (
            _qsa_dense_verify_fused_enabled()
            and not vrope_overlaps
            and B == 1
            and 1 <= int(S) <= 16
            and not self.training
            and _is_gpu_metal_context()
            and self.head_dim in (128, 256)
            and q.dtype in (mx.bfloat16, mx.float16)
            and k.dtype == q.dtype
            and self.q_norm.weight.dtype == q.dtype
            and self.k_norm.weight.dtype == q.dtype
        ):
            from mtplx.kernels.qsa_dense_verify_fused import fused_qk_norm_mrope

            q, k = fused_qk_norm_mrope(
                q,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                self._inv_freq,
                pos_start=rope_start,
                eps=float(self.q_norm.eps),
                attention_scaling=float(self._rope_attention_scaling),
                head_major=True,
            )
            q_head_major = True
            k_head_major = True
            cos = sin = None
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
            if vrope_overlaps and self._mrope_axes is not None:
                # Vision request on a stock cache: image tokens rope at (t, h, w)
                # grid positions from the request's M-RoPE table; spans past the
                # table (decode continuation / Turn 2..N follow-ups) use plain
                # equal-axes rope at sequence_index + delta above/below.
                table, delta = vrope
                cos, sin = _vision_chunk_cos_sin(
                    table,
                    delta,
                    pos_start,
                    int(S),
                    self._inv_freq,
                    self._mrope_axes,
                    self._rope_attention_scaling,
                )
            elif not vrope_overlaps and self._verify_glue_rope(int(S)):
                # MTPLX_QWEN4_VERIFY_GLUE item 'qsa_rope': the table build and
                # both rotations as ONE dispatch. Same arithmetic, same order --
                # the install probe proved it bit-exact against whichever stock
                # spelling this process armed.
                from mtplx.kernels import launch_cuts
                from mtplx.kernels.qwen4_m4_rope import rope_qk

                # Launch cut qsa_q_heads: the kernel writes the query in the
                # [B, heads, S, dim] layout it is transposed to below, so an SDPA
                # head chunk is a contiguous block instead of a copy.
                q_head_major = launch_cuts.serves("qsa_q_heads")
                if q_head_major:
                    launch_cuts.engaged("qsa_q_heads")
                rotated_q, k = rope_qk(
                    q,
                    k,
                    self._inv_freq,
                    pos_start=rope_start,
                    attention_scaling=self._rope_attention_scaling,
                    head_major=q_head_major,
                )
                q = rotated_q
                cos = sin = None
            elif qwen4_opdiet_enabled("rope"):
                # Text rope: one half-width table per (rope_start, S) instead of
                # a full-width table per consumer. For a text request the indexer
                # above already asked for this exact table, so this is a memo hit
                # inside the layer.
                cos, sin = _shared_rope_cos_sin_half(
                    rope_start, int(S), self._inv_freq, self._rope_attention_scaling
                )
                q = _apply_partial_rope_half(q, cos, sin)
                k = _apply_partial_rope_half(k, cos, sin)
                cos = sin = None
            else:
                # ``rope_start`` may be a graph tensor (fixed compiled verify bank).
                positions = rope_start + mx.arange(S, dtype=mx.int32)
                cos, sin = _rope_cos_sin(
                    positions, self._inv_freq, self._rope_attention_scaling
                )
        if cos is not None:
            q = _apply_partial_rope(q, cos, sin)
            k = _apply_partial_rope(k, cos, sin)

        if not q_head_major:
            q = q.transpose(0, 2, 1, 3)
        if not k_head_major:
            k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        if not fixed:
            # A fixed bank's leaves are inputs and outputs of every compiled
            # replay, so they never build a backlog; see the helper.
            k = _after_index_block_writes(k, cache)
        kv_i8 = getattr(cache, "kv_i8", None)
        if kv_i8 is not None:
            if not fixed and hasattr(cache, "_growth_rows"):
                need_rows = int(pos_start) + int(S)
                if need_rows > kv_i8.capacity:
                    target_cap = cache._growth_rows(need_rows, kv_i8.capacity, 0)
                    cache.kv_i8 = kv_i8.with_capacity(target_cap, valid_len=int(pos_start))
                    kv_i8 = cache.kv_i8
            kv_i8.append(k, v, pos_start)
            cache.kv.offset = pos_start + S
            if not fixed and hasattr(cache, "_kv_dtype"):
                cache._kv_dtype = k.dtype
            if _QSA_HISTORY_ONLY.get():
                # Draft-head history append: the cache holds this chunk now, and
                # the caller evaluates the cache arrays instead of an output.
                return None
            T = int(cache.capacity) if fixed else int(cache.kv.offset)
            k = None
            v = None
        else:
            k, v = cache.kv.update_and_fetch(k, v)
            k, v = cache.attention_kv(k, v, S) if fixed else (k, v)
            if _QSA_HISTORY_ONLY.get():
                # Draft-head history append: the cache holds this chunk now, and
                # the caller evaluates the cache arrays instead of an output.
                return None
            T = k.shape[2]

        mtp_win_start: Optional[int] = None
        mtp_win_end: Optional[int] = None
        mtp_win_traced: Optional[tuple[int, int]] = None
        mtp_win_base_sel: Any = None
        mtp_win_gather_ctx: Optional[tuple[mx.array, mx.array, mx.array, int]] = None
        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "mtp_window":
            mtp_win_start = int(sel_mask[1])
            mtp_win_end = int(sel_mask[2]) if len(sel_mask) >= 3 else int(T)
            sel_mask = None
        elif isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "mtp_window_fixed":
            mtp_win_traced = (int(sel_mask[1]), int(sel_mask[2]))
            mtp_win_base_sel = sel_mask[3]
            sel_mask = None
        elif self.indexer is None:
            if fixed:
                fixed_win = _resolve_mtp_attention_window_fixed(pos_start, int(S), int(T))
                if fixed_win is not None:
                    if fixed_win[0] == "eager":
                        mtp_win_start = fixed_win[1]
                        mtp_win_end = fixed_win[2]
                    else:
                        mtp_win_traced = (int(fixed_win[1]), int(fixed_win[2]))
            else:
                mtp_win = _active_mtp_attention_window(int(T), int(S))
                if mtp_win is not None:
                    mtp_win_start = max(0, int(T) - int(mtp_win))
                    mtp_win_end = int(T)

        if mtp_win_traced is not None:
            # Dynamic live-length guard for compiled fixed-capacity MTP banks:
            # below min_ctx live tokens (e.g. 65,536 on a 1,048,576 bank), keep
            # the full live history; activate the trailing eff_win slice only
            # once pos_start + S > min_ctx.
            eff_win, min_ctx = mtp_win_traced
            cap_i = int(T)
            if 0 < eff_win < cap_i:
                pos_s = (
                    pos_start.reshape(()).astype(mx.int32)
                    if isinstance(pos_start, mx.array)
                    else mx.array(int(pos_start), dtype=mx.int32)
                )
                t_live_arr = pos_s + mx.array(int(S), dtype=mx.int32)
                use_win = t_live_arr > mx.array(min_ctx, dtype=mx.int32)
                qpos = pos_s + mx.arange(int(S), dtype=mx.int32)
                win_start = mx.maximum(
                    t_live_arr - mx.array(eff_win, dtype=mx.int32),
                    mx.array(0, dtype=mx.int32),
                )
                if (
                    isinstance(mtp_win_base_sel, tuple)
                    and mtp_win_base_sel
                    and mtp_win_base_sel[0] == "gather_rows"
                ):
                    sel_mask = mtp_win_base_sel
                    start_clamped = mx.minimum(
                        win_start,
                        mx.array(cap_i - eff_win, dtype=mx.int32),
                    )
                    mtp_win_gather_ctx = (use_win, start_clamped, qpos, eff_win)
                elif mtp_win_base_sel is None or (
                    isinstance(mtp_win_base_sel, tuple)
                    and mtp_win_base_sel
                    and mtp_win_base_sel[0] == "dense_causal_fused"
                ):
                    tpos = mx.arange(cap_i, dtype=mx.int32)
                    lower = mx.where(use_win, win_start, mx.array(0, dtype=mx.int32))
                    sel_mask = (
                        (tpos[None, :] >= lower) & (tpos[None, :] <= qpos[:, None])
                    )[None, None]
                else:
                    mask_w = int(mtp_win_base_sel.shape[-1])
                    tpos = mx.arange(mask_w, dtype=mx.int32)
                    win_mask = (
                        (tpos[None, :] >= win_start) & (tpos[None, :] <= qpos[:, None])
                    )[None, None]
                    sel_mask = mx.where(use_win, win_mask, mtp_win_base_sel)
            else:
                sel_mask = mtp_win_base_sel
        elif mtp_win_start is not None and mtp_win_end is not None:
            end_i = min(int(mtp_win_end), int(T))
            start_i = max(0, int(mtp_win_start))
            if start_i < end_i and (start_i > 0 or end_i < int(T)):
                # RoPE already used the exact absolute pos_start above; shift
                # only the causal mask origin into the trailing window slice.
                k = k[:, :, start_i:end_i, :]
                v = v[:, :, start_i:end_i, :]
                pos_start = (end_i - int(S)) - start_i
                T = k.shape[2]

        if vrope is not None and not vision_qsa_enabled():
            # Diagnostic rollback only. The reference model applies QSA to
            # images too; dropping selection changed its attention function.
            sel_mask = None

        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "draft_rows":
            # Launch cut qsa_draft_rows: the stock call's two passes over the
            # visible rows only, read in the cache's own buffers.
            from mtplx.kernels import launch_cuts, qsa_draft_rows

            _, blk_ids, tail_start = sel_mask
            if kv_i8 is not None and B == 1 and int(S) == 1 and not self.training and _is_gpu_metal_context():
                from mtplx.kernels.kv_int8_nax_attend import kv_int8_nax_attend_tokens

                tok_idx, tok_ok = _qsa_single_row_blocks_to_token_lists(
                    blk_ids, int(tail_start), int(T), self.indexer.ratio
                )
                fuse_gate = gate_heads is not None and gate_heads.dtype == q.dtype
                out = kv_int8_nax_attend_tokens(
                    q,
                    kv_i8.k_i8,
                    kv_i8.k_sc,
                    kv_i8.v_i8,
                    kv_i8.v_sc,
                    tok_idx,
                    tok_ok,
                    scale=self.scale,
                    kv_len=pos_start,
                    kv_len_bias=S,
                    gate=gate_heads if fuse_gate else None,
                )
                launch_cuts.engaged("kv_int8_nax_attend")
                if fuse_gate:
                    return out.reshape(B, S, -1)
                return _attention_epilogue([out], gate_heads, gate, B, S)
            if kv_i8 is not None:
                sel_mask = qsa_draft_rows.dense_mask(blk_ids, tail_start, int(T), self.indexer.ratio)
            else:
                keys, values = cache.kv.keys, cache.kv.values
                if qsa_draft_rows.serves(q, keys, values, int(T)):
                    launch_cuts.engaged(qsa_draft_rows.CUT)
                    out = qsa_draft_rows.attention(
                        q, keys, values, blk_ids, tail_start, int(T), self.scale,
                        ratio=self.indexer.ratio,
                    )
                    return _attention_epilogue([out], gate_heads, gate, B, S)
                launch_cuts.declined(qsa_draft_rows.CUT, "layout")
                sel_mask = qsa_draft_rows.dense_mask(blk_ids, tail_start, int(T), self.indexer.ratio)

        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "flash":
            # Block-sparse flash attention over the indexer's exact visible
            # set. Reads the cache BACKING arrays in place at their
            # allocation stride — the :T slice above is non-contiguous, and
            # forcing it contiguous would copy the entire KV.
            from mtplx.kernels.qsa_flash_skip import (
                qsa_flash_skip,
                qsa_flash_skip_supported,
            )

            _, blk_idx, tail_start = sel_mask
            if kv_i8 is not None and B == 1 and int(S) == 1 and not self.training and _is_gpu_metal_context():
                from mtplx.kernels import launch_cuts
                from mtplx.kernels.kv_int8_nax_attend import kv_int8_nax_attend_tokens

                tok_idx, tok_ok = _qsa_single_row_blocks_to_token_lists(
                    blk_idx, int(tail_start), int(T), self.indexer.ratio
                )
                fuse_gate = gate_heads is not None and gate_heads.dtype == q.dtype
                out = kv_int8_nax_attend_tokens(
                    q,
                    kv_i8.k_i8,
                    kv_i8.k_sc,
                    kv_i8.v_i8,
                    kv_i8.v_sc,
                    tok_idx,
                    tok_ok,
                    scale=self.scale,
                    kv_len=pos_start,
                    kv_len_bias=S,
                    gate=gate_heads if fuse_gate else None,
                )
                launch_cuts.engaged("kv_int8_nax_attend")
                if fuse_gate:
                    return out.reshape(B, S, -1)
                return _attention_epilogue([out], gate_heads, gate, B, S)
            if kv_i8 is not None:
                from mtplx.kernels import qsa_draft_rows

                sel_mask = qsa_draft_rows.dense_mask(blk_idx, tail_start, int(T), self.indexer.ratio)
            else:
                q_row = q.reshape(self.n_heads, self.head_dim)
                if qsa_flash_skip_supported(
                    q_row,
                    cache.kv.keys,
                    cache.kv.values,
                    compress_ratio=self.indexer.ratio,
                ):
                    out = qsa_flash_skip(
                        q_row,
                        cache.kv.keys,
                        cache.kv.values,
                        blk_idx,
                        T,
                        tail_start,
                        self.scale,
                        compress_ratio=self.indexer.ratio,
                    )
                    out = out.reshape(B, S, -1)
                    return attention_gate(out, gate)
                _note_demotion(
                    "qwen4_kernel_capability_fallback",
                    f"qsa_flash_skip declined Hq={self.n_heads}, Hkv={self.n_kv_heads}, "
                    f"HD={self.head_dim}, ratio={self.indexer.ratio}",
                )
                sel_mask = None

        mask_rows = None
        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "flash_prefill":
            # Large-S prefill consumes compact per-row block selections
            # directly from the full cache backing.  This is the point of the
            # prefill port: no [S,T] selection expansion and no per-row K/V
            # gather on the supported hardware geometry.
            from mtplx.kernels.qsa_prefill_flash import (
                qsa_prefill_flash,
                qsa_prefill_flash_supported,
            )

            _, block_ids, block_valid = sel_mask
            if kv_i8 is not None:
                if B == 1 and not self.training and _is_gpu_metal_context():
                    from mtplx.kernels import launch_cuts
                    from mtplx.kernels.kv_int8_nax_attend import (
                        MAX_Q_LEN,
                        kv_int8_nax_attend_tokens,
                    )

                    chunks: list[mx.array] = []
                    tile_rows = max(1, int(MAX_Q_LEN))
                    for s0 in range(0, int(S), tile_rows):
                        s1 = min(int(S), s0 + tile_rows)
                        tok_idx, tok_ok = _qsa_blocks_to_token_lists(
                            block_ids[s0:s1],
                            block_valid[s0:s1],
                            pos_start=int(pos_start) + s0,
                            total_tokens=int(T),
                            compress_ratio=self.indexer.ratio,
                        )
                        chunks.append(
                            kv_int8_nax_attend_tokens(
                                q[:, :, s0:s1, :],
                                kv_i8.k_i8,
                                kv_i8.k_sc,
                                kv_i8.v_i8,
                                kv_i8.v_sc,
                                tok_idx,
                                tok_ok,
                                scale=self.scale,
                                kv_len=int(T),
                                kv_len_bias=0,
                            )
                        )
                    launch_cuts.engaged("kv_int8_nax_attend")
                    out = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
                    return _attention_epilogue([out], gate_heads, gate, B, S)
                sel_mask = _qsa_blocks_to_dense_mask(
                    block_ids,
                    block_valid,
                    pos_start=int(pos_start),
                    total_tokens=int(T),
                    compress_ratio=self.indexer.ratio,
                )
            else:
                if os.environ.get("MTPLX_QWEN4_PREFILL_SELECT_STATS"):
                    # Diagnostic only (mtplx.kernels.prefill_select_stats): how
                    # much neighbouring rows' selections overlap.  Never a speed run.
                    from mtplx.kernels import prefill_select_stats

                    prefill_select_stats.note(
                        block_ids, block_valid, pos_start=pos_start, total_tokens=T
                    )

                def _qsa_flash_supported() -> bool:
                    return _qsa_flash_serves(
                        q,
                        cache.kv.keys,
                        cache.kv.values,
                        block_ids,
                        block_valid,
                        pos_start=pos_start,
                        total_tokens=T,
                        scale=self.scale,
                        compress_ratio=self.indexer.ratio,
                    )

                def _qsa_flash_call():
                    if os.environ.get("MTPLX_QWEN4_PREFILL_SPARSE_GROUPS"):
                        # Groups of neighbouring rows from the union of their
                        # blocks (mtplx.kernels.prefill_sparse_groups, class C,
                        # off unless the switch names a group size); it declines
                        # with None and the per-row kernel below serves.
                        from mtplx.kernels import prefill_sparse_groups

                        grouped = prefill_sparse_groups.attend(
                            q,
                            cache.kv.keys,
                            cache.kv.values,
                            block_ids,
                            block_valid,
                            pos_start=pos_start,
                            total_tokens=T,
                            scale=self.scale,
                        )
                        if grouped is not None:
                            return grouped
                    if os.environ.get("MTPLX_QWEN4_PREFILL_ATTENTION_DUMP"):
                        # Diagnostic only: write this call's inputs for an offline
                        # comparison of the lanes (mtplx.kernels.qsa_prefill_dump).
                        from mtplx.kernels import qsa_prefill_dump

                        qsa_prefill_dump.write(
                            q,
                            cache.kv.keys,
                            cache.kv.values,
                            block_ids,
                            block_valid,
                            pos_start=pos_start,
                            total_tokens=T,
                            scale=self.scale,
                        )
                    from mtplx.kernels import qsa_nax_half2, qsa_rows_attend

                    if qsa_nax_half2.qsa_nax_half2_supported(
                        q,
                        cache.kv.keys,
                        cache.kv.values,
                        compress_ratio=self.indexer.ratio,
                        check_device=True,
                    ):
                        return qsa_nax_half2.qsa_nax_half2(
                            q,
                            cache.kv.keys,
                            cache.kv.values,
                            block_ids,
                            block_valid,
                            pos_start=pos_start,
                            total_tokens=T,
                            scale=self.scale,
                            compress_ratio=self.indexer.ratio,
                            paired=qsa_rows_attend.paired_prefill_override(),
                        )
                    return qsa_prefill_flash(
                        q,
                        cache.kv.keys,
                        cache.kv.values,
                        block_ids,
                        block_valid,
                        pos_start=pos_start,
                        total_tokens=T,
                        scale=self.scale,
                        compress_ratio=self.indexer.ratio,
                    )

                def _qsa_direct_supported() -> bool:
                    return _qsa_direct_serves(
                        q,
                        k,
                        v,
                        block_ids,
                        block_valid,
                        pos_start=pos_start,
                        total_tokens=T,
                        scale=self.scale,
                        compress_ratio=self.indexer.ratio,
                        block_topk=self.indexer.block_topk,
                    )

                def _qsa_direct_call():
                    from mtplx.kernels.qsa_prefill_direct import qsa_prefill_direct

                    out = qsa_prefill_direct(
                        q,
                        k,
                        v,
                        block_ids,
                        block_valid,
                        pos_start=pos_start,
                        total_tokens=T,
                        scale=self.scale,
                        compress_ratio=self.indexer.ratio,
                        block_topk=self.indexer.block_topk,
                    )
                    return out

                def _qsa_gather_call():
                    return _qsa_prefill_gather_attention(
                        q,
                        cache.kv.keys,
                        cache.kv.values,
                        block_ids,
                        block_valid,
                        pos_start=pos_start,
                        total_tokens=T,
                        compress_ratio=self.indexer.ratio,
                        scale=self.scale,
                        tile_rows=_qsa_prefill_gather_tile_rows(),
                    )

                out = _qsa_prefill_dispatch_tier(
                    flash_supported=_qsa_flash_supported,
                    flash_call=_qsa_flash_call,
                    direct_supported=_qsa_direct_supported,
                    direct_call=_qsa_direct_call,
                    gather_enabled=_qsa_prefill_gather_enabled(),
                    gather_call=_qsa_gather_call,
                )
                if out is not None:
                    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
                    return attention_gate(out, gate)

                # Static unsupported geometry falls back exactly.  Once the
                # supported kernel is dispatched, failures propagate instead of
                # being hidden behind a dense retry.
                def mask_rows(start: int, stop: int) -> mx.array:
                    return _qsa_blocks_to_dense_mask(
                        block_ids[start:stop],
                        block_valid[start:stop],
                        pos_start=int(pos_start) + start,
                        total_tokens=int(T),
                        compress_ratio=self.indexer.ratio,
                    )

                sel_mask = mask_rows(0, int(S))  # lazy: in slices nobody asks for it

        if isinstance(sel_mask, tuple) and sel_mask and sel_mask[0] == "gather_rows":
            # Rows-gather lane (S>1): each verify/pipeline row reads only
            # its own selected blocks + tail instead of the full context
            # through a dense [S, T] mask. See _qsa_rows_gather_attention
            # (adapting community PR #380 by @maceip).
            _, tok_idx, tok_ok = sel_mask
            from mtplx.kernels import qsa_rows_attend

            # Launch cut qsa_rows_attend: the two products read the listed
            # rows in the bank itself, so the gathered K/V copies are never
            # made. A fixed bank on this lane hands its whole leaves over; any
            # other cache's ``k``/``v`` are strided slices of its backing
            # arrays, and the token lists index those backings directly.
            bank_k, bank_v = (
                (k, v)
                if fixed
                else (getattr(cache.kv, "keys", None), getattr(cache.kv, "values", None))
            )
            from mtplx.kernels import qsa_nax_half2, qsa_nax_split_verify

            if kv_i8 is not None and _is_gpu_metal_context():
                from mtplx.kernels import launch_cuts
                from mtplx.kernels.kv_int8_nax_attend import (
                    MAX_Q_LEN,
                    kv_int8_nax_attend_tokens,
                )

                if int(S) <= int(MAX_Q_LEN):
                    fuse_gate = (
                        mtp_win_gather_ctx is None
                        and gate_heads is not None
                        and gate_heads.dtype == q.dtype
                    )
                    out = kv_int8_nax_attend_tokens(
                        q,
                        kv_i8.k_i8,
                        kv_i8.k_sc,
                        kv_i8.v_i8,
                        kv_i8.v_sc,
                        tok_idx,
                        tok_ok,
                        scale=self.scale,
                        kv_len=pos_start,
                        kv_len_bias=S,
                        gate=gate_heads if fuse_gate else None,
                    )
                    launch_cuts.engaged("kv_int8_nax_attend")
                    if fuse_gate:
                        return out.reshape(B, S, -1)
                else:
                    tile_rows = max(1, int(MAX_Q_LEN))
                    chunks = [
                        kv_int8_nax_attend_tokens(
                            q[:, :, s0 : min(int(S), s0 + tile_rows), :],
                            kv_i8.k_i8,
                            kv_i8.k_sc,
                            kv_i8.v_i8,
                            kv_i8.v_sc,
                            tok_idx[s0 : min(int(S), s0 + tile_rows)],
                            tok_ok[s0 : min(int(S), s0 + tile_rows)],
                            scale=self.scale,
                            kv_len=pos_start,
                            kv_len_bias=S,
                        )
                        for s0 in range(0, int(S), tile_rows)
                    ]
                    launch_cuts.engaged("kv_int8_nax_attend")
                    out = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
            elif kv_i8 is not None:
                from mtplx.kernels import launch_cuts

                launch_cuts.declined("kv_int8_nax_attend", "non_metal_gather_rows")
                k, v = kv_i8.dequant_slice(0, int(T), q.dtype)
                out = _qsa_rows_gather_attention(
                    q,
                    k,
                    v,
                    tok_idx,
                    tok_ok,
                    self.scale,
                    _qsa_rows_gather_kv_route(cache, S),
                )
            elif (
                isinstance(bank_k, mx.array)
                and isinstance(bank_v, mx.array)
                and tuple(bank_v.shape) == tuple(bank_k.shape)
                and int(bank_k.shape[2]) >= int(T)
                and qsa_nax_split_verify.proof_admitted()
                and (
                    qsa_nax_split_verify.explicitly_enabled()
                    or qsa_nax_split_verify.smode_active()
                    or qsa_nax_split_verify.serves_tokens(
                        q, bank_k, bank_v, tok_idx, tok_ok, check_device=False
                    )
                )
                and qsa_nax_half2.qsa_nax_half2_supported(
                    q, bank_k, bank_v, compress_ratio=1, check_device=True
                )
            ):
                out = qsa_nax_half2.qsa_nax_half2_tokens(
                    q, bank_k, bank_v, tok_idx, tok_ok, scale=self.scale
                )
            elif (
                isinstance(bank_k, mx.array)
                and isinstance(bank_v, mx.array)
                and tuple(bank_v.shape) == tuple(bank_k.shape)
                and int(bank_k.shape[2]) >= int(T)
                and qsa_rows_attend.serves(q, bank_k, tok_idx, self.indexer.ratio)
            ):
                out = qsa_rows_attend.attention(q, bank_k, bank_v, tok_idx, tok_ok, self.scale)
            else:
                out = _qsa_rows_gather_attention(
                    q,
                    k,
                    v,
                    tok_idx,
                    tok_ok,
                    self.scale,
                    _qsa_rows_gather_kv_route(cache, S),
                )
            if mtp_win_gather_ctx is not None:
                if k is None and kv_i8 is not None:
                    from mtplx.kernels import launch_cuts

                    launch_cuts.declined("kv_int8_nax_attend", "mtp_window_gather")
                    k, v = kv_i8.dequant_slice(0, int(T), q.dtype)
                use_win, start_clamped, qpos_w, eff_win = mtp_win_gather_ctx
                win_idx = start_clamped + mx.arange(eff_win, dtype=mx.int32)
                k_w = mx.take(k, win_idx, axis=2)
                v_w = mx.take(v, win_idx, axis=2)
                win_causal = (win_idx[None, :] <= qpos_w[:, None])[None, None]
                out_w = _verify_sdpa(q, k_w, v_w, scale=self.scale, mask=win_causal)
                out = mx.where(use_win, out_w, out)
            return _attention_epilogue([out], gate_heads, gate, B, S)

        dense_fused_shortcut = (
            isinstance(sel_mask, tuple)
            and bool(sel_mask)
            and sel_mask[0] == "dense_causal_fused"
        )
        if dense_fused_shortcut:
            sel_mask = None
        if (
            kv_i8 is not None
            and sel_mask is None
            and B == 1
            and int(S) >= 1
            and not self.training
            and _is_gpu_metal_context()
        ):
            from mtplx.kernels import launch_cuts
            from mtplx.kernels.kv_int8_nax_attend import MAX_Q_LEN, kv_int8_nax_attend

            if int(S) <= int(MAX_Q_LEN):
                fuse_gate = gate_heads is not None and gate_heads.dtype == q.dtype
                out = kv_int8_nax_attend(
                    q,
                    kv_i8.k_i8,
                    kv_i8.k_sc,
                    kv_i8.v_i8,
                    kv_i8.v_sc,
                    scale=self.scale,
                    kv_len=pos_start,
                    kv_len_bias=S,
                    causal=(S > 1),
                    anchor_pos=pos_start,
                    gate=gate_heads if fuse_gate else None,
                )
                launch_cuts.engaged("kv_int8_nax_attend")
                if fuse_gate:
                    return out.reshape(B, S, -1)
                return _attention_epilogue([out], gate_heads, gate, B, S)
            tile_rows = max(1, int(MAX_Q_LEN))
            chunks = []
            for s0 in range(0, int(S), tile_rows):
                s1 = min(int(S), s0 + tile_rows)
                tile_len = s1 - s0
                tile_pos = pos_start + s0
                chunks.append(
                    kv_int8_nax_attend(
                        q[:, :, s0:s1, :],
                        kv_i8.k_i8,
                        kv_i8.k_sc,
                        kv_i8.v_i8,
                        kv_i8.v_sc,
                        scale=self.scale,
                        kv_len=tile_pos,
                        kv_len_bias=tile_len,
                        causal=True,
                        anchor_pos=tile_pos,
                    )
                )
            launch_cuts.engaged("kv_int8_nax_attend")
            out = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
            return _attention_epilogue([out], gate_heads, gate, B, S)
        if (
            kv_i8 is not None
            and sel_mask is not None
            and isinstance(sel_mask, mx.array)
            and sel_mask.ndim == 1
            and B == 1
            and int(S) == 1
            and not self.training
            and _is_gpu_metal_context()
        ):
            from mtplx.kernels import launch_cuts
            from mtplx.kernels.kv_int8_nax_attend import kv_int8_nax_attend_tokens

            idx_2d = sel_mask[None, :].astype(mx.int32)
            ok_2d = mx.ones_like(idx_2d, dtype=mx.bool_)
            fuse_gate = gate_heads is not None and gate_heads.dtype == q.dtype
            out = kv_int8_nax_attend_tokens(
                q,
                kv_i8.k_i8,
                kv_i8.k_sc,
                kv_i8.v_i8,
                kv_i8.v_sc,
                idx_2d,
                ok_2d,
                scale=self.scale,
                kv_len=pos_start,
                kv_len_bias=S,
                gate=gate_heads if fuse_gate else None,
            )
            launch_cuts.engaged("kv_int8_nax_attend")
            if fuse_gate:
                return out.reshape(B, S, -1)
            return _attention_epilogue([out], gate_heads, gate, B, S)
        if kv_i8 is not None and k is None:
            from mtplx.kernels import launch_cuts

            why = f"fallback_S{int(S)}_{type(sel_mask).__name__}"
            launch_cuts.declined("kv_int8_nax_attend", why)
            _note_demotion(
                "qwen4_kv_int8_fallback",
                f"kv_int8_nax_attend declined ({why}); dequantizing T={int(T)}",
            )
            k, v = kv_i8.dequant_slice(0, int(T), q.dtype)
        if (
            sel_mask is None
            and (dense_fused_shortcut or _qsa_dense_verify_fused_enabled())
            and B == 1
            and 1 <= int(S) <= 16
            and not self.training
            and _is_gpu_metal_context()
        ):
            from mtplx.kernels.qsa_dense_verify_fused import (
                qsa_dense_verify_fused,
                qsa_dense_verify_supported,
            )

            if qsa_dense_verify_supported(q, k, v, gate_heads):
                kv_live = pos_start + S if fixed else int(T)
                out = qsa_dense_verify_fused(
                    q,
                    k,
                    v,
                    gate_heads,
                    scale=self.scale,
                    kv_len=kv_live,
                )
                return out

        if sel_mask is not None and sel_mask.ndim == 1:
            # QSA gather lane (decode): the indexer returned the selected
            # token indices — attention reads budget+tail keys/values
            # instead of the full context through a dense bool mask. All
            # gathered tokens are visible, so no mask is needed; the
            # softmax over the same visible set is identical math.
            k = mx.take(k, sel_mask, axis=2)
            v = mx.take(v, sel_mask, axis=2)
            mask = None
        elif sel_mask is not None:
            mask = sel_mask
        elif S > 1:
            qpos = pos_start + mx.arange(S, dtype=mx.int32)
            tpos = mx.arange(T, dtype=mx.int32)
            mask = (tpos[None, :] <= qpos[:, None])[None, None]
        else:
            mask = None

        # A selection lets a row see its chosen blocks and its own open one, and no others (a draft head's window is none).
        chosen = sel_mask is not None and mtp_win_traced is None and getattr(self.indexer, "ratio", None) == 4
        most_blocks = self.indexer.block_topk + 1 if chosen else None
        seen = None
        if chosen and current_attention_phase() == "prefill" and not in_compiled_step_body():
            # A short piece in a long chat: its rows see 512 blocks and their own open one, and only those are multiplied.
            from mtplx.kernels import prompt_seen

            seen = prompt_seen.prompt(q, k, v, scale=self.scale, mask=mask, most_blocks=most_blocks)
        if seen is not None:
            parts = [seen]
        elif _prefill_dense_float32_applies(q, mask):
            # Diagnostic only, never a product setting: the dense lane with
            # float32 scores and probabilities, the yardstick both prefill
            # lanes are measured against (MTPLX_QWEN4_PREFILL_DENSE_F32).
            parts = [_prefill_dense_float32(q, k, v, scale=self.scale, mask=mask)]
        elif _prefill_dense_row_slices_apply(q, k, mask, most_blocks):
            # Wide prefill below the sparse crossover, a slice of query rows
            # at a time so the score plane is one slice tall (bit-identical to
            # the single call; mtplx.kernels.prefill_dense_rows: on by itself
            # where memory is short, MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE=0 is
            # the single call).
            from mtplx.kernels import prefill_dense_rows

            parts = [
                prefill_dense_rows.sdpa(
                    q, k, v, scale=self.scale, mask=mask, mask_rows=mask_rows,
                    inner=partial(_prefill_dense_slice, most_blocks=most_blocks),
                    row_bytes=_dense_row_bytes(self.n_heads, self.n_kv_heads, int(T), most_blocks, q.dtype),
                )
            ]
        elif int(S) >= _QSA_DENSE_BAND_SDPA_MIN_ROWS and current_attention_phase() == "prefill":
            # Wide prefill below the sparse crossover, as one slice.
            parts = [_prefill_dense_slice(q, k, v, scale=self.scale, mask=mask, most_blocks=most_blocks)]
        elif _attention_epilogue_takes_parts(gate_heads):
            token = _VERIFY_SDPA_AS_PARTS.set(True)
            try:
                parts = _verify_sdpa(q, k, v, scale=self.scale, mask=mask)
            finally:
                _VERIFY_SDPA_AS_PARTS.reset(token)
        else:
            parts = [_verify_sdpa(q, k, v, scale=self.scale, mask=mask)]
        return _attention_epilogue(parts, gate_heads, gate, B, S)


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int):
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_index
    out = []
    for i in range(ngram_size):
        v = (base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        out.append(2 * (_splitmix64(v) % half_bound) + 1)
    return out


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _head_vocab_layout(base: int, heads: int, ple_index: int):
    sizes, offsets, total = [], [], 0
    prime = base - 1
    # global head index runs across PLE layers; sizes are consecutive primes
    for h in range(ple_index * heads + heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        if h >= ple_index * heads:
            sizes.append(prime)
            offsets.append(total)
            total += prime
    return sizes, offsets, total


class NGramTable(nn.Module):
    """The hashed n-gram embedding. Two modes:

    * materialized (tiny/test configs): a QuantizedEmbedding-shaped or plain
      `weight` parameter, gathered with mx.take.
    * sidecar (the real 51B table): `attach_sidecar()` points row gathers at
      numpy memmaps over ngram-table.safetensors. Rows are dequantized after
      the gather; only touched pages ever become resident. No parameter is
      registered, so the table never counts as loadable weight.
    """

    def __init__(self, rows: int, dim: int, sidecar: bool = False):
        super().__init__()
        self.rows = rows
        self.dim = dim
        self._sidecar_mode = sidecar
        if not sidecar:
            self.weight = mx.zeros((max(rows, 1), dim))
        self._sidecar = None

    def attach_sidecar(
        self,
        path: Union[Path, Sequence[Path]],
        *,
        layer_idx: int = 0,
        max_segment_bytes: Optional[int] = None,
        budget_manager: Optional[Any] = None,
        requested_lease_bytes: Optional[int] = None,
        min_lease_bytes: int = 0,
        verify_revision_on_gather: bool = False,
        ple_pin_decision: Optional[Any] = None,
    ):
        self.pop("weight", None)
        if isinstance(path, (list, tuple)):
            shard_paths = [Path(p) for p in path]
            if not shard_paths:
                raise ValueError("attach_sidecar received an empty shard list")
            shard_specs = []
            bits = 4
            group_size = 32
            for s_idx, spath in enumerate(shard_paths):
                header, data_start = _read_safetensors_header(spath)
                meta = header.get("__metadata__", {})
                if s_idx == 0:
                    bits = int(meta.get("ngram_bits", 4))
                    group_size = int(meta.get("ngram_group_size", 32))
                names = ("weight",) if bits == 0 else ("weight", "scales", "biases")
                s_entries = {name: (header[f"ngram.{name}"], data_start) for name in names}
                shard_specs.append(
                    {
                        "shard_idx": s_idx,
                        "path": spath,
                        "entries": s_entries,
                    }
                )
            self._sidecar = _SidecarGather(
                shard_paths[0],
                shard_specs[0]["entries"],
                bits=bits,
                group_size=group_size,
                layer_idx=layer_idx,
                shard_specs=shard_specs,
                max_segment_bytes=max_segment_bytes,
                budget_manager=budget_manager,
                requested_lease_bytes=requested_lease_bytes,
                min_lease_bytes=min_lease_bytes,
                verify_revision_on_gather=verify_revision_on_gather,
                ple_pin_decision=ple_pin_decision,
            )
            return

        path = Path(path)
        header, data_start = _read_safetensors_header(path)
        meta = header.get("__metadata__", {})
        entries = {}
        names = ("weight",) if int(meta.get("ngram_bits", 4)) == 0 else ("weight", "scales", "biases")
        for name in names:
            info = header[f"ngram.{name}"]
            entries[name] = (info, data_start)
        self._sidecar = _SidecarGather(
            path,
            entries,
            bits=int(meta.get("ngram_bits", 4)),
            group_size=int(meta.get("ngram_group_size", 32)),
            layer_idx=layer_idx,
            max_segment_bytes=max_segment_bytes,
            budget_manager=budget_manager,
            requested_lease_bytes=requested_lease_bytes,
            min_lease_bytes=min_lease_bytes,
            verify_revision_on_gather=verify_revision_on_gather,
            ple_pin_decision=ple_pin_decision,
        )

    def verify_sidecar_revisions(self, *, check_header_digest: bool = False) -> None:
        if self._sidecar is not None:
            self._sidecar.verify_revisions(check_header_digest=check_header_digest)

    def sidecar_receipt(self) -> Optional[dict]:
        if self._sidecar is None:
            return None
        return self._sidecar.receipt()

    def close(self) -> None:
        if self._sidecar is not None:
            self._sidecar.close()

    def __call__(self, ids: mx.array) -> mx.array:
        if self._sidecar is not None:
            return self._sidecar(ids, self.dim)
        if self._sidecar_mode:
            raise RuntimeError(
                "qwen4_exp n-gram table sidecar was never attached — "
                "ngram-table.safetensors is missing from the model directory"
            )
        return self.weight[ids]


def _resolve_active_ple_pin_decision(
    target_paths: Sequence[Path],
) -> Optional[Any]:
    """Return the active pre-load PlePinDecision if its source identity matches ``target_paths``."""
    import mtplx.ple_row_gather as _prg

    getter = getattr(_prg, "active_ple_pin_decision", None)
    if not callable(getter):
        return None
    active = getter()
    if active is None:
        return None
    active_ident = getattr(active, "source_identity", None)
    if not isinstance(active_ident, dict) or not active_ident:
        return None
    from mtplx.ngram_row_layout import identity as _ngram_identity

    resolved_paths = [Path(p).expanduser().resolve() for p in target_paths]
    if not resolved_paths:
        return None
    try:
        target_idents = [_ngram_identity(p) for p in resolved_paths]
    except (OSError, ValueError, struct.error):
        return None
    if len(target_idents) == 1:
        if active_ident == target_idents[0]:
            return active
        if (
            active_ident.get("kind") == "segmented"
            and target_idents[0] in (active_ident.get("shards") or ())
        ):
            return active
        return None
    if active_ident.get("kind") == "segmented":
        shards = active_ident.get("shards") or ()
        if all(ti in shards for ti in target_idents):
            return active
    return None


class _SidecarGather:
    """Row gather over the SSD-resident table.

    The row ids are a pure function of the token ids, so every gather is
    known before it is needed. Cold mmap faults are serial (~60us each on
    M5-class NVMe) while os.pread releases the GIL — so a threaded pread
    warm-up pass first (QD16, ~12.6us effective) then the numpy fancy-index
    hits page-cache-warm rows (~1.2us). Measured 2026-08-26: without this,
    a cold 100k-token prefill pays ~36s of serial faults; with it, ~7.5s of
    parallel IO that overlaps page-cache warming. MTPLX_NGRAM_PREFETCH=0
    disables it (A/B arm); prefetch_batches is the engagement receipt.
    """

    # Decode-step gathers are a few dozen rows; the LRU serves those. A
    # prefill gather is millions of ids — per-row cache bookkeeping there
    # would cost more than the IO, so big gathers bypass to the vectorized
    # memmap path (which still warms the page cache for later decode).
    _HOT_PATH_MAX_ROWS = 4096

    def __init__(self, path: Path, entries, bits: int, group_size: int, *,
        layer_idx: int = 0,
        shard_specs: Optional[list[dict]] = None,
        max_segment_bytes: Optional[int] = None,
        budget_manager: Optional[Any] = None,
        requested_lease_bytes: Optional[int] = None,
        min_lease_bytes: int = 0,
        verify_revision_on_gather: bool = False,
        ple_pin_decision: Optional[Any] = None,
    ):
        import numpy as np
        from collections import OrderedDict

        from mtplx.ple_row_gather import (
            SegmentedPLETable,
            default_ple_budget_manager,
            madvise_choice,
            prefill_warm_choice,
        )

        self.bits = bits
        self.group_size = group_size
        self.layer_idx = int(layer_idx)
        self._maps = {}
        self._row_meta = []
        self.vectorized_gathers = 0
        self.pread_gathers = 0
        self.advised_gathers = 0
        self.prefill_warm = prefill_warm_choice()
        self.madvise_applied, _advice_value = madvise_choice()
        self._verify_revision_on_gather = bool(verify_revision_on_gather)
        self._segmented_table = None
        self._use_segmented_gather = False
        self._native_ssd = None
        self.native_gathers = 0
        self._fd = None
        orig_path = path
        explicit_decision_supplied = ple_pin_decision is not None
        if ple_pin_decision is None:
            target_paths = (
                [Path(sp["path"]) for sp in shard_specs]
                if shard_specs is not None
                else [orig_path]
            )
            ple_pin_decision = _resolve_active_ple_pin_decision(target_paths)
        self.ple_pin_decision = ple_pin_decision
        self.pin_metadata: Optional[bool] = None
        self._ple_prewarm_cap_bytes: Optional[int] = None
        self.interleaved_bypass_warning: Optional[str] = None

        multi_shard = shard_specs is not None and len(shard_specs) > 1
        decision_layout: Optional[str] = None
        decision_interleaved_path: Optional[Path] = None
        if ple_pin_decision is not None:
            raw_layout = getattr(ple_pin_decision, "layout", "planar")
            decision_layout = str(raw_layout).strip().lower()
            if decision_layout not in ("planar", "interleaved"):
                raise ValueError(
                    f"Unsupported PlePinDecision.layout={raw_layout!r}; "
                    "expected 'planar' or 'interleaved'"
                )
            raw_interleaved = getattr(ple_pin_decision, "interleaved_path", None)
            if raw_interleaved is not None:
                decision_interleaved_path = Path(raw_interleaved).expanduser()
            if (
                not multi_shard
                and decision_layout == "interleaved"
                and decision_interleaved_path is None
            ):
                raise ValueError(
                    "PlePinDecision with layout='interleaved' requires interleaved_path"
                )
            raw_cap = getattr(ple_pin_decision, "prewarm_cap_bytes", None)
            if raw_cap is not None:
                cap_i = int(raw_cap)
                if cap_i >= 0:
                    self._ple_prewarm_cap_bytes = cap_i
        table_bytes = 0
        specs_for_size = shard_specs if shard_specs is not None else [{"entries": entries}]
        for sp in specs_for_size:
            for _nm, (inf, _ds) in sp["entries"].items():
                table_bytes += int(inf["data_offsets"][1]) - int(inf["data_offsets"][0])
        if (
            not (os.environ.get("MTPLX_QWEN4_NGRAM_MADVISE") or "").strip()
            and self.madvise_applied == "normal"
            and table_bytes > 0
        ):
            self.madvise_applied, _advice_value = madvise_choice(table_bytes=table_bytes)
        try:
            hot_mb = int(os.environ.get("MTPLX_NGRAM_HOT_MB", "128"))
        except ValueError:
            hot_mb = 128

        if multi_shard:
            # Multi-shard segmented PLE table: SegmentedPLETable owns all shard
            # mmaps, file revisions, and (layer_idx, shard_idx) isolation.
            for name, (info, _data_start) in entries.items():
                self._maps[name] = (None, info["dtype"])
                itemsize = 4 if info["dtype"] == "U32" else 2
                self._row_meta.append((0, int(info["shape"][1]) * itemsize))
            self.row_layout = "segmented_sharded"
        else:
            raw_row_env = (os.environ.get("MTPLX_NGRAM_ROW_FILE") or "").strip()
            decision_layout_source = (
                str(getattr(ple_pin_decision, "layout_source", "") or "").strip().lower()
                if ple_pin_decision is not None
                else ""
            )
            interleaved_is_explicit = False
            if explicit_decision_supplied:
                if decision_layout == "interleaved":
                    row_path = decision_interleaved_path
                    if decision_layout_source == "auto":
                        interleaved_is_explicit = False
                    elif decision_layout_source == "explicit":
                        interleaved_is_explicit = True
                    else:
                        interleaved_is_explicit = True
                else:
                    row_path = None
            elif raw_row_env:
                row_path = Path(raw_row_env).expanduser()
                interleaved_is_explicit = True
            elif decision_layout == "interleaved":
                row_path = decision_interleaved_path
                interleaved_is_explicit = decision_layout_source == "explicit"
            else:
                row_path = None

            if row_path is not None:
                from mtplx.ngram_row_layout import open_rows

                maps = None
                fd = None
                try:
                    maps, record = open_rows(row_path, orig_path, entries)
                    fd = os.open(str(row_path), os.O_RDONLY)
                except (OSError, ValueError, struct.error) as exc:
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    if maps is not None:
                        for _nm, (arr, _dt) in maps.items():
                            base = getattr(arr, "base", None)
                            mm_obj = getattr(base, "_mmap", None)
                            if mm_obj is not None:
                                try:
                                    mm_obj.close()
                                except Exception:
                                    pass
                    if interleaved_is_explicit:
                        raise
                    warn_msg = (
                        "[qwen4_exp] bypassing invalid auto-discovered interleaved ngram cache "
                        f"{row_path} for {orig_path}: {exc}; falling back to planar"
                    )
                    self.interleaved_bypass_warning = warn_msg
                    try:
                        print(warn_msg, file=sys.stderr, flush=True)
                    except (OSError, ValueError):
                        pass
                    row_path = None
                else:
                    self._fd = fd
                    self._maps, self._row_meta = maps, [record]
                    path = row_path
                    self.row_layout = "interleaved"
                    print(f"[qwen4_exp] ngram row layout: interleaved ({record[1]} bytes/row)", flush=True)

            if row_path is None:
                self._fd = os.open(str(path), os.O_RDONLY)
                for name, (info, data_start) in entries.items():
                    dtype = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16}[info["dtype"]]
                    shape = tuple(info["shape"])
                    offset = data_start + info["data_offsets"][0]
                    mm = np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=shape)
                    try:
                        # Default (flag off): MADV_RANDOM -- row ids are
                        # hash-scattered, so readahead around a mapping fault is
                        # wasted IO.  Under MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY the
                        # mapping faults are the ascending pre-touch and the
                        # vectorised gather's residual misses instead, which readahead
                        # helps, so `madvise_choice` flips it; MTPLX_QWEN4_NGRAM_MADVISE
                        # overrides either way.  (pread(2) never consulted this advice
                        # at all, so the pread pool's behaviour is unchanged.)
                        mm._mmap.madvise(_advice_value)
                    except (AttributeError, OSError, ValueError):
                        self.madvise_applied = "unavailable"
                    self._maps[name] = (mm, info["dtype"])
                    itemsize = 4 if info["dtype"] == "U32" else 2
                    self._row_meta.append((offset, int(shape[1]) * itemsize))
                self.row_layout = "planar"

        if multi_shard or (_v3_ple_segmented_enabled() and self.row_layout != "interleaved"):
            # Build SegmentedPLETable for (size + mtime_ns + inode + header_digest)
            # PLEFileRevision tracking, per-table budget leasing, and
            # (layer_idx, shard_idx) isolation.  For single-file tables, keep
            # whole-file CPU mmaps + QD16 pread pool + FlatPLEHotCache instead
            # of segmenting at 2 GiB (which forced 192-384 mincore(2) syscalls/round).
            hot_budget = max(0, hot_mb) * 2**20
            eff_req_lease = (
                int(requested_lease_bytes)
                if requested_lease_bytes is not None
                else min(hot_budget, table_bytes)
            )
            eff_mgr = (
                budget_manager
                if budget_manager is not None
                else (default_ple_budget_manager() if eff_req_lease > 0 else None)
            )
            eff_min_lease = int(min_lease_bytes) if budget_manager is not None else 0
            if shard_specs is not None:
                self._segmented_table = SegmentedPLETable.from_shards(
                    shard_specs,
                    layer_idx=self.layer_idx,
                    table_name=f"ngram_l{self.layer_idx}",
                    max_segment_bytes=max_segment_bytes,
                    madvise_value=_advice_value,
                    budget_manager=eff_mgr,
                    requested_lease_bytes=eff_req_lease,
                    min_lease_bytes=eff_min_lease,
                )
            else:
                self._segmented_table = SegmentedPLETable.from_safetensors(
                    path,
                    entries,
                    layer_idx=self.layer_idx,
                    shard_idx=0,
                    table_name=f"ngram_l{self.layer_idx}",
                    max_segment_bytes=max_segment_bytes,
                    madvise_value=_advice_value,
                    budget_manager=eff_mgr,
                    requested_lease_bytes=eff_req_lease,
                    min_lease_bytes=eff_min_lease,
                )
            self._use_segmented_gather = bool(
                multi_shard
                or self._verify_revision_on_gather
            )
            _v3_route_count("ple_segmented_attach")

        self._pool = None
        self.prefetch_batches = 0
        self.lookahead_batches = 0
        if not multi_shard and os.environ.get("MTPLX_NGRAM_PREFETCH", "1") != "0":
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(
                max_workers=16, thread_name_prefix="ngram-prefetch"
            )
        # Bounded fixed-memory FlatPLEHotCache (direct-mapped contiguous NumPy
        # buffers — zero OrderedDict / per-row Python object / NumPy-view RAM
        # leak).  Row popularity is Zipf even though row placement is
        # hash-uniform, so decode gathers hit FlatPLEHotCache first and only
        # issue QD16 pread on misses.  MTPLX_NGRAM_HOT_MB sizes it (default
        # 128 MiB; 0 disables).
        self._hot_row_bytes = max(1, sum(rb for _, rb in self._row_meta))
        self._hot_table_rows = 0
        for _nm, (mm_obj, _dt) in self._maps.items():
            if mm_obj is not None and getattr(mm_obj, "ndim", 0) >= 1:
                self._hot_table_rows = max(self._hot_table_rows, int(mm_obj.shape[0]))
        if self._hot_table_rows == 0 and self._segmented_table is not None:
            self._hot_table_rows = int(getattr(self._segmented_table, "total_rows", 0) or 0)
        self._flat_hot = None
        self._hot = None
        self._hot_cap_rows_val = 0
        entry_bytes = 8 + self._hot_row_bytes
        effective_hot_bytes = max(0, hot_mb) * 2**20
        seg_lease = getattr(self._segmented_table, "lease", None) if self._segmented_table is not None else None
        if seg_lease is not None and getattr(seg_lease, "granted_bytes", None) is not None:
            effective_hot_bytes = min(effective_hot_bytes, max(0, int(seg_lease.granted_bytes)))
        raw_cap = effective_hot_bytes // entry_bytes
        self._init_flat_hot_cache(raw_cap)
        self.hot_hits = 0
        self.hot_misses = 0
        if not multi_shard:
            from mtplx.ple_row_gather import native_ssd_enabled, open_native_ple_table

            if native_ssd_enabled():
                if explicit_decision_supplied:
                    pin_meta = bool(ple_pin_decision.pin_metadata)
                elif (
                    ple_pin_decision is not None
                    and not (os.environ.get("MTPLX_PLE_PIN_META") or "").strip()
                ):
                    pin_meta = bool(ple_pin_decision.pin_metadata)
                else:
                    from mtplx.runtime import pin_metadata_enabled as _runtime_pin_metadata_enabled

                    pin_meta = _runtime_pin_metadata_enabled()
                try:
                    if self.row_layout == "interleaved":
                        from mtplx.ngram_row_layout import open_native_rows

                        self._native_ssd = open_native_rows(
                            path,
                            orig_path,
                            entries,
                            bits=bits,
                            group_size=group_size,
                            pin_metadata=pin_meta,
                            madvise_value=_advice_value,
                        )
                    else:
                        self._native_ssd = open_native_ple_table(
                            path,
                            entries,
                            bits=bits,
                            group_size=group_size,
                            pin_metadata=pin_meta,
                            madvise_value=_advice_value,
                        )
                    self.pin_metadata = bool(pin_meta and self.bits != 0) if self._native_ssd is not None else False
                except Exception as exc:
                    from mtplx.ple_row_gather import _record_native_decline

                    _record_native_decline("sidecar_open_error", repr(exc))
                    self._native_ssd = None
                    self.pin_metadata = False
            else:
                self.pin_metadata = False
        else:
            self.pin_metadata = False
        self.prewarm_at_load = self._prewarm_table(path)

    def _init_flat_hot_cache(self, requested_rows: int) -> None:
        req = int(requested_rows)
        if req <= 0:
            self._flat_hot = None
            self._hot = None
            self._hot_cap_rows_val = 0
            return
        from mtplx.kernels.ple_fast_decode import FlatPLEHotCache

        table_rows = int(getattr(self, "_hot_table_rows", 0) or 0)
        if table_rows > 0 and req >= table_rows:
            cap = 1 << max(1, (table_rows - 1).bit_length())
        else:
            cap = 1 << max(0, req.bit_length() - 1)
        self._flat_hot = FlatPLEHotCache.from_sidecar(self, capacity_rows=cap)
        self._hot = self._flat_hot
        self._hot_cap_rows_val = self._flat_hot.capacity

    @property
    def _hot_cap_rows(self) -> int:
        return int(getattr(self, "_hot_cap_rows_val", 0))

    @_hot_cap_rows.setter
    def _hot_cap_rows(self, value: int) -> None:
        from collections import OrderedDict

        req = max(0, int(value))
        if isinstance(getattr(self, "_hot", None), OrderedDict):
            self._hot_cap_rows_val = req
            return
        if req == 0:
            self._flat_hot = None
            self._hot = None
            self._hot_cap_rows_val = 0
            return
        cap = 1 << max(0, req.bit_length() - 1)
        if self._flat_hot is not None and self._flat_hot.capacity == cap:
            self._hot_cap_rows_val = cap
            return
        from mtplx.kernels.ple_fast_decode import FlatPLEHotCache

        self._flat_hot = FlatPLEHotCache.from_sidecar(self, capacity_rows=cap)
        self._hot = self._flat_hot
        self._hot_cap_rows_val = self._flat_hot.capacity

    def _native_hot_stat(self, key: str) -> int:
        if self._hot_cap_rows <= 0:
            return 0
        native_ssd = getattr(self, "_native_ssd", None)
        if native_ssd is None or getattr(native_ssd, "closed", False):
            return 0
        if int(getattr(native_ssd, "hot_cache_slots", 0) or 0) <= 0:
            return 0
        try:
            return int(native_ssd.stats().get(key, 0) or 0)
        except Exception:
            return 0

    @property
    def hot_hits(self) -> int:
        cur = self._native_hot_stat("hot_cache_hits")
        base = int(getattr(self, "_native_hot_hits_base", 0))
        return int(getattr(self, "_py_hot_hits", 0)) + max(0, cur - base)

    @hot_hits.setter
    def hot_hits(self, value: int) -> None:
        val = int(value)
        cur = self._native_hot_stat("hot_cache_hits")
        if val == 0:
            self._py_hot_hits = 0
            self._native_hot_hits_base = cur
            return
        base = int(getattr(self, "_native_hot_hits_base", 0))
        self._py_hot_hits = max(0, val - max(0, cur - base))

    @property
    def hot_misses(self) -> int:
        cur = self._native_hot_stat("hot_cache_misses")
        base = int(getattr(self, "_native_hot_misses_base", 0))
        return int(getattr(self, "_py_hot_misses", 0)) + max(0, cur - base)

    @hot_misses.setter
    def hot_misses(self, value: int) -> None:
        val = int(value)
        cur = self._native_hot_stat("hot_cache_misses")
        if val == 0:
            self._py_hot_misses = 0
            self._native_hot_misses_base = cur
            return
        base = int(getattr(self, "_native_hot_misses_base", 0))
        self._py_hot_misses = max(0, val - max(0, cur - base))

    def verify_revisions(self, *, check_header_digest: bool = False) -> None:
        if self._segmented_table is not None:
            self._segmented_table.verify_revisions(
                check_header_digest=check_header_digest
            )
            _v3_route_count("ple_revision_verified")

    def receipt(self) -> dict:
        base = {
            "layer_idx": self.layer_idx,
            "row_layout": self.row_layout,
            "pin_metadata": self.pin_metadata,
            "use_segmented_gather": self._use_segmented_gather,
            "native_gathers": self.native_gathers,
            "vectorized_gathers": self.vectorized_gathers,
            "pread_gathers": self.pread_gathers,
            "advised_gathers": self.advised_gathers,
            "hot_hits": self.hot_hits,
            "hot_misses": self.hot_misses,
        }
        if self.ple_pin_decision is not None:
            interleaved_p = getattr(self.ple_pin_decision, "interleaved_path", None)
            base["ple_pin_decision"] = {
                "pin_metadata": bool(self.ple_pin_decision.pin_metadata),
                "reason": str(getattr(self.ple_pin_decision, "reason", "")),
                "meta_bytes": int(getattr(self.ple_pin_decision, "meta_bytes", 0)),
                "layout": str(getattr(self.ple_pin_decision, "layout", self.row_layout)),
                "interleaved_path": None if interleaved_p is None else str(interleaved_p),
                "prewarm_cap_bytes": self._ple_prewarm_cap_bytes,
            }
        if self.interleaved_bypass_warning is not None:
            base["interleaved_bypass_warning"] = self.interleaved_bypass_warning
        if self._native_ssd is not None:
            try:
                base["native_ssd"] = self._native_ssd.stats()
            except Exception:
                base["native_ssd"] = {"closed": True}
        if self._segmented_table is not None:
            base["segmented"] = self._segmented_table.receipt()
        return base

    def _native_gather_mats(self, flat, names) -> dict:
        import numpy as np

        flat_c = np.ascontiguousarray(np.asarray(flat, dtype=np.int64).reshape(-1))
        w_out, s_out, b_out = self._native_ssd.gather_u4_sync(flat_c)
        self.native_gathers += 1
        raw_map = {"weight": w_out, "scales": s_out, "biases": b_out}
        out = {}
        for name in names:
            arr = raw_map[name]
            mm = self._maps[name][0]
            if mm is not None and arr.dtype != mm.dtype:
                arr = arr.view(mm.dtype)
            out[name] = arr
        return out

    def close(self) -> None:
        if self._native_ssd is not None:
            try:
                self._native_ssd.close()
            except Exception:
                pass
            self._native_ssd = None
        if self._segmented_table is not None:
            self._segmented_table.close()
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def _prewarm_table(self, path: Path) -> dict:
        """Pre-read as much of the table as the budget allows (MTPLX_NGRAM_PREWARM).

        Last in construction on purpose: the budget is measured against FREE
        memory at this instant, which is only meaningful once the weights are
        mapped, and the hotness order needs the row geometry and the pread
        pool that the lines above build.

        On by default in ``auto`` mode.  Production serves at whatever the
        page cache happens to hold, and the ~30 GiB table's residency is the
        single largest source of first-chunk variance (1.9 s vs 4.4 s, w22,
        concordant with the pre-read's own throughput) as well as 56 vs 68.8
        tok/s on decode.  A benchmark harness reads the table itself
        (--prewarm-ngram-table); the daemon had no equivalent.

        Never raises: a pre-read is an optimisation, and it must not be the
        reason a model fails to load.
        """

        import mtplx.ple_row_gather as _ple_row_gather
        from mtplx.ple_row_gather import (
            format_prewarm_plan,
            format_prewarm_result,
            record_prewarm,
            run_prewarm,
        )

        if self._fd is None:
            return {"mode": "segmented", "budget_bytes": 0, "bytes_read": 0}

        policy_for_prewarm = self.ple_pin_decision
        if policy_for_prewarm is not None and not hasattr(policy_for_prewarm, "prewarm_tightened"):
            policy_cls = getattr(_ple_row_gather, "PlePinDecision", None)
            if policy_cls is not None:
                raw_cap = getattr(policy_for_prewarm, "prewarm_cap_bytes", -1)
                policy_for_prewarm = policy_cls(
                    pin_metadata=bool(policy_for_prewarm.pin_metadata),
                    reason=str(getattr(policy_for_prewarm, "reason", "")),
                    source_identity=dict(getattr(policy_for_prewarm, "source_identity", {}) or {}),
                    meta_bytes=int(getattr(policy_for_prewarm, "meta_bytes", 0)),
                    layout=str(getattr(policy_for_prewarm, "layout", "planar")),
                    interleaved_path=getattr(policy_for_prewarm, "interleaved_path", None),
                    prewarm_cap_bytes=-1 if raw_cap is None else int(raw_cap),
                )

        set_active = getattr(_ple_row_gather, "set_active_ple_pin_decision", None)
        get_active = getattr(_ple_row_gather, "active_ple_pin_decision", None)
        prev_active = None
        swapped_active = False
        if (
            policy_for_prewarm is not None
            and hasattr(policy_for_prewarm, "prewarm_tightened")
            and callable(set_active)
            and callable(get_active)
        ):
            prev_active = get_active()
            if prev_active is not policy_for_prewarm:
                set_active(policy_for_prewarm)
                swapped_active = True

        try:
            receipt = run_prewarm(
                table_path=path,
                row_meta=tuple(self._row_meta),
                fd=self._fd,
                submit=None if self._pool is None else self._pool.submit,
                # Planar layout only: the interleaved row file is one map, and a
                # single map has no smaller sibling to read first.
                map_extents=tuple(
                    (int(offset), int(self._maps[name][0].nbytes))
                    for name, (offset, _row_bytes) in zip(self._maps, self._row_meta)
                )
                if self.row_layout == "planar"
                else (),
            )
        finally:
            if swapped_active:
                set_active(prev_active)

        # Two lines on the server's startup log: what was decided, and what it
        # cost.  Guarded -- a closed stdout (app-launched daemon, redirected
        # child) must not fail a load.
        try:
            print(format_prewarm_plan(receipt), flush=True)
            print(format_prewarm_result(receipt), flush=True)
        except (OSError, ValueError):
            pass
        return record_prewarm(
            receipt,
            enabled=bool(receipt.get("budget_bytes")),
            source=str(receipt.get("source", "default")),
        )

    def clear_hot_cache(self) -> int:
        """Drop every RAM-held row between independent benchmark runs."""

        if self._hot is None:
            self.hot_hits = 0
            self.hot_misses = 0
            return 0
        cleared = len(self._hot)
        self._hot.clear()
        self.hot_hits = 0
        self.hot_misses = 0
        return cleared

    def _warm(self, rows, *, counted: bool = True, only=None) -> None:
        futures = (
            self._submit_warm(rows, counted=counted)
            if only is None
            else self._submit_warm(rows, counted=counted, only=only)
        )
        for future in futures:
            future.result()

    def submit_warm(self, rows):
        """Submit page-warming reads without waiting for their completion."""
        return self._submit_warm(rows, counted=True)

    def _submit_warm(self, rows, *, counted: bool, only=None):
        """The warm pass.  ``counted`` keeps the lookahead worker's batches out
        of ``prefetch_batches``: that counter is the decode-lane engagement
        receipt, and a worker thread incrementing it would both race the owner
        thread and change what the existing receipts mean.

        ``only`` names the maps to read (``cold_map_names``): the cost of this
        pass is one syscall per row per map, so a map whose pages are already
        in core is left out.  The planar layout keeps one record per map in
        map order; the interleaved row file is a single record and is always
        read whole."""
        fd = self._fd
        metas = self._row_meta
        if only is not None and len(metas) == len(self._maps) > 1:
            wanted = set(only)
            metas = [
                meta for name, meta in zip(self._maps, metas) if name in wanted
            ]

        def touch(chunk):
            for r in chunk:
                for base, rb in metas:
                    os.pread(fd, rb, base + int(r) * rb)

        step = max(1, min(64, (len(rows) + 31) // 32))
        chunks = [rows[i : i + step] for i in range(0, len(rows), step)]
        futures = tuple(self._pool.submit(touch, chunk) for chunk in chunks)
        if counted:
            self.prefetch_batches += 1
        else:
            self.lookahead_batches += 1
        return futures

    def prepare_rows_np(
        self,
        flat,
        names=("weight", "scales", "biases"),
        *,
        vectorized: bool | None = None,
        record=None,
        warm: str | None = None,
    ):
        """Worker-thread half of the big-gather branch of `_rows_matrices`.

        Returns ``(unique_count, matrices)`` -- exactly what `_rows_matrices`
        would return for these ids -- or ``None`` when the ids would take the
        hot-row LRU instead.  That LRU is owner-thread-only state (`stage()` /
        `forward`), so the worker must never reach it; every real 2,048-token
        prefill chunk is far above `_HOT_PATH_MAX_ROWS`, but this checks it
        rather than assuming it.

        Cold rows are brought in as ``warm`` says, else as the sidecar's
        ``prefill_warm`` choice says (``ple_row_gather.PREFILL_WARM_ENV``):
        ``advise`` asks the kernel for their pages and gathers at once,
        ``pool`` reads them first on the pread pool.  Where the maps cannot be
        advised the pool reads them, as before.

        Safe off the owner thread: the memmaps are read-only, `flat` is the
        caller's private array, and the only shared mutation is the separate
        `lookahead_batches` counter.  Bit-identical by construction -- it is
        the same expression over the same maps and the same ids.
        """

        import numpy as np

        from mtplx.ple_row_gather import (
            advise_rows,
            cold_map_names,
            gather_matrices,
            warm_decision,
        )

        uniq, inverse = np.unique(flat, return_inverse=True)
        if self._use_segmented_gather and self._segmented_table is not None:
            _v3_route_count("ple_segmented_gather")
            mats = self._segmented_table.gather_rows(
                flat,
                names=names,
                verify_revision=self._verify_revision_on_gather,
                warm_mode=warm or self.prefill_warm,
            )
            if record is not None:
                record["path"] = "segmented"
                record["rows"] = int(len(uniq))
                record["resident_fraction"] = None
            return (int(len(uniq)), mats)
        if 0 < len(uniq) <= self._HOT_PATH_MAX_ROWS and self._hot_cap_rows:
            return None
        native_ssd = self._native_ssd
        if (
            native_ssd is not None
            and not getattr(native_ssd, "closed", False)
            and set(names).issubset({"weight"} if self.bits == 0 else {"weight", "scales", "biases"})
        ):
            before_cold = int(native_ssd.stats().get("cold_pread_rows", 0))
            mats = self._native_gather_mats(flat, names)
            after_cold = int(native_ssd.stats().get("cold_pread_rows", 0))
            if after_cold > before_cold:
                self.pread_gathers += 1
            else:
                self.vectorized_gathers += 1
            if record is not None:
                record["path"] = "native_ssd"
                record["rows"] = int(len(uniq))
                record["resident_fraction"] = None
            return (int(len(uniq)), mats)
        maps = {name: self._maps[name][0] for name in names}
        path = "pread"
        fraction = None
        if vectorized is None:
            from mtplx.ple_row_gather import enabled as _vectorized_enabled

            vectorized = _vectorized_enabled()
        decided = bool(vectorized) and len(uniq) > self._HOT_PATH_MAX_ROWS
        if decided:
            # MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY: the warm pass is ~165 ms of
            # GIL-contended pread per 32,768 rows and the fancy index behind
            # it is 0.44 ms, so on a page-warm table the warm pass IS the
            # gather.  Skip it only when mincore says the rows this gather
            # will read are already in core -- a demand-faulted mmap is flat
            # at 1.40 GiB/s against pooled pread's 12.9, so guessing warm on a
            # cold table would stall the generation thread with the GIL held.
            path, fraction = warm_decision(list(maps.values()), uniq)
            cold = None if path == "vectorized" else cold_map_names(maps, uniq)
        else:
            cold = None
        if path == "vectorized":
            self.vectorized_gathers += 1
        elif (
            decided
            and self._pool is not None
            and len(uniq)
            and (warm or self.prefill_warm) == "advise"
            and advise_rows(
                [maps[name] for name in cold] if cold else list(maps.values()),
                uniq,
            )
            is not None
        ):
            # The kernel reads the cold pages (one madvise per run of pages,
            # on this thread; no thread reads a row) and the gather below
            # waits only for the pages still on their way, with the GIL
            # released in the fancy index.  The same pages the pool would
            # read, so the same bytes: class A.
            self.advised_gathers += 1
            path = "advise"
        else:
            self.pread_gathers += 1
            if self._pool is not None and len(uniq):
                if cold:
                    # Some maps are already in core: read only the others.
                    self._warm(uniq, counted=False, only=cold)
                else:
                    self._warm(uniq, counted=False)
        if record is not None:
            record["path"] = path
            record["rows"] = int(len(uniq))
            record["resident_fraction"] = fraction
        return (int(len(uniq)), gather_matrices(maps, uniq, inverse, names))

    def _rows_matrices(self, flat, names):
        """Raw row matrices (one per map, flat order) — through the hot-row
        LRU for decode-sized gathers, straight off the memmaps otherwise.
        Values are identical either way: the cache stores the same raw row
        bytes the maps would return."""
        import numpy as np

        if self._use_segmented_gather and self._segmented_table is not None:
            _v3_route_count("ple_segmented_gather")
            return self._segmented_table.gather_rows(
                flat,
                names=names,
                verify_revision=self._verify_revision_on_gather,
            )

        native_ssd = self._native_ssd
        native_ok = (
            native_ssd is not None
            and not getattr(native_ssd, "closed", False)
            and set(names).issubset({"weight"} if self.bits == 0 else {"weight", "scales", "biases"})
        )
        if native_ok and not self._hot_cap_rows:
            return self._native_gather_mats(flat, names)

        uniq, inverse = np.unique(flat, return_inverse=True)
        if not (0 < len(uniq) <= self._HOT_PATH_MAX_ROWS and self._hot_cap_rows):
            if native_ok:
                before_cold = int(native_ssd.stats().get("cold_pread_rows", 0))
                mats = self._native_gather_mats(flat, names)
                after_cold = int(native_ssd.stats().get("cold_pread_rows", 0))
                if after_cold > before_cold:
                    self.pread_gathers += 1
                else:
                    self.vectorized_gathers += 1
                return mats
            from mtplx.ple_row_gather import (
                cold_map_names,
                enabled as _vectorized_enabled,
                gather_matrices,
                warm_decision,
            )

            maps = {name: self._maps[name][0] for name in names}
            path = "pread"
            cold = None
            # The probe costs ~0.5 ms; the warm pass it decides costs ~165 ms
            # per 32,768 rows.  Below the sidecar's own hot-row threshold the
            # ratio inverts (with MTPLX_NGRAM_HOT_MB=0 every decode gather
            # lands here), so small gathers keep the shipped path outright.
            if (
                _vectorized_enabled()
                and len(uniq) > self._HOT_PATH_MAX_ROWS
            ):
                # The same measured choice the worker makes.  This branch is
                # the OWNER thread -- a lookahead miss, an inert lane, or a
                # verify-width gather -- so the ~165 ms per 32,768 rows the
                # warm pass costs lands directly on the generation loop here.
                path, _fraction = warm_decision(list(maps.values()), uniq)
                if path != "vectorized":
                    cold = cold_map_names(maps, uniq)
            if path == "vectorized":
                self.vectorized_gathers += 1
            else:
                self.pread_gathers += 1
                if self._pool is not None and len(uniq):
                    if cold:
                        self._warm(uniq, only=cold)
                    else:
                        self._warm(uniq)
            return gather_matrices(maps, uniq, inverse, names)
        from mtplx.kernels.ple_fast_decode import FlatPLEHotCache

        hot = self._hot
        if isinstance(hot, FlatPLEHotCache):
            hits_before = hot.hits
            misses_before = hot.misses

            def _fetch_misses(miss_np, req_names):
                pending = getattr(self, "_warm_pending", None)
                if (
                    native_ok
                    and set(req_names).issubset(
                        {"weight"} if self.bits == 0 else {"weight", "scales", "biases"}
                    )
                ):
                    fetched = self._native_gather_mats(miss_np, req_names)
                    if pending:
                        pending.difference_update(int(r) for r in miss_np.tolist())
                    return fetched
                miss_list = miss_np.tolist()
                unasked = (
                    [int(r) for r in miss_list if int(r) not in pending]
                    if pending
                    else miss_list
                )
                if unasked:
                    if self._pool is not None and self._fd is not None:
                        self._warm(
                            miss_np
                            if len(unasked) == len(miss_list)
                            else np.asarray(unasked, dtype=np.int64)
                        )
                    else:
                        self._advise_rows(unasked)
                fetched = {
                    name: np.ascontiguousarray(self._maps[name][0][miss_np])
                    for name in req_names
                }
                if pending:
                    pending.difference_update(int(r) for r in miss_list)
                return fetched

            mats = hot.gather(uniq, _fetch_misses, names)
            self._py_hot_hits = int(getattr(self, "_py_hot_hits", 0)) + (hot.hits - hits_before)
            self._py_hot_misses = int(getattr(self, "_py_hot_misses", 0)) + (hot.misses - misses_before)
            return {name: mats[name][inverse] for name in names}
        miss = [int(r) for r in uniq if int(r) not in hot]
        if miss:
            miss_np = np.asarray(miss, dtype=np.int64)
            # Rows a prefetch already asked for are in memory or on their way.
            # The others are asked for together now (the kernel reads them in
            # parallel and the indexing below waits only for what is still in
            # flight); where the maps cannot be advised the pread pool reads
            # them first, as before.
            pending = getattr(self, "_warm_pending", None)
            unasked = [r for r in miss if r not in pending] if pending else miss
            if unasked and not self._advise_rows(unasked) and self._pool is not None:
                self._warm(
                    miss_np
                    if len(unasked) == len(miss)
                    else np.asarray(unasked, dtype=np.int64)
                )
            fetched = {
                name: np.ascontiguousarray(self._maps[name][0][miss_np])
                for name in names
            }
            for i, r in enumerate(miss):
                hot[r] = tuple(fetched[name][i] for name in names)
            pending = getattr(self, "_warm_pending", None)
            if pending:
                pending.difference_update(miss)
        self._py_hot_hits = int(getattr(self, "_py_hot_hits", 0)) + (len(uniq) - len(miss))
        self._py_hot_misses = int(getattr(self, "_py_hot_misses", 0)) + len(miss)
        rows = []
        for r in uniq:
            key = int(r)
            rows.append(hot[key])
            hot.move_to_end(key)
        while len(hot) > self._hot_cap_rows:
            hot.popitem(last=False)
        return {
            name: np.stack([row[j] for row in rows])[inverse]
            for j, name in enumerate(names)
        }

    def _advise_plan(self):
        """Per map: its memory map, the array's first byte inside it and the
        row size.  ``None`` when a map is not a plain two-dimensional memory
        map (then the pread pool reads ahead instead)."""
        plan = getattr(self, "_advise_plan_cache", False)
        if plan is not False:
            return plan
        import mmap as _mmap

        import numpy as np

        plan = []
        try:
            for mm, _tag in self._maps.values():
                handle = getattr(mm, "_mmap", None)
                # Only a map that is the mapping itself: a view of one (the
                # interleaved row file's fields) starts elsewhere inside it.
                if (
                    handle is None
                    or not isinstance(mm, np.memmap)
                    or mm.ndim != 2
                    or mm.base is not handle
                    or not mm.flags.c_contiguous
                ):
                    plan = None
                    break
                plan.append(
                    (
                        handle,
                        int(mm.offset) % _mmap.ALLOCATIONGRANULARITY,
                        int(mm.strides[0]),
                    )
                )
        except (AttributeError, TypeError, ValueError):
            plan = None
        self._advise_plan_cache = plan or None
        return self._advise_plan_cache

    def _advise_rows(self, rows) -> bool:
        """Ask the kernel to read these rows' pages now, and do not wait.

        ``madvise(MADV_WILLNEED)`` on each row's bytes: the kernel issues the
        reads together and the call returns at once.  Measured on the M5 Max
        on 11 Nov on this table (162 cold pages, the rows of one verify
        window): 0.48 ms to ask and 0.09 ms to touch them a millisecond later,
        against 1.4 ms through the pread pool (most of it the pool's own
        hand-offs) and 6.1 ms faulting them one by one.  Returns False where
        the maps cannot be advised; the caller then uses the pool.
        """
        plan = self._advise_plan()
        if not plan:
            return False
        import mmap as _mmap

        page = _mmap.PAGESIZE
        will_need = getattr(_mmap, "MADV_WILLNEED", None)
        if will_need is None:
            self._advise_plan_cache = None
            return False
        try:
            for handle, first, row_bytes in plan:
                advise = handle.madvise
                for row in rows:
                    start = first + int(row) * row_bytes
                    begin = start - start % page
                    advise(will_need, begin, start + row_bytes - begin)
        except (OSError, ValueError):
            self._advise_plan_cache = None
            return False
        return True

    def prefetch_rows_np(self, flat) -> int:
        """Start reading rows from the SSD ahead of the gather that needs them.

        The decode loop calls this for the verify window tokens it already
        knows, one more token each call.  It must not wait and must not hand
        work to threads one row at a time: the draft steps' GPU work is over
        in under a tenth of a millisecond of waiting, so everything done here
        is host time in every round (11 Nov, real pack: 2.1 ms of a 30 ms
        round went to four calls that each read their rows through the pread
        pool before returning; the pool's hand-offs, not the SSD, were most of
        it).  The rows not held and not asked for yet are advised to the
        kernel and the call returns; the verify's own gather then finds their
        pages in memory and fills the hot-row cache in one pass.  Bytes are
        never produced here, so the gather's result cannot differ: it reads
        the same maps.  Returns the rows whose read was started (0 when the
        hot cache is off, the request is too large for it, or nothing new was
        asked for).
        """
        import numpy as np

        flat = np.asarray(flat, dtype=np.int64).reshape(-1)
        if not self._hot_cap_rows or self._hot is None or not 0 < flat.size <= self._HOT_PATH_MAX_ROWS:
            return 0
        hot = self._hot
        # Owner-thread state, like the cache: rows whose read was started and
        # that no gather has collected yet, so a growing window prefix is not
        # asked for once per call.
        pending = getattr(self, "_warm_pending", None)
        if pending is None:
            pending = self._warm_pending = set()
        fresh = [
            row
            for row in dict.fromkeys(flat.tolist())
            if row not in hot and row not in pending
        ]
        if not fresh:
            return 0
        if not self._advise_rows(fresh):
            if self._pool is None:
                return 0  # nothing can read ahead without holding this thread
            self._submit_warm(np.asarray(fresh, dtype=np.int64), counted=False)
        if len(pending) + len(fresh) > self._HOT_PATH_MAX_ROWS:
            pending.clear()  # rows asked for and never gathered (a cut round)
        pending.update(fresh)
        self.prefetched_rows = getattr(self, "prefetched_rows", 0) + len(fresh)
        return len(fresh)

    def gather_raw_np(self, flat) -> tuple[mx.array, mx.array, mx.array]:
        """Gather the exact packed q4 row payload without dequantizing it."""

        names = ("weight", "scales", "biases")
        mats = self._rows_matrices(flat, names)
        parts = []
        for name in names:
            dt = self._maps[name][1]
            rows = mx.array(mats[name])
            if dt == "BF16":
                rows = rows.view(mx.bfloat16)
            elif dt == "F16":
                rows = rows.view(mx.float16)
            parts.append(rows)
        return tuple(parts)

    def gather_np(self, flat, prepared=None) -> mx.array:
        """Gather+dequantize rows for MATERIALIZED numpy int64 ids — the
        staged fast path: no graph tensor is evaluated here, so calling
        this before the step's graph is built costs no GPU sync.

        ``prepared`` is a row-matrix dict produced earlier by
        :meth:`prepare_rows_np` for these exact ids (the prefill lookahead).
        Only the MLX array construction below then runs on this thread; the
        bytes are the same either way."""
        if self.bits == 0:  # raw bf16 rows, no dequantize
            mats = (
                self._rows_matrices(flat, ("weight",))
                if prepared is None
                else prepared
            )
            dt = self._maps["weight"][1]
            rows = mx.array(mats["weight"])
            return rows.view(mx.bfloat16 if dt == "BF16" else mx.float16)
        names = ("weight", "scales", "biases")
        native_ssd = self._native_ssd
        if (
            prepared is None
            and native_ssd is not None
            and not self._use_segmented_gather
            and (
                not self._hot_cap_rows
                or int(getattr(native_ssd, "hot_cache_slots", 0) or 0) > 0
            )
            and self.bits in (2, 4, 8)
            and not getattr(native_ssd, "closed", False)
            and callable(getattr(native_ssd, "gather_dequant_mlx_sync", None))
        ):
            import numpy as np

            if getattr(self, "_verify_revision_on_gather", False):
                seg_table = getattr(self, "_segmented_table", None)
                if seg_table is not None:
                    seg_table.verify_revisions()
            flat_c = np.ascontiguousarray(np.asarray(flat, dtype=np.int64).reshape(-1))
            if flat_c.size <= 512:
                dt_tag = self._maps["scales"][1]
                dt_str = "bfloat16" if dt_tag == "BF16" else ("float16" if dt_tag == "F16" else None)
                if dt_str is not None:
                    self.native_gathers += 1
                    return native_ssd.gather_dequant_mlx_sync(flat_c, dt_str)
        mats = (
            self._rows_matrices(flat, names) if prepared is None else prepared
        )
        parts = []
        for name in names:
            dt = self._maps[name][1]
            rows = mx.array(mats[name])
            if dt == "BF16":
                rows = rows.view(mx.bfloat16)
            elif dt == "F16":
                rows = rows.view(mx.float16)
            parts.append(rows)
        w, s, b = parts
        return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits)

    def __call__(self, ids: mx.array, dim: int) -> mx.array:
        import numpy as np

        flat = np.asarray(ids.reshape(-1), dtype=np.int64)
        return self.gather_np(flat).reshape(*ids.shape, dim)


def _read_safetensors_header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


#: Cumulative host seconds and call count inside `NGramEmbedding.stage` --
#: the per-chunk PLE gather the census measures as 8 host-late stalls totalling
#: 2,313 ms.  One float and one int, bumped once per stage call; the prefill
#: loop snapshots them per chunk so the receipt can show WHERE the run-to-run
#: prefill variance lives.  Cumulative on purpose: deltas compose, a reset
#: shared between the generation loop and the model would not.
_PLE_STAGE_SECONDS = [0.0]
_PLE_STAGE_CALLS = [0]


def ple_stage_seconds() -> float:
    """Cumulative host seconds spent in the PLE n-gram stage gather."""

    return float(_PLE_STAGE_SECONDS[0])


def ple_stage_calls() -> int:
    """Number of PLE n-gram stage gathers so far."""

    return int(_PLE_STAGE_CALLS[0])


def _ngram_rows_np(
    ids_np,
    prev_np,
    *,
    mult,
    sizes,
    offs,
    eos: int,
    ngram_size: int,
    heads_per_ngram: int,
):
    """Exact host row arithmetic shared by staged and fixed-M4 paths."""
    import numpy as np

    hist = np.concatenate([prev_np, ids_np], axis=1)

    def shift(h, s):
        if s == 0:
            return h
        b, ln = h.shape
        pos = np.arange(ln, dtype=np.int64)[None, :]
        eos_pos = np.where(h == eos, pos, np.int64(-1))
        prev_incl = np.maximum.accumulate(eos_pos, axis=1)
        prev = np.concatenate(
            [np.full((b, 1), -1, dtype=np.int64), prev_incl[:, :-1]], axis=1
        )
        pos_in_seg = pos - (prev + 1)
        src = np.maximum(pos - s, 0)
        shifted = np.take_along_axis(h, src, axis=1)
        valid = (pos_in_seg >= s) & (pos - s >= 0)
        return np.where(valid, shifted, np.int64(eos))

    shifted = [shift(hist, s) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        mixed = shifted[0] * mult[0]
        for p in range(1, ngram):
            mixed = mixed ^ (shifted[p] * mult[p])
        blocks.append(mixed[..., None] % sizes[start:end] + offs[start:end])
    S = ids_np.shape[1]
    rows = np.concatenate(blocks, axis=-1)[:, -S:]
    return rows, hist[:, -(ngram_size - 1) :]


class _NativeDirectPLEOverlapHandle:
    """In-flight ``PleSsdTable.stage_async(..., dequant=True, out=buf)`` handle.

    Owns ``out_buf`` until ``join()`` or ``cancel()`` drains the GCD worker so
    no buffer use-after-free or aliasing can occur on early exits or errors.
    """

    __slots__ = (
        "ple_idx",
        "state_idx",
        "batch_size",
        "seq_len",
        "prev_np",
        "new_hist",
        "started_s",
        "_native_ssd",
        "_native_handle",
        "_sidecar",
        "_out_buf",
        "_done",
    )

    def __init__(
        self,
        *,
        ple_idx: int,
        state_idx: int,
        batch_size: int,
        seq_len: int,
        prev_np,
        new_hist,
        native_ssd: Any,
        native_handle: Any,
        sidecar: Any,
        out_buf: mx.array,
        started_s: float,
    ) -> None:
        self.ple_idx = ple_idx
        self.state_idx = state_idx
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.prev_np = prev_np
        self.new_hist = new_hist
        self.started_s = started_s
        self._native_ssd = native_ssd
        self._native_handle = native_handle
        self._sidecar = sidecar
        self._out_buf = out_buf
        self._done = False

    def join(self) -> mx.array:
        if self._done:
            assert self._out_buf is not None
            return self._out_buf
        ssd = self._native_ssd
        nh = self._native_handle
        sidecar = self._sidecar
        buf = self._out_buf
        self._native_handle = None
        self._native_ssd = None
        self._sidecar = None
        self._done = True
        if ssd is not None and nh is not None:
            out = ssd.join(nh)
            if sidecar is not None and hasattr(sidecar, "native_gathers"):
                try:
                    sidecar.native_gathers += 1
                except Exception:
                    pass
            if isinstance(out, mx.array):
                self._out_buf = out
                return out
        return buf

    def cancel(self) -> None:
        if self._done:
            self._out_buf = None
            return
        ssd = self._native_ssd
        nh = self._native_handle
        self._native_handle = None
        self._native_ssd = None
        self._sidecar = None
        self._done = True
        try:
            if ssd is not None and nh is not None:
                ssd.join(nh)
        except Exception:
            pass
        finally:
            self._out_buf = None


class NGramEmbedding(nn.Module):
    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (args.ngram_size - 1) * args.heads_per_ngram
        self.eos_id = args.eos_id
        head_dim = args.ple_embed_dim // self.ngram_heads

        sizes, offsets, total = _head_vocab_layout(
            args.ngram_vocab_size_base, self.ngram_heads, ple_index
        )
        div = args.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / div) * div
        # Checkpoint buffers overwrite these derived values on load.
        self.layer_multipliers = mx.array(
            _build_layer_multipliers(args.vocab_size, args.ngram_size, ple_index, args.seed),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(offsets, dtype=mx.int64)
        self.ngram_embedding = NGramTable(
            padded, head_dim, sidecar=getattr(args, "ngram_sidecar", False)
        )

    def _shift_ignore_eos(self, ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return ids
        B, L = ids.shape
        pos = mx.arange(L, dtype=mx.int64)[None, :]
        eos_pos = mx.where(ids == self.eos_id, pos, mx.array(-1, dtype=mx.int64))
        prev_incl = mx.cummax(eos_pos, axis=1)
        prev = mx.concatenate(
            [mx.full((B, 1), -1, dtype=mx.int64), prev_incl[:, :-1]], axis=1
        )
        seg_start = prev + 1
        pos_in_seg = pos - seg_start
        src = pos - shift
        gather = mx.maximum(src, 0)
        shifted = mx.take_along_axis(ids, gather, axis=1)
        valid = (pos_in_seg >= shift) & (src >= 0)
        return mx.where(valid, shifted, mx.array(self.eos_id, dtype=mx.int64))

    # ---- staged fast path -------------------------------------------------
    # The row ids are a pure function of the token ids, so they can be
    # computed in numpy BEFORE the step's graph exists. The in-graph path
    # below forces a mid-forward GPU sync at layer 1 of every step
    # (np.asarray on a graph tensor + CPU gather while the pipeline
    # stalls); staging moves all of that to the top of Model.__call__,
    # where the previous step is already evaluated and the sync is free.
    # MTPLX_NGRAM_STAGE=0 disables; MTPLX_NGRAM_STAGE_VERIFY=1 also runs
    # the graph path and asserts equality (QA mode).

    def _np_consts(self):
        import numpy as np

        c = getattr(self, "_np_consts_cache", None)
        if c is None:
            c = (
                np.array(self.layer_multipliers, dtype=np.int64),
                np.array(self.ngram_heads_vocab_sizes, dtype=np.int64),
                np.array(self.ngram_heads_offsets, dtype=np.int64),
            )
            self._np_consts_cache = c
        return c

    def _rows_np(self, ids_np, prev_np):
        mult, sizes, offs = self._np_consts()
        return _ngram_rows_np(
            ids_np,
            prev_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=self.eos_id,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
        )

    def _take_prefill_lookahead(self, ids_np, flat):
        """Worker-prepared rows for this prefill chunk, then queue the next.

        Returns the raw row matrices a worker thread already gathered for
        exactly these ids, or None (every miss is counted, none is silent).
        The order matters: `take` frees the one slot BEFORE `submit` fills it
        with the following chunk, so the worker runs during this chunk's
        forward instead of after it.
        """

        import numpy as np

        from mtplx import ple_prefill_lookahead as lookahead_mod

        lookahead = lookahead_mod.active_lookahead()
        if lookahead is None:
            # No lookahead to consume: either the flag is off, or the prefill
            # is one chunk and the lane is inert by construction (nothing to
            # look ahead FROM).  The first-gather-early lane exists exactly
            # for that second case -- it is the whole win on a short prompt --
            # so it is consumed here rather than through the lookahead.
            return self._take_first_gather_early(ids_np, flat)
        index = lookahead.span_index_of(ids_np)
        if index is None:
            # Not a chunk of the planned prompt (an MTP verify width, a
            # restored suffix, a spliced prompt): take the ordinary path and
            # leave the pending slot alone.
            lookahead_mod.count("miss_unknown_span")
            return None
        payload = lookahead.take(index)
        lookahead.submit(lookahead.next_index(index))
        if payload is None:
            return None
        worker_flat, matrices = payload
        if not np.array_equal(worker_flat, flat):
            # The worker derives the chunk's PLE history from the plan; the
            # owner derives it from the live cache. They agree on a plain
            # chunked prefill and this proves it per chunk rather than
            # assuming it -- a prefix-cache restore that shifts the history
            # lands here and pays the ordinary gather, exactly.
            lookahead_mod.count("miss_row_mismatch")
            return None
        lookahead_mod.count("consumed_rows", int(flat.shape[0]))
        return matrices

    def _take_first_gather_early(self, ids_np, flat):
        """Worker-prepared rows for a chunk the lookahead never armed for."""

        import numpy as np

        from mtplx import ple_prefill_lookahead as lookahead_mod

        early = lookahead_mod.active_early_first_gather()
        if early is None:
            return None
        payload = early.take(ids_np)
        if payload is None:
            return None
        worker_flat, matrices = payload
        if not np.array_equal(worker_flat, flat):
            # Same proof the lookahead takes per chunk: the worker derived the
            # history from the plan, the owner from the live cache.  A restore
            # that shifts the history lands here and pays the ordinary gather,
            # exactly.
            lookahead_mod.count("early_row_mismatch")
            return None
        lookahead_mod.count("early_consumed_rows", int(flat.shape[0]))
        return matrices

    def _prefill_span_rows(self, plan_ids, start: int, end: int):
        """Sidecar row ids for one PLANNED prompt span -- worker thread.

        Pure NumPy: no MLX array is created or touched here.  The history is
        reconstructed from the plan (EOS-padded at the prompt head) exactly as
        `stage` reconstructs it from the PLE state cache.
        """

        import numpy as np

        ids = np.ascontiguousarray(plan_ids[start:end]).reshape(1, -1)
        context = self.context_len
        head = plan_ids[max(0, start - context) : start]
        if len(head) < context:
            head = np.concatenate(
                [
                    np.full(context - len(head), self.eos_id, dtype=np.int64),
                    head,
                ]
            )
        prev = np.ascontiguousarray(head).reshape(1, -1)
        rows, _ = self._rows_np(ids, prev)
        return np.ascontiguousarray(rows.reshape(-1))

    def _sidecar_map_names(self, sidecar):
        return ("weight",) if sidecar.bits == 0 else (
            "weight",
            "scales",
            "biases",
        )

    def prefill_lookahead_prepare(
        self,
        plan_ids,
        start: int,
        end: int,
        *,
        vectorized: bool | None = None,
        record=None,
        warm: str | None = None,
    ):
        """Hash one PLANNED prompt span and gather its rows -- worker thread."""

        sidecar = self.ngram_embedding._sidecar
        if sidecar is None:
            return None
        flat = self._prefill_span_rows(plan_ids, start, end)
        prepared = sidecar.prepare_rows_np(
            flat,
            self._sidecar_map_names(sidecar),
            vectorized=vectorized,
            record=record,
            warm=warm,
        )
        if prepared is None:
            return None
        _unique, matrices = prepared
        return (flat, matrices)

    def first_gather_early_prepare(self, plan_ids, start: int, end: int, record):
        """The first chunk's gather, started at request arrival.

        Same expression, same maps, same ids as `prefill_lookahead_prepare`;
        it exists only to match the early lane's submit signature, to carry
        the receipt dict the worker fills in, and to read cold rows on the
        pread pool: this gather runs before any forward, so its read time is
        the time to first token, and there the pool is the faster reader.
        """

        return self.prefill_lookahead_prepare(
            plan_ids, start, end, vectorized=True, record=record, warm="pool"
        )

    def first_gather_prefetch_rest(self, plan_ids, start: int, record):
        """Page-warm the REST of the prompt's rows -- worker thread.

        Chained off the first chunk's future rather than merely submitted
        after it, so it can never delay the take whatever the pool's worker
        count.  It is the madvise(WILLNEED)
        equivalent for a hash-scattered row set: the rows are hashed span by
        span (bounded memory), and then either read in ascending order
        straight off the memmaps when they are already in core, or handed to
        the sidecar's own 16-thread pread pool when they are not -- the same
        pool, and the same GIL-releasing reads, that each chunk's gather would
        otherwise issue for itself one chunk at a time.

        Cold rows are asked for in the order the prefill needs them, a span
        at a time.  The kernel is asked first (``ple_row_gather.advise_rows``:
        it issues the reads itself, no thread reads a row and nothing waits),
        and only the maps that are not in core.  A chunk whose rows are still
        on their way when its own gather runs reads them through the pool as
        before, and waits for those pages alone.  Where the maps cannot be
        advised the pread pool reads the span, and each span is waited for
        before the next is queued, for this reason: the pool is
        first in, first out and every chunk's own gather queues its reads
        there too: with the whole prompt's rows queued at once in file order
        (as this did until 2026-11-11) the third chunk's gather waited behind
        all of them, and the GPU sat idle until the last row of the prompt had
        been read (64K cold on a 128 GB Mac whose table is 57% in core: 6.8 GB
        read over 7.6 s, no forward started for the last 3.7 s of it; rows
        n3p1-1111-1951).  Span by span the reads run ahead of the forwards (two
        spans a second against a forward every 1.7 s), so a later chunk finds
        its rows in core and never enters the pool, and one that does waits
        behind one span at most.  The same rows are read, each once.
        """

        import numpy as np

        from mtplx.ple_row_gather import (
            advise_rows,
            cold_map_names,
            touch_rows,
            warm_decision,
        )

        sidecar = self.ngram_embedding._sidecar
        if sidecar is None:
            return 0
        total = int(np.asarray(plan_ids).reshape(-1).shape[0])
        width = max(int(start), 2048 if int(start) < 256 else 1)
        pieces = []
        for begin in range(int(start), total, width):
            pieces.append(
                np.unique(
                    self._prefill_span_rows(plan_ids, begin, min(total, begin + width))
                )
            )
        if not pieces:
            return 0
        rows = np.unique(np.concatenate(pieces))
        names = self._sidecar_map_names(sidecar)
        maps = [sidecar._maps[name][0] for name in names]
        path, _fraction = warm_decision(maps, rows)
        if path == "vectorized":
            touched = touch_rows(maps, rows)
        elif sidecar._pool is not None:
            only = cold_map_names(dict(zip(names, maps)), rows)
            cold_maps = (
                maps
                if only is None
                else [m for name, m in zip(names, maps) if name in set(only)]
            )
            seen = None
            touched = 0
            advised = 0
            advising = True
            if record is not None:
                # A status read while this runs shows the path and how far it
                # has got.
                record["prefetch_rest_path"] = "advise"
                record["prefetch_rest_rows"] = 0
                record["prefetch_rest_advised_rows"] = 0
            for piece in pieces:
                fresh = (
                    piece
                    if seen is None
                    else np.setdiff1d(piece, seen, assume_unique=True)
                )
                if not fresh.size:
                    continue
                if advising and advise_rows(cold_maps, fresh) is not None:
                    advised += int(fresh.size)
                else:
                    # The maps cannot be advised: the pool reads this span
                    # and every later one, each waited for.
                    advising = False
                    if only is None:
                        sidecar._warm(fresh, counted=False)
                    else:
                        sidecar._warm(fresh, counted=False, only=only)
                touched += int(fresh.size)
                if record is not None:
                    record["prefetch_rest_rows"] = touched
                    record["prefetch_rest_advised_rows"] = advised
                seen = fresh if seen is None else np.union1d(seen, fresh)
            path = (
                "advise"
                if advised == touched
                else ("pread" if advised == 0 else "advise_then_pread")
            )
        else:
            # Cold rows and MTPLX_NGRAM_PREFETCH=0: reading them here would be
            # serial demand faults with the GIL held, which is the generation
            # thread's problem, not this task's.  Leave them to the chunk that
            # needs them.
            path, touched = "skipped", 0
        if record is not None:
            record["prefetch_rest_rows"] = touched
            record["prefetch_rest_path"] = path
        return touched

    def stage(self, input_ids: mx.array, cache: Optional[ArraysCache], state_idx: int):
        """Precompute this step's rows before any graph is built."""
        started = time.perf_counter()
        try:
            self._stage_body(input_ids, cache, state_idx)
        finally:
            _PLE_STAGE_SECONDS[0] += time.perf_counter() - started
            _PLE_STAGE_CALLS[0] += 1

    def start_stage_overlap(
        self,
        input_ids: mx.array,
        cache: Optional[ArraysCache],
        state_idx: int,
        *,
        ple_idx: int,
    ):
        """Kick off async CPU/SSD PLE row prefetch to overlap behind Layer 0.

        Returns an ``OverlappedPLEStageHandle`` when launched, or ``None`` when
        the caller should use synchronous :meth:`stage` (e.g. GPU-resident PLE,
        no sidecar, disabled staging, or an already-active prefill lookahead).
        """
        import numpy as np

        if getattr(self, "_gpu_ple_table", None) is not None:
            return None
        sidecar = self.ngram_embedding._sidecar
        if sidecar is None or os.environ.get("MTPLX_NGRAM_STAGE", "1") == "0":
            return None
        from mtplx import ple_prefill_lookahead as lookahead_mod

        if (
            lookahead_mod.active_lookahead() is not None
            or lookahead_mod.active_early_first_gather() is not None
        ):
            return None
        from mtplx.kernels.ple_gpu_resident import start_overlapped_ple_stage

        started = time.perf_counter()
        try:
            ids_np = np.asarray(input_ids, dtype=np.int64)
            B, S = ids_np.shape
            if cache is not None and cache[state_idx] is not None:
                prev_np = np.asarray(cache[state_idx], dtype=np.int64)
            else:
                prev_np = np.full((B, self.context_len), self.eos_id, dtype=np.int64)
            # Zero-copy async NEON dequant directly into a unified Metal buffer
            # overlapped behind Layers 0..ple_idx-1 (eliminates raw copy + GPU
            # mx.dequantize on finish_stage_overlap).
            native_ssd = getattr(sidecar, "_native_ssd", None)
            sidecar_bits = int(getattr(sidecar, "bits", 0) or 0)
            hot_ok = (
                getattr(sidecar, "_flat_hot", None) is None
                and not getattr(sidecar, "_hot_cap_rows", 0)
            ) or int(getattr(native_ssd, "hot_cache_slots", 0) or 0) > 0
            if (
                native_ssd is not None
                and hot_ok
                and not getattr(sidecar, "_use_segmented_gather", False)
                and not getattr(native_ssd, "closed", False)
                and sidecar_bits in (0, 2, 4, 8)
                and callable(getattr(native_ssd, "stage_async", None))
                and callable(getattr(native_ssd, "join", None))
            ):
                maps = getattr(sidecar, "_maps", None) or {}
                meta_entry = maps.get("weight" if sidecar_bits == 0 else "scales")
                dt_tag = meta_entry[1] if isinstance(meta_entry, tuple) and len(meta_entry) >= 2 else ""
                if dt_tag in ("BF16", "F16"):
                    dt_str = "bfloat16" if dt_tag == "BF16" else "float16"
                    eff_dt = mx.bfloat16 if dt_tag == "BF16" else mx.float16
                    row_dim = int(getattr(native_ssd, "dim", 0) or 0)
                    total_heads = int(self.ngram_heads)
                    est_rows = int(B) * int(S) * total_heads
                    if 0 < est_rows <= 512 and row_dim > 0:
                        if getattr(sidecar, "_verify_revision_on_gather", False):
                            seg_table = getattr(sidecar, "_segmented_table", None)
                            if seg_table is not None:
                                seg_table.verify_revisions()
                        from mtplx.kernels import ple_fast_decode as _pfd

                        mult, sizes, offs = self._np_consts()
                        rows, new_hist = _pfd.fast_ngram_rows_np(
                            ids_np,
                            prev_np,
                            mult=mult,
                            sizes=sizes,
                            offs=offs,
                            eos=int(self.eos_id),
                            ngram_size=int(self.ngram_size),
                            heads_per_ngram=int(self.heads_per_ngram),
                        )
                        flat_c = np.ascontiguousarray(rows.reshape(-1), dtype=np.int64)
                        # Fresh per-call unified buffer from MLX's pooled allocator
                        # prevents aliasing if a caller chains unevaluated eager calls.
                        stage_buf = mx.zeros(
                            (int(B), int(S), total_heads * row_dim),
                            dtype=eff_dt,
                            stream=mx.cpu,
                        )
                        mx.eval(stage_buf)
                        try:
                            nh = native_ssd.stage_async(
                                flat_c,
                                dequant=True,
                                out_dtype=dt_str,
                                out=stage_buf,
                            )
                        except TypeError:
                            nh = None
                        if nh is not None:
                            return _NativeDirectPLEOverlapHandle(
                                ple_idx=int(ple_idx),
                                state_idx=int(state_idx),
                                batch_size=int(B),
                                seq_len=int(S),
                                prev_np=prev_np,
                                new_hist=new_hist,
                                native_ssd=native_ssd,
                                native_handle=nh,
                                sidecar=sidecar,
                                out_buf=stage_buf,
                                started_s=started,
                            )
            return start_overlapped_ple_stage(
                self,
                ids_np,
                prev_np,
                ple_idx=ple_idx,
                state_idx=state_idx,
                started_s=started,
            )
        except Exception:
            return None

    def finish_stage_overlap(self, handle) -> None:
        """Join an in-flight Layer-0 overlapped PLE handle right before Layer ``ple_idx``."""
        from mtplx.kernels.ple_gpu_resident import join_overlapped_ple_stage

        sidecar = self.ngram_embedding._sidecar
        if sidecar is None:
            handle.cancel()
            return
        join_started = time.perf_counter()
        try:
            if isinstance(handle, _NativeDirectPLEOverlapHandle):
                emb = handle.join()
                self._staged = (
                    handle.batch_size,
                    handle.seq_len,
                    emb,
                    mx.array(handle.new_hist),
                    mx.array(handle.prev_np),
                )
                return
            rows, new_hist, prepared = join_overlapped_ple_stage(handle)
            B, S = handle.batch_size, handle.seq_len
            flat = rows.reshape(-1)
            use_fast_ple = False
            if prepared is None and _ple_fast_decode_enabled():
                from mtplx.kernels import ple_fast_decode as _pfd

                total_heads = (int(self.ngram_size) - 1) * int(self.heads_per_ngram)
                use_fast_ple = _pfd.ple_fast_decode_batched_eligible(B, S, total_heads)
            if use_fast_ple:
                emb = _pfd.fast_sidecar_gather_rows(
                    sidecar,
                    flat,
                    hot_cache=getattr(sidecar, "_flat_hot", None),
                )
            else:
                emb = sidecar.gather_np(flat, prepared=prepared)
            emb = emb.reshape(B, S, -1)
            self._staged = (B, S, emb, mx.array(new_hist), mx.array(handle.prev_np))
        except Exception as exc:  # exact graph fallback stays available
            if not getattr(self, "_stage_warned", False):
                self._stage_warned = True
                print(
                    f"[qwen4_exp] ngram overlap staging disabled after error: {exc!r}",
                    flush=True,
                )
            self._staged = None
        finally:
            _PLE_STAGE_SECONDS[0] += time.perf_counter() - join_started
            _PLE_STAGE_CALLS[0] += 1

    def _stage_body(self, input_ids, cache, state_idx):
        import numpy as np

        if getattr(self, "_gpu_ple_table", None) is not None:
            return
        sidecar = self.ngram_embedding._sidecar
        if sidecar is None or os.environ.get("MTPLX_NGRAM_STAGE", "1") == "0":
            return
        try:
            ids_np = np.asarray(input_ids, dtype=np.int64)
            B, S = ids_np.shape
            if cache is not None and cache[state_idx] is not None:
                prev_np = np.asarray(cache[state_idx], dtype=np.int64)
            else:
                prev_np = np.full((B, self.context_len), self.eos_id, dtype=np.int64)
            use_fast_ple = False
            if _ple_fast_decode_enabled():
                from mtplx.kernels import ple_fast_decode as _pfd

                total_heads = (int(self.ngram_size) - 1) * int(self.heads_per_ngram)
                use_fast_ple = _pfd.ple_fast_decode_batched_eligible(B, S, total_heads)
            if use_fast_ple:
                mult, sizes, offs = self._np_consts()
                rows, new_hist = _pfd.fast_ngram_rows_np(
                    ids_np,
                    prev_np,
                    mult=mult,
                    sizes=sizes,
                    offs=offs,
                    eos=int(self.eos_id),
                    ngram_size=int(self.ngram_size),
                    heads_per_ngram=int(self.heads_per_ngram),
                )
                flat = rows.reshape(-1)
                emb = _pfd.fast_sidecar_gather_rows(
                    sidecar,
                    flat,
                    hot_cache=getattr(sidecar, "_flat_hot", None),
                )
            else:
                rows, new_hist = self._rows_np(ids_np, prev_np)
                flat = rows.reshape(-1)
                emb = sidecar.gather_np(
                    flat, prepared=self._take_prefill_lookahead(ids_np, flat)
                )
            emb = emb.reshape(B, S, -1)
            self._staged = (B, S, emb, mx.array(new_hist), mx.array(prev_np))
        except Exception as exc:  # exact graph fallback stays available
            if not getattr(self, "_stage_warned", False):
                self._stage_warned = True
                print(f"[qwen4_exp] ngram staging disabled after error: {exc!r}",
                      flush=True)
            self._staged = None

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache], state_idx: int):
        gpu_table = getattr(self, "_gpu_ple_table", None)
        if gpu_table is not None:
            return gpu_table.forward_cache(input_ids, cache, state_idx)
        compiled = _COMPILED_VERIFY_PLE.get()
        if compiled is not None:
            ids = input_ids.astype(mx.int64)
            B, _S = ids.shape
            if cache is not None and cache[state_idx] is not None:
                prev = cache[state_idx]
            else:
                prev = mx.full(
                    (B, self.context_len), self.eos_id, dtype=mx.int64
                )
            if cache is not None:
                if _S >= self.context_len:
                    cache[state_idx] = mx.contiguous(ids[:, -self.context_len :])
                else:
                    cache[state_idx] = mx.concatenate([prev[:, _S:], ids], axis=1)
            return compiled
        staged = getattr(self, "_staged", None)
        if staged is not None:
            self._staged = None
            sB, sS, emb, new_hist, prev = staged
            B, S = input_ids.shape
            if sB == B and sS == S:
                if os.environ.get("MTPLX_NGRAM_STAGE_VERIFY", "0") == "1":
                    ref = self._graph_path(input_ids, None, state_idx, prev=prev)
                    ok = bool(
                        mx.allclose(
                            ref.astype(mx.float32), emb.astype(mx.float32)
                        )
                    )
                    if not ok:
                        raise RuntimeError(
                            "ngram staged/graph mismatch — staging math broke"
                        )
                if cache is not None:
                    cache[state_idx] = new_hist
                self._stage_consumed = getattr(self, "_stage_consumed", 0) + 1
                self._stage_census()
                return emb
            # staged rows were computed for a different call shape — count it,
            # a silent fall-through here is exactly what an A/B cannot survive
            self._stage_bypassed = getattr(self, "_stage_bypassed", 0) + 1
        self._graph_calls = getattr(self, "_graph_calls", 0) + 1
        self._stage_census()
        return self._graph_path(input_ids, cache, state_idx)

    def _stage_census(self):
        if os.environ.get("MTPLX_NGRAM_STAGE_DEBUG", "0") != "1":
            return
        n = getattr(self, "_stage_consumed", 0) + getattr(self, "_graph_calls", 0)
        if n in (8, 64) or n % 512 == 0:
            sidecar = self.ngram_embedding._sidecar
            hot = (
                f" hot={sidecar.hot_hits}/{sidecar.hot_hits + sidecar.hot_misses}"
                if sidecar is not None
                else ""
            )
            print(
                f"[qwen4_exp] ngram path census: staged={getattr(self, '_stage_consumed', 0)} "
                f"graph={getattr(self, '_graph_calls', 0)} "
                f"stale-shape={getattr(self, '_stage_bypassed', 0)}{hot}",
                flush=True,
            )

    def _graph_path(self, input_ids, cache, state_idx, prev=None):
        ids = input_ids.astype(mx.int64)
        B, S = ids.shape
        if prev is None:
            if cache is not None and cache[state_idx] is not None:
                prev = cache[state_idx]
            else:
                prev = mx.full((B, self.context_len), self.eos_id, dtype=mx.int64)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[state_idx] = mx.contiguous(history[:, -self.context_len :])

        shifted = [self._shift_ignore_eos(history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for p in range(1, ngram):
                mixed = mx.bitwise_xor(mixed, shifted[p] * self.layer_multipliers[p])
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            head_ids = mx.remainder(mixed[..., None], sizes.reshape(1, 1, -1))
            blocks.append(head_ids + offsets.reshape(1, 1, -1))
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -S:]
        emb = self.ngram_embedding(ngram_ids)
        return emb.reshape(B, S, -1)


PLE_TWO_CLOSURE_PREFILL_ENV = "MTPLX_PLE_TWO_CLOSURE_PREFILL"
_PLE_TWO_CLOSURE_OFF = frozenset({"0", "off", "false", "no"})
_PLE_TWO_CLOSURE_STATS: dict[str, int] = {
    "metal_hits": 0,
    "compiled_fallback": 0,
    "skips_disabled": 0,
}


def _ple_two_closure_prefill_enabled() -> bool:
    """True unless ``MTPLX_PLE_TWO_CLOSURE_PREFILL`` is explicitly turned off (default ON)."""

    raw = os.environ.get(PLE_TWO_CLOSURE_PREFILL_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _PLE_TWO_CLOSURE_OFF


def ple_two_closure_prefill_stats() -> dict[str, int]:
    """Return process-lifetime 2-closure PLE prefill counters."""

    return dict(_PLE_TWO_CLOSURE_STATS)


def reset_ple_two_closure_prefill_stats() -> None:
    """Zero 2-closure PLE prefill counters (tests & diagnostics)."""

    for key in _PLE_TWO_CLOSURE_STATS:
        _PLE_TWO_CLOSURE_STATS[key] = 0


def _round_to_stream_f32(val: float, dtype: mx.Dtype) -> float:
    """Round a Python float to BF16 or FP16 IEEE round-to-nearest-even (pure CPU, no eval)."""

    import struct

    if dtype == mx.float16:
        import numpy as np

        return float(np.float16(val))
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


@lru_cache(maxsize=32)
def _ple_sqrt_h_operand(hidden_size: int, dtype: mx.Dtype) -> mx.array:
    """1-element device float32 holding ``T(sqrt(hidden_size))`` so Metal cannot
    constant-fold ``precise::divide(float(dot), sqrt_h)`` into a 16-bit reciprocal."""

    return mx.array([_round_to_stream_f32(math.sqrt(float(hidden_size)), dtype)], dtype=mx.float32)


@lru_cache(maxsize=32)
def _ple_prefill_gate_gvn_kernel(
    hidden_size: int,
    hc_count: int,
    eps_k: float,
    eps_q: float,
    eps_c: float,
    dtype: mx.Dtype,
):
    """Closure 1 (TG=256 <= 704): fuses ``norm_key`` + ``norm_query`` + gate dot
    + signed-sqrt + precise ``sigmoid`` + ``value * gate_sig`` + ``norm_conv``
    in registers without writing intermediate ``[B, S, hc * H]`` tensors to DRAM."""

    import struct

    from mtplx.kernels.qwen4_stream_dtype import kernel_suffix, specialize

    h_i, hc_i = int(hidden_size), int(hc_count)
    tg = 256
    vlanes = h_i // 4
    rounds = (vlanes + tg - 1) // tg
    vsgs = (vlanes + 31) // 32
    eps_gate = _round_to_stream_f32(1.0e-6, dtype)
    ek, eq, ec = float(eps_k), float(eps_q), float(eps_c)
    eps_tag = ""
    if (ek, eq, ec) != (1e-6, 1e-6, 1e-6):
        hk = struct.unpack("<I", struct.pack("<f", ek))[0]
        hq = struct.unpack("<I", struct.pack("<f", eq))[0]
        hc_bits = struct.unpack("<I", struct.pack("<f", ec))[0]
        eps_tag = f"_e{hk:08x}_{hq:08x}_{hc_bits:08x}"
    src = f"""
    using namespace metal;
    constexpr uint HIDDEN = {h_i}u;
    constexpr uint HC = {hc_i}u;
    constexpr uint TG = {tg}u;
    constexpr uint NSG = TG / 32u;
    constexpr uint VL = {vlanes}u;
    constexpr uint ROUNDS = {rounds}u;
    constexpr uint VS = {vsgs}u;
    constexpr float EPS_K = {ek!r}f;
    constexpr float EPS_Q = {eq!r}f;
    constexpr float EPS_C = {ec!r}f;
    constexpr float EPS_GATE = {eps_gate!r}f;

    const uint stream = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float partial_k[32];
    threadgroup float partial_q[32];
    threadgroup bfloat partial_dot[32];
    threadgroup float scalars[3];

    const size_t stream_base = ((size_t)row * HC + stream) * HIDDEN;
    const size_t val_base = (size_t)row * HIDDEN;
    const size_t w_base = (size_t)stream * HIDDEN;

    bfloat k_vals[ROUNDS][4];
    bfloat q_vals[ROUNDS][4];
    float k_sums[ROUNDS];
    float q_sums[ROUNDS];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        float tk = 0.0f;
        float tq = 0.0f;
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat kv = key_raw[stream_base + e];
                const bfloat qv = hidden[stream_base + e];
                k_vals[k][i] = kv;
                q_vals[k][i] = qv;
                const float fk = float(kv);
                const float fq = float(qv);
                tk += fk * fk;
                tq += fq * fq;
            }}
        }}
        k_sums[k] = tk;
        q_sums[k] = tq;
    }}

    if (sg == 0u) {{
        partial_k[lane] = 0.0f;
        partial_q[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const float sk = simd_sum(k_sums[k]);
        const float sq = simd_sum(q_sums[k]);
        const uint vs = sg + NSG * k;
        if (lane == 0u && vs < VS) {{
            partial_k[vs] = sk;
            partial_q[vs] = sq;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const float tot_k = simd_sum(partial_k[lane]);
        const float tot_q = simd_sum(partial_q[lane]);
        if (lane == 0u) {{
            scalars[0] = metal::precise::rsqrt(
                metal::precise::divide(tot_k, float(HIDDEN)) + EPS_K
            );
            scalars[1] = metal::precise::rsqrt(
                metal::precise::divide(tot_q, float(HIDDEN)) + EPS_Q
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_k = scalars[0];
    const float inv_q = scalars[1];

    bfloat dot_sums[ROUNDS];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        bfloat dt = bfloat(0.0f);
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat kn = bfloat(
                    float(bfloat(float(k_vals[k][i]) * inv_k)) * float(nk_w[w_base + e])
                );
                const bfloat qn = bfloat(
                    float(bfloat(float(q_vals[k][i]) * inv_q)) * float(nq_w[w_base + e])
                );
                const bfloat prod = bfloat(float(kn) * float(qn));
                dt = bfloat(float(prod) + float(dt));
            }}
        }}
        dot_sums[k] = dt;
    }}
    if (sg == 0u) {{
        partial_dot[lane] = bfloat(0.0f);
        partial_k[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const bfloat sd = simd_sum(dot_sums[k]);
        const uint vs = sg + NSG * k;
        if (lane == 0u && vs < VS) {{
            partial_dot[vs] = sd;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const bfloat dot_t = simd_sum(partial_dot[lane]);
        if (lane == 0u) {{
            const bfloat g_div_t = bfloat(metal::precise::divide(float(dot_t), sqrt_h_buf[0]));
            const float g_div = float(g_div_t);
            const float g_abs = metal::fabs(g_div);
            const float g_clamped = metal::max(g_abs, EPS_GATE);
            const float g_sgn = (g_div > 0.0f) ? 1.0f : ((g_div < 0.0f) ? -1.0f : 0.0f);
            const bfloat g_val = bfloat(float(bfloat(metal::precise::sqrt(g_clamped))) * g_sgn);
            const bfloat ge = metal::precise::exp(metal::abs(g_val));
            const bfloat sy = metal::precise::divide(bfloat(1), bfloat(1) + ge);
            const bfloat g_sig = (g_val < bfloat(0)) ? sy : (bfloat(1) - sy);
            gate_sig[(size_t)row * HC + stream] = g_sig;
            scalars[2] = float(g_sig);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gs_f = scalars[2];

    float c_sums[ROUNDS];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        float tc = 0.0f;
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat gv = bfloat(float(value[val_base + e]) * gs_f);
                k_vals[k][i] = gv;
                const float fg = float(gv);
                tc += fg * fg;
            }}
        }}
        c_sums[k] = tc;
    }}
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const float sc = simd_sum(c_sums[k]);
        const uint vs = sg + NSG * k;
        if (lane == 0u && vs < VS) {{
            partial_k[vs] = sc;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
        const float tot_c = simd_sum(partial_k[lane]);
        if (lane == 0u) {{
            scalars[0] = metal::precise::rsqrt(
                metal::precise::divide(tot_c, float(HIDDEN)) + EPS_C
            );
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = scalars[0];

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < ROUNDS; ++k) {{
        const uint v = tid + TG * k;
        if (v < VL) {{
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const uint e = v * 4u + i;
                const bfloat scaled = bfloat(float(k_vals[k][i]) * inv_c);
                gvn[stream_base + e] = bfloat(float(scaled) * float(nc_w[w_base + e]));
            }}
        }}
    }}
    """
    hdr = "#include <metal_simdgroup>\n#include <metal_stdlib>\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_ple_prefill_gate_gvn_h{h_i}_hc{hc_i}{eps_tag}{kernel_suffix(dtype)}",
        input_names=["key_raw", "hidden", "value", "nk_w", "nq_w", "nc_w", "sqrt_h_buf"],
        output_names=["gate_sig", "gvn"],
        header=specialize(hdr, dtype),
        source=specialize(src, dtype),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _ple_prefill_conv_tail_kernel(
    hidden_size: int,
    hc_count: int,
    kernel_size: int,
    dilation: int,
    has_state: bool,
    add_hidden: bool,
    dtype: mx.Dtype,
):
    """Closure 2 (TG=256 <= 704): dilated depthwise conv directly over
    ``(state, gvn)`` with zero ``mx.concatenate`` window copy + precise SiLU +
    inline ``value * gate_sig`` + optional inline ``+ hidden`` residual add."""

    from mtplx.kernels.qwen4_stream_dtype import kernel_suffix, specialize

    h_i, hc_i = int(hidden_size), int(hc_count)
    c_i = h_i * hc_i
    k_i, d_i = int(kernel_size), int(dilation)
    state_len = (k_i - 1) * d_i
    hs_flag = 1 if (has_state and state_len > 0) else 0
    ah_flag = 1 if add_hidden else 0
    if state_len > 0:
        tap_expr = (
            "const bfloat tap = (pos < STATE_LEN) "
            "? state[((size_t)b * STATE_LEN + pos) * CHANS + col] "
            ": gvn[((size_t)b * seq_len + (pos - STATE_LEN)) * CHANS + col];"
            if hs_flag
            else "const bfloat tap = (pos < STATE_LEN) "
            "? bfloat(0.0f) "
            ": gvn[((size_t)b * seq_len + (pos - STATE_LEN)) * CHANS + col];"
        )
    else:
        tap_expr = "const bfloat tap = gvn[((size_t)b * seq_len + pos) * CHANS + col];"
    out_expr = (
        "out[(size_t)row * CHANS + col] = bfloat(float(hidden[(size_t)row * CHANS + col]) + float(ple_val));"
        if ah_flag
        else "out[(size_t)row * CHANS + col] = ple_val;"
    )
    src = f"""
    using namespace metal;
    constexpr uint HIDDEN = {h_i}u;
    constexpr uint HC = {hc_i}u;
    constexpr uint CHANS = {c_i}u;
    constexpr uint K_TAPS = {k_i}u;
    constexpr uint DIL = {d_i}u;
    constexpr uint STATE_LEN = {state_len}u;

    const uint col = threadgroup_position_in_grid.x * 256u + thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    if (col >= CHANS) {{
        return;
    }}
    const uint seq_len = (uint)gvn_shape[1];
    const uint b = row / seq_len;
    const uint s = row - b * seq_len;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < K_TAPS; ++k) {{
        const uint pos = s + k * DIL;
        {tap_expr}
        acc += float(tap) * float(conv_w[(size_t)col * K_TAPS + k]);
    }}
    const bfloat conv_t = bfloat(acc);
    const bfloat ce = metal::precise::exp(metal::abs(conv_t));
    const bfloat sy = metal::precise::divide(bfloat(1), bfloat(1) + ce);
    const bfloat c_sig = (conv_t < bfloat(0)) ? sy : (bfloat(1) - sy);
    const bfloat conv_silu = conv_t * c_sig;
    const uint stream = col / HIDDEN;
    const uint d = col - stream * HIDDEN;
    const bfloat gv = bfloat(
        float(value[(size_t)row * HIDDEN + d]) * float(gate_sig[(size_t)row * HC + stream])
    );
    const bfloat ple_val = bfloat(float(gv) + float(conv_silu));
    {out_expr}
    """
    hdr = "#include <metal_stdlib>\n"
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_ple_prefill_tail_h{h_i}_hc{hc_i}_k{k_i}_d{d_i}"
            f"_st{hs_flag}_ah{ah_flag}{kernel_suffix(dtype)}"
        ),
        input_names=["value", "gate_sig", "gvn", "conv_w", "state", "hidden"],
        output_names=["out"],
        header=specialize(hdr, dtype),
        source=specialize(src, dtype),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _compiled_ple_prefill_gvn(eps: float):
    """Fused PLE prefill gate+norm: computes ``(sigmoid(gate), norm_conv(sigmoid(gate) * value))``
    without keeping the ``[B, S, hc * H]`` gated product live across the conv tail."""

    def _gvn(value: mx.array, gate: mx.array, norm_conv_weight: mx.array):
        gate_sig = mx.sigmoid(gate)
        gv = value[..., None, :] * gate_sig
        normed = mx.fast.rms_norm(gv, None, eps)
        gvn = mx.flatten(normed, -2, -1) * norm_conv_weight
        return gate_sig, gvn

    return mx.compile(_gvn, shapeless=True)


@lru_cache(maxsize=8)
def _compiled_ple_prefill_tail(kernel_size: int):
    """Fused PLE prefill dilated depthwise conv + SiLU + inline residual ``gate_sig * value``."""

    k_taps = int(kernel_size)

    def _tail(value: mx.array, gate_sig: mx.array, *taps_and_weights: mx.array):
        taps = taps_and_weights[:k_taps]
        ws = taps_and_weights[k_taps:]
        acc = taps[0].astype(mx.float32) * ws[0].astype(mx.float32)
        for k in range(1, k_taps):
            acc = acc + taps[k].astype(mx.float32) * ws[k].astype(mx.float32)
        conv_dtype = mx.result_type(value.dtype, taps[0].dtype, ws[0].dtype)
        conv_silu = nn.silu(acc.astype(conv_dtype))
        gv = mx.flatten(value[..., None, :] * gate_sig, -2, -1)
        return gv + conv_silu

    return mx.compile(_tail, shapeless=True)


class PLELayer(nn.Module):
    """Per-Layer Embedding injection (runs on one linear-attention layer,
    before its hyper-connections). Cache slots: state_idx 2 = conv state,
    state_idx 3 = n-gram context ids."""

    CONV_IDX = 2
    NGRAM_IDX = 3

    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden = args.hidden_size * args.hc_count
        self.ple_embedding = NGramEmbedding(args, ple_index)
        self.conv_kernel_size = args.ple_conv_kernel_size
        self.conv_dilation = args.ngram_size
        self.conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_hidden, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, args.hidden_size, bias=False)
        self.norm_key = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_query = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_conv = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        # Depthwise dilated conv, stored [channels, kernel, 1] (mlx layout).
        self.conv_weight = mx.zeros((hc_hidden, self.conv_kernel_size, 1))

    def _short_conv(
        self, x: mx.array, cache: Optional[ArraysCache], capture: Optional[dict] = None
    ) -> mx.array:
        B, S, C = x.shape
        if cache is not None and cache[self.CONV_IDX] is not None:
            state = cache[self.CONV_IDX]
        else:
            state = mx.zeros((B, self.conv_state_len, C), dtype=x.dtype)
        window = mx.concatenate([state, x], axis=1)
        if capture:
            for edge, ngram_tail in capture.items():
                _record_boundary_capture(
                    cache,
                    edge,
                    "ple",
                    (
                        mx.contiguous(window[:, edge : edge + self.conv_state_len, :]),
                        ngram_tail,
                    ),
                )
        if cache is not None:
            cache[self.CONV_IDX] = mx.contiguous(window[:, -self.conv_state_len :, :])
        out = mx.conv1d(
            window,
            self.conv_weight,
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=C,
        )
        return nn.silu(out[:, -S:, :])

    def forward_two_closure_prefill(
        self,
        hidden: mx.array,
        input_ids: mx.array,
        cache,
        *,
        emb: Optional[mx.array] = None,
        capture: Optional[dict] = None,
        add_to_hidden: bool = False,
    ) -> mx.array:
        """2-closure PLE prefill avoiding intermediate ``[B, S, hc * H]`` DRAM round-trips.

        Closure 1 fuses ``norm_key`` + ``norm_query`` + gate dot + signed-sqrt
        + ``sigmoid`` + ``value * gate_sig`` + ``norm_conv`` into a single Metal
        dispatch (256 threads/TG <= 704). Closure 2 runs the dilated depthwise
        conv directly over ``(state, gvn)`` with zero ``mx.concatenate`` window
        copy, plus inline ``SiLU``, ``value * gate_sig``, and optional residual
        ``+ hidden``. Safe for any odd/even ``S >= 1`` (including ``S < conv_state_len``).
        """

        if emb is None:
            emb = self.ple_embedding(input_ids, cache, self.NGRAM_IDX).astype(hidden.dtype)
        B, S, C = (int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2]))
        dtype = hidden.dtype
        rows_total = B * S
        prev_state = (
            cache[self.CONV_IDX]
            if cache is not None and cache[self.CONV_IDX] is not None
            else None
        )
        can_metal = (
            _is_gpu_metal_context()
            and dtype in (mx.bfloat16, mx.float16)
            and rows_total >= 1
            and rows_total <= 65535
            and self.hc_count <= 65535
            and (C + 255) // 256 <= 65535
            and self.hidden_size <= 4096
            and self.hidden_size % 4 == 0
            and C == self.hc_count * self.hidden_size
            and self.conv_kernel_size >= 1
            and isinstance(self.norm_key, GroupedRMSNorm)
            and isinstance(self.norm_query, GroupedRMSNorm)
            and isinstance(self.norm_conv, GroupedRMSNorm)
            and self.norm_key.weight.dtype == dtype
            and self.norm_query.weight.dtype == dtype
            and self.norm_conv.weight.dtype == dtype
            and self.conv_weight.dtype == dtype
            and (prev_state is None or prev_state.dtype == dtype)
        )
        if can_metal:
            key_raw = self.key_proj(emb)
            value = self.value_proj(emb)
            if key_raw.dtype == dtype and value.dtype == dtype:
                c1 = _ple_prefill_gate_gvn_kernel(
                    self.hidden_size,
                    self.hc_count,
                    float(self.norm_key.eps),
                    float(self.norm_query.eps),
                    float(self.norm_conv.eps),
                    dtype,
                )
                gate_sig_flat, gvn_flat = c1(
                    inputs=[
                        key_raw.reshape(rows_total, C),
                        hidden.reshape(rows_total, C),
                        value.reshape(rows_total, self.hidden_size),
                        self.norm_key.weight,
                        self.norm_query.weight,
                        self.norm_conv.weight,
                        _ple_sqrt_h_operand(self.hidden_size, dtype),
                    ],
                    grid=(self.hc_count * 256, rows_total, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(rows_total, self.hc_count), (rows_total, C)],
                    output_dtypes=[dtype, dtype],
                )
                gvn = gvn_flat.reshape(B, S, C)
                state_len = int(self.conv_state_len)
                if capture and state_len > 0:
                    cap_state = (
                        prev_state
                        if prev_state is not None
                        else mx.zeros((B, state_len, C), dtype=dtype)
                    )
                    for edge, ngram_tail in capture.items():
                        edge_end = edge + state_len
                        if edge >= state_len:
                            cap_slice = gvn[:, edge - state_len : edge_end - state_len, :]
                        elif edge_end <= state_len:
                            cap_slice = cap_state[:, edge:edge_end, :]
                        else:
                            cap_slice = mx.concatenate(
                                [cap_state[:, edge:, :], gvn[:, : edge_end - state_len, :]],
                                axis=1,
                            )
                        _record_boundary_capture(
                            cache,
                            edge,
                            "ple",
                            (mx.contiguous(cap_slice), ngram_tail),
                        )
                elif capture:
                    empty = mx.zeros((B, 0, C), dtype=dtype)
                    for edge, ngram_tail in capture.items():
                        _record_boundary_capture(cache, edge, "ple", (empty, ngram_tail))
                if cache is not None and state_len > 0:
                    if S >= state_len:
                        cache[self.CONV_IDX] = mx.contiguous(gvn[:, -state_len:, :])
                    else:
                        base_state = (
                            prev_state
                            if prev_state is not None
                            else mx.zeros((B, state_len, C), dtype=dtype)
                        )
                        cache[self.CONV_IDX] = mx.concatenate(
                            [base_state[:, S:, :], gvn], axis=1
                        )
                has_state = prev_state is not None and state_len > 0
                dummy = mx.zeros((1,), dtype=dtype)
                c2 = _ple_prefill_conv_tail_kernel(
                    self.hidden_size,
                    self.hc_count,
                    int(self.conv_kernel_size),
                    int(self.conv_dilation),
                    has_state,
                    bool(add_to_hidden),
                    dtype,
                )
                tgs_x = (C + 255) // 256
                (out_flat,) = c2(
                    inputs=[
                        value.reshape(rows_total, self.hidden_size),
                        gate_sig_flat,
                        gvn,
                        self.conv_weight.reshape(C, int(self.conv_kernel_size)),
                        prev_state if has_state else dummy,
                        hidden.reshape(rows_total, C) if add_to_hidden else dummy,
                    ],
                    grid=(tgs_x * 256, rows_total, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(rows_total, C)],
                    output_dtypes=[dtype],
                )
                _PLE_TWO_CLOSURE_STATS["metal_hits"] += 1
                return out_flat.reshape(B, S, C)

        _PLE_TWO_CLOSURE_STATS["compiled_fallback"] += 1
        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc_count, self.hidden_size)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc_count, self.hidden_size)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gate_sig, gvn = _compiled_ple_prefill_gvn(float(self.norm_conv.eps))(
            value, gate, self.norm_conv.weight
        )
        if prev_state is not None:
            state = prev_state
        else:
            state = mx.zeros((B, self.conv_state_len, C), dtype=gvn.dtype)
        window = mx.concatenate([state, gvn], axis=1)
        if capture:
            for edge, ngram_tail in capture.items():
                _record_boundary_capture(
                    cache,
                    edge,
                    "ple",
                    (
                        mx.contiguous(window[:, edge : edge + self.conv_state_len, :]),
                        ngram_tail,
                    ),
                )
        if cache is not None and self.conv_state_len > 0:
            cache[self.CONV_IDX] = mx.contiguous(window[:, -self.conv_state_len :, :])
        K = int(self.conv_kernel_size)
        D = int(self.conv_dilation)
        taps = tuple(window[:, k * D : k * D + S, :] for k in range(K))
        ws = tuple(self.conv_weight[:, k, 0] for k in range(K))
        out = _compiled_ple_prefill_tail(K)(value, gate_sig, *taps, *ws)
        return (hidden + out) if add_to_hidden else out

    def __call__(
        self,
        hidden: mx.array,
        input_ids: mx.array,
        cache,
        *,
        add_to_hidden: bool = False,
    ) -> mx.array:
        capture = None
        capture_at = _boundary_capture_offsets(
            int(input_ids.shape[1]), int(input_ids.shape[0]), cache
        )
        if capture_at:
            # The n-gram context at p is the last context_len ids before p:
            # read it before the embedding call replaces the cache slot.
            embedding = self.ple_embedding
            context_len = int(embedding.context_len)
            ids64 = input_ids.astype(mx.int64)
            if cache[self.NGRAM_IDX] is not None:
                previous = cache[self.NGRAM_IDX]
            else:
                previous = mx.full(
                    (int(ids64.shape[0]), context_len), embedding.eos_id, dtype=mx.int64
                )
            history = mx.concatenate([previous, ids64], axis=1)
            capture = {
                edge: mx.contiguous(history[:, edge : edge + context_len])
                for edge in capture_at
            }
        emb = self.ple_embedding(input_ids, cache, self.NGRAM_IDX)
        emb = emb.astype(hidden.dtype)
        if (
            _ple_fast_decode_enabled()
            and capture is None
            and not self.training
            and _is_gpu_metal_context()
            and hidden.ndim == 3
            and 1 <= int(hidden.shape[0]) <= 64
            and 1 <= int(hidden.shape[1]) <= 16
            and hidden.dtype in (mx.bfloat16, mx.float16)
        ):
            from mtplx.kernels.ple_fast_decode import fused_ple_post_gather

            key_raw = self.key_proj(emb)
            val_raw = self.value_proj(emb)
            conv_state = (
                cache[self.CONV_IDX]
                if cache is not None and cache[self.CONV_IDX] is not None
                else None
            )
            ple_out, new_conv_state = fused_ple_post_gather(
                key_raw,
                val_raw,
                hidden,
                norm_key_weight=self.norm_key.weight,
                norm_query_weight=self.norm_query.weight,
                norm_conv_weight=self.norm_conv.weight,
                conv_weight=self.conv_weight,
                conv_state=conv_state,
                hc_count=self.hc_count,
                hidden_size=self.hidden_size,
                conv_kernel_size=self.conv_kernel_size,
                conv_dilation=self.conv_dilation,
                eps=float(self.norm_key.eps),
            )
            if cache is not None:
                cache[self.CONV_IDX] = new_conv_state
            return (hidden + ple_out) if add_to_hidden else ple_out
        if (
            not self.training
            and current_attention_phase() != "decode_verify"
            and hidden.ndim == 3
            and int(hidden.shape[1]) > 16
            and self.conv_kernel_size >= 1
            and hidden.dtype in (mx.bfloat16, mx.float16)
        ):
            if _ple_two_closure_prefill_enabled():
                return self.forward_two_closure_prefill(
                    hidden,
                    input_ids,
                    cache,
                    emb=emb,
                    capture=capture,
                    add_to_hidden=add_to_hidden,
                )
            _PLE_TWO_CLOSURE_STATS["skips_disabled"] += 1
        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc_count, self.hidden_size)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc_count, self.hidden_size)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        # value * sigmoid(gate) under the verify gate contract: inside the
        # compiled verifier's trace this sigmoid fuses with the multiply, and
        # MLX 0.32.2's fused bfloat16 sigmoid differs from its standalone one
        # at -6.84375 (mtplx/attention_math.py); a verify forward's eager
        # reference must take the same lowering.
        gated = attention_gate(value[..., None, :], gate)
        gated = gated.reshape(*hidden.shape)
        ple_out = gated + self._short_conv(self.norm_conv(gated), cache, capture)
        return (hidden + ple_out) if add_to_hidden else ple_out

    def forward_packed(
        self,
        hidden: mx.array,
        input_ids: mx.array,
        spans: Sequence[tuple[int, int]],
        caches: Sequence[Optional[ArraysCache]],
        *,
        add_to_hidden: bool = False,
    ) -> mx.array:
        """Packed multi-request PLE: 1x shared projections/gating, per-span n-gram & conv."""
        B, T_total, _ = hidden.shape
        if B != 1:
            raise ValueError(f"PLELayer.forward_packed expects B=1 packed sequence, got B={B}")
        ple_emb = self.ple_embedding
        sidecar = getattr(getattr(ple_emb, "ngram_embedding", None), "_sidecar", None)
        emb: Optional[mx.array] = None
        if (
            getattr(ple_emb, "_gpu_ple_table", None) is None
            and sidecar is not None
            and os.environ.get("MTPLX_NGRAM_STAGE", "1") != "0"
        ):
            try:
                import numpy as np

                ids_np = np.asarray(input_ids, dtype=np.int64)
                row_chunks: list[Any] = []
                new_hists: list[Any] = []
                for (s_r, e_r), c_r in zip(spans, caches):
                    ids_r_np = ids_np[:, s_r:e_r]
                    if c_r is not None and c_r[self.NGRAM_IDX] is not None:
                        prev_np = np.asarray(c_r[self.NGRAM_IDX], dtype=np.int64)
                    else:
                        prev_np = np.full(
                            (1, int(ple_emb.context_len)),
                            int(ple_emb.eos_id),
                            dtype=np.int64,
                        )
                    rows_r, new_hist_r = ple_emb._rows_np(ids_r_np, prev_np)
                    row_chunks.append(rows_r.reshape(-1))
                    new_hists.append(new_hist_r)
                flat_all = (
                    row_chunks[0]
                    if len(row_chunks) == 1
                    else np.concatenate(row_chunks, axis=0)
                )
                emb = sidecar.gather_np(flat_all).reshape(1, T_total, -1)
                for c_r, new_hist_r in zip(caches, new_hists):
                    if c_r is not None:
                        c_r[self.NGRAM_IDX] = mx.array(new_hist_r)
            except Exception:
                emb = None
        if emb is None:
            emb_parts = [
                ple_emb(input_ids[:, s_r:e_r], c_r, self.NGRAM_IDX)
                for (s_r, e_r), c_r in zip(spans, caches)
            ]
            emb = emb_parts[0] if len(emb_parts) == 1 else mx.concatenate(emb_parts, axis=1)
        emb = emb.astype(hidden.dtype)

        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(1, T_total, self.hc_count, self.hidden_size)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(1, T_total, self.hc_count, self.hidden_size)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = attention_gate(value[..., None, :], gate).reshape(*hidden.shape)
        normed_gated = self.norm_conv(gated)
        conv_parts = [
            self._short_conv(normed_gated[:, s_r:e_r, :], c_r)
            for (s_r, e_r), c_r in zip(spans, caches)
        ]
        conv_all = conv_parts[0] if len(conv_parts) == 1 else mx.concatenate(conv_parts, axis=1)
        ple_out = gated + conv_all
        return (hidden + ple_out) if add_to_hidden else ple_out


@dataclass(frozen=True)
class PackedPrefillSpan:
    """One request's contiguous ``[start, end)`` slice inside a packed ``(1, T_total)`` prefill."""

    start: int
    end: int
    is_final_chunk: bool = True
    rows_target: int = 0
    #: Row offsets in this slice where the recurrent state is recorded (``boundary_capture_scope``).
    capture_at: tuple[int, ...] = ()


_DEFERRED_COMBINE_CLS_CACHE: "weakref.WeakKeyDictionary[type, bool]" = (
    weakref.WeakKeyDictionary()
)


def _cls_accepts_deferred_combine(cls: type) -> bool:
    cached = _DEFERRED_COMBINE_CLS_CACHE.get(cls)
    if cached is not None:
        return cached
    if cls is DecoderLayer or cls.__call__ is DecoderLayer.__call__:
        result = True
    else:
        try:
            params = inspect.signature(cls.__call__).parameters
        except (TypeError, ValueError):
            result = False
        else:
            result = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            ) or ("pending" in params and "defer_combine" in params)
    try:
        _DEFERRED_COMBINE_CLS_CACHE[cls] = result
    except TypeError:
        pass
    return result


def _layer_supports_deferred_combine(layer: Any) -> bool:
    """Return True when ``layer`` advertises and accepts deferred HC combine kwargs."""

    if layer is None or not bool(getattr(layer, "_supports_deferred_combine", False)):
        return False
    return _cls_accepts_deferred_combine(type(layer))


class DecoderLayer(nn.Module):
    _supports_deferred_combine: bool = True

    def __init__(self, args: TextArgs, layer_idx: int, *, force_attention: bool = False):
        super().__init__()
        if force_attention:
            self.layer_type = "indexed_attention" if _q4d.is_released_qwen4_config({"model_type": args.model_type}) else "full_attention"
        else:
            self.layer_type = args.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = SparseMoeBlock(args) if args.num_experts else DenseMLP(args)
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)
        if not force_attention and (layer_idx + 1) in args.ple_layer_ids:
            self.ple = PLELayer(args, args.ple_layer_ids.index(layer_idx + 1))
        self._hc = args.hc_count

    def __call__(
        self,
        hidden,
        *,
        input_ids,
        ssm_mask,
        cache,
        tap_prev_out=None,
        pending=None,
        defer_combine: bool = False,
    ):
        if "ple" in self:
            if pending is not None:
                hidden = _hyper_residual_write(hidden, *pending)
                pending = None
                _record_deferred_combine_event("flushes_ple")
            if type(self.ple) is PLELayer:
                hidden = self.ple(hidden, input_ids, cache, add_to_hidden=True)
            else:
                hidden = hidden + self.ple(hidden, input_ids, cache)

        mixed, hyper, inject = self.attn_hyper_connection(hidden, pending=pending)
        if tap_prev_out is not None:
            tap_prev_out[0] = mixed
        if self.is_linear:
            block_out = self.linear_attn(mixed, ssm_mask, cache)
        else:
            block_out = self.self_attn(mixed, cache)
        # The attention write rides into the MLP read, which folds it into its
        # norm pass via hc_verify_read / prefill_nax / deferred_combine_hc_norm.
        mixed, hyper, inject = self.mlp_hyper_connection(
            hyper, pending=(block_out, inject)
        )
        served = self._grouped_experts(mixed, hyper, inject, defer_combine, streams=mixed.shape[0])
        if served is not None:
            return served
        block_out = self.mlp(mixed)
        if defer_combine:
            return hyper, (block_out, inject)
        hidden = _hyper_residual_write(hyper, block_out, inject)
        return hidden

    def _grouped_experts(self, mixed, hyper, inject, defer_combine: bool, *, streams: int):
        """The expert block for a group of rows on its own kernels, or None where they do not serve.

        The matrix unit's step rounds differently from the exact one, so only rounds of several streams take
        it. One stream keeps the kernels it had, prompt pieces included.
        """
        from mtplx.kernels import moe_grouped_verify, moe_wide

        rows = int(mixed.size // mixed.shape[-1])
        if in_wide_round():
            from mtplx.kernels import wide_experts

            if not wide_experts.serves(self.mlp, rows):
                return None
            block_out = wide_experts.forward(self.mlp, mixed)
            return (hyper, (block_out, inject)) if defer_combine else _hyper_residual_write(hyper, block_out, inject)
        how = {}
        slots = getattr(getattr(self.mlp, "switch_mlp", None), "stream", None)
        if slots is not None and not slots.serves_round(rows * self.mlp.top_k):
            return None
        if streams > 1 and slots is None and moe_wide.serves(self.mlp, rows, mixed.dtype):
            step = moe_wide.forward
        elif 1 <= rows <= 64 and moe_grouped_verify.serves(self.mlp, rows, mixed.dtype):
            step = moe_grouped_verify.forward
        elif streams > 1 and moe_grouped_verify.serves_in_pieces(self.mlp, rows, mixed.dtype):
            step = moe_grouped_verify.in_pieces  # nobody has checked this size yet, and a group does not wait for it
        else:
            return None
        if step is not moe_wide.forward:
            how["down_mode"] = getattr(self.mlp, "_mtplx_moe_grouped_down_mode", "auto")
            if step is moe_grouped_verify.forward and (live := _LIVE_ROWS.get()) is not None:
                how["live_rows"] = live
        if slots is not None and slots.after is not None:
            # The next layer's router, asked with what its experts would read if nothing more were written.
            ahead = slots.after.mlp_hyper_connection(hyper)[0]
            how["likely_next"] = moe_grouped_verify.likely_picks(slots.after.mlp, ahead)
        if defer_combine:
            return hyper, (step(self.mlp, mixed, **how), inject)
        return step(self.mlp, mixed, hyper, inject, **how)

    def replay_state(self, hidden, *, input_ids, ssm_mask, cache) -> None:
        """The statements of ``__call__`` that write ``cache``, and none after them.

        A commit replays a recurrent layer over the rows it keeps for what
        that leaves in the layer's cache (``commit_verified_window``). The
        layer's output is not read there: the second hyper-connection read,
        the expert block and the residual write were built on the host at
        every commit and never evaluated. The cache gets the same statements
        on the same values, so every slot holds the bits ``__call__`` leaves.
        """

        if "ple" in self:
            hidden = hidden + self.ple(hidden, input_ids, cache)
        mixed, _hyper, _inject = self.attn_hyper_connection(hidden)
        self.linear_attn(mixed, ssm_mask, cache)

    def forward_packed(
        self,
        hidden: mx.array,
        *,
        input_ids: mx.array,
        spans: Sequence[tuple[int, int]],
        caches: Sequence[Any],
        rows_targets: Optional[Sequence[int]] = None,
        pending=None,
        defer_combine: bool = False,
    ):
        """Packed multi-request layer forward: 1x HC/MoE GEMMs, per-span QSA/GDN/PLE."""
        if "ple" in self:
            if pending is not None:
                hidden = _hyper_residual_write(hidden, *pending)
                pending = None
                _record_deferred_combine_event("flushes_ple")
            if type(self.ple) is PLELayer:
                hidden = self.ple.forward_packed(
                    hidden, input_ids, spans, caches, add_to_hidden=True
                )
            else:
                parts = [
                    hidden[:, s_r:e_r, :]
                    + self.ple(hidden[:, s_r:e_r, :], input_ids[:, s_r:e_r], c_r)
                    for (s_r, e_r), c_r in zip(spans, caches)
                ]
                hidden = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

        mixed, hyper, inject = self.attn_hyper_connection(hidden, pending=pending)
        if self.is_linear:
            block_out = self.linear_attn.forward_packed(mixed, spans, caches)
        else:
            block_out = self.self_attn.forward_packed(
                mixed, spans, caches, rows_targets=rows_targets
            )
        mixed, hyper, inject = self.mlp_hyper_connection(
            hyper, pending=(block_out, inject)
        )
        # A packed pass only reads prompts, and each of them keeps the kernels it has when it is read alone.
        served = self._grouped_experts(mixed, hyper, inject, defer_combine, streams=1)
        if served is not None:
            return served
        block_out = self.mlp(mixed)
        if defer_combine:
            return hyper, (block_out, inject)
        return _hyper_residual_write(hyper, block_out, inject)


def _resolve_split_vocab_spec(split_vocab: Optional[Dict[str, Any]], suffix: str):
    """Return ``SplitPrecisionVocabSpec`` for ``suffix`` if enabled in config."""
    if not isinstance(split_vocab, dict) or not split_vocab.get("enabled"):
        return None
    modules = split_vocab.get("modules")
    if not isinstance(modules, dict):
        return None
    entry = None
    for key, val in modules.items():
        if key == suffix or key.endswith(f".{suffix}"):
            entry = val
            break
    if not isinstance(entry, dict):
        return None
    from mtplx.kernels.split_lm_head import SplitPrecisionVocabSpec

    return SplitPrecisionVocabSpec.from_dict(entry)


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        embed_spec = _resolve_split_vocab_spec(args.split_vocab, "embed_tokens")
        if embed_spec is not None:
            from mtplx.kernels.split_lm_head import SplitPrecisionEmbedding

            self.embed_tokens = SplitPrecisionEmbedding(embed_spec)
        else:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.ssm_idx = (
            args.layer_types.index("linear_attention")
            if "linear_attention" in args.layer_types
            else 0
        )
        self._ple_stage_idxs = [
            i for i, l in enumerate(self.layers) if getattr(l, "ple", None) is not None
        ]
        self._ple_stage_idx = self._ple_stage_idxs[0] if self._ple_stage_idxs else None
        self.fa_idx = next(
            (i for i, t in enumerate(args.layer_types) if t != "linear_attention"),
            self.ssm_idx,
        )
        # Dual-alias env for the compiled GDN decode lane (PR #395 by maceip):
        # MTPLX_QWEN4EXP_COMPILE is the family-named alias of
        # MTPLX_COMPILED_GDN. An explicit falsy value on EITHER name is a kill
        # switch that wins over everything.
        gdn_env = os.environ.get("MTPLX_COMPILED_GDN")
        qwen4_env = os.environ.get("MTPLX_QWEN4EXP_COMPILE")
        truthy_env = {"1", "true", "yes", "on"}
        gdn_disabled = gdn_env is not None and gdn_env.strip().lower() not in truthy_env
        qwen4_disabled = (
            qwen4_env is not None and qwen4_env.strip().lower() not in truthy_env
        )
        self._gdn_compile_explicit_off = gdn_disabled or qwen4_disabled
        if self._gdn_compile_explicit_off:
            self._gdn_compiled_env = False
        else:
            self._gdn_compiled_env = (
                gdn_env is not None and gdn_env.strip().lower() in truthy_env
            ) or (qwen4_env is not None and qwen4_env.strip().lower() in truthy_env)
        self._decode_runs = None
        self._decode_run_fns = {}
        self._decode_run_fns_max = 64

    def ple_prefill_spans(
        self,
        total_tokens: int,
        chunk_size: int,
        *,
        start_offset: int = 0,
    ) -> list[tuple[int, int]]:
        """Prefill chunk spans using remainder-first chunk 0 when SSD PLE is active.

        For SSD-streamed n-gram tables (e.g. 128 GB Flash-Next and 36 GB 35B),
        launching the smaller remainder chunk first cuts initial cold SSD seeks
        and overlaps chunk 1's full-width PLE ``pread`` behind chunk 0's GPU work.
        """
        from mtplx.kernels.ple_gpu_resident import (
            ple_remainder_first_enabled,
            remainder_first_prefill_spans,
        )

        use_rem_first = False
        if self._ple_stage_idx is not None and ple_remainder_first_enabled():
            embedding = self.layers[self._ple_stage_idx].ple.ple_embedding
            if (
                getattr(embedding, "_gpu_ple_table", None) is None
                and embedding.ngram_embedding._sidecar is not None
            ):
                use_rem_first = True
        if use_rem_first:
            return remainder_first_prefill_spans(
                total_tokens, chunk_size, start_offset=start_offset
            )
        start = max(0, int(start_offset))
        total = max(start, int(total_tokens))
        width = int(chunk_size)
        if width <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        return [(pos, min(total, pos + width)) for pos in range(start, total, width)]

    def ple_prefill_lookahead(self, token_ids, spans):
        """Request-scoped PLE n-gram lookahead for a chunked prefill.

        Returns a ``PrefillLookahead`` when MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD
        is armed and this model can serve it, otherwise None.  Construction
        time is the only eligibility decision; the flag is read once.

        Arming it on a model whose PLE table never attached, or with staging
        turned off, raises: those are the two ways the lane would quietly
        become the control while wearing the candidate's label.
        """

        from mtplx import ple_prefill_lookahead as lookahead_mod

        if not lookahead_mod.enabled():
            return None
        if self._ple_stage_idx is None:
            lookahead_mod.count("no_ple_stage")
            return None
        embedding = self.layers[self._ple_stage_idx].ple.ple_embedding
        if getattr(embedding, "_gpu_ple_table", None) is not None:
            lookahead_mod.count("gpu_resident")
            return None
        if embedding.ngram_embedding._sidecar is None:
            raise RuntimeError(
                f"{lookahead_mod.ENV_FLAG}=1 needs the SSD-resident n-gram "
                "sidecar, which never attached for this model"
            )
        if os.environ.get("MTPLX_NGRAM_STAGE", "1") == "0":
            raise RuntimeError(
                f"{lookahead_mod.ENV_FLAG}=1 prepares rows for the STAGED "
                "gather, but MTPLX_NGRAM_STAGE=0 routes them in-graph"
            )
        # Build the shared NumPy hash constants on THIS thread so the worker
        # never races the lazy cache in `_np_consts`.
        embedding._np_consts()
        sidecar = embedding.ngram_embedding._sidecar
        vectorized = lookahead_mod.early_enabled()
        lookahead = lookahead_mod.PrefillLookahead(
            token_ids,
            spans,
            prepare=lambda start, end: embedding.prefill_lookahead_prepare(
                lookahead.token_ids, start, end, vectorized=vectorized
            ),
            # Which spans the worker is designed to serve, stated in the
            # sidecar's own terms rather than restated in the lane: one span
            # hashes to `tokens * ngram_heads` rows, and `prepare_rows_np`
            # declines everything at or below `_HOT_PATH_MAX_ROWS` because
            # that is the owner-thread-only hot-row LRU. With the LRU off
            # (`MTPLX_NGRAM_HOT_MB=0`) it declines nothing, so nothing is
            # exempt. Without this the lane read its own by-design declines
            # as non-engagement and 500ed every short prompt.
            rows_per_token=int(embedding.ngram_heads),
            min_servable_rows=(
                int(sidecar._HOT_PATH_MAX_ROWS) if sidecar._hot_cap_rows else 0
            ),
        )
        return lookahead

    def ple_first_gather_early(self, token_ids, span):
        """Start the FIRST prefill chunk's PLE gather now -- request arrival.

        Returns an ``EarlyFirstGather`` when MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY
        is armed and this model can serve it, otherwise None.  The eligibility
        rules are the lookahead's, for the same reasons: an armed flag on a
        model whose sidecar never attached, or with staging routed in-graph,
        would quietly measure the control while wearing the candidate's label.

        ``span`` is the caller's prediction of the prefill's first chunk.  It
        is never trusted: the payload is accepted only after its span's token
        ids compare equal to the ids `stage` was actually called with.
        """

        from mtplx import ple_prefill_lookahead as lookahead_mod

        if not lookahead_mod.early_enabled():
            return None
        if self._ple_stage_idx is None:
            lookahead_mod.count("early_no_ple_stage")
            return None
        embedding = self.layers[self._ple_stage_idx].ple.ple_embedding
        if getattr(embedding, "_gpu_ple_table", None) is not None:
            lookahead_mod.count("early_gpu_resident")
            return None
        sidecar = embedding.ngram_embedding._sidecar
        if sidecar is None:
            raise RuntimeError(
                f"{lookahead_mod.EARLY_ENV_FLAG}=1 needs the SSD-resident "
                "n-gram sidecar, which never attached for this model"
            )
        if os.environ.get("MTPLX_NGRAM_STAGE", "1") == "0":
            raise RuntimeError(
                f"{lookahead_mod.EARLY_ENV_FLAG}=1 prepares rows for the "
                "STAGED gather, but MTPLX_NGRAM_STAGE=0 routes them in-graph"
            )
        start, end = int(span[0]), int(span[1])
        # The sidecar's own servability rule (aa20bf11), restated nowhere: a
        # span at or below the hot-row threshold belongs to the owner-thread
        # LRU, which the worker is forbidden to touch, so starting a worker
        # for it would buy a decline.
        min_rows = int(sidecar._HOT_PATH_MAX_ROWS) if sidecar._hot_cap_rows else 0
        if (end - start) * int(embedding.ngram_heads) <= min_rows:
            lookahead_mod.count("early_span_not_servable")
            return None
        # Build the shared NumPy hash constants on THIS thread so the worker
        # never races the lazy cache in `_np_consts`.
        embedding._np_consts()
        return lookahead_mod.EarlyFirstGather(
            token_ids,
            (start, end),
            prepare=lambda ids, a, b, record: embedding.first_gather_early_prepare(
                ids, a, b, record
            ),
            prefetch_rest=lambda ids, a, record: embedding.first_gather_prefetch_rest(
                ids, a, record
            ),
        )

    # ---- in-forward restore boundaries ------------------------------------
    # The prefill loop finds these two by walking the model chain (the same
    # way it finds the PLE lookahead), so a family without them keeps the
    # tail ladder and nothing here is imported by name.

    def boundary_capture_scope(self, offsets):
        """Record the recurrent state at each row offset of the next forward."""

        return boundary_capture_scope(offsets)

    def take_boundary_captures(self, cache):
        """What the last forward recorded, keyed by row offset."""

        return take_boundary_captures(cache)

    def __call__(self, inputs, cache=None, input_embeddings=None, taps=None):
        return run_to_end(self.forward_steps(inputs, cache, input_embeddings, taps))

    def forward_steps(self, inputs, cache=None, input_embeddings=None, taps=None):
        """The forward as a generator. It yields only where ``LayerSlices`` pauses a prompt read."""

        if qwen4_opdiet_enabled("rope"):
            with _rope_table_scope():
                return (yield from self._forward(inputs, cache, input_embeddings, taps))
        return (yield from self._forward(inputs, cache, input_embeddings, taps))

    def _prompt_slices(self, rows: int) -> LayerSlices | None:
        """The pauses asked of this forward, or None: only prompt reads pause."""

        slices = current_slices()
        if slices is None or current_attention_phase() != "prefill" or in_compiled_step_body():
            return None
        slices.begin(rows, self.prompt_layers)
        return slices

    @property
    def prompt_layers(self) -> tuple[float, ...]:
        """What each layer of a prompt chunk probably costs: an attention layer about two recurrent ones."""

        return tuple(1.0 if layer.is_linear else 2.0 for layer in self.layers)

    def _maybe_extend_hc_batched_verify(self, dtype: Any, total_rows: int) -> None:
        if (
            total_rows < 2
            or total_rows > hc_verify_read.EAGER_MAX_ROWS
            or not hc_verify_read.switched_on()
            or hc_verify_read._PROBING[0]
        ):
            return
        state = hc_verify_read._STATE
        if not state.get("installed") or state.get("dtype") != dtype:
            return
        if not self.layers:
            return
        geom = (self.args.hc_count, self.args.hidden_size, self.args.hc_lowrank)
        if state.get("geometry") != geom:
            return
        if total_rows in hc_verify_read.context_rows(hc_verify_read.EAGER_VERIFY):
            return
        attempted = self.__dict__.get("_hc_batched_verify_attempted")
        if attempted is None:
            attempted = set()
            object.__setattr__(self, "_hc_batched_verify_attempted", attempted)
        key = (id(state.get("sigmoid")), dtype, total_rows)
        if key in attempted:
            return
        attempted.add(key)
        try:
            hc_verify_read.extend(self, (total_rows,), hc_verify_read.EAGER_VERIFY)
        except Exception:
            pass

    def _forward(self, inputs, cache=None, input_embeddings=None, taps=None):
        """``taps`` maps layer indices to slots this forward fills with those
        layers' widened outputs (a block drafter reads them); a forward asked
        for taps runs the layer loop, since the compiled decode runs keep no
        per-layer outputs."""

        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        if (
            h.ndim == 3
            and int(h.shape[0]) > 1
            and current_attention_phase() != "prefill"
            and not in_compiled_step_body()
        ):
            self._maybe_extend_hc_batched_verify(
                h.dtype, int(h.shape[0]) * int(h.shape[1])
            )
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        pending_ple_handles: dict[int, Any] = {}
        if self._ple_stage_idxs and _COMPILED_VERIFY_PLE.get() is None:
            from mtplx.compile_state import compile_trace_active
            from mtplx.kernels.ple_gpu_resident import ple_layer0_overlap_enabled

            can_overlap = (
                ple_layer0_overlap_enabled()
                and not in_compiled_step_body()
                and not compile_trace_active()
            )
            for ple_idx in self._ple_stage_idxs:
                ple = self.layers[ple_idx].ple
                handle = (
                    ple.ple_embedding.start_stage_overlap(
                        inputs, cache[ple_idx], ple.NGRAM_IDX, ple_idx=ple_idx
                    )
                    if can_overlap and ple_idx > 0
                    else None
                )
                if handle is not None:
                    pending_ple_handles[ple_idx] = handle
                else:
                    ple.ple_embedding.stage(inputs, cache[ple_idx], ple.NGRAM_IDX)
        h = mx.tile(h, (1, 1, self.args.hc_count))
        try:
            if (
                # S<=4 covers AR decode (S=1) and MTP verify widths (S=2..4,
                # depth ceiling 3) across solo (B=1) and concurrent cohorts
                # (B=2..24): each (run, capture, B) compiles once and replays in
                # C++, removing ~15-20ms/step of Python graph-build overhead on
                # concurrent decode rounds while GDN state shapes stay S-invariant.
                # Prefill and masked/padded forwards stay eager.
                1 <= h.shape[1] <= 4
                and 1 <= h.shape[0] <= 64
                and taps is None
                and ssm_mask is None
                and _DEFERRED_GDN_PREV_KEEP.get() is None
                and not self._gdn_compile_explicit_off
                and self._gdn_compiled_env
                and cache[self.ssm_idx] is not None
            ):
                h = self._decode_layers_compiled(
                    h, inputs, cache, pending_ple_handles=pending_ple_handles
                )
            else:
                capture = _VERIFY_CAPTURE.get()
                prefill_kv_offset = _cache_kv_offset_int(cache)
                midloop = _prefill_midloop_eval_layers(
                    int(h.shape[1]), kv_offset=prefill_kv_offset
                )
                midloop_sync = bool(
                    midloop and _prefill_midloop_sync_required(kv_offset=prefill_kv_offset)
                )
                last = len(self.layers) - 1
                total_rows = int(h.shape[0]) * int(h.shape[1])
                early = _early_hand_over(total_rows)
                slices = self._prompt_slices(total_rows)
                defer_active = (
                    _deferred_combine_enabled()
                    and _is_gpu_metal_context()
                    and h.dtype in (mx.bfloat16, mx.float16)
                    and 1 <= total_rows <= 8192
                )
                pending = None
                start = handed = 0  # the first layer of this stretch, and the first one the GPU has not been given
                for index, (layer, c) in enumerate(zip(self.layers, cache)):
                    handle = pending_ple_handles.pop(index, None)
                    if handle is not None:
                        layer.ple.ple_embedding.finish_stage_overlap(handle)
                    layer_has_ple = getattr(layer, "ple", None) is not None
                    if pending is not None and (layer_has_ple or not _layer_supports_deferred_combine(layer)):
                        h = _hyper_residual_write(h, *pending)
                        pending = None
                        _record_deferred_combine_event(
                            "flushes_ple" if layer_has_ple else "flushes_boundary"
                        )
                    if capture and c is not None and layer_has_ple:
                        c._mtplx_verify_ple = (h, inputs)
                    # When the caller requests pre-reduced taps (``taps["_reduced"]``)
                    # and this layer has no PLE pre-add, capture the already-computed
                    # ``attn_hyper_connection(h)[0]`` directly (bit-identical to
                    # ``reduce_widened_tap``, saving 1 full HC read per tap layer).
                    want_reduced = bool(taps is not None and taps.get("_reduced"))
                    reuse_prev_tap = (
                        want_reduced
                        and index > 0
                        and (index - 1) in taps
                        and not layer_has_ple
                    )
                    next_layer = self.layers[index + 1] if index < last else None
                    next_has_ple = (
                        next_layer is not None
                        and getattr(next_layer, "ple", None) is not None
                    )
                    capture_needed = taps is not None and index in taps
                    pause = slices is not None and slices.ends_at(index)
                    midloop_flush = pause or bool(
                        midloop and index < last and (index + 1) % midloop == 0
                    )
                    layer_is_base = _layer_supports_deferred_combine(layer)
                    can_defer = (
                        defer_active
                        and layer_is_base
                        and index < last
                        and _layer_supports_deferred_combine(next_layer)
                        and not next_has_ple
                        and not capture_needed
                        and not midloop_flush
                        and (index + 1) not in pending_ple_handles
                    )
                    if defer_active and layer_is_base and not can_defer and index < last:
                        if next_has_ple:
                            _record_deferred_combine_event("flushes_ple")
                        elif capture_needed:
                            _record_deferred_combine_event("flushes_tap")
                        else:
                            _record_deferred_combine_event("flushes_boundary")
                    if reuse_prev_tap:
                        tap_slot: list[Any] = [None]
                        if layer_is_base:
                            out_l = layer(
                                h,
                                input_ids=inputs,
                                ssm_mask=ssm_mask,
                                cache=c,
                                tap_prev_out=tap_slot,
                                pending=pending,
                                defer_combine=can_defer,
                            )
                            if can_defer:
                                h, pending = out_l
                            else:
                                h, pending = out_l, None
                        else:
                            h = layer(
                                h,
                                input_ids=inputs,
                                ssm_mask=ssm_mask,
                                cache=c,
                                tap_prev_out=tap_slot,
                            )
                            pending = None
                        if tap_slot[0] is not None:
                            taps[index - 1] = tap_slot[0]
                    elif layer_is_base:
                        out_l = layer(
                            h,
                            input_ids=inputs,
                            ssm_mask=ssm_mask,
                            cache=c,
                            pending=pending,
                            defer_combine=can_defer,
                        )
                        if can_defer:
                            h, pending = out_l
                        else:
                            h, pending = out_l, None
                    else:
                        h = layer(h, input_ids=inputs, ssm_mask=ssm_mask, cache=c)
                        pending = None
                    if (index + 1) in pending_ple_handles:
                        # Kick Layer 0's work onto Metal now so GPU computes while
                        # the host finishes joining Layer 1's SSD PLE pread.
                        mx.async_eval(h)
                    if taps is not None and index in taps:
                        next_can_reuse = (
                            want_reduced
                            and index < last
                            and getattr(self.layers[index + 1], "ple", None) is None
                        )
                        if not next_can_reuse:
                            taps[index] = h
                    if pause:
                        mx.eval(h, *_midloop_state_arrays(cache[slices.first : index + 1]))
                        yield from slices.pause()
                        start = handed = index + 1
                    elif midloop_flush:
                        flush_fn = mx.eval if midloop_sync else mx.async_eval
                        flush_fn(
                            h, *_midloop_state_arrays(cache[index + 1 - midloop : index + 1])
                        )
                        handed = index + 1
                    elif early and index < last and (index - start) % early == 0:
                        mx.async_eval(h, *(pending or ()), *_midloop_state_arrays(cache[handed : index + 1]))
                        handed = index + 1
                if pending is not None:
                    h = _hyper_residual_write(h, *pending)
                    pending = None
                    _record_deferred_combine_event("flushes_final")
                elif defer_active and self.layers:
                    _record_deferred_combine_event("flushes_final")
        finally:
            for leftover in pending_ple_handles.values():
                leftover.cancel()
            pending_ple_handles.clear()
        # The MTP head consumes the pre-mixer widened stream; keep the last
        # one reachable (lazy ref, freed on the next step).
        self._last_widened = h
        mixed_final = self.hyper_connection_mixer(h)
        if taps is not None and taps.get("_reduced") and (len(self.layers) - 1) in taps:
            taps[len(self.layers) - 1] = mixed_final
        return mixed_final

    def forward_packed_prefill(
        self,
        token_ids_1d: mx.array,
        spans: Sequence[tuple[int, int] | PackedPrefillSpan],
        caches: Sequence[Sequence[Any]],
    ) -> mx.array:
        """Concatenated multi-request prefill returning pre-mixer widened stream ``[1, T_total, hc*H]``.

        A generator, like ``forward_steps``.
        """
        token = _PACKED_CAPTURE.set(tuple(getattr(span, "capture_at", ()) for span in spans))
        try:
            with _rope_table_scope() if qwen4_opdiet_enabled("rope") else contextlib.nullcontext():
                return (yield from self._forward_packed_prefill(token_ids_1d, spans, caches))
        finally:
            _PACKED_CAPTURE.reset(token)

    def _forward_packed_prefill(
        self,
        token_ids_1d: mx.array,
        spans: Sequence[tuple[int, int] | PackedPrefillSpan],
        caches: Sequence[Sequence[Any]],
    ) -> mx.array:
        inputs = token_ids_1d.reshape(1, -1)
        t_total = int(inputs.shape[1])
        span_pairs: list[tuple[int, int]] = []
        rows_targets_list: list[int] = []
        cursor = 0
        for sp in spans:
            if isinstance(sp, PackedPrefillSpan):
                s_r, e_r = int(sp.start), int(sp.end)
                rows_targets_list.append(max(0, int(sp.rows_target)))
            else:
                s_r, e_r = int(sp[0]), int(sp[1])
                rows_targets_list.append(0)
            if s_r != cursor or e_r <= s_r or e_r > t_total:
                raise ValueError(
                    f"Packed prefill spans must be contiguous non-empty covering [0, {t_total}), got {(s_r, e_r)} at cursor {cursor}"
                )
            span_pairs.append((s_r, e_r))
            cursor = e_r
        rows_targets = rows_targets_list if any(t > 0 for t in rows_targets_list) else None
        if cursor != t_total or not span_pairs:
            raise ValueError(f"Packed prefill spans cover {cursor} tokens, expected {t_total}")
        if len(caches) != len(span_pairs):
            raise ValueError(f"Expected {len(span_pairs)} per-request caches, got {len(caches)}")
        n_layers = len(self.layers)
        for idx_c, c_list in enumerate(caches):
            if len(c_list) != n_layers:
                raise ValueError(f"Cache {idx_c} has {len(c_list)} layers, expected {n_layers}")

        h = mx.tile(self.embed_tokens(inputs), (1, 1, self.args.hc_count))
        max_kv_offset = max((_cache_kv_offset_int(c) for c in caches), default=0)
        midloop = _prefill_midloop_eval_layers(t_total, kv_offset=max_kv_offset)
        midloop_sync = bool(
            midloop and _prefill_midloop_sync_required(kv_offset=max_kv_offset)
        )
        last = n_layers - 1
        early = _early_hand_over(t_total)
        slices = self._prompt_slices(t_total)
        defer_active = (
            _deferred_combine_enabled()
            and _is_gpu_metal_context()
            and h.dtype in (mx.bfloat16, mx.float16)
            and 1 <= t_total <= 8192
        )
        pending = None
        start = handed = 0  # as in the forward of one chat
        for index, layer in enumerate(self.layers):
            layer_caches = [c[index] for c in caches]
            layer_has_ple = getattr(layer, "ple", None) is not None
            if pending is not None and (layer_has_ple or not _layer_supports_deferred_combine(layer)):
                h = _hyper_residual_write(h, *pending)
                pending = None
                _record_deferred_combine_event(
                    "flushes_ple" if layer_has_ple else "flushes_boundary"
                )
            next_layer = self.layers[index + 1] if index < last else None
            next_has_ple = (
                next_layer is not None and getattr(next_layer, "ple", None) is not None
            )
            pause = slices is not None and slices.ends_at(index)
            midloop_flush = pause or bool(
                midloop and index < last and (index + 1) % midloop == 0
            )
            layer_is_base = _layer_supports_deferred_combine(layer)
            can_defer = (
                defer_active
                and layer_is_base
                and index < last
                and _layer_supports_deferred_combine(next_layer)
                and not next_has_ple
                and not midloop_flush
            )
            out_l = layer.forward_packed(
                h,
                input_ids=inputs,
                spans=span_pairs,
                caches=layer_caches,
                rows_targets=rows_targets,
                pending=pending,
                defer_combine=can_defer,
            )
            if can_defer:
                h, pending = out_l
            else:
                h, pending = out_l, None
            hand_over = early and index < last and (index - start) % early == 0 and not midloop_flush
            if midloop_flush or hand_over:
                first = handed if hand_over else slices.first if pause else index + 1 - midloop
                handed = index + 1
                state_arrs: list[Any] = []
                for c in caches:
                    state_arrs.extend(_midloop_state_arrays(c[first : index + 1]))
                if hand_over:
                    mx.async_eval(h, *(pending or ()), *state_arrs)
                elif pause:
                    mx.eval(h, *state_arrs)
                    yield from slices.pause()
                    start = index + 1
                else:
                    (mx.eval if midloop_sync else mx.async_eval)(h, *state_arrs)
        if pending is not None:
            h = _hyper_residual_write(h, *pending)
            pending = None
            _record_deferred_combine_event("flushes_final")
        elif defer_active and self.layers:
            _record_deferred_combine_event("flushes_final")
        self._last_widened = h
        return h

    # ---- compiled GDN decode runs ----------------------------------------
    # The qL=1 decode step is CPU-dispatch-bound: ~20.8ms of Python graph
    # construction per token against <=14ms of GPU work (measured 2026-08-27,
    # ar-lane census: build=20.79ms wait=0.00ms). GDN layers have FIXED state
    # shapes at decode (conv tape + SSM state), so contiguous non-PLE GDN
    # runs compile once and replay in C++. QSA layers grow their caches every
    # step (KV slab + raw-key concat) and the PLE layer consumes token ids —
    # both stay eager until the slab/graphbank arc.

    def _build_decode_runs(self):
        runs = []
        cur = []
        for i, layer in enumerate(self.layers):
            if layer.is_linear and "ple" not in layer:
                cur.append(i)
            else:
                if cur:
                    runs.append(("run", tuple(cur)))
                    cur = []
                runs.append(("eager", i))
        if cur:
            runs.append(("run", tuple(cur)))
        return runs

    def _compiled_run_fn(
        self,
        idxs,
        capture: bool = False,
        *,
        defer_active: bool = False,
        has_pending_in: bool = False,
        defer_out: bool = False,
    ):
        layers = [self.layers[i] for i in idxs]
        last_li = len(layers) - 1

        def step(h, *args):
            if has_pending_in:
                pending = (args[0], args[1])
                flat = args[2:]
            else:
                pending = None
                flat = args
            out_states = []
            rows = []
            k = 0
            for li, layer in enumerate(layers):
                c = ArraysCache(size=2)
                c[0], c[1] = flat[k], flat[k + 1]
                k += 2
                layer_is_base = _layer_supports_deferred_combine(layer)
                can_defer = (
                    defer_active
                    and layer_is_base
                    and (
                        (li < last_li and _layer_supports_deferred_combine(layers[li + 1]))
                        or (li == last_li and defer_out)
                    )
                )
                # A traced body: the decode-width lanes read the compiled
                # lowering's tables here (mtplx.kernels.launch_cuts) and
                # row-stable greedy verify must defer mx.eval proofs outside trace.
                with _launch_cuts_traced_body(), compiled_step_body():
                    if layer_is_base:
                        out_l = layer(
                            h,
                            input_ids=None,
                            ssm_mask=None,
                            cache=c,
                            pending=pending,
                            defer_combine=can_defer,
                        )
                        if can_defer:
                            h, pending = out_l
                        else:
                            h, pending = out_l, None
                    else:
                        if pending is not None:
                            h = _hyper_residual_write(h, *pending)
                            pending = None
                        h = layer(h, input_ids=None, ssm_mask=None, cache=c)
                out_states.extend((c[0], c[1]))
                if capture:
                    # __call__ ran under the capture scope during THIS trace,
                    # so the temp cache carries the tracer rows -- surface
                    # them as compiled outputs.
                    rows.extend(c._mtplx_verify_rows)
            if defer_out and pending is not None:
                return (h, pending[0], pending[1], *out_states, *rows)
            if pending is not None:
                h = _hyper_residual_write(h, *pending)
            return (h, *out_states, *rows)

        return mx.compile(step)

    def _get_run_fn(
        self,
        idxs,
        capture: bool,
        batch_size: int = 1,
        *,
        defer_active: bool = False,
        has_pending_in: bool = False,
        defer_out: bool = False,
    ):
        key = (
            idxs,
            bool(capture),
            int(batch_size),
            bool(defer_active),
            bool(has_pending_in),
            bool(defer_out),
            # The first trace bakes its kernels in, and temperature 0 has kernels of its own.
            exact_verify_required(),
            row_stable_verify_required(),
        )
        fn = self._decode_run_fns.pop(key, None)
        if fn is not None:
            self._decode_run_fns[key] = fn
            return fn
        fn = self._compiled_run_fn(
            idxs,
            capture=capture,
            defer_active=defer_active,
            has_pending_in=has_pending_in,
            defer_out=defer_out,
        )
        cap = int(getattr(self, "_decode_run_fns_max", 64) or 64)
        if len(self._decode_run_fns) >= cap:
            try:
                self._decode_run_fns.pop(next(iter(self._decode_run_fns)))
            except StopIteration:
                pass
        self._decode_run_fns[key] = fn
        return fn

    def _r05_build_segments(self):
        segs = []
        head = None
        cur = []

        def flush(tail):
            nonlocal head, cur
            if head is not None or cur or tail is not None:
                segs.append(("run", (head, tuple(cur), tail)))
            head = None
            cur = []

        for i, layer in enumerate(self.layers):
            # Each layer with a PLE step (linear or attention) runs eager, so
            # no layer drops its PLE step. Same check as the upstream loop.
            if getattr(layer, "ple", None) is not None:
                flush(None)
                segs.append(("eager", i))
            elif layer.is_linear:
                cur.append(i)
            else:
                flush(i)
                segs.append(("attn", i))
                head = i
        flush(None)
        return segs

    def _r05_run_body(self, head, idxs, tail, capture, lead, flat):
        """One run. lead = (h,) or (hyper, block_out, inject). Returns
        (lead_out, states, rows). lead_out = (h,) or (h, mixed, inject)."""
        with _launch_cuts_traced_body(), compiled_step_body():
            if head is not None:
                hyper, block_out, inject = lead
                layer = self.layers[head]
                mixed, hyper, inject = layer.mlp_hyper_connection(
                    hyper, pending=(block_out, inject)
                )
                h = _hyper_residual_write(hyper, layer.mlp(mixed), inject)
            else:
                (h,) = lead
            out_states = []
            rows = []
            k = 0
            for i in idxs:
                c = ArraysCache(size=2)
                c[0], c[1] = flat[k], flat[k + 1]
                k += 2
                h = self.layers[i](h, input_ids=None, ssm_mask=None, cache=c)
                out_states.extend((c[0], c[1]))
                if capture:
                    rows.extend(c._mtplx_verify_rows)
            if tail is not None:
                mixed, hyper, inject = self.layers[tail].attn_hyper_connection(h)
                return (hyper, mixed, inject), out_states, rows
            return (h,), out_states, rows

    def _r05_run_fn(self, head, idxs, tail, capture):
        key = ("r05", head, idxs, tail, bool(capture), current_attention_phase())
        fn = self._decode_run_fns.get(key)
        if fn is None:
            n_lead = 3 if head is not None else 1

            def step(*args):
                lead_out, states, rows = self._r05_run_body(
                    head, idxs, tail, capture, args[:n_lead], args[n_lead:]
                )
                return (*lead_out, *states, *rows)

            fn = mx.compile(step)
            self._decode_run_fns[key] = fn
        return fn

    def _r05_decode_layers(self, h, inputs, cache, *, pending_ple_handles=None):
        segs = getattr(self, "_r05_segments", None)
        if segs is None:
            segs = self._r05_segments = self._r05_build_segments()
        capture = _VERIFY_CAPTURE.get()
        lead = (h,)
        pend = None
        for kind, payload in segs:
            if kind == "eager":
                i = payload
                layer = self.layers[i]
                if pending_ple_handles:
                    handle = pending_ple_handles.pop(i, None)
                    if handle is not None:
                        layer.ple.ple_embedding.finish_stage_overlap(handle)
                if capture and getattr(layer, "ple", None) is not None:
                    cache[i]._mtplx_verify_ple = (lead[0], inputs)
                lead = (
                    layer(
                        lead[0], input_ids=inputs, ssm_mask=None, cache=cache[i]
                    ),
                )
                continue
            if kind == "attn":
                i = payload
                hyper, mixed, inject = pend
                block_out = self.layers[i].self_attn(mixed, cache[i])
                lead = (hyper, block_out, inject)
                pend = None
                continue
            head, idxs, tail = payload
            flat = []
            usable = True
            for i in idxs:
                s0, s1 = cache[i][0], cache[i][1]
                if s0 is None or s1 is None:
                    usable = False
                    break
                flat.extend((s0, s1))
            if not usable or (head is None and not idxs):
                if head is not None:
                    hyper, block_out, inject = lead
                    layer = self.layers[head]
                    mixed, hyper, inject = layer.mlp_hyper_connection(
                        hyper, pending=(block_out, inject)
                    )
                    hh = _hyper_residual_write(hyper, layer.mlp(mixed), inject)
                else:
                    (hh,) = lead
                for i in idxs:
                    hh = self.layers[i](
                        hh, input_ids=inputs, ssm_mask=None, cache=cache[i]
                    )
                if tail is not None:
                    mixed, hyper, inject = self.layers[tail].attn_hyper_connection(hh)
                    pend = (hyper, mixed, inject)
                else:
                    lead = (hh,)
                last = idxs[-1] if idxs else head
                if (
                    tail is None
                    and last is not None
                    and pending_ple_handles
                    and (last + 1) in pending_ple_handles
                ):
                    mx.async_eval(lead[0])
                continue
            out = self._r05_run_fn(head, idxs, tail, capture)(*lead, *flat)
            if tail is not None:
                pend = (out[0], out[1], out[2])
                k = 3
            else:
                lead = (out[0],)
                k = 1
            for i in idxs:
                cache[i][0] = out[k]
                cache[i][1] = out[k + 1]
                k += 2
            if capture:
                for i in idxs:
                    cache[i]._mtplx_verify_rows = tuple(out[k : k + 6])
                    k += 6
            last = idxs[-1] if idxs else head
            if (
                tail is None
                and pending_ple_handles
                and (last + 1) in pending_ple_handles
            ):
                mx.async_eval(lead[0])
        if pending_ple_handles:
            for i, handle in list(pending_ple_handles.items()):
                pending_ple_handles.pop(i, None)
                if handle is not None:
                    self.layers[i].ple.ple_embedding.finish_stage_overlap(handle)
            mx.async_eval(lead[0])
        return lead[0]

    def _decode_layers_compiled(self, h, inputs, cache, *, pending_ple_handles=None):
        if (
            _r05_attn_split_enabled()
            and h.shape[0] == 1
            and h.shape[1] == 1
            and not _VERIFY_CAPTURE.get()
            and not _QSA_HISTORY_ONLY.get()
        ):
            return self._r05_decode_layers(
                h, inputs, cache, pending_ple_handles=pending_ple_handles
            )
        if self._decode_runs is None:
            self._decode_runs = self._build_decode_runs()
        capture = _VERIFY_CAPTURE.get()
        batch_size = int(h.shape[0])
        last_layer_idx = len(self.layers) - 1
        defer_active = (
            _deferred_combine_enabled()
            and _is_gpu_metal_context()
            and h.dtype in (mx.bfloat16, mx.float16)
        )

        def _next_accepts_pending(layer_idx: int) -> bool:
            if not defer_active or layer_idx >= last_layer_idx:
                return False
            if pending_ple_handles and (layer_idx + 1) in pending_ple_handles:
                return False
            nxt = self.layers[layer_idx + 1]
            return _layer_supports_deferred_combine(nxt) and getattr(nxt, "ple", None) is None

        pending = None
        for kind, payload in self._decode_runs:
            if kind == "eager":
                i = payload
                layer = self.layers[i]
                if pending_ple_handles:
                    handle = pending_ple_handles.pop(i, None)
                    if handle is not None:
                        layer.ple.ple_embedding.finish_stage_overlap(handle)
                layer_has_ple = getattr(layer, "ple", None) is not None
                if pending is not None and (layer_has_ple or not _layer_supports_deferred_combine(layer)):
                    h = _hyper_residual_write(h, *pending)
                    pending = None
                    _record_deferred_combine_event(
                        "flushes_ple" if layer_has_ple else "flushes_boundary"
                    )
                if capture and layer_has_ple:
                    cache[i]._mtplx_verify_ple = (h, inputs)
                if _layer_supports_deferred_combine(layer):
                    can_defer = _next_accepts_pending(i)
                    out_l = layer(
                        h,
                        input_ids=inputs,
                        ssm_mask=None,
                        cache=cache[i],
                        pending=pending,
                        defer_combine=can_defer,
                    )
                    if can_defer:
                        h, pending = out_l
                    else:
                        h, pending = out_l, None
                else:
                    h = layer(h, input_ids=inputs, ssm_mask=None, cache=cache[i])
                    pending = None
                if pending_ple_handles and (i + 1) in pending_ple_handles:
                    mx.async_eval(h)
                continue
            idxs = payload
            flat = []
            usable = True
            for i in idxs:
                s0, s1 = cache[i][0], cache[i][1]
                if s0 is None or s1 is None:
                    usable = False
                    break
                flat.extend((s0, s1))
            if not usable:
                for i in idxs:
                    layer = self.layers[i]
                    if _layer_supports_deferred_combine(layer):
                        can_defer = _next_accepts_pending(i)
                        out_l = layer(
                            h,
                            input_ids=inputs,
                            ssm_mask=None,
                            cache=cache[i],
                            pending=pending,
                            defer_combine=can_defer,
                        )
                        if can_defer:
                            h, pending = out_l
                        else:
                            h, pending = out_l, None
                    else:
                        if pending is not None:
                            h = _hyper_residual_write(h, *pending)
                            pending = None
                            _record_deferred_combine_event("flushes_boundary")
                        h = layer(h, input_ids=inputs, ssm_mask=None, cache=cache[i])
                        pending = None
                if pending_ple_handles and (idxs[-1] + 1) in pending_ple_handles:
                    mx.async_eval(h)
                continue
            first_is_base = _layer_supports_deferred_combine(self.layers[idxs[0]])
            if pending is not None and not first_is_base:
                h = _hyper_residual_write(h, *pending)
                pending = None
                _record_deferred_combine_event("flushes_boundary")
            has_pending_in = pending is not None
            defer_out = (
                _layer_supports_deferred_combine(self.layers[idxs[-1]])
                and _next_accepts_pending(idxs[-1])
            )
            fn = self._get_run_fn(
                idxs,
                capture,
                batch_size,
                defer_active=defer_active,
                has_pending_in=has_pending_in,
                defer_out=defer_out,
            )
            call_args = (pending[0], pending[1], *flat) if has_pending_in else tuple(flat)
            out = fn(h, *call_args)
            h = out[0]
            if defer_out:
                pending = (out[1], out[2])
                k = 3
            else:
                pending = None
                k = 1
            for i in idxs:
                cache[i][0] = out[k]
                cache[i][1] = out[k + 1]
                k += 2
            if capture:
                for i in idxs:
                    cache[i]._mtplx_verify_rows = tuple(out[k : k + 6])
                    k += 6
            if pending_ple_handles and (idxs[-1] + 1) in pending_ple_handles:
                mx.async_eval(h)
        if pending is not None:
            h = _hyper_residual_write(h, *pending)
            pending = None
            _record_deferred_combine_event("flushes_final")
        return h

    def clear_verify_capture(self, cache) -> None:
        _expert_count_harvest(cache)
        for entry in cache:
            if entry is None:
                continue
            for attr in ("_mtplx_verify_rows", "_mtplx_verify_ple"):
                if getattr(entry, attr, None) is not None:
                    setattr(entry, attr, None)

    def clear_host_caches(self) -> dict[str, int]:
        """Release host-side decode graphs, staged PLE handles, and sidecar hot rows (#546)."""
        decode_fns = getattr(self, "_decode_run_fns", None)
        cleared_decode_fns = len(decode_fns) if isinstance(decode_fns, dict) else 0
        if isinstance(decode_fns, dict):
            decode_fns.clear()
        self._last_widened = None
        cleared_staged = 0
        cleared_hot_rows = 0
        seen_sidecars: set[int] = set()
        for layer in getattr(self, "layers", ()):
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            ple_emb = getattr(ple, "ple_embedding", None)
            if ple_emb is None:
                continue
            if getattr(ple_emb, "_staged", None) is not None:
                ple_emb._staged = None
                cleared_staged += 1
            ngram_emb = getattr(ple_emb, "ngram_embedding", None)
            sidecar = getattr(ngram_emb, "_sidecar", None) if ngram_emb is not None else None
            if sidecar is not None and id(sidecar) not in seen_sidecars:
                seen_sidecars.add(id(sidecar))
                clear_hot = getattr(sidecar, "clear_hot_cache", None)
                if callable(clear_hot):
                    cleared_hot_rows += int(clear_hot() or 0)
        return {
            "decode_run_fns": cleared_decode_fns,
            "staged_ple": cleared_staged,
            "ple_hot_rows": cleared_hot_rows,
        }

    def _refuse_commit(self, layer_index: int, reason: str) -> bool:
        """A refused capture-commit silently falls back to the rollback +
        trunk re-forward. Silence hid a whole battery of fallbacks on
        2026-08-27 — print the first few reasons per process."""
        count = getattr(self, "_commit_refusals", 0)
        self._commit_refusals = count + 1
        if count < 3:
            print(
                f"[qwen4_exp] capture-commit refused (layer {layer_index}: "
                f"{reason}) — falling back to re-forward",
                flush=True,
            )
        return False

    def commit_verified_window(
        self,
        cache,
        snapshot_states,
        *,
        keep_tokens: int,
        verified_tokens: int,
        committed_tokens: int | None = None,
        defer_gdn: bool = False,
    ) -> bool:
        """Repair-free commit of a speculative verify window.

        Trimmable entries (QSA attention) trim their uncommitted tail; each
        pure-GDN layer replays ONLY its gated-delta recurrence over the kept
        rows from the pre-verify snapshot state; the single PLE-carrying
        layer replays its full (cheap, <=window-rows) layer forward from its
        snapshot slots. Validates every entry before mutating any so
        a refusal leaves the cache intact for the rollback+re-forward
        fallback. Returns True when the commit landed.

        The pure-GDN replays go through the native executor's commit site
        (``mtplx/engine/commit_qwen4.py``): once their program is live they
        are computed here, in one command buffer, and nothing of them is left
        for the next round to evaluate. Until then, and wherever the executor
        does not serve, they are the lazy graph they always were; the PLE
        layer's replay always is. ``committed_tokens`` is the length of the
        answer so far, for that site's quiet start.
        """
        from mlx_lm.models.gated_delta import compute_g, gated_delta_update

        from mtplx.kernels import gdn_commit

        _expert_count_harvest(cache)
        keep_tokens = int(keep_tokens)
        verified_tokens = int(verified_tokens)
        trim_n = verified_tokens - keep_tokens
        if keep_tokens < 1 or trim_n < 0 or len(cache) != len(self.layers):
            return False
        if trim_n == 0:
            # Full accept: a non-deferred verify forward already left every
            # entry in the post-window state. If a deferred-GDN forward left
            # 3-tuple captures pending and the caller did not ask to keep them
            # deferred (defer_gdn=False), fall through to flush those 3-tuples
            # instead of silently dropping uncommitted GDN updates.
            has_unflushed_deferred = (
                not defer_gdn
                and any(
                    getattr(entry, "_mtplx_verify_rows", None) is not None
                    and len(entry._mtplx_verify_rows) == 3
                    for entry in cache
                    if entry is not None
                )
            )
            if not has_unflushed_deferred:
                for entry in cache:
                    if entry is None:
                        continue
                    if not defer_gdn and getattr(entry, "_mtplx_verify_rows", None) is not None:
                        entry._mtplx_verify_rows = None
                    if getattr(entry, "_mtplx_verify_ple", None) is not None:
                        entry._mtplx_verify_ple = None
                return True

        plan = []
        for i, (layer, entry) in enumerate(zip(self.layers, cache)):
            if entry is None:
                return self._refuse_commit(i, "entry_missing")
            if callable(getattr(entry, "is_trimmable", None)) and entry.is_trimmable():
                plan.append(("trim", i, None))
                continue
            pre = snapshot_states[i] if snapshot_states is not None else None
            if pre is None:
                return self._refuse_commit(i, "snapshot_missing")
            if getattr(layer, "ple", None) is not None:
                cap = getattr(entry, "_mtplx_verify_ple", None)
                if cap is None:
                    return self._refuse_commit(i, "ple_rows_missing")
                if cap[0].shape[1] != verified_tokens:
                    return self._refuse_commit(
                        i, f"ple_rows_width_{cap[0].shape[1]}_vs_{verified_tokens}"
                    )
                if len(pre) < 4:
                    return self._refuse_commit(i, "ple_snapshot_short")
                rows = getattr(entry, "_mtplx_verify_rows", None)
                if (
                    rows is not None
                    and (_PLE_COMMIT_FROM_ROWS or defer_gdn or len(rows) == 3)
                    and rows[0].shape[1] == verified_tokens
                    and pre[1] is not None
                ):
                    plan.append(("ple_rows", i, (cap, rows)))
                else:
                    plan.append(("ple", i, cap))
                continue
            rows = getattr(entry, "_mtplx_verify_rows", None)
            if rows is None:
                return self._refuse_commit(i, "gdn_rows_missing")
            if rows[0].shape[1] != verified_tokens:
                return self._refuse_commit(
                    i, f"gdn_rows_width_{rows[0].shape[1]}_vs_{verified_tokens}"
                )
            if len(pre) < 2 or pre[1] is None:
                return self._refuse_commit(i, "gdn_snapshot_short")
            plan.append(("gdn", i, rows))

        def replay_gdn(layer, rows, pre):
            """One pure-GDN layer's (conv tail, state) after the kept rows."""

            gdn = layer.linear_attn
            conv_pre = pre[0]
            if len(rows) == 3:
                from ..kernels import gdn_deferred_verify

                if conv_pre is None:
                    conv_pre = mx.zeros(
                        (rows[0].shape[0], gdn.conv_kernel_size - 1, gdn.conv_dim),
                        dtype=rows[0].dtype,
                    )
                flushed = gdn_deferred_verify.flush_deferred_state(
                    pre[1],
                    conv_pre,
                    rows,
                    keep_tokens,
                    A_log=gdn.A_log,
                    dt_bias=gdn.dt_bias,
                )
                return (flushed.conv_state, flushed.delta_state)
            qkv, q, k, v, a, b = rows
            if conv_pre is None:
                conv_pre = mx.zeros(
                    (qkv.shape[0], gdn.conv_kernel_size - 1, qkv.shape[2]),
                    dtype=qkv.dtype,
                )
            # Launch cut gdn_commit (class A, proven per layer at install):
            # the kept rows' gates, the recurrence and the conv window in one
            # launch instead of the six below. The native commit records and
            # replays whichever of the two forms this layer runs.
            replayed = (
                None
                if gdn.training
                else gdn_commit.replay(
                    gdn, qkv, k, v, a, b, conv_pre, pre[1], keep_tokens
                )
            )
            if replayed is not None:
                return replayed
            if _v3_gdn_tree_enabled() and not gdn.training and _is_gpu_metal_context():
                from mtplx.kernels.v3_gdn_tree import (
                    gdn_commit_path,
                    gdn_tree_supported,
                )

                if gdn_tree_supported(
                    num_heads=gdn.num_v_heads,
                    num_k_heads=gdn.num_k_heads,
                    dv=gdn.head_v_dim,
                    dk=gdn.head_k_dim,
                    num_nodes=keep_tokens,
                ):
                    _v3_route_count("gdn_v3_commit_path")
                    decay_k = compute_g(gdn.A_log, a[:, :keep_tokens], gdn.dt_bias)
                    beta_k = mx.sigmoid(b[:, :keep_tokens])
                    acc_ids = [list(range(keep_tokens)) for _ in range(int(qkv.shape[0]))]
                    new_state = gdn_commit_path(
                        pre[1],
                        k[:, :keep_tokens],
                        v[:, :keep_tokens],
                        decay_k,
                        beta_k,
                        acc_ids,
                        keep_tokens,
                    )
                    conv_input = mx.concatenate([conv_pre, qkv[:, :keep_tokens]], axis=1)
                    return (
                        mx.contiguous(conv_input[:, -(gdn.conv_kernel_size - 1) :, :]),
                        new_state,
                    )
                _v3_route_count("gdn_v3_fallback")
                _note_demotion(
                    "qwen4_kernel_capability_fallback",
                    f"v3_gdn_commit_path declined Hv={gdn.num_v_heads}, "
                    f"Hk={gdn.num_k_heads}, Dv={gdn.head_v_dim}, "
                    f"Dk={gdn.head_k_dim}, keep_tokens={keep_tokens}",
                )
            _, new_state = gated_delta_update(
                q[:, :keep_tokens],
                k[:, :keep_tokens],
                v[:, :keep_tokens],
                a[:, :keep_tokens],
                b[:, :keep_tokens],
                gdn.A_log,
                gdn.dt_bias,
                pre[1],
                None,
                use_kernel=not gdn.training,
            )
            conv_input = mx.concatenate([conv_pre, qkv[:, :keep_tokens]], axis=1)
            return (
                mx.contiguous(conv_input[:, -(gdn.conv_kernel_size - 1) :, :]),
                new_state,
            )

        gdn_plan = [
            (i, payload[1] if kind == "ple_rows" else payload)
            for kind, i, payload in plan
            if kind in ("gdn", "ple_rows")
        ]
        if gdn_plan and not defer_gdn:
            from ..engine.commit_qwen4 import commit_recurrent

            replayed = commit_recurrent(
                self,
                [(self.layers[i], payload, snapshot_states[i]) for i, payload in gdn_plan],
                replay_gdn,
                keep_tokens=keep_tokens,
                verified_tokens=verified_tokens,
                committed_tokens=committed_tokens,
            )
            for (i, _payload), (conv_tail, new_state) in zip(gdn_plan, replayed):
                entry = cache[i]
                entry[0] = conv_tail
                entry[1] = new_state
                entry._mtplx_verify_rows = None

        for kind, i, payload in plan:
            entry = cache[i]
            layer = self.layers[i]
            if kind == "trim":
                if trim_n:
                    entry.trim(trim_n)
                continue
            if kind == "gdn":
                continue  # committed above
            pre = snapshot_states[i]
            if kind == "ple_rows":
                # The recurrent slots are committed above. When trimming, replay
                # the n-gram injection over the kept prefix; on trim_n == 0 the
                # forward already left PLE slots in the post-window state.
                if trim_n:
                    (h_in, ids), _rows = payload
                    for j in range(2, len(pre)):
                        entry[j] = pre[j]
                    ple = layer.ple
                    kept_ids = ids[:, :keep_tokens]
                    ple.ple_embedding.stage(kept_ids, entry, ple.NGRAM_IDX)
                    ple(h_in[:, :keep_tokens], kept_ids, entry)
                entry._mtplx_verify_ple = None
            elif kind == "ple":
                h_in, ids = payload
                for j in range(len(pre)):
                    entry[j] = pre[j]
                ple = layer.ple
                kept_ids = ids[:, :keep_tokens]
                ple.ple_embedding.stage(kept_ids, entry, ple.NGRAM_IDX)
                # Only what the layer leaves in its cache is wanted here: the
                # statements up to the recurrent block, the same ones on the
                # same values (``DecoderLayer.replay_state``).
                layer.replay_state(
                    h_in[:, :keep_tokens],
                    input_ids=kept_ids,
                    ssm_mask=None,
                    cache=entry,
                )
                entry._mtplx_verify_ple = None
        return True

    def commit_verified_window_batched(
        self,
        cache: list[Any],
        snapshot_states: list[Any],
        *,
        keep_tokens_per_slot: Sequence[int],
        verified_tokens: int,
    ) -> bool:
        """Per-slot repair-free commit for a concurrent batched speculative window.

        Each slot ``b`` keeps ``keep_tokens_per_slot[b]`` in ``[1, verified_tokens]``:
        * QSA layers trim each slot by ``verified_tokens - keep_b`` in O(1).
        * Slots with ``keep_b == verified_tokens`` retain their post-verify GDN/PLE state.
        * Slots with ``keep_b < verified_tokens`` replay ONLY their kept rows on the
          lightweight GDN recurrence (and PLE conv/ngram on the PLE layer) from the
          pre-verify snapshot — zero trunk re-forward.
        """

        from mlx_lm.models.gated_delta import gated_delta_update

        B = len(keep_tokens_per_slot)
        S = int(verified_tokens)
        keeps = [int(k) for k in keep_tokens_per_slot]
        if B <= 0 or len(cache) != len(self.layers) or any(k < 1 or k > S for k in keeps):
            return False

        # All-accepted fast path: drop captured rows and return immediately.
        if all(k == S for k in keeps):
            for entry in cache:
                if entry is None:
                    continue
                if getattr(entry, "_mtplx_verify_rows", None) is not None:
                    entry._mtplx_verify_rows = None
                if getattr(entry, "_mtplx_verify_ple", None) is not None:
                    entry._mtplx_verify_ple = None
            return True

        trims = [S - k for k in keeps]
        for i, (layer, entry) in enumerate(zip(self.layers, cache)):
            if entry is None:
                return False
            if isinstance(entry, BatchedQSACache):
                entry.trim_slots(trims)
                continue
            pre = snapshot_states[i] if snapshot_states is not None else None
            if pre is None:
                return False
            rows = getattr(entry, "_mtplx_verify_rows", None)
            if rows is None or int(rows[0].shape[1]) != S:
                return False
            qkv, q, k, v, a, b_arr = rows
            gdn = layer.linear_attn
            n_keep = gdn.conv_kernel_size - 1
            use_batched_kernel = False
            if _gdn_batched_commit_enabled() and not gdn.training:
                from mtplx.kernels.gdn_batched_commit import (
                    gdn_batched_commit,
                    gdn_batched_commit_supported,
                )

                conv_pre = pre[0]
                ssm_pre = pre[1]
                conv_post = entry[0]
                ssm_post = entry[1]
                state_dtype = (
                    ssm_post.dtype
                    if ssm_post is not None
                    else (ssm_pre.dtype if ssm_pre is not None else k.dtype)
                )
                if gdn_batched_commit_supported(
                    k, v, a, b_arr, qkv, ssm_dtype=state_dtype, n_keep=n_keep
                ):
                    new_conv, new_ssm = gdn_batched_commit(
                        k,
                        v,
                        a,
                        b_arr,
                        gdn.A_log,
                        gdn.dt_bias,
                        qkv,
                        conv_pre,
                        ssm_pre,
                        keeps,
                        conv_post=conv_post,
                        ssm_post=ssm_post,
                        n_keep=n_keep,
                    )
                    entry[0] = new_conv
                    entry[1] = new_ssm
                    _v3_route_count("gdn_batched_commit")
                    use_batched_kernel = True
            if not use_batched_kernel:
                new_conv_parts = []
                new_ssm_parts = []
                for slot_b, keep_b in enumerate(keeps):
                    if keep_b == S:
                        new_conv_parts.append(entry[0][slot_b : slot_b + 1])
                        new_ssm_parts.append(entry[1][slot_b : slot_b + 1])
                        continue
                    conv_pre_b = (
                        pre[0][slot_b : slot_b + 1]
                        if pre[0] is not None
                        else mx.zeros((1, n_keep, qkv.shape[2]), dtype=qkv.dtype)
                    )
                    ssm_pre_b = None if pre[1] is None else pre[1][slot_b : slot_b + 1]
                    _, ssm_b = gated_delta_update(
                        q[slot_b : slot_b + 1, :keep_b],
                        k[slot_b : slot_b + 1, :keep_b],
                        v[slot_b : slot_b + 1, :keep_b],
                        a[slot_b : slot_b + 1, :keep_b],
                        b_arr[slot_b : slot_b + 1, :keep_b],
                        gdn.A_log,
                        gdn.dt_bias,
                        ssm_pre_b,
                        None,
                        use_kernel=not gdn.training,
                    )
                    conv_in_b = mx.concatenate([conv_pre_b, qkv[slot_b : slot_b + 1, :keep_b]], axis=1)
                    new_conv_parts.append(mx.contiguous(conv_in_b[:, -n_keep:, :]))
                    new_ssm_parts.append(ssm_b)
                entry[0] = mx.concatenate(new_conv_parts, axis=0)
                entry[1] = mx.concatenate(new_ssm_parts, axis=0)
            entry._mtplx_verify_rows = None

            if getattr(layer, "ple", None) is not None:
                ple_cap = getattr(entry, "_mtplx_verify_ple", None)
                if ple_cap is None or len(pre) < 4:
                    return False
                h_in, ids = ple_cap
                ple = layer.ple
                conv_ple_parts = []
                ngram_parts = []
                for slot_b, keep_b in enumerate(keeps):
                    if keep_b == S:
                        conv_ple_parts.append(entry[ple.CONV_IDX][slot_b : slot_b + 1])
                        ngram_parts.append(entry[ple.NGRAM_IDX][slot_b : slot_b + 1])
                        continue
                    slot_c = ArraysCache(size=4)
                    slot_c[ple.CONV_IDX] = (
                        None if pre[ple.CONV_IDX] is None else pre[ple.CONV_IDX][slot_b : slot_b + 1]
                    )
                    slot_c[ple.NGRAM_IDX] = (
                        None if pre[ple.NGRAM_IDX] is None else pre[ple.NGRAM_IDX][slot_b : slot_b + 1]
                    )
                    kept_ids_b = ids[slot_b : slot_b + 1, :keep_b]
                    ple.ple_embedding.stage(kept_ids_b, slot_c, ple.NGRAM_IDX)
                    ple(h_in[slot_b : slot_b + 1, :keep_b], kept_ids_b, slot_c)
                    conv_ple_parts.append(slot_c[ple.CONV_IDX])
                    ngram_parts.append(slot_c[ple.NGRAM_IDX])
                entry[ple.CONV_IDX] = mx.concatenate(conv_ple_parts, axis=0)
                entry[ple.NGRAM_IDX] = mx.concatenate(ngram_parts, axis=0)
                entry._mtplx_verify_ple = None
        return True

    def commit_speculative_tree_path(
        self,
        cache,
        accepted_row_ids: Sequence[int] | mx.array,
        *,
        gdn_payloads: dict[int, dict[str, Any]],
        qsa_payloads: Optional[dict[int, dict[str, Any]]] = None,
    ) -> int:
        """Atomically commit a speculative tree-verify path across GDN and QSA layers.

        Validates every layer payload before mutating any cache entry so zero
        rejected-branch state can ever bleed into either GDN recurrent states
        or QSA KV / raw-key / M-RoPE / pooled caches.
        """
        if isinstance(accepted_row_ids, mx.array):
            raw_ids = [int(x) for x in accepted_row_ids.reshape(-1).tolist()]
        else:
            raw_ids = [int(x) for x in accepted_row_ids]
        valid_ids = [idx for idx in raw_ids if idx >= 0]
        qsa_map = qsa_payloads or {}

        # Validate all indices up front for atomicity.
        for idx, payload in gdn_payloads.items():
            w = int(payload["qkv"].shape[1])
            for rid in valid_ids:
                if rid >= w:
                    raise IndexError(f"GDN layer {idx} row id {rid} >= W={w}")
        for idx, payload in qsa_map.items():
            tlen = min(
                int(payload["tree_k"].shape[2]),
                int(payload["tree_v"].shape[2]),
                int(payload["tree_raw_keys"].shape[1]),
            )
            for rid in valid_ids:
                if rid >= tlen:
                    raise IndexError(f"QSA layer {idx} row id {rid} >= tree_len={tlen}")

        for idx, payload in gdn_payloads.items():
            self.layers[idx].linear_attn.commit_tree_path(
                payload, valid_ids, cache=cache[idx]
            )
        for idx, payload in qsa_map.items():
            cache[idx].commit_speculative_path(
                valid_ids,
                tree_k=payload["tree_k"],
                tree_v=payload["tree_v"],
                tree_raw_keys=payload["tree_raw_keys"],
                tree_positions3=payload.get("tree_positions3"),
                indexer=payload.get("indexer"),
            )
        return len(valid_ids)


class TextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model = Qwen4ExpTextModel(args)
        if not args.tie_word_embeddings:
            head_spec = _resolve_split_vocab_spec(args.split_vocab, "lm_head")
            if head_spec is not None:
                from mtplx.kernels.split_lm_head import SplitPrecisionLMHead

                self.lm_head = SplitPrecisionLMHead(head_spec)
            else:
                self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        object.__setattr__(self, "_mtp_draft_head_logits", self._head_logits)

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int = 0,
        taps: dict | None = None,
    ):
        # hidden_variant is accepted for the runtime contract's sake but this
        # family has exactly one draft input: the pre-mixer WIDENED stream.
        # emit_logits/logits_keep are the sustained-prefill contract: a
        # cache-only chunk skips the [1, S, 248320] head matmul entirely
        # (~1.02 GB per 2048-token chunk that used to be built and thrown
        # away 128 times per 262K cold prefill — the #393 audit receipt).
        # taps: see Qwen4ExpTextModel._forward.
        out = self.model(inputs, cache, input_embeddings, taps=taps)
        return self._head(out, return_hidden, emit_logits, logits_keep)

    def read_steps(self, inputs, cache, *, input_embeddings=None, emit_logits: bool = True):
        """Read one prompt chunk, pausing where ``LayerSlices`` says.

        Generator form of ``__call__``. Returns the last row's logits, or None for a chunk
        that only fills the cache.
        """
        out = yield from self.model.forward_steps(inputs, cache, input_embeddings)
        return self._head(out, False, emit_logits, 1)

    def _head(self, out, return_hidden: bool, emit_logits: bool, logits_keep: int):
        if not emit_logits:
            return (None, self.model._last_widened) if return_hidden else None
        if logits_keep:
            out = out[:, -max(1, int(logits_keep)) :]
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        else:
            logits = _linear(self.lm_head, out)
        if return_hidden:
            return logits, self.model._last_widened
        return logits

    def _head_logits(self, h):
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return _linear(self.lm_head, h)

    def forward_packed_prefill(
        self,
        token_ids_1d: mx.array,
        spans: Sequence[tuple[int, int] | PackedPrefillSpan],
        caches: Sequence[Sequence[Any]],
        *,
        is_final: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        """Packed multi-request prefill computing LM-head logits ONLY on final-chunk spans.

        A generator: it pauses where ``LayerSlices`` says and returns ``logits_by_span`` (list of ``[1, 1, V]`` or ``None`` for non-final spans),
        or ``(logits_by_span, widened_by_span)`` when ``return_hidden=True``.
        """
        span_pairs: list[tuple[int, int]] = []
        final_flags: list[bool] = []
        for idx, sp in enumerate(spans):
            if isinstance(sp, PackedPrefillSpan):
                span_pairs.append((int(sp.start), int(sp.end)))
                final_flags.append(bool(sp.is_final_chunk) if is_final is None else bool(is_final[idx]))
            else:
                span_pairs.append((int(sp[0]), int(sp[1])))
                final_flags.append(True if is_final is None else bool(is_final[idx]))
        if is_final is not None and len(is_final) != len(span_pairs):
            raise ValueError(f"is_final length {len(is_final)} != spans length {len(span_pairs)}")

        widened = yield from self.model.forward_packed_prefill(token_ids_1d, spans, caches)
        final_slots = [idx for idx, fin in enumerate(final_flags) if fin]
        logits_by_span: list[Optional[mx.array]] = [None] * len(span_pairs)
        if final_slots:
            gather_idx = mx.array([span_pairs[idx][1] - 1 for idx in final_slots], dtype=mx.int32)
            h_final = mx.take(widened, gather_idx, axis=1)
            mixed_final = self.model.hyper_connection_mixer(h_final)
            logits_final = self._head_logits(mixed_final)
            for out_k, slot_idx in enumerate(final_slots):
                logits_by_span[slot_idx] = logits_final[:, out_k : out_k + 1, :]
        if return_hidden:
            widened_by_span = [widened[:, s_r:e_r, :] for s_r, e_r in span_pairs]
            return logits_by_span, widened_by_span
        return logits_by_span

    def _mtplx_bind_draft_lm_head(self, head) -> None:
        """Bind the native MTP proposal head once at construction."""

        object.__setattr__(self, "_mtp_draft_head_logits", head.__call__)

    def _mtplx_native_mtp_draft_head(self):
        """Return the unmodified head used by the native MTP route."""

        if self.args.tie_word_embeddings:
            return None
        return self.lm_head

    # ---- runtime draft surface (validate_mtp_support shape) ---------------

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache=None,
        concat_order: str | None = None,
        return_hidden: bool = False,
        mtp_hidden_variant: str | None = None,
        position_offset: int | None = None,
    ):
        """Draft logits from the trunk's widened stream + next token ids.

        ``hidden_states`` is the pre-mixer widened stream [B,S,hc*d] on the
        first depth and this head's own pre-mixer output on deeper recursion
        steps (returned via ``return_hidden``). concat_order / hidden_variant
        have no meaning here (no concat, single variant); positions come from
        the QSA cache offset (contract mtp_position_mode="cache").
        """
        emb = self.model.embed_tokens(next_token_ids)
        h = self.mtp.fuse_and_run(hidden_states, emb, mtp_cache)
        logits = self._mtp_draft_head_logits(self.mtp.hyper_connection_mixer(h))
        if return_hidden:
            return logits, h
        return logits

    def mtp_update_cache(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache=None,
        concat_order: str | None = None,
        mtp_hidden_variant: str | None = None,
        position_offset: int | None = None,
        input_embeddings=None,
    ):
        """Append committed history to the head's cache (no lm_head cost).

        ``input_embeddings`` (vision splice) supplies exact embedding rows in
        place of ``embed_tokens(next_token_ids)`` when provided.
        """
        if input_embeddings is not None:
            emb = input_embeddings
        else:
            emb = self.model.embed_tokens(next_token_ids)
        return self.mtp.fuse_and_run_history(hidden_states, emb, mtp_cache)

    def make_mtp_cache(self):
        ratio = self.model.args.indexer_compress_ratio or 4
        head = getattr(self, "mtp", None)
        layers = len(head.layers) if head is not None else self.model.args.draft_head_layers
        return [QSACache(ratio) for _ in range(layers)]

    def make_cache(self):
        ratio = self.model.args.indexer_compress_ratio or 4
        caches = []
        for i, layer in enumerate(self.model.layers):
            if not layer.is_linear:
                caches.append(QSACache(ratio))
            elif "ple" in layer:
                caches.append(ArraysCache(size=4))
            else:
                caches.append(ArraysCache(size=2))
        return caches


class Qwen4ExpMTP(nn.Module):
    """Flash-Next MTP head, reconstructed from the shipped tensors (no public
    reference implements it — transformers ships only the trunk).

    Wiring (the only reading consistent with every tensor shape): the trunk's
    pre-mixer WIDENED stream [B,S,hc*d] is RMS-normed at full width
    (pre_fc_norm_hidden is [hc*d]); each 2560-wide substream goes through the
    SHARED fc_hidden [d,d]; the normed+projected token embedding
    (pre_fc_norm_embedding -> fc_embedding, both [d]-sized) is broadcast-added
    into every substream; the fused widened stream runs the head's
    full-attention DecoderLayers (attention, MLP and hyper-connections, their
    own tensors; one layer in Flash-Next, as many as ``TextArgs.mtp`` says
    elsewhere) and this head's own mixer collapses back to d for the SHARED
    trunk lm_head.

    Correctness is graded by measured acceptance — the probability-ratio
    verify contract keeps outputs exact for ANY draft head, so a mis-wiring
    can only cost speed, never quality.
    """

    def __init__(self, args: TextArgs, layers: Optional[int] = None):
        super().__init__()
        d = args.hidden_size
        self.pre_fc_norm_embedding = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(d * args.hc_count, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        fa_idx = next(
            (
                i
                for i, t in enumerate(args.layer_types)
                if t != "linear_attention" and (i + 1) not in args.ple_layer_ids
            ),
            None,
        )
        n_layers = layers or args.draft_head_layers
        if fa_idx is None:
            self.layers = [DecoderLayer(args, 0, force_attention=True) for _ in range(n_layers)]
        else:
            self.layers = [DecoderLayer(args, fa_idx) for _ in range(n_layers)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self._hc = args.hc_count
        object.__setattr__(self, "_mtp_prepare_inputs_impl", self._prepare_inputs_eager)

    def _prepare_inputs_eager(
        self,
        widened: mx.array,
        tok_emb: mx.array,
    ) -> mx.array:
        B, S, W = widened.shape
        hn = self.pre_fc_norm_hidden(widened).reshape(B, S, self._hc, -1)
        en = self.fc_embedding(self.pre_fc_norm_embedding(tok_emb))
        return (self.fc_hidden(hn) + en[:, :, None, :]).reshape(B, S, W)

    def install_compiled_prepare(self) -> dict[str, Any]:
        """Install the exact fixed-B1/S1 stateless draft preparation graph."""

        width = int(self.pre_fc_norm_hidden.weight.shape[0])
        embedding_width = int(self.pre_fc_norm_embedding.weight.shape[0])
        dtype = self.pre_fc_norm_hidden.weight.dtype
        widened = (
            (mx.arange(width, dtype=mx.float32) % 257) * (1.0 / 257.0)
        ).reshape(1, 1, width).astype(dtype)
        tok_emb = (
            (mx.arange(embedding_width, dtype=mx.float32) % 127) * (1.0 / 127.0)
        ).reshape(1, 1, embedding_width).astype(dtype)

        expected = self._prepare_inputs_eager(widened, tok_emb)
        mx.eval(expected)
        compiled = mx.compile(self._prepare_inputs_eager)
        actual = compiled(widened, tok_emb)
        mx.eval(actual)
        if not bool(mx.array_equal(actual, expected).item()):
            raise RuntimeError(
                "compiled Qwen4 MTP preparation failed exact construction parity"
            )
        object.__setattr__(self, "_mtp_prepare_inputs_impl", compiled)
        return {
            "installed": True,
            "shape": [1, 1, width],
            "dtype": str(dtype),
        }

    def fuse_and_run(self, widened: mx.array, tok_emb: mx.array, cache) -> mx.array:
        """Fuse (widened, token embedding) and run the head's layers; returns
        the PRE-mixer widened output — the recursion state for deeper drafts."""
        if (
            int(widened.shape[0]) == 1
            and int(widened.shape[1]) == 1
            and not in_compiled_step_body()
        ):
            h = self._mtp_prepare_inputs_impl(widened, tok_emb)
        else:
            h = self._prepare_inputs_eager(widened, tok_emb)
        # cache is the make_mtp_cache() list (runtime convention): one
        # QSACache entry for each of the head's layers. Apply the lossless
        # trailing 8192-token attention window when context > 128K (trunk still
        # verifies against full KV, so output exactness stays Class A).
        with mtp_attention_window_scope():
            for index, layer in enumerate(self.layers):
                layer_cache = cache[index] if cache is not None else None
                h = layer(h, input_ids=None, ssm_mask=None, cache=layer_cache)
        return h

    def fuse_and_run_history(
        self,
        widened: mx.array,
        tok_emb: mx.array,
        cache,
    ) -> mx.array:
        """History/prefill phase route; it may carry S>1 and stays eager.

        In a prefill loop the caller keeps nothing but the cache, so only the
        cache is computed (see ``_QSA_HISTORY_ONLY``) and the cache arrays are
        what comes back to be evaluated. Every other caller, and the rollback
        switch, get the whole layer and its output as before.
        """

        h = self._prepare_inputs_eager(widened, tok_emb)
        # Every layer but the last feeds the next, so it runs whole; only the
        # last one's output is the thing a prefill loop throws away.
        for index, layer in enumerate(self.layers[:-1]):
            h = layer(h, input_ids=None, ssm_mask=None, cache=cache[index] if cache is not None else None)
        layer = self.layers[-1]
        layer_cache = cache[len(self.layers) - 1] if cache is not None else None
        in_draft_history = False
        if current_attention_phase() != "prefill":
            try:
                from mtplx.prefill_rungs import _DRAFT_HISTORY

                in_draft_history = bool(_DRAFT_HISTORY.get())
            except Exception:
                in_draft_history = False
        if (
            isinstance(layer_cache, QSACache)
            and not getattr(layer_cache, "fixed_capacity", False)
            and not layer.is_linear
            and "ple" not in layer
            and (current_attention_phase() == "prefill" or in_draft_history)
            and _mtp_history_cache_only_enabled()
        ):
            mixed, _hyper, _inject = layer.attn_hyper_connection(h)
            token = _QSA_HISTORY_ONLY.set(True)
            try:
                layer.self_attn(mixed, layer_cache)
            finally:
                _QSA_HISTORY_ONLY.reset(token)
            return [leaf for entry in cache for leaf in _qsa_cache_arrays(entry)]
        return layer(h, input_ids=None, ssm_mask=None, cache=layer_cache)

    def __call__(self, widened: mx.array, tok_emb: mx.array, cache) -> mx.array:
        return self.hyper_connection_mixer(self.fuse_and_run(widened, tok_emb, cache))


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_exp"
    text_config: dict = field(default_factory=dict)
    eos_token_id: Union[int, List[int], None] = None
    split_vocab: Optional[Dict[str, Any]] = None
    hadamard: Optional[Dict[str, Any]] = None
    quantization: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, params):
        raw = dict(params or {})
        if "text_config" not in raw:
            return cls(
                model_type=raw.get("model_type", "qwen4_exp"),
                text_config=raw,
                eos_token_id=raw.get("eos_token_id"),
                split_vocab=raw.get("split_vocab"),
                hadamard=raw.get("hadamard"),
                quantization=raw.get("quantization"),
            )
        return super().from_dict(raw)


class Model(nn.Module):
    """House-shaped wrapper: language_model.{model,lm_head}.

    Vision serving: the tower (model-vision.safetensors) is constructed
    out-of-band by mtplx.vision.load_vision_tower — lazily, on the first
    image, digest-LRU-cached — never here, so text-only sessions pay
    nothing for it. Image rows enter through ``input_embeddings`` and the
    attention layers read the request's M-RoPE table via
    ``vision_rope_state()`` (2026-08-29); ``sanitize`` therefore still
    filters ``vision_tower.*`` keys from the LM load."""

    def __init__(self, args: ModelArgs, expert_stream: Any = None):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        # Set when the pack does not fit in memory: mtplx.expert_stream.ExpertStream.
        self.expert_stream = expert_stream
        text_config = dict(args.text_config)
        if "model_type" not in text_config and args.model_type:
            text_config["model_type"] = args.model_type
        if "eos_token_id" not in text_config and args.eos_token_id is not None:
            text_config["eos_token_id"] = args.eos_token_id
        if "split_vocab" not in text_config and args.split_vocab is not None:
            text_config["split_vocab"] = args.split_vocab
        if "hadamard" not in text_config and args.hadamard is not None:
            text_config["hadamard"] = args.hadamard
        self.language_model = TextModel(TextArgs.from_dict(text_config))

    def load_weights(self, file_or_weights, strict: bool = True):
        had_cfg = getattr(self.args, "hadamard", None) or getattr(self.language_model.args, "hadamard", None)
        is_lut4_had = isinstance(had_cfg, dict) and had_cfg.get("mode") == "lut4_lm"
        if (
            not is_lut4_had
            and isinstance(had_cfg, dict)
            and had_cfg.get("enabled")
            and had_cfg.get("modules")
        ):
            from mtplx.quant_hadamard import has_active_hadamard_modules, install_hadamard_wrappers

            if has_active_hadamard_modules(had_cfg):
                install_hadamard_wrappers(self, had_cfg, strict=strict)
        if isinstance(file_or_weights, dict):
            _install_lut4_switch_linears(self, file_or_weights)
        elif isinstance(file_or_weights, (list, tuple)):
            sw_map = {
                k: v for k, v in file_or_weights if ".switch_mlp." in k
            }
            if sw_map:
                _install_lut4_switch_linears(self, sw_map)
        qcfg = getattr(self.args, "quantization", None)
        if isinstance(qcfg, dict):
            _install_lut4_from_config(self, qcfg, had_cfg=had_cfg)
        return super().load_weights(file_or_weights, strict=strict)

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int = 0,
    ):
        # Explicit params only (no **kwargs): the runtime capability probe
        # reads this signature; emit_logits/logits_keep are now genuinely
        # implemented (cache-only prefill chunks skip the vocab head).
        return self.language_model(
            inputs,
            cache,
            input_embeddings,
            return_hidden=return_hidden,
            hidden_variant=hidden_variant,
            emit_logits=emit_logits,
            logits_keep=logits_keep,
        )

    def read_steps(self, inputs, cache, *, input_embeddings=None, emit_logits: bool = True):
        return self.language_model.read_steps(
            inputs, cache, input_embeddings=input_embeddings, emit_logits=emit_logits
        )

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def forward_packed_prefill(
        self,
        token_ids_1d: mx.array,
        spans: Sequence[tuple[int, int] | PackedPrefillSpan],
        caches: Sequence[Sequence[Any]],
        *,
        is_final: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        """Packed multi-request prefill delegating directly to ``language_model``."""
        return self.language_model.forward_packed_prefill(
            token_ids_1d,
            spans,
            caches,
            is_final=is_final,
            return_hidden=return_hidden,
        )

    @staticmethod
    def _resolve_packed_expert_layout(
        gate_up: Optional[mx.array],
        down: Optional[mx.array],
        *,
        hidden_size: int,
        intermediate_size: int,
        explicit_layout: Optional[str] = None,
    ) -> str:
        """Disambiguate HF Linear vs BMM-transposed packed expert orientation.

        * ``hf_linear``: ``gate_up_proj`` is ``[E, 2I, H]``, ``down_proj`` is ``[E, H, I]``.
        * ``bmm_transposed``: ``gate_up_proj`` is ``[E, H, 2I]``, ``down_proj`` is ``[E, I, H]``.

        Because ``2I != I`` for any ``I > 0``, ``H`` can never equal both
        ``2I`` and ``I`` simultaneously, so inspecting the pair together
        resolves every square-matrix case (``H == 2I`` or ``H == I``) with
        zero ambiguity.
        """
        if explicit_layout in {"hf_linear", "bmm_transposed"}:
            return explicit_layout

        hid = int(hidden_size)
        inter = int(intermediate_size)
        votes: set[str] = set()

        if gate_up is not None and gate_up.ndim == 3:
            d1, d2 = int(gate_up.shape[1]), int(gate_up.shape[2])
            if d1 != d2:
                if d1 == 2 * inter and d2 == hid:
                    votes.add("hf_linear")
                elif d1 == hid and d2 == 2 * inter:
                    votes.add("bmm_transposed")
                elif d2 == hid:
                    votes.add("hf_linear")
                elif d1 == hid:
                    votes.add("bmm_transposed")

        if down is not None and down.ndim == 3:
            d1, d2 = int(down.shape[1]), int(down.shape[2])
            if d1 != d2:
                if d1 == hid and d2 == inter:
                    votes.add("hf_linear")
                elif d1 == inter and d2 == hid:
                    votes.add("bmm_transposed")
                elif d1 == hid:
                    votes.add("hf_linear")
                elif d2 == hid:
                    votes.add("bmm_transposed")

        if len(votes) > 1:
            raise ValueError(
                "Contradictory packed expert tensor orientations between "
                f"gate_up_proj ({None if gate_up is None else tuple(gate_up.shape)}) "
                f"and down_proj ({None if down is None else tuple(down.shape)}) "
                f"for hidden_size={hid}, moe_intermediate_size={inter}."
            )
        if len(votes) == 1:
            return next(iter(votes))
        # Single-tensor fallback when only a square tensor is passed in isolation:
        # transformers save_pretrained writes bmm orientation.
        return "bmm_transposed"

    @staticmethod
    def _load_mtp_raw_tensors(model_path: Path) -> Optional[dict[str, mx.array]]:
        """Load MTP tensors from external sidecars or embedded model shards."""
        for rel in ("mtp.safetensors", "mtp/weights.safetensors", "model-mtp.safetensors"):
            candidate = model_path / rel
            if candidate.is_file():
                return dict(mx.load(str(candidate)))

        # Embedded MTP tensors inside model.safetensors.index.json shards.
        index_path = model_path / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                wmap = index.get("weight_map") if isinstance(index, dict) else None
            except (OSError, ValueError, UnicodeDecodeError):
                wmap = None
            if isinstance(wmap, dict):
                mtp_shards = sorted(
                    {
                        shard
                        for key, shard in wmap.items()
                        if isinstance(key, str)
                        and key.startswith(("mtp.", "language_model.mtp.", "model.mtp."))
                    }
                )
                if mtp_shards:
                    found: dict[str, mx.array] = {}
                    for shard in mtp_shards:
                        shard_path = model_path / shard
                        if not shard_path.is_file():
                            continue
                        for k, v in mx.load(str(shard_path)).items():
                            if k.startswith(("mtp.", "language_model.mtp.", "model.mtp.")):
                                found[k] = v
                    return found or None

        # Single-file embedded safetensors checkpoint.
        single = model_path / "model.safetensors"
        if single.is_file():
            header, _ = _read_safetensors_header(single)
            if any(
                k.startswith(("mtp.", "language_model.mtp.", "model.mtp."))
                for k in header
                if k != "__metadata__"
            ):
                loaded = mx.load(str(single))
                found = {
                    k: v
                    for k, v in loaded.items()
                    if k.startswith(("mtp.", "language_model.mtp.", "model.mtp."))
                }
                return found or None
        return None

    # ---- MTP attach -------------------------------------------------------

    def attach_mtp(self, model_path) -> bool:
        """Build + load the MTP head from an external sidecar or embedded shards.

        Supports dense (``num_experts=0``) and MoE (``num_experts>0``) Qwen4
        checkpoints, external sidecars (``mtp.safetensors``,
        ``mtp/weights.safetensors``, ``model-mtp.safetensors``), embedded
        ``mtp.*`` / ``language_model.mtp.*`` tensors, and returns ``False``
        cleanly when no MTP weights are present.
        """
        raw = Model._load_mtp_raw_tensors(Path(model_path))
        if not raw:
            return False
        args = self.language_model.args
        # The sidecar is the head: its tensor names say how many layers it
        # has, whatever the config declares (shipped configs have left the
        # declaration null before).
        mtp = Qwen4ExpMTP(args, layers=_sidecar_head_layers(raw))

        stripped: dict[str, mx.array] = {}
        for name, v in raw.items():
            for pref in ("language_model.mtp.", "model.mtp.", "mtp."):
                if name.startswith(pref):
                    stripped[name[len(pref) :]] = v
                    break
        if not stripped:
            return False

        # Detect raw HF packed experts inside embedded/raw MTP weights.
        has_raw_experts = any(
            ".mlp.experts.gate_up_proj" in k or ".mlp.experts.down_proj" in k
            for k in stripped
        )
        if has_raw_experts:
            prefixes = sorted(
                {
                    k.split(".mlp.experts.", 1)[0]
                    for k in stripped
                    if ".mlp.experts." in k
                }
            )
            for pref in prefixes:
                gu_k = f"{pref}.mlp.experts.gate_up_proj"
                dn_k = f"{pref}.mlp.experts.down_proj"
                gu = stripped.pop(gu_k, None)
                dn = stripped.pop(dn_k, None)
                layout = Model._resolve_packed_expert_layout(
                    gu,
                    dn,
                    hidden_size=args.hidden_size,
                    intermediate_size=args.moe_intermediate_size,
                    explicit_layout=getattr(args, "expert_layout", None),
                )
                if gu is not None:
                    if layout == "bmm_transposed":
                        gate, up = mx.split(gu, 2, axis=-1)
                        gate = gate.swapaxes(1, 2)
                        up = up.swapaxes(1, 2)
                    else:
                        gate, up = mx.split(gu, 2, axis=1)
                    stripped[f"{pref}.mlp.switch_mlp.gate_proj.weight"] = gate
                    stripped[f"{pref}.mlp.switch_mlp.up_proj.weight"] = up
                if dn is not None:
                    if layout == "bmm_transposed":
                        dn = dn.swapaxes(1, 2)
                    stripped[f"{pref}.mlp.switch_mlp.down_proj.weight"] = dn

        # The converter's +1 norm shift covers the trunk-suffix norms only;
        # the head's pre_fc norms ship raw zero-centered ((1+w) convention).
        # For raw embedded HF MTP weights (signalled by raw packed experts or
        # language_model.mtp.* / model.mtp.* keys), also shift layer RMSNorms.
        is_raw_embedded = has_raw_experts or any(
            k.startswith(("language_model.mtp.", "model.mtp.")) for k in raw
        )
        for n in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"):
            if n in stripped and stripped[n].ndim == 1:
                stripped[n] = (stripped[n].astype(mx.float32) + 1.0).astype(
                    stripped[n].dtype
                )
        if is_raw_embedded:
            for k in list(stripped):
                v = stripped[k]
                if v.ndim == 1 and any(k.endswith(s) for s in Model._HF_NORM_SHIFT_SUFFIXES):
                    stripped[k] = (v.astype(mx.float32) + 1.0).astype(v.dtype)

        # The expert block's gate and up as one pack each, like the trunk's
        # (lazy concatenation: the split packs never come off the file).
        _fuse_mtp_gate_up(mtp, stripped)

        from mlx.utils import tree_flatten as _tf

        module_in = {}
        for pth, arr in _tf(mtp.parameters()):
            if pth.endswith(".weight") and arr.ndim >= 2:
                module_in[pth[: -len(".weight")]] = int(arr.shape[-1])

        qmap = {}
        for mod, in_f in module_in.items():
            w = stripped.get(f"{mod}.weight")
            s = stripped.get(f"{mod}.scales")
            if w is None or s is None or w.dtype != mx.uint32:
                continue
            bits = int(w.shape[-1]) * 32 // in_f
            group = in_f // int(s.shape[-1])
            qmap[mod] = {"bits": bits, "group_size": group}

        def predicate(pth, module):
            cfg = qmap.get(pth)
            return cfg if cfg else False

        nn.quantize(mtp, group_size=64, bits=8, class_predicate=predicate)
        mtp.load_weights(list(stripped.items()), strict=True)
        mtp.eval()
        # publish on the text model — mtp_patch._text_model() resolves
        # language_model, and registering the module on BOTH trees would
        # double-count its parameters
        self.language_model.mtp = mtp
        return True

    @property
    def mtp(self):
        return getattr(self.language_model, "mtp", None)

    # The runtime drives the draft surface on the wrapper (self.model.*)
    # while validate_mtp_support reads it off language_model — both resolve
    # to the same TextModel implementation.
    def mtp_forward(self, hidden_states, next_token_ids, **kwargs):
        return self.language_model.mtp_forward(hidden_states, next_token_ids, **kwargs)

    def mtp_update_cache(self, hidden_states, next_token_ids, **kwargs):
        return self.language_model.mtp_update_cache(hidden_states, next_token_ids, **kwargs)

    def make_mtp_cache(self):
        return self.language_model.make_mtp_cache()

    def mtp_draft_logits(self, widened: mx.array, tok_emb: mx.array, cache) -> mx.array:
        """Draft logits from the trunk's widened stream + the next token's
        embedding, through the shared trunk lm_head."""
        lm = self.language_model
        return lm._head_logits(lm.mtp(widened, tok_emb, cache))

    def post_weight_load(
        self,
        model_path,
        *,
        ple_pin_decision: Optional[Any] = None,
    ) -> None:
        """Attach SSD-resident n-gram sidecar(s) after weights load.

        Supports per-layer sharded sidecars
        (``ngram-table-layer-{idx}-shard-*.safetensors``), per-layer single
        sidecars (``ngram-table-layer-{idx}.safetensors``), shared sharded
        sidecars (``ngram-table-shard-*.safetensors``), and the legacy single
        ``ngram-table.safetensors`` with strict ``(layer_idx, shard_idx)``
        isolation.
        """
        root = Path(model_path)
        default_path = root / "ngram-table.safetensors"
        shared_shards = sorted(root.glob("ngram-table-shard-*.safetensors"))
        weights_bytes = sum(
            f.stat().st_size
            for f in root.glob("*.safetensors")
            if not f.name.startswith("ngram-table")
        )
        from mtplx.kernels.ple_gpu_resident import (
            GpuResidentPLETable,
            _extract_embedding_params,
            gpu_ple_admission_decision,
        )
        sidecar = None
        gpu_tables_by_target: dict[tuple[str, ...], GpuResidentPLETable] = {}
        for idx, layer in enumerate(self.layers):
            if "ple" not in layer:
                continue
            per_layer_shards = sorted(
                root.glob(f"ngram-table-layer-{idx}-shard-*.safetensors")
            )
            per_layer = root / f"ngram-table-layer-{idx}.safetensors"
            if per_layer_shards:
                target: Union[Path, List[Path]] = per_layer_shards
            elif per_layer.exists():
                target = per_layer
            elif shared_shards:
                target = shared_shards
            elif default_path.exists():
                target = default_path
            else:
                continue
            ple_emb = layer.ple.ple_embedding
            table = ple_emb.ngram_embedding
            can_gpu_ple = all(
                hasattr(ple_emb, attr)
                for attr in (
                    "layer_multipliers",
                    "ngram_heads_vocab_sizes",
                    "ngram_heads_offsets",
                )
            )
            target_key = (
                tuple(str(Path(p).resolve()) for p in target)
                if isinstance(target, (list, tuple))
                else (str(Path(target).resolve()),)
            )
            if can_gpu_ple and target_key in gpu_tables_by_target:
                shared_gpu = gpu_tables_by_target[target_key]
                gpu_table = shared_gpu.with_embedding(ple_emb, eval_now=True)
                ple_emb._gpu_ple_table = gpu_table
                ple_emb._v3_pack = gpu_table.pin_arrays()
                continue
            admission = (
                gpu_ple_admission_decision(target, weights_bytes)
                if can_gpu_ple
                else None
            )
            if admission is not None and admission.admitted:
                gpu_table = GpuResidentPLETable.from_safetensors(target, ple_emb)
                gpu_tables_by_target[target_key] = gpu_table
                weights_bytes += int(gpu_table.table_bytes)
                ple_emb._gpu_ple_table = gpu_table
                ple_emb._v3_pack = gpu_table.pin_arrays()
                print(
                    f"[qwen4_exp] ngram table: GPU-resident ({gpu_table.table_bytes / 2**30:.2f} GiB, "
                    f"bits={gpu_table.bits} g{gpu_table.group_size}, mode={admission.mode}, "
                    f"reason={admission.reason}, pins={len(gpu_table.pin_arrays())})",
                    flush=True,
                )
                continue
            table.attach_sidecar(
                target,
                layer_idx=idx,
                ple_pin_decision=ple_pin_decision,
            )
            sidecar = table._sidecar
        if sidecar is not None:
            hot_mb = (sidecar._hot_cap_rows * sidecar._hot_row_bytes) // 2**20
            seg_info = ""
            if sidecar._segmented_table is not None:
                rc = sidecar._segmented_table.receipt()
                seg_info = (
                    f", segmented shards={rc['shards']} "
                    f"segs={sum(rc['segments'].values())}"
                )
            pin_info = ""
            if sidecar.pin_metadata is not None:
                pin_state = "on" if sidecar.pin_metadata else "off"
                meta_bytes = getattr(sidecar.ple_pin_decision, "meta_bytes", None)
                if meta_bytes is not None and int(meta_bytes) > 0:
                    pin_info = f", pin_meta={pin_state} ({int(meta_bytes) / 2**30:.2f} GiB)"
                else:
                    pin_info = f", pin_meta={pin_state}"
            print(
                "[qwen4_exp] ngram table: streamed from SSD (file-backed "
                f"pages, layout={sidecar.row_layout}{pin_info}, hot cache {hot_mb}M, "
                f"prefetch {'on' if sidecar._pool is not None else 'off'}{seg_info})",
                flush=True,
            )

    # -- family capture-commit (repair-free verify rollback) ----------------

    def verify_capture_scope(self):
        return verify_capture_scope()

    def clear_verify_capture(self, cache) -> None:
        self.language_model.model.clear_verify_capture(cache)

    def clear_host_caches(self) -> dict[str, int]:
        """Release host-side decode graphs, staged PLE handles, and sidecar hot rows (#546)."""
        return self.language_model.model.clear_host_caches()

    def commit_verified_window(
        self,
        cache,
        snapshot_states,
        *,
        keep_tokens: int,
        verified_tokens: int,
        committed_tokens: int | None = None,
        defer_gdn: bool = False,
    ) -> bool:
        return self.language_model.model.commit_verified_window(
            cache,
            snapshot_states,
            keep_tokens=keep_tokens,
            verified_tokens=verified_tokens,
            committed_tokens=committed_tokens,
            defer_gdn=defer_gdn,
        )

    # -- weight plumbing ---------------------------------------------------

    _HF_NORM_SHIFT_SUFFIXES = (
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".hc_norm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    )

    def sanitize(self, weights):
        # Raw-HF discriminator: unconverted checkpoints carry HF conv layout
        # ([ch, 1, k]) and the model.language_model prefix.
        raw = any(
            k.endswith("conv1d.weight") and v.shape[-1] != 1 for k, v in weights.items()
        ) or any(k.startswith("model.language_model.") for k in weights)

        out = {}
        stacked: dict[str, dict[int, mx.array]] = {}
        packed_experts: dict[str, dict[str, mx.array]] = {}
        for k, v in weights.items():
            if k.startswith("model.visual.") or k.startswith("vision_tower."):
                continue
            if k.startswith(("mtp.", "language_model.mtp.", "model.mtp.")):
                continue
            if k.startswith("model.language_model."):
                k = k.replace("model.language_model.", "language_model.model.", 1)
            elif k == "lm_head.weight":
                k = "language_model.lm_head.weight"
            elif not k.startswith("language_model."):
                k = "language_model." + k

            if raw:
                # numbered per-expert tensors -> stacked switch_mlp
                if ".mlp.experts." in k and ".weight" in k and "scale_inv" not in k:
                    prefix, rest = k.split(".mlp.experts.", 1)
                    idx_s, proj_rest = rest.split(".", 1)
                    proj = proj_rest.rsplit(".weight", 1)[0]
                    dest = f"{prefix}.mlp.switch_mlp.{proj}.weight"
                    stacked.setdefault(dest, {})[int(idx_s)] = v
                    continue
                if ".mlp.experts.gate_up_proj" in k or ".mlp.experts.down_proj" in k:
                    # Collect (gate_up_proj, down_proj) pairs per layer so the
                    # non-square member uniquely determines orientation even
                    # when H == 2*I or H == I makes one member square.
                    prefix = k.split(".mlp.experts.", 1)[0]
                    kind = "gate_up" if k.endswith("gate_up_proj") else "down"
                    packed_experts.setdefault(prefix, {})[kind] = v
                    continue
                if k.endswith("ple.conv1d.weight"):
                    out[k.replace("ple.conv1d.weight", "ple.conv_weight")] = v.moveaxis(2, 1)
                    continue
                if k.endswith("linear_attn.conv1d.weight") and v.shape[-1] != 1:
                    v = v.moveaxis(2, 1)
                if v.ndim == 1 and any(k.endswith(s) for s in self._HF_NORM_SHIFT_SUFFIXES):
                    v = v + 1.0
            else:
                if k.endswith("ple.conv1d.weight"):
                    k = k.replace("ple.conv1d.weight", "ple.conv_weight")

            out[k] = v

        args = self.language_model.args
        for prefix, pair in packed_experts.items():
            gu = pair.get("gate_up")
            dn = pair.get("down")
            layout = self._resolve_packed_expert_layout(
                gu,
                dn,
                hidden_size=args.hidden_size,
                intermediate_size=args.moe_intermediate_size,
                explicit_layout=getattr(args, "expert_layout", None),
            )
            if gu is not None:
                if layout == "bmm_transposed":
                    gate, up = mx.split(gu, 2, axis=-1)
                    gate = gate.swapaxes(1, 2)
                    up = up.swapaxes(1, 2)
                else:
                    gate, up = mx.split(gu, 2, axis=1)
                out[f"{prefix}.mlp.switch_mlp.gate_proj.weight"] = gate
                out[f"{prefix}.mlp.switch_mlp.up_proj.weight"] = up
            if dn is not None:
                if layout == "bmm_transposed":
                    dn = dn.swapaxes(1, 2)
                out[f"{prefix}.mlp.switch_mlp.down_proj.weight"] = dn

        for dest, parts in stacked.items():
            out[dest] = mx.stack([parts[i] for i in range(len(parts))])

        had_cfg = getattr(self.args, "hadamard", None) or getattr(self.language_model.args, "hadamard", None)
        skip_hadamard_fuse = False
        is_lut4_had = isinstance(had_cfg, dict) and had_cfg.get("mode") == "lut4_lm"
        if (
            not is_lut4_had
            and isinstance(had_cfg, dict)
            and had_cfg.get("enabled")
            and had_cfg.get("modules")
        ):
            from mtplx.quant_hadamard import has_active_hadamard_modules

            skip_hadamard_fuse = has_active_hadamard_modules(had_cfg)
        if not skip_hadamard_fuse:
            out = _fuse_gate_up_sanitize(self, out)
            out = _fuse_gdn_in_proj_sanitize(self, out)
            out = _fuse_qsa_qkv_sanitize(self, out)
        lut4_sw = _install_lut4_switch_linears(self, out)
        if lut4_sw:
            print(f"[qwen4_exp] sanitize installed Lut4SwitchLinear: {lut4_sw} modules", flush=True)
        if self.expert_stream is not None:
            self._keep_slots_for_experts(out)

        # The 51B table never loads as a parameter; sidecar rows are gathered
        # lazily. Materialized shard concat is only accepted for tiny test
        # configs (parity harnesses) where the table actually fits. Group by
        # exact per-layer target prefix so multi-PLE models never collide on
        # shard_0..shard_N across layers.
        table_keys = [k for k in out if ".ngram_embedding.shard_" in k]
        if table_keys:
            tree_param_keys = set(_tree_keys(self))
            per_target: dict[str, dict[int, mx.array]] = {}
            for k in table_keys:
                base, rest = k.rsplit(".shard_", 1)
                idx = int(rest.split(".", 1)[0])
                target_key = f"{base}.weight"
                per_target.setdefault(target_key, {})[idx] = out.pop(k)
            for target_key, shards in per_target.items():
                table = mx.concatenate([shards[i] for i in sorted(shards)], axis=0)
                if target_key not in tree_param_keys:
                    # Fallback for legacy single-PLE key prefixes.
                    fallback = next(
                        (
                            tk
                            for tk in tree_param_keys
                            if tk.endswith("ple.ple_embedding.ngram_embedding.weight")
                            and tk not in out
                        ),
                        None,
                    )
                    if fallback is None:
                        continue
                    target_key = fallback
                want = _tree_get(self, target_key).shape[0]
                if table.shape[0] < want:
                    pad = mx.zeros(
                        (want - table.shape[0], table.shape[1]), dtype=table.dtype
                    )
                    table = mx.concatenate([table, pad], axis=0)
                out[target_key] = table

        return out

    def _keep_slots_for_experts(self, weights: dict[str, mx.array]) -> None:
        """Give every layer its slots in place of its experts, whose weights nobody has read yet."""

        from mlx_lm.models.switch_layers import SwitchLinear

        stream = self.expert_stream
        for index, layer in enumerate(stream.table.sublayers):
            block, own = self.language_model.model.layers[layer].mlp.switch_mlp, stream.own(index)
            block.stream = stream.layer(layer)
            down = ("down_proj.weight", "down_proj.scales", "down_proj.biases")
            for name, slots in zip(("gu_weight", "gu_scales", "gu_biases", *down), own):
                weights[f"language_model.model.layers.{layer}.mlp.switch_mlp.{name}"] = slots
            block.gu_weight, block.gu_scales, block.gu_biases = own[:3]
            hidden, inner = own[3].shape[1], block.gu_weight.shape[1] // 2
            block.down_proj = SwitchLinear(inner, hidden, own[3].shape[0], bias=False)  # quantized with the others
        layers = [self.language_model.model.layers[layer] for layer in stream.table.sublayers]
        for layer, after in zip(layers, layers[1:]):
            if None not in (layer.mlp.switch_mlp.stream, after.mlp.switch_mlp.stream):
                layer.mlp.switch_mlp.stream.after = after
        # Pinned with the weights: recorded rounds bind them.
        self.expert_mailbox = weights["expert_mailbox"] = stream.bank.mailbox
        self.expert_nobody = weights["expert_nobody"] = stream.nobody

    @property
    def cast_predicate(self):
        def predicate(path: str) -> bool:
            if path.endswith("A_log"):
                return False
            if "ngram" in path or path.endswith("layer_multipliers"):
                return False
            return True

        return predicate

    @property
    def quant_predicate(self):
        """Convert-time recipe (Optimized Speed): 4-bit/g32 base; 8-bit/g64
        embeddings, lm_head, GDN out_proj, router gates, shared expert and the
        QSA indexer projection; the structural small stuff stays bf16."""

        def predicate(path: str, module) -> Union[bool, dict]:
            if not hasattr(module, "to_quantized"):
                return False
            eight = (
                "embed_tokens",
                "lm_head",
                "linear_attn.out_proj",
                "mlp.gate",
                "shared_expert_gate",
                "shared_expert.gate_proj",
                "shared_expert.up_proj",
                "shared_expert.down_proj",
                "indexer.index_qk_proj",
            )
            keep = (
                "input_mix_weight_down",
                "input_mix_weight_up",
                "block_inject_weight",
                "ple.key_proj",
                "ple.value_proj",
                "ngram_embedding",
            )
            if any(path.endswith(s) or s in path for s in keep):
                return False
            if any(path.endswith(s) for s in eight):
                return {"bits": 8, "group_size": 64}
            return True

        return predicate


def _sidecar_head_layers(tensors) -> Optional[int]:
    """How many decoder layers an MTP sidecar's tensor names describe."""

    indices = {
        int(match.group(1))
        for match in (re.match(r"mtp\.layers\.(\d+)\.", name) for name in tensors)
        if match
    }
    return max(indices) + 1 if indices else None


def _tree_keys(module: nn.Module):
    from mlx.utils import tree_flatten

    return [k for k, _ in tree_flatten(module.parameters())]


def _tree_get(module: nn.Module, dotted: str):
    from mlx.utils import tree_flatten

    for k, v in tree_flatten(module.parameters()):
        if k == dotted:
            return v
    raise KeyError(dotted)


def is_qwen4_exp_mtp_config(config: dict) -> bool:
    """Does this artifact belong to the Qwen4 / Qwen4 MoE / Flash-Next family?

    Weight presence (external sidecar or embedded ``mtp.*`` tensors) is
    decided by :meth:`Model.attach_mtp` at inject time.
    """
    from mtplx.backends import signature

    return signature.is_qwen4(config)


def inject_qwen4_exp_mtp_support(
    model,
    path=None,
    config: dict | None = None,
    contract=None,
) -> bool:
    """Enable the speculative lane on an already-loaded Flash-Next model.

    Nothing to graft: :meth:`Model.attach_mtp` builds the head from the
    pack's self-describing ``mtp.safetensors`` (per-module quant inferred
    from packed shapes) and publishes it on ``language_model`` where
    ``mtplx.mtp_patch.validate_mtp_support`` looks. Returns False for a
    pack that ships no head — the degrade-to-autoregressive signal.
    """
    if not is_qwen4_exp_mtp_config(config or {}):
        return False
    if path is None:
        return False
    attach = getattr(model, "attach_mtp", None)
    if not callable(attach):
        return False
    return bool(attach(path))


# Measuring instrument, off unless MTPLX_QWEN4_PREFILL_PROFILE=1 is set at
# load: per-component prefill wall time (mtplx/qwen4_prefill_profile.py).
if any(
    os.environ.get(_probe_env, "").strip().lower() in {"1", "true", "yes", "on"}
    for _probe_env in ("MTPLX_QWEN4_PREFILL_PROFILE", "MTPLX_QWEN4_EXPERT_OVERLAP_PROBE")
):
    from mtplx import qwen4_prefill_profile as _qwen4_prefill_profile

    _qwen4_prefill_profile.install()
