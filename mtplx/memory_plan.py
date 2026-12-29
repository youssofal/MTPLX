"""Machine-aware memory planning: commitments vs caches.

The one place that answers "what fits on this Mac". Issue #305 (2026-08)
showed the cost of not having it: five subsystems (Metal caps, session-bank
budget, per-session snapshot cap, dense-decode ceiling, context window)
each budgeted independently, nothing summed them, and a 48 GB Mac serving
the flagship walked itself to 61.8 GB resident ("129%"), deep swap, and
3-4 tok/s — while a 128 GB Mac with the identical config was fine.

The model:

* **Commitments** cannot be reclaimed without killing a request: model
  weights, and KV for the tokens a session has actually accumulated
  (worst case: the full context window).
* **Caches** are reclaimable in milliseconds: the session-bank RAM tier
  and the MLX allocator pool. They are allowed to take *all* the memory
  commitments don't currently need — precisely because the pressure
  guard (server-side) can seize it back the moment live KV grows.

So the plan is deliberately aggressive-with-a-net, not conservative:
zero throttling and a full-size warm cache while memory is free, and a
dynamic bank ceiling that yields (to the SSD tier, not to oblivion) as a
long-context request's KV actually materializes. Speed on every RAM
tier, no swap-death on any.

Pure arithmetic only. No MLX import, no subprocess, no mtplx imports —
``engine_session`` and the server both import this module, and the
numbers must be computable in tests without a model or a GPU.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

GIB = 1024**3

# DFlash2 / block drafter resident pricing (weights + ring KV + workspace).
BLOCK_DRAFTER_RING_KV_BYTES = 64 * 1024 * 1024
BLOCK_DRAFTER_DEFAULT_BYTES_BY_FAMILY: dict[str, int] = {
    "qwen4_moe": int(0.85 * GIB),
    "qwen4_moe_text": int(0.85 * GIB),
    "nemochonk": int(1.85 * GIB),
    "nemochonk_text": int(1.85 * GIB),
    "nemochonk_mtp": int(1.85 * GIB),
    "mistral_large5": int(1.85 * GIB),
    "mistral_large5_text": int(1.85 * GIB),
    "inkling2_loop": int(1.0 * GIB),
    "inkling2_loop_text": int(1.0 * GIB),
    "inkling2": int(1.0 * GIB),
    "inkling": int(1.0 * GIB),
    "qwen3_8": int(1.25 * GIB),
    "qwen3_8_27b": int(1.25 * GIB),
}
DEFAULT_BLOCK_DRAFTER_BYTES = int(0.85 * GIB)

_DRAFTER_REVISION_MARKERS: frozenset[str] = frozenset(
    {
        "mtplx_block_drafter_version",
        "draft_block_causal_version",
        "last_write_refine_version",
        "selected_prefix_bridge.independent_write_version",
        "selected_prefix_bridge.terminal_disabled_version",
    }
)


def default_block_drafter_quant_bits(family: str) -> int | None:
    """Shared default on-the-fly quantization bits for unquantized block drafters.

    Mistral 5 Nano (``nemochonk*`` / ``mistral_large5*``) keeps BF16 weights by
    default (``None``) so on-the-fly Q4 quantization never degrades acceptance;
    Inkling defaults to 8-bit; other families default to 4-bit.
    """
    norm = str(family or "").strip().lower().replace("-", "_")
    if norm.startswith(("nemochonk", "mistral_large5")):
        return None
    if norm.startswith("inkling"):
        return 8
    return 4


def parse_memory_limit_bytes(raw: str | None) -> int | None:
    """Parse ``MTPLX_MEMORY_LIMIT_BYTES`` (plain integer bytes or TiB/GiB/MiB/KiB suffix)."""

    if not raw:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text.isdigit():
        val = int(text)
        return val if val > 0 else None
    for suffix, mult in (
        ("tib", 1024**4),
        ("tb", 1024**4),
        ("t", 1024**4),
        ("gib", 1024**3),
        ("gb", 1024**3),
        ("g", 1024**3),
        ("mib", 1024**2),
        ("mb", 1024**2),
        ("m", 1024**2),
        ("kib", 1024),
        ("kb", 1024),
        ("k", 1024),
    ):
        if text.endswith(suffix):
            try:
                val = int(float(text[: -len(suffix)].strip()) * mult)
                return val if val > 0 else None
            except ValueError:
                return None
    return None

# The server's Metal memory-limit default (_apply_metal_memory_caps reads
# usable_engine_bytes): min(ram, max(8 GiB, 75% of ram), 192 GiB), and from
# 128 GB up at most ram - 38 GiB. Everything the engine allocates
# through MLX (weights, KV, bank snapshots, transients) lives under that
# allocator bound, so it is the honest "usable" envelope; macOS, other apps,
# and the Python side of the process live in the remaining 25%.
ENGINE_RAM_FRACTION = 0.75
ENGINE_RAM_FLOOR_BYTES = 8 * GIB
ENGINE_RAM_CAP_BYTES = 192 * GIB
AUTO_ENGINE_MAX_BYTES = ENGINE_RAM_CAP_BYTES
# Option B policy switch for raised iogpu.wired_limit_mb (>75% RAM) on
# >=128 GiB desktops, activated after the loaded-desktop replay passed vs the
# 90 GiB control. Untouched macOS wired limits still stay at 90/144/192 GiB.
DEFAULT_ALLOW_RAISED_WIRED_UPLIFT: bool = True
_MEMORY_LIMIT_MAX_TOKENS = frozenset({"max", "all"})
_HIGH_MEMORY_BANK_THRESHOLD_BYTES = 96 * GIB
_HIGH_MEMORY_BANK_MIN_ENTRIES = 64
_DEFAULT_BANK_MIN_ENTRIES = 24


def raised_wired_uplift_enabled(
    allow_raised_wired_uplift: bool | None = None,
) -> bool:
    """Whether Option B raised-wired uplift (>75% wire on >=128 GiB) is active."""
    if allow_raised_wired_uplift is not None:
        return bool(allow_raised_wired_uplift)
    raw = os.environ.get("MTPLX_ALLOW_RAISED_WIRED_UPLIFT")
    if raw is not None:
        norm = str(raw).strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    return bool(DEFAULT_ALLOW_RAISED_WIRED_UPLIFT)


def resolve_explicit_memory_limit(
    raw: str | int | None,
    *,
    total_ram_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
) -> tuple[int | None, bool]:
    """Resolve an explicit ``--memory-limit`` / ``MTPLX_MEMORY_LIMIT_BYTES`` input.

    Returns ``(explicit_limit_bytes, headless_max)`` without raising:
    * ``None`` / empty / invalid -> ``(None, False)``
    * ``"max"`` / ``"all"`` -> ``(max_engine_bytes(...) or None, True)``
    * positive int or byte-size string -> ``(bytes, False)``
    """
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, False
    if isinstance(raw, int):
        return (int(raw), False) if raw > 0 else (None, False)
    text = str(raw).strip()
    if not text:
        return None, False
    if text.lower() in _MEMORY_LIMIT_MAX_TOKENS:
        if total_ram_bytes is not None and int(total_ram_bytes) > 0:
            return (
                max_engine_bytes(
                    int(total_ram_bytes),
                    wired_limit_bytes=wired_limit_bytes,
                    allow_raised_wired_uplift=allow_raised_wired_uplift,
                ),
                True,
            )
        return None, True
    parsed = parse_memory_limit_bytes(text)
    if parsed is not None and parsed > 0:
        return int(parsed), False
    return None, False


def recommended_session_bank_max_entries(
    total_ram_bytes: int | None = None,
    *,
    max_lanes: int = 1,
) -> int:
    """Automatic SessionBank entry cap aligned with concurrent lane capacity.

    High-memory seats (>=96 GiB) scale to at least ``max(64, 3 * max_lanes)``;
    smaller seats scale to at least ``max(24, 3 * max_lanes)`` (never hard-capped
    at 6 or 32 by launcher presets). Byte budgets remain the primary memory guard.
    """
    lanes = max(1, int(max_lanes))
    total = (
        detect_total_ram_bytes()
        if total_ram_bytes is None
        else int(total_ram_bytes)
    )
    if total is not None and total >= _HIGH_MEMORY_BANK_THRESHOLD_BYTES:
        return max(_HIGH_MEMORY_BANK_MIN_ENTRIES, 3 * lanes)
    return max(_DEFAULT_BANK_MIN_ENTRIES, 3 * lanes)
# A desktop keeps other apps open beside the engine. On a 128 GB Mac with
# 16 GB of other apps, the 75% rule (a 96 GiB limit) left too little outside
# the engine for a compaction-size prefill: the guard kept the Mac alive by
# refusing it with a 507, while at 90 GiB the same request was served with the
# Mac safe (09-27 final-guard receipts, founder decision G5 on 09-29). From
# 128 GB up the default therefore leaves at least this much outside the
# allocator; at 192 GB and up the 75% rule already leaves more, and Macs under
# 128 GB keep the 75% rule until a desktop receipt says otherwise. A headless
# server chooses ``--memory-limit max`` instead (issue #548).
DESKTOP_HEADROOM_BYTES = 38 * GIB
DESKTOP_HEADROOM_MIN_RAM_BYTES = 128 * GIB

# Decode/prefill working memory that is neither weights, KV, nor bank:
# graphbank compiled buffers, logits_keep tail, draft-head activations,
# chunked-prefill scratch, allocator fragmentation. Anchored on the
# Sustained-mode receipt (27.5 GB peak at 32k on the 128 GB M5 Max:
# ~15.9 GiB weights + ~2.1 GiB KV + a few GiB bank leaves ~3 GiB residual).
RUNTIME_TRANSIENTS_BYTES = 3 * GIB
# AR-only (no MTP draft head, no block drafter, no QSA indexer) non-Laguna
# packs carry neither draft-head activations nor compiled multi-token verify
# buffers (~1 GiB of the 3 GiB MTP reserve). Charging the full 3 GiB MTP
# reserve plus the 1 GiB bank floor falsely refused 14.1 GiB 3-bit MoE packs
# on 24 GB Macs (issue #611: 14.14 + 3.0 + 1.0 + 0.08 = 18.22 > 18.0 GiB).
AR_ONLY_RUNTIME_TRANSIENTS_BYTES = 2 * GIB
# What Qwen4-35B takes beside its weights, its drafter and the chat on a 36 GB Mac, which keeps 512 MiB of spare
# buffers: 1.3 GiB at most on an M5's path and 1.9 on an M4's (a new prompt of 60,000 tokens, 29 December 2026).
# A larger Mac keeps more spare buffers; a smaller one was not measured.
QWEN4_35B_36GB_TRANSIENTS_BYTES = 5 * GIB // 2
# Cap on the observed-spike reserve (transient_reserve_bytes): one
# pathological turn must not shrink the bank to its floor forever.
TRANSIENT_RESERVE_CAP_BYTES = 16 * GIB

# Session-bank clamps. The 48 GiB cap is the founder ruling of 2026-07-05
# (after the 55 GB in-flight climb on a 128 GB Mac); the 1 GiB floor is the
# point below which the bank is pure churn. Kept numerically identical to
# engine_session's legacy constants on purpose — the 128 GB resolution must
# not move by a byte.
BANK_FLOOR_BYTES = 1 * GIB
BANK_CAP_BYTES = 48 * GIB

# Margin over RUNTIME_TRANSIENTS_BYTES that the tight-machine admission
# (below) charges instead of the bank floor. Measured 2026-09-21 on the
# Bonsai 2 27B pack (8.23 GiB weights, MTP head and vision weights resident)
# under the 16, 18 and 24 GiB class budgets: the text-decode peak sat 3.056
# to 3.075 GiB above weights plus dense KV in every completed row (4K, 8K
# and 16K prompts, with and without a 1K decode), i.e. the 3 GiB constant
# plus at most 77 MiB. 256 MiB is a bit over three times that excess. One
# pack's text decode is the whole evidence, so the admission is offered only
# to packs no heavier than that one, or to a pack that stamps its own
# measurement (``measured_on_tight_machine``).
TIGHT_MACHINE_MARGIN_BYTES = 256 * 1024 * 1024
# Bonsai 2 27B's resident weights (model + MTP files), the measured pack.
TIGHT_MACHINE_MAX_WEIGHTS_BYTES = 8_834_412_216

# Context windows resolve on 4096-token blocks (the cold tier's restore
# granularity); the floor is one block. Below one block the model simply
# does not fit the machine and the plan says so instead of inventing a
# window.
CONTEXT_ALIGN_TOKENS = 4096
CONTEXT_FLOOR_TOKENS = 4096

# The Qwen3.8-Flash-Next n-gram sidecar (ngram-table.safetensors, ~30 GiB)
# streams from SSD on every Mac: row gathers read numpy memmaps over the
# file, so only touched pages ever become resident, they are clean
# file-backed pages, and macOS reclaims them under pressure. NOT a
# commitment. Counting it as weights anyway was a real shipped-defect chain
# (2026-08-28): a 128G Mac planned ~99G of "weights", printed MODEL DOES NOT
# FIT, and shrank both the context window and the session bank by 30G —
# while the engine actually served fine at ~69G resident.
NGRAM_TABLE_FILENAME = "ngram-table.safetensors"

# Dense-attention KV bytes per token for the flagship geometry
# (16 full-attention layers x K+V x 4 KV heads x head_dim 256 x bf16
# = 65,536). generation._dense_decode_max_context reads the same default
# from MTPLX_DENSE_KV_BYTES_PER_TOKEN; callers pass the resolved value so
# the two never drift.
DEFAULT_DENSE_KV_BYTES_PER_TOKEN = 65536

# Paged-KV quantization shrinks stored KV bytes. Group-64 affine packing:
# q8 = (64 x 1 B + scale/zero) / (64 x 2 B) ~ 0.53, q4 ~ 0.28. Planned a
# shade high so quant metadata and partial-group padding never flip a
# fits/doesn't verdict optimistically.
KV_QUANT_BYTE_FACTOR = {"off": 1.0, "q8": 0.55, "q4": 0.30}

# Immutable ComputeMode KV scaling factors (C1 / P1-15 / H7):
# - lossless: full BF16/FP16 KV (1.0x)
# - smode_std / rot_int8: tiered rotated INT8 KV + scale metadata + recent BF16 tail (0.55x)
# - smode_extreme / rot_k5v4: tiered rotated sub-8-bit KV (312 B / 1024 B = 0.305x +
#   page/tail overhead -> 0.34x conservative)
COMPUTE_MODE_KV_FACTOR: dict[str, float] = {
    "lossless": 1.0,
    "smode_std": 0.55,
    "smode_extreme": 0.34,
}

# Direct S-Mode KV storage mode byte factors (shared by Dense/Full-KV and QSA
# sparse-attention families under S-Mode compressed KV storage).
KV_MODE_BYTE_FACTOR: dict[str, float] = {
    "lossless": 1.0,
    "rot_int8": COMPUTE_MODE_KV_FACTOR["smode_std"],
    "rot_k5v4": COMPUTE_MODE_KV_FACTOR["smode_extreme"],
    # Symmetric INT8 QSA KV (D=256: 256 int8 + 4B fp32 scale vs 512B BF16 = 260/512).
    "qsa_sym_int8": 260.0 / 512.0,
}

# Safe OS/driver headroom floors for physical admission:
# NEVER compute ceiling as ``total_ram - total_ram / 16`` (which leaves only
# 1 GiB on a 16 GiB Mac or 0.5 GiB on an 8 GiB Mac).
OS_HEADROOM_FLOOR_8G_BYTES = 2 * GIB
OS_HEADROOM_FLOOR_16G_BYTES = 4 * GIB
OS_HEADROOM_FLOOR_32G_BYTES = 4 * GIB

# Default page size for ordinary pre-reserved paged KV buffers (macOS 14-27 baseline).
DEFAULT_KV_PAGE_SIZE_TOKENS = 256
MAX_CONCURRENT_LANES = 64

# Per-model_type explicit defaults for Qwen4 / Qwen4-MoE / Flash-Next.
# HF ``save_pretrained`` omits fields equal to class defaults; pricing QSA without these defaults would omit both
# indexer aux state and QSA prefill transients on released Qwen4 checkpoints.
_QWEN4_FAMILY_DEFAULTS: dict[str, dict[str, Any]] = {
    "qwen4_exp": {
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": True,
    },
    "qwen4_exp_text": {
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": True,
    },
    "qwen4": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 16,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": False,
    },
    "qwen4_text": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 16,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": False,
    },
    "qwen4_moe": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": False,
    },
    "qwen4_moe_text": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "has_mtp_default": False,
    },
}


def normalize_compute_mode(compute_mode: Any) -> str:
    """Normalize a ComputeMode enum, SModeProfile, mapping, or wire string to lossless/smode_std/smode_extreme."""
    if compute_mode is None:
        return "lossless"
    if isinstance(compute_mode, Mapping):
        if "compute_mode" in compute_mode:
            return normalize_compute_mode(compute_mode.get("compute_mode"))
        return "lossless"
    nested = getattr(compute_mode, "compute_mode", None)
    if nested is not None and nested is not compute_mode:
        return normalize_compute_mode(nested)
    wire = getattr(compute_mode, "wire_name", None)
    if isinstance(wire, str) and wire in COMPUTE_MODE_KV_FACTOR:
        return wire
    raw = str(compute_mode).strip().lower().replace("-", "_")
    aliases = {
        "lossless": "lossless",
        "off": "lossless",
        "exact": "lossless",
        "smode_std": "smode_std",
        "smode_standard": "smode_std",
        "standard": "smode_std",
        "smode": "smode_std",
        "smode_extreme": "smode_extreme",
        "extreme": "smode_extreme",
    }
    if raw in aliases:
        return aliases[raw]
    return "lossless"


def normalize_kv_mode(kv_mode: Any) -> str | None:
    """Normalize an S-Mode kv_mode, KvLayout, SModeProfile, or mapping to lossless/rot_int8/rot_k5v4, or None."""
    if kv_mode is None:
        return None
    if isinstance(kv_mode, Mapping):
        if "kv_mode" in kv_mode:
            return normalize_kv_mode(kv_mode.get("kv_mode"))
        return None
    nested = getattr(kv_mode, "kv_mode", None)
    if nested is not None and nested is not kv_mode:
        return normalize_kv_mode(nested)
    wire = getattr(kv_mode, "wire_name", None)
    raw = (
        wire if isinstance(wire, str) else str(kv_mode)
    ).strip().lower().replace("-", "_")
    aliases = {
        "lossless": "lossless",
        "off": "lossless",
        "token_major": "lossless",
        "dim_major_v": "lossless",
        "rot_int8": "rot_int8",
        "tiered_rot8": "rot_int8",
        "rot8": "rot_int8",
        "rot_k5v4": "rot_k5v4",
        "tiered_rot_k5v4": "rot_k5v4",
        "tiered_rot_k4v4": "rot_k5v4",
        "k5v4": "rot_k5v4",
        "qsa_sym_int8": "qsa_sym_int8",
        "qsa_int8": "qsa_sym_int8",
        "sym_int8": "qsa_sym_int8",
    }
    return aliases.get(raw)


def _extract_kv_quant_runtime_enabled(obj: Any) -> bool | None:
    """Return explicit ``kv_quant_runtime_enabled`` bool from a profile object or mapping, else None."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        val = obj.get("kv_quant_runtime_enabled")
        return None if val is None else bool(val)
    if hasattr(obj, "kv_quant_runtime_enabled"):
        val = getattr(obj, "kv_quant_runtime_enabled")
        return None if val is None else bool(val)
    return None


def _runtime_kv_quant_disabled(obj: Any) -> bool:
    """True when ``obj`` is an SModeProfile or mapping with ``kv_quant_runtime_enabled=False``."""
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        return obj.get("kv_quant_runtime_enabled") is False
    return (
        hasattr(obj, "kv_quant_runtime_enabled")
        and not bool(getattr(obj, "kv_quant_runtime_enabled"))
    )


def _env_smode_kv_quant_disabled() -> bool:
    """True when MTPLX_SMODE_KV_QUANT explicitly disables S-Mode KV quantization."""
    raw = str(os.environ.get("MTPLX_SMODE_KV_QUANT") or "").strip().lower()
    return raw in {"0", "false", "no", "off", "disabled", "none"}


def _resolve_effective_kv_mode(compute_mode: Any, kv_mode: Any = None) -> str:
    """Resolve the effective KV storage mode from ``compute_mode`` and optional ``kv_mode``."""
    if kv_mode is not None:
        if _runtime_kv_quant_disabled(kv_mode):
            return "lossless"
        explicit_kv = normalize_kv_mode(kv_mode)
        if explicit_kv is not None:
            return explicit_kv
    elif _runtime_kv_quant_disabled(compute_mode):
        return "lossless"
    elif isinstance(compute_mode, Mapping) and "kv_mode" in compute_mode:
        explicit_kv = normalize_kv_mode(compute_mode.get("kv_mode"))
        if explicit_kv is not None:
            return explicit_kv
    elif hasattr(compute_mode, "kv_mode"):
        explicit_kv = normalize_kv_mode(getattr(compute_mode, "kv_mode", None))
        if explicit_kv is not None:
            return explicit_kv
    elif _env_smode_kv_quant_disabled():
        return "lossless"
    mode = normalize_compute_mode(compute_mode)
    if mode == "smode_std":
        return "rot_int8"
    if mode == "smode_extreme":
        return "rot_k5v4"
    return "lossless"


def kv_byte_factor_for_mode(
    compute_mode: Any = "lossless",
    *,
    kv_quantization: str = "off",
    kv_mode: Any = None,
) -> float:
    """Resolve effective KV byte factor for a ComputeMode, S-Mode kv_mode, and legacy kv_quantization."""
    explicit_kv: str | None
    if kv_mode is not None:
        explicit_kv = (
            "lossless"
            if _runtime_kv_quant_disabled(kv_mode)
            else normalize_kv_mode(kv_mode)
        )
    elif _runtime_kv_quant_disabled(compute_mode):
        explicit_kv = "lossless"
    elif isinstance(compute_mode, Mapping) and "kv_mode" in compute_mode:
        explicit_kv = normalize_kv_mode(compute_mode.get("kv_mode"))
    elif hasattr(compute_mode, "kv_mode"):
        explicit_kv = normalize_kv_mode(getattr(compute_mode, "kv_mode", None))
    elif _env_smode_kv_quant_disabled():
        explicit_kv = "lossless"
    else:
        explicit_kv = None
    mode = normalize_compute_mode(compute_mode)
    if explicit_kv is not None:
        if explicit_kv != "lossless":
            return KV_MODE_BYTE_FACTOR[explicit_kv]
        if mode != "lossless":
            return 1.0
    elif mode != "lossless":
        return COMPUTE_MODE_KV_FACTOR[mode]
    quant = str(kv_quantization or "off").strip().lower() or "off"
    return KV_QUANT_BYTE_FACTOR.get(quant, 1.0)


def _model_type_from_config(config: dict | None) -> str:
    if not isinstance(config, dict):
        return ""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for src in (text, config):
        mt = src.get("model_type")
        if isinstance(mt, str) and mt.strip():
            return mt.strip().lower()
    return ""


def _resolved_text_config(config: dict | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return ``(effective_text_dict, family_defaults)`` filling omitted Qwen4 HF defaults."""
    if not isinstance(config, dict):
        return {}, None
    raw_text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    model_type = _model_type_from_config(config)
    defaults = _QWEN4_FAMILY_DEFAULTS.get(model_type)
    if defaults is None:
        return dict(raw_text), None
    merged = dict(defaults)
    for key, value in raw_text.items():
        if value is not None:
            merged[key] = value
        elif key in ("indexer_n_heads", "mtp", "mtp_num_hidden_layers"):
            # Explicit null clears optional blocks only if not an omitted default;
            # indexer_n_heads=None on Qwen4 falls back to class default, while 0 disables.
            if key != "indexer_n_heads":
                merged[key] = value
    return merged, defaults


_NEMOCHONK_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "nemochonk",
        "nemochonk_text",
        "nemochonk_mtp",
        "mistral_large5",
        "mistral_large5_text",
    }
)


def _is_nemochonk_config(config: dict | None) -> bool:
    """Pure-dict detector for Mistral 5 Nano (raw ``params.json`` or forged ``config.json``)."""
    if not isinstance(config, dict):
        return False
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for src in (text, config):
        mt = str(src.get("model_type") or "").strip().lower().replace("-", "_")
        if mt in _NEMOCHONK_MODEL_TYPES:
            return True
    for src in (text, config):
        if (
            isinstance(src.get("gdp"), dict)
            and isinstance(src.get("dsa"), dict)
            and isinstance(src.get("hybrid_layer_pattern"), str)
            and src.get("hybrid_layer_pattern")
        ):
            return True
    return False


def _nemochonk_geometry(config: dict | None) -> dict[str, int | bool] | None:
    """Exact Mistral 5 Nano KV + GDP H=3 state + 1L d=3 MTP geometry from config dict."""
    if not _is_nemochonk_config(config):
        return None
    assert isinstance(config, dict)
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    pattern = str(
        text.get("hybrid_layer_pattern") or config.get("hybrid_layer_pattern") or ""
    )
    if pattern:
        n_gdp = pattern.count("M")
        n_dsa = pattern.count("*")
    else:
        n_gdp = 32
        n_dsa = 8
    head_dim = int(text.get("head_dim") or config.get("head_dim") or 256)
    n_kv_heads = int(
        text.get("n_kv_heads")
        or text.get("num_key_value_heads")
        or config.get("n_kv_heads")
        or config.get("num_key_value_heads")
        or 1
    )
    dsa = text.get("dsa") if isinstance(text.get("dsa"), dict) else (
        config.get("dsa") if isinstance(config.get("dsa"), dict) else {}
    )
    dsa_fp8_kv = bool(dsa.get("fp8_kv_cache", True))
    dsa_fp8_idx = bool(dsa.get("fp8_indexer", True))
    dsa_idx_dim = int(dsa.get("head_dim") or 128)

    gdp = text.get("gdp") if isinstance(text.get("gdp"), dict) else (
        config.get("gdp") if isinstance(config.get("gdp"), dict) else {}
    )
    n_qk_heads = int(gdp.get("n_qk_heads") or 24)
    n_v_heads = int(gdp.get("n_v_heads") or 24)
    qk_head_dim = int(gdp.get("qk_head_dim") or 128)
    v_head_dim = int(gdp.get("v_head_dim") or 64)
    conv_k = max(1, int(gdp.get("conv_kernel_size") or 4))
    num_householder = max(1, int(gdp.get("num_householder") or 3))

    mtp_cfg = text.get("mtp") if isinstance(text.get("mtp"), dict) else (
        config.get("mtp") if isinstance(config.get("mtp"), dict) else None
    )
    raw_top_mtp = text.get("mtp_num_layers", config.get("mtp_num_layers"))
    if mtp_cfg is None:
        mtp_layers = max(0, int(raw_top_mtp or 0))
        mtp_fp8_kv = bool(
            text.get("mtp_dsa_fp8_kv_cache", config.get("mtp_dsa_fp8_kv_cache", False))
        )
        mtp_fp8_idx = bool(
            text.get("mtp_dsa_fp8_indexer", config.get("mtp_dsa_fp8_indexer", True))
        )
        mtp_idx_dim = int(
            text.get("mtp_dsa_index_head_dim")
            or config.get("mtp_dsa_index_head_dim")
            or dsa_idx_dim
        )
    else:
        raw_mtp_layers = (
            raw_top_mtp
            if raw_top_mtp is not None
            else (
                mtp_cfg.get("n_layers")
                if mtp_cfg.get("n_layers") is not None
                else (
                    mtp_cfg.get("num_hidden_layers")
                    if mtp_cfg.get("num_hidden_layers") is not None
                    else (
                        mtp_cfg.get("num_layers")
                        if mtp_cfg.get("num_layers") is not None
                        else 1
                    )
                )
            )
        )
        mtp_layers = max(0, int(raw_mtp_layers or 0))
        mtp_dsa = mtp_cfg.get("dsa") if isinstance(mtp_cfg.get("dsa"), dict) else {}
        mtp_fp8_kv = bool(mtp_dsa.get("fp8_kv_cache", False))
        mtp_fp8_idx = bool(mtp_dsa.get("fp8_indexer", True))
        mtp_idx_dim = int(mtp_dsa.get("head_dim") or dsa_idx_dim)

    return {
        "n_gdp": n_gdp,
        "n_dsa": n_dsa,
        "head_dim": head_dim,
        "n_kv_heads": n_kv_heads,
        "dsa_fp8_kv": dsa_fp8_kv,
        "dsa_fp8_idx": dsa_fp8_idx,
        "dsa_idx_dim": dsa_idx_dim,
        "n_qk_heads": n_qk_heads,
        "n_v_heads": n_v_heads,
        "qk_head_dim": qk_head_dim,
        "v_head_dim": v_head_dim,
        "conv_k": conv_k,
        "num_householder": num_householder,
        "mtp_layers": mtp_layers,
        "mtp_fp8_kv": mtp_fp8_kv,
        "mtp_fp8_idx": mtp_fp8_idx,
        "mtp_idx_dim": mtp_idx_dim,
    }


# -- Packs that keep part of their experts on the SSD -------------------------

# Room for the conversation comes before slots: this many tokens per GiB of
# engine budget (about 200K on a 64 GB Mac, 110K on a 36 GB Mac).
STREAM_TOKENS_PER_GIB = 4096
_MAC_MEMORY_GIB = (16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256)


class _StreamedFamily(NamedTuple):
    """What streaming a family's experts was measured to do."""

    # Fewest experts a layer may keep in memory on average, of 512.
    fewest: int
    # (experts per layer in memory; percent of the speed with all of them there).
    speed: tuple[tuple[int, int], ...]
    # Whether the engine may take everything outside the system reserve where that holds the whole
    # model (``engine_envelope_bytes``): a 96 GB Mac runs Flash-Next that way.
    heavy: bool = False
    # Room for the conversation, in tokens per GiB of engine budget, and what a prompt pass holds beyond
    # the plan's flat reserve.
    tokens_per_gib: int = STREAM_TOKENS_PER_GIB
    pass_bytes: int = 0


# Nano: with a quarter of its experts one round already waits for about 80 reads. An M5 Max held to
# 36, 48 and 64 GB wrote 30, 49 and 54 tokens a second with Bare Speed against 72 (26 Dec 2026, hot).
# The other packs lie between, by the reads their recorded picks cause. A slower chip waits for the
# SSD in a smaller part of its round and comes nearer to its full speed.
_NANO_STREAMED = _StreamedFamily(125, (
    (128, 40), (164, 45), (187, 50), (230, 60), (264, 65), (321, 70), (399, 75), (512, 100),
))
# Flash-Next on a 64 GB Mac: conversations up to 128K. A pass keeps 0.6 GiB of experts on their way through,
# and the admission gives way at 97% of the budget.
_FLASH_NEXT_STREAMED = _StreamedFamily(
    230, ((230, 35), (258, 40), (512, 100)), heavy=True, tokens_per_gib=2731, pass_bytes=2 * GIB)
# Its other packs, which nobody has measured from the SSD: all of it in memory, or refused.
_FLASH_NEXT_WHOLE = _StreamedFamily(512, ((512, 100),), heavy=True)


@dataclass(frozen=True)
class ExpertPlacement:
    """Where the experts of a pack that can be streamed live on this Mac.

    The one answer to "does it fit" for the loader, the server's plan, the model
    router and the pickers: ``memory`` (all of it), ``stream`` (``slots`` of each
    layer's ``experts`` stay in memory and the rest is read from the SSD as it is
    picked, ``mtplx.expert_stream``) or ``refuse``.
    """

    name: str
    mode: str
    slots: int
    experts: int
    pack_bytes: int
    resident_bytes: int
    smallest_mac_gib: int
    speed: tuple[tuple[int, int], ...]

    @property
    def streamed_bytes(self) -> int:
        return self.pack_bytes - self.resident_bytes

    @property
    def speed_percent(self) -> int:
        """About how fast it answers, of the speed with every expert in memory."""

        for (few, slow), (many, fast) in zip(self.speed, self.speed[1:]):
            if self.slots <= many:
                return 5 * round((slow + (fast - slow) * (self.slots - few) / (many - few)) / 5)
        return 100

    def describe(self) -> str:
        if self.mode == "refuse":
            return (
                f"This model needs a Mac with {self.smallest_mac_gib} GB of memory or more, "
                "so it was not loaded. Pick a smaller model."
            )
        if self.mode == "stream":
            return (
                f"This model is larger than this Mac's memory. {self.slots} of {self.experts} experts "
                "per layer stay in memory and the rest are read from the SSD as they are needed: "
                f"the same answers, at about {self.speed_percent}% of full speed"
            )
        return "The whole model fits in memory"


class _Experts(NamedTuple):
    """The experts of a pack that can be streamed."""

    name: str
    family: _StreamedFamily
    count: int  # in each layer
    slot_bytes: int  # of one more slot in every layer
    shortlist_bytes: int  # that a draft head keeps beside the weights
    fixed_bytes: int  # of every conversation


def _streamable_experts(config: dict | None) -> _Experts | None:
    if not isinstance(config, dict):
        return None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    fixed = int(gdn_state_bytes_from_config(config) or 0)
    if _is_nemochonk_config(config):
        moe = text.get("moe") if isinstance(text.get("moe"), dict) else {}
        layers = str(text.get("hybrid_layer_pattern") or "").count("E")
        # Two 4-bit matrices, one 8-bit scale for every 32 weights.
        matrix = int(moe.get("expert_hidden_dim") or 4096) * int(moe.get("expert_latent_dim") or 768)
        # The draft heads search one sign bit per weight of the output matrix first.
        fixed += int(text.get("vocab_size") or 0) * int(text.get("hidden_size") or text.get("dim") or 0) // 8
        shortlist = int(resolve_nemochonk_draft_head_layout(config, mtp_enabled=True).shared_shortlist_bytes or 0)
        slot = layers * 2 * (matrix // 2 + matrix // 32)
        return _Experts("Mistral 5 Nano", _NANO_STREAMED, int(moe.get("num_experts") or 512), slot, shortlist, fixed)
    if str(text.get("model_type") or "") not in {"qwen4_exp", "qwen4_exp_text"} or not text.get("num_experts"):
        return None
    layers, weights = int(text["num_hidden_layers"]), int(text["hidden_size"]) * int(text["moe_intermediate_size"])
    packing = config.get("quantization") if isinstance(config.get("quantization"), dict) else {}
    sizes = set()
    for layer in range(layers):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            kind = packing.get(f"language_model.model.layers.{layer}.mlp.switch_mlp.{projection}", packing)
            if not isinstance(kind, dict) or not kind.get("bits") or kind.get("mode", "affine") != "affine":
                return None
            # The weights, and a 16-bit scale and bias for every group.
            sizes.add((projection, weights * int(kind["bits"]) // 8 + weights // int(kind["group_size"]) * 4))
    if len(sizes) != 3:  # the reader takes experts of one size
        return None
    slot = layers * sum(size for _projection, size in sizes)
    # Bare Speed's experts: 4 bits in groups of 64.
    family = _FLASH_NEXT_STREAMED if slot == layers * 3 * weights * 9 // 16 else _FLASH_NEXT_WHOLE
    return _Experts("Qwen3.8-Flash-Next", family, int(text["num_experts"]), slot, 0, fixed)


def expert_placement(
    config: dict | None,
    pack_bytes: int | None,
    *,
    total_ram_bytes: int | None = None,
    memory_budget_bytes: int | None = None,
) -> ExpertPlacement | None:
    """Decide it from the pack's config and size; None for a pack that is never streamed."""

    found = _streamable_experts(config)
    if found is None or not pack_bytes:
        return None
    name, family, experts, per_slot, shortlist, fixed = found
    ram = effective_planning_ram_bytes(
        total_ram_bytes=total_ram_bytes, memory_budget_bytes=memory_budget_bytes
    )
    limit = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
    index = int(qsa_aux_bytes_per_token_from_config(config) or 0)
    per_token = (dense_kv_bytes_per_token_from_config(config) or DEFAULT_DENSE_KV_BYTES_PER_TOKEN) + (
        mtp_history_bytes_per_token_from_config(config) or 0
    ) + index

    def planned(ram_bytes: int | None, floor: int | None = None, **limits: Any) -> MemoryPlan:
        return plan_memory(
            total_ram_bytes=ram_bytes, model_weights_bytes=pack_bytes, kv_bytes_per_token=per_token,
            fixed_cache_bytes=fixed, coarse_draft_vocab_bytes=shortlist, resident_floor_bytes=floor, **limits,
        )

    def holds_all(ram_bytes: int | None, **limits: Any) -> bool:
        return family.heavy and planned(ram_bytes, pack_bytes + RUNTIME_TRANSIENTS_BYTES, **limits).model_fits

    limits = {"usable_bytes_override": limit, "usable_bytes_explicit": limit is not None}
    plan = planned(ram, **limits)
    whole = ExpertPlacement(name, "memory", experts, experts, pack_bytes, pack_bytes, 0, family.speed)
    if not plan.available or plan.model_fits or per_slot <= 0 or holds_all(ram, **limits):
        return whole
    rest = pack_bytes - experts * per_slot + family.pass_bytes

    def slots_in(usable: int) -> int:
        context = usable // GIB * family.tokens_per_gib * per_token
        room = usable - rest - shortlist - fixed - context - RUNTIME_TRANSIENTS_BYTES - BANK_FLOOR_BYTES
        return min(experts, max(0, room // per_slot))

    def budget_of(ram_bytes: int) -> int:
        usable = usable_engine_bytes(ram_bytes, wired_limit_bytes=0)
        # Below 36 GB macOS lets the GPU hold two thirds of memory, not three quarters.
        return min(usable, ram_bytes * 2 // 3) if ram_bytes < 36 * GIB else usable

    smallest = next(
        (size for size in _MAC_MEMORY_GIB
         if slots_in(budget_of(size * GIB)) >= family.fewest or holds_all(size * GIB, wired_limit_bytes=0)),
        _MAC_MEMORY_GIB[-1],
    )
    usable = plan.usable_bytes
    slots = slots_in(usable if limit is not None or plan.usable_source == "wired_limit" else min(usable, budget_of(ram)))
    if slots < family.fewest:
        return ExpertPlacement(name, "refuse", 0, experts, pack_bytes, pack_bytes, smallest, family.speed)
    return ExpertPlacement(name, "stream", slots, experts, pack_bytes, rest + slots * per_slot, smallest, family.speed)


def expert_placement_for_pack(path: Any, pack_bytes: int | None) -> ExpertPlacement | None:
    """``expert_placement`` for a pack folder (its ``config.json`` is read)."""

    try:
        config = json.loads((Path(str(path)).expanduser() / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return expert_placement(config, pack_bytes)


def _nemochonk_dsa_layer_bytes_per_token(
    *,
    n_kv_heads: int,
    head_dim: int,
    fp8_kv_cache: bool,
    idx_dim: int,
    fp8_indexer: bool,
) -> int:
    if fp8_kv_cache:
        kv_group = min(128, max(1, int(head_dim)))
        n_groups = (int(head_dim) + kv_group - 1) // kv_group
        kv_bytes = int(n_kv_heads) * 2 * (int(head_dim) + n_groups * 4)
    else:
        kv_bytes = int(n_kv_heads) * 2 * int(head_dim) * 2
    idx_bytes = (int(idx_dim) + 4) if fp8_indexer else (int(idx_dim) * 2)
    return kv_bytes + idx_bytes


def dense_kv_bytes_per_token_from_config(config: dict | None) -> int | None:
    """Derive dense-attention KV bytes/token from a model config.

    n_full_attention_layers x (K+V) x kv_heads x head_dim x 2 bytes (bf16).
    Reproduces the flagship constant exactly (16 x 2 x 4 x 256 x 2 = 65,536)
    and generalizes to hybrids with different attention geometry — e.g.
    qwen4_exp's 12 x 2 x 2 x 256 x 2 = 24,576, Mistral 5 Nano's 8 FP8 DSA
    layers (8 x (528 + 132) = 5,280 B/tok), and Qwen4 Dense/MoE even when
    HF ``save_pretrained`` omits class defaults. Returns None when the config
    doesn't say enough.
    """
    if not isinstance(config, dict):
        return None
    nano = _nemochonk_geometry(config)
    if nano is not None:
        n_dsa = int(nano["n_dsa"])
        if n_dsa <= 0:
            return None
        per_layer = _nemochonk_dsa_layer_bytes_per_token(
            n_kv_heads=int(nano["n_kv_heads"]),
            head_dim=int(nano["head_dim"]),
            fp8_kv_cache=bool(nano["dsa_fp8_kv"]),
            idx_dim=int(nano["dsa_idx_dim"]),
            fp8_indexer=bool(nano["dsa_fp8_idx"]),
        )
        return n_dsa * per_layer
    raw_text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    if config.get("model_type") == "inkling2_loop":
        from .models.inkling.layout import cache_footprint

        try:
            return cache_footprint(raw_text).full_bytes_per_token
        except (KeyError, TypeError, ValueError):
            return None
    text, _defaults = _resolved_text_config(config)
    layer_types = text.get("layer_types")
    n_full: int | None = None
    if isinstance(layer_types, list) and layer_types:
        n_full = sum(1 for t in layer_types if t != "linear_attention")
    else:
        n_layers = text.get("num_hidden_layers")
        interval = text.get("full_attention_interval")
        if isinstance(n_layers, int) and isinstance(interval, int) and interval > 0:
            n_full = n_layers // interval
        elif isinstance(n_layers, int):
            n_full = n_layers  # pure-attention families
    kv_heads = text.get("num_key_value_heads")
    head_dim = text.get("head_dim")
    if head_dim is None and isinstance(text.get("hidden_size"), int) and isinstance(
        text.get("num_attention_heads"), int
    ) and text["num_attention_heads"] > 0:
        head_dim = text["hidden_size"] // text["num_attention_heads"]
    if not (
        isinstance(n_full, int)
        and n_full > 0
        and isinstance(kv_heads, int)
        and kv_heads > 0
        and isinstance(head_dim, int)
        and head_dim > 0
    ):
        return None
    return n_full * 2 * kv_heads * head_dim * 2


# QSA prefill transient model (issue #393): the indexer's dense-mask lane
# materializes ~12.75 bytes per (chunk_row x context_token) per QSA layer —
# fp32 scores [S, H, nb] + relu twin + the [S, nb] fp32 chain + argpartition
# + five [S, T] bool masks (derived at the file level, 2026-08-29 audit).
# Lazy evaluation keeps roughly QSA_TRANSIENT_LIVE_LAYERS layers' worth of
# those intermediates simultaneously live at the peak; 4 reproduces the
# observed #393 blowup (119.2 GB peak on a 262K admit whose resident terms
# sum to ~92 GB -> ~27 GB transient ~= 12.75 x 2048 x 262144 x 4) and is
# deliberately NOT tuned tighter — the estimator must model the mechanism,
# not pad a constant until one repro fits (AGENTS.md: no bug-masking).
QSA_INDEXER_TRANSIENT_BYTES_PER_ELEM = 12.75
QSA_TRANSIENT_LIVE_LAYERS = 4


def _qsa_geometry(config: dict | None) -> tuple[int, int, int, int, int] | None:
    """(n_qsa_layers, indexer_head_dim, compress_ratio, kv_heads, head_dim)
    for QSA hybrids (qwen4_exp, qwen4, qwen4_moe), else None.

    Applies explicit HF class defaults for ``qwen4``, ``qwen4_moe``, and
    ``qwen4_exp`` so checkpoints serialized via ``save_pretrained`` (which
    omits fields matching class defaults) never silently skip QSA pricing.
    Non-QSA dense/MoE configs return None.
    """
    if not isinstance(config, dict):
        return None
    text, defaults = _resolved_text_config(config)
    idx_heads = text.get("indexer_n_heads")
    if not (isinstance(idx_heads, int) and idx_heads > 0):
        return None
    layer_types = text.get("layer_types")
    n_qsa = 0
    if isinstance(layer_types, list) and layer_types:
        n_qsa = sum(1 for t in layer_types if t != "linear_attention")
    else:
        n_layers = text.get("num_hidden_layers")
        interval = text.get("full_attention_interval")
        if isinstance(n_layers, int) and isinstance(interval, int) and interval > 0:
            n_qsa = n_layers // interval
    default_idx_dim = int(defaults["indexer_head_dim"]) if defaults else 128
    idx_dim = int(text.get("indexer_head_dim") or default_idx_dim)
    ratio = max(1, int(text.get("indexer_compress_ratio") or 4))
    kv_heads = int(text.get("num_key_value_heads") or 0)
    head_dim = int(text.get("head_dim") or 0)
    if n_qsa <= 0 or kv_heads <= 0 or head_dim <= 0:
        return None
    return n_qsa, idx_dim, ratio, kv_heads, head_dim


def _qsa_mtp_head_layers(config: dict, *, has_mtp: bool | None = None) -> int:
    """Number of QSA MTP head layers active for ``config`` (0 when absent)."""
    if has_mtp is False:
        return 0
    raw_text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    _, defaults = _resolved_text_config(config)
    mtp_cfg = raw_text.get("mtp") if "mtp" in raw_text else config.get("mtp")
    if mtp_cfg is False:
        return 0
    if isinstance(mtp_cfg, dict):
        try:
            layers = int(mtp_cfg.get("num_hidden_layers") or 1)
            return max(0, layers)
        except (TypeError, ValueError):
            return 1
    explicit_layers = (
        raw_text.get("mtp_num_hidden_layers")
        if "mtp_num_hidden_layers" in raw_text
        else config.get("mtp_num_hidden_layers")
    )
    if explicit_layers is not None:
        try:
            return max(0, int(explicit_layers))
        except (TypeError, ValueError):
            return 0
    if has_mtp is True:
        return 1
    if defaults is not None:
        return 1 if defaults.get("has_mtp_default", False) else 0
    # Generic legacy QSA dicts without model_type keep the #393 1-layer MTP assumption.
    return 1


def qsa_sym_int8_kv_bytes_per_token_from_config(config: dict | None) -> int:
    """Exact per-token sym-INT8 QSA trunk KV bytes (``2 * n_qsa * Hkv * (D + 4)``).

    On Flash-Next (12 QSA layers, ``Hkv=2``, ``D=256``):
    ``12 * 2 * 2 * (256 + 4) = 12,480 B/tok`` (vs ``24,576 B/tok`` BF16/FP16).
    Returns 0 for non-QSA configs.
    """
    geo = _qsa_geometry(config)
    if geo is None:
        return 0
    n_qsa, _idx_dim, _ratio, kv_heads, head_dim = geo
    return int(n_qsa * 2 * kv_heads * (head_dim + 4))


@dataclass(frozen=True)
class QsaKvPhasePeaks:
    """Phase-specific QSA KV byte peaks (never credit packed INT8 during dense phases).

    Flash-Next S-Mode sym-INT8 @ 262,144 tokens (12 QSA layers, 1 BF16 MTP head):
    - ``steady_decode_bytes`` / ``warm_restore_bytes`` / ``handback_bytes``:
      ``(12,480 + 7,872) * 262,144 = 5,335,154,688 B = 4.969 GiB``
    - ``cold_prefill_bytes``:
      ``(24,576 + 7,872) * 262,144 = 8,506,048,512 B = 7.922 GiB``
    - ``cold_prefill_conversion_peak_bytes`` (1-layer INT8 conversion overlap):
      ``8,506,048,512 + 1,040 * 262,144 = 8,778,678,272 B = 8.176 GiB``
    - ``dense_batch_bytes`` (concurrent ``lanes > 1``): ``lanes * 7.922 GiB``
    - ``savings_vs_bf16_bytes``: ``3,170,893,824 B = 2.953 GiB``
    """

    context_tokens: int
    lanes: int
    sym_int8_active: bool
    trunk_bf16_bytes_per_token: int
    trunk_int8_bytes_per_token: int
    aux_and_draft_bytes_per_token: int
    steady_decode_bytes_per_token: int
    cold_prefill_bytes_per_token: int
    layer_conversion_overlap_bytes_per_token: int
    steady_decode_bytes: int
    warm_restore_bytes: int
    handback_bytes: int
    cold_prefill_bytes: int
    cold_prefill_conversion_peak_bytes: int
    dense_batch_bytes: int
    savings_vs_bf16_bytes: int

    def bytes_for_phase(self, phase: str) -> int:
        key = str(phase or "steady_decode").strip().lower().replace("-", "_")
        if key in {"steady_decode", "decode"}:
            return self.steady_decode_bytes
        if key == "warm_restore":
            return self.warm_restore_bytes
        if key == "handback":
            return self.handback_bytes
        if key == "cold_prefill":
            return self.cold_prefill_bytes
        if key in {"conversion", "cold_prefill_conversion"}:
            return self.cold_prefill_conversion_peak_bytes
        if key in {"dense_batch", "concurrent", "batched"}:
            return self.dense_batch_bytes
        raise ValueError(f"unknown QSA KV memory phase: {phase!r}")

    def phase_admitted(self, phase: str, *, available_kv_bytes: int) -> bool:
        return self.bytes_for_phase(phase) <= max(0, int(available_kv_bytes))


def plan_qsa_kv_phase_peaks(
    config: dict | None,
    *,
    context_tokens: int,
    lanes: int = 1,
    compute_mode: Any = "smode_std",
    kv_mode: Any = "qsa_sym_int8",
    has_mtp: bool | None = None,
) -> QsaKvPhasePeaks:
    """Compute honest phase-specific QSA KV byte peaks for ``config``."""
    ctx = max(0, int(context_tokens))
    n_lanes = max(1, int(lanes))
    geo = _qsa_geometry(config)
    if geo is None or not isinstance(config, dict):
        return QsaKvPhasePeaks(
            context_tokens=ctx,
            lanes=n_lanes,
            sym_int8_active=False,
            trunk_bf16_bytes_per_token=0,
            trunk_int8_bytes_per_token=0,
            aux_and_draft_bytes_per_token=0,
            steady_decode_bytes_per_token=0,
            cold_prefill_bytes_per_token=0,
            layer_conversion_overlap_bytes_per_token=0,
            steady_decode_bytes=0,
            warm_restore_bytes=0,
            handback_bytes=0,
            cold_prefill_bytes=0,
            cold_prefill_conversion_peak_bytes=0,
            dense_batch_bytes=0,
            savings_vs_bf16_bytes=0,
        )
    n_qsa, _idx_dim, _ratio, kv_heads, head_dim = geo
    mode = normalize_compute_mode(compute_mode)
    resolved_kv = normalize_kv_mode(kv_mode) or "lossless"
    sym_active = mode != "lossless" and resolved_kv == "qsa_sym_int8" and n_lanes == 1
    trunk_bf16_pt = int(n_qsa * 2 * kv_heads * head_dim * 2)
    trunk_int8_pt = int(n_qsa * 2 * kv_heads * (head_dim + 4))
    aux_pt = qsa_aux_bytes_per_token_from_config(
        config,
        has_mtp=has_mtp,
        compute_mode="lossless",
        kv_mode="lossless",
    )
    steady_pt = (trunk_int8_pt if sym_active else trunk_bf16_pt) + aux_pt
    cold_pt = trunk_bf16_pt + aux_pt
    layer_conv_pt = int(2 * kv_heads * (head_dim + 4)) if sym_active else 0
    steady_total = n_lanes * steady_pt * ctx
    cold_total = n_lanes * cold_pt * ctx
    conv_peak = cold_total + layer_conv_pt * ctx
    dense_batch_total = n_lanes * cold_pt * ctx
    savings = max(0, cold_total - steady_total)
    return QsaKvPhasePeaks(
        context_tokens=ctx,
        lanes=n_lanes,
        sym_int8_active=sym_active,
        trunk_bf16_bytes_per_token=trunk_bf16_pt,
        trunk_int8_bytes_per_token=trunk_int8_pt,
        aux_and_draft_bytes_per_token=aux_pt,
        steady_decode_bytes_per_token=steady_pt,
        cold_prefill_bytes_per_token=cold_pt,
        layer_conversion_overlap_bytes_per_token=layer_conv_pt,
        steady_decode_bytes=steady_total,
        warm_restore_bytes=steady_total,
        handback_bytes=steady_total,
        cold_prefill_bytes=cold_total,
        cold_prefill_conversion_peak_bytes=conv_peak,
        dense_batch_bytes=dense_batch_total,
        savings_vs_bf16_bytes=savings,
    )


def qsa_aux_bytes_per_token_from_config(
    config: dict | None,
    *,
    has_mtp: bool | None = None,
    compute_mode: Any = "lossless",
    kv_mode: Any = None,
) -> int:
    """Per-token QSA bookkeeping the KV term does not cover (issue #393).

    Per QSA layer in Lossless and sym-INT8 QSA S-Mode (``qsa_sym_int8``):
    raw indexer keys (idx_dim x bf16) + pooled block keys (idx_dim x bf16 / ratio)
    + fp32-transposed pooled mirror (idx_dim x fp32 / ratio), plus full-width
    BF16 MTP draft-head KV (``draft_head_quant="bf16"``). On Flash-Next
    (12 QSA + 1 MTP, ``idx_dim=128``, ``ratio=4``, ``Hkv=2``, ``D=256``):
    ``13 * 448 + 2,048 = 7,872 B/tok``.
    Charges MTP-head QSA/KV ONLY when an MTP head is active. Zero for non-QSA.
    """
    geo = _qsa_geometry(config)
    if geo is None or not isinstance(config, dict):
        return 0
    n_qsa, idx_dim, ratio, kv_heads, head_dim = geo
    mode = normalize_compute_mode(compute_mode)
    resolved_kv = _resolve_effective_kv_mode(compute_mode, kv_mode=kv_mode)
    if resolved_kv in ("lossless", "qsa_sym_int8"):
        per_layer = idx_dim * 2 + (idx_dim * 2) // ratio + (idx_dim * 4) // ratio
        kv_factor = 1.0
    else:
        # Raw tail stays BF16; pooled-key mirror uses INT8 + block-32 FP16 scales.
        scale_bytes = max(2, (idx_dim // 32) * 2)
        per_layer = idx_dim * 2 + (idx_dim + scale_bytes) // ratio
        kv_factor = kv_byte_factor_for_mode(compute_mode, kv_mode=kv_mode)
    mtp_layers = _qsa_mtp_head_layers(config, has_mtp=has_mtp)
    mtp_head_kv = int(2 * kv_heads * head_dim * 2 * kv_factor) if mtp_layers > 0 else 0
    return (n_qsa + mtp_layers) * per_layer + mtp_layers * mtp_head_kv


def _draft_head_layers(config: dict) -> int:
    """Decoder layers of the MTP head a config declares (one unless it says more)."""

    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    head = text.get("mtp") if isinstance(text.get("mtp"), dict) else {}
    try:
        return max(1, int(head.get("num_hidden_layers") or text.get("mtp_num_hidden_layers") or 1))
    except (TypeError, ValueError):
        return 1


def mtp_history_bytes_per_token_from_config(
    config: dict | None,
    *,
    compute_mode: Any = "lossless",
    kv_mode: Any = None,
) -> int:
    """KV the MTP head keeps per committed token under the ``committed``
    MTP-history policy, for families whose aux term does not already count
    it: the Qwen 3.5/3.6/3.8 hybrids' MTP layers are full attention with the
    trunk's KV heads and head size, bf16 (scaled in S-Mode). 4,096 B a token
    on the 27B and the 4B (one layer, 4 KV heads x 256). Zero for QSA hybrids
    (their aux term counts the MTP head) and for configs that do not declare
    ``mtp_num_hidden_layers``."""

    if not isinstance(config, dict) or _qsa_geometry(config) is not None:
        return 0
    nano = _nemochonk_geometry(config)
    if nano is not None:
        mtp_layers = int(nano["mtp_layers"])
        if mtp_layers <= 0:
            return 0
        per_layer = _nemochonk_dsa_layer_bytes_per_token(
            n_kv_heads=int(nano["n_kv_heads"]),
            head_dim=int(nano["head_dim"]),
            fp8_kv_cache=bool(nano["mtp_fp8_kv"]),
            idx_dim=int(nano["mtp_idx_dim"]),
            fp8_indexer=bool(nano["mtp_fp8_idx"]),
        )
        return mtp_layers * per_layer
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    try:
        layers = int(text.get("mtp_num_hidden_layers") or config.get("mtp_num_hidden_layers") or 0)
        kv_heads = int(text.get("num_key_value_heads") or 0)
        head_dim = int(text.get("head_dim") or 0)
    except (TypeError, ValueError):
        return 0
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        return 0
    factor = kv_byte_factor_for_mode(compute_mode, kv_mode=kv_mode)
    return int(layers * 2 * kv_heads * head_dim * 2 * factor)


def qsa_prefill_transient_bytes_per_token_from_config(
    config: dict | None, *, chunk_size: int = 2048
) -> int:
    """Peak prefill transient per context token for QSA hybrids, else 0.

    Linear in context because the last chunk's indexer intermediates scale
    with the full token count; see QSA_INDEXER_TRANSIENT_BYTES_PER_ELEM.
    Scales the fp32 score + ReLU twin term (8 B/elem at ``H=4, ratio=4``)
    by ``indexer_n_heads / ratio`` so Qwen4 Dense's 16-head indexer prices
    its larger score matrix while Flash-Next / Qwen4 MoE (``H=4, ratio=4``)
    reproduce ``QSA_INDEXER_TRANSIENT_BYTES_PER_ELEM = 12.75`` identically.
    NEVER non-zero for dense or non-QSA models.
    """
    geo = _qsa_geometry(config)
    if geo is None:
        return 0
    _n_qsa, _idx_dim, ratio, _kv_heads, _head_dim = geo
    text, defaults = _resolved_text_config(config)
    default_heads = int(defaults["indexer_n_heads"]) if defaults else 4
    idx_heads = max(1, int(text.get("indexer_n_heads") or default_heads))
    # 8.0 * (H / ratio) + 4.75 == 12.75 at H=4, ratio=4 (exact #393 identity).
    bytes_per_elem = 8.0 * (float(idx_heads) / float(max(1, ratio))) + 4.75
    return int(
        bytes_per_elem
        * max(1, int(chunk_size))
        * QSA_TRANSIENT_LIVE_LAYERS
    )


def measured_runtime_transients_bytes(
    config: dict | None, total_ram_bytes: int | None, memory_budget_bytes: int | None = None, kv_mode: str | None = "lossless"
) -> int | None:
    """What was measured in place of the flat ``RUNTIME_TRANSIENTS_BYTES``: Qwen4-35B on a 36 GB Mac, not in S mode.
    Else None."""

    kind = str((config or {}).get("model_type") or "").strip().lower()
    ram = min(int(total_ram_bytes or 0), int(memory_budget_bytes or total_ram_bytes or 0))
    measured = kind in ("qwen4_moe", "qwen4_moe_text") and 32 * GIB < ram <= 36 * GIB and kv_mode == "lossless"
    return QWEN4_35B_36GB_TRANSIENTS_BYTES if measured else None


def ar_only_runtime_transients_bytes(config: dict | None) -> int | None:
    """Working-memory reserve for non-QSA, non-Laguna autoregressive packs.

    Packs running without an MTP draft head, block drafter, or QSA indexer do
    not allocate draft-head activations or compiled multi-token verify buffers.
    Returns ``AR_ONLY_RUNTIME_TRANSIENTS_BYTES`` (2 GiB) for eligible configs
    and ``None`` when the caller should keep ``RUNTIME_TRANSIENTS_BYTES``
    (3 GiB).
    """
    if not isinstance(config, dict):
        return None
    if _qsa_geometry(config) is not None:
        return None
    model_type = str(config.get("model_type") or "").strip().lower()
    if model_type == "laguna":
        return None
    return AR_ONLY_RUNTIME_TRANSIENTS_BYTES


def gdn_state_bytes_from_config(
    config: dict | None,
    *,
    compute_mode: Any = "lossless",
    live_state_compressed: bool = False,
) -> int:
    """Per-slot GDN recurrent matrix + short-conv state bytes (0 for non-GDN models).

    Live GDN recurrent state ``S[Hv, Dv, Dk]`` remains FP32 (4 B/elem) and conv
    tail ``[kernel - 1, 2*Hk*Dk + Hv*Dv]`` stays BF16/FP16 (2 B/elem) unless
    live state compression is actually active on the runtime
    (``live_state_compressed=True`` under S-Mode, where ``D_v``-axis block-32
    state quantization holds 32 INT8 codes + 2-byte FP16 scale per block: 34
    bytes per 32 elements).
    """
    if not isinstance(config, dict):
        return 0
    nano = _nemochonk_geometry(config)
    if nano is not None:
        n_gdp = int(nano["n_gdp"])
        if n_gdp <= 0:
            return 0
        n_qk = int(nano["n_qk_heads"])
        n_v = int(nano["n_v_heads"])
        qk_dim = int(nano["qk_head_dim"])
        v_dim = int(nano["v_head_dim"])
        conv_k = int(nano["conv_k"])
        h_order = int(nano["num_householder"])
        # GDP H=3 recurrent matrix stays FP32 (24 * 64 * 128 * 4 = 786,432 B/layer);
        # conv tail holds (K-1) x (q_dim + k_dim + v_dim) in BF16/FP16
        # (3 * (3072 + 9216 + 4608) * 2 = 101,376 B/layer -> 28,409,856 B across 32L).
        state_bytes = n_v * v_dim * qk_dim * 4
        conv_dim = n_qk * qk_dim + n_qk * h_order * qk_dim + n_v * h_order * v_dim
        conv_bytes = max(0, conv_k - 1) * conv_dim * 2
        return n_gdp * (state_bytes + conv_bytes)
    text, _ = _resolved_text_config(config)
    v_heads = int(text.get("linear_num_value_heads") or 0)
    k_heads = int(text.get("linear_num_key_heads") or 0)
    k_dim = int(text.get("linear_key_head_dim") or 0)
    v_dim = int(text.get("linear_value_head_dim") or 0)
    if v_heads <= 0 or k_heads <= 0 or k_dim <= 0 or v_dim <= 0:
        return 0
    layer_types = text.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        n_rec = sum(1 for t in layer_types if t == "linear_attention")
    else:
        n_layers = int(text.get("num_hidden_layers") or 0)
        interval = int(text.get("full_attention_interval") or 4)
        n_rec = n_layers - (n_layers // interval) if n_layers > 0 and interval > 0 else 0
    if n_rec <= 0:
        return 0
    conv_k = max(1, int(text.get("linear_conv_kernel_dim") or 4))
    conv_width = 2 * k_heads * k_dim + v_heads * v_dim
    conv_bytes = max(0, conv_k - 1) * conv_width * 2
    mode = normalize_compute_mode(compute_mode)
    if mode == "lossless" or not live_state_compressed:
        state_bytes = v_heads * v_dim * k_dim * 4
    else:
        # Block-32 along D_v: 34 bytes per 32 elements (32 int8 + 1 fp16 scale).
        blocks_v = (v_dim + 31) // 32
        state_bytes = v_heads * blocks_v * k_dim * 34
    return n_rec * (state_bytes + conv_bytes)


def gdn_undo_snapshot_bytes_from_config(
    config: dict | None,
    *,
    compute_mode: Any = "lossless",
    speculative: bool = True,
    live_state_compressed: bool = False,
) -> int:
    """Per-slot pre-round GDN undo snapshot bytes for speculative/pipelined rollback (P2-10)."""
    if not speculative:
        return 0
    return gdn_state_bytes_from_config(
        config,
        compute_mode=compute_mode,
        live_state_compressed=live_state_compressed,
    )


def coarse_draft_vocab_bytes_from_config(
    config: dict | None,
    *,
    bits: int = 3,
    group_size: int = 64,
    enabled: bool = True,
) -> int:
    """Shared one-time bytes for the coarse 2/3-bit full-vocabulary draft table (P2-10).

    Charged ONCE across concurrent lanes. For a 248,320 x 2,048 head:
    - 2-bit/g64: ~159 MB (~152 MiB)
    - 3-bit/g64: ~222 MB (~212 MiB)
    """
    if not enabled or not isinstance(config, dict):
        return 0
    text, _ = _resolved_text_config(config)
    vocab = int(text.get("vocab_size") or config.get("vocab_size") or 0)
    hidden = int(
        text.get("hidden_size")
        or text.get("dim")
        or config.get("hidden_size")
        or config.get("dim")
        or 0
    )
    if vocab <= 0 or hidden <= 0:
        return 0
    b = max(1, int(bits))
    gs = max(1, int(group_size))
    packed_row = (hidden * b + 7) // 8
    meta_row = ((hidden + gs - 1) // gs) * 4  # scale + bias (fp16/bf16 each)
    return vocab * (packed_row + meta_row)


def effective_planning_ram_bytes(
    *,
    total_ram_bytes: int | None = None,
    memory_budget_bytes: int | None = None,
) -> int | None:
    """Host total RAM clamped by ``MTPLX_MEMORY_BUDGET`` (or explicit ``memory_budget_bytes``)."""
    total = detect_total_ram_bytes() if total_ram_bytes is None else int(total_ram_bytes)
    budget = (
        parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_BUDGET"))
        if memory_budget_bytes is None
        else (int(memory_budget_bytes) if int(memory_budget_bytes) > 0 else None)
    )
    if total is None or total <= 0:
        return budget if (budget is not None and budget > 0) else None
    if budget is not None and budget > 0:
        return min(total, budget)
    return total


def _block_drafter_family_from_config(config: dict | None) -> str:
    """Resolve drafter family key for ``BLOCK_DRAFTER_DEFAULT_BYTES_BY_FAMILY``."""
    if not isinstance(config, dict):
        return ""
    if _is_nemochonk_config(config):
        return "nemochonk"
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for src in (text, config):
        mt = str(src.get("model_type") or "").strip().lower().replace("-", "_")
        if mt in BLOCK_DRAFTER_DEFAULT_BYTES_BY_FAMILY:
            return mt
    mt = _model_type_from_config(config).replace("-", "_")
    if mt in {"qwen3_5", "qwen3_5_text"}:
        n_layers = text.get("num_hidden_layers") or config.get("num_hidden_layers")
        n_mtp = text.get("mtp_num_hidden_layers") or config.get("mtp_num_hidden_layers")
        if n_layers == 64 and int(n_mtp or 0) >= 1:
            return "qwen3_8"
    return mt


def _estimate_drafter_dir_resident_bytes(
    root: Path,
    *,
    family: str,
) -> int | None:
    """Estimate live resident weight bytes from a drafter directory without MLX.

    BF16 checkpoints are quantized on load (4-bit group-64 for Qwen block
    drafters, 8-bit group-64 for Inkling <= 64 cores), so raw BF16 file size
    severely overcharges resident memory (e.g. 3.58 GiB disk vs ~1.18 GiB
    loaded 4-bit for Qwen 3.8 27B). Reads safetensors JSON headers when
    present; falls back to raw ``*.safetensors`` size for synthetic/already-
    quantized directories.
    """
    import json
    import struct

    shards = [s for s in sorted(root.glob("*.safetensors")) if s.is_file()]
    if not shards:
        return None
    raw_total = sum(int(s.stat().st_size) for s in shards)
    if raw_total <= 0:
        return None

    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return raw_total
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return raw_total
    if not isinstance(cfg, dict):
        return raw_total
    if cfg.get("quantization") or cfg.get("quantization_config"):
        return raw_total

    is_inkling = family.startswith("inkling")
    default_bits = default_block_drafter_quant_bits(family)
    env_bits_raw = (
        os.environ.get("MTPLX_INKLING_DFLASH2_BITS")
        if is_inkling
        else os.environ.get("MTPLX_BLOCK_DRAFTER_BITS")
    )
    target_bits: int | None
    if env_bits_raw is not None:
        norm = str(env_bits_raw).strip().lower()
        if norm in {"0", "16", "bf16", "fp16", "fp32", "off", "false", "no", "none"}:
            target_bits = None
        else:
            try:
                parsed_bits = int(norm)
            except ValueError:
                parsed_bits = default_bits
            target_bits = parsed_bits if parsed_bits in (2, 3, 4, 6, 8) else None
    else:
        target_bits = default_bits

    group_size = 64
    if not is_inkling:
        env_gs = (os.environ.get("MTPLX_BLOCK_DRAFTER_GROUP_SIZE") or "").strip()
        if env_gs.isdigit() and int(env_gs) in (32, 64, 128):
            group_size = int(env_gs)

    estimated = 0
    parsed_any = False
    for shard in shards:
        try:
            with shard.open("rb") as fh:
                hdr_raw = fh.read(8)
                if len(hdr_raw) < 8:
                    return raw_total
                hdr_len = struct.unpack("<Q", hdr_raw)[0]
                if hdr_len <= 0 or hdr_len > 32 * 1024 * 1024:
                    return raw_total
                hdr = json.loads(fh.read(hdr_len))
        except (OSError, ValueError, struct.error):
            return raw_total
        if not isinstance(hdr, dict):
            return raw_total
        for name, meta in hdr.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            parsed_any = True
            offsets = meta.get("data_offsets")
            if not (isinstance(offsets, list) and len(offsets) == 2):
                return raw_total
            nbytes = int(offsets[1]) - int(offsets[0])
            dtype = str(meta.get("dtype") or "")
            shape = meta.get("shape") or []
            clean_name = name.removeprefix("model.")
            if (
                clean_name in _DRAFTER_REVISION_MARKERS
                or clean_name == "selected_prefix_bridge.out.weight"
            ):
                continue
            quantizable = False
            if target_bits is not None:
                if is_inkling:
                    quantizable = (
                        dtype in ("BF16", "F16", "F32")
                        and len(shape) == 2
                        and clean_name.endswith(".weight")
                        and not any(
                            tok in clean_name
                            for tok in ("candidate_selector", "embed", "norm", "lm_head")
                        )
                        and int(shape[-1]) >= group_size
                        and int(shape[-1]) % group_size == 0
                    )
                else:
                    mod_path = (
                        clean_name[: -len(".weight")]
                        if clean_name.endswith(".weight")
                        else ""
                    )
                    is_backbone = (
                        mod_path == "fc"
                        or ".self_attn." in mod_path
                        or ".mlp." in mod_path
                    )
                    quantizable = (
                        dtype in ("BF16", "F16", "F32")
                        and len(shape) == 2
                        and bool(mod_path)
                        and is_backbone
                        and not any(
                            tok in mod_path
                            for tok in (
                                "attention_conv",
                                "mlp_conv",
                                "bridge",
                                "candidate_selector",
                                "selector",
                                "embed",
                                "norm",
                                "lm_head",
                            )
                        )
                        and int(shape[-1]) >= group_size
                        and int(shape[-1]) % group_size == 0
                    )
            if quantizable and target_bits is not None:
                out_dim, in_dim = int(shape[0]), int(shape[1])
                packed = out_dim * ((in_dim * target_bits + 7) // 8)
                scales_biases = 2 * out_dim * (in_dim // group_size) * 2
                estimated += packed + scales_biases
            elif dtype in ("BF16", "F16", "F32") and isinstance(shape, list):
                numel = 1
                for dim in shape:
                    numel *= max(0, int(dim))
                estimated += 2 * numel
            else:
                estimated += max(0, nbytes)
    return estimated if (parsed_any and estimated > 0) else raw_total


_NEMOCHONK_OUTPUT_KEYS: tuple[str, ...] = (
    "output.weight",
    "output",
    "lm_head",
    "lm_head.weight",
    "language_model.lm_head",
    "language_model.lm_head.weight",
)


@dataclass(frozen=True)
class NemoChonkDraftHeadLayout:
    """Single source of truth for Nano output layout, shortlist, and Q4 draft head bytes."""

    is_nemochonk: bool = False
    output_is_dense: bool = False
    output_bits: int | None = None
    output_group_size: int | None = None
    output_mode: str = "dense"
    mtp_enabled: bool = False
    shortlist_env_enabled: bool = False
    shared_shortlist_active: bool = False
    shared_shortlist_bytes: int = 0
    shared_shortlist_bits: int = 4
    shared_shortlist_group_size: int = 64
    standalone_q4_head_bytes: int = 0


def _lookup_mapping_keys(mapping: Any, keys: tuple[str, ...]) -> tuple[bool, Any]:
    if not isinstance(mapping, Mapping):
        return False, None
    for key in keys:
        if key in mapping:
            return True, mapping[key]
    return False, None


def resolve_nemochonk_draft_head_layout(
    config: dict | None,
    *,
    model: Any | None = None,
    mtp_enabled: bool | None = None,
    pre_install: bool = False,
) -> NemoChonkDraftHeadLayout:
    """Resolve Nano output precision, MTP enablement, shared shortlist, and explicit Q4 head once.

    - Checks live ``model.lm_head`` / ``model._draft_shortlist_head`` when loaded, or
      ``mtplx_nemochonk_precision["output.weight"]``, generic ``quantization``, and
      ``hadamard`` metadata before load.
    - Charges Nano's default 4-bit group-64 ``DraftShortlistLMHead`` (452,984,832 B on
      262,144 x 3,072) ONCE to the target on Opt-Quality (dense) and Opt-Speed
      (8-bit affine H32), shared zero-copy by DFlash2.
    - On Bare-Speed (already 4-bit affine H32 output), ``DraftShortlistLMHead``
      aliases ``output.weight`` zero-copy -> active with 0 extra bytes!
    - Charges an independently built 4-bit projection (e.g. ``MTPLX_NEMOCHONK_DRAFT_SHORTLIST=0``
      with ``MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4``) to the drafter ONLY.
    """
    if not _is_nemochonk_config(config):
        return NemoChonkDraftHeadLayout()
    assert isinstance(config, dict)
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    text_model = getattr(model, "language_model", model) if model is not None else None
    m_args = getattr(text_model, "args", None) if text_model is not None else None

    tied = bool(
        text.get(
            "tie_word_embeddings",
            text.get(
                "tied_embeddings",
                config.get(
                    "tie_word_embeddings",
                    config.get(
                        "tied_embeddings",
                        getattr(m_args, "tie_word_embeddings", False),
                    ),
                ),
            ),
        )
    )
    vocab_size = int(
        text.get("vocab_size")
        or config.get("vocab_size")
        or getattr(m_args, "vocab_size", 0)
        or 0
    )
    hidden_size = int(
        text.get("hidden_size")
        or text.get("dim")
        or config.get("hidden_size")
        or config.get("dim")
        or getattr(m_args, "hidden_size", 0)
        or 0
    )

    if not tied and vocab_size >= 65536 and hidden_size > 0 and (hidden_size % 64) == 0:
        packed_row = (hidden_size * 4 + 7) // 8
        meta_row = (hidden_size // 64) * 4
        q4_g64_bytes = vocab_size * (packed_row + meta_row)
    else:
        q4_g64_bytes = 0

    if mtp_enabled is not None:
        mtp_on = bool(mtp_enabled)
    elif text_model is not None and hasattr(text_model, "mtp"):
        mtp_on = getattr(text_model, "mtp", None) is not None
    else:
        nano_geo = _nemochonk_geometry(config)
        mtp_on = bool(nano_geo is not None and int(nano_geo["mtp_layers"]) > 0)

    sl_raw = (os.environ.get("MTPLX_NEMOCHONK_DRAFT_SHORTLIST") or "1").strip().lower()
    sl_env_on = sl_raw not in {"0", "false", "no", "off", "none"}

    output_is_dense = True
    output_bits: int | None = 16
    output_group_size: int | None = None
    output_mode = "dense"
    shared_bits = 4
    shared_gs = 64

    live_lm = getattr(text_model, "lm_head", None) if text_model is not None else None
    if live_lm is not None:
        has_scales = hasattr(live_lm, "scales") and getattr(live_lm, "scales", None) is not None
        is_rotated = hasattr(live_lm, "hadamard_in_signs")
        if has_scales:
            output_is_dense = False
            raw_bits = int(getattr(live_lm, "bits", 0) or 0)
            raw_gs = int(getattr(live_lm, "group_size", 0) or 0)
            output_bits = raw_bits if raw_bits > 0 else None
            output_group_size = raw_gs if raw_gs > 0 else None
            output_mode = str(getattr(live_lm, "mode", "affine") or "affine").lower()
        elif is_rotated:
            output_is_dense = False
            output_bits = 16
            output_group_size = None
            output_mode = "rotated_dense"
        else:
            is_plain_linear = hasattr(live_lm, "weight") and any(
                cls.__name__ == "Linear" for cls in type(live_lm).__mro__
            )
            output_is_dense = bool(is_plain_linear)
            output_bits = 16 if output_is_dense else None
            output_group_size = None
            output_mode = "dense" if output_is_dense else type(live_lm).__name__.lower()

        can_alias_q4 = bool(
            output_mode == "affine"
            and output_bits in (2, 4)
            and output_group_size in (32, 64)
            and not tied
            and vocab_size >= 65536
            and hidden_size > 0
            and (hidden_size % int(output_group_size)) == 0
        )
        can_build_shortlist = bool(
            q4_g64_bytes > 0
            and (
                output_is_dense
                or (
                    output_mode == "affine"
                    and output_bits is not None
                    and output_bits > 4
                    and output_group_size in (32, 64)
                )
            )
        )

        if pre_install:
            if mtp_on and sl_env_on and can_alias_q4:
                assert output_bits is not None and output_group_size is not None
                shared_shortlist_active = True
                shared_bits = int(output_bits)
                shared_gs = int(output_group_size)
                shared_shortlist_bytes = 0
            elif mtp_on and sl_env_on and can_build_shortlist:
                shared_shortlist_active = True
                shared_shortlist_bytes = q4_g64_bytes
            else:
                shared_shortlist_active = False
                shared_shortlist_bytes = 0
        else:
            live_sl = getattr(text_model, "_draft_shortlist_head", None)
            if live_sl is not None:
                shared_shortlist_active = True
                shared_bits = int(getattr(live_sl, "bits", 4) or 4)
                shared_gs = int(getattr(live_sl, "group_size", 64) or 64)
                owns_sl = getattr(live_sl, "_owns_shortlist_weights", None)
                if owns_sl is None:
                    live_w = getattr(live_lm, "weight", None)
                    sl_w = getattr(live_sl, "shortlist_weight", None)
                    owns_sl = (sl_w is None) or (sl_w is not live_w)
                if not bool(owns_sl):
                    shared_shortlist_bytes = 0
                else:
                    live_bytes = sum(
                        int(getattr(arr, "nbytes", 0) or 0)
                        for arr in (
                            getattr(live_sl, "shortlist_weight", None),
                            getattr(live_sl, "shortlist_scales", None),
                            getattr(live_sl, "shortlist_biases", None),
                        )
                        if arr is not None
                    )
                    shared_shortlist_bytes = (
                        live_bytes
                        if live_bytes > 0
                        else coarse_draft_vocab_bytes_from_config(
                            config,
                            bits=shared_bits,
                            group_size=shared_gs,
                            enabled=True,
                        )
                    )
            else:
                shared_shortlist_active = False
                shared_shortlist_bytes = 0
    else:
        pmap = (
            config.get("mtplx_nemochonk_precision")
            or text.get("mtplx_nemochonk_precision")
        )
        found_p, p_spec = _lookup_mapping_keys(pmap, _NEMOCHONK_OUTPUT_KEYS)
        if found_p and isinstance(p_spec, Mapping):
            output_is_dense = False
            output_mode = str(p_spec.get("mode", "affine") or "affine").lower()
            output_bits = int(p_spec.get("bits", 8) or 8)
            default_gs = 32 if output_mode in ("mxfp8", "mxfp4") else 64
            output_group_size = int(p_spec.get("group_size", default_gs) or default_gs)
        else:
            quant = (
                config.get("quantization")
                or config.get("quantization_config")
                or text.get("quantization")
                or text.get("quantization_config")
            )
            if isinstance(quant, Mapping):
                found_q, lm_q = _lookup_mapping_keys(quant, _NEMOCHONK_OUTPUT_KEYS)
                if found_q and isinstance(lm_q, Mapping):
                    output_is_dense = False
                    output_mode = str(
                        lm_q.get("mode", quant.get("mode", "affine")) or "affine"
                    ).lower()
                    output_bits = int(lm_q.get("bits", quant.get("bits", 8)) or 8)
                    output_group_size = int(
                        lm_q.get("group_size", quant.get("group_size", 64)) or 64
                    )
                elif found_q and lm_q is False:
                    output_is_dense = True
                elif isinstance(quant.get("bits"), int):
                    output_is_dense = False
                    output_mode = str(quant.get("mode", "affine") or "affine").lower()
                    output_bits = int(quant["bits"])
                    output_group_size = int(quant.get("group_size", 64) or 64)

        if output_is_dense:
            hadamard = config.get("hadamard") or text.get("hadamard")
            if isinstance(hadamard, Mapping):
                found_h, _ = _lookup_mapping_keys(
                    hadamard.get("modules"), _NEMOCHONK_OUTPUT_KEYS
                )
                if found_h:
                    output_is_dense = False
                    output_mode = "rotated_dense"

        can_alias_q4 = bool(
            output_mode == "affine"
            and output_bits in (2, 4)
            and output_group_size in (32, 64)
            and not tied
            and vocab_size >= 65536
            and hidden_size > 0
            and (hidden_size % int(output_group_size)) == 0
        )
        can_build_shortlist = bool(
            q4_g64_bytes > 0
            and (
                output_is_dense
                or (
                    output_mode == "affine"
                    and output_bits is not None
                    and output_bits > 4
                    and output_group_size in (32, 64)
                )
            )
        )
        if mtp_on and sl_env_on and can_alias_q4:
            assert output_bits is not None and output_group_size is not None
            shared_shortlist_active = True
            shared_bits = int(output_bits)
            shared_gs = int(output_group_size)
            shared_shortlist_bytes = 0
        elif mtp_on and sl_env_on and can_build_shortlist:
            shared_shortlist_active = True
            shared_shortlist_bytes = q4_g64_bytes
        else:
            shared_shortlist_active = False
            shared_shortlist_bytes = 0

    head_bits_raw = (
        os.environ.get("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS") or ""
    ).strip().lower()
    want_explicit_q4_head = head_bits_raw in {"4", "q4", "1", "on", "true", "yes"}
    can_build_standalone_q4 = bool(
        output_is_dense
        or (
            output_mode == "affine"
            and output_bits is not None
            and output_bits >= 8
            and output_group_size in (32, 64)
        )
    )
    standalone_q4_head_bytes = (
        q4_g64_bytes
        if (
            want_explicit_q4_head
            and q4_g64_bytes > 0
            and not shared_shortlist_active
            and can_build_standalone_q4
        )
        else 0
    )

    return NemoChonkDraftHeadLayout(
        is_nemochonk=True,
        output_is_dense=output_is_dense,
        output_bits=output_bits,
        output_group_size=output_group_size,
        output_mode=output_mode,
        mtp_enabled=mtp_on,
        shortlist_env_enabled=sl_env_on,
        shared_shortlist_active=shared_shortlist_active,
        shared_shortlist_bytes=shared_shortlist_bytes,
        shared_shortlist_bits=shared_bits,
        shared_shortlist_group_size=shared_gs,
        standalone_q4_head_bytes=standalone_q4_head_bytes,
    )


def _explicit_q4_draft_head_extra_bytes(
    config: dict | None,
    *,
    mtp_enabled: bool | None = None,
    model: Any | None = None,
) -> int:
    """Extra bytes for an explicitly constructed standalone 4-bit draft ``lm_head``.

    Charged ONCE to the drafter only when ``MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4``
    requests a dedicated 4-bit head AND no resident shortlist head is already
    borrowed (avoiding double-charging Nano's ``DraftShortlistLMHead``) AND the
    output layout supports 4-bit conversion (e.g. dense or >=8-bit affine, never
    already-4-bit Bare-Speed).
    """
    if not isinstance(config, dict):
        return 0
    if _is_nemochonk_config(config):
        return resolve_nemochonk_draft_head_layout(
            config, model=model, mtp_enabled=mtp_enabled
        ).standalone_q4_head_bytes
    raw = (os.environ.get("MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS") or "").strip().lower()
    if raw not in {"4", "q4", "1", "on", "true", "yes"}:
        return 0
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    if bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))):
        return 0
    vocab_size = int(text.get("vocab_size") or config.get("vocab_size") or 0)
    hidden_size = int(text.get("hidden_size") or text.get("dim") or config.get("hidden_size") or 0)
    if vocab_size < 65536 or hidden_size <= 0 or (hidden_size % 64) != 0:
        return 0
    packed = vocab_size * ((hidden_size * 4 + 7) // 8)
    scales_biases = 2 * vocab_size * (hidden_size // 64) * 2
    return packed + scales_biases


_BLOCK_DRAFTER_UNBOUNDED_MIN_CAP = 256
_BLOCK_DRAFTER_UNBOUNDED_STEP_CAP = 65536


def _block_drafter_unbounded_capacity(
    needed: int, *, min_cap: int = _BLOCK_DRAFTER_UNBOUNDED_MIN_CAP
) -> int:
    """Rounded slot capacity for an unbounded full-attention block-drafter layer.

    Matches ``mtplx.block_draft.runtime.unbounded_ring_capacity`` exactly:
    powers of two up to 64K tokens, then 64K-token steps above 64K.
    """
    value = max(int(needed), int(min_cap), 1)
    if value <= _BLOCK_DRAFTER_UNBOUNDED_STEP_CAP:
        return 1 << (value - 1).bit_length()
    step = _BLOCK_DRAFTER_UNBOUNDED_STEP_CAP
    return ((value + step - 1) // step) * step


def _resolve_block_drafter_ring_geometry(
    config: dict | None = None,
    *,
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
) -> dict[str, Any] | None:
    """Return per-layer ring & tap geometry for mixed/unbounded drafters, or None."""
    spec = drafter_spec
    if spec is None and config is not None and hasattr(config, "layers"):
        spec = config
    if spec is None and drafter_path is not None:
        try:
            root = Path(drafter_path).expanduser()
            cfg_file = root / "config.json" if root.is_dir() else root
            if cfg_file.is_file():
                from .block_draft.spec import load_spec

                spec = load_spec(cfg_file)
        except Exception:
            spec = None
    if spec is not None and hasattr(spec, "layers"):
        layer_windows = tuple(getattr(layer, "window", None) for layer in spec.layers)
        return {
            "layer_windows": layer_windows,
            "num_kv_heads": max(1, int(getattr(spec, "num_kv_heads", 1))),
            "head_dim": max(1, int(getattr(spec, "head_dim", 128))),
            "block_size": max(1, int(getattr(spec, "block_size", 16))),
            "num_tap_layers": len(getattr(spec, "tap_layers", ()) or ()),
            "hidden_size": max(1, int(getattr(spec, "hidden_size", 3072))),
            "dtype_bytes": 2,
        }
    if _is_nemochonk_config(config):
        tcfg = (
            config.get("text_config")
            if isinstance(config, dict) and isinstance(config.get("text_config"), dict)
            else (config if isinstance(config, dict) else {})
        )
        hidden = int(tcfg.get("hidden_size") or tcfg.get("dim") or 3072)
        return {
            "layer_windows": (4096, 4096, 4096, 4096, None),
            "num_kv_heads": 8,
            "head_dim": 128,
            "block_size": 16,
            "num_tap_layers": 5,
            "hidden_size": max(1, hidden),
            "dtype_bytes": 2,
        }
    return None


def block_drafter_has_unbounded_layers(
    config: dict | None = None,
    *,
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
) -> bool:
    """True when the block drafter contains at least one full-attention layer."""
    geom = _resolve_block_drafter_ring_geometry(
        config, drafter_path=drafter_path, drafter_spec=drafter_spec
    )
    return bool(geom is not None and any(w is None for w in geom["layer_windows"]))


def block_drafter_ring_bytes(
    config: dict | None = None,
    *,
    context_len: int,
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
    headroom: int | None = None,
    dtype_bytes: int | None = None,
) -> int:
    """Exact per-request DFlash2 ring KV bytes for ``context_len``.

    Sliding layers stay bounded to ``window + headroom``; full-attention layers
    round up via ``_block_drafter_unbounded_capacity(context_len + headroom)``.
    """
    geom = _resolve_block_drafter_ring_geometry(
        config, drafter_path=drafter_path, drafter_spec=drafter_spec
    )
    if geom is None:
        return BLOCK_DRAFTER_RING_KV_BYTES
    eff_headroom = int(geom["block_size"]) if headroom is None else max(0, int(headroom))
    dt_bytes = int(geom["dtype_bytes"]) if dtype_bytes is None else max(1, int(dtype_bytes))
    slot_bytes = 2 * int(geom["num_kv_heads"]) * int(geom["head_dim"]) * dt_bytes
    ctx = max(0, int(context_len))
    total = 0
    for win in geom["layer_windows"]:
        if win is not None:
            cap = int(win) + eff_headroom
        else:
            cap = _block_drafter_unbounded_capacity(ctx + eff_headroom)
        total += cap * slot_bytes
    return total


def block_drafter_ring_linear_terms(
    config: dict | None = None,
    *,
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
    headroom: int | None = None,
    dtype_bytes: int | None = None,
) -> tuple[int, int]:
    """Return ``(bytes_per_token, fixed_bytes)`` upper-bounding ``block_drafter_ring_bytes``.

    Used by linear startup context-fit solvers (``plan_memory``) and request
    geometry pricing: ``bytes_per_token`` covers unbounded full-attention
    layers, while ``fixed_bytes`` covers bounded sliding layers plus one 64K
    unbounded rounding step and headroom.
    """
    geom = _resolve_block_drafter_ring_geometry(
        config, drafter_path=drafter_path, drafter_spec=drafter_spec
    )
    if geom is None:
        return 0, 0
    eff_headroom = int(geom["block_size"]) if headroom is None else max(0, int(headroom))
    dt_bytes = int(geom["dtype_bytes"]) if dtype_bytes is None else max(1, int(dtype_bytes))
    slot_bytes = 2 * int(geom["num_kv_heads"]) * int(geom["head_dim"]) * dt_bytes
    per_token = 0
    fixed = 0
    for win in geom["layer_windows"]:
        if win is not None:
            fixed += (int(win) + eff_headroom) * slot_bytes
        else:
            per_token += slot_bytes
            fixed += (_BLOCK_DRAFTER_UNBOUNDED_STEP_CAP + eff_headroom) * slot_bytes
    return per_token, fixed


def block_drafter_prefill_transient_bytes(
    config: dict | None = None,
    *,
    chunk_size: int = 2048,
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
    dtype_bytes: int | None = None,
) -> int:
    """Peak prefill chunk tap buffer bytes when taps stream chunk-by-chunk."""
    rows = max(0, int(chunk_size))
    if rows == 0:
        return 0
    geom = _resolve_block_drafter_ring_geometry(
        config, drafter_path=drafter_path, drafter_spec=drafter_spec
    )
    if geom is None:
        return 0
    dt_bytes = int(geom["dtype_bytes"]) if dtype_bytes is None else max(1, int(dtype_bytes))
    return rows * int(geom["num_tap_layers"]) * int(geom["hidden_size"]) * dt_bytes


def block_drafter_weights_bytes(
    config: dict | None = None,
    *,
    drafter_path: str | os.PathLike[str] | None = None,
    loaded_weights_bytes: int | None = None,
    active: bool = True,
    mtp_enabled: bool | None = None,
    model: Any | None = None,
) -> int:
    """Resident weight bytes ONLY (charged once across all lanes) for a block drafter."""
    if not active:
        return 0
    if loaded_weights_bytes is not None and int(loaded_weights_bytes) > 0:
        return int(loaded_weights_bytes)
    family = _block_drafter_family_from_config(config)
    extra_head = _explicit_q4_draft_head_extra_bytes(
        config, mtp_enabled=mtp_enabled, model=model
    )
    if drafter_path is not None:
        try:
            root = Path(drafter_path).expanduser()
            if root.is_dir():
                estimated = _estimate_drafter_dir_resident_bytes(root, family=family)
                if estimated is not None and estimated > 0:
                    return estimated + extra_head
        except OSError:
            pass
    default_total = BLOCK_DRAFTER_DEFAULT_BYTES_BY_FAMILY.get(
        family, DEFAULT_BLOCK_DRAFTER_BYTES
    )
    return max(0, default_total - BLOCK_DRAFTER_RING_KV_BYTES) + extra_head


def block_drafter_memory_bytes(
    config: dict | None = None,
    *,
    drafter_path: str | os.PathLike[str] | None = None,
    loaded_weights_bytes: int | None = None,
    active: bool = True,
    ring_kv_bytes: int = BLOCK_DRAFTER_RING_KV_BYTES,
    context_len: int | None = None,
    chunk_size: int = 2048,
    mtp_enabled: bool | None = None,
    model: Any | None = None,
) -> int:
    """Resident bytes for an active DFlash2 / block drafter (weights + ring KV).

    Returns 0 when ``active`` is False. Uses ``loaded_weights_bytes`` when
    provided (exact live resident bytes after load-time quantization),
    otherwise estimates quantized resident bytes from ``drafter_path``,
    falling back to per-family defaults (~0.85 GiB for Qwen4-35B, ~1.0 GiB for
    Inkling 2 Mini, ~1.25 GiB for Qwen3.8-27B). When ``context_len`` is given
    for a mixed/unbounded drafter, includes the exact rounded per-layer ring
    plus the streamed prefill chunk tap transient.
    """
    if not active:
        return 0
    if context_len is not None and block_drafter_has_unbounded_layers(
        config, drafter_path=drafter_path
    ):
        weights = block_drafter_weights_bytes(
            config,
            drafter_path=drafter_path,
            loaded_weights_bytes=loaded_weights_bytes,
            active=True,
            mtp_enabled=mtp_enabled,
            model=model,
        )
        ring = block_drafter_ring_bytes(
            config, context_len=int(context_len), drafter_path=drafter_path
        )
        tap_chunk = block_drafter_prefill_transient_bytes(
            config,
            chunk_size=min(int(context_len), int(chunk_size)) if int(context_len) > 0 else 0,
            drafter_path=drafter_path,
        )
        return weights + ring + tap_chunk
    ring = max(0, int(ring_kv_bytes))
    if loaded_weights_bytes is not None and int(loaded_weights_bytes) > 0:
        return int(loaded_weights_bytes) + ring
    family = _block_drafter_family_from_config(config)
    extra_head = _explicit_q4_draft_head_extra_bytes(
        config, mtp_enabled=mtp_enabled, model=model
    )
    if drafter_path is not None:
        try:
            root = Path(drafter_path).expanduser()
            if root.is_dir():
                estimated = _estimate_drafter_dir_resident_bytes(root, family=family)
                if estimated is not None and estimated > 0:
                    return estimated + extra_head + ring
        except OSError:
            pass
    return BLOCK_DRAFTER_DEFAULT_BYTES_BY_FAMILY.get(family, DEFAULT_BLOCK_DRAFTER_BYTES) + extra_head


def os_headroom_floor_bytes(
    total_ram_bytes: int, *, headless_max: bool = False
) -> int:
    """Minimum OS/driver headroom kept outside the physical admission ceiling.

    Guarantees small Macs are never starved (NEVER ``total - total/16`` leaving
    only 1 GiB on 16 GiB):
    - <= 8 GiB:  2 GiB OS headroom (ceiling <= 6 GiB)
    - <= 16 GiB: 4 GiB OS headroom (ceiling <= 12 GiB)
    - <= 32 GiB: 4 GiB OS headroom
    - 48-96 GiB: system_reserve_bytes (8-12 GiB)
    - >= 128 GiB: 38 GiB desktop headroom (16 GiB when headless_max=True)
    """
    total = max(0, int(total_ram_bytes))
    if total <= 8 * GIB:
        return min(total, OS_HEADROOM_FLOOR_8G_BYTES)
    if total <= 16 * GIB:
        return min(total, OS_HEADROOM_FLOOR_16G_BYTES)
    if total <= 32 * GIB:
        return min(total, OS_HEADROOM_FLOOR_32G_BYTES)
    if total < DESKTOP_HEADROOM_MIN_RAM_BYTES:
        return system_reserve_bytes(total)
    if headless_max:
        return system_reserve_bytes(total)
    return min(total, DESKTOP_HEADROOM_BYTES)


def _resolve_planning_ram_and_wired(
    total_ram_bytes: int,
    *,
    memory_budget_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
) -> tuple[int, int | None, bool]:
    """Return ``(planning_ram, effective_wired, budget_tighter)``.

    Suppresses host ``iogpu.wired_limit_mb`` auto-detection when a tighter
    ``memory_budget_bytes`` simulates a smaller Mac.
    """
    total = max(0, int(total_ram_bytes))
    budget = (
        int(memory_budget_bytes)
        if (memory_budget_bytes is not None and int(memory_budget_bytes) > 0)
        else None
    )
    if budget is not None and budget < total:
        planning_ram = budget
        budget_tighter = True
    else:
        planning_ram = total
        budget_tighter = False
    effective_wired = (
        0 if (wired_limit_bytes is None and budget_tighter) else wired_limit_bytes
    )
    return planning_ram, effective_wired, budget_tighter


def _effective_admission_os_floor_bytes(
    total_ram_bytes: int,
    *,
    resident_floor_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    headless_max: bool = False,
    explicit_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
    memory_budget_bytes: int | None = None,
) -> int:
    """Minimum OS/driver headroom enforced identically by envelope and admission.

    Preserves ``os_headroom_floor_bytes`` everywhere (2/4/4 GiB on 8/16/32 GiB;
    38 GiB desktop headroom on 128+ GiB by default). On >=128 GiB Macs, relaxes
    desktop headroom to ``system_reserve_bytes(planning_ram)`` (16 GiB) ONLY
    when:
    * ``headless_max=True`` (``--memory-limit max``),
    * an explicit user limit exceeds the untouched desktop default (without a
      tighter ``memory_budget_bytes`` cap),
    * Option B raised-wired uplift actively lifts ``usable_engine_bytes`` above
      the untouched desktop default, or
    * a model declares ``resident_floor_bytes`` above the base envelope.

    Small-Mac physical floors (<128 GiB) are NEVER relaxed.
    """
    planning_ram, effective_wired, budget_tighter = _resolve_planning_ram_and_wired(
        total_ram_bytes,
        memory_budget_bytes=memory_budget_bytes,
        wired_limit_bytes=wired_limit_bytes,
    )
    if planning_ram < DESKTOP_HEADROOM_MIN_RAM_BYTES:
        return os_headroom_floor_bytes(planning_ram, headless_max=headless_max)
    if headless_max:
        return system_reserve_bytes(planning_ram)
    untouched_default = min(
        _ram_share_bytes(planning_ram),
        planning_ram - DESKTOP_HEADROOM_BYTES,
    )
    explicit = (
        int(explicit_limit_bytes)
        if (explicit_limit_bytes is not None and int(explicit_limit_bytes) > 0)
        else None
    )
    if explicit is not None and not budget_tighter:
        if explicit > untouched_default:
            return system_reserve_bytes(planning_ram)
        return os_headroom_floor_bytes(planning_ram, headless_max=False)
    base_usable = usable_engine_bytes(
        planning_ram,
        wired_limit_bytes=effective_wired,
        allow_raised_wired_uplift=allow_raised_wired_uplift,
    )
    if base_usable > untouched_default:
        return system_reserve_bytes(planning_ram)
    if resident_floor_bytes is not None and int(resident_floor_bytes) > base_usable:
        return system_reserve_bytes(planning_ram)
    return os_headroom_floor_bytes(planning_ram, headless_max=False)


def admission_envelope_bytes(
    total_ram_bytes: int,
    *,
    resident_floor_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    headless_max: bool = False,
    explicit_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
    memory_budget_bytes: int | None = None,
) -> int:
    """Physical admission ceiling enforcing ``_effective_admission_os_floor_bytes`` on every tier."""
    planning_ram, effective_wired, budget_tighter = _resolve_planning_ram_and_wired(
        total_ram_bytes,
        memory_budget_bytes=memory_budget_bytes,
        wired_limit_bytes=wired_limit_bytes,
    )
    if planning_ram == 0:
        return 0
    floor_headroom = _effective_admission_os_floor_bytes(
        total_ram_bytes,
        resident_floor_bytes=resident_floor_bytes,
        wired_limit_bytes=wired_limit_bytes,
        headless_max=headless_max,
        explicit_limit_bytes=explicit_limit_bytes,
        allow_raised_wired_uplift=allow_raised_wired_uplift,
        memory_budget_bytes=memory_budget_bytes,
    )
    max_safe = max(0, planning_ram - floor_headroom)
    explicit = (
        int(explicit_limit_bytes)
        if (explicit_limit_bytes is not None and int(explicit_limit_bytes) > 0)
        else None
    )
    if headless_max:
        raw = max_engine_bytes(
            planning_ram,
            wired_limit_bytes=effective_wired,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        )
        if explicit is not None:
            raw = min(raw, explicit)
    elif explicit is not None:
        if budget_tighter:
            envelope = engine_envelope_bytes(
                planning_ram,
                resident_floor_bytes=resident_floor_bytes,
                wired_limit_bytes=effective_wired,
                allow_raised_wired_uplift=allow_raised_wired_uplift,
            )
            raw = min(explicit, envelope)
        else:
            raw = explicit
    else:
        raw = engine_envelope_bytes(
            planning_ram,
            resident_floor_bytes=resident_floor_bytes,
            wired_limit_bytes=effective_wired,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        )
    return min(raw, max_safe)


def qsa_sparse_crossover_tokens_for_config(
    config: dict | None,
    *,
    chunk_size: int = 4096,
    has_tensor_units: bool = True,
) -> int | None:
    """Sparse QSA prefill crossover in tokens for QSA hybrids, or None when dense.

    On tensor-unit GPUs (M5+), wide QSA chunks (>= 2,048 rows) enter the
    block-sparse prefill kernel at 4,096 tokens (``qsa_prefill_wide_min_context``);
    narrower chunks enter at 32,768 tokens. Non-NAX Macs stay dense (``None``).
    """
    if not has_tensor_units or _qsa_geometry(config) is None:
        return None
    return 4096 if int(chunk_size) >= 2048 else 32768


def family_transient_peak_bytes(
    config: dict | None,
    *,
    model_weights_bytes: int,
    context_tokens: int,
    chunk_size: int = 2048,
    lanes: int = 1,
    fused_qsa_sparse_flash: bool = False,
    sparse_crossover_tokens: int | None = None,
) -> int:
    """Actual per-family kernel transient peak.

    * Dense / non-QSA models: bounded chunk-width activations + split-attention
      partials + runtime workspace, NEVER charged QSA's per-context coefficient.
    * QSA hybrids: includes context-proportional indexer transient on the dense
      lane, bounded at ``min(context_tokens, sparse_crossover_tokens + chunk)``
      when the block-sparse QSA prefill crossover is active (preventing false
      64K/128K Flash-Next refusals on 128 GB Macs), or pure tiled scratch when
      ``fused_qsa_sparse_flash=True``.
    """
    weights = max(0, int(model_weights_bytes))
    ctx = max(0, int(context_tokens))
    chunk = max(1, int(chunk_size))
    n_lanes = max(1, int(lanes))

    # Scale static runtime workspace realistically for small packs (e.g., 4B on 8 GB)
    # while preserving the 3 GiB flagship anchor on large models.
    if weights <= 4_500_000_000:
        base_runtime = int(1.0 * GIB)
    elif weights <= TIGHT_MACHINE_MAX_WEIGHTS_BYTES:
        base_runtime = int(2.0 * GIB)
    else:
        base_runtime = RUNTIME_TRANSIENTS_BYTES

    # Small per-active-lane verify scratch (~32 MiB/lane beyond lane 1).
    multi_lane_scratch = max(0, n_lanes - 1) * (32 * 1024 * 1024)

    qsa_geo = _qsa_geometry(config)
    if qsa_geo is None:
        # Dense / non-QSA: chunk-local attention split partials only (independent of ctx).
        text = (
            config.get("text_config")
            if isinstance(config, dict) and isinstance(config.get("text_config"), dict)
            else (config if isinstance(config, dict) else {})
        )
        attn_heads = int(text.get("num_attention_heads") or 16)
        head_dim = int(text.get("head_dim") or 128)
        # Double-buffered FP32 split partials for one chunk (e.g. 2048 x 24 x 128 x 4 x 2 = 48 MiB).
        chunk_partials = chunk * attn_heads * head_dim * 4 * 2
        return base_runtime + chunk_partials + multi_lane_scratch

    # QSA hybrid: linear-in-context indexer transient on dense-mask lane,
    # bounded by the sparse crossover when the block-sparse QSA lane is armed.
    n_qsa, idx_dim, _ratio, _kvh, _hd = qsa_geo
    tiled_scratch = min(4, n_qsa) * chunk * idx_dim * 4 * 4
    if fused_qsa_sparse_flash:
        return base_runtime + tiled_scratch + multi_lane_scratch
    qsa_pt = qsa_prefill_transient_bytes_per_token_from_config(config, chunk_size=chunk)
    if sparse_crossover_tokens is not None and int(sparse_crossover_tokens) > 0:
        # Matches generation._qwen4_dense_attention_keys: once the earliest query
        # in a chunk has >= sparse_crossover_tokens of history, the block-sparse
        # lane runs in bounded tiled scratch instead of dense [S, T] masks.
        dense_keys = min(ctx, int(sparse_crossover_tokens) + chunk)
        qsa_transient = max(dense_keys * qsa_pt, tiled_scratch)
        return base_runtime + qsa_transient + multi_lane_scratch
    return base_runtime + ctx * qsa_pt + multi_lane_scratch


def detect_total_ram_bytes() -> int | None:
    """Physical RAM, PATH-immune.

    The app-owned daemon launches with a sanitized PATH that broke every
    bare ``sysctl`` subprocess once already (the auto bank budget silently
    fell back to the flat 24G default — mistakes ledger, 2026-07). ctypes
    ``sysctlbyname`` has no PATH to sanitize.
    """
    if sys.platform == "darwin":
        try:
            import ctypes
            import ctypes.util

            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            value = ctypes.c_uint64(0)
            size = ctypes.c_size_t(ctypes.sizeof(value))
            rc = libc.sysctlbyname(
                b"hw.memsize", ctypes.byref(value), ctypes.byref(size), None, 0
            )
            if rc == 0 and value.value > 0:
                return int(value.value)
        except Exception:
            pass
        return None
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page > 0 and pages > 0:
            return int(page) * int(pages)
    except (ValueError, OSError, AttributeError):
        pass
    return None


# Minimum OS margin kept outside the engine when a user explicitly raises
# macOS's ``iogpu.wired_limit_mb`` above the default 75% rule. Scales to
# RAM/8 floored at 4 GiB and capped at 16 GiB (4 GiB on 24-32 GB -> 20/28 GiB
# max engine envelope when wired_limit_mb is raised; 16 GiB on 128 GB+).
WIRED_LIMIT_OS_MARGIN_MIN_BYTES = 4 * GIB
WIRED_LIMIT_OS_MARGIN_MAX_BYTES = 16 * GIB


def effective_attention_kv_copy_bytes_per_token(
    raw_bytes_per_token: int, *, zero_copy_attention: bool = False
) -> int:
    """Per-token K/V copy overhead for attention, zeroed when an in-place kernel serves."""
    if zero_copy_attention:
        return 0
    return max(0, int(raw_bytes_per_token or 0))


def detect_iogpu_wired_limit_bytes() -> int | None:
    """User-configured ``iogpu.wired_limit_mb`` on macOS in bytes, or None when 0/unset.

    Uses ctypes ``sysctlbyname`` so sanitized daemon PATHs never break detection.
    """
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        size = ctypes.c_size_t(0)
        rc = libc.sysctlbyname(
            b"iogpu.wired_limit_mb", None, ctypes.byref(size), None, 0
        )
        if rc != 0 or size.value not in (4, 8):
            return None
        value = ctypes.c_uint64(0) if size.value == 8 else ctypes.c_uint32(0)
        out_size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = libc.sysctlbyname(
            b"iogpu.wired_limit_mb",
            ctypes.byref(value),
            ctypes.byref(out_size),
            None,
            0,
        )
        if rc == 0 and int(value.value) > 0:
            return int(value.value) * 1024 * 1024
    except Exception:
        pass
    return None


def wired_limit_os_margin_bytes(total_ram_bytes: int) -> int:
    """Safe OS margin retained outside the engine when honoring ``iogpu.wired_limit_mb``."""
    return int(
        min(
            WIRED_LIMIT_OS_MARGIN_MAX_BYTES,
            max(WIRED_LIMIT_OS_MARGIN_MIN_BYTES, int(total_ram_bytes) // 8),
        )
    )


def _resolve_wired_limit_bytes(
    total_ram_bytes: int, wired_limit_bytes: int | None
) -> int | None:
    """Resolve user-raised ``iogpu.wired_limit_mb`` without leaking host sysctl into simulated tiers."""
    if wired_limit_bytes is not None:
        val = int(wired_limit_bytes)
        return val if val > 0 else None
    host_ram = detect_total_ram_bytes()
    if host_ram is not None and int(total_ram_bytes) == int(host_ram):
        return detect_iogpu_wired_limit_bytes()
    return None


def _ram_share_bytes(total_ram_bytes: int) -> int:
    """The 75% rule: min(ram, max(8 GiB, 75% of ram), 192 GiB)."""
    total = int(total_ram_bytes)
    return min(
        total,
        max(ENGINE_RAM_FLOOR_BYTES, int(total * ENGINE_RAM_FRACTION)),
        ENGINE_RAM_CAP_BYTES,
    )


def usable_engine_bytes(
    total_ram_bytes: int,
    *,
    wired_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
) -> int:
    """The engine's default allocator envelope for a machine of this size.

    On Macs under 128 GiB, when macOS reports a user-raised
    ``iogpu.wired_limit_mb`` above the 75% default (for example 28 GiB on a
    32 GiB Mac), honor it up to ``total - wired_limit_os_margin_bytes(total)``
    so the engine is not hard-capped at 75% while still keeping a safe OS margin.
    Macs from 128 GiB up keep the G5 desktop headroom rule by default (90 GiB
    on 128 GiB, 144 GiB on 192 GiB, 192 GiB on 512 GiB). When Option B uplift
    is active (``allow_raised_wired_uplift=True`` or replay-gated policy ON) and
    ``iogpu.wired_limit_mb`` is raised above 75% of RAM on >=128 GiB, lift up to
    ``min(wired_limit, total - system_reserve_bytes(total), AUTO_ENGINE_MAX_BYTES)``.
    """
    total = int(total_ram_bytes)
    usable = _ram_share_bytes(total)
    if total >= DESKTOP_HEADROOM_MIN_RAM_BYTES:
        desktop_default = min(usable, total - DESKTOP_HEADROOM_BYTES)
        if not raised_wired_uplift_enabled(allow_raised_wired_uplift):
            return desktop_default
        wired = _resolve_wired_limit_bytes(total, wired_limit_bytes)
        threshold_75 = int(total * ENGINE_RAM_FRACTION)
        if wired is not None and wired > threshold_75:
            safe_cap = min(
                max(0, total - system_reserve_bytes(total)),
                AUTO_ENGINE_MAX_BYTES,
            )
            return max(desktop_default, min(wired, safe_cap))
        return desktop_default
    wired = _resolve_wired_limit_bytes(total, wired_limit_bytes)
    if wired is not None and wired > usable:
        safe_cap = min(
            max(0, total - wired_limit_os_margin_bytes(total)),
            AUTO_ENGINE_MAX_BYTES,
        )
        usable = max(usable, min(wired, safe_cap))
    return usable


def max_engine_bytes(
    total_ram_bytes: int,
    *,
    wired_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
) -> int:
    """``--memory-limit max``: everything outside macOS's own reserve, and
    never less than the default (including any user-raised ``iogpu.wired_limit_mb``).

    For a headless server with no desktop to leave room for (issue #548):
    112 GiB on a 128 GB Mac, 56 GiB on 64 GB. On Macs of 32 GB and under the
    default (75% of RAM, at least 8 GiB) already reaches past the reserve
    (8 GiB there), so ``max`` is the default: 8, 12, 18 and 24 GiB on 8, 16,
    24 and 32 GB (or up to ``total - wired_limit_os_margin_bytes(total)`` when
    the user raised ``iogpu.wired_limit_mb``). The guard's whole-Mac floors
    still apply; only the engine's own budget grows.
    """
    total = int(total_ram_bytes)
    return max(
        usable_engine_bytes(
            total,
            wired_limit_bytes=wired_limit_bytes,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        ),
        total - system_reserve_bytes(total),
    )


def system_reserve_bytes(total_ram_bytes: int) -> int:
    """Unwired headroom macOS keeps outside the allocator caps.

    16 GiB is right on 128 GB+ machines, but as a flat constant it refused
    the 96 GB class by exactly the release notes' own margin (issue #400:
    77.3 GiB weights + 6 GiB floor margin + 16 GiB = 99.3 > 96, while the
    same pack ships healthy there with about 16 GiB left unwired). Scale to
    RAM/8 below 128 GB, floored at 8 GiB, and keep 128 GB+ unchanged.

    Lives here (pure arithmetic) so the Metal caps, the planner and the
    planner replay in the tests read one rule.
    """
    return int(min(16 * GIB, max(8 * GIB, int(total_ram_bytes) // 8)))


def engine_envelope_bytes(
    total_ram_bytes: int,
    *,
    resident_floor_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
) -> int:
    """The allocator envelope for this machine AND this model.

    The 75% rule for every model whose weights sit under it (lifted up to a
    user-raised ``iogpu.wired_limit_mb`` with a safe OS margin on < 128 GiB
    Macs, and on >= 128 GiB Macs when Option B uplift is active). A family that
    declares a resident floor above that rule (Flash-Next on a 96 GB Mac:
    77.3 GiB of weights + margin against a 72 GiB envelope) is admitted by the
    Metal caps on the ground that floor + system reserve fits the machine. The
    same ground defines its envelope: everything outside the system reserve.
    Before this rule the caps raised the limit to the bare floor (80.3 GiB)
    while the planner kept budgeting 72 GiB, so the catalog offered the pack,
    the planner printed MODEL DOES NOT FIT, and the fixed-M4 gate (0.97 of a
    limit that equals the weights) skipped the compiled verifier on nearly
    every request.

    Never below the floor; seats whose 75% envelope already covers the
    floor (128 GB and up for Flash-Next) are unchanged.

    The desktop headroom (``usable_engine_bytes`` from 128 GB up) gives way
    to a model whose floor is above it only as far as the 75% rule, the
    default before that headroom: a 128 GB Mac and a 92 GiB floor get
    96 GiB, as they did, not the whole envelope outside the system reserve
    (112 GiB; the review of 4c9da1ba found the lower default turning that
    floor into 112 GiB).
    """
    total = int(total_ram_bytes)
    base = usable_engine_bytes(
        total,
        wired_limit_bytes=wired_limit_bytes,
        allow_raised_wired_uplift=allow_raised_wired_uplift,
    )
    floor = max(0, int(resident_floor_bytes or 0))
    if floor <= base:
        return base
    share = _ram_share_bytes(total)
    if floor <= share:
        return share
    return min(total, max(floor, total - system_reserve_bytes(total)))


def measured_on_tight_machine(contract: Any, model_weights_bytes: int | None) -> bool:
    """Whether a pack's runtime contract carries its own tight-machine peaks.

    ``memory_evidence`` is the measured memory table the pack builder stamps
    (scripts/bonsai_memory_table.py; today only the Bonsai 2 pack has one).
    It counts when it measured these exact weights and holds a row the
    tight-machine rule admitted that completed inside its engine budget.
    """
    evidence = contract.get("memory_evidence") if isinstance(contract, dict) else None
    if not isinstance(evidence, dict):
        return False
    pack = evidence.get("pack")
    if not isinstance(pack, dict) or pack.get("weights_bytes") != model_weights_bytes:
        return False
    return any(
        isinstance(row, dict)
        and row.get("completed") is True
        and row.get("within_engine_budget") is True
        and isinstance(row.get("planner"), dict)
        and row["planner"].get("tight_machine") is True
        for row in evidence.get("rows") or ()
    )


def _align_down(tokens: int) -> int:
    return (int(tokens) // CONTEXT_ALIGN_TOKENS) * CONTEXT_ALIGN_TOKENS


@dataclass(frozen=True)
class MemoryPlan:
    """Resolved memory geometry for one (machine, model, config) triple.

    ``available`` is False when an input could not be detected; callers
    keep their legacy behavior in that case and MUST log the reason (a
    detector whose failure path is "quietly use the default" is how the
    app-daemon PATH bug shipped).
    """

    available: bool
    unavailable_reason: str | None = None

    total_ram_bytes: int = 0
    memory_budget_bytes: int | None = None
    usable_bytes: int = 0
    model_weights_bytes: int = 0
    # Flash-Next n-gram sidecar bytes, streamed from SSD (0 for every other
    # model). Carried so the banner/app can say where the other ~30G of the
    # pack lives instead of the number silently not adding up to the disk size.
    ngram_table_streamed_bytes: int = 0
    kv_bytes_per_token: int = DEFAULT_DENSE_KV_BYTES_PER_TOKEN
    kv_quantization: str = "off"
    kv_bytes_per_token_effective: int = DEFAULT_DENSE_KV_BYTES_PER_TOKEN
    # Family working set the KV term does not cover (QSA raw/pooled streams,
    # MTP-head KV) and the peak prefill transient per token (the #393 terms).
    # Zero for families without them — the fit then matches the legacy solve.
    aux_bytes_per_token: int = 0
    fixed_cache_bytes: int = 0
    prefill_transient_bytes_per_token: int = 0
    # The committed MTP-history cache per token of a non-QSA MTP family
    # (mtp_history_bytes_per_token_from_config). The request admission
    # prices it; the fit and the bank budgets do not count it yet.
    mtp_history_bytes_per_token: int = 0

    model_fits: bool = True
    # Largest window the machine can commit to (weights + full-window KV +
    # transients + bank floor all resident), before the model's own cap.
    context_window_fit: int = 0
    # What the server should actually serve: requested override if given,
    # else min(fit, model max).
    context_window_resolved: int = 0
    # True when the MACHINE (not the model) bound the resolved window.
    context_machine_bound: bool = False
    # True when an explicit request exceeds what fits; the guard becomes
    # the safety net and the caller must warn loudly.
    context_overcommitted: bool = False

    # Steady-state KV projection the bank budget must coexist with: KV at
    # the dense-decode ceiling (sessions past it ride the paged lane and
    # are the dynamic ceiling's job), never more than the resolved window.
    kv_reserve_tokens: int = 0
    kv_reserve_bytes: int = 0

    # Bank budget when live KV is idle (the configured max) and at the
    # steady-state projection (what the banner/app should quote as the
    # under-load value). The dynamic ceiling moves between them at runtime.
    bank_idle_max_bytes: int = BANK_FLOOR_BYTES
    bank_steady_bytes: int = BANK_FLOOR_BYTES

    # The runtime transient and the bank floor this plan was solved with.
    # Both equal the module constants on every machine that funds the
    # bank floor with at least the tight rule's largest window (the 128 GB
    # resolution does not move by a byte); on a tight machine
    # (``tight_machine``) the transient carries the measured margin and
    # the floor is zero: the warm cache yields fully to live KV and
    # restores come from the SSD tier.
    runtime_transients_bytes: int = RUNTIME_TRANSIENTS_BYTES
    bank_floor_bytes: int = BANK_FLOOR_BYTES
    tight_machine: bool = False

    headroom_bytes: int = 0
    # "formula" (the 75% envelope on the planning RAM), "metal_limit" (the
    # Metal cap the server configured decided the engine budget) or
    # "resident_floor" (the family's wired floor sits above the 75% rule, so
    # the envelope is everything outside the system reserve).
    usable_source: str = "formula"
    # One active forward's temporary copy of historical K/V, independent
    # of query width. Decode's persistent KV and idle bank do not own it.
    attention_kv_copy_bytes_per_token: int = field(default=0, kw_only=True)
    # V3 unified admission metadata (ComputeMode, KV storage mode, concurrency
    # lanes, shared coarse vocab table, per-slot pre-round GDN undo snapshot,
    # OS headroom).
    compute_mode: str = field(default="lossless", kw_only=True)
    kv_mode: str = field(default="lossless", kw_only=True)
    lanes: int = field(default=1, kw_only=True)
    coarse_draft_vocab_bytes: int = field(default=0, kw_only=True)
    block_drafter_bytes: int = field(default=0, kw_only=True)
    ple_pinned_metadata_bytes: int = field(default=0, kw_only=True)
    block_drafter_ring_bytes_per_token: int = field(default=0, kw_only=True)
    block_drafter_ring_fixed_bytes: int = field(default=0, kw_only=True)
    block_drafter_tap_transient_bytes: int = field(default=0, kw_only=True)
    gdn_undo_snapshot_bytes: int = field(default=0, kw_only=True)
    os_headroom_bytes: int = field(default=0, kw_only=True)
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "total_ram_bytes": int(self.total_ram_bytes),
            "memory_budget_bytes": (
                None
                if self.memory_budget_bytes is None
                else int(self.memory_budget_bytes)
            ),
            "usable_bytes": int(self.usable_bytes),
            "model_weights_bytes": int(self.model_weights_bytes),
            "ngram_table_streamed_bytes": int(self.ngram_table_streamed_bytes),
            "kv_bytes_per_token": int(self.kv_bytes_per_token),
            "kv_quantization": self.kv_quantization,
            "compute_mode": self.compute_mode,
            "kv_mode": self.kv_mode,
            "lanes": int(self.lanes),
            "kv_bytes_per_token_effective": int(self.kv_bytes_per_token_effective),
            "aux_bytes_per_token": int(self.aux_bytes_per_token),
            "fixed_cache_bytes": int(self.fixed_cache_bytes),
            "prefill_transient_bytes_per_token": int(
                self.prefill_transient_bytes_per_token
            ),
            **({"attention_kv_copy_bytes_per_token": self.attention_kv_copy_bytes_per_token}
               if self.attention_kv_copy_bytes_per_token else {}),
            "mtp_history_bytes_per_token": int(self.mtp_history_bytes_per_token),
            **({"coarse_draft_vocab_bytes": int(self.coarse_draft_vocab_bytes)}
               if self.coarse_draft_vocab_bytes else {}),
            **({"block_drafter_bytes": int(self.block_drafter_bytes)}
               if self.block_drafter_bytes else {}),
            **({"ple_pinned_metadata_bytes": int(self.ple_pinned_metadata_bytes)}
               if self.ple_pinned_metadata_bytes else {}),
            **({"block_drafter_ring_bytes_per_token": int(self.block_drafter_ring_bytes_per_token)}
               if self.block_drafter_ring_bytes_per_token else {}),
            **({"block_drafter_ring_fixed_bytes": int(self.block_drafter_ring_fixed_bytes)}
               if self.block_drafter_ring_fixed_bytes else {}),
            **({"block_drafter_tap_transient_bytes": int(self.block_drafter_tap_transient_bytes)}
               if self.block_drafter_tap_transient_bytes else {}),
            **({"gdn_undo_snapshot_bytes": int(self.gdn_undo_snapshot_bytes)}
               if self.gdn_undo_snapshot_bytes else {}),
            "os_headroom_bytes": int(self.os_headroom_bytes),
            "model_fits": self.model_fits,
            "context_window_fit": int(self.context_window_fit),
            "context_window_resolved": int(self.context_window_resolved),
            "context_machine_bound": self.context_machine_bound,
            "context_overcommitted": self.context_overcommitted,
            "kv_reserve_tokens": int(self.kv_reserve_tokens),
            "kv_reserve_bytes": int(self.kv_reserve_bytes),
            "bank_idle_max_bytes": int(self.bank_idle_max_bytes),
            "bank_steady_bytes": int(self.bank_steady_bytes),
            "runtime_transients_bytes": int(self.runtime_transients_bytes),
            "bank_floor_bytes": int(self.bank_floor_bytes),
            "tight_machine": bool(self.tight_machine),
            "headroom_bytes": int(self.headroom_bytes),
            "notes": list(self.notes),
        }


def _unavailable(reason: str) -> MemoryPlan:
    return MemoryPlan(available=False, unavailable_reason=reason)


def plan_memory(
    *,
    total_ram_bytes: int | None,
    model_weights_bytes: int | None,
    kv_bytes_per_token: int = DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
    kv_quantization: str = "off",
    compute_mode: Any = "lossless",
    kv_mode: Any = None,
    model_max_context: int | None = None,
    requested_context: int | None = None,
    dense_decode_ceiling: int | None = None,
    memory_budget_bytes: int | None = None,
    usable_bytes_override: int | None = None,
    ngram_table_streamed_bytes: int = 0,
    aux_bytes_per_token: int = 0,
    fixed_cache_bytes: int = 0,
    prefill_transient_bytes_per_token: int = 0,
    attention_kv_copy_bytes_per_token: int = 0,
    usable_bytes_explicit: bool = False,
    resident_floor_bytes: int | None = None,
    tight_machine_measured: bool = False,
    mtp_history_bytes_per_token: int = 0,
    runtime_transients_bytes: int | None = None,
    tight_runtime_transients_bytes: int | None = None,
    tight_window_tokens: int | None = None,
    turn_reserve_bytes: int = 0,
    tight_turn_reserve_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    headless_max: bool = False,
    explicit_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
    lanes: int = 1,
    coarse_draft_vocab_bytes: int = 0,
    block_drafter_bytes: int = 0,
    ple_pinned_metadata_bytes: int = 0,
    block_drafter_ring_bytes_per_token: int = 0,
    block_drafter_ring_fixed_bytes: int = 0,
    block_drafter_tap_transient_bytes: int = 0,
    gdn_undo_snapshot_bytes: int = 0,
    include_mtp_history_in_fit: bool = False,
    enforce_os_headroom_floor: bool | None = None,
) -> MemoryPlan:
    """Solve the machine's memory geometry.

    ``memory_budget_bytes`` (--memory-budget / MTPLX_MEMORY_BUDGET)
    substitutes for machine RAM when tighter — the one knob that scales
    the whole stack down, and the way a 128 GB dev box tests a 48 GB
    seat. ``usable_bytes_override`` lets the server pass the Metal memory
    limit it actually configured instead of this module's mirror of the
    default formula; with ``usable_bytes_explicit`` (the operator set
    MTPLX_MEMORY_LIMIT_BYTES) that limit is the engine budget both ways,
    bounded by the machine (#443: a 96 GB seat serving a 69 GiB pack).
    ``resident_floor_bytes`` is the wired floor a family declares (weights
    plus working margin); when it exceeds the 75% rule the envelope is
    everything outside the system reserve (``engine_envelope_bytes``), the
    same number the Metal caps configure, on a real seat and on a seat
    simulated with --memory-budget alike. A machine that cannot fund the
    bank floor still runs a pack no heavier than the measured one
    (``TIGHT_MACHINE_MAX_WEIGHTS_BYTES``), or a pack that stamps its own
    tight-machine peaks (``tight_machine_measured``). A lighter such pack
    whose floor leaves it less context than that rule grants a heavier
    one yields its floor too, so a lighter pack never plans a smaller
    window than a heavier pack of the same geometry.
    ``runtime_transients_bytes`` is the runtime reserve a family measured for
    itself (Inkling 2 Mini: its prefill working set at its own chunk width);
    every other family keeps the flat ``RUNTIME_TRANSIENTS_BYTES``.
    ``tight_runtime_transients_bytes`` is that reserve under the tight rule,
    for a family that keeps less on a tight machine (Inkling 2 Mini: two
    restore checkpoints instead of eight); None keeps one reserve for both.
    ``tight_window_tokens``: the most context the tight rule grants a family
    whose tight-machine reserve is measured (``tight_machine_measured``) and
    charged to every request, in place of one block plus the bank floor net
    of the margin (``tight_ceiling``). The floor then yields wherever keeping
    it would leave a window under that size, never above it, so the window
    still only grows with the budget.
    ``turn_reserve_bytes``: what the server's admission bills the next turn of
    a conversation that fills the window, beyond the read's reserve and the
    per-token price (Inkling 2 Mini: state the conversation already holds,
    which the bill counts again). The window then stops where that turn is
    still admitted, against the engine budget itself as the admission
    compares, so the bank floor and the tight margin are room the turn may
    use: a window is one every conversation in it can take its next turn
    in. ``tight_turn_reserve_bytes`` is that bill under the tight rule; None
    keeps one for both. Zero, the default, leaves every other family's plan
    as it was.
    """
    bd_tap_transient = max(0, int(block_drafter_tap_transient_bytes))
    runtime_transients = (
        (
            RUNTIME_TRANSIENTS_BYTES
            if runtime_transients_bytes is None
            else max(0, int(runtime_transients_bytes))
        )
        + bd_tap_transient
    )
    if total_ram_bytes is None or int(total_ram_bytes) <= 0:
        return _unavailable("total_ram_unknown")
    if model_weights_bytes is None or int(model_weights_bytes) <= 0:
        return _unavailable("model_weights_unknown")
    kv_per_token = max(1, int(kv_bytes_per_token))
    quant = str(kv_quantization or "off").strip().lower() or "off"
    mode = normalize_compute_mode(compute_mode)
    resolved_kv_mode = _resolve_effective_kv_mode(compute_mode, kv_mode=kv_mode)
    n_lanes = max(1, int(lanes))
    if resolved_kv_mode == "qsa_sym_int8" and (mode == "lossless" or n_lanes > 1):
        # Lossless and concurrent dense QSA batching never credit packed INT8 KV.
        resolved_kv_mode = "lossless"
        kv_effective = kv_per_token
    else:
        factor = kv_byte_factor_for_mode(
            compute_mode, kv_quantization=quant, kv_mode=resolved_kv_mode if kv_mode is not None else None
        )
        kv_effective = max(1, int(kv_per_token * factor))
    coarse_vocab = max(0, int(coarse_draft_vocab_bytes))
    block_drafter = max(0, int(block_drafter_bytes))
    ple_pinned_meta = max(0, int(ple_pinned_metadata_bytes))
    gdn_undo = max(0, int(gdn_undo_snapshot_bytes))

    total_ram = int(total_ram_bytes)
    budget = None if memory_budget_bytes is None else int(memory_budget_bytes)
    if budget is not None and budget > 0:
        planning_ram = min(total_ram, budget)
    else:
        planning_ram = total_ram
        budget = None
    effective_wired = (
        0
        if (
            wired_limit_bytes is None
            and budget is not None
            and planning_ram < total_ram
        )
        else wired_limit_bytes
    )
    resolved_override = usable_bytes_override
    resolved_explicit = bool(usable_bytes_explicit)
    if explicit_limit_bytes is not None and int(explicit_limit_bytes) > 0:
        if resolved_override is None or not resolved_explicit:
            resolved_override = int(explicit_limit_bytes)
            resolved_explicit = True
    has_explicit_override = (
        resolved_explicit
        and resolved_override is not None
        and int(resolved_override) > 0
    )
    usable_source = "formula"
    if resolved_override is not None and int(resolved_override) > 0:
        # The override is the Metal limit the server actually configured,
        # computed from the REAL machine. Under a tighter --memory-budget
        # the formula on the planning RAM must still win, or a simulated
        # 48G seat would inherit the 128G box's 96G envelope. An operator's
        # explicit limit (MTPLX_MEMORY_LIMIT_BYTES) is the engine budget in
        # both directions, bounded by the machine and physical OS headroom
        # floor: issue #443's 96 GB seat runs a 69.2 GiB pack under an 80G
        # limit that the 72G formula refused as "does not fit".
        override = int(resolved_override)
        envelope = (
            max_engine_bytes(
                planning_ram,
                wired_limit_bytes=effective_wired,
                allow_raised_wired_uplift=allow_raised_wired_uplift,
            )
            if headless_max
            else engine_envelope_bytes(
                planning_ram,
                resident_floor_bytes=resident_floor_bytes,
                wired_limit_bytes=effective_wired,
                allow_raised_wired_uplift=allow_raised_wired_uplift,
            )
        )
        if resolved_explicit and planning_ram >= total_ram:
            usable = min(override, total_ram)
            if headless_max:
                usable = min(usable, envelope)
            usable_source = "metal_limit"
        else:
            usable = min(override, envelope)
            if headless_max or (
                usable == override and (resolved_explicit or override < envelope)
            ):
                usable_source = "metal_limit"
    elif headless_max:
        usable = max_engine_bytes(
            planning_ram,
            wired_limit_bytes=effective_wired,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        )
        usable_source = "metal_limit"
    else:
        usable = engine_envelope_bytes(
            planning_ram,
            resident_floor_bytes=resident_floor_bytes,
            wired_limit_bytes=effective_wired,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        )
    # Enforce the physical OS headroom floor automatically whenever an explicit
    # limit or headless max is active so startup fit and final plans agree with
    # admission_envelope_bytes / plan_unified_admission, while preserving legacy
    # raw allocator semantics on default non-explicit calls unless requested.
    apply_os_floor = (
        bool(enforce_os_headroom_floor)
        if enforce_os_headroom_floor is not None
        else bool(has_explicit_override or headless_max)
    )
    if apply_os_floor:
        explicit_for_floor = int(resolved_override) if has_explicit_override else None
        os_floor = _effective_admission_os_floor_bytes(
            total_ram,
            resident_floor_bytes=resident_floor_bytes,
            wired_limit_bytes=wired_limit_bytes,
            headless_max=headless_max,
            explicit_limit_bytes=explicit_for_floor,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
            memory_budget_bytes=budget,
        )
        usable = min(usable, max(0, planning_ram - os_floor))
    os_headroom = max(0, planning_ram - usable)
    if usable_source == "formula":
        base_usable = usable_engine_bytes(
            planning_ram,
            wired_limit_bytes=effective_wired,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
        )
        if usable > base_usable:
            usable_source = "resident_floor"
        elif usable > _ram_share_bytes(planning_ram):
            usable_source = "wired_limit"

    weights = int(model_weights_bytes)
    notes: list[str] = []

    # --- context window fit -------------------------------------------------
    # Per-token cost = KV + family aux (QSA streams, MTP-head KV) + the peak
    # prefill transient, which for QSA hybrids is LINEAR in context, not the
    # flat legacy constant (#393: 262K admitted with 2.4x phantom headroom
    # because the transient was priced at 3 GiB while the indexer's dense
    # lane peaks at ~27 GB there).
    # Weights + coarse draft vocab are charged ONCE across concurrent lanes;
    # per-slot KV, aux, MTP history (when unified fit enabled), fixed cache,
    # and GDN undo snapshots scale with ``n_lanes``.
    aux_pt = max(0, int(aux_bytes_per_token))
    bd_ring_pt = max(0, int(block_drafter_ring_bytes_per_token))
    bd_ring_fixed = max(0, int(block_drafter_ring_fixed_bytes))
    mtp_hist_pt = max(0, int(mtp_history_bytes_per_token))
    mtp_fit_pt = mtp_hist_pt if include_mtp_history_in_fit else 0
    transient_pt = max(0, int(prefill_transient_bytes_per_token))
    kv_copy_pt = max(0, int(attention_kv_copy_bytes_per_token))
    per_slot_committed_pt = kv_effective + aux_pt + mtp_fit_pt + bd_ring_pt
    per_token = n_lanes * per_slot_committed_pt + transient_pt + kv_copy_pt
    fixed_cache = max(0, int(fixed_cache_bytes))
    shared_resident = weights + coarse_vocab + block_drafter + ple_pinned_meta
    per_slot_fixed_total = n_lanes * (fixed_cache + gdn_undo + bd_ring_fixed)
    kv_budget = (
        usable
        - shared_resident
        - per_slot_fixed_total
        - runtime_transients
        - BANK_FLOOR_BYTES
    )
    fit_raw = _align_down(max(0, kv_budget) // per_token)
    # The next turn of a conversation that fills the window must be admitted
    # too (``turn_reserve_bytes``): where its bill is more than the bank floor
    # leaves, the window stops lower.
    turn_reserve = max(0, int(turn_reserve_bytes or 0))
    turn_bound = False
    if turn_reserve:
        turn_fit = _align_down(
            max(
                0,
                usable
                - shared_resident
                - per_slot_fixed_total
                - runtime_transients
                - turn_reserve,
            )
            // per_token
        )
        if turn_fit < fit_raw:
            fit_raw, turn_bound = turn_fit, True
    model_fits = fit_raw >= CONTEXT_FLOOR_TOKENS
    model_cap = int(model_max_context) if model_max_context else None
    transients = runtime_transients
    bank_floor = BANK_FLOOR_BYTES
    tight_machine = False
    if (
        n_lanes == 1
        and (tight_machine_measured or weights <= TIGHT_MACHINE_MAX_WEIGHTS_BYTES)
    ):
        tight_reserve = (
            runtime_transients
            if tight_runtime_transients_bytes is None
            else max(0, int(tight_runtime_transients_bytes))
        )
        tight_transients = tight_reserve + TIGHT_MACHINE_MARGIN_BYTES
        # In Lossless mode, legacy q8 paged KV did not lower tight-machine peak
        # below the paged ceiling, so keep dense kv_per_token; explicit S-Mode
        # tiered KV actively quantizes pages and retains kv_effective.
        tight_kv_rate = (
            kv_effective
            if (mode != "lossless" or resolved_kv_mode != "lossless")
            else kv_per_token
        )
        tight_per_token = tight_kv_rate + aux_pt + mtp_fit_pt + bd_ring_pt + transient_pt + kv_copy_pt
        tight_budget = usable - shared_resident - per_slot_fixed_total - tight_transients
        tight_ceiling = _align_down(
            (
                CONTEXT_FLOOR_TOKENS * per_token
                - 1
                + BANK_FLOOR_BYTES
                - TIGHT_MACHINE_MARGIN_BYTES
            )
            // tight_per_token
        )
        if tight_machine_measured and tight_window_tokens:
            tight_ceiling = max(tight_ceiling, _align_down(int(tight_window_tokens)))
        tight_own = _align_down(max(0, tight_budget) // tight_per_token)
        # The next turn under this rule: with no floor and no margin kept, as
        # the admission compares, only its own bill counts.
        tight_turn = (
            turn_reserve
            if tight_turn_reserve_bytes is None
            else max(0, int(tight_turn_reserve_bytes))
        )
        tight_turn_bound = False
        if tight_turn:
            turn_own = _align_down(
                max(
                    0,
                    usable
                    - shared_resident
                    - per_slot_fixed_total
                    - tight_reserve
                    - tight_turn,
                )
                // tight_per_token
            )
            tight_turn_bound = turn_own < min(tight_own, tight_ceiling)
            tight_own = min(tight_own, turn_own)
        tight_fit = min(tight_own, tight_ceiling)
        if (
            tight_fit >= CONTEXT_FLOOR_TOKENS
            and tight_fit > fit_raw
            and (model_cap is None or fit_raw < model_cap)
        ):
            model_fits = True
            tight_machine = True
            fit_raw = tight_fit
            turn_bound, turn_reserve = tight_turn_bound, tight_turn
            transients = tight_transients
            bank_floor = 0
            # The reserve and the server's admission arithmetic read this
            # rate; under the paged ceiling the measured Lossless KV is dense.
            kv_effective = tight_kv_rate
            notes.append(
                "tight machine: the session bank has no floor (the warm "
                "cache yields fully to live KV; restores come from SSD) and "
                + (
                    f"KV is priced for {mode}; "
                    if mode != "lossless"
                    else "KV is counted at its dense width; "
                )
                + f"weights {weights / GIB:.1f}"
                f" GiB + runtime {tight_transients / GIB:.2f} GiB leave "
                f"{tight_budget / GIB:.2f} GiB for KV under the "
                f"{usable / GIB:.1f} GiB engine budget"
                + (
                    f"; the window stops at {tight_ceiling} tokens, the most "
                    "this rule grants a pack that cannot fund the floor"
                    if tight_own > tight_ceiling
                    else ""
                )
            )
    if turn_bound and model_fits and (model_cap is None or fit_raw < model_cap):
        notes.append(
            f"context window {fit_raw} leaves room for the next turn of a "
            "conversation that fills it (the admission bills that turn "
            f"{turn_reserve / GIB:.2f} GiB of state the conversation holds)"
        )
    if not model_fits:
        notes.append(
            "model does not fit: weights + minimum runtime need "
            f"{(shared_resident + per_slot_fixed_total + runtime_transients + BANK_FLOOR_BYTES + per_token * CONTEXT_FLOOR_TOKENS) / GIB:.1f}"
            f" GiB but the engine budget is {usable / GIB:.1f} GiB"
            + (
                ""
                if usable_source != "formula"
                else "; MTPLX_MEMORY_LIMIT_BYTES sets the engine budget past the"
                " default envelope (swap past the fit is then yours)"
            )
        )
        fit_raw = CONTEXT_FLOOR_TOKENS

    context_fit = fit_raw if model_cap is None else min(fit_raw, model_cap)
    machine_bound = model_cap is not None and fit_raw < model_cap

    if requested_context is not None and int(requested_context) > 0:
        resolved = int(requested_context)
        overcommitted = resolved > fit_raw
    else:
        resolved = context_fit
        overcommitted = False
    if machine_bound and not overcommitted:
        notes.append(
            f"context window {resolved} is machine-bound "
            f"(model supports {model_cap}); larger windows would swap on "
            f"{planning_ram / GIB:.0f} GiB"
        )
    if overcommitted:
        notes.append(
            f"requested context {resolved} exceeds the machine fit "
            f"{fit_raw}: KV at the full window needs "
            f"{resolved * kv_effective / GIB:.1f} GiB; expect cache "
            "shedding and, past the fit, swap"
        )

    # --- bank budgets -------------------------------------------------------
    # Steady-state KV projection: a session may hold the whole committed
    # window, so the bank's advertised under-load budget subtracts the KV
    # and the family's per-token working set (QSA streams, the MTP head's KV)
    # of the resolved window. It used to stop at the dense-decode ceiling
    # and count KV alone (#525: a 262K window on 64 GB reserved 157K tokens,
    # and the committed rest rode the paged lane unpriced).
    # ``dense_decode_ceiling`` no longer narrows it: the paged lane past the
    # ceiling holds the same tokens. The runtime ceiling
    # (bank_dynamic_ceiling) still reads the live working set.
    reserve_tokens = int(resolved)
    kv_reserve = per_slot_fixed_total + n_lanes * reserve_tokens * (kv_effective + aux_pt + mtp_fit_pt + bd_ring_pt)
    bank_idle = usable - shared_resident - transients
    bank_idle = max(bank_floor, min(BANK_CAP_BYTES, bank_idle))
    bank_steady = usable - shared_resident - transients - kv_reserve
    bank_steady = max(bank_floor, min(BANK_CAP_BYTES, bank_steady))
    headroom = max(0, usable - shared_resident - transients - kv_reserve - bank_steady)

    return MemoryPlan(
        available=True,
        total_ram_bytes=total_ram,
        memory_budget_bytes=budget,
        usable_bytes=usable,
        model_weights_bytes=weights,
        ngram_table_streamed_bytes=max(0, int(ngram_table_streamed_bytes)),
        kv_bytes_per_token=kv_per_token,
        kv_quantization=quant,
        kv_bytes_per_token_effective=kv_effective,
        aux_bytes_per_token=aux_pt,
        fixed_cache_bytes=fixed_cache,
        prefill_transient_bytes_per_token=transient_pt,
        attention_kv_copy_bytes_per_token=kv_copy_pt,
        mtp_history_bytes_per_token=mtp_hist_pt,
        compute_mode=mode,
        kv_mode=resolved_kv_mode,
        lanes=n_lanes,
        coarse_draft_vocab_bytes=coarse_vocab,
        block_drafter_bytes=block_drafter,
        ple_pinned_metadata_bytes=ple_pinned_meta,
        block_drafter_ring_bytes_per_token=bd_ring_pt,
        block_drafter_ring_fixed_bytes=bd_ring_fixed,
        block_drafter_tap_transient_bytes=bd_tap_transient,
        gdn_undo_snapshot_bytes=gdn_undo,
        os_headroom_bytes=os_headroom,
        model_fits=model_fits,
        context_window_fit=context_fit,
        context_window_resolved=resolved,
        context_machine_bound=machine_bound,
        context_overcommitted=overcommitted,
        kv_reserve_tokens=reserve_tokens,
        kv_reserve_bytes=kv_reserve,
        bank_idle_max_bytes=bank_idle,
        bank_steady_bytes=bank_steady,
        runtime_transients_bytes=transients,
        bank_floor_bytes=bank_floor,
        tight_machine=tight_machine,
        headroom_bytes=headroom,
        usable_source=usable_source,
        notes=tuple(notes),
    )


def transient_reserve_bytes(
    peak_bytes: int, active_bytes: int, *, play_bytes: int | None = None
) -> int:
    """Headroom to hold back from the bank for the next allocation spike.

    The static RUNTIME_TRANSIENTS_BYTES (3 GiB) underestimates a deep
    chunked prefill: measured peak-over-active reached 12.4 GiB at 73k ctx
    (2026-08-29 receipts), so the bank kept entries while the allocator
    peak kissed 0.992-1.001 of the Metal limit — which is what tripped the
    warning banner (allocator trigger 0.97) on every deep coding turn.
    Reserve what this process has actually spiked (clamped: never below
    the static floor, capped so one pathological turn cannot starve the
    bank forever), so entries demote to SSD BEFORE the next spike can
    slam the ceiling.

    ``peak_bytes`` is the allocator's lifetime high-water; ``active`` is
    now. Their difference overstates the instantaneous spike when active
    has since fallen — overstating is the safe direction here (an extra
    SSD restore costs seconds; a ceiling kiss costs the banner plus shed
    churn on every long turn) — but only up to a point: on a model whose
    weights leave little play (Flash-Next: 77 G weights against a 96 GiB
    limit leaves ~18 G), an uncapped lifetime spike would permanently eat
    the whole bank budget after one deep turn. ``play_bytes``
    (usable − weights) caps the reserve at half the play, so the warm
    cache always keeps at least the other half.
    """
    spike = max(0, int(peak_bytes) - max(0, int(active_bytes)))
    cap = TRANSIENT_RESERVE_CAP_BYTES
    if play_bytes is not None and int(play_bytes) > 0:
        cap = min(cap, max(RUNTIME_TRANSIENTS_BYTES, int(play_bytes) // 2))
    return max(RUNTIME_TRANSIENTS_BYTES, min(cap, spike))


def bank_dynamic_ceiling(
    plan: MemoryPlan,
    working_set_bytes: int,
    *,
    transient_bytes: int | None = None,
) -> int:
    """The bank budget right now, given what live requests actually hold.

    ``working_set_bytes`` is live KV + generation transients as measured
    by the server's memory attribution (active - weights - bank). Idle
    machine: the full idle max — the warm cache takes everything free.
    A 150k-token session materializes 10 GiB of KV: the ceiling walks
    down and the guard demotes bank entries to SSD ahead of any swap.
    This is the "guard that turns on": zero effect until commitments
    actually grow, then caches yield in eviction order — never the live
    request.

    ``transient_bytes`` overrides the static spike reserve with an
    observed one (transient_reserve_bytes) so the ceiling anticipates the
    real prefill high-water instead of the 3 GiB guess.
    """
    if not plan.available:
        return BANK_CAP_BYTES
    static = int(getattr(plan, "runtime_transients_bytes", RUNTIME_TRANSIENTS_BYTES))
    reserve = static if transient_bytes is None else max(static, int(transient_bytes))
    ceiling = (
        plan.usable_bytes
        - plan.model_weights_bytes
        - int(getattr(plan, "coarse_draft_vocab_bytes", 0))
        - int(getattr(plan, "block_drafter_bytes", 0))
        - int(getattr(plan, "ple_pinned_metadata_bytes", 0))
        - reserve
        - max(0, int(working_set_bytes))
    )
    floor = int(getattr(plan, "bank_floor_bytes", BANK_FLOOR_BYTES))
    return max(floor, min(int(plan.bank_idle_max_bytes), ceiling))


def describe_plan(plan: MemoryPlan) -> str:
    """One human line for the serve banner / doctor / app tooltip."""
    if not plan.available:
        return f"memory plan unavailable ({plan.unavailable_reason})"
    ram = plan.total_ram_bytes / GIB
    budget = (
        ""
        if plan.memory_budget_bytes is None
        else f" (budget {plan.memory_budget_bytes / GIB:.0f}G)"
    )
    line = (
        f"{ram:.0f}G Mac{budget}: engine budget "
        f"{plan.usable_bytes / GIB:.1f}G"
        + (" (Metal limit)" if plan.usable_source == "metal_limit" else "")
        + (
            " (iogpu.wired_limit_mb)"
            if plan.usable_source == "wired_limit"
            else ""
        )
        + (
            " (RAM minus the system reserve: the weights sit above the 75% rule)"
            if plan.usable_source == "resident_floor"
            else ""
        )
        + ", weights "
        f"{plan.model_weights_bytes / GIB:.1f}G, context "
        f"{plan.context_window_resolved}"
        + (" (machine-bound)" if plan.context_machine_bound else "")
        + (" (OVERCOMMITTED)" if plan.context_overcommitted else "")
        + f", session bank up to {plan.bank_idle_max_bytes / GIB:.1f}G"
    )
    if plan.bank_steady_bytes < plan.bank_idle_max_bytes:
        line += (
            f" (yields to {plan.bank_steady_bytes / GIB:.1f}G under "
            "long-context load)"
        )
    if plan.ngram_table_streamed_bytes > 0:
        line += (
            f", n-gram table {plan.ngram_table_streamed_bytes / GIB:.1f}G "
            "streamed from SSD (not wired)"
        )
    if plan.tight_machine:
        line += " (tight machine: no bank floor, restores from SSD)"
    if not plan.model_fits:
        line += " — MODEL DOES NOT FIT"
    return line


# ---------------------------------------------------------------------------
# V3 Unified Physical Admission Budget & Concurrency Lane Planner (B6, P2-10, T8)


_FUSED_QSA_SPARSE_FLASH_MODEL_TYPES = frozenset(
    {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"}
)
_FUSED_QSA_DICT_DEFAULT_TYPES = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"}
)


def _is_qwen4_fused_qsa_family(config: dict | None) -> bool:
    """True for Qwen4 QSA families that run tiled fused sparse prefill/decode."""
    mt = _model_type_from_config(config)
    return mt in _FUSED_QSA_SPARSE_FLASH_MODEL_TYPES and _qsa_geometry(config) is not None


@dataclass(frozen=True)
class ModelMemoryProfile:
    """Model memory descriptor feeding ``plan_unified_admission`` and ``recommended_max_lanes``."""

    model_weights_bytes: int
    config: dict[str, Any] = field(default_factory=dict)
    compute_mode: Any = "lossless"
    kv_mode: Any = None
    kv_layout: str = "token_major"
    profile_digest: str = ""
    has_mtp: bool | None = None
    has_coarse_draft_vocab: bool = False
    coarse_draft_vocab_bits: int = 3
    coarse_draft_vocab_group_size: int = 64
    has_gdn_undo_snapshot: bool = True
    model_max_context: int | None = None
    page_size_tokens: int = DEFAULT_KV_PAGE_SIZE_TOKENS
    cow_tail_pages: int = 1
    fused_qsa_sparse_flash: bool | None = None
    sparse_crossover_tokens: int | None = None
    kv_bytes_per_token_override: int | None = None
    fixed_cache_bytes_override: int | None = None
    block_drafter_bytes: int = 0
    ple_pinned_metadata_bytes: int = 0
    drafter_path: str | None = None


def _profile_to_config_and_meta(
    model_profile: Any,
    *,
    model_weights_bytes: int | None = None,
    compute_mode: Any = None,
    kv_mode: Any = None,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """Normalize ``ExecutionProfile``, ``ModelMemoryProfile``, or HF config dict."""
    if isinstance(model_profile, ModelMemoryProfile):
        weights = (
            int(model_weights_bytes)
            if model_weights_bytes is not None
            else int(model_profile.model_weights_bytes)
        )
        raw_mode = model_profile.compute_mode if compute_mode is None else compute_mode
        mode = normalize_compute_mode(raw_mode)
        raw_kv = model_profile.kv_mode if kv_mode is None else kv_mode
        if raw_kv is None and mode != "lossless" and normalize_kv_mode(model_profile.kv_layout) == "qsa_sym_int8":
            raw_kv = "qsa_sym_int8"
        kv_runtime_flag = _extract_kv_quant_runtime_enabled(raw_mode)
        kv_mode_explicit = raw_kv is not None and not _runtime_kv_quant_disabled(raw_kv)
        resolved_kv = _resolve_effective_kv_mode(
            raw_mode,
            kv_mode=raw_kv,
        )
        resolved_fused_qsa = (
            _is_qwen4_fused_qsa_family(model_profile.config)
            if model_profile.fused_qsa_sparse_flash is None
            else bool(model_profile.fused_qsa_sparse_flash)
        )
        meta = {
            "compute_mode": mode,
            "kv_mode": resolved_kv,
            "kv_mode_explicit": kv_mode_explicit,
            "kv_quant_runtime_enabled": kv_runtime_flag,
            "kv_layout": model_profile.kv_layout,
            "profile_digest": model_profile.profile_digest,
            "has_mtp": model_profile.has_mtp,
            "has_coarse_draft_vocab": model_profile.has_coarse_draft_vocab,
            "coarse_draft_vocab_bits": model_profile.coarse_draft_vocab_bits,
            "coarse_draft_vocab_group_size": model_profile.coarse_draft_vocab_group_size,
            "has_gdn_undo_snapshot": model_profile.has_gdn_undo_snapshot,
            "model_max_context": model_profile.model_max_context,
            "page_size_tokens": model_profile.page_size_tokens,
            "cow_tail_pages": model_profile.cow_tail_pages,
            "fused_qsa_sparse_flash": resolved_fused_qsa,
            "sparse_crossover_tokens": model_profile.sparse_crossover_tokens,
            "kv_bytes_per_token_override": model_profile.kv_bytes_per_token_override,
            "fixed_cache_bytes_override": model_profile.fixed_cache_bytes_override,
            "block_drafter_bytes": max(0, int(model_profile.block_drafter_bytes)),
            "ple_pinned_metadata_bytes": max(
                0, int(model_profile.ple_pinned_metadata_bytes)
            ),
            "drafter_path": model_profile.drafter_path,
        }
        return dict(model_profile.config), weights, meta

    if isinstance(model_profile, Mapping):
        profile_dict = dict(model_profile)
        weights = int(
            model_weights_bytes
            if model_weights_bytes is not None
            else (
                profile_dict.get("model_weights_bytes")
                or profile_dict.get("weights_bytes")
                or 0
            )
        )
        raw_mode = (
            profile_dict.get("compute_mode", "lossless")
            if compute_mode is None
            else compute_mode
        )
        mode = normalize_compute_mode(raw_mode)
        kv_runtime_flag = _extract_kv_quant_runtime_enabled(raw_mode)
        if kv_runtime_flag is None:
            kv_runtime_flag = _extract_kv_quant_runtime_enabled(profile_dict)
        if kv_mode is None:
            # A serialized SModeProfile dict carries both kv_mode and
            # kv_quant_runtime_enabled=False; never treat that serialized
            # profile field as an explicit user KV override.
            raw_kv = (
                None
                if _runtime_kv_quant_disabled(profile_dict)
                else profile_dict.get("kv_mode")
            )
            if raw_kv is None and mode != "lossless" and normalize_kv_mode(profile_dict.get("kv_layout")) == "qsa_sym_int8":
                raw_kv = "qsa_sym_int8"
        else:
            raw_kv = kv_mode
        kv_mode_explicit = raw_kv is not None and not _runtime_kv_quant_disabled(raw_kv)
        resolved_kv = (
            "lossless"
            if (raw_kv is None and kv_runtime_flag is False)
            else _resolve_effective_kv_mode(raw_mode, kv_mode=raw_kv)
        )
        raw_fused_qsa = profile_dict.get("fused_qsa_sparse_flash")
        if raw_fused_qsa is None:
            resolved_fused_qsa = (
                _model_type_from_config(profile_dict) in _FUSED_QSA_DICT_DEFAULT_TYPES
                and _qsa_geometry(profile_dict) is not None
            )
        else:
            resolved_fused_qsa = bool(raw_fused_qsa)
        meta = {
            "compute_mode": mode,
            "kv_mode": resolved_kv,
            "kv_mode_explicit": kv_mode_explicit,
            "kv_quant_runtime_enabled": kv_runtime_flag,
            "kv_layout": str(profile_dict.get("kv_layout") or "token_major"),
            "profile_digest": str(profile_dict.get("profile_digest") or ""),
            "has_mtp": profile_dict.get("has_mtp"),
            "has_coarse_draft_vocab": bool(profile_dict.get("has_coarse_draft_vocab", False)),
            "coarse_draft_vocab_bits": int(profile_dict.get("coarse_draft_vocab_bits", 3)),
            "coarse_draft_vocab_group_size": int(
                profile_dict.get("coarse_draft_vocab_group_size", 64)
            ),
            "has_gdn_undo_snapshot": bool(profile_dict.get("has_gdn_undo_snapshot", True)),
            "model_max_context": profile_dict.get("model_max_context"),
            "page_size_tokens": int(
                profile_dict.get("page_size_tokens", DEFAULT_KV_PAGE_SIZE_TOKENS)
            ),
            "cow_tail_pages": int(profile_dict.get("cow_tail_pages", 1)),
            "fused_qsa_sparse_flash": resolved_fused_qsa,
            "sparse_crossover_tokens": profile_dict.get("sparse_crossover_tokens"),
            "kv_bytes_per_token_override": profile_dict.get("kv_bytes_per_token_override"),
            "fixed_cache_bytes_override": profile_dict.get("fixed_cache_bytes_override"),
            "block_drafter_bytes": max(0, int(profile_dict.get("block_drafter_bytes") or 0)),
            "ple_pinned_metadata_bytes": max(
                0, int(profile_dict.get("ple_pinned_metadata_bytes") or 0)
            ),
            "drafter_path": profile_dict.get("drafter_path"),
        }
        return profile_dict, weights, meta

    # Duck-type C1 ExecutionProfile without creating a hard import cycle.
    if hasattr(model_profile, "model_type") and hasattr(model_profile, "hidden_size"):
        n_attn = int(getattr(model_profile, "num_attention_layers", 0))
        n_rec = int(getattr(model_profile, "num_recurrent_layers", 0))
        layer_types = ["linear_attention"] * n_rec + ["full_attention"] * n_attn
        cfg: dict[str, Any] = {
            "model_type": str(getattr(model_profile, "model_type")),
            "hidden_size": int(getattr(model_profile, "hidden_size")),
            "num_hidden_layers": int(getattr(model_profile, "num_layers", len(layer_types))),
            "layer_types": layer_types,
            "num_attention_heads": int(getattr(model_profile, "num_attention_heads", 0)),
            "num_key_value_heads": int(getattr(model_profile, "num_kv_heads", 0)),
            "head_dim": int(getattr(model_profile, "head_dim", 0)),
            "vocab_size": int(getattr(model_profile, "vocab_size", 0)),
            "linear_num_key_heads": int(getattr(model_profile, "linear_key_heads", 0)),
            "linear_num_value_heads": int(getattr(model_profile, "linear_value_heads", 0)),
            "linear_key_head_dim": int(getattr(model_profile, "linear_key_dim", 0)),
            "linear_value_head_dim": int(getattr(model_profile, "linear_value_dim", 0)),
            "linear_conv_kernel_dim": int(getattr(model_profile, "conv_kernel_dim", 0)),
            "indexer_n_heads": int(getattr(model_profile, "indexer_n_heads", 0)),
            "indexer_kv_heads": int(getattr(model_profile, "indexer_kv_heads", 0)),
            "indexer_head_dim": int(getattr(model_profile, "indexer_head_dim", 0)),
            "indexer_budget": int(getattr(model_profile, "indexer_budget", 0)),
            "indexer_compress_ratio": int(getattr(model_profile, "indexer_compress_ratio", 0)),
            "mtp_num_hidden_layers": int(getattr(model_profile, "mtp_layers", 0)),
        }
        weights = int(
            model_weights_bytes
            if model_weights_bytes is not None
            else getattr(model_profile, "model_weights_bytes", 0)
        )
        raw_mode = (
            getattr(model_profile, "compute_mode", "lossless")
            if compute_mode is None
            else compute_mode
        )
        mode = normalize_compute_mode(raw_mode)
        kv_layout_attr = getattr(model_profile, "kv_layout", "token_major")
        kv_layout_str = (
            kv_layout_attr.wire_name
            if hasattr(kv_layout_attr, "wire_name")
            else str(kv_layout_attr)
        )
        raw_kv = getattr(model_profile, "kv_mode", None) if kv_mode is None else kv_mode
        if raw_kv is None and mode != "lossless" and normalize_kv_mode(kv_layout_str) == "qsa_sym_int8":
            raw_kv = "qsa_sym_int8"
        kv_runtime_flag = _extract_kv_quant_runtime_enabled(raw_mode)
        kv_mode_explicit = raw_kv is not None and not _runtime_kv_quant_disabled(raw_kv)
        resolved_kv = _resolve_effective_kv_mode(
            raw_mode,
            kv_mode=raw_kv,
        )
        fused_attr = getattr(model_profile, "fused_qsa_sparse_flash", None)
        resolved_fused_qsa = (
            _is_qwen4_fused_qsa_family(cfg) if fused_attr is None else bool(fused_attr)
        )
        meta = {
            "compute_mode": mode,
            "kv_mode": resolved_kv,
            "kv_mode_explicit": kv_mode_explicit,
            "kv_quant_runtime_enabled": kv_runtime_flag,
            "kv_layout": kv_layout_str,
            "profile_digest": str(getattr(model_profile, "profile_digest", "")),
            "has_mtp": int(getattr(model_profile, "mtp_layers", 0)) > 0,
            "has_coarse_draft_vocab": bool(getattr(model_profile, "coarse_draft_vocab", False)),
            "coarse_draft_vocab_bits": 3,
            "coarse_draft_vocab_group_size": 64,
            "has_gdn_undo_snapshot": n_rec > 0,
            "model_max_context": None,
            "page_size_tokens": int(
                getattr(model_profile, "kv_page_size", DEFAULT_KV_PAGE_SIZE_TOKENS)
            ),
            "cow_tail_pages": 1,
            "fused_qsa_sparse_flash": resolved_fused_qsa,
            "sparse_crossover_tokens": None,
            "kv_bytes_per_token_override": None,
            "fixed_cache_bytes_override": None,
            "block_drafter_bytes": max(0, int(getattr(model_profile, "block_drafter_bytes", 0) or 0)),
            "ple_pinned_metadata_bytes": max(
                0, int(getattr(model_profile, "ple_pinned_metadata_bytes", 0) or 0)
            ),
            "drafter_path": getattr(model_profile, "drafter_path", None),
        }
        return cfg, weights, meta

    raise TypeError(
        "model_profile must be a ModelMemoryProfile, ExecutionProfile, or config dict"
    )


@dataclass(frozen=True)
class UnifiedAdmissionBudget:
    """Single coherent physical byte budget for startup, admission, and concurrency (B6).

    Invariants:
    * Immutable resident weights + coarse draft vocab are charged ONCE across lanes.
    * Per-slot KV, GDN recurrent state, QSA raw/pooled-key mirror, committed draft
      history, pre-round GDN undo snapshot, and COW tail scale with ``lanes``.
    * Actual per-family kernel transient peak NEVER applies QSA's per-context
      coefficient to dense/non-QSA models.
    * OS/driver headroom floor is strictly enforced on 8 GB and 16 GB Macs.
    """

    admitted: bool
    total_ram_bytes: int
    usable_engine_bytes: int
    os_headroom_bytes: int
    lanes: int
    context_tokens: int
    compute_mode: str
    kv_layout: str
    profile_digest: str

    # Charged ONCE across all lanes
    resident_weights_bytes: int
    coarse_draft_vocab_bytes: int

    # Charged per slot (totals across all ``lanes``)
    committed_kv_bytes: int
    committed_gdn_bytes: int
    committed_qsa_aux_bytes: int
    committed_mtp_history_bytes: int
    gdn_undo_snapshot_bytes: int
    cow_tail_bytes: int

    # Transient peak + remaining bank/headroom
    transient_peak_bytes: int
    bank_budget_bytes: int
    remaining_headroom_bytes: int

    # Per-token & paging details
    kv_bytes_per_token_effective: int
    qsa_aux_bytes_per_token: int
    mtp_history_bytes_per_token: int
    per_slot_bytes: int
    page_size_tokens: int
    pre_reserved_pages: int
    cow_tail_pages: int
    is_qsa: bool
    block_drafter_bytes: int = field(default=0, kw_only=True)
    ple_pinned_metadata_bytes: int = field(default=0, kw_only=True)
    block_drafter_ring_bytes: int = field(default=0, kw_only=True)

    @property
    def fixed_commitments_bytes(self) -> int:
        """One-time shared resident commitments charged once across all lanes."""
        return (
            self.resident_weights_bytes
            + self.coarse_draft_vocab_bytes
            + self.block_drafter_bytes
            + self.ple_pinned_metadata_bytes
        )

    @property
    def committed_aux_bytes(self) -> int:
        return (
            self.committed_gdn_bytes
            + self.committed_qsa_aux_bytes
            + self.committed_mtp_history_bytes
        )

    @property
    def total_projected_peak_bytes(self) -> int:
        return (
            self.fixed_commitments_bytes
            + self.block_drafter_ring_bytes
            + self.committed_kv_bytes
            + self.committed_aux_bytes
            + self.gdn_undo_snapshot_bytes
            + self.cow_tail_bytes
            + self.transient_peak_bytes
        )

    def to_storage_admission(self, *, visibility_epoch: int = 0) -> Any:
        """Convert to frozen Contract C5 ``StorageAdmission``."""
        from .engine.contracts import (
            BANK_SCHEMA_VERSION,
            StorageAdmission,
            StorageBackend,
            parse_compute_mode,
            parse_kv_layout,
        )

        return StorageAdmission(
            profile_digest=self.profile_digest,
            bank_schema_version=BANK_SCHEMA_VERSION,
            storage_backend=StorageBackend.ORDINARY_PAGED,
            compute_mode=parse_compute_mode(self.compute_mode),
            kv_layout=parse_kv_layout(self.kv_layout),
            admitted=self.admitted,
            granted_lanes=self.lanes if self.admitted else 0,
            granted_context_tokens=self.context_tokens if self.admitted else 0,
            pre_reserved_pages=self.pre_reserved_pages if self.admitted else 0,
            cow_tail_pages=self.cow_tail_pages,
            page_size_tokens=self.page_size_tokens,
            total_ram_bytes=self.total_ram_bytes,
            usable_engine_bytes=self.usable_engine_bytes,
            resident_weights_bytes=self.resident_weights_bytes,
            committed_kv_bytes=self.committed_kv_bytes,
            committed_aux_bytes=self.committed_aux_bytes,
            transient_peak_bytes=self.transient_peak_bytes,
            os_headroom_bytes=self.os_headroom_bytes,
            bank_budget_bytes=self.bank_budget_bytes,
            visibility_epoch=visibility_epoch,
            cow_tail_bytes=self.cow_tail_bytes,
            coarse_draft_vocab_bytes=self.coarse_draft_vocab_bytes,
            gdn_undo_snapshot_bytes=self.gdn_undo_snapshot_bytes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "total_ram_bytes": self.total_ram_bytes,
            "usable_engine_bytes": self.usable_engine_bytes,
            "os_headroom_bytes": self.os_headroom_bytes,
            "lanes": self.lanes,
            "context_tokens": self.context_tokens,
            "compute_mode": self.compute_mode,
            "kv_layout": self.kv_layout,
            "profile_digest": self.profile_digest,
            "resident_weights_bytes": self.resident_weights_bytes,
            "coarse_draft_vocab_bytes": self.coarse_draft_vocab_bytes,
            **({"block_drafter_bytes": self.block_drafter_bytes}
               if self.block_drafter_bytes else {}),
            **({"ple_pinned_metadata_bytes": self.ple_pinned_metadata_bytes}
               if self.ple_pinned_metadata_bytes else {}),
            **({"block_drafter_ring_bytes": self.block_drafter_ring_bytes}
               if self.block_drafter_ring_bytes else {}),
            "committed_kv_bytes": self.committed_kv_bytes,
            "committed_gdn_bytes": self.committed_gdn_bytes,
            "committed_qsa_aux_bytes": self.committed_qsa_aux_bytes,
            "committed_mtp_history_bytes": self.committed_mtp_history_bytes,
            "gdn_undo_snapshot_bytes": self.gdn_undo_snapshot_bytes,
            "cow_tail_bytes": self.cow_tail_bytes,
            "transient_peak_bytes": self.transient_peak_bytes,
            "total_projected_peak_bytes": self.total_projected_peak_bytes,
            "bank_budget_bytes": self.bank_budget_bytes,
            "remaining_headroom_bytes": self.remaining_headroom_bytes,
            "kv_bytes_per_token_effective": self.kv_bytes_per_token_effective,
            "qsa_aux_bytes_per_token": self.qsa_aux_bytes_per_token,
            "mtp_history_bytes_per_token": self.mtp_history_bytes_per_token,
            "per_slot_bytes": self.per_slot_bytes,
            "page_size_tokens": self.page_size_tokens,
            "pre_reserved_pages": self.pre_reserved_pages,
            "cow_tail_pages": self.cow_tail_pages,
            "is_qsa": self.is_qsa,
        }


def plan_unified_admission(
    *,
    total_ram_bytes: int,
    model_profile: Any,
    context_len: int,
    lanes: int = 1,
    model_weights_bytes: int | None = None,
    compute_mode: Any = None,
    kv_mode: Any = None,
    chunk_size: int = 2048,
    wired_limit_bytes: int | None = None,
    resident_floor_bytes: int | None = None,
    headless_max: bool = False,
    explicit_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
    memory_budget_bytes: int | None = None,
    include_coarse_draft_vocab: bool | None = None,
    coarse_draft_vocab_bits: int | None = None,
    include_gdn_undo_snapshot: bool | None = None,
    fused_qsa_sparse_flash: bool | None = None,
    sparse_crossover_tokens: int | None = None,
    block_drafter_bytes: int | None = None,
    ple_pinned_metadata_bytes: int | None = None,
    phase: str = "steady_decode",
    drafter_path: str | os.PathLike[str] | None = None,
    drafter_spec: Any | None = None,
    include_block_drafter_ring: bool = True,
) -> UnifiedAdmissionBudget:
    """Compute one unified physical byte budget for startup, admission, and lanes."""
    config, weights, meta = _profile_to_config_and_meta(
        model_profile,
        model_weights_bytes=model_weights_bytes,
        compute_mode=compute_mode,
        kv_mode=kv_mode,
    )
    total_ram = max(0, int(total_ram_bytes))
    planning_ram, _effective_wired, _budget_tighter = _resolve_planning_ram_and_wired(
        total_ram,
        memory_budget_bytes=memory_budget_bytes,
        wired_limit_bytes=wired_limit_bytes,
    )
    n_lanes = max(1, int(lanes))
    ctx = max(0, int(context_len))
    mode = meta["compute_mode"]
    resolved_kv_mode = meta["kv_mode"]

    usable = admission_envelope_bytes(
        total_ram,
        resident_floor_bytes=resident_floor_bytes,
        wired_limit_bytes=wired_limit_bytes,
        headless_max=headless_max,
        explicit_limit_bytes=explicit_limit_bytes,
        allow_raised_wired_uplift=allow_raised_wired_uplift,
        memory_budget_bytes=memory_budget_bytes,
    )
    os_headroom = max(0, planning_ram - usable)

    kv_raw = (
        int(meta["kv_bytes_per_token_override"])
        if meta["kv_bytes_per_token_override"] is not None
        else (dense_kv_bytes_per_token_from_config(config) or DEFAULT_DENSE_KV_BYTES_PER_TOKEN)
    )
    is_qsa = _qsa_geometry(config) is not None
    is_nemochonk = _is_nemochonk_config(config)
    phase_norm = str(phase or "steady_decode").strip().lower().replace("-", "_")
    # QSA models disable runtime tiered rot8 KV quantization unless the
    # caller explicitly activates sym-INT8 QSA KV in S-Mode solo lanes.
    # Never credit packed INT8 bytes during Lossless, cold dense prefill,
    # layer-wise conversion overlap, or dense concurrent batching (lanes > 1).
    # Mistral 5 Nano already accounts for native FP8 DSA KV in kv_raw (5,280 B/tok).
    effective_kv_mode = resolved_kv_mode
    qsa_conversion_overlap_bytes = 0
    if is_qsa and effective_kv_mode == "qsa_sym_int8":
        if mode == "lossless" or n_lanes > 1 or phase_norm in {"cold_prefill", "dense_batch", "concurrent", "batched"}:
            effective_kv_mode = "lossless"
        elif phase_norm in {"conversion", "cold_prefill_conversion"}:
            geo = _qsa_geometry(config)
            if geo is not None:
                _n_qsa, _idx_d, _rat, _kv_h, _hd = geo
                qsa_conversion_overlap_bytes = int(2 * _kv_h * (_hd + 4) * ctx)
            effective_kv_mode = "lossless"
    elif (
        (is_qsa or is_nemochonk or meta.get("kv_quant_runtime_enabled") is False)
        and not meta.get("kv_mode_explicit", False)
        and meta.get("kv_quant_runtime_enabled") is not True
    ):
        effective_kv_mode = "lossless"
    if is_qsa and effective_kv_mode == "qsa_sym_int8":
        kv_effective = max(1, qsa_sym_int8_kv_bytes_per_token_from_config(config))
    else:
        kv_effective = max(
            1,
            int(kv_raw * kv_byte_factor_for_mode(mode, kv_mode=effective_kv_mode)),
        )
    qsa_aux_pt = qsa_aux_bytes_per_token_from_config(
        config,
        has_mtp=meta["has_mtp"],
        compute_mode=mode,
        kv_mode=effective_kv_mode,
    )
    mtp_hist_pt = mtp_history_bytes_per_token_from_config(
        config,
        compute_mode=mode,
        kv_mode=effective_kv_mode,
    )

    per_slot_gdn = (
        int(meta["fixed_cache_bytes_override"])
        if meta["fixed_cache_bytes_override"] is not None
        else gdn_state_bytes_from_config(config, compute_mode=mode)
    )
    use_undo = (
        meta["has_gdn_undo_snapshot"]
        if include_gdn_undo_snapshot is None
        else bool(include_gdn_undo_snapshot)
    )
    per_slot_gdn_undo = (
        per_slot_gdn
        if (use_undo and per_slot_gdn > 0)
        else gdn_undo_snapshot_bytes_from_config(config, compute_mode=mode, speculative=use_undo)
    )

    nano_head = resolve_nemochonk_draft_head_layout(
        config,
        mtp_enabled=meta["has_mtp"],
    )
    if include_coarse_draft_vocab is None:
        if meta["has_coarse_draft_vocab"]:
            use_coarse = True
            coarse_bits = (
                int(meta["coarse_draft_vocab_bits"])
                if coarse_draft_vocab_bits is None
                else int(coarse_draft_vocab_bits)
            )
            coarse_gs = int(meta["coarse_draft_vocab_group_size"])
        elif nano_head.shared_shortlist_bytes > 0:
            use_coarse = True
            coarse_bits = (
                int(nano_head.shared_shortlist_bits)
                if coarse_draft_vocab_bits is None
                else int(coarse_draft_vocab_bits)
            )
            coarse_gs = int(nano_head.shared_shortlist_group_size)
        else:
            use_coarse = False
            coarse_bits = (
                int(meta["coarse_draft_vocab_bits"])
                if coarse_draft_vocab_bits is None
                else int(coarse_draft_vocab_bits)
            )
            coarse_gs = int(meta["coarse_draft_vocab_group_size"])
    else:
        use_coarse = bool(include_coarse_draft_vocab)
        default_bits = (
            int(nano_head.shared_shortlist_bits)
            if nano_head.is_nemochonk and not meta["has_coarse_draft_vocab"]
            else int(meta["coarse_draft_vocab_bits"])
        )
        coarse_bits = (
            default_bits
            if coarse_draft_vocab_bits is None
            else int(coarse_draft_vocab_bits)
        )
        coarse_gs = (
            int(nano_head.shared_shortlist_group_size)
            if nano_head.is_nemochonk and not meta["has_coarse_draft_vocab"]
            else int(meta["coarse_draft_vocab_group_size"])
        )
    coarse_vocab_bytes = coarse_draft_vocab_bytes_from_config(
        config,
        bits=coarse_bits,
        group_size=coarse_gs,
        enabled=use_coarse,
    )

    page_size = max(1, int(meta["page_size_tokens"]))
    cow_pages = max(0, int(meta["cow_tail_pages"]))
    pages_per_slot = (ctx + page_size - 1) // page_size if ctx > 0 else 0
    pre_reserved_pages = n_lanes * pages_per_slot

    per_slot_kv = ctx * kv_effective
    per_slot_qsa = ctx * qsa_aux_pt
    per_slot_mtp = ctx * mtp_hist_pt
    per_slot_cow = cow_pages * page_size * (kv_effective + qsa_aux_pt + mtp_hist_pt)
    per_slot_total = (
        per_slot_kv
        + per_slot_gdn
        + per_slot_qsa
        + per_slot_mtp
        + per_slot_gdn_undo
        + per_slot_cow
    )

    use_fused_qsa = (
        bool(meta["fused_qsa_sparse_flash"])
        if fused_qsa_sparse_flash is None
        else bool(fused_qsa_sparse_flash)
    )
    resolved_sparse_crossover = (
        meta.get("sparse_crossover_tokens")
        if sparse_crossover_tokens is None
        else sparse_crossover_tokens
    )
    transient_peak = (
        family_transient_peak_bytes(
            config,
            model_weights_bytes=weights,
            context_tokens=ctx,
            chunk_size=chunk_size,
            lanes=n_lanes,
            fused_qsa_sparse_flash=use_fused_qsa,
            sparse_crossover_tokens=resolved_sparse_crossover,
        )
        + qsa_conversion_overlap_bytes
    )

    total_kv = n_lanes * per_slot_kv
    total_gdn = n_lanes * per_slot_gdn
    total_qsa = n_lanes * per_slot_qsa
    total_mtp = n_lanes * per_slot_mtp
    total_undo = n_lanes * per_slot_gdn_undo
    total_cow = n_lanes * per_slot_cow

    resolved_drafter_path = (
        drafter_path if drafter_path is not None else meta.get("drafter_path")
    )
    resolved_ple_pin_bytes = max(
        0,
        int(
            meta.get("ple_pinned_metadata_bytes", 0)
            if ple_pinned_metadata_bytes is None
            else ple_pinned_metadata_bytes
        ),
    )
    if block_drafter_bytes is not None:
        resolved_bd_bytes = max(0, int(block_drafter_bytes))
        bd_active = resolved_bd_bytes > 0
    else:
        meta_bd = max(0, int(meta.get("block_drafter_bytes", 0)))
        if meta_bd > 0:
            resolved_bd_bytes = meta_bd
            bd_active = True
        elif resolved_drafter_path is not None or drafter_spec is not None:
            resolved_bd_bytes = block_drafter_weights_bytes(
                config,
                drafter_path=resolved_drafter_path,
                active=True,
                mtp_enabled=meta["has_mtp"],
            )
            bd_active = resolved_bd_bytes > 0
        else:
            resolved_bd_bytes = 0
            bd_active = False
    per_slot_bd_ring = 0
    total_bd_ring = 0
    bd_tap_transient = 0
    if (
        bd_active
        and include_block_drafter_ring
        and block_drafter_has_unbounded_layers(
            config, drafter_path=resolved_drafter_path, drafter_spec=drafter_spec
        )
    ):
        per_slot_bd_ring = block_drafter_ring_bytes(
            config,
            context_len=ctx,
            drafter_path=resolved_drafter_path,
            drafter_spec=drafter_spec,
        )
        bd_tap_transient = block_drafter_prefill_transient_bytes(
            config,
            chunk_size=min(ctx, chunk_size) if ctx > 0 else 0,
            drafter_path=resolved_drafter_path,
            drafter_spec=drafter_spec,
        )
        total_bd_ring = n_lanes * per_slot_bd_ring
        per_slot_total += per_slot_bd_ring
        transient_peak += bd_tap_transient

    projected_peak = (
        weights
        + coarse_vocab_bytes
        + resolved_bd_bytes
        + resolved_ple_pin_bytes
        + total_bd_ring
        + total_kv
        + total_gdn
        + total_qsa
        + total_mtp
        + total_undo
        + total_cow
        + transient_peak
    )
    min_os_floor = _effective_admission_os_floor_bytes(
        total_ram,
        resident_floor_bytes=resident_floor_bytes,
        wired_limit_bytes=wired_limit_bytes,
        headless_max=headless_max,
        explicit_limit_bytes=explicit_limit_bytes,
        allow_raised_wired_uplift=allow_raised_wired_uplift,
        memory_budget_bytes=memory_budget_bytes,
    )
    admitted = (
        weights > 0
        and usable > 0
        and projected_peak <= usable
        and os_headroom >= min_os_floor
    )
    surplus = max(0, usable - projected_peak)
    bank_budget = min(BANK_CAP_BYTES, surplus) if admitted else 0
    remaining_headroom = max(0, surplus - bank_budget)

    return UnifiedAdmissionBudget(
        admitted=admitted,
        total_ram_bytes=total_ram,
        usable_engine_bytes=usable,
        os_headroom_bytes=os_headroom,
        lanes=n_lanes,
        context_tokens=ctx,
        compute_mode=mode,
        kv_layout=meta["kv_layout"],
        profile_digest=meta["profile_digest"],
        resident_weights_bytes=weights,
        coarse_draft_vocab_bytes=coarse_vocab_bytes,
        committed_kv_bytes=total_kv,
        committed_gdn_bytes=total_gdn,
        committed_qsa_aux_bytes=total_qsa,
        committed_mtp_history_bytes=total_mtp,
        gdn_undo_snapshot_bytes=total_undo,
        cow_tail_bytes=total_cow,
        transient_peak_bytes=transient_peak,
        bank_budget_bytes=bank_budget,
        remaining_headroom_bytes=remaining_headroom,
        kv_bytes_per_token_effective=kv_effective,
        qsa_aux_bytes_per_token=qsa_aux_pt,
        mtp_history_bytes_per_token=mtp_hist_pt,
        per_slot_bytes=per_slot_total,
        page_size_tokens=page_size,
        pre_reserved_pages=pre_reserved_pages,
        cow_tail_pages=cow_pages,
        is_qsa=is_qsa,
        block_drafter_bytes=resolved_bd_bytes,
        ple_pinned_metadata_bytes=resolved_ple_pin_bytes,
        block_drafter_ring_bytes=total_bd_ring,
    )


def _ram_tier_max_lanes(ram_gb: float) -> int:
    """Keep 8-32 GB Macs conservative while allowing 64-512 GB Macs up to 32..64 lanes."""
    gb = float(ram_gb)
    if gb <= 16.0:
        return 8
    if gb <= 32.0:
        return 16
    if gb <= 64.0:
        return 32
    return MAX_CONCURRENT_LANES


def recommended_max_lanes(
    ram_gb: int | float,
    model_profile: Any,
    context_len: int,
    *,
    model_weights_bytes: int | None = None,
    compute_mode: Any = None,
    kv_mode: Any = None,
    max_lanes_cap: int = MAX_CONCURRENT_LANES,
    chunk_size: int = 2048,
    wired_limit_bytes: int | None = None,
    resident_floor_bytes: int | None = None,
    headless_max: bool = False,
    explicit_limit_bytes: int | None = None,
    allow_raised_wired_uplift: bool | None = None,
    memory_budget_bytes: int | None = None,
    include_coarse_draft_vocab: bool | None = None,
    coarse_draft_vocab_bits: int | None = None,
    include_gdn_undo_snapshot: bool | None = None,
    fused_qsa_sparse_flash: bool | None = None,
    sparse_crossover_tokens: int | None = None,
    block_drafter_bytes: int | None = None,
    ple_pinned_metadata_bytes: int | None = None,
) -> int:
    """Planner-priced maximum concurrent lanes for Wave 2 batching (T8).

    Charges immutable resident weights, coarse draft vocab, active block
    drafter, and pinned PLE metadata ONCE, scales per-slot KV + GDN + QSA +
    MTP history + GDN undo snapshot + COW tail across lanes, enforces the
    OS/driver headroom floor, and returns the largest lane count in
    ``[0, max_lanes_cap]`` whose projected peak fits ``usable_engine_bytes``.
    Returns ``0`` when even a single lane does not fit.
    """
    total_ram = int(float(ram_gb) * GIB)
    cap = max(1, min(MAX_CONCURRENT_LANES, int(max_lanes_cap), _ram_tier_max_lanes(float(ram_gb))))
    resolved_fused_qsa = fused_qsa_sparse_flash
    if (
        resolved_fused_qsa is None
        and isinstance(model_profile, dict)
        and "fused_qsa_sparse_flash" not in model_profile
        and _is_qwen4_fused_qsa_family(model_profile)
    ):
        resolved_fused_qsa = True
    best = 0
    for lanes in range(1, cap + 1):
        budget = plan_unified_admission(
            total_ram_bytes=total_ram,
            model_profile=model_profile,
            context_len=context_len,
            lanes=lanes,
            model_weights_bytes=model_weights_bytes,
            compute_mode=compute_mode,
            kv_mode=kv_mode,
            chunk_size=chunk_size,
            wired_limit_bytes=wired_limit_bytes,
            resident_floor_bytes=resident_floor_bytes,
            headless_max=headless_max,
            explicit_limit_bytes=explicit_limit_bytes,
            allow_raised_wired_uplift=allow_raised_wired_uplift,
            memory_budget_bytes=memory_budget_bytes,
            include_coarse_draft_vocab=include_coarse_draft_vocab,
            coarse_draft_vocab_bits=coarse_draft_vocab_bits,
            include_gdn_undo_snapshot=include_gdn_undo_snapshot,
            fused_qsa_sparse_flash=resolved_fused_qsa,
            sparse_crossover_tokens=sparse_crossover_tokens,
            block_drafter_bytes=block_drafter_bytes,
            ple_pinned_metadata_bytes=ple_pinned_metadata_bytes,
        )
        if not budget.admitted:
            break
        best = lanes
    return best
