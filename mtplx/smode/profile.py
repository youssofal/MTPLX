# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-In S-Mode Immutable Profile, Family-Aware Lever Matrix, and Zero-Leak Telemetry.

Design invariants:
  1. Strictly opt-in (default ``ComputeMode.LOSSLESS``). Importing this module
     never imports MLX, never compiles any Metal pipeline, and never allocates
     any GPU buffer.
  2. Immutable load-time ``SModeProfile`` (frozen dataclass) — compute mode is
     bound at model load and cannot mutate per-request on shared weights or KV.
  3. Family-aware asymmetric speed upside:
       - Dense & Full-KV models (4B, 9B, 27B, 35B-A3B, Inkling, Gemma 4):
         tiered rotated INT8 KV (Standard) or K5V4 KV (Extreme), prefill-only
         dynamic INT8 activation linear (W4A8/W8A8), and block-32 Dv-axis GDN
         recurrent state compression (when GDN layers exist).
       - QSA sparse-attention models (Flash-Next, Qwen4 Dense & MoE):
         INT8 rotated QSA pooled-key mirror & scorer (Standard/Extreme),
         tiered rotated INT8 KV (Standard, ~1.94x smaller KV storage) or K5V4
         KV (Extreme, ~2.90x smaller KV storage), prefill-only W4A8/W8A8,
         block-32 Dv-axis GDN state compression, plus opt-in relaxed
         speculative acceptance in Extreme (with mandatory measured KL receipt).
  4. Law 1 Vision Exemption: vision towers ALWAYS remain untouched BF16/FP16
     even in ``SMODE_EXTREME``.
  5. Zero-Leak Telemetry (P1-15): ``smode_pipelines_built()`` and
     ``smode_bytes_allocated()`` remain strictly 0 during any lossless run.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Mapping, Sequence

from mtplx.engine.contracts import (
    BANK_SCHEMA_VERSION,
    ChipTier,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    parse_compute_mode,
)

# ----------------------------------------------------------------- constants

SMODE_SCHEMA_VERSION: int = 1

MODEL_FAMILY_DENSE_FULL_KV: str = "dense_full_kv"
MODEL_FAMILY_QSA_SPARSE: str = "qsa_sparse"

VISION_PRECISION_BF16_UNTOUCHED: str = "bf16_untouched"
VISION_PRECISION_FP16_UNTOUCHED: str = "fp16_untouched"
ALLOWED_VISION_PRECISIONS: frozenset[str] = frozenset(
    {VISION_PRECISION_BF16_UNTOUCHED, VISION_PRECISION_FP16_UNTOUCHED}
)

KV_MODE_LOSSLESS: str = "lossless"
KV_MODE_ROT_INT8: str = "rot_int8"
KV_MODE_ROT_K5V4: str = "rot_k5v4"

QSA_INDEX_MODE_OFF: str = "off"
QSA_INDEX_MODE_ROT_INT8: str = "rot_int8"

SPECULATION_DFLASH2: str = "dflash2_block_draft"
SPECULATION_NATIVE_MTP: str = "native_mtp"
SPECULATION_AUTOREGRESSIVE: str = "autoregressive"

KV_RUNTIME_POLICY_OFF_LOSSLESS: str = "off_lossless"
KV_RUNTIME_POLICY_OFF_QSA: str = "off_qsa_fixed_budget"
KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE: str = "above_64k_or_ram_pressure"

DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT: int = 65536


@dataclass(frozen=True)
class SModeFamilyRecipe:
    """Per-model-family S-Mode lever & speculation categorization.

    Each family declares explicitly which speed/memory levers actually win on
    real hardware (and which stay OFF because they add overhead without decode
    speedup — e.g. KV quantization on QSA models with a fixed 2,048-token
    decode budget, or dense W4A8 verify patching on widened HC MoEs).
    """

    recipe_id: str
    attention_class: str
    primary_speculation: str
    fallback_speculation: str
    kv_quant_runtime_enabled: bool
    kv_quant_runtime_policy: str
    kv_compiled_verify_min_context: int
    q4_verify_packs_enabled: bool
    qsa_index_rot8_enabled: bool
    moe_prefill_w4a8_enabled: bool
    small_batch_dense_w4a8_enabled: bool
    gdn_dv_compress_enabled: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "attention_class": self.attention_class,
            "primary_speculation": self.primary_speculation,
            "fallback_speculation": self.fallback_speculation,
            "kv_quant_runtime_enabled": self.kv_quant_runtime_enabled,
            "kv_quant_runtime_policy": self.kv_quant_runtime_policy,
            "kv_compiled_verify_min_context": self.kv_compiled_verify_min_context,
            "q4_verify_packs_enabled": self.q4_verify_packs_enabled,
            "qsa_index_rot8_enabled": self.qsa_index_rot8_enabled,
            "moe_prefill_w4a8_enabled": self.moe_prefill_w4a8_enabled,
            "small_batch_dense_w4a8_enabled": self.small_batch_dense_w4a8_enabled,
            "gdn_dv_compress_enabled": self.gdn_dv_compress_enabled,
            "rationale": self.rationale,
        }


SMODE_FAMILY_RECIPES: dict[str, SModeFamilyRecipe] = {
    "qwen4_moe": SModeFamilyRecipe(
        recipe_id="qwen4_moe",
        attention_class=MODEL_FAMILY_QSA_SPARSE,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_NATIVE_MTP,
        kv_quant_runtime_enabled=False,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_OFF_QSA,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=True,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=False,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen4-35B-A3B uses DFlash2 block drafting (fallback native MTP) + QSA "
            "rot-INT8 scorer (Q4 verify packs stay opt-in via MTPLX_SMODE_Q4_VERIFY_PACKS=1); "
            "runtime tiered KV quant stays OFF because QSA caps decode reads at 2,048 tokens."
        ),
    ),
    "qwen4_exp": SModeFamilyRecipe(
        recipe_id="qwen4_exp",
        attention_class=MODEL_FAMILY_QSA_SPARSE,
        primary_speculation=SPECULATION_NATIVE_MTP,
        fallback_speculation=SPECULATION_DFLASH2,
        kv_quant_runtime_enabled=False,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_OFF_QSA,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=True,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=False,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.8-Flash-Next uses compiled 1-CB native MTP by default + QSA rot-INT8 "
            "scorer (Q4 verify packs stay opt-in via MTPLX_SMODE_Q4_VERIFY_PACKS=1); "
            "runtime tiered KV quant stays OFF because QSA caps decode reads at 2,048 tokens."
        ),
    ),
    "qwen4": SModeFamilyRecipe(
        recipe_id="qwen4",
        attention_class=MODEL_FAMILY_QSA_SPARSE,
        primary_speculation=SPECULATION_NATIVE_MTP,
        fallback_speculation=SPECULATION_DFLASH2,
        kv_quant_runtime_enabled=False,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_OFF_QSA,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=True,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen4 Dense uses native MTP / DFlash2 + QSA rot-INT8 scorer; runtime KV "
            "quant stays OFF for decode speed (reserved for 262K-1M capacity planning)."
        ),
    ),
    "qwen3_8": SModeFamilyRecipe(
        recipe_id="qwen3_8",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_NATIVE_MTP,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.8-27B (Full-KV, 65.5 KB/tok) uses DFlash2 + small-batch dense W4A8; "
            "tiered rot-INT8 KV engages above 64K (or RAM pressure) on all chips M1-M5 "
            "so compiled verify stays fast below 64K."
        ),
    ),
    "qwen3_6_moe": SModeFamilyRecipe(
        recipe_id="qwen3_6_moe",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_NATIVE_MTP,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=True,
        small_batch_dense_w4a8_enabled=False,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.6-35B-A3B (Full-KV MoE, 20.5 KB/tok) uses DFlash2 + MoE prefill W4A8; "
            "tiered rot-INT8 KV engages above 64K (or RAM pressure) to preserve compiled verify."
        ),
    ),
    "qwen3_6": SModeFamilyRecipe(
        recipe_id="qwen3_6",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_NATIVE_MTP,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.6 Dense uses DFlash2 + small-batch dense W4A8; tiered rot-INT8 KV "
            "engages above 64K (or low-RAM pressure) across M1-M5."
        ),
    ),
    "qwen3_5_moe": SModeFamilyRecipe(
        recipe_id="qwen3_5_moe",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_NATIVE_MTP,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=True,
        small_batch_dense_w4a8_enabled=False,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.5 MoE (Full-KV) uses DFlash2 + MoE prefill W4A8; tiered rot-INT8 KV "
            "engages above 64K (or RAM pressure) across M1-M5."
        ),
    ),
    "qwen3_5": SModeFamilyRecipe(
        recipe_id="qwen3_5",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_AUTOREGRESSIVE,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=True,
        rationale=(
            "Qwen3.5 Dense uses DFlash2 + small-batch dense W4A8; tiered rot-INT8 KV "
            "engages above 64K (or low-RAM pressure) across M1-M5."
        ),
    ),
    "inkling": SModeFamilyRecipe(
        recipe_id="inkling",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_AUTOREGRESSIVE,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=False,
        rationale=(
            "Inkling-2-Mini uses DFlash2 + temporal_order_kv fast lane; tiered rot-INT8 "
            "KV engages above 64K (or RAM pressure)."
        ),
    ),
    "nemochonk": SModeFamilyRecipe(
        recipe_id="nemochonk",
        attention_class="gdp_dsa",
        primary_speculation=SPECULATION_NATIVE_MTP,
        fallback_speculation=SPECULATION_DFLASH2,
        kv_quant_runtime_enabled=False,
        kv_quant_runtime_policy="off_native_fp8",
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=False,
        gdn_dv_compress_enabled=False,
        rationale="Nano owns its projection packs, FP8 sparse KV and FP32 recurrent state.",
    ),
    "generic_dense": SModeFamilyRecipe(
        recipe_id="generic_dense",
        attention_class=MODEL_FAMILY_DENSE_FULL_KV,
        primary_speculation=SPECULATION_DFLASH2,
        fallback_speculation=SPECULATION_AUTOREGRESSIVE,
        kv_quant_runtime_enabled=True,
        kv_quant_runtime_policy=KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
        kv_compiled_verify_min_context=DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
        q4_verify_packs_enabled=False,
        qsa_index_rot8_enabled=False,
        moe_prefill_w4a8_enabled=False,
        small_batch_dense_w4a8_enabled=True,
        gdn_dv_compress_enabled=False,
        rationale=(
            "Generic Full-KV model uses tiered rot-INT8 KV above 64K (or RAM pressure) "
            "and small-batch dense W4A8."
        ),
    ),
}


def _normalize_family_token(raw: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(raw or "").strip().lower()).strip("_")


def resolve_smode_family_recipe(
    model_type: str,
    *,
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
    num_recurrent_layers: int | None = None,
    model_name: str | None = None,
    has_mtp: bool | None = None,
    num_experts: int | None = None,
) -> SModeFamilyRecipe:
    """Resolve the explicit per-family S-Mode recipe for ``model_type``."""
    mt = _normalize_family_token(model_type)
    mn = _normalize_family_token(model_name)
    if mt in {
        "nemochonk", "nemochonk_text", "nemochonk_nano",
        "mistral_large5", "mistral_large5_text", "mistral5",
    }:
        return SMODE_FAMILY_RECIPES["nemochonk"]
    is_moe = (
        ("moe" in mt)
        or ("moe" in mn)
        or ("a3b" in mn)
        or (num_experts is not None and int(num_experts) > 1)
    )
    if "flash_next" in mt or "flash_next" in mn or mt in ("qwen4_exp", "qwen4_exp_text"):
        return SMODE_FAMILY_RECIPES["qwen4_exp"]
    if (
        mt in ("qwen4_moe", "qwen4_moe_text")
        or (mt.startswith("qwen4") and is_moe)
        or ("qwen4" in mn and is_moe)
    ):
        return SMODE_FAMILY_RECIPES["qwen4_moe"]
    if mt == "qwen4" or mt.startswith("qwen4_") or "qwen4" in mn:
        return SMODE_FAMILY_RECIPES["qwen4"]
    if mt.startswith("qwen3_8") or "bonsai" in mt or "qwen3_8" in mn or "bonsai" in mn:
        return SMODE_FAMILY_RECIPES["qwen3_8"]
    if mt.startswith("qwen3_6") or "qwen3_6" in mn:
        return SMODE_FAMILY_RECIPES["qwen3_6_moe" if is_moe else "qwen3_6"]
    if mt.startswith("qwen3_5") and is_moe:
        return SMODE_FAMILY_RECIPES["qwen3_5_moe"]
    if mt.startswith("qwen3_5"):
        # Installed Qwen3.8-27B packs ship with model_type="qwen3_5_text" and a
        # native MTP head (mtp_num_hidden_layers >= 1), whereas Qwen3.5 dense
        # has no native MTP head.
        if has_mtp is True and "qwen3_5" not in mn:
            return SMODE_FAMILY_RECIPES["qwen3_8"]
        return SMODE_FAMILY_RECIPES["qwen3_5"]
    if mt.startswith("mimo"):
        return SMODE_FAMILY_RECIPES["qwen3_5"]
    if "inkling" in mt or "inkling" in mn:
        return SMODE_FAMILY_RECIPES["inkling"]
    family = _infer_model_family(mt, has_qsa=has_qsa, indexer_n_heads=indexer_n_heads)
    if family == MODEL_FAMILY_QSA_SPARSE:
        return SMODE_FAMILY_RECIPES["qwen4_moe" if is_moe else "qwen4"]
    has_gdn = _infer_has_gdn(mt, num_recurrent_layers=num_recurrent_layers)
    if has_gdn:
        return SMODE_FAMILY_RECIPES["qwen3_5_moe" if is_moe else "qwen3_5"]
    return SMODE_FAMILY_RECIPES["generic_dense"]

_QSA_MODEL_TYPE_PREFIXES: tuple[str, ...] = (
    "qwen4",
    "qwen4_exp",
    "qwen4_moe",
    "qwen4_text",
    "qwen4_exp_text",
    "qwen4_moe_text",
    "flash_next",
    "qwen_flash_next",
    "qwen3_8_flash_next",
)

_GDN_MODEL_TYPE_PREFIXES: tuple[str, ...] = (
    "qwen3_5",
    "qwen3_6",
    "qwen3_8",
    "qwen4",
    "flash_next",
    "mimo",
    "bonsai",
)

# Chip-tier tiered KV crossover thresholds (tokens):
# Below this context length, quant_len == 0 and all KV stays lossless BF16/FP16
# so short turns never incur rotation/quantization overhead (P1-8).
KV_CROSSOVER_TOKENS_BY_CHIP: dict[ChipTier, int] = {
    ChipTier.UNKNOWN: 1024,
    ChipTier.M1_M2: 1024,
    ChipTier.M3_M4: 1024,
    ChipTier.M5_NAX: 2048,
}

DEFAULT_KV_TAIL_TOKENS: int = 256
DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN: int = 128
DEFAULT_RELAXED_SPEC_EXTREME_TAU: float = 0.05
DEFAULT_RELAXED_SPEC_KL_BUDGET: float = 0.02

_PKG_V3_KERNEL_DIR: Path = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
V3_KERNEL_DIR: Path = (
    _PKG_V3_KERNEL_DIR
    if (_PKG_V3_KERNEL_DIR / "mtplx_v3_common.h").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)


# ---------------------------------------------------------------- exceptions


class SModeDisabledError(RuntimeError):
    """Raised when an S-Mode operator or allocator is called under LOSSLESS mode."""


class PrefillW4A8RefusedError(RuntimeError):
    """Raised when prefill-only W4A8 is invoked during decode/verify or below width threshold."""


# ------------------------------------------------------- zero-leak telemetry


class _SModeTelemetryStore:
    """Thread-safe counter store proving zero S-Mode pipelines/allocs when OFF."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipelines_built: int = 0
        self._bytes_allocated: int = 0
        self._dispatches: int = 0
        self._refused_decode_w4a8: int = 0
        self._short_turn_bypass: int = 0
        self._pipelines_by_name: dict[str, int] = {}
        self._bytes_by_subsystem: dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self._pipelines_built = 0
            self._bytes_allocated = 0
            self._dispatches = 0
            self._refused_decode_w4a8 = 0
            self._short_turn_bypass = 0
            self._pipelines_by_name.clear()
            self._bytes_by_subsystem.clear()

    def record_pipeline(self, name: str) -> None:
        with self._lock:
            self._pipelines_built += 1
            self._pipelines_by_name[name] = self._pipelines_by_name.get(name, 0) + 1

    def record_allocation(self, subsystem: str, nbytes: int) -> None:
        amount = max(0, int(nbytes))
        if amount == 0:
            return
        with self._lock:
            self._bytes_allocated += amount
            self._bytes_by_subsystem[subsystem] = (
                self._bytes_by_subsystem.get(subsystem, 0) + amount
            )

    def record_dispatch(self, count: int = 1) -> None:
        with self._lock:
            self._dispatches += max(0, int(count))

    def record_refused_decode_w4a8(self) -> None:
        with self._lock:
            self._refused_decode_w4a8 += 1

    def record_short_turn_bypass(self) -> None:
        with self._lock:
            self._short_turn_bypass += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "smode_pipelines_built": self._pipelines_built,
                "smode_bytes_allocated": self._bytes_allocated,
                "smode_dispatches": self._dispatches,
                "smode_refused_decode_w4a8": self._refused_decode_w4a8,
                "smode_short_turn_bypass": self._short_turn_bypass,
                "smode_pipelines_by_name": dict(self._pipelines_by_name),
                "smode_bytes_by_subsystem": dict(self._bytes_by_subsystem),
            }

    @property
    def pipelines_built(self) -> int:
        with self._lock:
            return self._pipelines_built

    @property
    def bytes_allocated(self) -> int:
        with self._lock:
            return self._bytes_allocated


_TELEMETRY = _SModeTelemetryStore()


def smode_pipelines_built() -> int:
    """Return total S-Mode Metal compute pipelines built since last reset."""
    return _TELEMETRY.pipelines_built


def smode_bytes_allocated() -> int:
    """Return total S-Mode compressed/scratch GPU bytes allocated since last reset."""
    return _TELEMETRY.bytes_allocated


def smode_telemetry_snapshot() -> dict[str, Any]:
    """Return an immutable snapshot of all S-Mode telemetry counters."""
    return _TELEMETRY.snapshot()


def reset_smode_telemetry() -> None:
    """Reset S-Mode telemetry counters (primarily for isolation tests & compare arms)."""
    _TELEMETRY.reset()


def record_smode_pipeline(name: str) -> None:
    """Record one compiled S-Mode Metal pipeline."""
    _TELEMETRY.record_pipeline(name)


def record_smode_allocation(subsystem: str, nbytes: int) -> None:
    """Record S-Mode buffer bytes allocated by ``subsystem``."""
    _TELEMETRY.record_allocation(subsystem, nbytes)


def record_smode_dispatch(count: int = 1) -> None:
    """Record S-Mode GPU kernel dispatches."""
    _TELEMETRY.record_dispatch(count)


def record_smode_refused_decode_w4a8() -> None:
    """Record a decode/verify or short-prompt refusal of prefill-only W4A8."""
    _TELEMETRY.record_refused_decode_w4a8()


def record_smode_short_turn_bypass() -> None:
    """Record a short-turn bypass that kept KV lossless BF16/FP16."""
    _TELEMETRY.record_short_turn_bypass()


def assert_smode_zero_leak() -> None:
    """Assert P1-15 lossless isolation: 0 S-Mode pipelines and 0 S-Mode bytes."""
    snap = _TELEMETRY.snapshot()
    if snap["smode_pipelines_built"] != 0 or snap["smode_bytes_allocated"] != 0:
        raise AssertionError(
            "Lossless zero-leak invariant violated (P1-15): "
            f"smode_pipelines_built={snap['smode_pipelines_built']}, "
            f"smode_bytes_allocated={snap['smode_bytes_allocated']}, "
            f"details={snap}"
        )


# --------------------------------------------------------- chip detection


def detect_chip_tier_and_dual_die(
    architecture: str | None = None,
    macos_version: str | None = None,
) -> tuple[ChipTier, bool]:
    """Classify Apple Silicon chip tier and dual-die (Ultra) status.

    Pure parser when ``architecture`` is provided; lazily queries ``mtplx.nax_detect``
    only when ``architecture`` is None.
    """
    if architecture is None:
        try:
            from mtplx.nax_detect import (
                dual_die_gpu,
                gpu_architecture,
                nax_available,
            )

            arch = gpu_architecture()
            is_dual = dual_die_gpu()
            if nax_available():
                return ChipTier.M5_NAX, is_dual
            if arch:
                return _classify_architecture(arch), is_dual
            return ChipTier.UNKNOWN, is_dual
        except Exception:
            return ChipTier.UNKNOWN, False

    arch_low = str(architecture).strip().lower()
    is_dual = re.search(r"\d{2}d$", arch_low) is not None
    if macos_version is not None:
        try:
            from mtplx.nax_detect import nax_available_for_platform

            if nax_available_for_platform(macos_version, arch_low):
                return ChipTier.M5_NAX, is_dual
        except Exception:
            pass
    return _classify_architecture(arch_low), is_dual


def _classify_architecture(arch_low: str) -> ChipTier:
    m = re.search(r"(\d{2})([pgsd])$", arch_low)
    if not m:
        return ChipTier.UNKNOWN
    gen = int(m.group(1))
    suffix = m.group(2)
    if gen >= (18 if suffix == "p" else 17):
        return ChipTier.M5_NAX
    if gen >= 15:
        return ChipTier.M3_M4
    if gen >= 13:
        return ChipTier.M1_M2
    return ChipTier.UNKNOWN


def select_kv_num_splits(
    total_kv_len: int,
    num_kv_heads: int,
    total_q_rows: int,
    *,
    chip_tier: ChipTier = ChipTier.M5_NAX,
    is_dual_die: bool = False,
    tile_m: int = 16,
    min_tokens_per_split: int = 256,
    max_splits: int = 128,
) -> int:
    """Select lock-free Split-KV partition count for M1-M5 & M5 Ultra dual-die.

    Scales threadgroups to saturate 40-core Max (>= 160-256 TGs) and 80-core
    dual-die Ultra (>= 320-512 TGs, 1.2 TB/s UltraFusion) without cross-die atomics.
    """
    kv_len = max(0, int(total_kv_len))
    hkv = max(1, int(num_kv_heads))
    q_rows = max(1, int(total_q_rows))
    row_tiles = (q_rows + max(1, int(tile_m)) - 1) // max(1, int(tile_m))
    base_tgs = hkv * row_tiles

    if kv_len < min_tokens_per_split * 2:
        return 1

    if is_dual_die:
        target_tgs = 512 if kv_len >= 16384 else 256
    elif chip_tier == ChipTier.M5_NAX:
        target_tgs = 128
    elif chip_tier == ChipTier.M3_M4:
        target_tgs = 96
    else:
        target_tgs = 48

    if base_tgs >= target_tgs:
        return 1

    desired = (target_tgs + base_tgs - 1) // base_tgs
    max_by_len = max(1, kv_len // max(64, int(min_tokens_per_split)))
    splits = min(desired, max_by_len, max(1, int(max_splits)))
    return max(1, int(splits))


# -------------------------------------------------------- SModeProfile (C1)


def _infer_model_family(
    model_type: str,
    *,
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
) -> str:
    if has_qsa is True or int(indexer_n_heads) > 0:
        return MODEL_FAMILY_QSA_SPARSE
    if has_qsa is False:
        return MODEL_FAMILY_DENSE_FULL_KV
    mt = str(model_type).strip().lower().replace("-", "_")
    if "flash_next" in mt:
        return MODEL_FAMILY_QSA_SPARSE
    for prefix in _QSA_MODEL_TYPE_PREFIXES:
        if mt == prefix or mt.startswith(prefix + "_"):
            return MODEL_FAMILY_QSA_SPARSE
    return MODEL_FAMILY_DENSE_FULL_KV


def _infer_has_gdn(
    model_type: str,
    *,
    num_recurrent_layers: int | None = None,
) -> bool:
    if num_recurrent_layers is not None:
        return int(num_recurrent_layers) > 0
    mt = str(model_type).strip().lower().replace("-", "_")
    if "flash_next" in mt:
        return True
    return any(mt == p or mt.startswith(p + "_") for p in _GDN_MODEL_TYPE_PREFIXES)


@dataclass(frozen=True)
class SModeProfile:
    """Immutable load-time S-Mode execution profile bound to a loaded model view.

    All fields are frozen at construction time; changing mode requires loading
    a new engine/profile instance (never per-request mutation on shared state).
    """

    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    model_family: str = MODEL_FAMILY_DENSE_FULL_KV
    model_type: str = "generic"
    chip_tier: ChipTier = ChipTier.UNKNOWN
    is_dual_die: bool = False
    kv_mode: str = KV_MODE_LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    kv_tail_tokens: int = DEFAULT_KV_TAIL_TOKENS
    kv_crossover_tokens: int = 2048
    kv_group_size: int = 32
    kv_log2_vscale_folding: bool = False
    qsa_index_mode: str = QSA_INDEX_MODE_OFF
    qsa_index_group_size: int = 32
    prefill_w4a8_enabled: bool = False
    prefill_w4a8_min_prompt_len: int = DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN
    moe_w4a8_enabled: bool = False
    small_batch_dense_w4a8_enabled: bool = False
    gdn_state_bits: int = 0
    gdn_state_axis: str = "dv"
    gdn_state_block_size: int = 32
    relaxed_spec_accept_enabled: bool = False
    relaxed_spec_accept_tau: float = 0.0
    relaxed_spec_kl_budget: float = 0.0
    relaxed_spec_kl_receipt_required: bool = False
    vision_precision: str = VISION_PRECISION_BF16_UNTOUCHED
    family_recipe_id: str = "generic_dense"
    speculation_strategy: str = SPECULATION_DFLASH2
    fallback_speculation_strategy: str = SPECULATION_AUTOREGRESSIVE
    kv_quant_runtime_enabled: bool = False
    kv_quant_runtime_policy: str = KV_RUNTIME_POLICY_OFF_LOSSLESS
    kv_compiled_verify_min_context: int = DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT
    q4_verify_packs_enabled: bool = False
    schema_version: int = SMODE_SCHEMA_VERSION
    bank_schema_version: int = BANK_SCHEMA_VERSION
    profile_digest: str = ""

    def __post_init__(self) -> None:
        mode = parse_compute_mode(self.compute_mode)
        object.__setattr__(self, "compute_mode", mode)

        # Law 1 HARD INVARIANT: Vision tower NEVER quantized or disabled even in S-Mode Extreme.
        if self.vision_precision not in ALLOWED_VISION_PRECISIONS:
            raise ValueError(
                f"Law 1 violation: vision_precision must stay untouched in "
                f"{sorted(ALLOWED_VISION_PRECISIONS)}, got {self.vision_precision!r}"
            )

        # GDN recurrent state quantization axis is strictly Dv (NEVER contiguous Dk).
        if self.gdn_state_axis != "dv":
            raise ValueError(
                f"GDN state quantization axis must be 'dv' (P1-9), got {self.gdn_state_axis!r}"
            )
        if self.gdn_state_bits not in (0, 4, 8):
            raise ValueError(
                f"gdn_state_bits must be 0, 4, or 8, got {self.gdn_state_bits}"
            )
        if self.gdn_state_block_size != 32:
            raise ValueError(
                f"gdn_state_block_size must be 32, got {self.gdn_state_block_size}"
            )
        if self.kv_mode not in (KV_MODE_LOSSLESS, KV_MODE_ROT_INT8, KV_MODE_ROT_K5V4):
            raise ValueError(f"Unsupported kv_mode: {self.kv_mode!r}")
        if self.qsa_index_mode not in (QSA_INDEX_MODE_OFF, QSA_INDEX_MODE_ROT_INT8):
            raise ValueError(f"Unsupported qsa_index_mode: {self.qsa_index_mode!r}")

        # Lossless invariant: zero lossy levers permitted when compute_mode == LOSSLESS.
        if mode == ComputeMode.LOSSLESS:
            if (
                self.kv_mode != KV_MODE_LOSSLESS
                or self.kv_log2_vscale_folding
                or self.qsa_index_mode != QSA_INDEX_MODE_OFF
                or self.prefill_w4a8_enabled
                or self.moe_w4a8_enabled
                or self.small_batch_dense_w4a8_enabled
                or self.gdn_state_bits != 0
                or self.relaxed_spec_accept_enabled
                or self.kv_quant_runtime_enabled
                or self.q4_verify_packs_enabled
            ):
                raise ValueError(
                    "ComputeMode.LOSSLESS forbids enabling any S-Mode lossy lever"
                )

        if self.relaxed_spec_accept_enabled:
            if mode != ComputeMode.SMODE_EXTREME:
                raise ValueError(
                    "Relaxed speculative acceptance (T4) is permitted only in SMODE_EXTREME"
                )
            if not self.relaxed_spec_kl_receipt_required:
                raise ValueError(
                    "Relaxed speculative acceptance (T4) requires a measured KL receipt"
                )

        if not self.profile_digest:
            object.__setattr__(self, "profile_digest", self.compute_digest())

    @property
    def is_lossless(self) -> bool:
        return self.compute_mode == ComputeMode.LOSSLESS

    @property
    def is_smode(self) -> bool:
        return self.compute_mode != ComputeMode.LOSSLESS

    @property
    def is_extreme(self) -> bool:
        return self.compute_mode == ComputeMode.SMODE_EXTREME

    @property
    def effective_runtime_kv_mode(self) -> str:
        """KV mode actually allocated at runtime (``lossless`` when runtime KV quant is OFF)."""
        return self.kv_mode if self.kv_quant_runtime_enabled else KV_MODE_LOSSLESS

    @property
    def active_levers(self) -> tuple[str, ...]:
        levers: list[str] = []
        if self.kv_mode != KV_MODE_LOSSLESS:
            levers.append(f"kv:{self.kv_mode}")
        if self.kv_log2_vscale_folding:
            levers.append("kv_log2_vscale_fold")
        if self.qsa_index_mode != QSA_INDEX_MODE_OFF:
            levers.append(f"qsa_index:{self.qsa_index_mode}")
        if self.prefill_w4a8_enabled:
            levers.append(f"prefill_w4a8:min_prompt={self.prefill_w4a8_min_prompt_len}")
        if self.moe_w4a8_enabled:
            levers.append("moe_w4a8")
        if self.small_batch_dense_w4a8_enabled:
            levers.append("small_batch_dense_w4a8")
        if self.gdn_state_bits > 0:
            levers.append(f"gdn_dv_int{self.gdn_state_bits}")
        if self.relaxed_spec_accept_enabled:
            levers.append(f"relaxed_spec:tau={self.relaxed_spec_accept_tau:.3f}")
        return tuple(levers)

    def require_enabled(self, operator_name: str) -> None:
        """Fail closed without building pipelines or allocating if mode is LOSSLESS."""
        if self.is_lossless:
            raise SModeDisabledError(
                f"Refusing to run S-Mode operator {operator_name!r} under ComputeMode.LOSSLESS"
            )

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "bank_schema_version": int(self.bank_schema_version),
            "compute_mode": self.compute_mode.wire_name,
            "model_family": self.model_family,
            "model_type": self.model_type,
            "chip_tier": self.chip_tier.wire_name,
            "is_dual_die": bool(self.is_dual_die),
            "kv_mode": self.kv_mode,
            "kv_layout": self.kv_layout.wire_name,
            "kv_tail_tokens": int(self.kv_tail_tokens),
            "kv_crossover_tokens": int(self.kv_crossover_tokens),
            "kv_group_size": int(self.kv_group_size),
            "kv_log2_vscale_folding": bool(self.kv_log2_vscale_folding),
            "qsa_index_mode": self.qsa_index_mode,
            "qsa_index_group_size": int(self.qsa_index_group_size),
            "prefill_w4a8_enabled": bool(self.prefill_w4a8_enabled),
            "prefill_w4a8_min_prompt_len": int(self.prefill_w4a8_min_prompt_len),
            "moe_w4a8_enabled": bool(self.moe_w4a8_enabled),
            "small_batch_dense_w4a8_enabled": bool(self.small_batch_dense_w4a8_enabled),
            "gdn_state_bits": int(self.gdn_state_bits),
            "gdn_state_axis": self.gdn_state_axis,
            "gdn_state_block_size": int(self.gdn_state_block_size),
            "relaxed_spec_accept_enabled": bool(self.relaxed_spec_accept_enabled),
            "relaxed_spec_accept_tau": float(self.relaxed_spec_accept_tau),
            "relaxed_spec_kl_budget": float(self.relaxed_spec_kl_budget),
            "relaxed_spec_kl_receipt_required": bool(self.relaxed_spec_kl_receipt_required),
            "vision_precision": self.vision_precision,
            "family_recipe_id": self.family_recipe_id,
            "speculation_strategy": self.speculation_strategy,
            "fallback_speculation_strategy": self.fallback_speculation_strategy,
            "kv_quant_runtime_enabled": bool(self.kv_quant_runtime_enabled),
            "kv_quant_runtime_policy": self.kv_quant_runtime_policy,
            "kv_compiled_verify_min_context": int(self.kv_compiled_verify_min_context),
            "q4_verify_packs_enabled": bool(self.q4_verify_packs_enabled),
        }

    def compute_digest(self) -> str:
        raw = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def session_bank_key_suffix(self) -> str:
        """Deterministic bank/cache isolation suffix incorporating mode & digest."""
        return f"b{self.bank_schema_version}_{self.compute_mode.wire_name}_{self.profile_digest[:16]}"

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["active_levers"] = list(self.active_levers)
        out["profile_digest"] = self.profile_digest
        out["session_bank_key_suffix"] = self.session_bank_key_suffix()
        return out


def build_smode_profile(
    compute_mode: ComputeMode | str | int | None = ComputeMode.LOSSLESS,
    *,
    model_type: str = "qwen3_5",
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
    num_recurrent_layers: int | None = None,
    model_name: str | None = None,
    has_mtp: bool | None = None,
    num_experts: int | None = None,
    chip_tier: ChipTier | None = None,
    is_dual_die: bool | None = None,
    vision_is_fp16_sibling: bool = False,
    kv_tail_tokens: int = DEFAULT_KV_TAIL_TOKENS,
    kv_crossover_tokens: int | None = None,
    prefill_w4a8_min_prompt_len: int = DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN,
    relaxed_spec_accept_tau: float | None = None,
) -> SModeProfile:
    """Build an immutable load-time ``SModeProfile`` via the family-aware lever matrix."""
    mode = parse_compute_mode(compute_mode)
    family = _infer_model_family(
        model_type, has_qsa=has_qsa, indexer_n_heads=indexer_n_heads
    )
    has_gdn = _infer_has_gdn(model_type, num_recurrent_layers=num_recurrent_layers)
    recipe = resolve_smode_family_recipe(
        model_type,
        has_qsa=has_qsa,
        indexer_n_heads=indexer_n_heads,
        num_recurrent_layers=num_recurrent_layers,
        model_name=model_name,
        has_mtp=has_mtp,
        num_experts=num_experts,
    )

    if chip_tier is None or is_dual_die is None:
        if mode == ComputeMode.LOSSLESS and "mlx.core" not in sys.modules:
            det_tier, det_dual = ChipTier.UNKNOWN, False
        else:
            det_tier, det_dual = detect_chip_tier_and_dual_die()
        resolved_tier = det_tier if chip_tier is None else chip_tier
        resolved_dual = det_dual if is_dual_die is None else bool(is_dual_die)
    else:
        resolved_tier = chip_tier
        resolved_dual = bool(is_dual_die)

    vision_prec = (
        VISION_PRECISION_FP16_UNTOUCHED
        if vision_is_fp16_sibling
        else VISION_PRECISION_BF16_UNTOUCHED
    )
    crossover = (
        int(kv_crossover_tokens)
        if kv_crossover_tokens is not None
        else KV_CROSSOVER_TOKENS_BY_CHIP.get(resolved_tier, 1024)
    )

    # Nano applies projection hooks in the model loader. Generic rotated KV
    # and GDN compression do not describe its cache, even in S-Mode.
    nano = recipe.recipe_id == "nemochonk"
    if mode == ComputeMode.LOSSLESS or nano:
        primary, secondary = recipe.primary_speculation, recipe.fallback_speculation
        if nano and resolved_tier != ChipTier.M5_NAX:
            primary, secondary = secondary, primary
        return SModeProfile(
            compute_mode=mode,
            model_family=recipe.attention_class if nano else family,
            model_type=str(model_type),
            chip_tier=resolved_tier,
            is_dual_die=resolved_dual,
            kv_mode=KV_MODE_LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            kv_tail_tokens=int(kv_tail_tokens),
            kv_crossover_tokens=crossover,
            kv_group_size=32,
            kv_log2_vscale_folding=False,
            qsa_index_mode=QSA_INDEX_MODE_OFF,
            qsa_index_group_size=32,
            prefill_w4a8_enabled=False,
            prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
            moe_w4a8_enabled=False,
            small_batch_dense_w4a8_enabled=False,
            gdn_state_bits=0,
            gdn_state_axis="dv",
            gdn_state_block_size=32,
            relaxed_spec_accept_enabled=False,
            relaxed_spec_accept_tau=0.0,
            relaxed_spec_kl_budget=0.0,
            relaxed_spec_kl_receipt_required=False,
            vision_precision=vision_prec,
            family_recipe_id=recipe.recipe_id,
            speculation_strategy=primary,
            fallback_speculation_strategy=secondary,
            kv_quant_runtime_enabled=False,
            kv_quant_runtime_policy=(
                KV_RUNTIME_POLICY_OFF_LOSSLESS if mode == ComputeMode.LOSSLESS
                else recipe.kv_quant_runtime_policy
            ),
            kv_compiled_verify_min_context=recipe.kv_compiled_verify_min_context,
            q4_verify_packs_enabled=False,
        )

    is_extreme = mode == ComputeMode.SMODE_EXTREME
    gdn_bits = (4 if is_extreme else 8) if has_gdn else 0
    tau = (
        float(relaxed_spec_accept_tau)
        if relaxed_spec_accept_tau is not None
        else (DEFAULT_RELAXED_SPEC_EXTREME_TAU if is_extreme else 0.0)
    )

    kv_mode = KV_MODE_ROT_K5V4 if is_extreme else KV_MODE_ROT_INT8
    kv_layout = KvLayout.TIERED_ROT_K5V4 if is_extreme else KvLayout.TIERED_ROT8

    if family == MODEL_FAMILY_QSA_SPARSE:
        # QSA models (Flash-Next, Qwen4 Dense & MoE): sparse attention already
        # caps decode KV reads at indexer_budget (2,048 tokens), so runtime KV
        # quantization stays OFF (kv_quant_runtime_enabled=False; runtime
        # allocates full BF16/FP16 KV, and memory_plan prices full-width KV
        # whenever kv_quant_runtime_enabled is False unless kv_mode is
        # explicitly overridden). Active speed levers: QSA rot-INT8 scorer,
        # Q4 verify packs, GDN Dv-axis state compression, and MoE prefill W4A8
        # (for MoE trunks).
        return SModeProfile(
            compute_mode=mode,
            model_family=family,
            model_type=str(model_type),
            chip_tier=resolved_tier,
            is_dual_die=resolved_dual,
            kv_mode=kv_mode,
            kv_layout=kv_layout,
            kv_tail_tokens=int(kv_tail_tokens),
            kv_crossover_tokens=crossover,
            kv_group_size=32,
            kv_log2_vscale_folding=True,
            qsa_index_mode=QSA_INDEX_MODE_ROT_INT8,
            qsa_index_group_size=32,
            prefill_w4a8_enabled=True,
            prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
            moe_w4a8_enabled=bool(recipe.moe_prefill_w4a8_enabled),
            small_batch_dense_w4a8_enabled=bool(recipe.small_batch_dense_w4a8_enabled),
            gdn_state_bits=gdn_bits,
            gdn_state_axis="dv",
            gdn_state_block_size=32,
            relaxed_spec_accept_enabled=is_extreme,
            relaxed_spec_accept_tau=tau if is_extreme else 0.0,
            relaxed_spec_kl_budget=DEFAULT_RELAXED_SPEC_KL_BUDGET if is_extreme else 0.0,
            relaxed_spec_kl_receipt_required=is_extreme,
            vision_precision=vision_prec,
            family_recipe_id=recipe.recipe_id,
            speculation_strategy=recipe.primary_speculation,
            fallback_speculation_strategy=recipe.fallback_speculation,
            kv_quant_runtime_enabled=bool(recipe.kv_quant_runtime_enabled),
            kv_quant_runtime_policy=recipe.kv_quant_runtime_policy,
            kv_compiled_verify_min_context=recipe.kv_compiled_verify_min_context,
            q4_verify_packs_enabled=bool(recipe.q4_verify_packs_enabled),
        )

    # Dense & Full-KV models (4B, 9B, 27B, 35B-A3B, Inkling):
    # Tiered rotated INT8 KV (Standard) or K5V4 KV (Extreme) engages past
    # kv_compiled_verify_min_context (64K across ALL chips M1-M5, or under RAM
    # pressure) so normal-context compiled verify never regresses, alongside
    # family-appropriate W4A8 and Dv-axis GDN state compression.
    return SModeProfile(
        compute_mode=mode,
        model_family=family,
        model_type=str(model_type),
        chip_tier=resolved_tier,
        is_dual_die=resolved_dual,
        kv_mode=kv_mode,
        kv_layout=kv_layout,
        kv_tail_tokens=int(kv_tail_tokens),
        kv_crossover_tokens=crossover,
        kv_group_size=32,
        kv_log2_vscale_folding=True,
        qsa_index_mode=QSA_INDEX_MODE_OFF,
        qsa_index_group_size=32,
        prefill_w4a8_enabled=True,
        prefill_w4a8_min_prompt_len=int(prefill_w4a8_min_prompt_len),
        moe_w4a8_enabled=bool(recipe.moe_prefill_w4a8_enabled),
        small_batch_dense_w4a8_enabled=bool(recipe.small_batch_dense_w4a8_enabled),
        gdn_state_bits=gdn_bits,
        gdn_state_axis="dv",
        gdn_state_block_size=32,
        relaxed_spec_accept_enabled=is_extreme,
        relaxed_spec_accept_tau=tau if is_extreme else 0.0,
        relaxed_spec_kl_budget=DEFAULT_RELAXED_SPEC_KL_BUDGET if is_extreme else 0.0,
        relaxed_spec_kl_receipt_required=is_extreme,
        vision_precision=vision_prec,
        family_recipe_id=recipe.recipe_id,
        speculation_strategy=recipe.primary_speculation,
        fallback_speculation_strategy=recipe.fallback_speculation,
        kv_quant_runtime_enabled=bool(recipe.kv_quant_runtime_enabled),
        kv_quant_runtime_policy=recipe.kv_quant_runtime_policy,
        kv_compiled_verify_min_context=recipe.kv_compiled_verify_min_context,
        q4_verify_packs_enabled=bool(recipe.q4_verify_packs_enabled),
    )


def build_smode_profile_from_execution_profile(
    exec_profile: ExecutionProfile,
    *,
    model_name: str | None = None,
    has_mtp: bool | None = None,
    num_experts: int | None = None,
    chip_tier: ChipTier | None = None,
    is_dual_die: bool | None = None,
    vision_is_fp16_sibling: bool = False,
) -> SModeProfile:
    """Derive the matching ``SModeProfile`` from a frozen C1 ``ExecutionProfile``."""
    resolved_has_mtp = (
        has_mtp
        if has_mtp is not None
        else (
            True
            if int(getattr(exec_profile, "mtp_layers", 0) or 0) > 0
            else None
        )
    )
    return build_smode_profile(
        exec_profile.compute_mode,
        model_type=exec_profile.model_type,
        has_qsa=exec_profile.indexer_n_heads > 0,
        indexer_n_heads=exec_profile.indexer_n_heads,
        num_recurrent_layers=exec_profile.num_recurrent_layers,
        model_name=model_name,
        has_mtp=resolved_has_mtp,
        num_experts=num_experts,
        chip_tier=chip_tier,
        is_dual_die=is_dual_die,
        vision_is_fp16_sibling=vision_is_fp16_sibling,
    )


# ------------------------------------ T4 Extreme relaxed speculative hook


@dataclass(frozen=True)
class RelaxedAcceptanceReceipt:
    """Measured quality & acceptance receipt for Extreme T4 relaxed acceptance."""

    enabled: bool
    tau: float
    exact_accept_prob: float
    relaxed_accept_prob: float
    expected_kl_divergence: float
    within_kl_budget: bool
    profile_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "tau": self.tau,
            "exact_accept_prob": self.exact_accept_prob,
            "relaxed_accept_prob": self.relaxed_accept_prob,
            "expected_kl_divergence": self.expected_kl_divergence,
            "within_kl_budget": self.within_kl_budget,
            "profile_digest": self.profile_digest,
        }


def evaluate_relaxed_speculative_acceptance(
    target_probs: Sequence[float],
    draft_probs: Sequence[float],
    profile: SModeProfile,
) -> tuple[list[float], RelaxedAcceptanceReceipt]:
    """Compute per-token speculative acceptance probabilities with measured KL receipt.

    Under LOSSLESS or SMODE_STANDARD (``relaxed_spec_accept_enabled == False``),
    returns exact lossless rejection probabilities ``min(1, p_i / q_i)`` with
    ``expected_kl_divergence == 0.0`` and zero S-Mode allocations.

    Under SMODE_EXTREME (T4 opt-in hook), relaxes acceptance to
    ``min(1, (p_i / q_i) + tau)`` when ``p_i > 0`` (never accepting zero-support
    tokens!) and computes the exact KL divergence ``KL(p || p_eff)`` between the
    target distribution ``p`` and the resulting induced distribution ``p_eff``.
    """
    p = [max(0.0, float(x)) for x in target_probs]
    q = [max(0.0, float(x)) for x in draft_probs]
    if len(p) != len(q) or len(p) == 0:
        raise ValueError("target_probs and draft_probs must be non-empty of equal length")
    p_sum = sum(p)
    q_sum = sum(q)
    if p_sum <= 0.0 or q_sum <= 0.0:
        raise ValueError("target_probs and draft_probs must have positive total mass")
    p = [x / p_sum for x in p]
    q = [x / q_sum for x in q]

    exact_a = [
        1.0 if qi == 0.0 else min(1.0, pi / qi)
        for pi, qi in zip(p, q)
    ]
    exact_expected = sum(qi * ai for qi, ai in zip(q, exact_a))

    if not profile.relaxed_spec_accept_enabled or profile.relaxed_spec_accept_tau <= 0.0:
        receipt = RelaxedAcceptanceReceipt(
            enabled=False,
            tau=0.0,
            exact_accept_prob=exact_expected,
            relaxed_accept_prob=exact_expected,
            expected_kl_divergence=0.0,
            within_kl_budget=True,
            profile_digest=profile.profile_digest,
        )
        return exact_a, receipt

    tau = float(profile.relaxed_spec_accept_tau)
    relaxed_a = [
        0.0 if pi == 0.0 else (1.0 if qi == 0.0 else min(1.0, (pi / qi) + tau))
        for pi, qi in zip(p, q)
    ]
    relaxed_expected = sum(qi * ai for qi, ai in zip(q, relaxed_a))

    # Effective induced output distribution:
    #   p_eff(x) = q(x) * a(x) + (1 - E_q[a]) * r(x)
    # where r(x) is the normalized residual max(p(x) - q(x) * a(x), 0) (fallback p(x)).
    resid = [max(0.0, pi - qi * ai) for pi, qi, ai in zip(p, q, relaxed_a)]
    resid_sum = sum(resid)
    reject_mass = max(0.0, 1.0 - relaxed_expected)
    if resid_sum > 1e-15:
        r_dist = [rv / resid_sum for rv in resid]
    else:
        r_dist = list(p)
    p_eff_raw = [qi * ai + reject_mass * ri for qi, ai, ri in zip(q, relaxed_a, r_dist)]
    eff_sum = sum(p_eff_raw)
    p_eff = [x / eff_sum for x in p_eff_raw]

    eps = 1e-15
    kl = sum(
        pi * math.log((pi + eps) / (pe + eps))
        for pi, pe in zip(p, p_eff)
        if pi > 0.0
    )
    kl = max(0.0, kl)

    receipt = RelaxedAcceptanceReceipt(
        enabled=True,
        tau=tau,
        exact_accept_prob=exact_expected,
        relaxed_accept_prob=relaxed_expected,
        expected_kl_divergence=kl,
        within_kl_budget=(
            profile.relaxed_spec_kl_budget <= 0.0 or kl <= profile.relaxed_spec_kl_budget
        ),
        profile_digest=profile.profile_digest,
    )
    return relaxed_a, receipt


# ----------------------------------------- verbatim v3 Metal shader loader


def _strip_cpp_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _effective_force_simd(force_simd: bool) -> bool:
    """Force the portable SIMD branch whenever tensor units are unavailable."""
    if force_simd:
        return True
    try:
        from mtplx import nax_detect

        return not nax_detect.nax_available()
    except Exception:
        return True


def load_v3_common_header(*, force_simd: bool = False) -> str:
    """Read ``native/kernels/v3/mtplx_v3_common.h`` verbatim (optional SIMD override)."""
    common_path = V3_KERNEL_DIR / "mtplx_v3_common.h"
    text = common_path.read_text(encoding="utf-8")
    if _effective_force_simd(force_simd):
        text = text.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
        )
    return text


def extract_v3_metal_kernel(
    shader_name: str,
    kernel_name: str,
    *,
    force_simd: bool = False,
) -> tuple[str, str]:
    """Extract ``(combined_header, kernel_body)`` verbatim from ``native/kernels/v3/``.

    Reads the exact `.metal` shader and `mtplx_v3_common.h` from disk without
    modifying them, returning a header suitable for ``mx.fast.metal_kernel``
    plus the exact balanced-brace body of ``kernel_name``.
    """
    shader_path = V3_KERNEL_DIR / shader_name
    if not shader_path.is_file():
        raise FileNotFoundError(f"Missing MTPLX v3 shader: {shader_path}")

    raw_src = shader_path.read_text(encoding="utf-8")
    clean_src = _strip_cpp_comments(raw_src)
    clean_src = clean_src.replace('#include "mtplx_v3_common.h"', "")

    first_kernel = re.search(r"\bkernel\s+void\s+", clean_src)
    if first_kernel is None:
        raise ValueError(f"No `kernel void` entry points found in {shader_name}")
    shader_header = clean_src[: first_kernel.start()]

    match = re.search(rf"\bkernel\s+void\s+{re.escape(kernel_name)}\s*\(", clean_src)
    if match is None:
        raise ValueError(f"Kernel {kernel_name!r} not found in {shader_name}")

    # Match balanced parentheses of the kernel parameter list.
    pdepth = 1
    pos = match.end()
    n = len(clean_src)
    while pos < n and pdepth > 0:
        ch = clean_src[pos]
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
        pos += 1
    if pdepth != 0:
        raise ValueError(f"Unbalanced parameter list in {shader_name}:{kernel_name}")

    brace_start = clean_src.find("{", pos)
    if brace_start < 0:
        raise ValueError(f"Missing body brace for {shader_name}:{kernel_name}")

    depth = 0
    for i in range(brace_start, n):
        ch = clean_src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                body = clean_src[brace_start + 1 : i]
                common_h = load_v3_common_header(force_simd=force_simd)
                return common_h + "\n" + shader_header, body

    raise ValueError(f"Unbalanced braces in {shader_name}:{kernel_name}")


def kl_divergence_from_logits(
    logits_ref: Sequence[float] | Any,
    logits_cand: Sequence[float] | Any,
) -> float:
    """Compute FP64 KL(P_ref || P_cand) in nats from unnormalized logits."""
    import numpy as np

    r = np.asarray(logits_ref, dtype=np.float64).reshape(-1)
    c = np.asarray(logits_cand, dtype=np.float64).reshape(-1)
    if r.shape != c.shape or r.size == 0:
        raise ValueError(f"Logit shape mismatch: {r.shape} vs {c.shape}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        return float("nan")
    r_shift = r - np.max(r)
    c_shift = c - np.max(c)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift)))
    log_q = c_shift - np.log(np.sum(np.exp(c_shift)))
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(0.0, kl)


__all__ = [
    "ALLOWED_VISION_PRECISIONS",
    "DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT",
    "DEFAULT_KV_TAIL_TOKENS",
    "DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN",
    "DEFAULT_RELAXED_SPEC_EXTREME_TAU",
    "DEFAULT_RELAXED_SPEC_KL_BUDGET",
    "KV_CROSSOVER_TOKENS_BY_CHIP",
    "KV_MODE_LOSSLESS",
    "KV_MODE_ROT_INT8",
    "KV_MODE_ROT_K5V4",
    "KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE",
    "KV_RUNTIME_POLICY_OFF_LOSSLESS",
    "KV_RUNTIME_POLICY_OFF_QSA",
    "MODEL_FAMILY_DENSE_FULL_KV",
    "MODEL_FAMILY_QSA_SPARSE",
    "PrefillW4A8RefusedError",
    "QSA_INDEX_MODE_OFF",
    "QSA_INDEX_MODE_ROT_INT8",
    "RelaxedAcceptanceReceipt",
    "SMODE_FAMILY_RECIPES",
    "SMODE_SCHEMA_VERSION",
    "SModeDisabledError",
    "SModeFamilyRecipe",
    "SModeProfile",
    "SPECULATION_AUTOREGRESSIVE",
    "SPECULATION_DFLASH2",
    "SPECULATION_NATIVE_MTP",
    "V3_KERNEL_DIR",
    "VISION_PRECISION_BF16_UNTOUCHED",
    "VISION_PRECISION_FP16_UNTOUCHED",
    "assert_smode_zero_leak",
    "build_smode_profile",
    "build_smode_profile_from_execution_profile",
    "detect_chip_tier_and_dual_die",
    "evaluate_relaxed_speculative_acceptance",
    "extract_v3_metal_kernel",
    "kl_divergence_from_logits",
    "load_v3_common_header",
    "record_smode_allocation",
    "record_smode_dispatch",
    "record_smode_pipeline",
    "record_smode_refused_decode_w4a8",
    "record_smode_short_turn_bypass",
    "reset_smode_telemetry",
    "resolve_smode_family_recipe",
    "select_kv_num_splits",
    "smode_bytes_allocated",
    "smode_pipelines_built",
    "smode_telemetry_snapshot",
]
