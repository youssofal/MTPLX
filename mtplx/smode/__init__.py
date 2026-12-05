# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode Package (Isolated, Zero Overhead When OFF).

Importing ``mtplx.smode`` loads ONLY pure-Python profile & telemetry primitives
from :mod:`mtplx.smode.profile` (zero MLX imports, zero Metal pipelines built,
zero GPU bytes allocated). GPU kernel modules load lazily on explicit access
and fail closed under ``ComputeMode.LOSSLESS``.
"""

from __future__ import annotations

import importlib
from typing import Any

from mtplx.engine.contracts import ComputeMode, parse_compute_mode
from mtplx.smode.profile import (
    ALLOWED_VISION_PRECISIONS,
    DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
    DEFAULT_KV_TAIL_TOKENS,
    DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN,
    DEFAULT_RELAXED_SPEC_EXTREME_TAU,
    DEFAULT_RELAXED_SPEC_KL_BUDGET,
    KV_CROSSOVER_TOKENS_BY_CHIP,
    KV_MODE_LOSSLESS,
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
    KV_RUNTIME_POLICY_OFF_LOSSLESS,
    KV_RUNTIME_POLICY_OFF_QSA,
    MODEL_FAMILY_DENSE_FULL_KV,
    MODEL_FAMILY_QSA_SPARSE,
    PrefillW4A8RefusedError,
    QSA_INDEX_MODE_OFF,
    QSA_INDEX_MODE_ROT_INT8,
    RelaxedAcceptanceReceipt,
    SMODE_FAMILY_RECIPES,
    SMODE_SCHEMA_VERSION,
    SModeDisabledError,
    SModeFamilyRecipe,
    SModeProfile,
    SPECULATION_AUTOREGRESSIVE,
    SPECULATION_DFLASH2,
    SPECULATION_NATIVE_MTP,
    VISION_PRECISION_BF16_UNTOUCHED,
    VISION_PRECISION_FP16_UNTOUCHED,
    assert_smode_zero_leak,
    build_smode_profile,
    build_smode_profile_from_execution_profile,
    detect_chip_tier_and_dual_die,
    evaluate_relaxed_speculative_acceptance,
    kl_divergence_from_logits,
    reset_smode_telemetry,
    resolve_smode_family_recipe,
    select_kv_num_splits,
    smode_bytes_allocated,
    smode_pipelines_built,
    smode_telemetry_snapshot,
)

_LAZY_SUBMODULES = frozenset(
    {
        "compare_runner",
        "gdn_state_dv",
        "kv_tiered_rot",
        "prefill_w4a8",
        "qsa_index_rot8",
    }
)

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    "TieredRotKVCache": ("mtplx.smode.kv_tiered_rot", "TieredRotKVCache"),
    "TieredRotKVStats": ("mtplx.smode.kv_tiered_rot", "TieredRotKVStats"),
    "quantize_kv_pages_rot_int8_gpu": ("mtplx.smode.kv_tiered_rot", "quantize_kv_pages_rot_int8_gpu"),
    "quantize_kv_pages_rot_k5v4_gpu": ("mtplx.smode.kv_tiered_rot", "quantize_kv_pages_rot_k5v4_gpu"),
    "smode_kv_rot_int8_attention": ("mtplx.smode.kv_tiered_rot", "smode_kv_rot_int8_attention"),
    "smode_kv_rot_int8_nax_attention": ("mtplx.smode.kv_tiered_rot", "smode_kv_rot_int8_nax_attention"),
    "smode_kv_rot_k5v4_attention": ("mtplx.smode.kv_tiered_rot", "smode_kv_rot_k5v4_attention"),
    "QsaRot8Mirror": ("mtplx.smode.qsa_index_rot8", "QsaRot8Mirror"),
    "QsaRot8QualityReceipt": ("mtplx.smode.qsa_index_rot8", "QsaRot8QualityReceipt"),
    "measure_qsa_rot8_quality": ("mtplx.smode.qsa_index_rot8", "measure_qsa_rot8_quality"),
    "qsa_fp32_reference_scores": ("mtplx.smode.qsa_index_rot8", "qsa_fp32_reference_scores"),
    "qsa_rot8_sparse_attend": ("mtplx.smode.qsa_index_rot8", "qsa_rot8_sparse_attend"),
    "ExecutionPhase": ("mtplx.smode.prefill_w4a8", "ExecutionPhase"),
    "build_moe_csr_offsets_gpu": ("mtplx.smode.prefill_w4a8", "build_moe_csr_offsets_gpu"),
    "pack_affine_weights_u32": ("mtplx.smode.prefill_w4a8", "pack_affine_weights_u32"),
    "prefill_w4a8_gather_qmm": ("mtplx.smode.prefill_w4a8", "prefill_w4a8_gather_qmm"),
    "prefill_w4a8_linear": ("mtplx.smode.prefill_w4a8", "prefill_w4a8_linear"),
    "quantize_activations_int8_gpu": ("mtplx.smode.prefill_w4a8", "quantize_activations_int8_gpu"),
    "quantize_activations_int8_with_sums_gpu": (
        "mtplx.smode.prefill_w4a8",
        "quantize_activations_int8_with_sums_gpu",
    ),
    "select_small_batch_w4a8_split_k": (
        "mtplx.smode.prefill_w4a8",
        "select_small_batch_w4a8_split_k",
    ),
    "select_w4a8_split_k": ("mtplx.smode.prefill_w4a8", "select_w4a8_split_k"),
    "should_use_moe_w4a8": ("mtplx.smode.prefill_w4a8", "should_use_moe_w4a8"),
    "should_use_prefill_w4a8": ("mtplx.smode.prefill_w4a8", "should_use_prefill_w4a8"),
    "should_use_small_batch_dense_w4a8": (
        "mtplx.smode.prefill_w4a8",
        "should_use_small_batch_dense_w4a8",
    ),
    "smode_moe_w4a8_gather_qmm": ("mtplx.smode.prefill_w4a8", "smode_moe_w4a8_gather_qmm"),
    "smode_small_batch_dense_w4a8_linear": (
        "mtplx.smode.prefill_w4a8",
        "smode_small_batch_dense_w4a8_linear",
    ),
    "GdnDvCompressedState": ("mtplx.smode.gdn_state_dv", "GdnDvCompressedState"),
    "quantize_gdn_state_dv": ("mtplx.smode.gdn_state_dv", "quantize_gdn_state_dv"),
    "dequantize_gdn_state_dv": ("mtplx.smode.gdn_state_dv", "dequantize_gdn_state_dv"),
    "ArmMeasurement": ("mtplx.smode.compare_runner", "ArmMeasurement"),
    "ArmOutcome": ("mtplx.smode.compare_runner", "ArmOutcome"),
    "CompareSModeReceipt": ("mtplx.smode.compare_runner", "CompareSModeReceipt"),
    "ConcurrentArmError": ("mtplx.smode.compare_runner", "ConcurrentArmError"),
    "format_compare_receipt_markdown": ("mtplx.smode.compare_runner", "format_compare_receipt_markdown"),
    "run_paired_kv_compare": ("mtplx.smode.compare_runner", "run_paired_kv_compare"),
    "run_paired_qsa_compare": ("mtplx.smode.compare_runner", "run_paired_qsa_compare"),
    "run_sequential_compare": ("mtplx.smode.compare_runner", "run_sequential_compare"),
}


def create_smode_runtime(
    compute_mode: Any,
    *,
    model_type: str = "qwen3_5",
    has_qsa: bool | None = None,
    indexer_n_heads: int = 0,
    num_recurrent_layers: int | None = None,
    model_name: str | None = None,
    has_mtp: bool | None = None,
    num_experts: int | None = None,
    chip_tier: Any = None,
    is_dual_die: bool | None = None,
    vision_is_fp16_sibling: bool = False,
    relaxed_spec_accept_tau: float | None = None,
) -> dict[str, Any] | None:
    """Pure-Python load-time S-Mode runtime context for server wiring (zero MLX import)."""
    mode = parse_compute_mode(compute_mode)
    if mode == ComputeMode.LOSSLESS:
        return None
    profile = build_smode_profile(
        mode,
        model_type=model_type,
        has_qsa=has_qsa,
        indexer_n_heads=indexer_n_heads,
        num_recurrent_layers=num_recurrent_layers,
        model_name=model_name,
        has_mtp=has_mtp,
        num_experts=num_experts,
        chip_tier=chip_tier,
        is_dual_die=is_dual_die,
        vision_is_fp16_sibling=vision_is_fp16_sibling,
        relaxed_spec_accept_tau=relaxed_spec_accept_tau,
    )
    return {
        "compute_mode": mode.wire_name,
        "module_loaded": True,
        "profile": profile,
        "profile_digest": profile.profile_digest,
        "schema_version": SMODE_SCHEMA_VERSION,
        "model_family": profile.model_family,
        "family_recipe_id": profile.family_recipe_id,
        "speculation_strategy": profile.speculation_strategy,
        "fallback_speculation_strategy": profile.fallback_speculation_strategy,
        "kv_mode": profile.kv_mode,
        "kv_quant_runtime_enabled": profile.kv_quant_runtime_enabled,
        "kv_quant_runtime_policy": profile.kv_quant_runtime_policy,
        "kv_compiled_verify_min_context": profile.kv_compiled_verify_min_context,
        "q4_verify_packs_enabled": profile.q4_verify_packs_enabled,
        "kv_log2_vscale_folding": profile.kv_log2_vscale_folding,
        "qsa_index_mode": profile.qsa_index_mode,
        "prefill_w4a8_dense": profile.prefill_w4a8_enabled,
        "prefill_w4a8_moe": profile.moe_w4a8_enabled,
        "small_batch_dense_w4a8_verify": profile.small_batch_dense_w4a8_enabled,
        "gdn_state_bits": profile.gdn_state_bits,
        "relaxed_spec_accept_enabled": profile.relaxed_spec_accept_enabled,
        "relaxed_spec_kl_receipt_required": profile.relaxed_spec_kl_receipt_required,
        "relaxed_spec_kl_budget": profile.relaxed_spec_kl_budget,
        "vision_precision": profile.vision_precision,
        "active_levers": profile.active_levers,
    }


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"mtplx.smode.{name}")
    if name in _LAZY_SYMBOLS:
        mod_name, attr_name = _LAZY_SYMBOLS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOWED_VISION_PRECISIONS",
    "ComputeMode",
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
    "VISION_PRECISION_BF16_UNTOUCHED",
    "VISION_PRECISION_FP16_UNTOUCHED",
    "assert_smode_zero_leak",
    "build_smode_profile",
    "build_smode_profile_from_execution_profile",
    "create_smode_runtime",
    "detect_chip_tier_and_dual_die",
    "evaluate_relaxed_speculative_acceptance",
    "kl_divergence_from_logits",
    "parse_compute_mode",
    "reset_smode_telemetry",
    "resolve_smode_family_recipe",
    "select_kv_num_splits",
    "smode_bytes_allocated",
    "smode_pipelines_built",
    "smode_telemetry_snapshot",
    *_LAZY_SUBMODULES,
    *_LAZY_SYMBOLS.keys(),
]
