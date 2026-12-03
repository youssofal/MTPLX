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
    DEFAULT_KV_TAIL_TOKENS,
    DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN,
    DEFAULT_RELAXED_SPEC_EXTREME_TAU,
    DEFAULT_RELAXED_SPEC_KL_BUDGET,
    KV_CROSSOVER_TOKENS_BY_CHIP,
    KV_MODE_LOSSLESS,
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    MODEL_FAMILY_DENSE_FULL_KV,
    MODEL_FAMILY_QSA_SPARSE,
    PrefillW4A8RefusedError,
    QSA_INDEX_MODE_OFF,
    QSA_INDEX_MODE_ROT_INT8,
    RelaxedAcceptanceReceipt,
    SMODE_SCHEMA_VERSION,
    SModeDisabledError,
    SModeProfile,
    VISION_PRECISION_BF16_UNTOUCHED,
    VISION_PRECISION_FP16_UNTOUCHED,
    assert_smode_zero_leak,
    build_smode_profile,
    build_smode_profile_from_execution_profile,
    detect_chip_tier_and_dual_die,
    evaluate_relaxed_speculative_acceptance,
    kl_divergence_from_logits,
    reset_smode_telemetry,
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
    "smode_kv_rot_k5v4_attention": ("mtplx.smode.kv_tiered_rot", "smode_kv_rot_k5v4_attention"),
    "QsaRot8Mirror": ("mtplx.smode.qsa_index_rot8", "QsaRot8Mirror"),
    "QsaRot8QualityReceipt": ("mtplx.smode.qsa_index_rot8", "QsaRot8QualityReceipt"),
    "measure_qsa_rot8_quality": ("mtplx.smode.qsa_index_rot8", "measure_qsa_rot8_quality"),
    "qsa_fp32_reference_scores": ("mtplx.smode.qsa_index_rot8", "qsa_fp32_reference_scores"),
    "ExecutionPhase": ("mtplx.smode.prefill_w4a8", "ExecutionPhase"),
    "pack_affine_weights_u32": ("mtplx.smode.prefill_w4a8", "pack_affine_weights_u32"),
    "prefill_w4a8_linear": ("mtplx.smode.prefill_w4a8", "prefill_w4a8_linear"),
    "quantize_activations_int8_gpu": ("mtplx.smode.prefill_w4a8", "quantize_activations_int8_gpu"),
    "select_w4a8_split_k": ("mtplx.smode.prefill_w4a8", "select_w4a8_split_k"),
    "should_use_prefill_w4a8": ("mtplx.smode.prefill_w4a8", "should_use_prefill_w4a8"),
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
) -> dict[str, Any] | None:
    """Pure-Python load-time S-Mode runtime context for server wiring (zero MLX import)."""
    mode = parse_compute_mode(compute_mode)
    if mode == ComputeMode.LOSSLESS:
        return None
    profile = build_smode_profile(mode, model_type=model_type)
    return {
        "compute_mode": mode.wire_name,
        "module_loaded": True,
        "profile": profile,
        "profile_digest": profile.profile_digest,
        "schema_version": SMODE_SCHEMA_VERSION,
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
    "DEFAULT_KV_TAIL_TOKENS",
    "DEFAULT_PREFILL_W4A8_MIN_PROMPT_LEN",
    "DEFAULT_RELAXED_SPEC_EXTREME_TAU",
    "DEFAULT_RELAXED_SPEC_KL_BUDGET",
    "KV_CROSSOVER_TOKENS_BY_CHIP",
    "KV_MODE_LOSSLESS",
    "KV_MODE_ROT_INT8",
    "KV_MODE_ROT_K5V4",
    "MODEL_FAMILY_DENSE_FULL_KV",
    "MODEL_FAMILY_QSA_SPARSE",
    "PrefillW4A8RefusedError",
    "QSA_INDEX_MODE_OFF",
    "QSA_INDEX_MODE_ROT_INT8",
    "RelaxedAcceptanceReceipt",
    "SMODE_SCHEMA_VERSION",
    "SModeDisabledError",
    "SModeProfile",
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
    "select_kv_num_splits",
    "smode_bytes_allocated",
    "smode_pipelines_built",
    "smode_telemetry_snapshot",
    *_LAZY_SUBMODULES,
    *_LAZY_SYMBOLS.keys(),
]
