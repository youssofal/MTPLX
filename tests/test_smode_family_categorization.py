# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify explicit per-model-family S-Mode categorization across the MTPLX lineup."""

from __future__ import annotations

import pytest

from mtplx.engine.contracts import ChipTier, ComputeMode
from mtplx.smode import (
    DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT,
    KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE,
    KV_RUNTIME_POLICY_OFF_LOSSLESS,
    KV_RUNTIME_POLICY_OFF_QSA,
    SMODE_FAMILY_RECIPES,
    SPECULATION_DFLASH2,
    SPECULATION_NATIVE_MTP,
    build_smode_profile,
    create_smode_runtime,
    resolve_smode_family_recipe,
)


def test_qsa_families_disable_runtime_kv_quant_and_assign_exact_speculation() -> None:
    """QSA families (Qwen4-35B-A3B, Flash-Next, Qwen4 Dense) keep runtime KV quant OFF."""
    p_35b = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert p_35b.family_recipe_id == "qwen4_moe"
    assert p_35b.speculation_strategy == SPECULATION_DFLASH2
    assert p_35b.fallback_speculation_strategy == SPECULATION_NATIVE_MTP
    assert p_35b.kv_quant_runtime_enabled is False
    assert p_35b.kv_quant_runtime_policy == KV_RUNTIME_POLICY_OFF_QSA
    assert p_35b.q4_verify_packs_enabled is False
    assert p_35b.moe_w4a8_enabled is False
    assert p_35b.small_batch_dense_w4a8_enabled is False

    p_fn = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_exp",
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert p_fn.family_recipe_id == "qwen4_exp"
    assert p_fn.speculation_strategy == SPECULATION_NATIVE_MTP
    assert p_fn.fallback_speculation_strategy == SPECULATION_DFLASH2
    assert p_fn.kv_quant_runtime_enabled is False
    assert p_fn.kv_quant_runtime_policy == KV_RUNTIME_POLICY_OFF_QSA
    assert p_fn.q4_verify_packs_enabled is False
    assert p_fn.moe_w4a8_enabled is False
    assert p_fn.small_batch_dense_w4a8_enabled is False


@pytest.mark.parametrize(
    ("model_type", "expected_recipe", "expect_moe_w4a8", "expect_dense_w4a8"),
    [
        ("qwen3_8", "qwen3_8", False, True),
        ("qwen3_6_moe", "qwen3_6_moe", True, False),
        ("qwen3_6", "qwen3_6", False, True),
        ("qwen3_5_moe", "qwen3_5_moe", True, False),
        ("qwen3_5", "qwen3_5", False, True),
        ("inkling", "inkling", False, True),
    ],
)
def test_full_kv_families_categorize_kv_quant_above_64k_across_all_chips(
    model_type: str,
    expected_recipe: str,
    expect_moe_w4a8: bool,
    expect_dense_w4a8: bool,
) -> None:
    """Full-KV families enable tiered KV past 64K (never regressing M1-M5 compiled verify)."""
    for tier in (ChipTier.M1_M2, ChipTier.M3_M4, ChipTier.M5_NAX):
        prof = build_smode_profile(
            ComputeMode.SMODE_STANDARD,
            model_type=model_type,
            chip_tier=tier,
            is_dual_die=False,
        )
        assert prof.family_recipe_id == expected_recipe
        assert prof.speculation_strategy == SPECULATION_DFLASH2
        assert prof.kv_quant_runtime_enabled is True
        assert prof.kv_quant_runtime_policy == KV_RUNTIME_POLICY_ABOVE_64K_OR_PRESSURE
        assert prof.kv_compiled_verify_min_context == DEFAULT_COMPILED_VERIFY_KV_MIN_CONTEXT
        assert prof.q4_verify_packs_enabled is False
        assert prof.moe_w4a8_enabled is expect_moe_w4a8
        assert prof.small_batch_dense_w4a8_enabled is expect_dense_w4a8


@pytest.mark.parametrize("model_type", ["nemochonk", "mistral_large5_text"])
def test_nano_keeps_its_native_cache_in_smode(model_type: str) -> None:
    ctx = create_smode_runtime(
        ComputeMode.SMODE_STANDARD, model_type=model_type,
        chip_tier=ChipTier.M5_NAX, is_dual_die=False, has_mtp=True,
    )
    assert ctx is not None
    assert ctx["family_recipe_id"] == "nemochonk"
    assert ctx["speculation_strategy"] == SPECULATION_NATIVE_MTP
    assert ctx["kv_quant_runtime_enabled"] is False
    assert ctx["profile"].gdn_state_bits == 0
    assert ctx["profile"].kv_mode == "lossless"


def test_lossless_mode_keeps_all_smode_runtime_flags_off() -> None:
    for recipe_id in SMODE_FAMILY_RECIPES:
        prof = build_smode_profile(
            ComputeMode.LOSSLESS,
            model_type=recipe_id,
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        )
        assert prof.kv_quant_runtime_enabled is False
        assert prof.kv_quant_runtime_policy == KV_RUNTIME_POLICY_OFF_LOSSLESS
        assert prof.q4_verify_packs_enabled is False
        assert prof.moe_w4a8_enabled is False
        assert prof.small_batch_dense_w4a8_enabled is False


def test_recipe_serialization_and_resolver_aliases() -> None:
    assert resolve_smode_family_recipe("Qwen3.8-Flash-Next").recipe_id == "qwen4_exp"
    assert resolve_smode_family_recipe("qwen4_moe_text").recipe_id == "qwen4_moe"
    assert resolve_smode_family_recipe("bonsai_27b").recipe_id == "qwen3_8"
    payload = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    ).to_dict()
    assert payload["family_recipe_id"] == "qwen4_moe"
    assert payload["speculation_strategy"] == SPECULATION_DFLASH2
    assert payload["kv_quant_runtime_enabled"] is False
    assert payload["q4_verify_packs_enabled"] is False


def test_real_installed_qwen38_27b_and_qwen36_35b_a3b_config_resolution() -> None:
    """Resolve real installed Qwen3.8-27B (qwen3_5_text) and Qwen3.6-35B-A3B
    (qwen3_5_moe_text) configs via model_name / has_mtp / num_experts."""
    import json
    from pathlib import Path

    # Synthetic checks matching exact installed config.json fields.
    r_38_by_name = resolve_smode_family_recipe(
        "qwen3_5_text",
        model_name="Qwen3.8-27B-MTPLX-Optimized-Speed",
        has_mtp=True,
    )
    assert r_38_by_name.recipe_id == "qwen3_8"
    assert r_38_by_name.fallback_speculation == SPECULATION_NATIVE_MTP

    r_38_by_mtp = resolve_smode_family_recipe("qwen3_5_text", has_mtp=True)
    assert r_38_by_mtp.recipe_id == "qwen3_8"
    assert r_38_by_mtp.fallback_speculation == SPECULATION_NATIVE_MTP

    # Bare qwen3_5_text without MTP stays qwen3_5.
    assert resolve_smode_family_recipe("qwen3_5_text").recipe_id == "qwen3_5"

    r_36_moe = resolve_smode_family_recipe(
        "qwen3_5_moe_text",
        model_name="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        has_mtp=True,
        num_experts=256,
    )
    assert r_36_moe.recipe_id == "qwen3_6_moe"
    assert r_36_moe.moe_prefill_w4a8_enabled is True
    assert r_36_moe.fallback_speculation == SPECULATION_NATIVE_MTP

    p_38 = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen3_5_text",
        model_name="Qwen3.8-27B-MTPLX-Optimized-Speed",
        has_mtp=True,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert p_38.family_recipe_id == "qwen3_8"
    assert p_38.fallback_speculation_strategy == SPECULATION_NATIVE_MTP

    p_36 = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen3_5_moe_text",
        model_name="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        has_mtp=True,
        num_experts=256,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert p_36.family_recipe_id == "qwen3_6_moe"
    assert p_36.moe_w4a8_enabled is True

    # Verify against real installed pack config.json files when present locally (skip on CI if absent).
    models_root = Path.home() / ".mtplx" / "models"
    cases = (
        ("Qwen3.8-27B-MTPLX-Optimized-Speed", "qwen3_8"),
        ("Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed", "qwen3_6_moe"),
    )
    found_any = False
    for pack_name, expected_recipe in cases:
        cfg_path = models_root / pack_name / "config.json"
        if not cfg_path.is_file():
            continue
        found_any = True
        cfg = json.loads(cfg_path.read_text("utf-8"))
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        mt = str(text_cfg.get("model_type") or cfg.get("model_type") or "")
        mtp_layers = int(text_cfg.get("mtp_num_hidden_layers") or cfg.get("mtp_num_hidden_layers") or 0)
        n_experts = text_cfg.get("num_experts")
        prof = build_smode_profile(
            ComputeMode.SMODE_STANDARD,
            model_type=mt,
            model_name=pack_name,
            has_mtp=mtp_layers > 0,
            num_experts=int(n_experts) if n_experts is not None else None,
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        )
        assert prof.family_recipe_id == expected_recipe, (pack_name, mt, prof)
        assert prof.fallback_speculation_strategy == SPECULATION_NATIVE_MTP
    if not found_any:
        pytest.skip("Real installed Qwen3.8-27B / Qwen3.6-35B-A3B packs not present on this host")


def test_create_smode_runtime_forwards_model_name_has_mtp_num_experts() -> None:
    """create_smode_runtime forwards model_name, has_mtp, and num_experts to build_smode_profile."""
    assert (
        create_smode_runtime(
            ComputeMode.LOSSLESS,
            model_type="qwen3_5_text",
            model_name="Qwen3.8-27B-MTPLX-Optimized-Speed",
            has_mtp=True,
        )
        is None
    )

    rt_38 = create_smode_runtime(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen3_5_text",
        model_name="Qwen3.8-27B-MTPLX-Optimized-Speed",
        has_mtp=True,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert rt_38 is not None
    assert rt_38["family_recipe_id"] == "qwen3_8"
    assert rt_38["profile"].family_recipe_id == "qwen3_8"
    assert rt_38["fallback_speculation_strategy"] == SPECULATION_NATIVE_MTP

    rt_36 = create_smode_runtime(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen3_5_moe_text",
        model_name="Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
        has_mtp=True,
        num_experts=256,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    assert rt_36 is not None
    assert rt_36["family_recipe_id"] == "qwen3_6_moe"
    assert rt_36["profile"].family_recipe_id == "qwen3_6_moe"
    assert rt_36["prefill_w4a8_moe"] is True
    assert rt_36["fallback_speculation_strategy"] == SPECULATION_NATIVE_MTP


def test_server_load_optional_smode_hook_forwards_model_name_mtp_and_experts():
    from mtplx.server import openai as openai_mod

    ctx_38 = openai_mod._load_optional_smode_hook(
        ComputeMode.SMODE_STANDARD,
        model_config={
            "text_config": {
                "model_type": "qwen3_5_text",
                "mtp_num_hidden_layers": 1,
            }
        },
        model_name="/models/Qwen3.8-27B-MTPLX-Optimized-Speed",
    )
    assert ctx_38 is not None
    assert ctx_38["family_recipe_id"] == "qwen3_8"
    assert ctx_38["fallback_speculation_strategy"] == SPECULATION_NATIVE_MTP

    ctx_36 = openai_mod._load_optional_smode_hook(
        ComputeMode.SMODE_STANDARD,
        model_config={
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "num_experts": 256,
                "mtp_num_hidden_layers": 1,
            }
        },
        model_name="/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
    )
    assert ctx_36 is not None
    assert ctx_36["family_recipe_id"] == "qwen3_6_moe"
    assert ctx_36["prefill_w4a8_moe"] is True

    ctx_fp16 = openai_mod._load_optional_smode_hook(
        ComputeMode.SMODE_STANDARD,
        model_config={
            "text_config": {
                "model_type": "qwen4_moe_text",
                "indexer_n_heads": 4,
                "num_experts": 256,
            },
            "vision_config": {"dtype": "float16"},
        },
        model_name="/models/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
    )
    assert ctx_fp16 is not None
    assert ctx_fp16["family_recipe_id"] == "qwen4_moe"
    assert ctx_fp16["kv_quant_runtime_enabled"] is False
    assert ctx_fp16["vision_precision"] == "fp16_untouched"
