# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU proof suite for Qwen4 Day-Zero 1M Context, Exact Shapes, Vision Derivation, and S-Mode QSA KV.

Runs strictly on CPU (ZERO GPU model loads, ZERO giant 1M GPU buffer allocations):
  1. Exact config resolution, architecture validation, geometry, and MTP/QSA/PLE
     specs for:
       - Qwen4-35B-A3B-1118 (qwen4_moe, 40L, H=2048, 256 experts top-8,
         ple_layer_ids=[2], 1,048,576 ctx, 4x256 QSA budget=2048 ratio=4)
       - Qwen4-27B dense (qwen4, 64L, H=5120, I=17408, 0 experts, no PLE,
         mtp_num_hidden_layers=1, 262K & 1M ctx, 16x256 QSA, vision out=5120)
       - Qwen4-4B dense (qwen4, 36L, H=2560, 0 experts, no PLE, vision out=2560)
  2. Vision out_hidden_size auto-derivation (qwen4_defaults + Qwen3VLVisionConfig
     + vision_spec_for_model_dir) and Law 1 fail-closed vision_graft validation.
  3. S-Mode QSA KV storage compression (Standard rot_int8 + Extreme rot_k5v4)
     alongside INT8 rotated QSA indexing, zero-leak Lossless isolation, Law 1
     untouched BF16/FP16 vision tower, and 32 GB Mac Qwen4-27B 262K+ lift.
  4. Memory planning across 16/32/64/128/256/512 GB RAM tiers in Lossless,
     S-Mode Standard, and S-Mode Extreme with zero overflow/clamp at 1,048,576.
  5. QSA index block math, split calculation, and <= 65535 Metal grid bounds at
     1,048,576 positions across v3_qsa_index and qsa_index_rot8.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mtplx.artifacts import _is_qwen4_exp_mtp_layout
from mtplx.backends import (
    descriptors,
    family_settings,
    geometry,
    qwen4_defaults,
    signature,
)
from mtplx.engine.contracts import (
    ChipTier,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    StorageAdmission,
)
from mtplx.kernels.v3_qsa_index import (
    MAX_METAL_GRID_TGS,
    qsa_v3_dispatch_geometry,
    select_qsa_split_blocks,
)
from mtplx.memory_plan import (
    COMPUTE_MODE_KV_FACTOR,
    GIB,
    KV_MODE_BYTE_FACTOR,
    ModelMemoryProfile,
    dense_kv_bytes_per_token_from_config,
    gdn_state_bytes_from_config,
    kv_byte_factor_for_mode,
    normalize_compute_mode,
    normalize_kv_mode,
    plan_memory,
    plan_unified_admission,
    qsa_aux_bytes_per_token_from_config,
    recommended_max_lanes,
)
from mtplx.models import qwen4_exp
from mtplx.qwen4_fixed_verify import is_qwen4_fixed_verify_config
from mtplx.smode import (
    KV_MODE_LOSSLESS,
    KV_MODE_ROT_INT8,
    KV_MODE_ROT_K5V4,
    MODEL_FAMILY_QSA_SPARSE,
    QSA_INDEX_MODE_OFF,
    QSA_INDEX_MODE_ROT_INT8,
    SModeDisabledError,
    SModeProfile,
    VISION_PRECISION_BF16_UNTOUCHED,
    VISION_PRECISION_FP16_UNTOUCHED,
    assert_smode_zero_leak,
    build_smode_profile,
    build_smode_profile_from_execution_profile,
    evaluate_relaxed_speculative_acceptance,
    reset_smode_telemetry,
    smode_bytes_allocated,
    smode_pipelines_built,
)
from mtplx.smode.kv_tiered_rot import TieredRotKVCache
from mtplx.smode.qsa_index_rot8 import (
    QSA_ROT8_KEYS_PER_TG,
    QSA_ROT8_MAX_GRID_TGS,
    QSA_ROT8_MIRROR_GRID_X_CAP,
    QsaRot8Mirror,
    qsa_rot8_mirror_grid,
    qsa_rot8_score_grid,
)
from mtplx.vision import vision_spec_for_model_dir
from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionConfig
from mtplx.vision_graft import (
    VISION_FILE,
    VisionGraftError,
    expected_qwen4_vision_keys,
    graft_vision_tower,
    is_qwen4_vision_config,
    validate_qwen4_vision_artifact,
)

CONTEXT_262K = 262_144
CONTEXT_1M = 1_048_576
RAM_TIERS_GB = (16, 32, 64, 128, 256, 512)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Exact Qwen4 Shape Factories
# ---------------------------------------------------------------------------


def _qwen4_35b_a3b_1118_config(*, omit_vision_out_hidden: bool = False) -> dict[str, Any]:
    """Qwen4-35B-A3B-1118 MoE shape (40L, H=2048, 256E top-8, PLE=[2], 1M ctx)."""
    vcfg: dict[str, Any] = {
        "model_type": "qwen4_moe_vision",
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [],
    }
    if not omit_vision_out_hidden:
        vcfg["out_hidden_size"] = 2048
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "eos_token_id": 248044,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248_320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_act": "silu",
            "max_position_embeddings": CONTEXT_1M,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "partial_rotary_factor": 1.0,
            "rope_theta": 10_000_000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        "vision_config": vcfg,
    }


def _qwen4_27b_dense_config(
    *,
    max_position_embeddings: int = CONTEXT_262K,
    omit_vision_out_hidden: bool = False,
) -> dict[str, Any]:
    """Qwen4-27B dense shape (64L, 16 QSA, H=5120, I=17408, MTP=1, 16x256 QSA)."""
    vcfg: dict[str, Any] = {
        "model_type": "qwen4_vision",
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [],
    }
    if not omit_vision_out_hidden:
        vcfg["out_hidden_size"] = 5120
    return {
        "model_type": "qwen4",
        "architectures": ["Qwen4ForConditionalGeneration"],
        "eos_token_id": 248044,
        "text_config": {
            "model_type": "qwen4_text",
            "vocab_size": 248_320,
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 17_408,
            "hidden_act": "silu",
            "max_position_embeddings": max_position_embeddings,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "num_experts": 0,
            "ple_layer_ids": [],
            "mtp_num_hidden_layers": 1,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 16,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "partial_rotary_factor": 1.0,
            "rope_theta": 10_000_000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        "vision_config": vcfg,
    }


def _qwen4_4b_dense_config(
    *,
    max_position_embeddings: int = CONTEXT_1M,
    omit_vision_out_hidden: bool = False,
) -> dict[str, Any]:
    """Qwen4-4B dense shape (36L, 9 QSA, H=2560, 0 experts, vision out=2560)."""
    vcfg: dict[str, Any] = {
        "model_type": "qwen4_vision",
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [],
    }
    if not omit_vision_out_hidden:
        vcfg["out_hidden_size"] = 2560
    return {
        "model_type": "qwen4",
        "architectures": ["Qwen4ForConditionalGeneration"],
        "eos_token_id": 248044,
        "text_config": {
            "model_type": "qwen4_text",
            "vocab_size": 248_320,
            "hidden_size": 2560,
            "num_hidden_layers": 36,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 9216,
            "hidden_act": "silu",
            "max_position_embeddings": max_position_embeddings,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 0,
            "ple_layer_ids": [],
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 16,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "partial_rotary_factor": 1.0,
            "rope_theta": 10_000_000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        "vision_config": vcfg,
    }


# ---------------------------------------------------------------------------
# Pure-CPU Safetensors Writers for Vision Graft Tests (Zero GPU / Zero MLX)
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_raw_safetensors(
    path: Path, specs: dict[str, tuple[str, list[int]]]
) -> None:
    """Write a valid safetensors file with minimal header-matched raw bytes (pure CPU)."""
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I8": 1}
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    lengths: list[int] = []
    for key, (dtype, shape) in specs.items():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        nbytes = numel * dtype_bytes[dtype]
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        lengths.append(nbytes)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for idx, nbytes in enumerate(lengths):
            out.write(bytes([(idx + 1) % 251]) * nbytes)


def _qwen4_tiny_vision_specs(
    *,
    text_hidden: int,
    vision_hidden: int = 8,
    intermediate_size: int = 16,
    depth: int = 2,
    patch_size: int = 2,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    in_channels: int = 3,
    num_pos_embed: int = 4,
    out_hidden_size: int | None = None,
    prefix: str = "model.visual.",
    dtype: str = "BF16",
    pt_layout: bool = True,
) -> dict[str, tuple[str, list[int]]]:
    out_dim = text_hidden if out_hidden_size is None else out_hidden_size
    merged = vision_hidden * (spatial_merge_size**2)
    patch_shape = (
        [vision_hidden, in_channels, temporal_patch_size, patch_size, patch_size]
        if pt_layout
        else [vision_hidden, temporal_patch_size, patch_size, patch_size, in_channels]
    )
    specs: dict[str, tuple[str, list[int]]] = {
        "model.language_model.embed_tokens.weight": ("BF16", [16, text_hidden]),
        f"{prefix}patch_embed.proj.weight": (dtype, patch_shape),
        f"{prefix}patch_embed.proj.bias": (dtype, [vision_hidden]),
        f"{prefix}pos_embed.weight": (dtype, [num_pos_embed, vision_hidden]),
        f"{prefix}merger.norm.weight": (dtype, [vision_hidden]),
        f"{prefix}merger.norm.bias": (dtype, [vision_hidden]),
        f"{prefix}merger.linear_fc1.weight": (dtype, [merged, merged]),
        f"{prefix}merger.linear_fc1.bias": (dtype, [merged]),
        f"{prefix}merger.linear_fc2.weight": (dtype, [out_dim, merged]),
        f"{prefix}merger.linear_fc2.bias": (dtype, [out_dim]),
    }
    for i in range(depth):
        b = f"{prefix}blocks.{i}."
        specs[f"{b}norm1.weight"] = (dtype, [vision_hidden])
        specs[f"{b}norm1.bias"] = (dtype, [vision_hidden])
        specs[f"{b}norm2.weight"] = (dtype, [vision_hidden])
        specs[f"{b}norm2.bias"] = (dtype, [vision_hidden])
        specs[f"{b}attn.qkv.weight"] = (dtype, [3 * vision_hidden, vision_hidden])
        specs[f"{b}attn.qkv.bias"] = (dtype, [3 * vision_hidden])
        specs[f"{b}attn.proj.weight"] = (dtype, [vision_hidden, vision_hidden])
        specs[f"{b}attn.proj.bias"] = (dtype, [vision_hidden])
        specs[f"{b}mlp.linear_fc1.weight"] = (dtype, [intermediate_size, vision_hidden])
        specs[f"{b}mlp.linear_fc1.bias"] = (dtype, [intermediate_size])
        specs[f"{b}mlp.linear_fc2.weight"] = (dtype, [vision_hidden, intermediate_size])
        specs[f"{b}mlp.linear_fc2.bias"] = (dtype, [vision_hidden])
    return specs


# ===========================================================================
# 1. Exact Shapes Validation (35B-A3B-1118, 27B Dense, 4B Dense) + 1M Context
# ===========================================================================


def test_qwen4_35b_a3b_1118_exact_shape_and_1m_context() -> None:
    cfg = _qwen4_35b_a3b_1118_config()
    variant = qwen4_defaults.qwen4_variant(cfg)
    assert variant == "qwen4_moe"

    resolved = qwen4_defaults.resolve_qwen4_text_config(cfg, variant=variant)
    qwen4_defaults.validate_qwen4_architecture(
        resolved, variant=variant, require_ple_eos=True
    )

    assert resolved["num_hidden_layers"] == 40
    assert resolved["hidden_size"] == 2048
    assert resolved["num_experts"] == 256
    assert resolved["num_experts_per_tok"] == 8
    assert resolved["ple_layer_ids"] == [2]
    assert resolved["max_position_embeddings"] == CONTEXT_1M
    assert resolved["indexer_n_heads"] == 4
    assert resolved["indexer_head_dim"] == 256
    assert resolved["indexer_budget"] == 2048
    assert resolved["indexer_compress_ratio"] == 4
    assert resolved["layer_types"].count("indexed_attention") == 10
    assert resolved["layer_types"].count("linear_attention") == 30
    assert resolved["layer_types"][1] == "linear_attention"  # 1-indexed PLE layer 2

    sig = signature.read(cfg)
    assert sig.servable is True, sig.invalid
    geom = geometry.Geometry.from_config(cfg)
    assert geom.width == 2048 and geom.layers == 40
    dgeom = family_settings.derived_geometry(cfg)
    assert dgeom["kv_bytes_per_token"] == 10 * 2 * 2 * 256 * 2  # 20,480 B/tok

    qsa_spec = qwen4_defaults.qsa_memory_spec_from_config(cfg)
    assert qsa_spec is not None
    assert qsa_spec["qsa_layers"] == 10
    assert qsa_spec["indexer_n_heads"] == 4
    assert qsa_spec["indexer_head_dim"] == 256
    assert qsa_spec["indexer_budget"] == 2048
    assert qsa_spec["indexer_compress_ratio"] == 4
    assert is_qwen4_fixed_verify_config(cfg) is True

    args = qwen4_exp.ModelArgs.from_dict(cfg)
    text_args = qwen4_exp.TextArgs.from_dict(args.text_config)
    assert text_args.num_experts == 256
    assert text_args.num_experts_per_tok == 8
    assert text_args.ple_layer_ids == [2]
    assert text_args.max_position_embeddings == CONTEXT_1M

    inspection = {
        "model_type": "qwen4_moe",
        "text_model_type": "qwen4_moe_text",
        "config": cfg,
    }
    base_desc = descriptors.descriptor_from_inspection(inspection)
    assert descriptors.model_family_from_inspection(inspection, descriptor=base_desc) == "qwen4_moe"


@pytest.mark.parametrize("max_pos", [CONTEXT_262K, CONTEXT_1M])
def test_qwen4_27b_dense_exact_shape_mtp_and_1m_context(max_pos: int) -> None:
    cfg = _qwen4_27b_dense_config(max_position_embeddings=max_pos)
    variant = qwen4_defaults.qwen4_variant(cfg)
    assert variant == "qwen4"

    resolved = qwen4_defaults.resolve_qwen4_text_config(cfg, variant=variant)
    qwen4_defaults.validate_qwen4_architecture(resolved, variant=variant)

    assert resolved["num_hidden_layers"] == 64
    assert resolved["hidden_size"] == 5120
    assert resolved["intermediate_size"] == 17_408
    assert resolved["num_experts"] == 0
    assert resolved["ple_layer_ids"] == []
    assert resolved["mtp_num_hidden_layers"] == 1
    assert resolved["max_position_embeddings"] == max_pos
    assert resolved["indexer_n_heads"] == 16
    assert resolved["indexer_head_dim"] == 256
    assert resolved["indexer_budget"] == 2048
    assert resolved["indexer_compress_ratio"] == 4
    assert resolved["layer_types"].count("indexed_attention") == 16
    assert resolved["layer_types"].count("linear_attention") == 48

    sig = signature.read(cfg)
    assert sig.servable is True, sig.invalid
    geom = geometry.Geometry.from_config(cfg)
    assert geom.width == 5120 and geom.layers == 64
    assert _is_qwen4_exp_mtp_layout(cfg, {"mtp.layers.0.fc.weight"}) is True
    assert is_qwen4_fixed_verify_config(cfg) is True

    # Exact BF16 KV width: 16 QSA layers x 2 (K+V) x 4 kv_heads x 256 head_dim x 2B = 65,536 B/tok.
    kv_bpt = dense_kv_bytes_per_token_from_config(cfg)
    assert kv_bpt == 65_536
    # 262,144 tokens x 65,536 B/tok = 16 GiB (~17.18 GB) BF16 KV.
    assert kv_bpt * CONTEXT_262K == 16 * GIB

    args = qwen4_exp.ModelArgs.from_dict(cfg)
    text_args = qwen4_exp.TextArgs.from_dict(args.text_config)
    assert text_args.num_hidden_layers == 64
    assert text_args.hidden_size == 5120
    assert text_args.intermediate_size == 17_408
    assert text_args.num_experts == 0
    assert text_args.max_position_embeddings == max_pos

    vdefaults = qwen4_defaults.vision_defaults_for(cfg)
    assert vdefaults["out_hidden_size"] == 5120


def test_qwen4_4b_dense_exact_shape_and_vision_hidden() -> None:
    cfg = _qwen4_4b_dense_config()
    variant = qwen4_defaults.qwen4_variant(cfg)
    assert variant == "qwen4"

    resolved = qwen4_defaults.resolve_qwen4_text_config(cfg, variant=variant)
    qwen4_defaults.validate_qwen4_architecture(resolved, variant=variant)

    assert resolved["num_hidden_layers"] == 36
    assert resolved["hidden_size"] == 2560
    assert resolved["num_experts"] == 0
    assert resolved["ple_layer_ids"] == []
    assert resolved["layer_types"].count("indexed_attention") == 9
    assert resolved["layer_types"].count("linear_attention") == 27

    sig = signature.read(cfg)
    assert sig.servable is True, sig.invalid
    geom = geometry.Geometry.from_config(cfg)
    assert geom.width == 2560 and geom.layers == 36
    assert dense_kv_bytes_per_token_from_config(cfg) == 9 * 2 * 4 * 256 * 2  # 36,864 B/tok
    assert qwen4_defaults.vision_defaults_for(cfg)["out_hidden_size"] == 2560

    args = qwen4_exp.ModelArgs.from_dict(cfg)
    text_args = qwen4_exp.TextArgs.from_dict(args.text_config)
    assert text_args.num_hidden_layers == 36
    assert text_args.hidden_size == 2560
    assert text_args.num_experts == 0


# ===========================================================================
# 2. Vision out_hidden_size Auto-Derivation & Law 1 Fail-Closed Vision Graft
# ===========================================================================


def test_vision_defaults_auto_derivation_across_shapes_and_fallbacks(tmp_path: Path) -> None:
    # 1. Nested text_config.hidden_size auto-derivation (27B=5120, 4B=2560, 35B-A3B=2048)
    cfg_27b = _qwen4_27b_dense_config(omit_vision_out_hidden=True)
    cfg_35b = _qwen4_35b_a3b_1118_config(omit_vision_out_hidden=True)
    cfg_4b = _qwen4_4b_dense_config(omit_vision_out_hidden=True)

    assert qwen4_defaults.vision_defaults_for(cfg_27b)["out_hidden_size"] == 5120
    assert qwen4_defaults.vision_defaults_for(cfg_35b)["out_hidden_size"] == 2048
    assert qwen4_defaults.vision_defaults_for(cfg_4b)["out_hidden_size"] == 2560

    # 2. Top-level hidden_size on flat config
    assert qwen4_defaults.vision_defaults_for({"model_type": "qwen4_text", "hidden_size": 5120})["out_hidden_size"] == 5120
    assert qwen4_defaults.vision_defaults_for({"model_type": "qwen4", "hidden_size": 2560})["out_hidden_size"] == 2560

    # 3. String model_type fallbacks preserved
    assert qwen4_defaults.vision_defaults_for("qwen4")["out_hidden_size"] == 2048
    assert qwen4_defaults.vision_defaults_for("qwen4_moe")["out_hidden_size"] == 2048
    assert qwen4_defaults.vision_defaults_for("qwen4_exp")["out_hidden_size"] == 2560
    assert qwen4_defaults.vision_defaults_for("qwen4_exp_vision")["out_hidden_size"] == 2560

    # 4. Standalone vision_config dict must NEVER mistake ViT hidden_size (1152) for out_hidden_size!
    assert qwen4_defaults.vision_defaults_for({"model_type": "qwen4_vision", "hidden_size": 1152})["out_hidden_size"] == 2048
    assert qwen4_defaults.vision_defaults_for({"model_type": "qwen4_exp_vision", "hidden_size": 1152})["out_hidden_size"] == 2560

    # 5. Qwen3VLVisionConfig.from_dict + vision_spec_for_model_dir auto-derive exact out_hidden_size
    for name, cfg, expected_out in (
        ("qwen4_27b", cfg_27b, 5120),
        ("qwen4_35b_a3b", cfg_35b, 2048),
        ("qwen4_4b", cfg_4b, 2560),
    ):
        vc = Qwen3VLVisionConfig.from_dict(cfg["vision_config"], parent_config=cfg)
        assert vc.out_hidden_size == expected_out, name

        pack_dir = tmp_path / name
        _write_json(pack_dir / "config.json", cfg)
        _write_json(
            pack_dir / "model.safetensors.index.json",
            {"weight_map": {"vision_tower.patch_embed.proj.weight": "model-vision.safetensors"}},
        )
        spec = vision_spec_for_model_dir(pack_dir)
        assert spec is not None
        assert spec.out_hidden_size == expected_out, name
        assert spec.vision_start_token_id == 248_053
        assert spec.vision_end_token_id == 248_054
        assert spec.image_token_id == 248_056
        assert spec.video_token_id == 248_057


@pytest.mark.parametrize(
    "label,cfg_fn,expected_out_hidden",
    [
        ("qwen4_27b", lambda: _qwen4_27b_dense_config(omit_vision_out_hidden=True), 5120),
        ("qwen4_35b_a3b", lambda: _qwen4_35b_a3b_1118_config(omit_vision_out_hidden=True), 2048),
        ("qwen4_4b", lambda: _qwen4_4b_dense_config(omit_vision_out_hidden=True), 2560),
    ],
)
def test_vision_graft_qwen4_shapes_and_law1_fail_closed(
    tmp_path: Path,
    label: str,
    cfg_fn,
    expected_out_hidden: int,
) -> None:
    # Full 27-block Qwen4 schema expects exactly 3 + 27*12 + 6 = 333 keys.
    full_cfg = cfg_fn()
    assert is_qwen4_vision_config(full_cfg) is True
    assert len(expected_qwen4_vision_keys(full_cfg)) == 333

    # Build tiny pure-CPU safetensors fixture with omitted out_hidden_size in source vision_config.
    tiny_cfg = cfg_fn()
    tiny_cfg["vision_config"].update(
        {
            "depth": 2,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 4,
            "deepstack_visual_indexes": [],
        }
    )
    assert "out_hidden_size" not in tiny_cfg["vision_config"]

    source = tmp_path / f"{label}_source"
    dest = tmp_path / f"{label}_dest"
    _write_json(source / "config.json", tiny_cfg)
    _write_json(
        source / "preprocessor_config.json",
        {"patch_size": 2, "merge_size": 2, "temporal_patch_size": 2},
    )
    src_specs = _qwen4_tiny_vision_specs(
        text_hidden=expected_out_hidden,
        depth=2,
        dtype="BF16",
    )
    _write_raw_safetensors(source / "model-00001-of-00001.safetensors", src_specs)
    _write_json(
        source / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 1024},
            "weight_map": {k: "model-00001-of-00001.safetensors" for k in src_specs},
        },
    )

    dest_text_only = {k: v for k, v in tiny_cfg.items() if k != "vision_config"}
    _write_json(dest / "config.json", dest_text_only)
    _write_raw_safetensors(
        dest / "model-00001-of-00002.safetensors",
        {"language_model.model.embed_tokens.weight": ("BF16", [16, expected_out_hidden])},
    )
    _write_json(
        dest / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 1024, "total_parameters": 256},
            "weight_map": {
                "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors"
            },
        },
    )

    report = graft_vision_tower(source, dest, verify_load=False)
    assert report["status"] == "grafted"
    # 3 + 2*12 + 6 = 33 vision tensors
    assert report["tensors"] == 33
    assert report["verified"]["qwen4_artifact"] is True
    assert report["verified"]["out_hidden_size"] == expected_out_hidden
    assert report["verified"]["dtypes"] == {"BF16": 33}

    grafted_cfg = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    assert grafted_cfg["vision_config"]["out_hidden_size"] == expected_out_hidden
    assert grafted_cfg["vision_start_token_id"] == 248_053
    assert grafted_cfg["vision_end_token_id"] == 248_054

    val = validate_qwen4_vision_artifact(dest, expected_dtype="BF16")
    assert val["ok"] is True
    assert val["out_hidden_size"] == expected_out_hidden
    assert val["total_tensors"] == 33
    assert (dest / VISION_FILE).is_file()

    # Wrong dtype expectation fails closed
    with pytest.raises(VisionGraftError, match="expected 'F16'"):
        validate_qwen4_vision_artifact(dest, expected_dtype="F16")

    # Missing vision key fails closed
    idx_path = dest / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    del idx_data["weight_map"]["vision_tower.merger.linear_fc2.weight"]
    _write_json(idx_path, idx_data)
    with pytest.raises(VisionGraftError, match="missing 1 expected Qwen4 vision"):
        validate_qwen4_vision_artifact(dest)


def test_vision_graft_law1_rejects_quantized_vision_and_out_hidden_mismatch(
    tmp_path: Path,
) -> None:
    # 1. Quantized (U32) vision tensor MUST be rejected before grafting (Law 1).
    cfg = _qwen4_27b_dense_config(omit_vision_out_hidden=True)
    cfg["vision_config"].update(
        {
            "depth": 1,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 4,
        }
    )
    src_q = tmp_path / "src_quant"
    dst_q = tmp_path / "dst_quant"
    _write_json(src_q / "config.json", cfg)
    _write_json(src_q / "preprocessor_config.json", {"patch_size": 2})
    bad_specs = _qwen4_tiny_vision_specs(text_hidden=5120, depth=1, dtype="BF16")
    bad_specs["model.visual.blocks.0.attn.qkv.weight"] = ("U32", [24, 8])
    _write_raw_safetensors(src_q / "model-00001-of-00001.safetensors", bad_specs)
    _write_json(
        src_q / "model.safetensors.index.json",
        {"weight_map": {k: "model-00001-of-00001.safetensors" for k in bad_specs}},
    )
    _write_json(dst_q / "config.json", {k: v for k, v in cfg.items() if k != "vision_config"})
    _write_json(
        dst_q / "model.safetensors.index.json",
        {"weight_map": {"language_model.model.embed_tokens.weight": "w.safetensors"}},
    )
    with pytest.raises(VisionGraftError, match="Law 1"):
        graft_vision_tower(src_q, dst_q, verify_load=False)

    # 2. Mismatched merger out_hidden_size (2048 on 5120 Qwen4-27B trunk) MUST fail closed!
    src_mm = tmp_path / "src_mismatch"
    dst_mm = tmp_path / "dst_mismatch"
    _write_json(src_mm / "config.json", cfg)
    _write_json(src_mm / "preprocessor_config.json", {"patch_size": 2})
    mm_specs = _qwen4_tiny_vision_specs(
        text_hidden=5120,
        out_hidden_size=2048,  # Wrong merger width for 5120 trunk!
        depth=1,
        dtype="BF16",
    )
    _write_raw_safetensors(src_mm / "model-00001-of-00001.safetensors", mm_specs)
    _write_json(
        src_mm / "model.safetensors.index.json",
        {"weight_map": {k: "model-00001-of-00001.safetensors" for k in mm_specs}},
    )
    _write_json(dst_mm / "config.json", {k: v for k, v in cfg.items() if k != "vision_config"})
    _write_json(
        dst_mm / "model.safetensors.index.json",
        {"weight_map": {"language_model.model.embed_tokens.weight": "w.safetensors"}},
    )
    with pytest.raises(VisionGraftError, match="merger\\.linear_fc2.*has shape \\[2048"):
        graft_vision_tower(src_mm, dst_mm, verify_load=False)


# ===========================================================================
# 3. S-Mode QSA KV Storage Compression + Zero-Leak + Law 1 Vision Invariant
# ===========================================================================


@pytest.mark.parametrize("model_type", ["qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "qwen4_exp"])
def test_smode_qsa_kv_storage_compression_profiles_and_zero_leak(model_type: str) -> None:
    reset_smode_telemetry()

    p_lossless = build_smode_profile(
        ComputeMode.LOSSLESS,
        model_type=model_type,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    p_std = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type=model_type,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    p_ext = build_smode_profile(
        ComputeMode.SMODE_EXTREME,
        model_type=model_type,
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
        vision_is_fp16_sibling=True,
    )

    # LOSSLESS: 100% unchanged, 0 pipelines, 0 bytes, refuses all S-Mode caches
    assert p_lossless.is_lossless
    assert p_lossless.model_family == MODEL_FAMILY_QSA_SPARSE
    assert p_lossless.kv_mode == KV_MODE_LOSSLESS
    assert p_lossless.kv_layout == KvLayout.TOKEN_MAJOR
    assert p_lossless.qsa_index_mode == QSA_INDEX_MODE_OFF
    assert p_lossless.gdn_state_bits == 0
    assert not p_lossless.prefill_w4a8_enabled
    assert not p_lossless.relaxed_spec_accept_enabled
    assert p_lossless.vision_precision == VISION_PRECISION_BF16_UNTOUCHED
    assert p_lossless.active_levers == ()

    with pytest.raises(SModeDisabledError):
        TieredRotKVCache(p_lossless, num_q_heads=24, num_kv_heads=4, head_dim=256)
    with pytest.raises(SModeDisabledError):
        QsaRot8Mirror(p_lossless, head_dim=256)
    assert smode_pipelines_built() == 0
    assert smode_bytes_allocated() == 0
    assert_smode_zero_leak()

    # SMODE_STANDARD: BOTH QSA rot_int8 index AND rot_int8 compressed KV storage!
    assert p_std.model_family == MODEL_FAMILY_QSA_SPARSE
    assert p_std.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8
    assert p_std.kv_mode == KV_MODE_ROT_INT8
    assert p_std.kv_layout == KvLayout.TIERED_ROT8
    assert p_std.prefill_w4a8_enabled
    assert p_std.gdn_state_bits == 8
    assert p_std.gdn_state_axis == "dv"
    assert not p_std.relaxed_spec_accept_enabled
    assert p_std.vision_precision == VISION_PRECISION_BF16_UNTOUCHED
    assert "kv:rot_int8" in p_std.active_levers
    assert "qsa_index:rot_int8" in p_std.active_levers

    # SMODE_EXTREME: BOTH QSA rot_int8 index AND rot_k5v4 compressed KV storage + T4!
    assert p_ext.model_family == MODEL_FAMILY_QSA_SPARSE
    assert p_ext.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8
    assert p_ext.kv_mode == KV_MODE_ROT_K5V4
    assert p_ext.kv_layout == KvLayout.TIERED_ROT_K5V4
    assert p_ext.prefill_w4a8_enabled
    assert p_ext.gdn_state_bits == 4
    assert p_ext.gdn_state_axis == "dv"
    assert p_ext.relaxed_spec_accept_enabled
    assert p_ext.relaxed_spec_kl_receipt_required
    assert p_ext.vision_precision == VISION_PRECISION_FP16_UNTOUCHED
    assert "kv:rot_k5v4" in p_ext.active_levers
    assert "qsa_index:rot_int8" in p_ext.active_levers

    # Distinct immutable digests across all three modes
    assert len({p_lossless.profile_digest, p_std.profile_digest, p_ext.profile_digest}) == 3

    # Verify TieredRotKVCache and QsaRot8Mirror construct cleanly for QSA S-Mode profiles (pure CPU)
    cache_std = TieredRotKVCache(p_std, num_q_heads=24, num_kv_heads=4, head_dim=256)
    cache_ext = TieredRotKVCache(p_ext, num_q_heads=24, num_kv_heads=4, head_dim=256)
    mirror_std = QsaRot8Mirror(p_std, head_dim=256)
    mirror_ext = QsaRot8Mirror(p_ext, head_dim=256)
    assert cache_std.profile.kv_mode == KV_MODE_ROT_INT8
    assert cache_ext.profile.kv_mode == KV_MODE_ROT_K5V4
    assert mirror_std.head_dim == 256 and mirror_ext.head_dim == 256

    # Verify theoretical compressed storage ratio at 262,144 tokens (256 tail BF16, 261,888 quantized):
    cache_std.quant_len = CONTEXT_262K - 256
    cache_ext.quant_len = CONTEXT_262K - 256
    st_std = cache_std.stats()
    st_ext = cache_ext.stats()
    # D=256 rot_int8: 1024 / 520 = 1.969x; rot_k5v4: 1024 / 352 = 2.909x
    assert 1.93 <= st_std.compression_ratio <= 2.00
    assert 2.88 <= st_ext.compression_ratio <= 2.95

    # Relaxed speculative acceptance receipt stays exact in Standard and measures KL in Extreme
    _, r_std = evaluate_relaxed_speculative_acceptance([0.6, 0.3, 0.1], [0.5, 0.3, 0.2], p_std)
    _, r_ext = evaluate_relaxed_speculative_acceptance([0.6, 0.3, 0.1], [0.5, 0.3, 0.2], p_ext)
    assert not r_std.enabled and r_std.expected_kl_divergence == 0.0
    assert r_ext.enabled and r_ext.relaxed_accept_prob > r_ext.exact_accept_prob

    # ExecutionProfile bridge also enables compressed KV for QSA S-Mode
    exec_27b = ExecutionProfile(
        model_type="qwen4",
        hidden_size=5120,
        num_layers=64,
        num_attention_layers=16,
        num_recurrent_layers=48,
        num_attention_heads=24,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248_320,
        indexer_n_heads=16,
        indexer_head_dim=256,
        compute_mode=ComputeMode.SMODE_STANDARD,
    )
    bridged = build_smode_profile_from_execution_profile(
        exec_27b, chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    assert bridged.kv_mode == KV_MODE_ROT_INT8
    assert bridged.kv_layout == KvLayout.TIERED_ROT8
    assert bridged.qsa_index_mode == QSA_INDEX_MODE_ROT_INT8

    # Law 1: vision tower can NEVER be quantized even in SMODE_EXTREME
    with pytest.raises(ValueError, match="Law 1"):
        SModeProfile(
            compute_mode=ComputeMode.SMODE_EXTREME,
            model_family=MODEL_FAMILY_QSA_SPARSE,
            kv_mode=KV_MODE_ROT_K5V4,
            qsa_index_mode=QSA_INDEX_MODE_ROT_INT8,
            vision_precision="int4_quantized",
        )


# ===========================================================================
# 4. Memory Plan: 32 GB Qwen4-27B 262K Lift + 16..512 GB Matrix at 1M Context
# ===========================================================================


def test_memory_plan_smode_kv_mode_wiring_and_lossless_invariance() -> None:
    p_lossless = build_smode_profile(
        ComputeMode.LOSSLESS, model_type="qwen4", chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    p_qsa_std = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen4", chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    p_qsa_ext = build_smode_profile(
        ComputeMode.SMODE_EXTREME, model_type="qwen4", chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    p_dense_std = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type="qwen3_8", chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )
    p_dense_ext = build_smode_profile(
        ComputeMode.SMODE_EXTREME, model_type="qwen3_8", chip_tier=ChipTier.M5_NAX, is_dual_die=False
    )

    # Profile unwrapping & kv_mode normalization
    assert normalize_compute_mode(p_lossless) == "lossless"
    assert normalize_compute_mode(p_qsa_std) == "smode_std"
    assert normalize_compute_mode(p_qsa_ext) == "smode_extreme"
    assert normalize_kv_mode(p_lossless) == "lossless"
    assert normalize_kv_mode(p_qsa_std) == "rot_int8"
    assert normalize_kv_mode(p_qsa_ext) == "rot_k5v4"
    assert normalize_kv_mode(KvLayout.TIERED_ROT8) == "rot_int8"
    assert normalize_kv_mode(KvLayout.TIERED_ROT_K5V4) == "rot_k5v4"

    # Default LOSSLESS pricing is 100% identical to explicit lossless
    assert kv_byte_factor_for_mode() == 1.0
    assert kv_byte_factor_for_mode("lossless") == 1.0
    assert kv_byte_factor_for_mode(p_lossless) == 1.0
    # Explicit kv_mode keeps compressed factors intact.
    assert kv_byte_factor_for_mode(kv_mode="rot_int8") == KV_MODE_BYTE_FACTOR["rot_int8"] == COMPUTE_MODE_KV_FACTOR["smode_std"]
    assert kv_byte_factor_for_mode(kv_mode="rot_k5v4") == KV_MODE_BYTE_FACTOR["rot_k5v4"] == COMPUTE_MODE_KV_FACTOR["smode_extreme"]
    # Dense full-KV profiles (kv_quant_runtime_enabled=True) get compressed KV pricing.
    assert p_dense_std.kv_quant_runtime_enabled is True
    assert p_dense_ext.kv_quant_runtime_enabled is True
    assert kv_byte_factor_for_mode(p_dense_std) == COMPUTE_MODE_KV_FACTOR["smode_std"]
    assert kv_byte_factor_for_mode(p_dense_ext) == COMPUTE_MODE_KV_FACTOR["smode_extreme"]
    # QSA profiles disable runtime KV quant (kv_quant_runtime_enabled=False), so
    # capacity pricing honestly charges full-width 1.0x KV unless kv_mode is overridden.
    assert p_qsa_std.kv_quant_runtime_enabled is False
    assert p_qsa_ext.kv_quant_runtime_enabled is False
    assert p_qsa_std.effective_runtime_kv_mode == KV_MODE_LOSSLESS
    assert p_qsa_ext.effective_runtime_kv_mode == KV_MODE_LOSSLESS
    assert kv_byte_factor_for_mode(p_qsa_std) == 1.0
    assert kv_byte_factor_for_mode(p_qsa_ext) == 1.0
    assert kv_byte_factor_for_mode(p_qsa_std, kv_mode="rot_int8") == COMPUTE_MODE_KV_FACTOR["smode_std"]

    # Default plan_memory() vs explicit compute_mode="lossless", kv_mode="lossless" bit-identical
    base_plan = plan_memory(
        total_ram_bytes=64 * GIB,
        model_weights_bytes=16 * GIB,
        kv_bytes_per_token=65_536,
        model_max_context=CONTEXT_1M,
    )
    explicit_lossless = plan_memory(
        total_ram_bytes=64 * GIB,
        model_weights_bytes=16 * GIB,
        kv_bytes_per_token=65_536,
        compute_mode="lossless",
        kv_mode="lossless",
        model_max_context=CONTEXT_1M,
    )
    assert base_plan == explicit_lossless
    assert base_plan.kv_mode == "lossless"
    assert base_plan.kv_bytes_per_token_effective == 65_536


def test_32gb_mac_qwen4_27b_smode_dramatic_context_lift_to_262k_plus() -> None:
    """Prove 32 GB Mac full-KV 27B unlocks 262K+ under S-Mode while QSA honestly prices full KV."""
    cfg_27b = _qwen4_27b_dense_config(max_position_embeddings=CONTEXT_1M)
    weights_27b_4bit = 16_000_000_000  # ~16 GB (~14.9 GiB) 4-bit 27B weights
    kv_bpt = dense_kv_bytes_per_token_from_config(cfg_27b)
    assert kv_bpt == 65_536

    # 1. Under default 32 GB envelope (24 GiB usable):
    #    S-Mode Standard (~1.82x) and Extreme (~2.94x) expand context dramatically!
    p_loss_24g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode="lossless",
        model_max_context=CONTEXT_1M,
    )
    p_std_24g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode=ComputeMode.SMODE_STANDARD,
        kv_mode=KV_MODE_ROT_INT8,
        model_max_context=CONTEXT_1M,
    )
    p_ext_24g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode=ComputeMode.SMODE_EXTREME,
        kv_mode=KV_MODE_ROT_K5V4,
        model_max_context=CONTEXT_1M,
    )
    assert p_loss_24g.context_window_fit < CONTEXT_262K
    assert p_std_24g.context_window_fit > p_loss_24g.context_window_fit * 1.7
    assert p_ext_24g.context_window_fit > p_loss_24g.context_window_fit * 2.8
    assert p_std_24g.kv_mode == KV_MODE_ROT_INT8
    assert p_ext_24g.kv_mode == KV_MODE_ROT_K5V4

    # 2. Under standard 32 GB Mac raised wired_limit (28 GiB usable, 4 GiB OS headroom):
    #    Dense full-KV 27B (qwen3_8, kv_quant_runtime_enabled=True) lifts from <262K
    #    to >=262K in BOTH Standard and Extreme, whereas QSA (kv_quant_runtime_enabled=False)
    #    honestly prices full-width KV so small Macs never over-admit!
    p_loss_28g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode="lossless",
        wired_limit_bytes=28 * GIB,
        model_max_context=CONTEXT_1M,
    )
    p_dense_std_28g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode=build_smode_profile(
            ComputeMode.SMODE_STANDARD,
            model_type="qwen3_8",
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        ),
        wired_limit_bytes=28 * GIB,
        model_max_context=CONTEXT_1M,
    )
    p_dense_ext_28g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode=build_smode_profile(
            ComputeMode.SMODE_EXTREME,
            model_type="qwen3_8",
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        ),
        wired_limit_bytes=28 * GIB,
        model_max_context=CONTEXT_1M,
    )
    p_qsa_std_28g = plan_memory(
        total_ram_bytes=32 * GIB,
        model_weights_bytes=weights_27b_4bit,
        kv_bytes_per_token=kv_bpt,
        compute_mode=build_smode_profile(
            ComputeMode.SMODE_STANDARD,
            model_type="qwen4",
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        ),
        wired_limit_bytes=28 * GIB,
        model_max_context=CONTEXT_1M,
    )
    assert p_loss_28g.context_window_fit < CONTEXT_262K
    assert p_dense_std_28g.context_window_fit >= CONTEXT_262K
    assert p_dense_ext_28g.context_window_fit >= CONTEXT_262K * 1.5
    assert p_qsa_std_28g.kv_mode == KV_MODE_LOSSLESS
    assert p_qsa_std_28g.kv_bytes_per_token_effective == kv_bpt
    assert p_qsa_std_28g.context_window_fit == p_loss_28g.context_window_fit

    # 3. Unified physical admission at 262,144 tokens on 32 GB Mac:
    #    - QSA models where runtime disables KV quant MUST charge full-width KV
    #      (e.g. 5.00 GiB on Qwen4-35B-A3B at 262K, NEVER 2.75 GiB!) and full
    #      BF16 QSA aux + MTP-head KV (matching commit 451545888 honest pricing).
    #    - Explicit kv_mode="rot_k5v4" (or dense full-KV models) still applies
    #      compressed KV and compressed QSA aux.
    profile_27b = ModelMemoryProfile(
        model_weights_bytes=weights_27b_4bit,
        config=cfg_27b,
        has_mtp=True,
        fused_qsa_sparse_flash=True,
    )
    adm_loss = plan_unified_admission(
        total_ram_bytes=32 * GIB,
        model_profile=profile_27b,
        context_len=CONTEXT_262K,
        compute_mode="lossless",
        wired_limit_bytes=28 * GIB,
    )
    adm_qsa_std = plan_unified_admission(
        total_ram_bytes=32 * GIB,
        model_profile=profile_27b,
        context_len=CONTEXT_262K,
        compute_mode="smode_std",
        wired_limit_bytes=28 * GIB,
    )
    adm_ext_explicit_kv = plan_unified_admission(
        total_ram_bytes=32 * GIB,
        model_profile=profile_27b,
        context_len=CONTEXT_262K,
        compute_mode="smode_extreme",
        kv_mode=KV_MODE_ROT_K5V4,
        wired_limit_bytes=28 * GIB,
    )
    assert adm_loss.admitted is False
    assert adm_loss.committed_kv_bytes == 16 * GIB
    # QSA default runtime disables KV quant -> honest 16 GiB KV and full BF16 QSA aux.
    assert adm_qsa_std.committed_kv_bytes == 16 * GIB
    assert adm_qsa_std.admitted is False
    assert adm_qsa_std.committed_qsa_aux_bytes == adm_loss.committed_qsa_aux_bytes
    # Live GDN recurrent state stays FP32 unless runtime live compression is active.
    assert adm_qsa_std.committed_gdn_bytes == adm_loss.committed_gdn_bytes
    # Explicit kv_mode override still compresses KV and QSA aux when requested.
    assert adm_ext_explicit_kv.committed_kv_bytes < adm_loss.committed_kv_bytes * 0.36
    assert adm_ext_explicit_kv.committed_qsa_aux_bytes < adm_loss.committed_qsa_aux_bytes
    assert adm_ext_explicit_kv.admitted is True

    # Honest 262K Qwen4-35B-A3B pricing: 10 full layers * 2 * 2 * 256 * 2 B = 20,480 B/tok -> 5.00 GiB!
    # Must NEVER price 2.75 GiB when runtime allocates 5.00 GiB!
    profile_35b_qsa = ModelMemoryProfile(
        model_weights_bytes=int(20.0 * GIB),
        config=_qwen4_35b_a3b_1118_config(),
        has_mtp=True,
        fused_qsa_sparse_flash=True,
    )
    p_35b_smode = build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        chip_tier=ChipTier.M5_NAX,
        is_dual_die=False,
    )
    for cm in ("smode_std", p_35b_smode):
        adm_35b = plan_unified_admission(
            total_ram_bytes=32 * GIB,
            model_profile=profile_35b_qsa,
            context_len=CONTEXT_262K,
            compute_mode=cm,
        )
        assert adm_35b.committed_kv_bytes == 5 * GIB
        assert adm_35b.kv_bytes_per_token_effective == 20_480
        # 20 GiB weights + 5 GiB KV + transients > 24 GiB 32 GB Mac envelope -> MUST refuse!
        assert adm_35b.admitted is False

    # Dense full-KV 27B (no QSA indexer) retains compressed S-Mode KV pricing in plan_unified_admission.
    dense_27b_cfg = dict(cfg_27b)
    dense_27b_cfg["text_config"] = {
        k: v
        for k, v in cfg_27b["text_config"].items()
        if not k.startswith("indexer_")
    }
    dense_27b_cfg["model_type"] = "qwen3_8"
    dense_27b_cfg["text_config"]["model_type"] = "qwen3_8_text"
    dense_profile_27b = ModelMemoryProfile(
        model_weights_bytes=weights_27b_4bit,
        config=dense_27b_cfg,
        has_mtp=True,
    )
    adm_dense_std = plan_unified_admission(
        total_ram_bytes=32 * GIB,
        model_profile=dense_profile_27b,
        context_len=CONTEXT_262K,
        compute_mode="smode_std",
        wired_limit_bytes=28 * GIB,
    )
    adm_dense_ext = plan_unified_admission(
        total_ram_bytes=32 * GIB,
        model_profile=dense_profile_27b,
        context_len=CONTEXT_262K,
        compute_mode="smode_extreme",
        wired_limit_bytes=28 * GIB,
    )
    assert adm_dense_std.committed_kv_bytes < 16 * GIB * 0.60
    assert adm_dense_ext.committed_kv_bytes < 16 * GIB * 0.36
    assert adm_dense_ext.admitted is True


def test_profile_to_dict_merge_preserves_kv_quant_runtime_disabled_and_honest_gdn() -> None:
    """Merging SModeProfile.to_dict() into a config dict must yield the exact same
    full-width KV budget as passing the SModeProfile object directly (never treating
    the serialized profile's kv_mode as an explicit user override when
    kv_quant_runtime_enabled is False), and live GDN state stays 1.0x FP32 by default."""
    cfg_27b = _qwen4_27b_dense_config()
    weights_27b = int(16.0 * GIB)
    kv_bpt_27b = dense_kv_bytes_per_token_from_config(cfg_27b)
    assert kv_bpt_27b == 65_536

    for mode_enum in (ComputeMode.SMODE_STANDARD, ComputeMode.SMODE_EXTREME):
        prof = build_smode_profile(
            mode_enum,
            model_type="qwen4",
            chip_tier=ChipTier.M5_NAX,
            is_dual_die=False,
        )
        assert prof.kv_quant_runtime_enabled is False
        prof_dict = prof.to_dict()
        assert prof_dict["kv_quant_runtime_enabled"] is False
        assert prof_dict["kv_mode"] != KV_MODE_LOSSLESS

        # 1. Passing SModeProfile object directly vs merging profile.to_dict() into config dict
        #    vs passing profile.to_dict() as compute_mode -> all must charge full 16.00 GiB KV!
        adm_obj = plan_unified_admission(
            total_ram_bytes=32 * GIB,
            model_profile={**cfg_27b, "model_weights_bytes": weights_27b},
            context_len=CONTEXT_262K,
            compute_mode=prof,
            wired_limit_bytes=28 * GIB,
        )
        adm_merged = plan_unified_admission(
            total_ram_bytes=32 * GIB,
            model_profile={**cfg_27b, **prof_dict, "model_weights_bytes": weights_27b},
            context_len=CONTEXT_262K,
            wired_limit_bytes=28 * GIB,
        )
        adm_cm_dict = plan_unified_admission(
            total_ram_bytes=32 * GIB,
            model_profile=ModelMemoryProfile(
                model_weights_bytes=weights_27b,
                config=cfg_27b,
                fused_qsa_sparse_flash=True,
            ),
            context_len=CONTEXT_262K,
            compute_mode=prof_dict,
            wired_limit_bytes=28 * GIB,
        )
        assert adm_obj.committed_kv_bytes == 16 * GIB
        assert adm_merged.committed_kv_bytes == adm_obj.committed_kv_bytes == 16 * GIB
        assert adm_cm_dict.committed_kv_bytes == adm_obj.committed_kv_bytes == 16 * GIB
        assert adm_merged.kv_bytes_per_token_effective == adm_obj.kv_bytes_per_token_effective == kv_bpt_27b
        assert adm_merged.committed_qsa_aux_bytes == adm_obj.committed_qsa_aux_bytes
        assert adm_merged.committed_gdn_bytes == adm_obj.committed_gdn_bytes
        assert adm_merged.admitted is False
        assert adm_obj.admitted is False

        # plan_memory with profile.to_dict() matches SModeProfile object identically.
        pm_obj = plan_memory(
            total_ram_bytes=32 * GIB,
            model_weights_bytes=weights_27b,
            kv_bytes_per_token=kv_bpt_27b,
            compute_mode=prof,
            wired_limit_bytes=28 * GIB,
            model_max_context=CONTEXT_1M,
        )
        pm_dict = plan_memory(
            total_ram_bytes=32 * GIB,
            model_weights_bytes=weights_27b,
            kv_bytes_per_token=kv_bpt_27b,
            compute_mode=prof_dict,
            wired_limit_bytes=28 * GIB,
            model_max_context=CONTEXT_1M,
        )
        assert pm_dict.kv_mode == KV_MODE_LOSSLESS
        assert pm_dict.kv_bytes_per_token_effective == pm_obj.kv_bytes_per_token_effective == kv_bpt_27b
        assert pm_dict.context_window_fit == pm_obj.context_window_fit

        # Explicit caller kv_mode override STILL works even when profile.to_dict() is merged.
        adm_override = plan_unified_admission(
            total_ram_bytes=32 * GIB,
            model_profile={**cfg_27b, **prof_dict, "model_weights_bytes": weights_27b},
            context_len=CONTEXT_262K,
            kv_mode=KV_MODE_ROT_K5V4,
            wired_limit_bytes=28 * GIB,
        )
        assert adm_override.committed_kv_bytes < 16 * GIB * 0.36

    # Live GDN state pricing: 1.0x FP32 by default unless live_state_compressed=True.
    gdn_loss = gdn_state_bytes_from_config(cfg_27b, compute_mode="lossless")
    gdn_std_default = gdn_state_bytes_from_config(cfg_27b, compute_mode="smode_std")
    gdn_ext_default = gdn_state_bytes_from_config(cfg_27b, compute_mode="smode_extreme")
    gdn_std_live_comp = gdn_state_bytes_from_config(
        cfg_27b, compute_mode="smode_std", live_state_compressed=True
    )
    assert gdn_loss > 0
    assert gdn_std_default == gdn_loss
    assert gdn_ext_default == gdn_loss
    assert 0 < gdn_std_live_comp < gdn_loss


@pytest.mark.parametrize(
    "name,cfg_fn,weights_bytes",
    [
        ("qwen4_4b", _qwen4_4b_dense_config, int(2.8 * GIB)),
        ("qwen4_27b", lambda: _qwen4_27b_dense_config(max_position_embeddings=CONTEXT_1M), 16_000_000_000),
        ("qwen4_35b_a3b", _qwen4_35b_a3b_1118_config, int(20.0 * GIB)),
    ],
)
def test_memory_plan_six_ram_tiers_lossless_vs_smode_and_1m_no_clamp(
    name: str,
    cfg_fn,
    weights_bytes: int,
) -> None:
    """Validate 16/32/64/128/256/512 GB RAM tiers in Lossless, Standard, Extreme at 1M ctx."""
    cfg = cfg_fn()
    kv_bpt = dense_kv_bytes_per_token_from_config(cfg)
    assert kv_bpt is not None and kv_bpt > 0

    fits_by_mode: dict[str, list[int]] = {"lossless": [], "smode_std": [], "smode_extreme": []}
    for ram_gb in RAM_TIERS_GB:
        plans: dict[str, Any] = {}
        for mode_name in ("lossless", "smode_std", "smode_extreme"):
            aux_pt = qsa_aux_bytes_per_token_from_config(cfg, compute_mode=mode_name)
            fixed_gdn = gdn_state_bytes_from_config(cfg, compute_mode=mode_name)
            plan = plan_memory(
                total_ram_bytes=ram_gb * GIB,
                model_weights_bytes=weights_bytes,
                kv_bytes_per_token=kv_bpt,
                aux_bytes_per_token=aux_pt,
                fixed_cache_bytes=fixed_gdn,
                compute_mode=mode_name,
                model_max_context=CONTEXT_1M,
            )
            assert plan.available is True
            assert plan.compute_mode == mode_name
            plans[mode_name] = plan
            fits_by_mode[mode_name].append(plan.context_window_fit if plan.model_fits else 0)

        # Within every RAM tier: Extreme >= Standard >= Lossless
        assert plans["smode_extreme"].context_window_fit >= plans["smode_std"].context_window_fit
        assert plans["smode_std"].context_window_fit >= plans["lossless"].context_window_fit

    # Monotonic across 16 -> 32 -> 64 -> 128 -> 256 -> 512 GB for every mode
    for mode_name, fits in fits_by_mode.items():
        assert fits == sorted(fits), (name, mode_name, fits)

    # Zero artificial 262K clamp or overflow at 1,048,576 on high-RAM tiers (256/512 GB)!
    assert fits_by_mode["lossless"][-1] == CONTEXT_1M, (name, fits_by_mode["lossless"])
    assert fits_by_mode["smode_std"][-1] == CONTEXT_1M
    assert fits_by_mode["smode_extreme"][-1] == CONTEXT_1M

    # Unified admission + C5 ABI round-trip at full 1,048,576 context on 256 GB Mac!
    profile = ModelMemoryProfile(
        model_weights_bytes=weights_bytes,
        config=cfg,
        kv_layout="tiered_rot8",
        fused_qsa_sparse_flash=True,
    )
    adm_1m = plan_unified_admission(
        total_ram_bytes=256 * GIB,
        model_profile=profile,
        context_len=CONTEXT_1M,
        compute_mode="smode_std",
    )
    assert adm_1m.admitted is True, (name, adm_1m)
    assert adm_1m.context_tokens == CONTEXT_1M
    assert adm_1m.committed_kv_bytes > 0
    c5 = adm_1m.to_storage_admission()
    assert c5.granted_context_tokens == CONTEXT_1M
    assert StorageAdmission.from_abi(c5.to_abi()) == c5

    # Concurrency lanes at 1M context on 256 GB Mac: S-Mode >= Lossless
    lanes_loss = recommended_max_lanes(256, profile, CONTEXT_1M, compute_mode="lossless")
    lanes_ext = recommended_max_lanes(256, profile, CONTEXT_1M, compute_mode="smode_extreme")
    assert lanes_ext >= lanes_loss >= 1


# ===========================================================================
# 5. QSA Index Block Math, Splits, and Metal Grid Bounds at 1,048,576 Context
# ===========================================================================


@pytest.mark.parametrize("compress_ratio", [4, 2, 1])
@pytest.mark.parametrize("num_heads", [4, 16])
@pytest.mark.parametrize("num_queries", [1, 16, 2048])
@pytest.mark.parametrize("is_dual_die", [False, True])
def test_v3_qsa_index_1m_block_math_splits_and_metal_grid_limits(
    compress_ratio: int,
    num_heads: int,
    num_queries: int,
    is_dual_die: bool,
) -> None:
    """Pure math / grid-dim validation at kv_len = 1,048,576 (zero giant GPU buffers)."""
    budget = 2048
    block_topk = budget // compress_ratio
    geo = qsa_v3_dispatch_geometry(
        kv_len=CONTEXT_1M,
        num_queries=num_queries,
        num_heads=num_heads,
        head_dim=256,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
        is_dual_die=is_dual_die,
    )

    expected_blocks = CONTEXT_1M // compress_ratio
    assert geo["pooled_blocks"] == expected_blocks
    assert geo["fits_metal_grid_limits"] is True
    assert geo["max_tg_dim"] <= MAX_METAL_GRID_TGS
    assert 1 <= geo["score_splits"] <= MAX_METAL_GRID_TGS
    assert 1 <= geo["topk_splits"] <= MAX_METAL_GRID_TGS

    # Verify causal complete-block formula at final position (1,048,575) fits int32 cleanly
    final_qpos = CONTEXT_1M - 1
    complete_blocks = (final_qpos + 1) // compress_ratio
    assert complete_blocks == expected_blocks
    assert complete_blocks * compress_ratio == CONTEXT_1M
    assert final_qpos < (1 << 31)

    # Decode S=1, large N >= 131,072 uses dual-die-aware lock-free split-blocks top-k
    if num_queries == 1 and expected_blocks >= 131_072:
        assert geo["topk_splits"] == (64 if is_dual_die else 32)
        assert geo["topk_split_tgs"] == (geo["topk_splits"], 1, 1)


def test_v3_qsa_index_explicit_oversized_split_blocks_clamped_to_metal_limit() -> None:
    # Even if a caller passes split_blocks=100_000 on 1M+ blocks, clamp <= 65535!
    s_score = select_qsa_split_blocks(
        1, 4_000_000, 512, for_topk=False, split_blocks=100_000
    )
    s_topk = select_qsa_split_blocks(
        1, 4_000_000, 16, for_topk=True, split_blocks=100_000
    )
    assert s_score == MAX_METAL_GRID_TGS
    assert s_topk == MAX_METAL_GRID_TGS


@pytest.mark.parametrize(
    "kv_len,compress_ratio",
    [
        (CONTEXT_262K, 4),  # 65,536 pooled blocks (previously > 65535 in 1D!)
        (CONTEXT_1M, 4),    # 262,144 pooled blocks
        (CONTEXT_1M, 2),    # 524,288 pooled blocks
        (CONTEXT_1M, 1),    # 1,048,576 pooled blocks
    ],
)
def test_qsa_index_rot8_2d_mirror_and_score_grids_at_1m_context(
    kv_len: int,
    compress_ratio: int,
) -> None:
    """Verify qsa_index_rot8 never exceeds 65535 TGs/dim at 262K-1M context (zero GPU alloc)."""
    n_blocks = kv_len // compress_ratio
    m_grid, m_tg, stride = qsa_rot8_mirror_grid(n_blocks)
    tgs_x = m_grid[0] // m_tg[0]
    tgs_y = m_grid[1] // m_tg[1]
    tgs_z = m_grid[2] // m_tg[2]

    assert 1 <= tgs_x <= QSA_ROT8_MAX_GRID_TGS
    assert 1 <= tgs_y <= QSA_ROT8_MAX_GRID_TGS
    assert tgs_z == 1
    assert stride == tgs_x
    assert tgs_x <= QSA_ROT8_MIRROR_GRID_X_CAP
    # 2D tiling covers every block in [0, n_blocks) cleanly with minimal tail
    assert tgs_x * tgs_y >= n_blocks
    assert tgs_x * (tgs_y - 1) < n_blocks

    # Spot-check boundary linear indices: first, stride-1, stride, last valid, first OOB
    assert 0 * stride + 0 == 0
    assert 0 * stride + (stride - 1) == stride - 1
    last_y, last_x = divmod(n_blocks - 1, stride)
    assert last_y < tgs_y and last_x < tgs_x
    assert last_y * stride + last_x == n_blocks - 1

    # Score grid for decode (S=1), verify (S=16), and prefill chunk (S=2048)
    for s_len in (1, 16, 2048):
        s_grid, s_tg = qsa_rot8_score_grid(n_blocks, s_len)
        stgs_x = s_grid[0] // s_tg[0]
        stgs_y = s_grid[1] // s_tg[1]
        assert stgs_x == (n_blocks + QSA_ROT8_KEYS_PER_TG - 1) // QSA_ROT8_KEYS_PER_TG
        assert 1 <= stgs_x <= QSA_ROT8_MAX_GRID_TGS
        assert stgs_y == s_len <= QSA_ROT8_MAX_GRID_TGS
