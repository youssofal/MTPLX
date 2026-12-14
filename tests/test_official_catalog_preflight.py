"""Exhaustive offline and opt-in live preflight gates for every official MTPLX model.

Guarantees that no entry in ``OFFICIAL_CATALOG`` can ever fail remote HF
preflight, prompt ``--unsafe-force-unverified``, report ``needs-grafting``, or
silently drop its MTP head on ``mtplx start`` / ``mtplx inspect``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import artifacts
from mtplx.backends import registry
from mtplx.commands import public
from mtplx.constants import (
    EXPECTED_ALL_PREQUANTIZED_MTP_KEYS,
    EXPECTED_MTP_KEYS,
    EXPECTED_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_MTP_KEYS,
)
from mtplx.model_catalog import (
    OFFICIAL_CATALOG,
    PACK_IDENTITIES,
    CatalogModel,
    pack_identity_problem,
)
from mtplx.models.inkling.layout import draft_keys
from mtplx.models.laguna_config import (
    _ATTENTION_HEADS,
    _GATING_TYPES,
    _LAYER_TYPES,
    _MLP_LAYER_TYPES,
    LAGUNA_S_2_1_QUANTIZATION,
    LAGUNA_S_2_1_REQUIRED_FILES,
)
from mtplx.ui import onboarding
from scripts import audit_official_catalog_preflight as preflight_audit
from scripts.audit_official_catalog_preflight import (
    QUALIFICATION_PENDING_OFFICIAL_IDS,
    USER_PROMOTED_LEGACY_OFFICIAL_IDS,
    audit_catalog,
    validate_official_pack_verdict,
)


@dataclass(frozen=True)
class _CatalogFixtureSpec:
    remote_files: tuple[str, ...]
    json_blobs: dict[str, dict[str, Any]]
    mtp_keys_by_file: dict[str, tuple[str, ...]]
    vision_tensors_by_file: dict[str, tuple[artifacts.TensorInfo, ...]] = field(
        default_factory=dict
    )
    resolved_sha: str = "a" * 40


def _qwen3_next_config(*, vision: bool = True, vision_depth: int = 27) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "vocab_size": 248320,
        },
    }
    if vision:
        cfg["vision_config"] = {"hidden_size": 1152, "depth": vision_depth}
    return cfg


def _qwen3_next_moe_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "vision_config": {"hidden_size": 1152, "depth": 27},
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_experts": 256,
            "vocab_size": 248320,
        },
    }


def _flash_next_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "vision_config": {"hidden_size": 1152, "depth": 27},
        "text_config": {
            "model_type": "qwen4_exp_text",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "vocab_size": 248320,
        },
    }


# Exact 58-key prequantized MTP sidecar header from local Qwen4-35B-A3B packs.
_QWEN4_MOE_PREQUANT_MTP_KEYS: tuple[str, ...] = (
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp.gate.biases",
    "mtp.layers.0.mlp.gate.scales",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.biases",
    "mtp.layers.0.mlp.shared_expert.down_proj.scales",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.biases",
    "mtp.layers.0.mlp.shared_expert.gate_proj.scales",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.biases",
    "mtp.layers.0.mlp.shared_expert.up_proj.scales",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.biases",
    "mtp.layers.0.mlp.shared_expert_gate.scales",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
    "mtp.layers.0.mlp.switch_mlp.down_proj.biases",
    "mtp.layers.0.mlp.switch_mlp.down_proj.scales",
    "mtp.layers.0.mlp.switch_mlp.down_proj.weight",
    "mtp.layers.0.mlp.switch_mlp.gate_proj.biases",
    "mtp.layers.0.mlp.switch_mlp.gate_proj.scales",
    "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
    "mtp.layers.0.mlp.switch_mlp.up_proj.biases",
    "mtp.layers.0.mlp.switch_mlp.up_proj.scales",
    "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.biases",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.scales",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.k_proj.biases",
    "mtp.layers.0.self_attn.k_proj.scales",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.o_proj.biases",
    "mtp.layers.0.self_attn.o_proj.scales",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.q_proj.biases",
    "mtp.layers.0.self_attn.q_proj.scales",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.v_proj.biases",
    "mtp.layers.0.self_attn.v_proj.scales",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
)


def _qwen4_moe_config(*, dtype: str = "bfloat16") -> dict[str, Any]:
    """Config copied from local Qwen4-35B-A3B-MTPLX pack config.json."""
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "language_model_only": False,
        "mlx_lm_extra_tensors": {
            "mtp_file": "mtp.safetensors",
            "ngram_file": "ngram-table.safetensors",
        },
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 4304,
            "model_type": "qwen4_moe_vision",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 248044,
            "dtype": dtype,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "initializer_range": 0.02,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
            * 10,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": 10000000,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "ngram_sidecar": True,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "output_router_logits": False,
            "pad_token_id": None,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 248320,
        },
    }


def _bonsai_config() -> dict[str, Any]:
    return {
        "model_type": "prism_hadamard_qwen35",
        "vision_config": {"hidden_size": 1152, "depth": 27},
        "mtplx_mtp_quantization": {"prequantized": True, "policy": "all"},
        "text_config": {
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "vocab_size": 248320,
        },
    }


def _inkling_config() -> dict[str, Any]:
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "vision_config": {"hidden_size": 1152, "num_hidden_layers": 23},
        "mtp_config": {"num_hidden_layers": 2},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
        },
    }


def _laguna_config() -> dict[str, Any]:
    return {
        "architectures": ["LagunaForCausalLM"],
        "model_type": "laguna",
        "hidden_size": 3072,
        "num_hidden_layers": 48,
        "intermediate_size": 12288,
        "num_attention_heads": 48,
        "num_attention_heads_per_layer": list(_ATTENTION_HEADS),
        "attention_bias": False,
        "attention_dropout": 0.0,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 100352,
        "bos_token_id": 2,
        "eos_token_id": [2, 24],
        "pad_token_id": 9,
        "rms_norm_eps": 1e-6,
        "num_experts": 256,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "decoder_sparse_step": 1,
        "norm_topk_prob": True,
        "moe_routed_scaling_factor": 2.5,
        "moe_router_logit_softcapping": 0.0,
        "moe_apply_router_weight_on_input": False,
        "router_aux_loss_coef": 0.0,
        "mlp_only_layers": [0],
        "gating": "per-head",
        "gating_types": list(_GATING_TYPES),
        "sliding_window": 512,
        "layer_types": list(_LAYER_TYPES),
        "mlp_layer_types": list(_MLP_LAYER_TYPES),
        "rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500_000.0,
                "factor": 128.0,
                "original_max_position_embeddings": 8192,
                "beta_slow": 1.0,
                "beta_fast": 32.0,
                "attention_factor": 1.4852030263919618,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 1.0,
            },
        },
        "max_position_embeddings": 1_048_576,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "quantization": LAGUNA_S_2_1_QUANTIZATION,
        "quantization_config": LAGUNA_S_2_1_QUANTIZATION,
    }


def _runtime_contract(
    arch_id: str,
    *,
    status: str = "passed",
    public_model_id: str | None = None,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "mtplx_version": "2.13.3" if arch_id != "qwen3-next-mtp" else "2.12.0",
        "arch_id": arch_id,
        "mtp_depth_max": 3,
        "recommended_profile": "turbo",
        "exactness_baseline": {"status": status},
        "verified_on": {"platform": "apple-silicon"},
    }
    if public_model_id is not None:
        contract["public_model_id"] = public_model_id
    return contract


def _inkling_pack_manifest(pack_id: str) -> dict[str, Any]:
    entry = next(e for e in OFFICIAL_CATALOG if e.id == pack_id)
    identity = PACK_IDENTITIES[pack_id]
    manifest: dict[str, Any] = {
        "display_name": entry.display_name,
        "recipe": identity.recipe,
        "source": identity.source,
    }
    if identity.precision_variant:
        manifest["precision_variant"] = identity.precision_variant
    return manifest


def _inkling_quant_config() -> dict[str, Any]:
    tensors = [
        f"model.llm.layers.{layer}.mlp.experts.{name}"
        for layer in range(24)
        for name in ("w13_weight", "w2_weight")
    ]
    return {"model": {"parameter_groups": [{"compute_dtype": "nvfp4", "tensors": tensors}]}}


def _standard_spec(
    *,
    config: dict[str, Any],
    arch_id: str,
    mtp_file: str = "mtp.safetensors",
    mtp_keys: tuple[str, ...] = tuple(sorted(EXPECTED_MTP_KEYS)),
    exactness_status: str = "passed",
    public_model_id: str | None = None,
    extra_files: tuple[str, ...] = (),
    extra_json_blobs: dict[str, dict[str, Any]] | None = None,
    vision_dtype: str = "BF16",
) -> _CatalogFixtureSpec:
    shard_name = "model-00001-of-00004.safetensors"
    files = tuple(
        sorted(
            {
                "README.md",
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                shard_name,
                "model.safetensors.index.json",
                "mtplx_runtime.json",
                "processor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                mtp_file,
                *extra_files,
            }
        )
    )
    weight_map: dict[str, str] = {
        "model.layers.0.input_layernorm.weight": shard_name
    }
    vision_tensors_by_file: dict[str, tuple[artifacts.TensorInfo, ...]] = {}
    if isinstance(config.get("vision_config"), dict):
        expected_vision_keys, _ = artifacts._expected_vision_tower_keys(config)
        sorted_vkeys = sorted(expected_vision_keys)
        for vkey in sorted_vkeys:
            weight_map[vkey] = shard_name
        vision_tensors_by_file[shard_name] = tuple(
            artifacts.TensorInfo(key=vkey, dtype=vision_dtype, shape=(1,))
            for vkey in sorted_vkeys
        )
    return _CatalogFixtureSpec(
        remote_files=files,
        json_blobs={
            "config.json": config,
            "mtplx_runtime.json": _runtime_contract(
                arch_id,
                status=exactness_status,
                public_model_id=public_model_id,
            ),
            "model.safetensors.index.json": {"weight_map": weight_map},
            **(extra_json_blobs or {}),
        },
        mtp_keys_by_file={mtp_file: mtp_keys},
        vision_tensors_by_file=vision_tensors_by_file,
    )


def _gemma4_pair_spec() -> _CatalogFixtureSpec:
    target_cfg: dict[str, Any] = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "image_token_id": 258880,
        "video_token_id": 258884,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "vision_soft_tokens_per_image": 280,
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 72,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240,
            "standardize": True,
            "use_clipped_linears": False,
        },
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 5376,
            "num_hidden_layers": 60,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
        },
    }
    expected_vkeys, _ = artifacts._expected_vision_tower_keys(target_cfg)
    sorted_vkeys = sorted(expected_vkeys)
    target_weight_map: dict[str, str] = {
        "model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors",
    }
    for vkey in sorted_vkeys:
        target_weight_map[vkey] = "model-00001-of-00002.safetensors"
    return _CatalogFixtureSpec(
        remote_files=(
            "README.md",
            "assistant/config.json",
            "assistant/model.safetensors",
            "assistant/model.safetensors.index.json",
            "assistant/tokenizer.json",
            "assistant/tokenizer_config.json",
            "mtplx_pair.json",
            "target/config.json",
            "target/model-00001-of-00002.safetensors",
            "target/model-00002-of-00002.safetensors",
            "target/model.safetensors.index.json",
            "target/processor_config.json",
            "target/tokenizer.json",
        ),
        json_blobs={
            "mtplx_pair.json": {
                "format_version": 1,
                "layout": {"target": "target", "assistant": "assistant"},
                "variant": "optimized-speed",
            },
            "target/config.json": target_cfg,
            "target/model.safetensors.index.json": {"weight_map": target_weight_map},
            "assistant/config.json": {
                "architectures": ["Gemma4AssistantForCausalLM"],
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 5376,
                "use_ordered_embeddings": False,
                "text_config": {
                    "hidden_size": 1024,
                    "num_hidden_layers": 4,
                    "num_kv_shared_layers": 4,
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                },
            },
            "assistant/model.safetensors.index.json": {
                "weight_map": {
                    "model.layers.0.input_layernorm.weight": "model.safetensors",
                }
            },
        },
        mtp_keys_by_file={},
        vision_tensors_by_file={
            "target/model-00001-of-00002.safetensors": tuple(
                artifacts.TensorInfo(key=vkey, dtype="BF16", shape=(1,))
                for vkey in sorted_vkeys
            )
        },
    )


def _laguna_spec() -> _CatalogFixtureSpec:
    return _CatalogFixtureSpec(
        remote_files=tuple(sorted({"README.md", *LAGUNA_S_2_1_REQUIRED_FILES})),
        json_blobs={
            "config.json": _laguna_config(),
            "model.safetensors.index.json": {
                "weight_map": {
                    "language_model.model.layers.0.input_layernorm.weight": "model-00001-of-00013.safetensors"
                }
            },
        },
        mtp_keys_by_file={},
    )


def _build_all_catalog_fixtures() -> dict[str, _CatalogFixtureSpec]:
    qwen_prequant = tuple(sorted(EXPECTED_PREQUANTIZED_MTP_KEYS))
    qwen_all_prequant = tuple(sorted(EXPECTED_ALL_PREQUANTIZED_MTP_KEYS))
    qwen_moe = tuple(sorted(EXPECTED_QWEN_MOE_MTP_KEYS))
    inkling_mtp = tuple(sorted(draft_keys(2)))
    inkling_extras = ("hf_quant_config.json", "mtplx-pack.json")

    return {
        "qwen35-4b-optimized-speed-v2": _standard_spec(
            config={
                **_qwen3_next_config(vision=True, vision_depth=24),
                "quantization": {"bits": 6, "group_size": 64},
            },
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_prequant,
            public_model_id="Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        ),
        "qwen35-4b-optimized-speed": _standard_spec(
            config=_qwen3_next_config(vision=True, vision_depth=24),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_prequant,
        ),
        "qwen35-4b-optimized-quality": _standard_spec(
            config=_qwen3_next_config(vision=True, vision_depth=24),
            arch_id="qwen3-next-mtp",
        ),
        "mimo-v26-qwen-9b-optimized-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
        ),
        "qwen35-9b-optimized-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
        ),
        "qwen35-9b-optimized-speed-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            vision_dtype="F16",
        ),
        "qwen38-27b-bare-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
        ),
        "qwen38-27b-optimized-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
        ),
        "qwen38-27b-optimized-quality": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
        ),
        "qwen38-27b-bare-speed-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
            vision_dtype="F16",
        ),
        "qwen38-27b-optimized-speed-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
            vision_dtype="F16",
        ),
        "qwen38-27b-optimized-quality-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
            vision_dtype="F16",
        ),
        "qwen4-35b-a3b-bare-speed": _standard_spec(
            config=_qwen4_moe_config(dtype="bfloat16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-bare-speed",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="BF16",
        ),
        "qwen4-35b-a3b-optimized-speed": _standard_spec(
            config=_qwen4_moe_config(dtype="bfloat16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-optimized-speed",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="BF16",
        ),
        "qwen4-35b-a3b-optimized-quality": _standard_spec(
            config=_qwen4_moe_config(dtype="bfloat16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-optimized-quality",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="BF16",
        ),
        "qwen4-35b-a3b-bare-speed-fp16": _standard_spec(
            config=_qwen4_moe_config(dtype="float16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-bare-speed-fp16",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="F16",
        ),
        "qwen4-35b-a3b-optimized-speed-fp16": _standard_spec(
            config=_qwen4_moe_config(dtype="float16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-optimized-speed-fp16",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="F16",
        ),
        "qwen4-35b-a3b-optimized-quality-fp16": _standard_spec(
            config=_qwen4_moe_config(dtype="float16"),
            arch_id="qwen4-next",
            mtp_keys=_QWEN4_MOE_PREQUANT_MTP_KEYS,
            public_model_id="mtplx-qwen4-35b-a3b-optimized-quality-fp16",
            extra_files=("ngram-table.safetensors",),
            vision_dtype="F16",
        ),
        "flash-next-bare-speed": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
            mtp_keys=tuple(sorted(artifacts._EXPECTED_QWEN4_EXP_MTP_BASE_KEYS)),
        ),
        "flash-next-optimized-speed": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
            mtp_keys=tuple(sorted(artifacts._EXPECTED_QWEN4_EXP_MTP_BASE_KEYS)),
        ),
        "flash-next-optimized-quality": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
            mtp_keys=tuple(sorted(artifacts._EXPECTED_QWEN4_EXP_MTP_BASE_KEYS)),
            exactness_status="pending_full_load",
            public_model_id="mtplx-flash-next-optimized-quality",
        ),
        "bonsai-2-27b-optimized-speed": _standard_spec(
            config=_bonsai_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
            public_model_id="mtplx-bonsai-2-27b-optimized-speed",
            vision_dtype="F16",
        ),
        "optimized-speed-v2": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_file="mtp/weights.safetensors",
            mtp_keys=qwen_prequant,
        ),
        "optimized-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
        ),
        "optimized-speed-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            vision_dtype="F16",
        ),
        "qwen36-35b-a3b-optimized-speed": _standard_spec(
            config=_qwen3_next_moe_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_moe,
        ),
        "qwen36-35b-a3b-optimized-speed-fp16": _standard_spec(
            config=_qwen3_next_moe_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_moe,
            vision_dtype="F16",
        ),
        "qwen36-35b-a3b-optimized-balance": _standard_spec(
            config=_qwen3_next_moe_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_moe,
        ),
        "qwen36-35b-a3b-optimized-balance-fp16": _standard_spec(
            config=_qwen3_next_moe_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_moe,
            vision_dtype="F16",
        ),
        "gemma4-optimized-speed": _gemma4_pair_spec(),
        "optimized-quality": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_file="mtp/weights.safetensors",
            mtp_keys=qwen_all_prequant,
            exactness_status="candidate-promoted-by-user-decision",
        ),
        "optimized-quality-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_file="mtp/weights.safetensors",
            mtp_keys=qwen_all_prequant,
            exactness_status="candidate-promoted-by-user-decision",
            vision_dtype="F16",
        ),
        "laguna-s21-oq4e": _laguna_spec(),
        "inkling2-mini-bare-speed": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-bare-speed"),
            },
        ),
        "inkling2-mini-optimized-speed": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-optimized-speed"),
            },
        ),
        "inkling2-mini-optimized-quality": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-optimized-quality"),
            },
        ),
        "inkling2-mini-bare-speed-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-bare-speed-fp16"),
            },
            vision_dtype="F16",
        ),
        "inkling2-mini-optimized-speed-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-optimized-speed-fp16"),
            },
            vision_dtype="F16",
        ),
        "inkling2-mini-optimized-quality-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
            extra_json_blobs={
                "hf_quant_config.json": _inkling_quant_config(),
                "mtplx-pack.json": _inkling_pack_manifest("inkling2-mini-optimized-quality-fp16"),
            },
            vision_dtype="F16",
        ),
    }


ALL_CATALOG_FIXTURES = _build_all_catalog_fixtures()


def _install_hf_catalog_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    by_repo = {
        entry.hf_model_id: ALL_CATALOG_FIXTURES[entry.id]
        for entry in OFFICIAL_CATALOG
    }

    def fake_resolve_repo_sha(repo_id: str, **_kw: Any) -> tuple[str | None, str | None]:
        spec = by_repo[repo_id]
        return spec.resolved_sha, None

    def fake_list_repo_files(repo_id: str, **_kw: Any) -> tuple[set[str], str | None]:
        spec = by_repo[repo_id]
        return set(spec.remote_files), None

    def fake_download_json(
        repo_id: str, filename: str, **_kw: Any
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:
        spec = by_repo[repo_id]
        blob = spec.json_blobs.get(filename)
        if blob is None:
            return None, None, "404 Not Found"
        return blob, f"/hf-cache/{repo_id}/{filename}", None

    def fake_remote_safetensors_keys(
        repo_id: str, filename: str, **_kw: Any
    ) -> tuple[tuple[str, ...], str | None]:
        spec = by_repo[repo_id]
        return spec.mtp_keys_by_file.get(filename, ()), None

    def fake_remote_safetensors_tensor_infos(
        repo_id: str, filename: str, **_kw: Any
    ) -> tuple[tuple[artifacts.TensorInfo, ...], str | None]:
        spec = by_repo[repo_id]
        return spec.vision_tensors_by_file.get(filename, ()), None

    def fake_hf_model_weight_keys(
        repo_id: str, files: set[str], **_kw: Any
    ) -> tuple[tuple[str, ...], str | None]:
        spec = by_repo[repo_id]
        index = spec.json_blobs.get("model.safetensors.index.json") or {}
        weight_map = index.get("weight_map") or {}
        return tuple(sorted(weight_map.keys())), None

    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", fake_resolve_repo_sha)
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_list_repo_files)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_download_json)
    monkeypatch.setattr(artifacts, "_remote_safetensors_keys", fake_remote_safetensors_keys)
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        fake_remote_safetensors_tensor_infos,
    )
    monkeypatch.setattr(artifacts, "_hf_model_weight_keys", fake_hf_model_weight_keys)


def test_official_catalog_fixture_coverage_is_complete() -> None:
    """Every entry in OFFICIAL_CATALOG must have a preflight fixture here."""

    catalog_ids = {entry.id for entry in OFFICIAL_CATALOG}
    assert set(ALL_CATALOG_FIXTURES.keys()) == catalog_ids
    assert QUALIFICATION_PENDING_OFFICIAL_IDS.issubset(catalog_ids)
    assert USER_PROMOTED_LEGACY_OFFICIAL_IDS.issubset(catalog_ids)
    for pack_id, expected_identity in PACK_IDENTITIES.items():
        blobs = ALL_CATALOG_FIXTURES[pack_id].json_blobs
        stamp = blobs.get("mtplx-pack.json")
        assert isinstance(stamp, dict) and stamp.get("recipe") == expected_identity.recipe, pack_id
        assert stamp.get("source") == expected_identity.source, pack_id
        assert (stamp.get("precision_variant") or None) == expected_identity.precision_variant, pack_id
        assert "hf_quant_config.json" in blobs, pack_id


@pytest.mark.parametrize(
    "entry",
    OFFICIAL_CATALOG,
    ids=[entry.id for entry in OFFICIAL_CATALOG],
)
def test_every_official_catalog_pack_passes_hf_preflight_and_start_gate(
    entry: CatalogModel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_hf_catalog_mocks(monkeypatch)

    inspection = artifacts.inspect_model(entry.hf_model_id).to_dict()
    violations = validate_official_pack_verdict(entry, inspection)
    assert violations == [], (entry.id, entry.hf_model_id, violations, inspection)

    # Also prove `mtplx start --model <repo> --download` reaches pull_model
    # instead of aborting on the pre-download gate.
    import mtplx.hf_loader as hf_loader

    pulled: list[str] = []
    local_dir = tmp_path / entry.hf_model_id.replace("/", "--")

    def fake_resolve(model: str, **_kw: Any) -> tuple[str | None, dict[str, Any] | None]:
        if pulled:
            return str(local_dir), None
        return None, {"error": "model is not available locally"}

    def fake_pull(repo_id: str, **_kw: Any) -> dict[str, Any]:
        pulled.append(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        return {"repo_id": repo_id}

    monkeypatch.setattr(public, "_resolve_runtime_model_path", fake_resolve)
    monkeypatch.setattr(hf_loader, "pull_model", fake_pull)

    runtime_model, resolution = public._quickstart_resolve_model(
        entry.hf_model_id,
        cache_dir=str(tmp_path),
        download=True,
    )
    assert pulled == [entry.hf_model_id], (entry.id, resolution)
    assert runtime_model == str(local_dir)
    assert "gate_inspection" not in resolution


@pytest.mark.parametrize(
    "entry",
    OFFICIAL_CATALOG,
    ids=[entry.id for entry in OFFICIAL_CATALOG],
)
def test_every_official_catalog_id_and_served_public_id_resolves_to_hf_repo(
    entry: CatalogModel,
) -> None:
    from mtplx.default_models import public_model_id_for_ref

    assert artifacts._hf_repo_id_from_ref(entry.id) == entry.hf_model_id
    assert (
        artifacts._hf_repo_id_from_ref(public_model_id_for_ref(entry.hf_model_id))
        == entry.hf_model_id
    )
    for alias in entry.aliases:
        assert artifacts._hf_repo_id_from_ref(alias) == entry.hf_model_id
    runtime_blob = (
        ALL_CATALOG_FIXTURES[entry.id].json_blobs.get("mtplx_runtime.json") or {}
    )
    runtime_public_id = runtime_blob.get("public_model_id")
    if isinstance(runtime_public_id, str) and runtime_public_id:
        assert artifacts._hf_repo_id_from_ref(runtime_public_id) == entry.hf_model_id


def _write_minimal_safetensors(
    target: Path,
    tensors: tuple[artifacts.TensorInfo, ...],
) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for info in tensors:
        header[info.key] = {
            "dtype": info.dtype,
            "shape": list(info.shape),
            "data_offsets": [offset, offset + 2],
        }
        offset += 2
    header_bytes = json.dumps(header).encode("utf-8")
    target.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + (b"\x00" * offset))


def _materialize_local_pack(
    directory: Path,
    spec: _CatalogFixtureSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for rel in spec.remote_files:
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in spec.json_blobs:
            target.write_text(json.dumps(spec.json_blobs[rel]), encoding="utf-8")
        elif rel.endswith(".json"):
            target.write_text("{}", encoding="utf-8")
        elif rel.endswith(".safetensors"):
            if rel in spec.vision_tensors_by_file:
                _write_minimal_safetensors(target, spec.vision_tensors_by_file[rel])
            else:
                target.write_bytes(b"placeholder")
        else:
            target.write_text("", encoding="utf-8")

    if spec.mtp_keys_by_file:
        mtp_rel, mtp_keys = next(iter(spec.mtp_keys_by_file.items()))
        cfg = spec.json_blobs.get("config.json") or {}
        _, expected_count, sidecar_fmt = artifacts._mtp_expected_key_set(
            cfg, keys=mtp_keys
        )

        def fake_inspect_mtp(model_dir: Path | str, config=None):
            if Path(model_dir) != directory:
                return artifacts.MTPInspection(mtp_file=str(Path(model_dir) / mtp_rel), exists=False)
            tensors = tuple(
                artifacts.TensorInfo(key=k, dtype="BF16", shape=(1,)) for k in mtp_keys
            )
            return artifacts.MTPInspection(
                mtp_file=str(directory / mtp_rel),
                exists=True,
                tensor_count=len(tensors),
                sidecar_format=sidecar_fmt,
                expected_tensor_count=expected_count,
                metadata_only=True,
                tensors=tensors,
            )

        monkeypatch.setattr(artifacts, "inspect_mtp_tensors", fake_inspect_mtp)


@pytest.mark.parametrize(
    "pack_id",
    [
        "qwen35-4b-optimized-speed-v2",
        "qwen38-27b-optimized-speed",
        "qwen4-35b-a3b-optimized-speed",
        "qwen4-35b-a3b-optimized-speed-fp16",
        "optimized-speed-v2",
        "qwen36-35b-a3b-optimized-speed",
        "flash-next-optimized-speed",
        "flash-next-optimized-quality",
        "bonsai-2-27b-optimized-speed",
        "inkling2-mini-bare-speed",
        "gemma4-optimized-speed",
    ],
)
def test_representative_local_official_packs_pass_serve_gate_and_picker(
    pack_id: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = next(item for item in OFFICIAL_CATALOG if item.id == pack_id)
    pack_dir = tmp_path / Path(entry.hf_model_id).name
    _materialize_local_pack(pack_dir, ALL_CATALOG_FIXTURES[pack_id], monkeypatch)
    assert pack_identity_problem(pack_dir, entry) is None, pack_id

    inspection, gate_exit = public._model_gate(str(pack_dir))
    assert gate_exit is None, (pack_id, inspection)
    compat = inspection.get("compatibility") or {}
    assert compat.get("can_run") is True
    assert compat.get("unsafe_force_required") is not True

    # Folder picker scan applies cleanly to single-folder official packs.
    if pack_id != "gemma4-optimized-speed":
        scanned = onboarding._classify_scanned_model(pack_dir)
        assert scanned.tier in {"verified", "qualification-pending"}, (pack_id, scanned)


def test_hf_subdir_mtp_weights_file_is_detected_on_v2_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue regression guard: HF repos storing sidecar at mtp/weights.safetensors."""

    _install_hf_catalog_mocks(monkeypatch)
    entry = next(item for item in OFFICIAL_CATALOG if item.id == "optimized-speed-v2")
    insp = artifacts.inspect_model(entry.hf_model_id)
    assert insp.mtp is not None
    assert insp.mtp.mtp_file == "mtp/weights.safetensors"
    assert insp.mtp.exists is True
    assert insp.mtp.passes_tensor_gate is True
    assert insp.compatibility["tier"] == "verified"
    assert insp.compatibility["mtp_supported"] == "yes"
    assert insp.compatibility["runtime_compatibility"] == "native"


def _parse_runtime_intree_loader_keys() -> set[str]:
    """Read `_INTREE_MODEL_CLASS_LOADERS` keys via AST so this test stays MLX-free."""
    import ast

    runtime_path = Path(__file__).resolve().parents[1] / "mtplx" / "runtime.py"
    tree = ast.parse(runtime_path.read_text(encoding="utf-8"), filename=str(runtime_path))
    for node in tree.body:
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_INTREE_MODEL_CLASS_LOADERS":
                value = node.value
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_INTREE_MODEL_CLASS_LOADERS":
                    value = node.value
        if isinstance(value, ast.Dict):
            keys: set[str] = set()
            for key in value.keys:
                assert isinstance(key, ast.Constant) and isinstance(key.value, str)
                keys.add(key.value)
            return keys
    raise AssertionError("_INTREE_MODEL_CLASS_LOADERS not found in mtplx/runtime.py")


def test_intree_model_types_match_runtime_class_loaders_exactly() -> None:
    """registry._INTREE_CLASS_LOADER_MODEL_TYPES must stay in exact lockstep with runtime.py."""

    runtime_keys = _parse_runtime_intree_loader_keys()
    assert registry._INTREE_CLASS_LOADER_MODEL_TYPES == frozenset(runtime_keys)
    assert "prism_hadamard_qwen35" in registry._INTREE_CLASS_LOADER_MODEL_TYPES
    assert "qwen4_exp_text" in registry._INTREE_CLASS_LOADER_MODEL_TYPES

    for supported in sorted(registry._INTREE_MODEL_TYPES):
        insp = SimpleNamespace(model_type=supported, architecture="")
        path = registry._native_construction_path(insp)
        assert path is not None and supported in path, (supported, path)

    # Pinned Laguna geometry is natively constructable; arbitrary unpinned laguna is not.
    laguna_ok = SimpleNamespace(
        model_type="laguna", architecture="LagunaForCausalLM", laguna_s_2_1_mlx_4bit_match=True
    )
    assert registry._native_construction_path(laguna_ok) == "in-tree MTPLX model 'laguna'"
    laguna_unpinned = SimpleNamespace(
        model_type="laguna", architecture="LagunaForCausalLM", laguna_s_2_1_mlx_4bit_match=False
    )
    assert registry._native_construction_path(laguna_unpinned) is None

    # False suffix derivations must NEVER be admitted as constructable.
    for bogus in ("deepseek_v4_text", "qwen4_exp_text_text", "inkling2_loop_text_text"):
        insp = SimpleNamespace(model_type=bogus, architecture="")
        assert registry._native_construction_path(insp) is None, bogus


def test_remote_qwen_pack_with_zero_trunk_shards_fails_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance test: a Qwen pack with 0 trunk shards must NEVER pass preflight."""

    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen35-4b-optimized-speed")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    broken_files = tuple(
        name for name in base_spec.remote_files if name != "model-00001-of-00004.safetensors"
    )
    broken_spec = _CatalogFixtureSpec(
        remote_files=broken_files,
        json_blobs=base_spec.json_blobs,
        mtp_keys_by_file=base_spec.mtp_keys_by_file,
    )
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(broken_spec.remote_files), None))

    insp = artifacts.inspect_model(entry.hf_model_id)
    assert insp.model_files == ()
    assert "model-00001-of-00004.safetensors" in insp.missing_index_shards
    assert insp.compatibility["tier"] != "verified"
    violations = validate_official_pack_verdict(entry, insp.to_dict())
    assert violations, "0-trunk-shard Qwen pack unexpectedly passed preflight"


def test_remote_flash_next_pack_missing_mtp_sidecar_fails_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance test: Flash-Next without mtp.safetensors must NEVER pass as verified MTP."""

    entry = next(e for e in OFFICIAL_CATALOG if e.id == "flash-next-bare-speed")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    no_mtp_files = tuple(name for name in base_spec.remote_files if name != "mtp.safetensors")
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(no_mtp_files), None))

    insp = artifacts.inspect_model(entry.hf_model_id)
    assert insp.mtp is not None and insp.mtp.exists is False
    assert insp.compatibility["tier"] != "verified"
    assert insp.compatibility["mtp_supported"] != "yes"
    violations = validate_official_pack_verdict(entry, insp.to_dict())
    assert violations, "Flash-Next pack missing MTP sidecar unexpectedly passed preflight"


def test_remote_multimodal_mtp_pack_inspects_vision_and_catches_stripped_tower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Law 1: remote inspection must inspect trunk/vision keys even when mtp.safetensors exists."""

    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed")
    _install_hf_catalog_mocks(monkeypatch)

    healthy = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert healthy["vision"]["declared"] is True
    assert healthy["vision"]["capable"] is True
    assert healthy["vision"]["tower_tensors"] >= 1
    assert validate_official_pack_verdict(entry, healthy) == []

    # Strip vision tower keys from model.safetensors.index.json while keeping vision_config.
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    stripped_blobs = {
        **base_spec.json_blobs,
        "model.safetensors.index.json": {
            "weight_map": {
                "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors"
            }
        },
    }

    def fake_download_json(_repo: str, filename: str, **_kw: Any):
        blob = stripped_blobs.get(filename)
        if blob is None:
            return None, None, "404 Not Found"
        return blob, f"/hf-cache/{filename}", None

    monkeypatch.setattr(artifacts, "_hf_download_json", fake_download_json)
    stripped = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert stripped["vision"]["declared"] is True
    assert stripped["vision"]["capable"] is False
    violations = validate_official_pack_verdict(entry, stripped)
    assert any("Law 1 vision" in v for v in violations), violations


def test_remote_mtp_header_error_is_preserved_and_dot_slash_files_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    _install_hf_catalog_mocks(monkeypatch)

    # ./ prefixes on remote files must still normalize cleanly.
    prefixed_files = {f"./{name}" for name in base_spec.remote_files}
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (prefixed_files, None))
    insp_ok = artifacts.inspect_model(entry.hf_model_id)
    assert insp_ok.mtp is not None and insp_ok.mtp.exists is True
    assert insp_ok.mtp.passes_tensor_gate is True
    assert validate_official_pack_verdict(entry, insp_ok.to_dict()) == []

    # A header-read failure must NEVER be swallowed into metadata_only=True.
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_keys",
        lambda _r, _f, **_kw: ((), "HTTP 500 Internal Server Error"),
    )
    insp_err = artifacts.inspect_model(entry.hf_model_id)
    assert insp_err.mtp is not None
    assert insp_err.mtp.metadata_only is False
    assert insp_err.mtp.error == "HTTP 500 Internal Server Error"
    assert insp_err.mtp.passes_tensor_gate is False
    violations = validate_official_pack_verdict(entry, insp_err.to_dict())
    assert violations


def test_remote_hf_inspection_never_reads_matching_local_cwd_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed")
    _install_hf_catalog_mocks(monkeypatch)

    # Create a poisoned local directory matching repo_id under CWD.
    poison = tmp_path / entry.hf_model_id
    poison.mkdir(parents=True)
    (poison / "config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoModel": "evil.BadModel"},
                "quantization": {"bits": 1, "group_size": 32},
            }
        ),
        encoding="utf-8",
    )
    (poison / "mtplx_runtime.json").write_text("not-valid-json", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # Direct remote HF inspection must ignore CWD files completely.
    insp = artifacts._inspect_hf_model(entry.hf_model_id)
    assert insp.source == "hf"
    assert insp.compatibility["tier"] == "verified"
    assert insp.compatibility["can_run"] is True
    assert validate_official_pack_verdict(entry, insp.to_dict()) == []


def test_qualification_pending_and_legacy_allow_upgrade_to_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_hf_catalog_mocks(monkeypatch)
    for pack_id in ("flash-next-optimized-quality", "optimized-quality", "optimized-quality-fp16"):
        entry = next(e for e in OFFICIAL_CATALOG if e.id == pack_id)
        base_spec = ALL_CATALOG_FIXTURES[pack_id]
        upgraded_contract = {**base_spec.json_blobs["mtplx_runtime.json"], "exactness_baseline": {"status": "passed"}}
        upgraded_blobs = {**base_spec.json_blobs, "mtplx_runtime.json": upgraded_contract}

        def fake_download_json(_repo: str, filename: str, _blobs=upgraded_blobs, **_kw: Any):
            blob = _blobs.get(filename)
            if blob is None:
                return None, None, "404 Not Found"
            return blob, f"/hf-cache/{filename}", None

        monkeypatch.setattr(artifacts, "_hf_download_json", fake_download_json)
        insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
        assert insp["compatibility"]["tier"] == "verified"
        assert validate_official_pack_verdict(entry, insp) == [], (pack_id, insp)


def test_not_yet_published_only_tolerates_confirmed_404_not_arbitrary_errors() -> None:
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "flash-next-optimized-quality")

    class _Fake404(Exception):
        def __init__(self) -> None:
            super().__init__("404 Client Error: Repository Not Found")
            self.response = SimpleNamespace(status_code=404)

    rows_404, failures_404 = audit_catalog(
        entries=[entry],
        not_yet_published={entry.hf_model_id},
        inspect_fn=lambda _ref: (_ for _ in ()).throw(_Fake404()),
    )
    assert failures_404 == 0
    assert rows_404[0][1]["compatibility"]["tier"] == "not-yet-published"

    class _Fake500(Exception):
        def __init__(self) -> None:
            super().__init__("500 Server Error")
            self.response = SimpleNamespace(status_code=500)

    for exc in (_Fake500(), TimeoutError("hub timed out"), TypeError("bug")):
        rows_err, failures_err = audit_catalog(
            entries=[entry],
            not_yet_published={entry.hf_model_id},
            inspect_fn=lambda _ref, _exc=exc: (_ for _ in ()).throw(_exc),
        )
        assert failures_err == 1, type(exc).__name__
        assert rows_err[0][2], rows_err[0]


    # Also prove file-level 404 (config.json missing in an existing repo with README.md)
    # is NOT misclassified as not-yet-published!
    class _FakeEntry404(Exception):
        def __init__(self) -> None:
            super().__init__("404 Client Error: Entry Not Found for url: .../config.json")
            self.response = SimpleNamespace(status_code=404)

    _FakeEntry404.__name__ = "EntryNotFoundError"
    for file_exc in (
        _FakeEntry404(),
        artifacts.HFMissingArtifactFileError(
            "Could not inspect HF model Youssofal/Example: missing config.json in existing repository"
        ),
    ):
        rows_file, failures_file = audit_catalog(
            entries=[entry],
            not_yet_published={entry.hf_model_id},
            inspect_fn=lambda _ref, _exc=file_exc: (_ for _ in ()).throw(_exc),
        )
        assert failures_file == 1, type(file_exc).__name__
        assert rows_file[0][2], rows_file[0]


def test_stripped_vision_pack_without_vision_config_fails_catalog_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Law 1: stripping vision_config from a required vision pack MUST fail the catalog gate."""
    for pack_id in ("qwen38-27b-optimized-speed", "inkling2-mini-bare-speed", "bonsai-2-27b-optimized-speed"):
        entry = next(e for e in OFFICIAL_CATALOG if e.id == pack_id)
        assert entry.vision_required is True
        base_spec = ALL_CATALOG_FIXTURES[pack_id]
        stripped_cfg = {k: v for k, v in base_spec.json_blobs["config.json"].items() if k != "vision_config"}
        stripped_blobs = {
            **base_spec.json_blobs,
            "config.json": stripped_cfg,
            "model.safetensors.index.json": {
                "weight_map": {
                    "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors"
                }
            },
        }
        _install_hf_catalog_mocks(monkeypatch)
        monkeypatch.setattr(
            artifacts,
            "_hf_download_json",
            lambda _r, fn, _b=stripped_blobs, **_kw: (_b[fn], f"/hf-cache/{fn}", None)
            if fn in _b
            else (None, None, "404 Not Found"),
        )
        insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
        assert insp["vision"]["declared"] is False
        violations = validate_official_pack_verdict(entry, insp)
        assert any("Law 1 vision" in v for v in violations), (pack_id, violations)


def test_one_tensor_stub_and_wrong_dtype_vision_shard_fail_catalog_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Law 1: 1-tensor vision stub or wrong vision shard dtype MUST fail preflight."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "optimized-speed-fp16")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    _install_hf_catalog_mocks(monkeypatch)

    # 1) 1-tensor stub in index + shard header fails.
    stub_blobs = {
        **base_spec.json_blobs,
        "model.safetensors.index.json": {
            "weight_map": {
                "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors",
                "model.visual.patch_embed.proj.weight": "model-00001-of-00004.safetensors",
            }
        },
    }
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, **_kw: (stub_blobs[fn], f"/hf-cache/{fn}", None)
        if fn in stub_blobs
        else (None, None, "404 Not Found"),
    )
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        lambda _r, _f, **_kw: (
            (artifacts.TensorInfo("model.visual.patch_embed.proj.weight", "F16", (1,)),),
            None,
        ),
    )
    stub_insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert stub_insp["vision"]["capable"] is False
    stub_violations = validate_official_pack_verdict(entry, stub_insp)
    assert any("Law 1 vision" in v for v in stub_violations), stub_violations

    # 2) Full 333-tensor vision tower with WRONG dtype (BF16 in an F16-only sibling, or quantized U32) fails.
    _install_hf_catalog_mocks(monkeypatch)
    full_vkeys = sorted(artifacts._expected_vision_tower_keys(base_spec.json_blobs["config.json"])[0])
    for bad_dtype in ("BF16", "U32"):
        monkeypatch.setattr(
            artifacts,
            "_remote_safetensors_tensor_infos",
            lambda _r, _f, _dt=bad_dtype, **_kw: (
                tuple(artifacts.TensorInfo(k, _dt, (1,)) for k in full_vkeys),
                None,
            ),
        )
        bad_insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
        bad_violations = validate_official_pack_verdict(entry, bad_insp)
        assert any("dtype" in v.lower() for v in bad_violations), (bad_dtype, bad_violations)


def test_remote_inspection_pins_single_immutable_commit_sha_across_all_fetches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every Hub metadata and safetensors header fetch must be pinned to one resolved commit SHA."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed")
    spec = ALL_CATALOG_FIXTURES[entry.id]
    pinned_sha = "1234567890abcdef1234567890abcdef12345678"
    seen_revisions: list[tuple[str, str | None]] = []

    def fake_resolve(repo_id: str, *, revision: str | None = None):
        seen_revisions.append(("resolve", revision))
        return pinned_sha, None

    def fake_list(repo_id: str, *, revision: str | None = None):
        seen_revisions.append(("list", revision))
        return set(spec.remote_files), None

    def fake_json(repo_id: str, filename: str, *, revision: str | None = None):
        seen_revisions.append((f"json:{filename}", revision))
        blob = spec.json_blobs.get(filename)
        if blob is None:
            return None, None, "404 Not Found"
        return blob, f"/hf-cache/{filename}", None

    def fake_mtp_keys(repo_id: str, filename: str, *, revision: str | None = None):
        seen_revisions.append((f"mtp:{filename}", revision))
        return spec.mtp_keys_by_file.get(filename, ()), None

    def fake_vision_infos(repo_id: str, filename: str, *, revision: str | None = None):
        seen_revisions.append((f"vision:{filename}", revision))
        return spec.vision_tensors_by_file.get(filename, ()), None

    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", fake_resolve)
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_list)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)
    monkeypatch.setattr(artifacts, "_remote_safetensors_keys", fake_mtp_keys)
    monkeypatch.setattr(artifacts, "_remote_safetensors_tensor_infos", fake_vision_infos)

    insp = artifacts.inspect_model(entry.hf_model_id)
    assert insp.resolved_revision == pinned_sha
    assert seen_revisions[0] == ("resolve", None)
    post_resolve = seen_revisions[1:]
    assert post_resolve, "expected Hub metadata calls after SHA resolution"
    assert all(rev == pinned_sha for _op, rev in post_resolve), seen_revisions
    assert any(op.startswith("vision:") for op, _ in post_resolve), seen_revisions
    assert any(op.startswith("mtp:") for op, _ in post_resolve), seen_revisions


def test_incomplete_gemma4_pair_halves_fail_preflight_and_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assistant-pair audit must verify config, tokenizer, and complete indexed shards for BOTH halves."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "gemma4-optimized-speed")
    base = ALL_CATALOG_FIXTURES[entry.id]

    cases = [
        ("missing assistant/config.json", [f for f in base.remote_files if f != "assistant/config.json"]),
        (
            "missing assistant tokenizer",
            [f for f in base.remote_files if not f.startswith("assistant/tokenizer")],
        ),
        (
            "missing target indexed shard",
            [f for f in base.remote_files if f != "target/model-00002-of-00002.safetensors"],
        ),
        (
            "missing assistant indexed shard",
            [f for f in base.remote_files if f != "assistant/model.safetensors"],
        ),
    ]
    for label, broken_files in cases:
        _install_hf_catalog_mocks(monkeypatch)
        monkeypatch.setattr(
            artifacts,
            "_hf_list_repo_files",
            lambda _r, _bf=broken_files, **_kw: (set(_bf), None),
        )
        insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
        assert insp["gemma4_pair"]["complete"] is False, label
        assert insp["compatibility"]["can_run"] is False, label
        violations = validate_official_pack_verdict(entry, insp)
        assert violations, f"{label} unexpectedly passed preflight"


def test_existing_repo_missing_config_json_raises_missing_file_not_repo_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A published repo containing README.md without config.json must fail even with --not-yet-published."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "flash-next-optimized-quality")
    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", lambda _r, **_kw: ("b" * 40, None))
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: ({"README.md"}, None))
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, _f, **_kw: (None, None, "404 Client Error: Entry Not Found"),
    )

    with pytest.raises(artifacts.HFMissingArtifactFileError):
        artifacts.inspect_model(entry.hf_model_id)

    rows, failures = audit_catalog(
        entries=[entry],
        not_yet_published={entry.hf_model_id},
        inspect_fn=artifacts.inspect_model,
    )
    assert failures == 1
    assert rows[0][2], rows[0]


def test_laguna_with_remote_auto_map_passes_via_native_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "laguna-s21-oq4e")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]
    cfg_with_auto_map = {
        **base_spec.json_blobs["config.json"],
        "auto_map": {"AutoModelForCausalLM": "modeling_laguna.LagunaForCausalLM"},
    }
    blobs = {**base_spec.json_blobs, "config.json": cfg_with_auto_map}
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, **_kw: (blobs[fn], f"/hf-cache/{fn}", None) if fn in blobs else (None, None, "404"),
    )
    insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert validate_official_pack_verdict(entry, insp) == [], insp


def test_law1_vision_enforced_strictly_by_default_with_no_debt_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Law 1 vision invariants fail closed by default for EVERY catalog pack, including all 8 historical debt packs and Gemma."""
    assert not hasattr(preflight_audit, "KNOWN_LIVE_HF_VISION_DEBT")
    assert not hasattr(preflight_audit, "partition_known_live_law1_debt")

    by_id = {e.id: e for e in OFFICIAL_CATALOG}
    for entry in OFFICIAL_CATALOG:
        if entry.vision_required:
            assert isinstance(entry.expected_vision_tensors, int) and entry.expected_vision_tensors > 0, entry.id
            assert entry.expected_vision_dtypes, entry.id

    expected_eight = {
        "qwen35-4b-optimized-speed": (297, frozenset({"BF16"})),
        "qwen35-4b-optimized-quality": (297, frozenset({"BF16"})),
        "qwen35-9b-optimized-speed-fp16": (333, frozenset({"F16"})),
        "optimized-speed-v2": (333, frozenset({"BF16"})),
        "gemma4-optimized-speed": (356, frozenset({"BF16"})),
        "qwen38-27b-bare-speed-fp16": (333, frozenset({"F16"})),
        "qwen38-27b-optimized-speed-fp16": (333, frozenset({"F16"})),
        "qwen38-27b-optimized-quality-fp16": (333, frozenset({"F16"})),
    }
    for pack_id, (exp_tensors, exp_dtypes) in expected_eight.items():
        assert by_id[pack_id].vision_required is True
        assert by_id[pack_id].expected_vision_tensors == exp_tensors
        assert by_id[pack_id].expected_vision_dtypes == exp_dtypes

    assert by_id["qwen35-4b-optimized-speed-v2"].vision_required is True
    assert by_id["qwen35-4b-optimized-speed-v2"].expected_vision_tensors == 297
    assert by_id["qwen35-4b-optimized-speed-v2"].expected_vision_dtypes == frozenset({"BF16"})

    # 1) All four non-pair former missing-vision packs fail closed by default (and with strict_law1=False/True).
    for pack_id in (
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-quality",
        "qwen35-9b-optimized-speed-fp16",
        "optimized-speed-v2",
    ):
        _install_hf_catalog_mocks(monkeypatch)
        entry = by_id[pack_id]
        base = ALL_CATALOG_FIXTURES[pack_id]
        stripped_blobs = {
            **base.json_blobs,
            "config.json": _qwen3_next_config(vision=False),
            "model.safetensors.index.json": {
                "weight_map": {
                    "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors"
                }
            },
        }
        monkeypatch.setattr(
            artifacts,
            "_hf_download_json",
            lambda _r, fn, _b=stripped_blobs, **_kw: (_b[fn], f"/hf-cache/{fn}", None)
            if fn in _b
            else (None, None, "404 Not Found"),
        )
        rows_default, failures_default = audit_catalog(entries=[entry])
        rows_strict, failures_strict = audit_catalog(entries=[entry], strict_law1=True)
        rows_compat, failures_compat = audit_catalog(entries=[entry], strict_law1=False)
        assert failures_default == failures_strict == failures_compat == 1, pack_id
        assert rows_default[0][2] == rows_strict[0][2] == rows_compat[0][2], pack_id
        assert any("Law 1 vision" in v for v in rows_default[0][2]), (pack_id, rows_default[0][2])
        assert "law1_debt_warnings" not in rows_default[0][1]

    # 2) Gemma 4 assistant-pair fails closed by default for stripped config, malformed vision_config,
    #    short physical count, wrong dtype, and missing processor metadata.
    entry_gemma = by_id["gemma4-optimized-speed"]
    base_gemma = ALL_CATALOG_FIXTURES[entry_gemma.id]
    gemma_vkeys = sorted(
        artifacts._expected_vision_tower_keys(base_gemma.json_blobs["target/config.json"])[0]
    )
    assert len(gemma_vkeys) == 356

    # 2a) Stripped target/config.json vision_config + 0 vision tensors
    _install_hf_catalog_mocks(monkeypatch)
    gemma_no_vision_cfg = {
        k: v for k, v in base_gemma.json_blobs["target/config.json"].items() if k != "vision_config"
    }
    gemma_stripped_blobs = {
        **base_gemma.json_blobs,
        "target/config.json": gemma_no_vision_cfg,
        "target/model.safetensors.index.json": {
            "weight_map": {
                "model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors",
            }
        },
    }
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, _b=gemma_stripped_blobs, **_kw: (_b[fn], f"/hf-cache/{fn}", None)
        if fn in _b
        else (None, None, "404 Not Found"),
    )
    rows_g_def, fail_g_def = audit_catalog(entries=[entry_gemma])
    rows_g_strict, fail_g_strict = audit_catalog(entries=[entry_gemma], strict_law1=True)
    assert fail_g_def == fail_g_strict == 1
    assert rows_g_def[0][2] == rows_g_strict[0][2]
    assert any("Law 1 vision" in v for v in rows_g_def[0][2])

    # 2b) Empty vision_config (missing num_hidden_layers) -> expected_tower_tensors fails closed
    _install_hf_catalog_mocks(monkeypatch)
    gemma_empty_vcfg_blobs = {
        **base_gemma.json_blobs,
        "target/config.json": {**base_gemma.json_blobs["target/config.json"], "vision_config": {}},
    }
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, _b=gemma_empty_vcfg_blobs, **_kw: (_b[fn], f"/hf-cache/{fn}", None)
        if fn in _b
        else (None, None, "404 Not Found"),
    )
    rows_g_vcfg, fail_g_vcfg = audit_catalog(entries=[entry_gemma])
    assert fail_g_vcfg == 1
    assert any("expected_tower_tensors" in v for v in rows_g_vcfg[0][2]), rows_g_vcfg[0][2]

    # 2c) Short physical count (355/356) and wrong dtype (F16 on BF16 Gemma) both fail closed
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        lambda _r, _f, **_kw: (tuple(artifacts.TensorInfo(k, "BF16", (1,)) for k in gemma_vkeys[:-1]), None),
    )
    rows_g_short, fail_g_short = audit_catalog(entries=[entry_gemma])
    assert fail_g_short == 1
    assert any("Law 1 vision" in v for v in rows_g_short[0][2])

    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        lambda _r, _f, **_kw: (tuple(artifacts.TensorInfo(k, "F16", (1,)) for k in gemma_vkeys), None),
    )
    rows_g_dtype, fail_g_dtype = audit_catalog(entries=[entry_gemma])
    assert fail_g_dtype == 1
    assert any("dtype" in v.lower() for v in rows_g_dtype[0][2])

    # 2d) Missing target processor metadata fails closed
    _install_hf_catalog_mocks(monkeypatch)
    gemma_no_proc = tuple(f for f in base_gemma.remote_files if f != "target/processor_config.json")
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(gemma_no_proc), None))
    rows_g_proc, fail_g_proc = audit_catalog(entries=[entry_gemma])
    assert fail_g_proc == 1
    assert any("preprocessor_config" in v for v in rows_g_proc[0][2]), rows_g_proc[0][2]

    # 3) All three Qwen 3.8 27B FP16 packs carrying BF16 (or U32) vision tensors fail closed by default.
    for fp16_id in (
        "qwen38-27b-bare-speed-fp16",
        "qwen38-27b-optimized-speed-fp16",
        "qwen38-27b-optimized-quality-fp16",
    ):
        _install_hf_catalog_mocks(monkeypatch)
        entry_38 = by_id[fp16_id]
        vkeys_38 = sorted(
            artifacts._expected_vision_tower_keys(ALL_CATALOG_FIXTURES[fp16_id].json_blobs["config.json"])[0]
        )
        for bad_dtype in ("BF16", "U32"):
            monkeypatch.setattr(
                artifacts,
                "_remote_safetensors_tensor_infos",
                lambda _r, _f, _dt=bad_dtype, _vk=vkeys_38, **_kw: (
                    tuple(artifacts.TensorInfo(k, _dt, (1,)) for k in _vk),
                    None,
                ),
            )
            rows_def, fail_def = audit_catalog(entries=[entry_38])
            rows_strict, fail_strict = audit_catalog(entries=[entry_38], strict_law1=True)
            rows_compat, fail_compat = audit_catalog(entries=[entry_38], strict_law1=False)
            assert fail_def == fail_strict == fail_compat == 1, (fp16_id, bad_dtype)
            assert rows_def[0][2] == rows_strict[0][2] == rows_compat[0][2]
            assert any("dtype" in v.lower() for v in rows_def[0][2]), (fp16_id, bad_dtype, rows_def[0][2])
            assert "law1_debt_warnings" not in rows_def[0][1]


def test_strict_law1_cli_compatibility_and_fail_closed_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI default and --strict-law1 return identical strict results; header errors and unpinned entries fail closed."""
    _install_hf_catalog_mocks(monkeypatch)
    rc_default = preflight_audit.main([])
    out_default = capsys.readouterr()
    rc_strict = preflight_audit.main(["--strict-law1"])
    out_strict = capsys.readouterr()
    assert rc_default == 0 and rc_strict == 0
    assert out_default.out == out_strict.out
    assert "LAW1_DEBT" not in out_default.out
    assert "PASSED:" in out_default.out

    # Breaking one formerly-exempt FP16 repo fails BOTH default and --strict-law1 with rc=1.
    target_repo = next(e.hf_model_id for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed-fp16")
    orig_infos = artifacts._remote_safetensors_tensor_infos

    def bf16_for_target(repo_id: str, filename: str, **kw: Any):
        infos, err = orig_infos(repo_id, filename, **kw)
        if repo_id == target_repo:
            return tuple(artifacts.TensorInfo(i.key, "BF16", i.shape) for i in infos), err
        return infos, err

    monkeypatch.setattr(artifacts, "_remote_safetensors_tensor_infos", bf16_for_target)
    rc_fail_default = preflight_audit.main([])
    fail_default = capsys.readouterr()
    rc_fail_strict = preflight_audit.main(["--strict-law1"])
    fail_strict = capsys.readouterr()
    assert rc_fail_default == 1 and rc_fail_strict == 1
    assert fail_default.out == fail_strict.out
    assert fail_default.err == fail_strict.err
    assert "[FAIL] qwen38-27b-optimized-speed-fp16" in fail_default.out
    assert "FAILED: 1/" in fail_default.err

    # Vision shard header read failure fails closed.
    _install_hf_catalog_mocks(monkeypatch)
    entry_qwen = next(e for e in OFFICIAL_CATALOG if e.id == "qwen35-4b-optimized-speed")
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        lambda _r, _f, **_kw: ((), "HTTP 503 Service Unavailable"),
    )
    rows_err, fail_err = audit_catalog(entries=[entry_qwen])
    assert fail_err == 1
    assert any("header" in v.lower() for v in rows_err[0][2]), rows_err[0][2]

    # A vision_required catalog entry without pinned tensor count / dtypes fails closed.
    _install_hf_catalog_mocks(monkeypatch)
    unpinned = CatalogModel(
        id=entry_qwen.id,
        display_name=entry_qwen.display_name,
        detail=entry_qwen.detail,
        hf_model_id=entry_qwen.hf_model_id,
        size_bytes=entry_qwen.size_bytes,
        peak_memory_gib=entry_qwen.peak_memory_gib,
        recommended_tiers=entry_qwen.recommended_tiers,
        vision_required=True,
        expected_vision_tensors=None,
        expected_vision_dtypes=frozenset(),
    )
    healthy_insp = artifacts.inspect_model(entry_qwen.hf_model_id).to_dict()
    unpinned_violations = validate_official_pack_verdict(unpinned, healthy_insp)
    assert any("expected_vision_tensors" in v for v in unpinned_violations), unpinned_violations
    assert any("expected_vision_dtypes" in v for v in unpinned_violations), unpinned_violations


def test_r2_1_immutable_sha_and_index_plus_header_vision_mismatch_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2.1: audit fails closed when resolved_revision is None/non-SHA AND when index has 1 vision key while header has 333."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "qwen38-27b-optimized-speed")
    base_spec = ALL_CATALOG_FIXTURES[entry.id]

    # 1) Timeout / unresolved SHA (resolved_revision=None or "main") MUST fail preflight.
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", lambda _r, **_kw: (None, "timed out"))
    insp_no_sha = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert insp_no_sha["resolved_revision"] is None
    sha_violations = validate_official_pack_verdict(entry, insp_no_sha)
    assert any("resolved_revision" in v for v in sha_violations), sha_violations

    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", lambda _r, **_kw: ("main", None))
    insp_branch = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert insp_branch["resolved_revision"] is None
    assert any("resolved_revision" in v for v in validate_official_pack_verdict(entry, insp_branch))

    # 2) 1 indexed vision key + 333 header keys MUST fail cleanly!
    _install_hf_catalog_mocks(monkeypatch)
    one_index_blobs = {
        **base_spec.json_blobs,
        "model.safetensors.index.json": {
            "weight_map": {
                "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors",
                "model.visual.patch_embed.proj.weight": "model-00001-of-00004.safetensors",
            }
        },
    }
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, **_kw: (one_index_blobs[fn], f"/hf-cache/{fn}", None)
        if fn in one_index_blobs
        else (None, None, "404 Not Found"),
    )
    mismatch_insp = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert mismatch_insp["vision"]["index_tower_tensors"] == 1
    assert mismatch_insp["vision"]["tower_tensors"] == 1
    assert mismatch_insp["vision"]["missing_expected_count"] == 332
    assert mismatch_insp["vision"]["capable"] is False
    mismatch_violations = validate_official_pack_verdict(entry, mismatch_insp)
    assert any("Law 1 vision" in v for v in mismatch_violations), mismatch_violations


def test_r2_2_gemma4_pair_unindexed_multi_shard_rejects_missing_shard_and_missing_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2.2: removing target/model.safetensors.index.json from multi-shard Gemma pair MUST fail."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "gemma4-optimized-speed")
    base = ALL_CATALOG_FIXTURES[entry.id]

    # Case A: index removed AND shard 2 of 2 missing -> missing shard detected + index required.
    no_idx_missing_shard = [
        f
        for f in base.remote_files
        if f not in {"target/model.safetensors.index.json", "target/model-00002-of-00002.safetensors"}
    ]
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(
        artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(no_idx_missing_shard), None)
    )
    insp_missing = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert insp_missing["gemma4_pair"]["complete"] is False
    assert "target/model-00002-of-00002.safetensors" in insp_missing["gemma4_pair"]["target"]["missing_index_shards"]
    assert insp_missing["gemma4_pair"]["target"]["index_error"]
    assert insp_missing["compatibility"]["can_run"] is False
    assert validate_official_pack_verdict(entry, insp_missing)

    # Case B: index removed while both shards 1 & 2 exist -> still fails (multi-shard requires index).
    no_idx_both_shards = [
        f for f in base.remote_files if f != "target/model.safetensors.index.json"
    ]
    _install_hf_catalog_mocks(monkeypatch)
    monkeypatch.setattr(
        artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(no_idx_both_shards), None)
    )
    insp_no_idx = artifacts.inspect_model(entry.hf_model_id).to_dict()
    assert insp_no_idx["gemma4_pair"]["complete"] is False
    assert insp_no_idx["gemma4_pair"]["target"]["index_error"]
    assert insp_no_idx["compatibility"]["can_run"] is False
    assert validate_official_pack_verdict(entry, insp_no_idx)


def test_r2_4_http_401_403_and_gated_repo_errors_never_pass_as_not_yet_published() -> None:
    """R2.4: HTTP 401/403 RepositoryNotFoundError & GatedRepoError MUST fail as auth errors, NEVER 404."""
    entry = next(e for e in OFFICIAL_CATALOG if e.id == "flash-next-optimized-quality")

    class RepositoryNotFoundError(Exception):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.response = SimpleNamespace(status_code=status_code)

    class GatedRepoError(Exception):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.response = SimpleNamespace(status_code=status_code)

    auth_errors = [
        RepositoryNotFoundError("401 Client Error: Unauthorized (Repository Not Found)", 401),
        RepositoryNotFoundError("403 Client Error: Forbidden (Repository Not Found)", 403),
        GatedRepoError("403 Client Error: Cannot access gated repo", 403),
        GatedRepoError("401 Client Error: Gated repo", 401),
        GatedRepoError("404 Client Error: Gated repo", 404),
    ]
    for exc in auth_errors:
        assert artifacts._is_hf_repo_not_found_exception(exc) is False, exc
        rows, failures = audit_catalog(
            entries=[entry],
            not_yet_published={entry.hf_model_id},
            inspect_fn=lambda _ref, _exc=exc: (_ for _ in ()).throw(_exc),
        )
        assert failures == 1, exc
        assert rows[0][1] == {}, rows[0]

    # Confirmed HTTP 404 RepositoryNotFoundError still passes with --not-yet-published.
    real_404 = RepositoryNotFoundError("404 Client Error: Repository Not Found", 404)
    assert artifacts._is_hf_repo_not_found_exception(real_404) is True
    rows_404, failures_404 = audit_catalog(
        entries=[entry],
        not_yet_published={entry.hf_model_id},
        inspect_fn=lambda _ref: (_ for _ in ()).throw(real_404),
    )
    assert failures_404 == 0
    assert rows_404[0][1]["compatibility"]["tier"] == "not-yet-published"


@pytest.mark.skipif(
    os.environ.get("MTPLX_LIVE_HF_CATALOG_TEST") != "1",
    reason=f"Set MTPLX_LIVE_HF_CATALOG_TEST=1 to verify all {len(OFFICIAL_CATALOG)} live Hugging Face repos",
)
def test_live_hf_official_catalog_preflight_passes() -> None:
    rows, failures = audit_catalog()
    bad = [(e.id, v) for e, _p, v in rows if v]
    assert failures == 0 and not bad, bad
