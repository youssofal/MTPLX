from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from mtplx.artifacts import expected_mtp_file, inspect_model, inspect_mtp_tensors
from mtplx.backends.registry import (
    UnverifiedArchitectureError,
    architecture_catalog,
    require_verified_or_raise,
)
from mtplx.constants import (
    EXPECTED_ALL_PREQUANTIZED_MTP_KEYS,
    EXPECTED_MTP_KEYS,
    EXPECTED_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_MTP_KEYS,
    EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS,
    EXPECTED_QWEN_MOE_SWITCH_MLP_PREQUANTIZED_MTP_KEYS,
)


def _write_runtime_contract(
    path,
    *,
    arch_id="qwen3-next-mtp",
    profile="stable",
    exactness_baseline=None,
    speed_evidence=None,
    recommended_draft_lm_head=None,
    recommended_draft_sampler=None,
    runtime_env_overrides=None,
):
    contract = {
        "mtplx_version": "0.1.4",
        "arch_id": arch_id,
        "mtp_depth_max": 3,
        "recommended_profile": profile,
        "exactness_baseline": exactness_baseline
        if exactness_baseline is not None
        else {"phase0h": "smoke", "max_abs_diff": 0.0},
        "verified_on": {
            "timestamp": "2026-05-02T00:00:00Z",
            "hardware": "test",
            "macos": "test",
        },
    }
    if recommended_draft_lm_head is not None:
        contract["recommended_draft_lm_head"] = recommended_draft_lm_head
    if recommended_draft_sampler is not None:
        contract["recommended_draft_sampler"] = recommended_draft_sampler
    if runtime_env_overrides is not None:
        contract["runtime_env_overrides"] = runtime_env_overrides
    if speed_evidence is not None:
        contract["speed_evidence"] = speed_evidence
    (path / "mtplx_runtime.json").write_text(
        json.dumps(contract),
        encoding="utf-8",
    )


def test_expected_mtp_file_uses_extra_tensor_metadata(tmp_path):
    config = {"mlx_lm_extra_tensors": {"mtp_file": "extra-mtp.safetensors"}}
    assert expected_mtp_file(tmp_path, config) == tmp_path / "extra-mtp.safetensors"


def test_inspect_model_reports_missing_config(tmp_path):
    result = inspect_model(tmp_path)
    assert result.config_exists is False
    assert result.passes_primary_gate is False


def test_inspect_model_reads_qwen_mtp_config_without_weights(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        )
    )
    result = inspect_model(tmp_path)
    assert result.model_type == "qwen3_5"
    assert result.mtp_num_hidden_layers == 1
    assert result.mtp is not None
    assert result.mtp.exists is False
    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["exit_code"] == 3
    # Config-only dirs have no model at all — that stays a clean refusal
    # (the mtp_off AR degradation applies only when trunk weights exist).
    assert result.compatibility["runtime_compatibility"] == "missing-model-weights"
    assert result.compatibility["can_run"] is False
    assert result.compatibility["unsafe_force_required"] is False
    assert "no model weights" in result.compatibility["message"]
    assert "graft an MTP sidecar" not in result.compatibility["message"]


def test_qwen3_5_text_subtype_can_pass_primary_gate_when_mtp_is_valid(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 5120,
                    "num_hidden_layers": 64,
                    "vocab_size": 248320,
                },
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        )
    )

    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(tmp_path)
    assert inspect_model(tmp_path).passes_primary_gate is True


def test_runtime_contract_preserves_recommended_draft_metadata(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(
        tmp_path,
        profile="performance-cold",
        recommended_draft_lm_head={"bits": "3", "group_size": "64", "mode": "affine"},
        recommended_draft_sampler={"temperature": "0.7", "top_p": "0.95", "top_k": "20"},
        runtime_env_overrides={
            "MTPLX_LAZY_VERIFY_LOGITS": False,
            "MTPLX_BATCH_TARGET_ARRAYS": "0",
        },
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["runtime_contract"]["recommended_draft_lm_head"] == {
        "bits": 3,
        "group_size": 64,
        "mode": "affine",
    }
    assert result.compatibility["runtime_contract"]["recommended_draft_sampler"] == {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
    }
    assert result.compatibility["runtime_contract"]["runtime_env_overrides"] == {
        "MTPLX_LAZY_VERIFY_LOGITS": "0",
        "MTPLX_BATCH_TARGET_ARRAYS": "0",
    }
    assert result.compatibility["tier"] == "verified"


def test_prequantized_mtp_sidecar_accepts_mlx_affine_scale_bias_tensors(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "cyankiwi",
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        )
    )
    save_file(
        {key: np.ones((1,), dtype=np.float32) for key in EXPECTED_PREQUANTIZED_MTP_KEYS},
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)
    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine"
    assert result.mtp.tensor_count == 29
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True


def test_dense_fp16_mtp_sidecar_reports_fp16_format(tmp_path):
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "mtp_num_hidden_layers": 1,
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "vocab_size": 248320,
        "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(
        {key: np.ones((1,), dtype=np.float16) for key in EXPECTED_MTP_KEYS},
        tmp_path / "mtp.safetensors",
    )

    result = inspect_mtp_tensors(tmp_path, config)

    assert result.sidecar_format == "fp16"
    assert result.tensor_count == 15
    assert result.missing_expected_keys == ()
    assert result.extra_keys == ()


def test_all_prequantized_mtp_sidecar_accepts_quantized_fc_tensors(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "all",
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        )
    )
    save_file(
        {key: np.ones((1,), dtype=np.float32) for key in EXPECTED_ALL_PREQUANTIZED_MTP_KEYS},
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)
    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine"
    assert result.mtp.tensor_count == 31
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["recommended_profile"] == "performance-cold"


def test_qwen_moe_mtp_sidecar_accepts_native_expert_layout(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe_text",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "vocab_size": 248320,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {key: np.ones((1,), dtype=np.float32) for key in EXPECTED_QWEN_MOE_MTP_KEYS},
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "bf16-qwen-moe"
    assert result.mtp.tensor_count == 19
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "verified"


def test_qwen_moe_prequantized_mtp_sidecar_accepts_mlx_affine_layout(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe_text",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "vocab_size": 248320,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "cyankiwi",
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            key: np.ones((1,), dtype=np.float32)
            for key in EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS
        },
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine-qwen-moe"
    assert result.mtp.tensor_count == 37
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "verified"


def test_qwen_moe_prequantized_mtp_sidecar_accepts_numbered_expert_layout(tmp_path):
    num_experts = 4
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "num_experts": num_experts,
                    "num_experts_per_tok": 8,
                },
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "cyankiwi",
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        ),
        encoding="utf-8",
    )
    base = "mtp.layers.0"
    keys = {
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        f"{base}.input_layernorm.weight",
        f"{base}.post_attention_layernorm.weight",
        f"{base}.self_attn.q_proj.weight",
        f"{base}.self_attn.k_proj.weight",
        f"{base}.self_attn.v_proj.weight",
        f"{base}.self_attn.o_proj.weight",
        f"{base}.self_attn.q_norm.weight",
        f"{base}.self_attn.k_norm.weight",
        f"{base}.mlp.gate.weight",
        f"{base}.mlp.shared_expert.gate_proj.weight",
        f"{base}.mlp.shared_expert.up_proj.weight",
        f"{base}.mlp.shared_expert.down_proj.weight",
        f"{base}.mlp.shared_expert_gate.weight",
    }
    for expert_index in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"{base}.mlp.experts.{expert_index}.{proj}"
            keys.update({f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"})
    save_file(
        {key: np.ones((1,), dtype=np.float32) for key in keys},
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine-qwen-moe-experts"
    assert result.mtp.tensor_count == 4 + 13 + (num_experts * 3 * 3)
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True


def test_qwen_moe_mtp_sidecar_accepts_stacked_switch_mlp_layout(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            key: np.ones((1,), dtype=np.float32)
            for key in EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS
        },
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "bf16-qwen-moe-switch-mlx"
    assert result.mtp.tensor_count == len(EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS)
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True


def test_qwen_moe_mtp_sidecar_accepts_prequantized_stacked_switch_mlp_layout(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "all",
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            key: np.ones((1,), dtype=np.float32)
            for key in EXPECTED_QWEN_MOE_SWITCH_MLP_PREQUANTIZED_MTP_KEYS
        },
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine-qwen-moe-switch-mlx"
    assert result.mtp.tensor_count == len(
        EXPECTED_QWEN_MOE_SWITCH_MLP_PREQUANTIZED_MTP_KEYS
    )
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True


def test_qwen_moe_mtp_sidecar_accepts_mixed_switch_mlp_prequantization(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
                "mtplx_mtp_quantization": {
                    "policy": "cyankiwi",
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "prequantized": True,
                },
            }
        ),
        encoding="utf-8",
    )
    switch_weight_keys = {
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
    }
    mixed_keys = set(EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS)
    mixed_keys.update(
        key.rsplit(".", 1)[0] + suffix
        for key in switch_weight_keys
        for suffix in (".scales", ".biases")
    )
    save_file(
        {key: np.ones((1,), dtype=np.float32) for key in mixed_keys},
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, profile="performance-cold")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.sidecar_format == "prequantized-mlx-affine-qwen-moe-switch-mlx"
    assert result.mtp.tensor_count == len(mixed_keys)
    assert result.mtp.expected_tensor_count == len(mixed_keys)
    assert result.mtp.missing_expected_keys == ()
    assert result.mtp.extra_keys == ()
    assert result.passes_primary_gate is True


def test_qwen_mtp_without_runtime_contract_is_family_runnable(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0
    assert result.compatibility["unsafe_force_required"] is False
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_runtime_contract_public_release_blocker_is_not_verified(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(
        tmp_path,
        exactness_baseline={
            "public_release_blocker": True,
            "status": "candidate-build-only-benchmark-pending",
        },
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "runtime-contract-unverified"
    assert result.compatibility["unsafe_force_required"] is False
    assert "public_release_blocker" in result.compatibility["message"]


def test_runtime_contract_failed_speed_evidence_is_not_verified(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(
        tmp_path,
        speed_evidence={
            "depth": 0,
            "verdict": "no_mtp_depth_beat_ar",
            "failure_reasons": ["no_mtp_depth_beat_ar"],
        },
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is True
    assert result.compatibility["runtime_compatibility"] == "runtime-contract-unverified"
    assert "no_mtp_depth_beat_ar" in result.compatibility["message"]


def test_runtime_contract_pending_status_prefix_is_not_verified(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(
        tmp_path,
        exactness_baseline={"status": "pending-cyankiwi-35b-moe-benchmark"},
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is True
    assert result.compatibility["runtime_compatibility"] == "runtime-contract-unverified"
    assert "pending-cyankiwi-35b-moe-benchmark" in result.compatibility["message"]


def test_qwen_embedded_mtp_index_without_runtime_contract_is_family_runnable(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    **{key: "model-00001-of-00001.safetensors" for key in EXPECTED_MTP_KEYS},
                    "model.layers.0.mlp.down_proj.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.exists is True
    assert result.mtp.metadata_only is True
    assert result.mtp.passes_tensor_gate is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True


def test_qwen_moe_numbered_body_layout_is_not_marked_runnable(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "num_experts": 256,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    (
                        "language_model.model.layers.0.mlp.experts.0."
                        "down_proj.weight"
                    ): "model-00001-of-00001.safetensors",
                    (
                        "language_model.model.layers.0.mlp.gate.weight"
                    ): "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            expected_tensor_count=15,
        ),
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is False
    assert result.compatibility["can_run"] is False
    assert result.compatibility["runtime_compatibility"] == "invalid-base-tensor-layout"
    assert "switch_mlp" in result.compatibility["message"]


def test_qwen_moe_switch_body_layout_remains_family_runnable(monkeypatch, tmp_path):
    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "mtp_num_hidden_layers": 1,
                    "num_experts": 256,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    (
                        "language_model.model.layers.0.mlp.switch_mlp."
                        "down_proj.weight"
                    ): "model-00001-of-00001.safetensors",
                    (
                        "language_model.model.layers.0.mlp.gate.weight"
                    ): "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            expected_tensor_count=15,
        ),
    )

    result = inspect_model(tmp_path)

    assert result.passes_primary_gate is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True


def test_qwen3_next_architecture_without_mtp_sidecar_is_unverified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3NextForCausalLM"],
                "model_type": "qwen3_next",
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["exit_code"] == 3
    assert result.compatibility["runtime_compatibility"] == "missing-model-weights"
    assert result.compatibility["can_run"] is False


def test_qwen3_next_trunk_without_mtp_head_degrades_to_ar(tmp_path):
    """mtp_heads missing on a real trunk -> mtp_off AR serving, not refusal."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3NextForCausalLM"],
                "model_type": "qwen3_next",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["runtime_compatibility"] == "native-ar-only-missing-mtp"
    assert result.compatibility["can_run"] is True
    assert "mtp_heads not found -> mtp_off" in result.compatibility["message"]
    assert "autoregressive" in result.compatibility["message"]


def test_architecture_catalog_tracks_main_mtp_families():
    ids = {row["arch_id"] for row in architecture_catalog()}
    assert "qwen3-next-mtp" in ids
    assert "deepseek-v3-mtp" in ids
    assert "glm4-moe-mtp" in ids
    assert "minimax-m2-mtp" in ids
    assert "gemma-mtp" in ids
    assert "gemma4-assistant-mtp" in ids


def test_deepseek_mtp_without_runtime_contract_needs_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 2,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["exit_code"] == 3
    assert result.compatibility["arch_id"] == "deepseek-v3-mtp"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["can_run"] is False
    assert result.compatibility["unsafe_force_required"] is False
    assert result.compatibility["runtime_compatibility"] == "needs-contract"
    assert result.compatibility["mtp_supported"] == "recognized"

    with pytest.raises(UnverifiedArchitectureError):
        require_verified_or_raise(result, unsafe_force_unverified=True, yes=True)


def test_deepseek_mtp_with_runtime_contract_and_model_file_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 61,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.61.enorm.weight": np.ones((1,), dtype=np.float32),
            "model.layers.62.enorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "model.safetensors",
    )
    _write_runtime_contract(tmp_path, arch_id="deepseek-v3-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "deepseek_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_deepseek_mtp_with_family_layer_weights_is_runnable_without_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 61,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.61.enorm.weight": np.ones((1,), dtype=np.float32),
            "model.layers.62.hnorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["arch_id"] == "deepseek-v3-mtp"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_glm4_moe_mtp_without_runtime_contract_needs_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "glm4-moe-mtp"
    assert result.compatibility["runtime_compatibility"] == "needs-contract"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["recommended_backend"] == "glm_mtp"
    assert result.compatibility["can_run"] is False


def test_glm4_moe_mtp_with_runtime_contract_and_model_file_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 47,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.47.enorm.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")
    _write_runtime_contract(tmp_path, arch_id="glm4-moe-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "glm_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_glm4_moe_mtp_with_family_layer_weights_is_runnable_without_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 47,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.47.hnorm.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["arch_id"] == "glm4-moe-mtp"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_glm4_moe_mtp_with_unrelated_model_file_serves_ar_mtp_off(tmp_path):
    # 2026-08-26 (founder): an MTP head this build cannot attach is
    # "MTP unavailable", never a refusal — the constructable trunk serves
    # autoregressive with mtp_off.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 47,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["can_run"] is True
    assert (
        result.compatibility["runtime_compatibility"]
        == "native-ar-only-mtp-unsupported"
    )
    assert "MTP unavailable" in result.compatibility["message"]


def test_glm4_moe_mtp_sidecar_layer_keys_are_family_runnable(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 47,
                "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    save_file({"layers.0.enorm.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "mtp.safetensors")

    result = inspect_model(tmp_path)

    assert result.mtp is not None
    assert result.mtp.exists is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_glm4_moe_lite_mtp_with_runtime_contract_and_model_file_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeLiteForCausalLM"],
                "model_type": "glm4_moe_lite",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 47,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.47.enorm.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")
    _write_runtime_contract(tmp_path, arch_id="glm4-moe-lite-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "glm_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_glm_moe_dsa_mtp_without_runtime_contract_needs_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "model_type": "glm_moe_dsa",
                "num_nextn_predict_layers": 2,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["arch_id"] == "glm-moe-dsa-mtp"
    assert result.compatibility["recommended_backend"] == "deepseek_mtp"
    assert result.compatibility["runtime_compatibility"] == "needs-contract"
    assert result.compatibility["mtp_supported"] == "recognized"
    assert result.compatibility["can_run"] is False


def test_glm_moe_dsa_mtp_with_runtime_contract_and_model_file_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "model_type": "glm_moe_dsa",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 61,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.61.enorm.weight": np.ones((1,), dtype=np.float32),
            "model.layers.62.enorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "model.safetensors",
    )
    _write_runtime_contract(tmp_path, arch_id="glm-moe-dsa-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "deepseek_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_mimo_mtp_with_runtime_contract_and_model_file_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiMoForCausalLM"],
                "model_type": "mimo",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 46,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.mtp_layers.0.token_layernorm.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")
    _write_runtime_contract(tmp_path, arch_id="mimo-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "mimo_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_mimo_mtp_with_family_layer_weights_is_runnable_without_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiMoForCausalLM"],
                "model_type": "mimo",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 46,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.mtp_layers.0.hidden_layernorm.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["arch_id"] == "mimo-mtp"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_mimo_mtp_with_unrelated_model_file_serves_ar_mtp_off(tmp_path):
    # Same 2026-08-26 doctrine as the glm4_moe case above: MTP unavailable
    # degrades to AR, it does not block a constructable trunk.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiMoForCausalLM"],
                "model_type": "mimo",
                "num_nextn_predict_layers": 2,
                "num_hidden_layers": 46,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)}, tmp_path / "model.safetensors")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["can_run"] is True
    assert (
        result.compatibility["runtime_compatibility"]
        == "native-ar-only-mtp-unsupported"
    )
    assert "MTP unavailable" in result.compatibility["message"]


def test_minimax_m2_with_nextn_marker_is_recognized_backend_pending(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiniMaxM2ForCausalLM"],
                "model_type": "minimax_m2",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "minimax-m2-mtp"
    assert result.compatibility["runtime_compatibility"] == "recognized-backend-pending"
    assert result.compatibility["can_run"] is False


def test_minimax_m2_with_num_mtp_modules_marker_is_recognized_backend_pending(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiniMaxM2ForCausalLM"],
                "model_type": "minimax_m2",
                "num_mtp_modules": 2,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.mtp_num_hidden_layers == 2
    assert result.compatibility["arch_id"] == "minimax-m2-mtp"
    assert result.compatibility["runtime_compatibility"] == "recognized-backend-pending"
    assert result.compatibility["can_run"] is False


def test_nemotron_h_mtp_without_weights_needs_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 52,
                "mtp_hybrid_override_pattern": "*E",
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.mtp_pattern == "*E"
    assert result.compatibility["arch_id"] == "nemotron-h-mtp"
    assert result.compatibility["runtime_compatibility"] == "needs-contract"
    assert result.compatibility["can_run"] is False


def test_nemotron_h_mtp_with_runtime_contract_and_sidecar_is_verified(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 52,
                "mtp_hybrid_override_pattern": "*E",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "mtp.layers.0.enorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.hnorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.eh_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.mixer.q_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.mixer.gate.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.final_layernorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "mtp.safetensors",
    )
    _write_runtime_contract(tmp_path, arch_id="nemotron-h-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "nemotron_h_mtp"
    assert result.compatibility["runtime_compatibility"] == "native-contract-gated"


def test_nemotron_h_mtp_with_family_sidecar_is_runnable_without_contract(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 52,
                "mtp_hybrid_override_pattern": "*E",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "mtp.layers.0.enorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.hnorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.eh_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.mixer.q_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.mixer.gate.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.final_layernorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "mtp.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_nemotron_h_mtp_official_block_type_list_config_is_runnable(tmp_path):
    """Official NVIDIA configs carry mtp_layers_block_type, not
    mtp_hybrid_override_pattern; the derived pattern must match the runtime
    routing gate or inspect and serve disagree (issue #341)."""

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 52,
                # Backbone pattern (M/- chars) must not shadow the MTP stack.
                "hybrid_override_pattern": "M-M-M*-M-M-M*-E",
                "mtp_layers_block_type": ["attention", "moe"],
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "mtp.layers.0.enorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.hnorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.eh_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.mixer.q_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.mixer.gate.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.final_layernorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "mtp.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.mtp_pattern == "*E"
    assert result.compatibility["arch_id"] == "nemotron-h-mtp"
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "native-family-gated"


def test_nemotron_h_mtp_rejects_unsupported_mtp_pattern(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "num_nextn_predict_layers": 1,
                "num_hidden_layers": 52,
                "mtp_hybrid_override_pattern": "M*",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "mtp.layers.0.enorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.hnorm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.eh_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.0.mixer.q_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.norm.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.mixer.q_proj.weight": np.ones((1,), dtype=np.float32),
            "mtp.layers.1.final_layernorm.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "mtp.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "nemotron-h-mtp"
    assert result.compatibility["can_run"] is False
    assert result.compatibility["runtime_compatibility"] == "needs-contract"


def test_gemma4_without_mtp_marker_stays_no_mtp(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "no-MTP"
    assert result.compatibility["arch_id"] is None
    assert result.compatibility["recognized"] is False


def test_gemma4_with_mtp_marker_is_recognized_backend_pending(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4ForCausalLM"],
                "model_type": "gemma4",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "gemma-mtp"
    assert result.compatibility["runtime_compatibility"] == "recognized-backend-pending"
    assert result.compatibility["mtp_supported"] == "recognized"


def _write_gemma4_pair_bundle(path):
    target = path / "target"
    assistant = path / "assistant"
    target.mkdir()
    assistant.mkdir()
    (path / "mtplx_pair.json").write_text(
        json.dumps(
            {
                "variant": "optimized-speed",
                "layout": {"target": "target", "assistant": "assistant"},
                "target": {"repo": "google/gemma-4-31B-it", "quantization": "q4/g64"},
                "assistant": {
                    "repo": "google/gemma-4-31B-it-assistant",
                    "quantization": "q6/g64",
                },
                "benchmark": {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "best_block_size": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 5376,
                    "num_hidden_layers": 60,
                    "hidden_size_per_layer_input": 0,
                    "enable_moe_block": False,
                    "vocab_size": 262144,
                },
                "quantization_config": {"bits": 4, "group_size": 64},
            }
        ),
        encoding="utf-8",
    )
    (target / "generation_config.json").write_text(
        json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 64}),
        encoding="utf-8",
    )
    (assistant / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4_assistant",
                "architectures": ["Gemma4AssistantForCausalLM"],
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
            }
        ),
        encoding="utf-8",
    )
    return path


def test_gemma4_pair_bundle_inspects_as_assistant_runtime(tmp_path):
    bundle = _write_gemma4_pair_bundle(tmp_path)

    result = inspect_model(bundle)

    assert result.model_type == "gemma4_pair"
    assert result.architecture == "Gemma4AssistantPair"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "gemma4_assistant"
    assert result.compatibility["runtime_compatibility"] == "assistant-pair-native"
    assert result.recommended_sampler == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert result.gemma4_pair["target_model"].endswith("/target")
    assert result.gemma4_pair["assistant_model"].endswith("/assistant")


def test_gemma4_pair_subfolder_reports_bundle_required(tmp_path):
    bundle = _write_gemma4_pair_bundle(tmp_path)

    result = inspect_model(bundle / "target")

    assert result.compatibility["arch_id"] == "gemma4-assistant-mtp"
    assert result.compatibility["can_run"] is False
    assert result.compatibility["runtime_compatibility"] == "incomplete-assistant-pair"
    assert "bundle root" in result.compatibility["message"]


@pytest.mark.parametrize(
    ("architecture", "model_type", "expected_arch_id"),
    [
        ("DeepseekV32ForCausalLM", "deepseek_v32", "deepseek-v3-mtp"),
        ("GlmMoeDsaForCausalLM", "glm_moe_dsa", "glm-moe-dsa-mtp"),
        # deepseek_v4 now has a native MLX AR backend (arch_id "deepseek-v4"),
        # so it is no longer a backend-pending arch — covered by
        # test_deepseek_v4_routes_to_supported_ar_backend below.
        ("Glm4MoeLiteForCausalLM", "glm4_moe_lite", "glm4-moe-lite-mtp"),
        ("GlmOcrForCausalLM", "glm_ocr", "glm-ocr-mtp"),
        ("MiniMaxM2ForCausalLM", "minimax_m2", "minimax-m2-mtp"),
        ("MiniMaxM25ForCausalLM", "minimax_m2_5", "minimax-m2-mtp"),
        ("MiniMaxM26ForCausalLM", "minimax_m2_6", "minimax-m2-mtp"),
        ("MiMoForCausalLM", "mimo", "mimo-mtp"),
        ("Ernie45MoeForCausalLM", "ernie4_5_moe", "ernie-mtp"),
        ("NemotronHForCausalLM", "nemotron_h", "nemotron-h-mtp"),
        ("ExaoneMoeForCausalLM", "exaone_moe", "exaone-moe-mtp"),
        ("Exaone45ForCausalLM", "exaone4_5", "exaone4-5-mtp"),
        ("LongCatFlashForCausalLM", "longcat_flash", "longcat-flash-mtp"),
        ("OpenPanguForCausalLM", "openpangu", "pangu-ultra-moe-mtp"),
        ("Step3P5ForCausalLM", "step3p5", "step3p5-mtp"),
    ],
)
def test_big_mtp_architecture_markers_are_recognized_backend_pending(
    tmp_path,
    architecture,
    model_type,
    expected_arch_id,
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": [architecture],
                "model_type": model_type,
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == expected_arch_id
    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["can_run"] is False
    assert result.compatibility["unsafe_force_required"] is False
    expected_runtime = (
        "needs-contract"
        if expected_arch_id
        in {
            "deepseek-v3-mtp",
            "glm-moe-dsa-mtp",
            "glm4-moe-mtp",
            "glm4-moe-lite-mtp",
            "mimo-mtp",
            "nemotron-h-mtp",
            "step3p5-mtp",
        }
        else "recognized-backend-pending"
    )
    assert result.compatibility["runtime_compatibility"] == expected_runtime
    assert result.compatibility["mtp_supported"] == "recognized"


def test_deepseek_v4_routes_to_supported_ar_backend(tmp_path):
    # The mlx-community DeepSeek-V4-Flash conversion drops the MTP block, so the
    # artifact is a target-only AR model handled by the native deepseek_v4 MLX
    # loader (arch_id "deepseek-v4").
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "model_type": "deepseek_v4",
                "num_hidden_layers": 43,
                "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "deepseek-v4"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["tier"] == "AR-only"
    assert result.compatibility["recommended_backend"] == "deepseek_v4"
    assert result.compatibility["mtp_supported"] == "no"


def test_deepseek_v4_mtp_split_stays_backend_pending(tmp_path):
    # An MTP-split V4 checkpoint still has no runnable MTP backend;
    # it must keep detecting as the pending deepseek-v4-mtp arch, not get captured
    # by the AR "deepseek-v4" entry (the substring-alias hazard).
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4MTPForCausalLM"],
                "model_type": "deepseek_v4_mtp",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "deepseek-v4-mtp"
    assert result.compatibility["can_run"] is False


def test_recognized_non_qwen_runtime_contract_stays_backend_pending(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 2,
            }
        ),
        encoding="utf-8",
    )
    _write_runtime_contract(tmp_path, arch_id="deepseek-v3-mtp")

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "deepseek-v3-mtp"
    assert result.compatibility["tier"] == "architecture-compatible-but-unverified"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["can_run"] is False
    assert result.compatibility["runtime_contract"]["arch_id"] == "deepseek-v3-mtp"
    assert result.compatibility["runtime_compatibility"] == "needs-grafting"


def test_llama_without_mtp_is_no_mtp(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "no-MTP"
    assert result.compatibility["exit_code"] == 2


def _laguna_s_2_1_config(**updates):
    layer_types = [
        layer_type
        for _ in range(12)
        for layer_type in (
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
        )
    ]
    from mtplx.models.laguna_config import LAGUNA_S_2_1_QUANTIZATION

    quantization = copy.deepcopy(LAGUNA_S_2_1_QUANTIZATION)
    config = {
        "architectures": ["LagunaForCausalLM"],
        "model_type": "laguna",
        "hidden_size": 3072,
        "num_hidden_layers": 48,
        "intermediate_size": 12288,
        "num_attention_heads": 48,
        "num_attention_heads_per_layer": [
            48 if layer_type == "full_attention" else 72
            for layer_type in layer_types
        ],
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
        "gating_types": ["per_head"] * 48,
        "sliding_window": 512,
        "layer_types": layer_types,
        "mlp_layer_types": ["dense", *("sparse" for _ in range(47))],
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
        "quantization": copy.deepcopy(quantization),
        "quantization_config": copy.deepcopy(quantization),
    }
    config.update(updates)
    return config


def _pipenetwork_laguna_config(**updates):
    """The superseded uniform-4bit build; kept only as rejection coverage."""

    quantization = {
        "bits": 4,
        "group_size": 64,
        "mode": "affine",
        **{
            f"model.layers.{layer}.mlp.gate": {"bits": 8, "group_size": 64}
            for layer in range(1, 48)
        },
    }
    return _laguna_s_2_1_config(
        quantization=copy.deepcopy(quantization),
        quantization_config=copy.deepcopy(quantization),
        **updates,
    )


def _write_laguna_s_2_1_artifacts(path, monkeypatch):
    from mtplx.models import laguna_config
    from mtplx.models.laguna_config import (
        LAGUNA_S_2_1_REPO_ID,
        LAGUNA_S_2_1_REVISION,
        LAGUNA_S_2_1_SHARD_SIZES,
    )

    (path / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
            }
        ),
        encoding="utf-8",
    )

    shards = [
        f"model-{index:05d}-of-00013.safetensors"
        for index in range(1, 14)
    ]
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    f"model.layer.{index}": shard
                    for index, shard in enumerate(shards)
                }
            }
        ),
        encoding="utf-8",
    )
    for shard in shards:
        with (path / shard).open("wb") as handle:
            handle.truncate(LAGUNA_S_2_1_SHARD_SIZES[shard])
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "generation_config.json").write_text("{}", encoding="utf-8")
    (path / "special_tokens_map.json").write_text("{}", encoding="utf-8")
    (path / "chat_template.jinja").write_text(
        "{{ messages }}",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        laguna_config,
        "LAGUNA_S_2_1_SIDECAR_SHA256",
        {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in laguna_config.LAGUNA_S_2_1_SIDECAR_SHA256
        },
    )


def test_laguna_config_only_directory_is_not_runnable(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_complete_laguna_s_2_1_mlx_4bit_is_runnable_ar_only(
    tmp_path, monkeypatch
):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "AR-only"
    assert result.compatibility["arch_id"] == "laguna-s-2.1-ar"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["supported"] is True
    assert result.compatibility["can_run"] is True
    assert result.compatibility["mtp_supported"] == "no"
    assert result.compatibility["runtime_compatibility"] == "native-ar-only"


def test_complete_laguna_s_2_1_with_v29_provenance_marker_is_runnable(
    tmp_path, monkeypatch
):
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID, LAGUNA_S_2_1_REVISION

    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)
    (tmp_path / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
                "resolved_sha": LAGUNA_S_2_1_REVISION,
                "pulled_at": "2026-11-25T00:00:00Z",
                "engine_version": "2.13.3",
                "files": {"config.json": {"size": 123, "blob_id": "abc"}},
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.laguna_s_2_1_artifacts_complete is True
    assert result.compatibility["tier"] == "AR-only"
    assert result.compatibility["arch_id"] == "laguna-s-2.1-ar"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["supported"] is True
    assert result.compatibility["can_run"] is True
    assert result.compatibility["runtime_compatibility"] == "native-ar-only"


@pytest.mark.parametrize(
    "source_payload",
    [
        {"repo_id": "mlx-community/Laguna-S-2.1-oQ4e", "revision": "deadbeef"},
        {"repo_id": "someone/Laguna-S-2.1-oQ4e", "revision": "8e3f5cad513746264940c1c4195de48d7ea345a5"},
        ["not", "a", "dict"],
    ],
)
def test_laguna_source_marker_rejects_wrong_pin_or_non_dict(
    tmp_path, monkeypatch, source_payload
):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)
    (tmp_path / ".mtplx-source.json").write_text(
        json.dumps(source_payload),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.laguna_s_2_1_artifacts_complete is False
    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_laguna_shard_with_wrong_size_is_not_runnable(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)
    (tmp_path / "model-00013-of-00013.safetensors").write_bytes(b"tampered")

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_laguna_without_poolside_chat_template_is_not_runnable(
    tmp_path, monkeypatch
):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)
    (tmp_path / "chat_template.jinja").unlink()

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


@pytest.mark.parametrize(
    ("filename", "contents"),
    (
        ("tokenizer.json", "not-json"),
        ("chat_template.jinja", "{% if broken %}"),
    ),
)
def test_laguna_with_mutated_pinned_sidecar_is_not_runnable(
    tmp_path, monkeypatch, filename, contents
):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)
    (tmp_path / filename).write_text(contents, encoding="utf-8")

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_non_4bit_laguna_is_not_admitted_by_target_only_gate(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            _laguna_s_2_1_config(
                quantization={"bits": 8, "group_size": 64, "mode": "affine"},
                quantization_config={"bits": 8, "group_size": 64, "mode": "affine"},
            )
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_superseded_pipenetwork_laguna_is_not_admitted(tmp_path, monkeypatch):
    # The pin moved to mlx-community/Laguna-S-2.1-oQ4e; the older uniform-4bit
    # pipenetwork build shares the geometry but not the quantization map, so it
    # is now blocked like any other non-pinned variant even with a fully written
    # (but wrong-hash) artifact set.
    (tmp_path / "config.json").write_text(
        json.dumps(_pipenetwork_laguna_config()),
        encoding="utf-8",
    )
    _write_laguna_s_2_1_artifacts(tmp_path, monkeypatch)

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_laguna_config_with_remote_model_file_is_blocked(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config(model_file="evil.py")),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_wrong_laguna_expert_geometry_is_not_admitted_by_target_only_gate(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(_laguna_s_2_1_config(num_experts=128)),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_wrong_laguna_attention_geometry_is_not_admitted_by_target_only_gate(
    tmp_path,
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            _laguna_s_2_1_config(num_attention_heads_per_layer=[48] * 48)
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert (
        result.compatibility["runtime_compatibility"]
        == "pinned-artifact-integrity-failed"
    )


def test_hf_qwen_mtp_without_runtime_contract_is_family_runnable(monkeypatch):
    from mtplx import artifacts

    calls = []

    def fake_files(repo_id):
        assert repo_id == "Qwen/Qwen3-Next-80B-A3B-Instruct"
        return {
            "config.json",
            "mtp.safetensors",
            "model.safetensors.index.json",
            "model-00001-of-00001.safetensors",
        }, None

    def fake_json(repo_id, filename):
        if filename == "config.json":
            return (
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "mtp_num_hidden_layers": 1,
                },
                "/tmp/config.json",
                None,
            )
        if filename == "model.safetensors.index.json":
            return (
                {
                    "weight_map": {
                        "model.layers.0.input_layernorm.weight": "model-00001-of-00001.safetensors"
                    }
                },
                "/tmp/model.safetensors.index.json",
                None,
            )
        if filename == "mtplx_runtime.json":
            return None, None, "404 Client Error: entry not found"
        raise AssertionError(filename)

    def fake_keys(repo_id, filename):
        calls.append((repo_id, filename))
        return tuple(sorted(EXPECTED_MTP_KEYS)), None

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_files)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)
    monkeypatch.setattr(artifacts, "_remote_safetensors_keys", fake_keys)

    result = inspect_model("Qwen/Qwen3-Next-80B-A3B-Instruct")

    assert result.source == "hf"
    assert result.mtp is not None
    assert result.mtp.metadata_only is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0
    assert calls == [("Qwen/Qwen3-Next-80B-A3B-Instruct", "mtp.safetensors")]


def test_hf_qwen_embedded_mtp_index_is_family_runnable(monkeypatch):
    from mtplx import artifacts

    def fake_files(repo_id):
        assert repo_id == "Qwen/Qwen3.5-4B"
        return {
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00002.safetensors",
            "model.safetensors-00002-of-00002.safetensors",
        }, None

    def fake_json(repo_id, filename):
        if filename == "config.json":
            return (
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "mtp_num_hidden_layers": 1,
                    },
                },
                "/tmp/config.json",
                None,
            )
        if filename == "model.safetensors.index.json":
            return (
                {
                    "metadata": {},
                    "weight_map": {
                        **{key: "model.safetensors-00001-of-00002.safetensors" for key in EXPECTED_MTP_KEYS},
                        "model.language_model.layers.0.mlp.down_proj.weight": "model.safetensors-00001-of-00002.safetensors",
                    },
                },
                "/tmp/model.safetensors.index.json",
                None,
            )
        if filename == "mtplx_runtime.json":
            return None, None, "404 Client Error: entry not found"
        raise AssertionError(filename)

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_files)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)

    result = inspect_model("Qwen/Qwen3.5-4B")

    assert result.source == "hf"
    assert result.mtp is not None
    assert result.mtp.exists is True
    assert result.mtp.metadata_only is True
    assert result.mtp.mtp_file == "model.safetensors.index.json::embedded"
    assert result.mtp.passes_tensor_gate is True
    assert result.compatibility["tier"] == "family-compatible-unverified"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0


def test_qwen_runtime_loader_reads_embedded_mtp_weights(tmp_path):
    from mtplx.mtp_patch import _load_embedded_mtp_weights

    save_file(
        {
            **{key: np.ones((1,), dtype=np.float32) for key in EXPECTED_MTP_KEYS},
            "model.language_model.layers.0.mlp.down_proj.weight": np.ones((1,), dtype=np.float32),
        },
        tmp_path / "model.safetensors",
    )

    weights = _load_embedded_mtp_weights(
        tmp_path,
        {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1},
    )

    assert sorted(weights) == sorted(key.removeprefix("mtp.") for key in EXPECTED_MTP_KEYS)
    assert "fc.weight" in weights


def test_qwen_runtime_loader_reads_bf16_embedded_mtp_weights(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mtplx.mtp_patch import _load_embedded_mtp_weights

    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {
            **{key: mx.ones((1,), dtype=mx.bfloat16) for key in EXPECTED_MTP_KEYS},
            "model.language_model.layers.0.mlp.down_proj.weight": mx.ones(
                (1,), dtype=mx.bfloat16
            ),
        },
    )

    weights = _load_embedded_mtp_weights(
        tmp_path,
        {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1},
    )

    assert sorted(weights) == sorted(key.removeprefix("mtp.") for key in EXPECTED_MTP_KEYS)
    assert weights["fc.weight"].dtype == mx.bfloat16


def test_hf_verified_contract_passes_metadata_gate(monkeypatch):
    from mtplx import artifacts

    def fake_files(_repo_id):
        return {
            "config.json",
            "mtplx_runtime.json",
            "mtp.safetensors",
            "model.safetensors.index.json",
            "model-00001-of-00001.safetensors",
        }, None

    def fake_json(_repo_id, filename):
        if filename == "config.json":
            return (
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "mtp_num_hidden_layers": 1,
                    "mtplx_mtp_quantization": {
                        "prequantized": True,
                        "bits": 4,
                        "group_size": 32,
                        "mode": "affine",
                    },
                },
                "/tmp/config.json",
                None,
            )
        if filename == "model.safetensors.index.json":
            return (
                {
                    "weight_map": {
                        "model.layers.0.input_layernorm.weight": "model-00001-of-00001.safetensors"
                    }
                },
                "/tmp/model.safetensors.index.json",
                None,
            )
        if filename == "mtplx_runtime.json":
            return (
                {
                    "mtplx_version": "0.1.4",
                    "arch_id": "qwen3-next-mtp",
                    "mtp_depth_max": 3,
                    "recommended_profile": "stable",
                    "exactness_baseline": {"phase0h": "smoke", "max_abs_diff": 0.0},
                    "verified_on": {"timestamp": "2026-05-02T00:00:00Z"},
                },
                "/tmp/mtplx_runtime.json",
                None,
            )
        raise AssertionError(filename)

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_files)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_keys",
        lambda _repo_id, _filename: (tuple(sorted(EXPECTED_PREQUANTIZED_MTP_KEYS)), None),
    )

    result = inspect_model("https://huggingface.co/mtplx/example/tree/main")

    assert result.source == "hf"
    assert result.mtp is not None
    assert result.mtp.metadata_only is True
    assert result.mtp.passes_tensor_gate is True
    assert result.compatibility["tier"] == "verified"
    assert result.compatibility["can_run"] is True
    assert result.runtime_contract_path == "/tmp/mtplx_runtime.json"


@pytest.mark.parametrize("has_trunk", [True, False])
def test_hf_qwen_declared_mtp_without_head_distinguishes_trunk(monkeypatch, has_trunk):
    from mtplx import artifacts

    # Nex-N2.5-mini declares one MTP layer but publishes only trunk/vision
    # tensors. Remote shard evidence must not require a local download.
    files = {"config.json", "model.safetensors.index.json"}
    if has_trunk:
        files.add("model-00001-of-00016.safetensors")
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "mtp_num_hidden_layers": 1,
            "num_hidden_layers": 40,
            "hidden_size": 2048,
        },
    }
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _: (files, None))

    def fake_json(_repo_id, filename):
        if filename == "config.json":
            return config, "/tmp/config.json", None
        if filename == "model.safetensors.index.json":
            return (
                {
                    "weight_map": {
                        "model.language_model.layers.39.self_attn.q_proj.weight": "model-00001-of-00016.safetensors"
                    }
                },
                "/tmp/model.safetensors.index.json",
                None,
            )
        assert filename == "mtplx_runtime.json"
        return None, None, "404 Client Error: not found"

    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)
    monkeypatch.setattr(
        artifacts,
        "_hf_model_weight_keys",
        lambda *_: (("model.language_model.layers.39.self_attn.q_proj.weight",), None),
    )

    result = inspect_model("nex-agi/Nex-N2.5-mini")

    assert result.mtp.exists is False
    assert result.compatibility["can_run"] is has_trunk
    assert result.compatibility["mtp_supported"] == "no"
    assert result.compatibility["runtime_compatibility"] == (
        "native-ar-only-missing-mtp" if has_trunk else "missing-model-weights"
    )


def test_hf_llama_without_mtp_is_no_mtp(monkeypatch):
    from mtplx import artifacts

    monkeypatch.setattr(
        artifacts,
        "_hf_list_repo_files",
        lambda _repo_id: ({"config.json", "model.safetensors.index.json"}, None),
    )

    def fake_json(_repo_id, filename):
        if filename == "config.json":
            return (
                {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
                "/tmp/config.json",
                None,
            )
        if filename == "model.safetensors.index.json":
            return (
                {"weight_map": {"model.layers.0.self_attn.q_proj.weight": "model.safetensors"}},
                "/tmp/model.safetensors.index.json",
                None,
            )
        if filename == "mtplx_runtime.json":
            return None, None, "404 Client Error: not found"
        raise AssertionError(filename)

    monkeypatch.setattr(artifacts, "_hf_download_json", fake_json)

    result = inspect_model("https://huggingface.co/meta-llama/Llama-3.2-1B")

    assert result.source == "hf"
    assert result.compatibility["tier"] == "no-MTP"
    assert result.compatibility["exit_code"] == 2


def test_gemma4_pair_bundle_root_is_runnable_from_remote_file_listing():
    """Issue #16: the HF preflight refused the official Gemma 4 repos.

    A complete assistant-pair bundle has no MTP tensors of its own and
    no root config.json; the bundle root is recognizable by weights
    under both target/ and assistant/. The compatibility gate must
    treat that as the runnable artifact, exactly like the app does.
    """
    from mtplx.artifacts import ModelInspection
    from mtplx.backends.registry import compatibility_for_inspection

    inspection = ModelInspection(
        model_dir="hf://Youssofal/Gemma4-MTPLX-Optimized-Speed",
        config_exists=True,
        architecture="Gemma4ForConditionalGeneration",
        model_type="gemma4",
        mtp_num_hidden_layers=0,
        hidden_size=None,
        num_hidden_layers=None,
        vocab_size=None,
        source="huggingface",
        model_files=(
            "assistant/model.safetensors",
            "target/model-00001-of-00004.safetensors",
        ),
    )

    verdict = compatibility_for_inspection(inspection)

    assert verdict.can_run is True
    assert verdict.exit_code == 0
    assert verdict.arch_id == "gemma4-assistant-mtp"
    assert verdict.runtime_compatibility == "assistant-pair-native"


def test_gemma4_target_subfolder_alone_serves_ar_with_bundle_guidance():
    # 2026-08-26 (founder): the target trunk loads through the bundled
    # mlx-lm gemma4 module, so a lone target folder serves autoregressive
    # (MTP unavailable) while the verdict still points at the assistant-pair
    # bundle root for full speculative speed.
    from mtplx.artifacts import ModelInspection
    from mtplx.backends.registry import compatibility_for_inspection

    inspection = ModelInspection(
        model_dir="hf://someone/gemma4-target-only",
        config_exists=True,
        architecture="Gemma4ForConditionalGeneration",
        model_type="gemma4",
        mtp_num_hidden_layers=0,
        hidden_size=None,
        num_hidden_layers=None,
        vocab_size=None,
        source="huggingface",
        model_files=("model-00001-of-00004.safetensors",),
    )

    verdict = compatibility_for_inspection(inspection)

    assert verdict.can_run is True
    assert verdict.runtime_compatibility == "native-ar-only-mtp-unsupported"
    assert "bundle root" in verdict.message


def test_mlx_lm_loadable_family_without_mtp_serves_ar(tmp_path):
    # 2026-08-26 (founder): any trunk this build can construct runs — MTP
    # is an accelerator, never a load requirement. An mlx-lm-loadable
    # family with no MTP head serves autoregressive at exit 0.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["SmolLM3ForCausalLM"],
                "model_type": "smollm3",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["tier"] == "AR-only"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["exit_code"] == 0
    assert (
        result.compatibility["runtime_compatibility"]
        == "native-ar-only-missing-mtp"
    )
    assert "MTP unavailable" in result.compatibility["message"]


def test_unknown_family_without_any_implementation_refuses_honestly(tmp_path):
    # A model_type nothing in this build implements is a capability gap and
    # says so — never "Model has no MTP head" (that message was a lie for
    # models that ship one) and never a verification excuse.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["TotallyNovelForCausalLM"],
                "model_type": "totally_novel_arch",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert "No MLX implementation" in result.compatibility["message"]
    assert "capability gap" in result.compatibility["message"]
    assert "MTP-equipped" not in result.compatibility["message"]


def test_qwen4_flash_next_family_is_recognized(tmp_path):
    # The real T-0 strings (config landed 2026-08-26 15:00 UTC) resolve to
    # the qwen4-next catalog row even without MTP markers — recognition is
    # not can_run, and a trunk-only checkpoint still belongs to the family.
    # With the in-tree backend shipped, the trunk is constructable: AR-only.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "model_type": "qwen4_exp",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "qwen4-next"
    assert result.compatibility["recognized"] is True
    assert result.compatibility["can_run"] is True
    assert "autoregressive" in result.compatibility["message"]


def test_qwen4_speculative_predrop_names_are_not_swallowed(tmp_path):
    # #268 family-collision law: the speculative pre-drop names
    # (qwen3_8_flash_next and friends) were purged from the catalog and must
    # never be swallowed into the qwen4-next family — or any other.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_8FlashNextForConditionalGeneration"],
                "model_type": "qwen3_8_flash_next",
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] is None
    assert result.compatibility["tier"] == "incompatible-architecture"
    assert result.compatibility["can_run"] is False


def test_auto_map_is_ignored_when_trunk_is_constructable(tmp_path):
    # MTPLX never executes repository code, so declared custom classes are
    # irrelevant when this build ships its own implementation and a fast
    # tokenizer is present — auto_map alone must not refuse the checkpoint.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "auto_map": {"AutoModelForCausalLM": "modeling_x.CustomModel"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is True


def test_auto_map_without_native_implementation_still_refuses(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["TotallyNovelForCausalLM"],
                "model_type": "totally_novel_arch",
                "auto_map": {"AutoModelForCausalLM": "modeling_x.CustomModel"},
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.ones((1,), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False
    assert "auto_map" in result.compatibility["message"]


def test_user_promoted_contract_runs_as_unverified_label(monkeypatch, tmp_path):
    # The published Optimized Quality shape (#98): a human promoted the
    # artifact at publish time. Verification is a label, never a load
    # gate, so the model must stay runnable.
    import json as _json

    from mtplx import artifacts
    from mtplx.artifacts import MTPInspection

    (tmp_path / "config.json").write_text(
        _json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "mtp_num_hidden_layers": 1,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        artifacts,
        "inspect_mtp_tensors",
        lambda *_args, **_kwargs: MTPInspection(
            mtp_file=str(tmp_path / "mtp.safetensors"),
            exists=True,
            tensor_count=15,
            missing_expected_keys=(),
        ),
    )
    _write_runtime_contract(
        tmp_path,
        exactness_baseline={"status": "candidate-promoted-by-user-decision"},
    )

    result = inspect_model(tmp_path)

    compatibility = result.compatibility
    assert compatibility["tier"] == "architecture-compatible-but-unverified"
    assert compatibility["can_run"] is True
    assert compatibility["unsafe_force_required"] is False
    assert compatibility["runtime_compatibility"] == "runtime-contract-unverified"
    assert "runs as unverified" in compatibility["message"]


def test_pull_refreshes_when_remote_index_changed(monkeypatch, tmp_path):
    # An explicit pull must sync repo deltas (restored vision towers)
    # even when the local copy passes the completeness check.
    import json as _json

    from mtplx import hf_loader

    local = tmp_path / "model"
    local.mkdir()
    (local / "model.safetensors.index.json").write_text(
        _json.dumps({"weight_map": {"a": "model.safetensors"}}), encoding="utf-8"
    )

    remote_same = tmp_path / "remote_same.json"
    remote_same.write_bytes((local / "model.safetensors.index.json").read_bytes())
    remote_changed = tmp_path / "remote_changed.json"
    remote_changed.write_text(
        _json.dumps({"weight_map": {"a": "model.safetensors", "vision_tower.x": "model-vision.safetensors"}}),
        encoding="utf-8",
    )

    def fake_download(repo_id, filename, revision=None, token=None):
        return str(fake_download.target)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    fake_download.target = remote_same
    assert hf_loader._local_matches_remote_index(local, "org/repo", None) is True

    fake_download.target = remote_changed
    assert hf_loader._local_matches_remote_index(local, "org/repo", None) is False

    def broken_download(repo_id, filename, revision=None, token=None):
        raise RuntimeError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", broken_download)
    assert hf_loader._local_matches_remote_index(local, "org/repo", None) is True


class _FakeHubResponse:
    def __init__(self, headers: dict, remote_content: bytes):
        range_header = headers.get("Range")
        if range_header:
            offset = int(range_header.split("=")[1].rstrip("-"))
            self.payload = remote_content[offset:]
            self.status_code = 206
        else:
            self.payload = remote_content
            self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size):
        yield self.payload


def _run_download_repo_file(monkeypatch, destination, remote_content: bytes, filename: str):
    from mtplx import hf_loader

    seen_headers: list[dict] = []

    def fake_stream(session, url, headers):
        seen_headers.append(dict(headers))
        return _FakeHubResponse(headers, remote_content)

    monkeypatch.setattr(hf_loader, "_open_hub_stream", fake_stream)
    repo_file = hf_loader.RepoFile(path=filename, size_bytes=len(remote_content))
    hf_loader._download_repo_file(
        repo_file,
        repo_id="org/repo",
        revision=None,
        destination=destination,
        session=None,
        hf_hub_url=lambda repo_id, filename, revision=None: "https://example.invalid/f",
        build_hf_headers=lambda token=None: {},
        hf_raise_for_status=lambda response: None,
        callback=None,
        total_bytes=None,
        started_at=0.0,
        progress_interval_s=3600.0,
        last_emit_at=0.0,
        last_emit_size=0,
    )
    return seen_headers


def test_download_repo_file_discards_stale_complete_file(monkeypatch, tmp_path):
    # A file that changed upstream (a repaired index/config gaining vision
    # entries, issue #263) must be re-fetched from scratch. Range-resuming
    # from the stale *complete* local copy appends the remote tail onto old
    # content and corrupts the JSON — the upgrade rehearsal caught exactly
    # this, leaving the local model unloadable.
    old_content = b'{"old": true}' + b" " * 8
    new_content = b'{"new": true, "vision": "restored"}' + b" " * 32
    destination = tmp_path / "model"
    destination.mkdir()
    (destination / "config.json").write_bytes(old_content)

    seen = _run_download_repo_file(monkeypatch, destination, new_content, "config.json")

    assert (destination / "config.json").read_bytes() == new_content
    assert all("Range" not in headers for headers in seen)
    assert not (destination / "config.json.incomplete").exists()


def test_download_repo_file_still_resumes_incomplete_partial(monkeypatch, tmp_path):
    # Genuine interrupted downloads (*.incomplete staging files) must keep
    # their byte-range resume.
    new_content = b'{"new": true, "vision": "restored"}' + b" " * 32
    destination = tmp_path / "model"
    destination.mkdir()
    (destination / "config.json.incomplete").write_bytes(new_content[:11])

    seen = _run_download_repo_file(monkeypatch, destination, new_content, "config.json")

    assert (destination / "config.json").read_bytes() == new_content
    assert any(headers.get("Range") == "bytes=11-" for headers in seen)
    assert not (destination / "config.json.incomplete").exists()


def test_served_public_ids_resolve_to_first_party_repos():
    """The exact ids /v1/models advertises must resolve for serve/run/pull.

    Explicit first-party ids only (contract-match-only stance, #57):
    anything that is not a known public id or two-part repo stays None.
    """
    from mtplx.artifacts import _hf_repo_id_from_ref
    from mtplx.profiles import (
        OPTIMIZED_SPEED_V1_HF_MODEL_ID,
        OPTIMIZED_SPEED_V2_HF_MODEL_ID,
        QUALITY_HF_MODEL_ID,
        QWEN35_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
        QWEN36_35B_OPTIMIZED_SPEED_HF_MODEL_ID,
    )

    assert (
        _hf_repo_id_from_ref("mtplx-qwen36-27b-optimized-speed-v2")
        == OPTIMIZED_SPEED_V2_HF_MODEL_ID
    )
    assert (
        _hf_repo_id_from_ref("mtplx-qwen36-27b-optimized-speed")
        == OPTIMIZED_SPEED_V1_HF_MODEL_ID
    )
    assert (
        _hf_repo_id_from_ref("MTPLX-Qwen36-27B-Optimized-Speed")
        == OPTIMIZED_SPEED_V1_HF_MODEL_ID
    )
    assert _hf_repo_id_from_ref("mtplx-qwen36-27b-optimized-quality") == QUALITY_HF_MODEL_ID
    assert (
        _hf_repo_id_from_ref("mtplx-qwen35-9b-optimized-speed")
        == QWEN35_9B_OPTIMIZED_SPEED_HF_MODEL_ID
    )
    assert (
        _hf_repo_id_from_ref("mtplx-qwen36-35b-a3b-optimized-speed")
        == QWEN36_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    )
    assert _hf_repo_id_from_ref("mtplx-qwopus-madeup-id") is None
    assert _hf_repo_id_from_ref("some-random-model-name") is None


def test_official_catalog_ids_aliases_and_served_public_ids_resolve():
    from pathlib import Path as _Path

    from mtplx.artifacts import _hf_repo_id_from_ref
    from mtplx.default_models import public_model_id_for_ref
    from mtplx.model_catalog import OFFICIAL_CATALOG
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID

    for entry in OFFICIAL_CATALOG:
        assert _hf_repo_id_from_ref(entry.id) == entry.hf_model_id
        assert _hf_repo_id_from_ref(entry.hf_model_id) == entry.hf_model_id
        assert _hf_repo_id_from_ref(entry.hf_model_id.lower()) == entry.hf_model_id
        assert _hf_repo_id_from_ref(_Path(entry.hf_model_id).name) == entry.hf_model_id
        served_id = public_model_id_for_ref(entry.hf_model_id)
        assert _hf_repo_id_from_ref(served_id) == entry.hf_model_id
        for alias in entry.aliases:
            assert _hf_repo_id_from_ref(alias) == entry.hf_model_id
            assert _hf_repo_id_from_ref(alias.lower()) == entry.hf_model_id

    extra_served_expected = {
        "mtplx-inkling-2-mini-bare-speed": "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        "mtplx-inkling-2-mini-optimized-speed": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
        "mtplx-inkling-2-mini-optimized-quality": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        "mtplx-inkling-2-mini-bare-speed-fp16": "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
        "mtplx-inkling-2-mini-optimized-speed-fp16": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-FP16",
        "mtplx-inkling-2-mini-optimized-quality-fp16": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
        "mtplx-gemma4-31b-assistant-mtp": "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        "mtplx-gemma4-optimized-speed": "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        "mtplx/gemma4-mtplx-optimized-speed": "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        "mtplx-laguna-s-2-1-4bit": LAGUNA_S_2_1_REPO_ID,
        "mtplx-laguna-s21": LAGUNA_S_2_1_REPO_ID,
        "mtplx-qwen35-4b-optimized-speed-v2": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        "mtplx-qwen35-4b-speed-v2": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        "Qwen3.5-4B-MTPLX-Optimized-Speed-V2": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        "qwen3.5-4b-mtplx-optimized-speed-v2": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        "mtplx-qwen35-4b-optimized-speed": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
        "mtplx-qwen35-4b-optimized-quality": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality",
        "mtplx-qwen35-4b-speed": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
    }
    for alias, expected_repo in extra_served_expected.items():
        assert _hf_repo_id_from_ref(alias) == expected_repo
        assert _hf_repo_id_from_ref(alias.upper()) == expected_repo

    # Local path forms must never resolve as remote HF repos.
    for local_ref in (
        "/tmp/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
        "./Qwen3.6-27B-MTPLX-Optimized-Quality",
        "./inkling2-mini-bare-speed",
        "~/models/qwen38-27b-optimized-speed",
        "models/laguna-s21-oq4e",
        "foo/bar/qwen38-27b-optimized-speed",
    ):
        assert _hf_repo_id_from_ref(local_ref) is None

    # Third-party repos sharing a catalog basename must stay intact, and derivatives stay None.
    assert _hf_repo_id_from_ref("alice/Laguna-S-2.1-oQ4e") == "alice/Laguna-S-2.1-oQ4e"
    assert _hf_repo_id_from_ref("alice/Inkling-2-Mini-MTPLX-Bare-Speed") == "alice/Inkling-2-Mini-MTPLX-Bare-Speed"
    assert _hf_repo_id_from_ref("alice/Qwen3.8-27B-MTPLX-Optimized-Speed") == "alice/Qwen3.8-27B-MTPLX-Optimized-Speed"
    assert _hf_repo_id_from_ref("alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2") == "alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
    assert _hf_repo_id_from_ref("Qwen3.5-4B-MTPLX-Optimized-Speed-V2-6bit") is None
    assert _hf_repo_id_from_ref("Inkling-2-Mini-MTPLX-Bare-Speed-V2") is None


def test_lfm2_moe_trunk_serves_target_only_ar(tmp_path):
    """LFM2.5 (no MTP head by design) runs AR through the mlx-lm loader."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Lfm2MoeForCausalLM"],
                "model_type": "lfm2_moe",
                "quantization": {"group_size": 64, "bits": 8},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "lfm2-moe-ar"
    assert result.compatibility["runtime_compatibility"] == "native-ar-only"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "mlx_lm_ar"


def test_iquestcoder_trunk_serves_target_only_ar(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["IQuestCoderForCausalLM"],
                "model_type": "iquestcoder",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "iquestcoder-ar"
    assert result.compatibility["runtime_compatibility"] == "native-ar-only"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "mlx_lm_ar"


def test_plain_llama_trunk_serves_target_only_ar(tmp_path):
    """G9v3 / MiniCPM5-class checkpoints: bare LlamaForCausalLM, no MTP head."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "quantization": {"group_size": 64, "bits": 4},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["arch_id"] == "llama-ar"
    assert result.compatibility["runtime_compatibility"] == "native-ar-only"
    assert result.compatibility["can_run"] is True
    assert result.compatibility["recommended_backend"] == "mlx_lm_ar"


def test_unsupported_quant_bits_refuse_cleanly(tmp_path):
    """A 1-bit export cannot construct QuantizedLinear on this mlx build."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "quantization": {"group_size": 128, "bits": 1},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["runtime_compatibility"] == "unsupported-quant-bits"
    assert result.compatibility["can_run"] is False
    assert "1-bit" in result.compatibility["message"]
    assert "supported widths" in result.compatibility["message"]


def test_lfm2_moe_without_trunk_weights_still_refuses(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Lfm2MoeForCausalLM"],
                "model_type": "lfm2_moe",
            }
        ),
        encoding="utf-8",
    )

    result = inspect_model(tmp_path)

    assert result.compatibility["can_run"] is False


def test_remote_code_checkpoints_refuse_cleanly(tmp_path):
    """auto_map custom code refuses loudly; MTPLX never runs repo code."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["IQuestCoderForCausalLM"],
                "model_type": "iquestcoder",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"auto_map": {"AutoTokenizer": ["tokenization_iquest.IQuestTokenizer", None]}}
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)

    result = inspect_model(tmp_path)

    assert result.compatibility["runtime_compatibility"] == "trust-remote-code-required"
    assert result.compatibility["can_run"] is False
    assert "trust_remote_code" in result.compatibility["message"]


def test_public_model_id_alias_tables_agree():
    """Every public model id must resolve, by id and by HF folder basename.

    Three hand-maintained alias tables carry these pairs (mtplx/artifacts.py,
    mtplx/model_catalog.py, mtplx/commands/public.py). They drifted once: the
    Flash-Next rows were missing from artifacts.py, so the release notes' own
    `mtplx pull mtplx-flash-next-bare-speed` died with "pull requires a Hugging
    Face repo id or URL" and `serve --model mtplx-flash-next-bare-speed` raised
    FileNotFoundError. Enumerating from mtplx.profiles (rather than listing the
    ids here) means a newly added public id joins this test automatically.
    """

    from pathlib import Path as _Path

    from mtplx import profiles
    from mtplx.hf_loader import repo_id_from_model_ref

    public_id_names = sorted(
        name for name in dir(profiles) if name.endswith("_PUBLIC_MODEL_ID")
    )
    assert public_id_names, "no public model ids exported by mtplx.profiles"

    checked = set()
    for name in public_id_names:
        hf_name = name.replace("_PUBLIC_MODEL_ID", "_HF_MODEL_ID")
        assert hasattr(profiles, hf_name), f"{name} has no {hf_name} pair"
        public_id = getattr(profiles, name)
        hf_repo_id = getattr(profiles, hf_name)

        assert (
            repo_id_from_model_ref(public_id) == hf_repo_id
        ), f"{name} ({public_id!r}) does not resolve to {hf_repo_id!r}"
        basename = _Path(hf_repo_id).name
        assert (
            repo_id_from_model_ref(basename) == hf_repo_id
        ), f"HF basename {basename!r} does not resolve to {hf_repo_id!r}"
        checked.add(public_id)

    # The two ids the 2.10.0 release notes tell users to pull by name.
    assert {
        "mtplx-flash-next-bare-speed",
        "mtplx-flash-next-optimized-speed",
    } <= checked


# ---------------------------------------------------------------------------
# download accounting: leftovers are reported, never counted, never "partial"


def _write_bytes(path, count: int, fill: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fill * count)


def test_manifest_bytes_ignore_leftovers_and_stale_bytes_report_them(tmp_path):
    from mtplx import hf_loader

    dest = tmp_path / "model"
    _write_bytes(dest / "config.json", 100)
    _write_bytes(dest / "model-00001-of-00002.safetensors.incomplete", 40)
    _write_bytes(dest / "model-00002-of-00002.safetensors.incomplete", 999)
    _write_bytes(dest / ".cache" / "huggingface" / "download" / "abc.incomplete", 5000)
    _write_bytes(dest / "model-00007-of-00039.safetensors.incomplete", 700)
    manifest = [
        hf_loader.RepoFile("config.json", 100),
        hf_loader.RepoFile("model-00001-of-00002.safetensors", 60),
        hf_loader.RepoFile("model-00002-of-00002.safetensors", 60),
    ]

    assert hf_loader.manifest_bytes_on_disk(dest, manifest) == 100 + 40 + 60
    assert hf_loader.stale_transient_bytes(dest, manifest) == (5700, 2)
    assert hf_loader.directory_size_bytes(dest) == 100 + 40 + 999 + 5000 + 700
    assert hf_loader.stale_transient_bytes(tmp_path / "missing", manifest) == (0, 0)
    assert hf_loader._model_bytes_without_transients(dest) == 100


def test_cached_model_complete_ignores_stale_partials(tmp_path):
    # Only a partial whose final file has not landed, of a file the weight
    # index needs, is an interrupted transfer. Stray markers made a
    # byte-complete folder "partial" forever: Retry re-fetched nothing and
    # reached the same verdict.
    import json as _json

    from mtplx import hf_loader

    model = tmp_path / "model"
    _write_bytes(model / "config.json", 10)
    (model / "model.safetensors.index.json").write_text(
        _json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    _write_bytes(model / "model-00001-of-00002.safetensors", 5)
    _write_bytes(model / "model-00002-of-00002.safetensors", 5)
    _write_bytes(model / "model-00002-of-00002.safetensors.incomplete", 3)
    _write_bytes(model / "model-00001-of-00039.safetensors.incomplete", 3)
    _write_bytes(model / ".cache" / "huggingface" / "download" / "x.incomplete", 3)
    assert hf_loader.cached_model_is_complete(model)

    (model / "model-00002-of-00002.safetensors").unlink()
    assert not hf_loader.cached_model_is_complete(model)

    single = tmp_path / "single"
    _write_bytes(single / "config.json", 10)
    _write_bytes(single / "model.safetensors", 50)
    _write_bytes(single / "model-00001-of-00039.safetensors.incomplete", 3)
    assert hf_loader.cached_model_is_complete(single)
    (single / "model.safetensors").rename(single / "model.safetensors.incomplete")
    assert not hf_loader.cached_model_is_complete(single)


class _FakeSibling:
    def __init__(self, rfilename: str, size: int):
        self.rfilename = rfilename
        self.size = size
        self.blob_id = f"blob-{rfilename}"


class _FakeModelInfo:
    def __init__(self, siblings, sha: str = "abc123"):
        self.siblings = siblings
        self.sha = sha


def _install_fake_hub(monkeypatch, files: dict[str, bytes]) -> None:
    from mtplx import hf_loader

    class _FakeApi:
        def __init__(self, *args, **kwargs):
            pass

        def model_info(self, repo_id, revision=None, files_metadata=True, token=None):
            return _FakeModelInfo([_FakeSibling(name, len(content)) for name, content in files.items()])

    def fake_runtime():
        return (
            _FakeApi,
            lambda repo_id, filename, revision=None: f"https://example.invalid/{filename}",
            lambda: None,
            lambda token=None: {},
            lambda response: None,
        )

    def fake_stream(session, url, headers):
        return _FakeHubResponse(headers, files[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(hf_loader, "_hub_runtime", fake_runtime)
    monkeypatch.setattr(hf_loader, "_open_hub_stream", fake_stream)
    monkeypatch.setattr(
        hf_loader,
        "_query_repo_snapshot",
        lambda repo_id, revision=None: (
            "abc123",
            {name: {"size": len(content), "blob_id": f"blob-{name}"} for name, content in files.items()},
        ),
    )
    monkeypatch.setattr(hf_loader, "hf_token_for_download", lambda: False)


_TINY_REPO_FILES = {
    "config.json": b'{"model_type": "toy"}',
    "tokenizer.json": b"{}",
    "model.safetensors": b"w" * 3000,
}


def test_pull_reports_leftovers_and_finishes_complete_despite_them(monkeypatch, tmp_path):
    from mtplx import hf_loader

    _install_fake_hub(monkeypatch, _TINY_REPO_FILES)
    cache = tmp_path / "cache"
    dest = cache / "org--tiny"
    _write_bytes(dest / ".cache" / "huggingface" / "download" / "old.incomplete", 20_000)
    _write_bytes(dest / "model-00001-of-00039.safetensors.incomplete", 8_000)
    events: list[dict] = []

    result = hf_loader.pull_model(
        "org/tiny", cache_dir=cache, progress_callback=events.append, progress_interval_s=0.0
    )

    total = sum(len(content) for content in _TINY_REPO_FILES.values())
    assert events[0]["event"] == "start"
    assert events[0]["size_bytes"] == 0
    assert events[0]["total_bytes"] == total
    assert events[0]["stale_bytes"] == 28_000
    assert events[0]["stale_files"] == 2
    assert events[0]["disk_bytes"] == 28_000
    progress = [event for event in events if event["event"] == "progress"]
    assert progress
    assert all(0 <= event["size_bytes"] <= total == event["total_bytes"] for event in progress)
    complete = events[-1]
    assert complete["event"] == "complete"
    assert complete["size_bytes"] == total == complete["total_bytes"]
    assert complete["stale_bytes"] == 28_000
    assert complete["stale_files"] == 2
    assert complete["disk_bytes"] > total
    assert result["size_bytes"] == total
    assert result["stale_bytes"] == 28_000
    assert result["resumed_existing"] is False
    assert result["reused_existing"] is False
    assert (dest / "model.safetensors").read_bytes() == _TINY_REPO_FILES["model.safetensors"]
    # The stray partial next to the weights does not make the model "partial".
    assert hf_loader.cached_model_is_complete(dest)


def test_pull_reuse_reports_the_models_bytes_not_the_folders(monkeypatch, tmp_path):
    from mtplx import hf_loader

    _install_fake_hub(monkeypatch, _TINY_REPO_FILES)
    cache = tmp_path / "cache"
    dest = cache / "org--tiny"
    for name, content in _TINY_REPO_FILES.items():
        _write_bytes(dest / name, len(content))
    hf_loader._write_source_marker(
        dest,
        repo_id="org/tiny",
        revision=None,
        resolved_sha="abc123",
        files={name: {"size": len(content), "blob_id": f"blob-{name}"} for name, content in _TINY_REPO_FILES.items()},
    )
    _write_bytes(dest / ".cache" / "huggingface" / "download" / "old.incomplete", 20_000)
    events: list[dict] = []

    result = hf_loader.pull_model("org/tiny", cache_dir=cache, progress_callback=events.append)

    total = sum(len(content) for content in _TINY_REPO_FILES.values())
    assert result["reused_existing"] is True
    assert [event["event"] for event in events] == ["complete"]
    assert events[0]["size_bytes"] == total == events[0]["total_bytes"]
    assert events[0]["stale_bytes"] == 20_000
    assert events[0]["disk_bytes"] >= total + 20_000
    assert result["size_bytes"] == total
    assert result["stale_bytes"] == 20_000


def test_inspect_reports_vision_capability_from_metadata(tmp_path):
    """Capable needs vision_config, a complete vision tower (not a stub), and processor metadata."""

    config = {
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text", "hidden_size": 8},
        "vision_config": {"patch_size": 16, "depth": 2},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # 1) A 2-tensor stub is NEVER vision-capable, even with preprocessor_config.json.
    stub_weight_map = {
        "language_model.model.embed_tokens.weight": "model.safetensors",
        "vision_tower.merger.linear_fc2.weight": "model.safetensors",
        "vision_tower.patch_embed.proj.weight": "model.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": stub_weight_map}), encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    stub_vision = inspect_model(tmp_path).to_dict()["vision"]
    assert stub_vision["declared"] is True
    assert stub_vision["tower_tensors"] == 2
    assert stub_vision["preprocessor_config"] is True
    assert stub_vision["capable"] is False
    (tmp_path / "preprocessor_config.json").unlink()

    # 2) Full expected vision tower without processor/preprocessor is still not capable.
    from mtplx import artifacts

    expected_keys, _ = artifacts._expected_vision_tower_keys(
        config, ("vision_tower.patch_embed.proj.weight",)
    )
    full_weight_map = {
        "language_model.model.embed_tokens.weight": "model.safetensors",
        **{k: "model.safetensors" for k in sorted(expected_keys)},
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": full_weight_map}), encoding="utf-8"
    )
    vision = inspect_model(tmp_path).to_dict()["vision"]
    assert vision["declared"] is True
    assert vision["tower_tensors"] == len(expected_keys)
    assert vision["preprocessor_config"] is False
    assert vision["capable"] is False

    # Newer releases (Inkling 2 Mini) keep the image processor's settings in
    # processor_config.json; either file completes the vision path.
    (tmp_path / "processor_config.json").write_text("{}", encoding="utf-8")
    assert inspect_model(tmp_path).to_dict()["vision"]["capable"] is True
    (tmp_path / "processor_config.json").unlink()

    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert inspect_model(tmp_path).to_dict()["vision"]["capable"] is True

    # A pack that lost its tower tensors is not capable, whatever config says.
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.embed_tokens.weight": "x"}}),
        encoding="utf-8",
    )
    stripped = inspect_model(tmp_path).to_dict()["vision"]
    assert stripped["declared"] is True and stripped["capable"] is False


def test_hf_fetch_prefix_strips_auth_on_cross_origin_redirect_and_caps_bytes(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from mtplx import artifacts

    seen_cdn_auth: list[str | None] = []
    huge_payload = b"X" * 100_000

    class _CdnHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            return

        def do_GET(self):
            seen_cdn_auth.append(self.headers.get("Authorization"))
            # Deliberately ignore Range and return 200 OK with 100 KB payload.
            self.send_response(200)
            self.send_header("Content-Length", str(len(huge_payload)))
            self.end_headers()
            self.wfile.write(huge_payload)

    cdn_srv = ThreadingHTTPServer(("127.0.0.1", 0), _CdnHandler)
    cdn_port = cdn_srv.server_address[1]
    cdn_thread = threading.Thread(target=cdn_srv.serve_forever, daemon=True)
    cdn_thread.start()

    seen_hub_auth: list[str | None] = []

    class _HubHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            return

        def do_GET(self):
            seen_hub_auth.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{cdn_port}/blob")
            self.end_headers()

    hub_srv = ThreadingHTTPServer(("127.0.0.1", 0), _HubHandler)
    hub_port = hub_srv.server_address[1]
    hub_thread = threading.Thread(target=hub_srv.serve_forever, daemon=True)
    hub_thread.start()

    try:
        monkeypatch.setattr(artifacts, "_hf_token", lambda: "hf_secret_token")
        monkeypatch.setattr(
            artifacts,
            "_hf_url",
            lambda _repo, _fn, **_kw: f"http://127.0.0.1:{hub_port}/file",
        )
        data = artifacts._hf_fetch_prefix("owner/repo", "model.safetensors", end=31)
        assert len(data) == 32
        assert data == b"X" * 32
        assert seen_hub_auth == ["Bearer hf_secret_token"]
        assert seen_cdn_auth == [None], "Authorization leaked across cross-origin redirect!"
    finally:
        hub_srv.shutdown()
        hub_srv.server_close()
        cdn_srv.shutdown()
        cdn_srv.server_close()
        hub_thread.join(timeout=5)
        cdn_thread.join(timeout=5)


def test_inspect_hf_inkling2_loop_repo_passes_verified_gate_offline(monkeypatch):
    from mtplx import artifacts
    from mtplx.models.inkling.layout import draft_keys

    repo_id = "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
    remote_files = [
        ".gitattributes",
        "README.md",
        "chat_template.jinja",
        "config.json",
        "hf_quant_config.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model.safetensors.index.json",
        "mtp.safetensors",
        "mtplx_runtime.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    config = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "mtp_config": {"num_hidden_layers": 2},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "vocab_size": 151936,
        },
    }
    runtime_contract = {
        "mtplx_version": "2.13.3",
        "arch_id": "inkling2-loop",
        "mtp_depth_max": 3,
        "recommended_profile": "turbo",
        "exactness_baseline": {"status": "passed", "greedy_match": True},
        "verified_on": {"platform": "apple-silicon"},
    }

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (remote_files, None))

    def fake_download_json(_repo, filename, **_kw):
        if filename == "config.json":
            return config, "/cache/config.json", None
        if filename == "mtplx_runtime.json":
            return runtime_contract, "/cache/mtplx_runtime.json", None
        return None, None, "404 Not Found"

    monkeypatch.setattr(artifacts, "_hf_download_json", fake_download_json)
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_keys",
        lambda _r, _f: (tuple(sorted(draft_keys(2))), None),
    )

    insp = inspect_model(repo_id)
    assert insp.model_type == "inkling2_loop_text"
    assert insp.model_files == (
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
    )
    assert "mtplx_runtime.json" in insp.repo_files
    assert "hf_quant_config.json" in insp.repo_files
    assert "mtp.safetensors" in insp.repo_files

    compat = insp.compatibility
    assert compat["tier"] == "verified"
    assert compat["can_run"] is True
    assert compat["exit_code"] == 0
    assert compat["unsafe_force_required"] is False


def test_inkling2_loop_text_is_recognized_as_intree_constructable():
    from mtplx.artifacts import ModelInspection
    from mtplx.backends.registry import _native_construction_path

    insp = ModelInspection(
        model_dir="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        source="hf",
        config_exists=True,
        architecture="Inkling2LoopForConditionalGeneration",
        model_type="inkling2_loop_text",
        mtp_num_hidden_layers=2,
        hidden_size=2048,
        num_hidden_layers=16,
        vocab_size=151936,
        model_files=("model-00001-of-00004.safetensors",),
        repo_files=("model-00001-of-00004.safetensors", "tokenizer.json"),
    )
    path = _native_construction_path(insp)
    assert path is not None and "inkling2_loop_text" in path


def test_hf_repo_id_from_ref_local_precedence_url_canonicalization_and_third_party_isolation(
    tmp_path: Path, monkeypatch
):
    from mtplx.artifacts import _hf_repo_id_from_ref

    # Third-party repos whose name matches an official alias must NEVER be hijacked.
    assert _hf_repo_id_from_ref("alice/mtplx-laguna-s-2-1-4bit") == "alice/mtplx-laguna-s-2-1-4bit"
    assert (
        _hf_repo_id_from_ref("https://huggingface.co/alice/mtplx-laguna-s-2-1-4bit")
        == "alice/mtplx-laguna-s-2-1-4bit"
    )

    # Official HF URLs canonicalize to exact catalog case.
    assert (
        _hf_repo_id_from_ref(
            "https://huggingface.co/youssofal/gemma4-mtplx-optimized-speed/tree/main"
        )
        == "Youssofal/Gemma4-MTPLX-Optimized-Speed"
    )

    # Local folders in CWD take precedence over alias lookup (even bare or owner/repo-shaped).
    (tmp_path / "mtplx-laguna-s-2-1-4bit").mkdir()
    (tmp_path / "mtplx" / "gemma4-mtplx-optimized-speed").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert _hf_repo_id_from_ref("mtplx-laguna-s-2-1-4bit") is None
    assert _hf_repo_id_from_ref("mtplx/gemma4-mtplx-optimized-speed") is None


def test_local_laguna_source_marker_rejects_mismatched_resolved_sha(tmp_path: Path, monkeypatch):
    from mtplx import artifacts
    from mtplx.models.laguna_config import (
        LAGUNA_S_2_1_REPO_ID,
        LAGUNA_S_2_1_REVISION,
        LAGUNA_S_2_1_WEIGHT_SHARDS,
    )

    monkeypatch.setattr(artifacts, "laguna_s_2_1_artifact_integrity_errors", lambda _p: ())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    f"layer.{idx}": shard
                    for idx, shard in enumerate(LAGUNA_S_2_1_WEIGHT_SHARDS)
                }
            }
        ),
        encoding="utf-8",
    )

    # Mismatched resolved_sha must fail even if repo_id and revision match.
    (tmp_path / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
                "resolved_sha": "f" * 40,
            }
        ),
        encoding="utf-8",
    )
    assert artifacts._local_laguna_artifacts_complete(tmp_path) is False

    # Matching resolved_sha passes.
    (tmp_path / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
                "resolved_sha": LAGUNA_S_2_1_REVISION,
            }
        ),
        encoding="utf-8",
    )
    assert artifacts._local_laguna_artifacts_complete(tmp_path) is True

    # Legacy two-key marker without resolved_sha also passes.
    (tmp_path / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
            }
        ),
        encoding="utf-8",
    )
    assert artifacts._local_laguna_artifacts_complete(tmp_path) is True


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a valid safetensors file with real header metadata and minimal zero payload."""
    import struct

    dtype_nbytes = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
    header: dict[str, Any] = {}
    offset = 0
    for key in sorted(tensors):
        dtype, shape = tensors[key]
        elems = 1
        for dim in shape:
            elems *= dim
        size = elems * dtype_nbytes[dtype]
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset))


def _gemma4_target_config_with_vision() -> dict[str, Any]:
    return {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": 258880,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "vision_soft_tokens_per_image": 280,
        "quantization_config": {"bits": 4, "group_size": 64, "mode": "affine"},
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 5376,
            "num_hidden_layers": 60,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "vocab_size": 262144,
        },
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
    }


def _write_repaired_gemma4_pair_bundle(
    root: Path,
    *,
    vision_dtype: str = "BF16",
    include_processor: bool = True,
    target_rel: str = "target",
) -> tuple[Path, list[str]]:
    from mtplx.vision_graft import expected_gemma4_vision_keys

    root.mkdir(parents=True, exist_ok=True)
    target = root if target_rel == "." else (root / target_rel)
    assistant = root / "assistant"
    target.mkdir(parents=True, exist_ok=True)
    assistant.mkdir(parents=True, exist_ok=True)

    target_cfg = _gemma4_target_config_with_vision()
    vkeys = sorted(expected_gemma4_vision_keys(target_cfg))
    assert len(vkeys) == 356

    (root / "mtplx_pair.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "variant": "speed",
                "layout": {"target": target_rel, "assistant": "assistant"},
                "target": {"role": "verifier", "model_type": "gemma4", "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}},
                "assistant": {"role": "drafter", "model_type": "gemma4_assistant", "quantization": {"bits": 6, "group_size": 64, "mode": "affine"}},
                "benchmark": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "best_block_size": 6},
            }
        ),
        encoding="utf-8",
    )
    (target / "config.json").write_text(json.dumps(target_cfg), encoding="utf-8")
    (target / "generation_config.json").write_text(
        json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 64}), encoding="utf-8"
    )
    if include_processor:
        (target / "processor_config.json").write_text(
            json.dumps({"processor_class": "Gemma4Processor", "image_processor": {"patch_size": 16}}),
            encoding="utf-8",
        )
    _write_minimal_safetensors(
        target / "model-00001-of-00001.safetensors",
        {"language_model.model.embed_tokens.weight": ("BF16", [1])},
    )
    _write_minimal_safetensors(
        target / "model-vision.safetensors",
        {key: (vision_dtype, [1]) for key in vkeys},
    )
    weight_map = {
        "language_model.model.embed_tokens.weight": "model-00001-of-00001.safetensors",
        **{key: "model-vision.safetensors" for key in vkeys},
    }
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (assistant / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4_assistant",
                "architectures": ["Gemma4AssistantForCausalLM"],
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
            }
        ),
        encoding="utf-8",
    )
    return root, vkeys


def test_local_gemma4_pair_matches_target_vision_inspection_and_preserves_assistant(tmp_path):
    bundle, vkeys = _write_repaired_gemma4_pair_bundle(tmp_path / "Gemma4-MTPLX-Optimized-Speed")

    pair_result = inspect_model(bundle)
    target_result = inspect_model(bundle / "target")

    # Full physical target vision + sidecar parity with direct target inspection.
    assert pair_result.vision == target_result.vision
    assert pair_result.sidecars == target_result.sidecars
    assert pair_result.missing_index_shards == ()
    assert pair_result.sidecars == {
        "preprocessor_config.json": False,
        "processor_config.json": True,
        "video_preprocessor_config.json": False,
    }
    assert pair_result.vision == {
        "declared": True,
        "tower_tensors": len(vkeys),
        "index_tower_tensors": len(vkeys),
        "expected_tower_tensors": len(vkeys),
        "missing_expected_keys": [],
        "missing_expected_count": 0,
        "dtypes": ["BF16"],
        "header_verified": True,
        "header_error": None,
        "preprocessor_config": True,
        "capable": True,
    }

    # Assistant-pair identity and unverified tier remain intact (never faked as verified).
    assert pair_result.architecture == "Gemma4AssistantPair"
    assert pair_result.model_type == "gemma4_pair"
    assert pair_result.mtp_pattern == "assistant-pair"
    assert pair_result.runtime_model == str(bundle / "target")
    assert pair_result.assistant_model == str(bundle / "assistant")
    assert pair_result.gemma4_pair is not None
    assert pair_result.gemma4_pair["assistant_model"] == str(bundle / "assistant")
    assert pair_result.compatibility["tier"] == "family-compatible-unverified"
    assert pair_result.compatibility["unverified_model"] is True
    assert pair_result.compatibility["can_run"] is True
    assert pair_result.compatibility["recommended_backend"] == "gemma4_assistant"
    assert pair_result.compatibility["runtime_compatibility"] == "assistant-pair-native"

    # No recursion trap even if layout.target points at "." or target/ carries mtplx_pair.json.
    (bundle / "target" / "mtplx_pair.json").write_text(
        (bundle / "mtplx_pair.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert inspect_model(bundle).vision["capable"] is True

    dot_bundle, _ = _write_repaired_gemma4_pair_bundle(
        tmp_path / "dot_target_pair", target_rel="."
    )
    dot_result = inspect_model(dot_bundle)
    assert dot_result.model_type == "gemma4_pair"
    assert dot_result.vision["capable"] is True
    assert dot_result.vision["header_verified"] is True
    assert dot_result.vision["tower_tensors"] == 356


def test_local_gemma4_pair_vision_negatives_fail_closed(tmp_path):
    # 1) Missing target/processor_config.json fails capability even if root or assistant has a decoy.
    no_proc, _ = _write_repaired_gemma4_pair_bundle(
        tmp_path / "no_proc", include_processor=False
    )
    (no_proc / "processor_config.json").write_text("{}", encoding="utf-8")
    (no_proc / "assistant" / "processor_config.json").write_text("{}", encoding="utf-8")
    res_no_proc = inspect_model(no_proc)
    assert res_no_proc.sidecars["processor_config.json"] is False
    assert res_no_proc.vision["declared"] is True
    assert res_no_proc.vision["header_verified"] is True
    assert res_no_proc.vision["tower_tensors"] == 356
    assert res_no_proc.vision["preprocessor_config"] is False
    assert res_no_proc.vision["capable"] is False

    # 2) Stripped vision_config in target/config.json fails declared & capable.
    no_vcfg, _ = _write_repaired_gemma4_pair_bundle(tmp_path / "no_vcfg")
    cfg = json.loads((no_vcfg / "target" / "config.json").read_text(encoding="utf-8"))
    cfg.pop("vision_config")
    (no_vcfg / "target" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    res_no_vcfg = inspect_model(no_vcfg)
    assert res_no_vcfg.vision["declared"] is False
    assert res_no_vcfg.vision["capable"] is False

    # 3) Index claims 356 keys, physical shard omits embed_vision.embedding_projection.weight (355/356).
    short_hdr, vkeys = _write_repaired_gemma4_pair_bundle(tmp_path / "short_hdr")
    short_keys = [k for k in vkeys if k != "embed_vision.embedding_projection.weight"]
    _write_minimal_safetensors(
        short_hdr / "target" / "model-vision.safetensors",
        {k: ("BF16", [1]) for k in short_keys},
    )
    res_short = inspect_model(short_hdr)
    assert res_short.vision["index_tower_tensors"] == 356
    assert res_short.vision["header_verified"] is True
    assert res_short.vision["tower_tensors"] == 355
    assert res_short.vision["missing_expected_count"] == 1
    assert "embed_vision.embedding_projection.weight" in res_short.vision["missing_expected_keys"]
    assert res_short.vision["capable"] is False

    # 4) Wrong vision dtype surfaces directly from physical shard headers.
    f16_pair, _ = _write_repaired_gemma4_pair_bundle(tmp_path / "f16_pair", vision_dtype="F16")
    res_f16 = inspect_model(f16_pair)
    assert res_f16.vision["header_verified"] is True
    assert res_f16.vision["dtypes"] == ["F16"]

    # 5) Missing physical target/model-vision.safetensors while trunk shard exists fails closed.
    missing_shard, _ = _write_repaired_gemma4_pair_bundle(tmp_path / "missing_shard")
    (missing_shard / "target" / "model-vision.safetensors").unlink()
    res_missing = inspect_model(missing_shard)
    assert "model-vision.safetensors" in res_missing.missing_index_shards
    assert res_missing.vision["header_verified"] is False
    assert "missing vision shard model-vision.safetensors" in (res_missing.vision["header_error"] or "")
    assert res_missing.vision["missing_expected_count"] == 356
    assert res_missing.vision["capable"] is False

    # 6) Corrupt physical vision shard header fails closed.
    corrupt_shard, _ = _write_repaired_gemma4_pair_bundle(tmp_path / "corrupt_shard")
    (corrupt_shard / "target" / "model-vision.safetensors").write_bytes(b"bad")
    res_corrupt = inspect_model(corrupt_shard)
    assert res_corrupt.vision["header_verified"] is False
    assert res_corrupt.vision["header_error"]
    assert res_corrupt.vision["capable"] is False

    # 7) Path traversal in target weight_map fails closed instead of reading outside target/.
    traversal_pair, _ = _write_repaired_gemma4_pair_bundle(tmp_path / "traversal_pair")
    idx_path = traversal_pair / "target" / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_data["weight_map"]["embed_vision.embedding_projection.weight"] = "../outside.safetensors"
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
    res_traversal = inspect_model(traversal_pair)
    assert res_traversal.vision["header_verified"] is False
    assert "unsafe vision shard path" in (res_traversal.vision["header_error"] or "")
    assert res_traversal.vision["capable"] is False


def test_remote_gemma4_pair_processor_config_and_unindexed_target_parity(monkeypatch):
    from mtplx import artifacts
    from mtplx.vision_graft import expected_gemma4_vision_keys

    repo_id = "Youssofal/Gemma4-MTPLX-Optimized-Speed"
    target_cfg = _gemma4_target_config_with_vision()
    vkeys = sorted(expected_gemma4_vision_keys(target_cfg))
    pair_manifest = {
        "format_version": 1,
        "layout": {"target": "target", "assistant": "assistant"},
        "variant": "speed",
    }
    assistant_cfg = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 5376,
    }
    target_index = {
        "weight_map": {
            "language_model.model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            **{k: "model-vision.safetensors" for k in vkeys},
        }
    }
    assistant_index = {
        "weight_map": {"model.layers.0.input_layernorm.weight": "model.safetensors"}
    }
    base_files = {
        "README.md",
        "mtplx_pair.json",
        "target/config.json",
        "target/tokenizer.json",
        "target/processor_config.json",
        "target/model-00001-of-00001.safetensors",
        "target/model-vision.safetensors",
        "target/model.safetensors.index.json",
        "assistant/config.json",
        "assistant/tokenizer.json",
        "assistant/model.safetensors",
        "assistant/model.safetensors.index.json",
    }
    blobs = {
        "mtplx_pair.json": pair_manifest,
        "target/config.json": target_cfg,
        "target/model.safetensors.index.json": target_index,
        "assistant/config.json": assistant_cfg,
        "assistant/model.safetensors.index.json": assistant_index,
    }

    monkeypatch.setattr(artifacts, "_hf_resolve_repo_sha", lambda _r, **_kw: ("a" * 40, None))
    monkeypatch.setattr(
        artifacts,
        "_hf_download_json",
        lambda _r, fn, **_kw: (blobs[fn], f"/cache/{fn}", None)
        if fn in blobs
        else (None, None, "404 Not Found"),
    )
    monkeypatch.setattr(
        artifacts,
        "_remote_safetensors_tensor_infos",
        lambda _r, fn, **_kw: (
            tuple(artifacts.TensorInfo(k, "BF16", (1,)) for k in vkeys)
            if fn in {"target/model-vision.safetensors", "target/model.safetensors"}
            else (),
            None,
        ),
    )

    # 1) Genuine remote pair with target/processor_config.json passes full vision check.
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (set(base_files), None))
    healthy = inspect_model(repo_id)
    assert healthy.sidecars["processor_config.json"] is True
    assert healthy.vision["preprocessor_config"] is True
    assert healthy.vision["header_verified"] is True
    assert healthy.vision["tower_tensors"] == 356
    assert healthy.vision["capable"] is True

    # 2) Decoy root/assistant processor_config.json WITHOUT target/processor_config.json MUST fail.
    decoy_files = (base_files - {"target/processor_config.json"}) | {
        "processor_config.json",
        "assistant/processor_config.json",
    }
    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (decoy_files, None))
    decoy = inspect_model(repo_id)
    assert decoy.sidecars["processor_config.json"] is False
    assert decoy.vision["preprocessor_config"] is False
    assert decoy.vision["capable"] is False

    # 3) Single-shard unindexed remote pair scopes weight-key and header probes strictly to target/.
    unindexed_files = (
        base_files
        - {
            "target/model.safetensors.index.json",
            "target/model-00001-of-00001.safetensors",
            "target/model-vision.safetensors",
        }
    ) | {"target/model.safetensors"}
    seen_weight_key_files: list[set[str]] = []

    def fake_weight_keys(_repo, files_arg, **_kw):
        seen_weight_key_files.append(set(files_arg))
        return tuple(vkeys), None

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", lambda _r, **_kw: (unindexed_files, None))
    monkeypatch.setattr(artifacts, "_hf_model_weight_keys", fake_weight_keys)
    unindexed = inspect_model(repo_id)
    assert seen_weight_key_files
    assert all(name.startswith("target/") for name in seen_weight_key_files[0])
    assert unindexed.vision["header_verified"] is True
    assert unindexed.vision["tower_tensors"] == 356
    assert unindexed.vision["capable"] is True



