"""Exhaustive offline and opt-in live preflight gates for every official MTPLX model.

Guarantees that no entry in ``OFFICIAL_CATALOG`` can ever fail remote HF
preflight, prompt ``--unsafe-force-unverified``, report ``needs-grafting``, or
silently drop its MTP head on ``mtplx start`` / ``mtplx inspect``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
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
from mtplx.model_catalog import OFFICIAL_CATALOG, CatalogModel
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


def _qwen3_next_config(*, vision: bool = True) -> dict[str, Any]:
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
        cfg["vision_config"] = {"hidden_size": 1152}
    return cfg


def _qwen3_next_moe_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "vision_config": {"hidden_size": 1152},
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
        "vision_config": {"hidden_size": 1152},
        "text_config": {
            "model_type": "qwen4_exp_text",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "vocab_size": 248320,
        },
    }


def _bonsai_config() -> dict[str, Any]:
    return {
        "model_type": "prism_hadamard_qwen35",
        "vision_config": {"hidden_size": 1152},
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
        "vision_config": {"hidden_size": 1152},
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


def _standard_spec(
    *,
    config: dict[str, Any],
    arch_id: str,
    mtp_file: str = "mtp.safetensors",
    mtp_keys: tuple[str, ...] = tuple(sorted(EXPECTED_MTP_KEYS)),
    exactness_status: str = "passed",
    public_model_id: str | None = None,
    extra_files: tuple[str, ...] = (),
) -> _CatalogFixtureSpec:
    files = tuple(
        sorted(
            {
                "README.md",
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model-00001-of-00004.safetensors",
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
    return _CatalogFixtureSpec(
        remote_files=files,
        json_blobs={
            "config.json": config,
            "mtplx_runtime.json": _runtime_contract(
                arch_id,
                status=exactness_status,
                public_model_id=public_model_id,
            ),
            "model.safetensors.index.json": {
                "weight_map": {
                    "model.layers.0.input_layernorm.weight": "model-00001-of-00004.safetensors"
                }
            },
        },
        mtp_keys_by_file={mtp_file: mtp_keys},
    )


def _gemma4_pair_spec() -> _CatalogFixtureSpec:
    return _CatalogFixtureSpec(
        remote_files=(
            "README.md",
            "assistant/config.json",
            "assistant/model.safetensors",
            "mtplx_pair.json",
            "target/config.json",
            "target/model-00001-of-00002.safetensors",
        ),
        json_blobs={
            "mtplx_pair.json": {
                "format_version": 1,
                "layout": {"target": "target", "assistant": "assistant"},
                "variant": "optimized-speed",
            },
            "target/config.json": {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 5376,
                    "num_hidden_layers": 60,
                    "hidden_size_per_layer_input": 0,
                    "enable_moe_block": False,
                },
            },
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
        },
        mtp_keys_by_file={},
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
        "qwen35-4b-optimized-speed": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_prequant,
        ),
        "qwen35-4b-optimized-quality": _standard_spec(
            config=_qwen3_next_config(),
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
        ),
        "qwen38-27b-optimized-speed-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
        ),
        "qwen38-27b-optimized-quality-fp16": _standard_spec(
            config=_qwen3_next_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
        ),
        "flash-next-bare-speed": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
        ),
        "flash-next-optimized-speed": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
        ),
        "flash-next-optimized-quality": _standard_spec(
            config=_flash_next_config(),
            arch_id="qwen4-next",
            exactness_status="pending_full_load",
            public_model_id="mtplx-flash-next-optimized-quality",
        ),
        "bonsai-2-27b-optimized-speed": _standard_spec(
            config=_bonsai_config(),
            arch_id="qwen3-next-mtp",
            mtp_keys=qwen_all_prequant,
            public_model_id="mtplx-bonsai-2-27b-optimized-speed",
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
        ),
        "laguna-s21-oq4e": _laguna_spec(),
        "inkling2-mini-bare-speed": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
        "inkling2-mini-optimized-speed": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
        "inkling2-mini-optimized-quality": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
        "inkling2-mini-bare-speed-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
        "inkling2-mini-optimized-speed-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
        "inkling2-mini-optimized-quality-fp16": _standard_spec(
            config=_inkling_config(),
            arch_id="inkling2-loop",
            mtp_keys=inkling_mtp,
            extra_files=inkling_extras,
        ),
    }


ALL_CATALOG_FIXTURES = _build_all_catalog_fixtures()


def _install_hf_catalog_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    by_repo = {
        entry.hf_model_id: ALL_CATALOG_FIXTURES[entry.id]
        for entry in OFFICIAL_CATALOG
    }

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
        repo_id: str, filename: str
    ) -> tuple[tuple[str, ...], str | None]:
        spec = by_repo[repo_id]
        return spec.mtp_keys_by_file.get(filename, ()), None

    def fake_hf_model_weight_keys(
        repo_id: str, files: set[str]
    ) -> tuple[tuple[str, ...], str | None]:
        spec = by_repo[repo_id]
        index = spec.json_blobs.get("model.safetensors.index.json") or {}
        weight_map = index.get("weight_map") or {}
        return tuple(sorted(weight_map.keys())), None

    monkeypatch.setattr(artifacts, "_hf_list_repo_files", fake_list_repo_files)
    monkeypatch.setattr(artifacts, "_hf_download_json", fake_download_json)
    monkeypatch.setattr(artifacts, "_remote_safetensors_keys", fake_remote_safetensors_keys)
    monkeypatch.setattr(artifacts, "_hf_model_weight_keys", fake_hf_model_weight_keys)


def test_official_catalog_fixture_coverage_is_complete() -> None:
    """Every entry in OFFICIAL_CATALOG must have a preflight fixture here."""

    catalog_ids = {entry.id for entry in OFFICIAL_CATALOG}
    assert set(ALL_CATALOG_FIXTURES.keys()) == catalog_ids
    assert QUALIFICATION_PENDING_OFFICIAL_IDS.issubset(catalog_ids)
    assert USER_PROMOTED_LEGACY_OFFICIAL_IDS.issubset(catalog_ids)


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
        elif rel.endswith(".safetensors"):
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
        "qwen38-27b-optimized-speed",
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


@pytest.mark.parametrize("base_type", sorted(registry._INTREE_MODEL_TYPES))
def test_intree_model_types_and_text_subtypes_are_constructable(base_type: str) -> None:
    """Every in-tree family and its *_text text_config subtype stays constructable."""

    for candidate in (base_type, base_type if base_type.endswith("_text") else f"{base_type}_text"):
        insp = SimpleNamespace(model_type=candidate, architecture="")
        path = registry._native_construction_path(insp)
        assert path is not None and candidate in path, (candidate, path)


@pytest.mark.skipif(
    os.environ.get("MTPLX_LIVE_HF_CATALOG_TEST") != "1",
    reason="Set MTPLX_LIVE_HF_CATALOG_TEST=1 to verify all 32 live Hugging Face repos",
)
def test_live_hf_official_catalog_preflight_passes() -> None:
    rows, failures = audit_catalog()
    bad = [(e.id, v) for e, _p, v in rows if v]
    assert failures == 0 and not bad, bad
