"""Focused CPU-only tests for Qwen 3.5 4B Optimized Speed V2 identity, 5-bit exclusion, and recommendations."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

import mtplx.artifacts as artifacts
import mtplx.hf_loader as hf_loader
from mtplx.artifacts import _hf_repo_id_from_ref, inspect_model
from mtplx.backends.descriptors import (
    QWEN3_NEXT_DESCRIPTOR,
    model_family_from_inspection,
    reasoning_policy_for_model,
    sampler_defaults_for_model,
    tune_policy_for_model,
)
from mtplx.commands.public import (
    _apply_model_default_profile,
    _inspect_vision_gate,
    _model_ref_from_public_model_id,
)
from mtplx.default_models import (
    DEFAULT_MODEL_VARIANT_ENV,
    QWEN38_OPTIMIZED_SPEED_MODEL_ENV,
    SPEED_MODEL_ENV,
    DefaultModelUnavailable,
    catalog_model_ref,
    is_verified_default_model_ref,
    public_model_id_for_ref,
    select_default_model,
)
from mtplx.model_catalog import (
    INTEL_TIER,
    LEGACY_TIER,
    MEMORY_SAFETY_FACTOR,
    MODERN_TIER,
    OFFICIAL_CATALOG,
    catalog_model_matching,
    catalog_model_with_id,
    evaluate_feasibility,
    pack_identity_problem,
    recommended_catalog_ids,
    recommended_models,
    scan_installed_models,
)
from mtplx.model_updates import _cached_pack_repo_id, optional_drafter_status
from mtplx.profiles import (
    QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_PUBLIC_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID,
)
from mtplx.server.codex_models import _catalog_from_folder_basename
from mtplx.ui.onboarding import _follows_verified_default
from scripts import gen_models_manifest as manifest
from scripts import audit_official_catalog_preflight as preflight_audit
from scripts.audit_official_catalog_preflight import validate_official_pack_verdict

V2_ID = "qwen35-4b-optimized-speed-v2"
V2_FP16_ID = "qwen35-4b-optimized-speed-v2-fp16"
V1_ID = "qwen35-4b-optimized-speed"
V2_REPO = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
V2_FP16_REPO = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16"
V1_REPO = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"
V2_PUBLIC_ID = "qwen3.5-4b-mtplx-optimized-speed-v2"
V2_FP16_PUBLIC_ID = "qwen3.5-4b-mtplx-optimized-speed-v2-fp16"
V2_DETAIL = "Full BF16 vision and calibrated multi-token prediction."
V2_FP16_DETAIL = (
    "Full FP16 vision and calibrated multi-token prediction. "
    "FP16 build for M1 and M2 Macs."
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def _write_qwen35_4b_v2_pack(folder: Path, *, body_bits: int, fp16: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = (
        "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16"
        if fp16
        else "Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
    )
    tensor_dtype = "F16" if fp16 else "BF16"
    tensor_one = b"\x00\x3c" if fp16 else b"\x80\x3f"
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"},
        "mtplx_policy": {
            "name": name,
            "recipe": {"body_bits": body_bits, "attention_bits": 8, "draft_bits": 4},
        },
        "public_model_id": name,
        "quantization": {"bits": body_bits, "group_size": 64},
        "text_config": {
            "model_type": "qwen3_5_text",
            "dtype": "float16" if fp16 else "bfloat16",
            "mtp_num_hidden_layers": 1,
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_hidden_layers": 32,
            "vocab_size": 248320,
        },
        "vision_config": {"hidden_size": 1024, "depth": 24},
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    runtime_payload: dict[str, object] = {
        "arch_id": "qwen3-next-mtp",
        "artifact_role": "forge-local",
        "base_trunk": "Qwen/Qwen3.5-4B",
        "mtp_depth_default": 3,
        "mtp_depth_max": 3,
        "mtp_sidecar": "mtp.safetensors",
        "mtplx_version": "3.0.1",
        "public_model_id": name,
        "recommended_profile": "sustained",
        "sampler": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        "vision": {
            "tensor_count": 297,
            "prefix": "vision_tower.",
            "shards": ["model-vision.safetensors"],
        },
        "forge_provenance": {
            "forged_locally": True,
            "source_repo": "Qwen/Qwen3.5-4B",
            "forge_recipe": {
                "body_bits": body_bits,
                "attention_bits": 8,
                "draft_bits": 4,
                **({"body_dtype": "fp16"} if fp16 else {}),
            },
        },
        "exactness_baseline": {
            "kind": "class-D weights vs upstream BF16",
            "mean_kl_nats": 0.00295 if body_bits == 6 else 0.00662,
            "top1_pct": 96.81 if body_bits == 6 else 96.08,
            "positions": 10240,
        },
        "verified_on": {
            "hardware": "Apple M5 Max",
            "model": name,
            "checks": ["real MTP text", "two image colors", "strict vision"],
        },
    }
    if fp16:
        runtime_payload["precision_variant"] = "fp16"
    (folder / "mtplx_runtime.json").write_text(
        json.dumps(runtime_payload),
        encoding="utf-8",
    )
    (folder / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    # Language shard + exact 297 BF16/F16 vision tensors in model-vision.safetensors.
    _write_safetensors(
        folder / "model-00001-of-00001.safetensors",
        {"language_model.model.embed_tokens.weight": ("U32", [1], b"\x01\x00\x00\x00")},
    )
    expected_vkeys, _ = artifacts._expected_vision_tower_keys(config)
    assert len(expected_vkeys) == 297
    vision_tensors = {name: (tensor_dtype, [1], tensor_one) for name in sorted(expected_vkeys)}
    _write_safetensors(folder / "model-vision.safetensors", vision_tensors)
    weight_map = {
        "language_model.model.embed_tokens.weight": "model-00001-of-00001.safetensors",
        **{name: "model-vision.safetensors" for name in vision_tensors},
    }
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    # Pre-quantized 4-bit MTP sidecar (29 tensors, non-zero payloads and scales).
    mtp_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "mtp.fc.weight": (tensor_dtype, [1], tensor_one),
        "mtp.pre_fc_norm_embedding.weight": (tensor_dtype, [1], tensor_one),
        "mtp.pre_fc_norm_hidden.weight": (tensor_dtype, [1], tensor_one),
        "mtp.norm.weight": (tensor_dtype, [1], tensor_one),
        "mtp.layers.0.input_layernorm.weight": (tensor_dtype, [1], tensor_one),
        "mtp.layers.0.post_attention_layernorm.weight": (tensor_dtype, [1], tensor_one),
        "mtp.layers.0.self_attn.q_norm.weight": (tensor_dtype, [1], tensor_one),
        "mtp.layers.0.self_attn.k_norm.weight": (tensor_dtype, [1], tensor_one),
    }
    for proj in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ):
        mtp_tensors[f"mtp.layers.0.{proj}.weight"] = ("U32", [1], b"\x01\x00\x00\x00")
        mtp_tensors[f"mtp.layers.0.{proj}.scales"] = (tensor_dtype, [1], tensor_one)
        mtp_tensors[f"mtp.layers.0.{proj}.biases"] = (tensor_dtype, [1], b"\x00\x00")
    assert len(mtp_tensors) == 29
    _write_safetensors(folder / "mtp.safetensors", mtp_tensors)
    return folder


def test_catalog_entry_contract_and_no_bit_suffix_branding():
    pack = catalog_model_with_id(V2_ID)
    assert pack is not None
    assert OFFICIAL_CATALOG[0].id == V2_ID
    assert pack.display_name == "Qwen 3.5 4B Optimized Speed V2"
    assert pack.detail == V2_DETAIL
    assert pack.hf_model_id == V2_REPO == QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID
    assert V2_PUBLIC_ID == QWEN35_4B_OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID
    assert pack.size_bytes == 4_521_313_534
    assert pack.peak_memory_gib == pytest.approx(5.46)
    assert pack.recommended_tiers == frozenset({MODERN_TIER})
    assert not pack.ar_only
    assert pack.vision_required is True
    assert pack.expected_vision_tensors == 297
    assert pack.expected_vision_dtypes == frozenset({"BF16"})
    assert not hasattr(preflight_audit, "KNOWN_LIVE_HF_VISION_DEBT")
    assert manifest.BLESSED[V2_REPO] == "3.0.1"
    # No bit suffix or bit count in public branding, repo id, served id, or aliases.
    for text in (pack.display_name, pack.detail, pack.hf_model_id, V2_PUBLIC_ID, *pack.aliases):
        assert "bit" not in text.lower(), text
        assert "recommended" not in pack.detail.lower()
        assert "fastest" not in pack.detail.lower()
        assert "\u2014" not in text

    fp16 = catalog_model_with_id(V2_FP16_ID)
    assert fp16 is not None
    assert OFFICIAL_CATALOG[1].id == V2_FP16_ID
    assert fp16.display_name == "Qwen 3.5 4B Optimized Speed V2 FP16"
    assert fp16.detail == V2_FP16_DETAIL
    assert fp16.hf_model_id == V2_FP16_REPO == QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID
    assert V2_FP16_PUBLIC_ID == QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_PUBLIC_MODEL_ID
    assert fp16.size_bytes == 4_521_321_027
    assert fp16.peak_memory_gib == pytest.approx(5.46)
    assert fp16.recommended_tiers == frozenset({LEGACY_TIER})
    assert not fp16.ar_only
    assert fp16.vision_required is True
    assert fp16.expected_vision_tensors == 297
    assert fp16.expected_vision_dtypes == frozenset({"F16"})
    assert manifest.BLESSED[V2_FP16_REPO] == "3.0.1"
    for text in (fp16.display_name, fp16.detail, fp16.hf_model_id, V2_FP16_PUBLIC_ID, *fp16.aliases):
        assert "bit" not in text.lower(), text
        assert "recommended" not in fp16.detail.lower()
        assert "fastest" not in fp16.detail.lower()
        assert "\u2014" not in text


@pytest.mark.parametrize(
    "ref",
    [
        V2_ID,
        V2_REPO,
        V2_PUBLIC_ID,
        "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        "mtplx-qwen35-4b-optimized-speed-v2",
        "mtplx-qwen35-4b-speed-v2",
    ],
)
def test_identity_round_trip_and_qwen35_policies(ref):
    pack = catalog_model_with_id(V2_ID)
    assert catalog_model_matching(ref) == pack
    assert public_model_id_for_ref(ref) == V2_PUBLIC_ID
    assert _hf_repo_id_from_ref(ref) == V2_REPO
    assert _model_ref_from_public_model_id(ref) == V2_REPO
    assert model_family_from_inspection(model_ref=ref) == "qwen3_5"
    assert model_family_from_inspection(model_ref=ref, descriptor=QWEN3_NEXT_DESCRIPTOR) == "qwen3_5"
    assert sampler_defaults_for_model(ref).to_dict() == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert reasoning_policy_for_model(ref) == QWEN3_NEXT_DESCRIPTOR.reasoning_codec
    assert tune_policy_for_model(ref).candidates == ("AR", "D1", "D2", "D3")
    assert hf_loader._repo_requires_qwen_mtplx_payload(V2_REPO) is True
    assert hf_loader._repo_requires_mtplx_mtp_sidecar(V2_REPO) is True
    args = SimpleNamespace(model=ref, profile="sustained", _cli_flags=set())
    assert not _apply_model_default_profile(args, V2_PUBLIC_ID)
    assert args.profile == "sustained"


@pytest.mark.parametrize(
    "ref",
    [
        V2_FP16_ID,
        V2_FP16_REPO,
        V2_FP16_PUBLIC_ID,
        "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        "mtplx-qwen35-4b-optimized-speed-v2-fp16",
        "mtplx-qwen35-4b-speed-v2-fp16",
    ],
)
def test_fp16_identity_round_trip_and_qwen35_policies(ref):
    pack = catalog_model_with_id(V2_FP16_ID)
    assert catalog_model_matching(ref) == pack
    assert public_model_id_for_ref(ref) == V2_FP16_PUBLIC_ID
    assert _hf_repo_id_from_ref(ref) == V2_FP16_REPO
    assert _model_ref_from_public_model_id(ref) == V2_FP16_REPO
    assert model_family_from_inspection(model_ref=ref) == "qwen3_5"
    assert model_family_from_inspection(model_ref=ref, descriptor=QWEN3_NEXT_DESCRIPTOR) == "qwen3_5"
    assert sampler_defaults_for_model(ref).to_dict() == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert reasoning_policy_for_model(ref) == QWEN3_NEXT_DESCRIPTOR.reasoning_codec
    assert tune_policy_for_model(ref).candidates == ("AR", "D1", "D2", "D3")
    assert hf_loader._repo_requires_qwen_mtplx_payload(V2_FP16_REPO) is True
    assert hf_loader._repo_requires_mtplx_mtp_sidecar(V2_FP16_REPO) is True
    args = SimpleNamespace(model=ref, profile="sustained", _cli_flags=set())
    assert not _apply_model_default_profile(args, V2_FP16_PUBLIC_ID)
    assert args.profile == "sustained"


def test_five_bit_conflicting_basename_excluded_while_preserving_custom_preflight(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(root))
    monkeypatch.delenv("MTPLX_MODEL_DIRS", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda repo_id: None)

    pack = catalog_model_with_id(V2_ID)
    exp5 = _write_qwen35_4b_v2_pack(root / "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", body_bits=5)

    # Excluded from official catalog identity, auto-reuse, updates, codex matching, and repo removal.
    problem = pack_identity_problem(exp5, pack)
    assert problem is not None and "5-bit" in problem
    assert catalog_model_matching(exp5) is None
    assert catalog_model_ref(pack) == V2_REPO
    assert _catalog_from_folder_basename(exp5) is None
    assert _cached_pack_repo_id(exp5) is None
    assert hf_loader._cached_model_ready_for_repo(exp5, V2_REPO) is False
    with pytest.raises(FileNotFoundError) as refused:
        hf_loader.resolve_model_path(V2_REPO)
    assert "5-bit" in str(refused.value)
    assert str(refused.value).endswith(f"Run: mtplx pull {V2_REPO}")
    assert [m.catalog for m in scan_installed_models() if m.path == exp5] == [None]
    _repo, removable = hf_loader.resolve_cached_model_target(V2_REPO, cache_dir=root)
    assert removable != exp5

    # Original custom local strict preflight support stays intact without any trust bypass.
    insp5 = inspect_model(exp5).to_dict()
    assert insp5["compatibility"]["tier"] == "verified"
    assert insp5["compatibility"]["can_run"] is True
    assert insp5["compatibility"]["unsafe_force_required"] is False
    assert insp5["unverified_model"] is False
    assert insp5["mtp"]["passes_tensor_gate"] is True
    assert insp5["vision"]["tower_tensors"] == 297
    assert insp5["vision"]["dtypes"] == ["BF16"]
    assert _inspect_vision_gate(str(exp5), insp5)["ok"] is True

    # Official 6-bit build under canonical folder name resolves cleanly beside the 5-bit experiment.
    official6 = _write_qwen35_4b_v2_pack(
        root / "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        body_bits=6,
    )
    assert pack_identity_problem(official6, pack) is None
    assert catalog_model_matching(official6) == pack
    assert catalog_model_ref(pack) == str(official6)
    assert _catalog_from_folder_basename(official6) == pack
    assert _cached_pack_repo_id(official6) == V2_REPO
    assert hf_loader.resolve_model_path(V2_REPO) == official6
    assert optional_drafter_status(official6, repo_id=V2_REPO) is None
    insp6 = inspect_model(official6).to_dict()
    assert insp6["compatibility"]["tier"] == "verified"
    assert insp6["compatibility"]["can_run"] is True
    assert insp6["compatibility"]["unsafe_force_required"] is False
    assert _inspect_vision_gate(str(official6), insp6)["ok"] is True
    assert validate_official_pack_verdict(pack, insp6) == []

    # FP16 sibling: colliding 5-bit FP16 folder is rejected; genuine 6-bit F16 pack passes strict Law 1 + 29-tensor MTP.
    fp16_pack = catalog_model_with_id(V2_FP16_ID)
    exp5_fp16 = _write_qwen35_4b_v2_pack(
        root / "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        body_bits=5,
        fp16=True,
    )
    problem_fp16 = pack_identity_problem(exp5_fp16, fp16_pack)
    assert problem_fp16 is not None and "5-bit" in problem_fp16
    assert catalog_model_matching(exp5_fp16) is None
    assert catalog_model_ref(fp16_pack) == V2_FP16_REPO
    assert _catalog_from_folder_basename(exp5_fp16) is None
    assert _cached_pack_repo_id(exp5_fp16) is None
    assert hf_loader._cached_model_ready_for_repo(exp5_fp16, V2_FP16_REPO) is False
    with pytest.raises(FileNotFoundError) as refused_fp16:
        hf_loader.resolve_model_path(V2_FP16_REPO)
    assert "5-bit" in str(refused_fp16.value)
    assert str(refused_fp16.value).endswith(f"Run: mtplx pull {V2_FP16_REPO}")

    official6_fp16 = _write_qwen35_4b_v2_pack(
        root / "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        body_bits=6,
        fp16=True,
    )
    assert pack_identity_problem(official6_fp16, fp16_pack) is None
    assert catalog_model_matching(official6_fp16) == fp16_pack
    assert catalog_model_ref(fp16_pack) == str(official6_fp16)
    assert _catalog_from_folder_basename(official6_fp16) == fp16_pack
    assert _cached_pack_repo_id(official6_fp16) == V2_FP16_REPO
    assert hf_loader.resolve_model_path(V2_FP16_REPO) == official6_fp16
    assert optional_drafter_status(official6_fp16, repo_id=V2_FP16_REPO) is None
    insp6_fp16 = inspect_model(official6_fp16).to_dict()
    assert insp6_fp16["compatibility"]["tier"] == "verified"
    assert insp6_fp16["compatibility"]["can_run"] is True
    assert insp6_fp16["compatibility"]["unsafe_force_required"] is False
    assert insp6_fp16["mtp"]["passes_tensor_gate"] is True
    assert insp6_fp16["vision"]["tower_tensors"] == 297
    assert insp6_fp16["vision"]["dtypes"] == ["F16"]
    assert _inspect_vision_gate(str(official6_fp16), insp6_fp16)["ok"] is True
    assert validate_official_pack_verdict(fp16_pack, insp6_fp16) == []
    # BF16 6-bit build still resolves distinctly and is not confused with FP16.
    assert catalog_model_matching(official6) == pack
    assert catalog_model_matching(exp5) is None


def test_unknown_recipe_shape_cannot_claim_the_official_pack(tmp_path):
    folder = tmp_path / V2_REPO.split("/")[-1]
    folder.mkdir()
    (folder / "config.json").write_text('{"quantization": "mlx"}')
    assert catalog_model_matching(folder) is None


def test_legacy_v1_and_27b_v2_and_forks_do_not_collide():
    for v1_ref in (V1_ID, V1_REPO, "mtplx-qwen35-4b-speed", "Qwen 3.5 4B", "Small Qwen"):
        assert catalog_model_matching(v1_ref).id == V1_ID
    for v2_27b_ref in ("optimized-speed-v2", "Optimized Speed V2", "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2"):
        assert catalog_model_matching(v2_27b_ref).id == "optimized-speed-v2"
    assert catalog_model_matching("alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2") is None
    assert _hf_repo_id_from_ref("alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2") == "alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
    assert catalog_model_matching("Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-6bit") is None
    assert catalog_model_matching("Qwen3.5-4B-MTPLX-Optimized-Speed-V2-6bit") is None
    assert catalog_model_matching("alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16") is None
    assert _hf_repo_id_from_ref("alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16") == "alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16"
    assert catalog_model_matching("Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16-6bit") is None
    assert catalog_model_matching("Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16-6bit") is None


def test_recommendations_fit_criteria_and_no_forced_update(monkeypatch):
    monkeypatch.setenv(QWEN38_OPTIMIZED_SPEED_MODEL_ENV, "off")
    monkeypatch.setenv(SPEED_MODEL_ENV, "off")
    monkeypatch.delenv(DEFAULT_MODEL_VARIANT_ENV, raising=False)

    v2 = catalog_model_with_id(V2_ID)
    assert v2.peak_memory_gib * MEMORY_SAFETY_FACTOR == pytest.approx(8.19)

    # 8 GiB modern: V2 is honest tight_fit, so 4-bit V1 stays #1 default with V2 right below.
    assert evaluate_feasibility(v2, chip_tier=MODERN_TIER, ram_gib=8, disk_free_gib=100).verdict == "tight_fit"
    assert recommended_catalog_ids(memory_gib=8, chip_tier=MODERN_TIER) == [
        V1_ID,
        V2_ID,
        "qwen35-4b-optimized-quality",
    ]
    sel_8 = select_default_model(hardware={"chip": "Apple M4", "apple_silicon_generation": "m4", "memory_gib": 8.0})
    assert sel_8.hf_model == V1_REPO

    # 12 GiB modern (>= 8.19 GiB comfortable floor): V2 is recommended and auto-selected #1 default.
    assert evaluate_feasibility(v2, chip_tier=MODERN_TIER, ram_gib=12, disk_free_gib=100).verdict == "recommended"
    assert recommended_catalog_ids(memory_gib=12, chip_tier=MODERN_TIER) == [
        V2_ID,
        V1_ID,
        "qwen35-4b-optimized-quality",
    ]
    sel_12 = select_default_model(hardware={"chip": "Apple M4", "apple_silicon_generation": "m4", "memory_gib": 12.0})
    assert sel_12.hf_model == V2_REPO

    # Below 5.46 GiB peak: V2 is filtered out cleanly.
    assert evaluate_feasibility(v2, chip_tier=MODERN_TIER, ram_gib=5, disk_free_gib=100).verdict == "insufficient_memory"
    assert V2_ID not in [m.id for m in recommended_models(memory_gib=5, chip_tier=MODERN_TIER)]

    # Legacy M1/M2 chips never receive BF16 V2, and modern chips never receive FP16 V2.
    v2_fp16 = catalog_model_with_id(V2_FP16_ID)
    assert v2_fp16.peak_memory_gib * MEMORY_SAFETY_FACTOR == pytest.approx(8.19)
    for ram in (8, 12, 16, 24, 32, 64, 128, None):
        assert V2_ID not in recommended_catalog_ids(memory_gib=ram, chip_tier=LEGACY_TIER)
        assert V2_FP16_ID not in recommended_catalog_ids(memory_gib=ram, chip_tier=MODERN_TIER)

    # 8 GiB legacy: V2 FP16 is honest tight_fit, so 4-bit V1 stays #1 default with V2 FP16 right below.
    assert evaluate_feasibility(v2_fp16, chip_tier=LEGACY_TIER, ram_gib=8, disk_free_gib=100).verdict == "tight_fit"
    assert recommended_catalog_ids(memory_gib=8, chip_tier=LEGACY_TIER) == [
        V1_ID,
        V2_FP16_ID,
        "qwen35-4b-optimized-quality",
    ]
    sel_m1_8 = select_default_model(hardware={"chip": "Apple M1", "apple_silicon_generation": "m1", "memory_gib": 8.0})
    assert sel_m1_8.hf_model == V1_REPO

    # 12 GiB legacy (>= 8.19 GiB comfortable floor): V2 FP16 is recommended and auto-selected #1 default.
    assert evaluate_feasibility(v2_fp16, chip_tier=LEGACY_TIER, ram_gib=12, disk_free_gib=100).verdict == "recommended"
    assert recommended_catalog_ids(memory_gib=12, chip_tier=LEGACY_TIER) == [
        V2_FP16_ID,
        V1_ID,
        "qwen35-4b-optimized-quality",
    ]
    sel_m1_12 = select_default_model(hardware={"chip": "Apple M1", "apple_silicon_generation": "m1", "memory_gib": 12.0})
    assert sel_m1_12.hf_model == V2_FP16_REPO
    assert sel_m1_12.variant == "fp16"
    assert sel_m1_12.display_name == "Qwen 3.5 4B Optimized Speed V2 FP16"
    assert sel_m1_12.precision == V2_FP16_DETAIL

    # Below 5.46 GiB peak on legacy: V2 FP16 is filtered out cleanly.
    assert evaluate_feasibility(v2_fp16, chip_tier=LEGACY_TIER, ram_gib=5, disk_free_gib=100).verdict == "insufficient_memory"
    assert V2_FP16_ID not in [m.id for m in recommended_models(memory_gib=5, chip_tier=LEGACY_TIER)]

    # 16+ GiB legacy: V2 FP16 leads the 4B tail without displacing larger flagships.
    for ram in (16, 24, 32, 36, 48, 64, 128, None):
        assert recommended_catalog_ids(memory_gib=ram, chip_tier=LEGACY_TIER)[-3:] == [
            V2_FP16_ID,
            V1_ID,
            "qwen35-4b-optimized-quality",
        ]

    # Intel refused; unreadable RAM stays on smallest V1 pack on both modern and legacy.
    assert recommended_catalog_ids(memory_gib=16, chip_tier=INTEL_TIER) == []
    with pytest.raises(DefaultModelUnavailable):
        select_default_model(hardware={"chip": "Intel Core i9", "apple_silicon_generation": "intel", "memory_gib": 32.0})
    sel_unknown_ram = select_default_model(hardware={"chip": "Apple M4", "apple_silicon_generation": "m4"})
    assert sel_unknown_ram.hf_model == V1_REPO
    sel_unknown_legacy = select_default_model(hardware={"chip": "Apple M1", "apple_silicon_generation": "m1"})
    assert sel_unknown_legacy.hf_model == V1_REPO

    # Existing V1 installations are never forced to update.
    assert is_verified_default_model_ref(V1_REPO) is False
    assert is_verified_default_model_ref(V2_REPO) is False
    assert is_verified_default_model_ref(V2_FP16_REPO) is False
    assert _follows_verified_default({"model": V1_REPO}) is False
    assert _follows_verified_default({"model": V1_REPO, "model_selection": None}) is False
