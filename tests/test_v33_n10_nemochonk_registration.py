"""Wave 2B (v3.3.0) CPU unit tests for Mistral 5 Nano backend registration,
native min_p=0.005 / top_k=0 sampler defaults, opt-in S-Mode levers, and
3-tier x 2-dtype catalog parity between Python and Swift.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import pytest

from mtplx import artifacts
from mtplx.backends import descriptors, family_settings, registry, signature
from mtplx.reasoning_effort import REASONING_EFFORT_LEVELS
from mtplx.model_catalog import (
    ALL_CATALOG_MODELS,
    NEMOCHONK_CATALOG,
    NEMOCHONK_PACK_IDENTITIES,
    OFFICIAL_CATALOG,
    catalog_model_for_repo,
    catalog_model_matching,
    catalog_model_with_id,
    pack_identity_problem,
)


def _sample_nemochonk_params() -> dict:
    """Minimal authentic Mistral 5 Nano params.json structure (no model_type)."""
    return {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 128,
        "hidden_dim": 12288,
        "n_heads": 24,
        "n_kv_heads": 8,
        "vocab_size": 262144,
        "hybrid_layer_pattern": "M-M-M-*",
        "gdp": {"conv_kernel_size": 4, "head_dim": 128, "n_heads": 24},
        "dsa": {"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_topk": 2048},
        "residual": {"wide_residual": {"n_streams": 3}},
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 16,
            "expert_latent_dim": 768,
            "weight_quant": "mxfp4",
        },
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
        },
    }


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
        for chunk in chunks:
            fh.write(chunk)


# ---------------------------------------------------------------------------
# 1. SamplerDefaults min_p=0.005 + top_k=0 + inspection round-trip (Astra R3)
# ---------------------------------------------------------------------------


def test_sampler_defaults_min_p_serialization_and_backcompat() -> None:
    nano = descriptors.SamplerDefaults(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    assert nano.to_dict() == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
    }
    # Legacy callers without min_p keep the exact 3-key dictionary.
    legacy = descriptors.SamplerDefaults(temperature=0.6, top_p=0.95, top_k=20)
    assert legacy.min_p is None
    assert legacy.to_dict() == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert "min_p" not in legacy.to_dict()


def test_sampler_defaults_inspection_round_trip_no_typeerror_on_top_k_none() -> None:
    # Full Nano round-trip via descriptor -> model_controls -> sampler_defaults_from_inspection
    controls = descriptors.model_controls_for_descriptor(descriptors.NEMOCHONK_DESCRIPTOR)
    sampling = controls["sampling"]
    assert sampling["temperature"] == 1.0
    assert sampling["top_p"] == 1.0
    assert sampling["top_k"] == 0
    assert sampling["min_p"] == pytest.approx(0.005)

    # Round-trip 1: via recommended_sampler carrying min_p=0.005 & top_k=0
    inspection_ok = {
        "recommended_backend": "nemochonk",
        "recommended_sampler": dict(sampling),
    }
    parsed = descriptors.sampler_defaults_from_inspection(inspection_ok)
    assert parsed == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
    }
    assert isinstance(parsed["top_k"], int) and parsed["top_k"] == 0
    assert isinstance(parsed["min_p"], float) and parsed["min_p"] == pytest.approx(0.005)

    # Round-trip 2: descriptor fallback when recommended_sampler is omitted
    parsed_fallback = descriptors.sampler_defaults_from_inspection(
        {"recommended_backend": "nemochonk"}
    )
    assert parsed_fallback == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
    }

    # Astra R3 guard: explicit top_k=None in an inspection payload must NOT raise TypeError.
    inspection_none_topk = {
        "recommended_backend": "nemochonk",
        "recommended_sampler": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
            "min_p": 0.005,
        },
    }
    coerced = descriptors.sampler_defaults_from_inspection(inspection_none_topk)
    assert coerced == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
    }


def test_nemochonk_descriptor_policies_and_lookup() -> None:
    desc = descriptors.NEMOCHONK_DESCRIPTOR
    assert desc.backend_id == "nemochonk"
    assert desc.architecture_id == "nemochonk-mtp"
    assert desc.model_family == "nemochonk"
    assert descriptors.DESCRIPTORS_BY_BACKEND_ID["nemochonk"] is desc
    assert desc.sampler_defaults == descriptors.SamplerDefaults(
        temperature=1.0, top_p=1.0, top_k=0, min_p=0.005
    )
    # DSA attention KV is natively FP8; INT8 KV quant is intentionally unsupported.
    assert desc.kv_quant_policy.supported is False
    assert desc.draft_semantics.default == 3
    assert desc.draft_semantics.maximum == 3
    assert desc.context_window_policy.maximum == 1_048_576
    assert set(desc.reasoning_codec.effort_levels).issubset(REASONING_EFFORT_LEVELS)

    for ref in (
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality",
        "mistral_large5-local",
    ):
        assert descriptors.model_family_from_inspection(None, model_ref=ref) == "nemochonk"
        assert descriptors.sampler_defaults_for_model(ref) == desc.sampler_defaults
        assert descriptors.reasoning_policy_for_model(ref) == desc.reasoning_codec


# ---------------------------------------------------------------------------
# 2. Backend signature & registry recognition (raw params.json & named config)
# ---------------------------------------------------------------------------


def test_signature_recognizes_raw_and_named_nemochonk() -> None:
    # Unnamed raw Mistral params.json
    raw_cfg = _sample_nemochonk_params()
    assert signature.is_nemochonk(raw_cfg) is True
    sig_raw = signature.read(raw_cfg)
    assert sig_raw is not None
    assert sig_raw.family == signature.NEMOCHONK
    assert sig_raw.unread == ()
    assert sig_raw.servable is True
    for expected_block in (
        signature.GDP_LAYERS,
        signature.DSA_ATTENTION,
        signature.WIDE_RESIDUAL,
        signature.LATENT_MOE,
        signature.ROUTED_EXPERTS,
    ):
        assert sig_raw.has(expected_block)

    # Named model_type variants
    for mt in ("nemochonk", "nemochonk_text", "mistral_large5", "mistral_large5_text"):
        named = dict(raw_cfg)
        named["model_type"] = mt
        sig_named = signature.read(named)
        assert sig_named is not None
        assert sig_named.family == signature.NEMOCHONK
        assert sig_named.servable is True
        assert sig_named.unread == ()


def test_registry_recognizes_nemochonk_from_params_and_config(tmp_path: Path) -> None:
    assert "nemochonk-mtp" in registry.SUPPORTED_ARCH_IDS
    for mt in ("nemochonk", "nemochonk_text", "mistral_large5", "mistral_large5_text"):
        assert mt in registry._INTREE_MODEL_TYPES

    # Case A: forged MTPLX pack with config.json + model.safetensors.index.json
    forged_dir = tmp_path / "mistral5-nano-forged"
    forged_dir.mkdir()
    cfg = dict(_sample_nemochonk_params())
    cfg["model_type"] = "mistral_large5"
    cfg["architectures"] = ["NemoChonkForConditionalGeneration"]
    (forged_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_minimal_safetensors(
        forged_dir / "model-00001.safetensors",
        {
            "tok_embeddings.weight": ("BF16", [4, 4], b"\x00" * 32),
            "mtp_linear.weight": ("BF16", [4, 4], b"\x00" * 32),
            "mtp_layers.0.attention.wq.weight": ("BF16", [4, 4], b"\x00" * 32),
        },
    )
    (forged_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "tok_embeddings.weight": "model-00001.safetensors",
                    "mtp_linear.weight": "model-00001.safetensors",
                    "mtp_layers.0.attention.wq.weight": "model-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    insp_forged = artifacts.inspect_model(forged_dir)
    assert registry._detect_arch_id(insp_forged) == "nemochonk-mtp"
    assert registry._has_mtp_markers(insp_forged) is True
    assert registry._native_construction_path(insp_forged) is not None
    verdict = registry.compatibility_for_inspection(insp_forged)
    assert verdict.arch_id == "nemochonk-mtp"
    assert verdict.recommended_backend == "nemochonk"
    assert verdict.can_run is True

    # Case B: raw unnamed Mistral params.json directory on disk
    raw_dir = tmp_path / "NemoChonk-Nano-95B-A7B-Preview"
    raw_dir.mkdir()
    (raw_dir / "params.json").write_text(json.dumps(_sample_nemochonk_params()), encoding="utf-8")
    _write_minimal_safetensors(
        raw_dir / "consolidated-00001.safetensors",
        {
            "tok_embeddings.weight": ("BF16", [4, 4], b"\x00" * 32),
            "mtp_linear.weight": ("BF16", [4, 4], b"\x00" * 32),
            "mtp_layers.0.attention.wq.weight": ("BF16", [4, 4], b"\x00" * 32),
        },
    )
    (raw_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "tok_embeddings.weight": "consolidated-00001.safetensors",
                    "mtp_linear.weight": "consolidated-00001.safetensors",
                    "mtp_layers.0.attention.wq.weight": "consolidated-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    raw_insp = SimpleNamespace(
        model_dir=raw_dir,
        model_type="",
        architectures=(),
        config=_sample_nemochonk_params(),
        weight_keys=(
            "tok_embeddings.weight",
            "mtp_linear.weight",
            "mtp_layers.0.attention.wq.weight",
        ),
        files=("params.json", "consolidated-00001.safetensors", "consolidated.safetensors.index.json"),
    )
    assert registry._detect_arch_id(raw_insp) == "nemochonk-mtp"
    assert registry._unnamed_family(raw_insp) == "nemochonk"
    assert registry._has_mtp_markers(raw_insp) is True
    assert registry._passes_nemochonk_gate(raw_insp, tensor_gate=True) is True
    assert registry._passes_nemochonk_gate(raw_insp, tensor_gate=False) is True


# ---------------------------------------------------------------------------
# 3. Nano opt-in S-Mode levers & Lossless-default guarantee
# ---------------------------------------------------------------------------


def test_nemochonk_family_settings_and_smode_levers() -> None:
    assert "nemochonk" in family_settings.FAMILY_SETTINGS
    settings = family_settings.FAMILY_SETTINGS["nemochonk"]
    assert isinstance(settings, dict)
    assert set(settings.keys()) == set(family_settings.MODEL_TUNED_KEYS)

    # Lossless is 100% default: zero S-Mode env stamps.
    assert family_settings.smode_env_stamp("nemochonk", compute_mode="lossless") == {}
    assert (
        family_settings.smode_env_stamp(
            "nemochonk",
            compute_mode="lossless",
            capabilities=frozenset({family_settings.TENSOR_UNIT_GPU}),
        )
        == {}
    )

    # S-Mode on M5 (tensor_unit_gpu): skips qsa_kv_int8 & qsa_rot8 (DSA KV is FP8),
    # enables dense-trunk nvfp4 verify packs + Q8 output.weight + M5 NAX W4A8 prefill.
    m5_env = family_settings.smode_env_stamp(
        "nemochonk",
        compute_mode="smode_std",
        capabilities=frozenset({family_settings.TENSOR_UNIT_GPU}),
        env={},
    )
    assert "MTPLX_QSA_KV_INT8" not in m5_env
    assert "MTPLX_QSA_INDEX_ROT8" not in m5_env
    assert "MTPLX_KV_QUANT" not in m5_env
    assert m5_env[family_settings.ENV_NEMOCHONK_SMODE_DENSE_PACKS] == "nvfp4"
    assert m5_env[family_settings.ENV_NEMOCHONK_SMODE_Q8_OUTPUT] == "1"
    assert m5_env[family_settings.ENV_SMODE_DENSE_W4A8] == "1"

    # Non-M5 S-Mode: omits M5 NAX W4A8 prefill while keeping dense packs + Q8 output.
    m4_env = family_settings.smode_env_stamp(
        "nemochonk",
        compute_mode="smode_std",
        capabilities=frozenset(),
        env={},
    )
    assert family_settings.ENV_SMODE_DENSE_W4A8 not in m4_env
    assert m4_env[family_settings.ENV_NEMOCHONK_SMODE_DENSE_PACKS] == "nvfp4"
    assert m4_env[family_settings.ENV_NEMOCHONK_SMODE_Q8_OUTPUT] == "1"

    # Explicit q4 mode & explicit ablation opt-outs work cleanly.
    q4_env = family_settings.smode_env_stamp(
        "nemochonk",
        compute_mode="smode_std",
        capabilities=frozenset({family_settings.TENSOR_UNIT_GPU}),
        env={
            family_settings.ENV_NEMOCHONK_SMODE_DENSE_PACKS: "q4",
            family_settings.ENV_NEMOCHONK_SMODE_Q8_OUTPUT: "0",
            family_settings.ENV_SMODE_DENSE_W4A8: "0",
        },
    )
    assert q4_env[family_settings.ENV_NEMOCHONK_SMODE_DENSE_PACKS] == "q4"
    assert q4_env[family_settings.ENV_NEMOCHONK_SMODE_Q8_OUTPUT] == "0"
    assert family_settings.ENV_SMODE_DENSE_W4A8 not in q4_env

    levers = family_settings.nemochonk_smode_levers(
        compute_mode="smode_std",
        capabilities=frozenset({family_settings.TENSOR_UNIT_GPU}),
        env={},
    )
    assert levers["enabled"] is True
    assert levers["qsa_kv_int8"] is False
    assert levers["dense_trunk_verify_packs"] == "nvfp4"
    assert levers["q8_output_weight"] is True
    assert levers["nax_dense_w4a8_prefill"] is True
    assert levers["gdp_state_dtype"] == "float32"

    # Lossless lever query returns disabled cleanly.
    lossless_levers = family_settings.nemochonk_smode_levers(compute_mode="lossless")
    assert lossless_levers["enabled"] is False
    assert lossless_levers["dense_trunk_verify_packs"] is None
    assert lossless_levers["q8_output_weight"] is False


# ---------------------------------------------------------------------------
# 4. 3-tier x 2-dtype Mistral 5 Nano catalog & Swift parity
# ---------------------------------------------------------------------------


def test_nemochonk_catalog_tiers_and_lookup(tmp_path: Path) -> None:
    # Existing v3.1.0 OFFICIAL_CATALOG contract remains untouched at 40 entries.
    assert len(OFFICIAL_CATALOG) == 40
    assert len(NEMOCHONK_CATALOG) == 6
    assert len(ALL_CATALOG_MODELS) == len(OFFICIAL_CATALOG) + len(NEMOCHONK_CATALOG)
    assert len(NEMOCHONK_PACK_IDENTITIES) == 6

    bf16_entries = [m for m in NEMOCHONK_CATALOG if not m.id.endswith("-fp16")]
    fp16_entries = [m for m in NEMOCHONK_CATALOG if m.id.endswith("-fp16")]
    assert [m.id for m in bf16_entries] == [
        "mistral5-nano-bare-speed",
        "mistral5-nano-optimized-speed",
        "mistral5-nano-optimized-quality",
    ]
    assert [m.id for m in fp16_entries] == [
        "mistral5-nano-bare-speed-fp16",
        "mistral5-nano-optimized-speed-fp16",
        "mistral5-nano-optimized-quality-fp16",
    ]

    # Monotone RAM floors and disk sizes across Bare-Speed < Opt-Speed < Opt-Quality.
    assert [m.peak_memory_gib for m in bf16_entries] == [56.0, 60.0, 66.0]
    assert [m.peak_memory_gib for m in fp16_entries] == [56.0, 60.0, 66.0]
    assert bf16_entries[0].size_bytes < bf16_entries[1].size_bytes < bf16_entries[2].size_bytes

    for m in NEMOCHONK_CATALOG:
        assert m.supports_vision is True
        assert m.vision_required is True
        assert m.expected_vision_tensors == 276
        assert m.mtp_depth == 3
        assert m.drafter_modes == ("mtp", "dflash2")
        expected_drafter = "mtp" if m.id.endswith("-fp16") else "dflash2"
        assert m.default_drafter == expected_drafter
        assert m.dflash2_repo_id == "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2"
        assert catalog_model_with_id(m.id) is m
        assert catalog_model_for_repo(m.hf_model_id) is m
        assert catalog_model_matching(m.hf_model_id) is m

    oq_pack = catalog_model_matching("mistralai/NemoChonk-Nano-95B-A7B-Preview")
    assert oq_pack is not None and oq_pack.id == "mistral5-nano-optimized-quality"
    pack_dir = tmp_path / "Youssofal--Mistral-5-Nano-MTPLX-Optimized-Quality"
    pack_dir.mkdir()
    (pack_dir / "mtplx-pack.json").write_text(
        json.dumps(
            {
                "source": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "display_name": "Mistral 5 Nano Optimized Quality",
                "recipe": "optimized-quality",
                "precision_variant": None,
            }
        ),
        encoding="utf-8",
    )
    assert pack_identity_problem(pack_dir, oq_pack) is None
    # Wrong tier manifest inside an Opt-Quality directory must be caught.
    (pack_dir / "mtplx-pack.json").write_text(
        json.dumps(
            {
                "source": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "display_name": "Mistral 5 Nano Bare Speed",
                "recipe": "bare-speed",
                "precision_variant": None,
            }
        ),
        encoding="utf-8",
    )
    assert pack_identity_problem(pack_dir, oq_pack) is not None


def test_nemochonk_catalog_matches_swift_byte_for_byte() -> None:
    swift_path = (
        Path(__file__).resolve().parents[1]
        / "apps"
        / "MTPLXApp"
        / "Sources"
        / "MTPLXAppCore"
        / "Models"
        / "MTPLXModelOption.swift"
    )
    swift_src = swift_path.read_text(encoding="utf-8")

    # Locate nemochonkCatalog block inside MTPLXModelOption.swift.
    start_idx = swift_src.index("public static let nemochonkCatalog: [MTPLXModelOption] = [")
    end_idx = swift_src.index("public static let allCatalogModels:", start_idx)
    block = swift_src[start_idx:end_idx]

    ids = re.findall(r'id:\s*"([^"]+)"', block)
    repos = re.findall(r'hfModelID:\s*"([^"]+)"', block)
    sizes = [int(s.replace("_", "")) for s in re.findall(r"sizeBytes:\s*([0-9_]+)", block)]
    peaks = [float(p) for p in re.findall(r"peakMemoryGiB:\s*([0-9.]+)", block)]
    vision_flags = re.findall(r"supportsVision:\s*(true|false)", block)
    mtp_depths = [int(d) for d in re.findall(r"mtpDepth:\s*(\d+)", block)]
    dflash_repos = re.findall(r'dflash2RepoID:\s*"([^"]+)"', block)

    assert ids == [m.id for m in NEMOCHONK_CATALOG]
    assert repos == [m.hf_model_id for m in NEMOCHONK_CATALOG]
    assert sizes == [m.size_bytes for m in NEMOCHONK_CATALOG]
    assert peaks == [m.peak_memory_gib for m in NEMOCHONK_CATALOG]
    assert vision_flags == ["true"] * len(NEMOCHONK_CATALOG)
    assert mtp_depths == [3] * len(NEMOCHONK_CATALOG)
    assert dflash_repos == [m.dflash2_repo_id for m in NEMOCHONK_CATALOG]
