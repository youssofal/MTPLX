"""Pure-CPU unit tests for Gemma 4 vision-tower grafting and validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mtplx.vision import vision_spec_for_model_dir
from mtplx.vision_graft import (
    VISION_FILE,
    VisionGraftError,
    expected_gemma4_vision_keys,
    graft_vision_tower,
    is_gemma4_vision_config,
    validate_gemma4_vision_artifact,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_raw_safetensors(
    path: Path, specs: dict[str, tuple[str, list[int]]]
) -> None:
    """Write a valid safetensors file using zero-filled raw bytes (pure CPU, no MLX)."""
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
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
            # Deterministic non-zero byte pattern per tensor for byte-copy parity check.
            out.write(bytes([(idx + 1) % 251]) * nbytes)


def _tiny_gemma4_config(
    *,
    num_layers: int = 2,
    standardize: bool = True,
    use_clipped_linears: bool = False,
) -> dict:
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "image_token_id": 258880,
        "video_token_id": 258884,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "vision_soft_tokens_per_image": 280,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "use_bidirectional_attention": "vision",
        },
        "vision_config": {
            "model_type": "gemma4_vision",
            "dtype": "bfloat16",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 16,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 16,
            "default_output_length": 280,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
            "standardize": standardize,
            "use_clipped_linears": use_clipped_linears,
        },
    }


def _gemma4_tensor_specs(
    config: dict,
    *,
    vision_prefix: str = "model.vision_tower.",
    embed_prefix: str = "model.embed_vision.",
    dtype: str = "BF16",
    include_embed_vision: bool = True,
    include_unused_clips: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    vcfg = config["vision_config"]
    vh = int(vcfg["hidden_size"])
    vi = int(vcfg["intermediate_size"])
    ps = int(vcfg["patch_size"])
    pos = int(vcfg["position_embedding_size"])
    nh = int(vcfg["num_attention_heads"])
    nkv = int(vcfg["num_key_value_heads"])
    hd = int(vcfg["head_dim"])
    th = int(config["text_config"]["hidden_size"])

    specs: dict[str, tuple[str, list[int]]] = {
        "model.language_model.embed_tokens.weight": (dtype, [16, th]),
        f"{vision_prefix}patch_embedder.input_proj.weight": (dtype, [vh, 3 * ps * ps]),
        f"{vision_prefix}patch_embedder.position_embedding_table": (dtype, [2, pos, vh]),
    }
    if include_embed_vision:
        specs[f"{embed_prefix}embedding_projection.weight"] = (dtype, [th, vh])
    if vcfg.get("standardize"):
        specs[f"{vision_prefix}std_bias"] = (dtype, [vh])
        specs[f"{vision_prefix}std_scale"] = (dtype, [vh])

    for i in range(int(vcfg["num_hidden_layers"])):
        b = f"{vision_prefix}encoder.layers.{i}."
        specs[f"{b}input_layernorm.weight"] = (dtype, [vh])
        specs[f"{b}post_attention_layernorm.weight"] = (dtype, [vh])
        specs[f"{b}pre_feedforward_layernorm.weight"] = (dtype, [vh])
        specs[f"{b}post_feedforward_layernorm.weight"] = (dtype, [vh])
        specs[f"{b}self_attn.q_norm.weight"] = (dtype, [hd])
        specs[f"{b}self_attn.k_norm.weight"] = (dtype, [hd])
        specs[f"{b}self_attn.q_proj.linear.weight"] = (dtype, [nh * hd, vh])
        specs[f"{b}self_attn.k_proj.linear.weight"] = (dtype, [nkv * hd, vh])
        specs[f"{b}self_attn.v_proj.linear.weight"] = (dtype, [nkv * hd, vh])
        specs[f"{b}self_attn.o_proj.linear.weight"] = (dtype, [vh, nh * hd])
        specs[f"{b}mlp.gate_proj.linear.weight"] = (dtype, [vi, vh])
        specs[f"{b}mlp.up_proj.linear.weight"] = (dtype, [vi, vh])
        specs[f"{b}mlp.down_proj.linear.weight"] = (dtype, [vh, vi])
        if vcfg.get("use_clipped_linears") or include_unused_clips:
            for stem in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                for bound in ("input_min", "input_max", "output_min", "output_max"):
                    specs[f"{b}{stem}.{bound}"] = (dtype, [1])
    return specs


def _write_gemma4_source(
    source: Path,
    config: dict,
    *,
    dtype: str = "BF16",
    include_embed_vision: bool = True,
    include_processor: bool = True,
    include_unused_clips: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    _write_json(source / "config.json", config)
    if include_processor:
        _write_json(
            source / "processor_config.json",
            {
                "processor_class": "Gemma4Processor",
                "image_seq_length": 280,
                "image_processor": {
                    "image_processor_type": "Gemma4ImageProcessor",
                    "patch_size": config["vision_config"]["patch_size"],
                    "pooling_kernel_size": config["vision_config"]["pooling_kernel_size"],
                    "max_soft_tokens": 280,
                    "do_rescale": True,
                    "do_normalize": False,
                },
            },
        )
    specs = _gemma4_tensor_specs(
        config,
        dtype=dtype,
        include_embed_vision=include_embed_vision,
        include_unused_clips=include_unused_clips,
    )
    _write_raw_safetensors(source / "model-00001-of-00002.safetensors", specs)
    _write_json(
        source / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 1234},
            "weight_map": {k: "model-00001-of-00002.safetensors" for k in specs},
        },
    )
    return specs


def _write_gemma4_pair_destination(pair_root: Path, config: dict) -> Path:
    target = pair_root / "target"
    text_only_cfg = {k: v for k, v in config.items() if k != "vision_config"}
    _write_json(target / "config.json", text_only_cfg)
    _write_raw_safetensors(
        target / "model-00001-of-00004.safetensors",
        {"language_model.model.embed_tokens.weight": ("BF16", [16, 64])},
    )
    _write_json(
        target / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 2048, "total_parameters": 1024},
            "weight_map": {
                "language_model.model.embed_tokens.weight": "model-00001-of-00004.safetensors"
            },
        },
    )
    _write_json(
        pair_root / "mtplx_pair.json",
        {
            "format_version": 1,
            "layout": {"target": "target", "assistant": "assistant"},
        },
    )
    return target


def test_expected_gemma4_31b_exact_356_keys():
    """Verify exact 356-tensor schema matching google/gemma-4-31B-it (27 layers)."""
    cfg_31b = _tiny_gemma4_config(num_layers=27, standardize=True, use_clipped_linears=False)
    assert is_gemma4_vision_config(cfg_31b)
    keys = expected_gemma4_vision_keys(cfg_31b)
    # 27 * 13 encoder + 2 patch_embedder + 2 std + 1 embed_vision = 356
    assert len(keys) == 356
    assert "embed_vision.embedding_projection.weight" in keys
    assert "vision_tower.std_bias" in keys
    assert "vision_tower.std_scale" in keys
    assert "vision_tower.patch_embedder.input_proj.weight" in keys
    assert "vision_tower.patch_embedder.position_embedding_table" in keys


def test_expected_gemma4_keys_with_clipped_linears_and_no_standardize():
    cfg = _tiny_gemma4_config(num_layers=2, standardize=False, use_clipped_linears=True)
    keys = expected_gemma4_vision_keys(cfg)
    # 2 * (13 + 7*4) + 2 patch_embedder + 1 embed_vision = 85
    assert len(keys) == 85
    assert "vision_tower.std_bias" not in keys
    assert "vision_tower.encoder.layers.0.self_attn.q_proj.input_min" in keys


def test_graft_gemma4_pair_root_normalizes_prefixes_and_validates(tmp_path):
    """Grafting into an assistant-pair root targets layout.target, copies both
    vision_tower.* and embed_vision.*, strips unused clip bounds, copies
    processor_config.json (without preprocessor_config.json), and validates cleanly."""
    cfg = _tiny_gemma4_config(num_layers=2, standardize=True, use_clipped_linears=False)
    source = tmp_path / "upstream-gemma4"
    pair_root = tmp_path / "Gemma4-MTPLX-Optimized-Speed"
    _write_gemma4_source(source, cfg, include_unused_clips=True)
    target = _write_gemma4_pair_destination(pair_root, cfg)

    report = graft_vision_tower(source, pair_root, verify_load=True)
    assert report["status"] == "grafted"
    assert report["family"] == "gemma4"
    assert report["destination"] == str(target)
    assert report["prefix"] == "model.vision_tower."
    assert report["embed_prefix"] == "model.embed_vision."
    assert report["embed_vision_tensors"] == 1
    # 2 * 13 + 2 patch_embedder + 2 std + 1 embed_vision = 31 (unused clips stripped!)
    assert report["tensors"] == 31
    assert report["verified"]["gemma4_artifact"] is True
    assert "processor_config.json" in report["sidecars"]
    assert (target / VISION_FILE).is_file()
    assert (target / "processor_config.json").is_file()

    # Check index keys normalized to mlx-vlm layout (vision_tower.* + embed_vision.*)
    idx = json.loads((target / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    assert wm["embed_vision.embedding_projection.weight"] == VISION_FILE
    assert wm["vision_tower.patch_embedder.input_proj.weight"] == VISION_FILE
    assert not any(k.startswith("model.vision_tower.") for k in wm)
    assert not any(k.endswith(".input_min") for k in wm)

    # Check config.json preserves vision_config (without dtype) and Gemma 4 token IDs
    dest_cfg = json.loads((target / "config.json").read_text())
    assert dest_cfg["vision_config"]["model_type"] == "gemma4_vision"
    assert "dtype" not in dest_cfg["vision_config"]
    assert dest_cfg["boi_token_id"] == 255999
    assert dest_cfg["eoi_token_id"] == 258882
    assert dest_cfg["image_token_id"] == 258880

    # Strict validation passes both from pair_root and target/
    val = validate_gemma4_vision_artifact(pair_root, expected_dtype="BF16")
    assert val["ok"] is True
    assert val["vision_tensors"] == 30
    assert val["embed_vision_tensors"] == 1
    assert val["dtypes"] == {"BF16": 31}

    # Safety: vision_spec_for_model_dir must stay None until Gemma 4 runtime adapter lands
    # so mtplx/server/openai.py never tries to load Gemma 4 weights into Qwen3VLVisionTower.
    assert vision_spec_for_model_dir(target) is None

    # Idempotent second call
    second = graft_vision_tower(source, pair_root, verify_load=True)
    assert second["status"] == "already-present"


def test_graft_gemma4_fails_closed_without_embed_vision(tmp_path):
    cfg = _tiny_gemma4_config(num_layers=1)
    source = tmp_path / "src"
    pair_root = tmp_path / "dst"
    _write_gemma4_source(source, cfg, include_embed_vision=False)
    _write_gemma4_pair_destination(pair_root, cfg)

    with pytest.raises(VisionGraftError, match="embed_vision"):
        graft_vision_tower(source, pair_root)


def test_graft_gemma4_fails_closed_without_processor_sidecar(tmp_path):
    cfg = _tiny_gemma4_config(num_layers=1)
    source = tmp_path / "src"
    pair_root = tmp_path / "dst"
    _write_gemma4_source(source, cfg, include_processor=False)
    _write_gemma4_pair_destination(pair_root, cfg)

    with pytest.raises(VisionGraftError, match="processor_config.json"):
        graft_vision_tower(source, pair_root)


def test_validate_gemma4_catches_dtype_mismatch_and_missing_tensor(tmp_path):
    cfg = _tiny_gemma4_config(num_layers=1)
    source = tmp_path / "src"
    pair_root = tmp_path / "dst"
    _write_gemma4_source(source, cfg, dtype="BF16")
    target = _write_gemma4_pair_destination(pair_root, cfg)
    graft_vision_tower(source, pair_root, verify_load=True)

    with pytest.raises(VisionGraftError, match="expected 'F16'"):
        validate_gemma4_vision_artifact(pair_root, expected_dtype="F16")

    # Drop one tensor from the index -> must fail closed
    idx_path = target / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    del idx["weight_map"]["vision_tower.std_scale"]
    idx_path.write_text(json.dumps(idx))
    with pytest.raises(VisionGraftError, match="missing 1 expected Gemma 4 vision"):
        validate_gemma4_vision_artifact(target)
