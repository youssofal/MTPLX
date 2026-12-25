"""Wave 2B (v3.3.0) CPU unit tests for Mistral 5 Nano Law 1 276-tensor Pixtral
vision verification, online-H32_in mathematical identity, exact MXFP8 packing,
< 4 GB row-tiled forge planning, and synthetic end-to-end 3-tier forge.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.commands import forge_nemochonk as fn
from mtplx.quant_hadamard import make_incoherence_signs
from mtplx.vision_graft import (
    NEMOCHONK_VISION_TENSOR_COUNT,
    VisionGraftError,
    _read_safetensors_header,
    expected_nemochonk_vision_keys,
    graft_vision_tower,
    is_nemochonk_vision_config,
    validate_nemochonk_vision_artifact,
)


def _tiny_nemochonk_params(
    *,
    text_dim: int = 64,
    latent_dim: int = 64,
    ffn_dim: int = 128,
    vocab_size: int = 128,
    vision_hidden: int = 4,
    vision_inter: int = 8,
    vision_layers: int = 30,
    patch_size: int = 2,
    spatial_merge_size: int = 2,
) -> dict:
    """Tiny CPU-friendly Mistral 5 Nano config with authentic 30-layer Pixtral (276 tensors)."""
    return {
        "dim": text_dim,
        "n_layers": 2,
        "head_dim": 32,
        "hidden_dim": ffn_dim,
        "n_heads": 2,
        "n_kv_heads": 2,
        "vocab_size": vocab_size,
        "hybrid_layer_pattern": "M-M-*",
        "gdp": {"conv_kernel_size": 4, "head_dim": 32, "n_heads": 2},
        "dsa": {"kv_lora_rank": 32, "qk_rope_head_dim": 16, "index_topk": 16},
        "residual": {"wide_residual": {"n_streams": 3}},
        "moe": {
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "expert_latent_dim": latent_dim,
            "weight_quant": "mxfp4",
        },
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {
            "hidden_size": vision_hidden,
            "intermediate_size": vision_inter,
            "num_hidden_layers": vision_layers,
            "num_attention_heads": 2,
            "num_channels": 3,
            "patch_size": patch_size,
            "spatial_merge_size": spatial_merge_size,
        },
    }


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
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


def _build_pixtral_276_tensors(
    params: dict,
    *,
    dtype: str = "BF16",
    vision_prefix: str = "vision_encoder.",
    adapter_prefix: str = "",
    drop_key: str | None = None,
    override_dtype: dict[str, str] | None = None,
    override_shape: dict[str, list[int]] | None = None,
) -> dict[str, tuple[str, list[int], bytes]]:
    vcfg = params["vision_encoder"]
    vh = int(vcfg["hidden_size"])
    vi = int(vcfg["intermediate_size"])
    vl = int(vcfg.get("num_hidden_layers") or vcfg["n_layers"])
    vc = int(vcfg["num_channels"])
    vp = int(vcfg["patch_size"])
    merge = int(vcfg["spatial_merge_size"])
    tdim = int(params["dim"])

    shapes: dict[str, list[int]] = {
        f"{vision_prefix}patch_conv.weight": [vh, vc, vp, vp],
        f"{vision_prefix}ln_pre.weight": [vh],
        f"{adapter_prefix}patch_merger.merging_layer.weight": [vh, vh * merge * merge],
        f"{adapter_prefix}pre_mm_projector_norm.weight": [vh],
        f"{adapter_prefix}vision_language_adapter.w_in.weight": [tdim, vh],
        f"{adapter_prefix}vision_language_adapter.w_out.weight": [tdim, tdim],
    }
    for i in range(vl):
        base = f"{vision_prefix}transformer.layers.{i}"
        shapes[f"{base}.attention.wq.weight"] = [vh, vh]
        shapes[f"{base}.attention.wk.weight"] = [vh, vh]
        shapes[f"{base}.attention.wv.weight"] = [vh, vh]
        shapes[f"{base}.attention.wo.weight"] = [vh, vh]
        shapes[f"{base}.attention_norm.weight"] = [vh]
        shapes[f"{base}.feed_forward.w1.weight"] = [vi, vh]
        shapes[f"{base}.feed_forward.w2.weight"] = [vh, vi]
        shapes[f"{base}.feed_forward.w3.weight"] = [vi, vh]
        shapes[f"{base}.ffn_norm.weight"] = [vh]

    assert len(shapes) == NEMOCHONK_VISION_TENSOR_COUNT

    out: dict[str, tuple[str, list[int], bytes]] = {}
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1}
    for key, shape in shapes.items():
        if key == drop_key:
            continue
        dt = (override_dtype or {}).get(key, dtype)
        sh = (override_shape or {}).get(key, shape)
        nelem = int(np.prod(sh))
        if dt == "BF16":
            raw = fn.f32_to_bf16_u16(np.full(sh, 0.25, dtype=np.float32)).tobytes()
        elif dt == "F16":
            raw = fn.f32_to_fp16_u16(np.full(sh, 0.25, dtype=np.float32)).tobytes()
        else:
            raw = b"\x01" * (nelem * dtype_bytes[dt])
        out[key] = (dt, sh, raw)
    return out


def _make_synthetic_nemochonk_checkpoint(
    root: Path,
    *,
    params: dict | None = None,
    layout: str = "mistral",
    vision_dtype: str = "BF16",
    drop_vision_key: str | None = None,
    override_vision_dtype: dict[str, str] | None = None,
    override_vision_shape: dict[str, list[int]] | None = None,
) -> tuple[Path, dict[str, np.ndarray]]:
    """Build a small valid synthetic Mistral 5 Nano checkpoint on disk."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = params or _tiny_nemochonk_params()
    tdim = int(cfg["dim"])
    ldim = int(cfg["moe"]["expert_latent_dim"])
    fdim = int(cfg["hidden_dim"])
    vocab = int(cfg["vocab_size"])

    rng = np.random.default_rng(20261219)
    truth_f32: dict[str, np.ndarray] = {}

    def mk_bf16(name: str, shape: list[int], scale: float = 0.25) -> tuple[str, list[int], bytes]:
        arr = (rng.standard_normal(shape).astype(np.float32) * scale)
        u16 = fn.f32_to_bf16_u16(arr)
        truth_f32[name] = fn.bf16_bytes_to_f32(u16)
        return ("BF16", shape, u16.tobytes())

    trunk_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "tok_embeddings.weight": mk_bf16("tok_embeddings.weight", [vocab, tdim]),
        "output.weight": mk_bf16("output.weight", [vocab, tdim]),
        "norm.weight": mk_bf16("norm.weight", [tdim]),
        # Matched H32_in linear inputs across GDP / DSA / FFN / shared / latent
        "layers.0.attention.wq.weight": mk_bf16("layers.0.attention.wq.weight", [tdim, tdim]),
        "layers.0.attention.wk.weight": mk_bf16("layers.0.attention.wk.weight", [tdim, tdim]),
        "layers.0.attention.wv.weight": mk_bf16("layers.0.attention.wv.weight", [tdim, tdim]),
        "layers.0.attention.wo_gate.weight": mk_bf16("layers.0.attention.wo_gate.weight", [tdim, tdim]),
        "layers.0.attention.wo.weight": mk_bf16("layers.0.attention.wo.weight", [tdim, tdim]),
        "layers.1.ffn.ffn.w1.weight": mk_bf16("layers.1.ffn.ffn.w1.weight", [fdim, tdim]),
        "layers.1.ffn.ffn.w2.weight": mk_bf16("layers.1.ffn.ffn.w2.weight", [tdim, fdim]),
        "layers.2.shared_experts.w1.weight": mk_bf16("layers.2.shared_experts.w1.weight", [fdim, tdim]),
        "layers.2.shared_experts.w2.weight": mk_bf16("layers.2.shared_experts.w2.weight", [tdim, fdim]),
        "layers.2.routed_expert_down_proj.weight": mk_bf16(
            "layers.2.routed_expert_down_proj.weight", [ldim, tdim]
        ),
        "layers.2.routed_expert_up_proj.weight": mk_bf16(
            "layers.2.routed_expert_up_proj.weight", [tdim, ldim]
        ),
        # Forbidden boundaries that must stay untouched (no H32_in)
        "layers.0.attention.conv1d_q.weight": mk_bf16("layers.0.attention.conv1d_q.weight", [tdim, 1, 4]),
        "layers.0.wide_residual.weight": mk_bf16("layers.0.wide_residual.weight", [4, 4]),
        "layers.0.attention_norm.weight": mk_bf16("layers.0.attention_norm.weight", [tdim]),
        # Intact MXFP4 experts (base + MTP)
        "layers.2.experts.0.w1.weight": ("U8", [64, 32], bytes(range(256)) * 8),
        "layers.2.experts.0.w1.weight_scale": ("U8", [64, 2], b"\x7f" * 128),
        "mtp_layers.0.experts.0.w1.weight": ("U8", [64, 32], bytes(range(256)) * 8),
        "mtp_layers.0.experts.0.w1.weight_scale": ("U8", [64, 2], b"\x7f" * 128),
        # MTP linear paired with qscale_weight
        "mtp_linear.weight": mk_bf16("mtp_linear.weight", [tdim, tdim]),
    }

    # Add qscale_weight (F32 UE8M0 power-of-two per 32-col block) on 2 linears:
    # one trunk linear (layers.0.attention.wo.weight) and mtp_linear.weight.
    for paired_key in ("layers.0.attention.wo.weight", "mtp_linear.weight"):
        w_arr = truth_f32[paired_key]
        blocks = w_arr.reshape(w_arr.shape[0], w_arr.shape[1] // 32, 32)
        max_abs = np.max(np.abs(blocks), axis=-1)
        # Choose exact power-of-two scales covering max_abs / 448.0
        exp = np.ceil(np.log2(np.maximum(max_abs / 224.0, 2.0**-10))).astype(np.int32)
        qscale = np.ldexp(np.ones_like(max_abs, dtype=np.float32), exp)
        qkey = paired_key[: -len(".weight")] + ".qscale_weight"
        trunk_tensors[qkey] = ("F32", list(qscale.shape), qscale.tobytes())

    vision_tensors = _build_pixtral_276_tensors(
        cfg,
        dtype=vision_dtype,
        drop_key=drop_vision_key,
        override_dtype=override_vision_dtype,
        override_shape=override_vision_shape,
    )

    if layout == "mistral":
        (root / "params.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        shard_trunk = "consolidated-00001.safetensors"
        shard_vision = "consolidated-00002.safetensors"
        index_name = "consolidated.safetensors.index.json"
    else:
        cfg_out = dict(cfg)
        cfg_out["model_type"] = "nemochonk"
        cfg_out["vision_config"] = dict(cfg["vision_encoder"], model_type="pixtral")
        (root / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
        shard_trunk = "model-00001.safetensors"
        shard_vision = "model-00002.safetensors"
        index_name = "model.safetensors.index.json"

    _write_safetensors(root / shard_trunk, trunk_tensors)
    _write_safetensors(root / shard_vision, vision_tensors)
    weight_map = {k: shard_trunk for k in trunk_tensors}
    weight_map.update({k: shard_vision for k in vision_tensors})
    (root / index_name).write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root, truth_f32


# ---------------------------------------------------------------------------
# 1. Law 1: 276-tensor Pixtral vision verification & fail-closed guards
# ---------------------------------------------------------------------------


def test_vision_graft_validates_276_pixtral_tensors_bf16_and_fp16(tmp_path: Path) -> None:
    # Official Mistral layout (params.json + consolidated.safetensors.index.json, BF16)
    src_bf16, _ = _make_synthetic_nemochonk_checkpoint(
        tmp_path / "nano-mistral-bf16", layout="mistral", vision_dtype="BF16"
    )
    assert is_nemochonk_vision_config(_tiny_nemochonk_params()) is True
    assert len(expected_nemochonk_vision_keys(_tiny_nemochonk_params())) == 276

    report_bf16 = validate_nemochonk_vision_artifact(src_bf16, expected_dtype="BF16")
    assert report_bf16["ok"] is True
    assert report_bf16["family"] == "nemochonk"
    assert report_bf16["total_tensors"] == 276
    assert report_bf16["dtypes"] == {"BF16": 276}

    # Forged MTPLX layout (config.json + model.safetensors.index.json, F16 M1-M2 sibling)
    src_f16, _ = _make_synthetic_nemochonk_checkpoint(
        tmp_path / "nano-mtplx-f16", layout="mtplx", vision_dtype="F16"
    )
    report_f16 = validate_nemochonk_vision_artifact(src_f16, expected_dtype="F16")
    assert report_f16["ok"] is True
    assert report_f16["total_tensors"] == 276
    assert report_f16["dtypes"] == {"F16": 276}


def test_vision_graft_fails_closed_on_275_tensors_bad_dtype_or_bad_shape(tmp_path: Path) -> None:
    # Missing 1 of 276 tensors (275 total) -> MUST fail closed
    dropped_dir, _ = _make_synthetic_nemochonk_checkpoint(
        tmp_path / "nano-275",
        drop_vision_key="vision_encoder.transformer.layers.29.ffn_norm.weight",
    )
    with pytest.raises(VisionGraftError, match="missing 1 of 276"):
        validate_nemochonk_vision_artifact(dropped_dir)

    # Quantized U8 vision tensor -> MUST fail closed
    bad_dtype_dir, _ = _make_synthetic_nemochonk_checkpoint(
        tmp_path / "nano-u8-vision",
        override_vision_dtype={"vision_encoder.transformer.layers.0.attention.wq.weight": "U8"},
    )
    with pytest.raises(VisionGraftError, match="invalid dtype"):
        validate_nemochonk_vision_artifact(bad_dtype_dir)

    # Mismatched expected dtype (BF16 when F16 required) -> MUST fail closed
    bf16_dir, _ = _make_synthetic_nemochonk_checkpoint(tmp_path / "nano-bf16-only")
    with pytest.raises(VisionGraftError, match="expected 'F16'"):
        validate_nemochonk_vision_artifact(bf16_dir, expected_dtype="F16")

    # Wrong shape on adapter tensor -> MUST fail closed
    bad_shape_dir, _ = _make_synthetic_nemochonk_checkpoint(
        tmp_path / "nano-bad-shape",
        override_vision_shape={"vision_language_adapter.w_out.weight": [64, 32]},
    )
    with pytest.raises(VisionGraftError, match="has shape"):
        validate_nemochonk_vision_artifact(bad_shape_dir)


def test_vision_graft_copies_all_276_pixtral_tensors(tmp_path: Path) -> None:
    src, _ = _make_synthetic_nemochonk_checkpoint(tmp_path / "src-nano", layout="mistral")
    dst = tmp_path / "dst-text-only"
    dst.mkdir()
    cfg = dict(_tiny_nemochonk_params())
    cfg.pop("vision_encoder")
    cfg["model_type"] = "nemochonk"
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_safetensors(
        dst / "model-00001.safetensors",
        {"tok_embeddings.weight": ("BF16", [128, 64], b"\x00" * (128 * 64 * 2))},
    )
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 128 * 64 * 2},
                "weight_map": {"tok_embeddings.weight": "model-00001.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    rep = graft_vision_tower(src, dst, verify_load=False)
    assert rep["status"] == "grafted"
    assert rep["family"] == "nemochonk"
    assert rep["tensors"] == 276
    assert rep["verified"]["total_tensors"] == 276
    assert rep["verified"]["dtypes"] == {"BF16": 276}


# ---------------------------------------------------------------------------
# 2. Online H32_in mathematical identity: (W R^T)(R x) == W x (CPU only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sign_mode", ["sandwich", "pre"])
@pytest.mark.parametrize("out_dim,in_dim", [(64, 768), (96, 3072), (32, 12288)])
def test_online_h32_in_unquantized_mathematical_identity(
    sign_mode: str,
    out_dim: int,
    in_dim: int,
) -> None:
    rng = np.random.default_rng(1000 + in_dim)
    # Xavier-scaled weights (O(1) output magnitude across 768 / 3072 / 12288 dims)
    w_np = (rng.standard_normal((out_dim, in_dim)) / np.sqrt(in_dim)).astype(np.float32)
    x_np = rng.standard_normal((5, in_dim)).astype(np.float32)

    with mx.stream(mx.cpu):
        signs = make_incoherence_signs(in_dim, seed=f"nano-id:{sign_mode}:{in_dim}", dtype=mx.int8)
        mx.eval(signs)
    w_rot = fn.apply_online_h32_in_weight(w_np, signs, sign_mode=sign_mode, use_metal=False)
    x_rot = fn.apply_online_h32_in_activation(x_np, signs, sign_mode=sign_mode, use_metal=False)

    ref = x_np @ w_np.T
    got = np.asarray(x_rot, dtype=np.float32) @ np.asarray(w_rot, dtype=np.float32).T
    max_abs_err = float(np.max(np.abs(got - ref)))
    assert max_abs_err < 1e-4, f"H32_in identity drifted: max_abs_err={max_abs_err}"


# ---------------------------------------------------------------------------
# 3. Tensor boundary classifier & exact Mistral MXFP8 conversion
# ---------------------------------------------------------------------------


def test_classify_nemochonk_tensor_respects_h32_boundaries() -> None:
    # Matched linear inputs that MUST receive H32_in
    allowed_heavy = [
        "layers.0.attention.wq.weight",
        "layers.0.attention.wk.weight",
        "layers.0.attention.wv.weight",
        "layers.0.attention.wo_gate.weight",
        "layers.0.attention.wo.weight",
        "layers.5.attention.indexer.wq_b.weight",
        "layers.1.ffn.ffn.w1.weight",
        "layers.1.ffn.ffn.w2.weight",
        "layers.10.shared_experts.w1.weight",
        "layers.10.shared_experts.w2.weight",
    ]
    for key in allowed_heavy:
        cat, seed = fn.classify_nemochonk_tensor(key)
        assert cat == "h32_linear_heavy", key
        assert seed is not None

    # wq/wk/wv/wo_gate share one online R x transform per layer
    seeds = {
        fn.classify_nemochonk_tensor(f"layers.0.attention.{proj}.weight")[1]
        for proj in ("wq", "wk", "wv", "wo_gate")
    }
    assert len(seeds) == 1

    for key in ("layers.10.routed_expert_down_proj.weight", "layers.10.routed_expert_up_proj.weight"):
        cat, seed = fn.classify_nemochonk_tensor(key)
        assert cat == "h32_linear_latent", key
        assert seed is not None

    assert fn.classify_nemochonk_tensor("output.weight")[0] == "h32_linear_output"

    # Forbidden boundaries that MUST NEVER receive H32_in
    forbidden_checks = {
        "tok_embeddings.weight": "tok_embeddings",
        "layers.0.attention.conv1d_q.weight": "structural_untouched",
        "layers.0.wide_residual.weight": "structural_untouched",
        "layers.0.shortcut_moe_reader.weight": "structural_untouched",
        "layers.0.attention_norm.weight": "structural_untouched",
        "norm.weight": "structural_untouched",
        "layers.10.experts.511.w1.weight": "expert_mxfp4",
        "layers.10.experts.511.w1.weight_scale": "expert_mxfp4",
        "mtp_layers.0.experts.0.w2.weight": "expert_mxfp4",
        "mtp_linear.weight": "mtp",
        "layers.0.attention.wo.qscale_weight": "qscale_weight",
        "vision_encoder.patch_conv.weight": "vision_pixtral",
        "patch_merger.merging_layer.weight": "vision_pixtral",
        "vision_language_adapter.w_out.weight": "vision_pixtral",
    }
    for key, expected_cat in forbidden_checks.items():
        cat, seed = fn.classify_nemochonk_tensor(key)
        assert cat == expected_cat, f"{key}: got {cat}, want {expected_cat}"
        assert seed is None, f"{key} must never receive H32_in sign seed"


def test_exact_mxfp8_from_qscale_round_trip() -> None:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((64, 128)).astype(np.float32) * 0.5
    blocks = w.reshape(64, 4, 32)
    max_abs = np.max(np.abs(blocks), axis=-1)
    exp = np.ceil(np.log2(np.maximum(max_abs / 224.0, 2.0**-10))).astype(np.int32)
    qscale = np.ldexp(np.ones_like(max_abs, dtype=np.float32), exp)

    fp8_u8, scale_u8 = fn.quantize_mxfp8_from_qscale(w, qscale, block_size_in=32)
    assert fp8_u8.shape == (64, 128) and fp8_u8.dtype == np.uint8
    assert scale_u8.shape == (64, 4) and scale_u8.dtype == np.uint8
    # Size reduction: BF16 (2 B/elem) -> FP8 + 1/32 scale (1.03125 B/elem)
    assert fp8_u8.nbytes + scale_u8.nbytes < w.size * 2 * 0.55

    rec = fn.dequantize_mxfp8(fp8_u8, scale_u8, block_size_in=32)
    rel_rms = float(np.linalg.norm(rec - w) / np.linalg.norm(w))
    assert rel_rms < 0.03


# ---------------------------------------------------------------------------
# 4. Disk floor preflight & < 4 GB row-tiled [262144, 3072] dry-run gate
# ---------------------------------------------------------------------------


def test_disk_space_floor_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Requesting 1 Exabyte must fail closed cleanly.
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        fn.check_disk_space_floor(tmp_path, min_free_bytes=1024**6)

    src, _ = _make_synthetic_nemochonk_checkpoint(tmp_path / "src")
    dst = tmp_path / "should-not-exist"
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        fn.forge_nemochonk_pack(
            src,
            dst,
            recipe="optimized-quality",
            dry_run=False,
            min_free_disk_bytes=1024**6,
        )
    assert not dst.exists()

    # Simulate exactly 60 GiB free on the real official snapshot: non-symlink packs
    # MUST fail disk_ok and refuse before writing, while zero-copy BF16 Opt-Quality
    # excludes symlinked weights and needs only 60 GiB + metadata (~103 MiB).
    real_snap = Path(
        "/Users/youssof/Models/hf/hub/"
        "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
        "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
    )
    assert real_snap.is_dir()

    sixty_gib = 60 * (1024**3)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=200 * (1024**3), used=140 * (1024**3), free=sixty_gib),
    )
    for recipe, precision in (
        ("bare-speed", "bf16"),
        ("optimized-speed", "bf16"),
        ("optimized-quality", "fp16"),
        ("optimized-speed", "fp16"),
    ):
        plan = fn.plan_nemochonk_forge(
            real_snap,
            tmp_path / f"sim-{recipe}-{precision}",
            recipe=recipe,
            precision=precision,
        )
        assert plan.disk_ok is False
        assert plan.staged_physical_output_bytes > 50_000_000_000
        # Per-shard spool stays bounded <= SHARD_TARGET_BYTES (~5 GB), never cumulative.
        assert 0 < plan.peak_spool_bytes <= fn.SHARD_TARGET_BYTES
        assert plan.required_disk_bytes == (
            plan.disk_floor_bytes
            + plan.staged_physical_output_bytes
            + plan.peak_spool_bytes
            + plan.metadata_bytes
        )
        with pytest.raises(RuntimeError, match="Insufficient free disk space"):
            fn.forge_nemochonk_pack(
                real_snap,
                tmp_path / f"exec-{recipe}-{precision}",
                recipe=recipe,
                precision=precision,
                dry_run=False,
            )

    # Zero-copy BF16 Optimized-Quality excludes symlinked shards: staged=0, spool=0.
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(
            total=200 * (1024**3),
            used=139 * (1024**3),
            free=sixty_gib + 512 * (1024**2),
        ),
    )
    oq_bf16 = fn.plan_nemochonk_forge(
        real_snap,
        tmp_path / "sim-oq-bf16",
        recipe="optimized-quality",
        precision="bf16",
    )
    assert oq_bf16.staged_physical_output_bytes == 0
    assert oq_bf16.peak_spool_bytes == 0
    assert oq_bf16.metadata_bytes > 0
    assert oq_bf16.disk_ok is True


def test_per_shard_spool_is_deleted_after_each_shard_flush(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-shard forging flushes and removes each shard's spool immediately."""
    src, _ = _make_synthetic_nemochonk_checkpoint(tmp_path / "src-multishard")
    out = tmp_path / "out-multishard"

    # Force multiple shards so flush_shard runs repeatedly.
    monkeypatch.setattr(fn, "SHARD_TARGET_BYTES", 8192)
    observed_spools_during_write: list[list[str]] = []
    orig_write = fn._write_safetensors_shard

    def spy_write(path: Path, entries: list) -> None:
        scratch_dir = path.parent.parent
        observed_spools_during_write.append(
            sorted(p.name for p in scratch_dir.glob("*.spool"))
        )
        orig_write(path, entries)

    monkeypatch.setattr(fn, "_write_safetensors_shard", spy_write)
    res = fn.forge_nemochonk_pack(
        src,
        out,
        recipe="bare-speed",
        precision="bf16",
        row_tile=32,
        min_free_disk_bytes=1,
        use_metal=False,
    )
    assert res["status"] == "forged"
    # Multiple shards were emitted and at most 1 per-shard spool existed at any write.
    assert len(observed_spools_during_write) >= 3
    assert all(len(spools) <= 1 for spools in observed_spools_during_write)
    assert not list(out.glob("*.spool"))


def test_forge_module_cli_help_and_dry_run_json_subprocess(tmp_path: Path) -> None:
    """Verify `python -B -m mtplx.commands.forge_nemochonk` executes via __main__."""
    help_proc = subprocess.run(
        [sys.executable, "-B", "-m", "mtplx.commands.forge_nemochonk", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "mtplx-forge-nemochonk" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout
    assert "--dflash2-repo" in help_proc.stdout

    src, _ = _make_synthetic_nemochonk_checkpoint(tmp_path / "cli-src")
    unused_out = tmp_path / "cli-unused-out"
    dry_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "mtplx.commands.forge_nemochonk",
            "--source",
            str(src),
            "--output",
            str(unused_out),
            "--recipe",
            "bare-speed",
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    payload = json.loads(dry_proc.stdout)
    assert payload["status"] == "dry-run"
    assert payload["plan"]["vision_tensors"] == 276
    assert payload["plan"]["vision_verified"] is True
    assert payload["plan"]["required_disk_bytes"] > 0
    assert not unused_out.exists()


def test_row_tiled_262144x3072_dry_run_stays_strictly_under_4gb_ram(tmp_path: Path) -> None:
    """Header-only dry-run simulating full Nano [262144, 3072] vocab/output tables."""
    src = tmp_path / "header-only-nano"
    src.mkdir()
    cfg = _tiny_nemochonk_params(text_dim=3072, vocab_size=262144, vision_hidden=4, vision_inter=8)
    (src / "params.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Write real 276 tiny vision tensors so Law 1 validation passes authentically.
    vision_tensors = _build_pixtral_276_tensors(cfg, dtype="BF16")
    _write_safetensors(src / "consolidated-00002.safetensors", vision_tensors)

    # Write a header-only shard declaring full [262144, 3072] BF16 tok_embeddings & output
    # (dry-run never reads bulk tensor payloads; offsets match full table sizes in header).
    full_table_bytes = 262144 * 3072 * 2  # 1,610,612,736 bytes (~1.5 GiB each)
    fake_header = {
        "__metadata__": {"format": "mlx"},
        "tok_embeddings.weight": {
            "dtype": "BF16",
            "shape": [262144, 3072],
            "data_offsets": [0, full_table_bytes],
        },
        "output.weight": {
            "dtype": "BF16",
            "shape": [262144, 3072],
            "data_offsets": [full_table_bytes, 2 * full_table_bytes],
        },
    }
    enc = json.dumps(fake_header, separators=(",", ":")).encode("utf-8")
    with (src / "consolidated-00001.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(enc)))
        fh.write(enc)

    weight_map = {
        "tok_embeddings.weight": "consolidated-00001.safetensors",
        "output.weight": "consolidated-00001.safetensors",
    }
    weight_map.update({k: "consolidated-00002.safetensors" for k in vision_tensors})
    (src / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    for recipe in fn.RECIPES:
        for precision in fn.PRECISION_VARIANTS:
            plan = fn.plan_nemochonk_forge(
                src,
                tmp_path / f"out-{recipe}-{precision}",
                recipe=recipe,
                precision=precision,
                row_tile=4096,
                min_free_disk_bytes=1,
            )
            assert plan.vision_verified is True
            assert plan.vision_tensors == 276
            assert plan.estimated_peak_ram_bytes < fn.MAX_PEAK_WORKING_RAM_BYTES
            by_key = {a.key: a for a in plan.actions}
            if recipe in ("bare-speed", "optimized-speed"):
                assert by_key["output.weight"].action == "h32_affine"
                assert by_key["output.weight"].row_tiles == 262144 // 4096
            if recipe == "bare-speed":
                assert by_key["tok_embeddings.weight"].action == "plain_affine"
                assert by_key["tok_embeddings.weight"].row_tiles == 262144 // 4096

    # Dry-run CLI entry point returns 0 and valid JSON.
    rc = fn.main(
        [
            "--source",
            str(src),
            "--output",
            str(tmp_path / "cli-out"),
            "--recipe",
            "bare-speed",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    assert not (tmp_path / "cli-out").exists()

    # Excessive row_tile that would exceed the 4 GiB ceiling MUST raise.
    with pytest.raises(RuntimeError, match="4.0 GiB safety ceiling"):
        fn.plan_nemochonk_forge(
            src,
            tmp_path / "too-big-tile",
            recipe="optimized-speed",
            row_tile=262144,
            min_free_disk_bytes=1,
        )


# ---------------------------------------------------------------------------
# 5. End-to-end synthetic CPU forge across all 3 tiers + FP16 + DFlash2
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_3_tier_and_fp16_forge(tmp_path: Path) -> None:
    src, truth_f32 = _make_synthetic_nemochonk_checkpoint(tmp_path / "src-nano")

    # Synthetic DFlash2 sidecar directory
    dflash = tmp_path / "dflash2-sidecar"
    dflash.mkdir()
    (dflash / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")
    _write_safetensors(dflash / "model.safetensors", {"draft.weight": ("BF16", [4, 4], b"\x00" * 32)})

    # 1) Optimized-Quality BF16: unchanged weights + DFlash2 sidecar + 276 BF16 vision
    out_oq = tmp_path / "out-opt-quality"
    res_oq = fn.forge_nemochonk_pack(
        src,
        out_oq,
        recipe="optimized-quality",
        precision="bf16",
        dflash2_dir=dflash,
        dflash2_repo="example-org/nano-dflash2-drafter",
        dflash2_revision="58774b4a72a1",
        row_tile=32,
        min_free_disk_bytes=1,
        use_metal=False,
    )
    assert res_oq["status"] == "forged"
    assert res_oq["vision_audit"]["total_tensors"] == 276
    from mtplx.hf_loader import inspect_required_pack_files

    shard = out_oq / "consolidated-00001.safetensors"
    assert not shard.is_symlink()
    assert shard.read_bytes() == (src / shard.name).read_bytes()
    assert inspect_required_pack_files(out_oq)["ok"]
    assert (out_oq / "block_drafter").is_symlink()
    manifest_oq = json.loads((out_oq / "mtplx-pack.json").read_text(encoding="utf-8"))
    assert manifest_oq["sampler"] == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005}
    assert manifest_oq["vision_tensors"] == 276
    assert manifest_oq["dflash2"]["enabled"] is True
    assert manifest_oq["dflash2"]["repo_id"] == "example-org/nano-dflash2-drafter"
    assert manifest_oq["dflash2"]["revision"] == "58774b4a72a1"

    # 2) Optimized-Speed BF16 with MXFP8 qscaled trunk packing + H32_in 8-bit g64
    out_os = tmp_path / "out-opt-speed"
    res_os = fn.forge_nemochonk_pack(
        src,
        out_os,
        recipe="optimized-speed",
        precision="bf16",
        use_mxfp8_qscaled=True,
        row_tile=32,
        min_free_disk_bytes=1,
        use_metal=False,
    )
    assert res_os["status"] == "forged"
    assert res_os["vision_audit"]["total_tensors"] == 276
    idx_os = json.loads((out_os / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm_os = idx_os["weight_map"]
    # Consumed qscale_weight tensors are dropped and replaced by MXFP8 weight_scale
    assert "layers.0.attention.wo.qscale_weight" not in wm_os
    assert "layers.0.attention.wo.weight_scale" in wm_os
    assert "mtp_linear.weight_scale" in wm_os
    # H32_in signs exist on rotated linear and NEVER on tok_embeddings / conv1d / wide_residual
    assert "layers.0.attention.wq.hadamard_in_signs" in wm_os
    assert "output.hadamard_in_signs" in wm_os
    assert "tok_embeddings.hadamard_in_signs" not in wm_os
    assert "layers.0.attention.conv1d_q.hadamard_in_signs" not in wm_os
    assert "layers.0.wide_residual.hadamard_in_signs" not in wm_os
    # MXFP4 experts remain intact U8
    exp_shard = wm_os["layers.2.experts.0.w1.weight"]
    _, exp_hdr = _read_safetensors_header(out_os / exp_shard)
    assert exp_hdr["layers.2.experts.0.w1.weight"]["dtype"] == "U8"
    wo_shard = wm_os["layers.0.attention.wo.weight"]
    _, wo_hdr = _read_safetensors_header(out_os / wo_shard)
    assert wo_hdr["layers.0.attention.wo.weight"]["dtype"] == "F8_E4M3"

    # Verify forged H32_in quantized linear actually reproduces W x accurately on CPU!
    wq_shard = out_os / wm_os["layers.0.attention.wq.weight"]
    with mx.stream(mx.cpu):
        loaded = mx.load(str(wq_shard))
        w_q = loaded["layers.0.attention.wq.weight"]
        w_s = loaded["layers.0.attention.wq.scales"]
        w_b = loaded["layers.0.attention.wq.biases"]
        signs = loaded["layers.0.attention.wq.hadamard_in_signs"]
        w_rot_rec = mx.dequantize(w_q, w_s, w_b, group_size=64, bits=8, mode="affine").astype(
            mx.float32
        )
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((4, 64)).astype(np.float32)
        x_rot = fn.apply_online_h32_in_activation(x_np, signs, use_metal=False)
        got = np.asarray(x_rot, dtype=np.float32) @ np.asarray(w_rot_rec, dtype=np.float32).T
        ref = x_np @ truth_f32["layers.0.attention.wq.weight"].T
        rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        assert rel_err < 0.02

    # 3) Bare-Speed BF16: 4-bit H32_in heavy + 8-bit H32_in latent + plain 8-bit tok_embeddings
    out_bs = tmp_path / "out-bare-speed"
    res_bs = fn.forge_nemochonk_pack(
        src,
        out_bs,
        recipe="bare-speed",
        precision="bf16",
        row_tile=32,
        min_free_disk_bytes=1,
        use_metal=False,
    )
    assert res_bs["status"] == "forged"
    cfg_bs = json.loads((out_bs / "config.json").read_text(encoding="utf-8"))
    pmap = cfg_bs["mtplx_nemochonk_precision"]
    assert pmap["layers.0.attention.wq.weight"]["bits"] == 4
    assert pmap["output.weight"]["bits"] == 4
    assert pmap["layers.2.routed_expert_down_proj.weight"]["bits"] == 8
    assert pmap["layers.2.routed_expert_up_proj.weight"]["bits"] == 8
    assert pmap["tok_embeddings.weight"]["bits"] == 8
    assert pmap["tok_embeddings.weight"]["hadamard_block"] is None

    # 4) Optimized-Quality FP16 M1-M2 sibling: all 276 vision tensors cast to F16, experts stay U8
    out_fp16 = tmp_path / "out-opt-quality-fp16"
    res_fp16 = fn.forge_nemochonk_pack(
        src,
        out_fp16,
        recipe="optimized-quality",
        precision="fp16",
        row_tile=32,
        min_free_disk_bytes=1,
        use_metal=False,
    )
    assert res_fp16["status"] == "forged"
    assert res_fp16["vision_audit"]["total_tensors"] == 276
    assert res_fp16["vision_audit"]["dtypes"] == {"F16": 276}
    idx_fp16 = json.loads((out_fp16 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    exp_shard_f16 = idx_fp16["weight_map"]["layers.2.experts.0.w1.weight"]
    _, exp_hdr_f16 = _read_safetensors_header(out_fp16 / exp_shard_f16)
    assert exp_hdr_f16["layers.2.experts.0.w1.weight"]["dtype"] == "U8"

    # What gets published names no folder of this Mac (out_oq links a local drafter, so only its audit counts)
    public = [out_oq / "vision-audit.json", *(p for out in (out_os, out_bs, out_fp16) for p in out.glob("*.json"))]
    assert not [p for p in public if str(tmp_path) in p.read_text(encoding="utf-8")]
