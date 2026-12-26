"""Synthetic tests for the 276-tensor 30L Pixtral vision tower and Law 1 parity."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.models.nemochonk import Model, ModelArgs
from mtplx.vision import (
    PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    PixtralVisionConfig,
    PixtralVisionTower,
    load_vision_tower,
    pixtral_image_placeholder_tokens,
    preprocess_pixtral_image,
    vision_spec_for_model_dir,
)
from mtplx.vision.pixtral import (
    PixtralPatchMerger,
    apply_pixtral_2d_rope,
    compute_pixtral_2d_rope_cos_sin,
)


def _tiny_vision_cfg(**overrides) -> PixtralVisionConfig:
    base = dict(
        hidden_size=32,
        num_channels=3,
        image_size=56,
        patch_size=14,
        rope_theta=10000.0,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        spatial_merge_size=2,
        text_hidden_size=64,
        rms_norm_eps=1e-5,
        add_pre_mm_projector_layer_norm=True,
        max_image_size=56,
    )
    base.update(overrides)
    return PixtralVisionConfig(**base)


def _random_tower(cfg: PixtralVisionConfig, seed: int = 19) -> PixtralVisionTower:
    mx.random.seed(seed)
    tower = PixtralVisionTower(cfg)
    updates = []
    for k, v in tree_flatten(tower.parameters()):
        if v.ndim == 1 and k.endswith("weight"):
            updates.append((k, (mx.ones(v.shape) + mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)))
        else:
            updates.append((k, (mx.random.normal(v.shape) * 0.08).astype(mx.bfloat16)))
    tower.update(tree_unflatten(updates))
    mx.eval(tower.parameters())
    return tower


def test_pixtral_30l_config_exact_276_tensor_count() -> None:
    cfg_default = PixtralVisionConfig()
    assert cfg_default.num_hidden_layers == 30
    assert cfg_default.expected_tensor_count() == 276

    # Parse both Mistral params.json (vision_encoder) and HF config.json (vision_config).
    params_json = {
        "dim": 3072,
        "vision_encoder": {
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "intermediate_size": 5632,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "spatial_merge_size": 2,
            "mm_projector_id": "patch_merge",
            "add_pre_mm_projector_layer_norm": True,
        },
    }
    parsed_params = PixtralVisionConfig.from_model_config(params_json)
    assert parsed_params.expected_tensor_count() == 276
    assert parsed_params.text_hidden_size == 3072
    assert parsed_params.head_dim == 128

    hf_json = {
        "model_type": "nemochonk",
        "hidden_size": 3072,
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "patch_size": 14,
            "image_size": 1540,
            "spatial_merge_size": 2,
        },
    }
    parsed_hf = PixtralVisionConfig.from_model_config(hf_json)
    assert parsed_hf.expected_tensor_count() == 276


def test_pixtral_patch_merger_channel_major_order() -> None:
    # Verify exact channel-major permute [gh//2, gw//2, D, 2, 2] -> [-1, D*4].
    D = 4
    merger = PixtralPatchMerger(D, spatial_merge_size=2)
    merger.merging_layer.weight = mx.eye(D * 4, dtype=mx.float32)

    gh, gw = 4, 4
    # Distinct value per (row, col, channel): r*100 + c*10 + ch
    arr = np.zeros((gh, gw, D), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            for ch in range(D):
                arr[r, c, ch] = r * 100 + c * 10 + ch
    x = mx.array(arr.reshape(gh * gw, D))
    out = np.array(merger(x, gh, gw))
    assert out.shape == (4, D * 4)

    # First merged 2x2 block covers rows {0,1} x cols {0,1}.
    # Channel-major order groups all 4 spatial entries of channel 0, then channel 1, etc.
    expected_block0 = np.array(
        [
            0, 10, 100, 110,  # ch 0 across (0,0), (0,1), (1,0), (1,1)
            1, 11, 101, 111,  # ch 1
            2, 12, 102, 112,  # ch 2
            3, 13, 103, 113,  # ch 3
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out[0], expected_block0, atol=1e-5)


def test_pixtral_2d_rope_interleaved_hw_freqs_and_norm_preservation() -> None:
    cos, sin = compute_pixtral_2d_rope_cos_sin(grid_h=3, grid_w=4, head_dim=16, theta=10000.0)
    assert cos.shape == (12, 8)
    assert sin.shape == (12, 8)

    # Position (h=0, w=0) must have cos=1, sin=0 everywhere.
    np.testing.assert_allclose(np.array(cos[0]), np.ones(8), atol=1e-6)
    np.testing.assert_allclose(np.array(sin[0]), np.zeros(8), atol=1e-6)

    # Position (h=0, w=2): first half (4 slots) is height angles (all 0); second half (4 slots) is width angles.
    sin_0_2 = np.array(sin[2])
    np.testing.assert_allclose(sin_0_2[:4], np.zeros(4), atol=1e-6)
    assert np.all(np.abs(sin_0_2[4:]) > 1e-4)

    # Orthogonal rotation preserves per-head L2 norms (x shape [B, N, H, D]).
    x = mx.random.normal((1, 12, 4, 16))
    y = apply_pixtral_2d_rope(x, cos, sin)
    mx.eval(x, y)
    np.testing.assert_allclose(
        np.linalg.norm(np.array(x), axis=-1),
        np.linalg.norm(np.array(y), axis=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_fp16_pack_survives_picture_sums_beyond_fp16() -> None:
    """The last of Mistral's 30 picture layers adds sums up to 131,000, and FP16 ends at 65,504."""
    cfg = _tiny_vision_cfg()
    tower, exact = _random_tower(cfg, seed=29), _random_tower(cfg, seed=29)
    last = tower.vision_encoder.transformer.layers[-1].feed_forward
    for linear in (last.w1, last.w2, last.w3):
        linear.weight = linear.weight * 100
    half = [(k, v.astype(mx.float16)) for k, v in tree_flatten(tower.parameters())]
    tower.load_weights(half)
    exact.load_weights([(k, v.astype(mx.float32)) for k, v in half])
    rgb = np.random.default_rng(123).integers(0, 255, size=(56, 28, 3), dtype=np.uint8)
    chw, _, _ = preprocess_pixtral_image(rgb, cfg)

    assert mx.max(mx.abs(exact.vision_encoder(chw)[0])).item() > 65504
    have, want = tower.encode_chw(chw)[0], exact.encode_chw(chw)[0]
    assert have.dtype == mx.float16  # what the text model takes
    np.testing.assert_allclose(np.array(have.astype(mx.float32)), np.array(want), rtol=2e-3, atol=2e-3)


def test_pixtral_forward_release_per_block_parity_and_multimodal_splice() -> None:
    cfg = _tiny_vision_cfg()
    tower = _random_tower(cfg, seed=29)

    # Build a synthetic RGB uint8 image (56x28 -> grid 4x2 -> merged 2x1 = 2 image tokens).
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 255, size=(56, 28, 3), dtype=np.uint8)
    chw, (gh, gw), pre_tokens = preprocess_pixtral_image(rgb, cfg)
    assert (gh, gw) == (4, 2)
    assert chw.shape == (3, 56, 28)

    # Verify per-block intermediate release gives bit-identical output vs non-releasing pass.
    emb_rel, grid_rel = tower.encode_chw(chw, release_per_block=True)
    emb_norel, grid_norel = tower.encode_chw(chw, release_per_block=False)
    mx.eval(emb_rel, emb_norel)
    assert grid_rel == grid_norel == (4, 2)
    assert emb_rel.shape == (2, cfg.text_hidden_size)
    np.testing.assert_allclose(
        np.array(emb_rel.astype(mx.float32)),
        np.array(emb_norel.astype(mx.float32)),
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify placeholder token sequence matches exact number of projected vision tokens.
    placeholders = pixtral_image_placeholder_tokens(gh, gw, cfg)
    assert placeholders == pre_tokens
    assert placeholders.count(PIXTRAL_DEFAULT_IMAGE_TOKEN_ID) == emb_rel.shape[0]
    assert placeholders[-1] == PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID
    assert PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID in placeholders

    # Splice vision embeddings into NemoChonk Model and run full multimodal forward.
    text_args = ModelArgs(
        vocab_size=128,
        hidden_size=cfg.text_hidden_size,
        intermediate_size=128,
        hybrid_layer_pattern="M-*E",
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=16,
        gdp_v_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=4,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_experts_format="dense",
        mtp_num_layers=0,
    )
    lm = Model(text_args)
    seq = mx.array([[1, 3, *placeholders, 4, 2]], dtype=mx.int32)
    spliced = lm.splice_vision_embeddings(
        seq,
        emb_rel.astype(mx.float32),
        image_token_id=PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    )
    # Check spliced slots contain the exact vision embeddings.
    img_positions = [i for i, tid in enumerate(seq[0].tolist()) if tid == PIXTRAL_DEFAULT_IMAGE_TOKEN_ID]
    assert len(img_positions) == 2
    for j, pos in enumerate(img_positions):
        np.testing.assert_allclose(
            np.array(spliced[0, pos]), np.array(emb_rel[j].astype(mx.float32)), atol=1e-5
        )
    logits = lm(seq, input_embeddings=spliced)
    mx.eval(logits)
    assert logits.shape == (1, seq.shape[1], text_args.vocab_size)
    assert np.all(np.isfinite(np.array(logits)))


def _write_synthetic_pixtral_dir(
    model_dir: Path,
    tower: PixtralVisionTower,
    cfg: PixtralVisionConfig,
    *,
    use_params_json: bool,
    drop_one_tensor: bool = False,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    # Flatten tower parameters into official Mistral consolidated names (patch_conv is OIHW).
    raw_weights: dict[str, mx.array] = {k: v for k, v in tree_flatten(tower.parameters())}
    assert len(raw_weights) == cfg.expected_tensor_count()
    if drop_one_tensor:
        raw_weights.pop("vision_language_adapter.w_out.weight")

    shard_name = "consolidated-00001-of-00001.safetensors" if use_params_json else "model.safetensors"
    mx.save_safetensors(str(model_dir / shard_name), raw_weights)

    index_name = (
        "consolidated.safetensors.index.json"
        if use_params_json
        else "model.safetensors.index.json"
    )
    (model_dir / index_name).write_text(
        json.dumps({"weight_map": {k: shard_name for k in raw_weights}}),
        encoding="utf-8",
    )

    if use_params_json:
        meta = {
            "dim": cfg.text_hidden_size,
            "vision_encoder": {
                "hidden_size": cfg.hidden_size,
                "num_channels": cfg.num_channels,
                "image_size": cfg.image_size,
                "patch_size": cfg.patch_size,
                "rope_theta": cfg.rope_theta,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "spatial_merge_size": cfg.spatial_merge_size,
                "mm_projector_id": "patch_merge",
                "add_pre_mm_projector_layer_norm": cfg.add_pre_mm_projector_layer_norm,
            },
        }
        (model_dir / "params.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        meta = {
            "model_type": "nemochonk",
            "hidden_size": cfg.text_hidden_size,
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": cfg.hidden_size,
                "num_channels": cfg.num_channels,
                "image_size": cfg.image_size,
                "patch_size": cfg.patch_size,
                "rope_theta": cfg.rope_theta,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "spatial_merge_size": cfg.spatial_merge_size,
                "add_pre_mm_projector_layer_norm": cfg.add_pre_mm_projector_layer_norm,
            },
        }
        (model_dir / "config.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("use_params_json", [True, False])
def test_pixtral_from_model_dir_and_registry(tmp_path: Path, use_params_json: bool) -> None:
    cfg = _tiny_vision_cfg()
    tower_ref = _random_tower(cfg, seed=37)
    model_dir = tmp_path / ("params_ckpt" if use_params_json else "hf_ckpt")
    _write_synthetic_pixtral_dir(model_dir, tower_ref, cfg, use_params_json=use_params_json)

    spec = vision_spec_for_model_dir(model_dir)
    assert spec is not None
    assert spec.model_type == "pixtral"
    assert spec.image_token_id == PIXTRAL_DEFAULT_IMAGE_TOKEN_ID
    assert spec.out_hidden_size == cfg.text_hidden_size

    loaded = load_vision_tower(model_dir)
    assert isinstance(loaded, PixtralVisionTower)

    chw = mx.random.normal((3, 56, 56)).astype(mx.bfloat16)
    y_ref, _ = tower_ref.encode_chw(chw)
    y_got, _ = loaded.encode_chw(chw)
    mx.eval(y_ref, y_got)
    np.testing.assert_allclose(
        np.array(y_got.astype(mx.float32)),
        np.array(y_ref.astype(mx.float32)),
        atol=1e-5,
        rtol=1e-5,
    )


def test_pixtral_law1_fail_closed_on_missing_vision_tensor(tmp_path: Path) -> None:
    cfg = _tiny_vision_cfg()
    tower_ref = _random_tower(cfg, seed=43)
    broken_dir = tmp_path / "broken_pixtral"
    _write_synthetic_pixtral_dir(
        broken_dir, tower_ref, cfg, use_params_json=True, drop_one_tensor=True
    )
    with pytest.raises(ValueError, match="Law 1 fail-closed"):
        PixtralVisionTower.from_model_dir(broken_dir)


def test_pixtral_transparent_rgba_white_composite_and_area_resize(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from mtplx.vision.pixtral import PIXTRAL_IMAGE_MEAN, PIXTRAL_IMAGE_STD

    cfg = _tiny_vision_cfg(image_size=56, max_image_size=56, patch_size=14, spatial_merge_size=2)

    # 1. Transparent black RGBA image (0, 0, 0, 0) MUST composite onto WHITE (255, 255, 255), not black!
    rgba_pil = Image.new("RGBA", (28, 28), (0, 0, 0, 0))
    buf = io.BytesIO()
    rgba_pil.save(buf, format="PNG")
    rgba_bytes = buf.getvalue()
    rgba_path = tmp_path / "transparent.png"
    rgba_path.write_bytes(rgba_bytes)
    rgba_np = np.zeros((28, 28, 4), dtype=np.uint8)

    expected_white = np.array(
        [(1.0 - m) / s for m, s in zip(PIXTRAL_IMAGE_MEAN, PIXTRAL_IMAGE_STD)],
        dtype=np.float32,
    ).reshape(3, 1, 1)

    for src in (rgba_pil, rgba_bytes, str(rgba_path), rgba_np):
        chw, (gh, gw), _ = preprocess_pixtral_image(src, cfg)
        mx.eval(chw)
        assert (gh, gw) == (2, 2)
        np.testing.assert_allclose(
            np.array(chw),
            np.broadcast_to(expected_white, (3, 28, 28)),
            atol=1e-5,
        )

    # 2. Area resizing (PIL.Image.Resampling.BOX) parity on downscale (112x112 -> 56x56).
    # Build a 2x2 block checkerboard alternating 0 and 255 -> exact 2x area average is 127.5 (rounds to 128),
    # whereas BICUBIC introduces ringing/non-uniform edges!
    arr = np.zeros((112, 112, 3), dtype=np.uint8)
    arr[0::2, 0::2, :] = 255
    arr[1::2, 1::2, :] = 255
    src_pil = Image.fromarray(arr, mode="RGB")
    chw_down, (gh, gw), _ = preprocess_pixtral_image(src_pil, cfg)
    mx.eval(chw_down)
    assert (gh, gw) == (4, 4)

    box_ref = np.asarray(src_pil.resize((56, 56), Image.Resampling.BOX), dtype=np.float32) / 255.0
    mean = np.array(PIXTRAL_IMAGE_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(PIXTRAL_IMAGE_STD, dtype=np.float32).reshape(1, 1, 3)
    expected_box = ((box_ref - mean) / std).transpose(2, 0, 1)
    np.testing.assert_allclose(np.array(chw_down), expected_box, atol=1e-6)
