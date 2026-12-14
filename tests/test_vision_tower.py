"""Vision tower, preprocessing, and spec resolution tests (no network, no real model)."""

from __future__ import annotations

import io
import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from PIL import Image

from mtplx.vision import load_vision_tower, vision_spec_for_model_dir
from mtplx.vision.processing import (
    MAX_IMAGE_BYTES,
    decode_image,
    image_pad_token_count,
    preprocess_images,
    smart_resize,
)
from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionConfig, Qwen3VLVisionTower

TINY_CONFIG = Qwen3VLVisionConfig(
    depth=2,
    hidden_size=32,
    intermediate_size=64,
    out_hidden_size=64,
    num_heads=2,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    in_channels=3,
    num_position_embeddings=16,
    deepstack_visual_indexes=[0, 1],
)

TINY_PREPROCESSOR_CONFIG = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "min_pixels": 32 * 32,
    "max_pixels": 16777216,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def _random_image(width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(0)
    return Image.fromarray(
        rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    )


def test_tower_forward_shapes():
    pixel_values, grid_thw = preprocess_images(
        [_random_image(96, 64)], TINY_PREPROCESSOR_CONFIG
    )
    assert grid_thw == [(1, 4, 6)]
    assert pixel_values.shape == (24, 3 * 2 * 16 * 16)

    tower = Qwen3VLVisionTower(TINY_CONFIG)
    embeddings, deepstack = tower(pixel_values, grid_thw)
    mx.eval(embeddings)

    # (64 / 32) * (96 / 32) = 6 tokens after the 2x2 spatial merge.
    assert embeddings.shape == (6, 64)
    assert np.isfinite(np.array(embeddings, copy=False)).all()

    assert [layer for layer, _ in deepstack] == [0, 1]
    for _, features in deepstack:
        mx.eval(features)
        assert features.shape == (6, 64)


def test_tower_forward_multiple_images():
    pixel_values, grid_thw = preprocess_images(
        [_random_image(64, 64), _random_image(96, 64)], TINY_PREPROCESSOR_CONFIG
    )
    assert grid_thw == [(1, 4, 4), (1, 4, 6)]

    tower = Qwen3VLVisionTower(TINY_CONFIG)
    embeddings, deepstack = tower(pixel_values, grid_thw)
    mx.eval(embeddings)

    assert embeddings.shape == (4 + 6, 64)
    assert len(deepstack) == 2


def test_smart_resize_factor_rounding():
    assert smart_resize(100, 200, factor=32, min_pixels=1024, max_pixels=16777216) == (
        96,
        192,
    )


def test_smart_resize_min_pixel_clamp():
    # 32x32 = 1024 < 4096, beta = 2, both sides scale to 64.
    assert smart_resize(32, 32, factor=32, min_pixels=4096, max_pixels=16777216) == (
        64,
        64,
    )


def test_smart_resize_min_clamp_recovers_zero_rounding():
    # round(8 / 32) * 32 = 0; the min-pixel branch rescales to (32, 192).
    assert smart_resize(8, 64, factor=32, min_pixels=4096, max_pixels=16777216) == (
        32,
        192,
    )


def test_smart_resize_max_pixel_clamp():
    # beta = 1000 / 256, floor(1000 / beta / 32) * 32 = 256 on both sides.
    assert smart_resize(1000, 1000, factor=32, min_pixels=1024, max_pixels=65536) == (
        256,
        256,
    )


def test_smart_resize_rejects_extreme_aspect_ratio():
    with pytest.raises(ValueError):
        smart_resize(8050, 40, factor=32, min_pixels=1024, max_pixels=16777216)


def test_image_pad_token_count():
    assert image_pad_token_count((1, 4, 6)) == 6
    assert image_pad_token_count((2, 8, 10), merge_size=2) == 40


def test_decode_image_rejects_oversized_payload():
    with pytest.raises(ValueError):
        decode_image(b"\0" * (MAX_IMAGE_BYTES + 1))


def test_decode_image_rejects_oversized_dimensions():
    buffer = io.BytesIO()
    Image.new("RGB", (8001, 8)).save(buffer, format="PNG")
    with pytest.raises(ValueError):
        decode_image(buffer.getvalue())


def test_decode_image_rejects_garbage_bytes():
    with pytest.raises(ValueError):
        decode_image(b"definitely not an image")


def test_decode_image_roundtrip():
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), color=(200, 10, 10)).save(buffer, format="PNG")
    image = decode_image(buffer.getvalue())
    assert image.mode == "RGB"
    assert image.size == (40, 30)


def test_vision_spec_none_without_vision_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    assert vision_spec_for_model_dir(tmp_path) is None


def test_vision_spec_none_without_vision_tower_weights(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "vision_config": {"patch_size": 16}})
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "model.safetensors"}})
    )
    assert vision_spec_for_model_dir(tmp_path) is None


def test_vision_spec_none_without_index(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "vision_config": {"patch_size": 16}})
    )
    assert vision_spec_for_model_dir(tmp_path) is None


def test_vision_spec_populated(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "vision_config": {
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "out_hidden_size": 5120,
                },
            }
        )
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"vision_tower.pos_embed.weight": "model.safetensors"}}
        )
    )
    spec = vision_spec_for_model_dir(tmp_path)
    assert spec is not None
    assert spec.image_token_id == 248056
    assert spec.video_token_id == 248057
    assert spec.vision_start_token_id == 248053
    assert spec.vision_end_token_id == 248054
    assert spec.spatial_merge_size == 2
    assert spec.patch_size == 16
    assert spec.temporal_patch_size == 2
    assert spec.out_hidden_size == 5120


# --- qwen3_5_moe checkpoints store the vision tower under model.visual.*
#     rather than vision_tower.* ----------------------------------------------

_QWEN3_5_MOE_VISION_CONFIG = {
    "model_type": "qwen3_5_moe",
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "vision_config": {
        "model_type": "qwen3_5_moe_vision",
        "deepstack_visual_indexes": [],
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "out_hidden_size": 32,
        "num_heads": 2,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 16,
    },
}


def _write_qwen3_5_moe_fixture(model_dir, *, weights: bool) -> None:
    """Write a qwen3_5_moe-style model dir: config.json + index (+ shards).

    Vision weights are written under ``model.visual.*`` as HF's
    Qwen3_5MoeForConditionalGeneration layout stores them, so the loader
    must recognise that prefix rather than only ``vision_tower.*``.
    """
    (model_dir / "config.json").write_text(json.dumps(_QWEN3_5_MOE_VISION_CONFIG))
    if not weights:
        # Index-only fixture: one vision tensor + one text tensor is enough
        # to exercise prefix detection.
        weight_map = {
            "model.visual.pos_embed.weight": "model.safetensors",
            "model.embed_tokens.weight": "model.safetensors",
        }
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        return

    tower = Qwen3VLVisionTower(
        Qwen3VLVisionConfig.from_dict(_QWEN3_5_MOE_VISION_CONFIG["vision_config"])
    )
    # Re-prefix every tower parameter to the HF model.visual.* layout.
    raw = {f"model.visual.{path}": v for path, v in tree_flatten(tower.parameters())}
    # A non-vision tensor so the shard isn't vision-only.
    raw["model.embed_tokens.weight"] = mx.zeros((10, 32), dtype=mx.float16)
    mx.save_safetensors(str(model_dir / "model.safetensors"), raw)
    weight_map = {key: "model.safetensors" for key in raw}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


def test_vision_spec_detects_model_visual_prefix(tmp_path):
    """A qwen3_5_moe index with model.visual.* keys must resolve to a spec."""
    _write_qwen3_5_moe_fixture(tmp_path, weights=False)
    spec = vision_spec_for_model_dir(tmp_path)
    assert spec is not None
    assert spec.image_token_id == 248056
    assert spec.out_hidden_size == 32


def test_load_vision_tower_loads_model_visual_prefix(tmp_path):
    """load_vision_tower must load a model.visual.* checkpoint end-to-end."""
    _write_qwen3_5_moe_fixture(tmp_path, weights=True)
    tower = load_vision_tower(tmp_path)
    pixel_values, grid_thw = preprocess_images(
        [_random_image(96, 64)], TINY_PREPROCESSOR_CONFIG
    )
    embeddings, _ = tower(pixel_values, grid_thw)
    mx.eval(embeddings)
    assert embeddings.shape == (6, 32)
    assert np.isfinite(np.array(embeddings, copy=False)).all()


# --- packs that ship one un-indexed model.safetensors (language model and
#     vision tower in the same file, no model.safetensors.index.json) ---------


def _write_unindexed_single_file_fixture(model_dir, *, vision: bool) -> None:
    (model_dir / "config.json").write_text(json.dumps(_QWEN3_5_MOE_VISION_CONFIG))
    raw = {"language_model.model.embed_tokens.weight": mx.zeros((10, 32), dtype=mx.float16)}
    if vision:
        tower = Qwen3VLVisionTower(
            Qwen3VLVisionConfig.from_dict(_QWEN3_5_MOE_VISION_CONFIG["vision_config"])
        )
        raw.update(
            {f"vision_tower.{path}": v for path, v in tree_flatten(tower.parameters())}
        )
    mx.save_safetensors(str(model_dir / "model.safetensors"), raw)


def test_vision_spec_reads_shard_headers_when_there_is_no_index(tmp_path):
    from mtplx.vision import checkpoint_weight_map

    _write_unindexed_single_file_fixture(tmp_path, vision=True)
    assert not (tmp_path / "model.safetensors.index.json").exists()
    weight_map = checkpoint_weight_map(tmp_path)
    assert weight_map["vision_tower.pos_embed.weight"] == "model.safetensors"
    spec = vision_spec_for_model_dir(tmp_path)
    assert spec is not None
    assert spec.out_hidden_size == 32


def test_vision_spec_none_for_unindexed_text_only_shards(tmp_path):
    _write_unindexed_single_file_fixture(tmp_path, vision=False)
    assert vision_spec_for_model_dir(tmp_path) is None


def test_load_vision_tower_from_an_unindexed_single_file(tmp_path):
    _write_unindexed_single_file_fixture(tmp_path, vision=True)
    tower = load_vision_tower(tmp_path)
    pixel_values, grid_thw = preprocess_images(
        [_random_image(96, 64)], TINY_PREPROCESSOR_CONFIG
    )
    embeddings, _ = tower(pixel_values, grid_thw)
    mx.eval(embeddings)
    assert embeddings.shape == (6, 32)
    assert np.isfinite(np.array(embeddings, copy=False)).all()


# --- splice window helpers (MTP history alignment, issue #103) --------------


def _make_splice(pad_id: int, rows: int, hidden: int = 8):
    from mtplx.vision.splice import VisionSplice

    return VisionSplice(
        image_pad_token_id=pad_id,
        embeddings=mx.arange(rows * hidden, dtype=mx.float32).reshape(rows, hidden)
        + 1000.0,
    )


class _IdentityEmbed:
    """Fake embed_tokens: token id t -> row of value t (easy to assert on)."""

    def __call__(self, ids):
        base = ids.astype(mx.float32)
        return mx.broadcast_to(base[..., None], (*ids.shape, 8)).astype(mx.float32)


def test_spliced_embeddings_for_window_replaces_correct_rows():
    from mtplx.vision.splice import spliced_embeddings_for_window

    pad = 99
    splice = _make_splice(pad, rows=4)
    # Prompt: [t, PAD, PAD, t, PAD, t, PAD] — window covers tokens 3..7
    # (one PAD before the window, so rows_before=2: pads at idx 1, 2).
    window = mx.array([[5, pad, 7, pad]])
    out = spliced_embeddings_for_window(
        _IdentityEmbed(), window, splice, rows_before=2
    )
    assert out is not None
    got = np.array(out)
    # Non-pad positions keep the token embedding.
    assert np.allclose(got[0, 0], 5.0)
    assert np.allclose(got[0, 2], 7.0)
    # Pad positions get vision rows 2 and 3 (rows_before=2 offset).
    expected_row2 = np.array(splice.embeddings[2])
    expected_row3 = np.array(splice.embeddings[3])
    assert np.allclose(got[0, 1], expected_row2)
    assert np.allclose(got[0, 3], expected_row3)
    # Cursor untouched — the trunk owns the sequential cursor.
    assert splice.cursor == 0


def test_spliced_embeddings_for_window_none_without_pads():
    from mtplx.vision.splice import spliced_embeddings_for_window

    splice = _make_splice(99, rows=2)
    out = spliced_embeddings_for_window(
        _IdentityEmbed(), mx.array([[1, 2, 3]]), splice, rows_before=0
    )
    assert out is None


def test_spliced_embeddings_for_window_overflow_raises():
    from mtplx.vision.splice import spliced_embeddings_for_window

    splice = _make_splice(99, rows=1)
    with pytest.raises(ValueError, match="window overflow"):
        spliced_embeddings_for_window(
            _IdentityEmbed(), mx.array([[99, 99]]), splice, rows_before=0
        )


def test_trunk_and_history_windows_share_rows():
    """The history window is the trunk chunk shifted one token right; the
    vision rows each pad receives must agree between the two lanes."""
    from mtplx.vision.splice import (
        spliced_chunk_embeddings,
        spliced_embeddings_for_window,
    )

    pad = 99
    prompt = [1, pad, pad, 2, pad, 3]
    splice = _make_splice(pad, rows=3)
    embed = _IdentityEmbed()
    prompt_arr = mx.array([prompt])

    # Trunk consumes the body [1, pad, pad, 2, pad] sequentially.
    trunk = spliced_chunk_embeddings(embed, prompt_arr[:, :5], splice)
    assert splice.cursor == 3
    # History window = prompt[1:6] = [pad, pad, 2, pad, 3], rows_before=0.
    hist = spliced_embeddings_for_window(
        embed, prompt_arr[:, 1:6], splice, rows_before=0
    )
    trunk_np, hist_np = np.array(trunk), np.array(hist)
    # Same prompt position => same vision row in both lanes:
    # prompt idx 1 is trunk col 1 and history col 0, etc.
    for prompt_idx in (1, 2, 4):
        assert np.allclose(trunk_np[0, prompt_idx], hist_np[0, prompt_idx - 1])


# --- Qwen patch_size=16 / merge_size=2 small-image detail correction ---------

QWEN3_DEFAULT_PREPROCESSOR_CONFIG = {
    "size": {
        "longest_edge": 16777216,
        "shortest_edge": 65536,
    },
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
}


def _detailed_image(width: int, height: int, *, low_contrast: bool = False) -> Image.Image:
    """Small canvas with sparse crisp strokes (no color/layout assumptions)."""
    bg = (200, 200, 200) if low_contrast else (255, 255, 255)
    fg = (176, 176, 176) if low_contrast else (16, 16, 16)
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    # Four narrow vertical bars near the top-left corner (~0.1% of a 512x320 frame).
    y0, y1 = min(10, height // 4), min(26, max(2, height - 1))
    for x in (12, 16, 20, 24):
        if x < width:
            arr[y0:y1, x] = fg
    return Image.fromarray(arr)


@pytest.mark.parametrize(
    "processor_type",
    [
        "Qwen2VLImageProcessor",
        "Qwen2VLImageProcessorFast",
        "Qwen3VLImageProcessor",
        "Qwen3VLImageProcessorFast",
    ],
)
def test_small_detail_upscales_512x320_to_768x480_for_qwen_family(processor_type):
    cfg = {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "image_processor_type": processor_type}
    pixel_values, grids = preprocess_images([_detailed_image(512, 320)], cfg)
    assert grids == [(1, 30, 48)]
    assert image_pad_token_count(grids[0]) == 360
    assert pixel_values.shape == (30 * 48, 3 * 2 * 16 * 16)


def test_small_detail_upscale_preserves_aspect_and_caps_long_edge_at_768():
    # Portrait 320x512 -> 480x768 (1.5x, exact aspect ratio).
    _, portrait = preprocess_images(
        [_detailed_image(320, 512)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert portrait == [(1, 48, 30)]
    assert image_pad_token_count(portrait[0]) == 360

    # 600x400 -> capped by long edge 768 (1.28x on both axes -> 768x512, exact 3:2).
    _, capped = preprocess_images(
        [_detailed_image(600, 400)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert capped == [(1, 32, 48)]
    assert image_pad_token_count(capped[0]) == 384

    # Low-contrast sparse strokes still qualify for detail upscaling.
    _, low_c = preprocess_images(
        [_detailed_image(512, 320, low_contrast=True)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert low_c == [(1, 30, 48)]

    # End-to-end forward on upscaled grid matches pad token count.
    pv, grids = preprocess_images(
        [_detailed_image(512, 320)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    tower = Qwen3VLVisionTower(TINY_CONFIG)
    embeddings, _ = tower(pv, grids)
    mx.eval(embeddings)
    assert embeddings.shape == (360, 64)
    assert np.isfinite(np.array(embeddings, copy=False)).all()


def test_small_uniform_and_smooth_images_stay_unscaled():
    # Solid 336x336 color image stays at baseline 320x320 (100 tokens).
    _, solid_sq = preprocess_images(
        [Image.new("RGB", (336, 336), (0, 0, 255))], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert solid_sq == [(1, 20, 20)]
    assert image_pad_token_count(solid_sq[0]) == 100

    # Solid 512x320 stays 512x320 (160 tokens).
    _, solid_rect = preprocess_images(
        [Image.new("RGB", (512, 320), (240, 240, 240))], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert solid_rect == [(1, 20, 32)]

    # Smooth full-range gradient stays 512x320 (no sharp spatial detail).
    grad = np.tile(np.linspace(0, 255, 512, dtype=np.uint8)[None, :, None], (320, 1, 3))
    _, smooth = preprocess_images(
        [Image.fromarray(grad)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert smooth == [(1, 20, 32)]

    # Slight uniform jitter (+-5) stays unscaled.
    rng = np.random.default_rng(7)
    noisy = np.clip(128 + rng.integers(-5, 6, size=(320, 512, 3)), 0, 255).astype(np.uint8)
    _, flat_noisy = preprocess_images(
        [Image.fromarray(noisy)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert flat_noisy == [(1, 20, 32)]


@pytest.mark.parametrize(
    ("width", "height", "expected_grid"),
    [
        (768, 480, (1, 30, 48)),
        (1024, 768, (1, 48, 64)),
        (1400, 120, (1, 8, 88)),  # wide screenshot / code strip
        (120, 1400, (1, 88, 8)),  # tall text column
        (1920, 1080, (1, 68, 120)),
        (128, 128, (1, 16, 16)),  # already upscaled by min_pixels=65536
        (324, 81, (1, 8, 32)),    # already upscaled >1.5x by min_pixels; no distortion
    ],
)
def test_large_and_already_upscaled_images_skip_detail_scan(
    monkeypatch, width, height, expected_grid
):
    import mtplx.vision.processing as processing

    called = False

    def fail_if_scanned(_image):
        nonlocal called
        called = True
        return True

    monkeypatch.setattr(processing, "_has_spatial_detail", fail_if_scanned)
    _, grids = preprocess_images(
        [_detailed_image(width, height)], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
    )
    assert grids == [expected_grid]
    assert called is False


def test_explicit_and_custom_bounds_and_other_families_are_honored():
    img = _detailed_image(512, 320)

    # Explicit min_pixels=65536 pins stock 512x320 behavior.
    _, pinned_min = preprocess_images(
        [img], {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "min_pixels": 65536}
    )
    assert pinned_min == [(1, 20, 32)]

    # Explicit min_pixels=655360 honors caller's larger floor (1024x640, 640 tokens).
    _, higher_min = preprocess_images(
        [img], {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "min_pixels": 655360}
    )
    assert higher_min == [(1, 40, 64)]

    # Explicit max_pixels=200000 is never exceeded.
    _, tight_max = preprocess_images(
        [img], {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "max_pixels": 200000}
    )
    assert tight_max == [(1, 20, 32)]

    # Custom size.shortest_edge or size.longest_edge disables default upscaling.
    _, custom_short = preprocess_images(
        [img],
        {
            **QWEN3_DEFAULT_PREPROCESSOR_CONFIG,
            "size": {"shortest_edge": 16384, "longest_edge": 16777216},
        },
    )
    assert custom_short == [(1, 20, 32)]

    _, custom_long = preprocess_images(
        [img],
        {
            **QWEN3_DEFAULT_PREPROCESSOR_CONFIG,
            "size": {"shortest_edge": 65536, "longest_edge": 262144},
        },
    )
    assert custom_long == [(1, 20, 32)]

    # Non-16/2 geometry or non-Qwen processor stays untouched.
    _, patch14 = preprocess_images(
        [img], {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "patch_size": 14}
    )
    assert patch14 == [(1, 22, 36)]

    _, other_proc = preprocess_images(
        [img],
        {**QWEN3_DEFAULT_PREPROCESSOR_CONFIG, "image_processor_type": "CustomProcessor"},
    )
    assert other_proc == [(1, 20, 32)]


def test_small_detail_mixed_batch_and_aspect_limit():
    # Mixed batch: small detailed, small uniform, wide detailed screenshot.
    _, grids = preprocess_images(
        [
            _detailed_image(512, 320),
            Image.new("RGB", (336, 336), (10, 200, 10)),
            _detailed_image(1400, 120),
        ],
        QWEN3_DEFAULT_PREPROCESSOR_CONFIG,
    )
    assert grids == [(1, 30, 48), (1, 20, 20), (1, 8, 88)]

    # Aspect ratio limit (>200:1) is still enforced.
    with pytest.raises(ValueError, match="aspect ratio"):
        preprocess_images(
            [Image.new("RGB", (605, 3), (0, 0, 0))], QWEN3_DEFAULT_PREPROCESSOR_CONFIG
        )


def test_upscaled_grid_isolates_vision_bank_keys_from_old_grid():
    from types import SimpleNamespace

    from mtplx.vision.splice import (
        VisionSplice,
        clamp_matched_outside_image_spans,
        image_safe_restore_len,
        vision_bank_key_ids,
        vision_image_spans,
    )

    pad = 248056
    digest = 0x123456789ABCDEF0
    old_grid, new_grid = (1, 20, 32), (1, 30, 48)
    old_rows, new_rows = image_pad_token_count(old_grid), image_pad_token_count(new_grid)
    old_ids = [1, 2, 3] + [pad] * old_rows + [4, 5]
    new_ids = [1, 2, 3] + [pad] * new_rows + [4, 5]

    # Dense M-RoPE folds (t, h, w) into every image-row key: immediate mismatch at row 0.
    old_splice = VisionSplice(
        image_pad_token_id=pad,
        embeddings=mx.zeros((old_rows, 4)),
        image_digests=(digest,),
        pad_counts=(old_rows,),
        image_grids=(old_grid,),
        dense_mrope=SimpleNamespace(),
    )
    new_splice = VisionSplice(
        image_pad_token_id=pad,
        embeddings=mx.zeros((new_rows, 4)),
        image_digests=(digest,),
        pad_counts=(new_rows,),
        image_grids=(new_grid,),
        dense_mrope=SimpleNamespace(),
    )
    old_keys = vision_bank_key_ids(old_ids, old_splice)
    new_keys = vision_bank_key_ids(new_ids, new_splice)
    assert old_keys is not None and new_keys is not None
    assert old_keys[:3] == new_keys[:3]
    assert old_keys[3] != new_keys[3]

    # Sequential fallback (scheme_salt=0): upgrade (160 -> 360) stops inside the
    # new image span and clamps safely back to index 3 (before the image).
    old_seq = VisionSplice(
        image_pad_token_id=pad,
        embeddings=mx.zeros((old_rows, 4)),
        image_digests=(digest,),
        pad_counts=(old_rows,),
        image_grids=(old_grid,),
    )
    new_seq = VisionSplice(
        image_pad_token_id=pad,
        embeddings=mx.zeros((new_rows, 4)),
        image_digests=(digest,),
        pad_counts=(new_rows,),
        image_grids=(new_grid,),
    )
    old_seq_keys = vision_bank_key_ids(old_ids, old_seq)
    new_seq_keys = vision_bank_key_ids(new_ids, new_seq)
    assert old_seq_keys is not None and new_seq_keys is not None
    matched = 0
    for a, b in zip(old_seq_keys, new_seq_keys):
        if a != b:
            break
        matched += 1
    assert matched == 3 + old_rows
    assert image_safe_restore_len(new_seq_keys, matched, reforwards_last_token=False) == 3
    assert clamp_matched_outside_image_spans(matched, vision_image_spans(new_seq_keys, new_seq)) == 3
