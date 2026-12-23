"""Self-contained vision support for Qwen3-VL, Inkling, Gemma 4, and Pixtral checkpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mtplx.backends import signature
from mtplx.vision.gemma4_vision_tower import (
    GEMMA4_DEFAULT_BOI_TOKEN_ID,
    GEMMA4_DEFAULT_EOI_TOKEN_ID,
    GEMMA4_DEFAULT_IMAGE_TOKEN_ID,
    GEMMA4_DEFAULT_VIDEO_TOKEN_ID,
    Gemma4VisionConfig,
    Gemma4VisionTower,
    load_gemma4_image_processor_config,
    preprocess_gemma4_image,
    resolve_gemma4_model_dir,
    resolve_gemma4_vision_prefixes,
)
from mtplx.vision.pixtral import (
    PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    PixtralVisionConfig,
    PixtralVisionTower,
    has_pixtral_vision_weights,
    load_pixtral_weight_map,
    pixtral_image_placeholder_tokens,
    preprocess_pixtral_image,
    resolve_pixtral_vision_keys,
)
from mtplx.vision.qwen3_vl_tower import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTower,
    checkpoint_weight_map,
    resolve_vision_prefix,
)

__all__ = [
    "Gemma4VisionConfig",
    "Gemma4VisionTower",
    "PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID",
    "PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID",
    "PIXTRAL_DEFAULT_IMAGE_TOKEN_ID",
    "PixtralVisionConfig",
    "PixtralVisionTower",
    "Qwen3VLVisionConfig",
    "Qwen3VLVisionTower",
    "VisionSpec",
    "checkpoint_weight_map",
    "has_pixtral_vision_weights",
    "load_gemma4_image_processor_config",
    "load_pixtral_weight_map",
    "load_vision_tower",
    "pixtral_image_placeholder_tokens",
    "preprocess_gemma4_image",
    "preprocess_pixtral_image",
    "resolve_gemma4_model_dir",
    "resolve_gemma4_vision_prefixes",
    "resolve_pixtral_vision_keys",
    "resolve_vision_prefix",
    "vision_spec_for_model_dir",
]

# Family defaults for Qwen3-VL checkpoints; real checkpoints carry explicit
# values in config.json which always win.
_DEFAULT_IMAGE_TOKEN_ID = 248056
_DEFAULT_VIDEO_TOKEN_ID = 248057
_DEFAULT_VISION_START_TOKEN_ID = 248045
_DEFAULT_VISION_END_TOKEN_ID = 248046


@dataclass(frozen=True)
class VisionSpec:
    model_dir: str
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    spatial_merge_size: int
    patch_size: int
    temporal_patch_size: int
    out_hidden_size: int
    # M-RoPE contract from text_config.rope_parameters, for families whose
    # attention ropes image tokens at (t, h, w) grid positions: qwen4_exp in
    # its own attention, the dense qwen3_5 packs through mtplx.dense_mrope
    # (which reads the section layout from the config at load). None when the
    # family doesn't declare sections; serving then keeps plain sequential
    # rope, which is what pre-mrope families expect. ``model_type`` is
    # ``qwen4_exp`` for any hyper-connection trunk by its config's contents
    # (mtplx/backends/signature.py), so one under a new name keeps its own
    # rope; for every other pack it is the config's own string.
    model_type: str = ""
    mrope_section: tuple[int, ...] | None = None
    mrope_interleaved: bool = False


def _read_json(path: Path) -> dict | None:
    try:
        loaded = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _scalar_int(value: object, default: int) -> int:
    if isinstance(value, (list, tuple)):
        if not value:
            return int(default)
        value = value[0]
    if value is None:
        return int(default)
    return int(value)


def vision_spec_for_model_dir(path: str | Path) -> VisionSpec | None:
    from mtplx.backends import qwen4_defaults as q4d

    model_dir = resolve_gemma4_model_dir(path)

    config = _read_json(model_dir / "config.json")
    if config is None:
        config = _read_json(model_dir / "params.json")
    if config is None:
        return None
    vision_config = config.get("vision_config")
    if not isinstance(vision_config, dict):
        vision_config = config.get("vision_encoder")
    if not isinstance(vision_config, dict):
        return None

    model_type_lower = str(config.get("model_type") or "").strip().lower()
    vis_type_lower = str(vision_config.get("model_type") or "").strip().lower()
    is_pixtral = (
        model_type_lower in ("nemochonk", "nemochonk_nano", "mistral_large5", "mistral5", "pixtral")
        or vis_type_lower == "pixtral"
        or ("vision_encoder" in config and str(vision_config.get("mm_projector_id") or "") == "patch_merge")
    )
    if is_pixtral:
        p_weight_map = load_pixtral_weight_map(model_dir)
        if p_weight_map is None or not has_pixtral_vision_weights(p_weight_map):
            return None
        p_cfg = PixtralVisionConfig.from_model_config(config)
        return VisionSpec(
            model_dir=str(model_dir),
            image_token_id=int(p_cfg.image_token_id),
            video_token_id=-1,
            vision_start_token_id=int(p_cfg.image_break_token_id),
            vision_end_token_id=int(p_cfg.image_end_token_id),
            spatial_merge_size=int(p_cfg.spatial_merge_size),
            patch_size=int(p_cfg.patch_size),
            temporal_patch_size=1,
            out_hidden_size=int(p_cfg.text_hidden_size),
            model_type="pixtral",
        )

    is_gemma4 = (
        model_type_lower == "gemma4"
        or vis_type_lower == "gemma4_vision"
    )
    weight_map = checkpoint_weight_map(model_dir)
    if weight_map is None:
        return None

    text_config = config.get("text_config")
    if is_gemma4:
        if resolve_gemma4_vision_prefixes(weight_map) is None:
            return None
        text_hidden = (
            _scalar_int(text_config.get("hidden_size"), 5376)
            if isinstance(text_config, dict)
            else _scalar_int(config.get("hidden_size"), 5376)
        )
        return VisionSpec(
            model_dir=str(model_dir),
            image_token_id=int(config.get("image_token_id", GEMMA4_DEFAULT_IMAGE_TOKEN_ID)),
            video_token_id=int(config.get("video_token_id", GEMMA4_DEFAULT_VIDEO_TOKEN_ID)),
            vision_start_token_id=int(config.get("boi_token_id", GEMMA4_DEFAULT_BOI_TOKEN_ID)),
            vision_end_token_id=int(config.get("eoi_token_id", GEMMA4_DEFAULT_EOI_TOKEN_ID)),
            spatial_merge_size=_scalar_int(vision_config.get("pooling_kernel_size"), 3),
            patch_size=_scalar_int(vision_config.get("patch_size"), 16),
            temporal_patch_size=1,
            out_hidden_size=text_hidden,
            model_type="gemma4",
        )

    if resolve_vision_prefix(weight_map) is None:
        return None
    if config.get("model_type") == "inkling2_loop":
        return VisionSpec(model_dir=str(model_dir), image_token_id=200054, video_token_id=-1,
                          vision_start_token_id=200005, vision_end_token_id=200010,
                          spatial_merge_size=vision_config["adapter_merge_size"], patch_size=vision_config["native_patch_size"],
                          temporal_patch_size=vision_config["temporal_patch_size"],
                          out_hidden_size=text_config["hidden_size"], model_type="inkling2_loop")

    is_q4 = q4d.is_qwen4_config(config)
    q4_token_ids = q4d.vision_token_ids_for(config) if is_q4 else None
    q4_vdefaults = q4d.vision_defaults_for(config) if is_q4 else None

    rope_parameters = (
        text_config.get("rope_parameters") if isinstance(text_config, dict) else None
    )
    mrope_section: tuple[int, ...] | None = None
    mrope_interleaved = False
    if isinstance(rope_parameters, dict):
        raw_section = rope_parameters.get("mrope_section")
        if isinstance(raw_section, (list, tuple)) and raw_section:
            mrope_section = tuple(int(x) for x in raw_section)
        mrope_interleaved = bool(rope_parameters.get("mrope_interleaved", False))
    if is_q4 and mrope_section is None:
        resolved_text = q4d.resolve_qwen4_text_config(config)
        sec = resolved_text.get("mrope_section")
        if isinstance(sec, (list, tuple)) and sec:
            mrope_section = tuple(int(x) for x in sec)
        if not (isinstance(rope_parameters, dict) and "mrope_interleaved" in rope_parameters):
            mrope_interleaved = bool(resolved_text.get("mrope_interleaved", False))

    default_image_id = q4_token_ids["image_token_id"] if q4_token_ids else _DEFAULT_IMAGE_TOKEN_ID
    default_video_id = q4_token_ids["video_token_id"] if q4_token_ids else _DEFAULT_VIDEO_TOKEN_ID
    default_vstart_id = (
        q4_token_ids["vision_start_token_id"]
        if q4_token_ids
        else _DEFAULT_VISION_START_TOKEN_ID
    )
    default_vend_id = (
        q4_token_ids["vision_end_token_id"]
        if q4_token_ids
        else _DEFAULT_VISION_END_TOKEN_ID
    )
    default_out_hidden = (
        int(q4_vdefaults["out_hidden_size"])
        if q4_vdefaults is not None
        else 5120
    )

    return VisionSpec(
        model_dir=str(model_dir),
        image_token_id=int(config.get("image_token_id", default_image_id)),
        video_token_id=int(config.get("video_token_id", default_video_id)),
        vision_start_token_id=int(
            config.get("vision_start_token_id", default_vstart_id)
        ),
        vision_end_token_id=int(
            config.get("vision_end_token_id", default_vend_id)
        ),
        spatial_merge_size=_scalar_int(vision_config.get("spatial_merge_size"), 2),
        patch_size=_scalar_int(vision_config.get("patch_size"), 16),
        temporal_patch_size=_scalar_int(vision_config.get("temporal_patch_size"), 2),
        out_hidden_size=_scalar_int(vision_config.get("out_hidden_size"), default_out_hidden),
        # Only a hyper-connection trunk takes its family's name (its rope is chosen by it); every other pack
        # keeps its config's own string (a Prism pack is "prism_hadamard_qwen35", not the family it signs as).
        model_type=signature.QWEN4 if signature.is_qwen4(config) else str(config.get("model_type", "")),
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
    )


_TOWER_CACHE: dict[str, Qwen3VLVisionTower | Gemma4VisionTower | PixtralVisionTower] = {}


def load_vision_tower(
    path: str | Path,
) -> Qwen3VLVisionTower | Gemma4VisionTower | PixtralVisionTower:
    resolved_dir = resolve_gemma4_model_dir(path)
    key = str(resolved_dir.resolve())
    tower = _TOWER_CACHE.get(key)
    if tower is None:
        spec = vision_spec_for_model_dir(resolved_dir)
        if spec is not None and spec.model_type == "gemma4":
            tower = Gemma4VisionTower.from_model_dir(key)
        elif spec is not None and spec.model_type == "pixtral":
            tower = PixtralVisionTower.from_model_dir(key)
        else:
            tower = Qwen3VLVisionTower.from_model_dir(key)
        _TOWER_CACHE[key] = tower
    return tower
