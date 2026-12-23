"""Vision-tower graft: restore official vision weights into forged artifacts.

The ``mlx_lm.convert`` forge lane serializes only the text model, so
multimodal sources lose their vision tower, ``vision_config``, and the
preprocessor sidecars (issue #263). This module grafts them back from the
original source checkpoint without touching language or MTP tensors:

- copies the vision tensors byte-for-byte (no dequant round-trip) into a
  ``model-vision.safetensors`` shard, renaming ``model.visual.*`` to
  ``vision_tower.*`` (and for Gemma 4, ``model.vision_tower.*`` to
  ``vision_tower.*`` plus ``model.embed_vision.*`` to ``embed_vision.*``)
  on the way out,
- registers the tensors in ``model.safetensors.index.json`` (the runtime
  discovers vision weights only through the index weight_map),
- restores ``vision_config`` and vision token ids into ``config.json``,
- copies / synthesizes the preprocessor / processor sidecars.

Shared by the one-off repair script ``scripts/graft_vision_tower.py`` and
the forge pipeline (``_ensure_vision_tower`` in ``mtplx/commands/forge.py``).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

def _resolve_vision_prefix(weight_map: dict[str, Any]) -> str | None:
    from mtplx.vision import resolve_vision_prefix

    return resolve_vision_prefix(weight_map)


def _vision_spec_for_model_dir(model_dir: Path) -> Any:
    from mtplx.vision import vision_spec_for_model_dir

    return vision_spec_for_model_dir(model_dir)


resolve_vision_prefix = _resolve_vision_prefix
vision_spec_for_model_dir = _vision_spec_for_model_dir

VISION_FILE = "model-vision.safetensors"

_VISION_SIDECAR_FILES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)

# Top-level config.json token ids the vision splice relies on. Copied from
# the source only when the destination does not already carry them.
_VISION_TOKEN_ID_KEYS = (
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
)

# Additional top-level config.json keys used by Gemma 4 multimodal packs.
_GEMMA4_VISION_TOKEN_ID_KEYS = (
    "image_token_id",
    "video_token_id",
    "boi_token_id",
    "eoi_token_id",
    "vision_soft_tokens_per_image",
)

GEMMA4_VISION_PREFIXES = ("model.vision_tower.", "vision_tower.")
GEMMA4_EMBED_VISION_PREFIXES = ("model.embed_vision.", "embed_vision.")

_GEMMA4_REQUIRED_VISION_CONFIG_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "head_dim",
    "patch_size",
    "pooling_kernel_size",
    "position_embedding_size",
)

_GEMMA4_LAYER_TENSOR_SUFFIXES = (
    "input_layernorm.weight",
    "mlp.down_proj.linear.weight",
    "mlp.gate_proj.linear.weight",
    "mlp.up_proj.linear.weight",
    "post_attention_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.linear.weight",
    "self_attn.o_proj.linear.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.linear.weight",
    "self_attn.v_proj.linear.weight",
)

_GEMMA4_CLIPPABLE_LINEAR_STEMS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

_GEMMA4_CLIP_BOUND_SUFFIXES = (
    "input_min",
    "input_max",
    "output_min",
    "output_max",
)

_VALID_VISION_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
_NEMOCHONK_VALID_VISION_DTYPES = frozenset({"BF16", "F16"})

NEMOCHONK_VISION_TENSOR_COUNT = 276
NEMOCHONK_VISION_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "model.vision_tower.",
)
_NEMOCHONK_ADAPTER_KEY_PREFIXES = (
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_NEMOCHONK_REQUIRED_VISION_CONFIG_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "patch_size",
    "spatial_merge_size",
)
_NEMOCHONK_VISION_LAYER_TENSOR_SUFFIXES = (
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "attention_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
    "ffn_norm.weight",
)

_DTYPE_BITS = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}


class VisionGraftError(RuntimeError):
    """Raised when a vision graft cannot be performed consistently."""


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as handle:
        header_size_raw = handle.read(8)
        if len(header_size_raw) != 8:
            raise VisionGraftError(f"{path.name} is not a valid safetensors file")
        header_size = int.from_bytes(header_size_raw, "little")
        try:
            header = json.loads(handle.read(header_size).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise VisionGraftError(
                f"{path.name} has invalid safetensors metadata: {exc}"
            ) from exc
    if not isinstance(header, dict):
        raise VisionGraftError(f"{path.name} has invalid safetensors metadata")
    return header_size, header


def _tensor_parameters(info: dict[str, Any]) -> int:
    count = 1
    for dim in info.get("shape") or []:
        count *= int(dim)
    return count


def _rename_vision_key(key: str) -> str:
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual.") :]
    if key.startswith("model.vision_tower."):
        return "vision_tower." + key[len("model.vision_tower.") :]
    if key.startswith("model.embed_vision."):
        return "embed_vision." + key[len("model.embed_vision.") :]
    return key


def _scalar_int(value: Any, default: int) -> int:
    if isinstance(value, (list, tuple)):
        if not value:
            return int(default)
        value = value[0]
    if value is None or isinstance(value, bool):
        return int(default)
    return int(value)


def _normalize_vision_config(
    vision_config: dict[str, Any],
    *,
    parent_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = dict(vision_config)
    if normalized.get("model_type") == "qwen3_5_vision":
        normalized["model_type"] = "qwen3_5"
    normalized.pop("dtype", None)
    if (
        normalized.get("out_hidden_size") is None
        and isinstance(parent_config, dict)
        and is_qwen4_vision_config(parent_config)
    ):
        from mtplx.backends import qwen4_defaults as q4d

        vdefaults = q4d.vision_defaults_for(parent_config)
        normalized["out_hidden_size"] = int(vdefaults["out_hidden_size"])
    return normalized


def is_qwen4_vision_config(config: dict[str, Any]) -> bool:
    """Return True when ``config`` describes a Qwen4 multimodal checkpoint."""
    from mtplx.backends import qwen4_defaults as q4d

    if not isinstance(config, dict):
        return False
    if q4d.is_qwen4_config(config):
        return True
    vision_config = config.get("vision_config")
    if isinstance(vision_config, dict):
        vmt = str(vision_config.get("model_type") or "").strip().lower()
        if vmt in q4d.QWEN4_VISION_MODEL_TYPES or vmt.startswith("qwen4"):
            return True
    return False


_QWEN4_VISION_BLOCK_TENSOR_SUFFIXES = (
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
)

_QWEN4_VISION_MERGER_TENSOR_SUFFIXES = (
    "norm.weight",
    "norm.bias",
    "linear_fc1.weight",
    "linear_fc1.bias",
    "linear_fc2.weight",
    "linear_fc2.bias",
)


def expected_qwen4_vision_keys(
    config: dict[str, Any],
    *,
    vision_prefix: str = "vision_tower.",
) -> set[str]:
    """Return the exact set of vision-tower keys expected for a Qwen4 checkpoint.

    Covers Qwen4-27B (``out_hidden_size=5120``), Qwen4-35B-A3B (``2048``),
    Qwen4-4B (``2560``), and ``qwen4_exp``:
    - ``patch_embed.proj.{weight,bias}`` and ``pos_embed.weight`` (3)
    - 12 tensors per vision block across ``depth`` blocks (default 27 -> 324)
    - 6 tensors for ``merger`` (plus 6 per entry in ``deepstack_visual_indexes``)
    Total at default ``depth=27`` with no deepstack: ``333`` tensors.
    """
    from mtplx.backends import qwen4_defaults as q4d

    vcfg = config.get("vision_config")
    if not isinstance(vcfg, dict):
        raise VisionGraftError("Qwen4 config has no vision_config dictionary")
    vdefaults = q4d.vision_defaults_for(config)
    raw_depth = vcfg.get("depth", vdefaults["depth"])
    if not isinstance(raw_depth, int) or isinstance(raw_depth, bool) or raw_depth <= 0:
        raise VisionGraftError(
            f"Qwen4 vision_config has invalid depth: {raw_depth!r}"
        )

    expected: set[str] = {
        f"{vision_prefix}patch_embed.proj.weight",
        f"{vision_prefix}patch_embed.proj.bias",
        f"{vision_prefix}pos_embed.weight",
    }
    for block_idx in range(raw_depth):
        base = f"{vision_prefix}blocks.{block_idx}."
        for suffix in _QWEN4_VISION_BLOCK_TENSOR_SUFFIXES:
            expected.add(f"{base}{suffix}")
    for suffix in _QWEN4_VISION_MERGER_TENSOR_SUFFIXES:
        expected.add(f"{vision_prefix}merger.{suffix}")
    deepstack = vcfg.get("deepstack_visual_indexes") or []
    if isinstance(deepstack, (list, tuple)):
        for ds_idx in range(len(deepstack)):
            base = f"{vision_prefix}deepstack_merger_list.{ds_idx}."
            for suffix in _QWEN4_VISION_MERGER_TENSOR_SUFFIXES:
                expected.add(f"{base}{suffix}")
    return expected


def _has_qwen4_processor_sidecar(directory: Path) -> str | None:
    for name in ("preprocessor_config.json", "processor_config.json"):
        path = directory / name
        if path.is_file():
            try:
                payload = _load_json(path)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                payload = None
            if isinstance(payload, dict):
                return name
    return None


def validate_qwen4_vision_artifact(
    destination: Path | str,
    *,
    expected_dtype: str | None = None,
) -> dict[str, Any]:
    """Fail-closed pure-CPU Law 1 validation of a Qwen4 multimodal artifact.

    Verifies exact vision key count, Law 1 untouched float dtypes
    (``BF16``/``F16``/``F32`` — never quantized), and merger ``out_hidden_size``
    parity against ``text_config.hidden_size`` across Qwen4-27B (``5120``),
    Qwen4-35B-A3B (``2048``), and Qwen4-4B (``2560``). Reads only JSON configs
    and safetensors headers — never allocates GPU/MLX buffers.
    """
    from mtplx.backends import qwen4_defaults as q4d

    target_dir = _resolve_pair_target_dir(Path(destination))
    config_path = target_dir / "config.json"
    if not config_path.is_file():
        raise VisionGraftError(f"{target_dir} is missing config.json")
    config = _load_json(config_path)
    if not isinstance(config, dict) or not is_qwen4_vision_config(config):
        raise VisionGraftError(f"{target_dir} is not a Qwen4 config")

    vcfg = config.get("vision_config")
    if not isinstance(vcfg, dict):
        raise VisionGraftError(f"{target_dir} has no vision_config in config.json")

    vdefaults = q4d.vision_defaults_for(config)
    vision_hidden = _scalar_int(vcfg.get("hidden_size"), int(vdefaults["hidden_size"]))
    intermediate_size = _scalar_int(
        vcfg.get("intermediate_size"), int(vdefaults["intermediate_size"])
    )
    in_channels = _scalar_int(vcfg.get("in_channels"), int(vdefaults["in_channels"]))
    patch_size = _scalar_int(vcfg.get("patch_size"), int(vdefaults["patch_size"]))
    temporal_patch_size = _scalar_int(
        vcfg.get("temporal_patch_size"), int(vdefaults["temporal_patch_size"])
    )
    spatial_merge_size = _scalar_int(
        vcfg.get("spatial_merge_size"), int(vdefaults["spatial_merge_size"])
    )
    num_pos_embed = _scalar_int(
        vcfg.get("num_position_embeddings"), int(vdefaults["num_position_embeddings"])
    )
    out_hidden_size = _scalar_int(
        vcfg.get("out_hidden_size"), int(vdefaults["out_hidden_size"])
    )
    merged_dim = vision_hidden * (spatial_merge_size**2)

    text_cfg = config.get("text_config")
    text_hidden: int | None = None
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("hidden_size"), int):
        text_hidden = int(text_cfg["hidden_size"])
    elif isinstance(config.get("hidden_size"), int):
        text_hidden = int(config["hidden_size"])
    if text_hidden is not None and out_hidden_size != text_hidden:
        raise VisionGraftError(
            f"{target_dir} vision out_hidden_size ({out_hidden_size}) mismatches "
            f"text trunk hidden_size ({text_hidden})"
        )

    sidecar = _has_qwen4_processor_sidecar(target_dir)
    if sidecar is None:
        raise VisionGraftError(
            f"{target_dir} is missing preprocessor_config.json or processor_config.json"
        )

    index_path = target_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise VisionGraftError(f"{target_dir} is missing model.safetensors.index.json")
    index = _load_json(index_path)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise VisionGraftError(f"{target_dir} index has no valid weight_map")

    vision_prefix = resolve_vision_prefix(weight_map)
    if vision_prefix is None:
        raise VisionGraftError(
            f"{target_dir} index has no Qwen4 vision_tower.* or model.visual.* tensors"
        )

    expected_keys = expected_qwen4_vision_keys(config, vision_prefix=vision_prefix)
    missing_keys = sorted(k for k in expected_keys if k not in weight_map)
    if missing_keys:
        sample = ", ".join(missing_keys[:5])
        raise VisionGraftError(
            f"{target_dir} is missing {len(missing_keys)} expected Qwen4 vision "
            f"tensors (e.g. {sample})"
        )

    shards_to_keys: dict[str, list[str]] = {}
    for key in sorted(expected_keys):
        shards_to_keys.setdefault(str(weight_map[key]), []).append(key)

    pt_patch_shape = [
        vision_hidden,
        in_channels,
        temporal_patch_size,
        patch_size,
        patch_size,
    ]
    mlx_patch_shape = [
        vision_hidden,
        temporal_patch_size,
        patch_size,
        patch_size,
        in_channels,
    ]
    expected_shapes: dict[str, list[int]] = {
        f"{vision_prefix}patch_embed.proj.bias": [vision_hidden],
        f"{vision_prefix}pos_embed.weight": [num_pos_embed, vision_hidden],
        f"{vision_prefix}merger.norm.weight": [vision_hidden],
        f"{vision_prefix}merger.norm.bias": [vision_hidden],
        f"{vision_prefix}merger.linear_fc1.weight": [merged_dim, merged_dim],
        f"{vision_prefix}merger.linear_fc1.bias": [merged_dim],
        f"{vision_prefix}merger.linear_fc2.weight": [out_hidden_size, merged_dim],
        f"{vision_prefix}merger.linear_fc2.bias": [out_hidden_size],
    }

    dtypes_seen: dict[str, int] = {}
    for shard_name, keys in shards_to_keys.items():
        shard_path = target_dir / shard_name
        if not shard_path.is_file():
            raise VisionGraftError(
                f"{target_dir} is missing vision shard {shard_name}"
            )
        header_size, header = _read_safetensors_header(shard_path)
        shard_size = shard_path.stat().st_size
        for key in keys:
            info = header.get(key)
            if not isinstance(info, dict):
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} missing from shard {shard_name}"
                )
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or 8 + header_size + offsets[1] > shard_size
            ):
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has invalid offsets in {shard_name}"
                )
            dtype = info.get("dtype")
            shape = info.get("shape")
            if not isinstance(dtype, str) or not isinstance(shape, list):
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has invalid header metadata in {shard_name}"
                )
            if dtype not in _VALID_VISION_FLOAT_DTYPES:
                raise VisionGraftError(
                    f"Law 1 violation: Qwen4 vision tensor {key} has non-float dtype "
                    f"{dtype!r} (expected one of {sorted(_VALID_VISION_FLOAT_DTYPES)})"
                )
            if expected_dtype is not None and dtype != expected_dtype:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has dtype {dtype!r}, "
                    f"expected {expected_dtype!r}"
                )
            dtypes_seen[dtype] = dtypes_seen.get(dtype, 0) + 1

            if key == f"{vision_prefix}patch_embed.proj.weight":
                if shape not in (pt_patch_shape, mlx_patch_shape):
                    raise VisionGraftError(
                        f"Qwen4 vision tensor {key} has shape {shape}, "
                        f"expected {pt_patch_shape} or {mlx_patch_shape}"
                    )
                continue

            want_shape = expected_shapes.get(key)
            if want_shape is not None and shape != want_shape:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, expected {want_shape}"
                )
            if key.endswith(".attn.qkv.weight") and shape != [
                3 * vision_hidden,
                vision_hidden,
            ]:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, "
                    f"expected {[3 * vision_hidden, vision_hidden]}"
                )
            if key.endswith(".attn.qkv.bias") and shape != [3 * vision_hidden]:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, "
                    f"expected {[3 * vision_hidden]}"
                )
            if key.endswith(".attn.proj.weight") and shape != [
                vision_hidden,
                vision_hidden,
            ]:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, vision_hidden]}"
                )
            if key.endswith(".mlp.linear_fc1.weight") and shape != [
                intermediate_size,
                vision_hidden,
            ]:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, "
                    f"expected {[intermediate_size, vision_hidden]}"
                )
            if key.endswith(".mlp.linear_fc2.weight") and shape != [
                vision_hidden,
                intermediate_size,
            ]:
                raise VisionGraftError(
                    f"Qwen4 vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, intermediate_size]}"
                )
            if ".deepstack_merger_list." in key:
                if key.endswith(".linear_fc2.weight") and shape != [
                    out_hidden_size,
                    merged_dim,
                ]:
                    raise VisionGraftError(
                        f"Qwen4 vision tensor {key} has shape {shape}, "
                        f"expected {[out_hidden_size, merged_dim]}"
                    )
                if key.endswith(".linear_fc2.bias") and shape != [out_hidden_size]:
                    raise VisionGraftError(
                        f"Qwen4 vision tensor {key} has shape {shape}, "
                        f"expected {[out_hidden_size]}"
                    )

    return {
        "ok": True,
        "family": q4d.qwen4_variant(config) or "qwen4",
        "target_dir": str(target_dir),
        "vision_prefix": vision_prefix,
        "out_hidden_size": out_hidden_size,
        "total_tensors": len(expected_keys),
        "dtypes": dtypes_seen,
        "shards": sorted(shards_to_keys),
        "processor_sidecar": sidecar,
    }


def is_gemma4_vision_config(config: dict[str, Any]) -> bool:
    """Return True when ``config`` describes a Gemma 4 multimodal checkpoint."""
    model_type = str(config.get("model_type") or "").strip().lower()
    if model_type == "gemma4":
        return True
    vision_config = config.get("vision_config")
    if isinstance(vision_config, dict):
        if str(vision_config.get("model_type") or "").strip().lower() == "gemma4_vision":
            return True
    return False


def _nemochonk_vision_section(config: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("vision_config", "vision_encoder"):
        section = config.get(key)
        if isinstance(section, dict):
            return section
    return None


def is_nemochonk_vision_config(config: dict[str, Any]) -> bool:
    """Return True when ``config`` describes a Mistral 5 Nano (Pixtral) checkpoint."""
    if not isinstance(config, dict):
        return False
    model_type = str(config.get("model_type") or "").strip().lower().replace("-", "_")
    if model_type in {
        "nemochonk",
        "nemochonk_text",
        "mistral_large5",
        "mistral_large5_text",
    }:
        return True
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict):
        tmt = str(text_cfg.get("model_type") or "").strip().lower().replace("-", "_")
        if tmt in {
            "nemochonk",
            "nemochonk_text",
            "mistral_large5",
            "mistral_large5_text",
        }:
            return True
    vision_cfg = _nemochonk_vision_section(config)
    if isinstance(vision_cfg, dict):
        vmt = str(vision_cfg.get("model_type") or "").strip().lower().replace("-", "_")
        if vmt in {"pixtral", "pixtral_vision", "nemochonk_vision"}:
            return True
        if isinstance(config.get("vision_encoder"), dict) and (
            isinstance(config.get("gdp"), dict)
            or isinstance(config.get("dsa"), dict)
            or isinstance(config.get("hybrid_layer_pattern"), str)
        ):
            return True
    return False


def _resolve_nemochonk_vision_prefixes(
    weight_map: dict[str, Any],
) -> tuple[str, str] | None:
    """Return ``(vision_prefix, adapter_prefix)`` for a Pixtral Nano weight map, or None."""
    vision_prefix: str | None = None
    for candidate in NEMOCHONK_VISION_PREFIXES:
        if any(
            str(k) == f"{candidate}patch_conv.weight"
            or str(k).startswith(f"{candidate}transformer.layers.")
            for k in weight_map
        ):
            vision_prefix = candidate
            break
    if vision_prefix is None:
        return None
    if f"{vision_prefix}patch_merger.merging_layer.weight" in weight_map:
        adapter_prefix = vision_prefix
    else:
        adapter_prefix = ""
    return vision_prefix, adapter_prefix


def _nemochonk_vision_num_layers(vcfg: dict[str, Any]) -> Any:
    val = vcfg.get("num_hidden_layers")
    return vcfg.get("n_layers") if val is None else val


def _nemochonk_vision_num_heads(vcfg: dict[str, Any]) -> Any:
    val = vcfg.get("num_attention_heads")
    return vcfg.get("n_heads") if val is None else val


def expected_nemochonk_vision_keys(
    config: dict[str, Any],
    *,
    vision_prefix: str = "vision_encoder.",
    adapter_prefix: str = "",
) -> set[str]:
    """Return the exact set of Pixtral vision keys expected for Mistral 5 Nano.

    Official ``mistralai/NemoChonk-Nano-95B-A7B-Preview`` (30 layers):
    - ``patch_conv.weight``, ``ln_pre.weight`` (2)
    - ``patch_merger.merging_layer.weight``, ``pre_mm_projector_norm.weight``,
      ``vision_language_adapter.{w_in,w_out}.weight`` (4)
    - 9 tensors per transformer layer across ``num_hidden_layers`` / ``n_layers`` (30 -> 270)
    Total at default 30 layers: ``276`` tensors.
    """
    vcfg = _nemochonk_vision_section(config)
    if not isinstance(vcfg, dict):
        raise VisionGraftError(
            "Mistral 5 Nano config has no vision_config or vision_encoder dictionary"
        )
    raw_layers = _nemochonk_vision_num_layers(vcfg)
    if raw_layers is None:
        raw_layers = 30
    if not isinstance(raw_layers, int) or isinstance(raw_layers, bool) or raw_layers <= 0:
        raise VisionGraftError(
            f"Mistral 5 Nano vision config has invalid num_hidden_layers: {raw_layers!r}"
        )

    expected: set[str] = {
        f"{vision_prefix}patch_conv.weight",
        f"{vision_prefix}ln_pre.weight",
        f"{adapter_prefix}patch_merger.merging_layer.weight",
        f"{adapter_prefix}pre_mm_projector_norm.weight",
        f"{adapter_prefix}vision_language_adapter.w_in.weight",
        f"{adapter_prefix}vision_language_adapter.w_out.weight",
    }
    for layer_idx in range(raw_layers):
        base = f"{vision_prefix}transformer.layers.{layer_idx}."
        for suffix in _NEMOCHONK_VISION_LAYER_TENSOR_SUFFIXES:
            expected.add(f"{base}{suffix}")
    return expected


def _load_nemochonk_config(target_dir: Path) -> dict[str, Any]:
    config: dict[str, Any] = {}
    params_path = target_dir / "params.json"
    config_path = target_dir / "config.json"
    if params_path.is_file():
        loaded = _load_json(params_path)
        if isinstance(loaded, dict):
            config.update(loaded)
    if config_path.is_file():
        loaded = _load_json(config_path)
        if isinstance(loaded, dict):
            config.update(loaded)
    if not config:
        raise VisionGraftError(f"{target_dir} is missing config.json and params.json")
    return config


def _load_nemochonk_weight_map(target_dir: Path) -> dict[str, str]:
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        index_path = target_dir / index_name
        if index_path.is_file():
            index = _load_json(index_path)
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if not isinstance(weight_map, dict):
                raise VisionGraftError(f"{target_dir} {index_name} has no valid weight_map")
            return {str(k): str(v) for k, v in weight_map.items()}
    for single_name in ("model.safetensors", "consolidated.safetensors"):
        single_path = target_dir / single_name
        if single_path.is_file():
            _, header = _read_safetensors_header(single_path)
            return {
                str(k): single_name
                for k in header
                if k != "__metadata__"
            }
    raise VisionGraftError(
        f"{target_dir} is missing model.safetensors.index.json / consolidated.safetensors.index.json"
    )


def validate_nemochonk_vision_artifact(
    destination: Path | str,
    *,
    expected_dtype: str | None = None,
) -> dict[str, Any]:
    """Fail-closed pure-CPU Law 1 validation of Mistral 5 Nano's 276-tensor Pixtral tower.

    Accepts both official Mistral layouts (``params.json`` +
    ``consolidated.safetensors.index.json``) and forged MTPLX pack layouts
    (``config.json`` + ``model.safetensors.index.json``, with either native
    ``vision_encoder.*`` or normalized ``vision_tower.*`` keys). Reads only JSON
    metadata and safetensors headers; never allocates GPU/MLX buffers.
    """
    target_dir = _resolve_pair_target_dir(Path(destination))
    config = _load_nemochonk_config(target_dir)
    if not is_nemochonk_vision_config(config):
        raise VisionGraftError(f"{target_dir} is not a Mistral 5 Nano vision config")

    vcfg = _nemochonk_vision_section(config)
    if not isinstance(vcfg, dict):
        raise VisionGraftError(
            f"{target_dir} has no vision_config or vision_encoder in config"
        )
    missing_cfg = [
        k
        for k in ("hidden_size", "intermediate_size", "patch_size", "num_channels")
        if vcfg.get(k) is None
    ]
    if _nemochonk_vision_num_layers(vcfg) is None:
        missing_cfg.append("num_hidden_layers")
    if _nemochonk_vision_num_heads(vcfg) is None:
        missing_cfg.append("num_attention_heads")
    if missing_cfg:
        raise VisionGraftError(
            f"{target_dir} Pixtral vision config is missing required keys: {', '.join(missing_cfg)}"
        )

    vision_hidden = _scalar_int(vcfg.get("hidden_size"), 2048)
    intermediate_size = _scalar_int(vcfg.get("intermediate_size"), 6144)
    patch_size = _scalar_int(vcfg.get("patch_size"), 14)
    num_channels = _scalar_int(vcfg.get("num_channels"), 3)
    spatial_merge_size = _scalar_int(vcfg.get("spatial_merge_size"), 2)
    merged_dim = vision_hidden * (spatial_merge_size**2)

    text_cfg = config.get("text_config")
    text_hidden: int | None = None
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("hidden_size"), int):
        text_hidden = int(text_cfg["hidden_size"])
    elif isinstance(config.get("hidden_size"), int):
        text_hidden = int(config["hidden_size"])
    elif isinstance(config.get("dim"), int):
        text_hidden = int(config["dim"])

    weight_map = _load_nemochonk_weight_map(target_dir)
    prefixes = _resolve_nemochonk_vision_prefixes(weight_map)
    if prefixes is None:
        raise VisionGraftError(
            f"{target_dir} index has no Pixtral vision_encoder.* or vision_tower.* tensors"
        )
    vision_prefix, adapter_prefix = prefixes

    expected_keys = expected_nemochonk_vision_keys(
        config,
        vision_prefix=vision_prefix,
        adapter_prefix=adapter_prefix,
    )
    missing_keys = sorted(k for k in expected_keys if k not in weight_map)
    if missing_keys:
        sample = ", ".join(missing_keys[:5])
        raise VisionGraftError(
            f"Law 1 violation: {target_dir} is missing {len(missing_keys)} of "
            f"{len(expected_keys)} expected Pixtral vision tensors (e.g. {sample})"
        )

    shards_to_keys: dict[str, list[str]] = {}
    for key in sorted(expected_keys):
        shards_to_keys.setdefault(str(weight_map[key]), []).append(key)

    pt_patch_shape = [vision_hidden, num_channels, patch_size, patch_size]
    mlx_patch_shape = [vision_hidden, patch_size, patch_size, num_channels]
    expected_shapes: dict[str, list[int]] = {
        f"{vision_prefix}ln_pre.weight": [vision_hidden],
        f"{adapter_prefix}patch_merger.merging_layer.weight": [vision_hidden, merged_dim],
        f"{adapter_prefix}pre_mm_projector_norm.weight": [vision_hidden],
    }
    if text_hidden is not None:
        expected_shapes[f"{adapter_prefix}vision_language_adapter.w_in.weight"] = [
            text_hidden,
            vision_hidden,
        ]
        expected_shapes[f"{adapter_prefix}vision_language_adapter.w_out.weight"] = [
            text_hidden,
            text_hidden,
        ]

    dtypes_seen: dict[str, int] = {}
    for shard_name, keys in shards_to_keys.items():
        shard_path = target_dir / shard_name
        if not shard_path.is_file():
            raise VisionGraftError(
                f"{target_dir} is missing Pixtral vision shard {shard_name}"
            )
        header_size, header = _read_safetensors_header(shard_path)
        shard_size = shard_path.stat().st_size
        for key in keys:
            info = header.get(key)
            if not isinstance(info, dict):
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} missing from shard {shard_name}"
                )
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or 8 + header_size + offsets[1] > shard_size
            ):
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has invalid offsets in {shard_name}"
                )
            dtype = info.get("dtype")
            shape = info.get("shape")
            if not isinstance(dtype, str) or not isinstance(shape, list):
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has invalid header metadata in {shard_name}"
                )
            if dtype not in _NEMOCHONK_VALID_VISION_DTYPES:
                raise VisionGraftError(
                    f"Law 1 violation: Pixtral vision tensor {key} has invalid dtype "
                    f"{dtype!r} (expected one of {sorted(_NEMOCHONK_VALID_VISION_DTYPES)})"
                )
            if expected_dtype is not None and dtype != expected_dtype:
                raise VisionGraftError(
                    f"Law 1 violation: Pixtral vision tensor {key} has dtype {dtype!r}, "
                    f"expected {expected_dtype!r}"
                )
            dtypes_seen[dtype] = dtypes_seen.get(dtype, 0) + 1

            if key == f"{vision_prefix}patch_conv.weight":
                if shape not in (pt_patch_shape, mlx_patch_shape):
                    raise VisionGraftError(
                        f"Pixtral vision tensor {key} has shape {shape}, "
                        f"expected {pt_patch_shape} or {mlx_patch_shape}"
                    )
                continue

            want_shape = expected_shapes.get(key)
            if want_shape is not None and shape != want_shape:
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has shape {shape}, expected {want_shape}"
                )
            if key.endswith(
                (
                    ".attention.wq.weight",
                    ".attention.wk.weight",
                    ".attention.wv.weight",
                    ".attention.wo.weight",
                )
            ) and shape != [vision_hidden, vision_hidden]:
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, vision_hidden]}"
                )
            if key.endswith((".attention_norm.weight", ".ffn_norm.weight")) and shape != [
                vision_hidden
            ]:
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has shape {shape}, expected {[vision_hidden]}"
                )
            if key.endswith(
                (".feed_forward.w1.weight", ".feed_forward.w3.weight")
            ) and shape != [intermediate_size, vision_hidden]:
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has shape {shape}, "
                    f"expected {[intermediate_size, vision_hidden]}"
                )
            if key.endswith(".feed_forward.w2.weight") and shape != [
                vision_hidden,
                intermediate_size,
            ]:
                raise VisionGraftError(
                    f"Pixtral vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, intermediate_size]}"
                )

    return {
        "ok": True,
        "family": "nemochonk",
        "target_dir": str(target_dir),
        "vision_prefix": vision_prefix,
        "adapter_prefix": adapter_prefix,
        "text_hidden_size": text_hidden,
        "total_tensors": len(expected_keys),
        "dtypes": dtypes_seen,
        "shards": sorted(shards_to_keys),
    }


def _resolve_pair_target_dir(destination: Path) -> Path:
    """Resolve an assistant-pair root (``mtplx_pair.json``) to its ``target/`` dir."""
    if (destination / "model.safetensors.index.json").is_file():
        return destination
    pair_meta_path = destination / "mtplx_pair.json"
    if not pair_meta_path.is_file():
        return destination
    try:
        pair_meta = _load_json(pair_meta_path)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return destination
    if not isinstance(pair_meta, dict):
        return destination
    layout = pair_meta.get("layout")
    target_rel = layout.get("target") if isinstance(layout, dict) else None
    if isinstance(target_rel, str) and target_rel.strip():
        candidate = (destination / target_rel).resolve()
        try:
            candidate.relative_to(destination.resolve())
        except ValueError:
            return destination
        if (candidate / "model.safetensors.index.json").is_file():
            return candidate
    return destination


def _resolve_gemma4_prefixes(
    weight_map: dict[str, Any],
) -> tuple[str, str | None] | None:
    """Return ``(vision_prefix, embed_prefix)`` for a Gemma 4 weight map, or None."""
    vision_prefix: str | None = None
    for candidate in GEMMA4_VISION_PREFIXES:
        if any(str(k).startswith(candidate) for k in weight_map):
            vision_prefix = candidate
            break
    if vision_prefix is None:
        return None
    embed_prefix: str | None = None
    for candidate in GEMMA4_EMBED_VISION_PREFIXES:
        if any(str(k).startswith(candidate) for k in weight_map):
            embed_prefix = candidate
            break
    return vision_prefix, embed_prefix


def expected_gemma4_vision_keys(
    config: dict[str, Any],
    *,
    vision_prefix: str = "vision_tower.",
    embed_prefix: str = "embed_vision.",
) -> set[str]:
    """Return the exact set of vision + multimodal-embedder keys expected for Gemma 4.

    Mirrors ``google/gemma-4-31B-it`` and the normalized MTPLX Gemma 4 vision layout:
    - ``patch_embedder.input_proj.weight``
    - ``patch_embedder.position_embedding_table``
    - ``std_bias`` and ``std_scale`` when ``vision_config.standardize`` is True
    - 13 tensors per encoder layer (plus 28 clip-bound scalars per layer when
      ``vision_config.use_clipped_linears`` is True)
    - ``embed_vision.embedding_projection.weight``
    """
    vcfg = config.get("vision_config")
    if not isinstance(vcfg, dict):
        raise VisionGraftError("Gemma 4 config has no vision_config dictionary")
    raw_layers = vcfg.get("num_hidden_layers")
    if not isinstance(raw_layers, int) or raw_layers <= 0:
        raise VisionGraftError(
            f"Gemma 4 vision_config has invalid num_hidden_layers: {raw_layers!r}"
        )
    expected: set[str] = {
        f"{vision_prefix}patch_embedder.input_proj.weight",
        f"{vision_prefix}patch_embedder.position_embedding_table",
        f"{embed_prefix}embedding_projection.weight",
    }
    if bool(vcfg.get("standardize", False)):
        expected.add(f"{vision_prefix}std_bias")
        expected.add(f"{vision_prefix}std_scale")
    use_clipped = bool(vcfg.get("use_clipped_linears", False))
    for layer_idx in range(raw_layers):
        base = f"{vision_prefix}encoder.layers.{layer_idx}."
        for suffix in _GEMMA4_LAYER_TENSOR_SUFFIXES:
            expected.add(f"{base}{suffix}")
        if use_clipped:
            for stem in _GEMMA4_CLIPPABLE_LINEAR_STEMS:
                for bound in _GEMMA4_CLIP_BOUND_SUFFIXES:
                    expected.add(f"{base}{stem}.{bound}")
    return expected


def _has_gemma4_processor_sidecar(directory: Path) -> str | None:
    """Return the name of a valid Gemma 4 image-processor sidecar, or None."""
    proc_path = directory / "processor_config.json"
    if proc_path.is_file():
        try:
            payload = _load_json(proc_path)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("image_processor"), dict):
            return "processor_config.json"
    pre_path = directory / "preprocessor_config.json"
    if pre_path.is_file():
        try:
            payload = _load_json(pre_path)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict):
            return "preprocessor_config.json"
    return None


def _collect_vision_tensors(
    source: Path,
    weight_map: dict[str, str],
    prefixes: str | tuple[str, ...],
    *,
    skip_clip_bounds: bool = False,
    skip_rotary_emb: bool = False,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Return ``(source_key, output_key, shard_name, tensor_info)`` tuples,
    sorted by output key for a deterministic sidecar layout."""
    prefix_tuple = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
    by_file: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        key_str = str(key)
        if not key_str.startswith(prefix_tuple):
            continue
        if skip_rotary_emb and "rotary_emb" in key_str:
            continue
        if skip_clip_bounds and any(
            key_str.endswith("." + bound) for bound in _GEMMA4_CLIP_BOUND_SUFFIXES
        ):
            continue
        by_file.setdefault(str(shard), []).append(key_str)

    tensors: list[tuple[str, str, str, dict[str, Any]]] = []
    for shard_name, keys in by_file.items():
        shard = source / shard_name
        if not shard.is_file():
            raise VisionGraftError(
                f"source shard {shard_name} referenced by the index is missing"
            )
        header_size, header = _read_safetensors_header(shard)
        shard_size = shard.stat().st_size
        for key in keys:
            info = header.get(key)
            if not isinstance(info, dict):
                raise VisionGraftError(f"vision tensor {key} missing from {shard_name}")
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(item, int) for item in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or 8 + header_size + offsets[1] > shard_size
            ):
                raise VisionGraftError(
                    f"vision tensor {key} has invalid safetensors offsets in {shard_name}"
                )
            if not isinstance(info.get("dtype"), str) or not isinstance(
                info.get("shape"), list
            ):
                raise VisionGraftError(
                    f"vision tensor {key} has invalid safetensors metadata in {shard_name}"
                )
            tensors.append((key, _rename_vision_key(key), shard_name, info))
    tensors.sort(key=lambda item: item[1])
    return tensors


def _write_vision_sidecar(
    source: Path,
    tensors: list[tuple[str, str, str, dict[str, Any]]],
    target: Path,
) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for _, output_key, _, info in tensors:
        start, end = info["data_offsets"]
        length = end - start
        header[output_key] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [offset, offset + length],
        }
        offset += length
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")

    tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    handles: dict[str, Any] = {}
    header_sizes: dict[str, int] = {}
    try:
        with tmp.open("wb") as out:
            out.write(len(encoded).to_bytes(8, "little"))
            out.write(encoded)
            for source_key, _, shard_name, info in tensors:
                handle = handles.get(shard_name)
                if handle is None:
                    handle = (source / shard_name).open("rb")
                    handles[shard_name] = handle
                    header_sizes[shard_name], _ = _read_safetensors_header(
                        source / shard_name
                    )
                header_size = header_sizes[shard_name]
                start, end = info["data_offsets"]
                handle.seek(8 + header_size + start)
                payload = handle.read(end - start)
                if len(payload) != end - start:
                    raise VisionGraftError(
                        f"vision tensor {source_key} payload is truncated in {shard_name}"
                    )
                out.write(payload)
        os.replace(tmp, target)
    finally:
        for handle in handles.values():
            handle.close()
        if tmp.exists():
            tmp.unlink()


def _copy_vision_sidecars(
    source: Path, destination: Path, *, synthesize_processor_fallback: bool = True
) -> list[str]:
    copied: list[str] = []
    for name in _VISION_SIDECAR_FILES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, destination / name)
            copied.append(name)
    if synthesize_processor_fallback and "processor_config.json" not in copied:
        from mtplx.compressed_tensors import _processor_config_fallback

        _processor_config_fallback(destination)
        if (destination / "processor_config.json").exists():
            copied.append("processor_config.json")
    return copied


def validate_gemma4_vision_artifact(
    destination: Path | str,
    *,
    expected_dtype: str | None = None,
) -> dict[str, Any]:
    """Fail-closed pure-CPU validation of a Gemma 4 multimodal artifact.

    Accepts either a Gemma 4 target directory or an assistant-pair root
    carrying ``mtplx_pair.json`` (resolved to ``layout.target``). Reads only
    JSON configs and safetensors headers — never allocates GPU/MLX buffers.
    """
    target_dir = _resolve_pair_target_dir(Path(destination))
    config_path = target_dir / "config.json"
    if not config_path.is_file():
        raise VisionGraftError(f"{target_dir} is missing config.json")
    config = _load_json(config_path)
    if not isinstance(config, dict) or not is_gemma4_vision_config(config):
        raise VisionGraftError(f"{target_dir} is not a Gemma 4 config")

    vcfg = config.get("vision_config")
    if not isinstance(vcfg, dict):
        raise VisionGraftError(f"{target_dir} has no vision_config in config.json")
    if str(vcfg.get("model_type") or "").strip().lower() != "gemma4_vision":
        raise VisionGraftError(
            f"{target_dir} vision_config.model_type must be 'gemma4_vision', "
            f"got {vcfg.get('model_type')!r}"
        )
    missing_cfg = [
        k for k in _GEMMA4_REQUIRED_VISION_CONFIG_KEYS if vcfg.get(k) is None
    ]
    if missing_cfg:
        raise VisionGraftError(
            f"{target_dir} vision_config is missing required keys: {', '.join(missing_cfg)}"
        )
    missing_toks = [
        k for k in ("image_token_id", "boi_token_id", "eoi_token_id") if k not in config
    ]
    if missing_toks:
        raise VisionGraftError(
            f"{target_dir} config.json is missing Gemma 4 vision token ids: "
            f"{', '.join(missing_toks)}"
        )

    sidecar = _has_gemma4_processor_sidecar(target_dir)
    if sidecar is None:
        raise VisionGraftError(
            f"{target_dir} is missing processor_config.json (with image_processor) "
            "or preprocessor_config.json"
        )

    index_path = target_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise VisionGraftError(f"{target_dir} is missing model.safetensors.index.json")
    index = _load_json(index_path)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise VisionGraftError(f"{target_dir} index has no valid weight_map")

    prefixes = _resolve_gemma4_prefixes(weight_map)
    if prefixes is None:
        raise VisionGraftError(
            f"{target_dir} index has no Gemma 4 vision_tower.* tensors"
        )
    vision_prefix, embed_prefix = prefixes
    if embed_prefix is None:
        raise VisionGraftError(
            f"{target_dir} index carries {vision_prefix}* tensors but is missing "
            "embed_vision.embedding_projection.weight"
        )

    expected_keys = expected_gemma4_vision_keys(
        config, vision_prefix=vision_prefix, embed_prefix=embed_prefix
    )
    missing_keys = sorted(k for k in expected_keys if k not in weight_map)
    if missing_keys:
        sample = ", ".join(missing_keys[:5])
        raise VisionGraftError(
            f"{target_dir} is missing {len(missing_keys)} expected Gemma 4 vision "
            f"tensors (e.g. {sample})"
        )

    # Read safetensors headers only for shards referenced by expected vision keys.
    shards_to_keys: dict[str, list[str]] = {}
    for key in sorted(expected_keys):
        shards_to_keys.setdefault(str(weight_map[key]), []).append(key)

    vision_hidden = int(vcfg["hidden_size"])
    intermediate_size = int(vcfg["intermediate_size"])
    patch_size = int(vcfg["patch_size"])
    pos_embed_size = int(vcfg["position_embedding_size"])
    num_heads = int(vcfg["num_attention_heads"])
    num_kv_heads = int(vcfg.get("num_key_value_heads") or num_heads)
    head_dim = int(vcfg["head_dim"])
    text_cfg = config.get("text_config")
    text_hidden = (
        int(text_cfg["hidden_size"])
        if isinstance(text_cfg, dict) and isinstance(text_cfg.get("hidden_size"), int)
        else None
    )

    expected_shapes: dict[str, list[int]] = {
        f"{vision_prefix}patch_embedder.input_proj.weight": [
            vision_hidden,
            3 * patch_size * patch_size,
        ],
        f"{vision_prefix}patch_embedder.position_embedding_table": [
            2,
            pos_embed_size,
            vision_hidden,
        ],
    }
    if bool(vcfg.get("standardize", False)):
        expected_shapes[f"{vision_prefix}std_bias"] = [vision_hidden]
        expected_shapes[f"{vision_prefix}std_scale"] = [vision_hidden]
    if text_hidden is not None:
        expected_shapes[f"{embed_prefix}embedding_projection.weight"] = [
            text_hidden,
            vision_hidden,
        ]

    dtypes_seen: dict[str, int] = {}
    for shard_name, keys in shards_to_keys.items():
        shard_path = target_dir / shard_name
        if not shard_path.is_file():
            raise VisionGraftError(
                f"{target_dir} is missing vision shard {shard_name}"
            )
        header_size, header = _read_safetensors_header(shard_path)
        shard_size = shard_path.stat().st_size
        for key in keys:
            info = header.get(key)
            if not isinstance(info, dict):
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} missing from shard {shard_name}"
                )
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or 8 + header_size + offsets[1] > shard_size
            ):
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has invalid offsets in {shard_name}"
                )
            dtype = info.get("dtype")
            shape = info.get("shape")
            if not isinstance(dtype, str) or not isinstance(shape, list):
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has invalid header metadata in {shard_name}"
                )
            if dtype not in _VALID_VISION_FLOAT_DTYPES:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has non-float dtype {dtype!r} "
                    f"(expected one of {sorted(_VALID_VISION_FLOAT_DTYPES)})"
                )
            if expected_dtype is not None and dtype != expected_dtype:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has dtype {dtype!r}, "
                    f"expected {expected_dtype!r}"
                )
            dtypes_seen[dtype] = dtypes_seen.get(dtype, 0) + 1
            want_shape = expected_shapes.get(key)
            if want_shape is not None and shape != want_shape:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, expected {want_shape}"
                )
            if key.endswith(".self_attn.q_proj.linear.weight") and shape != [
                num_heads * head_dim,
                vision_hidden,
            ]:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, "
                    f"expected {[num_heads * head_dim, vision_hidden]}"
                )
            if key.endswith(
                (".self_attn.k_proj.linear.weight", ".self_attn.v_proj.linear.weight")
            ) and shape != [num_kv_heads * head_dim, vision_hidden]:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, "
                    f"expected {[num_kv_heads * head_dim, vision_hidden]}"
                )
            if key.endswith(".self_attn.o_proj.linear.weight") and shape != [
                vision_hidden,
                num_heads * head_dim,
            ]:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, num_heads * head_dim]}"
                )
            if key.endswith(
                (".mlp.gate_proj.linear.weight", ".mlp.up_proj.linear.weight")
            ) and shape != [intermediate_size, vision_hidden]:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, "
                    f"expected {[intermediate_size, vision_hidden]}"
                )
            if key.endswith(".mlp.down_proj.linear.weight") and shape != [
                vision_hidden,
                intermediate_size,
            ]:
                raise VisionGraftError(
                    f"Gemma 4 vision tensor {key} has shape {shape}, "
                    f"expected {[vision_hidden, intermediate_size]}"
                )

    vision_count = sum(1 for k in expected_keys if k.startswith(vision_prefix))
    embed_count = sum(1 for k in expected_keys if k.startswith(embed_prefix))
    return {
        "ok": True,
        "family": "gemma4",
        "target_dir": str(target_dir),
        "vision_prefix": vision_prefix,
        "embed_prefix": embed_prefix,
        "vision_tensors": vision_count,
        "embed_vision_tensors": embed_count,
        "total_tensors": len(expected_keys),
        "dtypes": dtypes_seen,
        "shards": sorted(shards_to_keys),
        "processor_sidecar": sidecar,
    }


def _verify_strict_load(destination: Path) -> None:
    # Bypass mtplx.vision.load_vision_tower so the module-level cache never
    # serves a pre-graft tower for the same path.
    from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionTower

    Qwen3VLVisionTower.from_model_dir(str(destination))


def graft_vision_tower(
    source: Path | str,
    destination: Path | str,
    *,
    dry_run: bool = False,
    verify_load: bool = True,
) -> dict[str, Any]:
    """Graft the vision tower from ``source`` into ``destination``.

    Idempotent: a destination whose index already resolves a vision prefix
    is left untouched, and a text-only source is a no-op. Supports Qwen3-VL
    (``vision_tower.*`` / ``model.visual.*``) and Gemma 4 (``model.vision_tower.*``
    + ``model.embed_vision.*`` or ``vision_tower.*`` + ``embed_vision.*``),
    including assistant-pair destinations (resolved via ``mtplx_pair.json`` to
    ``layout.target``). Returns a report dict whose ``status`` is one of
    ``grafted``, ``already-present``, ``no-vision-in-source``,
    ``no-destination-index``, or ``dry-run``.
    """
    source = Path(source)
    destination = _resolve_pair_target_dir(Path(destination))
    report: dict[str, Any] = {
        "source": str(source),
        "destination": str(destination),
        "vision_file": VISION_FILE,
    }

    # A destination without a (well-formed) weight index cannot register
    # vision tensors; artifact completeness is enforced elsewhere (forge
    # verification, _validate_vision_payload), so this is a no-op here.
    dest_index_path = destination / "model.safetensors.index.json"
    if not dest_index_path.is_file():
        report["status"] = "no-destination-index"
        return report
    dest_index = _load_json(dest_index_path)
    dest_weight_map = dest_index.get("weight_map")
    if not isinstance(dest_weight_map, dict):
        report["status"] = "no-destination-index"
        return report
    if (
        resolve_vision_prefix(dest_weight_map) is not None
        or _resolve_gemma4_prefixes(dest_weight_map) is not None
        or _resolve_nemochonk_vision_prefixes(dest_weight_map) is not None
    ):
        report["status"] = "already-present"
        return report

    source_index_path = source / "model.safetensors.index.json"
    if not source_index_path.is_file():
        source_index_path = source / "consolidated.safetensors.index.json"
    if not source_index_path.is_file():
        report["status"] = "no-vision-in-source"
        return report
    source_index = _load_json(source_index_path)
    source_weight_map = source_index.get("weight_map")
    if not isinstance(source_weight_map, dict):
        report["status"] = "no-vision-in-source"
        return report

    source_config_path = source / "config.json"
    source_params_path = source / "params.json"
    source_config: Any = {}
    if source_params_path.is_file():
        loaded_params = _load_json(source_params_path)
        if isinstance(loaded_params, dict):
            source_config.update(loaded_params)
    if source_config_path.is_file():
        loaded_cfg = _load_json(source_config_path)
        if isinstance(loaded_cfg, dict):
            source_config.update(loaded_cfg)
        else:
            source_config = loaded_cfg
    gemma4_source = isinstance(source_config, dict) and is_gemma4_vision_config(
        source_config
    )
    nemochonk_source = (
        not gemma4_source
        and isinstance(source_config, dict)
        and is_nemochonk_vision_config(source_config)
    )
    qwen4_source = (
        not gemma4_source
        and not nemochonk_source
        and isinstance(source_config, dict)
        and is_qwen4_vision_config(source_config)
    )

    embed_prefix: str | None = None
    nemochonk_adapter_prefix: str = ""
    if gemma4_source:
        gemma4_prefixes = _resolve_gemma4_prefixes(source_weight_map)
        if gemma4_prefixes is None:
            report["status"] = "no-vision-in-source"
            return report
        prefix, embed_prefix = gemma4_prefixes
        if embed_prefix is None:
            raise VisionGraftError(
                f"{source} carries Gemma 4 {prefix}* tensors but is missing "
                "embed_vision.embedding_projection.weight; refusing an incomplete graft"
            )
    elif nemochonk_source:
        nemo_prefixes = _resolve_nemochonk_vision_prefixes(source_weight_map)
        if nemo_prefixes is None:
            report["status"] = "no-vision-in-source"
            return report
        prefix, nemochonk_adapter_prefix = nemo_prefixes
    else:
        prefix = resolve_vision_prefix(source_weight_map)
        if prefix is None:
            report["status"] = "no-vision-in-source"
            return report

    if not isinstance(source_config, dict):
        raise VisionGraftError(f"{source} has invalid config.json")
    source_vision_config = (
        _nemochonk_vision_section(source_config)
        if nemochonk_source
        else source_config.get("vision_config")
    )
    if not isinstance(source_vision_config, dict):
        raise VisionGraftError(
            f"{source} carries vision tensors but no vision_config; refusing an "
            "inconsistent graft"
        )

    if gemma4_source:
        if _has_gemma4_processor_sidecar(source) is None:
            raise VisionGraftError(
                f"{source} has neither processor_config.json (with image_processor) "
                "nor preprocessor_config.json; refusing an incomplete Gemma 4 graft"
            )
        collect_prefixes: str | tuple[str, ...] = (prefix, embed_prefix)  # type: ignore[assignment]
        use_clipped = bool(source_vision_config.get("use_clipped_linears", False))
        tensors = _collect_vision_tensors(
            source,
            source_weight_map,
            collect_prefixes,
            skip_clip_bounds=not use_clipped,
            skip_rotary_emb=True,
        )
    elif nemochonk_source:
        expected_nemo_keys = expected_nemochonk_vision_keys(
            source_config,
            vision_prefix=prefix,
            adapter_prefix=nemochonk_adapter_prefix,
        )
        missing_source = sorted(k for k in expected_nemo_keys if k not in source_weight_map)
        if missing_source:
            raise VisionGraftError(
                f"Law 1 violation: {source} is missing {len(missing_source)} of "
                f"{len(expected_nemo_keys)} Pixtral vision tensors (e.g. {missing_source[0]})"
            )
        nemo_prefixes_tuple = (
            (prefix,)
            if nemochonk_adapter_prefix == prefix
            else (prefix, *_NEMOCHONK_ADAPTER_KEY_PREFIXES)
        )
        tensors = _collect_vision_tensors(source, source_weight_map, nemo_prefixes_tuple)
        # Keep strictly the expected Pixtral keys in their exact names.
        tensors = [
            (src_k, src_k, shard, info)
            for src_k, _out_k, shard, info in tensors
            if src_k in expected_nemo_keys
        ]
        for source_key, _, shard_name, info in tensors:
            dtype = info.get("dtype")
            if dtype not in _NEMOCHONK_VALID_VISION_DTYPES:
                raise VisionGraftError(
                    f"Law 1 violation: refusing to graft invalid Pixtral vision tensor "
                    f"{source_key} (dtype={dtype!r} in {shard_name})"
                )
    else:
        if not (source / "preprocessor_config.json").is_file():
            raise VisionGraftError(
                f"{source} has no preprocessor_config.json; the runtime cannot decode "
                "images without it"
            )
        tensors = _collect_vision_tensors(source, source_weight_map, prefix)
        if qwen4_source:
            for source_key, _, shard_name, info in tensors:
                dtype = info.get("dtype")
                if dtype not in _VALID_VISION_FLOAT_DTYPES:
                    raise VisionGraftError(
                        f"Law 1 violation: refusing to graft non-float Qwen4 vision tensor "
                        f"{source_key} (dtype={dtype!r} in {shard_name})"
                    )

    collisions = [key for _, key, _, _ in tensors if key in dest_weight_map]
    if collisions:
        raise VisionGraftError(
            f"destination index already maps {len(collisions)} vision keys "
            f"(e.g. {collisions[0]})"
        )
    vision_bytes = sum(
        info["data_offsets"][1] - info["data_offsets"][0] for _, _, _, info in tensors
    )
    vision_parameters = sum(_tensor_parameters(info) for _, _, _, info in tensors)
    report.update(
        {
            "prefix": prefix,
            "tensors": len(tensors),
            "bytes": vision_bytes,
            "parameters": vision_parameters,
        }
    )
    if gemma4_source:
        report["family"] = "gemma4"
        report["embed_prefix"] = embed_prefix
        report["embed_vision_tensors"] = sum(
            1 for _, out_key, _, _ in tensors if out_key.startswith("embed_vision.")
        )

    if dry_run:
        report["status"] = "dry-run"
        return report

    _write_vision_sidecar(source, tensors, destination / VISION_FILE)

    for _, output_key, _, _ in tensors:
        dest_weight_map[output_key] = VISION_FILE
    metadata = dest_index.get("metadata")
    if isinstance(metadata, dict):
        if isinstance(metadata.get("total_size"), (int, float)):
            metadata["total_size"] = int(metadata["total_size"]) + vision_bytes
        if isinstance(metadata.get("total_parameters"), (int, float)):
            metadata["total_parameters"] = (
                int(metadata["total_parameters"]) + vision_parameters
            )
    _atomic_write_json(dest_index_path, dest_index)

    config_path = destination / "config.json"
    config = _load_json(config_path)
    parent_for_vision = dict(source_config)
    if isinstance(config.get("text_config"), dict) and "text_config" not in parent_for_vision:
        parent_for_vision["text_config"] = config["text_config"]
    elif "hidden_size" in config and "hidden_size" not in parent_for_vision:
        parent_for_vision["hidden_size"] = config["hidden_size"]
    config["vision_config"] = _normalize_vision_config(
        source_vision_config, parent_config=parent_for_vision
    )
    token_id_keys = (
        _GEMMA4_VISION_TOKEN_ID_KEYS if gemma4_source else _VISION_TOKEN_ID_KEYS
    )
    for key in token_id_keys:
        if key not in config and key in source_config:
            config[key] = source_config[key]
    if qwen4_source:
        from mtplx.backends import qwen4_defaults as q4d

        fallback_ids = q4d.vision_token_ids_for(parent_for_vision) or {}
        for key, value in fallback_ids.items():
            if key not in config:
                config[key] = value
    _atomic_write_json(config_path, config)

    report["sidecars"] = _copy_vision_sidecars(
        source,
        destination,
        synthesize_processor_fallback=not (gemma4_source or nemochonk_source),
    )

    grafted_index = _load_json(dest_index_path)
    grafted_keys = [
        key
        for key, shard in grafted_index["weight_map"].items()
        if shard == VISION_FILE
    ]
    if len(grafted_keys) != len(tensors):
        raise VisionGraftError(
            f"index registers {len(grafted_keys)} vision tensors, expected {len(tensors)}"
        )

    if gemma4_source:
        validation = validate_gemma4_vision_artifact(destination)
        report["verified"] = {
            "spec": False,
            "gemma4_artifact": True,
            "strict_load": bool(verify_load),
            "total_tensors": validation["total_tensors"],
            "dtypes": validation["dtypes"],
        }
    elif nemochonk_source:
        validation = validate_nemochonk_vision_artifact(destination)
        report["family"] = "nemochonk"
        report["verified"] = {
            "spec": False,
            "nemochonk_artifact": True,
            "strict_load": bool(verify_load),
            "total_tensors": validation["total_tensors"],
            "dtypes": validation["dtypes"],
        }
    elif qwen4_source:
        validation = validate_qwen4_vision_artifact(destination)
        spec = vision_spec_for_model_dir(destination)
        if spec is None:
            raise VisionGraftError(
                f"graft finished but {destination} still resolves no vision spec"
            )
        if verify_load:
            _verify_strict_load(destination)
        report["family"] = validation["family"]
        report["verified"] = {
            "spec": True,
            "qwen4_artifact": True,
            "strict_load": bool(verify_load),
            "total_tensors": validation["total_tensors"],
            "out_hidden_size": validation["out_hidden_size"],
            "dtypes": validation["dtypes"],
        }
    else:
        spec = vision_spec_for_model_dir(destination)
        if spec is None:
            raise VisionGraftError(
                f"graft finished but {destination} still resolves no vision spec"
            )
        if verify_load:
            _verify_strict_load(destination)
        report["verified"] = {"spec": True, "strict_load": bool(verify_load)}

    report["status"] = "grafted"
    return report
