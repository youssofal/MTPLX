"""Model artifact inspection for Qwen3.6 MTP gates."""

from __future__ import annotations

import inspect
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

from .constants import (
    EXPECTED_ALL_PREQUANTIZED_MTP_KEYS,
    EXPECTED_MTP_KEYS,
    EXPECTED_MTP_TENSOR_COUNT,
    EXPECTED_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_MTP_KEYS,
    EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS,
    MULTIMODAL_SIDECARS,
    expand_mtp_layer_keys,
)
from .models.laguna_config import (
    LAGUNA_S_2_1_REPO_ID,
    LAGUNA_S_2_1_REQUIRED_FILES,
    LAGUNA_S_2_1_REVISION,
    LAGUNA_S_2_1_WEIGHT_SHARDS,
    is_laguna_s_2_1_mlx_4bit_config,
    laguna_s_2_1_artifact_integrity_errors,
)
from .profiles import (
    DEFAULT_FP16_HF_MODEL_ID,
    DEFAULT_FP16_PUBLIC_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_QUALITY_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID,
    BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    BONSAI_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    BONSAI_LEGACY_PUBLIC_MODEL_ID,
    BONSAI_LEGACY_LOCAL_NAME,
    FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    LEGACY_OPTIMIZED_HF_MODEL_ID,
    LEGACY_OPTIMIZED_PUBLIC_MODEL_ID,
    MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    OPTIMIZED_SPEED_V1_HF_MODEL_ID,
    OPTIMIZED_SPEED_V1_PUBLIC_MODEL_ID,
    OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID,
    QUALITY_FP16_HF_MODEL_ID,
    QUALITY_FP16_PUBLIC_MODEL_ID,
    QUALITY_HF_MODEL_ID,
    QUALITY_PUBLIC_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_PUBLIC_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_FP16_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_FP16_PUBLIC_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_PUBLIC_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    QWEN38_BARE_SPEED_HF_MODEL_ID,
    QWEN38_BARE_SPEED_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    QWEN38_BARE_SPEED_FP16_HF_MODEL_ID,
    QWEN38_BARE_SPEED_FP16_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_FP16_HF_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_FP16_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID,
)

MTP_KEY_PREFIXES = ("mtp.", "language_model.mtp.")
_KNOWN_PUBLIC_MODEL_ALIASES = {
    "flash-next-optimized-quality": FLASH_NEXT_OPTIMIZED_QUALITY_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID: FLASH_NEXT_OPTIMIZED_QUALITY_HF_MODEL_ID,
    Path(FLASH_NEXT_OPTIMIZED_QUALITY_HF_MODEL_ID).name.lower(): FLASH_NEXT_OPTIMIZED_QUALITY_HF_MODEL_ID,
    "bonsai-2-27b-optimized-speed": BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    BONSAI_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    Path(BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID).name.lower(): BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    BONSAI_LEGACY_PUBLIC_MODEL_ID: BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    BONSAI_LEGACY_LOCAL_NAME.lower(): BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    "mimo-v26-qwen-9b-optimized-speed": MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    Path(MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_HF_MODEL_ID).name.lower(): MIMO_V26_QWEN_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    "qwen35-4b-optimized-speed-v2": QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    "mtplx-qwen35-4b-optimized-speed-v2": QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    "mtplx-qwen35-4b-speed-v2": QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID: QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    "qwen35-4b-optimized-speed-v2-fp16": QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    "mtplx-qwen35-4b-optimized-speed-v2-fp16": QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    "mtplx-qwen35-4b-speed-v2-fp16": QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_PUBLIC_MODEL_ID: QWEN35_4B_OPTIMIZED_SPEED_V2_FP16_HF_MODEL_ID,
    # Served public ids (the exact strings /v1/models advertises) resolve to
    # their first-party repos. Explicit ids only — consistent with the July
    # 2026 contract-match-only identity stance (#57): pasting the id the
    # server displayed into `mtplx serve/run/pull --model` must work.
    OPTIMIZED_SPEED_V2_PUBLIC_MODEL_ID: OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    OPTIMIZED_SPEED_V1_PUBLIC_MODEL_ID: OPTIMIZED_SPEED_V1_HF_MODEL_ID,
    DEFAULT_FP16_PUBLIC_MODEL_ID: DEFAULT_FP16_HF_MODEL_ID,
    QUALITY_PUBLIC_MODEL_ID: QUALITY_HF_MODEL_ID,
    QUALITY_FP16_PUBLIC_MODEL_ID: QUALITY_FP16_HF_MODEL_ID,
    LEGACY_OPTIMIZED_PUBLIC_MODEL_ID: LEGACY_OPTIMIZED_HF_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: QWEN35_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN35_9B_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID: QWEN35_9B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: QWEN36_35B_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID: QWEN36_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_PUBLIC_MODEL_ID: QWEN36_35B_OPTIMIZED_BALANCE_HF_MODEL_ID,
    QWEN36_35B_OPTIMIZED_BALANCE_FP16_PUBLIC_MODEL_ID: QWEN36_35B_OPTIMIZED_BALANCE_FP16_HF_MODEL_ID,
    QWEN38_BARE_SPEED_PUBLIC_MODEL_ID: QWEN38_BARE_SPEED_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID: QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
    QWEN38_BARE_SPEED_FP16_PUBLIC_MODEL_ID: QWEN38_BARE_SPEED_FP16_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_FP16_PUBLIC_MODEL_ID: QWEN38_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_FP16_PUBLIC_MODEL_ID: QWEN38_OPTIMIZED_QUALITY_FP16_HF_MODEL_ID,
    FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID: FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
    # Artifact-basename aliases (folder-name style).
    "qwen3.5-9b-mtplx-optimized-speed": QWEN35_9B_OPTIMIZED_SPEED_HF_MODEL_ID,
    "qwen3.5-9b-mtplx-optimized-speed-fp16": QWEN35_9B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized-speed-v2": OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized-speed": OPTIMIZED_SPEED_V1_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized": LEGACY_OPTIMIZED_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized-speed-fp16": DEFAULT_FP16_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized-quality": QUALITY_HF_MODEL_ID,
    "qwen3.6-27b-mtplx-optimized-quality-fp16": QUALITY_FP16_HF_MODEL_ID,
    "qwen3.6-35b-a3b-mtplx-optimized-speed": QWEN36_35B_OPTIMIZED_SPEED_HF_MODEL_ID,
    "qwen3.6-35b-a3b-mtplx-optimized-speed-fp16": QWEN36_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    "qwen3.6-35b-a3b-mtplx-optimized-balance": QWEN36_35B_OPTIMIZED_BALANCE_HF_MODEL_ID,
    "qwen3.6-35b-a3b-mtplx-optimized-balance-fp16": QWEN36_35B_OPTIMIZED_BALANCE_FP16_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-bare-speed": QWEN38_BARE_SPEED_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-optimized-speed": QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-bare-speed-fp16": QWEN38_BARE_SPEED_FP16_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-optimized-speed-fp16": QWEN38_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-optimized-quality-fp16": QWEN38_OPTIMIZED_QUALITY_FP16_HF_MODEL_ID,
    "qwen3.8-27b-mtplx-optimized-quality": QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
    # Flash-Next basenames are derived, not hand-copied: this table drifted
    # from model_catalog and commands/public once already, which broke the
    # release-notes command `mtplx pull mtplx-flash-next-bare-speed`.
    # test_public_model_id_alias_tables_agree keeps all three in agreement.
    Path(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID).name.lower(): FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    Path(
        FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID
    ).name.lower(): FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
}


# Checkpoint prefixes the vision tower tensors live under (normalized vision
# layout, Hugging Face Qwen3.5 MoE layout, and Mistral Pixtral tower + adapters).
_VISION_TENSOR_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "embed_vision.",
    "model.embed_vision.",
    "model.visual.",
    "visual.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_NEMOCHONK_MTP_KEY_PREFIXES = (
    "mtp_layers.",
    "mtp_linear.",
    "mtp_norm.",
    "mtp_norm_e.",
    "mtp_norm_h.",
)
_LOCAL_SAFETENSORS_HEADER_MAX_BYTES = 16_000_000
_PAIR_TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "spiece.model",
    "vocab.json",
)
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_MULTI_SHARD_SAFETENSORS_RE = re.compile(
    r"^(?P<stem>.+)-(?P<index>\d+)-of-(?P<total>\d+)\.safetensors$"
)
_NON_404_STATUS_RE = re.compile(r"\b(401|403|429|500|502|503|504)\b")


class HFRepositoryNotFoundError(RuntimeError):
    """Raised when a Hugging Face repository itself does not exist (HTTP 404)."""


class HFMissingArtifactFileError(RuntimeError):
    """Raised when an existing HF repository is missing a required artifact file."""


def _is_commit_sha(value: str | None) -> bool:
    return bool(isinstance(value, str) and _COMMIT_SHA_RE.fullmatch(value.strip()))


def _call_with_optional_revision(fn: Any, *args: Any, revision: str | None) -> Any:
    if revision is None:
        return fn(*args)
    try:
        params = inspect.signature(fn).parameters
        accepts_revision = "revision" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_revision = True
    if accepts_revision:
        return fn(*args, revision=revision)
    return fn(*args)


def _is_nemochonk_config(config: dict[str, Any]) -> bool:
    from mtplx.backends import signature

    return signature.is_nemochonk(config)


def _vision_declared_in_config(config: dict[str, Any]) -> bool:
    if isinstance(config.get("vision_config"), dict):
        return True
    from mtplx.vision_graft import is_nemochonk_vision_config

    return is_nemochonk_vision_config(config) and isinstance(
        config.get("vision_encoder"), dict
    )


def _has_nemochonk_inline_vision_settings(config: dict[str, Any]) -> bool:
    """Mistral 5 Nano carries Pixtral processor settings inline in config/params.json."""
    from mtplx.vision_graft import (
        _nemochonk_vision_num_heads,
        _nemochonk_vision_num_layers,
        _nemochonk_vision_section,
        is_nemochonk_vision_config,
    )

    if not is_nemochonk_vision_config(config):
        return False
    vcfg = _nemochonk_vision_section(config)
    if not isinstance(vcfg, dict):
        return False
    required = ("hidden_size", "intermediate_size", "patch_size", "num_channels")
    return (
        all(vcfg.get(key) is not None for key in required)
        and _nemochonk_vision_num_layers(vcfg) is not None
        and _nemochonk_vision_num_heads(vcfg) is not None
    )


def _nested_mtp_layers(config: dict[str, Any]) -> int:
    tcfg = text_config(config)
    mtp_cfg = tcfg.get("mtp") if isinstance(tcfg.get("mtp"), dict) else config.get("mtp")
    if isinstance(mtp_cfg, dict) and mtp_cfg.get("n_layers") is not None:
        try:
            return max(0, int(mtp_cfg["n_layers"]))
        except (TypeError, ValueError):
            return 0
    return 0


def _expected_vision_tower_keys(
    config: dict[str, Any],
    vision_keys: Iterable[str] = (),
) -> tuple[set[str], int | None]:
    """Return ``(expected_keys, min_tensor_count)`` for a vision-bearing config."""

    key_list = [str(k) for k in vision_keys]
    from mtplx.vision_graft import (
        _nemochonk_vision_section,
        _resolve_nemochonk_vision_prefixes,
        expected_nemochonk_vision_keys,
        is_nemochonk_vision_config,
    )

    if is_nemochonk_vision_config(config):
        nvcfg = _nemochonk_vision_section(config)
        if not isinstance(nvcfg, dict):
            return set(), None
        prefixes = _resolve_nemochonk_vision_prefixes({k: "" for k in key_list})
        vision_prefix, adapter_prefix = prefixes if prefixes is not None else ("vision_encoder.", "")
        expected = expected_nemochonk_vision_keys(
            config,
            vision_prefix=vision_prefix,
            adapter_prefix=adapter_prefix,
        )
        return expected, len(expected)

    vcfg = config.get("vision_config")
    if not isinstance(vcfg, dict):
        return set(), None

    model_type = str(config.get("model_type") or "").strip().lower()
    vision_type = str(vcfg.get("model_type") or "").strip().lower()

    is_inkling = (
        model_type == "inkling2_loop"
        or vision_type == "aimv2"
        or any(k.startswith("vision_tower.backbone.") for k in key_list)
    )
    if is_inkling:
        n_layers = int(vcfg.get("num_hidden_layers") or 23)
        prefix = "vision_tower."
        for k in key_list:
            if ".backbone." in k:
                prefix = k.split("backbone.", 1)[0]
                break
        expected = {
            f"{prefix}backbone.embeddings.patch_embedding.weight",
            f"{prefix}backbone.embeddings.position_embedding",
            f"{prefix}backbone.embeddings.class_embedding",
            f"{prefix}backbone.embeddings.cls_position_embedding",
            f"{prefix}backbone.ln_pre.weight",
            f"{prefix}backbone.ln_pre.bias",
            f"{prefix}proj_in.weight",
            f"{prefix}proj_out.weight",
        }
        for idx in range(n_layers):
            base = f"{prefix}backbone.layers.{idx}."
            for stem in (
                "ln_1",
                "ln_2",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "mlp.c_fc",
                "mlp.c_proj",
            ):
                expected.add(f"{base}{stem}.weight")
                expected.add(f"{base}{stem}.bias")
            expected.add(f"{base}ls_1.gamma")
            expected.add(f"{base}ls_2.gamma")
        return expected, len(expected)

    is_gemma4 = (
        model_type.startswith("gemma4")
        or vision_type == "gemma4_vision"
        or any(
            k.startswith(("embed_vision.", "model.embed_vision."))
            or "patch_embedder.input_proj.weight" in k
            for k in key_list
        )
    )
    if is_gemma4:
        from mtplx.vision_graft import expected_gemma4_vision_keys

        vision_prefix = (
            "model.vision_tower."
            if any(k.startswith("model.vision_tower.") for k in key_list)
            else "vision_tower."
        )
        embed_prefix = (
            "model.embed_vision."
            if any(k.startswith("model.embed_vision.") for k in key_list)
            or vision_prefix == "model.vision_tower."
            else "embed_vision."
        )
        raw_n = vcfg.get("num_hidden_layers")
        if isinstance(raw_n, int) and raw_n > 0:
            expected = expected_gemma4_vision_keys(
                config, vision_prefix=vision_prefix, embed_prefix=embed_prefix
            )
            return expected, len(expected)
        return {f"{embed_prefix}embedding_projection.weight"}, None

    is_qwen_vl = (
        model_type in {
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_6",
            "qwen3_8",
            "qwen4",
            "qwen4_moe",
            "qwen4_exp",
            "prism_hadamard_qwen35",
            "qwen3_vl",
            "qwen3_vl_moe",
        }
        or vision_type.startswith(("qwen3", "qwen4"))
        or "depth" in vcfg
        or any(".patch_embed.proj." in k or ".blocks.0." in k for k in key_list)
    )
    if is_qwen_vl:
        depth = int(vcfg.get("depth") or 27)
        prefix = "model.visual."
        for candidate in ("model.visual.", "vision_tower.", "visual."):
            if any(k.startswith(candidate) for k in key_list):
                prefix = candidate
                break
        expected = {
            f"{prefix}patch_embed.proj.weight",
            f"{prefix}patch_embed.proj.bias",
            f"{prefix}pos_embed.weight",
            f"{prefix}merger.norm.weight",
            f"{prefix}merger.norm.bias",
            f"{prefix}merger.linear_fc1.weight",
            f"{prefix}merger.linear_fc1.bias",
            f"{prefix}merger.linear_fc2.weight",
            f"{prefix}merger.linear_fc2.bias",
        }
        for idx in range(depth):
            base = f"{prefix}blocks.{idx}."
            for stem in (
                "norm1",
                "norm2",
                "attn.qkv",
                "attn.proj",
                "mlp.linear_fc1",
                "mlp.linear_fc2",
            ):
                expected.add(f"{base}{stem}.weight")
                expected.add(f"{base}{stem}.bias")
        deepstack = vcfg.get("deepstack_visual_indexes")
        if isinstance(deepstack, list):
            for idx in range(len(deepstack)):
                base = f"{prefix}deepstack_merger_list.{idx}."
                for stem in ("norm", "linear_fc1", "linear_fc2"):
                    expected.add(f"{base}{stem}.weight")
                    expected.add(f"{base}{stem}.bias")
        return expected, len(expected)

    raw_layers = vcfg.get("depth") or vcfg.get("num_hidden_layers") or 1
    try:
        layer_count = max(1, int(raw_layers))
    except (TypeError, ValueError):
        layer_count = 1
    return set(), max(16, layer_count * 4)


def normalize_mtp_key(key: str) -> str:
    text = str(key)
    for prefix in MTP_KEY_PREFIXES:
        if text.startswith(prefix):
            return "mtp." + text[len(prefix) :]
    return text


def is_mtp_key(key: str) -> bool:
    text = str(key)
    return any(text.startswith(prefix) for prefix in MTP_KEY_PREFIXES)


def is_nemochonk_mtp_key(key: str) -> bool:
    text = str(key)
    return text.startswith(_NEMOCHONK_MTP_KEY_PREFIXES)


def _num_mtp_layers(config: dict[str, Any]) -> int:
    if config.get("model_type") == "inkling2_loop":
        return int((config.get("mtp_config") or {}).get("num_hidden_layers") or 0)
    tcfg = text_config(config)
    return int(
        tcfg.get("mtp_num_hidden_layers")
        or tcfg.get("num_nextn_predict_layers")
        or config.get("num_nextn_predict_layers")
        or _nested_mtp_layers(config)
        or 0
    )


def appended_mtp_layer_range(config: dict[str, Any]) -> range:
    """Layer indices holding an appended-layer MTP head.

    GLM MoE checkpoints ship the MTP head as extra decoder layers starting
    at ``num_hidden_layers`` (``model.layers.47.*`` for GLM-4.7-Flash),
    rather than under an ``mtp.`` prefix.  Returns an empty range when the
    config does not describe that layout.
    """
    tcfg = text_config(config)
    start = int(tcfg.get("num_hidden_layers") or config.get("num_hidden_layers") or 0)
    count = _num_mtp_layers(config)
    if start <= 0 or count <= 0:
        return range(0)
    return range(start, start + count)


def is_mtp_layers_namespace_key(key: str, config: dict[str, Any]) -> bool:
    """Match an MTP head kept in its own ``model.mtp_layers.N.`` namespace.

    MiMo stores the head neither under an ``mtp.`` prefix nor as an appended
    decoder layer, but in a separate namespace beside ``model.layers.*``.
    ``mimo_mtp_patch`` already reads that form, so extraction only has to
    select the keys; no rewrite is needed.
    """
    text = str(key)
    count = _num_mtp_layers(config)
    return count > 0 and any(
        text.startswith(f"model.mtp_layers.{index}.") for index in range(count)
    )


def uses_mtp_layers_namespace(config: dict[str, Any]) -> bool:
    return _num_mtp_layers(config) > 0


def uses_appended_layer_mtp(config: dict[str, Any]) -> bool:
    return len(appended_mtp_layer_range(config)) > 0


def is_appended_layer_mtp_key(key: str, config: dict[str, Any]) -> bool:
    text = str(key)
    return any(
        text.startswith(f"model.layers.{index}.")
        for index in appended_mtp_layer_range(config)
    )


def _qwen_moe_numbered_expert_keys(
    config: dict[str, Any],
    *,
    prequantized: bool,
) -> tuple[set[str], int, str]:
    tcfg = text_config(config)
    num_experts = int(tcfg.get("num_experts") or 0)
    n_layers = max(_num_mtp_layers(config), 1)
    keys: set[str] = {
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }
    for layer_index in range(n_layers):
        base = f"mtp.layers.{layer_index}"
        keys.update(
            {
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
        )
        for expert_index in range(num_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                prefix = f"{base}.mlp.experts.{expert_index}.{proj}"
                keys.add(f"{prefix}.weight")
                if prequantized:
                    keys.add(f"{prefix}.scales")
                    keys.add(f"{prefix}.biases")
    sidecar_format = "prequantized-mlx-affine-qwen-moe-experts" if prequantized else "bf16-qwen-moe-experts"
    return keys, len(keys), sidecar_format


def _has_numbered_moe_experts(keys: set[str]) -> bool:
    marker = ".mlp.experts."
    return any(
        marker in key
        and len(parts := key.split(marker, 1)[1].split(".", 1)) == 2
        and parts[0].isdigit()
        for key in keys
    )


def _expected_prequantized_keys_for_present_aux(
    base_keys: set[str],
    normalized_keys: set[str],
) -> set[str]:
    """Require complete quant triples only for modules that carry aux leaves."""
    aux_prefixes = {
        key.rsplit(".", 1)[0]
        for key in normalized_keys
        if key.endswith(".scales") or key.endswith(".biases")
    }
    expected = set(base_keys)
    for prefix in aux_prefixes:
        if f"{prefix}.weight" in base_keys:
            expected.add(f"{prefix}.scales")
            expected.add(f"{prefix}.biases")
    return expected


def _mtp_expected_key_set(
    config: dict[str, Any],
    *,
    keys: tuple[str, ...] = (),
) -> tuple[set[str], int, str]:
    if config.get("model_type") == "inkling2_loop":
        from .models.inkling.layout import draft_keys

        expected = draft_keys(int(config["mtp_config"]["num_hidden_layers"]))
        return expected, len(expected), "inkling-dspark"
    nemochonk_keys = {str(key) for key in keys if is_nemochonk_mtp_key(key)}
    if nemochonk_keys or _is_nemochonk_config(config):
        has_linear = "mtp_linear.weight" in nemochonk_keys
        has_layer0 = any(key.startswith("mtp_layers.0.") for key in nemochonk_keys)
        if has_linear and has_layer0:
            return nemochonk_keys, len(nemochonk_keys), "embedded-nemochonk-mtp"
        required = {"mtp_linear.weight", "mtp_layers.0.attention.wq.weight"}
        return required, len(required), "embedded-nemochonk-mtp"
    mtp_quant = config.get("mtplx_mtp_quantization", {})
    prequantized = isinstance(mtp_quant, dict) and bool(mtp_quant.get("prequantized"))
    quant_policy = str(mtp_quant.get("policy") or "") if isinstance(mtp_quant, dict) else ""
    normalized = {normalize_mtp_key(key) for key in keys}
    # Every named key set below is the canonical depth-1 template; checkpoints
    # declaring mtp_num_hidden_layers > 1 replicate the layer keys per index.
    n_layers = max(_num_mtp_layers(config), 1)

    def _expanded(base: tuple[str, ...]) -> set[str]:
        return expand_mtp_layer_keys(base, n_layers)

    if _is_qwen4_exp_mtp_layout(config, normalized):
        base_keys = _expanded(_EXPECTED_QWEN4_EXP_MTP_BASE_KEYS)
        has_prequantized_aux = any(
            key.endswith(".scales") or key.endswith(".biases")
            for key in normalized
        )
        if prequantized or has_prequantized_aux:
            expected = _expected_prequantized_keys_for_present_aux(base_keys, normalized)
            return expected, len(expected), "prequantized-mlx-affine-qwen4-exp"
        return base_keys, len(base_keys), "bf16-qwen4-exp"

    if _is_qwen_moe_mtp_layout(config, normalized):
        if any(".mlp.switch_mlp." in key for key in normalized):
            has_prequantized_aux = any(
                key.endswith(".scales") or key.endswith(".biases")
                for key in normalized
            )
            if prequantized or has_prequantized_aux:
                expected = _expected_prequantized_keys_for_present_aux(
                    _expanded(EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS),
                    normalized,
                )
                return (
                    expected,
                    len(expected),
                    "prequantized-mlx-affine-qwen-moe-switch-mlx",
                )
            expected = _expanded(EXPECTED_QWEN_MOE_SWITCH_MLP_MTP_KEYS)
            return (
                expected,
                len(expected),
                "bf16-qwen-moe-switch-mlx",
            )
        if _has_numbered_moe_experts(normalized):
            has_prequantized_aux = any(
                key.endswith(".scales") or key.endswith(".biases")
                for key in normalized
            )
            return _qwen_moe_numbered_expert_keys(
                config,
                prequantized=prequantized or has_prequantized_aux,
            )
        if prequantized or normalized == _expanded(EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS):
            expected = _expanded(EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS)
            return (
                expected,
                len(expected),
                "prequantized-mlx-affine-qwen-moe",
            )
        expected = _expanded(EXPECTED_QWEN_MOE_MTP_KEYS)
        return (
            expected,
            len(expected),
            "bf16-qwen-moe",
        )
    if prequantized and quant_policy == "all":
        expected = _expanded(EXPECTED_ALL_PREQUANTIZED_MTP_KEYS)
        return (
            expected,
            len(expected),
            "prequantized-mlx-affine",
        )
    if prequantized:
        expected = _expanded(EXPECTED_PREQUANTIZED_MTP_KEYS)
        return (
            expected,
            len(expected),
            "prequantized-mlx-affine",
        )
    if normalized == _expanded(EXPECTED_ALL_PREQUANTIZED_MTP_KEYS):
        return (
            set(normalized),
            len(normalized),
            "prequantized-mlx-affine",
        )
    if normalized == _expanded(EXPECTED_PREQUANTIZED_MTP_KEYS):
        return (
            set(normalized),
            len(normalized),
            "prequantized-mlx-affine",
        )
    expected = _expanded(EXPECTED_MTP_KEYS)
    return expected, len(expected), "bf16"


def _observed_sidecar_format(sidecar_format: str, tensors: tuple[TensorInfo, ...]) -> str:
    if sidecar_format != "bf16" or not tensors:
        return sidecar_format
    dtypes = {tensor.dtype.upper() for tensor in tensors}
    if dtypes == {"F16"}:
        return "fp16"
    return sidecar_format


_EXPECTED_QWEN4_EXP_MTP_BASE_KEYS: tuple[str, ...] = (
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
    "mtp.layers.0.mlp.switch_mlp.down_proj.weight",
    "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
    "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
)


def _is_qwen4_exp_mtp_layout(config: dict[str, Any], normalized_keys: set[str]) -> bool:
    from .backends import qwen4_defaults as q4d

    if q4d.is_qwen4_config(config):
        return True
    tcfg = text_config(config)
    markers = (
        str(config.get("model_type") or ""),
        str(tcfg.get("model_type") or ""),
        " ".join(str(item) for item in (config.get("architectures") or [])),
        " ".join(str(item) for item in (tcfg.get("architectures") or [])),
    )
    if any("qwen4" in marker.lower() for marker in markers):
        return True
    return any(
        key.startswith("mtp.hyper_connection_mixer.")
        or key == "mtp.fc_embedding.weight"
        for key in normalized_keys
    )


def _is_qwen_moe_mtp_layout(config: dict[str, Any], normalized_keys: set[str]) -> bool:
    tcfg = text_config(config)
    markers = (
        str(config.get("model_type") or ""),
        str(tcfg.get("model_type") or ""),
        " ".join(str(item) for item in (config.get("architectures") or [])),
        " ".join(str(item) for item in (tcfg.get("architectures") or [])),
    )
    if any("qwen3_5_moe" in marker.lower() or "qwen3_5moe" in marker.lower() for marker in markers):
        return True
    return any(
        key.startswith("mtp.layers.0.mlp.experts.")
        or key.startswith("mtp.layers.0.mlp.switch_mlp.")
        or key.startswith("mtp.layers.0.mlp.shared_expert")
        for key in normalized_keys
    )


def load_config(model_dir: Path | str) -> dict[str, Any]:
    root = Path(model_dir)
    path = root / "config.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params_path = root / "params.json"
    if params_path.exists():
        return json.loads(params_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing config.json in {model_dir}")


def text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config", config)


_MTP_SIDECAR_CANDIDATES = (
    "mtp.safetensors",
    "mtp/weights.safetensors",
    "model-mtp.safetensors",
)


def _strip_leading_relative_path(path_text: str) -> str:
    text = str(path_text).strip()
    while text.startswith("./"):
        text = text[2:]
    return text.lstrip("/")


def _expected_mtp_file_from_listing(
    config: dict[str, Any], files: Iterable[str]
) -> str:
    extra = config.get("mlx_lm_extra_tensors", {})
    if isinstance(extra, dict) and extra.get("mtp_file"):
        return _strip_leading_relative_path(str(extra["mtp_file"]))
    file_set = {_strip_leading_relative_path(entry) for entry in files}
    for rel in _MTP_SIDECAR_CANDIDATES:
        if rel in file_set:
            return rel
    return _MTP_SIDECAR_CANDIDATES[0]


def expected_mtp_file(model_dir: Path | str, config: dict[str, Any] | None = None) -> Path:
    model_path = Path(model_dir)
    config = config if config is not None else load_config(model_path)
    extra = config.get("mlx_lm_extra_tensors", {})
    if isinstance(extra, dict) and extra.get("mtp_file"):
        return model_path / str(extra["mtp_file"])
    for rel in _MTP_SIDECAR_CANDIDATES:
        candidate = model_path / rel
        if candidate.exists():
            return candidate
    return model_path / _MTP_SIDECAR_CANDIDATES[0]


def mtp_weights_present_on_disk(
    model_dir: Path | str, config: dict[str, Any] | None = None
) -> bool:
    """Whether a model that declares MTP layers actually ships MTP weights.

    A conversion can declare ``num_nextn_predict_layers`` in the config while
    dropping the MTP weights themselves (e.g. the DeepSeek-V4-Flash 2bit-DQ
    build). The runtime uses this probe to tell that benign case (config field
    only -> degrade to autoregressive) apart from a genuine injection failure
    (weights present but unusable -> raise).

    Conservative by design: it only returns ``False`` when it can *positively*
    confirm absence via a shard index that carries no MTP-shaped keys under any
    known naming convention. A sidecar file, a missing/unreadable index, or any
    ambiguity returns ``True`` so the existing injection + validation path runs
    unchanged and a real detection bug on an MTP-bearing model still surfaces.
    """
    model_path = Path(model_dir)
    config = config if config is not None else load_config(model_path)

    # 1. Explicit MTP sidecar file (Qwen/GLM/hy3 external draft head).
    if expected_mtp_file(model_path, config).exists():
        return True

    index_path = _local_weight_index_path(model_path)
    if index_path is None:
        # No index to inspect: cannot prove absence, preserve legacy behavior.
        return True
    try:
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
    except Exception:
        return True
    keys = [str(k) for k in weight_map]

    # 2. Namespaced embedded MTP weights ("mtp.*" / "language_model.mtp.*" / Nano "mtp_linear.*" + "mtp_layers.0.*").
    if any(is_mtp_key(k) for k in keys):
        return True
    if "mtp_linear.weight" in weight_map and any(k.startswith("mtp_layers.0.") for k in keys):
        return True

    # 3. DeepSeek-style trailing MTP decoder layer(s) appended after the trunk:
    #    model.layers.{num_hidden_layers + i}.*
    start = int(
        text_config(config).get("num_hidden_layers")
        or config.get("num_hidden_layers")
        or 0
    )
    count = _num_mtp_layers(config)
    if start and count:
        wanted = tuple(f"model.layers.{start + i}." for i in range(count))
        if any(k.startswith(wanted) for k in keys):
            return True

    return False


@dataclass(frozen=True)
class TensorInfo:
    key: str
    dtype: str
    shape: tuple[int, ...]

    @property
    def elements(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "elements": self.elements,
        }


@dataclass(frozen=True)
class MTPInspection:
    mtp_file: str
    exists: bool
    tensor_count: int = 0
    sidecar_format: str = "bf16"
    expected_tensor_count: int = EXPECTED_MTP_TENSOR_COUNT
    metadata_only: bool = False
    tensors: tuple[TensorInfo, ...] = ()
    missing_expected_keys: tuple[str, ...] = ()
    extra_keys: tuple[str, ...] = ()
    error: str | None = None

    @property
    def passes_tensor_gate(self) -> bool:
        return (
            self.exists
            and not self.error
            and self.tensor_count == self.expected_tensor_count
            and not self.missing_expected_keys
            and not self.extra_keys
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "mtp_file": self.mtp_file,
            "exists": self.exists,
            "tensor_count": self.tensor_count,
            "sidecar_format": self.sidecar_format,
            "expected_tensor_count": self.expected_tensor_count,
            "metadata_only": self.metadata_only,
            "passes_tensor_gate": self.passes_tensor_gate,
            "missing_expected_keys": list(self.missing_expected_keys),
            "extra_keys": list(self.extra_keys),
            "tensors": [t.to_dict() for t in self.tensors],
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ModelInspection:
    model_dir: str
    config_exists: bool
    architecture: str | None
    model_type: str | None
    mtp_num_hidden_layers: int
    hidden_size: int | None
    num_hidden_layers: int | None
    vocab_size: int | None
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    laguna_s_2_1_mlx_4bit_match: bool = False
    laguna_s_2_1_artifacts_complete: bool = False
    mtp_pattern: str | None = None
    source: str = "local"
    quantization: dict[str, Any] = field(default_factory=dict)
    sidecars: dict[str, bool] = field(default_factory=dict)
    model_files: tuple[str, ...] = ()
    repo_files: tuple[str, ...] = ()
    weight_keys: tuple[str, ...] = field(default_factory=tuple, repr=False)
    mtp: MTPInspection | None = None
    runtime_contract_data: dict[str, Any] | None = None
    runtime_contract_error: str | None = None
    runtime_contract_path: str | None = None
    compatibility: dict[str, Any] = field(default_factory=dict)
    runtime_model: str | None = None
    assistant_model: str | None = None
    recommended_sampler: dict[str, Any] | None = None
    backend_status: str | None = None
    backend_artifact: dict[str, Any] | None = None
    gemma4_pair: dict[str, Any] | None = None
    vision_declared: bool = False
    missing_index_shards: tuple[str, ...] = ()
    requires_remote_code: bool = False
    resolved_revision: str | None = None
    vision_expected_tensors: int | None = None
    vision_missing_keys: tuple[str, ...] = ()
    vision_dtypes: tuple[str, ...] = ()
    vision_header_verified: bool = False
    vision_header_error: str | None = None
    vision_header_tensors: int | None = None
    vision_inline_processor: bool = False
    #: The family the config's contents say this is (``backends.signature``),
    #: whatever its ``model_type`` says; None when it is no hybrid trunk or
    #: when it carries keys no model class reads (``signature_unread``).
    family_signature: str | None = None
    signature_unread: tuple[str, ...] = ()

    @property
    def vision(self) -> dict[str, Any]:
        """Whether the artifact can take image input, from metadata and shard headers.

        Capable means all three pieces the vision path needs are present and
        intact: a vision config (``vision_config`` or Mistral ``vision_encoder``),
        a complete set of vision tower tensors (never a 1-tensor stub), and the
        image processor's settings (``preprocessor_config.json``,
        ``processor_config.json``, or validated inline publisher settings).
        """

        index_tensors = sum(
            1 for key in self.weight_keys if key.startswith(_VISION_TENSOR_PREFIXES)
        )
        tensors = (
            int(self.vision_header_tensors)
            if self.vision_header_verified and self.vision_header_tensors is not None
            else index_tensors
        )
        preprocessor = bool(
            self.sidecars.get("preprocessor_config.json")
            or self.sidecars.get("processor_config.json")
            or self.vision_inline_processor
        )
        min_required = (
            int(self.vision_expected_tensors)
            if isinstance(self.vision_expected_tensors, int)
            and self.vision_expected_tensors > 0
            else 16
        )
        complete_tower = (
            tensors >= min_required
            and not self.vision_missing_keys
            and self.vision_header_error is None
        )
        return {
            "declared": bool(self.vision_declared),
            "tower_tensors": tensors,
            "index_tower_tensors": index_tensors,
            "expected_tower_tensors": self.vision_expected_tensors,
            "missing_expected_keys": list(self.vision_missing_keys[:20]),
            "missing_expected_count": len(self.vision_missing_keys),
            "dtypes": list(self.vision_dtypes),
            "header_verified": bool(self.vision_header_verified),
            "header_error": self.vision_header_error,
            "preprocessor_config": preprocessor,
            "capable": bool(self.vision_declared and complete_tower and preprocessor),
        }

    @property
    def passes_primary_gate(self) -> bool:
        if self.compatibility:
            return bool(self.compatibility.get("can_run"))
        return (
            self.config_exists
            and (self.model_type or "").startswith("qwen3_5")
            and self.mtp_num_hidden_layers == 1
            and self.mtp is not None
            and self.mtp.passes_tensor_gate
        )

    def to_dict(self) -> dict[str, Any]:
        runtime_contract_path = (
            self.runtime_contract_path
            or self.compatibility.get("runtime_contract_path")
        )
        return {
            "model_dir": self.model_dir,
            "source": self.source,
            "resolved_revision": self.resolved_revision,
            "config_exists": self.config_exists,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "mtp_num_hidden_layers": self.mtp_num_hidden_layers,
            "mtp_pattern": self.mtp_pattern,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "vocab_size": self.vocab_size,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "laguna_s_2_1_mlx_4bit_match": self.laguna_s_2_1_mlx_4bit_match,
            "laguna_s_2_1_artifacts_complete": self.laguna_s_2_1_artifacts_complete,
            "quantization": self.quantization,
            "sidecars": self.sidecars,
            "vision": self.vision,
            "model_files": list(self.model_files),
            "repo_files": list(self.repo_files),
            "missing_index_shards": list(self.missing_index_shards),
            "passes_primary_gate": self.passes_primary_gate,
            "mtp": self.mtp.to_dict() if self.mtp else None,
            "runtime_contract_path": runtime_contract_path,
            "compatibility": self.compatibility,
            "runtime_model": self.runtime_model,
            "assistant_model": self.assistant_model,
            "recommended_sampler": self.recommended_sampler,
            "backend_status": self.backend_status,
            "backend_artifact": self.backend_artifact,
            "gemma4_pair": self.gemma4_pair,
            "mtp_supported": self.compatibility.get("mtp_supported"),
            "mtp_arch": self.compatibility.get("arch_id"),
            "recommended_backend": self.compatibility.get("recommended_backend"),
            "recommended_profile": self.compatibility.get("recommended_profile"),
            "runtime_compatibility": self.compatibility.get("runtime_compatibility"),
            "architecture_recognized": self.compatibility.get("recognized", False),
            "support_level": self.compatibility.get("support_level"),
            "support_notes": self.compatibility.get("support_notes"),
            "unverified_model": self.compatibility.get("unverified_model", False),
            "family_signature": self.family_signature,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def inspect_mtp_tensors(model_dir: Path | str, config: dict[str, Any] | None = None) -> MTPInspection:
    mtp_path = expected_mtp_file(model_dir, config)
    expected_keys, expected_count, sidecar_format = _mtp_expected_key_set(config or {})
    if not mtp_path.exists():
        return MTPInspection(
            mtp_file=str(mtp_path),
            exists=False,
            sidecar_format=sidecar_format,
            expected_tensor_count=expected_count,
        )

    tensors, tensor_error = _safetensors_header_tensor_infos(mtp_path)
    if tensor_error:
        return MTPInspection(
            mtp_file=str(mtp_path),
            exists=True,
            sidecar_format=sidecar_format,
            expected_tensor_count=expected_count,
            metadata_only=False,
            extra_keys=(tensor_error,),
            error=tensor_error,
        )

    key_set = {normalize_mtp_key(t.key) for t in tensors}
    expected_keys, expected_count, sidecar_format = _mtp_expected_key_set(
        config or {},
        keys=tuple(key_set),
    )
    sidecar_format = _observed_sidecar_format(sidecar_format, tuple(tensors))
    return MTPInspection(
        mtp_file=str(mtp_path),
        exists=True,
        tensor_count=len(tensors),
        sidecar_format=sidecar_format,
        expected_tensor_count=expected_count,
        metadata_only=True,
        tensors=tuple(tensors),
        missing_expected_keys=tuple(sorted(expected_keys - key_set)),
        extra_keys=tuple(sorted(key_set - expected_keys)),
    )


def _is_local_like_model_ref(value: str) -> bool:
    expanded = os.path.expanduser(value)
    if Path(expanded).exists():
        return True
    if value.startswith(("/", "./", "../", "~")):
        return True
    first = value.split("/", 1)[0]
    return first in {"models", "outputs", "RESEARCH:PLANS", "REFERENCES:TOOLS"}


def _canonicalize_qualified_hf_repo(repo_id: str) -> str:
    from .model_catalog import catalog_model_for_repo, catalog_model_matching

    catalog_match = catalog_model_for_repo(repo_id)
    if catalog_match is not None:
        return catalog_match.hf_model_id
    # catalog_model_matching treats qualified owner/repo refs strictly (no basename
    # matching), so explicit owner/repo aliases like mtplx/gemma4-mtplx-optimized-speed
    # resolve while third-party repos like alice/mtplx-laguna-s-2-1-4bit stay untouched.
    alias_match = catalog_model_matching(repo_id)
    if alias_match is not None:
        return alias_match.hf_model_id
    return repo_id


def _hf_repo_id_from_ref(value: Path | str) -> str | None:
    text = str(value).strip()
    if not text:
        return None
    if _is_local_like_model_ref(text):
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme in {"http", "https"}:
        host = parsed.netloc.lower()
        if host not in {"huggingface.co", "www.huggingface.co"}:
            return None
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            return None
        repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
        if not parts[0] or not repo:
            return None
        return _canonicalize_qualified_hf_repo(f"{parts[0]}/{repo}")
    if parsed.scheme:
        return None
    if "/" not in text and "\\" not in text:
        known_alias = _KNOWN_PUBLIC_MODEL_ALIASES.get(text.lower())
        if known_alias:
            return known_alias
        from .model_catalog import catalog_model_matching

        catalog_match = catalog_model_matching(text)
        if catalog_match is not None:
            return catalog_match.hf_model_id
    if "\\" in text:
        return None
    parts = [part for part in text.split("/") if part]
    if len(parts) == 2 and all(part not in {".", ".."} for part in parts):
        repo_id = "/".join(parts)
        return _canonicalize_qualified_hf_repo(repo_id)
    return None


def _hf_download_json(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return None, None, f"huggingface_hub is required for HF inspection: {exc}"
    from mtplx.hf_loader import _call_hub_with_anonymous_fallback, hf_token_for_download

    try:
        cache_dir = _hf_download_cache_dir()
        kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
        path, _token = _call_hub_with_anonymous_fallback(
            lambda token: hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                revision=revision,
                token=token,
                **kwargs,
            ),
            hf_token_for_download(),
        )
    except Exception as exc:
        return None, None, str(exc)
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), path, None
    except Exception as exc:
        return None, path, str(exc)


def _hf_download_cache_dir() -> Path | None:
    if any(os.environ.get(name) for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")):
        return None
    default = Path("~/.cache/huggingface").expanduser()
    if default.is_symlink() and not default.exists():
        fallback = Path("~/.mtplx/hf-cache").expanduser()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    try:
        default.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        fallback = Path("~/.mtplx/hf-cache").expanduser()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    return None


def _looks_like_missing_hf_file(error: str | None) -> bool:
    text = str(error or "").lower()
    return any(
        marker in text
        for marker in (
            "404",
            "entry not found",
            "not found",
            "does not exist",
        )
    )


def _exception_http_status_code(exc: BaseException) -> int | None:
    """Return the first HTTP status code attached to ``exc`` or its cause chain."""
    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        for raw in (
            getattr(getattr(cursor, "response", None), "status_code", None),
            getattr(cursor, "status_code", None),
            getattr(cursor, "code", None),
        ):
            if isinstance(raw, int) and not isinstance(raw, bool) and 100 <= raw <= 599:
                return raw
        cursor = cursor.__cause__ or cursor.__context__
    return None


def _looks_like_auth_or_non_404_text(error: str | None) -> bool:
    text = str(error or "").lower()
    if not text:
        return False
    if _NON_404_STATUS_RE.search(text):
        return True
    return any(
        marker in text
        for marker in (
            "unauthorized",
            "forbidden",
            "gatedrepoerror",
            "gated repo",
            "access to model",
            "cannot access gated",
            "invalid username or password",
            "invalid token",
            "timeout",
            "timed out",
            "connection",
            "temporary failure",
            "rate limit",
        )
    )


def _looks_like_repo_not_found_text(error: str | None) -> bool:
    text = str(error or "").lower()
    if not text:
        return False
    if _looks_like_auth_or_non_404_text(text):
        return False
    if any(
        file_marker in text
        for file_marker in (
            "entry not found",
            "entrynotfounderror",
            "localentrynotfounderror",
            "remoteentrynotfounderror",
            "file not found",
        )
    ):
        return False
    return any(
        marker in text
        for marker in (
            "repository not found",
            "repo not found",
            "repositorynotfounderror",
        )
    )


def _is_hf_repo_not_found_exception(exc: BaseException) -> bool:
    if isinstance(exc, HFMissingArtifactFileError):
        return False
    status_code = _exception_http_status_code(exc)
    if status_code is not None and status_code != 404:
        return False
    if _looks_like_auth_or_non_404_text(str(exc)):
        return False

    try:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            LocalEntryNotFoundError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
        )

        if isinstance(
            exc,
            (
                EntryNotFoundError,
                RemoteEntryNotFoundError,
                LocalEntryNotFoundError,
                GatedRepoError,
            ),
        ):
            return False
        if isinstance(exc, RepositoryNotFoundError):
            # HF Hub raises RepositoryNotFoundError with HTTP 401/403 for
            # private repos or invalid credentials; require HTTP 404 when a
            # response status is attached.
            return status_code == 404 if status_code is not None else True
    except Exception:
        pass

    if isinstance(exc, HFRepositoryNotFoundError):
        return True
    name = type(exc).__name__
    if name in {
        "EntryNotFoundError",
        "RemoteEntryNotFoundError",
        "LocalEntryNotFoundError",
        "GatedRepoError",
        "FileNotFoundError",
    }:
        return False
    if name == "RepositoryNotFoundError":
        return status_code == 404 if status_code is not None else True
    return _looks_like_repo_not_found_text(str(exc))


def _hf_resolve_repo_sha(
    repo_id: str,
    *,
    revision: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a Hugging Face repo ref once to its immutable 40-hex commit SHA."""
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return None, f"huggingface_hub is required for HF inspection: {exc}"
    from mtplx.hf_loader import _call_hub_with_anonymous_fallback, hf_token_for_download

    try:
        info, _token = _call_hub_with_anonymous_fallback(
            lambda token: HfApi().model_info(
                repo_id=repo_id,
                revision=revision,
                token=token,
            ),
            hf_token_for_download(),
        )
    except Exception as exc:
        if _is_hf_repo_not_found_exception(exc):
            raise HFRepositoryNotFoundError(
                f"HF repository {repo_id} not found: {exc}"
            ) from exc
        return None, str(exc)
    sha = getattr(info, "sha", None)
    if isinstance(sha, str) and _is_commit_sha(sha):
        return sha.strip().lower(), None
    return None, f"HF repository {repo_id} did not return a valid 40-hex commit SHA: {sha!r}"


def _hf_list_repo_files(
    repo_id: str,
    *,
    revision: str | None = None,
) -> tuple[set[str], str | None]:
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return set(), f"huggingface_hub is required for HF inspection: {exc}"
    from mtplx.hf_loader import _call_hub_with_anonymous_fallback, hf_token_for_download

    try:
        files, _token = _call_hub_with_anonymous_fallback(
            lambda token: HfApi().list_repo_files(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                token=token,
            ),
            hf_token_for_download(),
        )
        return set(files), None
    except Exception as exc:
        if _is_hf_repo_not_found_exception(exc):
            raise HFRepositoryNotFoundError(
                f"HF repository {repo_id} not found: {exc}"
            ) from exc
        return set(), str(exc)


def _hf_url(repo_id: str, filename: str, *, revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_url

    kwargs = {"revision": revision} if revision is not None else {}
    return hf_hub_url(repo_id=repo_id, filename=filename, repo_type="model", **kwargs)


def _hf_token() -> str | None:
    # One token policy for every Hub call MTPLX makes; see hf_token_for_download.
    from mtplx.hf_loader import hf_token_for_download

    token = hf_token_for_download()
    return token if isinstance(token, str) and token else None


def _url_origin_tuple(url: str) -> tuple[str, str, int] | None:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, int(port))


class _HFHeaderRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler for HF range fetches that protects bearer tokens.

    HF LFS objects routinely redirect from ``huggingface.co`` to signed CDN/Xet
    storage URLs. Keep redirects working while stripping ``Authorization``,
    ``Cookie``, and ``X-API-Key`` on any cross-origin hop and refusing
    non-HTTP(S) schemes or HTTPS -> HTTP downgrades.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        src_origin = _url_origin_tuple(req.full_url)
        dst_origin = _url_origin_tuple(resolved)
        if src_origin is None or dst_origin is None:
            raise urllib.error.URLError(
                f"refused unsafe redirect from {req.full_url} to {resolved}"
            )
        if src_origin[0] == "https" and dst_origin[0] != "https":
            raise urllib.error.URLError(
                f"refused HTTPS downgrade redirect from {req.full_url} to {resolved}"
            )
        redirected = super().redirect_request(req, fp, code, msg, headers, resolved)
        if redirected is None:
            return None
        if src_origin != dst_origin:
            for hdr in ("Authorization", "Cookie", "X-API-Key"):
                redirected.remove_header(hdr)
                redirected.unredirected_hdrs.pop(hdr, None)
                redirected.unredirected_hdrs.pop(hdr.capitalize(), None)
        return redirected


def _read_bounded(response: Any, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` bytes even if a server ignores HTTP Range."""
    remaining = max(0, int(max_bytes))
    chunks: list[bytes] = []
    while remaining > 0:
        chunk = response.read(min(remaining, 65_536))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _hf_fetch_prefix(
    repo_id: str,
    filename: str,
    *,
    end: int,
    revision: str | None = None,
) -> bytes:
    from mtplx.hf_loader import _call_hub_with_anonymous_fallback

    max_bytes = max(0, int(end) + 1)

    def fetch(token: str | bool) -> bytes:
        headers = {"Range": f"bytes=0-{int(end)}", "User-Agent": "mtplx-inspect/0.1"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        url = (
            _hf_url(repo_id, filename, revision=revision)
            if revision is not None
            else _hf_url(repo_id, filename)
        )
        request = urllib.request.Request(url, headers=headers)
        opener = urllib.request.build_opener(_HFHeaderRedirectHandler())
        with opener.open(request, timeout=30) as response:
            return _read_bounded(response, max_bytes)

    data, _token = _call_hub_with_anonymous_fallback(fetch, _hf_token() or False)
    return data


def _parse_safetensors_header_dict(
    header: dict[str, Any],
) -> tuple[tuple[TensorInfo, ...], str | None]:
    tensors: list[TensorInfo] = []
    for key, payload in sorted(header.items()):
        if key == "__metadata__":
            continue
        if not isinstance(payload, dict):
            return (), f"safetensors tensor metadata for {key!r} is not an object"
        shape = payload.get("shape")
        if not isinstance(shape, list):
            return (), f"safetensors tensor metadata for {key!r} has no shape"
        try:
            tensors.append(
                TensorInfo(
                    key=str(key),
                    dtype=str(payload.get("dtype") or ""),
                    shape=tuple(int(dim) for dim in shape),
                )
            )
        except Exception as exc:
            return (), f"safetensors tensor metadata for {key!r} is invalid: {exc}"
    return tuple(tensors), None


def _remote_safetensors_tensor_infos(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
) -> tuple[tuple[TensorInfo, ...], str | None]:
    rev_kwargs = {"revision": revision} if revision is not None else {}
    try:
        prefix = _hf_fetch_prefix(repo_id, filename, end=16_383, **rev_kwargs)
        if len(prefix) < 8:
            return (), "safetensors header is shorter than 8 bytes"
        header_len = int.from_bytes(prefix[:8], "little")
        needed = 8 + header_len
        if needed > 8_000_000:
            return (), f"safetensors header too large for metadata-only inspect: {needed} bytes"
        if len(prefix) < needed:
            prefix = _hf_fetch_prefix(repo_id, filename, end=needed - 1, **rev_kwargs)
        if len(prefix) < needed:
            return (), (
                f"safetensors header truncated: expected {needed} bytes, got {len(prefix)}"
            )
        header = json.loads(prefix[8:needed].decode("utf-8"))
        if not isinstance(header, dict):
            return (), "safetensors header is not a JSON object"
        return _parse_safetensors_header_dict(header)
    except Exception as exc:
        return (), str(exc)


def _remote_safetensors_keys(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
) -> tuple[tuple[str, ...], str | None]:
    rev_kwargs = {"revision": revision} if revision is not None else {}
    try:
        prefix = _hf_fetch_prefix(repo_id, filename, end=16_383, **rev_kwargs)
        if len(prefix) < 8:
            return (), "safetensors header is shorter than 8 bytes"
        header_len = int.from_bytes(prefix[:8], "little")
        needed = 8 + header_len
        if needed > 8_000_000:
            return (), f"safetensors header too large for metadata-only inspect: {needed} bytes"
        if len(prefix) < needed:
            prefix = _hf_fetch_prefix(repo_id, filename, end=needed - 1, **rev_kwargs)
        if len(prefix) < needed:
            return (), (
                f"safetensors header truncated: expected {needed} bytes, got {len(prefix)}"
            )
        header = json.loads(prefix[8:needed].decode("utf-8"))
        return tuple(sorted(key for key in header if key != "__metadata__")), None
    except Exception as exc:
        return (), str(exc)


_DEFAULT_HF_RESOLVE_REPO_SHA = _hf_resolve_repo_sha
_DEFAULT_HF_LIST_REPO_FILES = _hf_list_repo_files
_DEFAULT_HF_DOWNLOAD_JSON = _hf_download_json
_DEFAULT_HF_FETCH_PREFIX = _hf_fetch_prefix
_DEFAULT_REMOTE_SAFETENSORS_TENSOR_INFOS = _remote_safetensors_tensor_infos


def _safetensors_header_keys(path: Path) -> tuple[tuple[str, ...], str | None]:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) < 8:
                return (), "safetensors header is shorter than 8 bytes"
            header_len = int.from_bytes(prefix, "little")
            if header_len > _LOCAL_SAFETENSORS_HEADER_MAX_BYTES:
                return (), f"safetensors header too large for metadata-only inspect: {header_len + 8} bytes"
            header = json.loads(handle.read(header_len).decode("utf-8"))
        return tuple(sorted(key for key in header if key != "__metadata__")), None
    except Exception as exc:
        return (), str(exc)


def _safetensors_header_tensor_infos(
    path: Path,
) -> tuple[tuple[TensorInfo, ...], str | None]:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) < 8:
                return (), "safetensors header is shorter than 8 bytes"
            header_len = int.from_bytes(prefix, "little")
            if header_len > _LOCAL_SAFETENSORS_HEADER_MAX_BYTES:
                return (), (
                    "safetensors header too large for metadata-only inspect: "
                    f"{header_len + 8} bytes"
                )
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except Exception as exc:
        return (), str(exc)

    tensors: list[TensorInfo] = []
    for key, payload in sorted(header.items()):
        if key == "__metadata__":
            continue
        if not isinstance(payload, dict):
            return (), f"safetensors tensor metadata for {key!r} is not an object"
        shape = payload.get("shape")
        if not isinstance(shape, list):
            return (), f"safetensors tensor metadata for {key!r} has no shape"
        try:
            tensors.append(
                TensorInfo(
                    key=str(key),
                    dtype=str(payload.get("dtype") or ""),
                    shape=tuple(int(dim) for dim in shape),
                )
            )
        except Exception as exc:
            return (), f"safetensors tensor metadata for {key!r} is invalid: {exc}"
    return tuple(tensors), None


def _weight_keys_from_index_payload(payload: dict[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        return ()
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict):
        return ()
    return tuple(sorted(str(key) for key in weight_map))


def _local_weight_index_path(model_path: Path) -> Path | None:
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        candidate = model_path / index_name
        if candidate.is_file():
            return candidate
    return None


def _local_model_weight_files(model_path: Path) -> tuple[str, ...]:
    names: set[str] = set()
    for pattern in ("model*.safetensors", "consolidated*.safetensors"):
        for path in model_path.glob(pattern):
            if path.is_file() and not _is_mtp_sidecar_path(path.name):
                names.add(path.name)
    return tuple(sorted(names))


def _local_model_weight_keys(model_path: Path) -> tuple[tuple[str, ...], str | None]:
    index_path = _local_weight_index_path(model_path)
    if index_path is not None:
        try:
            return _weight_keys_from_index_payload(
                json.loads(index_path.read_text(encoding="utf-8"))
            ), None
        except Exception as exc:
            return (), str(exc)

    keys: set[str] = set()
    errors: list[str] = []
    for name in _local_model_weight_files(model_path):
        shard = model_path / name
        shard_keys, error = _safetensors_header_keys(shard)
        keys.update(shard_keys)
        if error:
            errors.append(f"{shard.name}: {error}")
    return tuple(sorted(keys)), "; ".join(errors) if errors else None


def _is_mtp_sidecar_path(name: str, *, mtp_file: str | None = None) -> bool:
    normalized = _strip_leading_relative_path(name)
    if mtp_file and normalized == _strip_leading_relative_path(mtp_file):
        return True
    if normalized in _MTP_SIDECAR_CANDIDATES:
        return True
    return Path(normalized).name in {"mtp.safetensors", "model-mtp.safetensors"}


def _hf_model_weight_keys(
    repo_id: str,
    files: set[str],
    *,
    revision: str | None = None,
) -> tuple[tuple[str, ...], str | None]:
    rev_kwargs = {"revision": revision} if revision is not None else {}
    normalized_files = {_strip_leading_relative_path(name) for name in files}
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        if index_name in normalized_files:
            index, _path, error = _hf_download_json(
                repo_id, index_name, **rev_kwargs
            )
            if index is not None:
                return _weight_keys_from_index_payload(index), None
            if error:
                return (), error

    keys: set[str] = set()
    errors: list[str] = []
    for filename in sorted(
        name
        for name in normalized_files
        if (Path(name).name.startswith("model") or Path(name).name.startswith("consolidated"))
        and name.endswith(".safetensors")
        and not _is_mtp_sidecar_path(name)
    ):
        shard_keys, error = _remote_safetensors_keys(repo_id, filename, **rev_kwargs)
        keys.update(shard_keys)
        if error:
            errors.append(f"{filename}: {error}")
    return tuple(sorted(keys)), "; ".join(errors) if errors else None


def _embedded_mtp_keys(weight_keys: tuple[str, ...]) -> tuple[str, ...]:
    standard = [normalize_mtp_key(key) for key in weight_keys if is_mtp_key(key)]
    if standard:
        return tuple(sorted(standard))
    return tuple(sorted(key for key in weight_keys if is_nemochonk_mtp_key(key)))


def _inspect_mtp_tensors_from_keys(
    mtp_file: str,
    *,
    config: dict[str, Any],
    exists: bool,
    keys: tuple[str, ...] = (),
) -> MTPInspection:
    normalized_keys = tuple(sorted(normalize_mtp_key(key) for key in keys))
    expected_keys, expected_count, sidecar_format = _mtp_expected_key_set(
        config,
        keys=normalized_keys,
    )
    key_set = set(normalized_keys)
    return MTPInspection(
        mtp_file=mtp_file,
        exists=exists,
        tensor_count=len(normalized_keys),
        sidecar_format=sidecar_format,
        expected_tensor_count=expected_count,
        metadata_only=True,
        missing_expected_keys=tuple(sorted(expected_keys - key_set)) if keys else (),
        extra_keys=tuple(sorted(key_set - expected_keys)) if keys else (),
    )


def _mtp_pattern_from_config(config: dict[str, Any]) -> str | None:
    tcfg = text_config(config)
    raw = (
        tcfg.get("mtp_hybrid_override_pattern")
        or config.get("mtp_hybrid_override_pattern")
        # Official NVIDIA Nemotron-H configs describe the MTP stack as a
        # block-type name list; it must outrank the backbone-wide fallback
        # keys or the backbone pattern shadows the MTP stack (issue #341).
        or tcfg.get("mtp_layers_block_type")
        or config.get("mtp_layers_block_type")
        or tcfg.get("hybrid_override_pattern")
        or config.get("hybrid_override_pattern")
        or tcfg.get("layers_block_type")
        or config.get("layers_block_type")
    )
    if raw is None:
        return None
    mapping = {"mamba": "M", "attention": "*", "moe": "E", "mlp": "-"}
    if isinstance(raw, str):
        if "," in raw:
            parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
            return "".join(mapping.get(part, part) for part in parts)
        return raw
    if isinstance(raw, list):
        return "".join(mapping.get(str(part).lower(), str(part)) for part in raw)
    return str(raw)


def _remote_laguna_artifacts_complete(repo_id: str, files: set[str]) -> bool:
    return bool(
        repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold()
        and LAGUNA_S_2_1_REQUIRED_FILES.issubset(files)
    )


def _local_laguna_artifacts_complete(model_path: Path) -> bool:
    try:
        source = json.loads(
            (model_path / ".mtplx-source.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if (
        not isinstance(source, dict)
        or source.get("repo_id") != LAGUNA_S_2_1_REPO_ID
        or source.get("revision") != LAGUNA_S_2_1_REVISION
    ):
        return False
    resolved_sha = source.get("resolved_sha")
    if resolved_sha is not None and (
        not isinstance(resolved_sha, str)
        or resolved_sha.strip().lower() != LAGUNA_S_2_1_REVISION.lower()
    ):
        return False
    if laguna_s_2_1_artifact_integrity_errors(model_path):
        return False
    try:
        index = json.loads(
            (model_path / "model.safetensors.index.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    return set(weight_map.values()) == set(LAGUNA_S_2_1_WEIGHT_SHARDS)


def _local_repo_files(model_path: Path) -> tuple[str, ...]:
    try:
        return tuple(sorted(p.name for p in model_path.iterdir() if p.is_file()))
    except OSError:
        return ()


def _inspect_hf_pair_half(
    repo_id: str,
    prefix: str,
    files: set[str],
    *,
    revision: str | None,
    preloaded_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[str, ...], tuple[str, ...]]:
    """Inspect one half (``target`` or ``assistant``) of a remote Gemma 4 pair repo."""

    clean_prefix = _strip_leading_relative_path(prefix).rstrip("/")
    config_file = f"{clean_prefix}/config.json"
    if preloaded_config is not None:
        half_config: dict[str, Any] | None = preloaded_config
    elif config_file in files:
        half_config, _cfg_path, _cfg_err = _call_with_optional_revision(
            _hf_download_json, repo_id, config_file, revision=revision
        )
    else:
        half_config = None
    config_exists = isinstance(half_config, dict) and bool(half_config)

    has_tokenizer = any(
        f"{clean_prefix}/{tok}" in files for tok in _PAIR_TOKENIZER_FILENAMES
    )

    index_file = f"{clean_prefix}/model.safetensors.index.json"
    has_index = index_file in files
    index_error: str | None = None
    missing_shards: tuple[str, ...] = ()
    weight_shards: tuple[str, ...] = ()
    weight_keys: tuple[str, ...] = ()

    if has_index:
        index_payload, _idx_path, idx_err = _call_with_optional_revision(
            _hf_download_json, repo_id, index_file, revision=revision
        )
        weight_map = (
            index_payload.get("weight_map")
            if isinstance(index_payload, dict)
            else None
        )
        if not isinstance(weight_map, dict) or not weight_map:
            index_error = idx_err or f"{index_file} has missing or empty weight_map"
        else:
            weight_keys = _weight_keys_from_index_payload(index_payload)
            referenced = sorted(
                {
                    _strip_leading_relative_path(f"{clean_prefix}/{shard_name}")
                    for shard_name in weight_map.values()
                    if isinstance(shard_name, str) and shard_name.strip()
                }
            )
            missing_shards = tuple(s for s in referenced if s not in files)
            weight_shards = tuple(
                s for s in referenced if s in files and s.endswith(".safetensors")
            )
    else:
        weight_shards = tuple(
            sorted(
                name
                for name in files
                if name.startswith(f"{clean_prefix}/")
                and name.endswith(".safetensors")
                and not _is_mtp_sidecar_path(name)
            )
        )
        # If any shard uses multi-shard naming (e.g. model-00001-of-00002.safetensors),
        # require model.safetensors.index.json AND verify every 00001..0000N shard exists.
        multi_shard_groups: set[tuple[str, str, int, int]] = set()
        malformed_shards: list[str] = []
        for shard_path in weight_shards:
            rel_parent = shard_path.rsplit("/", 1)[0]
            shard_name = shard_path.rsplit("/", 1)[-1]
            match = _MULTI_SHARD_SAFETENSORS_RE.match(shard_name)
            if match is None:
                continue
            idx_str = match.group("index")
            total_str = match.group("total")
            idx_val = int(idx_str)
            total_val = int(total_str)
            width = max(len(idx_str), len(total_str))
            if total_val < 1 or idx_val < 1 or idx_val > total_val:
                malformed_shards.append(shard_path)
            else:
                multi_shard_groups.add((rel_parent, match.group("stem"), width, total_val))
        if multi_shard_groups or malformed_shards:
            index_error = f"missing required {index_file} for multi-shard weights"
            expected_multi: set[str] = set()
            for rel_parent, stem, width, total_val in multi_shard_groups:
                for shard_idx in range(1, total_val + 1):
                    expected_multi.add(
                        f"{rel_parent}/{stem}-{shard_idx:0{width}d}-of-{total_val:0{width}d}.safetensors"
                    )
            missing_shards = tuple(sorted(s for s in expected_multi if s not in files))
            if malformed_shards and not missing_shards:
                index_error = (
                    f"{index_error}; invalid multi-shard numbering: {malformed_shards}"
                )

    issues: list[str] = []
    if not config_exists:
        issues.append(f"missing {config_file}")
    if not has_tokenizer:
        issues.append(f"missing tokenizer files under {clean_prefix}/")
    if index_error:
        issues.append(index_error)
    if missing_shards:
        issues.append(f"missing indexed shards: {list(missing_shards)}")
    if not weight_shards:
        issues.append(f"no .safetensors weight shards under {clean_prefix}/")

    half_info = {
        "prefix": clean_prefix,
        "config_exists": config_exists,
        "has_tokenizer": has_tokenizer,
        "has_index": has_index,
        "index_error": index_error,
        "weight_shards": list(weight_shards),
        "missing_index_shards": list(missing_shards),
        "issues": issues,
        "complete": not issues,
    }
    return half_info, half_config, weight_keys, missing_shards


def _inspect_hf_model(repo_id: str) -> ModelInspection:
    pinned_revision = (
        LAGUNA_S_2_1_REVISION
        if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold()
        else None
    )
    resolved_revision: str | None = pinned_revision
    should_resolve_sha = (
        _hf_resolve_repo_sha is not _DEFAULT_HF_RESOLVE_REPO_SHA
        or (
            _hf_list_repo_files is _DEFAULT_HF_LIST_REPO_FILES
            and _hf_download_json is _DEFAULT_HF_DOWNLOAD_JSON
        )
    )
    if should_resolve_sha:
        sha, sha_error = _call_with_optional_revision(
            _hf_resolve_repo_sha, repo_id, revision=pinned_revision
        )
        if sha and _is_commit_sha(sha):
            resolved_revision = sha.strip().lower()
        elif sha_error and _looks_like_repo_not_found_text(sha_error):
            raise HFRepositoryNotFoundError(
                f"HF repository {repo_id} not found: {sha_error}"
            )
    effective_revision = resolved_revision

    raw_files, files_error = _call_with_optional_revision(
        _hf_list_repo_files, repo_id, revision=effective_revision
    )
    files = {
        _strip_leading_relative_path(name)
        for name in raw_files
        if str(name).strip()
    }
    config, config_path, config_error = _call_with_optional_revision(
        _hf_download_json,
        repo_id,
        "config.json",
        revision=effective_revision,
    )
    is_pair_bundle = False
    pair_target_prefix = "target"
    pair_assistant_prefix = "assistant"
    gemma4_pair: dict[str, Any] | None = None
    pair_missing_shards: tuple[str, ...] = ()
    pair_target_weight_keys: tuple[str, ...] = ()
    if config is None and "mtplx_pair.json" in files:
        # Assistant-pair bundles (Gemma 4) have no root config.json by
        # design: weights and configs live under target/ and assistant/
        # with mtplx_pair.json at the bundle root. Inspect BOTH halves
        # thoroughly so incomplete bundles never pass preflight.
        pair_manifest, _pair_path, _pair_error = _call_with_optional_revision(
            _hf_download_json,
            repo_id,
            "mtplx_pair.json",
            revision=effective_revision,
        )
        layout = (
            pair_manifest.get("layout")
            if isinstance(pair_manifest, dict) and isinstance(pair_manifest.get("layout"), dict)
            else {}
        )
        pair_target_prefix = _strip_leading_relative_path(
            str(layout.get("target") or "target")
        ).rstrip("/") or "target"
        pair_assistant_prefix = _strip_leading_relative_path(
            str(layout.get("assistant") or "assistant")
        ).rstrip("/") or "assistant"
        target_config, target_path, _target_error = _call_with_optional_revision(
            _hf_download_json,
            repo_id,
            f"{pair_target_prefix}/config.json",
            revision=effective_revision,
        )
        if pair_manifest is not None and target_config is not None:
            config = dict(target_config)
            config["assistant_pair_bundle"] = pair_manifest
            config["mtplx_pair.json"] = True
            config_error = None
            is_pair_bundle = True
            target_half, _t_cfg, pair_target_weight_keys, target_missing = _inspect_hf_pair_half(
                repo_id,
                pair_target_prefix,
                files,
                revision=effective_revision,
                preloaded_config=target_config,
            )
            assistant_half, _a_cfg, _a_keys, assistant_missing = _inspect_hf_pair_half(
                repo_id,
                pair_assistant_prefix,
                files,
                revision=effective_revision,
            )
            pair_missing_shards = tuple(sorted(set(target_missing).union(assistant_missing)))
            gemma4_pair = {
                "manifest": pair_manifest,
                "target_prefix": pair_target_prefix,
                "assistant_prefix": pair_assistant_prefix,
                "target": target_half,
                "assistant": assistant_half,
                "complete": bool(target_half["complete"] and assistant_half["complete"]),
            }
    if config is None and "params.json" in files:
        params_cfg, params_path, params_err = _call_with_optional_revision(
            _hf_download_json,
            repo_id,
            "params.json",
            revision=effective_revision,
        )
        if isinstance(params_cfg, dict):
            config = params_cfg
            config_path = params_path
            config_error = None
        elif params_err and not config_error:
            config_error = params_err
    if config is None:
        if files:
            raise HFMissingArtifactFileError(
                f"Could not inspect HF model {repo_id}: missing config.json in "
                f"existing repository ({config_error or 'file not found'})"
            )
        if _looks_like_repo_not_found_text(files_error) or _looks_like_repo_not_found_text(
            config_error
        ):
            raise HFRepositoryNotFoundError(
                f"HF repository {repo_id} not found: {files_error or config_error}"
            )
        if _looks_like_missing_hf_file(config_error) and not files_error:
            raise HFMissingArtifactFileError(
                f"Could not inspect HF model {repo_id}: "
                f"config.json unavailable: {config_error}"
            )
        raise RuntimeError(
            f"Could not inspect HF model {repo_id}: "
            f"config.json unavailable: {config_error or files_error}"
        )
    runtime_contract_data, runtime_contract_path, runtime_contract_error = (
        _call_with_optional_revision(
            _hf_download_json,
            repo_id,
            "mtplx_runtime.json",
            revision=effective_revision,
        )
    )
    if runtime_contract_data is None and _looks_like_missing_hf_file(runtime_contract_error):
        runtime_contract_error = None
        runtime_contract_path = None
    elif runtime_contract_data is None and runtime_contract_error:
        runtime_contract_path = None
    tcfg = text_config(config)
    archs = config.get("architectures") or tcfg.get("architectures") or []
    architecture = archs[0] if archs else None
    quant = config.get("quantization_config") or config.get("quantization") or {}
    if not quant:
        quant = tcfg.get("quantization_config") or tcfg.get("quantization") or {}
    mtp_file = _expected_mtp_file_from_listing(config, files)
    mtp_exists = mtp_file in files if files else False
    repo_files = tuple(sorted(files))
    model_files = tuple(
        sorted(
            name
            for name in files
            if (Path(name).name.startswith("model") or Path(name).name.startswith("consolidated"))
            and name.endswith(".safetensors")
            and not _is_mtp_sidecar_path(name, mtp_file=mtp_file)
        )
    )
    vision_declared = _vision_declared_in_config(config)
    vision_inline_processor = _has_nemochonk_inline_vision_settings(config)
    weight_keys: tuple[str, ...] = pair_target_weight_keys if is_pair_bundle else ()
    missing_index_shards: tuple[str, ...] = pair_missing_shards if is_pair_bundle else ()
    weight_map: dict[str, Any] = {}
    shard_prefix = f"{pair_target_prefix}/" if is_pair_bundle else ""
    config_declares_mtp = bool(
        tcfg.get("mtp_num_hidden_layers")
        or tcfg.get("num_nextn_predict_layers")
        or tcfg.get("num_mtp_modules")
        or config.get("num_nextn_predict_layers")
        or config.get("num_mtp_modules")
        or _nested_mtp_layers(config)
        or "mtp" in str(architecture or "").lower()
        or "nextn" in str(architecture or "").lower()
    )
    # Always inspect trunk weight keys & index shards (even when mtp.safetensors
    # exists) so Law 1 vision checks, MoE layout blockers, and missing-shard
    # checks never go blind on remote packs.
    if is_pair_bundle:
        index_filename = f"{pair_target_prefix}/model.safetensors.index.json"
    elif "model.safetensors.index.json" in files:
        index_filename = "model.safetensors.index.json"
    elif "consolidated.safetensors.index.json" in files:
        index_filename = "consolidated.safetensors.index.json"
    else:
        index_filename = "model.safetensors.index.json"
    if index_filename in files:
        index_payload, _idx_path, _idx_err = _call_with_optional_revision(
            _hf_download_json,
            repo_id,
            index_filename,
            revision=effective_revision,
        )
        if isinstance(index_payload, dict) and isinstance(index_payload.get("weight_map"), dict):
            weight_map = index_payload["weight_map"]
            weight_keys = _weight_keys_from_index_payload(index_payload)
            referenced_shards = {
                _strip_leading_relative_path(f"{shard_prefix}{shard_name}")
                for shard_name in weight_map.values()
                if isinstance(shard_name, str) and shard_name.strip()
            }
            target_missing = {shard for shard in referenced_shards if shard not in files}
            missing_index_shards = tuple(
                sorted(set(missing_index_shards).union(target_missing))
            )
    if not weight_keys and (
        vision_declared
        or (not mtp_exists and config_declares_mtp)
        or (bool(model_files) and not is_pair_bundle)
    ):
        weight_key_files = (
            {name for name in files if name.startswith(shard_prefix)}
            if is_pair_bundle
            else files
        )
        weight_keys, _weight_keys_error = _call_with_optional_revision(
            _hf_model_weight_keys, repo_id, weight_key_files, revision=effective_revision
        )

    # Real safetensors shard-header verification for vision tower tensors
    # (Law 1): fetch actual shard headers at the single pinned commit SHA so
    # an index cannot spoof or hide stripped/wrong-dtype vision weights.
    index_vision_keys = {
        key for key in weight_keys if key.startswith(_VISION_TENSOR_PREFIXES)
    }
    vision_shards: tuple[str, ...] = ()
    if weight_map:
        vision_shards = tuple(
            sorted(
                {
                    _strip_leading_relative_path(f"{shard_prefix}{shard_name}")
                    for key, shard_name in weight_map.items()
                    if str(key).startswith(_VISION_TENSOR_PREFIXES)
                    and isinstance(shard_name, str)
                    and shard_name.strip()
                }
            )
        )
    elif vision_declared:
        vision_shards = tuple(
            name
            for name in model_files
            if name.endswith(".safetensors")
            and not _is_mtp_sidecar_path(name, mtp_file=mtp_file)
            and (not is_pair_bundle or name.startswith(shard_prefix))
        )

    should_fetch_vision_headers = (
        _remote_safetensors_tensor_infos is not _DEFAULT_REMOTE_SAFETENSORS_TENSOR_INFOS
        or _hf_fetch_prefix is not _DEFAULT_HF_FETCH_PREFIX
        or _hf_list_repo_files is _DEFAULT_HF_LIST_REPO_FILES
    )
    vision_expected_tensors: int | None = None
    vision_missing_keys: tuple[str, ...] = ()
    vision_dtypes: tuple[str, ...] = ()
    vision_header_verified = False
    vision_header_error: str | None = None
    vision_header_tensors: int | None = None

    if vision_declared or index_vision_keys:
        if vision_shards and should_fetch_vision_headers:
            header_vision_infos: list[TensorInfo] = []
            header_keys_by_shard: dict[str, set[str]] = {}
            header_errors: list[str] = []
            for shard in vision_shards:
                if shard not in files:
                    header_errors.append(f"missing vision shard {shard}")
                    continue
                shard_infos, shard_err = _call_with_optional_revision(
                    _remote_safetensors_tensor_infos,
                    repo_id,
                    shard,
                    revision=effective_revision,
                )
                if shard_err:
                    header_errors.append(f"{shard}: {shard_err}")
                shard_vkeys: set[str] = set()
                for info in shard_infos:
                    if info.key.startswith(_VISION_TENSOR_PREFIXES):
                        header_vision_infos.append(info)
                        shard_vkeys.add(info.key)
                header_keys_by_shard[shard] = shard_vkeys
            if header_errors:
                vision_header_error = "; ".join(header_errors)
            else:
                vision_header_verified = True
            header_vision_keys = {info.key for info in header_vision_infos}
            if weight_map:
                matched_index_and_header_keys = {
                    key
                    for key in (index_vision_keys & header_vision_keys)
                    if isinstance(weight_map.get(key), str)
                    and key
                    in header_keys_by_shard.get(
                        _strip_leading_relative_path(f"{shard_prefix}{weight_map[key]}"),
                        set(),
                    )
                }
                effective_vision_keys = matched_index_and_header_keys
            else:
                effective_vision_keys = header_vision_keys
            vision_header_tensors = len(effective_vision_keys)
            vision_dtypes = tuple(
                sorted({info.dtype.upper() for info in header_vision_infos if info.dtype})
            )
            expected_keys, min_count = _expected_vision_tower_keys(
                config, header_vision_keys or index_vision_keys
            )
            vision_expected_tensors = min_count
            if expected_keys:
                missing_keys = set(expected_keys - effective_vision_keys)
                if weight_map:
                    missing_keys |= expected_keys - index_vision_keys
                missing_keys |= expected_keys - header_vision_keys
                vision_missing_keys = tuple(sorted(missing_keys))
        else:
            expected_keys, min_count = _expected_vision_tower_keys(
                config, index_vision_keys
            )
            vision_expected_tensors = min_count
            if expected_keys:
                vision_missing_keys = tuple(sorted(expected_keys - index_vision_keys))

    mtp_keys: tuple[str, ...] = ()
    mtp_error = None
    if mtp_exists and mtp_file.endswith(".safetensors"):
        mtp_keys, mtp_error = _call_with_optional_revision(
            _remote_safetensors_keys, repo_id, mtp_file, revision=effective_revision
        )
    combined_weight_keys = tuple(sorted(set(weight_keys).union(mtp_keys)))
    if mtp_exists:
        mtp = _inspect_mtp_tensors_from_keys(
            mtp_file,
            config=config,
            exists=True,
            keys=mtp_keys,
        )
    else:
        embedded = _embedded_mtp_keys(weight_keys)
        mtp = _inspect_mtp_tensors_from_keys(
            "model.safetensors.index.json::embedded",
            config=config,
            exists=bool(embedded),
            keys=embedded,
        )
    if mtp_error:
        mtp = MTPInspection(
            mtp_file=mtp_file,
            exists=mtp_exists,
            tensor_count=0,
            sidecar_format=mtp.sidecar_format,
            expected_tensor_count=mtp.expected_tensor_count,
            metadata_only=False,
            extra_keys=(mtp_error,),
            error=mtp_error,
        )
    sidecars = {
        name: (
            f"{pair_target_prefix}/{name}" in files
            if is_pair_bundle
            else name in files
        )
        for name in MULTIMODAL_SIDECARS
    }
    if is_pair_bundle:
        sidecars["mtplx_pair.json"] = True
    auto_map = config.get("auto_map")
    requires_remote_code = bool(isinstance(auto_map, dict) and auto_map)
    moe_cfg = tcfg.get("moe") if isinstance(tcfg.get("moe"), dict) else {}
    inspection = ModelInspection(
        model_dir=repo_id,
        source="hf",
        resolved_revision=effective_revision,
        config_exists=True,
        architecture=architecture,
        model_type=tcfg.get("model_type") or config.get("model_type"),
        mtp_num_hidden_layers=int(
            tcfg.get("mtp_num_hidden_layers")
            or tcfg.get("num_nextn_predict_layers")
            or tcfg.get("num_mtp_modules")
            or config.get("num_nextn_predict_layers")
            or config.get("num_mtp_modules")
            or _nested_mtp_layers(config)
            or (_num_mtp_layers(config) if config.get("model_type") == "inkling2_loop" else 0)
        ),
        hidden_size=tcfg.get("hidden_size") or tcfg.get("dim"),
        num_hidden_layers=tcfg.get("num_hidden_layers") or tcfg.get("n_layers"),
        vocab_size=tcfg.get("vocab_size"),
        num_experts=tcfg.get("num_experts") or moe_cfg.get("num_experts"),
        num_experts_per_tok=tcfg.get("num_experts_per_tok") or moe_cfg.get("num_experts_per_tok"),
        laguna_s_2_1_mlx_4bit_match=is_laguna_s_2_1_mlx_4bit_config(config),
        laguna_s_2_1_artifacts_complete=_remote_laguna_artifacts_complete(
            repo_id,
            files,
        ),
        mtp_pattern=_mtp_pattern_from_config(config),
        quantization=quant,
        sidecars=sidecars,
        gemma4_pair=gemma4_pair,
        vision_declared=vision_declared,
        vision_expected_tensors=vision_expected_tensors,
        vision_missing_keys=vision_missing_keys,
        vision_dtypes=vision_dtypes,
        vision_header_verified=vision_header_verified,
        vision_header_error=vision_header_error,
        vision_header_tensors=vision_header_tensors,
        vision_inline_processor=vision_inline_processor,
        missing_index_shards=missing_index_shards,
        requires_remote_code=requires_remote_code,
        model_files=model_files,
        repo_files=repo_files,
        weight_keys=combined_weight_keys,
        mtp=mtp,
        runtime_contract_data=runtime_contract_data,
        runtime_contract_error=runtime_contract_error,
        runtime_contract_path=(
            runtime_contract_path if runtime_contract_data is not None else None
        ),
        **_signature_fields(config),
    )
    from mtplx.backends.registry import compatibility_for_inspection

    compatibility = compatibility_for_inspection(inspection).to_dict()
    return replace(inspection, compatibility=compatibility)


def _signature_fields(config: dict[str, Any]) -> dict[str, Any]:
    """What the config's own keys say it is, for ``ModelInspection``."""

    from mtplx.backends import signature

    found = signature.read(config)
    if found is None:
        return {}
    return {
        "family_signature": found.family if found.servable else None,
        "signature_unread": () if found.servable else found.unread,
    }


@dataclass(frozen=True)
class _LocalVisionArtifacts:
    sidecars: dict[str, bool]
    vision_declared: bool = False
    vision_expected_tensors: int | None = None
    vision_missing_keys: tuple[str, ...] = ()
    vision_dtypes: tuple[str, ...] = ()
    vision_header_verified: bool = False
    vision_header_error: str | None = None
    vision_header_tensors: int | None = None
    vision_inline_processor: bool = False
    missing_index_shards: tuple[str, ...] = ()


def _inspect_local_vision_artifacts(
    model_path: Path,
    config: dict[str, Any],
    weight_keys: tuple[str, ...],
    *,
    config_exists: bool = True,
) -> _LocalVisionArtifacts:
    """Inspect a local physical checkpoint's vision config, sidecars, index, and shard headers."""
    from mtplx.vision_graft import (
        VisionGraftError,
        is_nemochonk_vision_config,
        validate_nemochonk_vision_artifact,
    )

    sidecars = {name: (model_path / name).is_file() for name in MULTIMODAL_SIDECARS}
    vision_declared = _vision_declared_in_config(config)
    vision_inline_processor = _has_nemochonk_inline_vision_settings(config)
    local_vision_expected: int | None = None
    local_vision_missing: tuple[str, ...] = ()
    local_vision_dtypes: tuple[str, ...] = ()
    local_vision_header_verified = False
    local_vision_header_error: str | None = None
    local_vision_header_tensors: int | None = None
    missing_index_shards: tuple[str, ...] = ()
    local_index_vision_keys = {
        key for key in weight_keys if key.startswith(_VISION_TENSOR_PREFIXES)
    }

    local_wmap: dict[str, Any] | None = None
    index_path = _local_weight_index_path(model_path)
    if config_exists and index_path is not None:
        try:
            parsed_index = json.loads(index_path.read_text(encoding="utf-8"))
            parsed_wmap = parsed_index.get("weight_map") if isinstance(parsed_index, dict) else None
        except Exception:
            parsed_wmap = None
        if isinstance(parsed_wmap, dict):
            local_wmap = parsed_wmap

    has_local_weight_shards = any(
        p.is_file() and not _is_mtp_sidecar_path(p.name)
        for p in model_path.glob("*.safetensors")
    )
    if local_wmap is not None:
        all_indexed_shards = sorted(
            {
                rel
                for shard in local_wmap.values()
                if isinstance(shard, str)
                and shard.strip()
                and (rel := _strip_leading_relative_path(shard))
                and ".." not in Path(rel).parts
            }
        )
        if not has_local_weight_shards:
            has_local_weight_shards = any(
                (model_path / shard_rel).is_file() for shard_rel in all_indexed_shards
            )
        if has_local_weight_shards:
            missing_index_shards = tuple(
                shard_rel
                for shard_rel in all_indexed_shards
                if not (model_path / shard_rel).is_file()
            )

    if config_exists and (vision_declared or local_index_vision_keys):
        local_vision_shards: list[tuple[str, Path]] = []
        unsafe_vision_shards: list[str] = []
        if local_wmap is not None:
            shard_names_set: set[str] = set()
            for key, shard in local_wmap.items():
                if not str(key).startswith(_VISION_TENSOR_PREFIXES):
                    continue
                if not isinstance(shard, str) or not shard.strip():
                    continue
                rel = _strip_leading_relative_path(shard)
                if not rel or ".." in Path(rel).parts:
                    unsafe_vision_shards.append(str(shard))
                else:
                    shard_names_set.add(rel)
            local_vision_shards = [
                (name, model_path / name) for name in sorted(shard_names_set)
            ]
        elif index_path is None:
            local_vision_shards = [
                (name, model_path / name)
                for name in _local_model_weight_files(model_path)
            ]

        existing_shards = [(name, p) for name, p in local_vision_shards if p.is_file()]
        missing_vision_shards = [name for name, p in local_vision_shards if not p.is_file()]
        should_verify_headers = bool(
            unsafe_vision_shards
            or (
                local_vision_shards
                and (
                    len(existing_shards) == len(local_vision_shards)
                    or has_local_weight_shards
                )
            )
        )
        if should_verify_headers:
            header_infos: list[TensorInfo] = []
            local_keys_by_shard: dict[str, set[str]] = {}
            header_errs: list[str] = [
                f"unsafe vision shard path {raw}" for raw in sorted(set(unsafe_vision_shards))
            ]
            header_errs.extend(
                f"missing vision shard {name}" for name in missing_vision_shards
            )
            for shard_rel, shard_path in existing_shards:
                infos, err = _safetensors_header_tensor_infos(shard_path)
                if err:
                    header_errs.append(f"{shard_rel}: {err}")
                shard_vkeys: set[str] = set()
                for info in infos:
                    if info.key.startswith(_VISION_TENSOR_PREFIXES):
                        header_infos.append(info)
                        shard_vkeys.add(info.key)
                local_keys_by_shard[shard_rel] = shard_vkeys
            if header_errs:
                local_vision_header_error = "; ".join(header_errs)
            else:
                local_vision_header_verified = True
            header_keys = {info.key for info in header_infos}
            if local_wmap is not None:
                effective_local_vkeys = {
                    key
                    for key in (local_index_vision_keys & header_keys)
                    if isinstance(local_wmap.get(key), str)
                    and key
                    in local_keys_by_shard.get(
                        _strip_leading_relative_path(str(local_wmap[key])), set()
                    )
                }
            else:
                effective_local_vkeys = header_keys
            local_vision_header_tensors = len(effective_local_vkeys)
            local_vision_dtypes = tuple(
                sorted({info.dtype.upper() for info in header_infos if info.dtype})
            )
            expected_keys, min_count = _expected_vision_tower_keys(
                config, header_keys or local_index_vision_keys
            )
            local_vision_expected = min_count
            if expected_keys:
                missing_local = set(expected_keys - effective_local_vkeys)
                if local_wmap is not None:
                    missing_local |= expected_keys - local_index_vision_keys
                missing_local |= expected_keys - header_keys
                local_vision_missing = tuple(sorted(missing_local))
            if (
                is_nemochonk_vision_config(config)
                and local_vision_header_error is None
                and not local_vision_missing
            ):
                try:
                    nemo_report = validate_nemochonk_vision_artifact(model_path)
                except VisionGraftError as exc:
                    local_vision_header_error = str(exc)
                    local_vision_header_verified = False
                else:
                    local_vision_header_verified = True
                    local_vision_header_tensors = int(nemo_report["total_tensors"])
                    local_vision_expected = int(nemo_report["total_tensors"])
                    local_vision_dtypes = tuple(
                        sorted(str(dt).upper() for dt in nemo_report.get("dtypes", {}))
                    )
        else:
            expected_keys, min_count = _expected_vision_tower_keys(
                config, local_index_vision_keys
            )
            local_vision_expected = min_count
            if expected_keys:
                local_vision_missing = tuple(sorted(expected_keys - local_index_vision_keys))

    return _LocalVisionArtifacts(
        sidecars=sidecars,
        vision_declared=vision_declared,
        vision_expected_tensors=local_vision_expected,
        vision_missing_keys=local_vision_missing,
        vision_dtypes=local_vision_dtypes,
        vision_header_verified=local_vision_header_verified,
        vision_header_error=local_vision_header_error,
        vision_header_tensors=local_vision_header_tensors,
        vision_inline_processor=vision_inline_processor,
        missing_index_shards=missing_index_shards,
    )


def inspect_model(model_dir: Path | str) -> ModelInspection:
    repo_id = _hf_repo_id_from_ref(model_dir)
    if repo_id is not None:
        return _inspect_hf_model(repo_id)
    model_path = Path(model_dir)
    try:
        from .gemma4_pair import gemma4_pair_inspection, resolve_gemma4_pair_paths
    except Exception:
        pair = None
    else:
        pair = resolve_gemma4_pair_paths(model_path)
    if pair is not None:
        payload = gemma4_pair_inspection(
            model_ref=str(model_path),
            bundle_root=pair["bundle_root"],
            target_model=pair["target_model"],
            assistant_model=pair["assistant_model"],
            metadata=pair["metadata"],
        )
        target_path = Path(pair["target_model"])
        target_config = load_config(target_path)
        tcfg = text_config(target_config)
        archs = target_config.get("architectures") or tcfg.get("architectures") or []
        target_quant = (
            target_config.get("quantization_config")
            or target_config.get("quantization")
            or tcfg.get("quantization_config")
            or tcfg.get("quantization")
            or {}
        )
        target_weight_keys, _weight_keys_error = _local_model_weight_keys(target_path)
        target_vision = _inspect_local_vision_artifacts(
            target_path,
            target_config,
            target_weight_keys,
            config_exists=True,
        )
        return ModelInspection(
            model_dir=str(model_path),
            source="local",
            config_exists=True,
            architecture=str(payload.get("architecture") or (archs[0] if archs else "Gemma4AssistantPair")),
            model_type=str(payload.get("model_type") or "gemma4_pair"),
            mtp_num_hidden_layers=1,
            hidden_size=tcfg.get("hidden_size"),
            num_hidden_layers=tcfg.get("num_hidden_layers"),
            vocab_size=tcfg.get("vocab_size"),
            num_experts=tcfg.get("num_experts"),
            num_experts_per_tok=tcfg.get("num_experts_per_tok"),
            laguna_s_2_1_mlx_4bit_match=is_laguna_s_2_1_mlx_4bit_config(
                target_config
            ),
            laguna_s_2_1_artifacts_complete=_local_laguna_artifacts_complete(
                target_path
            ),
            mtp_pattern="assistant-pair",
            quantization=target_quant,
            sidecars=target_vision.sidecars,
            vision_declared=target_vision.vision_declared,
            vision_expected_tensors=target_vision.vision_expected_tensors,
            vision_missing_keys=target_vision.vision_missing_keys,
            vision_dtypes=target_vision.vision_dtypes,
            vision_header_verified=target_vision.vision_header_verified,
            vision_header_error=target_vision.vision_header_error,
            vision_header_tensors=target_vision.vision_header_tensors,
            missing_index_shards=target_vision.missing_index_shards,
            model_files=tuple(sorted(p.name for p in target_path.glob("model*.safetensors"))),
            repo_files=_local_repo_files(model_path),
            weight_keys=target_weight_keys,
            runtime_model=payload.get("runtime_model"),
            assistant_model=payload.get("assistant_model"),
            recommended_sampler=payload.get("recommended_sampler")
            if isinstance(payload.get("recommended_sampler"), dict)
            else None,
            backend_status=payload.get("backend_status"),
            backend_artifact=payload.get("backend_artifact")
            if isinstance(payload.get("backend_artifact"), dict)
            else None,
            gemma4_pair=payload.get("gemma4_pair")
            if isinstance(payload.get("gemma4_pair"), dict)
            else None,
            compatibility=payload.get("compatibility")
            if isinstance(payload.get("compatibility"), dict)
            else {},
        )
    config_path = model_path / "config.json"
    params_path = model_path / "params.json"
    active_config_path = (
        config_path
        if config_path.is_file()
        else (params_path if params_path.is_file() else None)
    )
    config_exists = active_config_path is not None
    config: dict[str, Any] = (
        json.loads(active_config_path.read_text(encoding="utf-8"))
        if active_config_path is not None
        else {}
    )
    if config.get("model_type") == "inkling2_loop":
        from .models.inkling.hadamard import validate

        validate(model_path, config)
    tcfg = text_config(config)
    moe_cfg = tcfg.get("moe") if isinstance(tcfg.get("moe"), dict) else {}
    archs = config.get("architectures") or tcfg.get("architectures") or []
    architecture = archs[0] if archs else None
    quant = config.get("quantization_config") or config.get("quantization") or {}
    if not quant:
        quant = tcfg.get("quantization_config") or tcfg.get("quantization") or {}

    weight_keys, _weight_keys_error = (
        _local_model_weight_keys(model_path) if config_exists else ((), None)
    )
    local_index = _local_weight_index_path(model_path)
    embedded_mtp_source = (
        f"{local_index.name}::embedded"
        if local_index is not None
        else "model.safetensors.index.json::embedded"
    )
    if config_exists:
        sidecar_mtp = inspect_mtp_tensors(model_path, config)
        if sidecar_mtp.exists:
            mtp = sidecar_mtp
            weight_keys = tuple(
                sorted(set(weight_keys).union(tensor.key for tensor in sidecar_mtp.tensors))
            )
        else:
            embedded = _embedded_mtp_keys(weight_keys)
            mtp = _inspect_mtp_tensors_from_keys(
                embedded_mtp_source,
                config=config,
                exists=bool(embedded),
                keys=embedded,
            )
    else:
        mtp = None
    local_vision = _inspect_local_vision_artifacts(
        model_path,
        config,
        weight_keys,
        config_exists=config_exists,
    )

    inspection = ModelInspection(
        model_dir=str(model_path),
        source="local",
        config_exists=config_exists,
        architecture=architecture,
        model_type=tcfg.get("model_type") or config.get("model_type"),
        mtp_num_hidden_layers=int(
            tcfg.get("mtp_num_hidden_layers")
            or tcfg.get("num_nextn_predict_layers")
            or tcfg.get("num_mtp_modules")
            or config.get("num_nextn_predict_layers")
            or config.get("num_mtp_modules")
            or _nested_mtp_layers(config)
            or (_num_mtp_layers(config) if config.get("model_type") == "inkling2_loop" else 0)
        ),
        hidden_size=tcfg.get("hidden_size") or tcfg.get("dim"),
        num_hidden_layers=tcfg.get("num_hidden_layers") or tcfg.get("n_layers"),
        vocab_size=tcfg.get("vocab_size"),
        num_experts=tcfg.get("num_experts") or moe_cfg.get("num_experts"),
        num_experts_per_tok=tcfg.get("num_experts_per_tok") or moe_cfg.get("num_experts_per_tok"),
        laguna_s_2_1_mlx_4bit_match=is_laguna_s_2_1_mlx_4bit_config(config),
        laguna_s_2_1_artifacts_complete=_local_laguna_artifacts_complete(
            model_path
        ),
        mtp_pattern=_mtp_pattern_from_config(config),
        quantization=quant,
        sidecars=local_vision.sidecars,
        vision_declared=local_vision.vision_declared,
        vision_expected_tensors=local_vision.vision_expected_tensors,
        vision_missing_keys=local_vision.vision_missing_keys,
        vision_dtypes=local_vision.vision_dtypes,
        vision_header_verified=local_vision.vision_header_verified,
        vision_header_error=local_vision.vision_header_error,
        vision_header_tensors=local_vision.vision_header_tensors,
        vision_inline_processor=local_vision.vision_inline_processor,
        missing_index_shards=local_vision.missing_index_shards,
        model_files=_local_model_weight_files(model_path),
        repo_files=_local_repo_files(model_path),
        weight_keys=weight_keys,
        mtp=mtp,
        **_signature_fields(config),
    )
    from mtplx.backends.registry import compatibility_for_inspection

    compatibility = compatibility_for_inspection(inspection).to_dict()
    return replace(inspection, compatibility=compatibility)


def require_primary_mtp_artifact(model_dir: Path | str) -> ModelInspection:
    inspection = inspect_model(model_dir)
    if not inspection.passes_primary_gate:
        raise RuntimeError(inspection.to_json())
    return inspection
