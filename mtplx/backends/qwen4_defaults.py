"""Explicit per-model_type defaults and validation for the Qwen4 family.

Each released and preview Qwen4 variant carries its own schema defaults:

* ``qwen4_exp`` / ``qwen4_exp_text`` — preview trunk (Flash-Next: 2560 wide,
  48 layers, 24 attention heads, 48 GDN value heads, 512 experts of width 640,
  4x128 QSA indexer, sigmoid GDN output gate).
* ``qwen4`` / ``qwen4_text`` — dense trunk (2048 wide, 40 layers, 16 attention
  heads, 32 GDN value heads, dense SwiGLU MLP of width 12288, zero experts,
  no PLE, 16x256 QSA indexer, output_gate_type defaulting to ``hidden_act``).
* ``qwen4_moe`` / ``qwen4_moe_text`` — MoE trunk (2048 wide, 40 layers,
  16 attention heads, 32 GDN value heads, 512 experts of width 512, top-10,
  4x256 QSA indexer, output_gate_type defaulting to ``hidden_act``).

Pure Python data and validation: importing this module never imports MLX or any
model module, so ``signature``, ``geometry``, ``memory_plan``, ``vision``, and
packaging tools can all share one source of truth.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _head_vocab_layout(base: int, heads: int, ple_index: int):
    sizes, offsets, total = [], [], 0
    prime = base - 1
    # global head index runs across PLE layers; sizes are consecutive primes
    for h in range(ple_index * heads + heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        if h >= ple_index * heads:
            sizes.append(prime)
            offsets.append(total)
            total += prime
    return sizes, offsets, total


QWEN4_EXP_VARIANT = "qwen4_exp"
QWEN4_DENSE_VARIANT = "qwen4"
QWEN4_MOE_VARIANT = "qwen4_moe"

QWEN4_EXP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text"})
QWEN4_DENSE_MODEL_TYPES = frozenset({"qwen4", "qwen4_text"})
QWEN4_MOE_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
QWEN4_RELEASED_MODEL_TYPES = QWEN4_DENSE_MODEL_TYPES | QWEN4_MOE_MODEL_TYPES
QWEN4_ALL_MODEL_TYPES = QWEN4_EXP_MODEL_TYPES | QWEN4_RELEASED_MODEL_TYPES

QWEN4_VISION_MODEL_TYPES = frozenset(
    {"qwen4_vision", "qwen4_moe_vision", "qwen4_exp_vision"}
)

QWEN4_EXP_ARCHITECTURES: tuple[str, ...] = (
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpTextForCausalLM",
    "Qwen4ExpModel",
    "Qwen4ExpTextModel",
)
QWEN4_DENSE_ARCHITECTURES: tuple[str, ...] = (
    "Qwen4ForConditionalGeneration",
    "Qwen4ForCausalLM",
    "Qwen4TextForCausalLM",
    "Qwen4Model",
    "Qwen4TextModel",
)
QWEN4_MOE_ARCHITECTURES: tuple[str, ...] = (
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeTextForCausalLM",
    "Qwen4MoeModel",
    "Qwen4MoeTextModel",
)

QWEN4_QSA_FIELDS: tuple[str, ...] = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)

QWEN4_ATTENTION_LAYER_TYPES = frozenset({"full_attention", "indexed_attention"})
QWEN4_VALID_LAYER_TYPES = frozenset({"linear_attention", "full_attention", "indexed_attention"})
QWEN4_VALID_OUTPUT_GATE_TYPES = frozenset({"sigmoid", "silu", "swish"})

#: Preview Qwen4 (Flash-Next) text defaults.
QWEN4_EXP_TEXT_DEFAULTS: dict[str, Any] = {
    "model_type": "qwen4_exp_text",
    "vocab_size": 248_320,
    "hidden_size": 2560,
    "num_hidden_layers": 48,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hidden_act": "silu",
    "max_position_embeddings": 262_144,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "output_gate_type": "sigmoid",
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "norm_topk_prob": True,
    "output_router_logits": False,
    "router_aux_loss_coef": 0.001,
    "decoder_sparse_step": 1,
    "hc_count": 4,
    "hc_lowrank": 320,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [],
    "ple_embed_dim": None,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20_000_000,
    "make_ngram_vocab_size_divisible_by": 128,
    "seed": 1234,
    "split_ngram_parts": 512,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000.0,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": False,
}

#: Released Qwen4 Dense (``qwen4`` / ``qwen4_text``) text defaults.
#: Explicitly sets ``num_experts=0`` and omits PLE so dense configs can never
#: inherit Flash-Next's 512 experts or 4x128 indexer.
QWEN4_DENSE_TEXT_DEFAULTS: dict[str, Any] = {
    "model_type": "qwen4_text",
    "vocab_size": 248_320,
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hidden_act": "silu",
    "intermediate_size": 12_288,
    "max_position_embeddings": 32_768,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "output_gate_type": None,  # resolves to hidden_act ("silu")
    "num_experts": 0,
    "num_experts_per_tok": 0,
    "moe_intermediate_size": 0,
    "shared_expert_intermediate_size": 0,
    "norm_topk_prob": False,
    "hc_count": 4,
    "hc_lowrank": 320,
    "indexer_n_heads": 16,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 256,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [],
    "ple_embed_dim": None,
    "partial_rotary_factor": 1.0,
    "rope_theta": 10_000_000.0,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}

#: Released Qwen4 MoE (``qwen4_moe`` / ``qwen4_moe_text``) text defaults.
QWEN4_MOE_TEXT_DEFAULTS: dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "vocab_size": 248_320,
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hidden_act": "silu",
    "max_position_embeddings": 32_768,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "output_gate_type": None,  # resolves to hidden_act ("silu")
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "norm_topk_prob": True,
    "output_router_logits": False,
    "router_aux_loss_coef": 0.001,
    "decoder_sparse_step": 1,
    "hc_count": 4,
    "hc_lowrank": 320,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 256,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [],
    "ple_embed_dim": None,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20_000_000,
    "make_ngram_vocab_size_divisible_by": 128,
    "seed": 1234,
    "split_ngram_parts": 512,
    "partial_rotary_factor": 1.0,
    "rope_theta": 10_000_000.0,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}

QWEN4_DEFAULTS_BY_VARIANT: dict[str, dict[str, Any]] = {
    QWEN4_EXP_VARIANT: QWEN4_EXP_TEXT_DEFAULTS,
    QWEN4_DENSE_VARIANT: QWEN4_DENSE_TEXT_DEFAULTS,
    QWEN4_MOE_VARIANT: QWEN4_MOE_TEXT_DEFAULTS,
}

#: Vision tower defaults for Qwen4 / Qwen4 MoE (``out_hidden_size=2048``, vs
#: ``5120`` on legacy Qwen3.5 / 27B towers).
QWEN4_VISION_DEFAULTS: dict[str, Any] = {
    "depth": 27,
    "hidden_size": 1152,
    "hidden_act": "gelu_pytorch_tanh",
    "intermediate_size": 4304,
    "num_heads": 16,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 2048,
    "num_position_embeddings": 2304,
    "rope_theta": 10_000.0,
}

#: Vision special token IDs for Qwen4 / Qwen4 MoE / Qwen4 Exp checkpoints.
QWEN4_VISION_TOKEN_IDS: dict[str, int] = {
    "image_token_id": 248_056,
    "video_token_id": 248_057,
    "vision_start_token_id": 248_053,
    "vision_end_token_id": 248_054,
}


def _lower_str(value: Any) -> str:
    return str(value or "").strip().lower()


def _text_section(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    nested = config.get("text_config")
    return nested if isinstance(nested, Mapping) else config


def qwen4_variant(config_or_model_type: Mapping[str, Any] | str | None) -> str | None:
    """Resolve ``'qwen4_exp'``, ``'qwen4'``, or ``'qwen4_moe'`` (or ``None``).

    Inspects top-level ``model_type``, nested ``text_config.model_type``, and
    ``architectures`` in priority order so standalone text configs and nested
    multimodal configs resolve identically.
    """

    if config_or_model_type is None:
        return None
    if isinstance(config_or_model_type, str):
        mt = _lower_str(config_or_model_type)
        if mt in QWEN4_EXP_MODEL_TYPES:
            return QWEN4_EXP_VARIANT
        if mt in QWEN4_MOE_MODEL_TYPES:
            return QWEN4_MOE_VARIANT
        if mt in QWEN4_DENSE_MODEL_TYPES:
            return QWEN4_DENSE_VARIANT
        return None
    if not isinstance(config_or_model_type, Mapping):
        return None

    text = _text_section(config_or_model_type)
    candidates = (
        _lower_str(config_or_model_type.get("model_type")),
        _lower_str(text.get("model_type")),
    )
    for mt in candidates:
        if mt in QWEN4_EXP_MODEL_TYPES:
            return QWEN4_EXP_VARIANT
        if mt in QWEN4_MOE_MODEL_TYPES:
            return QWEN4_MOE_VARIANT
        if mt in QWEN4_DENSE_MODEL_TYPES:
            return QWEN4_DENSE_VARIANT

    archs: list[str] = []
    for section in (config_or_model_type, text):
        raw = section.get("architectures")
        if isinstance(raw, (list, tuple)):
            archs.extend(str(a) for a in raw)
    for arch in archs:
        if arch in QWEN4_EXP_ARCHITECTURES:
            return QWEN4_EXP_VARIANT
        if arch in QWEN4_MOE_ARCHITECTURES:
            return QWEN4_MOE_VARIANT
        if arch in QWEN4_DENSE_ARCHITECTURES:
            return QWEN4_DENSE_VARIANT
    return None


def is_qwen4_model_type(model_type: str | None) -> bool:
    return _lower_str(model_type) in QWEN4_ALL_MODEL_TYPES


def is_qwen4_config(config: Mapping[str, Any] | None) -> bool:
    return qwen4_variant(config) is not None


def is_released_qwen4_config(config: Mapping[str, Any] | None) -> bool:
    return qwen4_variant(config) in {QWEN4_DENSE_VARIANT, QWEN4_MOE_VARIANT}


def is_qwen4_dense_config(config: Mapping[str, Any] | None) -> bool:
    return qwen4_variant(config) == QWEN4_DENSE_VARIANT


def text_defaults_for(
    config_or_model_type: Mapping[str, Any] | str | None,
) -> dict[str, Any]:
    """Fresh copy of the text defaults for the given Qwen4 variant."""

    variant = qwen4_variant(config_or_model_type) or QWEN4_EXP_VARIANT
    base = QWEN4_DEFAULTS_BY_VARIANT[variant]
    out = dict(base)
    for key in ("ple_layer_ids", "mrope_section"):
        val = out.get(key)
        if isinstance(val, list):
            out[key] = list(val)
    return out


def _derived_text_hidden_size(config: Mapping[str, Any]) -> int | None:
    """Return positive text-trunk ``hidden_size`` from a Qwen4 config mapping, or None.

    Checks ``text_config.hidden_size`` first, then top-level ``hidden_size``.
    Standalone ``*_vision`` config dicts carry the ViT encoder width (e.g. 1152),
    never the text trunk width, so their top-level ``hidden_size`` is skipped.
    """

    nested_text = config.get("text_config")
    if isinstance(nested_text, Mapping):
        raw = nested_text.get("hidden_size")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return int(raw)
    if _lower_str(config.get("model_type")) in QWEN4_VISION_MODEL_TYPES:
        return None
    raw = config.get("hidden_size")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return None


def vision_defaults_for(
    config_or_model_type: Mapping[str, Any] | str | None,
) -> dict[str, Any]:
    """Fresh copy of Qwen4 vision defaults with text-trunk ``out_hidden_size`` derivation.

    When a mapping config carries ``text_config.hidden_size`` (or top-level
    ``hidden_size`` on a non-vision config), ``out_hidden_size`` derives from
    that text trunk width (e.g. ``5120`` on Qwen4-27B, ``2560`` on Qwen4-4B,
    ``2048`` on Qwen4-35B-A3B). Falls back to ``2560`` for ``qwen4_exp`` and
    ``2048`` for ``qwen4`` / ``qwen4_moe`` when only a string model_type or an
    omitted-hidden-size config is passed.
    """

    variant = qwen4_variant(config_or_model_type)
    defaults = dict(QWEN4_VISION_DEFAULTS)
    is_exp_vision = (
        isinstance(config_or_model_type, str)
        and _lower_str(config_or_model_type) == "qwen4_exp_vision"
    ) or (
        isinstance(config_or_model_type, Mapping)
        and _lower_str(config_or_model_type.get("model_type")) == "qwen4_exp_vision"
    )
    if variant == QWEN4_EXP_VARIANT or is_exp_vision:
        defaults["out_hidden_size"] = 2560
    if isinstance(config_or_model_type, Mapping):
        derived_hidden = _derived_text_hidden_size(config_or_model_type)
        if derived_hidden is not None:
            defaults["out_hidden_size"] = derived_hidden
    return defaults


def vision_token_ids_for(
    config_or_model_type: Mapping[str, Any] | str | None,
) -> dict[str, int] | None:
    """Return Qwen4 vision boundary/pad token IDs when config is Qwen4-family."""

    if qwen4_variant(config_or_model_type) is not None:
        return dict(QWEN4_VISION_TOKEN_IDS)
    if isinstance(config_or_model_type, Mapping):
        vcfg = config_or_model_type.get("vision_config")
        if isinstance(vcfg, Mapping) and _lower_str(vcfg.get("model_type")) in QWEN4_VISION_MODEL_TYPES:
            return dict(QWEN4_VISION_TOKEN_IDS)
    return None


def normalize_qwen4_layer_types(
    layer_types: list[str] | tuple[str, ...] | None,
    *,
    num_hidden_layers: int,
    full_attention_interval: int = 4,
    variant: str | None = None,
) -> list[str]:
    """Derive and normalize ``layer_types`` for a Qwen4 trunk.

    * Omitted / ``None`` derives from ``full_attention_interval``.
    * For released ``qwen4`` / ``qwen4_moe``, both ``"full_attention"`` and
      ``"indexed_attention"`` map to ``"indexed_attention"`` (matching upstream
      checkpoint normalization).
    * For legacy ``qwen4_exp``, preserves ``"full_attention"`` while also
      accepting ``"indexed_attention"`` as an indexed attention layer.
    """

    released = variant in {QWEN4_DENSE_VARIANT, QWEN4_MOE_VARIANT}
    attn_label = "indexed_attention" if released else "full_attention"
    interval = max(1, int(full_attention_interval or 4))
    if layer_types is None:
        return [
            "linear_attention" if (i + 1) % interval else attn_label
            for i in range(int(num_hidden_layers))
        ]
    normalized: list[str] = []
    for raw in layer_types:
        kind = str(raw)
        if released and kind == "full_attention":
            kind = "indexed_attention"
        normalized.append(kind)
    return normalized


def resolve_output_gate_type(
    output_gate_type: Any,
    *,
    hidden_act: str = "silu",
    variant: str | None = None,
    explicitly_provided: bool = False,
) -> str:
    """Resolve linear-attention output gate activation with family provenance.

    * Released ``qwen4`` / ``qwen4_moe``: ``None`` (omitted or explicit)
      resolves to ``hidden_act`` (``"silu"``).
    * Preview ``qwen4_exp``: omitted keeps ``"sigmoid"`` for legacy packs;
      explicit ``None`` resolves to ``hidden_act`` (``"silu"``).
    * ``"swish"`` normalizes cleanly to ``"silu"``.
    """

    if output_gate_type is None:
        if variant == QWEN4_EXP_VARIANT and not explicitly_provided:
            return "sigmoid"
        resolved = _lower_str(hidden_act or "silu")
    else:
        resolved = _lower_str(output_gate_type)
    if resolved == "swish":
        return "silu"
    return resolved


def resolve_qwen4_text_config(
    config: Mapping[str, Any],
    *,
    variant: str | None = None,
) -> dict[str, Any]:
    """Resolve a Qwen4 config (nested or flat) with exact per-variant defaults.

    Handles omitted HF defaults (as produced by ``save_pretrained``), explicit
    ``None`` values (such as ``output_gate_type=None``), ``rope_parameters``,
    ``full_attention_interval`` -> ``layer_types``, and dense vs MoE separation.
    """

    raw_text = dict(_text_section(config))
    resolved_variant = variant or qwen4_variant(config) or qwen4_variant(raw_text)

    if resolved_variant is None:
        # Unknown/unnamed hyper-connection config: treat omitted blocks as
        # absent rather than fabricating Flash-Next's experts or indexer.
        resolved = dict(QWEN4_EXP_TEXT_DEFAULTS)
        resolved["num_experts"] = 0
        resolved["num_experts_per_tok"] = 0
        resolved["moe_intermediate_size"] = 0
        resolved["shared_expert_intermediate_size"] = 0
        resolved["indexer_n_heads"] = None
        resolved["output_gate_type"] = None
        resolved["ple_layer_ids"] = []
        resolved["mrope_section"] = list(QWEN4_EXP_TEXT_DEFAULTS["mrope_section"])
    else:
        resolved = text_defaults_for(resolved_variant)

    # Track explicit presence before merging defaults.
    explicit_gate_provided = "output_gate_type" in raw_text
    explicit_qsa_none = (
        "indexer_n_heads" in raw_text and raw_text["indexer_n_heads"] is None
    )

    # Copy top-level eos_token_id if omitted inside text_config.
    if (
        "eos_token_id" not in raw_text
        and isinstance(config, Mapping)
        and config.get("eos_token_id") is not None
    ):
        raw_text["eos_token_id"] = config["eos_token_id"]

    for key, value in raw_text.items():
        if value is None and key in ("ple_layer_ids", "ple_embed_dim", "layer_types"):
            # None for these optional list/derived fields falls through to normalization.
            if key == "layer_types":
                resolved[key] = None
            elif key == "ple_layer_ids":
                resolved[key] = []
            elif key == "ple_embed_dim":
                resolved[key] = None
        elif value is None and key == "output_gate_type":
            resolved[key] = None
        elif value is None and key in QWEN4_QSA_FIELDS:
            resolved[key] = None
        elif value is not None:
            resolved[key] = value

    # Dense variant must never carry MoE defaults unless explicitly overridden
    # (and validate_qwen4_architecture will catch invalid overrides).
    if resolved_variant == QWEN4_DENSE_VARIANT:
        if "num_experts" not in raw_text:
            resolved["num_experts"] = 0
        if "ple_layer_ids" not in raw_text:
            resolved["ple_layer_ids"] = []

    # If indexer_n_heads was explicitly set to 0 or None, disable QSA cleanly.
    if explicit_qsa_none or resolved.get("indexer_n_heads") in (None, 0):
        resolved["indexer_n_heads"] = None

    # Resolve rope_parameters into flat fields while preserving defaults.
    rope_params = resolved.get("rope_parameters")
    if isinstance(rope_params, Mapping):
        if "partial_rotary_factor" in rope_params and rope_params["partial_rotary_factor"] is not None:
            resolved["partial_rotary_factor"] = float(rope_params["partial_rotary_factor"])
        if "rope_theta" in rope_params and rope_params["rope_theta"] is not None:
            resolved["rope_theta"] = float(rope_params["rope_theta"])
        section = rope_params.get("mrope_section")
        if isinstance(section, (list, tuple)) and section:
            resolved["mrope_section"] = [int(x) for x in section]
        if "mrope_interleaved" in rope_params and rope_params["mrope_interleaved"] is not None:
            resolved["mrope_interleaved"] = bool(rope_params["mrope_interleaved"])

    # Normalize output_gate_type.
    resolved["output_gate_type"] = resolve_output_gate_type(
        resolved.get("output_gate_type"),
        hidden_act=str(resolved.get("hidden_act") or "silu"),
        variant=resolved_variant,
        explicitly_provided=explicit_gate_provided,
    )

    # Normalize layer_types.
    num_layers = int(resolved["num_hidden_layers"])
    resolved["layer_types"] = normalize_qwen4_layer_types(
        resolved.get("layer_types"),
        num_hidden_layers=num_layers,
        full_attention_interval=int(resolved.get("full_attention_interval") or 4),
        variant=resolved_variant,
    )

    # Normalize PLE fields.
    ple_ids = resolved.get("ple_layer_ids")
    resolved["ple_layer_ids"] = sorted({int(x) for x in ple_ids}) if ple_ids else []
    if resolved.get("ple_embed_dim") is None:
        resolved["ple_embed_dim"] = int(resolved["hidden_size"])

    return resolved


def validate_qwen4_architecture(
    resolved_text: Mapping[str, Any],
    *,
    variant: str | None = None,
    require_ple_eos: bool = False,
) -> None:
    """Validate Qwen4 architecture invariants (matches upstream ``validate_architecture``).

    Raises ``ValueError`` with a concrete diagnostic on any invalid or
    contradictory field, even when ``model_type`` is a recognized name.
    """

    resolved_variant = variant or qwen4_variant(resolved_text)

    hidden_size = int(resolved_text.get("hidden_size") or 0)
    num_layers = int(resolved_text.get("num_hidden_layers") or 0)
    num_heads = int(resolved_text.get("num_attention_heads") or 0)
    num_kv_heads = int(resolved_text.get("num_key_value_heads") or 0)
    head_dim = int(resolved_text.get("head_dim") or 0)
    if hidden_size <= 0 or num_layers <= 0 or num_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError(
            "Qwen4 requires positive hidden_size, num_hidden_layers, "
            "num_attention_heads, num_key_value_heads, and head_dim."
        )
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({num_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})."
        )

    layer_types = resolved_text.get("layer_types")
    if not isinstance(layer_types, (list, tuple)) or len(layer_types) != num_layers:
        raise ValueError(
            f"Qwen4 layer_types length must equal num_hidden_layers ({num_layers}), "
            f"got {len(layer_types) if isinstance(layer_types, (list, tuple)) else None}."
        )
    unsupported_layers = sorted(set(layer_types) - QWEN4_VALID_LAYER_TYPES)
    if unsupported_layers:
        raise ValueError(f"Unsupported Qwen4 layer types: {unsupported_layers}.")

    gate_type = resolve_output_gate_type(
        resolved_text.get("output_gate_type"),
        hidden_act=str(resolved_text.get("hidden_act") or "silu"),
        variant=resolved_variant,
        explicitly_provided="output_gate_type" in resolved_text,
    )
    if gate_type not in QWEN4_VALID_OUTPUT_GATE_TYPES:
        raise ValueError(f"Unsupported Qwen4 output gate activation: {gate_type!r}.")

    hc_count = int(resolved_text.get("hc_count") or 0)
    if hc_count <= 1:
        raise ValueError(f"Qwen4 requires hc_count > 1, got {hc_count}.")
    hc_lowrank = int(resolved_text.get("hc_lowrank") or 0)
    if hc_lowrank <= 0:
        raise ValueError(f"Qwen4 requires hc_lowrank > 0, got {hc_lowrank}.")

    lin_k_heads = int(resolved_text.get("linear_num_key_heads") or 0)
    lin_v_heads = int(resolved_text.get("linear_num_value_heads") or 0)
    lin_k_dim = int(resolved_text.get("linear_key_head_dim") or 0)
    lin_v_dim = int(resolved_text.get("linear_value_head_dim") or 0)
    if lin_k_heads <= 0 or lin_v_heads <= 0 or lin_k_dim <= 0 or lin_v_dim <= 0:
        raise ValueError("Qwen4 linear attention head counts and dims must be positive.")
    if lin_v_heads % lin_k_heads != 0:
        raise ValueError(
            f"linear_num_value_heads ({lin_v_heads}) must be divisible by "
            f"linear_num_key_heads ({lin_k_heads})."
        )

    num_experts = int(resolved_text.get("num_experts") or 0)
    if resolved_variant == QWEN4_DENSE_VARIANT:
        if num_experts != 0:
            raise ValueError(
                f"Dense Qwen4 ('qwen4') must not configure routed experts, got num_experts={num_experts}."
            )
        inter = int(resolved_text.get("intermediate_size") or 0)
        if inter <= 0:
            raise ValueError(f"intermediate_size must be > 0, got {inter}.")
        if resolved_text.get("ple_layer_ids"):
            raise ValueError("Dense Qwen4 ('qwen4') does not support PLE layers.")
    elif resolved_variant == QWEN4_MOE_VARIANT or num_experts > 0:
        if num_experts <= 0:
            raise ValueError(f"num_experts must be > 0 for Qwen4 MoE, got {num_experts}.")
        top_k = int(resolved_text.get("num_experts_per_tok") or 0)
        if not 0 < top_k <= num_experts:
            raise ValueError(
                f"num_experts_per_tok must be in [1, num_experts], got {top_k} and {num_experts}."
            )
        moe_inter = int(resolved_text.get("moe_intermediate_size") or 0)
        shared_inter = int(resolved_text.get("shared_expert_intermediate_size") or 0)
        if moe_inter <= 0 or shared_inter <= 0:
            raise ValueError(
                "moe_intermediate_size and shared_expert_intermediate_size must be > 0."
            )
    else:
        inter = int(resolved_text.get("intermediate_size") or 0)
        if inter <= 0:
            raise ValueError(f"intermediate_size must be > 0 for dense trunk, got {inter}.")

    # QSA validation when indexer_n_heads is enabled.
    indexer_n_heads = resolved_text.get("indexer_n_heads")
    if indexer_n_heads is not None and indexer_n_heads != 0:
        qsa_values = {name: resolved_text.get(name) for name in QWEN4_QSA_FIELDS}
        missing = [name for name, val in qsa_values.items() if val is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}.")
        if any(int(val) <= 0 for val in qsa_values.values()):
            raise ValueError(f"QSA config values must be positive: {qsa_values}.")
        if int(resolved_text["indexer_kv_heads"]) != 1:
            raise ValueError("Qwen4 QSA requires indexer_kv_heads=1.")
        budget = int(resolved_text["indexer_budget"])
        ratio = int(resolved_text["indexer_compress_ratio"])
        if budget % ratio != 0:
            raise ValueError(
                f"indexer_budget ({budget}) must be divisible by indexer_compress_ratio ({ratio})."
            )
        rope_params = resolved_text.get("rope_parameters") or {}
        partial_rotary = float(
            rope_params.get(
                "partial_rotary_factor",
                resolved_text.get("partial_rotary_factor", 1.0),
            )
        )
        rotary_dim = int(head_dim * partial_rotary)
        if rotary_dim > int(resolved_text["indexer_head_dim"]):
            raise ValueError(
                f"Qwen4 attention RoPE dimensions must fit the QSA index head: "
                f"rotary_dim={rotary_dim}, indexer_head_dim={resolved_text['indexer_head_dim']}."
            )

    ple_layer_ids = resolved_text.get("ple_layer_ids") or []
    if ple_layer_ids:
        ngram_size = int(resolved_text.get("ngram_size") or 3)
        heads_per_ngram = int(resolved_text.get("heads_per_ngram") or 8)
        ple_embed_dim = int(resolved_text.get("ple_embed_dim") or hidden_size)
        ngram_heads = (ngram_size - 1) * heads_per_ngram
        if ngram_heads <= 0 or ple_embed_dim <= 0 or ple_embed_dim % ngram_heads != 0:
            raise ValueError(
                f"ple_embed_dim ({ple_embed_dim}) must be positive and divisible by "
                f"ngram_heads ({ngram_heads})."
            )
        invalid_ple = [lid for lid in ple_layer_ids if lid < 1 or lid > num_layers]
        if invalid_ple:
            raise ValueError(
                f"ple_layer_ids must be one-indexed in [1, {num_layers}], got {invalid_ple}."
            )
        non_linear_ple = [
            lid for lid in ple_layer_ids if layer_types[lid - 1] != "linear_attention"
        ]
        if non_linear_ple:
            raise ValueError(
                f"Qwen4 PLE is only supported on linear_attention layers, got {non_linear_ple}."
            )
        if require_ple_eos:
            eos = resolved_text.get("eos_token_id")
            if eos is None or (isinstance(eos, list) and not eos):
                raise ValueError("eos_token_id must be set when Qwen4 PLE layers are enabled.")


def qsa_memory_spec_from_config(config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Resolved QSA indexer memory parameters for ``memory_plan.py`` (W1-D seam).

    Never drops QSA pricing when ``save_pretrained`` omits class defaults on
    ``qwen4`` or ``qwen4_moe`` configs.
    """

    if not isinstance(config, Mapping):
        return None
    variant = qwen4_variant(config)
    text = _text_section(config)
    if variant is None and not text.get("indexer_n_heads"):
        return None
    resolved = resolve_qwen4_text_config(config, variant=variant)
    n_heads = resolved.get("indexer_n_heads")
    if not n_heads:
        return None
    layer_types = resolved["layer_types"]
    qsa_layers = sum(1 for kind in layer_types if kind != "linear_attention")
    return {
        "variant": variant or "qwen4_custom",
        "qsa_layers": qsa_layers,
        "indexer_n_heads": int(n_heads),
        "indexer_kv_heads": int(resolved.get("indexer_kv_heads") or 1),
        "indexer_head_dim": int(resolved["indexer_head_dim"]),
        "indexer_budget": int(resolved["indexer_budget"]),
        "indexer_compress_ratio": int(resolved["indexer_compress_ratio"]),
        "num_attention_heads": int(resolved["num_attention_heads"]),
        "num_key_value_heads": int(resolved["num_key_value_heads"]),
        "head_dim": int(resolved["head_dim"]),
    }


__all__ = [
    "QWEN4_ALL_MODEL_TYPES",
    "QWEN4_ATTENTION_LAYER_TYPES",
    "QWEN4_DEFAULTS_BY_VARIANT",
    "QWEN4_DENSE_ARCHITECTURES",
    "QWEN4_DENSE_MODEL_TYPES",
    "QWEN4_DENSE_TEXT_DEFAULTS",
    "QWEN4_DENSE_VARIANT",
    "QWEN4_EXP_ARCHITECTURES",
    "QWEN4_EXP_MODEL_TYPES",
    "QWEN4_EXP_TEXT_DEFAULTS",
    "QWEN4_EXP_VARIANT",
    "QWEN4_MOE_ARCHITECTURES",
    "QWEN4_MOE_MODEL_TYPES",
    "QWEN4_MOE_TEXT_DEFAULTS",
    "QWEN4_MOE_VARIANT",
    "QWEN4_QSA_FIELDS",
    "QWEN4_RELEASED_MODEL_TYPES",
    "QWEN4_VALID_LAYER_TYPES",
    "QWEN4_VALID_OUTPUT_GATE_TYPES",
    "QWEN4_VISION_DEFAULTS",
    "QWEN4_VISION_MODEL_TYPES",
    "QWEN4_VISION_TOKEN_IDS",
    "is_qwen4_config",
    "is_qwen4_dense_config",
    "is_qwen4_model_type",
    "is_released_qwen4_config",
    "normalize_qwen4_layer_types",
    "qsa_memory_spec_from_config",
    "qwen4_variant",
    "resolve_output_gate_type",
    "resolve_qwen4_text_config",
    "text_defaults_for",
    "validate_qwen4_architecture",
    "vision_defaults_for",
    "vision_token_ids_for",
]
