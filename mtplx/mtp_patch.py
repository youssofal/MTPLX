"""Runtime MTP injection for Qwen3.6/Qwen3.5 MLX models."""

from __future__ import annotations

import inspect
import json
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .artifacts import expected_mtp_file, is_mtp_key, normalize_mtp_key, text_config
from .attention_context import prefill_yield_callback
from .constants import (
    EXPECTED_ALL_PREQUANTIZED_MTP_KEYS,
    EXPECTED_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS,
    EXPECTED_QWEN_MOE_SWITCH_MLP_PREQUANTIZED_MTP_KEYS,
    expand_mtp_layer_keys,
)
from .expert_layout import (
    num_experts_from_config,
    split_fused_experts,
    stack_numbered_experts,
)

logger = logging.getLogger(__name__)

_MTP_QUANT_POLICY_ALIASES = {
    "prequantized-int4": "cyankiwi",
}


def _canonical_mtp_quant_policy(policy: str | None) -> str | None:
    if policy is None:
        return None
    normalized = str(policy).strip()
    return _MTP_QUANT_POLICY_ALIASES.get(normalized, normalized)


_RMSNORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "pre_fc_norm_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "norm.weight",
)


@dataclass(frozen=True)
class MTPContract:
    base_hidden_variant: str = "post_norm"
    hidden_variant: str = "post_norm"
    concat_order: str = "embedding_hidden"
    mtp_position_mode: str = "cache"
    mtp_quant_bits: int | None = None
    mtp_quant_group_size: int = 64
    mtp_quant_mode: str = "affine"
    mtp_quant_policy: str | None = None
    mtp_prequantized: bool = False
    mtp_prequantized_modules: tuple[str, ...] = ()
    mtp_prequantized_module_specs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.base_hidden_variant not in {"pre_norm", "post_norm"}:
            raise ValueError("base_hidden_variant must be 'pre_norm' or 'post_norm'")
        if not _valid_mtp_hidden_variant(self.hidden_variant):
            raise ValueError(
                "hidden_variant must be 'fc', 'pre_norm', 'post_norm', "
                "'embedding', 'prev', or mix:<left>:<right>:<alpha>"
            )
        if self.concat_order not in {"embedding_hidden", "hidden_embedding"}:
            raise ValueError("concat_order must be 'embedding_hidden' or 'hidden_embedding'")
        if self.mtp_position_mode not in {"cache", "local", "absolute"}:
            raise ValueError("mtp_position_mode must be 'cache', 'local', or 'absolute'")
        if self.mtp_quant_bits is not None and self.mtp_quant_bits <= 0:
            raise ValueError("mtp_quant_bits must be positive when set")
        if self.mtp_quant_group_size <= 0:
            raise ValueError("mtp_quant_group_size must be positive")
        if _canonical_mtp_quant_policy(self.mtp_quant_policy) not in {None, "all", "cyankiwi"}:
            raise ValueError("mtp_quant_policy must be None, 'all', 'cyankiwi', or 'prequantized-int4'")
        for module, spec in self.mtp_prequantized_module_specs.items():
            bits = spec.get("bits")
            group_size = spec.get("group_size")
            if bits is None or int(bits) <= 0:
                raise ValueError(f"prequantized module {module} has invalid bits")
            if group_size is None or int(group_size) <= 0:
                raise ValueError(f"prequantized module {module} has invalid group_size")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "base_hidden_variant": self.base_hidden_variant,
            "hidden_variant": self.hidden_variant,
            "concat_order": self.concat_order,
            "mtp_position_mode": self.mtp_position_mode,
        }
        if self.mtp_quant_bits is not None:
            out["mtp_quant_bits"] = int(self.mtp_quant_bits)
        out["mtp_quant_group_size"] = int(self.mtp_quant_group_size)
        out["mtp_quant_mode"] = self.mtp_quant_mode
        if self.mtp_quant_policy is not None:
            out["mtp_quant_policy"] = self.mtp_quant_policy
        if self.mtp_prequantized:
            out["mtp_prequantized"] = True
        if self.mtp_prequantized_modules:
            out["mtp_prequantized_modules"] = list(self.mtp_prequantized_modules)
        if self.mtp_prequantized_module_specs:
            out["mtp_prequantized_module_specs"] = {
                str(module): {
                    "bits": int(spec["bits"]),
                    "group_size": int(spec["group_size"]),
                    "mode": str(spec.get("mode") or self.mtp_quant_mode),
                }
                for module, spec in sorted(self.mtp_prequantized_module_specs.items())
            }
        return out

    def with_config_defaults(self, config: dict[str, Any]) -> "MTPContract":
        mtp_quant = config.get("mtplx_mtp_quantization")
        contract_data = config.get("mtplx_mtp_contract")
        contract = self.with_metadata(contract_data, preserve_explicit=True)
        if not isinstance(mtp_quant, dict) or not mtp_quant:
            return contract
        prequantized = bool(mtp_quant.get("prequantized"))
        updates: dict[str, Any] = {}
        if (prequantized or contract.mtp_quant_bits is None) and mtp_quant.get("bits") is not None:
            updates["mtp_quant_bits"] = int(mtp_quant["bits"])
        if (
            prequantized or contract.mtp_quant_group_size == 64
        ) and mtp_quant.get("group_size") is not None:
            updates["mtp_quant_group_size"] = int(mtp_quant["group_size"])
        if (prequantized or contract.mtp_quant_mode == "affine") and mtp_quant.get("mode") is not None:
            updates["mtp_quant_mode"] = str(mtp_quant["mode"])
        if (prequantized or contract.mtp_quant_policy is None) and mtp_quant.get("policy") is not None:
            updates["mtp_quant_policy"] = str(mtp_quant["policy"])
        if not contract.mtp_prequantized and mtp_quant.get("prequantized") is not None:
            updates["mtp_prequantized"] = bool(mtp_quant["prequantized"])
        return replace(contract, **updates) if updates else contract

    def with_metadata(
        self,
        metadata: dict[str, Any] | None,
        *,
        preserve_explicit: bool = True,
    ) -> "MTPContract":
        if not isinstance(metadata, dict):
            return self
        defaults = MTPContract()
        field_map = {
            "base_hidden_variant": "base_hidden_variant",
            "hidden_variant": "hidden_variant",
            "mtp_hidden_variant": "hidden_variant",
            "concat_order": "concat_order",
            "mtp_position_mode": "mtp_position_mode",
            "position_mode": "mtp_position_mode",
            "mtp_quant_bits": "mtp_quant_bits",
            "mtp_quant_group_size": "mtp_quant_group_size",
            "mtp_quant_mode": "mtp_quant_mode",
            "mtp_quant_policy": "mtp_quant_policy",
            "mtp_prequantized": "mtp_prequantized",
        }
        updates: dict[str, Any] = {}
        for source_key, field_name in field_map.items():
            if source_key not in metadata:
                continue
            if preserve_explicit and getattr(self, field_name) != getattr(defaults, field_name):
                continue
            value = metadata[source_key]
            if field_name in {"mtp_quant_bits", "mtp_quant_group_size"} and value is not None:
                value = int(value)
            elif field_name == "mtp_prequantized":
                value = bool(value)
            elif value is not None:
                value = str(value)
            updates[field_name] = value
        modules = metadata.get("mtp_prequantized_modules")
        if (
            isinstance(modules, list | tuple)
            and (not preserve_explicit or not self.mtp_prequantized_modules)
        ):
            updates["mtp_prequantized_modules"] = tuple(str(item) for item in modules)
        module_specs = _normalize_prequantized_module_specs(
            metadata.get("mtp_prequantized_module_specs")
        )
        if module_specs and (
            not preserve_explicit or not self.mtp_prequantized_module_specs
        ):
            updates["mtp_prequantized_module_specs"] = module_specs
        updated = replace(self, **updates) if updates else self
        updated.validate()
        return updated

    def with_runtime_metadata(
        self,
        metadata: dict[str, Any] | None,
        *,
        preserve_explicit: bool = True,
    ) -> "MTPContract":
        if not isinstance(metadata, dict):
            return self
        contract_data = metadata.get("mtp_contract")
        if isinstance(contract_data, dict):
            return self.with_metadata(contract_data, preserve_explicit=preserve_explicit)
        return self.with_metadata(metadata, preserve_explicit=preserve_explicit)


def _valid_mtp_hidden_variant(value: str) -> bool:
    if value in {"fc", "pre_norm", "post_norm", "embedding", "prev"}:
        return True
    if not value.startswith("mix:"):
        return False
    parts = value.split(":")
    if len(parts) != 4:
        return False
    sources = {"fc", "pre_norm", "post_norm", "embedding", "prev"}
    if parts[1] not in sources or parts[2] not in sources:
        return False
    try:
        alpha = float(parts[3].replace("p", "."))
    except ValueError:
        return False
    return 0.0 <= alpha <= 1.0


def _normalize_prequantized_module_specs(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for module, raw_spec in value.items():
        if not isinstance(raw_spec, dict):
            continue
        bits = raw_spec.get("bits")
        group_size = raw_spec.get("group_size")
        if bits is None or group_size is None:
            continue
        try:
            bit_value = int(bits)
            group_value = int(group_size)
        except (TypeError, ValueError):
            continue
        if bit_value <= 0 or group_value <= 0:
            continue
        normalized[str(module)] = {
            "bits": bit_value,
            "group_size": group_value,
            "mode": str(raw_spec.get("mode") or "affine"),
        }
    return normalized


def _num_mtp_layers(config: dict[str, Any]) -> int:
    tcfg = text_config(config)
    return int(
        tcfg.get("mtp_num_hidden_layers")
        or tcfg.get("num_nextn_predict_layers")
        or config.get("num_nextn_predict_layers")
        or 0
    )


def _text_model(model: Any) -> Any:
    return getattr(model, "language_model", model)


def draft_head_formats(model: Any) -> dict[str, int]:
    """The loaded draft head's projections counted by storage format, as /health
    reports them, so a pack's head contract (``mtp_quant_bits``) can be confirmed
    from the running server: ``{"8-bit affine, group 64": 8}`` or ``{"bfloat16": 8}``."""
    import mlx.nn as nn

    head = getattr(_text_model(model), "mtp", None)
    formats: dict[str, int] = {}
    if not isinstance(head, nn.Module):
        return formats
    for _path, module in head.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            key = f"{module.bits}-bit {getattr(module, 'mode', 'affine')}, group {module.group_size}"
        elif isinstance(module, nn.Linear):
            key = str(module.weight.dtype).removeprefix("mlx.core.")
        else:
            continue
        formats[key] = formats.get(key, 0) + 1
    return formats


def _quantize_mtp_module(mtp: Any, contract: MTPContract) -> None:
    import mlx.nn as nn

    module_specs = contract.mtp_prequantized_module_specs
    if contract.mtp_quant_bits is None and not module_specs:
        return

    if contract.mtp_prequantized and contract.mtp_prequantized_modules:
        modules = set(contract.mtp_prequantized_modules)

        def prequantized_predicate(path: str, module: Any):
            if path in modules and hasattr(module, "to_quantized"):
                spec = module_specs.get(path, {})
                bits = spec.get("bits", contract.mtp_quant_bits)
                group_size = spec.get("group_size", contract.mtp_quant_group_size)
                if bits is None:
                    return False
                return {
                    "group_size": int(group_size),
                    "bits": int(bits),
                    "mode": str(spec.get("mode") or contract.mtp_quant_mode),
                }
            return False

        nn.quantize(mtp, class_predicate=prequantized_predicate)
        return

    policy = _canonical_mtp_quant_policy(contract.mtp_quant_policy) or "all"
    if policy == "all":
        nn.quantize(
            mtp,
            group_size=contract.mtp_quant_group_size,
            bits=contract.mtp_quant_bits,
            mode=contract.mtp_quant_mode,
        )
        return

    if policy != "cyankiwi":
        raise ValueError(f"Unsupported MTP quantization policy: {policy}")

    def predicate(path: str, module: Any):
        if path == "fc" or path.startswith("pre_fc_norm") or path == "norm":
            return False
        if path.startswith("layers.") and hasattr(module, "to_quantized"):
            return {
                "group_size": contract.mtp_quant_group_size,
                "bits": contract.mtp_quant_bits,
                "mode": contract.mtp_quant_mode,
            }
        return False

    nn.quantize(mtp, class_predicate=predicate)


def compact_dense_draft_weights(model: Any, geometry, proofs) -> tuple[str, ...]:
    """Pack the proposal's remaining dense products after checking their quantized arithmetic."""
    from mlx import nn
    import mlx.core as mx
    from .a3b_whole_moe import a3b_whole_moe_enabled
    from .kernels import launch_cuts
    from .kernels.first_use import Mismatch
    from .qwen_row_owned_router import qwen_row_owned_router_enabled

    cut = "compact_draft_weights"
    text = _text_model(model)
    draft = getattr(text, "mtp", None)
    if draft is None or len(draft.layers) != 1 or geometry.draft_head.layers != len(draft.layers):
        launch_cuts.model_verdict(cut, "unsupported draft layer count")
        return ()
    fc = draft.fc
    inputs = fc.scales.shape[-1] * fc.group_size if isinstance(fc, nn.QuantizedLinear) else fc.weight.shape[-1]
    if (fc.weight.shape[0], inputs) != (geometry.width, 2 * geometry.width):
        launch_cuts.model_verdict(cut, "the draft projection differs from the config width")
        return ()
    layer = draft.layers[0]
    if not hasattr(layer.mlp, "switch_mlp") or not hasattr(layer.mlp, "shared_expert"):
        launch_cuts.model_verdict(cut, "draft has no routed and shared experts")
        return ()
    targets = [(draft, "fc", "fc", 4), (layer.mlp, "gate", "router", 8),
               (layer.mlp, "shared_expert_gate", "shared_router", 8)]
    for owner, prefix, names in (
        (layer.self_attn, "attention", ("q_proj", "k_proj", "v_proj", "o_proj")),
        (layer.mlp.shared_expert, "shared_expert", ("gate_proj", "up_proj", "down_proj")),
    ):
        targets.extend((owner, name, f"{prefix}.{name}", 4) for name in names)
    pending = []
    previous = getattr(text, "_mtplx_compact_draft_weights", ())
    already_packed = []
    # Explicit expert implementations validate their dense sidecar storage at load.
    whole_block = a3b_whole_moe_enabled()
    dense_router = whole_block or qwen_row_owned_router_enabled()
    for owner, name, label, bits in targets:
        expert_product = owner is layer.mlp or owner is layer.mlp.shared_expert
        if (dense_router and label == "router") or (whole_block and expert_product):
            launch_cuts.declined(cut, f"{label}: selected expert route requires dense storage", at_install=True)
            continue
        original = getattr(owner, name)
        if isinstance(original, nn.QuantizedLinear):
            if label not in previous:
                already_packed.append(label)
            continue
        if not isinstance(original, nn.Linear) or original.weight.dtype not in (mx.float16, mx.bfloat16):
            launch_cuts.model_verdict(cut, f"{label}: unsupported draft product")
            return ()
        try:
            packed = nn.QuantizedLinear.from_linear(original, group_size=64, bits=bits)
            mx.eval(packed.parameters())
        except (RuntimeError, ValueError) as exc:
            launch_cuts.model_verdict(cut, f"{label}: {exc}")
            return ()

        def check():
            # Compare the actual packed projection to the untouched dense sidecar.
            # RMS across eight independent input rows catches a wrong scale or
            # row layout without asking a low-bit proposal to reproduce dense bits.
            x = mx.random.normal((8, original.weight.shape[-1]), key=mx.random.key(31), dtype=original.weight.dtype)
            expected = original(x).astype(mx.float32)
            actual = packed(x).astype(mx.float32)
            error = mx.sqrt(mx.mean(mx.square(actual - expected)))
            signal = mx.sqrt(mx.mean(mx.square(expected)))
            relative = float((error / mx.maximum(signal, 1e-12)).item())
            bound = 3.0 / ((1 << bits) - 1)
            if not 0 <= relative <= bound:  # includes nonfinite weights and output
                return None, Mismatch(f"packed-to-dense relative RMS {relative:g} exceeds {bound:g}")
            return {"relative_rms": relative, "bound": bound}, None

        _, why = proofs.decide(cut, [label, list(original.weight.shape), str(original.weight.dtype), bits], check)
        if why is not None:
            launch_cuts.model_verdict(cut, f"{label}: {why}")
            return ()
        pending.append((owner, name, label, packed))

    for owner, name, _, packed in pending:
        setattr(owner, name, packed)
    launch_cuts.model_verdict(cut, None)
    changed = tuple(label for _, _, label, _ in pending)
    object.__setattr__(text, "_mtplx_compact_draft_weights", (*previous, *changed))
    object.__setattr__(text, "_mtplx_prepacked_draft_weights", tuple(already_packed))
    return changed


def _stack_mtp_moe_experts(
    weights: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Stack numbered or fused MTP experts into mlx-lm's switch_mlp layout."""
    num_experts = num_experts_from_config(config)
    if num_experts <= 0:
        return weights
    hidden_size = text_config(config).get("hidden_size")
    if hidden_size:
        weights = split_fused_experts(weights, hidden_size=int(hidden_size))
    return stack_numbered_experts(weights, num_experts=num_experts, strict=False)


def _prequantized_module_prefixes(weights: dict[str, Any]) -> tuple[str, ...]:
    modules: set[str] = set()
    for key in weights:
        if not key.endswith(".scales"):
            continue
        prefix = key.removesuffix(".scales")
        if f"{prefix}.weight" in weights and f"{prefix}.biases" in weights:
            modules.add(prefix)
    return tuple(sorted(modules))


def _mtp_norms_are_delta_encoded(config: dict[str, Any]) -> bool:
    mtp_quant = config.get("mtplx_mtp_quantization")
    values = [
        config.get("mtplx_mtp_norm_encoding"),
        config.get("mtp_norm_encoding"),
    ]
    if isinstance(mtp_quant, dict):
        values.extend(
            [
                mtp_quant.get("norm_encoding"),
                mtp_quant.get("norm_weight_encoding"),
            ]
        )
    return any(
        str(value).strip().lower() in {"delta", "delta_plus_one", "mlx_delta"}
        for value in values
        if value is not None
    )


def _restore_delta_encoded_mtp_norms(
    weights: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    from .compressed_tensors import LAST_MTP_NORM_REPAIRS

    LAST_MTP_NORM_REPAIRS.clear()
    if not _mtp_norms_are_delta_encoded(config):
        return _heal_raw_delta_mtp_norms(weights)
    restored = dict(weights)
    for key, value in list(restored.items()):
        if value.ndim == 1 and any(key.endswith(suffix) for suffix in _RMSNORM_SUFFIXES):
            restored[key] = value + 1.0
    return restored


# Norm-suffix sets and the delta-detection thresholds live in
# compressed_tensors (#301): mtp_sidecar_norms_are_delta /
# mtp_norms_are_delta_encoded — one predicate for this heal path and
# the forge's set-level shift decision.


def _heal_raw_delta_mtp_norms(weights: dict[str, Any]) -> dict[str, Any]:
    """Detect and repair a sidecar whose norms were never +1-restored.

    Raw Qwen3.5 exports store MTP RMSNorm weights zero-centered (delta
    convention); mlx-lm's trunk sanitize restores +1.0 but the MTP tensors are
    loaded separately and must be restored here. The shipped 4B artifact
    (#176) carries raw norms with no declared encoding, which poisons every
    draft. Convention detection and the shift itself live in
    compressed_tensors.shift_delta_mtp_norms (shared with forge, #301).
    """

    from .compressed_tensors import shift_delta_mtp_norms

    return shift_delta_mtp_norms(weights)


def _infer_prequantized_group_size(weights: dict[str, Any], bits: int | None) -> int | None:
    if bits is None or bits <= 0:
        return None
    bits_int = int(bits)
    values_per_word = max(1, 32 // bits_int)
    inferred: set[int] = set()
    for key, weight in weights.items():
        if not key.endswith(".weight"):
            continue
        prefix = key.removesuffix(".weight")
        scales = weights.get(f"{prefix}.scales")
        biases = weights.get(f"{prefix}.biases")
        if scales is None or biases is None:
            continue
        weight_shape = getattr(weight, "shape", ())
        scales_shape = getattr(scales, "shape", ())
        biases_shape = getattr(biases, "shape", ())
        if not weight_shape or not scales_shape or scales_shape != biases_shape:
            continue
        packed_cols = int(weight_shape[-1])
        scale_groups = int(scales_shape[-1])
        if packed_cols <= 0 or scale_groups <= 0:
            continue
        if 32 % bits_int == 0:
            expanded_cols = packed_cols * values_per_word
        else:
            total_bits = packed_cols * 32
            if total_bits % bits_int != 0:
                continue
            expanded_cols = total_bits // bits_int
        if expanded_cols % scale_groups == 0:
            inferred.add(expanded_cols // scale_groups)
    if len(inferred) == 1:
        return inferred.pop()
    return None


def _contract_with_prequantized_tensor_geometry(
    contract: MTPContract,
    weights: dict[str, Any],
) -> MTPContract:
    if not contract.mtp_prequantized:
        return contract
    inferred_group_size = _infer_prequantized_group_size(weights, contract.mtp_quant_bits)
    if inferred_group_size is None or inferred_group_size == contract.mtp_quant_group_size:
        return contract
    return replace(contract, mtp_quant_group_size=inferred_group_size)


def _contract_with_prequantized_module_specs(
    contract: MTPContract,
    weights: dict[str, Any],
    config: dict[str, Any],
) -> MTPContract:
    if not contract.mtp_prequantized:
        return contract
    modules = _prequantized_module_prefixes(weights)
    if not modules:
        return contract
    module_specs = {
        module: spec
        for module in modules
        if (
            spec := _config_mtp_module_quant_spec(
                config,
                module,
                fallback_mode=contract.mtp_quant_mode,
            )
        )
    }
    updates: dict[str, Any] = {"mtp_prequantized_modules": modules}
    if module_specs:
        updates["mtp_prequantized_module_specs"] = module_specs
    return replace(contract, **updates)


def _config_mtp_module_quant_spec(
    config: dict[str, Any],
    module: str,
    *,
    fallback_mode: str,
) -> dict[str, Any] | None:
    candidates = (
        module,
        f"mtp.{module}",
        f"model.mtp.{module}",
        f"language_model.mtp.{module}",
        f"language_model.model.mtp.{module}",
    )
    for source in _quant_config_sources(config):
        containers = [source]
        nested = source.get("modules")
        if isinstance(nested, dict):
            containers.append(nested)
        for container in containers:
            for key in candidates:
                raw = container.get(key)
                spec = _module_quant_spec_from_mapping(raw, fallback_mode=fallback_mode)
                if spec:
                    return spec
    return None


def _quant_config_sources(config: dict[str, Any]) -> list[dict[str, Any]]:
    tcfg = text_config(config)
    sources: list[dict[str, Any]] = []
    for owner in (config, tcfg):
        for key in (
            "mtplx_mtp_quantization",
            "quantization",
            "quantization_config",
        ):
            value = owner.get(key)
            if isinstance(value, dict):
                sources.append(value)
    return sources


def _module_quant_spec_from_mapping(
    raw: Any,
    *,
    fallback_mode: str,
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    bits = raw.get("bits")
    group_size = raw.get("group_size")
    if bits is None or group_size is None:
        return None
    try:
        bit_value = int(bits)
        group_value = int(group_size)
    except (TypeError, ValueError):
        return None
    if bit_value <= 0 or group_value <= 0:
        return None
    return {
        "bits": bit_value,
        "group_size": group_value,
        "mode": str(raw.get("mode") or fallback_mode),
    }


def _finalize_mtp_weights(
    raw_mtp: dict[str, Any],
    config: dict[str, Any],
    *,
    prequantized: bool = False,
) -> dict[str, Any]:
    try:
        import mlx.core as mx
    except Exception:
        mx = None

    tcfg = text_config(config)
    quant_config = tcfg.get("quantization") or tcfg.get("quantization_config") or {}
    if not quant_config:
        quant_config = config.get("quantization") or config.get("quantization_config") or {}
    bits = int(quant_config.get("bits", 4)) if quant_config else 4
    group_size = int(quant_config.get("group_size", 64)) if quant_config else 64

    if prequantized:
        return _stack_mtp_moe_experts(
            _restore_delta_encoded_mtp_norms(dict(raw_mtp), config),
            config,
        )

    weights: dict[str, Any] = {}
    processed: set[str] = set()
    for key in sorted(raw_mtp):
        if key in processed or key.endswith((".scales", ".biases")):
            continue
        scales_key = key.replace(".weight", ".scales")
        biases_key = key.replace(".weight", ".biases")
        if scales_key != key and scales_key in raw_mtp and biases_key in raw_mtp:
            if mx is None:
                raise RuntimeError("MLX is required to dequantize embedded MTP weights")
            weights[key] = mx.dequantize(
                raw_mtp[key],
                raw_mtp[scales_key],
                raw_mtp[biases_key],
                group_size=group_size,
                bits=bits,
            )
            processed.update({key, scales_key, biases_key})
        else:
            weights[key] = raw_mtp[key]
            processed.add(key)

    return _stack_mtp_moe_experts(_restore_delta_encoded_mtp_norms(weights, config), config)


def _strip_mtp_namespace(key: str) -> str:
    return normalize_mtp_key(key).removeprefix("mtp.")


def _mtp_contract_for_weight_keys(
    contract: MTPContract,
    keys: tuple[str, ...],
    config: dict[str, Any],
) -> MTPContract:
    normalized = {normalize_mtp_key(key) for key in keys}
    if contract.mtp_prequantized:
        return contract
    # The named key sets are depth-1 templates; expand per the declared layer
    # count so N-layer sidecars are recognized identically.
    n_layers = max(_num_mtp_layers(config), 1)
    if normalized == expand_mtp_layer_keys(EXPECTED_ALL_PREQUANTIZED_MTP_KEYS, n_layers):
        policy = "all"
    elif normalized == expand_mtp_layer_keys(
        EXPECTED_QWEN_MOE_SWITCH_MLP_PREQUANTIZED_MTP_KEYS, n_layers
    ):
        policy = "all"
    elif normalized == expand_mtp_layer_keys(
        EXPECTED_QWEN_MOE_PREQUANTIZED_MTP_KEYS, n_layers
    ):
        policy = "cyankiwi"
    elif normalized == expand_mtp_layer_keys(EXPECTED_PREQUANTIZED_MTP_KEYS, n_layers):
        policy = "cyankiwi"
    else:
        return contract

    tcfg = text_config(config)
    quant_config = tcfg.get("quantization") or tcfg.get("quantization_config") or {}
    if not quant_config:
        quant_config = config.get("quantization") or config.get("quantization_config") or {}
    updates: dict[str, Any] = {
        "mtp_prequantized": True,
        "mtp_quant_policy": contract.mtp_quant_policy or policy,
    }
    if contract.mtp_quant_bits is None:
        updates["mtp_quant_bits"] = int((quant_config or {}).get("bits", 4))
    if contract.mtp_quant_group_size == 64:
        updates["mtp_quant_group_size"] = int((quant_config or {}).get("group_size", 64))
    if contract.mtp_quant_mode == "affine":
        updates["mtp_quant_mode"] = str((quant_config or {}).get("mode", "affine"))
    return replace(contract, **updates)


def _load_mtp_weights(
    mtp_file: Path,
    config: dict[str, Any],
    *,
    prequantized: bool = False,
) -> dict[str, Any]:
    import mlx.core as mx

    raw = mx.load(str(mtp_file))
    raw_mtp = {_strip_mtp_namespace(k): v for k, v in raw.items() if is_mtp_key(k)}
    del raw
    return _finalize_mtp_weights(raw_mtp, config, prequantized=prequantized)


def _safetensors_runtime_framework() -> str:
    try:
        import mlx.core  # noqa: F401 - registers mlx.core for safetensors.

        return "mlx"
    except Exception:
        return "np"


def _mtp_file_keys(mtp_file: Path) -> tuple[str, ...]:
    try:
        from safetensors import safe_open

        with safe_open(str(mtp_file), framework=_safetensors_runtime_framework()) as handle:
            return tuple(sorted(str(key) for key in handle.keys()))
    except Exception:
        try:
            import mlx.core as mx

            raw = mx.load(str(mtp_file))
            keys = tuple(sorted(str(key) for key in raw.keys()))
            del raw
            return keys
        except Exception:
            return ()


def _embedded_mtp_weight_map(model_path: Path) -> dict[str, Path]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception:
            weight_map = {}
        return {
            str(key): model_path / str(rel)
            for key, rel in weight_map.items()
            if is_mtp_key(str(key))
        }

    from safetensors import safe_open

    result: dict[str, Path] = {}
    framework = _safetensors_runtime_framework()
    for shard in sorted(model_path.glob("model*.safetensors")):
        with safe_open(str(shard), framework=framework) as handle:
            for key in handle.offset_keys():
                if is_mtp_key(str(key)):
                    result[str(key)] = shard
    return result


def _load_embedded_mtp_weights(
    model_path: Path,
    config: dict[str, Any],
    *,
    prequantized: bool = False,
) -> dict[str, Any]:
    key_to_file = _embedded_mtp_weight_map(model_path)
    if not key_to_file:
        return {}

    raw_mtp: dict[str, Any] = {}
    files: dict[Path, list[str]] = {}
    for key, shard in key_to_file.items():
        files.setdefault(shard, []).append(key)

    for shard, keys in files.items():
        try:
            import mlx.core as mx

            shard_tensors = mx.load(str(shard))
            for key in sorted(keys):
                raw_mtp[_strip_mtp_namespace(key)] = shard_tensors[key]
            del shard_tensors
        except Exception:
            from safetensors import safe_open

            with safe_open(str(shard), framework=_safetensors_runtime_framework()) as handle:
                for key in sorted(keys):
                    raw_mtp[_strip_mtp_namespace(key)] = handle.get_tensor(key)

    return _finalize_mtp_weights(raw_mtp, config, prequantized=prequantized)


def inject_mtp_support(
    model: Any,
    model_path: Path | str,
    config: dict[str, Any],
    contract: MTPContract | None = None,
) -> bool:
    """Attach Qwen native MTP support to a loaded mlx-lm model instance."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

    contract = contract or MTPContract()
    contract.validate()
    n_layers = _num_mtp_layers(config)
    if n_layers <= 0:
        logger.info("[MTP inject] Model config has no MTP layers")
        return False

    model_path = Path(model_path)
    mtp_file = expected_mtp_file(model_path, config)
    mtp_weights: dict[str, Any] | None = None
    mtp_source = mtp_file
    from .compressed_tensors import capture_norm_repairs

    with capture_norm_repairs() as norm_receipt:
        if mtp_file.exists():
            contract = _mtp_contract_for_weight_keys(contract, _mtp_file_keys(mtp_file), config)
            mtp_weights = _load_mtp_weights(
                mtp_file,
                config,
                prequantized=contract.mtp_prequantized,
            )
        else:
            embedded_weight_map = _embedded_mtp_weight_map(model_path)
            contract = _mtp_contract_for_weight_keys(
                contract,
                tuple(embedded_weight_map),
                config,
            )
            mtp_weights = _load_embedded_mtp_weights(
                model_path,
                config,
                prequantized=contract.mtp_prequantized,
            )
            mtp_source = model_path / "model*.safetensors::embedded-mtp"
            if not mtp_weights:
                logger.warning("[MTP inject] MTP weights not found: %s", mtp_file)
                return False
    if contract.mtp_prequantized:
        contract = _contract_with_prequantized_tensor_geometry(contract, mtp_weights)
        contract = _contract_with_prequantized_module_specs(
            contract,
            mtp_weights,
            config,
        )

    tcfg = text_config(config)
    text_model = _text_model(model)
    args = getattr(text_model, "args", None)
    if not isinstance(args, TextModelArgs):
        args = TextModelArgs.from_dict(tcfg)

    fa_idx = args.full_attention_interval - 1

    class _MTPModule(nn.Module):
        def __init__(self, args: TextModelArgs, n_layers: int):
            super().__init__()
            self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
            self.layers = [DecoderLayer(args, layer_idx=fa_idx) for _ in range(n_layers)]
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    mtp = _MTPModule(args, n_layers)
    if contract.mtp_prequantized:
        _quantize_mtp_module(mtp, contract)
    mtp.load_weights(list(mtp_weights.items()), strict=False)
    if not contract.mtp_prequantized:
        _quantize_mtp_module(mtp, contract)
    mx.eval(mtp.parameters())

    text_model.mtp = mtp
    text_model._mtplx_hidden_variant = contract.hidden_variant
    text_model._mtplx_concat_order = contract.concat_order
    text_model._mtplx_mtp_quant_policy = contract.mtp_quant_policy
    # Which draft-head gains the load restored (compressed_tensors.
    # unshifted_mtp_norms): reported in /health and every request's log row.
    text_model._mtplx_draft_head_norm_checked = norm_receipt["checked"]
    text_model._mtplx_draft_head_norm_repairs = norm_receipt["repairs"]

    original_text_class = text_model.__class__

    class _MTPLXTextModel(original_text_class):
        # _mtp_core below calls the configured projection directly.
        _mtplx_uses_configured_draft_head = True

        def __call__(
            self,
            inputs,
            cache=None,
            return_hidden: bool = False,
            input_embeddings=None,
            hidden_variant: str | None = None,
            emit_logits: bool = True,
            logits_keep: int | None = None,
            taps: dict[int, mx.array] | None = None,
            **kwargs,
        ):
            """``taps`` maps layer indices to slots this forward fills with
            those layers' outputs (a block drafter reads them)."""

            from .kernels import token_embedding
            inner = self.model
            hidden_states = input_embeddings if input_embeddings is not None else token_embedding.lookup(inner.embed_tokens, inputs)
            if cache is None:
                cache = [None] * len(inner.layers)

            fa_mask = create_attention_mask(hidden_states, cache[inner.fa_idx])
            ssm_mask = create_ssm_mask(hidden_states, cache[inner.ssm_idx])
            checkpoint = prefill_yield_callback() if hidden_states.shape[1] >= 64 else None
            for layer_idx, (layer, layer_cache) in enumerate(zip(inner.layers, cache)):
                mask = ssm_mask if layer.is_linear else fa_mask
                hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
                if taps is not None and layer_idx in taps:
                    taps[layer_idx] = hidden_states
                if checkpoint is not None and (layer_idx + 1) % 2 == 0:
                    # Retain the solo prefill chunk, masks and reductions. Bound the amount of
                    # queued GPU work before giving the owner back to the other requests.
                    mx.eval(hidden_states)
                    checkpoint()

            pre_norm = hidden_states
            variant = hidden_variant or getattr(self, "_mtplx_hidden_variant", "post_norm")
            needs_post_norm = emit_logits or (return_hidden and variant != "pre_norm")
            post_norm = inner.norm(hidden_states) if needs_post_norm else None
            logits = None
            if emit_logits:
                logits_source = post_norm
                if logits_keep is not None:
                    keep = max(1, int(logits_keep))
                    logits_source = logits_source[:, -keep:, :]
                logits = (
                    inner.embed_tokens.as_linear(logits_source)
                    if self.args.tie_word_embeddings
                    else self.lm_head(logits_source)
                )
            if not return_hidden:
                return logits
            hidden = pre_norm if variant == "pre_norm" else post_norm
            return logits, hidden

        def _mixed_hidden(self, variant: str, *, previous, fc_hidden, pre_norm, post_norm, input_embeds):
            aliases = {
                "fc": fc_hidden,
                "pre_norm": pre_norm,
                "post_norm": post_norm,
                "embedding": input_embeds,
                "prev": previous,
            }
            if variant in aliases:
                return aliases[variant]

            # Experimental hidden repair syntax:
            #   mix:<left>:<right>:<alpha>
            # returns alpha * left + (1 - alpha) * right.
            # Alpha accepts decimal points or "p" as the decimal separator,
            # e.g. mix:pre_norm:prev:0p75.
            if variant.startswith("mix:"):
                parts = variant.split(":")
                if len(parts) != 4:
                    raise ValueError("mix variant must be mix:<left>:<right>:<alpha>")
                left_name, right_name, alpha_raw = parts[1], parts[2], parts[3]
                if left_name not in aliases or right_name not in aliases:
                    raise ValueError(
                        "mix variant sources must be one of "
                        "'fc', 'pre_norm', 'post_norm', 'embedding', or 'prev'"
                    )
                alpha = float(alpha_raw.replace("p", "."))
                if not 0.0 <= alpha <= 1.0:
                    raise ValueError("mix variant alpha must be in [0, 1]")
                return aliases[left_name] * alpha + aliases[right_name] * (1.0 - alpha)

            raise ValueError(
                "mtp_hidden_variant must be 'fc', 'pre_norm', 'post_norm', "
                "'embedding', 'prev', or mix:<left>:<right>:<alpha>"
            )

        def _mtp_full_attention_layer(self, layer, x, *, mask=None, cache=None, position_offset: int | None = None):
            dense = getattr(layer, "_mtplx_dense_mlp", None) if x.shape[1] == 1 else None
            if position_offset is None:
                if dense is not None:
                    attention = layer.self_attn(layer.input_layernorm(x), mask=mask, cache=cache)
                    h, normed = dense.post_norm(layer.post_attention_layernorm, x, attention, draft=True)
                    return dense.output(layer.mlp, h, normed, draft=True)
                return layer(x, mask=mask, cache=cache)
            if layer.is_linear:
                raise ValueError("explicit MTP position offsets require a full-attention MTP layer")

            attn = layer.self_attn
            normed = layer.input_layernorm(x)
            B, L, _ = normed.shape

            q_proj_output = attn.q_proj(normed)
            queries, gate = mx.split(
                q_proj_output.reshape(B, L, attn.num_attention_heads, -1),
                2,
                axis=-1,
            )
            gate = gate.reshape(B, L, -1)

            keys, values = attn.k_proj(normed), attn.v_proj(normed)
            queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
            keys = attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1)).transpose(
                0,
                2,
                1,
                3,
            )
            values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(
                0,
                2,
                1,
                3,
            )

            # An array offset is a compiled route's rotary origin (the draft
            # program's history offset plus an image request's delta): it
            # stays an array, so the trace reads it at call time.
            if isinstance(position_offset, mx.array):
                rope_at = position_offset
            else:
                rope_at = int(position_offset)
            queries = attn.rope(queries, offset=rope_at)
            keys = attn.rope(keys, offset=rope_at)
            paged_mtp_enabled = (
                os.environ.get("MTPLX_VLLM_METAL_PAGED_MTP_ATTN", "")
                .strip()
                .lower()
                in {"1", "true", "yes", "on"}
            )
            use_paged_mtp = bool(
                paged_mtp_enabled
                and cache is not None
                and int(L) == 1
                and hasattr(cache, "update_without_fetch")
                and hasattr(cache, "paged_attention")
            )
            if use_paged_mtp:
                # The paged primitive is causal-safe only for single-token MTP
                # draft/update calls. Multi-token committed-history appends keep
                # the stock SDPA path so each query cannot see future keys from
                # the same append chunk.
                cache.update_without_fetch(keys, values)
                output = cache.paged_attention(queries, scale=attn.scale)
                if output is None:
                    keys, values = cache.state
                    output = scaled_dot_product_attention(
                        queries,
                        keys,
                        values,
                        cache=cache,
                        scale=attn.scale,
                        mask=mask,
                    )
            else:
                if cache is not None:
                    keys, values = cache.update_and_fetch(keys, values)
                output = scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    cache=cache,
                    scale=attn.scale,
                    mask=mask,
                )
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            attention = attn.o_proj(output * mx.sigmoid(gate))
            if dense is not None:
                h, normed = dense.post_norm(layer.post_attention_layernorm, x, attention, draft=True)
                return dense.output(layer.mlp, h, normed, draft=True)
            h = x + attention
            from .kernels.expert_block import layer_output

            return layer_output(layer, h, layer.post_attention_layernorm(h), draft=True)

        def _mtp_core(
            self,
            hidden_states,
            next_token_ids,
            mtp_cache=None,
            concat_order=None,
            mtp_hidden_variant: str = "post_norm",
            position_offset: int | None = None,
            emit_logits: bool = True,
            input_embeddings=None,
            joined_inputs=None,
        ):
            # Vision prompts: the caller passes the same spliced embedding
            # rows the trunk prefill consumed, so the MTP history sees the
            # image content instead of raw image-pad embeddings (#103).
            from .kernels import draft_input_norms, token_embedding
            input_embeds = (
                input_embeddings
                if input_embeddings is not None
                else token_embedding.lookup(self.model.embed_tokens, next_token_ids)
            )

            order = concat_order or getattr(self, "_mtplx_concat_order", "embedding_hidden")
            joined = joined_inputs
            if joined is None:
                joined = draft_input_norms.output(self.mtp, input_embeds, hidden_states, order, streams=hidden_states.shape[0])
            if joined is None:
                joined = draft_input_norms.stock(self.mtp, input_embeds, hidden_states, order)
            x = self.mtp.fc(joined)
            if getattr(self, "_mtplx_compact_draft_weights", ()):
                from .kernels import launch_cuts
                launch_cuts.engaged("compact_draft_weights")
            fc_hidden = x
            num_draft_layers = len(self.mtp.layers)
            if mtp_cache:
                if len(mtp_cache) < num_draft_layers:
                    raise ValueError(
                        "MTP cache carries "
                        f"{len(mtp_cache)} entries for {num_draft_layers} draft "
                        "layers; rebuild it with make_mtp_cache()"
                    )
                layer_caches = mtp_cache
                if int(x.shape[1]) == 1:
                    # Inside the draft program's scope (an admitted request's
                    # eager steps, the program's check reference, a program
                    # arm's one-row replay), a one-row draft step attends over
                    # its history's whole buffer under a mask, as the program
                    # (and the compiled verify bank) does, so the two give the
                    # same bits (draft side only: the target's distribution
                    # never depends on the draft's arithmetic). Every other
                    # call, a history update included, keeps the stock step
                    # (a history update's written rows are projections taken
                    # before the attention, so they could not change anyway).
                    from .draft_program import capacity_views

                    layer_caches = capacity_views(layer_caches)
            else:
                layer_caches = [None] * num_draft_layers
            # All draft-layer caches advance in lockstep, so the mask derived
            # from the first layer's cache offset is valid for every layer.
            mask = create_attention_mask(x, layer_caches[0])
            for mtp_layer, layer_cache in zip(self.mtp.layers, layer_caches):
                x = self._mtp_full_attention_layer(
                    mtp_layer,
                    x,
                    mask=mask,
                    cache=layer_cache,
                    position_offset=position_offset,
                )
            pre_norm = x
            post_norm = self.mtp.norm(x)
            hidden = self._mixed_hidden(
                mtp_hidden_variant,
                previous=hidden_states,
                fc_hidden=fc_hidden,
                pre_norm=pre_norm,
                post_norm=post_norm,
                input_embeds=input_embeds,
            )
            if not emit_logits:
                return None, hidden
            draft_lm_head = getattr(self, "_mtplx_draft_lm_head", None)
            compact_head = getattr(self, "_mtplx_frspec_draft_head", None)
            if draft_lm_head is not None and draft_lm_head is compact_head:
                from .compact_vocab_guard import full_head as _guard_full_head

                if _guard_full_head():
                    # This request's text keeps falling outside the compact
                    # table (mtplx/compact_vocab_guard.py): propose from the
                    # full head the table was cut from. Same output domain.
                    draft_lm_head = getattr(self, "_mtplx_frspec_saved_head", None) or draft_lm_head
            logits = (
                draft_lm_head(post_norm)
                if draft_lm_head is not None
                else (
                    self.model.embed_tokens.as_linear(post_norm)
                    if self.args.tie_word_embeddings
                    else self.lm_head(post_norm)
                )
            )
            if draft_lm_head is not None and draft_lm_head is getattr(self, "_mtplx_frspec_draft_head", None):
                from .kernels import launch_cuts
                launch_cuts.engaged("compact_draft_vocabulary")
            return logits, hidden

        def mtp_forward(
            self,
            hidden_states,
            next_token_ids,
            cache=None,
            mtp_cache=None,
            concat_order=None,
            return_hidden: bool = False,
            mtp_hidden_variant: str = "post_norm",
            position_offset: int | None = None,
            joined_inputs=None,
        ):
            logits, hidden = self._mtp_core(
                hidden_states,
                next_token_ids,
                mtp_cache=mtp_cache,
                concat_order=concat_order,
                mtp_hidden_variant=mtp_hidden_variant,
                position_offset=position_offset,
                emit_logits=True,
                joined_inputs=joined_inputs,
            )
            if not return_hidden:
                return logits
            return logits, hidden

        def mtp_update_cache(
            self,
            hidden_states,
            next_token_ids,
            mtp_cache=None,
            concat_order=None,
            mtp_hidden_variant: str | None = None,
            position_offset: int | None = None,
            input_embeddings=None,
            joined_inputs=None,
        ):
            _logits, hidden = self._mtp_core(
                hidden_states,
                next_token_ids,
                mtp_cache=mtp_cache,
                concat_order=concat_order,
                mtp_hidden_variant=mtp_hidden_variant
                or getattr(self, "_mtplx_hidden_variant", "post_norm"),
                position_offset=position_offset,
                emit_logits=False,
                input_embeddings=input_embeddings,
                joined_inputs=joined_inputs,
            )
            return hidden

        def make_mtp_cache(self):
            return [KVCache() for _ in self.mtp.layers]

    text_model.__class__ = _MTPLXTextModel

    if hasattr(model, "language_model") and model.language_model is text_model:
        model.mtp = mtp
        original_outer_class = model.__class__

        class _MTPLXOuterModel(original_outer_class):
            def __call__(
                self,
                inputs,
                cache=None,
                return_hidden: bool = False,
                input_embeddings=None,
                hidden_variant: str | None = None,
                emit_logits: bool = True,
                logits_keep: int | None = None,
                **kwargs,
            ):
                return self.language_model(
                    inputs,
                    cache=cache,
                    return_hidden=return_hidden,
                    input_embeddings=input_embeddings,
                    hidden_variant=hidden_variant,
                    emit_logits=emit_logits,
                    logits_keep=logits_keep,
                    **kwargs,
                )

            def mtp_forward(self, *args, **kwargs):
                return self.language_model.mtp_forward(*args, **kwargs)

            def mtp_update_cache(self, *args, **kwargs):
                return self.language_model.mtp_update_cache(*args, **kwargs)

            def make_mtp_cache(self):
                return self.language_model.make_mtp_cache()

        model.__class__ = _MTPLXOuterModel

    logger.info("[MTP inject] Loaded %d tensors from %s", len(mtp_weights), mtp_source)
    return True


def validate_mtp_support(model: Any) -> bool:
    text_model = _text_model(model)
    if getattr(text_model, "mtp", None) is None:
        return False
    if not getattr(text_model.mtp, "layers", None):
        return False
    try:
        call_sig = inspect.signature(type(text_model).__call__)
    except Exception:
        return False
    return (
        "return_hidden" in call_sig.parameters
        and callable(getattr(text_model, "mtp_forward", None))
        and callable(getattr(text_model, "make_mtp_cache", None))
    )
