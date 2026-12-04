"""Quantization helpers for MTPLX block drafters.

Quantizes the drafter's linear backbone projections (``fc``, attention
``q/k/v/o_proj``, and feed-forward ``gate/up/down_proj``) to affine 4-bit or
8-bit weights while keeping norms, gated-convolution weights, code-bridge
tables, and (by default) pairwise selector projections in high precision.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

QUANT_BITS_ENV = "MTPLX_BLOCK_DRAFTER_BITS"
SUPPORTED_QUANT_BITS: tuple[int, ...] = (4, 8)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)

_DISABLE_TOKENS = frozenset({"0", "16", "off", "none", "false", "no", "bf16", "fp16", "fp32"})
_EXCLUDED_PATH_PARTS = ("attention_conv", "mlp_conv", "bridge")


def resolve_quant_bits(
    quant_bits: int | None = None,
    *,
    default_bits: int | None = None,
    respect_env: bool = True,
) -> int | None:
    """Resolve effective quantization bit-width (``4``, ``8``, or ``None`` for high precision)."""

    if quant_bits is not None:
        return _normalize_bits(quant_bits)
    if respect_env:
        raw = os.environ.get(QUANT_BITS_ENV, "").strip().lower()
        if raw:
            if raw in _DISABLE_TOKENS:
                return None
            try:
                parsed = int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"invalid {QUANT_BITS_ENV}={raw!r}; expected 4, 8, 0, or 16"
                ) from exc
            return _normalize_bits(parsed)
    if default_bits is not None:
        return _normalize_bits(default_bits)
    return None


def _normalize_bits(bits: int) -> int | None:
    value = int(bits)
    if value in (0, 16):
        return None
    if value not in SUPPORTED_QUANT_BITS:
        raise ValueError(
            f"unsupported block drafter quantization bits={value}; "
            f"expected one of {SUPPORTED_QUANT_BITS} (or 0/16 to keep high precision)"
        )
    return value


def should_quantize_drafter_module(
    path: str,
    module: nn.Module,
    *,
    group_size: int = 64,
    quantize_selector: bool = False,
) -> bool:
    """True when ``module`` at ``path`` is an eligible drafter ``nn.Linear`` projection."""

    if not isinstance(module, nn.Linear) or isinstance(module, nn.QuantizedLinear):
        return False
    if any(part in path for part in _EXCLUDED_PATH_PARTS):
        return False
    is_backbone = path == "fc" or ".self_attn." in path or ".mlp." in path
    is_selector = path.startswith("selector.") or path == "selector"
    if not is_backbone and not (quantize_selector and is_selector):
        return False
    weight = getattr(module, "weight", None)
    if not isinstance(weight, mx.array) or weight.ndim != 2:
        return False
    in_features = int(weight.shape[1])
    if in_features < group_size or (in_features % group_size) != 0:
        return False
    return True


def quantize_block_drafter(
    drafter: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_selector: bool = False,
) -> Any:
    """Quantize a ``BlockDrafter``'s linear backbone projections in place using affine ``nn.quantize``.

    Keeps RMSNorms, ``attention_conv``/``mlp_conv`` gated-convolution weights,
    code-bridge weights/codebooks, and (unless ``quantize_selector=True``)
    selector projections in high precision. Projections whose input width is not
    divisible by ``group_size`` are left unquantized.
    """

    effective_bits = _normalize_bits(bits)
    if effective_bits is None:
        return drafter
    gs = int(group_size)
    if gs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"unsupported block drafter quantization group_size={gs}; "
            f"expected one of {SUPPORTED_GROUP_SIZES}"
        )

    def predicate(path: str, module: nn.Module) -> bool:
        return should_quantize_drafter_module(
            path,
            module,
            group_size=gs,
            quantize_selector=quantize_selector,
        )

    nn.quantize(
        drafter,
        group_size=gs,
        bits=effective_bits,
        mode="affine",
        class_predicate=predicate,
    )
    params = [v for _, v in tree_flatten(drafter.parameters()) if isinstance(v, mx.array)]
    if params:
        mx.eval(*params)

    info = drafter_quantization_info(drafter)
    if info is not None:
        object.__setattr__(
            drafter,
            "_mtplx_quantization",
            {
                "bits": int(info["bits"]),
                "group_size": int(info["group_size"]),
                "mode": str(info["mode"]),
                "quantize_selector": bool(quantize_selector),
                "quantized_modules": int(info["quantized_modules"]),
            },
        )
    return drafter


def prepare_prequantized_drafter(
    drafter: nn.Module,
    config: dict[str, Any],
    named_tensors: dict[str, mx.array],
) -> dict[str, Any] | None:
    """Convert matching modules to ``nn.QuantizedLinear`` before loading a pre-quantized checkpoint."""

    scale_paths = {
        name[: -len(".scales")]
        for name in named_tensors
        if name.endswith(".scales")
    }
    raw_quant = config.get("quantization") or config.get("quantization_config")
    if not scale_paths and not isinstance(raw_quant, dict):
        return None

    bits: int | None = None
    group_size: int | None = None
    mode = "affine"
    if isinstance(raw_quant, dict):
        if raw_quant.get("bits") is not None:
            bits = int(raw_quant["bits"])
        if raw_quant.get("group_size") is not None:
            group_size = int(raw_quant["group_size"])
        if raw_quant.get("mode"):
            mode = str(raw_quant["mode"])

    if (bits is None or group_size is None) and scale_paths:
        modules = dict(drafter.named_modules())
        for path in sorted(scale_paths):
            mod = modules.get(path)
            w_loaded = named_tensors.get(f"{path}.weight")
            s_loaded = named_tensors.get(f"{path}.scales")
            if (
                isinstance(mod, nn.Linear)
                and isinstance(w_loaded, mx.array)
                and isinstance(s_loaded, mx.array)
                and w_loaded.ndim == 2
                and s_loaded.ndim == 2
            ):
                in_features = int(mod.weight.shape[1])
                n_groups = int(s_loaded.shape[1])
                packed_cols = int(w_loaded.shape[1])
                if n_groups > 0 and in_features % n_groups == 0 and group_size is None:
                    group_size = in_features // n_groups
                if in_features > 0 and (packed_cols * 32) % in_features == 0 and bits is None:
                    bits = (packed_cols * 32) // in_features
                if bits is not None and group_size is not None:
                    break

    bits = 4 if bits is None else int(bits)
    group_size = 64 if group_size is None else int(group_size)
    if bits not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"unsupported pre-quantized drafter bits={bits}")

    def predicate(path: str, module: nn.Module) -> bool:
        if not isinstance(module, nn.Linear) or isinstance(module, nn.QuantizedLinear):
            return False
        if scale_paths:
            return path in scale_paths
        return should_quantize_drafter_module(path, module, group_size=group_size)

    nn.quantize(
        drafter,
        group_size=group_size,
        bits=bits,
        mode=mode,
        class_predicate=predicate,
    )
    info = drafter_quantization_info(drafter)
    if info is None:
        return None
    meta = {
        "bits": int(info["bits"]),
        "group_size": int(info["group_size"]),
        "mode": str(info["mode"]),
        "quantized_modules": int(info["quantized_modules"]),
    }
    object.__setattr__(drafter, "_mtplx_quantization", meta)
    return meta


def drafter_quantization_info(drafter: nn.Module) -> dict[str, Any] | None:
    """Return quantization summary for ``drafter``, or ``None`` if unquantized."""

    quantized = [
        mod
        for _, mod in drafter.named_modules()
        if isinstance(mod, nn.QuantizedLinear)
    ]
    if not quantized:
        return None
    first = quantized[0]
    return {
        "bits": int(first.bits),
        "group_size": int(first.group_size),
        "mode": str(getattr(first, "mode", "affine")),
        "quantized_modules": len(quantized),
    }


def drafter_parameter_bytes(drafter: nn.Module) -> int:
    """Total live byte footprint of all parameters in ``drafter``."""

    total = 0
    seen: set[int] = set()
    for _, value in tree_flatten(drafter.parameters()):
        if isinstance(value, mx.array) and id(value) not in seen:
            seen.add(id(value))
            total += int(value.nbytes)
    return total


__all__ = [
    "QUANT_BITS_ENV",
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_QUANT_BITS",
    "drafter_parameter_bytes",
    "drafter_quantization_info",
    "prepare_prequantized_drafter",
    "quantize_block_drafter",
    "resolve_quant_bits",
    "should_quantize_drafter_module",
]
