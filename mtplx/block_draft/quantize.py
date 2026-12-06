"""Quantization helpers for MTPLX block drafters.

Quantizes the drafter's linear backbone projections (``fc``, attention
``q/k/v/o_proj``, and feed-forward ``gate/up/down_proj``) to affine 2-bit,
3-bit, 4-bit, or 8-bit weights while keeping norms, embeddings,
gated-convolution weights, code-bridge tables, small non-divisible linears,
and (by default) pairwise selector projections in high precision.

Optional block-Hadamard-32 (``MTPLX_BLOCK_DRAFTER_H32=1``) applies an exact
orthonormal 32-point Walsh-Hadamard butterfly to weights before quantization
and to activations before the quantized matmul, spreading channel outliers
across each 32-element block to preserve draft acceptance at 2-bit and 3-bit.
"""

from __future__ import annotations

import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

QUANT_BITS_ENV = "MTPLX_BLOCK_DRAFTER_BITS"
QUANT_GROUP_SIZE_ENV = "MTPLX_BLOCK_DRAFTER_GROUP_SIZE"
QUANT_H32_ENV = "MTPLX_BLOCK_DRAFTER_H32"
SUPPORTED_QUANT_BITS: tuple[int, ...] = (2, 3, 4, 8)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)
HADAMARD_BLOCK_SIZE: int = 32

_INV_SQRT_32: float = 1.0 / math.sqrt(32.0)
_DISABLE_TOKENS = frozenset({"0", "16", "off", "none", "false", "no", "bf16", "fp16", "fp32"})
_ENABLE_TOKENS = frozenset({"1", "on", "true", "yes"})
_EXCLUDED_PATH_PARTS = ("attention_conv", "mlp_conv", "bridge")


def fwht_block32(x: mx.array) -> mx.array:
    """Apply a normalized 32-point Walsh-Hadamard butterfly along the last axis.

    Pure-MLX, orthonormal, and self-inverse (``fwht_block32(fwht_block32(x))``
    recovers ``x`` up to floating-point rounding). Accumulates the 5 butterfly
    stages in ``float32`` to prevent ``float16``/``bfloat16`` intermediate
    cancellation or overflow, then returns in ``x.dtype``.
    """

    k = int(x.shape[-1])
    if k == 0 or (k % HADAMARD_BLOCK_SIZE) != 0:
        raise ValueError(
            f"fwht_block32 requires last dimension divisible by {HADAMARD_BLOCK_SIZE}, got {k}"
        )
    orig_dtype = x.dtype
    lead = x.shape[:-1]
    n_blocks = k // HADAMARD_BLOCK_SIZE
    y = x.astype(mx.float32).reshape(*lead, n_blocks, HADAMARD_BLOCK_SIZE)
    for stage in range(5):
        stride = 1 << stage
        pairs = HADAMARD_BLOCK_SIZE // (2 * stride)
        y = y.reshape(*lead, n_blocks, pairs, 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = mx.stack([a + b, a - b], axis=-2)
    y = y.reshape(*lead, k) * mx.array(_INV_SQRT_32, dtype=mx.float32)
    return y if orig_dtype == mx.float32 else y.astype(orig_dtype)


class Had32QuantizedLinear(nn.Module):
    """Affine quantized linear layer with block-Hadamard-32 input pre-rotation.

    Intentionally does NOT subclass ``nn.QuantizedLinear`` so runtime projection
    fusion or direct ``mx.quantized_matmul`` helpers that inspect
    ``isinstance(mod, nn.QuantizedLinear)`` cannot bypass the input rotation.
    Parameter names (``weight``, ``scales``, ``biases``, optional ``bias``)
    match ``nn.QuantizedLinear`` directly for clean serialization and pinning.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        bias: bool = False,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        in_d = int(input_dims)
        out_d = int(output_dims)
        gs = int(group_size)
        b = int(bits)
        if b not in SUPPORTED_QUANT_BITS:
            raise ValueError(
                f"unsupported block drafter quantization bits={b}; "
                f"expected one of {SUPPORTED_QUANT_BITS}"
            )
        if gs not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"unsupported block drafter quantization group_size={gs}; "
                f"expected one of {SUPPORTED_GROUP_SIZES}"
            )
        if in_d < gs or (in_d % gs) != 0 or (in_d % HADAMARD_BLOCK_SIZE) != 0:
            raise ValueError(
                f"Had32QuantizedLinear requires input_dims ({in_d}) >= group_size ({gs}) "
                f"and divisible by both {gs} and {HADAMARD_BLOCK_SIZE}"
            )
        self.input_dims = in_d
        self.output_dims = out_d
        self.group_size = gs
        self.bits = b
        self.mode = str(mode)
        self.hadamard_block_size = HADAMARD_BLOCK_SIZE

        packed_cols = (in_d * b) // 32
        n_groups = in_d // gs
        self.weight = mx.zeros((out_d, packed_cols), dtype=mx.uint32)
        self.scales = mx.zeros((out_d, n_groups), dtype=dtype)
        self.biases = mx.zeros((out_d, n_groups), dtype=dtype)
        if bias:
            self.bias = mx.zeros((out_d,), dtype=dtype)
        self.freeze()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
    ) -> "Had32QuantizedLinear":
        weight = linear.weight
        out_d, in_d = int(weight.shape[0]), int(weight.shape[1])
        has_bias = "bias" in linear
        mod = cls(
            in_d,
            out_d,
            bias=has_bias,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=weight.dtype,
        )
        rotated = fwht_block32(weight)
        q_w, q_s, q_b = mx.quantize(
            rotated, group_size=int(group_size), bits=int(bits), mode=str(mode)
        )
        mod.weight = q_w
        mod.scales = q_s
        mod.biases = q_b
        if has_bias:
            mod.bias = linear.bias
        mod.freeze()
        return mod

    def __call__(self, x: mx.array) -> mx.array:
        x_rot = fwht_block32(x)
        if x_rot.dtype != self.scales.dtype and self.scales.dtype in (
            mx.float16,
            mx.bfloat16,
            mx.float32,
        ):
            x_rot = x_rot.astype(self.scales.dtype)
        out = mx.quantized_matmul(
            x_rot,
            self.weight,
            self.scales,
            getattr(self, "biases", None),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        if "bias" in self:
            out = out + self.bias
        return out


def resolve_quant_bits(
    quant_bits: int | None = None,
    *,
    default_bits: int | None = None,
    respect_env: bool = True,
) -> int | None:
    """Resolve effective quantization bit-width (``2``, ``3``, ``4``, ``8``, or ``None``)."""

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
                    f"invalid {QUANT_BITS_ENV}={raw!r}; expected one of "
                    f"{SUPPORTED_QUANT_BITS}, 0, or 16"
                ) from exc
            return _normalize_bits(parsed)
    if default_bits is not None:
        return _normalize_bits(default_bits)
    return None


def resolve_quant_group_size(
    group_size: int | None = None,
    *,
    default_group_size: int = 64,
    respect_env: bool = True,
) -> int:
    """Resolve effective affine quantization group size (``32``, ``64``, or ``128``)."""

    if group_size is not None:
        gs = int(group_size)
    elif respect_env and (raw := os.environ.get(QUANT_GROUP_SIZE_ENV, "").strip()):
        try:
            gs = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"invalid {QUANT_GROUP_SIZE_ENV}={raw!r}; expected one of {SUPPORTED_GROUP_SIZES}"
            ) from exc
    else:
        gs = int(default_group_size)
    if gs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"unsupported block drafter quantization group_size={gs}; "
            f"expected one of {SUPPORTED_GROUP_SIZES}"
        )
    return gs


def resolve_hadamard_h32(
    hadamard_h32: bool | None = None,
    *,
    default: bool = False,
    respect_env: bool = True,
) -> bool:
    """Resolve whether input block-Hadamard-32 pre-rotation is active."""

    if hadamard_h32 is not None:
        return bool(hadamard_h32)
    if respect_env:
        raw = os.environ.get(QUANT_H32_ENV, "").strip().lower()
        if raw:
            if raw in _ENABLE_TOKENS:
                return True
            if raw in _DISABLE_TOKENS:
                return False
            raise ValueError(
                f"invalid {QUANT_H32_ENV}={raw!r}; expected 1/0/true/false"
            )
    return bool(default)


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

    if not isinstance(module, nn.Linear) or isinstance(
        module, (nn.QuantizedLinear, Had32QuantizedLinear)
    ):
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


def _apply_h32_quantization(
    drafter: nn.Module,
    *,
    group_size: int,
    bits: int,
    mode: str,
    predicate: Any,
    materialize_weights: bool,
) -> None:
    replacements: list[tuple[str, nn.Module]] = []
    for path, module in drafter.named_modules():
        if not path:
            continue
        if predicate(path, module):
            assert isinstance(module, nn.Linear)
            if materialize_weights:
                q_mod = Had32QuantizedLinear.from_linear(
                    module, group_size=group_size, bits=bits, mode=mode
                )
            else:
                out_d, in_d = int(module.weight.shape[0]), int(module.weight.shape[1])
                q_mod = Had32QuantizedLinear(
                    in_d,
                    out_d,
                    bias=("bias" in module),
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                    dtype=module.weight.dtype,
                )
            replacements.append((path, q_mod))
    if replacements:
        drafter.update_modules(tree_unflatten(replacements))


def quantize_block_drafter(
    drafter: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_selector: bool = False,
    hadamard_h32: bool | None = None,
) -> Any:
    """Quantize a ``BlockDrafter``'s linear backbone projections in place using affine quantization.

    Supports ``bits in (2, 3, 4, 8)`` (or ``0``/``16`` for no-op high precision)
    and ``group_size in (32, 64, 128)``. Keeps RMSNorms, embeddings,
    ``attention_conv``/``mlp_conv`` gated-convolution weights, code-bridge
    weights/codebooks, small non-divisible linears, and (unless
    ``quantize_selector=True``) selector projections in high precision.

    When ``hadamard_h32=True`` (or ``MTPLX_BLOCK_DRAFTER_H32=1`` when
    ``hadamard_h32 is None``), replaces eligible linear projections with
    :class:`Had32QuantizedLinear` using orthonormal 32-point Walsh-Hadamard
    pre-rotation to preserve acceptance at 2-bit and 3-bit.
    """

    effective_bits = _normalize_bits(bits)
    if effective_bits is None:
        return drafter
    gs = resolve_quant_group_size(group_size, respect_env=False)
    use_h32 = resolve_hadamard_h32(hadamard_h32, default=False, respect_env=True)

    def predicate(path: str, module: nn.Module) -> bool:
        return should_quantize_drafter_module(
            path,
            module,
            group_size=gs,
            quantize_selector=quantize_selector,
        )

    if use_h32:
        _apply_h32_quantization(
            drafter,
            group_size=gs,
            bits=effective_bits,
            mode="affine",
            predicate=predicate,
            materialize_weights=True,
        )
    else:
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
                "hadamard_h32": bool(info["hadamard_h32"]),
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
    """Convert matching modules to quantized linear layers before loading a pre-quantized checkpoint."""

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
    use_h32 = False
    if isinstance(raw_quant, dict):
        if raw_quant.get("bits") is not None:
            bits = int(raw_quant["bits"])
        if raw_quant.get("group_size") is not None:
            group_size = int(raw_quant["group_size"])
        if raw_quant.get("mode"):
            mode = str(raw_quant["mode"])
        use_h32 = bool(raw_quant.get("hadamard_h32", False))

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
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"unsupported pre-quantized drafter group_size={group_size}")

    def predicate(path: str, module: nn.Module) -> bool:
        if not isinstance(module, nn.Linear) or isinstance(
            module, (nn.QuantizedLinear, Had32QuantizedLinear)
        ):
            return False
        if scale_paths:
            return path in scale_paths
        return should_quantize_drafter_module(path, module, group_size=group_size)

    if use_h32:
        _apply_h32_quantization(
            drafter,
            group_size=group_size,
            bits=bits,
            mode=mode,
            predicate=predicate,
            materialize_weights=False,
        )
    else:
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
        "hadamard_h32": bool(info["hadamard_h32"]),
        "quantized_modules": int(info["quantized_modules"]),
    }
    object.__setattr__(drafter, "_mtplx_quantization", meta)
    return meta


def drafter_quantization_info(drafter: nn.Module) -> dict[str, Any] | None:
    """Return quantization summary for ``drafter``, or ``None`` if unquantized."""

    quantized = [
        mod
        for _, mod in drafter.named_modules()
        if isinstance(mod, (nn.QuantizedLinear, Had32QuantizedLinear))
    ]
    if not quantized:
        return None
    first = quantized[0]
    has_h32 = any(isinstance(mod, Had32QuantizedLinear) for mod in quantized)
    return {
        "bits": int(first.bits),
        "group_size": int(first.group_size),
        "mode": str(getattr(first, "mode", "affine")),
        "hadamard_h32": bool(has_h32),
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
    "HADAMARD_BLOCK_SIZE",
    "Had32QuantizedLinear",
    "QUANT_BITS_ENV",
    "QUANT_GROUP_SIZE_ENV",
    "QUANT_H32_ENV",
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_QUANT_BITS",
    "drafter_parameter_bytes",
    "drafter_quantization_info",
    "fwht_block32",
    "prepare_prequantized_drafter",
    "quantize_block_drafter",
    "resolve_hadamard_h32",
    "resolve_quant_bits",
    "resolve_quant_group_size",
    "should_quantize_drafter_module",
]
