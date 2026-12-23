# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Small-M quantized vector-matrix probes for VerifyCore.

This module intentionally starts narrow: affine int4, M=3, row-contiguous
inputs, and the Qwen3.6 MLP/GDN dimensions that MLX routes through qmv.
The goal is to test whether reusing dequantized weight loads across the three
verify rows can beat stock ``mx.quantized_matmul`` before committing to an MLX
fork.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


def is_multi3_qmv4_eligible(module: Any) -> bool:
    """Return whether a QuantizedLinear can use the experimental M=3 qmv path."""
    if not isinstance(module, nn.QuantizedLinear):
        return False
    if int(getattr(module, "bits", 0) or 0) != 4:
        return False
    if int(getattr(module, "group_size", 0) or 0) not in {32, 64, 128}:
        return False
    if str(getattr(module, "mode", "affine")) != "affine":
        return False
    if getattr(module, "biases", None) is None:
        return False
    k = int(module.weight.shape[1]) * 8
    n = int(module.weight.shape[0])
    return k % 512 == 0 and n % 8 == 0


def is_smalln_pair_qmv4_eligible(left: Any, right: Any) -> bool:
    """Return whether two tiny-N affine int4 linears can use the pair kernel."""
    if not (isinstance(left, nn.QuantizedLinear) and isinstance(right, nn.QuantizedLinear)):
        return False
    if int(getattr(left, "bits", 0) or 0) != 4 or int(getattr(right, "bits", 0) or 0) != 4:
        return False
    if int(getattr(left, "group_size", 0) or 0) != int(getattr(right, "group_size", 0) or 0):
        return False
    if int(getattr(left, "group_size", 0) or 0) not in {32, 64, 128}:
        return False
    if str(getattr(left, "mode", "affine")) != "affine" or str(getattr(right, "mode", "affine")) != "affine":
        return False
    if getattr(left, "biases", None) is None or getattr(right, "biases", None) is None:
        return False
    if left.weight.shape != right.weight.shape or left.scales.shape != right.scales.shape:
        return False
    k = int(left.weight.shape[1]) * 8
    n = int(left.weight.shape[0])
    return k % 512 == 0 and n == 48


@lru_cache(maxsize=None)
def _multi3_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_multi3_qmv4_kernel.header"]

    source = _METAL["_multi3_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_multi3_qmv4_v2_gs{group_size}_{dtype_tag}",
        input_names=["x", "w", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
        header=header,
    )


def multi3_qmv4_matmul(
    x: mx.array,
    module: nn.QuantizedLinear,
) -> mx.array:
    """Compute ``x @ module.weight.T`` with an experimental M=3 qmv kernel.

    Falls back to the module for unsupported shapes so callers can wire it into
    probes without risking invalid runtime behavior.
    """
    if not is_multi3_qmv4_eligible(module):
        return module(x)
    if len(x.shape) < 2 or int(x.shape[-2]) != 3:
        return module(x)
    if x.dtype not in (mx.bfloat16, mx.float16):
        return module(x)
    if module.scales.dtype != x.dtype or module.biases.dtype != x.dtype:
        return module(x)

    k = int(x.shape[-1])
    n = int(module.weight.shape[0])
    if k != int(module.weight.shape[1]) * 8 or k % 512 != 0 or n % 8 != 0:
        return module(x)

    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return module(x)

    x2 = mx.contiguous(x.reshape(3, k))
    kernel = _multi3_qmv4_kernel(int(module.group_size), x.dtype)
    (y,) = kernel(
        inputs=[x2, module.weight, module.scales, module.biases, k, n],
        template=[("T", x.dtype), ("GS", int(module.group_size))],
        grid=(32, 2 * (n // 8), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(3, n)],
        output_dtypes=[x.dtype],
    )
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*leading, 3, n)


@lru_cache(maxsize=None)
def _smalln_pair_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_smalln_pair_qmv4_kernel.header"]
    source = _METAL["_smalln_pair_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_smalln_pair_qmv4_gs{group_size}_{dtype_tag}",
        input_names=[
            "x",
            "w_left",
            "scales_left",
            "biases_left",
            "w_right",
            "scales_right",
            "biases_right",
            "K_size",
            "N_size",
        ],
        output_names=["y_left", "y_right"],
        source=source,
        header=header,
    )


def smalln_pair_qmv4_matmul(
    x: mx.array,
    left_module: nn.QuantizedLinear,
    right_module: nn.QuantizedLinear,
) -> tuple[mx.array, mx.array]:
    """Compute a pair of tiny-N int4 projections for M=4 verify tensors."""
    if not is_smalln_pair_qmv4_eligible(left_module, right_module):
        return left_module(x), right_module(x)
    if len(x.shape) < 2 or int(x.shape[-2]) != 4:
        return left_module(x), right_module(x)
    if x.dtype not in (mx.bfloat16, mx.float16):
        return left_module(x), right_module(x)
    if (
        left_module.scales.dtype != x.dtype
        or left_module.biases.dtype != x.dtype
        or right_module.scales.dtype != x.dtype
        or right_module.biases.dtype != x.dtype
    ):
        return left_module(x), right_module(x)

    k = int(x.shape[-1])
    n = int(left_module.weight.shape[0])
    if k != int(left_module.weight.shape[1]) * 8 or k % 512 != 0 or n != 48:
        return left_module(x), right_module(x)

    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return left_module(x), right_module(x)

    x2 = mx.contiguous(x.reshape(4, k))
    kernel = _smalln_pair_qmv4_kernel(int(left_module.group_size), x.dtype)
    y_left, y_right = kernel(
        inputs=[
            x2,
            left_module.weight,
            left_module.scales,
            left_module.biases,
            right_module.weight,
            right_module.scales,
            right_module.biases,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(left_module.group_size))],
        grid=(32, 2 * n, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(4, n), (4, n)],
        output_dtypes=[x.dtype, x.dtype],
    )
    if "bias" in left_module:
        y_left = y_left + left_module["bias"]
    if "bias" in right_module:
        y_right = y_right + right_module["bias"]
    return y_left.reshape(*leading, 4, n), y_right.reshape(*leading, 4, n)


@lru_cache(maxsize=None)
def _multi3_dual_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_multi3_dual_qmv4_kernel.header"]
    source = _METAL["_multi3_dual_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_multi3_dual_qmv4_gs{group_size}_{dtype_tag}",
        input_names=[
            "x",
            "w_gate",
            "scales_gate",
            "biases_gate",
            "w_up",
            "scales_up",
            "biases_up",
            "K_size",
            "N_size",
        ],
        output_names=["y_gate", "y_up"],
        source=source,
        header=header,
    )


def multi3_dual_qmv4_matmul(
    x: mx.array,
    gate_module: nn.QuantizedLinear,
    up_module: nn.QuantizedLinear,
) -> tuple[mx.array, mx.array]:
    """Compute MLP gate/up projections together for M=3 VerifyCore probes."""
    if not (is_multi3_qmv4_eligible(gate_module) and is_multi3_qmv4_eligible(up_module)):
        return gate_module(x), up_module(x)
    if gate_module.weight.shape != up_module.weight.shape:
        return gate_module(x), up_module(x)
    if gate_module.scales.shape != up_module.scales.shape:
        return gate_module(x), up_module(x)
    if int(gate_module.group_size) != int(up_module.group_size):
        return gate_module(x), up_module(x)
    if len(x.shape) < 2 or int(x.shape[-2]) != 3:
        return gate_module(x), up_module(x)
    if x.dtype not in (mx.bfloat16, mx.float16):
        return gate_module(x), up_module(x)
    if (
        gate_module.scales.dtype != x.dtype
        or gate_module.biases.dtype != x.dtype
        or up_module.scales.dtype != x.dtype
        or up_module.biases.dtype != x.dtype
    ):
        return gate_module(x), up_module(x)

    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    if k != int(gate_module.weight.shape[1]) * 8 or k % 512 != 0 or n % 8 != 0:
        return gate_module(x), up_module(x)

    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return gate_module(x), up_module(x)

    x2 = mx.contiguous(x.reshape(3, k))
    kernel = _multi3_dual_qmv4_kernel(int(gate_module.group_size), x.dtype)
    y_gate, y_up = kernel(
        inputs=[
            x2,
            gate_module.weight,
            gate_module.scales,
            gate_module.biases,
            up_module.weight,
            up_module.scales,
            up_module.biases,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(gate_module.group_size))],
        grid=(32, 2 * (n // 8), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(3, n), (3, n)],
        output_dtypes=[x.dtype, x.dtype],
    )
    if "bias" in gate_module:
        y_gate = y_gate + gate_module["bias"]
    if "bias" in up_module:
        y_up = y_up + up_module["bias"]
    return y_gate.reshape(*leading, 3, n), y_up.reshape(*leading, 3, n)


@lru_cache(maxsize=None)
def _multi3_parallel_dual_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_multi3_parallel_dual_qmv4_kernel.header"]

    source = _METAL["_multi3_parallel_dual_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_multi3_parallel_dual_qmv4_gs{group_size}_{dtype_tag}",
        input_names=[
            "x",
            "w_gate",
            "scales_gate",
            "biases_gate",
            "w_up",
            "scales_up",
            "biases_up",
            "K_size",
            "N_size",
        ],
        output_names=["y_gate", "y_up"],
        source=source,
        header=header,
    )


def multi3_parallel_dual_qmv4_matmul(
    x: mx.array,
    gate_module: nn.QuantizedLinear,
    up_module: nn.QuantizedLinear,
) -> tuple[mx.array, mx.array]:
    """Compute MLP gate/up with one dispatch and parallel simdgroup halves."""
    if not (is_multi3_qmv4_eligible(gate_module) and is_multi3_qmv4_eligible(up_module)):
        return gate_module(x), up_module(x)
    if gate_module.weight.shape != up_module.weight.shape:
        return gate_module(x), up_module(x)
    if gate_module.scales.shape != up_module.scales.shape:
        return gate_module(x), up_module(x)
    if int(gate_module.group_size) != int(up_module.group_size):
        return gate_module(x), up_module(x)
    if len(x.shape) < 2 or int(x.shape[-2]) != 3:
        return gate_module(x), up_module(x)
    if x.dtype not in (mx.bfloat16, mx.float16):
        return gate_module(x), up_module(x)
    if (
        gate_module.scales.dtype != x.dtype
        or gate_module.biases.dtype != x.dtype
        or up_module.scales.dtype != x.dtype
        or up_module.biases.dtype != x.dtype
    ):
        return gate_module(x), up_module(x)

    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    if k != int(gate_module.weight.shape[1]) * 8 or k % 512 != 0 or n % 8 != 0:
        return gate_module(x), up_module(x)

    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return gate_module(x), up_module(x)

    x2 = mx.contiguous(x.reshape(3, k))
    kernel = _multi3_parallel_dual_qmv4_kernel(int(gate_module.group_size), x.dtype)
    y_gate, y_up = kernel(
        inputs=[
            x2,
            gate_module.weight,
            gate_module.scales,
            gate_module.biases,
            up_module.weight,
            up_module.scales,
            up_module.biases,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(gate_module.group_size))],
        grid=(32, 4 * (n // 8), 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(3, n), (3, n)],
        output_dtypes=[x.dtype, x.dtype],
    )
    if "bias" in gate_module:
        y_gate = y_gate + gate_module["bias"]
    if "bias" in up_module:
        y_up = y_up + up_module["bias"]
    return y_gate.reshape(*leading, 3, n), y_up.reshape(*leading, 3, n)


@lru_cache(maxsize=None)
def _multi3_swiglu_down_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_multi3_swiglu_down_qmv4_kernel.header"]

    source = _METAL["_multi3_swiglu_down_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_multi3_swiglu_down_qmv4_gs{group_size}_{dtype_tag}",
        input_names=["gate", "up", "w", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
        header=header,
    )


def multi3_swiglu_down_qmv4_matmul(
    gate: mx.array,
    up: mx.array,
    module: nn.QuantizedLinear,
) -> mx.array:
    """Compute ``module(nn.silu(gate) * up)`` with fused activation input."""
    def fallback() -> mx.array:
        return module(nn.silu(gate) * up)
    if gate.shape != up.shape:
        return fallback()
    if not is_multi3_qmv4_eligible(module):
        return fallback()
    if len(gate.shape) < 2 or int(gate.shape[-2]) != 3:
        return fallback()
    if gate.dtype not in (mx.bfloat16, mx.float16) or up.dtype != gate.dtype:
        return fallback()
    if module.scales.dtype != gate.dtype or module.biases.dtype != gate.dtype:
        return fallback()

    k = int(gate.shape[-1])
    n = int(module.weight.shape[0])
    if k != int(module.weight.shape[1]) * 8 or k % 512 != 0 or n % 8 != 0:
        return fallback()

    leading = gate.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return fallback()

    gate2 = mx.contiguous(gate.reshape(3, k))
    up2 = mx.contiguous(up.reshape(3, k))
    kernel = _multi3_swiglu_down_qmv4_kernel(int(module.group_size), gate.dtype)
    (y,) = kernel(
        inputs=[gate2, up2, module.weight, module.scales, module.biases, k, n],
        template=[("T", gate.dtype), ("GS", int(module.group_size))],
        grid=(32, 2 * (n // 8), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(3, n)],
        output_dtypes=[gate.dtype],
    )
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*leading, 3, n)


@lru_cache(maxsize=None)
def _stocklike_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_stocklike_qmv4_kernel.header"]

    source = _METAL["_stocklike_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_stocklike_qmv4_gs{group_size}_{dtype_tag}",
        input_names=["x", "w", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
        header=header,
    )


def stocklike_qmv4_matmul(
    x: mx.array,
    module: nn.QuantizedLinear,
) -> mx.array:
    """Probe kernel matching MLX qmv-fast tiling for exactness diagnosis."""
    if not is_multi3_qmv4_eligible(module):
        return module(x)
    if len(x.shape) < 2 or x.dtype not in (mx.bfloat16, mx.float16):
        return module(x)
    if module.scales.dtype != x.dtype or module.biases.dtype != x.dtype:
        return module(x)

    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(module.weight.shape[0])
    if k != int(module.weight.shape[1]) * 8 or k % 512 != 0 or n % 8 != 0:
        return module(x)
    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return module(x)

    x2 = mx.contiguous(x.reshape(m, k))
    kernel = _stocklike_qmv4_kernel(int(module.group_size), x.dtype)
    (y,) = kernel(
        inputs=[x2, module.weight, module.scales, module.biases, k, n],
        template=[("T", x.dtype), ("GS", int(module.group_size))],
        grid=(32 * m, 2 * (n // 8), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*leading, m, n)


def is_stocklike_qmv8_eligible(module: Any) -> bool:
    """Return whether a QuantizedLinear can use the stocklike int8 qmv probe."""
    if not isinstance(module, nn.QuantizedLinear):
        return False
    if int(getattr(module, "bits", 0) or 0) != 8:
        return False
    if int(getattr(module, "group_size", 0) or 0) not in {32, 64, 128}:
        return False
    if str(getattr(module, "mode", "affine")) != "affine":
        return False
    if getattr(module, "biases", None) is None:
        return False
    k = int(module.weight.shape[1]) * 4
    n = int(module.weight.shape[0])
    return k % 256 == 0 and n % 8 == 0


@lru_cache(maxsize=None)
def _stocklike_qmv8_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_stocklike_qmv8_kernel.header"]

    source = _METAL["_stocklike_qmv8_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_stocklike_qmv8_gs{group_size}_{dtype_tag}",
        input_names=["x", "w", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
        header=header,
    )


def stocklike_qmv8_matmul(
    x: mx.array,
    module: nn.QuantizedLinear,
) -> mx.array:
    """Probe kernel matching MLX qmv-fast tiling for affine int8 linears."""
    if not is_stocklike_qmv8_eligible(module):
        return module(x)
    if len(x.shape) < 2 or x.dtype not in (mx.bfloat16, mx.float16):
        return module(x)
    if module.scales.dtype != x.dtype or module.biases.dtype != x.dtype:
        return module(x)

    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(module.weight.shape[0])
    if k != int(module.weight.shape[1]) * 4 or k % 256 != 0 or n % 8 != 0:
        return module(x)
    leading = x.shape[:-2]
    batch_count = 1
    for dim in leading:
        batch_count *= int(dim)
    if batch_count != 1:
        return module(x)

    x2 = mx.contiguous(x.reshape(m, k))
    kernel = _stocklike_qmv8_kernel(int(module.group_size), x.dtype)
    (y,) = kernel(
        inputs=[x2, module.weight, module.scales, module.biases, k, n],
        template=[("T", x.dtype), ("GS", int(module.group_size))],
        grid=(32 * m, 2 * (n // 8), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*leading, m, n)
