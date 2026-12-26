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

"""Phase 7 VerifyCore MLP kernel experiments.

The first diagnostic kernel fuses the gate/up projections with SwiGLU
activation for M<=6 and leaves down_proj on the stock MLX path. This preserves
activation reuse across down-projection output tiles, unlike a naive full-MLP
single dispatch that would recompute gate/up for every down tile.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


def is_gate_up_swiglu_qmv4_eligible(
    x: mx.array,
    gate_module: Any,
    up_module: Any,
) -> bool:
    """Return whether the diagnostic gate+up+SwiGLU qmv4 kernel can run."""
    if not mx.metal.is_available():
        return False
    if not isinstance(gate_module, nn.QuantizedLinear):
        return False
    if not isinstance(up_module, nn.QuantizedLinear):
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    if len(x.shape) < 2:
        return False
    m = int(x.shape[-2])
    if m <= 0 or m > 6:
        return False
    if int(getattr(gate_module, "bits", 0) or 0) != 4:
        return False
    if int(getattr(up_module, "bits", 0) or 0) != 4:
        return False
    if int(getattr(gate_module, "group_size", 0) or 0) != int(
        getattr(up_module, "group_size", 0) or 0
    ):
        return False
    if int(gate_module.group_size) not in {32, 64, 128}:
        return False
    if str(getattr(gate_module, "mode", "affine")) != "affine":
        return False
    if str(getattr(up_module, "mode", "affine")) != "affine":
        return False
    if "bias" in gate_module or "bias" in up_module:
        return False
    if gate_module.scales.dtype != x.dtype or gate_module.biases.dtype != x.dtype:
        return False
    if up_module.scales.dtype != x.dtype or up_module.biases.dtype != x.dtype:
        return False
    if tuple(gate_module.weight.shape) != tuple(up_module.weight.shape):
        return False
    if tuple(gate_module.scales.shape) != tuple(up_module.scales.shape):
        return False
    if tuple(gate_module.biases.shape) != tuple(up_module.biases.shape):
        return False

    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    packed_k = int(gate_module.weight.shape[1]) * 8
    if k != packed_k or k % 512 != 0 or n % 8 != 0:
        return False

    batch_count = 1
    for dim in x.shape[:-2]:
        batch_count *= int(dim)
    return batch_count == 1


@lru_cache(maxsize=None)
def _gate_up_swiglu_qmv4_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_gate_up_swiglu_qmv4_kernel.header"]

    source = _METAL["_gate_up_swiglu_qmv4_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_gate_up_swiglu_qmv4_gs{group_size}_{dtype_tag}",
        input_names=[
            "x",
            "gate_w",
            "gate_scales",
            "gate_biases",
            "up_w",
            "up_scales",
            "up_biases",
            "M_size",
            "K_size",
            "N_size",
        ],
        output_names=["y"],
        source=source,
        header=header,
    )


def gate_up_swiglu_qmv4_activation(
    x: mx.array,
    gate_module: nn.QuantizedLinear,
    up_module: nn.QuantizedLinear,
) -> mx.array:
    """Compute ``swiglu(gate_module(x), up_module(x))`` for M<=6.

    Unsupported shapes fall back to the stock MLX path so diagnostic callers can
    use this without changing correctness behavior.
    """
    from mlx_lm.models.qwen3_next import swiglu

    def fallback() -> mx.array:
        return swiglu(gate_module(x), up_module(x))
    if not is_gate_up_swiglu_qmv4_eligible(x, gate_module, up_module):
        return fallback()

    leading = x.shape[:-2]
    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    x2 = x.reshape(m, k)
    kernel = _gate_up_swiglu_qmv4_kernel(int(gate_module.group_size), x.dtype)
    grid_y = 2 * ((n + 7) // 8)
    (y,) = kernel(
        inputs=[
            x2,
            gate_module.weight,
            gate_module.scales,
            gate_module.biases,
            up_module.weight,
            up_module.scales,
            up_module.biases,
            m,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(gate_module.group_size))],
        grid=(32, grid_y, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(*leading, m, n)


@lru_cache(maxsize=None)
def _gate_up_swiglu_qmv4_rowwise_kernel(
    group_size: int,
    dtype: mx.Dtype,
    results_per_simdgroup: int,
    num_simdgroups: int,
):
    header = _METAL["_gate_up_swiglu_qmv4_rowwise_kernel.header"].replace("__RESULTS_PER_SIMDGROUP__", str(int(results_per_simdgroup))).replace(
        "__NUM_SIMDGROUPS__", str(int(num_simdgroups))
    )

    source = _METAL["_gate_up_swiglu_qmv4_rowwise_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_gate_up_swiglu_qmv4_rowwise_bn{num_simdgroups * results_per_simdgroup}"
            f"_sg{num_simdgroups}_gs{group_size}_{dtype_tag}"
        ),
        input_names=[
            "x",
            "gate_w",
            "gate_scales",
            "gate_biases",
            "up_w",
            "up_scales",
            "up_biases",
            "M_size",
            "K_size",
            "N_size",
        ],
        output_names=["y"],
        source=source,
        header=header,
    )


def gate_up_swiglu_qmv4_activation_rowwise(
    x: mx.array,
    gate_module: nn.QuantizedLinear,
    up_module: nn.QuantizedLinear,
    *,
    results_per_simdgroup: int = 4,
    num_simdgroups: int = 2,
) -> mx.array:
    """Row-parallel exact qmv fusion for ``swiglu(gate(x), up(x))``."""
    from mlx_lm.models.qwen3_next import swiglu

    def fallback() -> mx.array:
        return swiglu(gate_module(x), up_module(x))
    if not is_gate_up_swiglu_qmv4_eligible(x, gate_module, up_module):
        return fallback()
    if results_per_simdgroup not in {4, 8, 16}:
        return fallback()
    if num_simdgroups not in {2, 4}:
        return fallback()

    leading = x.shape[:-2]
    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    x2 = x.reshape(m, k)
    kernel = _gate_up_swiglu_qmv4_rowwise_kernel(
        int(gate_module.group_size),
        x.dtype,
        int(results_per_simdgroup),
        int(num_simdgroups),
    )
    bn = int(num_simdgroups) * int(results_per_simdgroup)
    grid_y = int(num_simdgroups) * ((n + bn - 1) // bn)
    (y,) = kernel(
        inputs=[
            x2,
            gate_module.weight,
            gate_module.scales,
            gate_module.biases,
            up_module.weight,
            up_module.scales,
            up_module.biases,
            m,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(gate_module.group_size))],
        grid=(32 * m, grid_y, 1),
        threadgroup=(32, int(num_simdgroups), 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(*leading, m, n)


@lru_cache(maxsize=None)
def _gate_up_swiglu_qmv4_split_kernel(group_size: int, dtype: mx.Dtype):
    header = _METAL["_gate_up_swiglu_qmv4_split_kernel.header"]

    source = _METAL["_gate_up_swiglu_qmv4_split_kernel.source"]
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_gate_up_swiglu_qmv4_split_gs{group_size}_{dtype_tag}",
        input_names=[
            "x",
            "gate_w",
            "gate_scales",
            "gate_biases",
            "up_w",
            "up_scales",
            "up_biases",
            "M_size",
            "K_size",
            "N_size",
        ],
        output_names=["y"],
        source=source,
        header=header,
    )


def gate_up_swiglu_qmv4_activation_split(
    x: mx.array,
    gate_module: nn.QuantizedLinear,
    up_module: nn.QuantizedLinear,
) -> mx.array:
    """Split simdgroups between gate/up qmv work, then combine inside one TG.

    This keeps the stock qmv output-tile parallelism but avoids carrying both
    gate and up accumulators in every simdgroup.
    """
    from mlx_lm.models.qwen3_next import swiglu

    def fallback() -> mx.array:
        return swiglu(gate_module(x), up_module(x))
    if not is_gate_up_swiglu_qmv4_eligible(x, gate_module, up_module):
        return fallback()

    leading = x.shape[:-2]
    m = int(x.shape[-2])
    k = int(x.shape[-1])
    n = int(gate_module.weight.shape[0])
    x2 = x.reshape(m, k)
    kernel = _gate_up_swiglu_qmv4_split_kernel(int(gate_module.group_size), x.dtype)
    (y,) = kernel(
        inputs=[
            x2,
            gate_module.weight,
            gate_module.scales,
            gate_module.biases,
            up_module.weight,
            up_module.scales,
            up_module.biases,
            m,
            k,
            n,
        ],
        template=[("T", x.dtype), ("GS", int(gate_module.group_size))],
        grid=(32 * m, 4 * ((n + 7) // 8), 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(*leading, m, n)


def is_small_m_qmm4_eligible(x: mx.array, module: Any) -> bool:
    """Return whether the BM=8 simdgroup-MMA qmm prototype can run."""
    if not mx.metal.is_available():
        return False
    if not isinstance(module, nn.QuantizedLinear):
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    if len(x.shape) < 2:
        return False
    m = int(x.shape[-2])
    if m <= 0 or m > 8:
        return False
    if int(getattr(module, "bits", 0) or 0) != 4:
        return False
    if int(getattr(module, "group_size", 0) or 0) not in {32, 64, 128}:
        return False
    if str(getattr(module, "mode", "affine")) != "affine":
        return False
    if module.scales.dtype != x.dtype or module.biases.dtype != x.dtype:
        return False
    k = int(x.shape[-1])
    n = int(module.weight.shape[0])
    if k != int(module.weight.shape[1]) * 8:
        return False
    if k % 32 != 0 or n % 32 != 0:
        return False
    batch_count = 1
    for dim in x.shape[:-2]:
        batch_count *= int(dim)
    return batch_count == 1


@lru_cache(maxsize=None)
def _small_m_qmm4_kernel(group_size: int, dtype: mx.Dtype):
    source = f"""
        using namespace metal;
        constexpr int BM = 8;
        constexpr int BN = 32;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int GS = {group_size};

        uint tid   = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint tg_n  = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_8  = K / 8;
        int K_by_gs = K / GS;
        int n0 = int(tg_n) * BN;

        threadgroup T B_tile[BK * BN];

        simdgroup_matrix<T, 8, 8> a, b_L, b_R;
        simdgroup_matrix<float, 8, 8> c_L =
          simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> c_R =
          simdgroup_matrix<float, 8, 8>(0.0f);

        int t_a = int(tid);
        int t_b = int(tid) + 64;
        int dq_k_a = t_a / BN, dq_n_a = t_a % BN;
        int dq_k_b = t_b / BN, dq_n_b = t_b % BN;
        int sg_n_off = int(sg_id) * 16;

        for (int k0 = 0; k0 < K; k0 += BK) {{
            {{
                int n_global = n0 + dq_n_a;
                int k_base = k0 + dq_k_a * 8;
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                for (int ki = 0; ki < 8; ++ki) {{
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[(dq_k_a * 8 + ki) * BN + dq_n_a] =
                      T(float(nib) * s + b);
                }}
            }}
            {{
                int n_global = n0 + dq_n_b;
                int k_base = k0 + dq_k_b * 8;
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                for (int ki = 0; ki < 8; ++ki) {{
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[(dq_k_b * 8 + ki) * BN + dq_n_b] =
                      T(float(nib) * s + b);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int ks = 0; ks < BK / BK_SUB; ++ks) {{
                simdgroup_load(a, x + k0 + ks * BK_SUB, K);
                simdgroup_load(
                  b_L, B_tile + ks * BK_SUB * BN + sg_n_off, BN
                );
                simdgroup_load(
                  b_R, B_tile + ks * BK_SUB * BN + sg_n_off + 8, BN
                );
                simdgroup_multiply_accumulate(c_L, a, b_L, c_L);
                simdgroup_multiply_accumulate(c_R, a, b_R, c_R);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        simdgroup_matrix<T, 8, 8> c_L_T, c_R_T;
        c_L_T.thread_elements()[0] = T(c_L.thread_elements()[0]);
        c_L_T.thread_elements()[1] = T(c_L.thread_elements()[1]);
        c_R_T.thread_elements()[0] = T(c_R.thread_elements()[0]);
        c_R_T.thread_elements()[1] = T(c_R.thread_elements()[1]);
        simdgroup_store(c_L_T, y + n0 + sg_n_off, N);
        simdgroup_store(c_R_T, y + n0 + sg_n_off + 8, N);
    """
    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_small_m_qmm4_bm8_gs{group_size}_{dtype_tag}",
        input_names=["x", "w_q", "scales", "biases", "M_size", "K_size", "N_size"],
        output_names=["y"],
        source=source,
    )


def small_m_qmm4_matmul(x: mx.array, module: nn.QuantizedLinear) -> mx.array:
    """Compute ``module(x)`` with a small-M BM=8 4-bit qmm prototype."""
    def fallback() -> mx.array:
        return module(x)
    if not is_small_m_qmm4_eligible(x, module):
        return fallback()

    orig_shape = x.shape
    m = int(orig_shape[-2])
    k = int(orig_shape[-1])
    n = int(module.weight.shape[0])
    x2 = x.reshape(m, k)
    if m < 8:
        x2 = mx.concatenate([x2, mx.zeros((8 - m, k), dtype=x.dtype)], axis=0)
    x2 = mx.contiguous(x2)
    kernel = _small_m_qmm4_kernel(int(module.group_size), x.dtype)
    (y8,) = kernel(
        inputs=[x2, module.weight, module.scales, module.biases, m, k, n],
        template=[("T", x.dtype)],
        grid=(64, n // 32, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(8, n)],
        output_dtypes=[x.dtype],
    )
    y = y8[:m, :]
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*orig_shape[:-1], n)
