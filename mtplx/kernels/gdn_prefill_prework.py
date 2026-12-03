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

"""Flash-Next GDN prefill prework in one kernel: conv, silu and the q/k l2norm.

Between the fused in_proj and the gated-delta recurrence a prefill-width GDN
forward runs an eager chain over the ``[rows, 10240]`` q|k|v stream:

    conv_input = concat([conv_state, qkv])            # a copy of the stream
    conv_out   = silu(depthwise_conv1d_k4(conv_input))  # two more
    q, k, v    = split(conv_out)                       # q/k 16 x 128, v 48 x 128
    q = inv_scale * l2norm(q);  k = l2norm(k)          # f32 round trips

This kernel reads the stream once and writes q, k and v.  Every rounding step
is the eager chain's:

* the convolution accumulates its four taps in float in tap order and rounds
  once to bf16, which is MLX's depthwise conv1d (the products of two bf16
  values are exact in float, so fused and separate multiply-adds agree);
* ``silu`` is looked up in a 65,536-entry table that MLX's own ``nn.silu``
  computed for every bf16 bit pattern, so JIT and metallib transcendentals
  can never disagree;
* each head's sum of squares follows MLX's ``row_reduce_simple`` for a
  128-wide float row (32 lanes, four consecutive values per lane added in
  order, then ``simd_sum``), then ``precise::rsqrt`` as MLX's Rsqrt, the float
  multiply and the bf16 round, and ``inv_scale`` multiplies q as a bf16 scalar.

The output is bit-identical to the eager chain (tests/test_gdn_prefill_prework.py).
Geometry is Flash-Next's: conv_dim 10240 = q 2048 | k 2048 | v 6144, head dim
128, kernel 4, no conv bias.

Every GPU generation: the kernel is plain SIMD (float arithmetic, ``simd_sum``,
one 32-thread simdgroup per row and head, no threadgroup memory) with no
tensor units, so it runs on M1 to M5, but only an M5 has measured it.  The
load-time self-check (``mtplx.kernel_selfcheck``, lane
``qwen4_gdn_prefill_prework``) compares q, k and v with the eager chain's bits
on this GPU and turns it off for the process on any difference or a build or
launch failure.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from ..kernel_selfcheck import lane_disabled

ENV = "MTPLX_QWEN4_GDN_PREFILL_PREWORK"
LANE = "qwen4_gdn_prefill_prework"

_CONV_DIM = 10240
_KEY_DIM = 2048
_HEAD = 128
_KERNEL = 4
_HEADS = _CONV_DIM // _HEAD  # 16 q + 16 k + 48 v
_QK_HEADS = 2 * _KEY_DIM // _HEAD

_SOURCE = """
    // One simdgroup per (row, head); lane i owns ELEMS_PER_LANE channels of the head.
    constexpr uint ELEMS_PER_LANE = uint(HEAD_DIM) / 32u;
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint c0 = head * uint(HEAD_DIM) + lane * ELEMS_PER_LANE;
    const size_t qkv_row_stride = size_t(qkv_strides[0]);
    const size_t qkv_col_stride = size_t(qkv_strides[1]);
    const int state_rows = KERNEL_SIZE - 1;

    float vals[ELEMS_PER_LANE];
    for (uint j = 0u; j < ELEMS_PER_LANE; ++j) {
        const uint c = c0 + j;
        float acc = 0.0f;
        for (int t = 0; t < KERNEL_SIZE; ++t) {
            // conv_input row (row + t) of [conv_state (K-1 rows), qkv (S rows)]
            const int src = int(row) + t - state_rows;
            const float x = (src < 0)
                ? float(conv_state[size_t(src + state_rows) * size_t(CONV_DIM) + c])
                : float(qkv[size_t(src) * qkv_row_stride + size_t(c) * qkv_col_stride]);
            acc += x * float(conv_w[size_t(c) * size_t(KERNEL_SIZE) + t]);
        }
        const T conv = T(acc);
        vals[j] = float(silu_table[as_type<ushort>(conv)]);
    }

    if (head >= uint(QK_HEADS)) {
        device T* dst = v_out + size_t(row) * size_t(VAL_DIM) + (c0 - uint(2 * KEY_DIM));
        for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = T(vals[j]);
        return;
    }
    float part = 0.0f;
    for (uint j = 0u; j < ELEMS_PER_LANE; ++j) {
        const float sq = vals[j] * vals[j];
        part = sq + part;
    }
    const float total = simd_sum(part);
    const float inv = metal::precise::rsqrt(total + 1e-6f);
    if (head < uint(QK_HEADS) / 2u) {
        const T scale = T(inv_scale);
        device T* dst = q_out + size_t(row) * size_t(KEY_DIM) + c0;
        for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = scale * T(vals[j] * inv);
    } else {
        device T* dst = k_out + size_t(row) * size_t(KEY_DIM) + (c0 - uint(KEY_DIM));
        for (uint j = 0u; j < ELEMS_PER_LANE; ++j) dst[j] = T(vals[j] * inv);
    }
"""


def switched_on() -> bool:
    """The user's switch alone (default on)."""

    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def enabled() -> bool:
    """Switched on, and not turned off by the load-time self-check on this GPU."""

    return switched_on() and not lane_disabled(LANE)


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_prefill_prework",
        input_names=["qkv", "conv_state", "conv_w", "silu_table", "inv_scale"],
        output_names=["q_out", "k_out", "v_out"],
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


_DTYPES = (mx.bfloat16, mx.float16)


@lru_cache(maxsize=2)
def silu_table(dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """``nn.silu`` of every 16-bit bit pattern (bf16 or fp16), computed by the installed MLX."""

    if dtype not in _DTYPES:
        raise ValueError(f"silu_table supports bf16 and fp16, got {dtype}")
    import mlx.nn as nn

    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    table = nn.silu(bits.view(dtype))
    mx.eval(table)
    return table


def prework_geometry_supported(
    conv_dim: int,
    key_dim: int,
    head_dim: int,
    kernel_size: int = _KERNEL,
) -> bool:
    """Hardware capability gate for fused GDN prefill prework."""

    c = int(conv_dim)
    kd = int(key_dim)
    hd = int(head_dim)
    ks = int(kernel_size)
    val_dim = c - 2 * kd
    if c <= 0 or kd <= 0 or val_dim <= 0 or ks < 2:
        return False
    # One simdgroup per head (32 lanes), register tile vals[HD/32] <= 16 floats.
    if hd <= 0 or hd % 32 != 0 or hd > 512:
        return False
    return kd % hd == 0 and val_dim % hd == 0


def prework_eligible(
    qkv,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    head_dim: int | None = None,
) -> bool:
    """Metadata-only capability checks; unsupported geometries stay eager."""

    if qkv.ndim != 3 or int(qkv.shape[0]) != 1:
        return False
    conv_dim = int(qkv.shape[-1])
    if conv_state.ndim != 3 or int(conv_state.shape[0]) != 1:
        return False
    kernel_size = int(conv_state.shape[1]) + 1
    kd = int(key_dim) if key_dim is not None else _KEY_DIM
    hd = int(head_dim) if head_dim is not None else _HEAD
    if not prework_geometry_supported(conv_dim, kd, hd, kernel_size):
        return False
    if qkv.dtype not in _DTYPES or conv_state.dtype != qkv.dtype:
        return False
    if tuple(int(d) for d in conv_state.shape) != (1, kernel_size - 1, conv_dim):
        return False
    if conv_w.dtype != qkv.dtype or int(conv_w.size) != conv_dim * kernel_size:
        return False
    if not mx.metal.is_available():
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def gdn_prefill_prework(
    qkv,
    conv_state,
    conv_w,
    inv_scale: float,
    *,
    key_dim: int | None = None,
    head_dim: int | None = None,
):
    """``(q, k, v)`` as ``[1, S, heads, head_dim]`` in ``qkv.dtype`` (bf16/fp16),
    bit-identical to the eager chain."""

    S = int(qkv.shape[1])
    conv_dim = int(qkv.shape[-1])
    kernel_size = int(conv_state.shape[1]) + 1
    kd = int(key_dim) if key_dim is not None else _KEY_DIM
    hd = int(head_dim) if head_dim is not None else _HEAD
    val_dim = conv_dim - 2 * kd
    if not prework_geometry_supported(conv_dim, kd, hd, kernel_size):
        raise ValueError(
            f"unsupported gdn_prefill_prework geometry: conv_dim={conv_dim}, "
            f"key_dim={kd}, head_dim={hd}, kernel_size={kernel_size}"
        )
    heads = conv_dim // hd
    qk_heads = (2 * kd) // hd
    dtype = qkv.dtype
    q, k, v = _kernel()(
        inputs=[
            qkv[0],
            mx.contiguous(conv_state),
            mx.contiguous(conv_w.reshape(-1)),
            silu_table(dtype),
            float(inv_scale),
        ],
        template=[
            ("T", dtype),
            ("CONV_DIM", conv_dim),
            ("KEY_DIM", kd),
            ("VAL_DIM", val_dim),
            ("HEAD_DIM", hd),
            ("KERNEL_SIZE", kernel_size),
            ("QK_HEADS", qk_heads),
        ],
        grid=(heads * 32, S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, kd), (S, kd), (S, val_dim)],
        output_dtypes=[dtype, dtype, dtype],
    )
    return (
        q.reshape(1, S, kd // hd, hd),
        k.reshape(1, S, kd // hd, hd),
        v.reshape(1, S, val_dim // hd, hd),
    )
