"""Prefill HC consumers with native projections and BF16 op boundaries.

The grouped norm follows Apple's four-value RMS reduction. The mix consumer
uses a table made by the installed MLX sigmoid, avoiding JIT/metallib
transcendental differences. Neither projection nor the injection reduction
is replaced. Decode and verify retain their existing routes.

Every GPU generation: both kernels are plain SIMD (float arithmetic,
``simd_sum``, 640-thread norm groups, 256-thread mix groups) with no tensor
units, so they run on M1 to M5, but only an M5 has measured them. The
load-time self-check (``mtplx.kernel_selfcheck``, lane
``qwen4_hc_prefill_read``) compares their bits with the stock chain on this
GPU and turns the read off for the process on any difference, build failure
or refused thread count; the model's call site then keeps the eager chain.

Adapted from ddalcu/mlx-serve commit ea540c5560c2dbf4db36a649edb0a17a4ecab34a,
src/kernels/hc_prefill_{norm,mix}.metal, and Apple's rms_single_row.

Copyright (c) 2026 David Dalcu
Copyright (c) 2024 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

import os
from functools import cache

ENV = "MTPLX_QWEN4_HC_PREFILL_READ"
LANE = "qwen4_hc_prefill_read"

_HC = 4
_HIDDEN = 2560
_WIDTH = _HC * _HIDDEN
_MAX_ROWS = 8192
_MAX_NORM_TG = 256
# Supported (hidden_size -> lowrank) geometries at hc_count=4:
# Flash-Next (2560, 320) and Qwen4-35B-A3B (2048, 256).
_SUPPORTED_GEOMETRIES = {2560: 320, 2048: 256}

_NORM_SOURCE = r"""
    constexpr uint N_SG = H / 128;
    constexpr uint TG_SG = TG / 32;
    const uint row = threadgroup_position_in_grid.x;
    const uint h = row % HC;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float partial[32];
    threadgroup float inverse;
    if (sg == 0) partial[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Preserve Apple's 4-value-per-lane, 128-wide virtual simdgroup reduction
    // order while keeping physical threadgroup size <= 256 (M1/M2-safe).
    for (uint s = sg; s < N_SG; s += TG_SG) {
        const uint base = s * 128 + lane * 4;
        float total = 0;
        for (uint i = 0; i < 4; ++i) {
            const float value = float(x[size_t(row) * H + base + i]);
            total += value * value;
        }
        total = simd_sum(total);
        if (lane == 0) partial[s] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) inverse = metal::precise::rsqrt(total / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = sg; s < N_SG; s += TG_SG) {
        const uint base = s * 128 + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            // rms_norm(None) materializes T before the grouped weight multiply.
            const float value = float(x[size_t(row) * H + base + i]);
            const T normalized = T(value * inverse);
            out[size_t(row) * H + base + i] =
                T(float(normalized) * float(w[h * H + base + i]));
        }
    }
"""

_MIX_SOURCE = r"""
    const uint i = thread_position_in_grid.x;
    if (i >= uint(rows) * H) return;
    const uint row = i / H, column = i % H;
    T total = T(0);
    for (uint h = 0; h < HC; ++h) {
        const uint offset = (row * HC + h) * H + column;
        const T gate = sigmoid_table[as_type<ushort>(up[offset])];
        const T product = T(float(gate) * float(normed[offset]));
        // MLX col_reduce_small uses one y-lane per HC stream: each starts
        // from +0, then the lanes are added in ascending stream order.
        // Preserve the initial add as well (observable for signed zero).
        const T partial = T(float(product) + 0.0f);
        total = h == 0 ? partial : T(float(partial) + float(total));
    }
    // mean() materializes its reciprocal in the input dtype before multiply.
    out[i] = T(float(total) * float(T(1.0f / float(HC))));
"""


def switched_on() -> bool:
    """The user's switch alone (default on)."""

    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def enabled() -> bool:
    """Switched on, and not turned off by the load-time self-check on this GPU.

    :func:`hc_prefill_read` has no fallback of its own, so the model checks
    this first and a lane the self-check turned off never reaches the kernels.
    """

    # Absolute and lazy: the CPU contract test loads this file on its own.
    from mtplx.kernel_selfcheck import lane_disabled

    return switched_on() and not lane_disabled(LANE)


def _geometry(shape, hc_count, hidden_size):
    """Admit actual prefill sequence widths, never wide batches of decode."""
    if len(shape) != 3 or hc_count != _HC or hidden_size not in _SUPPORTED_GEOMETRIES:
        return None
    batch, sequence, width = shape
    if batch not in (1, 2) or sequence < 32 or width != hc_count * hidden_size:
        return None
    rows = batch * sequence
    return rows if rows <= _MAX_ROWS else None


def _norm_tg(hidden: int) -> int:
    if hidden <= 0 or hidden % 128 != 0 or hidden > 4096:
        msg = f"hc_prefill norm requires hidden multiple of 128 up to 4096, got {hidden}"
        raise ValueError(msg)
    return min(_MAX_NORM_TG, hidden // 4)


@cache
def _kernels(hc: int = _HC, hidden: int = _HIDDEN, tg: int | None = None):
    import mlx.core as mx

    resolved_tg = _norm_tg(hidden) if tg is None else tg
    norm = mx.fast.metal_kernel(
        name=f"mtplx_hc_prefill_norm_hc{hc}_h{hidden}_tg{resolved_tg}",
        input_names=["x", "w", "eps"],
        output_names=["out"],
        source=_NORM_SOURCE,
        ensure_row_contiguous=True,
    )
    mix = mx.fast.metal_kernel(
        name=f"mtplx_hc_prefill_mix_hc{hc}_h{hidden}",
        input_names=["up", "normed", "sigmoid_table", "rows"],
        output_names=["out"],
        source=_MIX_SOURCE,
        ensure_row_contiguous=True,
    )
    return norm, mix


@cache
def _sigmoid_table(dtype=None):
    import mlx.core as mx

    if dtype is None:
        dtype = mx.bfloat16
    # One shared 128 KiB array per 16-bit dtype. Lazy native evaluation uses
    # this MLX build's sigmoid for every 16-bit bit pattern, including infs/NaNs.
    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    return mx.sigmoid(bits.view(dtype), stream=mx.gpu)


def _normalize(x, weight, eps, *, hc=_HC, hidden=_HIDDEN):
    dtype = x.dtype
    tg = _norm_tg(hidden)
    groups = x.size // hidden
    return _kernels(hc, hidden, tg)[0](
        inputs=[x, weight, eps],
        template=[("T", dtype), ("HC", hc), ("H", hidden), ("TG", tg)],
        grid=(groups * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[dtype],
    )[0]


def _mix(up, normed, *, hc=_HC, hidden=_HIDDEN):
    dtype = up.dtype
    rows = up.size // (hc * hidden)
    return _kernels(hc, hidden)[1](
        inputs=[up, normed, _sigmoid_table(dtype), rows],
        template=[("T", dtype), ("HC", hc), ("H", hidden)],
        grid=(rows * hidden, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*up.shape[:-1], hidden)],
        output_dtypes=[dtype],
    )[0]


def hc_prefill_read(owner, hyper_input):
    """Return the HC read result, or None to retain the existing eager chain.

    Bounds and dtypes are metadata-only checks. No weight conversion, host
    synchronization, previous-write deferral or exception fallback is added.
    """
    if _geometry(hyper_input.shape, owner.hc_count, owner.hidden_size) is None:
        return None
    import mlx.core as mx
    from mlx import nn

    fp16 = getattr(mx, "float16", None)
    supported_dtypes = (mx.bfloat16, fp16) if fp16 is not None else (mx.bfloat16,)
    dtype = hyper_input.dtype
    hc = owner.hc_count
    hidden = owner.hidden_size
    width = hc * hidden
    lowrank = _SUPPORTED_GEOMETRIES[hidden]

    if (
        dtype not in supported_dtypes
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or owner.hc_norm.weight.dtype != dtype
        or owner.hc_norm.weight.shape != (width,)
        or owner.hc_norm.group_size != hidden
    ):
        return None
    projections = [
        (owner.input_mix_weight_down, (lowrank, width)),
        (owner.input_mix_weight_up, (width, lowrank)),
    ]
    combine = "block_inject_weight" in owner
    if combine:
        projections.append((owner.block_inject_weight, (hc, width)))
    if any(
        hasattr(proj, "scales")
        or proj.weight.dtype != dtype
        or proj.weight.shape != shape
        or getattr(proj, "bias", None) is not None
        for proj, shape in projections
    ):
        return None
    normed = _normalize(
        hyper_input, owner.hc_norm.weight, owner.hc_norm.eps, hc=hc, hidden=hidden
    )
    mix = nn.silu(owner.input_mix_weight_down(normed) / owner.hc_count)
    up = owner.input_mix_weight_up(mix)
    mixed_input = _mix(up, normed, hc=hc, hidden=hidden)
    if not combine:
        return mixed_input
    inject = 2.0 * mx.sigmoid(owner.block_inject_weight(normed) / owner.hc_count)
    return mixed_input, hyper_input, inject
