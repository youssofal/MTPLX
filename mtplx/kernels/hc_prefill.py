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

Adapted from MIT-licensed Metal prefill HC norm/mix kernels and Apple's
rms_single_row (copyright notices preserved below).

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
import re
from functools import lru_cache

ENV = "MTPLX_QWEN4_HC_PREFILL_READ"
LANE = "qwen4_hc_prefill_read"

_HC = 4
_HIDDEN = 2560
_WIDTH = _HC * _HIDDEN
_MAX_ROWS = 8192

_NORM_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint h = row % HC;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float partial[32];
    threadgroup float inverse;
    float total = 0;
    if (H <= TG_THREADS * 4u) {
        float values[4];
        const uint base = t * 4u;
        if (base < H) {
            for (uint i = 0; i < 4u; ++i) {
                values[i] = float(x[size_t(row) * H + base + i]);
                total += values[i] * values[i];
            }
        }
        total = simd_sum(total);
        if (sg == 0) partial[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) partial[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            total = simd_sum(partial[lane]);
            if (lane == 0) inverse = metal::precise::rsqrt(total / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base < H) {
            for (uint i = 0; i < 4u; ++i) {
                // rms_norm(None) materializes BF16 before the grouped weight multiply.
                const T normalized = T(values[i] * inverse);
                out[size_t(row) * H + base + i] =
                    T(float(normalized) * float(w[h * H + base + i]));
            }
        }
    } else {
        const uint num_sg = TG_THREADS / 32u;
        if (sg == 0) partial[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * num_sg < 32u; ++pass) {
            const uint lsg = pass * num_sg + sg;
            float chunk = 0;
            if (lsg < 32u) {
                const uint lt = lsg * 32u + lane;
                for (uint base = lt * 4u; base < H; base += 4096u) {
                    for (uint i = 0; i < 4u; ++i) {
                        const float v = float(x[size_t(row) * H + base + i]);
                        chunk += v * v;
                    }
                }
            }
            const float sg_sum = simd_sum(chunk);
            if (lane == 0 && lsg < 32u) partial[lsg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            total = simd_sum(partial[lane]);
            if (lane == 0) inverse = metal::precise::rsqrt(total / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = t * 4u; base < H; base += TG_THREADS * 4u) {
            for (uint i = 0; i < 4u; ++i) {
                const float v = float(x[size_t(row) * H + base + i]);
                const T normalized = T(v * inverse);
                out[size_t(row) * H + base + i] =
                    T(float(normalized) * float(w[h * H + base + i]));
            }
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


M1_MAX_THREADS = 704
_TG_CAP_CACHE: tuple[object, int] | None = None


def _clear_device_threadgroup_cap_cache() -> None:
    global _TG_CAP_CACHE
    _TG_CAP_CACHE = None


def _gpu_gen_number() -> int:
    """Return parsed Apple Silicon GPU generation (13=M1, 14=M2, 15=M3, 16=M4, 17=M5), or 0."""

    try:
        from mtplx import nax_detect

        arch = (nax_detect.gpu_architecture() or "").strip().lower()
        match = re.search(r"g(\d+)", arch) or re.search(r"(\d{2})[pgsd]?$", arch)
        return int(match.group(1)) if match is not None else 0
    except Exception:
        return 0


def is_m1_m2_gpu() -> bool:
    """True when the reported GPU architecture is Apple7/Apple8 (M1/M2, gpu_gen < 15)."""

    gen = _gpu_gen_number()
    return 0 < gen < 15


def device_threadgroup_cap() -> int:
    """Safe default threadgroup ceiling: 512 on M1/M2 (gpu_gen < 15), unknown, or fallback; 1024 on M3+."""

    global _TG_CAP_CACHE
    try:
        from mtplx import nax_detect

        if nax_detect.gpu_family_fallback_forced():
            return 512
        arch_fn = nax_detect.gpu_architecture
        cached = _TG_CAP_CACHE
        if cached is not None and cached[0] is arch_fn:
            return cached[1]
        arch = (arch_fn() or "").strip().lower()
        match = re.search(r"g(\d+)", arch) or re.search(r"(\d{2})[pgsd]?$", arch)
        gpu_gen = int(match.group(1)) if match is not None else 0
        cap = 1024 if gpu_gen >= 15 else 512
        _TG_CAP_CACHE = (arch_fn, cap)
        return cap
    except Exception:
        return 512


device_threadgroup_cap.cache_clear = _clear_device_threadgroup_cap_cache  # type: ignore[attr-defined]


def device_high_register_threadgroup_cap() -> int:
    """Conservative threadgroup ceiling for high-register or high-TG-SRAM kernels.

    Apple7/Apple8 GPUs (M1/M2, ``gpu_gen < 15``) partition registers statically and
    can compile radix, sort, or fused Metal kernels with
    ``maxTotalThreadsPerThreadgroup == 448`` (or lower), rejecting 512-thread launches
    at ``eval_gpu`` (issue #758). Capping high-register kernels to 256 threads
    (8 simdgroups) on M1/M2 keeps every launch safely under the PSO ceiling while
    leaving M3+ (``gpu_gen >= 15``, Dynamic Caching) untouched at 1024.
    """

    return 1024 if device_threadgroup_cap() >= 1024 else 256


def _default_stream_dtype():
    import mlx.core as mx

    return mx.float16 if device_threadgroup_cap() < 1024 else mx.bfloat16


def _max_norm_tg_threads() -> int:
    """Device threadgroup cap: 256 on M1/M2 (Apple7/Apple8), 512 on M3/M4 or fallback, 1024 on NAX."""

    try:
        from mtplx import nax_detect

        if nax_detect.nax_available():
            return 1024
        if not nax_detect.gpu_family_fallback_forced() and is_m1_m2_gpu():
            return 256
        return 512
    except Exception:
        return 512


def _norm_tg_threads(hidden_size: int, *, max_tg_threads: int | None = None) -> int:
    """Threadgroup size for grouped RMS norm: multiple of 32, <= device TG cap."""

    n4 = int(hidden_size) // 4
    if n4 <= 0:
        raise ValueError(f"hidden_size must be a positive multiple of 4, got {hidden_size}")
    cap = _max_norm_tg_threads() if max_tg_threads is None else int(max_tg_threads)
    cap = max(32, min(1024, (cap // 32) * 32))
    if n4 <= cap:
        return ((n4 + 31) // 32) * 32
    return cap


def _geometry(shape, hc_count, hidden_size):
    """Admit actual prefill sequence widths for any aligned HC geometry."""
    if len(shape) != 3:
        return None
    hc = int(hc_count)
    hidden = int(hidden_size)
    if hc < 2 or hidden <= 0 or hidden % 4 != 0:
        return None
    batch, sequence, width = shape
    if batch not in (1, 2) or sequence < 32 or width != hc * hidden:
        return None
    rows = batch * sequence
    return rows if rows <= _MAX_ROWS else None


@lru_cache(maxsize=1)
def _kernels():
    import mlx.core as mx

    norm = mx.fast.metal_kernel(
        name="mtplx_hc_prefill_norm",
        input_names=["x", "w", "eps"],
        output_names=["out"],
        source=_NORM_SOURCE,
        ensure_row_contiguous=True,
    )
    mix = mx.fast.metal_kernel(
        name="mtplx_hc_prefill_mix",
        input_names=["up", "normed", "sigmoid_table", "rows"],
        output_names=["out"],
        source=_MIX_SOURCE,
        ensure_row_contiguous=True,
    )
    return norm, mix


@lru_cache(maxsize=2)
def _sigmoid_table_for_dtype(dtype):
    import mlx.core as mx

    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    return mx.sigmoid(bits.view(dtype), stream=mx.gpu)


def _sigmoid_table(dtype=None):
    # One shared 128 KiB array per 16-bit dtype. Lazy native evaluation uses
    # this MLX build's sigmoid for every 16-bit pattern, including infs/NaNs.
    # Default to float16 on M1/M2 (non-native BF16) instead of forcing bfloat16.
    if dtype is None:
        dtype = _default_stream_dtype()
    return _sigmoid_table_for_dtype(dtype)


_sigmoid_table.cache_clear = _sigmoid_table_for_dtype.cache_clear  # type: ignore[attr-defined]
_sigmoid_table.cache_info = _sigmoid_table_for_dtype.cache_info  # type: ignore[attr-defined]


def _normalize(x, weight, eps, *, hc=_HC, hidden=_HIDDEN):
    import mlx.core as mx

    dtype = x.dtype
    groups = x.size // hidden
    tg = _norm_tg_threads(hidden)
    return _kernels()[0](
        inputs=[x, weight, eps],
        template=[("T", dtype), ("HC", hc), ("H", hidden), ("TG_THREADS", tg)],
        grid=(groups * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[dtype],
    )[0]


def _mix(up, normed, *, hc=_HC, hidden=_HIDDEN):
    import mlx.core as mx

    dtype = up.dtype
    rows = up.size // (hc * hidden)
    return _kernels()[1](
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
    import mlx.nn as nn

    hc = int(owner.hc_count)
    hidden = int(owner.hidden_size)
    width = hc * hidden
    supported = tuple(
        dt
        for dt in (getattr(mx, "bfloat16", None), getattr(mx, "float16", None))
        if dt is not None
    )
    dtype = hyper_input.dtype
    if (
        dtype not in supported
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or owner.hc_norm.weight.dtype != dtype
        or owner.hc_norm.weight.shape != (width,)
        or owner.hc_norm.group_size != hidden
    ):
        return None
    down_shape = tuple(owner.input_mix_weight_down.weight.shape)
    if len(down_shape) != 2 or down_shape[0] <= 0 or down_shape[1] != width:
        return None
    lowrank = int(down_shape[0])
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
