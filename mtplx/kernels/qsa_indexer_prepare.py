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

"""Fused preparation kernels for the Qwen sparse-attention indexer.

The QSA indexer has two small but dispatch-heavy preparation chains around its
large score/top-k operation:

* projected queries: RMSNorm -> partial non-interleaved RoPE;
* completed raw-key blocks: fp32 mean -> input-dtype round -> RMSNorm ->
  partial non-interleaved RoPE.

Each public helper below expresses its complete chain as one Metal dispatch.
They deliberately accept already-projected rows, keeping a clean post-projection
boundary that also works when the indexer projection is packed into the
attention layer's shared quantized QKV projection.

There is no silent eager fallback in this module.  The model owns the fail-
closed eligibility check and keeps its stock MLX implementation as the oracle.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16, mx.float32)
_SIMD = 32
_RMS_READS = 4
_SIMD_SPAN = _SIMD * _RMS_READS
#: Hard Metal hardware limit on threadgroups per grid dimension.
MAX_METAL_GRID_TGS = 65535
# Hardware capability ceiling: threadgroup float rounded_means[HEAD_DIM] uses
# 4 * HEAD_DIM bytes (2 KiB at 512, well within Apple Silicon's 32 KiB TG limit).
_MAX_EXACT_HEAD_DIM = 512

__all__ = [
    "MAX_METAL_GRID_TGS",
    "qsa_indexer_pool_keys_metal",
    "qsa_indexer_prepare_dispatch_geometry",
    "qsa_indexer_prepare_head_dim_supported",
    "qsa_indexer_prepare_queries_metal",
    "qsa_indexer_prepare_supported",
]


def qsa_indexer_prepare_dispatch_geometry(
    *,
    rows: int,
    heads: int,
    blocks: int,
    head_dim: int = 256,
    compress_ratio: int = 4,
) -> dict[str, object]:
    """Pure-arithmetic 1M-safe Metal grid & 64-bit offset audit (zero GPU alloc)."""

    r = max(1, int(rows))
    h = max(1, int(heads))
    b = max(1, int(blocks))
    d = max(1, int(head_dim))
    ratio = max(1, int(compress_ratio))
    q_tgs = (min(r, MAX_METAL_GRID_TGS), min(h, MAX_METAL_GRID_TGS), 1)
    k_tgs = (min(b, MAX_METAL_GRID_TGS), 1, 1)
    max_tg = max(*q_tgs, *k_tgs)
    return {
        "rows": r,
        "heads": h,
        "blocks": b,
        "head_dim": d,
        "compress_ratio": ratio,
        "prepare_queries_tgs": q_tgs,
        "pool_keys_tgs": k_tgs,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "max_raw_key_elem_offset": (b * ratio - 1) * d + (d - 1),
        "uses_size_t_offsets": True,
    }


def qsa_indexer_prepare_head_dim_supported(head_dim: int) -> bool:
    """Return whether ``head_dim`` fits the preparation kernel's TG capability."""

    return 0 < int(head_dim) <= _MAX_EXACT_HEAD_DIM


def _require_metal() -> None:
    if not mx.metal.is_available():
        raise RuntimeError("QSA indexer preparation requires an available Metal GPU")
    if mx.default_device() != mx.gpu:
        raise RuntimeError(
            "QSA indexer preparation requires the MLX default device to be the GPU"
        )


def _as_i32_scalar(value: int | mx.array, name: str) -> mx.array:
    """Normalize a host or traced scalar without synchronizing an array."""

    if isinstance(value, mx.array):
        if value.dtype != mx.int32 or int(value.size) != 1:
            raise TypeError(f"{name} tensor must be one int32 value")
        return value.reshape((1,))
    return mx.array([int(value)], dtype=mx.int32)


def _dtype_tag(dtype: mx.Dtype) -> str:
    return {
        mx.float16: "f16",
        mx.bfloat16: "bf16",
        mx.float32: "f32",
    }[dtype]


def _attention_scaling(value: float) -> float:
    scaling = float(value)
    if not math.isfinite(scaling) or scaling <= 0.0:
        raise ValueError(
            "attention_scaling must be finite and positive; "
            f"got {scaling}"
        )
    return scaling


def _float_tag(value: float) -> str:
    return (
        format(float(value), ".9g")
        .replace("-", "m")
        .replace("+", "p")
        .replace(".", "d")
    )


def _validate_common(
    values: mx.array,
    norm_weight: mx.array,
    inv_freq: mx.array,
    *,
    expected_ndim: int,
) -> tuple[int, int]:
    _require_metal()
    if values.ndim != expected_ndim or int(values.shape[0]) != 1:
        shape = "[1,S,H,D]" if expected_ndim == 4 else "[1,T,D]"
        raise ValueError(f"values must have shape {shape}, got {tuple(values.shape)}")
    if values.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"values must be float16, bfloat16, or float32; got {values.dtype}"
        )
    if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != int(values.shape[-1]):
        raise ValueError(
            "norm_weight must be one head-dimension vector; got "
            f"{tuple(norm_weight.shape)} for D={int(values.shape[-1])}"
        )
    if norm_weight.dtype != values.dtype:
        raise TypeError(
            "exact fused RMSNorm requires values and norm_weight to share a dtype; "
            f"got {values.dtype} and {norm_weight.dtype}"
        )
    if inv_freq.ndim != 1 or inv_freq.dtype != mx.float32:
        raise TypeError(
            "inv_freq must be a one-dimensional float32 array; "
            f"got shape={tuple(inv_freq.shape)}, dtype={inv_freq.dtype}"
        )

    head_dim = int(values.shape[-1])
    rotary_dim = 2 * int(inv_freq.shape[0])
    if not (0 < head_dim <= _MAX_EXACT_HEAD_DIM):
        raise ValueError(
            f"head_dim must be in [1,{_MAX_EXACT_HEAD_DIM}], got {head_dim}"
        )
    if not (0 < rotary_dim <= head_dim) or rotary_dim % 2:
        raise ValueError(
            "rotary_dim=2*len(inv_freq) must be positive, even, and no larger "
            f"than head_dim; got rotary_dim={rotary_dim}, head_dim={head_dim}"
        )
    return head_dim, rotary_dim


def qsa_indexer_prepare_supported(
    values: mx.array,
    norm_weight: mx.array,
    inv_freq: mx.array,
    *,
    expected_ndim: int,
) -> bool:
    """Return the static eligibility result without hiding kernel failures."""

    try:
        _validate_common(
            values,
            norm_weight,
            inv_freq,
            expected_ndim=expected_ndim,
        )
    except (RuntimeError, TypeError, ValueError):
        return False
    return True


@lru_cache(maxsize=128)
def _prepare_queries_kernel(
    heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    attention_scaling: float,
    dtype: mx.Dtype,
    float32_out: bool = False,
):
    half_rotary = rotary_dim // 2
    header = f"""
        #include <metal_stdlib>
        using namespace metal;
        constant constexpr uint HEADS = {heads};
        constant constexpr uint HEAD_DIM = {head_dim};
        constant constexpr uint ROTARY_DIM = {rotary_dim};
        constant constexpr uint HALF_ROTARY = {half_rotary};
        constant constexpr float RMS_EPS = {float(eps)!r}f;
        constant constexpr float ROPE_ATTENTION_SCALE = {float(attention_scaling)!r}f;
    """
    source = _METAL["_prepare_queries_kernel.source"]
    name = (
        f"mtplx_qsa_prepare_q_h{heads}_d{head_dim}_r{rotary_dim}_"
        f"s{_float_tag(attention_scaling)}_{_dtype_tag(dtype)}"
    )
    if float32_out:
        # Launch cut ``qsa_idx_f32``: the score product reads these queries as
        # float32, so each value is stored as the float32 of the element-type
        # value the kernel above stores (the cast that followed it, moved into
        # the store).  Same arithmetic, same rounding to the element type.
        stores = (
            (
                "static_cast<T>(first_cosine - second_sine);",
                "float(static_cast<T>(first_cosine - second_sine));",
            ),
            (
                "static_cast<T>(second_cosine + first_sine);",
                "float(static_cast<T>(second_cosine + first_sine));",
            ),
            (
                "prepared_q[out_base + dim] = normalized;",
                "prepared_q[out_base + dim] = float(normalized);",
            ),
        )
        for before, after in stores:
            if source.count(before) != 1:
                raise RuntimeError("qsa prepare kernel: a store to rewrite was not found")
            source = source.replace(before, after)
        name += "_of32"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["raw_q", "norm_weight", "inv_freq", "pos_start"],
        output_names=["prepared_q"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def qsa_indexer_prepare_queries_metal(
    raw_q: mx.array,
    norm_weight: mx.array,
    inv_freq: mx.array,
    *,
    pos_start: int | mx.array,
    eps: float,
    attention_scaling: float = 1.0,
    float32_out: bool = False,
) -> mx.array:
    """Fuse query RMSNorm and partial RoPE into one Metal dispatch.

    ``float32_out`` returns the same values as float32 (each the float32 of
    the element-type result), for a consumer that would cast them.

    ``raw_q`` and the result have shape ``[1,S,H,D]``.  ``pos_start`` may be
    a one-element int32 array so a compiled graph can replay at new absolute
    positions without baking an offset into its trace.  It is a ROTARY
    position, not a KV index: the fixed verify lane passes its bank's rotary
    origin, which for an image request is the logical offset plus the
    request's image delta (``graphbank.TensorOffsetQSACache.rope_offset``).
    """

    head_dim, rotary_dim = _validate_common(
        raw_q,
        norm_weight,
        inv_freq,
        expected_ndim=4,
    )
    rows = int(raw_q.shape[1])
    heads = int(raw_q.shape[2])
    if rows <= 0 or heads <= 0:
        raise ValueError(f"raw_q dimensions must be positive, got {tuple(raw_q.shape)}")
    start = _as_i32_scalar(pos_start, "pos_start")
    rope_scale = _attention_scaling(attention_scaling)
    kernel = _prepare_queries_kernel(
        heads,
        head_dim,
        rotary_dim,
        float(eps),
        rope_scale,
        raw_q.dtype,
        bool(float32_out),
    )
    row_tgs = min(rows, MAX_METAL_GRID_TGS)
    head_tgs = min(heads, MAX_METAL_GRID_TGS)
    return kernel(
        inputs=[raw_q, norm_weight, inv_freq, start],
        template=[("T", raw_q.dtype)],
        grid=(row_tgs * _SIMD, head_tgs, 1),
        threadgroup=(_SIMD, 1, 1),
        output_shapes=[tuple(raw_q.shape)],
        output_dtypes=[mx.float32 if float32_out else raw_q.dtype],
    )[0]


@lru_cache(maxsize=128)
def _pool_keys_kernel(
    head_dim: int,
    rotary_dim: int,
    ratio: int,
    eps: float,
    attention_scaling: float,
    dtype: mx.Dtype,
):
    half_rotary = rotary_dim // 2
    header = f"""
        #include <metal_stdlib>
        using namespace metal;
        constant constexpr uint HEAD_DIM = {head_dim};
        constant constexpr uint ROTARY_DIM = {rotary_dim};
        constant constexpr uint HALF_ROTARY = {half_rotary};
        constant constexpr uint RATIO = {ratio};
        constant constexpr float RMS_EPS = {float(eps)!r}f;
        constant constexpr float ROPE_ATTENTION_SCALE = {float(attention_scaling)!r}f;
    """
    source = _METAL["_pool_keys_kernel.source"]
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_pool_k_d{head_dim}_r{rotary_dim}_c{ratio}_"
            f"s{_float_tag(attention_scaling)}_{_dtype_tag(dtype)}"
        ),
        input_names=["raw_keys", "norm_weight", "inv_freq", "block_start"],
        output_names=["pooled"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def qsa_indexer_pool_keys_metal(
    raw_keys: mx.array,
    norm_weight: mx.array,
    inv_freq: mx.array,
    *,
    block_start: int | mx.array,
    compress_ratio: int,
    eps: float,
    attention_scaling: float = 1.0,
) -> mx.array:
    """Fuse completed-block mean, RMSNorm, and partial RoPE.

    ``raw_keys`` is the exact completed range ``[1,N*ratio,D]`` and the result
    is ``[1,N,D]``.  Output row zero represents absolute block
    ``block_start``.  A tensor block start keeps the absolute position dynamic
    under ``mx.compile``.
    """

    head_dim, rotary_dim = _validate_common(
        raw_keys,
        norm_weight,
        inv_freq,
        expected_ndim=3,
    )
    ratio = int(compress_ratio)
    if ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {ratio}")
    token_count = int(raw_keys.shape[1])
    if token_count <= 0 or token_count % ratio:
        raise ValueError(
            "raw_keys token count must be a positive multiple of "
            f"compress_ratio={ratio}; got {token_count}"
        )
    blocks = token_count // ratio
    start = _as_i32_scalar(block_start, "block_start")
    rope_scale = _attention_scaling(attention_scaling)
    kernel = _pool_keys_kernel(
        head_dim,
        rotary_dim,
        ratio,
        float(eps),
        rope_scale,
        raw_keys.dtype,
    )
    block_tgs = min(blocks, MAX_METAL_GRID_TGS)
    return kernel(
        inputs=[raw_keys, norm_weight, inv_freq, start],
        template=[("T", raw_keys.dtype)],
        grid=(block_tgs * _SIMD, 1, 1),
        threadgroup=(_SIMD, 1, 1),
        output_shapes=[(1, blocks, head_dim)],
        output_dtypes=[raw_keys.dtype],
    )[0]


def _float32_out_probe() -> str | None:
    """The float32 store against the element-type store and its cast, bit for bit."""

    from mtplx.kernels import gdn_conv_norm, launch_cuts

    heads, dim = 4, 128
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    for dtype in gdn_conv_norm.gdn_probe_dtypes():
        weight = (1.0 + 0.1 * mx.random.normal((dim,), key=mx.random.key(3))).astype(dtype)
        for rows in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 25):
            for start in (0, 131_071):
                keys = mx.random.split(mx.random.key(977 * rows + start % 7), 2)
                # The queries as the model has them: the first columns of the
                # indexer projection's rows, a strided view.
                wide = (mx.random.normal((1, rows, heads * dim + dim), key=keys[0]) * 3.0).astype(dtype)
                raw = wide[..., : heads * dim].reshape(1, rows, heads, dim)
                position = mx.array([start], dtype=mx.int32)
                common = dict(pos_start=position, eps=1e-6, attention_scaling=1.0)
                want = qsa_indexer_prepare_queries_metal(raw, weight, inv_freq, **common).astype(mx.float32)
                got = qsa_indexer_prepare_queries_metal(raw, weight, inv_freq, float32_out=True, **common)
                mx.eval(want, got)
                if not launch_cuts.bits_equal(want, got):
                    return f"float32 queries differ at {rows} rows, position {start}, {dtype}"
    return None


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    launch_cuts.register(
        "qsa_idx_f32",
        "A",
        "indexer queries stored as float32 by the preparation kernel (one cast per attention layer)",
        _float32_out_probe,
    )


_register_cuts()
