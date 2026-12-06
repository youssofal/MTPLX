# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room fused dense QSA verify kernels for MTPLX (Class A / exact).

Targets the short/medium-context dense QSA regime (``(cache_offset + rows) //
compress_ratio <= block_topk``, covering all prompts and sessions through ~2K
context) as well as general split-K dense causal verification for ``M = 1..16``,
``head_dim = 256`` (and ``128``), ``n_q_heads in (16, 24)``, ``n_kv_heads = 2``
(and arbitrary GQA ratios).

Provides four building blocks (all static-shape, ``mx.compile`` and native
``ReplaySite`` compatible):

1. :func:`dense_qsa_shortcut_eligible`: exact predicate deciding when every
   complete QSA block fits inside ``block_topk`` (making indexer Q RoPE,
   pooled-key scoring, argpartition, and mask construction mathematically
   redundant — only raw indexer key cache append is needed).
2. :class:`FusedQSAInputProjection` / :func:`fuse_qsa_qkv_projections`: fuses
   ``q_proj + k_proj + v_proj (+ index_qk_proj or index_k_only)`` into one
   single-input QMV/GEMM dispatch per QSA layer (40 launches -> 10 launches).
3. :func:`fused_qk_norm_mrope`: single-launch bit-exact ``q/k RMSNorm`` +
   partial RoPE / 3-axis M-RoPE for ``head_dim = 256`` (and ``128``),
   ``rotary_dim = 64`` (or any even rotary dim), writing head-major
   ``[1, H, M, D]`` directly without transpose copies.  Reproduces MLX's
   2-simdgroup ``rms_single_row`` reduction tree for ``D = 256`` in a single
   simdgroup (0 bit mismatches vs ``nn.RMSNorm`` + ``_apply_partial_rope``).
4. :func:`qsa_dense_verify_fused`: clean-room 1-launch (``kv_len <= 256``) or
   2-launch split-K flash (``kv_len > 256``) fused dense causal SDPA +
   in-register ``sigmoid(gate)`` multiply directly into ``[1, M, Hq * D]``.
   Handles all ``M = 1..16`` and all query heads in one dispatch with zero
   head-chunk splitting, zero transpose/concat copies, and zero separate
   epilogue launch.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "DEFAULT_SHORT_KV_THRESHOLD",
    "FusedQSAInputProjection",
    "MAX_METAL_GRID_TGS",
    "choose_n_splits",
    "dense_qsa_max_tokens",
    "dense_qsa_shortcut_eligible",
    "fuse_qsa_qkv_projections",
    "fused_qk_norm_mrope",
    "qsa_dense_verify_dispatch_geometry",
    "qsa_dense_verify_fused",
    "qsa_dense_verify_supported",
]

DEFAULT_SHORT_KV_THRESHOLD = 256
MAX_METAL_GRID_TGS = 65535
_SUPPORTED_ATTN_DTYPES = (mx.bfloat16, mx.float16)
_SUPPORTED_ROPE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_SUPPORTED_HEAD_DIMS = (128, 256)
_SIMD = 32

_METAL_HEADER = """
#include <metal_stdlib>
using namespace metal;
constant constexpr float MTPLX_LOG2E = 1.4426950408889634f;
"""

# Exact bit-for-bit match to MLX mx.sigmoid across all 65,536 bf16 and fp16 values
# with zero lookup-table memory and zero extra buffer bindings.
_EXACT_SIGMOID_HELPER = """
template <typename T>
inline T mtplx_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}
"""


def _dtype_tag(dtype: mx.Dtype) -> str:
    return {
        mx.bfloat16: "bf16",
        mx.float16: "f16",
        mx.float32: "f32",
    }[dtype]


def _float_tag(value: float) -> str:
    return (
        format(float(value), ".9g")
        .replace("-", "m")
        .replace("+", "p")
        .replace(".", "d")
    )


def _as_i32_scalar_or_batch(
    value: int | Sequence[int] | mx.array,
    batch_size: int,
    name: str,
) -> tuple[mx.array, bool]:
    """Normalize a host int, 1-element int32 array, or per-batch ``[B]`` int32 array."""

    if isinstance(value, mx.array):
        if value.dtype != mx.int32:
            raise TypeError(f"{name} tensor must be int32, got {value.dtype} {tuple(value.shape)}")
        if int(value.size) == 1:
            return value.reshape((1,)), False
        if int(value.size) == batch_size and value.ndim <= 1:
            return mx.contiguous(value.reshape((batch_size,))), True
        raise TypeError(
            f"{name} tensor must have 1 or {batch_size} int32 elements, got {tuple(value.shape)}"
        )
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return mx.array([int(value[0])], dtype=mx.int32), False
        if len(value) == batch_size:
            return mx.array([int(x) for x in value], dtype=mx.int32), True
        raise ValueError(f"{name} sequence must have length 1 or {batch_size}, got {len(value)}")
    return mx.array([int(value)], dtype=mx.int32), False


def _as_i32_scalar(value: int | mx.array, name: str) -> mx.array:
    """Normalize a host int or traced 1-element int32 array without syncing."""

    arr, _ = _as_i32_scalar_or_batch(value, 1, name)
    return arr


def _require_metal_gpu(op_name: str) -> None:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(f"{op_name} requires an available Metal GPU")


# ---------------------------------------------------------------------------
# 1. Dense QSA shortcut eligibility
# ---------------------------------------------------------------------------


def dense_qsa_max_tokens(compress_ratio: int, block_topk: int) -> int:
    """Largest total KV token count where every complete block fits in ``block_topk``."""

    r = int(compress_ratio)
    k = int(block_topk)
    if r <= 0 or k <= 0:
        return 0
    return (k + 1) * r - 1


def dense_qsa_shortcut_eligible(
    cache_offset: int,
    rows: int,
    compress_ratio: int,
    block_topk: int,
) -> bool:
    """Return True when dense causal attention is mathematically identical to QSA.

    After appending ``rows`` tokens starting at ``cache_offset``, the newest
    query row sees ``total_tokens = cache_offset + rows`` tokens and
    ``complete_blocks = total_tokens // compress_ratio`` complete pooled blocks.
    Whenever ``complete_blocks <= block_topk``, every visible complete block is
    selected alongside the incomplete tail, so indexer Q RoPE, pooled-key
    scoring, top-k argpartition, and dense mask construction are redundant and
    only raw indexer key cache append is needed.
    """

    off = int(cache_offset)
    r_rows = int(rows)
    ratio = int(compress_ratio)
    topk = int(block_topk)
    if off < 0 or r_rows <= 0 or ratio <= 0 or topk <= 0:
        return False
    return ((off + r_rows) // ratio) <= topk


# ---------------------------------------------------------------------------
# 2. Fused single-input Q/K/V (+ indexer) projection helper
# ---------------------------------------------------------------------------


class FusedQSAInputProjection(nn.Module):
    """Row-concatenated Q/K/V (+ optional indexer QK or K-only) single-input projection.

    Replaces up to 4 separate QMVs/GEMMs per QSA layer with one shared-input
    projection.  Bit-exact per output row because each output row retains its
    exact quantization groups and dot product.  Compatible with ``mx.compile``
    and native ``ReplaySite``.
    """

    def __init__(
        self,
        weight: mx.array,
        splits: Sequence[int],
        *,
        scales: Optional[mx.array] = None,
        biases: Optional[mx.array] = None,
        bias: Optional[mx.array] = None,
        group_size: Optional[int] = None,
        bits: Optional[int] = None,
        mode: str = "affine",
    ) -> None:
        super().__init__()
        self.weight = weight
        self._splits = [int(s) for s in splits]
        self._quantized = scales is not None
        if self._quantized:
            self.scales = scales
            if biases is not None:
                self.biases = biases
            self.group_size = int(group_size)
            self.bits = int(bits)
            self.mode = str(mode)
        else:
            if bias is not None:
                self.bias = bias

    def __call__(self, x: mx.array) -> list[mx.array]:
        if self._quantized:
            y = mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=getattr(self, "biases", None),
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            y = x @ self.weight.T
            if "bias" in self:
                y = y + self.bias
        return mx.split(y, self._splits, axis=-1)


def fuse_qsa_qkv_projections(
    q_proj: nn.Module,
    k_proj: nn.Module,
    v_proj: nn.Module,
    index_qk_proj: Optional[nn.Module] = None,
    *,
    index_k_only: bool = False,
    index_k_dim: Optional[int] = None,
) -> Optional[FusedQSAInputProjection]:
    """Build a :class:`FusedQSAInputProjection` from QSA layer projections, or ``None``.

    Supports both ``nn.QuantizedLinear`` (matching ``bits``, ``group_size``,
    ``mode``, no bias) and dense ``nn.Linear``.  When ``index_k_only=True`` and
    ``index_qk_proj`` is given (dense shortcut regime), only the trailing
    ``index_k_dim`` rows of ``index_qk_proj`` are fused, eliminating indexer Q
    projection work as well.
    """

    projs: list[tuple[nn.Module, Optional[int]]] = [
        (q_proj, None),
        (k_proj, None),
        (v_proj, None),
    ]
    if index_qk_proj is not None:
        if index_k_only:
            if index_k_dim is None or int(index_k_dim) <= 0:
                raise ValueError("index_k_dim must be a positive int when index_k_only=True")
            projs.append((index_qk_proj, int(index_k_dim)))
        else:
            projs.append((index_qk_proj, None))

    is_quant = [hasattr(p, "scales") and getattr(p, "scales", None) is not None for p, _ in projs]
    if all(is_quant):
        # Verify matching quantization pack geometry across all fused members.
        bits0 = int(projs[0][0].bits)
        gs0 = int(projs[0][0].group_size)
        mode0 = str(getattr(projs[0][0], "mode", "affine"))
        w_cols0 = int(projs[0][0].weight.shape[-1])
        s_cols0 = int(projs[0][0].scales.shape[-1])
        has_biases0 = getattr(projs[0][0], "biases", None) is not None
        ws, ss, bs, row_counts = [], [], [], []
        for mod, tail_rows in projs:
            if getattr(mod, "bias", None) is not None:
                return None
            if (
                int(mod.bits) != bits0
                or int(mod.group_size) != gs0
                or str(getattr(mod, "mode", "affine")) != mode0
                or int(mod.weight.shape[-1]) != w_cols0
                or int(mod.scales.shape[-1]) != s_cols0
                or (getattr(mod, "biases", None) is not None) != has_biases0
            ):
                return None
            w = mod.weight[-tail_rows:] if tail_rows is not None else mod.weight
            s = mod.scales[-tail_rows:] if tail_rows is not None else mod.scales
            ws.append(w)
            ss.append(s)
            if has_biases0:
                b = mod.biases[-tail_rows:] if tail_rows is not None else mod.biases
                bs.append(b)
            row_counts.append(int(w.shape[0]))
        splits = [sum(row_counts[: i + 1]) for i in range(len(row_counts) - 1)]
        return FusedQSAInputProjection(
            mx.concatenate(ws, axis=0),
            splits,
            scales=mx.concatenate(ss, axis=0),
            biases=mx.concatenate(bs, axis=0) if has_biases0 else None,
            group_size=gs0,
            bits=bits0,
            mode=mode0,
        )

    if any(is_quant):
        return None

    # Dense nn.Linear path.
    in_dim0 = int(projs[0][0].weight.shape[-1])
    dtype0 = projs[0][0].weight.dtype
    any_bias = any(getattr(p, "bias", None) is not None for p, _ in projs)
    ws, biases_dense, row_counts = [], [], []
    for mod, tail_rows in projs:
        if int(mod.weight.shape[-1]) != in_dim0 or mod.weight.dtype != dtype0:
            return None
        w = mod.weight[-tail_rows:] if tail_rows is not None else mod.weight
        ws.append(w)
        r = int(w.shape[0])
        row_counts.append(r)
        if any_bias:
            mb = getattr(mod, "bias", None)
            if mb is None:
                biases_dense.append(mx.zeros((r,), dtype=dtype0))
            else:
                biases_dense.append(mb[-tail_rows:] if tail_rows is not None else mb)
    splits = [sum(row_counts[: i + 1]) for i in range(len(row_counts) - 1)]
    return FusedQSAInputProjection(
        mx.concatenate(ws, axis=0),
        splits,
        bias=mx.concatenate(biases_dense, axis=0) if any_bias else None,
    )


# ---------------------------------------------------------------------------
# 3. Single-launch bit-exact Q/K RMSNorm + partial RoPE / M-RoPE
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _qk_norm_mrope_kernel(
    rows: int,
    heads_q: int,
    heads_k: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    attention_scaling: float,
    dtype: mx.Dtype,
    head_major: bool,
    use_mrope: bool,
    per_batch_pos: bool = False,
    mrope_3d: bool = False,
):
    half_rotary = rotary_dim // 2
    header = (
        _METAL_HEADER
        + f"constant constexpr uint ROWS = {rows}u;\n"
        + f"constant constexpr uint HQ = {heads_q}u;\n"
        + f"constant constexpr uint HK = {heads_k}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr uint ROTARY_DIM = {rotary_dim}u;\n"
        + f"constant constexpr uint HALF_ROTARY = {half_rotary}u;\n"
        + f"constant constexpr float RMS_EPS = {float(eps)!r}f;\n"
        + f"constant constexpr float ROPE_ATTENTION_SCALE = {float(attention_scaling)!r}f;\n"
        + f"constant constexpr bool HEAD_MAJOR = {'true' if head_major else 'false'};\n"
        + f"constant constexpr bool USE_MROPE = {'true' if use_mrope else 'false'};\n"
        + f"constant constexpr bool PER_BATCH_POS = {'true' if per_batch_pos else 'false'};\n"
        + f"constant constexpr bool MROPE_3D = {'true' if mrope_3d else 'false'};\n"
    )

    if use_mrope:
        input_names = ["q", "k", "q_nw", "k_nw", "inv_freq", "positions3", "mrope_axes"]
        if mrope_3d:
            pos_expr = """
                const uint axis = uint(mrope_axes[(size_t)pair * mrope_axes_strides[0]]);
                const float position = float(positions3[
                    (size_t)axis * positions3_strides[0] +
                    (size_t)b * positions3_strides[1] +
                    (size_t)row * positions3_strides[2]
                ]);
            """
        else:
            pos_expr = """
                const uint axis = uint(mrope_axes[(size_t)pair * mrope_axes_strides[0]]);
                const float position = float(positions3[
                    (size_t)axis * positions3_strides[0] +
                    (size_t)row * positions3_strides[1]
                ]);
            """
    else:
        input_names = ["q", "k", "q_nw", "k_nw", "inv_freq", "pos_start"]
        pos_expr = """
            const float position = float(pos_start[PER_BATCH_POS ? b : 0u] + int(row));
        """

    source = f"""
        const uint slot = threadgroup_position_in_grid.x;
        const uint row0 = threadgroup_position_in_grid.y;
        const uint row_stride = threadgroups_per_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;

        for (uint row = row0; row < ROWS; row += row_stride) {{
            device const T* src;
            device const T* nw;
            device T* dst;
            size_t d_stride;
            size_t nw_stride;

            if (slot < HQ) {{
                src = q + (size_t)b * (size_t)q_strides[0]
                        + (size_t)row * (size_t)q_strides[1]
                        + (size_t)slot * (size_t)q_strides[2];
                d_stride = (size_t)q_strides[3];
                nw = q_nw;
                nw_stride = (size_t)q_nw_strides[0];
                if (HEAD_MAJOR) {{
                    dst = q_out + (((size_t)b * HQ + slot) * ROWS + row) * HEAD_DIM;
                }} else {{
                    dst = q_out + (((size_t)b * ROWS + row) * HQ + slot) * HEAD_DIM;
                }}
            }} else {{
                const uint kh = slot - HQ;
                src = k + (size_t)b * (size_t)k_strides[0]
                        + (size_t)row * (size_t)k_strides[1]
                        + (size_t)kh * (size_t)k_strides[2];
                d_stride = (size_t)k_strides[3];
                nw = k_nw;
                nw_stride = (size_t)k_nw_strides[0];
                if (HEAD_MAJOR) {{
                    dst = k_out + (((size_t)b * HK + kh) * ROWS + row) * HEAD_DIM;
                }} else {{
                    dst = k_out + (((size_t)b * ROWS + row) * HK + kh) * HEAD_DIM;
                }}
            }}

            // Reproduce MLX rms_single_row's exact 128-wide simdgroup reduction tree:
            // each 128-element chunk reduces 4 contiguous elements per lane via its
            // own simd_sum, and chunks sum in ascending order. For D=256 this matches
            // MLX's 2-simdgroup (64-thread) RMSNorm bit-for-bit with zero barriers.
            float square_sum = 0.0f;
            for (uint chunk = 0u; chunk < HEAD_DIM; chunk += 128u) {{
                float acc = 0.0f;
                const uint lane_base = chunk + lane * 4u;
                if (d_stride == 1u) {{
                    for (uint i = 0u; i < 4u; ++i) {{
                        const uint dim = lane_base + i;
                        if (dim < HEAD_DIM) {{
                            const float v = float(src[dim]);
                            acc += v * v;
                        }}
                    }}
                }} else {{
                    for (uint i = 0u; i < 4u; ++i) {{
                        const uint dim = lane_base + i;
                        if (dim < HEAD_DIM) {{
                            const float v = float(src[(size_t)dim * d_stride]);
                            acc += v * v;
                        }}
                    }}
                }}
                square_sum += simd_sum(acc);
            }}
            const float inv_rms = metal::precise::rsqrt(square_sum / float(HEAD_DIM) + RMS_EPS);

            // Partial non-interleaved (rotate-half) RoPE / M-RoPE on [0, ROTARY_DIM).
            for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {{
                const T first_norm =
                    nw[(size_t)pair * nw_stride] *
                    static_cast<T>(float(src[(size_t)pair * d_stride]) * inv_rms);
                const T second_norm =
                    nw[(size_t)(pair + HALF_ROTARY) * nw_stride] *
                    static_cast<T>(float(src[(size_t)(pair + HALF_ROTARY) * d_stride]) * inv_rms);

                {pos_expr}

                const float theta =
                    position * float(inv_freq[(size_t)pair * inv_freq_strides[0]]);
                const float cosine = metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
                const float sine = metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;

                // Keep distinct fp32 products to avoid FMA contraction drift on bf16 cutoffs.
                const float first = float(first_norm);
                const float second = float(second_norm);
                const float fc = first * cosine;
                const float ss = second * sine;
                const float sc = second * cosine;
                const float fs = first * sine;
                dst[pair] = static_cast<T>(fc - ss);
                dst[pair + HALF_ROTARY] = static_cast<T>(sc + fs);
            }}

            // Normalized pass-through dimensions [ROTARY_DIM, HEAD_DIM).
            for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {{
                dst[dim] =
                    nw[(size_t)dim * nw_stride] *
                    static_cast<T>(float(src[(size_t)dim * d_stride]) * inv_rms);
            }}
        }}
    """
    layout_tag = "hm" if head_major else "rm"
    mode_tag = "mrope3" if (use_mrope and mrope_3d) else ("mrope" if use_mrope else ("textb" if per_batch_pos else "text"))
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_qk_norm_{mode_tag}_{layout_tag}_r{rows}_"
            f"hq{heads_q}_hk{heads_k}_d{head_dim}_rot{rotary_dim}_"
            f"s{_float_tag(attention_scaling)}_{_dtype_tag(dtype)}"
        ),
        input_names=input_names,
        output_names=["q_out", "k_out"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def fused_qk_norm_mrope(
    q: mx.array,
    k: mx.array,
    q_norm_weight: mx.array,
    k_norm_weight: mx.array,
    inv_freq: mx.array,
    *,
    pos_start: int | Sequence[int] | mx.array = 0,
    eps: float = 1e-6,
    attention_scaling: float = 1.0,
    positions3: Optional[mx.array] = None,
    mrope_axes: Optional[mx.array] = None,
    head_major: bool = True,
) -> tuple[mx.array, mx.array]:
    """Single-launch bit-exact ``q/k RMSNorm`` + partial RoPE / 3-axis M-RoPE.

    Supports ``B >= 1`` (concurrent batching ``B=1..16``) and arbitrary row
    counts up to ``1,048,576+`` with every Metal threadgroup axis strictly
    bounded by ``65,535`` and 64-bit ``size_t`` buffer indexing.

    Inputs:
      * ``q``: ``[B, M, Hq, D]`` (contiguous or strided view, e.g. first half of ``q_proj``)
      * ``k``: ``[B, M, Hkv, D]`` (contiguous or strided)
      * ``q_norm_weight``, ``k_norm_weight``: ``[D]`` matching ``q.dtype``
      * ``inv_freq``: ``[rotary_dim // 2]`` ``float32``
      * ``pos_start``: Python ``int``, 1-element ``int32`` array, or per-slot ``[B]`` ``int32``
      * ``positions3`` + ``mrope_axes``: optional ``[3, M]`` (or ``[3, B, M]``) ``int32``
        and ``[rotary_dim // 2]`` ``int32`` for explicit 3-axis M-RoPE
      * ``head_major``: if True (default), writes ``[B, Hq, M, D]`` and ``[B, Hkv, M, D]``
        directly for SDPA and KV-cache append with zero transpose copies; if False,
        writes ``[B, M, Hq, D]`` and ``[B, M, Hkv, D]``.
    """

    _require_metal_gpu("fused_qk_norm_mrope")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must be [B, M, H, D]; got q={tuple(q.shape)}, k={tuple(k.shape)}")
    batch_size = int(q.shape[0])
    if batch_size <= 0 or batch_size > MAX_METAL_GRID_TGS or int(k.shape[0]) != batch_size:
        raise ValueError(f"q and k batch sizes must match and be in [1, {MAX_METAL_GRID_TGS}]; got q={tuple(q.shape)}, k={tuple(k.shape)}")
    dtype = q.dtype
    if dtype not in _SUPPORTED_ROPE_DTYPES:
        raise TypeError(f"fused_qk_norm_mrope supports bf16/fp16/fp32, got {dtype}")
    if k.dtype != dtype or q_norm_weight.dtype != dtype or k_norm_weight.dtype != dtype:
        raise TypeError(
            f"q, k, q_norm_weight, and k_norm_weight must share dtype; got "
            f"{q.dtype}, {k.dtype}, {q_norm_weight.dtype}, {k_norm_weight.dtype}"
        )
    rows = int(q.shape[1])
    heads_q = int(q.shape[2])
    head_dim = int(q.shape[3])
    heads_k = int(k.shape[2])
    if int(k.shape[1]) != rows or int(k.shape[3]) != head_dim:
        raise ValueError(f"q and k must agree on M and D; got q={tuple(q.shape)}, k={tuple(k.shape)}")
    if rows <= 0 or heads_q <= 0 or heads_k <= 0 or head_dim <= 0:
        raise ValueError(f"dimensions must be positive; got q={tuple(q.shape)}, k={tuple(k.shape)}")
    if (heads_q + heads_k) > MAX_METAL_GRID_TGS:
        raise ValueError(f"heads_q + heads_k = {heads_q + heads_k} exceeds Metal grid limit {MAX_METAL_GRID_TGS}")
    if tuple(q_norm_weight.shape) != (head_dim,) or tuple(k_norm_weight.shape) != (head_dim,):
        raise ValueError(
            f"norm weights must have shape ({head_dim},); got "
            f"{tuple(q_norm_weight.shape)} and {tuple(k_norm_weight.shape)}"
        )
    if inv_freq.ndim != 1 or inv_freq.dtype != mx.float32:
        raise TypeError(f"inv_freq must be 1-D float32, got {tuple(inv_freq.shape)} {inv_freq.dtype}")
    rotary_dim = 2 * int(inv_freq.shape[0])
    if rotary_dim <= 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0:
        raise ValueError(f"rotary_dim={rotary_dim} must be even and in (0, {head_dim}]")
    scale = float(attention_scaling)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"attention_scaling must be finite and positive, got {scale}")

    use_mrope = positions3 is not None
    per_batch_pos = False
    mrope_3d = False
    if use_mrope:
        if mrope_axes is None:
            raise ValueError("mrope_axes must be provided when positions3 is given")
        if positions3.ndim == 2 and int(positions3.shape[0]) == 3 and int(positions3.shape[1]) == rows:
            mrope_3d = False
        elif (
            positions3.ndim == 3
            and int(positions3.shape[0]) == 3
            and int(positions3.shape[1]) == batch_size
            and int(positions3.shape[2]) == rows
        ):
            mrope_3d = True
        else:
            raise ValueError(
                f"positions3 must have shape (3, {rows}) or (3, {batch_size}, {rows}), got {tuple(positions3.shape)}"
            )
        if mrope_axes.ndim != 1 or int(mrope_axes.shape[0]) != rotary_dim // 2:
            raise ValueError(
                f"mrope_axes must have shape ({rotary_dim // 2},), got {tuple(mrope_axes.shape)}"
            )
        pos3_i32 = positions3.astype(mx.int32) if positions3.dtype != mx.int32 else positions3
        axes_i32 = mrope_axes.astype(mx.int32) if mrope_axes.dtype != mx.int32 else mrope_axes
        inputs = [q, k, q_norm_weight, k_norm_weight, inv_freq, pos3_i32, axes_i32]
    else:
        start, per_batch_pos = _as_i32_scalar_or_batch(pos_start, batch_size, "pos_start")
        inputs = [q, k, q_norm_weight, k_norm_weight, inv_freq, start]

    kernel = _qk_norm_mrope_kernel(
        rows,
        heads_q,
        heads_k,
        head_dim,
        rotary_dim,
        float(eps),
        scale,
        dtype,
        bool(head_major),
        use_mrope,
        per_batch_pos,
        mrope_3d,
    )
    q_shape = (batch_size, heads_q, rows, head_dim) if head_major else (batch_size, rows, heads_q, head_dim)
    k_shape = (batch_size, heads_k, rows, head_dim) if head_major else (batch_size, rows, heads_k, head_dim)
    grid_rows = min(rows, MAX_METAL_GRID_TGS)
    q_out, k_out = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=((heads_q + heads_k) * _SIMD, grid_rows, batch_size),
        threadgroup=(_SIMD, 1, 1),
        output_shapes=[q_shape, k_shape],
        output_dtypes=[dtype, dtype],
    )
    return q_out, k_out


# ---------------------------------------------------------------------------
# 4. Fused dense causal SDPA + sigmoid(gate) Metal kernels
# ---------------------------------------------------------------------------


def qsa_dense_verify_supported(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    gate: mx.array,
) -> bool:
    """Return True when the fused dense causal SDPA + gate kernel supports these tensors."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    batch_size = int(q.shape[0])
    if not (1 <= batch_size <= 64) or int(k.shape[0]) != batch_size or int(v.shape[0]) != batch_size:
        return False
    dtype = q.dtype
    if dtype not in _SUPPORTED_ATTN_DTYPES:
        return False
    if k.dtype != dtype or v.dtype != dtype or gate.dtype != dtype:
        return False
    _, hq, rows, head_dim = (int(x) for x in q.shape)
    _, hkv, k_cap, kd = (int(x) for x in k.shape)
    if head_dim not in _SUPPORTED_HEAD_DIMS or kd != head_dim:
        return False
    if tuple(v.shape) != (batch_size, hkv, k_cap, head_dim):
        return False
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        return False
    if not (1 <= rows <= 16) or k_cap <= 0:
        return False
    if hq * rows > MAX_METAL_GRID_TGS:
        return False
    if gate.ndim == 4:
        return tuple(int(x) for x in gate.shape) == (batch_size, rows, hq, head_dim)
    if gate.ndim == 3:
        return tuple(int(x) for x in gate.shape) == (batch_size, rows, hq * head_dim)
    return False


def choose_n_splits(
    kv_capacity: int,
    heads_q: int,
    heads_kv: int,
    rows: int,
    *,
    batch_size: int = 1,
    short_kv_threshold: int = DEFAULT_SHORT_KV_THRESHOLD,
) -> int:
    """Choose static split-K factor (``1`` = single-launch, ``>= 2`` = 2-launch).

    Depends ONLY on static tensor geometry (never on dynamic runtime ``kv_len``
    values), keeping compiled traces and ``ReplaySite`` captures 100% static.
    Always bounded strictly by ``MAX_METAL_GRID_TGS`` (65,535).
    """

    cap = int(kv_capacity)
    hq = int(heads_q)
    hkv = int(heads_kv)
    m = int(rows)
    bsz = max(1, int(batch_size))
    gqa = max(1, hq // max(1, hkv))

    if cap <= int(short_kv_threshold):
        return 1

    # Pass-1 launches hkv * gqa_groups * batch_size * (m / m_tile) * n_splits threadgroups.
    sg_per_tg = gqa if gqa <= 16 else 8
    gqa_groups = (gqa + sg_per_tg - 1) // sg_per_tg
    m_tile = 2 if (m >= 2 and (m % 2) == 0) else 1
    base_tgs = hkv * gqa_groups * bsz * (m // m_tile)

    max_useful_splits = max(2, min(cap // 32, MAX_METAL_GRID_TGS))
    if cap >= 32_768:
        target_tgs = 256
        max_splits = 128
    else:
        target_tgs = 128 if cap >= 1024 else 64
        max_splits = 64
    needed = max(2, (target_tgs + base_tgs - 1) // base_tgs)
    splits = 2
    while splits < needed and splits < max_splits:
        splits *= 2
    while splits > 2 and splits > max_useful_splits:
        splits //= 2
    return int(min(splits, MAX_METAL_GRID_TGS))


def qsa_dense_verify_dispatch_geometry(
    *,
    kv_capacity: int,
    heads_q: int,
    heads_kv: int,
    rows: int,
    head_dim: int = 256,
    batch_size: int = 1,
    n_splits: Optional[int] = None,
) -> dict[str, Any]:
    """Pure-arithmetic Metal grid and 64-bit offset audit for 4K..1M & B=1..16 (zero GPU alloc)."""

    cap = max(1, int(kv_capacity))
    hq = max(1, int(heads_q))
    hkv = max(1, int(heads_kv))
    m = max(1, int(rows))
    d = max(1, int(head_dim))
    bsz = max(1, int(batch_size))
    gqa = max(1, hq // hkv)
    splits = (
        int(n_splits)
        if n_splits is not None
        else choose_n_splits(cap, hq, hkv, m, batch_size=bsz)
    )

    rope_tgs = (hq + hkv, min(m, MAX_METAL_GRID_TGS), bsz)
    if splits == 1:
        p1_tgs = (hq * m, bsz, 1)
        p2_tgs = None
        all_tgs = [rope_tgs, p1_tgs]
    else:
        sg_per_tg = gqa if gqa <= 16 else 8
        gqa_groups = (gqa + sg_per_tg - 1) // sg_per_tg
        m_tile = 2 if (m >= 2 and (m % 2) == 0) else 1
        p1_tgs = (hkv * gqa_groups, bsz * (m // m_tile), splits)
        p2_tgs = (hq * m, bsz, 1)
        all_tgs = [rope_tgs, p1_tgs, p2_tgs]

    max_tg_dim = max(max(t) for t in all_tgs)
    kv_total_elems = bsz * hkv * cap * d
    kv_total_bytes_bf16 = kv_total_elems * 2
    return {
        "kv_capacity": cap,
        "batch_size": bsz,
        "heads_q": hq,
        "heads_kv": hkv,
        "rows": m,
        "head_dim": d,
        "n_splits": splits,
        "rope_tgs": rope_tgs,
        "p1_tgs": p1_tgs,
        "p2_tgs": p2_tgs,
        "max_tg_dim": max_tg_dim,
        "fits_metal_grid_limits": max_tg_dim <= MAX_METAL_GRID_TGS,
        "kv_total_elems": kv_total_elems,
        "kv_total_bytes_bf16": kv_total_bytes_bf16,
        "requires_64bit_offsets": kv_total_bytes_bf16 >= (1 << 31),
    }


@lru_cache(maxsize=64)
def _dense_sdpa_single_pass_kernel(
    heads_q: int,
    heads_kv: int,
    rows: int,
    head_dim: int,
    dtype: mx.Dtype,
    has_table: bool,
    per_batch_kv: bool = False,
):
    gqa = heads_q // heads_kv
    elems = head_dim // _SIMD
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint HQ = {heads_q}u;\n"
        + f"constant constexpr uint HKV = {heads_kv}u;\n"
        + f"constant constexpr uint GQA = {gqa}u;\n"
        + f"constant constexpr uint ROWS = {rows}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr uint ELEMS = {elems}u;\n"
        + f"constant constexpr bool HAS_TABLE = {'true' if has_table else 'false'};\n"
        + f"constant constexpr bool PER_BATCH_KV = {'true' if per_batch_kv else 'false'};\n"
    )
    input_names = ["q", "k", "v", "gate", "kv_len", "scale_arr"]
    if has_table:
        input_names.append("gate_table")

    gate_sig_stmt = (
        "const T sig = gate_table[as_type<ushort>(gv)];"
        if has_table
        else "const T sig = mtplx_exact_sigmoid(gv);"
    )

    source = f"""
        const uint unit = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint m = unit / HQ;
        const uint q_head = unit - m * HQ;
        const uint kv_head = q_head / GQA;
        const uint d0 = lane * ELEMS;

        const int N = kv_len[PER_BATCH_KV ? b : 0u];
        const int q_max_t = N - int(ROWS) + int(m);
        const int valid_end = (q_max_t < 0) ? 0 : ((q_max_t + 1 < N) ? (q_max_t + 1) : N);
        const float scale_log2 = scale_arr[0] * MTPLX_LOG2E;

        // Load log2(e)-prescaled query slice into registers.
        float q_reg[ELEMS];
        const size_t q_base = (size_t)b * (size_t)q_strides[0]
                            + (size_t)q_head * (size_t)q_strides[1]
                            + (size_t)m * (size_t)q_strides[2];
        if (q_strides[3] == 1) {{
            device const T* qp = q + q_base + d0;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                q_reg[i] = float(qp[i]) * scale_log2;
            }}
        }} else {{
            const size_t qs = (size_t)q_strides[3];
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                q_reg[i] = float(q[q_base + (size_t)(d0 + i) * qs]) * scale_log2;
            }}
        }}

        float o_reg[ELEMS];
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = 0.0f;
        }}
        float m_run = -INFINITY;
        float l_run = 0.0f;

        const size_t k_head_off = (size_t)b * (size_t)k_strides[0]
                                + (size_t)kv_head * (size_t)k_strides[1];
        const size_t k_seq_st = (size_t)k_strides[2];
        const size_t k_d_st = (size_t)k_strides[3];
        const size_t v_head_off = (size_t)b * (size_t)v_strides[0]
                                + (size_t)kv_head * (size_t)v_strides[1];
        const size_t v_seq_st = (size_t)v_strides[2];
        const size_t v_d_st = (size_t)v_strides[3];
        const bool kv_unit = (k_d_st == 1u && v_d_st == 1u);

        int t = 0;
        if (kv_unit) {{
            // 4-token tiled online flash softmax with fast::exp2 (amortizes rescaling 4x, zero barriers).
            for (; t + 4 <= valid_end; t += 4) {{
                device const T* k0 = k + k_head_off + (size_t)t * k_seq_st + d0;
                device const T* k1 = k0 + k_seq_st;
                device const T* k2 = k1 + k_seq_st;
                device const T* k3 = k2 + k_seq_st;

                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    const float qv = q_reg[i];
                    dot0 = metal::fma(qv, float(k0[i]), dot0);
                    dot1 = metal::fma(qv, float(k1[i]), dot1);
                    dot2 = metal::fma(qv, float(k2[i]), dot2);
                    dot3 = metal::fma(qv, float(k3[i]), dot3);
                }}
                const float s0 = simd_sum(dot0);
                const float s1 = simd_sum(dot1);
                const float s2 = simd_sum(dot2);
                const float s3 = simd_sum(dot3);

                const float tile_max = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, tile_max) : tile_max;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;

                const float w0 = fast::exp2(s0 - new_max);
                const float w1 = fast::exp2(s1 - new_max);
                const float w2 = fast::exp2(s2 - new_max);
                const float w3 = fast::exp2(s3 - new_max);
                l_run = l_run * rescale + ((w0 + w1) + (w2 + w3));
                m_run = new_max;

                device const T* v0 = v + v_head_off + (size_t)t * v_seq_st + d0;
                device const T* v1 = v0 + v_seq_st;
                device const T* v2 = v1 + v_seq_st;
                device const T* v3 = v2 + v_seq_st;

                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    float acc = o_reg[i] * rescale;
                    acc = metal::fma(w0, float(v0[i]), acc);
                    acc = metal::fma(w1, float(v1[i]), acc);
                    acc = metal::fma(w2, float(v2[i]), acc);
                    acc = metal::fma(w3, float(v3[i]), acc);
                    o_reg[i] = acc;
                }}
            }}
            for (; t < valid_end; ++t) {{
                device const T* kt = k + k_head_off + (size_t)t * k_seq_st + d0;
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    dot = metal::fma(q_reg[i], float(kt[i]), dot);
                }}
                const float sc = simd_sum(dot);
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, sc) : sc;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;
                const float w = fast::exp2(sc - new_max);
                l_run = l_run * rescale + w;
                m_run = new_max;
                device const T* vt = v + v_head_off + (size_t)t * v_seq_st + d0;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    o_reg[i] = metal::fma(w, float(vt[i]), o_reg[i] * rescale);
                }}
            }}
        }} else {{
            for (; t < valid_end; ++t) {{
                const size_t k_row = k_head_off + (size_t)t * k_seq_st;
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    dot = metal::fma(q_reg[i], float(k[k_row + (size_t)(d0 + i) * k_d_st]), dot);
                }}
                const float sc = simd_sum(dot);
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, sc) : sc;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;
                const float w = fast::exp2(sc - new_max);
                l_run = l_run * rescale + w;
                m_run = new_max;
                const size_t v_row = v_head_off + (size_t)t * v_seq_st;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {{
                    o_reg[i] = metal::fma(w, float(v[v_row + (size_t)(d0 + i) * v_d_st]), o_reg[i] * rescale);
                }}
            }}
        }}

        // Fused in-register normalize + sigmoid(gate) + [B, M, HQ * HEAD_DIM] store.
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const size_t g_base = (size_t)b * (size_t)gate_strides[0]
                            + (size_t)m * (size_t)gate_strides[1]
                            + (size_t)q_head * (size_t)gate_strides[2];
        const size_t g_d_st = (size_t)gate_strides[3];
        const size_t out_base = (((size_t)b * ROWS + m) * HQ + q_head) * HEAD_DIM + d0;
        if (g_d_st == 1u) {{
            device const T* gp = gate + g_base + d0;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gp[i];
                {gate_sig_stmt}
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }}
        }} else {{
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gate[g_base + (size_t)(d0 + i) * g_d_st];
                {gate_sig_stmt}
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }}
        }}
    """
    tbl_tag = "lut" if has_table else "reg"
    kv_tag = "bk" if per_batch_kv else "sk"
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_dense_verify_1p_hq{heads_q}_hkv{heads_kv}_"
            f"m{rows}_d{head_dim}_{tbl_tag}_{kv_tag}_{_dtype_tag(dtype)}"
        ),
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=64)
def _dense_sdpa_splitk_p1_kernel(
    heads_q: int,
    heads_kv: int,
    rows: int,
    head_dim: int,
    n_splits: int,
    dtype: mx.Dtype,
    per_batch_kv: bool = False,
):
    gqa = heads_q // heads_kv
    sg_per_tg = gqa if gqa <= 16 else 8
    gqa_groups = (gqa + sg_per_tg - 1) // sg_per_tg
    m_tile = 2 if (rows >= 2 and (rows % 2) == 0) else 1
    m_groups = rows // m_tile
    tg_threads = sg_per_tg * _SIMD
    elems = head_dim // _SIMD
    bk = 4

    header = (
        _METAL_HEADER
        + f"constant constexpr uint HQ = {heads_q}u;\n"
        + f"constant constexpr uint HKV = {heads_kv}u;\n"
        + f"constant constexpr uint GQA = {gqa}u;\n"
        + f"constant constexpr uint SG_PER_TG = {sg_per_tg}u;\n"
        + f"constant constexpr uint GQA_GROUPS = {gqa_groups}u;\n"
        + f"constant constexpr uint TG_THREADS = {tg_threads}u;\n"
        + f"constant constexpr uint ROWS = {rows}u;\n"
        + f"constant constexpr uint M_TILE = {m_tile}u;\n"
        + f"constant constexpr uint M_GROUPS = {m_groups}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr uint ELEMS = {elems}u;\n"
        + f"constant constexpr uint N_SPLITS = {n_splits}u;\n"
        + f"constant constexpr uint BK = {bk}u;\n"
        + f"constant constexpr bool PER_BATCH_KV = {'true' if per_batch_kv else 'false'};\n"
    )
    source = """
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint by = threadgroup_position_in_grid.y;
        const uint b = by / M_GROUPS;
        const uint m_grp = by - b * M_GROUPS;
        const uint split_idx = threadgroup_position_in_grid.z;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint kv_head = tg_x / GQA_GROUPS;
        const uint gqa_grp = tg_x - kv_head * GQA_GROUPS;
        const uint gqa_h = gqa_grp * SG_PER_TG + sg;
        const bool valid_head = (gqa_h < GQA);
        const uint q_head = kv_head * GQA + gqa_h;
        const uint m0 = m_grp * M_TILE;
        const uint d0 = lane * ELEMS;

        const int N = kv_len[PER_BATCH_KV ? b : 0u];
        const int q_max_lo = N - int(ROWS) + int(m0);
        const int q_max_hi = N - int(ROWS) + int(m0 + M_TILE - 1u);
        const int valid_end_lo = (q_max_lo < 0) ? 0 : ((q_max_lo + 1 < N) ? (q_max_lo + 1) : N);
        const int valid_end_hi = (q_max_hi < 0) ? 0 : ((q_max_hi + 1 < N) ? (q_max_hi + 1) : N);

        const int64_t blocks_total = ((int64_t)valid_end_hi + (int64_t)BK - 1) / (int64_t)BK;
        const int64_t blocks_per_split = (blocks_total + (int64_t)N_SPLITS - 1) / (int64_t)N_SPLITS;
        const int64_t t_start_64 = (int64_t)split_idx * blocks_per_split * (int64_t)BK;
        const int64_t t_end_64 = metal::min((int64_t)valid_end_hi, t_start_64 + blocks_per_split * (int64_t)BK);
        const int t_start = (t_start_64 >= (int64_t)valid_end_hi) ? valid_end_hi : int(t_start_64);
        const int t_end = int(t_end_64);

        if (t_start >= t_end) {
            if (valid_head) {
                #pragma unroll
                for (uint r = 0u; r < M_TILE; ++r) {
                    const size_t stat_off = ((((size_t)b * HQ + q_head) * ROWS + (m0 + r)) * N_SPLITS + split_idx);
                    const size_t part_base = stat_off * HEAD_DIM + d0;
                    if (lane == 0u) {
                        sums[stat_off] = 0.0f;
                        maxs[stat_off] = -INFINITY;
                    }
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        partials[part_base + i] = static_cast<PartT>(0.0f);
                    }
                }
            }
            return;
        }

        const float scale_log2 = scale_arr[0] * MTPLX_LOG2E;
        float q_reg[M_TILE][ELEMS];
        if (valid_head) {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                const size_t q_base = (size_t)b * (size_t)q_strides[0]
                                    + (size_t)q_head * (size_t)q_strides[1]
                                    + (size_t)(m0 + r) * (size_t)q_strides[2];
                if (q_strides[3] == 1) {
                    device const T* qp = q + q_base + d0;
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        q_reg[r][i] = float(qp[i]) * scale_log2;
                    }
                } else {
                    const size_t qs = (size_t)q_strides[3];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        q_reg[r][i] = float(q[q_base + (size_t)(d0 + i) * qs]) * scale_log2;
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) q_reg[r][i] = 0.0f;
            }
        }

        float o_reg[M_TILE][ELEMS];
        float m_run[M_TILE];
        float l_run[M_TILE];
        #pragma unroll
        for (uint r = 0u; r < M_TILE; ++r) {
            m_run[r] = -INFINITY;
            l_run[r] = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                o_reg[r][i] = 0.0f;
            }
        }

        // Cooperative shared KV tile across all GQA heads AND M_TILE rows (4 KiB total).
        threadgroup T tg_k[BK * HEAD_DIM];
        threadgroup T tg_v[BK * HEAD_DIM];

        const size_t k_head_off = (size_t)b * (size_t)k_strides[0]
                                + (size_t)kv_head * (size_t)k_strides[1];
        const size_t k_seq_st = (size_t)k_strides[2];
        const size_t k_d_st = (size_t)k_strides[3];
        const size_t v_head_off = (size_t)b * (size_t)v_strides[0]
                                + (size_t)kv_head * (size_t)v_strides[1];
        const size_t v_seq_st = (size_t)v_strides[2];
        const size_t v_d_st = (size_t)v_strides[3];
        const bool kv_unit = (k_d_st == 1u && v_d_st == 1u);

        for (int t = t_start; t < t_end; t += int(BK)) {
            const int tile_n = metal::min(int(BK), t_end - t);
            const uint tile_elems = uint(tile_n) * HEAD_DIM;

            if (kv_unit) {
                for (uint idx = tid; idx < tile_elems; idx += TG_THREADS) {
                    const uint tk = idx / HEAD_DIM;
                    const uint d = idx - tk * HEAD_DIM;
                    tg_k[idx] = k[k_head_off + (size_t)(t + int(tk)) * k_seq_st + d];
                    tg_v[idx] = v[v_head_off + (size_t)(t + int(tk)) * v_seq_st + d];
                }
            } else {
                for (uint idx = tid; idx < tile_elems; idx += TG_THREADS) {
                    const uint tk = idx / HEAD_DIM;
                    const uint d = idx - tk * HEAD_DIM;
                    tg_k[idx] = k[k_head_off + (size_t)(t + int(tk)) * k_seq_st + (size_t)d * k_d_st];
                    tg_v[idx] = v[v_head_off + (size_t)(t + int(tk)) * v_seq_st + (size_t)d * v_d_st];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_head) {
                if (tile_n == 4 && (t + 4 <= valid_end_lo)) {
                    // Mask-free interior tile shared across all M_TILE rows!
                    threadgroup const T* k0 = tg_k + d0;
                    threadgroup const T* k1 = k0 + HEAD_DIM;
                    threadgroup const T* k2 = k1 + HEAD_DIM;
                    threadgroup const T* k3 = k2 + HEAD_DIM;
                    threadgroup const T* v0 = tg_v + d0;
                    threadgroup const T* v1 = v0 + HEAD_DIM;
                    threadgroup const T* v2 = v1 + HEAD_DIM;
                    threadgroup const T* v3 = v2 + HEAD_DIM;

                    float kv0[ELEMS], kv1[ELEMS], kv2[ELEMS], kv3[ELEMS];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        kv0[i] = float(k0[i]);
                        kv1[i] = float(k1[i]);
                        kv2[i] = float(k2[i]);
                        kv3[i] = float(k3[i]);
                    }

                    float s0_arr[M_TILE], s1_arr[M_TILE], s2_arr[M_TILE], s3_arr[M_TILE];
                    #pragma unroll
                    for (uint r = 0u; r < M_TILE; ++r) {
                        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                        #pragma unroll
                        for (uint i = 0u; i < ELEMS; ++i) {
                            const float qv = q_reg[r][i];
                            dot0 = metal::fma(qv, kv0[i], dot0);
                            dot1 = metal::fma(qv, kv1[i], dot1);
                            dot2 = metal::fma(qv, kv2[i], dot2);
                            dot3 = metal::fma(qv, kv3[i], dot3);
                        }
                        s0_arr[r] = simd_sum(dot0);
                        s1_arr[r] = simd_sum(dot1);
                        s2_arr[r] = simd_sum(dot2);
                        s3_arr[r] = simd_sum(dot3);
                    }

                    float vv0[ELEMS], vv1[ELEMS], vv2[ELEMS], vv3[ELEMS];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        vv0[i] = float(v0[i]);
                        vv1[i] = float(v1[i]);
                        vv2[i] = float(v2[i]);
                        vv3[i] = float(v3[i]);
                    }

                    #pragma unroll
                    for (uint r = 0u; r < M_TILE; ++r) {
                        const float s0 = s0_arr[r];
                        const float s1 = s1_arr[r];
                        const float s2 = s2_arr[r];
                        const float s3 = s3_arr[r];
                        const float tile_max = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                        const float new_max = (l_run[r] > 0.0f) ? metal::max(m_run[r], tile_max) : tile_max;
                        const float rescale = (l_run[r] > 0.0f) ? fast::exp2(m_run[r] - new_max) : 0.0f;
                        const float w0 = fast::exp2(s0 - new_max);
                        const float w1 = fast::exp2(s1 - new_max);
                        const float w2 = fast::exp2(s2 - new_max);
                        const float w3 = fast::exp2(s3 - new_max);
                        l_run[r] = l_run[r] * rescale + ((w0 + w1) + (w2 + w3));
                        m_run[r] = new_max;
                        #pragma unroll
                        for (uint i = 0u; i < ELEMS; ++i) {
                            float acc = o_reg[r][i] * rescale;
                            acc = metal::fma(w0, vv0[i], acc);
                            acc = metal::fma(w1, vv1[i], acc);
                            acc = metal::fma(w2, vv2[i], acc);
                            acc = metal::fma(w3, vv3[i], acc);
                            o_reg[r][i] = acc;
                        }
                    }
                } else {
                    for (int tk = 0; tk < tile_n; ++tk) {
                        const int abs_t = t + tk;
                        threadgroup const T* kt = tg_k + (uint)tk * HEAD_DIM + d0;
                        threadgroup const T* vt = tg_v + (uint)tk * HEAD_DIM + d0;
                        #pragma unroll
                        for (uint r = 0u; r < M_TILE; ++r) {
                            if (abs_t <= (q_max_lo + int(r))) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (uint i = 0u; i < ELEMS; ++i) {
                                    dot = metal::fma(q_reg[r][i], float(kt[i]), dot);
                                }
                                const float sc = simd_sum(dot);
                                const float new_max = (l_run[r] > 0.0f) ? metal::max(m_run[r], sc) : sc;
                                const float rescale = (l_run[r] > 0.0f) ? fast::exp2(m_run[r] - new_max) : 0.0f;
                                const float w = fast::exp2(sc - new_max);
                                l_run[r] = l_run[r] * rescale + w;
                                m_run[r] = new_max;
                                #pragma unroll
                                for (uint i = 0u; i < ELEMS; ++i) {
                                    o_reg[r][i] = metal::fma(w, float(vt[i]), o_reg[r][i] * rescale);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_head) {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                const size_t stat_off = ((((size_t)b * HQ + q_head) * ROWS + (m0 + r)) * N_SPLITS + split_idx);
                const size_t part_base = stat_off * HEAD_DIM + d0;
                if (lane == 0u) {
                    sums[stat_off] = l_run[r];
                    maxs[stat_off] = m_run[r];
                }
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    partials[part_base + i] = static_cast<PartT>(o_reg[r][i]);
                }
            }
        }
    """
    kv_tag = "bk" if per_batch_kv else "sk"
    return (
        mx.fast.metal_kernel(
            name=(
                f"mtplx_qsa_dense_verify_p1_hq{heads_q}_hkv{heads_kv}_"
                f"m{rows}_mt{m_tile}_d{head_dim}_sp{n_splits}_{kv_tag}_{_dtype_tag(dtype)}"
            ),
            input_names=["q", "k", "v", "kv_len", "scale_arr"],
            output_names=["partials", "sums", "maxs"],
            header=header,
            source=source,
            ensure_row_contiguous=False,
        ),
        sg_per_tg,
        gqa_groups,
        m_tile,
    )


@lru_cache(maxsize=64)
def _dense_sdpa_splitk_p2_kernel(
    heads_q: int,
    rows: int,
    head_dim: int,
    n_splits: int,
    dtype: mx.Dtype,
    has_table: bool,
):
    elems = head_dim // _SIMD
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint HQ = {heads_q}u;\n"
        + f"constant constexpr uint ROWS = {rows}u;\n"
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr uint ELEMS = {elems}u;\n"
        + f"constant constexpr uint N_SPLITS = {n_splits}u;\n"
        + f"constant constexpr bool HAS_TABLE = {'true' if has_table else 'false'};\n"
    )
    input_names = ["partials", "sums", "maxs", "gate"]
    if has_table:
        input_names.append("gate_table")

    gate_sig_stmt = (
        "const T sig = gate_table[as_type<ushort>(gv)];"
        if has_table
        else "const T sig = mtplx_exact_sigmoid(gv);"
    )

    source = f"""
        const uint unit = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint m = unit / HQ;
        const uint q_head = unit - m * HQ;
        const uint d0 = lane * ELEMS;

        const size_t stat_base = (((size_t)b * HQ + q_head) * ROWS + m) * N_SPLITS;

        // Global max across all active splits (register-only simd_max, log2 domain).
        float m_local = -INFINITY;
        for (uint s = lane; s < N_SPLITS; s += 32u) {{
            if (sums[stat_base + s] > 0.0f) {{
                m_local = metal::max(m_local, maxs[stat_base + s]);
            }}
        }}
        const float m_global = simd_max(m_local);

        // Weighted partial merge + global exp2-sum across chunks of 32 splits.
        float l_global = 0.0f;
        float o_reg[ELEMS];
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {{
            o_reg[i] = 0.0f;
        }}
        const size_t p_head_base = stat_base * HEAD_DIM + d0;

        for (uint s0 = 0u; s0 < N_SPLITS; s0 += 32u) {{
            const uint s_lane = s0 + lane;
            const bool active = (s_lane < N_SPLITS) && (sums[stat_base + s_lane] > 0.0f);
            const float w_lane = active ? fast::exp2(maxs[stat_base + s_lane] - m_global) : 0.0f;
            l_global += simd_sum(active ? (w_lane * sums[stat_base + s_lane]) : 0.0f);

            const uint chunk_n = metal::min(32u, N_SPLITS - s0);
            for (uint c = 0u; c < chunk_n; ++c) {{
                const float ws = simd_broadcast(w_lane, ushort(c));
                if (ws != 0.0f) {{
                    device const PartT* ps = partials + p_head_base + (size_t)(s0 + c) * HEAD_DIM;
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {{
                        o_reg[i] = metal::fma(ws, float(ps[i]), o_reg[i]);
                    }}
                }}
            }}
        }}

        // Fused in-register normalize + sigmoid(gate) + [B, M, HQ * HEAD_DIM] store.
        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        const size_t g_base = (size_t)b * (size_t)gate_strides[0]
                            + (size_t)m * (size_t)gate_strides[1]
                            + (size_t)q_head * (size_t)gate_strides[2];
        const size_t g_d_st = (size_t)gate_strides[3];
        const size_t out_base = (((size_t)b * ROWS + m) * HQ + q_head) * HEAD_DIM + d0;
        if (g_d_st == 1u) {{
            device const T* gp = gate + g_base + d0;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gp[i];
                {gate_sig_stmt}
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }}
        }} else {{
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {{
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gate[g_base + (size_t)(d0 + i) * g_d_st];
                {gate_sig_stmt}
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }}
        }}
    """
    tbl_tag = "lut" if has_table else "reg"
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_dense_verify_p2_hq{heads_q}_m{rows}_"
            f"d{head_dim}_sp{n_splits}_{tbl_tag}_{_dtype_tag(dtype)}"
        ),
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def qsa_dense_verify_fused(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    gate: mx.array,
    *,
    scale: Optional[float] = None,
    kv_len: Optional[int | Sequence[int] | mx.array] = None,
    n_splits: Optional[int] = None,
    gate_table: Optional[mx.array] = None,
) -> mx.array:
    """Fused dense causal SDPA + ``sigmoid(gate)`` output multiply -> ``[B, M, Hq * D]``.

    * Short contexts (``kv_len <= 256`` or ``n_splits=1``): **1 Metal launch**
      for causal SDPA, head transpose, gate un-striding, exact ``sigmoid(gate)``,
      multiply, and row-major store.
    * Medium/long contexts (``kv_len > 256``): **2 Metal launches** — Pass 1
      shares KV tiles across all GQA heads and ``M_TILE`` query rows per KV head
      with lock-free split-K partitioning, and Pass 2 reduces splits in registers
      and applies ``sigmoid(gate)`` directly before storing ``[B, M, Hq * D]``.
    * Supports both ``B = 1`` and concurrent ``B = 2..64`` batches with optional
      ragged per-slot ``kv_len`` (``int32[B]``) and 64-bit ``size_t`` indexing
      across 1M+ contexts.
    * Zero head-chunk splitting for all ``M = 1..16`` and ``n_q_heads in (16, 24)``.
    * Static shapes and dynamic ``kv_len`` tensor input for full ``mx.compile``
      and native ``ReplaySite`` compatibility.
    """

    _require_metal_gpu("qsa_dense_verify_fused")
    if not qsa_dense_verify_supported(q, k, v, gate):
        raise ValueError(
            f"Unsupported qsa_dense_verify_fused geometry/dtypes: "
            f"q={tuple(q.shape)}/{q.dtype}, k={tuple(k.shape)}/{k.dtype}, "
            f"v={tuple(v.shape)}/{v.dtype}, gate={tuple(gate.shape)}/{gate.dtype}"
        )

    batch_size, hq, rows, head_dim = (int(x) for x in q.shape)
    _, hkv, k_cap, _ = (int(x) for x in k.shape)
    dtype = q.dtype
    scale_val = float(head_dim**-0.5) if scale is None else float(scale)
    gate_4d = gate if gate.ndim == 4 else gate.reshape(batch_size, rows, hq, head_dim)

    has_table = gate_table is not None
    if has_table:
        if gate_table.ndim != 1 or int(gate_table.shape[0]) != (1 << 16) or gate_table.dtype != dtype:
            raise ValueError(
                f"gate_table must be (65536,) {dtype}, got {tuple(gate_table.shape)} {gate_table.dtype}"
            )

    per_batch_kv = False
    if kv_len is None:
        kv_len_arr = mx.array([k_cap], dtype=mx.int32)
        static_len_hint = k_cap
    elif isinstance(kv_len, mx.array):
        kv_len_arr, per_batch_kv = _as_i32_scalar_or_batch(kv_len, batch_size, "kv_len")
        static_len_hint = k_cap
    elif isinstance(kv_len, (list, tuple)):
        if len(kv_len) not in (1, batch_size):
            raise ValueError(f"kv_len sequence must have length 1 or {batch_size}, got {len(kv_len)}")
        vals = [int(v_i) for v_i in kv_len]
        for v_i in vals:
            if v_i <= 0 or v_i > k_cap:
                raise ValueError(f"kv_len entry {v_i} out of range [1, {k_cap}]")
        kv_len_arr = mx.array(vals, dtype=mx.int32)
        per_batch_kv = len(vals) == batch_size and batch_size > 1
        static_len_hint = max(vals)
    else:
        kv_i = int(kv_len)
        if kv_i <= 0 or kv_i > k_cap:
            raise ValueError(f"kv_len={kv_i} out of range [1, {k_cap}]")
        kv_len_arr = mx.array([kv_i], dtype=mx.int32)
        static_len_hint = kv_i

    if (
        n_splits is None
        and batch_size == 1
        and not per_batch_kv
        and static_len_hint > DEFAULT_SHORT_KV_THRESHOLD
    ):
        from mtplx.kernels import qsa_nax_split_verify

        if qsa_nax_split_verify.serves_dense(
            q,
            k,
            v,
            gate_4d,
            min_gqa=8,
            min_kv_capacity=DEFAULT_SHORT_KV_THRESHOLD + 1,
            check_device=True,
        ):
            return qsa_nax_split_verify.qsa_nax_split_verify_dense(
                q,
                k,
                v,
                gate_4d,
                scale=scale_val,
                kv_len=kv_len_arr,
                gate_table=gate_table,
            )

    splits = (
        int(n_splits)
        if n_splits is not None
        else choose_n_splits(static_len_hint, hq, hkv, rows, batch_size=batch_size)
    )
    if splits <= 0 or splits > MAX_METAL_GRID_TGS:
        raise ValueError(f"n_splits must be in [1, {MAX_METAL_GRID_TGS}], got {splits}")

    scale_arr = mx.array([scale_val], dtype=mx.float32)

    if splits == 1:
        kernel = _dense_sdpa_single_pass_kernel(
            hq, hkv, rows, head_dim, dtype, has_table, per_batch_kv
        )
        inputs = [q, k, v, gate_4d, kv_len_arr, scale_arr]
        if has_table:
            inputs.append(gate_table)
        (out,) = kernel(
            inputs=inputs,
            template=[("T", dtype)],
            grid=(hq * rows * _SIMD, batch_size, 1),
            threadgroup=(_SIMD, 1, 1),
            output_shapes=[(batch_size, rows, hq * head_dim)],
            output_dtypes=[dtype],
        )
        return out

    # Use float32 partials for fp16 (prevents fp16 partial-numerator overflow)
    # and bfloat16 partials for bf16 (same exponent range as fp32, half bandwidth).
    part_dtype = mx.float32 if dtype == mx.float16 else mx.bfloat16
    p1_kernel, sg_per_tg, gqa_groups, m_tile = _dense_sdpa_splitk_p1_kernel(
        hq, hkv, rows, head_dim, splits, dtype, per_batch_kv
    )
    tg_threads = sg_per_tg * _SIMD
    partials, sums, maxs = p1_kernel(
        inputs=[q, k, v, kv_len_arr, scale_arr],
        template=[("T", dtype), ("PartT", part_dtype)],
        grid=(hkv * gqa_groups * tg_threads, batch_size * (rows // m_tile), splits),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[
            (batch_size, hq, rows, splits, head_dim),
            (batch_size, hq, rows, splits),
            (batch_size, hq, rows, splits),
        ],
        output_dtypes=[part_dtype, mx.float32, mx.float32],
    )

    p2_kernel = _dense_sdpa_splitk_p2_kernel(hq, rows, head_dim, splits, dtype, has_table)
    p2_inputs = [partials, sums, maxs, gate_4d]
    if has_table:
        p2_inputs.append(gate_table)
    (out,) = p2_kernel(
        inputs=p2_inputs,
        template=[("T", dtype), ("PartT", part_dtype)],
        grid=(hq * rows * _SIMD, batch_size, 1),
        threadgroup=(_SIMD, 1, 1),
        output_shapes=[(batch_size, rows, hq * head_dim)],
        output_dtypes=[dtype],
    )
    return out
