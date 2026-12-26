"""Metal compiled kernels and exact reference fallbacks for Inkling DFlash2.

Provides compiled GPU stages (each guarded by ``launch_limits.kernel``):
1. ``grouped_dynamic_conv``: fused two-tap grouped dynamic causal convolution with
   compile-time stage selection (``STAGE=0`` prepare, ``STAGE=1`` finish), optional
   fused residual add (``ADD_RES=0/1``), and batched ``B >= 1`` support.
2. ``swiglu_joined``: single-dispatch SwiGLU directly over joined ``[B, L, 2*I]`` gate+up.
3. ``qkv_prep_fused``: single-dispatch QKV split + Q/K RMSNorm + NeoX RoPE + transpose (``B >= 1``).
4. ``ring_block_mask_gpu``: single-dispatch fixed-shape sliding/full ring attention mask (``B >= 1``).
5. ``topk_logits_sharded``: two-stage sharded top-K logit extractor with lower-ID tie-breaking.
6. ``selector_edge_scores`` / ``selector_edge_scores_batch``: single-dispatch triple-dot-product
   candidate selector scoring with ``selector_softcap_mode`` for ``B >= 1``.
7. ``build_best_first_tree_gpu`` / ``build_best_first_tree_batch_gpu``: clean-room GPU
   best-first / Gumbel-without-replacement tree builder with copy-chain splice and
   ``TreeCalib`` calibration for ``B >= 1``.
8. ``verify_tree_sampled_gpu`` (plus backwards-compatible ``verify_tree_gpu``): zero-host-logits
   GPU target filtering (``mtplx_inkling_dflash2_target_filter_stats``), exact lossless
   multi-child without-replacement rejection sampling (``mtplx_inkling_dflash2_tree_verify_draw``),
   and 1-thread walk (``mtplx_inkling_dflash2_accept_walk``) supporting temperature, ``top_k``,
   ``top_p``, ``min_p``, and hybrid copy children with a single tiny ``< 2 KB`` read.
"""

from __future__ import annotations

from functools import lru_cache
import math
import struct
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

_METAL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# ---------------------------------------------------------------------------
# 1. Grouped Dynamic Causal Convolution (STAGE=0/1, ADD_RES=0/1, B >= 1)
# ---------------------------------------------------------------------------

_DYN_CONV_BODY = _METAL["_DYN_CONV_BODY"]

_DYN_CONV_SOURCE = _DYN_CONV_BODY + r"""
    y[idx] = acc;
"""

_DYN_CONV_RES_SOURCE = _DYN_CONV_BODY + r"""
    y[idx] = T(float(res[idx]) + float(acc));
"""


@lru_cache(maxsize=1)
def _dyn_conv_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_dyn_conv",
        input_names=["x", "dyn", "base"],
        output_names=["y"],
        source=_DYN_CONV_SOURCE,
    )


@lru_cache(maxsize=1)
def _dyn_conv_res_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_dyn_conv_res",
        input_names=["x", "dyn", "base", "res"],
        output_names=["y"],
        source=_DYN_CONV_RES_SOURCE,
    )


def _gpu_ready(use_metal: bool) -> bool:
    return bool(use_metal and mx.default_device() == mx.gpu and mx.metal.is_available())


def _float_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def grouped_dynamic_conv_ref(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
    *,
    stage: int | None = None,
    residual: mx.array | None = None,
) -> mx.array:
    """Exact reference grouped dynamic causal convolution matching BF16/FP16/FP32 rounding.

    Args:
        hidden: ``[B, L, H]`` sublayer tensor.
        dynamic: ``[B, L, ksize, groups]`` (when ``stage is None``) or packed
            ``[B, L, 2, ksize, groups]`` (when ``stage in (0, 1)``).
        base: ``[ksize, H]`` (when ``stage is None``) or packed ``[2, ksize, H]``.
        group_size: number of channels per dynamic group (``H % group_size == 0``).
        stage: optional ``0`` (prepare) or ``1`` (finish) selector into packed ``dynamic``/``base``.
        residual: optional ``[B, L, H]`` tensor added to the output (``residual + conv_out``).
    """
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D hidden [B, L, H], got {hidden.shape}")
    if stage is not None:
        st = int(stage)
        if st not in (0, 1):
            raise ValueError(f"stage must be 0 or 1, got {stage}")
        if base.ndim != 3 or int(base.shape[0]) != 2:
            raise ValueError(f"Expected 3D packed base [2, ksize, H], got {base.shape}")
        if dynamic.ndim != 5 or int(dynamic.shape[2]) != 2:
            raise ValueError(f"Expected 5D packed dynamic [B, L, 2, ksize, groups], got {dynamic.shape}")
        base_half = base[st]
        dyn_half = dynamic[:, :, st, :, :]
    else:
        if base.ndim != 2:
            raise ValueError(f"Expected 2D base [ksize, H], got {base.shape}")
        if dynamic.ndim != 4:
            raise ValueError(f"Expected 4D dynamic [B, L, ksize, groups], got {dynamic.shape}")
        base_half = base
        dyn_half = dynamic

    bsz, seq_len, hidden_dim = hidden.shape
    ksize, base_h = base_half.shape
    if base_h != hidden_dim:
        raise ValueError(f"base hidden dim {base_h} != hidden dim {hidden_dim}")
    if hidden_dim % group_size != 0:
        raise ValueError(f"hidden_dim {hidden_dim} not divisible by group_size {group_size}")
    groups = hidden_dim // group_size
    if dyn_half.shape != (bsz, seq_len, ksize, groups):
        raise ValueError(
            f"dynamic shape {dyn_half.shape} != expected {(bsz, seq_len, ksize, groups)}"
        )
    if residual is not None and tuple(residual.shape) != tuple(hidden.shape):
        raise ValueError(f"residual shape {residual.shape} != hidden shape {hidden.shape}")

    dtype = hidden.dtype
    x_blk = hidden.reshape(bsz, seq_len, groups, group_size)
    base_blk = base_half.astype(dtype).reshape(ksize, 1, 1, groups, group_size)
    dyn_cast = dyn_half.astype(dtype)
    acc = mx.zeros((bsz, seq_len, groups, group_size), dtype=dtype)

    for tap in range(ksize):
        if tap == 0:
            shifted = x_blk
        elif tap < seq_len:
            pad = mx.zeros((bsz, tap, groups, group_size), dtype=dtype)
            shifted = mx.concatenate([pad, x_blk[:, : seq_len - tap, :, :]], axis=1)
        else:
            shifted = mx.zeros((bsz, seq_len, groups, group_size), dtype=dtype)
        # Preserve two separate multiply-adds per tap to match exact low-precision rounding.
        acc = (acc + (base_blk[tap] * shifted)).astype(dtype)
        dyn_tap = dyn_cast[:, :, tap, :, None]
        acc = (acc + (dyn_tap * shifted)).astype(dtype)

    out = acc.reshape(bsz, seq_len, hidden_dim)
    if residual is not None:
        out = (residual.astype(dtype) + out).astype(dtype)
    return out


def grouped_dynamic_conv(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
    *,
    stage: int | None = None,
    residual: mx.array | None = None,
    use_metal: bool = True,
) -> mx.array:
    """Grouped dynamic causal convolution via compiled Metal kernel (with exact CPU fallback).

    Supports both legacy unpacked tensors (``stage=None``) and packed two-stage tensors
    (``stage=0`` prepare, ``stage=1`` finish) with optional fused residual add.
    """
    packed_dyn = 1 if stage is not None else 0
    stage_i = int(stage) if stage is not None else 0
    if (
        _gpu_ready(use_metal)
        and hidden.ndim == 3
        and int(hidden.shape[0]) >= 1
        and hidden.dtype in _METAL_DTYPES
        and hidden.shape[2] % group_size == 0
        and (residual is None or tuple(residual.shape) == tuple(hidden.shape))
    ):
        bsz, seq_len, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
        groups = hidden_dim // int(group_size)
        shape_ok = False
        ksize = 0
        if packed_dyn:
            if (
                stage_i in (0, 1)
                and base.ndim == 3
                and int(base.shape[0]) == 2
                and int(base.shape[2]) == hidden_dim
                and dynamic.ndim == 5
                and tuple(dynamic.shape) == (bsz, seq_len, 2, int(base.shape[1]), groups)
            ):
                ksize = int(base.shape[1])
                shape_ok = True
        else:
            if (
                base.ndim == 2
                and int(base.shape[1]) == hidden_dim
                and dynamic.ndim == 4
                and tuple(dynamic.shape) == (bsz, seq_len, int(base.shape[0]), groups)
            ):
                ksize = int(base.shape[0])
                shape_ok = True

        if shape_ok and ksize > 0:
            dtype = hidden.dtype
            x_c = mx.contiguous(hidden)
            d_c = mx.contiguous(dynamic.astype(dtype))
            b_c = mx.contiguous(base.astype(dtype))
            total = bsz * seq_len * hidden_dim
            tmpl = [
                ("T", dtype),
                ("B", bsz),
                ("L", seq_len),
                ("H", hidden_dim),
                ("KS", ksize),
                ("GS", int(group_size)),
                ("STAGE", stage_i),
                ("PACKED_DYN", packed_dyn),
            ]
            try:
                tg_x = max(1, min(256, total))
                if residual is not None:
                    r_c = mx.contiguous(residual.astype(dtype))
                    return _dyn_conv_res_kernel()(
                        inputs=[x_c, d_c, b_c, r_c],
                        template=tmpl,
                        grid=(total, 1, 1),
                        threadgroup=(tg_x, 1, 1),
                        output_shapes=[(bsz, seq_len, hidden_dim)],
                        output_dtypes=[dtype],
                    )[0]
                return _dyn_conv_kernel()(
                    inputs=[x_c, d_c, b_c],
                    template=tmpl,
                    grid=(total, 1, 1),
                    threadgroup=(tg_x, 1, 1),
                    output_shapes=[(bsz, seq_len, hidden_dim)],
                    output_dtypes=[dtype],
                )[0]
            except launch_limits.GroupRefused:
                pass
    return grouped_dynamic_conv_ref(
        hidden, dynamic, base, group_size, stage=stage, residual=residual
    )


# ---------------------------------------------------------------------------
# 1b. Fused SwiGLU on Joined [B, L, 2*I] Gate+Up Projection
# ---------------------------------------------------------------------------

_SWIGLU_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(ROWS) * uint(INTER);
    if (idx >= total) return;
    const uint row = idx / uint(INTER);
    const uint col = idx % uint(INTER);
    const size_t base = size_t(row) * size_t(2 * INTER);
    const float g = float(gate_up[base + col]);
    const float u = float(gate_up[base + uint(INTER) + col]);
    const float sig = 1.0f / (1.0f + metal::exp(-g));
    out[idx] = T((g * sig) * u);
"""


@lru_cache(maxsize=1)
def _swiglu_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_swiglu",
        input_names=["gate_up"],
        output_names=["out"],
        source=_SWIGLU_SOURCE,
    )


def swiglu_joined(gate_up: mx.array, *, use_metal: bool = True) -> mx.array:
    """Compute ``silu(gate) * up`` directly on concatenated ``[..., 2 * I]`` in one dispatch."""
    last = int(gate_up.shape[-1])
    if last % 2 != 0:
        raise ValueError(f"gate_up last dimension must be even, got {last}")
    inter = last // 2
    out_shape = tuple(gate_up.shape[:-1]) + (inter,)
    rows = gate_up.size // last if last > 0 else 0
    if (
        _gpu_ready(use_metal)
        and rows > 0
        and inter > 0
        and gate_up.dtype in _METAL_DTYPES
    ):
        src = mx.contiguous(gate_up)
        total = rows * inter
        try:
            return _swiglu_kernel()(
                inputs=[src],
                template=[("T", src.dtype), ("ROWS", rows), ("INTER", inter)],
                grid=(total, 1, 1),
                threadgroup=(max(1, min(256, total)), 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[src.dtype],
            )[0]
        except launch_limits.GroupRefused:
            pass
    return nn.silu(gate_up[..., :inter]) * gate_up[..., inter:]


# ---------------------------------------------------------------------------
# 1c. Fused QKV Split + Q/K RMSNorm + NeoX RoPE + Transpose (B >= 1)
# ---------------------------------------------------------------------------

_QKV_PREP_SOURCE = _METAL["_QKV_PREP_SOURCE"]


@lru_cache(maxsize=1)
def _qkv_prep_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_qkv_prep",
        input_names=["qkv", "q_norm", "k_norm", "offsets"],
        output_names=["q_out", "k_out", "v_out"],
        source=_QKV_PREP_SOURCE,
    )


def qkv_prep_ref(
    qkv: mx.array,
    q_norm: mx.array,
    k_norm: mx.array,
    offset: int | mx.array,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    rope_theta: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Exact reference QKV split + Q/K RMSNorm + NeoX RoPE + transpose (supports scalar or per-batch offset)."""
    bsz, seq_len, _ = qkv.shape
    q_dim = int(n_heads) * int(head_dim)
    kv_dim = int(n_kv_heads) * int(head_dim)
    q_raw = qkv[..., :q_dim].reshape(bsz, seq_len, n_heads, head_dim)
    k_raw = qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, n_kv_heads, head_dim)
    v_raw = qkv[..., q_dim + kv_dim :].reshape(bsz, seq_len, n_kv_heads, head_dim)

    q_n = mx.fast.rms_norm(q_raw, q_norm, eps).transpose(0, 2, 1, 3)
    k_n = mx.fast.rms_norm(k_raw, k_norm, eps).transpose(0, 2, 1, 3)
    v_t = v_raw.transpose(0, 2, 1, 3)

    if isinstance(offset, mx.array) and offset.ndim == 1 and int(offset.shape[0]) == bsz and bsz > 1:
        qs = [
            mx.fast.rope(
                q_n[b : b + 1], head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset[b]
            )
            for b in range(bsz)
        ]
        ks = [
            mx.fast.rope(
                k_n[b : b + 1], head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset[b]
            )
            for b in range(bsz)
        ]
        return mx.concatenate(qs, axis=0), mx.concatenate(ks, axis=0), v_t

    off_arg = offset[0] if (isinstance(offset, mx.array) and offset.ndim == 1) else offset
    q_r = mx.fast.rope(q_n, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=off_arg)
    k_r = mx.fast.rope(k_n, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=off_arg)
    return q_r, k_r, v_t


def qkv_prep_fused(
    qkv: mx.array,
    q_norm: mx.array,
    k_norm: mx.array,
    offset: int | mx.array,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    rope_theta: float,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused QKV split + Q/K RMSNorm + NeoX RoPE + transpose in 1 Metal launch."""
    bsz, seq_len, total_dim = int(qkv.shape[0]), int(qkv.shape[1]), int(qkv.shape[2])
    qh, kh, hd = int(n_heads), int(n_kv_heads), int(head_dim)
    if (
        _gpu_ready(use_metal)
        and qkv.ndim == 3
        and qkv.dtype in _METAL_DTYPES
        and hd >= 2
        and hd % 2 == 0
        and total_dim == (qh + 2 * kh) * hd
        and float(eps) > 0.0
        and float(rope_theta) > 1.0
    ):
        dt = qkv.dtype
        if isinstance(offset, mx.array):
            off_arr = offset.reshape(-1).astype(mx.int32)
            per_batch = 1 if int(off_arr.shape[0]) == bsz and bsz > 1 else 0
        else:
            off_arr = mx.array([int(offset)], dtype=mx.int32)
            per_batch = 0
        eps_bits = _float_to_u32_bits(float(eps))
        log_theta_bits = _float_to_u32_bits(math.log(float(rope_theta)))
        if eps_bits <= 0x7FFFFFFF and log_theta_bits <= 0x7FFFFFFF:
            try:
                q_out, k_out, v_out = _qkv_prep_kernel()(
                    inputs=[
                        mx.contiguous(qkv),
                        mx.contiguous(q_norm.astype(dt)),
                        mx.contiguous(k_norm.astype(dt)),
                        mx.contiguous(off_arr),
                    ],
                    template=[
                        ("T", dt),
                        ("B", bsz),
                        ("L", seq_len),
                        ("QH", qh),
                        ("KH", kh),
                        ("HD", hd),
                        ("EPS_BITS", eps_bits),
                        ("LOG_THETA_BITS", log_theta_bits),
                        ("PER_BATCH_OFF", per_batch),
                    ],
                    grid=(32 * (qh + 2 * kh), bsz * seq_len, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[
                        (bsz, qh, seq_len, hd),
                        (bsz, kh, seq_len, hd),
                        (bsz, kh, seq_len, hd),
                    ],
                    output_dtypes=[dt, dt, dt],
                )
                return q_out, k_out, v_out
            except launch_limits.GroupRefused:
                pass
    return qkv_prep_ref(
        qkv,
        q_norm,
        k_norm,
        offset,
        n_heads=qh,
        n_kv_heads=kh,
        head_dim=hd,
        eps=eps,
        rope_theta=rope_theta,
    )


# ---------------------------------------------------------------------------
# 1d. Single-Dispatch Fixed-Shape Ring Block Attention Mask (B >= 1)
# ---------------------------------------------------------------------------

_RING_MASK_SOURCE = _METAL["_RING_MASK_SOURCE"]


@lru_cache(maxsize=1)
def _ring_mask_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_ring_mask",
        input_names=["anchor_pos", "ctx_meta"],
        output_names=["mask_out"],
        source=_RING_MASK_SOURCE,
    )


def ring_block_mask_gpu(
    layer_type: str,
    cap: int,
    window: int,
    q_len: int,
    anchor_pos_mx: mx.array,
    ctx_meta: mx.array,
    dtype: mx.Dtype,
    *,
    bsz: int = 1,
    use_metal: bool = True,
) -> mx.array | None:
    """Build fixed-shape ``[B, 1, q_len, cap + q_len]`` ring mask in 1 Metal launch, or None."""
    if not _gpu_ready(use_metal) or dtype not in _METAL_DTYPES or bsz < 1 or q_len < 1 or cap < 1:
        return None
    kv_len = int(cap) + int(q_len)
    total = int(bsz) * int(q_len) * kv_len
    per_batch = 1 if (int(bsz) > 1 or (ctx_meta.ndim == 2 and int(ctx_meta.shape[0]) == int(bsz))) else 0
    is_sliding = 1 if (layer_type == "sliding_attention" and int(window) > 0) else 0
    try:
        return _ring_mask_kernel()(
            inputs=[
                mx.contiguous(anchor_pos_mx.reshape(-1).astype(mx.int32)),
                mx.contiguous(ctx_meta.reshape(-1).astype(mx.int32)),
            ],
            template=[
                ("T", dtype),
                ("B", int(bsz)),
                ("Q_LEN", int(q_len)),
                ("CAP", int(cap)),
                ("WINDOW", int(window)),
                ("IS_SLIDING", is_sliding),
                ("PER_BATCH", per_batch),
            ],
            grid=(total, 1, 1),
            threadgroup=(max(1, min(256, total)), 1, 1),
            output_shapes=[(int(bsz), 1, int(q_len), kv_len)],
            output_dtypes=[dtype],
        )[0]
    except launch_limits.GroupRefused:
        return None


# ---------------------------------------------------------------------------
# 2. Sharded Top-K Logit Extractor + Deterministic Merge
# ---------------------------------------------------------------------------

_TOPK_HEADER = r"""
inline bool dflash2_better_cand(float va, int ia, float vb, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    if (va != vb) return va > vb;
    return ia < ib;
}
"""

_TOPK_SHARD_SOURCE = _METAL["_TOPK_SHARD_SOURCE"]

_TOPK_MERGE_SOURCE = _METAL["_TOPK_MERGE_SOURCE"]


@lru_cache(maxsize=1)
def _topk_shard_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_topk_shard",
        input_names=["logits"],
        output_names=["shard_ids", "shard_vals"],
        header=_TOPK_HEADER,
        source=_TOPK_SHARD_SOURCE,
    )


@lru_cache(maxsize=1)
def _topk_merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_topk_merge",
        input_names=["shard_ids", "shard_vals"],
        output_names=["out_ids", "out_vals"],
        header=_TOPK_HEADER,
        source=_TOPK_MERGE_SOURCE,
    )


def topk_logits_ref(logits: mx.array, k: int = 16) -> tuple[mx.array, mx.array]:
    """Exact descending top-K over the last axis with lower-ID tie-breaking."""
    if logits.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [M, V] or 3D [B, M, V] logits, got {logits.shape}")
    squeezed = logits.ndim == 2
    if squeezed:
        bsz, m, vocab = 1, int(logits.shape[0]), int(logits.shape[1])
        rows_2d = logits
    else:
        bsz, m, vocab = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
        rows_2d = logits.reshape(bsz * m, vocab)
    eff_k = min(int(k), vocab)
    if eff_k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    host = np.asarray(rows_2d.astype(mx.float32))
    total_rows = int(rows_2d.shape[0])
    out_ids = np.empty((total_rows, eff_k), dtype=np.int32)
    out_vals = np.empty((total_rows, eff_k), dtype=np.float32)
    for r in range(total_rows):
        row = host[r]
        if eff_k < vocab:
            if vocab <= 4096:
                order = np.argsort(-row, kind="mergesort")[:eff_k]
            else:
                kth_val = float(np.partition(row, vocab - eff_k)[vocab - eff_k])
                gt = np.flatnonzero(row > kth_val)
                eq = np.flatnonzero(row == kth_val)
                gt_sorted = gt[np.argsort(-row[gt], kind="mergesort")]
                need = eff_k - len(gt_sorted)
                order = np.concatenate([gt_sorted, eq[:need]])
        else:
            order = np.argsort(-row, kind="mergesort")[:eff_k]
        out_ids[r] = order.astype(np.int32)
        out_vals[r] = row[order].astype(np.float32)

    ids_arr = mx.array(out_ids)
    vals_arr = mx.array(out_vals)
    if not squeezed:
        return ids_arr.reshape(bsz, m, eff_k), vals_arr.reshape(bsz, m, eff_k)
    return ids_arr, vals_arr


def topk_logits_sharded(
    logits: mx.array,
    k: int = 16,
    *,
    num_shards: int = 16,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Extract sorted top-K token IDs and FP32 values per row via sharded Metal kernels."""
    if logits.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [M, V] or 3D [B, M, V] logits, got {logits.shape}")
    squeezed = logits.ndim == 2
    if squeezed:
        bsz, m, vocab = 1, int(logits.shape[0]), int(logits.shape[1])
        rows_2d = logits
    else:
        bsz, m, vocab = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
        rows_2d = logits.reshape(bsz * m, vocab)
    total_rows = bsz * m
    eff_k = min(int(k), vocab)
    shards = max(1, min(int(num_shards), max(1, vocab // max(256, eff_k * 16))))

    if (
        _gpu_ready(use_metal)
        and 1 <= eff_k <= 32
        and vocab >= eff_k
        and rows_2d.dtype in _METAL_DTYPES
    ):
        src = mx.contiguous(rows_2d)
        try:
            s_ids, s_vals = _topk_shard_kernel()(
                inputs=[src],
                template=[("T", src.dtype), ("V", vocab), ("K", eff_k), ("S", shards)],
                grid=(shards * 256, total_rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(total_rows, shards, eff_k), (total_rows, shards, eff_k)],
                output_dtypes=[mx.int32, mx.float32],
            )
            out_ids, out_vals = _topk_merge_kernel()(
                inputs=[s_ids, s_vals],
                template=[("K", eff_k), ("S", shards)],
                grid=(256, total_rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(total_rows, eff_k), (total_rows, eff_k)],
                output_dtypes=[mx.int32, mx.float32],
            )
            if not squeezed:
                return out_ids.reshape(bsz, m, eff_k), out_vals.reshape(bsz, m, eff_k)
            return out_ids, out_vals
        except launch_limits.GroupRefused:
            pass
    return topk_logits_ref(logits, eff_k)


# ---------------------------------------------------------------------------
# 3. Candidate Selector Pairwise Edge Scoring (B >= 1, selector_softcap_mode)
# ---------------------------------------------------------------------------

_SELECTOR_EDGE_HEADER = r"""
inline float dflash2_softcap(float x, float cap) {
    return (cap > 0.0f) ? (metal::precise::tanh(x / cap) * cap) : x;
}
"""

_SELECTOR_EDGE_SOURCE = _METAL["_SELECTOR_EDGE_SOURCE"]


@lru_cache(maxsize=1)
def _selector_edges_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_selector_edges",
        input_names=["cands", "unary", "h_proj", "pred_cb", "succ_cb", "anchor", "params"],
        output_names=["all_scores"],
        header=_SELECTOR_EDGE_HEADER,
        source=_SELECTOR_EDGE_SOURCE,
    )


def selector_edge_scores_ref(
    candidates: mx.array,
    unary: mx.array,
    hidden_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_id: int,
    *,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    edge_weight: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Exact reference selector edge scoring returning ``(scores0 [K], scores_edges [m-1, K, K])``."""
    if softcap_mode not in ("after_correction", "before_correction"):
        raise ValueError(f"Unsupported softcap_mode: {softcap_mode!r}")
    cands = candidates[0] if candidates.ndim == 3 else candidates
    u = (unary[0] if unary.ndim == 3 else unary).astype(mx.float32)
    hp = (hidden_proj[0] if hidden_proj.ndim == 3 else hidden_proj).astype(mx.float32)
    m, k = int(cands.shape[0]), int(cands.shape[1])

    cap = float(softcap or 0.0)
    ew = float(edge_weight)
    u_base = (mx.tanh(u / cap) * cap) if (cap > 0.0 and softcap_mode == "before_correction") else u

    flat_cands = cands.reshape(-1)
    pred_rows = pred_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)
    succ_rows = succ_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)

    anchor_vec = pred_codebook[int(anchor_id)].astype(mx.float32)
    ah0 = anchor_vec * hp[0]  # [R]
    dot0 = succ_rows[0] @ ah0  # [K]
    raw0 = u_base[0] + ew * dot0
    scores0 = (mx.tanh(raw0 / cap) * cap) if (cap > 0.0 and softcap_mode == "after_correction") else raw0

    if m > 1:
        ah = pred_rows[:-1] * hp[1:, None, :]
        dots = ah @ succ_rows[1:].swapaxes(-1, -2)
        raw_edges = u_base[1:, None, :] + ew * dots
        scores_edges = (
            (mx.tanh(raw_edges / cap) * cap)
            if (cap > 0.0 and softcap_mode == "after_correction")
            else raw_edges
        )
    else:
        scores_edges = mx.zeros((0, k, k), dtype=mx.float32)

    return scores0.astype(mx.float32), scores_edges.astype(mx.float32)


def selector_edge_scores(
    candidates: mx.array,
    unary: mx.array,
    hidden_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_id: int,
    *,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    edge_weight: float = 1.0,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Compute selector edge scores in one compiled Metal dispatch (with exact CPU fallback)."""
    if softcap_mode not in ("after_correction", "before_correction"):
        raise ValueError(f"Unsupported softcap_mode: {softcap_mode!r}")
    cands = candidates[0] if candidates.ndim == 3 else candidates
    u = unary[0] if unary.ndim == 3 else unary
    hp = hidden_proj[0] if hidden_proj.ndim == 3 else hidden_proj
    m, k = int(cands.shape[0]), int(cands.shape[1])
    rank = int(hp.shape[-1])

    if (
        _gpu_ready(use_metal)
        and 1 <= k <= 16
        and pred_codebook.dtype in _METAL_DTYPES
        and succ_codebook.dtype == pred_codebook.dtype
    ):
        dt = pred_codebook.dtype
        total_rows = 1 + max(0, m - 1) * k
        try:
            all_scores = _selector_edges_kernel()(
                inputs=[
                    mx.contiguous(cands.astype(mx.int32)),
                    mx.contiguous(u.astype(mx.float32)),
                    mx.contiguous(hp.astype(dt)),
                    mx.contiguous(pred_codebook),
                    mx.contiguous(succ_codebook),
                    mx.array([int(anchor_id)], dtype=mx.int32),
                    mx.array([float(softcap or 0.0), float(edge_weight)], dtype=mx.float32),
                ],
                template=[
                    ("T", dt),
                    ("M", m),
                    ("K", k),
                    ("R", rank),
                    ("AFTER_CORRECTION", 1 if softcap_mode == "after_correction" else 0),
                ],
                grid=(32 * k, total_rows, 1),
                threadgroup=(32 * k, 1, 1),
                output_shapes=[(total_rows, k)],
                output_dtypes=[mx.float32],
            )[0]
            scores0 = all_scores[0]
            scores_edges = (
                all_scores[1:].reshape(m - 1, k, k)
                if m > 1
                else mx.zeros((0, k, k), dtype=mx.float32)
            )
            return scores0, scores_edges
        except launch_limits.GroupRefused:
            pass

    return selector_edge_scores_ref(
        cands,
        u,
        hp,
        pred_codebook,
        succ_codebook,
        anchor_id,
        softcap=softcap,
        softcap_mode=softcap_mode,
        edge_weight=edge_weight,
    )


def _selector_edges_packed(
    candidates, unary, hidden_proj, pred_codebook, succ_codebook, anchor_arr, params, softcap_mode,
):
    """One contiguous output for the replay site, with all per-call operands explicit."""
    bsz, m, k = candidates.shape
    rank = int(hidden_proj.shape[-1])
    dt = pred_codebook.dtype
    total_rows = 1 + (m - 1) * k
    return _selector_edges_kernel()(
        inputs=[
            mx.contiguous(candidates.astype(mx.int32)), mx.contiguous(unary.astype(mx.float32)),
            mx.contiguous(hidden_proj.astype(dt)), mx.contiguous(pred_codebook),
            mx.contiguous(succ_codebook), mx.contiguous(anchor_arr), params,
        ],
        template=[
            ("T", dt), ("M", m), ("K", k), ("R", rank),
            ("AFTER_CORRECTION", int(softcap_mode == "after_correction")),
        ],
        grid=(32 * k, total_rows, bsz),
        threadgroup=(32 * k, 1, 1),
        output_shapes=[(bsz, total_rows, k)],
        output_dtypes=[mx.float32],
    )[0]


def selector_edge_scores_batch(
    candidates: mx.array,
    unary: mx.array,
    hidden_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_ids: Sequence[int] | mx.array,
    *,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    edge_weight: float = 1.0,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Batched selector edge scoring for ``B >= 1`` returning ``(scores0 [B, K], scores_edges [B, m-1, K, K])``."""
    if softcap_mode not in ("after_correction", "before_correction"):
        raise ValueError(f"Unsupported softcap_mode: {softcap_mode!r}")
    if candidates.ndim != 3:
        raise ValueError(f"Expected 3D candidates [B, M, K], got {candidates.shape}")
    bsz, m, k = int(candidates.shape[0]), int(candidates.shape[1]), int(candidates.shape[2])
    anchor_arr = (
        anchor_ids.reshape(-1).astype(mx.int32)
        if isinstance(anchor_ids, mx.array)
        else mx.array([int(a) for a in anchor_ids], dtype=mx.int32)
    )
    if int(anchor_arr.shape[0]) != bsz:
        raise ValueError(f"anchor_ids length ({int(anchor_arr.shape[0])}) != batch size ({bsz})")

    if (
        _gpu_ready(use_metal)
        and 1 <= k <= 16
        and pred_codebook.dtype in _METAL_DTYPES
        and succ_codebook.dtype == pred_codebook.dtype
    ):
        try:
            all_scores = _selector_edges_packed(
                candidates, unary, hidden_proj, pred_codebook, succ_codebook, anchor_arr,
                mx.array([float(softcap or 0.0), float(edge_weight)], dtype=mx.float32),
                softcap_mode,
            )
            scores0 = all_scores[:, 0, :]
            scores_edges = (
                all_scores[:, 1:, :].reshape(bsz, m - 1, k, k)
                if m > 1
                else mx.zeros((bsz, 0, k, k), dtype=mx.float32)
            )
            return scores0, scores_edges
        except launch_limits.GroupRefused:
            pass

    s0_list = []
    se_list = []
    for b in range(bsz):
        aid = int(anchor_arr[b].item())
        s0_b, se_b = selector_edge_scores_ref(
            candidates[b],
            unary[b],
            hidden_proj[b],
            pred_codebook,
            succ_codebook,
            aid,
            softcap=softcap,
            softcap_mode=softcap_mode,
            edge_weight=edge_weight,
        )
        s0_list.append(s0_b)
        se_list.append(se_b)
    return mx.stack(s0_list, axis=0), mx.stack(se_list, axis=0)


# ---------------------------------------------------------------------------
# 4. Clean-Room GPU Best-First / Gumbel-Without-Replacement Tree Builder (B >= 1)
# ---------------------------------------------------------------------------

_TREE_BUILDER_HEADER = _METAL["_TREE_BUILDER_HEADER"]

_TREE_BUILDER_SOURCE = _METAL["_TREE_BUILDER_SOURCE"]


@lru_cache(maxsize=1)
def _tree_builder_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_build_tree",
        input_names=[
            "cands",
            "scores0",
            "scores_edges",
            "copy_ids",
            "copy_lens",
            "calib_intercepts",
            "params_i",
            "params_f",
        ],
        output_names=[
            "out_tokens",
            "out_parents",
            "out_depths",
            "out_masks",
            "out_hist_idx",
            "out_next_q",
            "out_draws",
            "out_meta",
        ],
        header=_TREE_BUILDER_HEADER,
        source=_TREE_BUILDER_SOURCE,
    )


def build_best_first_tree_batch_gpu(
    candidates: mx.array,
    scores0: mx.array,
    scores_edges: mx.array,
    *,
    anchor_ids: Sequence[int] | mx.array,
    max_width: int = 16,
    max_children: int = 4,
    temperature: float | Sequence[float] = 0.0,
    tau: float = 1.0,
    top_p: float | Sequence[float] = 1.0,
    top_k: int | Sequence[int] = 0,
    min_p: float | Sequence[float] = 0.0,
    seeds: Sequence[int] | None = None,
    positions: Sequence[int] | None = None,
    copy_ids: Sequence[Sequence[int]] | None = None,
    calib_slope: float = 0.85,
    calib_intercepts: Sequence[float] | np.ndarray | None = None,
    calib_copy_rate: float = 0.88,
    use_metal: bool = True,
) -> dict[str, mx.array] | None:
    """Build batched ``[B, W]`` best-first / Gumbel-without-replacement draft trees on GPU."""
    if not _gpu_ready(use_metal) or max_width < 2 or max_width > 32:
        return None
    cands_3d = candidates[None] if candidates.ndim == 2 else candidates
    s0_2d = scores0[None] if scores0.ndim == 1 else scores0
    bsz, m, k = int(cands_3d.shape[0]), int(cands_3d.shape[1]), int(cands_3d.shape[2])
    if bsz < 1 or k <= 0 or k > 32 or m <= 0:
        return None

    se_4d = (
        scores_edges[None]
        if scores_edges.ndim == 3
        else (scores_edges if m > 1 else mx.zeros((bsz, 1, k, k), dtype=mx.float32))
    )
    if m <= 1:
        se_4d = mx.zeros((bsz, 1, k, k), dtype=mx.float32)

    anc_list = (
        [int(x) for x in anchor_ids.reshape(-1).tolist()]
        if isinstance(anchor_ids, mx.array)
        else [int(x) for x in anchor_ids]
    )
    temps = [float(temperature)] * bsz if isinstance(temperature, (int, float)) else [float(t) for t in temperature]
    tps = [float(top_p)] * bsz if isinstance(top_p, (int, float)) else [float(t) for t in top_p]
    tks = [int(top_k or 0)] * bsz if isinstance(top_k, (int, float)) else [int(t or 0) for t in top_k]
    mps = [float(min_p)] * bsz if isinstance(min_p, (int, float)) else [float(t) for t in min_p]
    seed_list = [0] * bsz if seeds is None else [int(s) for s in seeds]
    pos_list = [0] * bsz if positions is None else [int(p) for p in positions]

    max_copy = 1
    copy_lens_np = np.zeros(bsz, dtype=np.int32)
    if copy_ids is not None:
        max_copy = max(1, max((len(c) for c in copy_ids), default=0))
    copy_mat = np.full((bsz, max_copy), -1, dtype=np.int32)
    if copy_ids is not None:
        for b in range(bsz):
            seq = list(copy_ids[b])
            copy_lens_np[b] = len(seq)
            for j, tok in enumerate(seq):
                copy_mat[b, j] = int(tok)

    if calib_intercepts is None:
        inter_np = np.array([-0.10 - 0.12 * d for d in range(16)], dtype=np.float32)
    else:
        inter_np = np.asarray(calib_intercepts, dtype=np.float32).reshape(-1)
    max_d = int(inter_np.size)

    pi_np = np.zeros((bsz, 9), dtype=np.int32)
    pf_np = np.zeros((bsz, 6), dtype=np.float32)
    for b in range(bsz):
        sampled = 1 if temps[b] > 0.0 else 0
        inv_temp = (1.0 / max(temps[b], 1e-6)) if sampled else 1.0
        seed_u64 = seed_list[b] & 0xFFFFFFFFFFFFFFFF
        k0 = np.int32(np.uint32(seed_u64 & 0xFFFFFFFF))
        k1 = np.int32(np.uint32((seed_u64 >> 32) & 0xFFFFFFFF))
        c_res = min(int(copy_lens_np[b]), max(1, int(max_width) // 2)) if (copy_lens_np[b] > 0 and sampled) else 0
        pi_np[b] = [
            int(max_width),
            int(max_children),
            anc_list[b],
            pos_list[b],
            sampled,
            int(k0),
            int(k1),
            c_res,
            tks[b],
        ]
        pf_np[b] = [
            float(inv_temp),
            float(max(tau, 1e-6)),
            float(calib_slope),
            float(calib_copy_rate),
            float(tps[b]),
            float(mps[b]),
        ]

    try:
        toks, pars, deps, masks, hist_idx, next_q, draws, meta = _tree_builder_kernel()(
            inputs=[
                mx.contiguous(cands_3d.astype(mx.int32)),
                mx.contiguous(s0_2d.astype(mx.float32)),
                mx.contiguous(se_4d.astype(mx.float32)),
                mx.array(copy_mat, dtype=mx.int32),
                mx.array(copy_lens_np, dtype=mx.int32),
                mx.array(inter_np, dtype=mx.float32),
                mx.array(pi_np, dtype=mx.int32),
                mx.array(pf_np, dtype=mx.float32),
            ],
            template=[
                ("B", bsz),
                ("M", m),
                ("K", k),
                ("MAX_W", int(max_width)),
                ("MAX_COPY", int(max_copy)),
                ("MAX_D", max_d),
            ],
            grid=(1, bsz, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[
                (bsz, int(max_width)),
                (bsz, int(max_width)),
                (bsz, int(max_width)),
                (bsz, int(max_width)),
                (bsz, int(max_width), 4),
                (bsz, int(max_width), k),
                (bsz, int(max_width), 4),
                (bsz, 2),
            ],
            output_dtypes=[
                mx.int32,
                mx.int32,
                mx.int32,
                mx.uint32,
                mx.int32,
                mx.float32,
                mx.float32,
                mx.int32,
            ],
        )
        return {
            "tokens": toks,
            "parents": pars,
            "depths": deps,
            "anc_masks": masks,
            "ancestor_masks": masks,
            "hist_idx": hist_idx,
            "next_q": next_q,
            "draws": draws,
            "q_probs": draws[..., 0],
            "meta": meta,
        }
    except launch_limits.GroupRefused:
        return None


def build_best_first_tree_gpu(
    candidates: mx.array,
    scores0: mx.array,
    scores_edges: mx.array,
    *,
    anchor_id: int,
    max_width: int = 16,
    max_children: int = 4,
    temperature: float = 0.0,
    tau: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int = 0,
    position: int = 0,
    copy_ids: Sequence[int] | None = None,
    calib_slope: float = 0.85,
    calib_intercepts: Sequence[float] | np.ndarray | None = None,
    calib_copy_rate: float = 0.88,
    use_metal: bool = True,
) -> dict[str, mx.array] | None:
    """Build a single ``B=1`` preorder best-first draft tree on GPU; returns ``None`` off Metal GPU."""
    out = build_best_first_tree_batch_gpu(
        candidates,
        scores0,
        scores_edges,
        anchor_ids=[int(anchor_id)],
        max_width=max_width,
        max_children=max_children,
        temperature=temperature,
        tau=tau,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seeds=[int(seed)],
        positions=[int(position)],
        copy_ids=[list(copy_ids)] if copy_ids else None,
        calib_slope=calib_slope,
        calib_intercepts=calib_intercepts,
        calib_copy_rate=calib_copy_rate,
        use_metal=use_metal,
    )
    if out is None:
        return None
    return {
        "tokens": out["tokens"][0],
        "parents": out["parents"][0],
        "depths": out["depths"][0],
        "anc_masks": out["anc_masks"][0],
        "ancestor_masks": out["ancestor_masks"][0],
        "hist_idx": out["hist_idx"][0],
        "next_q": out["next_q"][0],
        "draws": out["draws"][0],
        "q_probs": out["q_probs"][0],
        "meta": out["meta"][0],
    }


# ---------------------------------------------------------------------------
# 5. Clean-Room Zero-Sync GPU Sampled & Greedy Tree Verification
#    - Kernel A: mtplx_inkling_dflash2_target_filter_stats (exact temp/top_k/top_p/min_p)
#    - Kernel B: mtplx_inkling_dflash2_tree_verify_draw (exact multi-child rejection + residual)
#    - Kernel C: mtplx_inkling_dflash2_accept_walk (1-thread walk -> tiny <2 KB packet)
# ---------------------------------------------------------------------------

_GPU_VERIFY_HEADER = _TREE_BUILDER_HEADER + _METAL["_GPU_VERIFY_HEADER"]

_TARGET_FILTER_STATS_SOURCE = _METAL["_TARGET_FILTER_STATS_SOURCE"]

_TREE_VERIFY_DRAW_SOURCE = _METAL["_TREE_VERIFY_DRAW_SOURCE"]

_ACCEPT_WALK_SOURCE = _METAL["_ACCEPT_WALK_SOURCE"]


@lru_cache(maxsize=1)
def _target_filter_stats_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_target_filter_stats",
        input_names=["target_logits", "params_i", "params_f"],
        output_names=["filter_stats", "filter_meta"],
        header=_GPU_VERIFY_HEADER,
        source=_TARGET_FILTER_STATS_SOURCE,
    )


@lru_cache(maxsize=1)
def _tree_verify_draw_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_tree_verify_draw",
        input_names=[
            "target_logits",
            "filter_stats",
            "filter_meta",
            "child_toks",
            "child_rows",
            "child_is_copy",
            "child_counts",
            "cand_ids",
            "q_base",
            "cand_counts",
            "tree_depths",
            "params_i",
            "params_f",
        ],
        output_names=["selected_next", "selected_child_row", "child_outcomes", "child_q_out"],
        header=_GPU_VERIFY_HEADER,
        source=_TREE_VERIFY_DRAW_SOURCE,
    )


@lru_cache(maxsize=1)
def _accept_walk_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_accept_walk",
        input_names=["filter_stats", "selected_next", "selected_child_row", "params_i"],
        output_names=["packet"],
        source=_ACCEPT_WALK_SOURCE,
    )


def verify_tree_sampled_gpu(
    target_logits: mx.array,
    *,
    child_toks: mx.array,
    child_rows: mx.array,
    child_is_copy: mx.array,
    child_counts: mx.array,
    cand_ids: mx.array,
    q_base: mx.array,
    cand_counts: mx.array,
    tree_depths: mx.array,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    is_stochastic: bool = True,
    seed: int = 0,
    position: int = 0,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Run 3-stage GPU greedy/sampled tree verification returning ``(packet, child_outcomes, child_q_out)``.

    Total GPU->CPU sync footprint is strictly ``< 2 KB`` (zero ``[W, 201024]`` transfers).
    Returns ``None`` off Metal GPU or if launch limits refuse the dispatch.
    """
    if not _gpu_ready(use_metal) or target_logits.ndim != 2:
        return None
    w, vocab = int(target_logits.shape[0]), int(target_logits.shape[1])
    max_c = int(child_toks.shape[1])
    max_k = int(cand_ids.shape[1])
    if (
        w < 1
        or w > 32
        or max_c < 1
        or max_c > 16
        or max_k < 1
        or max_k > 32
        or target_logits.dtype not in _METAL_DTYPES
    ):
        return None

    greedy = 1 if float(temperature) <= 0.0 else 0
    inv_temp = 1.0 if greedy else (1.0 / max(float(temperature), 1e-6))
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = int(np.int32(np.uint32(seed_u64 & 0xFFFFFFFF)))
    k1 = int(np.int32(np.uint32((seed_u64 >> 32) & 0xFFFFFFFF)))

    f_pi = mx.array([w, int(top_k or 0), greedy, 0], dtype=mx.int32)
    f_pf = mx.array([float(inv_temp), float(top_p), float(min_p)], dtype=mx.float32)
    d_pi = mx.array(
        [w, int(position), k0, k1, greedy, 1 if is_stochastic else 0], dtype=mx.int32
    )
    d_pf = mx.array([float(inv_temp), float(min_p)], dtype=mx.float32)
    w_pi = mx.array([w], dtype=mx.int32)

    try:
        src = mx.contiguous(target_logits)
        f_stats, f_meta = _target_filter_stats_kernel()(
            inputs=[src, f_pi, f_pf],
            template=[("T", src.dtype), ("V", vocab)],
            grid=(256, w, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(w, 4), (w, 2)],
            output_dtypes=[mx.float32, mx.int32],
        )
        sel_next, sel_child, ch_out, ch_q = _tree_verify_draw_kernel()(
            inputs=[
                src,
                f_stats,
                f_meta,
                mx.contiguous(child_toks.astype(mx.int32)),
                mx.contiguous(child_rows.astype(mx.int32)),
                mx.contiguous(child_is_copy.astype(mx.int32)),
                mx.contiguous(child_counts.astype(mx.int32)),
                mx.contiguous(cand_ids.astype(mx.int32)),
                mx.contiguous(q_base.astype(mx.float32)),
                mx.contiguous(cand_counts.astype(mx.int32)),
                mx.contiguous(tree_depths.astype(mx.int32)),
                d_pi,
                d_pf,
            ],
            template=[("T", src.dtype), ("V", vocab), ("MAX_C", max_c), ("MAX_K", max_k)],
            grid=(256, w, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(w,), (w,), (w, max_c), (w, max_c)],
            output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32],
        )
        (packet,) = _accept_walk_kernel()(
            inputs=[f_stats, sel_next, sel_child, w_pi],
            template=[("MAX_W", w)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(2 + 2 * w,)],
            output_dtypes=[mx.int32],
        )
        return packet, ch_out, ch_q
    except launch_limits.GroupRefused:
        return None


# Only route the expensive vocabulary draw. The FP64 walk owns the decision and
# verifies the predicted exit before consuming its token. Each packed tree has
# exactly one thread and at most 32 rows, even after a cohort drains.
_BATCH_EXIT_SOURCE = _METAL["_BATCH_EXIT_SOURCE"]


@lru_cache(maxsize=1)
def _batch_exit_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_batch_exit",
        input_names=["weights", "totals", "proposals", "nodes", "edges", "roots", "coins"],
        output_names=["exits"],
        source=_BATCH_EXIT_SOURCE,
    )


# Legacy single-pass verify_tree_gpu wrapper (kept for backwards compatibility)
_TREE_VERIFY_HEADER = _GPU_VERIFY_HEADER

_TREE_ROW_STATS_SOURCE = _METAL["_TREE_ROW_STATS_SOURCE"]

_TREE_WALK_VERIFY_SOURCE = _METAL["_TREE_WALK_VERIFY_SOURCE"]


@lru_cache(maxsize=1)
def _tree_row_stats_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_tree_target_stats",
        input_names=["target_logits", "tree_depths", "support_ids", "support_lens", "params_i", "params_f"],
        output_names=["row_stats", "row_winners", "support_p"],
        header=_TREE_VERIFY_HEADER,
        source=_TREE_ROW_STATS_SOURCE,
    )


@lru_cache(maxsize=1)
def _tree_walk_verify_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_tree_verify",
        input_names=[
            "row_stats",
            "row_winners",
            "support_ids",
            "support_lens",
            "support_p",
            "support_q",
            "tree_tokens",
            "tree_parents",
            "tree_is_copy",
            "params_i",
        ],
        output_names=["packet"],
        header=_TREE_VERIFY_HEADER,
        source=_TREE_WALK_VERIFY_SOURCE,
    )


def verify_tree_gpu(
    target_logits: mx.array,
    *,
    tree_tokens: mx.array,
    tree_parents: mx.array,
    tree_depths: mx.array,
    tree_is_copy: mx.array,
    support_ids: mx.array,
    support_lens: mx.array,
    support_q: mx.array,
    temperature: float = 0.0,
    seed: int = 0,
    position: int = 0,
    use_metal: bool = True,
) -> mx.array | None:
    """Run exact GPU greedy or without-replacement multi-child tree verification (legacy interface)."""
    if not _gpu_ready(use_metal) or target_logits.ndim != 2:
        return None
    w, vocab = int(target_logits.shape[0]), int(target_logits.shape[1])
    max_sup = int(support_ids.shape[1])
    if w < 1 or w > 32 or max_sup < 1 or max_sup > 32 or target_logits.dtype not in _METAL_DTYPES:
        return None

    greedy = 1 if float(temperature) <= 0.0 else 0
    inv_temp = 1.0 if greedy else (1.0 / max(float(temperature), 1e-6))
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = int(np.int32(np.uint32(seed_u64 & 0xFFFFFFFF)))
    k1 = int(np.int32(np.uint32((seed_u64 >> 32) & 0xFFFFFFFF)))

    stats_pi = mx.array([int(position), k0, k1, greedy], dtype=mx.int32)
    stats_pf = mx.array([float(inv_temp)], dtype=mx.float32)
    walk_pi = mx.array([w, int(position), k0, k1, greedy], dtype=mx.int32)

    try:
        row_stats, row_winners, support_p = _tree_row_stats_kernel()(
            inputs=[
                mx.contiguous(target_logits),
                mx.contiguous(tree_depths.astype(mx.int32)),
                mx.contiguous(support_ids.astype(mx.int32)),
                mx.contiguous(support_lens.astype(mx.int32)),
                stats_pi,
                stats_pf,
            ],
            template=[("T", target_logits.dtype), ("V", vocab), ("MAX_SUP", max_sup)],
            grid=(256, w, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(w, 4), (w, 2), (w, max_sup)],
            output_dtypes=[mx.float32, mx.int32, mx.float32],
        )
        (packet,) = _tree_walk_verify_kernel()(
            inputs=[
                row_stats,
                row_winners,
                mx.contiguous(support_ids.astype(mx.int32)),
                mx.contiguous(support_lens.astype(mx.int32)),
                support_p,
                mx.contiguous(support_q.astype(mx.float32)),
                mx.contiguous(tree_tokens.astype(mx.int32)),
                mx.contiguous(tree_parents.astype(mx.int32)),
                mx.contiguous(tree_is_copy.astype(mx.int32)),
                walk_pi,
            ],
            template=[("MAX_W", w), ("MAX_SUP", max_sup)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(2 + 2 * w,)],
            output_dtypes=[mx.int32],
        )
        return packet
    except launch_limits.GroupRefused:
        return None


# ---------------------------------------------------------------------------
# 6. Pure-CPU Exact Mirror of Kernel A + B + C (for CPU Exactness Verification)
# ---------------------------------------------------------------------------


def target_filter_stats_cpu_sim(
    logits_row: np.ndarray,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> tuple[float, float, int, float, int, int]:
    """Exact CPU simulation of ``mtplx_inkling_dflash2_target_filter_stats``.

    Returns ``(max_l, cutoff_val, cutoff_tie_id, z_nuc, argmax_id, status)``.
    """
    row = np.asarray(logits_row, dtype=np.float32).reshape(-1)
    v = int(row.size)
    if v == 0 or not bool(np.all(np.isfinite(row))):
        return 0.0, float("-inf"), -1, 0.0, 0, 1
    max_l = float(np.max(row))
    argmax_id = int(np.flatnonzero(row == max_l)[0])
    temp = float(temperature)
    if temp <= 0.0:
        return max_l, max_l, argmax_id, 1.0, argmax_id, 0

    inv_t = 1.0 / temp
    ids = np.arange(v, dtype=np.int32)
    ex = np.exp((row.astype(np.float64) - max_l) * inv_t)
    z_full = float(ex.sum())
    tk = int(top_k or 0)
    use_k = 0 < tk < v
    use_p = 0.0 < float(top_p) < 1.0
    status = 0

    if not use_k and not use_p:
        cut_val = float("-inf")
        cut_tid = v - 1
    else:
        order = np.lexsort((ids, -row))
        sorted_vals = row[order]
        sorted_ex = ex[order]
        cum_before = np.concatenate(([0.0], np.cumsum(sorted_ex)[:-1]))
        p_target = float(top_p) * z_full
        cut_idx = 0
        for rank in range(v):
            if use_p and rank > 0 and abs(float(cum_before[rank]) - p_target) <= 5e-5 * z_full:
                status = 2
            keep_k = (not use_k) or (rank < tk)
            keep_p = (not use_p) or (rank == 0) or (float(cum_before[rank]) < p_target)
            if keep_k and keep_p:
                cut_idx = rank
            else:
                break
        cut_val = float(sorted_vals[cut_idx])
        cut_tid = int(order[cut_idx])

    in_kp = (row > cut_val) | ((row == cut_val) & (ids <= cut_tid))
    mp = float(min_p)
    if mp > 0.0:
        if mp >= 1.0:
            if bool(np.any(in_kp & (row < max_l) & (ex >= 1.0 - 1e-5))):
                status = 2
            in_nuc = in_kp & (row >= max_l)
            z_nuc = float(np.count_nonzero(in_nuc))
        else:
            if bool(np.any(in_kp & (row < max_l) & (np.abs(ex - mp) <= 1e-5))):
                status = 2
            in_nuc = in_kp & (ex >= mp)
            z_nuc = float(ex[in_nuc].sum())
    else:
        z_nuc = float(ex[in_kp].sum())
    if z_nuc <= 0.0:
        status = 2
    return max_l, cut_val, cut_tid, z_nuc, argmax_id, status


def verify_node_gpu_cpu_sim(
    logits_row: np.ndarray,
    *,
    child_tokens: Sequence[int],
    child_is_copy: Sequence[bool],
    cand_ids: Sequence[int],
    q_base: Sequence[float],
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    is_stochastic: bool = True,
    rng: np.random.Generator,
) -> tuple[int | None, int]:
    """Exact pure-CPU simulator of Kernel A + Kernel B for 1 node (statistical proof harness).

    Uses the exact 4-scalar nucleus predicate ``(max_l, cutoff_val, cutoff_tie_id, Z_nuc)``,
    sparse multi-child without-replacement rejection over ``S_u``, and Gumbel-max outside ``S_u``.
    Returns ``(accepted_child_idx_or_None, emitted_token)``.
    """
    row = np.asarray(logits_row, dtype=np.float32).reshape(-1)
    v = int(row.size)
    max_l, cut_val, cut_tid, z_nuc, argmax_id, status = target_filter_stats_cpu_sim(
        row, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p
    )
    if status == 1:
        raise ValueError("Target logits contain non-finite values")
    if float(temperature) <= 0.0:
        for i, ct in enumerate(child_tokens):
            if int(ct) == argmax_id:
                return i, argmax_id
        return None, argmax_id

    inv_t = 1.0 / float(temperature)
    mp = float(min_p)
    ids_all = np.arange(v, dtype=np.int32)
    ex_all = np.exp((row.astype(np.float64) - max_l) * inv_t)
    in_kp = (row > cut_val) | ((row == cut_val) & (ids_all <= cut_tid))
    if mp >= 1.0:
        in_nuc_mask = in_kp & (row >= max_l)
    elif mp > 0.0:
        in_nuc_mask = in_kp & (ex_all >= mp)
    else:
        in_nuc_mask = in_kp

    def _gumbel_draw(mask: np.ndarray) -> int:
        valid_ids = np.flatnonzero(mask)
        if valid_ids.size == 0:
            return argmax_id
        log_w = np.zeros(valid_ids.size, dtype=np.float64) if mp >= 1.0 else (
            (row[valid_ids].astype(np.float64) - max_l) * inv_t
        )
        u = rng.uniform(1e-15, 1.0 - 1e-15, size=valid_ids.size)
        g = np.log(-np.log(u))
        keys = log_w - g
        return int(valid_ids[int(np.argmax(keys))])

    if not child_tokens:
        return None, _gumbel_draw(in_nuc_mask)

    sup_tok: list[int] = []
    sup_idx: dict[int, int] = {}
    sup_q_list: list[float] = []
    for tk, qv in zip(cand_ids, q_base):
        t = int(tk)
        if 0 <= t < v:
            if t not in sup_idx:
                sup_idx[t] = len(sup_tok)
                sup_tok.append(t)
                sup_q_list.append(float(qv))
            else:
                sup_q_list[sup_idx[t]] += float(qv)
    qb_sum = sum(sup_q_list)
    if qb_sum > 1e-12:
        sup_q_list = [x / qb_sum for x in sup_q_list]
    for tk in child_tokens:
        t = int(tk)
        if 0 <= t < v and t not in sup_idx:
            sup_idx[t] = len(sup_tok)
            sup_tok.append(t)
            sup_q_list.append(0.0)

    n_sup = len(sup_tok)
    sup_q = np.asarray(sup_q_list, dtype=np.float64)
    p_rem = np.zeros(n_sup, dtype=np.float64)
    for s, tk in enumerate(sup_tok):
        if in_nuc_mask[tk]:
            p_rem[s] = (1.0 / z_nuc) if mp >= 1.0 else (float(ex_all[tk]) / z_nuc)
    out_mass = max(0.0, 1.0 - float(p_rem.sum()))
    used_stoch: set[int] = set()

    for i, (tk_raw, is_cp) in enumerate(zip(child_tokens, child_is_copy)):
        tk = int(tk_raw)
        slot = sup_idx.get(tk, -1)
        if slot < 0:
            continue
        if bool(is_cp) or not is_stochastic or qb_sum <= 1e-12:
            q_vec = np.zeros(n_sup, dtype=np.float64)
            q_vec[slot] = 1.0
            q_tok = 1.0
        else:
            q_vec = sup_q.copy()
            for ps in used_stoch:
                q_vec[ps] = 0.0
            qs = float(q_vec.sum())
            if qs > 1e-12:
                q_vec /= qs
                q_tok = float(q_vec[slot])
            else:
                q_vec[:] = 0.0
                q_vec[slot] = 1.0
                q_tok = 1.0
            used_stoch.add(slot)

        p_tok = float(p_rem[slot])
        alpha = (1.0 if p_tok > 0.0 else 0.0) if q_tok <= 0.0 else min(1.0, p_tok / q_tok)
        if float(rng.random()) < alpha:
            return i, tk

        r = np.maximum(p_rem - q_vec, 0.0)
        z_r = out_mass + float(r.sum())
        if z_r > 1e-12:
            p_rem = r / z_r
            out_mass = out_mass / z_r

    in_tot = float(p_rem.sum())
    tot = in_tot + out_mass
    if tot <= 1e-12:
        return None, _gumbel_draw(in_nuc_mask)
    u_bon = float(rng.random()) * tot
    if u_bon < in_tot or out_mass <= 0.0:
        acc = 0.0
        for s in range(n_sup):
            acc += float(p_rem[s])
            if acc >= u_bon:
                return None, sup_tok[s]
        return None, sup_tok[-1]

    out_mask = in_nuc_mask.copy()
    out_mask[sup_tok] = False
    if bool(np.any(out_mask)):
        return None, _gumbel_draw(out_mask)
    if in_tot > 1e-12:
        u_fb = float(rng.random()) * in_tot
        acc = 0.0
        for s in range(n_sup):
            acc += float(p_rem[s])
            if acc >= u_fb:
                return None, sup_tok[s]
    return None, argmax_id


def metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal compiler syntax validation."""
    return {
        "dyn_conv": ("", _DYN_CONV_SOURCE),
        "dyn_conv_res": ("", _DYN_CONV_RES_SOURCE),
        "swiglu": ("", _SWIGLU_SOURCE),
        "qkv_prep": ("", _QKV_PREP_SOURCE),
        "ring_mask": ("", _RING_MASK_SOURCE),
        "topk_shard": (_TOPK_HEADER, _TOPK_SHARD_SOURCE),
        "topk_merge": (_TOPK_HEADER, _TOPK_MERGE_SOURCE),
        "selector_edges": (_SELECTOR_EDGE_HEADER, _SELECTOR_EDGE_SOURCE),
        "tree_builder": (_TREE_BUILDER_HEADER, _TREE_BUILDER_SOURCE),
        "target_filter_stats": (_GPU_VERIFY_HEADER, _TARGET_FILTER_STATS_SOURCE),
        "tree_verify_draw": (_GPU_VERIFY_HEADER, _TREE_VERIFY_DRAW_SOURCE),
        "accept_walk": ("", _ACCEPT_WALK_SOURCE),
        "tree_row_stats": (_TREE_VERIFY_HEADER, _TREE_ROW_STATS_SOURCE),
        "tree_walk_verify": (_TREE_VERIFY_HEADER, _TREE_WALK_VERIFY_SOURCE),
    }


__all__ = [
    "build_best_first_tree_batch_gpu",
    "build_best_first_tree_gpu",
    "grouped_dynamic_conv",
    "grouped_dynamic_conv_ref",
    "metal_sources_for_syntax_check",
    "qkv_prep_fused",
    "qkv_prep_ref",
    "ring_block_mask_gpu",
    "selector_edge_scores",
    "selector_edge_scores_batch",
    "selector_edge_scores_ref",
    "swiglu_joined",
    "target_filter_stats_cpu_sim",
    "topk_logits_ref",
    "topk_logits_sharded",
    "verify_node_gpu_cpu_sim",
    "verify_tree_gpu",
    "verify_tree_sampled_gpu",
]
