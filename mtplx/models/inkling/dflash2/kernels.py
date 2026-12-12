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

from .. import launch_limits

_METAL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# ---------------------------------------------------------------------------
# 1. Grouped Dynamic Causal Convolution (STAGE=0/1, ADD_RES=0/1, B >= 1)
# ---------------------------------------------------------------------------

_DYN_CONV_BODY = r"""
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(B * L * H);
    if (idx >= total) return;
    const int ch = int(idx) % H;
    const int rem = int(idx) / H;
    const int pos = rem % L;
    const int b = rem / L;
    const int grp = ch / GS;
    const int n_groups = H / GS;
    const int row_base = b * L;
    T acc = T(0);
    for (int tap = 0; tap < KS; ++tap) {
        const T src = (pos >= tap) ? x[(row_base + (pos - tap)) * H + ch] : T(0);
        const int base_row = (PACKED_DYN != 0) ? (STAGE * KS + tap) : tap;
        const T base_term = T(float(base[base_row * H + ch]) * float(src));
        acc = T(float(acc) + float(base_term));
        const int dyn_idx = (PACKED_DYN != 0)
            ? ((((row_base + pos) * 2 + STAGE) * KS + tap) * n_groups + grp)
            : (((row_base + pos) * KS + tap) * n_groups + grp);
        const T dyn_coeff = dyn[dyn_idx];
        const T dyn_term = T(float(dyn_coeff) * float(src));
        acc = T(float(acc) + float(dyn_term));
    }
"""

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

_QKV_PREP_SOURCE = r"""
    // Grid: x = 32 * (QH + 2*KH) (1 simdgroup per output head), y = B * L.
    const uint head_idx = threadgroup_position_in_grid.x;
    const uint row_idx = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint total_heads = uint(QH + 2 * KH);
    if (head_idx >= total_heads || row_idx >= uint(B * L)) return;

    const int b = int(row_idx) / L;
    const int pos = int(row_idx) % L;
    const int q_dim = QH * HD;
    const int kv_dim = KH * HD;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const device T* row_ptr = qkv + size_t(row_idx) * size_t(qkv_dim);

    if (head_idx >= uint(QH + KH)) {
        // V head: direct transpose copy.
        const int h = int(head_idx) - (QH + KH);
        const device T* src = row_ptr + q_dim + kv_dim + h * HD;
        device T* dst = v_out + size_t((b * KH + h) * L + pos) * size_t(HD);
        for (int d = int(lane); d < HD; d += 32) {
            dst[d] = src[d];
        }
        return;
    }

    const bool is_q = (head_idx < uint(QH));
    const int h = is_q ? int(head_idx) : (int(head_idx) - QH);
    const device T* src = is_q ? (row_ptr + h * HD) : (row_ptr + q_dim + h * HD);
    const device T* nw = is_q ? q_norm : k_norm;
    device T* dst = is_q
        ? (q_out + size_t((b * QH + h) * L + pos) * size_t(HD))
        : (k_out + size_t((b * KH + h) * L + pos) * size_t(HD));

    const float eps = as_type<float>(uint(EPS_BITS));
    const float log_theta = as_type<float>(uint(LOG_THETA_BITS));
    const int off = (PER_BATCH_OFF != 0) ? offsets[b] : offsets[0];
    const float pos_f = float(off + pos);

    float ss = 0.0f;
    for (int d = int(lane); d < HD; d += 32) {
        const float v = float(src[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv_rms = metal::rsqrt(ss / float(HD) + eps);

    const int half_d = HD / 2;
    const float inv_hd = 2.0f / float(HD);
    for (int i = int(lane); i < half_d; i += 32) {
        const float x0 = float(T(float(src[i]) * inv_rms * float(nw[i])));
        const float x1 = float(T(float(src[i + half_d]) * inv_rms * float(nw[i + half_d])));
        const float freq = metal::exp(-log_theta * (float(i) * inv_hd));
        const float ang = pos_f * freq;
        const float c = metal::cos(ang);
        const float s = metal::sin(ang);
        dst[i] = T(x0 * c - x1 * s);
        dst[i + half_d] = T(x1 * c + x0 * s);
    }
"""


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

_RING_MASK_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    const int kv_len = CAP + Q_LEN;
    const uint total = uint(B * Q_LEN * kv_len);
    if (idx >= total) return;

    const int col = int(idx) % kv_len;
    const int rem = int(idx) / kv_len;
    const int q_i = rem % Q_LEN;
    const int b = rem / Q_LEN;

    const int meta_base = (PER_BATCH != 0) ? (b * 3) : 0;
    const int base_p = ctx_meta[meta_base + 0];
    const int stored_n = ctx_meta[meta_base + 1];
    const int write_p = ctx_meta[meta_base + 2];
    const int anc_p = (PER_BATCH != 0) ? anchor_pos[b] : anchor_pos[0];
    const int q_pos = anc_p + q_i;

    bool allowed = false;
    if (col < CAP) {
        const bool is_full = (stored_n >= CAP);
        const int chrono = is_full ? ((col - write_p + CAP) % CAP) : col;
        bool valid_slot = is_full ? true : (col < stored_n);
        if (WINDOW > 0) {
            const int min_chrono = metal::max(stored_n - (WINDOW - 1), 0);
            valid_slot = valid_slot && (chrono >= min_chrono);
        }
        if (IS_SLIDING != 0 && WINDOW > 0) {
            const int slot_pos = base_p + chrono;
            const int dist = (q_pos >= slot_pos) ? (q_pos - slot_pos) : (slot_pos - q_pos);
            allowed = valid_slot && (dist < WINDOW);
        } else {
            allowed = valid_slot;
        }
    } else {
        const int blk_j = col - CAP;
        if (IS_SLIDING != 0 && WINDOW > 0) {
            const int dist = (q_i >= blk_j) ? (q_i - blk_j) : (blk_j - q_i);
            allowed = (dist < WINDOW);
        } else {
            allowed = true;
        }
    }
    mask_out[idx] = allowed ? T(0) : T(-INFINITY);
"""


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

_TOPK_SHARD_SOURCE = r"""
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint shard = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int chunk = (V + S - 1) / S;
    const int begin = int(shard) * chunk;
    const int end = metal::min(begin + chunk, V);
    const device T* src = logits + size_t(row) * size_t(V);

    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int col = begin + int(tid); col < end; col += NT) {
        float cval = float(src[col]);
        if (!dflash2_better_cand(cval, col, vals[K - 1], ids[K - 1])) continue;
        int cid = col;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];

    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = (size_t(row) * size_t(S) + size_t(shard)) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            shard_ids[out_base + r] = (win_lane < 32u) ? best_id : -1;
            shard_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
"""

_TOPK_MERGE_SOURCE = r"""
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int total = S * K;
    const size_t in_base = size_t(row) * size_t(total);
    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int p = int(tid); p < total; p += NT) {
        float cval = shard_vals[in_base + p];
        int cid = shard_ids[in_base + p];
        if (cid < 0 || !dflash2_better_cand(cval, cid, vals[K - 1], ids[K - 1])) continue;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = size_t(row) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            out_ids[out_base + r] = (win_lane < 32u) ? best_id : 0;
            out_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
"""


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

_SELECTOR_EDGE_SOURCE = r"""
    // Grid: x = 32 * K (one simdgroup per successor b in 0..K-1),
    //       y = 1 + (M - 1) * K (row 0 = anchor -> pos 0; row 1 + (t-1)*K + a = pos t-1 cand a -> pos t),
    //       z = B (batch lane).
    const uint row = threadgroup_position_in_grid.y;
    const uint b_lane = threadgroup_position_in_grid.z;
    const uint b = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (b >= uint(K)) return;

    const float cap = params[0];
    const float edge_w = params[1];
    const int total_rows = 1 + metal::max(0, M - 1) * K;
    auto cands_b = cands + size_t(b_lane) * size_t(M * K);
    auto unary_b = unary + size_t(b_lane) * size_t(M * K);
    const device T* hp_b = h_proj + size_t(b_lane) * size_t(M * R);

    const int pos = (row == 0u) ? 0 : (1 + int(row - 1u) / K);
    const int pred_tok = (row == 0u)
        ? anchor[b_lane]
        : cands_b[(pos - 1) * K + int(row - 1u) % K];
    const int succ_tok = cands_b[pos * K + int(b)];

    const device T* pred_row = pred_cb + size_t(pred_tok) * size_t(R);
    const device T* succ_row = succ_cb + size_t(succ_tok) * size_t(R);
    const device T* h_row = hp_b + size_t(pos) * size_t(R);

    float dot = 0.0f;
    for (int r = int(lane); r < R; r += 32) {
        const float prod = float(pred_row[r]) * float(h_row[r]);
        dot = metal::fma(prod, float(succ_row[r]), dot);
    }
    dot = simd_sum(dot);

    if (lane == 0u) {
        const float u = unary_b[pos * K + int(b)];
        float score;
        if (AFTER_CORRECTION) {
            score = dflash2_softcap(u + edge_w * dot, cap);
        } else {
            score = dflash2_softcap(u, cap) + edge_w * dot;
        }
        const size_t out_row = size_t(b_lane) * size_t(total_rows) + size_t(row);
        all_scores[out_row * size_t(K) + size_t(b)] = score;
    }
"""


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

_TREE_BUILDER_HEADER = r"""
#define DF2_M0 0xD2511F53u
#define DF2_M1 0xCD9E8D57u
#define DF2_W0 0x9E3779B9u
#define DF2_W1 0xBB67AE85u

inline uint4 df2_philox(uint4 c, uint2 k) {
    for (int r = 0; r < 10; ++r) {
        uint hi0 = metal::mulhi(DF2_M0, c.x);
        uint lo0 = DF2_M0 * c.x;
        uint hi1 = metal::mulhi(DF2_M1, c.z);
        uint lo1 = DF2_M1 * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k += uint2(DF2_W0, DF2_W1);
    }
    return c;
}

inline float df2_uniform01(uint2 key, uint c0, uint c1, uint c2, uint c3) {
    uint4 r = df2_philox(uint4(c0, c1, c2, c3), key);
    return metal::fma(float(r.x), 0x1p-32f, (float(r.y) + 0.5f) * 0x1p-64f);
}

inline float df2_log1p(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::log(u) * (x / (u - 1.0f));
}

inline float df2_exponential(uint hi, uint lo) {
    if (hi >= 0x80000000u) {
        float om = metal::fma(float(~hi), 0x1p-32f, (float(~lo) + 0.5f) * 0x1p-64f);
        return metal::max(-df2_log1p(-om), 1e-37f);
    }
    float w = metal::fma(float(hi), 0x1p-32f, (float(lo) + 0.5f) * 0x1p-64f);
    return metal::max(-metal::log(metal::max(w, 1e-37f)), 1e-37f);
}

inline float df2_log_exponential(uint2 key, uint vocab_idx, uint row_pos, uint purpose) {
    uint4 r = df2_philox(uint4(vocab_idx, row_pos, purpose, 0u), key);
    return metal::log(df2_exponential(r.x, r.y));
}

inline float df2_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + metal::exp(-x));
    }
    float z = metal::exp(x);
    return z / (1.0f + z);
}

template <typename InterceptPtr>
inline float df2_calib_predict(
    float q_prob,
    int depth,
    float slope,
    InterceptPtr intercepts,
    int max_d
) {
    float p = metal::clamp(q_prob, 1e-6f, 1.0f - 1e-6f);
    float lg = metal::log(p / (1.0f - p));
    int idx = metal::clamp(depth - 1, 0, max_d - 1);
    float z = slope * lg + intercepts[idx];
    return metal::clamp(df2_sigmoid(z), 0.005f, 0.995f);
}

inline float df2_calib_copy_predict(float copy_rate, int depth) {
    float decay = metal::pow(0.985f, float(metal::max(0, depth - 1)));
    return metal::clamp(copy_rate * decay, 0.05f, 0.99f);
}
"""

_TREE_BUILDER_SOURCE = r"""
    // Grid: (1, B, 1), Threadgroup: (1, 1, 1).
    // One lane builds up to MAX_W <= 32 preorder nodes with:
    //   - Greedy best-first (sampled == 0) OR unbiased Gumbel-top-C without replacement (sampled != 0)
    //   - Exact TreeCalib logistic calibration
    //   - Optional proposal shaping (top_p, min_p, top_k) on q_base
    //   - Copy-chain splice with zero duplicate siblings
    //   - DFS preorder renumbering + ancestor bitmasks + 4-tap conv hist_idx + next_q + draws
    if (thread_position_in_threadgroup.x != 0u) return;
    const uint b_lane = threadgroup_position_in_grid.y;
    if (b_lane >= uint(B)) return;

    auto pi = params_i + size_t(b_lane) * 9u;
    auto pf = params_f + size_t(b_lane) * 6u;
    const int max_w = metal::clamp(pi[0], 1, MAX_W);
    const int max_children = metal::clamp(pi[1], 1, K);
    const int anchor_id = pi[2];
    const uint pos_base = uint(pi[3]);
    const int sampled = pi[4];
    const uint2 rng_key = uint2(uint(pi[5]), uint(pi[6]));
    const int copy_reserve = metal::clamp(pi[7], 0, max_w - 1);
    const int prop_top_k = pi[8];

    const float inv_temp = pf[0];
    const float tau = pf[1];
    const float calib_slope = pf[2];
    const float calib_copy_rate = pf[3];
    const float prop_top_p = pf[4];
    const float prop_min_p = pf[5];

    auto cands_b = cands + size_t(b_lane) * size_t(M * K);
    auto s0_b = scores0 + size_t(b_lane) * size_t(K);
    auto se_b = scores_edges + size_t(b_lane) * size_t(metal::max(1, M - 1) * K * K);
    auto copy_b = copy_ids + size_t(b_lane) * size_t(MAX_COPY);
    const int copy_len = metal::clamp(copy_lens[b_lane], 0, MAX_COPY);

    threadgroup int raw_tok[MAX_W];
    threadgroup int raw_par[MAX_W];
    threadgroup int raw_dep[MAX_W];
    threadgroup int raw_cand_idx[MAX_W];
    threadgroup int raw_is_copy[MAX_W];
    threadgroup float raw_q_cond[MAX_W];
    threadgroup float raw_cal_prob[MAX_W];
    threadgroup float raw_gumbel[MAX_W];
    threadgroup float raw_reach[MAX_W];
    threadgroup uint used_mask[MAX_W];
    threadgroup int child_cnt[MAX_W];
    threadgroup float rem_mass[MAX_W];
    threadgroup float q_table[MAX_W * K];
    threadgroup float g_table[MAX_W * K];

    // Helper lambda-equivalent inline init for node slot `u` via loop over one-shot setup.
    raw_tok[0] = anchor_id;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_cand_idx[0] = -1;
    raw_is_copy[0] = 0;
    raw_q_cond[0] = 1.0f;
    raw_cal_prob[0] = 1.0f;
    raw_gumbel[0] = 0.0f;
    raw_reach[0] = 1.0f;
    used_mask[0] = 0u;
    child_cnt[0] = 0;
    rem_mass[0] = 1.0f;

    // Initialize node 0's proposal q_base and Gumbel keys.
    {
        float mx_v = -INFINITY;
        for (int b = 0; b < K; ++b) {
            float scaled = (s0_b[b] * inv_temp) / tau;
            q_table[b] = scaled;
            mx_v = metal::max(mx_v, scaled);
        }
        float z = 0.0f;
        for (int b = 0; b < K; ++b) {
            float e = metal::exp(q_table[b] - mx_v);
            q_table[b] = e;
            z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int b = 0; b < K; ++b) q_table[b] *= inv_z;

        // Optional proposal shaping (top_k / top_p / min_p) on q_base (100% lossless!).
        if (sampled != 0 && ((prop_top_k > 0 && prop_top_k < K) || (prop_top_p > 0.0f && prop_top_p < 1.0f) || prop_min_p > 0.0f)) {
            int ord[K];
            for (int i = 0; i < K; ++i) ord[i] = i;
            for (int i = 1; i < K; ++i) {
                int key_i = ord[i];
                float key_v = q_table[key_i];
                int j = i - 1;
                while (j >= 0 && q_table[ord[j]] < key_v) {
                    ord[j + 1] = ord[j];
                    j -= 1;
                }
                ord[j + 1] = key_i;
            }
            const float p_max = q_table[ord[0]];
            float cum = 0.0f;
            float kept_z = 0.0f;
            for (int r = 0; r < K; ++r) {
                int idx = ord[r];
                float pv = q_table[idx];
                bool keep = true;
                if (prop_top_k > 0 && prop_top_k < K && r >= prop_top_k) keep = false;
                if (prop_top_p > 0.0f && prop_top_p < 1.0f && r > 0 && cum >= prop_top_p) keep = false;
                if (prop_min_p > 0.0f && r > 0 && pv < prop_min_p * p_max) keep = false;
                cum += pv;
                if (!keep) q_table[idx] = 0.0f;
                else kept_z += pv;
            }
            if (kept_z > 1e-12f) {
                float inv_kz = 1.0f / kept_z;
                for (int b = 0; b < K; ++b) q_table[b] *= inv_kz;
            }
        }
        for (int b = 0; b < K; ++b) {
            float qv = q_table[b];
            if (sampled != 0 && qv > 0.0f) {
                float g = df2_log_exponential(rng_key, uint(b), pos_base, 0x54524545u ^ (b_lane * 997u));
                g_table[b] = metal::log(qv) - g;
            } else {
                g_table[b] = -INFINITY;
            }
        }
    }

    const int draft_cap = (copy_len > 0 && sampled != 0) ? metal::max(1, max_w - copy_reserve) : max_w;
    int n = 1;

    while (n < draft_cap) {
        int best_parent = -1;
        float best_prio = -1.0f;
        for (int u = 0; u < n; ++u) {
            if (raw_dep[u] >= M) continue;
            if (child_cnt[u] >= max_children) continue;
            if (rem_mass[u] <= 1e-7f) continue;
            // Deterministic expected marginal priority (never peeks at unrealized Gumbel draws!).
            float max_q = 0.0f;
            for (int b = 0; b < K; ++b) {
                if ((used_mask[u] & (1u << uint(b))) == 0u) {
                    max_q = metal::max(max_q, q_table[u * K + b]);
                }
            }
            if (max_q <= 0.0f) continue;
            float p_est = df2_calib_predict(max_q, raw_dep[u] + 1, calib_slope, calib_intercepts, MAX_D);
            float prio = raw_reach[u] * p_est;
            if (prio > best_prio) {
                best_prio = prio;
                best_parent = u;
            }
        }
        if (best_parent < 0 || best_prio <= 0.0f) break;

        int chosen = -1;
        float chosen_key = -INFINITY;
        const int next_dep = raw_dep[best_parent] + 1;
        for (int b = 0; b < K; ++b) {
            if ((used_mask[best_parent] & (1u << uint(b))) != 0u) continue;
            const float qv = q_table[best_parent * K + b];
            if (qv <= 0.0f) continue;
            // Avoid duplicate sibling tokens when vocab < K.
            const int cand_tok = cands_b[(next_dep - 1) * K + b];
            bool dup = false;
            for (int c = 1; c < n; ++c) {
                if (raw_par[c] == best_parent && raw_tok[c] == cand_tok) { dup = true; break; }
            }
            if (dup) continue;
            const float score_b = (sampled != 0) ? g_table[best_parent * K + b] : qv;
            if (chosen < 0 || score_b > chosen_key) {
                chosen_key = score_b;
                chosen = b;
            }
        }
        if (chosen < 0) {
            rem_mass[best_parent] = 0.0f;
            continue;
        }

        const float base_q = q_table[best_parent * K + chosen];
        const float chosen_cond_q = (rem_mass[best_parent] > 1e-12f) ? (base_q / rem_mass[best_parent]) : 0.0f;
        used_mask[best_parent] |= (1u << uint(chosen));
        child_cnt[best_parent] += 1;
        rem_mass[best_parent] = metal::max(0.0f, rem_mass[best_parent] - base_q);

        const float p_cal = df2_calib_predict(base_q, next_dep, calib_slope, calib_intercepts, MAX_D);
        raw_tok[n] = cands_b[(next_dep - 1) * K + chosen];
        raw_par[n] = best_parent;
        raw_dep[n] = next_dep;
        raw_cand_idx[n] = chosen;
        raw_is_copy[n] = 0;
        raw_q_cond[n] = chosen_cond_q;
        raw_cal_prob[n] = p_cal;
        raw_gumbel[n] = (sampled != 0) ? chosen_key : 0.0f;
        raw_reach[n] = raw_reach[best_parent] * p_cal;
        used_mask[n] = 0u;
        child_cnt[n] = 0;
        rem_mass[n] = (next_dep < M) ? 1.0f : 0.0f;

        if (next_dep < M) {
            float mx_v = -INFINITY;
            const int edge_base = (next_dep - 1) * K * K + chosen * K;
            for (int b = 0; b < K; ++b) {
                float scaled = (se_b[edge_base + b] * inv_temp) / tau;
                q_table[n * K + b] = scaled;
                mx_v = metal::max(mx_v, scaled);
            }
            float z = 0.0f;
            for (int b = 0; b < K; ++b) {
                float e = metal::exp(q_table[n * K + b] - mx_v);
                q_table[n * K + b] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (int b = 0; b < K; ++b) q_table[n * K + b] *= inv_z;

            if (sampled != 0 && ((prop_top_k > 0 && prop_top_k < K) || (prop_top_p > 0.0f && prop_top_p < 1.0f) || prop_min_p > 0.0f)) {
                int ord[K];
                for (int i = 0; i < K; ++i) ord[i] = i;
                for (int i = 1; i < K; ++i) {
                    int key_i = ord[i];
                    float key_v = q_table[n * K + key_i];
                    int j = i - 1;
                    while (j >= 0 && q_table[n * K + ord[j]] < key_v) {
                        ord[j + 1] = ord[j];
                        j -= 1;
                    }
                    ord[j + 1] = key_i;
                }
                const float p_max = q_table[n * K + ord[0]];
                float cum = 0.0f;
                float kept_z = 0.0f;
                for (int r = 0; r < K; ++r) {
                    int idx = ord[r];
                    float pv = q_table[n * K + idx];
                    bool keep = true;
                    if (prop_top_k > 0 && prop_top_k < K && r >= prop_top_k) keep = false;
                    if (prop_top_p > 0.0f && prop_top_p < 1.0f && r > 0 && cum >= prop_top_p) keep = false;
                    if (prop_min_p > 0.0f && r > 0 && pv < prop_min_p * p_max) keep = false;
                    cum += pv;
                    if (!keep) q_table[n * K + idx] = 0.0f;
                    else kept_z += pv;
                }
                if (kept_z > 1e-12f) {
                    float inv_kz = 1.0f / kept_z;
                    for (int b = 0; b < K; ++b) q_table[n * K + b] *= inv_kz;
                }
            }
            for (int b = 0; b < K; ++b) {
                float qv = q_table[n * K + b];
                if (sampled != 0 && qv > 0.0f) {
                    float g = df2_log_exponential(
                        rng_key, uint(b), pos_base + uint(next_dep),
                        0x54524545u ^ (uint(n) * 131u) ^ (b_lane * 997u)
                    );
                    g_table[n * K + b] = metal::log(qv) - g;
                } else {
                    g_table[n * K + b] = -INFINITY;
                }
            }
        } else {
            for (int b = 0; b < K; ++b) {
                q_table[n * K + b] = 0.0f;
                g_table[n * K + b] = -INFINITY;
            }
        }
        n += 1;
    }

    // Copy-chain splice (never introduces duplicate sibling tokens).
    int has_copy = 0;
    if (copy_len > 0) {
        int cur = 0;
        for (int si = 0; si < copy_len; ++si) {
            const int ctok = copy_b[si];
            if (ctok < 0) break;
            int existing = -1;
            for (int c = 1; c < n; ++c) {
                if (raw_par[c] == cur && raw_tok[c] == ctok) {
                    existing = c;
                    break;
                }
            }
            if (existing >= 0) {
                float boost = df2_calib_copy_predict(calib_copy_rate, raw_dep[existing]);
                raw_cal_prob[existing] = metal::max(raw_cal_prob[existing], boost);
                cur = existing;
                continue;
            }
            if (n >= max_w) break;
            const int d = raw_dep[cur] + 1;
            raw_tok[n] = ctok;
            raw_par[n] = cur;
            raw_dep[n] = d;
            raw_cand_idx[n] = -1;
            raw_is_copy[n] = 1;
            raw_q_cond[n] = 1.0f;
            raw_cal_prob[n] = df2_calib_copy_predict(calib_copy_rate, d);
            raw_gumbel[n] = 0.0f;
            raw_reach[n] = raw_reach[cur] * raw_cal_prob[n];
            used_mask[n] = 0u;
            child_cnt[n] = 0;
            rem_mass[n] = 0.0f;
            for (int b = 0; b < K; ++b) q_table[n * K + b] = 0.0f;
            has_copy = 1;
            cur = n;
            n += 1;
        }
    }

    // DFS preorder renumbering preserving sibling creation order.
    int order[MAX_W];
    int new_idx[MAX_W];
    int stack[MAX_W];
    int sp = 0;
    stack[sp++] = 0;
    int out_n = 0;
    while (sp > 0) {
        const int u = stack[--sp];
        order[out_n] = u;
        new_idx[u] = out_n;
        out_n += 1;
        for (int c = n - 1; c >= 1; --c) {
            if (raw_par[c] == u) stack[sp++] = c;
        }
    }

    const size_t base_w = size_t(b_lane) * size_t(MAX_W);
    uint masks[MAX_W];
    int final_par[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        if (i < out_n) {
            const int old = order[i];
            const int par = (raw_par[old] < 0) ? -1 : new_idx[raw_par[old]];
            final_par[i] = par;
            out_tokens[base_w + i] = raw_tok[old];
            out_parents[base_w + i] = par;
            out_depths[base_w + i] = raw_dep[old];
            masks[i] = (1u << uint(i)) | ((par >= 0) ? masks[par] : 0u);
            out_masks[base_w + i] = masks[i];

            const size_t q_dst = (base_w + size_t(i)) * size_t(K);
            for (int b = 0; b < K; ++b) {
                out_next_q[q_dst + b] = q_table[old * K + b];
            }
            const size_t d_dst = (base_w + size_t(i)) * 4u;
            out_draws[d_dst + 0u] = raw_q_cond[old];
            out_draws[d_dst + 1u] = raw_cal_prob[old];
            out_draws[d_dst + 2u] = float(raw_is_copy[old]);
            out_draws[d_dst + 3u] = raw_gumbel[old];
        } else {
            final_par[i] = -1;
            out_tokens[base_w + i] = 0;
            out_parents[base_w + i] = -1;
            out_depths[base_w + i] = 0;
            out_masks[base_w + i] = 0u;
            const size_t q_dst = (base_w + size_t(i)) * size_t(K);
            for (int b = 0; b < K; ++b) out_next_q[q_dst + b] = 0.0f;
            const size_t d_dst = (base_w + size_t(i)) * 4u;
            out_draws[d_dst + 0u] = 0.0f;
            out_draws[d_dst + 1u] = 0.0f;
            out_draws[d_dst + 2u] = 0.0f;
            out_draws[d_dst + 3u] = 0.0f;
        }
    }

    // Build 4-tap conv history lag indices [B, MAX_W, 4] (tail=[0,1,2], tree rows=[3..3+W-1]).
    for (int i = 0; i < MAX_W; ++i) {
        const size_t h_dst = (base_w + size_t(i)) * 4u;
        if (i < out_n) {
            int cur = i;
            int past = 0;
            for (int lag = 0; lag < 4; ++lag) {
                if (cur >= 0) {
                    out_hist_idx[h_dst + lag] = 3 + cur;
                    cur = final_par[cur];
                } else {
                    past += 1;
                    out_hist_idx[h_dst + lag] = metal::max(0, 3 - past);
                }
            }
        } else {
            out_hist_idx[h_dst + 0u] = 3;
            out_hist_idx[h_dst + 1u] = 2;
            out_hist_idx[h_dst + 2u] = 1;
            out_hist_idx[h_dst + 3u] = 0;
        }
    }
    out_meta[b_lane * 2u + 0u] = out_n;
    out_meta[b_lane * 2u + 1u] = has_copy;
"""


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

_GPU_VERIFY_HEADER = _TREE_BUILDER_HEADER + r"""
inline float2 df2_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 df2_ff_add(float2 a, float2 b) {
    float2 s = df2_two_sum(a.x, b.x);
    float lo = (a.y + b.y) + s.y;
    return df2_two_sum(s.x, lo);
}

inline uint df2_float_to_ord(float x) {
    uint b = as_type<uint>(x);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float df2_ord_to_float(uint o) {
    return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

inline bool df2_in_nucleus(
    float lv,
    int v,
    float max_l,
    float cutoff_val,
    int cutoff_tie_id,
    float inv_temp,
    float min_p
) {
    if (!(lv > cutoff_val || (lv == cutoff_val && v <= cutoff_tie_id))) return false;
    if (min_p <= 0.0f) return true;
    if (min_p >= 1.0f) return lv >= max_l;
    return metal::exp((lv - max_l) * inv_temp) >= min_p;
}

inline float2 df2_lse_merge(float2 a, float2 b) {
    if (a.x == -INFINITY) return b;
    if (b.x == -INFINITY) return a;
    float m = metal::max(a.x, b.x);
    return float2(m, a.y * metal::exp(a.x - m) + b.y * metal::exp(b.x - m));
}
"""

_TARGET_FILTER_STATS_SOURCE = r"""
    // Kernel A: One threadgroup (256 threads) per tree row u in 0..W-1.
    // Computes exact (max_l, cutoff_val, Z_nuc, status) and (cutoff_tie_id, argmax_id)
    // directly on GPU with ZERO [W, V] FP32 allocation and ZERO host sort.
    // Status codes: 0 = ok, 1 = non-finite logits, 2 = FP32 boundary ambiguity (host FP64 fallback).
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    constexpr int BINS = 256;
    constexpr int CAND_CAP = 512;

    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int W = params_i[0];
    if (row >= uint(W)) return;
    const int top_k_raw = params_i[1];
    const int greedy = params_i[2];
    const int top_k = (top_k_raw > 0 && top_k_raw < V) ? top_k_raw : 0;

    const float inv_temp = params_f[0];
    const float top_p = params_f[1];
    const float min_p = params_f[2];
    const bool use_k = (top_k > 0);
    const bool use_p = (top_p > 0.0f && top_p < 1.0f);
    const bool need_kp = (use_k || use_p);

    const device T* src = target_logits + size_t(row) * size_t(V);

    // ---- Pass 1: max_l, min_l, argmax_id, finiteness ----
    float t_max = -INFINITY;
    float t_min = INFINITY;
    int t_argmax = 0;
    int t_nonfin = 0;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        if (!metal::isfinite(lv)) {
            t_nonfin = 1;
        } else {
            if (lv > t_max || (lv == t_max && v < t_argmax)) {
                t_max = lv;
                t_argmax = v;
            }
            if (lv < t_min) t_min = lv;
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        const float omx = simd_shuffle_down(t_max, d);
        const int oam = simd_shuffle_down(t_argmax, d);
        const float omn = simd_shuffle_down(t_min, d);
        const int onf = simd_shuffle_down(t_nonfin, d);
        if (lane + d < 32u) {
            if (omx > t_max || (omx == t_max && oam < t_argmax)) {
                t_max = omx;
                t_argmax = oam;
            }
            t_min = metal::min(t_min, omn);
            t_nonfin |= onf;
        }
    }
    threadgroup float sg_max[NSG];
    threadgroup float sg_min[NSG];
    threadgroup int sg_am[NSG];
    threadgroup int sg_nf[NSG];
    if (lane == 0u) {
        sg_max[sg] = t_max;
        sg_min[sg] = t_min;
        sg_am[sg] = t_argmax;
        sg_nf[sg] = t_nonfin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_f[8];
    threadgroup int tg_i[8];
    threadgroup uint tg_u[4];
    // tg_f slots: [0]=row_max, [1]=row_min, [2]=z_full, [3]=z_minp, [4]=b_lo, [5]=b_hi, [6]=cutoff_val
    // tg_i slots: [0]=argmax, [1]=nonfin, [2]=ambig, [3]=bin_cnt, [4]=cutoff_tie_id, [5]=kp_ambig, [6]=need, [7]=id_lo
    // tg_u slots: [0]=lo_u, [1]=hi_u, [2]=id_hi
    if (tid == 0u) {
        float mx = sg_max[0];
        float mn = sg_min[0];
        int am = sg_am[0];
        int nf = sg_nf[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_max[g] > mx || (sg_max[g] == mx && sg_am[g] < am)) {
                mx = sg_max[g];
                am = sg_am[g];
            }
            mn = metal::min(mn, sg_min[g]);
            nf |= sg_nf[g];
        }
        tg_f[0] = mx;
        tg_f[1] = mn;
        tg_i[0] = am;
        tg_i[1] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_i[1] != 0 || !metal::isfinite(tg_f[0])) {
        if (tid == 0u) {
            filter_stats[row * 4u + 0u] = 0.0f;
            filter_stats[row * 4u + 1u] = -INFINITY;
            filter_stats[row * 4u + 2u] = 0.0f;
            filter_stats[row * 4u + 3u] = 1.0f;
            filter_meta[row * 2u + 0u] = -1;
            filter_meta[row * 2u + 1u] = 0;
        }
        return;
    }

    if (greedy != 0) {
        if (tid == 0u) {
            filter_stats[row * 4u + 0u] = tg_f[0];
            filter_stats[row * 4u + 1u] = tg_f[0];
            filter_stats[row * 4u + 2u] = 1.0f;
            filter_stats[row * 4u + 3u] = 0.0f;
            filter_meta[row * 2u + 0u] = tg_i[0];
            filter_meta[row * 2u + 1u] = tg_i[0];
        }
        return;
    }

    const float row_max = tg_f[0];
    const float row_min = tg_f[1];

    // ---- Pass 2: exact compensated Z_full + optional 256-bin histogram OR direct min_p Z_nuc ----
    threadgroup atomic_uint h_cnt[BINS];
    threadgroup atomic_uint h_mhi[BINS];
    threadgroup atomic_uint h_mlo[BINS];
    if (need_kp) {
        atomic_store_explicit(&h_cnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_mhi[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_mlo[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 z_full_t = float2(0.0f, 0.0f);
    float2 z_minp_t = float2(0.0f, 0.0f);
    int ambig_t = 0;

    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        const float d = (row_max - lv) * inv_temp;
        const float e = metal::exp(-d);
        z_full_t = df2_ff_add(z_full_t, float2(e, 0.0f));
        if (need_kp) {
            const uint b = (d < 32.0f) ? metal::min(uint(BINS - 1), uint(d * 8.0f)) : uint(BINS - 1);
            atomic_fetch_add_explicit(&h_cnt[b], 1u, memory_order_relaxed);
            if (use_p) {
                const ulong fp = (d < 32.0f) ? ulong(e * 0x1p24f) : 0ul;
                const uint hi = uint(fp >> 12);
                const uint lo = uint(fp & 0xFFFu);
                if (hi != 0u) atomic_fetch_add_explicit(&h_mhi[b], hi, memory_order_relaxed);
                if (lo != 0u) atomic_fetch_add_explicit(&h_mlo[b], lo, memory_order_relaxed);
            }
        } else if (min_p > 0.0f) {
            if (min_p >= 1.0f) {
                if (lv >= row_max) {
                    z_minp_t = df2_ff_add(z_minp_t, float2(1.0f, 0.0f));
                } else if (e >= 1.0f - 1e-5f) {
                    ambig_t = 1;
                }
            } else {
                if (lv < row_max && metal::abs(e - min_p) <= 1e-5f) ambig_t = 1;
                if (e >= min_p) z_minp_t = df2_ff_add(z_minp_t, float2(e, 0.0f));
            }
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 ozf = float2(simd_shuffle_down(z_full_t.x, d), simd_shuffle_down(z_full_t.y, d));
        float2 ozm = float2(simd_shuffle_down(z_minp_t.x, d), simd_shuffle_down(z_minp_t.y, d));
        int oam = simd_shuffle_down(ambig_t, d);
        if (lane + d < 32u) {
            z_full_t = df2_ff_add(z_full_t, ozf);
            z_minp_t = df2_ff_add(z_minp_t, ozm);
            ambig_t |= oam;
        }
    }
    threadgroup float2 sg_zf[NSG];
    threadgroup float2 sg_zm[NSG];
    threadgroup int sg_amb[NSG];
    if (lane == 0u) {
        sg_zf[sg] = z_full_t;
        sg_zm[sg] = z_minp_t;
        sg_amb[sg] = ambig_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float2 zf = sg_zf[0];
        float2 zm = sg_zm[0];
        int am = sg_amb[0];
        for (int g = 1; g < NSG; ++g) {
            zf = df2_ff_add(zf, sg_zf[g]);
            zm = df2_ff_add(zm, sg_zm[g]);
            am |= sg_amb[g];
        }
        tg_f[2] = zf.x + zf.y;
        tg_f[3] = zm.x + zm.y;
        tg_i[2] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!need_kp) {
        if (tid == 0u) {
            const float z_out = (min_p > 0.0f) ? tg_f[3] : tg_f[2];
            filter_stats[row * 4u + 0u] = row_max;
            filter_stats[row * 4u + 1u] = -INFINITY;
            filter_stats[row * 4u + 2u] = z_out;
            filter_stats[row * 4u + 3u] = (tg_i[2] != 0) ? 2.0f : 0.0f;
            filter_meta[row * 2u + 0u] = V - 1;
            filter_meta[row * 2u + 1u] = tg_i[0];
        }
        return;
    }

    // ---- Pass 3: Find exact (cutoff_val, cutoff_tie_id) from 256-bin bracket ----
    if (tid == 0u) {
        const float z_full = tg_f[2];
        const float p_target = top_p * z_full;
        const float p_slack = 2e-4f * z_full;

        int k_bin = BINS - 1;
        int p_bin_lo = BINS - 1;
        int p_bin_hi = BINS - 1;
        bool found_k = !use_k;
        bool found_plo = !use_p;
        bool found_phi = !use_p;

        int cum_c = 0;
        float cum_m = 0.0f;
        for (int b = 0; b < BINS; ++b) {
            const int bc = int(atomic_load_explicit(&h_cnt[b], memory_order_relaxed));
            cum_c += bc;
            if (!found_k && cum_c >= top_k) {
                k_bin = b;
                found_k = true;
            }
            if (use_p) {
                const ulong mh = ulong(atomic_load_explicit(&h_mhi[b], memory_order_relaxed));
                const ulong ml = ulong(atomic_load_explicit(&h_mlo[b], memory_order_relaxed));
                const float bm = float((mh << 12) + ml) * 0x1p-24f;
                cum_m += bm;
                if (!found_plo && cum_m >= p_target - p_slack) {
                    p_bin_lo = b;
                    found_plo = true;
                }
                if (!found_phi && cum_m >= p_target + p_slack) {
                    p_bin_hi = b;
                    found_phi = true;
                }
            }
        }

        int lo_b = 0;
        int hi_b = BINS - 1;
        if (use_k && !use_p) {
            lo_b = k_bin;
            hi_b = k_bin;
        } else if (!use_k && use_p) {
            lo_b = p_bin_lo;
            hi_b = p_bin_hi;
        } else {
            lo_b = metal::min(k_bin, p_bin_lo);
            hi_b = metal::min(k_bin, p_bin_hi);
        }

        const float step_l = 1.0f / (8.0f * inv_temp);
        float b_hi = (lo_b == 0) ? row_max : (row_max - float(lo_b) * step_l + 1e-4f * step_l);
        float b_lo = (hi_b >= BINS - 1) ? row_min : (row_max - float(hi_b + 1) * step_l - 1e-4f * step_l);
        b_hi = metal::clamp(b_hi, row_min, row_max);
        b_lo = metal::clamp(b_lo, row_min, b_hi);

        int est_cnt = 0;
        const int b0 = metal::max(0, lo_b - 1);
        const int b1 = metal::min(BINS - 1, hi_b + 1);
        for (int b = b0; b <= b1; ++b) {
            est_cnt += int(atomic_load_explicit(&h_cnt[b], memory_order_relaxed));
        }
        tg_f[4] = b_lo;
        tg_f[5] = b_hi;
        tg_i[3] = est_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_uint cand_n;
    threadgroup float cand_val[CAND_CAP];
    threadgroup int cand_id[CAND_CAP];

    // Fast path: gather bracket candidates into TG memory and bitonic-sort <= 512 entries.
    if (tid == 0u) {
        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
        tg_i[5] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float b_lo = tg_f[4];
    const float b_hi = tg_f[5];
    int above_c_t = 0;
    float2 above_m_t = float2(0.0f, 0.0f);
    const bool try_gather = (tg_i[3] <= CAND_CAP);
    if (try_gather) {
        for (int v = int(tid); v < V; v += NT) {
            const float lv = float(src[v]);
            if (lv > b_hi) {
                above_c_t += 1;
                above_m_t = df2_ff_add(above_m_t, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
            } else if (lv >= b_lo) {
                const uint slot = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);
                if (slot < uint(CAND_CAP)) {
                    cand_val[slot] = lv;
                    cand_id[slot] = v;
                }
            }
        }
        for (uint d = 16u; d > 0u; d >>= 1u) {
            int oac = simd_shuffle_down(above_c_t, d);
            float2 oam = float2(simd_shuffle_down(above_m_t.x, d), simd_shuffle_down(above_m_t.y, d));
            if (lane + d < 32u) {
                above_c_t += oac;
                above_m_t = df2_ff_add(above_m_t, oam);
            }
        }
        if (lane == 0u) {
            sg_am[sg] = above_c_t;
            sg_zf[sg] = above_m_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gathered = atomic_load_explicit(&cand_n, memory_order_relaxed);
    if (try_gather && gathered > 0u && gathered <= uint(CAND_CAP)) {
        for (int i = int(tid); i < CAND_CAP; i += NT) {
            if (uint(i) >= gathered) {
                cand_val[i] = -INFINITY;
                cand_id[i] = 0x7fffffff;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k_sz = 2; k_sz <= CAND_CAP; k_sz <<= 1) {
            for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
                const int low_mask = j_step - 1;
                const int ix = ((int(tid) & ~low_mask) << 1) | (int(tid) & low_mask);
                const int iy = ix | j_step;
                const bool desc = ((ix & k_sz) == 0);
                const float vx = cand_val[ix];
                const int idx_x = cand_id[ix];
                const float vy = cand_val[iy];
                const int idx_y = cand_id[iy];
                const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
                const bool do_swap = desc ? (!x_better) : x_better;
                if (do_swap) {
                    cand_val[ix] = vy; cand_id[ix] = idx_y;
                    cand_val[iy] = vx; cand_id[iy] = idx_x;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid == 0u) {
            int above_c = 0;
            float2 above_m = float2(0.0f, 0.0f);
            for (int g = 0; g < NSG; ++g) {
                above_c += sg_am[g];
                above_m = df2_ff_add(above_m, sg_zf[g]);
            }
            const float z_full = tg_f[2];
            const float p_target = top_p * z_full;
            const float p_eps = 5e-5f * z_full;

            float2 cum_m = above_m;
            int cut_idx = int(gathered) - 1;
            int amb = 0;
            for (int i = 0; i < int(gathered); ++i) {
                const int rank = above_c + i;
                const float m_before = cum_m.x + cum_m.y;
                if (use_p && rank > 0 && metal::abs(m_before - p_target) <= p_eps) {
                    amb = 1;
                }
                const bool keep_k = (!use_k) || (rank < top_k);
                const bool keep_p = (!use_p) || (rank == 0) || (m_before < p_target);
                if (keep_k && keep_p) {
                    cut_idx = i;
                } else {
                    if (i == 0) cut_idx = -1;
                    break;
                }
                const float e = metal::exp((cand_val[i] - row_max) * inv_temp);
                cum_m = df2_ff_add(cum_m, float2(e, 0.0f));
            }
            if (cut_idx >= 0) {
                tg_f[6] = cand_val[cut_idx];
                tg_i[4] = cand_id[cut_idx];
            } else {
                tg_f[6] = b_hi;
                tg_i[4] = V - 1;
                amb = 1;
            }
            tg_i[5] = amb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Exact parallel binary search in ordered uint32 space (handles arbitrary ties & uniform logits).
        if (tid == 0u) {
            tg_u[0] = df2_float_to_ord(row_min);
            tg_u[1] = df2_float_to_ord(row_max);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p_target = top_p * tg_f[2];
        for (int iter = 0; iter < 32; ++iter) {
            const uint lo_u = tg_u[0];
            const uint hi_u = tg_u[1];
            if (lo_u >= hi_u) break;
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1);
            const float mid_x = df2_ord_to_float(mid_u);

            int c_ge = 0;
            float2 m_ge = float2(0.0f, 0.0f);
            for (int v = int(tid); v < V; v += NT) {
                const float lv = float(src[v]);
                if (lv >= mid_x) {
                    c_ge += 1;
                    if (use_p) m_ge = df2_ff_add(m_ge, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
                }
            }
            for (uint d = 16u; d > 0u; d >>= 1u) {
                int oc = simd_shuffle_down(c_ge, d);
                float2 om = float2(simd_shuffle_down(m_ge.x, d), simd_shuffle_down(m_ge.y, d));
                if (lane + d < 32u) {
                    c_ge += oc;
                    m_ge = df2_ff_add(m_ge, om);
                }
            }
            if (lane == 0u) {
                sg_am[sg] = c_ge;
                sg_zf[sg] = m_ge;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int tc = 0;
                float2 tm = float2(0.0f, 0.0f);
                for (int g = 0; g < NSG; ++g) {
                    tc += sg_am[g];
                    tm = df2_ff_add(tm, sg_zf[g]);
                }
                const float mass_ge = tm.x + tm.y;
                const bool ok = (use_k && tc >= top_k) || (use_p && mass_ge >= p_target);
                if (ok) tg_u[0] = mid_u;
                else tg_u[1] = mid_u - 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float cut_x = df2_ord_to_float(tg_u[0]);
        int c_gt = 0;
        int c_eq = 0;
        float2 m_gt = float2(0.0f, 0.0f);
        for (int v = int(tid); v < V; v += NT) {
            const float lv = float(src[v]);
            if (lv > cut_x) {
                c_gt += 1;
                if (use_p) m_gt = df2_ff_add(m_gt, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
            } else if (lv == cut_x) {
                c_eq += 1;
            }
        }
        for (uint d = 16u; d > 0u; d >>= 1u) {
            int ogt = simd_shuffle_down(c_gt, d);
            int oeq = simd_shuffle_down(c_eq, d);
            float2 om = float2(simd_shuffle_down(m_gt.x, d), simd_shuffle_down(m_gt.y, d));
            if (lane + d < 32u) {
                c_gt += ogt;
                c_eq += oeq;
                m_gt = df2_ff_add(m_gt, om);
            }
        }
        if (lane == 0u) {
            sg_am[sg] = c_gt;
            sg_nf[sg] = c_eq;
            sg_zf[sg] = m_gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int gt = 0;
            int eq = 0;
            float2 mg = float2(0.0f, 0.0f);
            for (int g = 0; g < NSG; ++g) {
                gt += sg_am[g];
                eq += sg_nf[g];
                mg = df2_ff_add(mg, sg_zf[g]);
            }
            const float mass_gt = mg.x + mg.y;
            const int need_k = use_k ? metal::max(1, top_k - gt) : eq;
            int need_p = eq;
            int amb = 0;
            if (use_p) {
                const float m_tie = metal::exp((cut_x - row_max) * inv_temp);
                const float rem_p = p_target - mass_gt;
                if (rem_p <= 0.0f) {
                    need_p = (gt == 0) ? 1 : 0;
                } else if (m_tie > 0.0f) {
                    need_p = metal::max(1, int(metal::ceil(rem_p / m_tie)));
                }
                const float p_eps = 5e-5f * tg_f[2];
                if (need_p > 0) {
                    float mb_last = mass_gt + float(need_p - 1) * m_tie;
                    float mb_next = mass_gt + float(need_p) * m_tie;
                    if ((gt + need_p - 1 > 0 && metal::abs(mb_last - p_target) <= p_eps)
                        || metal::abs(mb_next - p_target) <= p_eps) {
                        amb = 1;
                    }
                }
            }
            tg_f[6] = cut_x;
            tg_i[6] = metal::clamp(metal::min(need_k, need_p), 1, metal::max(1, eq));
            tg_i[5] = amb;
            tg_i[7] = 0;
            tg_u[2] = uint(V - 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int need_cnt = tg_i[6];
        for (int iter = 0; iter < 22; ++iter) {
            const int ilo = tg_i[7];
            const int ihi = int(tg_u[2]);
            if (ilo >= ihi) break;
            const int imid = ilo + ((ihi - ilo) >> 1);
            int c_le = 0;
            for (int v = int(tid); v <= imid; v += NT) {
                if (float(src[v]) == cut_x) c_le += 1;
            }
            c_le = simd_sum(c_le);
            if (lane == 0u) sg_am[sg] = c_le;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int tot = 0;
                for (int g = 0; g < NSG; ++g) tot += sg_am[g];
                if (tot >= need_cnt) tg_u[2] = uint(imid);
                else tg_i[7] = imid + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) tg_i[4] = tg_i[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- Pass 4: Exact final Z_nuc + min_p boundary ambiguity check using df2_in_nucleus ----
    const float cut_val = tg_f[6];
    const int cut_tid = tg_i[4];
    float2 z_nuc_t = float2(0.0f, 0.0f);
    int mp_amb_t = 0;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        const bool in_kp = (lv > cut_val) || (lv == cut_val && v <= cut_tid);
        if (!in_kp) continue;
        const float e = metal::exp((lv - row_max) * inv_temp);
        if (min_p > 0.0f) {
            if (min_p >= 1.0f) {
                if (lv >= row_max) z_nuc_t = df2_ff_add(z_nuc_t, float2(1.0f, 0.0f));
                else if (e >= 1.0f - 1e-5f) mp_amb_t = 1;
            } else {
                if (lv < row_max && metal::abs(e - min_p) <= 1e-5f) mp_amb_t = 1;
                if (e >= min_p) z_nuc_t = df2_ff_add(z_nuc_t, float2(e, 0.0f));
            }
        } else {
            z_nuc_t = df2_ff_add(z_nuc_t, float2(e, 0.0f));
        }
    }
    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 oz = float2(simd_shuffle_down(z_nuc_t.x, d), simd_shuffle_down(z_nuc_t.y, d));
        int oa = simd_shuffle_down(mp_amb_t, d);
        if (lane + d < 32u) {
            z_nuc_t = df2_ff_add(z_nuc_t, oz);
            mp_amb_t |= oa;
        }
    }
    if (lane == 0u) {
        sg_zf[sg] = z_nuc_t;
        sg_amb[sg] = mp_amb_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float2 zn = sg_zf[0];
        int ma = sg_amb[0];
        for (int g = 1; g < NSG; ++g) {
            zn = df2_ff_add(zn, sg_zf[g]);
            ma |= sg_amb[g];
        }
        const float z_final = zn.x + zn.y;
        const int st = (tg_i[5] != 0 || ma != 0 || z_final <= 0.0f) ? 2 : 0;
        filter_stats[row * 4u + 0u] = row_max;
        filter_stats[row * 4u + 1u] = cut_val;
        filter_stats[row * 4u + 2u] = z_final;
        filter_stats[row * 4u + 3u] = float(st);
        filter_meta[row * 2u + 0u] = cut_tid;
        filter_meta[row * 2u + 1u] = tg_i[0];
    }
"""

_TREE_VERIFY_DRAW_SOURCE = r"""
    // Kernel B: One threadgroup (256 threads) per tree row u in 0..W-1.
    // Runs exact lossless multi-child without-replacement rejection sampling on GPU
    // using the 4-scalar filtered nucleus (max_l, cutoff_val, cutoff_tie_id, Z_nuc)
    // and parallel Gumbel-max residual draw ONLY when a node rejects into V \ S_u.
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    constexpr int MAX_SUP = MAX_K + MAX_C;

    const uint u = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int W = params_i[0];
    if (u >= uint(W)) return;
    const uint pos_base = uint(params_i[1]);
    const uint2 rng_key = uint2(uint(params_i[2]), uint(params_i[3]));
    const int greedy = params_i[4];
    const int is_stochastic = params_i[5];

    const float inv_temp = params_f[0];
    const float min_p = params_f[1];

    const float max_l = filter_stats[u * 4u + 0u];
    const float cut_val = filter_stats[u * 4u + 1u];
    const float z_nuc = filter_stats[u * 4u + 2u];
    const int status = int(filter_stats[u * 4u + 3u]);
    const int cut_tid = filter_meta[u * 2u + 0u];
    const int argmax_id = filter_meta[u * 2u + 1u];

    const int n_ch = metal::clamp(child_counts[u], 0, MAX_C);
    const int n_k = metal::clamp(cand_counts[u], 0, MAX_K);
    const uint row_pos = pos_base + uint(tree_depths[u]);
    const device T* src = target_logits + size_t(u) * size_t(V);

    if (status != 0) {
        if (tid == 0u) {
            selected_next[u] = -1;
            selected_child_row[u] = -1;
            for (int i = 0; i < MAX_C; ++i) {
                child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
                child_q_out[u * uint(MAX_C) + uint(i)] = 0.0f;
            }
        }
        return;
    }

    if (greedy != 0) {
        if (tid == 0u) {
            int matched_row = -1;
            for (int i = 0; i < MAX_C; ++i) {
                child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
                child_q_out[u * uint(MAX_C) + uint(i)] = 1.0f;
            }
            for (int i = 0; i < n_ch; ++i) {
                const int ctok = child_toks[u * uint(MAX_C) + uint(i)];
                if (ctok == argmax_id) {
                    matched_row = child_rows[u * uint(MAX_C) + uint(i)];
                    child_outcomes[u * uint(MAX_C) + uint(i)] = 1;
                    break;
                } else {
                    child_outcomes[u * uint(MAX_C) + uint(i)] = -1;
                }
            }
            selected_next[u] = argmax_id;
            selected_child_row[u] = matched_row;
        }
        return;
    }

    // ---- Sampled lossless multi-child without-replacement rejection ----
    threadgroup int sup_tok[MAX_SUP];
    threadgroup float p_rem[MAX_SUP];
    threadgroup int tg_st[4];  // [0]=n_sup, [1]=done, [2]=exclude_sup

    if (tid == 0u) {
        for (int i = 0; i < MAX_C; ++i) {
            child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
            child_q_out[u * uint(MAX_C) + uint(i)] = 0.0f;
        }
        if (n_ch == 0) {
            // Leaf node: draw directly from filtered target nucleus via parallel Gumbel-max.
            tg_st[0] = 0;
            tg_st[1] = 0;
            tg_st[2] = 0;
            selected_child_row[u] = -1;
        } else {
            // Build compact support S_u = cand_ids[u] U child_toks[u].
            int n_sup = 0;
            float sup_q[MAX_SUP];
            for (int s = 0; s < MAX_SUP; ++s) {
                sup_tok[s] = -1;
                sup_q[s] = 0.0f;
            }
            for (int k = 0; k < n_k; ++k) {
                const int tk = cand_ids[u * uint(MAX_K) + uint(k)];
                const float qv = q_base[u * uint(MAX_K) + uint(k)];
                if (tk < 0 || tk >= V) continue;
                int slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { slot = s; break; }
                }
                if (slot < 0 && n_sup < MAX_SUP) {
                    slot = n_sup++;
                    sup_tok[slot] = tk;
                }
                if (slot >= 0) sup_q[slot] += qv;
            }
            float qb_sum = 0.0f;
            for (int s = 0; s < n_sup; ++s) qb_sum += sup_q[s];
            if (qb_sum > 1e-12f) {
                const float inv_qb = 1.0f / qb_sum;
                for (int s = 0; s < n_sup; ++s) sup_q[s] *= inv_qb;
            }
            for (int i = 0; i < n_ch; ++i) {
                const int tk = child_toks[u * uint(MAX_C) + uint(i)];
                if (tk < 0 || tk >= V) continue;
                int slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { slot = s; break; }
                }
                if (slot < 0 && n_sup < MAX_SUP) {
                    slot = n_sup++;
                    sup_tok[slot] = tk;
                    sup_q[slot] = 0.0f;
                }
            }

            // Evaluate exact filtered target probabilities p(v) for v in S_u on the fly.
            float p_in_sum = 0.0f;
            const float inv_zn = 1.0f / metal::max(z_nuc, 1e-37f);
            for (int s = 0; s < n_sup; ++s) {
                const int tk = sup_tok[s];
                const float lv = float(src[tk]);
                float pv = 0.0f;
                if (df2_in_nucleus(lv, tk, max_l, cut_val, cut_tid, inv_temp, min_p)) {
                    pv = (min_p >= 1.0f) ? inv_zn : (metal::exp((lv - max_l) * inv_temp) * inv_zn);
                }
                p_rem[s] = pv;
                p_in_sum += pv;
            }
            float out_mass = metal::max(0.0f, 1.0f - p_in_sum);
            ulong used_stoch = 0ul;
            int matched_row = -1;
            int matched_tok = -1;

            for (int i = 0; i < n_ch; ++i) {
                const int tk = child_toks[u * uint(MAX_C) + uint(i)];
                int tok_slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { tok_slot = s; break; }
                }
                if (tok_slot < 0) continue;

                const int is_copy = child_is_copy[u * uint(MAX_C) + uint(i)];
                float q_vec[MAX_SUP];
                float q_tok = 0.0f;
                if (is_copy != 0 || is_stochastic == 0 || n_k == 0 || qb_sum <= 1e-12f) {
                    for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                    q_tok = 1.0f;
                } else {
                    float q_sum = 0.0f;
                    for (int s = 0; s < n_sup; ++s) {
                        const float qv = ((used_stoch & (1ul << ulong(s))) == 0ul) ? sup_q[s] : 0.0f;
                        q_vec[s] = qv;
                        q_sum += qv;
                    }
                    if (q_sum > 1e-12f) {
                        const float inv_q = 1.0f / q_sum;
                        for (int s = 0; s < n_sup; ++s) q_vec[s] *= inv_q;
                        q_tok = q_vec[tok_slot];
                    } else {
                        for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                        q_tok = 1.0f;
                    }
                    used_stoch |= (1ul << ulong(tok_slot));
                }

                child_q_out[u * uint(MAX_C) + uint(i)] = q_tok;
                const float p_tok = p_rem[tok_slot];
                const float alpha = (q_tok <= 0.0f)
                    ? ((p_tok > 0.0f) ? 1.0f : 0.0f)
                    : metal::min(1.0f, p_tok / q_tok);
                const float u_acc = df2_uniform01(rng_key, u, uint(i), row_pos, 0x41434350u);
                if (u_acc < alpha) {
                    matched_row = child_rows[u * uint(MAX_C) + uint(i)];
                    matched_tok = tk;
                    child_outcomes[u * uint(MAX_C) + uint(i)] = 1;
                    break;
                }
                child_outcomes[u * uint(MAX_C) + uint(i)] = -1;

                // Exact residual renormalization: p_rem <- max(p_rem - q_i, 0) / Z.
                float z_r = out_mass;
                for (int s = 0; s < n_sup; ++s) {
                    const float rv = metal::max(p_rem[s] - q_vec[s], 0.0f);
                    p_rem[s] = rv;
                    z_r += rv;
                }
                if (z_r > 1e-12f) {
                    const float inv_zr = 1.0f / z_r;
                    for (int s = 0; s < n_sup; ++s) p_rem[s] *= inv_zr;
                    out_mass *= inv_zr;
                }
            }

            tg_st[0] = n_sup;
            if (matched_row >= 0) {
                selected_next[u] = matched_tok;
                selected_child_row[u] = matched_row;
                tg_st[1] = 1;
                tg_st[2] = 0;
            } else {
                selected_child_row[u] = -1;
                float in_tot = 0.0f;
                for (int s = 0; s < n_sup; ++s) in_tot += p_rem[s];
                const float tot = in_tot + out_mass;
                if (tot <= 1e-12f) {
                    // Degenerate residual -> draw from full target nucleus.
                    tg_st[1] = 0;
                    tg_st[2] = 0;
                } else {
                    const float u_bon = df2_uniform01(rng_key, u, 0u, row_pos, 0x424F4E55u) * tot;
                    if (u_bon < in_tot || out_mass <= 0.0f) {
                        float acc_p = 0.0f;
                        int bonus = sup_tok[0];
                        for (int s = 0; s < n_sup; ++s) {
                            acc_p += p_rem[s];
                            if (acc_p >= u_bon) {
                                bonus = sup_tok[s];
                                break;
                            }
                        }
                        selected_next[u] = bonus;
                        tg_st[1] = 1;
                        tg_st[2] = 0;
                    } else {
                        // Draw outside S_u from filtered nucleus via parallel Gumbel-max!
                        tg_st[1] = 0;
                        tg_st[2] = 1;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_st[1] != 0) return;

    // ---- Parallel Gumbel-max over {v in nucleus} (or {v in nucleus \ S_u}) ----
    const int n_sup_v = tg_st[0];
    const bool excl = (tg_st[2] != 0);
    float best_key = -INFINITY;
    int best_id = -1;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        if (!df2_in_nucleus(lv, v, max_l, cut_val, cut_tid, inv_temp, min_p)) continue;
        if (excl) {
            bool in_s = false;
            for (int s = 0; s < n_sup_v; ++s) {
                if (sup_tok[s] == v) { in_s = true; break; }
            }
            if (in_s) continue;
        }
        const float log_w = (min_p >= 1.0f) ? 0.0f : ((lv - max_l) * inv_temp);
        const float g = df2_log_exponential(rng_key, uint(v), row_pos, 0x54415247u ^ (u * 2654435761u));
        const float key = log_w - g;
        if (best_id < 0 || key > best_key || (key == best_key && v < best_id)) {
            best_key = key;
            best_id = v;
        }
    }
    for (uint d = 16u; d > 0u; d >>= 1u) {
        const float ok = simd_shuffle_down(best_key, d);
        const int oi = simd_shuffle_down(best_id, d);
        if (lane + d < 32u) {
            if (oi >= 0 && (best_id < 0 || ok > best_key || (ok == best_key && oi < best_id))) {
                best_key = ok;
                best_id = oi;
            }
        }
    }
    threadgroup float sg_k[NSG];
    threadgroup int sg_i[NSG];
    if (lane == 0u) {
        sg_k[sg] = best_key;
        sg_i[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bk = sg_k[0];
        int bi = sg_i[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_i[g] >= 0 && (bi < 0 || sg_k[g] > bk || (sg_k[g] == bk && sg_i[g] < bi))) {
                bk = sg_k[g];
                bi = sg_i[g];
            }
        }
        if (bi < 0) {
            // All nucleus tokens were in S_u (out_mass was tiny FP32 rounding residue): draw from p_rem.
            float in_tot = 0.0f;
            for (int s = 0; s < n_sup_v; ++s) in_tot += p_rem[s];
            if (in_tot > 1e-12f && n_sup_v > 0) {
                float u_fb = df2_uniform01(rng_key, u, 1u, row_pos, 0x424F4E55u) * in_tot;
                float acc = 0.0f;
                bi = sup_tok[0];
                for (int s = 0; s < n_sup_v; ++s) {
                    acc += p_rem[s];
                    if (acc >= u_fb) { bi = sup_tok[s]; break; }
                }
            } else {
                bi = argmax_id;
            }
        }
        selected_next[u] = bi;
    }
"""

_ACCEPT_WALK_SOURCE = r"""
    // Kernel C: 1-thread walk from root 0 using selected_next / selected_child_row -> compact packet [2 + 2*MAX_W].
    //   packet[0] = accepted_count
    //   packet[1] = status (0 = ok, 1 = non-finite logit anywhere, 2 = FP32 boundary ambiguity on visited row)
    //   packet[2 .. 2 + MAX_W) = path_rows (-1 unused)
    //   packet[2 + MAX_W .. 2 + 2*MAX_W) = emitted_tokens (-1 unused)
    if (thread_position_in_grid.x != 0u) return;

    const int W = params_i[0];
    int status = 0;
    for (int r = 0; r < W; ++r) {
        if (int(filter_stats[r * 4 + 3]) == 1) {
            status = 1;
            break;
        }
    }

    int path_rows[MAX_W];
    int emitted[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        path_rows[i] = -1;
        emitted[i] = -1;
    }

    int cur = 0;
    int steps = 0;
    path_rows[0] = 0;
    if (status == 0) {
        while (steps < W) {
            const int row_st = int(filter_stats[cur * 4 + 3]);
            if (row_st != 0) {
                status = row_st;
                break;
            }
            emitted[steps] = selected_next[cur];
            const int nxt = selected_child_row[cur];
            if (nxt < 0 || nxt >= W) break;
            steps += 1;
            cur = nxt;
            path_rows[steps] = cur;
        }
    }

    packet[0] = steps;
    packet[1] = status;
    for (int i = 0; i < MAX_W; ++i) {
        packet[2 + i] = path_rows[i];
        packet[2 + MAX_W + i] = emitted[i];
    }
"""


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
_BATCH_EXIT_SOURCE = r"""
    const int b = int(thread_position_in_grid.x);
    int row = roots[b];
    int coin = row;
    const int stride = weights_shape[1];
    float p[64], q[64];
    for (int depth = 0; depth < 32; ++depth) {
        const int first = nodes[3 * row];
        const int count = nodes[3 * row + 1];
        const int n = nodes[3 * row + 2];
        if (count == 0) break;
        float outside = 1.0f;
        for (int j = 0; j < n; ++j) {
            p[j] = weights[row * stride + j] / totals[row];
            q[j] = proposals[row * stride + j];
            outside -= p[j];
        }
        outside = metal::max(0.0f, outside);
        int next = -1;
        for (int i = first; i < first + count; ++i) {
            const int slot = edges[3 * i + 1];
            const bool sampled = edges[3 * i + 2] != 0;
            float sum = 0.0f;
            if (sampled) {
                for (int j = 0; j < n; ++j) sum += q[j];
            }
            const bool point = sum <= 1e-15f;
            const float qt = point ? 1.0f : q[slot] / sum;
            if (coins[coin++] * qt < p[slot]) {
                next = edges[3 * i];
                break;
            }
            float z = outside;
            for (int j = 0; j < n; ++j) {
                const float qj = point ? float(j == slot) : q[j] / sum;
                p[j] = metal::max(0.0f, p[j] - qj);
                z += p[j];
            }
            if (sampled) q[slot] = 0.0f;
            if (z > 1e-15f) {
                for (int j = 0; j < n; ++j) p[j] /= z;
                outside /= z;
            }
        }
        if (next < 0) break;
        row = next;
    }
    exits[b] = row;
"""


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

_TREE_ROW_STATS_SOURCE = r"""
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const float inv_temp = params_f[0];
    const uint pos_base = uint(params_i[0]);
    const uint2 rng_key = uint2(uint(params_i[1]), uint(params_i[2]));
    const int greedy = params_i[3];
    const int row_depth = tree_depths[row];
    const uint row_pos = pos_base + uint(row_depth);

    const int n_sup = support_lens[row];
    threadgroup int sup_toks[MAX_SUP];
    if (tid < uint(MAX_SUP)) {
        sup_toks[tid] = (int(tid) < n_sup) ? support_ids[row * MAX_SUP + int(tid)] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device T* src = target_logits + size_t(row) * size_t(V);

    float2 acc = float2(-INFINITY, 0.0f);
    float best_v = -INFINITY;
    int best_id = 0;
    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y > best_v || (y == best_v && j < best_id)) {
            best_v = y;
            best_id = j;
        }
        if (y == -INFINITY) continue;
        if (!(y <= acc.x)) {
            acc = float2(y, (acc.x == -INFINITY ? 0.0f : acc.y * metal::exp(acc.x - y)) + 1.0f);
        } else {
            acc.y += metal::exp(y - acc.x);
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 o = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        float ov = simd_shuffle_down(best_v, d);
        int oi = simd_shuffle_down(best_id, d);
        if (lane + d < 32u) {
            acc = df2_lse_merge(acc, o);
            if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
        }
    }
    threadgroup float2 sg_lse[NSG];
    threadgroup float sg_bv[NSG];
    threadgroup int sg_bi[NSG];
    if (lane == 0u) {
        sg_lse[sg] = acc;
        sg_bv[sg] = best_v;
        sg_bi[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float row_max_s;
    threadgroup float row_logsum_s;
    threadgroup int row_argmax_s;
    if (tid == 0u) {
        float2 tot = sg_lse[0];
        float bv = sg_bv[0];
        int bi = sg_bi[0];
        for (int g = 1; g < NSG; ++g) {
            tot = df2_lse_merge(tot, sg_lse[g]);
            if (sg_bv[g] > bv || (sg_bv[g] == bv && sg_bi[g] < bi)) { bv = sg_bv[g]; bi = sg_bi[g]; }
        }
        row_max_s = tot.x;
        row_logsum_s = metal::log(tot.y);
        row_argmax_s = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (greedy != 0) {
        if (tid == 0u) {
            row_stats[row * 4u + 0u] = row_max_s;
            row_stats[row * 4u + 1u] = row_logsum_s;
            row_stats[row * 4u + 2u] = 0.0f;
            row_stats[row * 4u + 3u] = (metal::isfinite(row_max_s) && metal::isfinite(row_logsum_s)) ? 0.0f : 1.0f;
            row_winners[row * 2u + 0u] = row_argmax_s;
            row_winners[row * 2u + 1u] = row_argmax_s;
        }
        return;
    }

    const float rmax = row_max_s;
    const float rls = row_logsum_s;
    float best_all = -INFINITY;
    int win_all = -1;
    float best_out = -INFINITY;
    int win_out = -1;

    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y == -INFINITY) continue;
        float g = df2_log_exponential(rng_key, uint(j), row_pos, 0x54415247u);
        float key = (y - rmax) - g;
        if (key > best_all || (key == best_all && (win_all < 0 || j < win_all))) {
            best_all = key;
            win_all = j;
        }
        bool in_sup = false;
        for (int s = 0; s < n_sup; ++s) {
            if (sup_toks[s] == j) { in_sup = true; break; }
        }
        if (!in_sup) {
            if (key > best_out || (key == best_out && (win_out < 0 || j < win_out))) {
                best_out = key;
                win_out = j;
            }
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float oa = simd_shuffle_down(best_all, d); int oia = simd_shuffle_down(win_all, d);
        float oo = simd_shuffle_down(best_out, d); int oio = simd_shuffle_down(win_out, d);
        if (lane + d < 32u) {
            if (oia >= 0 && (win_all < 0 || oa > best_all || (oa == best_all && oia < win_all))) {
                best_all = oa; win_all = oia;
            }
            if (oio >= 0 && (win_out < 0 || oo > best_out || (oo == best_out && oio < win_out))) {
                best_out = oo; win_out = oio;
            }
        }
    }
    threadgroup float sg_ka[NSG], sg_ko[NSG];
    threadgroup int sg_ia[NSG], sg_io[NSG];
    if (lane == 0u) {
        sg_ka[sg] = best_all; sg_ia[sg] = win_all;
        sg_ko[sg] = best_out; sg_io[sg] = win_out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(MAX_SUP)) {
        if (int(tid) < n_sup && sup_toks[tid] >= 0 && sup_toks[tid] < V) {
            float y = float(src[sup_toks[tid]]) * inv_temp;
            support_p[row * MAX_SUP + int(tid)] = metal::exp((y - rmax) - rls);
        } else {
            support_p[row * MAX_SUP + int(tid)] = 0.0f;
        }
    }

    if (tid == 0u) {
        float ba = sg_ka[0], bo = sg_ko[0];
        int ia = sg_ia[0], io = sg_io[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_ia[g] >= 0 && (ia < 0 || sg_ka[g] > ba || (sg_ka[g] == ba && sg_ia[g] < ia))) {
                ba = sg_ka[g]; ia = sg_ia[g];
            }
            if (sg_io[g] >= 0 && (io < 0 || sg_ko[g] > bo || (sg_ko[g] == bo && sg_io[g] < io))) {
                bo = sg_ko[g]; io = sg_io[g];
            }
        }
        row_stats[row * 4u + 0u] = rmax;
        row_stats[row * 4u + 1u] = rls;
        row_stats[row * 4u + 2u] = 0.0f;
        row_stats[row * 4u + 3u] = (metal::isfinite(rmax) && metal::isfinite(rls)) ? 0.0f : 1.0f;
        row_winners[row * 2u + 0u] = ia;
        row_winners[row * 2u + 1u] = io;
    }
"""

_TREE_WALK_VERIFY_SOURCE = r"""
    if (thread_position_in_grid.x != 0u) return;

    const int W = params_i[0];
    const uint pos_base = uint(params_i[1]);
    const uint2 rng_key = uint2(uint(params_i[2]), uint(params_i[3]));
    const int greedy = params_i[4];

    int bad = 0;
    for (int r = 0; r < W; ++r) {
        if (row_stats[r * 4 + 3] != 0.0f) bad = 1;
    }

    int path_rows[MAX_W];
    int emitted[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        path_rows[i] = -1;
        emitted[i] = -1;
    }

    int cur = 0;
    int depth_steps = 0;
    path_rows[0] = 0;

    while (depth_steps < W) {
        if (greedy != 0) {
            int want = row_winners[cur * 2 + 0];
            emitted[depth_steps] = want;
            int matched = -1;
            for (int c = cur + 1; c < W; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == want) {
                    matched = c;
                    break;
                }
            }
            if (matched < 0) break;
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
            continue;
        }

        int n_sup = support_lens[cur];
        if (n_sup <= 0) {
            emitted[depth_steps] = row_winners[cur * 2 + 0];
            break;
        }
        float p_rem[MAX_SUP];
        float q_base[MAX_SUP];
        float p_in_sum = 0.0f;
        for (int s = 0; s < n_sup; ++s) {
            p_rem[s] = support_p[cur * MAX_SUP + s];
            q_base[s] = support_q[cur * MAX_SUP + s];
            p_in_sum += p_rem[s];
        }
        float out_mass = metal::max(0.0f, 1.0f - p_in_sum);
        uint used_stoch = 0u;
        int matched = -1;
        int sib_rank = 0;

        for (int c = cur + 1; c < W; ++c) {
            if (tree_parents[c] != cur) continue;
            const int tok = tree_tokens[c];
            int tok_slot = -1;
            for (int s = 0; s < n_sup; ++s) {
                if (support_ids[cur * MAX_SUP + s] == tok) { tok_slot = s; break; }
            }
            if (tok_slot < 0) continue;

            const int is_copy = tree_is_copy[c];
            float q_vec[MAX_SUP];
            float q_tok = 0.0f;
            if (is_copy != 0) {
                for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                q_tok = 1.0f;
            } else {
                float q_sum = 0.0f;
                for (int s = 0; s < n_sup; ++s) {
                    float qv = ((used_stoch & (1u << uint(s))) == 0u) ? q_base[s] : 0.0f;
                    q_vec[s] = qv;
                    q_sum += qv;
                }
                if (q_sum > 1e-12f) {
                    float inv_q = 1.0f / q_sum;
                    for (int s = 0; s < n_sup; ++s) q_vec[s] *= inv_q;
                    q_tok = q_vec[tok_slot];
                } else {
                    for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                    q_tok = 1.0f;
                }
                used_stoch |= (1u << uint(tok_slot));
            }

            const float p_tok = p_rem[tok_slot];
            float alpha = (q_tok <= 0.0f) ? ((p_tok > 0.0f) ? 1.0f : 0.0f) : metal::min(1.0f, p_tok / q_tok);
            float u = df2_uniform01(rng_key, uint(cur), uint(sib_rank), pos_base + uint(depth_steps), 0x41434350u);
            sib_rank += 1;

            if (u < alpha) {
                matched = c;
                break;
            }

            float z = out_mass;
            for (int s = 0; s < n_sup; ++s) {
                float r = metal::max(p_rem[s] - q_vec[s], 0.0f);
                p_rem[s] = r;
                z += r;
            }
            if (z > 1e-12f) {
                float inv_z = 1.0f / z;
                for (int s = 0; s < n_sup; ++s) p_rem[s] *= inv_z;
                out_mass *= inv_z;
            }
        }

        if (matched >= 0) {
            emitted[depth_steps] = tree_tokens[matched];
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
        } else {
            float in_tot = 0.0f;
            for (int s = 0; s < n_sup; ++s) in_tot += p_rem[s];
            float tot = in_tot + out_mass;
            float u_bon = df2_uniform01(rng_key, uint(cur), 0u, pos_base + uint(depth_steps), 0x424F4E55u) * tot;
            int bonus = row_winners[cur * 2 + 1];
            if (u_bon < in_tot || bonus < 0) {
                float acc_p = 0.0f;
                bonus = support_ids[cur * MAX_SUP + 0];
                for (int s = 0; s < n_sup; ++s) {
                    acc_p += p_rem[s];
                    if (acc_p >= u_bon) {
                        bonus = support_ids[cur * MAX_SUP + s];
                        break;
                    }
                }
            }
            emitted[depth_steps] = bonus;
            break;
        }
    }

    packet[0] = depth_steps;
    packet[1] = bad;
    for (int i = 0; i < MAX_W; ++i) {
        packet[2 + i] = path_rows[i];
        packet[2 + MAX_W + i] = emitted[i];
    }
"""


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
