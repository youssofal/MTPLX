# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-launch vectorized Metal batched GDN state rollback/commit kernel.

Commits a ragged speculative verify window across ``B`` concurrent slots in
one Metal dispatch, updating both the recurrent state ``ssm_out [B, Hv, Dv, Dk]``
and the depthwise conv tail ``conv_out [B, n_keep, conv_dim]`` according to
per-slot ``keep_counts[B]`` in ``[0, S]``:

* Slots with ``keep_b == S`` (all drafts accepted) skip the GDN recurrence
  completely in-kernel and retain ``(conv_post[b], ssm_post[b])``.
* Slots with ``keep_b < S`` replay ONLY steps ``0 .. keep_b - 1`` from
  ``(conv_pre[b], ssm_pre[b])`` in fp32 accumulation, eliminating the Python
  per-slot loop and ``mx.concatenate`` overhead.
* Supports BF16, FP16, and FP32 activations/states independently (e.g., BF16
  or FP16 inputs with BF16, FP16, or FP32 recurrent state).
* Threadgroup size is fixed at ``(32, 4, 1) = 128`` threads (``<= 512``,
  safe across M1–M5 GPUs), with zero threadgroup memory and 64-bit ``size_t``
  indexing throughout.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_SUPPORTED_INPUT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_SUPPORTED_STATE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_TG_X = 32
_TG_Y = 4
_TG_THREADS = _TG_X * _TG_Y  # 128 <= 512 (M1-M5 safe)
_MAX_METAL_GRID_TGS = 65_535
_MAX_N_PER_T = 16  # supports Dk up to 512
COMMIT_KERNEL = "mtplx_gdn_batched_commit_select"

_GDN_BATCHED_COMMIT_SOURCE = _METAL["_GDN_BATCHED_COMMIT_SOURCE"]


def _compute_gdn_gates(
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute ``(g, beta)`` with the exact dtypes/rounding of production ``gated_delta_update``."""

    try:
        from mlx_lm.models.gated_delta import compute_g

        g = compute_g(A_log, a, dt_bias)
    except Exception:
        g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    beta = mx.sigmoid(b)
    return g, beta


@lru_cache(maxsize=None)
def _commit_kernel():
    return mx.fast.metal_kernel(
        name=COMMIT_KERNEL,
        input_names=[
            "k",
            "v",
            "g",
            "beta",
            "qkv",
            "conv_pre",
            "conv_post",
            "ssm_pre",
            "ssm_post",
            "keep_counts",
            "meta",
        ],
        output_names=["conv_out", "ssm_out"],
        source=_GDN_BATCHED_COMMIT_SOURCE,
    )


def gdn_batched_commit_dispatch_geometry(
    *,
    batch_size: int,
    verified_tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_dim: int,
    n_keep: int,
) -> dict[str, Any]:
    """Pure-CPU dispatch geometry & Metal limit proof for ``gdn_batched_commit``."""

    B = int(batch_size)
    S = int(verified_tokens)
    Hk = int(num_k_heads)
    Hv = int(num_v_heads)
    Dk = int(head_k_dim)
    Dv = int(head_v_dim)
    n_per_t = (Dk + _TG_X - 1) // _TG_X if Dk > 0 else 0
    dv_padded = ((Dv + _TG_Y - 1) // _TG_Y) * _TG_Y if Dv > 0 else 0
    grid = (_TG_X, dv_padded, B * (Hv + 1))
    tg = (_TG_X, _TG_Y, 1)
    tgs = (grid[0] // tg[0], grid[1] // tg[1], grid[2] // tg[2])
    max_tg_dim = max(tgs) if tgs else 0
    valid = (
        B >= 1
        and S >= 1
        and Hk >= 1
        and Hv >= Hk
        and Hv % Hk == 0
        and 1 <= Dk <= _TG_X * _MAX_N_PER_T
        and Dv >= 1
        and int(conv_dim) >= 0
        and int(n_keep) >= 0
        and max_tg_dim <= _MAX_METAL_GRID_TGS
        and _TG_THREADS <= 512
    )
    return {
        "batch_size": B,
        "verified_tokens": S,
        "num_k_heads": Hk,
        "num_v_heads": Hv,
        "head_k_dim": Dk,
        "head_v_dim": Dv,
        "n_per_t": n_per_t,
        "grid": grid,
        "threadgroup": tg,
        "threadgroups": tgs,
        "threads_per_tg": _TG_THREADS,
        "max_tg_dim": max_tg_dim,
        "within_metal_grid_limit": max_tg_dim <= _MAX_METAL_GRID_TGS,
        "m1_to_m5_safe": _TG_THREADS <= 512 and max_tg_dim <= _MAX_METAL_GRID_TGS,
        "supported": valid,
    }


def gdn_batched_commit_supported(
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    qkv: mx.array,
    *,
    ssm_dtype: Any = None,
    n_keep: int = 3,
) -> bool:
    """Return True when inputs satisfy the Metal batched GDN commit kernel contract."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if k.ndim != 4 or v.ndim != 4 or a.ndim != 3 or b.ndim != 3 or qkv.ndim != 3:
        return False
    if k.dtype not in _SUPPORTED_INPUT_DTYPES:
        return False
    if not (v.dtype == k.dtype and a.dtype == k.dtype and b.dtype == k.dtype and qkv.dtype == k.dtype):
        return False
    st_dt = k.dtype if ssm_dtype is None else ssm_dtype
    if st_dt not in _SUPPORTED_STATE_DTYPES:
        return False
    B, S, Hk, Dk = (int(x) for x in k.shape)
    Bv, Sv, Hv, Dv = (int(x) for x in v.shape)
    if B != Bv or S != Sv:
        return False
    if tuple(int(x) for x in a.shape) != (B, S, Hv):
        return False
    if tuple(int(x) for x in b.shape) != (B, S, Hv):
        return False
    if int(qkv.shape[0]) != B or int(qkv.shape[1]) != S:
        return False
    geo = gdn_batched_commit_dispatch_geometry(
        batch_size=B,
        verified_tokens=S,
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=Dk,
        head_v_dim=Dv,
        conv_dim=int(qkv.shape[2]),
        n_keep=int(n_keep),
    )
    return bool(geo["supported"])


def gdn_batched_commit_reference(
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    qkv: mx.array,
    conv_pre: mx.array | None,
    ssm_pre: mx.array | None,
    keep_counts: Sequence[int] | mx.array,
    *,
    conv_post: mx.array | None = None,
    ssm_post: mx.array | None = None,
    n_keep: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Exact per-slot eager reference for ``gdn_batched_commit``."""

    B, S, Hk, Dk = (int(x) for x in k.shape)
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    conv_dim = int(qkv.shape[2])
    if n_keep is None:
        if conv_pre is not None:
            n_keep = int(conv_pre.shape[1])
        elif conv_post is not None:
            n_keep = int(conv_post.shape[1])
        else:
            n_keep = 3
    n_keep = int(n_keep)

    if isinstance(keep_counts, mx.array):
        mx.eval(keep_counts)
        keeps = [max(0, min(S, int(x))) for x in keep_counts.tolist()]
    else:
        keeps = [max(0, min(S, int(x))) for x in keep_counts]

    state_dtype = (
        ssm_post.dtype
        if ssm_post is not None
        else (ssm_pre.dtype if ssm_pre is not None else mx.float32)
    )
    g_all, beta_all = _compute_gdn_gates(a, b, A_log, dt_bias)
    repeat_factor = Hv // Hk

    conv_parts: list[mx.array] = []
    ssm_parts: list[mx.array] = []
    for slot_b, keep_b in enumerate(keeps):
        if keep_b >= S and conv_post is not None and ssm_post is not None:
            conv_parts.append(conv_post[slot_b : slot_b + 1])
            ssm_parts.append(ssm_post[slot_b : slot_b + 1])
            continue

        c_pre_b = (
            conv_pre[slot_b : slot_b + 1]
            if conv_pre is not None
            else mx.zeros((1, n_keep, conv_dim), dtype=qkv.dtype)
        )
        if keep_b == 0:
            conv_parts.append(c_pre_b)
        else:
            c_in = mx.concatenate([c_pre_b, qkv[slot_b : slot_b + 1, :keep_b]], axis=1)
            conv_parts.append(mx.contiguous(c_in[:, -n_keep:, :]))

        st_b = (
            ssm_pre[slot_b : slot_b + 1].astype(mx.float32)
            if ssm_pre is not None
            else mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)
        )
        for t in range(keep_b):
            k_t = k[slot_b : slot_b + 1, t].astype(mx.float32)
            if repeat_factor > 1:
                k_t = mx.repeat(k_t, repeat_factor, axis=1)
            v_t = v[slot_b : slot_b + 1, t].astype(mx.float32)
            g_t = g_all[slot_b : slot_b + 1, t].astype(mx.float32)
            beta_t = beta_all[slot_b : slot_b + 1, t].astype(mx.float32)
            st_b = st_b * g_t[..., None, None]
            kv_mem = (st_b * k_t[..., None, :]).sum(axis=-1)
            delta = (v_t - kv_mem) * beta_t[..., None]
            st_b = st_b + k_t[..., None, :] * delta[..., None]
        ssm_parts.append(st_b.astype(state_dtype))

    return mx.concatenate(conv_parts, axis=0), mx.concatenate(ssm_parts, axis=0)


def gdn_batched_commit(
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    qkv: mx.array,
    conv_pre: mx.array | None,
    ssm_pre: mx.array | None,
    keep_counts: Sequence[int] | mx.array,
    *,
    conv_post: mx.array | None = None,
    ssm_post: mx.array | None = None,
    n_keep: int | None = None,
    force_kernel: bool = False,
) -> tuple[mx.array, mx.array]:
    """Commit/rollback ``(conv_state, ssm_state)`` across ``B`` slots in one Metal launch.

    Falls back to :func:`gdn_batched_commit_reference` when Metal is unavailable
    or inputs lie outside the kernel contract.
    """

    B, S, Hk, Dk = (int(x) for x in k.shape)
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    conv_dim = int(qkv.shape[2])
    if n_keep is None:
        if conv_pre is not None:
            n_keep = int(conv_pre.shape[1])
        elif conv_post is not None:
            n_keep = int(conv_post.shape[1])
        else:
            n_keep = 3
    n_keep = int(n_keep)

    if (
        not force_kernel
        and not isinstance(keep_counts, mx.array)
        and conv_post is not None
        and ssm_post is not None
        and all(int(c) >= S for c in keep_counts)
    ):
        return conv_post, ssm_post

    state_dtype = (
        ssm_post.dtype
        if ssm_post is not None
        else (ssm_pre.dtype if ssm_pre is not None else mx.float32)
    )
    if not gdn_batched_commit_supported(
        k, v, a, b, qkv, ssm_dtype=state_dtype, n_keep=n_keep
    ):
        return gdn_batched_commit_reference(
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            qkv,
            conv_pre,
            ssm_pre,
            keep_counts,
            conv_post=conv_post,
            ssm_post=ssm_post,
            n_keep=n_keep,
        )

    keep_mx = (
        keep_counts.astype(mx.int32)
        if isinstance(keep_counts, mx.array)
        else mx.array([int(c) for c in keep_counts], dtype=mx.int32)
    )
    if int(keep_mx.shape[0]) != B:
        raise ValueError(f"keep_counts length {keep_mx.shape} != batch size {B}")

    flags = 0
    if ssm_pre is not None:
        flags |= 1
        ssm_pre_in = ssm_pre.astype(state_dtype)
    else:
        ssm_pre_in = mx.zeros((1,), dtype=state_dtype)

    if ssm_post is not None:
        flags |= 2
        ssm_post_in = ssm_post.astype(state_dtype)
    else:
        ssm_post_in = mx.zeros((1,), dtype=state_dtype)

    if conv_pre is not None:
        flags |= 4
        conv_pre_in = conv_pre.astype(qkv.dtype)
    else:
        conv_pre_in = mx.zeros((1,), dtype=qkv.dtype)

    if conv_post is not None:
        flags |= 8
        conv_post_in = conv_post.astype(qkv.dtype)
    else:
        conv_post_in = mx.zeros((1,), dtype=qkv.dtype)

    g_in, beta_in = _compute_gdn_gates(a, b, A_log, dt_bias)
    g_in = g_in.astype(mx.float32)
    meta = mx.array(
        [B, S, Hk, Hv, Dk, Dv, conv_dim, n_keep, flags], dtype=mx.uint32
    )
    n_per_t = (Dk + _TG_X - 1) // _TG_X
    dv_padded = ((Dv + _TG_Y - 1) // _TG_Y) * _TG_Y

    conv_out, ssm_out = _commit_kernel()(
        inputs=[
            k,
            v,
            g_in,
            beta_in,
            qkv,
            conv_pre_in,
            conv_post_in,
            ssm_pre_in,
            ssm_post_in,
            keep_mx,
            meta,
        ],
        template=[
            ("InT", k.dtype),
            ("StT", state_dtype),
            ("N_PER_T", n_per_t),
        ],
        grid=(_TG_X, dv_padded, B * (Hv + 1)),
        threadgroup=(_TG_X, _TG_Y, 1),
        output_shapes=[(B, n_keep, conv_dim), (B, Hv, Dv, Dk)],
        output_dtypes=[qkv.dtype, state_dtype],
    )
    return conv_out, ssm_out


__all__ = [
    "gdn_batched_commit",
    "gdn_batched_commit_dispatch_geometry",
    "gdn_batched_commit_reference",
    "gdn_batched_commit_supported",
]
