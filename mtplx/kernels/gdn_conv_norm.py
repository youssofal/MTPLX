"""Fused GDN decode conv + silu + q/k l2norm — the between-GEMVs kernel.

D1 slice of the 2-dispatch ladder, shaped by the 2026-08-27 kernel-shape
law: library GEMVs stay library calls; this kernel only replaces the eager
chain BETWEEN them (conv-state concat -> depthwise conv1d(k=4) -> silu ->
split -> per-head l2norm on q/k -> q scale), which is ~5-7 dependent
elementwise/copy dispatches per GDN layer at qL=1.

Channel layout: conv_dim = q (key_dim) | k (key_dim) | v (num_v_heads * 128),
supporting both Flash-Next (conv_dim=10240, key_dim=2048, Hv=48) and
Qwen4-35B-A3B (conv_dim=8192, key_dim=2048, Hv=32), in BF16 and FP16.
Math contract (mirrors GatedDeltaNet.__call__ exactly):
  conv_out[c] = silu(sum_t w[c, t] * window[t, c]),  window = [state(3), new]
  q_head = inv_scale * x * rsqrt(sum(x^2) + 1e-6)   (fp32, cast back)
  k_head =             x * rsqrt(sum(x^2) + 1e-6)
  v      = conv_out (silu only)
  state' = window[1:4]
One threadgroup owns 256 consecutive channels (2 heads of 128, 8 simdgroups)
so the per-head reductions never leave threadgroup scope and the threadgroup
size stays <= 256 (safe on M1/M2/M3/M4/M5 Metal GPUs).
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

_DEFAULT_CONV_DIM = 10240
_DEFAULT_KEY_DIM = 2048
_HEAD_DIM = 128
_DEFAULT_TG = 256

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC_TEMPLATE = """
    constexpr int C = {conv_dim};             // conv channels
    constexpr int QK = {key_dim};             // q width == k width
    constexpr int HD = {head_dim};            // head dim
    constexpr int TG = {tg};                  // threads per threadgroup (multiple of 128)
    constexpr float INV_SCALE = 0.08838834764831845f;   // 128^-0.5

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    // depthwise conv over [state0, state1, state2, new] + silu
    const float acc =
        (float)cw[c * 4 + 0] * (float)state[0 * C + c] +
        (float)cw[c * 4 + 1] * (float)state[1 * C + c] +
        (float)cw[c * 4 + 2] * (float)state[2 * C + c] +
        (float)cw[c * 4 + 3] * (float)xnew[c];
    const float sv = acc / (1.0f + metal::exp(-acc));

    // rolled conv state
    state_out[0 * C + c] = state[1 * C + c];
    state_out[1 * C + c] = state[2 * C + c];
    state_out[2 * C + c] = xnew[c];

    if (c >= (uint)(2 * QK)) {{
        v_out[c - 2 * QK] = (T)sv;
        return;
    }}

    // q/k: per-head l2norm. This TG holds TG/128 aligned heads of 128 channels;
    // 4 consecutive simdgroups own one head.
    tg_vals[tid] = sv;
    float part = simd_sum(sv * sv);
    if (lane == 0) tg_partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint head_sg0 = (sg / 4) * 4;
    const float ssum = tg_partial[head_sg0] + tg_partial[head_sg0 + 1]
                     + tg_partial[head_sg0 + 2] + tg_partial[head_sg0 + 3];
    const float inv = metal::rsqrt(ssum + 1e-6f);
    const float normed = tg_vals[tid] * inv;
    if (c < (uint)QK) {{
        q_out[c] = (T)(normed * INV_SCALE);
    }} else {{
        k_out[c - QK] = (T)normed;
    }}
"""


# Verify-width variant (2026-08-27): the same conv+silu+l2norm chain for a
# block of S sequential rows (speculative verify windows, S<=6). The conv
# window slides inside the block — token s reads stream[s..s+3] where
# stream = [state0, state1, state2, x0, ..., x_{S-1}] — so one dispatch
# replaces the eager concat/conv1d/silu/split/l2norm chain that verify rows
# otherwise run per GDN layer per round. The recurrence itself stays in the
# library gated_delta_update kernel (already a single dispatch at S>1).
# Barrier uniformity: 2*QK is a multiple of TG (256), so every q/k threadgroup
# keeps all TG threads in the barrier path and every v threadgroup takes the
# barrier-free path on every iteration.
_SRC_ROWS_TEMPLATE = """
    constexpr int C = {conv_dim};             // conv channels
    constexpr int QK = {key_dim};             // q width == k width
    constexpr int TG = {tg};                  // threads per threadgroup (multiple of 128)
    constexpr float INV_SCALE = 0.08838834764831845f;   // 128^-0.5

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    const float w0 = (float)cw[c * 4 + 0];
    const float w1 = (float)cw[c * 4 + 1];
    const float w2 = (float)cw[c * 4 + 2];
    const float w3 = (float)cw[c * 4 + 3];

    // stream(t): t<3 -> conv state row t, else xnew row t-3
    #define STREAM(t) ((t) < 3 ? (float)state[(t) * C + c] : (float)xnew[((t) - 3) * C + c])

    const bool is_v = (c >= (uint)(2 * QK));

    for (int s = 0; s < S; ++s) {{
        const float acc = w0 * STREAM(s) + w1 * STREAM(s + 1)
                        + w2 * STREAM(s + 2) + w3 * STREAM(s + 3);
        const float sv = acc / (1.0f + metal::exp(-acc));
        if (is_v) {{
            v_out[s * (C - 2 * QK) + (c - 2 * QK)] = (T)sv;
            continue;
        }}
        tg_vals[tid] = sv;
        float part = simd_sum(sv * sv);
        if (lane == 0) tg_partial[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint head_sg0 = (sg / 4) * 4;
        const float ssum = tg_partial[head_sg0] + tg_partial[head_sg0 + 1]
                         + tg_partial[head_sg0 + 2] + tg_partial[head_sg0 + 3];
        const float inv = metal::rsqrt(ssum + 1e-6f);
        const float normed = tg_vals[tid] * inv;
        if (c < (uint)QK) {{
            q_out[s * QK + c] = (T)(normed * INV_SCALE);
        }} else {{
            k_out[s * QK + (c - QK)] = (T)normed;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // rolled conv state: last 3 rows of the stream
    state_out[0 * C + c] = (T)STREAM(S + 0);
    state_out[1 * C + c] = (T)STREAM(S + 1);
    state_out[2 * C + c] = (T)STREAM(S + 2);
    #undef STREAM
"""


def _resolve_geometry(
    conv_dim: int,
    key_dim: int | None = None,
    num_v_heads: int | None = None,
    tg: int = _DEFAULT_TG,
) -> tuple[int, int, int]:
    if key_dim is None:
        if num_v_heads is not None:
            key_dim = (conv_dim - num_v_heads * _HEAD_DIM) // 2
        else:
            key_dim = _DEFAULT_KEY_DIM
    v_dim = conv_dim - 2 * key_dim
    if tg <= 0 or tg % _HEAD_DIM != 0 or tg > 1024:
        msg = f"gdn_conv_norm requires tg in multiples of 128 up to 1024, got {tg}"
        raise ValueError(msg)
    if key_dim <= 0 or key_dim % _HEAD_DIM != 0 or (2 * key_dim) % tg != 0:
        msg = (
            f"gdn_conv_norm requires key_dim={key_dim} with 2*key_dim "
            f"divisible by tg={tg}"
        )
        raise ValueError(msg)
    if v_dim <= 0 or v_dim % _HEAD_DIM != 0:
        msg = f"gdn_conv_norm requires positive v_dim multiple of 128, got {v_dim}"
        raise ValueError(msg)
    if num_v_heads is not None and v_dim != num_v_heads * _HEAD_DIM:
        msg = (
            f"gdn_conv_norm conv_dim={conv_dim}, key_dim={key_dim} implies "
            f"v_dim={v_dim} != num_v_heads*128 ({num_v_heads * _HEAD_DIM})"
        )
        raise ValueError(msg)
    return conv_dim, key_dim, v_dim


def _build_src(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
    tg: int = _DEFAULT_TG,
) -> str:
    _resolve_geometry(conv_dim, key_dim, tg=tg)
    return _SRC_TEMPLATE.format(
        conv_dim=conv_dim,
        key_dim=key_dim,
        head_dim=_HEAD_DIM,
        tg=tg,
    )


def _build_src_rows(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
    tg: int = _DEFAULT_TG,
) -> str:
    _resolve_geometry(conv_dim, key_dim, tg=tg)
    return _SRC_ROWS_TEMPLATE.format(
        conv_dim=conv_dim,
        key_dim=key_dim,
        tg=tg,
    )


_SRC = _build_src()
_SRC_ROWS = _build_src_rows()


@cache
def _kernel(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
    tg: int = _DEFAULT_TG,
):
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_conv_norm_c{conv_dim}_k{key_dim}_tg{tg}",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_build_src(conv_dim, key_dim, tg),
    )


@cache
def _rows_kernel(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
    tg: int = _DEFAULT_TG,
):
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_conv_norm_rows_c{conv_dim}_k{key_dim}_tg{tg}",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_build_src_rows(conv_dim, key_dim, tg),
    )


def fused_gdn_conv_norm_rows(
    qkv_rows,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    num_v_heads: int | None = None,
):
    """qkv_rows [S, conv_dim] (post in_proj, pre conv, S<=6); conv_state
    [3, conv_dim]; conv_w [conv_dim, 4] (or [conv_dim, 4, 1]). Returns
    (q [S, key_dim] normed+scaled, k [S, key_dim] normed, v [S, v_dim] silu,
    new_state [3, conv_dim])."""
    s_rows = int(qkv_rows.shape[0])
    conv_dim, resolved_key_dim, v_dim = _resolve_geometry(
        int(qkv_rows.shape[-1]), key_dim=key_dim, num_v_heads=num_v_heads
    )
    tg = _DEFAULT_TG
    n_tgs = (conv_dim + tg - 1) // tg
    cw = conv_w.reshape(conv_dim, 4)
    k = _rows_kernel(conv_dim, resolved_key_dim, tg)
    q, kk, v, ns = k(
        inputs=[qkv_rows.reshape(-1), conv_state.reshape(-1), cw.reshape(-1)],
        template=[("T", qkv_rows.dtype), ("S", s_rows)],
        grid=(n_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (s_rows, resolved_key_dim),
            (s_rows, resolved_key_dim),
            (s_rows, v_dim),
            (3, conv_dim),
        ],
        output_dtypes=[qkv_rows.dtype] * 4,
    )
    return q, kk, v, ns


def fused_gdn_conv_norm(
    qkv_row,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    num_v_heads: int | None = None,
):
    """qkv_row [conv_dim] (post in_proj, pre conv); conv_state [3, conv_dim];
    conv_w [conv_dim, 4] (or [conv_dim, 4, 1]). Returns (q [key_dim]
    normed+scaled, k [key_dim] normed, v [v_dim] silu, new_state [3, conv_dim])."""
    conv_dim, resolved_key_dim, v_dim = _resolve_geometry(
        int(qkv_row.shape[-1]), key_dim=key_dim, num_v_heads=num_v_heads
    )
    tg = _DEFAULT_TG
    n_tgs = (conv_dim + tg - 1) // tg
    cw = conv_w.reshape(conv_dim, 4)
    k = _kernel(conv_dim, resolved_key_dim, tg)
    q, kk, v, ns = k(
        inputs=[qkv_row, conv_state.reshape(-1), cw.reshape(-1)],
        template=[("T", qkv_row.dtype)],
        grid=(n_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (resolved_key_dim,),
            (resolved_key_dim,),
            (v_dim,),
            (3, conv_dim),
        ],
        output_dtypes=[qkv_row.dtype] * 4,
    )
    return q, kk, v, ns


# Device-capability probes (issue #400): MLX validates the requested
# threadgroup size against the COMPILED pipeline's own
# maxTotalThreadsPerThreadgroup at encode time. With TG=256 (2 heads of 128),
# the pipeline fits on M1..M5; the cached one-shot probe still validates
# dispatch on real dummy inputs for the process lifetime.


@cache
def device_supports_gdn_conv_norm(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
) -> bool:
    try:
        row = mx.zeros((conv_dim,), dtype=mx.bfloat16)
        state = mx.zeros((3, conv_dim), dtype=mx.bfloat16)
        cw = mx.zeros((conv_dim, 4), dtype=mx.bfloat16)
        mx.eval(*fused_gdn_conv_norm(row, state, cw, key_dim=key_dim))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused GDN conv+norm disabled: this GPU cannot dispatch "
            f"its {_DEFAULT_TG}-thread pipeline; using the eager chain ({exc})",
            flush=True,
        )
        return False


@cache
def device_supports_gdn_conv_norm_rows(
    conv_dim: int = _DEFAULT_CONV_DIM,
    key_dim: int = _DEFAULT_KEY_DIM,
) -> bool:
    try:
        rows = mx.zeros((2, conv_dim), dtype=mx.bfloat16)
        state = mx.zeros((3, conv_dim), dtype=mx.bfloat16)
        cw = mx.zeros((conv_dim, 4), dtype=mx.bfloat16)
        mx.eval(*fused_gdn_conv_norm_rows(rows, state, cw, key_dim=key_dim))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused verify-width conv+norm disabled: this GPU cannot "
            f"dispatch its {_DEFAULT_TG}-thread pipeline; using the eager chain ({exc})",
            flush=True,
        )
        return False
