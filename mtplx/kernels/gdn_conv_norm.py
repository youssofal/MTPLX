"""Fused GDN decode conv + silu + q/k l2norm — the between-GEMVs kernel.

D1 slice of the 2-dispatch ladder, shaped by the 2026-08-27 kernel-shape
law: library GEMVs stay library calls; this kernel only replaces the eager
chain BETWEEN them (conv-state concat -> depthwise conv1d(k=4) -> silu ->
split -> per-head l2norm on q/k -> q scale), which is ~5-7 dependent
elementwise/copy dispatches per GDN layer at qL=1.

Channel layout (family): conv_dim 10240 = q 16x128 | k 16x128 | v 48x128.
Math contract (mirrors GatedDeltaNet.__call__ exactly):
  conv_out[c] = silu(sum_t w[c, t] * window[t, c]),  window = [state(3), new]
  q_head = inv_scale * x * rsqrt(sum(x^2) + 1e-6)   (fp32, cast back)
  k_head =             x * rsqrt(sum(x^2) + 1e-6)
  v      = conv_out (silu only)
  state' = window[1:4]
One threadgroup owns 256 consecutive channels (2 aligned heads of 128, 8
simdgroups) so the per-head reductions stay in threadgroup scope, all 40
threadgroups spread across GPU cores, and the pipeline stays well below the
G14-family (M2/M3) 896-thread per-pipeline register ceiling.
"""

from functools import lru_cache

import mlx.core as mx

TG_THREADS = 256
NUM_THREADGROUPS = 10240 // TG_THREADS  # 40 threadgroups (16 q/k + 24 v)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC = """
    constexpr int C = 10240;                  // conv channels
    constexpr int QK = 2048;                  // q width == k width
    constexpr int HD = 128;                   // head dim
    constexpr int TG = 256;                   // 2 aligned heads of 128 (8 simdgroups)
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

    if (c >= (uint)(2 * QK)) {
        v_out[c - 2 * QK] = (T)sv;
        return;
    }

    // q/k: per-head l2norm. This TG holds 2 aligned heads of 128 channels;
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
    if (c < (uint)QK) {
        q_out[c] = (T)(normed * INV_SCALE);
    } else {
        k_out[c - QK] = (T)normed;
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_conv_norm",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_SRC,
    )


# Verify-width variant (2026-08-27): the same conv+silu+l2norm chain for a
# block of S sequential rows (speculative verify windows, S<=6). The conv
# window slides inside the block — token s reads stream[s..s+3] where
# stream = [state0, state1, state2, x0, ..., x_{S-1}] — so one dispatch
# replaces the eager concat/conv1d/silu/split/l2norm chain that verify rows
# otherwise run per GDN layer per round. The recurrence itself stays in the
# library gated_delta_update kernel (already a single dispatch at S>1).
# Barrier uniformity: v-channel threadgroups (TGs 16..39) contain only v
# channels and take the barrier-free path every iteration; q/k threadgroups
# (0..15) keep all 256 threads in the barrier path.
_SRC_ROWS = """
    constexpr int C = 10240;                  // conv channels
    constexpr int QK = 2048;                  // q width == k width
    constexpr int TG = 256;                   // 2 aligned heads of 128 (8 simdgroups)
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

    for (int s = 0; s < S; ++s) {
        const float acc = w0 * STREAM(s) + w1 * STREAM(s + 1)
                        + w2 * STREAM(s + 2) + w3 * STREAM(s + 3);
        const float sv = acc / (1.0f + metal::exp(-acc));
        if (is_v) {
            v_out[s * (C - 2 * QK) + (c - 2 * QK)] = (T)sv;
            continue;
        }
        tg_vals[tid] = sv;
        float part = simd_sum(sv * sv);
        if (lane == 0) tg_partial[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint head_sg0 = (sg / 4) * 4;
        const float ssum = tg_partial[head_sg0] + tg_partial[head_sg0 + 1]
                         + tg_partial[head_sg0 + 2] + tg_partial[head_sg0 + 3];
        const float inv = metal::rsqrt(ssum + 1e-6f);
        const float normed = tg_vals[tid] * inv;
        if (c < (uint)QK) {
            q_out[s * QK + c] = (T)(normed * INV_SCALE);
        } else {
            k_out[s * QK + (c - QK)] = (T)normed;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // rolled conv state: last 3 rows of the stream
    state_out[0 * C + c] = (T)STREAM(S + 0);
    state_out[1 * C + c] = (T)STREAM(S + 1);
    state_out[2 * C + c] = (T)STREAM(S + 2);
    #undef STREAM
"""


@lru_cache(maxsize=8)
def _rows_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_conv_norm_rows",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_SRC_ROWS,
    )


def fused_gdn_conv_norm_rows(qkv_rows, conv_state, conv_w, *, in_place: bool = False):
    """qkv_rows [S, 10240] (post in_proj, pre conv, S<=6); conv_state
    [3, 10240]; conv_w [10240, 4] (or [10240, 4, 1]). Returns
    (q [S, 2048] normed+scaled, k [S, 2048] normed, v [S, 6144] silu,
    new_state [3, 10240]).

    This is the one function the model's rows branch calls.  ``in_place``
    (launch cut ``gdn_qkv_view``, proven by the caller) reads the rows where
    the projection wrote them instead of flattening them first; the default is
    the shipped call."""
    if in_place:
        return fused_gdn_conv_norm_rows_view(qkv_rows, conv_state, conv_w)
    return _flattened_gdn_conv_norm_rows(qkv_rows, conv_state, conv_w)


def _flattened_gdn_conv_norm_rows(qkv_rows, conv_state, conv_w):
    """The shipped rows kernel on flattened rows (also the cut's reference)."""
    s_rows = int(qkv_rows.shape[0])
    cw = conv_w.reshape(10240, 4)
    k = _rows_kernel()
    q, kk, v, ns = k(
        inputs=[qkv_rows.reshape(-1), conv_state.reshape(-1), cw.reshape(-1)],
        template=[("T", qkv_rows.dtype), ("S", s_rows)],
        grid=(NUM_THREADGROUPS * TG_THREADS, 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(s_rows, 2048), (s_rows, 2048), (s_rows, 6144), (3, 10240)],
        output_dtypes=[qkv_rows.dtype] * 4,
    )
    return q, kk, v, ns


# Launch cut ``gdn_qkv_view`` (class A): the same kernel, reading its rows where
# the fused input projection wrote them.  At more than one row the q|k|v slice
# of that projection's output is not contiguous (its rows are 16,480 apart,
# 10,240 wide), so ``reshape(-1)`` above copies it, one extra launch per GDN
# layer per verify forward.  Here the rows are bound as they are and the kernel
# steps by the row stride MLX hands it; the conv state likewise, at its flat
# step (1 for every state a layer writes).  The arithmetic text is unchanged.
_SRC_ROWS_VIEW = _SRC_ROWS.replace(
    "(float)xnew[((t) - 3) * C + c]",
    "(float)xnew[((t) - 3) * XS + c]",
).replace(
    "(float)state[(t) * C + c]",
    "(float)state[((t) * C + c) * SS]",
).replace(
    "    const uint tid = thread_position_in_threadgroup.x;",
    "    const uint XS = (uint)xnew_strides[0];        // elements between rows\n"
    "    const uint SS = (uint)state_strides[0];       // the flat conv state's step\n"
    "    const uint tid = thread_position_in_threadgroup.x;",
    1,
)


@lru_cache(maxsize=8)
def _rows_view_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_conv_norm_rows_view",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_SRC_ROWS_VIEW,
        ensure_row_contiguous=False,
    )


def fused_gdn_conv_norm_rows_view(qkv_rows, conv_state, conv_w):
    """``fused_gdn_conv_norm_rows`` without the flattening copy of ``qkv_rows``.

    ``qkv_rows`` is ``[S, 10240]``, contiguous or a column slice of a wider
    row-major array (any row stride).  The conv state is read at the step of
    its flat reshape, never through ``mx.contiguous``, which also copies a
    state whose recycled buffer is 16 KB larger than the state (round to round
    differently: see ``gdn_rows_fused.rows_step``).  The weights are made
    contiguous if they are not.
    """
    s_rows = int(qkv_rows.shape[0])
    cw = conv_w.reshape(10240, 4)
    k = _rows_view_kernel()
    q, kk, v, ns = k(
        inputs=[
            qkv_rows,
            conv_state.reshape(-1),
            mx.contiguous(cw.reshape(-1)),
        ],
        template=[("T", qkv_rows.dtype), ("S", s_rows)],
        grid=(10 * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(s_rows, 2048), (s_rows, 2048), (s_rows, 6144), (3, 10240)],
        output_dtypes=[qkv_rows.dtype] * 4,
    )
    return q, kk, v, ns


def _rows_view_probe():
    """None when the view kernel equals the stock rows kernel bit for bit here."""

    from mtplx.kernels import launch_cuts

    if "xnew_strides[0]" not in _SRC_ROWS_VIEW or "* XS + c" not in _SRC_ROWS_VIEW or "* SS]" not in _SRC_ROWS_VIEW:
        return "the rows kernel's source no longer has the loads this cut rewrites"
    if not device_supports_gdn_conv_norm_rows():
        return "the rows kernel itself is off on this GPU"
    for dtype in (mx.bfloat16, mx.float16):
        for rows in (2, 3, 4, 5, 6):
            key = mx.random.key(7919 * rows + (0 if dtype == mx.bfloat16 else 1))
            wide = (mx.random.normal((rows, 16480), key=key) * 1.7).astype(dtype)
            state = mx.random.normal((3, 10240), key=mx.random.split(key, 2)[0]).astype(dtype)
            cw = (mx.random.normal((10240, 4), key=mx.random.split(key, 2)[1]) * 0.5).astype(dtype)
            sliced = wide[:, :10240]
            stock = _flattened_gdn_conv_norm_rows(sliced, state, cw)
            for name, rows_in in (("slice", sliced), ("flat", mx.contiguous(sliced))):
                got = fused_gdn_conv_norm_rows_view(rows_in, state, cw)
                mx.eval(*stock, *got)
                for index, (a, b) in enumerate(zip(stock, got)):
                    if not launch_cuts.bits_equal(a, b):
                        return f"output {index} differs at {rows} rows, {dtype}, {name} input"
    return None


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    launch_cuts.register(
        "gdn_qkv_view",
        "A",
        "GDN conv-norm reads the fused projection's rows in place (one copy per GDN layer per forward)",
        _rows_view_probe,
    )


_register_cuts()


def fused_gdn_conv_norm(qkv_row, conv_state, conv_w):
    """qkv_row [10240] (post in_proj, pre conv); conv_state [3, 10240];
    conv_w [10240, 4] (or [10240, 4, 1]). Returns (q [2048] normed+scaled,
    k [2048] normed, v [6144] silu, new_state [3, 10240])."""
    cw = conv_w.reshape(10240, 4)
    k = _kernel()
    q, kk, v, ns = k(
        inputs=[qkv_row, conv_state.reshape(-1), cw.reshape(-1)],
        template=[("T", qkv_row.dtype)],
        grid=(NUM_THREADGROUPS * TG_THREADS, 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(2048,), (2048,), (6144,), (3, 10240)],
        output_dtypes=[qkv_row.dtype] * 4,
    )
    return q, kk, v, ns


# Device-capability probes (issue #400): the 256-thread (2-head) layout stays
# far below the G14-family (M2/M3) 896-thread register ceiling, so M1-M5 GPUs
# all keep the fused pipeline active. Keep the one-shot probe as a fail-closed
# safety guard in case a future toolchain rejects a dispatch.


@lru_cache(maxsize=1)
def device_supports_gdn_conv_norm() -> bool:
    try:
        row = mx.zeros((10240,), dtype=mx.bfloat16)
        state = mx.zeros((3, 10240), dtype=mx.bfloat16)
        cw = mx.zeros((10240, 4), dtype=mx.bfloat16)
        mx.eval(*fused_gdn_conv_norm(row, state, cw))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused GDN conv+norm disabled: this GPU cannot dispatch "
            f"its {TG_THREADS}-thread pipeline; using the eager chain ({exc})",
            flush=True,
        )
        return False


@lru_cache(maxsize=1)
def device_supports_gdn_conv_norm_rows() -> bool:
    try:
        rows = mx.zeros((2, 10240), dtype=mx.bfloat16)
        state = mx.zeros((3, 10240), dtype=mx.bfloat16)
        cw = mx.zeros((10240, 4), dtype=mx.bfloat16)
        mx.eval(*fused_gdn_conv_norm_rows(rows, state, cw))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused verify-width conv+norm disabled: this GPU cannot "
            f"dispatch its {TG_THREADS}-thread pipeline; using the eager chain ({exc})",
            flush=True,
        )
        return False
