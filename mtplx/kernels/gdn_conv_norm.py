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

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
from typing import Optional

import mlx.core as mx

_PROBE_DTYPE_CTX: ContextVar[Optional[mx.Dtype]] = ContextVar(
    "mtplx_gdn_probe_dtype", default=None
)
_SUPPORTED_GDN_DTYPES = (mx.bfloat16, mx.float16)


def device_supports_bfloat16() -> bool:
    """True when the active Apple GPU supports native ``bfloat16`` (M3+ / Apple9+).

    Returns ``False`` on M1/M2 (``Apple7``/``Apple8``) and whenever
    ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` rehearses the M1/M2 path (issue #720).
    """
    if (os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    if not mx.metal.is_available():
        return True
    try:
        info = mx.device_info()
    except Exception:
        return True
    if not isinstance(info, dict):
        return True
    from mtplx.backends.fences import classify_apple_chip_tier

    spec = classify_apple_chip_tier(
        gpu_arch=info.get("architecture"),
        device_name=info.get("device_name"),
    )
    if spec is None:
        return True
    return bool(spec.supports_bfloat)


def default_gdn_probe_dtype(dtype: Optional[mx.Dtype] = None) -> mx.Dtype:
    """Resolve the single dtype to use for GDN capability / threadgroup probes."""
    if dtype is not None:
        return dtype
    scoped = _PROBE_DTYPE_CTX.get()
    if scoped is not None and scoped in _SUPPORTED_GDN_DTYPES:
        return scoped
    return mx.bfloat16 if device_supports_bfloat16() else mx.float16


def gdn_probe_dtypes(dtype: Optional[mx.Dtype] = None) -> tuple[mx.Dtype, ...]:
    """Return the exact dtype tuple GDN correctness probes should compile and check."""
    if dtype is not None:
        return (dtype,)
    scoped = _PROBE_DTYPE_CTX.get()
    if scoped is not None and scoped in _SUPPORTED_GDN_DTYPES:
        return (scoped,)
    if not device_supports_bfloat16():
        return (mx.float16,)
    return _SUPPORTED_GDN_DTYPES


@contextmanager
def probe_dtype_scope(dtype: Optional[mx.Dtype]):
    """Scope GDN probes to a loaded pack's stream dtype (no-op when ``dtype`` is None)."""
    if dtype is None or dtype not in _SUPPORTED_GDN_DTYPES:
        yield
        return
    token = _PROBE_DTYPE_CTX.set(dtype)
    try:
        yield
    finally:
        _PROBE_DTYPE_CTX.reset(token)

TG_THREADS = 256
NUM_THREADGROUPS = 10240 // TG_THREADS  # 40 threadgroups (16 q/k + 24 v)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC = """
    constexpr int TG = 256;                   // aligned heads (8 simdgroups, <= G14 cap)
    constexpr int HEAD_SG = HD / 32;
    const float inv_scale = metal::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    // depthwise conv over [state(0..KSIZE-2), new] + silu
    float acc = 0.0f;
    for (int t = 0; t < KSIZE - 1; ++t) {
        acc += (float)cw[c * KSIZE + t] * (float)state[t * C + c];
    }
    acc += (float)cw[c * KSIZE + (KSIZE - 1)] * (float)xnew[c];
    const float sv = acc / (1.0f + metal::exp(-acc));

    // rolled conv state
    for (int t = 0; t < KSIZE - 2; ++t) {
        state_out[t * C + c] = state[(t + 1) * C + c];
    }
    state_out[(KSIZE - 2) * C + c] = xnew[c];

    if (c >= (uint)(2 * QK)) {
        v_out[c - 2 * QK] = (T)sv;
        return;
    }

    // q/k: per-head l2norm. HEAD_SG consecutive simdgroups own one head.
    tg_vals[tid] = sv;
    float part = simd_sum(sv * sv);
    if (lane == 0) tg_partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint head_sg0 = (sg / uint(HEAD_SG)) * uint(HEAD_SG);
    float ssum = 0.0f;
    for (uint hsg = 0u; hsg < uint(HEAD_SG); ++hsg) {
        ssum += tg_partial[head_sg0 + hsg];
    }
    const float inv = metal::rsqrt(ssum + 1e-6f);
    const float normed = tg_vals[tid] * inv;
    if (c < (uint)QK) {
        q_out[c] = (T)(normed * inv_scale);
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


_SRC_ROWS = """
    constexpr int TG = 256;                   // aligned heads (8 simdgroups, <= G14 cap)
    constexpr int HEAD_SG = HD / 32;
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    float w[KSIZE];
    for (int t = 0; t < KSIZE; ++t) {
        w[t] = (float)cw[c * KSIZE + t];
    }

    // stream(t): t < KSIZE-1 -> conv state row t, else xnew row t-(KSIZE-1)
    const int st_rows = KSIZE - 1;
    #define STREAM(t) ((t) < st_rows ? (float)state[(t) * C + c] : (float)xnew[((t) - st_rows) * C + c])

    const bool is_v = (c >= (uint)(2 * QK));

    for (int s = 0; s < S; ++s) {
        float acc = 0.0f;
        for (int t = 0; t < KSIZE; ++t) {
            acc = metal::fma(w[t], STREAM(s + t), acc);
        }
        const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
        if (is_v) {
            v_out[s * (C - 2 * QK) + (c - 2 * QK)] = (T)sv;
            continue;
        }
        tg_vals[tid] = sv;
        float part = simd_sum(sv * sv);
        if (lane == 0) tg_partial[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint head_sg0 = (sg / uint(HEAD_SG)) * uint(HEAD_SG);
        float ssum = 0.0f;
        for (uint hsg = 0u; hsg < uint(HEAD_SG); ++hsg) {
            ssum = metal::fma(1.0f, tg_partial[head_sg0 + hsg], ssum);
        }
        const float inv = metal::precise::rsqrt(ssum + 1e-6f);
        const float normed = tg_vals[tid] * inv;
        if (c < (uint)QK) {
            q_out[s * QK + c] = (T)(normed * inv_scale);
        } else {
            k_out[s * QK + (c - QK)] = (T)normed;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // rolled conv state: last KSIZE-1 rows of the stream
    for (int t = 0; t < st_rows; ++t) {
        state_out[t * C + c] = (T)STREAM(S + t);
    }
    #undef STREAM
"""


def gdn_conv_norm_supported(
    conv_dim: int,
    key_dim: int,
    head_dim: int,
    kernel_size: int = 4,
) -> bool:
    """Hardware capability gate for fused GDN conv+silu+l2norm."""

    c = int(conv_dim)
    qk = int(key_dim)
    hd = int(head_dim)
    ks = int(kernel_size)
    val_dim = c - 2 * qk
    if c <= 0 or qk <= 0 or val_dim <= 0 or ks < 2 or ks > 16:
        return False
    # Barrier uniformity requires 2*QK aligned to TG_THREADS so every TG is
    # purely Q/K or purely V, and HD must divide TG_THREADS (32/64/128/256).
    if hd not in (32, 64, 128, 256):
        return False
    return (2 * qk) % TG_THREADS == 0 and qk % hd == 0 and val_dim % hd == 0


@lru_cache(maxsize=8)
def _rows_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_conv_norm_rows",
        input_names=["xnew", "state", "cw"],
        output_names=["q_out", "k_out", "v_out", "state_out"],
        header=_HEADER,
        source=_SRC_ROWS,
    )


def fused_gdn_conv_norm_rows(
    qkv_rows,
    conv_state,
    conv_w,
    *,
    in_place: bool = False,
    key_dim: int | None = None,
    head_dim: int | None = None,
):
    """qkv_rows [S, C] (post in_proj, pre conv); conv_state [K-1, C];
    conv_w [C, K(, 1)]. Returns (q [S, QK], k [S, QK], v [S, C-2*QK],
    new_state [K-1, C]).

    This is the one function the model's rows branch calls.  ``in_place``
    (launch cut ``gdn_qkv_view``, proven by the caller) reads the rows where
    the projection wrote them instead of flattening them first; the default is
    the shipped call."""
    if in_place:
        return fused_gdn_conv_norm_rows_view(
            qkv_rows, conv_state, conv_w, key_dim=key_dim, head_dim=head_dim
        )
    return _flattened_gdn_conv_norm_rows(
        qkv_rows, conv_state, conv_w, key_dim=key_dim, head_dim=head_dim
    )


def _flattened_gdn_conv_norm_rows(
    qkv_rows,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    head_dim: int | None = None,
):
    """The shipped rows kernel on flattened rows (also the cut's reference)."""
    s_rows = int(qkv_rows.shape[0])
    conv_dim = int(qkv_rows.shape[-1])
    ksize = int(conv_state.shape[0]) + 1
    qk = int(key_dim) if key_dim is not None else 2048
    hd = int(head_dim) if head_dim is not None else 128
    val_dim = conv_dim - 2 * qk
    if not gdn_conv_norm_supported(conv_dim, qk, hd, ksize):
        raise ValueError(
            f"unsupported gdn_conv_norm_rows geometry: C={conv_dim}, QK={qk}, HD={hd}, K={ksize}"
        )
    cw = conv_w.reshape(conv_dim, ksize)
    num_tgs = (conv_dim + TG_THREADS - 1) // TG_THREADS
    k = _rows_kernel()
    q, kk, v, ns = k(
        inputs=[qkv_rows.reshape(-1), conv_state.reshape(-1), cw.reshape(-1)],
        template=[
            ("T", qkv_rows.dtype),
            ("S", s_rows),
            ("C", conv_dim),
            ("QK", qk),
            ("HD", hd),
            ("KSIZE", ksize),
        ],
        grid=(num_tgs * TG_THREADS, 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(s_rows, qk), (s_rows, qk), (s_rows, val_dim), (ksize - 1, conv_dim)],
        output_dtypes=[qkv_rows.dtype] * 4,
    )
    return q, kk, v, ns


# Launch cut ``gdn_qkv_view`` (class A): the same kernel, reading its rows where
# the fused input projection wrote them.  At more than one row the q|k|v slice
# of that projection's output is not contiguous (its rows are wider than C),
# so ``reshape(-1)`` above copies it, one extra launch per GDN layer per verify
# forward.  Here the rows are bound as they are and the kernel steps by the row
# stride MLX hands it; the conv state likewise, at its flat step (1 for every
# state a layer writes).  The arithmetic text is unchanged.
_SRC_ROWS_VIEW = _SRC_ROWS.replace(
    "(float)xnew[((t) - st_rows) * C + c]",
    "(float)xnew[((t) - st_rows) * XS + c]",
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


def fused_gdn_conv_norm_rows_view(
    qkv_rows,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    head_dim: int | None = None,
):
    """``fused_gdn_conv_norm_rows`` without the flattening copy of ``qkv_rows``.

    ``qkv_rows`` is ``[S, C]``, contiguous or a column slice of a wider
    row-major array (any row stride).  The conv state is read at the step of
    its flat reshape, never through ``mx.contiguous``, which also copies a
    state whose recycled buffer is 16 KB larger than the state (round to round
    differently: see ``gdn_rows_fused.rows_step``).  The weights are made
    contiguous if they are not.
    """
    s_rows = int(qkv_rows.shape[0])
    conv_dim = int(qkv_rows.shape[-1])
    ksize = int(conv_state.shape[0]) + 1
    qk = int(key_dim) if key_dim is not None else 2048
    hd = int(head_dim) if head_dim is not None else 128
    val_dim = conv_dim - 2 * qk
    if not gdn_conv_norm_supported(conv_dim, qk, hd, ksize):
        raise ValueError(
            f"unsupported gdn_conv_norm_rows_view geometry: C={conv_dim}, QK={qk}, HD={hd}, K={ksize}"
        )
    cw = conv_w.reshape(conv_dim, ksize)
    num_tgs = (conv_dim + TG_THREADS - 1) // TG_THREADS
    k = _rows_view_kernel()
    q, kk, v, ns = k(
        inputs=[
            qkv_rows,
            conv_state.reshape(-1),
            mx.contiguous(cw.reshape(-1)),
        ],
        template=[
            ("T", qkv_rows.dtype),
            ("S", s_rows),
            ("C", conv_dim),
            ("QK", qk),
            ("HD", hd),
            ("KSIZE", ksize),
        ],
        grid=(num_tgs * TG_THREADS, 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(s_rows, qk), (s_rows, qk), (s_rows, val_dim), (ksize - 1, conv_dim)],
        output_dtypes=[qkv_rows.dtype] * 4,
    )
    return q, kk, v, ns


def _rows_view_probe(dtype: Optional[mx.Dtype] = None):
    """None when the view kernel equals the stock rows kernel bit for bit here."""

    from mtplx.kernels import launch_cuts

    if "xnew_strides[0]" not in _SRC_ROWS_VIEW or "* XS + c" not in _SRC_ROWS_VIEW or "* SS]" not in _SRC_ROWS_VIEW:
        return "the rows kernel's source no longer has the loads this cut rewrites"
    dtypes = gdn_probe_dtypes(dtype)
    if not device_supports_gdn_conv_norm_rows(dtypes[0]):
        return "the rows kernel itself is off on this GPU"
    for dt in dtypes:
        for rows in (2, 3, 4, 5, 6):
            key = mx.random.key(7919 * rows + (0 if dt == mx.bfloat16 else 1))
            wide = (mx.random.normal((rows, 16480), key=key) * 1.7).astype(dt)
            state = mx.random.normal((3, 10240), key=mx.random.split(key, 2)[0]).astype(dt)
            cw = (mx.random.normal((10240, 4), key=mx.random.split(key, 2)[1]) * 0.5).astype(dt)
            sliced = wide[:, :10240]
            stock = _flattened_gdn_conv_norm_rows(sliced, state, cw)
            for name, rows_in in (("slice", sliced), ("flat", mx.contiguous(sliced))):
                got = fused_gdn_conv_norm_rows_view(rows_in, state, cw)
                mx.eval(*stock, *got)
                for index, (a, b) in enumerate(zip(stock, got)):
                    if not launch_cuts.bits_equal(a, b):
                        return f"output {index} differs at {rows} rows, {dt}, {name} input"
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


def fused_gdn_conv_norm(
    qkv_row,
    conv_state,
    conv_w,
    *,
    key_dim: int | None = None,
    head_dim: int | None = None,
):
    """qkv_row [C] (post in_proj, pre conv); conv_state [K-1, C];
    conv_w [C, K(, 1)]. Returns (q [QK], k [QK], v [C-2*QK], new_state [K-1, C])."""
    conv_dim = int(qkv_row.shape[-1])
    ksize = int(conv_state.shape[0]) + 1
    qk = int(key_dim) if key_dim is not None else 2048
    hd = int(head_dim) if head_dim is not None else 128
    val_dim = conv_dim - 2 * qk
    if not gdn_conv_norm_supported(conv_dim, qk, hd, ksize):
        raise ValueError(
            f"unsupported gdn_conv_norm geometry: C={conv_dim}, QK={qk}, HD={hd}, K={ksize}"
        )
    cw = conv_w.reshape(conv_dim, ksize)
    num_tgs = (conv_dim + TG_THREADS - 1) // TG_THREADS
    k = _kernel()
    q, kk, v, ns = k(
        inputs=[qkv_row, conv_state.reshape(-1), cw.reshape(-1)],
        template=[
            ("T", qkv_row.dtype),
            ("C", conv_dim),
            ("QK", qk),
            ("HD", hd),
            ("KSIZE", ksize),
        ],
        grid=(num_tgs * TG_THREADS, 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(qk,), (qk,), (val_dim,), (ksize - 1, conv_dim)],
        output_dtypes=[qkv_row.dtype] * 4,
    )
    return q, kk, v, ns


# Device-capability probes (issue #400): the 256-thread (2-head) layout stays
# far below the G14-family (M2/M3) 896-thread register ceiling, so M1-M5 GPUs
# all keep the fused pipeline active. Keep the one-shot probe as a fail-closed
# safety guard in case a future toolchain rejects a dispatch.


@lru_cache(maxsize=4)
def _device_supports_gdn_conv_norm_for(dtype: mx.Dtype) -> bool:
    try:
        row = mx.zeros((10240,), dtype=dtype)
        state = mx.zeros((3, 10240), dtype=dtype)
        cw = mx.zeros((10240, 4), dtype=dtype)
        mx.eval(*fused_gdn_conv_norm(row, state, cw))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused GDN conv+norm disabled: this GPU cannot dispatch "
            f"its {TG_THREADS}-thread pipeline ({dtype}); using the eager chain ({exc})",
            flush=True,
        )
        return False


def device_supports_gdn_conv_norm(dtype: Optional[mx.Dtype] = None) -> bool:
    return _device_supports_gdn_conv_norm_for(default_gdn_probe_dtype(dtype))


device_supports_gdn_conv_norm.cache_clear = _device_supports_gdn_conv_norm_for.cache_clear  # type: ignore[attr-defined]
device_supports_gdn_conv_norm.cache_info = _device_supports_gdn_conv_norm_for.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=4)
def _device_supports_gdn_conv_norm_rows_for(dtype: mx.Dtype) -> bool:
    try:
        rows = mx.zeros((2, 10240), dtype=dtype)
        state = mx.zeros((3, 10240), dtype=dtype)
        cw = mx.zeros((10240, 4), dtype=dtype)
        mx.eval(*fused_gdn_conv_norm_rows(rows, state, cw))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused verify-width conv+norm disabled: this GPU cannot "
            f"dispatch its {TG_THREADS}-thread pipeline ({dtype}); using the eager chain ({exc})",
            flush=True,
        )
        return False


def device_supports_gdn_conv_norm_rows(dtype: Optional[mx.Dtype] = None) -> bool:
    return _device_supports_gdn_conv_norm_rows_for(default_gdn_probe_dtype(dtype))


device_supports_gdn_conv_norm_rows.cache_clear = _device_supports_gdn_conv_norm_rows_for.cache_clear  # type: ignore[attr-defined]
device_supports_gdn_conv_norm_rows.cache_info = _device_supports_gdn_conv_norm_rows_for.cache_info  # type: ignore[attr-defined]
