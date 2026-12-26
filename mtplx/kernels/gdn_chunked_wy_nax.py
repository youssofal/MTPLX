"""Chunked WY Gated DeltaNet prefill kernel on Apple Metal 4 tensor units (NAX).

Implements the chunkwise WY reformulation of the scalar-gated delta rule with
float32 recurrent state and 64-token chunks:

    For each chunk of length c <= 64 and initial state S_{-1} [Dv, Dk]:
      G_{r, j}  = prod_{i=j+1}^{r} g_i         (0 <= j <= r < c, G_{r,r} = 1)
      G_{r, -1} = prod_{i=0}^{r} g_i           (0 <= r < c)
      A_{r, j}  = beta_r * G_{r, j} * (k_r . k_j)   for j < r, else 0
      T         = (I + A)^{-1}                      (unit lower-triangular)
      M_{r, j}  = G_{r, j} * (q_r . k_j)            for j <= r, else 0
      R         = diag(beta) * (V - diag(G_{., -1}) * (K @ S_{-1}^T))
      U         = T @ R
      Y         = diag(G_{., -1}) * (Q @ S_{-1}^T) + M @ U
      S_{c-1}^T = G_{c-1, -1} * S_{-1}^T + (diag(G_{c-1, .}) * K)^T @ U

Two Metal 4 MPP (``mpp::tensor_ops::matmul2d``) kernels of 128 threads
(4 simdgroups, well below Apple7's 704-thread ceiling):

1. ``mtplx_gdn_wy_precompute_c64``: One threadgroup per ``(batch, chunk, hk)``.
   Stages K and Q once with exact power-of-two chunk scaling into ``half``,
   computes causal ``K @ K^T`` and ``Q @ K^T`` Gram tiles via NAX
   ``matmul2d(16, 32, 32) -> float32`` once per key head, computes segmented
   float32 prefix log-decays (resetting cleanly at near-zero decay gates so
   ``g == 0`` never produces NaN/Inf or cancellation), inverts ``(I + A)`` in
   exact float32 via 3-wave 16x16 block forward substitution, and stores ``M``
   and ``T`` in power-of-two scaled ``half`` (11-bit RNE mantissa, full float32
   dynamic range via per-chunk power-of-two exponents, zero subnormal loss).
2. ``mtplx_gdn_wy_scan_c64``: One threadgroup per ``(batch, hv, dv_tile)`` with
   ``VT = 32``. Keeps the float32 transposed state slice ``S^T [Dk, 32]``
   resident in threadgroup memory across all chunks and executes the four chunk
   matrix products via NAX ``matmul2d(16, 32, 32) -> float32`` using
   power-of-two scaled ``half`` operands (``half`` threadgroup ``R/U`` buffer
   is only 4 KB, boosting occupancy while eliminating overflow/underflow across
   1e-30..1e+30). Hardware ``transpose_a=true`` runs ``K^T @ U`` with coalesced
   ``vec4`` device loads.

Active strictly when ``nax_available()`` is True and ``T >= MIN_ROWS`` (256),
unless disabled via ``MTPLX_GDN_CHUNKED_WY_NAX=0``. Non-NAX Macs (M1-M4) and
short sequences fall back cleanly without building NAX pipelines.

Exactness class C (float32 recurrent state, bounded drift <= 1e-3 against the
sequential float32 recurrence across both bfloat16 and float16 inputs).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from mtplx.nax_detect import nax_available

_METAL = metal_beside(__file__)

ENV = "MTPLX_GDN_CHUNKED_WY_NAX"
CHUNK_SIZE = 64
MIN_ROWS = 256
_THREADS = 128  # 4 simdgroups, <= 704 Apple7 threadgroup ceiling
_VT = 32
_SUPPORTED_DK = (64, 128)
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_FALSY = frozenset({"0", "false", "no", "off", "disabled"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CHECK_ROWS = 128
_OUTPUT_RMS_BOUND = 3e-3
_STATE_RMS_BOUND = 1e-3

_STATS: dict[str, int] = {
    "calls": 0,
    "wy_calls": 0,
    "checks": 0,
    "check_failures": 0,
    "fallbacks": 0,
    "unchecked_calls": 0,
}
_CHECKED: dict[tuple, bool] = {}
_LAST_CHECK: dict[str, float] = {}

__all__ = [
    "CHUNK_SIZE",
    "ENV",
    "MIN_ROWS",
    "applies",
    "enabled",
    "gdn_chunked_wy_nax",
    "launch_chunked_wy_nax",
    "stats",
    "try_chunked_wy_nax",
    "warmup_chunked_wy_nax",
]


def stats() -> dict:
    """Return invocation, first-use verification, and fallback counters."""
    report: dict = dict(_STATS)
    report["last_check"] = dict(_LAST_CHECK)
    return report


def enabled() -> bool:
    """True when chunked WY NAX prefill is enabled on this device."""
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in _FALSY:
        return False
    if not nax_available():
        return False
    if raw in _TRUTHY:
        return True
    return True


_HEADER = _METAL["_HEADER"]

_PRECOMPUTE_SRC = _METAL["_PRECOMPUTE_SRC"]

_SCAN_SRC = _METAL["_SCAN_SRC"]


@lru_cache(maxsize=1)
def _precompute_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_wy_precompute_c64",
        input_names=["q", "k", "g_in", "beta", "T_len"],
        output_names=["m_out", "t_out", "d_state", "d_tail", "d_chunk", "mt_scales", "kq_scales"],
        header=_HEADER,
        source=_PRECOMPUTE_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_wy_scan_c64",
        input_names=[
            "q", "k", "v", "beta",
            "m_in", "t_in", "d_state", "d_tail", "d_chunk",
            "mt_scales", "kq_scales",
            "state_in", "T_len",
        ],
        output_names=["y", "state_out"],
        header=_HEADER,
        source=_SCAN_SRC,
        ensure_row_contiguous=True,
    )


def applies(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
    min_rows: int = MIN_ROWS,
) -> bool:
    """Metadata-only eligibility check for chunked WY NAX prefill."""
    if int(chunk_size) != CHUNK_SIZE:
        return False
    arrays = (q, k, v, beta, g, state_in)
    if any(not isinstance(a, mx.array) for a in arrays):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        return False
    if state_in.ndim != 4 or state_in.dtype != mx.float32:
        return False
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    if rows < int(min_rows) or batch <= 0:
        return False
    if tuple(int(x) for x in q.shape) != (batch, rows, key_heads, key_dim):
        return False
    if int(v.shape[0]) != batch or int(v.shape[1]) != rows:
        return False
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    if key_heads <= 0 or value_heads <= 0 or (value_heads % key_heads) != 0:
        return False
    if key_dim not in _SUPPORTED_DK or value_dim <= 0 or (value_dim % _VT) != 0:
        return False
    if tuple(int(x) for x in g.shape) != (batch, rows, value_heads):
        return False
    if tuple(int(x) for x in beta.shape) != (batch, rows, value_heads):
        return False
    if tuple(int(x) for x in state_in.shape) != (batch, value_heads, value_dim, key_dim):
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if g.dtype not in _SUPPORTED_DTYPES or beta.dtype not in _SUPPORTED_DTYPES:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def launch_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    is_log_g: bool = False,
) -> tuple[mx.array, mx.array]:
    """Directly dispatch the two-stage chunked WY NAX Metal kernels (any ``T >= 1``)."""
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    num_chunks = (rows + CHUNK_SIZE - 1) // CHUNK_SIZE
    t_arr = mx.array(rows, dtype=mx.int32)

    m_out, t_out, d_state, d_tail, d_chunk, mt_scales, kq_scales = _precompute_kernel()(
        inputs=[q, k, g, beta, t_arr],
        template=[
            ("InT", q.dtype),
            ("GateT", g.dtype),
            ("BetaT", beta.dtype),
            ("Dk", key_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
            ("IS_LOG_G", bool(is_log_g)),
        ],
        grid=(_THREADS, num_chunks, batch * key_heads),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[
            (batch * value_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
            (batch * value_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
            (batch * value_heads, rows),
            (batch * value_heads, rows),
            (batch * value_heads, num_chunks),
            (batch * value_heads, num_chunks, 2),
            (batch * key_heads, num_chunks, 2),
        ],
        output_dtypes=[
            mx.float16, mx.float16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32
        ],
    )

    y, state_out = _scan_kernel()(
        inputs=[
            q, k, v, beta,
            m_out, t_out, d_state, d_tail, d_chunk,
            mt_scales, kq_scales,
            state_in, t_arr,
        ],
        template=[
            ("InT", q.dtype),
            ("BetaT", beta.dtype),
            ("Dk", key_dim),
            ("Dv", value_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
        ],
        grid=(_THREADS, value_dim // _VT, batch * value_heads),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(batch, rows, value_heads, value_dim), tuple(state_in.shape)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y, state_out


def _relative_rms(ours: mx.array, reference: mx.array) -> mx.array:
    of = ours.astype(mx.float32)
    rf = reference.astype(mx.float32)
    diff = of - rf
    return mx.sqrt(mx.mean(diff * diff)) / mx.maximum(
        mx.sqrt(mx.mean(rf * rf)), mx.array(1e-30, dtype=mx.float32)
    )


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[gdn-chunked-wy-nax] off for {key}: {reason}; falling back to sequential recurrence",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("gdn_wide_recurrence_check_failed", f"wy_nax: {reason}")


def _check(key: tuple, q, k, v, beta, g, state_in, *, is_log_g: bool) -> bool:
    """First-use check on a tiny prefix (<= 128 rows) against stock gated_delta_kernel."""
    from mlx_lm.models.gated_delta import gated_delta_kernel

    _STATS["checks"] += 1
    head = min(int(k.shape[1]), _CHECK_ROWS)
    qs, ks, vs = q[:, :head], k[:, :head], v[:, :head]
    bs, gs = beta[:, :head], g[:, :head]
    g_lin = mx.exp(gs.astype(mx.float32)) if is_log_g else gs
    try:
        ours_y, ours_state = launch_chunked_wy_nax(
            qs, ks, vs, bs, gs, state_in, is_log_g=is_log_g
        )
        ref_y, ref_state = gated_delta_kernel(qs, ks, vs, g_lin, bs, state_in)
        out_rms = _relative_rms(ours_y, ref_y)
        st_rms = _relative_rms(ours_state, ref_state)
        finite = mx.logical_and(
            mx.all(mx.isfinite(ours_y.astype(mx.float32))),
            mx.all(mx.isfinite(ours_state)),
        )
        mx.eval(out_rms, st_rms, finite)
        out_f = float(out_rms.item())
        st_f = float(st_rms.item())
        fin_b = bool(finite.item())
    except Exception as exc:
        _fail(key, f"{type(exc).__name__}: {exc}")
        return False
    _LAST_CHECK.update(output_rms=out_f, state_rms=st_f, rows=float(head))
    if not fin_b or not (out_f <= _OUTPUT_RMS_BOUND and st_f <= _STATE_RMS_BOUND):
        _fail(
            key,
            f"prefix mismatch out_rms={out_f:.2e} state_rms={st_f:.2e} "
            f"(bounds {_OUTPUT_RMS_BOUND:.0e}, {_STATE_RMS_BOUND:.0e}), finite={fin_b}",
        )
        return False
    _CHECKED[key] = True
    print(
        f"[gdn-chunked-wy-nax] on for {key}: first {head} rows within {out_f:.1e} RMS "
        f"(outputs) and {st_f:.1e} (state) of the stock kernel",
        file=sys.stderr,
        flush=True,
    )
    return True


def warmup_chunked_wy_nax(
    *,
    dtype: mx.Dtype = mx.bfloat16,
    key_heads: int = 16,
    key_dim: int = 128,
    value_heads: int = 32,
    value_dim: int = 128,
    gate_dtype: mx.Dtype = mx.float32,
    beta_dtype: mx.Dtype | None = None,
    is_log_g: bool = True,
) -> bool:
    """Pre-compile and verify the chunked WY NAX kernels outside cold Turn-1 TTFT.

    Runs the tiny 128-row synthetic canary once per template key (< 2 MB temp RAM)
    and latches the verdict in ``_CHECKED``. Returns True when newly verified.
    """
    if not enabled():
        return False
    bdt = dtype if beta_dtype is None else beta_dtype
    if dtype not in _SUPPORTED_DTYPES or gate_dtype not in _SUPPORTED_DTYPES or bdt not in _SUPPORTED_DTYPES:
        return False
    hk, dk, hv, dv = int(key_heads), int(key_dim), int(value_heads), int(value_dim)
    if hk <= 0 or hv <= 0 or (hv % hk) != 0 or dk not in _SUPPORTED_DK or dv <= 0 or (dv % _VT) != 0:
        return False
    try:
        if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
            return False
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    key = (str(dtype), str(gate_dtype), str(bdt), hk, dk, hv, dv, bool(is_log_g))
    if _CHECKED.get(key) is not None:
        return False
    rng = mx.random.key(29)
    k_q, k_k, k_v, k_b, k_g = mx.random.split(rng, 5)
    head = _CHECK_ROWS
    q = (mx.random.normal((1, head, hk, dk), key=k_q) * (dk ** -0.5)).astype(dtype)
    k = (mx.random.normal((1, head, hk, dk), key=k_k) * (dk ** -0.5)).astype(dtype)
    v = (mx.random.normal((1, head, hv, dv), key=k_v) * 0.25).astype(dtype)
    beta = mx.sigmoid(mx.random.normal((1, head, hv), key=k_b)).astype(bdt)
    log_g = -mx.abs(mx.random.normal((1, head, hv), key=k_g) * 0.15) - 0.01
    g = log_g.astype(gate_dtype) if is_log_g else mx.exp(log_g).astype(gate_dtype)
    state_in = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    return _check(key, q, k, v, beta, g, state_in, is_log_g=is_log_g)


def try_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
    is_log_g: bool = False,
) -> tuple[mx.array, mx.array] | None:
    """Run chunked WY NAX if eligible and verified; otherwise return ``None``."""
    if not enabled():
        return None
    if not applies(q, k, v, beta, g, state_in, chunk_size=chunk_size, min_rows=MIN_ROWS):
        return None
    key = (
        str(q.dtype),
        str(g.dtype),
        str(beta.dtype),
        int(k.shape[2]),
        int(k.shape[3]),
        int(v.shape[2]),
        int(v.shape[3]),
        bool(is_log_g),
    )
    passed = _CHECKED.get(key)
    if passed is None:
        from mtplx.compile_state import in_compiled_step_body

        if in_compiled_step_body():
            _STATS["unchecked_calls"] += 1
            return None
        passed = _check(key, q, k, v, beta, g, state_in, is_log_g=is_log_g)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["calls"] += 1
    _STATS["wy_calls"] += 1
    return launch_chunked_wy_nax(q, k, v, beta, g, state_in, is_log_g=is_log_g)


def gdn_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[mx.array, mx.array]:
    """Chunked WY Gated DeltaNet prefill (active iff ``nax_available() and T >= 256``).

    Args:
        q: Queries ``[B, T, Hk, Dk]`` (``bfloat16``, ``float16``, or ``float32``).
        k: Keys ``[B, T, Hk, Dk]`` (same dtype as ``q``).
        v: Values ``[B, T, Hv, Dv]`` (same dtype as ``q``).
        beta: Update gates ``[B, T, Hv]``.
        g: Linear decay gates ``[B, T, Hv]`` in ``[0, 1]``.
        state_in: Initial recurrent state ``[B, Hv, Dv, Dk]`` in ``float32``.
        chunk_size: Chunk width (default and NAX fast path: ``64``).

    Returns:
        ``(y, state_out)`` with ``y`` matching ``q.dtype`` and ``state_out`` in ``float32``.
    """
    served = try_chunked_wy_nax(
        q, k, v, beta, g, state_in, chunk_size=chunk_size, is_log_g=False
    )
    if served is not None:
        return served
    from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops

    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        return gated_delta_kernel(q, k, v, g, beta, state_in)
    return gated_delta_ops(q, k, v, g, beta, state_in)
