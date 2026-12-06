"""Deferred-commit GDN verify kernel (launch cut ``gdn_deferred_verify``, class A).

In speculative decoding over a hybrid GDN model, every round that rejects one
or more draft tokens normally runs a separate ``gdn_commit`` pass across all
GDN layers between verify rounds: reading each layer's pre-verify delta state
from DRAM, replaying the accepted prefix, and writing the committed state back
to DRAM, only for the next verify round to immediately read that exact state
from DRAM again (and write a speculative post-verify state that is discarded on
the next rejection).

This module fuses the previous round's deferred commit directly into the start
of the next verify round's single Metal launch (one threadgroup per value head):

1. **Step A (Commit previous round in registers):** load ``base_state`` and
   ``base_conv_state`` from DRAM once.  Compute the committed 3-row conv tail
   from ``[base_conv_state, prev_qkv]`` at runtime offset ``prev_keep``, and
   replay ``p = 0 .. prev_keep - 1`` of the previous round's captured
   ``(prev_k, prev_v, prev_a, prev_b)`` in registers using the exact arithmetic
   order of ``mtplx.kernels.gdn_commit``.  When ``prev_keep == 0``, zero replay
   iterations run and the previous-round buffers are not read.
2. **Step B (Write committed state once):** store the post-prefix register
   state to ``committed_state`` and ``committed_conv_state`` once.
3. **Step C (Speculatively verify current round in registers):** continuing
   directly from the same register-held state and conv tail (no extra DRAM
   read), run conv1d + SiLU + per-head L2-norm + GDN delta recurrence + gated
   RMSNorm (``sigmoid`` or ``silu``) over the current round's ``S`` rows,
   writing ``y`` and the captured ``(k, v)`` rows for the following round's
   deferred commit.  By default (``emit_spec_state=False``), the speculative
   post-verify delta/conv states are not written back to DRAM.

Static shapes for ``mx.compile`` and native replay: ``prev_keep`` is passed as
an ``int32`` scalar array ``[1]`` (never read back to the host), and previous
captured rows have fixed static width ``PREV_MAX``.  One compiled program serves
every acceptance count ``0 <= prev_keep <= PREV_MAX`` without retracing.

Exactness (class A): every bit of ``y``, ``committed_conv_state``,
``committed_state``, and captured ``(k, v)`` equals running ``gdn_commit``
(or ``stock_replay``) followed by ``gdn_rows_fused`` (or ``stock_rows``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn

from mtplx.kernels import gdn_commit as _commit
from mtplx.kernels import gdn_rows_fused as _rows
from mtplx.kernels import launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY

CUT = "gdn_deferred_verify"

#: Current verify widths served by the single-launch kernel.
MIN_ROWS = 1
MAX_ROWS = 16

#: Maximum previous-round capture width (fits under Metal's 32 KiB TG limit even at S=16).
MAX_PREV = 24

#: Output gate nonlinearities served by this module.
SUPPORTED_GATE_TYPES = ("sigmoid", "silu")

#: Contexts supported for output-gate lookup tables.
CONTEXTS = (COMPILED, EAGER_VERIFY)

#: Threadgroup layouts tried in order (1 threadgroup per value head).
THREAD_LAYOUTS = (512, 256, 1024)
THREADS = THREAD_LAYOUTS[0]

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
_HD = 128
_WIDE_S_THRESHOLD = 6
_PROBE_GEOMETRIES = ((32, 16, 128), (48, 16, 128))


class DeferredGDNCapture(NamedTuple):
    """Captured rows from a verify round needed to defer its commit to the next round.

    Shapes are ``[1, W, ...]`` when batched or ``[W, ...]`` when unbatched:
    - ``qkv``: pre-conv projection slice ``[..., W, C]`` (any row stride)
    - ``k``: post-conv/silu/l2norm keys ``[..., W, HK, HD]`` (or ``[..., W, QK]``)
    - ``v``: post-conv/silu values ``[..., W, HV, HD]`` (or ``[..., W, HV*HD]``)
    - ``a``: pre-decay gate slice ``[..., W, HV]`` (any row stride)
    - ``b``: pre-beta gate slice ``[..., W, HV]`` (any row stride)
    """

    qkv: mx.array
    k: mx.array
    v: mx.array
    a: mx.array
    b: mx.array


class DeferredGDNPackedCapture(NamedTuple):
    """Zero-copy packed capture for fused GDN input projections.

    Replaces the three separate ``(qkv, a, b)`` capture buffers with the single
    contiguous fused projection ``proj`` (layout ``qkv | z | b | a``, matching
    ``_fuse_gdn_in_proj_sanitize``), eliminating all ``mx.contiguous`` copies
    and cutting capture buffers per GDN layer from 5 to 3.

    Shapes are ``[1, W, ...]`` when batched or ``[W, ...]`` when unbatched:
    - ``proj``: fused input projection ``[..., W, C + V_DIM + 2*HV]`` (any row stride)
    - ``k``: post-conv/silu/l2norm keys ``[..., W, HK, HD]`` (or ``[..., W, QK]``)
    - ``v``: post-conv/silu values ``[..., W, HV, HD]`` (or ``[..., W, HV*HD]``)
    """

    proj: mx.array
    k: mx.array
    v: mx.array


class CommittedGDNState(NamedTuple):
    """Materialized committed ``(conv_state, delta_state)`` returned by ``flush_deferred_state``."""

    conv_state: mx.array
    delta_state: mx.array


class DeferredGDNVerifyOutput(NamedTuple):
    """Output of ``deferred_gdn_verify_step(..., emit_spec_state=False)``."""

    y: mx.array
    committed_conv_state: mx.array
    committed_state: mx.array
    capture: DeferredGDNCapture | DeferredGDNPackedCapture


class DeferredGDNVerifySpecOutput(NamedTuple):
    """Output of ``deferred_gdn_verify_step(..., emit_spec_state=True)``."""

    y: mx.array
    committed_conv_state: mx.array
    committed_state: mx.array
    capture: DeferredGDNCapture | DeferredGDNPackedCapture
    spec_conv_state: mx.array
    spec_state: mx.array


def geometry_supported(hv: int, hk: int, hd: int) -> bool:
    """Whether ``(hv, hk, hd)`` is served (``hd == 128``, ``hv > 0``, ``hk > 0``, ``hv % hk == 0``)."""

    return _rows.geometry_supported(hv, hk, hd)


def _dims(hv: int, hk: int, hd: int) -> tuple[int, int, int, int, int, int]:
    return _rows._dims(hv, hk, hd)


def packed_proj_width(hv: int, hk: int, hd: int = _HD) -> int:
    """Total width ``C + V_DIM + 2*HV`` of a fused GDN input projection (``qkv | z | b | a``)."""

    hv_i, _hk_i, _hd_i, _qk, v_dim, c = _dims(hv, hk, hd)
    return c + v_dim + 2 * hv_i


def split_cur_proj(
    cur_proj: mx.array,
    *,
    hv: int,
    hk: int,
    hd: int = _HD,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Split a fused GDN input projection ``[..., S, C + V_DIM + 2*HV]`` (layout ``qkv | z | b | a``)
    into zero-copy column views ``(qkv, z, a, b)``."""

    hv_i, _hk_i, _hd_i, _qk, v_dim, c = _dims(hv, hk, hd)
    expected = c + v_dim + 2 * hv_i
    if int(cur_proj.shape[-1]) != expected:
        raise ValueError(
            f"cur_proj last dim {int(cur_proj.shape[-1])} != expected {expected} "
            f"(hv={hv_i}, hk={_hk_i}, hd={_hd_i})"
        )
    z_end = c + v_dim
    b_end = z_end + hv_i
    return (
        cur_proj[..., :c],
        cur_proj[..., c:z_end],
        cur_proj[..., b_end:],
        cur_proj[..., z_end:b_end],
    )


def empty_capture(
    prev_max: int,
    *,
    hv: int,
    hk: int,
    hd: int = _HD,
    dtype: Optional[mx.Dtype] = None,
    batched: bool = True,
) -> DeferredGDNCapture:
    """Zero-initialized static-shape capture for the first round (when ``prev_keep == 0``)."""

    if dtype is None:
        from mtplx.kernels import gdn_conv_norm

        dtype = gdn_conv_norm.default_gdn_probe_dtype()
    prev_max_i = int(prev_max)
    if prev_max_i < 0 or prev_max_i > MAX_PREV:
        raise ValueError(f"prev_max must be in 0..{MAX_PREV}, got {prev_max_i}")
    hv_i, hk_i, hd_i, _qk, _v_dim, c = _dims(hv, hk, hd)
    prefix = (1, prev_max_i) if batched else (prev_max_i,)
    return DeferredGDNCapture(
        qkv=mx.zeros((*prefix, c), dtype=dtype),
        k=mx.zeros((*prefix, hk_i, hd_i), dtype=dtype),
        v=mx.zeros((*prefix, hv_i, hd_i), dtype=dtype),
        a=mx.zeros((*prefix, hv_i), dtype=dtype),
        b=mx.zeros((*prefix, hv_i), dtype=dtype),
    )


def empty_packed_capture(
    prev_max: int,
    *,
    hv: int,
    hk: int,
    hd: int = _HD,
    dtype: Optional[mx.Dtype] = None,
    batched: bool = True,
) -> DeferredGDNPackedCapture:
    """Zero-initialized static-shape packed capture ``(proj, k, v)`` for ``prev_keep == 0``."""

    if dtype is None:
        from mtplx.kernels import gdn_conv_norm

        dtype = gdn_conv_norm.default_gdn_probe_dtype()
    prev_max_i = int(prev_max)
    if prev_max_i < 0 or prev_max_i > MAX_PREV:
        raise ValueError(f"prev_max must be in 0..{MAX_PREV}, got {prev_max_i}")
    hv_i, hk_i, hd_i, _qk, v_dim, c = _dims(hv, hk, hd)
    total_proj = c + v_dim + 2 * hv_i
    prefix = (1, prev_max_i) if batched else (prev_max_i,)
    return DeferredGDNPackedCapture(
        proj=mx.zeros((*prefix, total_proj), dtype=dtype),
        k=mx.zeros((*prefix, hk_i, hd_i), dtype=dtype),
        v=mx.zeros((*prefix, hv_i, hd_i), dtype=dtype),
    )


def _is_packed_capture(prev_capture: object) -> bool:
    if isinstance(prev_capture, DeferredGDNPackedCapture):
        return True
    if isinstance(prev_capture, DeferredGDNCapture):
        return False
    if isinstance(prev_capture, tuple):
        if len(prev_capture) == 3:
            return True
        if len(prev_capture) == 5:
            return False
    raise ValueError(
        "prev_capture must be DeferredGDNPackedCapture / 3-tuple (proj, k, v) "
        "or DeferredGDNCapture / 5-tuple (qkv, k, v, a, b)"
    )


def pad_capture(
    capture: (
        DeferredGDNPackedCapture
        | DeferredGDNCapture
        | tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
    ),
    prev_max: int,
) -> DeferredGDNPackedCapture | DeferredGDNCapture:
    """Pad (or pass through) captured rows along the sequence axis to static width ``prev_max``.

    Supports both packed 3-tensor ``DeferredGDNPackedCapture`` and legacy
    5-tensor ``DeferredGDNCapture``.  When the capture already has sequence
    length ``prev_max``, returns it with zero copies.  Useful when verify width
    varies across rounds (e.g. copy windows) while keeping a fixed compiled
    ``PREV_MAX`` input shape.
    """

    prev_max_i = int(prev_max)
    if prev_max_i < 1 or prev_max_i > MAX_PREV:
        raise ValueError(f"prev_max must be in 1..{MAX_PREV}, got {prev_max_i}")
    packed = _is_packed_capture(capture)
    if packed:
        cap_p = capture if isinstance(capture, DeferredGDNPackedCapture) else DeferredGDNPackedCapture(*capture)
        batched = cap_p.proj.ndim == 3
        seq_axis = 1 if batched else 0
        cur_len = int(cap_p.proj.shape[seq_axis])
        if cur_len == prev_max_i:
            return cap_p
        if cur_len > prev_max_i:
            raise ValueError(f"capture length {cur_len} exceeds target prev_max={prev_max_i}")
        pad_n = prev_max_i - cur_len

        def _pad_one_p(arr: mx.array) -> mx.array:
            pad_width = [(0, 0)] * arr.ndim
            pad_width[seq_axis] = (0, pad_n)
            return mx.pad(arr, pad_width)

        return DeferredGDNPackedCapture(
            proj=_pad_one_p(cap_p.proj),
            k=_pad_one_p(cap_p.k),
            v=_pad_one_p(cap_p.v),
        )

    cap = capture if isinstance(capture, DeferredGDNCapture) else DeferredGDNCapture(*capture)
    batched = cap.qkv.ndim == 3
    seq_axis = 1 if batched else 0
    cur_len = int(cap.qkv.shape[seq_axis])
    if cur_len == prev_max_i:
        return cap
    if cur_len > prev_max_i:
        raise ValueError(f"capture length {cur_len} exceeds target prev_max={prev_max_i}")
    pad_n = prev_max_i - cur_len

    def _pad_one(arr: mx.array) -> mx.array:
        pad_width = [(0, 0)] * arr.ndim
        pad_width[seq_axis] = (0, pad_n)
        return mx.pad(arr, pad_width)

    return DeferredGDNCapture(
        qkv=_pad_one(cap.qkv),
        k=_pad_one(cap.k),
        v=_pad_one(cap.v),
        a=_pad_one(cap.a),
        b=_pad_one(cap.b),
    )


# ---------------------------------------------------------------------------
# Output-gate & packed beta/gate lookup tables
# ---------------------------------------------------------------------------


def _silu_gate_times(gate: mx.array, value: mx.array) -> mx.array:
    # Float32 half of SiLURMSNormGated before its final cast.
    return nn.silu(gate.astype(mx.float32)) * value.astype(mx.float32)


@lru_cache(maxsize=16)
def output_gate_table(
    dtype: mx.Dtype,
    context: str,
    output_gate_type: str = "sigmoid",
) -> mx.array:
    """``gate_fn(float32(z))`` at every 16-bit ``z`` for ``sigmoid`` or ``silu``, as ``context`` lowers it."""

    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype {dtype} (expected bfloat16 or float16)")
    if context not in CONTEXTS:
        raise ValueError(f"unsupported context {context!r} (expected one of {CONTEXTS})")
    if output_gate_type == "sigmoid":
        return _rows.gate_table(dtype, context)
    if output_gate_type != "silu":
        raise ValueError(
            f"unsupported output_gate_type {output_gate_type!r} (expected one of {SUPPORTED_GATE_TYPES})"
        )
    values = _rows._all_inputs(dtype)
    if context == COMPILED:
        table = mx.compile(_silu_gate_times)(values, mx.ones((1 << 16,), dtype=dtype))
    else:
        table = nn.silu(values.astype(mx.float32))
    mx.eval(table)
    return table


@lru_cache(maxsize=16)
def gate_tables(
    dtype: mx.Dtype,
    context: str,
    output_gate_type: str = "sigmoid",
) -> mx.array:
    """Packed ``[2, 65536]`` float32 table: row 0 = standalone beta sigmoid, row 1 = output gate.

    Packing both 16-bit tables into one constant array saves a Metal buffer
    binding slot and widens ``beta_table`` from ``T`` to ``float32`` once
    (bit-identical to ``(float)beta_table[bits]`` inside the kernel).
    """

    beta_f32 = _rows.beta_table(dtype).astype(mx.float32)
    out_gate = output_gate_table(dtype, context, output_gate_type)
    packed = mx.stack([beta_f32, out_gate], axis=0)
    mx.eval(packed)
    return packed


def warm_tables(
    dtypes: Optional[tuple[mx.Dtype, ...]] = None,
    contexts: tuple[str, ...] = CONTEXTS,
    gate_types: tuple[str, ...] = SUPPORTED_GATE_TYPES,
) -> None:
    """Build and cache lookup tables outside any ``mx.compile`` trace."""

    if dtypes is None:
        from mtplx.kernels import gdn_conv_norm

        dtypes = gdn_conv_norm.gdn_probe_dtypes()
    for dtype in dtypes:
        _rows.beta_table(dtype)
        for context in contexts:
            for gate_type in gate_types:
                gate_tables(dtype, context, gate_type)


# ---------------------------------------------------------------------------
# Standalone conv-state deferred commit helper (static-shape, mx.compile-safe)
# ---------------------------------------------------------------------------


def commit_conv_state(
    base_conv_state: mx.array,
    prev_qkv: mx.array,
    prev_keep: mx.array | int,
) -> mx.array:
    """Committed 3-row conv tail after accepting ``prev_keep`` rows from ``prev_qkv``.

    Bit-identical to ``mx.concatenate([base_conv_state, prev_qkv[:, :keep]], axis=1)[:, -3:, :]``,
    while keeping static output shape ``[1, 3, C]`` (or ``[3, C]``) when ``prev_keep``
    is an ``int32`` scalar array inside ``mx.compile``.
    """

    if base_conv_state.ndim not in (2, 3):
        raise ValueError(f"base_conv_state must be 2D or 3D, got shape {tuple(base_conv_state.shape)}")
    batched = base_conv_state.ndim == 3
    if batched and int(base_conv_state.shape[0]) != 1:
        raise ValueError(f"only batch size 1 is supported, got {tuple(base_conv_state.shape)}")
    conv = base_conv_state if batched else base_conv_state[None, ...]
    if int(conv.shape[1]) != 3:
        raise ValueError(f"expected 3 conv state rows (kernel size 4), got {tuple(base_conv_state.shape)}")
    if prev_qkv.ndim == 3:
        if int(prev_qkv.shape[0]) != 1:
            raise ValueError(f"only batch size 1 is supported for prev_qkv, got {tuple(prev_qkv.shape)}")
        qkv = prev_qkv
    elif prev_qkv.ndim == 2:
        qkv = prev_qkv[None, ...]
    else:
        raise ValueError(f"prev_qkv must be 2D or 3D, got shape {tuple(prev_qkv.shape)}")
    if int(qkv.shape[2]) != int(conv.shape[2]):
        raise ValueError(f"channel mismatch: conv={tuple(conv.shape)}, prev_qkv={tuple(qkv.shape)}")

    prev_max = int(qkv.shape[1])
    if prev_max == 0:
        return base_conv_state
    stream = mx.concatenate([conv, qkv], axis=1)  # [1, 3 + prev_max, C]
    if isinstance(prev_keep, mx.array):
        if prev_keep.size != 1:
            raise ValueError(f"prev_keep must have 1 element, got shape {tuple(prev_keep.shape)}")
        pk = mx.clip(prev_keep.reshape(1).astype(mx.int32), 0, prev_max)
        offsets = mx.arange(3, dtype=mx.int32) + pk
        out = mx.take(stream, offsets, axis=1)
    else:
        pk_i = max(0, min(int(prev_keep), prev_max))
        out = stream[:, pk_i : pk_i + 3, :]
    return out if batched else out.squeeze(0)


# ---------------------------------------------------------------------------
# Single-launch Metal kernel: Step A (deferred commit) + Step B + Step C (verify)
# ---------------------------------------------------------------------------

_PACKED_PREV_PREAMBLE = r"""
    const size_t PPS = (size_t)prev_proj_strides[0];
    #define PREV_QKV_AT(r, c_idx) prev_proj[(size_t)(r) * PPS + (size_t)(c_idx)]
    #define PREV_B_AT(r, h_idx)   prev_proj[(size_t)(r) * PPS + (size_t)(C + V_DIM) + (size_t)(h_idx)]
    #define PREV_A_AT(r, h_idx)   prev_proj[(size_t)(r) * PPS + (size_t)(C + V_DIM + HV) + (size_t)(h_idx)]
"""

_SPLIT_PREV_PREAMBLE = r"""
    const size_t PXS = (size_t)prev_qkv_strides[0];
    const size_t PAS = (size_t)prev_a_strides[0];
    const size_t PBS = (size_t)prev_b_strides[0];
    #define PREV_QKV_AT(r, c_idx) prev_qkv[(size_t)(r) * PXS + (size_t)(c_idx)]
    #define PREV_B_AT(r, h_idx)   prev_b[(size_t)(r) * PBS + (size_t)(h_idx)]
    #define PREV_A_AT(r, h_idx)   prev_a[(size_t)(r) * PAS + (size_t)(h_idx)]
"""

_FUSED_PROJ_PREAMBLE = r"""
    const size_t PKS = (size_t)prev_k_strides[0];
    const size_t PVS = (size_t)prev_v_strides[0];
    const size_t CPS = (size_t)cur_proj_strides[0];
    #define CUR_QKV_AT(r, c_idx) cur_proj[(size_t)(r) * CPS + (size_t)(c_idx)]
    #define CUR_Z_AT(r, v_idx)   cur_proj[(size_t)(r) * CPS + (size_t)C + (size_t)(v_idx)]
    #define CUR_B_AT(r, h_idx)   cur_proj[(size_t)(r) * CPS + (size_t)(C + V_DIM) + (size_t)(h_idx)]
    #define CUR_A_AT(r, h_idx)   cur_proj[(size_t)(r) * CPS + (size_t)(C + V_DIM + HV) + (size_t)(h_idx)]
"""

_SEPARATE_PROJ_PREAMBLE = r"""
    const size_t PKS = (size_t)QK;
    const size_t PVS = (size_t)V_DIM;
    const size_t CXS = (size_t)cur_qkv_strides[0];
    const size_t CZS = (size_t)cur_z_strides[0];
    const size_t CAS = (size_t)cur_a_strides[0];
    const size_t CBS = (size_t)cur_b_strides[0];
    #define CUR_QKV_AT(r, c_idx) cur_qkv[(size_t)(r) * CXS + (size_t)(c_idx)]
    #define CUR_Z_AT(r, v_idx)   cur_z[(size_t)(r) * CZS + (size_t)(v_idx)]
    #define CUR_B_AT(r, h_idx)   cur_b[(size_t)(r) * CBS + (size_t)(h_idx)]
    #define CUR_A_AT(r, h_idx)   cur_a[(size_t)(r) * CAS + (size_t)(h_idx)]
"""

_SOURCE = r"""
    constexpr int NSG = THREADS / 32;
    constexpr int PBUF = PREV_MAX > 0 ? PREV_MAX : 1;
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;

    const size_t DS = (size_t)base_dstate_strides[0];
    const size_t SS = (size_t)base_conv_strides[0];
%(prev_preamble)s
%(proj_preamble)s

    const int pk_raw = prev_keep[0];
    const int pk = pk_raw < 0 ? 0 : (pk_raw > PREV_MAX ? PREV_MAX : pk_raw);

    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup T pkn[PBUF * HD];
    threadgroup T pvn[PBUF * HD];
    threadgroup float part[S * 8];
    threadgroup float decay[S];
    threadgroup float beta[S];
    threadgroup float pdecay[PBUF];
    threadgroup float pbeta[PBUF];

    // ---- Step A (conv) + Step C (conv + silu) over this head's 3*HD channels ----
    // When pk == 0, t in {0, 1, 2} is strictly < 3 so prev_qkv/prev_proj is never touched.
    #define PREV_CONV_STREAM(t, g) \
        ((t) < 3 ? base_conv[((size_t)(t) * (size_t)C + (size_t)(g)) * SS] \
                 : PREV_QKV_AT((t) - 3, g))

    float own[S];
    for (int s = 0; s < S; ++s) {
        own[s] = 0.0f;
    }
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const T c0 = PREV_CONV_STREAM(pk + 0, g);
        const T c1 = PREV_CONV_STREAM(pk + 1, g);
        const T c2 = PREV_CONV_STREAM(pk + 2, g);
        if (i >= 2u * (uint)HD || owner) {
#if !FUSED_PROJ && EMIT_SPEC_STATE
            conv_both[(size_t)0 * (size_t)C + (size_t)g] = c0;
            conv_both[(size_t)1 * (size_t)C + (size_t)g] = c1;
            conv_both[(size_t)2 * (size_t)C + (size_t)g] = c2;
#else
            committed_conv[(size_t)0 * (size_t)C + (size_t)g] = c0;
            committed_conv[(size_t)1 * (size_t)C + (size_t)g] = c1;
            committed_conv[(size_t)2 * (size_t)C + (size_t)g] = c2;
#endif
        }
        const float w0 = (float)cw[(size_t)g * 4u + 0u];
        const float w1 = (float)cw[(size_t)g * 4u + 1u];
        const float w2 = (float)cw[(size_t)g * 4u + 2u];
        const float w3 = (float)cw[(size_t)g * 4u + 3u];
        float x0 = (float)c0;
        float x1 = (float)c1;
        float x2 = (float)c2;
#if EMIT_SPEC_STATE
        T t0 = c0;
        T t1 = c1;
        T t2 = c2;
#endif
        for (int s = 0; s < S; ++s) {
            const T cur_val = CUR_QKV_AT(s, g);
            const float x3 = (float)cur_val;
            float acc = 0.0f;
            acc = metal::fma(w0, x0, acc);
            acc = metal::fma(w1, x1, acc);
            acc = metal::fma(w2, x2, acc);
            acc = metal::fma(w3, x3, acc);
            const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
            if (i >= 2u * (uint)HD) {
                const T v_val = (T)sv;
                vn[s * HD + (int)(i - 2u * (uint)HD)] = v_val;
#if !FUSED_PROJ && EMIT_SPEC_STATE
                yv_out[(size_t)(S + s) * (size_t)V_DIM + (size_t)(g - 2u * (uint)QK)] = v_val;
#else
                v_out[(size_t)s * (size_t)V_DIM + (size_t)(g - 2u * (uint)QK)] = v_val;
#endif
            } else {
                own[s] = sv;
            }
            x0 = x1;
            x1 = x2;
            x2 = x3;
#if EMIT_SPEC_STATE
            t0 = t1;
            t1 = t2;
            t2 = cur_val;
#endif
        }
#if EMIT_SPEC_STATE
        if (i >= 2u * (uint)HD || owner) {
#if !FUSED_PROJ
            conv_both[(size_t)3 * (size_t)C + (size_t)g] = t0;
            conv_both[(size_t)4 * (size_t)C + (size_t)g] = t1;
            conv_both[(size_t)5 * (size_t)C + (size_t)g] = t2;
#else
            spec_conv[(size_t)0 * (size_t)C + (size_t)g] = t0;
            spec_conv[(size_t)1 * (size_t)C + (size_t)g] = t1;
            spec_conv[(size_t)2 * (size_t)C + (size_t)g] = t2;
#endif
        }
#endif
    }
    #undef PREV_CONV_STREAM

    // q/k: simdgroups 0..3 hold the q head, 4..7 the k head, 32 channels each
    for (int s = 0; s < S; ++s) {
        const float p = simd_sum(own[s] * own[s]);
        if (lane == 0u && sg < 8u) {
            part[s * 8 + (int)sg] = p;
        }
    }
    // Current round gates: decay[0..S-1], beta[0..S-1]
    if (tid < (uint)S) {
        const T a = CUR_A_AT(tid, hv);
        const T b = CUR_B_AT(tid, hv);
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = tables[(size_t)as_type<ushort>(b)];
    }
    // Previous round gates and captured (k, v) prefix rows (skipped completely when pk == 0)
    if (pk > 0) {
        if (tid < (uint)pk) {
            const T pa = PREV_A_AT(tid, hv);
            const T pb = PREV_B_AT(tid, hv);
            pdecay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), pa, dt_bias[hv]);
            pbeta[tid] = tables[(size_t)as_type<ushort>(pb)];
        }
        const uint pk_hd = (uint)pk * (uint)HD;
        for (uint idx = tid; idx < pk_hd; idx += (uint)THREADS) {
            const uint p = idx / (uint)HD;
            const uint d = idx % (uint)HD;
            pkn[idx] = prev_k[(size_t)p * PKS + (size_t)hk * (size_t)HD + (size_t)d];
            pvn[idx] = prev_v[(size_t)p * PVS + (size_t)hv * (size_t)HD + (size_t)d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- per-head L2-norm of current q and k ----
    if (tid < 2u * (uint)HD) {
        const uint h0 = (sg / 4u) * 4u;
        for (int s = 0; s < S; ++s) {
            float ssum = 0.0f;
            for (uint hsg = 0u; hsg < 4u; ++hsg) {
                ssum = metal::fma(1.0f, part[s * 8 + (int)(h0 + hsg)], ssum);
            }
            const float inv = metal::precise::rsqrt(ssum + 1e-6f);
            const float normed = own[s] * inv;
            if (tid < (uint)HD) {
                const T value = (T)(normed * inv_scale);
                qn[s * HD + (int)tid] = value;
            } else {
                const T value = (T)normed;
                const uint d = tid - (uint)HD;
                kn[s * HD + (int)d] = value;
                if (owner) {
                    k_out[(size_t)s * (size_t)QK + (size_t)hk * (size_t)HD + (size_t)d] = value;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Fused Step A (commit prev) -> Step B (store committed) -> Step C (verify cur) ----
    // A simdgroup owns state rows sg, sg + NSG, ... processed DV_UNROLL (2) rows at a time
    // to pipeline simd_sum reductions and reuse key/query vectors across rows; a lane owns
    // 4 consecutive key columns.
    constexpr int DV_UNROLL = 2;
#if !WIDE_S
    float kr[S][4];
    float qr[S][4];
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = static_cast<float>(kn[t * HD + 4 * (int)lane + i]);
            qr[t][i] = static_cast<float>(qn[t * HD + 4 * (int)lane + i]);
        }
    }
#endif

    const bool vec4_load = (DS == 1u) && (sizeof(StT) == 4u) && (((size_t)base_dstate & 15u) == 0u);
    const bool vec4_store = (sizeof(StT) == 4u) && (((size_t)committed_dstate & 15u) == 0u);
#if EMIT_SPEC_STATE
    const bool vec4_spec_store = (sizeof(StT) == 4u) && (((size_t)spec_dstate & 15u) == 0u);
#endif

    for (uint dv_base = sg; dv_base < (uint)HD; dv_base += (uint)(DV_UNROLL * NSG)) {
        float st[DV_UNROLL][4];
        size_t srows[DV_UNROLL];
        for (int u = 0; u < DV_UNROLL; ++u) {
            const uint dv = dv_base + (uint)(u * NSG);
            const size_t srow = ((size_t)hv * (size_t)HD + (size_t)dv) * (size_t)HD + 4u * (size_t)lane;
            srows[u] = srow;
            if (vec4_load) {
                const float4 v4 = *(const device float4*)((const device float*)base_dstate + srow);
                st[u][0] = v4.x;
                st[u][1] = v4.y;
                st[u][2] = v4.z;
                st[u][3] = v4.w;
            } else {
                const auto drow = base_dstate + srow * DS;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = static_cast<float>(drow[(size_t)i * DS]);
                }
            }
        }

        // Step A: replay previous round's accepted prefix [0 .. pk - 1] in registers
        for (int p = 0; p < pk; ++p) {
            const float g_p = pdecay[p];
            const float b_p = pbeta[p];
            float pk4[4];
            for (int i = 0; i < 4; ++i) {
                pk4[i] = static_cast<float>(pkn[p * HD + 4 * (int)lane + i]);
            }
            float kv[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] * g_p;
                    kv_mem += st[u][i] * pk4[i];
                }
                kv[u] = kv_mem;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                kv[u] = simd_sum(kv[u]);
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                const uint dv = dv_base + (uint)(u * NSG);
                const float delta = (static_cast<float>(pvn[p * HD + (int)dv]) - kv[u]) * b_p;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] + pk4[i] * delta;
                }
            }
        }

        // Step B: write committed state ONCE to DRAM
        for (int u = 0; u < DV_UNROLL; ++u) {
            if (vec4_store) {
                *(device float4*)((device float*)committed_dstate + srows[u]) =
                    float4(st[u][0], st[u][1], st[u][2], st[u][3]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    const StT committed_v = static_cast<StT>(st[u][i]);
                    committed_dstate[srows[u] + (size_t)i] = committed_v;
                    st[u][i] = static_cast<float>(committed_v);
                }
            }
        }

        // Step C: speculatively verify current round's S rows directly from registers
#if WIDE_S
        #pragma clang loop unroll(disable)
#endif
        for (int t = 0; t < S; ++t) {
            const float g_t = decay[t];
            const float b_t = beta[t];
#if WIDE_S
            float k4[4];
            for (int i = 0; i < 4; ++i) {
                k4[i] = static_cast<float>(kn[t * HD + 4 * (int)lane + i]);
            }
#endif
            float kv[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[u][i] = st[u][i] * g_t;
#if WIDE_S
                    kv_mem += st[u][i] * k4[i];
#else
                    kv_mem += st[u][i] * kr[t][i];
#endif
                }
                kv[u] = kv_mem;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                kv[u] = simd_sum(kv[u]);
            }
#if WIDE_S
            float q4[4];
            for (int i = 0; i < 4; ++i) {
                q4[i] = static_cast<float>(qn[t * HD + 4 * (int)lane + i]);
            }
#endif
            float outs[DV_UNROLL];
            for (int u = 0; u < DV_UNROLL; ++u) {
                const uint dv = dv_base + (uint)(u * NSG);
                const float delta = (static_cast<float>(vn[t * HD + (int)dv]) - kv[u]) * b_t;
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
#if WIDE_S
                    st[u][i] = st[u][i] + k4[i] * delta;
                    out += st[u][i] * q4[i];
#else
                    st[u][i] = st[u][i] + kr[t][i] * delta;
                    out += st[u][i] * qr[t][i];
#endif
                }
                outs[u] = out;
            }
            for (int u = 0; u < DV_UNROLL; ++u) {
                outs[u] = simd_sum(outs[u]);
            }
            if (lane == 0u) {
                for (int u = 0; u < DV_UNROLL; ++u) {
                    const uint dv = dv_base + (uint)(u * NSG);
                    outv[t * HD + (int)dv] = static_cast<T>(outs[u]);
                }
            }
        }
#if EMIT_SPEC_STATE
        for (int u = 0; u < DV_UNROLL; ++u) {
            if (vec4_spec_store) {
                *(device float4*)((device float*)spec_dstate + srows[u]) =
                    float4(st[u][0], st[u][1], st[u][2], st[u][3]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    spec_dstate[srows[u] + (size_t)i] = static_cast<StT>(st[u][i]);
                }
            }
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- RMS norm of each row's 128 outputs and output gate (sigmoid or silu) ----
    for (uint row = sg; row < (uint)S; row += (uint)NSG) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = outv[row * (uint)HD + 4u * lane + i];
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(
            metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = CUR_Z_AT(row, hv * (uint)HD + e);
            const float gate = tables[65536u + (size_t)as_type<ushort>(z)];
            const T yval = (T)(gate * float(normed));
#if !FUSED_PROJ && EMIT_SPEC_STATE
            yv_out[(size_t)row * (size_t)V_DIM + (size_t)hv * (size_t)HD + (size_t)e] = yval;
#else
            y[(size_t)row * (size_t)V_DIM + (size_t)hv * (size_t)HD + (size_t)e] = yval;
#endif
        }
    }
    #undef PREV_QKV_AT
    #undef PREV_B_AT
    #undef PREV_A_AT
    #undef CUR_QKV_AT
    #undef CUR_Z_AT
    #undef CUR_B_AT
    #undef CUR_A_AT
"""


@lru_cache(maxsize=None)
def _kernel(
    eps: float,
    threads: int,
    hv: int,
    hk: int,
    hd: int,
    *,
    prev_packed: bool,
    fused_proj: bool,
    emit_spec_state: bool,
    wide_s: bool,
):
    if int(threads) not in (256, 512, 1024):
        raise ValueError(f"unsupported threads={threads} (expected one of 256, 512, 1024)")
    ops, why = _rows._library_ops()
    if ops is None:
        raise RuntimeError(why)
    hv_i, hk_i, hd_i, qk, v_dim, c = _dims(hv, hk, hd)
    hv_per_hk = hv_i // hk_i
    mode_tag = (
        ("pp" if prev_packed else "ps")
        + "_"
        + ("fp" if fused_proj else "sp")
        + ("_spec" if emit_spec_state else "")
        + ("_w" if wide_s else "")
    )
    header = (
        ops
        + _rows._DECAY
        + f"constant constexpr float NORM_EPS = {_rows._eps_literal(eps)};\n"
        + f"constant constexpr int THREADS = {int(threads)};\n"
        + f"constant constexpr int C = {c};\n"
        + f"constant constexpr int QK = {qk};\n"
        + f"constant constexpr int V_DIM = {v_dim};\n"
        + f"constant constexpr int HD = {hd_i};\n"
        + f"constant constexpr int HV = {hv_i};\n"
        + f"constant constexpr int HV_PER_HK = {hv_per_hk};\n"
        + f"#define PREV_PACKED {1 if prev_packed else 0}\n"
        + f"#define FUSED_PROJ {1 if fused_proj else 0}\n"
        + f"#define EMIT_SPEC_STATE {1 if emit_spec_state else 0}\n"
        + f"#define WIDE_S {1 if wide_s else 0}\n"
    )
    prev_inputs = (
        ["prev_proj", "prev_k", "prev_v"]
        if prev_packed
        else ["prev_qkv", "prev_k", "prev_v", "prev_a", "prev_b"]
    )
    cur_inputs = ["cur_proj"] if fused_proj else ["cur_qkv", "cur_z", "cur_a", "cur_b"]
    input_names = [
        "base_dstate",
        "base_conv",
        *prev_inputs,
        "prev_keep",
        *cur_inputs,
        "cw",
        "A_log",
        "dt_bias",
        "norm_w",
        "tables",
    ]
    if fused_proj:
        output_names = (
            ["y", "committed_conv", "committed_dstate", "k_out", "v_out", "spec_conv", "spec_dstate"]
            if emit_spec_state
            else ["y", "committed_conv", "committed_dstate", "k_out", "v_out"]
        )
    else:
        output_names = (
            ["yv_out", "conv_both", "committed_dstate", "spec_dstate", "k_out"]
            if emit_spec_state
            else ["y", "committed_conv", "committed_dstate", "k_out", "v_out"]
        )
    source = _SOURCE.replace(
        "%(prev_preamble)s",
        _PACKED_PREV_PREAMBLE if prev_packed else _SPLIT_PREV_PREAMBLE,
        1,
    ).replace(
        "%(proj_preamble)s",
        _FUSED_PROJ_PREAMBLE if fused_proj else _SEPARATE_PROJ_PREAMBLE,
        1,
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_deferred_verify_t{int(threads)}_hv{hv_i}_hk{hk_i}_{mode_tag}",
        input_names=input_names,
        output_names=output_names,
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=4)
def _serving_threads_for(dtype: mx.Dtype) -> int:
    hv, hk, hd = 32, 16, _HD
    _hv, _hk, _hd, _qk, v_dim, c = _dims(hv, hk, hd)
    cap = empty_packed_capture(4, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    for threads in THREAD_LAYOUTS:
        try:
            out = deferred_gdn_verify_step(
                mx.zeros((1, hv, hd, hd), dtype=mx.float32),
                mx.zeros((1, 3, c), dtype=dtype),
                cap,
                mx.array([0], dtype=mx.int32),
                cur_proj=mx.zeros((1, 2, c + v_dim + 2 * hv), dtype=dtype),
                conv_w=mx.zeros((c, 4), dtype=dtype),
                A_log=mx.zeros((hv,), dtype=mx.float32),
                dt_bias=mx.zeros((hv,), dtype=dtype),
                norm_w=mx.ones((hd,), dtype=dtype),
                eps=1e-6,
                output_gate_type="sigmoid",
                context=EAGER_VERIFY,
                threads=threads,
            )
            mx.eval(out.y, out.committed_conv_state, out.committed_state)
            return threads
        except Exception:  # noqa: BLE001 - try the next narrower threadgroup layout
            continue
    return 0


def serving_threads(dtype: Optional[mx.Dtype] = None) -> int:
    """The first layout of ``THREAD_LAYOUTS`` this GPU dispatches (0 when none does)."""
    from mtplx.kernels import gdn_conv_norm

    return _serving_threads_for(gdn_conv_norm.default_gdn_probe_dtype(dtype))


serving_threads.cache_clear = _serving_threads_for.cache_clear  # type: ignore[attr-defined]
serving_threads.cache_info = _serving_threads_for.cache_info  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Normalization helpers & public launch entry points
# ---------------------------------------------------------------------------


def _as_2d_rows(arr: mx.array, expected_cols: int, name: str) -> tuple[mx.array, bool]:
    if arr.ndim == 3:
        if int(arr.shape[0]) != 1:
            raise ValueError(f"{name} batch size must be 1, got shape {tuple(arr.shape)}")
        if int(arr.shape[2]) != expected_cols:
            raise ValueError(f"{name} width {int(arr.shape[2])} != expected {expected_cols}")
        return arr.squeeze(0), True
    if arr.ndim == 2:
        if int(arr.shape[1]) != expected_cols:
            raise ValueError(f"{name} width {int(arr.shape[1])} != expected {expected_cols}")
        return arr, False
    raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(arr.shape)}")


def _as_2d_head_rows(arr: mx.array, heads: int, hd: int, name: str) -> mx.array:
    cols = heads * hd
    if arr.ndim == 4:
        if int(arr.shape[0]) != 1 or int(arr.shape[2]) != heads or int(arr.shape[3]) != hd:
            raise ValueError(f"{name} expected [1, W, {heads}, {hd}], got {tuple(arr.shape)}")
        return arr.reshape(int(arr.shape[1]), cols)
    if arr.ndim == 3:
        if int(arr.shape[0]) == 1 and int(arr.shape[2]) == cols:
            return arr.squeeze(0)
        if int(arr.shape[1]) == heads and int(arr.shape[2]) == hd:
            return arr.reshape(int(arr.shape[0]), cols)
        raise ValueError(
            f"{name} expected [1, W, {cols}] or [W, {heads}, {hd}], got {tuple(arr.shape)}"
        )
    if arr.ndim == 2:
        if int(arr.shape[1]) != cols:
            raise ValueError(f"{name} expected [W, {cols}], got {tuple(arr.shape)}")
        return arr
    raise ValueError(f"{name} has unsupported rank {arr.ndim}: shape {tuple(arr.shape)}")


def _normalize_prev_keep(prev_keep: mx.array | int) -> mx.array:
    if isinstance(prev_keep, mx.array):
        if prev_keep.size != 1:
            raise ValueError(f"prev_keep must have 1 element, got shape {tuple(prev_keep.shape)}")
        if prev_keep.dtype == mx.int32:
            return prev_keep.reshape(1)
        if prev_keep.dtype in (mx.int8, mx.int16, mx.int64, mx.uint8, mx.uint16, mx.uint32, mx.uint64):
            return prev_keep.reshape(1).astype(mx.int32)
        raise ValueError(f"prev_keep must have an integer dtype, got {prev_keep.dtype}")
    return mx.array([int(prev_keep)], dtype=mx.int32)


def _unpack_capture(
    prev_capture: DeferredGDNCapture | tuple[mx.array, mx.array, mx.array, mx.array, mx.array],
    *,
    hv: int,
    hk: int,
    hd: int,
    qk: int,
    v_dim: int,
    c: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, int]:
    cap = prev_capture if isinstance(prev_capture, DeferredGDNCapture) else DeferredGDNCapture(*prev_capture)
    pqkv, _ = _as_2d_rows(cap.qkv, c, "prev_capture.qkv")
    pk = _as_2d_head_rows(cap.k, hk, hd, "prev_capture.k")
    pv = _as_2d_head_rows(cap.v, hv, hd, "prev_capture.v")
    pa, _ = _as_2d_rows(cap.a, hv, "prev_capture.a")
    pb, _ = _as_2d_rows(cap.b, hv, "prev_capture.b")
    prev_max = int(pqkv.shape[0])
    if any(int(t.shape[0]) != prev_max for t in (pk, pv, pa, pb)):
        raise ValueError(
            "prev_capture row counts disagree: "
            f"qkv={pqkv.shape}, k={pk.shape}, v={pv.shape}, a={pa.shape}, b={pb.shape}"
        )
    if prev_max > MAX_PREV:
        raise ValueError(f"prev_max={prev_max} exceeds MAX_PREV={MAX_PREV}")
    return pqkv, pk, pv, pa, pb, prev_max


def _unpack_packed_capture(
    prev_capture: DeferredGDNPackedCapture | tuple[mx.array, mx.array, mx.array],
    *,
    hv: int,
    hk: int,
    hd: int,
    qk: int,
    v_dim: int,
    c: int,
) -> tuple[mx.array, mx.array, mx.array, int]:
    cap = (
        prev_capture
        if isinstance(prev_capture, DeferredGDNPackedCapture)
        else DeferredGDNPackedCapture(*prev_capture)
    )
    total_proj = c + v_dim + 2 * hv
    pproj, _ = _as_2d_rows(cap.proj, total_proj, "prev_capture.proj")
    pk = _as_2d_head_rows(cap.k, hk, hd, "prev_capture.k")
    pv = _as_2d_head_rows(cap.v, hv, hd, "prev_capture.v")
    prev_max = int(pproj.shape[0])
    if int(pk.shape[0]) != prev_max or int(pv.shape[0]) != prev_max:
        raise ValueError(
            "prev_capture row counts disagree: "
            f"proj={pproj.shape}, k={pk.shape}, v={pv.shape}"
        )
    if prev_max > MAX_PREV:
        raise ValueError(f"prev_max={prev_max} exceeds MAX_PREV={MAX_PREV}")
    return pproj, pk, pv, prev_max


def deferred_gdn_verify_step(
    base_state: mx.array,
    base_conv_state: mx.array,
    prev_capture: (
        DeferredGDNPackedCapture
        | DeferredGDNCapture
        | tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
    ),
    prev_keep: mx.array | int,
    *,
    cur_proj: Optional[mx.array] = None,
    cur_qkv: Optional[mx.array] = None,
    cur_z: Optional[mx.array] = None,
    cur_a: Optional[mx.array] = None,
    cur_b: Optional[mx.array] = None,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    norm_w: mx.array,
    eps: float = 1e-6,
    output_gate_type: str = "sigmoid",
    context: str = COMPILED,
    emit_spec_state: bool = False,
    threads: Optional[int] = None,
    packed_capture: Optional[bool] = None,
) -> DeferredGDNVerifyOutput | DeferredGDNVerifySpecOutput:
    """Single-launch deferred-commit GDN verify step.

    Accepts either fused ``cur_proj`` (shape ``[1, S, C + V_DIM + 2*HV]`` or
    ``[S, C + V_DIM + 2*HV]``, layout ``qkv | z | b | a``) OR separate
    ``(cur_qkv, cur_z, cur_a, cur_b)``, and either packed 3-tensor
    ``prev_capture = (prev_proj, prev_k, prev_v)`` (zero-copy!) OR legacy
    5-tensor ``(prev_qkv, prev_k, prev_v, prev_a, prev_b)``.

    When ``prev_capture`` is packed and ``cur_proj`` is supplied (or
    ``packed_capture=True``), the kernel reads both previous and current
    projections directly by row stride and returns ``cur_proj`` itself in a
    3-tensor ``DeferredGDNPackedCapture`` with zero ``mx.contiguous`` copies
    and zero ``mx.split`` slices.

    ``prev_keep`` should be an ``mx.array([k], dtype=mx.int32)`` scalar so one
    compiled graph / native replay serves every ``0 <= k <= PREV_MAX`` without
    retracing.  When ``prev_keep == 0``, zero replay iterations execute and
    ``prev_capture`` is not read.

    Returns ``DeferredGDNVerifyOutput(y, committed_conv_state, committed_state, capture)``
    when ``emit_spec_state=False`` (default), or
    ``DeferredGDNVerifySpecOutput(..., spec_conv_state, spec_state)`` when
    ``emit_spec_state=True``.
    """

    # Validate geometry from base_state, base_conv_state, and norm_w.
    if base_state.ndim == 4:
        if int(base_state.shape[0]) != 1:
            raise ValueError(f"base_state batch size must be 1, got {tuple(base_state.shape)}")
        batched = True
        hv, hd_v, hd_k = int(base_state.shape[1]), int(base_state.shape[2]), int(base_state.shape[3])
    elif base_state.ndim == 3:
        batched = False
        hv, hd_v, hd_k = int(base_state.shape[0]), int(base_state.shape[1]), int(base_state.shape[2])
    else:
        raise ValueError(f"base_state must be 3D or 4D, got shape {tuple(base_state.shape)}")
    if hd_v != hd_k or hd_v != int(norm_w.shape[-1]):
        raise ValueError(f"head_dim mismatch: base_state={tuple(base_state.shape)}, norm_w={tuple(norm_w.shape)}")

    if base_conv_state.ndim == 3:
        if int(base_conv_state.shape[0]) != 1 or int(base_conv_state.shape[1]) != 3:
            raise ValueError(f"base_conv_state expected [1, 3, C], got {tuple(base_conv_state.shape)}")
        c = int(base_conv_state.shape[2])
    elif base_conv_state.ndim == 2:
        if int(base_conv_state.shape[0]) != 3:
            raise ValueError(f"base_conv_state expected [3, C], got {tuple(base_conv_state.shape)}")
        c = int(base_conv_state.shape[1])
    else:
        raise ValueError(f"base_conv_state must be 2D or 3D, got shape {tuple(base_conv_state.shape)}")

    v_dim = hv * hd_v
    rem = c - v_dim
    if rem <= 0 or rem % (2 * hd_v) != 0:
        raise ValueError(f"inconsistent conv_dim={c} for hv={hv}, hd={hd_v}")
    hk = rem // (2 * hd_v)
    hv, hk, hd, qk, v_dim, c = _dims(hv, hk, hd_v)

    prev_packed = _is_packed_capture(prev_capture)
    fused_proj = cur_proj is not None
    if packed_capture is None:
        return_packed = prev_packed and fused_proj
    else:
        return_packed = bool(packed_capture)
        if return_packed and not fused_proj:
            raise ValueError("packed_capture=True requires cur_proj")

    if fused_proj:
        if any(x is not None for x in (cur_qkv, cur_z, cur_a, cur_b)):
            raise ValueError("pass either cur_proj or separate (cur_qkv, cur_z, cur_a, cur_b), not both")
        proj_2d, proj_batched = _as_2d_rows(cur_proj, c + v_dim + 2 * hv, "cur_proj")
        rows = int(proj_2d.shape[0])
        dtype = proj_2d.dtype
        if not return_packed:
            cqkv_cap, _cz_cap, ca_cap, cb_cap = split_cur_proj(cur_proj, hv=hv, hk=hk, hd=hd)
        batched = batched or proj_batched
    else:
        if any(x is None for x in (cur_qkv, cur_z, cur_a, cur_b)):
            raise ValueError("must provide cur_proj or all of (cur_qkv, cur_z, cur_a, cur_b)")
        cqkv_2d, qkv_batched = _as_2d_rows(cur_qkv, c, "cur_qkv")
        cz_2d = _as_2d_head_rows(cur_z, hv, hd, "cur_z")
        ca_2d, _ = _as_2d_rows(cur_a, hv, "cur_a")
        cb_2d, _ = _as_2d_rows(cur_b, hv, "cur_b")
        rows = int(cqkv_2d.shape[0])
        if any(int(t.shape[0]) != rows for t in (cz_2d, ca_2d, cb_2d)):
            raise ValueError(
                f"current row counts disagree: qkv={cqkv_2d.shape}, z={cz_2d.shape}, "
                f"a={ca_2d.shape}, b={cb_2d.shape}"
            )
        dtype = cqkv_2d.dtype
        if any(t.dtype != dtype for t in (cz_2d, ca_2d, cb_2d)):
            raise ValueError("cur_qkv, cur_z, cur_a, cur_b must share the same dtype")
        cqkv_cap, ca_cap, cb_cap = cur_qkv, cur_a, cur_b
        batched = batched or qkv_batched

    if rows < MIN_ROWS or rows > MAX_ROWS:
        raise ValueError(f"S={rows} out of supported range [{MIN_ROWS}, {MAX_ROWS}]")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype {dtype} (expected bfloat16 or float16)")
    if base_conv_state.dtype != dtype or conv_w.dtype != dtype or dt_bias.dtype != dtype or norm_w.dtype != dtype:
        raise ValueError(
            "mismatched element dtypes among inputs: "
            f"cur={dtype}, base_conv={base_conv_state.dtype}, conv_w={conv_w.dtype}, "
            f"dt_bias={dt_bias.dtype}, norm_w={norm_w.dtype}"
        )
    if A_log.dtype not in (mx.float32, dtype):
        raise ValueError(f"A_log dtype must be float32 or {dtype}, got {A_log.dtype}")
    if tuple(A_log.shape) != (hv,) or tuple(dt_bias.shape) != (hv,) or tuple(norm_w.shape) != (hd,):
        raise ValueError(
            f"parameter shapes invalid for hv={hv}, hd={hd}: "
            f"A_log={tuple(A_log.shape)}, dt_bias={tuple(dt_bias.shape)}, norm_w={tuple(norm_w.shape)}"
        )

    if prev_packed:
        pproj_2d, pk_2d, pv_2d, prev_max = _unpack_packed_capture(
            prev_capture, hv=hv, hk=hk, hd=hd, qk=qk, v_dim=v_dim, c=c
        )
        if any(t.dtype != dtype for t in (pproj_2d, pk_2d, pv_2d)):
            raise ValueError("all prev_capture tensors must match current dtype")
        prev_inputs = [pproj_2d, pk_2d, pv_2d]
    else:
        pqkv_2d, pk_2d, pv_2d, pa_2d, pb_2d, prev_max = _unpack_capture(
            prev_capture, hv=hv, hk=hk, hd=hd, qk=qk, v_dim=v_dim, c=c
        )
        if any(t.dtype != dtype for t in (pqkv_2d, pk_2d, pv_2d, pa_2d, pb_2d)):
            raise ValueError("all prev_capture tensors must match current dtype")
        prev_inputs = [pqkv_2d, pk_2d, pv_2d, pa_2d, pb_2d]

    pk_arr = _normalize_prev_keep(prev_keep)
    tables = gate_tables(dtype, context, output_gate_type)
    if threads is None:
        threads = serving_threads(dtype)
    if not threads:
        raise RuntimeError("this GPU dispatches none of the deferred GDN kernel threadgroup layouts")

    wide_s = rows > _WIDE_S_THRESHOLD
    kern = _kernel(
        float(eps),
        int(threads),
        hv,
        hk,
        hd,
        prev_packed=prev_packed,
        fused_proj=fused_proj,
        emit_spec_state=bool(emit_spec_state),
        wide_s=wide_s,
    )
    cw_flat = mx.contiguous(conv_w.reshape(-1))
    state_dtype = base_state.dtype
    template = [
        ("T", dtype),
        ("StT", state_dtype),
        ("S", rows),
        ("PREV_MAX", prev_max),
    ]

    if fused_proj:
        inputs = [
            base_state.reshape(-1),
            base_conv_state.reshape(-1),
            *prev_inputs,
            pk_arr,
            proj_2d,
            cw_flat,
            A_log,
            dt_bias,
            norm_w,
            tables,
        ]
        if emit_spec_state:
            output_shapes = [(rows, v_dim), (3, c), (hv, hd, hd), (rows, qk), (rows, v_dim), (3, c), (hv, hd, hd)]
            output_dtypes = [dtype, dtype, state_dtype, dtype, dtype, dtype, state_dtype]
            y_2d, c_conv, c_delta, k_2d, v_2d, s_conv, s_delta = kern(
                inputs=inputs,
                template=template,
                grid=(int(threads), 1, hv),
                threadgroup=(int(threads), 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
        else:
            output_shapes = [(rows, v_dim), (3, c), (hv, hd, hd), (rows, qk), (rows, v_dim)]
            output_dtypes = [dtype, dtype, state_dtype, dtype, dtype]
            y_2d, c_conv, c_delta, k_2d, v_2d = kern(
                inputs=inputs,
                template=template,
                grid=(int(threads), 1, hv),
                threadgroup=(int(threads), 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
            s_conv = s_delta = None
    else:
        inputs = [
            base_state.reshape(-1),
            base_conv_state.reshape(-1),
            *prev_inputs,
            pk_arr,
            cqkv_2d,
            cz_2d,
            ca_2d,
            cb_2d,
            cw_flat,
            A_log,
            dt_bias,
            norm_w,
            tables,
        ]
        if emit_spec_state:
            output_shapes = [(2, rows, v_dim), (2, 3, c), (hv, hd, hd), (hv, hd, hd), (rows, qk)]
            output_dtypes = [dtype, dtype, state_dtype, state_dtype, dtype]
            yv_out, conv_both, c_delta, s_delta, k_2d = kern(
                inputs=inputs,
                template=template,
                grid=(int(threads), 1, hv),
                threadgroup=(int(threads), 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
            y_2d, v_2d = yv_out[0], yv_out[1]
            c_conv, s_conv = conv_both[0], conv_both[1]
        else:
            output_shapes = [(rows, v_dim), (3, c), (hv, hd, hd), (rows, qk), (rows, v_dim)]
            output_dtypes = [dtype, dtype, state_dtype, dtype, dtype]
            y_2d, c_conv, c_delta, k_2d, v_2d = kern(
                inputs=inputs,
                template=template,
                grid=(int(threads), 1, hv),
                threadgroup=(int(threads), 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
            s_conv = s_delta = None

    if batched:
        y_out = y_2d.reshape(1, rows, hv, hd)
        c_conv_out = c_conv.reshape(1, 3, c)
        c_delta_out = c_delta.reshape(1, hv, hd, hd)
        if return_packed:
            proj_next = cur_proj if cur_proj.ndim == 3 else cur_proj[None, ...]
            next_cap = DeferredGDNPackedCapture(
                proj=proj_next,
                k=k_2d.reshape(1, rows, hk, hd),
                v=v_2d.reshape(1, rows, hv, hd),
            )
        else:
            qkv_next = mx.contiguous(cqkv_cap if cqkv_cap.ndim == 3 else cqkv_cap[None, ...])
            a_next = mx.contiguous(ca_cap if ca_cap.ndim == 3 else ca_cap[None, ...])
            b_next = mx.contiguous(cb_cap if cb_cap.ndim == 3 else cb_cap[None, ...])
            next_cap = DeferredGDNCapture(
                qkv=qkv_next,
                k=k_2d.reshape(1, rows, hk, hd),
                v=v_2d.reshape(1, rows, hv, hd),
                a=a_next,
                b=b_next,
            )
        if emit_spec_state:
            return DeferredGDNVerifySpecOutput(
                y=y_out,
                committed_conv_state=c_conv_out,
                committed_state=c_delta_out,
                capture=next_cap,
                spec_conv_state=s_conv.reshape(1, 3, c),
                spec_state=s_delta.reshape(1, hv, hd, hd),
            )
        return DeferredGDNVerifyOutput(
            y=y_out,
            committed_conv_state=c_conv_out,
            committed_state=c_delta_out,
            capture=next_cap,
        )

    y_out = y_2d.reshape(rows, hv, hd)
    if return_packed:
        proj_next = cur_proj.squeeze(0) if cur_proj.ndim == 3 else cur_proj
        next_cap = DeferredGDNPackedCapture(
            proj=proj_next,
            k=k_2d.reshape(rows, hk, hd),
            v=v_2d.reshape(rows, hv, hd),
        )
    else:
        qkv_next = mx.contiguous(cqkv_cap.squeeze(0) if cqkv_cap.ndim == 3 else cqkv_cap)
        a_next = mx.contiguous(ca_cap.squeeze(0) if ca_cap.ndim == 3 else ca_cap)
        b_next = mx.contiguous(cb_cap.squeeze(0) if cb_cap.ndim == 3 else cb_cap)
        next_cap = DeferredGDNCapture(
            qkv=qkv_next,
            k=k_2d.reshape(rows, hk, hd),
            v=v_2d.reshape(rows, hv, hd),
            a=a_next,
            b=b_next,
        )
    if emit_spec_state:
        return DeferredGDNVerifySpecOutput(
            y=y_out,
            committed_conv_state=c_conv,
            committed_state=c_delta,
            capture=next_cap,
            spec_conv_state=s_conv,
            spec_state=s_delta,
        )
    return DeferredGDNVerifyOutput(
        y=y_out,
        committed_conv_state=c_conv,
        committed_state=c_delta,
        capture=next_cap,
    )


# ---------------------------------------------------------------------------
# Materializer / Fallback: flush deferred state at boundary or fallback
# ---------------------------------------------------------------------------


def flush_deferred_state(
    base_state: mx.array,
    base_conv_state: mx.array,
    prev_capture: (
        DeferredGDNPackedCapture
        | DeferredGDNCapture
        | tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
    ),
    prev_keep: mx.array | int,
    *,
    A_log: mx.array,
    dt_bias: mx.array,
    threads: Optional[int] = None,
) -> CommittedGDNState:
    """Materialize the final committed ``(conv_state, delta_state)`` via ``gdn_commit.replay_step``.

    Supports both packed 3-tensor ``DeferredGDNPackedCapture`` (zero-copy view
    slice into ``gdn_commit.replay_step``) and legacy 5-tensor
    ``DeferredGDNCapture``.

    Called when speculative generation finishes, snapshots to a session bank,
    or falls back to a non-deferred path (e.g., ``M=1`` eager decode or
    prefill).  Produces bit-identical state to the deferred kernel's Step A+B.
    """

    batched = base_state.ndim == 4
    if batched:
        if int(base_state.shape[0]) != 1:
            raise ValueError(f"base_state batch size must be 1, got {tuple(base_state.shape)}")
        hv, hd_v, hd_k = int(base_state.shape[1]), int(base_state.shape[2]), int(base_state.shape[3])
    elif base_state.ndim == 3:
        hv, hd_v, hd_k = int(base_state.shape[0]), int(base_state.shape[1]), int(base_state.shape[2])
    else:
        raise ValueError(f"base_state must be 3D or 4D, got shape {tuple(base_state.shape)}")
    if hd_v != hd_k:
        raise ValueError(f"non-square delta state head_dim: {tuple(base_state.shape)}")

    c = int(base_conv_state.shape[-1])
    v_dim = hv * hd_v
    rem = c - v_dim
    if rem <= 0 or rem % (2 * hd_v) != 0:
        raise ValueError(f"inconsistent conv_dim={c} for hv={hv}, hd={hd_v}")
    hk = rem // (2 * hd_v)
    hv, hk, hd, qk, v_dim, c = _dims(hv, hk, hd_v)

    if _is_packed_capture(prev_capture):
        pproj_2d, pk_2d, pv_2d, prev_max = _unpack_packed_capture(
            prev_capture, hv=hv, hk=hk, hd=hd, qk=qk, v_dim=v_dim, c=c
        )
        pqkv_2d, _pz_2d, pa_2d, pb_2d = split_cur_proj(pproj_2d, hv=hv, hk=hk, hd=hd)
    else:
        pqkv_2d, pk_2d, pv_2d, pa_2d, pb_2d, prev_max = _unpack_capture(
            prev_capture, hv=hv, hk=hk, hd=hd, qk=qk, v_dim=v_dim, c=c
        )
    keep_i = int(prev_keep.item()) if isinstance(prev_keep, mx.array) else int(prev_keep)
    if keep_i < 0 or keep_i > prev_max:
        raise ValueError(f"prev_keep={keep_i} out of range [0, {prev_max}]")

    new_conv, new_delta = _commit.replay_step(
        pqkv_2d,
        pk_2d,
        pv_2d,
        pa_2d,
        pb_2d,
        base_conv_state,
        A_log,
        dt_bias,
        base_state,
        keep_i,
        threads=threads,
    )
    if batched:
        return CommittedGDNState(
            conv_state=new_conv.reshape(1, 3, c),
            delta_state=new_delta.reshape(1, hv, hd, hd),
        )
    return CommittedGDNState(conv_state=new_conv, delta_state=new_delta)


# ---------------------------------------------------------------------------
# Reference & class-A probe
# ---------------------------------------------------------------------------


def stock_deferred_reference(
    base_state: mx.array,
    base_conv_state: mx.array,
    prev_capture: (
        DeferredGDNPackedCapture
        | DeferredGDNCapture
        | tuple[mx.array, mx.array, mx.array]
        | tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
    ),
    prev_keep: int,
    *,
    cur_proj: Optional[mx.array] = None,
    cur_qkv: Optional[mx.array] = None,
    cur_z: Optional[mx.array] = None,
    cur_a: Optional[mx.array] = None,
    cur_b: Optional[mx.array] = None,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    norm,
) -> DeferredGDNVerifySpecOutput:
    """Reference path: stock ``gdn_commit.stock_replay`` followed by ``gdn_rows_fused.stock_rows``."""

    hv = int(base_state.shape[-3])
    hd = int(base_state.shape[-1])
    c = int(base_conv_state.shape[-1])
    hk = (c - hv * hd) // (2 * hd)
    hv, hk, hd, qk, v_dim, c = _dims(hv, hk, hd)
    batched = base_state.ndim == 4

    prev_packed = _is_packed_capture(prev_capture)
    keep_i = int(prev_keep)
    conv_pre = base_conv_state if base_conv_state.ndim == 3 else base_conv_state[None, ...]
    delta_pre = base_state if base_state.ndim == 4 else base_state[None, ...]

    if keep_i == 0:
        committed_conv = mx.contiguous(conv_pre)
        committed_delta = mx.contiguous(delta_pre)
    else:
        if prev_packed:
            cap_p = (
                prev_capture
                if isinstance(prev_capture, DeferredGDNPackedCapture)
                else DeferredGDNPackedCapture(*prev_capture)
            )
            pproj = cap_p.proj if cap_p.proj.ndim == 3 else cap_p.proj[None, ...]
            pqkv, _pz, pa, pb = split_cur_proj(pproj, hv=hv, hk=hk, hd=hd)
            pk = _as_2d_head_rows(cap_p.k, hk, hd, "prev_capture.k").reshape(1, -1, hk, hd)
            pv = _as_2d_head_rows(cap_p.v, hv, hd, "prev_capture.v").reshape(1, -1, hv, hd)
        else:
            cap = prev_capture if isinstance(prev_capture, DeferredGDNCapture) else DeferredGDNCapture(*prev_capture)
            pqkv = cap.qkv if cap.qkv.ndim == 3 else cap.qkv[None, ...]
            pk = _as_2d_head_rows(cap.k, hk, hd, "prev_capture.k").reshape(1, -1, hk, hd)
            pv = _as_2d_head_rows(cap.v, hv, hd, "prev_capture.v").reshape(1, -1, hv, hd)
            pa = cap.a if cap.a.ndim == 3 else cap.a[None, ...]
            pb = cap.b if cap.b.ndim == 3 else cap.b[None, ...]
        committed_conv, committed_delta = _commit.stock_replay(
            pqkv,
            mx.zeros_like(pk),
            pk,
            pv,
            pa,
            pb,
            conv_pre,
            A_log,
            dt_bias,
            delta_pre,
            keep_i,
        )

    if cur_proj is not None:
        cqkv, cz, ca, cb = split_cur_proj(cur_proj, hv=hv, hk=hk, hd=hd)
    else:
        cqkv, cz, ca, cb = cur_qkv, cur_z, cur_a, cur_b
    cqkv_2d = cqkv.squeeze(0) if cqkv.ndim == 3 else cqkv
    cz_2d = _as_2d_head_rows(cz, hv, hd, "cur_z")
    ca_2d = ca.squeeze(0) if ca.ndim == 3 else ca
    cb_2d = cb.squeeze(0) if cb.ndim == 3 else cb
    rows = int(cqkv_2d.shape[0])

    y_2d, spec_conv_2d, spec_delta_3d, _q_2d, k_2d, v_2d = _rows.stock_rows(
        cqkv_2d,
        cz_2d,
        ca_2d,
        cb_2d,
        committed_conv.reshape(3, c),
        conv_w,
        A_log,
        dt_bias,
        committed_delta.reshape(hv, hd, hd),
        norm,
    )

    if batched:
        return DeferredGDNVerifySpecOutput(
            y=y_2d.reshape(1, rows, hv, hd),
            committed_conv_state=committed_conv.reshape(1, 3, c),
            committed_state=committed_delta.reshape(1, hv, hd, hd),
            capture=DeferredGDNCapture(
                qkv=cqkv_2d.reshape(1, rows, c),
                k=k_2d.reshape(1, rows, hk, hd),
                v=v_2d.reshape(1, rows, hv, hd),
                a=ca_2d.reshape(1, rows, hv),
                b=cb_2d.reshape(1, rows, hv),
            ),
            spec_conv_state=spec_conv_2d.reshape(1, 3, c),
            spec_state=spec_delta_3d.reshape(1, hv, hd, hd),
        )
    return DeferredGDNVerifySpecOutput(
        y=y_2d.reshape(rows, hv, hd),
        committed_conv_state=committed_conv.reshape(3, c),
        committed_state=committed_delta.reshape(hv, hd, hd),
        capture=DeferredGDNCapture(
            qkv=cqkv_2d,
            k=k_2d.reshape(rows, hk, hd),
            v=v_2d.reshape(rows, hv, hd),
            a=ca_2d,
            b=cb_2d,
        ),
        spec_conv_state=spec_conv_2d,
        spec_state=spec_delta_3d,
    )


def _probe(dtype: Optional[mx.Dtype] = None) -> Optional[str]:
    """None when the deferred kernel equals stock replay + rows bit-for-bit on this GPU."""

    from mtplx.kernels import gdn_conv_norm
    from mtplx.models.qwen4_exp import SigmoidRMSNormGated, SiLURMSNormGated

    _ops, why = _rows._library_ops()
    if why is not None:
        return why
    dtypes = gdn_conv_norm.gdn_probe_dtypes(dtype)
    if not gdn_conv_norm.device_supports_gdn_conv_norm_rows(dtypes[0]):
        return "the rows kernel this cut folds is off on this GPU"
    warm_tables(dtypes=dtypes)
    if not serving_threads(dtypes[0]):
        return "this GPU dispatches none of the deferred GDN kernel threadgroup layouts"

    for hv, hk, hd in _PROBE_GEOMETRIES:
        _hv, _hk, _hd, _qk, v_dim, c = _dims(hv, hk, hd)
        for dtype in dtypes:
            for gate_type, norm_cls in (("sigmoid", SigmoidRMSNormGated), ("silu", SiLURMSNormGated)):
                norm = norm_cls(hd)
                norm.weight = (1.0 + 0.2 * mx.random.normal((hd,), key=mx.random.key(19))).astype(dtype)
                wide, base_conv, conv_w, A_log, dt_bias, base_delta = _rows._random_case(
                    4, dtype, 4100 + 31 * hv + (0 if dtype == mx.bfloat16 else 1), 0, mx.float32, hv=hv, hk=hk, hd=hd
                )
                prev_wide, _, _, _, _, _ = _rows._random_case(
                    4, dtype, 4300 + 31 * hv + (0 if dtype == mx.bfloat16 else 1), 512, mx.float32, hv=hv, hk=hk, hd=hd
                )
                # Build realistic previous captured rows from round 0.
                pqkv, _pz, pa, pb = _rows._split(prev_wide, hv=hv, hk=hk, hd=hd)
                _, _, _, _pq, pk, pv = _rows.stock_rows(
                    pqkv, _pz, pa, pb, base_conv, conv_w, A_log, dt_bias, base_delta, norm
                )
                cap_split = DeferredGDNCapture(
                    qkv=pqkv[None, ...],
                    k=pk.reshape(1, 4, hk, hd),
                    v=pv.reshape(1, 4, hv, hd),
                    a=pa[None, ...],
                    b=pb[None, ...],
                )
                cap_packed = DeferredGDNPackedCapture(
                    proj=prev_wide[None, ...],
                    k=pk.reshape(1, 4, hk, hd),
                    v=pv.reshape(1, 4, hv, hd),
                )
                wide_b = wide[None, ...]
                mx.eval(cap_split, cap_packed, wide_b, base_conv, base_delta, norm.weight)

                for keep in (0, 2):
                    want = stock_deferred_reference(
                        base_delta[None, ...],
                        base_conv[None, ...],
                        cap_packed,
                        keep,
                        cur_proj=wide_b,
                        conv_w=conv_w,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        norm=norm,
                    )
                    for tag, cap_in in (("packed", cap_packed), ("split", cap_split)):
                        got = deferred_gdn_verify_step(
                            base_delta[None, ...],
                            base_conv[None, ...],
                            cap_in,
                            mx.array([keep], dtype=mx.int32),
                            cur_proj=wide_b,
                            conv_w=conv_w,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            norm_w=norm.weight,
                            eps=float(norm.eps),
                            output_gate_type=gate_type,
                            context=EAGER_VERIFY,
                            emit_spec_state=True,
                        )
                        mx.eval(want, got)
                        for field in ("y", "committed_conv_state", "committed_state", "spec_conv_state", "spec_state"):
                            if not launch_cuts.bits_equal(getattr(want, field), getattr(got, field)):
                                return (
                                    f"{field} ({tag}) differs at hv={hv}, hk={hk}, {dtype}, "
                                    f"gate={gate_type}, prev_keep={keep}"
                                )
    return None


launch_cuts.register(
    CUT,
    "A",
    "fuse previous round's GDN commit into the next verify round's single launch (eliminates standalone gdn_commit)",
    _probe,
)


def reset_for_tests() -> None:
    output_gate_table.cache_clear()
    gate_tables.cache_clear()
    serving_threads.cache_clear()


__all__ = [
    "CONTEXTS",
    "CUT",
    "CommittedGDNState",
    "DeferredGDNCapture",
    "DeferredGDNPackedCapture",
    "DeferredGDNVerifyOutput",
    "DeferredGDNVerifySpecOutput",
    "MAX_PREV",
    "MAX_ROWS",
    "MIN_ROWS",
    "SUPPORTED_GATE_TYPES",
    "THREADS",
    "THREAD_LAYOUTS",
    "commit_conv_state",
    "deferred_gdn_verify_step",
    "empty_capture",
    "empty_packed_capture",
    "flush_deferred_state",
    "gate_tables",
    "geometry_supported",
    "output_gate_table",
    "packed_proj_width",
    "pad_capture",
    "reset_for_tests",
    "serving_threads",
    "split_cur_proj",
    "stock_deferred_reference",
    "warm_tables",
]
