"""The depth read of an Inkling 2 Mini layer visit, its cross-pass controllers and norms.

A visit reads its input twice from the closed residual blocks and the running partial: once
with the layer's attention query (one query, three on global layers) and once with its MLP
query. On loop passes two and three each source then goes through a low-rank controller
driven by the visit's cross-pass message. RC6 writes this as long chains of small MLX
operations (``model.py`` ``read_blocks``, ``serial_depth_dots``, ``Controller``, ``norm`` and
``projection.py`` ``stock_messages``): about 25 launches a read on the first pass and about
70 more on passes two and three.

Three kernels here:

* ``read``: one threadgroup per panel row (and, with controllers, per source and slice of
  the controller's down product). The one-query depth read, the controller norms, a slice of
  the down product, the input norm(s), or the keys of a three-query read.
* ``probs``: RC6's scale and softmax between the two products of a three- or four-query read.
* ``mix``: the controllers' forget and gain products, the tanh mix, and the per-128 partial
  sums the following input norm needs; one threadgroup per source and 128-column slice,
  serving every panel row.

Exactness (class A against RC6 on every Mac). Each kernel step repeats MLX 0.32.2's own kernel
for that step, thread for thread: ``rms_single_row`` (4 values a thread fused-multiply-added
from zero, ``simd_sum``, then ``simd_sum`` over the zero-padded simdgroup totals,
``precise::rsqrt``), the one-query ``gemv`` (``bn8``: eight slices of 1,024-column blocks with a
zero-padded tail, a tree per slice, slices added in order), its softmax for rows of up to 128
values (``share_four``: ``fast::exp``, one reciprocal of the sum), ``gemv_t`` (``bn16 sm8 sn4``:
sequential over sources, then three shuffle steps), the controller's ``gemv`` (down: ``bn8`` over
4,608; forget/gain: ``sm8 sn4`` over 64) and
``precise::tanh``. RC6's three-query depth read (global visits) and four-query message read
multiply on MLX's matrix units, whose summation order is the hardware's and differs between
Macs. On a Mac with matrix units they run in one launch (``exact_read``): the scores, RC6's
softmax and the mix, the two products as the installed MLX's own product code compiled into the
launch (``library_gemm``: its split-K tile loop or mat-vec, and its tile loop for the mix),
called as MLX's launches for those shapes call them, proven on each shape's first use against
the library's launches. Elsewhere (or refused) they run as the very MLX calls RC6 makes, on the
same shapes and types (scores one row at a time, as RC6's verify and one-row step do; the depth
read's mix batched over the panel and the message mix per row, as RC6 calls them).
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
import struct
import weakref

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

#: Down-product rows one controller threadgroup computes (two blocks of MLX's four).
_DOWN_ROWS = 8
#: Columns of the controller output one ``mix`` threadgroup serves.
_MIX_COLS = 128


#: The stream types the read kernels serve: bf16, and float16 on the FP16 packs (M1 and M2 Macs).
_STREAM_TYPES = (mx.bfloat16, mx.float16)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


_SHARE = _METAL["_SHARE"]

_READ_HEADER = _SHARE + """
// One closed block or the partial, element c of panel row r, as float.
#define SOURCE(s, r, c)                                                                    \\
    ((s) == S - 1 ? static_cast<float>(partial[size_t(r) * D + (c)])                      \\
     : (s) == 0 ? static_cast<float>(c0[size_t(r) * D + (c)])                              \\
     : (s) == 1 ? static_cast<float>(c1[size_t(r) * D + (c)])                              \\
     : (s) == 2 ? static_cast<float>(c2[size_t(r) * D + (c)])                              \\
     : static_cast<float>(c3[size_t(r) * D + (c)]))
"""

_READ = _METAL["_READ"]

_PROBS = _METAL["_PROBS"]

_MIX = _METAL["_MIX"]


@lru_cache(maxsize=1)
def _read_kernel():
    # Outputs: mode 0 o0 = normed inputs (the stream's type); mode 1 o0 = the read (f32); mode 2 o0 = the
    # controllers' down products, o1 = their sources, o2 = their messages; mode 3 o0 = the keys
    # of a three-query read (f32). Unused ones are tiny.
    return launch_limits.kernel(
        name="mtplx_inkling_fast_read",
        input_names=["c0", "c1", "c2", "c3", "partial", "queries", "g0", "g1", "g2", "rin",
                     "m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "d0", "d1", "d2"],
        output_names=["o0", "o1", "o2"],
        header=_READ_HEADER,
        source=_READ,
    )


@lru_cache(maxsize=1)
def _probs_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_probs",
        input_names=[f"s{i}" for i in range(8)],
        output_names=["p"],
        header=_SHARE,
        source=_PROBS,
    )


@lru_cache(maxsize=1)
def _mix_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_mix",
        input_names=["state", "xs", "ms", "f0", "f1", "f2", "h0", "h1", "h2"],
        output_names=["hout", "parts"],
        source=_MIX,
    )


# Class-A bit-exact shared-weight multi-row controller prep + down projection for W >= 2:
# Eliminates Wx redundant reads of the 64 x 2D controller down weights (and 8x redundant
# depth-read/norm work per row) while preserving the exact bn8 summation order bit-for-bit.
_CTRL_PREP = _METAL["_CTRL_PREP"]

_CTRL_DOWN_PANEL = _METAL["_CTRL_DOWN_PANEL"]


@lru_cache(maxsize=1)
def _ctrl_prep_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_ctrl_prep",
        input_names=["c0", "c1", "c2", "c3", "partial", "queries", "rin",
                     "m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"],
        output_names=["mixed_out", "xs_out", "ms_out"],
        header=_READ_HEADER,
        source=_CTRL_PREP,
    )


@lru_cache(maxsize=1)
def _ctrl_down_panel_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_ctrl_down_panel",
        input_names=["mixed_in", "d0", "d1", "d2"],
        output_names=["state_out"],
        source=_CTRL_DOWN_PANEL,
    )


def _ctrl_shared_down_enabled() -> bool:
    return os.environ.get("MTPLX_INKLING_CTRL_SHARED_DOWN", "1").strip().lower() not in (
        "0", "off", "false", "no",
    )


# Single-launch fused depth-read + controller down (64 rows) + BF16/FP16 forget/gain matmul
# + exact tanh mix + optional input RMS norm for all 24 looped visits (Stage A & Stage D).
# Preserves Class A bit-exactness: exact bn8 down product, exact 4-lane tree for forget/gain
# matching _MIX sm8 sn4 shuffle_down(2) + shuffle_down(1), exact precise::tanh mix, and exact
# rms_single_row input norm. Eliminates intermediate (state, xs, ms, parts) DRAM traffic and
# cuts 48 launches/round across the 24 looped visits.
_READ_CTRL_MIX = _METAL["_READ_CTRL_MIX"]


@lru_cache(maxsize=1)
def _read_ctrl_mix_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_read_ctrl_mix",
        input_names=[
            "c0", "c1", "c2", "c3", "partial", "queries", "g0", "g1", "g2", "rin",
            "m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7",
            "d0", "d1", "d2", "f0", "f1", "f2", "h0", "h1", "h2",
        ],
        output_names=["hout"],
        header=_READ_HEADER,
        source=_READ_CTRL_MIX,
    )


def loop_fused_ctrl_enabled() -> bool:
    """Single-launch fused depth-read + controller down/forget/gain + tanh mix (+ optional norm)
    on all 24 looped visits: OFF by default (measured -3.6% on M5 Max due to 28-buffer
    register pressure vs read(mode=2) + mix); ``MTPLX_INKLING_LOOP_FUSED_CTRL=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_LOOP_FUSED_CTRL", "0").strip().lower() in (
        "1", "on", "true", "yes"
    )


def read_ctrl_mix(partial, closed, queries, eps, *, messages, downs, forgets, gains_fg,
                  msg_base=0, controllers=1, read_in=None, norm_gains=(), norm_out=False,
                  f32_stand_in=None):
    """Fused 1-launch depth read + low-rank controller + tanh mix (+ optional input RMS norm).

    Returns ``(W, controllers, D)`` in ``stream`` dtype when ``norm_out=True`` or ``float32``
    when ``norm_out=False``, or ``None`` if unsupported (caller falls back cleanly to
    ``read(mode=2)`` + ``mix``).
    """
    if not loop_fused_ctrl_enabled():
        return None
    if any(d.shape[0] != 64 for d in downs):
        return None
    noread = queries is None
    rows, width = partial.shape[-2], partial.shape[-1]
    if width % 128 or width > 4096 or len(closed) > 4:
        return None
    partial = partial.reshape(rows, width)
    closed = [c.reshape(rows, width) for c in closed]
    if noread:
        if f32_stand_in is None:
            return None
        queries = f32_stand_in
    sources = len(closed) + 1
    nq = 1 if noread else (queries.shape[0] if queries.ndim == 2 else 1)
    queries = queries.reshape(-1)[: nq * width].reshape(nq, width) if noread else queries.reshape(nq, width)
    operands = (*norm_gains, *downs, partial, *closed)
    sixteen = [a for a in operands if a.dtype in _STREAM_TYPES]
    if (any(a.dtype not in (*_STREAM_TYPES, mx.float32) for a in operands) or not sixteen
            or any(a.dtype != sixteen[0].dtype for a in sixteen)):
        return None
    stream = sixteen[0].dtype
    stand_16 = sixteen[0]
    stand_block = partial if partial.dtype == stream else closed[0] if closed else partial
    pad = closed + [stand_block] * (4 - len(closed))
    g = list(norm_gains) + [stand_16] * (3 - len(norm_gains))
    rin = queries if read_in is None else read_in.reshape(rows, 3, width)
    if isinstance(messages, (list, tuple)):
        if len(messages) > 8:
            messages = [mx.concatenate(list(messages), axis=1)]
        msep = len(messages) > 1
        m = list(messages) + [messages[0]] * (8 - len(messages))
    else:
        msep = False
        m = [messages] * 8
    d = list(downs) + [downs[-1]] * (3 - len(downs))
    f = list(forgets) + [forgets[-1]] * (3 - len(forgets))
    h = list(gains_fg) + [gains_fg[-1]] * (3 - len(gains_fg))
    w_dtype = f[0].dtype
    if any(a.dtype != w_dtype for a in (*f, *h)):
        w_dtype = mx.float32
        f = [a if a.dtype == mx.float32 else a.astype(mx.float32) for a in f]
        h = [a if a.dtype == mx.float32 else a.astype(mx.float32) for a in h]
    out_dtype = stream if norm_out else mx.float32
    tpg = _threads(width)
    groups = rows * controllers
    try:
        (out,) = _read_ctrl_mix_kernel()(
            inputs=[*pad, partial, queries, *g, rin, *m, *d, *f, *h],
            template=[
                ("T16", stream), ("WT", w_dtype), ("OUT_T", out_dtype), ("NORM_OUT", bool(norm_out)),
                ("D", width), ("S", sources), ("TPG", tpg),
                ("NOREAD", bool(noread)), ("READ_IN", read_in is not None), ("MSEP", msep),
                ("NC", controllers), ("MSG_BASE", msg_base),
                ("EPS", _f32_bits(eps)), ("SCALE", _f32_bits(width ** -0.5)),
            ],
            grid=(groups * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[(rows, controllers, width)],
            output_dtypes=[out_dtype],
        )
        return out
    except launch_limits.GroupRefused:
        return None


def _threads(width):
    return -(-(width // 4) // 32) * 32


def read(partial, closed, queries, eps, *, mode, gains=(), messages=None, read_in=None, downs=(),
         msg_base=0, controllers=0, f32_stand_in=None):
    """One launch of the read kernel for a panel.

    ``partial``: ``(W, D)`` of the stream's 16-bit type (bf16, float16 on the FP16 packs) or f32;
    ``closed``: up to four ``(W, D)`` blocks of the stream's type;
    ``queries``: ``(Q, D)`` f32, or ``None`` for layer 0 (no depth read: the partial itself is
    normed; then ``f32_stand_in``, any float32 array, fills the absent query buffer).
    ``mode`` 0: input norms with ``gains`` -> ``(W, Q, D)`` in the stream's type; 1: the read itself ->
    ``(W, 1, D)`` f32; 2: ``controllers`` controllers (down weights ``downs``) on the panel's
    exact message rows ``messages`` (``message_rows``) from query ``msg_base``, their sources the
    one-query read or, with ``read_in`` ``(W, 3, D)`` f32, RC6's three-query read ->
    ``state (W, C, 64)``, ``xs``, ``ms`` ``(W, C, D)`` f32; 3: the keys of a three-query read ->
    ``(W, S, D)`` f32.

    Absent operands are filled with existing arrays of the same dtype (never read, no launch).
    """
    noread = queries is None
    rows, width = partial.shape[-2], partial.shape[-1]
    # No mx.contiguous here: the kernel copies only an input that is not row-contiguous, while
    # mx.contiguous also copies a row-contiguous one whose buffer is 16 KB larger than the array
    # (a slice of a larger state, or a recycled buffer): a hidden launch per input per visit.
    partial = partial.reshape(rows, width)
    closed = [c.reshape(rows, width) for c in closed]
    if len(closed) > 4:
        raise ValueError("the read kernel takes at most four closed blocks")
    if width % 128 or width > 4096:
        raise ValueError("the read kernel serves widths that are multiples of 128 up to 4,096")
    if noread:
        if f32_stand_in is None:
            raise ValueError("layer 0 needs a float32 stand-in for the absent query buffer")
        queries = f32_stand_in
    sources = len(closed) + 1
    nq = 1 if noread else (queries.shape[0] if queries.ndim == 2 else 1)
    queries = queries.reshape(-1)[: nq * width].reshape(nq, width) if noread else queries.reshape(nq, width)
    # The kernel rounds where RC6 rounds to the stream's dtype (``.astype(x.dtype)``), to the
    # stream's 16-bit type T16: bf16, or float16 on the FP16 packs. Operands of two 16-bit types, or
    # of another type, are refused, counted, and the caller serves the reference.
    operands = (*gains, *downs, partial, *closed)
    sixteen = [a for a in operands if a.dtype in _STREAM_TYPES]
    if (any(a.dtype not in (*_STREAM_TYPES, mx.float32) for a in operands) or not sixteen
            or any(a.dtype != sixteen[0].dtype for a in sixteen)):
        from .attn_input import count_route

        count_route("refused:read_stream_dtype")
        raise RuntimeError("the read kernel serves one 16-bit stream type (bf16 or float16)")
    stream = sixteen[0].dtype
    stand_16 = sixteen[0]
    stand_block = partial if partial.dtype == stream else closed[0] if closed else partial
    pad = closed + [stand_block] * (4 - len(closed))
    g = list(gains) + [stand_16] * (3 - len(gains))
    rin = queries if read_in is None else read_in.reshape(rows, 3, width)
    msep, m = False, [queries] * 8
    if mode == 2:
        if isinstance(messages, (list, tuple)):
            if len(messages) > 8:
                messages = [mx.concatenate(list(messages), axis=1)]
            msep = len(messages) > 1
            m = list(messages) + [messages[0]] * (8 - len(messages))
        else:
            m = [messages] * 8
        d = list(downs) + [downs[-1]] * (3 - len(downs))
        chunks = 64 // _DOWN_ROWS
        groups = rows * controllers * chunks
        shapes = [(rows, controllers, 64), (rows, controllers, width), (rows, controllers, width)]
        dtypes = [mx.float32] * 3
    else:
        d = [stand_16] * 3
        chunks, groups = 1, rows
        out0 = {0: (rows, nq, width), 1: (rows, 1, width), 3: (rows, sources, width)}[mode]
        shapes = [out0, (1,), (1,)]
        dtypes = [stream if mode == 0 else mx.float32, mx.float32, mx.float32]
    if mode == 2 and rows >= 2 and _ctrl_shared_down_enabled() and width % 128 == 0:
        try:
            tpg_prep = _threads(width)
            mixed_out, xs_out, ms_out = _ctrl_prep_kernel()(
                inputs=[*pad, partial, queries, rin, *m],
                template=[
                    ("T16", stream), ("D", width), ("S", sources), ("TPG", tpg_prep),
                    ("NOREAD", bool(noread)), ("READ_IN", read_in is not None), ("MSEP", msep),
                    ("NC", controllers), ("MSG_BASE", msg_base),
                    ("EPS", _f32_bits(eps)), ("SCALE", _f32_bits(width ** -0.5)),
                ],
                grid=(rows * controllers * tpg_prep, 1, 1),
                threadgroup=(tpg_prep, 1, 1),
                output_shapes=[
                    (rows, controllers, 2 * width),
                    (rows, controllers, width),
                    (rows, controllers, width),
                ],
                output_dtypes=[stream, mx.float32, mx.float32],
            )
            chunks_panel = 64 // 4
            (state_out,) = _ctrl_down_panel_kernel()(
                inputs=[mixed_out, *d],
                template=[
                    ("T16", stream), ("D", width), ("W", rows),
                    ("NC", controllers), ("CHUNKS", chunks_panel),
                ],
                grid=(controllers * chunks_panel * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, controllers, 64)],
                output_dtypes=[mx.float32],
            )
            return [state_out, xs_out, ms_out]
        except launch_limits.GroupRefused:
            pass

    tpg = _threads(width)
    # Integration: X1's 16-bit stream type (T16: bf16, float16 on the FP16 packs) in F1's launch shape.
    template = [("T16", stream), ("MODE", mode), ("D", width), ("S", sources), ("NQ", nq), ("TPG", tpg),
                ("NOREAD", bool(noread)), ("READ_IN", read_in is not None), ("MSEP", msep),
                ("OUT0", dtypes[0]), ("NC", max(controllers, 1)), ("CHUNKS", chunks),
                ("DROWS", _DOWN_ROWS), ("MSG_BASE", msg_base),
                ("EPS", _f32_bits(eps)), ("SCALE", _f32_bits(width ** -0.5))]
    inputs = [*pad, partial, queries, *g, rin, *m, *d]

    def launch(kernel):
        return kernel(inputs=inputs, template=template, grid=(groups * tpg, 1, 1), threadgroup=(tpg, 1, 1),
                      output_shapes=shapes, output_dtypes=dtypes)

    # Lane F1: the same arithmetic in fewer dependent steps where proven (read_lean.py). The proof is per
    # key, so the stream's type is part of it: a lean kernel that does not serve a type declines to L1's.
    from .read_lean import launch_read

    key = (mode, sources, nq, rows, width, bool(noread), read_in is not None, msep, controllers, msg_base,
           str(partial.dtype), str(queries.dtype), str(dtypes[0]), str(stream))
    outs = launch_read(key, launch, _read_kernel, mode)
    return outs if mode == 2 else outs[:1]


def probs(scores, scale, joined=None):
    """``mx.softmax(scores * scale, axis=-1)`` for each row and query, as RC6 computes it.

    ``scores``: per-row ``(1, 1, Q, S)`` float32 arrays, or one ``(1, W, Q, S)`` array; or
    ``joined = (array (Q, W * S), W, S)``, the stacked product's layout. Returns ``(1, W, Q, S)``
    float32. One launch (more than eight separate rows are joined first).
    """
    if joined is not None:
        array, rows, count = joined
        scores, nq, sep, flat = [array], array.shape[0], False, True
    else:
        scores = list(scores)
        if len(scores) > 8:
            scores = [mx.concatenate(scores, axis=1)]
        rows = sum(a.shape[1] for a in scores)
        nq, count = scores[0].shape[2], scores[0].shape[3]
        sep, flat = len(scores) > 1, False
    if count > 128:
        raise ValueError("probs serves at most 128 scores a row (one simdgroup)")
    return _probs_kernel()(
        inputs=scores + [scores[0]] * (8 - len(scores)),
        template=[("SEP", sep), ("JOINED", flat), ("W", rows), ("NQ", nq), ("S", count),
                  ("SCALE", _f32_bits(scale))],
        grid=(rows * nq * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, nq, count)],
        output_dtypes=[mx.float32],
    )[0]


def depth_keys(partial, closed, queries, eps):
    """RC6 ``read_blocks``' keys, ``rms_norm(stack([*closed, partial], -2).astype(f32), None, eps)``:
    ``(1, W, S, D)`` float32 in one launch (``queries``, the read's ``(Q, D)`` float32 queries,
    only fill the kernel's query slot)."""
    rows, width = partial.shape[-2], partial.shape[-1]
    (keys,) = read(partial, closed, queries, eps, mode=3)
    return keys.reshape(1, rows, len(closed) + 1, width)


# First-use verdicts on this Mac, per shape: does one MLX product give RC6's per-row bits?
_one_launch: dict = {}


def _same(a, b):
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return a.shape == b.shape and bool(mx.array_equal(a.view(view), b.view(view)).item())


def _proven(key, per_row, joined, slices):
    """``slices(joined)`` must equal ``per_row`` bit for bit; decided once per shape on real
    operands (a host sync on that first call only) and counted."""
    from .attn_input import count_route

    verdict = _one_launch.get(key)
    if verdict is None:
        rows = per_row()
        whole = joined()
        mx.eval(rows, whole)
        verdict = all(_same(mx.contiguous(got), want) for got, want in zip(slices(whole), rows))
        _one_launch[key] = verdict
        count_route(("proved:" if verdict else "refused:") + "one_launch_" + "_".join(map(str, key)))
    return verdict


def scores(q, keys):
    """RC6's score products for every row (``q @ keys[:, r:r+1].swapaxes(-1, -2)``, one MLX call
    a row, as RC6 takes them): as one MLX product with the rows' keys as columns where a first-use
    proof on this Mac shows the same bits (an M3 to M5 measurement: always, for 3 and 4 queries,
    2 to 5 sources, 1 to 32 rows; receipts/probe-batch-1.json), else the per-row calls.
    Returns ``probs`` keyword arguments."""
    rows, count, width = keys.shape[1], keys.shape[2], keys.shape[3]
    nq = q.shape[0]
    per_row = lambda: [q @ keys[:, r:r + 1].swapaxes(-1, -2) for r in range(rows)]
    joined = lambda: q @ keys.reshape(rows * count, width).T
    key = ("scores", nq, count, rows, width)
    if _proven(key, per_row, joined,
               lambda whole: [whole[:, r * count:(r + 1) * count].reshape(1, 1, nq, count) for r in range(rows)]):
        return {"joined": (joined(), rows, count)}
    return {"scores": per_row()}


_ATTEND = _METAL["_ATTEND"]


@lru_cache(maxsize=1)
def _attend_kernel():
    return launch_limits.kernel(name="mtplx_inkling_fast_attend_rows", input_names=["q", "keys"],
                                output_names=["out"], source=_ATTEND)


def fixed_order():
    """``MTPLX_INKLING_DEPTH_READ=fixed``: the three- and four-query reads in one launch each, in this
    lane's own order on every Mac (class C against RC6, whose scores and mix go to MLX's matrix
    products: another order per GPU family). Off by default: the founder decides."""
    return os.environ.get("MTPLX_INKLING_DEPTH_READ", "exact") == "fixed"


def attend_rows(q, keys):
    """``softmax(q @ keys[r].T / sqrt(D)) @ keys[r]`` for every row ``r``, one launch, fixed order.
    ``q`` ``(Q, D)`` float32, ``keys`` ``(1, W, S, D)`` float32 -> ``(1, W, Q, D)`` float32."""
    from .attn_input import count_route

    nq, width = q.shape
    rows, count = keys.shape[1], keys.shape[2]
    if width % 4 or count > 32:
        raise ValueError("attend_rows serves widths that are multiples of 4 and up to 32 keys")
    tpg = _threads(width)
    count_route(f"fixed:attend_rows_q{nq}_s{count}")
    return _attend_kernel()(
        inputs=[q.astype(mx.float32), keys],
        template=[("NQ", nq), ("S", count), ("D", width), ("TPG", tpg), ("SCALE", _f32_bits(width ** -0.5))],
        grid=(rows * nq * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(1, rows, nq, width)],
        output_dtypes=[mx.float32],
    )[0]


_EXACT = _METAL["_EXACT"]

#: Threadgroups a panel row in the one-launch read (each recomputes the scores; the 72 mix chunks
#: of 32 columns are shared): 18.4 against 19.8 us a read at one (engine, d1/receipts/proto-read-t1).
_EXACT_GROUPS = 9
#: The one-launch read (MTPLX_INKLING_EXACT_READ=0 turns it off: the reads then take the library's
#: own launches, three or four a read, and the probs kernel).
_EXACT_ON = os.environ.get("MTPLX_INKLING_EXACT_READ", "1") != "0"
_exact_verdicts: dict = {}
_exact_scalars: dict = {}


@lru_cache(maxsize=1)
def _exact_kernel():
    from . import library_gemm

    text, why = library_gemm.library("matrix_units", "matvec")
    if text is None:
        return None, why
    return launch_limits.kernel(name="mtplx_inkling_fast_exact_read",
                                input_names=["queries", "keys", "width", "nq", "zero"],
                                output_names=["out", "scratch"], header=text + _SHARE, source=_EXACT), None


def _exact_refusal(key, why, tag):
    from .attn_input import count_route

    _exact_verdicts[key] = False
    count_route(f"refused:exact_read_{tag}_" + "_".join(map(str, key)))
    if os.environ.get("MTPLX_INKLING_TRACE_REFUSALS"):
        print(f"[inkling] one-launch read {key} refused: {why}")


def exact_read(q, keys, reference, visits=1):
    """The depth read ``softmax(q . keys_r^T * D^-1/2) . keys_r`` of every panel row in one launch, bit
    for bit the read ``reference()`` gives (the library's products and RC6's softmax): proven on
    this Mac's first use of each shape (counted), else ``None`` and the caller keeps its launches.
    ``q`` ``(Q, D)`` float32, ``keys`` ``(1, W, N, D)`` float32 -> ``(1, W, Q, D)`` float32.

    ``visits`` > 1: ``q`` is ``(visits * Q, D)``, ``visits`` groups of ``Q`` queries each read the same
    ``keys`` (a loop pass's message reads: every visit's four queries against the pass's stack), in
    the same launch, -> ``(visits, W, Q, D)``; each visit's rows are the read of its own ``Q`` queries."""
    from . import library_gemm

    from .attn_input import count_route

    width = q.shape[1]
    nq = q.shape[0] // visits
    rows, count = keys.shape[1], keys.shape[2]
    key = (nq, count, rows, width) if visits == 1 else (nq, count, rows, width, visits)
    verdict = _exact_verdicts.get(key)
    if verdict is False or not _EXACT_ON:
        return None
    if library_gemm.gpu_generation() < 17:
        # The mix runs on the matrix units on every Mac this launch serves; without them the library's
        # products are its simdgroup-matrix forms, not twinned here yet.
        _exact_refusal(key, "no matrix units on this GPU", "gpu")
        return None
    tiles, why = library_gemm.product_tiles(nq, count, width)
    if tiles is None:
        _exact_refusal(key, why, "tiles")
        return None
    if (nq > 4 or count > 32 or width % (32 * _EXACT_GROUPS) or nq * visits != q.shape[0]
            or q.dtype != mx.float32 or keys.dtype != mx.float32):
        _exact_refusal(key, "shape or type outside the one-launch read", "shape")
        return None
    kernel, why = _exact_kernel()
    if kernel is None:
        _exact_refusal(key, why, "library")
        return None
    scalars = _exact_scalars.get((width, nq))
    if scalars is None:
        scalars = _exact_scalars[(width, nq)] = (mx.array([width], mx.int32), mx.array([nq], mx.int32),
                                                 mx.array([0.0], mx.float32))
    parts = 1 if tiles.kind == "matvec" else tiles.partitions
    groups = visits * rows * _EXACT_GROUPS
    out = kernel(
        inputs=[q, keys, *scalars],
        template=[("Q", nq), ("N", count), ("D", width), ("G", _EXACT_GROUPS), ("ROWS", rows), ("PARTS", parts),
                  ("PART", tiles.partition or width), ("KB", tiles.block_k or 256), ("VT", 4 if nq >= 4 else 1),
                  ("SCALE", _f32_bits(width ** -0.5))],
        grid=(groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(visits, rows, nq, width), (groups * (parts + 1) * nq * count,)],
        output_dtypes=[mx.float32, mx.float32],
    )[0]
    if verdict is None:
        try:
            want = reference()
            mx.eval(out, want)
            verdict = _same(out, want)
        except RuntimeError as exc:     # the library text did not build on this Mac
            _exact_refusal(key, exc, "build")
            return None
        _exact_verdicts[key] = verdict
        count_route(("proved:" if verdict else "refused:") + "exact_read_" + "_".join(map(str, key)))
        if not verdict:
            return None
    return out


def depth_read(queries, keys):
    """RC6's three-query depth read from its keys (``model.py`` ``serial_depth_dots``): the
    scores as RC6's per-row products give them (``scores``), RC6's scale and softmax here, the
    mix as RC6's batched MLX product. ``(1, W, Q, D)`` float32. With ``fixed_order()``, one launch
    in this lane's own order instead (``attend_rows``)."""
    width = keys.shape[-1]
    q = queries.reshape(-1, width).astype(mx.float32)
    if fixed_order():
        return attend_rows(q, keys)

    def library():
        kw = scores(q, keys)
        return probs(kw.get("scores"), width ** -0.5, kw.get("joined")) @ keys

    # The one-launch read built from the library's product code (exact_read), else its launches.
    # (Lane F1's other one-launch read was timed against it in one job per pack, f1/receipts/c2-*,
    # and removed: about 60 against 40 us a launch.)
    one = exact_read(q, keys, library)
    return one if one is not None else library()


def message_rows(stack, queries):
    """RC6's cross-pass message read (``projection.py`` ``serial_messages``): scores as RC6's
    per-row products give them (``scores``), RC6's scale and softmax here, then the mix: one
    batched MLX product where a first-use proof shows RC6's per-row bits (always on the M5 Max,
    receipts/probe-rowstable-1.json), else one product a row as RC6 calls it.

    ``stack`` ``(1, W, P, D)`` float32 (normalised prior states), ``queries`` ``(4, D)`` float32.
    Returns one ``(1, W, 4, D)`` float32 array, or one ``(1, 1, 4, D)`` array a row.
    """
    rows, count, width = stack.shape[1], stack.shape[2], stack.shape[-1]
    if fixed_order():
        return attend_rows(queries, stack)

    def library_launches():
        kw = scores(queries, stack)
        weights = probs(kw.get("scores"), width ** -0.5, kw.get("joined"))
        per_row = lambda: [weights[:, r:r + 1] @ stack[:, r:r + 1] for r in range(rows)]
        batched = lambda: weights @ stack
        key = ("mix", queries.shape[0], count, rows, width)
        if _proven(key, per_row, batched, lambda whole: [whole[:, r:r + 1] for r in range(rows)]):
            return batched()
        return per_row()

    def joined():
        got = library_launches()
        return got if not isinstance(got, list) else mx.concatenate(got, axis=1)

    one = exact_read(queries.astype(mx.float32), stack, joined)
    return one if one is not None else library_launches()


_message_rows = weakref.WeakKeyDictionary()


def message_rows_of(message):
    """``message_rows`` of L0's per-visit ``Message`` (``fast/step.py``), computed once and shared
    by the visit's attention input (controllers 0-2) and expert input (controller 3)."""
    rows = _message_rows.get(message)
    if rows is None:
        rows = message_rows(message.stack, message.queries)
        _message_rows[message] = rows
    return rows


def mix(state, xs, ms, forgets, gains, *, parts):
    """Controller forget/gain products and the tanh mix for every source and panel row."""
    rows, controllers, width = xs.shape
    f = list(forgets) + [forgets[-1]] * (3 - len(forgets))
    h = list(gains) + [gains[-1]] * (3 - len(gains))
    w_dtype = f[0].dtype
    if any(a.dtype != w_dtype for a in (*f, *h)):
        w_dtype = mx.float32
        f = [a if a.dtype == mx.float32 else a.astype(mx.float32) for a in f]
        h = [a if a.dtype == mx.float32 else a.astype(mx.float32) for a in h]
    shapes = [(rows, controllers, width), (rows, controllers, width // 128) if parts else (1,)]
    dtypes = [mx.float32, mx.float32]
    outs = _mix_kernel()(
        inputs=[state, xs, ms, *f, *h],
        template=[("WT", w_dtype), ("W", rows), ("NC", controllers), ("D", width), ("PARTS_OUT", bool(parts))],
        grid=(controllers * (width // _MIX_COLS) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    return outs if parts else outs[:1]


def mlp_source(layer, partial, closed, messages=None, message_queries=None, *, rows=None):
    """RC6's ``ffn`` (``model.py`` 524-532): MLP depth read, then the MLP controller, before the norm.

    ``partial`` ``(1, W, D)`` f32 from stage B/C; ``closed`` including this layer's boundary
    append; on passes 2 and 3 the message stack and queries, or the visit's exact message
    ``rows`` (``message_rows``) when stage A already read them. Returns ``(1, W, D)`` float32.
    One launch on the first pass, two on passes 2 and 3.
    """
    from .attn_input import count_route

    sixteen = {c.dtype for c in closed} | ({partial.dtype} - {mx.float32})
    if len(sixteen) > 1 or not sixteen <= set(_STREAM_TYPES) or partial.dtype not in (*_STREAM_TYPES, mx.float32):
        # RC6's read and controller round to the stream's dtype; these kernels round to that one
        # 16-bit type (bf16, or float16 on the FP16 packs).
        count_route("refused:mlp_stream_dtype")
        raise RuntimeError("the fused MLP read serves one 16-bit stream type (bf16 or float16)")
    width = partial.shape[-1]
    count = partial.shape[-2]
    loop = messages is not None or rows is not None
    count_route("fused:mlp_" + ("loop" if loop else "first"))
    if not loop:
        out = read(partial, closed, layer.mlp_query, layer.eps, mode=1)
        return out[0].reshape(1, count, width)
    if rows is None:
        rows = message_rows(messages, message_queries)
    ctrl = layer.controllers[3]
    fused = read_ctrl_mix(
        partial, closed, layer.mlp_query, layer.eps,
        messages=rows, downs=[ctrl.down], forgets=[ctrl.forget], gains_fg=[ctrl.gain],
        msg_base=3, controllers=1, norm_out=False,
    )
    if fused is not None:
        count_route("fused:mlp_loop_1launch")
        return fused.reshape(1, count, width)
    state, xs, ms = read(partial, closed, layer.mlp_query, layer.eps, mode=2, messages=rows,
                         downs=[ctrl.down], msg_base=3, controllers=1)
    (h,) = mix(state, xs, ms, [ctrl.forget], [ctrl.gain], parts=False)
    return h.reshape(1, count, width)


def stage_expert_input(layer, partial, closed, message, panel):
    """Drop-in for ``fast.step.Stages.expert_input`` (L0's frame): RC6's ``ffn`` before the MLP norm."""
    return mlp_source(layer, partial, closed, rows=None if message is None else message_rows_of(message))
