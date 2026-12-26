"""Fewer launches for the stock commit (lane L7, for lane L0 to wire): the same bytes, one launch
where MLX takes several.

With the committing round off, the commit and the drafter's observe run on MLX between two rounds,
on the dependent chain (the next round reads what they write), and every MLX launch costs the host
its encode: about 380 launches and 2 to 3 ms a round (21 November, the load's own timing). Two of
their pieces are pure copies, or a float32 sum in a fixed order, spread over many small launches:

- ``visit_tails``: a visit's four convolution tails (four in-place slice copies, or a
  concatenation each when fewer rows than the tail are kept) in one launch writing the four new
  tails; 48 visits make 144 fewer launches.
- ``mix``: a drafter mix (each of the four taps converted to float32, multiplied by its weight and
  summed left to right from 0, then MLX's RMS norm) in one launch for the weighted sum: about 15
  fewer launches a mix, four mixes a commit (the three blocks and the Markov head's feature).

Both write the stock operations' bytes: the tails are copies; the sum is taken in the same order
with every product and every sum rounded once, as MLX's separate multiply and add kernels round
them (explicit ``fma(a, b, -0)`` for the product and ``fma(s, 1, p)`` for the sum, so the compiler
cannot contract a product into the sum). ``tests/test_inkling_fast_commit_launches.py`` checks
both bit for bit against the stock operations.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

from . import round as fast_round
from .round_program import _tails_kernel

_METAL = metal_beside(__file__)


_COMMIT_BOUNDS = _METAL["_COMMIT_BOUNDS"]

# Two consecutive visits' four convolution tails in a single Metal launch (25 buffers <= 31).
_TAILS_PAIR = _METAL["_TAILS_PAIR"]

_SELECT_LAST = """
    const uint c = thread_position_in_grid.x;
    if (c >= uint(D)) return;
    const uint k = kept[0];
    if (k > 0u) {
        const uint row = min(k - 1u, uint(ROWS - 1));
        out[c] = mixed[size_t(row) * uint(D) + c];
    } else {
        out[c] = prev_last[c];
    }
"""


@lru_cache(maxsize=1)
def _commit_bounds_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_commit_bounds",
        input_names=["packet", "stops", "remaining"],
        output_names=["kept_emitted", "max_keep"],
        source=_COMMIT_BOUNDS,
    )


@lru_cache(maxsize=1)
def _tails_pair_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_l7_tails_pair",
        input_names=[
            "ta0", "ta1", "ta2", "ta3", "pa0", "pa1", "pa2", "pa3",
            "tb0", "tb1", "tb2", "tb3", "pb0", "pb1", "pb2", "pb3",
            "kept",
        ],
        output_names=["oa0", "oa1", "oa2", "oa3", "ob0", "ob1", "ob2", "ob3"],
        source=_TAILS_PAIR,
    )


@lru_cache(maxsize=1)
def _select_last_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_l7_select_last",
        input_names=["mixed", "prev_last", "kept"],
        output_names=["out"],
        source=_SELECT_LAST,
    )


def commit_bounds(packet, rows: int, stops, remaining):
    """One-launch exact walk over ``packet`` with stop ids and remaining budget.

    Returns ``(kept_emitted (2,) uint32, max_keep (1,) uint32)`` where
    ``kept_emitted == [kept, emitted]`` (exact match to ``fast_round.commit_count``
    with the ``packet[1] == 0`` guard) and ``max_keep`` is the strict upper bound
    enforced inside ``commit_kv_pair`` so rejected or post-stop rows are never committed.
    """
    rows = int(rows)
    if not isinstance(stops, mx.array):
        stops = mx.array([int(t) for t in stops] or [-2], mx.int32)
    else:
        stops = stops.astype(mx.int32).reshape(-1)
    if not isinstance(remaining, mx.array):
        remaining = mx.array([int(remaining)], mx.int32)
    else:
        remaining = remaining.astype(mx.int32).reshape(1)
    if mx.default_device() == mx.gpu and mx.metal.is_available() and rows <= 32:
        return _commit_bounds_kernel()(
            inputs=[packet.astype(mx.int32), stops, remaining],
            template=[("ROWS", rows), ("NSTOPS", int(stops.shape[0]))],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(2,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
    # Exact CPU / wide fallback matching the Metal kernel bit for bit.
    n = mx.maximum(packet[0].astype(mx.int32), mx.array(0, mx.int32))
    status_ok = packet[1].astype(mx.int32) == mx.array(0, mx.int32)
    rem_pos = mx.maximum(remaining[0].astype(mx.int32), mx.array(0, mx.int32))
    tokens = packet[2 : 2 + rows].astype(mx.int32)
    idx = mx.arange(rows, dtype=mx.int32)
    hit = mx.any(tokens[:, None] == stops[None, :], axis=1) & (idx <= n)
    first = mx.where(mx.any(hit), mx.argmax(hit.astype(mx.int32)).astype(mx.int32), mx.array(rows, mx.int32))
    emitted = mx.maximum(mx.minimum(mx.minimum(n + 1, rem_pos), first + 1), mx.array(0, mx.int32))
    active = status_ok & (rem_pos > 0)
    raw_kept = mx.where(active, mx.minimum(1 + mx.minimum(n, emitted), mx.array(rows, mx.int32)), mx.array(0, mx.int32))
    bound = mx.where(
        active,
        mx.minimum(mx.array(rows, mx.int32), mx.minimum(rem_pos + 1, first + 2)),
        mx.array(0, mx.int32),
    )
    kept_emitted = mx.stack([raw_kept.astype(mx.uint32), emitted.astype(mx.uint32)])
    return kept_emitted, bound.astype(mx.uint32).reshape(1)


def tails_pair(tails_a, rows_a, tails_b, rows_b, kept):
    """Update two visits' four convolution tails in a single Metal launch (or CPU fallback)."""
    if len(tails_a) != 4 or len(rows_a) != 4 or len(tails_b) != 4 or len(rows_b) != 4:
        raise ValueError("each visit has four convolution tails")
    keep = int(tails_a[0].shape[1])
    if int(tails_b[0].shape[1]) != keep:
        raise ValueError("paired visits must share convolution tail length")
    kept_u = kept.astype(mx.uint32).reshape(1) if isinstance(kept, mx.array) else fast_round._const([int(kept)], mx.uint32)
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        wa = [int(t.shape[-1]) for t in tails_a]
        wb = [int(t.shape[-1]) for t in tails_b]
        total = keep * (sum(wa) + sum(wb))
        outs = _tails_pair_kernel()(
            inputs=[*tails_a, *rows_a, *tails_b, *rows_b, kept_u],
            template=[
                ("KEEP", keep),
                ("A0", wa[0]), ("A1", wa[1]), ("A2", wa[2]), ("A3", wa[3]),
                ("B0", wb[0]), ("B1", wb[1]), ("B2", wb[2]), ("B3", wb[3]),
            ],
            grid=(total, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[t.shape for t in (*tails_a, *tails_b)],
            output_dtypes=[t.dtype for t in (*tails_a, *tails_b)],
        )
        return outs[:4], outs[4:]

    def _cpu_tails(tails, rows):
        k = int(kept_u.item())
        out = []
        for t, p in zip(tails, rows):
            if k <= 0:
                out.append(t)
            elif k >= keep:
                out.append(p[:, k - keep : k, :])
            else:
                out.append(mx.concatenate([t[:, k:, :], p[:, :k, :]], axis=1))
        return out

    return _cpu_tails(tails_a, rows_a), _cpu_tails(tails_b, rows_b)


def select_last_row(mixed, prev_last, kept):
    """Select ``mixed[:, kept - 1 : kept, :]`` when ``kept > 0`` else ``prev_last`` in 1 launch."""
    rows, width = int(mixed.shape[1]), int(mixed.shape[2])
    kept_u = kept.astype(mx.uint32).reshape(1) if isinstance(kept, mx.array) else fast_round._const([int(kept)], mx.uint32)
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        return _select_last_kernel()(
            inputs=[mixed, prev_last, kept_u],
            template=[("ROWS", rows), ("D", width)],
            grid=(width, 1, 1),
            threadgroup=(min(256, width), 1, 1),
            output_shapes=[prev_last.shape],
            output_dtypes=[prev_last.dtype],
        )[0]
    k = int(kept_u.item())
    if k > 0:
        idx = min(k - 1, rows - 1)
        return mixed[:, idx : idx + 1, :].astype(prev_last.dtype)
    return prev_last

_MIX = """
    uint gid = thread_position_in_grid.x;
    if (gid >= N) return;
    float s = 0.0f;
    s = metal::fma(s, 1.0f, metal::fma(float(h0[gid]), float(w[0]), -0.0f));
    s = metal::fma(s, 1.0f, metal::fma(float(h1[gid]), float(w[1]), -0.0f));
    s = metal::fma(s, 1.0f, metal::fma(float(h2[gid]), float(w[2]), -0.0f));
    s = metal::fma(s, 1.0f, metal::fma(float(h3[gid]), float(w[3]), -0.0f));
    out[gid] = s;
"""


@lru_cache(maxsize=None)
def _mix_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_l7_mix4",
        input_names=["h0", "h1", "h2", "h3", "w"],
        output_names=["out"],
        source=_MIX,
    )


def visit_tails(tails, rows, kept: int):
    """The four new convolution tails of one visit after ``kept`` committed rows: the stock
    commit's ``tail[:, :, :] = rows[:, kept - keep : kept]`` (``kept >= keep``) or
    ``concatenate([tail[:, kept:], rows[:, :kept]])``, for the four slots in one launch.
    ``tails``: the visit's four tails ``(1, keep, W_s)``; ``rows``: the verified rows of each slot
    ``(1, R, W_s)``. Returns four new arrays (the tails are small: no in-place write needed)."""
    if len(tails) != 4 or len(rows) != 4:
        raise ValueError("a visit has four convolution tails")
    keep = int(tails[0].shape[1])
    widths = [int(t.shape[-1]) for t in tails]
    return _tails_kernel()(
        inputs=[*tails, *rows, fast_round._const([int(kept)], mx.uint32)],
        template=[("KEEP", keep), ("W0", widths[0]), ("W1", widths[1]), ("W2", widths[2]), ("W3", widths[3])],
        grid=(keep * sum(widths), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[t.shape for t in tails],
        output_dtypes=[t.dtype for t in tails],
    )


# Lane F1: the whole drafter mix in one launch, one threadgroup a row: the same four-tap sum (each
# product and each sum rounded once, from 0.0), then MLX's single-row RMS norm of that float32 row
# as lane L1's read kernel reproduces it (4 values a thread, simd_sum, the simdgroup totals summed
# zero-padded, precise::rsqrt), the gain applied as the norm applies it (w * (x * inv)) and the bf16
# cast; the blend row is read in the launch (no gather), the gain read as float (no cast launch).
_MIX_NORM = _METAL["_MIX_NORM"]


@lru_cache(maxsize=None)
def _mix_norm_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_f1_draft_mix",
        input_names=["h0", "h1", "h2", "h3", "blend", "gain"],
        output_names=["out"],
        source=_MIX_NORM,
    )


def mix_norm(features, blend, row: int, norm_weight, eps: float):
    """``Drafter.mix`` whole, one launch: ``rms_norm(sum_i(h_i.astype(f32) * blend[row, i]),
    norm_weight, eps).astype(T)`` for four 16-bit taps ``(1, R, D)`` (bf16 or float16, D a
    multiple of 128 up to 4,096), a matching ``blend`` ``(B, 4)`` and gain; None where it does
    not apply."""
    import struct

    stream = features[0].dtype if len(features) == 4 else None
    if (stream not in (mx.bfloat16, mx.float16)
            or any(h.dtype != stream or h.shape != features[0].shape for h in features)
            or blend.dtype != stream or blend.ndim != 2 or blend.shape[1] != 4
            or norm_weight.dtype != stream):
        return None
    width = int(features[0].shape[-1])
    if width % 128 or width > 4096 or norm_weight.size != width:
        return None
    rows = features[0].size // width
    row = int(row) % int(blend.shape[0])
    tpg = -(-(width // 4) // 32) * 32
    try:
        return _mix_norm_kernel()(
            inputs=[*features, blend, norm_weight],
            template=[("T", stream), ("D", width), ("TPG", tpg), ("ROW", row),
                      ("EPS", struct.unpack("<I", struct.pack("<f", eps))[0])],
            grid=(rows * tpg, 1, 1),
            threadgroup=(tpg, 1, 1),
            output_shapes=[features[0].shape],
            output_dtypes=[stream],
        )[0]
    except launch_limits.GroupRefused:  # issue #706: the caller's four-tap mix and norm serve instead
        return None


def mix(features, weights, norm_weight, eps: float):
    """``Drafter.mix``: ``rms_norm(sum(h.astype(float32) * w.astype(float32)), norm_weight, eps)``
    in the taps' dtype, with the weighted sum of the four taps in one launch. ``features``: four
    taps of one shape; ``weights``: their four mixing weights (a row of the drafter's blend)."""
    if len(features) != 4:
        raise ValueError("the drafter mixes four taps")
    dtype = features[0].dtype
    shape = features[0].shape
    n = 1
    for d in shape:
        n *= int(d)
    mixed = _mix_kernel()(
        inputs=[*features, weights.reshape(-1)],
        template=[("N", n)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )[0]
    return mx.fast.rms_norm(mixed, norm_weight, eps).astype(dtype)


__all__ = ["commit_bounds", "mix", "mix_norm", "select_last_row", "tails_pair", "visit_tails"]
