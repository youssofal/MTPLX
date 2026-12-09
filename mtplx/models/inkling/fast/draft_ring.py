"""A drafter window block's observe of several rows written straight into its ring (lane F1).

After a round keeps two or more rows, the drafter observes them: each window block appends their
keys and values through the generic rotating cache, which puts the ring in time order, trims it and
joins the new rows (copies of the whole window), leaving an array longer than the window. The next
round's ``round_program.draft_inputs`` then finds no ring there and rebuilds one
(``round_program._make_ring``: the last ``window`` rows in time order at slots 0.., ``_idx`` the row
count) and evaluates it on the spot: a host wait between every multi-row round and the next, behind
the GPU's copies.

Here the observe writes that rebuilt ring directly, in one launch for the keys and values of a
block: slot ``s`` of the new ring holds the row of time index ``total - rows + s`` (``rows`` = the
ring's valid rows after the observe), read from the old ring's slot of that row or from the new rows,
zeros past ``rows`` (a ring not yet full), exactly the arrays and counters ``_make_ring`` leaves after
``update_and_fetch``. Bytes are moved, nothing is computed, so the drafter's state, its later
attention and its proposals are unchanged (class A); the next round finds a ring and evaluates
nothing. A single row (the cache's in-place write, already a ring), an entry that is not a full-size
ring, another dtype or a CPU run keeps the generic path; the first call of each shape is checked
against the generic path on copies, bit for bit (counted ``fallback.draft_ring.<why>``).
``MTPLX_INKLING_DRAFT_RING=0`` turns it off.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache

import mlx.core as mx
from .. import launch_limits

from .routes import count

_VERDICT: dict = {}

_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    if (gid >= H * W * D) return;
    const uint d = gid % D, s = (gid / D) % W, h = gid / (D * W);
    const uint offset = meta[0], newest = meta[1], total = meta[2];
    const uint rows = metal::min(total, uint(W));
    TK kv = TK(0);
    TV vv = TV(0);
    if (s < rows) {
        const uint c = total - rows + s;                   // the row's time index
        if (c < offset) {
            const uint back = (offset - 1 - c) % W;           // rows between it and the newest
            const size_t at = (size_t(h) * W + (newest + W - back) % W) * D + d;
            kv = old_k[at];
            vv = old_v[at];
        } else {
            const size_t at = (size_t(h) * K + (c - offset)) * D + d;
            kv = new_k[at];
            vv = new_v[at];
        }
    }
    out_k[gid] = kv;
    out_v[gid] = vv;
"""


def enabled() -> bool:
    return os.environ.get("MTPLX_INKLING_DRAFT_RING", "1").strip().lower() not in ("0", "off", "false", "no", "")


@lru_cache(maxsize=1)
def _kernel():
    return launch_limits.kernel(name="mtplx_inkling_f1_draft_ring", input_names=["old_k", "old_v", "new_k", "new_v",
                                                                                 "meta"],
                                output_names=["out_k", "out_v"], source=_SOURCE)


def _same(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.array_equal(mx.contiguous(a).view(view), mx.contiguous(b).view(view)).item())


def _ring(entry, keys, values):
    """(new keys, new values, offset, _idx) of the rebuilt ring, lazily."""
    window = entry.max_size
    heads, kept, dim = keys.shape[1], keys.shape[2], keys.shape[3]
    offset = int(entry.offset)
    total = offset + kept
    newest = (int(entry._idx) - 1) % window
    meta = mx.array([offset, newest, total], mx.uint32)
    out_k, out_v = _kernel()(
        inputs=[entry.keys, entry.values, keys, values, meta],
        template=[("TK", entry.keys.dtype), ("TV", entry.values.dtype), ("H", heads), ("W", window), ("D", dim),
                  ("K", kept)],
        grid=(heads * window * dim, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[entry.keys.shape, entry.values.shape],
        output_dtypes=[entry.keys.dtype, entry.values.dtype],
    )
    return out_k, out_v, total, min(total, window)


def _generic(entry, keys, values):
    """The generic path on a copy of ``entry``: update_and_fetch, then draft_inputs' ring rebuild."""
    from .round_program import _make_ring

    twin = copy.copy(entry)
    twin.update_and_fetch(keys, values)
    _make_ring(twin, entry.max_size)
    return twin.keys, twin.values, int(twin.offset), int(twin._idx)


def observe_rows(entry, keys, values) -> bool:
    """Write ``keys``, ``values`` ``(1, H, K, D)`` (K >= 2, the observed rows, rotated) into a window
    block's ring as ``update_and_fetch`` and the next round's ring rebuild would leave it. True when
    done here; False when the caller must take the generic path (nothing changed)."""
    from .round_program import _is_ring

    window = getattr(entry, "max_size", None)
    why = None
    if not enabled():
        return False
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        why = "device"
    elif (window is None or entry.keys is None or keys.ndim != 4 or keys.shape[2] < 2 or keys.shape[2] > window
          or values.shape[:3] != keys.shape[:3]):
        why = "shape"
    elif getattr(entry, "keep", 0) or entry.keys.shape[2] != window or entry.keys.shape[:2] != keys.shape[:2]:
        why = "not_a_ring"
    elif entry.keys.dtype != keys.dtype or entry.values.dtype != values.dtype or entry.keys.shape[3] != keys.shape[3]:
        why = "dtype"
    elif not _is_ring(entry, window):
        why = "not_a_ring"
    if why is not None:
        count(f"fallback.draft_ring.{why}")
        return False
    key = (keys.shape[1], window, keys.shape[3], keys.shape[2], str(keys.dtype), int(entry.offset) >= window)
    verdict = _VERDICT.get(key)
    if verdict is None:
        try:
            ours = _ring(entry, keys, values)
            stock = _generic(entry, keys, values)
            mx.eval(ours[0], ours[1], stock[0], stock[1])
            verdict = _same(ours[0], stock[0]) and _same(ours[1], stock[1]) and ours[2:] == stock[2:]
        except (RuntimeError, ValueError):
            verdict = False
        _VERDICT[key] = verdict
        from .attn_input import count_route

        count_route(("proved:" if verdict else "refused:") + "draft_ring_" + "_".join(map(str, key)))
    if not verdict:
        count("fallback.draft_ring.differs")
        return False
    entry.keys, entry.values, entry.offset, entry._idx = _ring(entry, keys, values)
    return True


# ---------------------------------------------------------------------------
# Toggleable Inkling Draft-Ring Experiment:
# Split/Wrap + Ragged-Slot + Child-Relative-Position Ring Observation & Attention
# Existing W8 observe_rows above remains the untouched B1 bit-parity oracle.
# ---------------------------------------------------------------------------

EXP_SPLIT_WRAP_ENV = "MTPLX_INKLING_EXP_DRAFT_RING_SPLIT_WRAP"
_ON_VALUES = ("1", "on", "true", "yes")


def split_wrap_enabled() -> bool:
    """Whether experimental split/wrap + ragged-slot draft ring ops are opted in (default OFF)."""
    return os.environ.get(EXP_SPLIT_WRAP_ENV, "0").strip().lower() in _ON_VALUES


def ring_split_wrap_segments(valid_count: int, newest: int, window: int) -> list[tuple[int, int, int]]:
    """Decompose circular ring logical history ``[0, valid_count)`` into 0, 1, or 2 physical slices.

    Returns ``[(phys_start, log_start, seg_len), ...]`` such that physical slot
    ``phys_start + i`` holds logical key ``log_start + i`` with zero wrap inside any slice.
    """
    cap = max(0, int(window))
    vc = max(0, min(int(valid_count), cap))
    if vc == 0 or cap == 0:
        return []
    ring_start = ((int(newest) + 1 - vc) % cap + cap) % cap
    seg1_len = min(vc, cap - ring_start)
    seg2_len = vc - seg1_len
    out = [(ring_start, 0, seg1_len)]
    if seg2_len > 0:
        out.append((0, seg1_len, seg2_len))
    return out


_RAGGED_RING_UPDATE_SOURCE = r"""
    // Multi-slot ragged split/wrap circular ring update (zero host loops, zero WAW):
    // For each slot b in [0..B), writes kept[b] accepted rows (optionally gathered via
    // path_rows[b, 0..kept-1]) into physical circular slots (newest[b] + 1 + i) % W,
    // leaving all non-overwritten slots untouched (or rebased chronologically when REBASE=true).
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint per_slot = uint(H) * uint(W) * uint(D);
    if (gid >= per_slot || b >= uint(B)) return;

    const uint d = gid % uint(D);
    const uint s = (gid / uint(D)) % uint(W);
    const uint h = gid / (uint(D) * uint(W));

    const uint offset = offsets[b];
    const uint nw = newest_in[b];
    const uint kept = metal::min(kept_in[b], uint(K));
    const uint total = offset + kept;
    const uint rows = metal::min(total, uint(W));
    const size_t slot_base = (size_t(b) * uint(H) + size_t(h)) * uint(W);
    const size_t new_base = (size_t(b) * uint(H) + size_t(h)) * uint(K);

    if (REBASE) {
        // Chronological rebase into [0..rows), matching W8 observe_rows / _make_ring bit-for-bit!
        TK kv = TK(0);
        TV vv = TV(0);
        if (s < rows) {
            const uint c = total - rows + s;
            if (c < offset) {
                const uint back = (offset - 1u - c) % uint(W);
                const uint phys = (nw + uint(W) - back) % uint(W);
                const size_t at = (slot_base + size_t(phys)) * uint(D) + size_t(d);
                kv = old_k[at];
                vv = old_v[at];
            } else {
                const uint rel_i = c - offset;
                const uint src_r = HAS_PATH ? uint(path_rows[b * uint(K) + rel_i]) : rel_i;
                const size_t at = (new_base + size_t(src_r)) * uint(D) + size_t(d);
                kv = new_k[at];
                vv = new_v[at];
            }
        }
        const size_t out_at = (slot_base + size_t(s)) * uint(D) + size_t(d);
        out_k[out_at] = kv;
        out_v[out_at] = vv;
    } else {
        // True circular in-place-compatible split/wrap placement:
        // write accepted row i in [0..kept) at physical slot (nw + 1 + i) % W; keep all other slots.
        const size_t cur_at = (slot_base + size_t(s)) * uint(D) + size_t(d);
        TK kv = old_k[cur_at];
        TV vv = old_v[cur_at];
        if (kept > 0u) {
            const uint start = (offset == 0u) ? 0u : ((nw + 1u) % uint(W));
            const uint delta = (s + uint(W) - start) % uint(W);
            if (delta < kept) {
                // If kept > W (impossible since kept <= K <= W), delta is unique in [0..kept).
                const uint src_r = HAS_PATH ? uint(path_rows[b * uint(K) + delta]) : delta;
                const size_t at = (new_base + size_t(src_r)) * uint(D) + size_t(d);
                kv = new_k[at];
                vv = new_v[at];
            }
        }
        out_k[cur_at] = kv;
        out_v[cur_at] = vv;
    }
"""

_RING_ATTEND_SW_SOURCE = r"""
    // Pure-Metal split/wrap + ragged-slot + child-relative-position ring attention.
    // Grid: (32 * QH, W_OWN, B); Threadgroup: (32, 1, 1) -> one simdgroup per (b, q_row, q_head).
    // Walks Segment 1 [ring_start..CAP), Segment 2 [0..seg2_len), then own/tree rows [0..W_OWN).
    const int qh = int(threadgroup_position_in_grid.x);
    const int qr = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;
    if (qh >= QH || qr >= W_OWN || b >= B) return;

    const int kh = qh / G;
    const int valid_count = metal::min(int(valid_counts[b]), CAP);
    const int nw = int(newest_in[b]);
    const int win = WINDOW_SIZE;

    const int dep_q = HAS_CHILD_POS ? int(child_rel_pos[b * W_OWN + qr]) : qr;
    const uint amask_q = HAS_ANC_MASK ? anc_masks[b * W_OWN + qr] : 0u;
    if (!HAS_CHILD_POS) { (void)child_rel_pos; }
    if (!HAS_ANC_MASK) { (void)anc_masks; }

    constexpr int ELEMS = D / 32;
    const float scale = as_type<float>(uint(SCALE_BITS));
    float qv[ELEMS];
    const size_t q_base = ((size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(D);
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(q[q_base + size_t(lane * ELEMS + e)]) * scale;
    }

    float rel_v[HAS_REL ? RD : 1];
    if (HAS_REL) {
        const size_t r_base = ((size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(RD);
        #pragma clang loop unroll(full)
        for (int rd = 0; rd < RD; ++rd) {
            rel_v[rd] = float(rel[r_base + size_t(rd)]);
        }
    } else {
        (void)rel;
        (void)rel_basis;
        (void)rel_v;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    if (HAS_SINK) {
        m_run = float(sink[(size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)]);
        l_run = 1.0f;
    } else {
        (void)sink;
    }

    float acc_o[ELEMS];
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) acc_o[e] = 0.0f;

    // 1. Committed ring history decomposed into Segment 1 and Segment 2 (no modulo in inner loop!).
    const int ring_start = (valid_count > 0 && CAP > 0)
        ? (((nw + 1 - valid_count) % CAP + CAP) % CAP)
        : 0;
    const int seg1_len = (valid_count > 0) ? metal::min(valid_count, CAP - ring_start) : 0;
    const int seg2_len = valid_count - seg1_len;
    const size_t ring_base = (size_t(b) * size_t(KH) + size_t(kh)) * size_t(CAP);

    for (int seg = 0; seg < 2; ++seg) {
        const int seg_len = (seg == 0) ? seg1_len : seg2_len;
        if (seg_len <= 0) continue;
        const int phys0 = (seg == 0) ? ring_start : 0;
        const int log0 = (seg == 0) ? 0 : seg1_len;
        for (int i = 0; i < seg_len; ++i) {
            const int dist = (valid_count - (log0 + i)) + dep_q;
            if (win > 0 && (dist < 0 || dist >= win)) continue;
            const size_t kv_off = (ring_base + size_t(phys0 + i)) * size_t(D) + size_t(lane * ELEMS);
            float dot_p = 0.0f;
            float vd[ELEMS];
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                dot_p = metal::fma(qv[e], float(ring_k[kv_off + size_t(e)]), dot_p);
                vd[e] = float(ring_v[kv_off + size_t(e)]);
            }
            float bias = 0.0f;
            if (HAS_REL && dist >= 0 && dist < EXTENT) {
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const size_t idx = REL_BASIS_T
                        ? (size_t(dist) * size_t(RD) + size_t(rd))
                        : (size_t(rd) * size_t(EXTENT) + size_t(dist));
                    bias = metal::fma(rel_v[rd], float(rel_basis[idx]), bias);
                }
            }
            const float sc = simd_sum(dot_p) + bias;
            const float m_new = metal::max(m_run, sc);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_new == m_run) ? 1.0f : metal::fast::exp(m_run - m_new));
            const float p = metal::fast::exp(sc - m_new);
            l_run = metal::fma(l_run, alpha, p);
            m_run = m_new;
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                acc_o[e] = metal::fma(acc_o[e], alpha, p * vd[e]);
            }
        }
    }

    // 2. Own / Tree rows [0..W_OWN) with child-relative distance & optional ancestor mask.
    const size_t own_base = (size_t(b) * size_t(KH) + size_t(kh)) * size_t(W_OWN);
    for (int c = 0; c < W_OWN; ++c) {
        const int dep_c = HAS_CHILD_POS ? int(child_rel_pos[b * W_OWN + c]) : c;
        const int dist = dep_q - dep_c;
        bool vis = false;
        if (HAS_ANC_MASK) {
            vis = (((amask_q >> uint(c)) & 1u) != 0u) && (win <= 0 || (dist >= 0 && dist < win));
        } else {
            vis = (c <= qr) && (dist >= 0) && (win <= 0 || dist < win);
        }
        if (!vis) continue;
        const size_t kv_off = (own_base + size_t(c)) * size_t(D) + size_t(lane * ELEMS);
        float dot_p = 0.0f;
        float vd[ELEMS];
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            dot_p = metal::fma(qv[e], float(own_k[kv_off + size_t(e)]), dot_p);
            vd[e] = float(own_v[kv_off + size_t(e)]);
        }
        float bias = 0.0f;
        if (HAS_REL && dist >= 0 && dist < EXTENT) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                const size_t idx = REL_BASIS_T
                    ? (size_t(dist) * size_t(RD) + size_t(rd))
                    : (size_t(rd) * size_t(EXTENT) + size_t(dist));
                bias = metal::fma(rel_v[rd], float(rel_basis[idx]), bias);
            }
        }
        const float sc = simd_sum(dot_p) + bias;
        const float m_new = metal::max(m_run, sc);
        const float alpha = (m_run == -INFINITY) ? 0.0f
                          : ((m_new == m_run) ? 1.0f : metal::fast::exp(m_run - m_new));
        const float p = metal::fast::exp(sc - m_new);
        l_run = metal::fma(l_run, alpha, p);
        m_run = m_new;
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            acc_o[e] = metal::fma(acc_o[e], alpha, p * vd[e]);
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) {
        out[q_base + size_t(lane * ELEMS + e)] = static_cast<T>(acc_o[e] * inv_l);
    }
"""


@lru_cache(maxsize=1)
def _ragged_ring_update_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_draft_ring_ragged_update",
        input_names=["old_k", "old_v", "new_k", "new_v", "offsets", "newest_in", "kept_in", "path_rows"],
        output_names=["out_k", "out_v"],
        source=_RAGGED_RING_UPDATE_SOURCE,
    )


@lru_cache(maxsize=1)
def _ring_attend_sw_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_draft_ring_attend_sw",
        input_names=[
            "q", "ring_k", "ring_v", "own_k", "own_v",
            "valid_counts", "newest_in", "child_rel_pos", "anc_masks",
            "rel", "rel_basis", "sink",
        ],
        output_names=["out"],
        source=_RING_ATTEND_SW_SOURCE,
    )


def observe_rows_ragged(
    ring_k: mx.array,
    ring_v: mx.array,
    new_k: mx.array,
    new_v: mx.array,
    offsets: mx.array | list[int],
    newest: mx.array | list[int],
    kept_counts: mx.array | list[int],
    *,
    path_rows: mx.array | None = None,
    rebase: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Multi-slot ragged split/wrap circular ring update in one Metal launch.

    Args:
        ring_k, ring_v: ``(B, H, W, D)`` circular rings.
        new_k, new_v: ``(B, H, K, D)`` candidate rows (chain or tree).
        offsets: ``(B,)`` ``uint32`` logical token counts before commit.
        newest: ``(B,)`` ``uint32`` current newest physical ring slot per batch slot.
        kept_counts: ``(B,)`` ``uint32`` ragged accepted row counts per slot (``0..K``).
        path_rows: optional ``(B, K)`` ``int32`` tree path row indices per slot.
        rebase: if True, chronologically rebase slots ``[0..min(total, W))`` (matches W8
            ``observe_rows`` bit-for-bit); if False, keep true circular wrap slots.

    Returns:
        ``(out_k, out_v, new_offsets, new_newest, new_valid_counts)``.
    """
    bsz, heads, window, dim = (int(x) for x in ring_k.shape)
    kept_max = int(new_k.shape[2])
    if kept_max > window:
        raise ValueError(f"new_k rows {kept_max} exceed ring window {window}")
    off_u = mx.contiguous(
        (offsets if isinstance(offsets, mx.array) else mx.array(offsets, mx.uint32)).astype(mx.uint32).reshape(bsz)
    )
    nw_u = mx.contiguous(
        (newest if isinstance(newest, mx.array) else mx.array(newest, mx.uint32)).astype(mx.uint32).reshape(bsz)
    )
    kp_u = mx.contiguous(
        (kept_counts if isinstance(kept_counts, mx.array) else mx.array(kept_counts, mx.uint32))
        .astype(mx.uint32)
        .reshape(bsz)
    )
    has_path = path_rows is not None
    path_arr = (
        mx.contiguous(path_rows.astype(mx.int32).reshape(bsz, kept_max))
        if has_path
        else mx.zeros((bsz, kept_max), dtype=mx.int32)
    )

    u_kmax = mx.array(kept_max, dtype=mx.uint32)
    u_win = mx.array(window, dtype=mx.uint32)
    u_one = mx.array(1, dtype=mx.uint32)
    u_zero = mx.array(0, dtype=mx.uint32)
    eff_k = mx.minimum(kp_u, u_kmax)
    new_offsets = off_u + eff_k
    new_valid = mx.minimum(new_offsets, u_win)
    if rebase:
        new_newest = mx.where(new_valid > 0, new_valid - u_one, u_zero)
    else:
        start_slot = mx.where(off_u == 0, u_zero, (nw_u + u_one) % u_win)
        new_newest = mx.where(
            eff_k > 0,
            (start_slot + eff_k - u_one) % u_win,
            nw_u,
        )

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        count("exp.inkling.draft_ring.fallback.cpu")
        out_k_list, out_v_list = [], []
        off_l, nw_l, kp_l = off_u.tolist(), nw_u.tolist(), kp_u.tolist()
        pr_l = path_arr.tolist() if has_path else None
        for b in range(bsz):
            o_b, n_b, k_b = int(off_l[b]), int(nw_l[b]), min(int(kp_l[b]), kept_max)
            tot = o_b + k_b
            rows_b = min(tot, window)
            if rebase:
                ok_slots, ov_slots = [], []
                for s in range(window):
                    if s < rows_b:
                        c = tot - rows_b + s
                        if c < o_b:
                            phys = (n_b + window - ((o_b - 1 - c) % window)) % window
                            ok_slots.append(ring_k[b, :, phys : phys + 1, :])
                            ov_slots.append(ring_v[b, :, phys : phys + 1, :])
                        else:
                            ri = c - o_b
                            sr = pr_l[b][ri] if pr_l is not None else ri
                            ok_slots.append(new_k[b, :, sr : sr + 1, :])
                            ov_slots.append(new_v[b, :, sr : sr + 1, :])
                    else:
                        ok_slots.append(mx.zeros((heads, 1, dim), dtype=ring_k.dtype))
                        ov_slots.append(mx.zeros((heads, 1, dim), dtype=ring_v.dtype))
                out_k_list.append(mx.concatenate(ok_slots, axis=1))
                out_v_list.append(mx.concatenate(ov_slots, axis=1))
            else:
                rk = mx.array(ring_k[b])
                rv = mx.array(ring_v[b])
                start = 0 if o_b == 0 else ((n_b + 1) % window)
                for i in range(k_b):
                    phys = (start + i) % window
                    sr = pr_l[b][i] if pr_l is not None else i
                    rk[:, phys : phys + 1, :] = new_k[b, :, sr : sr + 1, :]
                    rv[:, phys : phys + 1, :] = new_v[b, :, sr : sr + 1, :]
                out_k_list.append(rk)
                out_v_list.append(rv)
        return mx.stack(out_k_list, axis=0), mx.stack(out_v_list, axis=0), new_offsets, new_newest, new_valid

    count("exp.inkling.draft_ring.ragged_update." + ("rebase" if rebase else "circular"))
    out_k, out_v = _ragged_ring_update_kernel()(
        inputs=[
            mx.contiguous(ring_k),
            mx.contiguous(ring_v),
            mx.contiguous(new_k),
            mx.contiguous(new_v),
            off_u,
            nw_u,
            kp_u,
            path_arr,
        ],
        template=[
            ("TK", ring_k.dtype),
            ("TV", ring_v.dtype),
            ("B", bsz),
            ("H", heads),
            ("W", window),
            ("D", dim),
            ("K", kept_max),
            ("HAS_PATH", bool(has_path)),
            ("REBASE", bool(rebase)),
        ],
        grid=(heads * window * dim, bsz, 1),
        threadgroup=(min(256, heads * window * dim), 1, 1),
        output_shapes=[ring_k.shape, ring_v.shape],
        output_dtypes=[ring_k.dtype, ring_v.dtype],
    )
    return out_k, out_v, new_offsets, new_newest, new_valid


def draft_ring_attend_split_wrap(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    own_k: mx.array,
    own_v: mx.array,
    valid_counts: mx.array | list[int],
    newest: mx.array | list[int],
    *,
    child_rel_pos: mx.array | None = None,
    anc_masks: mx.array | None = None,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    sink: mx.array | None = None,
    window: int | None = None,
    scale: float | None = None,
) -> mx.array:
    """Split/wrap ring attention supporting ragged slots, tree ancestor masks, and child-relative positions.

    Args:
        q: ``(B, W_own, QH, D)`` query tensor.
        ring_k, ring_v: ``(B, KH, CAP, D)`` circular ring KV buffers.
        own_k, own_v: ``(B, KH, W_own, D)`` current panel/tree KV rows.
        valid_counts: ``(B,)`` ``uint32`` ragged committed history counts per slot.
        newest: ``(B,)`` ``uint32`` newest physical slot per batch item.
        child_rel_pos: optional ``(B, W_own)`` ``int32`` child-relative positions from committed boundary.
        anc_masks: optional ``(B, W_own)`` ``uint32`` ancestor bitmasks for tree verification.
        rel, rel_basis: optional relative bias operands ``(B, W_own, QH, RD)`` and ``(RD, EXTENT)``/``(EXTENT, RD)``.
        sink: optional ``(B, W_own, QH)`` per-head attention sink logits.
    """
    import struct

    bsz, w_own, qh, dim = (int(x) for x in q.shape)
    kh, cap = int(ring_k.shape[1]), int(ring_k.shape[2])
    if qh % kh != 0 or dim % 32 != 0:
        raise ValueError(f"draft_ring_attend_split_wrap requires QH%KH==0 and D%32==0, got {qh}/{kh}, D={dim}")
    group = qh // kh
    win = cap if window is None else int(window)
    attn_scale = (dim ** -0.5) if scale is None else float(scale)
    scale_bits = struct.unpack("<I", struct.pack("<f", attn_scale))[0]

    vc_u = mx.contiguous(
        (valid_counts if isinstance(valid_counts, mx.array) else mx.array(valid_counts, mx.uint32))
        .astype(mx.uint32)
        .reshape(bsz)
    )
    nw_u = mx.contiguous(
        (newest if isinstance(newest, mx.array) else mx.array(newest, mx.uint32))
        .astype(mx.uint32)
        .reshape(bsz)
    )
    has_child_pos = child_rel_pos is not None
    child_arr = (
        mx.contiguous(child_rel_pos.astype(mx.int32).reshape(bsz, w_own))
        if has_child_pos
        else mx.zeros((1,), dtype=mx.int32)
    )
    has_anc = anc_masks is not None
    anc_arr = (
        mx.contiguous(anc_masks.astype(mx.uint32).reshape(bsz, w_own))
        if has_anc
        else mx.zeros((1,), dtype=mx.uint32)
    )
    has_rel = (rel is not None) and (rel_basis is not None)
    if has_rel:
        rd = int(rel.shape[-1])
        rb0, rb1 = int(rel_basis.shape[0]), int(rel_basis.shape[1])
        if rb0 == rd:
            rel_basis_t, extent = False, rb1
        elif rb1 == rd:
            rel_basis_t, extent = True, rb0
        else:
            raise ValueError(f"rel_basis shape {tuple(rel_basis.shape)} incompatible with rd={rd}")
        rel_arr = mx.contiguous(rel)
        rb_arr = mx.contiguous(rel_basis)
    else:
        rd, rel_basis_t, extent = 1, False, 1
        rel_arr = mx.zeros((1,), dtype=q.dtype)
        rb_arr = mx.zeros((1,), dtype=q.dtype)

    has_sink = sink is not None
    sink_arr = mx.contiguous(sink) if has_sink else mx.zeros((1,), dtype=q.dtype)

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        count("exp.inkling.draft_ring.attend_sw.fallback.cpu")
        return reference_draft_ring_attend(
            q, ring_k, ring_v, own_k, own_v, vc_u, nw_u,
            child_rel_pos=child_rel_pos, anc_masks=anc_masks,
            rel=rel, rel_basis=rel_basis, sink=sink, window=win, scale=attn_scale,
        )

    count("exp.inkling.draft_ring.attend_sw.dispatched")
    (out,) = _ring_attend_sw_kernel()(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(ring_k),
            mx.contiguous(ring_v),
            mx.contiguous(own_k),
            mx.contiguous(own_v),
            vc_u,
            nw_u,
            child_arr,
            anc_arr,
            rel_arr,
            rb_arr,
            sink_arr,
        ],
        template=[
            ("T", q.dtype),
            ("TB", rb_arr.dtype),
            ("B", bsz),
            ("W_OWN", w_own),
            ("QH", qh),
            ("KH", kh),
            ("G", group),
            ("D", dim),
            ("CAP", cap),
            ("WINDOW_SIZE", win),
            ("RD", rd),
            ("EXTENT", extent),
            ("HAS_CHILD_POS", bool(has_child_pos)),
            ("HAS_ANC_MASK", bool(has_anc)),
            ("HAS_REL", bool(has_rel)),
            ("REL_BASIS_T", bool(rel_basis_t)),
            ("HAS_SINK", bool(has_sink)),
            ("SCALE_BITS", scale_bits),
        ],
        grid=(32 * qh, w_own, bsz),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )
    return out


def reference_draft_ring_attend(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    own_k: mx.array,
    own_v: mx.array,
    valid_counts: mx.array | list[int],
    newest: mx.array | list[int],
    *,
    child_rel_pos: mx.array | None = None,
    anc_masks: mx.array | None = None,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    sink: mx.array | None = None,
    window: int | None = None,
    scale: float | None = None,
) -> mx.array:
    """Exact FP32 MLX reference oracle for split/wrap ragged child-relative ring attention."""
    bsz, w_own, qh, dim = (int(x) for x in q.shape)
    kh, cap = int(ring_k.shape[1]), int(ring_k.shape[2])
    group = qh // kh
    win = cap if window is None else int(window)
    attn_scale = (dim ** -0.5) if scale is None else float(scale)

    vc_l = valid_counts.reshape(-1).tolist() if isinstance(valid_counts, mx.array) else list(valid_counts)
    nw_l = newest.reshape(-1).tolist() if isinstance(newest, mx.array) else list(newest)

    prof_f32 = None
    extent = 0
    if rel is not None and rel_basis is not None:
        rd = int(rel.shape[-1])
        b2 = rel_basis.astype(mx.float32)
        if int(b2.shape[0]) != rd:
            b2 = b2.T
        prof_f32 = rel.astype(mx.float32) @ b2
        extent = int(prof_f32.shape[-1])

    outs = []
    for b in range(bsz):
        vc = max(0, min(int(vc_l[b]), cap))
        nw = int(nw_l[b])
        segs = ring_split_wrap_segments(vc, nw, cap)
        k_parts = [ring_k[b, :, p0 : p0 + ln, :] for p0, _l0, ln in segs]
        v_parts = [ring_v[b, :, p0 : p0 + ln, :] for p0, _l0, ln in segs]
        k_parts.append(own_k[b])
        v_parts.append(own_v[b])
        k_all = mx.repeat(mx.concatenate(k_parts, axis=1), group, axis=0).astype(mx.float32)
        v_all = mx.repeat(mx.concatenate(v_parts, axis=1), group, axis=0).astype(mx.float32)
        qb = q[b].transpose(1, 0, 2).astype(mx.float32)  # (QH, W_own, D)
        scores = (qb @ k_all.transpose(0, 2, 1)) * attn_scale

        deps = (
            [int(x) for x in child_rel_pos.reshape(bsz, w_own)[b].tolist()]
            if child_rel_pos is not None
            else list(range(w_own))
        )
        amasks = (
            [int(x) for x in anc_masks.reshape(bsz, w_own)[b].tolist()]
            if anc_masks is not None
            else None
        )
        total_k = vc + w_own
        row_outs = []
        for r in range(w_own):
            dists, vis = [], []
            for j in range(vc):
                d_val = (vc - j) + deps[r]
                dists.append(d_val)
                vis.append(win <= 0 or (0 <= d_val < win))
            for c in range(w_own):
                d_val = deps[r] - deps[c]
                if amasks is not None:
                    ok = bool((amasks[r] >> c) & 1) and (win <= 0 or (0 <= d_val < win))
                else:
                    ok = (c <= r) and (d_val >= 0) and (win <= 0 or d_val < win)
                dists.append(d_val)
                vis.append(ok)
            sc_r = scores[:, r, :]
            if prof_f32 is not None:
                b_cols = [
                    prof_f32[b, r, :, d_val] if (ok and 0 <= d_val < extent) else mx.zeros((qh,), mx.float32)
                    for d_val, ok in zip(dists, vis)
                ]
                sc_r = sc_r + mx.stack(b_cols, axis=1)
            vis_arr = mx.array(vis, dtype=mx.bool_)[None, :]
            logits = mx.where(vis_arr, sc_r, mx.array(-1e30, mx.float32))
            if sink is not None:
                logits_s = mx.concatenate([logits, sink[b, r, :].astype(mx.float32)[:, None]], axis=1)
                probs = mx.softmax(logits_s, axis=1, precise=True)[:, :total_k]
            else:
                probs = mx.softmax(logits, axis=1, precise=True)
            o_r = (probs[:, None, :] @ v_all)[:, 0, :]  # (QH, D)
            row_outs.append(o_r)
        outs.append(mx.stack(row_outs, axis=0).astype(q.dtype))
    return mx.stack(outs, axis=0)


def draft_ring_metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal compilation checks."""
    return {
        "draft_ring_ragged_update": ("", _RAGGED_RING_UPDATE_SOURCE),
        "draft_ring_attend_sw": ("", _RING_ATTEND_SW_SOURCE),
    }


__all__ = [
    "EXP_SPLIT_WRAP_ENV",
    "draft_ring_attend_split_wrap",
    "draft_ring_metal_sources_for_syntax_check",
    "enabled",
    "observe_rows",
    "observe_rows_ragged",
    "reference_draft_ring_attend",
    "ring_split_wrap_segments",
    "split_wrap_enabled",
]
