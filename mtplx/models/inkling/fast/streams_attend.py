"""Several streams' attention in one launch pair: each row against its own stream's history (the shared step's stage B).

``attend._attend`` runs one stream's panel: the row-grouped partials (``_PARTIALS_WIDE``: a simdgroup a row, 8 rows a
threadgroup, the keys of one residue chain and key/value head) and the merge. The shared verify step used to call it
once per stream and visit (a stream's slices of the panel's queries, profiles and own rows, its history, its
integers): with many streams the Python work of those calls and their launches grew with the streams.

Here one partials launch and one merge launch carry up to ``STREAMS_A_LAUNCH`` streams. The texts are the solo ones
with only the reads' addresses changed (exact-once rewrites, checked when the module loads):

* a row's place: ``seg`` (``stream << 16 | place in its panel``, as the shared step's other kernels read it) gives the
  row's stream and its place in that stream's panel; the place takes the solo row index's part everywhere it decides
  a value (the row's position, how many committed keys it sees, its chain, single or two-pass);
* the panel arrays (queries, profiles, sink logits, gate logits, the partials and the result) are indexed by the
  row's place in the shared panel; its own key and value rows from the first row of its stream;
* each stream's committed keys and values are its own buffers (``kc0`` .. ``kc7``, ``vc0`` .. ``vc7``, one picked
  per row), with its own capacity, position, ring count and newest slot.

Every row runs the same chain loop as in its solo launch on the same keys, so it keeps its bits (the row-grouped and
the whole-panel partials already give the same bits). The shared step checks its first use of every shape against
each stream's ``decode_panel`` (``shared.check``), this stage included. A thread group is 256 threads (partials, at
any number of rows: 8 rows a group) and 1,024 (merge, as the solo merge). Both kernels are made through
``launch_limits.kernel``: a GPU that refuses the merge's group refuses it at the call (``GroupRefused``), and the
shared step then takes each stream's own launches (``fast.shared``), which carry their own routes.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .. import launch_limits
from . import attend as solo

#: Streams one launch pair carries (two buffers each of the 31 a launch binds).
STREAMS_A_LAUNCH = 8


def _rewrite(text, pairs):
    for old, new, times in pairs:
        if text.count(old) != times:
            raise AssertionError(f"expected {times} of {old!r} in the attention text, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def _select(n):
    """Each row's history buffers: the row's stream picks one of ``n`` bound pairs."""
    kc = "kc0" if n == 1 else " : ".join(f"s == {i} ? kc{i}" for i in range(n - 1)) + f" : kc{n - 1}"
    vc = "vc0" if n == 1 else " : ".join(f"s == {i} ? vc{i}" for i in range(n - 1)) + f" : vc{n - 1}"
    return (f"    const device T* kcs = {kc};\n"
            f"    const device T* vcs = {vc};\n"
            "    const size_t kvs2 = 128;                                // a history row (contiguous)\n"
            "    const size_t kvs1 = size_t(caps[s]) * kvs2;             // a key/value head\n")


def _partials_text(n):
    return _rewrite(solo._PARTIALS_WIDE, [
        ("    const int r = RG * rgroup + rl;                         // panel row\n"
         "    if (r >= ROWS) {\n"
         "        return;\n"
         "    }\n",
         "    const int rr = RG * rgroup + rl;                        // row of the shared panel\n"
         "    if (rr >= ROWS) {\n"
         "        return;\n"
         "    }\n"
         "    const uint seg_word = seg[rr];\n"
         "    const int s = int(seg_word >> 16) - GBASE;              // its stream within this launch's group\n"
         "    const int r = int(seg_word & 0xFFFFu);                  // its place in that stream's panel\n"
         "    const int first_row = rr - r;\n" + _select(n), 1),
        ("const int cap = int(kc_shape[2]);", "const int cap = int(caps[s]);", 1),
        ("const int pos0 = int(pos[0]);", "const int pos0 = int(pos[s]);", 1),
        ("const int cnt = int(count[0]);", "const int cnt = int(count[s]);", 1),
        ("const int nw = int(newest[0]);", "const int nw = int(newest[s]);", 1),
        ("q[r * q_strides[1] + (3 * g + h3) * q_strides[2] + 4 * lane + j]",
         "q[rr * 3072 + (3 * g + h3) * 128 + 4 * lane + j]", 1),
        ("const device T* pr = prof + (size_t(r) * 24 + size_t(3 * g)) * 1024;",
         "const device T* pr = prof + (size_t(rr) * 24 + size_t(3 * g)) * 1024;", 1),
        ("const device T* kg = kc + size_t(g) * kc_strides[1];", "const device T* kg = kcs + size_t(g) * kvs1;", 1),
        ("const device T* vg = vc + size_t(g) * vc_strides[1];", "const device T* vg = vcs + size_t(g) * kvs1;", 1),
        ("const device T* krg = kr + size_t(g) * kr_strides[1];",
         "const device T* krg = kr + size_t(g) * kr_strides[1] + size_t(first_row) * kr_strides[2];", 1),
        ("const device T* vrg = vr + size_t(g) * vr_strides[1];",
         "const device T* vrg = vr + size_t(g) * vr_strides[1] + size_t(first_row) * vr_strides[2];", 1),
        ("kc_strides[2]", "kvs2", 3),
        ("vc_strides[2]", "kvs2", 4),
        ("sink[r * sink_strides[1] + (3 * g + h3) * sink_strides[2]]", "sink[rr * 24 + (3 * g + h3)]", 1),
        ("const size_t c = (size_t(r) * 24 + size_t(3 * g + h3)) * BLOCKS + size_t(chain);",
         "const size_t c = (size_t(rr) * 24 + size_t(3 * g + h3)) * BLOCKS + size_t(chain);", 1),
    ])


def _merge_text():
    return _rewrite(solo._MERGE, [
    ("    const int r = int(threadgroup_position_in_grid.y);\n",
     "    const int rr = int(threadgroup_position_in_grid.y);     // row of the shared panel\n"
     "    const uint seg_word = seg[rr];\n"
     "    const int s = int(seg_word >> 16) - GBASE;              // its stream within this launch's group\n"
     "    const int r = int(seg_word & 0xFFFFu);                  // its place in its stream's panel\n", 1),
    ("const int pos0 = int(pos[0]);", "const int pos0 = int(pos[s]);", 1),
    ("const int cnt = int(count[0]);", "const int cnt = int(count[s]);", 1),
    ("const size_t base = (size_t(r) * 24 + size_t(h)) * BLOCKS;",
     "const size_t base = (size_t(rr) * 24 + size_t(h)) * BLOCKS;", 1),
    ("const size_t at = size_t(r) * 3072 + size_t(h) * 128 + size_t(4 * sg + i);",
     "const size_t at = size_t(rr) * 3072 + size_t(h) * 128 + size_t(4 * sg + i);", 1),
    ("gate[r * gate_strides[1] + (h * 128 + 4 * sg + i) * gate_strides[2]]",
     "gate[rr * gate_strides[1] + (h * 128 + 4 * sg + i) * gate_strides[2]]", 1),
    ])


def _texts_hold():
    """None when the solo texts still hold every line the rewrites change (checked once), else what is missing."""
    global _TEXT_CHECK
    if _TEXT_CHECK is None:
        try:
            _partials_text(STREAMS_A_LAUNCH)
            _merge_text()
            _TEXT_CHECK = ""
        except AssertionError as missing:
            _TEXT_CHECK = str(missing)
    return _TEXT_CHECK or None


_TEXT_CHECK = None


@lru_cache(maxsize=None)
def _partials_kernel(n):
    return launch_limits.kernel(
        name=f"mtplx_inkling_fast_attend_partials_streams{n}",
        input_names=["q", "kr", "vr", "prof", "sink", "seg", "pos", "count", "newest", "caps",
                     *[f"kc{i}" for i in range(n)], *[f"vc{i}" for i in range(n)]],
        output_names=["po", "pm", "ps"],
        header=solo._HEADER,
        source=_partials_text(n),
    )


@lru_cache(maxsize=1)
def _merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_attend_merge_streams",
        input_names=["po", "pm", "ps", "gate", "seg", "pos", "count"],
        output_names=["hg"],
        source=_merge_text(),
    )


def reason(dtype, window, rows, histories):
    """Why one launch pair cannot serve these streams' rows, or None (then ``attend_streams`` gives each row its solo
    launch's bits). ``histories``: each stream's key buffer."""
    if _texts_hold() is not None:
        return "text"
    plan = solo.reduction_plan()
    if solo.decline_reason(dtype, plan) is not None:
        return "attention_declined"
    if not window and solo.attend_c_enabled():
        return "attend_c"               # its own order for long banks: keep each stream's own launch
    if dtype != mx.bfloat16:
        return "dtype"                  # the long-history orders serve bf16; keep the solo launches elsewhere
    if not solo.lane_tree_ok():
        return "lane_tree"
    if not 1 <= rows <= solo.MAX_ROWS:
        return "rows"
    for keys in histories:
        if keys.ndim != 4 or keys.shape[1] != solo.KV_HEADS or keys.shape[3] != solo.HEAD_DIM:
            return "history_shape"
    return None


def attend_streams(q, prof, sink, gate_logits, k_rows, v_rows, histories, seg, pos, count, newest, *, window,
                   widths, caps=None):
    """The gated attention result of the shared panel, ``(1, R, 3072)``: each row against its own stream's history.

    ``q (1, R, 24, 128)``, ``prof (1, R, 24, 1024)`` (the relative profiles), ``sink (1, R, 24)``,
    ``gate_logits (1, R, 3072)``, ``k_rows``/``v_rows (1, 8, R, 128)``: the shared panel's (row-contiguous).
    ``histories``: per stream ``(keys, values)`` (contiguous ``(1, 8, capacity, 128)``); ``seg`` the ``(R,)`` row map;
    ``pos``, ``count``, ``newest``: ``(S,)`` uint32, each stream's committed tokens, ring count (window visits; the
    length on global visits) and newest slot. ``widths``: each stream's rows (for the launch groups). ``caps``:
    ``(S,)`` uint32, each history's capacity (rows a key/value head holds); made from the histories' shapes when
    not given (a replayed program takes it as an input: a small array made per call is no constant of a program).
    A launch group's first stream is a template integer of its kernels (``GBASE``), so no array is made per group."""
    threshold, blocks = solo.reduction_plan()
    dtype = q.dtype
    if caps is None:
        caps = mx.array([int(keys.shape[2]) for keys, _values in histories], mx.uint32)
    out = []
    start = 0
    for g0 in range(0, len(histories), STREAMS_A_LAUNCH):
        group = list(range(g0, min(g0 + STREAMS_A_LAUNCH, len(histories))))
        rows = sum(widths[s] for s in group)
        a, b = start, start + rows
        start = b
        n = len(group)
        seg_g = seg[a:b]
        pos_g, count_g, newest_g, caps_g = (x[g0:g0 + n] for x in (pos, count, newest, caps))
        groups = -(-rows // solo.WIDE_GROUP)
        chains = rows * solo.HEADS * blocks
        po, pm, ps = _partials_kernel(n)(
            inputs=[q[:, a:b], k_rows[:, :, a:b], v_rows[:, :, a:b], prof[:, a:b], sink[:, a:b], seg_g, pos_g,
                    count_g, newest_g, caps_g, *[histories[s][0] for s in group], *[histories[s][1] for s in group]],
            template=[("T", dtype), ("WINDOW", bool(window)), ("BLOCKS", blocks), ("THRESH", threshold),
                      ("SCALE", solo.SCALE_BITS), ("ROWS", rows), ("LONG", 0 if window else 2),
                      ("RG", solo.WIDE_GROUP), ("NG", groups), ("GBASE", g0)],
            grid=(32 * solo.WIDE_GROUP * blocks * groups, solo.KV_HEADS, 1),
            threadgroup=(32 * solo.WIDE_GROUP, 1, 1),
            output_shapes=[(chains * solo.HEAD_DIM,), (chains,), (chains,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        (hg,) = _merge_kernel()(
            inputs=[po, pm, ps, gate_logits[:, a:b], seg_g, pos_g, count_g],
            template=[("T", dtype), ("WINDOW", bool(window)), ("BLOCKS", blocks), ("THRESH", threshold),
                      ("GBASE", g0)],
            grid=(1024 * solo.HEADS, rows, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(1, rows, solo.HEADS * solo.HEAD_DIM)],
            output_dtypes=[dtype],
        )
        out.append(hg)
    return out[0] if len(out) == 1 else mx.concatenate(out, axis=1)


__all__ = ["STREAMS_A_LAUNCH", "attend_streams", "reason"]
