"""Stage A of an Inkling 2 Mini layer visit: everything between the visit input and attention.

RC6 spends about 55 Metal launches here on a first-pass visit and about 100 on loop passes
two and three (`model.py` 487-510 and 441-466): the depth read, the cross-pass controllers,
the input norms, six or eight separate projections, the per-head clips, the value norm,
the position scale, both short convolutions and the cache update. This module runs the
same arithmetic in these launches (W panel rows):

1. ``read`` (``fast/read.py``): one-query depth read, controller norms and down product, input
   norms; on global visits the keys of the three-query read.
2. RC6's three-query depth read (global visits) and four-query message read (passes 2 and 3,
   shared with the expert input): their products sum in the matrix unit's order, so they run on
   MLX's own products, the scores of every row as one product (the rows' keys as columns) and
   the mix batched, each admitted per shape by a first-use proof that it gives RC6's per-row
   bits on this Mac (else one MLX call a row, as RC6 makes them), with RC6's scale and softmax in
   one launch between: 5 launches for a depth read (keys included), 4 for a message read.
3. passes two and three only: controller forget/gain products and the tanh mix.
4. ``project`` (here): every projection of the visit for the whole panel in one launch,
   each stored bf16 weight row read once per panel and in place, followed by the per-head
   epilogues: scaled clips of query and relative, the position scale, both convolutions
   with their committed tails, the key clip and the value norm.

Launches a visit, any panel width: window first pass 2; global first pass 6; window loop pass 7;
global loop pass 12 (where a first-use proof refused the one-launch products: ``W + 4``,
``2 W + 4``, ``3 W + 7``).

Exactness (class A, proven on first use): every output row of a product is a twin of
MLX 0.32.2's one-row ``gemv`` for that matrix shape (``matmul.cpp`` ``gemv_axbpy``):

* query, relative, gate, key, value: ``bm4 bn1 sm1 sn32 tm4 tn4``: lane ``l`` sums columns
  ``128 i + 4 l .. + 3`` for ``i = 0 .. 17`` in order, then the shuffle-down tree 16..1;
* sink and the dynamic taps (``K >= 16 N``): ``bm1 bn8``: eight slices of 1,024-column blocks
  plus a zero-padded tail, a tree per slice, then the eight slice totals in order.

* affine-coded matrices (the Bare Speed pack: 4-bit codes, bf16 scales and biases in groups of
  64, MLX's layout, read in place): MLX's one-row quantized product, ``affine_qmv`` at 4 bits and
  ``affine_qmv_fast`` at 8 bits for K = 2,304 (lane ``l`` takes 8 values of each 256-column block),
  with its per-lane arithmetic as ``affine_lane.AFFINE_LANE`` writes it: the inputs scaled and
  totalled once per panel row and block, one term per output row and block, then the simdgroup sum.
  A matrix whose stored form this launch cannot twin is refused, counted, never approximated.

A panel row's arithmetic never depends on the panel width, so every row of a W-row panel
gets the bits of a one-row step (rule 2). (MLX's own product does not have that property for
affine matrices: from 2 rows on M3 and newer it switches to ``affine_qmv_wide``, another order.) Products of two bf16 values are exact in float32,
so the compiler's choice between a fused and a separate multiply-add cannot move a bit.
Epilogues repeat RC6's statements one by one, each rounded where RC6 rounds:
``clip_heads`` (square, the library's row-reduce order, precise sqrt, ``+ 1e-6``, divide,
the library's ``minimum``, multiply, cast), ``short_conv``'s proven forms, the value norm as
``rms_single_row`` over 128, and the position scale with precise ``log``.

No kernel writes state (``lanes/SIGNATURES.md``): the committed convolution tails are read
only; the panel's key/value rows and convolution inputs are returned for L0 to commit.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import struct
from threading import Lock
from typing import NamedTuple
import weakref

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

from .affine_lane import AFFINE_LANE

_METAL = metal_beside(__file__)

_routes: Counter = Counter()
_lock = Lock()


def count_route(name):
    with _lock:
        _routes[name] += 1


def route_counts():
    """Stage-A and MLP-source selections since the last reset: ``fused:<kind>`` or ``refused:<why>``."""
    with _lock:
        return dict(_routes)


def reset_route_counts():
    with _lock:
        _routes.clear()

#: Threads of one projection threadgroup (sixteen simdgroups): with gate slices of threads / 4 rows,
#: every unit (query head 36 four-row blocks, key or value head 32, gate slice 32) takes about two
#: rounds of blocks, so no unit is the launch's long pole (receipts/projvisit-3.json).
_THREADS = 512
#: Gate rows a gate threadgroup projects.
_GATE_ROWS = 32
#: Panel rows one simdgroup accumulates at once (wider panels loop, re-reading cached weights).
#: Panels of 5 to 7 rows take the full chunk too, the rows past the panel skipped: an odd or short
#: chunk compiled to a much slower loop (7 rows: window first pass 131.6 -> 67.1 µs, loop pass
#: 139.1 -> 85.4; 6 rows: 78.8 -> 63.8 and 89.5 -> 64.2; receipts/rch-1.json), bits unchanged.
_ROW_CHUNK = 8
#: Stage each threadgroup's input in threadgroup memory (whole panel when it fits, else in chunks).
_STAGE = True
#: One dynamic-tap row per simdgroup on global visits (``TSPREAD``) instead of all four on simdgroup 0
#: after its blocks (it was the key and value units' long pole). Engine GPU time a visit, Bare Speed,
#: M5 Max (d1/receipts/ebench-a-2.json, -4.json): global first 62.1 -> 38.6 us at 1 row, 84.7 -> 51.9
#: at 4, 238 -> 152 at 8; global loop 58.8 -> 37.2, 81.9 -> 53.3, 242 -> 153. Window visits have no taps.
_SPREAD = True


#: The stream types stage A serves: bf16, and float16 on the FP16 packs (M1 and M2 Macs).
STREAM_TYPES = (mx.bfloat16, mx.float16)


def f32_bits(value: float) -> int:
    """The float32 MLX rounds a Python float to, as raw bits for a template constant."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


class Matrix(NamedTuple):
    """One projection as the launch reads it: 16-bit rows of the stream's type, or affine codes with
    scales and biases of that type."""

    data: mx.array      # (rows, cols) 16-bit, or (rows, cols * bits / 32) uint32 codes
    scales: object      # (rows, cols / group) 16-bit, or None
    biases: object
    bits: int           # 16, 8 or 4
    group: int
    rows: int
    cols: int


def matrix(weight):
    """``weight``: a 16-bit ``mx.array`` or an affine weight (``precision.AffineWeight``: codes,
    scales, biases, bits, group_size)."""
    if hasattr(weight, "codes") and hasattr(weight, "group_size"):
        bits, group = int(weight.bits), int(weight.group_size)
        rows, words = weight.codes.shape
        return Matrix(weight.codes, weight.scales, weight.biases, bits, group, rows, words * 32 // bits)
    return Matrix(weight, None, None, 16, 64, weight.shape[0], weight.shape[1])


# Layers are MLX modules (dicts, unhashable): keyed by id, dropped when the layer is collected.
_joined_sb: dict = {}


def joined_scales(layer, matrices):
    """Every affine matrix's scales then biases (q, r, gate, k, v order) in one 16-bit buffer, built
    once per layer and kept (1.2 MB a layer at 4 bits, group 64): Metal's 31-buffer limit leaves
    the launch one slot for them. Returns (buffer or None, element offset of each matrix's scales)."""
    key = id(layer)
    hit = _joined_sb.get(key)
    if hit is not None and hit[0]() is layer:
        return hit[1]
    pieces, offsets, at = [], [], 0
    for m in matrices:
        offsets.append(at)
        if m.bits != 16:
            pieces += [m.scales.reshape(-1), m.biases.reshape(-1)]
            at += m.scales.size + m.biases.size
    entry = (mx.concatenate(pieces) if pieces else None, offsets)
    _joined_sb[key] = (weakref.ref(layer, lambda _ref, k=key: _joined_sb.pop(k, None)), entry)
    return entry


def affine_route(m):
    """Whether this launch twins MLX 0.32.2's one-row product for an affine matrix: the lane map
    here is 8 values a lane per 256 columns, which is ``qmv`` at 4 bits when the row is not a
    multiple of 512 wide (or the rows are not a multiple of 8), and ``qmv_fast`` at 8 bits when the
    rows are a multiple of 8 and the row a multiple of 256. ``''`` when served, else why not."""
    if m.bits == 16:
        return ""
    if m.bits not in (4, 8):
        return f"bits_{m.bits}"
    if m.group not in (32, 64, 128) or m.cols % m.group or m.cols % 256:
        return f"group_{m.group}_cols_{m.cols}"
    if m.scales is None or m.biases is None or m.scales.dtype not in STREAM_TYPES or m.biases.dtype != m.scales.dtype:
        return "scales_not_16bit"
    if m.bits == 4 and m.cols % 512 == 0 and m.rows % 8 == 0:
        return "qmv_fast_4bit"          # MLX would take 16 values a lane: another kernel
    if m.bits == 8 and (m.rows % 8 or m.cols % 256):
        return "qmv_8bit"
    return ""


_HEADER = AFFINE_LANE + _METAL["_HEADER"]

_PROJECT = _METAL["_PROJECT"]


_NORM = _METAL["_NORM"]

#: Norm a raw panel that cannot stage whole in a launch of its own, then read it as a normed panel
#: (instead of norming its inputs again for every block in every simdgroup). Off until timed.
_NORM_FIRST = False


@lru_cache(maxsize=1)
def _norm_kernel():
    return launch_limits.kernel(name="mtplx_inkling_fast_norm_sources", input_names=["h", "parts", "g0", "g1", "g2"],
                                output_names=["out"], source=_NORM)


def norm_sources(h, parts, gains, eps):
    """The raw panel ``h`` ``(W, NS, D)`` float32 normed exactly as the projection launch norms raw
    sources (``parts`` the per-128 partial sums ``(W, NS, D // 128)`` or ``None``; ``gains`` one
    weight ``(D,)`` per source, in the stream's 16-bit type): ``(W, NS, D)`` in that type, one launch."""
    rows, ns, width = h.shape
    g = list(gains) + [gains[-1]] * (3 - len(gains))
    stream = g[0].dtype
    return _norm_kernel()(
        inputs=[h, parts if parts is not None else h, *g[:3]],
        template=[("T16", stream), ("NS", ns), ("D", width), ("PARTS_IN", parts is not None), ("THREADS", 256),
                  ("NORM_EPS", f32_bits(eps))],
        grid=(rows * ns * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, ns, width)],
        output_dtypes=[stream],
    )[0]


@lru_cache(maxsize=1)
def _project_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_project",
        # Metal allows 31 buffers a launch: 21 inputs and 8 outputs.
        input_names=[
            "xin", "parts", "g0", "g1", "g2",
            "wq", "wr", "wsink", "wg", "wk", "wv", "wkt", "wvt", "sb",
            "q_scale", "r_scale", "k_conv", "v_conv", "k_tail", "v_tail", "pos",
        ],
        output_names=["q", "rel", "sink", "gate", "k_rows", "v_rows", "k_conv_in", "v_conv_in"],
        header=_HEADER,
        source=_PROJECT,
    )


def _rewrite_once(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError(f"expected one {old!r} in the kernel text")
        text = text.replace(old, new)
    return text


#: The launch for several streams' panels side by side (``fast.shared``): the same text with two changes that
#: move no value of a row. A row's position is its own (``pos`` holds one per row: its stream's committed tokens
#: plus its place in that stream's panel), and a key or value convolution takes its three earlier inputs from its
#: own stream's panel rows or, before them, its own stream's committed tail (``seg`` holds a row's stream in the
#: high half and its place in that stream's panel in the low half; the tails come stacked, one stream after
#: another). With one stream this is the text above, statement for statement.
_PROJECT_STREAMS = _rewrite_once(_PROJECT, [
    ("const float p = static_cast<float>(int(pos[0]) + int(r) + 1);",
     "const float p = static_cast<float>(int(pos[r]) + 1);"),
    ("""                float hh[4];
                for (uint t = 0; t < 4; ++t) {
                    const uint i = r + t;
                    if (i < 3) hh[t] = HAS_TAIL ? tail[i * KN + ch] : 0.0f;
                    else hh[t] = outs[(i - 3) * OK + c];
                }""",
     """                float hh[4];
                const uint seg_word = seg[r];
                const uint seg_row = seg_word & 0xFFFFu;
                const uint seg_first = r - seg_row;
                const device float* seg_tail = tail + size_t(seg_word >> 16) * 3 * KN;
                for (uint t = 0; t < 4; ++t) {
                    const uint i = seg_row + t;
                    if (i < 3) hh[t] = HAS_TAIL ? seg_tail[i * KN + ch] : 0.0f;
                    else hh[t] = outs[(seg_first + i - 3) * OK + c];
                }"""),
])


@lru_cache(maxsize=1)
def _project_streams_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_fast_project_streams",
        # 22 inputs and 8 outputs of the 31 buffers a launch may bind.
        input_names=[
            "xin", "parts", "g0", "g1", "g2",
            "wq", "wr", "wsink", "wg", "wk", "wv", "wkt", "wvt", "sb",
            "q_scale", "r_scale", "k_conv", "v_conv", "k_tail", "v_tail", "pos", "seg",
        ],
        output_names=["q", "rel", "sink", "gate", "k_rows", "v_rows", "k_conv_in", "v_conv_in"],
        header=_HEADER,
        source=_PROJECT_STREAMS,
    )


class Projected(NamedTuple):
    q: mx.array
    rel: mx.array
    sink: mx.array
    gate_logits: mx.array
    k_rows: mx.array
    v_rows: mx.array
    k_conv_in: mx.array
    v_conv_in: mx.array


def project(layer, sources, k_tail, v_tail, pos, *, raw=None, form="float", threads=None, gate_rows=None,
            stage=None, rch=None, affsum=None, stage2=None, norm_first=None, spread=None, dtype=mx.bfloat16,
            segments=None):
    """Every projection of one visit and its epilogues, for a panel, in one launch.

    ``dtype``: the stream's 16-bit type (bf16, or float16 on the FP16 packs): the layer's 16-bit
    weights, scales and gains are of it, and the outputs are rounded to it as RC6 casts them.
    ``sources``: ``(W, NS, D)`` normed inputs in ``dtype`` (``NS`` 1: q = k = v input; 3: q, k, v
    inputs), or ``None`` with ``raw = (h, parts, gains)``: ``h`` ``(W, 3, D)`` float32
    un-normed sources, ``parts`` ``(W, 3, D // 128)`` the norm's per-128 partial sums (or
    ``None``: computed here), ``gains`` the three ``(D,)`` norm weights in ``dtype`` (the norm then
    runs here, as MLX writes it).
    ``k_tail``/``v_tail``: ``(1, 3, KN)`` float32 committed convolution inputs or ``None``.
    ``pos``: uint32 array, committed tokens. ``form``: short_conv's proven static form.
    ``segments`` (several streams' panels side by side, ``fast.shared``): ``pos`` then holds each row's
    position, ``k_tail``/``v_tail`` every stream's tail stacked ``(S, 3, KN)``, and ``segments`` is the
    ``(W,)`` uint32 row map (stream << 16 | place in its panel); each row's bits are its stream's alone.
    """
    cfg = layer.cfg
    threads = threads or _THREADS
    # A gate slice gives every simdgroup two 4-row blocks, as a query head gives it about 2.25.
    gate_rows_unit = gate_rows or max(_GATE_ROWS, threads // 4)
    global_visit = not layer.sliding
    q_heads, head_dim = layer.q_scale.shape
    rel_dim = layer.r_scale.shape[1]
    mq, mr, mg, mk, mv = (matrix(w) for w in (layer.q, layer.r, layer.gate, layer.k, layer.v))
    for name, m in (("q", mq), ("r", mr), ("gate", mg), ("k", mk), ("v", mv)):
        why = affine_route(m)
        if why:
            count_route(f"refused:{name}_{why}")
            raise RuntimeError(f"projection launch does not serve {name} as stored: {why}")
    if any(hasattr(w, "codes") for w in (layer.sink, layer.convs[0].dynamic, layer.convs[1].dynamic)
           if w is not None):
        count_route("refused:affine_sink_or_taps")
        raise RuntimeError("projection launch reads the sink and dynamic taps as 16-bit")
    kv_width = mk.rows
    kv_heads = kv_width // head_dim
    gate_rows = mg.rows
    width = mq.cols
    if width % 128 or head_dim % 4 or rel_dim % 4 or gate_rows % gate_rows_unit:
        raise ValueError("project serves widths that are multiples of 128 (Inkling: 2,304)")
    taps = 0
    if global_visit:
        taps = layer.convs[0].dynamic.shape[0] // kv_heads
    # Every input must reach the launch row-contiguous without a copy (the kernel copies any
    # that is not, and only those). The window layers' static convolution weight is a transposed
    # view of its stored (KN, 4) array (model.Convolution: weight[:, 0, :].T), so it is passed
    # back in that stored layout; the global layers' static_w is stored (4, KN).
    conv_cm = layer.convs[0].dynamic is None
    k_conv = layer.convs[0].weight.T if conv_cm else layer.convs[0].weight
    v_conv = layer.convs[1].weight.T if conv_cm else layer.convs[1].weight
    # Stand-ins for absent operands are existing arrays (never read), so no fill launches; a 16-bit
    # slot's stand-in is of the stream's type (the sink: always 16-bit, checked by the step).
    stand_f32, stand_16 = k_conv, layer.sink
    parts_in = True
    if raw is None:
        rows, ns = sources.shape[0], sources.shape[1]
        xin = sources
        parts = stand_f32
        gain_list = [stand_16] * 3
    else:
        xin, parts, gain_list = raw
        rows, ns = xin.shape[0], xin.shape[1]
        parts_in = parts is not None
        if not parts_in:
            parts = stand_f32
        gain_list = list(gain_list) + [gain_list[-1]] * (3 - len(gain_list))
    sb, (qso, rso, gso, kso, vso) = joined_scales(layer, (mq, mr, mg, mk, mv))
    has_tail = k_tail is not None and v_tail is not None
    stand_in = stand_f32
    wkt = layer.convs[0].dynamic if taps else stand_16
    wvt = layer.convs[1].dynamic if taps else stand_16
    size = layer.convs[0].size
    divisor = math.sqrt((2 * size + 1) if taps else (size + 1))
    eps = layer.eps
    pos = pos.reshape(1) if pos.ndim == 0 else pos
    if pos.dtype != mx.uint32:
        pos = pos.astype(mx.uint32)
    groups = q_heads + 2 * kv_heads + gate_rows // gate_rows_unit
    out_bytes = (head_dim + rel_dim + 1) * rows * 4
    staging = _STAGE if stage is None else bool(stage)
    affine = any(m.bits != 16 for m in (mq, mr, mg, mk, mv))
    # 4-bit input totals once per threadgroup (per panel row, block and lane) when they fit, and
    # not when they alone keep the panel from staging whole: Bare Speed at 6 rows, loop pass 251 ->
    # 61 µs, global passes 355 -> 95 (receipts/q4forms-1.json).
    asum_bytes = rows * (width // 256) * 32 * 4
    if affsum is None:
        affsum = any(m.bits == 4 for m in (mq, mr, mg, mk, mv)) and rows <= 16
        panel_bytes = rows * width * 2 + out_bytes
        if affsum and staging and panel_bytes + asum_bytes > 31 * 1024 >= panel_bytes:
            affsum = False
    out_bytes += asum_bytes if affsum else 0
    stage = bool(staging and rows * width * 2 + out_bytes <= 31 * 1024)
    # NORM_FIRST: a raw panel that cannot stage whole is normed once by a launch of its own (the same
    # values this launch would stage) and then read as a normed panel.
    if (_NORM_FIRST if norm_first is None else bool(norm_first)) and raw is not None and not stage:
        xin = norm_sources(xin, parts if parts_in else None, gain_list, eps)
        parts, gain_list, parts_in, raw = stand_f32, [stand_16] * 3, True, None
    # A wider loop-pass panel stages KC columns at a time (all simdgroups in step) rather than norm
    # its input in every simdgroup; a wider first-pass panel reads its bf16 input from device memory,
    # which measured faster than chunked staging (receipts/probe-mode-1.json: 86 vs 104 us at 8 rows).
    # 4-bit panels too wide to stage read their sources from device memory in every simdgroup:
    # chunked staging measured 2.2 times slower there (7 rows: loop pass 286 -> 108 µs, global
    # passes 404 -> 188; 8 rows 329 -> 145 and 472 -> 220; receipts/q4forms-1.json). 8-bit and
    # bf16 panels keep chunked staging (8-bit loop pass at 8 rows 122 against 151 direct, -2).
    if stage2 is None:
        stage2 = not any(m.bits == 4 for m in (mq, mr, mg, mk, mv))
    stage2 = bool(raw is not None and not stage and stage2)
    chunk = rch or (_ROW_CHUNK if rows > 4 else rows)
    # TSPREAD: one dynamic-tap row per simdgroup (needs a simdgroup per tap row).
    spread = _SPREAD if spread is None else bool(spread)
    spread = bool(spread and taps and threads // 32 >= taps)
    # Chunks hold whole 256-column blocks when an affine matrix reads them.
    unit = 256 if affine else 128
    kc = max(unit, min(width, ((31 * 1024 - out_bytes) // (chunk * 2)) // unit * unit))
    kernel = _project_kernel() if segments is None else _project_streams_kernel()
    outputs = kernel(
        inputs=[
            xin, parts, *gain_list,
            mq.data, mr.data, layer.sink, mg.data, mk.data, mv.data, wkt, wvt,
            sb if sb is not None else stand_16,
            layer.q_scale, layer.r_scale, k_conv, v_conv,
            k_tail if has_tail else stand_in, v_tail if has_tail else stand_in, pos,
            *(() if segments is None else (segments,)),
        ],
        template=[
            ("T16", dtype), ("W", rows), ("NS", ns), ("RAW", raw is not None), ("PARTS_IN", parts_in),
            ("STAGE", stage), ("STAGE2", stage2),
            ("KC", kc), ("GLOBAL", global_visit),
            ("D", width), ("QH", q_heads), ("HD", head_dim), ("RD", rel_dim),
            ("KH", kv_heads), ("KN", kv_width), ("GN", gate_rows), ("GROWS", gate_rows_unit),
            ("TAPS", taps), ("RCH", chunk), ("THREADS", threads),
            ("HAS_TAIL", has_tail), ("FORM", 0 if form == "float" else 1), ("CONV_CM", conv_cm),
            ("QB", mq.bits), ("QG", mq.group), ("RB", mr.bits), ("RG", mr.group),
            ("GB", mg.bits), ("GG", mg.group), ("KB", mk.bits), ("KG", mk.group),
            ("VB", mv.bits), ("VG", mv.group),
            ("QSO", qso), ("RSO", rso), ("GSO", gso), ("KSO", kso), ("VSO", vso),
            ("AFFINE", any(m.bits != 16 for m in (mq, mr, mg, mk, mv))), ("AFFSUM", affsum),
            ("TSPREAD", spread),
            ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
            ("QK_CLIP", f32_bits(cfg["qk_l2_clip_threshold"])),
            ("REL_CLIP", f32_bits(cfg["rel_l2_clip_threshold"])),
            ("CLIP_EPS", f32_bits(1e-6)), ("NORM_EPS", f32_bits(eps)),
            ("DIVISOR", f32_bits(divisor)),
            ("LOG_FLOOR", f32_bits(float(cfg["log_scaling_n_floor"]))),
            ("LOG_ALPHA", f32_bits(cfg["log_scaling_alpha"])),
        ],
        grid=(groups * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (1, rows, q_heads, head_dim), (1, rows, q_heads, rel_dim), (1, rows, q_heads),
            (1, rows, gate_rows), (1, kv_heads, rows, head_dim), (1, kv_heads, rows, head_dim),
            (1, rows, kv_width), (1, rows, kv_width),
        ],
        output_dtypes=[dtype] * 6 + [mx.float32] * 2,
    )
    return Projected(*outputs)


@lru_cache(maxsize=8)
def _static_form(width, size, dtype=mx.bfloat16):
    """short_conv's first-use verdict for a static convolution of this width over a stream of ``dtype``
    (bf16, or float16 on the FP16 packs): "float" or "fused"."""
    from .. import short_conv

    return short_conv._proven(dtype, None, width, 1, size)


def attention_input(layer, x, closed, k_tail, v_tail, pos, messages=None, message_queries=None, *,
                    rows=None, segments=None):
    """Stage A of one visit for a panel of ``W`` rows (``lanes/SIGNATURES.md`` section 3A).

    ``x`` ``(1, W, D)`` in the stream's 16-bit type (bf16, float16 on the FP16 packs); ``closed``
    RC6's closed blocks before this layer's append;
    ``k_tail``/``v_tail`` ``(1, 3, 1024)`` f32 (or ``None``: zeros); ``pos`` uint32 committed
    tokens; on loop passes 2 and 3 ``messages`` (RC6's normalised message stack
    ``(1, W, P, D)`` f32) and ``message_queries`` (the visit's ``(4, D)`` rows), or ``rows``, the
    visit's exact message rows (``read.message_rows``) when they are already read. Returns
    ``Projected`` (q, rel, sink, gate_logits, k_rows, v_rows, k_conv_in, v_conv_in), bit-identical
    to RC6's one-row step for every row. Raises ``RuntimeError`` when this Mac's convolution
    proof refused the static form (the caller serves RC6's path).
    """
    from .read import depth_keys, depth_read, message_rows, mix, read, read_ctrl_mix

    if x.dtype not in STREAM_TYPES:
        # Every rounding this stage twins is RC6's rounding to the stream's 16-bit type
        # (``.astype(x.dtype)``); fast/step.py declines another type before calling.
        count_route("refused:stream_dtype")
        raise RuntimeError("fused stage A serves 16-bit streams (bf16, float16)")
    dtype = x.dtype
    form = "float"
    if layer.sliding:
        form = _static_form(matrix(layer.k).rows, layer.convs[0].size, dtype)
        if form not in ("float", "fused"):
            count_route("refused:static_conv_unproven")
            raise RuntimeError(f"static convolution unproven on this GPU: {form}")
    if not layer.cfg["attn_res_normalize_values"]:
        count_route("refused:unnormalized_values")
        raise RuntimeError("the fused stage serves depth reads that mix normalized sources")
    loop = messages is not None or rows is not None
    count_route("fused:" + ("window" if layer.sliding else "global") + ("_loop" if loop else "_first"))
    count, width = x.shape[-2], x.shape[-1]
    x2 = x.reshape(count, width)
    closed2 = [c.reshape(count, width) for c in closed]
    if layer.sliding and not loop:
        (normed,) = read(x2, closed2, layer.attn_query, layer.eps, mode=0, gains=[layer.qkv_norm[0]],
                         f32_stand_in=layer.mlp_query)
        return project(layer, normed, k_tail, v_tail, pos, form=form, dtype=dtype, segments=segments)
    exact = None
    if not layer.sliding:
        # RC6's three-query read: keys here, products on MLX's own kernels (see read.depth_read).
        keys = depth_keys(x2, closed2, layer.attn_query, layer.eps)
        exact = depth_read(layer.attn_query, keys).reshape(count, 3, width)
        if not loop:
            return project(layer, None, k_tail, v_tail, pos, raw=(exact, None, list(layer.qkv_norm)),
                           form=form, dtype=dtype, segments=segments)
    if rows is None:
        rows = message_rows(messages, message_queries)
    controllers = layer.controllers[:3]
    gains = [layer.qkv_norm[0]] * 3 if layer.sliding else list(layer.qkv_norm)
    normed_loop = read_ctrl_mix(
        x2, closed2, layer.attn_query, layer.eps,
        messages=rows, read_in=exact,
        downs=[c.down for c in controllers],
        forgets=[c.forget for c in controllers],
        gains_fg=[c.gain for c in controllers],
        msg_base=0, controllers=3, norm_gains=gains, norm_out=True,
        f32_stand_in=layer.mlp_query,
    )
    if normed_loop is not None:
        count_route("fused:" + ("window" if layer.sliding else "global") + "_loop_1launch")
        return project(layer, normed_loop, k_tail, v_tail, pos, form=form, dtype=dtype)
    state, xs, ms = read(x2, closed2, layer.attn_query, layer.eps, mode=2, messages=rows, read_in=exact,
                         downs=[c.down for c in controllers], msg_base=0, controllers=3)
    h, parts = mix(state, xs, ms, [c.forget for c in controllers], [c.gain for c in controllers],
                   parts=True)
    return project(layer, None, k_tail, v_tail, pos, raw=(h, parts, gains), form=form, dtype=dtype,
                   segments=segments)


def stage_attention_input(layer, x, closed, message, state, visit, panel):
    """Drop-in for ``fast.step.Stages.attention_input`` (L0's frame): same arguments, same result type."""
    from .read import message_rows_of
    from .step import AttentionInput

    p = attention_input(layer, x, closed, state.tail(visit, 0), state.tail(visit, 1), panel.pos,
                        rows=None if message is None else message_rows_of(message))
    return AttentionInput(p.q, p.rel, p.sink, p.gate_logits, p.k_rows, p.v_rows, p.k_conv_in, p.v_conv_in)
