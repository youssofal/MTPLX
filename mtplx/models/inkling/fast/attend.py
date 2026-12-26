"""Inkling 2 Mini attention core for a decode panel: in-place reads, every row and head in one pass.

Stage B of the fast decode step (SIGNATURES.md, lane L2). A panel of ``W`` rows (1 to 32)
at absolute positions ``pos .. pos + W - 1`` attends to two key/value sources, both read
in place and never copied, reordered or concatenated:

* the committed history: a window visit's ring ``(1, 8, R, 128)`` in the cache's physical
  order (the row of age ``a`` sits at slot ``(newest - a) mod R``), or a global visit's
  bank ``(1, 8, CAP, 128)`` (position ``p`` at slot ``p``);
* the panel's own rows ``k_rows``, ``v_rows`` ``(1, 8, W, 128)`` from stage A.

Row ``r`` at position ``P = pos + r`` sees committed positions and panel rows ``0 .. r``;
on window visits only keys with ``0 <= P - key < 1024``. The logit is ``q.k / sqrt(128)``
plus the relative bias ``profile[P - key]`` (zero beyond distance 1,023), and one extra
sink logit per (row, head) adds softmax mass with a zero value.

Exactness: each row reproduces, bit for bit, the arithmetic of the one-row call RC6 makes
for that token (``attention.stock_attention``: the chronological keys plus an appended zero
row, an additive bf16 mask, MLX 0.32.2's vector attention). That kernel is single-pass
(key ``i`` folded by simdgroup ``i mod 32``) below a key count and two-pass above it (key
``i`` folded by block ``i mod BLOCKS``, partials rounded to the query type, then merged),
with the threshold and block count set by the GPU family (MLX v0.32.2
``scaled_dot_product_attention.cpp``). This module follows the same rule per row, so the
order changes exactly where MLX's does, and a row's bits never depend on how many rows
the panel holds (row stability by construction).

Two launches: ``partials`` (one threadgroup per key/value head and physical position
residue; each streams its keys once for all rows and the three query heads that share
them) and ``merge`` (one threadgroup per row and head: MLX's reduction, then the gate).
"""

from __future__ import annotations

import math
import os
import struct
from functools import lru_cache

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

HEADS, KV_HEADS, HEAD_DIM, EXTENT, WINDOW = 24, 8, 128, 1024, 1024
GROUP = HEADS // KV_HEADS
MAX_ROWS = 32
#: The long-history tile order a global visit takes by panel width (measured, l2/longab-*.json):
#: order 1 (logits by lane, key weights by shuffle) is fastest for 1 and 2 rows, where the visit
#: is bound by its reads; order 2 (float4 queries, 16-input key pieces, key weights through
#: threadgroup memory, value rows four keys ahead) is 14 to 25% faster from 3 rows, where it is
#: bound by its arithmetic. Both give MLX's per-key order bit for bit.
def long_order(rows):
    return 1 if rows <= 2 else 2


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


#: MLX rounds the Python scale ``128 ** -0.5`` to float32 once.
SCALE_BITS = _float_bits(HEAD_DIM ** -0.5)


_TREE_PROOF = _METAL["_TREE_PROOF"]


@lru_cache(maxsize=1)
def lane_tree_ok():
    """Does this GPU's simd_sum equal the lane-order pairwise tree, bit for bit?

    The exact long-history order (``LONG``) computes each key's score in one lane by that tree;
    where the proof fails, the kernel keeps MLX's own cross-lane sum (``LONG`` off).
    """
    if not mx.metal.is_available():
        return False
    groups = 4096
    key = mx.random.key(20261121)
    a, b = mx.random.split(key)
    x = (mx.random.normal((groups * 32,), key=a) * mx.exp(mx.random.uniform(-8, 8, (groups * 32,), key=b)))
    kern = launch_limits.kernel(name="mtplx_inkling_fast_lane_tree_proof", input_names=["x"],
                                output_names=["ok"], source=_TREE_PROOF)
    ok = kern(inputs=[x.astype(mx.float32)], grid=(32 * groups, 1, 1), threadgroup=(32, 1, 1),
              output_shapes=[(groups,)], output_dtypes=[mx.uint32])[0]
    return bool(mx.all(ok == 1).item())


def _atoi(text):
    """C ``atoi``: leading blanks, an optional sign, then digits; 0 when there are none."""
    t = (text or "").lstrip(" \t\n\r\f\v")
    sign = -1 if t[:1] == "-" else 1
    t = t[1:] if t[:1] in ("+", "-") else t
    digits = len(t) - len(t.lstrip("0123456789"))
    return sign * int(t[:digits]) if digits else 0


@lru_cache(maxsize=1)
def _family():
    arch = str(mx.device_info().get("architecture", ""))
    return arch[-1:] if arch else ""


def reduction_plan():
    """``(threshold, blocks)`` MLX 0.32.2's vector attention uses for RC6's one-row call here.

    RC6 calls it with one query row, 24 query heads over 8 key/value heads (3 simdgroups a
    threadgroup) and a float mask. Two-pass when (architecture ends in ``d`` or ``s``) and
    N >= 1024, or (grouped heads and N >= 4096); blocks for 3 simdgroups: 64 on ``s``, 128 on
    ``d``, 32 elsewhere, and ``MLX_SDPA_BLOCKS`` > 0 replaces them, rounded up to a multiple of
    32 (MLX reads it on every call with ``atoi``, so this does too).
    """
    tail = _family()
    threshold, blocks = (1024, 64) if tail == "s" else (1024, 128) if tail == "d" else (4096, 32)
    override = _atoi(os.environ.get("MLX_SDPA_BLOCKS"))
    if override > 0:
        blocks = ((override + 31) // 32) * 32
    return threshold, blocks


#: Largest reduction the fused route serves (MLX's own choices for RC6's call are 32 to 128).
MAX_BLOCKS = 256


class FusedAttentionDeclined(RuntimeError):
    """The fused attention would not give MLX's bits here; the caller runs RC6's stage."""


#: (dtype, plan) -> (reason, detail) of every declined qualification in this process.
DECLINED = {}


def decline_reason(dtype=mx.bfloat16, plan=None):
    """``None`` when the fused attention gives MLX's own bits on this Mac and setting, else a
    short reason for the caller's fallback counter. Qualified once per (dtype, plan), at first
    use (warm-up): the reduction must be one this module serves, and the fused kernels must
    equal RC6's attention (MLX's kernel, called as RC6 calls it) bit for bit on synthetic
    windows and banks covering both reductions, the long-history order and the widest panel.
    """
    return _qualify(str(dtype), plan or reduction_plan())


@lru_cache(maxsize=16)
def _qualify(dtype_name, plan):
    threshold, blocks = plan
    if blocks > MAX_BLOCKS or blocks % 32:
        return _decline(dtype_name, plan, f"blocks_{blocks}", "reduction outside the fused route")
    dtype = getattr(mx, dtype_name.split(".")[-1])
    try:
        for window, history, rows, rot in _qualification_cases(plan):
            if not _same_as_mlx(dtype, plan, window, history, rows, rot):
                return _decline(dtype_name, plan, "bits_" + ("window" if window else "global"),
                                f"history {history}, {rows} rows")
    except (RuntimeError, ValueError) as exc:          # a pipeline this Mac refuses
        return _decline(dtype_name, plan, "kernel_refused", str(exc)[:300])
    return None


def _decline(dtype_name, plan, reason, detail):
    DECLINED[(dtype_name, plan)] = (reason, detail)
    return reason


def _qualification_cases(plan):
    threshold, blocks = plan
    tiles = max(threshold, 32 * blocks) + 160          # two-pass rows with full key tiles
    return [
        # (window, committed history, rows, ring rotation)
        (True, 300, 1, 0),        # window before fill: single pass
        (True, 1500, 2, 517),     # full, wrapped ring: two-pass on d and s families
        (True, 1500, 25, 517),    # a copy round's window panel: 800 threads in one group, or row groups of 8
                                  # where this GPU refuses that (issue #706: an M1 Max allows 704)
        (False, 300, 32, 0),      # widest panel: 1,024-thread threadgroups
        (False, tiles, 2, 0),     # long-history tile order 1
        (False, tiles, 3, 0),     # long-history tile order 2
        (False, tiles, 25, 0),    # a copy panel: tile order 2 in row groups (rows past 8)
    ]


def _same_as_mlx(dtype, plan, window, history, rows, rot):
    from ..attention import stock_attention

    length = history + rows
    keys = mx.random.split(mx.random.key(20261121 + 7 * history + rows), 8)

    def clipped(shape, limit, key):
        v = mx.random.normal(shape, key=key) * 2.2
        n = mx.linalg.norm(v, axis=-1, keepdims=True)
        return (v * mx.minimum(1.0, limit / (n + 1e-6))).astype(dtype)

    k = clipped((1, KV_HEADS, length, HEAD_DIM), 22.6, keys[0])
    v = mx.fast.rms_norm(mx.random.normal((1, KV_HEADS, length, HEAD_DIM), key=keys[1]), None, 1e-6).astype(dtype)
    q = clipped((1, rows, HEADS, HEAD_DIM), 22.6, keys[2])
    rel = clipped((1, rows, HEADS, 16), 8.0, keys[3])
    sink = (mx.random.normal((1, rows, HEADS), key=keys[4]) * 3.0).astype(dtype)
    gate = (mx.random.normal((1, rows, HEADS * HEAD_DIM), key=keys[5]) * 2.0).astype(dtype)
    basis = (mx.random.normal((16, EXTENT), key=keys[6]) * 0.3).astype(dtype)
    if window:
        count = min(history, WINDOW)
        kc = mx.zeros((1, KV_HEADS, WINDOW, HEAD_DIM), dtype)
        vc = mx.zeros((1, KV_HEADS, WINDOW, HEAD_DIM), dtype)
        if count:
            slots = mx.array([(p + rot) % WINDOW for p in range(history - count, history)], mx.int32)
            kc[:, :, slots, :] = k[:, :, history - count:history]
            vc[:, :, slots, :] = v[:, :, history - count:history]
        newest = (history - 1 + rot) % WINDOW if count else 0
    else:
        count, newest = history, 0
        kc, vc = k[:, :, :history], v[:, :, :history]
    fast = _attend(q, rel, sink, gate, k[:, :, history:], v[:, :, history:], kc, vc, count, newest,
                   history, basis, window=window, plan=plan)
    prof = rel @ basis.astype(rel.dtype)
    heads = []
    for r in range(rows):
        P = history + r
        begin = max(0, P - (WINDOW - 1)) if window else 0
        h = stock_attention(q[:, r:r + 1].transpose(0, 2, 1, 3), k[:, :, begin:P + 1], v[:, :, begin:P + 1],
                            prof[:, r:r + 1], sink[:, r:r + 1], WINDOW if window else 0)
        heads.append(h.transpose(0, 2, 1, 3).reshape(1, 1, -1))
    h = mx.concatenate(heads, axis=1)
    ref = (h.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(h.dtype)
    word = mx.uint16 if dtype.size == 2 else mx.uint32
    return bool(mx.array_equal(fast.view(word), ref.view(word)).item())


_HEADER = _METAL["_HEADER"]


_PARTIALS = _METAL["_PARTIALS"]


# The same partials for a panel of more than 8 rows (a copy round's verify), in row groups of RG
# rows a threadgroup: the long-history order's queries and key weights take threadgroup memory a
# row (2 KB a row for order 2), so a 25-row threadgroup could not hold them and those panels took
# the per-key order, at twice the work a key (census c1-census-bare-b: a 25-row step's attention
# 11 ms at 4K, 112 ms at 102K). Each row's chain loop is the same code on the same keys as in
# _PARTIALS, so every row keeps its bits; the NG groups of one residue sit side by side in the
# grid, so they read that residue's keys while they are in the cache. The narrow text is unchanged.
_PARTIALS_WIDE = (_PARTIALS
    .replace("    const int rho = int(threadgroup_position_in_grid.x);   // physical position residue\n",
             "    const int rho = int(threadgroup_position_in_grid.x) / NG;   // physical position residue\n"
             "    const int rgroup = int(threadgroup_position_in_grid.x) % NG;\n")
    .replace("    const int r = int(simdgroup_index_in_threadgroup);     // panel row\n",
             "    const int rl = int(simdgroup_index_in_threadgroup);    // row of the group\n"
             "    const int r = RG * rgroup + rl;                         // panel row\n"
             "    if (r >= ROWS) {\n"
             "        return;\n"
             "    }\n")
    .replace("threadgroup float qsh[LONG ? ROWS * 3 * 128 : 1];", "threadgroup float qsh[LONG ? RG * 3 * 128 : 1];")
    .replace("threadgroup float esh[LONG == 2 ? ROWS * 32 * 4 : 1];", "threadgroup float esh[LONG == 2 ? RG * 32 * 4 : 1];")
    .replace("threadgroup float* qr = qsh + r * 3 * 128;", "threadgroup float* qr = qsh + rl * 3 * 128;")
    .replace("threadgroup float4* qr4 = (threadgroup float4*)(qsh + r * 3 * 128);",
             "threadgroup float4* qr4 = (threadgroup float4*)(qsh + rl * 3 * 128);")
    .replace("threadgroup float4* es = (threadgroup float4*)(esh + r * 32 * 4);",
             "threadgroup float4* es = (threadgroup float4*)(esh + rl * 32 * 4);"))
assert _PARTIALS_WIDE.count("rl * ") == 3 and "ROWS * 3" not in _PARTIALS_WIDE and "/ NG" in _PARTIALS_WIDE
#: Rows a threadgroup of the wide partials holds.
WIDE_GROUP = 8


_MERGE = _METAL["_MERGE"]


_WINDOW_ONE = _METAL["_WINDOW_ONE"]



def attend_window(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
                  rel_basis, *, plan=None, or_none=False):
    """Exact window attention in one launch (plus RC6's profile product): same output as
    ``attend(..., window=True)``, bit for bit. ``or_none``: ``None`` where this GPU cannot run the
    launch's 1,024-thread group (issue #706), for a caller whose two-launch path gives the same bits."""
    rows = q.shape[1]
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"A panel holds 1 to {MAX_ROWS} rows, got {rows}")
    threshold, blocks = plan or reduction_plan()
    if blocks > 128:
        raise ValueError("window attention keeps at most 4 MLX blocks a simdgroup")
    dtype = q.dtype
    prof = profiles(rel, rel_basis)
    hpt = 1 if rows <= 2 else 3                 # heads a threadgroup: parallelism vs key reuse
    kernel = _kernel("mtplx_inkling_fast_attend_window", _WINDOW_ONE, _HEADER)
    launch = dict(
        inputs=[q, keys, values, k_rows, v_rows, prof, sink, gate_logits, _u32(pos), _u32(count), _u32(newest)],
        template=[("T", dtype), ("HPT", hpt), ("BLOCKS", blocks), ("THRESH", threshold), ("SCALE", SCALE_BITS)],
        grid=(1024 * (HEADS // hpt), rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, rows, HEADS * HEAD_DIM)],
        output_dtypes=[dtype],
    )
    if or_none and not kernel.runs("the two-launch window attention serves (the same bits)", **launch):
        return None
    (hg,) = kernel(**launch)
    return hg


@lru_cache(maxsize=None)
def _kernel(name, source, header=""):
    return launch_limits.kernel(
        name=name,
        input_names=_INPUTS[name],
        output_names=_OUTPUTS[name],
        source=source,
        header=header,
        ensure_row_contiguous=False,
    )


_INPUTS = {
    "mtplx_inkling_fast_attend_partials": ["q", "kc", "vc", "kr", "vr", "prof", "sink", "pos", "count", "newest"],
    "mtplx_inkling_fast_attend_merge": ["po", "pm", "ps", "gate", "pos", "count"],
}
_OUTPUTS = {
    "mtplx_inkling_fast_attend_partials": ["po", "pm", "ps"],
    "mtplx_inkling_fast_attend_merge": ["hg"],
}
_INPUTS["mtplx_inkling_fast_attend_window"] = ["q", "kc", "vc", "kr", "vr", "prof", "sink", "gate", "pos", "count", "newest"]
_OUTPUTS["mtplx_inkling_fast_attend_window"] = ["hg"]
_INPUTS["mtplx_inkling_fast_attend_partials_wide"] = _INPUTS["mtplx_inkling_fast_attend_partials"]
_OUTPUTS["mtplx_inkling_fast_attend_partials_wide"] = _OUTPUTS["mtplx_inkling_fast_attend_partials"]


def _u32(value):
    if isinstance(value, mx.array):
        return value.astype(mx.uint32).reshape(1) if value.dtype != mx.uint32 or value.ndim != 1 else value
    return mx.array([int(value)], mx.uint32)


#: Bank capacity (rows) from which ``MTPLX_INKLING_ATTEND_C=1`` takes the class C order: a bank
#: grows in 4,096-row steps, so this is about 28K tokens of history and up.
ATTEND_C_FROM = 32768
#: Maximum global bank capacity served by the single-pass atomic-merge split-K kernel (40 sliding
#: visits + short global visits up to 8,192 keys; global visits >= ATTEND_C_FROM keep attend_c).
ATOMIC_GLOBAL_MAX_KEYS = 8192


def attend_c_enabled():
    """The class C long-history order for global visits (``attend_c``) at bank capacities
    >= ``ATTEND_C_FROM`` (32K–200K+): on by default for both BF16 and FP16 streams.
    ``MTPLX_INKLING_ATTEND_C=0`` restores the class A exact order."""
    return os.environ.get("MTPLX_INKLING_ATTEND_C", "1").strip().lower() not in {"0", "off", "false", "no"}


def attend_atomic_enabled():
    """Single-pass atomic-merge split-K attention for sliding visits and short global visits
    (``<= ATOMIC_GLOBAL_MAX_KEYS``): OFF by default on M5 Max (measured -3.0% vs parallel
    2-launch merge in 10-arm bisect); ``MTPLX_INKLING_ATTEND_ATOMIC=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_ATTEND_ATOMIC", "0").strip().lower() in {"1", "on", "true", "yes"}


def _native_launch_atomic():
    from mtplx.engine import runtime as engine_runtime

    if not engine_runtime.available():
        return None
    return engine_runtime.native_module().launch_atomic


@lru_cache(maxsize=None)
def _attend_atomic_source(dtype_c, window, blocks, threshold, scale_bits, rows, long_mode, wide, rg, ng):
    """Build complete MSL source for single-pass atomic-merge split-K attention.

    Reproduces ``_PARTIALS`` + ``_MERGE`` bit-for-bit in a single Metal dispatch:
    every split-K threadgroup writes its partial ``(po, pm, ps)`` to pooled temporary scratch,
    issues a device fence + ``atomic_fetch_add_explicit(&done[r * 8 + g], 1, acq_rel)``, and
    the last finishing simdgroup per ``(row, kv_head)`` immediately reduces all ``span`` splits
    for its 3 query heads, folds the sink, applies inline ``sigmoid(gate)``, writes ``hg``,
    and resets its counter to 0.
    """
    kname = (
        f"custom_kernel_mtplx_inkling_fast_attend_atomic_{dtype_c}_"
        f"{'win' if window else 'glb'}_b{blocks}_th{threshold}_r{rows}_l{long_mode}"
        + (f"_w{rg}x{ng}" if wide else "")
    )
    partials_body = _PARTIALS_WIDE if wide else _PARTIALS
    # Rewrite array shape/stride lookups to read from the packed Meta struct (slot 17):
    # inputs order: 0:q, 1:kc, 2:vc, 3:kr, 4:vr, 5:prof, 6:sink, 7:gate, 8:pos, 9:count, 10:newest
    partials_body = (
        partials_body
        .replace("kc_shape[2]", "meta[1].shapes[2]")
        .replace("q_strides[", "meta[0].strides[")
        .replace("kc_strides[", "meta[1].strides[")
        .replace("vc_strides[", "meta[2].strides[")
        .replace("kr_strides[", "meta[3].strides[")
        .replace("vr_strides[", "meta[4].strides[")
        .replace("sink_strides[", "meta[6].strides[")
    )
    defines = (
        f"#include <metal_stdlib>\n"
        f"#include <metal_atomic>\n"
        f"using namespace metal;\n"
        f"typedef bfloat bfloat16_t;\n"
        f"typedef {dtype_c} T;\n"
        f"constexpr constant bool WINDOW = {'true' if window else 'false'};\n"
        f"constexpr constant int BLOCKS = {int(blocks)};\n"
        f"constexpr constant int THRESH = {int(threshold)};\n"
        f"constexpr constant uint SCALE = {int(scale_bits)}u;\n"
        f"constexpr constant int ROWS = {int(rows)};\n"
        f"constexpr constant int LONG = {int(long_mode)};\n"
    )
    if wide:
        defines += f"constexpr constant int RG = {int(rg)};\nconstexpr constant int NG = {int(ng)};\n"
    meta_struct = """
struct PackedInputMeta {
    long strides[4];
    uint shapes[4];
};
"""
    merge_tail = _METAL["_attend_atomic_source.merge_tail"]
    src = (
        defines
        + meta_struct
        + _HEADER
        + f"""
kernel void {kname}(
    const device T* q [[buffer(0)]],
    const device T* kc [[buffer(1)]],
    const device T* vc [[buffer(2)]],
    const device T* kr [[buffer(3)]],
    const device T* vr [[buffer(4)]],
    const device T* prof [[buffer(5)]],
    const device T* sink [[buffer(6)]],
    const device T* gate [[buffer(7)]],
    const device uint* pos [[buffer(8)]],
    const device uint* count [[buffer(9)]],
    const device uint* newest [[buffer(10)]],
    device T* hg [[buffer(11)]],
    device float* po [[buffer(12)]],
    device float* pm [[buffer(13)]],
    device float* ps [[buffer(14)]],
    const device uint* done_seed [[buffer(15)]],
    device atomic_uint* done [[buffer(16)]],
    constant PackedInputMeta* meta [[buffer(17)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
"""
        + partials_body
        + merge_tail
        + "\n}\n"
    )
    return kname, src


def _attend_atomic(q, prof, sink, gate_logits, k_rows, v_rows, keys, values, pos_a, count_a, newest_a,
                   *, window, blocks, threshold, rows, long_mode):
    """Execute single-pass atomic-merge split-K attention via native ``launch_atomic``."""
    launch_atomic = _native_launch_atomic()
    if launch_atomic is None:
        return None
    dtype = q.dtype
    dtype_c = "bfloat16_t" if dtype == mx.bfloat16 else "half"
    wide = rows > WIDE_GROUP
    groups = -(-rows // WIDE_GROUP) if wide else 1
    tg_rows = WIDE_GROUP if wide else rows
    kname, ksrc = _attend_atomic_source(
        dtype_c, bool(window), int(blocks), int(threshold), int(SCALE_BITS),
        int(rows), int(long_mode), bool(wide), WIDE_GROUP, groups,
    )
    chains = rows * HEADS * blocks
    (hg,) = launch_atomic(
        kname,
        ksrc,
        [q, keys, values, k_rows, v_rows, prof, sink, gate_logits, pos_a, count_a, newest_a],
        [(1, rows, HEADS * HEAD_DIM)],
        [dtype],
        [chains * HEAD_DIM * 4, chains * 4, chains * 4],
        rows * KV_HEADS + 1,  # per-(row, kv_head) atomic counters + untouched zero sentinel
        (blocks * groups, KV_HEADS, 1),
        (32 * tg_rows, 1, 1),
        False,
        True,
    )
    return hg


def profiles(rel, rel_basis):
    """RC6's relative profile ``rel @ rel_basis`` (bf16), one product for the panel: lane F1's launch
    where proven (``nax_profile.py``), else the library's."""
    from .nax_profile import profile

    return profile(rel, rel_basis, lambda: rel @ rel_basis.astype(rel.dtype))


def attend(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
           rel_basis, *, window, plan=None, one_launch_window=False, long=None, grouped=None):
    """The gated attention result of a panel, ``(1, W, 3072)`` in the query dtype.

    ``q (1, W, 24, 128)``, ``rel (1, W, 24, 16)``, ``sink (1, W, 24)``,
    ``gate_logits (1, W, 3072)`` and ``k_rows``, ``v_rows (1, 8, W, 128)`` come from stage A.
    ``keys``/``values`` are the committed history, read in place: ``window=True`` for a
    ring in physical order with ``newest``/``count``, ``window=False`` for a bank whose
    first ``count`` slots are positions ``0 .. count - 1``. ``count``, ``newest`` and
    ``pos`` are uint32 arrays (or ints, for tests); they never become shapes.

    ``long`` (default: on for global visits of bf16 and fp16 panels, the order by ``long_order``; 1 or 2
    to choose) takes the exact long-history tile order for the committed keys; ``long=False``
    keeps MLX's per-key order everywhere. All give RC6's bits. ``grouped`` (default: global
    visits of more than ``WIDE_GROUP`` rows) takes the row-grouped partials; ``False`` keeps one
    threadgroup for the whole panel (which holds the tile order only up to 8 rows).

    Raises ``FusedAttentionDeclined`` where ``decline_reason`` is not ``None`` (a reduction
    this route does not serve, or bits that differ from MLX's on this Mac): call
    ``decline_reason`` at warm-up and run RC6's stage, counted, instead.

    With ``MTPLX_INKLING_ATTEND_NAX=1`` (default on NAX GPUs, M5+), panels of ``W = 2..16``
    rows across both sliding-window rings and global banks (all context lengths ``0..200K+``)
    route through ``attend_nax.attend_nax_single`` (Metal 4.0 ``matmul2d`` with on-the-fly
    relative bias); ``W = 1``, ``W > 16``, M1-M4, CPU, and explicit legacy flags keep the
    existing ``attend_c`` / scalar routes untouched.

    With ``MTPLX_INKLING_ATTEND_C=1`` a global visit whose bank holds ``ATTEND_C_FROM`` rows or
    more takes ``attend_c`` (class C: matrix-unit products in a fixed order, bounded rounding
    against RC6; every width, so the one-token step and the verify rows share one law).
    """
    rows = int(q.shape[1])
    if (
        2 <= rows <= 16
        and plan is None
        and not one_launch_window
        and long is None
        and grouped is None
    ):
        from . import attend_nax

        if attend_nax.eligible(
            q, keys, values, k_rows, v_rows,
            rel=rel, rel_basis=rel_basis,
            min_rows=2, max_rows=16, max_slots=1,
        ):
            if isinstance(count, mx.array):
                # ReplaySite-safe: derive split band solely from static capacity, never count.item().
                cap_n = int(keys.shape[2])
                ns = attend_nax.window_n_splits(cap_n) if window else attend_nax.global_n_splits(cap_n)
            else:
                cnt_n = int(count)
                ns = attend_nax.window_n_splits(cnt_n) if window else attend_nax.global_n_splits(cnt_n)
            try:
                return attend_nax.attend_nax_single(
                    q,
                    keys,
                    values,
                    k_rows,
                    v_rows,
                    sink,
                    rel=rel,
                    rel_basis=rel_basis,
                    gate_logits=gate_logits,
                    tree=False,
                    global_visit=not window,
                    apply_tau=False,
                    window=WINDOW if window else 0,
                    pos_mx=_u32(pos),
                    count_mx=_u32(count),
                    newest_mx=_u32(newest),
                    n_splits=ns,
                )
            except launch_limits.GroupRefused:
                pass
    if not window and attend_c_enabled() and q.dtype in (mx.bfloat16, mx.float16) and keys.shape[2] >= ATTEND_C_FROM:
        return attend_c(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
                        rel_basis, window=False)
    plan = plan or reduction_plan()
    reason = decline_reason(q.dtype, plan)
    if reason is not None:
        raise FusedAttentionDeclined(f"fused attention declined on this Mac: {reason} ({DECLINED[(str(q.dtype), plan)][1]})")
    return _attend(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
                   rel_basis, window=window, plan=plan, one_launch_window=one_launch_window, long=long,
                   grouped=grouped)


def _resolve_long_mode(dtype, *, window, rows, wide, long, tree_ok=None):
    """Return the active ``LONG`` order (0, 1, or 2) for BF16/FP16 global decode attention."""
    if not long or window or dtype not in (mx.bfloat16, mx.float16):
        return 0
    if not (rows <= 8 or wide):
        return 0
    ok = lane_tree_ok() if tree_ok is None else bool(tree_ok)
    return int(long) if ok else 0


def _attend(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
            rel_basis, *, window, plan, one_launch_window=False, long=None, grouped=None):
    rows = q.shape[1]
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"A panel holds 1 to {MAX_ROWS} rows, got {rows}")
    threshold, blocks = plan or reduction_plan()
    # One launch for a window visit is exact too, but measured slower than two at 1 to 8 rows
    # (lanes/l2/bench-window-1launch.json): too little parallelism per threadgroup.
    if window and blocks <= 128 and one_launch_window:
        hg = attend_window(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest,
                           pos, rel_basis, plan=(threshold, blocks), or_none=True)
        if hg is not None:
            return hg
    dtype = q.dtype
    if long is None or long is True:
        long = long_order(rows)
    prof = profiles(rel, rel_basis)
    pos_a, count_a, newest_a = _u32(pos), _u32(count), _u32(newest)
    # Single-pass atomic-merge split-K attention for sliding visits and short global visits
    # (<= ATOMIC_GLOBAL_MAX_KEYS): full split-K GPU parallelism in 1 launch (Class A bit-exact).
    if (
        attend_atomic_enabled()
        and not one_launch_window
        and grouped is None
        and blocks >= 32
        and blocks % 32 == 0
        and dtype in (mx.bfloat16, mx.float16)
        and (window or int(keys.shape[2]) <= ATOMIC_GLOBAL_MAX_KEYS)
    ):
        atomic_wide = not window and rows > WIDE_GROUP
        long_mode = _resolve_long_mode(
            dtype, window=window, rows=rows, wide=atomic_wide, long=long
        )
        hg = _attend_atomic(
            q, prof, sink, gate_logits, k_rows, v_rows, keys, values, pos_a, count_a, newest_a,
            window=window, blocks=blocks, threshold=threshold, rows=rows, long_mode=long_mode,
        )
        if hg is not None:
            return hg
    # Global visits of a panel wider than WIDE_GROUP rows take the row-grouped partials, which
    # hold the long-history order at every width (the same bits as the per-key order).
    wide = (not window and rows > WIDE_GROUP) if grouped is None else bool(grouped)
    template = [
        ("T", dtype),
        ("WINDOW", bool(window)),
        ("BLOCKS", blocks),
        ("THRESH", threshold),
        ("SCALE", SCALE_BITS),
        ("ROWS", rows),
        ("LONG", _resolve_long_mode(dtype, window=window, rows=rows, wide=wide, long=long)),
    ]
    chains = rows * HEADS * blocks
    if not wide and rows > WIDE_GROUP:
        narrow = dict(inputs=[q, keys, values, k_rows, v_rows, prof, sink, pos_a, count_a, newest_a],
                      template=template, grid=(32 * rows * blocks, KV_HEADS, 1), threadgroup=(32 * rows, 1, 1),
                      output_shapes=[(chains * HEAD_DIM,), (chains,), (chains,)],
                      output_dtypes=[mx.float32, mx.float32, mx.float32])
        instead = f"a {rows}-row panel's partials run in row groups of {WIDE_GROUP} (the same bits)"
        if not _kernel("mtplx_inkling_fast_attend_partials", _PARTIALS, _HEADER).runs(instead, **narrow):
            # Issue #706: this GPU cannot run the whole panel in one threadgroup of 32 x rows threads for this
            # pipeline (an M1 Max allows 704, 22 rows, where a copy round's panel takes 25). The row-grouped
            # partials run every row's chain loop as the same code on the same keys, so the same bits.
            wide = True
    if wide:
        groups = -(-rows // WIDE_GROUP)
        po, pm, ps = _kernel("mtplx_inkling_fast_attend_partials_wide", _PARTIALS_WIDE, _HEADER)(
            inputs=[q, keys, values, k_rows, v_rows, prof, sink, pos_a, count_a, newest_a],
            template=[*template, ("RG", WIDE_GROUP), ("NG", groups)],
            grid=(32 * WIDE_GROUP * blocks * groups, KV_HEADS, 1),
            threadgroup=(32 * WIDE_GROUP, 1, 1),
            output_shapes=[(chains * HEAD_DIM,), (chains,), (chains,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        po, pm, ps = _kernel("mtplx_inkling_fast_attend_partials", _PARTIALS, _HEADER)(
            inputs=[q, keys, values, k_rows, v_rows, prof, sink, pos_a, count_a, newest_a],
            template=template,
            grid=(32 * rows * blocks, KV_HEADS, 1),
            threadgroup=(32 * rows, 1, 1),
            output_shapes=[(chains * HEAD_DIM,), (chains,), (chains,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    (hg,) = _kernel("mtplx_inkling_fast_attend_merge", _MERGE)(
        inputs=[po, pm, ps, gate_logits, pos_a, count_a],
        template=[("T", dtype), ("WINDOW", bool(window)), ("BLOCKS", blocks), ("THRESH", threshold)],
        grid=(1024 * HEADS, rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, rows, HEADS * HEAD_DIM)],
        output_dtypes=[dtype],
    )
    return hg


# ----------------------------------------------------------------------------------------
# Class C variant for long histories (bounded rounding against RC6, row-stable by design).
#
# The exact path repeats MLX's per-key arithmetic: a cross-lane sum per key and query and a
# rescale of the running output after every key. With 4 to 8 rows that order is compute
# bound (about 50 instructions per key and query). This variant reads the same bytes once
# per panel and changes only the order of additions: the history is cut into fixed chunks
# of CHUNK absolute positions (so the order depends neither on the panel width nor on the
# bank capacity); one threadgroup per (chunk, key/value head, group of 8 rows) stages 32-key
# tiles of keys and values in threadgroup memory once for its rows and the three query heads
# that share them; each simdgroup owns three query vectors from scores to weighted sum, so
# only the tile loads need a threadgroup barrier; the running output is rescaled once per
# tile. A second launch merges the chunks in ascending order, adds the sink, and applies
# RC6's gate. Every per-(row, head) order is fixed by absolute positions, so a row's bits do
# not depend on how many rows share the launch.
# ----------------------------------------------------------------------------------------

CHUNK = 1024

# One simdgroup per block of 8 query vectors (the panel's rows x 3 heads, packed: query
# qq = 3 * row + head). Matrix products on 8x8 simdgroup matrices: scores S^T = K . Q^T over
# 16 blocks of 8 dims, weighted sum O += P . V over 16 blocks of 8 dims. This GPU's matrix
# product gives each element the same arithmetic wherever its row and column sit
# (`l2/probe-mma.json`), so packing rows does not break row stability. No fragment layout is
# assumed: per-element work (bias, mask, softmax) goes through a small threadgroup tile, and
# the per-row rescale is loaded as a matrix with constant rows, so it lands in the
# accumulator's own lane layout.
_HEADER_C = _METAL["_HEADER_C"]

_PARTIALS_C = _METAL["_PARTIALS_C"]


_MERGE_C = _METAL["_MERGE_C"]

_INPUTS["mtplx_inkling_fast_attend_partials_c"] = ["q", "kc", "vc", "kr", "vr", "prof", "pos", "count", "newest"]
_OUTPUTS["mtplx_inkling_fast_attend_partials_c"] = ["po", "pm", "pl"]
_INPUTS["mtplx_inkling_fast_attend_merge_c"] = ["po", "pm", "pl", "sink", "gate", "pos", "count"]
_OUTPUTS["mtplx_inkling_fast_attend_merge_c"] = ["hg"]


def attend_c(q, rel, sink, gate_logits, k_rows, v_rows, keys, values, count, newest, pos,
             rel_basis, *, window):
    """Class C sibling of ``attend`` for global visits: same inputs and output.

    Bounded rounding against RC6 (a different, fixed order of additions); row-stable by
    construction (every per-(row, head) order is set by absolute key positions: chunks of
    ``CHUNK``, tiles of 32, dims in order, butterfly lane sums), independent of the panel
    width and of the bank capacity.
    """
    if window:
        raise NotImplementedError("attend_c serves global visits; window visits use attend")
    rows = q.shape[1]
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"A panel holds 1 to {MAX_ROWS} rows, got {rows}")
    dtype = q.dtype
    if dtype not in (mx.bfloat16, mx.float16):
        raise ValueError("attend_c reads bf16 or fp16 keys and values")
    prof = profiles(rel, rel_basis)
    pos_a, count_a, newest_a = _u32(pos), _u32(count), _u32(newest)
    nch = -(-(keys.shape[2] + 32) // CHUNK)     # every position the bank can hold
    qblocks = -(-(GROUP * rows) // 8)          # blocks of 8 query vectors
    per_group = min(qblocks, 3)                 # simdgroups a threadgroup (threadgroup memory)
    groups = -(-qblocks // per_group)
    chains = nch * KV_HEADS * 8 * qblocks       # [chunk][kv head][query of the head, padded]
    po, pm, pl = _kernel("mtplx_inkling_fast_attend_partials_c", _PARTIALS_C, _HEADER_C)(
        inputs=[q, keys, values, k_rows, v_rows, prof, pos_a, count_a, newest_a],
        template=[("T", dtype), ("WINDOW", False), ("CHUNK", CHUNK), ("SCALE", SCALE_BITS), ("QB", per_group)],
        grid=(32 * per_group * nch, KV_HEADS, groups),
        threadgroup=(32 * per_group, 1, 1),
        output_shapes=[(chains * HEAD_DIM,), (chains,), (chains,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (hg,) = _kernel("mtplx_inkling_fast_attend_merge_c", _MERGE_C)(
        inputs=[po, pm, pl, sink, gate_logits, pos_a, count_a],
        template=[("T", dtype), ("WINDOW", False), ("CHUNK", CHUNK)],
        grid=(128 * HEADS, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, HEADS * HEAD_DIM)],
        output_dtypes=[dtype],
    )
    return hg
