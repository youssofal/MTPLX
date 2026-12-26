"""Inkling prompt attention in one launch per visit, on the GPU's tensor units.

What one prompt call computes, for query row r of the chunk (absolute position p), query head h:
the logits ``q.k_c / sqrt(128) + bias(p - c)`` over the keys c the row may see (``c <= p``, and
on a window visit ``p - c < 1024``), where ``bias(d)`` is the row's profile entry d for d below
the profile's extent and 0 beyond it, plus one more logit, the sink ``s[r, h]``, whose value is
zero; the output is the softmax of those logits applied to the values.

The default prompt route builds that from the library's attention: a bias tensor written per
call, the bank copied with a zero row appended for the sink, every key of the call computed
whether a row may see it or not, and past about 19,400 keys a decode-shaped kernel that has no
matrix units. Here a launch computes it for a whole visit:

* Blocks. A simdgroup holds 16 consecutive query rows of one head; a threadgroup holds the
  three heads that share a key/value head (times ``TG_M / 3`` row blocks), so every key and
  value piece the threadgroup loads serves all three. All simdgroups of a threadgroup walk the
  same 32-key tiles, held together by a barrier each tile so they share them in the cache.
* Products. The tensor-unit multiply and the register layout of its 16 x 16 pieces are the
  installed MLX's own (``mlx::steel::BaseNAXFrag``: a 16 x 32 x 16 multiply-accumulate with
  float sums), read from the headers MLX ships when the launch is first built
  (``mtplx.kernels.library_headers``): none of the library's text lives in this tree. Scores
  over the head in eight 16-wide steps; the value product over each tile in two 16-key steps,
  the probabilities entering as float. Scores, the running maximum and sum, and the output
  stay in float.
* The softmax is online and opened by the sink: before the first key a row's maximum is its
  sink logit, its sum 1 and its output 0, which is the sink's own term (value zero).
* Tiles. A threadgroup visits only the tiles one of its rows may see: from the first key of
  its earliest row's window (or key 0) to its latest row's own position. Tiles at a distance of
  at least the profile's extent from every row of the threadgroup need no bias and no mask
  (on a global visit at long context, nearly all of them); the rest are masked per element and
  read their bias from the profile.
* Keys, values, queries, profiles and sinks are read in place through their strides: nothing
  is concatenated, no bias or mask tensor exists, the launch writes only its output
  ``(1, rows, heads, 128)`` in the query type.

Class C against the default prompt route: the same sums in another order, all in float. Against
the exact value (float64), per call, its outputs are as often correctly rounded as the default
route's where that uses the library's attention (below about 19,400 keys) and far more often past
it, where the default route rounds per-block partial outputs (lanes/p2/acc-1). Off by default
(``MTPLX_INKLING_PROMPT_FLASH``); :func:`decline` names why a call is not served.
"""

from __future__ import annotations

import os
import re
import struct
from functools import lru_cache
from threading import Lock

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

from mtplx.kernels import library_headers

_METAL = metal_beside(__file__)

HEAD_DIM = 128
BM_MPP = 64
BK_MPP = 32
MPP_THREADS = 128
MPP_ENV = "MTPLX_INKLING_PROMPT_FLASH_MPP"
_mpp_lock = Lock()
_mpp_checks: dict[tuple[str, bool], str | None] = {}
#: Simdgroups a threadgroup: the heads of one key/value head times row blocks of 16 (3 for
#: Inkling: one block of each head). At >= 1,024 prompt rows on tensor units, ``TG_M_WIDE = 6``
#: (32 Q-rows x 3 Q-heads = 96 queries per TG, 192 threads) doubles K/V L1/L2 reuse while
#: keeping full GPU saturation across 8 KV heads.
TG_M = 3
TG_M_WIDE = 6
TG_M_WIDE_MIN_ROWS = 1024

# Ours, after the library's text: four consecutive elements of one row of a piece. ``step`` 0:
# one 8-byte load (unit stride along the head and every other stride a multiple of four elements,
# so every address formed is a multiple of four elements from the view's first element, which the
# prompt read's views keep at the start of their array); otherwise element by element at ``step``.
# And the store of four into the launch's own output, plus aligned 8-byte relative-bias profile
# loads for interior tiles.
_HEADER = _METAL["_HEADER"]

# A lane holds two rows of each 16 x 16 piece (fr and fr + 8) and four consecutive columns of
# each (fc .. fc + 3), as the library places them: element 4 rp + c is row fr + 8 rp, column fc + c.
# INK_FENCE_NOTE: with every loop unrolled the compiler issues all of a tile's key loads (and all of
# its value loads) before the first multiply: 64 registers of loads live at once. A simdgroup fence
# halfway through each loop holds the second half's loads back; the numbers are unchanged and a tile
# runs 1.4 to 1.6x faster at 16K to 128K keys (lanes/p2/fexp3-1.json).
_SOURCE = _METAL["_SOURCE"]

# The same launch for a GPU without tensor units (M1 to M4): the walk, the masks, the bias, the online softmax and
# the sink are the launch above, line for line; the two products run on the simdgroup's 8 x 8 matrix fragments
# (``mlx::steel::BaseMMAFrag``, read from the installed MLX's headers like the tensor-unit piece). A lane's 16 x 16
# piece is its four 8 x 8 fragments: rows fr and fr + 8, columns fc, fc + 1, fc + 8, fc + 9 (element 4 rp + c is
# row fr + 8 rp, column fc + (c & 1) + 8 (c >> 1)); the lanes sharing a row are the same as above (xor 1, xor 8).
# Scores take the keys transposed per fragment (two keys a lane at one dimension); values take two consecutive
# dimensions a lane. The probabilities enter the value product as float, as above.
_HEADER_SIMD = """
#define INK_EVERY _Pragma("clang loop unroll_count(8)")

template <typename E>
inline vec<E, 2> ink_two(const device E* p, uint step) {
    if (step == 0u) {
        return *reinterpret_cast<const device vec<E, 2>*>(p);
    }
    return vec<E, 2>(p[0], p[step]);
}

template <typename E>
inline void ink_put_two(device E* p, vec<E, 2> x) {
    *reinterpret_cast<device vec<E, 2>*>(p) = x;
}
"""

_SOURCE_SIMD = _METAL["_SOURCE_SIMD"]

# The result of one element: the attention in the query type; gated, then times the sigmoid of
# the row's gate logit as the layer applies it (``h.astype(float32) * sigmoid(gate.astype(float32))``,
# rounded to the query type), the sigmoid in its stable form, 1 / (1 + e^|x|) mirrored at 0.
_RESULT = "#define INK_RESULT(Y_, V_, DIM_) Y_ = T(V_);\n"
_RESULT_GATED = _METAL["_RESULT_GATED"]


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


SCALE_BITS = _float_bits(HEAD_DIM ** -0.5)


def library_text():
    """``(text, None)`` with the installed MLX's tensor-unit pieces, or ``(None, why)``."""
    return library_headers.text("tensor_tiles")


def simd_text():
    """``(text, None)`` with the installed MLX's 8 x 8 simdgroup-matrix fragments, or ``(None, why)``."""
    return library_headers.text("simd_tiles")


#: The plain form serves M1 to M4 by default (class C, the same class as the tensor form on M5): built and checked at
#: first use on the real M4 (X1, macOS 15.7.3, both streams), level with plain mlx-lm on that path (P1's
#: ``lanes/p1/m4-table.md``). ``MTPLX_INKLING_PROMPT_FLASH_SIMD=0`` keeps those Macs on the stock attention.
SIMD_ENV = "MTPLX_INKLING_PROMPT_FLASH_SIMD"
#: The plain form with one staging of keys and values that all simdgroups of a threadgroup fill and read together
#: (M1 to M4, heads in threes, none of the library's headers). Only for a measurement, ``=1``: the default from 3.0.0 to
#: 3.1.0, it gave an M2 Pro's GPU other numbers on every run, 9 to 79 of 4,800 rows wrong and some not a number, where
#: the plain form gave the same right ones 480 times out of 480 (#763 fits it).
SIMD_TG_KV_ENV = "MTPLX_INKLING_PROMPT_FLASH_TG_KV"


def simd_tg_kv_enabled() -> bool:
    """Whether the plain form shares one staging of keys and values per threadgroup: only when asked."""
    return os.environ.get(SIMD_TG_KV_ENV, "").strip().lower() in ("1", "on", "true", "yes")


def _plain_form_off():
    """``SIMD_ENV=0`` (or off/false/no) on a Mac without the tensor units: the stock attention, as before 2.13."""
    return os.environ.get(SIMD_ENV, "").strip().lower() in ("0", "off", "false", "no")


def form():
    """Which form of the launch this Mac runs, chosen from its GPU family: ``"tensor"`` (the tensor units, M5) or
    ``"simd"`` (8 x 8 simdgroup matrices, M1 to M4; ``SIMD_ENV=0`` keeps those Macs on the stock attention), or
    None (no GPU, the plain form switched off, or required headers unavailable)."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    if tensor_units():
        return "tensor" if library_text()[0] is not None else None
    if _plain_form_off():
        return None
    if simd_tg_kv_enabled():
        return "simd"
    return "simd" if simd_text()[0] is not None else None


def selected():
    """The counter word for a call the launch serves: ``selected`` on the tensor units (M5's counters as before),
    ``simd.selected`` for the plain form (M1 to M4), so the request log says which form read the prompt."""
    return "simd.selected" if form() == "simd" else "selected"


def runs_here():
    """Whether the stage can read prompt chunks on this Mac and settings at all, before a prompt's length and the
    memory decide each chunk: switched on, the stock attention mode, not forced to the stock prompt attention, and a
    form for this GPU (the tensor units, or the plain form on M1 to M4) with the installed library's headers. The
    read's width and its memory pricing (``prompt_route.flash_attention_on``) assume the stage only where this
    holds; elsewhere the stock attention reads, whose planes grow with width times context."""
    from .. import attention as A

    if not A.flash_switch_on():
        return False
    if os.environ.get("MTPLX_INKLING_ATTENTION", "stock") != "stock":
        return False
    if os.environ.get("MTPLX_INKLING_PROMPT_ATTENTION", "fused") == "stock":
        return False
    return form() is not None and not _proof_failed()


#: The loaded model's stream type (bf16; fp16 on the M1 and M2 packs), set by the runtime at load: the type the width
#: rule's first-use proof checks on a Mac without the tensor units (run by ``prove_at_load``, read by ``proven``).
_model_dtype = {"dtype": None}


def set_model_dtype(dtype):
    _model_dtype["dtype"] = dtype


def _proof_failed():
    """Whether a first-use proof of the form this Mac runs failed in this process (F1's F-8: from then on the width
    and its price are the stock attention's, as the stage's own calls already are)."""
    from .. import attention as A

    here = form()
    with A._lock:
        return any(spec[2] == here and reason is not None for spec, reason in A._flash_checks.items())


def proven():
    """Whether this Mac's form passed its first-use proof for the model's type on both visit kinds, as recorded. It
    only reads: nothing is built or run, so any thread may ask (the app's settings and dashboard requests ask the
    width rule from their own threads; F1's F-9). The runtime runs the proofs at load (``prove_at_load``); a proof
    not run reads as unproven, and on a Mac without the tensor units the stock attention's fence then holds."""
    from .. import attention as A

    dtype, here = _model_dtype["dtype"] or mx.bfloat16, form()
    with A._lock:
        return all(A._flash_checks.get((str(dtype), window, here), "not run") is None for window in (True, False))


def prove_at_load():
    """Run by the runtime at load, on the load path before the server reports ready: on a Mac without the tensor
    units, the plain form's first-use proofs for the model's type on both visit kinds, so the width rule finds them
    recorded (a prompt's width is chosen before its first chunk would run them) and the first request builds
    nothing. Returns whether both passed; None where there is nothing to prove (the tensor units, whose width does
    not wait on it, or the stage not running here)."""
    from .. import attention as A

    if tensor_units() or not runs_here():
        return None
    dtype = _model_dtype["dtype"] or mx.bfloat16
    window = A._flash_first_use(dtype, True)
    full = A._flash_first_use(dtype, False)
    return window is None and full is None


@lru_cache(maxsize=None)
def _kernel_simd(gated=False):
    text, why = simd_text()
    if text is None:
        raise RuntimeError(f"library headers: {why}")
    gate_row = ("#define INK_GATE_ROW const device T* gp = gate + (size_t(qrow[rp]) * size_t(HQ) + "
                "size_t(head)) * size_t(D) + size_t(fc);\n") if gated else "#define INK_GATE_ROW\n"
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_simd" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "prof", "sink", "params"] + (["gate"] if gated else []),
        output_names=["out"],
        header=text + _HEADER_SIMD + (_RESULT_GATED if gated else _RESULT) + gate_row,
        source=_SOURCE_SIMD,
        ensure_row_contiguous=False,
    )


def _derive_simd_partial():
    """Derive the key-slice partial-output SIMD kernel from ``_SOURCE_SIMD``.

    Emits unnormalized float32 ``out_acc`` alongside base-2 online-softmax
    statistics ``(out_max, out_sum)`` for a contiguous tile range ``[t_lo, t_hi)``.
    """
    src = _SOURCE_SIMD
    replacements = (
        (
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;\n",
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;\n"
            "    const int t_lo = int(params[2]);\n"
            "    const int t_hi = int(params[3]);\n"
            "    const bool include_sink = int(params[4]) != 0;\n",
        ),
        (
            "    float run_max[2];\n"
            "    float run_sum[2] = {1.0f, 1.0f};\n"
            "    const device T* prof_row[2];\n"
            "    INK_EVERY for (short rp = 0; rp < 2; ++rp) {\n"
            "        const int r = live[rp] ? qrow[rp] : 0;\n"
            "        run_max[rp] = live[rp]\n"
            "            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E\n"
            "            : 0.0f;\n",
            "    float run_max[2];\n"
            "    float run_sum[2] = {include_sink ? 1.0f : 0.0f, include_sink ? 1.0f : 0.0f};\n"
            "    const device T* prof_row[2];\n"
            "    INK_EVERY for (short rp = 0; rp < 2; ++rp) {\n"
            "        const int r = live[rp] ? qrow[rp] : 0;\n"
            "        run_max[rp] = (live[rp] && include_sink)\n"
            "            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E\n"
            "            : -INFINITY;\n",
        ),
        (
            "    const int t_end = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end) : 0;\n"
            "    }\n",
            "    const int t_end_all = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end_all) : 0;\n"
            "    }\n"
            "    t_begin = max(t_begin, t_lo);\n"
            "    const int t_end = min(t_end_all, t_hi);\n",
        ),
        (
            "            const float nm = max(run_max[rp], m);\n"
            "            corr[rp] = fast::exp2(run_max[rp] - nm);\n"
            "            float sum = 0.0f;\n"
            "            INK_EVERY for (short j = 0; j < 2; ++j) {\n"
            "                INK_EVERY for (short col = 0; col < 4; ++col) {\n"
            "                    const float w = fast::exp2(s[j][rp * 4 + col] - nm);\n"
            "                    s[j][rp * 4 + col] = w;\n"
            "                    sum += w;\n"
            "                }\n"
            "            }\n"
            "            sum += simd_shuffle_xor(sum, ushort(1));\n"
            "            sum += simd_shuffle_xor(sum, ushort(8));\n"
            "            run_sum[rp] = run_sum[rp] * corr[rp] + sum;\n"
            "            run_max[rp] = nm;\n",
            "            const float nm = max(run_max[rp], m);\n"
            "            if (nm > -INFINITY) {\n"
            "                corr[rp] = (run_max[rp] > -INFINITY) ? fast::exp2(run_max[rp] - nm) : 0.0f;\n"
            "                float sum = 0.0f;\n"
            "                INK_EVERY for (short j = 0; j < 2; ++j) {\n"
            "                    INK_EVERY for (short col = 0; col < 4; ++col) {\n"
            "                        const float w = fast::exp2(s[j][rp * 4 + col] - nm);\n"
            "                        s[j][rp * 4 + col] = w;\n"
            "                        sum += w;\n"
            "                    }\n"
            "                }\n"
            "                sum += simd_shuffle_xor(sum, ushort(1));\n"
            "                sum += simd_shuffle_xor(sum, ushort(8));\n"
            "                run_sum[rp] = run_sum[rp] * corr[rp] + sum;\n"
            "                run_max[rp] = nm;\n"
            "            } else {\n"
            "                corr[rp] = 1.0f;\n"
            "                INK_EVERY for (short j = 0; j < 2; ++j) {\n"
            "                    INK_EVERY for (short col = 0; col < 4; ++col) {\n"
            "                        s[j][rp * 4 + col] = 0.0f;\n"
            "                    }\n"
            "                }\n"
            "            }\n",
        ),
        (
            "    // Store: piece p, element 4 rp + 2 h + i is dimension 16 p + 8 h + fc + i of row fr + 8 rp.\n"
            "    INK_EVERY for (short rp = 0; rp < 2; ++rp) {\n"
            "        if (!live[rp]) {\n"
            "            continue;\n"
            "        }\n"
            "        const float inv = 1.0f / run_sum[rp];\n"
            "        device T* o = out + (size_t(qrow[rp]) * size_t(HQ) + size_t(head)) * size_t(D) + size_t(fc);\n"
            "        INK_GATE_ROW\n"
            "        INK_EVERY for (short p = 0; p < DP; ++p) {\n"
            "            INK_EVERY for (short h = 0; h < 2; ++h) {\n"
            "                vec<T, 2> y;\n"
            "                INK_EVERY for (short i = 0; i < 2; ++i) {\n"
            "                    INK_RESULT(y[i], acc[p][rp * 4 + 2 * h + i] * inv, 16 * p + 8 * h + i)\n"
            "                }\n"
            "                ink_put_two(o + 16 * p + 8 * h, y);\n"
            "            }\n"
            "        }\n"
            "    }\n",
            "    // Store unnormalized float32 accumulators and online-softmax stats per row/head.\n"
            "    INK_EVERY for (short rp = 0; rp < 2; ++rp) {\n"
            "        if (!live[rp]) {\n"
            "            continue;\n"
            "        }\n"
            "        const size_t stat_at = size_t(qrow[rp]) * size_t(HQ) + size_t(head);\n"
            "        device float* o = out_acc + stat_at * size_t(D) + size_t(fc);\n"
            "        INK_EVERY for (short p = 0; p < DP; ++p) {\n"
            "            INK_EVERY for (short h = 0; h < 2; ++h) {\n"
            "                const vec<float, 2> y(\n"
            "                    acc[p][rp * 4 + 2 * h],\n"
            "                    acc[p][rp * 4 + 2 * h + 1]\n"
            "                );\n"
            "                ink_put_two(o + 16 * p + 8 * h, y);\n"
            "            }\n"
            "        }\n"
            "        if (fc == 0) {\n"
            "            out_max[stat_at] = run_max[rp];\n"
            "            out_sum[stat_at] = run_sum[rp];\n"
            "        }\n"
            "    }\n",
        ),
    )
    for old, new in replacements:
        if src.count(old) != 1:
            raise RuntimeError(
                f"prompt_flash partial kernel derivation mismatch for: {old.splitlines()[0].strip()}"
            )
        src = src.replace(old, new)
    return src


_SOURCE_SIMD_PARTIAL = _derive_simd_partial()


def _derive_pass_kernel(base_src: str, *, simd: bool) -> str:
    """Derive carry-state outer key-range pass kernel for ``PASS_KEYS = 8192`` SLC tiling.

    ``PASS_MODE`` (template):
      0 = first pass (opens with sink, writes float32 ``out_acc, out_max, out_sum``),
      1 = middle pass (loads ``in_acc, in_max, in_sum``, updates, writes float32 carry state),
      2 = final pass (loads ``in_acc, in_max, in_sum``, finishes remaining keys, normalizes,
          applies inline gate if enabled, and writes final ``out`` in query dtype).
    Executes the exact same sequential 32-key tile recurrence as the single-pass kernel while
    keeping each 8192-key K/V slice resident in SLC/L2 across all query tiles.
    """
    src = base_src
    if simd:
        hist_old = (
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;\n"
        )
        hist_new = (
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;\n"
            "    const int t_lo = int(params[2]);\n"
            "    const int t_hi = int(params[3]);\n"
        )
        init_old = _METAL["_derive_pass_kernel.init_old"]
        init_new = _METAL["_derive_pass_kernel.init_new"]
        range_old = (
            "    const int t_end = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end) : 0;\n"
            "    }\n"
        )
        range_new = (
            "    const int t_end_all = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end_all) : 0;\n"
            "    }\n"
            "    t_begin = max(t_begin, t_lo);\n"
            "    const int t_end = min(t_end_all, t_hi);\n"
        )
        store_old = _METAL["_derive_pass_kernel.store_old"]
        store_new = _METAL["_derive_pass_kernel.store_new"]
    else:
        hist_old = (
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;                              // position of chunk row 0\n"
        )
        hist_new = (
            "    const int rows = int(params[0]);\n"
            "    const int total = int(params[1]);\n"
            "    const int hist = total - rows;                              // position of chunk row 0\n"
            "    const int t_lo = int(params[2]);\n"
            "    const int t_hi = int(params[3]);\n"
        )
        init_old = _METAL["_derive_pass_kernel.init_old.2"]
        init_new = _METAL["_derive_pass_kernel.init_new.2"]
        range_old = (
            "    const int t_end = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;          // keys below this are far from every row\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end) : 0;\n"
            "    }\n"
        )
        range_new = (
            "    const int t_end_all = pos_hi / 32 + 1;\n"
            "    int t_begin = 0;\n"
            "    int t_near = 0;\n"
            "    if (WINDOW > 0) {\n"
            "        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;\n"
            "        t_near = t_begin;\n"
            "    } else {\n"
            "        const int clear = pos_lo - EXTENT + 1;\n"
            "        t_near = clear > 0 ? min(clear / 32, t_end_all) : 0;\n"
            "    }\n"
            "    t_begin = max(t_begin, t_lo);\n"
            "    const int t_end = min(t_end_all, t_hi);\n"
        )
        store_old = _METAL["_derive_pass_kernel.store_old.2"]
        store_new = _METAL["_derive_pass_kernel.store_new.2"]
    for old, new in ((hist_old, hist_new), (init_old, init_new), (range_old, range_new), (store_old, store_new)):
        if src.count(old) != 1:
            raise RuntimeError(f"prompt_flash pass kernel derivation mismatch for: {old.splitlines()[0].strip()}")
        src = src.replace(old, new)
    return src


_SOURCE_PASS = _derive_pass_kernel(_SOURCE, simd=False)
_SOURCE_SIMD_PASS = _derive_pass_kernel(_SOURCE_SIMD, simd=True)


@lru_cache(maxsize=None)
def _kernel_pass(launch_form: str, gated: bool):
    is_simd = launch_form == "simd"
    text, why = simd_text() if is_simd else library_text()
    if text is None:
        raise RuntimeError(f"library headers: {why}")
    gate_row = (
        "#define INK_GATE_ROW const device T* gp = gate + (size_t(qrow[rp]) * size_t(HQ) + "
        "size_t(head)) * size_t(D) + size_t(fc);\n"
    ) if gated else "#define INK_GATE_ROW\n"
    return launch_limits.kernel(
        name=f"mtplx_inkling_prompt_flash_{'simd_' if is_simd else ''}pass" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "prof", "sink", "params", "in_acc", "in_max", "in_sum"] + (["gate"] if gated else []),
        output_names=["out", "out_acc", "out_max", "out_sum"],
        header=text + (_HEADER_SIMD if is_simd else _HEADER) + (_RESULT_GATED if gated else _RESULT) + gate_row,
        source=_SOURCE_SIMD_PASS if is_simd else _SOURCE_PASS,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _kernel_simd_partial():
    text, why = simd_text()
    if text is None:
        raise RuntimeError(f"library headers: {why}")
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_simd_partial",
        input_names=["q", "k", "v", "prof", "sink", "params"],
        output_names=["out_acc", "out_max", "out_sum"],
        header=text + _HEADER_SIMD,
        source=_SOURCE_SIMD_PARTIAL,
        ensure_row_contiguous=False,
    )


# ----------------------------------------------------------------------------------------
# Portable cooperative threadgroup KV staging for M1-M4 SIMD prompt attention (PR #732):
# - 100% public MSL (<metal_simdgroup>, <metal_simdgroup_matrix>), ZERO private MLX headers,
#   and ZERO hardware-specific fragment lane-coordinate assumptions;
# - Shares one 32 x 136 threadgroup K/V tile across TG_M = 6 simdgroups (2 query-row blocks
#   of 16 rows x 3 query heads per KV head = 192 threads, 23.5 KiB total TG memory <= 32 KiB);
# - Supports inline sigmoid output gate on single-pass and outer-pass paths (fixing W8 gated
#   prefill rejection) as well as #422 key-split partial reduction.
# ----------------------------------------------------------------------------------------

_HEADER_SIMD_TG = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

template <typename E>
inline E ink_tg_gate_apply(float val, float gx) {
    const E hv = static_cast<E>(val);
    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gx)));
    return static_cast<E>(float(hv) * (gx < 0.0f ? tail : 1.0f - tail));
}
"""


def _build_simd_tg_source(*, mode: str, gated: bool) -> str:
    """Build portable public-MSL cooperative TG-KV SIMD flash attention body.

    ``mode`` is ``"single"`` (one-pass normalized output), ``"partial"`` (key-slice
    unnormalized accumulators for #422 split reduction), or ``"pass"`` (carry-state
    8192-key SLC outer passes with template ``PASS_MODE in {0, 1, 2}``).
    """
    if mode not in ("single", "partial", "pass"):
        raise ValueError(f"unknown simd tg mode: {mode}")

    extra_params = ""
    if mode == "partial":
        extra_params = (
            "    const int t_lo = int(params[2]);\n"
            "    const int t_hi = int(params[3]);\n"
            "    const bool include_sink = int(params[4]) != 0;\n"
        )
    elif mode == "pass":
        extra_params = (
            "    const int t_lo = int(params[2]);\n"
            "    const int t_hi = int(params[3]);\n"
        )

    if mode == "single":
        init_state = """
    const int safe_row = live ? qrow : 0;
    float run_max = live
        ? float(sink[size_t(safe_row) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
        : -INFINITY;
    float run_sum = live ? 1.0f : 0.0f;
"""
    elif mode == "partial":
        init_state = """
    const int safe_row = live ? qrow : 0;
    float run_max = (live && include_sink)
        ? float(sink[size_t(safe_row) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
        : -INFINITY;
    float run_sum = (live && include_sink) ? 1.0f : 0.0f;
"""
    else:
        init_state = _METAL["_build_simd_tg_source.init_state"]

    if mode == "single":
        range_code = """
    const int t_end = pos_hi / 32 + 1;
    int t_begin = 0;
    int t_near = 0;
    if (WINDOW > 0) {
        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;
        t_near = t_begin;
    } else {
        const int clear = pos_lo - EXTENT + 1;
        t_near = clear > 0 ? min(clear / 32, t_end) : 0;
    }
"""
    else:
        range_code = """
    const int t_end_all = pos_hi / 32 + 1;
    int t_begin = 0;
    int t_near = 0;
    if (WINDOW > 0) {
        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;
        t_near = t_begin;
    } else {
        const int clear = pos_lo - EXTENT + 1;
        t_near = clear > 0 ? min(clear / 32, t_end_all) : 0;
    }
    t_begin = max(t_begin, t_lo);
    const int t_end = min(t_end_all, t_hi);
"""

    write_norm_inner = (
        """
                const device T* gp = gate + stat_at * size_t(D) + size_t(d_off);
                for (int i = 0; i < 16; ++i) {
                    o[i] = ink_tg_gate_apply<T>(s_tile[sg][r_loc * 32 + int(half_k * 16u) + i] * inv, float(gp[i]));
                }
"""
        if gated
        else """
                for (int i = 0; i < 16; ++i) {
                    o[i] = static_cast<T>(s_tile[sg][r_loc * 32 + int(half_k * 16u) + i] * inv);
                }
"""
    )

    if mode == "single":
        epilogue = f"""
    // Store normalized output (with optional inline sigmoid gate) via s_tile.
    for (int c_blk = 0; c_blk < 4; ++c_blk) {{
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short rb = 0; rb < 2; ++rb) {{
            for (short j = 0; j < 4; ++j) {{
                simdgroup_store(acc[rb][c_blk * 4 + j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {{
            const size_t stat_at = size_t(qrow) * size_t(HQ) + size_t(head);
            const int d_off = c_blk * 32 + int(half_k * 16u);
            const float inv = 1.0f / run_sum;
            device T* o = out + stat_at * size_t(D) + size_t(d_off);
{write_norm_inner}
        }}
    }}
"""
    elif mode == "partial":
        epilogue = _METAL["_build_simd_tg_source.epilogue"]
    else:
        unused_gate_in_nonfinal = "        (void)gate;\n" if gated else ""
        epilogue = f"""
    // Store final normalized output (PASS_MODE == 2) or carry-state (PASS_MODE in {{0, 1}}).
    if (PASS_MODE == 2) {{
        (void)out_acc;
        (void)out_max;
        (void)out_sum;
    }} else {{
        (void)out;
{unused_gate_in_nonfinal}    }}
    for (int c_blk = 0; c_blk < 4; ++c_blk) {{
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short rb = 0; rb < 2; ++rb) {{
            for (short j = 0; j < 4; ++j) {{
                simdgroup_store(acc[rb][c_blk * 4 + j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {{
            const size_t stat_at = size_t(qrow) * size_t(HQ) + size_t(head);
            const int d_off = c_blk * 32 + int(half_k * 16u);
            if (PASS_MODE == 2) {{
                const float inv = 1.0f / run_sum;
                device T* o = out + stat_at * size_t(D) + size_t(d_off);
{write_norm_inner}
            }} else {{
                device float* oa = out_acc + stat_at * size_t(D) + size_t(d_off);
                for (int i = 0; i < 16; ++i) {{
                    oa[i] = s_tile[sg][r_loc * 32 + int(half_k * 16u) + i];
                }}
                if (c_blk == 0 && half_k == 0u) {{
                    out_max[stat_at] = run_max;
                    out_sum[stat_at] = run_sum;
                }}
            }}
        }}
    }}
"""

    return f"""
    constexpr int D = 128;
    constexpr int K_STRIDE = 136;
    constexpr int TG_ROWS = (TG_M / G) * 16;
    const float scale_log2 = as_type<float>(uint(SCALE)) * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup union {{
        T raw[32 * K_STRIDE];
        uint4 _align16;
    }} kv_buf;
    threadgroup T* kv_tile = kv_buf.raw;
    threadgroup float s_tile[TG_M][16 * 32];
    threadgroup float f_tile[TG_M][16 * 8];

    const uint tid = thread_position_in_threadgroup.x;
    const int sg = int(tid >> 5);
    const uint lane = tid & 31u;
    const int r_loc = int(lane >> 1);
    const uint half_k = lane & 1u;
    const int kvh = int(threadgroup_position_in_grid.y);
    const int rows = int(params[0]);
    const int total = int(params[1]);
    const int hist = total - rows;
{extra_params}
    // Schedule deepest causal query tiles first to eliminate tail-wave stragglers.
    const int n_qtiles = (rows + TG_ROWS - 1) / TG_ROWS;
    const int qtile = (n_qtiles - 1) - int(threadgroup_position_in_grid.x);
    const int tg_row0 = qtile * TG_ROWS;
    const int tg_row_last = min(tg_row0 + TG_ROWS, rows) - 1;
    const int blk_row0 = tg_row0 + (sg / G) * 16;
    const int head = kvh * G + sg % G;

    const int qrow = blk_row0 + r_loc;
    const bool live = qrow < rows;
    const int pos = hist + qrow;

    const uint q_dim = uint(q_strides[3]);
    const uint k_dim = uint(k_strides[3]);
    const uint v_dim = uint(v_strides[3]);
    const uint tg_threads = uint(TG_M) * 32u;

    // Stage each simdgroup's 16 x 128 query block once through kv_tile into simdgroup_matrix registers.
    const bool q_vec_stride = (q_dim == 1u) && ((uint(q_strides[2]) & 7u) == 0u) && ((uint(q_strides[1]) & 7u) == 0u);
    simdgroup_matrix<T, 8, 8> qm[2][16];
    for (int s2 = 0; s2 < TG_M; ++s2) {{
        const int s2_row0 = tg_row0 + (s2 / G) * 16;
        const int s2_head = kvh * G + s2 % G;
        const device T* q_hbase = q + size_t(s2_head) * size_t(q_strides[1]);
        const bool q_vec = q_vec_stride && ((reinterpret_cast<ulong>(const_cast<device T*>(q_hbase)) & 15ul) == 0ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256u; idx += tg_threads) {{
            const uint qr = idx >> 4;
            const uint qd = (idx & 15u) << 3;
            const int grow = s2_row0 + int(qr);
            threadgroup T* dst = kv_tile + qr * K_STRIDE + qd;
            if (grow < rows) {{
                const device T* qp = q_hbase + size_t(grow) * size_t(q_strides[2]) + size_t(qd) * size_t(q_dim);
                if (q_vec) {{
                    *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<const device uint4*>(qp);
                }} else {{
                    *reinterpret_cast<threadgroup vec<T, 4>*>(dst) =
                        vec<T, 4>(qp[0], qp[q_dim], qp[2u * q_dim], qp[3u * q_dim]);
                    *reinterpret_cast<threadgroup vec<T, 4>*>(dst + 4) =
                        vec<T, 4>(qp[4u * q_dim], qp[5u * q_dim], qp[6u * q_dim], qp[7u * q_dim]);
                }}
            }} else {{
                *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == s2) {{
            for (short rb = 0; rb < 2; ++rb) {{
                for (short kb = 0; kb < 16; ++kb) {{
                    simdgroup_load(qm[rb][kb], kv_tile + (rb * 8) * K_STRIDE + kb * 8, K_STRIDE, ulong2(0, 0), false);
                }}
            }}
        }}
    }}

    simdgroup_matrix<float, 8, 8> acc[2][16];
    for (short rb = 0; rb < 2; ++rb) {{
        for (short db = 0; db < 16; ++db) {{
            acc[rb][db] = simdgroup_matrix<float, 8, 8>(0.0f);
        }}
    }}
{init_state}
    const device T* prof_row = prof + (size_t(safe_row) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
    const uint prof_step = uint(prof_strides[3]);

    const device T* k_base = k + size_t(kvh) * size_t(k_strides[1]);
    const device T* v_base = v + size_t(kvh) * size_t(v_strides[1]);
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);
    const bool k_vec = (k_dim == 1u) && ((k_row & 7u) == 0u)
        && ((reinterpret_cast<ulong>(const_cast<device T*>(k_base)) & 15ul) == 0ul);
    const bool v_vec = (v_dim == 1u) && ((v_row & 7u) == 0u)
        && ((reinterpret_cast<ulong>(const_cast<device T*>(v_base)) & 15ul) == 0ul);

    const int pos_lo = hist + tg_row0;
    const int pos_hi = hist + tg_row_last;
{range_code}
    for (int t = t_begin; t < t_end; ++t) {{
        const int base = t * 32;
        const bool near = t >= t_near;

        // Cooperative 32 x 128 K load shared across all TG_M simdgroups.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += tg_threads) {{
            const uint kr = idx >> 4;
            const uint kd = (idx & 15u) << 3;
            int gkey = base + int(kr);
            gkey = gkey < total ? gkey : 0;
            const device T* kp = k_base + size_t(gkey) * size_t(k_row) + size_t(kd) * size_t(k_dim);
            threadgroup T* dst = kv_tile + kr * K_STRIDE + kd;
            if (k_vec) {{
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<const device uint4*>(kp);
            }} else {{
                *reinterpret_cast<threadgroup vec<T, 4>*>(dst) =
                    vec<T, 4>(kp[0], kp[k_dim], kp[2u * k_dim], kp[3u * k_dim]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(dst + 4) =
                    vec<T, 4>(kp[4u * k_dim], kp[5u * k_dim], kp[6u * k_dim], kp[7u * k_dim]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scores: Q (16 x 128) * K^T (128 x 32) -> s_tile[sg] (16 x 32).
        simdgroup_matrix<float, 8, 8> sc[2][4];
        for (short rb = 0; rb < 2; ++rb) {{
            for (short j = 0; j < 4; ++j) {{
                sc[rb][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}
        for (short kb = 0; kb < 16; ++kb) {{
            simdgroup_matrix<T, 8, 8> km[4];
            for (short j = 0; j < 4; ++j) {{
                simdgroup_load(km[j], kv_tile + (j * 8) * K_STRIDE + kb * 8, K_STRIDE, ulong2(0, 0), true);
            }}
            for (short rb = 0; rb < 2; ++rb) {{
                for (short j = 0; j < 4; ++j) {{
                    simdgroup_multiply_accumulate(sc[rb][j], qm[rb][kb], km[j], sc[rb][j]);
                }}
            }}
        }}
        for (short rb = 0; rb < 2; ++rb) {{
            for (short j = 0; j < 4; ++j) {{
                simdgroup_store(sc[rb][j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over 32 keys per row (2 lanes per row, 16 keys per lane).
        float sv[16];
        float m = -INFINITY;
        const int k_off = int(half_k * 16u);
        for (int i = 0; i < 16; ++i) {{
            float x = s_tile[sg][r_loc * 32 + k_off + i] * scale_log2;
            if (near) {{
                const int key = base + k_off + i;
                const int d = pos - key;
                const bool seen = live && d >= 0 && (WINDOW == 0 || d < WINDOW);
                if (!seen) {{
                    x = -INFINITY;
                }} else if (d < EXTENT) {{
                    x = fma(float(prof_row[uint(d) * prof_step]), LOG2E, x);
                }}
            }} else if (!live) {{
                x = -INFINITY;
            }}
            sv[i] = x;
            m = max(m, x);
        }}
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        const float nm = max(run_max, m);
        float corr = 1.0f;
        if (nm > -INFINITY) {{
            corr = (run_max > -INFINITY) ? fast::exp2(run_max - nm) : 0.0f;
            float sum = 0.0f;
            for (int i = 0; i < 16; ++i) {{
                const float w = fast::exp2(sv[i] - nm);
                s_tile[sg][r_loc * 32 + k_off + i] = w;
                sum += w;
            }}
            sum += simd_shuffle_xor(sum, ushort(1));
            run_sum = run_sum * corr + sum;
            run_max = nm;
        }} else {{
            for (int i = 0; i < 16; ++i) {{
                s_tile[sg][r_loc * 32 + k_off + i] = 0.0f;
            }}
        }}

        // Rescale accumulators via constant-row 8 x 8 matrices (zero fragment layout assumptions).
        if (simd_any(corr != 1.0f)) {{
            const int f_col0 = int(half_k * 4u);
            for (int c = 0; c < 4; ++c) {{
                f_tile[sg][r_loc * 8 + f_col0 + c] = corr;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> fr0, fr1;
            simdgroup_load(fr0, f_tile[sg], 8);
            simdgroup_load(fr1, f_tile[sg] + 64, 8);
            for (short db = 0; db < 16; ++db) {{
                acc[0][db].thread_elements()[0] *= fr0.thread_elements()[0];
                acc[0][db].thread_elements()[1] *= fr0.thread_elements()[1];
                acc[1][db].thread_elements()[0] *= fr1.thread_elements()[0];
                acc[1][db].thread_elements()[1] *= fr1.thread_elements()[1];
            }}
        }}

        // Cooperative 32 x 128 V load shared across all TG_M simdgroups.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += tg_threads) {{
            const uint vr = idx >> 4;
            const uint vd = (idx & 15u) << 3;
            int gkey = base + int(vr);
            gkey = gkey < total ? gkey : 0;
            const device T* vp = v_base + size_t(gkey) * size_t(v_row) + size_t(vd) * size_t(v_dim);
            threadgroup T* dst = kv_tile + vr * K_STRIDE + vd;
            if (v_vec) {{
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<const device uint4*>(vp);
            }} else {{
                *reinterpret_cast<threadgroup vec<T, 4>*>(dst) =
                    vec<T, 4>(vp[0], vp[v_dim], vp[2u * v_dim], vp[3u * v_dim]);
                *reinterpret_cast<threadgroup vec<T, 4>*>(dst + 4) =
                    vec<T, 4>(vp[4u * v_dim], vp[5u * v_dim], vp[6u * v_dim], vp[7u * v_dim]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Weighted value sum: P (16 x 32) * V (32 x 128) -> acc (16 x 128).
        simdgroup_matrix<float, 8, 8> pm[2][4];
        for (short rb = 0; rb < 2; ++rb) {{
            for (short j = 0; j < 4; ++j) {{
                simdgroup_load(pm[rb][j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
            }}
        }}
        for (short db = 0; db < 16; ++db) {{
            for (short j = 0; j < 4; ++j) {{
                simdgroup_matrix<T, 8, 8> vm;
                simdgroup_load(vm, kv_tile + (j * 8) * K_STRIDE + db * 8, K_STRIDE);
                simdgroup_multiply_accumulate(acc[0][db], pm[0][j], vm, acc[0][db]);
                simdgroup_multiply_accumulate(acc[1][db], pm[1][j], vm, acc[1][db]);
            }}
        }}
    }}
{epilogue}
"""


_SOURCE_SIMD_TG = _build_simd_tg_source(mode="single", gated=False)
_SOURCE_SIMD_TG_GATED = _build_simd_tg_source(mode="single", gated=True)
_SOURCE_SIMD_TG_PARTIAL = _build_simd_tg_source(mode="partial", gated=False)
_SOURCE_SIMD_TG_PASS = _build_simd_tg_source(mode="pass", gated=False)
_SOURCE_SIMD_TG_PASS_GATED = _build_simd_tg_source(mode="pass", gated=True)


@lru_cache(maxsize=None)
def _kernel_simd_tg(gated: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_simd_tg" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "prof", "sink", "params"] + (["gate"] if gated else []),
        output_names=["out"],
        header=_HEADER_SIMD_TG,
        source=_SOURCE_SIMD_TG_GATED if gated else _SOURCE_SIMD_TG,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _kernel_simd_tg_partial():
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_simd_tg_partial",
        input_names=["q", "k", "v", "prof", "sink", "params"],
        output_names=["out_acc", "out_max", "out_sum"],
        header=_HEADER_SIMD_TG,
        source=_SOURCE_SIMD_TG_PARTIAL,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _kernel_simd_tg_pass(gated: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_simd_tg_pass" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "prof", "sink", "params", "in_acc", "in_max", "in_sum"]
        + (["gate"] if gated else []),
        output_names=["out", "out_acc", "out_max", "out_sum"],
        header=_HEADER_SIMD_TG,
        source=_SOURCE_SIMD_TG_PASS_GATED if gated else _SOURCE_SIMD_TG_PASS,
        ensure_row_contiguous=False,
    )


_DEFAULT_KERNEL_SIMD = _kernel_simd
_DEFAULT_KERNEL_SIMD_PARTIAL = _kernel_simd_partial
_DEFAULT_KERNEL_PASS = _kernel_pass


@lru_cache(maxsize=None)
def _kernel(gated=False):
    text, why = library_text()
    if text is None:
        raise RuntimeError(f"library headers: {why}")
    # The gate is the gate product's own output, row-contiguous: a row is HQ * D logits.
    gate_row = ("#define INK_GATE_ROW const device T* gp = gate + (size_t(qrow[rp]) * size_t(HQ) + "
                "size_t(head)) * size_t(D) + size_t(fc);\n") if gated else "#define INK_GATE_ROW\n"
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "prof", "sink", "params"] + (["gate"] if gated else []),
        output_names=["out"],
        header=text + _HEADER + (_RESULT_GATED if gated else _RESULT) + gate_row,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def tensor_units():
    """Whether this Mac has the tensor units (and macOS) the launch is written for. Read per call, like
    ``nax_available`` (its hardware probe is cached; the M1 to M4 rehearsal switch is not, so a profile or a test
    that sets it after import is obeyed)."""
    from mtplx.nax_detect import nax_available

    return bool(nax_available())


def default_tg_m(
    rows: int,
    group: int,
    launch_form: str | None = None,
    *,
    window: int = 0,
    keys: int = 0,
) -> int:
    """Default ``TG_M`` (simdgroups per threadgroup): honors ``MTPLX_INKLING_PROMPT_FLASH_TGM`` when
    set; otherwise uses ``TG_M_WIDE = 6`` (32 Q-rows x 3 Q-heads = 96 queries/TG, 2x K/V reuse)
    on tensor-unit GPUs for sliding windows or short global contexts (``keys <= 4096``) at
    ``rows >= TG_M_WIDE_MIN_ROWS`` (1024) when ``TG_M_WIDE % group == 0``. Long global attention
    (``window == 0 and keys > 4096``) stays on ``TG_M = 3`` (+7-8% faster at 16K..128K on M5 Max)."""
    raw = os.environ.get("MTPLX_INKLING_PROMPT_FLASH_TGM", "").strip()
    if raw:
        return int(raw)
    effective_form = form() if launch_form is None else launch_form
    if int(window) == 0 and int(keys) > 4096:
        return TG_M
    if effective_form == "tensor" and int(rows) >= TG_M_WIDE_MIN_ROWS and group > 0 and TG_M_WIDE % group == 0:
        return TG_M_WIDE
    return TG_M


def settings():
    """The launch's measured choices, each overridable for measurement: ``(tg_m, tgbar)``."""
    env = os.environ.get
    tg_m = int(env("MTPLX_INKLING_PROMPT_FLASH_TGM", TG_M))
    tgbar = env("MTPLX_INKLING_PROMPT_FLASH_TGBAR", "1") not in ("0", "off", "false")
    return tg_m, tgbar


def decline(query, key, value, profiles, sink, window):
    """None when one launch can serve this prompt call, else a short reason."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "device"
    if form() is None:
        if not tensor_units() and _plain_form_off():
            return "plain_form_off"
        return "no_tensor_units" if not tensor_units() and simd_text()[0] is None else "library_headers"
    if query.dtype not in (mx.bfloat16, mx.float16) or any(
            x.dtype != query.dtype for x in (key, value, profiles, sink)):
        return "dtype"
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or profiles.ndim != 4 or sink.ndim != 3:
        return "geometry"
    batch, heads, rows, width = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    if (batch != 1 or width != HEAD_DIM or key.shape[0] != 1 or key.shape[3] != HEAD_DIM
            or tuple(value.shape) != tuple(key.shape) or not kv_heads or heads % kv_heads
            or not 0 < rows <= keys or profiles.shape[:3] != (1, rows, heads)
            or tuple(sink.shape) != (1, rows, heads) or window < 0):
        return "geometry"
    if heads // kv_heads > 16 or TG_M % (heads // kv_heads):
        return "geometry"
    if not tensor_units() and simd_text()[0] is None:
        if not _use_tg_kv("simd", heads // kv_heads, settings()[1], None, None):
            return "library_headers"
    split_reason = split_budget_decline(rows, keys, window)
    if split_reason is not None:
        return split_reason
    return None


KEY_SPLIT_ENV = "MTPLX_INKLING_FLASH_MAX_KEYS_PER_DISPATCH"
WORK_BUDGET_ENV = "MTPLX_INKLING_FLASH_WORK_BUDGET"
#: Outer key-range pass size for global layers when ``keys > PASS_KEYS``: keeps 8,192 keys
#: (~32 MB of K+V) resident in Apple Silicon SLC/L2 across all query tiles on every pass.
#: Set ``MTPLX_INKLING_FLASH_PASS_KEYS=0`` to disable outer passes (single-pass rollback).
PASS_KEYS = 8192
PASS_KEYS_ENV = "MTPLX_INKLING_FLASH_PASS_KEYS"
# Watchdog-safe per-dispatch caps on non-tensor GPUs (#422). M1/M2 simd matrix
# throughput is lower than M3/M4/M5, so long full-attention prefills split the
# key axis into bounded command buffers to stay well under macOS's ~5s display
# watchdog while M5+ tensor units keep the single-launch path untouched.
SIMD_WORK_BUDGET_M1_M2 = 4 * 1024 * 1024
SIMD_MAX_KEYS_M1_M2 = 8192
SIMD_WORK_BUDGET_M3_M4 = 16 * 1024 * 1024
SIMD_MAX_KEYS_M3_M4 = 16384
TILE_KEYS = 32
MIN_SLICE_KEYS = TILE_KEYS
_ARCH_GEN_RE = re.compile(r"g(\d{2})[a-z]?$")


def split_partial_scratch_bytes(rows: int, heads: int = 24) -> int:
    """Peak fp32 scratch bytes held live simultaneously during ``_flash_attention_split``.

    Merging each slice keeps two live fp32 accumulator/max/sum sets
    (``acc``/``run_max``/``run_sum`` and ``part_acc``/``part_max``/``part_sum``):
    ``2 * rows * heads * (HEAD_DIM + 2) * 4`` bytes (48.75 MiB at 2048 x 24).
    """
    r = max(0, int(rows))
    h = max(0, int(heads))
    return 2 * r * h * (HEAD_DIM + 2) * 4


def gpu_generation(architecture: str | None = None) -> int:
    """Return Apple GPU generation number (e.g. 14 for M2, 17 for M5), or 0."""
    if architecture is None:
        from mtplx.nax_detect import gpu_architecture

        architecture = gpu_architecture()
    if not isinstance(architecture, str):
        return 0
    match = _ARCH_GEN_RE.search(architecture.strip().lower())
    return int(match.group(1)) if match else 0


def _positive_env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _resolve_split_budget(
    rows: int,
    keys: int,
    window: int,
    *,
    launch_form: str | None = None,
    architecture: str | None = None,
) -> tuple[str | None, list[tuple[int, int]] | None, str | None]:
    """Compute ``(decline_reason, splits, error_detail)`` for one attention call.

    Never silently bumps an explicit sub-tile key cap (``0 < max_keys < TILE_KEYS``)
    up to ``TILE_KEYS`` and never emits a 32-key tile whose ``rows * TILE_KEYS``
    exceeds ``work_budget``.
    """
    n_rows = max(1, int(rows))
    n_keys = max(1, int(keys))
    total_tiles = max(1, (n_keys + TILE_KEYS - 1) // TILE_KEYS)
    if int(window) > 0:
        return None, [(0, total_tiles)], None
    effective_form = form() if launch_form is None else launch_form
    if effective_form == "tensor":
        return None, [(0, total_tiles)], None
    raw_split = os.environ.get(KEY_SPLIT_ENV, "").strip().lower()
    if raw_split in ("0", "off", "false", "no"):
        return None, [(0, total_tiles)], None

    gen = gpu_generation(architecture)
    if gen <= 14:
        work_budget, max_keys = SIMD_WORK_BUDGET_M1_M2, SIMD_MAX_KEYS_M1_M2
    else:
        work_budget, max_keys = SIMD_WORK_BUDGET_M3_M4, SIMD_MAX_KEYS_M3_M4

    env_max_keys = _positive_env_int(KEY_SPLIT_ENV)
    if env_max_keys is not None:
        if env_max_keys < TILE_KEYS:
            return (
                "split_sub_tile_max_keys",
                None,
                (
                    f"{KEY_SPLIT_ENV}={env_max_keys} is below the minimum "
                    f"{TILE_KEYS}-key tile size"
                ),
            )
        max_keys = env_max_keys
    env_work = _positive_env_int(WORK_BUDGET_ENV)
    if env_work is not None:
        work_budget = env_work

    if n_rows * n_keys <= work_budget and n_keys <= max_keys:
        return None, [(0, total_tiles)], None

    by_work = work_budget // n_rows
    slice_keys = min(max_keys, by_work)
    slice_tiles = slice_keys // TILE_KEYS
    if slice_tiles < 1:
        min_tile_work = n_rows * TILE_KEYS
        return (
            "split_work_budget",
            None,
            (
                f"a single {TILE_KEYS}-key tile at rows={n_rows} requires "
                f"{min_tile_work} pairs, exceeding work_budget={work_budget} "
                f"(max_keys={max_keys})"
            ),
        )
    splits = [
        (t0, min(total_tiles, t0 + slice_tiles))
        for t0 in range(0, total_tiles, slice_tiles)
    ]
    return None, splits, None


def split_budget_decline(
    rows: int,
    keys: int,
    window: int,
    *,
    launch_form: str | None = None,
    architecture: str | None = None,
) -> str | None:
    """Return a short decline reason when explicit split budgets cannot be met by 32-key tiles."""
    reason, _splits, _detail = _resolve_split_budget(
        rows, keys, window, launch_form=launch_form, architecture=architecture
    )
    return reason


def key_split_plan(
    rows: int,
    keys: int,
    window: int,
    *,
    launch_form: str | None = None,
    architecture: str | None = None,
) -> list[tuple[int, int]]:
    """Return contiguous 32-key tile ranges ``[(t_lo, t_hi), ...]`` for one attention call.

    Sliding-window calls and tensor-unit (M5+) dispatches stay single-launch.
    Non-tensor (``simd``) full-attention dispatches whose ``rows * keys`` work
    or total ``keys`` exceed the generation's watchdog budget split along the
    key axis so each Metal dispatch and command buffer finishes promptly (#422).
    Unrecognized non-tensor GPU generations fail closed to the conservative
    M1/M2 budget. Raises ``ValueError`` when explicit sub-tile key limits or
    tight work budgets cannot be satisfied without violating the requested cap.
    """
    reason, splits, detail = _resolve_split_budget(
        rows, keys, window, launch_form=launch_form, architecture=architecture
    )
    if reason is not None or splits is None:
        raise ValueError(detail or f"cannot satisfy flash split budget ({reason})")
    return splits


_LN2 = 0.6931471805599453


def merge_online_softmax(acc_a, max_a, sum_a, acc_b, max_b, sum_b):
    """Merge two base-2 online-softmax accumulators ``(acc, max_log2, sum)`` cleanly."""
    new_max = mx.maximum(max_a, max_b)
    finite = mx.isfinite(new_max)
    safe_max = mx.where(finite, new_max, 0.0)
    a_ok = mx.isfinite(max_a)
    b_ok = mx.isfinite(max_b)
    corr_a = mx.where(
        a_ok, mx.exp((mx.where(a_ok, max_a, safe_max) - safe_max) * _LN2), 0.0
    )
    corr_b = mx.where(
        b_ok, mx.exp((mx.where(b_ok, max_b, safe_max) - safe_max) * _LN2), 0.0
    )
    new_sum = sum_a * corr_a + sum_b * corr_b
    new_acc = acc_a * corr_a[..., None] + acc_b * corr_b[..., None]
    return new_acc, new_max, new_sum


def _use_tg_kv(launch_form, group, tgbar, gate, tg_m_arg):
    """Whether this call shares one staging of keys and values per threadgroup (PR #732): only with
    ``MTPLX_INKLING_PROMPT_FLASH_TG_KV=1``, for ``group == 3`` on GPUs without tensor units, gated or not."""
    _ = gate  # inline sigmoid gate is natively supported across single-pass, split, and pass modes
    if not simd_tg_kv_enabled() or launch_form != "simd" or not tgbar or group != 3:
        return False
    env_tgm = os.environ.get("MTPLX_INKLING_PROMPT_FLASH_TGM", "").strip()
    if tg_m_arg is None and not env_tgm:
        return True
    effective_tgm = int(env_tgm) if tg_m_arg is None else int(tg_m_arg)
    return effective_tgm == 6


def _flash_attention_split(
    query,
    key,
    value,
    profiles,
    sink,
    window,
    splits,
    *,
    tg_m,
    tgbar,
    gate=None,
    tg_kv=False,
):
    _, heads, rows, _ = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    group = heads // kv_heads
    tg_rows = (tg_m // group) * 16
    use_tg_partial = tg_kv and _kernel_simd_partial is _DEFAULT_KERNEL_SIMD_PARTIAL
    kernel = _kernel_simd_tg_partial() if use_tg_partial else _kernel_simd_partial()
    tpl = [
        ("T", query.dtype),
        ("G", group),
        ("TG_M", tg_m),
        ("HQ", heads),
        ("WINDOW", int(window)),
        ("EXTENT", int(profiles.shape[3])),
        ("SCALE", SCALE_BITS),
    ]
    if not use_tg_partial:
        tpl.append(("TGBAR", bool(tgbar)))
    acc = run_max = run_sum = None
    for idx, (t_lo, t_hi) in enumerate(splits):
        include_sink = 1 if idx == 0 else 0
        part_acc, part_max, part_sum = kernel(
            inputs=[
                query,
                key,
                value,
                profiles,
                sink,
                mx.array([rows, keys, int(t_lo), int(t_hi), include_sink], mx.int32),
            ],
            template=tpl,
            grid=(-(-rows // tg_rows) * tg_m * 32, kv_heads, 1),
            threadgroup=(tg_m * 32, 1, 1),
            output_shapes=[(1, rows, heads, HEAD_DIM), (1, rows, heads), (1, rows, heads)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        if acc is None:
            acc, run_max, run_sum = part_acc, part_max, part_sum
        else:
            acc, run_max, run_sum = merge_online_softmax(
                acc, run_max, run_sum, part_acc, part_max, part_sum
            )
        # Flush each slice's Metal command buffer before queueing the next slice
        # so slow-prefill GPUs stay well under the interactivity watchdog (#422).
        mx.eval(acc, run_max, run_sum)
        del part_acc, part_max, part_sum
    out = (acc / run_sum[..., None]).astype(query.dtype)
    if gate is not None:
        return (
            out.reshape(1, rows, heads * HEAD_DIM).astype(mx.float32)
            * mx.sigmoid(gate.astype(mx.float32))
        ).astype(query.dtype)
    return out.transpose(0, 2, 1, 3)


def _enforce_explicit_key_splits(
    rows: int,
    keys: int,
    window: int,
    key_splits: Any,
    *,
    launch_form: str | None = None,
    architecture: str | None = None,
) -> list[tuple[int, int]]:
    """Bound caller-supplied ``key_splits`` by the active watchdog key cap & work budget.

    Ensures explicit ``key_splits`` (such as warm-up checks or tests) can never
    bypass ``MTPLX_INKLING_FLASH_MAX_KEYS_PER_DISPATCH`` or
    ``MTPLX_INKLING_FLASH_WORK_BUDGET`` on non-tensor full-attention dispatches.
    """
    requested = [(int(t_lo), int(t_hi)) for t_lo, t_hi in key_splits]
    n_rows = max(1, int(rows))
    n_keys = max(1, int(keys))
    if int(window) > 0:
        return requested
    effective_form = form() if launch_form is None else launch_form
    if effective_form == "tensor":
        return requested
    raw_split = os.environ.get(KEY_SPLIT_ENV, "").strip().lower()
    if raw_split in ("0", "off", "false", "no"):
        return requested

    reason, _planned, detail = _resolve_split_budget(
        n_rows, n_keys, window, launch_form=effective_form, architecture=architecture
    )
    if reason is not None:
        raise ValueError(detail or f"cannot satisfy flash split budget ({reason})")

    gen = gpu_generation(architecture)
    if gen <= 14:
        work_budget, max_keys = SIMD_WORK_BUDGET_M1_M2, SIMD_MAX_KEYS_M1_M2
    else:
        work_budget, max_keys = SIMD_WORK_BUDGET_M3_M4, SIMD_MAX_KEYS_M3_M4
    env_max_keys = _positive_env_int(KEY_SPLIT_ENV)
    if env_max_keys is not None:
        max_keys = env_max_keys
    env_work = _positive_env_int(WORK_BUDGET_ENV)
    if env_work is not None:
        work_budget = env_work

    slice_keys = min(max_keys, work_budget // n_rows)
    slice_tiles = slice_keys // TILE_KEYS
    if slice_tiles < 1:
        # Only reachable when n_keys < TILE_KEYS and n_rows * n_keys <= work_budget.
        return requested
    bounded: list[tuple[int, int]] = []
    for t_lo, t_hi in requested:
        if t_hi - t_lo <= slice_tiles:
            bounded.append((t_lo, t_hi))
        else:
            for t0 in range(t_lo, t_hi, slice_tiles):
                bounded.append((t0, min(t_hi, t0 + slice_tiles)))
    return bounded


def outer_pass_keys() -> int:
    """Configured outer pass size in keys (default ``PASS_KEYS = 8192``; ``0`` disables)."""
    raw = os.environ.get(PASS_KEYS_ENV, "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return 0
    if raw:
        try:
            val = int(raw)
            return max(TILE_KEYS, (val // TILE_KEYS) * TILE_KEYS) if val > 0 else 0
        except ValueError:
            pass
    return PASS_KEYS


def outer_pass_plan(keys: int, window: int) -> list[tuple[int, int]]:
    """Contiguous 32-key tile ranges ``[(t_lo, t_hi), ...]`` for SLC-resident outer key passes.

    Sliding-window layers stay single-pass. Global layers (``window == 0``) with
    ``keys > outer_pass_keys()`` partition the key axis into ``PASS_KEYS = 8192``-key passes
    (256 tiles) so K/V blocks stay hot in SLC/L2 across every query tile.
    """
    n_keys = max(1, int(keys))
    total_tiles = max(1, (n_keys + TILE_KEYS - 1) // TILE_KEYS)
    cap_keys = outer_pass_keys()
    if int(window) > 0 or cap_keys <= 0 or n_keys <= cap_keys:
        return [(0, total_tiles)]
    pass_tiles = max(1, cap_keys // TILE_KEYS)
    return [(t0, min(total_tiles, t0 + pass_tiles)) for t0 in range(0, total_tiles, pass_tiles)]


def _flash_attention_passes(
    query,
    key,
    value,
    profiles,
    sink,
    window,
    passes,
    *,
    launch_form: str,
    tg_m: int,
    tgbar: bool,
    gate=None,
    tg_kv: bool = False,
):
    """Run ``PASS_KEYS = 8192`` carry-state outer key passes on global layers (NAX or SIMD)."""
    _, heads, rows, _ = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    group = heads // kv_heads
    tg_rows = (tg_m // group) * 16
    gated = gate is not None
    use_tg_pass = tg_kv and launch_form == "simd" and _kernel_pass is _DEFAULT_KERNEL_PASS
    kern = _kernel_simd_tg_pass(gated) if use_tg_pass else _kernel_pass(launch_form, gated)
    grid = (-(-rows // tg_rows) * tg_m * 32, kv_heads, 1)
    threadgroup = (tg_m * 32, 1, 1)
    # >= 8 elements: MLX's metal_kernel binds smaller inputs to the `constant` address space,
    # and the pass kernels read in_acc through a `const device float*` (fails to compile).
    dummy_acc = mx.zeros((64,), mx.float32)
    dummy_stat = mx.zeros((64,), mx.float32)
    acc, rmax, rsum = dummy_acc, dummy_stat, dummy_stat
    out = None
    last_idx = len(passes) - 1
    for idx, (t_lo, t_hi) in enumerate(passes):
        pass_mode = 0 if idx == 0 else (2 if idx == last_idx else 1)
        is_final = pass_mode == 2
        out_shapes = [
            (1, rows, heads, HEAD_DIM) if is_final else (1,),
            (1,) if is_final else (1, rows, heads, HEAD_DIM),
            (1,) if is_final else (1, rows, heads),
            (1,) if is_final else (1, rows, heads),
        ]
        tpl = [
            ("T", query.dtype), ("G", group), ("TG_M", tg_m), ("HQ", heads),
            ("WINDOW", int(window)), ("EXTENT", int(profiles.shape[3])),
            ("SCALE", SCALE_BITS), ("PASS_MODE", pass_mode),
        ]
        if not use_tg_pass:
            tpl.append(("TGBAR", bool(tgbar)))
        res = kern(
            inputs=[
                query, key, value, profiles, sink,
                mx.array([rows, keys, int(t_lo), int(t_hi)], mx.int32),
                acc, rmax, rsum,
                *([gate] if gated else []),
            ],
            template=tpl,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=out_shapes,
            output_dtypes=[query.dtype, mx.float32, mx.float32, mx.float32],
        )
        if is_final:
            out = res[0]
        else:
            acc, rmax, rsum = res[1], res[2], res[3]
    if gated:
        return out.reshape(1, rows, heads * HEAD_DIM)
    return out.transpose(0, 2, 1, 3)


def flash_attention(query, key, value, profiles, sink, window, *, tg_m=None, tgbar=None, gate=None, key_splits=None):
    """The prompt call's attention, ``(1, heads, rows, 128)`` (a view of a ``(1, rows, heads,
    128)`` array), in one launch (or SLC-resident 8192-key outer passes on global layers with
    ``keys > PASS_KEYS``, or bounded key slices on slow-prefill GPUs for watchdog safety).
    With ``gate`` (the gate projection's ``(1, rows, heads * 128)`` logits) it returns the
    gated result ``(1, rows, heads * 128)`` the output projection reads. Call only where
    :func:`decline` returned None."""
    d = settings()
    tg_m_arg = tg_m
    tgbar = d[1] if tgbar is None else tgbar
    if gate is not None:
        gate = mx.contiguous(gate)
    _, heads, rows, _ = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    group = heads // kv_heads
    launch_form = form()
    tg_kv = _use_tg_kv(launch_form, group, tgbar, gate, tg_m_arg)
    if tg_kv:
        tg_m = 6
    elif tg_m is None:
        tg_m = default_tg_m(rows, group, launch_form=launch_form, window=int(window), keys=int(keys))
    if tg_m % group:
        raise ValueError("a threadgroup holds whole sets of the heads a key/value head serves")
    tg_rows = (tg_m // group) * 16
    if key_splits is None:
        splits = key_split_plan(rows, keys, window, launch_form=launch_form)
    else:
        splits = _enforce_explicit_key_splits(
            rows, keys, window, key_splits, launch_form=launch_form
        )
    if len(splits) > 1 and launch_form != "tensor":
        return _flash_attention_split(
            query,
            key,
            value,
            profiles,
            sink,
            window,
            splits,
            tg_m=tg_m,
            tgbar=tgbar,
            gate=gate,
            tg_kv=tg_kv,
        )
    if key_splits is None and int(window) == 0:
        passes = outer_pass_plan(keys, window)
        if len(passes) > 1:
            return _flash_attention_passes(
                query,
                key,
                value,
                profiles,
                sink,
                window,
                passes,
                launch_form=launch_form or "tensor",
                tg_m=tg_m,
                tgbar=tgbar,
                gate=gate,
                tg_kv=tg_kv,
            )
    if tg_kv and _kernel_simd is _DEFAULT_KERNEL_SIMD:
        (out,) = _kernel_simd_tg(gate is not None)(
            inputs=[query, key, value, profiles, sink, mx.array([rows, keys], mx.int32)]
            + ([gate] if gate is not None else []),
            template=[
                ("T", query.dtype),
                ("G", group),
                ("TG_M", tg_m),
                ("HQ", heads),
                ("WINDOW", int(window)),
                ("EXTENT", int(profiles.shape[3])),
                ("SCALE", SCALE_BITS),
            ],
            grid=(-(-rows // tg_rows) * tg_m * 32, kv_heads, 1),
            threadgroup=(tg_m * 32, 1, 1),
            output_shapes=[(1, rows, heads, HEAD_DIM)],
            output_dtypes=[query.dtype],
        )
        if gate is not None:
            return out.reshape(1, rows, heads * HEAD_DIM)
        return out.transpose(0, 2, 1, 3)
    build = _kernel if launch_form == "tensor" else _kernel_simd
    (out,) = build(gate is not None)(
        inputs=[query, key, value, profiles, sink, mx.array([rows, keys], mx.int32)] + ([gate] if gate is not None else []),
        template=[("T", query.dtype), ("G", group), ("TG_M", tg_m), ("HQ", heads), ("WINDOW", int(window)),
                  ("EXTENT", int(profiles.shape[3])), ("SCALE", SCALE_BITS), ("TGBAR", bool(tgbar))],
        grid=(-(-rows // tg_rows) * tg_m * 32, kv_heads, 1),
        threadgroup=(tg_m * 32, 1, 1),
        output_shapes=[(1, rows, heads, HEAD_DIM)],
        output_dtypes=[query.dtype],
    )
    if gate is not None:
        return out.reshape(1, rows, heads * HEAD_DIM)
    return out.transpose(0, 2, 1, 3)


# ----------------------------------------------------------------------------------------
# The caches a prompt chunk writes.
#
# A global visit's bank grows by the chunk's rows every chunk: the library's cache copies the
# whole bank into a larger one each time (a 512-row chunk at history H copies 2 x H rows a visit;
# over a 1M-token read that is tens of terabytes moved). The prompt's length is known before the
# read (``MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS``, set by the prompt read), so the bank is sized for
# it once, the history it already holds copied once, and every chunk then writes its rows in
# place. The same rows at the same positions: what the attention reads is unchanged.
#
# A window visit's cache keeps the last 1,023 rows and appends the chunk (the library's
# ``RotatingKVCache._update_concat``: a slice and a concatenation a tensor). One launch here
# moves the same values into the same new arrays.
# ----------------------------------------------------------------------------------------

#: A prompt length beyond this is not believed (a stale or wrong value sizes nothing).
MAX_PROMPT = 2 * 1024 * 1024


def _prompt_tokens():
    try:
        from mtplx.generation import current_prefill_context_tokens

        ctx_tokens = current_prefill_context_tokens(0)
        if ctx_tokens > 0:
            return int(ctx_tokens)
    except Exception:
        pass
    try:
        return int(os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "0"))
    except ValueError:
        return 0


def reserve_bank(kv, rows_k):
    """Size a global visit's cache for the whole prompt before a chunk would make it grow; returns
    whether it did. ``rows_k`` is the chunk's keys ``(1, heads, rows, dim)``."""
    keys = kv.keys
    need = kv.offset + rows_k.shape[2]
    if keys is not None and need <= keys.shape[2]:
        return False
    total = _prompt_tokens()
    if not need <= total <= MAX_PROMPT:
        return False
    step = getattr(kv, "step", 256)
    cap = -(-total // step) * step
    shape = (1, rows_k.shape[1], cap, rows_k.shape[3])
    new_k, new_v = mx.zeros(shape, rows_k.dtype), mx.zeros(shape, rows_k.dtype)
    if keys is not None and kv.offset:
        new_k[..., : kv.offset, :] = keys[..., : kv.offset, :]
        new_v[..., : kv.offset, :] = kv.values[..., : kv.offset, :]
    kv.keys, kv.values = new_k, new_v
    return True


_WINDOW_SOURCE = _METAL["_WINDOW_SOURCE"]


@lru_cache(maxsize=1)
def _window_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_window_rows",
        input_names=["kold", "vold", "knew", "vnew", "params"],
        output_names=["ko", "vo"],
        source=_WINDOW_SOURCE,
        ensure_row_contiguous=False,
    )


def window_update(kv, keys, values):
    """``kv.update_and_fetch(keys, values)`` for a multi-row chunk on a window cache, with the new
    window built by one launch; the library's own update where its window is not in time order
    (a ring rotated by decode) or it keeps leading rows."""
    old = kv.keys
    library = (None if old is None else "rows" if keys.shape[2] < 2 else "keep" if getattr(kv, "keep", 0) != 0
               else "rotated" if kv._idx != old.shape[2] else "layout" if kv.values.shape != old.shape
               else "dtype" if old.dtype != keys.dtype else "")
    if library != "":
        if library is not None:  # a window with history written by the library's update: counted, same values
            from .. import attention as A

            A._note_route("prompt_stage.window.write.library." + library)
        return kv.update_and_fetch(keys, values)
    start = max(0, kv._idx - kv.max_size + 1)
    rows = keys.shape[2]
    n_out = old.shape[2] - start + rows
    heads, dim = keys.shape[1], keys.shape[3]
    new_k, new_v = _window_kernel()(
        inputs=[old, kv.values, keys, values, mx.array([start, old.shape[2], rows], mx.int32)],
        template=[("D", dim)],
        grid=(dim, n_out, heads),
        threadgroup=(dim, 1, 1),
        output_shapes=[(1, heads, n_out, dim), (1, heads, n_out, dim)],
        output_dtypes=[keys.dtype, keys.dtype],
    )
    kv.keys, kv.values = new_k, new_v
    kv.offset += rows
    kv._idx = n_out
    return new_k, new_v


# ----------------------------------------------------------------------------------------
# Which prompts the stage reads. It wins where the attention's share of a chunk grows with the
# keys, and is level or behind on short prompts, where a chunk's attention is a small part of it
# and the default route's launches are as fast. So a prompt shorter than SHORT_PROMPT reads on the
# default route, every chunk of it: the length is the whole prompt's (set by the prompt read
# before its first chunk, restored prefix included), never less than the keys this chunk sees,
# so one prompt reads on one route. And a chunk takes the stage only if the Mac's working set has
# room for what the stage holds beyond the default route: its chunk peak is higher by up to
# EXTRA_PEAK_BYTES, and a global visit's first chunk sizes the visit's bank for the whole prompt
# at once (the default route grows it chunk by chunk). Without the room the chunk reads on the
# default route, counted, as it does today.
# ----------------------------------------------------------------------------------------

#: The prompt length from which the stage reads a prompt faster than the default route: for reads of
#: 2,048 rows or more a forward (``SHORT_PROMPT_WIDE``; there the default route computes every masked key
#: of a window visit and writes rows x keys bias planes, so the stage pays from shorter prompts) and for
#: narrower reads (``SHORT_PROMPT``: a Mac without the headroom for the wide width, or a narrowed request).
#: Wide: 4,096. Bare Speed, 4,097 tokens at 2,048 rows, in process through the product's prefill, the stage
#: read in 1.91 s against stock's 2.57 (and 2.79 against 3.52 in an earlier run, both after the same warm-up,
#: the stage read second; lanes/p2/posacc-bare-2.json, posacc-bare-1.json), every prompt position inside stock's
#: own re-cut spread against the exact reference. Narrow: 8,192, except for the 512-row tensor read below.
SHORT_PROMPT = 256
SHORT_PROMPT_512 = 256
SHORT_PROMPT_WIDE = 256
SHORT_PROMPT_SIMD = 512
SHORT_PROMPT_WIDE_SIMD = 512
WIDE_READ_ROWS = 2048


def _read_width():
    from mtplx.generation import _prefill_chunk_size

    return _prefill_chunk_size()

#: The most a prompt chunk on the stage holds at its peak beyond the default route's chunk:
#: lanes/p2/decide-1.json, peak growth over the active memory, stage against stock, 0.22 GB at 4K,
#: 0.41 GB at 16K, 0.12 GB at 64K on Optimized Quality.
EXTRA_PEAK_BYTES = 512 * 1024**2


def short_prompt(keys, width=None):
    """Whether the prompt a call belongs to is shorter than the crossover for its read's width (the
    request's rows a forward unless given): its length as the prompt read set it, never less than the
    ``keys`` the call sees."""
    override = _positive_env_int("MTPLX_INKLING_FLASH_MIN_PROMPT")
    total = _prompt_tokens()
    if override is not None:
        return max(total if total <= MAX_PROMPT else 0, keys) < override
    width = _read_width() if width is None else width
    wide = width >= WIDE_READ_ROWS
    launch = form()
    if launch == "simd":
        limit = SHORT_PROMPT_WIDE_SIMD if wide else SHORT_PROMPT_SIMD
    elif launch == "tensor" and width == 512:
        limit = SHORT_PROMPT_512
    else:
        limit = SHORT_PROMPT_WIDE if wide else SHORT_PROMPT
    return max(total if total <= MAX_PROMPT else 0, keys) < limit


def _bank_bytes(kv, rows, cfg, dtype):
    """What :func:`reserve_bank` allocates for this chunk of a global visit (0 where it does not)."""
    keys = kv.keys
    need = kv.offset + rows
    if keys is not None and need <= keys.shape[2]:
        return 0
    total = _prompt_tokens()
    if not need <= total <= MAX_PROMPT:
        return 0
    step = getattr(kv, "step", 256)
    return 2 * (-(-total // step) * step) * cfg["num_key_value_heads"] * cfg["head_dim"] * dtype.size


def _select(layer, kv, rows, dtype, *, heads=None):
    """``None`` where the stage reads this chunk, else why the default route does."""
    from ..head import fits_route

    keys = kv.offset + rows
    if short_prompt(keys):
        return "short_prompt"
    extra = EXTRA_PEAK_BYTES + (0 if layer.sliding else _bank_bytes(kv, rows, layer.cfg, dtype))
    if not layer.sliding:
        split_reason, splits, _detail = _resolve_split_budget(rows, keys, 0)
        if split_reason is not None:
            return split_reason
        if splits is not None and len(splits) > 1:
            q_heads = int(layer.cfg.get("num_attention_heads", 24)) if heads is None else int(heads)
            extra += split_partial_scratch_bytes(rows, heads=q_heads)
    if not fits_route(extra):
        return "memory"
    return None


def select_call(keys, *, rows=None, window=0, heads=24):
    """The same choice for one attention call of a prompt (``attention.attend``'s one-launch route,
    which serves prompt calls the stage did not take): it holds no bank of its own."""
    from ..head import fits_route

    if short_prompt(keys):
        return "short_prompt"
    extra = EXTRA_PEAK_BYTES
    if rows is not None:
        split_reason, splits, _detail = _resolve_split_budget(int(rows), int(keys), int(window))
        if split_reason is not None:
            return split_reason
        if splits is not None and len(splits) > 1:
            extra += split_partial_scratch_bytes(rows, heads=heads)
    if not fits_route(extra):
        return "memory"
    return None


def stage(layer, query, k_rows, v_rows, profiles, sink, kv, *, gate=None):
    """A prompt chunk's cache write and attention (more than 32 rows, not a verify panel) on our
    launches: the window visit's new window in one launch (:func:`window_update`) or the global
    visit's bank sized once for the prompt (:func:`reserve_bank`), then the attention in one launch
    (:func:`flash_attention`, with optional inline output ``gate``). Everything around it is the
    layer's own: the projections, the clips, value norm and position scale, the profile product.
    Returns the attention ``(1, heads, rows, 128)`` (or gated ``(1, rows, heads * 128)`` when
    ``gate`` is passed), or ``None`` (counted) without touching the cache where the switch is off
    or the stage declines."""
    from .. import attention as A

    if not A.flash_switch_on():
        return None
    visit = "window" if layer.sliding else "full"
    dtype = query.dtype
    reason = None
    if os.environ.get("MTPLX_INKLING_ATTENTION", "stock") != "stock":
        reason = "attention_mode"
    elif os.environ.get("MTPLX_INKLING_PROMPT_ATTENTION", "fused") == "stock":
        reason = "forced_stock"
    elif form() is None:
        reason = "plain_form_off" if not tensor_units() and _plain_form_off() else "no_tensor_units"
    elif dtype not in (mx.bfloat16, mx.float16):
        reason = "dtype"
    elif query.ndim != 4 or query.shape[0] != 1 or query.shape[3] != HEAD_DIM or k_rows.shape[3] != HEAD_DIM:
        reason = "geometry"
    if reason is None:
        reason = _select(layer, kv, query.shape[2], dtype, heads=query.shape[1])
    if reason is None:
        reason = A._flash_first_use(dtype, layer.sliding)
    A._note_route(f"prompt_stage.{visit}." + (selected() if reason is None else "stock." + reason))
    if reason is not None:
        return None
    if layer.sliding:
        from ..model import temporal_order_kv

        keys, values = window_update(kv, k_rows, v_rows)
        keys, values = temporal_order_kv(kv, keys, values)
    else:
        reserve_bank(kv, k_rows)
        keys, values = kv.update_and_fetch(k_rows, v_rows)
    window = layer.cfg["sliding_window_size"] if layer.sliding else 0
    return flash_attention(query, keys, values, profiles, sink, window, gate=gate)


def _exact_pieces(x, n):
    """``x`` (float32) as ``n`` bf16-exact float32 pieces whose sum is ``x`` to about 2^-8n."""
    out, r = [], x
    for i in range(n):
        piece = r.astype(mx.bfloat16).astype(mx.float32)
        out.append(piece)
        if i + 1 < n:
            r = r - piece
    return out


def _exact_product(a, b, na, nb):
    """``a @ b`` in float32 with every product exact. The GPU's float32 product rounds its operands
    to about ten mantissa bits (lanes/p2/mmcheck-1: 7.7e-4 relative error against float64), but
    multiplies bf16-exact operands exactly into float32 sums (6.6e-8)."""
    acc = None
    for x in _exact_pieces(a, na):
        for y in _exact_pieces(b, nb):
            t = x @ y
            acc = t if acc is None else acc + t
    return acc


def reference(query, key, value, profiles, sink, window):
    """The definition in float32 with MLX's own ops and exact products (for tests and checks;
    small calls only): 1e-6 relative of the float64 definition (lanes/p2/acc-1)."""
    batch, heads, rows, width = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    group = heads // kv_heads
    extent = profiles.shape[3]
    n_in = 1 if query.dtype == mx.bfloat16 else 2
    q = query.astype(mx.float32)
    k = mx.repeat(key.astype(mx.float32), group, axis=1)
    v = mx.repeat(value.astype(mx.float32), group, axis=1)
    scores = _exact_product(q, k.transpose(0, 1, 3, 2), n_in, n_in) * (width ** -0.5)
    p = (keys - rows) + mx.arange(rows)[:, None]
    d = p - mx.arange(keys)[None, :]
    prof = profiles.astype(mx.float32).transpose(0, 2, 1, 3)          # (1, heads, rows, extent)
    bias = mx.take_along_axis(prof, mx.broadcast_to(mx.clip(d, 0, extent - 1)[None, None],
                                                    (batch, heads, rows, keys)), axis=-1)
    bias = mx.where(d >= extent, 0.0, bias)
    seen = (d >= 0) if not window else ((d >= 0) & (d < window))
    logits = mx.where(seen, scores + bias, -mx.inf)
    s = sink.astype(mx.float32).transpose(0, 2, 1)[..., None]           # (1, heads, rows, 1)
    top = mx.maximum(mx.max(logits, axis=-1, keepdims=True), s)
    w = mx.exp(logits - top)
    denom = w.sum(axis=-1, keepdims=True) + mx.exp(s - top)
    return _exact_product(w, v, 3, n_in) / denom


# ----------------------------------------------------------------------------------------
# Metal 4.0 MPP direct-tensor flash attention with on-the-fly relative bias (M5 NAX).
#
# Replaces manual BaseNAXFrag element gathers, threadgroup_barrier synchronization, and
# the materialized [1, L, HQ, 1024] relative-bias profile tensor (~9.6 GB DRAM/chunk) with:
#   * mpp::tensor_ops::matmul2d(16, 32, 128) for QK and matmul2d(16, 128, 32) for PV
#     reading device K/V directly via metal::tensor<device T, dextents<int, 2>, tensor_inline>
#     slices (ZERO threadgroup K/V staging, ZERO threadgroup_barrier);
#   * Phase 1 (WINDOW == 0, k0 <= d0 - R - BK + 1): dedicated far plain loop with zero mask,
#     zero rel_h registers, zero rel_basis_t reads, and zero branches (~99.3% of 150K context);
#   * Phase 2 (k0 <= d_last): loads rel_h[ra] and rel_h[rb] once into 16-bit vec4 registers
#     and computes dot(rel_h, rel_basis_t[dist]) on-the-fly from the 32 KB L1-resident table;
#   * Optional fused sigmoid(gate) store directly on cooperative tensors (GATED == 1).
# ----------------------------------------------------------------------------------------

_HEADER_MPP = _METAL["_HEADER_MPP"]

_SOURCE_MPP = _METAL["_SOURCE_MPP"]

_SOURCE_MPP_PASS = _METAL["_SOURCE_MPP_PASS"]


def mpp_enabled() -> bool:
    """Whether Metal 4.0 ``matmul2d`` on-the-fly relative-bias flash attention is enabled.

    Default ON on NAX GPUs; set ``MTPLX_INKLING_PROMPT_FLASH_MPP=0`` to roll back to the
    materialized-profile ``BaseNAXFrag`` flash kernel for A/B bisecting.
    """
    return os.environ.get(MPP_ENV, "1").strip().lower() not in ("0", "off", "false", "no", "")


def _mpp_proof_failed() -> bool:
    with _mpp_lock:
        return any(reason is not None for reason in _mpp_checks.values())


def mpp_available() -> bool:
    """True when the Metal 4.0 ``matmul2d`` on-the-fly relative flash kernel can serve here."""
    if not mpp_enabled():
        return False
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    if not tensor_units():
        return False
    return not _mpp_proof_failed()


def mpp_outer_pass_keys() -> int:
    """Outer pass size in keys for ``flash_attention_mpp``.

    Defaults to ``0`` (single-pass: direct device ``matmul2d`` slices with zero threadgroup
    barriers avoid carry-state traffic). Explicitly setting ``MTPLX_INKLING_FLASH_PASS_KEYS``
    still overrides for A/B benchmarking.
    """
    raw = os.environ.get(PASS_KEYS_ENV, "").strip().lower()
    if not raw or raw in ("0", "off", "false", "no"):
        return 0
    try:
        val = int(raw)
        return max(TILE_KEYS, (val // TILE_KEYS) * TILE_KEYS) if val > 0 else 0
    except ValueError:
        return 0


def outer_pass_plan_mpp(keys: int, window: int) -> list[tuple[int, int]]:
    """Contiguous 32-key tile ranges for ``flash_attention_mpp`` (single-pass by default)."""
    n_keys = max(1, int(keys))
    total_tiles = max(1, (n_keys + TILE_KEYS - 1) // TILE_KEYS)
    cap_keys = mpp_outer_pass_keys()
    if int(window) > 0 or cap_keys <= 0 or n_keys <= cap_keys:
        return [(0, total_tiles)]
    pass_tiles = max(1, cap_keys // TILE_KEYS)
    return [(t0, min(total_tiles, t0 + pass_tiles)) for t0 in range(0, total_tiles, pass_tiles)]


def _decline_mpp_geometry(query, key, value, rel_h, rel_basis_t, sink, window, *, gate=None, require_rows_le_keys=True) -> str | None:
    if query.dtype not in (mx.bfloat16, mx.float16) or any(
        x.dtype != query.dtype for x in (key, value, rel_h, rel_basis_t, sink)
    ):
        return "dtype"
    if gate is not None and gate.dtype != query.dtype:
        return "dtype"
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or rel_h.ndim != 4
        or rel_basis_t.ndim != 2
        or sink.ndim != 3
    ):
        return "geometry"
    batch, heads, rows, width = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    extent, d_rel = rel_basis_t.shape
    if (
        batch != 1
        or width != HEAD_DIM
        or key.shape[0] != 1
        or key.shape[3] != HEAD_DIM
        or tuple(value.shape) != tuple(key.shape)
        or kv_heads <= 0
        or heads <= 0
        or heads % kv_heads != 0
        or rows <= 0
        or (require_rows_le_keys and rows > keys)
        or window < 0
        or extent < 1
        or d_rel <= 0
        or d_rel % 4 != 0
        or d_rel > 32
        or tuple(rel_h.shape) != (1, rows, heads, d_rel)
        or tuple(sink.shape) != (1, rows, heads)
    ):
        return "geometry"
    if gate is not None and (gate.ndim != 3 or tuple(gate.shape) != (1, rows, heads * HEAD_DIM)):
        return "geometry"
    if keys * HEAD_DIM >= (1 << 31) or rows * heads * HEAD_DIM >= (1 << 31):
        return "int32_extent"
    return None


def decline_mpp(query, key, value, rel_h, rel_basis_t, sink, window, *, gate=None) -> str | None:
    """None when ``flash_attention_mpp`` can serve this call, else a short decline reason."""
    if not mpp_enabled():
        return "disabled"
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "device"
    if not tensor_units():
        return "no_tensor_units"
    return _decline_mpp_geometry(
        query, key, value, rel_h, rel_basis_t, sink, window, gate=gate, require_rows_le_keys=True
    )


def decline_mpp_stage(query, k_rows, v_rows, rel_h, rel_basis_t, sink, window, *, gate=None) -> str | None:
    """Pre-cache-update eligibility check for ``stage_mpp`` (accepts chunk ``k_rows, v_rows``)."""
    if not mpp_enabled():
        return "disabled"
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "device"
    if not tensor_units():
        return "no_tensor_units"
    if tuple(k_rows.shape) != tuple(v_rows.shape) or k_rows.shape[2] != query.shape[2]:
        return "geometry"
    return _decline_mpp_geometry(
        query, k_rows, v_rows, rel_h, rel_basis_t, sink, window, gate=gate, require_rows_le_keys=False
    )


@lru_cache(maxsize=None)
def _kernel_mpp(gated: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_mpp" + ("_gated" if gated else ""),
        input_names=["q", "k", "v", "rel_h", "rel_basis_t", "sink", "sizes"] + (["gate"] if gated else []),
        output_names=["out"],
        header=f"#define INK_MPP_GATED {int(gated)}\n" + _HEADER_MPP,
        source=_SOURCE_MPP,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _kernel_mpp_pass(gated: bool = False):
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_flash_mpp_pass" + ("_gated" if gated else ""),
        input_names=[
            "q", "k", "v", "rel_h", "rel_basis_t", "sink", "sizes", "in_acc", "in_max", "in_sum"
        ] + (["gate"] if gated else []),
        output_names=["out", "out_acc", "out_max", "out_sum"],
        header=f"#define INK_MPP_GATED {int(gated)}\n" + _HEADER_MPP,
        source=_SOURCE_MPP_PASS,
        ensure_row_contiguous=False,
    )


def flash_attention_mpp(query, key, value, rel_h, rel_basis_t, sink, window, *, gate=None):
    """Metal 4.0 ``matmul2d`` flash attention with on-the-fly relative bias (zero ``profiles`` buffer).

    Inputs: ``query (1, HQ, L, 128)``, ``key/value (1, HKV, S, 128)``, ``rel_h (1, L, HQ, DREL)``,
    ``rel_basis_t (R, DREL)``, ``sink (1, L, HQ)``, optional ``gate (1, L, HQ * 128)``.
    Returns ``(1, L, HQ * 128)`` when ``gate`` is provided, else ``(1, HQ, L, 128)``.
    """
    _, heads, rows, _ = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    extent, d_rel = rel_basis_t.shape
    group = heads // kv_heads
    rel_h = mx.contiguous(rel_h)
    rel_basis_t = mx.contiguous(rel_basis_t)
    gated = gate is not None
    if gated:
        gate = mx.contiguous(gate)

    n_qtiles = -(-rows // BM_MPP)
    grid = (n_qtiles * MPP_THREADS, heads, 1)
    threadgroup = (MPP_THREADS, 1, 1)

    passes = outer_pass_plan_mpp(keys, window)
    if len(passes) > 1:
        kern = _kernel_mpp_pass(gated)
        dummy_acc = mx.zeros((64,), mx.float32)
        dummy_stat = mx.zeros((64,), mx.float32)
        acc, rmax, rsum = dummy_acc, dummy_stat, dummy_stat
        out = None
        last_idx = len(passes) - 1
        for idx, (t_lo, t_hi) in enumerate(passes):
            pass_mode = 0 if idx == 0 else (2 if idx == last_idx else 1)
            is_final = pass_mode == 2
            out_shapes = [
                (1, rows, heads, HEAD_DIM) if is_final else (1,),
                (1,) if is_final else (1, rows, heads, HEAD_DIM),
                (1,) if is_final else (1, rows, heads),
                (1,) if is_final else (1, rows, heads),
            ]
            res = kern(
                inputs=[
                    query, key, value, rel_h, rel_basis_t, sink,
                    mx.array([rows, keys, int(t_lo), int(t_hi)], mx.int32),
                    acc, rmax, rsum,
                    *([gate] if gated else []),
                ],
                template=[
                    ("T", query.dtype),
                    ("G", group),
                    ("HQ", heads),
                    ("WINDOW", int(window)),
                    ("R", int(extent)),
                    ("DREL", int(d_rel)),
                    ("SCALE", SCALE_BITS),
                    ("PASS_MODE", pass_mode),
                ],
                grid=grid,
                threadgroup=threadgroup,
                output_shapes=out_shapes,
                output_dtypes=[query.dtype, mx.float32, mx.float32, mx.float32],
            )
            if is_final:
                out = res[0]
            else:
                acc, rmax, rsum = res[1], res[2], res[3]
    else:
        (out,) = _kernel_mpp(gated)(
            inputs=[
                query, key, value, rel_h, rel_basis_t, sink,
                mx.array([rows, keys], mx.int32),
                *([gate] if gated else []),
            ],
            template=[
                ("T", query.dtype),
                ("G", group),
                ("HQ", heads),
                ("WINDOW", int(window)),
                ("R", int(extent)),
                ("DREL", int(d_rel)),
                ("SCALE", SCALE_BITS),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(1, rows, heads, HEAD_DIM)],
            output_dtypes=[query.dtype],
        )
    if gated:
        return out.reshape(1, rows, heads * HEAD_DIM)
    return out.transpose(0, 2, 1, 3)


def reference_mpp(query, key, value, rel_h, rel_basis_t, sink, window):
    """Exact float32 reference for ``flash_attention_mpp`` (evaluates ``rel_h @ rel_basis_t.T`` in float32)."""
    batch, heads, rows, width = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    group = heads // kv_heads
    extent = rel_basis_t.shape[0]
    n_in = 1 if query.dtype == mx.bfloat16 else 2
    q = query.astype(mx.float32)
    k = mx.repeat(key.astype(mx.float32), group, axis=1)
    v = mx.repeat(value.astype(mx.float32), group, axis=1)
    scores = _exact_product(q, k.transpose(0, 1, 3, 2), n_in, n_in) * (width ** -0.5)
    p = (keys - rows) + mx.arange(rows)[:, None]
    d = p - mx.arange(keys)[None, :]
    prof = (rel_h.astype(mx.float32) @ rel_basis_t.astype(mx.float32).T).transpose(0, 2, 1, 3)
    bias = mx.take_along_axis(
        prof,
        mx.broadcast_to(mx.clip(d, 0, extent - 1)[None, None], (batch, heads, rows, keys)),
        axis=-1,
    )
    bias = mx.where(d >= extent, 0.0, bias)
    seen = (d >= 0) if not window else ((d >= 0) & (d < window))
    logits = mx.where(seen, scores + bias, -mx.inf)
    s = sink.astype(mx.float32).transpose(0, 2, 1)[..., None]
    top = mx.maximum(mx.max(logits, axis=-1, keepdims=True), s)
    w = mx.exp(logits - top)
    denom = w.sum(axis=-1, keepdims=True) + mx.exp(s - top)
    return _exact_product(w, v, 3, n_in) / denom


def _mpp_first_use(dtype, window: bool) -> str | None:
    """One-time synthetic proof for ``flash_attention_mpp`` per ``(dtype, window)``."""
    spec = (str(dtype), bool(window))
    with _mpp_lock:
        if spec in _mpp_checks:
            return _mpp_checks[spec]
    rows, keys = 200, 2248
    ks = mx.random.split(mx.random.key(20261127), 6)

    def clipped(shape, limit, key):
        v = mx.random.normal(shape, key=key) * 2.2
        return (v * mx.minimum(1.0, limit / (mx.linalg.norm(v, axis=-1, keepdims=True) + 1e-6))).astype(dtype)

    q = clipped((1, rows, 24, 128), 22.6, ks[0]).transpose(0, 2, 1, 3)
    k = clipped((1, 8, keys, 128), 22.6, ks[1])
    v = mx.fast.rms_norm(mx.random.normal((1, 8, keys, 128), key=ks[2]), None, 1e-6).astype(dtype)
    rel_h = clipped((1, rows, 24, 16), 8.0, ks[3])
    rel_basis_t = mx.contiguous((mx.random.normal((1024, 16), key=ks[4]) * 0.3).astype(dtype))
    sink = (mx.random.normal((1, rows, 24), key=ks[5]) * 3.0).astype(dtype)
    w = 1024 if window else 0
    bound = 3.5e-3 if dtype == mx.bfloat16 else 5e-4
    try:
        got = flash_attention_mpp(q, k, v, rel_h, rel_basis_t, sink, w).astype(mx.float32)
        ref = reference_mpp(q, k, v, rel_h, rel_basis_t, sink, w)
        diff = got - ref
        rms = mx.sqrt(mx.mean(diff * diff)) / mx.sqrt(mx.mean(ref * ref))
        ok = mx.all(mx.isfinite(got)) & (rms <= bound)
        mx.eval(ok, rms)
        reason = None if bool(ok.item()) else "first_use_numbers"
    except (RuntimeError, ValueError, TypeError):
        reason = "first_use_error"
    with _mpp_lock:
        _mpp_checks[spec] = reason
    return reason


def stage_mpp(layer, query, k_rows, v_rows, rel_h, rel_basis_t, sink, kv, *, gate=None):
    """Prompt chunk cache write + Metal 4.0 ``matmul2d`` on-the-fly relative flash attention + optional gate.

    Skips materializing ``[1, L, HQ, 1024]`` ``profiles`` completely. If the MPP kernel's one-time
    first-use check fails, falls back cleanly to legacy :func:`stage` without touching ``kv`` twice.
    """
    from .. import attention as A

    if not A.flash_switch_on():
        return None
    visit = "window" if layer.sliding else "full"
    dtype = query.dtype
    reason = None
    if os.environ.get("MTPLX_INKLING_ATTENTION", "stock") != "stock":
        reason = "attention_mode"
    elif os.environ.get("MTPLX_INKLING_PROMPT_ATTENTION", "fused") == "stock":
        reason = "forced_stock"
    elif not mpp_available():
        reason = "mpp_unavailable"
    elif dtype not in (mx.bfloat16, mx.float16):
        reason = "dtype"
    elif query.ndim != 4 or query.shape[0] != 1 or query.shape[3] != HEAD_DIM or k_rows.shape[3] != HEAD_DIM:
        reason = "geometry"
    if reason is None:
        reason = _select(layer, kv, query.shape[2], dtype, heads=query.shape[1])
    if reason is not None:
        A._note_route(f"prompt_stage.{visit}.stock.{reason}")
        return None
    mpp_reason = _mpp_first_use(dtype, layer.sliding)
    if mpp_reason is not None:
        profiles = rel_h @ rel_basis_t.T
        return stage(layer, query, k_rows, v_rows, profiles, sink, kv, gate=gate)
    A._note_route(f"prompt_stage.{visit}." + selected())
    if layer.sliding:
        from ..model import temporal_order_kv

        keys, values = window_update(kv, k_rows, v_rows)
        keys, values = temporal_order_kv(kv, keys, values)
    else:
        reserve_bank(kv, k_rows)
        keys, values = kv.update_and_fetch(k_rows, v_rows)
    window = layer.cfg["sliding_window_size"] if layer.sliding else 0
    return flash_attention_mpp(query, keys, values, rel_h, rel_basis_t, sink, window, gate=gate)
