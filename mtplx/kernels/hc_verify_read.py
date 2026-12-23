"""The hyper-connection read at verify widths, in three dispatches, bit for bit.

Inside a compiled verify body one GatedResidual read at 2 to 8 rows is about
eleven dependent kernels: the pending residual write (multiply, add), the
grouped RMS norm, its weight multiply, three projections (down, inject, up),
the fused silu, the fused inject gate, the fused gate-times-normed product,
the stream sum and the mean's scale. Flash-Next runs 97 of these reads per
verify forward (two per layer plus the final mixer). This module runs one read
as three kernels:

1. ``norm``: the pending write (``hyper + block_out * inject``, when the caller
   hands it over instead of writing it first) and the grouped RMS norm with
   its weight, one threadgroup per (row, stream).
2. ``down``: the down projection with the silu of ``/ hc_count`` on its rows,
   and the inject projection with ``2 * sigmoid(/ hc_count)`` on its rows.
3. ``up``: for each output column, the ``hc_count`` up rows that feed it, the
   sigmoid gate times the normed value, the stream sum and the ``1 / hc``
   scale.

EXACTNESS. Every output bit equals the compiled stock chain's, because each
kernel repeats MLX 0.32.2's own arithmetic in the same order:

* the norm reduces each stream the way MLX's single-row RMS norm does for a
  row of up to 4,096 values (and, for a wider stream, the way its looped norm
  does: ``_NORM_LOOPED_SOURCE``): virtual lanes of four consecutive values summed
  in order, a ``simd_sum`` per 32 virtual lanes, one ``simd_sum`` over the 32
  partial slots, IEEE division by the width, precise ``rsqrt``, a cast to the
  element type before the weight multiply;
* the projections ARE the library's wide gemv: the kernels call the
  ``GemvWide`` template of the installed MLX (read from its
  ``mlx/backend/metal/kernels/gemv.h`` when the kernels are built; no copy
  lives in this tree), the code MLX itself runs for 2 to 15 rows on GPU
  generation 15 and newer, with the lane count it picks (32 lanes per row when
  all rows fit one pass or the projection has at most 64 outputs, else 16).
  An install without a readable header, or with a template these kernels do
  not recognise, keeps the stock chain with a printed reason;
* the stock read evaluates its sigmoids two ways, and the kernels read each
  from a table of the stock values at every 16-bit input, made at install:
  the silu and the inject gate fuse into a JIT kernel (fast ``exp``), while
  the mix gate's sigmoid stays a standalone primitive (its reshape blocks
  fusion; precise ``exp``). The two differ at one bfloat16 input, -6.84375;
  the kernels never evaluate ``exp`` themselves;
* the stream sum starts each stream from +0 and adds the streams in order,
  as MLX's small column reduce does (visible only as the sign of a zero).

The read therefore engages only where that is its parent: inside a compiled
step body (the fused elementwise lowering), at 2 to 8 rows, in bfloat16 or
float16, with unquantized mixers, on a single-die GPU of generation 15 or
newer or an M5 Ultra (where MLX serves these projections with its wide gemv).
A single-die M1 or M2, where MLX runs a tiled GEMM, takes the products of
``hc_read_older_gpus`` instead, held to half a 16-bit step rather than to the
bit. The two-die M1 to M3 Ultras keep the stock chain until they are
measured. ``install`` proves every width it enables on this GPU against the
compiled stock chain with the model's own weights before the first verify
trace; a difference, a build failure or a refused thread count turns the read
off for the process with a printed reason, and the stock chain serves.

Rollback: ``MTPLX_QWEN4_HC_VERIFY_READ=0`` keeps the stock chain everywhere.
"""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ENV = "MTPLX_QWEN4_HC_VERIFY_READ"
ENV_ROW_REUSE = "MTPLX_QWEN4_HC_VERIFY_ROW_REUSE"

#: Rows the read serves: verify windows up to 64 rows. For dense unquantized
#: mixers, MLX 0.32.2 runs ``GemvWide`` up to 15 rows (3 launches, Class A
#: bit-identical) and transitions to tiled GEMM at 16+ rows. For ``rows >= 16``
#: (16..64, compiled and eager verify), ``read_rows`` dispatches MLX's own
#: tiled ``mx.matmul`` paired with pure-elementwise fused gate/inject/mix
#: epilogue kernels (5-6 launches vs 11-13 stock, zero register spill, Class A
#: bit-identical across FP16 and BF16). Pre-quantized Q8 admits 1..64 in all
#: contexts. One row keeps its own lanes (the 8-bit v3 read, or the library's
#: one-vector gemv).
MIN_ROWS = 1
MAX_ROWS = 64
_GEMV_WIDE_MAX_ROWS = 15
_COMPILED_WIDE_GEMV_MAX_ROWS = 64

#: Where a read runs (``launch_cuts.CONTEXTS``).  The kernels are the same in
#: all three; what differs is the inject gate's lowering: fused in a compiled
#: step and in the eager verify forward (``_verify_inject``), the standalone
#: sigmoid (precise ``exp``) in the eager one-row decode forward.  Each
#: context is proved on its own and keeps its own list of widths.
from mtplx.kernels import hc_read_older_gpus  # noqa: E402
from mtplx.kernels.launch_cuts import (  # noqa: E402 - beside the constants they extend
    COMPILED,
    CONTEXTS,
    EAGER_PLAIN,
    EAGER_VERIFY,
    call_context,
)
_EAGER_PHASE = {EAGER_VERIFY: "decode_verify", EAGER_PLAIN: "ar_decode"}
#: Eager verify upper row bound (<= 64 rows; ``EAGER_PLAIN`` stays 1 row).
EAGER_MAX_ROWS = 64

#: Threads per threadgroup for all three kernels (issue #400: at most 256).
_THREADS = 256
_SIMDGROUPS = _THREADS // 32

#: Stream counts the kernels accept: powers of two, so the mean's 1 / hc is
#: exact in every element type, and at most 8, so MLX's small column reduce
#: gives each stream its own lane.
_HC_COUNTS = (2, 4, 8)

#: Stream widths MLX's single-row RMS norm reduces: one virtual lane for
#: every four values.  A wider row takes the library's looped norm, whose
#: 1,024 lanes each go round the row again (``_NORM_LOOPED_SOURCE``).
_SINGLE_ROW_NORM_WIDTH = 4096
#: The widest stream served: two rounds of the looped norm.
_MAX_STREAM_WIDTH = 2 * _SINGLE_ROW_NORM_WIDTH

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_STATE: dict[str, Any] = {
    "installed": False,
    "prequant_q8": False,
    "q8_rows": None,
    "q8_eager_rows": None,
    "disabled_reason": None,
    "rows": (),
    "eager_rows": {EAGER_VERIFY: (), EAGER_PLAIN: ()},
    "dtype": None,
    "geometry": None,
    "sigmoid": None,
    "fused_di_disabled": set(),
}
#: Cached pre-concatenated ``[w_down; w_inject]`` weights for dense wide reads (M >= 16).
#: Keyed by ``(id(w_down), id(w_inject))`` -> ``(w_down, w_inject, w_di)``; cleared on reset_state().
_DOWN_INJECT_CACHE_MAX = 256
_DOWN_INJECT_CACHE: "OrderedDict[tuple[int, int], tuple[mx.array, mx.array, mx.array]]" = OrderedDict()
_COUNTS: dict[str, int] = {
    "installs": 0,
    "probe_cases": 0,
    "probe_failures": 0,
    "traces": 0,
    "eager_reads": 0,
}
_ENGAGED_ROWS: set[int] = set()
_ENGAGED_EAGER: set[tuple[str, int]] = set()
#: True while a probe evaluates the stock chain: no read is served then.
_PROBING = [False]
#: Private probe/test override for wide fused ``[w_down; w_inject]`` dispatch (keeps ``read_rows`` public API stable).
_FUSED_DI_OVERRIDE: ContextVar[Optional[bool]] = ContextVar(
    "hc_verify_read_fused_di_override", default=None
)


@contextmanager
def _fused_down_inject_override(enabled: Optional[bool]):
    token = _FUSED_DI_OVERRIDE.set(enabled)
    try:
        yield
    finally:
        _FUSED_DI_OVERRIDE.reset(token)


# ---------------------------------------------------------------------------
# Kernel sources
# ---------------------------------------------------------------------------

_COMMON = r"""
// A sigmoid exactly as the stock read computes it at this site: the value at
// every 16-bit input, read from a table the stock lowering itself produced.
template <typename U>
inline U hc_sigmoid(U x, const device U* table) {
    return table[as_type<ushort>(x)];
}
"""

#: The projections run the library's own wide-gemv template (``GemvWide`` in
#: the installed ``mlx/backend/metal/kernels/gemv.h``), read from the installed
#: package when the kernels are built: it is the code the stock chain runs for
#: these projections, so the sums are the stock sums by construction. Its
#: bias/axpby branch (a function constant in the header) is off for these
#: projections and is written as ``false``.
_GEMV_HEADER = "mlx/backend/metal/kernels/gemv.h"
_GEMV_THREADS = 128  # four simdgroups: GemvWide's layout at 32 lanes per row


def _balanced_block(text: str, anchor: str) -> str:
    """The declaration that contains ``anchor``: from the ``template <`` that
    opens it to the ``};`` that closes its braces."""

    at = text.index(anchor)
    start = text.rindex("template <", 0, at)
    depth = 0
    i = text.index("{", at)
    while True:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    close = text.index(";", i)
    return text[start : close + 1]


@lru_cache(maxsize=1)
def _gemv_template() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's ``DefaultAccT`` and
    ``GemvWide`` templates, or ``(None, reason)`` when the installed package
    has no readable header or the template is not the one these kernels call."""

    from pathlib import Path

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _GEMV_HEADER).read_text()
        acc = _balanced_block(text, "struct DefaultAccT {")
        acc_complex = _balanced_block(text, "struct DefaultAccT<complex64_t> {")
        wide = _balanced_block(text, "struct GemvWide {")
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX gemv header is not readable here ({type(exc).__name__}: {exc})"
    for needle in ("static METAL_FUNC void run(", "uint simd_gid", "uint simd_lid", "gemv_wide_do_axpby"):
        if needle not in wide:
            return None, f"the installed GemvWide template has no {needle!r}"
    wide = wide.replace("gemv_wide_do_axpby", "false")
    return "\n".join((acc, acc_complex, wide)) + "\n", None


#: At one row the library serves these projections with its one-vector gemv
#: (``GEMVKernel``: 32 lanes a simdgroup, four columns a lane per step, a
#: shuffle ladder, then the simdgroups of a row added in order).  The one-row
#: kernels call that template with the lane layout the library picks
#: (``SM = 1, SN = 32, TM = 4, TN = 4``): a long input row is shared by eight
#: simdgroups (``BN = 8``: the down and inject projections at Flash-Next's
#: 10,240 inputs, seen as ``gemv_..._bm1_bn8_sm1_sn32_tm4_tn4`` on a launch
#: tape), a short one stays in one (``BN = 1``: the up projection at 320
#: inputs, ``..._bm8_bn1_...``).  How many output rows share a threadgroup
#: (``BM``) does not enter a row's sum.  A shape the rule below gets wrong
#: fails its install probe and keeps the stock chain.
_GEMV1_ARGS = "1, 32, 4, 4, false"


def _gemv1_bn(inputs: int, outputs: int) -> int:
    """Simdgroups that share one output row of the library's one-vector gemv."""

    return 8 if int(inputs) >= 8192 and int(outputs) < 4096 else 1


@lru_cache(maxsize=1)
def _gemv1_template() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's ``GEMVKernel``, or ``(None, reason)``."""

    from pathlib import Path

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _GEMV_HEADER).read_text()
        acc = _balanced_block(text, "struct DefaultAccT {")
        acc_complex = _balanced_block(text, "struct DefaultAccT<complex64_t> {")
        one = _balanced_block(text, "struct GEMVKernel {")
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX gemv header is not readable here ({type(exc).__name__}: {exc})"
    for needle in (
        "const int BM,",
        "const int TN,",
        "const bool kDoAxpby,",
        "static METAL_FUNC void run(",
        "const constant int& matrix_ld",
        "threadgroup AccT* tgp_memory",
        "uint simd_lid",
    ):
        if needle not in one:
            return None, f"the installed GEMVKernel template has no {needle!r}"
    define = "#ifndef MLX_MTL_CONST\n#define MLX_MTL_CONST static constant constexpr const\n#endif\n"
    return define + "\n".join((acc, acc_complex, one)) + "\n", None


# Launch cut ``hc_down_split`` (class A).  In the down projection (and the
# inject projection) a lane's sum is ``steps`` partial sums added in order, one
# per 8 * k_lanes vector chunks of the row, and a thread computes all of them
# (10 at Flash-Next's 10,240 inputs: 1,280 multiply-adds a thread, 10,368
# threads a launch).  The partial sums do not depend on one another.  The split
# form gives each output row a threadgroup of ``parts`` simdgroups: simdgroup p
# computes its share of every lane's partial sums, with the library's own
# statements, and stores them; after one barrier simdgroup 0 adds them in the
# library's order (the same additions, starting from the same zero), reduces
# the lanes and applies the gate.  The edits below are to which steps a thread
# walks and where a partial sum goes; no arithmetic statement is rewritten.
_SPLIT_EDITS = (
    ("struct GemvWide {", "struct GemvWideSplit {"),
    (
        "uint simd_lid [[thread_index_in_simdgroup]]) {",
        "uint simd_lid [[thread_index_in_simdgroup]],\n"
        "      threadgroup AccT* mtplx_accs,\n"
        "      const int mtplx_part,\n"
        "      const int mtplx_parts) {",
    ),
    (
        "for (int base = 0; base < n_main; base += k_lanes * unroll) {",
        "const int mtplx_steps = n_main / (k_lanes * unroll);\n"
        "      const int mtplx_first = mtplx_steps * mtplx_part / mtplx_parts;\n"
        "      const int mtplx_last = mtplx_steps * (mtplx_part + 1) / mtplx_parts;\n"
        "      for (int mtplx_step = mtplx_first; mtplx_step < mtplx_last; mtplx_step++) {\n"
        "        const int base = mtplx_step * (k_lanes * unroll);",
    ),
    ("result[v] += acc;", "mtplx_accs[(mtplx_step * 32 + (int)simd_lid) * vecs_per_tg + v] = acc;"),
    (
        "for (int idx = n_main + k_lane; idx < n_v4; idx += k_lanes) {",
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (mtplx_part != 0) {\n"
        "        return;\n"
        "      }\n"
        "      for (int mtplx_step = 0; mtplx_step < mtplx_steps; mtplx_step++) {\n"
        "        MLX_MTL_PRAGMA_UNROLL\n"
        "        for (int v = 0; v < vecs_per_tg; v++) {\n"
        "          result[v] += mtplx_accs[(mtplx_step * 32 + (int)simd_lid) * vecs_per_tg + v];\n"
        "        }\n"
        "      }\n"
        "      for (int idx = n_main + k_lane; idx < n_v4; idx += k_lanes) {",
    ),
)


@lru_cache(maxsize=1)
def _gemv_split_template() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)``: the library's templates plus the split form of the
    wide product, or ``(None, reason)`` when an edit does not apply exactly once."""

    source, reason = _gemv_template()
    if source is None:
        return None, reason
    at = source.rindex("template <", 0, source.index("struct GemvWide {"))
    split = source[at:]
    for before, after in _SPLIT_EDITS:
        if split.count(before) != 1:
            return None, f"the installed GemvWide template has {split.count(before)} of {before!r}, not one"
        split = split.replace(before, after)
    return source + split + "\n", None


# One threadgroup per output row (the down rows, then the inject rows).
_DOWN_SPLIT_SOURCE = r"""
    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint out = threadgroup_position_in_grid.y;
    const uint chunk = threadgroup_position_in_grid.z;
    const int r_begin = (int)chunk * NV;
    const int r_end = min(r_begin + NV, ROWS);
    const device T* no_bias = nullptr;
    threadgroup float accs[SPLIT_ACCS];
    if (out < DOWN_TGS) {
        constexpr uint RPS = 32u / (uint)KL_DOWN;
        constexpr uint NSG_W = (uint)KL_DOWN / 8u;
        GemvWideSplit<T, NV, KL_DOWN>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, out / NSG_W, 0), uint3(PASSES, DOWN_BLOCKS, 1),
            out % NSG_W, lane, accs, (int)part, SPLIT_PARTS);
        const int out_row = (int)(out * RPS + lane / (uint)KL_DOWN);
        if (part == 0u && ((int)lane % KL_DOWN) == 0 && out_row < LOWRANK) {
            for (int r = r_begin; r < r_end; ++r) {
                const T projected = down_raw[(size_t)r * LOWRANK + out_row];
                const T scaled = projected / T(HC);
                mix[(size_t)r * LOWRANK + out_row] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint irow = out - DOWN_TGS;
        GemvWideSplit<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, irow / 4u, 0), uint3(PASSES, INJECT_BLOCKS, 1),
            irow % 4u, lane, accs, (int)part, SPLIT_PARTS);
        if (part == 0u && lane == 0u) {
            for (int r = r_begin; r < r_end; ++r) {
                const T logit = inject_raw[(size_t)r * HC + irow];
                const T scaled = logit / T(HC);
                inject[(size_t)r * HC + irow] = T(2) * hc_sigmoid(scaled, sigmoid);
            }
        }
    }
"""

# Kernel 1: the pending write and the grouped RMS norm. One threadgroup per
# (row, stream); its 256 threads play the norm's VL virtual lanes, VS virtual
# simdgroups of 32 (virtual lane v = thread + 256 * round, so virtual
# simdgroup v / 32 = simdgroup + 8 * round and its lane is the thread's lane).
_NORM_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;
    threadgroup float partial[32];
    threadgroup float scale[1];

    T values[ROUNDS][4];
    float sums[ROUNDS];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        float total = 0.0f;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                T value = x[base + e];
#if HC_NORM_PENDING
                const T product =
                    block_out[(size_t)row * D + e] * inject[(size_t)row * HC + stream];
                value = value + product;
                written[base + e] = value;
#endif
                values[k][i] = value;
                const float f = float(value);
                total += f * f;
            }
        }
        sums[k] = total;
    }
    if (sg == 0) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < ROUNDS; ++k) {
        const float s = simd_sum(sums[k]);
        const uint vs = sg + 8u * k;
        if (lane == 0 && vs < VS) {
            partial[vs] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) {
            scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scale[0];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                const T unit = static_cast<T>(float(values[k][i]) * inv);
                normed[base + e] = unit * gamma[(size_t)stream * D + e];
            }
        }
    }
"""

# Kernel 1 for a stream wider than 4,096 values: MLX's looped RMS norm.  The
# library gives it the largest threadgroup the device allows, 1,024 threads
# here, and each thread adds its four values of the first 4,096, then its four
# of the next 4,096, and so on, into one sum before the simdgroup sums: the
# same two-level reduce as the single-row norm, over lanes that each hold
# several rounds of the row.  The 256 threads play those 1,024 lanes four at a
# time, as above.  Should a device give the library another threadgroup, the
# order differs and the install probes keep the stock chain.
_NORM_LOOPED_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;
    threadgroup float partial[32];
    threadgroup float scale[1];

    T values[ROUNDS][PASSES][4];
    float sums[ROUNDS];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        float total = 0.0f;
        for (uint p = 0; p < PASSES; ++p) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < (uint)D) {
                    T value = x[base + e];
#if HC_NORM_PENDING
                    const T product =
                        block_out[(size_t)row * D + e] * inject[(size_t)row * HC + stream];
                    value = value + product;
                    written[base + e] = value;
#endif
                    values[k][p][i] = value;
                    const float f = float(value);
                    total += f * f;
                }
            }
        }
        sums[k] = total;
    }
    if (sg == 0) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < ROUNDS; ++k) {
        const float s = simd_sum(sums[k]);
        if (lane == 0) {
            partial[sg + 8u * k] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) {
            scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scale[0];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        for (uint p = 0; p < PASSES; ++p) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < (uint)D) {
                    const T unit = static_cast<T>(float(values[k][p][i]) * inv);
                    normed[base + e] = unit * gamma[(size_t)stream * D + e];
                }
            }
        }
    }
"""

# Kernel 2: the down rows, then (in the last threadgroups) the inject rows.
# GemvWide writes each row's projection for every vector as the element type;
# the lane that stored it then reads it back and applies the row's gate.
_DOWN_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const uint pass = threadgroup_position_in_grid.z;
    const uint num_passes = threadgroups_per_grid.z;
    const int r0 = (int)pass * NV;
    const int r1 = min(ROWS, r0 + NV);
    const device T* no_bias = nullptr;
    if (block < DOWN_BLOCKS) {
        if (sg < (uint)(KL_DOWN / 8)) {
            GemvWide<T, NV, KL_DOWN>::run(
                w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
                1.0f, 0.0f, 0, 0, uint3(pass, block, 0), uint3(num_passes, DOWN_BLOCKS, 1), sg, lane);
            const int out_row = (int)block * 4 + (32 / KL_DOWN) * (int)sg + (int)lane / KL_DOWN;
            if ((int)lane % KL_DOWN == 0 && out_row < LOWRANK) {
                for (int r = r0; r < r1; ++r) {
                    const T projected = down_raw[(size_t)r * LOWRANK + out_row];
                    const T scaled = projected / T(HC);
                    mix[(size_t)r * LOWRANK + out_row] = scaled * hc_sigmoid(scaled, sigmoid);
                }
            }
        }
    } else if (INJECT) {
        // The inject projection has hc_count outputs: 32 lanes per row.
        const uint iblock = block - DOWN_BLOCKS;
        GemvWide<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(pass, iblock, 0), uint3(num_passes, INJECT_BLOCKS, 1), sg, lane);
        const int out_row = (int)iblock * 4 + (int)sg;
        if (lane == 0 && out_row < HC) {
            for (int r = r0; r < r1; ++r) {
                const T logit = inject_raw[(size_t)r * HC + out_row];
                const T scaled = logit / T(HC);
                inject[(size_t)r * HC + out_row] = T(2) * hc_sigmoid(scaled, sigmoid);
            }
        }
    }
"""

# Kernel 3: one threadgroup per output column c. Its hc_count up rows (c,
# D + c, ...) are a matrix of hc_count rows with row stride D * LOWRANK, which
# GemvWide projects for every vector; then one thread per vector applies the
# gate, the product with the normed value, the stream sum and the 1 / hc scale.
_UP_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    device T* raw = up_raw + (size_t)c * (ROWS * HC);
    if (sg < (uint)(KL_UP / 8)) {
        for (int b = 0; b < UP_BLOCKS; ++b) {
            GemvWide<T, NV, KL_UP>::run(
                w_up + (size_t)c * LOWRANK, mix, no_bias, raw, LOWRANK, HC, ROWS, D * LOWRANK, LOWRANK,
                1.0f, 0.0f, 0, 0, uint3(0, b, 0), uint3(1, UP_BLOCKS, 1), sg, lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint t = thread_position_in_threadgroup.x;
    if (t < (uint)ROWS) {
        T total = T(0);
        for (int s = 0; s < HC; ++s) {
            const T gate = hc_sigmoid(raw[(size_t)t * HC + s], sigmoid + 65536);
            const T product = gate * normed[(size_t)t * HCD + (size_t)s * D + c];
            // The small column reduce starts every stream's lane from +0 and
            // then adds the lanes in ascending stream order.
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[(size_t)t * D + c] = total * T(INV_HC);
    }
"""


# Wide (M >= 16, up to 64 rows) tiled-GEMM epilogues (Class A bit-exact against
# MLX's tiled GEMM parent across both FP16 and BF16, compiled and eager verify):
# - _DOWN_GATE_INJECT_SOURCE is pure elementwise: silu(down_raw / HC) and
#   (when HC_HAS_INJECT == 1) 2 * sigmoid(inject_raw / HC), M-unbounded with
#   zero GemvWide register pressure and zero TG SRAM.
# - _UP_MIX_FROM_RAW_SOURCE fuses standalone sigmoid(up_raw) * normed,
#   +0-seeded ascending stream reduction, and * (1 / HC).
_DOWN_GATE_INJECT_SOURCE = r"""
    #pragma clang fp contract(off)
    const uint idx = thread_position_in_grid.x;
    const uint down_total = (uint)(ROWS * LOWRANK);
    if (idx < down_total) {
        const T projected = down_raw[idx];
        const T scaled = projected / T(HC);
        mix[idx] = scaled * hc_sigmoid(scaled, sigmoid);
    }
#if HC_HAS_INJECT
    else {
        const uint iidx = idx - down_total;
        if (iidx < (uint)(ROWS * HC)) {
            const T logit = inject_raw[iidx];
            const T scaled = logit / T(HC);
            inject[iidx] = T(2) * hc_sigmoid(scaled, sigmoid);
        }
    }
#endif
"""

_DOWN_GATE_INJECT_FUSED_SOURCE = r"""
    #pragma clang fp contract(off)
    const size_t idx = (size_t)thread_position_in_grid.x;
    const size_t stride = (size_t)(LOWRANK + HC);
    const size_t down_total = (size_t)ROWS * (size_t)LOWRANK;
    if (idx < down_total) {
        const size_t r = idx / (size_t)LOWRANK;
        const size_t c = idx - r * (size_t)LOWRANK;
        const T projected = down_inject_raw[r * stride + c];
        const T scaled = projected / T(HC);
        mix[idx] = scaled * hc_sigmoid(scaled, sigmoid);
    } else {
        const size_t iidx = idx - down_total;
        if (iidx < (size_t)ROWS * (size_t)HC) {
            const size_t r = iidx / (size_t)HC;
            const size_t c = iidx - r * (size_t)HC;
            const T logit = down_inject_raw[r * stride + (size_t)LOWRANK + c];
            const T scaled = logit / T(HC);
            inject[iidx] = T(2) * hc_sigmoid(scaled, sigmoid);
        }
    }
"""

_UP_MIX_FROM_RAW_SOURCE = r"""
    #pragma clang fp contract(off)
    const uint idx = thread_position_in_grid.x;
    const uint total = (uint)(ROWS * D);
    if (idx >= total) {
        return;
    }
    const uint t = idx / (uint)D;
    const uint c = idx - t * (uint)D;
    const size_t row_base = (size_t)t * HCD + c;
    T total_sum = T(0);
    for (int s = 0; s < HC; ++s) {
        const size_t off = row_base + (size_t)s * D;
        const T gate = hc_sigmoid(up_raw[off], sigmoid + 65536);
        const T product = gate * normed[off];
        // Match MLX's small column reduce: seed each stream from +0 and add in order.
        const T lane_total = product + T(0);
        total_sum = (s == 0) ? lane_total : T(lane_total + total_sum);
    }
    mixed[(size_t)t * D + c] = total_sum * T(INV_HC);
"""


# The same two kernels at one row.  The projections are the library's
# one-vector gemv: a simdgroup owns four output rows, lane 0 stores them and
# then applies the row's gate to what it stored.
_DOWN1_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    // The library's own threadgroup scratch: BN * (rows a threadgroup + TM).
    threadgroup typename DefaultAccT<T>::type tgp[GEMV1_BN * (GEMV1_BM * 4 + 4)];
    const int sg_row = (int)sg / GEMV1_BN;  // which four rows of the block
    const bool writer = (sg % GEMV1_BN) == 0 && lane == 0;
    if (block < DOWN_BLOCKS) {
        GEMVKernel<T, GEMV1_BM, GEMV1_BN, GEMV1_ARGS>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, HCD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            tgp, uint3(block, 0, 0), thread_position_in_threadgroup, sg, lane);
        const int first = (int)block * (GEMV1_BM * 4) + sg_row * 4;
        if (writer && first < LOWRANK) {
            for (int i = 0; i < 4; ++i) {
                const T projected = down_raw[first + i];
                const T scaled = projected / T(HC);
                mix[first + i] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint iblock = block - DOWN_BLOCKS;
        GEMVKernel<T, GEMV1_BM, GEMV1_BN, GEMV1_ARGS>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, HCD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            tgp, uint3(iblock, 0, 0), thread_position_in_threadgroup, sg, lane);
        const int first = (int)iblock * (GEMV1_BM * 4) + sg_row * 4;
        if (writer && first < HC) {
            for (int i = 0; i < 4; ++i) {
                const T logit = inject_raw[first + i];
                const T scaled = logit / T(HC);
                inject[first + i] = T(2) * hc_sigmoid(scaled, sigmoid + INJECT_TABLE);
            }
        }
    }
"""

# One threadgroup of one simdgroup per output column c: its hc_count up rows
# as a matrix with row stride D * LOWRANK, four rows a step, then lane 0
# applies the gate, the product with the normed value, the stream sum and the
# 1 / hc scale, as kernel 3 does for each row.
_UP1_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    threadgroup typename DefaultAccT<T>::type no_tgp[1];
    device T* raw = up_raw + (size_t)c * HC;
    for (int b = 0; b < UP_BLOCKS; ++b) {
        GEMVKernel<T, 1, 1, GEMV1_ARGS>::run(
            w_up + (size_t)c * LOWRANK, mix, no_bias, raw, LOWRANK, HC, UP_LD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            no_tgp, uint3(b, 0, 0), thread_position_in_threadgroup, sg, lane);
    }
    if (sg == 0 && lane == 0) {
        T total = T(0);
        for (int s = 0; s < HC; ++s) {
            const T gate = hc_sigmoid(raw[s], sigmoid + 65536);
            const T product = gate * normed[(size_t)s * D + c];
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[c] = total * T(INV_HC);
    }
"""


def _passes(rows: int) -> tuple[int, int]:
    """``(passes, vectors per pass)`` of the library's wide gemv for ``rows``."""

    passes = (rows + 4) // 5
    return passes, (rows + passes - 1) // passes


def row_reuse_enabled() -> bool:
    """Whether multi-row verify reuses ``w_down``/``w_up`` in a single DRAM pass.

    When enabled (default ON), ``ROWS = 6..16`` sets ``NV = ROWS`` while
    preserving ``k_lanes`` and the exact per-vector accumulation order (Class A
    bit-identical), reading mixer weights once per threadgroup instead of
    ``ceil(ROWS / 5)`` (2x-4x) times.
    """

    raw = (os.environ.get(ENV_ROW_REUSE) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _effective_nv(rows: int, *, reuse: Optional[bool] = None) -> int:
    use_reuse = row_reuse_enabled() if reuse is None else bool(reuse)
    if use_reuse and 2 <= int(rows) <= 16:
        return int(rows)
    return _passes(rows)[1]


def _k_lanes(rows: int, outputs: int) -> int:
    """Lanes per projection row in the library's wide gemv for this call.

    It takes ceil(rows / 5) passes over the matrix; one pass, or at most 64
    outputs, keeps all 32 lanes on a row, otherwise 16 lanes share it.
    """

    passes = (rows + 4) // 5
    return 32 if passes == 1 or outputs <= 64 else 16


def _eps_literal(eps: float) -> str:
    # Ten significant digits round-trip every float32, so the kernel's
    # constant is the very float32 the library receives.
    return format(float(np.float32(eps)), ".9e") + "f"


def _header(hc: int, width: int, lowrank: int, eps: float) -> str:
    return (
        f"constant constexpr int HC __attribute__((unused)) = {hc};\n"
        f"constant constexpr int D __attribute__((unused)) = {width};\n"
        f"constant constexpr int HCD __attribute__((unused)) = {hc * width};\n"
        f"constant constexpr int LOWRANK __attribute__((unused)) = {lowrank};\n"
        f"constant constexpr float NORM_EPS __attribute__((unused)) = {_eps_literal(eps)};\n"
        f"constant constexpr float INV_HC __attribute__((unused)) = {1.0 / hc!r}f;\n"
        f"constant constexpr uint SIMDGROUPS __attribute__((unused)) = {_SIMDGROUPS}u;\n"
    )


def _norm_program(hc: int, width: int, lowrank: int, eps: float, pending: bool) -> tuple[str, str]:
    """``(header, source)`` of the norm kernel for one geometry."""

    header = _header(hc, width, lowrank, eps)
    if width <= _SINGLE_ROW_NORM_WIDTH:
        lanes = width // 4
        header += (
            f"constant constexpr uint VL = {lanes}u;\n"
            f"constant constexpr uint VS = {(lanes + 31) // 32}u;\n"
            f"constant constexpr uint ROUNDS = {(lanes + _THREADS - 1) // _THREADS}u;\n"
        )
        source = _NORM_SOURCE
    else:
        lanes = _SINGLE_ROW_NORM_WIDTH // 4
        header += (
            f"constant constexpr uint ROUNDS = {lanes // _THREADS}u;\n"
            f"constant constexpr uint PASSES = {-(-width // _SINGLE_ROW_NORM_WIDTH)}u;\n"
            f"constant constexpr uint PASS_VALUES = {_SINGLE_ROW_NORM_WIDTH}u;\n"
        )
        source = _NORM_LOOPED_SOURCE
    return header + f"#define HC_NORM_PENDING {1 if pending else 0}\n", source


@lru_cache(maxsize=None)
def _norm_kernel(hc: int, width: int, lowrank: int, eps: float, pending: bool):
    header, source = _norm_program(hc, width, lowrank, eps, pending)
    outputs = ["written", "normed"] if pending else ["normed"]
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_norm_h{hc}_d{width}_p{int(pending)}",
        input_names=["x", "block_out", "inject", "gamma"],
        output_names=outputs,
        header=header,
        source=source,
    )


def _gemv_source() -> str:
    source, reason = _gemv_template()
    if source is None:
        raise RuntimeError(reason)
    return source


@lru_cache(maxsize=None)
def _down_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int, inject: bool, nv: int):
    header = _header(hc, width, lowrank, eps) + _COMMON + _gemv_source() + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {nv};\n"
        f"constant constexpr int KL_DOWN = {_k_lanes(rows, lowrank)};\n"
        f"constant constexpr uint DOWN_BLOCKS = {(lowrank + 3) // 4}u;\n"
        f"constant constexpr uint INJECT_BLOCKS = {(hc + 3) // 4}u;\n"
        f"constant constexpr bool INJECT = {'true' if inject else 'false'};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_down_h{hc}_d{width}_l{lowrank}_r{rows}_nv{nv}_i{int(inject)}",
        input_names=["normed", "w_down", "w_inject", "sigmoid"],
        output_names=["mix", "inject", "down_raw", "inject_raw"],
        header=header,
        source=_DOWN_SOURCE,
    )


_DOWN_SPLIT_MAX_ACCS_BYTES = 24 * 1024


def down_split_parts(hc: int, width: int, lowrank: int, rows: int) -> int:
    """Simdgroups per output TG of the split down kernel; 0 when this call keeps the shipped one.

    Covers single-pass (``2..5`` rows, ``k_lanes=32``) and multi-pass copy-window
    widths (``6..15`` rows, ``k_lanes=16`` or ``32``, launched across ``grid.z=passes``
    with chunk size ``nv <= 5`` to avoid high-NV register spill and underfilled grids).
    Width 16 remains on ``_tiled_m16_products``. Threadgroups stay ``<= 256`` threads
    and static partial-sum SRAM stays ``<= 24 KiB`` (Class A bit-exact).
    """

    r = int(rows)
    hcd = int(hc) * int(width)
    lr = int(lowrank)
    if r < 2 or r > _GEMV_WIDE_MAX_ROWS:
        return 0
    if hcd % (4 * 32 * 8) != 0:
        return 0
    steps_inj = (hcd // 4) // (32 * 8)
    if steps_inj < 2:
        return 0
    _n_passes, nv = _passes(r)
    kl = _k_lanes(r, lr)
    if kl not in (16, 32):
        return 0
    rps = 32 // kl
    if lr <= 0 or (lr % rps) != 0:
        return 0
    steps_down = (hcd // 4) // (kl * 8)
    if steps_down * 32 * nv * 4 > _DOWN_SPLIT_MAX_ACCS_BYTES:
        return 0
    return next(parts for parts in (5, 8, 7, 6, 4, 3, 2) if parts <= steps_inj)


@lru_cache(maxsize=None)
def _down_split_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int, inject: bool, parts: int):
    source, reason = _gemv_split_template()
    if source is None:
        raise RuntimeError(reason)
    n_passes, nv = _passes(rows)
    kl = _k_lanes(rows, lowrank)
    rps = 32 // kl
    down_tgs = (lowrank + rps - 1) // rps
    steps_down = (hc * width // 4) // (kl * 8)
    header = _header(hc, width, lowrank, eps) + _COMMON + source + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {nv};\n"
        f"constant constexpr uint PASSES = {n_passes}u;\n"
        f"constant constexpr int KL_DOWN = {kl};\n"
        f"constant constexpr uint DOWN_TGS = {down_tgs}u;\n"
        f"constant constexpr uint DOWN_BLOCKS = {(lowrank + 3) // 4}u;\n"
        f"constant constexpr uint INJECT_BLOCKS = {(hc + 3) // 4}u;\n"
        f"constant constexpr bool INJECT = {'true' if inject else 'false'};\n"
        f"constant constexpr int SPLIT_PARTS = {parts};\n"
        f"constant constexpr int SPLIT_ACCS = {steps_down * 32 * nv};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_down_split_h{hc}_d{width}_l{lowrank}_r{rows}_i{int(inject)}_p{parts}",
        input_names=["normed", "w_down", "w_inject", "sigmoid"],
        output_names=["mix", "inject", "down_raw", "inject_raw"],
        header=header,
        source=_DOWN_SPLIT_SOURCE,
    )


def down_projection(normed, w_down, w_inject, sigmoid, *, hc: int, eps: float, split: bool):
    """Kernel 2 of the read: ``(mix, inject or None)``; ``split`` picks the split form."""

    rows, hcd = int(normed.shape[0]), int(normed.shape[1])
    width = hcd // int(hc)
    lowrank = int(w_down.shape[0])
    dtype = normed.dtype
    has_inject = w_inject is not None
    inputs = [normed, w_down, w_inject if has_inject else w_down, sigmoid]
    shapes = [(rows, lowrank), (rows, hc), (rows, lowrank), (rows, hc)]
    parts = down_split_parts(hc, width, lowrank, rows) if split else 0
    if parts:
        mix, inject_out, _down_raw, _inject_raw = _down_split_kernel(
            hc, width, lowrank, float(eps), rows, has_inject, parts
        )(
            inputs=inputs,
            template=[("T", dtype)],
            grid=(
                32 * parts,
                ((lowrank + (32 // _k_lanes(rows, lowrank)) - 1) // (32 // _k_lanes(rows, lowrank)))
                + (hc if has_inject else 0),
                _passes(rows)[0],
            ),
            threadgroup=(32 * parts, 1, 1),
            output_shapes=shapes,
            output_dtypes=[dtype] * 4,
        )
    else:
        blocks = (lowrank + 3) // 4 + ((hc + 3) // 4 if has_inject else 0)
        # Wide K (hcd >= 4096) with NV > 5 explodes GemvWide's unrolled per-thread
        # accumulator/load footprint (e.g. NV=13 -> 104 unrolled vec4 loads/iter)
        # and starves GPU occupancy. Chunking to <= 5 vectors/pass and spreading
        # passes over grid.z is Class-A bit-identical and avoids register spills.
        nv = _passes(rows)[1] if (rows > 5 and hcd >= 4096) else _effective_nv(rows)
        passes = (rows + nv - 1) // nv
        mix, inject_out, _down_raw, _inject_raw = _down_kernel(
            hc, width, lowrank, float(eps), rows, has_inject, nv
        )(
            inputs=inputs,
            template=[("T", dtype)],
            grid=(_GEMV_THREADS, blocks, passes),
            threadgroup=(_GEMV_THREADS, 1, 1),
            output_shapes=shapes,
            output_dtypes=[dtype] * 4,
        )
    return mix, (inject_out if has_inject else None)


def _down_split_probe() -> Optional[str]:
    """The split form against the shipped down kernel, bit for bit, on this GPU."""

    from mtplx.kernels import launch_cuts

    source, reason = _gemv_split_template()
    if source is None:
        return reason
    for dtype in _SUPPORTED_DTYPES:
        sigmoid = sigmoid_table(dtype)
        # Flash-Next's stream (10 steps a lane, 5 simdgroups) and a small one (3 steps, 3 simdgroups).
        for hc, width, lowrank in ((4, 2560, 320), (2, 1536, 64)):
            for rows in (2, 3, 4, 5, 6, 8, 9):
                if not down_split_parts(hc, width, lowrank, rows):
                    return f"the split form does not serve {rows} rows at {hc} x {width}"
                keys = mx.random.split(mx.random.key(6100 + rows + hc), 3)
                normed = (mx.random.normal((rows, hc * width), key=keys[0]) * 1.5).astype(dtype)
                w_down = (mx.random.normal((lowrank, hc * width), key=keys[1]) * 0.05).astype(dtype)
                w_inject = (mx.random.normal((hc, hc * width), key=keys[2]) * 0.05).astype(dtype)
                for inject in (w_inject, None):
                    want = down_projection(normed, w_down, inject, sigmoid, hc=hc, eps=1e-6, split=False)
                    got = down_projection(normed, w_down, inject, sigmoid, hc=hc, eps=1e-6, split=True)
                    pairs = [(want[0], got[0])] + ([(want[1], got[1])] if inject is not None else [])
                    mx.eval(*[a for pair in pairs for a in pair])
                    for a, b in pairs:
                        if not launch_cuts.bits_equal(a, b):
                            return f"the split down projection differs at {rows} rows, {hc} x {width}, {dtype}"
    return None


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    launch_cuts.register(
        "hc_down_split",
        "A",
        "hyper-connection down projection: a lane's partial sums on separate threads, added in the same order",
        _down_split_probe,
    )
    # The read at the copy lane's widths. Its proof is ``extend``'s own, per
    # width, on the model's weights at install; this name is only the switch.
    launch_cuts.register(
        "hc_read_widths",
        "A",
        "hyper-connection verify read at the copy lane's widths of 2 to 16 rows (three launches a read instead of the stock chain)",
        lambda: None,
    )
    launch_cuts.register(
        MIXER_CUT,
        "A",
        "stream mixer at one row in three launches instead of ten (the draft head's in every draft step, the trunk's in a one-row forward)",
        _mixer_probe,
    )


@lru_cache(maxsize=None)
def _up_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int, nv: int):
    header = _header(hc, width, lowrank, eps) + _COMMON + _gemv_source() + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {nv};\n"
        f"constant constexpr int KL_UP = {_k_lanes(rows, hc * width)};\n"
        f"constant constexpr int UP_BLOCKS = {(hc + 3) // 4};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_up_h{hc}_d{width}_l{lowrank}_r{rows}_nv{nv}",
        input_names=["mix", "w_up", "normed", "sigmoid"],
        output_names=["mixed", "up_raw"],
        header=header,
        source=_UP_SOURCE,
    )


@lru_cache(maxsize=None)
def _down_gate_inject_kernel(
    hc: int,
    width: int,
    lowrank: int,
    eps: float,
    rows: int,
    inject: bool,
    fused_di: bool = False,
):
    use_fused = bool(fused_di and inject)
    header = _header(hc, width, lowrank, eps) + _COMMON + (
        f"constant constexpr int ROWS = {rows};\n"
        f"#define HC_HAS_INJECT {1 if inject else 0}\n"
    )
    if use_fused:
        inputs = ["down_inject_raw", "sigmoid"]
        outputs = ["mix", "inject"]
        source = _DOWN_GATE_INJECT_FUSED_SOURCE
        name = f"mtplx_hc_verify_down_gate_inj_fused_h{hc}_d{width}_l{lowrank}_r{rows}"
    else:
        inputs = ["down_raw", "inject_raw", "sigmoid"] if inject else ["down_raw", "sigmoid"]
        outputs = ["mix", "inject"] if inject else ["mix"]
        source = _DOWN_GATE_INJECT_SOURCE
        name = f"mtplx_hc_verify_down_gate_inj_h{hc}_d{width}_l{lowrank}_r{rows}_i{int(inject)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=source,
    )


@lru_cache(maxsize=None)
def _up_mix_from_raw_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int):
    header = _header(hc, width, lowrank, eps) + _COMMON + (
        f"constant constexpr int ROWS = {rows};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_up_mix_raw_h{hc}_d{width}_l{lowrank}_r{rows}",
        input_names=["up_raw", "normed", "sigmoid"],
        output_names=["mixed"],
        header=header,
        source=_UP_MIX_FROM_RAW_SOURCE,
    )


def _wide_mix(up, normed, table):
    # ROWS only bounds the flat output index. All three live grids are exact
    # multiples of 256, so one kernel covers 18, 21 and 24 rows without padding.
    return _up_mix_from_raw_kernel(4, 2048, 256, 1e-6, 24)(
        inputs=[up, normed, table],
        template=[("T", up.dtype)],
        grid=(up.size // 4, 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(*up.shape[:-1], 2048)],
        output_dtypes=[up.dtype],
    )[0]


def _wide_mix_table(geometry, dtype):
    """Bind only the epilogue. The wide quantized products keep their split-K reductions."""
    from mtplx import nax_detect
    from mtplx.kernels import launch_cuts

    if (
        geometry != (4, 2048, 256)
        or not launch_cuts.requested("hc_read_widths")
        or not launch_cuts.on_gpu()
        or not nax_detect.nax_available()
    ):
        return None
    _COUNTS["probe_cases"] += 1
    try:
        table = sigmoid_table(dtype)
        # Exercise every finite gate bit pattern, including signed zero.
        i = mx.arange(8 * 3 * 8192, dtype=mx.uint32).reshape(8, 3, 8192)
        up = i.astype(mx.uint16).view(dtype)
        up = mx.where(mx.isfinite(up), up, mx.zeros_like(up))
        normed = ((i % 17).astype(mx.float32) - 8).astype(dtype)
        ref = mx.compile(lambda a, b: mx.mean(_gate_stock(a, b), axis=-2))(up, normed)
        if launch_cuts.bits_equal(ref, _wide_mix(up, normed, table)):
            return table
        reason = "wide mix bit mismatch"
    except Exception as exc:
        reason = f"wide mix: {type(exc).__name__}: {exc}"
    _COUNTS["probe_failures"] += 1
    launch_cuts.declined("hc_read_widths", reason, at_install=True)
    print(f"[mtplx] wide hyper-connection mix off: {reason}", flush=True)
    return None


def wide_verify_mix(module, up, normed):
    """Use the installed, replay-pinned table only for the measured batched shapes."""
    from mtplx import nax_detect
    from mtplx.kernels import launch_cuts

    table = _STATE["sigmoid"]
    if (
        table is None or not _STATE["prequant_q8"] or is_probing() or not switched_on()
        or up.shape[0] not in (6, 7, 8) or up.shape[1:] != (3, 8192)
        or normed.shape != up.shape or normed.dtype != up.dtype or up.dtype != table.dtype
        or module.hc_count != 4 or module.hidden_size != 2048
        or getattr(module, "_q8_verify_pack", None) is None
        or not launch_cuts.requested("hc_read_widths")
        or not launch_cuts.on_gpu() or not nax_detect.nax_available()
    ):
        return None
    return _wide_mix(up, normed, table)


def cached_down_inject_arrays() -> list[mx.array]:
    """Return cached concatenated ``[w_down; w_inject]`` weight buffers for ReplaySite pinning."""

    return [entry[2] for entry in _DOWN_INJECT_CACHE.values()]


def _get_down_inject_weight(w_down: mx.array, w_inject: mx.array) -> Optional[mx.array]:
    """Return cached evaluated ``[w_down; w_inject]`` (never emits a concat inside a compile trace)."""

    key = (id(w_down), id(w_inject))
    hit = _DOWN_INJECT_CACHE.get(key)
    if hit is not None and hit[0] is w_down and hit[1] is w_inject:
        _DOWN_INJECT_CACHE.move_to_end(key)
        return hit[2]
    from mtplx.compile_state import in_compiled_step_body

    if in_compiled_step_body():
        return None
    try:
        w_di = mx.concatenate([w_down, w_inject], axis=0)
        mx.eval(w_di)
    except ValueError:
        return None
    _DOWN_INJECT_CACHE[key] = (w_down, w_inject, w_di)
    _DOWN_INJECT_CACHE.move_to_end(key)
    while len(_DOWN_INJECT_CACHE) > _DOWN_INJECT_CACHE_MAX:
        _DOWN_INJECT_CACHE.popitem(last=False)
    return w_di


def _prime_down_inject_weights(model: Any, extra_models: Iterable[Any] = ()) -> int:
    """Pre-concatenate and evaluate ``[w_down; w_inject]`` once per dense HC module outside any trace."""

    to_eval: list[mx.array] = []
    primed = 0
    for mod in _collect_hc_modules(model, extra_models):
        if "block_inject_weight" not in mod or _module_geometry(mod) is None:
            continue
        w_down = mod.input_mix_weight_down.weight
        w_inject = mod.block_inject_weight.weight
        key = (id(w_down), id(w_inject))
        hit = _DOWN_INJECT_CACHE.get(key)
        if hit is not None and hit[0] is w_down and hit[1] is w_inject:
            w_di = hit[2]
        else:
            w_di = mx.concatenate([w_down, w_inject], axis=0)
            _DOWN_INJECT_CACHE[key] = (w_down, w_inject, w_di)
            to_eval.append(w_di)
        # Attach to MIXER_ATTR (unused on combine=True modules) so sites.module_weights
        # and ReplaySite._pin_live pin w_di automatically across all replay sites.
        object.__setattr__(mod, MIXER_ATTR, w_di)
        primed += 1
    if to_eval:
        mx.eval(*to_eval)
    while len(_DOWN_INJECT_CACHE) > _DOWN_INJECT_CACHE_MAX:
        _DOWN_INJECT_CACHE.popitem(last=False)
    return primed


def _tiled_m16_products(
    normed,
    w_down,
    w_up,
    w_inject,
    sigmoid,
    *,
    hc: int,
    eps: float,
    fused_down_inject: bool = True,
):
    """Wide (16..64 rows) projections using MLX's tiled GEMM + pure-elementwise fused epilogues.

    When ``w_inject`` is present and ``fused_down_inject`` is enabled, fuses ``w_down`` and
    ``w_inject`` into one cached ``[w_down; w_inject]`` matmul split directly inside
    ``_down_gate_inject_kernel`` (5 dispatches/read instead of 6, -80 launches/round).
    """

    rows, hcd = int(normed.shape[0]), int(normed.shape[1])
    width = hcd // hc
    lowrank = int(w_down.shape[0])
    dtype = normed.dtype
    has_inject = w_inject is not None

    normed_3d = normed.reshape(1, rows, hcd)
    total_gate = rows * lowrank + (rows * hc if has_inject else 0)
    gate_grid_x = ((total_gate + _THREADS - 1) // _THREADS) * _THREADS
    w_di = _get_down_inject_weight(w_down, w_inject) if (has_inject and fused_down_inject) else None
    if has_inject and w_di is not None:
        di_raw = mx.matmul(normed_3d, w_di.T).reshape(rows, lowrank + hc)
        k_gate = _down_gate_inject_kernel(
            hc, width, lowrank, float(eps), rows, True, fused_di=True
        )
        mix, inject_out = k_gate(
            inputs=[di_raw, sigmoid],
            template=[("T", dtype)],
            grid=(gate_grid_x, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, lowrank), (rows, hc)],
            output_dtypes=[dtype, dtype],
        )
    elif has_inject:
        down_raw = mx.matmul(normed_3d, w_down.T).reshape(rows, lowrank)
        inject_raw = mx.matmul(normed_3d, w_inject.T).reshape(rows, hc)
        k_gate = _down_gate_inject_kernel(hc, width, lowrank, float(eps), rows, True)
        mix, inject_out = k_gate(
            inputs=[down_raw, inject_raw, sigmoid],
            template=[("T", dtype)],
            grid=(gate_grid_x, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, lowrank), (rows, hc)],
            output_dtypes=[dtype, dtype],
        )
    else:
        down_raw = mx.matmul(normed_3d, w_down.T).reshape(rows, lowrank)
        k_gate = _down_gate_inject_kernel(hc, width, lowrank, float(eps), rows, False)
        (mix,) = k_gate(
            inputs=[down_raw, sigmoid],
            template=[("T", dtype)],
            grid=(gate_grid_x, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )
        inject_out = None

    up_raw = mx.matmul(mix.reshape(1, rows, lowrank), w_up.T).reshape(rows, hcd)
    total = rows * width
    grid_x = ((total + _THREADS - 1) // _THREADS) * _THREADS
    (mixed,) = _up_mix_from_raw_kernel(hc, width, lowrank, float(eps), rows)(
        inputs=[up_raw, normed, sigmoid],
        template=[("T", dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )
    return mixed, inject_out


def one_row_supported(hc: int, width: int, lowrank: int) -> bool:
    """The one-row kernels step four output rows at a time, and the up
    projection's short input row stays in one simdgroup."""

    return int(hc) % 4 == 0 and int(lowrank) % 4 == 0 and _gemv1_bn(lowrank, hc * width) == 1


def _gemv1_layout(hc: int, width: int, lowrank: int) -> tuple[int, int]:
    """``(BM, BN)`` of the one-row down kernel: threadgroups of at most 256 threads."""

    bn = _gemv1_bn(hc * width, lowrank)
    return (1 if bn > 1 else 2), bn


def _gemv1_header(hc: int, width: int, lowrank: int, eps: float) -> str:
    source, reason = _gemv1_template()
    if source is None:
        raise RuntimeError(reason)
    return (
        _header(hc, width, lowrank, eps)
        + _COMMON
        + source
        + f"#define GEMV1_ARGS {_GEMV1_ARGS}\n"
        + f"constant constexpr int GEMV1_BM = {_gemv1_layout(hc, width, lowrank)[0]};\n"
        + f"constant constexpr int GEMV1_BN = {_gemv1_layout(hc, width, lowrank)[1]};\n"
        + "constant constexpr float GEMV1_ONE = 1.0f;\n"
        + "constant constexpr float GEMV1_ZERO = 0.0f;\n"
        + "constant constexpr int GEMV1_STRIDE = 1;\n"
    )


@lru_cache(maxsize=None)
def _down1_kernel(hc: int, width: int, lowrank: int, eps: float, inject: bool, plain_inject: bool):
    per_block = _gemv1_layout(hc, width, lowrank)[0] * 4
    header = _gemv1_header(hc, width, lowrank, eps) + (
        f"constant constexpr uint DOWN_BLOCKS = {(lowrank + per_block - 1) // per_block}u;\n"
        f"constant constexpr bool INJECT = {'true' if inject else 'false'};\n"
        f"constant constexpr int INJECT_TABLE = {65536 if plain_inject else 0};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_down_h{hc}_d{width}_l{lowrank}_r1_i{int(inject)}_g{int(plain_inject)}",
        input_names=["normed", "w_down", "w_inject", "sigmoid"],
        output_names=["mix", "inject", "down_raw", "inject_raw"],
        header=header,
        source=_DOWN1_SOURCE,
    )


@lru_cache(maxsize=None)
def _up1_kernel(hc: int, width: int, lowrank: int, eps: float):
    header = _gemv1_header(hc, width, lowrank, eps) + (
        f"constant constexpr int UP_BLOCKS = {hc // 4};\n"
        f"constant constexpr int UP_LD = {width * lowrank};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_up_h{hc}_d{width}_l{lowrank}_r1",
        input_names=["mix", "w_up", "normed", "sigmoid"],
        output_names=["mixed", "up_raw"],
        header=header,
        source=_UP1_SOURCE,
    )


def _one_row_products(normed, w_down, w_up, w_inject, sigmoid, *, hc: int, eps: float, plain_inject: bool):
    """Kernels 2 and 3 at one row: ``(mixed, inject or None)``."""

    hcd = int(normed.shape[1])
    width = hcd // hc
    lowrank = int(w_down.shape[0])
    dtype = normed.dtype
    has_inject = w_inject is not None
    bm, bn = _gemv1_layout(hc, width, lowrank)
    per_block = bm * 4
    blocks = (lowrank + per_block - 1) // per_block + ((hc + per_block - 1) // per_block if has_inject else 0)
    threads = 32 * bm * bn
    mix, inject_out, _down_raw, _inject_raw = _down1_kernel(
        hc, width, lowrank, float(eps), has_inject, bool(plain_inject and has_inject)
    )(
        inputs=[normed, w_down, w_inject if has_inject else w_down, sigmoid],
        template=[("T", dtype)],
        grid=(threads, blocks, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, lowrank), (1, hc), (1, lowrank), (1, hc)],
        output_dtypes=[dtype] * 4,
    )
    mixed, _up_raw = _up1_kernel(hc, width, lowrank, float(eps))(
        inputs=[mix, w_up, normed, sigmoid],
        template=[("T", dtype)],
        grid=(32, width, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, width), (width, hc)],
        output_dtypes=[dtype, dtype],
    )
    return mixed, (inject_out if has_inject else None)


# ---------------------------------------------------------------------------
# The read
# ---------------------------------------------------------------------------


def geometry_supported(hc: int, width: int, lowrank: int) -> bool:
    """Shapes whose stock chain the kernels reproduce."""

    return (
        int(hc) in _HC_COUNTS
        and 4 <= int(width) <= _MAX_STREAM_WIDTH
        and int(width) % 4 == 0
        and int(lowrank) >= 4
        and int(lowrank) % 4 == 0
    )


def _sigmoid_times(values: mx.array, scale: mx.array) -> mx.array:
    return mx.sigmoid(values) * scale


@lru_cache(maxsize=4)
def sigmoid_table(dtype) -> mx.array:
    """The stock read's two sigmoids at every 16-bit input of ``dtype``.

    Row 0 is the fused lowering the silu and the inject gate take (made by
    ``mx.compile`` itself, a sigmoid fused with a multiply by one); row 1 is
    the standalone primitive the mix gate takes. Built and evaluated outside
    any trace, flattened to ``[2 * 65536]``.
    """

    values = mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)
    fused = mx.compile(_sigmoid_times)(values, mx.ones((1 << 16,), dtype=dtype))
    standalone = mx.sigmoid(values)
    table = mx.concatenate([fused, standalone])
    mx.eval(table)
    return table


def read_rows(
    x: mx.array,
    gamma: mx.array,
    w_down: mx.array,
    w_up: mx.array,
    w_inject: Optional[mx.array],
    block_out: Optional[mx.array],
    inject: Optional[mx.array],
    *,
    hc: int,
    eps: float,
    sigmoid: mx.array,
    plain_inject: bool = False,
):
    """One read of ``x`` ``[rows, hc * width]`` in three dispatches.

    ``block_out`` ``[rows, width]`` and ``inject`` ``[rows, hc]`` are the
    previous block's pending write, or both None; when given, the stream read
    is ``x + block_out * inject`` and it comes back as ``written``. Returns
    ``(mixed [rows, width], written [rows, hc * width], inject [rows, hc] or
    None)``. ``written`` is ``x`` itself when nothing was pending.
    ``sigmoid`` is :func:`sigmoid_table` for ``x``'s dtype.  ``plain_inject``
    reads the inject gate from the standalone half of the table (the eager
    one-row decode forward's lowering); it is served at one row and with the
    shipped down kernel's fused gate otherwise, so a caller passes it only for
    a context ``serves`` proved.
    """

    rows, hcd = int(x.shape[0]), int(x.shape[1])
    hc = int(hc)
    width = hcd // hc
    lowrank = int(w_down.shape[0])
    dtype = x.dtype
    pending = block_out is not None
    has_inject = w_inject is not None

    norm = _norm_kernel(hc, width, lowrank, float(eps), pending)
    norm_inputs = [x, block_out if pending else x, inject if pending else x, gamma]
    if pending:
        written, normed = norm(
            inputs=norm_inputs,
            template=[("T", dtype)],
            grid=(rows * hc * _THREADS, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, hcd), (rows, hcd)],
            output_dtypes=[dtype, dtype],
        )
    else:
        (normed,) = norm(
            inputs=norm_inputs,
            template=[("T", dtype)],
            grid=(rows * hc * _THREADS, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(rows, hcd)],
            output_dtypes=[dtype],
        )
        written = x

    if rows == 1:
        mixed, inject_out = _one_row_products(
            normed, w_down, w_up, w_inject if has_inject else None, sigmoid,
            hc=hc, eps=float(eps), plain_inject=plain_inject,
        )
        return mixed, written, (inject_out if has_inject else None)
    if plain_inject:
        raise ValueError("the plain inject gate is a one-row lowering")

    if rows >= 16:
        override = _FUSED_DI_OVERRIDE.get()
        use_fused_di = (
            rows not in (_STATE.get("fused_di_disabled") or ())
            if override is None
            else bool(override)
        )
        mixed, inject_out = _tiled_m16_products(
            normed, w_down, w_up, w_inject if has_inject else None, sigmoid,
            hc=hc, eps=float(eps), fused_down_inject=use_fused_di,
        )
        return mixed, written, inject_out

    if hc_read_older_gpus.serves(hc, width, lowrank):
        mixed, inject_out = hc_read_older_gpus.products(normed, w_down, w_up, w_inject, sigmoid)
        return mixed, written, inject_out

    from mtplx.kernels import launch_cuts

    split = bool(down_split_parts(hc, width, lowrank, rows)) and launch_cuts.serves("hc_down_split")
    if split:
        launch_cuts.engaged("hc_down_split")
    mix, inject_out = down_projection(
        normed, w_down, w_inject if has_inject else None, sigmoid, hc=hc, eps=float(eps), split=split
    )

    nv_up = _effective_nv(rows)
    mixed, _up_raw = _up_kernel(hc, width, lowrank, float(eps), rows, nv_up)(
        inputs=[mix, w_up, normed, sigmoid],
        template=[("T", dtype)],
        grid=(_GEMV_THREADS, width, 1),
        threadgroup=(_GEMV_THREADS, 1, 1),
        output_shapes=[(rows, width), (width, rows, hc)],
        output_dtypes=[dtype, dtype],
    )
    return mixed, written, (inject_out if has_inject else None)


# ---------------------------------------------------------------------------
# Where the read is the parent's arithmetic
# ---------------------------------------------------------------------------


def switched_on() -> bool:
    """The operator's switch (default on)."""

    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def device_route(architecture: Optional[str]) -> tuple[bool, str]:
    """Does MLX serve these projections with its wide gemv on this GPU?

    MLX reads the generation from the last three characters of its
    architecture string (``MLX_METAL_GPU_ARCH`` overrides it, which is what
    the M1-M4 rehearsal switch uses), and takes the wide gemv from generation
    15. Of the Ultra-class GPUs (``d``), generation 17 (the M5 Ultra) has
    measured this read; an earlier Ultra keeps the stock chain until it is
    measured.
    """

    if not isinstance(architecture, str):
        return False, "unknown GPU architecture"
    match = re.search(r"(\d{2})([a-z])$", architecture.strip().lower())
    if match is None:
        return False, f"unparsed GPU architecture {architecture!r}"
    generation, klass = int(match.group(1)), match.group(2)
    if generation < 15:
        # M1 and M2 run the products of hc_read_older_gpus, held to half a 16-bit step of the stock chain.
        # A two-die M1 or M2 Ultra has not been measured: its owner can ask for them (scripts/older_mac_check.py does).
        asked = os.environ.get("MTPLX_OLDER_GPU_KERNELS", "").strip().lower() == "ultra"
        ok = (klass in {"g", "s"} or (klass == "d" and asked)) and hc_read_older_gpus.serves(4, 2048, 256)
        return ok, "" if ok else f"{architecture}: a two-die GPU nobody has measured, or the older-Mac kernels are off"
    if klass == "d" and generation < 17:
        # The M3 Ultra produced intermittent wrong tokens (#455). A single
        # boot-time comparison cannot qualify the dual-die read.
        return False, (
            f"{architecture}: of the Ultra-class GPUs only generation 17 "
            "(the M5 Ultra) has measured this read"
        )
    if klass not in {"g", "s", "d"}:
        return False, f"{architecture}: no GPU of this class has measured this read"
    return True, ""


def _module_geometry(module: Any) -> Optional[tuple[int, int, int]]:
    """``(hc, width, lowrank)`` when ``module`` is exactly the read the kernels
    reproduce: bias-free unquantized projections and a norm grouped by the
    stream width. Anything else (a quantized, biased or replaced projection)
    keeps the stock chain."""

    linears = [
        getattr(module, "input_mix_weight_down", None),
        getattr(module, "input_mix_weight_up", None),
    ]
    if "block_inject_weight" in module:
        linears.append(module.block_inject_weight)
    if any(type(linear) is not nn.Linear or "bias" in linear for linear in linears):
        return None
    norm = getattr(module, "hc_norm", None)
    width = int(module.hidden_size)
    if getattr(norm, "group_size", None) != width or "weight" not in norm:
        return None
    return (int(module.hc_count), width, int(linears[0].weight.shape[0]))


def _prequant_q8_geometry(module: Any) -> Optional[tuple[int, int, int]]:
    """``(hc, width, lowrank)`` for a pre-quantized affine 8b/g64 ``GatedResidual``."""

    from mtplx.kernels.hc_verify_read_q8 import is_prequantized_q8_g64_module

    if not is_prequantized_q8_g64_module(module):
        return None
    norm = getattr(module, "hc_norm", None)
    width = int(module.hidden_size)
    if getattr(norm, "group_size", None) != width:
        return None
    try:
        has_nw = "weight" in norm
    except TypeError:
        has_nw = getattr(norm, "weight", None) is not None
    if not has_nw:
        return None
    return (int(module.hc_count), width, int(module.input_mix_weight_down.weight.shape[0]))


def _prequant_q8_dtypes_match(module: Any, dtype) -> bool:
    if module.hc_norm.weight.dtype != dtype:
        return False
    if module.input_mix_weight_down.scales.dtype != dtype:
        return False
    if module.input_mix_weight_up.scales.dtype != dtype:
        return False
    try:
        has_inject = "block_inject_weight" in module
    except TypeError:
        has_inject = getattr(module, "block_inject_weight", None) is not None
    if has_inject:
        inj = module.block_inject_weight
        if getattr(inj, "scales", None) is not None:
            inj_dt = inj.scales.dtype
        else:
            from mtplx.kernels.hc_verify_read_q8 import hc_verify_q8_requant_enabled

            if not hc_verify_q8_requant_enabled():
                return False
            inj_dt = inj.weight.dtype
        if inj_dt != dtype:
            return False
    return True


def _module_dtypes_match(module: Any, dtype) -> bool:
    weights = [
        module.hc_norm.weight,
        module.input_mix_weight_down.weight,
        module.input_mix_weight_up.weight,
    ]
    if "block_inject_weight" in module:
        weights.append(module.block_inject_weight.weight)
    return all(weight.dtype == dtype for weight in weights)


def context_rows(context: Optional[str], *, q8: bool = False) -> tuple[int, ...]:
    """The widths proved for ``context`` (pass ``q8=True`` for pre-quantized Q8 verdicts)."""

    if q8:
        if context == COMPILED:
            explicit = _STATE.get("q8_rows")
            if explicit is not None:
                return tuple(explicit)
            return tuple(_STATE["rows"]) if _STATE["prequant_q8"] else ()
        explicit_eager = _STATE.get("q8_eager_rows")
        if explicit_eager is not None:
            return tuple(explicit_eager.get(context, ()))
        return tuple(_STATE["eager_rows"].get(context, ())) if _STATE["prequant_q8"] else ()
    if context == COMPILED:
        return tuple(_STATE["rows"])
    return tuple(_STATE["eager_rows"].get(context, ()))


def is_probing() -> bool:
    """Return True while ``_stock_read`` is capturing the unpatched reference output."""

    return bool(_PROBING[0])


def serves(
    module: Any,
    dtype,
    rows: int,
    context: str = COMPILED,
    *,
    q8: Optional[bool] = None,
) -> bool:
    """True when this read was proved for ``rows`` rows of ``module`` in ``context``.

    Tracks dense (``GemvWide``) and pre-quantized affine ``8b/g64`` (``q8=True``)
    verdicts separately so a dense install (``prequant_q8=False``) never admits a
    checkpoint-native Q8 layer into ``hc_verify_read_q8``. Any quantized module
    lacking ``_q8_verify_pack``, lacking a Q8 verdict for ``(context, rows)``, or
    using another bit/group geometry returns ``False`` and keeps the stock chain.
    """

    if _PROBING[0] or not _STATE["installed"]:
        return False
    if dtype != _STATE["dtype"]:
        return False
    if q8 is not False and getattr(module, "_q8_verify_pack", None) is not None:
        q8_geom = _prequant_q8_geometry(module)
        if q8_geom is not None:
            if rows not in context_rows(context, q8=True):
                return False
            from mtplx.kernels.hc_verify_read_q8 import hc_verify_q8_supported

            return (
                q8_geom == _STATE["geometry"]
                and _prequant_q8_dtypes_match(module, dtype)
                and hc_verify_q8_supported(*q8_geom, rows, dtype)
            )
    if q8 is True:
        return False
    if _STATE["prequant_q8"] or rows not in context_rows(context, q8=False):
        return False
    if _module_geometry(module) != _STATE["geometry"]:
        return False
    return _module_dtypes_match(module, dtype)


def installed_sigmoid() -> mx.array:
    """The table ``install`` built for the installed dtype."""

    table = _STATE["sigmoid"]
    if table is None:
        raise RuntimeError("the hyper-connection verify read is not installed")
    return table


def _engaged_dispatch_count(rows: int, context: str) -> int:
    from mtplx.kernels.hc_verify_read_q8 import (
        hc_verify_q8_dispatch_count,
        hc_verify_q8_requant_enabled,
    )

    if _STATE["prequant_q8"] or hc_verify_q8_requant_enabled():
        return hc_verify_q8_dispatch_count(rows)
    if rows >= 16:
        return 6 if rows in (_STATE.get("fused_di_disabled") or ()) else 5
    return 3


def note_engaged(rows: int, context: str = COMPILED) -> None:
    """Counts traced reads; the first per width leaves one log line."""

    from mtplx.kernels import launch_cuts

    launch_cuts.note_width(rows, base=context == COMPILED and rows == 4)
    if context != COMPILED:
        _COUNTS["eager_reads"] += 1
        if (context, rows) not in _ENGAGED_EAGER:
            _ENGAGED_EAGER.add((context, rows))
            n_disp = _engaged_dispatch_count(rows, context)
            where = "eager verify forward" if context == EAGER_VERIFY else "eager decode forward"
            print(
                f"[mtplx] hyper-connection verify read engaged in the {where} "
                f"at {rows} row{'s' if rows != 1 else ''} ({n_disp} dispatches per read)",
                flush=True,
            )
        return
    _COUNTS["traces"] += 1
    if rows not in _ENGAGED_ROWS:
        _ENGAGED_ROWS.add(rows)
        n_disp = _engaged_dispatch_count(rows, context)
        print(
            "[mtplx] hyper-connection verify read engaged in a compiled verify "
            f"trace at {rows} rows ({n_disp} dispatches per read)",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Install: the first-use canary
# ---------------------------------------------------------------------------


def _bits(a: mx.array) -> mx.array:
    return mx.view(a, mx.uint16)


def _silu_stock(values: mx.array) -> mx.array:
    # The read's silu: nn.silu of the down projection over hc, fused.
    return values * mx.sigmoid(values)


def _inject_stock(values: mx.array) -> mx.array:
    # The read's inject gate after its divide, fused.
    return 2.0 * mx.sigmoid(values)


def _gate_stock(values: mx.array, other: mx.array) -> mx.array:
    # The read's mix gate: the sigmoid, the stream reshape, the product.
    gate = mx.sigmoid(values)
    gate = gate.reshape(*gate.shape[:-1], 4, -1)
    return gate * other.reshape(*other.shape[:-1], 4, -1)


def _table_check(dtype) -> Optional[str]:
    """Each table row against the lowering its consumers take, at every input."""

    n = 1 << 16
    values = mx.view(mx.arange(n, dtype=mx.uint32).astype(mx.uint16), dtype)
    table = sigmoid_table(dtype)
    fused, standalone = table[:n], table[n:]
    ones = mx.ones((n,), dtype=dtype)
    checks = {
        "silu": (mx.compile(_silu_stock)(values), values * fused),
        "inject gate": (mx.compile(_inject_stock)(values), 2.0 * fused),
        "mix gate": (
            mx.compile(_gate_stock)(values.reshape(1, 4, -1), ones.reshape(1, 4, -1)),
            (standalone * ones).reshape(1, 4, 4, -1),
        ),
    }
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    verdicts = {
        name: mx.all(mx.logical_or(mx.logical_not(finite.reshape(want.shape)), mx.equal(mx.view(want, mx.uint16), mx.view(got, mx.uint16))))
        for name, (want, got) in checks.items()
    }
    mx.eval(*verdicts.values())
    for name, verdict in verdicts.items():
        if not bool(verdict.item()):
            return f"the {name} lowering no longer matches its sigmoid table"
    return None


def _stock_read(module: Any, context: str, x, block, gates, pending: bool):
    """The stock chain of ``context`` on these inputs (no read is served while it runs)."""

    from mtplx.attention_context import attention_phase

    _PROBING[0] = True
    try:
        if context == COMPILED:
            if pending:
                out = mx.compile(lambda s, b, g: module(s, pending=(b, g)))(x, block, gates)
            else:
                out = mx.compile(lambda s: module(s))(x)
        else:
            with attention_phase(_EAGER_PHASE[context]):
                out = module(x, pending=(block, gates)) if pending else module(x)
        mx.eval(out)
    finally:
        _PROBING[0] = False
    return out


def _probe_case(
    module: Any,
    rows: int,
    pending: bool,
    seed: int,
    context: str = COMPILED,
    *,
    fused_down_inject: bool = True,
) -> Optional[str]:
    """Fused read against the real full-width stock chain of ``context`` on ``module``'s weights."""

    hc, width, lowrank = _module_geometry(module)
    dtype = module.hc_norm.weight.dtype
    hcd = hc * width
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, rows, hc, width - 8), key=keys[0]) * 3.0).astype(dtype)
    # The first 8 columns of every stream are -0: each of those columns then
    # reaches the stream sum as -0 products only, which the stock reduce turns
    # into a +0 mean (it starts every sum from +0), and so must the kernels.
    x = mx.concatenate([mx.zeros((1, rows, hc, 8), dtype=dtype) * -1.0, x], axis=-1)
    x = x.reshape(1, rows, hcd)
    block = (mx.random.normal((1, rows, width), key=keys[1]) * 2.0).astype(dtype)
    gates = mx.random.uniform(0.0, 2.0, (1, rows, hc), key=keys[2]).astype(dtype)
    combine = "block_inject_weight" in module
    if combine and rows >= 16 and fused_down_inject:
        _get_down_inject_weight(module.input_mix_weight_down.weight, module.block_inject_weight.weight)

    # Always compare against the real full-width stock chain for ``rows`` (never
    # sliced GEMV chunks): when MLX switches dense projections to tiled GEMM
    # (16+ rows in MLX 0.32.2), it differs from GemvWide and must honestly fail
    # Class A bit-equality for unquantized mixers.
    reference = _stock_read(module, context, x, block, gates, pending)
    if not combine:
        reference = (reference, None, None)
    ref_mixed, ref_written, ref_inject = reference

    from contextlib import nullcontext
    from mtplx.compile_state import compiled_step_body

    probe_ctx = compiled_step_body() if context == COMPILED else nullcontext()
    with probe_ctx, _fused_down_inject_override(fused_down_inject):
        mixed, written, inject = read_rows(
            x.reshape(rows, hcd),
            module.hc_norm.weight,
            module.input_mix_weight_down.weight,
            module.input_mix_weight_up.weight,
            module.block_inject_weight.weight if combine else None,
            block.reshape(rows, width) if pending else None,
            gates.reshape(rows, hc) if pending else None,
            hc=hc,
            eps=float(module.hc_norm.eps),
            sigmoid=sigmoid_table(dtype),
            plain_inject=context == EAGER_PLAIN,
        )
    pairs = [("mixed", ref_mixed.reshape(rows, width), mixed)]
    if combine:
        pairs.append(("inject", ref_inject.reshape(rows, hc), inject))
        if pending:
            pairs.append(("written stream", ref_written.reshape(rows, hcd), written))
    if 2 <= rows < 16 and hc_read_older_gpus.serves(hc, width, lowrank):
        off = [(name, hc_read_older_gpus.disagreement(want, got)) for name, want, got in pairs]
        return next((f"{name} at {rows} rows: {why}" for name, why in off if why), None)
    checks = [mx.array_equal(_bits(want), _bits(got)) for _name, want, got in pairs]
    mx.eval(*checks)
    for (name, _want, _got), same in zip(pairs, checks):
        if not bool(same.item()):
            chain = "compiled stock chain" if context == COMPILED else f"stock chain ({context})"
            return (
                f"{name} differs from the {chain} at {rows} rows "
                f"({'with' if pending else 'without'} a pending write)"
            )
    return None


_Q8_PROBE_REL_RMS_BOUND = 0.025


def _probe_case_q8(
    module: Any,
    pack: tuple,
    rows: int,
    pending: bool,
    seed: int,
    context: str = COMPILED,
) -> Optional[str]:
    """Probe pre-quantized affine 8b/g64 fused read against the stock quantized chain."""

    from mtplx.kernels.hc_verify_read_q8 import (
        _SMALL_MAX_ROWS as _Q8_SMALL_MAX_ROWS,
        hc_final_mix_q8,
        hc_verify_read_q8,
        is_prequantized_q8_g64_linear,
    )

    geom = _prequant_q8_geometry(module)
    if geom is None:
        return "module is not a pre-quantized affine 8b/g64 hyper-connection mixer"
    hc, width, lowrank = geom
    dtype = module.hc_norm.weight.dtype
    hcd = hc * width
    is_wide = int(rows) > _Q8_SMALL_MAX_ROWS
    keys = mx.random.split(mx.random.key(seed), 3)
    if is_wide and width > 8:
        # Include 8 -0.0 columns per stream so signed-zero stream reduction is proved too.
        x = (mx.random.normal((1, rows, hc, width - 8), key=keys[0]) * 1.5).astype(dtype)
        x = mx.concatenate([mx.zeros((1, rows, hc, 8), dtype=dtype) * -1.0, x], axis=-1)
        x = x.reshape(1, rows, hcd)
    else:
        x = (mx.random.normal((1, rows, hcd), key=keys[0]) * 1.5).astype(dtype)
    block = (mx.random.normal((1, rows, width), key=keys[1]) * 1.0).astype(dtype)
    gates = mx.random.uniform(0.0, 2.0, (1, rows, hc), key=keys[2]).astype(dtype)
    combine = "block_inject_weight" in module

    reference = _stock_read(module, context, x, block, gates, pending)
    if not combine:
        reference = (reference, None, None)
    ref_mixed, ref_written, ref_inject = reference

    blk_2d = block.reshape(rows, width) if pending else None
    inj_2d = gates.reshape(rows, hc) if pending else None
    tbl = sigmoid_table(dtype) if is_wide else None
    if combine:
        mixed, written, inject = hc_verify_read_q8(
            x.reshape(rows, hcd),
            module.hc_norm.weight,
            pack,
            hc=hc,
            hidden=width,
            lowrank=lowrank,
            eps=float(module.hc_norm.eps),
            pending_block_out=blk_2d,
            pending_inject=inj_2d,
            sigmoid=tbl,
        )
    else:
        mixed = hc_final_mix_q8(
            x.reshape(rows, hcd),
            module.hc_norm.weight,
            pack,
            hc=hc,
            hidden=width,
            lowrank=lowrank,
            eps=float(module.hc_norm.eps),
            pending_block_out=blk_2d,
            pending_inject=inj_2d,
            sigmoid=tbl,
        )
        written, inject = x.reshape(rows, hcd), None

    pairs: list[tuple[str, mx.array, mx.array]] = [("mixed", ref_mixed.reshape(rows, width), mixed)]
    if combine:
        assert inject is not None
        pairs.append(("inject", ref_inject.reshape(rows, hc), inject))
    wide_exact = (
        is_wide
        and is_prequantized_q8_g64_linear(module.input_mix_weight_down)
        and is_prequantized_q8_g64_linear(module.input_mix_weight_up)
        and (not combine or is_prequantized_q8_g64_linear(module.block_inject_weight))
    )
    if wide_exact:
        exact_pairs = list(pairs)
        if combine and pending:
            exact_pairs.append(("written stream", ref_written.reshape(rows, hcd), written))
        checks = [mx.array_equal(_bits(want), _bits(got)) for _name, want, got in exact_pairs]
        mx.eval(*checks)
        for (name, _want, _got), same in zip(exact_pairs, checks):
            if not bool(same.item()):
                chain = "compiled stock chain" if context == COMPILED else f"stock chain ({context})"
                return (
                    f"prequant 8b/g64 {name} differs from the {chain} at {rows} rows "
                    f"({'with' if pending else 'without'} a pending write)"
                )
        return None
    for name, want, got in pairs:
        wf = want.astype(mx.float32)
        gf = got.astype(mx.float32)
        finite = mx.all(mx.isfinite(gf))
        diff = gf - wf
        rms = mx.sqrt(mx.mean(diff * diff))
        ref_rms = mx.sqrt(mx.mean(wf * wf))
        mx.eval(finite, rms, ref_rms)
        if not bool(finite.item()):
            return f"prequant 8b/g64 {name} produced non-finite values at {rows} rows"
        denom = max(float(ref_rms.item()), 1e-6)
        rel = float(rms.item()) / denom
        if rel > _Q8_PROBE_REL_RMS_BOUND:
            return (
                f"prequant 8b/g64 {name} relative RMS {rel:.4f} exceeds {_Q8_PROBE_REL_RMS_BOUND} "
                f"at {rows} rows ({'with' if pending else 'without'} pending write)"
            )
    if combine and pending:
        same_written = mx.array_equal(_bits(ref_written.reshape(rows, hcd)), _bits(written))
        mx.eval(same_written)
        if not bool(same_written.item()):
            return f"prequant 8b/g64 written stream differs at {rows} rows"
    return None


def _collect_hc_modules(model: Any, extra_models: Iterable[Any] = ()) -> list[Any]:
    modules: list[Any] = []
    seen: set[int] = set()
    for owner in (model, *tuple(extra_models or ())):
        if owner is None:
            continue
        for layer in list(getattr(owner, "layers", ()) or ()):
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                mod = getattr(layer, attr, None)
                if mod is not None and id(mod) not in seen:
                    seen.add(id(mod))
                    modules.append(mod)
        mixer = getattr(owner, "hyper_connection_mixer", None)
        if mixer is not None and id(mixer) not in seen:
            seen.add(id(mixer))
            modules.append(mixer)
    return modules


def install(
    model: Any,
    *,
    rows: Iterable[int] = (4,),
    architecture: Optional[str] = None,
    extra_models: Iterable[Any] = (),
) -> dict:
    """Prove the read on this GPU for each width in ``rows``, then enable it.

    ``model`` is the text model (its ``layers`` and ``hyper_connection_mixer``
    supply the weights the probe reads). Runs at model build, outside any
    ``mx.compile`` trace. Supports both unquantized BF16/FP16 mixers (3-launch
    bit-exact ``GemvWide`` read) and pre-quantized affine ``8b/g64`` mixers
    (2-launch fused ``hc_verify_read_q8`` with zero re-quantization). Any
    difference, build failure or dispatch refusal leaves the read off for the
    process and the stock chain serving.
    """

    reset_state()
    _COUNTS["installs"] += 1
    widths = tuple(sorted({int(r) for r in rows}))
    report: dict[str, Any] = {"rows": widths}

    def _off(reason: str, *, failure: bool = False) -> dict:
        _STATE["disabled_reason"] = reason
        if failure:
            _COUNTS["probe_failures"] += 1
        print(
            "[mtplx] hyper-connection verify read off: "
            f"{reason}; the stock chain serves",
            flush=True,
        )
        report.update(engagement())
        return report

    if not switched_on():
        return _off(f"{ENV}=0")
    if not widths or widths[0] < MIN_ROWS or widths[-1] > MAX_ROWS:
        return _off(f"widths {widths} outside {MIN_ROWS}..{MAX_ROWS}")
    if not mx.metal.is_available():
        return _off("no Metal GPU")

    layers = list(getattr(model, "layers", ()) or ())
    mixer = getattr(model, "hyper_connection_mixer", None)
    if not layers or mixer is None:
        return _off("the model has no hyper-connection layers")
    reader = layers[0].attn_hyper_connection

    # Direct 2-launch path for pre-quantized affine 8b/g64 mixer packs (M1-M5).
    q8_geometry = _prequant_q8_geometry(reader)
    if q8_geometry is not None and _prequant_q8_geometry(mixer) == q8_geometry:
        from mtplx.kernels.hc_verify_read_q8 import (
            _SMALL_MAX_ROWS as _Q8_SMALL_MAX_ROWS,
            hc_verify_q8_requant_enabled,
            hc_verify_q8_supported,
            prepare_q8_verify_pack,
        )

        dtype = reader.hc_norm.weight.dtype
        if dtype not in _SUPPORTED_DTYPES:
            return _off(f"{dtype} pre-quantized 8b/g64 mixers (serve bfloat16 and float16)")
        if not (_prequant_q8_dtypes_match(reader, dtype) and _prequant_q8_dtypes_match(mixer, dtype)):
            return _off("mixed-dtype pre-quantized 8b/g64 hyper-connection weights")
        if not all(hc_verify_q8_supported(*q8_geometry, w, dtype) for w in widths):
            return _off(f"pre-quantized 8b/g64 geometry {q8_geometry} unsupported")
        allow_rq = hc_verify_q8_requant_enabled()
        try:
            reader_pack = getattr(reader, "_q8_verify_pack", None) or prepare_q8_verify_pack(
                reader, allow_requant=allow_rq
            )
            mixer_pack = getattr(mixer, "_q8_verify_pack", None) or prepare_q8_verify_pack(
                mixer, allow_requant=allow_rq
            )
        except Exception as exc:
            return _off(f"{type(exc).__name__}: {exc}", failure=True)
        cases = 0
        if any(w > _Q8_SMALL_MAX_ROWS for w in widths):
            cases += 1
            _COUNTS["probe_cases"] += 1
            try:
                tbl_err = _table_check(dtype)
            except Exception as exc:
                tbl_err = f"{type(exc).__name__}: {exc}"
            if tbl_err is not None:
                return _off(tbl_err, failure=True)
        else:
            # Pre-warm the sigmoid LUT outside any trace so later wide extend() stays trace-safe.
            sigmoid_table(dtype)
        seed = 20260929
        for width in widths:
            for mod, pack, pending in (
                (reader, reader_pack, False),
                (reader, reader_pack, True),
                (mixer, mixer_pack, False),
            ):
                cases += 1
                _COUNTS["probe_cases"] += 1
                seed += 1
                try:
                    reason = _probe_case_q8(mod, pack, width, pending, seed)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                if reason is not None:
                    return _off(reason, failure=True)
        packed_count = 0
        for mod in _collect_hc_modules(model, extra_models):
            if _prequant_q8_geometry(mod) == q8_geometry and _prequant_q8_dtypes_match(mod, dtype):
                if getattr(mod, "_q8_verify_pack", None) is None:
                    if mod is reader:
                        mod._q8_verify_pack = reader_pack
                    elif mod is mixer:
                        mod._q8_verify_pack = mixer_pack
                    else:
                        mod._q8_verify_pack = prepare_q8_verify_pack(mod, allow_requant=allow_rq)
                packed_count += 1
        _STATE.update(
            installed=True,
            prequant_q8=True,
            q8_rows=widths,
            q8_eager_rows={EAGER_VERIFY: (), EAGER_PLAIN: ()},
            disabled_reason=None,
            rows=widths,
            dtype=dtype,
            geometry=q8_geometry,
            sigmoid=_wide_mix_table(q8_geometry, dtype),
        )
        print(
            f"[mtplx] hyper-connection verify read on (pre-quantized 8b/g64, 2 launches): "
            f"rows={widths}, dtype={dtype}, modules={packed_count}, {cases} probe cases verified",
            flush=True,
        )
        report.update(engagement())
        return report

    if architecture is None:
        from mtplx.nax_detect import gpu_architecture

        architecture = gpu_architecture()
    ok, why = device_route(architecture)
    if not ok:
        return _off(why)

    geometry = _module_geometry(reader)
    if geometry is None or _module_geometry(mixer) != geometry:
        return _off("quantized or mismatched hyper-connection mixers")
    if not geometry_supported(*geometry):
        return _off(f"geometry {geometry} outside the kernels' contract")
    dtype = reader.hc_norm.weight.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return _off(f"{dtype} mixers (the kernels serve bfloat16 and float16)")
    if not (_module_dtypes_match(reader, dtype) and _module_dtypes_match(mixer, dtype)):
        return _off("mixed-dtype hyper-connection weights")
    if any(2 <= w <= _GEMV_WIDE_MAX_ROWS for w in widths):
        _source, why = _gemv_template()
        if _source is None:
            return _off(why)

    cases = 1
    _COUNTS["probe_cases"] += 1
    try:
        reason = _table_check(dtype)
    except Exception as exc:  # a build failure or a refused dispatch
        reason = f"{type(exc).__name__}: {exc}"
    if reason is not None:
        return _off(reason, failure=True)

    seed = 20260929
    fused_di_disabled: set[int] = set()
    any_wide_fused = False
    for width in widths:
        try_fused = width >= 16
        width_reason: Optional[str] = None
        for fused_flag in ((True, False) if try_fused else (True,)):
            width_reason = None
            w_seed = seed
            for module, pending in ((reader, False), (reader, True), (mixer, False)):
                cases += 1
                _COUNTS["probe_cases"] += 1
                w_seed += 1
                try:
                    width_reason = _probe_case(
                        module, width, pending, w_seed, fused_down_inject=fused_flag
                    )
                except Exception as exc:  # a build failure or a refused dispatch
                    width_reason = f"{type(exc).__name__}: {exc}"
                if width_reason is not None:
                    break
            if width_reason is None:
                seed = w_seed
                if try_fused:
                    if fused_flag:
                        any_wide_fused = True
                    else:
                        fused_di_disabled.add(width)
                break
        if width_reason is not None:
            return _off(width_reason, failure=True)
    if any_wide_fused:
        _prime_down_inject_weights(model, extra_models)

    _STATE.update(
        installed=True,
        prequant_q8=False,
        q8_rows=None,
        q8_eager_rows=None,
        disabled_reason=None,
        rows=widths,
        dtype=dtype,
        geometry=geometry,
        sigmoid=sigmoid_table(dtype),
        fused_di_disabled=fused_di_disabled,
    )
    print(
        f"[mtplx] hyper-connection verify read on: rows={widths}, dtype={dtype}, "
        f"{cases} probe cases {'within half a 16-bit step of' if hc_read_older_gpus.serves(4, 2048, 256) else 'bit-equal to'} "
        "the compiled stock chain",
        flush=True,
    )
    report.update(engagement())
    return report


def extend(model: Any, rows: Iterable[int], context: str = COMPILED) -> dict:
    """Prove more widths after ``install`` and add the ones that pass.

    For the copy lane's windows when its compiled route is on, and for the
    decode widths (plain decode's one row, every draft depth) in each context
    a read can run in (``CONTEXTS``).  Each width is proved like the installed
    ones (the read against the stock chain of that context on the model's own
    weights, with and without a pending write, and on the final mixer).  A
    width that fails, or lies outside the kernels' range, keeps the stock
    chain at that width in that context; widths already proved are never
    touched.
    """

    asked = tuple(sorted({int(r) for r in rows}))
    report: dict[str, Any] = {"context": context, "asked": asked, "added": [], "declined": {}}
    if not _STATE["installed"]:
        report["declined"] = {width: "the read is not installed" for width in asked}
        return report
    if context not in CONTEXTS:
        raise ValueError(f"unknown context {context!r}")
    layers = list(getattr(model, "layers", ()) or ())
    mixer = getattr(model, "hyper_connection_mixer", None)
    reader = layers[0].attn_hyper_connection
    hc, _width, lowrank = _STATE["geometry"]
    top = (
        _COMPILED_WIDE_GEMV_MAX_ROWS
        if context == COMPILED
        else (1 if context == EAGER_PLAIN else EAGER_MAX_ROWS)
    )
    seed = 20261110 + 1000 * CONTEXTS.index(context)
    q8_wide_table_checked = False
    for width in asked:
        if width in context_rows(context, q8=bool(_STATE["prequant_q8"])):
            continue
        if not MIN_ROWS <= width <= top:
            report["declined"][width] = (
                f"outside {MIN_ROWS}..{top}: the library's wide product is not the parent"
                if context in (COMPILED, EAGER_VERIFY)
                else f"outside {MIN_ROWS}..{top}"
            )
            continue
        reason = None
        if _STATE["prequant_q8"]:
            from mtplx.kernels.hc_verify_read_q8 import (
                _SMALL_MAX_ROWS as _Q8_SMALL_MAX_ROWS,
                hc_verify_q8_requant_enabled,
                prepare_q8_verify_pack,
            )

            if width > _Q8_SMALL_MAX_ROWS and not q8_wide_table_checked:
                _COUNTS["probe_cases"] += 1
                try:
                    reason = _table_check(_STATE["dtype"])
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                if reason is None:
                    q8_wide_table_checked = True
            if reason is None:
                allow_rq = hc_verify_q8_requant_enabled()
                reader_pack = getattr(reader, "_q8_verify_pack", None) or prepare_q8_verify_pack(
                    reader, allow_requant=allow_rq
                )
                mixer_pack = getattr(mixer, "_q8_verify_pack", None) or prepare_q8_verify_pack(
                    mixer, allow_requant=allow_rq
                )
                for module, pack, pending in (
                    (reader, reader_pack, False),
                    (reader, reader_pack, True),
                    (mixer, mixer_pack, False),
                ):
                    _COUNTS["probe_cases"] += 1
                    seed += 1
                    try:
                        reason = _probe_case_q8(module, pack, width, pending, seed, context)
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                    if reason is not None:
                        break
        else:
            if width == 1:
                from mtplx.models.qwen4_exp import _fused_hc_enabled, _fused_hc_v3_enabled

                # The pack's own one-row kernels have Flash-Next's sizes compiled
                # in (mtplx.backends.fences.STREAM_KERNELS); a pack they do not
                # fit has no read of its own at one row, so this one is tried.
                if (_fused_hc_enabled() or _fused_hc_v3_enabled()) and getattr(reader, "_stream_kernels_fit", True):
                    reason = "the pack's own one-row read (MTPLX_FUSED_HC_V3 or MTPLX_FUSED_HC) serves one row"
                elif not one_row_supported(hc, _width, lowrank):
                    reason = f"the one-row kernels do not serve hc {hc}, low rank {lowrank}"
                else:
                    reason = _gemv1_template()[1]
            elif 2 <= width <= _GEMV_WIDE_MAX_ROWS:
                reason = _gemv_template()[1]
            if reason is None:
                try_fused = width >= 16 and width not in (_STATE.get("fused_di_disabled") or ())
                used_fused = False
                for fused_flag in ((True, False) if try_fused else (False,)):
                    reason = None
                    w_seed = seed
                    for module, pending in ((reader, False), (reader, True), (mixer, False)):
                        _COUNTS["probe_cases"] += 1
                        w_seed += 1
                        try:
                            reason = _probe_case(
                                module, width, pending, w_seed, context, fused_down_inject=fused_flag
                            )
                        except Exception as exc:  # a build failure or a refused dispatch
                            reason = f"{type(exc).__name__}: {exc}"
                        if reason is not None:
                            break
                    if reason is None:
                        seed = w_seed
                        used_fused = bool(width >= 16 and fused_flag)
                        if width >= 16 and not fused_flag:
                            _STATE.setdefault("fused_di_disabled", set()).add(width)
                        break
                if reason is None and used_fused:
                    _prime_down_inject_weights(model)
        if reason is None:
            if context == COMPILED:
                _STATE["rows"] = tuple(sorted((*_STATE["rows"], width)))
                if _STATE["prequant_q8"]:
                    _STATE["q8_rows"] = tuple(sorted((*context_rows(COMPILED, q8=True), width)))
            else:
                _STATE["eager_rows"][context] = tuple(sorted((*_STATE["eager_rows"][context], width)))
                if _STATE["prequant_q8"]:
                    q8_eager = dict(_STATE.get("q8_eager_rows") or {EAGER_VERIFY: (), EAGER_PLAIN: ()})
                    q8_eager[context] = tuple(sorted((*context_rows(context, q8=True), width)))
                    _STATE["q8_eager_rows"] = q8_eager
            report["added"].append(width)
        else:
            _COUNTS["probe_failures"] += 1
            report["declined"][width] = reason
    print(
        f"[mtplx] hyper-connection verify read at more widths ({context}): added {report['added']}, "
        f"kept the stock chain for {report['declined']}; rows={context_rows(context)}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# The mixers at one row (launch cut ``hc_mixer_row``, class A)
# ---------------------------------------------------------------------------
#
# A mixer is the read without the inject projection: the trunk's last module
# and the draft head's.  The pack's own one-row read serves the layers' reads
# (they carry the inject rows), not the mixers, so at one row a mixer ran the
# stock chain: ten launches.  The draft head's runs in every draft step, three
# times a round, eagerly, where each launch costs host time; the trunk's runs
# once in a one-row decode forward.  The three kernels above serve a mixer at
# one row.
#
# A mixer's stock chain has no inject gate, so it lowers one way whatever the
# phase: the silu is the fused kernel (``nn.silu`` is a compiled function) and
# the mix gate the standalone sigmoid, eagerly and under ``mx.compile``.  It
# is proved both ways all the same, on each mixer's own weights, before that
# mixer is bound; one that differs either way keeps the stock chain.

MIXER_CUT = "hc_mixer_row"
MIXER_ATTR = "_mtplx_hc_mixer_row"
_MIXER_SCALES = (0.05, 3.0, 40.0)
_MIXER_OPERATOR_READ = "MTPLX_FUSED_HC is set: the operator's own read serves the mixers"
_MIXERS: dict[str, Any] = {"bound": (), "declined": {}, "engaged": 0}


def _mixer_stock(module: Any, x: mx.array, compiled: bool) -> mx.array:
    """The mixer's stock chain on ``x`` (no read is served while it runs)."""

    from mtplx.attention_context import attention_phase

    _PROBING[0] = True
    try:
        if compiled:
            out = mx.compile(lambda s: module(s))(x)
        else:
            with attention_phase("unknown"):  # the phase a draft step runs in
                out = module(x)
        mx.eval(out)
    finally:
        _PROBING[0] = False
    return out


def _mixer_read(module: Any, x: mx.array, sigmoid: mx.array) -> mx.array:
    hcd = int(x.shape[-1])
    mixed, _written, _inject = read_rows(
        x.reshape(1, hcd),
        module.hc_norm.weight,
        module.input_mix_weight_down.weight,
        module.input_mix_weight_up.weight,
        None,
        None,
        None,
        hc=int(module.hc_count),
        eps=float(module.hc_norm.eps),
        sigmoid=sigmoid,
    )
    return mixed.reshape(*x.shape[:-1], hcd // int(module.hc_count))


def _mixer_contract(module: Any) -> Optional[str]:
    """None when ``module`` is a mixer the one-row kernels were written for."""

    if "block_inject_weight" in module:
        return "a read with inject rows is not a mixer"
    geometry = _module_geometry(module)
    if geometry is None:
        return "quantized, biased or replaced projections"
    if not geometry_supported(*geometry) or not one_row_supported(*geometry):
        return f"geometry {geometry} outside the one-row kernels' contract"
    dtype = module.hc_norm.weight.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return f"{dtype} weights (the kernels serve bfloat16 and float16)"
    if not _module_dtypes_match(module, dtype):
        return "mixed-dtype weights"
    return _gemv1_template()[1]


def _mixer_case(module: Any, seed: int, scale: float) -> Optional[str]:
    """The one-row read against the mixer's stock chain, eager and compiled, on its own weights."""

    hc, width, _lowrank = _module_geometry(module)
    dtype = module.hc_norm.weight.dtype
    x = (mx.random.normal((1, 1, hc, width - 8), key=mx.random.key(seed)) * scale).astype(dtype)
    # Eight -0 columns a stream, as in ``_probe_case``: the mean of -0 products is +0.
    x = mx.concatenate([mx.zeros((1, 1, hc, 8), dtype=dtype) * -1.0, x], axis=-1).reshape(1, 1, hc * width)
    got = _mixer_read(module, x, sigmoid_table(dtype))
    mx.eval(got)
    for compiled in (False, True):
        want = _mixer_stock(module, x, compiled)
        same = tuple(want.shape) == tuple(got.shape) and want.dtype == got.dtype
        if not same or not bool(mx.array_equal(_bits(want), _bits(got)).item()):
            return f"the mixed stream differs from the {'compiled' if compiled else 'eager'} stock chain at one row"
    return None


def _mixer_probe() -> Optional[str]:
    """The one-row read against a mixer of Flash-Next's shape with random weights, on this GPU."""

    from mtplx.models.qwen4_exp import GatedResidual, TextArgs, _fused_hc_enabled
    from mtplx.nax_detect import gpu_architecture

    if _fused_hc_enabled():
        return _MIXER_OPERATOR_READ
    ok, why = device_route(gpu_architecture())
    if not ok:
        return why
    _source, why = _gemv1_template()
    if why is not None:
        return why

    for index, dtype in enumerate(_SUPPORTED_DTYPES):
        why = _table_check(dtype)
        if why is not None:
            return why
        mx.random.seed(7100 + index)
        module = GatedResidual(TextArgs(), use_combine=False)
        module.hc_norm.weight = 1.0 + 0.1 * mx.random.normal(module.hc_norm.weight.shape)
        module.set_dtype(dtype)
        mx.eval(module.parameters())
        why = _mixer_contract(module)
        for case, scale in enumerate(_MIXER_SCALES):
            why = why or _mixer_case(module, 7200 + 10 * index + case, scale)
        if why is not None:
            return f"{why} ({dtype})"
    return None


def install_mixers(mixers: dict[str, Any]) -> dict:
    """Bind each mixer whose own weights give its stock chain's bits through the one-row read.

    ``mixers`` maps a name for the log (``trunk``, ``draft head``) to the
    module, or to None when the model has none.  Model build, outside any
    trace.  A mixer that is not bound keeps the stock chain, with the reason
    printed and counted.
    """

    from mtplx.kernels import launch_cuts
    from mtplx.models.qwen4_exp import _fused_hc_enabled

    report: dict[str, Any] = {"cut": MIXER_CUT, "bound": [], "declined": {}}
    for label, module in mixers.items():
        if module is None:
            continue
        if "block_inject_weight" not in module:
            object.__setattr__(module, MIXER_ATTR, None)
        if _fused_hc_enabled():
            why: Optional[str] = _MIXER_OPERATOR_READ
        elif not launch_cuts.serves(MIXER_CUT):
            why = "switch off or probe failed"
        else:
            try:
                why = _mixer_contract(module)
                for case, scale in enumerate(_MIXER_SCALES):
                    why = why or _mixer_case(module, 7300 + case, scale)
            except Exception as exc:  # noqa: BLE001 - a build failure or a refused dispatch keeps the stock chain
                why = f"{type(exc).__name__}: {exc}"
        if why is None:
            # The table is made here, outside any trace, and travels with the module.
            object.__setattr__(module, MIXER_ATTR, sigmoid_table(module.hc_norm.weight.dtype))
            report["bound"].append(label)
        else:
            report["declined"][label] = why
            if launch_cuts.requested(MIXER_CUT):
                launch_cuts.declined(MIXER_CUT, f"install, {label}: {why}")
    _MIXERS.update(bound=tuple(report["bound"]), declined=dict(report["declined"]), engaged=0)
    if report["bound"] or (report["declined"] and launch_cuts.requested(MIXER_CUT)):
        print(
            f"[mtplx] launch cut {MIXER_CUT}: bound at one row (three launches): {report['bound']}; "
            f"kept the stock chain for {report['declined']}",
            flush=True,
        )
    return report


def mixer_row(module: Any, hyper_input: mx.array) -> Optional[mx.array]:
    """A bound mixer's read at one row, or None (every other call: the stock chain)."""

    if "block_inject_weight" in module:
        return None
    table = module.__dict__.get(MIXER_ATTR)
    if table is None or _PROBING[0]:
        return None
    if hyper_input.size != hyper_input.shape[-1]:
        return None  # other widths have their own lanes
    from mtplx.kernels import launch_cuts

    if not launch_cuts.requested(MIXER_CUT):
        return None
    if hyper_input.dtype != table.dtype:
        launch_cuts.declined(MIXER_CUT, "a stream of another element type")
        return None
    _MIXERS["engaged"] += 1
    launch_cuts.engaged(MIXER_CUT)
    if _MIXERS["engaged"] == 1:
        print("[mtplx] stream mixer engaged at one row (three launches)", flush=True)
    return _mixer_read(module, hyper_input, table)


def mixer_engagement() -> dict:
    return {"bound": tuple(_MIXERS["bound"]), "declined": dict(_MIXERS["declined"]), "engaged": int(_MIXERS["engaged"])}


def engagement() -> dict:
    """The read's verdict and counters, for receipts."""

    return {
        "installed": bool(_STATE["installed"]),
        "prequant_q8": bool(_STATE["prequant_q8"]),
        "q8_rows": context_rows(COMPILED, q8=True),
        "q8_eager_rows": {name: context_rows(name, q8=True) for name in (EAGER_VERIFY, EAGER_PLAIN)},
        "disabled_reason": _STATE["disabled_reason"],
        "rows": tuple(_STATE["rows"]),
        "eager_rows": {name: tuple(rows) for name, rows in _STATE["eager_rows"].items()},
        "dtype": str(_STATE["dtype"]) if _STATE["dtype"] is not None else None,
        "geometry": _STATE["geometry"],
        "engaged_rows": tuple(sorted(_ENGAGED_ROWS)),
        "engaged_eager": tuple(sorted(_ENGAGED_EAGER)),
        **dict(_COUNTS),
    }


def reset_state() -> None:
    """Forget the verdict (a new model is being installed)."""

    _STATE.update(
        installed=False,
        prequant_q8=False,
        q8_rows=None,
        q8_eager_rows=None,
        disabled_reason=None,
        rows=(),
        eager_rows={EAGER_VERIFY: (), EAGER_PLAIN: ()},
        dtype=None,
        geometry=None,
        sigmoid=None,
        fused_di_disabled=set(),
    )
    _DOWN_INJECT_CACHE.clear()
    _ENGAGED_ROWS.clear()
    _ENGAGED_EAGER.clear()


def reset_for_tests() -> None:
    reset_state()
    for key in _COUNTS:
        _COUNTS[key] = 0


__all__ = [
    "COMPILED",
    "CONTEXTS",
    "EAGER_PLAIN",
    "EAGER_VERIFY",
    "ENV",
    "ENV_ROW_REUSE",
    "MAX_ROWS",
    "MIN_ROWS",
    "MIXER_ATTR",
    "MIXER_CUT",
    "cached_down_inject_arrays",
    "call_context",
    "context_rows",
    "device_route",
    "engagement",
    "geometry_supported",
    "install",
    "install_mixers",
    "installed_sigmoid",
    "mixer_engagement",
    "mixer_row",
    "note_engaged",
    "read_rows",
    "reset_for_tests",
    "reset_state",
    "row_reuse_enabled",
    "serves",
    "sigmoid_table",
    "switched_on",
    "extend",
]


_register_cuts()
