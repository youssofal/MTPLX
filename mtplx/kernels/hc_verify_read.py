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
step body (the fused elementwise lowering), in bfloat16 or float16, with
unquantized mixers. The wide projection serves single-die GPUs from generation
15 and dual-die GPUs from generation 17. The earlier single-die tiled lowering
is available for explicit qualification with the read switch.
``install`` proves every width it enables on this GPU against the
compiled stock chain with the model's own weights before the first verify
trace; a difference, a build failure or a refused thread count turns the read
off for the process with a printed reason, and the stock chain serves.

Rollback: ``MTPLX_QWEN4_HC_VERIFY_READ=0`` keeps the stock chain everywhere.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any, Iterable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ENV = "MTPLX_QWEN4_HC_VERIFY_READ"

#: Rows the read serves: verify windows. One row keeps its own lanes (the
#: 8-bit v3 read, or the library's one-vector gemv). The library serves these
#: projections with its wide product up to 15 rows (three passes of five
#: vectors) and with a tiled GEMM above, so 15 is where this read's parent
#: ends: the copy lane's 9 and 13 row windows are inside (``extend``), its 17
#: and 25 row windows keep the stock chain.
MIN_ROWS = 1
MAX_ROWS = 15

#: Where a read runs (``launch_cuts.CONTEXTS``).  The kernels are the same in
#: all three; what differs is the inject gate's lowering: fused in a compiled
#: step and in the eager verify forward (``_verify_inject``), the standalone
#: sigmoid (precise ``exp``) in the eager one-row decode forward.  Each
#: context is proved on its own and keeps its own list of widths.
from mtplx.kernels.launch_cuts import (  # noqa: E402 - beside the constants they extend
    COMPILED,
    CONTEXTS,
    EAGER_PLAIN,
    EAGER_VERIFY,
    call_context,
)
_EAGER_PHASE = {EAGER_VERIFY: "decode_verify", EAGER_PLAIN: "ar_decode"}
#: Eager reads are served at decode widths only (prefill chunks keep their own lanes).
EAGER_MAX_ROWS = 8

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
    "disabled_reason": None,
    "rows": (),
    "eager_rows": {EAGER_VERIFY: (), EAGER_PLAIN: ()},
    "dtype": None,
    "geometry": None,
    "sigmoid": None,
    "tiled_routes": {},
}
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
    ("result[v] += acc;", "mtplx_accs[(mtplx_step * k_lanes + k_lane) * vecs_per_tg + v] = acc;"),
    (
        "for (int idx = n_main + k_lane; idx < n_v4; idx += k_lanes) {",
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (mtplx_part != 0) {\n"
        "        return;\n"
        "      }\n"
        "      for (int mtplx_step = 0; mtplx_step < mtplx_steps; mtplx_step++) {\n"
        "        MLX_MTL_PRAGMA_UNROLL\n"
        "        for (int v = 0; v < vecs_per_tg; v++) {\n"
        "          result[v] += mtplx_accs[(mtplx_step * k_lanes + k_lane) * vecs_per_tg + v];\n"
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
    const device T* no_bias = nullptr;
    threadgroup float accs[SPLIT_ACCS];
    if (out < (uint)LOWRANK) {
        GemvWideSplit<T, NV, 32>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(0, out / 4u, 0), uint3(1, DOWN_BLOCKS, 1), out % 4u, lane,
            accs, (int)part, SPLIT_PARTS);
        if (part == 0u && lane == 0u) {
            for (int r = 0; r < ROWS; ++r) {
                const T projected = down_raw[(size_t)r * LOWRANK + out];
                const T scaled = projected / T(HC);
                mix[(size_t)r * LOWRANK + out] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint irow = out - (uint)LOWRANK;
        GemvWideSplit<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(0, irow / 4u, 0), uint3(1, INJECT_BLOCKS, 1), irow % 4u, lane,
            accs, (int)part, SPLIT_PARTS);
        if (part == 0u && lane == 0u) {
            for (int r = 0; r < ROWS; ++r) {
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
    const device T* no_bias = nullptr;
    if (block < DOWN_BLOCKS) {
        if (sg < (uint)(KL_DOWN / 8)) {
            GemvWide<T, NV, KL_DOWN>::run(
                w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
                1.0f, 0.0f, 0, 0, uint3(0, block, 0), uint3(1, DOWN_BLOCKS, 1), sg, lane);
            const int out_row = (int)block * 4 + (32 / KL_DOWN) * (int)sg + (int)lane / KL_DOWN;
            if ((int)lane % KL_DOWN == 0 && out_row < LOWRANK) {
                for (int r = 0; r < ROWS; ++r) {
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
            1.0f, 0.0f, 0, 0, uint3(0, iblock, 0), uint3(1, INJECT_BLOCKS, 1), sg, lane);
        const int out_row = (int)iblock * 4 + (int)sg;
        if (lane == 0 && out_row < HC) {
            for (int r = 0; r < ROWS; ++r) {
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
            const T gate = hc_sigmoid(raw[t * HC + s], sigmoid + 65536);
            const T product = gate * normed[(size_t)t * HCD + (size_t)s * D + c];
            // The small column reduce starts every stream's lane from +0 and
            // then adds the lanes in ascending stream order.
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[(size_t)t * D + c] = total * T(INV_HC);
    }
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
        f"constant constexpr int HC = {hc};\n"
        f"constant constexpr int D = {width};\n"
        f"constant constexpr int HCD = {hc * width};\n"
        f"constant constexpr int LOWRANK = {lowrank};\n"
        f"constant constexpr float NORM_EPS = {_eps_literal(eps)};\n"
        f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        f"constant constexpr uint SIMDGROUPS = {_SIMDGROUPS}u;\n"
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
def _down_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int, inject: bool):
    header = _header(hc, width, lowrank, eps) + _COMMON + _gemv_source() + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {_passes(rows)[1]};\n"
        f"constant constexpr int KL_DOWN = {_k_lanes(rows, lowrank)};\n"
        f"constant constexpr uint DOWN_BLOCKS = {(lowrank + 3) // 4}u;\n"
        f"constant constexpr uint INJECT_BLOCKS = {(hc + 3) // 4}u;\n"
        f"constant constexpr bool INJECT = {'true' if inject else 'false'};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_down_h{hc}_d{width}_l{lowrank}_r{rows}_i{int(inject)}",
        input_names=["normed", "w_down", "w_inject", "sigmoid"],
        output_names=["mix", "inject", "down_raw", "inject_raw"],
        header=header,
        source=_DOWN_SOURCE,
    )


def down_split_parts(hc: int, width: int, lowrank: int, rows: int) -> int:
    """Simdgroups per output row of the split down kernel; 0 when this call keeps the shipped one.

    The split form is written for the library's layout at one pass and 32
    lanes a row (2 to 5 rows), with no leftover chunk and at least two steps
    to share out; the threadgroup stays under the 256-thread ceiling.
    """

    steps = (hc * width // 4) // (32 * 8)
    if (
        _passes(rows)[0] != 1
        or _k_lanes(rows, lowrank) != 32
        or (hc * width) % (4 * 32 * 8) != 0
        or steps < 2
    ):
        return 0
    return next(parts for parts in (5, 8, 7, 6, 4, 3, 2) if parts <= steps)


@lru_cache(maxsize=None)
def _down_split_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int, inject: bool, parts: int):
    source, reason = _gemv_split_template()
    if source is None:
        raise RuntimeError(reason)
    steps = (hc * width // 4) // (32 * 8)
    header = _header(hc, width, lowrank, eps) + _COMMON + source + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {_passes(rows)[1]};\n"
        f"constant constexpr uint DOWN_BLOCKS = {(lowrank + 3) // 4}u;\n"
        f"constant constexpr uint INJECT_BLOCKS = {(hc + 3) // 4}u;\n"
        f"constant constexpr bool INJECT = {'true' if inject else 'false'};\n"
        f"constant constexpr int SPLIT_PARTS = {parts};\n"
        f"constant constexpr int SPLIT_ACCS = {steps * 32 * _passes(rows)[1]};\n"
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
            grid=(32 * parts, lowrank + (hc if has_inject else 0), 1),
            threadgroup=(32 * parts, 1, 1),
            output_shapes=shapes,
            output_dtypes=[dtype] * 4,
        )
    else:
        blocks = (lowrank + 3) // 4 + ((hc + 3) // 4 if has_inject else 0)
        mix, inject_out, _down_raw, _inject_raw = _down_kernel(hc, width, lowrank, float(eps), rows, has_inject)(
            inputs=inputs,
            template=[("T", dtype)],
            grid=(_GEMV_THREADS, blocks, 1),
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
            for rows in (2, 3, 4, 5):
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
        "hyper-connection verify read at the copy lane's widths of 2 to 15 rows (three launches a read instead of the stock chain)",
        lambda: None,
    )
    launch_cuts.register(
        MIXER_CUT,
        "A",
        "stream mixer at one row in three launches instead of ten (the draft head's in every draft step, the trunk's in a one-row forward)",
        _mixer_probe,
    )


@lru_cache(maxsize=None)
def _up_kernel(hc: int, width: int, lowrank: int, eps: float, rows: int):
    header = _header(hc, width, lowrank, eps) + _COMMON + _gemv_source() + (
        f"constant constexpr int ROWS = {rows};\n"
        f"constant constexpr int NV = {_passes(rows)[1]};\n"
        f"constant constexpr int KL_UP = {_k_lanes(rows, hc * width)};\n"
        f"constant constexpr int UP_BLOCKS = {(hc + 3) // 4};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_up_h{hc}_d{width}_l{lowrank}_r{rows}",
        input_names=["mix", "w_up", "normed", "sigmoid"],
        output_names=["mixed", "up_raw"],
        header=header,
        source=_UP_SOURCE,
    )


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

    if rows > 1 and tiled_projections():
        # MLX selects a tiled GEMM for these widths on earlier generations.
        # The pending write and all stream norms still share the first launch.
        from mlx import nn
        from mtplx.models.qwen4_exp import _verify_inject
        from .hc_prefill import mix_streams

        mix = nn.silu((normed @ w_down.T) / hc)
        mixed = mix_streams(mix @ w_up.T, normed, sigmoid[1 << 16:], hc=hc, hidden=width)
        return mixed, written, _verify_inject(normed @ w_inject.T, hc) if has_inject else None

    if rows == 1:
        mixed, inject_out = _one_row_products(
            normed, w_down, w_up, w_inject if has_inject else None, sigmoid,
            hc=hc, eps=float(eps), plain_inject=plain_inject,
        )
        return mixed, written, (inject_out if has_inject else None)
    if plain_inject:
        raise ValueError("the plain inject gate is a one-row lowering")

    from mtplx.kernels import launch_cuts

    split = bool(down_split_parts(hc, width, lowrank, rows)) and launch_cuts.serves("hc_down_split")
    if split:
        launch_cuts.engaged("hc_down_split")
    mix, inject_out = down_projection(
        normed, w_down, w_inject if has_inject else None, sigmoid, hc=hc, eps=float(eps), split=split
    )

    mixed, _up_raw = _up_kernel(hc, width, lowrank, float(eps), rows)(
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
    """The Mac GPU classes with a projection lowering the bit check can try."""

    if not isinstance(architecture, str):
        return False, "unknown GPU architecture"
    match = re.search(r"(\d{2})([a-z])$", architecture.strip().lower())
    if match is None:
        return False, f"unparsed GPU architecture {architecture!r}"
    generation, klass = int(match.group(1)), match.group(2)
    if generation < 13 or klass not in {"g", "s", "d"}:
        return False, f"{architecture}: unsupported Metal GPU class"
    if klass == "d" and generation < 17:
        # Issue 455: dual-die wrong output has no reproducible root cause.
        # A single successful bit comparison cannot rule out an intermittent fault.
        return False, f"{architecture}: the pre-generation-17 dual-die read is unqualified"
    if generation < 15 and os.environ.get(ENV, "").strip().lower() not in {"1", "true", "on", "yes"}:
        return False, f"{architecture}: the tiled read awaits real-pack token and restore parity"
    return True, ""


@lru_cache(maxsize=1)
def tiled_projections() -> bool:
    """Match the installed library's small-matrix reduction on this GPU."""
    from mtplx.nax_detect import gpu_architecture

    arch = gpu_architecture() or ""
    return re.search(r"(13|14)[gsd]$", arch.lower()) is not None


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


def _module_dtypes_match(module: Any, dtype) -> bool:
    weights = [
        module.hc_norm.weight,
        module.input_mix_weight_down.weight,
        module.input_mix_weight_up.weight,
    ]
    if "block_inject_weight" in module:
        weights.append(module.block_inject_weight.weight)
    return all(weight.dtype == dtype for weight in weights)


def context_rows(context: Optional[str]) -> tuple[int, ...]:
    """The widths proved for ``context``."""

    if context == COMPILED:
        return tuple(_STATE["rows"])
    return tuple(_STATE["eager_rows"].get(context, ()))


def serves(module: Any, dtype, rows: int, context: str = COMPILED, *, pending=False) -> bool:
    """True when this read was proved for ``rows`` rows of ``module`` in ``context``.

    Called while a compiled verify body is traced, once per read, and once
    per read of an eager decode forward.
    """

    if _PROBING[0] or not _STATE["installed"] or rows not in context_rows(context):
        return False
    if rows > 1 and _STATE.get("tiled_proofs") is not None:
        key = (rows, context, "block_inject_weight" in module, pending)
        if _STATE["tiled_routes"].get(key, "unpriced") is not None:
            return False
    if dtype != _STATE["dtype"]:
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


def note_engaged(rows: int, context: str = COMPILED) -> None:
    """Counts traced reads; the first per width leaves one log line."""

    from mtplx.kernels import launch_cuts

    launch_cuts.note_width(rows, base=context == COMPILED and rows == 4)
    if context != COMPILED:
        _COUNTS["eager_reads"] += 1
        if (context, rows) not in _ENGAGED_EAGER:
            _ENGAGED_EAGER.add((context, rows))
            where = "eager verify forward" if context == EAGER_VERIFY else "eager decode forward"
            print(
                f"[mtplx] hyper-connection verify read engaged in the {where} "
                f"at {rows} row{'s' if rows != 1 else ''} (3 dispatches per read)",
                flush=True,
            )
        return
    _COUNTS["traces"] += 1
    if rows not in _ENGAGED_ROWS:
        _ENGAGED_ROWS.add(rows)
        print(
            "[mtplx] hyper-connection verify read engaged in a compiled verify "
            f"trace at {rows} rows (3 dispatches per read)",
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


def _probe_case(module: Any, rows: int, pending: bool, seed: int, context: str = COMPILED) -> Optional[str]:
    """Fused read against the stock chain of ``context`` on ``module``'s weights."""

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

    reference = _stock_read(module, context, x, block, gates, pending)
    if not combine:
        reference = (reference, None, None)
    ref_mixed, ref_written, ref_inject = reference

    weights = [module.hc_norm.weight, module.input_mix_weight_down.weight, module.input_mix_weight_up.weight]
    inject_weight = module.block_inject_weight.weight if combine else None
    table = sigmoid_table(dtype)

    def read(x, block, gates):
        return read_rows(x.reshape(rows, hcd), *weights, inject_weight,
                         block.reshape(rows, width) if pending else None,
                         gates.reshape(rows, hc) if pending else None,
                         hc=hc, eps=float(module.hc_norm.eps), sigmoid=table, plain_inject=context == EAGER_PLAIN)

    mixed, written, inject = read(x, block, gates)
    pairs = [("mixed", ref_mixed.reshape(rows, width), mixed)]
    if combine:
        pairs.append(("inject", ref_inject.reshape(rows, hc), inject))
        if pending:
            pairs.append(("written stream", ref_written.reshape(rows, hcd), written))
    checks = [mx.array_equal(_bits(want), _bits(got)) for _name, want, got in pairs]
    mx.eval(*checks)
    for (name, _want, _got), same in zip(pairs, checks):
        if not bool(same.item()):
            chain = "compiled stock chain" if context == COMPILED else f"stock chain ({context})"
            return (
                f"{name} differs from the {chain} at {rows} rows "
                f"({'with' if pending else 'without'} a pending write)"
            )
    if rows > 1 and (proofs := _STATE.get("tiled_proofs")) is not None:
        from mtplx.attention_context import attention_phase
        from .first_use import gpu_minima

        def price(_):
            def stock(x, block, gates):
                return module(x, pending=(block, gates)) if pending else module(x)

            def candidate(x, block, gates):
                mixed, written, inject = read(x, block, gates)
                if not combine:
                    return mixed.reshape(1, rows, width)
                return mixed.reshape(1, rows, width), written.reshape(x.shape), inject.reshape(1, rows, hc)

            pinned = [*weights, table] + ([inject_weight] if combine else [])
            _PROBING[0] = True
            try:
                with attention_phase(_EAGER_PHASE.get(context, "decode_verify")):
                    if context == COMPILED:
                        stock, candidate = mx.compile(stock), mx.compile(candidate)
                    return gpu_minima(stock, candidate, [x, block, gates], pinned=pinned, include_encode=True)
            finally:
                _PROBING[0] = False

        _, why = proofs.decide("hc_read_widths", [hc, width, lowrank, str(dtype), rows, pending, combine, context],
                               lambda: (True, None), race=price)
        # A slow mixer or pending write only declines its own lowering. The
        # other reads at this width have different projections and launch costs.
        from . import launch_cuts
        _STATE["tiled_routes"][rows, context, combine, pending] = why
        launch_cuts.model_verdict("hc_read_widths", why)
    return None


def install(model: Any, *, rows: Iterable[int] = (4,), architecture: Optional[str] = None, proofs=None) -> dict:
    """Prove the read on this GPU for each width in ``rows``, then enable it.

    ``model`` is the text model (its ``layers`` and ``hyper_connection_mixer``
    supply the weights the probe reads). Runs at model build, outside any
    ``mx.compile`` trace. Any difference, build failure or dispatch refusal
    leaves the read off for the process and the stock chain serving.
    """

    reset_state()
    _STATE["tiled_proofs"] = proofs if tiled_projections() else None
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
    if architecture is None:
        from mtplx.nax_detect import gpu_architecture

        architecture = gpu_architecture()
    ok, why = device_route(architecture)
    if not ok:
        return _off(why)

    layers = list(getattr(model, "layers", ()) or ())
    mixer = getattr(model, "hyper_connection_mixer", None)
    if not layers or mixer is None:
        return _off("the model has no hyper-connection layers")
    reader = layers[0].attn_hyper_connection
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
    if not tiled_projections():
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
    for width in widths:
        for module, pending in ((reader, False), (reader, True), (mixer, False)):
            cases += 1
            _COUNTS["probe_cases"] += 1
            seed += 1
            try:
                reason = _probe_case(module, width, pending, seed)
            except Exception as exc:  # a build failure or a refused dispatch
                reason = f"{type(exc).__name__}: {exc}"
            if reason is not None:
                return _off(reason, failure=True)

    _STATE.update(
        installed=True,
        disabled_reason=None,
        rows=widths,
        dtype=dtype,
        geometry=geometry,
        sigmoid=sigmoid_table(dtype),
    )
    print(
        f"[mtplx] hyper-connection verify read on: rows={widths}, dtype={dtype}, "
        f"{cases} probe cases bit-equal to the compiled stock chain",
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
    top = MAX_ROWS if context == COMPILED else (1 if context == EAGER_PLAIN else EAGER_MAX_ROWS)
    seed = 20261110 + 1000 * CONTEXTS.index(context)
    for width in asked:
        if width in context_rows(context):
            continue
        if not MIN_ROWS <= width <= top:
            report["declined"][width] = (
                f"outside {MIN_ROWS}..{top}: the library's wide product is not the parent"
                if context == COMPILED
                else f"outside {MIN_ROWS}..{top}"
            )
            continue
        reason = None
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
        if reason is None:
            for module, pending in ((reader, False), (reader, True), (mixer, False)):
                _COUNTS["probe_cases"] += 1
                seed += 1
                try:
                    reason = _probe_case(module, width, pending, seed, context)
                except Exception as exc:  # a build failure or a refused dispatch
                    reason = f"{type(exc).__name__}: {exc}"
                if reason is not None:
                    break
        if reason is None:
            if context == COMPILED:
                _STATE["rows"] = tuple(sorted((*_STATE["rows"], width)))
            else:
                _STATE["eager_rows"][context] = tuple(sorted((*_STATE["eager_rows"][context], width)))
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
        "disabled_reason": _STATE["disabled_reason"],
        "rows": tuple(_STATE["rows"]),
        "eager_rows": {name: tuple(rows) for name, rows in _STATE["eager_rows"].items()},
        "dtype": str(_STATE["dtype"]) if _STATE["dtype"] is not None else None,
        "geometry": _STATE["geometry"],
        "tiled_routes": [
            {"rows": r, "context": ctx, "inject": combine, "pending": pending, "declined": why}
            for (r, ctx, combine, pending), why in _STATE["tiled_routes"].items()
        ],
        "engaged_rows": tuple(sorted(_ENGAGED_ROWS)),
        "engaged_eager": tuple(sorted(_ENGAGED_EAGER)),
        **dict(_COUNTS),
    }


def reset_state() -> None:
    """Forget the verdict (a new model is being installed)."""

    _STATE.update(
        installed=False,
        tiled_proofs=None,
        tiled_routes={},
        disabled_reason=None,
        rows=(),
        eager_rows={EAGER_VERIFY: (), EAGER_PLAIN: ()},
        dtype=None,
        geometry=None,
        sigmoid=None,
    )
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
    "MAX_ROWS",
    "MIN_ROWS",
    "MIXER_ATTR",
    "MIXER_CUT",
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
    "serves",
    "sigmoid_table",
    "switched_on",
    "extend",
]


_register_cuts()
