"""Inkling 2 Mini expert block (stages D and E of a layer visit) in four launches for a panel.

A visit's tail in RC6 (`model.py` 533-536) is: the MLP norm, the router product, top 8,
the expert input rounding, two gathered quantised products with glue around them, the
combine, the MLP convolution and the residual add: 13 launches, and each verify row
re-reads all eight of its experts. Here the same arithmetic runs in four launches for
1 to 32 rows, and each distinct expert of the panel is read once:

    inputs   RMS norm, bf16 round, router logits, expert input rounding (FP4 / FP8)
    gate_up  top 8 per row, the panel's distinct experts, gate/up product on the native
             codes read in place, capped SwiGLU, per-tile peaks for the down rounding
    down     down-input rounding per (row, expert), down product on the native codes
    combine  outer scale, round, route weight, ordered 8-way sum, MLP convolution with
             the committed tail, 32-bit add with `partial`, cast

Exactness (class A, proven per specialisation by bits against RC6's own statements):
every operation repeats the order of the MLX 0.32.2 kernel RC6 runs there.
  * norm: `rms_single_row` (576 threads of 4 values, fused square-accumulate from zero,
    two levels of `simd_sum`, `precise::rsqrt`, `w * (x * inv)`), then the bf16 cast;
  * router: the one-row `gemv` (bm1 bn8 sm1 sn32 tm4 tn4): blocks of 1024 plus a padded
    tail, per-thread fused multiply-add, shuffle-down tree, then the 8 simdgroup partials
    in order. RC6's 2-8 row projection proves itself against exactly these bits, so the
    logits, and therefore the routing, are identical at every width;
  * top 8, probabilities, input rounding, SwiGLU, combine: RC6's own fused statements
    (`expert_fusion.py`), whose bits RC6 proves against its stock body;
  * products: each (row, expert, output) dot product keeps `gather_qmv`'s lane slices
    (8 values a lane in 256-value blocks for FP4 and FP8 gate-up, 4 a lane in 128-value
    blocks for FP8 down, the half block of FP4 down on lanes 0-15), its statement forms
    (FP4 quads, FP8 one product per value), `scale * accum` then a plain add into the
    lane's sum, and `simd_sum`. Every product of a rounded activation and a code is exact
    in float32, so sharing one decoded weight between the rows that chose its expert
    changes nothing;
  * convolution and residual: `short_conv`'s static form, then one float32 add and a cast.
Row stability holds by construction: no row's arithmetic depends on how many rows a
launch carries.

Kernels are pure: state is read, never written. The caller passes the MLP convolution's
committed tail and gets back the panel's convolution input rows beside the visit output.

Which products serve a width (`products_for`): one row the four launches above; 2 to 8 rows the
panel products (`PANEL`): a route launch writes RC6's routing and a plan of the panel's distinct
experts, then each product threadgroup takes one distinct expert and a tile of output rows and
computes every member pair from the same decoded weights, so each distinct expert is read once
per panel instead of once per pair (a 4-row decode panel names about 19 distinct experts for its
32 pairs). Per pair the arithmetic is MLX's gathered product exactly, so each pair's raw product
is MLX's bit for bit; RC6's SwiGLU and down-input rounding and the combine above are unchanged.
9 to 32 rows take MLX's gathered product with the same glue.
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
import struct
from threading import Lock

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

from mtplx.models.inkling import expert_fusion

_METAL = metal_beside(__file__)

HIDDEN = 2304
MIDDLE = 1152
EXPERTS = 128
TOP_K = 8
MAX_ROWS = 32
TILE_GATE_UP = 128    # w13 rows per gate-up threadgroup (64 mid outputs), 8 simdgroups
TILE_DOWN = 128       # w2 rows per down threadgroup, 8 simdgroups

_lock = Lock()
_routes: dict[str, int] = {}


def _count(name):
    with _lock:
        _routes[name] = _routes.get(name, 0) + 1


def route_counts():
    with _lock:
        return dict(_routes)


# ----------------------------------------------------------------------------------------
# Metal text
# ----------------------------------------------------------------------------------------

_HELPERS = _METAL["_HELPERS"]

# One shared plan: the panel's distinct experts in ascending id, the slot's expert and its
# member rows in ascending row order. Every threadgroup computes it from the same data.
_PLAN = _METAL["_PLAN"]

INPUTS = _METAL["INPUTS"]

# The inputs launch for a panel, the router read once: threadgroup j owns router rows 4j .. 4j+3 for
# every row of the panel (INPUTS gives each row its own 32 threadgroups, so a W-row panel read the
# 1.2 MB router W times, and its threadgroups held a whole normed row each). A thread keeps its
# router values in registers and computes, per panel row, the twelve normed values its router
# columns need (the same statement as INPUTS: the weight times the input times the inverse root
# mean square, rounded to the stream's type); the sums of squares, the router sums and the
# rounding of each value are INPUTS's, in the same order, on the same lanes. The row peak is the
# maximum of |normed| over all 2,304 values, taken here over the threads' router columns (the same
# set: max is exact), with INPUTS's NaN rule.
INPUTS_ROWS = _METAL["INPUTS_ROWS"]

GATE_UP = _METAL["GATE_UP"] + _PLAN + _METAL["GATE_UP.2"]

DOWN = """
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#define PAIR_EXPERT(i) experts_in[(i)]
""" + _PLAN + _METAL["DOWN"]

COMBINE = _METAL["COMBINE"]


# The combine for a panel, rows side by side: a threadgroup owns COLS columns of every row; a thread
# makes its (row, column)'s routed value (COMBINE's ordered 8-way sum, the same statements), shares
# it, then takes the convolution over positions r-3 .. r from its neighbours' routed values (the
# committed tail before row 0), as COMBINE does walking the rows. COMBINE gave one thread all rows
# of its column: 36 threadgroups whatever the width.
COMBINE_ROWS = _METAL["COMBINE_ROWS"]


def _rewrite_once(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError(f"expected one {old!r} in the kernel text")
        text = text.replace(old, new)
    return text


#: Several streams' panels side by side (``fast.shared``): COMBINE_ROWS with each row's convolution taking its
#: three earlier inputs from its own stream's panel rows or, before them, its own stream's committed tail
#: (``seg``: a row's stream in the high half, its place in its stream's panel in the low half; the tails stacked
#: ``(S * 3, 2304)``). The same statements on the same values, so each row's bits are its stream's alone.
COMBINE_ROWS_STREAMS = _rewrite_once(COMBINE_ROWS, [
    ("""    float h[3];
    for (int d = 0; d < 3; ++d) {
        const int pr = int(r) - 3 + d;
        h[d] = pr >= 0 ? xrow[uint(pr) * COLS + cl] : tail[uint(3 + pr) * tail_strides[0] + c * tail_strides[1]];
    }""",
     """    float h[3];
    const uint seg_word = seg[r];
    const int seg_row = int(seg_word & 0xFFFFu);
    const uint seg_tail = (seg_word >> 16) * 3u;
    for (int d = 0; d < 3; ++d) {
        const int back = seg_row - 3 + d;
        h[d] = back >= 0 ? xrow[uint(int(r) - 3 + d) * COLS + cl]
                         : tail[(seg_tail + uint(3 + back)) * tail_strides[0] + c * tail_strides[1]];
    }"""),
])


# Panels of 2 to 8 rows: each distinct expert of the panel read once. A route launch writes
# RC6's routing and a plan (distinct experts ascending; each one's member rows and pairs in row
# order); each product threadgroup takes one (distinct expert, tile of output rows) and computes
# every member from the same decoded weights. Per (pair, output) the arithmetic is MLX 0.32.2's
# gathered product exactly (`fp_qmv_impl` / `fp_qmv_fast_impl` lane slices, statement forms,
# simd_sum), so each pair's raw product equals the gathered product's bit for bit; codes are
# decoded straight into half bit patterns (two codes a half2), the values the byte tables hold.
PLAN_STRIDE = 18   # per slot: expert, members, member rows[8], member pairs[8]
PANEL_ROWS = 8     # widest panel the plan describes (an expert has at most one member a row)
#: The plan of a wide panel (9 to MAX_ROWS rows, a copy round's verify): the same slots with room
#: for MAX_ROWS members, member rows at 2 and member pairs at WIDE_PAIRS_AT.
WIDE_PAIRS_AT = 2 + MAX_ROWS
PLAN_STRIDE_WIDE = 2 + 2 * MAX_ROWS

ROUTE_PLAN = _METAL["ROUTE_PLAN"]

# A wide panel's plan: the same launch, each slot's member pairs at WIDE_PAIRS_AT (an expert may
# have a member in every one of up to MAX_ROWS rows). The 2-8 row plan's text stays as it is.
ROUTE_PLAN_WIDE = ROUTE_PLAN.replace("plan[base + 10 + before] = p;", "plan[base + PAIRS_AT + before] = p;")
assert ROUTE_PLAN_WIDE.count("PAIRS_AT") == 1

PANEL = _METAL["PANEL"]

# A wide panel (9 to MAX_ROWS rows): the same products over the wide plan, whose member pairs sit
# at PAIRS_AT (XSEL is 2 for gate-up, member rows, and PAIRS_AT for down, member pairs). Each
# member's arithmetic is the same statement sequence whatever the member count, so every pair's
# raw product is MLX's gathered product bit for bit, as for 2 to 8 rows.
PANEL_WIDE = PANEL.replace("const uint pair = ps[10 + m0 + m];", "const uint pair = ps[PAIRS_AT + m0 + m];")
assert PANEL_WIDE.count("PAIRS_AT") == 1

# Prompt chunks: the same products for pairs sorted by expert (the stock body's sort). The
# threadgroup of expert e finds its members, a contiguous run of the sorted pairs, by binary
# search, and writes each member's raw product at its sorted position.
PANEL_PROMPT = (PANEL
                .replace("""    if (slot >= plan[0]) return;
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];""", """    const uint e = slot;
    uint lo = 0;
    for (uint a = 0, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] < e) a = mid + 1; else z = mid;
        lo = a;
    }
    uint hi = lo;
    for (uint a = lo, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] <= e) a = mid + 1; else z = mid;
        hi = a;
    }
    if (hi == lo) return;
    const uint M = hi - lo;""")
                .replace("ps[XSEL + m0 + m] * K", "sorted_rows[lo + m0 + m] * K")
                .replace("const uint pair = ps[10 + m0 + m];", "const uint pair = lo + m0 + m;"))
assert PANEL_PROMPT.count("sorted_rows[lo + m0 + m]") == 2 and "ps[" not in PANEL_PROMPT

# Prompt chunks name about 32 pairs an expert. Here the loop runs blocks outside rows: each
# block's inputs of a chunk of MC members sit in registers while every row of the simdgroup is
# decoded once and applied to all of them, so an input slice is loaded once for RPS rows.
PANEL_PROMPT2 = _METAL["PANEL_PROMPT2"]

# Per (product, fp4): K, words a row, scale bytes a row, values a lane, words a lane, blocks,
# lanes per scale byte, and the power of two the decoded codes leave out (MLX's dispatch:
# gate-up NVFP4 and both MXFP8 down use `fp_qmv_impl`, gate-up MXFP8 `fp_qmv_fast_impl`).
PANEL_GEOMETRY = {
    ("gu", True): dict(K=2304, CW=288, SW=144, NV=8, WPL=1, NBLK=9, SPL=2, POW="16384.0f"),
    ("gu", False): dict(K=2304, CW=576, SW=72, NV=8, WPL=2, NBLK=9, SPL=4, POW="256.0f"),
    ("dn", True): dict(K=1152, CW=144, SW=72, NV=8, WPL=1, NBLK=5, SPL=2, POW="16384.0f"),
    ("dn", False): dict(K=1152, CW=288, SW=36, NV=4, WPL=1, NBLK=9, SPL=8, POW="256.0f"),
}

def _header(extra=""):
    return expert_fusion.HEADER + "constexpr constant int THREADS = 384;\n" + _HELPERS + extra


@lru_cache(maxsize=None)
def _divisor_bits(size=4):
    return struct.unpack("<I", struct.pack("<f", math.sqrt(size + 1)))[0]


@lru_cache(maxsize=None)
def _kernel(stage, fp4, defines=()):
    """One kernel object per (stage, format, compile-time switches)."""
    fp4_only = lambda *names: list(names) if fp4 else []
    inputs, outputs, body, contiguous = {
        "inputs": (["source", "norm_w", "router", "consts"], ["logits", "values", *fp4_only("outer")], INPUTS, True),
        "inputs_rows": (["source", "norm_w", "router", "consts"], ["logits", "values", *fp4_only("outer")],
                        INPUTS_ROWS, True),
        "gate_up": (
            ["logits", "bias", "rconsts", "values", *fp4_only("row_outer"), "codes", "scales", *fp4_only("expert_outer")],
            ["h", "peaks", "experts_out", "prob_out"], GATE_UP, True,
        ),
        "down": (
            ["experts_in", "h", "peaks", "codes", "scales"],
            ["raw", *fp4_only("mid_outer")], DOWN, True,
        ),
        "combine": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial"],
            ["out", "rows"], COMBINE, False,
        ),
        "combine_rows": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial"],
            ["out", "rows"], COMBINE_ROWS, False,
        ),
        "combine_rows_streams": (
            ["raw", *fp4_only("mid_outer"), "experts", "prob", *fp4_only("expert_outer"), "conv_w", "tail", "partial",
             "seg"],
            ["out", "rows"], COMBINE_ROWS_STREAMS, False,
        ),
    }[stage]
    extra = f"#define FP4 {int(fp4)}\n" + "".join(f"#define {k} {v}\n" for k, v in defines)
    tag = "_".join(f"{k.lower()}{v}" for k, v in defines)
    name = f"mtplx_inkling_l3_{stage}_{'nvfp4' if fp4 else 'mxfp8'}" + (f"_{tag}" if tag else "")
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs, source=body,
        header=_header(extra), ensure_row_contiguous=contiguous,
    )


@lru_cache(maxsize=None)
def _caps(gate_cap, up_cap):
    """The SwiGLU caps as MLX's compiler writes them, computed once per value (one host read each)."""
    return (("GATE_CAP", expert_fusion.mlx_literal(gate_cap)), ("UP_CAP", expert_fusion.mlx_literal(up_cap)))


@lru_cache(maxsize=None)
def _consts(eps):
    return mx.array([eps], mx.float32)


@lru_cache(maxsize=None)
def _route_consts(scale):
    return mx.array([scale, 1e-20], mx.float32)


#: The stream types the block serves: bf16, and float16 on the FP16 packs (M1 and M2 Macs). Its kernels
#: round to the stream's type wherever RC6 casts to it (`.astype(x.dtype)`), in no other place.
STREAM_TYPES = (mx.bfloat16, mx.float16)


def unserved(block, rows, dtype=mx.bfloat16):
    """Why the fast path cannot serve this visit, or None. `dtype` is the visit's stream type."""
    if os.environ.get("MTPLX_INKLING_FAST_EXPERTS", "on").lower() in {"0", "off", "stock"}:
        return "disabled"
    if dtype not in STREAM_TYPES:
        return "dtype"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if not 1 <= rows <= MAX_ROWS:
        return "rows"
    gu, dn = block.gate_up, block.down
    if gu.mode not in {"nvfp4", "mxfp8"} or gu.mode != dn.mode:
        return "format"
    if gu.affine is not None or dn.affine is not None:
        return "affine_experts"
    if block.router.shape != (EXPERTS, HIDDEN) or block.router.dtype != mx.float32 or block.count != TOP_K:
        return "geometry"
    fp4 = gu.mode == "nvfp4"
    cw13, cw2 = (HIDDEN // 8, MIDDLE // 8) if fp4 else (HIDDEN // 4, MIDDLE // 4)
    if gu.codes.shape != (EXPERTS, 2 * MIDDLE, cw13) or dn.codes.shape != (EXPERTS, HIDDEN, cw2):
        return "geometry"
    return None


def _member_chunk(rows):
    return 1 if rows == 1 else 2 if rows <= 2 else 4


DEFAULT_TILES = {"gu_tile": TILE_GATE_UP, "gu_s": 8, "gu_r": 8, "dn_tile": TILE_DOWN, "dn_s": 8, "dn_r": 8}


def _mlx_products(block, fp4, rows, logits, values, outer, dtype=mx.bfloat16):
    """RC6's route kernel, MLX's gathered quantised products and RC6's SwiGLU kernel (4 launches)."""
    pairs = rows * block.count
    bits, group = (4, 16) if fp4 else (8, 32)
    experts, row_ids, prob = expert_fusion.route(logits, block.bias, block.count, block.scale, "fused")
    raw13 = mx.gather_qmm(values.reshape(rows, 1, HIDDEN), block.gate_up.codes, scales=block.gate_up.scales,
                          lhs_indices=row_ids, rhs_indices=experts, group_size=group, bits=bits,
                          mode=block.gate_up.mode)
    mid, *mid_outer = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13.reshape(pairs, 2 * MIDDLE), *([outer, block.gate_up.outer] if fp4 else []), experts, row_ids],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1), threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float32] * (2 if fp4 else 1),
    )
    raw2 = mx.gather_qmm(mid, block.down.codes, scales=block.down.scales, lhs_indices=expert_fusion._pair_ids(pairs),
                         rhs_indices=experts, group_size=group, bits=bits, mode=block.down.mode)
    return raw2.reshape(pairs, HIDDEN), (mid_outer[0] if fp4 else None), experts, prob


# Threadgroup layout of the panel products per (product, fp4): S simdgroups, RPS output rows a
# simdgroup, R rows a step, MC members a pass, FOLD the scale times the codes' left-out power of
# two (one multiply fewer a product; the same real product, rounded once). Measured on real
# routing, cold weights (lanes/l2/xbench-*.json).
PANEL_LAYOUT = {
    ("gu", True): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("dn", True): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("gu", False): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
    ("dn", False): dict(S=4, RPS=2, R=2, MC=4, FOLD=1),
}


@lru_cache(maxsize=1)
def _nvfp4_lut_default() -> bool:
    """Auto-detect NVFP4 TG byte LUT default by Apple GPU generation (cached once).

    The 256-entry threadgroup LUT (1 KB TG + barrier) wins +10-15% on M1/M2
    (``applegpu_g13*`` / ``g14*``), and hurts occupancy on M3/M4/M5 (``g15+``)
    where live M5 Max profiles proved LUT=0 beats LUT=1 across every panel width.
    Unknown/CPU defaults OFF.
    """
    try:
        from .prompt_flash import gpu_generation

        gen = int(gpu_generation())
    except Exception:
        gen = 0
    return 1 <= gen <= 14


def _nvfp4_lut_enabled() -> bool:
    """Exact 256-entry threadgroup NVFP4 byte LUT (1 KB TG mem, bit-identical to l3_e2m1x8).

    Auto-enabled on M1/M2 (``1 <= gen <= 14``) and disabled on M3+ (``gen >= 15``) and
    unknown/CPU when ``MTPLX_INKLING_EXPERT_NVFP4_LUT`` is unset; explicit ``1``/``0``
    overrides for testing.
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_NVFP4_LUT")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in ("0", "off", "false", "no"):
            return False
        if val in ("1", "on", "true", "yes"):
            return True
    return _nvfp4_lut_default()


_nvfp4_lut_enabled.cache_clear = _nvfp4_lut_default.cache_clear  # type: ignore[attr-defined]


def moe_indirect_enabled():
    """Metal indirect dispatch for MoE panel products (zero wasted threadgroups for unused
    experts, fusing ROUTE_PLAN into Launch 1). OFF by default (measured -5.5% vs direct
    dispatch on M5 Max in 10-arm bisect); ``MTPLX_INKLING_MOE_INDIRECT=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_MOE_INDIRECT", "0").strip().lower() in ("1", "on", "true", "yes")


def moe_fused_swiglu_enabled():
    """Fused SwiGLU epilogue inside PANEL gate_up + inline activation quantization inside PANEL
    down. OFF by default (measured -40.5% regression on M5 Max due to redundant per-tile
    re-quantization and register pressure); ``MTPLX_INKLING_MOE_FUSED_SWIGLU=1`` opts in."""
    return os.environ.get("MTPLX_INKLING_MOE_FUSED_SWIGLU", "0").strip().lower() in ("1", "on", "true", "yes")


# ----------------------------------------------------------------------------------------
# 4-Launch Indirect MoE Collapse (W = 2..32):
#   1. INPUTS_ROUTE_PLAN: norm + router GEMV (32 TGs) + atomic finish -> top-8 route +
#      expert plan + 12-byte indirect dispatch descriptors (grid_gu, grid_dn)
#   2. PANEL_GU_SWIGLU  : indirect-dispatched gate_up + exact SwiGLU epilogue -> h + FP4 peaks
#   3. PANEL_DN_QUANT   : indirect-dispatched FP4 mid_outer + TG quantize + down -> raw2
#   4. COMBINE_ROWS     : combine + short_conv + residual add
# ----------------------------------------------------------------------------------------

PANEL_GU_SWIGLU = _METAL["PANEL_GU_SWIGLU"]

PANEL_DN_QUANT = _METAL["PANEL_DN_QUANT"]

# Indirect-dispatched copy of PANEL (for MTPLX_INKLING_MOE_FUSED_SWIGLU=0 + INDIRECT=1 A/B).
PANEL_INDIRECT = PANEL.replace("if (slot >= plan[0]) return;", "if (slot >= indirect_grid[1]) return;")
PANEL_INDIRECT_WIDE = PANEL_WIDE.replace("if (slot >= plan[0]) return;", "if (slot >= indirect_grid[1]) return;")


def _dtype_c(dtype):
    return "bfloat16_t" if dtype == mx.bfloat16 else "half"


@lru_cache(maxsize=None)
def _inputs_route_plan_source(fp4, dtype_c, rows, wide, n_tiles_gu, n_tiles_dn, half_values):
    """Build complete MSL kernel source for Launch 1: norm + router GEMV (32 TGs) + atomic
    finish -> top-8 route + expert plan + 12-byte indirect dispatch descriptors."""
    plan_stride = PLAN_STRIDE_WIDE if wide else PLAN_STRIDE
    pairs_at = WIDE_PAIRS_AT if wide else 10
    xout_t = "half" if half_values else "float"
    kname = (
        f"custom_kernel_mtplx_inkling_l3_inputs_route_plan_"
        f"{'nvfp4' if fp4 else 'mxfp8'}_{dtype_c}_w{rows}_"
        f"{'xh' if half_values else 'xf'}_gu{n_tiles_gu}_dn{n_tiles_dn}"
    )
    outer_arg = "device float* outer [[buffer(13)]],\n" if fp4 else ""
    seed_slot = 14 if fp4 else 13
    done_slot = 15 if fp4 else 14
    route_body = ROUTE_PLAN_WIDE if wide else ROUTE_PLAN
    route_body = (
        route_body
        .replace(
            "    const uint tid = thread_position_in_threadgroup.x;\n"
            "    const uint lane = thread_index_in_simdgroup;\n"
            "    const uint sg = simdgroup_index_in_threadgroup;\n"
            "    threadgroup uint pe[W * 8];\n"
            "    threadgroup uint used[128];\n"
            "    threadgroup uint slot_of[128];\n",
            "    const uint tid = t;\n",
        )
        .replace(
            "        if (lane == 0) plan[0] = total;\n",
            "        if (lane == 0) {\n"
            "            plan[0] = total;\n"
            "            grid_gu[0] = uint(NTILES_GU);\n"
            "            grid_gu[1] = total;\n"
            "            grid_gu[2] = 1u;\n"
            "            grid_dn[0] = uint(NTILES_DN);\n"
            "            grid_dn[1] = total;\n"
            "            grid_dn[2] = 1u;\n"
            "        }\n",
        )
    )
    defines = (
        f"#include <metal_stdlib>\n"
        f"#include <metal_atomic>\n"
        f"using namespace metal;\n"
        f"typedef bfloat bfloat16_t;\n"
        f"typedef {dtype_c} T;\n"
        f"#define FP4 {int(fp4)}\n"
        f"#define W {int(rows)}\n"
        f"#define PLAN_STRIDE {int(plan_stride)}\n"
        f"#define PAIRS_AT {int(pairs_at)}\n"
        f"#define NTILES_GU {int(n_tiles_gu)}\n"
        f"#define NTILES_DN {int(n_tiles_dn)}\n"
    )
    src = (
        defines
        + _header("")
        + f"""
kernel void {kname}(
    const device float* source [[buffer(0)]],
    const device T* norm_w [[buffer(1)]],
    const device float* router [[buffer(2)]],
    const device float* consts [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    const device float* rconsts [[buffer(5)]],
    device float* logits [[buffer(6)]],
    device {xout_t}* values [[buffer(7)]],
    device uint* experts [[buffer(8)]],
    device float* prob [[buffer(9)]],
    device uint* plan [[buffer(10)]],
    device uint* grid_gu [[buffer(11)]],
    device uint* grid_dn [[buffer(12)]],
    {outer_arg}const device uint* done_seed [[buffer({seed_slot})]],
    device atomic_uint* done [[buffer({done_slot})]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
    threadgroup uint pe[W * 8];
    threadgroup uint used[128];
    threadgroup uint slot_of[128];
    threadgroup uint is_last_tg[1];
"""
        + INPUTS_ROWS
        + _METAL["_inputs_route_plan_source.src"]
        + route_body
        + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        atomic_store_explicit(&done[0], 0u, memory_order_relaxed);
    }
}
"""
    )
    return kname, src


def _register_indirect(name, group):
    from mtplx.engine.builder import register_indirect_grid

    register_indirect_grid(name, 0, group)


@lru_cache(maxsize=None)
def _panel_gu_swiglu_kernel(fp4, fold, s_val, wide=False, xh=False, lut=True, indirect=True, caps=()):
    g = PANEL_GEOMETRY[("gu", fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    fp4_only = lambda *names: list(names) if fp4 else []
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"], "K": g["K"], "POW": g["POW"],
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "PAIRS_AT": pairs_at,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "XH": int(bool(xh and fp4)), "LUT": use_lut, "INDIRECT": int(bool(indirect)),
    }
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    extra += "".join(f"#define {k} {v}\n" for k, v in caps)
    cap_tag = "_".join(f"{k.lower()}{str(v).replace('.', 'p')}" for k, v in caps)
    name = (
        f"mtplx_inkling_panel_gu_swiglu_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "")
        + ("_xh" if xh and fp4 else "")
        + ("_lut" if use_lut else "")
        + ("_ind" if indirect else "")
        + (f"_{cap_tag}" if cap_tag else "")
    )
    if indirect:
        _register_indirect(name, (32 * int(s_val), 1, 1))
    inputs = (["indirect_grid"] if indirect else []) + [
        "plan", "xin", "codes", "scales", *fp4_only("row_outer", "expert_outer")
    ]
    outputs = ["h", *fp4_only("peaks")]
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs,
        source=PANEL_GU_SWIGLU, header=_header(extra), ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _panel_dn_quant_kernel(fp4, fold, s_val, wide=False, lut=True, indirect=True):
    g = PANEL_GEOMETRY[("dn", fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    fp4_only = lambda *names: list(names) if fp4 else []
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "HALF_LAST": int(fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
        "K": g["K"], "POW": g["POW"],
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "PAIRS_AT": pairs_at,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "LUT": use_lut, "INDIRECT": int(bool(indirect)),
    }
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (
        f"mtplx_inkling_panel_dn_quant_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "")
        + ("_lut" if use_lut else "")
        + ("_ind" if indirect else "")
    )
    if indirect:
        _register_indirect(name, (32 * int(s_val), 1, 1))
    inputs = (["indirect_grid"] if indirect else []) + ["plan", "h", *fp4_only("peaks"), "codes", "scales"]
    outputs = ["raw", *fp4_only("mid_outer")]
    return launch_limits.kernel(
        name=name, input_names=inputs, output_names=outputs,
        source=PANEL_DN_QUANT, header=_header(extra), ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _panel_indirect_kernel(product, fp4, fold, s_val, wide=False, xh=False, lut=True):
    g = PANEL_GEOMETRY[(product, fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    defines = {
        "FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
        "HALF_LAST": int(product == "dn" and fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
        "K": g["K"], "POW": g["POW"], "XSEL": 2 if product == "gu" else pairs_at,
        "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
        "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"),
        "XH": int(bool(xh and fp4)), "LUT": use_lut,
    }
    if wide:
        defines["PAIRS_AT"] = pairs_at
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (
        f"mtplx_inkling_panel_ind_{product}_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}_s{int(s_val)}"
        + ("_wide" if wide else "") + ("_xh" if xh and fp4 else "") + ("_lut" if use_lut else "")
    )
    _register_indirect(name, (32 * int(s_val), 1, 1))
    return launch_limits.kernel(
        name=name, input_names=["indirect_grid", "plan", "xin", "codes", "scales"], output_names=["raw"],
        source=PANEL_INDIRECT_WIDE if wide else PANEL_INDIRECT, header=_header(extra), ensure_row_contiguous=True,
    )


def _native_launch_atomic():
    from mtplx.engine import runtime as engine_runtime

    if not engine_runtime.available():
        return None
    return engine_runtime.native_module().launch_atomic


def _collapsed_panel_visit(block, norm_weight, src, fp4, rows, eps, layouts, dtype):
    """Run Stage E Launches 1..3 in 3 launches (4 total with combine) when fused SwiGLU is on,
    using atomic inputs+route_plan + Metal indirect dispatch for gate_up and down."""
    use_ind = moe_indirect_enabled()
    use_fused = moe_fused_swiglu_enabled()
    launch_atomic = _native_launch_atomic()
    if launch_atomic is None or (not use_ind and not use_fused):
        return None
    lay = layouts or {}
    gu_lay = lay.get("gu") or PANEL_LAYOUT[("gu", fp4)]
    dn_lay = lay.get("dn") or PANEL_LAYOUT[("dn", fp4)]
    if use_fused and (gu_lay["R"] % 2 != 0 or dn_lay["MC"] > 4):
        use_fused = False
        if not use_ind:
            return None
    tgr_gu = gu_lay["S"] * gu_lay["RPS"]
    tgr_dn = dn_lay["S"] * dn_lay["RPS"]
    ntiles_gu = HIDDEN // tgr_gu
    ntiles_dn = HIDDEN // tgr_dn
    pairs = rows * block.count
    wide = rows > PANEL_ROWS
    half_values = fp4 and HALF_ACTIVATIONS
    plan_len = 1 + EXPERTS * (PLAN_STRIDE_WIDE if wide else PLAN_STRIDE)
    kname, ksrc = _inputs_route_plan_source(
        fp4, _dtype_c(dtype), rows, wide, ntiles_gu, ntiles_dn, half_values
    )
    out_shapes = [(rows, EXPERTS), (rows, HIDDEN), (pairs,), (pairs,), (plan_len,), (3,), (3,)]
    out_dtypes = [mx.float32, mx.float16 if half_values else mx.float32,
                  mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32]
    if fp4:
        out_shapes.append((rows,))
        out_dtypes.append(mx.float32)
    outs = launch_atomic(
        kname,
        ksrc,
        [src, norm_weight, block.router, _consts(float(eps)), block.bias, _route_consts(float(block.scale))],
        out_shapes,
        out_dtypes,
        [],
        2,  # done[0] atomic counter + done_seed[1] untouched zero sentinel
        (32, 1, 1),
        (256, 1, 1),
        False,
        False,
    )
    logits, values, experts, prob, plan, grid_gu, grid_dn = outs[:7]
    outer = outs[7] if fp4 else None
    slots = min(TOP_K * rows, EXPERTS)
    lut = _nvfp4_lut_enabled()
    if use_fused:
        caps = _caps(float(block.gate_cap), float(block.up_cap))
        gu_kern = _panel_gu_swiglu_kernel(
            fp4, gu_lay.get("FOLD", 1), gu_lay["S"], wide=wide, xh=half_values,
            lut=lut, indirect=use_ind, caps=caps,
        )
        gu_in = ([grid_gu] if use_ind else []) + [
            plan, values, block.gate_up.codes, block.gate_up.scales,
            *([outer, block.gate_up.outer] if fp4 else []),
        ]
        gu_outs = gu_kern(
            inputs=gu_in,
            template=[
                ("T", dtype), ("S", gu_lay["S"]), ("RPS", gu_lay["RPS"]),
                ("R", gu_lay["R"]), ("MC", gu_lay["MC"]), ("NTILE", ntiles_gu),
            ],
            grid=(ntiles_gu * 32 * gu_lay["S"], slots, 1),
            threadgroup=(32 * gu_lay["S"], 1, 1),
            output_shapes=[(pairs, MIDDLE), *([(pairs, ntiles_gu)] if fp4 else [])],
            output_dtypes=[dtype, *([mx.float32] if fp4 else [])],
        )
        h_mid = gu_outs[0]
        peaks = gu_outs[1] if fp4 else None
        dn_kern = _panel_dn_quant_kernel(
            fp4, dn_lay.get("FOLD", 1), dn_lay["S"], wide=wide, lut=lut, indirect=use_ind,
        )
        dn_in = ([grid_dn] if use_ind else []) + [
            plan, h_mid, *([peaks] if fp4 else []), block.down.codes, block.down.scales,
        ]
        dn_outs = dn_kern(
            inputs=dn_in,
            template=[
                ("T", dtype), ("S", dn_lay["S"]), ("RPS", dn_lay["RPS"]),
                ("R", dn_lay["R"]), ("MC", dn_lay["MC"]), ("NTILE13", ntiles_gu),
            ],
            grid=(ntiles_dn * 32 * dn_lay["S"], slots, 1),
            threadgroup=(32 * dn_lay["S"], 1, 1),
            output_shapes=[(pairs, HIDDEN), *([(pairs,)] if fp4 else [])],
            output_dtypes=[mx.float32] * (2 if fp4 else 1),
        )
        raw2 = dn_outs[0]
        mid_outer = dn_outs[1] if fp4 else None
        _count("panel.4launch_indirect" if use_ind else "panel.4launch_direct")
        return logits, values, ([outer] if fp4 else []), raw2, mid_outer, experts, prob, h_mid, peaks

    # Indirect dispatch with separate SwiGLU (MTPLX_INKLING_MOE_FUSED_SWIGLU=0 rollback).
    gu_ind = _panel_indirect_kernel("gu", fp4, gu_lay.get("FOLD", 1), gu_lay["S"], wide=wide, xh=half_values, lut=lut)
    (raw13,) = gu_ind(
        inputs=[grid_gu, plan, values, block.gate_up.codes, block.gate_up.scales],
        template=[("S", gu_lay["S"]), ("RPS", gu_lay["RPS"]), ("R", gu_lay["R"]), ("MC", gu_lay["MC"])],
        grid=(ntiles_gu * 32 * gu_lay["S"], slots, 1),
        threadgroup=(32 * gu_lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    mid, *mid_outer_l = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13, *([outer, block.gate_up.outer] if fp4 else []), experts, _pair_rows(rows)],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1),
        threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float16 if fp4 and HALF_ACTIVATIONS else mx.float32] + ([mx.float32] if fp4 else []),
    )
    dn_ind = _panel_indirect_kernel(
        "dn", fp4, dn_lay.get("FOLD", 1), dn_lay["S"], wide=wide, xh=(mid.dtype == mx.float16), lut=lut,
    )
    (raw2,) = dn_ind(
        inputs=[grid_dn, plan, mid.reshape(pairs, MIDDLE), block.down.codes, block.down.scales],
        template=[("S", dn_lay["S"]), ("RPS", dn_lay["RPS"]), ("R", dn_lay["R"]), ("MC", dn_lay["MC"])],
        grid=(ntiles_dn * 32 * dn_lay["S"], slots, 1),
        threadgroup=(32 * dn_lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    _count("panel.5launch_indirect")
    return logits, values, ([outer] if fp4 else []), raw2, (mid_outer_l[0] if fp4 else None), experts, prob, None, None


@lru_cache(maxsize=None)
def _panel_kernel(product, fp4, fold, wide=False, xh=False, lut=True):
    g = PANEL_GEOMETRY[(product, fp4)]
    pairs_at = WIDE_PAIRS_AT if wide else 10
    use_lut = int(bool(lut and fp4))
    defines = {"FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"],
               "HALF_LAST": int(product == "dn" and fp4), "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"],
               "K": g["K"], "POW": g["POW"], "XSEL": 2 if product == "gu" else pairs_at,
               "PLAN_STRIDE": PLAN_STRIDE_WIDE if wide else PLAN_STRIDE,
               "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"), "XH": int(bool(xh and fp4)),
               "LUT": use_lut}
    if wide:
        defines["PAIRS_AT"] = pairs_at
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = (f"mtplx_inkling_panel_{product}_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}" + ("_wide" if wide else "")
            + ("_xh" if xh and fp4 else "") + ("_lut" if use_lut else ""))
    return launch_limits.kernel(name=name, input_names=["plan", "xin", "codes", "scales"], output_names=["raw"],
                                source=PANEL_WIDE if wide else PANEL, header=_header(extra), ensure_row_contiguous=True)


@lru_cache(maxsize=None)
def _panel_prompt_kernel(fp4, fold, body=1, lut=True):
    g = PANEL_GEOMETRY[("gu", fp4)]
    use_lut = int(bool(lut and fp4))
    defines = {"FP4": int(fp4), "NV": g["NV"], "WPL": g["WPL"], "NBLK": g["NBLK"], "HALF_LAST": 0,
               "CW": g["CW"], "SW": g["SW"], "SPL": g["SPL"], "K": g["K"], "POW": g["POW"],
               "FOLD": int(fold), "SFOLD": (g["POW"] if fold else "1.0f"), "LUT": use_lut}
    extra = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    name = f"mtplx_inkling_panel_prompt{body}_gu_{'nvfp4' if fp4 else 'mxfp8'}_f{int(fold)}" + ("_lut" if use_lut else "")
    return launch_limits.kernel(name=name, input_names=["sorted_experts", "sorted_rows", "xin", "codes", "scales"],
                                output_names=["raw"], source=PANEL_PROMPT if body == 1 else PANEL_PROMPT2,
                                header=_header(extra), ensure_row_contiguous=True)


# Measured on real layer weights at 512 rows (lanes/l6/xprefill-5.json): MXFP8 gate-up 12.9 ms
# against 17.9 for the row-step body and 19.4 for the stock body's indexed gather.
PROMPT_LAYOUT = dict(BODY=2, S=4, RPS=4, MC=4, FOLD=1)


def prompt_gate_up(block, values, sorted_experts, sorted_rows, layout=None):
    """Gate-up raw products of a prompt chunk's pairs sorted by expert, (pairs, 2304) float32 at
    their sorted positions: each pair MLX's gathered (one-row) product bit for bit, each expert
    read once for all its members. `values` (rows, 2304) or (rows, 1, 2304) float32."""
    fp4 = block.gate_up.mode == "nvfp4"
    lay = layout or PROMPT_LAYOUT
    pairs = sorted_experts.shape[0]
    tgr = lay["S"] * lay["RPS"]
    body = lay.get("BODY", 1)
    template = [("S", lay["S"]), ("RPS", lay["RPS"]), ("MC", lay["MC"]), ("PAIRS", pairs)]
    if body == 1:
        template.insert(2, ("R", lay["R"]))
    return _panel_prompt_kernel(fp4, lay.get("FOLD", 1), body, lut=_nvfp4_lut_enabled())(
        inputs=[sorted_experts, sorted_rows, values.reshape(-1, HIDDEN), block.gate_up.codes, block.gate_up.scales],
        template=template,
        grid=((HIDDEN // tgr) * 32 * lay["S"], block.gate_up.codes.shape[0], 1), threadgroup=(32 * lay["S"], 1, 1),
        output_shapes=[(pairs, HIDDEN)], output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=None)
def _route_plan_kernel(wide=False):
    if wide:
        return launch_limits.kernel(
            name="mtplx_inkling_panel_route_plan_wide", input_names=["logits", "bias", "rconsts"],
            output_names=["experts", "prob", "plan"], source=ROUTE_PLAN_WIDE,
            header=_header(f"#define PLAN_STRIDE {PLAN_STRIDE_WIDE}\n#define PAIRS_AT {WIDE_PAIRS_AT}\n"),
            ensure_row_contiguous=True)
    return launch_limits.kernel(name="mtplx_inkling_panel_route_plan", input_names=["logits", "bias", "rconsts"],
                                output_names=["experts", "prob", "plan"], source=ROUTE_PLAN,
                                header=_header(f"#define PLAN_STRIDE {PLAN_STRIDE}\n"), ensure_row_contiguous=True)


def _panel_raw(product, fp4, plan, xin, codes, scales, rows, layout=None):
    lay = layout or PANEL_LAYOUT[(product, fp4)]
    tgr = lay["S"] * lay["RPS"]
    return _panel_kernel(product, fp4, lay.get("FOLD", 1), rows > PANEL_ROWS, xin.dtype == mx.float16,
                         lut=_nvfp4_lut_enabled())(
        inputs=[plan, xin, codes, scales],
        template=[("S", lay["S"]), ("RPS", lay["RPS"]), ("R", lay["R"]), ("MC", lay["MC"])],
        grid=((HIDDEN // tgr) * 32 * lay["S"], min(TOP_K * rows, EXPERTS), 1), threadgroup=(32 * lay["S"], 1, 1),
        output_shapes=[(rows * TOP_K, HIDDEN)], output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=None)
def _pair_rows(rows):
    return mx.repeat(mx.arange(rows, dtype=mx.uint32), TOP_K)


# ----------------------------------------------------------------------------------------
# PANEL_V2: Half-Simdgroup Grouped Decode/Verify MoE (W = 2..32, NVFP4 & MXFP8)
#   1. ROUTE_GROUP_V2 : top-8 routing + compact expert-tile packing (BM=4 for W<=4, BM=8 for W=5..32)
#   2. UP_SWIGLU_V2   : 16-lane half-simdgroups (16 K-vals/lane = 256/sweep), fused gate+up+SwiGLU -> h[T]
#   3. MID_QUANT_V2   : 1 TG/pair (384 threads = 12 simdgroups x 3 groups of 32) exact NVFP4/MXFP8 quant
#   4. DOWN_V2        : 16-lane half-simdgroups (2 output rows/half-sg, 4 sweeps + sub<8 tail) -> raw2
# ----------------------------------------------------------------------------------------

_V2_HELPERS = _METAL["_V2_HELPERS"]

ROUTE_GROUP_V2 = _METAL["ROUTE_GROUP_V2"]

UP_SWIGLU_V2 = _METAL["UP_SWIGLU_V2"]

MID_QUANT_V2 = _METAL["MID_QUANT_V2"]

DOWN_V2 = _METAL["DOWN_V2"]


def _v2_header(extra=""):
    return _header(_V2_HELPERS + extra)


def panel_v2_enabled() -> bool:
    """Half-simdgroup grouped decode/verify MoE (PANEL_V2, W = 2..32).

    ON by default; set ``MTPLX_INKLING_EXPERT_PANEL_V2=0`` (or ``off``/``false``/``no``)
    to fall back to the legacy ``PANEL`` path for A/B bisecting.
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2")
    if raw is None or raw.strip() == "":
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no")


def _panel_gpu_cores() -> int:
    try:
        from mtplx.kernels.moe_persistent_m27 import gpu_core_count

        return int(gpu_core_count())
    except Exception:
        return 40


def panel_v2_swap_xy(*, cores: int | None = None) -> bool:
    """Arm-gated 80c dual-die grid axis swap (tile-major X) for PANEL_V2 SLC A/B.

    Leaves ``<=40c`` Macs untouched (False). Set ``MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID=1``
    on ``>=65c`` dual-die GPUs to place expert tiles along ``grid.x``.
    """
    nc = _panel_gpu_cores() if cores is None else int(cores)
    if nc < 65:
        return False
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2_80C_GRID", "0").strip().lower()
    return raw in ("1", "on", "true", "yes", "tile_x")


def panel_v2_bm(rows: int, *, cores: int | None = None) -> int:
    """Tile member cap BM for PANEL_V2.

    Keeps ``BM = 4`` across all widths on ``<=40c`` Macs (measured fastest on M5 Max).
    On ``>=65c`` dual-die GPUs, promotes to ``BM = 8`` for wide batched decode
    (``rows >= 33``, cutting expert weight reloads in half while saturating 80 cores).
    """
    raw = os.environ.get("MTPLX_INKLING_EXPERT_PANEL_V2_BM", "").strip()
    if raw in ("4", "8"):
        return int(raw)
    nc = _panel_gpu_cores() if cores is None else int(cores)
    if nc >= 65 and int(rows) >= 33:
        return 8
    return 4


def panel_v2_max_tiles(rows: int, bm: int | None = None) -> int:
    """Tight, compile-time static upper bound on expert tiles for ``rows`` tokens.

    For P = rows * TOP_K picks across EXPERTS=128 experts, with each active expert
    split into ceil(c_e / BM) tiles:
      * P <= 128: at most P tiles (every pick on a distinct expert);
      * P > 128:  at most 128 + (P - 128) // BM tiles (exact achievable maximum).
    """
    bm_val = panel_v2_bm(rows) if bm is None else int(bm)
    pairs = int(rows) * TOP_K
    if pairs <= EXPERTS:
        return pairs
    return EXPERTS + (pairs - EXPERTS) // bm_val


@lru_cache(maxsize=None)
def _route_group_v2_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_panel_v2_route_group",
        input_names=["logits", "bias", "rconsts"],
        output_names=["experts", "prob", "tile_exp", "tile_cnt", "tile_picks"],
        source=ROUTE_GROUP_V2,
        header=_v2_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _up_swiglu_v2_kernel(fp4, xh=True, lut=False, caps=(), swap_xy=False):
    use_xh = int(bool(fp4 and xh))
    use_lut = int(bool(fp4 and lut))
    fp4_only = lambda *names: list(names) if fp4 else []
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n#define LUT {use_lut}\n"
    extra += "".join(f"#define {k} {v}\n" for k, v in caps)
    cap_tag = "_".join(
        f"{k.lower()}{str(v).replace('.', 'p').replace('-', 'm')}" for k, v in caps
    )
    name = (
        f"mtplx_inkling_panel_v2_up_swiglu_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
        + ("_lut" if use_lut else "")
        + ("_tx" if swap_xy else "")
        + (f"_{cap_tag}" if cap_tag else "")
    )
    src = UP_SWIGLU_V2
    if swap_xy:
        src = src.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint mid_row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;",
            "const uint mid_row = (threadgroup_position_in_grid.y * 4u + sg) * 2u + half_sg;",
            1,
        )
    return launch_limits.kernel(
        name=name,
        input_names=[
            "tile_exp", "tile_cnt", "tile_picks", "xin", "codes", "scales",
            *fp4_only("row_outer", "expert_outer"),
        ],
        output_names=["h"],
        source=src,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _mid_quant_v2_kernel(fp4, xh=True):
    use_xh = int(bool(fp4 and xh))
    fp4_only = lambda *names: list(names) if fp4 else []
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n"
    name = (
        f"mtplx_inkling_panel_v2_mid_quant_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
    )
    return launch_limits.kernel(
        name=name,
        input_names=["h"],
        output_names=["mid_q", *fp4_only("mid_outer")],
        source=MID_QUANT_V2,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _down_v2_kernel(fp4, xh=True, lut=False, swap_xy=False):
    use_xh = int(bool(fp4 and xh))
    use_lut = int(bool(fp4 and lut))
    extra = f"#define FP4 {int(fp4)}\n#define XH {use_xh}\n#define LUT {use_lut}\n"
    name = (
        f"mtplx_inkling_panel_v2_down_{'nvfp4' if fp4 else 'mxfp8'}"
        + ("_xh" if use_xh else "")
        + ("_lut" if use_lut else "")
        + ("_tx" if swap_xy else "")
    )
    src = DOWN_V2
    if swap_xy:
        src = src.replace(
            "const uint tile_idx = threadgroup_position_in_grid.y;",
            "const uint tile_idx = threadgroup_position_in_grid.x;",
            1,
        ).replace(
            "const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u + half_sg * 2u;",
            "const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * 4u + half_sg * 2u;",
            1,
        )
    return launch_limits.kernel(
        name=name,
        input_names=["tile_exp", "tile_cnt", "tile_picks", "mid_q", "codes", "scales"],
        output_names=["raw"],
        source=src,
        header=_v2_header(extra),
        ensure_row_contiguous=True,
    )


def _panel_v2_products(block, fp4, rows, logits, values, outer, dtype=mx.bfloat16):
    """Half-simdgroup grouped decode/verify MoE products for W = 2..32 (4 launches).

    Static grids depend solely on (rows, BM, MAX_TILES) for full ReplaySite compatibility.
    Strictly preserves exact NVFP4 and MXFP8 activation quantization on both gate_up and down.
    """
    pairs = rows * block.count
    bm = panel_v2_bm(rows)
    max_tiles = panel_v2_max_tiles(rows, bm)
    lut = _nvfp4_lut_enabled()
    in_xh = bool(fp4 and values.dtype == mx.float16)
    mid_xh = bool(fp4 and HALF_ACTIVATIONS)

    experts, prob, tile_exp, tile_cnt, tile_picks = _route_group_v2_kernel()(
        inputs=[logits, block.bias, _route_consts(float(block.scale))],
        template=[("W", rows), ("BM", bm), ("MAX_TILES", max_tiles)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(pairs,), (pairs,), (max_tiles,), (max_tiles,), (max_tiles * bm,)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32],
    )
    swap_xy = panel_v2_swap_xy()
    caps = _caps(float(block.gate_cap), float(block.up_cap))
    up_grid = (32 * max_tiles, 4 * (MIDDLE // 8), 1) if swap_xy else (32 * (MIDDLE // 8), 4 * max_tiles, 1)
    (h_mid,) = _up_swiglu_v2_kernel(fp4, xh=in_xh, lut=lut, caps=caps, swap_xy=swap_xy)(
        inputs=[
            tile_exp, tile_cnt, tile_picks, values,
            block.gate_up.codes, block.gate_up.scales,
            *([outer, block.gate_up.outer] if fp4 else []),
        ],
        template=[("T", dtype), ("BM", bm)],
        grid=up_grid,
        threadgroup=(32, 4, 1),
        output_shapes=[(pairs, MIDDLE)],
        output_dtypes=[dtype],
    )
    mid_outs = _mid_quant_v2_kernel(fp4, xh=mid_xh)(
        inputs=[h_mid],
        template=[("T", dtype)],
        grid=(pairs * 384, 1, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(pairs, MIDDLE), *([(pairs,)] if fp4 else [])],
        output_dtypes=[mx.float16 if mid_xh else mx.float32, *([mx.float32] if fp4 else [])],
    )
    mid_q = mid_outs[0]
    mid_outer_m = mid_outs[1] if fp4 else None
    dn_grid = (32 * max_tiles, 4 * (HIDDEN // 16), 1) if swap_xy else (32 * (HIDDEN // 16), 4 * max_tiles, 1)
    (raw2,) = _down_v2_kernel(fp4, xh=mid_xh, lut=lut, swap_xy=swap_xy)(
        inputs=[tile_exp, tile_cnt, tile_picks, mid_q, block.down.codes, block.down.scales],
        template=[("BM", bm)],
        grid=dn_grid,
        threadgroup=(32, 4, 1),
        output_shapes=[(pairs, HIDDEN)],
        output_dtypes=[mx.float32],
    )
    _count("panel_v2_nvfp4" if fp4 else "panel_v2_mxfp8")
    return raw2, mid_outer_m, experts, prob


def _panel_products(block, fp4, rows, logits, values, outer, layouts=None, dtype=mx.bfloat16):
    """Route + plan, gate-up products, SwiGLU and down-input rounding, down products
    (4 launches), each distinct expert of the panel read once.

    Routes W = 2..32 through half-simdgroup ``PANEL_V2`` by default (disable via
    ``MTPLX_INKLING_EXPERT_PANEL_V2=0`` for A/B comparison against legacy ``PANEL``).
    """
    if layouts is None and 2 <= rows <= MAX_ROWS and panel_v2_enabled():
        return _panel_v2_products(block, fp4, rows, logits, values, outer, dtype=dtype)
    pairs = rows * block.count
    wide = rows > PANEL_ROWS
    experts, prob, plan = _route_plan_kernel(wide)(
        inputs=[logits, block.bias, _route_consts(float(block.scale))],
        template=[("W", rows)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(pairs,), (pairs,), (1 + EXPERTS * (PLAN_STRIDE_WIDE if wide else PLAN_STRIDE),)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32],
    )
    lay = layouts or {}
    raw13 = _panel_raw("gu", fp4, plan, values, block.gate_up.codes, block.gate_up.scales, rows, lay.get("gu"))
    mid, *mid_outer = expert_fusion._kernel("swiglu", fp4, _caps(float(block.gate_cap), float(block.up_cap)))(
        inputs=[raw13, *([outer, block.gate_up.outer] if fp4 else []), experts, _pair_rows(rows)],
        template=[("T", dtype), ("W", MIDDLE), ("E", MIDDLE // expert_fusion.THREADS)],
        grid=(pairs * expert_fusion.THREADS, 1, 1), threadgroup=(expert_fusion.THREADS, 1, 1),
        output_shapes=[(pairs, 1, MIDDLE), *([(pairs,)] if fp4 else [])],
        # NVFP4 down inputs in float16 when the panel products read them so (exact, see PANEL's XH).
        output_dtypes=[mx.float16 if fp4 and HALF_ACTIVATIONS else mx.float32] + ([mx.float32] if fp4 else []),
    )
    raw2 = _panel_raw("dn", fp4, plan, mid.reshape(pairs, MIDDLE), block.down.codes, block.down.scales, rows,
                      lay.get("dn"))
    return raw2, (mid_outer[0] if fp4 else None), experts, prob


#: Which expert products serve a panel (all exact, class A):
#:   "auto" (default): one row takes the block's own products (4 launches); 2 to 32 rows the panel
#:   products, each distinct expert read once with every member computed from the same decoded
#:   weights (6 launches; 9 to 32 rows, a copy round's verify, over the wide plan). Before the wide
#:   plan, 9 to 32 rows took MLX's gathered product, which reads an expert once per (row, expert)
#:   pair: a 25-row copy panel read about twice the expert bytes of its distinct experts.
#:   "mlx", "own" or "panel" pin one ("mlx" is the rollback for every width).
PRODUCTS = os.environ.get("MTPLX_INKLING_FAST_EXPERT_PRODUCTS", "auto").lower()

#: The inputs and combine launches: "rows" (default) reads the router once for all rows of a panel and
#: spreads the combine over rows (INPUTS_ROWS, COMBINE_ROWS); "row" is the earlier form (one set of router
#: threadgroups a row; one combine thread walking every row of its column) and the rollback. Both are
#: RC6's bits. Measured (engine GPU time, M5 Max, d1/receipts/ebench-e-11.json): the rows combine is level
#: at one row and faster from two (4 rows 4.9 -> 2.4 us a visit, 25 rows 28.2 -> 8.0); the rows inputs are
#: faster at one row and from four (6.8 -> 5.9, 11.1 -> 9.8, 8 rows 26.0 -> 15.5) but level or slower at
#: two and three (7.0 -> 6.9, 7.6 -> 8.6), so those two widths keep the per-row inputs (inputs_rows_at).
GLUE = os.environ.get("MTPLX_INKLING_EXPERT_GLUE", "rows").lower()


def inputs_rows_at(rows):
    """Whether the rows-together inputs launch serves a panel of ``rows`` (see GLUE)."""
    return GLUE == "rows" and (rows == 1 or rows >= 4)


#: NVFP4 panels: expert and down inputs written and read as float16 (exact: an NVFP4-rounded activation,
#: e2m1 times an e4m3 group scale, has at most 6 significant bits and lies in [2^-10, 2688]); the panel
#: products then move half the activation bytes. On by default (measured faster at every width from four
#: rows, gate-up 2-8%, down 2-8%, d1/receipts/ebench-e-10.json); "0" keeps float32 (the rollback).
HALF_ACTIVATIONS = os.environ.get("MTPLX_INKLING_EXPERT_HALF_X", "1").lower() not in ("0", "off", "no")


def products_for(rows):
    if PRODUCTS in ("mlx", "own", "panel_v2"):
        return PRODUCTS
    if PRODUCTS == "panel":
        return "panel"
    return "own" if rows == 1 else "panel"


def expert_visit_parts(block, norm_weight, conv_weight, source, partial, tail, *, eps, conv_form=0, trace=None,
                       tiles=None, stop_after=None, products=None, panel_layouts=None, dtype=mx.bfloat16):
    """Shapes: source/partial (1, W, 2304) float32, tail (1, 3, 2304) float32; ``dtype`` the stream's
    16-bit type (bf16, float16 on the FP16 packs).

    Returns (out (1, W, 2304) in ``dtype``, conv_rows float32 (1, W, 2304)).
    """
    products = products or products_for(source.shape[-2])
    rows = source.shape[-2]
    fp4 = block.gate_up.mode == "nvfp4"
    tl = DEFAULT_TILES if tiles is None else {**DEFAULT_TILES, **tiles}
    src = source.reshape(rows, HIDDEN)
    part = partial.reshape(rows, HIDDEN)
    mc = _member_chunk(rows)
    common = (("W", rows),)

    if products == "panel" and stop_after is None:
        collapsed = _collapsed_panel_visit(block, norm_weight, src, fp4, rows, eps, panel_layouts, dtype)
        if collapsed is not None:
            logits, values, outer, raw, mid_outer_m, experts, prob, h, peaks = collapsed
            mid_outer = [mid_outer_m] if fp4 else []
            return _combine(fp4, rows, raw, mid_outer, experts, prob, block.down, conv_weight, tail, part,
                            conv_form, source, trace, logits, values, outer, h, peaks, dtype)

    rows_form = inputs_rows_at(rows)
    half_values = fp4 and HALF_ACTIVATIONS and products in ("panel", "panel_v2")
    logits, values, *outer = _kernel("inputs_rows" if rows_form else "inputs", fp4)(
        inputs=[src, norm_weight, block.router, _consts(float(eps))],
        template=[*common, ("T", dtype)],
        grid=(32 * 256, 1 if rows_form else rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, EXPERTS), (rows, HIDDEN), *([(rows,)] if fp4 else [])],
        # NVFP4 expert inputs in float16 when the panel products read them (exact, see PANEL's XH).
        output_dtypes=[mx.float32, mx.float16 if half_values else mx.float32] + ([mx.float32] if fp4 else []),
    )

    if stop_after == "inputs":
        return logits, values
    dn = block.down
    if products in ("mlx", "panel", "panel_v2"):
        if products == "panel_v2":
            raw, mid_outer_m, experts, prob = _panel_v2_products(block, fp4, rows, logits, values,
                                                                 outer[0] if fp4 else None, dtype=dtype)
        elif products == "panel":
            raw, mid_outer_m, experts, prob = _panel_products(block, fp4, rows, logits, values,
                                                              outer[0] if fp4 else None, panel_layouts, dtype)
        else:
            raw, mid_outer_m, experts, prob = _mlx_products(block, fp4, rows, logits, values,
                                                            outer[0] if fp4 else None, dtype)
        mid_outer = [mid_outer_m] if fp4 else []
        h = peaks = None
        return _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
                        trace, logits, values, outer, h, peaks, dtype)
    gu = block.gate_up
    cw13, sw13 = (HIDDEN // 8, HIDDEN // 16) if fp4 else (HIDDEN // 4, HIDDEN // 32)
    s_gu, r_gu, tile_gu = tl["gu_s"], tl["gu_r"], tl["gu_tile"]
    slots = min(TOP_K * rows, EXPERTS)
    ntile13 = 2 * MIDDLE // tile_gu
    caps = _caps(float(block.gate_cap), float(block.up_cap))
    h, peaks, experts, prob = _kernel("gate_up", fp4, caps)(
        inputs=[logits, block.bias, _route_consts(float(block.scale)), values,
                *([outer[0]] if fp4 else []), gu.codes, gu.scales, *([gu.outer] if fp4 else [])],
        template=[*common, ("T", dtype), ("S", s_gu), ("NT", 32 * s_gu), ("TILE", tile_gu),
                  ("R", r_gu), ("MC", mc), ("CW", cw13), ("SW", sw13), ("NTILE", ntile13)],
        grid=(ntile13 * 32 * s_gu, slots, 1), threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(rows * TOP_K, MIDDLE), (rows * TOP_K, ntile13), (rows * TOP_K,), (rows * TOP_K,)],
        output_dtypes=[dtype, mx.float32, mx.uint32, mx.float32],
    )

    if stop_after == "gate_up":
        return h, peaks
    dn = block.down
    cw2, sw2 = (MIDDLE // 8, MIDDLE // 16) if fp4 else (MIDDLE // 4, MIDDLE // 32)
    s_dn, r_dn, tile_dn = tl["dn_s"], tl["dn_r"], tl["dn_tile"]
    ntile2 = HIDDEN // tile_dn
    raw, *mid_outer = _kernel("down", fp4)(
        inputs=[experts, h, peaks, dn.codes, dn.scales],
        template=[*common, ("S", s_dn), ("NT", 32 * s_dn), ("TILE", tile_dn), ("R", r_dn), ("MC", mc),
                  ("CW", cw2), ("SW", sw2), ("NTILE13", ntile13)],
        grid=(ntile2 * 32 * s_dn, slots, 1), threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(rows * TOP_K, HIDDEN), *([(rows * TOP_K,)] if fp4 else [])],
        output_dtypes=[mx.float32] * (2 if fp4 else 1),
    )

    if stop_after == "down":
        return raw, experts
    return _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
                    trace, logits, values, outer, h, peaks, dtype)


def _combine(fp4, rows, raw, mid_outer, experts, prob, dn, conv_weight, tail, part, conv_form, source,
             trace, logits, values, outer, h, peaks, dtype=mx.bfloat16):
    defines = (("CONV_FORM", conv_form), ("DIVISOR", _divisor_bits()))
    glue = GLUE
    if glue == "rows":
        cols = 64 if rows == 1 else 32
        launch = dict(inputs=[raw, *([mid_outer[0]] if fp4 else []), experts, prob, *([dn.outer] if fp4 else []),
                              conv_weight, tail.reshape(3, HIDDEN), part],
                      template=[("W", rows), ("T", dtype), ("COLS", cols)],
                      grid=(HIDDEN * rows, 1, 1), threadgroup=(cols * rows, 1, 1),
                      output_shapes=[(rows, HIDDEN), (rows, HIDDEN)],
                      output_dtypes=[dtype, mx.float32])
        rows_combine = _kernel("combine_rows", fp4, defines)
        if rows_combine.runs(f"a {rows}-row panel's combine runs as the column combine (the same bits)", **launch):
            out, conv_rows = rows_combine(**launch)
        else:
            # Issue #706: this GPU cannot run cols x rows threads in one group for this pipeline (a copy
            # round's 25-row panel asks 800). The column combine is RC6's bits too (see GLUE).
            glue = "row"
    if glue != "rows":
        out, conv_rows = _kernel("combine", fp4, defines)(
            inputs=[raw, *([mid_outer[0]] if fp4 else []), experts, prob, *([dn.outer] if fp4 else []),
                    conv_weight, tail.reshape(3, HIDDEN), part],
            template=[("W", rows), ("T", dtype)],
            grid=(HIDDEN, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(rows, HIDDEN), (rows, HIDDEN)],
            output_dtypes=[dtype, mx.float32],
        )
    if trace is not None:
        trace.update(logits=logits, values=values, outer=outer[0] if fp4 else None, h=h, peaks=peaks,
                     experts=experts, prob=prob, raw=raw, mid_outer=mid_outer[0] if fp4 else None)
    return out.reshape(source.shape), conv_rows.reshape(source.shape)


@lru_cache(maxsize=4)
def _zero_tail(width=HIDDEN):
    return mx.zeros((1, 3, width), mx.float32)


def reference_visit(layer, source, partial, tail, dtype=mx.bfloat16):
    """RC6's own statements for the same edge (model.py 533-536), for fallback and proofs."""
    from mtplx.models.inkling import model as rc6

    hidden = rc6.norm(source, layer.ffn_norm, layer.eps).astype(dtype)
    routed = layer.experts(hidden)
    cache = [None, None, None, tail]
    conv = layer.convs[3](routed, cache, 3, tape={} if source.shape[-2] > 1 else None)
    return (partial + conv.astype(mx.float32)).astype(dtype), routed.astype(mx.float32)


def prove(layer, source, partial, tail, dtype=mx.bfloat16):
    """(True, None) when the fast block gives RC6's bits on these operands, else (False, why).

    Host reads: call it outside a compiled step (at load or first use per format and width).
    """
    want = reference_visit(layer, source, partial, tail, dtype)
    got = expert_visit(layer, source, partial, tail, dtype)
    mx.eval(want, got)
    for name, a, b in zip(("output", "convolution rows"), got, want):
        view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
        if a.shape != b.shape or a.dtype != b.dtype or not bool(mx.array_equal(a.view(view), b.view(view)).item()):
            return False, f"{name} differs from RC6 at {source.shape[-2]} rows"
    return True, None


def expert_visit(layer, source, partial, tail, dtype=mx.bfloat16):
    """Stages D and E of one layer visit for a 1-32 row panel (SIGNATURES.md section 3).

    `layer` is the RC6 `model.Layer`; `source` the float32 MLP input after the depth read
    and controller, before the norm; `partial` the float32 attention-side partial sum; `tail`
    the MLP convolution's committed (1, 3, 2304) float32 tail, oldest first (zeros before
    position 3); `dtype` the stream's 16-bit type. Returns (visit output in `dtype`, the panel's
    MLP convolution input rows float32).
    """
    tail = tail if tail is not None else _zero_tail()
    _count("fast." + products_for(source.shape[-2]))
    return expert_visit_parts(layer.experts, layer.ffn_norm, layer.convs[3].weight, source, partial, tail,
                              eps=layer.eps, dtype=dtype)
