"""The prompt read's expert block in our own launches: the pair sort and both expert products.

At a prompt chunk the expert block sorts its routed pairs by expert, copies every token row once per
pair in that order, and runs MLX's sorted product twice (gate-up, then down), with two argsorts, a
divide, gathers and copies between: about twenty MLX launches a visit besides the fused input, route,
SwiGLU and combine kernels. Here they are three launches of ours:

``sort``
    One threadgroup counts the pairs of every expert, lays the experts' runs out in expert order
    (the first sorted row and the first 64-row tile of each), and places every pair in its expert's
    run: the sorted pair, its token row, its expert, and the inverse (a pair's sorted position, which
    the combine reads). A pair's place inside its run carries no meaning: every product row and every
    later per-pair step depends on that pair's own values only.
``product`` (gate-up, then down)
    Every threadgroup owns one 64-row tile of ONE expert's run (an expert's run is cut into its own
    tiles) and 64 output columns. The token rows are read in place through the sort's row map, so no
    sorted copy of them is written. Per 64-deep block of the reduction the threadgroup decodes the
    expert's weight block (E2M1 codes times E4M3 group scales for NVFP4, E4M3 codes times E8M0 scales
    for MXFP8; every decoded weight is exact in bfloat16) into threadgroup memory, and each of its four
    simdgroups multiplies its 32 by 32 output tile on the tensor units, one 16-deep fragment after the
    other in ascending order, into float32. The output is the float32 sum, as the fused SwiGLU and
    combine kernels read it.

The multiply-accumulate is the installed MLX's own tensor-unit tile and fragment code, read from the
headers MLX ships beside itself when the kernel is first built and compiled into our launch (nothing
of it lives in this tree), fed the same fragments in the same order as MLX's sorted product, so a
product row has the sums MLX's sorted product gives it. Admission is the expert route's own first-use
proof (`expert_fusion._decide`): the prompt route with these launches must give the stock body's bits
on the first call's rows, per format, or the stock body serves.

Tensor-unit GPUs only (``nax_detect``); an install whose headers cannot be read keeps MLX's products,
with the reason counted.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import logging
import os
import re
from threading import Lock

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

_log = logging.getLogger(__name__)
_lock = Lock()
_counts: Counter = Counter()

BM = 64  # rows of one expert's run a threadgroup owns
BN = 64  # output columns a threadgroup owns
BK = 64  # reduction depth decoded into threadgroup memory at a time
BM_DB96 = 96  # rows a software-pipelined M5 NAX DB96 threadgroup owns (SGM=3)
BN_DB96 = 64  # output columns a DB96 threadgroup owns (SGN=2)
BK_DB96 = 64  # reduction depth a DB96 threadgroup prefetches & decodes per step
GX_DB96 = 32  # grid swizzle group width along expert tiles for L2 reuse
DB96_SGM = 3
DB96_SGN = 2
DB96_THREADS = 192  # 6 simdgroups (3 x 2)
BM_SIMD = 32  # rows a non-NAX simdgroup_float8x8 threadgroup owns
BN_SIMD = 64  # output columns a non-NAX simdgroup_float8x8 threadgroup owns
BK_SIMD = 32  # reduction depth a non-NAX simdgroup_float8x8 threadgroup stages
SORT_THREADS = 1024
SORT_THREADS_SIMD = 256
PRODUCT_THREADS = 128

#: The installed MLX's tensor-unit tile header (and the headers it includes).

def counts():
    with _lock:
        return dict(_counts)


def _count(key):
    with _lock:
        _counts[key] += 1


@lru_cache(maxsize=1)
def _installed_tile_header():
    """(text, None) with the installed MLX's tensor-unit tile and fragment templates, or (None, why)."""
    from mtplx.kernels.library_headers import text

    header, why = text("tensor_tiles")
    return (None, why) if header is None else (header + "using namespace mlx::steel;\n", None)


@lru_cache(maxsize=1)
def available():
    """(True, None) where these launches can run: tensor units and a readable tile header."""
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return False, "cpu"
    try:
        from mtplx import nax_detect

        if not nax_detect.nax_available():
            return False, "no_tensor_units"
    except Exception as exc:  # noqa: BLE001
        return False, f"nax_detect: {type(exc).__name__}"
    text, why = _installed_tile_header()
    if text is None:
        _log.warning("Inkling prompt expert products keep MLX's kernels: %s", why)
        return False, "headers"
    return True, None


# --- the pair sort ------------------------------------------------------------------------------

SORT = _METAL["SORT"]


SORT_BLOCK_PAIRS = 256
SORT_PARALLEL_MIN_PAIRS = 512
SORT_PARALLEL_MAX_EXPERTS = 256

# Multi-threadgroup zero-global-atomic 3-stage counting sort for prompt chunks (P > 512, E <= 256):
# 1) SORT_HIST:    B = ceil(P / 256) TGs across all GPU cores count local 256-pair blocks into
#                  threadgroup atomic_uint hist[E], emitting coalesced block_counts[B, E].
# 2) SORT_SCAN:    1 TG of <= 256 threads walks b = 0..B-1 coalesced per expert to write per-block
#                  within-expert offsets block_offsets[B, E], then runs a 2-level SIMD exclusive
#                  prefix sum (simd_prefix_exclusive_sum) to emit starts[E + 1] and tiles[E + 1].
# 3) SORT_SCATTER: B TGs across all GPU cores load cursor[e] = starts[e] + block_offsets[b, e]
#                  and scatter their 256 pairs in parallel (~2 threads/bin avg contention!).
SORT_HIST = _METAL["SORT_HIST"]

SORT_SCAN = _METAL["SORT_SCAN"]

SORT_SCATTER = _METAL["SORT_SCATTER"]


@lru_cache(maxsize=None)
def _sort_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_pair_sort",
        input_names=["experts"],
        output_names=["order", "rows", "sorted_experts", "inverse", "tiles", "starts"],
        source=SORT,
    )


@lru_cache(maxsize=None)
def _sort_hist_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_pair_sort_hist",
        input_names=["experts"],
        output_names=["block_counts"],
        source=SORT_HIST,
    )


@lru_cache(maxsize=None)
def _sort_scan_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_pair_sort_scan",
        input_names=["block_counts"],
        output_names=["block_offsets", "tiles", "starts"],
        source=SORT_SCAN,
    )


@lru_cache(maxsize=None)
def _sort_scatter_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_pair_sort_scatter",
        input_names=["experts", "starts", "block_offsets"],
        output_names=["order", "rows", "sorted_experts", "inverse"],
        source=SORT_SCATTER,
    )


def available_simd():
    """(True, None) where the portable simdgroup sorted MoE prefill kernel can run
    (any Apple Silicon Metal GPU, M1–M5, with zero external tile headers required)."""
    if os.environ.get("MTPLX_INKLING_PROMPT_EXPERTS_SIMD", "1").strip().lower() in ("0", "off", "false", "no"):
        return False, "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return False, "cpu"
    return True, None


SIMD_HALF_STAGE_ENV = "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE"
SIMD_HALF_MMA_ENV = "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA"


def simd_half_stage_enabled() -> bool:
    """Whether FP16 NVFP4 ``simd_product`` stages tiles as ``half`` in threadgroup memory
    (8.0 KiB unioned vs 15.5 KiB float staging, default ON; ``=0`` restores float staging)."""
    return os.environ.get(SIMD_HALF_STAGE_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def simd_half_mma_enabled() -> bool:
    """Whether ``PRODUCT_SIMD_HALF_STAGE`` uses mixed ``simdgroup_half8x8 x half8x8 -> float8x8``
    MMA instead of widening staged halves into ``simdgroup_float8x8`` (default OFF until M1-M4
    contributor A/B measurements qualify it)."""
    return os.environ.get(SIMD_HALF_MMA_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def _simd_use_half_stage(x_dtype, fp4: bool) -> bool:
    """Return True when ``simd_product`` should select the halved-TG-staging FP16 NVFP4 kernel."""
    return bool(fp4 and x_dtype == mx.float16 and simd_half_stage_enabled())


def sort_pairs_plan(pairs, n_experts):
    """Return ``(mode, n_blocks, scan_threads)`` for ``sort_pairs``.

    ``mode`` is ``"parallel"`` (3-stage multi-TG counting scatter across all GPU cores) for
    ``pairs > SORT_PARALLEL_MIN_PAIRS`` and ``1 <= n_experts <= SORT_PARALLEL_MAX_EXPERTS``,
    else ``"single"`` (single-TG fallback for tiny pair counts or > 256 experts).
    """
    if pairs > SORT_PARALLEL_MIN_PAIRS and 1 <= n_experts <= SORT_PARALLEL_MAX_EXPERTS:
        n_blocks = (pairs + SORT_BLOCK_PAIRS - 1) // SORT_BLOCK_PAIRS
        scan_threads = max(32, ((n_experts + 31) // 32) * 32)
        return "parallel", n_blocks, scan_threads
    return "single", 1, 0


def sort_pairs(experts, top, n_experts, rows_a_tile=BM, threads=SORT_THREADS):
    """Pairs (row-major, ``experts`` flat uint32) grouped by expert: the sorted pairs, their token rows,
    their experts, each pair's sorted position, and each expert's first tile (``rows_a_tile`` rows a tile)
    and first sorted row (``n_experts + 1`` entries, the last the totals)."""
    flat = experts.reshape(-1)
    pairs = flat.size
    mode, n_blocks, scan_threads = sort_pairs_plan(pairs, n_experts)
    if mode == "parallel":
        (block_counts,) = _sort_hist_kernel()(
            inputs=[flat],
            template=[("E", n_experts)],
            grid=(n_blocks * SORT_BLOCK_PAIRS, 1, 1),
            threadgroup=(SORT_BLOCK_PAIRS, 1, 1),
            output_shapes=[(n_blocks, n_experts)],
            output_dtypes=[mx.int32],
        )
        block_offsets, tiles, starts = _sort_scan_kernel()(
            inputs=[block_counts],
            template=[("E", n_experts), ("BM", rows_a_tile)],
            grid=(scan_threads, 1, 1),
            threadgroup=(scan_threads, 1, 1),
            output_shapes=[(n_blocks, n_experts), (n_experts + 1,), (n_experts + 1,)],
            output_dtypes=[mx.int32, mx.int32, mx.int32],
        )
        order, rows, sorted_experts, inverse = _sort_scatter_kernel()(
            inputs=[flat, starts, block_offsets],
            template=[("E", n_experts), ("TOP", top)],
            grid=(n_blocks * SORT_BLOCK_PAIRS, 1, 1),
            threadgroup=(SORT_BLOCK_PAIRS, 1, 1),
            output_shapes=[(pairs,), (pairs,), (pairs,), (pairs,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
        )
        return order, rows, sorted_experts, inverse, tiles, starts
    order, rows, sorted_experts, inverse, tiles, starts = _sort_kernel()(
        inputs=[flat],
        template=[("E", n_experts), ("TOP", top), ("BM", rows_a_tile)],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(pairs,), (pairs,), (pairs,), (pairs,), (n_experts + 1,), (n_experts + 1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32, mx.int32, mx.int32],
    )
    return order, rows, sorted_experts, inverse, tiles, starts


# --- the products ---------------------------------------------------------------------------------

DECODE = _METAL["DECODE"]

PRODUCT = _METAL["PRODUCT"]


#: The wide tiling (``PRODUCT_WIDE``): the same products in the same order with more rows and columns a
#: threadgroup. ``SGM`` x ``SGN`` simdgroups each own a 32 x 32 output tile, so a threadgroup owns
#: ``32 SGM`` rows of one expert's run and ``32 SGN`` columns; the reduction runs 32 deep a step.
#: With ``STAGE_X=1`` (default ON; ``MTPLX_INKLING_PROMPT_EXPERTS_STAGE_X=0`` restores double-buffered
#: weights with direct ``x`` loads), both the decoded weight tile (``stage.w``) and the active input
#: tile (``stage.x``) are cooperatively staged in a single-buffered 15.0 KiB threadgroup buffer
#: (fitting 2 resident TGs/core on 2 x 4 vs 1 TG/core at 20.0 KiB), cutting ``x`` global traffic by
#: ``SGN``x (4x for 2 x 4) with 16-byte coalesced ``uint4`` loads, feeding ``NAXTile::load`` directly
#: from threadgroup memory, and freeing ~14 K-loop registers per thread.
#: Every output element is still its 16-deep fragments in ascending order into float32, so the sums are the
#: narrow kernel's and MLX's sorted product's.
STAGE_X_ENV = "MTPLX_INKLING_PROMPT_EXPERTS_STAGE_X"


def stage_x_enabled():
    """Whether M5 NAX ``PRODUCT_WIDE`` cooperatively stages ``x`` and weights in a single-buffered
    threadgroup tile (15 KB for 2x4). Default OFF on M5 Max (measured +2.3..4.2 ms/chunk on NVFP4
    and +1.0..1.1 ms/chunk on MXFP8 vs double-buffered ``decoded[2]`` due to the extra barrier per
    K-step); set ``MTPLX_INKLING_PROMPT_EXPERTS_STAGE_X=1`` to enable."""
    return os.environ.get(STAGE_X_ENV, "0").strip().lower() not in ("0", "off", "false", "no", "")


PRODUCT_WIDE = _METAL["PRODUCT_WIDE"]

DECODE_PART = _METAL["DECODE_PART"]

#: Portable simdgroup_float8x8 wide-tile sorted MoE prefill product for M1–M4 non-NAX GPUs
#: (also valid on M5): BM=32 rows x BN=64 cols x BK=32 deep, 4 simdgroups (128 threads),
#: exact 256-entry threadgroup NVFP4 LUT, direct rowmap reads (zero sorted activation copy),
#: and coalesced threadgroup-staged store with optional fused outer-scale + cast epilogue.
#: Threadgroup memory: 32*36*4 (4.5 KB) + 64*36*4 (9.0 KB) + 256*8 (2.0 KB) = 15.5 KB (<= 32 KB).
PRODUCT_SIMD = _METAL["PRODUCT_SIMD"]

#: Halved-threadgroup-staging FP16 NVFP4 sorted MoE prefill product for non-NAX GPUs (M1-M4):
#: BM=32 rows x BN=64 cols x BK=32 deep, 4 simdgroups (128 threads), pure public MSL
#: (<metal_simdgroup_matrix>, zero private MLX headers).
#: Stages A (32 x 40 half = 2.5 KiB) and decoded NVFP4 B (64 x 40 half = 5.0 KiB, exact because
#: E2M1 x E4M3 fits in IEEE FP16 with <= 6 mantissa bits and max magnitude 2,688) unioned with
#: the float output staging buffer (32 x 64 float = 8.0 KiB total vs 15.5 KiB for float staging),
#: using coalesced uint4 A loads, uint2 NVFP4 loads, and fused outer-scale + cast epilogue.
#: By default (SIMD_HALF_MMA=0), staged halves widen into simdgroup_float8x8 operands matching
#: float-accumulator MMA semantics; SIMD_HALF_MMA=1 is an opt-in experiment to benchmark
#: simdgroup_half8x8 x half8x8 -> float8x8 on real M1-M4 hardware.
PRODUCT_SIMD_HALF_STAGE = _METAL["PRODUCT_SIMD_HALF_STAGE"]

#: The products' epilogue for a caller that would scale and round each float32 sum itself (the prompt route's
#: SwiGLU and combine): the pair's outer scale (its row's or its own, times its expert's) times the sum, rounded
#: once to the stream's type O, as those stages compute it; or the sum rounded to O where there is no outer scale
#: (MXFP8). Half the bytes written and read, the same values.
_STORE = """                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }"""
_STORE_ROUNDED = _METAL["_STORE_ROUNDED"]


#: The same tiling over one dense stored-code matrix (4-bit codes, a 16-bit scale and bias per 64 weights, the
#: Bare Speed and Optimized Speed projections): the matrix is one expert whose run is every row of the input.
#: Each weight is decoded as scale x code + bias in float32 and rounded to W; each output element is still its
#: 16-deep fragments in ascending order into float32, whatever the rows around it. Used by the width-independent
#: prompt read only (MLX's own stored-code product splits its sums on some shapes).
_AFFINE_SETUP = """    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (K / 2) + my_part * (PER / 2);
    const device T* my_scales = s + weight_row * (K / 64);
    const device T* my_biases = b + weight_row * (K / 64);"""
_AFFINE_STAGED_LOAD = """        mtplx_decode_affine<W, PER>(
            my_codes + step * (DEEPW / 2),
            float(my_scales[(step * DEEPW + int(my_part) * PER) / 64]),
            float(my_biases[(step * DEEPW + int(my_part) * PER) / 64]),
            my_run);"""
_AFFINE_FIRST = """    mtplx_decode_affine<W, PER>(my_codes, float(my_scales[(my_part * PER) / 64]),
                                float(my_biases[(my_part * PER) / 64]), my_run[0]);"""
_AFFINE_LOAD = """        const bool has_next = (step + 1) < steps;
        if (has_next) {
            const int next = (step + 1) * DEEPW;
            mtplx_decode_affine<W, PER>(my_codes + next / 2, float(my_scales[(next + int(my_part) * PER) / 64]),
                                        float(my_biases[(next + int(my_part) * PER) / 64]), my_run[(step + 1) & 1]);
        }"""
DECODE_AFFINE = _METAL["DECODE_AFFINE"]


PRODUCT_WIDE_AFFINE = (
    PRODUCT_WIDE
    .replace(
        '    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)\n                                     + my_part * (FP4 ? PER / 2 : PER);\n    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32));',
        _AFFINE_SETUP,
    )
    .replace(
        '        const MtplxPackedPart<bool(FP4), PER> w_part = mtplx_load_part<bool(FP4), PER>(\n            my_codes + step * (FP4 ? DEEPW / 2 : DEEPW),\n            my_scales[(step * DEEPW + int(my_part) * PER) / (FP4 ? 16 : 32)]);\n',
        '',
    )
    .replace(
        '        mtplx_unpack_part<W, bool(FP4), PER>(w_part, my_run);',
        _AFFINE_STAGED_LOAD,
    )
    .replace(
        '    mtplx_unpack_part<W, bool(FP4), PER>(\n        mtplx_load_part<bool(FP4), PER>(my_codes, my_scales[(my_part * PER) / (FP4 ? 16 : 32)]),\n        my_run[0]);',
        _AFFINE_FIRST,
    )
    .replace(
        '        if (step + 1 < steps) {\n            const int next = (step + 1) * DEEPW;\n            mtplx_unpack_part<W, bool(FP4), PER>(\n                mtplx_load_part<bool(FP4), PER>(\n                    my_codes + (FP4 ? next / 2 : next),\n                    my_scales[(next + int(my_part) * PER) / (FP4 ? 16 : 32)]),\n                my_run[(step + 1) & 1]);\n        }',
        _AFFINE_LOAD,
    )
)
assert (
    "mtplx_decode_affine" in PRODUCT_WIDE_AFFINE
    and "mtplx_load_part" not in PRODUCT_WIDE_AFFINE
    and "mtplx_unpack_part" not in PRODUCT_WIDE_AFFINE
    and "nvfp4_lut" not in PRODUCT_WIDE_AFFINE
)
assert PRODUCT.count(_STORE) == 1 and PRODUCT_WIDE.count(_STORE) == 1 and PRODUCT_WIDE_AFFINE.count(_STORE) == 1


#: Fused capped SwiGLU + down-input quantization epilogues for ``PRODUCT_WIDE`` on M5 NAX:
#: - MXFP8 (``FP4 == false``): fuses capped SwiGLU AND exact 32-element MXFP8 quantization directly
#:   into ``PRODUCT_WIDE`` using ``stage`` / ``decoded`` as zero-overhead threadgroup staging (1 launch total,
#:   eliminating ``raw13`` and the separate ``SWIGLU`` launch completely).
#: - NVFP4 (``FP4 == true``): fuses outer-scale multiplication, stream cast, and capped SwiGLU
#:   directly into ``PRODUCT_WIDE`` from accumulator registers (halving DRAM write/read traffic from
#:   ``[pairs, 2*W]`` to ``[pairs, W]`` and stripping all transcendentals from down-input quantization).
FUSED_SWIGLU_ENV = "MTPLX_INKLING_PROMPT_EXPERTS_FUSED_SWIGLU"

SWIGLU_EPILOGUE_HEADER = _METAL["SWIGLU_EPILOGUE_HEADER"]

_WIDE_EPILOGUE = _METAL["_WIDE_EPILOGUE"]

_WIDE_EPILOGUE_SWIGLU_NVFP4 = _METAL["_WIDE_EPILOGUE_SWIGLU_NVFP4"]

_WIDE_EPILOGUE_SWIGLU_MXFP8 = _METAL["_WIDE_EPILOGUE_SWIGLU_MXFP8"]

assert PRODUCT_WIDE.count(_WIDE_EPILOGUE) == 1
PRODUCT_WIDE_SWIGLU_NVFP4 = PRODUCT_WIDE.replace(_WIDE_EPILOGUE, _WIDE_EPILOGUE_SWIGLU_NVFP4)
PRODUCT_WIDE_SWIGLU_MXFP8 = PRODUCT_WIDE.replace(_WIDE_EPILOGUE, _WIDE_EPILOGUE_SWIGLU_MXFP8)


#: Software-pipelined M5 NAX sorted MoE kernel (``PRODUCT_DB96``):
#: - Geometry: ``BM = 96, BN = 64, BK = 64`` (``SGM = 3, SGN = 2`` -> 6 simdgroups = 192 threads/TG).
#: - 128 loader threads (``me < 128``): thread ``me`` owns column ``me >> 1`` (0..63) and half-K
#:   ``me & 1`` (32 consecutive weights per loader thread).
#: - Double-buffered TG weight tile: ``decoded[2][64 * (64 + 8)]`` = 18.0 KiB (zero bank conflicts).
#: - Software-pipelined K-loop: prefetches ``kb + 1`` codes & scales from device DRAM BEFORE NAX
#:   ``BaseNAXFrag::mma`` and unpacks ``kb + 1`` into ``decoded[(kb + 1) & 1]`` AFTER ``mma``,
#:   requiring 1 single ``threadgroup_barrier`` per 64 K-steps (36 barriers for K=2304, 18 for K=1152).
#: - ``GX = 32`` grid swizzle along expert tiles + empty 16-row fragment skip + direct ``rowmap``
#:   reads (zero sorted activation copy) + fused capped SwiGLU epilogues (NVFP4 & MXFP8).
DB96_ENV = "MTPLX_INKLING_PROMPT_EXPERTS_DB96"


def db96_enabled():
    """Whether M5 NAX sorted MoE uses the experimental ``PRODUCT_DB96`` (``BM=96, BN=64, BK=64``)
    kernel. Defaults OFF (M5 Max A/B measured 0.42x-0.48x vs ``PRODUCT_WIDE``); set
    ``MTPLX_INKLING_PROMPT_EXPERTS_DB96=1`` to opt in for benchmarking."""
    return os.environ.get(DB96_ENV, "0").strip().lower() not in ("0", "off", "false", "no", "")


DECODE_RUN32 = _METAL["DECODE_RUN32"]

PRODUCT_DB96 = _METAL["PRODUCT_DB96"]

_DB96_EPILOGUE = _METAL["_DB96_EPILOGUE"]

_DB96_EPILOGUE_SWIGLU_NVFP4 = _METAL["_DB96_EPILOGUE_SWIGLU_NVFP4"]

_DB96_EPILOGUE_SWIGLU_MXFP8 = _METAL["_DB96_EPILOGUE_SWIGLU_MXFP8"]

assert PRODUCT_DB96.count(_STORE) == 1 and PRODUCT_DB96.count(_DB96_EPILOGUE) == 1
PRODUCT_DB96_SWIGLU_NVFP4 = PRODUCT_DB96.replace(_DB96_EPILOGUE, _DB96_EPILOGUE_SWIGLU_NVFP4)
PRODUCT_DB96_SWIGLU_MXFP8 = PRODUCT_DB96.replace(_DB96_EPILOGUE, _DB96_EPILOGUE_SWIGLU_MXFP8)


def fused_swiglu_enabled():
    """Whether M5 NAX ``PRODUCT_WIDE`` fuses capped SwiGLU (and MXFP8 down-input quantization)
    directly into the ``gate_up`` epilogue. Default ON; ``MTPLX_INKLING_PROMPT_EXPERTS_FUSED_SWIGLU=0`` disables."""
    return os.environ.get(FUSED_SWIGLU_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def fused_swiglu_eligible(n_out, fp4, wide):
    """Whether ``product_swiglu`` can serve a ``gate_up`` matrix of ``n_out`` columns with tiling ``wide``."""
    if not fused_swiglu_enabled() or wide is None:
        return False
    sgm, sgn = wide
    if n_out <= 0 or n_out % 2 != 0 or n_out % (32 * sgn) != 0:
        return False
    if not fp4 and (sgn % 2 != 0 or sgm > 4):
        return False
    return True


#: (SGM, SGN) of the wide tiling by average pairs an expert (highest floor first); None keeps the narrow
#: kernel (64 x 64 a threadgroup, 64 deep a step). Default on M5 NAX is ``PRODUCT_DB96``
#: (``(3, 2)`` = ``BM=96, BN=64, BK=64``, 192 threads, 18.0 KiB double-buffered TG, software-pipelined
#: prefetch-before-MMA, 36 barriers, ``GX=32`` grid swizzle); ``MTPLX_INKLING_PROMPT_EXPERTS_DB96=0``
#: falls back to ``LEGACY_WIDE_PLAN`` (``PRODUCT_WIDE`` ``(2, 4)`` / ``(2, 2)``) for A/B bisecting.
DB96_PLAN = ((0, (DB96_SGM, DB96_SGN)),)
LEGACY_WIDE_PLAN = ((80, (2, 4)), (0, (2, 2)))
WIDE_PLAN = DB96_PLAN


def db96_grid(pairs, n_experts, n_out):
    """Swizzled ``(GX * 192, ceil(tiles_bound / GX) * (N / 64), 1)`` Metal launch grid for ``PRODUCT_DB96``."""
    tiles_bound = -(-pairs // BM_DB96) + n_experts
    n_col_tiles = n_out // BN_DB96
    n_tile_groups = -(-tiles_bound // GX_DB96)
    return (GX_DB96 * DB96_THREADS, n_tile_groups * n_col_tiles, 1)


def is_db96_wide(wide):
    """Whether ``wide`` selects the software-pipelined ``PRODUCT_DB96`` (``3 x 2``) kernel."""
    return wide is not None and tuple(wide) == (DB96_SGM, DB96_SGN)


def tiling(pairs, n_experts, n_out=None):
    """``(rows a tile, (SGM, SGN) or None)`` for a prompt chunk of ``pairs`` routed pairs.

    When ``n_out`` is given, skips any wide tile whose column block ``32 * SGN`` does not divide ``n_out``.
    """
    forced = os.environ.get("MTPLX_INKLING_PROMPT_EXPERT_TILES", "").strip().lower()
    if forced in ("narrow", "64"):
        return BM, None
    if forced == "db96":
        return BM_DB96, (DB96_SGM, DB96_SGN)
    if forced.count("x") == 1:
        sgm, sgn = (int(v) for v in forced.split("x"))
        return 32 * sgm, (sgm, sgn)
    per_expert = pairs / max(1, n_experts)
    plan = WIDE_PLAN if db96_enabled() else LEGACY_WIDE_PLAN
    for floor, shape in plan:
        if per_expert >= floor:
            if shape is not None and n_out is not None and int(n_out) % (32 * shape[1]) != 0:
                continue
            return (BM, None) if shape is None else (32 * shape[0], shape)
    return BM, None


@lru_cache(maxsize=None)
def _product_db96_kernel(mapped, rounded=None):
    """Software-pipelined ``BM=96, BN=64, BK=64`` M5 NAX expert product kernel."""
    header, _ = _installed_tile_header()
    source = PRODUCT_DB96
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if rounded is not None:
        source = source.replace(_STORE, _STORE_ROUNDED)
        if rounded == "scaled":
            inputs += ["outer", "expert_outer"]
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_db96" + ("_mapped" if mapped else "") + (f"_{rounded}" if rounded else ""),
        input_names=inputs,
        output_names=["y"],
        source=source,
        header=(
            header
            + DECODE
            + DECODE_RUN32
            + f"#define PROMPT_ROWMAP {int(mapped)}\n"
            + (f"#define ROUNDED_SCALED {int(rounded == 'scaled')}\n" if rounded else "")
        ),
    )


@lru_cache(maxsize=None)
def _product_db96_swiglu_kernel(mapped, fp4, gate_cap_lit, up_cap_lit):
    """Software-pipelined ``BM=96, BN=64, BK=64`` M5 NAX gate-up + fused capped SwiGLU kernel."""
    header, _ = _installed_tile_header()
    source = PRODUCT_DB96_SWIGLU_NVFP4 if fp4 else PRODUCT_DB96_SWIGLU_MXFP8
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if fp4:
        inputs += ["outer", "expert_outer"]
    safe_g = re.sub(r"[^0-9A-Za-z]", "x", str(gate_cap_lit))
    safe_u = re.sub(r"[^0-9A-Za-z]", "x", str(up_cap_lit))
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_db96_swiglu"
        + ("_mapped" if mapped else "")
        + f"_{'nvfp4' if fp4 else 'mxfp8'}_g{safe_g}_u{safe_u}",
        input_names=inputs,
        output_names=["y"],
        source=source,
        header=(
            header
            + DECODE
            + DECODE_RUN32
            + f"#define PROMPT_ROWMAP {int(mapped)}\n"
            + f"#define GATE_CAP {gate_cap_lit}\n"
            + f"#define UP_CAP {up_cap_lit}\n"
            + SWIGLU_EPILOGUE_HEADER
        ),
    )


@lru_cache(maxsize=None)
def _product_kernel(mapped, wide=None, rounded=None, stage_x=True):
    """``rounded``: None (float32 sums), "cast" (the sums rounded to O) or "scaled" (outer scale times the sum,
    rounded to O)."""
    header, _ = _installed_tile_header()
    source = PRODUCT_WIDE if wide else PRODUCT
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if rounded is not None:
        source = source.replace(_STORE, _STORE_ROUNDED)
        if rounded == "scaled":
            inputs += ["outer", "expert_outer"]
    stage_tag = ("" if stage_x else "_nosx") if wide else ""
    stage_def = f"#define STAGE_X {int(stage_x)}\n" if wide else ""
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_product" + ("_mapped" if mapped else "")
             + (f"_w{wide[0]}x{wide[1]}" if wide else "") + stage_tag + (f"_{rounded}" if rounded else ""),
        input_names=inputs,
        output_names=["y"],
        source=source,
        header=header + DECODE + (DECODE_PART if wide else "") + f"#define PROMPT_ROWMAP {int(mapped)}\n"
               + stage_def + (f"#define ROUNDED_SCALED {int(rounded == 'scaled')}\n" if rounded else ""),
    )


@lru_cache(maxsize=None)
def _affine_kernel(stage_x=True):
    header, _ = _installed_tile_header()
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_affine_product" + ("" if stage_x else "_nosx"),
        input_names=["x", "w", "s", "b", "tiles", "starts"],
        output_names=["y"],
        source=PRODUCT_WIDE_AFFINE.replace(_STORE, _STORE_ROUNDED),
        header=(
            header + DECODE + DECODE_PART + DECODE_AFFINE
            + f"#define PROMPT_ROWMAP 0\n#define ROUNDED_SCALED 0\n#define STAGE_X {int(stage_x)}\n"
        ),
    )


def affine_unserved(x, weight):
    """Why ``affine_product`` cannot serve ``x @ weight`` (an ``AffineWeight``), or None."""
    if not available()[0]:
        return "unavailable"
    if getattr(weight, "bits", None) != 4 or getattr(weight, "group_size", None) != 64:
        return "format"
    n_out, words = weight.codes.shape
    depth = words * 8
    if x.shape[-1] != depth or depth % 64 or n_out % 64 or x.dtype not in (mx.bfloat16, mx.float16):
        return "geometry"
    if weight.scales.dtype != x.dtype or weight.biases.dtype != x.dtype:
        return "scale_dtype"
    return None


def affine_product(x, weight):
    """``x @ dequantize(weight).T`` for a 4-bit, 64-group ``AffineWeight`` as one launch of the 2 x 2 tiling, in x's
    type: every output element summed in one order whatever the rows around it (width-independent)."""
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    rows, depth = flat.shape
    n_out = weight.codes.shape[0]
    tiles_n = -(-rows // BM)
    _count("affine.dense")
    (y,) = _affine_kernel(stage_x_enabled())(
        inputs=[flat, weight.codes.view(mx.uint8), weight.scales, weight.biases,
                mx.array([0, tiles_n], dtype=mx.int32), mx.array([0, rows], dtype=mx.int32)],
        template=[("T", flat.dtype), ("W", mx.bfloat16 if flat.dtype == mx.bfloat16 else mx.float16), ("FP4", True),
                  ("K", depth), ("N", n_out), ("E", 1), ("SGM", 2), ("SGN", 2), ("O", flat.dtype)],
        grid=((n_out // 64) * 128, tiles_n + 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, n_out)],
        output_dtypes=[flat.dtype],
    )
    return y.reshape(*lead, n_out)


@lru_cache(maxsize=None)
def _simd_product_kernel(mapped, rounded=None):
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if rounded == "scaled":
        inputs += ["outer", "expert_outer"]
    header = (
        "#include <metal_simdgroup_matrix>\n"
        + DECODE
        + f"#define PROMPT_ROWMAP {int(mapped)}\n"
        + f"#define SIMD_ROUNDED {int(rounded is not None)}\n"
        + f"#define ROUNDED_SCALED {int(rounded == 'scaled')}\n"
    )
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_simd"
        + ("_mapped" if mapped else "")
        + (f"_{rounded}" if rounded else ""),
        input_names=inputs,
        output_names=["y"],
        source=PRODUCT_SIMD,
        header=header,
    )


@lru_cache(maxsize=None)
def _simd_half_product_kernel(mapped, rounded=None, half_mma=False):
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if rounded == "scaled":
        inputs += ["outer", "expert_outer"]
    header = (
        "#include <metal_simdgroup_matrix>\n"
        + DECODE
        + f"#define PROMPT_ROWMAP {int(mapped)}\n"
        + f"#define SIMD_ROUNDED {int(rounded is not None)}\n"
        + f"#define ROUNDED_SCALED {int(rounded == 'scaled')}\n"
        + f"#define SIMD_HALF_MMA {int(bool(half_mma))}\n"
    )
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_simd_half"
        + ("_mma" if half_mma else "")
        + ("_mapped" if mapped else "")
        + (f"_{rounded}" if rounded else ""),
        input_names=inputs,
        output_names=["y"],
        source=PRODUCT_SIMD_HALF_STAGE,
        header=header,
    )


def simd_product(x, packed, tiles, starts, pairs, rowmap=None, rounded=None):
    """Portable simdgroup sorted MoE product (M1–M4 non-NAX and M5): BM=32, BN=64, BK=32,
    128 threads, direct ``rowmap`` reads, and optional fused outer-scale + cast epilogue
    ``rounded=(dtype, outer, expert_outer)``.

    For FP16 NVFP4 streams (default ON via ``MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE=1``),
    uses ``PRODUCT_SIMD_HALF_STAGE`` (halved 8.0 KiB ``half`` threadgroup staging + vectorized
    loads + float-operand MMA by default, or opt-in mixed half MMA with
    ``MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA=1``). All other dtypes/formats use
    ``PRODUCT_SIMD`` (15.5 KiB float staging + 256-entry NVFP4 LUT)."""
    fp4 = packed.mode == "nvfp4"
    n_experts, n_out, words = packed.codes.shape
    depth = words * (8 if fp4 else 4)
    if depth % BK_SIMD or n_out % BN_SIMD or x.shape[-1] != depth:
        raise ValueError(f"prompt expert simd product: shape {x.shape} against {packed.codes.shape}")
    use_half_stage = _simd_use_half_stage(x.dtype, fp4)
    use_half_mma = use_half_stage and simd_half_mma_enabled()
    route_tag = "simd_half_mma" if use_half_mma else ("simd_half" if use_half_stage else "simd")
    _count(f"{packed.mode}.{route_tag}.{'mapped' if rowmap is not None else 'sorted'}.{str(x.dtype).split('.')[-1]}")
    tiles_bound = -(-pairs // BM_SIMD) + n_experts
    inputs = [x.reshape(-1, depth)] + ([rowmap] if rowmap is not None else [])
    template = [("T", x.dtype), ("FP4", fp4), ("K", depth), ("N", n_out), ("E", n_experts)]
    extra, form, out_dtype = [], None, mx.float32
    if rounded is not None:
        out_dtype, outer, expert_outer = rounded
        form = "cast" if outer is None else "scaled"
        template += [("O", out_dtype)]
        if outer is not None:
            extra = [outer.reshape(-1), expert_outer.reshape(-1)]
    if use_half_stage:
        kern = _simd_half_product_kernel(rowmap is not None, form, half_mma=use_half_mma)
        template_use = [item for item in template if item[0] not in ("T", "FP4")]
    else:
        kern = _simd_product_kernel(rowmap is not None, form)
        template_use = template
    (y,) = kern(
        inputs=inputs + [packed.codes.view(mx.uint8), packed.scales, tiles, starts] + extra,
        template=template_use,
        grid=((n_out // BN_SIMD) * PRODUCT_THREADS, tiles_bound, 1),
        threadgroup=(PRODUCT_THREADS, 1, 1),
        output_shapes=[(pairs, n_out)],
        output_dtypes=[out_dtype],
    )
    return y


def product(x, packed, tiles, starts, pairs, rowmap=None, weights=mx.bfloat16, wide=None, rounded=None):
    """float32 ``(pairs, N)``: every sorted pair's row of ``x`` (through ``rowmap`` when given, else the
    pair's own row) times its expert's ``packed`` weight (``model.PackedExperts``, NVFP4 or MXFP8).
    ``wide``: ``(SGM, SGN)`` from ``tiling`` (the sort's tiles must be cut at ``32 SGM`` rows), else the
    narrow kernel (64-row tiles). ``rounded``: ``(dtype, outer, expert_outer)`` returns ``dtype`` values instead
    of the float32 sums: ``outer[i] * expert_outer[e]`` times each sum (``i`` the pair's row through ``rowmap``,
    else its sorted position; ``e`` its expert), rounded once; with ``outer`` None, the sums rounded."""
    fp4 = packed.mode == "nvfp4"
    n_experts, n_out, words = packed.codes.shape
    depth = words * (8 if fp4 else 4)
    cols = 32 * wide[1] if wide else BN
    if depth % BK or n_out % cols or x.shape[-1] != depth:
        raise ValueError(f"prompt expert product: shape {x.shape} against {packed.codes.shape}")
    use_db96 = is_db96_wide(wide)
    if use_db96:
        _count(f"{packed.mode}.db96.{'mapped' if rowmap is not None else 'sorted'}.{str(x.dtype).split('.')[-1]}")
        inputs = [x.reshape(-1, depth)] + ([rowmap] if rowmap is not None else [])
        template = [("T", x.dtype), ("W", weights), ("FP4", fp4), ("K", depth), ("N", n_out), ("E", n_experts)]
        extra, form, out_dtype = [], None, mx.float32
        if rounded is not None:
            out_dtype, outer, expert_outer = rounded
            form = "cast" if outer is None else "scaled"
            template += [("O", out_dtype)]
            if outer is not None:
                extra = [outer.reshape(-1), expert_outer.reshape(-1)]
        (y,) = _product_db96_kernel(rowmap is not None, form)(
            inputs=inputs + [packed.codes.view(mx.uint8), packed.scales, tiles, starts] + extra,
            template=template,
            grid=db96_grid(pairs, n_experts, n_out),
            threadgroup=(DB96_THREADS, 1, 1),
            output_shapes=[(pairs, n_out)],
            output_dtypes=[out_dtype],
        )
        return y
    _count(f"{packed.mode}.{'mapped' if rowmap is not None else 'sorted'}.{str(x.dtype).split('.')[-1]}"
           + (f".w{wide[0]}x{wide[1]}" if wide else ""))
    rows_a_tile = 32 * wide[0] if wide else BM
    threads = 32 * wide[0] * wide[1] if wide else PRODUCT_THREADS
    tiles_bound = -(-pairs // rows_a_tile) + n_experts
    inputs = [x.reshape(-1, depth)] + ([rowmap] if rowmap is not None else [])
    template = [("T", x.dtype), ("W", weights), ("FP4", fp4), ("K", depth), ("N", n_out), ("E", n_experts)]
    if wide:
        template += [("SGM", wide[0]), ("SGN", wide[1])]
    extra, form, out_dtype = [], None, mx.float32
    if rounded is not None:
        out_dtype, outer, expert_outer = rounded
        form = "cast" if outer is None else "scaled"
        template += [("O", out_dtype)]
        if outer is not None:
            extra = [outer.reshape(-1), expert_outer.reshape(-1)]
    (y,) = _product_kernel(rowmap is not None, wide, form, stage_x_enabled() if wide else True)(
        inputs=inputs + [packed.codes.view(mx.uint8), packed.scales, tiles, starts] + extra,
        template=template,
        grid=((n_out // cols) * threads, tiles_bound, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(pairs, n_out)],
        output_dtypes=[out_dtype],
    )
    return y


@lru_cache(maxsize=None)
def _product_swiglu_kernel(mapped, wide, fp4, gate_cap_lit, up_cap_lit, stage_x=True):
    header, _ = _installed_tile_header()
    source = PRODUCT_WIDE_SWIGLU_NVFP4 if fp4 else PRODUCT_WIDE_SWIGLU_MXFP8
    inputs = (["x", "rowmap"] if mapped else ["x"]) + ["w", "s", "tiles", "starts"]
    if fp4:
        inputs += ["outer", "expert_outer"]
    safe_g = re.sub(r"[^0-9A-Za-z]", "x", str(gate_cap_lit))
    safe_u = re.sub(r"[^0-9A-Za-z]", "x", str(up_cap_lit))
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_expert_swiglu"
        + ("_mapped" if mapped else "")
        + f"_w{wide[0]}x{wide[1]}"
        + ("" if stage_x else "_nosx")
        + f"_{'nvfp4' if fp4 else 'mxfp8'}_g{safe_g}_u{safe_u}",
        input_names=inputs,
        output_names=["y"],
        source=source,
        header=(
            header
            + DECODE
            + DECODE_PART
            + f"#define PROMPT_ROWMAP {int(mapped)}\n"
            + f"#define STAGE_X {int(stage_x)}\n"
            + f"#define GATE_CAP {gate_cap_lit}\n"
            + f"#define UP_CAP {up_cap_lit}\n"
            + SWIGLU_EPILOGUE_HEADER
        ),
    )


def product_swiglu(
    x,
    packed,
    tiles,
    starts,
    pairs,
    *,
    gate_cap_lit,
    up_cap_lit,
    stream_dtype,
    out_dtype=None,
    rowmap=None,
    weights=mx.bfloat16,
    wide=(2, 2),
    outer=None,
    expert_outer=None,
):
    """M5 NAX ``gate_up`` product with fused capped SwiGLU epilogue (``PRODUCT_WIDE``).

    * For **NVFP4** (``packed.mode == "nvfp4"``): applies outer scale, rounds to ``stream_dtype``,
      computes exact capped SwiGLU, and writes ``(pairs, N // 2)`` in ``stream_dtype`` — halving
      intermediate traffic vs writing ``raw13`` and removing transcendentals from down quantization.
    * For **MXFP8** (``packed.mode == "mxfp8"``): fuses capped SwiGLU AND exact 32-element MXFP8
      down-input quantization directly into ``PRODUCT_WIDE``, emitting ``(pairs, 1, N // 2)`` in
      ``out_dtype`` (default ``stream_dtype``) in one single launch.
    """
    fp4 = packed.mode == "nvfp4"
    if not fused_swiglu_eligible(packed.codes.shape[1], fp4, wide):
        raise ValueError(
            f"prompt expert product_swiglu ineligible: mode={packed.mode} shape={packed.codes.shape} wide={wide}"
        )
    n_experts, n_out, words = packed.codes.shape
    depth = words * (8 if fp4 else 4)
    cols = 32 * wide[1]
    if depth % BK or n_out % cols or x.shape[-1] != depth:
        raise ValueError(f"prompt expert product_swiglu: shape {x.shape} against {packed.codes.shape}")
    if fp4 and (outer is None or expert_outer is None):
        raise ValueError("prompt expert product_swiglu (nvfp4) requires outer and expert_outer")
    use_db96 = is_db96_wide(wide)
    if use_db96:
        _count(
            f"{packed.mode}.db96.swiglu.{'mapped' if rowmap is not None else 'sorted'}"
            f".{str(x.dtype).split('.')[-1]}"
        )
        inputs = [x.reshape(-1, depth)] + ([rowmap] if rowmap is not None else [])
        inputs += [packed.codes.view(mx.uint8), packed.scales, tiles, starts]
        template = [
            ("T", x.dtype),
            ("W", weights),
            ("FP4", fp4),
            ("K", depth),
            ("N", n_out),
            ("E", n_experts),
            ("O", stream_dtype),
        ]
        if fp4:
            inputs += [outer.reshape(-1), expert_outer.reshape(-1)]
            out_shape = (pairs, n_out // 2)
            resolved_out_dtype = stream_dtype
        else:
            resolved_out_dtype = out_dtype or stream_dtype
            template.append(("M_OUT", resolved_out_dtype))
            out_shape = (pairs, 1, n_out // 2)
        (y,) = _product_db96_swiglu_kernel(rowmap is not None, fp4, gate_cap_lit, up_cap_lit)(
            inputs=inputs,
            template=template,
            grid=db96_grid(pairs, n_experts, n_out),
            threadgroup=(DB96_THREADS, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[resolved_out_dtype],
        )
        return y
    _count(
        f"{packed.mode}.swiglu.{'mapped' if rowmap is not None else 'sorted'}"
        f".{str(x.dtype).split('.')[-1]}.w{wide[0]}x{wide[1]}"
    )
    rows_a_tile = 32 * wide[0]
    threads = 32 * wide[0] * wide[1]
    tiles_bound = -(-pairs // rows_a_tile) + n_experts
    inputs = [x.reshape(-1, depth)] + ([rowmap] if rowmap is not None else [])
    inputs += [packed.codes.view(mx.uint8), packed.scales, tiles, starts]
    template = [
        ("T", x.dtype),
        ("W", weights),
        ("FP4", fp4),
        ("K", depth),
        ("N", n_out),
        ("E", n_experts),
        ("SGM", wide[0]),
        ("SGN", wide[1]),
        ("O", stream_dtype),
    ]
    if fp4:
        inputs += [outer.reshape(-1), expert_outer.reshape(-1)]
        out_shape = (pairs, n_out // 2)
        resolved_out_dtype = stream_dtype
    else:
        resolved_out_dtype = out_dtype or stream_dtype
        template.append(("M_OUT", resolved_out_dtype))
        out_shape = (pairs, 1, n_out // 2)
    (y,) = _product_swiglu_kernel(rowmap is not None, wide, fp4, gate_cap_lit, up_cap_lit, stage_x_enabled())(
        inputs=inputs,
        template=template,
        grid=((n_out // cols) * threads, tiles_bound, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[resolved_out_dtype],
    )
    return y
