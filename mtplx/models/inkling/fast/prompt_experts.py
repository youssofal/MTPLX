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
from .. import launch_limits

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

SORT = """
    // Template constants: E experts, TOP pairs a row, BM rows a tile. P pairs from the input's shape.
    threadgroup atomic_int filled[E];
    threadgroup int first[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint n = threads_per_threadgroup.x;
    const uint P = uint(experts_shape[0]);
    for (uint e = t; e < uint(E); e += n)
        atomic_store_explicit(&filled[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < P; p += n)
        atomic_fetch_add_explicit(&filled[experts[p]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        int row = 0;
        int tile = 0;
        for (uint e = 0; e < uint(E); ++e) {
            const int size = atomic_load_explicit(&filled[e], memory_order_relaxed);
            starts[e] = row;
            tiles[e] = tile;
            first[e] = row;
            row += size;
            tile += (size + BM - 1) / BM;
        }
        starts[E] = row;
        tiles[E] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < uint(E); e += n)
        atomic_store_explicit(&filled[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < P; p += n) {
        const uint e = experts[p];
        const uint at = uint(first[e] + atomic_fetch_add_explicit(&filled[e], 1, memory_order_relaxed));
        order[at] = p;
        rows[at] = p / uint(TOP);
        sorted_experts[at] = e;
        inverse[p] = at;
    }
"""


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
SORT_HIST = """
    // Template constants: E experts (E <= 256). P pairs from experts_shape[0].
    threadgroup atomic_uint hist[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.x;
    const uint P = uint(experts_shape[0]);
    if (t < uint(E))
        atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = b * 256u + t;
    if (p < P)
        atomic_fetch_add_explicit(&hist[experts[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(E))
        block_counts[b * uint(E) + t] = int(atomic_load_explicit(&hist[t], memory_order_relaxed));
"""

SORT_SCAN = """
    // Template constants: E experts (E <= 256), BM rows a tile. B blocks from block_counts_shape[0].
    const uint e = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nsg = threads_per_threadgroup.x / 32u;
    const uint B = uint(block_counts_shape[0]);
    int running = 0;
    if (e < uint(E)) {
        for (uint b = 0u; b < B; ++b) {
            const uint at = b * uint(E) + e;
            const int c = block_counts[at];
            block_offsets[at] = running;
            running += c;
        }
    }
    const int my_count = (e < uint(E)) ? running : 0;
    const int my_tiles = (e < uint(E)) ? (my_count + BM - 1) / BM : 0;
    const int sg_c_pref = simd_prefix_exclusive_sum(my_count);
    const int sg_t_pref = simd_prefix_exclusive_sum(my_tiles);
    threadgroup int sg_c_tot[8];
    threadgroup int sg_t_tot[8];
    if (lane == 31u) {
        sg_c_tot[sg] = sg_c_pref + my_count;
        sg_t_tot[sg] = sg_t_pref + my_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const int c_val = lane < nsg ? sg_c_tot[lane] : 0;
        const int t_val = lane < nsg ? sg_t_tot[lane] : 0;
        const int c_base = simd_prefix_exclusive_sum(c_val);
        const int t_base = simd_prefix_exclusive_sum(t_val);
        if (lane < nsg) {
            sg_c_tot[lane] = c_base;
            sg_t_tot[lane] = t_base;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int start_e = sg_c_tot[sg] + sg_c_pref;
    const int tile_e = sg_t_tot[sg] + sg_t_pref;
    if (e < uint(E)) {
        starts[e] = start_e;
        tiles[e] = tile_e;
    }
    if (e == uint(E - 1)) {
        starts[E] = start_e + my_count;
        tiles[E] = tile_e + my_tiles;
    }
"""

SORT_SCATTER = """
    // Template constants: E experts (E <= 256), TOP pairs a row. P pairs from experts_shape[0].
    threadgroup atomic_uint cursor[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.x;
    const uint P = uint(experts_shape[0]);
    if (t < uint(E))
        atomic_store_explicit(&cursor[t], uint(starts[t] + block_offsets[b * uint(E) + t]), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = b * 256u + t;
    if (p < P) {
        const uint e = experts[p];
        const uint at = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        order[at] = p;
        rows[at] = p / uint(TOP);
        sorted_experts[at] = e;
        inverse[p] = at;
    }
"""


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

DECODE = """
constant float mtplx_e2m1_table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
// A 4-bit E2M1 code (sign, two exponent bits, one mantissa bit), branchless table lookup.
inline float mtplx_e2m1(uint code) {
    return mtplx_e2m1_table[code & 0xFu];
}
// An 8-bit E4M3 code (sign, four exponent bits biased by 7, three mantissa bits), decoded as MLX decodes it:
// no infinity and no NaN (0x7F is 480, 0x80 is -0). Branchless half-precision bit unpack x 256.0f
// (verified bit-exact across all 256 byte values, including subnormals).
inline float mtplx_e4m3(uint code) {
    return float(as_type<half>(ushort(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8)))) * 256.0f;
}
// An 8-bit E8M0 scale, decoded as MLX decodes it: 2^(code - 127), code 0 the float32 2^-127, 0xFF infinity.
inline float mtplx_e8m0(uint code) {
    return code == 0u ? as_type<float>(0x00400000u) : as_type<float>(code << 23);
}

// Thirty-two consecutive weights of one output column, decoded from their codes and group scales into `to`
// (each decoded weight is exact in W: at most 6 significant bits).
template <typename W, bool NV>
inline void mtplx_decode_run(const device uint8_t* codes, const device uint8_t* scales, threadgroup W* to) {
    if (NV) {
        // 16 bytes of codes, two nibbles a byte (the low one first), a scale per 16 weights
        const uint4 word = *(const device uint4*)codes;
        const float first = mtplx_e4m3(scales[0]);
        const float second = mtplx_e4m3(scales[1]);
        for (short e = 0; e < 32; ++e) {
            const uint lane_word = e < 8 ? word.x : e < 16 ? word.y : e < 24 ? word.z : word.w;
            const uint nib = (lane_word >> ((e & 7) * 4)) & 0xFu;
            to[e] = W((e < 16 ? first : second) * mtplx_e2m1(nib));
        }
    } else {
        // 32 bytes of codes, one scale for all of them
        const float scale = mtplx_e8m0(scales[0]);
        const device uint* words = (const device uint*)codes;
        for (short e = 0; e < 32; ++e)
            to[e] = W(scale * mtplx_e4m3((words[e >> 2] >> ((e & 3) * 8)) & 0xFFu));
    }
}
"""

PRODUCT = """
    // T: the input rows' type; W: the decoded weights' type; FP4; K: the reduction; N: output columns;
    // E: experts; PROMPT_ROWMAP: the input rows are read through `rowmap`. Writes float32 sums in
    // sorted-row order. A threadgroup is 4 simdgroups over a 64 x 64 output block (2 x 2 of 32 x 32);
    // the reduction runs 64 deep a block, 32 deep a multiply (two 16-deep fragments), ascending.
    enum : short { BLOCK = 64, DEEP = 64, PART = 32, FRAGS = 2, STRIDE = DEEP + 16 / short(sizeof(W)) };
    threadgroup W decoded[BLOCK * STRIDE];

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {                                // the expert whose run holds this tile
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BLOCK;
    const int live = min(int(BLOCK), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BLOCK;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = PART * short(group_id >> 1);
    const short own_col = PART * short(group_id & 1);
    const bool busy = live > own_row;

    // The four input rows this lane feeds to every multiply (two of each 16-row fragment), fixed for the
    // whole reduction; a row past the run feeds zeros.
    const short2 place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + place.x;
    }

    // The weights this thread decodes: one column of the block, 32 of every 64 deep.
    const uint me = thread_position_in_threadgroup.x;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + (me >> 1);
    const int code_bytes = FP4 ? K / 2 : K;
    const int run_codes = FP4 ? 16 : 32;
    const int run_scales = FP4 ? 2 : 1;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * code_bytes + (me & 1u) * run_codes;
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32)) + (me & 1u) * run_scales;
    threadgroup W* my_run = decoded + (me >> 1) * STRIDE + (me & 1u) * 32;

    using SumTile = NAXTile<float, FRAGS, FRAGS>;
    using RowTile = NAXTile<T, FRAGS, FRAGS>;
    using WeightTile = NAXTile<W, FRAGS, FRAGS>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    for (int depth = 0; depth < K; depth += DEEP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mtplx_decode_run<W, bool(FP4)>(my_codes, my_scales, my_run);
        my_codes += 2 * run_codes;
        my_scales += 2 * run_scales;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!busy)
            continue;
        for (short part = 0; part < DEEP; part += PART) {
            // the simdgroup's 32 output columns, this part's 32 deep, as stored (column-major rows)
            WeightTile weights_in;
            weights_in.template load<W, STRIDE, 1>(decoded + own_col * STRIDE + part);
            // fragment (r, d): this lane's two rows of row fragment r, four values from column
            // 16 d + place.x of this part
            RowTile rows_in;
            for (short f = 0; f < FRAGS * FRAGS; ++f) {
                thread auto& frag = rows_in.frag_at(f >> 1, f & 1);
                const int column = depth + part + (f & 1) * 16;
                for (short e = 0; e < 8; ++e) {
                    const short q = (f >> 1) * 2 + (e >> 2);
                    frag[e] = real[q] ? feed[q][column + (e & 3)] : T(0);
                }
            }
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
    }
    if (busy) {
        for (short f = 0; f < FRAGS * FRAGS; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }
"""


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


PRODUCT_WIDE = """
#ifndef STAGE_X
#define STAGE_X 1
#endif
    enum : short { BMW = 32 * SGM, BNW = 32 * SGN, DEEPW = 32,
                   STRIDEW = DEEPW + 16 / short(sizeof(W)),
                   STRIDEX = DEEPW + 16 / short(sizeof(T)),
                   PER = 32 / SGM };   // weights a thread decodes a step: one column's PER consecutive weights
#if STAGE_X
    threadgroup MtplxWideStage<W, T, BNW, STRIDEW, BMW, STRIDEX> stage;
#else
    threadgroup W decoded[2][BNW * STRIDEW];
#endif

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {                                // the expert whose run holds this tile
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMW;
    const int live = min(int(BMW), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNW;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 32 * short(group_id / SGN);
    const short own_col = 32 * short(group_id % SGN);
    const bool busy = live > own_row;

    // The weights this thread decodes each step: column `me / SGM` of the block, PER deep from `(me % SGM) PER`.
    const uint me = thread_position_in_threadgroup.x;
    const uint my_col = me / uint(SGM);
    const uint my_part = me % uint(SGM);
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + my_col;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + my_part * (FP4 ? PER / 2 : PER);
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32));

    using SumTile = NAXTile<float, 2, 2>;
    using RowTile = NAXTile<T, 2, 2>;
    using WeightTile = NAXTile<W, 2, 2>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    constexpr int steps = K / DEEPW;
#if STAGE_X
    threadgroup W* my_run = stage.w + my_col * STRIDEW + my_part * PER;
    constexpr bool fast_x_stage = (DEEPW % SGN) == 0 && ((DEEPW / SGN) % 4) == 0;
    constexpr short XPER = fast_x_stage ? (DEEPW / SGN) : 4;
    const uint my_xr = fast_x_stage ? (me / uint(SGN)) : 0u;
    const uint my_xc = fast_x_stage ? ((me % uint(SGN)) * uint(XPER)) : 0u;
    const bool my_x_live = fast_x_stage && (int(my_xr) < live);
#if PROMPT_ROWMAP
    const uint my_x_row = my_x_live ? rowmap[first_row + int(my_xr)] : 0u;
#else
    const uint my_x_row = my_x_live ? uint(first_row + int(my_xr)) : 0u;
#endif
    const device T* my_x = x + size_t(my_x_row) * K + my_xc;
    threadgroup T* my_x_dst = stage.x + my_xr * STRIDEX + my_xc;

    for (int step = 0; step < steps; ++step) {
        const MtplxPackedPart<bool(FP4), PER> w_part = mtplx_load_part<bool(FP4), PER>(
            my_codes + step * (FP4 ? DEEPW / 2 : DEEPW),
            my_scales[(step * DEEPW + int(my_part) * PER) / (FP4 ? 16 : 32)]);
        if constexpr (fast_x_stage) {
            constexpr short XBYTES = XPER * short(sizeof(T));
            if constexpr ((XBYTES % 16) == 0) {
                constexpr short XV = XBYTES / 16;
                threadgroup uint4* xdst = reinterpret_cast<threadgroup uint4*>(my_x_dst);
                if (my_x_live) {
                    const device uint4* xsrc = reinterpret_cast<const device uint4*>(my_x + step * DEEPW);
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = xsrc[i];
                } else {
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = uint4(0);
                }
            } else {
                constexpr short XV = XPER / 4;
                threadgroup vec<T, 4>* xdst = reinterpret_cast<threadgroup vec<T, 4>*>(my_x_dst);
                if (my_x_live) {
                    const device vec<T, 4>* xsrc = reinterpret_cast<const device vec<T, 4>*>(my_x + step * DEEPW);
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = xsrc[i];
                } else {
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = vec<T, 4>(0);
                }
            }
        } else {
            constexpr uint NT = uint(32 * SGM * SGN);
            for (uint idx = me; idx < uint(BMW * (DEEPW / 4)); idx += NT) {
                const uint xr = idx >> 3;
                const uint xc = (idx & 7u) * 4u;
                threadgroup vec<T, 4>* xdst = reinterpret_cast<threadgroup vec<T, 4>*>(stage.x + xr * STRIDEX + xc);
                if (int(xr) < live) {
#if PROMPT_ROWMAP
                    const uint x_row = rowmap[first_row + int(xr)];
#else
                    const uint x_row = uint(first_row + int(xr));
#endif
                    *xdst = *reinterpret_cast<const device vec<T, 4>*>(x + size_t(x_row) * K + step * DEEPW + xc);
                } else {
                    *xdst = vec<T, 4>(0);
                }
            }
        }
        mtplx_unpack_part<W, bool(FP4), PER>(w_part, my_run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            WeightTile weights_in;
            weights_in.template load<W, STRIDEW, 1>(stage.w + own_col * STRIDEW);
            RowTile rows_in;
            rows_in.template load<T, STRIDEX, 1>(stage.x + own_row * STRIDEX);
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
        if (step + 1 < steps)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    const short2 load_place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + load_place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + load_place.x;
    }
    threadgroup W* my_run[2] = {decoded[0] + my_col * STRIDEW + my_part * PER,
                                decoded[1] + my_col * STRIDEW + my_part * PER};
    typedef vec<T, 4> four_t;      // four consecutive values of one input row, one load
    mtplx_unpack_part<W, bool(FP4), PER>(
        mtplx_load_part<bool(FP4), PER>(my_codes, my_scales[(my_part * PER) / (FP4 ? 16 : 32)]),
        my_run[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 0; step < steps; ++step) {
        if (busy) {
            WeightTile weights_in;
            weights_in.template load<W, STRIDEW, 1>(decoded[step & 1] + own_col * STRIDEW);
            RowTile rows_in;
            const int column = step * DEEPW;
            for (short f = 0; f < 4; ++f) {
                thread auto& frag = rows_in.frag_at(f >> 1, f & 1);
                for (short pair_row = 0; pair_row < 2; ++pair_row) {
                    const short q = (f >> 1) * 2 + pair_row;
                    const four_t v = real[q] ? reinterpret_cast<const device four_t*>(feed[q] + column + (f & 1) * 16)[0]
                                             : four_t(0);
                    for (short e = 0; e < 4; ++e)
                        frag[pair_row * 4 + e] = v[e];
                }
            }
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
        if (step + 1 < steps) {
            const int next = (step + 1) * DEEPW;
            mtplx_unpack_part<W, bool(FP4), PER>(
                mtplx_load_part<bool(FP4), PER>(
                    my_codes + (FP4 ? next / 2 : next),
                    my_scales[(next + int(my_part) * PER) / (FP4 ? 16 : 32)]),
                my_run[(step + 1) & 1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }
"""

DECODE_PART = """
template <typename W, typename T, short BNW, short STRIDEW, short BMW, short STRIDEX>
struct alignas(16) MtplxWideStage {
    alignas(16) W w[BNW * STRIDEW];
    alignas(16) T x[BMW * STRIDEX];
};

// PER consecutive weights of one output column, inside one scale group, split into a non-blocking
// vectorized device load (mtplx_load_part) and register-direct branchless half2 unpack + vec4
// threadgroup store (mtplx_unpack_part) so DRAM weight fetches overlap NAX MMA latency.
// Both NVFP4 (half2 nibble unpack x 16384) and MXFP8 (half2 byte unpack x 256, overflow-safe for
// scale >= 247) are bit-exact across all 256 x 16 / 256 x 256 (scale, code) pairs.
template <bool NV, short PER>
struct MtplxPackedPart {
    uint words[NV ? (PER / 8) : (PER / 4)];
    uint8_t scale;
};

template <bool NV, short PER>
inline MtplxPackedPart<NV, PER> mtplx_load_part(const device uint8_t* codes, uint8_t scale_code) {
    MtplxPackedPart<NV, PER> p;
    constexpr short NW = NV ? (PER / 8) : (PER / 4);
    if constexpr (NW == 4) {
        const uint4 v = *reinterpret_cast<const device uint4*>(codes);
        p.words[0] = v.x; p.words[1] = v.y; p.words[2] = v.z; p.words[3] = v.w;
    } else if constexpr (NW == 2) {
        const uint2 v = *reinterpret_cast<const device uint2*>(codes);
        p.words[0] = v.x; p.words[1] = v.y;
    } else {
        const device uint* ptr = reinterpret_cast<const device uint*>(codes);
        for (short b = 0; b < NW; ++b)
            p.words[b] = ptr[b];
    }
    p.scale = scale_code;
    return p;
}

template <typename W, bool NV, short PER>
inline void mtplx_unpack_part(const thread MtplxPackedPart<NV, PER>& part, threadgroup W* to) {
    if constexpr (NV) {
        const float scale_16k = mtplx_e4m3(part.scale) * 16384.0f;
        for (short b = 0; b < PER / 8; ++b) {
            const uint word = part.words[b];
            const float2 f04 = float2(as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12))) * scale_16k;
            const float2 f15 = float2(as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8))) * scale_16k;
            const float2 f26 = float2(as_type<half2>(((word & 0x07000700u) << 1) | ((word & 0x08000800u) << 4))) * scale_16k;
            const float2 f37 = float2(as_type<half2>(((word & 0x70007000u) >> 3) | (word & 0x80008000u))) * scale_16k;
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 0) = vec<W, 4>(W(f04.x), W(f15.x), W(f26.x), W(f37.x));
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 4) = vec<W, 4>(W(f04.y), W(f15.y), W(f26.y), W(f37.y));
        }
    } else {
        if (part.scale < 247u) {
            const float scale_256 = mtplx_e8m0(part.scale) * 256.0f;
            for (short b = 0; b < PER / 4; ++b) {
                const uint word = part.words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * scale_256;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * scale_256;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(f02.x), W(f13.x), W(f02.y), W(f13.y));
            }
        } else {
            const float scale = mtplx_e8m0(part.scale);
            for (short b = 0; b < PER / 4; ++b) {
                const uint word = part.words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * 256.0f;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * 256.0f;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(scale * f02.x), W(scale * f13.x), W(scale * f02.y), W(scale * f13.y));
            }
        }
    }
}

template <typename W, bool NV, short PER>
inline void mtplx_decode_part(const device uint8_t* codes, uint8_t scale_code, threadgroup W* to) {
    mtplx_unpack_part<W, NV, PER>(mtplx_load_part<NV, PER>(codes, scale_code), to);
}
"""

#: Portable simdgroup_float8x8 wide-tile sorted MoE prefill product for M1–M4 non-NAX GPUs
#: (also valid on M5): BM=32 rows x BN=64 cols x BK=32 deep, 4 simdgroups (128 threads),
#: exact 256-entry threadgroup NVFP4 LUT, direct rowmap reads (zero sorted activation copy),
#: and coalesced threadgroup-staged store with optional fused outer-scale + cast epilogue.
#: Threadgroup memory: 32*36*4 (4.5 KB) + 64*36*4 (9.0 KB) + 256*8 (2.0 KB) = 15.5 KB (<= 32 KB).
PRODUCT_SIMD = """
    enum : short { BMS = 32, BNS = 64, BKS = 32, STRIDE_S = 36 };
    threadgroup float xs[BMS * STRIDE_S];
    threadgroup float ws[BNS * STRIDE_S];
    threadgroup float2 nvfp4_lut[FP4 ? 256 : 1];

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMS;
    const int live = min(int(BMS), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNS;
    const uint me = thread_position_in_threadgroup.x;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 16 * short(sg >> 1);
    const short own_col = 32 * short(sg & 1);

    if (FP4) {
        for (uint b_ = me; b_ < 256u; b_ += 128u)
            nvfp4_lut[b_] = float2(mtplx_e2m1(b_ & 0xFu), mtplx_e2m1(b_ >> 4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint xr = me >> 2;
    const uint xc = (me & 3u) * 8u;
    const bool x_live = int(xr) < live;
#if PROMPT_ROWMAP
    const uint x_row = x_live ? rowmap[first_row + int(xr)] : 0u;
#else
    const uint x_row = x_live ? uint(first_row + int(xr)) : 0u;
#endif
    const device T* my_x = x + size_t(x_row) * K + xc;

    const uint wc = me >> 1;
    const uint half_k = me & 1u;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + wc;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + half_k * (FP4 ? 8 : 16);
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32));
    threadgroup float* my_w = ws + wc * STRIDE_S + half_k * 16;

    simdgroup_float8x8 acc[2][4];
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = simdgroup_float8x8(0.0f);

    constexpr int steps = K / BKS;
    for (int step = 0; step < steps; ++step) {
        const int depth = step * BKS;
        threadgroup float* xdst = xs + xr * STRIDE_S + xc;
        if (x_live) {
            for (short i = 0; i < 8; ++i)
                xdst[i] = static_cast<float>(my_x[depth + i]);
        } else {
            for (short i = 0; i < 8; ++i)
                xdst[i] = 0.0f;
        }
        if (FP4) {
            const float sc = mtplx_e4m3(my_scales[step * 2 + int(half_k)]);
            const device uint8_t* ptr = my_codes + step * 16;
            for (short j = 0; j < 8; ++j) {
                const float2 pair = nvfp4_lut[ptr[j]];
                my_w[2 * j + 0] = sc * pair.x;
                my_w[2 * j + 1] = sc * pair.y;
            }
        } else {
            const float sc = mtplx_e8m0(my_scales[step]);
            const device uint8_t* ptr = my_codes + step * 32;
            for (short j = 0; j < 16; ++j)
                my_w[j] = sc * mtplx_e4m3(ptr[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short kk = 0; kk < BKS; kk += 8) {
            simdgroup_float8x8 a[2], b[4];
            for (short m = 0; m < 2; ++m)
                simdgroup_load(a[m], xs + (own_row + m * 8) * STRIDE_S + kk, STRIDE_S, ulong2(0, 0), false);
            for (short n = 0; n < 4; ++n)
                simdgroup_load(b[n], ws + (own_col + n * 8) * STRIDE_S + kk, STRIDE_S, ulong2(0, 0), true);
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], a[m], b[n], acc[m][n]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse ws (64 * 36 = 2,304 floats >= 32 * 64 = 2,048 floats) to stage coalesced output stores.
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            simdgroup_store(acc[m][n], ws + (own_row + m * 8) * BNS + (own_col + n * 8), BNS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = me; idx < uint(live) * uint(BNS); idx += 128u) {
        const int r = int(idx >> 6);
        const int c = int(idx & 63u);
        const size_t at = size_t(first_row + r) * N + size_t(first_col + c);
        const float val = ws[idx];
#if SIMD_ROUNDED
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
        const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
        const float scale = outer[first_row + r] * expert_outer[expert];
#endif
        y[at] = static_cast<O>(val * scale);
#else
        y[at] = static_cast<O>(val);
#endif
#else
        y[at] = val;
#endif
    }
"""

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
PRODUCT_SIMD_HALF_STAGE = """
    enum : short { BMS = 32, BNS = 64, BKS = 32, STRIDE_H = 40 };
    threadgroup union {
        struct {
            half xs[BMS * STRIDE_H];
            half ws[BNS * STRIDE_H];
        } stage;
        float out_stage[BMS * BNS];
        uint4 _align16;
    } tg;

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMS;
    const int live = min(int(BMS), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNS;
    const uint me = thread_position_in_threadgroup.x;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 16 * short(sg >> 1);
    const short own_col = 32 * short(sg & 1);

    const uint xr = me >> 2;
    const uint xc = (me & 3u) * 8u;
    const bool x_live = int(xr) < live;
#if PROMPT_ROWMAP
    const uint x_row = x_live ? rowmap[first_row + int(xr)] : 0u;
#else
    const uint x_row = x_live ? uint(first_row + int(xr)) : 0u;
#endif
    const device uint4* a_src = reinterpret_cast<const device uint4*>(x + size_t(x_row) * size_t(K) + xc);
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(tg.stage.xs + xr * STRIDE_H + xc);

    const uint wc = me >> 1;
    const uint half_k = me & 1u;
    const size_t weight_row = size_t(expert) * size_t(N) + size_t(first_col) + wc;
    const device uint2* w_src = reinterpret_cast<const device uint2*>(
        (const device uint8_t*)w + weight_row * size_t(K / 2) + half_k * 8u);
    const device uint8_t* s_src = s + weight_row * size_t(K / 16) + half_k;
    threadgroup half4* b_dst = reinterpret_cast<threadgroup half4*>(tg.stage.ws + wc * STRIDE_H + half_k * 16u);

    simdgroup_float8x8 acc[2][4];
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = simdgroup_float8x8(0.0f);

    constexpr int steps = K / BKS;
    for (int step = 0; step < steps; ++step) {
        const uint4 av = x_live ? a_src[step * 4] : uint4(0u);
        const uint2 words = w_src[step * 2];
        const float sc = mtplx_e4m3(s_src[step * 2]);
        const half4 b0(half(mtplx_e2m1(words.x) * sc),
                       half(mtplx_e2m1(words.x >> 4) * sc),
                       half(mtplx_e2m1(words.x >> 8) * sc),
                       half(mtplx_e2m1(words.x >> 12) * sc));
        const half4 b1(half(mtplx_e2m1(words.x >> 16) * sc),
                       half(mtplx_e2m1(words.x >> 20) * sc),
                       half(mtplx_e2m1(words.x >> 24) * sc),
                       half(mtplx_e2m1(words.x >> 28) * sc));
        const half4 b2(half(mtplx_e2m1(words.y) * sc),
                       half(mtplx_e2m1(words.y >> 4) * sc),
                       half(mtplx_e2m1(words.y >> 8) * sc),
                       half(mtplx_e2m1(words.y >> 12) * sc));
        const half4 b3(half(mtplx_e2m1(words.y >> 16) * sc),
                       half(mtplx_e2m1(words.y >> 20) * sc),
                       half(mtplx_e2m1(words.y >> 24) * sc),
                       half(mtplx_e2m1(words.y >> 28) * sc));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *a_dst = av;
        b_dst[0] = b0;
        b_dst[1] = b1;
        b_dst[2] = b2;
        b_dst[3] = b3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short kk = 0; kk < BKS; kk += 8) {
            simdgroup_half8x8 ah[2], bh[4];
            for (short m = 0; m < 2; ++m)
                simdgroup_load(ah[m], tg.stage.xs + (own_row + m * 8) * STRIDE_H + kk, STRIDE_H, ulong2(0, 0), false);
            for (short n = 0; n < 4; ++n)
                simdgroup_load(bh[n], tg.stage.ws + (own_col + n * 8) * STRIDE_H + kk, STRIDE_H, ulong2(0, 0), true);
#if SIMD_HALF_MMA
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], ah[m], bh[n], acc[m][n]);
#else
            simdgroup_float8x8 af[2], bf[4];
            for (short m = 0; m < 2; ++m) {
                af[m].thread_elements()[0] = float(ah[m].thread_elements()[0]);
                af[m].thread_elements()[1] = float(ah[m].thread_elements()[1]);
            }
            for (short n = 0; n < 4; ++n) {
                bf[n].thread_elements()[0] = float(bh[n].thread_elements()[0]);
                bf[n].thread_elements()[1] = float(bh[n].thread_elements()[1]);
            }
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
#endif
        }
    }

    // Barrier before reusing the unioned threadgroup buffer for coalesced output stores.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            simdgroup_store(acc[m][n], tg.out_stage + (own_row + m * 8) * BNS + (own_col + n * 8), BNS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = me; idx < uint(live) * uint(BNS); idx += 128u) {
        const int r = int(idx >> 6);
        const int c = int(idx & 63u);
        const size_t at = size_t(first_row + r) * size_t(N) + size_t(first_col + c);
        const float val = tg.out_stage[idx];
#if SIMD_ROUNDED
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
        const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
        const float scale = outer[first_row + r] * expert_outer[expert];
#endif
        y[at] = static_cast<O>(val * scale);
#else
        y[at] = static_cast<O>(val);
#endif
#else
        y[at] = val;
#endif
    }
"""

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
_STORE_ROUNDED = """                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
                    const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
                    const float scale = outer[first_row + r] * expert_outer[expert];
#endif
                    *(device vec<O, 4>*)(y + at) = vec<O, 4>(
                        static_cast<O>(frag[pair_row * 4 + 0] * scale),
                        static_cast<O>(frag[pair_row * 4 + 1] * scale),
                        static_cast<O>(frag[pair_row * 4 + 2] * scale),
                        static_cast<O>(frag[pair_row * 4 + 3] * scale));
#else
                    *(device vec<O, 4>*)(y + at) = vec<O, 4>(
                        static_cast<O>(frag[pair_row * 4 + 0]),
                        static_cast<O>(frag[pair_row * 4 + 1]),
                        static_cast<O>(frag[pair_row * 4 + 2]),
                        static_cast<O>(frag[pair_row * 4 + 3]));
#endif
                }"""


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
DECODE_AFFINE = """
// PER consecutive weights of one output column inside one 64-weight group: 4-bit codes (eight a 32-bit word,
// the lowest first) times the group's scale plus its bias, in float32, rounded to W.
template <typename W, short PER>
inline void mtplx_decode_affine(const device uint8_t* codes, float scale, float bias, threadgroup W* to) {
    const device uint* words = (const device uint*)codes;
    for (short b = 0; b < PER / 8; ++b) {
        const uint word = words[b];
        for (short e = 0; e < 8; ++e)
            to[b * 8 + e] = W(scale * float((word >> (4 * e)) & 0xFu) + bias);
    }
}
"""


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

SWIGLU_EPILOGUE_HEADER = """
inline float mtplx_fused_e4m3(float x) {
    float a = min(abs(x), 448.0f);
    float unit = ldexp(1.0f, max(-9, ilogb(max(a, 0.015625f)) - 3));
    return copysign(rint(a / unit) * unit, x);
}
template <typename O>
inline O mtplx_capped_swiglu(float gate_raw, float up_raw) {
    O gq = static_cast<O>(gate_raw);
    O uq = static_cast<O>(up_raw);
    float gate = float(gq);
    float up = float(uq);
    float gcap = static_cast<float>(GATE_CAP);
    float ucap = static_cast<float>(UP_CAP);
    float t1 = gate / gcap;
    float t2 = metal::precise::tanh(t1);
    float t3 = gcap * t2;
    float sig_y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
    float t4 = (gate < 0.0f) ? sig_y : 1.0f - sig_y;
    float t5 = t3 * t4;
    float t6 = up / ucap;
    float t7 = metal::precise::tanh(t6);
    float t8 = ucap * t7;
    float t9 = t5 * t8;
    return static_cast<O>(t9);
}
"""

_WIDE_EPILOGUE = """    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }"""

_WIDE_EPILOGUE_SWIGLU_NVFP4 = """    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        const float exp_scale = expert_outer[expert];
        float row_scale[4];
        for (short q = 0; q < 4; ++q) {
            const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
            if (r < live) {
#if PROMPT_ROWMAP
                const uint input_row = rowmap[first_row + int(r)];
#else
                const uint input_row = uint(first_row + int(r));
#endif
                row_scale[q] = outer[input_row] * exp_scale;
            } else {
                row_scale[q] = 0.0f;
            }
        }
        const size_t half_n = size_t(N / 2);
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const size_t col_j = size_t((first_col + own_col + (f & 1) * 16 + place.x) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r >= live)
                    continue;
                const short q = (f >> 1) * 2 + pair_row;
                const float sc = row_scale[q];
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0] * sc, frag[pair_row * 4 + 1] * sc);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2] * sc, frag[pair_row * 4 + 3] * sc);
                const size_t at = size_t(first_row + r) * half_n + col_j;
                *(device vec<O, 2>*)(y + at) = vec<O, 2>(m0, m1);
            }
        }
    }"""

_WIDE_EPILOGUE_SWIGLU_MXFP8 = """    static_assert((BNW % 64) == 0, "MXFP8 fused SwiGLU requires even SGN (BNW multiple of 64)");
#if STAGE_X
    static_assert(sizeof(O) * BMW * (BNW / 2) <= sizeof(stage),
                  "MXFP8 fused SwiGLU staging exceeds stage threadgroup scratch");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&stage);
#else
    static_assert(sizeof(O) * BMW * (BNW / 2) <= sizeof(decoded),
                  "MXFP8 fused SwiGLU staging exceeds decoded threadgroup scratch");
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&decoded[0][0]);
#endif
    constexpr uint half_bnw = uint(BNW / 2);
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const uint local_j = uint((own_col + (f & 1) * 16 + place.x) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r_s = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r_s >= live)
                    continue;
                const uint r = uint(r_s);
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0], frag[pair_row * 4 + 1]);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                *reinterpret_cast<threadgroup vec<O, 2>*>(h_stage + r * half_bnw + local_j) = vec<O, 2>(m0, m1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const uint blocks_per_row = uint(BNW / 64);
    const uint total_blocks = uint(live) * blocks_per_row;
    const uint total_sgs = uint(SGM * SGN);
    const size_t half_n = size_t(N / 2);
    const size_t base_col = size_t(first_col / 2);
    for (uint blk = uint(group_id); blk < total_blocks; blk += total_sgs) {
        const uint r = blk / blocks_per_row;
        const uint b = blk % blocks_per_row;
        const uint local_c = b * 32u + lane;
        const float hv = float(h_stage[r * half_bnw + local_c]);
        const float top = simd_max(abs(hv));
        const float scale = top > 0.0f ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        const float qv = mtplx_fused_e4m3(hv / scale) * scale;
        y[size_t(first_row + int(r)) * half_n + base_col + size_t(local_c)] = static_cast<M_OUT>(qv);
    }"""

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


DECODE_RUN32 = """
// Thirty-two consecutive weights of one output column, split into a non-blocking vectorized
// device load (mtplx_load_run32) issued BEFORE NAX MMA and branchless half2 unpack + vec4 TG
// stores (mtplx_unpack_run32) issued AFTER MMA so DRAM weight latency overlaps tensor compute.
template <bool NV>
struct MtplxPackedRun32;

template <>
struct MtplxPackedRun32<true> {
    uint4 codes;
    uint8_t s0;
    uint8_t s1;
};

template <>
struct MtplxPackedRun32<false> {
    uint4 codes0;
    uint4 codes1;
    uint8_t s0;
};

template <bool NV>
inline MtplxPackedRun32<NV> mtplx_load_run32(const device uint8_t* codes, const device uint8_t* scales) {
    MtplxPackedRun32<NV> p;
    if constexpr (NV) {
        p.codes = *reinterpret_cast<const device uint4*>(codes);
        p.s0 = scales[0];
        p.s1 = scales[1];
    } else {
        const device uint4* ptr = reinterpret_cast<const device uint4*>(codes);
        p.codes0 = ptr[0];
        p.codes1 = ptr[1];
        p.s0 = scales[0];
    }
    return p;
}

template <typename W, bool NV>
inline void mtplx_unpack_run32(const thread MtplxPackedRun32<NV>& part, threadgroup W* to) {
    if constexpr (NV) {
        const float scale0 = mtplx_e4m3(part.s0) * 16384.0f;
        const float scale1 = mtplx_e4m3(part.s1) * 16384.0f;
        const uint words[4] = {part.codes.x, part.codes.y, part.codes.z, part.codes.w};
        for (short b = 0; b < 4; ++b) {
            const float sc = (b < 2) ? scale0 : scale1;
            const uint word = words[b];
            const float2 f04 = float2(as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12))) * sc;
            const float2 f15 = float2(as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8))) * sc;
            const float2 f26 = float2(as_type<half2>(((word & 0x07000700u) << 1) | ((word & 0x08000800u) << 4))) * sc;
            const float2 f37 = float2(as_type<half2>(((word & 0x70007000u) >> 3) | (word & 0x80008000u))) * sc;
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 0) = vec<W, 4>(W(f04.x), W(f15.x), W(f26.x), W(f37.x));
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 4) = vec<W, 4>(W(f04.y), W(f15.y), W(f26.y), W(f37.y));
        }
    } else {
        const uint words[8] = {
            part.codes0.x, part.codes0.y, part.codes0.z, part.codes0.w,
            part.codes1.x, part.codes1.y, part.codes1.z, part.codes1.w,
        };
        if (part.s0 < 247u) {
            const float scale_256 = mtplx_e8m0(part.s0) * 256.0f;
            for (short b = 0; b < 8; ++b) {
                const uint word = words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * scale_256;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * scale_256;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(f02.x), W(f13.x), W(f02.y), W(f13.y));
            }
        } else {
            const float scale = mtplx_e8m0(part.s0);
            for (short b = 0; b < 8; ++b) {
                const uint word = words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * 256.0f;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * 256.0f;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(scale * f02.x), W(scale * f13.x), W(scale * f02.y), W(scale * f13.y));
            }
        }
    }
}
"""

PRODUCT_DB96 = """
    // Software-pipelined BM=96, BN=64, BK=64 NAX sorted MoE product (SGM=3, SGN=2 -> 192 threads).
    // 18.0 KiB double-buffered TG weight tile (2 * 64 * 72 * 2B), 128 loader threads, GX=32 grid
    // swizzle, direct rowmap activation reads, empty 16-row fragment skip, 1 barrier per 64 K-steps.
    enum : short {
        BM96 = 96,
        BN64 = 64,
        BK64 = 64,
        STRIDE64 = BK64 + 16 / short(sizeof(W)),
    };
    threadgroup W decoded[2][BN64 * STRIDE64];

    constexpr int GX = 32;
    constexpr int n_col_tiles = N / BN64;
    const int tg_x = int(threadgroup_position_in_grid.x);
    const int tg_y = int(threadgroup_position_in_grid.y);
    const int tile = (tg_y / n_col_tiles) * GX + tg_x;
    const int col_tile = tg_y % n_col_tiles;
    if (tile >= tiles[E])
        return;

    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BM96;
    const int live = min(int(BM96), starts[expert + 1] - first_row);
    const int first_col = col_tile * BN64;

    const uint me = thread_position_in_threadgroup.x;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 32 * short(group_id >> 1);
    const short own_col = 32 * short(group_id & 1);
    const int sg_live = live - int(own_row);
    const bool busy = sg_live > 0;

    // Direct rowmap activation pointers (4 rows/lane, clamped past-end to valid row, never stored).
    const short2 place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + place.x;
    }

    // 128 loader threads (me < 128): weight column my_col = me >> 1, half-K my_half = me & 1 (32 weights).
    const bool is_loader = me < 128u;
    const uint my_col = is_loader ? (me >> 1) : 0u;
    const uint my_half = me & 1u;
    constexpr int run_codes = FP4 ? 16 : 32;
    constexpr int run_scales = FP4 ? 2 : 1;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + my_col;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + my_half * run_codes;
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32))
                                      + my_half * run_scales;
    threadgroup W* my_run0 = decoded[0] + my_col * STRIDE64 + my_half * 32;
    threadgroup W* my_run1 = decoded[1] + my_col * STRIDE64 + my_half * 32;

    using SumTile = NAXTile<float, 2, 2>;
    using WeightTile = NAXTile<W, 2, 2>;
    using AFrag = BaseNAXFrag::dtype_frag_t<T>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    typedef vec<T, 4> four_t;

    constexpr int k_steps = K / BK64;
    if (is_loader) {
        const MtplxPackedRun32<bool(FP4)> p0 = mtplx_load_run32<bool(FP4)>(my_codes, my_scales);
        mtplx_unpack_run32<W, bool(FP4)>(p0, my_run0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < k_steps; ++kb) {
        const bool has_next = (kb + 1) < k_steps;
        MtplxPackedRun32<bool(FP4)> next_p = {};
        if (has_next && is_loader) {
            next_p = mtplx_load_run32<bool(FP4)>(
                my_codes + (kb + 1) * (2 * run_codes),
                my_scales + (kb + 1) * (2 * run_scales));
        }

        if (busy) {
            const threadgroup W* w_buf = decoded[kb & 1] + own_col * STRIDE64;
            for (short kk1 = 0; kk1 < BK64; kk1 += 32) {
                WeightTile b_tile;
                b_tile.template load<W, STRIDE64, 1>(w_buf + kk1);
                const int col_base = kb * BK64 + int(kk1);
                for (short m_frag = 0; m_frag < 2; ++m_frag) {
                    if (int(m_frag) * 16 >= sg_live)
                        break;
                    for (short kk = 0; kk < 2; ++kk) {
                        AFrag a_frag;
                        const int column = col_base + int(kk) * 16;
                        for (short pair_row = 0; pair_row < 2; ++pair_row) {
                            const short q = m_frag * 2 + pair_row;
                            const four_t v = real[q]
                                ? reinterpret_cast<const device four_t*>(feed[q] + column)[0]
                                : four_t(0);
                            a_frag[pair_row * 4 + 0] = v[0];
                            a_frag[pair_row * 4 + 1] = v[1];
                            a_frag[pair_row * 4 + 2] = v[2];
                            a_frag[pair_row * 4 + 3] = v[3];
                        }
                        BaseNAXFrag::mma(
                            total.frag_at(m_frag, 0),
                            total.frag_at(m_frag, 1),
                            a_frag,
                            as_stored,
                            b_tile.frag_at(0, kk),
                            b_tile.frag_at(1, kk),
                            transposed);
                    }
                }
            }
        }

        if (has_next) {
            if (is_loader) {
                mtplx_unpack_run32<W, bool(FP4)>(next_p, ((kb + 1) & 1) ? my_run1 : my_run0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }
"""

_DB96_EPILOGUE = """    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }"""

_DB96_EPILOGUE_SWIGLU_NVFP4 = """    if (busy) {
        const float exp_scale = expert_outer[expert];
        float row_scale[4];
        for (short q = 0; q < 4; ++q) {
            const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
            if (r < live) {
#if PROMPT_ROWMAP
                const uint input_row = rowmap[first_row + int(r)];
#else
                const uint input_row = uint(first_row + int(r));
#endif
                row_scale[q] = outer[input_row] * exp_scale;
            } else {
                row_scale[q] = 0.0f;
            }
        }
        const size_t half_n = size_t(N / 2);
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const size_t col_j = size_t((first_col + own_col + (f & 1) * 16 + int(place.x)) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r >= live)
                    continue;
                const short q = (f >> 1) * 2 + pair_row;
                const float sc = row_scale[q];
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0] * sc, frag[pair_row * 4 + 1] * sc);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2] * sc, frag[pair_row * 4 + 3] * sc);
                const size_t at = size_t(first_row + r) * half_n + col_j;
                *(device vec<O, 2>*)(y + at) = vec<O, 2>(m0, m1);
            }
        }
    }"""

_DB96_EPILOGUE_SWIGLU_MXFP8 = """    static_assert(sizeof(O) * BM96 * (BN64 / 2) <= sizeof(decoded),
                  "MXFP8 fused SwiGLU staging exceeds decoded threadgroup scratch");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&decoded[0][0]);
    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const uint local_j = uint((own_col + (f & 1) * 16 + int(place.x)) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r_s = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r_s >= live)
                    continue;
                const uint r = uint(r_s);
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0], frag[pair_row * 4 + 1]);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                *reinterpret_cast<threadgroup vec<O, 2>*>(h_stage + r * 32u + local_j) = vec<O, 2>(m0, m1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const size_t half_n = size_t(N / 2);
    const size_t base_col = size_t(first_col / 2);
    for (uint r = uint(group_id); r < uint(live); r += 6u) {
        const float hv = float(h_stage[r * 32u + lane]);
        const float top = simd_max(abs(hv));
        const float scale = top > 0.0f ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        const float qv = mtplx_fused_e4m3(hv / scale) * scale;
        y[size_t(first_row + int(r)) * half_n + base_col + size_t(lane)] = static_cast<M_OUT>(qv);
    }"""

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
