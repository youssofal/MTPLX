"""M5 NAX fused loop-controller kernels for prompt chunks:

1. ``CONTROLLER_DOWN_NAX`` & ``CONTROLLER_DOWN_NAX_3`` (on-the-fly norm + cast + down-projection):
   Eliminates the ``(rows, 2D)`` ``mixed`` DRAM intermediate completely by consuming per-row
   reciprocal RMS scalars ``inv`` (``(rows, 2)`` or ``(rows, 6)`` FP32 from
   ``prompt_loop.controller_rms_inv(_3)``) and multiplying ``concat(MT(x * inv_x), MT(msg * inv_m))``
   against ``down_w.T`` directly on M5 NAX tensor units (``NAXTile<MT, 2, 2>`` + ``tile_matmad_nax``
   into FP32 ``NAXTile<float, 2, 2>`` accumulators, rounded once to ``MT``).
   * Tile geometry: ``DOWN_BM = 32``, ``DOWN_BN = 64`` (= full ``RANK = 64``), 2 simdgroups
     (``DOWN_THREADS = 64`` threads, ``1 x 2`` of ``32 x 32``) — maximizes core occupancy across
     all 40 M5 Max cores even for 1-controller MLP visits at ``rows = 2048``.
   * Zero threadgroup memory and zero ``threadgroup_barrier``s: each lane loads its 4 fixed rows
     as 16-byte aligned ``float4``s directly into ``NAXTile`` registers via ``BaseNAXFrag::get_coord()``.
   * Rollback switch: ``MTPLX_INKLING_PROMPT_LOOP_DOWN_NAX=0`` (default ON on M5 NAX; also disabled
     when ``MTPLX_INKLING_PROMPT_LOOP_NAX=0``).

2. ``CONTROLLER_FG_MIX_NAX`` & ``CONTROLLER_FG_MIX_NAX_3`` (forget/gain matmul + ``precise::tanh`` mix):
   Replaces the non-NAX ``simdgroup_float8x8`` staging path on tensor-unit GPUs (M5+) with direct
   register-resident ``NAXTile`` + ``tile_matmad_nax`` multiply-accumulates (loading MLX's installed
   ``tensor_tiles`` header via ``mtplx.kernels.library_headers``; zero copied header source):
   * Tile geometry: ``BM = 64``, ``BN = 64``, ``RANK = 64`` (4 simdgroups = 128 threads, each simdgroup
     owning a ``32 x 32`` output tile).
   * Zero threadgroup memory and zero ``threadgroup_barrier``s.
   * Rollback switch: ``MTPLX_INKLING_PROMPT_LOOP_NAX=0`` (default ON on M5 NAX).
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import logging
import os
from threading import Lock

import mlx.core as mx
from .. import launch_limits

_log = logging.getLogger(__name__)
_lock = Lock()
_counts: Counter = Counter()

ENV_SWITCH = "MTPLX_INKLING_PROMPT_LOOP_NAX"
DOWN_ENV_SWITCH = "MTPLX_INKLING_PROMPT_LOOP_DOWN_NAX"
BM = 64
BN = 64
RANK = 64
THREADS = 128
DOWN_BM = 32
DOWN_BN = 64
DOWN_THREADS = 64
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def counts():
    with _lock:
        return dict(_counts)


def _count(key):
    with _lock:
        _counts[key] += 1


def enabled() -> bool:
    """Whether the M5 NAX fused loop-controller path is enabled (default ON; ``=0`` disables)."""
    return os.environ.get(ENV_SWITCH, "1").strip().lower() not in ("0", "off", "false", "no")


def down_enabled() -> bool:
    """Whether the M5 NAX fused on-the-fly norm + down-projection path is enabled
    (default ON on M5 NAX; ``MTPLX_INKLING_PROMPT_LOOP_DOWN_NAX=0`` or
    ``MTPLX_INKLING_PROMPT_LOOP_NAX=0`` disables)."""
    if not enabled():
        return False
    return os.environ.get(DOWN_ENV_SWITCH, "1").strip().lower() not in ("0", "off", "false", "no")


@lru_cache(maxsize=1)
def _installed_tile_header():
    """(text, None) with the installed MLX's tensor-unit tile header, or (None, why)."""
    from mtplx.kernels.library_headers import text

    header, why = text("tensor_tiles")
    return (None, why) if header is None else (header + "using namespace mlx::steel;\n", None)


def available():
    """``(True, None)`` where ``CONTROLLER_FG_MIX_NAX`` can run: enabled, Metal GPU, NAX tensor
    units, and readable installed MLX ``tensor_tiles`` headers; else ``(False, reason)``."""
    if not enabled():
        return False, "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return False, "cpu"
    try:
        from mtplx import nax_detect

        if not nax_detect.nax_available():
            return False, "no_tensor_units"
    except Exception as exc:  # noqa: BLE001
        return False, f"nax_detect: {type(exc).__name__}"
    header, why = _installed_tile_header()
    if header is None:
        _log.warning("Inkling prompt loop NAX controller declined: %s", why)
        return False, "headers"
    return True, None


def down_available():
    """``(True, None)`` where ``CONTROLLER_DOWN_NAX`` / ``CONTROLLER_DOWN_NAX_3`` can run:
    enabled, Metal GPU, NAX tensor units, and readable installed MLX ``tensor_tiles`` headers;
    else ``(False, reason)``."""
    if not down_enabled():
        return False, "disabled"
    return available()


def down_eligible(x, message, down_w):
    """``(True, None)`` when ``controller_down_nax`` can serve these operands, else ``(False, reason)``."""
    ok, why = down_available()
    if not ok:
        return False, why
    if not (isinstance(x, mx.array) and isinstance(message, mx.array) and isinstance(down_w, mx.array)):
        return False, "array_type"
    if x.ndim != 3 or message.ndim != 3:
        return False, "ndim"
    rows, ns, width = x.shape
    if rows <= 0 or ns <= 0 or message.shape[0] != rows or message.shape[1] <= 0 or message.shape[-1] != width:
        return False, "shape"
    if width <= 0 or width % DOWN_BN != 0 or width > 4096:
        return False, "width"
    if down_w.ndim != 2 or down_w.shape[0] != RANK:
        return False, "rank"
    if down_w.shape[1] != 2 * width:
        return False, "weight_shape"
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        return False, "stream_dtype"
    if down_w.dtype not in _SUPPORTED_DTYPES:
        return False, "weight_dtype"
    return True, None


def eligible(state, forget_w, gain_w, x, message):
    """``(True, None)`` when ``controller_fg_mix_nax`` can serve these operands, else ``(False, reason)``."""
    ok, why = available()
    if not ok:
        return False, why
    if state.ndim != 2 or state.shape[-1] != RANK:
        return False, "rank"
    if x.ndim != 3 or message.ndim != 3:
        return False, "ndim"
    rows, _, width = x.shape
    if rows <= 0 or state.shape[0] != rows or message.shape[0] != rows or message.shape[-1] != width:
        return False, "shape"
    if width <= 0 or width % BN != 0:
        return False, "width"
    if forget_w.ndim != 2 or gain_w.ndim != 2 or forget_w.shape != (width, RANK) or gain_w.shape != (width, RANK):
        return False, "weight_shape"
    if x.dtype != mx.float32 or message.dtype != mx.float32:
        return False, "stream_dtype"
    if state.dtype not in _SUPPORTED_DTYPES:
        return False, "state_dtype"
    if forget_w.dtype != gain_w.dtype or forget_w.dtype not in _SUPPORTED_DTYPES:
        return False, "weight_dtype"
    return True, None


# Fused M5 NAX forget/gain matmul + precise::tanh residual mix for prompt chunks:
# - 64x64 output tile per threadgroup (2x2 simdgroups of 32x32, 128 threads total).
# - Zero threadgroup memory and zero threadgroup barriers: each simdgroup loads state directly into
#   NAXTile<MT, 2, 1> registers across 4 steps of 16 (RANK=64) and runs tile_matmad_nax for both
#   forget_w and gain_w into FP32 NAXTile<float, 2, 2> accumulators, then applies the mix directly
#   from registers with 16-byte aligned float4 loads/stores.
CONTROLLER_FG_MIX_NAX = """
    // Template constants: MT (NAX matmul operand type: bfloat16_t, half, or float),
    // D (hidden width, multiple of 64), NS, SRC, NM, MSG.
    // Inputs: state (rows, 64), fw (D, 64), gw (D, 64), x (rows, NS, D) float32, msg (rows, NM, D) float32.
    // Output: h (rows, D) float32.
    enum : int { BM_NAX = 64, BN_NAX = 64, RANK_NAX = 64, STEP_K = 16 };
    const int rows = int(state_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM_NAX;
    const int col0 = int(threadgroup_position_in_grid.x) * BN_NAX;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_row = row0 + 32 * int(sg >> 1);
    const int own_col = col0 + 32 * int(sg & 1);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    using AccTile = NAXTile<float, 2, 2>;
    using InTile = NAXTile<MT, 2, 1>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};

    AccTile f_acc;
    AccTile g_acc;
    f_acc.clear();
    g_acc.clear();

    const auto st_base = state + size_t(own_row) * RANK_NAX;
    const auto fw_base = fw + size_t(own_col) * RANK_NAX;
    const auto gw_base = gw + size_t(own_col) * RANK_NAX;

    if (live_rows == 32) {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load(st_base + k0, RANK_NAX);
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    } else {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load_rows(st_base + k0, RANK_NAX, short(live_rows));
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    }

    const short2 place = BaseNAXFrag::get_coord();
    STEEL_PRAGMA_UNROLL
    for (short fr = 0; fr < 2; ++fr) {
        STEEL_PRAGMA_UNROLL
        for (short pair_row = 0; pair_row < 2; ++pair_row) {
            const int gr = own_row + int(fr) * 16 + int(pair_row) * 8 + int(place.y);
            if (gr >= rows)
                continue;
            const device float* x_row = x + (size_t(gr) * NS + SRC) * D;
            const device float* m_row = msg + (size_t(gr) * NM + MSG) * D;
            device float* h_row = h + size_t(gr) * D;
            STEEL_PRAGMA_UNROLL
            for (short fc = 0; fc < 2; ++fc) {
                const thread auto& ff = f_acc.frag_at(fr, fc);
                const thread auto& gf = g_acc.frag_at(fr, fc);
                const int gc0 = own_col + int(fc) * 16 + int(place.x);
                const float4 xv = *(const device float4*)(x_row + gc0);
                const float4 mv = *(const device float4*)(m_row + gc0);
                float4 hv;
                STEEL_PRAGMA_UNROLL
                for (short e = 0; e < 4; ++e) {
                    const float t1 = metal::precise::tanh(ff[pair_row * 4 + e]);
                    const float a = 1.0f - t1;
                    const float b = a * xv[e];
                    const float t2 = metal::precise::tanh(gf[pair_row * 4 + e]);
                    const float m = t2 * mv[e];
                    hv[e] = b + m;
                }
                *(device float4*)(h_row + gc0) = hv;
            }
        }
    }
"""


CONTROLLER_FG_MIX_NAX_3 = """
    // Batched 1-launch M5 NAX forget/gain matmul + precise::tanh mix for all 3 attention controllers.
    // Interleaves controller index along grid.x (ctrl = block_x % 3, col_tile = block_x / 3) so
    // all 3 controllers at (row0, col0) run concurrently and share x hot in L2/SLC on window visits (NS == 1).
    enum : int { BM_NAX = 64, BN_NAX = 64, RANK_NAX = 64, STEP_K = 16 };
    const int rows = int(s0_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM_NAX;
    const uint block_x = threadgroup_position_in_grid.x;
    const uint ctrl = block_x % 3u;
    const int col0 = int(block_x / 3u) * BN_NAX;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_row = row0 + 32 * int(sg >> 1);
    const int own_col = col0 + 32 * int(sg & 1);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    const auto st_ptr = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);
    const auto fw_ptr = ctrl == 0u ? fw0 : (ctrl == 1u ? fw1 : fw2);
    const auto gw_ptr = ctrl == 0u ? gw0 : (ctrl == 1u ? gw1 : gw2);
    device float* h_ptr = ctrl == 0u ? h0 : (ctrl == 1u ? h1 : h2);
    const uint src = NS == 1 ? 0u : ctrl;

    using AccTile = NAXTile<float, 2, 2>;
    using InTile = NAXTile<MT, 2, 1>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};

    AccTile f_acc;
    AccTile g_acc;
    f_acc.clear();
    g_acc.clear();

    const auto st_base = st_ptr + size_t(own_row) * RANK_NAX;
    const auto fw_base = fw_ptr + size_t(own_col) * RANK_NAX;
    const auto gw_base = gw_ptr + size_t(own_col) * RANK_NAX;

    if (live_rows == 32) {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load(st_base + k0, RANK_NAX);
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    } else {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load_rows(st_base + k0, RANK_NAX, short(live_rows));
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    }

    const short2 place = BaseNAXFrag::get_coord();
    STEEL_PRAGMA_UNROLL
    for (short fr = 0; fr < 2; ++fr) {
        STEEL_PRAGMA_UNROLL
        for (short pair_row = 0; pair_row < 2; ++pair_row) {
            const int gr = own_row + int(fr) * 16 + int(pair_row) * 8 + int(place.y);
            if (gr >= rows)
                continue;
            const device float* x_row = x + (size_t(gr) * NS + src) * D;
            const device float* m_row = msg + (size_t(gr) * NM + ctrl) * D;
            device float* h_row = h_ptr + size_t(gr) * D;
            STEEL_PRAGMA_UNROLL
            for (short fc = 0; fc < 2; ++fc) {
                const thread auto& ff = f_acc.frag_at(fr, fc);
                const thread auto& gf = g_acc.frag_at(fr, fc);
                const int gc0 = own_col + int(fc) * 16 + int(place.x);
                const float4 xv = *(const device float4*)(x_row + gc0);
                const float4 mv = *(const device float4*)(m_row + gc0);
                float4 hv;
                STEEL_PRAGMA_UNROLL
                for (short e = 0; e < 4; ++e) {
                    const float t1 = metal::precise::tanh(ff[pair_row * 4 + e]);
                    const float a = 1.0f - t1;
                    const float b = a * xv[e];
                    const float t2 = metal::precise::tanh(gf[pair_row * 4 + e]);
                    const float m = t2 * mv[e];
                    hv[e] = b + m;
                }
                *(device float4*)(h_row + gc0) = hv;
            }
        }
    }
"""


# Inline helper for on-the-fly norm + cast + NAX down-projection:
# Loads 4 fixed rows per lane as 16-byte aligned float4 vectors directly into NAXTile<MT, 2, 2>
# registers across STEP_K = 32 (two 16-deep fragments in ascending order, matching MLX's gemm_loop),
# multiplies by inv_v[q] and casts via static_cast<MT>(1.0f * (v * inv)), and accumulates into
# FP32 NAXTile<float, 2, 2> with zero threadgroup memory and zero threadgroup barriers.
_DOWN_HEADER = """
struct MtplxRowFeed {
    const device float* ptr[4];
    float inv[4];
    bool real[4];
};

template <typename MT, int D, bool FULL>
inline void mtplx_down_accum_half(
    thread NAXTile<float, 2, 2>& acc,
    const thread MtplxRowFeed& feed,
    const device MT* dw_half) {
    using InTile = NAXTile<MT, 2, 2>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    STEEL_PRAGMA_NO_UNROLL
    for (int k0 = 0; k0 < D; k0 += 32) {
        InTile at;
        STEEL_PRAGMA_UNROLL
        for (short fr = 0; fr < 2; ++fr) {
            STEEL_PRAGMA_UNROLL
            for (short fk = 0; fk < 2; ++fk) {
                thread auto& frag = at.frag_at(fr, fk);
                const int koff = k0 + int(fk) * 16;
                STEEL_PRAGMA_UNROLL
                for (short pr = 0; pr < 2; ++pr) {
                    const short q = fr * 2 + pr;
                    if constexpr (FULL) {
                        const float4 v = *reinterpret_cast<const device float4*>(feed.ptr[q] + koff);
                        const float iv = feed.inv[q];
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = static_cast<MT>(1.0f * (v[e] * iv));
                    } else if (feed.real[q]) {
                        const float4 v = *reinterpret_cast<const device float4*>(feed.ptr[q] + koff);
                        const float iv = feed.inv[q];
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = static_cast<MT>(1.0f * (v[e] * iv));
                    } else {
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = MT(0);
                    }
                }
            }
        }
        InTile wt;
        wt.load(dw_half + k0, 2 * D);
        tile_matmad_nax(acc, at, as_stored, wt, transposed);
    }
}
"""


# Fused M5 NAX on-the-fly norm + down-projection for 1 controller (MLP):
# - 32x64 output tile per threadgroup (1x2 simdgroups of 32x32, 64 threads total) covering full RANK=64.
# - Zero threadgroup memory and zero threadgroup barriers.
# - Walks x[:, SRC, 0..D-1] * inv_x against dw[:, 0..D-1], then msg[:, MSG, 0..D-1] * inv_m against
#   dw[:, D..2*D-1], accumulating into a single FP32 NAXTile<float, 2, 2> and storing once as MT.
CONTROLLER_DOWN_NAX = """
    // Template constants: MT (bfloat16_t, half, or float), D (hidden width, multiple of 64),
    // NS, SRC, NM, MSG.
    // Inputs: x (rows, NS, D) float32, msg (rows, NM, D) float32, inv (rows, 2) float32,
    //         dw (64, 2*D) MT.
    // Output: state (rows, 64) MT.
    enum : int { BM_DOWN = 32, RANK_NAX = 64 };
    const int rows = int(x_shape[0]);
    const int own_row = int(threadgroup_position_in_grid.y) * BM_DOWN;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_col = 32 * int(sg);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    const short2 place = BaseNAXFrag::get_coord();
    MtplxRowFeed x_feed;
    MtplxRowFeed m_feed;
    STEEL_PRAGMA_UNROLL
    for (short q = 0; q < 4; ++q) {
        const int lr = int(q >> 1) * 16 + int(q & 1) * 8 + int(place.y);
        const bool ok = lr < live_rows;
        x_feed.real[q] = ok;
        m_feed.real[q] = ok;
        const int gr = own_row + (ok ? lr : 0);
        x_feed.ptr[q] = x + (size_t(gr) * uint(NS) + uint(SRC)) * uint(D) + size_t(place.x);
        m_feed.ptr[q] = msg + (size_t(gr) * uint(NM) + uint(MSG)) * uint(D) + size_t(place.x);
        const size_t inv_off = size_t(gr) * 2u;
        const float2 iv = ok ? float2(inv[inv_off], inv[inv_off + 1u]) : float2(0.0f);
        x_feed.inv[q] = iv.x;
        m_feed.inv[q] = iv.y;
    }

    NAXTile<float, 2, 2> acc;
    acc.clear();

    const device MT* dw_base = dw + size_t(own_col) * (2u * uint(D));
    device MT* st_dst = state + size_t(own_row) * RANK_NAX + own_col;
    if (live_rows == 32) {
        mtplx_down_accum_half<MT, D, true>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, true>(acc, m_feed, dw_base + D);
        acc.store(st_dst, RANK_NAX);
    } else {
        mtplx_down_accum_half<MT, D, false>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, false>(acc, m_feed, dw_base + D);
        acc.store_rows(st_dst, RANK_NAX, short(live_rows));
    }
"""


# Batched 1-launch M5 NAX on-the-fly norm + down-projection for all 3 attention controllers.
# Maps ctrl = threadgroup_position_in_grid.x (grid.x = 3) so all 3 controllers at the same
# row tile execute back-to-back and share x hot in L2/SLC on sliding visits (NS == 1).
CONTROLLER_DOWN_NAX_3 = """
    // Template constants: MT (bfloat16_t, half, or float), D (hidden width, multiple of 64), NS, NM.
    // Inputs: x (rows, NS, D) float32, msg (rows, NM, D) float32, inv (rows, 6) float32,
    //         dw0/dw1/dw2 (64, 2*D) MT.
    // Outputs: s0/s1/s2 (rows, 64) MT.
    enum : int { BM_DOWN = 32, RANK_NAX = 64 };
    const int rows = int(x_shape[0]);
    const uint ctrl = threadgroup_position_in_grid.x;
    const int own_row = int(threadgroup_position_in_grid.y) * BM_DOWN;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_col = 32 * int(sg);
    const int live_rows = min(32, rows - own_row);
    if (ctrl >= 3u || live_rows <= 0)
        return;

    const uint src = NS == 1 ? 0u : ctrl;
    const device MT* dw_ptr = ctrl == 0u ? dw0 : (ctrl == 1u ? dw1 : dw2);
    device MT* st_ptr = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);

    const short2 place = BaseNAXFrag::get_coord();
    MtplxRowFeed x_feed;
    MtplxRowFeed m_feed;
    STEEL_PRAGMA_UNROLL
    for (short q = 0; q < 4; ++q) {
        const int lr = int(q >> 1) * 16 + int(q & 1) * 8 + int(place.y);
        const bool ok = lr < live_rows;
        x_feed.real[q] = ok;
        m_feed.real[q] = ok;
        const int gr = own_row + (ok ? lr : 0);
        x_feed.ptr[q] = x + (size_t(gr) * uint(NS) + src) * uint(D) + size_t(place.x);
        m_feed.ptr[q] = msg + (size_t(gr) * uint(NM) + ctrl) * uint(D) + size_t(place.x);
        const size_t inv_off = size_t(gr) * 6u + size_t(ctrl) * 2u;
        const float2 iv = ok ? float2(inv[inv_off], inv[inv_off + 1u]) : float2(0.0f);
        x_feed.inv[q] = iv.x;
        m_feed.inv[q] = iv.y;
    }

    NAXTile<float, 2, 2> acc;
    acc.clear();

    const device MT* dw_base = dw_ptr + size_t(own_col) * (2u * uint(D));
    device MT* st_dst = st_ptr + size_t(own_row) * RANK_NAX + own_col;
    if (live_rows == 32) {
        mtplx_down_accum_half<MT, D, true>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, true>(acc, m_feed, dw_base + D);
        acc.store(st_dst, RANK_NAX);
    } else {
        mtplx_down_accum_half<MT, D, false>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, false>(acc, m_feed, dw_base + D);
        acc.store_rows(st_dst, RANK_NAX, short(live_rows));
    }
"""


@lru_cache(maxsize=1)
def _down_nax_kernel():
    header, why = _installed_tile_header()
    if header is None:
        raise RuntimeError(f"tensor_tiles header unavailable: {why}")
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_loop_down_nax",
        input_names=["x", "msg", "inv", "dw"],
        output_names=["state"],
        source=CONTROLLER_DOWN_NAX,
        header=header + _DOWN_HEADER,
    )


@lru_cache(maxsize=1)
def _down_nax3_kernel():
    header, why = _installed_tile_header()
    if header is None:
        raise RuntimeError(f"tensor_tiles header unavailable: {why}")
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_loop_down_nax3",
        input_names=["x", "msg", "inv", "dw0", "dw1", "dw2"],
        output_names=["s0", "s1", "s2"],
        source=CONTROLLER_DOWN_NAX_3,
        header=header + _DOWN_HEADER,
    )


def controller_down_nax(x, src, message, msg_idx, inv, down_w):
    """Fused M5 NAX on-the-fly norm + down-projection into ``down_w.dtype`` ``(rows, 64)``.

    Computes ``concat(MT(x[:, src] * inv[:, 0]), MT(message[:, msg_idx] * inv[:, 1])) @ down_w.T``
    directly on tensor units without materializing the ``(rows, 2D)`` ``mixed`` DRAM buffer.
    """
    ok, why = down_eligible(x, message, down_w)
    if not ok:
        raise ValueError(f"controller_down_nax ineligible: {why}")
    rows, ns, width = x.shape
    nm = message.shape[1]
    src_i = int(src)
    msg_i = int(msg_idx)
    if not 0 <= src_i < ns:
        raise ValueError(f"controller_down_nax src={src_i} out of range for NS={ns}")
    if not 0 <= msg_i < nm:
        raise ValueError(f"controller_down_nax msg_idx={msg_i} out of range for NM={nm}")
    if not isinstance(inv, mx.array) or inv.ndim != 2 or inv.shape != (rows, 2) or inv.dtype != mx.float32:
        raise ValueError(f"controller_down_nax inv must be float32 ({rows}, 2)")
    mt = down_w.dtype
    _count(f"down_nax.{str(mt).split('.')[-1]}")
    (state,) = _down_nax_kernel()(
        inputs=[x, message, inv, down_w],
        template=[
            ("MT", mt),
            ("D", width),
            ("NS", ns),
            ("SRC", src_i),
            ("NM", nm),
            ("MSG", msg_i),
        ],
        grid=(DOWN_THREADS, -(-rows // DOWN_BM), 1),
        threadgroup=(DOWN_THREADS, 1, 1),
        output_shapes=[(rows, RANK)],
        output_dtypes=[mt],
    )
    return state


def controller_down_nax_3(x, message, inv, downs):
    """Batched 1-launch M5 NAX on-the-fly norm + down-projection for all 3 attention controllers."""
    if len(downs) != 3:
        raise ValueError("controller_down_nax_3 expects 3 down weights")
    for i in range(3):
        ok, why = down_eligible(x, message, downs[i])
        if not ok:
            raise ValueError(f"controller_down_nax_3 ineligible[{i}]: {why}")
    if any(d.dtype != downs[0].dtype for d in downs[1:]):
        raise ValueError("controller_down_nax_3 requires homogeneous down weight dtypes")
    rows, ns, width = x.shape
    nm = message.shape[1]
    if ns not in (1, 3):
        raise ValueError(f"controller_down_nax_3 requires NS in (1, 3), got {ns}")
    if nm < 3:
        raise ValueError(f"controller_down_nax_3 requires NM >= 3, got {nm}")
    if not isinstance(inv, mx.array) or inv.ndim != 2 or inv.shape != (rows, 6) or inv.dtype != mx.float32:
        raise ValueError(f"controller_down_nax_3 inv must be float32 ({rows}, 6)")
    mt = downs[0].dtype
    _count(f"down_nax3.{str(mt).split('.')[-1]}")
    return list(
        _down_nax3_kernel()(
            inputs=[x, message, inv, *downs],
            template=[
                ("MT", mt),
                ("D", width),
                ("NS", ns),
                ("NM", nm),
            ],
            grid=(3 * DOWN_THREADS, -(-rows // DOWN_BM), 1),
            threadgroup=(DOWN_THREADS, 1, 1),
            output_shapes=[(rows, RANK)] * 3,
            output_dtypes=[mt] * 3,
        )
    )


@lru_cache(maxsize=1)
def _fg_mix_nax_kernel():
    header, why = _installed_tile_header()
    if header is None:
        raise RuntimeError(f"tensor_tiles header unavailable: {why}")
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_loop_fg_mix_nax",
        input_names=["state", "fw", "gw", "x", "msg"],
        output_names=["h"],
        source=CONTROLLER_FG_MIX_NAX,
        header=header,
    )


@lru_cache(maxsize=1)
def _fg_mix_nax3_kernel():
    header, why = _installed_tile_header()
    if header is None:
        raise RuntimeError(f"tensor_tiles header unavailable: {why}")
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_loop_fg_mix_nax3",
        input_names=["s0", "s1", "s2", "fw0", "fw1", "fw2", "gw0", "gw1", "gw2", "x", "msg"],
        output_names=["h0", "h1", "h2"],
        source=CONTROLLER_FG_MIX_NAX_3,
        header=header,
    )


def _resolve_matmul_dtype(state_dtype, weight_dtype, hint_dtype):
    """Choose the homogeneous NAX operand type without losing precision.

    If ``hint_dtype == mx.float32`` or either operand is FP32 or the two dtypes differ, promote to
    FP32 inside ``NAXTile<float, 2, 1>::load`` so no FP32 bits are ever truncated. Matching BF16 or
    FP16 operands execute on native 16-bit NAX tiles with exact FP32 products and accumulation.
    """
    if (
        (hint_dtype is not None and hint_dtype == mx.float32)
        or state_dtype == mx.float32
        or weight_dtype == mx.float32
    ):
        return mx.float32
    if state_dtype == weight_dtype and state_dtype in (mx.bfloat16, mx.float16):
        return state_dtype
    return mx.float32


def controller_fg_mix_nax(state, forget_w, gain_w, x, src, message, msg_idx, dtype=None):
    """Fused M5 NAX forget/gain matmul + ``precise::tanh`` mix into float32 ``(rows, D)``.

    Drop-in replacement for ``prompt_loop.controller_fg_mix`` on tensor-unit GPUs:
      ``state``    : ``(rows, 64)`` BF16 / FP16 / FP32
      ``forget_w`` : ``(D, 64)`` BF16 / FP16 / FP32
      ``gain_w``   : ``(D, 64)`` same dtype as ``forget_w``
      ``x``        : ``(rows, NS, D)`` FP32
      ``src``      : source slot index in ``[0, NS)``
      ``message``  : ``(rows, NM, D)`` FP32
      ``msg_idx``  : message slot index in ``[0, NM)``
      ``dtype``    : optional precision hint (``None``, ``mx.bfloat16``, ``mx.float16``, or
                     ``mx.float32``); output ``h`` is always ``mx.float32``.
    """
    ok, why = eligible(state, forget_w, gain_w, x, message)
    if not ok:
        raise ValueError(f"controller_fg_mix_nax ineligible: {why}")
    if dtype is not None and dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"controller_fg_mix_nax unsupported dtype hint: {dtype}")
    rows, ns, width = x.shape
    src_i = int(src)
    msg_i = int(msg_idx)
    if not 0 <= src_i < ns:
        raise ValueError(f"controller_fg_mix_nax src={src_i} out of range for NS={ns}")
    if not 0 <= msg_i < message.shape[1]:
        raise ValueError(f"controller_fg_mix_nax msg_idx={msg_i} out of range for NM={message.shape[1]}")
    mt = _resolve_matmul_dtype(state.dtype, forget_w.dtype, dtype)
    _count(f"fg_mix_nax.{str(mt).split('.')[-1]}")
    (h,) = _fg_mix_nax_kernel()(
        inputs=[state, forget_w, gain_w, x, message],
        template=[
            ("MT", mt),
            ("D", width),
            ("NS", ns),
            ("SRC", src_i),
            ("NM", message.shape[1]),
            ("MSG", msg_i),
        ],
        grid=((width // BN) * THREADS, -(-rows // BM), 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )
    return h


def controller_fg_mix_nax_3(states, forgets, gains, x, message, dtype=None):
    """Batched 1-launch M5 NAX forget/gain matmul + ``precise::tanh`` mix for all 3 attention controllers."""
    if len(states) != 3 or len(forgets) != 3 or len(gains) != 3:
        raise ValueError("controller_fg_mix_nax_3 expects 3 states, 3 forgets, and 3 gains")
    for i in range(3):
        ok, why = eligible(states[i], forgets[i], gains[i], x, message)
        if not ok:
            raise ValueError(f"controller_fg_mix_nax_3 ineligible[{i}]: {why}")
    if any(s.dtype != states[0].dtype for s in states[1:]) or any(
        w.dtype != forgets[0].dtype for w in (*forgets[1:], *gains)
    ):
        raise ValueError("controller_fg_mix_nax_3 requires homogeneous state and weight dtypes")
    if dtype is not None and dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"controller_fg_mix_nax_3 unsupported dtype hint: {dtype}")
    rows, ns, width = x.shape
    if ns not in (1, 3):
        raise ValueError(f"controller_fg_mix_nax_3 requires NS in (1, 3), got {ns}")
    if message.shape[1] < 3:
        raise ValueError(f"controller_fg_mix_nax_3 requires NM >= 3, got {message.shape[1]}")
    mt = _resolve_matmul_dtype(states[0].dtype, forgets[0].dtype, dtype)
    _count(f"fg_mix_nax3.{str(mt).split('.')[-1]}")
    return list(
        _fg_mix_nax3_kernel()(
            inputs=[*states, *forgets, *gains, x, message],
            template=[
                ("MT", mt),
                ("D", width),
                ("NS", ns),
                ("NM", message.shape[1]),
            ],
            grid=((width // BN) * 3 * THREADS, -(-rows // BM), 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(rows, width)] * 3,
            output_dtypes=[mx.float32] * 3,
        )
    )


__all__ = [
    "BM",
    "BN",
    "CONTROLLER_DOWN_NAX",
    "CONTROLLER_DOWN_NAX_3",
    "CONTROLLER_FG_MIX_NAX",
    "CONTROLLER_FG_MIX_NAX_3",
    "DOWN_BM",
    "DOWN_BN",
    "DOWN_ENV_SWITCH",
    "DOWN_THREADS",
    "ENV_SWITCH",
    "RANK",
    "THREADS",
    "available",
    "controller_down_nax",
    "controller_down_nax_3",
    "controller_fg_mix_nax",
    "controller_fg_mix_nax_3",
    "counts",
    "down_available",
    "down_eligible",
    "down_enabled",
    "eligible",
    "enabled",
]
