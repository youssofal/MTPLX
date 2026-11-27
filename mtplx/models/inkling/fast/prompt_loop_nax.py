"""M5 NAX fused loop-controller forget/gain matmul + tanh mix for prompt chunks.

Replaces the non-NAX ``simdgroup_float8x8`` staging path on tensor-unit GPUs (M5+) with direct
register-resident ``NAXTile`` + ``tile_matmad_nax`` multiply-accumulates (loading MLX's installed
``tensor_tiles`` header via ``mtplx.kernels.library_headers``; zero copied header source):

* Tile geometry: ``BM = 64``, ``BN = 64``, ``RANK = 64`` (4 simdgroups = 128 threads, each simdgroup
  owning a ``32 x 32`` output tile).
* Zero threadgroup memory and zero ``threadgroup_barrier``s: each simdgroup streams ``state``
  (``32 x 16`` per step across ``k0 = 0, 16, 32, 48``) directly into ``NAXTile<MT, 2, 1>`` registers
  and multiplies it against BOTH ``forget_w`` and ``gain_w`` into FP32 ``NAXTile<float, 2, 2>``
  accumulators, eliminating all ``st_tile`` / ``w_tile`` / ``f_out`` / ``g_out`` threadgroup spills.
* Epilogue straight from accumulator registers: 16-byte aligned ``float4`` loads of ``x`` and
  ``msg``, ``(1.0f - metal::precise::tanh(f)) * x + metal::precise::tanh(g) * msg``, and 16-byte
  aligned ``float4`` stores into ``h``.
* Supports BF16, FP16, and FP32 ``forget_w`` / ``gain_w`` (and BF16 / FP16 / FP32 ``state``).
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
BM = 64
BN = 64
RANK = 64
THREADS = 128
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
    "CONTROLLER_FG_MIX_NAX",
    "CONTROLLER_FG_MIX_NAX_3",
    "ENV_SWITCH",
    "RANK",
    "THREADS",
    "available",
    "controller_fg_mix_nax",
    "controller_fg_mix_nax_3",
    "counts",
    "eligible",
    "enabled",
]
