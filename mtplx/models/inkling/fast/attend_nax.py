"""Clean-room Metal 4.0 NAX (``mpp::tensor_ops::matmul2d``) multi-row / tree / multi-slot attention.

Unified Inkling 2 Mini Stage-B attention kernel targeting Apple M5+ Neural Accelerator
tensor units via Metal 4.0 ``metal::tensor`` and ``mpp::tensor_ops::matmul2d``:

* **Unified geometry (`W = 2..16`, `B = 1..4` slots, all contexts `0 .. 200K+`):**
  One threadgroup per ``(split, kv_head, slot)`` with ``G = QH / KH = 3`` simdgroups
  (96 threads/TG). Each simdgroup owns one query head across all ``W`` rows packed into
  a single ``16 x 128`` static threadgroup tile while all 3 query heads share the same
  KV head's ``16 x 32 x 128`` QK and ``16 x 128 x 32`` PV streams concurrently in L1.
* **Zero-wrap contiguous ring segments:** Inkling's circular ``WindowCache`` ring is
  decomposed into at most two contiguous physical segments (``[ring_start, CAP)`` and
  ``[0, seg2_len)``), intersected with each split's logical range ``[kbeg, kend)``, and
  fed directly as contiguous ``metal::tensor`` slices into ``matmul2d`` with zero modulo
  or gather inside the inner NAX loop.
* **Plain far-tile fast path:** On global layers, whenever an entire 32-key tile lies at
  distance ``>= EXTENT`` (``log_k0 + BK - 1 <= valid_count - EXTENT`` — 94% of 16K and
  99.4% of 150K!), relative-bias loads/dot-products and window/causal masks are bypassed
  completely.
* **On-the-fly relative bias (`USE_REL_ONFLY = 1`):** Reads ``rel_h [B, W, QH, 16]`` into
  per-lane registers once and dots against L1-resident ``rel_basis`` (native ``[16, 1024]``
  or transposed ``[1024, 16]``) only on near tiles, eliminating 48 ``rel @ rel_basis``
  matmuls and 18-37 MB of profile DRAM traffic per verify round (while also supporting
  precomputed ``profiles`` via ``USE_REL_ONFLY = 0``).
* **Direct 1-launch & split-K 2-launch modes:** ``DIRECT = 1`` (``n_splits == 1``) folds
  sink + online softmax + exact inline ``sigmoid(gate)`` straight to ``OUT``;
  ``DIRECT = 0`` (``n_splits in {8, 16, 32, 64}``) writes FP32 ``PART`` and ``ML``
  partials merged by ``mtplx_inkling_attend_nax_merge``.
* **Default ON on NAX GPUs (`nax_available()`), env kill-switch ``MTPLX_INKLING_ATTEND_NAX=0``.**
  Gracefully falls back to existing Metal 3.1 / CPU paths on M1-M4, CPU, ``W = 1``,
  ``W > 16``, or unsupported dtypes/shapes.
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
import struct
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.metal_files import metal_beside
from mtplx.nax_detect import nax_available
from .. import launch_limits
from .routes import count as _count_route

_METAL = metal_beside(__file__)

ENV_SWITCH = "MTPLX_INKLING_ATTEND_NAX"
EXP_21ROW_ENV = "MTPLX_INKLING_EXP_21ROW_ATTEND"
EXP_BFLOAT_MMA_ENV = "MTPLX_INKLING_EXP_BFLOAT_MMA"
EXP_BFLOAT_MMA_ALIAS_ENV = "MTPLX_INKLING_BFLOAT_MMA"
BFLOAT_MMA_ACCUM_POLICY = "fp32"
MAX_ROWS_21ROW = 32
_OFF_VALUES = ("0", "off", "false", "no")
_ON_VALUES = ("1", "on", "true", "yes")

HEADS = 24
KV_HEADS = 8
GROUP = HEADS // KV_HEADS
HEAD_DIM = 128
BK = 32
EXTENT = 1024
REL_DIM = 16
MIN_ROWS = 2
MAX_ROWS = 16
MAX_SLOTS = 4
SPLIT_BANDS = (1, 8, 16, 32, 64)

LOG2E = 1.4426950408889634
_DEFAULT_LOG_FLOOR = 512.0
_DEFAULT_LOG_ALPHA = 0.1
_SUPPORTED_STREAM_DTYPES = (mx.bfloat16, mx.float16)
_SUPPORTED_BASIS_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


LOG2E_BITS = _f32_bits(LOG2E)
SCALE_128_BITS = _f32_bits(HEAD_DIM ** -0.5)
SCALE_LOG2_128_BITS = _f32_bits((HEAD_DIM ** -0.5) * LOG2E)


# ---------------------------------------------------------------------------
# Availability, Split-K Schedule & Pure-Python Ring Geometry Helpers
# ---------------------------------------------------------------------------


def enabled() -> bool:
    """Whether Metal 4.0 NAX attention is enabled by env (default ON; ``=0`` disables)."""
    return os.environ.get(ENV_SWITCH, "1").strip().lower() not in _OFF_VALUES


def available() -> bool:
    """True when Metal 4.0 NAX attention is enabled and runnable on the active Metal GPU."""
    if not enabled():
        return False
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    return bool(nax_available())


def tree_slot_limit(rows: int) -> int:
    """Opt in to extra slots only within the existing 32-row scratch envelope."""
    if 2 <= rows <= 6 and os.environ.get(ENV_SWITCH, "").strip().lower() == "force":
        return min(8, 32 // rows)
    return MAX_SLOTS


def window_n_splits(valid_count: int) -> int:
    """Fixed-band NAX split-K schedule for sliding-window attention (1 for <=256, 8 for >256)."""
    return 1 if int(valid_count) <= 256 else 8


SPLIT_BANDS_80C = (1, 8, 16, 32, 64, 96, 128)


def _gpu_core_count() -> int:
    try:
        from mtplx.kernels.moe_persistent_m27 import gpu_core_count

        return int(gpu_core_count())
    except Exception:
        return 40


def global_n_splits(ctx_len: int, *, cores: int | None = None) -> int:
    """Fixed-band NAX split-K schedule for global attention.

    Keeps ``(1, 8, 16, 32, 64)`` untouched on ``<=40c`` Macs and expands to
    ``(1, 8, 32, 64, 96, 128)`` on dual-die ``>=65c`` GPUs (80c M5 Ultra),
    yielding 1,024 threadgroups (12.8 TGs/core) at >128K context.
    """
    n = int(ctx_len)
    if n < 256:
        return 1
    nc = _gpu_core_count() if cores is None else int(cores)
    if nc >= 65:
        if n <= 2048:
            return 8
        if n <= 8192:
            return 32
        if n <= 32768:
            return 64
        if n <= 131072:
            return 96
        return 128
    if n <= 4096:
        return 8
    if n <= 8192:
        return 16
    if n <= 32768:
        return 32
    return 64


def ring_segments(
    valid_count: int,
    newest: int,
    cap: int,
    *,
    is_global: bool,
) -> tuple[int, int, int, int]:
    """Decompose committed KV history into at most two contiguous physical segments.

    Returns ``(ring_start, seg1_phys0, seg1_len, seg2_len)`` such that:
      - Logical keys ``j in [0, seg1_len)`` live at physical slots ``seg1_phys0 + j``
      - Logical keys ``j in [seg1_len, seg1_len + seg2_len)`` live at physical slots ``j - seg1_len``
      - ``seg1_len + seg2_len == clamped_valid_count``
    """
    c = max(0, int(cap))
    vc = max(0, min(int(valid_count), c))
    if vc == 0 or c == 0:
        return 0, 0, 0, 0
    if is_global:
        return 0, 0, vc, 0
    nw = int(newest)
    ring_start = ((nw + 1 - vc) % c + c) % c
    seg1_len = min(vc, c - ring_start)
    seg2_len = vc - seg1_len
    return ring_start, ring_start, seg1_len, seg2_len


def split_key_range(
    valid_count: int,
    split: int,
    n_splits: int,
    *,
    bk: int = BK,
) -> tuple[int, int]:
    """Return ``(kbeg, kend)`` committed logical key range assigned to ``split`` (BK-aligned)."""
    vc = max(0, int(valid_count))
    ns = max(1, int(n_splits))
    sp = int(split)
    if vc == 0 or sp < 0 or sp >= ns:
        return 0, 0
    raw_chunk = (vc + ns - 1) // ns
    chunk = ((raw_chunk + bk - 1) // bk) * bk
    kbeg = sp * chunk
    if kbeg >= vc:
        return vc, vc
    kend = min(kbeg + chunk, vc)
    return kbeg, kend


def split_segment_slices(
    valid_count: int,
    newest: int,
    cap: int,
    split: int,
    n_splits: int,
    *,
    is_global: bool,
    bk: int = BK,
) -> list[tuple[int, int, int]]:
    """Intersect split ``[kbeg, kend)`` with Segment 1 and Segment 2.

    Returns a list of 0, 1, or 2 contiguous ``(phys_start, log_start, seg_len)`` tuples.
    """
    c = max(0, int(cap))
    vc = max(0, min(int(valid_count), c))
    kbeg, kend = split_key_range(vc, split, n_splits, bk=bk)
    if kbeg >= kend:
        return []
    ring_start, _seg1_phys0, seg1_len, seg2_len = ring_segments(
        vc, newest, c, is_global=is_global
    )
    out: list[tuple[int, int, int]] = []
    s1_beg = kbeg
    s1_end = min(kend, seg1_len)
    if s1_beg < s1_end:
        out.append((ring_start + s1_beg, s1_beg, s1_end - s1_beg))
    if not is_global and seg2_len > 0:
        s2_beg = max(kbeg, seg1_len)
        s2_end = min(kend, vc)
        if s2_beg < s2_end:
            out.append((s2_beg - seg1_len, s2_beg, s2_end - s2_beg))
    return out


def is_plain_far_tile(
    log_k0: int,
    tile_len: int,
    valid_count: int,
    *,
    is_global: bool,
    extent: int = EXTENT,
    bk: int = BK,
) -> bool:
    """True when every key in a full global tile is at distance ``>= extent`` from all query rows."""
    return bool(
        is_global
        and int(tile_len) == int(bk)
        and (int(log_k0) + int(bk) - 1) <= (int(valid_count) - int(extent))
    )


def eligible(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    min_rows: int = MIN_ROWS,
    max_rows: int = MAX_ROWS,
    max_slots: int = MAX_SLOTS,
    check_available: bool = True,
) -> bool:
    """Return True when ``q/kc/vc/kr/vr`` and bias operands match the Metal 4.0 NAX contract."""
    if check_available and not available():
        return False
    if q.ndim != 4 or kc.ndim != 4 or vc.ndim != 4 or kr.ndim != 4 or vr.ndim != 4:
        return False
    bsz, rows, qh, hd = (int(x) for x in q.shape)
    if not (1 <= bsz <= max_slots and min_rows <= rows <= max_rows and hd == HEAD_DIM):
        return False
    kh = int(kr.shape[1])
    if kh <= 0 or qh % kh != 0:
        return False
    group = qh // kh
    if not (1 <= group <= 4):
        return False
    dtype = q.dtype
    if dtype not in _SUPPORTED_STREAM_DTYPES:
        return False
    if kc.dtype != dtype or vc.dtype != dtype or kr.dtype != dtype or vr.dtype != dtype:
        return False
    if (
        int(kc.shape[0]) != bsz
        or int(vc.shape[0]) != bsz
        or int(kr.shape[0]) != bsz
        or int(vr.shape[0]) != bsz
        or int(kc.shape[1]) != kh
        or int(vc.shape[1]) != kh
        or int(vr.shape[1]) != kh
        or int(kc.shape[2]) <= 0
        or int(kc.shape[2]) != int(vc.shape[2])
        or int(kr.shape[2]) != rows
        or int(vr.shape[2]) != rows
        or int(kc.shape[3]) != hd
        or int(vc.shape[3]) != hd
        or int(kr.shape[3]) != hd
        or int(vr.shape[3]) != hd
    ):
        return False
    if rel is not None and rel_basis is not None:
        if rel.ndim != 4 or rel.dtype != dtype or rel_basis.ndim != 2:
            return False
        if rel_basis.dtype not in _SUPPORTED_BASIS_DTYPES:
            return False
        rd = int(rel.shape[3])
        if (
            int(rel.shape[0]) != bsz
            or int(rel.shape[1]) != rows
            or int(rel.shape[2]) != qh
            or not (1 <= rd <= 64)
        ):
            return False
        rb0, rb1 = int(rel_basis.shape[0]), int(rel_basis.shape[1])
        if rb0 != rd and rb1 != rd:
            return False
    elif profiles is not None:
        if profiles.ndim != 4 or profiles.dtype != dtype:
            return False
        if (
            int(profiles.shape[0]) != bsz
            or int(profiles.shape[1]) != rows
            or int(profiles.shape[2]) != qh
            or int(profiles.shape[3]) < 1
        ):
            return False
    else:
        return False
    return True


# ---------------------------------------------------------------------------
# Clean-Room Metal 4.0 NAX Attention Shaders (mpp::tensor_ops::matmul2d)
# ---------------------------------------------------------------------------

_NAX_HEADER = _METAL["_NAX_HEADER"]

# Shared Metal 4.0 matmul2d(16, 32, 128) + matmul2d(16, 128, 32) core.
# Zero threadgroup memory, zero intra-loop barriers, register-direct T x T -> float NAX PV
# with 2-XOR online softmax and a separate bias-free far-plain loop on global layers.
_NAX_ATTEND_CORE = _METAL["_NAX_ATTEND_CORE"]

_NAX_EPILOGUE_DIRECT = _METAL["_NAX_EPILOGUE_DIRECT"]

_NAX_EPILOGUE_SPLIT = _METAL["_NAX_EPILOGUE_SPLIT"]

_NAX_MERGE_HEADER = r"""
inline float mtplx_nax_merge_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
"""

_NAX_MERGE_SOURCE = _METAL["_NAX_MERGE_SOURCE"]

_NAX_DIRECT_SOURCE = _NAX_ATTEND_CORE + _NAX_EPILOGUE_DIRECT
_NAX_SPLIT_SOURCE = _NAX_ATTEND_CORE + _NAX_EPILOGUE_SPLIT


@lru_cache(maxsize=1)
def _attend_nax_direct_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_attend_nax_direct",
        input_names=[
            "q", "kc", "vc", "kr", "vr",
            "rel_or_prof", "rel_basis", "sink", "gate",
            "anc_masks", "depths", "params", "pos_in", "cnt_in", "nw_in",
        ],
        output_names=["out"],
        header=_NAX_HEADER,
        source=_NAX_DIRECT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _attend_nax_split_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_attend_nax_split",
        input_names=[
            "q", "kc", "vc", "kr", "vr",
            "rel_or_prof", "rel_basis", "sink",
            "anc_masks", "depths", "params", "pos_in", "cnt_in", "nw_in",
        ],
        output_names=["part", "ml"],
        header=_NAX_HEADER,
        source=_NAX_SPLIT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _attend_nax_merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_attend_nax_merge",
        input_names=["part", "ml", "gate"],
        output_names=["out"],
        header=_NAX_MERGE_HEADER,
        source=_NAX_MERGE_SOURCE,
        ensure_row_contiguous=False,
    )


def _u32_scalar_arr(val: int | mx.array) -> mx.array:
    if isinstance(val, mx.array):
        return val.astype(mx.uint32).reshape(1) if (val.dtype != mx.uint32 or val.ndim != 1) else val
    return mx.array([int(val)], dtype=mx.uint32)


def _dispatch_nax(
    *,
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    sink: mx.array,
    gate_logits: mx.array | None,
    rel: mx.array | None,
    rel_basis: mx.array | None,
    profiles: mx.array | None,
    tree: bool,
    global_visit: bool,
    apply_tau: bool,
    n_splits: int,
    anc_masks: mx.array | None,
    depths: mx.array | None,
    params_mx: mx.array | None,
    pos_mx: mx.array | None,
    count_mx: mx.array | None,
    newest_mx: mx.array | None,
    window_size: int,
    log_floor: float,
    log_alpha: float,
    bank_start_mx: mx.array | None = None,
) -> mx.array:
    bsz, rows, qh, hd = (int(x) for x in q.shape)
    kh = int(kr.shape[1])
    group = qh // kh
    dtype = q.dtype

    use_rel_onfly = rel is not None and rel_basis is not None
    if use_rel_onfly:
        rd = int(rel.shape[3])
        rb0, rb1 = int(rel_basis.shape[0]), int(rel_basis.shape[1])
        if rb0 == rd:
            rel_basis_t = False
            extent = rb1
        elif rb1 == rd:
            rel_basis_t = True
            extent = rb0
        else:
            raise ValueError(f"rel_basis shape {tuple(rel_basis.shape)} incompatible with rel_dim={rd}")
        rel_or_prof = rel
        basis_in = rel_basis
        basis_dtype = rel_basis.dtype
    else:
        if profiles is None:
            raise ValueError("attend_nax requires either (rel, rel_basis) or profiles")
        rd = REL_DIM
        rel_basis_t = False
        extent = int(profiles.shape[3])
        rel_or_prof = profiles
        basis_in = sink
        basis_dtype = dtype

    has_gate = gate_logits is not None
    gate_in = sink if gate_logits is None else gate_logits

    packed_params = params_mx is not None
    if packed_params:
        params_in = params_mx if params_mx.dtype == mx.uint32 else params_mx.astype(mx.uint32)
        param_stride = int(params_in.shape[-1]) if params_in.ndim >= 2 else int(params_in.size)
        pos_in = params_in
        cnt_in = params_in
        # Packed cursors leave the newest-scalar argument free for the global bank starts.
        nw_in = params_in if bank_start_mx is None else bank_start_mx.view(mx.uint32)
    else:
        if pos_mx is None or count_mx is None or newest_mx is None:
            raise ValueError("attend_nax requires params_mx or (pos_mx, count_mx, newest_mx)")
        pos_in = _u32_scalar_arr(pos_mx)
        cnt_in = _u32_scalar_arr(count_mx)
        nw_in = _u32_scalar_arr(newest_mx)
        params_in = pos_in
        param_stride = 4

    anc_in = (
        params_in
        if (not tree or anc_masks is None)
        else (anc_masks if anc_masks.dtype == mx.uint32 else anc_masks.astype(mx.uint32))
    )
    dep_in = (
        params_in
        if (not tree or depths is None)
        else (depths if depths.dtype == mx.int32 else depths.astype(mx.int32))
    )

    ns = max(1, int(n_splits))
    direct = ns == 1
    scale_log2_bits = _f32_bits((hd ** -0.5) * LOG2E)
    base_template: list[tuple[str, Any]] = [
        ("T", dtype),
        ("TB", basis_dtype),
        ("TD", dep_in.dtype),
        ("W", rows),
        ("QH", qh),
        ("G", group),
        ("D", hd),
        ("RD", rd),
        ("EXTENT", extent),
        ("TREE", bool(tree)),
        ("GLOBAL", bool(global_visit)),
        ("APPLY_TAU", bool(apply_tau)),
        ("USE_REL_ONFLY", bool(use_rel_onfly)),
        ("REL_BASIS_T", bool(rel_basis_t)),
        ("PACKED_PARAMS", bool(packed_params)),
        ("HAS_BANK_START", bank_start_mx is not None),
        ("PARAM_STRIDE", int(param_stride)),
        ("WINDOW_SIZE", int(window_size)),
        ("NSPLITS", ns),
        ("SCALE_LOG2", scale_log2_bits),
        ("LOG2E_BITS", LOG2E_BITS),
        ("LOG_FLOOR", _f32_bits(log_floor)),
        ("LOG_ALPHA", _f32_bits(log_alpha)),
    ]

    tg_threads = 32 * group
    if direct:
        (out,) = _attend_nax_direct_kernel()(
            inputs=[
                q, kc, vc, kr, vr,
                rel_or_prof, basis_in, sink, gate_in,
                anc_in, dep_in, params_in, pos_in, cnt_in, nw_in,
            ],
            template=[*base_template, ("HAS_GATE", bool(has_gate))],
            grid=(tg_threads, kh, bsz),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(bsz, rows, qh * hd)],
            output_dtypes=[dtype],
        )
        return out

    part_shape = (ns, rows, qh, hd) if bsz == 1 else (bsz, ns, rows, qh, hd)
    ml_shape = (ns, rows, qh, 2) if bsz == 1 else (bsz, ns, rows, qh, 2)
    part, ml = _attend_nax_split_kernel()(
        inputs=[
            q, kc, vc, kr, vr,
            rel_or_prof, basis_in, sink,
            anc_in, dep_in, params_in, pos_in, cnt_in, nw_in,
        ],
        template=base_template,
        grid=(tg_threads * ns, kh, bsz),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[part_shape, ml_shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _attend_nax_merge_kernel()(
        inputs=[part, ml, gate_in],
        template=[
            ("T", dtype),
            ("W", rows),
            ("QH", qh),
            ("D", hd),
            ("NSPLITS", ns),
            ("HAS_GATE", bool(has_gate)),
        ],
        grid=(hd * qh, rows, bsz),
        threadgroup=(hd, 1, 1),
        output_shapes=[(bsz, rows, qh * hd)],
        output_dtypes=[dtype],
    )
    return out


def attend_nax_single(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    sink: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    gate_logits: mx.array | None = None,
    tree: bool = False,
    global_visit: bool = False,
    apply_tau: bool = False,
    ctx_len: int | None = None,
    valid_count: int | None = None,
    newest: int | None = None,
    window: int = 0,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    params_mx: mx.array | None = None,
    pos_mx: mx.array | None = None,
    count_mx: mx.array | None = None,
    newest_mx: mx.array | None = None,
    n_splits: int | None = None,
    log_floor: float = _DEFAULT_LOG_FLOOR,
    log_alpha: float = _DEFAULT_LOG_ALPHA,
) -> mx.array:
    """Single-slot (``B = 1``) Metal 4.0 NAX multi-row / tree attention.

    ReplaySite-safe: pass either ``params_mx`` (``uint32[4 or 5]`` = ``[ctx_len, valid_count,
    newest, window, ...]``) OR ``(pos_mx, count_mx, newest_mx)`` scalar ``uint32`` arrays so
    zero host scalars are baked into traced Metal graphs!
    """
    if int(q.shape[0]) != 1:
        raise ValueError(f"attend_nax_single expects B=1, got {tuple(q.shape)}")
    cap = int(kc.shape[2])
    if n_splits is not None and int(n_splits) > 0:
        ns = int(n_splits)
    elif global_visit:
        ref_n = int(ctx_len) if ctx_len is not None else cap
        ns = global_n_splits(ref_n)
    else:
        ref_v = int(valid_count) if valid_count is not None else cap
        ns = window_n_splits(ref_v)

    if params_mx is None and (pos_mx is None or count_mx is None or newest_mx is None):
        c_len = 0 if ctx_len is None else int(ctx_len)
        v_cnt = c_len if valid_count is None else int(valid_count)
        nw = 0 if newest is None else int(newest)
        win_sz = 0 if global_visit else (int(window) if int(window) > 0 else cap)
        params_mx = mx.array([c_len, v_cnt, nw, win_sz, ns], dtype=mx.uint32)

    win_tpl = 0 if global_visit else (int(window) if int(window) > 0 else cap)
    return _dispatch_nax(
        q=q,
        kc=kc,
        vc=vc,
        kr=kr,
        vr=vr,
        sink=sink,
        gate_logits=gate_logits,
        rel=rel,
        rel_basis=rel_basis,
        profiles=profiles,
        tree=tree,
        global_visit=global_visit,
        apply_tau=apply_tau,
        n_splits=ns,
        anc_masks=anc_masks_mx,
        depths=depths_mx,
        params_mx=params_mx,
        pos_mx=pos_mx,
        count_mx=count_mx,
        newest_mx=newest_mx,
        window_size=win_tpl,
        log_floor=log_floor,
        log_alpha=log_alpha,
    )


def attend_nax_multi_slot(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    sink: mx.array,
    params_mx: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    gate_logits: mx.array | None = None,
    tree: bool = False,
    global_visit: bool = False,
    bank_start_mx: mx.array | None = None,
    apply_tau: bool = False,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    max_hist: int | None = None,
    n_splits: int | None = None,
    log_floor: float = _DEFAULT_LOG_FLOOR,
    log_alpha: float = _DEFAULT_LOG_ALPHA,
) -> mx.array:
    """Multi-slot (``grid.z = B``) Metal 4.0 NAX attention.

    Args:
        q: ``(B, W, QH, 128)`` queries (up to four slots, or eight for forced small trees).
        kc, vc: ``(B, KH, CAP, 128)`` committed KV rings/banks.
        kr, vr: ``(B, KH, W, 128)`` own/tree KV rows.
        sink: ``(B, W, QH)`` per-head sink logits.
        params_mx: ``(B, 4)`` or ``(B, 5)`` ``uint32`` per-slot ``[ctx_len, valid_count, newest, window, ...]``.
        bank_start_mx: physical starts of unpadded global history, one int32 per slot.
        anc_masks_mx: optional ``(B, W)`` ``uint32`` ancestor bitmasks when ``tree=True``.
        depths_mx: optional ``(B, W)`` ``int32`` node depths when ``tree=True``.
    """
    bsz = int(q.shape[0])
    limit = tree_slot_limit(q.shape[1]) if tree and bsz > MAX_SLOTS else MAX_SLOTS
    if not (1 <= bsz <= limit):
        raise ValueError(f"attend_nax_multi_slot supports 1..{limit} slots, got B={bsz}")
    if params_mx.ndim != 2 or int(params_mx.shape[0]) != bsz or int(params_mx.shape[1]) < 4:
        raise ValueError(f"params_mx must have shape (B, >=4), got {tuple(params_mx.shape)}")
    if bank_start_mx is not None:
        if not global_visit or bank_start_mx.shape != (bsz,) or bank_start_mx.dtype != mx.int32:
            raise ValueError("bank_start_mx requires global attention and int32[B] starts")
        bank_start_mx = mx.contiguous(bank_start_mx)
    cap = int(kc.shape[2])
    if n_splits is not None and int(n_splits) > 0:
        ns = int(n_splits)
    else:
        ref_n = int(max_hist) if max_hist is not None else cap
        ns = global_n_splits(ref_n) if global_visit else window_n_splits(ref_n)

    return _dispatch_nax(
        q=q,
        kc=kc,
        vc=vc,
        kr=kr,
        vr=vr,
        sink=sink,
        gate_logits=gate_logits,
        rel=rel,
        rel_basis=rel_basis,
        profiles=profiles,
        tree=tree,
        global_visit=global_visit,
        apply_tau=apply_tau,
        n_splits=ns,
        anc_masks=anc_masks_mx,
        depths=depths_mx,
        params_mx=params_mx,
        bank_start_mx=bank_start_mx,
        pos_mx=None,
        count_mx=None,
        newest_mx=None,
        window_size=0,
        log_floor=log_floor,
        log_alpha=log_alpha,
    )


# ---------------------------------------------------------------------------
# Toggleable Inkling NAX Attention Experiments:
#   1) Strike 2E / 21-row Relative Attention (63 -> 64 packed NAX scheduling)
#   2) Native bfloat MMA Path (Metal 4.0 MPP / Metal 3.1 simdgroup_bfloat8x8 / M1-M2 FP32 fallback)
# All experiments are independently toggleable (OFF by default) and counted via routes.count.
# Existing W8 paths above remain the untouched B1 bit-parity oracle.
# ---------------------------------------------------------------------------


def exp_21row_enabled() -> bool:
    """Whether Strike 2E / 21-row packed NAX relative attention is opted in (default OFF)."""
    return os.environ.get(EXP_21ROW_ENV, "0").strip().lower() in _ON_VALUES


def exp_bfloat_mma_enabled() -> bool:
    """Whether the native bfloat MMA experiment is opted in (default OFF).

    Honors both ``MTPLX_INKLING_EXP_BFLOAT_MMA`` (primary / scoped override)
    and ``MTPLX_INKLING_BFLOAT_MMA`` (overnight qualification harness alias).
    """
    raw = os.environ.get(EXP_BFLOAT_MMA_ENV)
    if raw is None or not raw.strip():
        raw = os.environ.get(EXP_BFLOAT_MMA_ALIAS_ENV, "0")
    return raw.strip().lower() in _ON_VALUES


def _gpu_gen_number() -> int:
    arch = (nax_detect.gpu_architecture() or "").strip().lower()
    digits = ""
    for ch in arch:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    try:
        return int(digits[-2:]) if len(digits) >= 2 else (int(digits) if digits else 0)
    except ValueError:
        return 0


def bfloat_mma_capability(*, force_m1_fallback: bool = False) -> dict[str, Any]:
    """Explicit Metal capability probe for native bfloat MMA with FP32 accumulator policy.

    Tiers:
      - ``nax_mpp_bfloat``: Metal 4.0 NAX (M5+, ``nax_available()``) — ``mpp::tensor_ops::matmul2d``
        with native ``bfloat`` operands and FP32 ``cooperative_tensor<float>`` accumulator.
      - ``simdgroup_bfloat8x8``: Metal 3.1+ Apple9+ (M3/M4, or M5 under rehearsal) —
        ``simdgroup_bfloat8x8 x simdgroup_bfloat8x8 -> simdgroup_float8x8`` (FP32 accumulator).
      - ``simdgroup_float8x8_fallback``: M1/M2 (no hardware bfloat MMA) or forced fallback —
        exact BF16->FP32 bit-shift unpack into ``simdgroup_float8x8`` (FP32 accumulator).
    """
    on_gpu = (mx.default_device() == mx.gpu) and bool(mx.metal.is_available())
    if not on_gpu:
        return {
            "tier": "cpu_fallback",
            "metal_bfloat_mma": False,
            "mpp_nax_bfloat": False,
            "simdgroup_bfloat8x8": False,
            "accum_policy": BFLOAT_MMA_ACCUM_POLICY,
            "fallback_reason": "no_metal_gpu",
        }
    if force_m1_fallback:
        return {
            "tier": "simdgroup_float8x8_fallback",
            "metal_bfloat_mma": False,
            "mpp_nax_bfloat": False,
            "simdgroup_bfloat8x8": False,
            "accum_policy": BFLOAT_MMA_ACCUM_POLICY,
            "fallback_reason": "forced_m1_m2_fallback",
        }
    if available():
        return {
            "tier": "nax_mpp_bfloat",
            "metal_bfloat_mma": True,
            "mpp_nax_bfloat": True,
            "simdgroup_bfloat8x8": True,
            "accum_policy": BFLOAT_MMA_ACCUM_POLICY,
            "fallback_reason": None,
        }
    gen = _gpu_gen_number()
    if gen >= 15:
        return {
            "tier": "simdgroup_bfloat8x8",
            "metal_bfloat_mma": True,
            "mpp_nax_bfloat": False,
            "simdgroup_bfloat8x8": True,
            "accum_policy": BFLOAT_MMA_ACCUM_POLICY,
            "fallback_reason": "nax_unavailable_using_simdgroup_bfloat8x8",
        }
    return {
        "tier": "simdgroup_float8x8_fallback",
        "metal_bfloat_mma": False,
        "mpp_nax_bfloat": False,
        "simdgroup_bfloat8x8": False,
        "accum_policy": BFLOAT_MMA_ACCUM_POLICY,
        "fallback_reason": f"gpu_gen_{gen}_lacks_bfloat_mma",
    }


def bfloat_mma_supported(*, force_m1_fallback: bool = False) -> bool:
    """True when the active Metal GPU supports hardware bfloat MMA (NAX MPP or simdgroup_bfloat8x8)."""
    return bool(bfloat_mma_capability(force_m1_fallback=force_m1_fallback)["metal_bfloat_mma"])


def eligible_21row(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    max_rows: int = MAX_ROWS_21ROW,
    max_slots: int = MAX_SLOTS,
    check_available: bool = True,
) -> bool:
    """Eligibility check for Strike 2E / 21-row packed NAX attention (``W in 1..32``)."""
    return eligible(
        q, kc, vc, kr, vr,
        rel=rel,
        rel_basis=rel_basis,
        profiles=profiles,
        min_rows=1,
        max_rows=max_rows,
        max_slots=max_slots,
        check_available=check_available,
    )


# Strike 2E / 21-row packed NAX relative attention:
# Packs all G * W queries sharing one KV head into M = 16 NAX blocks (for Inkling's G=3, W=21:
# 63 queries -> 64 slots = 4 simdgroups sharing one KV head in L1 at 98.4% NAX utilization!).
# Preserves exact logical token count valid_count, per-(b, row, qhead) sink, causal/tree masks,
# global log-scaling tau, ring split/wrap segments, ragged child-relative positions, and strict
# padded-slot guards (slot >= G * W never writes OUT/PART/ML -> zero WAW hazard!).
_NAX_21ROW_CORE = _METAL["_NAX_21ROW_CORE"]

_NAX_21ROW_EPILOGUE_DIRECT = _METAL["_NAX_21ROW_EPILOGUE_DIRECT"]

_NAX_21ROW_EPILOGUE_SPLIT = _METAL["_NAX_21ROW_EPILOGUE_SPLIT"]

_NAX_21ROW_DIRECT_SOURCE = _NAX_21ROW_CORE + _NAX_21ROW_EPILOGUE_DIRECT
_NAX_21ROW_SPLIT_SOURCE = _NAX_21ROW_CORE + _NAX_21ROW_EPILOGUE_SPLIT


@lru_cache(maxsize=1)
def _attend_nax_21row_direct_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_attend_nax_21row_direct",
        input_names=[
            "q", "kc", "vc", "kr", "vr",
            "rel_or_prof", "rel_basis", "sink", "gate",
            "anc_masks", "depths", "params", "pos_in", "cnt_in", "nw_in",
        ],
        output_names=["out"],
        header=_NAX_HEADER,
        source=_NAX_21ROW_DIRECT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _attend_nax_21row_split_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_attend_nax_21row_split",
        input_names=[
            "q", "kc", "vc", "kr", "vr",
            "rel_or_prof", "rel_basis", "sink",
            "anc_masks", "depths", "params", "pos_in", "cnt_in", "nw_in",
        ],
        output_names=["part", "ml"],
        header=_NAX_HEADER,
        source=_NAX_21ROW_SPLIT_SOURCE,
        ensure_row_contiguous=False,
    )


def attend_nax_21row(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    sink: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    gate_logits: mx.array | None = None,
    tree: bool = False,
    global_visit: bool = False,
    apply_tau: bool = False,
    ctx_len: int | None = None,
    valid_count: int | None = None,
    newest: int | None = None,
    window: int = 0,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    child_rel_pos_mx: mx.array | None = None,
    params_mx: mx.array | None = None,
    pos_mx: mx.array | None = None,
    count_mx: mx.array | None = None,
    newest_mx: mx.array | None = None,
    n_splits: int | None = None,
    log_floor: float = _DEFAULT_LOG_FLOOR,
    log_alpha: float = _DEFAULT_LOG_ALPHA,
    require_switch: bool = False,
) -> mx.array:
    """Strike 2E / 21-row packed NAX relative attention (``W in 1..32``, ``63 -> 64`` packing).

    Preserves exact logical token count, attention sink, causal/tree masks, global ``tau``,
    split/wrap circular rings, and ragged child-relative positions. Falls back cleanly to
    the FP32 reference on M1-M4 or when NAX is unavailable (counted via ``routes.count``).
    """
    if require_switch and not exp_21row_enabled():
        _count_route("exp.inkling.21row_attend.declined.switch_off")
        return reference_attend_21row(
            q, kc, vc, kr, vr, sink,
            rel=rel, rel_basis=rel_basis, profiles=profiles, gate_logits=gate_logits,
            tree=tree, global_visit=global_visit, apply_tau=apply_tau,
            ctx_len=ctx_len, valid_count=valid_count, newest=newest, window=window,
            anc_masks_mx=anc_masks_mx, depths_mx=depths_mx, child_rel_pos_mx=child_rel_pos_mx,
            params_mx=params_mx, log_floor=log_floor, log_alpha=log_alpha,
        )

    if not eligible_21row(q, kc, vc, kr, vr, rel=rel, rel_basis=rel_basis, profiles=profiles, check_available=True):
        _count_route("exp.inkling.21row_attend.fallback.unavailable_or_shape")
        return reference_attend_21row(
            q, kc, vc, kr, vr, sink,
            rel=rel, rel_basis=rel_basis, profiles=profiles, gate_logits=gate_logits,
            tree=tree, global_visit=global_visit, apply_tau=apply_tau,
            ctx_len=ctx_len, valid_count=valid_count, newest=newest, window=window,
            anc_masks_mx=anc_masks_mx, depths_mx=depths_mx, child_rel_pos_mx=child_rel_pos_mx,
            params_mx=params_mx, log_floor=log_floor, log_alpha=log_alpha,
        )

    bsz, rows, qh, hd = (int(x) for x in q.shape)
    kh = int(kr.shape[1])
    group = qh // kh
    dtype = q.dtype
    cap = int(kc.shape[2])

    use_rel_onfly = rel is not None and rel_basis is not None
    if use_rel_onfly:
        rd = int(rel.shape[3])
        rb0, rb1 = int(rel_basis.shape[0]), int(rel_basis.shape[1])
        if rb0 == rd:
            rel_basis_t, extent = False, rb1
        elif rb1 == rd:
            rel_basis_t, extent = True, rb0
        else:
            raise ValueError(f"rel_basis shape {tuple(rel_basis.shape)} incompatible with rel_dim={rd}")
        rel_or_prof, basis_in, basis_dtype = rel, rel_basis, rel_basis.dtype
    else:
        if profiles is None:
            raise ValueError("attend_nax_21row requires (rel, rel_basis) or profiles")
        rd, rel_basis_t, extent = REL_DIM, False, int(profiles.shape[3])
        rel_or_prof, basis_in, basis_dtype = profiles, sink, dtype

    has_gate = gate_logits is not None
    gate_in = sink if gate_logits is None else gate_logits

    if n_splits is not None and int(n_splits) > 0:
        ns = int(n_splits)
    elif global_visit:
        ref_n = int(ctx_len) if ctx_len is not None else cap
        ns = global_n_splits(ref_n)
    else:
        ref_v = int(valid_count) if valid_count is not None else cap
        ns = window_n_splits(ref_v)

    if params_mx is None and (pos_mx is None or count_mx is None or newest_mx is None):
        c_len = 0 if ctx_len is None else int(ctx_len)
        v_cnt = c_len if valid_count is None else int(valid_count)
        nw = 0 if newest is None else int(newest)
        win_sz = 0 if global_visit else (int(window) if int(window) > 0 else cap)
        params_mx = mx.broadcast_to(
            mx.array([c_len, v_cnt, nw, win_sz, ns], dtype=mx.uint32)[None, :], (bsz, 5)
        )
        params_mx = mx.contiguous(params_mx)

    packed_params = params_mx is not None
    if packed_params:
        params_in = params_mx if params_mx.dtype == mx.uint32 else params_mx.astype(mx.uint32)
        if params_in.ndim == 1:
            params_in = mx.contiguous(mx.broadcast_to(params_in[None, :], (bsz, int(params_in.size))))
        param_stride = int(params_in.shape[-1])
        pos_in = cnt_in = nw_in = params_in
    else:
        pos_in = _u32_scalar_arr(pos_mx)
        cnt_in = _u32_scalar_arr(count_mx)
        nw_in = _u32_scalar_arr(newest_mx)
        params_in = pos_in
        param_stride = 4

    has_child_pos = (not tree) and (child_rel_pos_mx is not None)
    anc_in = (
        params_in
        if (not tree or anc_masks_mx is None)
        else mx.contiguous(anc_masks_mx.astype(mx.uint32))
    )
    if tree and depths_mx is not None:
        dep_in = mx.contiguous(depths_mx.astype(mx.int32))
    elif has_child_pos:
        dep_in = mx.contiguous(child_rel_pos_mx.astype(mx.int32))
    else:
        dep_in = params_in

    win_tpl = 0 if global_visit else (int(window) if int(window) > 0 else cap)
    q_blocks = (group * rows + 15) // 16
    nsg = min(q_blocks, 4)
    z_groups = (q_blocks + nsg - 1) // nsg
    tg_threads = 32 * nsg
    scale_log2_bits = _f32_bits((hd ** -0.5) * LOG2E)

    _count_route(f"exp.inkling.21row_attend.dispatched.w{rows}")
    base_template: list[tuple[str, Any]] = [
        ("T", dtype),
        ("TB", basis_dtype),
        ("TD", dep_in.dtype),
        ("W", rows),
        ("QH", qh),
        ("G", group),
        ("NSG", nsg),
        ("D", hd),
        ("RD", rd),
        ("EXTENT", extent),
        ("TREE", bool(tree)),
        ("HAS_CHILD_POS", bool(has_child_pos)),
        ("GLOBAL", bool(global_visit)),
        ("APPLY_TAU", bool(apply_tau)),
        ("USE_REL_ONFLY", bool(use_rel_onfly)),
        ("REL_BASIS_T", bool(rel_basis_t)),
        ("PACKED_PARAMS", bool(packed_params)),
        ("PARAM_STRIDE", int(param_stride)),
        ("WINDOW_SIZE", int(win_tpl)),
        ("NSPLITS", ns),
        ("SCALE_LOG2", scale_log2_bits),
        ("LOG2E_BITS", LOG2E_BITS),
        ("LOG_FLOOR", _f32_bits(log_floor)),
        ("LOG_ALPHA", _f32_bits(log_alpha)),
    ]

    if ns == 1:
        (out,) = _attend_nax_21row_direct_kernel()(
            inputs=[
                q, kc, vc, kr, vr,
                rel_or_prof, basis_in, sink, gate_in,
                anc_in, dep_in, params_in, pos_in, cnt_in, nw_in,
            ],
            template=[*base_template, ("HAS_GATE", bool(has_gate))],
            grid=(tg_threads, kh, bsz * z_groups),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(bsz, rows, qh * hd)],
            output_dtypes=[dtype],
        )
        return out

    part_shape = (ns, rows, qh, hd) if bsz == 1 else (bsz, ns, rows, qh, hd)
    ml_shape = (ns, rows, qh, 2) if bsz == 1 else (bsz, ns, rows, qh, 2)
    part, ml = _attend_nax_21row_split_kernel()(
        inputs=[
            q, kc, vc, kr, vr,
            rel_or_prof, basis_in, sink,
            anc_in, dep_in, params_in, pos_in, cnt_in, nw_in,
        ],
        template=base_template,
        grid=(tg_threads * ns, kh, bsz * z_groups),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[part_shape, ml_shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _attend_nax_merge_kernel()(
        inputs=[part, ml, gate_in],
        template=[
            ("T", dtype),
            ("W", rows),
            ("QH", qh),
            ("D", hd),
            ("NSPLITS", ns),
            ("HAS_GATE", bool(has_gate)),
        ],
        grid=(hd * qh, rows, bsz),
        threadgroup=(hd, 1, 1),
        output_shapes=[(bsz, rows, qh * hd)],
        output_dtypes=[dtype],
    )
    return out


def reference_attend_21row(
    q: mx.array,
    kc: mx.array,
    vc: mx.array,
    kr: mx.array,
    vr: mx.array,
    sink: mx.array,
    *,
    rel: mx.array | None = None,
    rel_basis: mx.array | None = None,
    profiles: mx.array | None = None,
    gate_logits: mx.array | None = None,
    tree: bool = False,
    global_visit: bool = False,
    apply_tau: bool = False,
    ctx_len: int | None = None,
    valid_count: int | None = None,
    newest: int | None = None,
    window: int = 0,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    child_rel_pos_mx: mx.array | None = None,
    params_mx: mx.array | None = None,
    log_floor: float = _DEFAULT_LOG_FLOOR,
    log_alpha: float = _DEFAULT_LOG_ALPHA,
) -> mx.array:
    """Exact FP32 MLX reference oracle for Strike 2E / 21-row relative attention."""
    bsz, rows, qh, hd = (int(x) for x in q.shape)
    kh = int(kr.shape[1])
    group = qh // kh
    cap = int(kc.shape[2])
    scale = hd ** -0.5

    if profiles is None:
        if rel is None or rel_basis is None:
            raise ValueError("reference_attend_21row requires (rel, rel_basis) or profiles")
        rd = int(rel.shape[-1])
        basis_2d = rel_basis.astype(mx.float32)
        if int(basis_2d.shape[0]) != rd:
            basis_2d = basis_2d.T
        prof_f32 = rel.astype(mx.float32) @ basis_2d
    else:
        prof_f32 = profiles.astype(mx.float32)
    extent = int(prof_f32.shape[-1])

    p_rows: list[tuple[int, int, int, int]] = []
    if params_mx is not None:
        p_np = params_mx.reshape(bsz, -1).tolist()
        for b in range(bsz):
            p_rows.append((int(p_np[b][0]), int(p_np[b][1]), int(p_np[b][2]), int(p_np[b][3])))
    else:
        c0 = 0 if ctx_len is None else int(ctx_len)
        v0 = c0 if valid_count is None else int(valid_count)
        n0 = 0 if newest is None else int(newest)
        w0 = 0 if global_visit else (int(window) if int(window) > 0 else cap)
        p_rows = [(c0, v0, n0, w0)] * bsz

    outs: list[mx.array] = []
    for b in range(bsz):
        c_len, v_cnt, nw, win = p_rows[b]
        v_cnt = max(0, min(v_cnt, cap))
        ring_start, seg1_phys0, seg1_len, seg2_len = ring_segments(v_cnt, nw, cap, is_global=global_visit)

        k_parts, v_parts = [], []
        if seg1_len > 0:
            k_parts.append(kc[b, :, seg1_phys0 : seg1_phys0 + seg1_len, :])
            v_parts.append(vc[b, :, seg1_phys0 : seg1_phys0 + seg1_len, :])
        if seg2_len > 0:
            k_parts.append(kc[b, :, :seg2_len, :])
            v_parts.append(vc[b, :, :seg2_len, :])
        k_parts.append(kr[b])
        v_parts.append(vr[b])
        k_all = mx.repeat(mx.concatenate(k_parts, axis=1), group, axis=0).astype(mx.float32)  # (QH, v+W, D)
        v_all = mx.repeat(mx.concatenate(v_parts, axis=1), group, axis=0).astype(mx.float32)  # (QH, v+W, D)
        qb = q[b].transpose(1, 0, 2).astype(mx.float32)  # (QH, W, D)

        if tree and depths_mx is not None:
            deps = [int(x) for x in depths_mx.reshape(bsz, rows)[b].tolist()]
            amasks = [int(x) for x in anc_masks_mx.reshape(bsz, rows)[b].tolist()]
        elif child_rel_pos_mx is not None:
            deps = [int(x) for x in child_rel_pos_mx.reshape(bsz, rows)[b].tolist()]
            amasks = None
        else:
            deps = list(range(rows))
            amasks = None

        total_k = v_cnt + rows
        scores = (qb @ k_all.transpose(0, 2, 1)) * scale  # (QH, W, total_k)
        row_outs = []
        for r in range(rows):
            tau = 1.0
            if apply_tau and global_visit:
                d_val = (c_len + deps[r] + 1) / float(log_floor)
                tau = 1.0 + float(log_alpha) * math.log(max(d_val, 1.0))
            dists = []
            vis = []
            for j in range(v_cnt):
                dist = (v_cnt - j) + deps[r]
                dists.append(dist)
                vis.append(global_visit or (0 <= dist < win))
            for c_idx in range(rows):
                if tree and amasks is not None:
                    ok = bool((amasks[r] >> c_idx) & 1)
                    dist = deps[r] - deps[c_idx]
                    ok = ok and (global_visit or (0 <= dist < win))
                else:
                    dist = deps[r] - deps[c_idx]
                    ok = (c_idx <= r) and (dist >= 0) and (global_visit or dist < win)
                dists.append(dist)
                vis.append(ok)

            sc_r = scores[:, r, :] * tau  # (QH, total_k)
            bias_cols = []
            for idx_k, (dist, ok) in enumerate(zip(dists, vis)):
                if ok and 0 <= dist < extent:
                    bias_cols.append(prof_f32[b, r, :, dist] * tau)
                else:
                    bias_cols.append(mx.zeros((qh,), dtype=mx.float32))
            bias_mat = mx.stack(bias_cols, axis=1)  # (QH, total_k)
            vis_arr = mx.array(vis, dtype=mx.bool_)[None, :]
            logits = mx.where(vis_arr, sc_r + bias_mat, mx.array(-1e30, dtype=mx.float32))
            sink_r = sink[b, r, :].astype(mx.float32)[:, None]  # (QH, 1)
            logits_with_sink = mx.concatenate([logits, sink_r], axis=1)
            probs = mx.softmax(logits_with_sink, axis=1, precise=True)[:, :total_k]
            o_r = (probs[:, None, :] @ v_all)[:, 0, :]  # (QH, D)
            row_outs.append(o_r.reshape(qh * hd))
        out_b = mx.stack(row_outs, axis=0).astype(q.dtype)  # (W, QH*D)
        if gate_logits is not None:
            g = gate_logits[b].astype(mx.float32)
            sig = mx.where(g < 0, 1.0 / (1.0 + mx.exp(mx.abs(g))), 1.0 - 1.0 / (1.0 + mx.exp(mx.abs(g))))
            out_b = (out_b.astype(mx.float32) * sig).astype(q.dtype)
        outs.append(out_b)
    return mx.stack(outs, axis=0)


# ---------------------------------------------------------------------------
# Experiment 2: Native bfloat MMA Kernels (Metal 4.0 MPP / Metal 3.1 simdgroup_bfloat8x8
# / M1-M2 Portable FP32-Unpacked simdgroup_float8x8 Fallback) — Strict FP32 Accumulator Policy
# ---------------------------------------------------------------------------

_BFLOAT_MMA_NAX_SOURCE = _METAL["_BFLOAT_MMA_NAX_SOURCE"]

_BFLOAT_MMA_SG_HEADER = r"""
#include <metal_simdgroup_matrix>
"""

_BFLOAT_MMA_SG_SOURCE = _METAL["_BFLOAT_MMA_SG_SOURCE"]

_BFLOAT_MMA_FP32_FALLBACK_SOURCE = _METAL["_BFLOAT_MMA_FP32_FALLBACK_SOURCE"]


@lru_cache(maxsize=1)
def _bfloat_mma_nax_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_bfloat_mma_nax",
        input_names=["a", "b"],
        output_names=["out"],
        header=_NAX_HEADER,
        source=_BFLOAT_MMA_NAX_SOURCE,
    )


@lru_cache(maxsize=1)
def _bfloat_mma_sg_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_bfloat_mma_sg",
        input_names=["a", "b"],
        output_names=["out"],
        header=_BFLOAT_MMA_SG_HEADER,
        source=_BFLOAT_MMA_SG_SOURCE,
    )


@lru_cache(maxsize=1)
def _bfloat_mma_fp32_fallback_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_bfloat_mma_fp32_fallback",
        input_names=["a", "b"],
        output_names=["out"],
        header=_BFLOAT_MMA_SG_HEADER,
        source=_BFLOAT_MMA_FP32_FALLBACK_SOURCE,
    )


def bfloat_mma_matmul(
    a: mx.array,
    b: mx.array,
    *,
    out_dtype: Any = mx.bfloat16,
    backend: str = "auto",
    force_m1_fallback: bool = False,
) -> mx.array:
    """Compute ``A[M, K] @ B[N, K]^T`` via native bfloat MMA with strict FP32 accumulator policy.

    Automatically dispatches across:
      1. ``nax_mpp_bfloat`` (Metal 4.0 NAX/MPP ``matmul2d`` with ``bfloat -> float``)
      2. ``simdgroup_bfloat8x8`` (Metal 3.1+ Apple9+ M3/M4 ``simdgroup_bfloat8x8 -> float8x8``)
      3. ``simdgroup_float8x8_fallback`` (M1/M2 portable BF16->FP32 unpack + ``simdgroup_float8x8``)
    """
    if a.ndim != 2 or b.ndim != 2 or int(a.shape[1]) != int(b.shape[1]):
        raise ValueError(f"Expected 2D (M, K) and (N, K), got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dtype != mx.bfloat16 or b.dtype != mx.bfloat16:
        _count_route("exp.inkling.bfloat_mma.fallback.non_bf16_dtype")
        res = a.astype(mx.float32) @ b.astype(mx.float32).T
        return res.astype(out_dtype)

    cap = bfloat_mma_capability(force_m1_fallback=force_m1_fallback)
    tier = cap["tier"] if backend == "auto" else str(backend)
    if tier == "cpu_fallback":
        _count_route("exp.inkling.bfloat_mma.fallback.cpu")
        res = a.astype(mx.float32) @ b.astype(mx.float32).T
        return res.astype(out_dtype)

    m_len, _k_len = int(a.shape[0]), int(a.shape[1])
    n_len = int(b.shape[0])
    a_c = mx.contiguous(a)
    b_c = mx.contiguous(b)

    if tier == "nax_mpp_bfloat":
        _count_route("exp.inkling.bfloat_mma.nax_mpp")
        (out_f32,) = _bfloat_mma_nax_kernel()(
            inputs=[a_c, b_c],
            grid=(32 * ((n_len + 31) // 32), (m_len + 15) // 16, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(m_len, n_len)],
            output_dtypes=[mx.float32],
        )
    elif tier == "simdgroup_bfloat8x8":
        _count_route("exp.inkling.bfloat_mma.simdgroup_bf8x8")
        (out_f32,) = _bfloat_mma_sg_kernel()(
            inputs=[a_c, b_c],
            grid=(32 * ((n_len + 7) // 8), (m_len + 7) // 8, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(m_len, n_len)],
            output_dtypes=[mx.float32],
        )
    else:
        _count_route("exp.inkling.bfloat_mma.fp32_fallback")
        (out_f32,) = _bfloat_mma_fp32_fallback_kernel()(
            inputs=[a_c, b_c],
            grid=(32 * ((n_len + 7) // 8), (m_len + 7) // 8, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(m_len, n_len)],
            output_dtypes=[mx.float32],
        )
    return out_f32 if out_dtype == mx.float32 else out_f32.astype(out_dtype)


def attend_nax_metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal 4.0/3.1 compiler verification."""
    header = _NAX_HEADER + "\nconstant constexpr bool HAS_BANK_START = GLOBAL && PACKED_PARAMS;\n"
    return {
        "attend_nax_direct": (header, _NAX_DIRECT_SOURCE),
        "attend_nax_split": (header, _NAX_SPLIT_SOURCE),
        "attend_nax_merge": (_NAX_MERGE_HEADER, _NAX_MERGE_SOURCE),
        "attend_nax_21row_direct": (_NAX_HEADER, _NAX_21ROW_DIRECT_SOURCE),
        "attend_nax_21row_split": (_NAX_HEADER, _NAX_21ROW_SPLIT_SOURCE),
        "bfloat_mma_nax": (_NAX_HEADER, _BFLOAT_MMA_NAX_SOURCE),
        "bfloat_mma_sg": (_BFLOAT_MMA_SG_HEADER, _BFLOAT_MMA_SG_SOURCE),
        "bfloat_mma_fp32_fallback": (_BFLOAT_MMA_SG_HEADER, _BFLOAT_MMA_FP32_FALLBACK_SOURCE),
    }


__all__ = [
    "BFLOAT_MMA_ACCUM_POLICY",
    "BK",
    "ENV_SWITCH",
    "EXP_21ROW_ENV",
    "EXP_BFLOAT_MMA_ENV",
    "EXTENT",
    "GROUP",
    "HEADS",
    "HEAD_DIM",
    "KV_HEADS",
    "LOG2E",
    "LOG2E_BITS",
    "MAX_ROWS",
    "MAX_ROWS_21ROW",
    "MAX_SLOTS",
    "MIN_ROWS",
    "REL_DIM",
    "SCALE_128_BITS",
    "SCALE_LOG2_128_BITS",
    "SPLIT_BANDS",
    "attend_nax_21row",
    "attend_nax_metal_sources_for_syntax_check",
    "attend_nax_multi_slot",
    "attend_nax_single",
    "available",
    "bfloat_mma_capability",
    "bfloat_mma_matmul",
    "bfloat_mma_supported",
    "eligible",
    "eligible_21row",
    "enabled",
    "exp_21row_enabled",
    "exp_bfloat_mma_enabled",
    "global_n_splits",
    "is_plain_far_tile",
    "reference_attend_21row",
    "ring_segments",
    "split_key_range",
    "split_segment_slices",
    "window_n_splits",
]
