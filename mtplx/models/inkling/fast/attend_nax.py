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
from mtplx.nax_detect import nax_available
from .. import launch_limits
from .routes import count as _count_route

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

_NAX_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline float mtplx_nax_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float mtplx_nax_depth_tau(int pos_plus_1, float log_floor, float log_alpha) {
    const float d = static_cast<float>(pos_plus_1) / log_floor;
    const float m = (d > 1.0f) ? d : 1.0f;
    return 1.0f + log_alpha * metal::precise::log(m);
}
"""

# Shared Metal 4.0 matmul2d(16, 32, 128) + matmul2d(16, 128, 32) core.
# Zero threadgroup memory, zero intra-loop barriers, register-direct T x T -> float NAX PV
# with 2-XOR online softmax and a separate bias-free far-plain loop on global layers.
_NAX_ATTEND_CORE = r"""
    constexpr int BK_TILE = 32;
    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int qhead = kv_head * G + sg;

    // Apple NAX 16x32 / 16x128 cooperative-tensor lane coordinates:
    // lane holds rows (fm, fm + 8) and 4 consecutive columns (fn .. fn + 3) per 16-wide tile.
    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const bool oka = (ra < W);
    const bool okb = (rb < W);

    int ctx_len = 0;
    int valid_count = 0;
    int newest = 0;
    int win = 0;
    if constexpr (PACKED_PARAMS) {
        (void)pos_in;
        (void)cnt_in;
        (void)nw_in;
        (void)WINDOW_SIZE;
        const int pbase = b * PARAM_STRIDE;
        ctx_len = int(params[pbase + 0]);
        valid_count = int(params[pbase + 1]);
        newest = int(params[pbase + 2]);
        win = int(params[pbase + 3]);
    } else {
        (void)params;
        (void)PARAM_STRIDE;
        ctx_len = int(pos_in[0]);
        valid_count = int(cnt_in[0]);
        newest = int(nw_in[0]);
        win = WINDOW_SIZE;
    }

    const int cap = int(kc_shape[2]);
    // The global bank starts after each slot's left padding. Rebase both physical
    // pointers once so near/far tiles and relative distances stay in logical space.
    const int base = HAS_BANK_START ? metal::clamp(int(nw_in[b]), 0, cap) : 0;
    valid_count = metal::clamp(valid_count, 0, cap - base);

    // Per-lane tree / causal metadata and global log-scaling tau.
    const float base_scale_log2 = as_type<float>(uint(SCALE_LOG2));
    const float log2e = as_type<float>(uint(LOG2E_BITS));
    if constexpr (!(APPLY_TAU && GLOBAL)) {
        (void)ctx_len;
        (void)LOG_FLOOR;
        (void)LOG_ALPHA;
    }
    if constexpr (!TREE) {
        (void)anc_masks;
        (void)depths;
    }

    int dep[2] = {0, 0};
    uint amask[2] = {0u, 0u};
    if constexpr (TREE) {
        if (oka) { dep[0] = int(depths[b * W + ra]); amask[0] = anc_masks[b * W + ra]; }
        if (okb) { dep[1] = int(depths[b * W + rb]); amask[1] = anc_masks[b * W + rb]; }
    } else {
        dep[0] = oka ? ra : 0;
        dep[1] = okb ? rb : 0;
    }

    float qk_scale[2] = {base_scale_log2, base_scale_log2};
    float b_scale[2] = {log2e, log2e};
    if constexpr (APPLY_TAU && GLOBAL) {
        const float log_floor = as_type<float>(uint(LOG_FLOOR));
        const float log_alpha = as_type<float>(uint(LOG_ALPHA));
        if (oka) {
            const float tau0 = mtplx_nax_depth_tau(ctx_len + dep[0] + 1, log_floor, log_alpha);
            qk_scale[0] = base_scale_log2 * tau0;
            b_scale[0] = log2e * tau0;
        }
        if (okb) {
            const float tau1 = mtplx_nax_depth_tau(ctx_len + dep[1] + 1, log_floor, log_alpha);
            qk_scale[1] = base_scale_log2 * tau1;
            b_scale[1] = log2e * tau1;
        }
    }

    // Online softmax state in registers (finite floor -1e30f prevents -inf - (-inf) = NaN on masked tiles).
    float m[2] = {-1e30f, -1e30f};
    float den[2] = {0.0f, 0.0f};
    if (split == 0) {
        if (oka) {
            m[0] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(ra) * sink_strides[1] + int64_t(qhead) * sink_strides[2]]
            ) * log2e;
            den[0] = 1.0f;
        }
        if (okb) {
            m[1] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(rb) * sink_strides[1] + int64_t(qhead) * sink_strides[2]]
            ) * log2e;
            den[1] = 1.0f;
        }
    }

    // Zero-TG register-resident Q cooperative tensor & NAX matmul2d ops (reduced_precision=true).
    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const device T* q_bh = q + int64_t(b) * q_strides[0] + int64_t(qhead) * q_strides[2];
    dtensor tQ(const_cast<device T*>(q_bh), ext2{D, W}, str2{int32_t(q_strides[3]), int32_t(q_strides[1])});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK_TILE, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    if constexpr (W == 16) {
        Qc.load(tQ.template slice<D, 16>(0, 0));
    } else {
        Qc.load(tQ.slice(0, 0));
    }
    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(tQ.template slice<D, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, kslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    // Ring-buffer contiguous segment decomposition for committed keys [0 .. valid_count - 1].
    const int ring_start = (!GLOBAL && cap > 0 && valid_count > 0)
        ? (((newest + 1 - valid_count) % cap + cap) % cap)
        : 0;
    const int seg1_len = (valid_count > 0)
        ? (GLOBAL ? valid_count : metal::min(valid_count, cap - ring_start))
        : 0;
    const int seg2_len = valid_count - seg1_len;

    const int raw_chunk = (valid_count + NSPLITS - 1) / NSPLITS;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int kbeg = split * chunk_c;
    const int kend = metal::min(kbeg + chunk_c, valid_count);

    const device T* k_head = kc + int64_t(b) * kc_strides[0] + int64_t(kv_head) * kc_strides[1] + int64_t(base) * kc_strides[2];
    const device T* v_head = vc + int64_t(b) * vc_strides[0] + int64_t(kv_head) * vc_strides[1] + int64_t(base) * vc_strides[2];
    const int32_t k_s2 = int32_t(kc_strides[2]);
    const int32_t k_s3 = int32_t(kc_strides[3]);
    const int32_t v_s2 = int32_t(vc_strides[2]);
    const int32_t v_s3 = int32_t(vc_strides[3]);

    // 1A. Dedicated bias-free far-plain loop on global layers (zero rel registers, zero branches!).
    int seg0_off = 0;
    if constexpr (GLOBAL) {
        const int s_beg = kbeg;
        const int s_end = metal::min(kend, seg1_len);
        const int seg_len = s_end - s_beg;
        if (seg_len > 0) {
            const int plain_keys = metal::min(seg_len, metal::max(0, (valid_count - EXTENT + 1) - s_beg));
            const int plain_end = (plain_keys / BK_TILE) * BK_TILE;
            if (plain_end > 0) {
                dtensor tK(const_cast<device T*>(k_head + int64_t(s_beg) * int64_t(k_s2)),
                           ext2{D, seg_len}, str2{k_s3, k_s2});
                dtensor tV(const_cast<device T*>(v_head + int64_t(s_beg) * int64_t(v_s2)),
                           ext2{D, seg_len}, str2{v_s3, v_s2});
                for (; seg0_off < plain_end; seg0_off += BK_TILE) {
                    auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                    {
                        auto ks = tK.template slice<D, BK_TILE>(0, seg0_off);
                        qk_op.run(Qc, ks, Sc);
                    }
                    float mx_[2] = {m[0], m[1]};
                    float f[2];
                    float sum[2] = {0.0f, 0.0f};
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const bool okr = (h != 0) ? okb : oka;
                        const float e = okr ? (Sc[i] * qk_scale[h]) : -INFINITY;
                        Sc[i] = e;
                        mx_[h] = metal::max(mx_[h], e);
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                        f[r] = metal::fast::exp2(m[r] - mx_[r]);
                        m[r] = mx_[r];
                    }
                    auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                        Ph[i] = T(p);
                        sum[h] += p;
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        sum[r] += simd_shuffle_xor(sum[r], 1);
                        sum[r] += simd_shuffle_xor(sum[r], 8);
                        den[r] = metal::fma(den[r], f[r], sum[r]);
                    }
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < D / 2; ++i) {
                        Oc[i] *= f[(i >> 2) & 1];
                    }
                    auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                    {
                        auto vs = tV.template slice<D, BK_TILE>(0, seg0_off);
                        pv_op.run(Pc, vs, Oc);
                    }
                }
            }
        }
    }

    // Check if this split still has near / sliding / tail committed keys or own/tree rows.
    const bool has_near_seg0 = (metal::min(kend, seg1_len) - kbeg) > seg0_off;
    const bool has_near_seg1 = (!GLOBAL) && (seg2_len > 0) && (metal::min(kend, valid_count) > metal::max(kbeg, seg1_len));
    const bool has_own_rows = (split == NSPLITS - 1);

    if (has_near_seg0 || has_near_seg1 || has_own_rows) {
        const int64_t rop_s0 = rel_or_prof_strides[0];
        const int64_t rop_s1 = rel_or_prof_strides[1];
        const int64_t rop_s2 = rel_or_prof_strides[2];
        const int64_t rop_s3 = rel_or_prof_strides[3];
        const device T* rop_bh = rel_or_prof + int64_t(b) * rop_s0 + int64_t(qhead) * rop_s2;
        const device T* rop_a = rop_bh + int64_t(oka ? ra : 0) * rop_s1;
        const device T* rop_b = rop_bh + int64_t(okb ? rb : 0) * rop_s1;

        // Register-cached rel_h[2][RD] for on-the-fly relative bias (only live in near loop!).
        float rel_a[USE_REL_ONFLY ? RD : 1];
        float rel_b[USE_REL_ONFLY ? RD : 1];
        if constexpr (USE_REL_ONFLY) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                rel_a[rd] = oka ? static_cast<float>(rop_a[int64_t(rd) * rop_s3]) : 0.0f;
                rel_b[rd] = okb ? static_cast<float>(rop_b[int64_t(rd) * rop_s3]) : 0.0f;
            }
        } else {
            (void)rel_a;
            (void)rel_b;
            (void)rel_basis;
            (void)rel_basis_strides;
            (void)REL_BASIS_T;
        }

        auto eval_rel_bias = [&](int h, int dist) -> float {
            if (dist < 0 || dist >= EXTENT) return 0.0f;
            if constexpr (USE_REL_ONFLY) {
                const int64_t rb_s_rd = REL_BASIS_T ? rel_basis_strides[1] : rel_basis_strides[0];
                const int64_t rb_s_dist = REL_BASIS_T ? rel_basis_strides[0] : rel_basis_strides[1];
                const device TB* rbc = rel_basis + int64_t(dist) * rb_s_dist;
                float b_acc = 0.0f;
                if constexpr (REL_BASIS_T && (RD % 4 == 0)) {
                    if (rb_s_rd == 1 && ((rb_s_dist & 3) == 0)) {
                        const device vec<TB, 4>* rb4 = reinterpret_cast<const device vec<TB, 4>*>(rbc);
                        #pragma clang loop unroll(full)
                        for (int rd4 = 0; rd4 < RD / 4; ++rd4) {
                            const float4 rv4 = (h != 0)
                                ? float4(rel_b[rd4 * 4 + 0], rel_b[rd4 * 4 + 1], rel_b[rd4 * 4 + 2], rel_b[rd4 * 4 + 3])
                                : float4(rel_a[rd4 * 4 + 0], rel_a[rd4 * 4 + 1], rel_a[rd4 * 4 + 2], rel_a[rd4 * 4 + 3]);
                            b_acc += metal::dot(rv4, float4(rb4[rd4]));
                        }
                        return b_acc;
                    }
                }
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const float rv = (h != 0) ? rel_b[rd] : rel_a[rd];
                    b_acc = metal::fma(rv, static_cast<float>(rbc[int64_t(rd) * rb_s_rd]), b_acc);
                }
                return b_acc;
            } else {
                const device T* pr = (h != 0) ? rop_b : rop_a;
                return static_cast<float>(pr[int64_t(dist) * rop_s3]);
            }
        };

        // 1B. Near / Sliding committed segments.
        constexpr int N_SEGS = GLOBAL ? 1 : 2;
        for (int seg_id = 0; seg_id < N_SEGS; ++seg_id) {
            if (seg_id == 1 && seg2_len <= 0) break;
            const int s_beg = (seg_id == 0) ? kbeg : metal::max(kbeg, seg1_len);
            const int s_end = (seg_id == 0) ? metal::min(kend, seg1_len) : metal::min(kend, valid_count);
            const int seg_len = s_end - s_beg;
            int off = (seg_id == 0) ? seg0_off : 0;
            if (off >= seg_len) continue;

            const int phys_start = (seg_id == 0) ? (ring_start + s_beg) : (s_beg - seg1_len);
            dtensor tK(const_cast<device T*>(k_head + int64_t(phys_start) * int64_t(k_s2)),
                       ext2{D, seg_len}, str2{k_s3, k_s2});
            dtensor tV(const_cast<device T*>(v_head + int64_t(phys_start) * int64_t(v_s2)),
                       ext2{D, seg_len}, str2{v_s3, v_s2});

            for (; off < seg_len; off += BK_TILE) {
                const bool full = (off + BK_TILE <= seg_len);
                const int tile_len = full ? BK_TILE : (seg_len - off);
                const int log_k0 = s_beg + off;
                auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                if (full) {
                    auto ks = tK.template slice<D, BK_TILE>(0, off);
                    qk_op.run(Qc, ks, Sc);
                } else {
                    auto ks = tK.slice(0, off);
                    qk_op.run(Qc, ks, Sc);
                }

                float mx_[2] = {m[0], m[1]};
                float f[2];
                float sum[2] = {0.0f, 0.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const bool okr = (h != 0) ? okb : oka;
                    const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                    float e = -INFINITY;
                    if (okr && (full || k_local < tile_len)) {
                        const int dist = (valid_count - (log_k0 + k_local)) + dep[h];
                        if (GLOBAL || (dist >= 0 && dist < win)) {
                            const float bias = eval_rel_bias(h, dist);
                            e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                        }
                    }
                    Sc[i] = e;
                    mx_[h] = metal::max(mx_[h], e);
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                    f[r] = metal::fast::exp2(m[r] - mx_[r]);
                    m[r] = mx_[r];
                }
                auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                    Ph[i] = T(p);
                    sum[h] += p;
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    sum[r] += simd_shuffle_xor(sum[r], 1);
                    sum[r] += simd_shuffle_xor(sum[r], 8);
                    den[r] = metal::fma(den[r], f[r], sum[r]);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < D / 2; ++i) {
                    Oc[i] *= f[(i >> 2) & 1];
                }
                auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                if (full) {
                    auto vs = tV.template slice<D, BK_TILE>(0, off);
                    pv_op.run(Pc, vs, Oc);
                } else {
                    auto vs = tV.slice(0, off);
                    pv_op.run(Pc, vs, Oc);
                }
            }
        }

        // 2. Own / Tree rows [0 .. W - 1] (single dynamic tile since W <= 16 < BK_TILE = 32).
        if (has_own_rows) {
            const device T* kr_head = kr + int64_t(b) * kr_strides[0] + int64_t(kv_head) * kr_strides[1];
            const device T* vr_head = vr + int64_t(b) * vr_strides[0] + int64_t(kv_head) * vr_strides[1];
            dtensor tKR(const_cast<device T*>(kr_head),
                        ext2{D, W}, str2{int32_t(kr_strides[3]), int32_t(kr_strides[2])});
            dtensor tVR(const_cast<device T*>(vr_head),
                        ext2{D, W}, str2{int32_t(vr_strides[3]), int32_t(vr_strides[2])});
            auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
            {
                auto ks = tKR.slice(0, 0);
                qk_op.run(Qc, ks, Sc);
            }

            float mx_[2] = {m[0], m[1]};
            float f[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int kc_idx = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && kc_idx < W) {
                    bool vis = false;
                    int dist = 0;
                    if constexpr (TREE) {
                        vis = (((amask[h] >> uint(kc_idx)) & 1u) != 0u);
                        if (vis) {
                            dist = dep[h] - int(depths[b * W + kc_idx]);
                            if (!GLOBAL && (dist < 0 || dist >= win)) vis = false;
                        }
                    } else {
                        dist = dep[h] - kc_idx;
                        vis = (dist >= 0) && (GLOBAL || dist < win);
                    }
                    if (vis) {
                        const float bias = eval_rel_bias(h, dist);
                        e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                    }
                }
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                f[r] = metal::fast::exp2(m[r] - mx_[r]);
                m[r] = mx_[r];
            }
            auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                Ph[i] = T(p);
                sum[h] += p;
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                sum[r] += simd_shuffle_xor(sum[r], 1);
                sum[r] += simd_shuffle_xor(sum[r], 8);
                den[r] = metal::fma(den[r], f[r], sum[r]);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < D / 2; ++i) {
                Oc[i] *= f[(i >> 2) & 1];
            }
            auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
            {
                auto vs = tVR.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }
    }
"""

_NAX_EPILOGUE_DIRECT = r"""
    // Direct epilogue (`NSPLITS == 1`): normalize in registers, apply optional inline sigmoid(gate),
    // and store directly as coalesced vec<T, 4> to OUT [B, W, QH * D] (avoids Metal 4.0
    // cooperative_tensor<bfloat>::load/store compiler bug on dynamic W in 9..15).
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    device T* out_bh = out
        + size_t(b) * size_t(W) * size_t(QH * D)
        + size_t(qhead) * size_t(D);
    device T* out_ra = out_bh + size_t(oka ? ra : 0) * size_t(QH * D);
    device T* out_rb = out_bh + size_t(okb ? rb : 0) * size_t(QH * D);

    if constexpr (HAS_GATE) {
        const int64_t g_s1 = gate_strides[1];
        const int64_t g_s2 = gate_strides[2];
        const device T* g_bh = gate
            + int64_t(b) * gate_strides[0]
            + int64_t(qhead * D) * g_s2;
        const device T* g_ra = g_bh + int64_t(oka ? ra : 0) * g_s1;
        const device T* g_rb = g_bh + int64_t(okb ? rb : 0) * g_s1;
        #pragma clang loop unroll(full)
        for (int t = 0; t < D / 16; ++t) {
            const int col0 = t * 16 + int(fn);
            if (oka) {
                vec<T, 4> va;
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                    const float gv = static_cast<float>(g_ra[int64_t(col0 + e) * g_s2]);
                    const float hv = static_cast<float>(static_cast<T>(Oc[t * 8 + e] * inv[0]));
                    va[e] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gv));
                }
                *reinterpret_cast<device vec<T, 4>*>(out_ra + size_t(col0)) = va;
            }
            if (okb) {
                vec<T, 4> vb;
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                    const float gv = static_cast<float>(g_rb[int64_t(col0 + e) * g_s2]);
                    const float hv = static_cast<float>(static_cast<T>(Oc[t * 8 + 4 + e] * inv[1]));
                    vb[e] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gv));
                }
                *reinterpret_cast<device vec<T, 4>*>(out_rb + size_t(col0)) = vb;
            }
        }
    } else {
        (void)gate;
        (void)gate_strides;
        #pragma clang loop unroll(full)
        for (int t = 0; t < D / 16; ++t) {
            const int col0 = t * 16 + int(fn);
            if (oka) {
                const vec<T, 4> va(
                    static_cast<T>(Oc[t * 8 + 0] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 1] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 2] * inv[0]),
                    static_cast<T>(Oc[t * 8 + 3] * inv[0])
                );
                *reinterpret_cast<device vec<T, 4>*>(out_ra + size_t(col0)) = va;
            }
            if (okb) {
                const vec<T, 4> vb(
                    static_cast<T>(Oc[t * 8 + 4] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 5] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 6] * inv[1]),
                    static_cast<T>(Oc[t * 8 + 7] * inv[1])
                );
                *reinterpret_cast<device vec<T, 4>*>(out_rb + size_t(col0)) = vb;
            }
        }
    }
"""

_NAX_EPILOGUE_SPLIT = r"""
    // Split-K epilogue (`NSPLITS > 1`): hardware-vectorized cooperative Oc.store to PART
    // [B, NSPLITS, W, QH, D] + race-free float2(m, den) writes from fn==0 lanes to ML.
    using ftensor = metal::tensor<device float, ext2, metal::tensor_inline>;
    device float* p_base = part
        + ((size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W) * size_t(QH) + size_t(qhead)) * size_t(D);
    ftensor tPart(p_base, ext2{D, W}, str2{1, QH * D});
    if constexpr (W == 16) {
        auto ps = tPart.template slice<D, 16>(0, 0);
        Oc.store(ps);
    } else {
        auto ps = tPart.slice(0, 0);
        Oc.store(ps);
    }
    if (fn == 0) {
        const size_t split_base = (size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W);
        if (oka) {
            const size_t idx0 = (split_base + size_t(ra)) * size_t(QH) + size_t(qhead);
            *reinterpret_cast<device float2*>(ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const size_t idx1 = (split_base + size_t(rb)) * size_t(QH) + size_t(qhead);
            *reinterpret_cast<device float2*>(ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }
"""

_NAX_MERGE_HEADER = r"""
inline float mtplx_nax_merge_precise_sigmoid(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
"""

_NAX_MERGE_SOURCE = r"""
    // Cooperative 1-launch merge over all NSPLITS partials (log2-domain LSE + inline sigmoid(gate)).
    // Grid: (D * QH, W, B); Threadgroup: (D, 1, 1) (D = 128 -> 4 simdgroups).
    constexpr int MAX_TG_SPLITS = 128;
    constexpr int NSG = (D + 31) / 32;
    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= D) return;

    if (!HAS_GATE) {
        (void)gate;
        (void)gate_strides;
    }

    const size_t stride_s = size_t(W) * size_t(QH);
    const size_t base_bh = (size_t(b) * size_t(NSPLITS)) * stride_s
                         + size_t(r) * size_t(QH) + size_t(h);

    threadgroup float tg_w[MAX_TG_SPLITS];
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];

    float denom = 0.0f;
    float acc = 0.0f;

    if (NSPLITS <= MAX_TG_SPLITS && (D % 32) == 0) {
        const int sg = d >> 5;
        const int lane = d & 31;
        float local_m = -INFINITY;
        for (int s = d; s < NSPLITS; s += D) {
            local_m = metal::max(local_m, ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        local_m = simd_max(local_m);
        if (lane == 0) tg_m[sg] = local_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float big = -INFINITY;
        for (int g = 0; g < NSG; ++g) {
            big = metal::max(big, tg_m[g]);
        }

        float local_l = 0.0f;
        for (int s = d; s < NSPLITS; s += D) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            tg_w[s] = w;
            local_l = metal::fma(ms.y, w, local_l);
        }
        local_l = simd_sum(local_l);
        if (lane == 0) tg_l[sg] = local_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < NSG; ++g) {
            denom += tg_l[g];
        }
        for (int s = 0; s < NSPLITS; ++s) {
            const float w = tg_w[s];
            if (w != 0.0f) {
                acc = metal::fma(part[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    } else {
        float big = -INFINITY;
        for (int s = 0; s < NSPLITS; ++s) {
            big = metal::max(big, ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        for (int s = 0; s < NSPLITS; ++s) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            if (w != 0.0f) {
                denom = metal::fma(ms.y, w, denom);
                acc = metal::fma(part[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    }

    const float raw_o = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t at = (size_t(b) * size_t(W) + size_t(r)) * size_t(QH * D) + size_t(h) * size_t(D) + size_t(d);
    if (HAS_GATE) {
        const float hv = static_cast<float>(static_cast<T>(raw_o));
        const float gx = static_cast<float>(
            gate[int64_t(b) * gate_strides[0] + int64_t(r) * gate_strides[1] + int64_t(h * D + d) * gate_strides[2]]
        );
        out[at] = static_cast<T>(hv * mtplx_nax_merge_precise_sigmoid(gx));
    } else {
        out[at] = static_cast<T>(raw_o);
    }
"""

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
_NAX_21ROW_CORE = r"""
    constexpr int BK_TILE = 32;
    constexpr int M_TOTAL = G * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 15) / 16;
    constexpr int Z_GROUPS = (Q_BLOCKS + NSG - 1) / NSG;

    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int b = bz / Z_GROUPS;
    const int zg = bz - b * Z_GROUPS;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    const int qb = zg * NSG + sg;
    const int m_base = qb * 16;

    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const int ma = m_base + ra;
    const int mb = m_base + rb;
    const bool oka = (ma < M_TOTAL);
    const bool okb = (mb < M_TOTAL);

    const int qhead_a = kv_head * G + (oka ? (ma / W) : 0);
    const int qhead_b = kv_head * G + (okb ? (mb / W) : 0);
    const int row_a = oka ? (ma % W) : 0;
    const int row_b = okb ? (mb % W) : 0;

    int ctx_len = 0;
    int valid_count = 0;
    int newest = 0;
    int win = 0;
    if constexpr (PACKED_PARAMS) {
        (void)pos_in;
        (void)cnt_in;
        (void)nw_in;
        (void)WINDOW_SIZE;
        const int pbase = b * PARAM_STRIDE;
        ctx_len = int(params[pbase + 0]);
        valid_count = int(params[pbase + 1]);
        newest = int(params[pbase + 2]);
        win = int(params[pbase + 3]);
    } else {
        (void)params;
        (void)PARAM_STRIDE;
        ctx_len = int(pos_in[0]);
        valid_count = int(cnt_in[0]);
        newest = int(nw_in[0]);
        win = WINDOW_SIZE;
    }

    const int cap = int(kc_shape[2]);
    valid_count = metal::min(valid_count, cap);
    if (valid_count < 0) valid_count = 0;

    const float base_scale_log2 = as_type<float>(uint(SCALE_LOG2));
    const float log2e = as_type<float>(uint(LOG2E_BITS));
    if constexpr (!(APPLY_TAU && GLOBAL)) {
        (void)ctx_len;
        (void)LOG_FLOOR;
        (void)LOG_ALPHA;
    }
    if constexpr (!TREE) {
        (void)anc_masks;
    }
    if constexpr (!(TREE || HAS_CHILD_POS)) {
        (void)depths;
    }

    int dep[2] = {0, 0};
    uint amask[2] = {0u, 0u};
    if constexpr (TREE) {
        if (oka) { dep[0] = int(depths[b * W + row_a]); amask[0] = anc_masks[b * W + row_a]; }
        if (okb) { dep[1] = int(depths[b * W + row_b]); amask[1] = anc_masks[b * W + row_b]; }
    } else if constexpr (HAS_CHILD_POS) {
        dep[0] = oka ? int(depths[b * W + row_a]) : 0;
        dep[1] = okb ? int(depths[b * W + row_b]) : 0;
    } else {
        dep[0] = oka ? row_a : 0;
        dep[1] = okb ? row_b : 0;
    }

    float qk_scale[2] = {base_scale_log2, base_scale_log2};
    float b_scale[2] = {log2e, log2e};
    if constexpr (APPLY_TAU && GLOBAL) {
        const float log_floor = as_type<float>(uint(LOG_FLOOR));
        const float log_alpha = as_type<float>(uint(LOG_ALPHA));
        if (oka) {
            const float tau0 = mtplx_nax_depth_tau(ctx_len + dep[0] + 1, log_floor, log_alpha);
            qk_scale[0] = base_scale_log2 * tau0;
            b_scale[0] = log2e * tau0;
        }
        if (okb) {
            const float tau1 = mtplx_nax_depth_tau(ctx_len + dep[1] + 1, log_floor, log_alpha);
            qk_scale[1] = base_scale_log2 * tau1;
            b_scale[1] = log2e * tau1;
        }
    }

    float m[2] = {-1e30f, -1e30f};
    float den[2] = {0.0f, 0.0f};
    if (split == 0) {
        if (oka) {
            m[0] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(row_a) * sink_strides[1] + int64_t(qhead_a) * sink_strides[2]]
            ) * log2e;
            den[0] = 1.0f;
        }
        if (okb) {
            m[1] = static_cast<float>(
                sink[int64_t(b) * sink_strides[0] + int64_t(row_b) * sink_strides[1] + int64_t(qhead_b) * sink_strides[2]]
            ) * log2e;
            den[1] = 1.0f;
        }
    }

    // Stage packed 16 x D queries once per simdgroup (NSG <= 4 -> <= 16 KiB total TG memory!).
    threadgroup T q_tg[NSG][16 * D];
    for (int idx = int(lane); idx < 16 * D; idx += 32) {
        const int r_loc = idx / D;
        const int d_loc = idx - r_loc * D;
        const int m_idx = m_base + r_loc;
        T qv = T(0);
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * G + (m_idx / W);
            const int qr = m_idx % W;
            qv = q[int64_t(b) * q_strides[0]
                 + int64_t(qr) * q_strides[1]
                 + int64_t(qh) * q_strides[2]
                 + int64_t(d_loc) * q_strides[3]];
        }
        q_tg[sg][idx] = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;
    using ttensor = metal::tensor<threadgroup T, ext2, metal::tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK_TILE, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    ttensor tQ_tg(q_tg[sg], ext2{D, 16}, str2{1, D});
    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    Qc.load(tQ_tg.template slice<D, 16>(0, 0));

    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(dtensor(const_cast<device T*>(kc), ext2{D, BK_TILE}, str2{1, D})
                              .template slice<D, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, kslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    const int ring_start = (!GLOBAL && cap > 0 && valid_count > 0)
        ? (((newest + 1 - valid_count) % cap + cap) % cap)
        : 0;
    const int seg1_len = (valid_count > 0)
        ? (GLOBAL ? valid_count : metal::min(valid_count, cap - ring_start))
        : 0;
    const int seg2_len = valid_count - seg1_len;

    const int raw_chunk = (valid_count + NSPLITS - 1) / NSPLITS;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int kbeg = split * chunk_c;
    const int kend = metal::min(kbeg + chunk_c, valid_count);

    const device T* k_head = kc + int64_t(b) * kc_strides[0] + int64_t(kv_head) * kc_strides[1];
    const device T* v_head = vc + int64_t(b) * vc_strides[0] + int64_t(kv_head) * vc_strides[1];
    const int32_t k_s2 = int32_t(kc_strides[2]);
    const int32_t k_s3 = int32_t(kc_strides[3]);
    const int32_t v_s2 = int32_t(vc_strides[2]);
    const int32_t v_s3 = int32_t(vc_strides[3]);

    // 1A. Bias-free far-plain loop on global layers.
    int seg0_off = 0;
    if constexpr (GLOBAL) {
        const int s_beg = kbeg;
        const int s_end = metal::min(kend, seg1_len);
        const int seg_len = s_end - s_beg;
        if (seg_len > 0) {
            const int plain_keys = metal::min(seg_len, metal::max(0, (valid_count - EXTENT + 1) - s_beg));
            const int plain_end = (plain_keys / BK_TILE) * BK_TILE;
            if (plain_end > 0) {
                dtensor tK(const_cast<device T*>(k_head + int64_t(s_beg) * int64_t(k_s2)),
                           ext2{D, seg_len}, str2{k_s3, k_s2});
                dtensor tV(const_cast<device T*>(v_head + int64_t(s_beg) * int64_t(v_s2)),
                           ext2{D, seg_len}, str2{v_s3, v_s2});
                for (; seg0_off < plain_end; seg0_off += BK_TILE) {
                    auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                    {
                        auto ks = tK.template slice<D, BK_TILE>(0, seg0_off);
                        qk_op.run(Qc, ks, Sc);
                    }
                    float mx_[2] = {m[0], m[1]};
                    float f[2];
                    float sum[2] = {0.0f, 0.0f};
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const bool okr = (h != 0) ? okb : oka;
                        const float e = okr ? (Sc[i] * qk_scale[h]) : -INFINITY;
                        Sc[i] = e;
                        mx_[h] = metal::max(mx_[h], e);
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                        f[r] = metal::fast::exp2(m[r] - mx_[r]);
                        m[r] = mx_[r];
                    }
                    auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < BK_TILE / 2; ++i) {
                        const int h = (i >> 2) & 1;
                        const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                        Ph[i] = T(p);
                        sum[h] += p;
                    }
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        sum[r] += simd_shuffle_xor(sum[r], 1);
                        sum[r] += simd_shuffle_xor(sum[r], 8);
                        den[r] = metal::fma(den[r], f[r], sum[r]);
                    }
                    if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < D / 2; ++i) {
                            Oc[i] *= f[(i >> 2) & 1];
                        }
                    }
                    auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                    {
                        auto vs = tV.template slice<D, BK_TILE>(0, seg0_off);
                        pv_op.run(Pc, vs, Oc);
                    }
                }
            }
        }
    }

    const bool has_near_seg0 = (metal::min(kend, seg1_len) - kbeg) > seg0_off;
    const bool has_near_seg1 = (!GLOBAL) && (seg2_len > 0) && (metal::min(kend, valid_count) > metal::max(kbeg, seg1_len));
    const bool has_own_rows = (split == NSPLITS - 1);

    if (has_near_seg0 || has_near_seg1 || has_own_rows) {
        const int64_t rop_s0 = rel_or_prof_strides[0];
        const int64_t rop_s1 = rel_or_prof_strides[1];
        const int64_t rop_s2 = rel_or_prof_strides[2];
        const int64_t rop_s3 = rel_or_prof_strides[3];
        const device T* rop_a = rel_or_prof
            + int64_t(b) * rop_s0 + int64_t(row_a) * rop_s1 + int64_t(qhead_a) * rop_s2;
        const device T* rop_b = rel_or_prof
            + int64_t(b) * rop_s0 + int64_t(row_b) * rop_s1 + int64_t(qhead_b) * rop_s2;

        float rel_a[USE_REL_ONFLY ? RD : 1];
        float rel_b[USE_REL_ONFLY ? RD : 1];
        if constexpr (USE_REL_ONFLY) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                rel_a[rd] = oka ? static_cast<float>(rop_a[int64_t(rd) * rop_s3]) : 0.0f;
                rel_b[rd] = okb ? static_cast<float>(rop_b[int64_t(rd) * rop_s3]) : 0.0f;
            }
        } else {
            (void)rel_a;
            (void)rel_b;
            (void)rel_basis;
            (void)rel_basis_strides;
            (void)REL_BASIS_T;
        }

        auto eval_rel_bias = [&](int h, int dist) -> float {
            if (dist < 0 || dist >= EXTENT) return 0.0f;
            if constexpr (USE_REL_ONFLY) {
                const int64_t rb_s_rd = REL_BASIS_T ? rel_basis_strides[1] : rel_basis_strides[0];
                const int64_t rb_s_dist = REL_BASIS_T ? rel_basis_strides[0] : rel_basis_strides[1];
                const device TB* rbc = rel_basis + int64_t(dist) * rb_s_dist;
                float b_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const float rv = (h != 0) ? rel_b[rd] : rel_a[rd];
                    b_acc = metal::fma(rv, static_cast<float>(rbc[int64_t(rd) * rb_s_rd]), b_acc);
                }
                return b_acc;
            } else {
                const device T* pr = (h != 0) ? rop_b : rop_a;
                return static_cast<float>(pr[int64_t(dist) * rop_s3]);
            }
        };

        constexpr int N_SEGS = GLOBAL ? 1 : 2;
        for (int seg_id = 0; seg_id < N_SEGS; ++seg_id) {
            if (seg_id == 1 && seg2_len <= 0) break;
            const int s_beg = (seg_id == 0) ? kbeg : metal::max(kbeg, seg1_len);
            const int s_end = (seg_id == 0) ? metal::min(kend, seg1_len) : metal::min(kend, valid_count);
            const int seg_len = s_end - s_beg;
            int off = (seg_id == 0) ? seg0_off : 0;
            if (off >= seg_len) continue;

            const int phys_start = (seg_id == 0) ? (ring_start + s_beg) : (s_beg - seg1_len);
            dtensor tK(const_cast<device T*>(k_head + int64_t(phys_start) * int64_t(k_s2)),
                       ext2{D, seg_len}, str2{k_s3, k_s2});
            dtensor tV(const_cast<device T*>(v_head + int64_t(phys_start) * int64_t(v_s2)),
                       ext2{D, seg_len}, str2{v_s3, v_s2});

            for (; off < seg_len; off += BK_TILE) {
                const bool full = (off + BK_TILE <= seg_len);
                const int tile_len = full ? BK_TILE : (seg_len - off);
                const int log_k0 = s_beg + off;
                auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
                if (full) {
                    auto ks = tK.template slice<D, BK_TILE>(0, off);
                    qk_op.run(Qc, ks, Sc);
                } else {
                    auto ks = tK.slice(0, off);
                    qk_op.run(Qc, ks, Sc);
                }

                float mx_[2] = {m[0], m[1]};
                float f[2];
                float sum[2] = {0.0f, 0.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const bool okr = (h != 0) ? okb : oka;
                    const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                    float e = -INFINITY;
                    if (okr && (full || k_local < tile_len)) {
                        const int dist = (valid_count - (log_k0 + k_local)) + dep[h];
                        if (GLOBAL || (dist >= 0 && dist < win)) {
                            const float bias = eval_rel_bias(h, dist);
                            e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                        }
                    }
                    Sc[i] = e;
                    mx_[h] = metal::max(mx_[h], e);
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                    mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                    f[r] = metal::fast::exp2(m[r] - mx_[r]);
                    m[r] = mx_[r];
                }
                auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < BK_TILE / 2; ++i) {
                    const int h = (i >> 2) & 1;
                    const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                    Ph[i] = T(p);
                    sum[h] += p;
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 2; ++r) {
                    sum[r] += simd_shuffle_xor(sum[r], 1);
                    sum[r] += simd_shuffle_xor(sum[r], 8);
                    den[r] = metal::fma(den[r], f[r], sum[r]);
                }
                if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < D / 2; ++i) {
                        Oc[i] *= f[(i >> 2) & 1];
                    }
                }
                auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
                if (full) {
                    auto vs = tV.template slice<D, BK_TILE>(0, off);
                    pv_op.run(Pc, vs, Oc);
                } else {
                    auto vs = tV.slice(0, off);
                    pv_op.run(Pc, vs, Oc);
                }
            }
        }

        // 2. Own / Tree rows [0 .. W - 1] (W <= 32 == BK_TILE fits in one NAX tile!).
        if (has_own_rows) {
            const device T* kr_head = kr + int64_t(b) * kr_strides[0] + int64_t(kv_head) * kr_strides[1];
            const device T* vr_head = vr + int64_t(b) * vr_strides[0] + int64_t(kv_head) * vr_strides[1];
            dtensor tKR(const_cast<device T*>(kr_head),
                        ext2{D, W}, str2{int32_t(kr_strides[3]), int32_t(kr_strides[2])});
            dtensor tVR(const_cast<device T*>(vr_head),
                        ext2{D, W}, str2{int32_t(vr_strides[3]), int32_t(vr_strides[2])});
            auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
            if constexpr (W == BK_TILE) {
                auto ks = tKR.template slice<D, BK_TILE>(0, 0);
                qk_op.run(Qc, ks, Sc);
            } else {
                auto ks = tKR.slice(0, 0);
                qk_op.run(Qc, ks, Sc);
            }

            float mx_[2] = {m[0], m[1]};
            float f[2];
            float sum[2] = {0.0f, 0.0f};
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int kc_idx = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && kc_idx < W) {
                    bool vis = false;
                    int dist = 0;
                    if constexpr (TREE) {
                        vis = (((amask[h] >> uint(kc_idx)) & 1u) != 0u);
                        if (vis) {
                            dist = dep[h] - int(depths[b * W + kc_idx]);
                            if (!GLOBAL && (dist < 0 || dist >= win)) vis = false;
                        }
                    } else if constexpr (HAS_CHILD_POS) {
                        dist = dep[h] - int(depths[b * W + kc_idx]);
                        vis = (kc_idx <= ((h != 0) ? row_b : row_a)) && (dist >= 0) && (GLOBAL || dist < win);
                    } else {
                        dist = dep[h] - kc_idx;
                        vis = (dist >= 0) && (GLOBAL || dist < win);
                    }
                    if (vis) {
                        const float bias = eval_rel_bias(h, dist);
                        e = metal::fma(Sc[i], qk_scale[h], bias * b_scale[h]);
                    }
                }
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
                mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
                f[r] = metal::fast::exp2(m[r] - mx_[r]);
                m[r] = mx_[r];
            }
            auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const float p = metal::fast::exp2(Sc[i] - mx_[h]);
                Ph[i] = T(p);
                sum[h] += p;
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                sum[r] += simd_shuffle_xor(sum[r], 1);
                sum[r] += simd_shuffle_xor(sum[r], 8);
                den[r] = metal::fma(den[r], f[r], sum[r]);
            }
            if (!simd_all((f[0] == 1.0f) && (f[1] == 1.0f))) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < D / 2; ++i) {
                    Oc[i] *= f[(i >> 2) & 1];
                }
            }
            auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
            if constexpr (W == BK_TILE) {
                auto vs = tVR.template slice<D, BK_TILE>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tVR.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }
    }
"""

_NAX_21ROW_EPILOGUE_DIRECT = r"""
    // Direct epilogue: strictly guarded by oka/okb so padded slot (e.g. slot 63 in 63->64)
    // never touches OUT (zero padded-row WAW!).
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    if constexpr (!HAS_GATE) {
        (void)gate;
        (void)gate_strides;
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int qr = (h != 0) ? row_b : row_a;
            const int qh = (h != 0) ? qhead_b : qhead_a;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = (size_t(b) * size_t(W) + size_t(qr)) * size_t(QH * D)
                            + size_t(qh) * size_t(D) + size_t(col);
            const float val = Oc[i] * inv[h];
            if constexpr (HAS_GATE) {
                const float hv = static_cast<float>(static_cast<T>(val));
                const float gx = static_cast<float>(
                    gate[int64_t(b) * gate_strides[0]
                       + int64_t(qr) * gate_strides[1]
                       + int64_t(qh * D + col) * gate_strides[2]]
                );
                out[at] = static_cast<T>(hv * mtplx_nax_precise_sigmoid(gx));
            } else {
                out[at] = static_cast<T>(val);
            }
        }
    }
"""

_NAX_21ROW_EPILOGUE_SPLIT = r"""
    // Split-K epilogue: strictly guarded by oka/okb (zero padded-row WAW!).
    const size_t split_base = (size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W);
    #pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int qr = (h != 0) ? row_b : row_a;
            const int qh = (h != 0) ? qhead_b : qhead_a;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = ((split_base + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(D)
                            + size_t(col);
            part[at] = Oc[i];
        }
    }
    if (fn == 0) {
        if (oka) {
            const size_t idx0 = (split_base + size_t(row_a)) * size_t(QH) + size_t(qhead_a);
            *reinterpret_cast<device float2*>(ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const size_t idx1 = (split_base + size_t(row_b)) * size_t(QH) + size_t(qhead_b);
            *reinterpret_cast<device float2*>(ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }
"""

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

_BFLOAT_MMA_NAX_SOURCE = r"""
    // Metal 4.0 NAX/MPP native bfloat x bfloat -> float matmul (reduced_precision=false: FP32 accum).
    // C[M, N] = A[M, K] @ B[N, K]^T, tiled 16 x 32 per simdgroup.
    const int n_tile = int(threadgroup_position_in_grid.x);
    const int m_tile = int(threadgroup_position_in_grid.y);
    const int m0 = m_tile * 16;
    const int n0 = n_tile * 32;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using btensor = metal::tensor<device bfloat16_t, ext2, metal::tensor_inline>;
    using ftensor = metal::tensor<device float, ext2, metal::tensor_inline>;

    constexpr auto mm_desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, metal::execution_simdgroup> mm_op;

    const int m_rem = metal::min(16, M_len - m0);
    const int n_rem = metal::min(32, N_len - n0);
    btensor tA(const_cast<device bfloat16_t*>(a + size_t(m0) * size_t(K_len)),
               ext2{K_len, m_rem}, str2{1, K_len});
    btensor tB(const_cast<device bfloat16_t*>(b + size_t(n0) * size_t(K_len)),
               ext2{K_len, n_rem}, str2{1, K_len});

    using aslice_t = decltype(tA.template slice<32, 16>(0, 0));
    using bslice_t = decltype(tB.template slice<32, 32>(0, 0));
    auto Cc = mm_op.template get_destination_cooperative_tensor<aslice_t, bslice_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Cc.get_capacity(); ++i) {
        Cc[i] = 0.0f;
    }

    for (int k0 = 0; k0 < K_len; k0 += 32) {
        if (m_rem == 16 && n_rem == 32 && k0 + 32 <= K_len) {
            auto as = tA.template slice<32, 16>(k0, 0);
            auto bs = tB.template slice<32, 32>(k0, 0);
            mm_op.run(as, bs, Cc);
        } else {
            auto as = tA.slice(k0, 0);
            auto bs = tB.slice(k0, 0);
            mm_op.run(as, bs, Cc);
        }
    }

    ftensor tO(out + size_t(m0) * size_t(N_len) + size_t(n0),
               ext2{n_rem, m_rem}, str2{1, N_len});
    if (m_rem == 16 && n_rem == 32) {
        auto os = tO.template slice<32, 16>(0, 0);
        Cc.store(os);
    } else {
        auto os = tO.slice(0, 0);
        Cc.store(os);
    }
"""

_BFLOAT_MMA_SG_HEADER = r"""
#include <metal_simdgroup_matrix>
"""

_BFLOAT_MMA_SG_SOURCE = r"""
    // Metal 3.1+ Apple9+ (M3/M4/M5) native simdgroup_bfloat8x8 -> simdgroup_float8x8 (FP32 accum).
    // C[M, N] = A[M, K] @ B[N, K]^T, tiled 8 x 8 per simdgroup.
    const int n0 = int(threadgroup_position_in_grid.x) * 8;
    const int m0 = int(threadgroup_position_in_grid.y) * 8;
    const uint lane = thread_index_in_simdgroup;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    threadgroup bfloat16_t a_tg[64];
    threadgroup bfloat16_t b_tg[64];
    threadgroup float c_tg[64];

    simdgroup_float8x8 acc(0.0f);
    for (int k0 = 0; k0 < K_len; k0 += 8) {
        for (int idx = int(lane); idx < 64; idx += 32) {
            const int r = idx >> 3;
            const int c = idx & 7;
            a_tg[idx] = (m0 + r < M_len && k0 + c < K_len)
                ? a[size_t(m0 + r) * size_t(K_len) + size_t(k0 + c)]
                : bfloat16_t(0.0f);
            // Store B[n0 + c, k0 + r] directly transposed as [K=8, N=8] in b_tg.
            b_tg[idx] = (n0 + c < N_len && k0 + r < K_len)
                ? b[size_t(n0 + c) * size_t(K_len) + size_t(k0 + r)]
                : bfloat16_t(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_bfloat8x8 ma, mb;
        simdgroup_load(ma, a_tg, 8);
        simdgroup_load(mb, b_tg, 8);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, c_tg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 64; idx += 32) {
        const int r = idx >> 3;
        const int c = idx & 7;
        if (m0 + r < M_len && n0 + c < N_len) {
            out[size_t(m0 + r) * size_t(N_len) + size_t(n0 + c)] = c_tg[idx];
        }
    }
"""

_BFLOAT_MMA_FP32_FALLBACK_SOURCE = r"""
    // M1/M2 portable fallback: exact BF16->FP32 bit-shift unpack into simdgroup_float8x8 (FP32 accum).
    const int n0 = int(threadgroup_position_in_grid.x) * 8;
    const int m0 = int(threadgroup_position_in_grid.y) * 8;
    const uint lane = thread_index_in_simdgroup;
    const int M_len = int(a_shape[0]);
    const int K_len = int(a_shape[1]);
    const int N_len = int(b_shape[0]);
    if (m0 >= M_len || n0 >= N_len) return;

    const device uint16_t* a_u16 = reinterpret_cast<const device uint16_t*>(a);
    const device uint16_t* b_u16 = reinterpret_cast<const device uint16_t*>(b);

    threadgroup float a_tg[64];
    threadgroup float b_tg[64];
    threadgroup float c_tg[64];

    simdgroup_float8x8 acc(0.0f);
    for (int k0 = 0; k0 < K_len; k0 += 8) {
        for (int idx = int(lane); idx < 64; idx += 32) {
            const int r = idx >> 3;
            const int c = idx & 7;
            a_tg[idx] = (m0 + r < M_len && k0 + c < K_len)
                ? as_type<float>(uint32_t(a_u16[size_t(m0 + r) * size_t(K_len) + size_t(k0 + c)]) << 16)
                : 0.0f;
            b_tg[idx] = (n0 + c < N_len && k0 + r < K_len)
                ? as_type<float>(uint32_t(b_u16[size_t(n0 + c) * size_t(K_len) + size_t(k0 + r)]) << 16)
                : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, a_tg, 8);
        simdgroup_load(mb, b_tg, 8);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, c_tg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 64; idx += 32) {
        const int r = idx >> 3;
        const int c = idx & 7;
        if (m0 + r < M_len && n0 + c < N_len) {
            out[size_t(m0 + r) * size_t(N_len) + size_t(n0 + c)] = c_tg[idx];
        }
    }
"""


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
