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

from mtplx.nax_detect import nax_available
from .. import launch_limits

ENV_SWITCH = "MTPLX_INKLING_ATTEND_NAX"
_OFF_VALUES = ("0", "off", "false", "no")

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


def window_n_splits(valid_count: int) -> int:
    """Fixed-band NAX split-K schedule for sliding-window attention (1 for <=256, 8 for >256)."""
    return 1 if int(valid_count) <= 256 else 8


def global_n_splits(ctx_len: int) -> int:
    """Fixed-band NAX split-K schedule for global attention (1, 8, 16, 32, 64)."""
    n = int(ctx_len)
    if n < 256:
        return 1
    if n <= 2048:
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
# Uses Apple MPP cooperative_tensor accessors (`get_multidimensional_index`, `is_valid_element`,
# `reduce_rows`, `store`, `is_compatible_as_left_input`, `get_left_input_cooperative_tensor`)
# so the kernel is 100% hardware-layout-independent across all Apple NAX GPU generations.
_NAX_ATTEND_CORE = r"""
    constexpr int BK_TILE = 32;
    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int qhead = kv_head * G + sg;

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

    // Threadgroup staging per simdgroup (total ~7.5 KB/sg -> 22.5 KB at G=3 <= 32 KB):
    //   q_tg_raw:  Q[16, D] (zero-padded rows W..15 -> static <D, 16> left operand)
    //   p_tg:      FP32 P[16, 32] fallback staging only if !is_compatible_as_left_input
    //   tg_rel:    FP32 rel_h[16, RD] (saves 32 regs/lane when USE_REL_ONFLY=true)
    //   tg_*[16]:  per-row metadata + online-softmax state (race-free, 1 thread per row)
    threadgroup uint2 q_tg_raw[G][16 * (D / 4)];
    threadgroup T* q_sg = reinterpret_cast<threadgroup T*>(q_tg_raw[sg]);
    threadgroup float p_tg[G][16 * BK_TILE];
    threadgroup float tg_rel[USE_REL_ONFLY ? G : 1][USE_REL_ONFLY ? 16 : 1][USE_REL_ONFLY ? RD : 1];
    threadgroup int tg_depth[G][16];
    threadgroup uint tg_mask[G][16];
    threadgroup float tg_qk_scale[G][16];
    threadgroup float tg_bias_scale[G][16];
    threadgroup float tg_m[G][16];
    threadgroup float tg_den[G][16];
    threadgroup float tg_alpha[G][16];
    threadgroup float tg_tmp[G][16];

    // Stage Q[16, D] cooperatively across all 32 lanes of this simdgroup.
    {
        const device T* q_h = q + int64_t(b) * q_strides[0] + int64_t(qhead) * q_strides[2];
        const int64_t q_s1 = q_strides[1];
        const int64_t q_s3 = q_strides[3];
        const bool q_vec = (q_s3 == 1) && ((q_strides[0] & 3) == 0)
                        && ((q_s1 & 3) == 0) && ((q_strides[2] & 3) == 0);
        for (int idx = int(lane); idx < 16 * (D / 4); idx += 32) {
            const int r = idx / (D / 4);
            const int d0 = (idx % (D / 4)) * 4;
            vec<T, 4> qv = vec<T, 4>(T(0));
            if (r < W) {
                const device T* qr = q_h + int64_t(r) * q_s1;
                if (q_vec) {
                    qv = *reinterpret_cast<const device vec<T, 4>*>(qr + d0);
                } else {
                    qv = vec<T, 4>(
                        qr[int64_t(d0 + 0) * q_s3],
                        qr[int64_t(d0 + 1) * q_s3],
                        qr[int64_t(d0 + 2) * q_s3],
                        qr[int64_t(d0 + 3) * q_s3]
                    );
                }
            }
            *reinterpret_cast<threadgroup vec<T, 4>*>(q_sg + r * D + d0) = qv;
        }
    }

    const int64_t rop_s0 = rel_or_prof_strides[0];
    const int64_t rop_s1 = rel_or_prof_strides[1];
    const int64_t rop_s2 = rel_or_prof_strides[2];
    const int64_t rop_s3 = rel_or_prof_strides[3];
    const device T* rop_bh = rel_or_prof + int64_t(b) * rop_s0 + int64_t(qhead) * rop_s2;

    if constexpr (USE_REL_ONFLY) {
        for (int idx = int(lane); idx < 16 * RD; idx += 32) {
            const int r = idx / RD;
            const int d = idx % RD;
            tg_rel[sg][r][d] = (r < W)
                ? static_cast<float>(rop_bh[int64_t(r) * rop_s1 + int64_t(d) * rop_s3])
                : 0.0f;
        }
    } else {
        (void)tg_rel;
        (void)rel_basis;
        (void)rel_basis_strides;
        (void)REL_BASIS_T;
    }

    // Initialize per-row metadata & online softmax state (1 lane per row 0..15).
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

    if (lane < 16u) {
        const int r = int(lane);
        int rd_val = 0;
        uint rm_val = 0u;
        float qk_sc = base_scale_log2;
        float b_sc = log2e;
        float m0 = -INFINITY;
        float d0 = 0.0f;
        if (r < W) {
            if constexpr (TREE) {
                rd_val = int(depths[b * W + r]);
                rm_val = anc_masks[b * W + r];
            } else {
                rd_val = r;
            }
            if constexpr (APPLY_TAU && GLOBAL) {
                const float log_floor = as_type<float>(uint(LOG_FLOOR));
                const float log_alpha = as_type<float>(uint(LOG_ALPHA));
                const float tau = mtplx_nax_depth_tau(ctx_len + rd_val + 1, log_floor, log_alpha);
                qk_sc = base_scale_log2 * tau;
                b_sc = log2e * tau;
            }
            if (split == 0) {
                const float sink_l = static_cast<float>(
                    sink[int64_t(b) * sink_strides[0] + int64_t(r) * sink_strides[1] + int64_t(qhead) * sink_strides[2]]
                );
                m0 = sink_l * log2e;
                d0 = 1.0f;
            }
        }
        tg_depth[sg][r] = rd_val;
        tg_mask[sg][r] = rm_val;
        tg_qk_scale[sg][r] = qk_sc;
        tg_bias_scale[sg][r] = b_sc;
        tg_m[sg][r] = m0;
        tg_den[sg][r] = d0;
        tg_alpha[sg][r] = 1.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Relative-bias evaluator (on-the-fly dot against rel_basis, or precomputed profiles).
    auto eval_rel_bias = [&](int row, int dist) -> float {
        if (dist < 0 || dist >= EXTENT) return 0.0f;
        if constexpr (USE_REL_ONFLY) {
            const int64_t rb_s_rd = REL_BASIS_T ? rel_basis_strides[1] : rel_basis_strides[0];
            const int64_t rb_s_dist = REL_BASIS_T ? rel_basis_strides[0] : rel_basis_strides[1];
            const device TB* rbc = rel_basis + int64_t(dist) * rb_s_dist;
            float b_acc = 0.0f;
            if constexpr (REL_BASIS_T) {
                if (rb_s_rd == 1 && ((rb_s_dist & 3) == 0)) {
                    #pragma unroll
                    for (int rd4 = 0; rd4 < RD / 4; ++rd4) {
                        const vec<TB, 4> bv4 = *reinterpret_cast<const device vec<TB, 4>*>(rbc + rd4 * 4);
                        b_acc = metal::fma(tg_rel[sg][row][rd4 * 4 + 0], float(bv4[0]), b_acc);
                        b_acc = metal::fma(tg_rel[sg][row][rd4 * 4 + 1], float(bv4[1]), b_acc);
                        b_acc = metal::fma(tg_rel[sg][row][rd4 * 4 + 2], float(bv4[2]), b_acc);
                        b_acc = metal::fma(tg_rel[sg][row][rd4 * 4 + 3], float(bv4[3]), b_acc);
                    }
                    for (int rd = (RD / 4) * 4; rd < RD; ++rd) {
                        b_acc = metal::fma(tg_rel[sg][row][rd], float(rbc[rd]), b_acc);
                    }
                    return b_acc;
                }
            }
            #pragma unroll
            for (int rd = 0; rd < RD; ++rd) {
                b_acc = metal::fma(tg_rel[sg][row][rd], static_cast<float>(rbc[int64_t(rd) * rb_s_rd]), b_acc);
            }
            return b_acc;
        } else {
            return static_cast<float>(rop_bh[int64_t(row) * rop_s1 + int64_t(dist) * rop_s3]);
        }
    };

    // Metal 4.0 NAX matmul2d descriptors & cooperative tensors.
    using qtensor = metal::tensor<threadgroup T, metal::extents<int32_t, D, 16>, metal::tensor_inline>;
    using ptensor = metal::tensor<threadgroup float, metal::extents<int32_t, BK_TILE, 16>, metal::tensor_inline>;
    using tg1d = metal::tensor<threadgroup float, metal::extents<int32_t, 16>, metal::tensor_inline>;
    using dtensor = metal::tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using k_static_t = metal::tensor<device T, metal::extents<int32_t, D, BK_TILE>, metal::tensor_inline>;

    qtensor tQ(q_sg, metal::extents<int32_t, D, 16>{});
    ptensor tP(p_tg[sg], metal::extents<int32_t, BK_TILE, 16>{});
    tg1d tTgTmp(tg_tmp[sg], metal::extents<int32_t, 16>{});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK_TILE, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    auto Sc = qk_op.template get_destination_cooperative_tensor<qtensor, k_static_t, float>();
    auto rtmp = qk_op.template get_row_reduction_destination_cooperative_tensor<qtensor, k_static_t, float>();
    auto Pc_proto = pv_op.template get_left_input_cooperative_tensor<float, T, float>();
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(Pc_proto)>, k_static_t, float>();

    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        if (Oc.is_valid_element(i)) {
            Oc[i] = 0.0f;
        }
    }

    // Online softmax update (log2 domain) + Oc rescale + FP32 Sc -> PV NAX multiply-accumulate.
    auto apply_softmax_and_pv = [&](auto vs_slice) {
        reduce_rows(Sc, rtmp, reduction_operation::max, -INFINITY);
        rtmp.store(tTgTmp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            const float m_old = tg_m[sg][lane];
            const float m_new = metal::max(m_old, tg_tmp[sg][lane]);
            tg_alpha[sg][lane] = (m_old == -INFINITY)
                ? 0.0f
                : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
            tg_m[sg][lane] = m_new;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
            if (Sc.is_valid_element(i)) {
                const int row = Sc.get_multidimensional_index(i)[1];
                const float sv = Sc[i];
                Sc[i] = (sv == -INFINITY) ? 0.0f : metal::fast::exp2(sv - tg_m[sg][row]);
            }
        }
        reduce_rows(Sc, rtmp, reduction_operation::sum, 0.0f);
        rtmp.store(tTgTmp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            tg_den[sg][lane] = metal::fma(tg_den[sg][lane], tg_alpha[sg][lane], tg_tmp[sg][lane]);
        }

        #pragma unroll
        for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
            if (Oc.is_valid_element(i)) {
                const int row = Oc.get_multidimensional_index(i)[1];
                Oc[i] *= tg_alpha[sg][row];
            }
        }

        if (pv_op.template is_compatible_as_left_input<float, T, float>(Sc)) {
            auto Pc = pv_op.template get_left_input_cooperative_tensor<float, T, float>(Sc);
            pv_op.run(Pc, vs_slice, Oc);
        } else {
            Sc.store(tP);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            pv_op.run(tP, vs_slice, Oc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    };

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

    const device T* k_head = kc + int64_t(b) * kc_strides[0] + int64_t(kv_head) * kc_strides[1];
    const device T* v_head = vc + int64_t(b) * vc_strides[0] + int64_t(kv_head) * vc_strides[1];
    const int32_t k_s2 = int32_t(kc_strides[2]);
    const int32_t v_s2 = int32_t(vc_strides[2]);

    // 1. Committed history: Segment 1 (and Segment 2 for wrapped sliding rings).
    constexpr int N_SEGS = GLOBAL ? 1 : 2;
    for (int seg_id = 0; seg_id < N_SEGS; ++seg_id) {
        if (seg_id == 1 && seg2_len <= 0) break;
        const int s_beg = (seg_id == 0) ? kbeg : metal::max(kbeg, seg1_len);
        const int s_end = (seg_id == 0) ? metal::min(kend, seg1_len) : metal::min(kend, valid_count);
        const int seg_len = s_end - s_beg;
        if (seg_len <= 0) continue;

        const int phys_start = (seg_id == 0) ? (ring_start + s_beg) : (s_beg - seg1_len);
        dtensor tK(const_cast<device T*>(k_head + int64_t(phys_start) * int64_t(k_s2)),
                   metal::dextents<int32_t, 2>{D, seg_len},
                   metal::array<int32_t, 2>{1, k_s2});
        dtensor tV(const_cast<device T*>(v_head + int64_t(phys_start) * int64_t(v_s2)),
                   metal::dextents<int32_t, 2>{D, seg_len},
                   metal::array<int32_t, 2>{1, v_s2});

        int off = 0;
        // Full 32-key tiles (static <D, 32> slice: zero bounds checks!)
        for (; off + BK_TILE <= seg_len; off += BK_TILE) {
            auto ks = tK.template slice<D, BK_TILE>(0, off);
            auto vs = tV.template slice<D, BK_TILE>(0, off);
            const int log_k0 = s_beg + off;
            qk_op.run(tQ, ks, Sc);

            if (GLOBAL && (log_k0 + BK_TILE - 1 <= valid_count - EXTENT)) {
                // PLAIN FAST PATH: every key in this 32-key tile has dist >= EXTENT!
                #pragma unroll
                for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                    if (Sc.is_valid_element(i)) {
                        const int row = Sc.get_multidimensional_index(i)[1];
                        Sc[i] = (row < W) ? (Sc[i] * tg_qk_scale[sg][row]) : -INFINITY;
                    }
                }
            } else {
                // NEAR / SLIDING FULL 32-KEY TILE
                #pragma unroll
                for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                    if (Sc.is_valid_element(i)) {
                        const auto idx = Sc.get_multidimensional_index(i);
                        const int k_local = idx[0];
                        const int row = idx[1];
                        float s = -INFINITY;
                        if (row < W) {
                            const int dist = (valid_count - (log_k0 + k_local)) + tg_depth[sg][row];
                            if (GLOBAL || (dist >= 0 && dist < win)) {
                                const float bias = eval_rel_bias(row, dist);
                                s = metal::fma(Sc[i], tg_qk_scale[sg][row], bias * tg_bias_scale[sg][row]);
                            }
                        }
                        Sc[i] = s;
                    }
                }
            }
            apply_softmax_and_pv(vs);
        }

        // Tail tile (< 32 keys, dynamic slice: hardware bounds-checked!)
        if (off < seg_len) {
            auto ks = tK.slice(0, off);
            auto vs = tV.slice(0, off);
            const int log_k0 = s_beg + off;
            const int tile_len = seg_len - off;
            qk_op.run(tQ, ks, Sc);

            #pragma unroll
            for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                if (Sc.is_valid_element(i)) {
                    const auto idx = Sc.get_multidimensional_index(i);
                    const int k_local = idx[0];
                    const int row = idx[1];
                    float s = -INFINITY;
                    if (row < W && k_local < tile_len) {
                        const int dist = (valid_count - (log_k0 + k_local)) + tg_depth[sg][row];
                        if (GLOBAL || (dist >= 0 && dist < win)) {
                            const float bias = eval_rel_bias(row, dist);
                            s = metal::fma(Sc[i], tg_qk_scale[sg][row], bias * tg_bias_scale[sg][row]);
                        }
                    }
                    Sc[i] = s;
                }
            }
            apply_softmax_and_pv(vs);
        }
    }

    // 2. Own / Tree rows [0 .. W - 1] (single dynamic tile since W <= 16 < BK_TILE = 32):
    //    Executed on the last split (`split == NSPLITS - 1`, which is `0` when `DIRECT == true`).
    if (split == NSPLITS - 1) {
        const device T* kr_head = kr + int64_t(b) * kr_strides[0] + int64_t(kv_head) * kr_strides[1];
        const device T* vr_head = vr + int64_t(b) * vr_strides[0] + int64_t(kv_head) * vr_strides[1];
        dtensor tKR(const_cast<device T*>(kr_head),
                    metal::dextents<int32_t, 2>{D, W},
                    metal::array<int32_t, 2>{1, int32_t(kr_strides[2])});
        dtensor tVR(const_cast<device T*>(vr_head),
                    metal::dextents<int32_t, 2>{D, W},
                    metal::array<int32_t, 2>{1, int32_t(vr_strides[2])});
        auto ks = tKR.slice(0, 0);
        auto vs = tVR.slice(0, 0);
        qk_op.run(tQ, ks, Sc);

        #pragma unroll
        for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
            if (Sc.is_valid_element(i)) {
                const auto idx = Sc.get_multidimensional_index(i);
                const int kc_idx = idx[0];
                const int row = idx[1];
                float s = -INFINITY;
                if (row < W && kc_idx < W) {
                    bool vis = false;
                    int dist = 0;
                    if constexpr (TREE) {
                        vis = (((tg_mask[sg][row] >> uint(kc_idx)) & 1u) != 0u);
                        if (vis) {
                            dist = tg_depth[sg][row] - tg_depth[sg][kc_idx];
                            if (!GLOBAL && (dist < 0 || dist >= win)) {
                                vis = false;
                            }
                        }
                    } else {
                        dist = row - kc_idx;
                        vis = (dist >= 0) && (GLOBAL || dist < win);
                    }
                    if (vis) {
                        const float bias = eval_rel_bias(row, dist);
                        s = metal::fma(Sc[i], tg_qk_scale[sg][row], bias * tg_bias_scale[sg][row]);
                    }
                }
                Sc[i] = s;
            }
        }
        apply_softmax_and_pv(vs);
    }
"""

_NAX_EPILOGUE_DIRECT = r"""
    // Direct epilogue (`NSPLITS == 1`): normalize, apply optional exact inline sigmoid(gate),
    // and store to OUT [B, W, QH * D].
    if (lane < 16u) {
        const float d_val = tg_den[sg][lane];
        tg_tmp[sg][lane] = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device T* out_bh = out
        + size_t(b) * size_t(W) * size_t(QH * D)
        + size_t(qhead) * size_t(D);

    if constexpr (HAS_GATE) {
        const int64_t g_s0 = gate_strides[0];
        const int64_t g_s1 = gate_strides[1];
        const int64_t g_s2 = gate_strides[2];
        const device T* g_b = gate + int64_t(b) * g_s0;
        #pragma unroll
        for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
            if (Oc.is_valid_element(i)) {
                const auto idx = Oc.get_multidimensional_index(i);
                const int col = idx[0];
                const int row = idx[1];
                if (row < W) {
                    const float hv = static_cast<float>(static_cast<T>(Oc[i] * tg_tmp[sg][row]));
                    const float gx = static_cast<float>(
                        g_b[int64_t(row) * g_s1 + int64_t(qhead * D + col) * g_s2]
                    );
                    out_bh[size_t(row) * size_t(QH * D) + size_t(col)] =
                        static_cast<T>(hv * mtplx_nax_precise_sigmoid(gx));
                }
            }
        }
    } else {
        (void)gate;
        (void)gate_strides;
        #pragma unroll
        for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
            if (Oc.is_valid_element(i)) {
                const auto idx = Oc.get_multidimensional_index(i);
                const int col = idx[0];
                const int row = idx[1];
                if (row < W) {
                    out_bh[size_t(row) * size_t(QH * D) + size_t(col)] =
                        static_cast<T>(Oc[i] * tg_tmp[sg][row]);
                }
            }
        }
    }
"""

_NAX_EPILOGUE_SPLIT = r"""
    // Split-K epilogue (`NSPLITS > 1`): hardware-vectorized cooperative Oc.store to PART
    // [B, NSPLITS, W, QH, D] + coalesced float2(m, den) writes to ML [B, NSPLITS, W, QH, 2].
    using ftensor = metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    device float* p_base = part
        + ((size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W) * size_t(QH) + size_t(qhead)) * size_t(D);
    ftensor tPart(p_base,
                  metal::dextents<int32_t, 2>{D, W},
                  metal::array<int32_t, 2>{1, int32_t(QH * D)});
    Oc.store(tPart);
    if (lane < uint(W)) {
        const size_t split_row_idx =
            ((size_t(b) * size_t(NSPLITS) + size_t(split)) * size_t(W) + size_t(lane)) * size_t(QH)
            + size_t(qhead);
        *reinterpret_cast<device float2*>(ml + split_row_idx * 2u) =
            float2(tg_m[sg][lane], tg_den[sg][lane]);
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
        nw_in = params_in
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
    apply_tau: bool = False,
    anc_masks_mx: mx.array | None = None,
    depths_mx: mx.array | None = None,
    max_hist: int | None = None,
    n_splits: int | None = None,
    log_floor: float = _DEFAULT_LOG_FLOOR,
    log_alpha: float = _DEFAULT_LOG_ALPHA,
) -> mx.array:
    """Multi-slot (``grid.z = B``, up to 4 concurrent slots) Metal 4.0 NAX attention.

    Args:
        q: ``(B, W, QH, 128)`` queries (``1 <= B <= 4``, ``1 <= W <= 16``).
        kc, vc: ``(B, KH, CAP, 128)`` committed KV rings/banks.
        kr, vr: ``(B, KH, W, 128)`` own/tree KV rows.
        sink: ``(B, W, QH)`` per-head sink logits.
        params_mx: ``(B, 4)`` or ``(B, 5)`` ``uint32`` per-slot ``[ctx_len, valid_count, newest, window, ...]``.
        anc_masks_mx: optional ``(B, W)`` ``uint32`` ancestor bitmasks when ``tree=True``.
        depths_mx: optional ``(B, W)`` ``int32`` node depths when ``tree=True``.
    """
    bsz = int(q.shape[0])
    if not (1 <= bsz <= MAX_SLOTS):
        raise ValueError(f"attend_nax_multi_slot supports 1..{MAX_SLOTS} slots, got B={bsz}")
    if params_mx.ndim != 2 or int(params_mx.shape[0]) != bsz or int(params_mx.shape[1]) < 4:
        raise ValueError(f"params_mx must have shape (B, >=4), got {tuple(params_mx.shape)}")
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
        pos_mx=None,
        count_mx=None,
        newest_mx=None,
        window_size=0,
        log_floor=log_floor,
        log_alpha=log_alpha,
    )


def attend_nax_metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal 4.0/3.1 compiler verification."""
    return {
        "attend_nax_direct": (_NAX_HEADER, _NAX_DIRECT_SOURCE),
        "attend_nax_split": (_NAX_HEADER, _NAX_SPLIT_SOURCE),
        "attend_nax_merge": (_NAX_MERGE_HEADER, _NAX_MERGE_SOURCE),
    }


__all__ = [
    "BK",
    "ENV_SWITCH",
    "EXTENT",
    "GROUP",
    "HEADS",
    "HEAD_DIM",
    "KV_HEADS",
    "LOG2E",
    "LOG2E_BITS",
    "MAX_ROWS",
    "MAX_SLOTS",
    "MIN_ROWS",
    "REL_DIM",
    "SCALE_128_BITS",
    "SCALE_LOG2_128_BITS",
    "SPLIT_BANDS",
    "attend_nax_metal_sources_for_syntax_check",
    "attend_nax_multi_slot",
    "attend_nax_single",
    "available",
    "eligible",
    "enabled",
    "global_n_splits",
    "is_plain_far_tile",
    "ring_segments",
    "split_key_range",
    "split_segment_slices",
    "window_n_splits",
]
