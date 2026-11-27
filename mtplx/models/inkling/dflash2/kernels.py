"""Metal compiled kernels and exact reference fallbacks for Inkling DFlash2.

Provides four compiled GPU stages (each guarded by ``launch_limits.kernel``):
1. ``grouped_dynamic_conv``: fused two-tap grouped dynamic causal convolution.
2. ``topk_logits_sharded``: two-stage sharded top-K logit extractor (full GPU occupancy
   across 200K vocabularies + exact deterministic merge with lower-ID tie-breaking).
3. ``selector_edge_scores``: single-dispatch triple-dot-product candidate selector scoring
   with explicit ``selector_softcap_mode`` (``after_correction`` or ``before_correction``).
4. ``build_best_first_tree_gpu``: single-simdgroup GPU best-first tree constructor with
   preorder renumbering, ancestor bitmasks, and exact without-replacement sampling.
"""

from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx
import numpy as np

from .. import launch_limits

_METAL_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# ---------------------------------------------------------------------------
# 1. Grouped Dynamic Causal Convolution
# ---------------------------------------------------------------------------

_DYN_CONV_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(L * H);
    if (idx >= total) return;
    const int pos = int(idx) / H;
    const int ch = int(idx) % H;
    const int grp = ch / GS;
    const int n_groups = H / GS;
    T acc = T(0);
    for (int tap = 0; tap < KS; ++tap) {
        const T src = (pos >= tap) ? x[(pos - tap) * H + ch] : T(0);
        const T base_term = T(float(base[tap * H + ch]) * float(src));
        acc = T(float(acc) + float(base_term));
        const T dyn_coeff = dyn[(pos * KS + tap) * n_groups + grp];
        const T dyn_term = T(float(dyn_coeff) * float(src));
        acc = T(float(acc) + float(dyn_term));
    }
    y[idx] = acc;
"""


@lru_cache(maxsize=1)
def _dyn_conv_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_dyn_conv",
        input_names=["x", "dyn", "base"],
        output_names=["y"],
        source=_DYN_CONV_SOURCE,
    )


def _gpu_ready(use_metal: bool) -> bool:
    return bool(use_metal and mx.default_device() == mx.gpu and mx.metal.is_available())


def grouped_dynamic_conv_ref(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    """Exact reference grouped dynamic causal convolution matching BF16/FP16/FP32 rounding.

    Args:
        hidden: ``[B, L, H]`` sublayer tensor.
        dynamic: ``[B, L, ksize, groups]`` dynamic per-group coefficients.
        base: ``[ksize, H]`` per-channel base kernel half.
        group_size: number of channels per dynamic group (``H % group_size == 0``).
    """
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D hidden [B, L, H], got {hidden.shape}")
    if base.ndim != 2:
        raise ValueError(f"Expected 2D base [ksize, H], got {base.shape}")
    if dynamic.ndim != 4:
        raise ValueError(f"Expected 4D dynamic [B, L, ksize, groups], got {dynamic.shape}")
    bsz, seq_len, hidden_dim = hidden.shape
    ksize, base_h = base.shape
    if base_h != hidden_dim:
        raise ValueError(f"base hidden dim {base_h} != hidden dim {hidden_dim}")
    if hidden_dim % group_size != 0:
        raise ValueError(f"hidden_dim {hidden_dim} not divisible by group_size {group_size}")
    groups = hidden_dim // group_size
    if dynamic.shape != (bsz, seq_len, ksize, groups):
        raise ValueError(
            f"dynamic shape {dynamic.shape} != expected {(bsz, seq_len, ksize, groups)}"
        )

    dtype = hidden.dtype
    x_blk = hidden.reshape(bsz, seq_len, groups, group_size)
    base_blk = base.astype(dtype).reshape(ksize, 1, 1, groups, group_size)
    dyn_cast = dynamic.astype(dtype)
    acc = mx.zeros((bsz, seq_len, groups, group_size), dtype=dtype)

    for tap in range(ksize):
        if tap == 0:
            shifted = x_blk
        elif tap < seq_len:
            pad = mx.zeros((bsz, tap, groups, group_size), dtype=dtype)
            shifted = mx.concatenate([pad, x_blk[:, : seq_len - tap, :, :]], axis=1)
        else:
            shifted = mx.zeros((bsz, seq_len, groups, group_size), dtype=dtype)
        # Preserve two separate multiply-adds per tap to match exact low-precision rounding.
        acc = (acc + (base_blk[tap] * shifted)).astype(dtype)
        dyn_tap = dyn_cast[:, :, tap, :, None]
        acc = (acc + (dyn_tap * shifted)).astype(dtype)

    return acc.reshape(bsz, seq_len, hidden_dim)


def grouped_dynamic_conv(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
    *,
    use_metal: bool = True,
) -> mx.array:
    """Grouped dynamic causal convolution via compiled Metal kernel (with exact CPU fallback)."""
    if (
        _gpu_ready(use_metal)
        and hidden.ndim == 3
        and hidden.shape[0] == 1
        and hidden.dtype in _METAL_DTYPES
        and dynamic.ndim == 4
        and base.ndim == 2
        and hidden.shape[2] % group_size == 0
    ):
        seq_len, hidden_dim = int(hidden.shape[1]), int(hidden.shape[2])
        ksize = int(base.shape[0])
        groups = hidden_dim // int(group_size)
        if base.shape == (ksize, hidden_dim) and dynamic.shape == (1, seq_len, ksize, groups):
            dtype = hidden.dtype
            x_c = mx.contiguous(hidden)
            d_c = mx.contiguous(dynamic.astype(dtype))
            b_c = mx.contiguous(base.astype(dtype))
            total = seq_len * hidden_dim
            try:
                return _dyn_conv_kernel()(
                    inputs=[x_c, d_c, b_c],
                    template=[
                        ("T", dtype),
                        ("L", seq_len),
                        ("H", hidden_dim),
                        ("KS", ksize),
                        ("GS", int(group_size)),
                    ],
                    grid=(total, 1, 1),
                    threadgroup=(min(256, max(32, total)), 1, 1),
                    output_shapes=[(1, seq_len, hidden_dim)],
                    output_dtypes=[dtype],
                )[0]
            except launch_limits.GroupRefused:
                pass
    return grouped_dynamic_conv_ref(hidden, dynamic, base, group_size)


# ---------------------------------------------------------------------------
# 2. Sharded Top-K Logit Extractor + Deterministic Merge
# ---------------------------------------------------------------------------

_TOPK_HEADER = r"""
inline bool dflash2_better_cand(float va, int ia, float vb, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    if (va != vb) return va > vb;
    return ia < ib;
}
"""

_TOPK_SHARD_SOURCE = r"""
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint shard = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int chunk = (V + S - 1) / S;
    const int begin = int(shard) * chunk;
    const int end = metal::min(begin + chunk, V);
    const device T* src = logits + size_t(row) * size_t(V);

    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int col = begin + int(tid); col < end; col += NT) {
        float cval = float(src[col]);
        if (!dflash2_better_cand(cval, col, vals[K - 1], ids[K - 1])) continue;
        int cid = col;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];

    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = (size_t(row) * size_t(S) + size_t(shard)) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            shard_ids[out_base + r] = (win_lane < 32u) ? best_id : -1;
            shard_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
"""

_TOPK_MERGE_SOURCE = r"""
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int total = S * K;
    const size_t in_base = size_t(row) * size_t(total);
    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int p = int(tid); p < total; p += NT) {
        float cval = shard_vals[in_base + p];
        int cid = shard_ids[in_base + p];
        if (cid < 0 || !dflash2_better_cand(cval, cid, vals[K - 1], ids[K - 1])) continue;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = size_t(row) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            out_ids[out_base + r] = (win_lane < 32u) ? best_id : 0;
            out_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
"""


@lru_cache(maxsize=1)
def _topk_shard_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_topk_shard",
        input_names=["logits"],
        output_names=["shard_ids", "shard_vals"],
        header=_TOPK_HEADER,
        source=_TOPK_SHARD_SOURCE,
    )


@lru_cache(maxsize=1)
def _topk_merge_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_topk_merge",
        input_names=["shard_ids", "shard_vals"],
        output_names=["out_ids", "out_vals"],
        header=_TOPK_HEADER,
        source=_TOPK_MERGE_SOURCE,
    )


def topk_logits_ref(logits: mx.array, k: int = 16) -> tuple[mx.array, mx.array]:
    """Exact descending top-K over the last axis with lower-ID tie-breaking."""
    if logits.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [M, V] or 3D [1, M, V] logits, got {logits.shape}")
    squeezed = logits.ndim == 2
    rows_2d = logits if squeezed else logits[0]
    m, vocab = int(rows_2d.shape[0]), int(rows_2d.shape[1])
    eff_k = min(int(k), vocab)
    if eff_k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    host = np.asarray(rows_2d.astype(mx.float32))
    out_ids = np.empty((m, eff_k), dtype=np.int32)
    out_vals = np.empty((m, eff_k), dtype=np.float32)
    for r in range(m):
        row = host[r]
        # Deterministic sort: descending value, ascending index on ties.
        if eff_k < vocab:
            # Stable partition via lexsort on candidate pool or full mergesort for small vocab.
            if vocab <= 4096:
                order = np.argsort(-row, kind="mergesort")[:eff_k]
            else:
                kth_val = float(np.partition(row, vocab - eff_k)[vocab - eff_k])
                gt = np.flatnonzero(row > kth_val)
                eq = np.flatnonzero(row == kth_val)
                gt_sorted = gt[np.argsort(-row[gt], kind="mergesort")]
                need = eff_k - len(gt_sorted)
                order = np.concatenate([gt_sorted, eq[:need]])
        else:
            order = np.argsort(-row, kind="mergesort")[:eff_k]
        out_ids[r] = order.astype(np.int32)
        out_vals[r] = row[order].astype(np.float32)

    ids_arr = mx.array(out_ids)
    vals_arr = mx.array(out_vals)
    if not squeezed:
        return ids_arr[None], vals_arr[None]
    return ids_arr, vals_arr


def topk_logits_sharded(
    logits: mx.array,
    k: int = 16,
    *,
    num_shards: int = 16,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Extract sorted top-K token IDs and FP32 values per row via sharded Metal kernels."""
    if logits.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [M, V] or 3D [1, M, V] logits, got {logits.shape}")
    squeezed = logits.ndim == 2
    rows_2d = logits if squeezed else logits[0]
    m, vocab = int(rows_2d.shape[0]), int(rows_2d.shape[1])
    eff_k = min(int(k), vocab)
    shards = max(1, min(int(num_shards), max(1, vocab // max(256, eff_k * 16))))

    if (
        _gpu_ready(use_metal)
        and 1 <= eff_k <= 32
        and vocab >= eff_k
        and rows_2d.dtype in _METAL_DTYPES
    ):
        src = mx.contiguous(rows_2d)
        try:
            s_ids, s_vals = _topk_shard_kernel()(
                inputs=[src],
                template=[("T", src.dtype), ("V", vocab), ("K", eff_k), ("S", shards)],
                grid=(shards * 256, m, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, shards, eff_k), (m, shards, eff_k)],
                output_dtypes=[mx.int32, mx.float32],
            )
            out_ids, out_vals = _topk_merge_kernel()(
                inputs=[s_ids, s_vals],
                template=[("K", eff_k), ("S", shards)],
                grid=(256, m, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, eff_k), (m, eff_k)],
                output_dtypes=[mx.int32, mx.float32],
            )
            if not squeezed:
                return out_ids[None], out_vals[None]
            return out_ids, out_vals
        except launch_limits.GroupRefused:
            pass
    return topk_logits_ref(logits, eff_k)


# ---------------------------------------------------------------------------
# 3. Candidate Selector Pairwise Edge Scoring (with selector_softcap_mode)
# ---------------------------------------------------------------------------

_SELECTOR_EDGE_HEADER = r"""
inline float dflash2_softcap(float x, float cap) {
    return (cap > 0.0f) ? (metal::precise::tanh(x / cap) * cap) : x;
}
"""

_SELECTOR_EDGE_SOURCE = r"""
    // Grid: x = 32 * K (one simdgroup per successor b in 0..K-1),
    //       y = 1 + (M - 1) * K (row 0 = anchor -> pos 0; row 1 + (t-1)*K + a = pos t-1 cand a -> pos t).
    const uint row = threadgroup_position_in_grid.y;
    const uint b = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (b >= uint(K)) return;

    const float cap = params[0];
    const float edge_w = params[1];
    const int pos = (row == 0u) ? 0 : (1 + int(row - 1u) / K);
    const int pred_tok = (row == 0u)
        ? anchor[0]
        : cands[(pos - 1) * K + int(row - 1u) % K];
    const int succ_tok = cands[pos * K + int(b)];

    const device T* pred_row = pred_cb + size_t(pred_tok) * size_t(R);
    const device T* succ_row = succ_cb + size_t(succ_tok) * size_t(R);
    const device T* h_row = h_proj + size_t(pos) * size_t(R);

    float dot = 0.0f;
    for (int r = int(lane); r < R; r += 32) {
        const float prod = float(pred_row[r]) * float(h_row[r]);
        dot = metal::fma(prod, float(succ_row[r]), dot);
    }
    dot = simd_sum(dot);

    if (lane == 0u) {
        float u = unary[pos * K + int(b)];
        float score;
        if (AFTER_CORRECTION) {
            score = dflash2_softcap(u + edge_w * dot, cap);
        } else {
            score = dflash2_softcap(u, cap) + edge_w * dot;
        }
        all_scores[row * uint(K) + b] = score;
    }
"""


@lru_cache(maxsize=1)
def _selector_edges_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_selector_edges",
        input_names=["cands", "unary", "h_proj", "pred_cb", "succ_cb", "anchor", "params"],
        output_names=["all_scores"],
        header=_SELECTOR_EDGE_HEADER,
        source=_SELECTOR_EDGE_SOURCE,
    )


def selector_edge_scores_ref(
    candidates: mx.array,
    unary: mx.array,
    hidden_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_id: int,
    *,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    edge_weight: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Exact reference selector edge scoring returning ``(scores0 [K], scores_edges [m-1, K, K])``.

    For position 0:
        ``dot_0[b] = <pred_codebook[anchor_id] * hidden_proj[0], succ_codebook[candidates[0, b]]>``
    For position ``t >= 1``:
        ``dot[t-1, a, b] = <pred_codebook[candidates[t-1, a]] * hidden_proj[t], succ_codebook[candidates[t, b]]>``

    When ``softcap_mode == "after_correction"`` (Inkling DFlash2 trained mode):
        ``score = cap * tanh((unary + edge_weight * dot) / cap)``
    When ``softcap_mode == "before_correction"``:
        ``score = cap * tanh(unary / cap) + edge_weight * dot``
    """
    if softcap_mode not in ("after_correction", "before_correction"):
        raise ValueError(f"Unsupported softcap_mode: {softcap_mode!r}")
    cands = candidates[0] if candidates.ndim == 3 else candidates
    u = (unary[0] if unary.ndim == 3 else unary).astype(mx.float32)
    hp = (hidden_proj[0] if hidden_proj.ndim == 3 else hidden_proj).astype(mx.float32)
    m, k = int(cands.shape[0]), int(cands.shape[1])

    cap = float(softcap or 0.0)
    ew = float(edge_weight)
    u_base = (mx.tanh(u / cap) * cap) if (cap > 0.0 and softcap_mode == "before_correction") else u

    flat_cands = cands.reshape(-1)
    pred_rows = pred_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)
    succ_rows = succ_codebook[flat_cands].astype(mx.float32).reshape(m, k, -1)

    anchor_vec = pred_codebook[int(anchor_id)].astype(mx.float32)
    ah0 = anchor_vec * hp[0]  # [R]
    dot0 = succ_rows[0] @ ah0  # [K]
    raw0 = u_base[0] + ew * dot0
    scores0 = (mx.tanh(raw0 / cap) * cap) if (cap > 0.0 and softcap_mode == "after_correction") else raw0

    if m > 1:
        # [m-1, K, R] * [m-1, 1, R] @ [m-1, R, K] -> [m-1, K, K]
        ah = pred_rows[:-1] * hp[1:, None, :]
        dots = ah @ succ_rows[1:].swapaxes(-1, -2)
        raw_edges = u_base[1:, None, :] + ew * dots
        scores_edges = (
            (mx.tanh(raw_edges / cap) * cap)
            if (cap > 0.0 and softcap_mode == "after_correction")
            else raw_edges
        )
    else:
        scores_edges = mx.zeros((0, k, k), dtype=mx.float32)

    return scores0.astype(mx.float32), scores_edges.astype(mx.float32)


def selector_edge_scores(
    candidates: mx.array,
    unary: mx.array,
    hidden_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_id: int,
    *,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    edge_weight: float = 1.0,
    use_metal: bool = True,
) -> tuple[mx.array, mx.array]:
    """Compute selector edge scores in one compiled Metal dispatch (with exact CPU fallback)."""
    if softcap_mode not in ("after_correction", "before_correction"):
        raise ValueError(f"Unsupported softcap_mode: {softcap_mode!r}")
    cands = candidates[0] if candidates.ndim == 3 else candidates
    u = unary[0] if unary.ndim == 3 else unary
    hp = hidden_proj[0] if hidden_proj.ndim == 3 else hidden_proj
    m, k = int(cands.shape[0]), int(cands.shape[1])
    rank = int(hp.shape[-1])

    if (
        _gpu_ready(use_metal)
        and 1 <= k <= 16
        and pred_codebook.dtype in _METAL_DTYPES
        and succ_codebook.dtype == pred_codebook.dtype
    ):
        dt = pred_codebook.dtype
        total_rows = 1 + max(0, m - 1) * k
        try:
            all_scores = _selector_edges_kernel()(
                inputs=[
                    mx.contiguous(cands.astype(mx.int32)),
                    mx.contiguous(u.astype(mx.float32)),
                    mx.contiguous(hp.astype(dt)),
                    mx.contiguous(pred_codebook),
                    mx.contiguous(succ_codebook),
                    mx.array([int(anchor_id)], dtype=mx.int32),
                    mx.array([float(softcap or 0.0), float(edge_weight)], dtype=mx.float32),
                ],
                template=[
                    ("T", dt),
                    ("K", k),
                    ("R", rank),
                    ("AFTER_CORRECTION", 1 if softcap_mode == "after_correction" else 0),
                ],
                grid=(32 * k, total_rows, 1),
                threadgroup=(32 * k, 1, 1),
                output_shapes=[(total_rows, k)],
                output_dtypes=[mx.float32],
            )[0]
            scores0 = all_scores[0]
            scores_edges = (
                all_scores[1:].reshape(m - 1, k, k)
                if m > 1
                else mx.zeros((0, k, k), dtype=mx.float32)
            )
            return scores0, scores_edges
        except launch_limits.GroupRefused:
            pass

    return selector_edge_scores_ref(
        cands,
        u,
        hp,
        pred_codebook,
        succ_codebook,
        anchor_id,
        softcap=softcap,
        softcap_mode=softcap_mode,
        edge_weight=edge_weight,
    )


# ---------------------------------------------------------------------------
# 4. Single-Simdgroup GPU Best-First Tree Builder
# ---------------------------------------------------------------------------

_TREE_BUILDER_HEADER = r"""
#define DF2_M0 0xD2511F53u
#define DF2_M1 0xCD9E8D57u
#define DF2_W0 0x9E3779B9u
#define DF2_W1 0xBB67AE85u

inline uint4 df2_philox(uint4 c, uint2 k) {
    for (int r = 0; r < 10; ++r) {
        uint hi0 = metal::mulhi(DF2_M0, c.x);
        uint lo0 = DF2_M0 * c.x;
        uint hi1 = metal::mulhi(DF2_M1, c.z);
        uint lo1 = DF2_M1 * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k += uint2(DF2_W0, DF2_W1);
    }
    return c;
}

inline float df2_uniform01(uint2 key, uint c0, uint c1, uint c2, uint c3) {
    uint4 r = df2_philox(uint4(c0, c1, c2, c3), key);
    return metal::fma(float(r.x), 0x1p-32f, (float(r.y) + 0.5f) * 0x1p-64f);
}
"""

_TREE_BUILDER_SOURCE = r"""
    // Single thread builds up to MAX_W=16 preorder tree nodes in threadgroup memory
    // with zero host synchronization. Priority expansion uses deterministic
    // expected marginal gain of the next child slot (never peeking at future
    // stochastic child randomness), guaranteeing 100% unbiased without-replacement draws.
    if (thread_position_in_grid.x != 0u) return;

    const int max_w = metal::min(MAX_W, params_i[0]);
    const int max_children = metal::min(K, params_i[1]);
    const int anchor_id = params_i[2];
    const uint pos_base = uint(params_i[3]);
    const int sampled = params_i[4];
    const uint2 rng_key = uint2(uint(params_i[5]), uint(params_i[6]));

    const float inv_temp = params_f[0];
    const float tau = params_f[1];

    // Working arrays in creation order (0 = root).
    int raw_tok[MAX_W];
    int raw_par[MAX_W];
    int raw_dep[MAX_W];
    int raw_cand_idx[MAX_W];
    float raw_q_prob[MAX_W];
    float raw_reach[MAX_W];
    uint used_mask[MAX_W];
    int child_cnt[MAX_W];
    float rem_mass[MAX_W];
    float q_table[MAX_W * K];

    raw_tok[0] = anchor_id;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_cand_idx[0] = -1;
    raw_q_prob[0] = 1.0f;
    raw_reach[0] = 1.0f;

    // Initialize root (node 0) candidate distribution from scores0.
    used_mask[0] = 0u;
    child_cnt[0] = 0;
    rem_mass[0] = 1.0f;
    {
        float mx_v = -INFINITY;
        for (int b = 0; b < K; ++b) {
            float scaled = (scores0[b] * inv_temp) / tau;
            q_table[b] = scaled;
            mx_v = metal::max(mx_v, scaled);
        }
        float z = 0.0f;
        for (int b = 0; b < K; ++b) {
            float e = metal::exp(q_table[b] - mx_v);
            q_table[b] = e;
            z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int b = 0; b < K; ++b) {
            q_table[b] *= inv_z;
        }
    }

    int n = 1;

    while (n < max_w) {
        int best_parent = -1;
        float best_prio = -1.0f;
        for (int u = 0; u < n; ++u) {
            if (raw_dep[u] >= M) continue;
            if (child_cnt[u] >= max_children) continue;
            if (rem_mass[u] <= 1e-7f) continue;
            // Deterministic priority of adding the next child slot under u.
            float max_q = 0.0f;
            for (int b = 0; b < K; ++b) {
                if ((used_mask[u] & (1u << uint(b))) == 0u) {
                    max_q = metal::max(max_q, q_table[u * K + b]);
                }
            }
            float prio = raw_reach[u] * max_q;
            if (prio > best_prio) {
                best_prio = prio;
                best_parent = u;
            }
        }
        if (best_parent < 0 || best_prio <= 0.0f) break;

        int chosen = -1;
        float chosen_cond_q = 0.0f;
        if (sampled == 0) {
            float best_q = -1.0f;
            for (int b = 0; b < K; ++b) {
                if ((used_mask[best_parent] & (1u << uint(b))) != 0u) continue;
                float qv = q_table[best_parent * K + b];
                if (qv > best_q) {
                    best_q = qv;
                    chosen = b;
                }
            }
            chosen_cond_q = (rem_mass[best_parent] > 0.0f) ? (best_q / rem_mass[best_parent]) : 0.0f;
        } else {
            float u_draw = df2_uniform01(
                rng_key,
                uint(best_parent),
                uint(child_cnt[best_parent]),
                pos_base + uint(raw_dep[best_parent]),
                0x54524545u
            );
            float thresh = u_draw * rem_mass[best_parent];
            float acc = 0.0f;
            for (int b = 0; b < K; ++b) {
                if ((used_mask[best_parent] & (1u << uint(b))) != 0u) continue;
                chosen = b;
                acc += q_table[best_parent * K + b];
                if (acc >= thresh) break;
            }
            if (chosen >= 0) {
                chosen_cond_q = q_table[best_parent * K + chosen] / rem_mass[best_parent];
            }
        }
        if (chosen < 0) break;

        const float base_q = q_table[best_parent * K + chosen];
        used_mask[best_parent] |= (1u << uint(chosen));
        child_cnt[best_parent] += 1;
        rem_mass[best_parent] = metal::max(0.0f, rem_mass[best_parent] - base_q);

        const int next_dep = raw_dep[best_parent] + 1;
        raw_tok[n] = cands[(next_dep - 1) * K + chosen];
        raw_par[n] = best_parent;
        raw_dep[n] = next_dep;
        raw_cand_idx[n] = chosen;
        raw_q_prob[n] = chosen_cond_q;
        raw_reach[n] = raw_reach[best_parent] * base_q;

        // Initialize child node n's own candidate distribution if depth < M.
        used_mask[n] = 0u;
        child_cnt[n] = 0;
        rem_mass[n] = (next_dep < M) ? 1.0f : 0.0f;
        if (next_dep < M) {
            float mx_v = -INFINITY;
            const int edge_base = (next_dep - 1) * K * K + chosen * K;
            for (int b = 0; b < K; ++b) {
                float scaled = (scores_edges[edge_base + b] * inv_temp) / tau;
                q_table[n * K + b] = scaled;
                mx_v = metal::max(mx_v, scaled);
            }
            float z = 0.0f;
            for (int b = 0; b < K; ++b) {
                float e = metal::exp(q_table[n * K + b] - mx_v);
                q_table[n * K + b] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (int b = 0; b < K; ++b) {
                q_table[n * K + b] *= inv_z;
            }
        }
        n += 1;
    }

    // DFS preorder renumbering so the highest-priority path sits on consecutive rows.
    int order[MAX_W];
    int new_idx[MAX_W];
    int stack[MAX_W];
    int sp = 0;
    stack[sp++] = 0;
    int out_n = 0;
    while (sp > 0) {
        const int u = stack[--sp];
        order[out_n] = u;
        new_idx[u] = out_n;
        out_n += 1;
        for (int c = n - 1; c >= 1; --c) {
            if (raw_par[c] == u) stack[sp++] = c;
        }
    }

    uint masks[MAX_W];
    for (int i = 0; i < max_w; ++i) {
        if (i < out_n) {
            const int old = order[i];
            const int par = (raw_par[old] < 0) ? -1 : new_idx[raw_par[old]];
            out_tokens[i] = raw_tok[old];
            out_parents[i] = par;
            out_depths[i] = raw_dep[old];
            out_q_probs[i] = raw_q_prob[old];
            masks[i] = (1u << uint(i)) | ((par >= 0) ? masks[par] : 0u);
            out_masks[i] = masks[i];
        } else {
            out_tokens[i] = 0;
            out_parents[i] = -1;
            out_depths[i] = 0;
            out_q_probs[i] = 0.0f;
            out_masks[i] = 0u;
        }
    }
    out_meta[0] = out_n;
"""


@lru_cache(maxsize=1)
def _tree_builder_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_build_tree",
        input_names=["cands", "scores0", "scores_edges", "params_i", "params_f"],
        output_names=[
            "out_tokens",
            "out_parents",
            "out_depths",
            "out_masks",
            "out_q_probs",
            "out_meta",
        ],
        header=_TREE_BUILDER_HEADER,
        source=_TREE_BUILDER_SOURCE,
    )


def build_best_first_tree_gpu(
    candidates: mx.array,
    scores0: mx.array,
    scores_edges: mx.array,
    *,
    anchor_id: int,
    max_width: int = 16,
    max_children: int = 4,
    temperature: float = 0.0,
    tau: float = 1.0,
    seed: int = 0,
    position: int = 0,
    use_metal: bool = True,
) -> dict[str, mx.array] | None:
    """Build a preorder best-first draft tree on GPU; returns ``None`` off Metal GPU."""
    if not _gpu_ready(use_metal) or max_width < 2 or max_width > 32:
        return None
    cands = candidates[0] if candidates.ndim == 3 else candidates
    m, k = int(cands.shape[0]), int(cands.shape[1])
    if k <= 0 or k > 32 or m <= 0:
        return None
    sampled = 1 if temperature > 0.0 else 0
    inv_temp = 1.0 / max(float(temperature), 1e-6) if sampled else 1.0
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u64 & 0xFFFFFFFF
    k1 = (seed_u64 >> 32) & 0xFFFFFFFF

    params_i = mx.array(
        [int(max_width), int(max_children), int(anchor_id), int(position), sampled, int(k0), int(k1)],
        dtype=mx.int32,
    )
    params_f = mx.array([float(inv_temp), float(max(tau, 1e-6))], dtype=mx.float32)
    edges_in = (
        mx.contiguous(scores_edges.astype(mx.float32))
        if m > 1
        else mx.zeros((1, k, k), dtype=mx.float32)
    )
    try:
        toks, pars, deps, masks, qprobs, meta = _tree_builder_kernel()(
            inputs=[
                mx.contiguous(cands.astype(mx.int32)),
                mx.contiguous(scores0.astype(mx.float32)),
                edges_in,
                params_i,
                params_f,
            ],
            template=[("M", m), ("K", k), ("MAX_W", int(max_width))],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[
                (max_width,),
                (max_width,),
                (max_width,),
                (max_width,),
                (max_width,),
                (1,),
            ],
            output_dtypes=[mx.int32, mx.int32, mx.int32, mx.uint32, mx.float32, mx.int32],
        )
        return {
            "tokens": toks,
            "parents": pars,
            "depths": deps,
            "ancestor_masks": masks,
            "q_probs": qprobs,
            "meta": meta,
        }
    except launch_limits.GroupRefused:
        return None


# ---------------------------------------------------------------------------
# 5. GPU Lossless Tree Verification (Greedy + Multi-Child Without Replacement)
# ---------------------------------------------------------------------------

_TREE_VERIFY_HEADER = _TREE_BUILDER_HEADER + r"""
inline float df2_log1p(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::log(u) * (x / (u - 1.0f));
}

inline float df2_exponential(uint hi, uint lo) {
    if (hi >= 0x80000000u) {
        float om = metal::fma(float(~hi), 0x1p-32f, (float(~lo) + 0.5f) * 0x1p-64f);
        return -df2_log1p(-om);
    }
    float w = metal::fma(float(hi), 0x1p-32f, (float(lo) + 0.5f) * 0x1p-64f);
    return -metal::log(w);
}

inline float df2_log_exponential(uint2 key, uint vocab_idx, uint row_pos, uint purpose) {
    uint4 r = df2_philox(uint4(vocab_idx, row_pos, purpose, 0u), key);
    return metal::log(df2_exponential(r.x, r.y));
}

inline float2 df2_lse_merge(float2 a, float2 b) {
    if (a.x == -INFINITY) return b;
    if (b.x == -INFINITY) return a;
    float m = metal::max(a.x, b.x);
    return float2(m, a.y * metal::exp(a.x - m) + b.y * metal::exp(b.x - m));
}
"""

_TREE_ROW_STATS_SOURCE = r"""
    // One threadgroup (256 threads) per tree row r in 0..W-1:
    // Computes (max_y, log_sum_exp_y), greedy argmax, full-vocab exponential-race winner,
    // and outside-support S_r exponential-race winner (for exact sparse residual bonus draw).
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const float inv_temp = params_f[0];
    const uint pos_base = uint(params_i[0]);
    const uint2 rng_key = uint2(uint(params_i[1]), uint(params_i[2]));
    const int greedy = params_i[3];
    const int row_depth = tree_depths[row];
    const uint row_pos = pos_base + uint(row_depth);

    const int n_sup = support_lens[row];
    threadgroup int sup_toks[MAX_SUP];
    if (tid < uint(MAX_SUP)) {
        sup_toks[tid] = (int(tid) < n_sup) ? support_ids[row * MAX_SUP + int(tid)] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device T* src = target_logits + size_t(row) * size_t(V);

    // Pass 1: row (max, sumexp) and greedy argmax.
    float2 acc = float2(-INFINITY, 0.0f);
    float best_v = -INFINITY;
    int best_id = 0;
    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y > best_v || (y == best_v && j < best_id)) {
            best_v = y;
            best_id = j;
        }
        if (y == -INFINITY) continue;
        if (!(y <= acc.x)) {
            acc = float2(y, (acc.x == -INFINITY ? 0.0f : acc.y * metal::exp(acc.x - y)) + 1.0f);
        } else {
            acc.y += metal::exp(y - acc.x);
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 o = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        float ov = simd_shuffle_down(best_v, d);
        int oi = simd_shuffle_down(best_id, d);
        if (lane + d < 32u) {
            acc = df2_lse_merge(acc, o);
            if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
        }
    }
    threadgroup float2 sg_lse[NSG];
    threadgroup float sg_bv[NSG];
    threadgroup int sg_bi[NSG];
    if (lane == 0u) {
        sg_lse[sg] = acc;
        sg_bv[sg] = best_v;
        sg_bi[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float row_max_s;
    threadgroup float row_logsum_s;
    threadgroup int row_argmax_s;
    if (tid == 0u) {
        float2 tot = sg_lse[0];
        float bv = sg_bv[0];
        int bi = sg_bi[0];
        for (int g = 1; g < NSG; ++g) {
            tot = df2_lse_merge(tot, sg_lse[g]);
            if (sg_bv[g] > bv || (sg_bv[g] == bv && sg_bi[g] < bi)) { bv = sg_bv[g]; bi = sg_bi[g]; }
        }
        row_max_s = tot.x;
        row_logsum_s = metal::log(tot.y);
        row_argmax_s = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (greedy != 0) {
        if (tid == 0u) {
            row_stats[row * 4u + 0u] = row_max_s;
            row_stats[row * 4u + 1u] = row_logsum_s;
            row_stats[row * 4u + 2u] = 0.0f;
            row_stats[row * 4u + 3u] = (metal::isfinite(row_max_s) && metal::isfinite(row_logsum_s)) ? 0.0f : 1.0f;
            row_winners[row * 2u + 0u] = row_argmax_s;
            row_winners[row * 2u + 1u] = row_argmax_s;
        }
        return;
    }

    // Pass 2: exponential race over full vocab AND over V \ S_r for exact residual outside S_r.
    const float rmax = row_max_s;
    const float rls = row_logsum_s;
    float best_all = -INFINITY;
    int win_all = -1;
    float best_out = -INFINITY;
    int win_out = -1;

    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y == -INFINITY) continue;
        float g = df2_log_exponential(rng_key, uint(j), row_pos, 0x54415247u);
        float key = (y - rmax) - g;
        if (key > best_all || (key == best_all && (win_all < 0 || j < win_all))) {
            best_all = key;
            win_all = j;
        }
        bool in_sup = false;
        for (int s = 0; s < n_sup; ++s) {
            if (sup_toks[s] == j) { in_sup = true; break; }
        }
        if (!in_sup) {
            if (key > best_out || (key == best_out && (win_out < 0 || j < win_out))) {
                best_out = key;
                win_out = j;
            }
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float oa = simd_shuffle_down(best_all, d); int oia = simd_shuffle_down(win_all, d);
        float oo = simd_shuffle_down(best_out, d); int oio = simd_shuffle_down(win_out, d);
        if (lane + d < 32u) {
            if (oia >= 0 && (win_all < 0 || oa > best_all || (oa == best_all && oia < win_all))) {
                best_all = oa; win_all = oia;
            }
            if (oio >= 0 && (win_out < 0 || oo > best_out || (oo == best_out && oio < win_out))) {
                best_out = oo; win_out = oio;
            }
        }
    }
    threadgroup float sg_ka[NSG], sg_ko[NSG];
    threadgroup int sg_ia[NSG], sg_io[NSG];
    if (lane == 0u) {
        sg_ka[sg] = best_all; sg_ia[sg] = win_all;
        sg_ko[sg] = best_out; sg_io[sg] = win_out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(MAX_SUP)) {
        if (int(tid) < n_sup && sup_toks[tid] >= 0 && sup_toks[tid] < V) {
            float y = float(src[sup_toks[tid]]) * inv_temp;
            support_p[row * MAX_SUP + int(tid)] = metal::exp((y - rmax) - rls);
        } else {
            support_p[row * MAX_SUP + int(tid)] = 0.0f;
        }
    }

    if (tid == 0u) {
        float ba = sg_ka[0], bo = sg_ko[0];
        int ia = sg_ia[0], io = sg_io[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_ia[g] >= 0 && (ia < 0 || sg_ka[g] > ba || (sg_ka[g] == ba && sg_ia[g] < ia))) {
                ba = sg_ka[g]; ia = sg_ia[g];
            }
            if (sg_io[g] >= 0 && (io < 0 || sg_ko[g] > bo || (sg_ko[g] == bo && sg_io[g] < io))) {
                bo = sg_ko[g]; io = sg_io[g];
            }
        }
        row_stats[row * 4u + 0u] = rmax;
        row_stats[row * 4u + 1u] = rls;
        row_stats[row * 4u + 2u] = 0.0f;
        row_stats[row * 4u + 3u] = (metal::isfinite(rmax) && metal::isfinite(rls)) ? 0.0f : 1.0f;
        row_winners[row * 2u + 0u] = ia;
        row_winners[row * 2u + 1u] = io;
    }
"""

_TREE_WALK_VERIFY_SOURCE = r"""
    // Single-thread exact tree walk emitting compact int32 packet:
    //   packet[0] = accepted_count
    //   packet[1] = status (0 = ok, 1 = non-finite target row)
    //   packet[2 .. 2 + MAX_W) = path_rows (-1 unused)
    //   packet[2 + MAX_W .. 2 + 2*MAX_W) = emitted_tokens (-1 unused)
    if (thread_position_in_grid.x != 0u) return;

    const int W = params_i[0];
    const uint pos_base = uint(params_i[1]);
    const uint2 rng_key = uint2(uint(params_i[2]), uint(params_i[3]));
    const int greedy = params_i[4];

    int bad = 0;
    for (int r = 0; r < W; ++r) {
        if (row_stats[r * 4 + 3] != 0.0f) bad = 1;
    }

    int path_rows[MAX_W];
    int emitted[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        path_rows[i] = -1;
        emitted[i] = -1;
    }

    int cur = 0;
    int depth_steps = 0;
    path_rows[0] = 0;

    while (depth_steps < W) {
        if (greedy != 0) {
            int want = row_winners[cur * 2 + 0];
            emitted[depth_steps] = want;
            int matched = -1;
            for (int c = cur + 1; c < W; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == want) {
                    matched = c;
                    break;
                }
            }
            if (matched < 0) break;
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
            continue;
        }

        // Exact multi-child rejection sampling without replacement on sparse support S_cur.
        int n_sup = support_lens[cur];
        if (n_sup <= 0) {
            emitted[depth_steps] = row_winners[cur * 2 + 0];
            break;
        }
        float p_rem[MAX_SUP];
        float q_base[MAX_SUP];
        float p_in_sum = 0.0f;
        for (int s = 0; s < n_sup; ++s) {
            p_rem[s] = support_p[cur * MAX_SUP + s];
            q_base[s] = support_q[cur * MAX_SUP + s];
            p_in_sum += p_rem[s];
        }
        float out_mass = metal::max(0.0f, 1.0f - p_in_sum);
        uint used_stoch = 0u;
        int matched = -1;
        int sib_rank = 0;

        for (int c = cur + 1; c < W; ++c) {
            if (tree_parents[c] != cur) continue;
            const int tok = tree_tokens[c];
            int tok_slot = -1;
            for (int s = 0; s < n_sup; ++s) {
                if (support_ids[cur * MAX_SUP + s] == tok) { tok_slot = s; break; }
            }
            if (tok_slot < 0) continue;

            const int is_copy = tree_is_copy[c];
            float q_vec[MAX_SUP];
            float q_tok = 0.0f;
            if (is_copy != 0) {
                for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                q_tok = 1.0f;
            } else {
                float q_sum = 0.0f;
                for (int s = 0; s < n_sup; ++s) {
                    float qv = ((used_stoch & (1u << uint(s))) == 0u) ? q_base[s] : 0.0f;
                    q_vec[s] = qv;
                    q_sum += qv;
                }
                if (q_sum > 1e-12f) {
                    float inv_q = 1.0f / q_sum;
                    for (int s = 0; s < n_sup; ++s) q_vec[s] *= inv_q;
                    q_tok = q_vec[tok_slot];
                } else {
                    for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                    q_tok = 1.0f;
                }
                used_stoch |= (1u << uint(tok_slot));
            }

            const float p_tok = p_rem[tok_slot];
            float alpha = (q_tok <= 0.0f) ? ((p_tok > 0.0f) ? 1.0f : 0.0f) : metal::min(1.0f, p_tok / q_tok);
            float u = df2_uniform01(rng_key, uint(cur), uint(sib_rank), pos_base + uint(depth_steps), 0x41434350u);
            sib_rank += 1;

            if (u < alpha) {
                matched = c;
                break;
            }

            // Exact residual renormalization: p_rem <- max(p_rem - q_i, 0) / Z.
            float z = out_mass;
            for (int s = 0; s < n_sup; ++s) {
                float r = metal::max(p_rem[s] - q_vec[s], 0.0f);
                p_rem[s] = r;
                z += r;
            }
            if (z > 1e-12f) {
                float inv_z = 1.0f / z;
                for (int s = 0; s < n_sup; ++s) p_rem[s] *= inv_z;
                out_mass *= inv_z;
            }
        }

        if (matched >= 0) {
            emitted[depth_steps] = tree_tokens[matched];
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
        } else {
            // Bonus / correction token from p_rem (sparse in-support vs outside-support winner).
            float in_tot = 0.0f;
            for (int s = 0; s < n_sup; ++s) in_tot += p_rem[s];
            float tot = in_tot + out_mass;
            float u_bon = df2_uniform01(rng_key, uint(cur), 0u, pos_base + uint(depth_steps), 0x424F4E55u) * tot;
            int bonus = row_winners[cur * 2 + 1];
            if (u_bon < in_tot || bonus < 0) {
                float acc_p = 0.0f;
                bonus = support_ids[cur * MAX_SUP + 0];
                for (int s = 0; s < n_sup; ++s) {
                    acc_p += p_rem[s];
                    if (acc_p >= u_bon) {
                        bonus = support_ids[cur * MAX_SUP + s];
                        break;
                    }
                }
            }
            emitted[depth_steps] = bonus;
            break;
        }
    }

    packet[0] = depth_steps;
    packet[1] = bad;
    for (int i = 0; i < MAX_W; ++i) {
        packet[2 + i] = path_rows[i];
        packet[2 + MAX_W + i] = emitted[i];
    }
"""


@lru_cache(maxsize=1)
def _tree_row_stats_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_tree_target_stats",
        input_names=["target_logits", "tree_depths", "support_ids", "support_lens", "params_i", "params_f"],
        output_names=["row_stats", "row_winners", "support_p"],
        header=_TREE_VERIFY_HEADER,
        source=_TREE_ROW_STATS_SOURCE,
    )


@lru_cache(maxsize=1)
def _tree_walk_verify_kernel():
    return launch_limits.kernel(
        name="mtplx_inkling_dflash2_tree_verify",
        input_names=[
            "row_stats",
            "row_winners",
            "support_ids",
            "support_lens",
            "support_p",
            "support_q",
            "tree_tokens",
            "tree_parents",
            "tree_is_copy",
            "params_i",
        ],
        output_names=["packet"],
        header=_TREE_VERIFY_HEADER,
        source=_TREE_WALK_VERIFY_SOURCE,
    )


def verify_tree_gpu(
    target_logits: mx.array,
    *,
    tree_tokens: mx.array,
    tree_parents: mx.array,
    tree_depths: mx.array,
    tree_is_copy: mx.array,
    support_ids: mx.array,
    support_lens: mx.array,
    support_q: mx.array,
    temperature: float = 0.0,
    seed: int = 0,
    position: int = 0,
    use_metal: bool = True,
) -> mx.array | None:
    """Run exact GPU greedy or without-replacement multi-child tree verification.

    Returns a compact int32 packet ``[2 + 2*W]`` on Metal GPU, or ``None`` off Metal GPU.
    """
    if not _gpu_ready(use_metal) or target_logits.ndim != 2:
        return None
    w, vocab = int(target_logits.shape[0]), int(target_logits.shape[1])
    max_sup = int(support_ids.shape[1])
    if w < 1 or w > 32 or max_sup < 1 or max_sup > 32 or target_logits.dtype not in _METAL_DTYPES:
        return None

    greedy = 1 if float(temperature) <= 0.0 else 0
    inv_temp = 1.0 if greedy else (1.0 / max(float(temperature), 1e-6))
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u64 & 0xFFFFFFFF
    k1 = (seed_u64 >> 32) & 0xFFFFFFFF

    stats_pi = mx.array([int(position), int(k0), int(k1), greedy], dtype=mx.int32)
    stats_pf = mx.array([float(inv_temp)], dtype=mx.float32)
    walk_pi = mx.array([w, int(position), int(k0), int(k1), greedy], dtype=mx.int32)

    try:
        row_stats, row_winners, support_p = _tree_row_stats_kernel()(
            inputs=[
                mx.contiguous(target_logits),
                mx.contiguous(tree_depths.astype(mx.int32)),
                mx.contiguous(support_ids.astype(mx.int32)),
                mx.contiguous(support_lens.astype(mx.int32)),
                stats_pi,
                stats_pf,
            ],
            template=[("T", target_logits.dtype), ("V", vocab), ("MAX_SUP", max_sup)],
            grid=(256, w, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(w, 4), (w, 2), (w, max_sup)],
            output_dtypes=[mx.float32, mx.int32, mx.float32],
        )
        (packet,) = _tree_walk_verify_kernel()(
            inputs=[
                row_stats,
                row_winners,
                mx.contiguous(support_ids.astype(mx.int32)),
                mx.contiguous(support_lens.astype(mx.int32)),
                support_p,
                mx.contiguous(support_q.astype(mx.float32)),
                mx.contiguous(tree_tokens.astype(mx.int32)),
                mx.contiguous(tree_parents.astype(mx.int32)),
                mx.contiguous(tree_is_copy.astype(mx.int32)),
                walk_pi,
            ],
            template=[("MAX_W", w), ("MAX_SUP", max_sup)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(2 + 2 * w,)],
            output_dtypes=[mx.int32],
        )
        return packet
    except launch_limits.GroupRefused:
        return None


def metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal compiler syntax validation."""
    return {
        "dyn_conv": ("", _DYN_CONV_SOURCE),
        "topk_shard": (_TOPK_HEADER, _TOPK_SHARD_SOURCE),
        "topk_merge": (_TOPK_HEADER, _TOPK_MERGE_SOURCE),
        "selector_edges": (_SELECTOR_EDGE_HEADER, _SELECTOR_EDGE_SOURCE),
        "tree_builder": (_TREE_BUILDER_HEADER, _TREE_BUILDER_SOURCE),
        "tree_row_stats": (_TREE_VERIFY_HEADER, _TREE_ROW_STATS_SOURCE),
        "tree_walk_verify": (_TREE_VERIFY_HEADER, _TREE_WALK_VERIFY_SOURCE),
    }


__all__ = [
    "build_best_first_tree_gpu",
    "grouped_dynamic_conv",
    "grouped_dynamic_conv_ref",
    "metal_sources_for_syntax_check",
    "selector_edge_scores",
    "selector_edge_scores_ref",
    "topk_logits_ref",
    "topk_logits_sharded",
    "verify_tree_gpu",
]
