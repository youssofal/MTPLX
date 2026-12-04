"""The QSA indexer's selection at verify widths inside a fixed bank, in two kernels.

Inside a compiled verify body a fixed-capacity QSA bank records the stock
eager selector (``QSAIndexer._select_eager``): its offset is a graph tensor, so
none of the host-planned selectors can run. Around the two library steps that
do the work, the score GEMM and ``argpartition``, that selector is a chain of
small kernels per layer and per verify: the query positions, the visible block
counts, the block ids and their validity, the relu, the head sum, the scale,
the invalid-block fill and the tie-break, and then either the dense mask (the
scatter of the chosen blocks, the validity AND, the repeat to tokens, the tail
and the causal bounds) or, on the rows-gather lane, the per-row token lists
(the block validity gather, the token ids, the repeat, the tail tokens and
their bounds, two concatenations and the zeroing of invalid slots). About 15
dispatches on the dense lane and 20 on the rows-gather lane, in each of
Flash-Next's 12 QSA layers, for every verify.

This module runs them as two kernels between the library steps:

1. ``block_scores``: from the GEMM's ``[1, S, H, blocks]`` float32 output,
   ``where(valid, sum_h max(score, 0) / divisor, -inf) - block * 1e-12``.
2. ``dense_mask`` or ``token_lists``: from ``argpartition``'s ``[S, blocks]``
   output, the ``[1, 1, S, capacity]`` boolean mask, or the ``[S, K * ratio +
   ratio]`` token ids and validity.

EXACTNESS. The integer and boolean work is exact by construction. The float
work repeats the stock arithmetic in its order: the head sum starts from +0
and adds the heads in order (MLX's small column reduce), the relu is MLX's
``Maximum`` (a NaN passes through), and the division and the tie-break are
spelled as the fused elementwise kernels of a compiled graph evaluate them.
``install`` compares the whole selection with the stock selector compiled on
this GPU, on both lanes and at every width it enables, before the first verify
trace; any difference or build failure leaves the stock selector serving with
a printed reason.

Rollback: ``MTPLX_QWEN4_QSA_VERIFY_SELECT=0`` keeps the stock selector.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Iterable, Optional

import mlx.core as mx
import numpy as np

ENV = "MTPLX_QWEN4_QSA_VERIFY_SELECT"

#: Verify windows the selection serves (the fixed bank runs verify rows only;
#: the copy lane's compiled windows are 9 to 25 rows, added by ``extend``).
MIN_ROWS = 1
MAX_ROWS = 32

#: Threads per threadgroup (issue #400: at most 256).
_THREADS = 256

#: Hard Metal hardware limit on threadgroups per grid dimension.
MAX_METAL_GRID_TGS = 65535

#: Pooled blocks processed per threadgroup by ``pooled_block_scores`` (8 simdgroups x 32 lanes = 256 threads).
_POOLED_BLOCKS_PER_TG = 8

#: The dense-mask kernel keeps one bit per block in threadgroup memory: 2,048
#: words cover 65,536 blocks (a 262,144-token bank at ratio 4).
_MASK_WORDS = 2048

#: The division spellings the scores kernel can take, by the code its header
#: selects: the IEEE quotient, the fast quotient, and the product with the
#: IEEE or the fast reciprocal of the divisor (a compiled graph's fused kernel
#: may evaluate a division by a broadcast operand either way).
DIVISIONS = {
    0: "IEEE quotient",
    1: "fast quotient",
    2: "times the IEEE reciprocal",
    3: "times the fast reciprocal",
}

_STATE: dict[str, Any] = {
    "installed": False,
    "disabled_reason": None,
    "rows": (),
    "geometry": None,
    # The division spelling the probe matched (a DIVISIONS key), and whether
    # the tie-break is a fused multiply-add.
    "divide": None,
    "fma": None,
    # True while install's probe traces the selector.
    "probing": False,
}
_COUNTS: dict[str, int] = {"installs": 0, "probe_cases": 0, "probe_failures": 0, "traces": 0}
_ENGAGED: set[tuple[int, str]] = set()


_SCORES_SOURCE = r"""
    // raw: [B, S, H, NB] float32, pos: [B] int32 (KV index of row 0 per batch),
    // divisor: [1] float32. out: [S, NB] (B==1) or [B, S, NB] (B>1) float32.
    const uint s = thread_position_in_grid.y;
    const uint batch = thread_position_in_grid.z;
    const uint S_ROWS = raw_shape[1];
    const uint nb = raw_shape[3];
    const uint stride = threads_per_grid.x;
    const int qpos = pos[batch] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const size_t row_idx = size_t(batch) * S_ROWS + s;
    const size_t raw_base = row_idx * HEADS * nb;
    const size_t out_base = row_idx * nb;
    for (uint b = thread_position_in_grid.x; b < nb; b += stride) {
        const device float* column = raw + raw_base + b;
        // MLX's small column reduce: +0, then the heads in order.
        float total = 0.0f;
        for (uint h = 0; h < HEADS; ++h) {
            float value = column[size_t(h) * nb];
            // MLX's Maximum for floats: a NaN passes through.
            float relu = metal::isnan(value) ? value : (value > 0.0f ? value : 0.0f);
            total = relu + total;
        }
#if QSA_DIVIDE == 1
        float score = metal::fast::divide(total, divisor[0]);
#elif QSA_DIVIDE == 2
        float score = total * metal::precise::divide(1.0f, divisor[0]);
#elif QSA_DIVIDE == 3
        float score = total * metal::fast::divide(1.0f, divisor[0]);
#else
        float score = metal::precise::divide(total, divisor[0]);
#endif
        float kept = (int(b) < visible) ? score : -INFINITY;
        float block = float(int(b));
#if QSA_FMA_TIE
        out[out_base + b] = metal::fma(-block, TIE, kept);
#else
        float tie = block * TIE;
        out[out_base + b] = kept - tie;
#endif
    }
"""

_POOLED_SCORES_SOURCE = r"""
    // Fused BF16/FP16-direct pooled key scoring + ReLU + head sum + scale + causal mask + tie-break.
    // q: [B, S, H, D] (QT), pooled: [B, CAP, D] (KT), pos: [B] int32,
    // divisor: [1] float32, meta: [1] uint32 (nb).
    // out: [S, NB] (B==1) or [B, S, NB] (B>1) float32.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint batch = threadgroup_position_in_grid.y;
    const uint nb = meta[0];
    const uint cap = pooled_shape[1];
    const uint S_ROWS = q_shape[1];
    const int p0 = pos[batch];
    const int max_qpos = p0 + int(S_ROWS) - 1;
    const int max_visible = (max_qpos >= 0) ? ((max_qpos + 1) / RATIO) : 0;
    const float div_val = divisor[0];
    const uint tgs_x = threadgroups_per_grid.x;
    const uint total_tgs = (nb + BLOCKS_PER_TG - 1u) / BLOCKS_PER_TG;

    for (uint tg_x = threadgroup_position_in_grid.x; tg_x < total_tgs; tg_x += tgs_x) {
        const uint blk = tg_x * BLOCKS_PER_TG + sg;
        if (blk >= nb) {
            continue;
        }
        if (int(blk) >= max_visible) {
            // Block is invisible to every query row in this window: skip pooled DRAM load.
            if (lane == 0u) {
                for (uint s = 0u; s < S_ROWS; ++s) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
            }
            continue;
        }
        const device KT* k_ptr = pooled + (size_t(batch) * cap + blk) * D_DIM;
#if CACHE_K_REGS
        float k_reg[D_ITERS];
        for (uint it = 0u; it < D_ITERS; ++it) {
            const uint d = it * 32u + lane;
            k_reg[it] = (d < D_DIM) ? float(k_ptr[d]) : 0.0f;
        }
#endif
        const float blk_f = float(int(blk));
        for (uint s = 0u; s < S_ROWS; ++s) {
            const int qpos = p0 + int(s);
            const int visible = (qpos >= 0) ? ((qpos + 1) / RATIO) : 0;
            if (int(blk) >= visible) {
                if (lane == 0u) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
                continue;
            }
            float total = 0.0f;
            const device QT* q_row = q + ((size_t(batch) * S_ROWS + s) * HEADS) * D_DIM;
            for (uint h = 0u; h < HEADS; ++h) {
                const device QT* q_h = q_row + size_t(h) * D_DIM;
                float acc = 0.0f;
                for (uint it = 0u; it < D_ITERS; ++it) {
                    const uint d = it * 32u + lane;
                    if (d < D_DIM) {
#if CACHE_K_REGS
                        acc = metal::fma(float(q_h[d]), k_reg[it], acc);
#else
                        acc = metal::fma(float(q_h[d]), float(k_ptr[d]), acc);
#endif
                    }
                }
                float dot = simd_sum(acc);
                if (lane == 0u) {
                    float relu = metal::isnan(dot) ? dot : (dot > 0.0f ? dot : 0.0f);
                    total = relu + total;
                }
            }
            if (lane == 0u) {
#if QSA_DIVIDE == 1
                float score = metal::fast::divide(total, div_val);
#elif QSA_DIVIDE == 2
                float score = total * metal::precise::divide(1.0f, div_val);
#elif QSA_DIVIDE == 3
                float score = total * metal::fast::divide(1.0f, div_val);
#else
                float score = metal::precise::divide(total, div_val);
#endif
#if QSA_FMA_TIE
                float val = metal::fma(-blk_f, TIE, score);
#else
                float val = score - blk_f * TIE;
#endif
                out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = val;
            }
        }
    }
"""

_MASK_SOURCE = r"""
    // part: [S, NB] uint32 (argpartition), pos: [1] int32.
    // mask: [1, 1, S, NB * RATIO] bool.
    threadgroup atomic_uint chosen[MASK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint nb = part_shape[1];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint words = (nb + 31) / 32;
    for (uint w = tid; w < words; w += lanes) {
        atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const device uint32_t* top = part + size_t(s) * nb + (nb - k);
    for (uint j = tid; j < k; j += lanes) {
        uint block = top[j];
        if (int(block) < visible) {
            atomic_fetch_or_explicit(
                &chosen[block / 32], 1u << (block % 32), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tail_start = visible * RATIO;
    const size_t width = size_t(nb) * size_t(RATIO);
    device bool* row = mask + size_t(s) * width;
    for (size_t t = tid; t < width; t += lanes) {
        uint block = uint(t / size_t(RATIO));
        uint word = atomic_load_explicit(&chosen[block / 32], memory_order_relaxed);
        bool selected = ((word >> (block % 32)) & 1u) != 0u;
        bool tail = int64_t(t) >= int64_t(tail_start);
        bool causal = int64_t(t) <= int64_t(qpos);
        row[t] = (selected || tail) && causal;
    }
"""

#: Tokens of one row that one threadgroup of the chunked dense mask writes.
_MASK_CHUNK = 1024

_MASK_CHUNKED_SOURCE = r"""
    // part: [S, NB] uint32 (argpartition or compact top-k), pos: [1] int32,
    // meta: [1] uint32 (total_blocks).
    // mask: [1, 1, S, total_blocks * RATIO] bool; grid-stride loop over 1024-token chunks
    // so arbitrarily long contexts (including 1M+ tokens) never exceed 65,535 threadgroups.
    threadgroup atomic_uint chosen[CHUNK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint cols = part_shape[1];
    const uint total_blocks = meta[0];
    const uint k = cols < TOPK ? cols : TOPK;
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const int64_t tail_start = int64_t(visible) * int64_t(RATIO);
    const size_t width = size_t(total_blocks) * size_t(RATIO);
    const uint n_chunks = uint((width + size_t(CHUNK) - 1u) / size_t(CHUNK));
    const uint stride_tgs = threadgroups_per_grid.x;
    const device uint32_t* top = part + size_t(s) * cols + (cols - k);
    device bool* row = mask + size_t(s) * width;

    for (uint chunk_idx = threadgroup_position_in_grid.x; chunk_idx < n_chunks; chunk_idx += stride_tgs) {
        const size_t first_token = size_t(chunk_idx) * size_t(CHUNK);
        const uint first_block = uint(first_token / size_t(RATIO));
        for (uint w = tid; w < CHUNK_WORDS; w += lanes) {
            atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < k; j += lanes) {
            uint block = top[j];
            if (block >= first_block && block < first_block + CHUNK_BLOCKS && int(block) < visible) {
                uint local = block - first_block;
                atomic_fetch_or_explicit(&chosen[local / 32], 1u << (local % 32), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t last_token = (first_token + size_t(CHUNK) < width) ? (first_token + size_t(CHUNK)) : width;
        for (size_t t = first_token + tid; t < last_token; t += lanes) {
            uint local = uint(t / size_t(RATIO)) - first_block;
            uint word = atomic_load_explicit(&chosen[local / 32], memory_order_relaxed);
            bool selected = ((word >> (local % 32)) & 1u) != 0u;
            bool tail = int64_t(t) >= tail_start;
            bool causal = int64_t(t) <= int64_t(qpos);
            row[t] = (selected || tail) && causal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_TOKENS_SOURCE = r"""
    // part: [S, NB] uint32 (argpartition or compact top-k), pos: [1] int32.
    // token_idx: [S, K * RATIO + RATIO] int32, token_ok: same shape, bool.
    const uint s = thread_position_in_grid.y;
    const uint nb = part_shape[1];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint width = k * RATIO + RATIO;
    const uint stride = threads_per_grid.x;
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    for (uint c = thread_position_in_grid.x; c < width; c += stride) {
        int token;
        bool ok;
        if (c < k * RATIO) {
            int block = int(part[size_t(s) * nb + (nb - k) + c / RATIO]);
            ok = block < visible;
            token = block * RATIO + int(c % RATIO);
        } else {
            token = visible * RATIO + int(c - k * RATIO);
            ok = token <= qpos;
        }
        token_idx[size_t(s) * width + c] = ok ? token : 0;
        token_ok[size_t(s) * width + c] = ok;
    }
"""

_TOKENS_BATCHED_SOURCE = r"""
    // part: [B, S, NB] uint32 (argpartition or compact top-k), pos: [B] int32.
    // token_idx: [B, S, K * RATIO + RATIO] int32, token_ok: same shape, bool.
    const uint s = thread_position_in_grid.y;
    const uint batch = thread_position_in_grid.z;
    const uint S_ROWS = part_shape[1];
    const uint nb = part_shape[2];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint width = k * RATIO + RATIO;
    const uint stride = threads_per_grid.x;
    const int qpos = pos[batch] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const size_t row_idx = size_t(batch) * S_ROWS + s;
    const size_t part_base = row_idx * nb + (nb - k);
    const size_t out_base = row_idx * width;
    for (uint c = thread_position_in_grid.x; c < width; c += stride) {
        int token;
        bool ok;
        if (c < k * RATIO) {
            int block = int(part[part_base + c / RATIO]);
            ok = block < visible;
            token = block * RATIO + int(c % RATIO);
        } else {
            token = visible * RATIO + int(c - k * RATIO);
            ok = token <= qpos;
        }
        token_idx[out_base + c] = ok ? token : 0;
        token_ok[out_base + c] = ok;
    }
"""


def _header(heads: int, ratio: int, topk: int, divide: int, fma_tie: bool) -> str:
    return (
        f"#define HEADS {int(heads)}u\n"
        f"#define RATIO {int(ratio)}\n"
        f"#define TOPK {int(topk)}u\n"
        f"#define MASK_WORDS {_MASK_WORDS}\n"
        "#define TIE 1e-12f\n"
        f"#define QSA_DIVIDE {int(divide)}\n"
        f"#define QSA_FMA_TIE {1 if fma_tie else 0}\n"
    )


@lru_cache(maxsize=None)
def _scores_kernel(heads: int, ratio: int, topk: int, divide: int, fma_tie: bool):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_scores_h{heads}_r{ratio}_d{divide}{'_fma' if fma_tie else ''}",
        input_names=["raw", "pos", "divisor"],
        output_names=["out"],
        header=_header(heads, ratio, topk, divide, fma_tie),
        source=_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _pooled_scores_kernel(
    heads: int,
    head_dim: int,
    ratio: int,
    divide: int,
    fma_tie: bool,
):
    d_iters = (int(head_dim) + 31) // 32
    cache_k_regs = 1 if int(head_dim) <= 512 else 0
    header = (
        _header(heads, ratio, 1, divide, fma_tie)
        + f"#define D_DIM {int(head_dim)}u\n"
        + f"#define D_ITERS {int(d_iters)}u\n"
        + f"#define BLOCKS_PER_TG {_POOLED_BLOCKS_PER_TG}u\n"
        + f"#define CACHE_K_REGS {cache_k_regs}\n"
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_verify_pooled_scores_h{heads}_d{head_dim}_r{ratio}_"
            f"div{divide}{'_fma' if fma_tie else ''}"
        ),
        input_names=["q", "pooled", "pos", "divisor", "meta"],
        output_names=["out"],
        header=header,
        source=_POOLED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _mask_kernel(ratio: int, topk: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_mask_r{ratio}_k{topk}",
        input_names=["part", "pos"],
        output_names=["mask"],
        header=_header(1, ratio, topk, 0, False),
        source=_MASK_SOURCE,
        ensure_row_contiguous=True,
    )


def _mask_chunk_geometry(ratio: int) -> tuple[int, int, int]:
    ratio_i = max(1, int(ratio))
    chunk_blocks = max(32, _MASK_CHUNK // ratio_i)
    chunk_tokens = chunk_blocks * ratio_i
    chunk_words = max(1, (chunk_blocks + 31) // 32)
    return chunk_tokens, chunk_blocks, chunk_words


@lru_cache(maxsize=None)
def _mask_chunked_kernel(ratio: int, topk: int):
    chunk_tokens, chunk_blocks, chunk_words = _mask_chunk_geometry(ratio)
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_mask_chunked_r{ratio}_k{topk}",
        input_names=["part", "pos", "meta"],
        output_names=["mask"],
        header=(
            _header(1, ratio, topk, 0, False)
            + f"#define CHUNK {chunk_tokens}u\n"
            + f"#define CHUNK_BLOCKS {chunk_blocks}u\n"
            + f"#define CHUNK_WORDS {chunk_words}u\n"
        ),
        source=_MASK_CHUNKED_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _tokens_kernel(ratio: int, topk: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_tokens_r{ratio}_k{topk}",
        input_names=["part", "pos"],
        output_names=["token_idx", "token_ok"],
        header=_header(1, ratio, topk, 0, False),
        source=_TOKENS_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _tokens_batched_kernel(ratio: int, topk: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_tokens_batched_r{ratio}_k{topk}",
        input_names=["part", "pos"],
        output_names=["token_idx", "token_ok"],
        header=_header(1, ratio, topk, 0, False),
        source=_TOKENS_BATCHED_SOURCE,
        ensure_row_contiguous=True,
    )


def _as_scalar_position(pos_start: Any) -> mx.array:
    pos = pos_start if isinstance(pos_start, mx.array) else mx.array(int(pos_start), dtype=mx.int32)
    if pos.dtype != mx.int32:
        pos = pos.astype(mx.int32)
    return pos.reshape((1,))


def _as_batch_positions(pos_start: Any, batch_size: int) -> mx.array:
    if batch_size == 1:
        return _as_scalar_position(pos_start)
    if isinstance(pos_start, mx.array):
        pos = pos_start if pos_start.dtype == mx.int32 else pos_start.astype(mx.int32)
        if pos.size == 1:
            return mx.broadcast_to(pos.reshape((1,)), (batch_size,))
        if pos.size != batch_size:
            raise ValueError(f"pos_start size {pos.size} != batch_size {batch_size}")
        return pos.reshape((batch_size,))
    if isinstance(pos_start, (list, tuple, np.ndarray)):
        arr = np.asarray(pos_start, dtype=np.int32).reshape(-1)
        if arr.size == 1:
            arr = np.broadcast_to(arr, (batch_size,))
        if arr.size != batch_size:
            raise ValueError(f"pos_start size {arr.size} != batch_size {batch_size}")
        return mx.array(arr, dtype=mx.int32)
    return mx.full((batch_size,), int(pos_start), dtype=mx.int32)


def block_scores(
    raw: mx.array,
    pos_start: Any,
    divisor: mx.array,
    *,
    ratio: int,
    topk: int,
    divide: Optional[int] = None,
    fma_tie: Optional[bool] = None,
) -> mx.array:
    """``[S, blocks]`` (or ``[B, S, blocks]``) masked block scores from the score GEMM's output.

    ``divide`` picks the division's spelling (see ``DIVISIONS``); by default
    the one ``install`` matched to the compiled stock chain on this GPU.
    """

    if divide is None:
        divide = int(_STATE["divide"] or 0)
    if fma_tie is None:
        fma_tie = bool(_STATE["fma"])
    batch, rows, heads, blocks = (int(d) for d in raw.shape)
    tg_x = min(_THREADS, max(1, blocks))
    tgs_x = min((blocks + tg_x - 1) // tg_x, MAX_METAL_GRID_TGS)
    grid_x = blocks if blocks < _THREADS else tgs_x * tg_x
    out_shape = (rows, blocks) if batch == 1 else (batch, rows, blocks)
    kernel = _scores_kernel(heads, int(ratio), int(topk), int(divide), bool(fma_tie))
    (out,) = kernel(
        inputs=[raw, _as_batch_positions(pos_start, batch), divisor],
        grid=(grid_x, rows, batch),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )
    return out


def pooled_block_scores(
    q: mx.array,
    pooled: mx.array,
    pos_start: Any,
    divisor: mx.array,
    *,
    ratio: int,
    nb: Optional[int] = None,
    divide: Optional[int] = None,
    fma_tie: Optional[bool] = None,
) -> mx.array:
    """Fused 1-launch BF16/FP16-direct pooled key scoring + ReLU + head-sum + mask + tie-break.

    Eliminates ``pooled_f32_view`` (BF16->FP32 cast & transpose of the entire
    pooled key bank), the intermediate ``[B, S, H, NB]`` FP32 score tensor,
    and skips pooled DRAM loads entirely for invisible blocks ``>= max_visible``.
    Cuts per-round indexer DRAM bandwidth by 5.12x at full 1M context (and by
    up to >100x at 4K–32K context on a pre-allocated 1M fixed bank) while
    clamping Metal grid dimensions strictly ``<= 65,535`` and using 64-bit
    ``size_t`` addressing.
    """

    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, S, H, D], got {tuple(q.shape)}")
    if pooled.ndim != 3:
        raise ValueError(f"pooled must be 3D [B, CAP, D], got {tuple(pooled.shape)}")
    batch, rows, heads, dim = (int(d) for d in q.shape)
    p_batch, cap, p_dim = (int(d) for d in pooled.shape)
    if p_batch != batch or p_dim != dim:
        raise ValueError(
            f"pooled shape {tuple(pooled.shape)} incompatible with q shape {tuple(q.shape)}"
        )
    active_nb = cap if nb is None else int(nb)
    if not (0 < active_nb <= cap):
        raise ValueError(f"nb={active_nb} must satisfy 0 < nb <= pooled capacity {cap}")
    if divide is None:
        divide = int(_STATE["divide"] or 0)
    if fma_tie is None:
        fma_tie = bool(_STATE["fma"])
    total_tgs = (active_nb + _POOLED_BLOCKS_PER_TG - 1) // _POOLED_BLOCKS_PER_TG
    grid_tgs_x = min(total_tgs, MAX_METAL_GRID_TGS)
    out_shape = (rows, active_nb) if batch == 1 else (batch, rows, active_nb)
    meta = mx.array([active_nb], dtype=mx.uint32)
    div_f32 = divisor if divisor.dtype == mx.float32 else divisor.astype(mx.float32)
    kernel = _pooled_scores_kernel(heads, dim, int(ratio), int(divide), bool(fma_tie))
    (out,) = kernel(
        inputs=[q, pooled, _as_batch_positions(pos_start, batch), div_f32.reshape((1,)), meta],
        template=[("QT", q.dtype), ("KT", pooled.dtype)],
        grid=(grid_tgs_x * _THREADS, batch, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )
    return out


def block_topk_select(
    masked: mx.array,
    topk: int,
    *,
    chunk_size: int = 4096,
) -> mx.array:
    """Select the exact top-``k`` block indices from ``masked`` (``[..., nb]``).

    Returns ``uint32`` indices of shape ``[..., min(topk, nb)]``.  For large
    contexts (``nb > chunk_size``, e.g. 32K..1M tokens = 8,192..262,144 blocks),
    runs a hierarchical chunked reduction whose individual ``argpartition``
    widths stay ``<= chunk_size`` (avoiding multi-pass global merge sorts over
    262,144 elements while preserving the exact top-``k`` block set).
    """

    nb = int(masked.shape[-1])
    k = min(int(topk), nb)
    lead_shape = tuple(int(d) for d in masked.shape[:-1])
    if k <= 0:
        return mx.zeros(lead_shape + (0,), dtype=mx.uint32)
    if nb <= k:
        base = mx.arange(nb, dtype=mx.uint32)
        return mx.broadcast_to(base, lead_shape + (nb,))

    eff_chunk = max(int(chunk_size), 2 * k)
    if nb <= eff_chunk:
        return mx.argpartition(masked, kth=nb - k, axis=-1)[..., nb - k :].astype(mx.uint32)

    # Hierarchical chunked top-k reduction: every stage keeps exact global top-k
    # candidates with each argpartition bounded to <= eff_chunk elements.
    cur_vals = masked
    cur_idx: Optional[mx.array] = None
    neg_inf = mx.array(-mx.inf, dtype=masked.dtype)
    nb_limit = mx.array(nb - 1, dtype=mx.uint32)

    while int(cur_vals.shape[-1]) > eff_chunk:
        cur_n = int(cur_vals.shape[-1])
        n_chunks = (cur_n + eff_chunk - 1) // eff_chunk
        pad = n_chunks * eff_chunk - cur_n
        if pad > 0:
            pad_arr = mx.broadcast_to(neg_inf, lead_shape + (pad,))
            padded = mx.concatenate([cur_vals, pad_arr], axis=-1)
        else:
            padded = cur_vals
        chunked = padded.reshape(lead_shape + (n_chunks, eff_chunk))
        local_top = mx.argpartition(chunked, kth=eff_chunk - k, axis=-1)[..., eff_chunk - k :].astype(
            mx.uint32
        )
        chunk_vals = mx.take_along_axis(chunked, local_top, axis=-1)
        offsets = (
            mx.arange(n_chunks, dtype=mx.uint32) * mx.array(eff_chunk, dtype=mx.uint32)
        )[:, None]
        flat_local = (local_top + offsets).reshape(lead_shape + (n_chunks * k,))
        if cur_idx is None:
            cur_idx = mx.minimum(flat_local, nb_limit)
        else:
            clamped_pos = mx.minimum(flat_local, mx.array(cur_n - 1, dtype=mx.uint32))
            cur_idx = mx.take_along_axis(cur_idx, clamped_pos, axis=-1)
        cur_vals = chunk_vals.reshape(lead_shape + (n_chunks * k,))

    final_n = int(cur_vals.shape[-1])
    final_local = mx.argpartition(cur_vals, kth=final_n - k, axis=-1)[..., final_n - k :].astype(
        mx.uint32
    )
    if cur_idx is None:
        return final_local
    return mx.take_along_axis(cur_idx, final_local, axis=-1)


def dense_mask(part: mx.array, pos_start: Any, *, ratio: int, topk: int) -> mx.array:
    """The ``[1, 1, S, blocks * ratio]`` selection mask from argpartition's output."""

    rows, blocks = (int(d) for d in part.shape)
    (mask,) = _mask_kernel(int(ratio), int(topk))(
        inputs=[part, _as_scalar_position(pos_start)],
        grid=(_THREADS, rows, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(1, 1, rows, blocks * int(ratio))],
        output_dtypes=[mx.bool_],
    )
    return mask


def dense_mask_chunked(
    part: mx.array,
    pos_start: Any,
    *,
    ratio: int,
    topk: int,
    total_blocks: Optional[int] = None,
) -> mx.array:
    """``dense_mask`` with one threadgroup per chunk of tokens (safe at 1M+ context).

    Accepts either a full ``argpartition`` output ``[S, total_blocks]`` or a
    compact ``block_topk_select`` output ``[S, k]`` when ``total_blocks`` is
    specified.
    """

    rows, cols = (int(d) for d in part.shape)
    nb = cols if total_blocks is None else int(total_blocks)
    width = nb * int(ratio)
    chunk_tokens, _, _ = _mask_chunk_geometry(ratio)
    n_chunks = max(1, (width + chunk_tokens - 1) // chunk_tokens)
    grid_tgs_x = min(n_chunks, MAX_METAL_GRID_TGS)
    meta = mx.array([nb], dtype=mx.uint32)
    (mask,) = _mask_chunked_kernel(int(ratio), int(topk))(
        inputs=[part, _as_scalar_position(pos_start), meta],
        grid=(grid_tgs_x * _THREADS, rows, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(1, 1, rows, width)],
        output_dtypes=[mx.bool_],
    )
    return mask


def dense_mask_for_context(
    part: mx.array,
    pos_start: Any,
    *,
    ratio: int,
    topk: int,
    total_blocks: Optional[int] = None,
) -> mx.array:
    """Dispatch ``dense_mask`` when bitmap fits (<=65,536 blocks) else ``dense_mask_chunked``."""

    cols = int(part.shape[1])
    nb = cols if total_blocks is None else int(total_blocks)
    if total_blocks is None and mask_fits(nb):
        return dense_mask(part, pos_start, ratio=ratio, topk=topk)
    return dense_mask_chunked(part, pos_start, ratio=ratio, topk=topk, total_blocks=nb)


def token_lists(part: mx.array, pos_start: Any, *, ratio: int, topk: int) -> tuple[mx.array, mx.array]:
    """Per-row token ids and validity (the rows-gather lane) from argpartition or top-k output.

    Supports both ``[S, cols]`` (single sequence, returns ``([S, W], [S, W])``)
    and ``[B, S, cols]`` (batched sequences, returns ``([B, S, W], [B, S, W])``).
    """

    if part.ndim == 2:
        rows, blocks = (int(d) for d in part.shape)
        k = min(int(topk), blocks)
        width = k * int(ratio) + int(ratio)
        tg_x = min(_THREADS, max(1, width))
        tgs_x = min((width + tg_x - 1) // tg_x, MAX_METAL_GRID_TGS)
        grid_x = width if width < _THREADS else tgs_x * tg_x
        token_idx, token_ok = _tokens_kernel(int(ratio), int(topk))(
            inputs=[part, _as_scalar_position(pos_start)],
            grid=(grid_x, rows, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(rows, width), (rows, width)],
            output_dtypes=[mx.int32, mx.bool_],
        )
        return token_idx, token_ok
    if part.ndim == 3:
        batch, rows, blocks = (int(d) for d in part.shape)
        k = min(int(topk), blocks)
        width = k * int(ratio) + int(ratio)
        tg_x = min(_THREADS, max(1, width))
        tgs_x = min((width + tg_x - 1) // tg_x, MAX_METAL_GRID_TGS)
        grid_x = width if width < _THREADS else tgs_x * tg_x
        token_idx, token_ok = _tokens_batched_kernel(int(ratio), int(topk))(
            inputs=[part, _as_batch_positions(pos_start, batch)],
            grid=(grid_x, rows, batch),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(batch, rows, width), (batch, rows, width)],
            output_dtypes=[mx.int32, mx.bool_],
        )
        return token_idx, token_ok
    raise ValueError(f"part must be 2D [S, cols] or 3D [B, S, cols], got {tuple(part.shape)}")


def verify_select_dispatch_geometry(
    *,
    batch_size: int,
    rows: int,
    context_tokens: int,
    heads: int = 4,
    head_dim: int = 256,
    ratio: int = 4,
    topk: int = 512,
    n_qsa_layers: int = 10,
    visible_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Pure-arithmetic Metal dispatch geometry & DRAM traffic audit for 4K..1M contexts."""

    b = int(batch_size)
    s = int(rows)
    cap = int(context_tokens)
    r = max(1, int(ratio))
    nb = (cap + r - 1) // r
    vis_toks = cap if visible_tokens is None else min(cap, max(0, int(visible_tokens)))
    vis_blocks = (vis_toks + r - 1) // r
    k = min(int(topk), nb)
    width = k * r + r

    # block_scores
    sc_tg = min(_THREADS, max(1, nb))
    sc_tgs_x = min((nb + sc_tg - 1) // sc_tg, MAX_METAL_GRID_TGS)
    # pooled_block_scores
    ps_total_tgs = (nb + _POOLED_BLOCKS_PER_TG - 1) // _POOLED_BLOCKS_PER_TG
    ps_tgs_x = min(ps_total_tgs, MAX_METAL_GRID_TGS)
    # dense_mask_chunked
    chunk_tokens, _, chunk_words = _mask_chunk_geometry(r)
    dm_chunks = max(1, (nb * r + chunk_tokens - 1) // chunk_tokens)
    dm_tgs_x = min(dm_chunks, MAX_METAL_GRID_TGS)
    # token_lists
    tk_tg = min(_THREADS, max(1, width))
    tk_tgs_x = min((width + tk_tg - 1) // tk_tg, MAX_METAL_GRID_TGS)

    max_tg = max(sc_tgs_x, ps_tgs_x, dm_tgs_x, tk_tgs_x, s, b)

    # Per-round DRAM bytes across all QSA layers (pooled_f32_view + matmul + block_scores vs pooled_block_scores):
    # Stock reads bf16 pooled (2*D), writes fp32 pooled_t (4*D), reads fp32 pooled_t (4*D),
    # writes raw fp32 (4*S*H), reads raw fp32 (4*S*H), writes masked fp32 (4*S) per block.
    stock_bytes_per_block = 2 * head_dim + 4 * head_dim + 4 * head_dim + 8 * s * heads + 4 * s
    stock_total_bytes = b * n_qsa_layers * nb * stock_bytes_per_block

    # Fused reads bf16 pooled (2*D) ONLY for visible blocks, writes masked fp32 (4*S) for all blocks.
    fused_total_bytes = b * n_qsa_layers * (vis_blocks * (2 * head_dim) + nb * (4 * s))
    bandwidth_reduction_x = (
        float(stock_total_bytes) / float(fused_total_bytes) if fused_total_bytes > 0 else 1.0
    )

    return {
        "batch_size": b,
        "rows": s,
        "context_tokens": cap,
        "blocks": nb,
        "visible_blocks": vis_blocks,
        "block_scores_tgs": (sc_tgs_x, s, b),
        "pooled_block_scores_tgs": (ps_tgs_x, b, 1),
        "dense_mask_chunked_tgs": (dm_tgs_x, s, 1),
        "dense_mask_chunk_words": chunk_words,
        "token_lists_tgs": (tk_tgs_x, s, b),
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "stock_dram_bytes_per_round": stock_total_bytes,
        "fused_dram_bytes_per_round": fused_total_bytes,
        "bandwidth_reduction_x": round(bandwidth_reduction_x, 3),
    }


def mask_fits(blocks: int) -> bool:
    """The dense-mask kernel's threadgroup bitmap holds this many blocks."""

    return 0 < int(blocks) <= _MASK_WORDS * 32


def switched_on() -> bool:
    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def serves(indexer: Any, rows: int, blocks: int, *, dense: bool) -> bool:
    """True when ``install`` proved the selection for this indexer and width.

    Called while a compiled verify body is traced, once per QSA layer (the
    caller also requires the compiled step body: the kernels reproduce the
    compiled graph's fused lowering, not the eager kernels).
    """

    if not _STATE["installed"] or int(rows) not in _STATE["rows"]:
        return False
    if _geometry(indexer) != _STATE["geometry"]:
        return False
    return mask_fits(blocks) if dense else int(blocks) > 0


def note_engaged(rows: int, lane: str) -> None:
    """Counts traced selections; the first per (width, lane) leaves one log
    line. The install probe's own traces are not engagements."""

    if _STATE["probing"]:
        return
    from mtplx.kernels import launch_cuts

    launch_cuts.note_width(rows, base=int(rows) == 4)
    _COUNTS["traces"] += 1
    key = (int(rows), lane)
    if key not in _ENGAGED:
        _ENGAGED.add(key)
        print(
            "[mtplx] QSA verify selection engaged in a compiled verify trace at "
            f"{rows} rows ({lane} lane, 2 dispatches around the score GEMM and argpartition)",
            flush=True,
        )


def _geometry(indexer: Any) -> Optional[tuple[int, int, int, int]]:
    try:
        return (
            int(indexer.n_heads),
            int(indexer.head_dim),
            int(indexer.ratio),
            int(indexer.block_topk),
        )
    except (AttributeError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Install: the first-use canary
# ---------------------------------------------------------------------------


class _ProbeBank:
    """The fixed bank's selector surface, over given arrays."""

    fixed_capacity = True

    def __init__(self, pooled: mx.array, raw_keys: mx.array, rows_gather: bool) -> None:
        self.pooled = pooled
        self.raw_keys = raw_keys
        self.fixed_rows_gather = bool(rows_gather)

    def pooled_f32_view(self, nb: int) -> mx.array:
        return mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None][..., :nb]


def _probe_inputs(indexer: Any, rows: int, blocks: int, seed: int, ties: bool):
    key = mx.random.key(seed)
    k1, k2 = mx.random.split(key, 2)
    dim = int(indexer.head_dim)
    pooled = mx.random.normal((1, blocks, dim), key=k1).astype(mx.bfloat16)
    q = mx.random.normal((1, rows, int(indexer.n_heads), dim), key=k2).astype(mx.bfloat16)
    if ties:
        # Blocks whose every head-dot is negative relu-score exactly 0.0; a
        # run of them makes the top-k cut fall inside a tie.
        pooled = mx.concatenate([-mx.abs(pooled[:, : blocks // 2]) , pooled[:, blocks // 2 :]], axis=1)
        q = mx.abs(q)
    raw = mx.zeros((1, blocks * int(indexer.ratio), dim), dtype=mx.bfloat16)
    mx.eval(pooled, q, raw)
    return q, pooled, raw


def _probe_case(indexer: Any, rows: int, blocks: int, position: int, rows_gather: bool, seed: int, ties: bool) -> Optional[str]:
    q, pooled, raw = _probe_inputs(indexer, rows, blocks, seed, ties)
    pos = mx.array(int(position), dtype=mx.int32)

    def selector():
        # A new function object per arm: MLX caches a compiled trace by the
        # function it wraps, and the two arms must be traced separately.
        def run(q, pooled, raw, pos):
            bank = _ProbeBank(pooled, raw, rows_gather)
            out = indexer._select_eager(q, pos, bank, pooled, pos + q.shape[1])
            if isinstance(out, tuple):
                return tuple(out[1:])
            return (out,)

        return run

    from mtplx.compile_state import compiled_step_body

    stock_run, fused_run = selector(), selector()
    _STATE["installed"] = False
    with compiled_step_body():
        stock = mx.compile(stock_run)(q, pooled, raw, pos)
    mx.eval(*stock)
    _STATE["installed"] = True
    try:
        with compiled_step_body():
            fused = mx.compile(fused_run)(q, pooled, raw, pos)
        mx.eval(*fused)
    finally:
        _STATE["installed"] = False
    if len(stock) != len(fused):
        return "the fused selection returned a different lane"
    for want, got in zip(stock, fused):
        if want.shape != got.shape or want.dtype != got.dtype:
            return f"shape or dtype differs: {want.shape} {want.dtype} vs {got.shape} {got.dtype}"
        # Integer and boolean outputs, compared as their stored bytes.
        if not np.array_equal(np.array(want).view(np.uint8), np.array(got).view(np.uint8)):
            return (
                f"{'token lists' if rows_gather else 'dense mask'} differ at {rows} rows, "
                f"{blocks} blocks, position {position}"
            )
    return None


def _match_scores_spelling(indexer: Any) -> Optional[str]:
    """Pick the division and tie-break spellings that equal the stock chain.

    The fused elementwise kernels of a compiled graph build with the fast math
    mode, where a division and a multiply-subtract may lower differently from
    the IEEE spelling. Try the spellings on a score sheet with a wide exponent
    range and keep the first that matches every bit.
    """

    rows, heads, blocks = 8, int(indexer.n_heads), 4096
    key = mx.random.key(7)
    k1, k2 = mx.random.split(key, 2)
    raw = mx.random.normal((1, rows, heads, blocks), key=k1) * mx.exp(
        4.0 * mx.random.normal((1, rows, heads, blocks), key=k2)
    )
    raw = mx.where(mx.arange(blocks) % 97 == 0, mx.array(0.0), raw)
    # Scores small enough that the tie-break term is not lost in their last
    # bit, where a fused multiply-add and a multiply then subtract part ways.
    raw = mx.where(mx.arange(blocks) % 7 == 0, raw * 1e-8, raw)
    pos = mx.array(blocks * int(indexer.ratio) - rows, dtype=mx.int32)
    mx.eval(raw, pos)

    def stock(raw, pos):
        # The divisor is taken inside the trace, as _select_eager takes it: a
        # one-element view of a two-element buffer, which the fused kernel
        # reads from memory. Evaluated outside the trace and captured, it
        # would be written into the fused source with 7 significant digits.
        divisor = indexer._score_divisor()
        qpos = pos + mx.arange(rows, dtype=mx.int32)
        nb_q = (qpos + 1) // indexer.ratio
        blk = mx.arange(blocks, dtype=mx.int32)
        valid = blk[None, :] < nb_q[:, None]
        scores = mx.maximum(raw, 0.0).sum(axis=2) / divisor
        scores = scores[0]
        masked = mx.where(valid, scores, mx.array(-mx.inf, dtype=mx.float32))
        return masked - blk.astype(mx.float32)[None, :] * 1e-12

    want = np.array(mx.compile(stock)(raw, pos)).view(np.uint32)
    for divide in DIVISIONS:
        for fma_tie in (False, True):
            got = block_scores(
                raw, pos, indexer._score_divisor(), ratio=int(indexer.ratio),
                topk=int(indexer.block_topk), divide=divide, fma_tie=fma_tie,
            )
            if np.array_equal(want, np.array(got).view(np.uint32)):
                _STATE["divide"] = divide
                _STATE["fma"] = fma_tie
                return None
    return "no division and tie-break spelling reproduces the stock block scores"


def install(model: Any, *, rows: Iterable[int] = (4,)) -> dict:
    """Prove the selection on this GPU for each width in ``rows``, then enable it.

    ``model`` is the text model; the first QSA layer's indexer supplies the
    geometry. Runs at model build, outside any ``mx.compile`` trace.
    """

    reset_state()
    _COUNTS["installs"] += 1
    widths = tuple(sorted({int(r) for r in rows}))
    report: dict[str, Any] = {"rows": widths}

    def _off(reason: str, *, failure: bool = False) -> dict:
        _STATE["disabled_reason"] = reason
        if failure:
            _COUNTS["probe_failures"] += 1
        print(
            f"[mtplx] QSA verify selection off: {reason}; the stock selector serves",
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
    indexer = None
    for layer in list(getattr(model, "layers", ()) or ()):
        attention = getattr(layer, "self_attn", None)
        candidate = getattr(attention, "indexer", None)
        if candidate is not None:
            indexer = candidate
            break
    if indexer is None:
        return _off("the model has no QSA indexer")
    geometry = _geometry(indexer)
    if geometry is None or geometry[2] < 1 or geometry[3] < 1:
        return _off("unreadable QSA indexer geometry")

    cases = 1
    _COUNTS["probe_cases"] += 1
    try:
        reason = _match_scores_spelling(indexer)
    except Exception as exc:  # a build failure or a refused dispatch
        reason = f"{type(exc).__name__}: {exc}"
    if reason is not None:
        return _off(reason, failure=True)

    _STATE.update(rows=widths, geometry=geometry)
    ratio, topk = geometry[2], geometry[3]
    seed = 20260929
    # Below the top-k (every block kept), just past it, and a long bank; at a
    # block boundary and inside a block; with and without relu ties.
    shapes = (
        (max(8, topk // 2), topk // 2 * ratio - 3, False),
        (topk + 37, (topk + 30) * ratio + 1, True),
        (4 * topk + 64, (4 * topk + 60) * ratio - 1, False),
    )
    for width in widths:
        for blocks, position, ties in shapes:
            for rows_gather in (False, True):
                cases += 1
                _COUNTS["probe_cases"] += 1
                seed += 1
                _STATE["probing"] = True
                try:
                    reason = _probe_case(indexer, width, blocks, position, rows_gather, seed, ties)
                except Exception as exc:  # a build failure or a refused dispatch
                    reason = f"{type(exc).__name__}: {exc}"
                finally:
                    _STATE["probing"] = False
                if reason is not None:
                    _STATE.update(rows=(), geometry=None)
                    return _off(reason, failure=True)

    _STATE.update(installed=True, disabled_reason=None)
    print(
        f"[mtplx] QSA verify selection on: rows={widths}, {cases} probe cases "
        "bit-equal to the compiled stock selector "
        f"(division {DIVISIONS[_STATE['divide']]}, tie-break {'fma' if _STATE['fma'] else 'multiply then subtract'})",
        flush=True,
    )
    report.update(engagement())
    return report


def extend(model: Any, rows: Iterable[int]) -> dict:
    """Prove more widths after ``install`` and add the ones that pass.

    For the copy lane's windows when its compiled route is on.  Each width is
    proved like the installed ones (the whole selection against the compiled
    stock selector, both lanes, three bank shapes).  A width that fails keeps
    the stock selector at that width; the installed widths are never touched.
    """

    asked = tuple(sorted({int(r) for r in rows}))
    report: dict[str, Any] = {"asked": asked, "added": [], "declined": {}}
    if not _STATE["installed"] or _STATE["geometry"] is None:
        report["declined"] = {width: "the selection is not installed" for width in asked}
        return report
    indexer = None
    for layer in list(getattr(model, "layers", ()) or ()):
        candidate = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if candidate is not None:
            indexer = candidate
            break
    ratio, topk = _STATE["geometry"][2], _STATE["geometry"][3]
    shapes = (
        (max(8, topk // 2), topk // 2 * ratio - 3, False),
        (topk + 37, (topk + 30) * ratio + 1, True),
        (4 * topk + 64, (4 * topk + 60) * ratio - 1, False),
    )
    seed = 20261110
    for width in asked:
        if width in _STATE["rows"]:
            continue
        if indexer is None or not MIN_ROWS <= width <= MAX_ROWS:
            report["declined"][width] = f"outside {MIN_ROWS}..{MAX_ROWS}"
            continue
        reason = None
        # The probe's selector asks ``serves`` for this width: count it in while it is proved.
        installed = _STATE["rows"]
        _STATE["rows"] = tuple(sorted((*installed, width)))
        for blocks, position, ties in shapes:
            for rows_gather in (False, True):
                _COUNTS["probe_cases"] += 1
                seed += 1
                _STATE["probing"] = True
                try:
                    reason = _probe_case(indexer, width, blocks, position, rows_gather, seed, ties)
                except Exception as exc:  # a build failure or a refused dispatch
                    reason = f"{type(exc).__name__}: {exc}"
                finally:
                    _STATE["probing"] = False
                    # The probe switches the selection off and on around its two arms and
                    # leaves it off; it was installed when this function began.
                    _STATE["installed"] = True
                if reason is not None:
                    break
            if reason is not None:
                break
        if reason is None:
            report["added"].append(width)
        else:
            _STATE["rows"] = installed
            _COUNTS["probe_failures"] += 1
            report["declined"][width] = reason
    print(
        f"[mtplx] QSA verify selection at more widths: added {report['added']}, "
        f"kept the stock selector for {report['declined']}; rows={_STATE['rows']}",
        flush=True,
    )
    return report


def engagement() -> dict:
    return {
        "installed": bool(_STATE["installed"]),
        "disabled_reason": _STATE["disabled_reason"],
        "rows": tuple(_STATE["rows"]),
        "geometry": _STATE["geometry"],
        "divide": _STATE["divide"],
        "fma": _STATE["fma"],
        "engaged": tuple(sorted(_ENGAGED)),
        **dict(_COUNTS),
    }


def reset_state() -> None:
    _STATE.update(
        installed=False, disabled_reason=None, rows=(), geometry=None, divide=None, fma=None, probing=False
    )
    _ENGAGED.clear()


def reset_for_tests() -> None:
    reset_state()
    for key in _COUNTS:
        _COUNTS[key] = 0


__all__ = [
    "ENV",
    "MAX_METAL_GRID_TGS",
    "MAX_ROWS",
    "MIN_ROWS",
    "block_scores",
    "block_topk_select",
    "dense_mask",
    "dense_mask_chunked",
    "dense_mask_for_context",
    "engagement",
    "extend",
    "install",
    "mask_fits",
    "note_engaged",
    "pooled_block_scores",
    "reset_for_tests",
    "reset_state",
    "serves",
    "switched_on",
    "token_lists",
    "verify_select_dispatch_geometry",
]


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    # The selection at the copy lane's widths. Its proof is ``extend``'s own,
    # per width, on the model's indexer at install; this name is only the switch.
    launch_cuts.register(
        "qsa_select_widths",
        "A",
        "QSA verify selection at the copy lane's widths (two launches around the score product and the sort instead of the stock chain)",
        lambda: None,
    )


_register_cuts()
