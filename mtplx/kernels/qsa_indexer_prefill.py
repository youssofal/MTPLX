"""Large-query prefill backend for the Qwen sparse-attention indexer.

The decode-oriented selector in :mod:`qsa_indexer_select` assigns one Metal
threadgroup to one query row and performs the score dot products inside that
threadgroup.  That is an appropriate shape for ``S == 1``, but a large prefill
would make every row load the same pooled-key history independently.

This module uses a two-stage tiled prefill split instead:

1. The production ``B=1,H=4,D=128`` lane uses a Metal 4 TensorOps kernel to
   compute a 16-query by 32-key tile, fuse the per-head ReLU and head reduction,
   and emit only the byte-budgeted float32 ``[C,N]`` score plane.  The kernel
   consumes MLX's runtime-injected strides, so ordinary views do not require a
   hidden contiguous copy. Unsupported shapes and toolchains retain the
   vectorized MLX expression as the oracle.
2. One dedicated Metal threadgroup per score row applies the complete-block
   causal frontier, the load-bearing ``score - block_id * 1e-12`` adjustment,
   exact top-k selection through an adaptive insertion/full-radix hybrid, and
   the requested output epilogue.

There is deliberately no fallback for the exact selector itself.  Only the
score producer has a static production specialization plus the eager-equivalent
MLX fallback; that specialization has two kernels with the same bits, and the
one that reads each query row once for several key tiles serves, on the GPU
class a real-pack window has timed it on or when named
(``MTPLX_QSA_PREFILL_SCORE_KERNEL=reuse``; ``=tile`` keeps the other), once
the process has proven it equal to the other
(``mtplx.kernels.qsa_prefill_probe``, ``score_reuse_stats``, demotion
``qsa_prefill_score_reuse_check_failed``).  The simd selector that serves ``blocks`` mode on tensor-unit
GPUs is a second exact selector: the model's first eager call of a process
proves it equal to the general one on its own scores
(``mtplx.kernels.qsa_indexer_prefill_proof``; nothing in this module
evaluates), and the general one serves if it is not (``simd_topk_stats``,
demotion ``qsa_prefill_simd_selector_check_failed``).  The Python chunk loop is shape-static and is suitable for
enclosure by the existing ``mx.compile`` graph bank.
"""

from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from typing import Literal

import mlx.core as mx

from mtplx.kernels.qsa_indexer_select import (
    _HEADER as _SELECT_HEADER,
)
from mtplx.kernels.qsa_indexer_select import (
    _as_i32_scalar,
    _epilogue,
    _next_power_of_two,
    _require_metal,
    _static_int,
    qsa_indexer_select_nax_available,
)
from mtplx.nax_detect import gpu_architecture as _gpu_architecture

QSAPrefillMode = Literal["blocks", "dense_mask", "row_tokens"]
QSAPrefillScoreProducer = Literal["mpp", "mlx"]

_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16, mx.float32)
_MAX_TOPK = 1024
_MAX_WIDTH = 1024
_MIN_SELECTOR_WIDTH = 256
_RADIX_BINS = 2048
_FINAL_CANDIDATES = 2048
_FINAL_CANDIDATES_WIDE = 1024
_INSERTION_CANDIDATES = 64

# This bounds score-stage planes, not every live allocation in an enclosing
# graph. At N=65,536 the fused MPP producer fits 512 rows; the general H=4 MLX
# producer fits approximately 102 rows (rounded down to 96 for GEMM tiling).
DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES = 128 * 1024 * 1024
PREFILL_ROW_ALIGNMENT = 32
#: Hard Metal hardware limit on threadgroups per grid dimension.
MAX_METAL_GRID_TGS = 65535

__all__ = [
    "DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES",
    "MAX_METAL_GRID_TGS",
    "PREFILL_ROW_ALIGNMENT",
    "qsa_indexer_prefill_blocks_metal",
    "qsa_indexer_prefill_chunk_rows",
    "qsa_indexer_prefill_dense_mask_metal",
    "qsa_indexer_prefill_dispatch_geometry",
    "qsa_indexer_prefill_metal",
    "qsa_indexer_prefill_prepared_scores_mpp_supported",
    "qsa_indexer_prefill_row_tokens_metal",
    "qsa_indexer_prefill_score_chunk_rows",
    "qsa_indexer_prefill_scores",
    "qsa_indexer_prefill_scores_mpp",
    "qsa_indexer_prefill_scores_mpp_reuse",
    "qsa_indexer_prefill_scores_mpp_supported",
    "qsa_indexer_prefill_topk_metal",
]


def qsa_indexer_prefill_dispatch_geometry(
    *,
    rows: int,
    blocks: int,
    simdgroups: int = 8,
    reuse_key_tiles: int = 16,
) -> dict[str, object]:
    """Pure-arithmetic 1M-safe Metal grid & top-k routing audit (zero GPU alloc)."""

    r = max(1, int(rows))
    b = max(1, int(blocks))
    tile_q = (r + 15) // 16
    tile_k = (b + 31) // 32
    tile_tgs = (min(tile_k, MAX_METAL_GRID_TGS), min(tile_q, MAX_METAL_GRID_TGS), 1)
    reuse_rows_per_group = _SCORE_REUSE_QUERIES_PER_SIMDGROUP * int(simdgroups)
    reuse_q = (r + reuse_rows_per_group - 1) // reuse_rows_per_group
    reuse_kg = (tile_k + int(reuse_key_tiles) - 1) // int(reuse_key_tiles)
    reuse_tgs = (min(reuse_kg, MAX_METAL_GRID_TGS), min(reuse_q, MAX_METAL_GRID_TGS), 1)
    max_tg = max(*tile_tgs, *reuse_tgs)
    topk_route = (
        "verify_select_block_topk"
        if b > _KEPT_TOPK_MAX_BLOCKS
        else ("kept" if b >= _KEPT_TOPK_MIN_BLOCKS else "simd")
    )
    return {
        "rows": r,
        "blocks": b,
        "tile_tgs": tile_tgs,
        "reuse_tgs": reuse_tgs,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "topk_route": topk_route,
    }


def qsa_indexer_prefill_chunk_rows(
    rows: int,
    heads: int,
    backing_blocks: int,
    workspace_bytes: int = DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES,
    *,
    row_alignment: int = PREFILL_ROW_ALIGNMENT,
) -> int:
    """Return the vectorized-MLX chunk width under the score-plane budget.

    This compatibility wrapper describes the general fallback, whose live
    score tensors are the ``H`` per-head planes plus one reduced plane.  New
    dispatch code should call :func:`qsa_indexer_prefill_score_chunk_rows`
    with the statically selected producer so the fused MPP lane is not charged
    for intermediates it never materializes.
    """

    return qsa_indexer_prefill_score_chunk_rows(
        rows,
        heads,
        backing_blocks,
        workspace_bytes,
        producer="mlx",
        row_alignment=row_alignment,
    )


def qsa_indexer_prefill_score_chunk_rows(
    rows: int,
    heads: int,
    backing_blocks: int,
    workspace_bytes: int = DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES,
    *,
    producer: QSAPrefillScoreProducer,
    row_alignment: int = PREFILL_ROW_ALIGNMENT,
) -> int:
    """Return a producer-aware static score-chunk width.

    The vectorized expression has a float32 ``[1,C,H,N]`` per-head logits plane
    and a float32 ``[C,N]`` reduced plane.  Counting ``H + 1`` planes is a
    conservative bound for those dominant intermediates.  The production MPP
    kernel emits only the reduced float32 ``[C,N]`` plane, so it is charged one
    plane.  A selected MPP failure is intentionally not allowed to fall back;
    this byte contract therefore cannot under-budget a hidden fallback graph.

    The returned width is rounded *down* for large chunks so alignment can
    never violate the requested byte ceiling.  A single irreducible row is
    allowed to exceed a smaller caller-provided budget.
    """

    query_rows = int(rows)
    query_heads = int(heads)
    blocks = int(backing_blocks)
    budget = int(workspace_bytes)
    alignment = int(row_alignment)
    if producer not in ("mpp", "mlx"):
        raise ValueError(f"unknown score producer {producer!r}")
    if query_rows <= 0:
        raise ValueError(f"rows must be positive, got {query_rows}")
    if query_heads <= 0:
        raise ValueError(f"heads must be positive, got {query_heads}")
    if blocks <= 0:
        raise ValueError(f"backing_blocks must be positive, got {blocks}")
    if budget <= 0:
        raise ValueError(f"workspace_bytes must be positive, got {budget}")
    if alignment <= 0:
        raise ValueError(f"row_alignment must be positive, got {alignment}")

    score_planes = 1 if producer == "mpp" else query_heads + 1
    bytes_per_row = blocks * 4 * score_planes
    chunk = min(query_rows, max(1, budget // bytes_per_row))
    if chunk >= alignment and chunk < query_rows:
        chunk = max(alignment, (chunk // alignment) * alignment)
    return chunk


def qsa_indexer_prefill_scores(
    q_chunk: mx.array,
    pooled_t_float32: mx.array,
    *,
    head_dim: int,
) -> mx.array:
    """Return oracle/fallback float32 indexer scores ``[C,N]`` for one chunk.

    Keep this expression structurally identical to ``QSAIndexer._select_eager``.
    In particular, both operands are float32 before matmul and ReLU is applied
    independently to every head before the head reduction.  The batched matmul
    is what gives a large-S prefill MLX's tiled/NAX cross-query key reuse.
    """

    if q_chunk.ndim != 4 or int(q_chunk.shape[0]) != 1:
        raise ValueError(f"q_chunk must have shape [1,C,H,D], got {q_chunk.shape}")
    dim = int(head_dim)
    if dim <= 0 or int(q_chunk.shape[3]) != dim:
        raise ValueError(
            f"head_dim must match q_chunk.shape[3], got {dim} and {q_chunk.shape[3]}"
        )
    if (
        pooled_t_float32.ndim != 4
        or int(pooled_t_float32.shape[0]) != 1
        or int(pooled_t_float32.shape[1]) != 1
        or int(pooled_t_float32.shape[2]) != dim
        or pooled_t_float32.dtype != mx.float32
    ):
        raise ValueError(
            "pooled_t_float32 must have shape [1,1,D,N] and dtype float32; "
            f"got {pooled_t_float32.shape} and {pooled_t_float32.dtype}"
        )

    per_head = mx.matmul(q_chunk.astype(mx.float32), pooled_t_float32)
    scores = mx.maximum(per_head, 0.0).sum(axis=2) / math.sqrt(dim)
    return scores[0]


def _mpp_score_geometry_supported(
    q_shape: tuple[int, ...],
    pooled_shape: tuple[int, ...],
) -> bool:
    """Pure static hardware-capability gate for the MPP score tile.

    Each 16x32x16 MPP tile processes 4 QSA heads for 4 query rows; arbitrary
    multiples of 4 heads loop over ``heads // 4`` head groups while reusing the
    shared ``[32, head_dim]`` pooled-key threadgroup tile.  ``head_dim`` must
    align to the 16-wide K fragment and fit inside Apple Silicon's 32 KiB
    threadgroup memory budget (``32 * head_dim * 2 <= 32768``, i.e. up to
    ``head_dim == 512``, covering 64, 128, 256, and 512).
    """

    if len(q_shape) != 4 or len(pooled_shape) != 3:
        return False
    if q_shape[0] != 1 or q_shape[1] <= 0:
        return False
    heads = int(q_shape[2])
    head_dim = int(q_shape[3])
    if heads <= 0 or heads % 4 != 0:
        return False
    if head_dim <= 0 or head_dim % 16 != 0 or (32 * head_dim * 2) > 32768:
        return False
    return pooled_shape[0] == 1 and pooled_shape[1] > 0 and pooled_shape[2] == head_dim


def qsa_indexer_prefill_scores_mpp_supported(
    q_chunk: mx.array,
    pooled: mx.array,
) -> bool:
    """Whether the exact production MPP score signature is statically safe."""

    return _mpp_score_signature_supported(
        tuple(int(dim) for dim in q_chunk.shape),
        tuple(int(dim) for dim in pooled.shape),
        q_chunk.dtype,
        pooled.dtype,
    )


def _mpp_score_signature_supported(
    q_shape: tuple[int, ...],
    pooled_shape: tuple[int, ...],
    q_dtype: mx.Dtype,
    pooled_dtype: mx.Dtype,
) -> bool:
    """Shared host/device gate for actual and compile-predicted Q outputs.

    Deliberately do not probe Python-side layout metadata here: it is absent
    from the public MLX array API.  The selected kernel is stride-general and
    fail-closed at dispatch, so this receipt remains truthful for both dense
    arrays and views without inserting a copy.
    """

    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and qsa_indexer_select_nax_available()
        and q_dtype in (mx.float16, mx.bfloat16)
        and pooled_dtype == q_dtype
        and _mpp_score_geometry_supported(
            q_shape,
            pooled_shape,
        )
    )


def qsa_indexer_prefill_prepared_scores_mpp_supported(
    rows: int,
    heads: int,
    head_dim: int,
    q_dtype: mx.Dtype,
    pooled: mx.array,
) -> bool:
    """Predict the MPP lane for the contiguous prepared-Q kernel output.

    ``qsa_indexer_prepare_queries_metal`` creates a dense output with the same
    ``[1,S,H,D]`` shape and dtype as its input.  The compiled graph bank uses
    this helper before tracing so its producer receipt and chunk width are the
    same static decision the prefill backend will make for that output.
    """

    query_rows = int(rows)
    query_heads = int(heads)
    query_dim = int(head_dim)
    q_shape = (1, query_rows, query_heads, query_dim)
    return _mpp_score_signature_supported(
        q_shape,
        tuple(int(dim) for dim in pooled.shape),
        q_dtype,
        pooled.dtype,
    )


_MPP_SCORE_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr uint QSA_SCORE_QUERY_TILE = 16;
constant constexpr uint QSA_SCORE_KEY_TILE = 32;
constant constexpr uint QSA_SCORE_QUERIES_PER_SIMDGROUP = 4;
constant constexpr uint QSA_SCORE_SIMDGROUPS = 4;
constant constexpr uint QSA_SCORE_THREADS = 128;

// Metal 4's 16x32x16 cooperative fragment maps each lane to two rows eight
// apart and four adjacent columns. This is the same proven map used by MLX's
// NAX tiles and mtplx/kernels/sdpa_nax_tile.py.
inline short2 qsa_score_nax_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fragment_row =
        ((qid & 4) | ((short(lane) >> 1) & 3));
    const short fragment_col =
        ((qid & 2) | (short(lane) & 1)) * 4;
    return short2{fragment_col, fragment_row};
}
"""


_MPP_SCORE_SOURCE = r"""
    constexpr uint QSA_SCORE_HEADS = uint(HEADS);
    constexpr uint QSA_SCORE_HEAD_DIM = uint(HEAD_DIM);
    constexpr uint QSA_SCORE_HEAD_GROUPS = QSA_SCORE_HEADS / 4u;
    constexpr uint QSA_SCORE_K_FRAGMENTS = QSA_SCORE_HEAD_DIM / 16u;
    const float QSA_SCORE_SQRT_HEAD_DIM = metal::sqrt(float(QSA_SCORE_HEAD_DIM));

    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const uint rows = q_shape[1];
    const uint blocks = pooled_shape[1];
    const uint query_tiles = (rows + QSA_SCORE_QUERY_TILE - 1u) /
        QSA_SCORE_QUERY_TILE;
    const uint key_tiles = (blocks + QSA_SCORE_KEY_TILE - 1u) /
        QSA_SCORE_KEY_TILE;
    const uint key_tile_stride = threadgroups_per_grid.x;
    const uint query_tile_stride = threadgroups_per_grid.y;

    // Four simdgroups share one [32, HEAD_DIM] pooled-key tile (8 KiB at D=128,
    // 16 KiB at D=256 for fp16/bf16). Each key is fetched once per sixteen
    // output query rows and reused across every 4-head group.
    threadgroup InT pooled_tile[QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
    constexpr uint VECTORS_PER_KEY = QSA_SCORE_HEAD_DIM / 4u;
    constexpr uint TILE_VECTORS = QSA_SCORE_KEY_TILE * VECTORS_PER_KEY;

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> matmul;
    auto left = matmul.get_left_input_cooperative_tensor<InT, InT, float>();
    auto right = matmul.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto accumulator = matmul.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();

    constexpr short ELEMENTS_PER_FRAGMENT = 8;
    constexpr short ELEMENT_COLUMNS = 4;
    constexpr short ELEMENT_ROW_JUMP = 8;
    const short2 coordinate = qsa_score_nax_coord(lane);

    for (uint query_tile = threadgroup_position_in_grid.y;
         query_tile < query_tiles;
         query_tile += query_tile_stride) {
        const uint query0 =
            query_tile * QSA_SCORE_QUERY_TILE +
            simdgroup * QSA_SCORE_QUERIES_PER_SIMDGROUP;
        for (uint key_tile = threadgroup_position_in_grid.x;
             key_tile < key_tiles;
             key_tile += key_tile_stride) {
            const uint block0 = key_tile * QSA_SCORE_KEY_TILE;
            for (uint item = tid; item < TILE_VECTORS; item += QSA_SCORE_THREADS) {
                const uint key_local = item / VECTORS_PER_KEY;
                const uint dim4 = item - key_local * VECTORS_PER_KEY;
                const uint block = block0 + key_local;
                vec<InT, 4> values = vec<InT, 4>(InT(0));
                if (block < blocks) {
                    const int64_t source =
                        int64_t(block) * pooled_strides[1] +
                        int64_t(dim4 * 4u) * pooled_strides[2];
                    // Source layout is intentionally not guessed on the host.  MLX
                    // injects the real strides for this invocation; scalar gathers
                    // also avoid imposing an unobservable vec4 base-alignment
                    // contract on sliced/as_strided views.  Contiguous lanes remain
                    // adjacent and can still be coalesced by the compiler/hardware.
                    for (uint elem = 0u; elem < 4u; ++elem) {
                        values[elem] = pooled[
                            source + int64_t(elem) * pooled_strides[2]];
                    }
                }
                const uint destination =
                    key_local * QSA_SCORE_HEAD_DIM + dim4 * 4u;
                for (uint elem = 0u; elem < 4u; ++elem) {
                    pooled_tile[destination + elem] = values[elem];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float group_acc[2][ELEMENT_COLUMNS];
            for (short key_half = 0; key_half < 2; ++key_half) {
                for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                    group_acc[key_half][elem] = 0.0f;
                }
            }

            // A's sixteen rows are head-major [h0:q0..q3, h1:q0..q3, ...] within each
            // 4-head group.  This layout makes lane^16 pair the h0/h2 carrier with
            // h1/h3 for the same query and output columns after the TensorOp completes.
            for (uint head_group = 0u; head_group < QSA_SCORE_HEAD_GROUPS; ++head_group) {
                for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                    accumulator[item] = 0.0f;
                }
                for (uint k_frag = 0u;
                     k_frag < QSA_SCORE_K_FRAGMENTS;
                     ++k_frag) {
                    for (short row_part = 0; row_part < 2; ++row_part) {
                        const uint matrix_row =
                            uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                        const uint head_local =
                            matrix_row / QSA_SCORE_QUERIES_PER_SIMDGROUP;
                        const uint head = head_group * 4u + head_local;
                        const uint query_local =
                            matrix_row - head_local * QSA_SCORE_QUERIES_PER_SIMDGROUP;
                        const uint query = query0 + query_local;
                        vec<InT, 4> values = vec<InT, 4>(InT(0));
                        if (query < rows) {
                            const int64_t source =
                                int64_t(query) * q_strides[1] +
                                int64_t(head) * q_strides[2] +
                                int64_t(k_frag * 16u + uint(coordinate.x)) *
                                    q_strides[3];
                            for (uint elem = 0u; elem < 4u; ++elem) {
                                values[elem] = q[
                                    source + int64_t(elem) * q_strides[3]];
                            }
                        }
                        for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                            left[row_part * ELEMENT_COLUMNS + elem] = values[elem];
                        }
                    }

                    for (short key_half = 0; key_half < 2; ++key_half) {
                        for (short row_part = 0; row_part < 2; ++row_part) {
                            const uint key_local = uint(
                                key_half * 16 + coordinate.y +
                                row_part * ELEMENT_ROW_JUMP);
                            const uint source =
                                key_local * QSA_SCORE_HEAD_DIM +
                                k_frag * 16u + uint(coordinate.x);
                            const threadgroup vec<InT, 4>* source4 =
                                reinterpret_cast<const threadgroup vec<InT, 4>*>(
                                    pooled_tile + source);
                            const vec<InT, 4> values = source4[0];
                            for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                                right[
                                    key_half * ELEMENTS_PER_FRAGMENT +
                                    row_part * ELEMENT_COLUMNS + elem] = values[elem];
                            }
                        }
                    }
                    matmul.run(left, right, accumulator);
                }

                // For a lane with bit 4 clear, row_part 0 carries h0 and row_part 1
                // carries h2. lane^16 carries h1 and h3 for exactly the same query and
                // four output columns. Apply ReLU before the strictly h0,h1,h2,h3-ordered
                // float32 sum, matching the eager expression's reduction contract.
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        const float head0_or_1 = metal::max(
                            accumulator[key_half * ELEMENTS_PER_FRAGMENT + elem], 0.0f);
                        const float head2_or_3 = metal::max(
                            accumulator[
                                key_half * ELEMENTS_PER_FRAGMENT +
                                ELEMENT_COLUMNS + elem],
                            0.0f);
                        const float paired_head1_or_0 =
                            simd_shuffle_xor(head0_or_1, ushort(16));
                        const float paired_head3_or_2 =
                            simd_shuffle_xor(head2_or_3, ushort(16));
                        if ((lane & 16u) == 0u) {
                            const float group_sum =
                                ((head0_or_1 + paired_head1_or_0) + head2_or_3) +
                                paired_head3_or_2;
                            group_acc[key_half][elem] += group_sum;
                        }
                    }
                }
            }

            if ((lane & 16u) == 0u) {
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        const uint query = query0 + uint(coordinate.y);
                        const uint block =
                            block0 + uint(key_half * 16 + coordinate.x + elem);
                        if (query < rows && block < blocks) {
                            const float head_sum = group_acc[key_half][elem];
                            scores[size_t(query) * size_t(blocks) + size_t(block)] =
                                head_sum / QSA_SCORE_SQRT_HEAD_DIM;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""


@lru_cache(maxsize=1)
def _prefill_mpp_score_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_prefill_mpp_scores_general",
        input_names=["q", "pooled"],
        output_names=["scores"],
        header=_MPP_SCORE_HEADER,
        source=_MPP_SCORE_SOURCE,
        # Both input stride arrays are consumed explicitly.  A hidden
        # contiguous-copy dispatch would defeat graph accounting and key reuse.
        ensure_row_contiguous=False,
    )


def qsa_indexer_prefill_scores_mpp(
    q_chunk: mx.array,
    pooled: mx.array,
) -> mx.array:
    """Emit fused MPP scores for any hardware-supported QSA indexer geometry.

    Unsupported signatures are a caller routing decision.  Once this helper
    is selected, construction and dispatch errors propagate; silently taking
    the oracle would invalidate path and performance receipts.
    """

    if not qsa_indexer_prefill_scores_mpp_supported(q_chunk, pooled):
        raise ValueError("QSA MPP prefill scores called for an unsupported signature")
    kernel = _prefill_mpp_score_kernel()
    rows = int(q_chunk.shape[1])
    heads = int(q_chunk.shape[2])
    head_dim = int(q_chunk.shape[3])
    blocks = int(pooled.shape[1])
    query_tiles = (rows + 15) // 16
    key_tiles = (blocks + 31) // 32
    key_tgs = min(key_tiles, MAX_METAL_GRID_TGS)
    query_tgs = min(query_tiles, MAX_METAL_GRID_TGS)
    (scores,) = kernel(
        inputs=[q_chunk, pooled],
        template=[
            ("InT", q_chunk.dtype),
            ("HEADS", heads),
            ("HEAD_DIM", head_dim),
        ],
        grid=(key_tgs * 128, query_tgs, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.float32],
    )
    return scores


# The score kernel that reads each query row once for several key tiles.
#
# The tile kernel above gives every threadgroup 16 query rows by 32 blocks and
# loads its 16 query rows (16 KiB) for each of them: at 131K of context one
# 1,024-row score chunk launches 65,536 threadgroups and reads 1 GiB of query
# rows, plus 512 MiB of pooled keys, to write 128 MiB of scores.  Here a
# fragment's 16 rows are 16 queries of one head (the tile kernel's are 4 heads
# x 4 queries) and the 4 heads run one after another into the same accumulator
# slot, so a simdgroup covers 16 queries and every lane stores its own scores.
# Each lane keeps its share of its 16 queries x 4 heads x 128 dims in registers
# for ``_SCORE_REUSE_KEY_TILES`` key tiles, and ``_SCORE_REUSE_SIMDGROUPS``
# simdgroups share each staged 32-key tile (8 KiB of threadgroup memory, as
# before): at that 1,024-row chunk, 512 threadgroups read 64 MiB of query rows
# and 64 MiB of keys.  Every score is the same eight 16x32x16 MMA steps on the
# same operands in the same order (the tensor unit's sum for an element does
# not depend on the fragment row it sits in), the same ReLU and the same
# h0, h1, h2, h3 sum: the same bits as the tile kernel (class A).  That is
# proven once per process before it serves (``mtplx.kernels.qsa_prefill_probe``;
# nothing in this module evaluates); until then, after a failed proof, or with
# ``MTPLX_QSA_PREFILL_SCORE_KERNEL=tile``, the tile kernel serves.  It is the
# default on the GPU class a real-pack window has timed it on, the Max: 16 Nov
# 2026, Flash-Next Optimized Speed, a cold 130,047-token prompt reached first
# text in 62.15 s against 63.29 s (2,105 against 2,066 tok/s) with the same
# answer (rows aflash-1116-0827).  Its two constants below were chosen on that
# GPU, so any other class keeps the tile kernel until it has such a row;
# ``=reuse`` serves it there too.
PREFILL_SPLIT_KEYS = 2048
PREFILL_SPLIT_MIN_KV = 16384
_SCORE_REUSE_SIMDGROUPS = 8
_SCORE_REUSE_KEY_TILES = 16  # 16 * 32 * 4 = 2048 keys (PREFILL_SPLIT_KEYS)
_SCORE_REUSE_QUERIES_PER_SIMDGROUP = 16
_SCORE_KERNEL_ENV = "MTPLX_QSA_PREFILL_SCORE_KERNEL"
_SCORE_SPLIT_KEYS_ENV = "MTPLX_QSA_INDEXER_SPLIT_KEYS"
_SCORE_NT_ENV = "MTPLX_QSA_INDEXER_PREFILL_NT"
#: Values of the switch that keep the tile kernel.
_SCORE_KERNEL_TILE = frozenset({"tile", "0", "off", "false", "no"})


def choose_reuse_key_tiles(
    rows: int,
    blocks: int,
    *,
    ratio: int = 4,
    simdgroups: int = _SCORE_REUSE_SIMDGROUPS,
    split_keys: int | None = None,
    gpu_cores: int = 40,
) -> int:
    """Pick reuse ``key_tiles`` (each 32 pooled blocks) capped by ``PREFILL_SPLIT_KEYS=2048``.

    Keeps the tuned ``16`` tiles (= 2,048 tokens at ratio 4) when ``blocks * ratio < 16384``
    or when the grid already saturates GPU cores, and halves to ``8`` or ``4`` on long-context
    prefill chunks whose wave count would otherwise leave cores idle.
    """
    if split_keys is None:
        raw = (os.environ.get(_SCORE_SPLIT_KEYS_ENV) or "").strip()
        try:
            sk = int(raw) if raw else PREFILL_SPLIT_KEYS
        except ValueError:
            sk = PREFILL_SPLIT_KEYS
    else:
        sk = int(split_keys)
    r = max(1, int(ratio))
    max_tiles = max(1, min(_SCORE_REUSE_KEY_TILES, sk // (32 * r))) if sk > 0 else _SCORE_REUSE_KEY_TILES
    if int(blocks) * r < PREFILL_SPLIT_MIN_KV:
        return max_tiles
    q_per_tg = _SCORE_REUSE_QUERIES_PER_SIMDGROUP * max(1, int(simdgroups))
    q_tiles = (max(1, int(rows)) + q_per_tg - 1) // q_per_tg
    k_tiles = (max(1, int(blocks)) + 31) // 32
    target_tgs = max(1, int(gpu_cores)) * 4
    kt = max_tiles
    while kt > 4 and q_tiles * ((k_tiles + kt - 1) // kt) < target_tgs:
        kt //= 2
    return max(1, kt)


def _reuse_nt_enabled(blocks: int) -> bool:
    raw = (os.environ.get(_SCORE_NT_ENV) or "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return int(blocks) * 4 >= PREFILL_SPLIT_MIN_KV


_MPP_SCORE_REUSE_NT_HEADER = """
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSA_REUSE_HAS_NT 1
#endif
#endif

template <typename E>
inline vec<E, 4> qsa_reuse_load4(const device E* ptr, int64_t source, int64_t stride, bool unit_aligned) {
    if (unit_aligned) {
#if defined(QSA_REUSE_NT) && (QSA_REUSE_NT == 1) && defined(QSA_REUSE_HAS_NT)
        const uint2 raw = __builtin_nontemporal_load(reinterpret_cast<const device uint2*>(ptr + source));
        return as_type<vec<E, 4>>(raw);
#else
        return *reinterpret_cast<const device vec<E, 4>*>(ptr + source);
#endif
    }
    vec<E, 4> out;
    for (uint elem = 0u; elem < 4u; ++elem) {
        out[elem] = ptr[source + int64_t(elem) * stride];
    }
    return out;
}
"""

_MPP_SCORE_REUSE_SOURCE = r"""
    constexpr uint QSA_SCORE_HEADS = uint(HEADS);
    constexpr uint QSA_SCORE_HEAD_DIM = uint(HEAD_DIM);
    constexpr uint QSA_SCORE_K_FRAGMENTS = QSA_SCORE_HEAD_DIM / 16u;
    const float QSA_SCORE_SQRT_HEAD_DIM = metal::sqrt(float(QSA_SCORE_HEAD_DIM));

    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const uint rows = q_shape[1];
    const uint blocks = pooled_shape[1];
    constexpr uint QUERY_ROWS_PER_GROUP = QSA_REUSE_SIMDGROUPS * QSA_REUSE_QUERIES;
    const uint query_tiles = (rows + QUERY_ROWS_PER_GROUP - 1u) /
        QUERY_ROWS_PER_GROUP;
    const uint key_tiles = (blocks + QSA_SCORE_KEY_TILE - 1u) /
        QSA_SCORE_KEY_TILE;
    const uint key_groups = (key_tiles + QSA_REUSE_KEY_TILES - 1u) /
        QSA_REUSE_KEY_TILES;
    const uint key_group_stride = threadgroups_per_grid.x;
    const uint query_tile_stride = threadgroups_per_grid.y;

#if QSA_REUSE_DB
    // Double-buffered key tile (2 * 32 * 128 * 2 = 16 KiB) cuts barriers 2 -> 1 per step.
    threadgroup InT pooled_tile[2][QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
    uint tile_par = 0u;
#else
    threadgroup InT pooled_tile[QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
#endif
    const bool q_unit_aligned = (q_strides[3] == 1) && ((q_strides[1] & 3) == 0)
        && ((q_strides[2] & 3) == 0) && ((reinterpret_cast<size_t>(q) & 7u) == 0u);
    const bool p_unit_aligned = (pooled_strides[2] == 1) && ((pooled_strides[1] & 3) == 0)
        && ((reinterpret_cast<size_t>(pooled) & 7u) == 0u);

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> matmul;
    auto left = matmul.get_left_input_cooperative_tensor<InT, InT, float>();
    auto right = matmul.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto accumulator = matmul.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();

    constexpr short ELEMENTS_PER_FRAGMENT = 8;
    constexpr short ELEMENT_COLUMNS = 4;
    constexpr short ELEMENT_ROW_JUMP = 8;
    constexpr uint VECTORS_PER_KEY = QSA_SCORE_HEAD_DIM / 4u;
    constexpr uint TILE_VECTORS = QSA_SCORE_KEY_TILE * VECTORS_PER_KEY;
    constexpr uint THREADS = QSA_REUSE_SIMDGROUPS * 32u;
    const short2 coordinate = qsa_score_nax_coord(lane);

    for (uint query_tile = threadgroup_position_in_grid.y;
         query_tile < query_tiles;
         query_tile += query_tile_stride) {
        const uint query0 =
            query_tile * QUERY_ROWS_PER_GROUP +
            simdgroup * QSA_REUSE_QUERIES;

        // This lane's share of the simdgroup's 16 queries for each head and K
        // step, read once per query_tile: the values the tile kernel loads for
        // the same (query, head, dims) into its left fragment.
        InT q_regs[QSA_SCORE_HEADS][QSA_SCORE_K_FRAGMENTS][2 * ELEMENT_COLUMNS];
        for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
            for (uint k_frag = 0u; k_frag < QSA_SCORE_K_FRAGMENTS; ++k_frag) {
                for (short row_part = 0; row_part < 2; ++row_part) {
                    const uint query = query0 +
                        uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (query < rows) {
                        const int64_t source =
                            int64_t(query) * q_strides[1] +
                            int64_t(head) * q_strides[2] +
                            int64_t(k_frag * 16u + uint(coordinate.x)) *
                                q_strides[3];
                        if (q_unit_aligned) {
                            values = *reinterpret_cast<const device vec<InT, 4>*>(q + source);
                        } else {
                            for (uint elem = 0u; elem < 4u; ++elem) {
                                values[elem] = q[
                                    source + int64_t(elem) * q_strides[3]];
                            }
                        }
                    }
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        q_regs[head][k_frag][row_part * ELEMENT_COLUMNS + elem] =
                            values[elem];
                    }
                }
            }
        }

        for (uint key_group = threadgroup_position_in_grid.x;
             key_group < key_groups;
             key_group += key_group_stride) {
            for (uint step = 0u; step < QSA_REUSE_KEY_TILES; ++step) {
                const uint key_tile = key_group * QSA_REUSE_KEY_TILES + step;
                if (key_tile >= key_tiles) {
                    break;  // the same for every thread of the threadgroup
                }
                const uint block0 = key_tile * QSA_SCORE_KEY_TILE;
#if QSA_REUSE_DB
                threadgroup InT* cur_tile = pooled_tile[tile_par];
#else
                threadgroup InT* cur_tile = pooled_tile;
#endif
                for (uint item = tid; item < TILE_VECTORS; item += THREADS) {
                    const uint key_local = item / VECTORS_PER_KEY;
                    const uint dim4 = item - key_local * VECTORS_PER_KEY;
                    const uint block = block0 + key_local;
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (block < blocks) {
                        const int64_t source =
                            int64_t(block) * pooled_strides[1] +
                            int64_t(dim4 * 4u) * pooled_strides[2];
                        values = qsa_reuse_load4(pooled, source, pooled_strides[2], p_unit_aligned);
                    }
                    const uint destination =
                        key_local * QSA_SCORE_HEAD_DIM + dim4 * 4u;
                    *reinterpret_cast<threadgroup vec<InT, 4>*>(cur_tile + destination) = values;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ReLU of each head's product, added h0, h1, h2, h3 in that order:
                // the tile kernel's epilogue sum, element for element.
                float head_sum[2 * ELEMENTS_PER_FRAGMENT];
                for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        accumulator[item] = 0.0f;
                    }
                    for (uint k_frag = 0u;
                         k_frag < QSA_SCORE_K_FRAGMENTS;
                         ++k_frag) {
                        for (short item = 0; item < 2 * ELEMENT_COLUMNS; ++item) {
                            left[item] = q_regs[head][k_frag][item];
                        }
                        for (short key_half = 0; key_half < 2; ++key_half) {
                            for (short row_part = 0; row_part < 2; ++row_part) {
                                const uint key_local = uint(
                                    key_half * 16 + coordinate.y +
                                    row_part * ELEMENT_ROW_JUMP);
                                const uint source =
                                    key_local * QSA_SCORE_HEAD_DIM +
                                    k_frag * 16u + uint(coordinate.x);
                                const threadgroup vec<InT, 4>* source4 =
                                    reinterpret_cast<const threadgroup vec<InT, 4>*>(
                                        cur_tile + source);
                                const vec<InT, 4> values = source4[0];
                                for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                                    right[
                                        key_half * ELEMENTS_PER_FRAGMENT +
                                        row_part * ELEMENT_COLUMNS + elem] = values[elem];
                                }
                            }
                        }
                        matmul.run(left, right, accumulator);
                    }
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        const float relu = metal::max(accumulator[item], 0.0f);
                        head_sum[item] = head == 0u ? relu : head_sum[item] + relu;
                    }
                }
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short row_part = 0; row_part < 2; ++row_part) {
                        const uint query = query0 +
                            uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                        for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                            const uint block =
                                block0 + uint(key_half * 16 + coordinate.x + elem);
                            if (query < rows && block < blocks) {
                                scores[size_t(query) * size_t(blocks) + size_t(block)] = head_sum[
                                    key_half * ELEMENTS_PER_FRAGMENT +
                                    row_part * ELEMENT_COLUMNS + elem] /
                                    QSA_SCORE_SQRT_HEAD_DIM;
                            }
                        }
                    }
                }
#if QSA_REUSE_DB
                tile_par ^= 1u;
#else
                threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
            }
        }
    }
"""


@lru_cache(maxsize=32)
def _prefill_mpp_score_reuse_kernel(
    simdgroups: int,
    key_tiles: int,
    nt_pooled: bool = False,
    double_buf: bool = True,
):
    nt_tag = "_nt" if nt_pooled else ""
    db_tag = "" if double_buf else "_sb"
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_prefill_mpp_scores_q16_h4d128_s{simdgroups}k{key_tiles}{nt_tag}{db_tag}",
        input_names=["q", "pooled"],
        output_names=["scores"],
        header=(
            _MPP_SCORE_HEADER
            + f"#define QSA_REUSE_NT {1 if nt_pooled else 0}\n"
            + f"#define QSA_REUSE_DB {1 if double_buf else 0}\n"
            + _MPP_SCORE_REUSE_NT_HEADER
            + f"constant constexpr uint QSA_REUSE_SIMDGROUPS = {int(simdgroups)};\n"
            + f"constant constexpr uint QSA_REUSE_KEY_TILES = {int(key_tiles)};\n"
            + f"constant constexpr uint QSA_REUSE_QUERIES = {_SCORE_REUSE_QUERIES_PER_SIMDGROUP};\n"
        ),
        source=_MPP_SCORE_REUSE_SOURCE,
        ensure_row_contiguous=False,
    )


def qsa_indexer_prefill_scores_mpp_reuse(
    q_chunk: mx.array,
    pooled: mx.array,
    *,
    simdgroups: int = _SCORE_REUSE_SIMDGROUPS,
    key_tiles: int | None = None,
) -> mx.array:
    """The tile kernel's scores, each query row read once for ``key_tiles``
    key tiles (same signature contract as :func:`qsa_indexer_prefill_scores_mpp`)."""

    if not qsa_indexer_prefill_scores_mpp_supported(q_chunk, pooled):
        raise ValueError("QSA MPP prefill scores called for an unsupported signature")
    rows = int(q_chunk.shape[1])
    heads = int(q_chunk.shape[2])
    head_dim = int(q_chunk.shape[3])
    blocks = int(pooled.shape[1])
    eff_kt = (
        choose_reuse_key_tiles(rows, blocks, simdgroups=int(simdgroups))
        if key_tiles is None
        else int(key_tiles)
    )
    kernel = _prefill_mpp_score_reuse_kernel(
        int(simdgroups),
        eff_kt,
        _reuse_nt_enabled(blocks),
        head_dim <= 128,
    )
    query_rows_per_group = _SCORE_REUSE_QUERIES_PER_SIMDGROUP * int(simdgroups)
    query_tiles = (rows + query_rows_per_group - 1) // query_rows_per_group
    key_groups = ((blocks + 31) // 32 + eff_kt - 1) // eff_kt
    threads = 32 * int(simdgroups)
    key_group_tgs = min(key_groups, MAX_METAL_GRID_TGS)
    query_tgs = min(query_tiles, MAX_METAL_GRID_TGS)
    (scores,) = kernel(
        inputs=[q_chunk, pooled],
        template=[
            ("InT", q_chunk.dtype),
            ("HEADS", heads),
            ("HEAD_DIM", head_dim),
        ],
        grid=(key_group_tgs * threads, query_tgs, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.float32],
    )
    return scores


#: The reuse kernel's first-use proof (mtplx.kernels.qsa_prefill_probe): None
#: until it has been compared with the tile kernel, then True or False for the
#: process.  Calls are counted when the graph is built (a compiled graph that
#: replays counts once).
_SCORE_REUSE_STATE: dict[str, bool | None] = {"passed": None}
_SCORE_REUSE_STATS = {
    "reuse_calls": 0,
    "tile_calls": 0,
    "reuse_checks": 0,
    "reuse_check_failures": 0,
    "reuse_unchecked_calls": 0,
}


@lru_cache(maxsize=1)
def _score_reuse_timed_here() -> bool:
    """Is this the GPU class the reuse kernel has a real-pack row on (the Max, ``s``)?"""

    architecture = _gpu_architecture()
    return isinstance(architecture, str) and architecture.strip().lower().endswith("s")


def score_reuse_requested() -> bool:
    """Whether the reuse kernel is asked to serve: where it was timed, or when
    ``MTPLX_QSA_PREFILL_SCORE_KERNEL=reuse`` names it.  ``tile`` (or an off
    value) keeps the tile kernel and skips the proof."""

    value = (os.environ.get(_SCORE_KERNEL_ENV) or "").strip().lower()
    if value in _SCORE_KERNEL_TILE:
        return False
    return value == "reuse" or _score_reuse_timed_here()


def score_reuse_proven() -> bool | None:
    return _SCORE_REUSE_STATE["passed"]


def score_reuse_stats() -> dict:
    """Score chunks each kernel served, the reuse kernel's proofs, and the
    chunks the tile kernel served before any proof (``reuse_unchecked_calls``)."""

    return dict(_SCORE_REUSE_STATS)


def note_score_reuse_proof(passed: bool, detail: str) -> None:
    """Record the reuse kernel's first-use proof; a failure keeps the tile
    kernel for the process, printed once and counted as a demotion."""

    _SCORE_REUSE_STATE["passed"] = bool(passed)
    _SCORE_REUSE_STATS["reuse_checks"] += 1
    if passed:
        print(f"[qsa-prefill-scores] reuse score kernel on: {detail}", file=sys.stderr, flush=True)
        return
    _SCORE_REUSE_STATS["reuse_check_failures"] += 1
    print(
        f"[qsa-prefill-scores] reuse score kernel off: {detail}; the tile kernel serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("qsa_prefill_score_reuse_check_failed", detail)


def _mpp_scores(q_chunk: mx.array, pooled: mx.array) -> mx.array:
    """The production score producer: the reuse kernel once proven, else the
    tile kernel."""

    reuse_shape_ok = (
        q_chunk is None
        or (int(q_chunk.shape[2]) == 4 and int(q_chunk.shape[3]) == 128)
    )
    if score_reuse_requested() and reuse_shape_ok:
        passed = _SCORE_REUSE_STATE["passed"]
        if passed is True:
            _SCORE_REUSE_STATS["reuse_calls"] += 1
            return qsa_indexer_prefill_scores_mpp_reuse(q_chunk, pooled)
        if passed is None:
            _SCORE_REUSE_STATS["reuse_unchecked_calls"] += 1
    _SCORE_REUSE_STATS["tile_calls"] += 1
    return qsa_indexer_prefill_scores_mpp(q_chunk, pooled)


def _validate_topk(
    scores: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    logical_blocks: int | mx.array | None,
    block_topk: int,
    compress_ratio: int,
) -> tuple[int, int, int, int]:
    _require_metal()
    if scores.ndim != 2 or scores.dtype != mx.float32:
        raise TypeError(
            f"scores must be a float32 [rows,blocks] array, got {scores.shape} "
            f"and {scores.dtype}"
        )
    rows, blocks = map(int, scores.shape)
    if rows <= 0 or blocks <= 0:
        raise ValueError(f"score dimensions must be positive, got {scores.shape}")

    topk = int(block_topk)
    ratio = int(compress_ratio)
    if not 1 <= topk <= _MAX_TOPK:
        raise ValueError(f"block_topk must be in [1,{_MAX_TOPK}], got {topk}")
    if ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {ratio}")

    start = _static_int(pos_start)
    total = _static_int(total_tokens)
    logical = blocks if logical_blocks is None else _static_int(logical_blocks)
    if start is not None and start < 0:
        raise ValueError(f"pos_start must be non-negative, got {start}")
    if total is not None and total < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total}")
    if start is not None and total is not None and total < start + rows:
        raise ValueError(
            "total_tokens must include every query row: "
            f"got total_tokens={total}, pos_start={start}, rows={rows}"
        )
    if logical is not None:
        if not 0 <= logical <= blocks:
            raise ValueError(f"logical_blocks must be in [0,{blocks}], got {logical}")
        if total is not None and logical != total // ratio:
            raise ValueError(
                "logical_blocks must equal total_tokens // compress_ratio: "
                f"got logical_blocks={logical}, total={total}, ratio={ratio}"
            )

    width = _next_power_of_two(max(_MIN_SELECTOR_WIDTH, topk))
    if width > _MAX_WIDTH:
        raise ValueError(f"selector width {width} exceeds Metal guard {_MAX_WIDTH}")
    return rows, blocks, topk, width


#: The score plane's width (pooled blocks, context // ratio) is different for
#: every prefill chunk of every prompt.  Baked into the kernel source it made
#: every chunk compile a fresh Metal pipeline: 40 ms for the simd selector and
#: 56 ms for the network one on an M5 Max (2026-09-20, tiny score planes, so
#: all of it is the compiler), with the GPU idle behind the encoder.  A 128K
#: cold prompt at 2,048-row chunks paid it 56 times and every warm agent turn
#: past the sparse crossover paid it on its first forward.  The kernels use
#: the width in two places only, the row stride and a clamp, so it is read at
#: run time from the score plane's own shape: same integer arithmetic, same
#: outputs.
_RUNTIME_BLOCKS_PREAMBLE = """
        const uint BACKING_BLOCKS = uint(scores_shape[1]);
"""


def _topk_static_blocks() -> bool:
    """``MTPLX_QSA_PREFILL_TOPK_STATIC_BLOCKS=1``: bake the block count into
    the selector source again (one compile per distinct count; rollback)."""

    raw = (os.environ.get("MTPLX_QSA_PREFILL_TOPK_STATIC_BLOCKS") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _blocks_constant(static_blocks: int) -> str:
    if static_blocks > 0:
        return f"constant constexpr uint BACKING_BLOCKS = {int(static_blocks)};"
    return "// BACKING_BLOCKS is read from scores_shape at run time."


@lru_cache(maxsize=128)
def _prefill_topk_kernel(
    mode: QSAPrefillMode,
    topk: int,
    ratio: int,
    width: int,
    output_tokens: int,
    static_blocks: int = 0,
):
    output_names, epilogue = _epilogue(mode)
    # Keep total TG bytes <= 32 KiB: 9*width + 4*RADIX_BINS + 8*final_candidates.
    # For width=512: 4.5 + 8 + 16 = 28.5 KiB; for width=1024: 9 + 8 + 8 = 25 KiB.
    final_candidates = _FINAL_CANDIDATES_WIDE if width > 512 else _FINAL_CANDIDATES
    header = (
        _SELECT_HEADER
        + f"""
{_blocks_constant(static_blocks)}
constant constexpr uint TOP_K = {topk};
constant constexpr uint RATIO = {ratio};
constant constexpr uint WIDTH = {width};
constant constexpr uint RADIX_BINS = {_RADIX_BINS};
constant constexpr uint FINAL_CANDIDATES = {final_candidates};
constant constexpr uint INSERTION_CANDIDATES = {_INSERTION_CANDIDATES};
constant constexpr uint RADIX_PASSES = 6;
constant constexpr uint OUTPUT_TOKENS = {output_tokens};
constant constexpr bool ROW_TOKEN_MODE = {str(mode == "row_tokens").lower()};

inline uint qsa_prefill_radix_shift(uint pass) {{
    return pass == 0u ? 53u
        : pass == 1u ? 42u
        : pass == 2u ? 31u
        : pass == 3u ? 20u
        : pass == 4u ? 9u
        : 0u;
}}

inline uint qsa_prefill_radix_bits(uint pass) {{
    return pass < 5u ? 11u : 9u;
}}
"""
    )

    source = (
        ("" if static_blocks > 0 else _RUNTIME_BLOCKS_PREAMBLE)
        + r"""
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_position_in_threadgroup.x;
        const int qpos = pos_start[0] + int(row);
        const int total = total_tokens[0];
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;

        threadgroup float exchange_scores[WIDTH];
        threadgroup uint exchange_indices[WIDTH];
        threadgroup uchar exchange_valid[WIDTH];
        threadgroup atomic_uint radix_histogram[RADIX_BINS];
        threadgroup ulong final_candidate_keys[FINAL_CANDIDATES];
        threadgroup atomic_uint selected_count;
        threadgroup atomic_uint final_candidate_count;
        threadgroup uint final_candidate_total;
        threadgroup ulong radix_prefix;
        threadgroup uint radix_rank;
        threadgroup uint radix_done;
        threadgroup uint radix_final_shift;
        threadgroup uint radix_next_pass;
        threadgroup ulong threshold_key;

        // Find a <=2048-item bucket containing the Kth-largest strict
        // (adjusted-float, block-id) key. Six high-to-low radix digits cover
        // all 64 bits as 11/11/11/11/11/9. Usually the first 11-bit pass is
        // already selective enough; unlike the decode selector, prefill never
        // performs eight unconditional full-row byte scans.
        if (lane == 0) {
            radix_prefix = 0ul;
            radix_rank = k_eff > 0 ? k_eff - 1 : 0;
            radix_done = k_eff > 0 ? 0u : 1u;
            radix_final_shift = 0u;
            radix_next_pass = 0u;
            threshold_key = 0xfffffffffffffffful;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_eff > 0) {
            for (uint pass = 0; pass < RADIX_PASSES; ++pass) {
                if (radix_done == 0u) {
                    for (uint bin = lane; bin < RADIX_BINS; bin += WIDTH) {
                        atomic_store_explicit(
                            &radix_histogram[bin], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint shift = qsa_prefill_radix_shift(pass);
                    const uint bits = qsa_prefill_radix_bits(pass);
                    const uint digit_mask = (1u << bits) - 1u;
                    const ulong prefix = radix_prefix;
                    for (uint block = lane; block < valid_count; block += WIDTH) {
                        const float adjusted =
                            scores[score_base + block] - float(block) * 1.0e-12f;
                        const ulong key = qsa_composite_key(adjusted, block);
                        const bool prefix_matches = pass == 0
                            ? true
                            : (key >> (shift + bits)) == prefix;
                        if (prefix_matches) {
                            const uint digit = uint((key >> shift) & digit_mask);
                            atomic_fetch_add_explicit(
                                &radix_histogram[digit], 1u,
                                memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (lane == 0) {
                        uint rank = radix_rank;
                        uint chosen = 0;
                        uint chosen_count = 0;
                        const int max_digit = int(digit_mask);
                        for (int digit = max_digit; digit >= 0; --digit) {
                            const uint count = atomic_load_explicit(
                                &radix_histogram[uint(digit)],
                                memory_order_relaxed);
                            if (rank < count) {
                                chosen = uint(digit);
                                chosen_count = count;
                                break;
                            }
                            rank -= count;
                        }
                        radix_prefix = (radix_prefix << bits) | ulong(chosen);
                        radix_rank = rank;
                        radix_final_shift = shift;
                        radix_next_pass = pass + 1u;
                        if (chosen_count <= FINAL_CANDIDATES) {
                            radix_done = 1u;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                // All lanes observe radix_done uniformly before the next pass.
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Collect only the final threshold bucket. The adaptive descent
            // guarantees that its cardinality is at most FINAL_CANDIDATES.
            if (lane == 0) {
                atomic_store_explicit(
                    &final_candidate_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong final_prefix = radix_prefix;
            const uint final_shift = radix_final_shift;
            for (uint block = lane; block < valid_count; block += WIDTH) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                const ulong key = qsa_composite_key(adjusted, block);
                if ((key >> final_shift) == final_prefix) {
                    const uint slot = atomic_fetch_add_explicit(
                        &final_candidate_count, 1u, memory_order_relaxed);
                    if (slot < FINAL_CANDIDATES) {
                        final_candidate_keys[slot] = key;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane == 0) {
                final_candidate_total = atomic_load_explicit(
                    &final_candidate_count, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Adaptive prefill selector: use insertion for the common small-row
            // regime and radix work for the long-row regime, chosen directly
            // from the actual threshold-bucket cardinality: insertion
            // is capped at 64 candidates (at most 4096 key comparisons), while
            // a larger bucket finishes the remaining 64-bit radix digits over
            // at most 2048 resident keys. This avoids both an O(2048^2) tail
            // and a padded 2048-key bitonic network's 66 barriers.
            const uint candidate_count = final_candidate_total;
            if (candidate_count <= INSERTION_CANDIDATES) {
                // Composite keys are strict because block_id occupies their
                // low 32 bits, so exactly one candidate has this rank.
                for (uint item = lane; item < candidate_count; item += WIDTH) {
                    const ulong key = final_candidate_keys[item];
                    uint greater_rank = 0u;
                    for (uint other = 0u; other < candidate_count; ++other) {
                        greater_rank +=
                            final_candidate_keys[other] > key ? 1u : 0u;
                    }
                    if (greater_rank == radix_rank) {
                        threshold_key = key;
                    }
                }
            } else {
                // The first phase has already consumed [0, radix_next_pass)
                // and all resident candidates share radix_prefix. Complete
                // every remaining digit using the same 2048-bin histogram,
                // but scan only the bounded candidate array, never the full
                // score row. After pass 5, radix_prefix is the exact unique
                // 64-bit threshold key.
                const uint first_refine_pass = radix_next_pass;
                for (uint pass = 0u; pass < RADIX_PASSES; ++pass) {
                    if (pass >= first_refine_pass) {
                        for (uint bin = lane; bin < RADIX_BINS; bin += WIDTH) {
                            atomic_store_explicit(
                                &radix_histogram[bin], 0u,
                                memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint shift = qsa_prefill_radix_shift(pass);
                        const uint bits = qsa_prefill_radix_bits(pass);
                        const uint digit_mask = (1u << bits) - 1u;
                        const ulong prefix = radix_prefix;
                        for (uint item = lane;
                             item < candidate_count;
                             item += WIDTH) {
                            const ulong key = final_candidate_keys[item];
                            if ((key >> (shift + bits)) == prefix) {
                                const uint digit =
                                    uint((key >> shift) & digit_mask);
                                atomic_fetch_add_explicit(
                                    &radix_histogram[digit], 1u,
                                    memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (lane == 0) {
                            uint rank = radix_rank;
                            uint chosen = 0u;
                            const int max_digit = int(digit_mask);
                            for (int digit = max_digit; digit >= 0; --digit) {
                                const uint count = atomic_load_explicit(
                                    &radix_histogram[uint(digit)],
                                    memory_order_relaxed);
                                if (rank < count) {
                                    chosen = uint(digit);
                                    break;
                                }
                                rank -= count;
                            }
                            radix_prefix =
                                (radix_prefix << bits) | ulong(chosen);
                            radix_rank = rank;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (lane == 0) {
                    threshold_key = radix_prefix;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact the exact winners. Atomic arrival order is canonicalized by
        // the same bitonic output network as the decode-oriented selector.
        exchange_scores[lane] = -INFINITY;
        exchange_indices[lane] = 0xffffffffu;
        exchange_valid[lane] = 0;
        if (lane == 0) {
            atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_eff > 0) {
            const ulong threshold = threshold_key;
            for (uint block = lane; block < valid_count; block += WIDTH) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                if (qsa_composite_key(adjusted, block) >= threshold) {
                    const uint slot = atomic_fetch_add_explicit(
                        &selected_count, 1u, memory_order_relaxed);
                    if (slot < TOP_K) {
                        exchange_scores[slot] = adjusted;
                        exchange_indices[slot] = block;
                        exchange_valid[slot] = 1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_index = exchange_indices[lane];
        bool my_valid = exchange_valid[lane] != 0;
        float my_score = exchange_scores[lane];
        for (uint sequence = 2; sequence <= WIDTH; sequence <<= 1) {
            for (uint stride = sequence >> 1; stride > 0; stride >>= 1) {
                exchange_scores[lane] = my_score;
                exchange_indices[lane] = my_index;
                exchange_valid[lane] = my_valid ? 1 : 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint partner = lane ^ stride;
                const float other_score = exchange_scores[partner];
                const uint other_index = exchange_indices[partner];
                const bool other_valid = exchange_valid[partner] != 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool is_lower = (lane & stride) == 0;
                const float a_score = is_lower ? my_score : other_score;
                const uint a_index = is_lower ? my_index : other_index;
                const bool a_valid = is_lower ? my_valid : other_valid;
                const float b_score = is_lower ? other_score : my_score;
                const uint b_index = is_lower ? other_index : my_index;
                const bool b_valid = is_lower ? other_valid : my_valid;

                const bool lower_wants_before = (lane & sequence) == 0;
                const bool b_before_a = ROW_TOKEN_MODE
                    ? qsa_row_score_before(
                        b_score, b_index, b_valid,
                        a_score, a_index, a_valid)
                    : qsa_index_before(
                        b_index, b_valid, a_index, a_valid);
                const bool a_before_b = ROW_TOKEN_MODE
                    ? qsa_row_score_before(
                        a_score, a_index, a_valid,
                        b_score, b_index, b_valid)
                    : qsa_index_before(
                        a_index, a_valid, b_index, b_valid);
                const bool swap = lower_wants_before ? b_before_a : a_before_b;
                if (swap) {
                    my_score = is_lower ? b_score : a_score;
                    my_index = is_lower ? b_index : a_index;
                    my_valid = is_lower ? b_valid : a_valid;
                }
            }
        }
        """
        + epilogue
    )

    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_prefill_topk_{mode}_"
            + (f"n{static_blocks}" if static_blocks > 0 else "nrt")
            + f"_k{topk}_r{ratio}_w{width}_t{output_tokens}"
        ),
        input_names=["scores", "pos_start", "total_tokens", "logical_blocks"],
        output_names=output_names,
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


_SIMD_TOPK_LANES = 32
#: Once at most this many keys of a row share the threshold's resolved bits the
#: simd selector finds the K-th largest among them directly (one read of the
#: row to gather them) instead of reading the row once more per digit that is
#: left.  One candidate a lane.
_SIMD_TOPK_CANDIDATES = 32
#: Pooled blocks (context / ratio) up to which the simd selector serves
#: ``blocks`` mode. On ordinary score rows its cost is six reads of the row
#: (four digit reads, the gather, the output), so it grows with the row; the
#: network selector reads the row four times behind a fixed cost of barriers,
#: so it keeps the longest rows. On an M5 Max (kernel alone, 2,048 rows of the
#: scorer's shape, microseconds a row, 2026-11-11): 0.27 against 2.66 at 4,096
#: blocks, 1.11 against 2.66 at 16,384, 2.33 against 2.89 at 32,768, 2.61
#: against 3.00 at 36,864, 2.85 against 3.05 at 40,960 and 3.22 against 3.11
#: at 45,056. A row of heavily tied scores resolves all eight digits (nine
#: reads) and is level with the network selector at this limit (3.74 against
#: 3.60), behind it above.
_SIMD_TOPK_MAX_BLOCKS = 36_864
_TOPK_KERNEL_VARIANTS = ("auto", "network", "simd", "kept", "verify_select")

#: The kept-keys selector (``_KEPT_TOPK_SOURCE``): threads a row, composite keys
#: each thread keeps in registers on its one read of the row, and the row lengths
#: it serves. It reads the row once where the simd selector reads it six times and
#: the network one four, so it serves the long rows; below ``_KEPT_TOPK_MIN_BLOCKS``
#: the simd selector's lighter fixed cost wins. Its block bitmap (one bit a block,
#: in threadgroup memory) bounds the row at ``_KEPT_TOPK_MAX_BLOCKS``: 65,536
#: blocks, 262,144 tokens at four tokens a block. Kernel alone on an M5 Max,
#: MLX 0.32.2, 4,096 rows a forward, one layer, interleaved in one process
#: (2026-11-12, ``agents/n4-prefill/receipts/bound2-topk-2.json``), milliseconds:
#: 4,096 blocks 1.19 against the simd selector's 0.88; 8,192 blocks 1.47 against
#: 1.72; 16,384 blocks 2.17 against 4.21; 32,768 blocks 3.75 against 11.96 (the
#: network selector 13.49); 49,152 blocks 5.18 against the network selector's
#: 14.39; 65,536 blocks 9.72 against 16.27. 128 and 512 threads a row lost.
_KEPT_TOPK_THREADS = 256
_KEPT_TOPK_LOCAL = 12
_KEPT_TOPK_MIN_BLOCKS = 8_192
_KEPT_TOPK_MAX_BLOCKS = 65_536

_SIMD_TOPK_SOURCE = r"""
        const uint lane = uint(thread_index_in_simdgroup);
        const uint row = threadgroup_position_in_grid.x;
        const int qpos = pos_start[0] + int(row);
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;
        const size_t out_base = (size_t)row * TOP_K;

        const uint seg_len = (valid_count + LANES - 1u) / LANES;
        const uint seg_start = metal::min(lane * seg_len, valid_count);
        const uint seg_end = metal::min(seg_start + seg_len, valid_count);

        // The keys that still share the threshold's resolved bits, once at
        // most CANDIDATES of the row do.
        threadgroup uint candidates[CANDIDATES];

        uint threshold = 0u;
        uint first_winning_tie = 0u;
        uint ties_before = 0u;
        uint slot = seg_start;
        const bool selective = k_eff > 0u && k_eff < valid_count;
        // Of this lane's keys: how many are above the threshold's resolved
        // bits, and how many share them.  Once all 32 bits are resolved these
        // are the lane's keys greater than, and equal to, the K-th largest.
        uint local_greater = 0u;
        uint local_ties = 0u;
        uint rank = 0u;               // rank 0 = the largest key that shares
        uint resolved = 0u;           // high bits fixed so far
        uint shared = 0u;             // keys of the whole row that share them
        if (selective) {
            rank = k_eff - 1u;
            for (uint pass = 0u; pass < DIGIT_PASSES; ++pass) {
                const uint bits_left = 32u - resolved;
                const uint bits = metal::min(DIGIT_BITS, bits_left);
                const uint shift = bits_left - bits;
                const uint digit_mask = (1u << bits) - 1u;
                uint4 counts[DIGIT_VECS];
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    counts[v] = uint4(0u);
                }
                for (uint block = seg_start; block < seg_end; ++block) {
                    const float adjusted =
                        scores[score_base + block] - float(block) * 1.0e-12f;
                    const uint key = qsa_float_order_key(adjusted);
                    const bool match = resolved == 0u
                        || (key >> bits_left) == (threshold >> bits_left);
                    const uint4 digit = uint4(match
                        ? ((key >> shift) & digit_mask) : 0xffffu);
                    counts[0] += uint4(digit == uint4(0u, 1u, 2u, 3u));
                    counts[1] += uint4(digit == uint4(4u, 5u, 6u, 7u));
                    counts[2] += uint4(digit == uint4(8u, 9u, 10u, 11u));
                    counts[3] += uint4(digit == uint4(12u, 13u, 14u, 15u));
                }
                uint chosen = 0u;
                bool found = false;
                for (int v = int(DIGIT_VECS) - 1; v >= 0; --v) {
                    const uint4 total = simd_sum(counts[v]);
                    for (int e = 3; e >= 0; --e) {
                        const uint count = total[e];
                        if (!found) {
                            if (rank < count) {
                                chosen = uint(v) * 4u + uint(e);
                                shared = count;
                                found = true;
                            } else {
                                rank -= count;
                            }
                        }
                    }
                }
                uint above = 0u;
                uint same = 0u;
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint digit = v * 4u + e;
                        above += digit > chosen ? counts[v][e] : 0u;
                        same = digit == chosen ? counts[v][e] : same;
                    }
                }
                local_greater += above;
                local_ties = same;
                threshold |= chosen << shift;
                resolved += bits;
                if (shared <= CANDIDATES) {
                    break;
                }
            }
        }
        // Few enough keys share the resolved bits: gather them, and find the
        // K-th largest among them instead of reading the row once per digit
        // that is left.  The lanes hand their keys over in threadgroup
        // memory; `shared` is the same in every lane, so they all take this
        // path together.
        const bool gather = selective && resolved < 32u;
        uint gather_base = 0u;
        if (gather) {
            gather_base = simd_prefix_exclusive_sum(local_ties);
            const uint bits_left = 32u - resolved;
            uint held = 0u;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                const uint key = qsa_float_order_key(adjusted);
                // The lanes' counts add up to `shared`, so the bound on the
                // slot never bites; it keeps a write inside the array.
                if ((key >> bits_left) == (threshold >> bits_left)
                    && gather_base + held < CANDIDATES) {
                    candidates[gather_base + held] = key;
                    held += 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gather) {
            // The K-th largest key is the candidate that exactly `rank` of
            // the candidates exceed, equal keys counted with it.
            const uint mine = lane < shared ? candidates[lane] : 0u;
            uint above = 0u;
            uint same = 0u;
            for (uint other = 0u; other < shared; ++other) {
                const uint key = candidates[other];
                above += key > mine ? 1u : 0u;
                same += key == mine ? 1u : 0u;
            }
            const bool kth = lane < shared && above <= rank && rank < above + same;
            threshold = simd_or(kth ? mine : 0u);
            uint mine_greater = 0u;
            uint mine_ties = 0u;
            for (uint index = 0u; index < local_ties; ++index) {
                const uint key = candidates[gather_base + index];
                mine_greater += key > threshold ? 1u : 0u;
                mine_ties += key == threshold ? 1u : 0u;
            }
            local_greater += mine_greater;
            local_ties = mine_ties;
        }
        if (selective) {
            // threshold is the K-th largest 32-bit key.  Ties at it are
            // broken by block id (the larger id ranks higher): the winners
            // among them are the LAST `need` in ascending block order.
            const uint greater = simd_sum(local_greater);
            const uint ties = simd_sum(local_ties);
            const uint need = k_eff - greater;
            first_winning_tie = ties - need;
            ties_before = simd_prefix_exclusive_sum(local_ties);
            const uint my_ties_end = ties_before + local_ties;
            const uint my_first = metal::max(first_winning_tie, ties_before);
            const uint my_tie_winners = my_ties_end > my_first ? my_ties_end - my_first : 0u;
            slot = simd_prefix_exclusive_sum(local_greater + my_tie_winners);
        }
        if (k_eff > 0u) {
            uint tie_index = ties_before;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                bool wins = true;
                if (selective) {
                    const uint key = qsa_float_order_key(adjusted);
                    wins = key > threshold;
                    if (key == threshold) {
                        wins = tie_index >= first_winning_tie;
                        tie_index += 1u;
                    }
                }
                if (wins && slot < TOP_K) {
                    block_ids[out_base + slot] = int(block);
                    block_valid[out_base + slot] = true;
                    adjusted_scores[out_base + slot] = adjusted;
                    slot += 1u;
                }
            }
        }
        for (uint empty = k_eff + lane; empty < TOP_K; empty += LANES) {
            block_ids[out_base + empty] = 0;
            block_valid[out_base + empty] = false;
            adjusted_scores[out_base + empty] = -INFINITY;
        }
"""


_KEPT_TOPK_SOURCE = r"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const uint row = threadgroup_position_in_grid.x;
        const int qpos = pos_start[0] + int(row);
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS) : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;
        const size_t out_base = (size_t)row * TOP_K;

        threadgroup atomic_uint bitmap[BITMAP_WORDS];
        threadgroup uint4 simd_counts[SIMDGROUPS * 4u];
        threadgroup uint simd_totals[SIMDGROUPS];
        threadgroup atomic_uint saturated;
        threadgroup ulong found_key;

        if (k_eff == valid_count) {
            // Every visible block wins: slot = block, ascending.
            for (uint slot = tid; slot < TOP_K; slot += THREADS) {
                const bool ok = slot < valid_count;
                block_ids[out_base + slot] = ok ? int(slot) : 0;
                block_valid[out_base + slot] = ok;
                adjusted_scores[out_base + slot] = ok
                    ? scores[score_base + slot] - float(slot) * 1.0e-12f
                    : -INFINITY;
            }
            return;
        }

        // 1. The one read of the row: every thread keeps the LOCAL largest
        //    composite keys (the adjusted score's order key above the block id)
        //    of the blocks it reads, in registers, largest first.
        ulong top[LOCAL];
        for (uint i = 0u; i < LOCAL; ++i) {
            top[i] = 0ul;
        }
        uint block = tid;
        for (; block + 3u * THREADS < valid_count; block += 4u * THREADS) {
            float values[4];
            for (uint u = 0u; u < 4u; ++u) {
                values[u] = scores[score_base + block + u * THREADS];
            }
            for (uint u = 0u; u < 4u; ++u) {
                const uint b = block + u * THREADS;
                const ulong key = qsa_composite_key(values[u] - float(b) * 1.0e-12f, b);
                if (key > top[LOCAL - 1u]) {
                    top[LOCAL - 1u] = key;
                    for (uint i = LOCAL - 1u; i > 0u; --i) {
                        if (top[i] > top[i - 1u]) {
                            const ulong t = top[i - 1u];
                            top[i - 1u] = top[i];
                            top[i] = t;
                        }
                    }
                }
            }
        }
        for (; block < valid_count; block += THREADS) {
            const ulong key = qsa_composite_key(
                scores[score_base + block] - float(block) * 1.0e-12f, block);
            if (key > top[LOCAL - 1u]) {
                top[LOCAL - 1u] = key;
                for (uint i = LOCAL - 1u; i > 0u; --i) {
                    if (top[i] > top[i - 1u]) {
                        const ulong t = top[i - 1u];
                        top[i - 1u] = top[i];
                        top[i] = t;
                    }
                }
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&saturated, 0u, memory_order_relaxed);
        }

        // 2. The k_eff-th largest of the kept keys, four bits a step: sixteen
        //    register counters a thread (one-hot vector adds), simd sums, one
        //    exchange of the simdgroups' counts through threadgroup memory. It
        //    stops as soon as one kept key carries the resolved bits.
        ulong prefix = 0ul;
        uint rank = k_eff - 1u;
        uint resolved = 0u;
        bool unique = false;
        while (resolved < 64u) {
            const uint shift = 60u - resolved;
            const ulong high_mask = resolved == 0u ? 0ul : (~0ul << (64u - resolved));
            uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u), c3 = uint4(0u);
            for (uint i = 0u; i < LOCAL; ++i) {
                const ulong key = top[i];
                const uint d = (key & high_mask) == prefix
                    ? uint((key >> shift) & 0xful) : 0xffffu;
                c0 += uint4(d == uint4(0u, 1u, 2u, 3u));
                c1 += uint4(d == uint4(4u, 5u, 6u, 7u));
                c2 += uint4(d == uint4(8u, 9u, 10u, 11u));
                c3 += uint4(d == uint4(12u, 13u, 14u, 15u));
            }
            c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                simd_counts[simd * 4u + 0u] = c0;
                simd_counts[simd * 4u + 1u] = c1;
                simd_counts[simd * 4u + 2u] = c2;
                simd_counts[simd * 4u + 3u] = c3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint4 totals[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
            for (uint s = 0u; s < SIMDGROUPS; ++s) {
                for (uint v = 0u; v < 4u; ++v) {
                    totals[v] += simd_counts[s * 4u + v];
                }
            }
            uint chosen = 0u;
            uint count = 0u;
            bool found = false;
            for (int v = 3; v >= 0; --v) {
                for (int e = 3; e >= 0; --e) {
                    const uint n = totals[v][e];
                    if (!found) {
                        if (rank < n) {
                            chosen = uint(v) * 4u + uint(e);
                            count = n;
                            found = true;
                        } else {
                            rank -= n;
                        }
                    }
                }
            }
            prefix |= ulong(chosen) << shift;
            resolved += 4u;
            if (count == 1u) {
                unique = true;
                break;
            }
        }
        if (unique) {
            const ulong mask = resolved >= 64u ? ~0ul : (~0ul << (64u - resolved));
            for (uint i = 0u; i < LOCAL; ++i) {
                if ((top[i] & mask) == prefix) {
                    found_key = top[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong kept_kth = unique ? found_key : prefix;

        // 3. The row holds at least k_eff keys at or above kept_kth (the kept
        //    ones), and the kept keys are every such key of the row unless some
        //    thread kept LOCAL keys that are all at or above it: that thread may
        //    have dropped one.
        if (top[LOCAL - 1u] >= kept_kth) {
            atomic_fetch_add_explicit(&saturated, 1u, memory_order_relaxed);
        }
        const uint words = (valid_count + 31u) >> 5;
        for (uint w = tid; w < words; w += THREADS) {
            atomic_store_explicit(&bitmap[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool kept_all = atomic_load_explicit(&saturated, memory_order_relaxed) == 0u;

        ulong threshold = kept_kth;
        if (!kept_all) {
            // Rare: the exact k_eff-th largest composite key of the whole row,
            // four bits a read, the same counters over every key of the row.
            ulong full = 0ul;
            uint full_rank = k_eff - 1u;
            for (uint done = 0u; done < 64u; done += 4u) {
                const uint shift = 60u - done;
                const ulong high_mask = done == 0u ? 0ul : (~0ul << (64u - done));
                uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u), c3 = uint4(0u);
                for (uint b = tid; b < valid_count; b += THREADS) {
                    const ulong key = qsa_composite_key(
                        scores[score_base + b] - float(b) * 1.0e-12f, b);
                    const uint d = (key & high_mask) == full
                        ? uint((key >> shift) & 0xful) : 0xffffu;
                    c0 += uint4(d == uint4(0u, 1u, 2u, 3u));
                    c1 += uint4(d == uint4(4u, 5u, 6u, 7u));
                    c2 += uint4(d == uint4(8u, 9u, 10u, 11u));
                    c3 += uint4(d == uint4(12u, 13u, 14u, 15u));
                }
                c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    simd_counts[simd * 4u + 0u] = c0;
                    simd_counts[simd * 4u + 1u] = c1;
                    simd_counts[simd * 4u + 2u] = c2;
                    simd_counts[simd * 4u + 3u] = c3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint4 totals[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
                for (uint s = 0u; s < SIMDGROUPS; ++s) {
                    for (uint v = 0u; v < 4u; ++v) {
                        totals[v] += simd_counts[s * 4u + v];
                    }
                }
                uint chosen = 0u;
                bool found = false;
                for (int v = 3; v >= 0; --v) {
                    for (int e = 3; e >= 0; --e) {
                        const uint n = totals[v][e];
                        if (!found) {
                            if (full_rank < n) {
                                chosen = uint(v) * 4u + uint(e);
                                found = true;
                            } else {
                                full_rank -= n;
                            }
                        }
                    }
                }
                full |= ulong(chosen) << shift;
            }
            threshold = full;
        }

        // 4. The winners are the keys at or above the threshold (exactly k_eff:
        //    composite keys are unique), set as bits of a block bitmap; a
        //    winner's slot is the number of winners below its block, so the row
        //    is written in ascending block order.
        if (kept_all) {
            for (uint i = 0u; i < LOCAL; ++i) {
                const ulong key = top[i];
                if (key >= threshold) {
                    const uint b = uint(key & 0xfffffffful);
                    atomic_fetch_or_explicit(
                        &bitmap[b >> 5], 1u << (b & 31u), memory_order_relaxed);
                }
            }
        } else {
            for (uint b = tid; b < valid_count; b += THREADS) {
                const ulong key = qsa_composite_key(
                    scores[score_base + b] - float(b) * 1.0e-12f, b);
                if (key >= threshold) {
                    atomic_fetch_or_explicit(
                        &bitmap[b >> 5], 1u << (b & 31u), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint per = (words + THREADS - 1u) / THREADS;
        const uint w0 = metal::min(tid * per, words);
        const uint w1 = metal::min(w0 + per, words);
        uint mine = 0u;
        for (uint w = w0; w < w1; ++w) {
            mine += popcount(atomic_load_explicit(&bitmap[w], memory_order_relaxed));
        }
        const uint within = simd_prefix_exclusive_sum(mine);
        const uint simd_total = simd_sum(mine);
        if (lane == 0u) {
            simd_totals[simd] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = within;
        for (uint s = 0u; s < simd; ++s) {
            slot += simd_totals[s];
        }
        for (uint w = w0; w < w1; ++w) {
            uint bits = atomic_load_explicit(&bitmap[w], memory_order_relaxed);
            while (bits != 0u) {
                const uint b = (w << 5) + ctz(bits);
                bits &= bits - 1u;
                block_ids[out_base + slot] = int(b);
                block_valid[out_base + slot] = true;
                adjusted_scores[out_base + slot] =
                    scores[score_base + b] - float(b) * 1.0e-12f;
                slot += 1u;
            }
        }
        for (uint s = k_eff + tid; s < TOP_K; s += THREADS) {
            block_ids[out_base + s] = 0;
            block_valid[out_base + s] = false;
            adjusted_scores[out_base + s] = -INFINITY;
        }
"""


def _prefill_topk_variant() -> str:
    raw = (os.environ.get("MTPLX_QSA_PREFILL_TOPK_KERNEL") or "auto").strip().lower()
    return raw if raw in _TOPK_KERNEL_VARIANTS else "auto"


def _simd_topk_applies(
    mode: QSAPrefillMode, blocks: int, kernel: str | None = None
) -> bool:
    """Whether the simd selector serves this call.

    ``blocks`` mode only (the other two outputs keep the network selector:
    ``row_tokens`` is ordered by score, and the dense mask is off the fast
    lane). The 32-lane simdgroup kernel uses pure Metal SIMD ops (no tensor
    units, no threadgroup memory, no barriers, no atomics), so it serves every
    Apple Silicon generation (M1 through M5). Not after a failed first-use proof,
    unless the call or the switch names the simd selector outright. ``kernel``
    names a selector for this one call (the proof runs both).
    """

    variant = kernel if kernel in _TOPK_KERNEL_VARIANTS else _prefill_topk_variant()
    if mode != "blocks" or variant in ("network", "kept"):
        return False
    if variant == "simd":
        return True
    return _SIMD_TOPK_STATE["passed"] is not False and int(blocks) <= _SIMD_TOPK_MAX_BLOCKS


def _kept_topk_applies(
    mode: QSAPrefillMode, blocks: int, kernel: str | None = None
) -> bool:
    """Whether the kept-keys selector serves this call.

    ``blocks`` mode, tensor-unit GPUs (the GPU class it was measured and proven
    on; an M1 to M4 keeps the network selector, as it does for the simd one),
    rows of at most ``_KEPT_TOPK_MAX_BLOCKS`` blocks (its bitmap). Unnamed, it
    serves from ``_KEPT_TOPK_MIN_BLOCKS`` up unless its first-use proof failed;
    named for the call or by ``MTPLX_QSA_PREFILL_TOPK_KERNEL=kept`` it serves any
    row it can hold. Naming another selector keeps it off.
    """

    variant = kernel if kernel in _TOPK_KERNEL_VARIANTS else _prefill_topk_variant()
    if mode != "blocks" or variant in ("network", "simd"):
        return False
    if int(blocks) > _KEPT_TOPK_MAX_BLOCKS or not qsa_indexer_select_nax_available():
        return False
    if variant == "kept":
        return True
    return _KEPT_TOPK_STATE["passed"] is not False and int(blocks) >= _KEPT_TOPK_MIN_BLOCKS


@lru_cache(maxsize=32)
def _prefill_topk_kept_kernel(topk: int, ratio: int, static_blocks: int = 0):
    """Exact top-k of one score row in one read: the kept-keys selector.

    One threadgroup of 256 threads a row; thread ``t`` reads blocks ``t``,
    ``t + 256``, ... (each simdgroup's loads are adjacent), and keeps the twelve
    largest composite keys it saw in registers. The composite key is the one
    every selector here ranks by: the order key of the adjusted score
    (``score - block * 1e-12``) above the block id, so equal adjusted scores go
    to the larger block id.

    * The ``k``-th largest of the 3,072 kept keys is resolved four bits a step
      on register counters and simd sums, as the simd selector resolves a row,
      but over twelve keys a thread instead of the row: no further read of the
      row. Call it ``kept_kth``.
    * The row has at least ``k`` keys at or above ``kept_kth`` (the kept ones),
      and the kept keys are every such key of the row unless a thread kept
      twelve keys that are all at or above it. That thread could have dropped a
      thirteenth. Then, and only then, the row's own ``k``-th largest key is
      resolved by reading the row once a digit, which is exact on any row; on
      a score row the top 512 of tens of thousands of blocks fall about two to
      a thread, and twelve to one thread is about one row in 25,000.
    * The winners (exactly ``k`` keys at or above the threshold, composite keys
      being unique) are set as bits of a block bitmap in threadgroup memory; a
      winner's slot is the number of winners with a smaller block id, from a
      prefix sum of the bitmap's population counts, so the row is written in
      ascending block order, with the adjusted score the other selectors write.

    Same key, same winners, same slots: every output element equals the network
    and simd selectors' on normal, ReLU, tied, constant, inf / -inf / -0.0,
    clustered and strided score planes, rows that see fewer than ``k`` blocks,
    logical rows shorter than the plane, 2,049 to 262,144 tokens
    (``tests/test_qsa_indexer_prefill_kept_topk.py``).
    """

    header = (
        _SELECT_HEADER
        + f"""
{_blocks_constant(static_blocks)}
constant constexpr uint TOP_K = {topk};
constant constexpr uint RATIO = {ratio};
constant constexpr uint THREADS = {_KEPT_TOPK_THREADS};
constant constexpr uint SIMDGROUPS = {_KEPT_TOPK_THREADS // 32};
constant constexpr uint LOCAL = {_KEPT_TOPK_LOCAL};
constant constexpr uint BITMAP_WORDS = {_KEPT_TOPK_MAX_BLOCKS // 32};
"""
    )
    return mx.fast.metal_kernel(
        name=(
            "mtplx_qsa_prefill_topk_blocks_kept_"
            + (f"n{static_blocks}" if static_blocks > 0 else "nrt")
            + f"_k{topk}_r{ratio}"
        ),
        input_names=["scores", "pos_start", "total_tokens", "logical_blocks"],
        output_names=["block_ids", "block_valid", "adjusted_scores"],
        header=header,
        source=(
            ("" if static_blocks > 0 else _RUNTIME_BLOCKS_PREAMBLE) + _KEPT_TOPK_SOURCE
        ),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=128)
def _prefill_topk_simd_kernel(topk: int, ratio: int, static_blocks: int = 0):
    """Exact top-k of one score row on one 32-lane simdgroup.

    The network selector gives a row 512 threads that share one histogram
    through atomics, wait on a threadgroup barrier after every step, and then
    order the winners with a 45-stage bitonic network (90 more barriers). Here
    a row is one simdgroup and the lanes talk through simd reductions: no
    atomic, and one barrier in all (the hand-over below).

    * Every lane owns one contiguous 1/32 of the row.
    * The K-th largest 32-bit score key is resolved four bits a read of the
      row: sixteen register counters per lane (one-hot vector adds, no
      data-dependent index), one ``simd_sum`` per uint4 of counters. From the
      same counters each lane keeps how many of its keys are above the
      resolved bits and how many share them.
    * As soon as at most 32 keys of the row share the resolved bits (after
      four reads on ordinary score rows: sixteen bits), the digits that are
      left are not read off the row. One read gathers those keys into a
      32-entry threadgroup array (each lane's offset is the prefix sum of its
      count), one barrier, and every lane ranks one candidate against the
      others: the K-th largest key is the candidate that ``rank`` of them
      exceed. A row whose keys tie heavily never gets down to 32 and resolves
      all eight digits, as before.
    * Ties at that key are broken by block id exactly as the composite key
      does (the larger id ranks higher): the winners among the ties are the
      LAST ``need`` of them in ascending block order.
    * ``simd_prefix_exclusive_sum`` gives each lane its output offset and its
      first tie index, and the lane writes its winners straight into their
      final slots, so the row is born in ascending block order.

    Same adjusted score, same order key, same winners, same slots: every
    output element equals the network selector's (normal, ReLU, heavy-tie,
    constant and inf / -inf / -0.0 score planes; ties among the gathered
    candidates; rows that see fewer than K blocks; 2,049 to 160,000 tokens).
    """

    header = (
        _SELECT_HEADER
        + f"""
{_blocks_constant(static_blocks)}
constant constexpr uint TOP_K = {topk};
constant constexpr uint RATIO = {ratio};
constant constexpr uint LANES = {_SIMD_TOPK_LANES};
constant constexpr uint DIGIT_BITS = 4;
constant constexpr uint DIGIT_PASSES = 8;
constant constexpr uint DIGIT_VECS = 4;
constant constexpr uint CANDIDATES = {_SIMD_TOPK_CANDIDATES};
"""
    )
    return mx.fast.metal_kernel(
        name=(
            "mtplx_qsa_prefill_topk_blocks_simd_"
            + (f"n{static_blocks}" if static_blocks > 0 else "nrt")
            + f"_k{topk}_r{ratio}"
        ),
        input_names=["scores", "pos_start", "total_tokens", "logical_blocks"],
        output_names=["block_ids", "block_valid", "adjusted_scores"],
        header=header,
        source=(
            ("" if static_blocks > 0 else _RUNTIME_BLOCKS_PREAMBLE) + _SIMD_TOPK_SOURCE
        ),
        ensure_row_contiguous=True,
    )


#: The simd selector's first-use proof (mtplx.kernels.qsa_indexer_prefill_proof
#: runs it; nothing in this module evaluates): None until an eager call has
#: compared it with the network selector, then True or False for the process.
_SIMD_TOPK_STATE: dict[str, bool | None] = {"passed": None}
_SIMD_TOPK_STATS = {
    "simd_calls": 0,
    "simd_checks": 0,
    "simd_check_failures": 0,
    "simd_fallbacks": 0,
    "simd_unchecked_calls": 0,
}


def simd_topk_proven() -> bool | None:
    return _SIMD_TOPK_STATE["passed"]


def simd_topk_stats() -> dict:
    """Calls the simd selector served, its first-use proofs, and the calls the
    network selector served in its place: after a failed proof
    (``simd_fallbacks``) or from inside a compiled trace before any proof
    (``simd_unchecked_calls``)."""

    return dict(_SIMD_TOPK_STATS)


def note_simd_topk_proof(passed: bool, detail: str) -> None:
    """Record the outcome of the first-use proof; a failure switches the simd
    selector off for the process, printed once and counted as a demotion."""

    _SIMD_TOPK_STATE["passed"] = bool(passed)
    _SIMD_TOPK_STATS["simd_checks"] += 1
    if passed:
        print(f"[qsa-prefill-topk] simd selector on: {detail}", file=sys.stderr, flush=True)
        return
    _SIMD_TOPK_STATS["simd_check_failures"] += 1
    print(
        f"[qsa-prefill-topk] simd selector off: {detail}; the network selector serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("qsa_prefill_simd_selector_check_failed", detail)


#: The kept-keys selector's first-use proof, as the simd selector's: None until
#: an eager call has compared it with the network selector, then True or False
#: for the process.
_KEPT_TOPK_STATE: dict[str, bool | None] = {"passed": None}
_KEPT_TOPK_STATS = {
    "kept_calls": 0,
    "kept_checks": 0,
    "kept_check_failures": 0,
    "kept_fallbacks": 0,
    "kept_unchecked_calls": 0,
}


def kept_topk_proven() -> bool | None:
    return _KEPT_TOPK_STATE["passed"]


def kept_topk_stats() -> dict:
    """Calls the kept-keys selector served, its first-use proofs, and the calls
    another selector served in its place: after a failed proof
    (``kept_fallbacks``) or from inside a compiled trace before any proof
    (``kept_unchecked_calls``)."""

    return dict(_KEPT_TOPK_STATS)


def note_kept_topk_proof(passed: bool, detail: str) -> None:
    """Record the outcome of the kept-keys selector's first-use proof; a failure
    switches it off for the process, printed once and counted as a demotion."""

    _KEPT_TOPK_STATE["passed"] = bool(passed)
    _KEPT_TOPK_STATS["kept_checks"] += 1
    if passed:
        print(f"[qsa-prefill-topk] kept-keys selector on: {detail}", file=sys.stderr, flush=True)
        return
    _KEPT_TOPK_STATS["kept_check_failures"] += 1
    print(
        f"[qsa-prefill-topk] kept-keys selector off: {detail}; the simd and network "
        "selectors serve",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("qsa_prefill_kept_selector_check_failed", detail)


_LARGE_TOPK_STATS = {"verify_select_calls": 0}


def large_topk_stats() -> dict[str, int]:
    """Count of >65,536-block prefill top-k calls routed to ``qsa_verify_select``."""

    return dict(_LARGE_TOPK_STATS)


def _large_context_topk_via_verify_select(
    scores: mx.array,
    *,
    pos_scalar: mx.array,
    total_scalar: mx.array,
    logical_scalar: mx.array,
    rows: int,
    blocks: int,
    topk: int,
    ratio: int,
    mode: QSAPrefillMode,
    kernel_output_tokens: int,
):
    """Route >65,536-block prefill selection (262K..1M) through ``qsa_verify_select``.

    The kept-keys bitmap caps at 65,536 blocks (262K tokens at ratio 4); above
    that boundary, hierarchical ``qsa_verify_select.block_topk_select`` avoids
    declining fused sparse prefill or stalling on a 262K-wide single-TG radix
    scan while keeping every Metal dispatch strictly <= 65,535 threadgroups.
    """

    from mtplx.kernels import qsa_verify_select

    _LARGE_TOPK_STATS["verify_select_calls"] += 1
    qpos = (pos_scalar + mx.arange(rows, dtype=mx.int32))[:, None]
    complete = mx.maximum((qpos + 1) // ratio, mx.array(0, dtype=mx.int32))
    logical = mx.minimum(
        mx.maximum(logical_scalar, mx.array(0, dtype=mx.int32)),
        mx.array(blocks, dtype=mx.int32),
    )
    valid_count = mx.minimum(logical, complete)
    block_ids_all = mx.arange(blocks, dtype=mx.int32)[None, :]
    adjusted = scores - block_ids_all.astype(mx.float32) * mx.array(1.0e-12, dtype=mx.float32)
    masked = mx.where(
        block_ids_all < valid_count,
        adjusted,
        mx.array(-mx.inf, dtype=mx.float32),
    )
    top_u32 = qsa_verify_select.block_topk_select(masked, topk)
    top_i32 = top_u32.astype(mx.int32)
    top_valid = top_i32 < valid_count

    if mode == "blocks":
        sentinel = mx.array(blocks + 1, dtype=mx.int32)
        sorted_key = mx.sort(mx.where(top_valid, top_i32, sentinel), axis=-1)
        out_valid = sorted_key < sentinel
        out_ids = mx.where(out_valid, sorted_key, mx.array(0, dtype=mx.int32))
        out_scores = mx.where(
            out_valid,
            mx.take_along_axis(adjusted, out_ids, axis=-1),
            mx.array(-mx.inf, dtype=mx.float32),
        )
        return (out_ids, out_valid, out_scores)

    invalid_u32 = mx.array(0x7FFFFFFF, dtype=mx.uint32)
    safe_top_u32 = mx.where(top_valid, top_u32, invalid_u32)
    if mode == "dense_mask":
        mask_width = blocks * ratio
        mask = qsa_verify_select.dense_mask_chunked(
            safe_top_u32,
            pos_scalar,
            ratio=ratio,
            topk=topk,
            total_blocks=blocks,
        )
        if kernel_output_tokens > mask_width:
            extra = mx.arange(mask_width, kernel_output_tokens, dtype=mx.int32)[None, :]
            tail_ok = (extra >= complete * ratio) & (extra <= qpos) & (extra < total_scalar)
            mask = mx.concatenate([mask, tail_ok[None, None, :, :]], axis=-1)
        elif kernel_output_tokens < mask_width:
            mask = mask[..., :kernel_output_tokens]
        tok_pos = mx.arange(kernel_output_tokens, dtype=mx.int32)[None, None, None, :]
        return mask & (tok_pos < total_scalar)

    token_idx, token_ok = qsa_verify_select.token_lists(
        safe_top_u32,
        pos_scalar,
        ratio=ratio,
        topk=topk,
    )
    token_ok = token_ok & (token_idx < total_scalar)
    token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
    return (token_idx, token_ok)


def qsa_indexer_prefill_topk_metal(
    scores: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    output_total_tokens: int | None = None,
    mode: QSAPrefillMode = "blocks",
    topk_kernel: str | None = None,
):
    """Select exact QSA blocks from an unmasked float32 prefill score plane."""

    if mode not in ("blocks", "dense_mask", "row_tokens"):
        raise ValueError(f"unknown QSA prefill mode {mode!r}")
    rows, blocks, topk, width = _validate_topk(
        scores,
        pos_start=pos_start,
        total_tokens=total_tokens,
        logical_blocks=logical_blocks,
        block_topk=block_topk,
        compress_ratio=compress_ratio,
    )
    ratio = int(compress_ratio)
    kernel_output_tokens = 0
    if mode == "blocks":
        output_shapes = [(rows, topk), (rows, topk), (rows, topk)]
        output_dtypes = [mx.int32, mx.bool_, mx.float32]
    elif mode == "dense_mask":
        static_total = _static_int(total_tokens)
        dense_width = (
            static_total if output_total_tokens is None else int(output_total_tokens)
        )
        if dense_width is None:
            raise ValueError(
                "output_total_tokens is required when total_tokens is a tensor"
            )
        if dense_width < 0:
            raise ValueError(
                f"output_total_tokens must be non-negative, got {dense_width}"
            )
        if static_total is not None and dense_width < static_total:
            raise ValueError(
                f"output_total_tokens={dense_width} is smaller than total={static_total}"
            )
        kernel_output_tokens = dense_width
        output_shapes = [(1, 1, rows, dense_width)]
        output_dtypes = [mx.bool_]
    else:
        token_width = topk * ratio + ratio
        output_shapes = [(rows, token_width), (rows, token_width)]
        output_dtypes = [mx.int32, mx.bool_]

    pos_scalar = _as_i32_scalar(pos_start, "pos_start")
    total_scalar = _as_i32_scalar(total_tokens, "total_tokens")
    logical_scalar = _as_i32_scalar(
        blocks if logical_blocks is None else logical_blocks,
        "logical_blocks",
    )
    static_blocks = blocks if _topk_static_blocks() else 0
    variant = topk_kernel if topk_kernel in _TOPK_KERNEL_VARIANTS else _prefill_topk_variant()
    if variant == "verify_select" or (blocks > _KEPT_TOPK_MAX_BLOCKS and variant == "auto"):
        return _large_context_topk_via_verify_select(
            scores,
            pos_scalar=pos_scalar,
            total_scalar=total_scalar,
            logical_scalar=logical_scalar,
            rows=rows,
            blocks=blocks,
            topk=topk,
            ratio=ratio,
            mode=mode,
            kernel_output_tokens=kernel_output_tokens,
        )
    if _kept_topk_applies(mode, blocks, topk_kernel):
        _KEPT_TOPK_STATS["kept_calls"] += 1
        return tuple(
            _prefill_topk_kept_kernel(topk, ratio, static_blocks)(
                inputs=[scores, pos_scalar, total_scalar, logical_scalar],
                grid=(rows * _KEPT_TOPK_THREADS, 1, 1),
                threadgroup=(_KEPT_TOPK_THREADS, 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
        )
    if (
        mode == "blocks"
        and topk_kernel is None
        and _KEPT_TOPK_STATE["passed"] is False
        and _KEPT_TOPK_MIN_BLOCKS <= blocks <= _KEPT_TOPK_MAX_BLOCKS
    ):
        _KEPT_TOPK_STATS["kept_fallbacks"] += 1
    if _simd_topk_applies(mode, blocks, topk_kernel):
        _SIMD_TOPK_STATS["simd_calls"] += 1
        return tuple(
            _prefill_topk_simd_kernel(topk, ratio, static_blocks)(
                inputs=[scores, pos_scalar, total_scalar, logical_scalar],
                grid=(rows * _SIMD_TOPK_LANES, 1, 1),
                threadgroup=(_SIMD_TOPK_LANES, 1, 1),
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )
        )
    if mode == "blocks" and topk_kernel is None and _SIMD_TOPK_STATE["passed"] is False:
        _SIMD_TOPK_STATS["simd_fallbacks"] += 1
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    tg_cap = int(device_high_register_threadgroup_cap())
    if width > tg_cap:
        if variant == "auto":
            return _large_context_topk_via_verify_select(
                scores,
                pos_scalar=pos_scalar,
                total_scalar=total_scalar,
                logical_scalar=logical_scalar,
                rows=rows,
                blocks=blocks,
                topk=topk,
                ratio=ratio,
                mode=mode,
                kernel_output_tokens=kernel_output_tokens,
            )
        raise ValueError(
            f"selector width {width} exceeds device threadgroup cap {tg_cap}"
        )
    kernel = _prefill_topk_kernel(
        mode,
        topk,
        ratio,
        width,
        kernel_output_tokens,
        static_blocks,
    )
    outputs = kernel(
        inputs=[scores, pos_scalar, total_scalar, logical_scalar],
        grid=(rows * width, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    return outputs[0] if mode == "dense_mask" else tuple(outputs)


def qsa_indexer_prefill_metal(
    q: mx.array,
    pooled: mx.array,
    *,
    pos_start: int | mx.array,
    total_tokens: int | mx.array,
    block_topk: int,
    compress_ratio: int,
    logical_blocks: int | mx.array | None = None,
    output_total_tokens: int | None = None,
    mode: QSAPrefillMode = "blocks",
    score_workspace_bytes: int = DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES,
    topk_kernel: str | None = None,
):
    """Run the producer-selected two-stage backend for a large ``S > 1`` prefill."""

    _require_metal()
    if q.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(f"q must have shape [1,S,H,D], got {q.shape}")
    if pooled.ndim != 3 or int(pooled.shape[0]) != 1:
        raise ValueError(f"pooled must have shape [1,N,D], got {pooled.shape}")
    if q.dtype not in _SUPPORTED_DTYPES or pooled.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "q and pooled must be float16, bfloat16, or float32; "
            f"got {q.dtype} and {pooled.dtype}"
        )
    rows, heads, head_dim = map(int, q.shape[1:])
    blocks, pooled_dim = map(int, pooled.shape[1:])
    if rows <= 1:
        raise ValueError(f"prefill backend requires S > 1, got S={rows}")
    if pooled_dim != head_dim or blocks <= 0:
        raise ValueError(
            f"pooled shape {pooled.shape} is incompatible with head_dim={head_dim}"
        )

    use_mpp_scores = qsa_indexer_prefill_scores_mpp_supported(q, pooled)
    score_producer: QSAPrefillScoreProducer = "mpp" if use_mpp_scores else "mlx"
    chunk_rows = qsa_indexer_prefill_score_chunk_rows(
        rows,
        heads,
        blocks,
        score_workspace_bytes,
        producer=score_producer,
    )
    pooled_t = None
    chunks = []
    for row_start in range(0, rows, chunk_rows):
        row_stop = min(rows, row_start + chunk_rows)
        q_chunk = q[:, row_start:row_stop]
        if use_mpp_scores:
            scores = _mpp_scores(q_chunk, pooled)
        else:
            if pooled_t is None:
                pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None]
            scores = qsa_indexer_prefill_scores(
                q_chunk,
                pooled_t,
                head_dim=head_dim,
            )
        chunks.append(
            qsa_indexer_prefill_topk_metal(
                scores,
                pos_start=pos_start + row_start,
                total_tokens=total_tokens,
                logical_blocks=logical_blocks,
                block_topk=block_topk,
                compress_ratio=compress_ratio,
                output_total_tokens=output_total_tokens,
                mode=mode,
                topk_kernel=topk_kernel,
            )
        )

    if mode == "dense_mask":
        return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
    if len(chunks) == 1:
        return chunks[0]
    return tuple(
        mx.concatenate([chunk[leaf] for chunk in chunks], axis=0)
        for leaf in range(len(chunks[0]))
    )


def qsa_indexer_prefill_blocks_metal(
    q: mx.array,
    pooled: mx.array,
    **kwargs,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return canonical block ids, validity, and adjusted scores ``[S,K]``."""

    return qsa_indexer_prefill_metal(q, pooled, mode="blocks", **kwargs)


def qsa_indexer_prefill_dense_mask_metal(
    q: mx.array,
    pooled: mx.array,
    **kwargs,
) -> mx.array:
    """Return the dense QSA selection mask ``[1,1,S,capacity]``."""

    return qsa_indexer_prefill_metal(q, pooled, mode="dense_mask", **kwargs)


def qsa_indexer_prefill_row_tokens_metal(
    q: mx.array,
    pooled: mx.array,
    **kwargs,
) -> tuple[mx.array, mx.array]:
    """Return fixed-width gathered token ids and validity ``[S,K*r+r]``."""

    return qsa_indexer_prefill_metal(q, pooled, mode="row_tokens", **kwargs)
