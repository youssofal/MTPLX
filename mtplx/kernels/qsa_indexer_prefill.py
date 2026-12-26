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
from mtplx.metal_files import metal_beside
from mtplx.nax_detect import gpu_architecture as _gpu_architecture

_METAL = metal_beside(__file__)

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


_MPP_SCORE_HEADER = _METAL["_MPP_SCORE_HEADER"]


_MPP_SCORE_SOURCE = _METAL["_MPP_SCORE_SOURCE"]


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


_MPP_SCORE_REUSE_NT_HEADER = _METAL["_MPP_SCORE_REUSE_NT_HEADER"]

_MPP_SCORE_REUSE_SOURCE = _METAL["_MPP_SCORE_REUSE_SOURCE"]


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
        + _METAL["_prefill_topk_kernel.source"]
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

_SIMD_TOPK_SOURCE = _METAL["_SIMD_TOPK_SOURCE"]


_KEPT_TOPK_SOURCE = _METAL["_KEPT_TOPK_SOURCE"]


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
