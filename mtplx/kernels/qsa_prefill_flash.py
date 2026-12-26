"""TensorOps block-sparse attention for Qwen4Exp QSA prefill.

This is the attention consumer for the indexer's per-query ``block_ids`` and
``block_valid`` outputs.  It reads the full K/V cache backing arrays in place,
streams only the selected complete four-token blocks, and then includes the
query row's zero-to-three-token visible causal tail.  It never constructs a
dense ``[S, T]`` mask and never gathers a per-row K/V tensor.

The production geometry has an especially useful reuse axis: all twelve query
heads in one GQA group share both a KV head and the indexer's selection.  One
simdgroup therefore owns ``(query row, KV head)`` and treats those heads as the
live rows of a padded M=16 matrix.  Metal 4 MPP ``matmul2d`` computes QK for
all twelve heads over one N=32 token tile, sixteen head dims a step, and a
second ``matmul2d`` with an untransposed right operand computes PV.  Scores,
online-softmax statistics, and the output accumulator remain fp32.  A final
padded tile handles the row's zero-to-three-token causal tail.

Two sources compute that, bit for bit the same (2026-09-18: every output
element equal over fourteen cases, contexts 2,060 to 131,072, both dtypes,
validity holes, ids past the visible blocks, strided views):

* ``_SOURCE`` (default, "direct"): every lane loads its K and V fragment
  elements straight from the cache at the selected token's address, the way
  MLX's own dense tensor-unit attention loads its tiles.  V is read in its
  natural ``[token, dim]`` layout, the query fragments are read once per
  threadgroup instead of once per tile, and there is no threadgroup memory
  and no barrier.  Kernel alone on an M5 Max, 4,096 rows at 65,536 tokens:
  about 7 microseconds per row against 19.6 for the staged source.
* ``_STAGED_SOURCE`` (``MTPLX_QSA_PREFILL_FLASH_KERNEL=staged``): the source
  that shipped through 2.11.3.  Each selected tile is copied into one 16 KiB
  threadgroup allocation, multiplied, then overwritten with V-transpose for
  PV, with three simdgroup barriers a tile.  Kept as the rollback and as the
  reference the parity test compares against.

A third source, ``_SPLIT_SOURCE``, serves by default since 2026-11-11.  It is
the same attention in another order of arithmetic (class C against the two
above, which stay as its reference and its fallback):

* a threadgroup is still one ``(query row, KV head)``, now of two simdgroups,
  each owning one half of the head dimension: half the live output state a
  thread (64 float accumulators, resident in four destination tensors for the
  whole row and rescaled only when a row maximum moved), the two halves'
  partial scores summed through 4 KiB of threadgroup memory;
* products of 32 head dims (QK) and of 16 tokens in two pieces (PV) instead of
  16 and 16: half the product launches a tile;
* every K, V and Q fragment arrives as 8-byte vector loads at 32-bit element
  offsets from one 64-bit base a lane (the direct source loads element by
  element with 64-bit index arithmetic, and that, not the products, is where
  its time goes);
* a probability enters PV as two half-precision pieces whose sum is the float
  value, where the direct source casts it to the K/V dtype once (8 bits of
  mantissa in bf16), so this source is the closer one to a float64 reference.

Kernel alone on an M5 Max, MLX 0.32.2, interleaved with the direct source in
one process (``split-speed-2.jsonl``, 2026-11-11): 2.8 to 3.5 microseconds a
row against 6.1 to 7.7 when neighbouring rows select mostly the same blocks,
4.1 to 6.0 against 8.6 to 10.6 when every row selects at random, contexts
8,192 to 131,072; 0.26% RMS and 0.4% largest difference from the direct
source.  Its first call per dtype is checked against the direct source over
the call's own first rows; a failed check, a kernel that does not build and a
call from inside a compiled step's trace before any check are served by the
direct source and counted (:func:`stats`, demotion
``qsa_prefill_split_check_failed``).  ``MTPLX_QSA_PREFILL_FLASH_KERNEL`` names
``direct`` or ``staged`` to serve one of the older sources instead.

The vector loads need every row to start a multiple of four elements from the
array's first element and the array's first element on an 8-byte address; the
cache backings and a freshly computed Q are whole allocations, which is what
the Attention call passes.  A non-unit feature stride takes element loads.

The entry point deliberately has no fallback.  It covers only B=1, Hq=24,
Hkv=2, D=256, four-token blocks, K=512, fp16/bfloat16 inputs, a host-static
prefill suffix, and a context that has crossed the dense/sparse boundary.
Callers must ask :func:`qsa_prefill_flash_supported` before routing here; a
direct unsupported call raises instead of silently changing the attention
algorithm or allocating a dense fallback.
"""

from __future__ import annotations

import math
import operator
import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.kernels.qsa_indexer_select import qsa_indexer_select_nax_available
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_BATCH = 1
_Q_HEADS = 24
_KV_HEADS = 2
_GQA = 12
_HEAD_DIM = 256
_MAX_CONTEXT = 1_048_576
_COMPRESS_RATIO = 4
_TOP_K_BLOCKS = 512
_M_ROWS = 16
_TILE_BLOCKS = 8
_TOKENS_PER_TILE = _TILE_BLOCKS * _COMPRESS_RATIO
_SIMD_WIDTH = 32
_THREADS = _SIMD_WIDTH
_EXPECTED_SCALE = 0.0625  # 1 / sqrt(256), exactly representable
_SUPPORTED_DTYPES = (mx.float16, mx.bfloat16)

PREFILL_SPLIT_KEYS = 2048
PREFILL_SPLIT_MIN_KV = 16384
PREFILL_SPLIT_MAX_SCRATCH_BYTES = 256 * 1024 * 1024
_SPLIT_KEYS_ENV = "MTPLX_QSA_PREFILL_SPLIT_KEYS"
_PREFILL_NT_ENV = "MTPLX_QSA_PREFILL_NT"

__all__ = [
    "PREFILL_SPLIT_KEYS",
    "PREFILL_SPLIT_MIN_KV",
    "choose_prefill_key_splits",
    "qsa_prefill_flash",
    "qsa_prefill_flash_supported",
]


_HEADER = _METAL["_HEADER"]


_STAGED_SOURCE = _METAL["_STAGED_SOURCE"]


_SOURCE = _METAL["_SOURCE"]


# Third source: the head-dimension split.  Class C against the two above (see
# the module docstring's last section).
_SPLIT_THREADS = 2 * _SIMD_WIDTH

_SPLIT_HEADER = _HEADER + _METAL["_SPLIT_HEADER"]


_SPLIT_SOURCE = _METAL["_SPLIT_SOURCE"]

_PAIR_ENV = "MTPLX_QSA_PREFILL_PAIR"

_PAIR_HEADER = _SPLIT_HEADER + _METAL["_PAIR_HEADER"]

# Paired-query (PAIR=1) 16-row NAX prefill kernel for GQA <= 8 (e.g. 35B GQA=8).
# Packs two consecutive queries (r0, r0+1) into row halves 0..7 and 8..15 of
# one 16x32x32 matmul2d tile and merges their ascending block selections in
# parallel using 64 threads into bit-packed uint32 entries:
#   block_idx (24b) | vis_row0 (3b << 24) | vis_row1 (3b << 27).
_PAIR_SOURCE = _METAL["_PAIR_SOURCE"]

# 2-pass Split-K prefill flash (SPLIT_KEYS=2048 default for KV >= 16,384):
# splits each (row, kv_head)'s selected block tiles across NSPLIT threadgroups
# (64 threads/TG, aligned 16B uint4 loads, double-buffered 1-barrier exchange,
# 64-bit size_t addressing) and merges with a 256-thread coalesced FP32 LSE pass.
_SPLITK_SOURCE = _METAL["_SPLITK_SOURCE"]

_SPLITK_MERGE_SOURCE = _METAL["_SPLITK_MERGE_SOURCE"]


def _on_metal_device() -> bool:
    """Metal availability is insufficient when MLX currently targets CPU."""

    try:
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _unsupported_reason(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> str | None:
    if not _on_metal_device():
        return "the active MLX device is not an available Metal GPU"
    if not qsa_indexer_select_nax_available():
        return "Metal 4 TensorOps are unavailable on this macOS/GPU generation"
    arrays = (queries, keys, values, block_ids, block_valid)
    if any(not isinstance(array, mx.array) for array in arrays):
        return "all tensor inputs must be MLX arrays"
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return "Q, K, and V must be rank four"
    if block_ids.ndim != 2 or block_valid.ndim != 2:
        return "block ids and validity must be rank two"

    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    if batch != _BATCH:
        return "Q batch size must be 1"
    if rows <= 1:
        return "the prefill kernel requires at least two query rows"
    if head_dim <= 0 or head_dim % 32 != 0 or (32 * head_dim * 2) > 32768:
        return "head_dim must be a multiple of 32 fitting the 32 KiB TG tile budget"

    key_batch, kv_heads, capacity, key_dim = (int(x) for x in keys.shape)
    if key_batch != _BATCH or key_dim != head_dim or kv_heads <= 0:
        return "K must match Q batch/head_dim with positive kv_heads"
    if query_heads <= 0 or query_heads % kv_heads != 0:
        return "query_heads must be a positive multiple of kv_heads"
    gqa = query_heads // kv_heads
    if not (1 <= gqa <= _M_ROWS):
        return f"GQA ratio must fit the M={_M_ROWS} TensorOp tile, got {gqa}"
    if tuple(int(x) for x in values.shape) != tuple(int(x) for x in keys.shape):
        return "V must have the same full-backing shape as K"

    if queries.dtype not in _SUPPORTED_DTYPES:
        return "Q must be float16 or bfloat16"
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return "Q, K, and V dtypes must match"
    if block_ids.dtype != mx.int32 or block_valid.dtype != mx.bool_:
        return "block ids must be int32 and validity must be bool"
    top_k_blocks = int(block_ids.shape[1])
    if top_k_blocks <= 0 or tuple(int(x) for x in block_ids.shape) != (rows, top_k_blocks):
        return "block ids must have shape [S, top_k_blocks] with positive top_k_blocks"
    if tuple(int(x) for x in block_valid.shape) != (rows, top_k_blocks):
        return "block validity shape must match block ids"

    # Tensor scalars would make the host comparisons below synchronize a
    # traced value.  This isolated lane accepts only the static suffix contract
    # used by the current Attention call; future graph wiring needs an explicit
    # dynamic-scalar contract rather than an accidental .item()/int conversion.
    if isinstance(pos_start, mx.array) or isinstance(total_tokens, mx.array):
        return "pos_start and total_tokens must be host integers"
    if isinstance(scale, mx.array):
        return "scale must be a host float"
    if (
        isinstance(pos_start, bool)
        or isinstance(total_tokens, bool)
        or isinstance(compress_ratio, bool)
    ):
        return "pos_start, total_tokens, and compress_ratio cannot be bool"
    try:
        pos_start_i = operator.index(pos_start)
        total_tokens_i = operator.index(total_tokens)
        ratio_i = operator.index(compress_ratio)
    except TypeError:
        return "pos_start, total_tokens, and compress_ratio must be exact host integers"
    if ratio_i <= 0 or 32 % ratio_i != 0:
        return f"compress_ratio must divide the 32-token tile width, got {ratio_i}"
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        return "scale must be a numeric host scalar"
    scale_f = float(scale)

    if pos_start_i < 0 or total_tokens_i <= 0:
        return "positions must describe a non-empty non-negative suffix"
    if pos_start_i + rows != total_tokens_i:
        return "Q must be the suffix ending exactly at total_tokens"
    if total_tokens_i > capacity:
        return "the logical token count exceeds the full K/V backing capacity"
    if total_tokens_i > _MAX_CONTEXT:
        return "the logical token count exceeds the production context limit"
    if total_tokens_i // ratio_i <= top_k_blocks:
        return "the context has not crossed the dense/sparse boundary"
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        return "scale must be finite and positive"
    return None


def qsa_prefill_flash_supported(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> bool:
    """Return whether the parameterized MPP sparse-prefill contract is met."""

    return (
        _unsupported_reason(
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
            compress_ratio=compress_ratio,
        )
        is None
    )


_KERNEL_VARIANTS = ("split", "direct", "staged")
_DEFAULT_VARIANT = "split"

#: First-use bound of the split source against the direct one, on the caller's
#: own first rows: both kernels compute the same attention, the direct one with
#: bf16 probabilities, so they agree to a few parts in a thousand (measured
#: 0.2% RMS and 0.6% largest at 24 heads x 4,096 rows x 65,536 keys).  A wrong
#: tile layout or a miscompiled product is off by the size of the output.
_SPLIT_CHECK_ROWS = 256
_SPLIT_RMS_BOUND = 0.02
_SPLIT_MAX_BOUND = 0.05
_SPLIT_CHECKED: dict[str, bool] = {}
_STATS = {
    "split_calls": 0,
    "splitk_calls": 0,
    "pair_calls": 0,
    "direct_calls": 0,
    "staged_calls": 0,
    "split_checks": 0,
    "split_check_failures": 0,
    "split_fallbacks": 0,
    "split_unchecked_calls": 0,
}


def _prefill_nt_enabled(total_tokens: int) -> bool:
    raw = (os.environ.get(_PREFILL_NT_ENV) or "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return int(total_tokens) >= PREFILL_SPLIT_MIN_KV


def choose_prefill_key_splits(
    rows: int,
    kv_heads: int,
    query_heads: int,
    total_tokens: int,
    top_k_blocks: int,
    *,
    compress_ratio: int = _COMPRESS_RATIO,
    split_keys: int | None = None,
    gpu_cores: int = 40,
    max_scratch_bytes: int = PREFILL_SPLIT_MAX_SCRATCH_BYTES,
) -> int:
    """Choose Split-K partition count for long-context QSA prefill (``KV >= 16,384``).

    Targets at most ``SPLIT_KEYS = 2048`` keys per split (``MTPLX_QSA_PREFILL_SPLIT_KEYS``
    overrides; ``0`` disables), and also splits under-saturated long-context suffix
    chunks (``rows * kv_heads < 4 * gpu_cores``) so all GPU cores stay busy. Always
    clamps FP32 partial scratch strictly ``<= max_scratch_bytes`` (default 256 MiB)
    and ``1 <= n_splits <= 16``.
    """
    if split_keys is None:
        raw = (os.environ.get(_SPLIT_KEYS_ENV) or "").strip().lower()
        if raw in {"0", "off", "false", "no"}:
            return 1
        if raw:
            try:
                sk = int(raw)
            except ValueError:
                sk = PREFILL_SPLIT_KEYS
        else:
            sk = PREFILL_SPLIT_KEYS
    else:
        sk = int(split_keys)
    if sk <= 0 or int(total_tokens) < PREFILL_SPLIT_MIN_KV:
        return 1
    r = int(rows)
    hkv = int(kv_heads)
    hq = int(query_heads)
    sel_tokens = int(top_k_blocks) * int(compress_ratio)
    sel_tiles = (int(top_k_blocks) + _TILE_BLOCKS - 1) // _TILE_BLOCKS
    if r <= 0 or hkv <= 0 or hq <= 0 or sel_tiles < 4:
        return 1
    by_keys = (sel_tokens + sk - 1) // sk
    base_tgs = r * hkv
    target_tgs = max(1, int(gpu_cores)) * 4
    by_occ = (target_tgs + base_tgs - 1) // base_tgs if base_tgs < target_tgs else 1
    want = max(by_keys, by_occ)
    if want <= 1:
        return 1
    # Keep at least 8 32-key tiles (256 keys) per split so merge overhead stays tiny.
    max_by_tiles = max(1, sel_tiles // 8)
    # Scratch = hq * r * ns * (256 + 2) * 4 bytes.
    bytes_per_split = hq * r * (_HEAD_DIM + 2) * 4
    max_by_mem = max(1, int(max_scratch_bytes) // max(1, bytes_per_split))
    ns = min(want, 16, max_by_tiles, max_by_mem)
    return max(1, int(ns))


def pair_enabled() -> bool:
    """Whether ``PAIR=1`` adjacent-query 16-row NAX prefill is enabled (default ON for ``GQA <= 8``)."""
    raw = (os.environ.get(_PAIR_ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}
_SPLIT_LAST_CHECK: dict[str, float] = {}


def stats() -> dict:
    """Calls per source, the split source's first-use checks and every call it
    handed back to the direct source (``split_fallbacks``)."""

    report: dict = dict(_STATS)
    report["split_last_check"] = dict(_SPLIT_LAST_CHECK)
    return report


def _kernel_variant() -> str:
    """Which source serves: the split one unless the switch names another."""

    raw = (os.environ.get("MTPLX_QSA_PREFILL_FLASH_KERNEL") or "").strip().lower()
    return raw if raw in _KERNEL_VARIANTS else _DEFAULT_VARIANT


@lru_cache(maxsize=6)
def _kernel(variant: str = "direct"):
    staged = variant == "staged"
    split = variant == "split"
    pair = variant == "pair"
    if pair:
        name = "mtplx_qsa_prefill_flash_nax_m16_n32_d256_b4_pair"
        header, source = _PAIR_HEADER, _PAIR_SOURCE
    elif split:
        name = "mtplx_qsa_prefill_flash_nax_m16_n32_h24_kv2_d256_b4_k512_split"
        header, source = _SPLIT_HEADER, _SPLIT_SOURCE
    else:
        name = "mtplx_qsa_prefill_flash_nax_m16_n32_general" + (
            "" if staged else "_direct"
        )
        header, source = _HEADER, (_STAGED_SOURCE if staged else _SOURCE)
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "q",
            "k",
            "v",
            "block_ids",
            "block_valid",
            "params",
            "scale",
        ],
        output_names=["out"],
        header=header,
        source=source,
        # Every tensor is indexed with its injected stride array.  In
        # particular, the transposed Q view and full-capacity K/V backing must
        # not acquire hidden contiguous-copy dispatches.
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=4)
def _pair_nt_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_prefill_flash_nax_m16_n32_d256_b4_pair_nt",
        input_names=["q", "k", "v", "block_ids", "block_valid", "params", "scale"],
        output_names=["out"],
        header="#define QSA_PF_NT_KV true\n" + _PAIR_HEADER,
        source=_PAIR_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=4)
def _splitk_kernel(nt_kv: bool = False):
    nt_tag = "_nt" if nt_kv else ""
    hdr = ("#define QSA_PF_NT_KV true\n" if nt_kv else "") + _PAIR_HEADER
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_prefill_flash_nax_splitk_p1{nt_tag}",
        input_names=["q", "k", "v", "block_ids", "block_valid", "params", "scale"],
        output_names=["pacc", "pml"],
        header=hdr,
        source=_SPLITK_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=2)
def _splitk_merge_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_prefill_flash_nax_splitk_merge",
        input_names=["pacc", "pml"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SPLITK_MERGE_SOURCE,
        ensure_row_contiguous=True,
    )


def _launch_splitk(
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
    n_splits,
):
    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    gqa = query_heads // kv_heads
    top_k_blocks = int(block_ids.shape[1])
    ns = int(n_splits)
    params = mx.array([int(pos_start), int(total_tokens), rows], dtype=mx.int32)
    scale_arg = mx.array([float(scale)], dtype=mx.float32)
    nt_kv = _prefill_nt_enabled(int(total_tokens))
    pacc, pml = _splitk_kernel(nt_kv)(
        inputs=[queries, keys, values, block_ids, block_valid, params, scale_arg],
        template=[
            ("T", queries.dtype),
            ("PT", mx.float16),
            ("KV_HEADS", kv_heads),
            ("GQA", gqa),
            ("TOP_K_BLOCKS", top_k_blocks),
            ("NSPLIT", ns),
        ],
        grid=(rows * _SPLIT_THREADS, kv_heads, ns),
        threadgroup=(_SPLIT_THREADS, 1, 1),
        output_shapes=[
            (query_heads, rows, ns, head_dim),
            (query_heads, rows, ns, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _splitk_merge_kernel()(
        inputs=[pacc, pml],
        template=[("OUT_T", queries.dtype), ("NSPLIT", ns)],
        grid=(_HEAD_DIM, query_heads * rows, 1),
        threadgroup=(_HEAD_DIM, 1, 1),
        output_shapes=[(batch, query_heads, rows, head_dim)],
        output_dtypes=[queries.dtype],
    )
    return out


def _launch_pair(
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
):
    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    gqa = query_heads // kv_heads
    top_k_blocks = int(block_ids.shape[1])
    params = mx.array([int(pos_start), int(total_tokens), rows], dtype=mx.int32)
    scale_arg = mx.array([float(scale)], dtype=mx.float32)
    pair_rows = (rows + 1) // 2
    nt_kv = _prefill_nt_enabled(int(total_tokens))
    kern = _pair_nt_kernel() if nt_kv else _kernel("pair")
    (out,) = kern(
        inputs=[
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            params,
            scale_arg,
        ],
        template=[
            ("T", queries.dtype),
            ("PT", mx.float16),
            ("KV_HEADS", kv_heads),
            ("GQA", gqa),
            ("TOP_K_BLOCKS", top_k_blocks),
        ],
        grid=(pair_rows * kv_heads * _SPLIT_THREADS, 1, 1),
        threadgroup=(_SPLIT_THREADS, 1, 1),
        output_shapes=[(batch, query_heads, rows, head_dim)],
        output_dtypes=[queries.dtype],
    )
    return out


def _launch(
    variant,
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
    compress_ratio=_COMPRESS_RATIO,
):
    if variant == "pair":
        return _launch_pair(
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            pos_start=pos_start,
            total_tokens=total_tokens,
            scale=scale,
        )
    batch, query_heads, rows, head_dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    gqa = query_heads // kv_heads
    top_k_blocks = int(block_ids.shape[1])
    ratio = int(compress_ratio)
    params = mx.array([int(pos_start), int(total_tokens), rows], dtype=mx.int32)
    scale_arg = mx.array([float(scale)], dtype=mx.float32)
    split = variant == "split"
    threads = _SPLIT_THREADS if split else _THREADS
    template = [("T", queries.dtype)]
    if split:
        template += [("PT", mx.float16)]
        template += [
            ("KV_HEADS", kv_heads),
            ("GQA", gqa),
            ("TOP_K_BLOCKS", top_k_blocks),
        ]
    else:
        template += [
            ("HEAD_DIM", head_dim),
            ("KV_HEADS", kv_heads),
            ("GQA", gqa),
            ("BLOCK_TOKENS", ratio),
            ("TOP_K_BLOCKS", top_k_blocks),
        ]
    (out,) = _kernel(variant)(
        inputs=[
            queries,
            keys,
            values,
            block_ids,
            block_valid,
            params,
            scale_arg,
        ],
        template=template,
        grid=(rows * kv_heads * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, query_heads, rows, head_dim)],
        output_dtypes=[queries.dtype],
    )
    return out


def _split_fail(key: str, reason: str) -> None:
    _SPLIT_CHECKED[key] = False
    _STATS["split_check_failures"] += 1
    print(
        f"[qsa-prefill-split] off for {key}: {reason}; the direct source serves",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("qsa_prefill_split_check_failed", reason)


def _split_checked(
    queries,
    keys,
    values,
    block_ids,
    block_valid,
    *,
    pos_start,
    total_tokens,
    scale,
    compress_ratio=_COMPRESS_RATIO,
):
    """The split source's output, or None when the direct source must serve.

    The first call per dtype runs the direct source over the call's own first
    rows too and compares; a compile failure, a non-finite value or a
    difference past the bound switches the split source off for the process.
    A call from inside a compiled step's trace, where nothing can be
    evaluated, is served by the direct source until an eager call has checked.
    """

    q_heads = int(queries.shape[1])
    kv_heads = int(keys.shape[1])
    gqa = q_heads // max(1, kv_heads)
    top_k = int(block_ids.shape[1])
    rows = int(queries.shape[2])
    if (
        int(queries.shape[3]) != _HEAD_DIM
        or int(compress_ratio) != _COMPRESS_RATIO
        or not (1 <= gqa <= _M_ROWS)
        or top_k <= 0
    ):
        return None
    n_splits = choose_prefill_key_splits(
        rows,
        kv_heads,
        q_heads,
        int(total_tokens),
        top_k,
        compress_ratio=int(compress_ratio),
    )
    use_splitk = n_splits > 1
    use_pair = (not use_splitk) and pair_enabled() and gqa <= 8 and rows >= 2 and top_k <= _TOP_K_BLOCKS
    sub_variant = "splitk" if use_splitk else ("pair" if use_pair else "split")
    key = f"{queries.dtype}:{sub_variant}:g{gqa}"
    passed = _SPLIT_CHECKED.get(key)
    if passed is False:
        _STATS["split_fallbacks"] += 1
        return None
    arguments = dict(
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if passed is True:
        _STATS["split_calls"] += 1
        if use_splitk:
            _STATS["splitk_calls"] += 1
            return _launch_splitk(
                queries, keys, values, block_ids, block_valid,
                pos_start=pos_start, total_tokens=total_tokens, scale=scale, n_splits=n_splits,
            )
        if use_pair:
            _STATS["pair_calls"] += 1
        return _launch(sub_variant, queries, keys, values, block_ids, block_valid, **arguments)
    try:
        from mtplx.compile_state import in_compiled_step_body

        traced = bool(in_compiled_step_body())
    except Exception:
        traced = False
    if traced:
        _STATS["split_unchecked_calls"] += 1
        return None
    _STATS["split_checks"] += 1
    head = min(rows, _SPLIT_CHECK_ROWS)
    try:
        if use_splitk:
            ours = _launch_splitk(
                queries, keys, values, block_ids, block_valid,
                pos_start=pos_start, total_tokens=total_tokens, scale=scale, n_splits=n_splits,
            )
        else:
            ours = _launch(sub_variant, queries, keys, values, block_ids, block_valid, **arguments)
        reference = _launch(
            "direct",
            queries[:, :, :head],
            keys,
            values,
            block_ids[:head],
            block_valid[:head],
            pos_start=pos_start,
            total_tokens=int(pos_start) + head,
            scale=scale,
            compress_ratio=compress_ratio,
        ).astype(mx.float32)
        delta = ours[:, :, :head].astype(mx.float32) - reference
        finite = mx.all(mx.isfinite(ours))
        rms = mx.sqrt(mx.mean(delta * delta))
        reference_rms = mx.sqrt(mx.mean(reference * reference))
        largest = mx.max(mx.abs(delta))
        reference_largest = mx.max(mx.abs(reference))
        mx.eval(ours, finite, rms, reference_rms, largest, reference_largest)
        finite_b = bool(finite.item())
        rms_f, reference_rms_f = float(rms.item()), float(reference_rms.item())
        largest_f, reference_largest_f = float(largest.item()), float(reference_largest.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        _split_fail(key, f"{type(exc).__name__}: {exc}")
        _STATS["split_fallbacks"] += 1
        return None
    relative_rms = rms_f / reference_rms_f if reference_rms_f > 0.0 else float("inf")
    relative_max = largest_f / reference_largest_f if reference_largest_f > 0.0 else float("inf")
    _SPLIT_LAST_CHECK.update(relative_rms=relative_rms, relative_max=relative_max, rows=float(head))
    if not finite_b or not (relative_rms <= _SPLIT_RMS_BOUND and relative_max <= _SPLIT_MAX_BOUND):
        _split_fail(
            key,
            f"first call differs from the direct source by {relative_rms:.4f} RMS and "
            f"{relative_max:.4f} of the largest output (bounds {_SPLIT_RMS_BOUND}, "
            f"{_SPLIT_MAX_BOUND}), finite={finite_b}",
        )
        _STATS["split_fallbacks"] += 1
        return None
    _SPLIT_CHECKED[key] = True
    _STATS["split_calls"] += 1
    if use_splitk:
        _STATS["splitk_calls"] += 1
    elif use_pair:
        _STATS["pair_calls"] += 1
    print(
        f"[qsa-prefill-split] on for {key}: first call within {relative_rms:.4f} RMS and "
        f"{relative_max:.4f} of the largest output of the direct source over {head} rows",
        file=sys.stderr,
        flush=True,
    )
    return ours


def qsa_prefill_flash(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    compress_ratio: int = _COMPRESS_RATIO,
) -> mx.array:
    """Compute sparse-plus-tail QSA prefill attention as one Metal dispatch.

    ``queries`` is ``[1,Hq,S,D]``. ``keys`` and ``values`` are the unsliced
    full cache backings ``[1,Hkv,capacity,D]``.  Selection arrays are
    ``[S,K]`` and belong to each query row.  The output is ``[1,Hq,S,D]``
    in the Q/K/V dtype.

    Unsupported calls raise.  This function does not allocate a gathered K/V
    tensor and does not provide a dense-attention fallback.
    """

    reason = _unsupported_reason(
        queries,
        keys,
        values,
        block_ids,
        block_valid,
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if reason is not None:
        raise ValueError(f"unsupported QSA prefill flash call: {reason}")

    variant = _kernel_variant()
    arguments = dict(
        pos_start=pos_start,
        total_tokens=total_tokens,
        scale=scale,
        compress_ratio=compress_ratio,
    )
    if variant == "split":
        out = _split_checked(queries, keys, values, block_ids, block_valid, **arguments)
        if out is not None:
            return out
        variant = "direct"
    _STATS[f"{variant}_calls"] += 1
    return _launch(variant, queries, keys, values, block_ids, block_valid, **arguments)
