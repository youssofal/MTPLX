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

from mtplx.kernels.first_use import remembered
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

ENV = "MTPLX_QWEN4_QSA_VERIFY_SELECT"
ENV_SINGLE_PASS = "MTPLX_QSA_SINGLE_PASS_SELECT"
ENV_RADIX_TOPK = "MTPLX_QSA_RADIX_TOPK"
ENV_NONTEMPORAL = "MTPLX_QSA_VERIFY_SELECT_NT"
ENV_POOLED_NAX = "MTPLX_QSA_POOLED_NAX"
NONTEMPORAL_MIN_BLOCKS = 2048  # 8,192 tokens at ratio=4
_POOLED_STAGE_Q_MAX_BYTES = 16384  # 16 KiB TG SRAM cap for cooperative Q staging
_POOLED_NAX_MAX_TG_BYTES = 28672  # 28 KiB TG SRAM cap for Metal 4 MPP NAX scorer
_POOLED_NAX_MIN_BLOCKS_SMODE = 1024  # 4,096 tokens at ratio=4

#: Maximum blocks handled in registers by the single-pass multi-row radix selector
#: (32,768 blocks = 131,072 tokens at compress ratio 4).
SINGLE_PASS_MAX_BLOCKS = 32768
SINGLE_PASS_MAX_ROWS = 16
SINGLE_PASS_MAX_TOPK = 512
_SINGLE_PASS_IQ_MAX_BYTES = 8192

#: Verify windows the selection serves (the fixed bank runs verify rows only;
#: the copy lane's compiled windows are 9 to 25 rows, added by ``extend``).
MIN_ROWS = 1
MAX_ROWS = 64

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
    "dtype": None,
    # True while install's probe traces the selector.
    "probing": False,
}
_COUNTS: dict[str, int] = {"installs": 0, "probe_cases": 0, "probe_failures": 0, "traces": 0}
_ENGAGED: set[tuple[int, str]] = set()


_SCORES_SOURCE = _METAL["_SCORES_SOURCE"]

_NT_HELPER_HEADER = r"""
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QVS_HAS_NT 1
#endif
#endif

template <typename E>
inline E qvs_load_scalar_nt(const device E* p) {
#if defined(QVS_NT_POOLED) && (QVS_NT_POOLED == 1) && defined(QVS_HAS_NT)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
"""

_POOLED_SCORES_SOURCE = _METAL["_POOLED_SCORES_SOURCE"]

_PAGED_POOLED_SCORES_SOURCE = _METAL["_PAGED_POOLED_SCORES_SOURCE"]

_POOLED_SCORES_NAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

_POOLED_SCORES_NAX_SOURCE = _METAL["_POOLED_SCORES_NAX_SOURCE"]

_MASK_SOURCE = _METAL["_MASK_SOURCE"]

#: Tokens of one row that one threadgroup of the chunked dense mask writes.
_MASK_CHUNK = 1024

_MASK_CHUNKED_SOURCE = _METAL["_MASK_CHUNKED_SOURCE"]

_TOKENS_SOURCE = _METAL["_TOKENS_SOURCE"]

_TOKENS_BATCHED_SOURCE = _METAL["_TOKENS_BATCHED_SOURCE"]


# ---------------------------------------------------------------------------
# Single-pass multi-row inline scorer + 4-pass MSB-first radix top-k selector
# ---------------------------------------------------------------------------
# Eliminates materializing intermediate [H, M, max_blocks] or [M, max_blocks]
# FP32 score sheets for M = 1..16 verify rows and up to 32,768 complete blocks
# (131,072 tokens at ratio 4). Threadgroup size is clamped <= 512 on non-NAX /
# Apple7 GPUs and uses 1024 strictly on M5+ (nax_available()) past 16,384 blocks.

_RADIX_COMMON_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint qvs_f32_order_key(float v) {
    if (metal::isnan(v)) {
        return 0xFFFFFFFFu;
    }
    const uint bits = (v == 0.0f) ? 0u : as_type<uint>(v);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
"""

_SINGLE_PASS_SELECT_SOURCE = _METAL["_SINGLE_PASS_SELECT_SOURCE"]

_RADIX_TOPK_SOURCE = _METAL["_RADIX_TOPK_SOURCE"]


def _radix_max_tg_for_device() -> int:
    """Return max radix TG size: 256 on M1/M2 (Apple7/Apple8), 512 on M3/M4, 1024 on M5 NAX."""
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap
    from mtplx.nax_detect import nax_available

    hi_cap = int(device_high_register_threadgroup_cap())
    if hi_cap < 1024:
        return 256
    return 1024 if nax_available() else 512


def _single_pass_max_blocks_for_device() -> int:
    """Max blocks fitting ``per <= 64`` within the device's safe radix TG cap."""
    return min(SINGLE_PASS_MAX_BLOCKS, _radix_max_tg_for_device() * 64)


def _radix_tg_and_per(nb: int) -> tuple[int, int]:
    """Choose ``(tg_size, per_thread)`` respecting M1/M2 ``<= 256``, M3/M4 ``<= 512``, M5 ``<= 1024``."""
    n = max(1, int(nb))
    max_tg = _radix_max_tg_for_device()
    if max_tg <= 256:
        tg = 256
    else:
        tg = 1024 if (n > 16384 and max_tg >= 1024) else 512
    per = max(1, (n + tg - 1) // tg)
    if per > 64:
        raise ValueError(
            f"nb={nb} exceeds single-pass register budget for tg={tg} "
            f"(max {_single_pass_max_blocks_for_device()})"
        )
    return tg, per


def _radix_topk_enabled() -> bool:
    raw = (os.environ.get(ENV_RADIX_TOPK) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def single_pass_enabled() -> bool:
    """Return True unless ``MTPLX_QSA_SINGLE_PASS_SELECT=0`` disables single-pass verify select."""
    raw = (os.environ.get(ENV_SINGLE_PASS) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def single_pass_supported(
    q: mx.array,
    pooled: mx.array,
    *,
    topk: int,
    nb: Optional[int] = None,
    check_device: bool = True,
) -> bool:
    """True when ``single_pass_select_rows`` can score + select without score DRAM buffers."""
    if not single_pass_enabled():
        return False
    if check_device and not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return False
    if q.ndim != 4 or pooled.ndim != 3:
        return False
    b, rows, heads, dim = (int(x) for x in q.shape)
    if b != 1 or int(pooled.shape[0]) != 1 or int(pooled.shape[2]) != dim:
        return False
    if not (1 <= rows <= SINGLE_PASS_MAX_ROWS) or not (1 <= heads <= 32) or dim <= 0:
        return False
    cap = int(pooled.shape[1])
    active_nb = cap if nb is None else int(nb)
    if not (1 <= active_nb <= cap and active_nb <= _single_pass_max_blocks_for_device()):
        return False
    return 1 <= int(topk) <= SINGLE_PASS_MAX_TOPK


def pooled_nax_enabled() -> bool:
    """True unless ``MTPLX_QSA_POOLED_NAX=0`` disables Metal 4.0 MPP NAX pooled scoring."""
    raw = (os.environ.get(ENV_POOLED_NAX) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def _pooled_nax_chunk_and_sg(
    rows: int,
    heads: int,
    dim: int,
    active_nb: int,
) -> Optional[tuple[int, int]]:
    """Choose ``(s_chunk, num_sg)`` fitting ``<= 28 KiB`` TG SRAM.

    Prefers 4 simdgroups (128 threads/TG) across all contexts: measured 10L
    ABAB shows ``num_sg=4`` beats ``num_sg=1`` by ~2x even at 4K (1,024 blocks)
    via 4x faster cooperative ``tg_q`` loads and higher per-TG latency hiding.
    """
    if rows < 1 or heads < 1 or dim < 32 or (dim % 32) != 0 or active_nb < 1:
        return None
    for num_sg in (4, 2, 1):
        avail = _POOLED_NAX_MAX_TG_BYTES - num_sg * 512 * 4
        max_qm_tiles = avail // (16 * dim * 2)
        if max_qm_tiles < 1:
            continue
        max_rows = (max_qm_tiles * 16) // heads
        if max_rows >= 1:
            return min(rows, max_rows), num_sg
    return None


def pooled_nax_supported(
    q: mx.array,
    pooled: mx.array,
    *,
    nb: Optional[int] = None,
    check_device: bool = True,
) -> bool:
    """True when Metal 4.0 MPP NAX ``pooled_block_scores`` supports ``(q, pooled)``."""
    if not pooled_nax_enabled():
        return False
    from mtplx.nax_detect import nax_available

    if not nax_available():
        return False
    if check_device and not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return False
    if q.ndim != 4 or pooled.ndim != 3:
        return False
    if pooled.dtype not in (mx.bfloat16, mx.float16):
        return False
    if q.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return False
    b, rows, heads, dim = (int(d) for d in q.shape)
    pb, cap, pdim = (int(d) for d in pooled.shape)
    if b < 1 or pb != b or pdim != dim:
        return False
    active_nb = cap if nb is None else int(nb)
    if not (0 < active_nb <= cap):
        return False
    return _pooled_nax_chunk_and_sg(rows, heads, dim, active_nb) is not None


def pooled_nax_auto_active(
    q: mx.array,
    pooled: mx.array,
    *,
    nb: Optional[int] = None,
    check_device: bool = True,
) -> bool:
    """True when S-Mode should engage Class C NAX pooled scoring automatically.

    Lossless mode keeps the scalar Class A bit-exact path untouched; S-Mode
    engages fused NAX ``KT x KT -> float32`` scoring (``~1.9e-6`` max abs err,
    ``1.00000`` top-512 recall on Qwen4 32K, 2.2x to 5.4x faster at 32K..128K).
    """
    if _STATE["probing"]:
        return False
    from mtplx.kernels.qsa_kv_int8_cache import smode_active

    if not smode_active():
        return False
    return pooled_nax_supported(q, pooled, nb=nb, check_device=check_device)


def nontemporal_pooled_enabled(active_nb: int, override: Optional[bool] = None) -> bool:
    """True when pooled-key streaming loads should use ``__builtin_nontemporal_load``."""
    if override is not None:
        return bool(override)
    raw = (os.environ.get(ENV_NONTEMPORAL) or "auto").strip().lower()
    if raw in {"0", "false", "no", "off", "disabled"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return int(active_nb) >= NONTEMPORAL_MIN_BLOCKS


@lru_cache(maxsize=128)
def _single_pass_select_kernel(
    heads: int,
    head_dim: int,
    ratio: int,
    topk: int,
    tg_size: int,
    per: int,
    out_mode: int,
    divide: int,
    fma_tie: bool,
    apply_tie: bool,
    prefer_lower_tie: bool,
    nt_pooled: bool = False,
):
    stage_iq = 1 if (heads * head_dim * 4) <= _SINGLE_PASS_IQ_MAX_BYTES else 0
    header = (
        f"#define QVS_NT_POOLED {1 if nt_pooled else 0}\n"
        + _NT_HELPER_HEADER
        + _RADIX_COMMON_HEADER
        + _header(heads, ratio, topk, divide, fma_tie)
        + f"#define D_DIM {int(head_dim)}u\n"
        + f"#define TG_SIZE {int(tg_size)}u\n"
        + f"#define NUM_SG {int(tg_size // 32)}u\n"
        + f"#define PER {int(per)}u\n"
        + f"#define STAGE_IQ {stage_iq}\n"
        + f"#define OUT_MODE {int(out_mode)}\n"
        + f"#define APPLY_TIE {1 if apply_tie else 0}\n"
        + f"#define PREFER_LOWER_TIE {'true' if prefer_lower_tie else 'false'}\n"
    )
    if out_mode == 0:
        out_names = ["block_ids", "block_valid"]
        mtag = "blk"
    elif out_mode == 1:
        out_names = ["token_idx", "token_ok"]
        mtag = "tok"
    else:
        out_names = ["dense_mask"]
        mtag = "msk"
    nt_tag = "_nt" if nt_pooled else ""
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_verify_sp_{mtag}_h{heads}_d{head_dim}_r{ratio}_k{topk}_"
            f"tg{tg_size}_p{per}_div{divide}_f{int(fma_tie)}_t{int(apply_tie)}_l{int(prefer_lower_tie)}{nt_tag}"
        ),
        input_names=["q", "pooled", "pos", "divisor", "meta"],
        output_names=out_names,
        header=header,
        source=_SINGLE_PASS_SELECT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _radix_topk_kernel(topk: int, tg_size: int, per: int):
    header = (
        _RADIX_COMMON_HEADER
        + f"#define TOPK {int(topk)}u\n"
        + f"#define TG_SIZE {int(tg_size)}u\n"
        + f"#define NUM_SG {int(tg_size // 32)}u\n"
        + f"#define PER {int(per)}u\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_qsa_verify_radix_topk_k{topk}_tg{tg_size}_p{per}",
        input_names=["masked"],
        output_names=["out_idx"],
        header=header,
        source=_RADIX_TOPK_SOURCE,
        ensure_row_contiguous=True,
    )


def radix_block_topk(masked: mx.array, topk: int) -> mx.array:
    """Single-launch 4-pass MSB-first radix top-k over ``[M, NB]`` FP32 scores.

    Returns ascending winning block indices ``[M, min(topk, NB)]`` ``uint32``
    with exact stable-sort tie-breaking. Clamps ``TG <= 512`` on non-NAX GPUs.
    """
    if masked.ndim != 2 or masked.dtype != mx.float32:
        raise ValueError(f"masked must be 2D float32, got {tuple(masked.shape)} {masked.dtype}")
    rows, nb = int(masked.shape[0]), int(masked.shape[1])
    k = min(int(topk), nb)
    if k <= 0:
        return mx.zeros((rows, 0), dtype=mx.uint32)
    if nb <= k:
        return mx.broadcast_to(mx.arange(nb, dtype=mx.uint32), (rows, nb))
    tg, per = _radix_tg_and_per(nb)
    tg_cap = tg  # already clamped <= 512 on non-NAX via _radix_tg_and_per
    (out,) = _radix_topk_kernel(k, tg_cap, per)(
        inputs=[masked],
        grid=(tg_cap, rows, 1),
        threadgroup=(min(tg_cap, 512) if tg_cap <= 512 else tg_cap, 1, 1),
        output_shapes=[(rows, k)],
        output_dtypes=[mx.uint32],
    )
    return out


def single_pass_select_rows(
    q: mx.array,
    pooled: mx.array,
    pos_start: Any,
    divisor: mx.array,
    *,
    ratio: int,
    topk: int,
    nb: Optional[int] = None,
    logical_kv_len: Optional[int | mx.array] = None,
    mode: str = "blocks",
    apply_tie: bool = True,
    prefer_lower_tie: bool = False,
    divide: Optional[int] = None,
    fma_tie: Optional[bool] = None,
):
    """Single-pass multi-row QSA verify indexer (zero intermediate score DRAM).

    Scores all ``M = 1..16`` verify rows inline in FP32 with cooperatively
    staged query rows, encodes monotonic ``uint32`` order keys, runs a 4-pass
    MSB-first radix select with parallel simdgroup-0 suffix sums and exact
    stable index tie-breaking, and emits ``"blocks"``, ``"token_lists"``, or
    ``"dense_mask"`` in **1 Metal dispatch**.
    """
    mode_map = {"blocks": 0, "token_lists": 1, "dense_mask": 2}
    if mode not in mode_map:
        raise ValueError(f"unknown mode {mode!r}; expected one of {tuple(mode_map)}")
    if not single_pass_supported(q, pooled, topk=topk, nb=nb, check_device=True):
        raise ValueError(
            f"single_pass_select_rows unsupported for q={tuple(q.shape)}, "
            f"pooled={tuple(pooled.shape)}, topk={topk}, nb={nb}"
        )
    _, rows, heads, dim = (int(x) for x in q.shape)
    active_nb = int(pooled.shape[1]) if nb is None else int(nb)
    ratio_i = int(ratio)
    topk_i = int(topk)
    out_mode = mode_map[mode]
    div_mode = int(_STATE["divide"] or 0) if divide is None else int(divide)
    use_fma = bool(_STATE["fma"]) if fma_tie is None else bool(fma_tie)

    tg, per = _radix_tg_and_per(active_nb)
    use_nt = nontemporal_pooled_enabled(active_nb)
    kernel = _single_pass_select_kernel(
        heads, dim, ratio_i, topk_i, tg, per, out_mode, div_mode, use_fma, bool(apply_tie), bool(prefer_lower_tie), use_nt
    )
    if logical_kv_len is None:
        meta = mx.array([active_nb, 0xFFFFFFFF], dtype=mx.uint32)
    elif isinstance(logical_kv_len, mx.array):
        kv_i64 = logical_kv_len.reshape((1,)).astype(mx.int64)
        kv_u32 = mx.clip(kv_i64, 0, 0xFFFFFFFF).astype(mx.uint32)
        meta = mx.concatenate([mx.array([active_nb], dtype=mx.uint32), kv_u32], axis=0)
    else:
        meta = mx.array(
            [active_nb, max(0, min(0xFFFFFFFF, int(logical_kv_len)))],
            dtype=mx.uint32,
        )
    div_f32 = divisor if divisor.dtype == mx.float32 else divisor.astype(mx.float32)
    if out_mode == 0:
        out_shapes = [(rows, topk_i), (rows, topk_i)]
        out_dtypes = [mx.int32, mx.bool_]
    elif out_mode == 1:
        w = topk_i * ratio_i + ratio_i
        out_shapes = [(rows, w), (rows, w)]
        out_dtypes = [mx.int32, mx.bool_]
    else:
        out_shapes = [(1, 1, rows, active_nb * ratio_i)]
        out_dtypes = [mx.bool_]

    outs = kernel(
        inputs=[q, pooled, _as_scalar_position(pos_start), div_f32.reshape((1,)), meta],
        template=[("QT", q.dtype), ("KT", pooled.dtype)],
        grid=(tg, rows, 1),
        threadgroup=(min(tg, 512) if tg <= 512 else tg, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    return outs[0] if out_mode == 2 else (outs[0], outs[1])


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
    stage_q_rows: int = 0,
    nt_pooled: bool = False,
):
    d_iters = (int(head_dim) + 31) // 32
    cache_k_regs = 1 if int(head_dim) <= 512 else 0
    stage_q = 1 if stage_q_rows > 0 else 0
    stage_elems = max(1, int(stage_q_rows) * int(heads) * int(head_dim))
    header = (
        f"#define QVS_NT_POOLED {1 if nt_pooled else 0}\n"
        + _NT_HELPER_HEADER
        + _header(heads, ratio, 1, divide, fma_tie)
        + f"#define D_DIM {int(head_dim)}u\n"
        + f"#define D_ITERS {int(d_iters)}u\n"
        + f"#define BLOCKS_PER_TG {_POOLED_BLOCKS_PER_TG}u\n"
        + f"#define CACHE_K_REGS {cache_k_regs}\n"
        + f"#define STAGE_Q {stage_q}\n"
        + f"#define STAGE_Q_ELEMS {stage_elems}u\n"
    )
    sq_tag = f"_sq{stage_q_rows}" if stage_q else ""
    nt_tag = "_nt" if nt_pooled else ""
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_verify_pooled_scores_h{heads}_d{head_dim}_r{ratio}_"
            f"div{divide}{'_fma' if fma_tie else ''}{sq_tag}{nt_tag}"
        ),
        input_names=["q", "pooled", "pos", "divisor", "meta"],
        output_names=["out"],
        header=header,
        source=_POOLED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _paged_pooled_scores_kernel(
    heads: int,
    head_dim: int,
    ratio: int,
    divide: int,
    fma_tie: bool,
    stage_q_rows: int = 0,
    nt_pooled: bool = False,
):
    d_iters = max(1, (int(head_dim) + 31) // 32)
    cache_k_regs = 1 if d_iters <= 8 else 0
    stage_q = 1 if stage_q_rows > 0 else 0
    stage_elems = max(1, int(stage_q_rows) * int(heads) * int(head_dim))
    header = (
        f"#define QVS_NT_POOLED {1 if nt_pooled else 0}\n"
        + _NT_HELPER_HEADER
        + _header(heads, ratio, 1, divide, fma_tie)
        + f"#define D_DIM {int(head_dim)}u\n"
        + f"#define D_ITERS {int(d_iters)}u\n"
        + f"#define BLOCKS_PER_TG {_POOLED_BLOCKS_PER_TG}u\n"
        + f"#define CACHE_K_REGS {cache_k_regs}\n"
        + f"#define STAGE_Q {stage_q}\n"
        + f"#define STAGE_Q_ELEMS {stage_elems}u\n"
    )
    sq_tag = f"_sq{stage_q_rows}" if stage_q else ""
    nt_tag = "_nt" if nt_pooled else ""
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_verify_paged_pooled_scores_h{heads}_d{head_dim}_r{ratio}_"
            f"div{divide}{'_fma' if fma_tie else ''}{sq_tag}{nt_tag}"
        ),
        input_names=["q", "pooled_pages", "page_table", "pos", "divisor", "meta"],
        output_names=["out"],
        header=header,
        source=_PAGED_POOLED_SCORES_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=128)
def _pooled_scores_nax_kernel(
    rows: int,
    s_chunk: int,
    heads: int,
    head_dim: int,
    ratio: int,
    divide: int,
    fma_tie: bool,
    num_sg: int,
):
    q_chunks = (int(rows) + int(s_chunk) - 1) // int(s_chunk)
    header = (
        _POOLED_SCORES_NAX_HEADER
        + _header(heads, ratio, 1, divide, fma_tie)
        + f"#define S_TOTAL {int(rows)}u\n"
        + f"#define S_CHUNK {int(s_chunk)}u\n"
        + f"#define Q_CHUNKS {int(q_chunks)}u\n"
        + f"#define D_DIM {int(head_dim)}u\n"
        + f"#define NUM_SG {int(num_sg)}u\n"
        + f"#define TG_THREADS {int(num_sg) * 32}u\n"
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_verify_pooled_nax_s{rows}_c{s_chunk}_h{heads}_d{head_dim}_"
            f"r{ratio}_sg{num_sg}_div{divide}{'_fma' if fma_tie else ''}"
        ),
        input_names=["q", "pooled", "pos", "divisor", "meta"],
        output_names=["out"],
        header=header,
        source=_POOLED_SCORES_NAX_SOURCE,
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
    use_nax: Optional[bool] = None,
) -> mx.array:
    """Fused 1-launch BF16/FP16-direct pooled key scoring + ReLU + head-sum + mask + tie-break.

    Eliminates ``pooled_f32_view`` (BF16->FP32 cast & transpose of the entire
    pooled key bank), the intermediate ``[B, S, H, NB]`` FP32 score tensor,
    and skips pooled DRAM loads entirely for invisible blocks ``>= max_visible``.
    In S-Mode on Apple10+ NAX GPUs (or when ``use_nax=True``), routes to the
    fused Metal 4.0 MPP ``matmul2d`` kernel (Class C, ``~1.9e-6`` max abs err
    vs scalar FP32 sum, ``KT x KT -> float32``, zero extra cache leaves).
    Lossless mode keeps the scalar Class A bit-exact kernel.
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
    if rows < 1 or heads < 1 or int(ratio) < 1:
        raise ValueError(
            f"rows={rows}, heads={heads}, ratio={ratio} must all be >= 1"
        )
    active_nb = cap if nb is None else int(nb)
    if not (0 < active_nb <= cap):
        raise ValueError(f"nb={active_nb} must satisfy 0 < nb <= pooled capacity {cap}")
    if divide is None:
        divide = int(_STATE["divide"] or 0)
    if fma_tie is None:
        fma_tie = bool(_STATE["fma"])
    out_shape = (rows, active_nb) if batch == 1 else (batch, rows, active_nb)
    meta = mx.array([active_nb], dtype=mx.uint32)
    div_f32 = divisor if divisor.dtype == mx.float32 else divisor.astype(mx.float32)

    want_nax = (
        pooled_nax_auto_active(q, pooled, nb=active_nb, check_device=True)
        if use_nax is None
        else (bool(use_nax) and pooled_nax_supported(q, pooled, nb=active_nb, check_device=True))
    )
    if want_nax:
        geom = _pooled_nax_chunk_and_sg(rows, heads, dim, active_nb)
        if geom is not None:
            s_chunk, num_sg = geom
            q_chunks = (rows + s_chunk - 1) // s_chunk
            n_block_tiles = (active_nb + 31) // 32
            total_tgs = (n_block_tiles + num_sg - 1) // num_sg
            grid_tgs_x = min(total_tgs, MAX_METAL_GRID_TGS)
            tg_threads = num_sg * 32
            nax_kernel = _pooled_scores_nax_kernel(
                rows, s_chunk, heads, dim, int(ratio), int(divide), bool(fma_tie), num_sg
            )
            (out,) = nax_kernel(
                inputs=[q, pooled, _as_batch_positions(pos_start, batch), div_f32.reshape((1,)), meta],
                template=[("QT", q.dtype), ("KT", pooled.dtype)],
                grid=(grid_tgs_x * tg_threads, batch * q_chunks, 1),
                threadgroup=(tg_threads, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[mx.float32],
            )
            return out

    total_tgs = (active_nb + _POOLED_BLOCKS_PER_TG - 1) // _POOLED_BLOCKS_PER_TG
    grid_tgs_x = min(total_tgs, MAX_METAL_GRID_TGS)
    # Measured M5 Max ABAB: below ~96K tokens (24,576 blocks), Q stays hot in L1
    # and skipping TG Q-staging preserves higher TG residency; at 128K staging cuts
    # latency by ~28% (0.562 -> 0.405 ms/layer at M=8).
    stage_q_rows = (
        rows
        if (active_nb >= 24576 and (rows * heads * dim * 4) <= _POOLED_STAGE_Q_MAX_BYTES)
        else 0
    )
    use_nt = nontemporal_pooled_enabled(active_nb) if active_nb >= 24576 else (
        nontemporal_pooled_enabled(active_nb)
        if (os.environ.get(ENV_NONTEMPORAL) or "").strip()
        else False
    )
    kernel = _pooled_scores_kernel(
        heads, dim, int(ratio), int(divide), bool(fma_tie),
        stage_q_rows=stage_q_rows, nt_pooled=use_nt,
    )
    (out,) = kernel(
        inputs=[q, pooled, _as_batch_positions(pos_start, batch), div_f32.reshape((1,)), meta],
        template=[("QT", q.dtype), ("KT", pooled.dtype)],
        grid=(grid_tgs_x * _THREADS, batch, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )
    return out


def paged_pooled_block_scores(
    q: mx.array,
    pooled_pages: mx.array,
    page_table: mx.array,
    pos_start: Any,
    divisor: mx.array,
    *,
    ratio: int,
    nb: int,
    divide: Optional[int] = None,
    fma_tie: Optional[bool] = None,
) -> mx.array:
    """Page-table-indexed 1-launch pooled key scoring over ``[NUM_PAGES, BPP, D]``."""

    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, S, H, D], got {tuple(q.shape)}")
    if pooled_pages.ndim != 3:
        raise ValueError(f"pooled_pages must be 3D [NUM_PAGES, BPP, D], got {tuple(pooled_pages.shape)}")
    if page_table.ndim != 2:
        raise ValueError(f"page_table must be 2D [B, MAX_PAGES], got {tuple(page_table.shape)}")
    batch, rows, heads, dim = (int(d) for d in q.shape)
    _num_pages, bpp, p_dim = (int(d) for d in pooled_pages.shape)
    max_pages = int(page_table.shape[1])
    if int(page_table.shape[0]) != batch or p_dim != dim or bpp <= 0:
        raise ValueError(
            f"paged_pooled_block_scores shape mismatch: q={tuple(q.shape)}, "
            f"pooled_pages={tuple(pooled_pages.shape)}, page_table={tuple(page_table.shape)}"
        )
    active_nb = int(nb)
    if not (0 < active_nb <= max_pages * bpp):
        raise ValueError(f"nb={active_nb} exceeds paged pooled capacity {max_pages * bpp}")
    if divide is None:
        divide = int(_STATE["divide"] or 0)
    if fma_tie is None:
        fma_tie = bool(_STATE["fma"])
    out_shape = (rows, active_nb) if batch == 1 else (batch, rows, active_nb)
    meta = mx.array([active_nb], dtype=mx.uint32)
    div_f32 = divisor if divisor.dtype == mx.float32 else divisor.astype(mx.float32)
    pt_i32 = page_table if page_table.dtype == mx.int32 else page_table.astype(mx.int32)
    total_tgs = (active_nb + _POOLED_BLOCKS_PER_TG - 1) // _POOLED_BLOCKS_PER_TG
    grid_tgs_x = min(total_tgs, MAX_METAL_GRID_TGS)
    stage_q_rows = (
        rows
        if (active_nb >= 24576 and (rows * heads * dim * 4) <= _POOLED_STAGE_Q_MAX_BYTES)
        else 0
    )
    use_nt = nontemporal_pooled_enabled(active_nb) if active_nb >= 24576 else (
        nontemporal_pooled_enabled(active_nb)
        if (os.environ.get(ENV_NONTEMPORAL) or "").strip()
        else False
    )
    kernel = _paged_pooled_scores_kernel(
        heads, dim, int(ratio), int(divide), bool(fma_tie),
        stage_q_rows=stage_q_rows, nt_pooled=use_nt,
    )
    (out,) = kernel(
        inputs=[q, pooled_pages, pt_i32, _as_batch_positions(pos_start, batch), div_f32.reshape((1,)), meta],
        template=[("QT", q.dtype), ("KT", pooled_pages.dtype)],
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
    rows = int(masked.size) // nb
    if (
        _radix_topk_enabled()
        # Batched rows are independent threadgroups. Include up to eight
        # eight-row panels, keeping small score vectors on the direct path.
        and ((masked.ndim == 2 and 1 <= rows <= SINGLE_PASS_MAX_ROWS)
             or (masked.ndim == 3 and 1 <= rows <= 64 and nb >= 2048))
        and masked.dtype == mx.float32
        and k <= SINGLE_PASS_MAX_TOPK
        and nb <= _single_pass_max_blocks_for_device()
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        if masked.ndim == 2:
            return radix_block_topk(masked, k)
        # Each (slot, query) is already causally masked. Radix emits winners
        # by block id. Restore Metal's stable score order on just the k winners
        # so the attention kernel sums in exactly its previous order.
        indices = radix_block_topk(masked.reshape(rows, nb), k).reshape(*lead_shape, k)
        scores = mx.take_along_axis(masked, indices, axis=-1)
        return mx.take_along_axis(indices, mx.argsort(scores, axis=-1), axis=-1)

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


def _probe_inputs(indexer: Any, rows: int, blocks: int, seed: int, ties: bool, dtype: Any = None):
    if dtype is None:
        from mtplx.kernels import gdn_conv_norm

        dtype = gdn_conv_norm.gdn_probe_dtypes()[0]
    key = mx.random.key(seed)
    k1, k2 = mx.random.split(key, 2)
    dim = int(indexer.head_dim)
    pooled = mx.random.normal((1, blocks, dim), key=k1).astype(dtype)
    q = mx.random.normal((1, rows, int(indexer.n_heads), dim), key=k2).astype(dtype)
    if ties:
        # Blocks whose every head-dot is negative relu-score exactly 0.0; a
        # run of them makes the top-k cut fall inside a tie.
        pooled = mx.concatenate([-mx.abs(pooled[:, : blocks // 2]) , pooled[:, blocks // 2 :]], axis=1)
        q = mx.abs(q)
    raw = mx.zeros((1, blocks * int(indexer.ratio), dim), dtype=dtype)
    mx.eval(pooled, q, raw)
    return q, pooled, raw


def _infer_indexer_dtype(indexer: Any, dtype: Any = None) -> Any:
    """Return explicit ``dtype`` or infer ``float16``/``bfloat16`` from ``indexer``."""

    if dtype is not None:
        return dtype
    params_fn = getattr(indexer, "parameters", None)
    if callable(params_fn):
        try:
            from mlx.utils import tree_flatten

            for _name, val in tree_flatten(params_fn()):
                if isinstance(val, mx.array) and val.dtype in (mx.float16, mx.bfloat16):
                    return val.dtype
        except Exception:
            pass
    for obj in vars(indexer).values() if hasattr(indexer, "__dict__") else ():
        if isinstance(obj, mx.array) and obj.dtype in (mx.float16, mx.bfloat16):
            return obj.dtype
        for attr in ("scales", "weight"):
            arr = getattr(obj, attr, None)
            if isinstance(arr, mx.array) and arr.dtype in (mx.float16, mx.bfloat16):
                return arr.dtype
    return None


@remembered("qsa_select", lambda indexer, *case, dtype=None: [*case, str(dtype)])
def _probe_case(
    indexer: Any,
    rows: int,
    blocks: int,
    position: int,
    rows_gather: bool,
    seed: int,
    ties: bool,
    dtype: Any = None,
) -> Optional[str]:
    q, pooled, raw = _probe_inputs(indexer, rows, blocks, seed, ties, dtype=dtype)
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


def install(model: Any, *, rows: Iterable[int] = (4,), dtype: Any = None) -> dict:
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

    probe_dtype = _infer_indexer_dtype(indexer, dtype)
    _STATE.update(rows=widths, geometry=geometry, dtype=probe_dtype)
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
                    reason = _probe_case(
                        indexer,
                        width,
                        blocks,
                        position,
                        rows_gather,
                        seed,
                        ties,
                        dtype=probe_dtype,
                    )
                except Exception as exc:  # a build failure or a refused dispatch
                    reason = f"{type(exc).__name__}: {exc}"
                finally:
                    _STATE["probing"] = False
                if reason is not None:
                    _STATE.update(rows=(), geometry=None, dtype=None)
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


def extend(model: Any, rows: Iterable[int], *, dtype: Any = None) -> dict:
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
    probe_dtype = _infer_indexer_dtype(
        indexer, dtype if dtype is not None else _STATE.get("dtype")
    )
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
                    reason = _probe_case(
                        indexer,
                        width,
                        blocks,
                        position,
                        rows_gather,
                        seed,
                        ties,
                        dtype=probe_dtype,
                    )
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
        installed=False,
        disabled_reason=None,
        rows=(),
        geometry=None,
        divide=None,
        fma=None,
        dtype=None,
        probing=False,
    )
    _ENGAGED.clear()


def reset_for_tests() -> None:
    reset_state()
    for key in _COUNTS:
        _COUNTS[key] = 0


__all__ = [
    "ENV",
    "ENV_POOLED_NAX",
    "ENV_RADIX_TOPK",
    "ENV_SINGLE_PASS",
    "MAX_METAL_GRID_TGS",
    "MAX_ROWS",
    "MIN_ROWS",
    "SINGLE_PASS_MAX_BLOCKS",
    "SINGLE_PASS_MAX_ROWS",
    "SINGLE_PASS_MAX_TOPK",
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
    "pooled_nax_auto_active",
    "pooled_nax_enabled",
    "pooled_nax_supported",
    "radix_block_topk",
    "reset_for_tests",
    "reset_state",
    "serves",
    "single_pass_enabled",
    "single_pass_select_rows",
    "single_pass_supported",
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
