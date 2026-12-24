# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple Silicon hybrid staged NAX MoE verify kernels (Class C, M = 2..16).

Eliminates redundant inline Walsh-Hadamard rotations, per-row weight re-dequant,
threadgroup activation-gather copies, inner-loop ``threadgroup_barrier`` stalls,
and empty-expert threadgroup dispatches across speculative verify widths
``M = 2..16``:

1. ``fwht32_prerotate_rows``: zero-barrier, zero-threadgroup-memory block-32
   orthonormal Sylvester Walsh-Hadamard pre-rotation (``H_32 D_s / sqrt(32)``).
   (In ``moe_grouped_verify.forward``, pre-rotation is also fused straight into
   ``route_logits_shared`` / ``route_logits`` to save a launch per layer.)
2. ``moe_staged_nax_gate_up_glu``: zero-gather fused ``gate + up + SwiGLU`` over
   CSR ``ExpertGroups`` (``MOE_GU_BN = 32`` cols/TG, 4 SGs = ``128`` threads,
   ``16`` cols/SG ``c16_u4`` layout: ``SG0/2 = gate``, ``SG1/3 = up``), supporting
   ``lut4_lm`` (``4b/g32`` decoded via a 256-entry ``threadgroup half2`` pair LUT
   initialized once per TG from ``constant half kLm4Lut16[16]`` so each packed
   byte decodes two weights in one TG read, zero ``simd_shuffle`` LUT hacks),
   ``affine`` (``4b/g32|64``), and ``affine`` (``8b/g32|64``), emitting
   contiguous CSR-ordered ``[P, inter]`` with optional inline ``out_h32``
   rotation straight into ``down_proj``.
   - ``cnt <= column_max_rows`` (default ``2``): 1x-dequant SIMD column-dot with
     hoisted 128-byte (4-bit) / 256-byte (8-bit) full cache-line coalesced
     nontemporal ``uint4`` loads (512 B concurrent MLP per SG, ``float4`` FMA
     accumulators, 8 lanes/col when ``hidden % 256 == 0``; 4 lanes/col else).
   - ``cnt > column_max_rows``: reads the un-gathered input ``x_rot [M, hidden]``
     directly as a Metal 4 device ``tensor`` slice (clamping ``M > 8`` experts
     whose live token row span ``r_max - r_min + 1 <= 8`` onto the narrow
     8-row NAX tile with zero gather; hardware bounds-clamped via
     ``dynamic_extent`` when needed), paired with per-simdgroup double-buffered
     16x32 weight staging (``2 KiB/SG``, ``8,192 B/TG`` total, 16-byte
     ``uint4`` TG stores) and 2-step contiguous nontemporal ``uint4`` prefetch
     (4 unbroken internal ``8x16x16`` matrix ops per barrier pair). Zero
     ``threadgroup_barrier`` inside the K loop. Only live routes are scattered
     in the epilogue.
   - Optional 24-byte ``MtplxMoeIndirectGrid`` (``indirect_grid[0:3]`` =
     ``{col_tiles_gu, num_unique, 1}``) registered via
     ``mtplx.engine.builder.register_indirect_grid`` so native replay skips all
     empty expert threadgroups while eager/compiled paths stay static-grid safe.
3. ``moe_staged_nax_down``: contiguous-read device-A CSR down projection
   (``MOE_BN = 64`` cols/TG, 4 independent simdgroups x 16 cols = ``128``
   threads, ``8,192 B/TG`` staging + ``1,024 B`` pair LUT for ``lut4_lm``, zero
   ``threadgroup_barrier`` inside the K loop), supporting ``lut4_lm``
   (``4b/g32``), ``affine`` (``4b/g32|64``), and ``affine`` (``8b/g32|64``,
   native ``bfloat`` NAX for BF16 and ``half`` for FP16), plus optional inline
   per-row-per-group ``g64`` symmetric INT8 activation quantization (``64``
   threads, ``int8_t x int8_t -> int32_t`` NAX ``matmul2d(R, 32, 64)``), both
   ``grouped_buf`` (``[M, K, H]``, including ``float32``) and weighted
   ``atomic`` (``[M, H]``) accumulation, and optional indirect dispatch
   (``indirect_grid[3:6]`` = ``{col_tiles_dn, num_unique, 1}``).
4. ``moe_staged_nax_down_fused``: single-launch bit-exact deterministic FP32
   CSR down projection + K-way weighted combine + optional ``shared_y`` +
   optional HC residual (``MOE_FUSED_DOWN_BN = 16`` cols/TG, 4 SGs = ``128``
   threads). Uses parallel ``simd_ballot`` descending-``cnt`` bucket sorting
   and lock-free intra-TG atomic work-stealing across the 4 simdgroups into
   disjoint per-slot FP32 accumulators ``slot_acc[M * K * 16]`` (for
   ``M * K <= 128``; deterministic descending-``cnt`` LPT snake assignment into
   ``out_acc[4][M * 16]`` for larger pair counts) to eliminate cross-SG
   straggler stalls while preserving exact run-to-run bit determinism. Used for
   ``M <= DEFAULT_FUSED_DOWN_MAX_ROWS`` (``8``) to eliminate both the 5th reduce
   launch (``5L -> 4L``, ``-40`` launches/round) and intermediate BF16
   ``down_buf`` truncation.

Hardware guards:
- Apple10/M5+ NAX strictly gated via ``mtplx.nax_detect.nax_available()``
  (never ``MTLGPUFamilyMetal4``).
- All threadgroups keep ``threads <= 128`` (well under Apple7/M1's 704-thread
  ceiling), static threadgroup memory ``<= 18 KiB`` (Metal ``static_assert``),
  zero C++ lambdas, zero dummy non-device pointers, zero-copy ``[:1]`` one-expert
  view compatibility (64-bit offsets), and clean compilation under both
  ``-std=metal3.1`` and ``-std=metal4.0``.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx import nax_detect
from mtplx.engine import builder as _engine_builder
from mtplx.kernels import moe_persistent_m27 as _m27

EXACTNESS_CLASS = "C"

ENV_MOE_STAGED_NAX = "MTPLX_MOE_STAGED_NAX"
ENV_MOE_STAGED_NAX_MIN_ROWS = "MTPLX_MOE_STAGED_NAX_MIN_ROWS"
ENV_MOE_STAGED_NAX_DNF_BN = "MTPLX_MOE_STAGED_NAX_DNF_BN"
ENV_MOE_STAGED_NAX_DNF_SCHED = "MTPLX_MOE_STAGED_NAX_DNF_SCHED"
ENV_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS = "MTPLX_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS"

MIN_ROWS = 2
#: Unified default verify-width threshold shared with ``moe_grouped_verify``.
#: Widths ``M <= 4`` stay on the exact 3/4-launch ``fused`` lane; ``M >= 5``
#: (notably ``M = 8, 12, 16``) engage indirect zero-gather staged NAX in S-Mode.
DEFAULT_MIN_ROWS = 5
#: Maximum verify width served by single-launch fused ``moe_staged_nax_down_fused``
#: (4 launches/layer total, zero ``down_buf`` DRAM, deterministic FP32 sum).
#: Widths ``M >= 9`` use indirect ``moe_staged_nax_down`` outputting FP32
#: ``down_buf`` + ``reduce_precomputed_shared_residual`` (5 launches/layer).
DEFAULT_FUSED_DOWN_MAX_ROWS = 8
#: Hard upper row and pair limits for single-launch ``moe_staged_nax_down_fused``
#: (keeps ``TgDownFusedNax <= 18 KiB`` and ``uint8_t work_order`` within 256).
#: Wider groups use indirect ``moe_staged_nax_down(..., accumulate="grouped_buf")``.
DOWN_FUSED_MAX_ROWS = 16
DOWN_FUSED_MAX_PAIRS = 256
MAX_ROWS = 128
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_PAIRS = 1280

#: Number of uint32 words in ``MtplxMoeIndirectGrid`` (2 x 3 = 24 bytes).
INDIRECT_GRID_U32 = 6

MAX_TG_BYTES = 18 * 1024  # 18,432 B hard occupancy ceiling
MAX_M1_THREADS = 704
FWHT_THREADS = 128
MOE_THREADS = 128        # 4 simdgroups x 32 lanes (16 cols/SG c16_u4 layout; <= 704 M1 cap)
_I8_DOWN_THREADS = 64    # 2 simdgroups x 32 lanes for optional inline INT8 down path
MOE_GU_BN = 32           # gate_up: 4 SGs (2x16 gate + 2x16 up) on 32 output cols
MOE_BN = 64              # indirect down cols/TG (and hidden/inter alignment contract)
MOE_FUSED_DOWN_BN = 16   # single-launch fused down+combine+residual cols/TG
MOE_FUSED_DOWN_BN_DUAL_DIE = 8  # dual-die (>=65c) pure col-dot BN=8 (256/320 TGs, zero NAX SRAM)
SUPPORTED_DNF_BN = (8, 16)
SUPPORTED_DNF_SCHED = ("auto", "dynamic", "static")
MIN_CORES_FOR_DNF_BN8 = 65
MOE_SG_N = 16            # cols per simdgroup in FP16/BF16 c16_u4 NAX kernels
LM4_PAIR_LUT_BYTES = 256 * 4  # 256 x half2 = 1,024 B threadgroup pair LUT
DOWN_FUSED_SLOT_MAX_PAIRS = 128  # max M*K for disjoint slot_acc dynamic work-stealing (<= 18 KiB)

SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
SUPPORTED_OUT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
SUPPORTED_SCORE_DTYPES = (mx.float32, mx.bfloat16, mx.float16)
SUPPORTED_MODES = ("lut4_lm", "affine")
SUPPORTED_ACCUMULATE = ("grouped_buf", "atomic")

#: Exact symmetric unit-Gaussian 4-bit Lloyd-Max magnitudes (bit-identical to
#: ``moe_grouped_verify.LM4_MAG_EXACT``).
LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)
LM4_LUT16_EXACT: tuple[float, ...] = LM4_MAG_EXACT + tuple(-v for v in LM4_MAG_EXACT)

INV_SQRT32_F32 = 0.17677669529663687

_FALSY = frozenset({"0", "off", "false", "no", "disabled"})


def min_rows() -> int:
    """Return active minimum row threshold (``ENV_MOE_STAGED_NAX_MIN_ROWS`` or ``DEFAULT_MIN_ROWS``)."""

    raw = os.environ.get(ENV_MOE_STAGED_NAX_MIN_ROWS, "").strip()
    if not raw:
        return DEFAULT_MIN_ROWS
    return int(raw)


def fused_down_max_rows() -> int:
    """Return max rows routed to single-launch ``moe_staged_nax_down_fused`` (env A/B toggle)."""

    raw = os.environ.get(ENV_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS, "").strip()
    if not raw:
        return DEFAULT_FUSED_DOWN_MAX_ROWS
    return int(raw)


def resolve_down_fused_bn(
    hidden: int,
    rows: int,
    *,
    bn: Optional[int] = None,
    gpu_cores: Optional[int] = None,
    dual_die: Optional[bool] = None,
) -> int:
    """Choose ``down_fused`` column tile ``8`` (256/320 TGs, 0 NAX SRAM) or ``16`` (128/160 TGs).

    Defaults to ``8`` on dual-die / ``>= 65``-core GPUs (eliminating the 128-TG wave-tail
    and 8 KiB NAX SRAM tax on 80-core Ultra) and stays ``16`` on ``<= 64``-core Macs.
    Override with ``MTPLX_MOE_STAGED_NAX_DNF_BN=8|16|auto`` for strict A/B testing.
    """

    h = int(hidden)
    m = int(rows)
    if bn is not None:
        v = int(bn)
        if v not in SUPPORTED_DNF_BN or (h % v) != 0:
            raise ValueError(f"moe_staged_nax: unsupported down_fused bn={v} for hidden={h}")
        return v
    raw = os.environ.get(ENV_MOE_STAGED_NAX_DNF_BN, "").strip().lower()
    if raw and raw != "auto":
        v = int(raw)
        if v not in SUPPORTED_DNF_BN or (h % v) != 0:
            raise ValueError(f"moe_staged_nax: invalid {ENV_MOE_STAGED_NAX_DNF_BN}={raw!r} for hidden={h}")
        return v
    is_dual = nax_detect.dual_die_gpu() if dual_die is None else bool(dual_die)
    cores = _m27.gpu_core_count() if gpu_cores is None else int(gpu_cores)
    if (is_dual or cores >= MIN_CORES_FOR_DNF_BN8) and m <= DEFAULT_FUSED_DOWN_MAX_ROWS and (h % MOE_FUSED_DOWN_BN_DUAL_DIE) == 0:
        return MOE_FUSED_DOWN_BN_DUAL_DIE
    return MOE_FUSED_DOWN_BN


def resolve_down_fused_use_slot(
    pairs: int,
    *,
    sched: Optional[str] = None,
    bn: Optional[int] = None,
    gpu_cores: Optional[int] = None,
    dual_die: Optional[bool] = None,
) -> bool:
    """Choose intra-TG dynamic atomic work-stealing (``True``) vs static LPT snake (``False``).

    On dual-die / >=65-core GPUs using ``bn=8``, auto selects static LPT snake to keep
    4K native graph verification at 100% with parity latency.
    """

    mode = (os.environ.get(ENV_MOE_STAGED_NAX_DNF_SCHED, "").strip().lower() if sched is None else str(sched).strip().lower()) or "auto"
    if mode not in SUPPORTED_DNF_SCHED:
        raise ValueError(f"moe_staged_nax: unsupported down_fused sched={mode!r} (expected {SUPPORTED_DNF_SCHED})")
    if mode == "static":
        return False
    if mode == "dynamic":
        return int(pairs) <= DOWN_FUSED_SLOT_MAX_PAIRS
    if bn == MOE_FUSED_DOWN_BN_DUAL_DIE:
        is_dual = nax_detect.dual_die_gpu() if dual_die is None else bool(dual_die)
        cores = _m27.gpu_core_count() if gpu_cores is None else int(gpu_cores)
        if is_dual or cores >= MIN_CORES_FOR_DNF_BN8:
            return False
    return int(pairs) <= DOWN_FUSED_SLOT_MAX_PAIRS


def gate_up_col_tiles(inter: int) -> int:
    """Return threadgroup X-count for ``moe_staged_nax_gate_up_glu``."""

    ni = int(inter)
    if ni <= 0 or (ni % MOE_GU_BN) != 0:
        raise ValueError(f"moe_staged_nax: inter must be a positive multiple of {MOE_GU_BN}, got {ni}")
    return ni // MOE_GU_BN


def down_col_tiles(hidden: int) -> int:
    """Return threadgroup X-count for ``moe_staged_nax_down``."""

    h = int(hidden)
    if h <= 0 or (h % MOE_BN) != 0:
        raise ValueError(f"moe_staged_nax: hidden must be a positive multiple of {MOE_BN}, got {h}")
    return h // MOE_BN


def _metal_type(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float16:
        return "half"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"moe_staged_nax: unsupported dtype {dtype!r}")


def _dtype_tag(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float16:
        return "fp16"
    if dtype == mx.float32:
        return "fp32"
    raise ValueError(f"moe_staged_nax: unsupported dtype {dtype!r}")


def _require_gpu(op_name: str) -> None:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            f"moe_staged_nax.{op_name} requires the Metal GPU device "
            f"(default_device={mx.default_device()!r}, metal_available={mx.metal.is_available()})"
        )


def available() -> bool:
    """True when Metal GPU + Apple10/M5+ NAX are active and fallback is not forced."""

    if nax_detect.gpu_family_fallback_forced():
        return False
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and nax_detect.nax_available()
    )


def _smode_active() -> bool:
    try:
        from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

        if smode_nax_verify_active():
            return True
    except Exception:
        pass
    return False


def enabled(*, smode: bool = False) -> bool:
    """True when Class C staged NAX MoE kernels may run (active S-Mode only)."""

    if not available():
        return False
    raw = os.environ.get(ENV_MOE_STAGED_NAX, "").strip().lower()
    if raw in _FALSY:
        return False
    return bool(smode or _smode_active())


def _valid_packing(mode: str, bits: int, group_size: int) -> bool:
    m = str(mode)
    b = int(bits)
    g = int(group_size)
    if m == "lut4_lm":
        return b == 4 and g == 32
    if m == "affine":
        return b in (4, 8) and g in (32, 64)
    return False


def serves(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    *,
    routed_mode: str,
    routed_bits: int,
    routed_group: int,
    down_mode: str,
    down_bits: int,
    down_group: int,
    dtype: Any,
) -> bool:
    """Return True iff staged NAX MoE kernels serve this exact geometry and packing."""

    if nax_detect.gpu_family_fallback_forced():
        return False
    m = int(rows)
    h = int(hidden)
    ni = int(inter)
    tk = int(top_k)
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if not (MIN_TOP_K <= tk <= MAX_TOP_K):
        return False
    if m * tk > MAX_PAIRS:
        return False
    if h <= 0 or (h % MOE_BN) != 0:
        return False
    if ni <= 0 or (ni % MOE_BN) != 0:
        return False
    if dtype not in SUPPORTED_DTYPES:
        return False
    if not _valid_packing(routed_mode, routed_bits, routed_group):
        return False
    if not _valid_packing(down_mode, down_bits, down_group):
        return False
    # 4-bit down stages weights in FP16; reject mixed 8b BF16 gate_up + 4b down
    # to prevent unscaled SwiGLU magnitudes exceeding half range if staged in half.
    if dtype == mx.bfloat16 and int(routed_bits) == 8 and int(down_bits) == 4:
        return False
    return True


def tg_memory_bytes(
    kernel: str,
    *,
    metal4: bool = True,
    out_h32: bool = False,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
    rows: int = 8,
    mode: Optional[str] = None,
    top_k: Optional[int] = None,
    bn: int = MOE_FUSED_DOWN_BN,
    use_slot: Optional[bool] = None,
) -> int:
    """Return static threadgroup SRAM footprint in bytes for a kernel variant.

    When ``mode`` is omitted, returns the base staging struct footprint
    (preserving legacy contract assertions). Pass ``mode="lut4_lm"`` (and
    ``top_k`` for ``down_fused``) to include the 1 KiB ``half2`` pair LUT,
    disjoint ``slot_acc`` buffer, and parallel work-stealing metadata.
    """

    _ = out_h32
    lut_extra = LM4_PAIR_LUT_BYTES if mode == "lut4_lm" else 0
    if kernel == "fwht32_prerotate":
        return 0
    if kernel == "gate_up_glu":
        if metal4:
            # 4 simdgroups (2x16 gate, 2x16 up) x double-buffered 16x32 16-bit weight tile (2048 B/SG).
            # Epilogue unions float park[2][16*32] (4096 B) inside the same 8192 B storage.
            return 4 * (2 * 16 * 32 * 2) + lut_extra
        # Metal 3.1 portable fallback: float park[2][2*32] to combine gate and up across 4 SGs.
        return 2 * 2 * 32 * 4 + lut_extra
    if kernel == "down":
        if not metal4:
            return lut_extra
        scores_bytes = 64 if accumulate == "atomic" else 0
        if use_int8_nax:
            # int8_t xq[2][16*64] (2048) + int8_t wq[2][32*64] (4096)
            # + float sw[2][32] (256) + float off[2][32] (256)
            # + float sa[2][16] (128) + float sum_x[2][16] (128)
            # + uint32_t pair_idx[16] (64) + optional float scores[16] (64)
            return 2048 + 4096 + 256 + 256 + 128 + 128 + 64 + scores_bytes
        # Device-A direct c16_u4: 4 simdgroups x double-buffered 16x32 16-bit weight tile (2048 B/SG).
        # Epilogue reuses w[sg][0] for pair_idx[16] (+ optional scores[16]).
        return 4 * (2 * 16 * 32 * 2) + lut_extra
    if kernel == "down_fused":
        m = int(rows)
        eff_bn = int(bn)
        if eff_bn not in SUPPORTED_DNF_BN:
            raise ValueError(f"moe_staged_nax: down_fused bn must be in {SUPPORTED_DNF_BN}, got {eff_bn}")
        if not (MIN_ROWS <= m <= DOWN_FUSED_MAX_ROWS):
            raise ValueError(
                f"moe_staged_nax: down_fused rows must be in [{MIN_ROWS}, {DOWN_FUSED_MAX_ROWS}], got {m}"
            )
        if top_k is not None:
            pairs = m * int(top_k)
            if pairs > DOWN_FUSED_MAX_PAIRS:
                raise ValueError(
                    f"moe_staged_nax: down_fused pairs={pairs} exceeds {DOWN_FUSED_MAX_PAIRS}"
                )
            slot = (pairs <= DOWN_FUSED_SLOT_MAX_PAIRS) if use_slot is None else (bool(use_slot) and pairs <= DOWN_FUSED_SLOT_MAX_PAIRS)
            acc_bytes = (pairs * eff_bn * 4) if slot else (4 * m * eff_bn * 4)
            sched_bytes = ((pairs + 15) // 16) * 16 + (8 if slot else 4)
        else:
            acc_bytes = 4 * m * eff_bn * 4
            sched_bytes = 0
        if (not metal4) or eff_bn == MOE_FUSED_DOWN_BN_DUAL_DIE:
            return acc_bytes + lut_extra + sched_bytes
        # 4 simdgroups x double-buffered 16x32 16-bit weight tile (8192 B) + accumulator.
        return 4 * (2 * 16 * 32 * 2) + acc_bytes + lut_extra + sched_bytes
    raise ValueError(f"moe_staged_nax: unknown kernel name {kernel!r}")


def _slice_indirect_grid(
    indirect_grid: Optional[mx.array],
    *,
    is_down: bool,
    op_name: str,
) -> Optional[mx.array]:
    """Validate and return a zero-copy ``(3,) uint32`` indirect dispatch view."""

    if indirect_grid is None:
        return None
    if indirect_grid.dtype != mx.uint32:
        raise ValueError(
            f"{op_name}: indirect_grid must be uint32, got {indirect_grid.dtype}"
        )
    shape = tuple(indirect_grid.shape)
    if shape == (3,):
        return indirect_grid
    if shape == (INDIRECT_GRID_U32,):
        return indirect_grid[3:6] if is_down else indirect_grid[0:3]
    raise ValueError(
        f"{op_name}: indirect_grid must be (3,) or ({INDIRECT_GRID_U32},) uint32, got {shape}"
    )


# ---------------------------------------------------------------------------
# Pure-MLX CPU/GPU reference helper for FWHT-32
# ---------------------------------------------------------------------------


def fwht32_prerotate_rows_ref(
    x: mx.array,
    signs: Optional[mx.array] = None,
    *,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Exact pure-MLX float32 reference for ``fwht32_prerotate_rows`` (safe on CPU)."""

    if x.ndim != 2:
        raise ValueError(f"fwht32_prerotate_rows: expected 2D [M, K] input, got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"fwht32_prerotate_rows: K must be a positive multiple of 32, got {k}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported x.dtype {x.dtype!r}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported out_dtype {target_dtype!r}")
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != k or signs.dtype != mx.int8:
            raise ValueError(
                f"fwht32_prerotate_rows: signs must be ({k},) int8, got {tuple(signs.shape)} {signs.dtype}"
            )
    if m == 0:
        return mx.zeros((0, k), dtype=target_dtype)
    y = x.astype(mx.float32)
    if signs is not None:
        y = y * signs.astype(mx.float32)
    nb = k // 32
    y = y.reshape(m, nb, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(m, nb, 32 // (2 * stride), 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(m, nb, 32)
        stride *= 2
    y = y.reshape(m, k) * (1.0 / math.sqrt(32.0))
    return y.astype(target_dtype)


# ---------------------------------------------------------------------------
# Shared Metal header primitives (zero lambdas, Metal 3.1 & Metal 4.0 clean)
# ---------------------------------------------------------------------------

_METAL_MPP_GUARD = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_HAS_METAL4_MPP 0
#endif

using namespace metal;
"""

_LM4_LUT_HDR = """
#ifndef MTPLX_LM4_LUT16_DEFINED
#define MTPLX_LM4_LUT16_DEFINED
constant half kLm4Lut16[16] = {
    0.12841796875h,  0.387939453125h,  0.65673828125h,  0.9423828125h,
    1.255859375h,    1.6181640625h,    2.068359375h,    2.732421875h,
   -0.12841796875h, -0.387939453125h, -0.65673828125h, -0.9423828125h,
   -1.255859375h,   -1.6181640625h,   -2.068359375h,   -2.732421875h
};
#endif
"""

_FWHT_HDR = """
#ifndef MTPLX_FWHT32_DEFINED
#define MTPLX_FWHT32_DEFINED
constant constexpr float kInvSqrt32 = 0.17677669529663687f;

inline float mtplx_fwht32_lane(float v, uint lane) {
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 5u; ++step) {
    const uint mask = 1u << step;
    const float peer = simd_shuffle_xor(v, ushort(mask));
    v = ((lane & mask) != 0u) ? (peer - v) : (v + peer);
  }
  return v * kInvSqrt32;
}
#endif
"""

_COMMON_MATH_HDR = """
inline bool mtplx_is_nan_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool mtplx_is_finite_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7FFFFFFFu) < 0x7F800000u;
}

inline float mtplx_quiet_nan_f32() {
  return as_type<float>(0x7FC00000u);
}

inline float mtplx_silu_f32(float g) {
  if (g < -88.0f) {
    return 0.0f;
  }
  return g / (1.0f + metal::precise::exp(-g));
}

inline float mtplx_reduce4_xor(float v) {
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  return v;
}

inline float mtplx_reduce8_xor(float v) {
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  v += simd_shuffle_xor(v, ushort(4u));
  return v;
}

inline float2 mtplx_load_float2(const device half* ptr) {
  return float2(*reinterpret_cast<const device half2*>(ptr));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline float2 mtplx_load_float2(const device bfloat* ptr) {
  const uint32_t raw = *reinterpret_cast<const device uint32_t*>(ptr);
  return float2(as_type<vec<bfloat, 2>>(raw));
}
#endif
"""

_LM4_UNPACK_AND_DOT_HDR = _LM4_LUT_HDR + """
// Precompute 256-entry (low-nibble, high-nibble) half2 pair LUT (1 KiB SRAM)
// once per threadgroup so each packed byte decodes two weights in one TG read.
inline void mtplx_init_lm4_pair_lut(threadgroup half2* pair_lut, uint tid) {
  const uint b0 = tid;
  const uint b1 = tid + 128u;
  pair_lut[b0] = half2(kLm4Lut16[b0 & 15u], kLm4Lut16[b0 >> 4u]);
  pair_lut[b1] = half2(kLm4Lut16[b1 & 15u], kLm4Lut16[b1 >> 4u]);
}

inline void mtplx_unpack_lm4_32_half(
    uint4 p,
    half sc,
    threadgroup half* dst,
    const threadgroup half2* pair_lut) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const half4 v0 = sc4 * half4(pair_lut[b.x], pair_lut[b.y]);
    const half4 v1 = sc4 * half4(pair_lut[b.z], pair_lut[b.w]);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

template <typename XT>
inline float mtplx_dot_lm4_32_1r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    d0 = fma(float4(half4(pair_lut[b.x], pair_lut[b.y])), float4(x0[wi * 2u + 0u]), d0);
    d0 = fma(float4(half4(pair_lut[b.z], pair_lut[b.w])), float4(x0[wi * 2u + 1u]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_dot_lm4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const float4 w0 = float4(half4(pair_lut[b.x], pair_lut[b.y]));
    d0 = fma(w0, float4(x0[wi * 2u + 0u]), d0);
    d1 = fma(w0, float4(x1[wi * 2u + 0u]), d1);
    const float4 w1 = float4(half4(pair_lut[b.z], pair_lut[b.w]));
    d0 = fma(w1, float4(x0[wi * 2u + 1u]), d0);
    d1 = fma(w1, float4(x1[wi * 2u + 1u]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}
"""

_AFFINE_UNPACK_AND_DOT_HDR = """
inline void mtplx_unpack_aff4_32_half(uint4 p, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const half4 v0 = fma(half4(
        half((w >> 0u) & 15u),
        half((w >> 4u) & 15u),
        half((w >> 8u) & 15u),
        half((w >> 12u) & 15u)), sc4, bi4);
    const half4 v1 = fma(half4(
        half((w >> 16u) & 15u),
        half((w >> 20u) & 15u),
        half((w >> 24u) & 15u),
        half((w >> 28u) & 15u)), sc4, bi4);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

inline void mtplx_unpack_aff8_32_half(uint4 p0, uint4 p1, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  d8[0] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.x)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.y)), sc4, bi4)));
  d8[1] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.z)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.w)), sc4, bi4)));
  d8[2] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.x)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.y)), sc4, bi4)));
  d8[3] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.z)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.w)), sc4, bi4)));
}

// Single-round FP32 FMA -> bfloat4: avoids half 65504 overflow, subnormal scale
// underflow, and intermediate bfloat cancellation near zero.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline void mtplx_unpack_aff8_32_bfloat(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    threadgroup bfloat* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const float4 sc4 = float4(sc);
  const float4 bi4 = float4(bi);
  const vec<bfloat, 4> v0 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.x)), sc4, bi4));
  const vec<bfloat, 4> v1 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.y)), sc4, bi4));
  const vec<bfloat, 4> v2 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.z)), sc4, bi4));
  const vec<bfloat, 4> v3 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.w)), sc4, bi4));
  const vec<bfloat, 4> v4 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.x)), sc4, bi4));
  const vec<bfloat, 4> v5 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.y)), sc4, bi4));
  const vec<bfloat, 4> v6 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.z)), sc4, bi4));
  const vec<bfloat, 4> v7 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.w)), sc4, bi4));
  d8[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  d8[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
  d8[2] = uint4(as_type<uint2>(v4), as_type<uint2>(v5));
  d8[3] = uint4(as_type<uint2>(v6), as_type<uint2>(v7));
}
#endif

inline float mtplx_dot_aff4_32_1r_pre(
    uint4 p,
    const thread float4* xe,
    const thread float4* xo) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 bb = as_type<uchar4>(ws[wi]);
    d0 = fma(float4(bb & uchar4(0x0fu)), xe[wi], d0);
    d0 = fma(float4(bb >> 4u), xo[wi], d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float mtplx_dot_aff4_32_1r(uint4 p, const thread vec<XT, 4>* x0) {
  float4 xe[4];
  float4 xo[4];
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const float4 a = float4(x0[wi * 2u + 0u]);
    const float4 b = float4(x0[wi * 2u + 1u]);
    xe[wi] = float4(a.x, a.z, b.x, b.z);
    xo[wi] = float4(a.y, a.w, b.y, b.w);
  }
  return mtplx_dot_aff4_32_1r_pre(p, xe, xo);
}

template <typename XT>
inline float2 mtplx_dot_aff4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 bb = as_type<uchar4>(ws[wi]);
    const float4 we = float4(bb & uchar4(0x0fu));
    const float4 wo = float4(bb >> 4u);
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 b0 = float4(x0[wi * 2u + 1u]);
    const float4 a1 = float4(x1[wi * 2u + 0u]);
    const float4 b1 = float4(x1[wi * 2u + 1u]);
    d0 = fma(we, float4(a0.x, a0.z, b0.x, b0.z), d0);
    d0 = fma(wo, float4(a0.y, a0.w, b0.y, b0.w), d0);
    d1 = fma(we, float4(a1.x, a1.z, b1.x, b1.z), d1);
    d1 = fma(wo, float4(a1.y, a1.w, b1.y, b1.w), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}

template <typename XT>
inline float mtplx_dot_aff8_32_1r(uint4 p0, uint4 p1, const thread vec<XT, 4>* x0) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    d0 = fma(float4(as_type<uchar4>(ws[wi])), float4(x0[wi]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_dot_aff8_32_2r(
    uint4 p0,
    uint4 p1,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const float4 q = float4(as_type<uchar4>(ws[wi]));
    d0 = fma(q, float4(x0[wi]), d0);
    d1 = fma(q, float4(x1[wi]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}
"""

_X32_VEC_HDR = """
inline void mtplx_load_x32_vec4(const device half* ptr, thread half4* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<half4>(v.xy);
    dst[i * 2u + 1u] = as_type<half4>(v.zw);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline void mtplx_load_x32_vec4(const device bfloat* ptr, thread vec<bfloat, 4>* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<vec<bfloat, 4>>(v.xy);
    dst[i * 2u + 1u] = as_type<vec<bfloat, 4>>(v.zw);
  }
}
#endif

template <typename XT>
inline float mtplx_sum_x32_vec4(const thread vec<XT, 4>* xv) {
  float4 s = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    s += float4(xv[i]);
  }
  return (s.x + s.y) + (s.z + s.w);
}
"""

_BUCKET_SORT_DESC_HDR = """
// Convergent 32-lane 1-pass bucket sort ordering non-empty experts (0..nu-1)
// into descending token-count buckets: [>=9, 5..8, 3..4, 2, 1]. Drops cnt == 0
// upfront so work_order holds valid indices [0..*valid_count - 1] with nu <= 256.
inline void mtplx_bucket_sort_desc_sg0(
    const device uint32_t* pair_offsets,
    uint32_t nu,
    uint lane,
    threadgroup uint8_t* work_order,
    threadgroup uint32_t* valid_count) {
  uint8_t bkt_m[8];
  uint32_t bcnt[5] = {0u, 0u, 0u, 0u, 0u};
  const uint32_t n_chunks = (nu + 31u) >> 5u;
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    const uint32_t g = ch * 32u + lane;
    uint32_t bk = 5u;
    if (g < nu) {
      const uint32_t c = pair_offsets[g + 1u] - pair_offsets[g];
      bk = (c >= 9u) ? 0u : ((c >= 5u) ? 1u : ((c >= 3u) ? 2u : ((c == 2u) ? 3u : ((c == 1u) ? 4u : 5u))));
    }
    bkt_m[ch] = uint8_t(bk);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0u; b < 5u; ++b) {
      const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bk == b)));
      bcnt[b] += popcount(m);
    }
  }
  uint32_t boff[5];
  uint32_t run = 0u;
  #pragma clang loop unroll(full)
  for (uint32_t b = 0u; b < 5u; ++b) {
    boff[b] = run;
    run += bcnt[b];
  }
  if (lane == 0u) {
    *valid_count = run;
  }
  const uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    const uint32_t g = ch * 32u + lane;
    const uint32_t bk = uint32_t(bkt_m[ch]);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0u; b < 5u; ++b) {
      const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bk == b)));
      if (bk == b) {
        work_order[boff[b] + popcount(m & lower_mask)] = uint8_t(g);
      }
      boff[b] += popcount(m);
    }
  }
}
"""


def _col_lpc_params(k_dim: int, sg_cols: int) -> tuple[int, int, int, int, int, int, str, bool]:
    """Choose lanes-per-column for zero-spill coalesced SIMD column-dot.

    For 16 cols/SG with ``k_dim % 256 == 0``, 8 adjacent lanes read a full
    128-byte cache line (4-bit) or 256 bytes (8-bit) with ``p_cnt == 4``
    accumulators per row. Smaller or non-256-multiple ``k_dim`` (and 32-col
    INT8 fallback) uses 4 lanes/col.
    """

    if sg_cols in (8, 16) and (k_dim % 256) == 0:
        return (8, 3, 7, 256, 4, sg_cols // 4, "mtplx_reduce8_xor", True)
    return (4, 2, 3, 128, 8, sg_cols // 8, "mtplx_reduce4_xor", (k_dim % 128) == 0)


def _col_hoisted_p_loops(
    *,
    mode: str,
    bits: int,
    p_cnt: int,
    c_par: int,
    k_mult_step: bool,
    k_sym: str,
    w_name: str,
    s_name: str,
    b_name: str,
    col_base_expr: str,
    two_rows: bool,
) -> str:
    """Emit hoisted weight/scale loads + dot updates for ``p_cnt`` columns per lane.

    For 4-bit weights, hoists all ``p_cnt`` (2 or 4) ``uint4`` loads before the
    dot loop (up to 4 x 128 B = 512 B concurrent DRAM burst per simdgroup).
    For 8-bit weights, hoists in pairs of 2 (4 ``uint4``s = 512 B concurrent
    burst without inflating live register pressure).
    """

    is_lut4 = mode == "lut4_lm"
    if bits == 4:
        load_expr = (
            f"mtplx_stream_load(reinterpret_cast<const device uint4*>("
            f"{w_name} + exp_w_off + col_w * uint64_t(PACKED_K) + uint64_t(k >> 3u)))"
            if k_mult_step
            else f"((k0 + 128u <= {k_sym}) ? mtplx_stream_load(wptr) : *wptr)"
        )
        wptr_line = (
            ""
            if k_mult_step
            else f"const device uint4* wptr = reinterpret_cast<const device uint4*>("
            f"{w_name} + exp_w_off + col_w * uint64_t(PACKED_K) + uint64_t(k >> 3u));\n      "
        )
        if is_lut4:
            dot_body = (
                "const float2 dw = mtplx_dot_lm4_32_2r(wps[p], x0, x1, pair_lut);\n"
                "      acc0[p] = fma(scs[p], dw.x, acc0[p]);\n"
                "      acc1[p] = fma(scs[p], dw.y, acc1[p]);"
                if two_rows
                else "acc[p] = fma(scs[p], mtplx_dot_lm4_32_1r(wps[p], x0, pair_lut), acc[p]);"
            )
            return f"""    uint4 wps[{p_cnt}];
    float scs[{p_cnt}];
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint64_t col_w = {col_base_expr} + uint64_t(p * {c_par}u + lane_col);
      {wptr_line}wps[p] = {load_expr};
      scs[p] = float({s_name}[exp_s_off + col_w * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
    }}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      {dot_body}
    }}"""
        pre_x = (
            ""
            if two_rows
            else (
                "    float4 xe0[4];\n"
                "    float4 xo0[4];\n"
                "    #pragma clang loop unroll(full)\n"
                "    for (uint32_t wi = 0u; wi < 4u; ++wi) {\n"
                "      const float4 xa = float4(x0[wi * 2u + 0u]);\n"
                "      const float4 xb = float4(x0[wi * 2u + 1u]);\n"
                "      xe0[wi] = float4(xa.x, xa.z, xb.x, xb.z);\n"
                "      xo0[wi] = float4(xa.y, xa.w, xb.y, xb.w);\n"
                "    }\n"
            )
        )
        dot_body = (
            "const float2 dw = mtplx_dot_aff4_32_2r(wps[p], x0, x1);\n"
            "      acc0[p] = fma(scs[p], dw.x, fma(bis[p], xs0, acc0[p]));\n"
            "      acc1[p] = fma(scs[p], dw.y, fma(bis[p], xs1, acc1[p]));"
            if two_rows
            else "acc[p] = fma(scs[p], mtplx_dot_aff4_32_1r_pre(wps[p], xe0, xo0), fma(bis[p], xs0, acc[p]));"
        )
        return f"""{pre_x}    uint4 wps[{p_cnt}];
    float scs[{p_cnt}];
    float bis[{p_cnt}];
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint64_t col_w = {col_base_expr} + uint64_t(p * {c_par}u + lane_col);
      {wptr_line}wps[p] = {load_expr};
      const uint64_t soff = exp_s_off + col_w * uint64_t(NUM_GROUPS) + uint64_t(grp);
      scs[p] = float({s_name}[soff]);
      bis[p] = float({b_name}[soff]);
    }}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      {dot_body}
    }}"""

    # 8-bit affine: hoist 2 columns at a time (4 x uint4 = 512 B burst, zero spill).
    dot_body_8 = (
        "const float2 dw = mtplx_dot_aff8_32_2r(wp0[q], wp1[q], x0, x1);\n"
        "        acc0[pb + q] = fma(scs[q], dw.x, fma(bis[q], xs0, acc0[pb + q]));\n"
        "        acc1[pb + q] = fma(scs[q], dw.y, fma(bis[q], xs1, acc1[pb + q]));"
        if two_rows
        else "acc[pb + q] = fma(scs[q], mtplx_dot_aff8_32_1r(wp0[q], wp1[q], x0), fma(bis[q], xs0, acc[pb + q]));"
    )
    if (p_cnt % 2) == 0:
        return f"""    #pragma clang loop unroll(full)
    for (uint32_t pb = 0u; pb < {p_cnt}u; pb += 2u) {{
      uint4 wp0[2];
      uint4 wp1[2];
      float scs[2];
      float bis[2];
      #pragma clang loop unroll(full)
      for (uint32_t q = 0u; q < 2u; ++q) {{
        const uint64_t col_w = {col_base_expr} + uint64_t((pb + q) * {c_par}u + lane_col);
        const device uint4* wptr = reinterpret_cast<const device uint4*>(
            {w_name} + exp_w_off + col_w * uint64_t(PACKED_K) + uint64_t(k >> 2u));
        wp0[q] = mtplx_stream_load(wptr);
        wp1[q] = mtplx_stream_load(wptr + 1u);
        const uint64_t soff = exp_s_off + col_w * uint64_t(NUM_GROUPS) + uint64_t(grp);
        scs[q] = float({s_name}[soff]);
        bis[q] = float({b_name}[soff]);
      }}
      #pragma clang loop unroll(full)
      for (uint32_t q = 0u; q < 2u; ++q) {{
        {dot_body_8}
      }}
    }}"""
    single_dot = (
        "const float2 dw = mtplx_dot_aff8_32_2r(wp0, wp1, x0, x1);\n"
        "      acc0[p] = fma(sc_w, dw.x, fma(bi_w, xs0, acc0[p]));\n"
        "      acc1[p] = fma(sc_w, dw.y, fma(bi_w, xs1, acc1[p]));"
        if two_rows
        else "acc[p] = fma(sc_w, mtplx_dot_aff8_32_1r(wp0, wp1, x0), fma(bi_w, xs0, acc[p]));"
    )
    return f"""    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint64_t col_w = {col_base_expr} + uint64_t(p * {c_par}u + lane_col);
      const device uint4* wptr = reinterpret_cast<const device uint4*>(
          {w_name} + exp_w_off + col_w * uint64_t(PACKED_K) + uint64_t(k >> 2u));
      const uint4 wp0 = mtplx_stream_load(wptr);
      const uint4 wp1 = mtplx_stream_load(wptr + 1u);
      const uint64_t soff = exp_s_off + col_w * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc_w = float({s_name}[soff]);
      const float bi_w = float({b_name}[soff]);
      {single_dot}
    }}"""


def _nax_weight_snippets(
    mode: str,
    bits: int,
    group_size: int,
    stage_bf16: bool,
    sc_t: str,
    stage_expr: str,
    *,
    biases_name: str,
) -> tuple[str, str, str, str, str]:
    """Return ``(b_ptr, decl, fetch_init, fetch_next, unpack)`` for 2-lane/col c16_u4 staging.

    Each pair of adjacent lanes (``lr_w = lane >> 1``, ``ls_w = lane & 1``)
    issues contiguous nontemporal ``uint4`` weight loads for consecutive
    32-element K-steps ``s`` and ``s + 1`` (32 B contiguous for 4-bit, 64 B for
    8-bit). Requires ``K_STEPS`` even (guaranteed by ``K % 64 == 0``).
    """

    is_lut4 = mode == "lut4_lm"
    grp_init = "0u" if group_size == 64 else "ls_w"
    grp_next = "(s_next >> 1u)" if group_size == 64 else "(s_next + ls_w)"

    if is_lut4:
        return (
            "",
            "uint4 w_cur; half sc_cur;",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + ls_w * 4u));\n"
            f"  sc_cur = half(float(s_row[{grp_init}]));",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 4u));\n"
            f"      sc_cur = half(float(s_row[{grp_next}]));",
            f"mtplx_unpack_lm4_32_half(w_cur, sc_cur, {stage_expr}, pair_lut);",
        )
    if bits == 4:
        return (
            f"const device {sc_t}* b_row = {biases_name} + exp_s_off + col_l * uint64_t(NUM_GROUPS);",
            "uint4 w_cur; half sc_cur; half bi_cur;",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + ls_w * 4u));\n"
            f"  sc_cur = half(float(s_row[{grp_init}]));\n"
            f"  bi_cur = half(float(b_row[{grp_init}]));",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 4u));\n"
            f"      {{ const uint32_t gn = {grp_next}; sc_cur = half(float(s_row[gn])); bi_cur = half(float(b_row[gn])); }}",
            f"mtplx_unpack_aff4_32_half(w_cur, sc_cur, bi_cur, {stage_expr});",
        )
    sc_nax_t = "float" if stage_bf16 else "half"
    cast_fn = "float" if stage_bf16 else "half(float"
    cast_end = "" if stage_bf16 else ")"
    unpack_fn = "mtplx_unpack_aff8_32_bfloat" if stage_bf16 else "mtplx_unpack_aff8_32_half"
    return (
        f"const device {sc_t}* b_row = {biases_name} + exp_s_off + col_l * uint64_t(NUM_GROUPS);",
        f"uint4 w_cur0; uint4 w_cur1; {sc_nax_t} sc_cur; {sc_nax_t} bi_cur;",
        f"const device uint4* wf0 = reinterpret_cast<const device uint4*>(w_row + ls_w * 8u);\n"
        f"  w_cur0 = mtplx_stream_load(wf0);\n"
        f"  w_cur1 = mtplx_stream_load(wf0 + 1u);\n"
        f"  sc_cur = {cast_fn}(s_row[{grp_init}]){cast_end};\n"
        f"  bi_cur = {cast_fn}(b_row[{grp_init}]){cast_end};",
        f"const device uint4* wfn = reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 8u);\n"
        f"      w_cur0 = mtplx_stream_load(wfn);\n"
        f"      w_cur1 = mtplx_stream_load(wfn + 1u);\n"
        f"      {{ const uint32_t gn = {grp_next}; sc_cur = {cast_fn}(s_row[gn]){cast_end}; bi_cur = {cast_fn}(b_row[gn]){cast_end}; }}",
        f"{unpack_fn}(w_cur0, w_cur1, sc_cur, bi_cur, {stage_expr});",
    )


# ---------------------------------------------------------------------------
# 1. FWHT-32 Pre-Rotation Kernel (zero TG memory, zero barriers)
# ---------------------------------------------------------------------------


def _fwht32_sources(
    rows: int,
    k_dim: int,
    in_dtype: Any,
    out_dtype: Any,
    *,
    has_signs: bool,
) -> tuple[str, str]:
    _ = _metal_type(in_dtype)
    out_t = _metal_type(out_dtype)
    num_blocks = k_dim // 32
    sign_mul = "v *= float(signs[col]);" if has_signs else ""
    header = (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup>\n"
        "using namespace metal;\n"
        + _FWHT_HDR
    )
    source = f"""
  const uint32_t blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint32_t row = threadgroup_position_in_grid.y;
  if (row >= {rows}u || blk >= {num_blocks}u) {{
    return;
  }}
  const uint lane = thread_index_in_simdgroup;
  const uint32_t col = blk * 32u + lane;
  const uint64_t off = uint64_t(row) * uint64_t({k_dim}u) + uint64_t(col);
  float v = float(x[off]);
  {sign_mul}
  v = mtplx_fwht32_lane(v, lane);
  {'v = ((as_type<uint>(v) & 0x7f800000u) != 0x7f800000u) ? clamp(v, -65504.0f, 65504.0f) : v;' if (out_dtype == mx.float16) else ''}
  out[off] = {out_t}(v);
"""
    return header, source


def standalone_fwht32_metal(
    rows: int,
    k_dim: int,
    in_dtype: Any = mx.bfloat16,
    out_dtype: Any = mx.bfloat16,
    *,
    has_signs: bool = True,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``fwht32_prerotate_rows``."""

    in_t = _metal_type(in_dtype)
    out_t = _metal_type(out_dtype)
    hdr, body = _fwht32_sources(int(rows), int(k_dim), in_dtype, out_dtype, has_signs=bool(has_signs))
    params = [f"    const device {in_t}* x [[buffer(0)]]"]
    slot = 1
    if has_signs:
        params.append(f"    const device int8_t* signs [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({FWHT_THREADS})]]\n"
        "void mtplx_fwht32_prerotate_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=64)
def _fwht32_kernel(
    rows: int,
    k_dim: int,
    in_dtype: Any,
    out_dtype: Any,
    has_signs: bool,
):
    header, source = _fwht32_sources(rows, k_dim, in_dtype, out_dtype, has_signs=has_signs)
    input_names = ["x", "signs"] if has_signs else ["x"]
    sg_tag = "_sg" if has_signs else ""
    name = (
        f"mtplx_fwht32_prerotate_m{rows}_k{k_dim}"
        f"_{_dtype_tag(in_dtype)}_{_dtype_tag(out_dtype)}{sg_tag}"
    )
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )
    num_blocks = k_dim // 32
    gx_tgs = (num_blocks + 3) // 4
    return kern, (gx_tgs * FWHT_THREADS, rows, 1)


def fwht32_prerotate_rows(
    x: mx.array,
    signs: Optional[mx.array] = None,
    *,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Apply block-32 orthonormal Sylvester WHT ``H_32 D_s / sqrt(32)`` to ``[M, K]``.

    Runs as one zero-barrier, zero-TG-memory ``simd_shuffle_xor`` Metal kernel
    so ``gate_up`` consumes pre-rotated activations without redundant inline
    butterflies.
    """

    if x.ndim != 2:
        raise ValueError(f"fwht32_prerotate_rows: expected 2D [M, K] input, got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"fwht32_prerotate_rows: K must be a positive multiple of 32, got {k}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported x.dtype {x.dtype!r}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported out_dtype {target_dtype!r}")
    has_signs = signs is not None
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != k or signs.dtype != mx.int8:
            raise ValueError(
                f"fwht32_prerotate_rows: signs must be ({k},) int8, got {tuple(signs.shape)} {signs.dtype}"
            )
    if m == 0:
        return mx.zeros((0, k), dtype=target_dtype)
    _require_gpu("fwht32_prerotate_rows")
    kern, grid = _fwht32_kernel(m, k, x.dtype, target_dtype, has_signs)
    inputs = [x, signs] if signs is not None else [x]
    (out,) = kern(
        inputs=inputs,
        grid=grid,
        threadgroup=(FWHT_THREADS, 1, 1),
        output_shapes=[(m, k)],
        output_dtypes=[target_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Zero-Gather (M <= 16) / Chunked-Gather (M = 17..64) Hybrid Staged NAX
#    Gate + Up + SwiGLU Kernel (BN = 32 cols/TG, 8 KiB fixed TG SRAM)
# ---------------------------------------------------------------------------


def _gather_x_grouped_sources(
    pairs: int,
    hidden: int,
    top_k: int,
    x_dtype: Any,
) -> tuple[str, str]:
    _ = _metal_type(x_dtype)
    header = "#include <metal_stdlib>\nusing namespace metal;\n"
    source = f"""
  const uint32_t pos = threadgroup_position_in_grid.x;
  if (pos >= {int(pairs)}u) {{
    return;
  }}
  const uint32_t row = pair_indices[pos] / {int(top_k)}u;
  const device uint4* src = reinterpret_cast<const device uint4*>(
      x_rot + uint64_t(row) * uint64_t({int(hidden)}u));
  device uint4* dst = reinterpret_cast<device uint4*>(
      x_grouped + uint64_t(pos) * uint64_t({int(hidden)}u));
  constexpr uint32_t VEC_COUNT = {int(hidden) // 8}u;
  for (uint32_t v = thread_position_in_threadgroup.x; v < VEC_COUNT; v += {MOE_THREADS}u) {{
    dst[v] = src[v];
  }}
"""
    return header, source


def standalone_gather_x_grouped_metal(
    pairs: int,
    hidden: int,
    top_k: int,
    x_dtype: Any = mx.bfloat16,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``_gather_x_grouped``."""

    x_t = _metal_type(x_dtype)
    hdr, body = _gather_x_grouped_sources(int(pairs), int(hidden), int(top_k), x_dtype)
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_snax_gather_x_check(\n"
        f"    const device {x_t}* x_rot [[buffer(0)]],\n"
        "    const device uint32_t* pair_indices [[buffer(1)]],\n"
        f"    device {x_t}* x_grouped [[buffer(2)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]\n"
        ") {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=64)
def _gather_x_grouped_kernel(pairs: int, hidden: int, top_k: int, x_dtype: Any):
    header, source = _gather_x_grouped_sources(pairs, hidden, top_k, x_dtype)
    name = f"mtplx_moe_snax_gather_x_p{pairs}_h{hidden}_k{top_k}_{_dtype_tag(x_dtype)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x_rot", "pair_indices"],
        output_names=["x_grouped"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def _gather_x_grouped(x_rot: mx.array, pair_indices: mx.array, top_k: int) -> mx.array:
    pairs = int(pair_indices.shape[0])
    hidden = int(x_rot.shape[1])
    kern = _gather_x_grouped_kernel(MAX_PAIRS, hidden, int(top_k), x_rot.dtype)  # one for every width
    (out,) = kern(
        inputs=[x_rot, pair_indices],
        grid=(pairs * MOE_THREADS, 1, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[(pairs, hidden)],
        output_dtypes=[x_rot.dtype],
    )
    return out


def _gate_up_glu_sources(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    x_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    *,
    out_h32: bool,
    has_out_h32_signs: bool,
    column_max_rows: int,
    stream_hint: bool,
    use_indirect: bool = False,
) -> tuple[str, str]:
    is_lut4 = mode == "lut4_lm"
    stage_bf16 = (not is_lut4) and bits == 8 and x_dtype == mx.bfloat16
    stage_t = "bfloat" if stage_bf16 else "half"
    w_mem = "w_bf" if stage_bf16 else "w"
    x_t = _metal_type(x_dtype)
    sc_t = _metal_type(scale_dtype)
    out_t = _metal_type(out_dtype)
    m = int(rows)
    grouped_x = m > 16
    tile_r = 8 if m <= 8 else 16
    dyn_rows = m != tile_r
    slice_col = "dynamic_extent" if dyn_rows else str(tile_r)
    packed_k = (hidden * bits) // 32
    num_groups = hidden // group_size
    k_steps = hidden // 32
    _lpc, lpc_shift, lpc_mask, k_step_col, c_par, p_cnt, red_fn, k_mult_step = _col_lpc_params(
        hidden, 16
    )
    acc_zero_init = ", ".join(["0.0f"] * p_cnt)
    g_shift = 5 if group_size == 32 else 6
    use_h32 = bool(out_h32)
    use_signs = bool(use_h32 and has_out_h32_signs)

    bias_param_decl = "" if is_lut4 else f", const device {sc_t}* gu_biases"
    bias_param_call = "" if is_lut4 else ", gu_biases"
    lut_param_decl = ", const threadgroup half2* pair_lut" if is_lut4 else ""
    lut_param_call = ", lm4_pair_lut" if is_lut4 else ""
    lut_tg_decl = "threadgroup half2 lm4_pair_lut[256];" if is_lut4 else ""
    lut_tg_init = (
        "mtplx_init_lm4_pair_lut(lm4_pair_lut, sg * 32u + lane);\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);"
        if is_lut4
        else ""
    )
    lut_static_bytes = LM4_PAIR_LUT_BYTES if is_lut4 else 0

    col_xsum_1r = "" if is_lut4 else "const float xs0 = mtplx_sum_x32_vec4(x0);"
    col_xsum_2r = (
        ""
        if is_lut4
        else "const float xs0 = mtplx_sum_x32_vec4(x0);\n    const float xs1 = mtplx_sum_x32_vec4(x1);"
    )
    col_guard_open = "" if k_mult_step else "if (k < HIDDEN) {"
    col_guard_close = "" if k_mult_step else "}"
    col_p_loop_1r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="HIDDEN",
        w_name="gu_w",
        s_name="gu_scales",
        b_name="gu_biases",
        col_base_expr="branch_col_base",
        two_rows=False,
    )
    col_p_loop_2r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="HIDDEN",
        w_name="gu_w",
        s_name="gu_scales",
        b_name="gu_biases",
        col_base_expr="branch_col_base",
        two_rows=True,
    )

    nax_b_ptr, nax_w_decl, nax_w_init, nax_w_next, nax_w_unpack = _nax_weight_snippets(
        mode,
        bits,
        group_size,
        stage_bf16,
        sc_t,
        f"&tg.{w_mem}[sg][ls_w][lr_w * 32u]",
        biases_name="gu_biases",
    )

    sign_load = "const float sign_v = float(out_h32_signs[n_base + lane]);" if use_signs else ""
    h32_apply = (
        "hv = mtplx_fwht32_lane(hv" + (" * sign_v" if use_signs else "") + ", lane);"
        if use_h32
        else ""
    )

    mode_hdr = _LM4_UNPACK_AND_DOT_HDR if is_lut4 else _AFFINE_UNPACK_AND_DOT_HDR
    fwht_hdr = _FWHT_HDR if use_h32 else ""
    group_guard = (
        "if (group_idx >= indirect_grid[1] || group_idx >= num_unique[0]) {\n    return;\n  }"
        if use_indirect
        else "if (group_idx >= num_unique[0]) {\n    return;\n  }"
    )

    # Written out here: Python 3.11 allows no backslash inside an f-string's braces.
    rows_decl = "" if grouped_x else f"constant constexpr uint32_t ROWS = {m}u;\nconstant constexpr uint32_t TILE_R = {tile_r}u;\n"

    header = f"""{_METAL_MPP_GUARD}
{_m27.stream_load_metal_header(stream_hint)}
{fwht_hdr}
{_COMMON_MATH_HDR}
{mode_hdr}
{_X32_VEC_HDR}

constant constexpr uint32_t HIDDEN = {hidden}u;
constant constexpr uint32_t INTER = {inter}u;
{'' if grouped_x else f'constant constexpr uint32_t TOP_K = {top_k}u;'}
constant constexpr uint32_t PACKED_K = {packed_k}u;
constant constexpr uint32_t NUM_GROUPS = {num_groups}u;
#if MTPLX_HAS_METAL4_MPP
{rows_decl}constant constexpr uint32_t K_STEPS = {k_steps}u;
constant constexpr uint32_t COLUMN_MAX_ROWS = {column_max_rows}u;
#endif

// Single-branch 16-col slice (SG0/2 = gate, SG1/3 = up) coalesced column-dot -> park[sub16*16..+15].
inline void mtplx_gu_half_col_1r(
    const device {x_t}* x_rot,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl},
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t sub_off,
    uint32_t row0,
    uint lane,
    threadgroup float* my_park{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[{p_cnt}] = {{{acc_zero_init}}};
  const device {x_t}* xr0 = x_rot + uint64_t(row0) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{x_t}, 4> x0[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    {col_xsum_1r}
{col_p_loop_1r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc[p] = {red_fn}(acc[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      my_park[sub_off + p * {c_par}u + lane_col] = acc[p];
    }}
  }}
}}

// Single-branch 16-col slice coalesced 2-row dot -> park[row*32 + sub16*16..+15].
inline void mtplx_gu_half_col_2r(
    const device {x_t}* x_rot,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl},
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t sub_off,
    uint32_t row0,
    uint32_t row1,
    uint lane,
    threadgroup float* my_park{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[{p_cnt}] = {{{acc_zero_init}}};
  float acc1[{p_cnt}] = {{{acc_zero_init}}};
  const device {x_t}* xr0 = x_rot + uint64_t(row0) * uint64_t(HIDDEN);
  const device {x_t}* xr1 = x_rot + uint64_t(row1) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{x_t}, 4> x0[8];
    vec<{x_t}, 4> x1[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    mtplx_load_x32_vec4(xr1 + k, x1);
    {col_xsum_2r}
{col_p_loop_2r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc0[p] = {red_fn}(acc0[p]);
    acc1[p] = {red_fn}(acc1[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t lc = sub_off + p * {c_par}u + lane_col;
      my_park[lc] = acc0[p];
      my_park[32u + lc] = acc1[p];
    }}
  }}
}}

#if MTPLX_HAS_METAL4_MPP
union alignas(16) TgGateUpNax {{
  half w[4][2][16 * 32];
  bfloat w_bf[4][2][16 * 32];
  float park[2][16 * 32];
}};
static_assert(sizeof(TgGateUpNax) == 8192u, "TgGateUpNax byte layout drift");
static_assert(sizeof(TgGateUpNax) + {lut_static_bytes}u <= 18432u, "TgGateUpNax exceeds 18 KiB");

template <uint32_t R, size_t SLICE_R>
inline void mtplx_run_gate_up_nax(
    const device {x_t}* x_base,
    uint32_t eff_rows,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl},
    threadgroup TgGateUpNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t is_up,
    uint32_t sub_off,
    uint sg,
    uint lane{lut_param_decl}) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA = tensor<device {x_t}, dextents<int, 2>, tensor_inline>(
      const_cast<device {x_t}*>(x_base),
      dextents<int, 2>{{int(HIDDEN), int(eff_rows)}},
      array<int, 2>{{1, int(HIDDEN)}});
  tensor<threadgroup {stage_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {stage_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{w_mem}[sg][1][0], extents<int, 32, 16>());

  auto a_init = tA.slice<32, SLICE_R>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}

  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = branch_col_base + uint64_t(lr_w);
  const device uint32_t* w_row = gu_w + exp_w_off + col_l * uint64_t(PACKED_K);
  const device {sc_t}* s_row = gu_scales + exp_s_off + col_l * uint64_t(NUM_GROUPS);
  {nax_b_ptr}
  {nax_w_decl}
  {nax_w_init}

  for (uint32_t s = 0u; s < K_STEPS; s += 2u) {{
    {nax_w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < K_STEPS) {{
      {nax_w_next}
    }}
    auto a_s0 = tA.slice<32, SLICE_R>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, SLICE_R>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  // Union barrier: all 4 SGs must exit K-loop before writing cross-SG tg.park[2][16*32].
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < eff_rows) {{
        tg.park[is_up][lr * 32u + sub_off + uint32_t(coord[0])] = acc[i];
      }}
    }}
  }}
}}
#else
struct alignas(16) TgGateUpM31 {{
  float park[2][2 * 32];
}};
static_assert(sizeof(TgGateUpM31) == 512u, "TgGateUpM31 byte layout drift");
static_assert(sizeof(TgGateUpM31) + {lut_static_bytes}u <= 18432u, "TgGateUpM31 exceeds 18 KiB");
#endif
"""

    row0_expr = "beg + rb" if grouped_x else "pair_indices[beg + rb] / TOP_K"
    row1_expr = "beg + rb + 1u" if grouped_x else "pair_indices[beg + rb + 1u] / TOP_K"
    col_loop = f"""
    {sign_load}
    for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
      if (rb + 1u < cnt) {{
        const uint32_t row0 = {row0_expr};
        const uint32_t row1 = {row1_expr};
        mtplx_gu_half_col_2r(
            x_rot, gu_w, gu_scales{bias_param_call},
            exp_w_off, exp_s_off, branch_col_base, sub_off, row0, row1, lane, &tg.park[is_up][0]{lut_param_call});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {{
          float hv = mtplx_silu_f32(tg.park[0][sg * 32u + lane]) * tg.park[1][sg * 32u + lane];
          {h32_apply}
          out[uint64_t(beg + rb + sg) * uint64_t(INTER) + uint64_t(n_base + lane)] = {out_t}(hv);
        }}
      }} else {{
        const uint32_t row0 = {row0_expr};
        mtplx_gu_half_col_1r(
            x_rot, gu_w, gu_scales{bias_param_call},
            exp_w_off, exp_s_off, branch_col_base, sub_off, row0, lane, &tg.park[is_up][0]{lut_param_call});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {{
          float hv = mtplx_silu_f32(tg.park[0][lane]) * tg.park[1][lane];
          {h32_apply}
          out[uint64_t(beg + rb) * uint64_t(INTER) + uint64_t(n_base + lane)] = {out_t}(hv);
        }}
      }}
      if (rb + 2u < cnt) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}"""

    if grouped_x:
        nax_body = f"""
  if (cnt <= 8u) {{
    mtplx_run_gate_up_nax<8u, dynamic_extent>(
        x_rot + uint64_t(beg) * uint64_t(HIDDEN), cnt,
        gu_w, gu_scales{bias_param_call},
        tg, exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{lut_param_call});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {sign_load}
    for (uint32_t lr = sg; lr < cnt; lr += 4u) {{
      const float gv = tg.park[0][lr * 32u + lane];
      const float uv = tg.park[1][lr * 32u + lane];
      float hv = mtplx_silu_f32(gv) * uv;
      {h32_apply}
      out[uint64_t(beg + lr) * uint64_t(INTER) + uint64_t(n_base + lane)] = {out_t}(hv);
    }}
  }} else {{
    {sign_load}
    for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
      const uint32_t rcnt = min(16u, cnt - r_off);
      mtplx_run_gate_up_nax<16u, dynamic_extent>(
          x_rot + uint64_t(beg + r_off) * uint64_t(HIDDEN), rcnt,
          gu_w, gu_scales{bias_param_call},
          tg, exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{lut_param_call});
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint32_t lr = sg; lr < rcnt; lr += 4u) {{
        const float gv = tg.park[0][lr * 32u + lane];
        const float uv = tg.park[1][lr * 32u + lane];
        float hv = mtplx_silu_f32(gv) * uv;
        {h32_apply}
        out[uint64_t(beg + r_off + lr) * uint64_t(INTER) + uint64_t(n_base + lane)] = {out_t}(hv);
      }}
      if (r_off + 16u < cnt) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}"""
    else:
        if m > 8:
            nax_dispatch = f"""
  uint32_t r_lo = ROWS;
  uint32_t r_hi = 0u;
  for (uint32_t lr = lane; lr < cnt; lr += 32u) {{
    const uint32_t rr = pair_indices[beg + lr] / TOP_K;
    r_lo = min(r_lo, rr);
    r_hi = max(r_hi, rr);
  }}
  const uint32_t r_min = simd_min(r_lo);
  const uint32_t r_span = simd_max(r_hi) - r_min + 1u;
  uint32_t r_base = 0u;
  if (r_span <= 8u) {{
    r_base = r_min;
    mtplx_run_gate_up_nax<8u, dynamic_extent>(
        x_rot + uint64_t(r_min) * uint64_t(HIDDEN), r_span,
        gu_w, gu_scales{bias_param_call},
        tg, exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{lut_param_call});
  }} else {{
    mtplx_run_gate_up_nax<TILE_R, {slice_col}>(
        x_rot, ROWS,
        gu_w, gu_scales{bias_param_call},
        tg, exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{lut_param_call});
  }}"""
            nax_row_expr = "(pair_indices[beg + lr] / TOP_K) - r_base"
        else:
            nax_dispatch = f"""
  mtplx_run_gate_up_nax<TILE_R, {slice_col}>(
      x_rot, ROWS,
      gu_w, gu_scales{bias_param_call},
      tg, exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{lut_param_call});"""
            nax_row_expr = "pair_indices[beg + lr] / TOP_K"
        nax_body = f"""{nax_dispatch}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {sign_load}
  for (uint32_t lr = sg; lr < cnt; lr += 4u) {{
    const uint32_t r = {nax_row_expr};
    const float gv = tg.park[0][r * 32u + lane];
    const float uv = tg.park[1][r * 32u + lane];
    float hv = mtplx_silu_f32(gv) * uv;
    {h32_apply}
    out[uint64_t(beg + lr) * uint64_t(INTER) + uint64_t(n_base + lane)] = {out_t}(hv);
  }}"""

    unused_pidx = "(void)pair_indices;\n" if grouped_x else ""
    source = f"""
  {unused_pidx}const uint32_t group_idx = threadgroup_position_in_grid.y;
  {group_guard}
  const uint32_t beg = pair_offsets[group_idx];
  const uint32_t end = pair_offsets[group_idx + 1u];
  const uint32_t cnt = end - beg;
  if (cnt == 0u) {{
    return;
  }}

  const uint32_t n_base = threadgroup_position_in_grid.x * {MOE_GU_BN}u;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t is_up = sg & 1u;
  const uint32_t sub_off = (sg >> 1u) * 16u;
  const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
  const uint64_t exp_w_off = expert_id * uint64_t(2u * INTER) * uint64_t(PACKED_K);
  const uint64_t exp_s_off = expert_id * uint64_t(2u * INTER) * uint64_t(NUM_GROUPS);
  const uint64_t branch_col_base = (is_up == 0u ? 0ull : uint64_t(INTER)) + uint64_t(n_base + sub_off);
  {lut_tg_decl}
  {lut_tg_init}

#if MTPLX_HAS_METAL4_MPP
  threadgroup TgGateUpNax tg;
  if (cnt <= COLUMN_MAX_ROWS) {{
    {col_loop}
    return;
  }}
{nax_body}
#else
  threadgroup TgGateUpM31 tg;
  {col_loop}
#endif
"""
    return header, source


def standalone_gate_up_glu_metal(
    hidden: int,
    inter: int,
    top_k: int,
    *,
    rows: int = 8,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    x_dtype: Any = mx.bfloat16,
    scale_dtype: Optional[Any] = None,
    out_dtype: Optional[Any] = None,
    out_h32: bool = False,
    has_out_h32_signs: bool = False,
    column_max_rows: int = 2,
    stream_hint: bool = True,
    use_indirect: bool = False,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_gate_up_glu``."""

    m = int(rows)
    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {m}")
    if m * int(top_k) > MAX_PAIRS:
        raise ValueError(f"pairs={m * int(top_k)} exceeds {MAX_PAIRS}")
    if not _valid_packing(mode, bits, group_size):
        raise ValueError(f"unsupported gate_up packing: {mode} {bits}b/g{group_size}")
    eff_sc = x_dtype if scale_dtype is None else scale_dtype
    eff_out = x_dtype if out_dtype is None else out_dtype
    is_lut4 = str(mode) == "lut4_lm"
    use_signs = bool(out_h32 and has_out_h32_signs)
    hdr, body = _gate_up_glu_sources(
        m,
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        x_dtype,
        eff_sc,
        eff_out,
        out_h32=bool(out_h32),
        has_out_h32_signs=use_signs,
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
        use_indirect=bool(use_indirect),
    )
    x_t = _metal_type(x_dtype)
    sc_t = _metal_type(eff_sc)
    out_t = _metal_type(eff_out)
    params = [
        f"    const device {x_t}* x_rot [[buffer(0)]]",
        "    const device uint32_t* gu_w [[buffer(1)]]",
        f"    const device {sc_t}* gu_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* gu_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const constant uint32_t* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if use_signs:
        params.append(f"    const device int8_t* out_h32_signs [[buffer({slot})]]")
        slot += 1
    if use_indirect:
        params.append(f"    const constant uint32_t* indirect_grid [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_staged_nax_gu_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=256)
def _gate_up_glu_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    x_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    out_h32: bool,
    has_out_h32_signs: bool,
    column_max_rows: int,
    stream_hint: bool,
    use_indirect: bool,
):
    is_lut4 = mode == "lut4_lm"
    header, source = _gate_up_glu_sources(
        rows,
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        x_dtype,
        scale_dtype,
        out_dtype,
        out_h32=out_h32,
        has_out_h32_signs=has_out_h32_signs,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
        use_indirect=use_indirect,
    )
    input_names = ["x_rot", "gu_w", "gu_scales"]
    if not is_lut4:
        input_names.append("gu_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if out_h32 and has_out_h32_signs:
        input_names.append("out_h32_signs")
    grid_slot = len(input_names)
    if use_indirect:
        input_names.append("indirect_grid")
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    h_tag = f"_h32{'sg' if has_out_h32_signs else ''}" if out_h32 else ""
    st_tag = "_st" if stream_hint else ""
    ig_tag = "_ind" if use_indirect else ""
    name = (
        f"mtplx_moe_snax_gu_{m_tag}_g{group_size}_m{rows}_h{hidden}_i{inter}_k{top_k}"
        f"_{_dtype_tag(x_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(out_dtype)}"
        f"_cm{column_max_rows}{h_tag}{st_tag}{ig_tag}"
    )
    if use_indirect:
        _engine_builder.register_indirect_grid(name, grid_slot, (MOE_THREADS, 1, 1))
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def _validate_csr_groups(
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    pairs: int,
    op_name: str,
) -> None:
    for field, arr, want in (
        ("unique_experts", unique_experts, (pairs,)),
        ("pair_offsets", pair_offsets, (pairs + 1,)),
        ("pair_indices", pair_indices, (pairs,)),
        ("num_unique", num_unique, (1,)),
    ):
        if tuple(arr.shape) != want or arr.dtype != mx.uint32:
            raise ValueError(
                f"{op_name}: {field} must be {want} uint32, got {tuple(arr.shape)} {arr.dtype}"
            )


def moe_staged_nax_gate_up_glu(
    x_rot: mx.array,
    gu_w: mx.array,
    gu_scales: mx.array,
    gu_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    *,
    top_k: int,
    inter: int,
    mode: str,
    bits: int,
    group_size: int,
    out_h32: bool = False,
    out_h32_signs: Optional[mx.array] = None,
    column_max_rows: int = 2,
    out_dtype: Optional[Any] = None,
    stream_hint: Optional[bool] = None,
    indirect_grid: Optional[mx.array] = None,
    gathered: Optional[bool] = None,
) -> mx.array:
    """Zero-gather CSR grouped ``gate + up + SwiGLU`` returning contiguous ``[P, inter]``.

    ``gathered`` copies every pick's row into the experts' order first. One kernel then serves
    every width and no tile holds another expert's rows. Default: above 16 rows.

    Supports zero-copy ``[:1]`` one-expert views on ``gu_w``, ``gu_scales``,
    and ``gu_biases`` (64-bit expert offsets with no axis-0 clamping) and
    optional ``indirect_grid`` (``(3,)`` or 24-byte ``(6,)`` ``uint32``).
    """

    op_name = "moe_staged_nax_gate_up_glu"
    rm = str(mode)
    b = int(bits)
    gs = int(group_size)
    tk = int(top_k)
    ni = int(inter)
    cmr = int(column_max_rows)
    if cmr < 0:
        raise ValueError(f"{op_name}: column_max_rows must be >= 0, got {cmr}")
    if not _valid_packing(rm, b, gs):
        raise ValueError(f"{op_name}: unsupported packing mode={rm!r} bits={b} group_size={gs}")
    if x_rot.ndim != 2 or x_rot.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"{op_name}: x_rot must be 2D float16/bfloat16, got {tuple(x_rot.shape)} {x_rot.dtype}"
        )
    rows, hidden = int(x_rot.shape[0]), int(x_rot.shape[1])
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        raise ValueError(f"{op_name}: rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {rows}")
    if not (MIN_TOP_K <= tk <= MAX_TOP_K) or rows * tk > MAX_PAIRS:
        raise ValueError(f"{op_name}: invalid top_k={tk} for rows={rows} (max pairs={MAX_PAIRS})")
    if hidden <= 0 or (hidden % MOE_BN) != 0:
        raise ValueError(f"{op_name}: hidden must be a positive multiple of 64, got {hidden}")
    if ni <= 0 or (ni % MOE_BN) != 0:
        raise ValueError(f"{op_name}: inter must be a positive multiple of 64, got {ni}")
    target_out = x_rot.dtype if out_dtype is None else out_dtype
    if target_out not in SUPPORTED_DTYPES:
        raise ValueError(f"{op_name}: unsupported out_dtype {target_out!r}")

    packed_k = (hidden * b) // 32
    num_groups = hidden // gs
    if (
        gu_w.ndim != 3
        or int(gu_w.shape[0]) < 1
        or int(gu_w.shape[1]) != 2 * ni
        or int(gu_w.shape[2]) != packed_k
        or gu_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"{op_name}: gu_w must be [>=1, {2 * ni}, {packed_k}] uint32, "
            f"got {tuple(gu_w.shape)} {gu_w.dtype}"
        )
    if (
        gu_scales.ndim != 3
        or int(gu_scales.shape[0]) < 1
        or int(gu_scales.shape[1]) != 2 * ni
        or int(gu_scales.shape[2]) != num_groups
        or gu_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: gu_scales must be [>=1, {2 * ni}, {num_groups}] "
            f"float16/bfloat16, got {tuple(gu_scales.shape)} {gu_scales.dtype}"
        )
    is_lut4 = rm == "lut4_lm"
    if is_lut4:
        if gu_biases is not None:
            raise ValueError(f"{op_name}: lut4_lm requires gu_biases=None")
    else:
        if (
            gu_biases is None
            or gu_biases.ndim != 3
            or int(gu_biases.shape[0]) < 1
            or int(gu_biases.shape[1]) != 2 * ni
            or int(gu_biases.shape[2]) != num_groups
            or gu_biases.dtype != gu_scales.dtype
        ):
            got = "None" if gu_biases is None else f"{tuple(gu_biases.shape)} {gu_biases.dtype}"
            raise ValueError(
                f"{op_name}: affine requires gu_biases "
                f"[>=1, {2 * ni}, {num_groups}] {gu_scales.dtype}, got {got}"
            )
    if out_h32_signs is not None:
        if not out_h32:
            raise ValueError(f"{op_name}: out_h32_signs requires out_h32=True")
        if (
            out_h32_signs.ndim != 1
            or int(out_h32_signs.shape[0]) != ni
            or out_h32_signs.dtype != mx.int8
        ):
            raise ValueError(
                f"{op_name}: out_h32_signs must be ({ni},) int8, "
                f"got {tuple(out_h32_signs.shape)} {out_h32_signs.dtype}"
            )

    pairs = rows * tk
    _validate_csr_groups(unique_experts, pair_offsets, pair_indices, num_unique, pairs, op_name)
    ig_view = _slice_indirect_grid(indirect_grid, is_down=False, op_name=op_name)
    _require_gpu(op_name)

    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    has_signs = bool(out_h32 and out_h32_signs is not None)
    use_indirect = ig_view is not None
    gathered = rows > 16 if gathered is None else bool(gathered)
    kern = _gate_up_glu_kernel(
        MAX_ROWS if gathered else rows,
        hidden,
        ni,
        tk,
        rm,
        b,
        gs,
        x_rot.dtype,
        gu_scales.dtype,
        target_out,
        bool(out_h32),
        has_signs,
        cmr,
        use_st,
        use_indirect,
    )
    x_in = _gather_x_grouped(x_rot, pair_indices, tk) if gathered else x_rot
    inputs: list[mx.array] = [x_in, gu_w, gu_scales]
    if not is_lut4:
        assert gu_biases is not None
        inputs.append(gu_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique])
    if has_signs:
        assert out_h32_signs is not None
        inputs.append(out_h32_signs)
    call_kwargs: dict[str, Any] = {}
    if use_indirect:
        assert ig_view is not None
        inputs.append(ig_view)
        # Non-empty template makes MLX emit "__" right after kernel name so
        # mtplx.engine.builder matches register_indirect_grid cleanly.
        call_kwargs["template"] = [("IG", 1)]
    col_tiles = ni // MOE_GU_BN
    (out,) = kern(
        inputs=inputs,
        grid=(col_tiles * MOE_THREADS, pairs, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[(pairs, ni)],
        output_dtypes=[target_out],
        **call_kwargs,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Device-A Indirect Hybrid Staged NAX Down Projection Kernel
#    (BN = 64 cols/TG, 2 independent SGs, 0 TG barriers for FP16/BF16 NAX)
# ---------------------------------------------------------------------------


def _down_sources(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    score_dtype: Any,
    *,
    accumulate: str,
    use_int8_nax: bool,
    column_max_rows: int,
    stream_hint: bool,
    use_indirect: bool = False,
) -> tuple[str, str]:
    is_lut4 = mode == "lut4_lm"
    is_atomic = accumulate == "atomic"
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(scale_dtype)
    kern_out_t = "float" if is_atomic else _metal_type(out_dtype)
    score_t = _metal_type(score_dtype)
    packed_k = (inter * bits) // 32
    num_groups = inter // group_size
    k_steps = inter // 32
    sg_cols = 32 if use_int8_nax else 16
    _lpc, lpc_shift, lpc_mask, k_step_col, c_par, p_cnt, red_fn, k_mult_step = _col_lpc_params(
        inter, sg_cols
    )
    acc_zero_init = ", ".join(["0.0f"] * p_cnt)
    g_shift = 5 if group_size == 32 else 6

    bias_param_decl = "" if is_lut4 else f", const device {sc_t}* dn_biases"
    bias_param_call = "" if is_lut4 else ", dn_biases"
    score_param_decl = f", const device {score_t}* route_scores" if is_atomic else ""
    score_param_call = ", route_scores" if is_atomic else ""
    lut_param_decl = ", const threadgroup half2* pair_lut" if is_lut4 else ""
    lut_param_call = ", lm4_pair_lut" if is_lut4 else ""
    lut_tg_decl = "threadgroup half2 lm4_pair_lut[256];" if is_lut4 else ""
    lut_tg_init = (
        "mtplx_init_lm4_pair_lut(lm4_pair_lut, tid);\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);"
        if is_lut4
        else ""
    )
    lut_static_bytes = LM4_PAIR_LUT_BYTES if is_lut4 else 0

    col_xsum_1r = "" if is_lut4 else "const float xs0 = mtplx_sum_x32_vec4(x0);"
    col_xsum_2r = (
        ""
        if is_lut4
        else "const float xs0 = mtplx_sum_x32_vec4(x0);\n    const float xs1 = mtplx_sum_x32_vec4(x1);"
    )
    col_guard_open = "" if k_mult_step else "if (k < INTER) {"
    col_guard_close = "" if k_mult_step else "}"
    col_p_loop_1r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="INTER",
        w_name="dn_w",
        s_name="dn_scales",
        b_name="dn_biases",
        col_base_expr="uint64_t(sg_col_base)",
        two_rows=False,
    )
    col_p_loop_2r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="INTER",
        w_name="dn_w",
        s_name="dn_scales",
        b_name="dn_biases",
        col_base_expr="uint64_t(sg_col_base)",
        two_rows=True,
    )

    if is_atomic:
        col_store_1r = f"""
  if (lane_sub == 0u) {{
    const uint32_t row0 = p_idx0 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    const uint64_t row_off0 = uint64_t(row0) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t col = sg_col_base + p * {c_par}u + lane_col;
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off0 + uint64_t(col)]),
          w_sc0 * acc[p],
          memory_order_relaxed);
    }}
  }}"""
        col_store_2r = f"""
  if (lane_sub == 0u) {{
    const uint32_t row0 = p_idx0 / TOP_K;
    const uint32_t row1 = p_idx1 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    const float w_sc1 = float(route_scores[p_idx1]);
    const uint64_t row_off0 = uint64_t(row0) * uint64_t(HIDDEN);
    const uint64_t row_off1 = uint64_t(row1) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t col = sg_col_base + p * {c_par}u + lane_col;
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off0 + uint64_t(col)]),
          w_sc0 * acc0[p],
          memory_order_relaxed);
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off1 + uint64_t(col)]),
          w_sc1 * acc1[p],
          memory_order_relaxed);
    }}
  }}"""
        tg_scores_field = "  float scores[16];"
        tg_scores_init = "    tg.scores[tid] = float(route_scores[p]);"
        i8_write_val = """
        const uint32_t p = tg.pair_idx[lr];
        const uint32_t row = p / TOP_K;
        atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_float*>(&out[uint64_t(row) * uint64_t(HIDDEN) + uint64_t(col)]),
            tg.scores[lr] * val,
            memory_order_relaxed);"""
        sg_meta_init = """
  threadgroup uint32_t* p_buf = reinterpret_cast<threadgroup uint32_t*>(&tg.w[sg][0][0]);
  threadgroup float* s_buf = reinterpret_cast<threadgroup float*>(p_buf + 16u);
  if (lane < rcnt) {
    const uint32_t p = pair_indices[beg_pos + lane];
    p_buf[lane] = p;
    s_buf[lane] = float(route_scores[p]);
  }"""
        deva_write_val = """
        const uint32_t p = p_buf[lr];
        const uint32_t row = p / TOP_K;
        atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_float*>(&out[uint64_t(row) * uint64_t(HIDDEN) + uint64_t(col)]),
            s_buf[lr] * val,
            memory_order_relaxed);"""
    else:
        col_store_1r = f"""
  if (lane_sub == 0u) {{
    const uint64_t po0 = uint64_t(p_idx0) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t col = sg_col_base + p * {c_par}u + lane_col;
      out[po0 + uint64_t(col)] = {kern_out_t}(acc[p]);
    }}
  }}"""
        col_store_2r = f"""
  if (lane_sub == 0u) {{
    const uint64_t po0 = uint64_t(p_idx0) * uint64_t(HIDDEN);
    const uint64_t po1 = uint64_t(p_idx1) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t col = sg_col_base + p * {c_par}u + lane_col;
      out[po0 + uint64_t(col)] = {kern_out_t}(acc0[p]);
      out[po1 + uint64_t(col)] = {kern_out_t}(acc1[p]);
    }}
  }}"""
        tg_scores_field = ""
        tg_scores_init = ""
        i8_write_val = f"""
        out[uint64_t(tg.pair_idx[lr]) * uint64_t(HIDDEN) + uint64_t(col)] = {kern_out_t}(val);"""
        sg_meta_init = """
  threadgroup uint32_t* p_buf = reinterpret_cast<threadgroup uint32_t*>(&tg.w[sg][0][0]);
  if (lane < rcnt) {
    p_buf[lane] = pair_indices[beg_pos + lane];
  }"""
        deva_write_val = f"""
        out[uint64_t(p_buf[lr]) * uint64_t(HIDDEN) + uint64_t(col)] = {kern_out_t}(val);"""

    expected_tg_bytes = tg_memory_bytes(
        "down", metal4=True, accumulate=accumulate, use_int8_nax=use_int8_nax
    )

    if use_int8_nax:
        chunk_barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
        nax_block = f"""
struct TgDownNax {{
  int8_t xq[2][16 * 64];
  int8_t wq[2][32 * 64];
  float sw[2][32];
  float off[2][32];
  float sa[2][16];
  float sum_x[2][16];
  uint32_t pair_idx[16];
{tg_scores_field}
}};
static_assert(sizeof(TgDownNax) == {expected_tg_bytes}u, "TgDownNax byte layout drift");
static_assert(sizeof(TgDownNax) <= 18432u, "TgDownNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_quant_h_g64(
    const device {h_t}* h_grouped,
    threadgroup TgDownNax& tg,
    uint32_t buf,
    uint32_t k0,
    uint32_t beg_pos,
    uint32_t rcnt,
    uint sg,
    uint lane) {{
  for (uint32_t r = sg; r < R; r += 2u) {{
    threadgroup char2* xq2 = reinterpret_cast<threadgroup char2*>(&tg.xq[buf][r * 64u]);
    if (r < rcnt) {{
      const float2 hv = mtplx_load_float2(
          h_grouped + uint64_t(beg_pos + r) * uint64_t(INTER) + uint64_t(k0 + lane * 2u));
      const bool lbad = !mtplx_is_finite_f32(hv.x) || !mtplx_is_finite_f32(hv.y);
      const float lmax = lbad ? 0.0f : max(fabs(hv.x), fabs(hv.y));
      const float gmax = simd_max(lmax);
      const bool any_bad = simd_any(lbad);
      const float sc = any_bad ? mtplx_quiet_nan_f32() : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
      const float inv = (any_bad || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
      int8_t q0 = int8_t(0);
      int8_t q1 = int8_t(0);
      if (inv > 0.0f) {{
        q0 = int8_t(clamp(rint(hv.x * inv), -127.0f, 127.0f));
        q1 = int8_t(clamp(rint(hv.y * inv), -127.0f, 127.0f));
      }}
      xq2[lane] = char2(q0, q1);
      const float rsum = any_bad ? 0.0f : simd_sum(hv.x + hv.y);
      if (lane == 0u) {{
        tg.sa[buf][r] = sc;
        tg.sum_x[buf][r] = rsum;
      }}
    }} else {{
      xq2[lane] = char2(0, 0);
      if (lane == 0u) {{
        tg.sa[buf][r] = 0.0f;
        tg.sum_x[buf][r] = 0.0f;
      }}
    }}
  }}
}}

template <uint32_t R>
inline void mtplx_run_down_nax(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device uint32_t* pair_indices{score_param_decl},
    device {kern_out_t}* out,
    threadgroup TgDownNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t beg,
    uint32_t r_off,
    uint32_t rcnt,
    uint tid,
    uint sg,
    uint lane) {{
  const uint32_t beg_pos = beg + r_off;
  if (tid < rcnt) {{
    const uint32_t p = pair_indices[beg_pos + tid];
    tg.pair_idx[tid] = p;
{tg_scores_init}
  }}
  mtplx_quant_h_g64<R>(h_grouped, tg, 0u, 0u, beg_pos, rcnt, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 32, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup int8_t, extents<int, 64, int(R)>, tensor_inline>(
      &tg.xq[0][0], extents<int, 64, int(R)>());
  auto tA1 = tensor<threadgroup int8_t, extents<int, 64, int(R)>, tensor_inline>(
      &tg.xq[1][0], extents<int, 64, int(R)>());
  auto tB = tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline>(
      &tg.wq[sg][0], extents<int, 64, 32>());
  auto ct = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();

  float acc[32];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < 32u; ++i) {{
    acc[i] = 0.0f;
  }}

  const uint32_t lane_grp = lane >> 2u;
  const uint32_t lane_vec = lane & 3u;
  const uint64_t lane_col_s = exp_s_off + uint64_t(sg_col_base + lane) * uint64_t(NUM_GROUPS);

  for (uint32_t k0 = 0u; k0 < INTER; k0 += 64u) {{
    const uint32_t b = (k0 >> 6u) & 1u;
    const uint32_t g = k0 >> 6u;
    const uint32_t k_next = k0 + 64u;
    const bool has_next = k_next < INTER;

    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t rl = p * 8u + lane_grp;
      const uint64_t col = uint64_t(sg_col_base + rl);
      const device uint4* wp = reinterpret_cast<const device uint4*>(
          dn_w + exp_w_off + col * uint64_t(PACKED_K) + uint64_t(k0 >> 2u)) + lane_vec;
      const uint4 raw = mtplx_stream_load(wp);
      *reinterpret_cast<threadgroup uint4*>(&tg.wq[sg][rl * 64u + lane_vec * 16u]) =
          raw ^ uint4(0x80808080u);
    }}
    const float swv = float(dn_scales[lane_col_s + uint64_t(g)]);
    const float bwv = float(dn_biases[lane_col_s + uint64_t(g)]);
    tg.sw[sg][lane] = swv;
    tg.off[sg][lane] = fma(128.0f, swv, bwv);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b == 0u) {{
      mm.run(tA0, tB, ct);
    }} else {{
      mm.run(tA1, tB, ct);
    }}

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
      if (ct.is_valid_element(i) && i < 32u) {{
        const auto coord = ct.get_multidimensional_index(i);
        const uint32_t ln = uint32_t(coord[0]);
        const uint32_t lm = uint32_t(coord[1]);
        const float sav = tg.sa[b][lm];
        if (mtplx_is_nan_f32(sav)) {{
          acc[i] = sav;
        }} else {{
          acc[i] = fma(
              sav * tg.sw[sg][ln],
              float(ct[i]),
              fma(tg.sum_x[b][lm], tg.off[sg][ln], acc[i]));
        }}
      }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (has_next) {{
      mtplx_quant_h_g64<R>(h_grouped, tg, b ^ 1u, k_next, beg_pos, rcnt, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i) && i < 32u) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        const uint32_t col = sg_col_base + lc;
        const float val = acc[i];
        {i8_write_val}
      }}
    }}
  }}
}}"""
    else:
        chunk_barrier = "simdgroup_barrier(mem_flags::mem_threadgroup);"
        dn_stage_bf16 = (not is_lut4) and bits == 8 and h_dtype == mx.bfloat16
        dn_stage_t = "bfloat" if dn_stage_bf16 else "half"
        w_bptr, w_decl, w_init, w_next, w_unpack = _nax_weight_snippets(
            mode,
            bits,
            group_size,
            dn_stage_bf16,
            sc_t,
            "&tg.w[sg][ls_w][lr_w * 32u]",
            biases_name="dn_biases",
        )
        nax_block = f"""
struct alignas(16) TgDownNax {{
  {dn_stage_t} w[4][2][16 * 32];
}};
static_assert(sizeof(TgDownNax) == {expected_tg_bytes}u, "TgDownNax byte layout drift");
static_assert(sizeof(TgDownNax) + {lut_static_bytes}u <= 18432u, "TgDownNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_run_down_nax(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device uint32_t* pair_indices{score_param_decl},
    device {kern_out_t}* out,
    threadgroup TgDownNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t beg,
    uint32_t r_off,
    uint32_t rcnt,
    uint tid,
    uint sg,
    uint lane{lut_param_decl}) {{
  (void)tid;
  const uint32_t beg_pos = beg + r_off;
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA = tensor<device {h_t}, dextents<int, 2>, tensor_inline>(
      const_cast<device {h_t}*>(h_grouped + uint64_t(beg_pos) * uint64_t(INTER)),
      dextents<int, 2>{{int(INTER), int(rcnt)}},
      array<int, 2>{{1, int(INTER)}});
  tensor<threadgroup {dn_stage_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.w[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {dn_stage_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.w[sg][1][0], extents<int, 32, 16>());

  auto a_init = tA.slice<32, dynamic_extent>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}

  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = uint64_t(sg_col_base + lr_w);
  const device uint32_t* w_row = dn_w + exp_w_off + col_l * uint64_t(PACKED_K);
  const device {sc_t}* s_row = dn_scales + exp_s_off + col_l * uint64_t(NUM_GROUPS);
  {w_bptr}
  {w_decl}
  {w_init}

  for (uint32_t s = 0u; s < K_STEPS; s += 2u) {{
    {w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < K_STEPS) {{
      {w_next}
    }}
    auto a_s0 = tA.slice<32, dynamic_extent>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, dynamic_extent>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  simdgroup_barrier(mem_flags::mem_threadgroup);
  {sg_meta_init}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        const uint32_t col = sg_col_base + lc;
        const float val = acc[i];
        {deva_write_val}
      }}
    }}
  }}
}}"""

    mode_hdr = _LM4_UNPACK_AND_DOT_HDR if is_lut4 else _AFFINE_UNPACK_AND_DOT_HDR
    topk_decl = f"constant constexpr uint32_t TOP_K = {top_k}u;" if is_atomic else ""
    k_steps_decl = f"constant constexpr uint32_t K_STEPS = {k_steps}u;\n" if not use_int8_nax else ""
    group_guard = (
        "if (group_idx >= indirect_grid[1] || group_idx >= num_unique[0]) {\n    return;\n  }"
        if use_indirect
        else "if (group_idx >= num_unique[0]) {\n    return;\n  }"
    )

    header = f"""{_METAL_MPP_GUARD}
{_m27.stream_load_metal_header(stream_hint)}
{_COMMON_MATH_HDR}
{mode_hdr}
{_X32_VEC_HDR}

constant constexpr uint32_t HIDDEN = {hidden}u;
constant constexpr uint32_t INTER = {inter}u;
{topk_decl}
constant constexpr uint32_t PACKED_K = {packed_k}u;
constant constexpr uint32_t NUM_GROUPS = {num_groups}u;
#if MTPLX_HAS_METAL4_MPP
{k_steps_decl}constant constexpr uint32_t COLUMN_MAX_ROWS = {column_max_rows}u;
#endif

inline void mtplx_dn_col_1r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl}{score_param_decl},
    device {kern_out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t pos0,
    uint32_t p_idx0,
    uint lane{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[{p_cnt}] = {{{acc_zero_init}}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    {col_xsum_1r}
{col_p_loop_1r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc[p] = {red_fn}(acc[p]);
  }}
  {col_store_1r}
}}

inline void mtplx_dn_col_2r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl}{score_param_decl},
    device {kern_out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t pos0,
    uint32_t pos1,
    uint32_t p_idx0,
    uint32_t p_idx1,
    uint lane{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[{p_cnt}] = {{{acc_zero_init}}};
  float acc1[{p_cnt}] = {{{acc_zero_init}}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  const device {h_t}* hr1 = h_grouped + uint64_t(pos1) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    vec<{h_t}, 4> x1[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    mtplx_load_x32_vec4(hr1 + k, x1);
    {col_xsum_2r}
{col_p_loop_2r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc0[p] = {red_fn}(acc0[p]);
    acc1[p] = {red_fn}(acc1[p]);
  }}
  {col_store_2r}
}}

#if MTPLX_HAS_METAL4_MPP
{nax_block}
#endif
"""

    nax_lut_call = "" if use_int8_nax else lut_param_call
    source = f"""
  const uint32_t group_idx = threadgroup_position_in_grid.y;
  {group_guard}
  const uint32_t beg = pair_offsets[group_idx];
  const uint32_t end = pair_offsets[group_idx + 1u];
  const uint32_t cnt = end - beg;
  if (cnt == 0u) {{
    return;
  }}

  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t n_base = threadgroup_position_in_grid.x * {MOE_BN}u;
  const uint32_t sg_col_base = n_base + sg * {sg_cols}u;
  const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
  const uint64_t exp_w_off = expert_id * uint64_t(HIDDEN) * uint64_t(PACKED_K);
  const uint64_t exp_s_off = expert_id * uint64_t(HIDDEN) * uint64_t(NUM_GROUPS);
  {lut_tg_decl}
  {lut_tg_init}

#if MTPLX_HAS_METAL4_MPP
  threadgroup TgDownNax tg;
  if (cnt <= COLUMN_MAX_ROWS) {{
    if (cnt == 1u) {{
      mtplx_dn_col_1r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base, beg, pair_indices[beg], lane{lut_param_call});
    }} else {{
      for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
        if (rb + 1u < cnt) {{
          mtplx_dn_col_2r(
              h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base,
              beg + rb, beg + rb + 1u,
              pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane{lut_param_call});
        }} else {{
          mtplx_dn_col_1r(
              h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base,
              beg + rb, pair_indices[beg + rb], lane{lut_param_call});
        }}
      }}
    }}
  }} else if (cnt <= 8u) {{
    mtplx_run_down_nax<8u>(
        h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices{score_param_call}, out,
        tg, exp_w_off, exp_s_off, sg_col_base, beg, 0u, cnt, tid, sg, lane{nax_lut_call});
  }} else {{
    for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
      const uint32_t rcnt = min(16u, cnt - r_off);
      mtplx_run_down_nax<16u>(
          h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices{score_param_call}, out,
          tg, exp_w_off, exp_s_off, sg_col_base, beg, r_off, rcnt, tid, sg, lane{nax_lut_call});
      if (r_off + 16u < cnt) {{
        {chunk_barrier}
      }}
    }}
  }}
#else
  (void)tid;
  for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
    if (rb + 1u < cnt) {{
      mtplx_dn_col_2r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base,
          beg + rb, beg + rb + 1u,
          pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane{lut_param_call});
    }} else {{
      mtplx_dn_col_1r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base,
          beg + rb, pair_indices[beg + rb], lane{lut_param_call});
    }}
  }}
#endif
"""
    return header, source


def standalone_down_metal(
    hidden: int,
    inter: int,
    top_k: int,
    *,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    h_dtype: Any = mx.bfloat16,
    scale_dtype: Optional[Any] = None,
    out_dtype: Any = mx.bfloat16,
    score_dtype: Any = mx.float32,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
    column_max_rows: int = 2,
    stream_hint: bool = True,
    use_indirect: bool = False,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_down``."""

    if not _valid_packing(mode, bits, group_size):
        raise ValueError(f"unsupported down packing: {mode} {bits}b/g{group_size}")
    if accumulate not in SUPPORTED_ACCUMULATE:
        raise ValueError(f"unsupported accumulate={accumulate!r}")
    if use_int8_nax and not (str(mode) == "affine" and int(bits) == 8 and int(group_size) == 64):
        raise ValueError("use_int8_nax=True requires mode='affine', bits=8, group_size=64")
    eff_sc = h_dtype if scale_dtype is None else scale_dtype
    is_lut4 = str(mode) == "lut4_lm"
    is_atomic = accumulate == "atomic"
    hdr, body = _down_sources(
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        h_dtype,
        eff_sc,
        out_dtype,
        score_dtype,
        accumulate=accumulate,
        use_int8_nax=bool(use_int8_nax),
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
        use_indirect=bool(use_indirect),
    )
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(eff_sc)
    kern_out_t = "float" if is_atomic else _metal_type(out_dtype)
    score_t = _metal_type(score_dtype)
    params = [
        f"    const device {h_t}* h_grouped [[buffer(0)]]",
        "    const device uint32_t* dn_w [[buffer(1)]]",
        f"    const device {sc_t}* dn_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* dn_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const constant uint32_t* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if is_atomic:
        params.append(f"    const device {score_t}* route_scores [[buffer({slot})]]")
        slot += 1
    if use_indirect:
        params.append(f"    const constant uint32_t* indirect_grid [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {kern_out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    threads = _I8_DOWN_THREADS if use_int8_nax else MOE_THREADS
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        "void mtplx_moe_staged_nax_dn_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=256)
def _down_kernel(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    kern_out_dtype: Any,
    score_dtype: Any,
    accumulate: str,
    use_int8_nax: bool,
    column_max_rows: int,
    stream_hint: bool,
    use_indirect: bool,
):
    is_lut4 = mode == "lut4_lm"
    is_atomic = accumulate == "atomic"
    header, source = _down_sources(
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        h_dtype,
        scale_dtype,
        kern_out_dtype,
        score_dtype,
        accumulate=accumulate,
        use_int8_nax=use_int8_nax,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
        use_indirect=use_indirect,
    )
    input_names = ["h_grouped", "dn_w", "dn_scales"]
    if not is_lut4:
        input_names.append("dn_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if is_atomic:
        input_names.append("route_scores")
    grid_slot = len(input_names)
    if use_indirect:
        input_names.append("indirect_grid")
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    q_tag = "_i8" if use_int8_nax else ""
    a_tag = f"_at_{_dtype_tag(score_dtype)}" if is_atomic else "_gb"
    st_tag = "_st" if stream_hint else ""
    ig_tag = "_ind" if use_indirect else ""
    name = (
        f"mtplx_moe_snax_dn_{m_tag}_g{group_size}{q_tag}{a_tag}_h{hidden}_i{inter}_k{top_k}"
        f"_{_dtype_tag(h_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(kern_out_dtype)}"
        f"_cm{column_max_rows}{st_tag}{ig_tag}"
    )
    threads = _I8_DOWN_THREADS if use_int8_nax else MOE_THREADS
    if use_indirect:
        _engine_builder.register_indirect_grid(name, grid_slot, (threads, 1, 1))
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def moe_staged_nax_down(
    h_grouped: mx.array,
    dn_w: mx.array,
    dn_scales: mx.array,
    dn_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    route_scores: mx.array,
    *,
    rows: int,
    top_k: int,
    hidden: int,
    mode: str,
    bits: int,
    group_size: int,
    out_dtype: Any,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
    column_max_rows: int = 2,
    stream_hint: Optional[bool] = None,
    indirect_grid: Optional[mx.array] = None,
) -> mx.array:
    """CSR grouped down projection from contiguous ``h_grouped [P, inter]``.

    - ``accumulate == "grouped_buf"``: returns ``[rows, top_k, hidden]`` in
      ``out_dtype`` written at ``pair_indices[pos]``.
    - ``accumulate == "atomic"``: returns ``[rows, hidden]`` weighted sum
      ``sum_k route_scores[row, k] * down[row, k]`` via FP32 relaxed atomics.

    Supports zero-copy ``[:1]`` one-expert views on ``dn_w``, ``dn_scales``,
    and ``dn_biases`` and optional ``indirect_grid`` (``(3,)`` or 24-byte
    ``(6,)`` ``uint32``).
    """

    op_name = "moe_staged_nax_down"
    rm = str(mode)
    b = int(bits)
    gs = int(group_size)
    m = int(rows)
    tk = int(top_k)
    h = int(hidden)
    acc_mode = str(accumulate)
    cmr = int(column_max_rows)
    i8 = bool(use_int8_nax)

    if cmr < 0:
        raise ValueError(f"{op_name}: column_max_rows must be >= 0, got {cmr}")
    if acc_mode not in SUPPORTED_ACCUMULATE:
        raise ValueError(
            f"{op_name}: accumulate must be one of {SUPPORTED_ACCUMULATE}, got {acc_mode!r}"
        )
    if not _valid_packing(rm, b, gs):
        raise ValueError(f"{op_name}: unsupported packing mode={rm!r} bits={b} group_size={gs}")
    if i8 and not (rm == "affine" and b == 8 and gs == 64):
        raise ValueError(
            f"{op_name}: use_int8_nax=True requires affine 8b/g64, got {rm} {b}b/g{gs}"
        )
    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"{op_name}: rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {m}")
    if not (MIN_TOP_K <= tk <= MAX_TOP_K) or m * tk > MAX_PAIRS:
        raise ValueError(f"{op_name}: invalid top_k={tk} for rows={m} (max pairs={MAX_PAIRS})")
    if h <= 0 or (h % MOE_BN) != 0:
        raise ValueError(f"{op_name}: hidden must be a positive multiple of 64, got {h}")
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise ValueError(f"{op_name}: unsupported out_dtype {out_dtype!r}")

    pairs = m * tk
    if (
        h_grouped.ndim != 2
        or int(h_grouped.shape[0]) != pairs
        or h_grouped.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: h_grouped must be [{pairs}, inter] float16/bfloat16, "
            f"got {tuple(h_grouped.shape)} {h_grouped.dtype}"
        )
    inter = int(h_grouped.shape[1])
    if inter <= 0 or (inter % MOE_BN) != 0:
        raise ValueError(f"{op_name}: inter must be a positive multiple of 64, got {inter}")

    packed_k = (inter * b) // 32
    num_groups = inter // gs
    if (
        dn_w.ndim != 3
        or int(dn_w.shape[0]) < 1
        or int(dn_w.shape[1]) != h
        or int(dn_w.shape[2]) != packed_k
        or dn_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"{op_name}: dn_w must be [>=1, {h}, {packed_k}] uint32, "
            f"got {tuple(dn_w.shape)} {dn_w.dtype}"
        )
    if (
        dn_scales.ndim != 3
        or int(dn_scales.shape[0]) < 1
        or int(dn_scales.shape[1]) != h
        or int(dn_scales.shape[2]) != num_groups
        or dn_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: dn_scales must be [>=1, {h}, {num_groups}] "
            f"float16/bfloat16, got {tuple(dn_scales.shape)} {dn_scales.dtype}"
        )
    is_lut4 = rm == "lut4_lm"
    if is_lut4:
        if dn_biases is not None:
            raise ValueError(f"{op_name}: lut4_lm requires dn_biases=None")
    else:
        if (
            dn_biases is None
            or dn_biases.ndim != 3
            or int(dn_biases.shape[0]) < 1
            or int(dn_biases.shape[1]) != h
            or int(dn_biases.shape[2]) != num_groups
            or dn_biases.dtype != dn_scales.dtype
        ):
            got = "None" if dn_biases is None else f"{tuple(dn_biases.shape)} {dn_biases.dtype}"
            raise ValueError(
                f"{op_name}: affine requires dn_biases "
                f"[>=1, {h}, {num_groups}] {dn_scales.dtype}, got {got}"
            )
    if tuple(route_scores.shape) not in ((m, tk), (pairs,)) or route_scores.dtype not in SUPPORTED_SCORE_DTYPES:
        raise ValueError(
            f"{op_name}: route_scores must be {(m, tk)} or {(pairs,)} "
            f"float32/float16/bfloat16, got {tuple(route_scores.shape)} {route_scores.dtype}"
        )

    _validate_csr_groups(unique_experts, pair_offsets, pair_indices, num_unique, pairs, op_name)
    ig_view = _slice_indirect_grid(indirect_grid, is_down=True, op_name=op_name)
    _require_gpu(op_name)

    is_atomic = acc_mode == "atomic"
    kern_out_dtype = mx.float32 if is_atomic else out_dtype
    eff_score_dtype = route_scores.dtype if is_atomic else mx.float32
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    use_indirect = ig_view is not None
    kern = _down_kernel(
        h,
        inter,
        tk,
        rm,
        b,
        gs,
        h_grouped.dtype,
        dn_scales.dtype,
        kern_out_dtype,
        eff_score_dtype,
        acc_mode,
        i8,
        cmr,
        use_st,
        use_indirect,
    )
    inputs: list[mx.array] = [h_grouped, dn_w, dn_scales]
    if not is_lut4:
        assert dn_biases is not None
        inputs.append(dn_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique])
    if is_atomic:
        inputs.append(route_scores.reshape(pairs))
    call_kwargs: dict[str, Any] = {}
    if use_indirect:
        assert ig_view is not None
        inputs.append(ig_view)
        call_kwargs["template"] = [("IG", 1)]

    col_tiles = h // MOE_BN
    threads = _I8_DOWN_THREADS if i8 else MOE_THREADS
    if is_atomic:
        (raw,) = kern(
            inputs=inputs,
            grid=(col_tiles * threads, pairs, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(m, h)],
            output_dtypes=[mx.float32],
            init_value=0.0,
            **call_kwargs,
        )
        return raw if out_dtype == mx.float32 else raw.astype(out_dtype)

    (out,) = kern(
        inputs=inputs,
        grid=(col_tiles * threads, pairs, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(m, tk, h)],
        output_dtypes=[out_dtype],
        **call_kwargs,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Single-Launch Fused Deterministic FP32 Down + Shared + Residual Kernel
#    (BN = 16 cols/TG, 4 SGs = 128 thr, 0 down_buf DRAM, 4 launches/layer)
# ---------------------------------------------------------------------------


def _down_fused_sources(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    score_dtype: Any,
    out_dtype: Any,
    *,
    shared_y_dtype: Optional[Any],
    has_residual: bool,
    hc_count: int,
    column_max_rows: int,
    stream_hint: bool,
    bn: int = MOE_FUSED_DOWN_BN,
    use_slot: Optional[bool] = None,
) -> tuple[str, str]:
    is_lut4 = mode == "lut4_lm"
    has_shared_y = shared_y_dtype is not None
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(scale_dtype)
    score_t = _metal_type(score_dtype)
    out_t = _metal_type(out_dtype)
    dn_stage_bf16 = (not is_lut4) and bits == 8 and h_dtype == mx.bfloat16
    dn_stage_t = "bfloat" if dn_stage_bf16 else "half"
    m = int(rows)
    hc = int(hc_count)
    packed_k = (inter * bits) // 32
    num_groups = inter // group_size
    k_steps = inter // 32
    eff_bn = int(bn)
    if eff_bn not in SUPPORTED_DNF_BN:
        raise ValueError(f"moe_staged_nax: unsupported down_fused bn={eff_bn}")
    use_nax = eff_bn == MOE_FUSED_DOWN_BN
    _lpc, lpc_shift, lpc_mask, k_step_col, c_par, p_cnt, red_fn, k_mult_step = _col_lpc_params(
        inter, eff_bn
    )
    acc_zero_init = ", ".join(["0.0f"] * p_cnt)
    g_shift = 5 if group_size == 32 else 6

    bias_param_decl = "" if is_lut4 else f", const device {sc_t}* dn_biases"
    bias_param_call = "" if is_lut4 else ", dn_biases"
    lut_param_decl = ", const threadgroup half2* pair_lut" if is_lut4 else ""
    lut_param_call = ", lm4_pair_lut" if is_lut4 else ""
    lut_tg_decl = "threadgroup half2 lm4_pair_lut[256];" if is_lut4 else ""
    lut_tg_init = "mtplx_init_lm4_pair_lut(lm4_pair_lut, tid);" if is_lut4 else ""
    lut_static_bytes = LM4_PAIR_LUT_BYTES if is_lut4 else 0
    pairs = m * int(top_k)
    eff_slot = (pairs <= DOWN_FUSED_SLOT_MAX_PAIRS) if use_slot is None else (bool(use_slot) and pairs <= DOWN_FUSED_SLOT_MAX_PAIRS)
    use_slot = eff_slot
    order_aligned = ((pairs + 15) // 16) * 16
    sched_static_bytes = order_aligned + (8 if use_slot else 4)

    col_xsum_1r = "" if is_lut4 else "const float xs0 = mtplx_sum_x32_vec4(x0);"
    col_xsum_2r = (
        ""
        if is_lut4
        else "const float xs0 = mtplx_sum_x32_vec4(x0);\n    const float xs1 = mtplx_sum_x32_vec4(x1);"
    )
    col_guard_open = "" if k_mult_step else "if (k < INTER) {"
    col_guard_close = "" if k_mult_step else "}"
    col_p_loop_1r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="INTER",
        w_name="dn_w",
        s_name="dn_scales",
        b_name="dn_biases",
        col_base_expr="uint64_t(col_base)",
        two_rows=False,
    )
    col_p_loop_2r = _col_hoisted_p_loops(
        mode=mode,
        bits=bits,
        p_cnt=p_cnt,
        c_par=c_par,
        k_mult_step=k_mult_step,
        k_sym="INTER",
        w_name="dn_w",
        s_name="dn_scales",
        b_name="dn_biases",
        col_base_expr="uint64_t(col_base)",
        two_rows=True,
    )

    w_bptr, w_decl, w_init, w_next, w_unpack = _nax_weight_snippets(
        mode,
        bits,
        group_size,
        dn_stage_bf16,
        sc_t,
        "&tg.w[sg][ls_w][lr_w * 32u]",
        biases_name="dn_biases",
    )
    acc_bytes = (pairs * eff_bn * 4) if use_slot else (4 * m * eff_bn * 4)
    tg_bytes_m4 = 4 * (2 * 16 * 32 * 2) + acc_bytes
    tg_bytes_m31 = acc_bytes
    acc_field = "float slot_acc[PAIRS * FUSED_BN];" if use_slot else "float out_acc[4][ROWS * FUSED_BN];"
    dst_acc_arg = "&tg.slot_acc[0]" if use_slot else "&tg.out_acc[sg][0]"
    if use_slot:
        col_store_1r = f"""  if (lane_sub == 0u) {{
    const float w_sc0 = float(route_scores[p_idx0]);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      dst_acc[p_idx0 * FUSED_BN + p * {c_par}u + lane_col] = w_sc0 * acc[p];
    }}
  }}"""
        col_store_2r = f"""  if (lane_sub == 0u) {{
    const float w_sc0 = float(route_scores[p_idx0]);
    const float w_sc1 = float(route_scores[p_idx1]);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t lc = p * {c_par}u + lane_col;
      dst_acc[p_idx0 * FUSED_BN + lc] = w_sc0 * acc0[p];
      dst_acc[p_idx1 * FUSED_BN + lc] = w_sc1 * acc1[p];
    }}
  }}"""
        nax_meta_fill = "r_buf[lane] = p;\n    s_buf[lane] = float(route_scores[p]);"
        nax_acc_ptr = "threadgroup float* dst_acc = &tg.slot_acc[0];"
        nax_acc_write = "dst_acc[r_buf[lr] * FUSED_BN + lc] = s_buf[lr] * acc[i];"
        acc_zero = f"for (uint32_t idx = tid; idx < PAIRS * FUSED_BN; idx += {MOE_THREADS}u) {{\n    tg.slot_acc[idx] = 0.0f;\n  }}"
        cursor_decl = "threadgroup atomic_uint work_cursor;"
        cursor_init = "if (tid == 0u) {\n    atomic_store_explicit(&work_cursor, 0u, memory_order_relaxed);\n  }"
        loop_open = """while (true) {
    uint32_t oi = 0u;
    if (lane == 0u) {
      oi = atomic_fetch_add_explicit(&work_cursor, 1u, memory_order_relaxed);
    }
    oi = simd_broadcast_first(oi);
    if (oi >= vnu) {
      break;
    }
    const uint32_t g = uint32_t(work_order[oi]);"""
        if int(top_k) == 8:
            epilogue_sum = """const uint32_t bp = r * TOP_K;
    const float s0 = (tg.slot_acc[(bp + 0u) * FUSED_BN + lc] + tg.slot_acc[(bp + 1u) * FUSED_BN + lc])
                   + (tg.slot_acc[(bp + 2u) * FUSED_BN + lc] + tg.slot_acc[(bp + 3u) * FUSED_BN + lc]);
    const float s1 = (tg.slot_acc[(bp + 4u) * FUSED_BN + lc] + tg.slot_acc[(bp + 5u) * FUSED_BN + lc])
                   + (tg.slot_acc[(bp + 6u) * FUSED_BN + lc] + tg.slot_acc[(bp + 7u) * FUSED_BN + lc]);
    float sum = s0 + s1;"""
        else:
            epilogue_sum = """const uint32_t bp = r * TOP_K;
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint32_t ks = 0u; ks < TOP_K; ++ks) {
      sum += tg.slot_acc[(bp + ks) * FUSED_BN + lc];
    }"""
    else:
        col_store_1r = f"""  if (lane_sub == 0u) {{
    const uint32_t row0 = p_idx0 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t dst = row0 * FUSED_BN + p * {c_par}u + lane_col;
      dst_acc[dst] = fma(w_sc0, acc[p], dst_acc[dst]);
    }}
  }}"""
        col_store_2r = f"""  if (lane_sub == 0u) {{
    const uint32_t row0 = p_idx0 / TOP_K;
    const uint32_t row1 = p_idx1 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    const float w_sc1 = float(route_scores[p_idx1]);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint32_t lc = p * {c_par}u + lane_col;
      const uint32_t d0 = row0 * FUSED_BN + lc;
      const uint32_t d1 = row1 * FUSED_BN + lc;
      dst_acc[d0] = fma(w_sc0, acc0[p], dst_acc[d0]);
      dst_acc[d1] = fma(w_sc1, acc1[p], dst_acc[d1]);
    }}
  }}"""
        nax_meta_fill = "r_buf[lane] = p / TOP_K;\n    s_buf[lane] = float(route_scores[p]);"
        nax_acc_ptr = "threadgroup float* dst_acc = &tg.out_acc[sg][0];"
        nax_acc_write = "const uint32_t dst = r_buf[lr] * FUSED_BN + lc;\n        dst_acc[dst] = fma(s_buf[lr], acc[i], dst_acc[dst]);"
        acc_zero = "for (uint32_t idx = lane; idx < ROWS * FUSED_BN; idx += 32u) {\n    tg.out_acc[sg][idx] = 0.0f;\n  }"
        cursor_decl = ""
        cursor_init = ""
        loop_open = """for (uint32_t wi = 0u; wi < vnu; wi += 4u) {
    const uint32_t wave = wi >> 2u;
    const uint32_t oi = wi + (((wave & 1u) == 0u) ? sg : (3u - sg));
    if (oi >= vnu) {
      break;
    }
    const uint32_t g = uint32_t(work_order[oi]);"""
        epilogue_sum = "float sum = (tg.out_acc[0][idx] + tg.out_acc[1][idx]) + (tg.out_acc[2][idx] + tg.out_acc[3][idx]);"

    mode_hdr = _LM4_UNPACK_AND_DOT_HDR if is_lut4 else _AFFINE_UNPACK_AND_DOT_HDR
    add_sh = "sum += float(shared_y[uint64_t(r) * uint64_t(HIDDEN) + uint64_t(col)]);" if has_shared_y else ""
    if has_residual:
        epilogue_write = f"""
    #pragma clang loop unroll(full)
    for (uint32_t stream = 0u; stream < {hc}u; ++stream) {{
      const uint64_t h_idx = (uint64_t(r) * {hc}u + uint64_t(stream)) * uint64_t(HIDDEN) + uint64_t(col);
      const float prod = float(block_out) * float(inject[r * {hc}u + stream]);
      output[h_idx] = {out_t}(float(hyper[h_idx]) + prod);
    }}"""
    else:
        epilogue_write = """
    output[uint64_t(r) * uint64_t(HIDDEN) + uint64_t(col)] = block_out;"""

    header = f"""{_METAL_MPP_GUARD}
{_m27.stream_load_metal_header(stream_hint)}
{_COMMON_MATH_HDR}
{mode_hdr}
{_X32_VEC_HDR}
{_BUCKET_SORT_DESC_HDR}

constant constexpr uint32_t ROWS = {m}u;
constant constexpr uint32_t HIDDEN = {hidden}u;
constant constexpr uint32_t INTER = {inter}u;
constant constexpr uint32_t TOP_K = {top_k}u;
constant constexpr uint32_t PAIRS = {pairs}u;
constant constexpr uint32_t PACKED_K = {packed_k}u;
constant constexpr uint32_t NUM_GROUPS = {num_groups}u;
constant constexpr uint32_t FUSED_BN = {eff_bn}u;
static_assert(PAIRS <= 256u, "PAIRS exceeds uint8_t work_order capacity");
#define MTPLX_DNF_USE_NAX (MTPLX_HAS_METAL4_MPP && ({1 if use_nax else 0}))
#if MTPLX_DNF_USE_NAX
constant constexpr uint32_t K_STEPS = {k_steps}u;
constant constexpr uint32_t COLUMN_MAX_ROWS = {column_max_rows}u;
#endif

inline void mtplx_dnf_col_1r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device {score_t}* route_scores,
    threadgroup float* dst_acc,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t col_base,
    uint32_t pos0,
    uint32_t p_idx0,
    uint lane{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[{p_cnt}] = {{{acc_zero_init}}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    {col_xsum_1r}
{col_p_loop_1r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc[p] = {red_fn}(acc[p]);
  }}
{col_store_1r}
}}

inline void mtplx_dnf_col_2r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device {score_t}* route_scores,
    threadgroup float* dst_acc,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t col_base,
    uint32_t pos0,
    uint32_t pos1,
    uint32_t p_idx0,
    uint32_t p_idx1,
    uint lane{lut_param_decl}) {{
  const uint32_t lane_col = lane >> {lpc_shift}u;
  const uint32_t lane_sub = lane & {lpc_mask}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[{p_cnt}] = {{{acc_zero_init}}};
  float acc1[{p_cnt}] = {{{acc_zero_init}}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  const device {h_t}* hr1 = h_grouped + uint64_t(pos1) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += {k_step_col}u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    vec<{h_t}, 4> x1[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    mtplx_load_x32_vec4(hr1 + k, x1);
    {col_xsum_2r}
{col_p_loop_2r}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
    acc0[p] = {red_fn}(acc0[p]);
    acc1[p] = {red_fn}(acc1[p]);
  }}
{col_store_2r}
}}

#if MTPLX_DNF_USE_NAX
struct alignas(16) TgDownFusedNax {{
  {dn_stage_t} w[4][2][16 * 32];
  {acc_field}
}};
static_assert(sizeof(TgDownFusedNax) == {tg_bytes_m4}u, "TgDownFusedNax byte layout drift");
static_assert(
    sizeof(TgDownFusedNax) + {lut_static_bytes + sched_static_bytes}u <= 18432u,
    "TgDownFusedNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_run_down_fused_nax(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device uint32_t* pair_indices,
    const device {score_t}* route_scores,
    threadgroup TgDownFusedNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t col_base,
    uint32_t beg_pos,
    uint32_t rcnt,
    uint sg,
    uint lane{lut_param_decl}) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA = tensor<device {h_t}, dextents<int, 2>, tensor_inline>(
      const_cast<device {h_t}*>(h_grouped + uint64_t(beg_pos) * uint64_t(INTER)),
      dextents<int, 2>{{int(INTER), int(rcnt)}},
      array<int, 2>{{1, int(INTER)}});
  tensor<threadgroup {dn_stage_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.w[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {dn_stage_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.w[sg][1][0], extents<int, 32, 16>());

  auto a_init = tA.slice<32, dynamic_extent>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}

  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = uint64_t(col_base + lr_w);
  const device uint32_t* w_row = dn_w + exp_w_off + col_l * uint64_t(PACKED_K);
  const device {sc_t}* s_row = dn_scales + exp_s_off + col_l * uint64_t(NUM_GROUPS);
  {w_bptr}
  {w_decl}
  {w_init}

  for (uint32_t s = 0u; s < K_STEPS; s += 2u) {{
    {w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < K_STEPS) {{
      {w_next}
    }}
    auto a_s0 = tA.slice<32, dynamic_extent>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, dynamic_extent>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint32_t* r_buf = reinterpret_cast<threadgroup uint32_t*>(&tg.w[sg][0][0]);
  threadgroup float* s_buf = reinterpret_cast<threadgroup float*>(r_buf + 16u);
  if (lane < rcnt) {{
    const uint32_t p = pair_indices[beg_pos + lane];
    {nax_meta_fill}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  {nax_acc_ptr}
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        {nax_acc_write}
      }}
    }}
  }}
  // WAR fence before next chunk or next expert overwrites tg.w[sg].
  simdgroup_barrier(mem_flags::mem_threadgroup);
}}
#else
struct alignas(16) TgDownFusedM31 {{
  {acc_field}
}};
static_assert(sizeof(TgDownFusedM31) == {tg_bytes_m31}u, "TgDownFusedM31 byte layout drift");
static_assert(
    sizeof(TgDownFusedM31) + {lut_static_bytes + sched_static_bytes}u <= 18432u,
    "TgDownFusedM31 exceeds 18 KiB");
#endif
"""

    col_dispatch = f"""
      if (cnt == 1u) {{
        mtplx_dnf_col_1r(
            h_grouped, dn_w, dn_scales{bias_param_call}, route_scores, {dst_acc_arg},
            exp_w_off, exp_s_off, col_base, beg, pair_indices[beg], lane{lut_param_call});
      }} else {{
        for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
          if (rb + 1u < cnt) {{
            mtplx_dnf_col_2r(
                h_grouped, dn_w, dn_scales{bias_param_call}, route_scores, {dst_acc_arg},
                exp_w_off, exp_s_off, col_base,
                beg + rb, beg + rb + 1u,
                pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane{lut_param_call});
          }} else {{
            mtplx_dnf_col_1r(
                h_grouped, dn_w, dn_scales{bias_param_call}, route_scores, {dst_acc_arg},
                exp_w_off, exp_s_off, col_base,
                beg + rb, pair_indices[beg + rb], lane{lut_param_call});
          }}
        }}
      }}"""

    source = f"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t col_base = threadgroup_position_in_grid.x * FUSED_BN;
  const uint32_t nu = min(num_unique[0], PAIRS);

#if MTPLX_DNF_USE_NAX
  threadgroup TgDownFusedNax tg;
#else
  threadgroup TgDownFusedM31 tg;
#endif
  {lut_tg_decl}
  threadgroup uint8_t work_order[{order_aligned}];
  threadgroup uint32_t valid_nu[1];
  {cursor_decl}
  {lut_tg_init}
  {acc_zero}
  {cursor_init}
  if (sg == 0u) {{
    mtplx_bucket_sort_desc_sg0(pair_offsets, nu, lane, work_order, valid_nu);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint32_t vnu = valid_nu[0];

  {loop_open}
    const uint32_t beg = pair_offsets[g];
    const uint32_t end = pair_offsets[g + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) {{
      continue;
    }}
    const uint64_t expert_id = uint64_t(unique_experts[g]);
    const uint64_t exp_w_off = expert_id * uint64_t(HIDDEN) * uint64_t(PACKED_K);
    const uint64_t exp_s_off = expert_id * uint64_t(HIDDEN) * uint64_t(NUM_GROUPS);
#if MTPLX_DNF_USE_NAX
    if (cnt <= COLUMN_MAX_ROWS) {{
      {col_dispatch}
    }} else if (cnt <= 8u) {{
      mtplx_run_down_fused_nax<8u>(
          h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices, route_scores,
          tg, exp_w_off, exp_s_off, col_base, beg, cnt, sg, lane{lut_param_call});
    }} else {{
      for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
        const uint32_t rcnt = min(16u, cnt - r_off);
        mtplx_run_down_fused_nax<16u>(
            h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices, route_scores,
            tg, exp_w_off, exp_s_off, col_base, beg + r_off, rcnt, sg, lane{lut_param_call});
      }}
    }}
#else
    {col_dispatch}
#endif
  }}

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t idx = tid; idx < ROWS * FUSED_BN; idx += {MOE_THREADS}u) {{
    const uint32_t r = idx / FUSED_BN;
    const uint32_t lc = idx % FUSED_BN;
    const uint32_t col = col_base + lc;
    {epilogue_sum}
    {add_sh}
    const {out_t} block_out = {out_t}(sum);
    {epilogue_write}
  }}
"""
    return header, source


def standalone_down_fused_metal(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    *,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    h_dtype: Any = mx.float16,
    scale_dtype: Optional[Any] = None,
    score_dtype: Any = mx.bfloat16,
    out_dtype: Any = mx.bfloat16,
    shared_y_dtype: Optional[Any] = mx.bfloat16,
    has_residual: bool = True,
    hc_count: int = 4,
    column_max_rows: int = 2,
    stream_hint: bool = True,
    bn: int = MOE_FUSED_DOWN_BN,
    sched: str = "auto",
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_down_fused``."""

    m = int(rows)
    if not (MIN_ROWS <= m <= DOWN_FUSED_MAX_ROWS):
        raise ValueError(f"rows must be in [{MIN_ROWS}, {DOWN_FUSED_MAX_ROWS}], got {m}")
    if m * int(top_k) > DOWN_FUSED_MAX_PAIRS:
        raise ValueError(f"pairs={m * int(top_k)} exceeds {DOWN_FUSED_MAX_PAIRS}")
    if not _valid_packing(mode, bits, group_size):
        raise ValueError(f"unsupported down packing: {mode} {bits}b/g{group_size}")
    eff_sc = h_dtype if scale_dtype is None else scale_dtype
    is_lut4 = str(mode) == "lut4_lm"
    hdr, body = _down_fused_sources(
        m,
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        h_dtype,
        eff_sc,
        score_dtype,
        out_dtype,
        shared_y_dtype=shared_y_dtype,
        has_residual=bool(has_residual),
        hc_count=int(hc_count),
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
        bn=int(bn),
        use_slot=resolve_down_fused_use_slot(m * int(top_k), sched=sched, bn=int(bn)),
    )
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(eff_sc)
    score_t = _metal_type(score_dtype)
    out_t = _metal_type(out_dtype)
    params = [
        f"    const device {h_t}* h_grouped [[buffer(0)]]",
        "    const device uint32_t* dn_w [[buffer(1)]]",
        f"    const device {sc_t}* dn_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* dn_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const device uint32_t* num_unique [[buffer({slot + 3})]]",
        f"    const device {score_t}* route_scores [[buffer({slot + 4})]]",
    ])
    slot += 5
    if shared_y_dtype is not None:
        params.append(f"    const device {_metal_type(shared_y_dtype)}* shared_y [[buffer({slot})]]")
        slot += 1
    if has_residual:
        params.append(f"    const device {out_t}* hyper [[buffer({slot})]]")
        params.append(f"    const device {out_t}* inject [[buffer({slot + 1})]]")
        slot += 2
    params.append(f"    device {out_t}* output [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_staged_nax_dnf_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=256)
def _down_fused_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    score_dtype: Any,
    out_dtype: Any,
    shared_y_dtype: Optional[Any],
    has_residual: bool,
    hc_count: int,
    column_max_rows: int,
    stream_hint: bool,
    bn: int = MOE_FUSED_DOWN_BN,
    use_slot: bool = True,
):
    is_lut4 = mode == "lut4_lm"
    eff_bn = int(bn)
    header, source = _down_fused_sources(
        rows,
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        h_dtype,
        scale_dtype,
        score_dtype,
        out_dtype,
        shared_y_dtype=shared_y_dtype,
        has_residual=has_residual,
        hc_count=hc_count,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
        bn=eff_bn,
        use_slot=bool(use_slot),
    )
    input_names = ["h_grouped", "dn_w", "dn_scales"]
    if not is_lut4:
        input_names.append("dn_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique", "route_scores"])
    if shared_y_dtype is not None:
        input_names.append("shared_y")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    sh_tag = f"_sy{_dtype_tag(shared_y_dtype)}" if shared_y_dtype is not None else "_nosh"
    res_tag = f"_r{hc_count}" if has_residual else "_blk"
    st_tag = "_st" if stream_hint else ""
    bn_tag = "" if eff_bn == MOE_FUSED_DOWN_BN else f"_bn{eff_bn}"
    sc_tag = "_stsc" if ((not bool(use_slot)) and int(rows) * int(top_k) <= DOWN_FUSED_SLOT_MAX_PAIRS) else ""
    name = (
        f"mtplx_moe_snax_dnf_{m_tag}_g{group_size}_m{rows}_h{hidden}_i{inter}_k{top_k}"
        f"_{_dtype_tag(h_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(score_dtype)}_{_dtype_tag(out_dtype)}"
        f"{sh_tag}{res_tag}_cm{column_max_rows}{bn_tag}{sc_tag}{st_tag}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["output"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def moe_staged_nax_down_fused(
    h_grouped: mx.array,
    dn_w: mx.array,
    dn_scales: mx.array,
    dn_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    route_scores: mx.array,
    *,
    shared_y: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    rows: int,
    top_k: int,
    hidden: int,
    mode: str,
    bits: int,
    group_size: int,
    out_dtype: Any,
    column_max_rows: int = 2,
    stream_hint: Optional[bool] = None,
    bn: Optional[int] = None,
    sched: Optional[str] = None,
) -> mx.array:
    """Single-launch deterministic FP32 CSR down projection + combine + optional shared/HC residual.

    Eliminates both the intermediate ``[M, K, H]`` ``down_buf`` (and its BF16
    truncation before the K-way weighted sum) and the separate 5th reduce
    dispatch. Each threadgroup owns ``16`` disjoint output columns across ``4``
    simdgroups (``128`` threads, ``<= 704`` M1 limit). Active experts are
    bucket-sorted in parallel by descending token count via ``simd_ballot``;
    when ``M * K <= DOWN_FUSED_SLOT_MAX_PAIRS`` (``128``), simdgroups steal
    experts dynamically via an intra-TG atomic cursor into disjoint per-slot
    FP32 accumulators (``slot_acc[M * K * 16]``) and reduce slots in fixed
    order so outputs remain bit-exact deterministic even under duplicate expert
    IDs. Larger pair counts use deterministic descending-count LPT snake
    assignment into ``out_acc[4][M * 16]`` (distinct experts per row).
    Supports zero-copy ``[:1]`` one-expert weight views and ``num_unique == 0``.
    """

    op_name = "moe_staged_nax_down_fused"
    rm = str(mode)
    b = int(bits)
    gs = int(group_size)
    m = int(rows)
    tk = int(top_k)
    h = int(hidden)
    cmr = int(column_max_rows)

    if cmr < 0:
        raise ValueError(f"{op_name}: column_max_rows must be >= 0, got {cmr}")
    if not _valid_packing(rm, b, gs):
        raise ValueError(f"{op_name}: unsupported packing mode={rm!r} bits={b} group_size={gs}")
    if not (MIN_ROWS <= m <= DOWN_FUSED_MAX_ROWS):
        raise ValueError(f"{op_name}: rows must be in [{MIN_ROWS}, {DOWN_FUSED_MAX_ROWS}], got {m}")
    if not (MIN_TOP_K <= tk <= MAX_TOP_K) or m * tk > DOWN_FUSED_MAX_PAIRS:
        raise ValueError(f"{op_name}: invalid top_k={tk} for rows={m} (max pairs={DOWN_FUSED_MAX_PAIRS})")
    if h <= 0 or (h % MOE_BN) != 0:
        raise ValueError(f"{op_name}: hidden must be a positive multiple of 64, got {h}")
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise ValueError(f"{op_name}: unsupported out_dtype {out_dtype!r}")

    pairs = m * tk
    if (
        h_grouped.ndim != 2
        or int(h_grouped.shape[0]) != pairs
        or h_grouped.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: h_grouped must be [{pairs}, inter] float16/bfloat16, "
            f"got {tuple(h_grouped.shape)} {h_grouped.dtype}"
        )
    inter = int(h_grouped.shape[1])
    if inter <= 0 or (inter % MOE_BN) != 0:
        raise ValueError(f"{op_name}: inter must be a positive multiple of 64, got {inter}")

    packed_k = (inter * b) // 32
    num_groups = inter // gs
    if (
        dn_w.ndim != 3
        or int(dn_w.shape[0]) < 1
        or int(dn_w.shape[1]) != h
        or int(dn_w.shape[2]) != packed_k
        or dn_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"{op_name}: dn_w must be [>=1, {h}, {packed_k}] uint32, "
            f"got {tuple(dn_w.shape)} {dn_w.dtype}"
        )
    if (
        dn_scales.ndim != 3
        or int(dn_scales.shape[0]) < 1
        or int(dn_scales.shape[1]) != h
        or int(dn_scales.shape[2]) != num_groups
        or dn_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: dn_scales must be [>=1, {h}, {num_groups}] "
            f"float16/bfloat16, got {tuple(dn_scales.shape)} {dn_scales.dtype}"
        )
    is_lut4 = rm == "lut4_lm"
    if is_lut4:
        if dn_biases is not None:
            raise ValueError(f"{op_name}: lut4_lm requires dn_biases=None")
    else:
        if (
            dn_biases is None
            or dn_biases.ndim != 3
            or int(dn_biases.shape[0]) < 1
            or int(dn_biases.shape[1]) != h
            or int(dn_biases.shape[2]) != num_groups
            or dn_biases.dtype != dn_scales.dtype
        ):
            got = "None" if dn_biases is None else f"{tuple(dn_biases.shape)} {dn_biases.dtype}"
            raise ValueError(
                f"{op_name}: affine requires dn_biases "
                f"[>=1, {h}, {num_groups}] {dn_scales.dtype}, got {got}"
            )
    if tuple(route_scores.shape) not in ((m, tk), (pairs,)) or route_scores.dtype not in SUPPORTED_SCORE_DTYPES:
        raise ValueError(
            f"{op_name}: route_scores must be {(m, tk)} or {(pairs,)} "
            f"float32/float16/bfloat16, got {tuple(route_scores.shape)} {route_scores.dtype}"
        )
    if shared_y is not None:
        if tuple(shared_y.shape) != (m, h) or shared_y.dtype not in SUPPORTED_OUT_DTYPES:
            raise ValueError(
                f"{op_name}: shared_y must be {(m, h)} float16/bfloat16/float32, "
                f"got {tuple(shared_y.shape)} {shared_y.dtype}"
            )
    if (hyper is None) != (inject is None):
        raise ValueError(f"{op_name}: hyper and inject must both be provided or both None")
    has_residual = hyper is not None and inject is not None
    hc_count = 1
    if has_residual:
        assert hyper is not None and inject is not None
        hc_count = int(inject.shape[-1])
        if hc_count <= 0 or int(inject.size) != m * hc_count or int(hyper.size) != m * hc_count * h:
            raise ValueError(
                f"{op_name}: invalid hyper/inject shapes {tuple(hyper.shape)} / {tuple(inject.shape)} "
                f"for rows={m} hidden={h}"
            )
        if hyper.dtype != out_dtype or inject.dtype != out_dtype:
            raise ValueError(
                f"{op_name}: hyper ({hyper.dtype}) and inject ({inject.dtype}) must match out_dtype ({out_dtype})"
            )

    _validate_csr_groups(unique_experts, pair_offsets, pair_indices, num_unique, pairs, op_name)
    _require_gpu(op_name)

    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    eff_bn = resolve_down_fused_bn(h, m, bn=bn)
    eff_slot = resolve_down_fused_use_slot(pairs, sched=sched, bn=eff_bn)
    sy_dtype = shared_y.dtype if shared_y is not None else None
    kern = _down_fused_kernel(
        m,
        h,
        inter,
        tk,
        rm,
        b,
        gs,
        h_grouped.dtype,
        dn_scales.dtype,
        route_scores.dtype,
        out_dtype,
        sy_dtype,
        has_residual,
        hc_count,
        cmr,
        use_st,
        eff_bn,
        eff_slot,
    )
    inputs: list[mx.array] = [h_grouped, dn_w, dn_scales]
    if not is_lut4:
        assert dn_biases is not None
        inputs.append(dn_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique, route_scores.reshape(pairs)])
    if shared_y is not None:
        inputs.append(shared_y)
    if has_residual:
        assert hyper is not None and inject is not None
        inputs.extend([hyper.reshape(m, hc_count * h), inject.reshape(m, hc_count)])
        out_shape = (m, hc_count * h)
    else:
        out_shape = (m, h)
    col_tiles = h // eff_bn
    (out,) = kern(
        inputs=inputs,
        grid=(col_tiles * MOE_THREADS, 1, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )
    return out.reshape(*hyper.shape) if (has_residual and hyper is not None) else out


__all__ = [
    "DEFAULT_FUSED_DOWN_MAX_ROWS",
    "DEFAULT_MIN_ROWS",
    "DOWN_FUSED_MAX_PAIRS",
    "DOWN_FUSED_MAX_ROWS",
    "DOWN_FUSED_SLOT_MAX_PAIRS",
    "ENV_MOE_STAGED_NAX",
    "ENV_MOE_STAGED_NAX_DNF_BN",
    "ENV_MOE_STAGED_NAX_DNF_SCHED",
    "ENV_MOE_STAGED_NAX_FUSED_DOWN_MAX_ROWS",
    "ENV_MOE_STAGED_NAX_MIN_ROWS",
    "EXACTNESS_CLASS",
    "FWHT_THREADS",
    "INDIRECT_GRID_U32",
    "INV_SQRT32_F32",
    "LM4_LUT16_EXACT",
    "LM4_MAG_EXACT",
    "LM4_PAIR_LUT_BYTES",
    "MAX_M1_THREADS",
    "MAX_PAIRS",
    "MAX_ROWS",
    "MAX_TG_BYTES",
    "MAX_TOP_K",
    "MIN_ROWS",
    "MIN_TOP_K",
    "MOE_BN",
    "MIN_CORES_FOR_DNF_BN8",
    "MOE_FUSED_DOWN_BN",
    "MOE_FUSED_DOWN_BN_DUAL_DIE",
    "MOE_GU_BN",
    "MOE_SG_N",
    "MOE_THREADS",
    "SUPPORTED_ACCUMULATE",
    "SUPPORTED_DNF_BN",
    "SUPPORTED_DNF_SCHED",
    "SUPPORTED_DTYPES",
    "SUPPORTED_MODES",
    "SUPPORTED_OUT_DTYPES",
    "SUPPORTED_SCORE_DTYPES",
    "available",
    "down_col_tiles",
    "enabled",
    "fwht32_prerotate_rows",
    "fused_down_max_rows",
    "fwht32_prerotate_rows_ref",
    "gate_up_col_tiles",
    "min_rows",
    "moe_staged_nax_down",
    "moe_staged_nax_down_fused",
    "moe_staged_nax_gate_up_glu",
    "resolve_down_fused_bn",
    "resolve_down_fused_use_slot",
    "serves",
    "standalone_down_fused_metal",
    "standalone_down_metal",
    "standalone_fwht32_metal",
    "standalone_gate_up_glu_metal",
    "standalone_gather_x_grouped_metal",
    "tg_memory_bytes",
]
