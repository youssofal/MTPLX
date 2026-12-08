# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple M5+ Metal 4.0 NAX 8-bit affine dense matmul (M = 1..16).

Exactness class: Class C (bounded rounding, native ``half`` for FP16 and native
``bfloat`` for BF16 staged dequant into FP32-accumulated
``mpp::tensor_ops::matmul2d``; target cosine similarity >= 0.99999 vs
``mx.quantized_matmul``).

Architecture (single-SG device-A double-buffered weight stage):
- Reads activations ``x`` directly from a Metal 4.0 device tensor slice (zero
  threadgroup ``x`` staging, zero cross-simdgroup synchronization).
- Each simdgroup owns an independent double-buffered threadgroup weight stage
  (4 KiB/SG at ``stage_k=32`` or 8 KiB/SG at ``stage_k=64``; ``s4x32``/``s8x16``
  at ``stage_k=64`` use single-buffered 4 KiB/SG to stay <= 16 KiB <= 24 KiB).
  Inner K loop uses ``simdgroup_barrier(mem_flags::mem_threadgroup)`` ONLY
  (zero ``threadgroup_barrier`` anywhere in the kernel).
- Overlaps next K-step ``uint4`` weight prefetch (optionally nontemporal via
  ``__builtin_nontemporal_load`` to protect L1/L2/SLC residency of hot tensors)
  with ``matmul2d`` execution; scales and biases stay cached to avoid sub-64B
  sector amplification.
- Applies a golden-ratio K-start offset across column tiles so parallel tiles
  do not stampede the same cold activation cache line simultaneously.
- Supports ``bits == 8``, ``mode == "affine"``, ``group_size in (32, 64)``,
  ``dtype in (mx.float16, mx.bfloat16)``, ``M in 1..16`` (``BM = 8`` for
  ``M <= 8``, ``BM = 16`` for ``9 <= M <= 16``), ``K >= 64`` (``K % 64 == 0``),
  ``N >= 32`` (``N % 32 == 0``), and ``split_k in (1, 2, 4)`` with a single
  fused vectorized FP32 partial reduction launch.
- Hardware guards: Apple10+ (M5+) for NAX, Apple9+ (M3+) for native BF16,
  threadgroup memory strictly ``<= 24 KiB`` (enforced by Metal ``static_assert``),
  threads strictly ``<= 256`` (``< 704`` Apple7/M1 limit), and **zero silent
  CPU/non-NAX fallback** (raises ``RuntimeError`` when Metal GPU or Apple10/M5+
  NAX is unavailable or fallback is forced).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import re
import threading
from typing import Any

import mlx.core as mx

from mtplx import nax_detect

__all__ = [
    "BITS",
    "BK",
    "DEFAULT_STAGE_K",
    "DEFAULT_TARGET_MIN_TGS",
    "ENV_NARROW_TILES",
    "ENV_SMODE_ENABLE",
    "EXACTNESS_CLASS",
    "M1_THREAD_CEILING",
    "MAX_ROWS",
    "MAX_TG_BYTES",
    "MAX_THREADS_PER_TG",
    "MIN_K",
    "MIN_N",
    "MIN_ROWS",
    "MODE",
    "OfflineKernelSpec",
    "REDUCE_THREADS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUPS",
    "SUPPORTED_SPLIT_K",
    "SUPPORTED_STAGE_K",
    "SUPPORTED_TILES",
    "TARGET_SHAPES_QWEN4_35B",
    "available",
    "bf16_hardware_supported",
    "build_metal_header",
    "build_metal_source",
    "build_reduce_header",
    "build_reduce_source",
    "estimate_tg_bytes",
    "kernel_specs_for_offline_compile",
    "nax_q8_matmul",
    "render_offline_metal_source",
    "reset_stats",
    "select_tile",
    "serves",
    "smode_enabled",
    "stats",
    "wins_smode_fence",
]

EXACTNESS_CLASS = "C"
BITS = 8
MODE = "affine"
BK = 64
DEFAULT_STAGE_K = 32
MIN_ROWS = 1
MAX_ROWS = 16
MIN_K = 64
MIN_N = 32
MAX_TG_BYTES = 24 * 1024  # 24,576 B hard threadgroup SRAM ceiling
MAX_THREADS_PER_TG = 256
M1_THREAD_CEILING = 704
REDUCE_THREADS = 256
DEFAULT_TARGET_MIN_TGS = 80

ENV_NARROW_TILES = "MTPLX_NAX_NARROW_TILES"
ENV_SMODE_ENABLE = "MTPLX_NAX_Q8_MATMUL"
_DISABLE_TOKENS = frozenset({"0", "false", "no", "off"})

SUPPORTED_GROUPS: tuple[int, ...] = (32, 64)
SUPPORTED_DTYPES: tuple[mx.Dtype, ...] = (mx.float16, mx.bfloat16)
SUPPORTED_SPLIT_K: tuple[int, ...] = (1, 2, 4)
SUPPORTED_STAGE_K: tuple[int, ...] = (32, 64)

# Supported (n_sgs, sg_n) geometries: BN = n_sgs * sg_n, threads = n_sgs * 32 <= 256.
SUPPORTED_TILES: tuple[tuple[int, int], ...] = (
    (1, 32),  # BN=32,   32 threads (1 SG)
    (2, 16),  # BN=32,   64 threads (2 SGs)
    (2, 32),  # BN=64,   64 threads (2 SGs) - primary M5 native 32-col NAX tile
    (4, 16),  # BN=64,  128 threads (4 SGs) - narrow-tile / high-SG alternative
    (4, 32),  # BN=128, 128 threads (4 SGs)
    (8, 16),  # BN=128, 256 threads (8 SGs)
)

# Representative Qwen4-35B-A3B 8-bit affine dense target shapes as (K, N).
TARGET_SHAPES_QWEN4_35B: dict[str, tuple[int, int]] = {
    "GDN.in_proj_fused": (2048, 12352),
    "QSA.qkv_fused": (2048, 9856),
    "QSA.q_proj": (2048, 8192),
    "dense_6144": (2048, 6144),
    "GDN.in_proj_z": (2048, 4096),
    "GDN.out_proj": (4096, 2048),
    "QSA.o_proj": (4096, 2048),
    "lm_head": (2048, 248320),
}

_FALSY = frozenset({"0", "false", "off", "no", "disabled"})
_ARCH_GEN_RE = re.compile(r"(\d{2})([pgsd])$")

_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "calls": 0,
    "rows_total": 0,
    "split_k_calls": 0,
    "fp16_calls": 0,
    "bf16_calls": 0,
}


@dataclass(frozen=True)
class OfflineKernelSpec:
    """Exact Metal kernel header, signature, and source for offline compilation."""

    name: str
    kind: str  # "matmul" or "reduce"
    dtype: mx.Dtype
    header: str
    input_params: tuple[tuple[str, str], ...]
    output_params: tuple[tuple[str, str], ...]
    source: str
    threads: int
    tg_bytes: int
    bm: int
    n_sgs: int
    sg_n: int
    group_size: int
    split_k: int
    sample_m: int
    sample_k: int
    sample_n: int


def stats() -> dict[str, int]:
    """Return a snapshot of kernel launch counters."""
    with _LOCK:
        return dict(_STATS)


def reset_stats() -> None:
    """Reset kernel launch counters (intended for unit tests and benches)."""
    with _LOCK:
        for key in _STATS:
            _STATS[key] = 0


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _metal_type(dtype: Any) -> str:
    if isinstance(dtype, mx.Dtype):
        if dtype == mx.float16:
            return "half"
        if dtype == mx.bfloat16:
            return "bfloat"
    raise ValueError(f"nax_q8_matmul: unsupported dtype {dtype!r}; expected float16 or bfloat16")


def _dtype_tag(dtype: Any) -> str:
    if isinstance(dtype, mx.Dtype):
        if dtype == mx.float16:
            return "fp16"
        if dtype == mx.bfloat16:
            return "bf16"
    raise ValueError(f"nax_q8_matmul: unsupported dtype {dtype!r}; expected float16 or bfloat16")


def bf16_hardware_supported(architecture: str | None = None) -> bool:
    """True on Apple9+ GPUs (M3/M4/M5+: gen >= 15, phone class gen >= 16) with native BF16."""
    arch = nax_detect.gpu_architecture() if architecture is None else architecture
    if not isinstance(arch, str) or not arch.strip():
        return False
    match = _ARCH_GEN_RE.search(arch.lower())
    if match is None:
        return False
    gen = int(match.group(1))
    suffix = match.group(2)
    return gen >= (16 if suffix == "p" else 15)


def _narrow_tile_available(architecture: str | None = None) -> bool:
    """True on Apple11/M6+ NAX GPUs with half-height 8x16x16 narrow tiles."""
    if not nax_detect.nax_available():
        return False
    raw = os.environ.get(ENV_NARROW_TILES, "").strip().lower()
    if raw:
        return raw not in _FALSY
    arch = nax_detect.gpu_architecture() if architecture is None else architecture
    if not isinstance(arch, str):
        return False
    match = _ARCH_GEN_RE.search(arch.lower())
    if match is None:
        return False
    gen = int(match.group(1))
    suffix = match.group(2)
    return gen >= (19 if suffix == "p" else 18)


def available() -> bool:
    """True iff Metal GPU + Apple10/M5+ NAX are active and fallback is not forced."""
    if nax_detect.gpu_family_fallback_forced():
        return False
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and bool(nax_detect.nax_available())
    )


def _require_nax_gpu(dtype: Any = None) -> None:
    """Fail closed with RuntimeError when non-GPU, non-NAX, non-Apple9 BF16, or fallback forced."""
    if nax_detect.gpu_family_fallback_forced():
        raise RuntimeError(
            "nax_q8_matmul refuses to run while "
            f"{nax_detect.FORCE_FALLBACK_ENV}=1 (zero silent fallback)"
        )
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            "nax_q8_matmul requires Metal GPU default device "
            f"(default_device={mx.default_device()!r}, "
            f"metal_available={mx.metal.is_available()})"
        )
    if not nax_detect.nax_available():
        raise RuntimeError(
            "nax_q8_matmul requires an Apple M5+ (Metal 4.0 NAX) GPU "
            f"(architecture={nax_detect.gpu_architecture()!r})"
        )
    if dtype == mx.bfloat16:
        arch = nax_detect.gpu_architecture()
        if isinstance(arch, str) and not bf16_hardware_supported(arch):
            raise RuntimeError(
                "nax_q8_matmul BF16 requires Apple9+ (M3+) hardware "
                f"(architecture={arch!r})"
            )


def serves(
    m: int,
    k: int,
    n: int,
    *,
    bits: int = 8,
    group_size: int = 64,
    mode: str = "affine",
    dtype: Any = mx.float16,
) -> bool:
    """Return True iff ``nax_q8_matmul`` supports this exact shape, packing, and dtype.

    This predicate checks hardware-family fallback forcing, Apple9+ BF16 support
    (when a GPU architecture string is reported), and the mathematical kernel
    contract without requiring ``mx.default_device() == mx.gpu`` so pure-CPU
    unit tests can inspect eligibility safely. Pair with ``available()`` before
    dispatching live GPU calls.
    """
    if nax_detect.gpu_family_fallback_forced():
        return False
    if not (
        _is_strict_int(m)
        and _is_strict_int(k)
        and _is_strict_int(n)
        and _is_strict_int(bits)
        and _is_strict_int(group_size)
    ):
        return False
    if not isinstance(mode, str) or mode.lower() != MODE:
        return False
    if bits != BITS or group_size not in SUPPORTED_GROUPS:
        return False
    if not isinstance(dtype, mx.Dtype) or dtype not in SUPPORTED_DTYPES:
        return False
    if dtype == mx.bfloat16:
        arch = nax_detect.gpu_architecture()
        if isinstance(arch, str) and not bf16_hardware_supported(arch):
            return False
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if k < MIN_K or (k % BK) != 0:
        return False
    if n < MIN_N or (n % MIN_N) != 0:
        return False
    return True


def smode_enabled() -> bool:
    """Default ON in opt-in S-Mode verify scope; ``MTPLX_NAX_Q8_MATMUL=0`` disables."""
    raw = os.environ.get(ENV_SMODE_ENABLE)
    if raw is not None and raw.strip().lower() in _DISABLE_TOKENS:
        return False
    return available()


def wins_smode_fence(
    m: int,
    k: int,
    n: int,
    *,
    bits: int = 8,
    group_size: int = 64,
    mode: str = "affine",
    dtype: Any = mx.float16,
) -> bool:
    """Empirical Apple M5 Max S-Mode speed fence vs both stock MLX and qproduct.

    Calibrated via zero-contention batched-CB rotated cold-DRAM A B A B sweeps
    (FP16 + BF16, ``group_size=64``) across Qwen4-35B-A3B dense projections and
    ``lm_head``:
    - ``M <= 5``: stock MLX / qproduct wins every shape -> False (no M=4 reg).
    - ``lm_head`` (``N >= 131072``): ``8 <= M <= 16`` (1.12-1.15 ms, 479 GB/s).
    - Compact ``lm_head`` (``65536 <= N < 131072``): ``8 <= M <= 16`` (0.33 ms).
    - Wide input proj (``10240 <= N < 65536``, e.g. GDN 12352): ``8 <= M <= 16``
      (FP16) and ``9 <= M <= 16`` (BF16).
    - QSA fused/q proj (``8192 <= N < 10240``): ``9 <= M <= 16`` for both dtypes,
      plus ``M == 8`` on FP16 ``N >= 9216`` (``qkv_fused`` 9856).
    - Mid dense (``4096 < N < 8192``, e.g. 6144): ``9 <= M <= 16`` (both dtypes)
      plus ``6 <= M <= 8`` (FP16).
    - Output / gate proj (``2048 <= N <= 4096`` with ``K >= 4096`` or ``N == 4096``):
      ``9 <= M <= 16`` (both dtypes).
    """
    if m < 6 or not serves(m, k, n, bits=bits, group_size=group_size, mode=mode, dtype=dtype):
        return False
    if n >= 65536:
        return 8 <= m <= 16
    if n >= 10240:
        return (8 <= m <= 16) if dtype == mx.float16 else (9 <= m <= 16)
    if n >= 8192:
        if 9 <= m <= 16:
            return True
        return m == 8 and dtype == mx.float16 and n >= 9216
    if n > 4096:
        return (6 <= m <= 16) if dtype == mx.float16 else (9 <= m <= 16)
    if 2048 <= n <= 4096 and (k >= 4096 or (n == 4096 and k >= 2048)):
        return 9 <= m <= 16
    return False


def _w_buf_count(n_sgs: int, sg_n: int, stage_k: int, *, stage_x: bool = False) -> int:
    """Return number of per-SG threadgroup weight buffers (2 unless exceeding 24 KiB)."""
    if stage_x:
        return 1
    if stage_k == 32:
        return 2
    return 2 if (n_sgs * sg_n <= 64) else 1


def _auto_stage_params(n: int, *, narrow_tiles: bool = False, bm: int = 8) -> tuple[int, bool]:
    """Return optimal ``(stage_k, stage_x)`` for output width ``n`` on Apple10+.

    - ``N >= 65536`` (``lm_head`` / compact head): ``stage_k=64, stage_x=True``
      shares double-buffered ``x`` across all 4 SGs (avoids 4x duplicate LSU reads
      against the 540 MB weight stream; measured 1.12-1.14 ms = 479 GB/s).
    - ``9856 <= N < 65536`` (``in_proj_fused`` / ``qkv_fused``): ``stage_k=64,
      stage_x=False`` (full 64 B coalesced nontemporal weight burst, zero TG
      ``x`` stage, zero ``threadgroup_barrier``, per-TG golden-ratio K spread).
    - ``N < 9856`` (``q_proj``, ``6144``, ``4096``, ``out_proj``): ``stage_k=32,
      stage_x=False`` (4 KiB/SG double-buffered weight stage, 8 SGs/core).
    """
    if n >= 65536 and not (bm == 8 and narrow_tiles):
        return 64, True
    if n >= 9856:
        return 64, False
    return 32, False


def estimate_tg_bytes(
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    stage_k: int = DEFAULT_STAGE_K,
    stage_x: bool = False,
) -> int:
    """Return exact byte size of ``struct alignas(16) TgMem`` for a tile geometry.

    Device-A direct tensor layout (``stage_x=False``, default for all trunk
    projections) eliminates threadgroup ``x`` staging completely:
    - ``T w[n_sgs][w_bufs][sg_n * stage_k]`` (2 bytes/element for ``half``/``bfloat``).
      * At ``stage_k=32`` (always double-buffered, ``w_bufs=2``):
        ``128 * bn`` bytes (4 KiB for ``s1x32``, 8 KiB for ``s2x32``, 16 KiB for ``s4x32``).
      * At ``stage_k=64`` (``w_bufs=2`` for ``bn <= 64``, ``w_bufs=1`` for ``bn == 128``):
        ``256 * bn`` for ``bn <= 64`` (8 KiB / 16 KiB) and ``128 * bn`` (16 KiB) for ``bn == 128``.
    Wide vocabulary heads (``stage_x=True``, ``N >= 65536``) add shared
    double-buffered ``T x[2][bm * stage_k]`` with ``w_bufs=1`` (18/20 KiB for ``s4x32``).
    """
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm}; expected 8 or 16")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported (n_sgs, sg_n)=({n_sgs}, {sg_n})")
    if not _is_strict_int(stage_k) or stage_k not in SUPPORTED_STAGE_K:
        raise ValueError(f"Unsupported stage_k={stage_k!r}; expected one of {SUPPORTED_STAGE_K}")
    w_bufs = _w_buf_count(n_sgs, sg_n, stage_k, stage_x=stage_x)
    x_bytes = (2 * bm * stage_k * 2) if stage_x else 0
    return x_bytes + n_sgs * w_bufs * sg_n * stage_k * 2


def select_tile(
    m: int,
    k: int,
    n: int,
    *,
    split_k: int | None = None,
    narrow_tiles: bool | None = None,
    target_min_tgs: int = DEFAULT_TARGET_MIN_TGS,
    stage_k: int = DEFAULT_STAGE_K,
) -> tuple[int, int, int, int]:
    """Select ``(bm, n_sgs, sg_n, split_k)`` for ``M in 1..16``.

    Design rationale:
    - ``bm = 8`` for ``1 <= M <= 8`` and ``bm = 16`` for ``9 <= M <= 16``, so
      ``gy == 1`` always and every weight byte is read **once** across all ``M``
      rows (and partitioned disjointly across K when ``split_k > 1``).
    - Default M5 NAX column width ``sg_n = 32`` fills the native 32-column MMA
      unit (``12352 = 64 * 193``, ``9856 = 64 * 154``, ``8192 = 64 * 128``,
      ``248320 = 64 * 3880``).
    - Guarantees ``threads <= 256 < 704`` and ``estimate_tg_bytes <= 24 KiB``.
    """
    if not (_is_strict_int(m) and _is_strict_int(k) and _is_strict_int(n)):
        raise ValueError(f"Expected integer m, k, n; got m={m!r}, k={k!r}, n={n!r}")
    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"Expected 1 <= m <= 16; got m={m}")
    if k < MIN_K or (k % BK) != 0:
        raise ValueError(f"Expected k >= 64 and k % 64 == 0; got k={k}")
    if n < MIN_N or (n % MIN_N) != 0:
        raise ValueError(f"Expected n >= 32 and n % 32 == 0; got n={n}")

    bm = 8 if m <= 8 else 16
    use_narrow = _narrow_tile_available() if narrow_tiles is None else bool(narrow_tiles)

    if n < 64 or n <= 1024:
        n_sgs, sg_n = (2, 16) if (bm == 8 and use_narrow) else (1, 32)
    elif n >= 9856 and not (bm == 8 and use_narrow):
        n_sgs, sg_n = (4, 32)
    else:
        n_sgs, sg_n = (4, 16) if (bm == 8 and use_narrow) else (2, 32)

    bn = n_sgs * sg_n
    if split_k is None:
        n_tiles = (n + bn - 1) // bn
        k_blocks = k // BK
        eff_sk = 1
        # Only split-K on deep output projections (N <= 2048, K >= 4096) where
        # single-pass TGs <= 32 under-fill 40-core GPUs; 2048->4096/6144/8192 run
        # fastest single-pass (zero FP32 partial reduction launch).
        if n <= 2048 and k >= 4096 and n_tiles < int(target_min_tgs):
            for cand in (2, 4):
                if k_blocks >= cand * 8:
                    eff_sk = cand
                    if n_tiles * eff_sk >= int(target_min_tgs):
                        break
    else:
        if not _is_strict_int(split_k) or split_k not in SUPPORTED_SPLIT_K:
            raise ValueError(
                f"Unsupported split_k={split_k!r}; expected one of {SUPPORTED_SPLIT_K}"
            )
        eff_sk = int(split_k)

    threads = n_sgs * 32
    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=stage_k)
    if threads > MAX_THREADS_PER_TG or threads >= M1_THREAD_CEILING:
        raise ValueError(f"Tile ({bm}, {n_sgs}, {sg_n}) violates thread limit: {threads}")
    if tg_bytes > MAX_TG_BYTES:
        raise ValueError(
            f"Tile ({bm}, {n_sgs}, {sg_n}) exceeds TG memory limit: {tg_bytes} > {MAX_TG_BYTES}"
        )
    return bm, n_sgs, sg_n, eff_sk


# ---------------------------------------------------------------------------
# Metal 4.0 NAX Shader Generation (Clean-Room, Zero Silent Fallback)
# ---------------------------------------------------------------------------

_MPP_HEADER_CACHED = """\
#include <metal_stdlib>
#include <metal_simdgroup>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_Q8_HAS_METAL4_MPP 1
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_Q8_HAS_METAL4_MPP 0
#define MTPLX_HAS_METAL4_MPP 0
#error "mtplx nax_q8_matmul requires Metal 4.0 with tensor MPP support (no silent fallback)"
#endif

using namespace metal;

template <typename PtrT>
inline uint4 q8_load_x_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_x_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}
"""

_MPP_HEADER_NONTEMPORAL = """\
#include <metal_stdlib>
#include <metal_simdgroup>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_Q8_HAS_METAL4_MPP 1
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_Q8_HAS_METAL4_MPP 0
#define MTPLX_HAS_METAL4_MPP 0
#error "mtplx nax_q8_matmul requires Metal 4.0 with tensor MPP support (no silent fallback)"
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_Q8_NONTEMPORAL 1
#endif
#endif

using namespace metal;

template <typename PtrT>
inline uint4 q8_load_x_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_x_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const device PtrT* p) {
#if defined(MTPLX_Q8_NONTEMPORAL)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p));
#else
  return *reinterpret_cast<const device uint4*>(p);
#endif
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}
"""

_UNPACK_HALF_HDR = """\
// Unpack 16 packed uint8 affine weights (one 128-bit uint4) -> two 128-bit TG stores.
// Uses native fused half4 FMA (single rounding, zero intermediate half overflow).
inline void q8_unpack_16(uint4 p, half sc, half bi, threadgroup uint4* dst) {
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  const half4 v0 = fma(half4(as_type<uchar4>(p.x)), sc4, bi4);
  const half4 v1 = fma(half4(as_type<uchar4>(p.y)), sc4, bi4);
  const half4 v2 = fma(half4(as_type<uchar4>(p.z)), sc4, bi4);
  const half4 v3 = fma(half4(as_type<uchar4>(p.w)), sc4, bi4);
  dst[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  dst[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
}
"""

_UNPACK_BFLOAT_HDR = """\
// Unpack 16 packed uint8 affine weights (one 128-bit uint4) -> two 128-bit TG stores.
// Evaluates affine q * sc + bi in FP32 FMA before single-rounding to bfloat4:
// avoids both half 65504 overflow and intermediate BF16 cancellation near zero.
inline void q8_unpack_16(uint4 p, bfloat sc, bfloat bi, threadgroup uint4* dst) {
  const float4 sc4 = float4(float(sc));
  const float4 bi4 = float4(float(bi));
  const bfloat4 v0 = bfloat4(fma(float4(as_type<uchar4>(p.x)), sc4, bi4));
  const bfloat4 v1 = bfloat4(fma(float4(as_type<uchar4>(p.y)), sc4, bi4));
  const bfloat4 v2 = bfloat4(fma(float4(as_type<uchar4>(p.z)), sc4, bi4));
  const bfloat4 v3 = bfloat4(fma(float4(as_type<uchar4>(p.w)), sc4, bi4));
  dst[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  dst[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
}
"""

_REDUCE_HEADER_BASE = """\
#include <metal_stdlib>
using namespace metal;

inline float4 q8_load_f4(const device float* p, uint64_t v_idx) {
  return reinterpret_cast<const device float4*>(p)[v_idx];
}

inline float4 q8_load_f4(const constant float* p, uint64_t v_idx) {
  return reinterpret_cast<const constant float4*>(p)[v_idx];
}

inline void q8_store_t4(device half* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device half4*>(out)[v_idx] = half4(v);
}

inline void q8_store_t4(device bfloat* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device bfloat4*>(out)[v_idx] = bfloat4(v);
}
"""


def build_metal_header(dtype: mx.Dtype, *, nontemporal_w: bool = True) -> str:
    """Build the Metal 4.0 MPP header specialized for ``dtype`` (FP16 or BF16)."""
    io_t = _metal_type(dtype)
    base = _MPP_HEADER_NONTEMPORAL if nontemporal_w else _MPP_HEADER_CACHED
    if io_t == "half":
        return base + "\n" + _UNPACK_HALF_HDR
    return base + "\n" + _UNPACK_BFLOAT_HDR


def build_reduce_header(dtype: mx.Dtype) -> str:
    """Build the Metal header for the fused split-K FP32 partial reduction kernel."""
    _ = _metal_type(dtype)
    return _REDUCE_HEADER_BASE


def _validate_kernel_params(
    dtype: mx.Dtype,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
    stage_k: int = DEFAULT_STAGE_K,
    stage_x: bool = False,
) -> tuple[str, int, int, int, int]:
    io_t = _metal_type(dtype)
    if not _is_strict_int(group_size) or group_size not in SUPPORTED_GROUPS:
        raise ValueError(f"Unsupported group_size={group_size!r}; expected one of {SUPPORTED_GROUPS}")
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm!r}; expected 8 or 16")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported tile (n_sgs={n_sgs}, sg_n={sg_n})")
    if not _is_strict_int(split_k) or split_k not in SUPPORTED_SPLIT_K:
        raise ValueError(f"Unsupported split_k={split_k!r}; expected one of {SUPPORTED_SPLIT_K}")
    if not _is_strict_int(stage_k) or stage_k not in SUPPORTED_STAGE_K:
        raise ValueError(f"Unsupported stage_k={stage_k!r}; expected one of {SUPPORTED_STAGE_K}")
    if stage_x and stage_k != 64:
        raise ValueError(f"stage_x=True requires stage_k=64; got stage_k={stage_k}")
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    w_bufs = _w_buf_count(n_sgs, sg_n, stage_k, stage_x=stage_x)
    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=stage_k, stage_x=stage_x)
    if threads > MAX_THREADS_PER_TG or threads >= M1_THREAD_CEILING:
        raise ValueError(f"Thread count {threads} exceeds ceiling")
    if tg_bytes > MAX_TG_BYTES:
        raise ValueError(f"TG memory {tg_bytes} exceeds {MAX_TG_BYTES}")
    return io_t, bn, threads, w_bufs, tg_bytes


def build_metal_source(
    dtype: mx.Dtype,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    split_k: int = 1,
    stage_k: int = DEFAULT_STAGE_K,
    k_spread: bool = True,
    stage_x: bool = False,
) -> str:
    """Build the Metal 4.0 NAX ``matmul2d`` kernel body for 8-bit affine projections.

    Expects compile-time template constants ``M``, ``K``, ``N`` (supplied via
    ``mx.fast.metal_kernel(..., template=[("M", m), ("K", k), ("N", n)])``).
    When ``stage_x=False`` (default for all trunk projections), each simdgroup
    streams ``x`` directly from a device tensor slice and synchronizes solely
    with ``simdgroup_barrier``. When ``stage_x=True`` (wide vocab heads
    ``N >= 65536``), all SGs share a double-buffered threadgroup ``x`` stage to
    eliminate duplicate LSU reads against the 540 MB cold weight stream.
    """
    io_t, bn, threads, w_bufs, expected_tg_bytes = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k, stage_k, stage_x=stage_x
    )
    zero_lit = "0.0h" if io_t == "half" else "bfloat(0.0f)"

    if stage_x:
        w_passes = sg_n // 8
        x_vec4s = bm * 8
        g_expr_x = "(k_pos >> 6u)" if group_size == 64 else "((k_pos >> 5u) + (q_idx >> 1u))"
        tg_sync = (
            "simdgroup_barrier(mem_flags::mem_threadgroup);"
            if n_sgs == 1
            else "threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        if split_k == 1:
            k_b = "  const uint32_t k_start = 0u;\n  const uint32_t k_end = uint32_t(K);"
            ow = f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"
        else:
            k_b = (
                "  const uint32_t sk = threadgroup_position_in_grid.z;\n"
                "  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;\n"
                f"  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;\n"
                "  const uint32_t k_start = min(uint32_t(K), sk * KB_PER_SK * 64u);\n"
                "  const uint32_t k_end = min(uint32_t(K), (sk + 1u) * KB_PER_SK * 64u);"
            )
            ow = (
                "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
                "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
            )

        def _load_x(kv: str, be: str, ind: str) -> str:
            return (
                f"{ind}{{\n"
                f"{ind}  threadgroup uint4* xdst = reinterpret_cast<threadgroup uint4*>(&tg.x[{be}][0]);\n"
                f"{ind}  #pragma clang loop unroll(full)\n"
                f"{ind}  for (uint32_t v = tid; v < {x_vec4s}u; v += {threads}u) {{\n"
                f"{ind}    const uint32_t xr = v >> 3u;\n"
                f"{ind}    const uint32_t xc = (v & 7u) << 3u;\n"
                f"{ind}    if (kAlignedM || xr < uint32_t(M)) {{\n"
                f"{ind}      xdst[v] = q8_load_x_u4(x + uint64_t(xr) * uint64_t(K) + uint64_t({kv} + xc));\n"
                f"{ind}    }} else {{\n"
                f"{ind}      xdst[v] = uint4(0u);\n"
                f"{ind}    }}\n"
                f"{ind}  }}\n"
                f"{ind}}}"
            )

        def _pf_wx(kv: str, ind: str) -> str:
            ge = g_expr_x.replace("k_pos", kv)
            return (
                f"{ind}{{\n"
                f"{ind}  const uint64_t wk_off = uint64_t(({kv} >> 2u) + (q_idx << 2u));\n"
                f"{ind}  const uint64_t g_off = uint64_t({ge});\n"
                f"{ind}  #pragma clang loop unroll(full)\n"
                f"{ind}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
                f"{ind}    if (kAlignedN || (gn0 + p * 8u) < uint32_t(N)) {{\n"
                f"{ind}      pw[p] = q8_load_w_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);\n"
                f"{ind}      const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;\n"
                f"{ind}      psc[p] = scales[sbo];\n"
                f"{ind}      pbi[p] = biases[sbo];\n"
                f"{ind}    }} else {{\n"
                f"{ind}      pw[p] = uint4(0u); psc[p] = {zero_lit}; pbi[p] = {zero_lit};\n"
                f"{ind}    }}\n"
                f"{ind}  }}\n"
                f"{ind}}}"
            )

        return f"""\
  static_assert((uint32_t(M) >= {MIN_ROWS}u) && (uint32_t(M) <= {MAX_ROWS}u),
                "nax_q8_matmul requires 1 <= M <= 16");
  static_assert(uint32_t(M) <= {bm}u,
                "nax_q8_matmul requires M <= BM");
  static_assert((uint32_t(K) >= {MIN_K}u) && ((uint32_t(K) % {BK}u) == 0u),
                "nax_q8_matmul requires K >= 64 and K % 64 == 0");
  static_assert((uint32_t(N) >= {MIN_N}u) && ((uint32_t(N) % {MIN_N}u) == 0u),
                "nax_q8_matmul requires N >= 32 and N % 32 == 0");
  static_assert(({threads}u <= {MAX_THREADS_PER_TG}u) && ({threads}u < {M1_THREAD_CEILING}u),
                "nax_q8_matmul exceeds threadgroup size ceiling");

  constexpr uint32_t NUM_GROUPS = uint32_t(K) / {group_size}u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 4u;
  constexpr uint64_t W_ROW_STEP = uint64_t(8u) * uint64_t(PACKED_K);
  constexpr uint64_t SB_ROW_STEP = uint64_t(8u) * uint64_t(NUM_GROUPS);
  constexpr bool kAlignedM = (uint32_t(M) == {bm}u);
  constexpr bool kAlignedN = ((uint32_t(N) % {bn}u) == 0u);

  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  if (n_tile >= uint32_t(N)) return;
{k_b}

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  struct alignas(16) TgMem {{
    {io_t} x[2][{bm * 64}];
    {io_t} w[{n_sgs}][{sg_n * 64}];
  }};
  static_assert(sizeof(TgMem) == {expected_tg_bytes}u, "nax_q8_matmul TgMem size drift");
  static_assert(sizeof(TgMem) <= {MAX_TG_BYTES}u, "nax_q8_matmul TgMem exceeds 24 KiB ceiling");
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA0 = tensor<threadgroup {io_t}, extents<int, 64, {bm}>, tensor_inline>(&tg.x[0][0], extents<int, 64, {bm}>());
  auto tA1 = tensor<threadgroup {io_t}, extents<int, 64, {bm}>, tensor_inline>(&tg.x[1][0], extents<int, 64, {bm}>());
  auto tB = tensor<threadgroup {io_t}, extents<int, 64, {sg_n}>, tensor_inline>(&tg.w[sg][0], extents<int, 64, {sg_n}>());
  auto ct = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }}

  if (k_start < k_end) {{
    const uint32_t r_local = lane >> 2u;
    const uint32_t q_idx = lane & 3u;
    const uint32_t gn0 = n_tile + sg * {sg_n}u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
    threadgroup uint4* wd4_base = reinterpret_cast<threadgroup uint4*>(&tg.w[sg][r_local * 64u + q_idx * 16u]);
    uint4 pw[{w_passes}];
    {io_t} psc[{w_passes}];
    {io_t} pbi[{w_passes}];
{_load_x("k_start", "0u", "    ")}
{_pf_wx("k_start", "    ")}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {w_passes}u; ++p) q8_unpack_16(pw[p], psc[p], pbi[p], wd4_base + p * 64u);
    {tg_sync}
    uint32_t buf = 0u;
    for (uint32_t k0 = k_start; k0 < k_end; k0 += 64u) {{
      const uint32_t k_next = k0 + 64u;
      const bool has_next = (k_next < k_end);
      if (has_next) {{
{_pf_wx("k_next", "        ")}
{_load_x("k_next", "buf ^ 1u", "        ")}
      }}
      if (buf == 0u) mm.run(tA0, tB, ct); else mm.run(tA1, tB, ct);
      if (has_next) {{
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {w_passes}u; ++p) q8_unpack_16(pw[p], psc[p], pbi[p], wd4_base + p * 64u);
        {tg_sync}
        buf ^= 1u;
      }}
    }}
  }}
  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = uint32_t(coord[1]);
      if ((kAlignedM || gm < uint32_t(M)) && (kAlignedN || gn < uint32_t(N))) {{
        {ow}
      }}
    }}
  }}
"""

    if stage_k == 32:
        # 2 lanes/row (16 packed u8 per lane = 32 B/row) x 16 rows per pass.
        rows_per_pass = 16
        w_passes = sg_n // rows_per_pass
        lane_map = (
            "    const uint32_t r_local = lane >> 1u;\n"
            "    const uint32_t q_idx = lane & 1u;"
        )
        step_shift = 5
        wk_step_u32 = 8  # 32 bytes = 8 uint32 words per K-step
        if group_size == 64:
            g_expr = "((s_var) >> 1u)"
            reload_sb_cond = "(((s_next) >> 1u) != ((s_cur) >> 1u))"
        else:
            g_expr = "(s_var)"
            reload_sb_cond = "true"
    else:
        # 4 lanes/row (16 packed u8 per lane = 64 B contiguous sector/row) x 8 rows per pass.
        rows_per_pass = 8
        w_passes = sg_n // rows_per_pass
        lane_map = (
            "    const uint32_t r_local = lane >> 2u;\n"
            "    const uint32_t q_idx = lane & 3u;"
        )
        step_shift = 6
        wk_step_u32 = 16  # 64 bytes = 16 uint32 words per K-step
        if group_size == 64:
            g_expr = "(s_var)"
            reload_sb_cond = "true"
        else:
            g_expr = "(((s_var) << 1u) + (q_idx >> 1u))"
            reload_sb_cond = "true"

    if split_k == 1:
        k_bounds = (
            "  const uint32_t step_begin = 0u;\n"
            f"  const uint32_t step_end = uint32_t(K) >> {step_shift}u;"
        )
        out_write = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"
        )
    else:
        steps_per_blk = BK // stage_k
        k_bounds = (
            "  const uint32_t sk = threadgroup_position_in_grid.z;\n"
            "  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;\n"
            f"  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;\n"
            f"  const uint32_t step_begin = min(uint32_t(K) >> {step_shift}u, sk * KB_PER_SK * {steps_per_blk}u);\n"
            f"  const uint32_t step_end = min(uint32_t(K) >> {step_shift}u, (sk + 1u) * KB_PER_SK * {steps_per_blk}u);"
        )
        out_write = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
        )

    if k_spread:
        # Per-threadgroup 16-bit golden-ratio K-start offset: keeps all SGs in
        # the same TG sharing the same x slice in L1 while spreading distinct
        # TGs across K (measured 13-20% faster than per-SG spread at M=12..16).
        if stage_k == 32 and group_size == 64:
            spread_init = (
                "    const uint32_t tile_id = threadgroup_position_in_grid.x;\n"
                "    const uint32_t n_pairs = n_steps >> 1u;\n"
                "    const uint32_t pair_off = uint32_t("
                "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_pairs)) >> 16u);\n"
                "    const uint32_t step_first = step_begin + (pair_off << 1u);"
            )
        else:
            spread_init = (
                "    const uint32_t tile_id = threadgroup_position_in_grid.x;\n"
                "    const uint32_t step_first = step_begin + uint32_t("
                "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_steps)) >> 16u);"
            )
    else:
        spread_init = "    const uint32_t step_first = step_begin;"

    def _emit_prefetch_w(step_var: str, indent: str, *, conditional_sb: bool) -> str:
        ge = g_expr.replace("s_var", step_var)
        lines = [
            f"{indent}{{",
            f"{indent}  const uint64_t wk_off = uint64_t({step_var} * {wk_step_u32}u + (q_idx << 2u));",
        ]
        if conditional_sb and reload_sb_cond != "true":
            cond = reload_sb_cond.replace("s_next", step_var).replace("s_cur", "s_cur")
            lines.append(f"{indent}  const bool load_sb = {cond};")
            lines.append(f"{indent}  const uint64_t g_off = uint64_t({ge});")
            lines.append(f"{indent}  #pragma clang loop unroll(full)")
            lines.append(f"{indent}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{")
            lines.append(
                f"{indent}    if (kAlignedN || (gn0 + p * {rows_per_pass}u) < uint32_t(N)) {{"
            )
            lines.append(
                f"{indent}      pw[p] = q8_load_w_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);"
            )
            lines.append(f"{indent}      if (load_sb) {{")
            lines.append(
                f"{indent}        const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;"
            )
            lines.append(f"{indent}        psc[p] = scales[sbo];")
            lines.append(f"{indent}        pbi[p] = biases[sbo];")
            lines.append(f"{indent}      }}")
            lines.append(f"{indent}    }} else {{")
            lines.append(f"{indent}      pw[p] = uint4(0u);")
            lines.append(f"{indent}      psc[p] = {zero_lit};")
            lines.append(f"{indent}      pbi[p] = {zero_lit};")
            lines.append(f"{indent}    }}")
            lines.append(f"{indent}  }}")
        else:
            lines.append(f"{indent}  const uint64_t g_off = uint64_t({ge});")
            lines.append(f"{indent}  #pragma clang loop unroll(full)")
            lines.append(f"{indent}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{")
            lines.append(
                f"{indent}    if (kAlignedN || (gn0 + p * {rows_per_pass}u) < uint32_t(N)) {{"
            )
            lines.append(
                f"{indent}      pw[p] = q8_load_w_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);"
            )
            lines.append(
                f"{indent}      const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;"
            )
            lines.append(f"{indent}      psc[p] = scales[sbo];")
            lines.append(f"{indent}      pbi[p] = biases[sbo];")
            lines.append(f"{indent}    }} else {{")
            lines.append(f"{indent}      pw[p] = uint4(0u);")
            lines.append(f"{indent}      psc[p] = {zero_lit};")
            lines.append(f"{indent}      pbi[p] = {zero_lit};")
            lines.append(f"{indent}    }}")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")
        return "\n".join(lines)

    pro_w = _emit_prefetch_w("step_first", "    ", conditional_sb=False)
    nxt_w = _emit_prefetch_w("s_next", "        ", conditional_sb=True)
    wd4_stride_u4 = rows_per_pass * (stage_k // 8)  # 8 elems per uint4 (2 bytes each)

    if w_bufs == 2:
        tb_decl = (
            f"  auto tB0 = tensor<threadgroup {io_t}, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, {stage_k}, {sg_n}>());\n"
            f"  auto tB1 = tensor<threadgroup {io_t}, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][1][0], extents<int, {stage_k}, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][0][r_local * {stage_k}u + q_idx * 16u]);\n"
            "    threadgroup uint4* wd4_1 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][1][r_local * {stage_k}u + q_idx * 16u]);"
        )
        loop_body = (
            "    uint32_t s_cur = step_first;\n"
            "    uint32_t buf = 0u;\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      threadgroup uint4* wd4 = (buf == 0u) ? wd4_0 : wd4_1;\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"        q8_unpack_16(pw[p], psc[p], pbi[p], wd4 + p * {wd4_stride_u4}u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;\n"
            "      const bool has_next = (walked + 1u < n_steps);\n"
            "      if (has_next) {\n"
            f"{nxt_w}\n"
            "      }\n"
            f"      auto a_sl = a_dev.template slice<{stage_k}, M>(int(s_cur << {step_shift}u), 0);\n"
            "      if (buf == 0u) {\n"
            "        mm.run(a_sl, tB0, ct);\n"
            "      } else {\n"
            "        mm.run(a_sl, tB1, ct);\n"
            "      }\n"
            "      buf ^= 1u;\n"
            "      s_cur = s_next;\n"
            "    }"
        )
    else:
        tb_decl = (
            f"  auto tB0 = tensor<threadgroup {io_t}, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, {stage_k}, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][0][r_local * {stage_k}u + q_idx * 16u]);"
        )
        loop_body = (
            "    uint32_t s_cur = step_first;\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"        q8_unpack_16(pw[p], psc[p], pbi[p], wd4_0 + p * {wd4_stride_u4}u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;\n"
            "      const bool has_next = (walked + 1u < n_steps);\n"
            "      if (has_next) {\n"
            f"{nxt_w}\n"
            "      }\n"
            f"      auto a_sl = a_dev.template slice<{stage_k}, M>(int(s_cur << {step_shift}u), 0);\n"
            "      mm.run(a_sl, tB0, ct);\n"
            "      if (has_next) {\n"
            "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      }\n"
            "      s_cur = s_next;\n"
            "    }"
        )

    return f"""\
  static_assert((uint32_t(M) >= {MIN_ROWS}u) && (uint32_t(M) <= {MAX_ROWS}u),
                "nax_q8_matmul requires 1 <= M <= 16");
  static_assert(uint32_t(M) <= {bm}u,
                "nax_q8_matmul requires M <= BM (single weight read per projection)");
  static_assert((uint32_t(K) >= {MIN_K}u) && ((uint32_t(K) % {BK}u) == 0u),
                "nax_q8_matmul requires K >= 64 and K % 64 == 0");
  static_assert((uint32_t(N) >= {MIN_N}u) && ((uint32_t(N) % {MIN_N}u) == 0u),
                "nax_q8_matmul requires N >= 32 and N % 32 == 0");
  static_assert(({threads}u <= {MAX_THREADS_PER_TG}u) && ({threads}u < {M1_THREAD_CEILING}u),
                "nax_q8_matmul exceeds threadgroup size ceiling");

  constexpr uint32_t NUM_GROUPS = uint32_t(K) / {group_size}u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 4u;
  constexpr uint64_t W_ROW_STEP = uint64_t({rows_per_pass}u) * uint64_t(PACKED_K);
  constexpr uint64_t SB_ROW_STEP = uint64_t({rows_per_pass}u) * uint64_t(NUM_GROUPS);
  constexpr bool kAlignedM = (uint32_t(M) == {bm}u);
  constexpr bool kAlignedN = ((uint32_t(N) % {bn}u) == 0u);

  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  if (n_tile >= uint32_t(N)) {{
    return;
  }}
{k_bounds}

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  struct alignas(16) TgMem {{
    {io_t} w[{n_sgs}][{w_bufs}][{sg_n * stage_k}];
  }};
  static_assert(sizeof(TgMem) == {expected_tg_bytes}u,
                "nax_q8_matmul TgMem size drift");
  static_assert(sizeof(TgMem) <= {MAX_TG_BYTES}u,
                "nax_q8_matmul TgMem exceeds 24 KiB ceiling");
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, {stage_k},
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto a_dev = tensor<device {io_t}, extents<int, K, M>, tensor_inline>(
      const_cast<device {io_t}*>(x), extents<int, K, M>());
{tb_decl}
  auto a_probe = a_dev.template slice<{stage_k}, M>(0, 0);
  auto ct = mm.get_destination_cooperative_tensor<decltype(a_probe), decltype(tB0), float>();

  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      ct[i] = 0.0f;
    }}
  }}

  if (step_begin < step_end) {{
{lane_map}
    const uint32_t gn0 = n_tile + sg * {sg_n}u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
{wd4_decl}
    const uint32_t n_steps = step_end - step_begin;
{spread_init}

    uint4 pw[{w_passes}];
    {io_t} psc[{w_passes}];
    {io_t} pbi[{w_passes}];

{pro_w}
{loop_body}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = uint32_t(coord[1]);
      if ((kAlignedM || gm < uint32_t(M)) && (kAlignedN || gn < uint32_t(N))) {{
        {out_write}
      }}
    }}
  }}
"""


def build_reduce_source(split_k: int) -> str:
    """Build the vectorized fused FP32 split-K partial reduction kernel body."""
    if not _is_strict_int(split_k) or split_k not in (2, 4):
        raise ValueError(f"Reduction requires split_k in (2, 4); got {split_k!r}")
    if split_k == 2:
        sum_expr = (
            "  const float4 acc = q8_load_f4(partials, i64) "
            "+ q8_load_f4(partials, i64 + stride);"
        )
    else:
        sum_expr = (
            "  const float4 p01 = q8_load_f4(partials, i64) "
            "+ q8_load_f4(partials, i64 + stride);\n"
            "  const float4 p23 = q8_load_f4(partials, i64 + stride * 2u) "
            "+ q8_load_f4(partials, i64 + stride * 3u);\n"
            "  const float4 acc = p01 + p23;"
        )
    return f"""\
  static_assert(((uint32_t(M) * uint32_t(N)) % 4u) == 0u,
                "nax_q8_reduce requires M * N divisible by 4");
  static_assert(({REDUCE_THREADS}u <= {MAX_THREADS_PER_TG}u) && ({REDUCE_THREADS}u < {M1_THREAD_CEILING}u),
                "nax_q8_reduce exceeds threadgroup size ceiling");

  const uint32_t idx = thread_position_in_grid.x;
  constexpr uint32_t PLANE_V4 = (uint32_t(M) * uint32_t(N)) / 4u;
  if (idx >= PLANE_V4) {{
    return;
  }}
  const uint64_t i64 = uint64_t(idx);
  const uint64_t stride = uint64_t(PLANE_V4);
{sum_expr}
  q8_store_t4(out, i64, acc);
"""


def render_offline_metal_source(
    spec: OfflineKernelSpec,
    *,
    m: int | None = None,
    k: int | None = None,
    n: int | None = None,
    input_addr_space: str = "device",
) -> str:
    """Wrap an ``OfflineKernelSpec`` into a standalone compilable ``.metal`` unit.

    Note: Metal 4.0 ``mpp::tensor_ops::matmul2d`` requires ``device`` address
    space for direct activation tensors (matching MLX ``fast.metal_kernel`` array
    bindings), so ``x`` stays ``const device`` while ``w``/``scales``/``biases``
    (and ``reduce`` inputs) honor ``input_addr_space``.
    """
    if input_addr_space not in ("device", "constant"):
        raise ValueError(f"Unsupported input_addr_space={input_addr_space!r}")
    eff_m = spec.sample_m if m is None else int(m)
    eff_k = spec.sample_k if k is None else int(k)
    eff_n = spec.sample_n if n is None else int(n)

    params: list[str] = []
    slot = 0
    for pname, ptype in spec.input_params:
        aspace = "device" if (spec.kind == "matmul" and pname == "x") else input_addr_space
        params.append(f"    const {aspace} {ptype}* {pname} [[buffer({slot})]]")
        slot += 1
    for pname, ptype in spec.output_params:
        params.append(f"    device {ptype}* {pname} [[buffer({slot})]]")
        slot += 1

    if spec.kind == "matmul":
        params.extend([
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ])
    elif spec.kind == "reduce":
        params.append("    uint3 thread_position_in_grid [[thread_position_in_grid]]")
    else:
        raise ValueError(f"Unknown spec.kind={spec.kind!r}")

    const_block = (
        f"constant constexpr int M = {eff_m};\n"
        f"constant constexpr int K = {eff_k};\n"
        f"constant constexpr int N = {eff_n};\n"
    )
    if spec.kind == "reduce":
        const_block = (
            f"constant constexpr int M = {eff_m};\n"
            f"constant constexpr int N = {eff_n};\n"
        )

    return (
        f"{spec.header}\n"
        f"{const_block}\n"
        f"[[kernel, max_total_threads_per_threadgroup({spec.threads})]]\n"
        f"void {spec.name}(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + spec.source
        + "}\n"
    )


def kernel_specs_for_offline_compile(
    *,
    dtypes: tuple[mx.Dtype, ...] = SUPPORTED_DTYPES,
    group_sizes: tuple[int, ...] = SUPPORTED_GROUPS,
    bms: tuple[int, ...] = (8, 16),
    tiles: tuple[tuple[int, int], ...] = ((1, 32), (2, 32), (4, 16)),
    split_ks: tuple[int, ...] = SUPPORTED_SPLIT_K,
    stage_k: int = DEFAULT_STAGE_K,
    nontemporal_w: bool = True,
    k_spread: bool = True,
    stage_x: bool = False,
    include_reduce: bool = True,
) -> list[OfflineKernelSpec]:
    """Return exact Metal shader specs for offline ``xcrun metal`` compilation."""
    specs: list[OfflineKernelSpec] = []
    nt_tag = "nt" if nontemporal_w else "ca"
    sx_tag = "_sx" if stage_x else ""
    for dt in dtypes:
        io_t = _metal_type(dt)
        tag = _dtype_tag(dt)
        hdr = build_metal_header(dt, nontemporal_w=nontemporal_w)
        for gs in group_sizes:
            for bm in bms:
                for n_sgs, sg_n in tiles:
                    threads = n_sgs * 32
                    tg_bytes = estimate_tg_bytes(
                        bm, n_sgs, sg_n, stage_k=stage_k, stage_x=stage_x
                    )
                    for sk in split_ks:
                        out_t = io_t if sk == 1 else "float"
                        specs.append(
                            OfflineKernelSpec(
                                name=(
                                    f"mtplx_nax_q8_{tag}_g{gs}_bm{bm}"
                                    f"_s{n_sgs}x{sg_n}_k{stage_k}_sk{sk}_{nt_tag}{sx_tag}"
                                ),
                                kind="matmul",
                                dtype=dt,
                                header=hdr,
                                input_params=(
                                    ("x", io_t),
                                    ("w", "uint32_t"),
                                    ("scales", io_t),
                                    ("biases", io_t),
                                ),
                                output_params=(("out", out_t),),
                                source=build_metal_source(
                                    dt,
                                    gs,
                                    bm,
                                    n_sgs,
                                    sg_n,
                                    split_k=sk,
                                    stage_k=stage_k,
                                    k_spread=k_spread,
                                    stage_x=stage_x,
                                ),
                                threads=threads,
                                tg_bytes=tg_bytes,
                                bm=bm,
                                n_sgs=n_sgs,
                                sg_n=sg_n,
                                group_size=gs,
                                split_k=sk,
                                sample_m=bm,
                                sample_k=4096 if sk > 1 else 2048,
                                sample_n=2048 if sk > 1 else 12352,
                            )
                        )
        if include_reduce:
            red_hdr = build_reduce_header(dt)
            for sk in split_ks:
                if sk == 1:
                    continue
                specs.append(
                    OfflineKernelSpec(
                        name=f"mtplx_nax_q8_reduce_{tag}_sk{sk}",
                        kind="reduce",
                        dtype=dt,
                        header=red_hdr,
                        input_params=(("partials", "float"),),
                        output_params=(("out", io_t),),
                        source=build_reduce_source(sk),
                        threads=REDUCE_THREADS,
                        tg_bytes=0,
                        bm=8,
                        n_sgs=REDUCE_THREADS // 32,
                        sg_n=0,
                        group_size=0,
                        split_k=sk,
                        sample_m=8,
                        sample_k=4096,
                        sample_n=2048,
                    )
                )
    return specs


# ---------------------------------------------------------------------------
# Compiled MLX Metal Kernels & Public Dispatch
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _compiled_matmul_kernel(
    dtype: mx.Dtype,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
    stage_k: int = DEFAULT_STAGE_K,
    nontemporal_w: bool = True,
    k_spread: bool = True,
    stage_x: bool = False,
):
    _, bn, threads, _, _ = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k, stage_k, stage_x=stage_x
    )
    tag = _dtype_tag(dtype)
    nt_tag = "nt" if nontemporal_w else "ca"
    sp_tag = "sx" if stage_x else ("sp" if k_spread else "ls")
    kern = mx.fast.metal_kernel(
        name=(
            f"mtplx_nax_q8_{tag}_g{group_size}_bm{bm}"
            f"_s{n_sgs}x{sg_n}_k{stage_k}_sk{split_k}_{nt_tag}_{sp_tag}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=build_metal_header(dtype, nontemporal_w=nontemporal_w),
        source=build_metal_source(
            dtype,
            group_size,
            bm,
            n_sgs,
            sg_n,
            split_k=split_k,
            stage_k=stage_k,
            k_spread=k_spread,
            stage_x=stage_x,
        ),
        ensure_row_contiguous=True,
    )
    out_dtype = dtype if split_k == 1 else mx.float32
    return kern, bn, threads, out_dtype


@lru_cache(maxsize=16)
def _compiled_reduce_kernel(dtype: mx.Dtype, split_k: int):
    tag = _dtype_tag(dtype)
    return mx.fast.metal_kernel(
        name=f"mtplx_nax_q8_reduce_{tag}_sk{split_k}",
        input_names=["partials"],
        output_names=["out"],
        header=build_reduce_header(dtype),
        source=build_reduce_source(split_k),
        ensure_row_contiguous=True,
    )


def _validate_inputs(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    split_k: int | None,
) -> tuple[tuple[int, ...], int, int, int, int]:
    if not _is_strict_int(group_size) or group_size not in SUPPORTED_GROUPS:
        raise ValueError(
            f"nax_q8_matmul: unsupported group_size={group_size!r}; "
            f"expected one of {SUPPORTED_GROUPS}"
        )
    if split_k is not None and (not _is_strict_int(split_k) or split_k not in SUPPORTED_SPLIT_K):
        raise ValueError(
            f"nax_q8_matmul: unsupported split_k={split_k!r}; "
            f"expected None or one of {SUPPORTED_SPLIT_K}"
        )
    if biases is None:
        raise ValueError("nax_q8_matmul: affine biases tensor is required (got None)")
    if x.ndim < 2 or w.ndim != 2 or scales.ndim != 2 or biases.ndim != 2:
        raise ValueError(
            "nax_q8_matmul: expected x.ndim >= 2 and 2D (w, scales, biases); got "
            f"x={tuple(x.shape)}, w={tuple(w.shape)}, "
            f"scales={tuple(scales.shape)}, biases={tuple(biases.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"nax_q8_matmul: unsupported x.dtype={x.dtype!r}; "
            "expected mx.float16 or mx.bfloat16"
        )
    if scales.dtype != x.dtype or biases.dtype != x.dtype:
        raise ValueError(
            "nax_q8_matmul: scales and biases must match x.dtype "
            f"({x.dtype!r}); got scales={scales.dtype!r}, biases={biases.dtype!r}"
        )
    if w.dtype != mx.uint32:
        raise ValueError(f"nax_q8_matmul: expected w.dtype=mx.uint32, got {w.dtype!r}")

    orig_lead = tuple(int(d) for d in x.shape[:-1])
    m = 1
    for d in orig_lead:
        m *= d
    k = int(x.shape[-1])
    n = int(w.shape[0])
    gs = int(group_size)

    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"nax_q8_matmul: expected 1 <= M <= 16, got M={m} (x={tuple(x.shape)})")
    if k < MIN_K or (k % BK) != 0:
        raise ValueError(f"nax_q8_matmul: expected K >= 64 and K % 64 == 0, got K={k}")
    if n < MIN_N or (n % MIN_N) != 0:
        raise ValueError(f"nax_q8_matmul: expected N >= 32 and N % 32 == 0, got N={n}")

    exp_w = (n, k // 4)
    exp_sb = (n, k // gs)
    if tuple(int(d) for d in w.shape) != exp_w:
        raise ValueError(f"nax_q8_matmul: expected w.shape={exp_w}, got {tuple(w.shape)}")
    if tuple(int(d) for d in scales.shape) != exp_sb:
        raise ValueError(
            f"nax_q8_matmul: expected scales.shape={exp_sb}, got {tuple(scales.shape)}"
        )
    if tuple(int(d) for d in biases.shape) != exp_sb:
        raise ValueError(
            f"nax_q8_matmul: expected biases.shape={exp_sb}, got {tuple(biases.shape)}"
        )
    return orig_lead, m, k, n, gs


def _dispatch_tile(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    n_sgs: int | None = None,
    sg_n: int | None = None,
    split_k: int | None = None,
    nontemporal_w: bool = True,
    stage_k: int | None = None,
    k_spread: bool | None = None,
    stage_x: bool | None = None,
) -> mx.array:
    """Internal dispatch supporting explicit ``(n_sgs, sg_n, stage_k)`` for GPU sweeps."""
    _require_nax_gpu(x.dtype)
    orig_lead, m, k, n, gs = _validate_inputs(
        x, w, scales, biases, group_size=group_size, split_k=split_k
    )
    bm_est = 8 if m <= 8 else 16
    auto_sk_k, auto_sx = _auto_stage_params(
        n, narrow_tiles=_narrow_tile_available(), bm=bm_est
    )
    eff_stage_k = auto_sk_k if stage_k is None else int(stage_k)
    eff_stage_x = (
        auto_sx if (stage_x is None and eff_stage_k == 64) else bool(stage_x)
    )
    # Apply nontemporal loads only on full 64-byte coalesced bursts (stage_k=64);
    # 32-byte rows stay L2-cached to avoid 2x 64-byte sector amplification.
    eff_nt = bool(nontemporal_w) and (eff_stage_k == 64)
    eff_spread = (eff_stage_k == 64 and not eff_stage_x) if k_spread is None else bool(k_spread)

    bm, auto_sgs, auto_sgn, eff_sk = select_tile(
        m, k, n, split_k=split_k, stage_k=eff_stage_k
    )
    eff_sgs = auto_sgs if n_sgs is None else int(n_sgs)
    eff_sgn = auto_sgn if sg_n is None else int(sg_n)
    if split_k is None and (eff_sgs != auto_sgs or eff_sgn != auto_sgn):
        ov_bn = eff_sgs * eff_sgn
        n_tiles = (n + ov_bn - 1) // ov_bn
        k_blocks = k // BK
        eff_sk = 1
        if n <= 2048 and k >= 4096 and n_tiles < DEFAULT_TARGET_MIN_TGS:
            for cand in (2, 4):
                if k_blocks >= cand * 8:
                    eff_sk = cand
                    if n_tiles * eff_sk >= DEFAULT_TARGET_MIN_TGS:
                        break

    x2 = x.reshape(m, k)
    kern, bn, threads, out_dtype = _compiled_matmul_kernel(
        x2.dtype,
        gs,
        bm,
        eff_sgs,
        eff_sgn,
        eff_sk,
        stage_k=eff_stage_k,
        nontemporal_w=eff_nt,
        k_spread=eff_spread,
        stage_x=eff_stage_x,
    )
    gx = ((n + bn - 1) // bn) * threads
    gy = 1  # Always 1 for 1 <= M <= 16 (single weight read per projection).
    out_shape = (eff_sk, m, n) if eff_sk > 1 else (m, n)
    (raw,) = kern(
        inputs=[x2, w, scales, biases],
        template=[("M", m), ("K", k), ("N", n)],
        grid=(gx, gy, eff_sk),
        threadgroup=(threads, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )
    if eff_sk > 1:
        red = _compiled_reduce_kernel(x2.dtype, eff_sk)
        total_v4 = (m * n) // 4
        r_tgs = (total_v4 + REDUCE_THREADS - 1) // REDUCE_THREADS
        (out2,) = red(
            inputs=[raw],
            template=[("M", m), ("N", n)],
            grid=(r_tgs * REDUCE_THREADS, 1, 1),
            threadgroup=(REDUCE_THREADS, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[x2.dtype],
        )
    else:
        out2 = raw

    with _LOCK:
        _STATS["calls"] += 1
        _STATS["rows_total"] += m
        if eff_sk > 1:
            _STATS["split_k_calls"] += 1
        if x2.dtype == mx.float16:
            _STATS["fp16_calls"] += 1
        else:
            _STATS["bf16_calls"] += 1

    return out2.reshape(*orig_lead, n)


def nax_q8_matmul(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    split_k: int | None = None,
    nontemporal_w: bool = True,
) -> mx.array:
    """Compute ``x @ dequant_affine_8b(w, scales, biases).T`` on Metal 4.0 NAX.

    Reads ``x`` directly from device memory (zero threadgroup ``x`` staging) and
    double-buffers only each simdgroup's private weight stage.

    Args:
        x: Activations of shape ``[..., K]`` with total leading rows ``1 <= M <= 16``,
            dtype ``mx.float16`` or ``mx.bfloat16``.
        w: MLX LSB-first packed 8-bit weights ``[N, K // 4]`` (``mx.uint32``).
        scales: Per-group affine scales ``[N, K // group_size]`` matching ``x.dtype``.
        biases: Per-group affine biases ``[N, K // group_size]`` matching ``x.dtype``.
        group_size: Quantization group size (``32`` or ``64``).
        split_k: Optional explicit K-split factor (``1``, ``2``, or ``4``). ``None``
            selects automatically to saturate GPU cores.
        nontemporal_w: Use ``__builtin_nontemporal_load`` for cold weight bursts
            (default ``True``; scales, biases, and ``x`` remain cached).

    Raises:
        RuntimeError: If called on CPU, non-NAX GPU, pre-Apple9 BF16, or with
            ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` (zero silent fallback).
        ValueError: If tensor shapes, dtypes, ``group_size``, or ``split_k`` violate
            the kernel contract.
    """
    return _dispatch_tile(
        x,
        w,
        scales,
        biases,
        group_size=group_size,
        split_k=split_k,
        nontemporal_w=nontemporal_w,
    )
