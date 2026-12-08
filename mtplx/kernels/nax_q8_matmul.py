# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple M5+ Metal 4.0 NAX 8-bit affine dense matmul (M = 1..16).

Exactness class: Class C (bounded rounding, native ``half`` staged dequant into
FP32-accumulated ``mpp::tensor_ops::matmul2d`` for both FP16
(``dv_f16_tg_f16_f32``) and BF16 (``dv_b16_tg_f16_f32``); target cosine
similarity >= 0.99999 vs ``mx.quantized_matmul``).

Architecture (single-SG device-A 128-byte cacheline weight stage):
- Reads activations ``x`` directly from a Metal 4.0 device tensor slice (native
  ``half`` for FP16, native ``bfloat`` for BF16; zero threadgroup ``x`` staging,
  zero cross-simdgroup synchronization).
- Stages dequantized weights in ``half`` (10-bit explicit mantissa) for both
  FP16 and BF16 so normal 8-bit affine codes keep all 8 bits without 7-bit
  ``bfloat`` LSB truncation. On BF16, affine ``q * sc + bi`` is evaluated in
  FP32 FMA (no subnormal scale flush) and clamped to ``[-65504, 65504]`` before
  single-rounding to ``half4`` (zero overflow/NaN on extreme synthetic weights).
- Default single-launch intra-TG K-split tile ``(1, 32)`` with ``k_sgs=8``,
  ``stage_k=32`` (``BN=32``, 256 threads, 16 KiB union TG SRAM overlapping weight
  staging and the 1-shot FP32 epilogue fold, ``w_passes=2`` = 8 prefetch
  ``uint32`` registers per thread) launches ``>= 64`` threadgroups (``512``
  simdgroups, ``12.8`` SGs/core on a 40-core M5 Max) on ``4096 -> 2048``
  ``out_proj/o_proj`` instead of ``32`` TGs / ``64`` SGs (which left 8 of 40
  cores idle and stalled at ``~146 GB/s`` under serial layer dependencies).
  The 8 interleaved K-simdgroups read 8 adjacent 32-byte chunks (256 contiguous
  bytes = 2 full 128-byte cachelines per row) in lockstep.
- Deep-K skinny projections (``K >= 6144`` and ``K > 2 * N``) and under-wide
  grids (``N // 32 < gpu_core_count()``, e.g. small widths or ``> 64``-core
  dual-die GPUs) select ``(1, 16)`` with ``k_sgs=4`` and double-buffered
  ``stage_k=64`` (``w_bufs=2``, ``BN=16``, 128 threads, 16 KiB union TG SRAM,
  zero trailing K-loop barrier). Explicit ``stage_k in (32, 64, 128)`` and
  ``k_sgs in (1, 2, 4, 8)`` remain supported via one parameterized shader.
- Inner K loop uses ``simdgroup_barrier(mem_flags::mem_threadgroup)`` ONLY
  (zero ``threadgroup_barrier`` inside the K loop; ``k_sgs > 1`` performs one
  deterministic FP32 reduction epilogue per threadgroup at exit).
- Overlaps next K-step ``uint4`` weight prefetch (nontemporal via
  ``__builtin_nontemporal_load`` whenever cooperative TG row fetch
  ``stage_k * k_sgs >= 64`` bytes, protecting L1/L2/SLC residency of hot KV
  cache and activations) with ``matmul2d`` execution; scales and biases stay
  cached to avoid sector amplification.
- Applies a per-threadgroup golden-ratio K-start offset across both trunk
  projections and wide vocabulary heads (prevents lockstep DRAM/L2 collision on
  freshly normalized activation slices).
- Supports ``bits == 8``, ``mode == "affine"``, ``group_size in (32, 64)``,
  ``dtype in (mx.float16, mx.bfloat16)``, ``M in 1..16`` (``BM = 8`` for
  ``M <= 8``, ``BM = 16`` for ``9 <= M <= 16``), ``K >= 64`` (``K % 64 == 0``),
  ``N >= 32`` (``N % 32 == 0``), single-pass default (``split_k=1``), and
  optional explicit ``split_k in (2, 4)`` with a fused FP32 partial reduction.
- Hardware guards: Apple10+ (M5+) for NAX, Apple9+ (M3+) for native BF16,
  threadgroup memory strictly ``<= 24 KiB`` (enforced by Metal ``static_assert``),
  threads strictly ``<= 256`` (``< 704`` Apple7/M1 limit), and **zero silent
  CPU/non-NAX fallback** (raises ``RuntimeError`` when Metal GPU or Apple10/M5+
  NAX is unavailable or fallback is forced).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import os
import platform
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
    "SUPPORTED_K_SGS",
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
    "gpu_core_count",
    "kernel_specs_for_offline_compile",
    "nax_q8_matmul",
    "render_offline_metal_source",
    "reset_stats",
    "select_k_sgs",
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
SUPPORTED_K_SGS: tuple[int, ...] = (1, 2, 4, 8)
SUPPORTED_SPLIT_K: tuple[int, ...] = (1, 2, 4)
SUPPORTED_STAGE_K: tuple[int, ...] = (32, 64, 128)

# Supported (n_sgs, sg_n) geometries: BN = n_sgs * sg_n, total threads = n_sgs * k_sgs * 32 <= 256.
SUPPORTED_TILES: tuple[tuple[int, int], ...] = (
    (1, 16),  # BN=16,   32 * k_sgs threads (deep-K skinny / >64-core GPU saturation)
    (1, 32),  # BN=32,   32 * k_sgs threads (primary universal tile, >=64 TGs on N=2048)
    (2, 16),  # BN=32,   64 * k_sgs threads (narrow-tile BN=32 alternative)
    (2, 32),  # BN=64,   64 * k_sgs threads (wide single-SG-K alternative)
    (4, 16),  # BN=64,  128 * k_sgs threads (narrow-tile BN=64 alternative)
    (4, 32),  # BN=128, 128 * k_sgs threads
    (8, 16),  # BN=128, 256 * k_sgs threads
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
    k_sgs: int = 1
    stage_k: int = DEFAULT_STAGE_K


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


@lru_cache(maxsize=1)
def gpu_core_count() -> int:
    """Return physical Apple GPU core count via IOKit (zero Metal device creation)."""
    if platform.system() == "Darwin":
        try:
            cf = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            iokit = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/IOKit.framework/IOKit"
            )
            iokit.IOServiceMatching.restype = ctypes.c_void_p
            iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceGetMatchingServices.restype = ctypes.c_int32
            iokit.IOServiceGetMatchingServices.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            iokit.IOIteratorNext.restype = ctypes.c_uint32
            iokit.IOIteratorNext.argtypes = [ctypes.c_uint32]
            iokit.IOObjectRelease.restype = ctypes.c_int32
            iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
            iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
            iokit.IORegistryEntryCreateCFProperty.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFGetTypeID.restype = ctypes.c_ulong
            cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
            cf.CFNumberGetTypeID.restype = ctypes.c_ulong
            cf.CFNumberGetTypeID.argtypes = []
            cf.CFNumberGetValue.restype = ctypes.c_bool
            cf.CFNumberGetValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
            ]
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            matching = iokit.IOServiceMatching(b"IOAccelerator")
            if matching:
                iterator = ctypes.c_uint32(0)
                if iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(iterator)) == 0:
                    key = cf.CFStringCreateWithCString(None, b"gpu-core-count", 0x08000100)
                    num_type = cf.CFNumberGetTypeID()
                    cores = 0
                    try:
                        while True:
                            svc = iokit.IOIteratorNext(iterator)
                            if not svc:
                                break
                            try:
                                prop = iokit.IORegistryEntryCreateCFProperty(svc, key, None, 0)
                                if prop:
                                    try:
                                        if cf.CFGetTypeID(prop) == num_type:
                                            val = ctypes.c_int32(0)
                                            if (
                                                cf.CFNumberGetValue(prop, 3, ctypes.byref(val))
                                                and val.value > 0
                                            ):
                                                cores = max(cores, int(val.value))
                                    finally:
                                        cf.CFRelease(prop)
                            finally:
                                iokit.IOObjectRelease(svc)
                    finally:
                        cf.CFRelease(key)
                        iokit.IOObjectRelease(iterator)
                    if cores > 0:
                        return cores
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    # Conservative architecture-class fallback when IOKit is unavailable.
    arch = (nax_detect.gpu_architecture() or "").lower()
    if arch.endswith("d"):
        return 80
    if arch.endswith("s"):
        return 40
    if arch.endswith("c") or arch.endswith("p"):
        return 20
    return 10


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

    Calibrated via true-serial cold-DRAM rotated A B A B sweeps (1 dispatch at
    a time behind a live data dependency, matching 40-layer serving graphs,
    FP16 + BF16, ``group_size=64``) using single-launch intra-TG K-split
    ``1x32 k_sgs=8 stage_k=32`` (256B cooperative TG bursts, ``>= 64`` TGs /
    ``>= 512`` SGs) and ``1x16 k_sgs=4 stage_k=64`` double-buffered (for deep-K
    skinny projections ``K >= 6144, K > 2 * N``):
    - ``M <= 5``: scalar QMV / qproduct stays competitive or faster -> False.
    - ``M in 6..16`` (both FP16 and BF16): wins ``K % 256 == 0, N % 64 == 0``
      trunk dense projections (``N >= 2048`` with ``K >= 4096`` or ``N >= 4096``
      with ``K >= 2048``) and vocab heads (``N >= 65536``).
    - Odd-32 widths (``N % 64 == 32``, e.g. ``16544``): ``BN=32`` aligns every
      column cleanly with zero tail branching, winning ``M in 7..16`` on both
      FP16 and BF16 (``M=6`` stays on qproduct for BF16 safety).
    - Non-256-aligned ``K`` (e.g. ``K % 128 == 64``) stays on ``9 <= M <= 16``.
    """
    if m < 6 or not serves(m, k, n, bits=bits, group_size=group_size, mode=mode, dtype=dtype):
        return False
    if n >= 65536:
        return (6 <= m <= 16) if (k % 256) == 0 else (9 <= m <= 16)
    if n >= 2048 and (k >= 4096 or (n >= 4096 and k >= 2048)):
        if (k % 256) != 0:
            return 9 <= m <= 16
        if (n % 64) != 0:
            return 7 <= m <= 16
        return 6 <= m <= 16
    return False


def _w_buf_count(n_sgs: int, sg_n: int, stage_k: int, *, k_sgs: int = 1) -> int:
    """Return number of per-SG threadgroup weight buffers (stays <= 16 KiB)."""
    total_bn = n_sgs * k_sgs * sg_n
    if stage_k == 32:
        return 2 if total_bn <= 128 else 1
    if stage_k == 64:
        return 2 if total_bn <= 64 else 1
    return 1


def _is_deep_k_skinny(k: int, n: int, *, cores: int) -> bool:
    """True when BN=16 double-buffered stage_k=64 outperforms BN=32 k_sgs=8."""
    return (k >= 6144 and k > 2 * n) or ((n // 32) < cores and k >= 256)


def _auto_stage_k(
    k: int,
    *,
    bn: int = 32,
    k_sgs: int = 1,
    sg_n: int | None = None,
) -> int:
    """Return optimal ``stage_k`` for inner dimension ``k`` and tile geometry.

    - ``(1, 16)`` with ``k_sgs > 1`` uses double-buffered ``stage_k=64`` (16 KiB
      for ``k_sgs=4``, 256B cooperative TG row fetch per step).
    - ``sg_n == 32`` (or ``bn == 32``) with ``k_sgs > 1`` uses ``stage_k=32``
      (16 KiB for ``k_sgs=8``, 256B cooperative TG row fetch, ``w_passes=2``).
    - Legacy single-SG-K (``k_sgs == 1``) keeps ``stage_k=128`` when
      ``K % 128 == 0`` and ``bn <= 64``, else ``stage_k=64``.
    """
    if k_sgs > 1:
        if sg_n == 16 and bn == 16 and (k % 64) == 0:
            return 64
        return 32
    if k >= 128 and (k % 128) == 0 and bn <= 64:
        return 128
    return 64


def select_k_sgs(
    k: int,
    n_sgs: int,
    sg_n: int,
    *,
    stage_k: int = DEFAULT_STAGE_K,
    split_k: int = 1,
) -> int:
    """Return optimal intra-TG K-split factor in ``(1, 2, 4, 8)`` within limits.

    Maximizes active simdgroups per GPU core (single launch, zero reduce
    dispatch) while keeping ``n_sgs * k_sgs * 32 <= 256``, TG SRAM <= 16 KiB,
    and at least 1 K-step per simdgroup inside each ``split_k`` slice.
    """
    if not _is_strict_int(k) or k < MIN_K or (k % BK) != 0:
        raise ValueError(f"Expected k >= 64 and k % 64 == 0; got k={k!r}")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported tile (n_sgs={n_sgs}, sg_n={sg_n})")
    if not _is_strict_int(stage_k) or stage_k not in SUPPORTED_STAGE_K:
        raise ValueError(f"Unsupported stage_k={stage_k!r}; expected one of {SUPPORTED_STAGE_K}")
    if not _is_strict_int(split_k) or split_k not in SUPPORTED_SPLIT_K:
        raise ValueError(f"Unsupported split_k={split_k!r}; expected one of {SUPPORTED_SPLIT_K}")

    k_blocks = k // BK
    kb_per_sk = max(1, (k_blocks + split_k - 1) // split_k)
    steps_per_sk = (kb_per_sk * BK) // stage_k
    max_by_threads = (MAX_THREADS_PER_TG // 32) // n_sgs
    max_by_sram = (16 * 1024) // (n_sgs * sg_n * stage_k * 2)
    cap = min(8, max_by_threads, max_by_sram, max(1, steps_per_sk))
    if n_sgs == 1 and sg_n == 16 and stage_k == 64:
        # Keep w_bufs=2 double-buffered (4 * 2 * 16 * 64 * 2 = 16 KiB).
        cap = min(cap, 4)
    for cand in (8, 4, 2, 1):
        if cand <= cap:
            return cand
    return 1


def estimate_tg_bytes(
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    stage_k: int = DEFAULT_STAGE_K,
    k_sgs: int = 1,
) -> int:
    """Return exact byte size of ``TgMem`` for a tile geometry and ``k_sgs``.

    Device-A direct tensor layout eliminates threadgroup ``x`` staging entirely.
    For ``k_sgs == 1``, ``struct alignas(16) TgMem`` holds only
    ``half w[n_sgs][w_bufs][sg_n * stage_k]``. For ``k_sgs > 1``,
    ``union alignas(16) TgMem`` overlaps ``w`` with the 1-shot FP32 epilogue
    reduction scratch ``float red[n_sgs][k_sgs][bm * sg_n]`` (zero extra SRAM).
    """
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm}; expected 8 or 16")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported (n_sgs, sg_n)=({n_sgs}, {sg_n})")
    if not _is_strict_int(stage_k) or stage_k not in SUPPORTED_STAGE_K:
        raise ValueError(f"Unsupported stage_k={stage_k!r}; expected one of {SUPPORTED_STAGE_K}")
    if not _is_strict_int(k_sgs) or k_sgs not in SUPPORTED_K_SGS:
        raise ValueError(f"Unsupported k_sgs={k_sgs!r}; expected one of {SUPPORTED_K_SGS}")
    tot_sgs = n_sgs * k_sgs
    w_bufs = _w_buf_count(n_sgs, sg_n, stage_k, k_sgs=k_sgs)
    w_bytes = tot_sgs * w_bufs * sg_n * stage_k * 2
    if k_sgs == 1:
        return w_bytes
    red_bytes = tot_sgs * bm * sg_n * 4
    return max(w_bytes, red_bytes)


def select_tile(
    m: int,
    k: int,
    n: int,
    *,
    split_k: int | None = None,
    narrow_tiles: bool | None = None,
    target_min_tgs: int = DEFAULT_TARGET_MIN_TGS,
    stage_k: int = DEFAULT_STAGE_K,
    gpu_cores: int | None = None,
) -> tuple[int, int, int, int]:
    """Select ``(bm, n_sgs, sg_n, split_k)`` for ``M in 1..16``.

    Design rationale (true-serial M5 Max calibration, scales across GPU core counts):
    - ``bm = 8`` for ``1 <= M <= 8`` and ``bm = 16`` for ``9 <= M <= 16``, so
      ``gy == 1`` always and every weight byte is read **once** across all ``M``
      rows (and partitioned disjointly across K when ``split_k > 1``).
    - Default tile ``(1, 32)`` (``BN = 32``) launches ``>= 64`` threadgroups on
      ``N = 2048`` (saturating all 40 cores on M5 Max, 32 on M5 Max bin, 16-20
      on M5 Pro, 10 on M5) and divides every supported width (``N % 32 == 0``,
      including ``16544``) cleanly so ``kAlignedN == true`` everywhere. Paired
      with ``k_sgs = 8, stage_k = 32`` (256 threads, 16 KiB union TG SRAM), it
      reaches ``512`` active SGs on ``4096 -> 2048`` in a single Metal launch.
    - Deep-K skinny projections (``K >= 6144`` and ``K > 2 * N``, e.g.
      ``6144 -> 2560``) and widths with ``N // 32 < gpu_cores`` (e.g. small
      ``N`` or ``> 64``-core dual-die GPUs) select ``(1, 16)`` (``BN = 16``,
      doubling TG count; paired with double-buffered ``k_sgs = 4, stage_k = 64``).
    - Guarantees ``threads <= 256 < 704`` and ``estimate_tg_bytes <= 24 KiB``.
    """
    _ = target_min_tgs  # Kept for signature stability; single-launch intra-TG K-split wins.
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
    cores = gpu_core_count() if gpu_cores is None else max(1, int(gpu_cores))

    if _is_deep_k_skinny(k, n, cores=cores):
        n_sgs, sg_n = (1, 16)
    elif bm == 8 and use_narrow:
        n_sgs, sg_n = (2, 16)
    else:
        n_sgs, sg_n = (1, 32)

    if split_k is None:
        eff_sk = 1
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

_UNPACK_BFLOAT_TO_HALF_HDR = """\
// Unpack 16 packed uint8 affine weights (one 128-bit uint4) -> two 128-bit half TG stores.
// Evaluates affine q * sc + bi in FP32 FMA (no subnormal scale flush, zero 0*Inf NaN)
// and clamps to finite half range [-65504, 65504] before rounding to half4 (10-bit
// mantissa: preserves all 8 bits of normal affine Q8 codes without bfloat4 LSB loss).
inline void q8_unpack_16(uint4 p, bfloat sc, bfloat bi, threadgroup uint4* dst) {
  const float4 sc4 = float4(float(sc));
  const float4 bi4 = float4(float(bi));
  const half4 v0 = half4(clamp(fma(float4(as_type<uchar4>(p.x)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v1 = half4(clamp(fma(float4(as_type<uchar4>(p.y)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v2 = half4(clamp(fma(float4(as_type<uchar4>(p.z)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v3 = half4(clamp(fma(float4(as_type<uchar4>(p.w)), sc4, bi4), -65504.0f, 65504.0f));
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
    return base + "\n" + _UNPACK_BFLOAT_TO_HALF_HDR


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
    k_sgs: int = 1,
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
    if not _is_strict_int(k_sgs) or k_sgs not in SUPPORTED_K_SGS:
        raise ValueError(f"Unsupported k_sgs={k_sgs!r}; expected one of {SUPPORTED_K_SGS}")
    bn = n_sgs * sg_n
    threads = n_sgs * k_sgs * 32
    w_bufs = _w_buf_count(n_sgs, sg_n, stage_k, k_sgs=k_sgs)
    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n, stage_k=stage_k, k_sgs=k_sgs)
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
    k_sgs: int = 1,
) -> str:
    """Build the Metal 4.0 NAX ``matmul2d`` kernel body for 8-bit affine projections.

    Expects compile-time template constants ``M``, ``K``, ``N`` (supplied via
    ``mx.fast.metal_kernel(..., template=[("M", m), ("K", k), ("N", n)])``).
    Each simdgroup streams activations ``x`` directly from a device tensor slice
    (native ``half`` or ``bfloat``), stages dequantized weights in ``half``
    (preserving all 8 bits of normal Q8 affine codes via ``dv_b16_tg_f16_f32``
    on BF16), and uses ``simdgroup_barrier`` solely inside the K loop. When
    ``k_sgs > 1``, ``k_sgs`` simdgroups per column tile read interleaved adjacent
    K steps cooperatively (256B = 2 full cachelines per row for ``k_sgs=8,
    stage_k=32`` or ``k_sgs=4, stage_k=64``) and fold FP32 accumulators once in
    the epilogue through an overlapped ``union TgMem`` (zero extra SRAM).
    """
    io_t, bn, threads, w_bufs, expected_tg_bytes = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k, stage_k, k_sgs=k_sgs
    )
    tot_sgs = n_sgs * k_sgs
    zero_lit = "0.0h" if io_t == "half" else "bfloat(0.0f)"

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
            reload_sb_cond = "(((s_next) >> 1u) != ((s_cur) >> 1u))" if k_sgs == 1 else "true"
        else:
            g_expr = "(s_var)"
            reload_sb_cond = "true"
    elif stage_k == 64:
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
    else:
        # stage_k == 128: 8 lanes/row (16 packed u8 per lane = full 128 B cacheline/row) x 4 rows per pass.
        rows_per_pass = 4
        w_passes = sg_n // rows_per_pass
        lane_map = (
            "    const uint32_t r_local = lane >> 3u;\n"
            "    const uint32_t q_idx = lane & 7u;"
        )
        step_shift = 7
        wk_step_u32 = 32  # 128 bytes = 32 uint32 words per K-step
        if group_size == 64:
            g_expr = "(((s_var) << 1u) + (q_idx >> 2u))"
            reload_sb_cond = "true"
        else:
            g_expr = "(((s_var) << 2u) + (q_idx >> 1u))"
            reload_sb_cond = "true"

    k_align_req = 128 if stage_k == 128 else BK

    if split_k == 1:
        k_bounds = (
            "  const uint32_t sk_begin = 0u;\n"
            f"  const uint32_t sk_end = uint32_t(K) >> {step_shift}u;"
        )
    elif stage_k == 128:
        k_bounds = (
            "  const uint32_t sk = threadgroup_position_in_grid.z;\n"
            "  constexpr uint32_t TOT_STEPS = uint32_t(K) >> 7u;\n"
            f"  constexpr uint32_t STEPS_PER_SK = (TOT_STEPS + {split_k}u - 1u) / {split_k}u;\n"
            "  const uint32_t sk_begin = min(TOT_STEPS, sk * STEPS_PER_SK);\n"
            "  const uint32_t sk_end = min(TOT_STEPS, (sk + 1u) * STEPS_PER_SK);"
        )
    else:
        steps_per_blk = BK // stage_k
        k_bounds = (
            "  const uint32_t sk = threadgroup_position_in_grid.z;\n"
            "  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;\n"
            f"  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;\n"
            f"  const uint32_t sk_begin = min(uint32_t(K) >> {step_shift}u, sk * KB_PER_SK * {steps_per_blk}u);\n"
            f"  const uint32_t sk_end = min(uint32_t(K) >> {step_shift}u, (sk + 1u) * KB_PER_SK * {steps_per_blk}u);"
        )

    if n_sgs == 1:
        sg_col_decl = "  constexpr uint32_t sg_col = 0u;"
    elif k_sgs == 1:
        sg_col_decl = "  const uint32_t sg_col = sg;"
    else:
        sg_col_decl = f"  const uint32_t sg_col = sg % {n_sgs}u;"

    if k_sgs == 1:
        sg_k_decl = ""
        part_init = "  const uint32_t n_steps = sk_end - sk_begin;"
        if k_spread:
            if stage_k == 32 and group_size == 64:
                spread_init = (
                    "    const uint32_t tile_id = threadgroup_position_in_grid.x;\n"
                    "    const uint32_t n_pairs = n_steps >> 1u;\n"
                    "    const uint32_t pair_off = uint32_t("
                    "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_pairs)) >> 16u);\n"
                    "    const uint32_t step_first = sk_begin + (pair_off << 1u);"
                )
            else:
                spread_init = (
                    "    const uint32_t tile_id = threadgroup_position_in_grid.x;\n"
                    "    const uint32_t step_first = sk_begin + uint32_t("
                    "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_steps)) >> 16u);"
                )
        else:
            spread_init = "    const uint32_t step_first = sk_begin;"
        idx_init = "    uint32_t s_cur = step_first;"
        step_next = "      const uint32_t s_next = (s_cur + 1u < sk_end) ? (s_cur + 1u) : sk_begin;"
        idx_update = "      s_cur = s_next;"
    else:
        sg_k_decl = (
            "  const uint32_t sg_k = sg;\n"
            if n_sgs == 1
            else f"  const uint32_t sg_k = sg / {n_sgs}u;\n"
        )
        part_init = (
            "  const uint32_t sk_len = sk_end - sk_begin;\n"
            f"  const uint32_t n_steps = (sk_len > sg_k) ? ((sk_len - 1u - sg_k) / {k_sgs}u + 1u) : 0u;"
        )
        if k_spread:
            spread_init = (
                "    const uint32_t tile_id = threadgroup_position_in_grid.x;\n"
                "    const uint32_t idx_first = uint32_t("
                "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_steps)) >> 16u);\n"
                f"    const uint32_t step_first = sk_begin + sg_k + idx_first * {k_sgs}u;"
            )
        else:
            spread_init = (
                "    const uint32_t idx_first = 0u;\n"
                "    const uint32_t step_first = sk_begin + sg_k;"
            )
        idx_init = (
            "    uint32_t idx_cur = idx_first;\n"
            "    uint32_t s_cur = step_first;"
        )
        step_next = (
            "      const uint32_t idx_next = (idx_cur + 1u < n_steps) ? (idx_cur + 1u) : 0u;\n"
            f"      const uint32_t s_next = sk_begin + sg_k + idx_next * {k_sgs}u;"
        )
        idx_update = (
            "      idx_cur = idx_next;\n"
            "      s_cur = s_next;"
        )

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
            f"  auto tB0 = tensor<threadgroup half, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, {stage_k}, {sg_n}>());\n"
            f"  auto tB1 = tensor<threadgroup half, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][1][0], extents<int, {stage_k}, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][0][r_local * {stage_k}u + q_idx * 16u]);\n"
            "    threadgroup uint4* wd4_1 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][1][r_local * {stage_k}u + q_idx * 16u]);"
        )
        loop_body = (
            f"{idx_init}\n"
            "    uint32_t buf = 0u;\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      threadgroup uint4* wd4 = (buf == 0u) ? wd4_0 : wd4_1;\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"        q8_unpack_16(pw[p], psc[p], pbi[p], wd4 + p * {wd4_stride_u4}u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"{step_next}\n"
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
            f"{idx_update}\n"
            "    }"
        )
    else:
        tb_decl = (
            f"  auto tB0 = tensor<threadgroup half, extents<int, {stage_k}, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, {stage_k}, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            f"        &tg.w[sg][0][r_local * {stage_k}u + q_idx * 16u]);"
        )
        loop_body = (
            f"{idx_init}\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"        q8_unpack_16(pw[p], psc[p], pbi[p], wd4_0 + p * {wd4_stride_u4}u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"{step_next}\n"
            "      const bool has_next = (walked + 1u < n_steps);\n"
            "      if (has_next) {\n"
            f"{nxt_w}\n"
            "      }\n"
            f"      auto a_sl = a_dev.template slice<{stage_k}, M>(int(s_cur << {step_shift}u), 0);\n"
            "      mm.run(a_sl, tB0, ct);\n"
            "      if (has_next) {\n"
            "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      }\n"
            f"{idx_update}\n"
            "    }"
        )

    if k_sgs == 1:
        tg_decl = (
            "  struct alignas(16) TgMem {\n"
            f"    half w[{tot_sgs}][{w_bufs}][{sg_n * stage_k}];\n"
            "  };"
        )
        out_write = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"
            if split_k == 1
            else (
                "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
                "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
            )
        )
        epilogue = (
            "  #pragma clang loop unroll(full)\n"
            "  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {\n"
            "    if (ct.is_valid_element(i)) {\n"
            "      const auto coord = ct.get_multidimensional_index(i);\n"
            f"      const uint32_t gn = n_tile + sg_col * {sg_n}u + uint32_t(coord[0]);\n"
            "      const uint32_t gm = uint32_t(coord[1]);\n"
            "      if ((kAlignedM || gm < uint32_t(M)) && (kAlignedN || gn < uint32_t(N))) {\n"
            f"        {out_write}\n"
            "      }\n"
            "    }\n"
            "  }"
        )
    else:
        tg_decl = (
            "  union alignas(16) TgMem {\n"
            f"    half w[{tot_sgs}][{w_bufs}][{sg_n * stage_k}];\n"
            f"    float red[{n_sgs}][{k_sgs}][{bm * sg_n}];\n"
            "  };"
        )
        out_write = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(acc);"
            if split_k == 1
            else (
                "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
                "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = acc;"
            )
        )
        epilogue = (
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  #pragma clang loop unroll(full)\n"
            "  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {\n"
            "    if (ct.is_valid_element(i)) {\n"
            "      const auto coord = ct.get_multidimensional_index(i);\n"
            "      const uint32_t c_loc = uint32_t(coord[0]);\n"
            "      const uint32_t r_loc = uint32_t(coord[1]);\n"
            "      if (kAlignedM || r_loc < uint32_t(M)) {\n"
            f"        tg.red[sg_col][sg_k][r_loc * {sg_n}u + c_loc] = ct[i];\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"  constexpr uint32_t TILE_ELEMS = uint32_t(M) * {sg_n}u;\n"
            f"  constexpr uint32_t COL_THREADS = {k_sgs * 32}u;\n"
            "  const uint32_t col_tid = sg_k * 32u + lane;\n"
            "  for (uint32_t idx = col_tid; idx < TILE_ELEMS; idx += COL_THREADS) {\n"
            f"    const uint32_t gm = idx / {sg_n}u;\n"
            f"    const uint32_t c_loc = idx - gm * {sg_n}u;\n"
            f"    const uint32_t gn = n_tile + sg_col * {sg_n}u + c_loc;\n"
            "    if (kAlignedN || gn < uint32_t(N)) {\n"
            "      float acc = 0.0f;\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t ks = 0u; ks < {k_sgs}u; ++ks) {{\n"
            "        acc += tg.red[sg_col][ks][idx];\n"
            "      }\n"
            f"      {out_write}\n"
            "    }\n"
            "  }"
        )

    return f"""\
  static_assert((uint32_t(M) >= {MIN_ROWS}u) && (uint32_t(M) <= {MAX_ROWS}u),
                "nax_q8_matmul requires 1 <= M <= 16");
  static_assert(uint32_t(M) <= {bm}u,
                "nax_q8_matmul requires M <= BM (single weight read per projection)");
  static_assert((uint32_t(K) >= {k_align_req}u) && ((uint32_t(K) % {k_align_req}u) == 0u),
                "nax_q8_matmul requires K aligned to stage granularity");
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
{sg_col_decl}
{sg_k_decl}
{tg_decl}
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

{part_init}
  if (n_steps > 0u) {{
{lane_map}
    const uint32_t gn0 = n_tile + sg_col * {sg_n}u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
{wd4_decl}
{spread_init}

    uint4 pw[{w_passes}];
    {io_t} psc[{w_passes}];
    {io_t} pbi[{w_passes}];

{pro_w}
{loop_body}
  }}

{epilogue}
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
    k_sgs: int = 1,
    nontemporal_w: bool = True,
    k_spread: bool = True,
    include_reduce: bool = True,
) -> list[OfflineKernelSpec]:
    """Return exact Metal shader specs for offline ``xcrun metal`` compilation."""
    specs: list[OfflineKernelSpec] = []
    nt_tag = "nt" if nontemporal_w else "ca"
    ks_tag = f"_ks{k_sgs}" if k_sgs > 1 else ""
    for dt in dtypes:
        io_t = _metal_type(dt)
        tag = _dtype_tag(dt)
        hdr = build_metal_header(dt, nontemporal_w=nontemporal_w)
        for gs in group_sizes:
            for bm in bms:
                for n_sgs, sg_n in tiles:
                    threads = n_sgs * k_sgs * 32
                    tg_bytes = estimate_tg_bytes(
                        bm, n_sgs, sg_n, stage_k=stage_k, k_sgs=k_sgs
                    )
                    for sk in split_ks:
                        out_t = io_t if sk == 1 else "float"
                        specs.append(
                            OfflineKernelSpec(
                                name=(
                                    f"mtplx_nax_q8_{tag}_g{gs}_bm{bm}"
                                    f"_s{n_sgs}x{sg_n}{ks_tag}_k{stage_k}_sk{sk}_{nt_tag}"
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
                                    k_sgs=k_sgs,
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
                                k_sgs=k_sgs,
                                stage_k=stage_k,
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
    k_sgs: int = 1,
):
    _, bn, threads, _, _ = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k, stage_k, k_sgs=k_sgs
    )
    tag = _dtype_tag(dtype)
    nt_tag = "nt" if nontemporal_w else "ca"
    sp_tag = "sp" if k_spread else "ls"
    ks_tag = f"_ks{k_sgs}" if k_sgs > 1 else ""
    kern = mx.fast.metal_kernel(
        name=(
            f"mtplx_nax_q8_{tag}_g{group_size}_bm{bm}"
            f"_s{n_sgs}x{sg_n}{ks_tag}_k{stage_k}_sk{split_k}_{nt_tag}_{sp_tag}"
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
            k_sgs=k_sgs,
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
    k_sgs: int | None = None,
) -> mx.array:
    """Internal dispatch supporting explicit ``(n_sgs, sg_n, stage_k, k_sgs)`` overrides."""
    _require_nax_gpu(x.dtype)
    orig_lead, m, k, n, gs = _validate_inputs(
        x, w, scales, biases, group_size=group_size, split_k=split_k
    )
    explicit_tile = (n_sgs is not None) or (sg_n is not None) or (stage_k is not None)
    bm, auto_sgs, auto_sgn, eff_sk = select_tile(m, k, n, split_k=split_k)
    eff_sgs = auto_sgs if n_sgs is None else int(n_sgs)
    eff_sgn = auto_sgn if sg_n is None else int(sg_n)
    eff_bn = eff_sgs * eff_sgn
    if explicit_tile:
        eff_k_sgs = 1 if k_sgs is None else int(k_sgs)
        eff_stage_k = (
            _auto_stage_k(k, bn=eff_bn, k_sgs=eff_k_sgs, sg_n=eff_sgn)
            if stage_k is None
            else int(stage_k)
        )
    else:
        eff_stage_k = 64 if (eff_sgs == 1 and eff_sgn == 16) else 32
        eff_k_sgs = (
            select_k_sgs(k, eff_sgs, eff_sgn, stage_k=eff_stage_k, split_k=eff_sk)
            if k_sgs is None
            else int(k_sgs)
        )
    if eff_stage_k == 128 and (k % 128) != 0:
        raise ValueError(f"nax_q8_matmul: stage_k=128 requires K % 128 == 0, got K={k}")
    # Apply nontemporal loads when cooperative TG row fetch is >= 64 bytes
    # (256B = 2 cachelines for k_sgs=8/stage_k=32 and k_sgs=4/stage_k=64);
    # single-SG 32-byte rows stay L2-cached to avoid sector amplification.
    coop_row_bytes = eff_stage_k * eff_k_sgs
    eff_nt = bool(nontemporal_w) and (coop_row_bytes >= 64)
    # Per-TG golden-ratio K-spread avoids lockstep collision on freshly written x
    # across both trunk projections and wide vocabulary heads.
    eff_spread = (coop_row_bytes >= 64) if k_spread is None else bool(k_spread)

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
        k_sgs=eff_k_sgs,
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
