# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple M5+ Metal 4.0 NAX 8-bit affine dense matmul (M = 1..16).

Exactness class: Class C (bounded rounding, native ``half`` for FP16 and native
``bfloat`` for BF16 staged dequant into FP32-accumulated
``mpp::tensor_ops::matmul2d``; target cosine similarity >= 0.99999 vs
``mx.quantized_matmul``).

Why this exists:
- Quantized dense 8-bit affine projections during speculative verify (``M <= 16``)
  suffer double weight reads at ``M = 8`` under 4-row QMV kernels, while
  activation INT8 inline quantization adds ``absmax`` / ``rint`` / ``sum_x``
  overhead per tile.
- This kernel loads each packed ``uint8`` weight byte **exactly once** across
  all ``M`` rows using quad-lane contiguous 64-byte ``uint4`` bursts, unpacks
  via vectorized ``uint32 -> uchar4 -> T4`` (true ``fma(half4, sc4, bi4)`` for
  FP16; single-round ``bfloat4(fma(float4, sc4, bi4))`` for BF16 to avoid both
  ``half`` 65504 overflow and intermediate BF16 cancellation near zero), stages
  into double-buffered ``x`` + simdgroup-private ``w`` threadgroup SRAM with
  register weight prefetch overlapping NAX tensor execution, and accumulates in
  FP32 cooperative tensors.
- Supports ``bits == 8``, ``mode == "affine"``, ``group_size in (32, 64)``,
  ``dtype in (mx.float16, mx.bfloat16)``, ``M in 1..16`` (``BM = 8`` for
  ``M <= 8``, ``BM = 16`` for ``9 <= M <= 16``), ``K >= 64`` (``K % 64 == 0``),
  ``N >= 32`` (``N % 32 == 0``), and ``split_k in (1, 2, 4)`` with a single
  fused vectorized FP32 partial reduction launch.
- Hard invariants: threadgroup memory strictly ``<= 24 KiB`` (enforced by Metal
  ``static_assert``), threads strictly ``<= 256`` (``< 704`` Apple7/M1 limit),
  and **zero silent CPU/non-NAX fallback** (raises ``RuntimeError`` when Metal
  GPU or Apple10/M5+ NAX is unavailable or fallback is forced).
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
    "SUPPORTED_TILES",
    "TARGET_SHAPES_QWEN4_35B",
    "available",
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


def _require_nax_gpu() -> None:
    """Fail closed with RuntimeError when non-GPU, non-NAX, or fallback is forced."""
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

    This predicate checks hardware-family fallback forcing and the mathematical
    kernel contract without requiring ``mx.default_device() == mx.gpu`` so callers
    and pure-CPU unit tests can inspect eligibility safely. Pair with
    ``available()`` before dispatching live GPU calls.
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

    Clock-pinned batched cold-DRAM sweep (FP16 + BF16, gs=64):
    - ``M <= 7``: stock MLX (485-513 GB/s at M=4) or qproduct (M=6) wins -> False.
    - ``lm_head`` (``N >= 131072``): wins ``M in 8..16`` (1.07x-1.76x vs stock).
    - Compact ``lm_head`` (``65536 <= N < 131072``): wins ``M in 9..12`` (1.11x-1.33x).
    - Wide input proj (``10240 <= N < 65536``, e.g. GDN 12352): wins ``M in 8..12``
      (1.08x-2.04x vs stock; ties at M=16 so stock keeps M=16).
    - QSA fused/q proj (``8192 <= N < 10240``, e.g. 9856 / 8192): wins ``M in 9..12``
      (1.24x-1.90x), plus FP16 ``M == 8`` (1.06x-1.10x) and ``N == 8192, M == 16``.
    - Output proj (``2048 <= N <= 4096, K >= 4096``, e.g. 4096->2048): wins
      ``M in 9..16`` (1.17x-1.74x vs stock).
    """
    if m < 8 or not serves(m, k, n, bits=bits, group_size=group_size, mode=mode, dtype=dtype):
        return False
    if n >= 131072:
        return 8 <= m <= 16
    if n >= 65536:
        return 9 <= m <= 12
    if n >= 10240:
        return 8 <= m <= 12
    if n >= 8192:
        if 9 <= m <= 12:
            return True
        if m == 8 and dtype == mx.float16:
            return True
        if m == 16 and n == 8192:
            return True
        return False
    if 2048 <= n <= 4096 and k >= 4096:
        return 9 <= m <= 16
    return False


def estimate_tg_bytes(bm: int, n_sgs: int, sg_n: int) -> int:
    """Return exact byte size of ``struct alignas(16) TgMem`` for a tile geometry.

    Layout (identical size for ``half`` and ``bfloat``, both 2 bytes/element):
    - ``T x[2][bm * 64]``: ``2 * bm * 64 * 2 = 256 * bm`` bytes (double-buffered)
    - ``T w[n_sgs][sg_n * 64]``: ``n_sgs * sg_n * 64 * 2 = 128 * bn`` bytes
    """
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm}; expected 8 or 16")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported (n_sgs, sg_n)=({n_sgs}, {sg_n})")
    x_bytes = 2 * bm * BK * 2
    w_bytes = n_sgs * sg_n * BK * 2
    return x_bytes + w_bytes


def select_tile(
    m: int,
    k: int,
    n: int,
    *,
    split_k: int | None = None,
    narrow_tiles: bool | None = None,
    target_min_tgs: int = DEFAULT_TARGET_MIN_TGS,
) -> tuple[int, int, int, int]:
    """Select ``(bm, n_sgs, sg_n, split_k)`` for ``M in 1..16``.

    Design rationale:
    - ``bm = 8`` for ``1 <= M <= 8`` and ``bm = 16`` for ``9 <= M <= 16``, so
      ``gy == 1`` always and every weight byte is read **once** across all ``M``
      rows (and partitioned disjointly across K when ``split_k > 1``).
    - Default M5 NAX column width ``sg_n = 32`` fills the native 32-column MMA
      unit (``12352 = 64 * 193``, ``9856 = 64 * 154``, ``8192 = 64 * 128``,
      ``248320 = 64 * 3880`` -> zero partial-tile waste on all Qwen4 targets).
    - ``(2048 -> 4096)`` and small ``N <= 1024`` use ``BN = 32`` (``s1x32`` on
      M5) so ``4096`` launches 128 single-pass TGs with zero split-K reduction.
    - ``(4096 -> 2048)`` (``out_proj`` / ``o_proj``) uses ``BN = 64`` with
      adaptive ``split_k = 4`` (``32 * 4 = 128`` TGs, 16 K-tiles/TG) to saturate
      40-core M5 Max GPUs.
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

    if n < 64 or n <= 1024 or (n == 4096 and k <= 2048):
        # BN = 32: 6.0 KiB (BM=8) / 8.0 KiB (BM=16) TG SRAM.
        n_sgs, sg_n = (2, 16) if (bm == 8 and use_narrow) else (1, 32)
    elif n >= 9856 and not (bm == 8 and use_narrow):
        # BN = 128 (4 SGs x 32 cols, 128 threads, 18/20 KiB TG SRAM): measured
        # 364-440 GB/s cold-DRAM on M5 Max vs ~275 GB/s with BN = 64.
        n_sgs, sg_n = (4, 32)
    else:
        # BN = 64: 10.0 KiB (BM=8) / 12.0 KiB (BM=16) TG SRAM.
        n_sgs, sg_n = (4, 16) if (bm == 8 and use_narrow) else (2, 32)

    bn = n_sgs * sg_n
    if split_k is None:
        n_tiles = (n + bn - 1) // bn
        k_blocks = k // BK
        eff_sk = 1
        if n < 9856 and k >= 2048 and n_tiles < int(target_min_tgs):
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
    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n)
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

_MPP_HEADER_BASE = """\
#include <metal_stdlib>
#include <metal_simdgroup>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_Q8_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_Q8_HAS_METAL4_MPP 0
#error "mtplx nax_q8_matmul requires Metal 4.0 with tensor MPP support (no silent fallback)"
#endif

using namespace metal;

template <typename PtrT>
inline uint4 q8_load_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_u4(const constant PtrT* p) {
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


def build_metal_header(dtype: mx.Dtype) -> str:
    """Build the Metal 4.0 MPP header specialized for ``dtype`` (FP16 or BF16)."""
    io_t = _metal_type(dtype)
    if io_t == "half":
        return _MPP_HEADER_BASE + "\n" + _UNPACK_HALF_HDR
    return _MPP_HEADER_BASE + "\n" + _UNPACK_BFLOAT_HDR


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
) -> tuple[str, int, int, int]:
    io_t = _metal_type(dtype)
    if not _is_strict_int(group_size) or group_size not in SUPPORTED_GROUPS:
        raise ValueError(f"Unsupported group_size={group_size!r}; expected one of {SUPPORTED_GROUPS}")
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm!r}; expected 8 or 16")
    if (n_sgs, sg_n) not in SUPPORTED_TILES:
        raise ValueError(f"Unsupported tile (n_sgs={n_sgs}, sg_n={sg_n})")
    if not _is_strict_int(split_k) or split_k not in SUPPORTED_SPLIT_K:
        raise ValueError(f"Unsupported split_k={split_k!r}; expected one of {SUPPORTED_SPLIT_K}")
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n)
    if threads > MAX_THREADS_PER_TG or threads >= M1_THREAD_CEILING:
        raise ValueError(f"Thread count {threads} exceeds ceiling")
    if tg_bytes > MAX_TG_BYTES:
        raise ValueError(f"TG memory {tg_bytes} exceeds {MAX_TG_BYTES}")
    return io_t, bn, threads, tg_bytes


def build_metal_source(
    dtype: mx.Dtype,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    split_k: int = 1,
) -> str:
    """Build the Metal 4.0 NAX ``matmul2d`` kernel body for 8-bit affine projections.

    Expects compile-time template constants ``M``, ``K``, ``N`` (supplied via
    ``mx.fast.metal_kernel(..., template=[("M", m), ("K", k), ("N", n)])``).
    """
    io_t, bn, threads, expected_tg_bytes = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k
    )
    w_passes = sg_n // 8  # 4 lanes/row x 8 rows = 32 lanes per pass (64 B burst/row)
    x_vec4s = bm * 8      # bm * 64 elems / 8 elems per uint4
    zero_lit = "0.0h" if io_t == "half" else "bfloat(0.0f)"
    group_expr = "(k_pos >> 6u)" if group_size == 64 else "((k_pos >> 5u) + (q_idx >> 1u))"
    tg_sync = (
        "simdgroup_barrier(mem_flags::mem_threadgroup);"
        if n_sgs == 1
        else "threadgroup_barrier(mem_flags::mem_threadgroup);"
    )

    if split_k == 1:
        k_bounds = (
            "  const uint32_t k_start = 0u;\n"
            "  const uint32_t k_end = uint32_t(K);"
        )
        out_write = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"
        )
    else:
        k_bounds = (
            "  const uint32_t sk = threadgroup_position_in_grid.z;\n"
            "  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;\n"
            f"  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;\n"
            "  const uint32_t k_start = min(uint32_t(K), sk * KB_PER_SK * 64u);\n"
            "  const uint32_t k_end = min(uint32_t(K), (sk + 1u) * KB_PER_SK * 64u);"
        )
        out_write = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
        )

    def _emit_load_x(k_var: str, buf_expr: str, indent: str) -> str:
        return (
            f"{indent}{{\n"
            f"{indent}  threadgroup uint4* xdst = "
            f"reinterpret_cast<threadgroup uint4*>(&tg.x[{buf_expr}][0]);\n"
            f"{indent}  #pragma clang loop unroll(full)\n"
            f"{indent}  for (uint32_t v = tid; v < {x_vec4s}u; v += {threads}u) {{\n"
            f"{indent}    const uint32_t xr = v >> 3u;\n"
            f"{indent}    const uint32_t xc = (v & 7u) << 3u;\n"
            f"{indent}    if (kAlignedM || xr < m_valid) {{\n"
            f"{indent}      xdst[v] = q8_load_u4("
            f"x + uint64_t(m_tile + xr) * uint64_t(K) + uint64_t({k_var} + xc));\n"
            f"{indent}    }} else {{\n"
            f"{indent}      xdst[v] = uint4(0u);\n"
            f"{indent}    }}\n"
            f"{indent}  }}\n"
            f"{indent}}}"
        )

    def _emit_prefetch_w(k_var: str, indent: str) -> str:
        g_expr = group_expr.replace("k_pos", k_var)
        return (
            f"{indent}{{\n"
            f"{indent}  const uint64_t wk_off = uint64_t(({k_var} >> 2u) + (q_idx << 2u));\n"
            f"{indent}  const uint64_t g_off = uint64_t({g_expr});\n"
            f"{indent}  #pragma clang loop unroll(full)\n"
            f"{indent}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"{indent}    if (kAlignedN || (gn0 + p * 8u) < uint32_t(N)) {{\n"
            f"{indent}      pw[p] = q8_load_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);\n"
            f"{indent}      const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;\n"
            f"{indent}      psc[p] = scales[sbo];\n"
            f"{indent}      pbi[p] = biases[sbo];\n"
            f"{indent}    }} else {{\n"
            f"{indent}      pw[p] = uint4(0u);\n"
            f"{indent}      psc[p] = {zero_lit};\n"
            f"{indent}      pbi[p] = {zero_lit};\n"
            f"{indent}    }}\n"
            f"{indent}  }}\n"
            f"{indent}}}"
        )

    def _emit_unpack_w(indent: str) -> str:
        return (
            f"{indent}#pragma clang loop unroll(full)\n"
            f"{indent}for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"{indent}  q8_unpack_16(pw[p], psc[p], pbi[p], wd4_base + p * 64u);\n"
            f"{indent}}}"
        )

    pro_x = _emit_load_x("k_start", "0u", "    ")
    pro_w = _emit_prefetch_w("k_start", "    ")
    pro_u = _emit_unpack_w("    ")
    nxt_w = _emit_prefetch_w("k_next", "        ")
    nxt_x = _emit_load_x("k_next", "buf ^ 1u", "        ")
    nxt_u = _emit_unpack_w("        ")

    return f"""\
  static_assert((uint32_t(M) >= {MIN_ROWS}u) && (uint32_t(M) <= {MAX_ROWS}u),
                "nax_q8_matmul requires 1 <= M <= 16");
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
  constexpr bool kAlignedM = ((uint32_t(M) % {bm}u) == 0u);
  constexpr bool kAlignedN = ((uint32_t(N) % {bn}u) == 0u);

  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * {bm}u;
  if (n_tile >= uint32_t(N) || m_tile >= uint32_t(M)) {{
    return;
  }}
{k_bounds}

  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t m_valid = min({bm}u, uint32_t(M) - m_tile);

  struct alignas(16) TgMem {{
    {io_t} x[2][{bm * BK}];
    {io_t} w[{n_sgs}][{sg_n * BK}];
  }};
  static_assert(sizeof(TgMem) == {expected_tg_bytes}u,
                "nax_q8_matmul TgMem size drift");
  static_assert(sizeof(TgMem) <= {MAX_TG_BYTES}u,
                "nax_q8_matmul TgMem exceeds 24 KiB ceiling");
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, {BK},
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup {io_t}, extents<int, {BK}, {bm}>, tensor_inline>(
      &tg.x[0][0], extents<int, {BK}, {bm}>());
  auto tA1 = tensor<threadgroup {io_t}, extents<int, {BK}, {bm}>, tensor_inline>(
      &tg.x[1][0], extents<int, {BK}, {bm}>());
  auto tB = tensor<threadgroup {io_t}, extents<int, {BK}, {sg_n}>, tensor_inline>(
      &tg.w[sg][0], extents<int, {BK}, {sg_n}>());
  auto ct = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();

  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      ct[i] = 0.0f;
    }}
  }}

  if (k_start < k_end) {{
    // 4 lanes per row (contiguous 64-byte uint4 burst) x 8 rows per pass.
    const uint32_t r_local = lane >> 2u;
    const uint32_t q_idx = lane & 3u;
    const uint32_t gn0 = n_tile + sg * {sg_n}u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
    threadgroup uint4* wd4_base = reinterpret_cast<threadgroup uint4*>(
        &tg.w[sg][r_local * {BK}u + q_idx * 16u]);

    uint4 pw[{w_passes}];
    {io_t} psc[{w_passes}];
    {io_t} pbi[{w_passes}];

{pro_x}
{pro_w}
{pro_u}
    {tg_sync}

    uint32_t buf = 0u;
    for (uint32_t k0 = k_start; k0 < k_end; k0 += {BK}u) {{
      const uint32_t k_next = k0 + {BK}u;
      const bool has_next = (k_next < k_end);
      if (has_next) {{
{nxt_w}
{nxt_x}
      }}
      if (buf == 0u) {{
        mm.run(tA0, tB, ct);
      }} else {{
        mm.run(tA1, tB, ct);
      }}
      if (has_next) {{
        simdgroup_barrier(mem_flags::mem_threadgroup);
{nxt_u}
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
      const uint32_t gm = m_tile + uint32_t(coord[1]);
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
    """Wrap an ``OfflineKernelSpec`` into a standalone compilable ``.metal`` unit."""
    if input_addr_space not in ("device", "constant"):
        raise ValueError(f"Unsupported input_addr_space={input_addr_space!r}")
    eff_m = spec.sample_m if m is None else int(m)
    eff_k = spec.sample_k if k is None else int(k)
    eff_n = spec.sample_n if n is None else int(n)

    params: list[str] = []
    slot = 0
    for pname, ptype in spec.input_params:
        params.append(f"    const {input_addr_space} {ptype}* {pname} [[buffer({slot})]]")
        slot += 1
    for pname, ptype in spec.output_params:
        params.append(f"    device {ptype}* {pname} [[buffer({slot})]]")
        slot += 1

    if spec.kind == "matmul":
        params.extend([
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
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
    include_reduce: bool = True,
) -> list[OfflineKernelSpec]:
    """Return exact Metal shader specs for offline ``xcrun metal`` compilation."""
    specs: list[OfflineKernelSpec] = []
    for dt in dtypes:
        io_t = _metal_type(dt)
        tag = _dtype_tag(dt)
        hdr = build_metal_header(dt)
        for gs in group_sizes:
            for bm in bms:
                for n_sgs, sg_n in tiles:
                    threads = n_sgs * 32
                    tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n)
                    for sk in split_ks:
                        out_t = io_t if sk == 1 else "float"
                        specs.append(
                            OfflineKernelSpec(
                                name=(
                                    f"mtplx_nax_q8_{tag}_g{gs}_bm{bm}"
                                    f"_s{n_sgs}x{sg_n}_sk{sk}"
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
                                    dt, gs, bm, n_sgs, sg_n, split_k=sk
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


@lru_cache(maxsize=128)
def _compiled_matmul_kernel(
    dtype: mx.Dtype,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
):
    _, bn, threads, _ = _validate_kernel_params(
        dtype, group_size, bm, n_sgs, sg_n, split_k
    )
    tag = _dtype_tag(dtype)
    kern = mx.fast.metal_kernel(
        name=f"mtplx_nax_q8_{tag}_g{group_size}_bm{bm}_s{n_sgs}x{sg_n}_sk{split_k}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=build_metal_header(dtype),
        source=build_metal_source(dtype, group_size, bm, n_sgs, sg_n, split_k=split_k),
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
) -> mx.array:
    """Internal dispatch supporting explicit ``(n_sgs, sg_n)`` for GPU bench sweeps."""
    _require_nax_gpu()
    orig_lead, m, k, n, gs = _validate_inputs(
        x, w, scales, biases, group_size=group_size, split_k=split_k
    )
    bm, auto_sgs, auto_sgn, eff_sk = select_tile(m, k, n, split_k=split_k)
    eff_sgs = auto_sgs if n_sgs is None else int(n_sgs)
    eff_sgn = auto_sgn if sg_n is None else int(sg_n)
    if split_k is None and (eff_sgs != auto_sgs or eff_sgn != auto_sgn):
        ov_bn = eff_sgs * eff_sgn
        n_tiles = (n + ov_bn - 1) // ov_bn
        k_blocks = k // BK
        eff_sk = 1
        if k >= 2048 and n_tiles < DEFAULT_TARGET_MIN_TGS:
            for cand in (2, 4):
                if k_blocks >= cand * 8:
                    eff_sk = cand
                    if n_tiles * eff_sk >= DEFAULT_TARGET_MIN_TGS:
                        break

    x2 = x.reshape(m, k)
    kern, bn, threads, out_dtype = _compiled_matmul_kernel(
        x2.dtype, gs, bm, eff_sgs, eff_sgn, eff_sk
    )
    gx = ((n + bn - 1) // bn) * threads
    gy = (m + bm - 1) // bm  # Always 1 for 1 <= M <= 16.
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
) -> mx.array:
    """Compute ``x @ dequant_affine_8b(w, scales, biases).T`` on Metal 4.0 NAX.

    Args:
        x: Activations of shape ``[..., K]`` with total leading rows ``1 <= M <= 16``,
            dtype ``mx.float16`` or ``mx.bfloat16``.
        w: MLX LSB-first packed 8-bit weights ``[N, K // 4]`` (``mx.uint32``).
        scales: Per-group affine scales ``[N, K // group_size]`` matching ``x.dtype``.
        biases: Per-group affine biases ``[N, K // group_size]`` matching ``x.dtype``.
        group_size: Quantization group size (``32`` or ``64``).
        split_k: Optional explicit K-split factor (``1``, ``2``, or ``4``). ``None``
            selects automatically to saturate GPU cores.

    Raises:
        RuntimeError: If called on CPU, non-NAX GPU, or with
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
    )
