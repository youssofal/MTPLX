# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Inline-quant W8A8 NAX verify kernel for 8b/g64 dense projections (M = 4..16).

Exactness class: Class C (bounded rounding, opt-in for S-Mode verify at width
``M = 4..16``, default OFF behind ``MTPLX_SMODE_DENSE_W8A8_INLINE=1``).

Why this exists:
- Keeps existing ``8b/g64`` affine target weights intact (``in_proj_qkv``,
  ``in_proj_z``, ``out_proj``, ``q_proj``, ``o_proj``,
  ``shared_expert.{gate,up,down}_proj``, ``lm_head``) with zero 4-bit shadow
  pack quality drop and zero extra weight RAM.
- Eliminates the separate activation-quantization kernel launch by performing
  inline per-row-per-group (``group_size=64``) symmetric INT8 quantization
  directly inside each K=64 tile in threadgroup memory:
    ``absmax -> sa = absmax / 127.0 -> qx = clamp(rint(x * 127.0 / absmax), -127, 127)``
  while accumulating the exact unquantized FP32 group sum ``sum_x`` in the same
  register pass (zero extra read of ``x``).
- Recenters packed unsigned ``uint8`` weights ``q in [0, 255]`` to signed
  ``int8_t`` ``qs = q - 128 in [-128, 127]`` via single-instruction
  ``uint4 ^ 0x80808080u`` and feeds ``int8_t x int8_t -> int32_t`` Metal 4 MPP
  NAX ``matmul2d`` (``MTPLX_HAS_METAL4_MPP``).
- Applies the exact affine weight offset and bias via precomputed
  ``beff = fma(128.0f, sw, bw)``:
    ``y_g = fma(sa * sw, float(dot_i32(qx, qs)), beff * sum_x)``
  Because ``max |dot_i32| = 64 * 127 * 128 = 1,040,384 < 2^23``, ``float(dot_i32)``
  is bit-exact in IEEE-754 FP32 and ``sum_x * bw`` preserves arbitrary affine
  bias shifts without activation-quantization error.
- Double-buffers staged ``(qx, sa, sum_x)`` with one threadgroup barrier per
  K=64 tile (plus an intra-simdgroup barrier before reusing simdgroup-private
  ``w``/``sw``/``beff`` on the next tile).
- Uses ``BN=64`` with adaptive ``split_k in (1, 2, 4)`` when
  ``ceil(N / BN) * ceil(M / BM) < 80`` and ``K >= 2048`` so 40-core M5 Max GPUs
  saturate cleanly on ``(N=2048, K=4096)`` and ``(N=4096, K=2048)`` while wide
  projections (``N >= 8192``) run single-launch (``split_k=1``).
- Overloads buffer loads for both ``const device`` and ``const constant``
  address spaces so MLX small-buffer constant binding always compiles cleanly.
- Enforces ``threads <= 256 << 704`` (Apple7/M1 limit) and ``<= 18 KiB``
  threadgroup memory across all tiles, with zero lambda expressions for clean
  Metal 3.1 compilation.
- Automatically routes M1-M4 Macs and ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` to
  standard ``mx.quantized_matmul``.
"""

from __future__ import annotations

from functools import lru_cache
import logging
import os
import re
import threading
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels.v3_affine_panel import _v3_preamble

logger = logging.getLogger(__name__)

EXACTNESS_CLASS = "C"
CUT = "nax_dense_w8a8_inline"

ENV_ENABLED = "MTPLX_SMODE_DENSE_W8A8_INLINE"
ENV_MIN_ROWS = "MTPLX_SMODE_DENSE_W8A8_MIN_ROWS"
ENV_MAX_ROWS = "MTPLX_SMODE_DENSE_W8A8_MAX_ROWS"
ENV_MIN_N = "MTPLX_SMODE_DENSE_W8A8_MIN_N"
ENV_NARROW_TILES = "MTPLX_NAX_NARROW_TILES"

BITS = 8
GROUP_SIZE = 64
MIN_ROWS = 4
MAX_ROWS = 16
DEFAULT_MIN_N = 512
DEFAULT_TARGET_MIN_TGS = 80
SUPPORTED_SPLIT_K: tuple[int, ...] = (1, 2, 4)
MAX_THREADS_PER_TG = 256
M1_THREAD_CEILING = 704
MAX_TG_BYTES = 18 * 1024
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

TARGET_PROJECTIONS: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "q_proj",
    "o_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
    "lm_head",
)

# Representative Qwen 4 35B-A3B (K, N) 8b/g64 dense/shared verify projection shapes.
TARGET_SHAPES_QWEN4_35B: dict[str, tuple[int, int]] = {
    "in_proj_qkv": (2048, 8192),
    "in_proj_z": (2048, 4096),
    "out_proj": (4096, 2048),
    "q_proj": (2048, 8192),
    "o_proj": (4096, 2048),
    "shared_expert.gate_proj": (2048, 512),
    "shared_expert.up_proj": (2048, 512),
    "shared_expert.down_proj": (512, 2048),
    "lm_head": (2048, 248320),
}

_TRUTHY = frozenset({"1", "true", "on", "yes"})
_FALSY = frozenset({"0", "false", "off", "no", "disabled"})
_ARCH_GEN_RE = re.compile(r"(\d{2})([pgsd])$")

_LOCK = threading.Lock()
_WARNED_NON_NAX = False
_STATS: dict[str, int] = {
    "engaged": 0,
    "rows_total": 0,
    "fallback_total": 0,
    "fallback_disabled": 0,
    "fallback_non_nax": 0,
    "fallback_forced_gpu_family": 0,
    "fallback_shape_or_dtype": 0,
}


def _record_fallback(reason: str, *, forced_family: bool = False) -> None:
    with _LOCK:
        _STATS["fallback_total"] += 1
        _STATS[reason] += 1
        if forced_family:
            _STATS["fallback_forced_gpu_family"] += 1


def _warn_non_nax_once(forced_family: bool) -> None:
    global _WARNED_NON_NAX
    with _LOCK:
        if _WARNED_NON_NAX:
            return
        _WARNED_NON_NAX = True
    detail = (
        "MTPLX_FORCE_GPU_FAMILY_FALLBACK=1"
        if forced_family
        else "non-NAX GPU or CPU default device"
    )
    logger.warning(
        "[mtplx] %s=1 requested but routing to mx.quantized_matmul (%s)",
        ENV_ENABLED,
        detail,
    )


def telemetry_counters() -> dict[str, int]:
    """Return a snapshot of engaged and fallback telemetry counters."""
    with _LOCK:
        return dict(_STATS)


def stats() -> dict[str, int]:
    """Alias matching sibling NAX kernel modules."""
    return telemetry_counters()


def decline_counters() -> dict[str, int]:
    """Return non-zero fallback decline counters for health and request logs."""
    with _LOCK:
        return {
            k: v
            for k, v in _STATS.items()
            if k.startswith("fallback_") and k != "fallback_total" and v > 0
        }


def reset_telemetry_counters() -> None:
    """Reset module counters (intended for unit tests and stage harnesses)."""
    global _WARNED_NON_NAX
    with _LOCK:
        for key in _STATS:
            _STATS[key] = 0
        _WARNED_NON_NAX = False


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def resolved_min_rows() -> int:
    """Effective minimum verify width M (default 4)."""
    return _env_int(ENV_MIN_ROWS, MIN_ROWS, lo=2, hi=32)


def resolved_max_rows() -> int:
    """Effective maximum verify width M (default 16)."""
    return _env_int(ENV_MAX_ROWS, MAX_ROWS, lo=2, hi=32)


def resolved_min_n() -> int:
    """Effective minimum output projection width N (default 512)."""
    return _env_int(ENV_MIN_N, DEFAULT_MIN_N, lo=64, hi=1_048_576)


def smode_dense_w8a8_inline_flag_enabled() -> bool:
    """True only when explicitly opted in via ``MTPLX_SMODE_DENSE_W8A8_INLINE=1``."""
    raw = os.environ.get(ENV_ENABLED, "").strip().lower()
    return raw in _TRUTHY


def _hardware_nax_ready() -> tuple[bool, bool]:
    """Return ``(ready, forced_gpu_family_fallback)``."""
    forced = nax_detect.gpu_family_fallback_forced()
    if forced:
        return False, True
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False, False
    return bool(nax_detect.nax_available()), False


def nax_dense_w8a8_inline_enabled() -> bool:
    """True when opt-in flag is ON and an Apple M5+ NAX GPU is active."""
    if not smode_dense_w8a8_inline_flag_enabled():
        return False
    ready, _ = _hardware_nax_ready()
    return ready


def _narrow_tile_available(architecture: str | None = None) -> bool:
    """True on Apple11/M6+ NAX GPUs supporting narrow 8x16 half-height tiles."""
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


def estimate_tg_bytes(bm: int, n_sgs: int, sg_n: int) -> int:
    """Exact byte size of the 16-byte-aligned ``TgMem`` threadgroup struct."""
    x_bytes = 2 * bm * GROUP_SIZE            # int8_t x[2][bm * 64]
    w_bytes = n_sgs * sg_n * GROUP_SIZE      # int8_t w[n_sgs][sg_n * 64]
    sw_bytes = n_sgs * sg_n * 4              # float sw[n_sgs][sg_n]
    beff_bytes = n_sgs * sg_n * 4            # float beff[n_sgs][sg_n]
    sa_bytes = 2 * bm * 4                    # float sa[2][bm]
    sx_bytes = 2 * bm * 4                    # float sx[2][bm]
    return x_bytes + w_bytes + sw_bytes + beff_bytes + sa_bytes + sx_bytes


def select_w8a8_tile(
    m: int,
    n: int,
    k: int,
    *,
    narrow_tiles: bool | None = None,
    split_k: int | None = None,
    target_min_tgs: int = DEFAULT_TARGET_MIN_TGS,
) -> tuple[int, int, int, int]:
    """Choose ``(bm, n_sgs, sg_n, split_k)`` for W8A8 inline-quant verify.

    Guarantees ``threads = n_sgs * 32 <= 256 << 704`` (Apple7/M1 limit),
    ``bm % n_sgs == 0`` (uniform row distribution across simdgroups during
    inline activation quantization), ``split_k in (1, 2, 4)``, and
    ``estimate_tg_bytes <= 18 KiB``.

    Uses ``BN=64`` and adaptive ``split_k`` when ``ceil(N / BN) * ceil(M / BM)``
    is below ``target_min_tgs`` (default 80 for 40-core M5 Max) and
    ``K >= 2048``, keeping inline activation quantization amortized across 64
    output columns without duplicating K reads.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Expected positive m, n, k; got m={m}, n={n}, k={k}")
    bm = 8 if m <= 8 else 16
    use_narrow = (
        _narrow_tile_available() if narrow_tiles is None else bool(narrow_tiles)
    )
    if n >= 65536:
        # lm_head (N=248320): 64 threads/TG (5.6-6.8 KiB SRAM), 3880 TGs, sk=1.
        out_bm, n_sgs, sg_n = (8, 4, 16) if (bm == 8 and use_narrow) else (bm, 2, 32)
    elif n >= 12288:
        out_bm, n_sgs, sg_n = (bm, 8, 16)  # BN=128, 256 threads
    elif n >= 2048 and (n >= 4096 or k >= 2048):
        # in_proj_qkv / q_proj (N=8192, K=2048) -> 128 TGs (sk=1)
        # in_proj_z (N=4096, K=2048) -> 64 * 2 = 128 TGs (sk=2)
        # out_proj / o_proj (N=2048, K=4096) -> 32 * 4 = 128 TGs (sk=4)
        out_bm, n_sgs, sg_n = (bm, 4, 16)  # BN=64, 128 threads
    elif n >= 1024:
        # shared_expert.down_proj (N=2048, K=512) -> 64 TGs (sk=1)
        out_bm, n_sgs, sg_n = (bm, 2, 16)  # BN=32, 64 threads
    else:
        # shared_expert.{gate,up}_proj (N=512, K=2048) -> 32 * 4 = 128 TGs (sk=4)
        out_bm, n_sgs, sg_n = (bm, 1, 16)  # BN=16, 32 threads

    bn = n_sgs * sg_n
    if split_k is None:
        n_tiles = (n + bn - 1) // bn
        m_tiles = (m + out_bm - 1) // out_bm
        spatial_tgs = n_tiles * m_tiles
        k_blocks = k // GROUP_SIZE
        eff_sk = 1
        if k >= 2048 and spatial_tgs < int(target_min_tgs):
            for cand in (2, 4):
                if k_blocks >= cand * 8:
                    eff_sk = cand
                    if spatial_tgs * eff_sk >= int(target_min_tgs):
                        break
    else:
        eff_sk = int(split_k)
        if eff_sk not in SUPPORTED_SPLIT_K:
            raise ValueError(
                f"Unsupported split_k={eff_sk}; expected one of {SUPPORTED_SPLIT_K}"
            )

    cfg = (out_bm, n_sgs, sg_n, eff_sk)
    threads = n_sgs * 32
    if threads > MAX_THREADS_PER_TG or threads >= M1_THREAD_CEILING:
        raise ValueError(
            f"Tile {cfg} violates thread ceiling: {threads} > {MAX_THREADS_PER_TG}"
        )
    if out_bm % n_sgs != 0:
        raise ValueError(f"Tile {cfg} requires bm divisible by n_sgs")
    tg_bytes = estimate_tg_bytes(out_bm, n_sgs, sg_n)
    if tg_bytes > MAX_TG_BYTES:
        raise ValueError(
            f"Tile {cfg} exceeds threadgroup memory ceiling: {tg_bytes} > {MAX_TG_BYTES}"
        )
    return cfg


def build_metal_header(dtype: mx.Dtype, *, use_mpp: bool = True) -> str:
    """Build the Metal header with dual ``device`` / ``constant`` load helpers."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    base = _v3_preamble(use_mpp=use_mpp, dtype=dtype)
    if dtype == mx.bfloat16:
        x_helpers = """
inline float2 w8a8_load2_f32(const device bfloat* p) {
  const uint32_t raw2 = *reinterpret_cast<const device uint32_t*>(p);
  const vec<bfloat, 2> bf2 = as_type<vec<bfloat, 2>>(raw2);
  return float2(float(bf2[0]), float(bf2[1]));
}
inline float2 w8a8_load2_f32(const constant bfloat* p) {
  const uint32_t raw2 = *reinterpret_cast<const constant uint32_t*>(p);
  const vec<bfloat, 2> bf2 = as_type<vec<bfloat, 2>>(raw2);
  return float2(float(bf2[0]), float(bf2[1]));
}
"""
    else:
        x_helpers = """
inline float2 w8a8_load2_f32(const device half* p) {
  const half2 h2 = *reinterpret_cast<const device half2*>(p);
  return float2(float(h2.x), float(h2.y));
}
inline float2 w8a8_load2_f32(const constant half* p) {
  const half2 h2 = *reinterpret_cast<const constant half2*>(p);
  return float2(float(h2.x), float(h2.y));
}
"""
    w_helpers = """
// Unsigned uint8 [0..255] -> signed int8 [-128..127] (q - 128) via XOR 0x80.
inline void w8a8_load_xor_w32(const device uint32_t* p, threadgroup uint4* dst) {
  const device uint4* wp = reinterpret_cast<const device uint4*>(p);
  dst[0] = wp[0] ^ uint4(0x80808080u);
  dst[1] = wp[1] ^ uint4(0x80808080u);
}
inline void w8a8_load_xor_w32(const constant uint32_t* p, threadgroup uint4* dst) {
  const constant uint4* wp = reinterpret_cast<const constant uint4*>(p);
  dst[0] = wp[0] ^ uint4(0x80808080u);
  dst[1] = wp[1] ^ uint4(0x80808080u);
}
"""
    return base + x_helpers + w_helpers


def build_metal_source(
    dtype: mx.Dtype,
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    split_k: int = 1,
) -> str:
    """Build the Metal kernel body for inline-quant W8A8 (8b/g64)."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    if bm not in (8, 16):
        raise ValueError(f"Unsupported bm={bm}; expected 8 or 16")
    if sg_n not in (16, 32):
        raise ValueError(f"Unsupported sg_n={sg_n}; expected 16 or 32")
    if n_sgs not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported n_sgs={n_sgs}; expected 1, 2, 4, or 8")
    sk = int(split_k)
    if sk not in SUPPORTED_SPLIT_K:
        raise ValueError(f"Unsupported split_k={sk}; expected one of {SUPPORTED_SPLIT_K}")
    threads = n_sgs * 32
    if threads > MAX_THREADS_PER_TG:
        raise ValueError(f"threads={threads} exceeds {MAX_THREADS_PER_TG}")
    if bm % n_sgs != 0:
        raise ValueError(f"bm={bm} must be divisible by n_sgs={n_sgs}")

    bn = n_sgs * sg_n
    w_passes = sg_n // 16
    is_bf16 = dtype == mx.bfloat16
    out_t = "bfloat" if is_bf16 else "half"
    expected_tg_bytes = estimate_tg_bytes(bm, n_sgs, sg_n)

    if sk == 1:
        k_bounds = (
            "const uint32_t k_start = 0u;\n"
            "  const uint32_t k_end = uint32_t(K);"
        )
        out_write_mpp = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {out_t}(acc[i]);"
        )
        out_write_fb = (
            f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {out_t}(acc_fb[s]);"
        )
    else:
        k_bounds = f"""const uint32_t sk = threadgroup_position_in_grid.z;
  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;
  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {sk}u - 1u) / {sk}u;
  const uint32_t k_start = min(uint32_t(K), sk * KB_PER_SK * 64u);
  const uint32_t k_end = min(uint32_t(K), (sk + 1u) * KB_PER_SK * 64u);"""
        out_write_mpp = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = acc[i];"
        )
        out_write_fb = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = acc_fb[s];"
        )

    w_loads = []
    for wp in range(w_passes):
        w_loads.append(f"""
    {{
      const uint32_t rl = {wp * 16}u + r_local;
      const uint32_t gn = n_tile + sg * {sg_n}u + rl;
      threadgroup int8_t* wdst = &tg.w[sg][rl * 64u + h_idx * 32u];
      threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(wdst);
      if (gn < uint32_t(N)) {{
        const uint32_t k_sub = k0 + h_idx * 32u;
        w8a8_load_xor_w32(
            w + uint64_t(gn) * uint64_t(PACKED_K) + (k_sub >> 2u), wd4);
      }} else {{
        wd4[0] = uint4(0u);
        wd4[1] = uint4(0u);
      }}
    }}""")
    w_load_str = "\n".join(w_loads)

    return f"""
  constexpr uint32_t NUM_GROUPS = uint32_t(K) / 64u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 4u;
  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * {bm}u;
  if (n_tile >= uint32_t(N) || m_tile >= uint32_t(M)) {{
    return;
  }}
  {k_bounds}

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t m_valid = min({bm}u, uint32_t(M) - m_tile);

  struct alignas(16) TgMem {{
    int8_t x[2][{bm * 64}];
    int8_t w[{n_sgs}][{sg_n * 64}];
    float sw[{n_sgs}][{sg_n}];
    float beff[{n_sgs}][{sg_n}];
    float sa[2][{bm}];
    float sx[2][{bm}];
  }};
  static_assert(sizeof(TgMem) == {expected_tg_bytes}u,
                "nax_dense_w8a8_inline TgMem layout drift");
  static_assert(sizeof(TgMem) <= kMoePanelMaxTgBytes,
                "nax_dense_w8a8_inline exceeded 18 KiB threadgroup ceiling");
  threadgroup TgMem tg;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup int8_t, extents<int, 64, {bm}>, tensor_inline>(
      &tg.x[0][0], extents<int, 64, {bm}>());
  auto tA1 = tensor<threadgroup int8_t, extents<int, 64, {bm}>, tensor_inline>(
      &tg.x[1][0], extents<int, 64, {bm}>());
  auto tB = tensor<threadgroup int8_t, extents<int, 64, {sg_n}>, tensor_inline>(
      &tg.w[sg][0], extents<int, 64, {sg_n}>());
  auto sA0_lo = tA0.slice<32, {bm}>(0, 0);
  auto sA0_hi = tA0.slice<32, {bm}>(32, 0);
  auto sA1_lo = tA1.slice<32, {bm}>(0, 0);
  auto sA1_hi = tA1.slice<32, {bm}>(32, 0);
  auto sB_lo = tB.slice<32, {sg_n}>(0, 0);
  auto sB_hi = tB.slice<32, {sg_n}>(32, 0);
  auto ct = mm.get_destination_cooperative_tensor<decltype(sA0_lo), decltype(sB_lo), int32_t>();

  constexpr uint16_t kMaxAccSlots = 32u;
  float acc[kMaxAccSlots];
  #pragma unroll
  for (uint16_t i = 0u; i < kMaxAccSlots; ++i) {{
    acc[i] = 0.0f;
  }}
#else
  constexpr uint32_t kFallbackSlots = ({bm}u * {sg_n}u) / 32u;
  float acc_fb[kFallbackSlots];
  #pragma unroll
  for (uint32_t s = 0u; s < kFallbackSlots; ++s) {{
    acc_fb[s] = 0.0f;
  }}
#endif

  const uint32_t r_local = lane >> 1u;
  const uint32_t h_idx = lane & 1u;

  uint32_t buf = 0u;
  for (uint32_t k0 = k_start; k0 < k_end; k0 += 64u) {{
    const uint32_t g = k0 >> 6u;

    // 1. Inline per-row-per-group symmetric INT8 activation quantization + exact sum_x.
    //    Single pass over x in registers; xr is uniform across all 32 lanes of sg.
    #pragma unroll
    for (uint32_t xr = sg; xr < {bm}u; xr += {n_sgs}u) {{
      const uint32_t dst_off = xr * 64u + lane * 2u;
      threadgroup char2* qdst = reinterpret_cast<threadgroup char2*>(&tg.x[buf][dst_off]);
      if (xr < m_valid) {{
        const uint64_t x_off =
            uint64_t(m_tile + xr) * uint64_t(K) + uint64_t(k0) + uint64_t(lane) * 2u;
        const float2 vf = w8a8_load2_f32(x + x_off);
        const float v0 = vf.x;
        const float v1 = vf.y;
        const bool nan0 = is_nan_f32(v0);
        const bool nan1 = is_nan_f32(v1);
        const float lmax = max(nan0 ? 0.0f : fabs(v0), nan1 ? 0.0f : fabs(v1));
        const float lsum = (nan0 ? 0.0f : v0) + (nan1 ? 0.0f : v1);
        const float gmax = simd_max(lmax);
        const float gsum = simd_sum(lsum);
        const bool any_nan = simd_any(nan0 || nan1);
        const bool gmax_finite = is_finite_f32(gmax);
        const float raw_inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        const bool nonfinite = any_nan || !gmax_finite;
        const bool valid_scale =
            (!nonfinite) && (gmax > 0.0f) && is_finite_f32(raw_inv);
        const float sc = nonfinite
            ? quiet_nan_f32()
            : (valid_scale ? (gmax * (1.0f / 127.0f)) : 0.0f);
        int8_t q0 = int8_t(0);
        int8_t q1 = int8_t(0);
        if (valid_scale) {{
          q0 = int8_t(clamp(rint(v0 * raw_inv), -127.0f, 127.0f));
          q1 = int8_t(clamp(rint(v1 * raw_inv), -127.0f, 127.0f));
        }}
        *qdst = char2(q0, q1);
        if (lane == 0u) {{
          tg.sa[buf][xr] = sc;
          tg.sx[buf][xr] = nonfinite ? quiet_nan_f32() : gsum;
        }}
      }} else {{
        *qdst = char2(0);
        if (lane == 0u) {{
          tg.sa[buf][xr] = 0.0f;
          tg.sx[buf][xr] = 0.0f;
        }}
      }}
    }}

    // 2. Load and XOR-recenter simdgroup-private 8-bit weights into tg.w[sg].
    {w_load_str}

    // 3. Load per-group scale and precompute exact recentered affine bias (128*sw + bw).
    for (uint32_t rl = lane; rl < {sg_n}u; rl += 32u) {{
      const uint32_t gn = n_tile + sg * {sg_n}u + rl;
      if (gn < uint32_t(N)) {{
        const uint64_t woff = uint64_t(gn) * uint64_t(NUM_GROUPS) + uint64_t(g);
        const float sw = float(scales[woff]);
        const float bw = float(biases[woff]);
        tg.sw[sg][rl] = sw;
        tg.beff[sg][rl] = fma(128.0f, sw, bw);
      }} else {{
        tg.sw[sg][rl] = 0.0f;
        tg.beff[sg][rl] = 0.0f;
      }}
    }}

    // Uniform barrier per K=64 tile (double-buffered x/sa/sx; sg-private w/sw/beff).
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    #pragma unroll
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
      if (ct.is_valid_element(i)) {{
        ct[i] = 0;
      }}
    }}
    if (buf == 0u) {{
      mm.run(sA0_lo, sB_lo, ct);
      mm.run(sA0_hi, sB_hi, ct);
    }} else {{
      mm.run(sA1_lo, sB_lo, ct);
      mm.run(sA1_hi, sB_hi, ct);
    }}
    #pragma unroll
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
      if (i < kMaxAccSlots && ct.is_valid_element(i)) {{
        const auto coord = ct.get_multidimensional_index(i);
        const uint32_t ln = uint32_t(coord[0]);
        const uint32_t lm = uint32_t(coord[1]);
        const float sav = tg.sa[buf][lm];
        if (is_nan_f32(sav)) {{
          acc[i] = sav;
        }} else {{
          const float sxv = tg.sx[buf][lm];
          if (sav != 0.0f || sxv != 0.0f) {{
            const float swv = tg.sw[sg][ln];
            const float beffv = tg.beff[sg][ln];
            acc[i] = fma(sav * swv, float(ct[i]), fma(beffv, sxv, acc[i]));
          }}
        }}
      }}
    }}
#else
    #pragma unroll
    for (uint32_t s = 0u; s < kFallbackSlots; ++s) {{
      const uint32_t out_idx = s * 32u + lane;
      const uint32_t lm = out_idx / {sg_n}u;
      const uint32_t ln = out_idx % {sg_n}u;
      const float sav = tg.sa[buf][lm];
      if (is_nan_f32(sav)) {{
        acc_fb[s] = sav;
      }} else {{
        const float sxv = tg.sx[buf][lm];
        if (sav != 0.0f || sxv != 0.0f) {{
          int32_t dot = 0;
          const uint32_t x_base = lm * 64u;
          const uint32_t w_base = ln * 64u;
          for (uint32_t kk = 0u; kk < 64u; ++kk) {{
            dot += int32_t(tg.x[buf][x_base + kk]) * int32_t(tg.w[sg][w_base + kk]);
          }}
          const float swv = tg.sw[sg][ln];
          const float beffv = tg.beff[sg][ln];
          acc_fb[s] = fma(sav * swv, float(dot), fma(beffv, sxv, acc_fb[s]));
        }}
      }}
    }}
#endif

    // Ensure all lanes of sg finish reading sg-private w/sw/beff before next tile write.
    if (k0 + 64u < k_end) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
    buf ^= 1u;
  }}

#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (i < kMaxAccSlots && ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = m_tile + uint32_t(coord[1]);
      if (gm < uint32_t(M) && gn < uint32_t(N)) {{
        {out_write_mpp}
      }}
    }}
  }}
#else
  #pragma unroll
  for (uint32_t s = 0u; s < kFallbackSlots; ++s) {{
    const uint32_t out_idx = s * 32u + lane;
    const uint32_t lm = out_idx / {sg_n}u;
    const uint32_t ln = out_idx % {sg_n}u;
    const uint32_t gn = n_tile + sg * {sg_n}u + ln;
    const uint32_t gm = m_tile + lm;
    if (gm < uint32_t(M) && gn < uint32_t(N)) {{
      {out_write_fb}
    }}
  }}
#endif
"""


def build_standalone_metal_translation_unit(
    dtype: mx.Dtype,
    bm: int,
    n_sgs: int,
    sg_n: int,
    *,
    split_k: int = 1,
    use_mpp: bool = True,
    addr_space: str | dict[str, str] = "device",
    m: int = 16,
    k: int = 2048,
    n: int = 2048,
    kernel_name: str = "mtplx_nax_dense_w8a8_inline_check",
) -> str:
    """Wrap the exact runtime header + body into a standalone ``.metal`` file.

    Matches MLX ``mx.fast.metal_kernel`` buffer declarations, including
    ``const constant`` binding for small read-only inputs when ``addr_space``
    is ``"constant"`` or a per-buffer mapping.
    """
    sk = int(split_k)
    if sk not in SUPPORTED_SPLIT_K:
        raise ValueError(f"Unsupported split_k={sk}; expected one of {SUPPORTED_SPLIT_K}")
    io_t = "bfloat" if dtype == mx.bfloat16 else "half"
    out_t = io_t if sk == 1 else "float"

    def _space(name: str) -> str:
        sp = addr_space.get(name, "device") if isinstance(addr_space, dict) else addr_space
        if sp not in ("device", "constant"):
            raise ValueError(f"Unsupported address space {sp!r} for {name}")
        return sp

    header = build_metal_header(dtype, use_mpp=use_mpp)
    body = build_metal_source(dtype, bm, n_sgs, sg_n, split_k=sk)
    x_sp = _space("x")
    w_sp = _space("w")
    s_sp = _space("scales")
    b_sp = _space("biases")
    params = (
        f"    const {x_sp} {io_t}* x [[buffer(0)]],\n"
        f"    const {w_sp} uint32_t* w [[buffer(1)]],\n"
        f"    const {s_sp} {io_t}* scales [[buffer(2)]],\n"
        f"    const {b_sp} {io_t}* biases [[buffer(3)]],\n"
        f"    device {out_t}* out [[buffer(4)]],\n"
        f"    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        f"    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        f"    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]"
    )
    param_types = (
        f"const {x_sp} {io_t}*, "
        f"const {w_sp} uint32_t*, "
        f"const {s_sp} {io_t}*, "
        f"const {b_sp} {io_t}*, "
        f"device {out_t}*, "
        f"uint3, uint, uint"
    )
    return (
        f"{header}\n"
        f"template <int M, int K, int N>\n"
        f"[[kernel]] void {kernel_name}_tmpl(\n"
        f"{params}) {{\n"
        f"{body}\n"
        f"}}\n"
        f'template [[host_name("{kernel_name}")]] [[kernel]] void '
        f"{kernel_name}_tmpl<{int(m)}, {int(k)}, {int(n)}>({param_types});\n"
    )


@lru_cache(maxsize=64)
def _nax_dense_w8a8_inline_kernel(
    dtype: mx.Dtype,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int = 1,
):
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    if threads > MAX_THREADS_PER_TG:
        raise ValueError(f"threads={threads} exceeds MAX_THREADS_PER_TG={MAX_THREADS_PER_TG}")
    sk = int(split_k)
    dt_tag = "bf16" if dtype == mx.bfloat16 else "fp16"
    out_dtype = dtype if sk == 1 else mx.float32
    kern = mx.fast.metal_kernel(
        name=f"mtplx_nax_dense_w8a8_inline_{dt_tag}_g64_bm{bm}_s{n_sgs}x{sg_n}_sk{sk}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=build_metal_header(dtype, use_mpp=True),
        source=build_metal_source(dtype, bm, n_sgs, sg_n, split_k=sk),
        ensure_row_contiguous=True,
    )
    return kern, bn, threads, out_dtype


def _shape_dtype_ok(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int,
    bits: int,
    mode: str,
    min_n: int | None,
    min_rows: int | None,
    max_rows: int | None,
) -> bool:
    if int(bits) != BITS or int(group_size) != GROUP_SIZE:
        return False
    if str(mode or "affine").lower() != "affine" or biases is None:
        return False
    if x.dtype not in SUPPORTED_DTYPES or scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False
    if x.ndim < 2 or weight.ndim != 2 or scales.ndim != 2 or biases.ndim != 2:
        return False
    if weight.dtype != mx.uint32:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    eff_min_rows = resolved_min_rows() if min_rows is None else int(min_rows)
    eff_max_rows = resolved_max_rows() if max_rows is None else int(max_rows)
    if rows <= 0 or rows < eff_min_rows or rows > eff_max_rows:
        return False
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    eff_min_n = resolved_min_n() if min_n is None else int(min_n)
    if k < GROUP_SIZE or (k % GROUP_SIZE) != 0 or n <= 0 or n < eff_min_n:
        return False
    if int(weight.shape[1]) != k // 4:
        return False
    ng = k // GROUP_SIZE
    return (
        int(scales.shape[0]) == n
        and int(scales.shape[1]) == ng
        and int(biases.shape[0]) == n
        and int(biases.shape[1]) == ng
    )


def dense_w8a8_inline_supported(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int = GROUP_SIZE,
    bits: int = BITS,
    mode: str = "affine",
    min_n: int | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
    check_enabled: bool = True,
) -> bool:
    """Eligibility predicate for 8b/g64 inline-quant W8A8 NAX verify."""
    if check_enabled and not nax_dense_w8a8_inline_enabled():
        return False
    return _shape_dtype_ok(
        x,
        weight,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
        min_n=min_n,
        min_rows=min_rows,
        max_rows=max_rows,
    )


def _fallback_qmm(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int,
    bits: int,
    mode: str,
) -> mx.array:
    return mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=int(group_size),
        bits=int(bits),
        mode=mode,
    )


def _dispatch_nax_inline(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    split_k: int | None = None,
) -> mx.array:
    orig_lead = x.shape[:-1]
    k = int(x.shape[-1])
    m = 1
    for dim in orig_lead:
        m *= int(dim)
    n = int(weight.shape[0])
    x2 = x.reshape(m, k)
    bm, n_sgs, sg_n, eff_sk = select_w8a8_tile(m, n, k, split_k=split_k)
    kern, bn, threads, out_dtype = _nax_dense_w8a8_inline_kernel(
        x2.dtype, bm, n_sgs, sg_n, eff_sk
    )
    gx = ((n + bn - 1) // bn) * threads
    gy = (m + bm - 1) // bm
    osh = (eff_sk, m, n) if eff_sk > 1 else (m, n)
    (raw,) = kern(
        inputs=[x2, weight, scales, biases],
        template=[("M", m), ("K", k), ("N", n)],
        grid=(gx, gy, eff_sk),
        threadgroup=(threads, 1, 1),
        output_shapes=[osh],
        output_dtypes=[out_dtype],
    )
    out2 = raw.sum(axis=0).astype(x2.dtype) if eff_sk > 1 else raw
    with _LOCK:
        _STATS["engaged"] += 1
        _STATS["rows_total"] += m
    return out2.reshape(*orig_lead, n)


def nax_dense_w8a8_inline_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = GROUP_SIZE,
    bits: int = BITS,
    split_k: int | None = None,
) -> mx.array:
    """Execute inline-quant W8A8 verify on NAX (auto-fallback on non-NAX).

    Note: this direct entry point does not require ``MTPLX_SMODE_DENSE_W8A8_INLINE=1``
    so GPU parity and micro-benchmarks can call it explicitly. Production
    callers should use ``dense_w8a8_inline_linear`` which checks the opt-in flag.
    """
    if int(bits) != BITS or int(group_size) != GROUP_SIZE:
        raise ValueError(
            f"nax_dense_w8a8_inline_matmul requires bits={BITS}, group_size={GROUP_SIZE}; "
            f"got bits={bits}, group_size={group_size}"
        )
    if not _shape_dtype_ok(
        x,
        weight,
        scales,
        biases,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
        min_n=1,
        min_rows=1,
        max_rows=1_048_576,
    ):
        raise ValueError(
            f"Invalid W8A8 inline tensor contract: x={x.shape}/{x.dtype}, "
            f"weight={weight.shape}/{weight.dtype}, "
            f"scales={scales.shape}/{scales.dtype}, "
            f"biases={biases.shape}/{biases.dtype}"
        )

    ready, forced = _hardware_nax_ready()
    if not ready:
        _record_fallback("fallback_non_nax", forced_family=forced)
        _warn_non_nax_once(forced)
        return _fallback_qmm(
            x, weight, scales, biases, group_size=GROUP_SIZE, bits=BITS, mode="affine"
        )

    return _dispatch_nax_inline(x, weight, scales, biases, split_k=split_k)


def dense_w8a8_inline_linear(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int = GROUP_SIZE,
    bits: int = BITS,
    mode: str = "affine",
    min_n: int | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
    split_k: int | None = None,
) -> mx.array:
    """Flag-gated drop-in wrapper for 8b/g64 shared/dense verify projections.

    Routes to NAX inline-quant W8A8 when ``MTPLX_SMODE_DENSE_W8A8_INLINE=1`` is
    set, NAX hardware is active (not M1-M4 and not
    ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1``), and tensor/shape preconditions hold.
    Otherwise delegates to ``mx.quantized_matmul`` and records the exact
    fallback reason in telemetry counters.
    """
    if not smode_dense_w8a8_inline_flag_enabled():
        _record_fallback("fallback_disabled")
        return _fallback_qmm(
            x, weight, scales, biases, group_size=group_size, bits=bits, mode=mode
        )
    ready, forced = _hardware_nax_ready()
    if not ready:
        _record_fallback("fallback_non_nax", forced_family=forced)
        _warn_non_nax_once(forced)
        return _fallback_qmm(
            x, weight, scales, biases, group_size=group_size, bits=bits, mode=mode
        )
    if biases is None or not _shape_dtype_ok(
        x,
        weight,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
        min_n=min_n,
        min_rows=min_rows,
        max_rows=max_rows,
    ):
        _record_fallback("fallback_shape_or_dtype")
        return _fallback_qmm(
            x, weight, scales, biases, group_size=group_size, bits=bits, mode=mode
        )
    return _dispatch_nax_inline(x, weight, scales, biases, split_k=split_k)


def dense_w8a8_inline_module_call(
    mod: Any,
    x: mx.array,
    *,
    min_n: int | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
    split_k: int | None = None,
) -> mx.array:
    """Invoke ``dense_w8a8_inline_linear`` on a ``QuantizedLinear``-like module."""
    out = dense_w8a8_inline_linear(
        x,
        mod.weight,
        mod.scales,
        getattr(mod, "biases", None),
        group_size=int(getattr(mod, "group_size", GROUP_SIZE)),
        bits=int(getattr(mod, "bits", BITS)),
        mode=str(getattr(mod, "mode", "affine") or "affine"),
        min_n=min_n,
        min_rows=min_rows,
        max_rows=max_rows,
        split_k=split_k,
    )
    bias = mod["bias"] if (isinstance(mod, dict) and "bias" in mod) else getattr(mod, "bias", None)
    if bias is not None:
        out = out + bias
    return out


__all__ = [
    "BITS",
    "CUT",
    "DEFAULT_MIN_N",
    "DEFAULT_TARGET_MIN_TGS",
    "ENV_ENABLED",
    "ENV_MAX_ROWS",
    "ENV_MIN_N",
    "ENV_MIN_ROWS",
    "ENV_NARROW_TILES",
    "EXACTNESS_CLASS",
    "GROUP_SIZE",
    "M1_THREAD_CEILING",
    "MAX_ROWS",
    "MAX_TG_BYTES",
    "MAX_THREADS_PER_TG",
    "MIN_ROWS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_SPLIT_K",
    "TARGET_PROJECTIONS",
    "TARGET_SHAPES_QWEN4_35B",
    "build_metal_header",
    "build_metal_source",
    "build_standalone_metal_translation_unit",
    "decline_counters",
    "dense_w8a8_inline_linear",
    "dense_w8a8_inline_module_call",
    "dense_w8a8_inline_supported",
    "estimate_tg_bytes",
    "nax_dense_w8a8_inline_enabled",
    "nax_dense_w8a8_inline_matmul",
    "reset_telemetry_counters",
    "resolved_max_rows",
    "resolved_min_n",
    "resolved_min_rows",
    "select_w8a8_tile",
    "smode_dense_w8a8_inline_flag_enabled",
    "stats",
    "telemetry_counters",
]
