"""Clean-room Apple M5+ Metal 4 NAX quantized verify projections (M = 2..16).

On Apple M5+ (NAX) GPUs, scalar QMV kernels hit a floating-point ALU ceiling
during speculative verify rounds (including adaptive ``M = 4`` rounds) while
stock tiled GEMMs engage at wider ``M``. This module covers ``M = 2..16`` with:

1. ``nax_q4_matmul``: 4-bit affine (``group_size in (32, 64)``) exact-nibble
   ``half`` Metal 4 NAX ``matmul2d`` projection (``BM = 8`` for ``2 <= M <= 8``,
   ``BM = 16`` for ``9 <= M <= 16``; ``BK = 64``; narrow ``8x16`` tiles when
   Apple11/M6+ narrow-tile units are detected) with <= 1-ULP BF16 accuracy.
2. ``nax_a8_verify_matmul``: opt-in dynamic per-group INT8 activation NAX
   ``int8_t x int8_t -> int32_t`` verify projection for 4-bit and 8-bit affine
   packs (``MTPLX_NAX_VERIFY_INT8=1`` for ablation; 8-bit uses XOR ``0x80`` +
   ``128 * row_sum`` exact integer bias adjustment).
3. ``install_smode_q4_verify_packs`` / ``smode_nax_verify_scope``: opt-in S-Mode
   verify-only 4-bit ``g64`` shadow packs for 8-bit target projections
   (``out_proj``, ``o_proj``, ``q_proj`` / ``qkv_fused``, ``lm_head``) plus
   4-bit ``g64`` hyper-connection verify packs (both 35B and wider trunks),
   leaving original weights untouched for prefill, vision, and Lossless.
"""

from __future__ import annotations

import contextlib
import os
import re
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels.v3_affine_panel import _v3_preamble

ENV_NAX_VERIFY = "MTPLX_NAX_VERIFY_QMM"
ENV_NAX_MIN_ROWS = "MTPLX_NAX_VERIFY_MIN_ROWS"
ENV_NAX_MAX_ROWS = "MTPLX_NAX_VERIFY_MAX_ROWS"
ENV_NAX_MIN_N = "MTPLX_NAX_VERIFY_MIN_N"
ENV_NAX_INT8 = "MTPLX_NAX_VERIFY_INT8"
ENV_NAX_NARROW_TILES = "MTPLX_NAX_NARROW_TILES"
ENV_SMODE_Q4_PACKS = "MTPLX_SMODE_Q4_VERIFY_PACKS"
ENV_NAX_Q4_DUAL_DIE_TILE = "MTPLX_NAX_Q4_DUAL_DIE_TILE"
ENV_NAX_Q4_NONTEMPORAL = "MTPLX_NAX_Q4_NONTEMPORAL"
ENV_NAX_Q4_LOSSLESS = "MTPLX_NAX_Q4_LOSSLESS"
MIN_CORES_FOR_Q4_SINGLE_SG = 65

MIN_NAX_ROWS = 2
MAX_NAX_ROWS = 16
DEFAULT_MIN_N = 8192
SUPPORTED_GROUPS = (32, 64)
SUPPORTED_A8_GROUPS = (32, 64, 128)
SUPPORTED_A8_BITS = (4, 8)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_SMODE_PACK_ATTR = "_mtplx_smode_q4_pack"
_SMODE_SHARED_GU_ATTR = "_mtplx_smode_q4_gu_pack"
_SMODE_SHARED_DOWN_ATTR = "_mtplx_smode_q4_down_pack"
_SMODE_INSTALLED_ATTR = "_mtplx_smode_q4_verify_installed"
_DRAFT_LM_HEAD_Q4_ATTR = "_mtplx_block_draft_lm_head_q4"

_SMODE_NAX_VERIFY_ACTIVE: ContextVar[bool] = ContextVar(
    "mtplx_smode_nax_verify_active", default=False
)

_FALSY = frozenset({"0", "off", "false", "no", "disabled"})
_ARCH_GEN_RE = re.compile(r"(\d{2})([pgsd])$")


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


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
    """Effective minimum verify rows for NAX verify (default 2, env-overridable)."""
    return _env_int(ENV_NAX_MIN_ROWS, MIN_NAX_ROWS, lo=1, hi=MAX_NAX_ROWS)


def resolved_max_rows() -> int:
    """Effective maximum verify rows for NAX verify (default 16, env-overridable)."""
    return _env_int(ENV_NAX_MAX_ROWS, MAX_NAX_ROWS, lo=1, hi=32)


def resolved_min_n() -> int:
    """Effective minimum output width ``N`` for NAX verify (default 8192)."""
    return _env_int(ENV_NAX_MIN_N, DEFAULT_MIN_N, lo=64, hi=1_048_576)


def nax_int8_verify_enabled() -> bool:
    """Whether opt-in INT8-activation NAX verify is enabled for ablation."""
    return _env_enabled(ENV_NAX_INT8, default=False) and nax_verify_enabled()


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


def nax_narrow_tile_available(architecture: str | None = None) -> bool:
    """True on Apple11/M6+ NAX GPUs supporting half-height 8x16x16 narrow tiles."""
    if not nax_detect.nax_available():
        return False
    raw = os.environ.get(ENV_NAX_NARROW_TILES, "").strip().lower()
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


def nax_verify_enabled() -> bool:
    return (
        _env_enabled(ENV_NAX_VERIFY, default=True)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and nax_detect.nax_available()
    )


def smode_nax_verify_active() -> bool:
    """True strictly inside an opt-in S-Mode decode_verify scope."""

    return bool(_SMODE_NAX_VERIFY_ACTIVE.get())


def nax_q4_lossless_enabled() -> bool:
    """Opt-in A/B toggle (``MTPLX_NAX_Q4_LOSSLESS=1``) for 4-bit verify outside S-Mode.

    Default OFF until measured KL <= 0.002 and speed win are confirmed on target packs
    (e.g. Flash-Next 125B Lossless MTP 96L ``affine 4b/g64`` at M=4 and M=9).
    """

    return _env_enabled(ENV_NAX_Q4_LOSSLESS, default=False) and nax_verify_enabled()


def _q4_gpu_core_count() -> int:
    from mtplx.kernels.nax_q8_matmul import gpu_core_count as _nax_gpu_core_count

    return int(_nax_gpu_core_count())


def resolve_q4_nontemporal(
    n: int,
    k: int,
    *,
    target_model: bool = False,
    nontemporal_w: bool | None = None,
    gpu_cores: int | None = None,
) -> bool:
    """Resolve nontemporal weight-load hint (honoring ``MTPLX_NAX_Q4_NONTEMPORAL``)."""

    raw = os.environ.get(ENV_NAX_Q4_NONTEMPORAL, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    if nontemporal_w is not None:
        return bool(nontemporal_w)
    if target_model and int(n) * int(k) >= 12_000_000:
        cores = _q4_gpu_core_count() if gpu_cores is None else int(gpu_cores)
        if cores >= MIN_CORES_FOR_Q4_SINGLE_SG:
            return True
    return int(n) >= 65536


@contextlib.contextmanager
def smode_nax_verify_scope(active: bool = True) -> Iterator[None]:
    """Activate S-Mode NAX + Q4 verify shadow packs strictly for this block."""

    token = _SMODE_NAX_VERIFY_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        _SMODE_NAX_VERIFY_ACTIVE.reset(token)


_Q4_LOAD_CACHED_HDR = """
template <typename PtrT>
inline uint4 q4_load_w_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q4_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}
"""

_Q4_LOAD_NONTEMPORAL_HDR = """
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_Q4_NONTEMPORAL 1
#endif
#endif

template <typename PtrT>
inline uint4 q4_load_w_u4(const device PtrT* p) {
#if defined(MTPLX_Q4_NONTEMPORAL)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p));
#else
  return *reinterpret_cast<const device uint4*>(p);
#endif
}

template <typename PtrT>
inline uint4 q4_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}
"""

_EXACT_Q4_UNPACK_HDR = """
// Unpack 32 LSB-first 4-bit affine weights (one 128-bit uint4) -> four 128-bit TG stores.
// Uses vector uchar4 nibble extraction (zero subnormal scale underflow) + half4 FMA.
inline void q4_unpack_32_half(
    uint4 p,
    const half sc,
    const half bi,
    threadgroup uint4* d4) {
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const half4 q_lo = fma(half4(b & uchar4(0x0Fu)), sc4, bi4);
    const half4 q_hi = fma(half4(b >> uchar4(4u)), sc4, bi4);
    const half4 v0 = half4(q_lo.x, q_hi.x, q_lo.y, q_hi.y);
    const half4 v1 = half4(q_lo.z, q_hi.z, q_lo.w, q_hi.w);
    d4[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}
"""

_Q4_REDUCE_HDR = """
#include <metal_stdlib>
using namespace metal;

inline void q4_store_scalar(device half* out, uint64_t idx, float v) {
  out[idx] = half(v);
}

inline void q4_store_scalar(device bfloat* out, uint64_t idx, float v) {
  out[idx] = bfloat(v);
}

inline void q4_store_vec4(device half* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device half4*>(out)[v_idx] = half4(v);
}

inline void q4_store_vec4(device bfloat* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device bfloat4*>(out)[v_idx] = bfloat4(v);
}
"""

_Q4_REDUCE_THREADS = 256
_Q4_MAX_TG_BYTES = 24 * 1024
_Q4_M1_THREAD_CEILING = 704


@lru_cache(maxsize=16)
def _nax_q4_reduce_kernel(dtype: mx.Dtype, split_k: int, vec4: bool):
    dt_tag = "bf16" if dtype == mx.bfloat16 else "fp16"
    sk = int(split_k)
    if vec4:
        acc_lines = ["  float4 acc = p4[i64];"]
        for s in range(1, sk):
            acc_lines.append(f"  acc += p4[i64 + stride * {s}u];")
        src = (
            f"  static_assert({_Q4_REDUCE_THREADS}u < {_Q4_M1_THREAD_CEILING}u, \"M1 thread limit\");\n"
            "  const uint32_t idx = thread_position_in_grid.x;\n"
            "  constexpr uint32_t PLANE_V4 = (uint32_t(M) * uint32_t(N)) / 4u;\n"
            "  if (idx >= PLANE_V4) return;\n"
            "  const uint64_t i64 = uint64_t(idx);\n"
            "  const uint64_t stride = uint64_t(PLANE_V4);\n"
            "  const device float4* p4 = reinterpret_cast<const device float4*>(partials);\n"
            + "\n".join(acc_lines)
            + "\n  q4_store_vec4(out, i64, acc);\n"
        )
    else:
        acc_lines = ["  float acc = partials[i64];"]
        for s in range(1, sk):
            acc_lines.append(f"  acc += partials[i64 + stride * {s}u];")
        src = (
            f"  static_assert({_Q4_REDUCE_THREADS}u < {_Q4_M1_THREAD_CEILING}u, \"M1 thread limit\");\n"
            "  const uint32_t idx = thread_position_in_grid.x;\n"
            "  constexpr uint32_t PLANE = uint32_t(M) * uint32_t(N);\n"
            "  if (idx >= PLANE) return;\n"
            "  const uint64_t i64 = uint64_t(idx);\n"
            "  const uint64_t stride = uint64_t(PLANE);\n"
            + "\n".join(acc_lines)
            + "\n  q4_store_scalar(out, i64, acc);\n"
        )
    tag = "v4" if vec4 else "s1"
    return mx.fast.metal_kernel(
        name=f"mtplx_nax_q4_reduce_{dt_tag}_sk{sk}_{tag}",
        input_names=["partials"],
        output_names=["out"],
        header=_Q4_REDUCE_HDR,
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=128)
def _nax_q4_kernel(
    dtype: mx.Dtype,
    gs: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
    nontemporal_w: bool = False,
    k_spread: bool = True,
    single_m_tile: bool = True,
):
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    if threads > 256 or threads >= _Q4_M1_THREAD_CEILING:
        raise ValueError(f"nax_q4_matmul thread count {threads} exceeds ceiling")
    w_passes = sg_n // 16
    w_bufs = 2 if bn <= 64 else 1
    tg_bytes = n_sgs * w_bufs * sg_n * 64 * 2
    if tg_bytes > _Q4_MAX_TG_BYTES:
        raise ValueError(f"nax_q4_matmul TG memory {tg_bytes} exceeds {_Q4_MAX_TG_BYTES}")
    is_bf16 = dtype == mx.bfloat16
    io_t = "bfloat" if is_bf16 else "half"
    g_expr = "s_var" if gs == 64 else "((s_var << 1u) + h_idx)"

    if split_k == 1:
        k_bounds = (
            "  const uint32_t step_begin = 0u;\n"
            "  const uint32_t step_end = uint32_t(K) >> 6u;"
        )
        out_write = f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"
        out_dtype = dtype
    else:
        k_bounds = f"""
  const uint32_t sk = threadgroup_position_in_grid.z;
  constexpr uint32_t K_BLOCKS = uint32_t(K) >> 6u;
  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;
  const uint32_t step_begin = min(K_BLOCKS, sk * KB_PER_SK);
  const uint32_t step_end = min(K_BLOCKS, (sk + 1u) * KB_PER_SK);"""
        out_write = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
        )
        out_dtype = mx.float32

    if k_spread:
        spread_init = (
            f"    const uint32_t tile_id = threadgroup_position_in_grid.x * {n_sgs}u + sg;\n"
            "    const uint32_t step_first = step_begin + uint32_t("
            "(uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_steps)) >> 16u);"
        )
    else:
        spread_init = "    const uint32_t step_first = step_begin;"

    def _emit_prefetch(step_var: str, indent: str) -> str:
        ge = g_expr.replace("s_var", step_var)
        return (
            f"{indent}{{\n"
            f"{indent}  const uint64_t wk_off = uint64_t(({step_var} << 3u) + (h_idx << 2u));\n"
            f"{indent}  const uint64_t g_off = uint64_t({ge});\n"
            f"{indent}  #pragma clang loop unroll(full)\n"
            f"{indent}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            f"{indent}    if (kAlignedN || (gn0 + p * 16u) < uint32_t(N)) {{\n"
            f"{indent}      pw[p] = q4_load_w_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);\n"
            f"{indent}      const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;\n"
            f"{indent}      psc[p] = half(scales[sbo]);\n"
            f"{indent}      pbi[p] = half(biases[sbo]);\n"
            f"{indent}    }} else {{\n"
            f"{indent}      pw[p] = uint4(0u);\n"
            f"{indent}      psc[p] = 0.0h;\n"
            f"{indent}      pbi[p] = 0.0h;\n"
            f"{indent}    }}\n"
            f"{indent}  }}\n"
            f"{indent}}}"
        )

    pro_w = _emit_prefetch("step_first", "    ")
    nxt_w = _emit_prefetch("s_next", "        ")

    if single_m_tile:
        a_probe_expr = "a_dev.template slice<64, M>(0, 0)"
        a_slice_expr = "a_dev.template slice<64, M>(int(s_cur << 6u), 0)"
        gm_expr = "uint32_t(coord[1])"
        m_tile_guard = ""
    else:
        a_probe_expr = "a_dev.template slice<64, dynamic_extent>(0, int(m_tile))"
        a_slice_expr = "a_dev.template slice<64, dynamic_extent>(int(s_cur << 6u), int(m_tile))"
        gm_expr = "m_tile + uint32_t(coord[1])"
        m_tile_guard = "  if (m_tile >= uint32_t(M)) return;\n"

    if w_bufs == 2:
        tb_decl = (
            f"  auto tB0 = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, 64, {sg_n}>());\n"
            f"  auto tB1 = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][1][0], extents<int, 64, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            "        &tg.w[sg][0][r_local * 64u + h_idx * 32u]);\n"
            "    threadgroup uint4* wd4_1 = reinterpret_cast<threadgroup uint4*>(\n"
            "        &tg.w[sg][1][r_local * 64u + h_idx * 32u]);"
        )
        loop_body = (
            "    uint32_t s_cur = step_first;\n"
            "    uint32_t buf = 0u;\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      threadgroup uint4* wd4 = (buf == 0u) ? wd4_0 : wd4_1;\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            "        q4_unpack_32_half(pw[p], psc[p], pbi[p], wd4 + p * 128u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;\n"
            "      const bool has_next = (walked + 1u < n_steps);\n"
            "      if (has_next) {\n"
            f"{nxt_w}\n"
            "      }\n"
            f"      auto a_sl = {a_slice_expr};\n"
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
            f"  auto tB0 = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(\n"
            f"      &tg.w[sg][0][0], extents<int, 64, {sg_n}>());"
        )
        wd4_decl = (
            "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n"
            "        &tg.w[sg][0][r_local * 64u + h_idx * 32u]);"
        )
        loop_body = (
            "    uint32_t s_cur = step_first;\n"
            "    for (uint32_t walked = 0u; walked < n_steps; ++walked) {\n"
            "      #pragma clang loop unroll(full)\n"
            f"      for (uint32_t p = 0u; p < {w_passes}u; ++p) {{\n"
            "        q4_unpack_32_half(pw[p], psc[p], pbi[p], wd4_0 + p * 128u);\n"
            "      }\n"
            "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;\n"
            "      const bool has_next = (walked + 1u < n_steps);\n"
            "      if (has_next) {\n"
            f"{nxt_w}\n"
            "      }\n"
            f"      auto a_sl = {a_slice_expr};\n"
            "      mm.run(a_sl, tB0, ct);\n"
            "      if (has_next) {\n"
            "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "      }\n"
            "      s_cur = s_next;\n"
            "    }"
        )

    src = f"""
  static_assert(({threads}u <= 256u) && ({threads}u < {_Q4_M1_THREAD_CEILING}u),
                "nax_q4_matmul exceeds threadgroup size ceiling");
  constexpr uint32_t NUM_GROUPS = uint32_t(K) / {gs}u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 8u;
  constexpr uint64_t W_ROW_STEP = uint64_t(16u) * uint64_t(PACKED_K);
  constexpr uint64_t SB_ROW_STEP = uint64_t(16u) * uint64_t(NUM_GROUPS);
  constexpr bool kAlignedN = ((uint32_t(N) % {bn}u) == 0u);
  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * {bm}u;
  (void)m_tile;
  if (n_tile >= uint32_t(N)) return;
{m_tile_guard}{k_bounds}

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  struct alignas(16) TgMem {{
    half w[{n_sgs}][{w_bufs}][{sg_n * 64}];
  }};
  static_assert(sizeof(TgMem) == {tg_bytes}u, "nax_q4_matmul TgMem size drift");
  static_assert(sizeof(TgMem) <= {_Q4_MAX_TG_BYTES}u, "nax_q4_matmul TgMem exceeds 24 KiB");
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto a_dev = tensor<device {io_t}, extents<int, K, M>, tensor_inline>(
      const_cast<device {io_t}*>(x), extents<int, K, M>());
{tb_decl}
  auto a_probe = {a_probe_expr};
  auto ct = mm.get_destination_cooperative_tensor<decltype(a_probe), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }}

  if (step_begin < step_end) {{
    const uint32_t r_local = lane >> 1u;
    const uint32_t h_idx = lane & 1u;
    const uint32_t gn0 = n_tile + sg * {sg_n}u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
{wd4_decl}
    const uint32_t n_steps = step_end - step_begin;
{spread_init}

    uint4 pw[{w_passes}];
    half psc[{w_passes}];
    half pbi[{w_passes}];

{pro_w}
{loop_body}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = {gm_expr};
      if (gm < uint32_t(M) && (kAlignedN || gn < uint32_t(N))) {{
        {out_write}
      }}
    }}
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    nt_tag = "nt" if nontemporal_w else "ca"
    sp_tag = "sp" if k_spread else "ls"
    mt_tag = "m1" if single_m_tile else "mg"
    load_hdr = _Q4_LOAD_NONTEMPORAL_HDR if nontemporal_w else _Q4_LOAD_CACHED_HDR
    kern = mx.fast.metal_kernel(
        name=f"mtplx_nax_q4_{dt_tag}_g{gs}_bm{bm}_s{n_sgs}x{sg_n}_sk{split_k}_{nt_tag}_{sp_tag}_{mt_tag}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=_v3_preamble(use_mpp=True, dtype=dtype) + load_hdr + _EXACT_Q4_UNPACK_HDR,
        source=src,
        ensure_row_contiguous=True,
    )
    return kern, bn, threads, out_dtype


def _select_q4_tile(
    m: int,
    n: int,
    k: int,
    *,
    narrow_tiles: bool | None = None,
    gpu_cores: int | None = None,
    allow_single_sg: bool = True,
) -> tuple[int, int, int, int]:
    """Return ``(bm, n_sgs, sg_n, split_k)`` tuned for ``M = 2..16`` on M5/M6 NAX.

    All returned geometries keep ``threads = n_sgs * 32 <= 256`` (well below
    Apple7's 704-thread ceiling) and ``tg_bytes <= 16 KiB`` (<= 24 KiB cap).
    On Apple10 (M5, ``not use_narrow``), selects native 32-column tiles
    (``(bm, 4, 32, 1)``, 128 threads, 8 SGs/core occupancy, zero split-K launch)
    instead of narrow ``sg_n = 16`` tiles (reserved for Apple11/M6+ when
    ``bm == 8``). Preserves ``(8, 2, 32, 1)`` for wide vocab ``M <= 4``
    compatibility (live wide vocab routes ``M <= 4`` to faster scalar ``qmm4``).
    """

    bm = 8 if m <= 8 else 16
    use_narrow = nax_narrow_tile_available() if narrow_tiles is None else bool(narrow_tiles)
    narrow_8 = bm == 8 and use_narrow
    if allow_single_sg and (not narrow_8) and n < 65536:
        override = os.environ.get(ENV_NAX_Q4_DUAL_DIE_TILE, "").strip().lower()
        if override == "1x32":
            return bm, 1, 32, 1
        if override == "2x32":
            return bm, 2, 32, 1
        if override != "4x32":
            cores = _q4_gpu_core_count() if gpu_cores is None else int(gpu_cores)
            if cores >= MIN_CORES_FOR_Q4_SINGLE_SG:
                # 80c dual-die: bn=32 activates double-buffered w_bufs=2 (8 KiB/TG),
                # sets kAlignedN=true on 12352/16480/13312/2560, and fills all 80 cores
                # (386/515/416/80 TGs vs 97/129/104/20 with single-buffered 4x32).
                return bm, 1, 32, 1
    if n >= 131072:
        if narrow_8:
            return 8, 4, 16, 1
        if m <= 4:
            return 8, 2, 32, 1
        return bm, 4, 32, 1
    if n >= 65536:
        if narrow_8:
            return 8, 4, 16, 1
        return bm, 4, 32, 1
    if n >= 12288:
        if narrow_8:
            return 8, 8, 16, 1
        return bm, 4, 32, 1
    if n >= 8192:
        if narrow_8:
            return 8, 4, 16, 1
        return bm, 4, 32, 1
    if 2048 <= n <= 4096 and k >= 4096:
        if narrow_8:
            return 8, 4, 16, 4
        return bm, 4, 32, 1
    if n < 1024 and k >= 4096:
        if narrow_8:
            return 8, 2, 16, 8
        return bm, 4, 32, 1
    if narrow_8:
        return 8, 4, 16, 1
    return bm, 4, 32, 1


def drafter_nax_q4_wins(
    m: int,
    k: int,
    n: int,
    *,
    dtype: Any = mx.bfloat16,
) -> bool:
    """Empirical Apple M5 Max fence for 4-bit g64/g32 block-drafter projections.

    Calibrated via zero-contention batched-CB sweeps (warm SLC + cold DRAM):
    - ``M <= 4``: scalar ``qmm4`` wins every drafter projection (incl. ``gu_mod``
      12288 and ``compact_head``) -> False (eliminates M=4 regression).
    - ``N >= 8192`` (``gu_mod`` 12288, ``compact_head`` 32K/64K): ``M >= 5``.
    - ``2048 <= N < 8192, K >= 6144`` (``down_proj`` 6144->2048, ``fc`` 10240->2048): ``M >= 6``.
    - ``512 <= N < 2048, K >= 2048`` (``kv`` 2048->512): ``M >= 7``.
    - ``2048 <= N < 8192, K < 6144`` (``qkv`` 2048->2560, ``o_proj`` 2048->2048): ``M >= 9``.
    """
    if m < 5 or m > MAX_NAX_ROWS or k < 64 or (k % 64) != 0:
        return False
    if dtype == mx.bfloat16:
        arch = nax_detect.gpu_architecture()
        if isinstance(arch, str) and not bf16_hardware_supported(arch):
            return False
    if n >= 8192:
        return True
    if n >= 2048:
        return m >= 6 if k >= 6144 else m >= 9
    if n >= 512 and k >= 2048:
        return m >= 7
    return False


def nax_q4_supported(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
    min_n: int | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
) -> bool:
    if not nax_verify_enabled():
        return False
    if int(bits) != 4 or int(group_size) not in SUPPORTED_GROUPS:
        return False
    if str(mode or "affine").lower() != "affine" or biases is None:
        return False
    if x.dtype not in SUPPORTED_DTYPES or scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False
    if x.dtype == mx.bfloat16:
        arch = nax_detect.gpu_architecture()
        if isinstance(arch, str) and not bf16_hardware_supported(arch):
            return False
    if x.ndim < 2 or weight.ndim != 2 or weight.dtype != mx.uint32:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    eff_min_rows = resolved_min_rows() if min_rows is None else int(min_rows)
    eff_max_rows = resolved_max_rows() if max_rows is None else int(max_rows)
    if rows < eff_min_rows or rows > eff_max_rows:
        return False
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    eff_min_n = resolved_min_n() if min_n is None else int(min_n)
    if k < 64 or (k % 64) != 0 or n < eff_min_n:
        return False
    if int(weight.shape[1]) != k // 8:
        return False
    return int(scales.shape[0]) == n and int(scales.shape[1]) == k // int(group_size)


def nax_q4_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    nontemporal_w: bool | None = None,
    tile_override: tuple[int, int, int] | None = None,
    k_spread: bool | None = None,
) -> mx.array:
    """Compute ``x @ dequant(weight).T`` via Metal 4 NAX device-A ``matmul2d``.

    Reads ``x`` directly from device memory (zero threadgroup ``x`` staging) and
    stages only per-simdgroup ``half`` weights with ``simdgroup_barrier``
    synchronization (zero ``threadgroup_barrier``). When ``nontemporal_w`` is
    ``None``, automatically enables nontemporal weight loads for wide vocabulary
    heads (``N >= 65536``) while keeping smaller drafter projections cached in
    SLC. When ``k_spread`` is ``None``, spreads K-start offsets for
    ``N < 131072`` (eliminating L2 ``x`` stampedes on drafter projections) while
    streaming sequentially on full vocabulary ``lm_head`` (``N >= 131072``) for
    DRAM row-buffer locality.
    """

    orig_lead = x.shape[:-1]
    k = int(x.shape[-1])
    m = 1
    for dim in orig_lead:
        m *= int(dim)
    n = int(weight.shape[0])
    x2 = x.reshape(m, k)
    bm, n_sgs, sg_n, split_k = _select_q4_tile(m, n, k)
    if tile_override is not None:
        n_sgs, sg_n, split_k = (int(tile_override[0]), int(tile_override[1]), int(tile_override[2]))
    eff_nt = resolve_q4_nontemporal(n, k, nontemporal_w=nontemporal_w)
    eff_spread = (n < 131072) if k_spread is None else bool(k_spread)
    gy = (m + bm - 1) // bm
    single_m_tile = gy == 1
    kern, bn, threads, out_dtype = _nax_q4_kernel(
        x2.dtype,
        int(group_size),
        bm,
        n_sgs,
        sg_n,
        split_k,
        nontemporal_w=eff_nt,
        k_spread=eff_spread,
        single_m_tile=single_m_tile,
    )
    gx = ((n + bn - 1) // bn) * threads
    osh = (split_k, m, n) if split_k > 1 else (m, n)
    raw = kern(
        inputs=[x2, weight, scales, biases],
        template=[("M", m), ("K", k), ("N", n)],
        grid=(gx, gy, split_k),
        threadgroup=(threads, 1, 1),
        output_shapes=[osh],
        output_dtypes=[out_dtype],
    )[0]
    if split_k > 1:
        total = m * n
        use_vec4 = (total % 4) == 0
        rkern = _nax_q4_reduce_kernel(x2.dtype, split_k, use_vec4)
        work = (total // 4) if use_vec4 else total
        rtgs = (work + _Q4_REDUCE_THREADS - 1) // _Q4_REDUCE_THREADS
        (out2,) = rkern(
            inputs=[raw],
            template=[("M", m), ("N", n)],
            grid=(rtgs * _Q4_REDUCE_THREADS, 1, 1),
            threadgroup=(_Q4_REDUCE_THREADS, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[x2.dtype],
        )
    else:
        out2 = raw
    return out2.reshape(*orig_lead, n)


# ---------------------------------------------------------------------------
# Opt-in Dynamic Per-Group INT8-Activation NAX Verify (W4A8 / W8A8, M=2..16)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _quantize_x_a8_verify_kernel(dtype: mx.Dtype, gs: int):
    is_bf16 = dtype == mx.bfloat16
    elems = gs // 32
    src = f"""
  const uint32_t g = threadgroup_position_in_grid.x;
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t ng = uint32_t(K) / {gs}u;
  if (row >= uint32_t(M) || g >= ng) return;

  const uint64_t base = uint64_t(row) * uint64_t(K) + uint64_t(g) * {gs}u + uint64_t(lane) * {elems}u;
  float vals[{elems}];
  float lmax = 0.0f;
  bool lnan = false;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    const float v = float(x[base + e]);
    vals[e] = v;
    if (isnan(v)) {{
      lnan = true;
    }} else {{
      lmax = max(lmax, fabs(v));
    }}
  }}
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);

  int32_t lsum = 0;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    int8_t q = int8_t(0);
    if (!any_nan && inv > 0.0f) {{
      q = int8_t(clamp(rint(vals[e] * inv), -127.0f, 127.0f));
    }}
    qa[base + e] = q;
    lsum += int32_t(q);
  }}
  const int32_t rsum = simd_sum(lsum);
  if (lane == 0u) {{
    const uint64_t s_off = uint64_t(row) * uint64_t(ng) + uint64_t(g);
    sa[s_off] = sc;
    ra[s_off] = rsum;
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    return mx.fast.metal_kernel(
        name=f"mtplx_nax_verify_quant_a8_{dt_tag}_g{gs}",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=64)
def _nax_a8_verify_kernel(
    dtype: mx.Dtype,
    bits: int,
    gs: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
):
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    w_passes = sg_n // 16
    is_bf16 = dtype == mx.bfloat16
    out_t = "bfloat" if is_bf16 else "half"
    zw = 8 if bits == 4 else 128

    if bits == 4:
        packed_k_expr = "uint32_t(K) / 8u"
        w_unpack = """
        const uint4 p = *(const device uint4*)(w + uint64_t(gn) * uint64_t(PACKED_K) + (k_sub >> 3u));
        const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
          const uint32_t word = ws[wi];
          wdst[wi * 8u + 0u] = int8_t(int32_t((word >> 0u) & 0xFu) - 8);
          wdst[wi * 8u + 1u] = int8_t(int32_t((word >> 4u) & 0xFu) - 8);
          wdst[wi * 8u + 2u] = int8_t(int32_t((word >> 8u) & 0xFu) - 8);
          wdst[wi * 8u + 3u] = int8_t(int32_t((word >> 12u) & 0xFu) - 8);
          wdst[wi * 8u + 4u] = int8_t(int32_t((word >> 16u) & 0xFu) - 8);
          wdst[wi * 8u + 5u] = int8_t(int32_t((word >> 20u) & 0xFu) - 8);
          wdst[wi * 8u + 6u] = int8_t(int32_t((word >> 24u) & 0xFu) - 8);
          wdst[wi * 8u + 7u] = int8_t(int32_t((word >> 28u) & 0xFu) - 8);
        }"""
    else:
        packed_k_expr = "uint32_t(K) / 4u"
        # Unsigned uint8 [0..255] -> signed int8 [-128..127] via XOR 0x80;
        # compensated exactly by +128 * ra[m, g] in int32 before scale multiply.
        w_unpack = """
        const device uint4* wp = reinterpret_cast<const device uint4*>(
            w + uint64_t(gn) * uint64_t(PACKED_K) + (k_sub >> 2u));
        threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(wdst);
        wd4[0] = wp[0] ^ uint4(0x80808080u);
        wd4[1] = wp[1] ^ uint4(0x80808080u);"""

    w_loads = []
    for wp in range(w_passes):
        w_loads.append(f"""
    {{
      const uint32_t rl = {wp * 16}u + r_local;
      const uint32_t gn = n_tile + sg * {sg_n}u + rl;
      threadgroup int8_t* wdst = &tg.w[sg][rl * 64u + h_idx * 32u];
      if (gn < uint32_t(N)) {{
        const uint32_t k_sub = k0 + h_idx * 32u;
        {w_unpack}
      }} else {{
        threadgroup uint4* z4 = reinterpret_cast<threadgroup uint4*>(wdst);
        z4[0] = uint4(0u); z4[1] = uint4(0u);
      }}
    }}""")
    w_load_str = "\n".join(w_loads)

    if gs == 32:
        deq_step = f"""
    for (uint32_t half_k = 0u; half_k < 2u; ++half_k) {{
      const uint32_t g = (k0 + half_k * 32u) / 32u;
      if (tid < {bm}u) {{
        if (tid < m_valid) {{
          const uint64_t off = uint64_t(m_tile + tid) * uint64_t(NUM_GROUPS) + uint64_t(g);
          tg.sa[tid] = sa[off];
          tg.ra[tid] = ra[off];
        }} else {{
          tg.sa[tid] = 0.0f;
          tg.ra[tid] = 0;
        }}
      }}
      for (uint32_t rl = lane; rl < {sg_n}u; rl += 32u) {{
        const uint32_t gn = n_tile + sg * {sg_n}u + rl;
        if (gn < uint32_t(N)) {{
          const uint64_t woff = uint64_t(gn) * uint64_t(NUM_GROUPS) + uint64_t(g);
          tg.sw[sg][rl] = float(scales[woff]);
          tg.bw[sg][rl] = float(biases[woff]);
        }} else {{
          tg.sw[sg][rl] = 0.0f;
          tg.bw[sg][rl] = 0.0f;
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
        if (ct.is_valid_element(i)) ct[i] = 0;
      }}
      if (half_k == 0u) {{
        mm.run(sA_lo, sB_lo, ct);
      }} else {{
        mm.run(sA_hi, sB_hi, ct);
      }}
      #pragma unroll
      for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
        if (ct.is_valid_element(i)) {{
          const auto coord = ct.get_multidimensional_index(i);
          const uint32_t ln = uint32_t(coord[0]);
          const uint32_t lm = uint32_t(coord[1]);
          const float sav = tg.sa[lm];
          const int32_t rav = tg.ra[lm];
          if (isnan(sav)) {{
            acc[i] = sav;
          }} else {{
            const int32_t udot = ct[i] + {zw} * rav;
            acc[i] = fma(sav, fma(tg.sw[sg][ln], float(udot), tg.bw[sg][ln] * float(rav)), acc[i]);
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""
    elif gs == 64:
        deq_step = f"""
    {{
      const uint32_t g = k0 / 64u;
      if (tid < {bm}u) {{
        if (tid < m_valid) {{
          const uint64_t off = uint64_t(m_tile + tid) * uint64_t(NUM_GROUPS) + uint64_t(g);
          tg.sa[tid] = sa[off];
          tg.ra[tid] = ra[off];
        }} else {{
          tg.sa[tid] = 0.0f;
          tg.ra[tid] = 0;
        }}
      }}
      for (uint32_t rl = lane; rl < {sg_n}u; rl += 32u) {{
        const uint32_t gn = n_tile + sg * {sg_n}u + rl;
        if (gn < uint32_t(N)) {{
          const uint64_t woff = uint64_t(gn) * uint64_t(NUM_GROUPS) + uint64_t(g);
          tg.sw[sg][rl] = float(scales[woff]);
          tg.bw[sg][rl] = float(biases[woff]);
        }} else {{
          tg.sw[sg][rl] = 0.0f;
          tg.bw[sg][rl] = 0.0f;
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
        if (ct.is_valid_element(i)) ct[i] = 0;
      }}
      mm.run(sA_lo, sB_lo, ct);
      mm.run(sA_hi, sB_hi, ct);
      #pragma unroll
      for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
        if (ct.is_valid_element(i)) {{
          const auto coord = ct.get_multidimensional_index(i);
          const uint32_t ln = uint32_t(coord[0]);
          const uint32_t lm = uint32_t(coord[1]);
          const float sav = tg.sa[lm];
          const int32_t rav = tg.ra[lm];
          if (isnan(sav)) {{
            acc[i] = sav;
          }} else {{
            const int32_t udot = ct[i] + {zw} * rav;
            acc[i] = fma(sav, fma(tg.sw[sg][ln], float(udot), tg.bw[sg][ln] * float(rav)), acc[i]);
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""
    else:
        # gs == 128: accumulate two 64-wide K iterations before one FP32 dequantize.
        deq_step = f"""
    {{
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if ((k0 & 64u) == 0u) {{
        #pragma unroll
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
          if (ct.is_valid_element(i)) ct[i] = 0;
        }}
      }}
      mm.run(sA_lo, sB_lo, ct);
      mm.run(sA_hi, sB_hi, ct);
      if ((k0 & 64u) == 64u) {{
        const uint32_t g = k0 / 128u;
        if (tid < {bm}u) {{
          if (tid < m_valid) {{
            const uint64_t off = uint64_t(m_tile + tid) * uint64_t(NUM_GROUPS) + uint64_t(g);
            tg.sa[tid] = sa[off];
            tg.ra[tid] = ra[off];
          }} else {{
            tg.sa[tid] = 0.0f;
            tg.ra[tid] = 0;
          }}
        }}
        for (uint32_t rl = lane; rl < {sg_n}u; rl += 32u) {{
          const uint32_t gn = n_tile + sg * {sg_n}u + rl;
          if (gn < uint32_t(N)) {{
            const uint64_t woff = uint64_t(gn) * uint64_t(NUM_GROUPS) + uint64_t(g);
            tg.sw[sg][rl] = float(scales[woff]);
            tg.bw[sg][rl] = float(biases[woff]);
          }} else {{
            tg.sw[sg][rl] = 0.0f;
            tg.bw[sg][rl] = 0.0f;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
          if (ct.is_valid_element(i)) {{
            const auto coord = ct.get_multidimensional_index(i);
            const uint32_t ln = uint32_t(coord[0]);
            const uint32_t lm = uint32_t(coord[1]);
            const float sav = tg.sa[lm];
            const int32_t rav = tg.ra[lm];
            if (isnan(sav)) {{
              acc[i] = sav;
            }} else {{
              const int32_t udot = ct[i] + {zw} * rav;
              acc[i] = fma(sav, fma(tg.sw[sg][ln], float(udot), tg.bw[sg][ln] * float(rav)), acc[i]);
            }}
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""

    src = f"""
  constexpr uint32_t NUM_GROUPS = uint32_t(K) / {gs}u;
  constexpr uint32_t PACKED_K = {packed_k_expr};
  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * {bm}u;
  if (n_tile >= uint32_t(N) || m_tile >= uint32_t(M)) return;

  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t m_valid = min({bm}u, uint32_t(M) - m_tile);

  struct TgMem {{
    int8_t x[{bm * 64}];
    int8_t w[{n_sgs}][{sg_n * 64}];
    float sw[{n_sgs}][{sg_n}];
    float bw[{n_sgs}][{sg_n}];
    float sa[{bm}];
    int32_t ra[{bm}];
  }};
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA = tensor<threadgroup int8_t, extents<int, 64, {bm}>, tensor_inline>(&tg.x[0], extents<int, 64, {bm}>());
  auto tB = tensor<threadgroup int8_t, extents<int, 64, {sg_n}>, tensor_inline>(&tg.w[sg][0], extents<int, 64, {sg_n}>());
  auto sA_lo = tA.slice<32, {bm}>(0, 0);
  auto sA_hi = tA.slice<32, {bm}>(32, 0);
  auto sB_lo = tB.slice<32, {sg_n}>(0, 0);
  auto sB_hi = tB.slice<32, {sg_n}>(32, 0);
  auto ct = mm.get_destination_cooperative_tensor<decltype(sA_lo), decltype(sB_lo), int32_t>();

  float acc[32];
  #pragma unroll
  for (uint16_t i = 0; i < 32u; ++i) {{
    acc[i] = 0.0f;
  }}

  const uint32_t r_local = lane >> 1u;
  const uint32_t h_idx = lane & 1u;

  for (uint32_t k0 = 0u; k0 < uint32_t(K); k0 += 64u) {{
    for (uint32_t idx = tid * 16u; idx < {bm * 64}u; idx += {threads * 16}u) {{
      const uint32_t xr = idx >> 6u;
      const uint32_t xc = idx & 63u;
      threadgroup uint4* xd = reinterpret_cast<threadgroup uint4*>(&tg.x[idx]);
      if (xr < m_valid) {{
        *xd = *(const device uint4*)(qa + uint64_t(m_tile + xr) * uint64_t(K) + uint64_t(k0 + xc));
      }} else {{
        *xd = uint4(0u);
      }}
    }}
    {w_load_str}
    {deq_step}
  }}

  #pragma unroll
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = m_tile + uint32_t(coord[1]);
      if (gm < uint32_t(M) && gn < uint32_t(N)) {{
        out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {out_t}(acc[i]);
      }}
    }}
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    kern = mx.fast.metal_kernel(
        name=f"mtplx_nax_w{bits}a8_verify_{dt_tag}_g{gs}_bm{bm}_s{n_sgs}x{sg_n}",
        input_names=["qa", "sa", "ra", "w", "scales", "biases"],
        output_names=["out"],
        header=_v3_preamble(use_mpp=True, dtype=dtype),
        source=src,
        ensure_row_contiguous=True,
    )
    return kern, bn, threads


def nax_a8_verify_supported(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
    min_n: int | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
) -> bool:
    """Eligibility predicate for INT8-activation NAX verify (W4A8 / W8A8, M=2..16)."""
    if not nax_verify_enabled():
        return False
    b = int(bits)
    gs = int(group_size)
    if b not in SUPPORTED_A8_BITS or gs not in SUPPORTED_A8_GROUPS:
        return False
    if str(mode or "affine").lower() != "affine" or biases is None:
        return False
    if x.dtype not in SUPPORTED_DTYPES or scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False
    if x.dtype == mx.bfloat16:
        arch = nax_detect.gpu_architecture()
        if isinstance(arch, str) and not bf16_hardware_supported(arch):
            return False
    if x.ndim < 2 or weight.ndim != 2 or weight.dtype != mx.uint32:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    eff_min_rows = resolved_min_rows() if min_rows is None else int(min_rows)
    eff_max_rows = resolved_max_rows() if max_rows is None else int(max_rows)
    if rows < eff_min_rows or rows > eff_max_rows:
        return False
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    eff_min_n = resolved_min_n() if min_n is None else int(min_n)
    k_align = max(64, gs)
    if k < k_align or (k % k_align) != 0 or n < eff_min_n:
        return False
    if int(weight.shape[1]) != (k * b) // 32:
        return False
    return int(scales.shape[0]) == n and int(scales.shape[1]) == k // gs


def nax_a8_verify_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> mx.array:
    """Compute dynamic per-group INT8-activation NAX verify projection (W4A8 / W8A8)."""
    orig_lead = x.shape[:-1]
    k = int(x.shape[-1])
    m = 1
    for dim in orig_lead:
        m *= int(dim)
    n = int(weight.shape[0])
    gs = int(group_size)
    b = int(bits)
    x2 = x.reshape(m, k)
    ng = k // gs
    qkern = _quantize_x_a8_verify_kernel(x2.dtype, gs)
    qa, sa, ra = qkern(
        inputs=[x2],
        template=[("M", m), ("K", k)],
        grid=(ng * 32, m, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, k), (m, ng), (m, ng)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )
    bm, n_sgs, sg_n, _split_k = _select_q4_tile(m, n, k, allow_single_sg=False)
    kern, bn, threads = _nax_a8_verify_kernel(x2.dtype, b, gs, bm, n_sgs, sg_n)
    gx = ((n + bn - 1) // bn) * threads
    gy = (m + bm - 1) // bm
    (out2,) = kern(
        inputs=[qa, sa, ra, weight, scales, biases],
        template=[("M", m), ("K", k), ("N", n)],
        grid=(gx, gy, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x2.dtype],
    )
    return out2.reshape(*orig_lead, n)


# ---------------------------------------------------------------------------
# S-Mode 4-bit g64 Verify Shadow Pack Installer (strictly opt-in for S-Mode)
# ---------------------------------------------------------------------------


def _quantize_module_to_q4_pack(mod: Any, *, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array, int] | None:
    """Build a 4-bit g64 shadow ``(w4, s4, b4, gs)`` from an 8-bit QuantizedLinear / fused proj."""

    existing = getattr(mod, _SMODE_PACK_ATTR, None)
    if existing is not None:
        return existing
    if not hasattr(mod, "weight") or not hasattr(mod, "scales"):
        return None
    bits = int(getattr(mod, "bits", 0) or 0)
    gs = int(getattr(mod, "group_size", 0) or 0)
    mode = str(getattr(mod, "mode", "affine") or "affine").lower()
    if bits != 8 or gs not in (32, 64) or mode != "affine":
        return None
    w = mod.weight
    if not isinstance(w, mx.array) or w.ndim != 2:
        return None
    k = int(w.shape[1]) * 32 // bits
    if k < 64 or (k % int(group_size)) != 0:
        return None
    dense = mx.dequantize(
        w,
        mod.scales,
        getattr(mod, "biases", None),
        group_size=gs,
        bits=bits,
        mode=mode,
    )
    q_w, q_s, q_b = mx.quantize(dense, group_size=int(group_size), bits=4, mode="affine")
    mx.eval(q_w, q_s, q_b)
    del dense
    pack = (q_w, q_s, q_b, int(group_size))
    try:
        object.__setattr__(mod, _SMODE_PACK_ATTR, pack)
    except Exception:
        setattr(mod, _SMODE_PACK_ATTR, pack)
    return pack


def install_smode_q4_verify_packs(rt: Any, *, group_size: int = 64) -> dict[str, Any]:
    """Install verify-only 4-bit g64 shadow packs on 8-bit projections for S-Mode.

    Idempotent and strictly opt-in: NEVER called in Lossless mode. Original
    8-bit weights stay completely untouched for prefill, vision, and Lossless.
    Reuses the cached 4-bit draft LM head when present (zero duplicate RAM).
    """

    report = getattr(rt, _SMODE_INSTALLED_ATTR, None)
    if isinstance(report, dict):
        return report
    if not _env_enabled(ENV_SMODE_Q4_PACKS, default=True):
        return {"enabled": False, "installed": 0, "extra_bytes": 0}
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return {"enabled": False, "installed": 0, "extra_bytes": 0}

    model = getattr(rt, "model", rt)
    text = getattr(model, "language_model", model)
    inner = getattr(text, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return {"enabled": False, "installed": 0, "extra_bytes": 0}

    installed = 0
    extra_bytes = 0

    for layer in layers:
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            out_p = getattr(lin, "out_proj", None)
            if out_p is not None and getattr(out_p, _SMODE_PACK_ATTR, None) is None:
                pack = _quantize_module_to_q4_pack(out_p, group_size=group_size)
                if pack is not None:
                    installed += 1
                    extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            o_p = getattr(attn, "o_proj", None)
            if o_p is not None and getattr(o_p, _SMODE_PACK_ATTR, None) is None:
                pack = _quantize_module_to_q4_pack(o_p, group_size=group_size)
                if pack is not None:
                    installed += 1
                    extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
            qkv_f = getattr(attn, "qkv_fused", None)
            if qkv_f is not None:
                if getattr(qkv_f, _SMODE_PACK_ATTR, None) is None:
                    pack = _quantize_module_to_q4_pack(qkv_f, group_size=group_size)
                    if pack is not None:
                        installed += 1
                        extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
            else:
                q_p = getattr(attn, "q_proj", None)
                if q_p is not None and getattr(q_p, _SMODE_PACK_ATTR, None) is None:
                    pack = _quantize_module_to_q4_pack(q_p, group_size=group_size)
                    if pack is not None:
                        installed += 1
                        extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
        mlp = getattr(layer, "mlp", None)
        shared = getattr(mlp, "shared_expert", None) if mlp is not None else None
        if (
            shared is not None
            and hasattr(shared, "gu_weight")
            and hasattr(shared, "gu_scales")
            and hasattr(shared, "down_proj")
            and int(getattr(shared, "bits", 0) or 0) == 8
            and getattr(shared, _SMODE_SHARED_GU_ATTR, None) is None
        ):
            sh_gs = int(getattr(shared, "group_size", 64) or 64)
            sh_mode = str(getattr(shared, "mode", "affine") or "affine").lower()
            dn = shared.down_proj
            dn_bits = int(getattr(dn, "bits", 0) or 0)
            dn_gs = int(getattr(dn, "group_size", 64) or 64)
            dn_mode = str(getattr(dn, "mode", "affine") or "affine").lower()
            if sh_gs in (32, 64) and sh_mode == "affine" and dn_bits == 8 and dn_gs in (32, 64) and dn_mode == "affine":
                gu_dense = mx.dequantize(
                    shared.gu_weight,
                    shared.gu_scales,
                    getattr(shared, "gu_biases", None),
                    group_size=sh_gs,
                    bits=8,
                    mode=sh_mode,
                )
                dn_dense = mx.dequantize(
                    dn.weight,
                    dn.scales,
                    getattr(dn, "biases", None),
                    group_size=dn_gs,
                    bits=8,
                    mode=dn_mode,
                )
                gu_w4, gu_s4, gu_b4 = mx.quantize(
                    gu_dense, group_size=int(group_size), bits=4, mode="affine"
                )
                dn_w4, dn_s4, dn_b4 = mx.quantize(
                    dn_dense, group_size=int(group_size), bits=4, mode="affine"
                )
                mx.eval(gu_w4, gu_s4, gu_b4, dn_w4, dn_s4, dn_b4)
                del gu_dense, dn_dense
                gu_pack = (gu_w4, gu_s4, gu_b4, int(group_size))
                dn_pack = (dn_w4, dn_s4, dn_b4, int(group_size))
                try:
                    object.__setattr__(shared, _SMODE_SHARED_GU_ATTR, gu_pack)
                    object.__setattr__(shared, _SMODE_SHARED_DOWN_ATTR, dn_pack)
                except Exception:
                    setattr(shared, _SMODE_SHARED_GU_ATTR, gu_pack)
                    setattr(shared, _SMODE_SHARED_DOWN_ATTR, dn_pack)
                installed += 2
                extra_bytes += int(
                    gu_w4.nbytes + gu_s4.nbytes + gu_b4.nbytes
                    + dn_w4.nbytes + dn_s4.nbytes + dn_b4.nbytes
                )

    # Reuse the 4-bit draft LM head copy if already cached on rt (0 extra RAM!).
    lm = getattr(text, "lm_head", None)
    if lm is not None and getattr(lm, _SMODE_PACK_ATTR, None) is None:
        draft_q4 = getattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, None)
        if (
            draft_q4 is not None
            and hasattr(draft_q4, "weight")
            and hasattr(draft_q4, "scales")
            and hasattr(draft_q4, "biases")
            and int(getattr(draft_q4, "bits", 0) or 0) == 4
        ):
            pack = (
                draft_q4.weight,
                draft_q4.scales,
                draft_q4.biases,
                int(getattr(draft_q4, "group_size", 64) or 64),
            )
            try:
                object.__setattr__(lm, _SMODE_PACK_ATTR, pack)
            except Exception:
                setattr(lm, _SMODE_PACK_ATTR, pack)
            installed += 1
        else:
            pack = _quantize_module_to_q4_pack(lm, group_size=group_size)
            if pack is not None:
                installed += 1
                extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)

    # Strictly inside opt-in S-Mode, bind 4-bit g64 hyper-connection verify
    # packs across ALL eligible Qwen4 trunks (including 2048-wide qwen4_moe /
    # 35B and 2560-wide qwen4_exp / Flash-Next, BF16 + FP16 siblings) unless
    # the operator explicitly disabled MTPLX_QWEN4_HC_VERIFY_Q4=0.
    hc_q4_modules = 0
    try:
        from mtplx.kernels.hc_verify_read_q4 import (
            bind_model_hc_q4,
            hc_verify_q4_smode_enabled,
        )

        if hc_verify_q4_smode_enabled():
            hc_rep = bind_model_hc_q4(model, group_size=int(group_size), force=True)
            hc_q4_modules = int(hc_rep.get("modules", 0) or 0)
            extra_bytes += int(hc_rep.get("bytes", 0) or 0)
    except Exception:
        hc_q4_modules = 0

    result = {
        "enabled": True,
        "installed": int(installed),
        "hc_q4_modules": int(hc_q4_modules),
        "extra_bytes": int(extra_bytes),
        "group_size": int(group_size),
    }
    try:
        object.__setattr__(rt, _SMODE_INSTALLED_ATTR, result)
    except Exception:
        setattr(rt, _SMODE_INSTALLED_ATTR, result)
    return result


def smode_verify_q4_linear(
    x: mx.array,
    pack: tuple[mx.array, mx.array, mx.array, int],
    *,
    min_n: int | None = None,
) -> mx.array:
    """Execute a 4-bit S-Mode verify shadow pack using the measured fastest kernel for ``M``.

    Preserves ``DEFAULT_MIN_N = 8192`` when ``min_n`` is omitted; pass an
    explicit ``min_n`` (for example ``2048``) to enable NAX Q4 on narrower
    projections such as ``out_proj`` / ``o_proj`` (2048) or ``in_proj_z`` (4096).
    """

    w4, s4, b4, gs = pack
    if nax_int8_verify_enabled() and nax_a8_verify_supported(
        x, w4, s4, b4, group_size=gs, bits=4, mode="affine", min_n=min_n
    ):
        return nax_a8_verify_matmul(x, w4, s4, b4, group_size=gs, bits=4)
    if nax_q4_supported(
        x, w4, s4, b4, group_size=gs, bits=4, mode="affine", min_n=min_n
    ):
        return nax_q4_matmul(x, w4, s4, b4, group_size=gs, nontemporal_w=True)
    return mx.quantized_matmul(
        x,
        w4,
        s4,
        b4,
        transpose=True,
        group_size=gs,
        bits=4,
        mode="affine",
    )


__all__ = [
    "DEFAULT_MIN_N",
    "ENV_NAX_INT8",
    "ENV_NAX_MAX_ROWS",
    "ENV_NAX_MIN_N",
    "ENV_NAX_MIN_ROWS",
    "ENV_NAX_NARROW_TILES",
    "ENV_NAX_VERIFY",
    "ENV_SMODE_Q4_PACKS",
    "MAX_NAX_ROWS",
    "MIN_NAX_ROWS",
    "SUPPORTED_A8_BITS",
    "SUPPORTED_A8_GROUPS",
    "bf16_hardware_supported",
    "drafter_nax_q4_wins",
    "install_smode_q4_verify_packs",
    "nax_a8_verify_matmul",
    "nax_a8_verify_supported",
    "nax_int8_verify_enabled",
    "nax_narrow_tile_available",
    "nax_q4_matmul",
    "nax_q4_supported",
    "nax_verify_enabled",
    "resolved_max_rows",
    "resolved_min_n",
    "resolved_min_rows",
    "smode_nax_verify_active",
    "smode_nax_verify_scope",
    "smode_verify_q4_linear",
]
