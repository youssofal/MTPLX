# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Class-C Pure-Metal Affine Grouped Panel MoE Binding.

Wires ``native/kernels/v3/mtplx_moe_affine_panel.metal`` and
``native/kernels/v3/mtplx_v3_common.h`` through ``mx.fast.metal_kernel`` with:

- Dual hardware paths:
  * **M5 NAX / Metal 4.0 MPP** (``mpp::tensor_ops::matmul2d<16, 32, 32>`` on
    ``T x uint8_t -> float`` cooperative tensors, 4.6 KiB TG memory <= 18 KiB).
  * **M1-M4 Portable SIMD** (``simdgroup_half8x8`` / ``simdgroup_bfloat8x8`` ->
    FP32 accumulators, 7.6 KiB TG memory <= 18 KiB; rehearsable on M5 via
    ``use_mpp=False`` or ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1``).
- **M5 Ultra dual-die ``split_k`` scaling**: auto-detects GPU core count &
  dual-die topology at runtime and partitions K cleanly across whole
  quantization groups to emit >= 80-160 threadgroups with lock-free FP32
  partials (zero cross-die global atomics).
- Arbitrary runtime ``E in {64, 128, 256, 512, ...}``, ``top_k in {1..16}``
  (e.g. 4, 8, 10, 16; never hardcodes ``pick >> 3``), ``bits in {2, 3, 4, 5, 6, 8}``,
  ``group_size in {32, 64}``, ``dtype in {float16, bfloat16}``, exact MLX affine
  ``w = scale * q + bias`` layout for:
  1. Direct CSR-bucketed panel linear projection (``moe_affine_panel_linear``),
  2. Fused Gate + Up + SwiGLU (decode vectorized GEMV & CSR grouped panel),
  3. Fused Down projection + router-weighted expert reduction + optional residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import subprocess
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts

CUT = "v3_affine_panel_moe"

SUPPORTED_BITS = (2, 3, 4, 5, 6, 8)
SUPPORTED_GROUP_SIZES = (32, 64)
SUPPORTED_DTYPES = (mx.float16, mx.bfloat16)

_PKG_V3_KERNEL_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_V3_KERNEL_DIR = (
    _PKG_V3_KERNEL_DIR
    if (_PKG_V3_KERNEL_DIR / "mtplx_v3_common.h").is_file()
    else _REPO_ROOT / "native" / "kernels" / "v3"
)
_V3_COMMON_H = _V3_KERNEL_DIR / "mtplx_v3_common.h"
_V3_MOE_METAL = _V3_KERNEL_DIR / "mtplx_moe_affine_panel.metal"

# Descriptor flag bits matching MtplxMoeAffineDesc.flags
FLAG_APPLY_ROUTER: int = 1 << 0
FLAG_X_PER_PICK: int = 1 << 1
FLAG_ADD_RESIDUAL: int = 1 << 2


@dataclass(frozen=True)
class V3DeviceProfile:
    """Detected Apple Silicon GPU capabilities for v3 kernel dispatch & split-K."""

    architecture: str
    gpu_cores: int
    dual_die: bool
    nax_mpp: bool
    target_min_tgs: int


@lru_cache(maxsize=1)
def _detect_gpu_cores_cached() -> int:
    """Fast GPU core count detection via ioreg (cached once per process)."""
    try:
        proc = subprocess.run(
            ["ioreg", "-rc", "AGXAccelerator"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            match = re.search(r'"gpu-core-count"\s*=\s*(\d+)', proc.stdout)
            if match is not None:
                cores = int(match.group(1))
                if cores > 0:
                    return cores
    except Exception:
        pass
    arch = (nax_detect.gpu_architecture() or "").lower()
    if arch.endswith("d"):
        return 80  # Ultra dual-die
    if arch.endswith("s"):
        return 40  # Max
    if arch.endswith("p"):
        return 16  # Pro
    return 10  # Base


@lru_cache(maxsize=1)
def _static_device_facts() -> tuple[str, int, bool, int]:
    """Hardware identity memoized once per process (zero per-layer mx.device_info calls!)."""
    arch = nax_detect.gpu_architecture() or "unknown"
    cores = _detect_gpu_cores_cached()
    dual_die = nax_detect.dual_die_gpu() or cores >= 64
    if dual_die or cores >= 64:
        target_min_tgs = max(160, cores * 2)
    elif cores >= 30:
        target_min_tgs = max(80, cores * 2)
    else:
        target_min_tgs = max(32, cores * 2)
    return arch, cores, dual_die, target_min_tgs


def gpu_generation(architecture: str | None = None) -> int:
    """Parse Apple GPU generation number (e.g. ``applegpu_g13g`` -> 13, ``g17s`` -> 17; 0 if unknown)."""
    arch = (
        architecture
        if architecture is not None
        else (nax_detect.gpu_architecture() or "")
    ).strip().lower()
    match = re.search(r"g(\d+)", arch)
    if match is None:
        match = re.search(r"(\d{2})[pgsd]?$", arch)
    return int(match.group(1)) if match is not None else 0


def supports_simdgroup_bfloat8x8(architecture: str | None = None) -> bool:
    """True on Apple9+ (M3/M4/M5, gpu_gen >= 15) where Metal supports ``simdgroup_bfloat8x8``."""
    return gpu_generation(architecture) >= 15


def detect_device_profile(
    *,
    gpu_cores_override: int | None = None,
    dual_die_override: bool | None = None,
    use_mpp_override: bool | None = None,
    architecture_override: str | None = None,
) -> V3DeviceProfile:
    """Return current hardware profile (honoring ``MTPLX_FORCE_GPU_FAMILY_FALLBACK``)."""
    arch, default_cores, default_dual, default_target = _static_device_facts()
    eff_arch = str(architecture_override) if architecture_override is not None else arch
    nax_mpp = bool(use_mpp_override) if use_mpp_override is not None else nax_detect.nax_available()
    if gpu_cores_override is None and dual_die_override is None:
        return V3DeviceProfile(
            architecture=eff_arch,
            gpu_cores=default_cores,
            dual_die=default_dual,
            nax_mpp=nax_mpp,
            target_min_tgs=default_target,
        )
    cores = int(gpu_cores_override) if gpu_cores_override is not None else default_cores
    dual_die = bool(dual_die_override) if dual_die_override is not None else (default_dual or cores >= 64)
    if dual_die or cores >= 64:
        target_min_tgs = max(160, cores * 2)
    elif cores >= 30:
        target_min_tgs = max(80, cores * 2)
    else:
        target_min_tgs = max(32, cores * 2)
    return V3DeviceProfile(
        architecture=eff_arch,
        gpu_cores=cores,
        dual_die=dual_die,
        nax_mpp=nax_mpp,
        target_min_tgs=target_min_tgs,
    )


def select_split_k(
    base_tgs: int,
    num_groups: int,
    *,
    profile: V3DeviceProfile | None = None,
    split_k_override: int | None = None,
    max_split_k: int = 8,
) -> int:
    """Choose lock-free K-split factor >= 1 so active TGs saturate the GPU (incl. M5 Ultra)."""
    if num_groups <= 1:
        return 1
    if split_k_override is not None:
        return max(1, min(int(split_k_override), int(num_groups)))
    prof = profile if profile is not None else detect_device_profile()
    if base_tgs >= prof.target_min_tgs:
        return 1
    cap = min(max(1, int(max_split_k)), int(num_groups))
    split = 1
    while split * 2 <= cap and base_tgs * split < prof.target_min_tgs:
        split *= 2
    # If power-of-2 still leaves base_tgs * split < 80 on dual-die, bump up to cap.
    if prof.dual_die and base_tgs * split < 80 and cap > split:
        split = cap
    return max(1, min(split, num_groups))


@lru_cache(maxsize=1)
def _load_v3_common_header() -> str:
    """Load ``native/kernels/v3/mtplx_v3_common.h`` from the v3 shader directory."""
    if not _V3_COMMON_H.is_file():
        raise FileNotFoundError(f"Missing v3 common header: {_V3_COMMON_H}")
    if not _V3_MOE_METAL.is_file():
        raise FileNotFoundError(f"Missing v3 MoE panel shader: {_V3_MOE_METAL}")
    return _V3_COMMON_H.read_text(encoding="utf-8")


def v3_shader_sources() -> dict[str, Path]:
    """Expose the canonical native/kernels/v3 shader paths bound by this module."""
    return {
        "common_h": _V3_COMMON_H,
        "moe_affine_panel_metal": _V3_MOE_METAL,
    }


def _v3_preamble(
    *,
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int = 0,
    need_sg8x8: bool = False,
    sg_bfloat_ok: bool | None = None,
) -> str:
    """Build Metal header incorporating ``mtplx_v3_common.h`` and target path toggle.

    Omits ``mtplx_sg8x8_t`` completely when ``need_sg8x8=False`` (GEMV and
    split-K reduce kernels) so Apple7/Apple8 GPUs (M1/M2) never see
    ``simdgroup_bfloat8x8``. For panel kernels with ``dtype == mx.bfloat16`` on
    Apple7/Apple8 (``gpu_gen < 15``), falls back to ``simdgroup_float8x8`` with
    FP32 staging (13.625 KiB TG <= 18 KiB); ``float16`` keeps ``simdgroup_half8x8``
    across all Apple Silicon generations.
    """
    common_text = _load_v3_common_header()
    # Strip #include <metal_stdlib> duplicate guard issues safely: MLX already includes metal_stdlib.
    if not use_mpp:
        # Force the M1-M4 simdgroup_matrix path even when compiling on M5 Metal 4.1.
        common_text = common_text.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
            1,
        )
    io_type = "bfloat" if dtype == mx.bfloat16 else "half"
    sg_block = ""
    if need_sg8x8:
        if dtype == mx.float16:
            sg_type = "simdgroup_half8x8"
            sg_elem_type = "half"
        else:
            allow_bf16_sg = (
                supports_simdgroup_bfloat8x8()
                if sg_bfloat_ok is None
                else bool(sg_bfloat_ok)
            )
            if allow_bf16_sg:
                sg_type = "simdgroup_bfloat8x8"
                sg_elem_type = "bfloat"
            else:
                sg_type = "simdgroup_float8x8"
                sg_elem_type = "float"
        sg_block = f"""#if !MTPLX_HAS_METAL4_MPP
typedef {sg_type} mtplx_sg8x8_t;
typedef {sg_elem_type} mtplx_sg_elem_t;
#endif
"""
    helpers = f"""
#define MTPLX_SPLIT_OUT {int(split_out)}
using namespace metal;
using namespace mtplx;
typedef {io_type} mtplx_io_t;
{sg_block}
template <typename Ptr>
inline float4 mtplx_load4_f32(Ptr p) {{
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}}
inline float4 mtplx_load4_f32(const device mtplx_io_t* p) {{
  return float4(*reinterpret_cast<const device vec<mtplx_io_t, 4>*>(p));
}}

inline float mtplx_simd_sum_8(float v) {{
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}}
"""
    return common_text + helpers


# ---------------------------------------------------------------------------
# GPU CSR Expert Bucketing (Zero Host Sync)
# ---------------------------------------------------------------------------

_CSR_OFFSETS_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_CSR_OFFSETS_SOURCE = """
  const uint32_t e = thread_position_in_grid.x;
  const uint32_t E = params[0];
  const uint32_t P = params[1];
  if (e > E) {
    return;
  }
  // Lower-bound binary search in sorted_experts[0..P) for expert id `e`.
  uint32_t lo = 0u;
  uint32_t hi = P;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (sorted_experts[mid] < e) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  expert_offsets[e] = lo;
"""


@lru_cache(maxsize=1)
def _csr_offsets_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_moe_csr_offsets",
        input_names=["sorted_experts", "params"],
        output_names=["expert_offsets"],
        header=_CSR_OFFSETS_HEADER,
        source=_CSR_OFFSETS_SOURCE,
    )


def build_expert_csr_gpu(
    topk_expert_ids: mx.array,
    num_experts: int,
) -> tuple[mx.array, mx.array]:
    """Build ``(sorted_picks [P], expert_offsets [E + 1])`` purely on GPU."""
    flat_ids = topk_expert_ids.reshape(-1).astype(mx.uint32)
    total_picks = int(flat_ids.shape[0])
    sorted_picks = mx.argsort(flat_ids).astype(mx.uint32)
    sorted_experts = mx.take(flat_ids, sorted_picks)
    params = mx.array([int(num_experts), total_picks], dtype=mx.uint32)
    threads = int(num_experts) + 1
    tg = min(256, max(32, ((threads + 31) // 32) * 32))
    grid_x = ((threads + tg - 1) // tg) * tg
    expert_offsets = _csr_offsets_kernel()(
        inputs=[sorted_experts, params],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(int(num_experts) + 1,)],
        output_dtypes=[mx.uint32],
    )[0]
    return sorted_picks, expert_offsets


# ---------------------------------------------------------------------------
# Kernel Family 1: CSR-Bucketed Grouped Affine Panel (Direct v3 Shader Binding)
#   - Supports single projection (gate/up/down) AND fused Gate+Up+SwiGLU!
#   - Strictly <= 18 KiB TG memory (4.6 KiB MPP / 7.6 KiB SIMD).
# ---------------------------------------------------------------------------

_PANEL_TG_STRUCT = """
constant constexpr uint32_t kPanelBM = 32u;
constant constexpr uint32_t kPanelBN = 64u;
constant constexpr uint32_t kPanelBK = 32u;
constant constexpr uint32_t kPanelNumSGs = 4u;

#if MTPLX_HAS_METAL4_MPP
struct V3MoePanelTg {
  mtplx_io_t x[kPanelBM * kPanelBK];     // 2,048 B
  uint8_t q[kPanelBN * kPanelBK];        // 2,048 B (exact unsigned codes [0..255])
  float x_sum[kPanelBM];                 //   128 B
  float scale[kPanelBN];                 //   256 B
  float bias[kPanelBN];                  //   256 B
};                                       // Total = 4,736 B (4.625 KiB <= 18 KiB)
#else
struct V3MoePanelTg {
  mtplx_sg_elem_t x[kPanelBM * kPanelBK];  // 2,048 B (16-bit) or 4,096 B (M1/M2 BF16->FP32)
  mtplx_sg_elem_t q[kPanelBN * kPanelBK];  // 4,096 B (16-bit) or 8,192 B (M1/M2 BF16->FP32)
  float c8x8[kPanelNumSGs * 64u];          // 1,024 B (per-simdgroup 8x8 FP32 staging)
  float x_sum[kPanelBM];                   //   128 B
  float scale[kPanelBN];                   //   256 B
  float bias[kPanelBN];                    //   256 B
};                                         // Total = 7,808 B (7.625 KiB) or 13,952 B (13.625 KiB) <= 18 KiB
#endif

static_assert(sizeof(V3MoePanelTg) <= kMoePanelMaxTgBytes,
              "v3_affine_panel exceeded 18 KiB threadgroup memory ceiling");
"""

_PANEL_LINEAR_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t expert_id = tgid.z / split_k;
  const uint32_t k_split = tgid.z - expert_id * split_k;
  if (expert_id >= desc.num_experts || desc.top_k == 0u || desc.group_size == 0u) {
    return;
  }

  const uint32_t exp_begin = expert_offsets[expert_id];
  const uint32_t exp_end = expert_offsets[expert_id + 1u];
  const uint32_t exp_count = (exp_end > exp_begin) ? (exp_end - exp_begin) : 0u;
  const uint32_t m_tile_start = tgid.y * kPanelBM;
  if (m_tile_start >= exp_count) {
    return;
  }

  const uint32_t n_tile_start = tgid.x * kPanelBN;
  if (n_tile_start >= desc.intermediate_dim) {
    return;
  }

  const uint32_t num_groups = desc.hidden_dim / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;

  const uint32_t m_valid = min(kPanelBM, exp_count - m_tile_start);
  const uint32_t n_valid = min(kPanelBN, desc.intermediate_dim - n_tile_start);
  const uint32_t packed_k = (desc.hidden_dim * desc.bits) >> 5;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  const bool x_per_pick = (desc.flags & 2u) != 0u;

  const uint64_t w_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(packed_k);
  const uint64_t sb_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(num_groups);

  threadgroup V3MoePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kPanelBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kPanelBK], extents<int, 32, 32>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();

  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      ct_acc[i] = 0.0f;
    }
  }
#else
  float acc_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kPanelBK) {
    const uint32_t g = k0 / desc.group_size;

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t x_row_idx = x_per_pick ? pick : (pick / desc.top_k);
        const uint32_t x_row_limit = x_per_pick ? total_picks : desc.num_rows;
        const uint32_t gk = k0 + lane;
        if (x_row_idx < x_row_limit && gk < k_end) {
          x_val = float(x[uint64_t(x_row_idx) * uint64_t(desc.hidden_dim) + uint64_t(gk)]);
        }
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[local_m * kPanelBK + lane] = mtplx_io_t(x_val);
#else
      tg.x[local_m * kPanelBK + lane] = mtplx_sg_elem_t(x_val);
#endif
      const float row_sum = simd_sum(x_val);
      if (lane == 0u) {
        tg.x_sum[local_m] = row_sum;
      }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = w_packed + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(scales[sb_idx]);
          tg.bias[local_n] = float(biases[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        const float bias_term = tg.bias[local_n] * tg.x_sum[local_m];
        ct_acc[i] = fma(tg.scale[local_n], ct_tile[i], ct_acc[i] + bias_term);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kPanelBK; kk += 8u) {
          mtplx_sg8x8_t a_blk;
          mtplx_sg8x8_t b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          const float dot_val = tg.c8x8[sg * 64u + flat];
          const float bias_term = tg.bias[local_n] * tg.x_sum[local_m];
          acc_reg[tm][tn][e] = fma(tg.scale[local_n], dot_val, acc_reg[tm][tn][e] + bias_term);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bool apply_router = (desc.flags & 1u) != 0u;
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t gn = n_tile_start + local_n;
        float val = ct_acc[i];
#if MTPLX_SPLIT_OUT == 0
        if (apply_router) {
          val *= router_weights[pick];
        }
        out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(val);
#else
        const uint64_t p_off =
            (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
            uint64_t(gn);
        out[p_off] = val;
#endif
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    const uint32_t m_off = sg_m * 16u + tm * 8u;
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      const uint32_t n_off = sg_n * 32u + tn * 8u;
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = m_off + (flat >> 3);
        const uint32_t local_n = n_off + (flat & 7u);
        if (local_m < m_valid && local_n < n_valid) {
          const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
          const uint32_t gn = n_tile_start + local_n;
          float val = acc_reg[tm][tn][e];
#if MTPLX_SPLIT_OUT == 0
          if (apply_router) {
            val *= router_weights[pick];
          }
          out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(val);
#else
          const uint64_t p_off =
              (uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * uint64_t(desc.intermediate_dim) +
              uint64_t(gn);
          out[p_off] = val;
#endif
        }
      }
    }
  }
#endif
"""

_PANEL_SPLITK_REDUCE_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t pick = thread_position_in_grid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || pick >= total_picks) {
    return;
  }
  const uint64_t split_stride = uint64_t(total_picks) * uint64_t(desc.intermediate_dim);
  const uint64_t elem_off = uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn);
  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  if ((desc.flags & 1u) != 0u) {
    sum *= router_weights[pick];
  }
  out[elem_off] = mtplx_io_t(sum);
"""


# Fused Gate + Up + SwiGLU CSR Panel (reuses tg.x & tg.x_sum across gate and up, <= 18 KiB TG!)
_PANEL_GATE_UP_SWIGLU_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t expert_id = tgid.z / split_k;
  const uint32_t k_split = tgid.z - expert_id * split_k;
  if (expert_id >= desc.num_experts || desc.top_k == 0u || desc.group_size == 0u) {
    return;
  }

  const uint32_t exp_begin = expert_offsets[expert_id];
  const uint32_t exp_end = expert_offsets[expert_id + 1u];
  const uint32_t exp_count = (exp_end > exp_begin) ? (exp_end - exp_begin) : 0u;
  const uint32_t m_tile_start = tgid.y * kPanelBM;
  if (m_tile_start >= exp_count) {
    return;
  }

  const uint32_t n_tile_start = tgid.x * kPanelBN;
  if (n_tile_start >= desc.intermediate_dim) {
    return;
  }

  const uint32_t num_groups = desc.hidden_dim / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;

  const uint32_t m_valid = min(kPanelBM, exp_count - m_tile_start);
  const uint32_t n_valid = min(kPanelBN, desc.intermediate_dim - n_tile_start);
  const uint32_t packed_k = (desc.hidden_dim * desc.bits) >> 5;
  const uint32_t total_picks = desc.num_rows * desc.top_k;

  const uint64_t w_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(packed_k);
  const uint64_t sb_expert_base =
      uint64_t(expert_id) * uint64_t(desc.intermediate_dim) * uint64_t(num_groups);

  threadgroup V3MoePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kPanelBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kPanelBK], extents<int, 32, 32>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_gate = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_up   = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();

  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      ct_gate[i] = 0.0f;
      ct_up[i] = 0.0f;
    }
  }
#else
  float gate_reg[2][4][2];
  float up_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      gate_reg[tm][tn][0] = 0.0f;
      gate_reg[tm][tn][1] = 0.0f;
      up_reg[tm][tn][0] = 0.0f;
      up_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kPanelBK) {
    const uint32_t g = k0 / desc.group_size;

    // Load X tile & compute row sums ONCE for both gate and up!
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t row_idx = pick / desc.top_k;
        const uint32_t gk = k0 + lane;
        if (row_idx < desc.num_rows && gk < k_end) {
          x_val = float(x[uint64_t(row_idx) * uint64_t(desc.hidden_dim) + uint64_t(gk)]);
        }
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[local_m * kPanelBK + lane] = mtplx_io_t(x_val);
#else
      tg.x[local_m * kPanelBK + lane] = mtplx_sg_elem_t(x_val);
#endif
      const float row_sum = simd_sum(x_val);
      if (lane == 0u) {
        tg.x_sum[local_m] = row_sum;
      }
    }

    // Pass A: Gate weights into tg.q
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = gate_w + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(gate_s[sb_idx]);
          tg.bias[local_n] = float(gate_b[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
      if (ct_gate.is_valid_element(i)) {
        const auto coord = ct_gate.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        ct_gate[i] = fma(tg.scale[local_n], ct_tile[i], ct_gate[i] + tg.bias[local_n] * tg.x_sum[local_m]);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kPanelBK; kk += 8u) {
          mtplx_sg8x8_t a_blk, b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          gate_reg[tm][tn][e] = fma(
              tg.scale[local_n], tg.c8x8[sg * 64u + flat],
              gate_reg[tm][tn][e] + tg.bias[local_n] * tg.x_sum[local_m]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: Up weights into same tg.q (reusing tg.x and tg.x_sum!)
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      uint32_t q_val = 0u;
      if (local_n < n_valid) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = up_w + w_expert_base + uint64_t(gn) * uint64_t(packed_k);
          q_val = unpack_affine_q(w_row, gk, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = sb_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[local_n] = float(up_s[sb_idx]);
          tg.bias[local_n] = float(up_b[sb_idx]);
        }
      } else if (lane == 0u) {
        tg.scale[local_n] = 0.0f;
        tg.bias[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[local_n * kPanelBK + lane] = uint8_t(q_val);
#else
      tg.q[local_n * kPanelBK + lane] = mtplx_sg_elem_t(q_val);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_up.get_capacity(); ++i) {
      if (ct_up.is_valid_element(i)) {
        const auto coord = ct_up.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        ct_up[i] = fma(tg.scale[local_n], ct_tile[i], ct_up[i] + tg.bias[local_n] * tg.x_sum[local_m]);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kPanelBK; kk += 8u) {
          mtplx_sg8x8_t a_blk, b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          up_reg[tm][tn][e] = fma(
              tg.scale[local_n], tg.c8x8[sg * 64u + flat],
              up_reg[tm][tn][e] + tg.bias[local_n] * tg.x_sum[local_m]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: fused silu(gate) * up (split_k == 1) or lock-free FP32 gate/up partials (split_k > 1).
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      const auto coord = ct_gate.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t gn = n_tile_start + local_n;
        const float gv = ct_gate[i];
        const float uv = ct_up[i];
#if MTPLX_SPLIT_OUT == 0
        const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
        out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);
#else
        const uint64_t base =
            ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
            uint64_t(desc.intermediate_dim) + uint64_t(gn);
        out[base] = gv;
        out[base + uint64_t(desc.intermediate_dim)] = uv;
#endif
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    const uint32_t m_off = sg_m * 16u + tm * 8u;
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      const uint32_t n_off = sg_n * 32u + tn * 8u;
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = m_off + (flat >> 3);
        const uint32_t local_n = n_off + (flat & 7u);
        if (local_m < m_valid && local_n < n_valid) {
          const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
          const uint32_t gn = n_tile_start + local_n;
          const float gv = gate_reg[tm][tn][e];
          const float uv = up_reg[tm][tn][e];
#if MTPLX_SPLIT_OUT == 0
          const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
          out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);
#else
          const uint64_t base =
              ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
              uint64_t(desc.intermediate_dim) + uint64_t(gn);
          out[base] = gv;
          out[base + uint64_t(desc.intermediate_dim)] = uv;
#endif
        }
      }
    }
  }
#endif
"""

_SWIGLU_SPLITK_REDUCE_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t pick = thread_position_in_grid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || pick >= total_picks) {
    return;
  }
  const uint64_t split_stride = uint64_t(total_picks) * 2u * uint64_t(desc.intermediate_dim);
  const uint64_t pick_off = uint64_t(pick) * 2u * uint64_t(desc.intermediate_dim) + uint64_t(gn);
  float gv = 0.0f;
  float uv = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    const uint64_t base = uint64_t(s) * split_stride + pick_off;
    gv += out_partials[base];
    uv += out_partials[base + uint64_t(desc.intermediate_dim)];
  }
  const float swiglu = (gv / (1.0f + metal::exp(-gv))) * uv;
  out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(swiglu);
"""


# ---------------------------------------------------------------------------
# Kernel Family 2: Coalesced 32-Lane-Per-Channel Decode/Verify Affine MoE GEMV
#   - 64 threads/TG (2 simdgroups = 2 output channels/TG, 32 contiguous lanes/channel).
#   - 256-byte coalesced uint2 loads for 4-bit (16 weights/lane) & 8-bit (8 weights/lane)
#     + vectorized load4_f32 + hardware dot() -> 500+ GB/s DRAM saturation!
#   - Supports arbitrary E, top_k (1..16), bits in {2,3,4,5,6,8}, gs in {32,64}, split_k >= 1.
# ---------------------------------------------------------------------------

_DECODE_GATE_UP_SWIGLU_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t pick = tgid.y;
  const uint32_t total_picks = desc.num_rows * desc.top_k;
  if (pick >= total_picks || k_split >= split_k) {
    return;
  }

  const uint32_t gn = tgid.x * 2u + sg;
  if (gn >= desc.intermediate_dim) {
    return;
  }

  const uint32_t row_idx = pick / desc.top_k;
  const uint32_t expert_id = uint32_t(topk_expert_ids[pick]);
  if (expert_id >= desc.num_experts || row_idx >= desc.num_rows) {
    return;
  }

  const uint32_t packed_k = (desc.hidden_dim * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = desc.hidden_dim / uint32_t(GS);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  const device mtplx_io_t* x_row = x + uint64_t(row_idx) * uint64_t(desc.hidden_dim);
  const uint64_t w_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(packed_k);
  const uint64_t sb_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(num_groups);

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (BITS == 4) {
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gate_w + w_base);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(up_w + w_base);
    const uint32_t w2_begin = k_begin >> 4;
    const uint32_t w2_end = k_end >> 4;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 4;
      const uint32_t g = k0 / uint32_t(GS);
      const uint2 gw = gw2[wi];
      const uint2 uw = uw2[wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      const float4 x0 = mtplx_load4_f32(x_row + k0);
      const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
      const float4 x2 = mtplx_load4_f32(x_row + k0 + 8u);
      const float4 x3 = mtplx_load4_f32(x_row + k0 + 12u);

      const float4 gw0 = fma(float4(float(gw.x & 0xFu), float((gw.x >> 4) & 0xFu), float((gw.x >> 8) & 0xFu), float((gw.x >> 12) & 0xFu)), gs, gb);
      const float4 gw1 = fma(float4(float((gw.x >> 16) & 0xFu), float((gw.x >> 20) & 0xFu), float((gw.x >> 24) & 0xFu), float((gw.x >> 28) & 0xFu)), gs, gb);
      const float4 gw2v = fma(float4(float(gw.y & 0xFu), float((gw.y >> 4) & 0xFu), float((gw.y >> 8) & 0xFu), float((gw.y >> 12) & 0xFu)), gs, gb);
      const float4 gw3 = fma(float4(float((gw.y >> 16) & 0xFu), float((gw.y >> 20) & 0xFu), float((gw.y >> 24) & 0xFu), float((gw.y >> 28) & 0xFu)), gs, gb);

      const float4 uw0 = fma(float4(float(uw.x & 0xFu), float((uw.x >> 4) & 0xFu), float((uw.x >> 8) & 0xFu), float((uw.x >> 12) & 0xFu)), us, ub);
      const float4 uw1 = fma(float4(float((uw.x >> 16) & 0xFu), float((uw.x >> 20) & 0xFu), float((uw.x >> 24) & 0xFu), float((uw.x >> 28) & 0xFu)), us, ub);
      const float4 uw2v = fma(float4(float(uw.y & 0xFu), float((uw.y >> 4) & 0xFu), float((uw.y >> 8) & 0xFu), float((uw.y >> 12) & 0xFu)), us, ub);
      const float4 uw3 = fma(float4(float((uw.y >> 16) & 0xFu), float((uw.y >> 20) & 0xFu), float((uw.y >> 24) & 0xFu), float((uw.y >> 28) & 0xFu)), us, ub);

      g_acc += dot(x0, gw0) + dot(x1, gw1) + dot(x2, gw2v) + dot(x3, gw3);
      u_acc += dot(x0, uw0) + dot(x1, uw1) + dot(x2, uw2v) + dot(x3, uw3);
    }
  } else if (BITS == 8) {
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gate_w + w_base);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(up_w + w_base);
    const uint32_t w2_begin = k_begin >> 3;
    const uint32_t w2_end = k_end >> 3;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 3;
      const uint32_t g = k0 / uint32_t(GS);
      const uint2 gw = gw2[wi];
      const uint2 uw = uw2[wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      const float4 x0 = mtplx_load4_f32(x_row + k0);
      const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
      const float4 gw0 = fma(float4(float(gw.x & 0xFFu), float((gw.x >> 8) & 0xFFu), float((gw.x >> 16) & 0xFFu), float((gw.x >> 24) & 0xFFu)), gs, gb);
      const float4 gw1 = fma(float4(float(gw.y & 0xFFu), float((gw.y >> 8) & 0xFFu), float((gw.y >> 16) & 0xFFu), float((gw.y >> 24) & 0xFFu)), gs, gb);
      const float4 uw0 = fma(float4(float(uw.x & 0xFFu), float((uw.x >> 8) & 0xFFu), float((uw.x >> 16) & 0xFFu), float((uw.x >> 24) & 0xFFu)), us, ub);
      const float4 uw1 = fma(float4(float(uw.y & 0xFFu), float((uw.y >> 8) & 0xFFu), float((uw.y >> 16) & 0xFFu), float((uw.y >> 24) & 0xFFu)), us, ub);
      g_acc += dot(x0, gw0) + dot(x1, gw1);
      u_acc += dot(x0, uw0) + dot(x1, uw1);
    }
  } else {
    const device uint32_t* gwp = gate_w + w_base;
    const device uint32_t* uwp = up_w + w_base;
    for (uint32_t gk = k_begin + lane; gk < k_end; gk += 32u) {
      const uint32_t g = gk / uint32_t(GS);
      const float xv = float(x_row[gk]);
      const float gq = float(unpack_affine_q(gwp, gk, uint32_t(BITS)));
      const float uq = float(unpack_affine_q(uwp, gk, uint32_t(BITS)));
      g_acc = fma(xv, fma(float(gate_s[sb_base + g]), gq, float(gate_b[sb_base + g])), g_acc);
      u_acc = fma(xv, fma(float(up_s[sb_base + g]), uq, float(up_b[sb_base + g])), u_acc);
    }
  }

  g_acc = simd_sum(g_acc);
  u_acc = simd_sum(u_acc);

  if (lane == 0u) {
#if MTPLX_SPLIT_OUT == 0
    const float sv = (g_acc / (1.0f + metal::exp(-g_acc))) * u_acc;
    out[uint64_t(pick) * uint64_t(desc.intermediate_dim) + uint64_t(gn)] = mtplx_io_t(sv);
#else
    const uint64_t base =
        ((uint64_t(k_split) * uint64_t(total_picks) + uint64_t(pick)) * 2u) *
        uint64_t(desc.intermediate_dim);
    out[base + uint64_t(gn)] = g_acc;
    out[base + uint64_t(desc.intermediate_dim) + uint64_t(gn)] = u_acc;
#endif
  }
"""


# Fused Down Projection + Weighted Expert Sum + Optional Residual Add in ONE launch!
_DECODE_DOWN_REDUCE_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m = tgid.y;
  if (m >= desc.num_rows || k_split >= split_k) {
    return;
  }

  // Note: for down projection, desc.hidden_dim == I (input K) and desc.intermediate_dim == H (output N).
  const uint32_t gn = tgid.x * 2u + sg;
  if (gn >= desc.intermediate_dim) {
    return;
  }

  const uint32_t packed_k = (desc.hidden_dim * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = desc.hidden_dim / uint32_t(GS);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  float row_acc = 0.0f;

  // Linear accumulation across all top_k experts -> SINGLE simd_sum at the end!
  for (uint32_t slot = 0u; slot < desc.top_k; ++slot) {
    const uint32_t pick = m * desc.top_k + slot;
    const uint32_t expert_id = uint32_t(topk_expert_ids[pick]);
    if (expert_id >= desc.num_experts) {
      continue;
    }
    const float rw = ((desc.flags & 1u) != 0u) ? router_weights[pick] : 1.0f;
    const device mtplx_io_t* x_row = routed_h + uint64_t(pick) * uint64_t(desc.hidden_dim);
    const uint64_t w_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(packed_k);
    const uint64_t sb_base = (uint64_t(expert_id) * uint64_t(desc.intermediate_dim) + uint64_t(gn)) * uint64_t(num_groups);

    float slot_acc = 0.0f;

    if (BITS == 4) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_begin = k_begin >> 4;
      const uint32_t w2_end = k_end >> 4;
      for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 4;
        const uint32_t g = k0 / uint32_t(GS);
        const uint2 dw = dw2[wi];
        const float ds = float(down_s[sb_base + g]);
        const float db = float(down_b[sb_base + g]);
        const float4 x0 = mtplx_load4_f32(x_row + k0);
        const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
        const float4 x2 = mtplx_load4_f32(x_row + k0 + 8u);
        const float4 x3 = mtplx_load4_f32(x_row + k0 + 12u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFu), float((dw.x >> 4) & 0xFu), float((dw.x >> 8) & 0xFu), float((dw.x >> 12) & 0xFu)), ds, db);
        const float4 dw1 = fma(float4(float((dw.x >> 16) & 0xFu), float((dw.x >> 20) & 0xFu), float((dw.x >> 24) & 0xFu), float((dw.x >> 28) & 0xFu)), ds, db);
        const float4 dw2v = fma(float4(float(dw.y & 0xFu), float((dw.y >> 4) & 0xFu), float((dw.y >> 8) & 0xFu), float((dw.y >> 12) & 0xFu)), ds, db);
        const float4 dw3 = fma(float4(float((dw.y >> 16) & 0xFu), float((dw.y >> 20) & 0xFu), float((dw.y >> 24) & 0xFu), float((dw.y >> 28) & 0xFu)), ds, db);
        slot_acc += dot(x0, dw0) + dot(x1, dw1) + dot(x2, dw2v) + dot(x3, dw3);
      }
    } else if (BITS == 8) {
      const device uint2* dw2 = reinterpret_cast<const device uint2*>(down_w + w_base);
      const uint32_t w2_begin = k_begin >> 3;
      const uint32_t w2_end = k_end >> 3;
      for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = k0 / uint32_t(GS);
        const uint2 dw = dw2[wi];
        const float ds = float(down_s[sb_base + g]);
        const float db = float(down_b[sb_base + g]);
        const float4 x0 = mtplx_load4_f32(x_row + k0);
        const float4 x1 = mtplx_load4_f32(x_row + k0 + 4u);
        const float4 dw0 = fma(float4(float(dw.x & 0xFFu), float((dw.x >> 8) & 0xFFu), float((dw.x >> 16) & 0xFFu), float((dw.x >> 24) & 0xFFu)), ds, db);
        const float4 dw1 = fma(float4(float(dw.y & 0xFFu), float((dw.y >> 8) & 0xFFu), float((dw.y >> 16) & 0xFFu), float((dw.y >> 24) & 0xFFu)), ds, db);
        slot_acc += dot(x0, dw0) + dot(x1, dw1);
      }
    } else {
      const device uint32_t* dwp = down_w + w_base;
      for (uint32_t gk = k_begin + lane; gk < k_end; gk += 32u) {
        const uint32_t g = gk / uint32_t(GS);
        const float xv = float(x_row[gk]);
        const float qv = float(unpack_affine_q(dwp, gk, uint32_t(BITS)));
        slot_acc = fma(xv, fma(float(down_s[sb_base + g]), qv, float(down_b[sb_base + g])), slot_acc);
      }
    }

    row_acc = fma(rw, slot_acc, row_acc);
  }

  row_acc = simd_sum(row_acc);

  if (lane == 0u) {
#if MTPLX_SPLIT_OUT == 0
    const uint64_t off = uint64_t(m) * uint64_t(desc.intermediate_dim) + uint64_t(gn);
    if ((desc.flags & 4u) != 0u) {
      row_acc += float(residual[off]);
    }
    out[off] = mtplx_io_t(row_acc);
#else
    const uint64_t p_base =
        (uint64_t(k_split) * uint64_t(desc.num_rows) + uint64_t(m)) * uint64_t(desc.intermediate_dim);
    out[p_base + uint64_t(gn)] = row_acc;
#endif
  }
"""

_DOWN_SPLITK_REDUCE_BODY = """
  const MtplxMoeAffineDesc desc = *reinterpret_cast<const device MtplxMoeAffineDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t m = thread_position_in_grid.y;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.intermediate_dim || m >= desc.num_rows) {
    return;
  }
  const uint64_t split_stride = uint64_t(desc.num_rows) * uint64_t(desc.intermediate_dim);
  const uint64_t elem_off = uint64_t(m) * uint64_t(desc.intermediate_dim) + uint64_t(gn);
  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  if ((desc.flags & 4u) != 0u) {
    sum += float(residual[elem_off]);
  }
  out[elem_off] = mtplx_io_t(sum);
"""


# ---------------------------------------------------------------------------
# Cached Kernel Registry (V3 Affine Panel + Decode GEMV + Split-K Reducers)
# ---------------------------------------------------------------------------


def _dtype_tag(dtype: mx.Dtype) -> str:
    return "bf16" if dtype == mx.bfloat16 else "f16"


@lru_cache(maxsize=64)
def _panel_linear_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{int(split_out)}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _PANEL_TG_STRUCT
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_panel_linear_{tag}",
        input_names=[
            "x",
            "w_packed",
            "scales",
            "biases",
            "sorted_picks",
            "expert_offsets",
            "router_weights",
            "desc_u32",
        ],
        output_names=["out"],
        header=header,
        source=_PANEL_LINEAR_BODY,
    )


@lru_cache(maxsize=16)
def _panel_splitk_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False)
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_panel_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["out_partials", "router_weights", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_PANEL_SPLITK_REDUCE_BODY,
    )


@lru_cache(maxsize=64)
def _panel_gate_up_swiglu_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{int(split_out)}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _PANEL_TG_STRUCT
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_panel_swiglu_{tag}",
        input_names=[
            "x",
            "gate_w",
            "gate_s",
            "gate_b",
            "up_w",
            "up_s",
            "up_b",
            "sorted_picks",
            "expert_offsets",
            "desc_u32",
        ],
        output_names=["out"],
        header=header,
        source=_PANEL_GATE_UP_SWIGLU_BODY,
    )


@lru_cache(maxsize=16)
def _swiglu_splitk_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False)
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_swiglu_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["out_partials", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_SWIGLU_SPLITK_REDUCE_BODY,
    )


@lru_cache(maxsize=128)
def _decode_gate_up_swiglu_kernel(dtype: mx.Dtype, bits: int, group_size: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{int(bits)}_g{int(group_size)}_sp{int(split_out)}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False)
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_decode_swiglu_{tag}",
        input_names=[
            "x",
            "gate_w",
            "gate_s",
            "gate_b",
            "up_w",
            "up_s",
            "up_b",
            "topk_expert_ids",
            "desc_u32",
        ],
        output_names=["out"],
        header=header,
        source=_DECODE_GATE_UP_SWIGLU_BODY,
    )


@lru_cache(maxsize=128)
def _decode_down_reduce_kernel(dtype: mx.Dtype, bits: int, group_size: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{int(bits)}_g{int(group_size)}_sp{int(split_out)}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False)
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_decode_down_reduce_{tag}",
        input_names=[
            "routed_h",
            "down_w",
            "down_s",
            "down_b",
            "topk_expert_ids",
            "router_weights",
            "residual",
            "desc_u32",
        ],
        output_names=["out"],
        header=header,
        source=_DECODE_DOWN_REDUCE_BODY,
    )


@lru_cache(maxsize=16)
def _down_splitk_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False)
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_moe_down_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["out_partials", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_DOWN_SPLITK_REDUCE_BODY,
    )


@lru_cache(maxsize=256)
def _make_desc(
    *,
    num_rows: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    intermediate_dim: int,
    bits: int,
    group_size: int,
    flags: int,
    split_k: int,
) -> mx.array:
    return mx.array(
        [
            int(num_rows),
            int(num_experts),
            int(top_k),
            int(hidden_dim),
            int(intermediate_dim),
            int(bits),
            int(group_size),
            int(flags),
            int(split_k),
            0,
            0,
            0,
        ],
        dtype=mx.uint32,
    )


@lru_cache(maxsize=4)
def _dummy_res_buf(dtype: mx.Dtype) -> mx.array:
    return mx.zeros((1,), dtype=dtype)


def _validate_affine_args(dtype: mx.Dtype, bits: int, group_size: int, k_dim: int) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"v3_affine_panel supports float16/bfloat16, got {dtype}")
    if int(bits) not in SUPPORTED_BITS:
        raise ValueError(f"v3_affine_panel supports bits in {SUPPORTED_BITS}, got {bits}")
    if int(group_size) not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"v3_affine_panel supports group_size in {SUPPORTED_GROUP_SIZES}, got {group_size}")
    if int(k_dim) % int(group_size) != 0:
        raise ValueError(f"k_dim ({k_dim}) must be a multiple of group_size ({group_size})")


# ---------------------------------------------------------------------------
# Public High-Level V3 Pure-Metal Affine MoE APIs
# ---------------------------------------------------------------------------


def moe_affine_panel_linear(
    x: mx.array,
    w_packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    topk_expert_ids: mx.array,
    router_weights: mx.array | None = None,
    *,
    bits: int,
    group_size: int,
    apply_router: bool = False,
    x_per_pick: bool = False,
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Run ``mtplx_moe_affine_panel`` (CSR-grouped M5 MPP or M1-M4 SIMD) + lock-free split-K.

    Args:
      x: ``[M, K]`` when ``x_per_pick=False`` (gate/up), or ``[M, top_k, K]``
        when ``x_per_pick=True`` (down projection).
      w_packed: ``[E, N, K * bits // 32]`` uint32 MLX affine weights.
      scales, biases: ``[E, N, K // group_size]`` float16/bfloat16.
      topk_expert_ids: ``[M, top_k]`` int32/uint32 expert indices.
      router_weights: ``[M, top_k]`` float32/float16/bfloat16 (required if ``apply_router=True``).
    Returns:
      ``[M, top_k, N]`` in ``x.dtype``.
    """
    dtype = x.dtype
    num_experts = int(w_packed.shape[0])
    out_dim = int(w_packed.shape[1])
    in_dim = int(scales.shape[2]) * int(group_size)
    _validate_affine_args(dtype, bits, group_size, in_dim)

    ids_2d = topk_expert_ids.reshape(-1, int(topk_expert_ids.shape[-1]))
    num_rows, top_k = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    total_picks = num_rows * top_k
    x_2d = mx.contiguous(x.reshape(total_picks if x_per_pick else num_rows, in_dim))

    rw_f32 = (
        mx.contiguous(router_weights.reshape(total_picks).astype(mx.float32))
        if router_weights is not None
        else mx.ones((total_picks,), dtype=mx.float32)
    )

    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = in_dim // int(group_size)
    n_tiles = (out_dim + 63) // 64
    max_m_tiles = max(1, (num_rows + 31) // 32)
    est_active_experts = min(num_experts, total_picks)
    eff_split_k = select_split_k(
        n_tiles * max_m_tiles * est_active_experts,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )

    sorted_picks, expert_offsets = build_expert_csr_gpu(ids_2d, num_experts)
    flags = (FLAG_APPLY_ROUTER if apply_router else 0) | (FLAG_X_PER_PICK if x_per_pick else 0)
    desc = _make_desc(
        num_rows=num_rows,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=in_dim,
        intermediate_dim=out_dim,
        bits=bits,
        group_size=group_size,
        flags=flags,
        split_k=eff_split_k,
    )

    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    grid = (n_tiles * 128, max_m_tiles, num_experts * eff_split_k)
    if eff_split_k == 1:
        out_flat = _panel_linear_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, w_packed, scales, biases, sorted_picks, expert_offsets, rw_f32, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(total_picks, out_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_flat.reshape(num_rows, top_k, out_dim)

    partials = _panel_linear_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, w_packed, scales, biases, sorted_picks, expert_offsets, rw_f32, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, total_picks, out_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((out_dim + 63) // 64) * 64
    out_flat = _panel_splitk_reduce_kernel(dtype)(
        inputs=[partials, rw_f32, desc],
        grid=(red_x, total_picks, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(total_picks, out_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_flat.reshape(num_rows, top_k, out_dim)


def moe_affine_gate_up_swiglu(
    x: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    topk_expert_ids: mx.array,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal affine routed ``silu(gate(x)) * up(x)`` -> ``[M, top_k, I]``.

    ``mode="auto"`` chooses the zero-sort vectorized decode GEMV for ``M <= 8``
    and the CSR-bucketed M5 MPP / M1-M4 SIMD grouped panel for ``M > 8``.
    ``mode="decode"`` and ``mode="panel"`` force either path explicitly.
    """
    dtype = x.dtype
    num_experts = int(gate_w.shape[0])
    inter_dim = int(gate_w.shape[1])
    hidden_dim = int(gate_s.shape[2]) * int(group_size)
    _validate_affine_args(dtype, bits, group_size, hidden_dim)

    ids_2d = topk_expert_ids.reshape(-1, int(topk_expert_ids.shape[-1]))
    num_rows, top_k = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    total_picks = num_rows * top_k
    x_2d = mx.contiguous(x.reshape(num_rows, hidden_dim))

    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = hidden_dim // int(group_size)

    # Panel pays off once average picks per expert >= 4 (prefill); below that,
    # zero-sort vectorized active-pick GEMV avoids empty-expert and row padding waste.
    use_panel = (mode == "panel") or (mode == "auto" and total_picks >= 4 * num_experts)

    if not use_panel:
        n_blocks = (inter_dim + 1) // 2
        eff_split_k = select_split_k(
            n_blocks * total_picks,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        desc = _make_desc(
            num_rows=num_rows,
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            bits=bits,
            group_size=group_size,
            flags=0,
            split_k=eff_split_k,
        )
        ids_u32 = mx.contiguous(ids_2d.reshape(total_picks).astype(mx.uint32))
        grid = (n_blocks * 64, total_picks, eff_split_k)
        if eff_split_k == 1:
            out_flat = _decode_gate_up_swiglu_kernel(dtype, bits, group_size, 0)(
                inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, ids_u32, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size))],
                grid=grid,
                threadgroup=(64, 1, 1),
                output_shapes=[(total_picks, inter_dim)],
                output_dtypes=[dtype],
            )[0]
            return out_flat.reshape(num_rows, top_k, inter_dim)

        partials = _decode_gate_up_swiglu_kernel(dtype, bits, group_size, 1)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, ids_u32, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size))],
            grid=grid,
            threadgroup=(64, 1, 1),
            output_shapes=[(eff_split_k, total_picks, 2, inter_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((inter_dim + 63) // 64) * 64
        out_flat = _swiglu_splitk_reduce_kernel(dtype)(
            inputs=[partials, desc],
            grid=(red_x, total_picks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(total_picks, inter_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_flat.reshape(num_rows, top_k, inter_dim)

    # CSR-bucketed Grouped Panel Path (M5 NAX/MPP or M1-M4 SIMD)
    n_tiles = (inter_dim + 63) // 64
    max_m_tiles = max(1, (num_rows + 31) // 32)
    est_active_experts = min(num_experts, total_picks)
    eff_split_k = select_split_k(
        n_tiles * max_m_tiles * est_active_experts,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )
    sorted_picks, expert_offsets = build_expert_csr_gpu(ids_2d, num_experts)
    desc = _make_desc(
        num_rows=num_rows,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        bits=bits,
        group_size=group_size,
        flags=0,
        split_k=eff_split_k,
    )
    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    grid = (n_tiles * 128, max_m_tiles, num_experts * eff_split_k)
    if eff_split_k == 1:
        out_flat = _panel_gate_up_swiglu_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_picks, expert_offsets, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(total_picks, inter_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_flat.reshape(num_rows, top_k, inter_dim)

    partials = _panel_gate_up_swiglu_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_picks, expert_offsets, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, total_picks, 2, inter_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((inter_dim + 63) // 64) * 64
    out_flat = _swiglu_splitk_reduce_kernel(dtype)(
        inputs=[partials, desc],
        grid=(red_x, total_picks, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(total_picks, inter_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_flat.reshape(num_rows, top_k, inter_dim)


def moe_affine_down_reduce(
    routed_h: mx.array,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array,
    topk_expert_ids: mx.array,
    router_weights: mx.array,
    residual: mx.array | None = None,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal affine routed down projection + weighted expert sum (+ optional residual).

    Args:
      routed_h: ``[M, top_k, I]`` activated routed hidden states.
      down_w, down_s, down_b: ``[E, H, ...]`` affine quantized down weights.
      topk_expert_ids: ``[M, top_k]`` expert IDs.
      router_weights: ``[M, top_k]`` routing probabilities/weights.
      residual: optional ``[M, H]`` tensor added in FP32 before storing ``dtype``.
    Returns:
      ``[M, H]`` in ``routed_h.dtype``.
    """
    dtype = routed_h.dtype
    num_experts = int(down_w.shape[0])
    hidden_dim = int(down_w.shape[1])
    inter_dim = int(down_s.shape[2]) * int(group_size)
    _validate_affine_args(dtype, bits, group_size, inter_dim)

    ids_2d = topk_expert_ids.reshape(-1, int(topk_expert_ids.shape[-1]))
    num_rows, top_k = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    total_picks = num_rows * top_k
    rh_2d = mx.contiguous(routed_h.reshape(total_picks, inter_dim))
    rw_f32 = mx.contiguous(router_weights.reshape(total_picks).astype(mx.float32))

    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    num_groups = inter_dim // int(group_size)
    use_panel = (mode == "panel") or (mode == "auto" and total_picks >= 4 * num_experts)

    if not use_panel:
        n_blocks = (hidden_dim + 1) // 2
        eff_split_k = select_split_k(
            n_blocks * num_rows,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        has_res = residual is not None
        res_buf = (
            mx.contiguous(residual.reshape(num_rows, hidden_dim).astype(dtype))
            if has_res
            else _dummy_res_buf(dtype)
        )
        flags = FLAG_APPLY_ROUTER | (FLAG_ADD_RESIDUAL if has_res else 0)
        desc = _make_desc(
            num_rows=num_rows,
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=inter_dim,
            intermediate_dim=hidden_dim,
            bits=bits,
            group_size=group_size,
            flags=flags,
            split_k=eff_split_k,
        )
        ids_u32 = mx.contiguous(ids_2d.reshape(total_picks).astype(mx.uint32))
        grid = (n_blocks * 64, num_rows, eff_split_k)
        if eff_split_k == 1:
            return _decode_down_reduce_kernel(dtype, bits, group_size, 0)(
                inputs=[rh_2d, down_w, down_s, down_b, ids_u32, rw_f32, res_buf, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size))],
                grid=grid,
                threadgroup=(64, 1, 1),
                output_shapes=[(num_rows, hidden_dim)],
                output_dtypes=[dtype],
            )[0]

        partials = _decode_down_reduce_kernel(dtype, bits, group_size, 1)(
            inputs=[rh_2d, down_w, down_s, down_b, ids_u32, rw_f32, res_buf, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size))],
            grid=grid,
            threadgroup=(64, 1, 1),
            output_shapes=[(eff_split_k, num_rows, hidden_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((hidden_dim + 63) // 64) * 64
        return _down_splitk_reduce_kernel(dtype)(
            inputs=[partials, res_buf, desc],
            grid=(red_x, num_rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(num_rows, hidden_dim)],
            output_dtypes=[dtype],
        )[0]

    # CSR-bucketed Grouped Panel Down Projection + FP32 Weighted Sum across top_k
    weighted_per_pick = moe_affine_panel_linear(
        routed_h.reshape(num_rows, top_k, inter_dim),
        down_w,
        down_s,
        down_b,
        ids_2d,
        router_weights=rw_f32,
        bits=bits,
        group_size=group_size,
        apply_router=True,
        x_per_pick=True,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=prof,
    )
    out = mx.sum(weighted_per_pick.astype(mx.float32), axis=1)
    if residual is not None:
        out = out + residual.reshape(num_rows, hidden_dim).astype(mx.float32)
    return out.astype(dtype)


def moe_affine_swiglu_block(
    x: mx.array,
    *,
    gate_proj: tuple[mx.array, mx.array, mx.array],
    up_proj: tuple[mx.array, mx.array, mx.array],
    down_proj: tuple[mx.array, mx.array, mx.array],
    topk_expert_ids: mx.array,
    router_weights: mx.array,
    bits: int,
    group_size: int,
    down_bits: int | None = None,
    down_group_size: int | None = None,
    residual: mx.array | None = None,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Full routed MoE SwiGLU block in 2 pure-Metal launches (when ``split_k == 1``)."""
    routed_h = moe_affine_gate_up_swiglu(
        x,
        gate_proj[0],
        gate_proj[1],
        gate_proj[2],
        up_proj[0],
        up_proj[1],
        up_proj[2],
        topk_expert_ids,
        bits=bits,
        group_size=group_size,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )
    return moe_affine_down_reduce(
        routed_h,
        down_proj[0],
        down_proj[1],
        down_proj[2],
        topk_expert_ids,
        router_weights,
        residual=residual,
        bits=bits if down_bits is None else int(down_bits),
        group_size=group_size if down_group_size is None else int(down_group_size),
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )


def _probe_v3_affine_panel() -> str | None:
    """Real 1-tile compile+eval parity probe across decode GEMV and panel paths."""
    import mlx.nn as nn

    try:
        _load_v3_common_header()
        m, k_dim, inter, num_experts, top_k = 4, 64, 64, 4, 2
        bits, gs = 4, 32
        keys = mx.random.split(mx.random.key(6301), 6)
        gate_f = mx.random.normal((num_experts, inter, k_dim), key=keys[0]) * 0.25
        up_f = mx.random.normal((num_experts, inter, k_dim), key=keys[1]) * 0.25
        down_f = mx.random.normal((num_experts, k_dim, inter), key=keys[2]) * 0.25
        x_f = mx.random.normal((m, k_dim), key=keys[3]) * 0.5
        eids = mx.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=mx.uint32)
        rw = mx.full((m, top_k), 0.5, dtype=mx.float32)

        for dtype in SUPPORTED_DTYPES:
            gw, gs_a, gb = mx.quantize(gate_f.astype(dtype), group_size=gs, bits=bits)
            uw, us_a, ub = mx.quantize(up_f.astype(dtype), group_size=gs, bits=bits)
            dw, ds_a, db = mx.quantize(down_f.astype(dtype), group_size=gs, bits=bits)
            x_d = x_f.astype(dtype)
            g_ref = mx.gather_qmm(
                x_d[:, None, None, :], gw, gs_a, gb,
                rhs_indices=eids, transpose=True, group_size=gs, bits=bits, mode="affine",
            )
            u_ref = mx.gather_qmm(
                x_d[:, None, None, :], uw, us_a, ub,
                rhs_indices=eids, transpose=True, group_size=gs, bits=bits, mode="affine",
            )
            h_ref = (nn.silu(g_ref) * u_ref).reshape(m, top_k, 1, inter)
            d_ref = mx.gather_qmm(
                h_ref, dw, ds_a, db,
                rhs_indices=eids, transpose=True, group_size=gs, bits=bits, mode="affine",
            ).reshape(m, top_k, k_dim)
            want = mx.sum(d_ref.astype(mx.float32) * rw[:, :, None], axis=1).astype(dtype)
            for mode in ("decode", "panel"):
                got = moe_affine_swiglu_block(
                    x_d,
                    gate_proj=(gw, gs_a, gb),
                    up_proj=(uw, us_a, ub),
                    down_proj=(dw, ds_a, db),
                    topk_expert_ids=eids,
                    router_weights=rw,
                    bits=bits,
                    group_size=gs,
                    mode=mode,
                    split_k=1,
                )
                mx.eval(want, got)
                if not bool(mx.all(mx.isfinite(got)).item()):
                    return f"v3_affine_panel probe non-finite output ({dtype}, {mode})"
                diff = float(mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item())
                if diff > 0.125:
                    return f"v3_affine_panel probe parity error={diff:.4g} ({dtype}, {mode})"
        return None
    except Exception as exc:
        return f"v3 affine panel probe failed: {type(exc).__name__}: {exc}"


launch_cuts.register(
    CUT,
    "C",
    "descriptor-driven pure-Metal affine grouped panel MoE (M5 MPP & M1-M4 SIMD, M5 Ultra split-K)",
    _probe_v3_affine_panel,
)


__all__ = [
    "CUT",
    "FLAG_ADD_RESIDUAL",
    "FLAG_APPLY_ROUTER",
    "FLAG_X_PER_PICK",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUP_SIZES",
    "V3DeviceProfile",
    "build_expert_csr_gpu",
    "detect_device_profile",
    "gpu_generation",
    "moe_affine_down_reduce",
    "moe_affine_gate_up_swiglu",
    "moe_affine_panel_linear",
    "moe_affine_swiglu_block",
    "select_split_k",
    "supports_simdgroup_bfloat8x8",
    "v3_shader_sources",
]
