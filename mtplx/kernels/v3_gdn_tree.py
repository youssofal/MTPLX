# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal Single-Dispatch GDN Tree Verification & Exact Path Commit (Class C).

Wraps ``native/kernels/v3/mtplx_gdn_tree_step.metal`` directly for MLX/Metal GPU
execution across:
  - Linear speculative chains (``W = 1..16+``) and arbitrary branching trees
    (``parent_idx[W]`` with ``-1`` roots)
  - All GDN families (Qwen 4B, 9B, 27B, 35B-A3B, Flash-Next, Qwen4 Dense & MoE)
    with zero closed-set shape fences over arbitrary ``(B, Hv, Hk, Dv, Dk, W)``
  - Both ``silu`` and ``sigmoid`` output gates with one-centered GDN norm
    provenance
  - Lock-free ``split_k`` scaling for M5 Ultra dual-die (1.2 TB/s) saturation
    (zero cross-die global atomics) and M1-M4 ``simdgroup_float8x8`` SIMD path
  - Exact ``mtplx_gdn_commit_path`` advancing ``S_base`` strictly along
    ``accepted_row_ids`` with zero rejected-branch bleed
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from mtplx.nax_detect import dual_die_gpu, nax_available

__all__ = [
    "gdn_chain_parent_idx",
    "gdn_commit_path",
    "gdn_compute_decay_beta",
    "gdn_tree_step",
    "gdn_tree_supported",
    "gdn_tree_verify_gated",
    "reset_route_counters",
    "route_counters",
    "select_gdn_split_k",
]

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "mtplx_v3_common.h").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)

_ROUTE_COUNTERS: dict[str, int] = {
    "tree_step_single": 0,
    "tree_step_splitk": 0,
    "tree_step_mpp": 0,
    "tree_step_simd": 0,
    "commit_path": 0,
    "verify_gated_silu": 0,
    "verify_gated_sigmoid": 0,
    "capability_declined": 0,
}


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for V3 GDN tree kernels."""

    return dict(_ROUTE_COUNTERS)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""

    for key in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[key] = 0


def gdn_tree_supported(
    *,
    num_heads: int,
    num_k_heads: int,
    dv: int,
    dk: int,
    num_nodes: int = 1,
) -> bool:
    """Hardware-capability gate with zero closed-set shape fences."""

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    hv = int(num_heads)
    hk = int(num_k_heads)
    dv_i = int(dv)
    dk_i = int(dk)
    w_i = int(num_nodes)
    if hv <= 0 or hk <= 0 or dv_i <= 0 or dk_i <= 0 or w_i <= 0:
        return False
    if hv % hk != 0:
        return False
    # Native shader supports register fast path (Dk <= 256) and unbounded TG fallback (Dk <= 1024).
    if dk_i > 1024:
        return False
    return True


def select_gdn_split_k(
    batch_size: int,
    num_heads: int,
    dv: int,
    dk: int,
    num_nodes: int,
    *,
    split_k: Optional[int] = None,
) -> int:
    """Choose lock-free Dk split factor for M5 Ultra dual-die saturation."""

    max_chunks = max(1, (int(dk) + 31) // 32)
    if split_k is not None:
        s = int(split_k)
        if s < 1:
            raise ValueError(f"split_k must be >= 1, got {s}")
        return min(s, max_chunks)
    if not dual_die_gpu():
        return 1
    base_tgs = (
        int(batch_size)
        * int(num_heads)
        * ((int(num_nodes) + 15) // 16)
        * ((int(dv) + 31) // 32)
    )
    if base_tgs >= 160 or max_chunks <= 1:
        return 1
    needed = (160 + base_tgs - 1) // max(1, base_tgs)
    return min(max_chunks, max(1, min(needed, 4)))


def gdn_chain_parent_idx(num_nodes: int) -> mx.array:
    """Build standard chain parent_idx ``[-1, 0, 1, ..., W - 2]``."""

    w = int(num_nodes)
    if w <= 0:
        raise ValueError(f"num_nodes must be positive, got {w}")
    return mx.arange(-1, w - 1, dtype=mx.int32)


def gdn_compute_decay_beta(
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute exact GDN FP32 decay ``exp(-exp(A_log) * softplus(a + dt_bias))`` and ``sigmoid(b)``."""

    a_f32 = a.astype(mx.float32)
    dt_f32 = dt_bias.astype(mx.float32)
    a_log_f32 = A_log.astype(mx.float32)
    decay = mx.exp(-mx.exp(a_log_f32) * nn.softplus(a_f32 + dt_f32))
    beta = mx.sigmoid(b.astype(mx.float32))
    return decay, beta


def _strip_metal_attributes(signature_and_body: str) -> str:
    return re.sub(r"\s*\[\[\s*[^\]]+\s*\]\]", "", signature_and_body)


@lru_cache(maxsize=2)
def _build_gdn_header(force_simd: bool) -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    shader_path = _V3_SHADER_DIR / "mtplx_gdn_tree_step.metal"
    common_src = common_path.read_text(encoding="utf-8")
    shader_src = shader_path.read_text(encoding="utf-8")

    if force_simd:
        common_src = common_src.replace(
            "#define MTPLX_HAS_METAL4_MPP 1",
            "#define MTPLX_HAS_METAL4_MPP 0",
        )

    # Inline mtplx_v3_common.h in place of #include "mtplx_v3_common.h".
    shader_src = shader_src.replace('#include "mtplx_v3_common.h"', "")

    # Strip `using namespace metal; using namespace mtplx;` duplicates cleanly; keep once.
    # Extract everything before Kernel 3 (`mtplx_gdn_commit_path`), and adapt all 3 kernels
    # into inline helpers callable from mx.fast.metal_kernel bodies.
    split_marker = "// Kernel 3: Exact Accepted-Path GDN State Commit"
    idx = shader_src.find(split_marker)
    if idx < 0:
        raise RuntimeError(f"Expected commit_path section in {shader_path}")
    step_and_reduce_src = shader_src[:idx]

    # Adapt `mtplx_gdn_tree_step`:
    #   - kernel void -> template inline void ..._impl (accepts both `device`
    #     and `constant` read-only pointers that MLX 0.32+ emits for small inputs)
    #   - pass threadgroup GdnTreeTgStorage& tg from the kernel entry point
    #   - constant MtplxGdnTreeDesc& -> thread const MtplxGdnTreeDesc&
    #   - remove local `threadgroup GdnTreeTgStorage tg;` inside helper
    step_and_reduce_src = _strip_metal_attributes(step_and_reduce_src)
    step_and_reduce_src = re.sub(
        r"kernel void mtplx_gdn_tree_step\(\s*"
        r"const device float\* s_base,\s*"
        r"const device float\* q_buf,\s*"
        r"const device float\* k_buf,\s*"
        r"const device float\* v_buf,\s*"
        r"const device float\* decay_buf,\s*"
        r"const device float\* beta_buf,\s*"
        r"const device int32_t\* parent_idx,\s*"
        r"device float\* out_buf,\s*"
        r"device float\* out_partials,\s*"
        r"constant MtplxGdnTreeDesc& desc,",
        "template <typename PtrS, typename PtrQ, typename PtrK, typename PtrV, "
        "typename PtrDec, typename PtrBet, typename PtrPar>\n"
        "inline void mtplx_gdn_tree_step_impl(\n"
        "    threadgroup GdnTreeTgStorage& tg,\n"
        "    PtrS s_base,\n"
        "    PtrQ q_buf,\n"
        "    PtrK k_buf,\n"
        "    PtrV v_buf,\n"
        "    PtrDec decay_buf,\n"
        "    PtrBet beta_buf,\n"
        "    PtrPar parent_idx,\n"
        "    device float* out_buf,\n"
        "    device float* out_partials,\n"
        "    thread const MtplxGdnTreeDesc& desc,",
        step_and_reduce_src,
        count=1,
    )
    step_and_reduce_src = re.sub(
        r"kernel void mtplx_gdn_tree_reduce\(\s*"
        r"const device float\* out_partials,\s*"
        r"device float\* out_buf,\s*"
        r"constant MtplxGdnTreeDesc& desc,",
        "template <typename PtrPart>\n"
        "inline void mtplx_gdn_tree_reduce_impl(\n"
        "    PtrPart out_partials,\n"
        "    device float* out_buf,\n"
        "    thread const MtplxGdnTreeDesc& desc,",
        step_and_reduce_src,
        count=1,
    )
    step_and_reduce_src = step_and_reduce_src.replace(
        "  threadgroup GdnTreeTgStorage tg;\n",
        "",
        1,
    )

    # Pure-functional MLX adapter for mtplx_gdn_commit_path (reads s_base once,
    # writes s_out once; bit-identical copy when n_acc == 0). Mirrors lines
    # 436-564 of native/kernels/v3/mtplx_gdn_tree_step.metal line-for-line.
    commit_adapter = r"""
template <typename PtrS, typename PtrK, typename PtrV, typename PtrDec,
          typename PtrBet, typename PtrAcc, typename PtrNAcc>
inline void mtplx_gdn_commit_path_functional(
    PtrS s_base,
    PtrK k_buf,
    PtrV v_buf,
    PtrDec decay_buf,
    PtrBet beta_buf,
    PtrAcc accepted_row_ids,
    PtrNAcc n_accepted_buf,
    device float* s_out,
    thread const MtplxGdnTreeDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  if (head_flat >= total_heads || desc.num_heads == 0u || desc.num_k_heads == 0u) {
    return;
  }

  const uint32_t b = head_flat / desc.num_heads;
  const uint32_t hv = head_flat - b * desc.num_heads;
  const uint32_t hk = (hv * desc.num_k_heads) / desc.num_heads;
  const uint32_t v_idx = tgid.y * 4u + sg;
  if (v_idx >= desc.dv) {
    return;
  }

  const uint64_t s_row_off =
      (uint64_t(head_flat) * uint64_t(desc.dv) + uint64_t(v_idx)) * uint64_t(desc.dk);
  const uint32_t n_acc = n_accepted_buf[b];
  if (n_acc == 0u) {
    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      s_out[s_row_off + uint64_t(d)] = s_base[s_row_off + uint64_t(d)];
    }
    return;
  }

  const uint64_t k_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_k_heads) * uint64_t(desc.dk);
  const uint64_t v_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads) * uint64_t(desc.dv);
  const uint64_t gate_batch_off =
      uint64_t(b) * uint64_t(desc.num_nodes) * uint64_t(desc.num_heads);
  const uint64_t acc_id_off = uint64_t(b) * uint64_t(desc.max_accepted);

  if (desc.dk <= kGdnMaxRegChunks * 32u) {
    const uint32_t num_chunks = (desc.dk + 31u) >> 5;
    const bool contiguous_lanes = (desc.dk & 31u) == 0u;
    float s_reg[kGdnMaxRegChunks];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
      s_reg[c] = (d < desc.dk) ? s_base[s_row_off + uint64_t(d)] : 0.0f;
    }

    for (uint32_t step = 0u; step < n_acc; ++step) {
      const int32_t raw_node = accepted_row_ids[acc_id_off + uint64_t(step)];
      if (raw_node < 0 || uint32_t(raw_node) >= desc.num_nodes) {
        break;
      }
      const uint32_t node = uint32_t(raw_node);
      const uint64_t k_off =
          k_batch_off + (uint64_t(node) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
      const uint64_t g_off =
          gate_batch_off + uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv);
      const uint64_t v_off =
          v_batch_off + (uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
          uint64_t(v_idx);

      const float dec = decay_buf[g_off];
      const float bet = beta_buf[g_off];
      const float v_target = v_buf[v_off];

      float v_hat_lane = 0.0f;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
        if (d < desc.dk) {
          s_reg[c] = s_reg[c] * dec;
          v_hat_lane += s_reg[c] * k_buf[k_off + uint64_t(d)];
        }
      }
      const float v_hat = simd_sum(v_hat_lane);
      const float delta = (v_target - v_hat) * bet;

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
        if (d < desc.dk) {
          s_reg[c] = s_reg[c] + k_buf[k_off + uint64_t(d)] * delta;
        }
      }
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t d = contiguous_lanes ? (lane * num_chunks + c) : (c * 32u + lane);
      if (d < desc.dk) {
        s_out[s_row_off + uint64_t(d)] = s_reg[c];
      }
    }
    return;
  }

  // Unbounded Dk > 256 path: initialize s_out from s_base then replay in-place.
  for (uint32_t d = lane; d < desc.dk; d += 32u) {
    s_out[s_row_off + uint64_t(d)] = s_base[s_row_off + uint64_t(d)];
  }
  for (uint32_t step = 0u; step < n_acc; ++step) {
    const int32_t raw_node = accepted_row_ids[acc_id_off + uint64_t(step)];
    if (raw_node < 0 || uint32_t(raw_node) >= desc.num_nodes) {
      break;
    }
    const uint32_t node = uint32_t(raw_node);
    const uint64_t k_off =
        k_batch_off + (uint64_t(node) * uint64_t(desc.num_k_heads) + uint64_t(hk)) * uint64_t(desc.dk);
    const uint64_t g_off =
        gate_batch_off + uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv);
    const uint64_t v_off =
        v_batch_off + (uint64_t(node) * uint64_t(desc.num_heads) + uint64_t(hv)) * uint64_t(desc.dv) +
        uint64_t(v_idx);

    const float dec = decay_buf[g_off];
    const float bet = beta_buf[g_off];
    const float v_target = v_buf[v_off];

    float v_hat_lane = 0.0f;
    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      const float s_dec = s_out[s_row_off + uint64_t(d)] * dec;
      s_out[s_row_off + uint64_t(d)] = s_dec;
      v_hat_lane = fma(s_dec, k_buf[k_off + uint64_t(d)], v_hat_lane);
    }
    const float v_hat = simd_sum(v_hat_lane);
    const float delta = bet * (v_target - v_hat);

    for (uint32_t d = lane; d < desc.dk; d += 32u) {
      s_out[s_row_off + uint64_t(d)] =
          fma(delta, k_buf[k_off + uint64_t(d)], s_out[s_row_off + uint64_t(d)]);
    }
  }
}

template <typename PtrDesc>
inline MtplxGdnTreeDesc unpack_gdn_desc(PtrDesc d) {
  MtplxGdnTreeDesc desc;
  desc.batch_size = d[0];
  desc.num_heads = d[1];
  desc.num_k_heads = d[2];
  desc.dv = d[3];
  desc.dk = d[4];
  desc.num_nodes = d[5];
  desc.max_accepted = d[6];
  desc.flags = d[7];
  desc.split_k = d[8];
  desc._pad0 = 0u;
  desc._pad1 = 0u;
  desc._pad2 = 0u;
  return desc;
}
"""
    return common_src + "\n" + step_and_reduce_src + "\n" + commit_adapter


@lru_cache(maxsize=2)
def _step_single_kernel(force_simd: bool):
    tag = "simd" if force_simd else "mpp"
    source = r"""
  threadgroup GdnTreeTgStorage tg;
  const MtplxGdnTreeDesc desc = unpack_gdn_desc(desc_u32);
  const uint lid = thread_position_in_threadgroup.x;
  const uint sg = lid >> 5;
  const uint lane = lid & 31u;
  mtplx_gdn_tree_step_impl(
      tg,
      s_base,
      q_buf,
      k_buf,
      v_buf,
      decay_buf,
      beta_buf,
      parent_idx,
      out_buf,
      out_buf,
      desc,
      threadgroup_position_in_grid,
      lid,
      sg,
      lane);
"""
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_gdn_tree_step_single_{tag}",
        input_names=[
            "s_base",
            "q_buf",
            "k_buf",
            "v_buf",
            "decay_buf",
            "beta_buf",
            "parent_idx",
            "desc_u32",
        ],
        output_names=["out_buf"],
        header=_build_gdn_header(force_simd),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _step_splitk_kernel(force_simd: bool):
    tag = "simd" if force_simd else "mpp"
    source = r"""
  threadgroup GdnTreeTgStorage tg;
  const MtplxGdnTreeDesc desc = unpack_gdn_desc(desc_u32);
  const uint lid = thread_position_in_threadgroup.x;
  const uint sg = lid >> 5;
  const uint lane = lid & 31u;
  mtplx_gdn_tree_step_impl(
      tg,
      s_base,
      q_buf,
      k_buf,
      v_buf,
      decay_buf,
      beta_buf,
      parent_idx,
      out_partials,
      out_partials,
      desc,
      threadgroup_position_in_grid,
      lid,
      sg,
      lane);
"""
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_gdn_tree_step_splitk_{tag}",
        input_names=[
            "s_base",
            "q_buf",
            "k_buf",
            "v_buf",
            "decay_buf",
            "beta_buf",
            "parent_idx",
            "desc_u32",
        ],
        output_names=["out_partials"],
        header=_build_gdn_header(force_simd),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _reduce_kernel():
    source = r"""
  const MtplxGdnTreeDesc desc = unpack_gdn_desc(desc_u32);
  mtplx_gdn_tree_reduce_impl(
      out_partials,
      out_buf,
      desc,
      thread_position_in_grid.x);
"""
    return mx.fast.metal_kernel(
        name="mtplx_v3_gdn_tree_reduce",
        input_names=["out_partials", "desc_u32"],
        output_names=["out_buf"],
        header=_build_gdn_header(False),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _commit_kernel():
    source = r"""
  const MtplxGdnTreeDesc desc = unpack_gdn_desc(desc_u32);
  const uint lid = thread_position_in_threadgroup.x;
  const uint sg = lid >> 5;
  const uint lane = lid & 31u;
  mtplx_gdn_commit_path_functional(
      s_base,
      k_buf,
      v_buf,
      decay_buf,
      beta_buf,
      accepted_row_ids,
      n_accepted_buf,
      s_out,
      desc,
      uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
      sg,
      lane);
"""
    return mx.fast.metal_kernel(
        name="mtplx_v3_gdn_commit_path",
        input_names=[
            "s_base",
            "k_buf",
            "v_buf",
            "decay_buf",
            "beta_buf",
            "accepted_row_ids",
            "n_accepted_buf",
            "desc_u32",
        ],
        output_names=["s_out"],
        header=_build_gdn_header(False),
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=128)
def _cached_desc_u32(
    batch_size: int,
    num_heads: int,
    num_k_heads: int,
    dv: int,
    dk: int,
    num_nodes: int,
    max_accepted: int,
    flags: int,
    split_k: int,
) -> mx.array:
    return mx.array(
        [
            batch_size,
            num_heads,
            num_k_heads,
            dv,
            dk,
            num_nodes,
            max_accepted,
            flags,
            split_k,
            0,
            0,
            0,
        ],
        dtype=mx.uint32,
    )


@lru_cache(maxsize=128)
def _cached_acc_arr(rows: tuple[tuple[int, ...], ...]) -> mx.array:
    return mx.array(rows, dtype=mx.int32)


@lru_cache(maxsize=128)
def _cached_n_arr(counts: tuple[int, ...]) -> mx.array:
    return mx.array(counts, dtype=mx.uint32)


def _make_desc_u32(
    *,
    batch_size: int,
    num_heads: int,
    num_k_heads: int,
    dv: int,
    dk: int,
    num_nodes: int,
    max_accepted: int,
    flags: int,
    split_k: int,
) -> mx.array:
    return _cached_desc_u32(
        int(batch_size),
        int(num_heads),
        int(num_k_heads),
        int(dv),
        int(dk),
        int(num_nodes),
        int(max_accepted),
        int(flags),
        int(split_k),
    )


def _as_f32(arr: mx.array) -> mx.array:
    return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)


def gdn_tree_step(
    s_base: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    parent_idx: Optional[mx.array | Sequence[int]] = None,
    *,
    scale_q: bool = False,
    split_k: Optional[int] = None,
    force_simd: Optional[bool] = None,
) -> mx.array:
    """Single-dispatch (or lock-free split-Dk) fused GDN tree/chain verification.

    Args:
        s_base: ``[B, Hv, Dv, Dk]`` committed recurrent state (cast to FP32).
        q: ``[B, W, Hk, Dk]`` queries.
        k: ``[B, W, Hk, Dk]`` keys.
        v: ``[B, W, Hv, Dv]`` values.
        decay: ``[B, W, Hv]`` scalar decay ``exp(g_t)``.
        beta: ``[B, W, Hv]`` update gate ``sigmoid(b_t)``.
        parent_idx: ``[W]`` int32 parent indices (``-1`` for roots). Defaults to
            the linear chain ``[-1, 0, 1, ..., W - 2]``.
        scale_q: Apply ``1 / sqrt(Dk)`` scaling inside the kernel.
        split_k: Optional lock-free Dk split factor (``>= 1``). Defaults to ``1``
            on single-die Macs and scales automatically on dual-die M5 Ultra.
        force_simd: Force M1-M4 ``simdgroup_float8x8`` path (defaults to
            ``not nax_available()``).

    Returns:
        ``out`` of shape ``[B, W, Hv, Dv]`` in FP32.
    """

    if s_base.ndim != 4 or q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            "Expected 4D tensors s_base[B,Hv,Dv,Dk], q/k[B,W,Hk,Dk], v[B,W,Hv,Dv]"
        )
    B, Hv, Dv, Dk = (int(d) for d in s_base.shape)
    Bq, W, Hk, Dkq = (int(d) for d in q.shape)
    if (Bq, W, Hk, Dkq) != (B, int(v.shape[1]), int(k.shape[2]), Dk):
        raise ValueError(
            f"Incompatible GDN shapes: s_base={s_base.shape}, q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if tuple(int(d) for d in v.shape) != (B, W, Hv, Dv):
        raise ValueError(f"v shape mismatch: expected {(B, W, Hv, Dv)}, got {tuple(v.shape)}")
    if tuple(int(d) for d in decay.shape) != (B, W, Hv):
        raise ValueError(f"decay shape mismatch: expected {(B, W, Hv)}, got {tuple(decay.shape)}")
    if tuple(int(d) for d in beta.shape) != (B, W, Hv):
        raise ValueError(f"beta shape mismatch: expected {(B, W, Hv)}, got {tuple(beta.shape)}")

    if not gdn_tree_supported(num_heads=Hv, num_k_heads=Hk, dv=Dv, dk=Dk, num_nodes=W):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_gdn_tree unsupported on current device/shape: B={B}, Hv={Hv}, Hk={Hk}, Dv={Dv}, Dk={Dk}, W={W}"
        )

    if parent_idx is None:
        p_arr = gdn_chain_parent_idx(W)
    elif isinstance(parent_idx, mx.array):
        p_arr = parent_idx.reshape((W,)).astype(mx.int32)
    else:
        p_arr = mx.array([int(x) for x in parent_idx], dtype=mx.int32)
        if int(p_arr.size) != W:
            raise ValueError(f"parent_idx length {int(p_arr.size)} != W={W}")

    eff_split_k = select_gdn_split_k(B, Hv, Dv, Dk, W, split_k=split_k)
    use_simd = (not nax_available()) if force_simd is None else bool(force_simd)
    flags = 1 if scale_q else 0

    desc = _make_desc_u32(
        batch_size=B,
        num_heads=Hv,
        num_k_heads=Hk,
        dv=Dv,
        dk=Dk,
        num_nodes=W,
        max_accepted=W,
        flags=flags,
        split_k=eff_split_k,
    )

    tg_x = B * Hv
    tg_y = (W + 15) // 16
    tg_z = ((Dv + 31) // 32) * eff_split_k
    grid = (tg_x * 128, tg_y, tg_z)
    threadgroup = (128, 1, 1)

    inputs = [
        _as_f32(s_base),
        _as_f32(q),
        _as_f32(k),
        _as_f32(v),
        _as_f32(decay),
        _as_f32(beta),
        p_arr,
        desc,
    ]

    _ROUTE_COUNTERS["tree_step_simd" if use_simd else "tree_step_mpp"] += 1

    if eff_split_k == 1:
        _ROUTE_COUNTERS["tree_step_single"] += 1
        (out,) = _step_single_kernel(use_simd)(
            inputs=inputs,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(B, W, Hv, Dv)],
            output_dtypes=[mx.float32],
        )
        return out

    _ROUTE_COUNTERS["tree_step_splitk"] += 1
    (partials,) = _step_splitk_kernel(use_simd)(
        inputs=inputs,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(eff_split_k, B, W, Hv, Dv)],
        output_dtypes=[mx.float32],
    )
    total_elems = B * W * Hv * Dv
    red_tg = min(256, max(32, total_elems))
    red_grid = ((total_elems + red_tg - 1) // red_tg) * red_tg
    (out,) = _reduce_kernel()(
        inputs=[partials, desc],
        grid=(red_grid, 1, 1),
        threadgroup=(red_tg, 1, 1),
        output_shapes=[(B, W, Hv, Dv)],
        output_dtypes=[mx.float32],
    )
    return out


def gdn_commit_path(
    s_base: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    accepted_row_ids: mx.array | Sequence[Sequence[int]] | Sequence[int],
    n_accepted: mx.array | Sequence[int] | int,
) -> mx.array:
    """Advance ``s_base[B, Hv, Dv, Dk]`` strictly along ``accepted_row_ids``.

    Zero writes from rejected branches; when ``n_accepted[b] == 0``, batch item
    ``b`` is returned bit-identical to ``s_base[b]``.
    """

    if s_base.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D s_base[B,Hv,Dv,Dk], k[B,W,Hk,Dk], v[B,W,Hv,Dv]")
    B, Hv, Dv, Dk = (int(d) for d in s_base.shape)
    W = int(v.shape[1])
    Hk = int(k.shape[2])
    if not gdn_tree_supported(num_heads=Hv, num_k_heads=Hk, dv=Dv, dk=Dk, num_nodes=W):
        _ROUTE_COUNTERS["capability_declined"] += 1
        raise RuntimeError(
            f"v3_gdn_commit_path unsupported on current device/shape: B={B}, Hv={Hv}, Hk={Hk}, Dv={Dv}, Dk={Dk}, W={W}"
        )

    if isinstance(accepted_row_ids, mx.array):
        acc_arr = accepted_row_ids.astype(mx.int32)
        if acc_arr.ndim == 1:
            acc_arr = acc_arr.reshape((1, -1))
    else:
        if len(accepted_row_ids) > 0 and isinstance(accepted_row_ids[0], (list, tuple)):
            rows = tuple(tuple(int(x) for x in row) for row in accepted_row_ids)
        else:
            rows = (tuple(int(x) for x in accepted_row_ids),)
        if len(rows) != B:
            raise ValueError(
                f"accepted_row_ids batch dim {len(rows)} != B={B}"
            )
        if rows and B * len(rows[0]) <= 64 and all(len(r) == len(rows[0]) for r in rows):
            acc_arr = _cached_acc_arr(rows)
        else:
            acc_arr = mx.array(rows, dtype=mx.int32)
    if int(acc_arr.shape[0]) != B:
        raise ValueError(
            f"accepted_row_ids batch dim {int(acc_arr.shape[0])} != B={B}"
        )
    max_accepted = max(1, int(acc_arr.shape[1]))

    if isinstance(n_accepted, mx.array):
        n_arr = n_accepted.reshape((B,)).astype(mx.uint32)
    elif isinstance(n_accepted, int):
        if B <= 64:
            n_arr = _cached_n_arr((int(n_accepted),) * B)
        else:
            n_arr = mx.full((B,), int(n_accepted), dtype=mx.uint32)
    else:
        vals = tuple(int(x) for x in n_accepted)
        if len(vals) != B:
            raise ValueError(f"n_accepted length {len(vals)} != B={B}")
        n_arr = _cached_n_arr(vals) if B <= 64 else mx.array(vals, dtype=mx.uint32)

    desc = _make_desc_u32(
        batch_size=B,
        num_heads=Hv,
        num_k_heads=Hk,
        dv=Dv,
        dk=Dk,
        num_nodes=W,
        max_accepted=max_accepted,
        flags=0,
        split_k=1,
    )

    tg_x = B * Hv
    tg_y = (Dv + 3) // 4
    grid = (tg_x * 128, tg_y, 1)
    threadgroup = (128, 1, 1)

    _ROUTE_COUNTERS["commit_path"] += 1
    (s_out,) = _commit_kernel()(
        inputs=[
            _as_f32(s_base),
            _as_f32(k),
            _as_f32(v),
            _as_f32(decay),
            _as_f32(beta),
            acc_arr,
            n_arr,
            desc,
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(B, Hv, Dv, Dk)],
        output_dtypes=[mx.float32],
    )
    return s_out


def gdn_tree_verify_gated(
    s_base: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    z: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    norm_weight: mx.array,
    parent_idx: Optional[mx.array | Sequence[int]] = None,
    *,
    output_gate_type: str = "silu",
    rms_norm_eps: float = 1e-6,
    scale_q: bool = False,
    split_k: Optional[int] = None,
    force_simd: Optional[bool] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """End-to-end GDN tree verify step with one-centered norm + ``silu``/``sigmoid`` gate.

    Returns ``(gated_out, decay, beta)`` where ``gated_out`` has shape
    ``[B, W, Hv, Dv]`` in ``z.dtype`` and ``(decay, beta)`` can be handed
    directly to :func:`gdn_commit_path` after verification chooses the accepted
    tree branch.
    """

    gate_kind = str(output_gate_type or "silu").strip().lower()
    if gate_kind not in ("silu", "sigmoid"):
        raise ValueError(f"Unsupported GDN output_gate_type: {output_gate_type!r}")
    decay, beta = gdn_compute_decay_beta(a, b, A_log, dt_bias)
    y = gdn_tree_step(
        s_base,
        q,
        k,
        v,
        decay,
        beta,
        parent_idx=parent_idx,
        scale_q=scale_q,
        split_k=split_k,
        force_simd=force_simd,
    )
    # One-centered GDN RMSNorm (norm_weight is NOT +1-shifted).
    normed = mx.fast.rms_norm(y.astype(z.dtype), norm_weight, float(rms_norm_eps))
    if gate_kind == "silu":
        _ROUTE_COUNTERS["verify_gated_silu"] += 1
        gate = nn.silu(z.astype(mx.float32))
    else:
        _ROUTE_COUNTERS["verify_gated_sigmoid"] += 1
        gate = mx.sigmoid(z.astype(mx.float32))
    gated = (gate * normed.astype(mx.float32)).astype(z.dtype)
    return gated, decay, beta
