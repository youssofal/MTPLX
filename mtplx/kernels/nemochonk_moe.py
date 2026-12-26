# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal V3 Kernels for Mistral 5 Nano Native MXFP4 Latent MoE (512E top-10, 768->4096->768).

Wraps ``native/kernels/v3/nemochonk_moe.metal`` through ``mx.fast.metal_kernel``:

  - :func:`moe_router_topk` : ``NORMALIZED_SIGMOID`` + score/logit load-balancing bias top-k.
  - :func:`moe_build_paired_worklist` : Zero-sync, atomic-free expert deduplication across
    ``1..32`` decode/verify rows (packs up to 4 rows sharing an expert into 1 weight read!).
  - :func:`moe_prompt_plan` : A wide pass sorted by expert, cut into tiles of up to 64 rows.
  - :func:`moe_gpu_layout` : The experts' bits and bytes placed for these kernels, once at load.
  - :func:`moe_mxfp4_up_act` : ``mxUp`` + tanh-clamped ``ReLU^2``. One read of an expert serves
    up to four rows (1..32 rows, every Mac), up to 64 in a wide pass on tensor units.
  - :func:`moe_mxfp4_down` : ``mxDown``. Reads only the input channels the activation left
    above zero, about 15% of them; the same tiles at prompt widths.
  - :func:`moe_weighted_sum_rmsnorm` : Fused router-weighted aggregation + post-aggregation
    learned latent RMSNorm (exact Mistral Latent MoE order!).
  - :func:`moe_mxfp4_latent_forward` : Complete routed latent MoE block ``768 -> 4096 -> 768``.
  - :func:`mxfp8_dynamic_act_round` : Single-launch OCP MXFP8 UE8M0 E4M3fn activation round-trip.
  - :func:`clamped_relu2_metal` : Single-launch elementwise clamped squared ReLU.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import mlx.core as mx
import numpy as np

from mtplx import moe_sorted_gather, nax_detect
from mtplx.kernels.launch_params import launch_params
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

__all__ = [
    "clamped_relu2_metal",
    "clamped_relu2_h32",
    "moe_build_paired_worklist",
    "moe_gpu_layout",
    "moe_mxfp4_down",
    "moe_mxfp4_latent_forward",
    "moe_mxfp4_up_act",
    "moe_prompt_experts",
    "moe_prompt_plan",
    "moe_prompt_tiles",
    "moe_router_topk",
    "moe_sort_picks",
    "moe_weighted_sum_rmsnorm",
    "mxfp8_dynamic_act_round",
    "reset_route_counters",
    "route_counters",
    "shader_path",
]

_PKG_V3_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "kernels" / "v3"
_V3_SHADER_DIR = (
    _PKG_V3_SHADER_DIR
    if (_PKG_V3_SHADER_DIR / "nemochonk_moe.metal").is_file()
    else Path(__file__).resolve().parents[2] / "native" / "kernels" / "v3"
)
_STANDALONE_MARKER = "// --- MTPLX_STANDALONE_ENTRY_POINTS ---"

_PAIRED_MAX_ROWS = 32
_ONE_READ = 4  # picks of one expert that share a read; kMaxPairRows in the Metal text
_PAIRED_MAX_PICKS = 320
# Up to here a Mac without tensor units reads a prompt faster with the kernels that write answers:
# few rows share an expert yet, and they skip the inputs the activation left at zero. Below the
# 256 rows a start rehearses, so that the sorted kernels are built before the first question.
_ROWS_BEFORE_SORTING = 224
_Worklist = tuple[mx.array, mx.array, mx.array, mx.array]

_ROUTE_COUNTERS: dict[str, int] = {
    "moe_router_topk": 0,
    "moe_router_paired": 0,
    "moe_paired_worklist": 0,
    "moe_prompt_tiles": 0,
    "moe_up_act_paired": 0,
    "moe_down_paired": 0,
    "moe_down_live": 0,
    "moe_prompt_panel": 0,
    "moe_prompt_blocks": 0,
    "moe_gather_qmm_unsorted": 0,
    "moe_gather_qmm_sorted": 0,
    "moe_weighted_sum_rmsnorm": 0,
    "mxfp8_dynamic_act_round": 0,
    "clamped_relu2_metal": 0,
    "clamped_relu2_h32": 0,
}


def shader_path() -> Path:
    """Return canonical path to ``native/kernels/v3/nemochonk_moe.metal``."""
    return _V3_SHADER_DIR / "nemochonk_moe.metal"


def route_counters() -> dict[str, int]:
    """Return explicit route engagement counters for Nemochonk MXFP4 MoE kernels."""
    return dict(_ROUTE_COUNTERS)


def reset_route_counters() -> None:
    """Reset route counters (tests only)."""
    for k in _ROUTE_COUNTERS:
        _ROUTE_COUNTERS[k] = 0


def _float_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _io_is_bf16(dtype: mx.Dtype) -> int:
    if dtype == mx.bfloat16:
        return 1
    if dtype == mx.float16:
        return 0
    raise TypeError(f"Expected bfloat16 or float16, got {dtype}")


def _as_u16_contiguous(arr: mx.array, dtype: mx.Dtype) -> mx.array:
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr.view(mx.uint16)


def _as_scales_u8(w_scales: mx.array) -> mx.array:
    return w_scales if w_scales.dtype == mx.uint8 else w_scales.astype(mx.uint8)


def _as_mxfp4_u32(w_packed: mx.array) -> mx.array:
    """Accept either native uint8 [E, N, K/2] or MLX uint32 [E, N, K/8] zero-copy as uint32."""
    if w_packed.dtype == mx.uint32:
        return w_packed
    if w_packed.dtype == mx.uint8:
        E, N, K2 = (int(v) for v in w_packed.shape)
        if K2 % 4 != 0:
            raise ValueError(f"MXFP4 packed byte dim {K2} must be a multiple of 4")
        return mx.contiguous(w_packed).view(mx.uint32).reshape(E, N, K2 // 4)
    raise TypeError(f"Expected uint8 or uint32 packed MXFP4 weights, got {w_packed.dtype}")


@lru_cache(maxsize=2)
def _load_moe_header(force_simd: bool) -> str:
    common_path = _V3_SHADER_DIR / "mtplx_v3_common.h"
    metal_path = _V3_SHADER_DIR / "nemochonk_moe.metal"
    if not common_path.is_file():
        raise FileNotFoundError(f"Missing v3 common header: {common_path}")
    if not metal_path.is_file():
        raise FileNotFoundError(f"Missing Nemochonk MoE shader: {metal_path}")
    common_src = common_path.read_text(encoding="utf-8")
    if force_simd:
        common_src = common_src.replace(
            "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)",
            "#if 0",
            1,
        )
    metal_src = metal_path.read_text(encoding="utf-8")
    idx = metal_src.find(_STANDALONE_MARKER)
    if idx < 0:
        raise RuntimeError(f"Missing standalone marker in {metal_path}")
    impl_src = metal_src[:idx].replace('#include "mtplx_v3_common.h"', "")
    return common_src + "\n" + impl_src


@lru_cache(maxsize=1)
def _kernel_router_topk():
    return mx.fast.metal_kernel(
        name="nc_moe_router_topk",
        input_names=["router_logits", "router_biases", "params"],
        output_names=["topk_ids", "topk_weights"],
        header=_load_moe_header(True),
        source=_METAL["_kernel_router_topk.source"],
    )


@lru_cache(maxsize=1)
def _kernel_router_paired():
    return mx.fast.metal_kernel(
        name="nc_moe_router_paired",
        input_names=["router_logits", "router_biases", "params"],
        output_names=[
            "topk_ids", "topk_weights", "work_expert_id", "work_count", "work_rows", "work_picks"
        ],
        header=_load_moe_header(True),
        source="""
          threadgroup nemochonk_moe::MoeWorklistTgStorage tg;
          const nemochonk_moe::MoeRouterDesc desc = {
              params[0], params[1], params[2], params[3], params[4], params[5], 0u, 0u};
          nemochonk_moe::moe_route_paired_impl(
              tg, router_logits, router_biases, topk_ids, topk_weights,
              work_expert_id, work_count, work_rows, work_picks, desc,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_paired_worklist():
    return mx.fast.metal_kernel(
        name="nc_moe_build_paired_worklist",
        input_names=["topk_ids", "params"],
        output_names=["work_expert_id", "work_count", "work_rows", "work_picks"],
        header=_load_moe_header(True),
        source="""
          threadgroup nemochonk_moe::MoeWorklistTgStorage tg;
          nemochonk_moe::MoeWorklistDesc desc;
          desc.T = params[0];
          desc.top_k = params[1];
          desc.max_items = params[2];
          desc._pad0 = 0u;
          nemochonk_moe::moe_build_paired_worklist_impl(
              tg, topk_ids, work_expert_id, work_count, work_rows, work_picks, desc,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_rows():
    return mx.fast.metal_kernel(
        name="nc_moe_mxfp4_rows",
        input_names=["x_in", "weights", "scales", "job_expert", "job_count", "job_rows", "job_picks"],
        output_names=["out"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::moe_mxfp4_rows_impl<BF, WIDE, CODED, K, N, ACT>(
              x_in, weights, scales, job_expert, job_count, job_rows, job_picks, out,
              as_type<float>(uint(CLAMP)), ROUND, threadgroup_position_in_grid.xy,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=2)
def _kernel_down_columns():
    return mx.fast.metal_kernel(
        name="nc_moe_mxfp4_down_columns",
        input_names=["h_in", "w_cols", "s_cols", "experts"],
        output_names=["y_out"],
        header=_load_moe_header(True),
        source="""
          threadgroup float part[8 * 256];
          threadgroup uint lists[8 * 128];
          nemochonk_moe::moe_mxfp4_down_columns_impl<BF>(
              part, lists, h_in, w_cols, s_cols, experts, y_out, K, N,
              threadgroup_position_in_grid.xy, thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_gpu_layout():
    return mx.fast.metal_kernel(
        name="nc_moe_gpu_layout",
        input_names=["rows"],
        output_names=["out"],
        header=_load_moe_header(True),
        source="nemochonk_moe::moe_gpu_layout_impl<DOWN>(rows, out, K, N, thread_position_in_grid);",
    )


@lru_cache(maxsize=2)
def _kernel_weighted_sum_rmsnorm(rotate: bool):
    return mx.fast.metal_kernel(
        name="nc_moe_weighted_sum_rmsnorm",
        input_names=["y_picks", "router_weights", "norm_weight", "params"] + (["signs"] if rotate else []),
        output_names=["out"],
        header=_load_moe_header(True),
        source=f"""
          threadgroup float tg_sg_sum[nemochonk_moe::kNormNumSGs];
          nemochonk_moe::MoeSumNormDesc desc;
          desc.T = params[0];
          desc.top_k = params[1];
          desc.D = params[2];
          desc.eps_bits = params[3];
          desc.io_is_bf16 = params[4];
          desc._pad0 = 0u;
          nemochonk_moe::moe_weighted_sum_rmsnorm_impl(
              tg_sg_sum, y_picks, router_weights, norm_weight, out, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup, {"signs" if rotate else "nullptr"});
        """,
    )


@lru_cache(maxsize=1)
def _kernel_prompt_tiles():
    return mx.fast.metal_kernel(
        name="nc_moe_prompt_tiles",
        input_names=["offsets", "size"],
        output_names=["tiles"],
        header=_load_moe_header(True),
        source="nemochonk_moe::moe_prompt_tiles_impl(offsets, tiles, size[0], size[1], size[2]);",
    )


@lru_cache(maxsize=2)
def _kernel_prompt(tensor_units: bool):
    name, setup, shape = (
        ("panel", "threadgroup bfloat staged[4 * 1024]; threadgroup float scales[4 * 32];", "staged, scales")
        if tensor_units
        else ("blocks", "threadgroup float staged[2 * 1024], inputs[2 * 1024], scales[2 * 32];", "staged, inputs, scales")
    )
    return mx.fast.metal_kernel(
        name=f"nc_moe_prompt_{name}",
        input_names=["x", "weights", "exponents", "tiles", "picks"],
        output_names=["out"],
        header=_load_moe_header(not tensor_units),
        source=f"""
          {setup}
          nemochonk_moe::moe_prompt_{name}_impl<K, N, {"" if tensor_units else "BF, "}CODED, COLUMNS, ACT, BY_PICK>(
              {shape}, x, weights, exponents, tiles, picks, out, as_type<float>(uint(CLAMP)), ROUND,
              threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_csr_offsets():
    return mx.fast.metal_kernel(
        name="nc_moe_csr_offsets",
        input_names=["sorted_experts", "params"],
        output_names=["expert_offsets"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::moe_csr_offsets_impl(
              sorted_experts, expert_offsets, params[0], params[1], thread_position_in_grid.x);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_mxfp8_act_round():
    return mx.fast.metal_kernel(
        name="nc_mxfp8_dynamic_act_round",
        input_names=["x_in", "params"],
        output_names=["x_out"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::Mxfp8ActRoundDesc desc;
          desc.num_groups = params[0];
          desc.group_size = params[1];
          desc.io_is_bf16 = params[2];
          desc._pad0 = 0u;
          nemochonk_moe::mxfp8_dynamic_act_round_impl(
              x_in, x_out, desc,
              threadgroup_position_in_grid.x,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_clamped_relu2_h32():
    return mx.fast.metal_kernel(
        name="nc_clamped_relu2_h32",
        input_names=["x", "signs"],
        output_names=["out"],
        header=_load_moe_header(True),
        source="""
          const uint i = thread_position_in_grid.x;
          const float y = nemochonk_moe::clamped_relu2(float(x[i]), 16.f, 0.0625f, true, BF);
          out[i] = T(nemochonk_moe::nc_signed_h32(
              y, float(signs[i % WIDTH]), thread_index_in_simdgroup, BF));
        """,
    )


def clamped_relu2_h32(x: mx.array, signs: mx.array) -> mx.array:
    """Squared ReLU with clamp 16 followed by the signed W2 input rotation."""
    width = x.shape[-1]
    if (
        not x.size or width % 32 or x.dtype not in (mx.bfloat16, mx.float16)
        or signs.shape != (width,) or signs.dtype != mx.int8
    ):
        raise ValueError("Expected a 16-bit activation and one int8 sign per H32 column")
    _ROUTE_COUNTERS["clamped_relu2_h32"] += 1
    return _kernel_clamped_relu2_h32()(
        inputs=[x, signs],
        template=[("T", x.dtype), ("WIDTH", width), ("BF", x.dtype == mx.bfloat16)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@lru_cache(maxsize=1)
def _kernel_clamped_relu2():
    return mx.fast.metal_kernel(
        name="nc_clamped_relu2",
        input_names=["x_in", "params"],
        output_names=["x_out"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::ClampedRelu2Desc desc;
          desc.total_elems = params[0];
          desc.clamp_scale_bits = params[1];
          desc.inv_clamp_scale_bits = params[2];
          desc.flags = params[3];
          nemochonk_moe::clamped_relu2_elem_impl(
              x_in, x_out, desc, thread_position_in_grid.x);
        """,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def moe_router_topk(
    router_logits: mx.array,
    router_biases: Optional[mx.array] = None,
    *,
    top_k: int = 10,
    routed_scale: float = 3.16,
    bias_space: str = "score",
    paired: bool = False,
) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, _Worklist]:
    """Top-k router. Paired MXFP4 callers can also receive a fused verify worklist."""
    if router_logits.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        raise TypeError(
            f"Expected float32, bfloat16, or float16 router_logits, got {router_logits.dtype}"
        )
    if router_logits.ndim < 1:
        raise ValueError(f"router_logits must have shape [..., E], got {router_logits.shape}")
    lead_shape = router_logits.shape[:-1]
    E = int(router_logits.shape[-1])
    if E <= 0 or E > 1024:
        raise ValueError(f"Router supports 1 <= E <= 1024, got E={E}")
    k_val = int(top_k)
    if k_val <= 0 or k_val > min(32, E):
        raise ValueError(f"Router supports 1 <= top_k <= min(32, E), got top_k={k_val}, E={E}")
    T = 1
    for dim in lead_shape:
        T *= int(dim)
    if bias_space not in ("score", "logit"):
        raise ValueError(f"bias_space must be 'score' or 'logit', got {bias_space!r}")
    if T == 0:
        return (
            mx.zeros((*lead_shape, k_val), dtype=mx.int32),
            mx.zeros((*lead_shape, k_val), dtype=mx.float32),
        )
    has_bias = router_biases is not None
    if has_bias:
        if router_biases.dtype not in (mx.float32, mx.bfloat16, mx.float16):
            raise TypeError(
                f"Expected float32, bfloat16, or float16 router_biases, got {router_biases.dtype}"
            )
        if router_biases.size != E:
            raise ValueError(f"router_biases size {router_biases.size} != E={E}")
        bias_buf = (
            router_biases.reshape(E)
            if router_biases.dtype == mx.float32
            else router_biases.astype(mx.float32).reshape(E)
        )
    else:
        bias_buf = mx.zeros((1,), dtype=mx.float32)
    logits_buf = (
        router_logits.reshape(T, E)
        if router_logits.dtype == mx.float32
        else router_logits.astype(mx.float32).reshape(T, E)
    )
    params = launch_params(
        T, E, k_val, 1 if has_bias else 0, 1 if bias_space == "logit" else 0, _float_to_u32(routed_scale),
    )
    if paired and E == 512 and k_val == 10 and 2 <= T <= 6:
        p = T * k_val
        ids, weights, experts, counts, rows, picks = _kernel_router_paired()(
            inputs=[logits_buf, bias_buf, params],
            grid=(T * 32, 1, 1),
            threadgroup=(T * 32, 1, 1),
            output_shapes=[(*lead_shape, k_val)] * 2 + [(p,), (p,), (p, 4), (p, 4)],
            output_dtypes=[mx.int32, mx.float32, mx.int32, mx.uint32, mx.int32, mx.int32],
        )
        _ROUTE_COUNTERS["moe_router_paired"] += 1
        return ids, weights, (experts, counts, rows, picks)
    ids, weights = _kernel_router_topk()(
        inputs=[logits_buf, bias_buf, params],
        grid=(T * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, k_val), (T, k_val)],
        output_dtypes=[mx.int32, mx.float32],
    )
    _ROUTE_COUNTERS["moe_router_topk"] += 1
    return ids.reshape(*lead_shape, k_val), weights.reshape(*lead_shape, k_val)


def moe_build_paired_worklist(
    topk_ids: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build GPU paired-expert worklist deduplicating repeated experts across 1..32 rows."""
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    max_items = T * top_k
    if max_items > _PAIRED_MAX_PICKS:
        raise ValueError(
            f"Paired worklist supports T * top_k <= {_PAIRED_MAX_PICKS}, got {max_items}"
        )
    params = launch_params(T, top_k, max_items)
    # Metal consumes both the model's uint32 ids and the standalone router's int32 ids.
    ids = topk_ids.reshape(max_items)
    if ids.dtype not in (mx.int32, mx.uint32):
        ids = ids.astype(mx.int32)
    w_eid, w_cnt, w_rows, w_picks = _kernel_paired_worklist()(
        inputs=[ids, params],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_items,), (max_items,), (max_items, 4), (max_items, 4)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.int32],
    )
    _ROUTE_COUNTERS["moe_paired_worklist"] += 1
    return w_eid, w_cnt, w_rows, w_picks


def moe_sort_picks(topk_ids: mx.array, num_experts: int) -> tuple[mx.array, mx.array]:
    """Picks ``[P]`` in expert order, and where every expert's begin ``[E + 1]``."""
    flat = topk_ids.reshape(-1).astype(mx.uint32)
    P = int(flat.shape[0])
    sorted_picks = mx.argsort(flat).astype(mx.uint32)
    sorted_experts = mx.take(flat, sorted_picks)
    E = int(num_experts)
    params = launch_params(E, P)
    threads = E + 1
    tg = 128
    grid_x = ((threads + tg - 1) // tg) * tg
    offsets = _kernel_csr_offsets()(
        inputs=[sorted_experts, params],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(E + 1,)],
        output_dtypes=[mx.uint32],
    )[0]
    return sorted_picks, offsets


def _layout(weight: mx.array) -> tuple[int, int, int, bool, bool]:
    """``(E, N, K, coded, columns)`` of packed experts, read off the shape.

    ``[E, N, K / 8]`` is the pack's own order. ``[E, N, K / 32, 4]`` and ``[E, N / 256, K, 32]``
    are what :func:`moe_gpu_layout` makes of W1 and W2 at load.
    """
    shape = tuple(int(v) for v in weight.shape)
    if len(shape) == 3:
        if shape[2] % 4:
            raise ValueError(f"MXFP4 K={shape[2] * 8} must be a multiple of 32")
        return shape[0], shape[1], shape[2] * 8, False, False
    if shape[3] == 4:
        return shape[0], shape[1], shape[2] * 32, True, False
    return shape[0], shape[1] * 256, shape[2], True, True


def moe_gpu_layout(rows: mx.array, *, down: bool) -> mx.array:
    """Nano's experts as the kernels want them: weights (uint32) or shared exponents (uint8).

    Same bytes, moved once at load. The bits inside each weight word are placed for a
    cheaper decode, and W2 (``down``) is stored by input channel, one 128-byte line per
    channel and 256 outputs, so a channel that is zero costs no read. Experts of another
    size come back as they are, and every kernel here takes both.
    """
    E, N, last = (int(v) for v in rows.shape)
    weights = rows.dtype == mx.uint32
    K = last * (8 if weights else 32)
    outer, inner = (K, N) if down else (N, K)
    if outer % 1024 or inner % 256:
        return rows
    if not weights:
        if not down:
            return rows
        return mx.contiguous(rows.reshape(E, N // 256, 256, last).swapaxes(2, 3))
    shape = (E, N // 256, K, 32) if down else (E, N, K // 32, 4)
    return _kernel_gpu_layout()(
        inputs=[rows],
        template=[("K", K), ("N", N), ("DOWN", down)],
        grid=(4 * K, N // 256, E),
        threadgroup=(32, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.uint32],
    )[0]


_TILE_STEP = 16  # rows a tile may read past an expert's own


class PromptPlan(NamedTuple):
    """A wide pass sorted by expert, for :func:`moe_prompt_experts`."""

    rows: mx.array  # [P + 16] the input row of every pick, padded
    picks: mx.array  # [P] where its output goes
    tiles: mx.array  # [tiles, 3] expert, first sorted row, rows


def moe_prompt_tiles(offsets: mx.array, num_experts: int, picks: int) -> mx.array:
    """Tiles from where each expert's rows begin (``[E + 1]``).

    Up to 64 rows share one read of an expert on tensor units, up to 32 without them.
    """
    height = 64 if nax_detect.nax_available() else 32
    capacity = min(picks, num_experts + picks // height)
    _ROUTE_COUNTERS["moe_prompt_tiles"] += 1
    return _kernel_prompt_tiles()(
        inputs=[offsets, launch_params(num_experts, height, capacity)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(capacity, 3)],
        output_dtypes=[mx.int32],
    )[0]


def moe_prompt_plan(topk_ids: mx.array, num_experts: int) -> PromptPlan:
    """Sort the picks ``[T, top_k]`` of a wide pass by expert, on the GPU."""
    T, top_k = (int(v) for v in topk_ids.shape)
    picks, offsets = moe_sort_picks(topk_ids, num_experts)
    rows = mx.concatenate([picks // top_k, mx.zeros((_TILE_STEP,), dtype=mx.uint32)])
    return PromptPlan(rows, picks, moe_prompt_tiles(offsets, num_experts, T * top_k))


def _run_sorted(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    plan: PromptPlan,
    *,
    act: bool,
    by_pick: bool,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
) -> mx.array:
    """One multiply of a wide pass, from inputs in the plan's order.

    The outputs stay in that order, padded like the inputs, or go to their picks.
    """
    tensor_units = nax_detect.nax_available()
    _, N, K, coded, columns = _layout(weight)
    rows = int(plan.picks.shape[0]) + (0 if by_pick else _TILE_STEP)
    threads = 128 if tensor_units else 64
    bf16 = bool(_io_is_bf16(x.dtype))
    _ROUTE_COUNTERS["moe_prompt_panel" if tensor_units else "moe_prompt_blocks"] += 1
    return _kernel_prompt(tensor_units)(
        inputs=[x if tensor_units else x.view(mx.uint16), weight, _as_scales_u8(scales), plan.tiles, plan.picks],
        template=[
            ("K", K),
            ("N", N),
            ("BF", bf16),
            ("CODED", coded),
            ("COLUMNS", columns),
            ("ACT", act),
            ("BY_PICK", by_pick),
            ("CLAMP", _float_to_u32(clamp_scale)),
            ("ROUND", round_clamped_io),
        ],
        grid=((N + threads - 1) // threads * threads, int(plan.tiles.shape[0]), 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, N)],
        output_dtypes=[mx.uint16],
    )[0].view(x.dtype)


def _run_columns(h: mx.array, weight: mx.array, scales: mx.array, experts: mx.array) -> mx.array:
    """mxDown one input at a time, reading only its live channels."""
    _, N, K, _, _ = _layout(weight)
    P = int(experts.shape[0])
    _ROUTE_COUNTERS["moe_down_live"] += 1
    return _kernel_down_columns()(
        inputs=[_as_u16_contiguous(h, h.dtype), weight, scales, experts],
        template=[("K", K), ("N", N), ("BF", bool(_io_is_bf16(h.dtype)))],
        grid=(N, P, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(P, N)],
        output_dtypes=[mx.uint16],
    )[0].view(h.dtype)


def moe_prompt_experts(
    z: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    plan: PromptPlan,
    *,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
) -> mx.array:
    """Both multiplies of a wide pass, each expert read once for many rows: ``[P, 768]``."""
    hidden = _run_sorted(
        mx.take(z, plan.rows, axis=0), _expert_words(w1_packed), w1_scales, plan,
        act=True, by_pick=False, clamp_scale=clamp_scale, round_clamped_io=round_clamped_io,
    )
    return _run_sorted(hidden, _expert_words(w2_packed), w2_scales, plan, act=False, by_pick=True)


def moe_answer_experts(
    z: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    rows: np.ndarray,
    experts: np.ndarray,
    *,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
) -> mx.array:
    """Both multiplies of some picks with the kernels that write answers: ``[P, 768]``.

    ``rows`` and ``experts``: each pick's row of ``z`` and its expert, the picks sorted by expert. One read
    of an expert serves four of them, as in :func:`moe_build_paired_worklist`, and which four changes no bit.
    """
    P = len(experts)
    size = max(P, 8)  # MLX builds another program for an input of fewer than eight numbers
    begins = np.flatnonzero(np.diff(experts, prepend=-1))
    place = np.arange(P) - np.repeat(begins, np.diff(begins, append=P))  # among the picks of its expert
    read = np.cumsum(place % _ONE_READ == 0) - 1
    reads = max(int(read[-1]) + 1, 8)
    named, picks = np.full(reads, -1, np.int32), np.zeros((reads, _ONE_READ), np.int32)
    named[read], picks[read, place % _ONE_READ] = experts, np.arange(P)
    counts = np.bincount(read, minlength=reads).astype(np.uint32)
    worklist = tuple(mx.array(a) for a in (named, counts, rows.astype(np.int32)[picks], picks))
    of_pick = mx.array(np.pad(experts.astype(np.int32), (0, size - P), constant_values=-1)).reshape(size, 1)

    _ROUTE_COUNTERS["moe_up_act_paired"] += 1
    hidden = _run_rows(
        z, _expert_words(w1_packed), w1_scales, of_pick, worklist,
        act=True, x_per_pick=False, clamp_scale=clamp_scale, round_clamped_io=round_clamped_io,
    )
    weight = _expert_words(w2_packed)
    _, _, K, _, columns = _layout(weight)
    if columns:
        return _run_columns(hidden.reshape(size, K), weight, w2_scales, of_pick.reshape(size))[:P]
    _ROUTE_COUNTERS["moe_down_paired"] += 1
    return _run_rows(hidden, weight, w2_scales, of_pick, worklist, act=False, x_per_pick=True)[:P, 0]


def _run_wide(
    x: mx.array, weight: mx.array, scales: mx.array, topk_ids: mx.array, *, act: bool, x_per_pick: bool, **clamp
) -> mx.array:
    """One multiply alone at more than 32 rows, sorted and put back: ``[T, top_k, N]``."""
    T, top_k = (int(v) for v in topk_ids.shape)
    plan = moe_prompt_plan(topk_ids, _layout(weight)[0])
    rows = mx.concatenate([plan.picks, mx.zeros((_TILE_STEP,), dtype=mx.uint32)]) if x_per_pick else plan.rows
    out = _run_sorted(mx.take(x, rows, axis=0), weight, scales, plan, act=act, by_pick=True, **clamp)
    return out.reshape(T, top_k, -1)


def _expert_words(packed: mx.array) -> mx.array:
    return packed if packed.ndim == 4 else _as_mxfp4_u32(packed)


def _run_rows(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    topk_ids: mx.array,
    worklist: Optional[_Worklist],
    *,
    act: bool,
    x_per_pick: bool,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
) -> mx.array:
    """One to 32 rows through row-layout experts, each expert read once for up to four of them."""
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    _, N, K, coded, _ = _layout(weight)
    experts, counts, rows, picks = (
        worklist if worklist is not None else moe_build_paired_worklist(topk_ids)
    )
    return _kernel_rows()(
        inputs=[
            # Every output reads the few mxUp inputs again, so they are widened once.
            x.astype(mx.float32) if act else _as_u16_contiguous(x, x.dtype),
            weight,
            _as_scales_u8(scales),
            experts,
            counts,
            picks if x_per_pick else rows,
            picks,
        ],
        template=[
            ("BF", bool(_io_is_bf16(x.dtype))),
            ("WIDE", act),
            ("CODED", coded),
            ("K", K),
            ("N", N),
            ("ACT", act),
            ("CLAMP", _float_to_u32(clamp_scale)),
            ("ROUND", round_clamped_io),
        ],
        grid=((N + 15) // 16 * 128, int(experts.shape[0]), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, top_k, N)],
        output_dtypes=[mx.uint16],
    )[0].view(x.dtype)


def _is_paired_width(T: int, top_k: int) -> bool:
    return T <= _PAIRED_MAX_ROWS and T * top_k <= _PAIRED_MAX_PICKS


def short_prompt(T: int) -> bool:
    """A prompt piece the kernels that write answers read faster than the sorted ones: on Macs without tensor units."""
    return T <= _ROWS_BEFORE_SORTING and not nax_detect.nax_available()


def moe_mxfp4_up_act(
    x: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    topk_ids: mx.array,
    *,
    clamp_scale: float = 16.0,
    apply_act: bool = True,
    round_clamped_io: bool = True,
    worklist: Optional[_Worklist] = None,
) -> mx.array:
    """MXFP4 ``mxUp`` (768 -> 4096) with fused tanh-clamped ``ReLU^2`` activation."""
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    x, weight = x.reshape(T, -1), _expert_words(w1_packed)
    clamp = {"clamp_scale": clamp_scale, "round_clamped_io": round_clamped_io}
    if not _is_paired_width(T, top_k):
        return _run_wide(x, weight, w1_scales, topk_ids, act=apply_act, x_per_pick=False, **clamp)
    _ROUTE_COUNTERS["moe_up_act_paired"] += 1
    return _run_rows(x, weight, w1_scales, topk_ids, worklist, act=apply_act, x_per_pick=False, **clamp)


def moe_mxfp4_down(
    h_act: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    topk_ids: mx.array,
    *,
    worklist: Optional[_Worklist] = None,
) -> mx.array:
    """MXFP4 ``mxDown`` (4096 -> 768).

    Experts in the column layout are read one live input channel at a time: the
    activation leaves about 85% of the channels at zero, and those cost nothing.
    Row-layout experts give the same bits and read every channel.
    """
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    weight = _expert_words(w2_packed)
    _, N, K, _, columns = _layout(weight)
    if columns:
        out = _run_columns(h_act.reshape(T * top_k, K), weight, w2_scales, topk_ids.reshape(-1))
        return out.reshape(T, top_k, N)
    if not _is_paired_width(T, top_k):
        return _run_wide(h_act.reshape(T * top_k, K), weight, w2_scales, topk_ids, act=False, x_per_pick=True)
    _ROUTE_COUNTERS["moe_down_paired"] += 1
    return _run_rows(
        h_act.reshape(T, top_k, K), weight, w2_scales, topk_ids, worklist, act=False, x_per_pick=True
    )


def moe_weighted_sum_rmsnorm(
    y_picks: mx.array,
    router_weights: mx.array,
    latent_norm_weight: mx.array,
    *,
    eps: float = 1e-5,
    output_signs: Optional[mx.array] = None,
) -> mx.array:
    """Fused router-weighted aggregation across ``top_k`` picks THEN learned latent RMSNorm."""
    dtype = y_picks.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, top_k, D = (int(v) for v in y_picks.shape)
    params = launch_params(T, top_k, D, _float_to_u32(eps), io_bf16)
    rw_buf = (
        router_weights.reshape(T, top_k)
        if router_weights.dtype == mx.float32
        else router_weights.reshape(T, top_k).astype(mx.float32)
    )
    if output_signs is not None and (D != 768 or output_signs.shape != (D,) or output_signs.dtype != mx.int8):
        raise ValueError("Expected one int8 sign per Nano latent channel")
    out_u16 = _kernel_weighted_sum_rmsnorm(output_signs is not None)(
        inputs=[
            _as_u16_contiguous(y_picks, dtype),
            rw_buf,
            _as_u16_contiguous(latent_norm_weight.reshape(D), dtype),
            params,
        ] + ([output_signs] if output_signs is not None else []),
        grid=(T * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["moe_weighted_sum_rmsnorm"] += 1
    return out_u16.view(dtype)


_GATHER_QMM_SORT_THRESHOLD = 64


def _clamped_relu2_dispatch(
    x: mx.array,
    *,
    clamp_scale: float,
    round_clamped_io: bool,
    on_gpu: bool,
) -> mx.array:
    if on_gpu and x.dtype in (mx.bfloat16, mx.float16):
        return clamped_relu2_metal(
            x, clamp_scale=clamp_scale, round_clamped_io=round_clamped_io
        )
    scale = float(clamp_scale)
    clamped = scale * mx.tanh(x.astype(mx.float32) * (1.0 / scale))
    if round_clamped_io:
        clamped = clamped.astype(x.dtype)
    relu = mx.maximum(clamped, 0.0)
    return (relu * relu).astype(x.dtype)


def _moe_mxfp4_gather_qmm_forward(
    z_2d: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    ids_2d: mx.array,
    wts_2d: mx.array,
    latent_norm_weight: mx.array,
    *,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
    eps: float = 1e-5,
) -> mx.array:
    """Native MLX ``mx.gather_qmm(..., mode='mxfp4')`` Latent MoE with fused act & post-agg RMSNorm."""
    T, D = int(z_2d.shape[0]), int(z_2d.shape[1])
    top_k = int(ids_2d.shape[1])
    w1_u32 = _as_mxfp4_u32(w1_packed)
    w1_sc = _as_scales_u8(w1_scales)
    w2_u32 = _as_mxfp4_u32(w2_packed)
    w2_sc = _as_scales_u8(w2_scales)
    ids_u32 = ids_2d if ids_2d.dtype == mx.uint32 else ids_2d.astype(mx.uint32)
    on_gpu = bool(mx.metal.is_available() and mx.default_device() == mx.gpu)

    if (T * top_k) >= _GATHER_QMM_SORT_THRESHOLD:
        flat_ids = ids_u32.reshape(-1)
        order = mx.argsort(flat_ids)
        inv_order = mx.argsort(order)
        sorted_ids = flat_ids[order]
        row_map = (order // top_k).astype(mx.uint32)
        h1 = moe_sorted_gather.gather_qmm(
            z_2d[:, None, None, :],
            w1_u32,
            w1_sc,
            None,
            lhs_indices=row_map,
            rhs_indices=sorted_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        )
        act = _clamped_relu2_dispatch(
            h1, clamp_scale=clamp_scale, round_clamped_io=round_clamped_io, on_gpu=on_gpu
        )
        h2_sorted = moe_sorted_gather.gather_qmm(
            act,
            w2_u32,
            w2_sc,
            None,
            rhs_indices=sorted_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        )
        y_picks = h2_sorted[inv_order].reshape(T, top_k, D)
        _ROUTE_COUNTERS["moe_gather_qmm_sorted"] += 1
    else:
        h1 = mx.gather_qmm(
            z_2d[:, None, None, :],
            w1_u32,
            w1_sc,
            None,
            rhs_indices=ids_u32,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=False,
        )
        act = _clamped_relu2_dispatch(
            h1, clamp_scale=clamp_scale, round_clamped_io=round_clamped_io, on_gpu=on_gpu
        )
        y_picks = mx.gather_qmm(
            act,
            w2_u32,
            w2_sc,
            None,
            rhs_indices=ids_u32,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=False,
        )[:, :, 0, :]
        _ROUTE_COUNTERS["moe_gather_qmm_unsorted"] += 1

    if on_gpu and y_picks.dtype in (mx.bfloat16, mx.float16):
        return moe_weighted_sum_rmsnorm(y_picks, wts_2d, latent_norm_weight, eps=eps)
    routed = mx.sum(
        y_picks.astype(mx.float32) * wts_2d.astype(mx.float32)[:, :, None], axis=1
    ).astype(z_2d.dtype)
    nw = (
        latent_norm_weight.reshape(D)
        if latent_norm_weight.dtype == routed.dtype
        else latent_norm_weight.reshape(D).astype(routed.dtype)
    )
    return mx.fast.rms_norm(routed, nw, float(eps))


def moe_mxfp4_latent_forward(
    z_latent: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    topk_ids: mx.array,
    topk_weights: mx.array,
    latent_norm_weight: mx.array,
    *,
    worklist: Optional[_Worklist] = None,
    output_signs: Optional[mx.array] = None,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
    eps: float = 1e-5,
    wide: Optional[bool] = None,
    use_gather_qmm: Optional[bool] = None,
) -> mx.array:
    """Complete routed MXFP4 Latent MoE block (``768 -> 4096 -> 768`` + post-agg RMSNorm).

    This is the one place where expert weights are looked up. ``topk_ids`` are rows of the
    four weight arrays: expert numbers, or slot numbers when only some experts are in memory.

    On Apple Silicon GPU defaults to our fused custom Metal kernels:
    - Decode/verify (``T <= 32, T * top_k <= 320``): deduplicated paired-expert
      MXFP4 kernels (``moe_build_paired_worklist`` + fused ``moe_mxfp4_up_act`` +
      ``moe_mxfp4_down`` + ``moe_weighted_sum_rmsnorm``).
    - Prompts (``T > 32``, or ``wide``): the picks sorted by expert, many rows to one read
      of an expert (:func:`moe_prompt_experts`). Without tensor units the decode kernels
      take the short ones (``_ROWS_BEFORE_SORTING``), 32 rows at a time.
    On CPU (when Metal is unavailable or ``mx.default_device() == mx.cpu``) or
    when ``use_gather_qmm=True`` is requested explicitly, routes through
    ``mx.gather_qmm(..., mode="mxfp4")``.
    """
    lead_shape = z_latent.shape[:-1]
    D = int(z_latent.shape[-1])
    T = 1
    for dim in lead_shape:
        T *= int(dim)
    top_k = int(topk_ids.shape[-1])
    ids_2d = topk_ids.reshape(T, top_k)
    wts_2d = topk_weights.reshape(T, top_k)
    z_2d = z_latent.reshape(T, D)

    on_gpu = mx.metal.is_available() and mx.default_device() == mx.gpu
    want_gather_qmm = not on_gpu if use_gather_qmm is None else bool(use_gather_qmm)
    if want_gather_qmm:
        if output_signs is not None:
            raise ValueError("Latent output rotation requires native Metal aggregation")
        out_2d = _moe_mxfp4_gather_qmm_forward(
            z_2d,
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
            ids_2d,
            wts_2d,
            latent_norm_weight,
            clamp_scale=clamp_scale,
            round_clamped_io=round_clamped_io,
            eps=eps,
        )
        return out_2d.reshape(*lead_shape, D)

    if wide is None:
        wide = not _is_paired_width(T, top_k)
        if wide and short_prompt(T):
            step = min(_PAIRED_MAX_ROWS, _PAIRED_MAX_PICKS // top_k)
            return mx.concatenate([
                moe_mxfp4_latent_forward(
                    z_2d[at : at + step], w1_packed, w1_scales, w2_packed, w2_scales,
                    ids_2d[at : at + step], wts_2d[at : at + step], latent_norm_weight, output_signs=output_signs,
                    clamp_scale=clamp_scale, round_clamped_io=round_clamped_io, eps=eps,
                )
                for at in range(0, T, step)
            ]).reshape(*lead_shape, D)
    if wide:
        y_picks = moe_prompt_experts(
            z_2d, w1_packed, w1_scales, w2_packed, w2_scales, moe_prompt_plan(ids_2d, int(w1_packed.shape[0])),
            clamp_scale=clamp_scale, round_clamped_io=round_clamped_io,
        ).reshape(T, top_k, -1)
    else:
        if worklist is None:
            worklist = moe_build_paired_worklist(ids_2d)
        h_act = moe_mxfp4_up_act(
            z_2d,
            w1_packed,
            w1_scales,
            ids_2d,
            clamp_scale=clamp_scale,
            round_clamped_io=round_clamped_io,
            worklist=worklist,
        )
        y_picks = moe_mxfp4_down(
            h_act,
            w2_packed,
            w2_scales,
            ids_2d,
            worklist=worklist,
        )

    out_2d = moe_weighted_sum_rmsnorm(
        y_picks, wts_2d, latent_norm_weight, eps=eps, output_signs=output_signs
    )
    return out_2d.reshape(*lead_shape, D)


def mxfp8_dynamic_act_round(
    x: mx.array,
    *,
    group_size: int = 32,
) -> mx.array:
    """Single-launch bit-exact OCP MXFP8 UE8M0 E4M3fn dynamic activation round-trip."""
    dtype = x.dtype
    io_bf16 = _io_is_bf16(dtype)
    gs = int(group_size)
    if gs <= 0 or (gs % 32) != 0:
        raise ValueError(f"group_size must be a positive multiple of 32, got {gs}")
    dim = int(x.shape[-1])
    if dim % gs != 0:
        raise ValueError(f"Last dim {dim} must be divisible by group_size={gs}")
    total_elems = int(x.size)
    if total_elems == 0:
        return x
    num_groups = total_elems // gs
    params = launch_params(num_groups, gs, io_bf16)
    num_tgs = (num_groups + 3) // 4
    out_u16 = _kernel_mxfp8_act_round()(
        inputs=[_as_u16_contiguous(x.reshape(total_elems), dtype), params],
        grid=(num_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(total_elems,)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["mxfp8_dynamic_act_round"] += 1
    return out_u16.view(dtype).reshape(x.shape)


def clamped_relu2_metal(
    x: mx.array,
    *,
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
) -> mx.array:
    """Single-launch elementwise tanh-clamped squared ReLU for dense/shared FFNs."""
    dtype = x.dtype
    io_bf16 = _io_is_bf16(dtype)
    total_elems = int(x.size)
    if total_elems == 0:
        return x
    scale = float(clamp_scale)
    flags = (1 if round_clamped_io else 0) | (2 if io_bf16 else 0)
    params = launch_params(total_elems, _float_to_u32(scale), _float_to_u32(1.0 / scale), flags)
    tg = 256
    grid_x = ((total_elems + tg - 1) // tg) * tg
    out_u16 = _kernel_clamped_relu2()(
        inputs=[_as_u16_contiguous(x.reshape(total_elems), dtype), params],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total_elems,)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["clamped_relu2_metal"] += 1
    return out_u16.view(dtype).reshape(x.shape)
