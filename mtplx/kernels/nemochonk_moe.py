# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Metal V3 Kernels for Mistral 5 Nano Native MXFP4 Latent MoE (512E top-10, 768->4096->768).

Wraps ``native/kernels/v3/nemochonk_moe.metal`` through ``mx.fast.metal_kernel``:

  - :func:`moe_router_topk` : ``NORMALIZED_SIGMOID`` + score/logit load-balancing bias top-k.
  - :func:`moe_build_paired_worklist` : Zero-sync, atomic-free expert deduplication across
    ``1..8`` decode/verify rows (packs up to 4 rows sharing an expert into 1 weight read!).
  - :func:`moe_mxfp4_up_act` : Fused ``mxUp`` + tanh-clamped ``ReLU^2`` + vectorized ``e2m1``
    unpack + paired-expert dedup (decode/verify) & dual-path CSR panel (M5 NAX MPP / M1-M4 SIMD).
  - :func:`moe_mxfp4_down` : Fused ``mxDown`` + vectorized ``e2m1`` unpack + paired-expert dedup
    & dual-path CSR panel.
  - :func:`moe_weighted_sum_rmsnorm` : Fused router-weighted aggregation + post-aggregation
    learned latent RMSNorm (exact Mistral Latent MoE order!).
  - :func:`moe_mxfp4_latent_forward` : Complete routed latent MoE block ``768 -> 4096 -> 768``.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mlx.core as mx

from mtplx import nax_detect

__all__ = [
    "moe_build_csr_gpu",
    "moe_build_paired_worklist",
    "moe_mxfp4_down",
    "moe_mxfp4_latent_forward",
    "moe_mxfp4_up_act",
    "moe_router_topk",
    "moe_weighted_sum_rmsnorm",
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

_ROUTE_COUNTERS: dict[str, int] = {
    "moe_router_topk": 0,
    "moe_paired_worklist": 0,
    "moe_up_act_paired": 0,
    "moe_down_paired": 0,
    "moe_panel_mpp": 0,
    "moe_panel_simd": 0,
    "moe_weighted_sum_rmsnorm": 0,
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
    return mx.contiguous(arr).view(mx.uint16)


def _as_mxfp4_u32(w_packed: mx.array) -> mx.array:
    """Accept either native uint8 [E, N, K/2] or MLX uint32 [E, N, K/8] zero-copy as uint32."""
    if w_packed.dtype == mx.uint32:
        return mx.contiguous(w_packed)
    if w_packed.dtype == mx.uint8:
        E, N, K2 = (int(v) for v in w_packed.shape)
        if K2 % 4 != 0:
            raise ValueError(f"MXFP4 packed byte dim {K2} must be a multiple of 4")
        return mx.contiguous(w_packed).view(mx.uint32).reshape(E, N, K2 // 4)
    raise TypeError(f"Expected uint8 or uint32 packed MXFP4 weights, got {w_packed.dtype}")


def _as_mxfp4_u8(w_packed: mx.array) -> mx.array:
    """Accept either native uint8 [E, N, K/2] or MLX uint32 [E, N, K/8] zero-copy as uint8."""
    if w_packed.dtype == mx.uint8:
        return mx.contiguous(w_packed)
    if w_packed.dtype == mx.uint32:
        E, N, K8 = (int(v) for v in w_packed.shape)
        return mx.contiguous(w_packed).view(mx.uint8).reshape(E, N, K8 * 4)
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
        source="""
          threadgroup nemochonk_moe::MoeRouterTgStorage tg;
          nemochonk_moe::MoeRouterDesc desc;
          desc.T = params[0];
          desc.E = params[1];
          desc.top_k = params[2];
          desc.has_bias = params[3];
          desc.bias_in_logit_space = params[4];
          desc.routed_scale_bits = params[5];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_moe::moe_router_topk_impl(
              tg, router_logits, router_biases, topk_ids, topk_weights, desc,
              threadgroup_position_in_grid.x,
              thread_index_in_threadgroup,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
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
              thread_index_in_threadgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_up_act_paired():
    return mx.fast.metal_kernel(
        name="nc_moe_mxfp4_up_act_paired",
        input_names=[
            "x_in",
            "w_packed",
            "w_scales",
            "work_expert_id",
            "work_count",
            "work_rows",
            "work_picks",
            "params",
        ],
        output_names=["h_out"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::MoePairedDesc desc;
          desc.num_rows = params[0];
          desc.num_experts = params[1];
          desc.top_k = params[2];
          desc.max_work_items = params[3];
          desc.K = params[4];
          desc.N = params[5];
          desc.flags = params[6];
          desc.clamp_scale_bits = params[7];
          desc.inv_clamp_scale_bits = params[8];
          desc.io_is_bf16 = params[9];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_moe::moe_mxfp4_up_act_paired_impl(
              x_in, w_packed, w_scales,
              work_expert_id, work_count, work_rows, work_picks, h_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_down_paired():
    return mx.fast.metal_kernel(
        name="nc_moe_mxfp4_down_paired",
        input_names=[
            "h_in",
            "w_packed",
            "w_scales",
            "router_weights",
            "work_expert_id",
            "work_count",
            "work_picks",
            "params",
        ],
        output_names=["y_out"],
        header=_load_moe_header(True),
        source="""
          nemochonk_moe::MoePairedDesc desc;
          desc.num_rows = params[0];
          desc.num_experts = params[1];
          desc.top_k = params[2];
          desc.max_work_items = params[3];
          desc.K = params[4];
          desc.N = params[5];
          desc.flags = params[6];
          desc.clamp_scale_bits = params[7];
          desc.inv_clamp_scale_bits = params[8];
          desc.io_is_bf16 = params[9];
          desc._pad0 = 0u;
          desc._pad1 = 0u;
          nemochonk_moe::moe_mxfp4_down_paired_impl(
              h_in, w_packed, w_scales, router_weights,
              work_expert_id, work_count, work_picks, y_out, desc,
              uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y),
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _kernel_weighted_sum_rmsnorm():
    return mx.fast.metal_kernel(
        name="nc_moe_weighted_sum_rmsnorm",
        input_names=["y_picks", "router_weights", "norm_weight", "params"],
        output_names=["out"],
        header=_load_moe_header(True),
        source="""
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
              thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=2)
def _kernel_mxfp4_panel(force_simd: bool):
    suffix = "simd" if force_simd else "mpp"
    return mx.fast.metal_kernel(
        name=f"nc_moe_mxfp4_panel_{suffix}",
        input_names=[
            "x_in",
            "w_packed",
            "w_scales",
            "sorted_picks",
            "expert_offsets",
            "router_weights",
            "params",
        ],
        output_names=["out"],
        header=_load_moe_header(force_simd),
        source="""
          threadgroup nemochonk_moe::MoeMxfp4PanelTgStorage tg;
          nemochonk_moe::MoePanelDesc desc;
          desc.num_rows = params[0];
          desc.num_experts = params[1];
          desc.top_k = params[2];
          desc.K = params[3];
          desc.N = params[4];
          desc.flags = params[5];
          desc.clamp_scale_bits = params[6];
          desc.inv_clamp_scale_bits = params[7];
          desc.io_is_bf16 = params[8];
          desc._pad0 = 0u;
          nemochonk_moe::moe_mxfp4_panel_impl(
              tg, x_in, w_packed, w_scales,
              sorted_picks, expert_offsets, router_weights, out, desc,
              threadgroup_position_in_grid,
              simdgroup_index_in_threadgroup,
              thread_index_in_simdgroup);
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
) -> tuple[mx.array, mx.array]:
    """Mistral ``NORMALIZED_SIGMOID`` top-k router with FP32 logits and score/logit-space bias."""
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
        bias_f32 = (
            router_biases if router_biases.dtype == mx.float32 else router_biases.astype(mx.float32)
        )
        bias_buf = mx.contiguous(bias_f32.reshape(E))
    else:
        bias_buf = mx.zeros((1,), dtype=mx.float32)
    logits_f32 = (
        router_logits if router_logits.dtype == mx.float32 else router_logits.astype(mx.float32)
    )
    logits_buf = mx.contiguous(logits_f32.reshape(T, E))
    params = mx.array(
        [
            T,
            E,
            k_val,
            1 if has_bias else 0,
            1 if bias_space == "logit" else 0,
            _float_to_u32(routed_scale),
        ],
        dtype=mx.uint32,
    )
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
    """Build GPU paired-expert worklist deduplicating repeated experts across 1..8 rows."""
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    max_items = T * top_k
    if max_items > 128:
        raise ValueError(f"Paired worklist supports T * top_k <= 128, got {max_items}")
    params = mx.array([T, top_k, max_items], dtype=mx.uint32)
    w_eid, w_cnt, w_rows, w_picks = _kernel_paired_worklist()(
        inputs=[mx.contiguous(topk_ids.reshape(max_items).astype(mx.int32)), params],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_items,), (max_items,), (max_items, 4), (max_items, 4)],
        output_dtypes=[mx.int32, mx.uint32, mx.int32, mx.int32],
    )
    _ROUTE_COUNTERS["moe_paired_worklist"] += 1
    return w_eid, w_cnt, w_rows, w_picks


def moe_build_csr_gpu(
    topk_ids: mx.array,
    num_experts: int,
) -> tuple[mx.array, mx.array]:
    """Build ``(sorted_picks [P], expert_offsets [E + 1])`` purely on GPU (zero atomics)."""
    flat = topk_ids.reshape(-1).astype(mx.uint32)
    P = int(flat.shape[0])
    sorted_picks = mx.argsort(flat).astype(mx.uint32)
    sorted_experts = mx.take(flat, sorted_picks)
    E = int(num_experts)
    params = mx.array([E, P], dtype=mx.uint32)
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


def _run_mxfp4_panel(
    x_in: mx.array,
    w_packed_u8: mx.array,
    w_scales_u8: mx.array,
    topk_ids: mx.array,
    *,
    x_per_pick: bool,
    apply_act: bool,
    clamp_scale: float,
    round_clamped_io: bool,
    router_weights: Optional[mx.array],
    use_mpp: Optional[bool],
    csr: Optional[tuple[mx.array, mx.array]] = None,
) -> mx.array:
    dtype = x_in.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    E, N, packed_k = (int(v) for v in w_packed_u8.shape)
    K = packed_k * 2
    P = T * top_k
    sorted_picks, expert_offsets = (
        csr if csr is not None else moe_build_csr_gpu(topk_ids, E)
    )
    apply_rw = router_weights is not None
    rw_buf = (
        mx.contiguous(router_weights.reshape(P).astype(mx.float32))
        if apply_rw
        else mx.zeros((1,), dtype=mx.float32)
    )
    flags = (
        (1 if apply_act else 0)
        | (2 if x_per_pick else 0)
        | (4 if apply_rw else 0)
        | (8 if round_clamped_io else 0)
    )
    want_mpp = nax_detect.nax_available() if use_mpp is None else bool(use_mpp)
    force_simd = not want_mpp
    params = mx.array(
        [
            T,
            E,
            top_k,
            K,
            N,
            flags,
            _float_to_u32(clamp_scale),
            _float_to_u32(1.0 / clamp_scale),
            io_bf16,
        ],
        dtype=mx.uint32,
    )
    n_tiles = (N + 63) // 64
    max_m_tiles = max(1, (T + 31) // 32)
    out_u16 = _kernel_mxfp4_panel(force_simd)(
        inputs=[
            _as_u16_contiguous(x_in, dtype),
            w_packed_u8,
            mx.contiguous(w_scales_u8.astype(mx.uint8)),
            sorted_picks,
            expert_offsets,
            rw_buf,
            params,
        ],
        grid=(n_tiles * 128, max_m_tiles, E),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, top_k, N)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["moe_panel_simd" if force_simd else "moe_panel_mpp"] += 1
    return out_u16.view(dtype)


def moe_mxfp4_up_act(
    x: mx.array,
    w1_packed: mx.array,
    w1_scales: mx.array,
    topk_ids: mx.array,
    *,
    clamp_scale: float = 16.0,
    apply_act: bool = True,
    round_clamped_io: bool = True,
    use_mpp: Optional[bool] = None,
    force_panel: bool = False,
    worklist: Optional[tuple[mx.array, mx.array, mx.array, mx.array]] = None,
    csr: Optional[tuple[mx.array, mx.array]] = None,
) -> mx.array:
    """MXFP4 ``mxUp`` (768 -> 4096) with fused tanh-clamped ``ReLU^2`` activation."""
    dtype = x.dtype
    io_bf16 = _io_is_bf16(dtype)
    w_u8 = _as_mxfp4_u8(w1_packed)
    sc_u8 = mx.contiguous(w1_scales.astype(mx.uint8))
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    E, N, packed_k = (int(v) for v in w_u8.shape)
    K = packed_k * 2

    if not force_panel and T <= 8 and (T * top_k) <= 128:
        w_u32 = _as_mxfp4_u32(w1_packed)
        w_eid, w_cnt, w_rows, w_picks = (
            worklist if worklist is not None else moe_build_paired_worklist(topk_ids)
        )
        max_items = T * top_k
        flags = (1 if apply_act else 0) | (2 if round_clamped_io else 0)
        params = mx.array(
            [
                T,
                E,
                top_k,
                max_items,
                K,
                N,
                flags,
                _float_to_u32(clamp_scale),
                _float_to_u32(1.0 / clamp_scale),
                io_bf16,
            ],
            dtype=mx.uint32,
        )
        n_tgs = (N + 15) // 16
        out_u16 = _kernel_up_act_paired()(
            inputs=[
                _as_u16_contiguous(x.reshape(T, K), dtype),
                w_u32,
                sc_u8,
                w_eid,
                w_cnt,
                w_rows,
                w_picks,
                params,
            ],
            grid=(n_tgs * 128, max_items, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, top_k, N)],
            output_dtypes=[mx.uint16],
        )[0]
        _ROUTE_COUNTERS["moe_up_act_paired"] += 1
        return out_u16.view(dtype)

    return _run_mxfp4_panel(
        x.reshape(T, K),
        w_u8,
        sc_u8,
        topk_ids,
        x_per_pick=False,
        apply_act=apply_act,
        clamp_scale=clamp_scale,
        round_clamped_io=round_clamped_io,
        router_weights=None,
        use_mpp=use_mpp,
        csr=csr,
    )


def moe_mxfp4_down(
    h_act: mx.array,
    w2_packed: mx.array,
    w2_scales: mx.array,
    topk_ids: mx.array,
    *,
    router_weights: Optional[mx.array] = None,
    use_mpp: Optional[bool] = None,
    force_panel: bool = False,
    worklist: Optional[tuple[mx.array, mx.array, mx.array, mx.array]] = None,
    csr: Optional[tuple[mx.array, mx.array]] = None,
) -> mx.array:
    """MXFP4 ``mxDown`` (4096 -> 768) with paired-expert dedup & dual-path NAX/SIMD panel."""
    dtype = h_act.dtype
    io_bf16 = _io_is_bf16(dtype)
    w_u8 = _as_mxfp4_u8(w2_packed)
    sc_u8 = mx.contiguous(w2_scales.astype(mx.uint8))
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    E, N, packed_k = (int(v) for v in w_u8.shape)
    K = packed_k * 2

    if not force_panel and T <= 8 and (T * top_k) <= 128:
        w_u32 = _as_mxfp4_u32(w2_packed)
        w_eid, w_cnt, _w_rows, w_picks = (
            worklist if worklist is not None else moe_build_paired_worklist(topk_ids)
        )
        max_items = T * top_k
        apply_rw = router_weights is not None
        rw_buf = (
            mx.contiguous(router_weights.reshape(max_items).astype(mx.float32))
            if apply_rw
            else mx.zeros((1,), dtype=mx.float32)
        )
        flags = 4 if apply_rw else 0
        params = mx.array(
            [T, E, top_k, max_items, K, N, flags, 0, 0, io_bf16],
            dtype=mx.uint32,
        )
        n_tgs = (N + 15) // 16
        out_u16 = _kernel_down_paired()(
            inputs=[
                _as_u16_contiguous(h_act.reshape(max_items, K), dtype),
                w_u32,
                sc_u8,
                rw_buf,
                w_eid,
                w_cnt,
                w_picks,
                params,
            ],
            grid=(n_tgs * 128, max_items, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, top_k, N)],
            output_dtypes=[mx.uint16],
        )[0]
        _ROUTE_COUNTERS["moe_down_paired"] += 1
        return out_u16.view(dtype)

    return _run_mxfp4_panel(
        h_act.reshape(T * top_k, K),
        w_u8,
        sc_u8,
        topk_ids,
        x_per_pick=True,
        apply_act=False,
        clamp_scale=16.0,
        round_clamped_io=False,
        router_weights=router_weights,
        use_mpp=use_mpp,
        csr=csr,
    )


def moe_weighted_sum_rmsnorm(
    y_picks: mx.array,
    router_weights: mx.array,
    latent_norm_weight: mx.array,
    *,
    eps: float = 1e-5,
) -> mx.array:
    """Fused router-weighted aggregation across ``top_k`` picks THEN learned latent RMSNorm."""
    dtype = y_picks.dtype
    io_bf16 = _io_is_bf16(dtype)
    T, top_k, D = (int(v) for v in y_picks.shape)
    params = mx.array([T, top_k, D, _float_to_u32(eps), io_bf16], dtype=mx.uint32)
    out_u16 = _kernel_weighted_sum_rmsnorm()(
        inputs=[
            _as_u16_contiguous(y_picks, dtype),
            mx.contiguous(router_weights.reshape(T, top_k).astype(mx.float32)),
            _as_u16_contiguous(latent_norm_weight.reshape(D), dtype),
            params,
        ],
        grid=(T * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[mx.uint16],
    )[0]
    _ROUTE_COUNTERS["moe_weighted_sum_rmsnorm"] += 1
    return out_u16.view(dtype)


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
    clamp_scale: float = 16.0,
    round_clamped_io: bool = True,
    eps: float = 1e-5,
    use_mpp: Optional[bool] = None,
    force_panel: bool = False,
) -> mx.array:
    """Complete routed MXFP4 Latent MoE block (``768 -> 4096 -> 768`` + post-agg RMSNorm).

    Automatically dispatches:
      - ``T <= 8`` (decode & ``d=3`` MTP / DFlash2 verify): single paired-expert worklist
        shared across ``mxUp + clamped_relu2`` and ``mxDown`` -> fused ``weighted_sum_rmsnorm``.
      - ``T > 8`` (prefill / wide batch): single CSR shared across dual-path NAX/SIMD panels
        -> fused ``weighted_sum_rmsnorm``.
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

    if not force_panel and T <= 8 and (T * top_k) <= 128:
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
    else:
        E = int(w1_packed.shape[0])
        csr = moe_build_csr_gpu(ids_2d, E)
        h_act = moe_mxfp4_up_act(
            z_2d,
            w1_packed,
            w1_scales,
            ids_2d,
            clamp_scale=clamp_scale,
            round_clamped_io=round_clamped_io,
            use_mpp=use_mpp,
            force_panel=True,
            csr=csr,
        )
        y_picks = moe_mxfp4_down(
            h_act,
            w2_packed,
            w2_scales,
            ids_2d,
            use_mpp=use_mpp,
            force_panel=True,
            csr=csr,
        )

    out_2d = moe_weighted_sum_rmsnorm(y_picks, wts_2d, latent_norm_weight, eps=eps)
    return out_2d.reshape(*lead_shape, D)
