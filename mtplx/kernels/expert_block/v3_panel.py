# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""V3 Class-C Pure-Metal Affine Panel integration for ``expert_block``.

Keeps the existing Class-A 4-launch ``expert_block`` intact as the bit-exact
reference oracle while exposing the pure-Metal descriptor-driven affine panel
path (``mtplx.kernels.v3_affine_panel``) across arbitrary row counts,
``E in {64, 128, 256, 512}``, ``top_k in {4, 8, 10, 16}``, ``bits in {2,3,4,5,6,8}``,
``group_size in {32, 64}``, M5 NAX/MPP, M1-M4 SIMD, and M5 Ultra ``split_k``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mtplx.kernels import launch_cuts, v3_affine_panel
from mtplx.kernels.expert_block import front, tail
from mtplx.kernels.expert_block.geometry import Geometry, pack
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "expert_block_v3_panel"

_DOWN_SHARED_HEADER = """
struct V3DownSharedDesc {
  uint32_t M;
  uint32_t routed_K;
  uint32_t N;
  uint32_t top_k;
  uint32_t num_experts;
  uint32_t shared_K;
  uint32_t flags;   // bit 0: add residual
  uint32_t reserved;
};
"""

_DECODE_DOWN_SHARED_BODY = _METAL["_DECODE_DOWN_SHARED_BODY"]


@lru_cache(maxsize=64)
def _decode_down_shared_kernel(dtype: mx.Dtype, r_bits: int, r_gs: int, s_bits: int, s_gs: int):
    tag = f"{v3_affine_panel._dtype_tag(dtype)}_rb{r_bits}g{r_gs}_sb{s_bits}g{s_gs}"
    header = (
        v3_affine_panel._v3_preamble(
            use_mpp=False,
            dtype=dtype,
            split_out=0,
            need_sg8x8=False,
        )
        + _DOWN_SHARED_HEADER
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_eb_down_shared_{tag}",
        input_names=[
            "routed_h",
            "down_w",
            "down_s",
            "down_b",
            "topk_expert_ids",
            "router_weights",
            "shared_h",
            "sd_w",
            "sd_s",
            "sd_b",
            "shared_logit",
            "residual",
            "desc_u32",
        ],
        output_names=["out"],
        header=header,
        source=_DECODE_DOWN_SHARED_BODY,
    )


@lru_cache(maxsize=256)
def _down_shared_desc(
    m: int,
    routed_k: int,
    n: int,
    top_k: int,
    experts: int,
    shared_k: int,
    has_res: int,
) -> mx.array:
    return mx.array(
        [int(m), int(routed_k), int(n), int(top_k), int(experts), int(shared_k), int(has_res), 0],
        dtype=mx.uint32,
    )


def supports_geometry(g: Geometry) -> tuple[bool, str | None]:
    """Check whether ``Geometry`` is supported by the V3 pure-Metal affine panel."""
    if g.dtype not in v3_affine_panel.SUPPORTED_DTYPES:
        return False, f"unsupported dtype {g.dtype}"
    for name, prod in (
        ("routed_in", g.routed_in),
        ("routed_up", g.routed_up),
        ("routed_down", g.routed_down),
    ):
        if prod.packing.bits not in v3_affine_panel.SUPPORTED_BITS:
            return False, f"{name} bits {prod.packing.bits} not in {v3_affine_panel.SUPPORTED_BITS}"
        if prod.packing.group not in v3_affine_panel.SUPPORTED_GROUP_SIZES:
            return False, f"{name} group_size {prod.packing.group} not in {v3_affine_panel.SUPPORTED_GROUP_SIZES}"
        if prod.inputs % prod.packing.group != 0:
            return False, f"{name} inputs {prod.inputs} not divisible by group_size {prod.packing.group}"
    if g.routed_in.packing != g.routed_up.packing:
        return False, "routed gate and up packings differ"
    return True, None


def routed_v3_panel(
    block: Any,
    g: Geometry,
    flat_x: mx.array,
    expert_ids: mx.array,
    scores: mx.array,
    residual: Optional[mx.array] = None,
    *,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: v3_affine_panel.V3DeviceProfile | None = None,
) -> mx.array:
    """Run routed gate+up+SwiGLU and routed down+weighted-sum (+ optional residual) via V3 pure-Metal."""
    routed_mod = block.switch_mlp
    return v3_affine_panel.moe_affine_swiglu_block(
        flat_x,
        gate_proj=pack(routed_mod.gate_proj),
        up_proj=pack(routed_mod.up_proj),
        down_proj=pack(routed_mod.down_proj),
        topk_expert_ids=expert_ids,
        router_weights=scores,
        bits=g.routed_in.packing.bits,
        group_size=g.routed_in.packing.group,
        down_bits=g.routed_down.packing.bits,
        down_group_size=g.routed_down.packing.group,
        residual=residual,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )


def forward_v3_panel(
    block: Any,
    g: Geometry,
    h: Optional[mx.array],
    x: mx.array,
    *,
    plan: Any | None = None,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: v3_affine_panel.V3DeviceProfile | None = None,
) -> mx.array:
    """Compute ``h + block(x)`` (or ``block(x)`` when ``h is None``) using the V3 affine panel MoE."""
    orig_shape = tuple(x.shape)
    rows = int(x.size // g.hidden)
    flat = x.reshape(rows, g.hidden)

    if plan is not None and getattr(plan, "front", None) is not None:
        logits, shared_logit, shared_h = front.launch(block, g, plan.front, flat)[:3]
    else:
        logits, shared_logit, shared_h = front.library(block, g, flat)[:3]
    if plan is not None and getattr(plan, "tail", False):
        expert_ids, scores = tail.launch(g, logits)[:2]
    else:
        expert_ids, scores = tail.library(g, logits)[:2]

    prof = profile if profile is not None else v3_affine_panel.detect_device_profile(use_mpp_override=use_mpp)
    total_picks = rows * g.top_k
    use_fused_4launch = (
        mode != "panel"
        and total_picks < 4 * g.experts
        and (split_k is None or int(split_k) == 1)
        and g.shared_down.packing.bits in v3_affine_panel.SUPPORTED_BITS
        and g.shared_down.packing.group in v3_affine_panel.SUPPORTED_GROUP_SIZES
        and g.shared_inter % g.shared_down.packing.group == 0
    )

    if use_fused_4launch:
        n_blocks = (g.hidden + 1) // 2
        eff_sk = v3_affine_panel.select_split_k(
            n_blocks * rows,
            g.routed_down.inputs // g.routed_down.packing.group,
            profile=prof,
            split_k_override=split_k,
        )
        use_fused_4launch = eff_sk == 1

    if use_fused_4launch:
        routed_mod = block.switch_mlp
        gw, gs, gb = pack(routed_mod.gate_proj)
        uw, us, ub = pack(routed_mod.up_proj)
        dw, ds, db = pack(routed_mod.down_proj)
        sdw, sds, sdb = pack(block.shared_expert.down_proj)

        routed_h = v3_affine_panel.moe_affine_gate_up_swiglu(
            flat,
            gw,
            gs,
            gb,
            uw,
            us,
            ub,
            expert_ids,
            bits=g.routed_in.packing.bits,
            group_size=g.routed_in.packing.group,
            mode="decode",
            split_k=1,
            use_mpp=use_mpp,
            profile=prof,
        )
        ids_u32 = expert_ids.reshape(rows, g.top_k)
        if ids_u32.dtype != mx.uint32:
            ids_u32 = ids_u32.astype(mx.uint32)
        rw_f32 = scores.reshape(rows, g.top_k)
        if rw_f32.dtype != mx.float32:
            rw_f32 = rw_f32.astype(mx.float32)
        sl_f32 = shared_logit.reshape(rows)
        if sl_f32.dtype != mx.float32:
            sl_f32 = sl_f32.astype(mx.float32)
        has_res = h is not None
        if has_res:
            res_cast = h if h.dtype == g.dtype else h.astype(g.dtype)
            res_buf = mx.contiguous(res_cast.reshape(rows, g.hidden))
        else:
            res_buf = v3_affine_panel._dummy_res_buf(g.dtype)

        r_bits = g.routed_down.packing.bits
        r_gs = g.routed_down.packing.group
        s_bits = g.shared_down.packing.bits
        s_gs = g.shared_down.packing.group
        desc = _down_shared_desc(rows, g.inter, g.hidden, g.top_k, g.experts, g.shared_inter, 1 if has_res else 0)
        n_blocks = (g.hidden + 1) // 2
        out = _decode_down_shared_kernel(g.dtype, r_bits, r_gs, s_bits, s_gs)(
            inputs=[
                routed_h,
                dw,
                ds,
                db,
                ids_u32,
                rw_f32,
                shared_h.reshape(rows, g.shared_inter),
                sdw,
                sds,
                sdb,
                sl_f32,
                res_buf,
                desc,
            ],
            template=[("R_BITS", r_bits), ("R_GS", r_gs), ("S_BITS", s_bits), ("S_GS", s_gs)],
            grid=(n_blocks * 64, rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(rows, g.hidden)],
            output_dtypes=[g.dtype],
        )[0]
    else:
        shared_raw = block.shared_expert.down_proj(shared_h.reshape(1, rows, g.shared_inter)).reshape(rows, g.hidden)
        shared_y = mx.sigmoid(shared_logit.reshape(rows, 1)) * shared_raw
        combined_residual = shared_y if h is None else (h.reshape(rows, g.hidden) + shared_y)

        out = routed_v3_panel(
            block,
            g,
            flat,
            expert_ids,
            scores,
            residual=combined_residual,
            mode=mode,
            split_k=split_k,
            use_mpp=use_mpp,
            profile=prof,
        )
    launch_cuts.engaged(CUT)
    return out.reshape(orig_shape)


def verify_parity_against_oracle(
    block: Any,
    g: Geometry,
    x: mx.array,
    h: Optional[mx.array] = None,
    *,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    proj_weight: Optional[mx.array] = None,
) -> dict[str, float]:
    """Measure max_abs_err, cosine similarity, and optional logit KL vs stock oracle."""
    from mtplx.kernels.expert_block import stock

    ref = stock(block, x)
    if h is not None:
        ref = h + ref
    got = forward_v3_panel(block, g, h, x, mode=mode, split_k=split_k, use_mpp=use_mpp)
    mx.eval(ref, got)

    ref_f = ref.astype(mx.float32).reshape(-1)
    got_f = got.astype(mx.float32).reshape(-1)
    diff = mx.abs(ref_f - got_f)
    max_abs = float(mx.max(diff).item())
    mean_abs = float(mx.mean(diff).item())
    rmse = float(mx.sqrt(mx.mean(diff * diff)).item())
    dot = float(mx.sum(ref_f * got_f).item())
    norm_r = float(mx.sqrt(mx.sum(ref_f * ref_f)).item())
    norm_g = float(mx.sqrt(mx.sum(got_f * got_f)).item())
    cos = dot / max(norm_r * norm_g, 1e-30)

    result: dict[str, float] = {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "rmse": rmse,
        "cosine_sim": cos,
    }
    if proj_weight is not None:
        w_f = proj_weight.astype(mx.float32)
        r2 = ref.astype(mx.float32).reshape(-1, g.hidden)
        g2 = got.astype(mx.float32).reshape(-1, g.hidden)
        r_norm = r2 * mx.rsqrt(mx.mean(r2 * r2, axis=-1, keepdims=True) + 1e-6)
        g_norm = g2 * mx.rsqrt(mx.mean(g2 * g2, axis=-1, keepdims=True) + 1e-6)
        logits_ref = r_norm @ w_f.T
        logits_got = g_norm @ w_f.T
        log_p = nn.log_softmax(logits_ref, axis=-1)
        log_q = nn.log_softmax(logits_got, axis=-1)
        p = mx.exp(log_p)
        kl = mx.mean(mx.sum(p * (log_p - log_q), axis=-1))
        mx.eval(kl)
        result["logit_kl"] = float(kl.item())
    return result


launch_cuts.register(
    CUT,
    "C",
    "route expert_block through V3 pure-Metal affine grouped panel (M5 MPP & M1-M4 SIMD, split-K)",
    v3_affine_panel._probe_v3_affine_panel,
)

__all__ = [
    "CUT",
    "forward_v3_panel",
    "routed_v3_panel",
    "supports_geometry",
    "verify_parity_against_oracle",
]
