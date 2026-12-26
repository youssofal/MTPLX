"""Fused routed-expert GLU decode kernels for qwen4_exp (M=1).

The step's MoE cost (8.0ms of 21.9, ablation 2026-08-27) is dependency-gap
serialization: the per-layer chain (gate_up -> silu*mul -> down -> weighted
sum) queues ~5 dependent kernels whose boundaries each pay scheduler
latency, while the kernels themselves already run at 68-99%% of wire when
back-to-back (microbench receipt). These two kernels collapse the chain to
TWO dispatches per layer:

  A) moe_glu_h:   h[e, j]  = silu(gate_e . x) * (up_e . x)   (fused gu pack)
  B) moe_down_y:  y[d]     = sum_e w_e * (down_e[d, :] . h[e, :])

Weights are the sanitize-fused 4-bit affine gu pack ([E, 2N, K/8] uint32,
scales/biases [E, 2N, K/gs]) and the stock down pack. bits=4 only;
group_size is a kernel template (32 and 64 are the shipped forges — the
2026-08-27 01:35 reforge moved the family pack from g32 to g64 and silently
disarmed the g32-hardcoded first cut of these kernels, so the group size now
travels with the pack). Anything else falls back to the stock path. Built
in-house on the affine dequant contract (w = scale*q + bias, little-endian
nibbles), with mlx's quantized.h as the reference for the packing order
(Apache-2.0, upstream dependency)."""

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import device_threadgroup_cap

_METAL = metal_beside(__file__)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# One simdgroup per (expert, inter-row): dots gate row j and up row N+j over
# K, groups strided lane -> lane+32. BITS=4 hardcoded; GS is a template.
_SRC_A = _METAL["_SRC_A"]

# One simdgroup per output dim d: for each expert, dot down_e[d, :n_inter]
# with h[e], scale by router weight, accumulate. Lane-strided over k with the
# group index derived per value, so the same body serves any GS.
_SRC_B = _METAL["_SRC_B"]


# ---- M-batched verify variants (M = 2..4, the MTP verify widths) ----------
#
# FALSIFIED 2026-08-31 (like the M=1 pair before it, g64 pack, -5% AR): the
# serve ABBA quad on Flash-Next Bare-Speed read fused -16.7%/-6.9%
# (prose/code, pair 1) and -8.7%/-13.3% (pair 2) vs the stock gather chain
# at greedy — the scalar nibble-unpack inner loop loses more to MLX's tuned
# gather_qmm than the removed dispatch gaps recover, even at 4x grid fill.
# Receipts: SPEEDWAR-20260831/moe-verify-ab/. The lane stays dark
# (MTPLX_FUSED_MOE_VERIFY) as the wiring platform for a future fast inner
# loop (vectorized loads / simdgroup tiles / #242-style int8 tiling); do
# not re-arm without a new inner-loop hypothesis.
#
# Original rationale: the M=1 pair above removed the dependency-gap
# serialization from AR decode (8.0 ms of the 21.9 ms step, ablation
# 2026-08-27). The M=4 verify forward pays the same gaps inside the 23 ms
# verify_hidden_eval wall (round anatomy 2026-08-31). These variants run
# the SAME per-(token, expert, row) dot math — same group striding, same
# fma order, same simd_sum — so each token's rows are bit-identical to the
# M=1 kernel applied per token; only the grid grows (M*topk*n_inter
# simdgroups vs N=640 gathers).

_SRC_A_M = _METAL["_SRC_A_M"]

_SRC_B_M = _METAL["_SRC_B_M"]


@lru_cache(maxsize=2)
def _kernel_a():
    return mx.fast.metal_kernel(
        name="mtplx_moe_glu_h",
        input_names=["x", "gw", "gs", "gb", "experts"],
        output_names=["h"],
        header=_HEADER,
        source=_SRC_A,
    )


@lru_cache(maxsize=2)
def _kernel_a_m():
    return mx.fast.metal_kernel(
        name="mtplx_moe_glu_h_m",
        input_names=["x", "gw", "gs", "gb", "experts"],
        output_names=["h"],
        header=_HEADER,
        source=_SRC_A_M,
    )


@lru_cache(maxsize=2)
def _kernel_b_m():
    return mx.fast.metal_kernel(
        name="mtplx_moe_down_y_m",
        input_names=["h", "dw", "ds", "db", "experts", "rw"],
        output_names=["y"],
        header=_HEADER,
        source=_SRC_B_M,
    )


@lru_cache(maxsize=2)
def _kernel_b():
    return mx.fast.metal_kernel(
        name="mtplx_moe_down_y",
        input_names=["h", "dw", "ds", "db", "experts", "rw"],
        output_names=["y"],
        header=_HEADER,
        source=_SRC_B,
    )


def moe_glu_supported(
    hidden: int,
    n_inter: int,
    *,
    gu_group_size: int,
    dn_group_size: int,
    bits: int = 4,
) -> bool:
    """Hardware capability gate for 4-bit affine fused MoE GLU decode/verify."""

    h = int(hidden)
    ni = int(n_inter)
    g_gu = int(gu_group_size)
    g_dn = int(dn_group_size)
    if int(bits) != 4 or h <= 0 or ni <= 0:
        return False
    if g_gu <= 0 or g_gu % 8 != 0 or g_dn <= 0 or g_dn % 8 != 0:
        return False
    return h % g_gu == 0 and ni % g_dn == 0


def moe_glu_decode(
    x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, experts, route_w,
    *, gu_group_size=32, dn_group_size=32,
):
    """x [K] bf16/fp16; gu pack [E, 2*Ni, ...]; down pack [E, D, ...];
    experts uint32 [topk]; route_w float32 [topk]. Returns y [D].
    Group sizes travel with the pack; bits stay 4."""
    k_dim = int(x.shape[-1])
    n_inter = int(gu_w.shape[1]) // 2
    topk = int(experts.shape[0])
    dmodel = int(dn_w.shape[1])
    if not moe_glu_supported(
        k_dim, n_inter, gu_group_size=gu_group_size, dn_group_size=dn_group_size
    ):
        raise ValueError(
            f"group sizes must divide the dot lengths (gu {gu_group_size} over "
            f"K {k_dim}, dn {dn_group_size} over n_inter {n_inter})"
        )
    tg = 1024 if device_threadgroup_cap() >= 1024 else 256
    num_sg = tg // 32
    ka = _kernel_a()
    rows = topk * n_inter
    tgs = (rows + num_sg - 1) // num_sg
    (h,) = ka(
        inputs=[x, gu_w, gu_s, gu_b, experts],
        template=[
            ("T", x.dtype),
            ("K_C", k_dim),
            ("n_inter_c", n_inter),
            ("topk_c", topk),
            ("GS_GU", int(gu_group_size)),
            ("TG", tg),
        ],
        grid=(tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(topk, n_inter)],
        output_dtypes=[x.dtype],
    )
    kb = _kernel_b()
    tgs_b = (dmodel + num_sg - 1) // num_sg
    (y,) = kb(
        inputs=[h, dn_w, dn_s, dn_b, experts, route_w],
        template=[
            ("T", x.dtype),
            ("dmodel_c", dmodel),
            ("n_inter_c", n_inter),
            ("topk_c", topk),
            ("GS_DN", int(dn_group_size)),
            ("TG", tg),
        ],
        grid=(tgs_b * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(dmodel,)],
        output_dtypes=[x.dtype],
    )
    return y


def moe_glu_verify(
    x2, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, experts, route_w,
    *, gu_group_size=32, dn_group_size=32,
):
    """M-batched fused MoE GLU for the verify widths.

    x2 [M, K] bf16/fp16 (M = 2..4); experts uint32 [M*topk] (token-major);
    route_w float32 [M*topk]. Returns y [M, D]. Each token's rows are
    computed with the exact per-row math of moe_glu_decode, so a token's
    output is bit-identical to running the M=1 kernel on its row alone.
    """
    m_rows = int(x2.shape[0])
    k_dim = int(x2.shape[-1])
    n_inter = int(gu_w.shape[1]) // 2
    topk = int(experts.shape[0]) // m_rows
    dmodel = int(dn_w.shape[1])
    if not moe_glu_supported(
        k_dim, n_inter, gu_group_size=gu_group_size, dn_group_size=dn_group_size
    ):
        raise ValueError(
            f"group sizes must divide the dot lengths (gu {gu_group_size} over "
            f"K {k_dim}, dn {dn_group_size} over n_inter {n_inter})"
        )
    tg = 1024 if device_threadgroup_cap() >= 1024 else 256
    num_sg = tg // 32
    ka = _kernel_a_m()
    rows = m_rows * topk * n_inter
    tgs = (rows + num_sg - 1) // num_sg
    (h,) = ka(
        inputs=[x2, gu_w, gu_s, gu_b, experts],
        template=[
            ("T", x2.dtype),
            ("K_C", k_dim),
            ("n_inter_c", n_inter),
            ("topk_c", topk),
            ("m_rows_c", m_rows),
            ("GS_GU", int(gu_group_size)),
            ("TG", tg),
        ],
        grid=(tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, topk, n_inter)],
        output_dtypes=[x2.dtype],
    )
    kb = _kernel_b_m()
    tgs_b = (m_rows * dmodel + num_sg - 1) // num_sg
    (y,) = kb(
        inputs=[h, dn_w, dn_s, dn_b, experts, route_w],
        template=[
            ("T", x2.dtype),
            ("dmodel_c", dmodel),
            ("n_inter_c", n_inter),
            ("topk_c", topk),
            ("m_rows_c", m_rows),
            ("GS_DN", int(dn_group_size)),
            ("TG", tg),
        ],
        grid=(tgs_b * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_rows, dmodel)],
        output_dtypes=[x2.dtype],
    )
    return y
