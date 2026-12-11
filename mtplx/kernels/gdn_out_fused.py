"""Fused GDN output: SigmoidRMSNormGated + out_proj GEMV in ONE dispatch.

Step 1 of the 2-dispatch GDN ladder (design-gdn-2dispatch.md, 2026-08-27):
the decode-path chain norm -> sigmoid gate -> bf16 cast -> quantized GEMV is
2-3 dependent dispatches per GDN layer x 36 layers. This kernel computes the
48 per-head rms values and the 6144 gated-normed bf16 values cooperatively
into threadgroup memory (12 KB), then each simdgroup dots one out_proj row
(4-bit affine, group size templated) against the threadgroup-resident
values — out_proj is streamed exactly once from DRAM and the intermediate
value vector never round-trips.

Math contract (mirrors SigmoidRMSNormGated + QuantizedLinear exactly, up to
accumulation order): per head h over D=128 dims, rms = rsqrt(mean(x^2)+eps);
normed = x * rms * w[d % 128] (norm weight is per-head-dim, shared across
heads); v = bf16(sigmoid(z) * normed); y[d] = sum_k deq(W[d,k]) * v[k].
The bf16 cast of v BEFORE the dot matches the module boundary (the norm
returns hidden dtype; the projection consumes it).

Wired into GatedDeltaNet via MTPLX_FUSED_GDN_OUT (decode rows only; the
capture-commit stash is upstream of this boundary, so replay never sees it).
"""

from functools import lru_cache

import mlx.core as mx

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# One threadgroup = 512 threads = 16 simdgroups (stays well below the G14
# M2/M3 896-thread register ceiling while filling all GPU cores with 160 TGs).
# Phase 1 (cooperative): per-head sum of squares -> rms[48] (3 heads per SG);
# gated-normed values v[6144] in threadgroup memory. Phase 2: simdgroup sg dots
# out_proj row (tg * 16 + sg), lane-strided over quant groups.
TG_SIMDGROUPS = 16
TG_THREADS = TG_SIMDGROUPS * 32

_SRC = """
    constexpr int K = NH * HD;
    constexpr int GS = GS_C;                  // quant group size
    constexpr int NGROUPS = K / GS;
    constexpr int WPG = GS / 8;               // u32 words per group
    constexpr int NSG = NSG_C;                // simdgroups per threadgroup (8 on M1/M2, 16 on M3+)
    constexpr int TG = NSG * 32;              // 256 on M1/M2, 512 on M3+

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    threadgroup float tg_rms[NH];
    threadgroup T tg_v[K];

    // Phase 1a: per-head sum of squares.
    for (uint h = sg; h < (uint)NH; h += NSG) {
        float part = 0.0f;
        for (uint d = lane; d < (uint)HD; d += 32) {
            const float xv = (float)x[h * HD + d];
            part += xv * xv;
        }
        part = simd_sum(part);
        if (lane == 0) {
            tg_rms[h] = metal::rsqrt(part / (float)HD + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1b: gated-normed values, cast through T (supports sigmoid or silu).
    for (uint i = tid; i < (uint)K; i += TG) {
        const uint h = i / HD;
        const uint d = i % HD;
        const float normed = (float)x[i] * tg_rms[h] * (float)wn[d];
        const float zf = (float)z[i];
        const float g = GATE_SILU
            ? (zf / (1.0f + metal::exp(-zf)))
            : (1.0f / (1.0f + metal::exp(-zf)));
        tg_v[i] = (T)(g * normed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: one simdgroup per output row.
    const uint row = threadgroup_position_in_grid.x * NSG + sg;
    if (row >= (uint)DMODEL) return;
    const device uint32_t* wrow = qw + (size_t)row * (K / 8);
    // scale/bias buffers keep their own dtype (bf16/fp16 in shipped packs) —
    // never retype them through T (T follows x, which is fp32 when the
    // delta kernel hands over float state rows)
    const device auto* srow = qs + (size_t)row * NGROUPS;
    const device auto* brow = qb + (size_t)row * NGROUPS;
    float acc = 0.0f;
    for (int g = lane; g < NGROUPS; g += 32) {
        const float s = (float)srow[g];
        const float b = (float)brow[g];
        const device uint32_t* wg = wrow + g * WPG;
        const int base = g * GS;
        float qacc = 0.0f;
        float vsum = 0.0f;
        for (int wi = 0; wi < WPG; ++wi) {
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 8;
            for (int nib = 0; nib < 8; ++nib) {
                const float vv = (float)tg_v[i0 + nib];
                qacc += (float)((word >> (4 * nib)) & 0xF) * vv;
                vsum += vv;
            }
        }
        acc += s * qacc + b * vsum;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = (T)acc;
    }
"""


def gdn_out_supported(
    num_v_heads: int,
    head_dim: int,
    dmodel: int,
    *,
    group_size: int,
    bits: int = 4,
    elem_bytes: int = 2,
    output_gate_type: str = "sigmoid",
) -> bool:
    """Hardware capability gate for fused GDN norm+gate+out_proj."""

    nh = int(num_v_heads)
    hd = int(head_dim)
    dm = int(dmodel)
    gs = int(group_size)
    if output_gate_type not in ("sigmoid", "silu"):
        return False
    if int(bits) != 4 or nh <= 0 or hd <= 0 or dm <= 0:
        return False
    if gs <= 0 or gs % 8 != 0:
        return False
    k = nh * hd
    if k % gs != 0:
        return False
    tg_bytes = nh * 4 + k * int(elem_bytes)
    return tg_bytes <= 32768


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_out_fused",
        input_names=["x", "z", "wn", "qw", "qs", "qb"],
        output_names=["y"],
        header=_HEADER,
        source=_SRC,
    )


def fused_gdn_out(
    x_row,
    z_row,
    norm_w,
    qw,
    qs,
    qb,
    *,
    group_size=64,
    output_gate_type: str = "sigmoid",
):
    """x_row, z_row: [NH*HD] in bf16/fp16/fp32; norm_w [HD];
    out_proj 4-bit affine pack qw [DMODEL, K/8] u32, qs/qb [DMODEL, K/gs].
    Returns y [DMODEL] in x dtype."""
    k_dim = int(x_row.shape[-1])
    head_dim = int(norm_w.shape[-1])
    if head_dim <= 0 or k_dim % head_dim != 0:
        raise ValueError(f"x width {k_dim} is not divisible by head_dim {head_dim}")
    num_v_heads = k_dim // head_dim
    dmodel = int(qw.shape[0])
    elem_bytes = 2 if x_row.dtype in (mx.bfloat16, mx.float16) else 4
    if not gdn_out_supported(
        num_v_heads,
        head_dim,
        dmodel,
        group_size=int(group_size),
        bits=4,
        elem_bytes=elem_bytes,
        output_gate_type=output_gate_type,
    ):
        raise ValueError(
            f"unsupported gdn_out_fused geometry: nh={num_v_heads}, hd={head_dim}, "
            f"dmodel={dmodel}, group_size={group_size}, gate={output_gate_type!r}"
        )
    from .hc_prefill import device_high_register_threadgroup_cap

    nsg = TG_SIMDGROUPS if int(device_high_register_threadgroup_cap()) >= 1024 else 8
    tg_threads = nsg * 32
    k = _kernel()
    tgs = (dmodel + nsg - 1) // nsg
    (y,) = k(
        inputs=[x_row, z_row, norm_w, qw, qs, qb],
        template=[
            ("T", x_row.dtype),
            ("GS_C", int(group_size)),
            ("NH", num_v_heads),
            ("HD", head_dim),
            ("DMODEL", dmodel),
            ("GATE_SILU", 1 if output_gate_type == "silu" else 0),
            ("NSG_C", nsg),
        ],
        grid=(tgs * tg_threads, 1, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(dmodel,)],
        output_dtypes=[x_row.dtype],
    )
    return y
