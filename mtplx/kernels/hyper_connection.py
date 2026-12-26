"""Fused hyper-connection (GatedResidual) read kernel for qwen4_exp decode.

The eager read chain is ~9 tiny kernels (grouped RMS norm, down-proj qmv,
silu, up-proj, sigmoid, reshape/mul/mean, inject qmv, sigmoid) issued twice
per layer per decode step — almost all launch overhead and underfilled grids
for ``[HC*D, R]`` projections. This kernel runs the whole read for one row
in ONE dispatch: one threadgroup per row, 1024 threads, ``normed`` staged in
threadgroup memory (e.g. 16 KiB at ``(4, 2048, 256)``, 20 KiB at
``(4, 2560, 320)``, gated by the 32 KiB Metal TG cap).

Float discipline mirrors the module chain: f32 accumulation with bf16 casts
at each op boundary (norm output, each Linear output, /hc, activations, the
mul). Not bit-identical to the eager chain (dot-product lane order differs
from MLX's matmul tiling) but within bf16 ulp noise; gate adoption on the
parity probe + downstream KLD/exactness harness, not on bitwise equality.

Weights are the module's bf16 tensors (hc mixes ship unquantized in the
current packs). Quantized hc weights fall back to the eager path.
"""

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .hc_prefill import device_threadgroup_cap

_METAL = metal_beside(__file__)

HC = 4

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SOURCE = _METAL["_SOURCE"]


def hyper_read_supported(
    hc: int,
    hidden: int,
    lowrank: int,
    *,
    elem_bytes: int = 2,
) -> bool:
    """Hardware capability gate: TG staging must fit inside 32 KiB."""

    hc_i = int(hc)
    d_i = int(hidden)
    r_i = int(lowrank)
    if hc_i < 2 or hc_i > 32 or d_i <= 0 or r_i <= 0:
        return False
    tg_bytes = (hc_i * d_i * int(elem_bytes)) + (r_i * 4) + ((32 + hc_i) * 4)
    return tg_bytes <= 32768


@lru_cache(maxsize=2)
def _kernel(has_inject: bool):
    return mx.fast.metal_kernel(
        name=f"mtplx_hyper_read_{'inj' if has_inject else 'mix'}",
        input_names=["x", "gamma", "wd", "wu", "wi"],
        output_names=["mixed", "inject"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=True,
    )


def fused_hyper_read(x2d, gamma, wd, wu, wi=None, *, hc=None, hidden=None, lowrank=None):
    """x2d: [S, HC*D] 16-bit rows. Returns (mixed [S, D], inject [S, HC]);
    inject is meaningful only when wi is given."""
    if x2d.ndim != 2:
        raise ValueError(f"hyper_read expects 2D x2d [S, HC*D], got shape={tuple(x2d.shape)}")
    S = int(x2d.shape[0])
    hcd = int(x2d.shape[1])
    has_inject = wi is not None
    if hc is None:
        if has_inject:
            hc = int(wi.shape[0])
        elif hidden is not None and int(hidden) > 0 and hcd % int(hidden) == 0:
            hc = hcd // int(hidden)
        else:
            hc = HC
    else:
        hc = int(hc)
    if hidden is None:
        if hc <= 0 or hcd % hc != 0:
            raise ValueError(f"hyper width {hcd} is not divisible by hc={hc}")
        hidden = hcd // hc
    else:
        hidden = int(hidden)
    lowrank_i = int(wd.shape[0]) if lowrank is None else int(lowrank)
    if (
        hcd != hc * hidden
        or int(gamma.size) != hcd
        or tuple(int(d) for d in wd.shape) != (lowrank_i, hcd)
        or tuple(int(d) for d in wu.shape) != (hcd, lowrank_i)
        or (has_inject and tuple(int(d) for d in wi.shape) != (hc, hcd))
    ):
        raise ValueError(
            f"hyper_read shape mismatch for hc={hc}, hidden={hidden}, lowrank={lowrank_i}, width={hcd}"
        )
    elem_bytes = 2 if x2d.dtype in (mx.bfloat16, mx.float16) else 4
    if not hyper_read_supported(hc, hidden, lowrank_i, elem_bytes=elem_bytes):
        raise ValueError(
            f"hyper_read exceeds TG capability: hc={hc}, hidden={hidden}, lowrank={lowrank_i}"
        )
    tg = 1024 if device_threadgroup_cap() >= 1024 else 256
    k = _kernel(has_inject)
    outs = k(
        inputs=[x2d, gamma, wd, wu, wi if has_inject else gamma],
        template=[
            ("T", x2d.dtype),
            ("HAS_INJECT", 1 if has_inject else 0),
            ("HC", hc),
            ("D", hidden),
            ("R", lowrank_i),
            ("TG", tg),
        ],
        grid=(tg, S, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(S, hidden), (S, hc)],
        output_dtypes=[x2d.dtype, x2d.dtype],
    )
    return outs[0], outs[1]
