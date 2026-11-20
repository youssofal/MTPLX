"""A verify layer's residual sum and its RMS-normalized rows in one launch."""

from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, verify_cut
from .fused_norm import fused_add_rmsnorm, is_fused_add_rmsnorm_eligible

CUT = "residual_norm"


def _stock(norm, x, residual):
    h = x + residual
    return h, norm(h)


def _launch(norm, x, residual):
    return fused_add_rmsnorm(x, residual, norm.weight, norm.eps)


def _cases(norm, rows):
    width, dtype = norm.weight.size, norm.weight.dtype
    keys = mx.random.split(mx.random.key(5100 + rows), 3)
    x, r, small = [mx.random.normal((1, rows, width), key=key).astype(dtype) for key in keys]
    return [(x, r), (x * 60, r * 30), (x, (-x.astype(mx.float32) + small * .01).astype(dtype))]


def install(layers, proofs):
    if not launch_cuts.serves(CUT):
        return
    groups = defaultdict(list)
    for layer in layers:
        norm = getattr(layer, "post_attention_layernorm", None)
        if type(norm) is not nn.RMSNorm or norm.weight.ndim != 1 or norm.weight.dtype not in (mx.bfloat16, mx.float16):
            launch_cuts.declined(CUT, "block norm is outside the fused RMS norm contract")
            continue
        groups[(norm.weight.size, str(norm.weight.dtype), float(norm.eps))].append(norm)
    for shape, norms in groups.items():
        widths = verify_cut.proven_widths(CUT, shape, norms, _stock, _launch, _cases, proofs,
                                          weights=lambda norm: (norm.weight,))
        for norm in norms:
            norm._mtplx_residual_norm_widths = widths


def output(norm, x, residual):
    if not verify_cut.applies(CUT, getattr(norm, "_mtplx_residual_norm_widths", None), x):
        return None
    if not is_fused_add_rmsnorm_eligible(x, residual, norm.weight):
        launch_cuts.declined(CUT, "residual layout or dtype")
        return None
    launch_cuts.engaged(CUT)
    return _launch(norm, x, residual)


launch_cuts.register(CUT, "A", "the rounded residual sum and its block RMS norm in one launch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     replay_markers=("mtplx_add_rmsnorm_",))
