"""A verify layer's residual sum and its RMS-normalized rows in one launch."""

from collections import defaultdict
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, verify_cut

CUT = "residual_norm"


def stock(norm, x, residual):
    h = x + residual
    return h, norm(h)


@lru_cache(maxsize=None)
def _kernel(name):
    return mx.fast.metal_kernel(
        name=name, input_names=["left", "right", "weight", "epsilon"], output_names=["added", "normalized"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint feature = 4 * lane;
            const uint start = threadgroup_position_in_grid.y * WIDTH;
            const uint warp = simdgroup_index_in_threadgroup;
            threadgroup float partial[GROUPS];
            T row[STRIPS][4];
            float squares = 0;
            for (uint strip = 0; strip < STRIPS; ++strip) {
                uint col = strip * THREADS * 4 + feature;
                if (col >= WIDTH) break;
                for (uint j = 0; j < 4; ++j) {
                    T value = left[start + col + j] + right[start + col + j];
                    row[strip][j] = value;
                    float v = float(value);
                    squares += v * v;
                }
            }
            float sum = simd_sum(squares);
            if (thread_index_in_simdgroup == 0) partial[warp] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0) {
                float total = simd_sum(lane < GROUPS ? partial[lane] : 0.0f);
                if (lane == 0) partial[0] = metal::precise::rsqrt(total / float(WIDTH) + epsilon);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint strip = 0; strip < STRIPS; ++strip) {
                uint col = strip * THREADS * 4 + feature;
                if (col >= WIDTH) break;
                for (uint j = 0; j < 4; ++j) {
                    T v = row[strip][j];
                    added[start + col + j] = v;
                    normalized[start + col + j] = weight[col + j] * T(float(v) * partial[0]);
                }
            }
        """,
    )


def add_rows(norm, x, residual, *, draft=False):
    """Round the sum before its RMS reduction and round again before multiplying the weight."""
    weight, eps = norm.weight, norm.eps
    name = "mtplx_draft_residual_rows" if draft else "mtplx_verify_residual_rows"
    width = weight.size
    if (x.ndim < 2 or weight.ndim != 1 or not width or width % 128 or x.shape[-1] != width
            or x.shape != residual.shape or x.dtype != weight.dtype or residual.dtype != x.dtype
            or x.dtype not in (mx.bfloat16, mx.float16)):
        raise ValueError("residual rows require matching 16-bit inputs and complete SIMD groups")
    threads = min(1024, width // 4)
    strips = (width + 4 * threads - 1) // (4 * threads)
    return tuple(_kernel(name)(
        inputs=[x, residual, weight, float(eps)],
        template=[("T", x.dtype), ("WIDTH", width), ("THREADS", threads), ("STRIPS", strips), ("GROUPS", threads // 32)],
        grid=(threads, x.size // width, 1), threadgroup=(threads, 1, 1),
        output_shapes=[x.shape, x.shape], output_dtypes=[x.dtype, x.dtype],
    ))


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
        if (type(norm) is not nn.RMSNorm or norm.weight.ndim != 1 or not norm.weight.size or norm.weight.size % 128
                or norm.weight.dtype not in (mx.bfloat16, mx.float16)):
            launch_cuts.declined(CUT, "block norm is outside the fused RMS norm contract")
            continue
        groups[(norm.weight.size, str(norm.weight.dtype), float(norm.eps))].append(norm)
    for shape, norms in groups.items():
        widths = verify_cut.proven_widths(CUT, shape, norms, stock, add_rows, _cases, proofs)
        for norm in norms:
            norm._mtplx_residual_norm_widths = widths


def output(norm, x, residual):
    if not verify_cut.applies(CUT, getattr(norm, "_mtplx_residual_norm_widths", None), x):
        return None
    if (x.shape != residual.shape or x.dtype != residual.dtype or x.dtype != norm.weight.dtype
            or x.shape[-1] != norm.weight.size or norm.weight.size % 128):
        launch_cuts.declined(CUT, "residual layout or dtype")
        return None
    launch_cuts.engaged(CUT)
    return add_rows(norm, x, residual)


launch_cuts.register(CUT, "A", "the rounded residual sum and its block RMS norm in one launch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=lambda h: install(h.layers, h.proofs), replay_markers=("mtplx_verify_residual_rows_",))
