"""Normalize the gated query and key projections into the head layout used by rotary attention."""

from collections import defaultdict
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, verify_cut

CUT = "verify_qk_norm"


@lru_cache(maxsize=1)
def _join_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_verify_qk_norm",
        input_names=["q_gate", "k", "q_weight", "k_weight", "eps"],
        output_names=["joined"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool query = group < HQ;
            const device T *src = query ? q_gate + (row * HQ + group) * (2 * D)
                                        : k + (row * HK + group - HQ) * D;
            const device T *weight = query ? q_weight : k_weight;
            device T *dst = joined + (group * ROWS + row) * D;
            threadgroup float partials[32];
            const uint base = lane * 4;
            T x[4];
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                x[i] = src[base + i];
                const float value = float(x[i]);
                acc += value * value;
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < D / 128 ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4; ++i) {
                dst[base + i] = weight[base + i] * T(float(x[i]) * partials[0]);
            }
        """,
    )


def rotate(attn, q_gate, keys, offset):
    rows = q_gate.shape[1]
    width = attn.q_norm.weight.size
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    (joined,) = _join_kernel()(
        inputs=[q_gate, keys, attn.q_norm.weight, attn.k_norm.weight, float(attn.q_norm.eps)],
        template=[("T", q_gate.dtype), ("D", width), ("HQ", hq), ("HK", hk), ("ROWS", rows)],
        grid=(width // 4, rows, hq + hk), threadgroup=(width // 4, 1, 1),
        output_shapes=[(1, hq + hk, rows, width)], output_dtypes=[q_gate.dtype],
    )
    rotated = attn.rope(joined, offset=offset)
    return rotated[:, :hq], rotated[:, hq:]


def _stock(attn, q_gate, keys, offset):
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    rows, d = q_gate.shape[1], attn.q_norm.weight.size
    q = q_gate.reshape(1, rows, hq, 2 * d)[..., :d]
    k = keys.reshape(1, rows, hk, d)
    return (attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=offset),
            attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=offset))


def _cases(attn, rows):
    width, dtype = attn.q_norm.weight.size, attn.q_norm.weight.dtype
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    q_key, k_key = mx.random.split(mx.random.key(5300 + rows), 2)
    q = mx.random.normal((1, rows, 2 * hq * width), key=q_key).astype(dtype)
    k = mx.random.normal((1, rows, hk * width), key=k_key).astype(dtype)
    return [(q, k, mx.array(0, mx.int32)), (q * 6, k * 8, mx.array(65535, mx.int32))]


def install(attentions, proofs):
    from mtplx.attention_split import _attention_has_gated_q_proj
    from mtplx.dense_mrope import DenseMRopeAdapter

    if not launch_cuts.serves(CUT):
        return
    groups = defaultdict(list)
    for attn in attentions:
        rope = getattr(attn, "rope", None)
        if isinstance(rope, DenseMRopeAdapter):
            rope = rope.inner
        q, k = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
        if (not _attention_has_gated_q_proj(attn) or type(q) is not nn.RMSNorm or type(k) is not nn.RMSNorm
                or q.weight.shape != k.weight.shape or q.weight.ndim != 1 or q.weight.dtype != k.weight.dtype
                or q.weight.dtype not in (mx.bfloat16, mx.float16) or q.eps != k.eps
                or q.weight.size % 128 or not 128 <= q.weight.size <= 4096 or type(rope) is not nn.RoPE):
            launch_cuts.declined(CUT, "query/key normalization or rotary geometry")
            continue
        shape = (attn.num_attention_heads, attn.num_key_value_heads, q.weight.size, str(q.weight.dtype),
                 q.eps, rope.dims, rope.traditional, rope.base, rope.scale, type(attn.rope).__name__)
        groups[shape].append(attn)
    for shape, modules in groups.items():
        widths = verify_cut.proven_widths(CUT, shape, modules, _stock, rotate, _cases, proofs)
        for attn in modules:
            attn._mtplx_verify_qk_widths = widths


def output(attn, q_gate, keys, offset):
    if not verify_cut.applies(CUT, getattr(attn, "_mtplx_verify_qk_widths", None), q_gate):
        return None
    width = attn.q_norm.weight.size
    if (q_gate.dtype != attn.q_norm.weight.dtype or keys.dtype != q_gate.dtype
            or q_gate.shape[-1] != 2 * attn.num_attention_heads * width
            or tuple(keys.shape) != (1, q_gate.shape[1], attn.num_key_value_heads * width)):
        launch_cuts.declined(CUT, "projected query/key layout or dtype")
        return None
    launch_cuts.engaged(CUT)
    return rotate(attn, q_gate, keys, offset)


launch_cuts.register(CUT, "A", "normalize the gated queries and keys together before one rotary call",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     replay_markers=("mtplx_verify_qk_norm_",))
