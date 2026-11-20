"""Normalize the gated query and key projections into the head layout used by rotary attention."""

from collections import defaultdict
from dataclasses import astuple

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, library_source, paired_norm, parallel_projections, verify_cut
from .expert_block.geometry import Unfit, dense_product, pack
from .first_use import gpu_minima

CUT = "verify_qk_norm"
PROJECTIONS = "verify_attention_projections"
NAMES = ("query", "key", "value")


def rotate(attn, q_gate, keys, offset):
    width = attn.q_norm.weight.size
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    joined = paired_norm.join("mtplx_verify_qk_norm", q_gate, keys, attn.q_norm.weight, attn.k_norm.weight,
                              attn.q_norm.eps, hq, hk, first_stride=2 * width, head_major=True)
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
        widths = verify_cut.proven_widths(CUT, shape, modules, _stock, rotate, _cases, proofs,
                                          weights=lambda m: (m.q_norm.weight, m.k_norm.weight))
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


def _projection_plan(first, last, shapes, rows, context, proofs):
    options = {"names": NAMES, "kind": "attention_inputs"}
    shape_key = [str(first[0].scales.dtype), *(astuple(s) for s in shapes), rows, context]

    def check():
        forms, why = parallel_projections.prove(first, shapes, rows, context, **options)
        if forms is not None and last is not first:
            other, why = parallel_projections.prove(last, shapes, rows, context, **options)
            if other != forms:
                return None, why or "the first and last layers select different projection arithmetic"
        return forms, why

    def race(forms):
        def stock(x):
            return tuple(m(x) for m in first)

        def grouped(x):
            return parallel_projections.launch(first, shapes, tuple(forms), x, **options)

        if context == launch_cuts.COMPILED:
            stock, grouped = mx.compile(stock), mx.compile(grouped)
        x = mx.random.normal((1, rows, shapes[0].inputs), key=mx.random.key(141 + rows)).astype(first[0].scales.dtype)
        return gpu_minima(stock, grouped, [x], pinned=[leaf for m in first for leaf in pack(m)])

    return proofs.decide(PROJECTIONS, shape_key, check, race=race)


def install_projections(attentions, proofs):
    if not launch_cuts.serves(PROJECTIONS):
        return
    groups = defaultdict(list)
    for attn in attentions:
        matrices = tuple(getattr(attn, name + "_proj", None) for name in ("q", "k", "v"))
        if any(not hasattr(m, "get") for m in matrices):
            launch_cuts.declined(PROJECTIONS, "attention projections are not affine matrix modules")
            continue
        try:
            shapes = tuple(dense_product(m, n) for m, n in zip(matrices, NAMES))
        except Unfit as exc:
            launch_cuts.declined(PROJECTIONS, str(exc))
            continue
        dtype = matrices[0].scales.dtype
        if dtype not in (mx.bfloat16, mx.float16) or any(
            m.scales.dtype != dtype or s.inputs != shapes[0].inputs for m, s in zip(matrices, shapes)
        ):
            launch_cuts.declined(PROJECTIONS, "attention projections have incompatible types or input widths")
            continue
        groups[(shapes, dtype)].append((attn, matrices))
    for (shapes, dtype), group in groups.items():
        plans = {}
        for rows in launch_cuts.DECODE_WIDTHS:
            for context in (launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY):
                forms, why = _projection_plan(group[0][1], group[-1][1], shapes, rows, context, proofs)
                if forms is None:
                    launch_cuts.declined(PROJECTIONS, f"install, {rows} rows, {context}: {why}")
                else:
                    plans[rows, context] = tuple(forms)
        for attn, matrices in group:
            attn._mtplx_verify_qkv = (matrices, shapes, dtype, plans)


def project(attn, x):
    bound = getattr(attn, "_mtplx_verify_qkv", None)
    if bound is None or not verify_cut.applies(PROJECTIONS, bound[3], x):
        return None
    matrices, shapes, dtype, plans = bound
    if x.dtype != dtype or x.shape[-1] != shapes[0].inputs:
        launch_cuts.declined(PROJECTIONS, "attention projection input width or dtype")
        return None
    launch_cuts.engaged(PROJECTIONS)
    forms = plans[x.shape[1], launch_cuts.call_context()]
    return parallel_projections.launch(matrices, shapes, forms, x, names=NAMES, kind="attention_inputs")


launch_cuts.register(PROJECTIONS, "A", "independent query, key and value projections packed into one launch",
                     lambda: library_source.products()[1],
                     replay_markers=("mtplx_expert_block_attention_inputs_",))
