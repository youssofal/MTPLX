"""Normalize the gated query and key projections into the head layout used by rotary attention."""

from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, library_source, paired_norm, parallel_projections, verify_cut
from .expert_block.geometry import Unfit, dense_product

CUT = "verify_qk_norm"
PROJECTIONS = "verify_attention_projections"
ROTARY = "verify_qk_rotary"
NAMES = ("query", "key", "value")


def rotate(attn, q_gate, keys, offset):
    width = attn.q_norm.weight.size
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    rows = q_gate.shape[1]
    if rows == 1:
        # The library selects a distinct signed-position RoPE for one row.
        return _stock(attn, q_gate, keys, offset)
    # Partial RoPE copies its input only when it cannot donate the buffer.
    # Supply a noncontiguous view so the recorded launch list is independent
    # of outstanding references.
    joined = paired_norm.join("mtplx_verify_qk_norm", q_gate, keys, attn.q_norm.weight, attn.k_norm.weight,
                              attn.q_norm.eps, hq, hk, first_stride=2 * width, head_major=False)
    joined = joined.reshape(1, rows, hq + hk, width).transpose(0, 2, 1, 3)
    rotated = attn.rope(joined, offset=offset)
    return rotated[:, :hq], rotated[:, hq:]


def _rotary_settings(rope):
    return (rope.dims, rope.traditional, rope.base, rope.scale)


def _rotary_geometry(rope, width):
    return (type(rope) is nn.RoPE and not rope.traditional and 2 <= rope.dims <= width
            and rope.dims % 2 == 0 and rope.base > 0)


def _fused_rotation(attn, q_gate, keys, offset):
    from mtplx.dense_mrope import DenseMRopeAdapter

    rope = attn.rope
    if isinstance(rope, DenseMRopeAdapter):
        kind, offset = rope.position_plan(offset, q_gate.shape[1])
        if kind != "shift":
            return None
        rope = rope.inner
    proven = getattr(attn, "_mtplx_verify_rotary_settings", None)
    if (not _rotary_geometry(rope, attn.q_norm.weight.size)
            or (proven is not None and _rotary_settings(rope) != proven)):
        return None
    offset = mx.array(offset) if not isinstance(offset, mx.array) else offset
    if offset.size != 1 or offset.dtype != mx.int32:
        return None
    hq, hk = attn.num_attention_heads, attn.num_key_value_heads
    width = attn.q_norm.weight.size
    joined = paired_norm.join(
        "mtplx_verify_norm_rotary", q_gate, keys, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.eps,
        hq, hk, first_stride=2 * width, head_major=True, rotary=(rope, offset.reshape(())),
    )
    return joined[:, :hq], joined[:, hq:]


def _stock(attn, q_gate, keys, offset):
    from mtplx.attention_split import _stock_rotated_qk
    q = q_gate.reshape(*q_gate.shape[:2], attn.num_attention_heads, -1)[..., :attn.q_norm.weight.size]
    return _stock_rotated_qk(attn, q, keys, offset)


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

    prove_norm, prove_rotary = launch_cuts.serves(CUT), launch_cuts.serves(ROTARY)
    if not (prove_norm or prove_rotary):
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
        widths = (verify_cut.proven_widths(CUT, shape, modules, _stock, rotate, _cases, proofs,
                                           widths=tuple(n for n in launch_cuts.DECODE_WIDTHS if n > 1))
                  if prove_norm else frozenset())
        fast = frozenset()
        rope = modules[0].rope
        rope = rope.inner if isinstance(rope, DenseMRopeAdapter) else rope
        if prove_rotary:
            if _rotary_geometry(rope, shape[2]):
                def positions(module, rows):
                    cases = _cases(module, rows)
                    q, k, _ = cases[0]
                    return [*cases, (q, k, mx.array(-2, mx.int32)), (q, k, mx.array(262133, mx.int32))]
                fast = verify_cut.proven_widths(ROTARY, shape, modules, _stock, _fused_rotation, positions, proofs)
            else:
                launch_cuts.declined(ROTARY, "rotary pairing or dimensions")
        for attn in modules:
            attn._mtplx_verify_qk_widths = widths
            attn._mtplx_verify_rotary_widths = fast
            attn._mtplx_verify_rotary_settings = _rotary_settings(rope)


def output(attn, q_gate, keys, offset):
    fused = verify_cut.applies(ROTARY, getattr(attn, "_mtplx_verify_rotary_widths", None), q_gate)
    norm = verify_cut.applies(CUT, getattr(attn, "_mtplx_verify_qk_widths", None), q_gate)
    if not (fused or norm):
        return None
    width = attn.q_norm.weight.size
    if (type(attn.q_norm) is not nn.RMSNorm or type(attn.k_norm) is not nn.RMSNorm
            or attn.q_norm.eps != attn.k_norm.eps or attn.q_norm.weight.shape != attn.k_norm.weight.shape
            or attn.q_norm.weight.dtype != attn.k_norm.weight.dtype
            or q_gate.dtype != attn.q_norm.weight.dtype or keys.dtype != q_gate.dtype
            or q_gate.shape[-1] != 2 * attn.num_attention_heads * width
            or tuple(keys.shape) != (1, q_gate.shape[1], attn.num_key_value_heads * width)):
        launch_cuts.declined(ROTARY if fused else CUT, "projected query/key layout or dtype")
        return None
    if fused:
        result = _fused_rotation(attn, q_gate, keys, offset)
        if result is not None:
            launch_cuts.engaged(ROTARY)
            return result
        launch_cuts.declined(ROTARY, "rotary configuration, separate image axes or non-scalar origin")
    if norm and q_gate.shape[1] > 1:
        launch_cuts.engaged(CUT)
        return rotate(attn, q_gate, keys, offset)
    return None


def _bind_normalizations(hybrid):
    install(hybrid.attentions, hybrid.proofs)


launch_cuts.register(CUT, "A", "normalize the gated queries and keys together before one rotary call",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=_bind_normalizations, replay_markers=("mtplx_verify_qk_norm_",))


def install_projections(attentions, proofs):
    if not launch_cuts.serves(PROJECTIONS):
        return
    groups = defaultdict(list)
    for attn in attentions:
        matrices = tuple(getattr(attn, name + "_proj", None) for name in ("q", "k", "v"))
        if any(not isinstance(m, nn.QuantizedLinear) or type(m).__call__ is not nn.QuantizedLinear.__call__
               for m in matrices):
            launch_cuts.declined(PROJECTIONS, "attention projection has its own forward or is not an affine matrix")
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
                forms, why = parallel_projections.select(group[0][1], group[-1][1], shapes, rows, context, proofs,
                                                          cut=PROJECTIONS, names=NAMES, kind="attention_inputs")
                if forms is None:
                    launch_cuts.declined(PROJECTIONS, f"install, {rows} rows, {context}: {why}")
                else:
                    plans[rows, context] = tuple(forms)
        for attn, matrices in group:
            attn._mtplx_verify_qkv = (matrices, shapes, dtype, plans)


def project(attn, x, *, rows_per_stream=None):
    bound = getattr(attn, "_mtplx_verify_qkv", None)
    reference_rows = x if rows_per_stream is None else x[:, :rows_per_stream]
    if bound is None or not verify_cut.applies(PROJECTIONS, bound[3], reference_rows):
        return None
    matrices, shapes, dtype, plans = bound
    if attn.q_proj is not matrices[0] or attn.k_proj is not matrices[1] or attn.v_proj is not matrices[2]:
        launch_cuts.declined(PROJECTIONS, "attention projection replaced after its first-use check")
        return None
    if x.dtype != dtype or x.shape[-1] != shapes[0].inputs:
        launch_cuts.declined(PROJECTIONS, "attention projection input width or dtype")
        return None
    launch_cuts.engaged(PROJECTIONS)
    forms = plans[reference_rows.shape[1], launch_cuts.call_context()]
    return parallel_projections.launch(matrices, shapes, forms, x, names=NAMES, kind="attention_inputs",
                                       rows_per_stream=rows_per_stream)


launch_cuts.register(PROJECTIONS, "A", "independent query, key and value projections packed into one launch",
                     lambda: library_source.products()[1],
                     bind_hybrid=lambda h: install_projections(h.attentions, h.proofs),
                     replay_markers=("mtplx_expert_block_attention_inputs_",))


launch_cuts.register(ROTARY, "A", "normalize and rotate the query and key heads in one dispatch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=_bind_normalizations, replay_markers=("mtplx_verify_norm_rotary_",))
