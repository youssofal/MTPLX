"""Affine products and their epilogues for a dense gated MLP at decode widths."""

from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx

from ..backends.fences import DENSE_4B_SHAPE
from . import dense_mlp_wide, launch_cuts, library_source
from .expert_block import products, tables
from .expert_block.geometry import DTYPES, Product, Unfit, dense_product, pack
from .fused_norm import fused_add_rmsnorm, is_fused_add_rmsnorm_eligible

GATE_UP = "dense_gate_up"
DOWN = "dense_down_residual"
NORM = "dense_residual_norm"
_REGISTER_WIDE = "wide_register"


@lru_cache(maxsize=None)
def _kernel(shapes: tuple[Product, ...], forms: tuple[str, ...], rows: int):
    # One group owns eight output channels across all the input rows. Its
    # epilogue reads only the rounded values that same group just wrote.
    pair = len(shapes) == 2
    names = ("gate", "up") if pair else ("down",)
    header = products.header({"ROWS": rows}, dict(zip((n.upper() for n in names), shapes)))
    inputs = ["x"]
    body = [
        "const uint sg = simdgroup_index_in_threadgroup;",
        "const uint lane = thread_index_in_simdgroup;",
        "const uint block = threadgroup_position_in_grid.y;",
    ]
    for name, shape, form in zip(names, shapes, forms):
        buffers = tuple(name + suffix for suffix in ("_w", "_s", "_b"))
        inputs.extend(buffers)
        body.append(products.every_row(form, shape, name.upper(), buffers, "x", name, "block", rows))
    inputs.append("silu" if pair else "residual")
    out_width = f"EB_{names[0].upper()}_OUT"
    write = (
        "T(float(silu[as_type<ushort>(gate[at])]) * float(up[at]))"
        if pair
        else "T(float(residual[at]) + float(down[at]))"
    )
    body.append(f"""
        threadgroup_barrier(mem_flags::mem_device);
        const uint channel = block * {products.BLOCK}u + thread_position_in_threadgroup.x;
        if (thread_position_in_threadgroup.x < {products.BLOCK}u && channel < uint({out_width})) {{
            for (uint row = 0; row < uint(EB_ROWS); ++row) {{
                const uint at = row * uint({out_width}) + channel;
                output[at] = {write};
            }}
        }}
    """)
    source = "\n".join(body)
    return mx.fast.metal_kernel(
        name=products.named(GATE_UP if pair else DOWN, header, source),
        input_names=inputs,
        output_names=["output", *names],
        header=header,
        source=source,
    )


def _launch(layers, shapes, forms, x, residual=None):
    if forms[0] == _REGISTER_WIDE:
        return dense_mlp_wide.launch(layers, shapes, x, residual)
    rows = int(x.shape[-2])
    columns = shapes[0].outputs
    extra = tables.activation(x.dtype) if residual is None else residual
    return _kernel(shapes, forms, rows)(
        inputs=[x, *(leaf for layer in layers for leaf in pack(layer)), extra],
        template=[("T", x.dtype)],
        grid=(products.THREADS, products.blocks(columns), 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(1, rows, columns)] * (1 + len(shapes)),
        output_dtypes=[x.dtype] * (1 + len(shapes)),
    )


def _price_fp16(layers, shapes, rows, context, forms):
    """Compare the whole epilogue with the stock FP16 graph at this packing and width."""
    from mlx_lm.models.activations import swiglu
    from .first_use import gpu_minima

    x = mx.random.normal((1, rows, shapes[0].inputs), key=mx.random.key(rows)).astype(mx.float16)
    inputs = [x]
    pins = [leaf for matrix in layers for leaf in pack(matrix)]
    if len(layers) == 2:
        def stock(x):
            return swiglu(layers[0](x), layers[1](x))
        pins.append(tables.activation(x.dtype))
    else:
        def stock(x, residual):
            return residual + layers[0](x)
        inputs.append(mx.random.normal((1, rows, shapes[0].outputs), key=mx.random.key(23)).astype(x.dtype))

    def candidate(*args):
        return _launch(layers, shapes, forms, *args)[0]

    if context == tables.COMPILED:
        stock, candidate = mx.compile(stock), mx.compile(candidate)
    return gpu_minima(stock, candidate, inputs, pinned=pins)


def prove(layers, shapes, rows, context):
    """Choose each matrix's summation order, then check the rounded epilogue."""
    from mlx_lm.models.activations import swiglu
    from mtplx.engine import runtime as native

    can_price = rows >= 4 and native.available()
    dtype = layers[0].scales.dtype
    pair = len(shapes) == 2
    names = ("gate", "up") if pair else ("down",)
    cases = [mx.random.normal((1, rows, shapes[0].inputs), key=mx.random.key(17 + rows)).astype(dtype)]
    for index, (layer, shape) in enumerate(zip(layers, shapes)):
        for sample in range(products.sharp_cases(rows)):
            x = products.sharp_rows(pack(layer), shape, dtype, rows, seed=37 * index + sample)
            if x is not None:
                cases.append(x.reshape(1, rows, shape.inputs))
    residual = (
        None if pair else mx.random.normal((1, rows, shapes[0].outputs), key=mx.random.key(51)).astype(dtype)
    )

    def stock(x):
        raw = tuple(layer(x) for layer in layers)
        return (swiglu(*raw) if pair else residual + raw[0], *raw)

    wanted = [tables.run(context, stock, x) for x in cases]

    def attempt(forms):
        wrong = set()
        ordered = tuple(forms[name] for name in names)
        for x, want in zip(cases, wanted):
            got = tables.run(context, lambda a: _launch(layers, shapes, ordered, a, residual), x)
            wrong.update(
                name for name, old, new in zip(names, want[1:], got[1:]) if not products.same(old, new)
            )
            if not wrong and not products.same(want[0], got[0]):
                return list(names)
        return sorted(wrong)

    forms, reason = products.settle(dict(zip(names, ((s, rows) for s in shapes))), attempt)
    if not forms:
        return None, reason
    settled = tuple(forms[name] for name in names)
    if not can_price or any(form != products.WIDE for form in settled):
        return settled, None

    # This partition uses the same group-at-a-time reduction and rounds each
    # dot before its epilogue. Check both its diagnostic and shipping programs.
    try:
        for x, want in zip(cases, wanted):
            got = tables.run(context, lambda a: dense_mlp_wide.launch(layers, shapes, a, residual, emit_raw=True), x)
            shipping = tables.run(context, lambda a: dense_mlp_wide.launch(layers, shapes, a, residual)[0], x)
            if not all(products.same(a, b) for a, b in zip(want, got)) or not products.same(want[0], shipping):
                launch_cuts.declined(GATE_UP if pair else DOWN, f"{rows} rows in {context}: register epilogue bit check")
                return settled, None
    except (RuntimeError, ValueError) as exc:
        launch_cuts.declined(GATE_UP if pair else DOWN, f"{rows} rows in {context}: register epilogue {exc}")
        return settled, None
    from .first_use import gpu_minima

    operands = [cases[0]] if pair else [cases[0], residual]
    pinned = [leaf for layer in layers for leaf in pack(layer)]
    if pair:
        pinned.append(tables.activation(dtype))
    try:
        current, direct = gpu_minima(
            lambda *args: _launch(layers, shapes, settled, *args)[0],
            lambda *args: dense_mlp_wide.launch(layers, shapes, *args)[0],
            operands, pinned=pinned,
        )
    except (native.BuildRefused, RuntimeError, ValueError) as exc:
        launch_cuts.declined(GATE_UP if pair else DOWN, f"{rows} rows in {context}: epilogue timing {exc}")
        return settled, None
    return ((_REGISTER_WIDE,) * len(shapes) if 0 < direct < current else settled), None


def _product_probe(pair):
    from mtplx.draft_lm_head import _quantized_linear_from_parts

    _ops, why = library_source.products()
    if why:
        return why
    layers = []
    for seed in range(2 if pair else 1):
        values = mx.random.normal((128, 512), key=mx.random.key(seed)).astype(mx.float16)
        weight, scales, biases = mx.quantize(values, bits=4, group_size=64)
        layers.append(
            _quantized_linear_from_parts(
                weight=weight,
                scales=scales,
                biases=biases,
                bias=None,
                input_dims=512,
                output_dims=128,
                group_size=64,
                bits=4,
                mode="affine",
            )
        )
    shapes = tuple(dense_product(layer, "probe") for layer in layers)
    return prove(layers, shapes, 2, tables.COMPILED)[1]


launch_cuts.register(
    GATE_UP, "A", "two dense projections and SwiGLU in one launch", lambda: _product_probe(True)
)
launch_cuts.register(
    DOWN, "A", "dense down projection and residual add in one launch", lambda: _product_probe(False)
)


def _norm_exact(norm, x, y):
    h = x + y
    got = fused_add_rmsnorm(x, y, norm.weight, norm.eps)
    return is_fused_add_rmsnorm_eligible(x, y, norm.weight) and all(
        products.same(a, b) for a, b in zip((h, norm(h)), got)
    )


def _norm_probe():
    from mlx import nn

    # FP16 is common to every supported GPU. The installed layer's own type,
    # width and epsilon are checked at bind, including BF16 on newer Macs.
    norm = nn.RMSNorm(128)
    norm.set_dtype(mx.float16)
    x = mx.random.normal((1, 2, 128), key=mx.random.key(71)).astype(mx.float16)
    return None if _norm_exact(norm, x, -x) and _norm_exact(norm, x, x) else "residual/norm bit check"


launch_cuts.register(NORM, "A", "dense attention residual and MLP input norm in one launch", _norm_probe)


@dataclass
class _Stage:
    cut: str
    matrices: tuple
    shapes: tuple[Product, ...]
    plans: dict
    counts: bool = True
    stock_at_64k: bool = False

    def dispatch(self, x, residual=None, *, draft=False, attention_rows=0):
        context = launch_cuts.call_context()
        shape = self.shapes[0]
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or x.shape[2] != shape.inputs
            or x.dtype != self.matrices[0].scales.dtype
            or (
                residual is not None
                and (residual.dtype != x.dtype or residual.shape != (1, x.shape[1], shape.outputs))
            )
        ):
            if self.counts:
                launch_cuts.declined(self.cut, f"{x.shape} in {context}: input or residual layout")
            return None
        if self.stock_at_64k and attention_rows >= 65536 and x.shape[1] == 4:
            if self.counts:
                launch_cuts.declined(self.cut, "4 rows at 64K or above: stock MLP won the long verify")
            return None
        forms = self.plans.get(
            (int(x.shape[1]), tables.COMPILED if context == launch_cuts.COMPILED else tables.EAGER)
        )
        if draft:
            # The draft may be embedded in another compiled function. It
            # takes only a form which both its eager and compiled proofs share.
            eager = self.plans.get((int(x.shape[1]), tables.EAGER))
            forms = eager if eager == self.plans.get((int(x.shape[1]), tables.COMPILED)) else None
        if (context is None and not draft) or forms is None:
            if self.counts:
                launch_cuts.declined(self.cut, f"{x.shape[1]} rows in {context}: unproved width, context or element type")
            return None
        launch_cuts.engaged(self.cut)
        return _launch(self.matrices, self.shapes, forms, x, residual)[0]


@dataclass
class Binding:
    gate: _Stage | None
    down: _Stage | None
    norm: bool
    widths: tuple[int, ...]
    counts: bool = True

    def post_norm(self, norm, x, r, *, draft=False):
        if self.norm:
            if (
                x.ndim == 3
                and x.shape[0] == 1
                and x.shape[1] in self.widths
                and (draft or launch_cuts.call_context() is not None)
                and is_fused_add_rmsnorm_eligible(x, r, norm.weight)
            ):
                launch_cuts.engaged(NORM)
                return fused_add_rmsnorm(x, r, norm.weight, norm.eps)
            if self.counts:
                launch_cuts.declined(NORM, f"{x.shape} in {launch_cuts.call_context()}: unproved residual/norm layout")
        h = x + r
        return h, norm(h)

    def output(self, mlp, h, x, *, draft=False, attention_rows=0):
        from mlx_lm.models.activations import swiglu

        if self.gate is None and self.down is None:
            return h + mlp(x)
        gate = self.gate.dispatch(x, draft=draft, attention_rows=attention_rows) if self.gate is not None else None
        if gate is None:
            gate = swiglu(mlp.gate_proj(x), mlp.up_proj(x))
        out = self.down.dispatch(gate, h, draft=draft, attention_rows=attention_rows) if self.down is not None else None
        return h + mlp.down_proj(gate) if out is None else out


def _stage(cut, matrices, cache, enabled, widths, proof_cache=None):
    from mlx import nn

    if not enabled:
        return None
    try:
        if any(type(matrix) is not nn.QuantizedLinear for matrix in matrices):
            raise Unfit("the projection is not a plain affine linear")
        shapes = tuple(dense_product(m, cut) for m in matrices)
        dtype = matrices[0].scales.dtype
        if dtype not in DTYPES or any(m.scales.dtype != dtype for m in matrices):
            raise Unfit("projection element types differ or are not 16-bit")
        if cut == GATE_UP:
            reason = tables.check(dtype)
            if reason:
                raise Unfit(reason)
        if any((s.inputs, s.outputs) != (shapes[0].inputs, shapes[0].outputs) for s in shapes):
            raise Unfit("gate and up dimensions differ")
        if any(
            s.packing.group not in (32, 64)
            or s.packing.bits not in (4, 5, 6, 8)
            or s.outputs % products.BLOCK
            for s in shapes
        ):
            raise Unfit("unproved affine packing or output alignment")
    except Unfit as exc:
        launch_cuts.declined(cut, str(exc))
        return None
    key = cut, shapes, dtype, widths
    # A projection's reduction form depends on its geometry. Prove the
    # first instance of each geometry using sharp rows from its own pack.
    if key not in cache:
        plans = {}
        for rows in widths:
            for context in tables.CONTEXTS:
                try:
                    if proof_cache is None:
                        forms, why = prove(matrices, shapes, rows, context)
                    else:
                        formats = [[p.inputs, p.outputs, p.packing.bits, p.packing.group] for p in shapes]
                        race = None
                        if dtype == mx.float16:
                            def race(forms):
                                return _price_fp16(matrices, shapes, rows, context, forms)
                        forms, why = proof_cache.decide(
                            cut, [formats, str(dtype), rows, context],
                            lambda: prove(matrices, shapes, rows, context),
                            race=race,
                        )
                except (ValueError, RuntimeError) as exc:
                    forms, why = None, f"{type(exc).__name__}: {exc}"
                if forms is not None:
                    plans[rows, context] = tuple(forms)
                else:
                    launch_cuts.declined(cut, f"{rows} rows, {context}: {why}")
        cache[key] = plans
    if not cache[key]:
        return None
    # At 64K the four-row BF16 trunk spent 6.54 ms in the joined MLP
    # stages versus 4.02 ms in the stock projections. The remaining verify
    # graph still records and replays, including the residual/norm cut.
    shape = shapes[0]
    geometry = (shape.inputs, shape.outputs) if cut == GATE_UP else (shape.outputs, shape.inputs)
    stock_at_64k = (geometry == DENSE_4B_SHAPE and dtype == mx.bfloat16
                    and all(p.packing.bits == 4 and p.packing.group == 64 for p in shapes))
    return _Stage(cut, matrices, shapes, cache[key], stock_at_64k=stock_at_64k)


def install(model, *, proof_cache=None):
    """Bind only stock dense MLPs. Proofs are shared within one model and packing."""
    from mlx import nn
    from mlx_lm.models.qwen3_next import Qwen3NextMLP

    text = getattr(model, "language_model", model)
    inner = getattr(text, "model", None)
    all_layers = getattr(inner, "layers", ())
    trunk = [layer for layer in all_layers if type(layer.mlp) is Qwen3NextMLP]
    for cls in {type(layer.mlp) for layer in all_layers if type(layer.mlp) is not Qwen3NextMLP}:
        launch_cuts.declined(GATE_UP, f"install: unproved MLP class {cls.__name__}")
    if not trunk:
        return 0
    gate_on, down_on, norm_on = (launch_cuts.serves(cut) for cut in (GATE_UP, DOWN, NORM))
    cache = {}
    norms = {}
    bound = 0
    widths = launch_cuts.dense_widths()
    layers = [(layer, widths) for layer in trunk]
    if 1 in widths:
        layers.extend(
            (layer, (1,))
            for layer in getattr(getattr(text, "mtp", None), "layers", ())
            if type(layer.mlp) is Qwen3NextMLP
        )
    for index, (layer, served_widths) in enumerate(layers):
        mlp, norm = layer.mlp, layer.post_attention_layernorm
        gate = _stage(GATE_UP, (mlp.gate_proj, mlp.up_proj), cache, gate_on, served_widths, proof_cache)
        down = _stage(DOWN, (mlp.down_proj,), cache, down_on, served_widths, proof_cache)
        counts = index in (0, len(trunk))
        for stage in (gate, down):
            if stage is not None:
                stage.counts = counts
        norm_ok = False
        if norm_on and type(norm) is nn.RMSNorm and norm.weight.dtype in DTYPES:
            key = tuple(norm.weight.shape), norm.weight.dtype, norm.eps
            if key not in norms:
                x = mx.random.normal((1, 4, *norm.weight.shape), key=mx.random.key(301)).astype(
                    norm.weight.dtype
                )
                norms[key] = _norm_exact(norm, x, x[:, ::-1, :])
                if not norms[key]:
                    launch_cuts.declined(NORM, f"residual/norm bit check at {key}")
            norm_ok = norms[key]
        binding = Binding(gate, down, norm_ok, served_widths, counts) if gate or down or norm_ok else None
        object.__setattr__(layer, "_mtplx_dense_mlp", binding)
        bound += binding is not None
    return bound
