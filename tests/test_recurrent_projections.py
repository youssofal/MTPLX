import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import recurrent_projections as projections
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product


@pytest.mark.parametrize("rows", [1, 4, 7, 8])
@pytest.mark.parametrize("context", ["compiled", "eager"])
def test_one_dispatch_writes_each_projections_original_rows(rows, context):
    matrices = tuple(
        nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        for size in (256, 128, 32, 32)
    )
    for layer in matrices:
        layer.scales = layer.scales.astype(mx.bfloat16)
        layer.biases = layer.biases.astype(mx.bfloat16)
    shapes = tuple(dense_product(layer, name) for layer, name in zip(matrices, projections.NAMES))
    forms, reason = projections._prove(matrices, shapes, rows, context)
    assert reason is None
    assert forms is not None
    x = mx.random.normal((1, rows, 512), key=mx.random.key(147)).astype(mx.bfloat16)
    expected = tables.run(context, lambda value: tuple(layer(value) for layer in matrices), x)
    actual = tables.run(context, lambda value: projections._launch(matrices, shapes, forms, value), x)
    assert all(products.same(old, new) for old, new in zip(expected, actual))


def test_the_eighth_row_uses_the_same_checked_products_and_kill_switch(monkeypatch):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,+recurrent_projections")
    gdn = SimpleNamespace()
    for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
        layer = nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        setattr(gdn, "in_proj_" + name, layer)
    model = SimpleNamespace(layers=[SimpleNamespace(is_linear=True, linear_attn=gdn)])
    geometry = SimpleNamespace(width=512, recurrent_layers=(0,),
                               recurrent=SimpleNamespace(conv_width=256, value_width=128, value_heads=32))
    proofs = ProofCache(None, None)
    assert projections.install(model, geometry, proofs)["layers"] == 1
    assert proofs.race_report(projections.CUT) == []
    x = mx.random.normal((1, 8, 512), key=mx.random.key(507)).astype(mx.bfloat16)
    with attention_phase("decode_verify"):
        chosen = _gdn_input_projections(gdn, x)
        assert all(products.same(a, b(x)) for a, b in zip(chosen, projections.modules(gdn), strict=True))
        monkeypatch.setenv(launch_cuts.ENV, "a,-recurrent_projections")
        assert projections.project(gdn._mtplx_recurrent_inputs, x) is None


def test_replaced_products_and_an_ineligible_layer_cannot_reuse_old_bindings(monkeypatch):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    def layer():
        owner = SimpleNamespace()
        for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
            matrix = nn.QuantizedLinear(512, size, bias=False, bits=4)
            matrix.set_dtype(mx.float16)
            setattr(owner, "in_proj_" + name, matrix)
        return SimpleNamespace(is_linear=True, linear_attn=owner)

    first, other = layer(), layer()
    model = SimpleNamespace(layers=(first, other))
    geometry = SimpleNamespace(width=512, recurrent_layers=(0, 1),
                               recurrent=SimpleNamespace(conv_width=256, value_width=128, value_heads=32))
    monkeypatch.setenv(launch_cuts.ENV, "a,+recurrent_projections")
    monkeypatch.setattr(launch_cuts, "DECODE_WIDTHS", (8,))
    proofs = ProofCache(None, None)
    assert projections.install(model, geometry, proofs)["layers"] == 2
    other.linear_attn.in_proj_b = nn.Linear(512, 32, bias=False)
    other.linear_attn.in_proj_b.set_dtype(mx.float16)
    with attention_phase("decode_verify"):
        x = mx.ones((1, 8, 512), mx.float16)
        old = launch_cuts.report()[projections.CUT]["declined"].get("recurrent projection replaced after its first-use check", 0)
        actual = _gdn_input_projections(other.linear_attn, x)
        assert all(products.same(a, m(x)) for a, m in zip(actual, projections.modules(other.linear_attn)))
        assert launch_cuts.report()[projections.CUT]["declined"]["recurrent projection replaced after its first-use check"] == old + 1
    report = projections.install(model, geometry, proofs)
    assert report["layers"] == 1 and "custom forward" in report["declined"]["recurrent layer 1"]
    assert first.linear_attn._mtplx_recurrent_inputs and other.linear_attn._mtplx_recurrent_inputs is None
