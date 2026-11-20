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


def test_eighth_row_uses_its_own_race_and_respects_the_kill_switch(monkeypatch):
    from types import SimpleNamespace
    from mtplx.attention_context import attention_phase
    from mtplx.gdn_capture import _gdn_input_projections
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    gdn = SimpleNamespace()
    for name, size in zip(projections.NAMES, (256, 128, 32, 32)):
        layer = nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        setattr(gdn, "in_proj_" + name, layer)
    monkeypatch.setattr(projections.parallel_projections, "gpu_minima", lambda *args, **kwargs: (200, 100))
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_recurrent_widths")
    projections.install_wide([SimpleNamespace(linear_attn=gdn)], ProofCache(None, None))
    x = mx.random.normal((1, 8, 512), key=mx.random.key(507)).astype(mx.bfloat16)
    with attention_phase("decode_verify"):
        chosen = _gdn_input_projections(gdn, x)
        assert all(products.same(a, b(x)) for a, b in zip(chosen, projections.modules(gdn), strict=True))
        monkeypatch.setenv(launch_cuts.ENV, "a,-verify_recurrent_widths")
        assert projections.project(gdn._mtplx_wide_recurrent_inputs[8], x) is None
