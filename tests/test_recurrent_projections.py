import mlx.core as mx
import mlx.nn as nn
import pytest
from types import SimpleNamespace

from mtplx.kernels import recurrent_projections as projections
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product


@pytest.mark.parametrize("rows", [1, 4, 7])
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


def test_reinstall_uses_the_dense_endpoint_proofs_and_discards_an_ineligible_binding(tmp_path, monkeypatch):
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    monkeypatch.setenv(launch_cuts.ENV, "a,-decode_widths")
    rec = SimpleNamespace(conv_width=256, value_width=128, value_heads=32)
    geometry = SimpleNamespace(width=512, recurrent_layers=(0, 1), recurrent=rec)
    layers = []
    for _ in geometry.recurrent_layers:
        gdn = SimpleNamespace()
        for name, outputs, bits in zip(projections.NAMES, (256, 128, 32, 32), (4, 6, 8, 5)):
            linear = nn.Linear(geometry.width, outputs, bias=False)
            linear.weight = linear.weight.astype(mx.bfloat16)
            matrix = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=bits)
            setattr(gdn, "in_proj_" + name, matrix)
        layers.append(SimpleNamespace(is_linear=True, linear_attn=gdn))
    model = SimpleNamespace(layers=layers)
    for checks, hits in ((2, 0), (0, 2)):
        cache = ProofCache("fixture weights", tmp_path)
        report = projections.install(model, dense_geometry=geometry, proof_cache=cache)
        assert report["layers"] == 2 and not report["declined"]
        assert (cache.checks, cache.hits) == (checks, hits)
    layers[0].linear_attn.in_proj_a = nn.Linear(512, 32, bias=False)
    report = projections.install(model, dense_geometry=geometry, proof_cache=cache)
    assert "recurrent layer 0" in report["declined"]
    assert layers[0].linear_attn._mtplx_recurrent_inputs is None
