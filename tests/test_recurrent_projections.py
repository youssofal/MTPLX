import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import recurrent_projections as projections
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 4, 7])
@pytest.mark.parametrize("context", ["compiled", "eager"])
def test_one_dispatch_writes_each_projections_original_rows(rows, context, dtype):
    matrices = tuple(
        nn.QuantizedLinear.from_linear(nn.Linear(512, size, bias=False), group_size=64, bits=4)
        for size in (256, 128, 32, 32)
    )
    for layer in matrices:
        layer.scales = layer.scales.astype(dtype)
        layer.biases = layer.biases.astype(dtype)
    shapes = tuple(dense_product(layer, name) for layer, name in zip(matrices, projections.NAMES))
    forms, reason = projections._prove(matrices, shapes, rows, context)
    assert reason is None
    assert forms is not None
    x = mx.random.normal((1, rows, 512), key=mx.random.key(147)).astype(dtype)
    expected = tables.run(context, lambda value: tuple(layer(value) for layer in matrices), x)
    actual = tables.run(context, lambda value: projections._launch(matrices, shapes, forms, value), x)
    assert all(products.same(old, new) for old, new in zip(expected, actual))
