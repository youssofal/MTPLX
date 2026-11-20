import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.kernels import parallel_projections
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product
from mtplx.kernels.first_use import ProofCache


@pytest.mark.parametrize("rows", (6, 7, 8))
@pytest.mark.parametrize("dtype", (mx.float16, mx.bfloat16))
def test_the_two_recurrent_gates_share_one_bit_proved_form_at_both_endpoints(rows, dtype):
    names = ("b", "a")
    endpoints = []
    for seed in (17, 49):
        matrices = []
        for i in range(len(names)):
            layer = nn.Linear(512, 32, bias=False)
            layer.weight = mx.random.normal((32, 512), key=mx.random.key(seed + i)).astype(dtype)
            matrices.append(nn.QuantizedLinear.from_linear(layer, group_size=64, bits=4))
        endpoints.append(tuple(matrices))
    first, last = endpoints
    shapes = tuple(dense_product(layer, name) for layer, name in zip(first, names))
    proofs = ProofCache(None, None)
    x = mx.random.normal((1, rows, 512), key=mx.random.key(103 + rows)).astype(dtype)
    for context in (tables.COMPILED, tables.EAGER):
        forms, why = parallel_projections.select(first, last, shapes, rows, context, proofs,
                                                 cut="recurrent_projections", names=names, kind="recurrent_gates")
        assert forms is not None, why
        for matrices in endpoints:
            actual = tables.run(context, lambda v: parallel_projections.launch(
                matrices, shapes, forms, v, names=names, kind="recurrent_gates"), x)
            expected = tables.run(context, lambda v: tuple(layer(v) for layer in matrices), x)
            assert all(products.same(a, b) for a, b in zip(actual, expected, strict=True))
    assert proofs.checks == 2 and not proofs.race_report("recurrent_projections")
