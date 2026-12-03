from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.engine import runtime
from mtplx.kernels import launch_cuts, token_embedding
from mtplx.kernels.first_use import ProofCache


@pytest.mark.parametrize("dtype", (mx.float16, mx.bfloat16))
@pytest.mark.parametrize("bits", (4, 5, 6, 8))
@pytest.mark.parametrize("group", (32, 64))
def test_short_affine_embeddings_keep_the_packed_rows_and_the_rounded_product(monkeypatch, dtype, bits, group):
    if not mx.metal.is_available():
        pytest.skip("Metal token embedding")
    engine = runtime.engine() if runtime.available() else None
    layer = nn.QuantizedEmbedding(16, 128, group_size=group, bits=bits)
    layer.set_dtype(dtype)
    if dtype == mx.float16 and bits == 4:
        # At this half-precision midpoint, combining the multiply and add in float rounds one bit higher.
        layer.weight = mx.full(layer.weight.shape, 0xAAAAAAAA, mx.uint32)
        layer.scales = mx.full(layer.scales.shape, 26190, mx.uint16).view(dtype)
        layer.biases = mx.full(layer.scales.shape, 36725, mx.uint16).view(dtype)
    ids = mx.array([[0, 1, 15, 15], [-16, -1, 7, 4]], mx.int32)
    monkeypatch.setenv(launch_cuts.ENV, "a,+verify_token_embedding")
    token_embedding.install(SimpleNamespace(text=SimpleNamespace(model=SimpleNamespace(embed_tokens=layer)),
                                           config={"hidden_size":128, "vocab_size":16}, proofs=ProofCache(None, None)))
    initial = launch_cuts.report()[token_embedding.CUT]["engaged"]
    actual = token_embedding.lookup(layer, ids)
    assert launch_cuts.bits_equal(actual, layer(ids))
    if dtype == mx.float16 and bits == 4:
        assert int(actual[0, 0, 0].view(mx.uint16).item()) == 29665
    assert launch_cuts.report()[token_embedding.CUT]["engaged"] == initial + 1
    if engine is not None:
        weights = [layer.weight, layer.scales, layer.biases]
        mx.eval(ids, weights)
        program, _ = engine.record_function(lambda i, *w: token_embedding.lookup(layer, i),
                                             [ids, *weights], name="affine embedding")
        assert program.launches == 1
    monkeypatch.setenv(launch_cuts.ENV, "a,-verify_token_embedding")
    assert launch_cuts.bits_equal(layer(ids), token_embedding.lookup(layer, ids))
