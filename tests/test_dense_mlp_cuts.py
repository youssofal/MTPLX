from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.activations import swiglu

from mtplx.kernels import dense_mlp
from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import dense_product


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits,groups", [((4, 5, 8), (32, 64, 32)), ((6, 8, 5), (64, 32, 64))])
def test_mixed_affine_stages_preserve_every_output_bit(dtype, bits, groups):
    def linear(in_width, out_width, n):
        base = nn.Linear(in_width, out_width, bias=False)
        base.weight = (mx.random.normal(base.weight.shape, key=mx.random.key(70 + n)) * 0.02).astype(dtype)
        return nn.QuantizedLinear.from_linear(base, bits=bits[n], group_size=groups[n])

    gate, up, down = linear(512, 1024, 0), linear(512, 1024, 1), linear(1024, 512, 2)
    x = mx.random.normal((1, 4, 512), key=mx.random.key(1)).astype(dtype)
    residual = mx.random.normal(x.shape, key=mx.random.key(2)).astype(dtype)
    pair = (gate, up)
    pair_shapes = tuple(dense_product(layer, "projection") for layer in pair)
    down_shape = (dense_product(down, "down"),)
    for context in tables.CONTEXTS:
        in_forms, why = dense_mlp.prove(pair, pair_shapes, 4, context)
        assert in_forms is not None, why
        out_forms, why = dense_mlp.prove((down,), down_shape, 4, context)
        assert out_forms is not None, why
        want = tables.run(context, lambda a, h: h + down(swiglu(gate(a), up(a))), x, residual)

        def forward(a, h):
            hidden = dense_mlp._launch(pair, pair_shapes, in_forms, a)[0]
            return dense_mlp._launch((down,), down_shape, out_forms, hidden, h)[0]

        assert products.same(want, tables.run(context, forward, x, residual))


def test_dense_installer_leaves_other_models_unbound():
    assert dense_mlp.install(SimpleNamespace()) == 0


def test_long_four_row_verify_uses_stock_only_for_the_profiled_packing(monkeypatch):
    from mtplx.kernels import launch_cuts

    # Exercise the packing and geometry filter at a small fixture size.
    monkeypatch.setattr(dense_mlp, "DENSE_4B_SHAPE", (256, 512))
    weight = nn.Linear(512, 256, bias=False)
    weight.set_dtype(mx.bfloat16)
    x = mx.ones((1, 4, 512), dtype=mx.bfloat16)
    h = mx.zeros((1, 4, 256), dtype=mx.bfloat16)
    with launch_cuts.traced_body(), launch_cuts.capture_forward() as routes:
        for bits in (4, 5):
            matrix = nn.QuantizedLinear.from_linear(weight, bits=bits, group_size=64)
            stage = dense_mlp._stage(dense_mlp.DOWN, (matrix,), {}, True, (4,))
            assert products.same(stage.dispatch(x, h, attention_rows=65535), h + matrix(x))
            long = stage.dispatch(x, h, attention_rows=65536)
            if bits == 4:
                assert long is None
                assert any(cut == dense_mlp.DOWN and "64K" in why for cut, why in routes.refused)
            else:
                assert products.same(long, h + matrix(x))


def test_slow_fp16_projection_keeps_the_stock_operations_in_compiled_verify(monkeypatch):
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.first_use import ProofCache

    weight = nn.Linear(512, 256, bias=False)
    weight.set_dtype(mx.float16)
    matrix = nn.QuantizedLinear.from_linear(weight, bits=6, group_size=64)
    proofs = ProofCache(None, None)
    monkeypatch.setattr(dense_mlp, "_price_fp16", lambda *args: (100, 120))
    stage = dense_mlp._stage(dense_mlp.DOWN, (matrix,), {}, True, (4,), proofs)
    assert stage is None
    decisions = proofs.race_report(dense_mlp.DOWN)
    assert len(decisions) == 2
    assert all(row["decision"] == "loss" for row in decisions)
    assert any("compiled" in reason and "loss" in reason
               for reason in launch_cuts.report()[dense_mlp.DOWN]["declined"])


@pytest.mark.parametrize("position", [None, 5])
def test_one_row_draft_keeps_the_full_attention_and_mlp_bits(tmp_path, position):
    from tests.a3b_tiny_synth import tiny_model_with_draft_head

    model = tiny_model_with_draft_head(tmp_path, dense=True, hidden_size=512, intermediate_size=1024)
    text = model.language_model
    layer = text.mtp.layers[0]
    nn.quantize(layer.mlp, group_size=32, bits=4)
    x = mx.random.normal((1, 1, 512), key=mx.random.key(117)).astype(mx.bfloat16)
    want = text._mtp_full_attention_layer(layer, x, position_offset=position)
    mx.eval(want)
    dense_mlp.install(model)
    assert layer._mtplx_dense_mlp is not None
    got = text._mtp_full_attention_layer(layer, x, position_offset=position)
    assert products.same(want, got)
