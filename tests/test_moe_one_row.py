"""Launch cut ``moe_one_row``: the one-row expert block's router, shared gate and shared rows in one launch.

The launch runs the installed MLX's own one-vector quantized product
templates, so each row must be the bit the library's separate products give,
and the activation must be the stock lowering's, compiled and eager.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.kernels import launch_cuts, moe_rows

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{moe_rows.JOINED_CUT}")
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def test_the_library_templates_are_read_from_the_installed_header():
    source, why = moe_rows._qmv_templates()
    assert why is None and source is not None
    assert "qmv_fast_impl" in source and "qmv_impl" in source
    assert "#include" not in source and "function_constant" not in source


def test_the_cut_is_proven_on_this_gpu():
    assert launch_cuts.serves(moe_rows.JOINED_CUT), launch_cuts.report()[moe_rows.JOINED_CUT]["off_reason"]


class _Pack:
    def __init__(self, rows, key, group_size, bits):
        dense = mx.random.normal((rows, moe_rows.HIDDEN), key=key) * 0.05
        weight, scales, biases = mx.quantize(dense, group_size=group_size, bits=bits)
        self.weight, self.scales, self.biases = weight, scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
        self.gu_weight, self.gu_scales, self.gu_biases = self.weight, self.scales, self.biases
        self.group_size, self.bits, self.mode = group_size, bits, "affine"

    def __contains__(self, name):
        return False

    @property
    def fields(self):
        return self.weight, self.scales, self.biases


def _block(seed, group_size=64, bits=8, gate_bits=None):
    keys = mx.random.split(mx.random.key(seed), 3)
    router = _Pack(moe_rows._route.NUM_EXPERTS, keys[0], group_size, bits)
    gate = _Pack(1, keys[1], group_size, gate_bits or bits)
    shared = _Pack(1280, keys[2], group_size, bits)
    shared.down_proj = router

    class Block:
        pass

    block = Block()
    block.gate, block.shared_expert_gate, block.shared_expert = router, gate, shared
    block.switch_mlp = Block()
    block.switch_mlp.down_proj = router
    return block


@pytest.mark.parametrize("context", [launch_cuts.COMPILED, launch_cuts.EAGER_VERIFY, launch_cuts.EAGER_PLAIN])
@pytest.mark.parametrize("group_size,bits", [(64, 8), (32, 4)])
@pytest.mark.parametrize("seed,scale", [(11, 2.0), (12, 0.02), (13, 80.0)])
def test_joined_launch_equals_the_three_library_products_and_the_activation(seed, scale, group_size, bits, context):
    block = _block(seed, group_size, bits)
    x = (mx.random.normal((1, 1, moe_rows.HIDDEN), key=mx.random.key(seed + 100)) * scale).astype(mx.bfloat16)
    silu, _gates = moe_rows._tables(context)
    fields = [block.gate.fields, block.shared_expert_gate.fields, block.shared_expert.fields]
    want = moe_rows._in_context(
        context, lambda a: moe_rows._library_one_row(a, *fields, group_size=group_size, bits=bits), x
    )
    got = moe_rows._in_context(context, lambda a: moe_rows.joined_logits(block, a.reshape(1, -1), silu), x)
    for name, left, right in zip(("router logits", "shared gate logit", "shared activation"), want, got):
        assert launch_cuts.bits_equal(left, right), name


def test_packs_the_library_serves_with_other_kernels_are_refused():
    assert moe_rows._joined_reason(_block(3)) is None
    assert "differ in quantization" in moe_rows._joined_reason(_block(3, gate_bits=4))
