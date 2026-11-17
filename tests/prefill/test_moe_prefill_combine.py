"""The one-kernel prefill MoE tail of the Qwen 3.5/3.6 MoE block (from #558).

``mtplx.moe_prefill_combine`` swaps the stock ``Qwen3NextSparseMoeBlock`` for a
subclass whose prefill tail reads the expert-sorted output once through the
inverse permutation. These tests pin: bit-identical outputs against the stock
block at sorted widths (both the stock sorted chain and, where the GPU has the
row-map kernel, that route), the stock block outside prefill and below the
sorted threshold, the first-use check turning a wrong kernel off for good, and
``switch_glu_sorted`` being the stock call minus its unsort. Needs a Metal GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

from mtplx import moe_prefill_combine as combine
from mtplx import moe_sorted_gather
from mtplx.attention_context import attention_phase

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="the combine kernel needs a Metal GPU",
)

HIDDEN, EXPERTS, TOP_K = 256, 16, 8


class _Holder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        args = SimpleNamespace(
            hidden_size=HIDDEN,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            norm_topk_prob=True,
            num_experts=EXPERTS,
            num_experts_per_tok=TOP_K,
        )
        self.mlp = Qwen3NextSparseMoeBlock(args)


def _model(seed: int = 3, bits: int = 4) -> _Holder:
    mx.random.seed(seed)
    model = _Holder()
    nn.quantize(model, group_size=64, bits=bits)
    model.set_dtype(mx.bfloat16)
    model.eval()  # as mlx-lm loads every model
    mx.eval(model.parameters())
    return model


def _x(rows: int, seed: int = 5) -> mx.array:
    x = (mx.random.normal((1, rows, HIDDEN), key=mx.random.key(seed)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    return x


def _stock(block, x):
    return Qwen3NextSparseMoeBlock.__call__(block, x)


def _bits(a):
    return a.view(mx.uint16)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(combine.ENV, raising=False)
    monkeypatch.setattr(combine, "_CHECKED", {})
    monkeypatch.setattr(combine, "_STATS", dict.fromkeys(combine._STATS, 0))


@pytest.mark.parametrize("rows", [8, 64, 300, 600])
def test_the_combined_prefill_tail_is_the_stock_block_bit_for_bit(rows):
    model = _model()
    x = _x(rows)
    reference = _stock(model.mlp, x)
    report = combine.install(model)
    assert report["installed"] == 1
    with attention_phase("prefill"):
        first = model.mlp(x)
        second = model.mlp(x)
    mx.eval(reference, first, second)
    assert mx.array_equal(_bits(first), _bits(reference)).item()
    assert mx.array_equal(_bits(second), _bits(reference)).item()
    stats = combine.stats()
    assert stats["checks"] == 1 and stats["check_failures"] == 0
    assert stats["combined_forwards"] == 2


@pytest.mark.parametrize("bits", [6, 8])
def test_the_balance_packs_six_bit_experts_take_the_combined_tail(bits):
    """The Optimized Balance packs quantize experts to 6 bits: the routed
    products stay on MLX's sorted kernel there, and the tail still combines."""

    model = _model(bits=bits)
    x = _x(300)
    reference = _stock(model.mlp, x)
    combine.install(model)
    with attention_phase("prefill"):
        got = model.mlp(x)
    mx.eval(reference, got)
    assert mx.array_equal(_bits(got), _bits(reference)).item()
    stats = combine.stats()
    assert stats["check_failures"] == 0 and stats["combined_forwards"] == 1


def test_outside_prefill_and_below_the_sorted_threshold_the_stock_block_runs():
    model = _model()
    combine.install(model)
    x = _x(64)
    reference = _stock(model.mlp, x)
    narrow = _x(4)  # 32 routed rows: mlx-lm does not sort
    narrow_reference = _stock(model.mlp, narrow)
    out = model.mlp(x)  # no phase: decode or verify
    with attention_phase("verify"):
        verify = model.mlp(x)
    with attention_phase("prefill"):
        small = model.mlp(narrow)
    mx.eval(reference, narrow_reference, out, verify, small)
    for got, want in ((out, reference), (verify, reference), (small, narrow_reference)):
        assert mx.array_equal(_bits(got), _bits(want)).item()
    stats = combine.stats()
    assert stats["combined_forwards"] == 0 and stats["checks"] == 0
    assert stats["stock_forwards"] == 1


def test_a_kernel_that_differs_is_turned_off_for_the_process(monkeypatch, capfd):
    from mtplx.kernels import qwen4_moe_prefill_combine as kernel

    real = kernel._launch
    monkeypatch.setattr(kernel, "_launch", lambda *a: real(*a) + mx.array(1.0, dtype=mx.bfloat16))
    model = _model()
    combine.install(model)
    x = _x(64)
    reference = _stock(model.mlp, x)
    with attention_phase("prefill"):
        first = model.mlp(x)
        second = model.mlp(x)
    mx.eval(reference, first, second)
    assert mx.array_equal(_bits(first), _bits(reference)).item()
    assert mx.array_equal(_bits(second), _bits(reference)).item()
    stats = combine.stats()
    assert stats["check_failures"] == 1 and stats["combined_forwards"] == 0
    assert stats["stock_forwards"] == 1
    assert "[moe-prefill-combine] off for" in capfd.readouterr().err
    from mtplx import demotions

    assert "moe_prefill_combine_check_failed" in demotions.KINDS


def test_the_switch_off_leaves_the_stock_class(monkeypatch):
    monkeypatch.setenv(combine.ENV, "0")
    model = _model()
    assert combine.install(model) == {"installed": 0, "reason": "switched_off"}
    assert type(model.mlp) is Qwen3NextSparseMoeBlock


def test_switch_glu_sorted_is_the_stock_call_without_its_unsort():
    model = _model()
    block = model.mlp
    x = _x(64)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-TOP_K, axis=-1)[..., -TOP_K:]
    stock = block.switch_mlp(x, inds)
    y_sorted, inv_order = moe_sorted_gather.switch_glu_sorted(block.switch_mlp, x, inds)
    unsorted = y_sorted[inv_order].reshape(stock.shape)
    mx.eval(stock, unsorted)
    assert mx.array_equal(_bits(unsorted), _bits(stock)).item()
    # Below mlx-lm's sort threshold there is nothing sorted to hand out.
    small = _x(4)
    small_inds = mx.argpartition(mx.softmax(block.gate(small), axis=-1, precise=True), kth=-TOP_K, axis=-1)[..., -TOP_K:]
    assert moe_sorted_gather.switch_glu_sorted(block.switch_mlp, small, small_inds) is None
