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
    monkeypatch.setattr(combine, "_INSTALL", dict.fromkeys(combine._INSTALL, 0))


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
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_balance_packs_six_bit_experts_take_the_combined_tail(bits, dtype):
    """The Optimized Balance packs quantize experts to 6 bits: the routed
    products stay on MLX's sorted kernel there, and the tail still combines."""

    model = _model(bits=bits)
    model.set_dtype(dtype)
    x = _x(300).astype(dtype)
    reference = _stock(model.mlp, x)
    combine.install(model)
    with attention_phase("prefill"):
        got = model.mlp(x)
    mx.eval(reference, got)
    assert mx.array_equal(_bits(got), _bits(reference)).item()
    stats = combine.stats()
    assert stats["check_failures"] == 0 and stats["combined_forwards"] == 1


def test_a_cached_prefill_combine_proof_belongs_to_its_operand_type(tmp_path):
    from mtplx.kernels.first_use import ProofCache

    for dtype, expected_checks in ((mx.bfloat16, 1), (mx.float16, 1), (mx.float16, 0)):
        model = _model()
        model.set_dtype(dtype)
        proofs = ProofCache("same weights and GPU", tmp_path)
        combine.install(model, proofs=proofs)
        x = _x(64).astype(dtype)
        with attention_phase("prefill"):
            got = model.mlp(x)
        assert mx.array_equal(_bits(got), _bits(_stock(model.mlp, x))).item()
        assert proofs.checks == expected_checks
    assert combine.stats()["combined_forwards"] == 3


def test_one_check_per_shape_class_covers_every_prefill_length_on_this_mac(tmp_path):
    """Agent turns rarely repeat a suffix length: a check per length would put a
    second stock MoE forward and a sync into most first prompts after an update.
    The bits depend on the element types, top_k and the width, so the first
    eligible prefill checks the class once and a later boot checks nothing."""

    from mtplx.kernels.first_use import ProofCache

    model = _model()
    proofs = ProofCache("same weights and GPU", tmp_path)
    combine.install(model, proofs=proofs)
    for rows in (8, 64, 300):
        x = _x(rows, seed=rows)
        with attention_phase("prefill"):
            got = model.mlp(x)
        assert mx.array_equal(_bits(got), _bits(_stock(model.mlp, x))).item()
    assert proofs.checks == 1 and combine.stats()["checks"] == 1

    later_boot = _model()
    warm = ProofCache("same weights and GPU", tmp_path)
    combine.install(later_boot, proofs=warm)
    x = _x(600, seed=600)
    with attention_phase("prefill"):
        got = later_boot.mlp(x)
    assert mx.array_equal(_bits(got), _bits(_stock(later_boot.mlp, x))).item()
    assert warm.checks == 0
    stats = combine.stats()
    assert stats["checks"] == 1 and stats["check_failures"] == 0 and stats["combined_forwards"] == 4


def test_the_shape_class_leaves_out_the_row_count_only():
    block = SimpleNamespace(top_k=TOP_K)
    scores = mx.zeros((3, TOP_K), dtype=mx.float32)
    classes = {combine._shape_class(block, _x(rows), scores, rows) for rows in (8, 64, 4096)}
    assert classes == {(TOP_K, HIDDEN, "mlx.core.bfloat16", "mlx.core.float32", "int32")}
    assert combine._shape_class(block, _x(8).astype(mx.float16), scores, 8)[2] == "mlx.core.float16"
    # MLX's 64-bit-index column sum is another stock kernel: its own class.
    assert combine._shape_class(block, _x(8), scores, 2**31 // (TOP_K * HIDDEN) + 1)[-1] == "int64"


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


def test_an_object_without_a_module_tree_has_nothing_to_swap():
    """The loader runs the install on every model; another family's test
    double (the DeepSeek-V4 runtime tests) has no module tree."""

    assert combine.install(SimpleNamespace(layers=[])) == {"installed": 0, "reason": "no_module_tree"}
    assert combine.stats()["blocks"] == 0


class _OtherLane(Qwen3NextSparseMoeBlock):
    """A lane installed before the combine that swaps the block's class (the
    expert block lane did, before d202199f: every trunk block skipped)."""


def test_a_block_another_lane_owns_first_is_counted_and_visible(capfd):
    from mtplx import demotions

    model = _model()
    model.other = _model(seed=4).mlp  # a second block, as a trunk has forty
    model.other.__class__ = _OtherLane
    before = demotions.counts().get("moe_prefill_combine_blocks_owned_elsewhere", 0)
    report = combine.install(model)
    where = f"{_OtherLane.__module__}.{_OtherLane.__qualname__}"
    assert report == {"installed": 1, "already": 0, "owned_elsewhere": {where: 1}}
    assert type(model.other) is _OtherLane  # the other lane keeps its block
    stats = combine.stats()
    assert stats["blocks"] == 1 and stats["owned_elsewhere"] == 1  # on every request row
    assert "[moe-prefill-combine] not on for 1 MoE blocks" in capfd.readouterr().err
    assert demotions.counts().get("moe_prefill_combine_blocks_owned_elsewhere", 0) == before + 1
    assert "moe_prefill_combine_blocks_owned_elsewhere" in demotions.KINDS


def test_a_lane_bound_on_the_combined_block_keeps_the_combined_prefill_tail():
    """The order the loader uses since d202199f: the combine first, then a
    lane that binds the block's class (decode rows its own, every other call
    the class it was given). Prefill still takes the combine, and installing
    again counts the block as already served."""

    model = _model()
    x = _x(64)
    reference = _stock(model.mlp, x)
    assert combine.install(model)["installed"] == 1
    base = type(model.mlp)

    class _LaterLane(base):
        calls = 0

        def __call__(self, x):
            type(self).calls += 1
            return base.__call__(self, x)

    model.mlp.__class__ = _LaterLane
    with attention_phase("prefill"):
        got = model.mlp(x)
    mx.eval(reference, got)
    assert mx.array_equal(_bits(got), _bits(reference)).item()
    assert _LaterLane.calls == 1
    assert combine.stats()["combined_forwards"] == 1
    assert combine.install(model) == {"installed": 0, "already": 1}
    assert combine.stats()["blocks"] == 1 and combine.stats()["owned_elsewhere"] == 0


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
