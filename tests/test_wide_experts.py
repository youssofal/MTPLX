"""The expert block of a round of many copied rows gives the prompt's bits, from one read of every expert."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx import nax_detect
from mtplx.compile_state import wide_round_body
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mg
from mtplx.kernels import moe_wide, wide_experts
from mtplx.models.qwen4_exp import DecoderLayer, Lut4SwitchLinear, SparseMoeBlock, _FusedGateUpSwitchGLU

E, H, TOP_K = 256, 2048, 8
DTYPES = [mx.bfloat16, mx.float16]
gpu = pytest.mark.skipif(mx.default_device() != mx.gpu or not nax_detect.nax_available(), reason="needs a GPU with a matrix unit")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(wide_experts, "_PROVEN", {})


def _block(routed, down, dtype):
    """An expert block of random weights in the modules a pack is loaded into."""
    from tests.test_moe_staged_nax import _make_tiny_moe_block

    packing = lambda mode: ("lut4_lm", 4, 32) if mode == "lut4_lm" else ("affine", int(mode), 64)
    (rm, rb, rg), (dm, db, dg) = packing(routed), packing(down)
    parts = _make_tiny_moe_block(
        np.random.default_rng(5), hidden=H, inter=512, shared_inter=512, num_experts=E, top_k=TOP_K, routed_mode=rm, routed_bits=rb,
        routed_group=rg, down_mode=dm, down_bits=db, down_group=dg, dtype=dtype)
    plain, tail = parts.switch_mlp, parts.switch_mlp.down_proj
    if dm == "lut4_lm":
        tail = Lut4SwitchLinear(512, H, E, scale_dtype=dtype, lut4_weight=tail.lut4_weight, scales=tail.scales, hadamard_in_signs=tail.hadamard_in_signs)
    else:
        tail = _made(QuantizedSwitchLinear, weight=tail.weight, scales=tail.scales, biases=tail.biases, group_size=dg, bits=db, mode=dm)
    parts.switch_mlp = _FusedGateUpSwitchGLU(
        tail, plain.gu_lut4_weight if rm == "lut4_lm" else plain.gu_weight, plain.gu_scales, plain.gu_biases, rg, rb, rm,
        gu_hadamard_in_signs=plain.gu_hadamard_in_signs, hadamard_block=plain.hadamard_block)
    return _made(SparseMoeBlock, **vars(parts), sharding_group=None)


def _made(module, **parts):
    made = module.__new__(module)
    nn.Module.__init__(made)
    for name, part in parts.items():
        setattr(made, name, part)
    return made


@gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [17, 24, 104, 128])
def test_one_launch_ranks_the_experts_and_lays_out_their_tiles(rows, dtype):
    logits = (mx.random.normal((rows, E), key=mx.random.key(rows)) * 2).astype(dtype)
    logits[:, 7] = 9  # one expert that every row picks: more rows than a tile holds
    shared = mx.random.normal((rows,), key=mx.random.key(rows + 1)).astype(dtype)
    scores, factor, row_of, place_of, schedule = moe_wide.route_tiles(
        logits, shared, mg.gate_table(dtype), top_k=TOP_K, normalize=True, hidden_tiles=16, down_tiles=32)
    p = mx.softmax(logits, axis=-1, precise=True)
    ids = mx.argpartition(p, kth=-TOP_K, axis=-1)[..., -TOP_K:]
    kept = mx.take_along_axis(p, ids, axis=-1)
    assert mx.array_equal(scores, kept / kept.sum(axis=-1, keepdims=True)) and mx.array_equal(factor, mx.sigmoid(shared))
    flat = np.array(ids).reshape(-1)
    order = np.lexsort((np.arange(flat.size), flat))
    assert np.array_equal(np.array(schedule.idx), flat[order]) and np.array_equal(np.array(row_of), order // TOP_K)
    assert np.array_equal(np.array(place_of)[order], np.arange(flat.size))
    tiles = np.array(schedule.tile_desc)[: int(schedule.tile_count.item())]
    want = [(first + at, expert, min(32, count - at), 0) for expert, first, count in zip(*np.unique(flat[order], return_index=True, return_counts=True)) for at in range(0, count, 32)]
    assert tiles.tolist() == [list(map(int, t)) for t in want] and len(want) <= schedule.max_tiles
    assert np.array(schedule.indirect_grid).tolist() == [16, len(want), 1, 32, len(want), 1]


@gpu
@pytest.mark.parametrize("routed, down, dtype", [("lut4_lm", "lut4_lm", mx.bfloat16), ("lut4_lm", "8", mx.bfloat16), ("8", "8", mx.bfloat16), ("4", "4", mx.bfloat16), ("8", "8", mx.float16)])
def test_the_step_has_the_bits_of_the_prompts_block(routed, down, dtype):
    assert wide_experts.same_bits_as_a_prompt(_block(routed, down, dtype), (17, 24, 104, 128))


@gpu
def test_a_block_whose_bits_differ_keeps_the_prompts_launches_and_says_so(monkeypatch, caplog):
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=_block("lut4_lm", "lut4_lm", mx.bfloat16)) for _ in range(2)])
    assert wide_experts.prove(model, (24,)) == 0 and all(wide_experts.serves(layer.mlp, 104) for layer in model.layers)
    assert not wide_experts.serves(model.layers[0].mlp, 129)
    honest = wide_experts.forward
    monkeypatch.setattr(wide_experts, "_PROVEN", {})
    monkeypatch.setattr(wide_experts, "forward", lambda block, x, **how: honest(block, x, **how) + 1)
    with caplog.at_level("WARNING"):
        assert wide_experts.prove(model, (24,)) == 2
    assert "2 of 2 layers keep the slower expert step" in caplog.text and not wide_experts.serves(model.layers[0].mlp, 24)
    assert launch_cuts.report()[wide_experts.CUT]["declined"]["other bits than the prompt's block"]


def test_a_waiting_request_stops_the_proof_between_two_kinds_of_blocks_and_the_next_call_goes_on(monkeypatch):
    kinds, compared = ["a", "b", "a", "c"], []
    monkeypatch.setattr(wide_experts, "_refusal", lambda block: None)
    monkeypatch.setattr(wide_experts.tiles, "_verify_wide_direct_ready", lambda: True)
    monkeypatch.setattr(mg, "packing_of", lambda block: (block.kind,))
    monkeypatch.setattr(mg, "geometry_of", lambda block: ())
    monkeypatch.setattr(mg, "_stream_dtype_of", lambda block: mx.bfloat16)
    monkeypatch.setattr(wide_experts, "same_bits_as_a_prompt", lambda block, rows: compared.append(block.kind) or True)
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(kind=kind)) for kind in kinds])
    waiting = iter([False, True])
    assert wide_experts.prove(model, (24,), lambda: next(waiting)) is None and compared == ["a"]
    assert wide_experts.prove(model, (24,), lambda: False) == 0 and compared == ["a", "b", "c"]
    assert all(getattr(layer.mlp, wide_experts._ATTR) for layer in model.layers)


@pytest.mark.parametrize("wide, proven, step", [(True, True, "wide"), (True, False, None), (False, True, "exact")])
def test_only_a_wide_round_takes_the_step(monkeypatch, wide, proven, step):
    from contextlib import nullcontext

    monkeypatch.setattr(wide_experts, "forward", lambda block, x: "wide")
    monkeypatch.setattr(mg, "serves", lambda block, rows, dtype: True)
    monkeypatch.setattr(mg, "forward", lambda block, x, *rest, down_mode: "exact")
    layer = SimpleNamespace(mlp=SimpleNamespace(**{wide_experts._ATTR: proven}))
    with wide_round_body(compiled=False) if wide else nullcontext():
        got = DecoderLayer._grouped_experts(layer, mx.zeros((1, 24, 4)), "hyper", "inject", True, streams=1)
    assert got == (None if step is None else ("hyper", (step, "inject")))
