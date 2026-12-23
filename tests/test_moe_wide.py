"""The expert step for a group of rows: who gets it, how it ranks and groups the picks, what it adds up."""

import os
from types import SimpleNamespace
from typing import NamedTuple

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mg
from mtplx.kernels import moe_wide

gpu = pytest.mark.skipif(
    mx.default_device() != mx.gpu or not nax_detect.nax_available(), reason="needs a GPU with a matrix unit")

E, H, TOP_K = 256, 2048, 8
DTYPES = [mx.bfloat16, mx.float16]


def normal(shape, seed, dtype=mx.float32, scale=1.0):
    return (mx.random.normal(shape, key=mx.random.key(seed)) * scale).astype(dtype)


def close(got, want, bound):
    got, want = np.array(got.astype(mx.float32)), np.asarray(want, np.float32)
    assert np.isfinite(got).all()
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert error < bound, f"relative error {error:.2e}"


class Packing(NamedTuple):
    routed_bits: int


def test_serves_from_its_first_width_and_only_its_own_type(monkeypatch):
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    block = SimpleNamespace()
    assert not moe_wide.serves(block, 32, mx.bfloat16)
    setattr(block, moe_wide._ATTR, (12, mx.bfloat16))
    assert [moe_wide.serves(block, rows, mx.bfloat16) for rows in (11, 12, 128, 129)] == [False, True, True, False]
    assert moe_wide.serves(block, 32) and not moe_wide.serves(block, 32, mx.float16)


def test_it_is_checked_once_for_each_kind_of_layer_and_never_again_for_a_width(monkeypatch):
    layers = [SimpleNamespace(mlp=SimpleNamespace(bits=bits)) for bits in (4, 4, 8, 4, 8)]
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(moe_wide, "_refusal", lambda layer: None)
    monkeypatch.setattr(mg, "geometry_of", lambda block, layer=None: ("same",))
    monkeypatch.setattr(mg, "_stream_dtype_of", lambda block: mx.bfloat16)
    monkeypatch.setattr(mg, "packing_of", lambda block: Packing(block.bits))
    checked = []
    proofs = SimpleNamespace(verdict=lambda cut, key, prove: checked.append(key) or ((True, None) if "8" not in key else (None, "wrong")))
    report = moe_wide.install(layers, proofs)
    assert len(checked) == 2 and report["from_rows"] == {8: 3} and report["declined"] == {"wrong": 2}
    assert [moe_wide.serves(layer.mlp, 8) for layer in layers] == [True, True, False, True, False]
    assert moe_wide._first_rows(layers[2].mlp) == 16
    monkeypatch.setenv(launch_cuts.ENV, "a,-moe_wide")
    assert moe_wide.install(layers, proofs)["declined"] == {"switched off": 5} and len(checked) == 2


@pytest.mark.parametrize("streams, rows, wide", [(1, 16, False), (1, 17, False), (2, 8, True), (16, 16, True)])
def test_only_rounds_of_several_streams_take_the_wide_step(monkeypatch, streams, rows, wide):
    from mtplx.models.qwen4_exp import DecoderLayer

    monkeypatch.setattr(moe_wide, "serves", lambda block, rows, dtype=None: True)
    monkeypatch.setattr(moe_wide, "forward", lambda block, x, *rest: "wide")
    monkeypatch.setattr(mg, "serves", lambda block, rows, dtype: True)
    monkeypatch.setattr(mg, "forward", lambda block, x, *rest, down_mode: "exact")
    mixed = mx.zeros((1, rows, 4))
    got = DecoderLayer._grouped_experts(SimpleNamespace(mlp=SimpleNamespace()), mixed, "hyper", "inject", False, streams=streams)
    assert got == ("wide" if wide else "exact")


@gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [8, 33, 64, 128])
def test_route_makes_the_stock_choices_and_a_sorted_grouping(rows, dtype):
    logits, shared = normal((rows, E), rows, dtype, 2.0), normal((rows,), rows + 1, dtype)
    scores, factor, g = moe_wide.route(logits, shared, mg.gate_table(dtype), top_k=TOP_K, normalize=True, hidden_tiles=16, down_tiles=32)
    p = mx.softmax(logits, axis=-1, precise=True)
    ids = mx.argpartition(p, kth=-TOP_K, axis=-1)[..., -TOP_K:]
    kept = mx.take_along_axis(p, ids, axis=-1)
    assert mx.array_equal(scores, kept / kept.sum(axis=-1, keepdims=True))
    assert mx.array_equal(factor, mx.sigmoid(shared))
    flat = np.array(ids).reshape(-1)
    order = np.lexsort((np.arange(flat.size), flat))
    experts, starts = np.unique(flat[order], return_index=True)
    live = experts.size
    assert np.array(g.live_grid).tolist() == [16, live, 1, 32, live, 1]
    assert np.array_equal(np.array(g.unique_experts)[:live], experts)
    assert np.array_equal(np.array(g.pair_offsets)[: live + 1], np.append(starts, flat.size))
    assert np.array_equal(np.array(g.pair_indices), order)


@gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("streams", [0, 4])
def test_combine_weighs_the_picks_and_writes_the_streams(streams, dtype):
    rows = 9
    picks, scores = normal((rows * TOP_K, H), 1), mx.softmax(normal((rows, TOP_K), 2), axis=-1).astype(dtype)
    shared, factor = normal((rows, H), 3, dtype), mx.sigmoid(normal((rows,), 4)).astype(dtype)
    wide = lambda a: np.array(a.astype(mx.float32))
    block = np.einsum("rkh,rk->rh", wide(picks).reshape(rows, TOP_K, H), wide(scores)) + wide(shared) * wide(factor)[:, None]
    if not streams:
        return close(moe_wide.combine(picks, scores, shared, factor), block, 3e-3)
    hyper, inject = normal((rows, streams * H), 5, dtype), normal((rows, streams), 6, dtype)
    want = wide(hyper) + (block[:, None] * wide(inject)[..., None]).reshape(rows, -1)
    close(moe_wide.combine(picks, scores, shared, factor, hyper, inject), want, 3e-3)


def arrays_of(thing):
    """Every array a block holds, however deep."""
    if isinstance(thing, mx.array):
        return [thing]
    parts = thing.values() if isinstance(thing, dict) else thing if isinstance(thing, (tuple, list)) else getattr(thing, "__dict__", {}).values()
    return [a for part in parts for a in arrays_of(part)]


def tiny_block(routed, down, dtype):
    from tests.test_moe_staged_nax import _make_tiny_moe_block

    packing = lambda mode: (mode, 4, 32) if mode == "lut4_lm" else (mode, 8, 64)
    (rm, rb, rg), (dm, db, dg) = packing(routed), packing(down)
    return _make_tiny_moe_block(
        np.random.default_rng(3), hidden=128, inter=64, shared_inter=64, num_experts=128, top_k=4, routed_mode=rm, routed_bits=rb,
        routed_group=rg, down_mode=dm, down_bits=db, down_group=dg, dtype=dtype)


@gpu
@pytest.mark.parametrize("routed, down, dtype", [("lut4_lm", "lut4_lm", mx.bfloat16), ("lut4_lm", "affine", mx.bfloat16),
                                                 ("affine", "affine", mx.bfloat16), ("affine", "affine", mx.float16)])
def test_the_step_matches_the_exact_one_at_every_width(routed, down, dtype):
    block = tiny_block(routed, down, dtype)
    for rows in (8, 16, 40, 128):
        x = moe_wide._sample(block, rows, 128, dtype)
        hyper, inject = normal((1, rows, 4 * 128), rows, dtype), normal((1, rows, 4), rows + 1, dtype)
        # Eight rows at a time go through today's exact step: a row does not depend on its neighbours.
        want = mx.concatenate([mg.forward(block, x[:, i:i + 8], hyper[:, i:i + 8], inject[:, i:i + 8], allow_staged_nax=False) for i in range(0, rows, 8)], axis=1)
        got = moe_wide.forward(block, x, hyper, inject)
        assert mg._lut4_outputs_close(want, got, dtype) is None, rows


@gpu
@pytest.mark.skipif(not os.environ.get("MTPLX_NATIVE_ENGINE_MODULE"), reason="set INKLING_TEST_ENGINE: the engine must load before any kernel is compiled")
@pytest.mark.parametrize("rows", [8, 40])
def test_a_recorded_round_launches_only_the_live_experts_and_gives_the_same_bits(rows):
    from mtplx.engine.runtime import engine

    block = tiny_block("lut4_lm", "lut4_lm", mx.bfloat16)
    first, second = (moe_wide._sample(block, 2 * rows, 128, mx.bfloat16)[:, half] for half in (slice(0, rows), slice(rows, None)))
    hyper, inject = normal((1, rows, 4 * 128), rows, mx.bfloat16), normal((1, rows, 4), rows + 1, mx.bfloat16)
    step = lambda x: [moe_wide.forward(block, x, hyper, inject)]
    mg._prime_routed_views(block)
    held = [*arrays_of(block), mg.silu_table(mx.bfloat16), mg.gate_table(mx.bfloat16), hyper, inject]
    mx.eval(held)
    engine().pin(held)
    program, _ = engine().record_function(step, [mx.contiguous(first)], name=f"wide{rows}")
    (replayed,) = engine().run(program, [mx.contiguous(second)])  # other rows, so other experts and another launch size
    assert mx.array_equal(replayed, step(second)[0])
