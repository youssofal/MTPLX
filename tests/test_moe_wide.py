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
from mtplx.kernels.first_use import Mismatch, ProofCache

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


@pytest.fixture
def pack(monkeypatch):
    """Five layers of two kinds on a Mac with a matrix unit, the step asked for, and a check that ``wrong`` can fail."""
    layers = [SimpleNamespace(mlp=SimpleNamespace(bits=bits, num_experts=E)) for bits in (4, 4, 8, 4, 8)]
    monkeypatch.setenv(launch_cuts.ENV, "a,+moe_wide")
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(moe_wide, "_refusal", lambda layer: None)
    monkeypatch.setattr(mg, "geometry_of", lambda block, layer=None: ("same",))
    monkeypatch.setattr(mg, "_stream_dtype_of", lambda block: mx.bfloat16)
    monkeypatch.setattr(mg, "packing_of", lambda block: Packing(block.bits))
    launch_cuts.reset_for_tests()
    checked, wrong = [], set()
    monkeypatch.setattr(moe_wide, "_check", lambda block: checked.append(block.bits) or ((None, Mismatch("far off")) if block.bits in wrong else (True, None)))
    yield SimpleNamespace(layers=layers, checked=checked, wrong=wrong, install=lambda: moe_wide.install(layers, ProofCache(None, None)))
    launch_cuts.reset_for_tests()


def test_it_is_checked_once_for_each_kind_of_layer_and_never_again_for_a_width(pack, capsys):
    report = pack.install()
    assert pack.checked == [4, 8] and report["from_rows"] == {8: 3, 17: 2} and not report["declined"]
    assert [moe_wide.serves(layer.mlp, 8) for layer in pack.layers] == [True, True, False, True, False]
    assert all(moe_wide.serves(layer.mlp, 17) for layer in pack.layers)
    assert launch_cuts.report()[moe_wide.CUT]["proven"] is True and "WARNING" not in capsys.readouterr().err


@pytest.mark.parametrize("wrong, layers", [({8}, 2), ({4, 8}, 5)])
def test_a_layer_whose_check_fails_keeps_the_present_step_and_says_so(pack, capsys, wrong, layers):
    pack.wrong |= wrong
    assert pack.install()["declined"] == {"far off": layers}
    assert not moe_wide.serves(pack.layers[2].mlp, 64)
    seen = launch_cuts.report()[moe_wide.CUT]
    assert seen["declined"] == {"far off": len(wrong)} and seen["proven"] is (len(wrong) == 1)
    assert f"slower expert step on {layers} of 5 layers: far off" in capsys.readouterr().err


def test_a_layer_whose_packing_is_refused_is_counted_and_named(pack, capsys, monkeypatch):
    monkeypatch.setattr(moe_wide, "_refusal", lambda layer: "no matrix products" if layer.mlp.bits == 8 else None)
    assert pack.install()["declined"] == {"no matrix products": 2} and pack.checked == [4]
    assert launch_cuts.report()[moe_wide.CUT]["declined"] == {"no matrix products": 2}
    assert "slower expert step on 2 of 5 layers: no matrix products" in capsys.readouterr().err


def test_a_mac_or_a_model_it_is_not_meant_for_shows_in_health_without_a_warning(pack, capsys, monkeypatch):
    for layer in pack.layers:
        layer.mlp.num_experts = 512
    pack.install()
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    pack.install()
    assert launch_cuts.report()[moe_wide.CUT]["declined"] == {"not timed above 256 experts": 1, "no matrix unit": 1}
    assert not pack.checked and not any(moe_wide.serves(layer.mlp, 64) for layer in pack.layers) and not capsys.readouterr().err


@pytest.mark.parametrize("switch", [None, "0", "a,-moe_wide"])
def test_it_serves_only_when_the_switch_asks_for_it(pack, monkeypatch, switch):
    """It rounds differently, so it is no default before the founder's go (``launch_cuts.ADMITTED_BEYOND_A``)."""
    monkeypatch.delenv(launch_cuts.ENV) if switch is None else monkeypatch.setenv(launch_cuts.ENV, switch)
    assert not pack.install()["from_rows"] and not pack.checked
    assert not any(moe_wide.serves(layer.mlp, 64) for layer in pack.layers)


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


@pytest.mark.parametrize("streams, words, runs", [(24, 1, [16, 8]), (32, 1, [16, 16]), (8, 5, [16, 16, 8]), (16, 1, [16]), (1, 24, None)])
def test_a_group_of_a_size_nobody_has_checked_runs_sixteen_rows_at_a_time(monkeypatch, streams, words, runs):
    from mtplx.models.qwen4_exp import DecoderLayer

    ran = []

    def forward(block, x, hyper=None, inject=None, *, down_mode):
        ran.append(x.size // x.shape[-1])
        return x + 1 if hyper is None else hyper + inject * (x + 1)

    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(mg, "forward", forward)
    block = SimpleNamespace(**{mg._ATTR: tuple(range(1, 17)), mg._DTYPE_ATTR: mx.float32})
    x, hyper, inject = (normal((streams, words, 4), seed) for seed in range(3))
    got = DecoderLayer._grouped_experts(SimpleNamespace(mlp=block), x, hyper, inject, False, streams=streams)
    raw = DecoderLayer._grouped_experts(SimpleNamespace(mlp=block), x, hyper, inject, True, streams=streams)
    if runs is None:  # one agent's prompt piece: the way it always went
        assert got is raw is None and not ran
        return
    assert ran == runs * 2
    assert mx.array_equal(got, hyper + inject * (x + 1)) and mx.array_equal(raw[1][0], x + 1)


def test_prompts_read_together_keep_the_kernels_they_have_alone():
    from mtplx.models.qwen4_exp import DecoderLayer

    seen = []

    class Layer(dict):
        is_linear = True
        linear_attn = SimpleNamespace(forward_packed=lambda mixed, spans, caches: mixed)

        def attn_hyper_connection(self, hidden, pending=None):
            return hidden, "hyper", "inject"

        mlp_hyper_connection = attn_hyper_connection

        def _grouped_experts(self, *_, streams):
            seen.append(streams)
            return "served"

    out = DecoderLayer.forward_packed(Layer(), mx.zeros((1, 40, 4)), input_ids=mx.zeros((1, 40)), spans=[(0, 20), (20, 40)], caches=[None, None])
    assert out == "served" and seen == [1]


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
@pytest.mark.parametrize("signed", [None, False, True])
def test_the_router_for_any_group_gives_the_exact_routers_bits(signed, dtype):
    """``signed`` None: no rotation beside it, as with 8-bit experts."""
    packing = mg.GroupedMoePacking(routed_bits=4, routed_group=32, shared_bits=8, shared_group=64, router_bits=8, router_group=64, has_shared=True)
    geom = mg.GroupedMoeGeometry(H, E, TOP_K, 512, 512, 4, True)
    router, gate = (mx.quantize(normal((n, H), n, dtype, 0.05), group_size=64, bits=8) for n in (E, 1))
    signs = mx.where(normal((H,), 5) > 0, 1, -1).astype(mx.int8) if signed else None
    run = mg.route_logits if signed is None else lambda x, router, gate, **k: mg.route_logits_prerotate(x, router, gate, signs, **k)
    x = normal((128, H), 6, dtype)
    # Eight rows at a time, on the kernel that carries its row count.
    exact = [mx.concatenate(part) for part in zip(*(run(x[i:i + 8], router, gate, packing=packing, geom=geom)[: 2 + (signed is not None)] for i in range(0, 128, 8)))]
    for rows in (8, 9, 12, 13, 16, 17, 40, 64, 65, 127, 128):
        for got, want in zip(run(x[:rows], router, gate, packing=packing, geom=geom, any_rows=True), exact):
            assert launch_cuts.bits_equal(got, want[:rows]), rows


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
    first, second = (mx.contiguous(moe_wide._sample(block, 2 * rows, 128, mx.bfloat16)[:, half]) for half in (slice(0, rows), slice(rows, None)))
    hyper, inject = normal((1, rows, 4 * 128), rows, mx.bfloat16), normal((1, rows, 4), rows + 1, mx.bfloat16)
    step = lambda x: [moe_wide.forward(block, x, hyper, inject)]
    mg._prime_routed_views(block)
    held = [*arrays_of(block), mg.silu_table(mx.bfloat16), mg.gate_table(mx.bfloat16), hyper, inject]
    (want,) = step(second)
    mx.eval(held, first, second, want)
    engine().pin(held)
    program, _ = engine().record_function(step, [first], name=f"wide{rows}")
    (replayed,) = engine().run(program, [second])  # other rows, so other experts and another launch size
    assert mx.array_equal(replayed, want)


@gpu
@pytest.mark.skipif(not os.environ.get("MTPLX_NATIVE_ENGINE_MODULE"), reason="set INKLING_TEST_ENGINE: the engine must load before any kernel is compiled")
@pytest.mark.parametrize("routed", ["lut4_lm", "affine"])
def test_a_new_group_size_has_no_kernel_left_to_build(routed):
    """The check at load runs 8, 12 and 40 rows. Every other size launches the kernels those built."""
    from mtplx.engine.runtime import engine

    block = tiny_block(routed, routed, mx.bfloat16)
    mg._prime_routed_views(block)
    engine().pin([*arrays_of(block), mg.silu_table(mx.bfloat16), mg.gate_table(mx.bfloat16)])

    def ours(rows):
        x = mx.contiguous(moe_wide._sample(block, rows, 128, mx.bfloat16))
        mx.eval(x)
        program, _ = engine().record_function(lambda x: [moe_wide.forward(block, x)], [x], name=f"size{rows}")
        return {step.kernel_name for step in program.ir.steps if step.kernel_name.startswith("custom_kernel_")}

    built = ours(8) | ours(12) | ours(40)
    assert len(built) >= 6
    assert not {rows: new for rows in (9, 13, 16, 17, 33, 64, 65, 100, 128) if (new := ours(rows) - built)}
