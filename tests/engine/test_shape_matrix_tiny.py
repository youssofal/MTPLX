"""Every candidate shape of a Qwen 4 27B, at suite size, through the product's decode loop.

Each shape is built from the config a pack of that shape would carry, under a
``model_type`` no code knows, and served on the fixed verify lane with the
draft head. With the native engine on, the tokens and every round's verify
logits and hidden rows must be those of the engine off, bit for bit: text
turns and image turns, at the native sampler and greedy.

A shape that cannot take the lane fails here, today, instead of booting slow
on the day its weights are published.
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    RoundTap,
    bank_report,
    bind_runtime,
    build_pack,
    generate,
    image_prompt,
    native_report,
    real_engine_available,
)

import mtplx.graphbank as graphbank
from mtplx import demotions
from mtplx.backends import candidate_shapes, fences
from mtplx.backends.geometry import Geometry

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
)

#: The hyper-connection shapes; the plain trunk is the dense backend's.
SHAPES = [shape for shape in candidate_shapes.SHAPES if shape is not candidate_shapes.DENSE_PLAIN]
EXECUTORS = [
    "stand_in",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built"),
    ),
]


@pytest.fixture(scope="module", params=SHAPES, ids=lambda shape: shape.name)
def shaped(request):
    shape = request.param
    pack = build_pack(config=shape.config(tiny=True), ngram="device")
    yield shape, pack
    pack[3]()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    # The product profile's commit after a rejection.
    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    demotions.reset()
    yield
    demotions.reset()


def _engine_off(pack, monkeypatch, tap, **request):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    assert native_report(result)["native"] == 0
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    return result, tap.take()


def test_the_model_is_the_shape_its_config_describes(shaped):
    shape, (_smoke, model, _rows, _restore) = shaped
    text = model.language_model
    geometry = shape.geometry(tiny=True)
    layers = text.model.layers
    assert len(layers) == geometry.layers
    assert [index for index, layer in enumerate(layers) if layer.is_linear] == list(geometry.recurrent_layers)
    assert ("switch_mlp" in layers[0].mlp) is (geometry.experts is not None)
    assert [index for index, layer in enumerate(layers) if "ple" in layer] == list(
        geometry.ngram.layers if geometry.ngram else ()
    )
    attention = layers[geometry.attention_layers[0]].self_attn
    assert (attention.indexer is not None) is (geometry.selected_rows is not None)
    assert len(text.mtp.layers) == geometry.draft_head.layers == len(text.make_mtp_cache())
    assert not fences.FIXED_VERIFY.why_not(geometry)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_engine_on_gives_the_tokens_and_logits_of_engine_off(shaped, monkeypatch, executor, sampler):
    _shape, pack = shaped
    tap = RoundTap(monkeypatch)
    off, off_rounds = _engine_off(pack, monkeypatch, tap, sampler=sampler, max_tokens=64)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, sampler=sampler, max_tokens=64)
    assert on.tokens == off.tokens and len(on.tokens) == 64
    assert tap.take() == off_rounds
    bank, report = bank_report(on), native_report(on)
    assert report["programs_refused"] == {} and report["programs_built"] >= 1
    assert report["native"] > 0, report
    assert bank["fallback_calls"] == 0


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_image_turn_takes_the_same_lane(shaped, monkeypatch, executor):
    """Law 1: an image turn gets what a text turn gets, in every shape."""

    _shape, pack = shaped
    ids, table, delta = image_prompt()
    tap = RoundTap(monkeypatch)
    off, off_rounds = _engine_off(pack, monkeypatch, tap, ids=ids, table=table, delta=delta, max_tokens=64)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, ids=ids, table=table, delta=delta, max_tokens=64)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(on)
    assert report["programs_refused"] == {} and report["native"] > 0, report


def test_the_lane_plan_says_what_a_shape_does_not_get(shaped):
    """Nothing declines in silence: a shape outside a fence is told so, with what it costs."""

    shape, _pack = shaped
    plan = fences.plan(shape.config())
    assert plan is not None and plan.serves(fences.FIXED_VERIFY)
    if shape is candidate_shapes.FLASH_NEXT:
        assert plan.declined == () and plan.lines() == []
        return
    assert plan.geometry == Geometry.from_config(shape.config())
    declined = {verdict.fence.name for verdict in plan.declined}
    assert "stream_kernels" in declined  # every candidate is wider or narrower than 2,560
    for line in plan.lines()[1:]:
        assert " off for this pack: " in line and "Without it, " in line
