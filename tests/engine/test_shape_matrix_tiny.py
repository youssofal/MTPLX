"""Every candidate shape of a Qwen 4 27B, at suite size, through the product's decode loop.

Each shape is built from the config a pack of that shape would carry, under a
``model_type`` no code knows, and served on the fixed verify lane with the
draft head. With the native engine on, the tokens and every round's verify
logits and hidden rows must be those of the engine off, bit for bit: text
turns and image turns, at the native sampler and greedy.

A shape the lane does not serve is in ``OFF_THE_LANE`` by the fence's own
answer, never by a list kept here: it is shown to decode, drafted, on MLX's
own rounds, and its plan says what it lacks. So a shape either takes the lane
in this file today or is known to boot slow, and why, before its weights are
published.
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
#: Those the compiled verify step serves: where the engine has something to replay.
ON_THE_LANE = [shape for shape in SHAPES if fences.plan(shape.config()).serves(fences.FIXED_VERIFY)]
OFF_THE_LANE = [shape for shape in SHAPES if shape not in ON_THE_LANE]
EXECUTORS = [
    "stand_in",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built"),
    ),
]


def _pack_of(shape):
    pack = build_pack(config=shape.config(tiny=True), ngram="device")
    yield shape, pack
    pack[3]()


@pytest.fixture(scope="module", params=ON_THE_LANE, ids=lambda shape: shape.name)
def shaped(request):
    yield from _pack_of(request.param)


@pytest.fixture(scope="module", params=OFF_THE_LANE, ids=lambda shape: shape.name)
def off_the_lane(request):
    yield from _pack_of(request.param)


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


#: The shapes on the lane that carry n-gram rows, at their own widths (the
#: trunk's, and half of it in dense-narrow-ngram).
WITH_NGRAM_ROWS = [shape for shape in ON_THE_LANE if shape.geometry(tiny=True).ngram is not None]


@pytest.mark.parametrize("shape", WITH_NGRAM_ROWS, ids=lambda shape: shape.name)
def test_the_step_is_the_eager_forward_on_rows_staged_from_the_table_on_disk(shape, tmp_path, monkeypatch):
    """A real pack's n-gram rows are read from its table on disk, gathered on
    the host and staged into the step (route ``staged_sidecar``). Every
    compiled verify call is checked against the eager forward on the same
    rows, bit for bit (``MTPLX_COMPILED_VERIFY=parity2``, the fixed-width
    lane's own instrument: every round's compiled output compared with the
    eager verifier's; the lane's admission refuses ``parity``), and the staged
    rows give the tokens the in-graph gather of the same table gives: at the
    trunk's width and narrower than the trunk."""

    # parity2 checks bit-exact equality between the compiled verify step and the
    # eager forward; disable the Class-C v3_hc_decode kernel whose
    # _hyper_residual_write route runs only outside in_compiled_step_body().
    monkeypatch.setenv("MTPLX_V3_HC_DECODE", "0")
    tokens = {}
    for where in ("device", "host"):
        pack = build_pack(config=shape.config(tiny=True), ngram=where, sidecar_dir=tmp_path)
        try:
            monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
            rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
            result = generate(pack, rt, monkeypatch, sampler=NATIVE, max_tokens=48, compiled="parity2")
        finally:
            pack[3]()
        bank = bank_report(result)
        assert len(result.tokens) == 48
        assert bank["parity2_calls"] > 0 and bank["parity2_divergent_calls"] == 0, bank.get("parity2_first_divergence")
        assert bank["fixed_m4"]["aux_route"] == ("staged_sidecar" if where == "host" else "materialized")
        tokens[where] = result.tokens
    assert tokens["host"] == tokens["device"]


def test_a_shape_outside_the_verify_step_still_decodes_with_its_draft_head(off_the_lane, monkeypatch):
    """No compiled step, so nothing for the engine to replay: every round is
    MLX's own. The shape is served all the same, drafted, and its plan says
    which fast path it lacks and why (``test_fences.py``)."""

    shape, pack = off_the_lane
    smoke, model, _rows, _restore = pack
    assert fences.FIXED_VERIFY.why_not(shape.geometry(tiny=True))
    assert model.language_model.model.layers[shape.geometry(tiny=True).attention_layers[0]].self_attn.indexer is None

    result = generate(pack, smoke._tiny_runtime(model), monkeypatch, sampler=NATIVE, max_tokens=64, compiled="0")

    assert len(result.tokens) == 64
    assert native_report(result).get("native", 0) == 0


@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: shape.name)
def test_the_lane_plan_says_what_a_shape_does_not_get(shape):
    """Nothing declines in silence: a shape outside a fence is told so, with what it costs."""

    plan = fences.plan(shape.config())
    assert plan is not None and plan.serves(fences.FIXED_VERIFY) is (shape in ON_THE_LANE)
    if shape is candidate_shapes.FLASH_NEXT:
        assert plan.declined == () and plan.lines() == []
        return
    assert plan.geometry == Geometry.from_config(shape.config())
    declined = {verdict.fence.name for verdict in plan.declined}
    assert declined  # every non-Flash-Next candidate declines at least one fence
    if shape is candidate_shapes.MIDSIZE_EXPERTS:
        assert "expert_lane" in declined  # 192 experts is not a multiple of 128
    else:
        assert "stream_kernels" in declined  # wider or narrower than 2048 / 2560
    for line in plan.lines()[1:]:
        assert " off for this pack: " in line and "Without it, " in line
