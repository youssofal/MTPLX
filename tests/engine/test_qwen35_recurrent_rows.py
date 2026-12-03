"""The recurrent rows launch inside the real generation loop.

Two models with the same weights, a Qwen3.5-MoE whose recurrent layers have
the 35B's head shape (heads of 128, two value heads a key head) and a
one-layer draft head: one as loaded, one with the launch cut
``recurrent_rows`` installed.  Driven through ``generation.generate_mtpk`` on
the capture-commit lane, which commits each round from what the verify forward
captured (the tape, the convolution states, the decay), they must give the
same tokens and the same verify logits and hidden rows in every round:

* on the compiled verify bank served by MLX,
* on the bank replayed by the native engine (and by the stand-in executor),
* with prompt-lookup windows (wider verifies) on,
* and on the eager verify forward.

A capture row that differed by a bit would show in the next round's state.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from e2e_tiny import native_report  # noqa: E402
from test_qwen35_verify_site import (  # noqa: E402
    EXECUTORS,
    FAMILY,
    GREEDY,
    MAX_TOKENS,
    SEED,
    _answer,
    _bank,
    _fresh_site,
    _reference,
    _RoundTap,
    _Tokenizer,
)

import mtplx.graphbank as graphbank  # noqa: E402
from mtplx import demotions, generation  # noqa: E402
from mtplx.kernels import launch_cuts, recurrent_rows  # noqa: E402
from mtplx.mtp_patch import MTPContract  # noqa: E402
from mtplx.runtime import MTPLXRuntime  # noqa: E402
from tests.a3b_tiny_synth import tiny_model_with_draft_head  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernel is a Metal kernel")

MID = dict(
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
)
SWITCH_ON = f"a,+{recurrent_rows.CUT}"
#: The verify core the server and the CLI start with: the lane serves that core's forward.
VERIFY_CORE = "linear-gdn-from-conv-tape"


def _runtime(tmp_path_factory, name: str) -> MTPLXRuntime:
    model = tiny_model_with_draft_head(tmp_path_factory.mktemp(name), **MID)
    return MTPLXRuntime(
        model=model,
        tokenizer=_Tokenizer(),
        model_path=Path(f"models/{name}"),
        mtp_enabled=True,
        contract=MTPContract(),
    )


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """``(stock, bound)``: the same weights, the second with the lane installed."""

    stock = _runtime(tmp_path_factory, "heads-a3b-stock")
    bound = _runtime(tmp_path_factory, "heads-a3b-recurrent-rows")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(launch_cuts.ENV, SWITCH_ON)
        launch_cuts.reset_for_tests()
        recurrent_rows.reset_state()
        report = recurrent_rows.install(bound.model)
    assert report["layers"] == 3 and report["declined"] == {}, report
    assert len(report["served"]) == len(recurrent_rows.WIDTHS) * 2
    yield stock, bound
    recurrent_rows.reset_state()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("MTPLX_NATIVE_ENGINE") or name.startswith("MTPLX_COMPILED_VERIFY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    # The site suite's requests name no verify core, which is the stock forward; every request here runs the
    # server's default core instead.
    generate = generation.generate_mtpk
    monkeypatch.setattr(generation, "generate_mtpk", lambda *args, **kwargs: generate(*args, **{"verify_core": VERIFY_CORE, **kwargs}))
    demotions.reset()
    yield
    demotions.reset()


def _engaged() -> int:
    return launch_cuts.report()[recurrent_rows.CUT]["engaged"]


def _refused() -> dict:
    """Declines of a verify forward.  A short forward that is neither a compiled step nor the eager verify
    (a prompt's last rows, a plain decode step) keeps the layer's own launches by rule: not a refusal."""

    counted = launch_cuts.report()[recurrent_rows.CUT]["declined"]
    return {why: count for why, count in counted.items() if "outside a compiled step" not in why}


@pytest.mark.parametrize("sampler", [FAMILY, GREEDY], ids=["family_sampler", "greedy"])
def test_the_compiled_bank_gives_the_stock_tokens_and_rounds(pair, monkeypatch, sampler):
    stock, bound = pair
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(stock, monkeypatch, tap, sampler=sampler)
    assert _bank(off)["compiled_calls"] >= 8
    on, on_rounds = _reference(bound, monkeypatch, tap, sampler=sampler)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    assert on_rounds == off_rounds  # every round's logits and hidden, bit for bit
    assert _bank(on)["compiled_calls"] == _bank(off)["compiled_calls"] and _bank(on)["fallback_calls"] == 0
    # The traced verify steps were built with the one launch a layer (a step is traced once a width).
    assert _engaged() > 0
    assert any(label.endswith("compiled") for label in recurrent_rows.engagement()["engaged"])
    assert _refused() == {}


@pytest.mark.parametrize("executor", EXECUTORS)
def test_the_native_engine_replays_the_four_launches(pair, monkeypatch, executor):
    stock, bound = pair
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(stock, monkeypatch, tap)
    site = _fresh_site(bound, monkeypatch, executor)
    on = _answer(bound)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(on)
    print(f"\n[recurrent-rows] {executor}: {report}")
    assert report["native"] > 0 and report["programs_refused"] == {}
    assert site.report()["programs_live"] >= 1
    second = _answer(bound)  # the first request's programs serve the second
    assert second.tokens == off.tokens and tap.take() == off_rounds
    if executor == "native":
        warm = native_report(second)
        assert warm["cut_dispatches"][recurrent_rows.CUT] == 3 * warm["native"]


def test_prompt_lookup_windows_take_the_wider_widths(pair, monkeypatch):
    stock, bound = pair
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    tap = _RoundTap(monkeypatch)
    off, off_rounds = _reference(stock, monkeypatch, tap, seed=SEED + 1)
    on, on_rounds = _reference(bound, monkeypatch, tap, seed=SEED + 1)
    assert on.tokens == off.tokens and on_rounds == off_rounds
    assert _refused() == {}


def test_the_eager_verify_forward_gives_the_stock_tokens(pair, monkeypatch):
    stock, bound = pair
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    off = _answer(stock)
    before = _engaged()
    on = _answer(bound)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    assert _engaged() > before
    assert any(label.endswith("eager_verify") or "eager" in label for label in recurrent_rows.engagement()["engaged"])


def test_the_switch_off_leaves_a_bound_model_on_the_stock_block(pair, monkeypatch):
    stock, bound = pair
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv(launch_cuts.ENV, "a,-recurrent_rows")
    off = _answer(stock, seed=SEED + 2)
    before = _engaged()
    on = _answer(bound, seed=SEED + 2)
    assert on.tokens == off.tokens and _engaged() == before
