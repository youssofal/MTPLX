"""The expert block's four launches inside the real generation loop.

Two models with the same weights, a Qwen3.5-MoE at sizes where the library
runs the products the 35B's sizes get (512 wide, 32 experts, top 8, 512-wide
intermediates, 4-bit, a one-layer MoE draft head): one as loaded, one with the
launch cut ``expert_block`` installed.  Driven through
``generation.generate_mtpk`` on the capture-commit lane, they must give the
same tokens and the same verify logits and hidden rows in every round:

* on the compiled verify bank served by MLX,
* on the bank replayed by the native engine (and by the stand-in executor),
* with prompt-lookup windows (wider verifies) on,
* and on the eager verify forward.

The second model's verify programs are the ones with the four launches in
them: the cut's counter shows each width it served.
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
from mtplx import demotions, moe_prefill_combine  # noqa: E402
from mtplx.kernels import expert_block, launch_cuts  # noqa: E402
from mtplx.mtp_patch import MTPContract  # noqa: E402
from mtplx.runtime import MTPLXRuntime  # noqa: E402
from tests.a3b_tiny_synth import tiny_model_with_draft_head  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernels are Metal kernels")

MID = dict(
    hidden_size=512,
    num_experts=32,
    num_experts_per_tok=8,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
)
SWITCH_ON = f"a,+{expert_block.CUT}"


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
    """``(stock, bound)``: the same weights, the second as the loader leaves a model: the prefill combine
    installed on its expert blocks, then the lane bound to them."""

    stock = _runtime(tmp_path_factory, "mid-a3b-stock")
    bound = _runtime(tmp_path_factory, "mid-a3b-expert-block")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(launch_cuts.ENV, SWITCH_ON)
        patch.delenv(moe_prefill_combine.ENV, raising=False)
        launch_cuts.reset_for_tests()
        expert_block.reset_state()
        assert moe_prefill_combine.install(bound.model)["installed"] >= 4
        report = expert_block.install(bound.model)
    assert report["layers"] == 4 and report["declined"] == {} and report["library"] == {}, report
    assert set(report["served"].values()) == {4}
    yield stock, bound
    expert_block.reset_state()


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
    demotions.reset()
    yield
    demotions.reset()


def _engaged() -> int:
    return launch_cuts.report()[expert_block.CUT]["engaged"]


def _refused() -> dict:
    """Declines of a decode forward.  A short forward outside the decode phases (a prompt's last rows) keeps
    the stock block by rule and is counted under its own reason: not a refusal of the lane."""

    counted = launch_cuts.report()[expert_block.CUT]["declined"]
    return {why: count for why, count in counted.items() if "outside the decode phases" not in why}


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
    assert _refused() == {}
    if sampler.temperature > 0:
        # The traced verify steps were built with the four launches (a step is traced once a width).
        assert _engaged() > 0
        assert any(label.endswith("compiled") for label in expert_block.engagement()["engaged"])
    else:
        # Under default row-stable greedy verify (Issue #700), M>1 defers to row-stable stock;
        # with row-stable greedy disabled, the 4-launch kernel engages and matches stock bit-for-bit.
        monkeypatch.setenv("MTPLX_ROW_STABLE_GREEDY_VERIFY", "0")
        off_rs0, off_rs0_rounds = _reference(stock, monkeypatch, tap, sampler=sampler)
        on_rs0, on_rs0_rounds = _reference(bound, monkeypatch, tap, sampler=sampler)
        assert on_rs0.tokens == off_rs0.tokens and len(on_rs0.tokens) == MAX_TOKENS
        assert on_rs0_rounds == off_rs0_rounds
        assert _engaged() > 0
        assert any(label.endswith("compiled") for label in expert_block.engagement()["engaged"])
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
    print(f"\n[expert-block] {executor}: {report}")
    assert report["native"] > 0 and report["programs_refused"] == {}
    assert site.report()["programs_live"] >= 1
    second = _answer(bound)  # the first request's programs serve the second
    assert second.tokens == off.tokens and tap.take() == off_rounds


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
    assert any(label.endswith("eager") for label in expert_block.engagement()["engaged"])


def _combine_calls() -> int:
    counted = moe_prefill_combine.stats()
    return counted["combined_forwards"] + counted["stock_forwards"] + counted["check_failures"]


def test_a_prompt_runs_the_prefill_combine_and_the_answer_the_lane(pair, monkeypatch):
    """One request on the model as the loader leaves it: its prompt's chunk goes through the prefill combine's
    blocks, its verify forwards through the lane, and the tokens are the stock model's."""

    stock, bound = pair
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    off = _answer(stock, seed=SEED + 3)
    reached, engaged = _combine_calls(), _engaged()
    on = _answer(bound, seed=SEED + 3)
    assert on.tokens == off.tokens and len(on.tokens) == MAX_TOKENS
    print(f"\n[expert-block] prefill combine: {moe_prefill_combine.stats()}")
    assert _combine_calls() >= reached + 4  # every trunk block of the prompt's chunk
    assert _engaged() > engaged


def test_the_switch_off_leaves_a_bound_model_on_the_stock_block(pair, monkeypatch):
    stock, bound = pair
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{expert_block.CUT}")
    off = _answer(stock, seed=SEED + 2)
    before = _engaged()
    on = _answer(bound, seed=SEED + 2)
    assert on.tokens == off.tokens and _engaged() == before
