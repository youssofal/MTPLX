"""Whole decode rounds as one program (``mtplx/round_program.py``), inside the real decode loop.

On the tiny Qwen3.5-MoE (three gated delta-net layers and one full-attention
layer, routed experts, a one-layer draft head of the exact draft step's
geometry), driven through ``generation.generate_mtpk`` on the generic compiled
verify bank with the native engine:

* greedy answers with the switch on and off are the same tokens, and the
  rounds are served by the round program, most of them replayed natively,
  their first-use checks run on the key and value banks in place;
* rounds the program undoes (as for an accepted stop token) leave nothing
  behind: the stock round that then serves them gives the same answer;
* sampled answers are the same tokens for each seed: the device predicts each
  draw in float32, the host confirms it in float64 from the same uniforms,
  and a round it draws otherwise is undone and served by the stock round;
* the commit at a device-chosen kept count gives the stock commit's bits at
  every count on this GPU (``prove_commit``), and a wrong one is caught;
* a long answer crosses the draft extent's edge and the banks grow, exactly.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from e2e_tiny import real_engine_available  # noqa: E402

from mtplx import demotions, generation, round_program  # noqa: E402
from mtplx.engine import sites_qwen35  # noqa: E402
from mtplx.frspec_draft import _full_vocab_head  # noqa: E402
from mtplx.kernels import launch_cuts  # noqa: E402
from mtplx.mtp_patch import MTPContract  # noqa: E402
from mtplx.runtime import MTPLXRuntime  # noqa: E402
from mtplx.sampling import SamplerConfig  # noqa: E402
from tests.a3b_tiny_synth import prompt, tiny_model_with_draft_head  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not mx.metal.is_available(), reason="expert gathers need the GPU"),
    pytest.mark.skipif(not real_engine_available(), reason="this proof needs the native executor"),
]

GREEDY = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
FAMILY = SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)
CUTS = "a,+draft_input_norms,+verify_qk_norm,+residual_norm,+verify_qk_rotary"


class _Tokenizer:
    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    root = tmp_path_factory.mktemp("round-program")
    model = tiny_model_with_draft_head(root, hidden_size=256, head_dim=128,
                                       num_attention_heads=8, num_key_value_heads=1)
    model.set_dtype(mx.bfloat16)
    text = model.language_model
    linear = nn.Linear(256, 128, bias=False)
    linear.set_dtype(mx.bfloat16)
    head = _full_vocab_head(nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4),
                            mx.arange(0, 256, 2, dtype=mx.uint32), 256)
    text._mtplx_draft_lm_head = head
    text._mtplx_frspec_draft_head = head
    # The configured compact head drafts directly: the sampled draft chain
    # claims it, as on the 35B's packs.
    text._mtplx_uses_configured_draft_head = True
    head.arm_prescatter_capture(False)
    return MTPLXRuntime(model=model, tokenizer=_Tokenizer(), model_path=Path("models/tiny-a3b-round"),
                        mtp_enabled=True, contract=MTPContract())


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_NATIVE_ENGINE", "MTPLX_COMPILED_VERIFY", round_program.SWITCH)):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv(launch_cuts.ENV, CUTS)
    demotions.reset()
    yield
    demotions.reset()


def _answer(rt, *, sampler=GREEDY, max_tokens=96, seed=11):
    return generation.generate_mtpk(
        rt, prompt(48), max_tokens=max_tokens, sampler=sampler, draft_sampler=sampler,
        speculative_depth=3, seed=seed, mtp_cache_policy="persistent", mtp_history_policy="committed",
        verify_strategy="capture_commit", verify_core="linear-gdn-from-conv-tape", stop_token_ids=set(),
    )


def _lane_report(result) -> dict:
    return ((result.stats.graphbank or {}).get("compiled_verify") or {}).get("round_program") or {}


def test_greedy_rounds_as_one_program_give_the_stock_answer(runtime, monkeypatch):
    off = _answer(runtime)
    assert not _lane_report(off)
    monkeypatch.setenv(round_program.SWITCH, "1")
    on = _answer(runtime)
    report = _lane_report(on)
    print("[round-program]", report)
    assert on.tokens == off.tokens and len(on.tokens) == 96
    assert report["rounds"] > 0, report
    assert report["native"] > 0, report
    # The key and value banks (the target's and the draft history's) are
    # written in place, never copied whole.
    site = round_program.round_site(runtime)
    written = [entry.clobbered for entry in site._entries.values() if entry.program is not None]
    print("[round-program] written in place:", written)
    # Law 5: the first-use checks ran on the banks themselves, not on copies.
    assert report["native_engine"].get("checks_in_place", 0) > 0, report["native_engine"]
    # A second answer of the same shape replays the first one's programs.
    again = _answer(runtime)
    assert again.tokens == off.tokens
    assert _lane_report(again)["native"] >= _lane_report(again)["rounds"] - 1, _lane_report(again)


def test_an_undone_round_leaves_nothing_behind(runtime, monkeypatch):
    off = _answer(runtime, max_tokens=80, seed=5)
    monkeypatch.setenv(round_program.SWITCH, "1")
    calls = {"n": 0}

    def every_other_round(drafts, accepted, stop):
        # Half the program's rounds are put back after they ran (every write
        # made, every output computed) and served by the stock round instead.
        calls["n"] += 1
        return calls["n"] % 2 == 0

    monkeypatch.setattr(round_program.RoundLane, "_must_undo", staticmethod(every_other_round))
    on = _answer(runtime, max_tokens=80, seed=5)
    report = _lane_report(on)
    print("[round-program undo]", report)
    assert on.tokens == off.tokens
    assert report["undone"] > 0 and report["rounds"] > 0, report


def _sampled_reads(monkeypatch):
    """The 35B lane's server defaults: the sampled draft chain, and the
    verify step reading its own rows."""

    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")
    monkeypatch.setenv("MTPLX_LAZY_TARGET_DISTRIBUTIONS", "0")


@pytest.mark.parametrize("seed", [3, 13])
def test_sampled_rounds_as_one_program_give_the_stock_answer_for_each_seed(runtime, monkeypatch, seed):
    _sampled_reads(monkeypatch)
    off = _answer(runtime, sampler=FAMILY, max_tokens=96, seed=seed)
    assert not _lane_report(off)
    monkeypatch.setenv(round_program.SWITCH, "1")
    on = _answer(runtime, sampler=FAMILY, max_tokens=96, seed=seed)
    report = _lane_report(on)
    print("[round-program sampled]", seed, {k: report.get(k) for k in
                                            ("rounds", "native", "mlx", "undone", "unconfirmed", "declined", "round_program")})
    assert on.tokens == off.tokens and len(on.tokens) == 96
    assert report.get("sampled") and report["rounds"] > 0 and report["native"] > 0, report


def test_a_sampled_round_the_host_draws_otherwise_is_served_by_the_stock_round(runtime, monkeypatch):
    _sampled_reads(monkeypatch)
    off = _answer(runtime, sampler=FAMILY, max_tokens=64, seed=21)
    monkeypatch.setenv(round_program.SWITCH, "1")
    real = round_program.confirm
    calls = {"n": 0}

    def every_third_disagrees(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs) and calls["n"] % 3 != 0

    monkeypatch.setattr(round_program, "confirm", every_third_disagrees)
    on = _answer(runtime, sampler=FAMILY, max_tokens=64, seed=21)
    report = _lane_report(on)
    print("[round-program sampled unconfirmed]", {k: report.get(k) for k in ("rounds", "native", "unconfirmed", "declined")})
    assert on.tokens == off.tokens
    assert report["unconfirmed"] > 0 and report["rounds"] > 0, report


def test_the_site_is_one_per_model(runtime):
    assert sites_qwen35.serves(runtime)
    assert round_program.round_site(runtime) is round_program.round_site(runtime)


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_a_long_answer_crosses_the_draft_extent_and_grows_the_banks_exactly(runtime, monkeypatch, sampled):
    """Context growth: an answer whose draft history crosses the 1,024-row
    attention extent (a new extent, inside the next attention class) and whose
    target bank grows records new programs for the new shapes and stays the
    stock answer token for token."""

    if sampled:
        _sampled_reads(monkeypatch)
    sampler = FAMILY if sampled else GREEDY

    def long_answer():
        return generation.generate_mtpk(
            runtime, prompt(1000), max_tokens=80, sampler=sampler, draft_sampler=sampler,
            speculative_depth=3, seed=29, mtp_cache_policy="persistent", mtp_history_policy="committed",
            verify_strategy="capture_commit", verify_core="linear-gdn-from-conv-tape", stop_token_ids=set(),
        )

    off = long_answer()
    monkeypatch.setenv(round_program.SWITCH, "1")
    on = long_answer()
    report = _lane_report(on)
    print("[round-program long]", sampled, {k: report.get(k) for k in ("rounds", "native", "mlx", "programs", "classes", "declined")})
    assert on.tokens == off.tokens and len(on.tokens) == 80
    assert report["rounds"] > 0 and report["native"] > 0, report
    assert report["programs"] >= 2, report  # one extent below 1,024 rows, one above


def test_the_commit_at_a_device_kept_count_is_the_stock_commit_bit_for_bit(runtime, monkeypatch):
    """``prove_commit`` (the lane's admission) holds the round's commit to the
    stock commit (``commit_captured_prefix``'s tape replay and convolution
    tail) at every kept count, on a capture of the model's own recurrent
    layer; a commit that keeps one row too few is caught."""

    object.__setattr__(runtime, round_program._COMMIT_PROOF_ATTRIBUTE, None)
    assert round_program.prove_commit(runtime) is None
    real = round_program.commit_recurrent

    def one_short(capture, last_state, keep):
        return real(capture, last_state, mx.maximum(keep - 1, 1))

    object.__setattr__(runtime, round_program._COMMIT_PROOF_ATTRIBUTE, None)
    monkeypatch.setattr(round_program, "commit_recurrent", one_short)
    try:
        why = round_program.prove_commit(runtime)
        assert why is not None and "differs from the stock commit" in why, why
    finally:
        object.__setattr__(runtime, round_program._COMMIT_PROOF_ATTRIBUTE, None)


def test_a_request_the_compact_table_guard_puts_on_the_full_head_is_served_by_the_stock_round(runtime, monkeypatch):
    """The program drafts from the compact table it was admitted with. While
    Builder 1's guard (``mtplx/compact_vocab_guard.py``) has a request on the
    full head, the stock round drafts from that head, so it serves every such
    round; the answer is the stock answer."""

    import numpy as np

    from mtplx import compact_vocab_guard

    def everything_outside(rt):
        # A table that holds none of the vocabulary: the prompt seeds the
        # request onto the full head and it never comes back.
        return compact_vocab_guard.Guard(np.zeros(1 << 12, dtype=bool), window=8, enter=0.1, exit=0.0,
                                         min_observed=1)

    monkeypatch.setattr(compact_vocab_guard, "open_for", everything_outside)
    off = _answer(runtime, max_tokens=48, seed=7)
    monkeypatch.setenv(round_program.SWITCH, "1")
    on = _answer(runtime, max_tokens=48, seed=7)
    report = _lane_report(on)
    print("[round-program guard]", {k: report.get(k) for k in ("rounds", "native", "declined")})
    assert on.tokens == off.tokens
    assert report and report["rounds"] == 0, report
