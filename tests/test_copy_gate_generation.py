"""The copy-round cost gate inside real generations.

Two models, both through `generate_mtpk` with the real verify and the real acceptance rule:
the copy lane's own scripted model (capture lane), where the law of every token is known, and
the tiny Flash-Next pack with random weights (batched lane), made to repeat itself by handing
it its own greedy continuation as part of the prompt.

What is proven here: with the gate on every emitted token still comes out of the exact verify
(greedy streams are identical with the gate on, off, and with the copy lane off; the sampled
law of the scripted model is unchanged), a copy-heavy prompt still completes, the gate's log
says what it vetoed and why, and a short answer runs exactly as it does without the gate.
"""

from __future__ import annotations

import json
import os

import mlx.core as mx
import pytest

import mtplx.generation as generation
import mtplx.graphbank as graphbank
import test_context_copy_stats as lane_tests
from mtplx import demotions, runtime_options
from mtplx.sampling import SamplerConfig
from test_qwen4_fixed_m4_verify_exactness import _runtime as _tiny_flash_next

GREEDY = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
SAMPLED = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
# Pinned costs, "ordinary_ms,copy_fixed_ms,copy_row_ms": a compiled-like window that pays, and
# an eager one dear enough that a block must land well to be taken.
PINS = {"own": None, "pays": "32.4,20.4,3", "dear": "32.4,0,8", "never": "32.4,0,40"}

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_QSA_", "MTPLX_CONTEXT_COPY", "MTPLX_RAMP_")) or name in {
            "MTPLX_COMPILED_VERIFY", "MTPLX_FAMILY_CAPTURE_COMMIT", "MTPLX_FIXED_M4_COPY_WINDOWS",
            "MTPLX_SKIP_VERIFY_SNAPSHOT", "MTPLX_DROP_EVENTS",
        }:
            monkeypatch.delenv(name, raising=False)
    demotions.reset()
    yield monkeypatch
    demotions.reset()


def gate_on(monkeypatch, tmp_path, arm: str):
    """Turn the gate on in one arm; returns the path of its decision log."""
    log = tmp_path / f"gate-{arm}.jsonl"
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_GATE", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_GATE_LOG", str(log))
    if PINS[arm] is None:
        monkeypatch.delenv("MTPLX_CONTEXT_COPY_GATE_COSTS", raising=False)
    else:
        monkeypatch.setenv("MTPLX_CONTEXT_COPY_GATE_COSTS", PINS[arm])
    return log


def gate_off(monkeypatch) -> None:
    for name in ("MTPLX_CONTEXT_COPY_GATE", "MTPLX_CONTEXT_COPY_GATE_LOG", "MTPLX_CONTEXT_COPY_GATE_COSTS"):
        monkeypatch.delenv(name, raising=False)


def reasons(log) -> dict:
    """Decisions by reason, summed over every request in a gate log."""
    out: dict[str, int] = {}
    if log.exists():
        for line in map(json.loads, log.read_text().splitlines()):
            if line["ev"] == "plan":
                out[line["why"]] = out.get(line["why"], 0) + 1
                if 0 < line["length"] < line["offered"]:
                    out["shortened"] = out.get("shortened", 0) + 1
    return out


def copy_stats(result) -> tuple:
    stats = result.stats
    return (
        stats.verify_calls, stats.context_copy_probes, stats.context_copy_rounds,
        stats.context_copy_drafted_tokens, stats.context_copy_accepted_tokens, stats.context_copy_suspensions,
    )


# ---- the copy lane's scripted model (capture lane)

LANE_INVARIANTS = (
    "test_kill_switch_disables_and_output_is_byte_identical",
    "test_temperature_peaked_model_copy_rounds_fire_and_match_greedy",
    "test_greedy_copy_round_stops_at_accepted_stop_token",
    "test_sampled_copy_round_stops_at_accepted_stop_token",
    "test_match_ending_at_prompt_edge_never_fires_a_self_copy_round",
)


@pytest.mark.parametrize("arm", ["own", "pays", "dear"])
@pytest.mark.parametrize("name", LANE_INVARIANTS)
def test_the_lanes_own_exactness_tests_hold_with_the_gate_on(clean, tmp_path, arm, name):
    log = gate_on(clean, tmp_path, arm)
    getattr(lane_tests, name)(clean)       # the lane's test, unchanged, with the gate deciding
    print(f"\n[gate] {name} arm={arm} decisions={reasons(log)}")


@pytest.mark.parametrize("arm", ["ungated", "own", "pays", "dear"])
def test_sampled_law_is_unchanged_by_the_gate(clean, tmp_path, arm):
    # The lane's 60/40 model: the prompt is a run of 2s, the model emits 2 with probability 0.6
    # whatever came before, and a copy round proposes more 2s whenever the tail is six 2s. The
    # gate takes some of those blocks and vetoes others; the law of every token must stay
    # 60/40, overall and at the positions right after six 2s where a copy round can act. The
    # lane's own version of this test uses 240 runs and a fixed tolerance, which a different
    # set of rounds fails one time in five by chance; this one uses 1,000 runs and four
    # standard errors. The "ungated" arm is the same 1,000 seeds without the gate, for reference.
    log = gate_on(clean, tmp_path, arm) if arm != "ungated" else tmp_path / "none.jsonl"
    runs = [
        [int(t) for t in lane_tests._mtpk_sampled(lane_tests._SoftModel(), [2] * 8, max_tokens=48, temperature=1.0, seed=seed).tokens]
        for seed in range(1000)
    ]
    tokens = [token for run in runs for token in run]
    hits = total = 0
    for run in runs:
        streak = 0
        for token in run:
            if streak >= 6:
                total += 1
                hits += token == 2
            streak = streak + 1 if token == 2 else 0
    marginal, conditional = tokens.count(2) / len(tokens), hits / total
    seen = reasons(log)
    print(f"\n[gate] sampled law arm={arm}: P(2) = {marginal:.4f} over {len(tokens)} tokens, "
          f"P(2 | six 2s before) = {conditional:.4f} over {total} positions, decisions={seen}")
    assert abs(marginal - 0.6) < 4 * (0.24 / len(tokens)) ** 0.5
    assert abs(conditional - 0.6) < 4 * (0.24 / total) ** 0.5
    assert (arm == "ungated") or sum(seen.get(why, 0) for why in ("passed_cold", "taken_rate", "taken_streak", "trial")) > 0
    if arm == "dear":
        assert seen.get("vetoed_rate", 0) > 0


def _trap_prompt() -> list[int]:
    cycle = [10, 11, 12, 13, 14, 15]
    prompt: list[int] = []
    for i in range(6):
        prompt += cycle[i:] + cycle[:i] + [99 - i]
    return prompt


@pytest.mark.parametrize("arm", ["own", "pays", "dear", "never"])
def test_blocks_that_never_land_are_vetoed_and_the_stream_is_unchanged(clean, tmp_path, arm):
    plain = lane_tests._mtpk(lane_tests._ScriptedModel(128, lane_tests._trap_next), _trap_prompt(), max_tokens=200)
    assert plain.stats.context_copy_rounds >= 4 and plain.stats.context_copy_accepted_tokens == 0
    log = gate_on(clean, tmp_path, arm)
    gated = lane_tests._mtpk(lane_tests._ScriptedModel(128, lane_tests._trap_next), _trap_prompt(), max_tokens=200)
    seen = reasons(log)
    print(f"\n[gate] trap arm={arm} copy rounds {plain.stats.context_copy_rounds} -> {gated.stats.context_copy_rounds} decisions={seen}")
    assert list(gated.tokens) == list(plain.tokens) and len(gated.tokens) == 200
    assert gated.stats.context_copy_rounds <= plain.stats.context_copy_rounds
    if arm == "never":
        assert gated.stats.context_copy_rounds < plain.stats.context_copy_rounds
        assert seen.get("vetoed_rate", 0) > 0


@pytest.mark.parametrize("arm", ["own", "pays"])
def test_a_copy_heavy_prompt_still_copies_and_completes(clean, tmp_path, arm):
    prompt = [0, 1, 2, 3, 4, 5, 6, 7, 0]
    plain = lane_tests._mtpk(lane_tests._ScriptedModel(8, lambda t: t + 1), prompt, max_tokens=400)
    log = gate_on(clean, tmp_path, arm)
    gated = lane_tests._mtpk(lane_tests._ScriptedModel(8, lambda t: t + 1), prompt, max_tokens=400)
    seen = reasons(log)
    print(f"\n[gate] copy-heavy arm={arm} copy rounds {plain.stats.context_copy_rounds} -> {gated.stats.context_copy_rounds}, "
          f"landed {plain.stats.context_copy_accepted_tokens} -> {gated.stats.context_copy_accepted_tokens} decisions={seen}")
    assert list(gated.tokens) == list(plain.tokens) and len(gated.tokens) == 400
    assert gated.stats.context_copy_rounds >= 2
    assert gated.stats.context_copy_accepted_tokens == gated.stats.context_copy_drafted_tokens > 0


# ---- the tiny Flash-Next pack (batched lane)

BASE = [(7 * i + 3) % 128 for i in range(48)]


@pytest.fixture
def flash_next(clean):
    import mlx_lm.models.cache as cache_module

    import mtplx.models.qwen4_exp as qwen4_exp

    clean.setattr(runtime_options, "_QWEN4_OPDIET", False)
    clean.setattr(runtime_options, "_QWEN4_VERIFY_GLUE", False)
    clean.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    clean.setitem(graphbank._FIXED_M4_LANE, "proven", False)
    clean.setitem(graphbank._FIXED_M4_LANE, "retired", None)
    clean.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    clean.setenv("MTPLX_COMPILED_VERIFY", "0")
    return _tiny_flash_next()


def _tiny(rt, clean, prompt, *, copy: bool, sampler, max_tokens: int, seed: int = 1234, grams: int = 6):
    clean.setenv("MTPLX_CONTEXT_COPY", "1" if copy else "0")
    # Two-token probes make a random-weight pack hit the prompt often; six is the product's value.
    clean.setenv("MTPLX_CONTEXT_COPY_NGMIN", str(grams))
    clean.setenv("MTPLX_CONTEXT_COPY_NGMAX", str(max(grams, 10 if grams == 6 else grams)))
    return generation.generate_mtpk(
        rt, list(prompt), max_tokens=max_tokens, sampler=sampler, draft_sampler=sampler,
        speculative_depth=3, seed=seed, mtp_cache_policy="persistent", mtp_history_policy="committed",
        verify_strategy="batched", stop_token_ids=set(),
    )


def _self_quoting_prompt(rt, clean) -> list[int]:
    """The base prompt plus the pack's own greedy continuation: what it writes next is then
    likely to repeat text that is already in the prompt, which is what a copy round needs."""
    own = _tiny(rt, clean, BASE, copy=False, sampler=GREEDY, max_tokens=160)
    return BASE + [int(token) for token in own.tokens[:120]]


@gpu
@pytest.mark.parametrize("grams", [6, 2])
def test_tiny_flash_next_greedy_stream_is_the_same_with_the_gate_in_every_arm(flash_next, clean, tmp_path, grams):
    prompt = _self_quoting_prompt(flash_next, clean)
    off = _tiny(flash_next, clean, prompt, copy=False, sampler=GREEDY, max_tokens=120)
    plain = _tiny(flash_next, clean, prompt, copy=True, sampler=GREEDY, max_tokens=120, grams=grams)
    print(f"\n[gate] tiny Flash-Next greedy, {grams}-token probes, no gate: (verify calls, probes, copy rounds, drafted, landed, suspensions) = {copy_stats(plain)}")
    assert list(plain.tokens) == list(off.tokens) and len(off.tokens) == 120
    assert plain.stats.context_copy_active is True and plain.stats.context_copy_probes > 0
    for arm in PINS:
        log = gate_on(clean, tmp_path, f"{arm}")
        log.unlink(missing_ok=True)
        gated = _tiny(flash_next, clean, prompt, copy=True, sampler=GREEDY, max_tokens=120, grams=grams)
        gate_off(clean)
        print(f"[gate] tiny Flash-Next greedy arm={arm}: {copy_stats(gated)} decisions={reasons(log)}")
        assert list(gated.tokens) == list(off.tokens), arm
        assert gated.stats.context_copy_rounds <= plain.stats.context_copy_rounds, arm
        assert sum(reasons(log).values()) > 0 or plain.stats.context_copy_rounds == 0, arm


@gpu
def test_tiny_flash_next_short_answer_is_untouched_by_the_gate(flash_next, clean, tmp_path):
    prompt = _self_quoting_prompt(flash_next, clean)
    for sampler, seed in ((SAMPLED, 7), (SAMPLED, 8), (GREEDY, 1)):
        plain = _tiny(flash_next, clean, prompt, copy=True, sampler=sampler, max_tokens=20, seed=seed, grams=2)
        log = gate_on(clean, tmp_path, "own")
        gated = _tiny(flash_next, clean, prompt, copy=True, sampler=sampler, max_tokens=20, seed=seed, grams=2)
        gate_off(clean)
        seen = reasons(log)
        log.unlink(missing_ok=True)
        print(f"\n[gate] tiny Flash-Next short answer T={sampler.temperature} seed={seed}: {copy_stats(plain)} decisions={seen}")
        assert list(gated.tokens) == list(plain.tokens)
        assert copy_stats(gated) == copy_stats(plain)         # the same rounds: nothing to slow
        assert set(seen) <= {"passed_cold"}


@gpu
def test_tiny_flash_next_sampled_run_completes_with_the_gate(flash_next, clean, tmp_path):
    prompt = _self_quoting_prompt(flash_next, clean)
    for arm in ("own", "dear", "never"):
        log = gate_on(clean, tmp_path, arm)
        gated = _tiny(flash_next, clean, prompt, copy=True, sampler=SAMPLED, max_tokens=160, seed=11, grams=2)
        gate_off(clean)
        print(f"\n[gate] tiny Flash-Next sampled, 2-token probes, arm={arm}: {copy_stats(gated)} decisions={reasons(log)}")
        assert len(gated.tokens) == 160
        assert gated.stats.context_copy_accepted_tokens <= gated.stats.context_copy_drafted_tokens
