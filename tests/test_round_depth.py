"""The per-round draft depth (``mtplx/round_depth.py``), on simulated rounds.

A simulated decode: a round costs ``base + step * depth`` milliseconds, each
draft is kept with a chance that may depend on the head's confidence, and the
round keeps its drafts up to the first rejection. The policy must:

* go to the full depth when deep drafts are cheap and kept;
* stay at depth 1 when they are not worth their cost;
* go deeper on confident rounds than on unsure ones;
* never write fewer tokens per millisecond than fixed depth 1, and stay close
  to the best fixed depth, when the content changes halfway through;
* beat every fixed depth on text where easy and hard rounds alternate;
* settle despite the one-time cost of each width's first rounds;
* re-measure a depth now and then, and keep its interface with the loop.
"""

from __future__ import annotations

import random

import pytest

from mtplx.round_depth import PROBE_EVERY, RoundDepth


def _decode(policy, rounds, *, cost, kept_chance, confidence, seed=0):
    """Run ``rounds`` rounds; returns (tokens, milliseconds, depths drafted)."""

    rng = random.Random(seed)
    tokens = ms = 0.0
    depths = []
    for index in range(rounds):
        drafted = 0
        sure = []
        planned = policy.current_depth  # as the loop reads it before a round
        while True:
            drafted += 1
            sure.append(confidence(index, drafted, rng))
            # As generate_mtpk does: the policy is asked after every step, the
            # last one too, and the loop's own bound ends the round.
            if hasattr(policy, "should_continue_after_draft") and not policy.should_continue_after_draft(
                drafted_depth=drafted, max_depth=planned, draft_metrics={"top1_prob_topk": sure[-1]}
            )["continue"]:
                break
            if drafted >= planned:
                break
        accepted = 0
        while accepted < drafted and rng.random() < kept_chance(index, accepted + 1, sure[accepted]):
            accepted += 1
        round_ms = cost(drafted)
        policy.observe(attempted_depth=drafted, accepted_depths=accepted, cycle_ms=round_ms)
        tokens += accepted + 1
        ms += round_ms
        depths.append(drafted)
    return tokens, ms, depths


class _Fixed:
    """A fixed depth through the same interface."""

    def __init__(self, depth):
        self.max_depth = self.current_depth = depth

    def should_continue_after_draft(self, **_):
        return {"continue": True}

    def observe(self, **_):
        return {}


def _steady(value):
    return lambda *_: value


def test_cheap_kept_drafts_go_to_the_full_depth():
    policy = RoundDepth(max_depth=3)
    _t, _ms, depths = _decode(policy, 400, cost=lambda d: 10 + 1.0 * d, kept_chance=_steady(0.9),
                              confidence=_steady(0.9))
    late = depths[-150:]
    assert sum(late) / len(late) > 2.8


def test_dear_drafts_stay_at_depth_one():
    policy = RoundDepth(max_depth=3)
    _t, _ms, depths = _decode(policy, 400, cost=lambda d: 10 + 8.0 * d, kept_chance=_steady(0.5),
                              confidence=_steady(0.5))
    late = [d for i, d in enumerate(depths) if i >= 250 and i % PROBE_EVERY]
    assert sum(late) / len(late) < 1.2


def test_confident_rounds_draft_deeper_than_unsure_ones():
    policy = RoundDepth(max_depth=3)
    # The head is right as often as it is sure; every other round it is unsure.
    sure_of = lambda index, step, rng: 0.95 if index % 2 == 0 else 0.25
    _t, _ms, depths = _decode(policy, 600, cost=lambda d: 10 + 3.0 * d,
                              kept_chance=lambda index, step, sure: sure, confidence=sure_of)
    confident = [d for i, d in enumerate(depths[200:], start=200) if i % 2 == 0 and i % PROBE_EVERY]
    unsure = [d for i, d in enumerate(depths[200:], start=200) if i % 2 == 1 and i % PROBE_EVERY]
    assert sum(confident) / len(confident) > 2.5
    assert sum(unsure) / len(unsure) < 1.3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_never_slower_than_depth_one_when_the_content_changes(seed):
    """Easy text (drafts kept 90%) for 500 rounds, then hard text (30%)."""

    kept = lambda index, step, sure: 0.9 if index < 500 else 0.3
    sure_of = lambda index, step, rng: 0.9 if index < 500 else 0.3
    cost = lambda d: 12 + 2.5 * d
    rates = {}
    arms = (("rounds", RoundDepth(max_depth=3)), ("d1", _Fixed(1)), ("d3", _Fixed(3)))
    for name, policy in arms:
        tokens, ms, _depths = _decode(policy, 1000, cost=cost, kept_chance=kept, confidence=sure_of, seed=seed)
        rates[name] = tokens / ms
    print(f"\n[round-depth] tokens per ms: {rates}")
    assert rates["rounds"] >= rates["d1"]
    assert rates["rounds"] >= 0.97 * max(rates.values())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_rounds_own_confidence_beats_choosing_the_depth_before_it(seed):
    """Mixed text: every round is easy or hard at random, and the head is as
    sure as it is right. Only a policy that reads the round's own drafts can
    go deep on the easy ones and stop on the hard ones."""

    sure_of = lambda index, step, rng: 0.95 if rng.random() < 0.5 else 0.3
    kept = lambda index, step, sure: sure
    cost = lambda d: 12 + 2.5 * d
    rates = {}
    arms = (("rounds", RoundDepth(max_depth=3)), ("d1", _Fixed(1)), ("d2", _Fixed(2)), ("d3", _Fixed(3)))
    for name, policy in arms:
        tokens, ms, _depths = _decode(policy, 1000, cost=cost, kept_chance=kept, confidence=sure_of, seed=seed)
        rates[name] = tokens / ms
    print(f"\n[round-depth] mixed text, tokens per ms: {rates}")
    assert rates["rounds"] > max(rate for name, rate in rates.items() if name != "rounds")


def test_a_one_time_cost_does_not_keep_a_depth_out():
    """The first round of every width pays its graph trace (hundreds of
    milliseconds): the policy must still settle on the depth that pays."""

    seen: set[int] = set()

    def cost(depth):
        first = depth not in seen
        seen.add(depth)
        return 10 + 1.0 * depth + (400.0 if first else 0.0)

    policy = RoundDepth(max_depth=3)
    _t, _ms, depths = _decode(policy, 400, cost=cost, kept_chance=_steady(0.9), confidence=_steady(0.9))
    late = depths[-150:]
    assert sum(late) / len(late) > 2.8


def test_every_depth_is_measured_first_and_then_again_now_and_then():
    policy = RoundDepth(max_depth=3)
    _t, _ms, depths = _decode(policy, 3 * PROBE_EVERY + 3, cost=lambda d: 10 + 8.0 * d,
                              kept_chance=_steady(0.4), confidence=_steady(0.4))
    assert depths[:3] == [3, 2, 1]
    assert 3 in depths[PROBE_EVERY:]  # the deep round is measured again although it does not pay


def test_the_loop_asks_after_its_last_step_too():
    """``generate_mtpk`` calls the policy after every draft step, the last one
    included, and ends the round itself at its own bound. With every depth
    measured and drafts worth going deeper for, that last call reached the
    estimate of a step past the deepest (V3 night 1 window moew2: an
    IndexError, HTTP 500, on a file rewrite, a 9K-token answer and four Pi
    requests). Driven here as the loop drives it."""

    policy = RoundDepth(max_depth=3)
    rng = random.Random(3)
    stops = []
    for _ in range(200):
        drafted = 0
        for step in range(1, 4):  # the loop's own bound: the request's depth
            drafted = step
            decision = policy.should_continue_after_draft(
                drafted_depth=step, max_depth=3, draft_metrics={"top1_prob_topk": 0.95}
            )
            if not decision["continue"]:
                stops.append(step)
                break
        accepted = sum(1 for _ in range(drafted) if rng.random() < 0.9)
        policy.observe(attempted_depth=drafted, accepted_depths=accepted, cycle_ms=10 + 1.0 * drafted)
    # A stop at the loop's own last step is not the policy's: it says continue there.
    assert 3 not in stops
    # A round that ends without being observed leaves nothing for the next one.
    policy.should_continue_after_draft(drafted_depth=1, max_depth=3, draft_metrics={"top1_prob_topk": 0.9})
    policy.should_continue_after_draft(drafted_depth=2, max_depth=3, draft_metrics={"top1_prob_topk": 0.9})
    for step in (1, 2, 3):
        policy.should_continue_after_draft(drafted_depth=step, max_depth=3, draft_metrics={"top1_prob_topk": 0.9})
    assert len(policy._confidence) == 3
    # A loop bound below the policy's (an answer's last tokens) is honoured the same way,
    # and the policy's own deepest step stops a loop that would go further.
    assert policy.should_continue_after_draft(drafted_depth=2, max_depth=2, draft_metrics={})["continue"]
    assert not policy.should_continue_after_draft(drafted_depth=3, max_depth=5, draft_metrics={})["continue"]


def test_the_loop_interface():
    policy = RoundDepth(max_depth=3)
    assert policy.current_depth == 3 and policy.wants_draft_metrics and policy.accepts_cycle_ms
    decision = policy.should_continue_after_draft(drafted_depth=1, max_depth=3, draft_metrics={})
    assert isinstance(decision["continue"], bool)
    record = policy.observe(attempted_depth=3, accepted_depths=1, cycle_ms=20.0)
    assert record["attempted_depth"] == 3 and record["accepted_depths"] == 1
    with pytest.raises(ValueError):
        RoundDepth(max_depth=2, min_depth=3)


@pytest.mark.parametrize("name", ["rounds", "cost"])
def test_both_policy_names_run_the_per_round_policy(name):
    """`--adaptive-policy cost` runs this policy too (the server's factory)."""

    import argparse

    from mtplx.server.openai import _make_adaptive_policy

    args = argparse.Namespace(adaptive_policy=name, adaptive_min_depth=1, depth=3)
    policy = _make_adaptive_policy(args, max_depth=3)
    assert isinstance(policy, RoundDepth) and policy.max_depth == 3
