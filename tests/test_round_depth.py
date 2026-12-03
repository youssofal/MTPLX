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

from mtplx.round_depth import FIRST_MEASURES, PROBE_EVERY, RoundDepth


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
    first = FIRST_MEASURES
    assert depths[: 3 * first] == [3] * first + [2] * first + [1] * first
    assert 3 in depths[3 * first + 1 :]  # the deep round is measured again although it does not pay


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



# --- a cold start on tonight's repaired 35B head (V3 night 2) ------------------------------------------------------
#
# The lead's simulation (``T/research/round_depth_sim.py``) of window ``leadw4``: each verify width's first rounds
# cost more (MLX serves them while the native engine records and checks the width's program: ``slow_calls`` rounds
# at ``slow`` times the real cost, then one recording round), with tonight's prices (``T/tables/leadw3.md``) and the
# repaired head's keep rates by step (``T/tables/packh1.md``). Before the fix the policy priced depths 2 and 3 from
# those first rounds for the whole answer and ended 97% of rounds after one draft (live: 526 / 14 / 6 drafted,
# 178.5 tok/s, against 223.3 at a pinned depth 3).

REPAIRED = (0.946, 0.903, 0.866)
PRICES = (10.4, 13.4, 16.1)


def _cold(policy_or_depth, *, rounds=526, keep=REPAIRED, real=PRICES, slow_calls=3, slow=1.6, record_ms=70.0,
          warm=False, seed=1):
    """(tok/s, rounds by depth) of a policy, or of a pinned depth when given an int."""

    import collections

    rng = random.Random(seed)
    calls = collections.Counter()
    drafted_by = collections.Counter()
    if warm:
        for depth in range(1, len(real) + 1):
            calls[depth] = 10
    pinned = policy_or_depth if isinstance(policy_or_depth, int) else None
    policy = None if pinned else policy_or_depth
    tokens = ms = 0.0
    for _ in range(rounds):
        depth = 0
        while True:
            depth += 1
            sure = min(0.99, max(0.3, rng.gauss(keep[depth - 1], 0.08)))
            if pinned:
                if depth >= pinned:
                    break
                continue
            out = policy.should_continue_after_draft(
                drafted_depth=depth, max_depth=policy.max_depth, draft_metrics={"top1_prob_topk": sure}
            )
            if depth >= policy.max_depth or not out["continue"]:
                break
        accepted = 0
        for step in range(depth):
            if rng.random() < keep[step]:
                accepted += 1
            else:
                break
        calls[depth] += 1
        cost = real[depth - 1] * (slow if calls[depth] <= slow_calls else 1.0)
        cost += record_ms if calls[depth] == slow_calls + 1 else 0.0
        cost *= rng.uniform(0.95, 1.05)
        if policy is not None:
            policy.observe(attempted_depth=depth, accepted_depths=accepted, cycle_ms=cost)
        drafted_by[depth] += 1
        tokens += accepted + 1
        ms += cost
    return 1000.0 * tokens / ms, dict(drafted_by)


def _best_pinned(**kw) -> float:
    return max(_cold(depth, warm=True, **kw)[0] for depth in range(1, len(kw.get("real", PRICES)) + 1))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_cold_start_on_the_repaired_head_reaches_the_best_pinned_depth(seed):
    tok_s, drafted = _cold(RoundDepth(max_depth=3), seed=seed)
    assert tok_s >= 0.95 * _best_pinned(seed=seed)
    assert drafted.get(3, 0) > 0.8 * sum(drafted.values())


def test_a_cold_start_settles_within_a_hundred_rounds():
    """The rounds after the first hundred run within 5% of the best pinned depth's rate."""

    early, _ = _cold(RoundDepth(max_depth=3), rounds=100)
    whole_policy = RoundDepth(max_depth=3)
    _cold(whole_policy, rounds=100)
    late, _ = _cold(whole_policy, rounds=426, seed=2, slow_calls=0, record_ms=0.0)
    assert late >= 0.95 * _best_pinned(seed=2)
    assert early > 0.0


def test_six_slow_rounds_a_width_still_settle():
    """Six slow rounds a width, as many as the first measures: within 8% (the rounds the policy cannot tell
    are one-time costs are the limit of a policy that only sees wall times)."""

    tok_s, drafted = _cold(RoundDepth(max_depth=3), slow_calls=6)
    assert tok_s >= 0.92 * _best_pinned()


def test_a_warm_start_stays_at_the_best_pinned_depth():
    tok_s, _ = _cold(RoundDepth(max_depth=3), warm=True)
    assert tok_s >= 0.95 * _best_pinned()


@pytest.mark.parametrize("warm", [True, False])
def test_the_old_head_stays_shallow(warm):
    """The head as shipped before the norm repair (keep 0.78 / 0.63 / 0.60): depth 3 loses, so the policy
    must not go there, and it must not lose to the best pinned depth."""

    old = dict(keep=(0.78, 0.63, 0.60), real=(10.4, 13.4, 16.8))
    tok_s, drafted = _cold(RoundDepth(max_depth=3), warm=warm, **old)
    assert drafted.get(3, 0) < 0.15 * sum(drafted.values())
    # Cold, the first rounds measure the dear depths six times each: within 10% over a 526-round answer.
    assert tok_s >= (0.95 if warm else 0.90) * _best_pinned(**old)


def test_a_head_weak_at_depth_is_not_pushed_deep():
    weak = dict(keep=(0.9, 0.5, 0.3))
    tok_s, drafted = _cold(RoundDepth(max_depth=3), warm=True, **weak)
    assert drafted.get(3, 0) < 0.15 * sum(drafted.values())
    assert tok_s >= 0.95 * _best_pinned(**weak)


def test_a_depth_bound_of_five_settles_cold():
    """Five depths to measure cold: within 15% of the best pinned depth over a 526-round answer, the limit of
    this policy (the choice's ceiling stays 3 on the 35B lane until a deeper one is measured)."""

    five = dict(keep=(0.89, 0.886, 0.863, 0.837, 0.831), real=(10.4, 13.4, 16.1, 19.2, 22.3))
    tok_s, _ = _cold(RoundDepth(max_depth=5), **five)
    assert tok_s >= 0.85 * _best_pinned(**five)


def test_a_short_answer_gains_too():
    """A 120-round answer (about 400 tokens): cold, it must still beat the pinned depth 1 it fell to before."""

    tok_s, _ = _cold(RoundDepth(max_depth=3), rounds=120)
    assert tok_s >= _cold(1, rounds=120)[0]


def test_an_estimate_falls_fast_and_rises_slowly():
    policy = RoundDepth(max_depth=3)
    policy.observe(attempted_depth=3, accepted_depths=3, cycle_ms=30.0)
    policy.observe(attempted_depth=3, accepted_depths=3, cycle_ms=20.0)
    assert policy.round_ms(3) == pytest.approx(25.0)  # half the gap at once
    policy.observe(attempted_depth=3, accepted_depths=3, cycle_ms=30.0)
    assert policy.round_ms(3) == pytest.approx(25.25)  # COST_ALPHA of the gap


def test_a_falling_estimate_is_measured_again_at_once():
    policy = RoundDepth(max_depth=3)
    policy._probes = []
    policy.observe(attempted_depth=2, accepted_depths=2, cycle_ms=30.0)
    policy.observe(attempted_depth=2, accepted_depths=2, cycle_ms=20.0)
    assert policy._probes[:1] == [2]
