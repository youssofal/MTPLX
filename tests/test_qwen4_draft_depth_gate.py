"""A round's own choice of draft depth (``MTPLX_QWEN4_DRAFT_DEPTH_GATE``).

Two halves. The law: every draft path, every rejection depth and every
correction token is enumerated on a tiny vocabulary under the gate's rule,
and the emitted joint law of the first committed tokens is compared with the
target's joint law (the oracle of ``test_block_verify_exact_law``). The rule
that looks the same and is not exact, dropping a draft for its own
probability, is enumerated beside it and must differ. The wiring: the real
generation loop on the stand-in runtime of ``test_qwen4_draft_device_chain``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mtplx import qwen4_draft_device_chain as chain
from mtplx.sampling import SparseDistribution, acceptance_probability, residual_distribution
from tests.test_block_verify_exact_law import (
    _dense,
    _fill_tail,
    _sparse,
    _tables,
    _target_joint,
    _tv,
)
from tests.test_qwen4_draft_device_chain import VOCAB, _fingerprint, _generate, _install

# ------------------------------------------------------------------ the law


def _attempted(path, Q, threshold: float, depth: int, rule: str) -> int:
    """How many drafts of ``path`` a round attempts under ``rule``."""

    if rule == "gate":
        # The loop's rule (generation.py, the sampled chain): two drafts are
        # issued; after draft k is read (0-based), with exactly one draft
        # running ahead of it, the next is issued when the product of the
        # largest probabilities of the distributions read so far is at least
        # the threshold. A gate that closed stays closed.
        issue_to = min(depth, 2)
        gate_open = issue_to < depth
        confidence = 1.0
        for k in range(depth):
            if k >= issue_to:
                break
            confidence *= float(np.max(Q[k][path[:k]]))
            if gate_open and issue_to == k + 2:
                if confidence >= threshold:
                    issue_to += 1
                    gate_open = issue_to < depth
                else:
                    gate_open = False
        return issue_to
    if rule == "own":
        # NOT what ships: a draft is dropped, with everything after it, when
        # its OWN probability is below the threshold.
        for j in range(depth):
            if float(Q[j][path[:j]][path[j]]) < threshold:
                return j
        return depth
    raise AssertionError(rule)


def _emitted_joint(P, Q, vocab: int, depth: int, threshold: float, rule: str) -> np.ndarray:
    """The joint law of the first ``depth`` committed tokens: the round's
    drafts by the shipped accept test and residual, everything after its last
    attempted draft (the bonus, the next rounds) from the target."""

    J = np.zeros((vocab,) * depth)
    for path in itertools.product(range(vocab), repeat=depth):
        weight = 1.0
        for d in range(depth):
            weight *= float(Q[d][path[:d]][path[d]])
        if weight == 0:
            continue
        attempted = _attempted(path, Q, threshold, depth, rule)
        reach = weight
        committed: list[int] = []
        for d in range(attempted):
            p = _sparse(P[d][path[:d]])
            q = _sparse(Q[d][path[:d]])
            accept = acceptance_probability(p, q, path[d])
            if accept < 1.0:
                residual = _dense(residual_distribution(p, q), vocab)
                for token in range(vocab):
                    if residual[token] > 0:
                        _fill_tail(
                            J, reach * (1 - accept) * residual[token], committed + [token],
                            P, vocab, depth,
                        )
            reach *= accept
            committed = committed + [path[d]]
            if reach == 0:
                break
        else:
            _fill_tail(J, reach, committed, P, vocab, depth)
    return J


def _split_threshold(Q, vocab: int, depth: int) -> float:
    """A threshold at which the gate issues its last draft on some paths of
    these tables and not on others (depth 4 and up), or on none (depth 3,
    where the choice reads the first distribution alone)."""

    first = float(np.max(Q[0][()]))
    if depth < 4:
        return min(1.0, first * 1.0001)
    seconds = sorted(float(np.max(Q[1][(token,)])) for token in range(vocab))
    return first * 0.5 * (seconds[vocab // 2 - 1] + seconds[vocab // 2])


@pytest.mark.parametrize("depth", [2, 3, 4])
@pytest.mark.parametrize("mode", ["dense", "correlated", "sharpdraft", "independent"])
@pytest.mark.parametrize("threshold", ["never_stops", "always_stops", "splits", 0.5, 0.8])
def test_the_gate_emits_the_target_joint_law(depth, mode, threshold):
    rng = np.random.default_rng(1000 * depth + len(mode))
    vocab = 4 if depth == 4 else 5
    paths = list(itertools.product(range(vocab), repeat=depth))
    for _trial in range(3):
        P, Q = _tables(rng, vocab, depth, mode)
        tau = {"never_stops": 0.0, "always_stops": 1.0, "splits": _split_threshold(Q, vocab, depth)}.get(
            threshold, threshold
        )
        target = _target_joint(P, vocab, depth)
        emitted = _emitted_joint(P, Q, vocab, depth, tau, "gate")
        assert abs(emitted.sum() - 1.0) < 1e-12
        assert _tv(emitted, target) < 1e-12
        stopped = sum(_attempted(path, Q, tau, depth, "gate") < depth for path in paths)
        if threshold == "never_stops" or depth == 2:
            assert stopped == 0
        elif threshold == "splits" and depth >= 4:
            # Some first tokens lead to a sure second distribution and some do
            # not: the case that would show a choice that leaked a draft's own token.
            assert 0 < stopped < len(paths), (stopped, len(paths))
        elif threshold == "splits":
            assert stopped == len(paths)


def test_dropping_a_draft_for_its_own_probability_is_not_exact():
    """The rule the gate must never become. Target and draft agree,
    (0.6, 0.4), and the likelier draft alone is kept: the unlikely one is
    dropped and its position sampled from the target, so the likely token
    comes out with 0.6 + 0.4 x 0.6."""

    row = np.array([0.6, 0.4])
    P, Q = [{(): row}], [{(): row.copy()}]
    emitted = _emitted_joint(P, Q, 2, 1, 0.5, "own")
    assert np.allclose(emitted, [0.84, 0.16])
    assert _tv(emitted, _target_joint(P, 2, 1)) > 0.2
    # And on random tables at depth 3, where the gate's own rule is exact.
    rng = np.random.default_rng(11)
    worst = 0.0
    for _trial in range(6):
        P, Q = _tables(rng, 5, 3, "correlated")
        target = _target_joint(P, 5, 3)
        assert _tv(_emitted_joint(P, Q, 5, 3, 0.5, "gate"), target) < 1e-12
        worst = max(worst, _tv(_emitted_joint(P, Q, 5, 3, 0.5, "own"), target))
    assert worst > 1e-3


# ------------------------------------------------------------- the switch


def test_the_gate_is_off_unless_given_a_threshold():
    name = "MTPLX_QWEN4_DRAFT_DEPTH_GATE"
    for value in (None, "", "0", "off", "false", "no", "nonsense", "-0.2", "1.5"):
        env = {} if value is None else {name: value}
        assert chain.depth_gate(env) is None, value
    assert chain.depth_gate({name: "observe"}) == 0.0
    assert chain.depth_gate({name: "0.35"}) == 0.35
    assert chain.depth_gate({name: " 1 "}) == 1.0


def test_top_probability_is_the_rows_largest_share():
    row = SparseDistribution(np.array([7, 3, 9]), np.array([0.3, 0.5, 0.1]), 16)
    assert chain.top_probability(row) == pytest.approx(0.5 / 0.9)
    assert chain.top_probability(SparseDistribution(np.array([4]), np.array([0.2]), 16)) == 1.0


# ------------------------------------------------------------- the wiring


def _chain_rounds(out):
    return [
        event
        for event in (out.stats.events or [])
        if any(str(d.get("draft_core", "")).startswith("sampled-chain") for d in event.get("drafts", []))
    ]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_observe_issues_every_draft_and_changes_no_token(monkeypatch, seed):
    """A threshold of 0 runs the gate's own loop (two drafts, then one at a
    time) and issues everything: the tokens, drafts and acceptances of the
    ungated chain for the seed, and a table of what the rounds looked like."""

    monkeypatch.delenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", raising=False)
    _install(monkeypatch)
    ungated = _generate(seed)
    assert ungated.stats.sampled_draft_chain_gate == {}
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", "observe")
    observed = _generate(seed)
    assert _fingerprint(observed) == _fingerprint(ungated)
    table = observed.stats.sampled_draft_chain_gate
    assert table["threshold"] == 0.0 and table["stopped_early"] == 0
    assert table["rounds"] == observed.stats.sampled_draft_chain_rounds > 0
    bands = table["by_first_distribution_top_probability"].values()
    assert sum(band["rounds"] for band in bands) == table["rounds"]
    assert sum(band["issued"] for band in bands) == sum(observed.stats.drafted_by_depth)
    # Rounds with at least k drafts accepted, summed over the bands, are the
    # request's accepted drafts at depth k.
    for index, accepted in enumerate(observed.stats.accepted_by_depth):
        assert sum(band["accepted_at_least"][index] for band in bands) == accepted


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("threshold", [0.3, 0.6])
def test_a_threshold_issues_the_third_draft_only_after_a_sure_first(monkeypatch, seed, threshold):
    _install(monkeypatch)
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", str(threshold))
    out = _generate(seed, max_tokens=96)
    assert out.stats.sampled_draft_chain_status == "installed"
    rounds = _chain_rounds(out)
    assert len(rounds) > 8
    stopped = 0
    # (Every round commits a token at least, so only an answer's last two
    # rounds can have fewer tokens left than three drafts.)
    for event in rounds[:-2]:
        drafts = event["drafts"]
        first = drafts[0]["top_probability"]
        assert 0.0 < first <= 1.0
        if first >= threshold:
            assert len(drafts) == 3 and event["gated_stop_depth"] is None
        else:
            assert len(drafts) == 2 and event["gated_stop_depth"] == 2
            stopped += 1
        # The round verified the primary and the drafts it kept.
        assert event["verify_width"] == len(drafts) + 1
    assert stopped > 0
    assert all(len(event["drafts"]) <= 3 for event in rounds[-2:])
    table = out.stats.sampled_draft_chain_gate
    assert table["threshold"] == threshold
    assert stopped <= table["stopped_early"] <= stopped + 2
    assert table["rounds"] == len(rounds)
    assert len(out.tokens) == 96


def test_without_the_pipeline_the_gate_stands_aside(monkeypatch):
    """The single evaluation reads nothing before it has issued everything:
    there the gate changes nothing."""

    _install(monkeypatch)
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE", "0")
    ungated = _generate(2)
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", "0.9")
    gated = _generate(2)
    assert _fingerprint(gated) == _fingerprint(ungated)
    assert gated.stats.sampled_draft_chain_gate["stopped_early"] == 0


def test_a_cut_chain_still_honours_the_gate(monkeypatch):
    """Every round's device prediction is wrong, so every round finishes
    serially: the drafts it runs are still the gate's count."""

    import mlx.core as mx

    def always_wrong(plan, cand_local, cand_vals, cand_probs, uniform):
        return mx.array(VOCAB - 1, dtype=mx.int32) + 0 * mx.sum(cand_local)

    _install(monkeypatch, predict=always_wrong)
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_DEPTH_GATE", "0.5")
    out = _generate(1, max_tokens=64)
    assert out.stats.sampled_draft_chain_cuts > 0
    for event in _chain_rounds(out)[:-2]:
        first = event["drafts"][0]["top_probability"]
        assert len(event["drafts"]) == (3 if first >= 0.5 else 2)
    assert len(out.tokens) == 64
