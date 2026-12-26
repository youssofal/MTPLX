# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The rule that sizes a round's check by how sure the drafter is: it keeps the model's odds, and it learns.

The odds are added up over every possible draft, so there is no random number and no tolerance to hide in.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mtplx.block_draft.check_rows import CheckRows, Learned

WORDS, PLACES = 3, 3  # a vocabulary of three, three drafted words


def _odds(rng, sharp: float) -> dict[tuple[int, ...], np.ndarray]:
    """Chances of the next word after every beginning."""

    out = {}
    for n in range(PLACES + 1):
        for start in itertools.product(range(WORDS), repeat=n):
            z = np.exp(sharp * rng.normal(size=WORDS))
            out[start] = z / z.sum()
    return out


def _law(model, drafter, rule) -> np.ndarray:
    """The exact law of the first ``PLACES + 1`` written words when ``rule`` says how many rows count."""

    out = np.zeros((WORDS,) * (PLACES + 1))

    def by_the_model(start, weight):
        if len(start) == PLACES + 1:
            out[start] += weight
            return
        for word in range(WORDS):
            by_the_model((*start, word), weight * model[start][word])

    for draft in itertools.product(range(WORDS), repeat=PLACES):
        rows = [drafter[draft[:k]] for k in range(PLACES)]
        weight = float(np.prod([rows[k][draft[k]] for k in range(PLACES)]))
        live = rule([float(r.max()) for r in rows], [float(r[w]) for r, w in zip(rows, draft)])
        for k in range(live - 1):
            p, q, word = model[draft[:k]], rows[k], draft[k]
            stays = min(1.0, p[word] / q[word])
            rest = np.maximum(p - q, 0.0)
            if stays < 1.0:
                for other in range(WORDS):
                    by_the_model((*draft[:k], other), weight * (1.0 - stays) * rest[other] / rest.sum())
            weight *= stays
        by_the_model(draft[: live - 1], weight)
    return out


def _true(model) -> np.ndarray:
    out = np.zeros((WORDS,) * (PLACES + 1))
    for text in itertools.product(range(WORDS), repeat=PLACES + 1):
        out[text] = np.prod([model[text[:k]][text[k]] for k in range(PLACES + 1)])
    return out


SETS = {"two sizes": {2: 0.9, 4: 1.0}, "every size": {2: 0.9, 3: 0.95, 4: 1.0}, "a dear last one": {2: 0.7, 3: 0.75, 4: 1.0}}
LARGE = {2: 0.86, 4: 1.0, 8: 1.29}


def _taught(rng, prices) -> Learned:
    """A pack that has seen rounds: every bin says something else, and the sizes have prices of their own."""

    learned = Learned()
    chooser = CheckRows(prices, learned)
    words = max(prices) - 1
    for _ in range(400):
        best = rng.uniform(1 / WORDS, 1, words)
        rows = chooser.choose(best, best * rng.uniform(0.2, 1, words), room=99)
        chooser.observe(rows, int(rng.integers(0, rows)), ms=10 + float(rng.uniform(0.5, 4)) * rows, words=2)
    return learned


@pytest.mark.parametrize("name", SETS)
def test_every_word_keeps_the_models_odds(name):
    chose = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        model, drafter = _odds(rng, 1.2), _odds(rng, 1.5)
        chooser = CheckRows(SETS[name], _taught(rng, SETS[name]))
        taken = set()

        def rule(best, own):
            taken.add(rows := chooser.choose(best, own, room=99))
            return rows

        assert np.abs(_law(model, drafter, rule) - _true(model)).max() < 1e-15
        assert taken <= set(SETS[name])
        chose += len(taken) > 1
    assert chose > 1, "the rule never chose, so it showed nothing"


def test_the_sum_finds_a_rule_that_looks_at_the_word_it_decides_about():
    rng = np.random.default_rng(3)
    model, drafter = _odds(rng, 1.2), _odds(rng, 1.5)

    def looks(best, own):
        rows = 2
        while rows <= PLACES and own[rows - 1] > 0.4:
            rows += 1
        return rows

    assert np.abs(_law(model, drafter, looks) - _true(model)).sum() / 2 > 1e-3


@pytest.mark.parametrize("prices", [LARGE, {n: 1 + 0.07 * (n - 4) for n in range(2, 9)}], ids=["three sizes", "every size"])
def test_no_word_is_looked_at_before_it_is_checked(prices):
    """Its own chance may change what comes behind it, never whether it is checked. Nor may a row behind it."""

    rng = np.random.default_rng(8)
    chooser = CheckRows(prices, _taught(rng, prices))
    shorter = 0
    for _ in range(300):
        best = rng.uniform(0.1, 1, 7)
        own = best * rng.uniform(0.05, 1, 7)
        rows = chooser.choose(best, own, room=99)
        if rows < 8:
            shorter += 1
            other, unseen = own.copy(), best.copy()
            other[rows - 1 :] = best[rows - 1 :] * rng.uniform(0.05, 1, 8 - rows)
            unseen[rows:] = rng.uniform(0.1, 1, 7 - rows)
            assert chooser.choose(unseen, other, room=99) == rows
    assert shorter > 50


def test_sure_rounds_are_long_and_unsure_ones_short():
    chooser = CheckRows(LARGE, Learned())
    sure, unsure = [0.99] * 7, [0.12] * 7
    assert chooser.choose(sure, sure, room=99) == 8
    assert chooser.choose(unsure, unsure, room=99) == 2
    # The answer may end sooner: no size above the one that holds what is left.
    assert [chooser.choose(sure, sure, room=n) for n in (1, 2, 3, 4, 5, 8)] == [2, 2, 4, 4, 8, 8]


def test_a_size_that_costs_several_rows_at_once_is_taken_for_what_lies_behind_its_first_word():
    """One word more would never pay for four rows. The four words together do."""

    prices = {4: 1.0, 8: 1.6}
    chooser = CheckRows(prices, Learned())
    assert chooser.choose([0.97] * 7, [0.97] * 7, room=99) == 8
    assert 0.97 < 2.3 * (prices[8] - prices[4]), "the first word alone would have paid"


def test_hard_text_gets_short_drafts_until_words_are_kept_again():
    chooser = CheckRows(LARGE, Learned())
    drafts = []
    for kept in [0] * 8 + [3] * 4 + [7, 0, 1, 7]:
        drafts.append(chooser.draft(99))
        row = [0.5] * (drafts[-1] - 1)
        chooser.observe(chooser.choose(row, row, room=99), kept, words=1 + kept)
    assert drafts[0] == 8 and drafts[4:8] == [4] * 4  # not at the first bad round, and then it stays
    assert drafts[8:11] == [4] * 3 and drafts[11:] == [8] * 5  # three short drafts kept whole bring the long one back
    assert [chooser.draft(room) for room in (1, 4, 5)] == [4, 4, 8]  # what the answer may still write is enough
    assert [chooser.draft_for(rows) for rows in (2, 4, 8)] == [4, 4, 8]
    # Two sizes: a draft of one word could never show that more are kept.
    assert CheckRows({2: 0.9, 4: 1.0}).drafts == (4,) and CheckRows({4: 1.0, 8: 1.3}).drafts == (4, 8)


def test_the_size_of_a_draft_hears_of_finished_rounds_only():
    chooser = CheckRows(LARGE, Learned())
    for sure in (0.05, 0.99):
        chooser.choose([sure] * 7, [sure] * 7, room=99)
        assert chooser.draft(99) == 8


def test_only_recorded_sizes_are_taken():
    chooser = CheckRows(LARGE, Learned())
    sure, unsure = [0.99] * 7, [0.12] * 7
    chooser.only((4, 8))
    assert chooser.choose(sure, sure, room=99) == 8 and chooser.choose(unsure, unsure, room=99) == 4
    assert chooser.choose(unsure, unsure, room=1) == 4  # also where two rows would hold what is left
    chooser.only((2, 4, 8))
    assert chooser.choose(unsure, unsure, room=99) == 2


def test_on_new_memory_an_answer_records_the_checks_of_whole_drafts():
    chooser = CheckRows(LARGE, Learned())
    sure, unsure = [0.99] * 7, [0.12] * 7
    for proved in ((), (4,), (8,), ()):  # as they come: what a check is recorded for depends on the one before it
        chooser.only(proved)
        assert chooser.open == (4, 8)
        assert chooser.choose(sure, sure, room=99) == 8 and chooser.choose(unsure, unsure, room=99) == 4
    chooser.only((2, 8))  # a request has stopped the idle server half way
    assert chooser.open == (2, 4, 8)
    chooser.only((2, 4, 8))
    assert chooser.choose(unsure, unsure, room=99) == 2
    # Hard text drafts three words. Then there is one size, and the longer one is recorded when the words get easier.
    for _ in range(6):
        chooser.only(())
        chooser.observe(chooser.choose(unsure, unsure, room=99), 0, words=1)
    assert chooser.draft(99) == 4 and chooser.choose(sure[:3], sure[:3], room=99) == 4


def test_a_check_of_eight_rows_does_not_shut_the_way_back_to_four():
    """A size counts as recorded when its check behind the last one is, and copied words had recorded eight rows behind
    four and behind eight, but not four behind eight. So the first sure words of a plain answer took it to eight rows for
    good: 2.1 words a round as before, 16 milliseconds instead of 13."""

    recorded, before, taken = {(4, 4), (8, 4), (8, 8)}, 4, []  # (rows of a check, rows of the one before it)
    chooser = CheckRows(LARGE, Learned())
    for sure in (0.12, 0.12, 0.99, 0.12, 0.12, 0.12, 0.99, 0.12):
        chooser.only([n for n in LARGE if {(n, before), (n, n)} <= recorded])
        taken.append(chooser.choose([sure] * 7, [sure] * 7, room=99))
        chooser.observe(taken[-1], 7 if sure > 0.5 else 1, words=1, ms=16.0 if taken[-1] == 8 else 13.0)
        before = taken[-1]
    assert taken == [4, 4, 8, 4, 4, 4, 8, 4]


def test_a_size_the_engine_never_takes_is_left_out():
    """Otherwise words that are sure would ask for it again and again, and all those rounds would run outside the engine."""

    chooser, sure, taken = CheckRows(LARGE, Learned()), [0.99] * 7, []
    for _ in range(40):
        chooser.only((4,))
        taken.append(chooser.choose(sure, sure, room=99))
        chooser.observe(taken[-1], taken[-1] - 1, words=taken[-1], ms=None if taken[-1] == 8 else 12.0)
    assert taken == [8] * 16 + [4] * 24
    # Four rounds record a check, and there is one behind each size. An answer that grows into new memory again and again
    # does it each time, and each time the engine takes the size in the end.
    chooser = CheckRows(LARGE, Learned())
    for ms in ([None] * 12 + [16.0]) * 5:
        chooser.only((4,))
        assert chooser.choose(sure, sure, room=99) == 8
        chooser.observe(8, 7, words=8, ms=ms)
    # Without the engine every round runs outside it. Then all sizes stay, or the one the rule likes least would be left.
    chooser = CheckRows(LARGE, Learned())
    for _ in range(60):
        chooser.only(tuple(LARGE))
        rows = chooser.choose(sure, sure, room=99)
        chooser.observe(rows, rows - 1, words=rows)
    chooser.only(tuple(LARGE))
    assert chooser.open == tuple(LARGE) and rows == 8


def test_a_size_that_is_left_out_takes_its_draft_with_it():
    """Where the engine never takes four rows, a draft of three words could only be checked by two. One drafted word would
    stand at most, so the rule would believe the text is still hard, and stay with two rows for the rest of the answer."""

    chooser, taken = CheckRows(LARGE, Learned()), []
    for sure, stands in [(0.75, 2)] * 40 + [(0.35, 1)] * 25 + [(0.98, 7)] * 40:
        chooser.only((2, 8))
        words = [sure] * (chooser.draft(99) - 1)
        taken.append(chooser.choose(words, words, room=99))
        stood = min(stands, taken[-1] - 1)
        chooser.observe(taken[-1], stood, words=stood + 1, ms=None if taken[-1] == 4 else 10.0 if taken[-1] == 2 else 16.0)
    assert chooser.open == (2, 8) and taken[45:65] == [2] * 20 and taken[-20:] == [8] * 20, taken
    # With all sizes there, hard text gets short drafts as before.
    chooser = CheckRows(LARGE, Learned())
    for _ in range(6):
        chooser.only((2, 4, 8))
        chooser.observe(chooser.choose([0.35] * 7, [0.35] * 7, room=99), 0, words=1, ms=10.0)
    assert chooser.draft(99) == 4


@pytest.mark.parametrize("easy, at_least", [(0.0, 0.97), (0.25, 1.05), (0.5, 1.05), (0.75, 0.98), (1.0, 0.94)])
def test_two_sizes_pay_for_their_recording_within_an_answer(easy, at_least):
    """An agent's long chat right after a start makes no pause, so its memory keeps for thousands of words what its first
    answer records. With one size, eight rows checked words in vain or four left them out, and nobody knows beforehand
    which text comes. Here ``easy`` of the passages are, ten rounds each. A slow round costs as much again as one of four
    rows, and a pair of sizes takes four of them. Against the better one alone, in 400 rounds:"""

    def speed(sizes, rounds=400, seed=3):
        rng, chooser = np.random.default_rng(seed), CheckRows(LARGE, Learned())
        words, cost, before, left = 0, 0.0, 0, {(a, b): 4 for a in sizes for b in sizes}
        for n in range(rounds):
            if n % 10 == 0:
                chance = 0.93 if rng.random() < easy else 0.3
            best = np.clip(rng.normal(chance, 0.05, 7), 0.01, 0.99)
            chooser.only(())
            chooser.open = sizes
            rows, stood = chooser.choose(best, best, room=99), 0
            while stood < rows - 1 and rng.random() < chance:
                stood += 1
            slow = left[before or rows, rows] > 0
            left[before or rows, rows] -= slow
            chooser.observe(rows, stood, words=stood + 1, ms=None if slow else 12.0 * LARGE[rows])
            words, cost, before = words + stood + 1, cost + LARGE[rows] + slow, rows
        return words / cost

    chooser = CheckRows(LARGE, Learned())
    chooser.only(())
    both, four, eight = (np.mean([speed(sizes, seed=seed) for seed in range(3)]) for sizes in (chooser.open, (4,), (8,)))
    assert both > at_least * max(four, eight), (both, four, eight)


def test_a_drafter_that_is_too_sure_is_found_out():
    chooser = CheckRows(LARGE, Learned())
    sure = [0.95] * 7
    first = chooser.choose(sure, sure, room=99)
    for _ in range(200):
        chooser.observe(chooser.choose(sure, sure, room=99), 0, ms=20.0, words=1)
    assert first == 8 and chooser.choose(sure, sure, room=99) == 2


def _average_rows(chooser, true_ms, rounds=1200, seed=5):
    rng, taken = np.random.default_rng(seed), []
    for n in range(rounds):
        best = rng.uniform(0.3, 1, 7)
        rows = chooser.choose(best, best, room=99)
        stood = 0
        while stood < rows - 1 and rng.random() < best[stood]:
            stood += 1
        chooser.observe(rows, stood, ms=true_ms[rows] * rng.uniform(0.9, 1.1), words=stood + 1)
        if n > rounds // 2:
            taken.append(rows)
    return float(np.mean(taken))


def test_a_dear_size_is_taken_less():
    cheap, dear = {2: 0.97, 4: 1.0, 8: 1.05}, {2: 0.7, 4: 1.0, 8: 1.7}
    assert _average_rows(CheckRows(cheap, Learned()), {n: 20 * x for n, x in cheap.items()}) > 1.5 + _average_rows(
        CheckRows(dear, Learned()), {n: 20 * x for n, x in dear.items()}
    )


def test_this_macs_own_times_correct_the_first_prices():
    true_ms = {2: 17.2, 4: 20.0, 8: 31.0}  # eight rows are dearer here than the table says
    learned = Learned()
    corrected, table = _average_rows(CheckRows(LARGE, learned), true_ms), _average_rows(CheckRows(LARGE), true_ms)
    assert corrected < table - 0.2
    assert CheckRows(LARGE, learned)._price()[8] > LARGE[8] + 0.1


def test_with_a_chosen_seed_the_clock_and_other_answers_stay_out():
    rng = np.random.default_rng(2)
    rounds = [(b := rng.uniform(0.2, 1, 7), b * rng.uniform(0.3, 1, 7), int(rng.integers(0, 8))) for _ in range(200)]

    def answer(speed):
        chooser, taken = CheckRows(LARGE), []
        for best, own, stood in rounds:
            rows = chooser.choose(best, own, room=99)
            chooser.observe(rows, min(stood, rows - 1), ms=speed * (10 + rows), words=2)
            taken.append(rows)
        return taken

    assert answer(1.0) == answer(7.3)
    assert len(set(answer(1.0))) > 2


def test_choosing_costs_next_to_nothing():
    import time

    chooser = CheckRows(LARGE, Learned())
    best = [0.9] * 7
    start = time.perf_counter()
    for _ in range(2000):
        chooser.observe(chooser.choose(best, best, room=99), 3, ms=20.0, words=4)
    assert (time.perf_counter() - start) / 2000 < 400e-6  # a loaded Mac; about 20 millionths of a second on a free one


# ---- which sizes a model gets on which Mac ----


@pytest.fixture
def sizes(monkeypatch):
    """The sizes for a released 35B on a Mac with or without matrix units."""

    from types import SimpleNamespace

    from mtplx import generation, nax_detect
    from mtplx.block_draft import serve_loop

    for name in ("MTPLX_BLOCK_DRAFT_WIDTH", "MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH", "MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(generation, "_drafter_family", lambda rt: "qwen4_moe")

    def ask(*, greedy=False, m5=True, on_ssd=True, causal=True, streams=4, always=False):
        monkeypatch.setattr(nax_detect, "nax_available", lambda: m5)
        monkeypatch.setattr(serve_loop, "_needs_qwen4_sidecar_aux", lambda text: on_ssd)
        args = SimpleNamespace(hc_count=streams, num_experts=256, num_experts_per_tok=8)
        rt = SimpleNamespace(model=SimpleNamespace(args=args))
        monkeypatch.setattr(serve_loop, "_text_model_of", lambda rt: rt.model)
        spec = SimpleNamespace(block_size=8, layers=[SimpleNamespace(causal=causal)])
        return serve_loop._check_sizes(rt, spec, greedy=greedy, always=always)

    return ask


def test_every_size_of_the_table_has_a_price(sizes):
    from mtplx.drafter_choice import sized_rows

    got = sizes()
    assert tuple(got) == sized_rows("qwen4_moe", tensor_units=True) and len(got) > 1
    assert got[4] == 1.0 and list(got.values()) == sorted(got.values())


def test_a_greedy_answer_has_one_check_and_any_number_of_rows_may_count(sizes):
    got = sizes(greedy=True)
    assert tuple(got) == tuple(range(2, 9))
    assert got[8] == sizes()[8] and got[2] > sizes()[2]  # a row that does not count is not free


def test_where_the_rows_are_set_before_the_draft(sizes, monkeypatch):
    assert sizes(on_ssd=False) is None  # the n-gram table in memory: draft and check are one step
    assert sizes(causal=False) is None  # a drafter that reads its own later words
    assert sizes(streams=1) is None  # not this family
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "8")
    assert sizes() is None  # somebody chose a size


def test_a_chosen_seed_keeps_to_the_sizes_every_start_proves(sizes):
    from mtplx.drafter_choice import block_rows

    assert tuple(sizes(always=True)) == block_rows("qwen4_moe", tensor_units=True) == (4, 8)
    assert sizes(always=True, greedy=True) == sizes(greedy=True)  # one check there, whatever counts


@pytest.mark.parametrize("greedy, seconds", [(False, None), (True, None), (False, 8.0)], ids=["idle", "greedy", "start"])
def test_a_trial_run_walks_the_sizes_its_answers_take(sizes, monkeypatch, greedy, seconds):
    """It ends: a size no answer of its sampler takes would be waited for without end. Before the ready line it has
    seconds, and proves the sizes an answer begins with."""

    from types import SimpleNamespace

    from mtplx.block_draft import serve_loop
    from mtplx.kernels import gdn_commit
    from mtplx.rehearsal import rehearsing

    monkeypatch.setattr(gdn_commit, "prove_any", lambda model: None)  # this model has no layers to prove a kernel on
    taken = tuple(sizes(greedy=greedy, always=seconds is not None))
    drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8, layers=[SimpleNamespace(causal=True)]))
    rt = SimpleNamespace(model=SimpleNamespace(args=SimpleNamespace(hc_count=4, num_experts=256, num_experts_per_tok=8)))
    with rehearsing(seconds=seconds) as rehearsal:
        walk = serve_loop.start_walk(rt, drafter, rehearsal, greedy=greedy)
    walked = []
    while (rows := walk.next()) is not None:
        walked.append(rows)
        walk.saw(rows, True)
        assert len(walked) < 200
    assert walk.proved and set(walked) == ({8} if greedy else set(taken))
