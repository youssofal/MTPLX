"""One draw for every sampler setting: the compiled round's law is the product's own law.

The reference is ``sampling.distribution_from_logits`` in 64 bits, behind the logit bias and the
repetition penalty as ``generation.ClientControlledDraw`` applies them. The kernels must keep the
same words in every row, give the same words at temperature 0, and draw with the same odds.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.kernels import sampler_law  # noqa: E402
from mtplx.sampling import SamplerConfig, distribution_from_logits  # noqa: E402

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernels are Metal")

SETTINGS = {
    "greedy": dict(temperature=0.0, top_p=0.95, top_k=20),
    "the 35B's own": dict(temperature=1.0, top_p=0.95, top_k=20),
    "cool": dict(temperature=0.2, top_p=0.95, top_k=20),
    "hot": dict(temperature=1.5, top_p=0.95, top_k=20),
    "very hot": dict(temperature=2.0, top_p=1.0, top_k=0),
    "one word": dict(temperature=1.0, top_p=1.0, top_k=1),
    "top-k 40": dict(temperature=0.8, top_p=0.9, top_k=40),
    "top-k 200": dict(temperature=1.0, top_p=1.0, top_k=200),
    "small top-p": dict(temperature=1.0, top_p=0.1, top_k=0),
    "top-p alone": dict(temperature=1.0, top_p=0.95, top_k=0),
    "top-p 0.999": dict(temperature=1.3, top_p=0.999, top_k=0),
    "everything": dict(temperature=1.0, top_p=1.0, top_k=0),
    "min-p": dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.05),
    "small min-p": dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
    "min-p 1": dict(temperature=1.0, top_p=1.0, top_k=0, min_p=1.0),
    "all three": dict(temperature=1.1, top_p=0.9, top_k=50, min_p=0.02),
    "presence": dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
    "frequency": dict(temperature=0.7, top_p=0.95, top_k=0, frequency_penalty=0.8),
    "repetition": dict(temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.2),
    "bias": dict(temperature=1.0, top_p=0.95, top_k=20, logit_bias=((3, 6.0), (70, -100.0), (129, 2.5))),
    "penalties at 0": dict(temperature=0.0, presence_penalty=2.0, frequency_penalty=0.5, repetition_penalty=1.3),
    "everything at once": dict(temperature=0.9, top_p=0.92, top_k=64, min_p=0.01, presence_penalty=0.4,
                               frequency_penalty=0.3, repetition_penalty=1.1, logit_bias=((5, 3.0),)),
}


def _scores(rng, rows, vocab, kind):
    if kind == "peaked":
        x = rng.normal(0.0, 2.0, (rows, vocab))
        x[np.arange(rows), rng.integers(0, vocab, rows)] += 14.0
    elif kind == "flat":
        x = rng.normal(0.0, 0.6, (rows, vocab))
    elif kind == "tail":  # a few likely words over a long tail, as a model's rows are
        x = rng.normal(-2.0, 2.0, (rows, vocab))
        for r in range(rows):
            head = int(rng.integers(1, 40))
            x[r, rng.choice(vocab, head, replace=False)] = rng.normal(11.0, 2.0, head)
    elif kind == "sure":  # one word has all the mass 32 bits can hold, as most rows of written code do
        x = rng.normal(0.0, 1.0, (rows, vocab))
        x[np.arange(rows), rng.integers(0, vocab, rows)] += 40.0
    elif kind == "one score":
        x = np.full((rows, vocab), 7.25)
    else:  # masked: most words forbidden, as a grammar leaves a row
        x = np.where(rng.random((rows, vocab)) < 0.01, rng.normal(4.0, 2.0, (rows, vocab)), -np.inf)
        x[:, 7] = 3.0
    return x.astype(np.float32)


def _reference(row, sampler, committed, prompt):
    x = np.asarray(row, dtype=np.float64).copy()
    for word, bias in sampler.logit_bias:
        if word < x.size:
            x[word] += bias
    if sampler.repetition_penalty != 1.0:
        seen = np.unique([w for w in [*prompt, *committed] if w < x.size]).astype(int)
        x[seen] = np.where(x[seen] > 0, x[seen] / sampler.repetition_penalty, x[seen] * sampler.repetition_penalty)
    with np.errstate(invalid="ignore"):
        return distribution_from_logits(x, sampler, token_counts=Counter(committed))


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_a_row_keeps_the_products_own_words(setting, dtype):
    """Every word is drafted once, as a certain draft: with a coin of 0 it stands when the row keeps it."""
    vocab, rng = 1000, np.random.default_rng(11)
    sampler = SamplerConfig(**{**dict(top_p=1.0, top_k=0), **SETTINGS[setting]})
    prompt, committed = [3, 5, 9, 70], [5, 5, 12, 41]
    law, shape = sampler_law.laws([sampler]), sampler_law.Shape(sampler, prompt, vocab).told(committed)
    some = 250
    law, shape, coin = mx.repeat(law, some, axis=0), mx.repeat(shape, some, axis=0), mx.zeros((some, 1))
    for kind in ("peaked", "flat", "tail", "sure", "one score", "masked"):
        row = mx.array(_scores(rng, 1, vocab, kind)).astype(getattr(mx, dtype))
        want = _reference(np.asarray(row.astype(mx.float32))[0], sampler, committed, prompt)
        rows, kept = mx.repeat(row, 2 * some, axis=0), []
        for first in range(0, vocab, some):
            words = mx.arange(first, first + some, dtype=mx.int32)[:, None]
            decision, sound, _ = sampler_law.accept(
                rows, mx.concatenate([mx.zeros_like(words), words], axis=1), words[..., None], mx.ones((some, 1, 1)),
                law, shape, coin, coin)
            assert np.asarray(sound).all()
            kept.append(np.asarray(decision)[0] == 1)
        kept = np.concatenate(kept)
        # At most one word too many or too few, on the edge of top-p, where 32 bits and 64 may differ.
        lost, extra = want[~kept].sum(), int((kept & (want == 0)).sum())
        assert lost < 2e-5 and extra <= 1, f"{kind}: lost {lost}, {extra} too many"


def _chance(counts, probabilities):
    """The chance of a chi-square this large, words under 5 expected put together."""
    n = counts.sum()
    order = np.argsort(-probabilities)
    c, e = counts[order].astype(float), probabilities[order] * n
    big = e >= 5
    c, e = np.append(c[big], c[~big].sum()), np.append(e[big], e[~big].sum())
    if e[-1] < 5:
        c, e = np.append(c[:-2], c[-2:].sum()), np.append(e[:-2], e[-2:].sum())
    if c.size < 2:
        return 1.0
    x, k = float(((c - e) ** 2 / e).sum()), c.size - 1
    # Wilson and Hilferty's cube root
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
    from math import erfc
    return 0.5 * erfc(z / np.sqrt(2))


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_a_draft_comes_from_the_words_and_odds_it_names(setting, dtype):
    """At most ``support`` words of the sampler's own law, without penalties, and coins spread evenly over [0, 1)
    draw each of them as often as its odds say."""
    vocab, support, coins, rng = 1000, 16, 400, np.random.default_rng(13)
    sampler = SamplerConfig(**{**dict(top_p=1.0, top_k=0), **SETTINGS[setting]})
    cut = SamplerConfig(temperature=sampler.temperature, top_p=sampler.top_p, min_p=sampler.min_p,
                        top_k=min(sampler.top_k or support, support))
    law = mx.repeat(mx.array([sampler_law.proposal_row(sampler, support)]), coins, axis=0)
    u = mx.array(((np.arange(coins) + 0.5) / coins).astype(np.float32))
    for kind in ("peaked", "flat", "tail", "sure", "one score", "masked"):
        row = mx.array(_scores(rng, 1, vocab, kind)).astype(getattr(mx, dtype))
        with np.errstate(invalid="ignore"):
            want = distribution_from_logits(np.asarray(row.astype(mx.float32))[0].astype(np.float64), cut)
        word, near, chance, sound = (np.asarray(a) for a in sampler_law.propose(mx.repeat(row, coins, axis=0), law, u, support))
        assert sound.all()
        assert (near == near[0]).all() and (chance == chance[0]).all()
        got = np.zeros(vocab)
        named = near[0] >= 0
        assert (chance[0][~named] == 0).all()
        got[near[0][named]] = chance[0][named]
        assert np.abs(got - want).sum() < 1e-4, kind
        assert np.abs(np.bincount(word, minlength=vocab) - coins * got).max() <= 1.01, kind


@gpu
@pytest.mark.parametrize("copied", [False, True], ids=["drafted", "copied"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_the_words_come_with_the_settings_own_odds(setting, copied):
    """Two drafts and the word after them, against the exact law of a small made-up model.

    The score of a word depends on the word before it, so a wrong residual or a wrong row shows.
    """
    vocab, streams, rounds = 24, 256, 60
    rng = np.random.default_rng(5)
    sampler = SamplerConfig(**{**dict(top_p=1.0, top_k=0), **SETTINGS[setting]})
    prompt, committed = [3, 5, 9], [5, 12]
    table = rng.normal(0.0, 1.6, (vocab, vocab)).astype(np.float32)
    law = mx.repeat(sampler_law.laws([sampler]), streams, axis=0)
    shape = mx.repeat(sampler_law.Shape(sampler, prompt, vocab).told(committed), streams, axis=0)
    start = committed[-1]
    first = _reference(table[start], sampler, committed, prompt)
    second = np.stack([_reference(table[w], sampler, [*committed, w], prompt) for w in range(vocab)])
    guess, support = rng.normal(0.0, 1.0, (vocab, vocab)).astype(np.float32), 8
    named = mx.repeat(mx.array([sampler_law.proposal_row(sampler, support)]), streams, axis=0)

    def draft(after):
        coin = mx.array(rng.random(streams).astype(np.float32))
        return [np.asarray(a) for a in sampler_law.propose(mx.array(guess[after]), named, coin, support)[:3]]

    firsts, seconds = np.zeros(vocab), np.zeros((vocab, vocab))
    for _ in range(rounds):
        if copied:
            a, b = rng.integers(0, vocab, streams), rng.integers(0, vocab, streams)
            q_ids = np.stack([a, b], axis=1)[..., None]
            q = np.ones_like(q_ids, dtype=np.float32)
        else:
            a, near_a, chance_a = draft(np.full(streams, start))
            b, near_b, chance_b = draft(a)
            q_ids, q = np.stack([near_a, near_b], axis=1), np.stack([chance_a, chance_b], axis=1)
        ids = np.stack([np.full(streams, start), a, b], axis=1)
        scores = table[ids].reshape(streams * 3, vocab)
        decision, sound, odds = sampler_law.accept(
            mx.array(scores), mx.array(ids), mx.array(q_ids), mx.array(q), law, shape,
            mx.array(rng.random((streams, 2)).astype(np.float32)), mx.array(rng.random((streams, 1)).astype(np.float32)))
        decision = np.asarray(decision).T
        assert np.asarray(sound).all()
        # The chance a draft had is its odds here over its odds there.
        p = np.stack([first[a], second[a, b]], axis=1)
        q_at = np.where(q_ids == ids[:, 1:, None], q, 0).sum(-1)
        want = np.where([[True, n > 0] for n, _ in decision], np.minimum(1, p / np.maximum(q_at, 1e-30)), 0)
        assert np.abs(np.asarray(odds) - want).max() < 2e-3
        for i, (n, word) in enumerate(decision):
            written = [*ids[i, 1:1 + n], word]
            firsts[written[0]] += 1
            if len(written) > 1:
                seconds[written[0], written[1]] += 1
    assert (firsts[first == 0] == 0).all(), "a word the settings forbid"
    assert _chance(firsts, first) > 1e-5
    for w in range(vocab):
        assert (seconds[w][second[w] == 0] == 0).all(), "a word the settings forbid"
        if seconds[w].sum() > 200:
            assert _chance(seconds[w], second[w]) > 1e-6


@gpu
def test_temperature_0_is_the_first_of_the_best_words():
    rng = np.random.default_rng(3)
    scores = mx.array(_scores(rng, 32, 50_000, "tail")).astype(mx.bfloat16)
    scores = mx.concatenate([scores, mx.full((2, 50_000), 1.5, mx.bfloat16)])
    law = mx.repeat(sampler_law.laws([SamplerConfig(temperature=0.0)]), 34, axis=0)
    shape = mx.zeros((34, 2, 50_000))
    decision, sound, _ = sampler_law.accept(scores, mx.zeros((34, 1), mx.int32), None, None, law, shape, None,
                                         mx.array(rng.random((34, 1)).astype(np.float32)))
    assert np.asarray(sound).all()
    assert np.asarray(decision)[1].tolist() == np.asarray(mx.argmax(scores, axis=-1)).tolist()


@gpu
def test_a_row_of_one_score_over_the_largest_vocabulary():
    """262,144 words in one bin: their parts still fit the counters."""
    vocab = 262_144
    for sampler, kept in ((SamplerConfig(temperature=1.0, top_p=0.5, top_k=0), vocab // 2),
                          (SamplerConfig(temperature=1.0, top_p=1.0, top_k=7), 7)):
        law = mx.repeat(sampler_law.laws([sampler]), 8, axis=0)
        coins = (np.arange(8) + 0.5) / 8
        decision, sound, _ = sampler_law.accept(mx.full((8, vocab), 1.5, mx.bfloat16), mx.zeros((8, 1), mx.int32), None, None,
                                             law, None, None, mx.array(coins[:, None].astype(np.float32)))
        words = np.asarray(decision)[1]
        assert np.asarray(sound).all() and (words < kept).all() and len(set(words.tolist())) >= 7


@gpu
def test_a_row_that_holds_no_number_says_so():
    good = np.zeros((1, 300), np.float32)
    for broken in (np.full((1, 300), -np.inf, np.float32), np.where(np.arange(300) == 9, np.nan, 0.0)[None],
                   np.where(np.arange(300) == 9, np.inf, 0.0)[None]):
        scores = mx.array(np.concatenate([good, broken.astype(np.float32)]))
        _, sound, _ = sampler_law.accept(scores, mx.zeros((2, 1), mx.int32), None, None,
                                      sampler_law.laws([SamplerConfig()] * 2), mx.zeros((2, 2, 300)), None, mx.zeros((2, 1)))
        assert np.asarray(sound).tolist() == [1, 0]
        law = mx.array([sampler_law.proposal_row(SamplerConfig(), 4)] * 2)
        word, near, chance, sound = (np.asarray(a) for a in sampler_law.propose(scores, law, mx.array([0.9, 0.9]), 4))
        assert sound.tolist() == [True, False] and word[1] == 0
        assert near[1].tolist() == [0, -1, -1, -1] and chance[1].tolist() == [1, 0, 0, 0]


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_the_plain_statements_are_the_same_law(setting):
    """What a Mac's processor runs, against 64 bits."""
    vocab, rng = 300, np.random.default_rng(2)
    sampler = SamplerConfig(**{**dict(top_p=1.0, top_k=0), **SETTINGS[setting]})
    prompt, committed = [3, 5, 9, 70], [5, 5, 12]
    ids = [committed[-1], 41, 41, 9]
    x = _scores(rng, 4, vocab, "tail")
    with mx.stream(mx.cpu):
        got = sampler_law.probabilities(mx.array(x), mx.array([ids]), sampler_law.laws([sampler]),
                                        sampler_law.Shape(sampler, prompt, vocab).told(committed))
        got = np.asarray(got)
    for r in range(4):
        want = _reference(x[r], sampler, [*committed, *ids[1:r + 1]], prompt)
        assert np.abs(got[r] - want).sum() < 2e-5


def test_what_a_stream_wrote_is_counted_once():
    sampler = SamplerConfig(temperature=1.0, repetition_penalty=1.1, logit_bias=((4, 2.0),))
    shape = sampler_law.Shape(sampler, [1, 1, 2], 8)
    assert np.asarray(shape.told([]))[0].tolist() == [[0, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0]]
    assert np.asarray(shape.told([2, 5]))[0, 0].tolist() == [0, 1, 2, 0, 0, 2, 0, 0]
    assert np.asarray(shape.told([2, 5, 5]))[0, 0].tolist() == [0, 1, 2, 0, 0, 3, 0, 0]
    plain = SamplerConfig(temperature=1.0)
    assert sampler_law.Shape(plain, [1], 8).told([3]) is sampler_law.Shape(plain, [2], 8).told([])
