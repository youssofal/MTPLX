"""A conversation's next turn extends the prompt n-gram index instead of rebuilding it.

The context-copy drafter indexes every n-gram of the prompt before the first token. An agent sends
its whole conversation every turn, so rebuilding the index was a whole-prompt pass per request
(about 35 ms at 150K tokens, more with the garbage collection it sets off). Extending the previous
turn's index must give exactly the index a fresh build gives: the same grams, the same positions in
the same order, and the same matches.
"""

from __future__ import annotations

import random

import pytest

from mtplx import context_copy
from mtplx.context_copy import (
    NgramIndex,
    give_back_prompt_ngram_index,
    take_prompt_ngram_index,
)

NG_MIN, NG_MAX = 6, 10


@pytest.fixture(autouse=True)
def _empty_keep(monkeypatch):
    monkeypatch.delenv("MTPLX_RAMP_ENABLED", raising=False)
    monkeypatch.setattr(context_copy, "_PROMPT_INDEXES", [])


def _code_like(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    # A small vocabulary with repeats, so grams recur and positions lists grow past max_candidates.
    return [rng.randrange(40) if rng.random() < 0.8 else rng.randrange(248_000) for _ in range(n)]


def _fresh(prompt) -> NgramIndex:
    index = NgramIndex(NG_MIN, NG_MAX)
    index.sync(list(prompt))
    return index


def _same(a: NgramIndex, b: NgramIndex) -> None:
    assert a.indexed == b.indexed
    assert a.grams == b.grams
    assert list(a.grams) == list(b.grams)  # insertion order too


def test_the_next_turn_extends_the_index_to_exactly_a_fresh_build():
    turn1 = _code_like(5_000, 1)
    turn2 = turn1 + _code_like(700, 2)
    index1, prompt1, reused1 = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    assert reused1 == 0
    give_back_prompt_ngram_index(index1, prompt1)
    index2, prompt2, reused2 = take_prompt_ngram_index(turn2, NG_MIN, NG_MAX)
    assert reused2 == len(turn1)
    assert index2 is index1
    _same(index2, _fresh(turn2))


def test_matches_are_the_same_as_a_fresh_build():
    turn1 = _code_like(4_000, 3)
    turn2 = turn1 + _code_like(900, 4)
    index1, prompt1, _ = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    give_back_prompt_ngram_index(index1, prompt1)
    reused, _prompt, _ = take_prompt_ngram_index(turn2, NG_MIN, NG_MAX)
    fresh = _fresh(turn2)
    rng = random.Random(5)
    for _ in range(400):
        generated = [rng.randrange(40) for _ in range(rng.randrange(1, 30))]
        history = turn2 + generated
        assert reused.find(history, max_pos=len(turn2)) == fresh.find(history, max_pos=len(turn2))


def test_a_prompt_that_does_not_extend_the_kept_one_builds_anew():
    turn1 = _code_like(3_000, 6)
    other = _code_like(3_200, 7)  # another conversation
    index1, prompt1, _ = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    give_back_prompt_ngram_index(index1, prompt1)
    index2, _prompt2, reused2 = take_prompt_ngram_index(other, NG_MIN, NG_MAX)
    assert reused2 == 0 and index2 is not index1
    _same(index2, _fresh(other))
    # An edited history (same length, one token changed early) is not an extension either.
    edited = list(turn1)
    edited[10] = 999_999
    index3, _prompt3, reused3 = take_prompt_ngram_index(edited + [1, 2, 3], NG_MIN, NG_MAX)
    assert reused3 == 0 and index3 is not index1
    _same(index3, _fresh(edited + [1, 2, 3]))


def test_an_index_in_use_is_never_handed_to_another_request():
    turn1 = _code_like(2_000, 8)
    index1, prompt1, _ = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    give_back_prompt_ngram_index(index1, prompt1)
    held, _held_prompt, _ = take_prompt_ngram_index(turn1 + [7] * 20, NG_MIN, NG_MAX)
    # A second request with the same prefix while the first still decodes: it gets its own.
    second, _second_prompt, reused = take_prompt_ngram_index(turn1 + [9] * 20, NG_MIN, NG_MAX)
    assert held is index1 and second is not held and reused == 0
    _same(second, _fresh(turn1 + [9] * 20))
    _same(held, _fresh(turn1 + [7] * 20))


def test_the_keep_holds_the_newest_two():
    prompts = [_code_like(500, seed) for seed in (10, 11, 12)]
    for prompt in prompts:
        index, covered, _ = take_prompt_ngram_index(prompt, NG_MIN, NG_MAX)
        give_back_prompt_ngram_index(index, covered)
    assert [covered for _key, covered, _index in context_copy._PROMPT_INDEXES] == [
        tuple(prompts[1]), tuple(prompts[2])
    ]
    _index, _covered, reused = take_prompt_ngram_index(prompts[0] + [1], NG_MIN, NG_MAX)
    assert reused == 0


def test_other_gram_lengths_do_not_share_an_index():
    turn1 = _code_like(1_000, 13)
    index1, prompt1, _ = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    give_back_prompt_ngram_index(index1, prompt1)
    index2, _prompt2, reused = take_prompt_ngram_index(turn1 + [4], NG_MIN + 1, NG_MAX)
    assert reused == 0 and index2 is not index1


def test_the_fuzzy_re_anchor_option_always_builds_anew(monkeypatch):
    monkeypatch.setenv("MTPLX_RAMP_ENABLED", "1")
    if not (context_copy.ramp_enabled() and context_copy.ramp_fuzzy_enabled()):
        pytest.skip("RAMP fuzzy re-anchor not enabled by this switch")
    turn1 = _code_like(1_000, 14)
    index1, prompt1, _ = take_prompt_ngram_index(turn1, NG_MIN, NG_MAX)
    give_back_prompt_ngram_index(index1, prompt1)
    assert context_copy._PROMPT_INDEXES == []
    _index2, _prompt2, reused = take_prompt_ngram_index(turn1 + [4], NG_MIN, NG_MAX)
    assert reused == 0


def test_a_generation_reuses_the_previous_turn_and_writes_the_same_tokens(monkeypatch):
    """Through generate_mtpk: the second turn takes the first turn's index (the
    stats say how many positions), and its tokens equal a run that built anew."""

    from test_context_copy_stats import _clean_env, _mtpk, _ScriptedModel

    _clean_env(monkeypatch)

    def model():
        return _ScriptedModel(8, lambda t: t + 1)

    turn1 = [0, 1, 2, 3, 4, 5, 6, 7, 0]
    first = _mtpk(model(), turn1, max_tokens=40)
    assert first.stats.context_copy_active is True
    assert first.stats.context_copy_index_reused_tokens == 0
    turn2 = turn1 + [int(t) for t in first.tokens] + [3, 4]
    reused = _mtpk(model(), turn2, max_tokens=60)
    assert reused.stats.context_copy_index_reused_tokens == len(turn1)
    context_copy._PROMPT_INDEXES.clear()
    fresh = _mtpk(model(), turn2, max_tokens=60)
    assert fresh.stats.context_copy_index_reused_tokens == 0
    assert list(reused.tokens) == list(fresh.tokens)
    assert reused.stats.context_copy_rounds == fresh.stats.context_copy_rounds
    assert reused.stats.context_copy_accepted_tokens == fresh.stats.context_copy_accepted_tokens
