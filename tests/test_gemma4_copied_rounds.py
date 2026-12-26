# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 copies text in place of its assistant's drafts: any width, broken anywhere, and the answer stays the same."""

import copied_walk
import mlx.core as mx
import numpy as np
import pytest
import test_tail_gemma4_stream_holdback as scripted

import mtplx.backends.gemma4_assistant as gemma4
from mtplx.sampling import SamplerConfig

GREEDY = SamplerConfig(temperature=0.0)
SAMPLED = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
WINDOW = 64  # the sliding layers' window
VOCAB = scripted.VOCAB


class _Sliding(gemma4.Gemma4RollbackRotatingKVCache):
    """The real sliding-window cache; every row holds the word it was written for."""

    def words(self):
        kept = self._temporal_order(self.keys)[0, 0, :, 0].tolist()
        return [int(w) for w in kept[-min(self.offset, WINDOW - 1):]]


class _Runtime(scripted._ScriptedGemmaRuntime):
    """The scripted target with a sliding cache. The assistant drafts one right word and one wrong one."""

    def __init__(self, script):
        super().__init__(script)
        self.config.draft_block_size, self.config.target_distribution_mode = 3, "gemma4_target_prefix_exact"
        self.compile_stats, self.config.long_context_policy = {}, scripted.SimpleNamespace(to_dict=dict)
        self.checked, self.written = [], []
        self.target = scripted.SimpleNamespace(
            logits_from_hidden=lambda hidden: self._rows(hidden[0, :, 0].tolist()),
            rollback_speculative_cache=self._take_back, cache_offset=lambda cache: cache[0].offset)

    def _rows(self, words):
        rows = np.zeros((1, len(words), VOCAB), np.float32)
        rows[0, range(len(words)), [self._script(int(w)) for w in words]] = 30.0
        return mx.array(rows)

    def propose_block(self, *, last_token_id, draft_block_size, **_):
        right = self._script(int(last_token_id))
        words = [right, (self._script(right) + 1) % VOCAB][: draft_block_size - 1]
        return gemma4.Gemma4DraftBlock(tuple(gemma4.Gemma4DraftStep(w, None, None, None) for w in words))

    def verify_block(self, *, primary_token_id, draft_token_ids, cache, compute_logits=True, **_):
        words = [int(primary_token_id), *draft_token_ids]
        self.checked.append(len(words))
        rows = mx.array(words, dtype=mx.float32).reshape(1, 1, -1, 1)
        cache[0].update_and_fetch(rows, rows)
        self.written += words
        return gemma4.Gemma4VerifyBlock(tuple(words), scripted.SimpleNamespace(
            hidden=mx.array(words, dtype=mx.float32).reshape(1, -1, 1), logits=self._rows(words) if compute_logits else None,
            shared_kv_states={}, cache_counters={}, cache_offset=cache[0].offset))

    def _take_back(self, cache, *, verified_tokens, committed_tokens):
        cache[0].trim(verified_tokens - committed_tokens)
        del self.written[len(self.written) - (verified_tokens - committed_tokens) :]


@pytest.fixture(autouse=True)
def _processor(monkeypatch):
    monkeypatch.delenv("MTPLX_CONTEXT_COPY", raising=False)
    monkeypatch.setattr(gemma4, "_ensure_thread_streams", lambda: None)
    with mx.stream(mx.cpu):
        yield


def _script(token):
    return (int(token) * 7 + 5) % (VOCAB - 1)


def _answer(monkeypatch, sampler, tokens=300, **more):
    rt, cache = _Runtime(_script), _Sliding(WINDOW)
    monkeypatch.setattr(gemma4, "_restore_or_prefill_gemma4_prompt", lambda runtime, prompt, **_: scripted.SimpleNamespace(
        **{**vars(scripted._prompt_state(_script, prompt)), "cache": [cache]}))
    out = gemma4.generate_gemma4_assistant(rt, [3, 1, 4, 1, 5], max_tokens=tokens, sampler=sampler, speculative_depth=3, seed=7,
                                           stop_token_ids=more.pop("stop", set()), **more)
    return rt, cache, out


def _true_words(tokens, words):
    out = []
    for _ in range(words):
        out.append(_script((tokens if not out else out)[-1]))
    return out


@pytest.mark.parametrize("sampler", [GREEDY, SAMPLED], ids=["greedy", "sampled"])
def test_copies_of_any_width_and_break_change_no_word_and_no_row(monkeypatch, sampler):
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    _, _, alone = _answer(monkeypatch, sampler)
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    turns = [(3, 3), (15, 15), (31, 0), (31, 31), (63, 40), (15, 1), (63, 63), (7, 6), (0, 0)]
    offered = copied_walk.scripted(monkeypatch, _true_words, turns, wrong=lambda word: (word + 1) % VOCAB)
    rt, cache, out = _answer(monkeypatch, sampler)
    assert list(out.tokens) == list(alone.tokens) and not offered
    assert out.stats.context_copy_rounds == 8 and out.stats.context_copy_accepted_tokens == sum(right for _, right in turns)
    assert out.stats.context_copy_verify_rows == {"4": 1, "8": 1, "16": 2, "32": 2, "64": 2}
    assert out.stats.accepted_drafts <= out.stats.drafted_tokens and out.stats.drafted_tokens == 2 * (len(rt.checked) - 8)
    # What the sliding window holds is what one word at a time would have left.
    assert cache.offset == len(rt.written) and cache.words() == rt.written[-(WINDOW - 1):]


def test_a_stop_word_inside_a_copy_ends_the_answer(monkeypatch):
    _, _, alone = _answer(monkeypatch, GREEDY, tokens=40)
    copied_walk.scripted(monkeypatch, _true_words, [(31, 31)], wrong=None)
    _, _, out = _answer(monkeypatch, GREEDY, tokens=40, stop={alone.tokens[12]})
    assert list(out.tokens) == list(alone.tokens)[: list(alone.tokens).index(alone.tokens[12]) + 1]


def test_an_answer_that_repeats_itself_is_copied_by_itself(monkeypatch):
    _, _, out = _answer(monkeypatch, SAMPLED, seed_explicit=False)
    assert out.stats.context_copy_active and out.stats.context_copy_own_tokens > 100
