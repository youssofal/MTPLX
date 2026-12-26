# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 obeys a penalty, a bias and min-p while it drafts and copies, and word by word."""

from collections import Counter
from types import SimpleNamespace

import copied_walk
import mlx.core as mx
import pytest
import test_gemma4_copied_rounds as gemma
from test_block_draft_client_controls import CASES, PROMPT, SHAPE, _law
from test_gemma4_copied_rounds import _processor, gemma4  # noqa: F401
from test_penalty_native_draft import _E2E_ROW, _T_TOKENS, _chi_square

from mtplx.sampling import SamplerConfig

ROW = mx.array(_E2E_ROW, dtype=mx.float32)


class _OneRow(gemma._Runtime):
    """The model wants the same four words at every place. Its assistant drafts any of them."""

    def _rows(self, words):
        return mx.broadcast_to(ROW, (1, len(words), len(_E2E_ROW)))

    def propose_block(self, *, last_token_id, draft_block_size, **_):
        words = [(last_token_id + i) % len(_E2E_ROW) for i in range(draft_block_size - 1)]
        return gemma4.Gemma4DraftBlock(tuple(gemma4.Gemma4DraftStep(w, None, None, None) for w in words))


def _answer(monkeypatch, sampler, *, seed=0, tokens=_T_TOKENS, write=gemma4.generate_gemma4_assistant):
    rt, cache = _OneRow(None), gemma._Sliding(gemma.WINDOW)
    rt.forward_target = lambda *_, **__: SimpleNamespace(logits=rt._rows([0]), hidden=mx.zeros((1, 1, 1)), shared_kv_states={}, cache_offset=0)
    first = {**vars(gemma.scripted._prompt_state(lambda word: 0, PROMPT)), "cache": [cache], "logits": ROW[None]}
    monkeypatch.setattr(gemma4, "_restore_or_prefill_gemma4_prompt", lambda *_, **__: SimpleNamespace(**first))
    drafts = {"speculative_depth": 3} if write is gemma4.generate_gemma4_assistant else {}
    return write(rt, PROMPT, max_tokens=tokens, sampler=sampler, seed=seed, stop_token_ids=set(), **drafts)


@pytest.mark.parametrize("name", CASES)
def test_the_words_follow_the_settings(monkeypatch, name):
    sampler, n = SamplerConfig(**{**SHAPE, **CASES[name]}), 400
    counts = Counter(tuple(_answer(monkeypatch, sampler, seed=seed).tokens) for seed in range(n))
    stat, dof = _chi_square(counts, _law(sampler), n)
    assert stat < 3 * dof, (stat, dof)


@pytest.mark.parametrize("name", CASES)
def test_at_temperature_zero_drafts_and_copies_change_no_word(monkeypatch, name):
    sampler = SamplerConfig(**{**SHAPE, **CASES[name], "temperature": 0.0})
    alone = _answer(monkeypatch, sampler, tokens=60, write=gemma4.generate_gemma4_ar).tokens
    drafted = _answer(monkeypatch, sampler, tokens=60)
    assert drafted.tokens == alone and drafted.stats.accepted_drafts > 0
    copied_walk.offer(monkeypatch, lambda words: [alone[i % 7] for i in range(words)], every=2)
    copied = _answer(monkeypatch, sampler, tokens=60)
    assert copied.tokens == alone and copied.stats.context_copy_rounds > 3
