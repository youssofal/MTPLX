# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text in the 35B's single chat: the same words with and without it, and every figure where the app looks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx import generation
from mtplx.block_draft import FastBlockDrafterRuntime, TargetHead, generate_block_draft
from mtplx.block_draft.chain import Sampler
from mtplx.engine import runtime as engine
from test_block_draft_serve import VOCAB, _build_widened_qwen4_runtime, _make_drafter

pytestmark = pytest.mark.skipif(not engine.available(), reason="needs the native engine and a GPU")

GREEDY = Sampler(temperature=0.0, top_p=1.0, top_k=0)
PASSAGE = [11, 45, 7, 23, 88, 5, 61, 17, 39, 72, 14, 90, 3, 56, 28, 81]


@pytest.fixture
def runtimes(tmp_path, monkeypatch):
    """A tiny 35B: random weights, any word may be copied."""
    monkeypatch.setattr(generation, "_default_lossless_block_drafter_family", lambda rt: True)
    rt = _build_widened_qwen4_runtime(tmp_path, seed=139, hc_count=4)
    rt.tokenizer = SimpleNamespace()
    rt.model.args.eos_token_id = VOCAB
    drafter = _make_drafter(
        "pairwise", seed=149, hidden_size=64, intermediate_size=128, num_heads=4, num_kv_heads=2, head_dim=16,
        num_target_layers=4, tap_layers=[0, 2], block_size=8, window=12, is_causal=True, candidates=4,
    )
    return rt, FastBlockDrafterRuntime(drafter, TargetHead(rt.model))


def _answer(rt, drafter_rt, sampler, words=160, seed=0, **more):
    return generate_block_draft(
        rt, [*PASSAGE, *PASSAGE, 9, *PASSAGE[:12]], drafter_rt=drafter_rt, sampler=sampler, max_tokens=words, seed=seed,
        stop_token_ids=frozenset(), verify_quiet=False, propose_quiet=False, **more,
    )


def test_at_temperature_zero_copying_changes_no_word(runtimes, monkeypatch):
    rt, drafter_rt = runtimes
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    plain = _answer(rt, drafter_rt, GREEDY)
    assert plain.extra["prompt_copy"] == {"context_copy_disabled_reason": "disabled"}
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    copied = _answer(rt, drafter_rt, GREEDY)
    seen = copied.extra["prompt_copy"]
    assert copied.tokens == plain.tokens
    # A model without training soon repeats itself, so there is plenty to copy.
    assert seen["context_copy_rounds"] > 3 and seen["context_copy_accepted_tokens"] > 20, seen
    assert sum(seen["context_copy_verify_rows"].values()) == seen["context_copy_rounds"]
    assert set(map(int, seen["context_copy_verify_rows"])) <= {4, 8}
    assert copied.rounds < plain.rounds


def test_a_chosen_seed_gives_the_same_answer_again(runtimes):
    rt, drafter_rt = runtimes
    sampler = Sampler(temperature=0.7, top_p=0.95, top_k=4)
    first, second = (_answer(rt, drafter_rt, sampler, seed=7, seed_explicit=True) for _ in range(2))
    assert first.tokens == second.tokens
    assert first.extra["prompt_copy"]["context_copy_probes"] == second.extra["prompt_copy"]["context_copy_probes"]


def test_an_answer_may_end_inside_a_copied_stretch(runtimes):
    rt, drafter_rt = runtimes
    whole = _answer(rt, drafter_rt, GREEDY)
    for words in range(90, 107):
        assert _answer(rt, drafter_rt, GREEDY, words=words).tokens == whole.tokens[:words]
