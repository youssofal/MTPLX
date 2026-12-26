"""An answer is kept up to its last word, which the chat's next turn reads with its own prompt.

Every way back into such a chat gives the answer that a fresh read of the same prompt gives: the next
turn, the same prompt again, one that ends at or inside the answer, an older one, a side question, for
answers of 1 to 30 words written by the block drafter and word by word in turns.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import generation
from mtplx.sampling import SamplerConfig
from mtplx.server import openai
from mtplx.session_bank import SessionBank
from mtplx.thinking_guard import ThinkingGuardConfig
from tests.test_next_prompt_edge import (  # noqa: F401  (fixtures)
    END, NEWLINE, OPEN_ANSWER, START, SYSTEM, THINK, TOOL, USER, _chat_markers, _message, _words, chat,
)


@pytest.fixture(autouse=True)
def _runs_on_the_processor(monkeypatch):
    """The gate's own plain form, for both sides of every comparison (the kernel only rounds like the GPU's compiled step)."""
    from mtplx import row_stable_verify

    monkeypatch.setattr(row_stable_verify, "precise_attention_gate", lambda out, gate: out * mx.sigmoid(gate))


def ask(chat, prompt, *, session, out, lane=None, bank=True, stops=(), guard=None):
    lane = lane or chat.lane
    shared = dict(
        max_tokens=out, sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0), seed=0,
        stop_token_ids=set(stops), token_callback=None, session_bank=chat.bank if bank else None,
        session_id=session, session_restore_mode="reference", capture_final_state=bank,
        commit_prompt_state_to_bank=bank,
    )
    if lane == "block":
        result = generation._maybe_generate_block_draft(
            chat.runtime, list(prompt), mode="mtp", prefill_callback=None, vision_splice=None, smode_session=None,
            constraint=None, first_token_logprobs_top_k=None, speculation_mode="block-drafter",
            stable_prefix_len=None, thinking_guard=guard, **shared,
        )
        assert result is not None
    else:
        result = generation.generate_ar(
            chat.runtime, list(prompt), trace_metadata={"stable_prefix_len": None},
            **({"thinking_guard": guard} if guard is not None else {}), **shared,
        )
    entry = None
    if bank:
        final = result.final_state
        assert final is not None, "the answer's state was not handed over"
        tokens = [*prompt, *result.tokens]
        values = openai._generation_final_bank_values(
            SimpleNamespace(runtime=chat.runtime), final, prompt_ids=list(prompt), final_token_ids=tokens)
        kept = len(values["token_ids"])
        assert kept == len(tokens) - int(final.unread_tail_tokens or 0)
        entry = chat.bank.put(
            runtime=chat.runtime, **values, session_id=session, keep_live_ref=True, mtp_history_policy="cycle",
            snapshot_epoch=kept, hidden_variant=generation._resolve_runtime_base_hidden_variant(chat.runtime, None))
        assert entry is not None
    return list(result.tokens), int(result.stats.cached_tokens or 0), entry


def first_history(salt):
    return _message(SYSTEM, _words(80, salt)) + _message(USER, _words(60, salt + 1))


@pytest.mark.parametrize("seed", range(3))
def test_every_way_back_gives_the_cold_answer(chat, seed):
    if chat.lane != "block":
        return  # the lane that writes word by word takes its turns inside
    rng = random.Random(seed)
    prompt = first_history(seed) + OPEN_ANSWER
    answer: list[int] = []
    old = [prompt]
    seen = []
    for step in range(10):
        kind = rng.choice(["next", "next", "next", "again", "at_kept", "at_end", "inside", "back", "side"]) if step else "first"
        session = "main"
        if kind == "next":
            result = [END, NEWLINE, START, USER, NEWLINE, TOOL, *_words(rng.randint(1, 40), 30 + step), END, NEWLINE]
            ask_for = prompt + answer + result + OPEN_ANSWER
        elif kind == "at_kept":
            ask_for = prompt + answer[:-1]
        elif kind == "at_end":
            ask_for = prompt + answer
        elif kind == "inside":
            ask_for = prompt + answer[: max(0, len(answer) - rng.randint(2, 6))]
        elif kind == "back":
            ask_for = rng.choice(old)
        elif kind == "side":
            ask_for = prompt[: -len(OPEN_ANSWER)] + _message(USER, _words(9, 70 + step)) + OPEN_ANSWER
            session = f"side-{step}"
        else:
            ask_for = prompt
        out = rng.choice([1, 1, 2, 3, 5, 9, 17, 30])
        stops = () if rng.random() < 0.5 else tuple(rng.sample(range(2, 48), 6))
        lane = "block" if rng.random() < 0.8 else "autoregressive"
        cold, _, _ = ask(chat, ask_for, session=None, out=out, lane="block", bank=False, stops=stops)
        got, cached, entry = ask(chat, ask_for, session=session, out=out, lane=lane, stops=stops)
        seen.append((kind, lane, out, len(got), len(ask_for), cached))
        assert got == cold, (seed, seen)
        if session == "main":
            prompt, answer = list(ask_for), got
            old.append(prompt)


def test_one_word_answer_then_the_chat_goes_on(chat):
    prompt = first_history(3) + OPEN_ANSWER
    for turn in range(4):
        one, _, entry = ask(chat, prompt, session="main", out=1)
        assert len(one) == 1
        if chat.lane == "block":
            assert entry.prefix_len == len(prompt)
        again, _, _ = ask(chat, prompt, session="main", out=7)
        assert again == ask(chat, prompt, session=None, out=7, bank=False)[0]
        prompt = prompt + again + [END, NEWLINE] + _message(USER, _words(12, 40 + turn)) + OPEN_ANSWER


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_a_forced_end_of_thinking_keeps_no_scores_of_another_place(chat, budget):
    """It writes word by word and counts no round. The prompt's own scores were then kept for a state
    many words further on, and a prompt that ends exactly there was answered from them."""
    if chat.lane != "block":
        return  # it reads every word it writes, the forced ones too
    guard = ThinkingGuardConfig(
        enabled=True, think_open_token=THINK, think_close_token=49, budget_tokens=budget,
        forced_close_ids=(11, 12, 13, 49), starts_in_think=True, reentry_ban_tokens=64)
    prompt = first_history(9) + OPEN_ANSWER
    answer, _, entry = ask(chat, prompt, session="main", out=20, guard=guard)
    after = prompt + answer[:-1]
    assert list(entry.token_ids) == after
    right = ask(chat, after, session=None, out=6, bank=False)[0]
    assert ask(chat, after, session="main", out=6)[0] == right
