"""A prompt sent again word for word is never read in full while a checkpoint of it is held.

Regenerate, or one turn back and the same message again. Beside other agents a
prompt leaves its checkpoint at its own end, where the recurrent state has read
the last token already; only the newest prompt's end keeps logits to start an
answer from. The restore asked that one checkpoint, found no logits and read
the prompt from its first token: 28,000 of 28,000 (23 December 2026).

Processor only: the real bank and the real restore over the 35B's attention
cache, with a model that writes down the tokens it is given.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from mtplx import generation
from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.models.qwen4_exp import QSACache
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.session_bank import SessionBank
from test_chat_rows_held_once import RATIO, _attention, _on_the_processor, _recurrent, _spells  # noqa: F401


class _Reader:
    """Writes one row per token it reads and counts them."""

    def __init__(self, prompt):
        self.prompt, self.read = prompt, 0

    def make_cache(self):
        return [QSACache(RATIO), ArraysCache(size=2)]

    def make_mtp_cache(self):
        return [QSACache(RATIO)]

    def __call__(self, ids, *, cache=None, return_hidden=False, emit_logits=True, logits_keep=None, **_):
        count = int(ids.shape[1])
        so_far = self.prompt[: int(cache[0].offset) + count]
        self.read += count
        cache[0].state = _attention(so_far).state
        cache[1][0], cache[1][1] = _recurrent(so_far)[0], _recurrent(so_far)[1]
        hidden = mx.zeros((1, count, 4))
        keep = count if logits_keep is None else min(count, max(1, int(logits_keep)))
        logits = mx.full((1, keep, 4), float(len(so_far))) if emit_logits else None
        return (logits, hidden) if return_hidden else logits


def _chat(turns=4, start=900):
    """The prompts of a chat that ran beside other agents, and its whole text."""

    tokens, prompts = [1 + i % 700 for i in range(start)], []
    for turn in range(turns):
        prompts.append(list(tokens))
        tokens = tokens + [100 + turn] * 130 + [300 + turn] * 210
    return prompts, tokens


def _bank(prompts, tokens, *, logits_at):
    model = _Reader(tokens)
    rt = MTPLXRuntime(
        model=model, tokenizer=SimpleNamespace(decode=lambda ids, **_: ""), model_path=Path("models/rows"),
        mtp_enabled=True, contract=MTPContract(),
    )
    bank = SessionBank(max_entries=16, max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    cache = [_attention(tokens), _recurrent(tokens)]
    ends = [(len(p), snapshot_untrimmable_cache([_attention(p), _recurrent(p)]), mx.ones((1, 1, 4))) for p in prompts]
    entry = bank.put(
        runtime=rt, token_ids=tokens, cache=cache, logits=mx.zeros((1, 4)), hidden=mx.ones((1, 1, 4)),
        hidden_variant=generation._resolve_runtime_base_hidden_variant(rt, None), mtp_history_policy="cycle",
        session_id="chat", snapshot_epoch=len(tokens), gdn_boundaries=ends,
        boundary_logits=(logits_at, mx.full((1, 4), float(logits_at))),
    )
    assert entry is not None and [int(record[0]) for record in entry.gdn_boundaries] == [len(p) for p in prompts]
    return rt, model, bank


def _ask(rt, bank, prompt):
    return generation.restore_or_prefill_prompt_state(
        rt, list(prompt), session_bank=bank, session_id="chat", store_prefix_snapshot=False
    )


@pytest.mark.parametrize("back", [1, 2])
def test_a_repeated_prompt_reads_one_turn_and_not_the_chat(back):
    prompts, tokens = _chat()
    rt, model, bank = _bank(prompts, tokens, logits_at=len(prompts[-1]))
    prompt, below = prompts[-1 - back], prompts[-2 - back]
    plan = bank.restore_plan(prompt, model_path=str(rt.model_path), mtp_enabled=True)
    assert plan["reuse_tokens"] == len(below)  # what the memory check counts is what is read
    state = _ask(rt, bank, prompt)
    assert state.cached_tokens == len(below)
    assert model.read == len(prompt) - len(below)
    assert _spells(state.trunk_cache, None, prompt)


def test_the_prompt_whose_logits_are_held_still_reads_nothing():
    prompts, tokens = _chat()
    rt, model, bank = _bank(prompts, tokens, logits_at=len(prompts[-1]))
    state = _ask(rt, bank, prompts[-1])
    assert state.cached_tokens == len(prompts[-1]) and model.read == 0
    assert _spells(state.trunk_cache, None, prompts[-1])
