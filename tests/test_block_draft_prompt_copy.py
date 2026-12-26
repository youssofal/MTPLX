# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied rounds in the figures of a request: counted as the engine's, never as the draft head's."""

from types import SimpleNamespace

import pytest

from mtplx import _engine, block_draft, copied_text, generation
from mtplx.block_draft.serve_loop import _CopiedRounds, _copy_lane
from mtplx.sampling import SamplerConfig
from test_block_draft_memory_lease import _make_fake_bd_result, _make_stub_runtime


def _lane_after_copied_rounds(rounds=1):
    chat = list(range(100, 400))
    lane = _engine.CopyLane((4, 8), control=5000)
    lane.read(chat)
    lane.ordinary(3, 20.0)
    lane.ordinary(3, 20.0)
    for i in range(0, 40, 4):
        lane.propose(8)
        lane.wrote(chat[i : i + 4])
    for _ in range(rounds):
        draft = lane.propose(8)
        lane.wrote([*draft.tokens, chat[len(lane) - len(chat) + len(draft)]])
        lane.result(draft.rows, len(draft), 18.0)
    return lane, draft


def test_a_copied_round_is_shown_under_the_names_the_app_and_the_log_read():
    lane, draft = _lane_after_copied_rounds()
    seen = _CopiedRounds(native=1, full=1).stats(lane)
    assert seen["context_copy_active"] and seen["context_copy_rounds"] == seen["context_copy_native_rounds"] == 1
    assert seen["context_copy_drafted_tokens"] == seen["context_copy_accepted_tokens"] == len(draft)
    assert seen["context_copy_accepted_blocks"] == 1 and seen["context_copy_own_tokens"] == 0
    assert seen["context_copy_verify_rows"] == {str(draft.rows): 1}
    known = generation.GenerationStats.__dataclass_fields__
    assert set(seen) <= set(known), "a figure the request log would drop"


def test_copy_only_is_not_a_neural_replay(monkeypatch):
    lane, _ = _lane_after_copied_rounds()
    result = _make_fake_bd_result(20, tokens=[1, 2, 3, 4], extra={"prompt_copy": _CopiedRounds(native=1).stats(lane)})
    result.native_verify_rounds = 1
    result.eager_verify_rounds = 0
    monkeypatch.setattr(block_draft, "resolve_block_drafter_path", lambda p: "/fake/drafter")
    monkeypatch.setattr(block_draft, "load_or_cached_block_drafter", lambda *a: SimpleNamespace())
    monkeypatch.setattr(block_draft, "generate_block_draft", lambda *a, **kw: result)
    stats = generation._maybe_generate_block_draft(
        _make_stub_runtime(one_copy=False), list(range(20)), mode="mtp",
        sampler=SamplerConfig(temperature=0.0), max_tokens=32, seed=42, stop_token_ids=set(),
        token_callback=None, prefill_callback=None, vision_splice=None, smode_session=None,
        constraint=None, first_token_logprobs_top_k=None, speculation_mode="block-drafter",
    ).stats
    assert stats.context_copy_rounds == stats.verify_native_rounds == 1
    assert stats.native_rounds == stats.draft_total_rounds == 0
    assert stats.draft_native_pct is stats.native_round_pct is None
    assert stats.verify_native_pct == 100.0


def _qwen4(eos=248044):
    adapter = SimpleNamespace(text_model=SimpleNamespace(args=SimpleNamespace(eos_id=eos)))
    return SimpleNamespace(tokenizer=SimpleNamespace()), adapter


def test_without_the_engine_an_answer_says_why_it_does_not_copy(monkeypatch):
    from mtplx.block_draft import serve_loop

    monkeypatch.setattr(generation, "_default_lossless_block_drafter_family", lambda rt: True)
    monkeypatch.setattr(serve_loop._engine_runtime, "enabled", lambda: False)
    assert _copy_lane(*_qwen4(), [1, 2, 3], (8,), mode="lossless", steady=False) == (None, "native_engine_unavailable")


@pytest.mark.parametrize("why, switch, family, eos", [
    ("disabled", "0", True, 248044), ("model", "1", False, 248044), ("token_range", "1", True, None), (None, "1", True, 248044),
])
def test_a_lane_is_made_or_says_why_not(monkeypatch, why, switch, family, eos):
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", switch)
    monkeypatch.setattr(generation, "_default_lossless_block_drafter_family", lambda rt: family)
    rt, adapter = _qwen4(eos)
    lane, reason = _copy_lane(rt, adapter, [1, 2, 3], (4, 8), mode="lossless", steady=False)
    assert reason == why and (lane is None) == (why is not None)


def test_the_next_answer_starts_with_the_prices_of_the_last_and_a_chosen_seed_never_does():
    rt, _ = _qwen4()
    lane, _draft = _lane_after_copied_rounds(2)
    copied_text.remember(rt, lane, "lossless")
    known = lane.stats()["costs_ms"]
    assert copied_text.lane(rt, [1, 2], (4, 8), control=5000, mode="lossless").stats()["costs_ms"] == pytest.approx(known)
    assert copied_text.lane(rt, [1, 2], (4, 8), control=5000, mode="s-mode").stats()["costs_ms"] == {}
    assert copied_text.lane(rt, [1, 2], (4, 8), control=5000, mode="lossless", steady=True).stats()["costs_ms"] == {}


def test_a_saved_chat_keeps_the_index_and_takes_it_along_when_it_goes():
    import gc

    rt, _ = _qwen4()
    chat = [100 + i * 7 % 4000 for i in range(3 * 2048 + 50)]
    before = _engine.copy_blocks()
    assert copied_text.index_of(rt, chat) is None  # nothing stands yet, and nothing is made for it
    lane = copied_text.lane(rt, chat, (4, 8), control=5000)
    kept = copied_text.index_of(rt, chat)
    assert len(kept) == 3 * 2048
    del lane
    gc.collect()
    assert _engine.copy_blocks() - before == 3
    del kept
    gc.collect()
    assert _engine.copy_blocks() == before


def test_a_chat_with_a_picture_is_saved_while_another_chat_holds_an_index():
    """The bank calls a picture's rows by numbers of 62 bits. The index refused them, and the chat was not saved at all."""

    from mtplx.token_ids import as_token_tuple

    rt, _ = _qwen4()
    chat = [100 + i * 7 % 4000 for i in range(2 * 2048 + 50)]
    lane = copied_text.lane(rt, chat, (4, 8), control=5000)
    picture = [1 << 62 | row for row in range(300)]
    for ids in ([*chat, *picture, *chat], as_token_tuple([*chat, *picture, *chat])):
        assert len(copied_text.index_of(rt, ids)) == 2 * 2048
    assert copied_text.index_of(rt, [*chat[:40], *picture, *chat]) is None
    del lane
