"""A chat that ends goes into the store with the points its client can go back to, on a tight Mac too.

While an answer runs, its rows lower what the store may hold. When the chat went into the store those rows were asked to
fit below a limit that had just been lowered by them, so every point but one was thrown away. Two Codex chats on a 16 GB Mac
read 26,000 tokens again in every turn, three OpenCodes on 48 GB 16,500 each (29 December 2026).
"""

from types import SimpleNamespace

import pytest
from test_chat_rows_held_once import Agents, _on_the_processor  # noqa: F401

from mtplx.checkpoint_anchors import record_nbytes
from mtplx.server import openai as server


def _points(entry):
    return [int(record[0]) for record in entry.gdn_boundaries]


@pytest.fixture
def chat():
    """What a chat of three turns holds where there is room for everything."""

    agents = Agents()
    tokens = agents.turns(3)[-1]
    entry = agents.held()[-1]
    assert entry.live_ref_only and len(_points(entry)) > 1
    return SimpleNamespace(
        tokens=tokens, checkpoints=agents.checkpoints, points=_points(entry), rows=int(entry.lease_pinned_nbytes), whole=int(entry.whole_nbytes)
    )


def _ends(chat, room):
    """The chat's answer ends on a Mac with ``room`` for chats, at work and saved ones together."""

    agents = Agents()
    agents.checkpoints = chat.checkpoints
    agents.bank.dynamic_ceiling_fn = lambda: max(1, room - (0 if tuple(chat.tokens) in agents.bank._entries else chat.rows))
    return agents.put(chat.tokens, lease=True, prompt_len=chat.points[-1])


def test_a_chat_that_fits_keeps_every_point(chat):
    assert _points(_ends(chat, chat.whole)) == chat.points


def test_of_points_that_do_not_fit_beside_the_rows_those_behind_another_go_first(chat):
    """The closest first, and never the end of the chat; losing one costs its client the few tokens between the two."""

    assert chat.points == [600, 634, 668]
    for gone, kept in ((1, [600, 668]), (2, [668])):
        assert _points(_ends(chat, chat.whole - gone * record_nbytes(chat.checkpoints[0]))) == kept


@pytest.mark.parametrize("saved", [0, 30])
def test_a_group_leaves_room_for_the_points_of_a_chat_under_way(saved):
    """100 bytes for chats: 40 are the rows of this one, 10 those of another answer, ``saved`` are in the store."""

    at_work = SimpleNamespace(nbytes=40)
    bank = SimpleNamespace(max_bytes=100, total_nbytes=saved, per_session_max_bytes=100)
    bank.effective_max_bytes = lambda: 100 - 40 - 10
    driver = SimpleNamespace(
        _slot_single_caches={7: [at_work]}, _slot_single_mtp_caches={}, _queued_final_checkpoints={},
        _pending_retries={8: SimpleNamespace(bank=bank, entry_bytes=10)},
    )
    budget = server._Qwen4BatchedExecutionDriver._checkpoint_budget
    assert budget(driver, SimpleNamespace(slot_id=7), bank, 0, 1000) == 100 - 40 - 10 - saved
