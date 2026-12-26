"""A request that starts from the beginning of a long chat takes that beginning, not the chat.

A subagent shares its main chat's first few thousand tokens, a compacted chat keeps its own. The dense models hold a
chat as views of its rows beside its live cache, and the first write of such a request copied every row: 6 GB beside a
100,000 token chat of a 27B, where the shared part is 0.6. The draft head's history went the same way. A subagent that
ran alone also took the live cache away from the chat. (Chats kept as a lease: tests/test_one_copy_conversation.py.)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from mtplx.cache_state import snapshot_cache
from mtplx.session_bank import SessionBank

CHAT, SHARED = 8192, 512
RUNTIME = SimpleNamespace(
    model_path=Path("models/example"), mtp_enabled=True, make_cache=lambda: [KVCache()], make_mtp_cache=lambda: [KVCache()]
)


def _write(cache: list[KVCache], tokens: int, seed: int) -> None:
    mx.random.seed(seed)
    rows = mx.random.normal((1, 2, tokens, 16)).astype(mx.bfloat16)
    cache[0].update_and_fetch(rows, rows + 1)
    mx.eval(cache[0].keys, cache[0].values)


def _bits(rows: mx.array) -> np.ndarray:
    return np.array(rows.view(mx.uint16))


@pytest.fixture
def chat():
    bank = SessionBank(max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    live, draft = [KVCache()], [KVCache()]
    _write(live, CHAT, seed=1)
    _write(draft, CHAT - 1, seed=3)
    entry = bank.put(
        runtime=RUNTIME, token_ids=list(range(CHAT)), cache=live, logits=mx.zeros((1, 16)), hidden=None,
        keep_live_ref=True, session_id="main", mtp_history_snapshot=snapshot_cache(draft),
    )
    assert not entry.live_ref_only and entry.cache_ref is live
    rows, history = _bits(live[0].keys[..., :CHAT, :]), _bits(draft[0].keys[..., : CHAT - 1, :])
    return SimpleNamespace(bank=bank, live=live, entry=entry, rows=rows, history=history)


def _borrow(chat, tokens: int, mode: str, session: str):
    served = chat.bank.restore_entry_prefix_cache(RUNTIME, chat.entry, tokens, mode=mode, session_id=session)
    assert served is not None
    return served[0], served[1], served[2]


def _spells(cache: list[KVCache], rows: np.ndarray) -> bool:
    return np.array_equal(_bits(cache[0].keys[..., : cache[0].offset, :]), rows[..., : cache[0].offset, :])


@pytest.mark.parametrize("mode", ["reference", "clone"], ids=["alone", "in a group"])
def test_a_helper_takes_the_rows_it_shares_and_the_chat_keeps_its_live_cache(chat, mode):
    helper, draft, served = _borrow(chat, SHARED, mode, "helper")
    assert served == "clone" and helper is not chat.live
    assert _spells(helper, chat.rows) and _spells(draft, chat.history)
    for cache in (helper, draft):
        assert SHARED - 1 <= cache[0].offset <= SHARED
        _write(cache, 64, seed=2)
        assert cache[0].keys.shape[2] <= 2 * SHARED and cache[0].values.shape[2] <= 2 * SHARED
    # The chat's next turn goes on in its own live cache, with every row it had.
    own, draft, served = _borrow(chat, CHAT, "reference", "main")
    assert served == "reference_lease" and own is chat.live
    assert _spells(own, chat.rows) and _spells(draft, chat.history)
    assert own[0].offset >= CHAT - 1 and draft[0].offset >= CHAT - 2


def test_a_compacted_chat_takes_the_rows_it_keeps(chat):
    """The chat comes back under its own name with its first tokens and a summary."""

    cache, draft, served = _borrow(chat, SHARED, "reference", "main")
    assert served == "reference_lease" and cache is chat.live
    for layer, rows in ((cache, chat.rows), (draft, chat.history)):
        assert _spells(layer, rows)
        _write(layer, 64, seed=2)
        assert layer[0].keys.shape[2] <= 2 * SHARED and layer[0].values.shape[2] <= 2 * SHARED
    # The long chat is still there for whoever goes on from it.
    whole, draft, _ = _borrow(chat, CHAT, "clone", "main")
    assert _spells(whole, chat.rows) and _spells(draft, chat.history)


def test_a_request_that_goes_on_from_the_end_of_the_chat_takes_it_as_before(chat):
    """A client that names every request anew: this is the chat's next turn, whatever it is called."""

    room = chat.live[0].keys.shape[2]
    cache, _, served = _borrow(chat, CHAT - 200, "reference", "another name")
    assert served == "reference_lease" and cache is chat.live and cache[0].keys.shape[2] == room
