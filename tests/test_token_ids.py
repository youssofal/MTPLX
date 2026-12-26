"""TokenTuple: convert a prompt's ids once, recognise them afterwards."""

from __future__ import annotations

import pytest

from mtplx.engine_session import EngineSession, EngineSessionManager, token_hash_short
from mtplx.token_ids import (
    TokenList, TokenTuple, as_token_list, as_token_tuple, kept_token_array, token_array, token_id_bytes,
)
from mtplx.token_prefix import common_prefix_len


def test_token_tuple_fast_path():
    plain = tuple(range(1000))
    first = as_token_tuple(plain)
    assert type(first) is TokenTuple and first == plain and hash(first) == hash(plain)
    assert as_token_tuple(first) is first
    assert as_token_tuple([1, 2, 3]) == (1, 2, 3)
    assert type(as_token_tuple(iter([1, 2]))) is TokenTuple
    np = pytest.importorskip("numpy")
    converted = as_token_tuple(np.arange(5))
    assert all(type(t) is int for t in converted)


def test_id_bytes_are_the_same_whatever_holds_the_ids():
    ids = [0, 1, 255, 151_643, 2**31, -1, 2**62]
    expected = b"".join(i.to_bytes(8, "little", signed=True) for i in ids)
    np = pytest.importorskip("numpy")
    for held in (ids, tuple(ids), as_token_tuple(ids), iter(ids), np.array(ids, dtype=np.int64)):
        assert token_id_bytes(held) == expected
    with pytest.raises(OverflowError):
        token_id_bytes([2**63])


def test_a_session_knows_the_hash_of_what_it_committed():
    session = EngineSession("s")
    assert session.committed_hash() == token_hash_short(())
    session.commit(prompt_ids=list(range(2_000)), generated_ids=[7, 8], finish_reason="stop")
    assert session.committed_hash() == token_hash_short(session.committed_token_ids)
    # A stream whose commit has not recorded its boundary yet is hashed.
    session.committed_token_ids = as_token_tuple(range(3_000))
    assert session.committed_hash() == token_hash_short(range(3_000))


def test_an_anonymous_chat_is_described_by_the_session_it_joins():
    sessions = EngineSessionManager()
    stream = list(range(10_000))
    for sid, held in (("mine", stream), ("other", stream[:5_000] + [9] * 6_000)):
        sessions.get_or_create(sid).commit(prompt_ids=held, generated_ids=[], finish_reason="stop")
    diagnostic: dict = {}
    # The next turn extends "mine" exactly.
    assert sessions.resolve_session_id(prompt_ids=stream + [1, 2], diagnostic_out=diagnostic) == ("mine", "longest_prefix")
    assert (diagnostic["best_session_id"], diagnostic["matched_prefix_len"]) == ("mine", 10_000)
    assert diagnostic["best_token_hash"] == token_hash_short(stream)
    # A client that rewrote the end of its history still joins it.
    edited = stream[:9_000] + [3] * 1_500
    assert sessions.resolve_session_id(prompt_ids=edited, diagnostic_out=diagnostic) == ("mine", "common_prefix_reuse")
    assert (diagnostic["best_session_id"], diagnostic["matched_prefix_len"]) == ("mine", 9_000)
    assert diagnostic["best_prefix_len"] == 10_000 and diagnostic["best_token_hash"] == token_hash_short(stream)


def test_only_an_encoders_own_list_is_copied_unconverted():
    np = pytest.importorskip("numpy")
    marked = TokenList([1, 2, 3])
    assert as_token_tuple(marked) == (1, 2, 3) and type(as_token_tuple(marked)) is TokenTuple
    for held in (marked, as_token_tuple(marked), [1, 2, 3], np.array([1, 2, 3]), iter([1, 2, 3])):
        copy = as_token_list(held)
        assert type(copy) is TokenList and copy == [1, 2, 3] and copy is not held
        assert all(type(t) is int for t in copy)
    # The mark does not survive what may bring other values in.
    for derived in (marked + [np.int64(4)], marked[:2], [*marked, np.int64(4)], list(marked)):
        assert type(derived) is list
        assert all(type(t) is int for t in as_token_tuple(derived))


def test_a_token_tuple_becomes_numbers_once():
    ids = as_token_tuple([0, 151_643, -1, 2**62])
    assert kept_token_array(ids) is None
    numbers = token_array(ids)
    assert numbers.typecode == "q" and numbers.tolist() == list(ids)
    assert token_array(ids) is numbers and kept_token_array(ids) is numbers
    # The tuple is still the plain tuple to everybody else.
    assert ids == tuple(ids) and hash(ids) == hash(tuple(ids)) and type(ids[1:]) is tuple
    # A list may change, so it keeps none.
    held = TokenList([1, 2])
    assert token_array(held).tolist() == [1, 2] and kept_token_array(held) is None


def test_a_prompt_matches_a_stored_conversation_the_same_in_numbers():
    stored = list(range(9_000))
    for prompt in (stored + [1, 2], stored[:5_000] + [-7] + stored[5_001:], [3], stored[:4_000], [], [9] + stored):
        expected = common_prefix_len(prompt, stored)
        entry, asked = as_token_tuple(stored), as_token_tuple(prompt)
        assert common_prefix_len(asked, entry) == expected
        token_array(entry)
        assert common_prefix_len(asked, entry) == common_prefix_len(entry, asked) == expected
