"""The beginning that agents share is handed from the first to the others in a copy. That copy goes when they have
it: on the 35B each kind of agent left 0.2 to 0.5 GB behind until memory was critical (26 December 2026)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from test_chat_rows_held_once import RATIO, _attention, _on_the_processor  # noqa: F401

from mtplx.batching.cow_prefix import CowPrefixStore, PrefixIdentityKey
from mtplx.batching.v3_scheduler import V3ServerSchedulerAdapter
from mtplx.memory_plan import ModelMemoryProfile
from mtplx.models.qwen4_exp import BatchedQSACache, PagedBatchedQSACache, QSACache, pack_qsa_cow_pages
from mtplx.server.openai import _Qwen4BatchedExecutionDriver
from mtplx.session_bank import HistoryRows

BEGINNING = [3 + at % 700 for at in range(1024)]
OWN = [[*BEGINNING, *(1000 + 7 * name + at for at in range(300))] for name in range(3)]


def _identity(text="a system prompt"):
    return PrefixIdentityKey(token_prefix_hash=text, execution_profile_digest="lossless", prefix_tokens=len(BEGINNING))


def _numbers(checkpoint):
    return checkpoint.checkpoint_id, [page.physical_page_id for page in checkpoint.pages]


def _same_rows(chat, tokens):
    return all(mx.array_equal(ours, theirs).item() for ours, theirs in zip(chat.state, _attention(tokens).state))


def test_a_beginning_goes_with_the_last_agent_that_started_from_it():
    store = CowPrefixStore(max_bytes=0)
    rows = [np.zeros(8, np.float32) for _ in range(4)]
    first = store.publish(_identity(), rows)
    leases = [store.acquire_lease_for_checkpoint(first, slot_id=slot) for slot in range(3)]
    for lease in leases:
        assert store.stats()["checkpoints"] == 1
        lease.release()
    assert store.stats()["checkpoints"] == store.stats()["total_bytes"] == 0 and store.lookup(_identity()) is None


def test_the_same_beginning_comes_back_under_its_numbers():
    store, rows = CowPrefixStore(max_bytes=0), [np.zeros(8, np.float32) for _ in range(4)]
    seen = []
    for text, aux in (("one", {}), ("one", {}), ("two", {}), ("one", {"mtp_position_base": 512}), ("one", {}), ("two", {})):
        checkpoint = store.publish(_identity(text), rows, aux_snapshot=aux)
        seen.append(_numbers(checkpoint))
        store.acquire_lease_for_checkpoint(checkpoint, slot_id=1).release()
    one, again, two, shifted, third, second = seen
    assert one == again == third and two == second and shifted not in (one, two)
    pages = [page for numbers in (one, two, shifted) for page in numbers[1]]
    assert len(set(pages)) == len(pages) and store.allocate_private_page_id() not in pages


def test_the_server_keeps_no_beginning_that_nobody_reads():
    profile = ModelMemoryProfile(model_weights_bytes=8 << 30, kv_bytes_per_token_override=24_576)
    adapter = V3ServerSchedulerAdapter.from_memory_plan(ram_gb=128, model_profile=profile, context_len=8192, hooks=object())
    assert adapter.cow_store.max_bytes == 0


@pytest.mark.parametrize("how", ["in its pages", "with its rows", "from a plain group"])
def test_a_group_and_the_chats_that_leave_it_keep_the_names_of_shared_pages(how):
    copy = pack_qsa_cow_pages(_attention(BEGINNING), checkpoint_id=1, prefix_tokens=len(BEGINNING))
    chats = [_attention(tokens) for tokens in OWN]
    for chat in chats:
        chat._cow_prefix_pages = copy
    plain = BatchedQSACache.from_single_caches(chats[:2]) if how == "from a plain group" else None
    if plain is not None:
        assert not any(page.nbytes for slot in range(2) for page in plain.extract_slot(slot)._cow_prefix_pages)
    group = PagedBatchedQSACache.from_single_caches(chats[2:] if plain else chats, existing=plain)
    for _ in range(2):  # they leave, and meet again in a group with pages of its own
        shared = {tuple(pages[: len(copy)]) for pages in group._slot_pages}
        assert len(shared) == 1 and not any(page.nbytes for page in group._shared_key_to_page.values())
        left = [group.extract_slot(slot, parked=how == "in its pages") for slot in range(len(OWN))]
        for chat, tokens in zip(left, OWN):
            assert [page.key for page in chat._cow_prefix_pages] == [page.key for page in copy]
            assert not any(page.nbytes for page in chat._cow_prefix_pages)
            assert not chat.compact_to_parked_tail() and _same_rows(chat, tokens)
        group = PagedBatchedQSACache.from_single_caches(left)
    assert int(copy[0].pooled.shape[0]) == copy[0].page_size // RATIO


def test_agents_that_go_on_from_a_saved_chat_share_its_pages():
    group = PagedBatchedQSACache.from_single_caches([_attention(OWN[0]), _attention([5] * 600)])
    saved = group.extract_slot(0, parked=True)
    group = group.drop_slots([1])
    for name in (1, 2):  # one after the other: each goes on from the saved chat's first 1,024 tokens, or its brother's
        loan = saved.lend()
        loan.trim(len(OWN[0]) - len(BEGINNING))
        restored = QSACache(RATIO)
        restored.state = loan
        assert _same_rows(restored, BEGINNING)  # reading brings them home, and it reads its own words behind them
        agent = _attention(OWN[name])
        agent._cow_prefix_pages = restored._cow_prefix_pages
        del loan, restored
        group = PagedBatchedQSACache.from_single_caches([agent], existing=group)
        assert group._slot_pages[-1][:4] == list(saved._pids[:4]) and group._slot_pages[-1][4] not in saved._pids
        assert _same_rows(group.extract_slot(group.batch_size - 1), OWN[name])
    # One of them goes back into the common part and writes there: it gets a page of its own, nobody else sees it.
    page = group._ensure_writable_page(1, 3)
    group.k_pages[page] = mx.zeros_like(group.k_pages[page])
    assert page not in saved._pids and _same_rows(group.extract_slot(2), OWN[2]) and _same_rows(saved, OWN[0])


class _Saved:
    """What the driver asks of a saved chat that is not in a group's pages."""

    live_ref_only = False

    def __init__(self):
        self.rows = HistoryRows(0)


def test_the_names_of_pages_go_from_chat_to_chat():
    name = _Qwen4BatchedExecutionDriver._name_pages_of
    first, agents, saved = _attention(OWN[0]), [], _Saved()
    name(saved, [first, object()])  # it is saved before it joins
    for tokens in OWN[1:]:  # each goes on from the chat its neighbour has just saved
        restored = _attention(BEGINNING + [5] * 100)
        name(saved, [restored, object()])
        assert not any(page.nbytes for page in restored._cow_prefix_pages)
        agent, saved = _attention(tokens), _Saved()
        agent._cow_prefix_pages = restored._cow_prefix_pages
        name(saved, [agent, object()])
        agents.append(agent)
    assert [len(chat._cow_prefix_pages) for chat in (first, *agents)] == [5, 5, 5]
    group = PagedBatchedQSACache.from_single_caches([first, *agents])
    assert len({tuple(pages[:4]) for pages in group._slot_pages}) == 1  # the beginning once, then each its own words
    assert len({pid for pages in group._slot_pages for pid in pages}) == 4 + 2 * len(OWN)
    assert all(_same_rows(group.extract_slot(slot), tokens) for slot, tokens in enumerate(OWN))
    # A shorter reader takes the first names and leaves the saved chat all of its own.
    short = _attention(OWN[2][:600])
    name(saved, [short, object()])
    assert len(short._cow_prefix_pages) == 2 and len(saved.rows.names[0]) == 5


def test_a_round_does_not_walk_over_the_names():
    chat = _attention(OWN[0])  # 1,324 tokens, five whole pages
    _Qwen4BatchedExecutionDriver._name_pages_of(_Saved(), [chat])
    group = BatchedQSACache.from_single_caches([chat])
    group._valid_slot_cow_pages = None  # who asks for all of them fails
    group.trim_slots([4])  # every round takes back the words that were not accepted
    assert len(group._slot_cow_prefix_pages[0]) == 5
    del group._valid_slot_cow_pages
    group.trim_slots([100])
    assert len(group._slot_cow_prefix_pages[0]) == 4 and int(group.offsets[0]) == 1220


def test_the_memory_guard_counts_the_copies_that_were_handed_over_and_nothing_else():
    count, name = _Qwen4BatchedExecutionDriver._dense_cow_rows_for_cache, _Qwen4BatchedExecutionDriver._name_pages_of
    follower, saved = _attention(OWN[0]), _Saved()
    follower._cow_prefix_pages = pack_qsa_cow_pages(_attention(BEGINNING), checkpoint_id=1, prefix_tokens=len(BEGINNING))
    name(saved, [follower])  # its prompt is saved: the fifth page has a name, the first four came in the copy
    assert len(follower._cow_prefix_pages) == 5 and count([follower]) == len(BEGINNING)
    plain = BatchedQSACache.from_single_caches([follower])
    assert count([plain.extract_slot(0)]) == len(BEGINNING)
    reader = _attention(OWN[0])
    name(saved, [reader])  # it goes on from the saved chat: its rows are its own and priced as such
    assert [page.key for page in reader._cow_prefix_pages] == [page.key for page in follower._cow_prefix_pages]
    assert count([reader]) == 0
