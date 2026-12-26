"""CPU regression for the stream's deferred commit of a short Qwen4 V3 turn."""

import gc
import time
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Lock
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from mtplx.checkpoint_anchors import record_nbytes
from mtplx.engine_session import EngineSessionManager
from mtplx.models import qwen4_exp as q4
from mtplx.models.qwen4_exp import ArraysCache, HeldQSACache, QSACache
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank, _live_cache_nbytes
from test_qwen4_vision_concurrency import _images


class _Rows:
    """Track target, recurrent and shifted draft positions without a model."""

    def __init__(self):
        self.calls = []
        self.model = SimpleNamespace(embed_tokens=lambda ids: ids[..., None].astype(mx.bfloat16))
        self.mtp = SimpleNamespace(fuse_and_run_history=self.history)

    def make_cache(self):
        return [QSACache(4), ArraysCache(size=2)]

    def make_mtp_cache(self):
        return [QSACache(4)]

    def history(self, hidden, embeddings, cache):
        assert hidden.shape == embeddings.shape
        kv = cache[0].kv
        kv.update_and_fetch(hidden[:, None], embeddings[:, None])

    def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
        return read_in_one_go(self, x, cache, input_embeddings)

    def __call__(self, x, cache, input_embeddings=None):
        self.calls.append(x.shape[1])
        rows = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
        self.model._last_widened = rows
        self.history(rows, rows, cache)
        cache[1][0] = mx.array([[cache[0].offset]])
        cache[1][1] = mx.full((1, 1, 2, 2), float(cache[0].offset))
        return (mx.arange(8) == x[..., None]).astype(mx.float32)


@contextmanager
def _stream(*, image=False, budget=None):
    with mx.stream(mx.cpu):
        model = _Rows()
        bank = SessionBank(
            checkpoint_budget_bytes=budget,
            execution_profile_digest="epd-qwen4-batch-retry",
            kv_layout="token_major",
            compute_mode="smode_std",
        )
        state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, model_path="qwen4", mtp_enabled=True,
                                    qwen4_fixed_m4_compiled_verify=True),
            args=SimpleNamespace(preserve_thinking="on"), lock=Lock(),
            template_hash="template", draft_head_identity="head", sessions=EngineSessionManager(bank=bank),
        )
        driver = server._Qwen4BatchedExecutionDriver(state, model, model)
        config = V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=1 << 30)
        sched = V3ContinuousScheduler(config=config, hooks=None)
        state.v3_scheduler = SimpleNamespace(scheduler=sched)
        ids = [1] * 229 + ([99] * 4 if image else [4] * 4) + [2]
        splice = _images(ids, (42,)) if image else None

        def prefill(sid, prompt, vision=splice, policy="policy", owner="owner"):
            publish = server._commit_prompt_prefix_for_request(state, prompt_ids=prompt, tools_active=False)
            assert publish is False
            slot = sched.submit(V3RequestSpec(
                request_id=str(sid), prompt_ids=prompt, max_tokens=4, has_image_history=bool(vision),
                metadata={"session_id": owner, "generation_kwargs": {
                    "session_bank": bank, "commit_prompt_prefix_to_bank": publish,
                    "commit_final_state_to_bank": False, "session_keep_live_ref": True,
                    "session_template_hash": "template", "session_draft_head_identity": "head",
                    "session_policy_fingerprint": policy, "vision_splice": vision,
                }},
            ))
            slot.slot_id = sid
            st = Qwen4SlotExecutionState(sid, str(sid), len(prompt))
            step = driver.prefill_fn(st, slot, len(prompt), None)
            while step.ssd_prefetch_yield:
                assert driver.wait_ssd_prefetch(20.0)
                step = driver.prefill_fn(st, slot, len(prompt), None)
            assert step.done_prefill and step.first_token_emitted
            return slot, st

        yield driver, bank, prefill, ids, splice


def _read(driver, sid, st, words):
    """What the rounds of an answer read: its words but the last, in the model and in the draft head's history."""
    cache, history = driver._slot_single_caches[sid], driver._slot_single_mtp_caches[sid]
    for entry in cache:
        if getattr(entry, "_cow_parked_tail_only", False):
            entry.materialize_if_parked()
    x = mx.array([words])
    driver.model(x, cache=cache)
    rows = driver.lm.model._last_widened
    seen = mx.concatenate([st.extra["pending_widened"], rows[:, :-1]], axis=1)
    driver.lm.mtp.fuse_and_run_history(seen, driver.lm.model.embed_tokens(x), history)
    st.extra["pending_widened"] = rows[:, -1:]
    st.extra["committed_tokens"] = [*st.extra["committed_tokens"], *words]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside_another"])
def test_an_answer_of_one_word_leaves_its_prompt_ready_to_be_asked_again(beside):
    with _stream() as (driver, _bank, prefill, ids, splice):
        state, model = driver.state, driver.model
        slot, st = prefill(1, ids)
        if beside:
            prefill(2, ids[:200] + [3] * 30, owner="peer")
        driver.free_slot_state_fn(st)
        assert slot.emitted_tokens == [2]
        result = server._store_generation_final_history_snapshot(
            state, session_id="owner", prompt_ids=ids, messages=[], assistant_content="a",
            generated={"tokens": slot.emitted_tokens, "_final_state": slot.metadata["_final_state"]},
            thinking_enabled=False, policy_fingerprint="policy", prompt_vision_splice=splice,
        )
        assert result["stored"] and result["prefix_len"] == len(ids)
        state.sessions.get_or_create("owner").commit(prompt_ids=ids, generated_ids=[2], finish_reason="stop")
        read = len(model.calls)
        again, _ = prefill(3, ids)
        assert again.prefix_restored_tokens == len(ids) and again.emitted_tokens == [2]
        assert len(model.calls) == read, "the prompt was read again"
        follow, _ = prefill(4, ids + [2, 5, 6])
        assert follow.prefix_restored_tokens == len(ids) and model.calls[read:] == [3]


@pytest.mark.parametrize("image,budget", [(False, None), (True, None), (False, 0)])
def test_short_stream_repeat_restores_prompt_and_preserves_answer(image, budget):
    with _stream(image=image, budget=budget) as (driver, bank, prefill, ids, splice):
        state, model = driver.state, driver.model
        first, peer = prefill(1, ids), prefill(2, ids, owner="peer")
        assert len(bank) == 0 and model.calls == [234, 234]
        driver._sync_active_cohort((1, 2))
        driver._active_cache[1][1][:] = -1
        driver._retain_cohort((), park=True)
        frontier = server._session_frontier_ids(ids, splice)
        for slot, st in (first, peer):
            owner = slot.metadata["session_id"]
            assert slot.emitted_tokens == [2]
            _read(driver, slot.slot_id, st, [2, 3, 4])
            slot.emitted_tokens.extend([3, 4, 5])
            driver.free_slot_state_fn(st)
            result = server._store_generation_final_history_snapshot(
                state, session_id=owner, prompt_ids=ids, messages=[], assistant_content="answer",
                generated={"tokens": slot.emitted_tokens, "_final_state": slot.metadata["_final_state"]},
                thinking_enabled=False, policy_fingerprint="policy", prompt_vision_splice=splice,
            )
            assert result["stored"] and result["prefix_len"] == len(ids) + 3  # the last word is the next turn's
            state.sessions.get_or_create(owner).commit(
                prompt_ids=frontier, generated_ids=slot.emitted_tokens, finish_reason="stop",
            )

        # The bank deduplicates identical answers. Both sessions accepted
        # the same tokens, so the first may clone but never take the second's lease.
        entry = bank.longest_prefix(frontier + [2, 3, 4, 5])
        assert len(bank) == 1 and entry.session_id == "peer"
        repeat, restored = prefill(3, ids)
        if budget == 0:
            assert not entry.gdn_boundaries and entry.boundary_logits is None
            assert repeat.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)
        else:
            assert repeat.prefix_restored_tokens == len(ids), repeat.metadata.get("cache_miss_reason")
            assert repeat.emitted_tokens == [2] and model.calls == [234, 234, 3, 3]
            assert mx.all(driver._slot_single_caches[3][1][1] == len(ids)).item()
            assert restored.extra["pending_widened"].item() == 2
            assert "seed_mtp_at" not in restored.extra
            assert driver._slot_has_aligned_mtp_locked(3)
            assert driver._slot_single_mtp_caches[3][0].offset == len(ids) - 1
            assert not driver._pending_retries  # The bank already owns this checkpoint.
        assert entry.cache_ref[0].offset == len(ids) + 3
        extended = ids + [2, 3, 4, 5, 6, 7]
        follow, _ = prefill(4, extended, _images(extended, (42,)) if image else None)
        assert follow.prefix_restored_tokens == len(ids) + 3 and model.calls[-1] == 3
        assert driver._slot_has_aligned_mtp_locked(4)
        # Another chat with the same prompt starts from the same saved state, as a copy of its own.
        new, _ = prefill(5, ids, owner="new")
        if budget == 0:
            assert new.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)
        else:
            assert new.prefix_restored_tokens == len(ids) and model.calls[-1] == 3  # nothing read since
        changed, _ = prefill(6, ids, _images(ids, (43,))) if image else prefill(6, ids, policy="other")
        assert changed.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)


def test_a_chat_that_ends_beside_another_is_saved_by_reference_and_goes_on_exactly(monkeypatch):
    with _stream() as (driver, bank, prefill, ids, _):
        state, model = driver.state, driver.model
        (chat, st), _peer = prefill(1, ids), prefill(2, ids + [5], owner="peer")
        driver._sync_active_cohort((1, 2))
        read = list(model.calls)
        driver.free_slot_state_fn(st)
        stored = server._store_generation_final_history_snapshot(
            state, session_id="owner", prompt_ids=ids, messages=[], assistant_content="answer",
            generated={"tokens": chat.emitted_tokens, "_final_state": chat.metadata.pop("_final_state")},
            thinking_enabled=False, policy_fingerprint="policy", prompt_vision_splice=None,
        )
        # Nothing was read or copied: the entry holds the chat's page in the pool the other one writes in.
        entry = bank.longest_prefix(ids + chat.emitted_tokens)
        assert stored["stored"] and entry.prefix_len == len(ids) and model.calls == read
        assert isinstance(entry.cache_ref[0], HeldQSACache) and entry.cache_ref[0]._pool is driver._active_cache[0]
        assert driver._active_cache[0].total_live_pages == 2 and entry.held_nbytes >= entry.cache_ref[0].nbytes > 0
        state.sessions.get_or_create("owner").commit(prompt_ids=ids, generated_ids=chat.emitted_tokens, finish_reason="stop")

        # The next turn starts from that page and the draft history's, copies each once and both in one go, and
        # reads the answer's last token with its own text.
        copies, real = [], q4.bring_chats_home

        def bring(*caches, room=True):
            if held := [layer for cache in caches for layer in cache or () if isinstance(layer, HeldQSACache)]:
                copies.append(held)
            real(*caches, room=room)

        monkeypatch.setattr(q4, "bring_chats_home", bring)
        more = ids + chat.emitted_tokens + [6, 7]
        follow, _ = prefill(3, more)
        assert copies == [[driver._slot_single_caches[3][0], *driver._slot_single_mtp_caches[3]]]
        assert all(isinstance(kept, HeldQSACache) for kept in (entry.cache_ref[0], *entry.mtp_history_cache_ref))
        assert follow.prefix_restored_tokens == len(ids) and model.calls == [*read, 3]
        warm, cold = driver._slot_single_caches[3], model.make_cache()
        model(mx.array([more], dtype=mx.int32), cache=cold)
        assert warm[0].offset == cold[0].offset == len(more)
        for a, b in zip((*warm[0].kv.state, *warm[1].state), (*cold[0].kv.state, *cold[1].state), strict=True):
            assert mx.array_equal(a, b)
        driver._sync_active_cohort((2, 3))
        assert driver._active_cache[0].total_live_pages == 3
        bank.clear()
        del entry
        driver._active_cache[0].ensure_tail_pages_writable(4)
        assert driver._active_cache[0].total_live_pages == 2 and not driver._active_cache[0]._held


@pytest.mark.parametrize("limit", ["scheduler", "bank", "allocator"])
def test_short_retry_burst_prices_pending_slots_and_releases_them(limit, monkeypatch):
    with _stream() as (driver, bank, prefill, ids, _):
        first, st = prefill(1, ids)
        anchor, = st.extra["prompt_gdn_boundaries"]
        size = record_nbytes(anchor) + st.extra["prompt_boundary_logits"].nbytes
        if limit == "scheduler":
            scheduler = driver.state.v3_scheduler.scheduler
            scheduler._reserved_bytes = scheduler.config.total_kv_budget_bytes - 2 * size
        elif limit == "bank":
            held = _live_cache_nbytes(driver._slot_single_caches[1])
            held += _live_cache_nbytes(driver._slot_single_mtp_caches[1])
            bank.max_bytes = 2 * (held + size)
        else:
            # MLX already sees the first slot's private copies. Its matrix
            # needs one extra allocation when decode moves the live state.
            cap = 100_000
            driver.state.metal_memory_caps = {"memory_limit_bytes": cap}
            views = anchor[1].states[1][1].nbytes
            active = int(cap * server._PREFILL_ADMISSION_PRESSURE_FRACTION) - size - views
            monkeypatch.setattr(server, "_mlx_memory_stats_live", lambda: dict(ok=True, active_memory_bytes=active))
            monkeypatch.setattr(server, "phys_footprint_bytes", lambda: 0)
            monkeypatch.setattr(server, "_read_system_memory", lambda: None)

        def kept(sid):
            return bool(prefill(sid, ids, owner=str(sid))[1].extra.get("prompt_gdn_boundaries"))

        assert kept(2)
        assert not kept(3)
        assert driver.release_slot(2)
        assert not driver.release_slot(2)
        assert kept(4)
        if limit == "allocator":
            driver._decode_single_ar_slot_locked(st, first)
            first.decode_rounds_run += 1  # The first matrix now counts in active memory too.
        else:
            driver.free_slot_state_fn(st)
            # The finished answer's state still holds that memory until it is saved.
            assert not kept(5)
            assert driver.release_slot(5)
            del first.metadata["_final_state"]
        assert kept(6)


def test_partial_trunk_restore_keeps_shifted_draft_without_unusable_retry():
    with _stream() as (driver, bank, prefill, ids, _):
        prefix, st = prefill(1, ids[:-3])
        entry = driver._commit_slot_cache_to_bank(
            bank=bank, identity=st.extra["session_bank_identity"], token_ids=prefix.prompt_ids,
            cache=driver._slot_single_caches[1], mtp_cache=None, logits=None, hidden=None,
        )
        assert entry is not None
        driver.release_slot(1)
        slot, state = prefill(2, ids)
        assert slot.prefix_restored_tokens == len(ids) - 3
        assert driver._slot_has_aligned_mtp_locked(2) and driver._slot_mtp_position_bases[2] > 0
        assert "prompt_gdn_boundaries" not in state.extra
        assert "prompt_boundary_logits" not in state.extra


@contextmanager
def _three_saved_beside_a_writer(monkeypatch, tmp_path, ssd):
    """Four agents wrote together. Three have ended and are saved in the group's pages, and the first writes on.
    ``jobs`` are the SSD writes that wait for a quiet moment."""

    monkeypatch.setattr(server, "_commit_prompt_prefix_for_request", lambda *_a, **_k: False)
    with _stream() as (driver, bank, prefill, _ids, _):
        state, wide = driver.state, 64
        state.v3_scheduler.scheduler.max_lanes = 8
        driver.model.model.embed_tokens = lambda x: mx.broadcast_to(x[..., None].astype(mx.bfloat16), (*x.shape, wide))
        prompts = {s: [s] * 3999 + [2] for s in (1, 2, 3, 4)}
        slots = {s: prefill(s, prompts[s], owner=f"chat{s}") for s in prompts}
        driver._sync_active_cohort(tuple(prompts))
        jobs = []
        if ssd:
            bank.cold_tier = SessionBankColdTier(base_dir=tmp_path, mode="on", min_prefix_tokens=512, block_size=256)
            bank.cold_enqueue_dispatch = lambda job: (jobs.append(job), Future())[1]
        for s in (2, 3, 4):
            slot, st = slots.pop(s)
            slot.emitted_tokens.clear()  # it ended with a stop token
            driver.free_slot_state_fn(st)
            assert server._store_generation_final_history_snapshot(
                state, session_id=f"chat{s}", prompt_ids=prompts[s], messages=[], assistant_content="a",
                generated={"tokens": [], "_final_state": slot.metadata.pop("_final_state")}, thinking_enabled=False,
                policy_fingerprint="policy", prompt_vision_splice=None,
            )["stored"]
        del slot, st
        yield driver, bank, prefill, prompts, jobs


def _until_the_ssd_has_what_goes(bank):
    while bank.leaving_nbytes:
        bank.save_between_rounds(set)
        time.sleep(0.0005)


@pytest.mark.parametrize("ssd", [False, True])
def test_a_chat_that_goes_on_a_roomy_mac_moves_nobodys_pages(ssd, monkeypatch, tmp_path):
    """Only a lack of memory asks the group for its pages at once. A store that is full by number drops a chat at
    every turn, and the write of a chat to the SSD often ends when its next turn has replaced it."""

    with _three_saved_beside_a_writer(monkeypatch, tmp_path, ssd) as (driver, bank, _prefill, _prompts, jobs):
        pool, bank.dynamic_ceiling_fn = driver._active_cache[0], lambda: 1 << 40
        pages, bank.max_entries = pool.pool_cap, 2
        bank._evict_if_needed()
        _until_the_ssd_has_what_goes(bank)
        assert sorted(e.session_id for e in bank._entries.values()) == ["chat3", "chat4"]
        for job in jobs:
            job()
        driver._trim_pools()
        assert pool.pool_cap == pages and not driver._pages_asked
        # Then memory does get short, by less than the pages that chat left behind: they go, and nobody else does.
        gc.collect()
        plan = mx.get_active_memory() - pool.spare_nbytes(tight=True) // 2
        bank.dynamic_ceiling_fn = lambda: bank.total_nbytes + plan - mx.get_active_memory()
        bank._evict_if_needed()
        assert len(bank._entries) == 2 and pool.pool_cap < pages and mx.get_active_memory() <= plan


@pytest.mark.parametrize("ssd", [False, True])
def test_one_saved_chat_goes_when_one_is_enough(ssd, monkeypatch, tmp_path):
    """The store trims itself by what the engine holds beside it. A chat that lives in the group's pages gives them
    back only when the pool shrinks, and until then the ceiling saw the others as too many as well."""

    with _three_saved_beside_a_writer(monkeypatch, tmp_path, ssd) as (driver, bank, prefill, prompts, jobs):
        entries = {e.session_id: e for e in bank._entries.values()}
        assert len(entries) == 3 and all(isinstance(e.cache_ref[0], HeldQSACache) for e in entries.values())
        want = {s: [a + 0 for a in entries[f"chat{s}"].cache_ref[0].lend().state_for_writing()[:2]] for s in (2, 3, 4)}
        one = entries["chat2"].held_nbytes
        del entries
        gc.collect()
        mx.eval(want)
        mx.clear_cache()
        full, held = mx.get_active_memory(), bank.total_nbytes
        # The engine is over its plan by a third of a chat.
        bank.dynamic_ceiling_fn = lambda: held - one // 3 - (
            (mx.get_active_memory() - bank.total_nbytes) - (full - held))
        for _ in range(2):  # and nobody else goes while it waits for its write, where it is
            bank._evict_if_needed()
            assert [e.session_id for e in bank._entries.values() if not e.leaves] == ["chat3", "chat4"]
            assert mx.get_active_memory() <= full * 1.01
        assert bank.leaving_nbytes == (one if ssd else 0)
        _until_the_ssd_has_what_goes(bank)
        gc.collect()
        assert sorted(e.session_id for e in bank._entries.values()) == ["chat3", "chat4"]
        assert mx.get_active_memory() < full - 0.8 * one  # all but the two pages the writer goes on in
        for s in (3, 4):
            kept = next(e for e in bank._entries.values() if e.session_id == f"chat{s}").cache_ref[0]
            assert isinstance(kept, HeldQSACache)
            assert all(mx.array_equal(a, b) for a, b in zip(kept.state_for_writing(), want[s]))
        assert driver._active_cache[0].extract_slot(0).offset == 4000
        if ssd:
            # And it comes back from there as it was.
            back, _st = prefill(9, [*prompts[2], 7, 8], owner="chat2")
            assert back.prefix_restored_tokens == 4000 and back.metadata["session_cache_source"].startswith("ssd")
            keys, values, *_ = driver._slot_single_caches[9][0].state
            assert mx.array_equal(keys[:, :, :4000], want[2][0]) and mx.array_equal(values[:, :, :4000], want[2][1])
