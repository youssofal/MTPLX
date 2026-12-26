"""Narrow CPU-only regressions for Qwen4 V3 non-COW prefix leadership."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Event, Lock
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.batching.cow_prefix import CowPrefixStore
from mtplx.batching.prefix_waiter import (
    MtplxPrefixWaiter,
    PrefixWaitKey,
    PrefixWaitRole,
    PrefixWaitStatus,
)
from mtplx.batching.v3_scheduler import (
    Qwen4ConcurrentBatchCoordinator,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
)
from mtplx.engine.contracts import StopReason
from mtplx.engine_session import EngineSessionManager
from mtplx.models.qwen4_exp import ArraysCache, QSACache
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank
from tests.test_qwen4_batch_retry import _read as read_words


class _RowsModel:
    """CPU-only Qwen4 trunk and shifted-draft mock tracking prefill chunks."""

    def __init__(self, *, vocab: int = 16) -> None:
        self.prefill_calls: list[int] = []
        self.vocab = vocab
        self.model = SimpleNamespace(
            embed_tokens=lambda ids: ids[..., None].astype(mx.bfloat16)
        )
        self.mtp = SimpleNamespace(fuse_and_run_history=self.history)

    def make_cache(self):
        return [QSACache(4), ArraysCache(size=2)]

    def make_mtp_cache(self):
        return [QSACache(4)]

    def history(self, hidden, embeddings, cache):
        assert hidden.shape == embeddings.shape
        cache[0].kv.update_and_fetch(hidden[:, None], embeddings[:, None])

    def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
        return read_in_one_go(self, x, cache, input_embeddings)

    def __call__(self, x, cache, input_embeddings=None):
        from mtplx.attention_context import current_attention_phase

        if current_attention_phase() == "prefill":
            self.prefill_calls.append(int(x.shape[1]))
        rows = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
        self.model._last_widened = rows
        self.history(rows, rows, cache)
        off = float(cache[0].offset)
        cache[1][0] = mx.array([[off]])
        cache[1][1] = mx.full((1, 1, 2, 2), off)
        return (mx.arange(self.vocab) == (x[..., None] % self.vocab)).astype(mx.float32) * 4.0


@contextmanager
def _v3_env(*, max_lanes: int = 8, prefill_chunk_tokens: int = 4096):
    with mx.stream(mx.cpu):
        model = _RowsModel()
        bank = SessionBank()
        state = SimpleNamespace(
            runtime=SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=True,
                qwen4_fixed_m4_compiled_verify=True,
            ),
            args=SimpleNamespace(
                preserve_thinking="on",
                strip_assistant_reasoning_history=False,
            ),
            lock=Lock(),
            template_hash="tmpl-v1",
            draft_head_identity="head-v1",
            sessions=EngineSessionManager(bank=bank),
        )
        driver = server._Qwen4BatchedExecutionDriver(state, model, model)

        def mock_decode(slot_states, microbatch, contexts):
            del contexts
            out = []
            for st, slot in zip(slot_states, microbatch.slots):
                read_words(driver, slot.slot_id, st, slot.emitted_tokens[-1:])  # as a round does: the word before
                tok = (int(slot.slot_id) + int(slot.tokens_generated)) % 15 + 1
                remaining = int(slot.max_tokens) - int(slot.tokens_generated)
                done = remaining <= 1
                out.append(
                    V3DecodeStepResult(
                        slot_id=slot.slot_id,
                        generated_tokens=1 if remaining > 0 else 0,
                        finished=done,
                        stop_reason=StopReason.MAX_TOKENS if done else StopReason.NONE,
                        emitted_token_ids=(tok,) if remaining > 0 else (),
                    )
                )
            return out

        coord = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=driver.prefill_fn,
            batched_decode_fn=mock_decode,
            free_slot_state_fn=driver.free_slot_state_fn,
        )
        cfg = V3SchedulerConfig(
            max_lanes=max_lanes,
            prefill_chunk_tokens=prefill_chunk_tokens,
            total_kv_budget_bytes=1 << 34,
            enable_cow_prefix=False,
            enable_prefix_coalescing=True,
        )
        sched = V3ContinuousScheduler(
            config=cfg,
            hooks=coord,
            release_slot_fn=driver.release_slot,
        )
        state.v3_scheduler = SimpleNamespace(scheduler=sched)

        def make_spec(
            rid: str,
            prompt_ids: list[int],
            *,
            session_id: str,
            max_tokens: int = 4,
            tools_active: bool = False,
            commit_prompt_prefix: bool | None = None,
            commit_final_state: bool = False,
            shared_prefix_tokens: int | None = None,
            use_bank: bool = True,
            bypass: bool = False,
            policy: str = "pol-v1",
        ) -> V3RequestSpec:
            publish = (
                server._commit_prompt_prefix_for_request(
                    state, prompt_ids=prompt_ids, tools_active=tools_active
                )
                if commit_prompt_prefix is None
                else bool(commit_prompt_prefix)
            )
            obs = {"request_session_bank_bypass": True} if bypass else {}
            return V3RequestSpec(
                request_id=rid,
                prompt_ids=tuple(prompt_ids),
                max_tokens=max_tokens,
                shared_prefix_tokens=shared_prefix_tokens,
                metadata={
                    "session_id": session_id,
                    "request_observability": obs,
                    "generation_kwargs": {
                        "session_bank": bank if (use_bank and not bypass) else None,
                        "commit_prompt_prefix_to_bank": publish,
                        "commit_final_state_to_bank": commit_final_state,
                        "capture_final_state": use_bank and not bypass,
                        "session_keep_live_ref": True,
                        "session_template_hash": "tmpl-v1",
                        "session_draft_head_identity": "head-v1",
                        "session_policy_fingerprint": policy,
                    },
                },
            )

        yield SimpleNamespace(
            model=model,
            bank=bank,
            state=state,
            driver=driver,
            sched=sched,
            make_spec=make_spec,
        )


def test_prefix_waiter_empty_payloads_skip_cow_store_and_defer_credit():
    store = CowPrefixStore()
    waiter = MtplxPrefixWaiter(cow_store=store)
    key = PrefixWaitKey(
        token_prefix_hash="h-234",
        execution_profile_digest="prof-1",
        prefix_tokens=234,
    )
    leader = waiter.acquire(key, request_id="L1", allow_create_leader=True)
    assert leader is not None and leader.role == PrefixWaitRole.LEADER

    c_ev = Event()
    f1 = waiter.acquire(key, request_id="F1", allow_create_leader=False)
    f_cancel = waiter.acquire(
        key, request_id="F-cancel", cancel_event=c_ev, allow_create_leader=False
    )
    assert f1 is not None and f1.role == PrefixWaitRole.FOLLOWER
    assert f_cancel is not None and f_cancel.role == PrefixWaitRole.FOLLOWER

    c_ev.set()
    published = waiter.complete_leader(
        leader,
        page_payloads=(),
        aux_snapshot={"matched_prefix_tokens": 0},
    )
    assert published is None
    assert store.stats()["checkpoints"] == 0
    assert waiter.stats()["tokens_saved_by_coalescing"] == 0
    assert f1.poll_outcome().status == PrefixWaitStatus.COMPLETED
    assert f1.poll_outcome().matched_prefix_tokens == 0
    assert f_cancel.poll_outcome().status == PrefixWaitStatus.CANCELLED

    # Subsequent wave starts a fresh leader instead of hitting a stale dummy entry.
    leader2 = waiter.acquire(key, request_id="L2", allow_create_leader=True)
    assert leader2 is not None and leader2.role == PrefixWaitRole.LEADER
    f2 = waiter.acquire(key, request_id="F2", allow_create_leader=False)
    assert f2 is not None and f2.role == PrefixWaitRole.FOLLOWER
    published2 = waiter.complete_leader(
        leader2,
        page_payloads=(),
        aux_snapshot={"matched_prefix_tokens": 234},
    )
    assert published2 is None
    assert f2.poll_outcome().matched_prefix_tokens == 234
    assert waiter.stats()["tokens_saved_by_coalescing"] == 0
    waiter.record_coalesced_tokens(234)
    assert waiter.stats()["tokens_saved_by_coalescing"] == 234
    assert waiter.stats()["cache_hits"] == 0

    # Non-empty page payloads keep standard COW publication and credit.
    leader3 = waiter.acquire(key, request_id="L3", allow_create_leader=True)
    f3 = waiter.acquire(key, request_id="F3", allow_create_leader=False)
    ckpt = waiter.complete_leader(leader3, page_payloads=[bytes(256)], page_size_tokens=256)
    assert ckpt is not None
    assert store.stats()["checkpoints"] == 1
    assert f3.poll_outcome().status == PrefixWaitStatus.COMPLETED
    assert waiter.stats()["tokens_saved_by_coalescing"] == 234 + 234


def test_cold_commit_then_two_warm_waves_preserve_exact_logits_and_bank_hits():
    prompt = [1 + (i % 7) for i in range(256)]
    with _v3_env(max_lanes=8) as env:
        # Cold wave (tools_active=True commits prompt boundary to SessionBank).
        cold = [
            env.sched.submit(
                env.make_spec(f"cold-{i}", prompt, session_id=f"c-{i}", max_tokens=4, tools_active=True)
            )
            for i in range(2)
        ]
        env.sched.run_until_idle(max_steps=200)
        assert env.model.prefill_calls == [256]
        assert env.driver.session_bank_commits == 1
        assert cold[0].prefix_restored_tokens == 0
        assert cold[1].prefix_restored_tokens == 256
        assert env.sched.cow_store.stats()["checkpoints"] == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 256

        # Two consecutive warm waves with max_tokens > 1: warm exact leaders
        # must never overwrite the SessionBank entry with logits=None.
        for wave in (1, 2):
            warm = [
                env.sched.submit(
                    env.make_spec(
                        f"w{wave}-{i}", prompt, session_id=f"w{wave}-{i}", max_tokens=4, tools_active=True
                    )
                )
                for i in range(3)
            ]
            env.sched.run_until_idle(max_steps=200)
            assert env.model.prefill_calls == [256], f"warm wave {wave} triggered redundant prefill"
            assert all(s.prefix_restored_tokens == 256 for s in warm)
            assert all(len(s.emitted_tokens) == 4 for s in warm)
            assert env.driver.session_bank_commits == 1
            assert env.sched.cow_store.stats()["checkpoints"] == 0
            # Warm waves reuse existing bank entries and do not inflate coalescing credit.
            assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 256
            entry = env.bank.longest_prefix(prompt)
            assert entry is not None and entry.logits is not None


def test_overlapping_short_retry_and_fresh_peer_keep_private_anchor_isolated():
    prompt = [1] * 230 + [4, 4, 4, 2]
    with _v3_env(max_lanes=4) as env:
        bob0 = env.sched.submit(
            env.make_spec("bob-0", prompt, session_id="bob", max_tokens=4, tools_active=False)
        )
        env.sched.run_until_idle(max_steps=100)
        fs = bob0.metadata.get("_final_state")
        assert fs is not None and fs.prompt_gdn_boundaries and fs.prompt_boundary_logits is not None
        stored = server._store_generation_final_history_snapshot(
            env.state,
            session_id="bob",
            prompt_ids=prompt,
            messages=[],
            assistant_content="ok",
            generated={"tokens": bob0.emitted_tokens, "_final_state": fs},
            thinking_enabled=False,
            policy_fingerprint="pol-v1",
            prompt_vision_splice=None,
        )
        assert stored["stored"]
        env.state.sessions.get_or_create("bob").commit(
            prompt_ids=prompt, generated_ids=bob0.emitted_tokens, finish_reason="stop"
        )

        # Submit warm Bob (private short retry) and cold Charlie together, Bob first.
        env.model.prefill_calls.clear()
        bob1 = env.sched.submit(
            env.make_spec("bob-1", prompt, session_id="bob", max_tokens=3, tools_active=False)
        )
        charlie = env.sched.submit(
            env.make_spec("charlie-1", prompt, session_id="charlie", max_tokens=3, tools_active=False)
        )
        env.sched.run_until_idle(max_steps=100)

        assert bob1.prefix_restored_tokens == 234
        assert bob1.metadata.get("session_cache_source") == "near_prefix_clone"
        # Charlie sent the same prompt, so he starts from a copy of the same saved state.
        assert charlie.prefix_restored_tokens == 234
        assert env.model.prefill_calls == []
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0
        assert env.sched.cow_store.stats()["checkpoints"] == 0

        # Bob's private retry anchor remains intact on a later wave.
        env.model.prefill_calls.clear()
        bob2 = env.sched.submit(
            env.make_spec("bob-2", prompt, session_id="bob", max_tokens=3, tools_active=False)
        )
        env.sched.run_until_idle(max_steps=100)
        assert bob2.prefix_restored_tokens == 234
        assert env.model.prefill_calls == []


def test_tool_followup_partial_restore_clamps_to_shared_boundary():
    base = [1 + (i % 5) for i in range(200)]
    shared = base + [6 + (i % 3) for i in range(120)]  # 320 tokens
    turn_a = shared + [10] * 40  # 360 tokens
    turn_b = shared + [11] * 60  # 380 tokens
    with _v3_env(max_lanes=4, prefill_chunk_tokens=512) as env:
        # Seed 200-token turn 1 in SessionBank.
        env.sched.submit(
            env.make_spec("seed", base, session_id="t0", max_tokens=2, tools_active=True)
        )
        env.sched.run_until_idle(max_steps=100)
        assert env.model.prefill_calls == [200]
        env.model.prefill_calls.clear()

        # Concurrent tool follow-ups share 320 tokens: leader restores 200,
        # must clamp to 320 (120 tok), commit 320, wake follower, then finish 40.
        sa = env.sched.submit(
            env.make_spec(
                "ta", turn_a, session_id="sa", max_tokens=3, tools_active=True, shared_prefix_tokens=320
            )
        )
        sb = env.sched.submit(
            env.make_spec(
                "tb", turn_b, session_id="sb", max_tokens=3, tools_active=True, shared_prefix_tokens=320
            )
        )
        env.sched.run_until_idle(max_steps=200)

        assert sa.prefix_restored_tokens == 200
        assert sb.prefix_restored_tokens == 320
        assert sb.metadata.get("_coalesced_prefix_tokens") == 120
        assert env.model.prefill_calls == [120, 40, 60]
        assert env.sched.cow_store.stats()["checkpoints"] == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 120

        # Subsequent wave sharing already-cached 320 tokens wakes cleanly without cow poisoning.
        env.model.prefill_calls.clear()
        sc = env.sched.submit(
            env.make_spec(
                "tc", shared + [12] * 30, session_id="sc", max_tokens=2, tools_active=True, shared_prefix_tokens=320
            )
        )
        sd = env.sched.submit(
            env.make_spec(
                "td", shared + [13] * 25, session_id="sd", max_tokens=2, tools_active=True, shared_prefix_tokens=320
            )
        )
        env.sched.run_until_idle(max_steps=200)
        assert sc.prefix_restored_tokens == 320 and sd.prefix_restored_tokens == 320
        assert sorted(env.model.prefill_calls) == [25, 30]
        assert env.sched.cow_store.stats()["checkpoints"] == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 120


def test_longer_warm_follower_does_not_claim_the_leaders_work():
    shared = [4] * 320
    with _v3_env() as env:
        def submit(key, tail, length=None):
            return env.sched.submit(
                env.make_spec(key, shared + tail, session_id=key, tools_active=True, shared_prefix_tokens=length)
            )

        submit("warm", [11] * 60)
        env.sched.run_until_idle(max_steps=100)
        submit("a", [10] * 40, 320)
        follower = submit("b", [11] * 60, 320)
        env.sched.run_until_idle(max_steps=100)
        assert follower.prefix_restored_tokens == 380
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0


def test_another_saved_prefix_serves_when_the_best_one_refuses(monkeypatch, caplog):
    """Two agents start together: the best match for the second is the first one's live state.

    When that state refuses to be copied, the older conversation with the same prefix must serve.
    Reading the shared prompt again cost 13 s and held up every other agent.
    """
    shared = [1 + (i % 7) for i in range(640)]
    with _v3_env() as env:
        def submit(key, tail):
            slot = env.sched.submit(
                env.make_spec(key, shared + tail, session_id=key, tools_active=True, shared_prefix_tokens=640)
            )
            env.sched.run_until_idle(max_steps=100)
            return slot

        submit("one", [10] * 40)
        submit("two", [11] * 60)
        copy, refused = env.bank.restore_entry_prefix_cache, []

        def busy(runtime, entry, prefix_len, **kwargs):
            if not refused:
                refused.append(entry.token_ids)
            if entry.token_ids == refused[0]:
                env.bank.last_miss_reason = "no_snapshot_coverage"
                return None
            return copy(runtime, entry, prefix_len, **kwargs)

        monkeypatch.setattr(env.bank, "restore_entry_prefix_cache", busy)
        env.model.prefill_calls.clear()
        third = submit("three", [12] * 30)

        assert refused
        assert third.prefix_restored_tokens == 640
        assert env.model.prefill_calls == [30]
        assert "used another with 640 tokens" in caplog.text


@pytest.mark.parametrize("from_ssd", [False, True])
def test_state_saved_after_joining_a_lone_stream_still_serves_the_next_agent(from_ssd, caplog):
    """The lone stream drafts without the draft head, so its saved state has no draft history.

    The first agent to join starts one at the join. Its own saved state then holds the whole
    prompt but a short draft history, and refused every other agent the shared prompt. A state
    from the SSD knows its boundaries only once they are read: the two prompts agree for three
    tokens past the shared part, which the history covers, but the copy lands before them.
    """
    shared = [1 + (i % 7) for i in range(640)]
    with _v3_env() as env:
        def submit(key, tail):
            slot = env.sched.submit(
                env.make_spec(key, shared + tail, session_id=key, tools_active=True, shared_prefix_tokens=640)
            )
            env.sched.run_until_idle(max_steps=100)
            return slot

        submit("lone", [10] * 40)
        (lone,) = env.bank._entries.values()
        lone.mtp_history_snapshot = lone.mtp_snapshot_epoch = None

        assert submit("first", [11] * 60).prefix_restored_tokens == 640
        env.bank._entries.pop(lone.token_ids)
        (first,) = env.bank._entries.values()
        assert first.mtp_history_snapshot is not None
        if from_ssd:
            stored, first.gdn_boundaries = first.gdn_boundaries, []
            first.gdn_boundary_loader = lambda: stored

        env.model.prefill_calls.clear()
        assert submit("second", [11] * 3 + [12] * 30).prefix_restored_tokens == 640
        assert env.model.prefill_calls == [33]
        assert "could not be installed" not in caplog.text


def test_eviction_recovers_clean_leadership_without_dummy_cow_poisoning():
    prompt = [2 + (i % 6) for i in range(256)]
    with _v3_env(max_lanes=4) as env:
        for i in range(2):
            env.sched.submit(
                env.make_spec(f"e1-{i}", prompt, session_id=f"e1-{i}", max_tokens=2, tools_active=True)
            )
        env.sched.run_until_idle(max_steps=100)
        assert env.model.prefill_calls == [256]
        assert env.sched.cow_store.stats()["checkpoints"] == 0

        # Evict SessionBank completely; next concurrent wave must still coalesce.
        env.bank.clear()
        env.model.prefill_calls.clear()
        wave2 = [
            env.sched.submit(
                env.make_spec(f"e2-{i}", prompt, session_id=f"e2-{i}", max_tokens=3, tools_active=True)
            )
            for i in range(3)
        ]
        env.sched.run_until_idle(max_steps=200)
        assert env.model.prefill_calls == [256]
        assert wave2[0].prefix_restored_tokens == 0
        assert wave2[1].prefix_restored_tokens == 256
        assert wave2[2].prefix_restored_tokens == 256
        assert env.sched.cow_store.stats()["checkpoints"] == 0


def test_cold_peer_cancellation_and_bypass_leave_zero_retained_state_or_overclaim():
    prompt = [3 + (i % 5) for i in range(234)]

    # 1. One-token unbanked leader wakes waiting peer, postcommits, then peer cancels before admission.
    with _v3_env(max_lanes=4) as env:
        s0 = env.sched.submit(env.make_spec("k0", prompt, session_id="sk0", max_tokens=1))
        s1 = env.sched.submit(env.make_spec("k1", prompt, session_id="sk1", max_tokens=3))
        env.sched.step()
        assert s0.stop_reason == StopReason.MAX_TOKENS
        assert env.sched.cancel("k1")
        assert not env.sched.has_pending_work()
        assert s1.stop_reason == StopReason.CANCELLED
        assert not env.driver._live_slots
        assert not env.driver._slot_single_caches
        assert not env.driver._slot_single_mtp_caches
        assert not env.driver._pending_retries
        assert env.sched.cow_store.stats()["checkpoints"] == 0
        assert env.sched.prefix_waiter.stats()["active_flights"] == 0
        assert env.sched.prefix_waiter.stats()["waiting_followers"] == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0

    # 2. Banked 1-token leader wakes peer into _waiting, then peer cancels before admission.
    with _v3_env(max_lanes=4) as env:
        s0 = env.sched.submit(
            env.make_spec("b0", prompt, session_id="sb0", max_tokens=1, tools_active=True)
        )
        s1 = env.sched.submit(
            env.make_spec("b1", prompt, session_id="sb1", max_tokens=3, tools_active=True)
        )
        env.sched.step()
        assert s0.stop_reason == StopReason.MAX_TOKENS
        assert env.sched.cancel("b1")
        assert not env.sched.has_pending_work()
        assert s1.stop_reason == StopReason.CANCELLED
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0
        assert env.sched.cow_store.stats()["checkpoints"] == 0

    # 3. Unbanked <512 cold pair and bypass follower never fabricate cached tokens or savings.
    with _v3_env(max_lanes=4) as env:
        u0 = env.sched.submit(env.make_spec("u0", prompt, session_id="su0", max_tokens=2))
        u1 = env.sched.submit(env.make_spec("u1", prompt, session_id="su1", max_tokens=2))
        env.sched.run_until_idle(max_steps=100)
        assert env.model.prefill_calls == [234, 234]
        assert u0.prefix_restored_tokens == 0 and u1.prefix_restored_tokens == 0
        assert u0.metadata["qwen4_prefill"]["prefill_total_steps"] == 1
        assert u1.metadata["qwen4_prefill"]["prefill_total_steps"] == 1
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0
        assert env.sched.cow_store.stats()["checkpoints"] == 0

    with _v3_env(max_lanes=4) as env:
        bp0 = env.sched.submit(
            env.make_spec("bp0", prompt, session_id="sbp0", max_tokens=2, tools_active=True)
        )
        bp1 = env.sched.submit(
            env.make_spec("bp1", prompt, session_id="sbp1", max_tokens=2, tools_active=True, bypass=True)
        )
        env.sched.run_until_idle(max_steps=100)
        assert env.model.prefill_calls == [234, 234]
        assert bp0.prefix_restored_tokens == 0 and bp1.prefix_restored_tokens == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0
        assert env.sched.cow_store.stats()["checkpoints"] == 0

    # 4. Different policy_fingerprint behind banked leader misses bank and accrues 0 credit.
    with _v3_env(max_lanes=4) as env:
        p0 = env.sched.submit(
            env.make_spec("p0", prompt, session_id="sp0", max_tokens=2, tools_active=True, policy="pol-A")
        )
        p1 = env.sched.submit(
            env.make_spec("p1", prompt, session_id="sp1", max_tokens=2, tools_active=True, policy="pol-B")
        )
        env.sched.run_until_idle(max_steps=100)
        assert env.model.prefill_calls == [234, 234]
        assert p0.prefix_restored_tokens == 0 and p1.prefix_restored_tokens == 0
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 0
        assert env.sched.cow_store.stats()["checkpoints"] == 0

    # 5. Mid-prefill leader cancellation promotes follower 1, which commits and coalesces follower 2.
    long_prompt = [5 + (i % 7) for i in range(256)]
    with _v3_env(max_lanes=4, prefill_chunk_tokens=128) as env:
        l0 = env.sched.submit(
            env.make_spec("l0", long_prompt, session_id="sl0", max_tokens=2, tools_active=True)
        )
        f1 = env.sched.submit(
            env.make_spec("f1", long_prompt, session_id="sf1", max_tokens=2, tools_active=True)
        )
        f2 = env.sched.submit(
            env.make_spec("f2", long_prompt, session_id="sf2", max_tokens=2, tools_active=True)
        )
        env.sched.step()
        assert env.model.prefill_calls == [128]
        assert env.sched.cancel("l0")
        env.sched.run_until_idle(max_steps=200)
        assert l0.stop_reason == StopReason.CANCELLED
        assert f1.stop_reason == StopReason.MAX_TOKENS and f1.prefix_restored_tokens == 0
        assert f2.stop_reason == StopReason.MAX_TOKENS and f2.prefix_restored_tokens == 256
        assert env.model.prefill_calls == [128, 128, 128]
        assert env.sched.prefix_waiter.stats()["leader_promotions"] == 1
        assert env.sched.prefix_waiter.stats()["tokens_saved_by_coalescing"] == 256
        assert env.sched.cow_store.stats()["checkpoints"] == 0
        assert not env.driver._live_slots
        assert not env.driver._slot_single_caches
        assert not env.driver._slot_single_mtp_caches
