"""Deterministic tests for inter-chunk prefill priority preemption (X-MTPLX-Priority: high).

Verifies:
1. Header/metadata parsing for ``X-MTPLX-Priority`` (case-insensitive, safe defaults).
2. Priority ordering in ``ModelWorkScheduler`` with FIFO tie-breaking within each rank.
3. ``preemption_guard`` cleanly suspends/resumes a non-reentrant ``threading.Lock``
   and module-global sinks while isolating ``contextvars`` across preemption, and
   skips lock handoff when a queued high-priority item was already cancelled.
4. Real chunked prefill loops (``_prefill``, ``_prefill_committed_mtp_history_streaming``,
   and ``_prefill_restored_prompt_suffix``) yield cleanly at chunk boundaries when a
   higher-priority request arrives, let the high-priority turn finish FIRST, then resume
   the lower-priority prefill with bit-identical logits, KV cache, and recurrent/SSM state.
5. Equal-priority and no-preemption runs incur zero spurious yields.
6. Server dispatch hooks (``_submit_foreground_model_work`` and ``_owner_preemption_guard``)
   preserve lock/sink/priority invariants end-to-end.
"""

from __future__ import annotations

import contextvars
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from test_checkpoint_pre_image import CHUNK, HybridToy

import mtplx.generation as gen_mod
import mtplx.route_tape as route_tape_mod
from mtplx.generation import (
    _resolve_runtime_base_hidden_variant,
    restore_or_prefill_prompt_state,
)
from mtplx.model_scheduler import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    ModelWorkScheduler,
    normalize_priority,
    parse_request_priority,
    yield_for_higher_priority_prefill,
)
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.server import openai as oa
from mtplx.session_bank import SessionBank


def _runtime(name: str = "models/preempt-toy") -> MTPLXRuntime:
    return MTPLXRuntime(
        model=HybridToy(),
        tokenizer=SimpleNamespace(),
        model_path=Path(name),
        mtp_enabled=True,
        contract=MTPContract(),
    )


def _scheduler(name: str = "test-preempt") -> ModelWorkScheduler:
    return ModelWorkScheduler(
        name=name,
        idle_grace_s=0.0,
        persistence_quiet_grace_s=0.0,
    )


def test_parse_request_priority_headers_and_metadata():
    assert parse_request_priority(None) == PRIORITY_NORMAL
    assert parse_request_priority({}) == PRIORITY_NORMAL
    assert parse_request_priority({"X-MTPLX-Priority": "high"}) == PRIORITY_HIGH
    assert parse_request_priority({"x-mtplx-priority": "HIGH"}) == PRIORITY_HIGH
    assert parse_request_priority({"X-Mtplx-Priority": " high "}) == PRIORITY_HIGH
    assert parse_request_priority({"x-mtplx-priority": "urgent"}) == PRIORITY_HIGH
    assert parse_request_priority({"x-mtplx-priority": "1"}) == PRIORITY_HIGH
    assert parse_request_priority({"x-mtplx-priority": "low"}) == PRIORITY_LOW
    assert parse_request_priority({"x-mtplx-priority": "-1"}) == PRIORITY_LOW
    assert parse_request_priority({"x-mtplx-priority": "normal"}) == PRIORITY_NORMAL
    assert parse_request_priority({"x-mtplx-priority": "nonsense"}) == PRIORITY_NORMAL
    assert parse_request_priority({}, {"priority": "high"}) == PRIORITY_HIGH
    # Explicit header overrides metadata.
    assert parse_request_priority({"X-MTPLX-Priority": "low"}, {"priority": "high"}) == PRIORITY_LOW
    assert normalize_priority(True) == PRIORITY_NORMAL
    assert normalize_priority(False) == PRIORITY_NORMAL
    assert normalize_priority(2) == 2


def test_scheduler_foreground_priority_ordering_and_fifo_tiebreaking():
    scheduler = _scheduler("test-fg-order")
    order: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def blocker():
        started.set()
        assert release.wait(timeout=3.0)
        order.append("blocker")

    try:
        f0 = scheduler.submit_foreground(blocker)
        assert started.wait(timeout=3.0)

        f_norm1 = scheduler.submit_foreground(lambda: order.append("normal-1"), priority=PRIORITY_NORMAL)
        f_low1 = scheduler.submit_foreground(lambda: order.append("low-1"), priority=PRIORITY_LOW)
        f_hi1 = scheduler.submit_foreground(lambda: order.append("high-1"), priority=PRIORITY_HIGH)
        f_norm2 = scheduler.submit_foreground(lambda: order.append("normal-2"), priority=PRIORITY_NORMAL)
        f_hi2 = scheduler.submit_foreground(lambda: order.append("high-2"), priority=PRIORITY_HIGH)

        release.set()
        for fut in (f0, f_norm1, f_low1, f_hi1, f_norm2, f_hi2):
            fut.result(timeout=3.0)

        assert order == ["blocker", "high-1", "high-2", "normal-1", "normal-2", "low-1"]
    finally:
        release.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


def test_preemption_guard_releases_non_reentrant_lock_and_isolates_contextvars():
    scheduler = _scheduler("test-guard")
    lock = threading.Lock()
    tag_var: contextvars.ContextVar[str] = contextvars.ContextVar("tag", default="default")
    global_slot = {"sink": None}
    events: list[str] = []
    guard_suspends = 0

    ready_for_high = threading.Event()
    high_queued = threading.Event()
    ready_for_cancelled = threading.Event()
    cancelled_queued = threading.Event()

    def run_with_lock(label: str, *, yield_for_high: bool = False):
        nonlocal guard_suspends
        assert lock.acquire(blocking=False), f"{label} deadlocked on non-reentrant lock"
        tok = tag_var.set(label)
        global_slot["sink"] = label

        def _suspend():
            nonlocal guard_suspends
            guard_suspends += 1
            saved_sink = global_slot["sink"]
            global_slot["sink"] = None
            lock.release()

            def _resume():
                assert lock.acquire(blocking=False)
                global_slot["sink"] = saved_sink

            return _resume

        try:
            with scheduler.preemption_guard(_suspend):
                events.append(f"{label}:start")
                if yield_for_high:
                    ready_for_high.set()
                    assert high_queued.wait(timeout=3.0)
                    ran = yield_for_higher_priority_prefill()
                    assert ran == 1
                    assert tag_var.get() == label
                    assert global_slot["sink"] == label
                    assert lock.locked()

                    # A cancelled high-priority item must NOT trigger a guard suspend.
                    ready_for_cancelled.set()
                    assert cancelled_queued.wait(timeout=3.0)
                    ran_cancelled = yield_for_higher_priority_prefill()
                    assert ran_cancelled == 0
                else:
                    # High-priority item starts in a fresh isolated ContextVar context
                    # and with global_slot cleared by the outer guard.
                    assert tag_var.get() == label
                events.append(f"{label}:end")
                return label
        finally:
            global_slot["sink"] = None
            tag_var.reset(tok)
            lock.release()

    try:
        low_future = scheduler.submit_foreground(
            run_with_lock, "normal", yield_for_high=True, priority=PRIORITY_NORMAL
        )
        assert ready_for_high.wait(timeout=3.0)

        def high_work():
            # Verify ContextVar starts at default before high_work sets it, and global_slot is None.
            assert tag_var.get() == "default"
            assert global_slot["sink"] is None
            return run_with_lock("high")

        high_future = scheduler.submit_foreground(high_work, priority=PRIORITY_HIGH)
        high_queued.set()

        assert high_future.result(timeout=3.0) == "high"
        assert ready_for_cancelled.wait(timeout=3.0)

        # Submit a high-priority item and cancel it BEFORE normal yields again.
        stale_high = scheduler.submit_foreground(lambda: events.append("should-not-run"), priority=PRIORITY_HIGH)
        assert stale_high.cancel() is True
        cancelled_queued.set()

        assert low_future.result(timeout=3.0) == "normal"
        assert events == ["normal:start", "high:start", "high:end", "normal:end"]
        assert guard_suspends == 1
        assert scheduler.stats()["prefill_preemptions"] == 1
    finally:
        high_queued.set()
        cancelled_queued.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


def _cache_state_lists(cache) -> list:
    out = []
    for layer in cache:
        st = layer.state
        if isinstance(st, (list, tuple)):
            out.append([None if x is None else x.tolist() for x in st])
        else:
            out.append(None if st is None else st.tolist())
    return out


@pytest.mark.parametrize(
    "mode",
    ["cycle", "committed", "restored_suffix"],
    ids=["prefill_cycle", "prefill_committed_mtp", "prefill_restored_suffix"],
)
def test_inter_chunk_prefill_preemption_preserves_hybrid_kv_and_ssm_state(
    monkeypatch, mode: str
):
    """A high-priority request (X-MTPLX-Priority: high) arriving mid-prefill
    preempts a lower-priority multi-chunk prefill cleanly at the chunk boundary,
    completes FIRST, and leaves BOTH requests' logits, KV cache, and recurrent/SSM
    state bit-identical to uninterrupted prefills."""
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", str(CHUNK))
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1")
    monkeypatch.setenv("MTPLX_SESSION_PREFIX_BLOCK_SIZE", "8")
    monkeypatch.setenv("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", "8")
    monkeypatch.delenv("MTPLX_GDN_BOUNDARY_CAPTURE", raising=False)

    policy = "committed" if mode == "committed" else "cycle"
    # Long prompt spans many chunks of CHUNK=8 tokens (and exceeds small-suffix fused max
    # so restored_suffix exercises the real chunked suffix loop).
    prefix = [(3 * i + 1) % 14 for i in range(16)]
    suffix_len = max(44, int(gen_mod._small_suffix_fused_max()) + 32)
    normal_prompt = [*prefix, *[(7 * i + 2) % 14 for i in range(suffix_len)]]
    high_prompt = [(11 * i + 5) % 14 for i in range(19)]  # 19 tokens

    scheduler = _scheduler(f"test-preempt-{mode}")
    high_submitted = threading.Event()
    try:
        # 1) Uninterrupted reference prefills on the owner thread (MLX stream affinity).
        def run_reference():
            rt_norm = _runtime("models/preempt-ref-norm")
            rt_high = _runtime("models/preempt-ref-high")
            ref_norm = restore_or_prefill_prompt_state(
                rt_norm,
                list(normal_prompt),
                mtp_history_policy=policy,
                store_prefix_snapshot=False,
            )
            ref_high = restore_or_prefill_prompt_state(
                rt_high,
                list(high_prompt),
                mtp_history_policy=policy,
                store_prefix_snapshot=False,
            )
            return (
                ref_norm.logits.tolist(),
                _cache_state_lists(ref_norm.trunk_cache),
                ref_high.logits.tolist(),
                _cache_state_lists(ref_high.trunk_cache),
            )

        (
            ref_norm_logits,
            ref_norm_cache,
            ref_high_logits,
            ref_high_cache,
        ) = scheduler.submit_foreground(run_reference).result(timeout=5.0)

        # For restored_suffix mode, seed a SessionBank with `prefix` on the owner thread
        # so the normal prompt enters `_prefill_restored_prompt_suffix` with a 44-token suffix.
        bank = None
        if mode == "restored_suffix":
            def seed_bank():
                b = SessionBank(max_bytes=1 << 30, per_session_max_bytes=1 << 30)
                rt_seed = _runtime("models/preempt-live")
                seed_state = restore_or_prefill_prompt_state(
                    rt_seed,
                    list(prefix),
                    mtp_history_policy=policy,
                    store_prefix_snapshot=False,
                )
                b.put(
                    runtime=rt_seed,
                    token_ids=list(prefix),
                    cache=seed_state.trunk_cache,
                    logits=seed_state.logits,
                    hidden=seed_state.hidden,
                    hidden_variant=_resolve_runtime_base_hidden_variant(rt_seed, None),
                    session_id="normal-sess",
                    mtp_history_policy=seed_state.mtp_history_policy,
                    snapshot_epoch=len(prefix),
                )
                return b

            bank = scheduler.submit_foreground(seed_bank).result(timeout=5.0)

        # 2) Deterministic preemption orchestration:
        # Wrap _prefill_chunk_cache_cleanup so after normal's chunk 1 finishes (right
        # before _yield_prefill_chunk_to_higher_priority runs), we signal the test
        # thread to submit the high-priority request and wait until it is queued.
        timeline: list[str] = []
        chunk1_done = threading.Event()
        orig_cleanup = gen_mod._prefill_chunk_cache_cleanup
        normal_chunks_seen = 0

        def tracked_cleanup(rt):
            nonlocal normal_chunks_seen
            out = orig_cleanup(rt)
            label = getattr(rt, "_test_label", None)
            if label == "normal":
                normal_chunks_seen += 1
                timeline.append(f"normal_chunk_{normal_chunks_seen}")
                if normal_chunks_seen == 1:
                    chunk1_done.set()
                    assert high_submitted.wait(timeout=5.0)
            elif label == "high":
                timeline.append("high_chunk")
            return out

        monkeypatch.setattr(gen_mod, "_prefill_chunk_cache_cleanup", tracked_cleanup)

        def run_normal():
            rt = _runtime("models/preempt-live")
            rt._test_label = "normal"
            os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = str(len(normal_prompt))
            state = restore_or_prefill_prompt_state(
                rt,
                list(normal_prompt),
                mtp_history_policy=policy,
                session_bank=bank,
                session_id="normal-sess" if bank is not None else None,
                store_prefix_snapshot=False,
            )
            ctx_after = os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS")
            timeline.append("normal_done")
            return (
                state.logits.tolist(),
                _cache_state_lists(state.trunk_cache),
                state.cached_tokens,
                ctx_after,
            )

        def run_high():
            timeline.append("high_start")
            rt = _runtime("models/preempt-high")
            rt._test_label = "high"
            os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = str(len(high_prompt))
            state = restore_or_prefill_prompt_state(
                rt,
                list(high_prompt),
                mtp_history_policy=policy,
                store_prefix_snapshot=False,
            )
            timeline.append("high_done")
            return state.logits.tolist(), _cache_state_lists(state.trunk_cache)

        normal_future = scheduler.submit_foreground(
            run_normal,
            priority=parse_request_priority({}),
        )
        assert chunk1_done.wait(timeout=5.0), "normal prefill never reached chunk 1"

        high_priority = parse_request_priority({"X-MTPLX-Priority": "high"})
        assert high_priority == PRIORITY_HIGH
        high_future = scheduler.submit_foreground(run_high, priority=high_priority)
        high_submitted.set()

        # High-priority request MUST finish BEFORE normal resumes chunk 2.
        high_logits, high_cache = high_future.result(timeout=5.0)
        norm_logits, norm_cache, norm_cached, norm_ctx_after = normal_future.result(timeout=5.0)

        # Verify exact causal ordering: chunk 1 -> high completes -> chunk 2 -> normal done.
        assert timeline.index("normal_chunk_1") < timeline.index("high_start")
        assert timeline.index("high_done") < timeline.index("normal_chunk_2")
        assert timeline.index("normal_chunk_2") < timeline.index("normal_done")
        assert scheduler.stats()["prefill_preemptions"] == 1
        assert norm_ctx_after == str(len(normal_prompt))
        if mode == "restored_suffix":
            assert norm_cached == len(prefix)

        # Bit-identical logits AND KV + recurrent/SSM cache state for BOTH turns!
        assert high_logits == ref_high_logits
        assert high_cache == ref_high_cache
        assert norm_logits == ref_norm_logits
        assert norm_cache == ref_norm_cache
    finally:
        high_submitted.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


@pytest.mark.parametrize("policy", ["cycle", "committed"])
def test_late_peer_splits_the_remaining_cold_reads_and_preserves_state(monkeypatch, policy):
    from mtplx.batching.v3_scheduler import RoundContext, round_context_scope

    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "8")
    ids = [i % 14 for i in range(33)]
    reference = restore_or_prefill_prompt_state(
        _runtime(), ids, mtp_history_policy=policy, store_prefix_snapshot=False,
    )
    rt = _runtime()
    boundaries = []
    ctx = RoundContext(0, 0, "cold", "prefill", len(ids), 0, 4,
                       peer_prefill_limit=lambda: 4 if rt.model.forwards else 0,
                       peer_prefill_yield=boundaries.append)
    with round_context_scope(ctx):
        actual = restore_or_prefill_prompt_state(
            rt, ids, mtp_history_policy=policy, store_prefix_snapshot=False,
        )
    assert rt.model.forwards == [8, 4, 4, 4, 4, 4, 4, 1]
    assert len(boundaries) == (7 if policy == "cycle" else 0)
    assert all(elapsed > 0 for elapsed in boundaries)
    assert actual.logits.tolist() == reference.logits.tolist()
    assert _cache_state_lists(actual.trunk_cache) == _cache_state_lists(reference.trunk_cache)


def test_equal_priority_and_no_pending_high_never_preempt(monkeypatch):
    """With no higher-priority item queued (including when an equal-priority
    normal request waits behind it), prefill never yields and records 0 preemptions."""
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", str(CHUNK))

    scheduler = _scheduler("test-no-preempt")
    prompt_a = [(3 * i + 1) % 14 for i in range(40)]
    prompt_b = [(5 * i + 2) % 14 for i in range(20)]
    timeline: list[str] = []
    a_chunk1 = threading.Event()
    b_submitted = threading.Event()
    orig_cleanup = gen_mod._prefill_chunk_cache_cleanup

    def tracked_cleanup(rt):
        out = orig_cleanup(rt)
        if getattr(rt, "_test_label", None) == "A" and not a_chunk1.is_set():
            timeline.append("A_chunk1")
            a_chunk1.set()
            assert b_submitted.wait(timeout=5.0)
        return out

    monkeypatch.setattr(gen_mod, "_prefill_chunk_cache_cleanup", tracked_cleanup)

    def run_req(label: str, tokens: list[int]):
        rt = _runtime(f"models/no-preempt-{label}")
        rt._test_label = label
        restore_or_prefill_prompt_state(
            rt, list(tokens), mtp_history_policy="cycle", store_prefix_snapshot=False
        )
        timeline.append(f"{label}_done")

    try:
        fa = scheduler.submit_foreground(run_req, "A", prompt_a, priority=PRIORITY_NORMAL)
        assert a_chunk1.wait(timeout=5.0)
        fb = scheduler.submit_foreground(run_req, "B", prompt_b, priority=PRIORITY_NORMAL)
        b_submitted.set()

        fa.result(timeout=5.0)
        fb.result(timeout=5.0)
        assert timeline == ["A_chunk1", "A_done", "B_done"]
        assert scheduler.stats()["prefill_preemptions"] == 0
    finally:
        b_submitted.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


def test_server_dispatch_wires_x_mtplx_priority_header_and_preemption_guard():
    """Server wiring (_submit_foreground_model_work + _owner_preemption_guard)
    releases non-reentrant state.lock and clears/restores live_decode_sink and
    route_tape_sink cleanly across a high-priority preemption."""
    scheduler = _scheduler("test-server-wire")
    state = SimpleNamespace(
        model_scheduler=scheduler,
        lock=threading.Lock(),
    )
    events: list[str] = []
    ready_for_high = threading.Event()
    high_queued = threading.Event()

    sink_norm_decode = lambda payload: None
    sink_norm_tape = lambda rec: None
    sink_high_decode = lambda payload: None
    sink_high_tape = lambda rec: None

    def server_work(label: str, decode_sink, tape_sink, *, yield_mid: bool = False):
        assert state.lock.acquire(blocking=False), f"{label} deadlocked on state.lock"
        gen_mod.set_live_decode_sink(decode_sink)
        route_tape_mod.set_route_tape_sink(tape_sink)
        try:
            with oa._owner_preemption_guard(
                state,
                live_decode_sink=decode_sink,
                route_tape_sink=tape_sink,
            ):
                events.append(f"{label}:enter")
                if yield_mid:
                    ready_for_high.set()
                    assert high_queued.wait(timeout=3.0)
                    assert yield_for_higher_priority_prefill() == 1
                    assert state.lock.locked()
                    assert gen_mod._LIVE_DECODE_SINK is decode_sink
                    assert route_tape_mod._ROUTE_TAPE_SINK is tape_sink
                events.append(f"{label}:exit")
                return label
        finally:
            gen_mod.set_live_decode_sink(None)
            route_tape_mod.set_route_tape_sink(None)
            state.lock.release()

    try:
        f_norm = oa._submit_foreground_model_work(
            state,
            server_work,
            "normal",
            sink_norm_decode,
            sink_norm_tape,
            yield_mid=True,
            priority=parse_request_priority({}),
        )
        assert ready_for_high.wait(timeout=3.0)

        f_high = oa._submit_foreground_model_work(
            state,
            server_work,
            "high",
            sink_high_decode,
            sink_high_tape,
            priority=parse_request_priority({"X-MTPLX-Priority": "high"}),
        )
        high_queued.set()

        assert f_high.result(timeout=3.0) == "high"
        assert f_norm.result(timeout=3.0) == "normal"
        assert events == ["normal:enter", "high:enter", "high:exit", "normal:exit"]
        assert gen_mod._LIVE_DECODE_SINK is None
        assert route_tape_mod._ROUTE_TAPE_SINK is None
        assert not state.lock.locked()
    finally:
        high_queued.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


def test_serial_boundaries_run_one_ready_commit_even_after_v3_drains(monkeypatch):
    from mtplx.engine import runtime

    scheduler = _scheduler("test-v3-final")
    pending = True
    state = SimpleNamespace(
        model_scheduler=scheduler, lock=threading.Lock(),
        v3_scheduler=SimpleNamespace(
            scheduler=SimpleNamespace(has_pending_work=lambda: pending, hooks=object()),
            pump_step=lambda: events.append("pumped") or True,
        ),
    )
    events = []
    jobs = []

    def commit(name):
        assert state.lock.acquire(blocking=False)
        try:
            events.append(name)
            if name == "failed":
                raise RuntimeError(name)
        finally:
            state.lock.release()

    def owner():
        nonlocal pending
        with state.lock, oa._owner_preemption_guard(state):
            for name in ("cancelled", "failed", "second"):
                jobs.append(oa._submit_foreground_model_work(
                    state, commit, name, batch_key="postcommit.stream.final:" + name,
                    priority=oa._V3_FINAL_COMMIT_PRIORITY,
                ))
            assert jobs[0].cancel()
            jobs.append(scheduler.submit_foreground(commit, "generation", batch_key="chat.stream", priority=1))
            # A late join can race the decision to overlap the previous emit.
            engine = SimpleNamespace(
                _native=SimpleNamespace(submit=True), submit=lambda *a, **kw: "",
                wait=lambda **kw: ([], ""), in_flight=lambda: True,
            )
            monkeypatch.setattr(runtime, "_ENGINE", engine)
            runtime.Engine.run_patient(
                engine, None, [], then_prepare=lambda: oa._maybe_yield_serial_to_v3_step(state),
            )
            assert state.lock.locked() and not events
            engine.in_flight = lambda: False
            pending = False
            oa._maybe_yield_serial_to_v3_step(state)
            assert state.lock.locked() and events == ["failed"]
            oa._maybe_yield_serial_to_v3_step(state)
            oa._maybe_yield_serial_to_v3_step(state)
            assert state.lock.locked() and events == ["failed", "second"]
            events.append("serial-done")

    try:
        scheduler.submit_foreground(owner).result(timeout=3)
        with pytest.raises(RuntimeError, match="failed"):
            jobs[1].result(timeout=3)
        jobs[-1].result(timeout=3)
        assert events == ["failed", "second", "serial-done", "generation"]
    finally:
        scheduler.shutdown(wait=True, cancel_futures=True)
