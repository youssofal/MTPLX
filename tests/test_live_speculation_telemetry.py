"""CPU-only unit tests for snapshot-derived V3 and non-V3 live speculation telemetry."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from mtplx.batching.buckets import V3CohortKey
from mtplx.batching.state import RequestPriority
from mtplx.batching.v3_scheduler import V3Slot
from mtplx.engine.contracts import ComputeMode, KvLayout, RngCounter
from mtplx.server.dashboard_state import InFlightHandle, InFlightRegistry


def _make_slot(request_id: str, *, slot_id: int = 1) -> V3Slot:
    return V3Slot(
        request_id=request_id,
        slot_id=slot_id,
        prompt_ids=(1, 2, 3),
        max_tokens=32,
        verify_width=3,
        priority=RequestPriority.FOREGROUND,
        cohort_key=V3CohortKey(model_id="qwen4", execution_profile_digest="p"),
        execution_profile_digest="p",
        compute_mode=ComputeMode.SMODE_STANDARD,
        kv_layout=KvLayout.TOKEN_MAJOR,
        bank_schema_version=1,
        rng=RngCounter(seed=1),
        cancel_event=threading.Event(),
        submitted_s=0.0,
    )


def test_v3_slot_to_dict_derives_executed_mode_from_existing_counters() -> None:
    # No completed rounds or missing Qwen4 counter stays unreported.
    slot = _make_slot("req-1")
    assert "executed_speculation_mode" not in slot.to_dict()
    slot.decode_rounds_run = 2
    assert "executed_speculation_mode" not in slot.to_dict()

    # Prefill-initialized counter with 0 rounds still stays unreported.
    slot.decode_rounds_run = 0
    slot.metadata["qwen4_drafted_tokens"] = 0
    assert "executed_speculation_mode" not in slot.to_dict()

    # Zero drafts after completed decode rounds proves baseline ("off").
    slot.decode_rounds_run = 3
    assert slot.to_dict()["executed_speculation_mode"] == "off"

    # Positive drafts without covering MTP rounds stays neutral (unreported).
    slot.metadata["qwen4_drafted_tokens"] = 4
    assert "executed_speculation_mode" not in slot.to_dict()
    slot.metadata["qwen4_mtp_receipt"] = {"rounds": 2}
    assert "executed_speculation_mode" not in slot.to_dict()

    # Covered MTP rounds supports "mtp" (without inventing live depth).
    slot.metadata["qwen4_mtp_receipt"]["rounds"] = 3
    snap = slot.to_dict()
    assert snap["executed_speculation_mode"] == "mtp"
    assert "executed_mtp_depth" not in snap


def test_in_flight_registry_and_non_v3_one_shot_stamp_helper() -> None:
    from mtplx.server.openai import _note_in_flight_speculation

    reg = InFlightRegistry()
    reg.register(InFlightHandle(request_id="solo-1", cancel_event=threading.Event(), started_s=time.time()))
    state = SimpleNamespace(dashboard=SimpleNamespace(in_flight=reg))

    assert "executed_speculation_mode" not in reg.snapshot()[0]
    _note_in_flight_speculation(SimpleNamespace(), "solo-1", "block-drafter")
    assert "executed_speculation_mode" not in reg.snapshot()[0]

    for mode in ("block-drafter", "mtp", "off"):
        _note_in_flight_speculation(state, "solo-1", mode)
        row = reg.snapshot()[0]
        assert row["executed_speculation_mode"] == mode
        assert "executed_mtp_depth" not in row

    reg.update_speculation("", "mtp")
    reg.update_speculation("missing", "mtp")


def _make_cpu_inkling_fixture():
    """Tiny pure-CPU Inkling runtime carrying both DFlash2 and bundled DSpark."""
    import mlx.core as mx
    from mtplx.models.inkling.dflash2 import DFlash2Bridge
    from mtplx.models.inkling.fast import batch_kernels as bk
    from tests.test_inkling_w8_batch_dflash2_cpu import (
        _StubBundledDrafter,
        _TinyInklingRuntime,
        _make_tiny_dflash2_drafter,
        _make_tiny_inkling_model,
    )

    model, full_cfg = _make_tiny_inkling_model(seed=17)
    bridge = DFlash2Bridge(_make_tiny_dflash2_drafter(full_cfg["text_config"], seed=29), max_tree_width=4, nax=False)

    class _FullTinyRuntime(_TinyInklingRuntime):
        backend_id = "inkling2_loop"

        def verify_batch(self, blocks: mx.array, batch_cache: list):
            self.verify_batch_calls += 1
            return bk.batch_verify_step(
                self.model, blocks, batch_cache, capture_ids=self.model.capture_ids, use_metal=False,
            )

        def verify(self, block, cache):
            ids = mx.array([list(block)], dtype=mx.int32) if isinstance(block, list) else block[None, :]
            hidden, captures = self.model.forward(ids, cache, None, self.model.capture_ids)
            return self.model.head(hidden)[0], captures, None

        def commit(self, cache, _features, _tapes, kept, total):
            trim = int(total) - int(kept)
            if trim > 0:
                for entry in cache[: self.trunk_entries]:
                    if hasattr(entry, "trim"):
                        entry.trim(trim)

    class _SoloStubDrafter(_StubBundledDrafter):
        def propose(self, _model, anchor, _cache, depth, **_kw):
            return mx.array([(int(anchor) + i + 1) % self.vocab for i in range(int(depth))], dtype=mx.int32)

    return _FullTinyRuntime(model, bridge, drafter=_SoloStubDrafter(width=4, vocab=64))


def test_inkling_batch_routes_root_only_and_transitions_cpu(monkeypatch) -> None:
    import mlx.core as mx
    from mtplx.models.inkling import batch_generation as bg
    from mtplx.models.inkling.cache import extend_inkling_batch_cache, merge_inkling_caches
    from mtplx.sampling import SamplerConfig
    from mtplx.server.openai import _in_flight_speculation_callback

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rt = _make_cpu_inkling_fixture()
        reg = InFlightRegistry()
        state = SimpleNamespace(dashboard=SimpleNamespace(in_flight=reg))
        calls: dict[str, list[str | None]] = {}

        def make_req(rid: str, prompt: tuple[int, ...], *, max_tokens: int = 12, penalty: float = 0.0):
            reg.register(InFlightHandle(request_id=rid, cancel_event=threading.Event(), started_s=time.time()))
            calls[rid] = []
            base_cb = _in_flight_speculation_callback(state, rid)
            assert base_cb is not None

            def tracked(mode: str | None) -> None:
                calls[rid].append(mode)
                base_cb(mode)

            return bg.InklingBatchRequest(
                request_id=rid,
                prompt_ids=prompt,
                max_tokens=max_tokens,
                sampler=SamplerConfig(temperature=0.0, presence_penalty=penalty),
                stop_token_ids=frozenset(),
                speculation_callback=tracked,
            )

        # 1) 4-way DFlash2 batch: unstamped in prefill, one-shot "block-drafter", zero extra steady writes.
        reqs = [make_req(f"bd-{i}", (2 + i, 4 + i, 6 + i, 8 + i), max_tokens=16) for i in range(4)]
        slots = [bg._BatchSlot(r, stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None) for r in reqs]
        for s in slots:
            bg._prefill_slot(rt, s)
            assert calls[s.request.request_id] == []
        cache = merge_inkling_caches([s.cache for s in slots])
        for s in slots:
            s.cache = None
        active, _ = bg._step_batch_round(rt, slots, cache, effective_depth=2)
        active, _ = bg._step_batch_round(rt, active, cache, effective_depth=2)
        for i in range(4):
            assert calls[f"bd-{i}"] == ["block-drafter"]
        assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()} == {
            f"bd-{i}": "block-drafter" for i in range(4)
        }

        # 2) Root-only batch width (w_round <= 1) transitions to "off" instead of claiming "block-drafter".
        monkeypatch.setattr(bg, "_choose_batch_dflash2_width", lambda *_a, **_kw: 1)
        active, _ = bg._step_batch_round(rt, active, cache, effective_depth=2)
        for s in active:
            assert calls[s.request.request_id] == ["block-drafter", "off"]
        monkeypatch.undo()
        active, _ = bg._step_batch_round(rt, active, cache, effective_depth=2)
        for s in active:
            assert calls[s.request.request_id] == ["block-drafter", "off", "block-drafter"]

        # 3) Per-slot remaining <= 1 inside a W>1 batch stamps "off" only on the root-only slot.
        r_last = make_req("bd-last", (3, 5, 7, 9), max_tokens=2)
        r_keep = make_req("bd-keep", (4, 6, 8, 10), max_tokens=12)
        s_pair = [bg._BatchSlot(r, stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None) for r in (r_last, r_keep)]
        for s in s_pair:
            bg._prefill_slot(rt, s)
        pair_cache = merge_inkling_caches([s.cache for s in s_pair])
        for s in s_pair:
            s.cache = None
        pair_active, pair_done = bg._step_batch_round(rt, s_pair, pair_cache, effective_depth=2)
        assert s_pair[0] in pair_done and s_pair[1] in pair_active
        assert calls["bd-last"] == ["off"]
        assert calls["bd-keep"] == ["block-drafter"]

        # 4) Decline -> bundled DSpark ("mtp") and --no-mtp AR ("off").
        rt_mtp = _make_cpu_inkling_fixture()
        rt_mtp.dflash2 = None
        bg.generate_batch(rt_mtp, [make_req("mtp-0", (2, 3, 4), max_tokens=5), make_req("mtp-1", (3, 4, 5), max_tokens=5)], depth=2)
        assert calls["mtp-0"] == ["mtp"] and calls["mtp-1"] == ["mtp"]
        rt_mtp.drafter = None
        bg.generate_batch(rt_mtp, [make_req("ar-0", (2, 3, 4), max_tokens=4)], depth=2)
        assert calls["ar-0"] == ["off"]

        # 5) Mid-flight mixed penalized arrival forces AR ("off"), then recovers to "block-drafter".
        s_pen = bg._BatchSlot(make_req("mix-pen", (5, 7, 9), max_tokens=2, penalty=0.5), stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None)
        bg._prefill_slot(rt, s_pen)
        new_c = merge_inkling_caches([s_pen.cache])
        s_pen.cache = None
        extend_inkling_batch_cache(pair_cache, new_c)
        pair_active.append(s_pen)
        pair_active, done_mix = bg._step_batch_round(rt, pair_active, pair_cache, effective_depth=2)
        assert s_pen in done_mix
        assert calls["bd-keep"] == ["block-drafter", "off"]
        assert calls["mix-pen"] == ["off"]
        pair_active, _ = bg._step_batch_round(rt, pair_active, pair_cache, effective_depth=2)
        assert calls["bd-keep"] == ["block-drafter", "off", "block-drafter"]
    finally:
        mx.set_default_device(prev_device)
    assert mx.default_device() == prev_device


def test_inkling_solo_routes_cooldown_bypass_and_join_handoff_cpu(monkeypatch) -> None:
    import mlx.core as mx
    from mtplx.models.inkling import batch_generation as bg
    from mtplx.models.inkling import generation as ink_gen
    from mtplx.models.inkling.cache import merge_inkling_caches
    from mtplx.sampling import SamplerConfig

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rt = _make_cpu_inkling_fixture()
        common = dict(
            sampler=SamplerConfig(temperature=0.0), depth=2, seed=7, stop_token_ids=frozenset(),
            token_callback=None, prefill_callback=None, session_bank=None, session_id=None,
            session_restore_mode="cold", session_template_hash=None, session_draft_head_identity=None,
            session_policy_fingerprint=None, capture_final_state=False, commit_prompt_state_to_bank=False,
            vision_splice=None, constraint=None, abort_check=None, first_token_logprobs_top_k=None,
            store_prefix_snapshot=None,
        )

        # 1) 1-token request stays unstamped; 2-token (remaining==1 root-only) stamps "off".
        seen_one: list[str | None] = []
        with ink_gen.speculation_mode_hook(seen_one.append):
            ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=1, **common)
        assert seen_one == []

        seen_two: list[str | None] = []
        with ink_gen.speculation_mode_hook(seen_two.append):
            ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=2, **common)
        assert seen_two == ["off"]

        # 2) Solo DFlash2 cooldown bypass stamps "off" on bypassed round, then "block-drafter" on real tree.
        bypass_seq = iter([True, False, False, False, False])
        orig_bypass = rt.dflash2.budget.try_bypass_draft
        monkeypatch.setattr(
            rt.dflash2.budget,
            "try_bypass_draft",
            lambda ctx_len, *, remaining=None, copy_active=False: (
                True if next(bypass_seq, False) else orig_bypass(ctx_len, remaining=remaining, copy_active=copy_active)
            ),
        )
        seen_cool: list[str | None] = []
        with ink_gen.speculation_mode_hook(seen_cool.append):
            ink_gen.generate(
                rt, [2, 3, 4, 5], max_tokens=8,
                **{**common, "prefill_callback": lambda _ev: (_ for _ in ()).throw(AssertionError("prefill")) if seen_cool else None},
            )
        assert seen_cool[:2] == ["off", "block-drafter"]
        monkeypatch.undo()

        # 3) DFlash2 decline -> bundled DSpark ("mtp"), adaptive depth 0 -> "off" -> "mtp".
        monkeypatch.setattr(ink_gen, "finish_prefill", lambda *_a, **_kw: None)
        depth_seq = iter([0, 2, 2, 2, 2])

        class _ToggleDepth:
            def __init__(self, **_kw):
                self.choices: list[int] = []
            def follow(self, _toks): return None
            def choose(self, _rem, **_kw): return next(depth_seq, 2)
            def observe(self, *_a, **_kw): return None
            def rate(self): return 0.5

        monkeypatch.setattr(ink_gen.fast_draft, "DepthByYield", _ToggleDepth)
        seen_mtp: list[str | None] = []
        with ink_gen.speculation_mode_hook(seen_mtp.append):
            ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=5, **{**common, "depth": None})
        assert seen_mtp == ["off", "mtp"]
        monkeypatch.undo()

        # 4) Solo -> batch _JoinBatch carries last_spec_mode and clears stale badge on decline.
        seen_join: list[str | None] = []
        join_req = bg.InklingBatchRequest(
            request_id="join-1", prompt_ids=(2, 3, 4, 5), max_tokens=12,
            sampler=SamplerConfig(temperature=0.0), stop_token_ids=frozenset(),
            speculation_callback=seen_join.append,
        )
        calls_seen = 0

        class _LatePeerService:
            def _late_peer(self, _length: int):
                nonlocal calls_seen
                calls_seen += 1
                return object() if calls_seen == 2 else None

        tok = bg._SOLO_BATCH.set((_LatePeerService(), join_req, None))
        try:
            with ink_gen.speculation_mode_hook(seen_join.append):
                try:
                    ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=12, **common)
                    raise AssertionError("expected _JoinBatch")
                except bg._JoinBatch as joined:
                    promoted = joined.slot
        finally:
            bg._SOLO_BATCH.reset(tok)
        assert seen_join == ["block-drafter"] and promoted.live_speculation_mode == "block-drafter"

        declined_peer = bg._BatchSlot(
            bg.InklingBatchRequest(
                request_id="join-2", prompt_ids=(3, 4, 5, 6), max_tokens=6,
                sampler=SamplerConfig(temperature=0.0, presence_penalty=0.5), stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(), verify_rows=4, prompt_indexes=None,
        )
        bg._prefill_slot(rt, declined_peer)
        promoted.cache = rt.make_cache()
        rt.forward_ar(mx.array([list(promoted.prompt_ids) + list(promoted.tokens)], dtype=mx.int32), cache=promoted.cache)
        merged = merge_inkling_caches([promoted.cache, declined_peer.cache])
        promoted.cache = declined_peer.cache = None
        bg._step_batch_round(rt, [promoted, declined_peer], merged, effective_depth=2)
        assert seen_join == ["block-drafter", "off"]
    finally:
        mx.set_default_device(prev_device)
    assert mx.default_device() == prev_device


def test_inkling_openai_dispatch_and_stream_isolation(monkeypatch) -> None:
    from mtplx.models.inkling.generation import _SPECULATION_HOOK
    from mtplx.server import openai as srv

    reg = InFlightRegistry()
    for rid in ("ink-b1", "st-1", "st-2"):
        reg.register(InFlightHandle(request_id=rid, cancel_event=threading.Event(), started_s=time.time()))
    state = SimpleNamespace(
        runtime=SimpleNamespace(backend_id="inkling2_loop", dflash2=None, drafter=object(), mtp_enabled=True, tokenizer=None),
        dashboard=SimpleNamespace(in_flight=reg),
        args=SimpleNamespace(max_tokens=16, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, seed=7, draft_temperature=0.0),
        inkling_streams=None,
        context_window=1024,
        begin_foreground=lambda: None,
        end_foreground=lambda: None,
    )
    assert srv._in_flight_speculation_callback(state, "") is None
    assert srv._in_flight_speculation_callback(SimpleNamespace(), "ink-b1") is None

    submitted: list[object] = []

    class _FakeService:
        def submit(self, req):
            submitted.append(req)
            # No premature stamp at submit time (even when dflash2 is None).
            assert "executed_speculation_mode" not in {r["request_id"]: r for r in reg.snapshot()}["ink-b1"]
            req.speculation_callback("mtp")
            fut = SimpleNamespace(result=lambda: {"tokens": [1], "stats": {}, "elapsed_s": 0.01})
            return fut

    state.inkling_mtp_batch_service = _FakeService()
    from mtplx.sampling import SamplerConfig

    monkeypatch.setattr(srv, "_generation_params", lambda *_a, **_kw: (4, SamplerConfig(temperature=0.0), {}))
    monkeypatch.setattr(srv, "_resolve_seed", lambda *_a, **_kw: (7, True))
    monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: ())
    monkeypatch.setattr(srv, "_begin_smart_fan_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_end_smart_fan_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_resolve_draft_sampler_for_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_thinking_guard_config_for_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv, "_finalize_inkling_mtp_batch_generation", lambda _s, _p, gen, **_kw: gen)
    srv._run_inkling_mtp_batch_generation_dispatched(
        state, [1, 2, 3], response_id="ink-b1", kwargs={"max_tokens": 4, "temperature": 0.0},
    )
    assert len(submitted) == 1
    assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["ink-b1"] == "mtp"

    # Interleaved _inkling_stream_steps isolate per-request hooks and close cleanly out of context.
    class _FakeStream:
        def __init__(self, hook, mode: str):
            self.hook = hook
            self.mode = mode
            self.done = False
            self.closed = False
        def step(self):
            self.hook(self.mode)
            self.done = True
        def close(self):
            self.closed = True

    class _FakeCalls:
        def open_stream(self, _rt, _ids, **kw):
            return _FakeStream(_SPECULATION_HOOK.get(), kw["trace_label"])
        def finish_stream(self, _rt, _stream):
            return SimpleNamespace(tokens=[1], stats=SimpleNamespace(to_dict=lambda: {}))

    monkeypatch.setattr(srv, "_inkling_stream_calls", lambda: _FakeCalls())
    monkeypatch.setattr(srv, "_inkling_generate_kwargs", lambda kw: dict(kw))
    monkeypatch.setattr(srv, "_inkling_body_takes", lambda _n: False)
    g1 = srv._inkling_stream_steps(state, [1, 2], {"trace_label": "block-drafter"}, speculation_callback=srv._in_flight_speculation_callback(state, "st-1"))
    g2 = srv._inkling_stream_steps(state, [3, 4], {"trace_label": "mtp"}, speculation_callback=srv._in_flight_speculation_callback(state, "st-2"))
    r1, r2 = next(g1), next(g2)
    r1.stream.step()
    r2.stream.step()
    snap = {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}
    assert snap["st-1"] == "block-drafter" and snap["st-2"] == "mtp"
    g1.close()
    g2.close()


def test_inkling_service_snapshot_16_queue_and_cancelled_waiter_cpu() -> None:
    import mlx.core as mx
    from mtplx.models.inkling import batch_generation as bg
    from mtplx.sampling import SamplerConfig
    from mtplx.server import openai as srv

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rt = _make_cpu_inkling_fixture()
        reg = InFlightRegistry()
        all_ids = [f"ink16-{i}" for i in range(16)]
        cancel_events = {rid: threading.Event() for rid in all_ids}
        for rid in all_ids:
            reg.register(InFlightHandle(request_id=rid, cancel_event=cancel_events[rid], started_s=time.time()))

        state = SimpleNamespace(
            runtime=rt,
            allow_swap=True,
            dashboard=SimpleNamespace(in_flight=reg),
            args=SimpleNamespace(
                scheduler_mode="ar_batch",
                batching_preset="throughput",
                max_active_requests=8,
                decode_batch_max=8,
                batch_wait_ms=20.0,
                prefill_chunk_tokens=2048,
                generation_mode="mtp",
                experimental_mtp_cohorts=False,
            ),
        )
        service = bg.InklingMTPBatchService(
            state, decode_batch_max=8, batch_wait_s=0.0, depth=2, auto_schedule=False,
        )
        state.inkling_mtp_batch_service = service

        mid_capture: dict[str, object] = {}

        def on_tokens(_toks: list[int]) -> None:
            if mid_capture:
                return
            snap = service.snapshot()
            if snap["active"] != 8 or snap["pending"] != 8:
                return
            reg_by_id = {r["request_id"]: r for r in reg.snapshot()}
            if not all(reg_by_id[rid].get("executed_speculation_mode") == "block-drafter" for rid in snap["active_request_ids"]):
                return
            mid_capture["snap"] = snap
            mid_capture["sched"] = srv._mtplx_scheduler_state(state)
            mid_capture["reg_before"] = reg_by_id
            # Cancel and deregister one queued waiter while all 8 slots stay full.
            victim = snap["pending_request_ids"][-1]
            cancel_events[victim].set()
            reg.deregister(victim)
            mid_capture["victim"] = victim
            mid_capture["snap_after_cancel"] = service.snapshot()
            mid_capture["reg_after_cancel"] = {r["request_id"] for r in reg.snapshot()}

        futures = {
            rid: service.submit(
                bg.InklingBatchRequest(
                    request_id=rid,
                    prompt_ids=(2 + (i % 5), 4 + (i % 5), 6 + (i % 5)),
                    max_tokens=6,
                    sampler=SamplerConfig(temperature=0.0),
                    stop_token_ids=frozenset(),
                    token_callback=on_tokens,
                    speculation_callback=srv._in_flight_speculation_callback(state, rid),
                    cancel_event=cancel_events[rid],
                )
            )
            for i, rid in enumerate(all_ids)
        }

        pre = service.snapshot()
        assert pre["backend"] == "inkling2_loop"
        assert pre["active"] == 0 and pre["active_request_ids"] == []
        assert pre["pending"] == 16 and pre["pending_request_ids"] == all_ids

        while service.pump_once(wait=False):
            continue

        assert "snap" in mid_capture
        mid = mid_capture["snap"]
        assert mid["backend"] == "inkling2_loop"
        active_set, pending_set = set(mid["active_request_ids"]), set(mid["pending_request_ids"])
        assert len(active_set) == 8 and len(pending_set) == 8
        assert active_set.isdisjoint(pending_set) and (active_set | pending_set) == set(all_ids)
        assert mid_capture["sched"]["mtp_batch"]["active_request_ids"] == mid["active_request_ids"]
        assert mid_capture["sched"]["mtp_batch"]["pending_request_ids"] == mid["pending_request_ids"]
        reg_before = mid_capture["reg_before"]
        assert all(reg_before[rid].get("executed_speculation_mode") == "block-drafter" for rid in active_set)
        assert all("executed_speculation_mode" not in reg_before[rid] for rid in pending_set)

        victim = mid_capture["victim"]
        after = mid_capture["snap_after_cancel"]
        assert after["active"] == 8 and after["pending"] == 7
        assert len(after["pending_request_ids"]) == 7 and victim not in after["pending_request_ids"]
        assert (set(after["active_request_ids"]) | set(after["pending_request_ids"])) == mid_capture["reg_after_cancel"]

        for rid, fut in futures.items():
            if rid == victim:
                assert fut.exception(timeout=5.0) is not None
            else:
                assert fut.result(timeout=5.0)["completion_tokens"] == 6

        post = service.snapshot()
        assert post["active"] == 0 and post["active_request_ids"] == []
        assert post["pending"] == 0 and post["pending_request_ids"] == []
    finally:
        mx.set_default_device(prev_device)
    assert mx.default_device() == prev_device


def test_inkling_solo_spec_hook_adds_zero_abort_checks_cpu(monkeypatch) -> None:
    import mlx.core as mx

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from mtplx.models.inkling import generation as ink_gen
        from mtplx.sampling import SamplerConfig

        rt = _make_cpu_inkling_fixture()
        common = dict(
            sampler=SamplerConfig(temperature=0.0),
            depth=2,
            seed=7,
            stop_token_ids=frozenset(),
            token_callback=None,
            prefill_callback=None,
            session_bank=None,
            session_id=None,
            session_restore_mode="cold",
            session_template_hash=None,
            session_draft_head_identity=None,
            session_policy_fingerprint=None,
            capture_final_state=False,
            commit_prompt_state_to_bank=False,
            vision_splice=None,
            constraint=None,
            first_token_logprobs_top_k=None,
            store_prefix_snapshot=None,
        )

        def run_counted(*, max_tokens: int, use_hook: bool, trip_in_decode: bool = False):
            calls = 0
            seen: list[str | None] = []
            emitted_any = False

            def on_tokens(_toks: list[int]) -> None:
                nonlocal emitted_any
                emitted_any = True

            def counting_abort() -> bool:
                nonlocal calls
                calls += 1
                return trip_in_decode and emitted_any

            kw = {**common, "token_callback": on_tokens, "abort_check": counting_abort}
            if use_hook:
                with ink_gen.speculation_mode_hook(seen.append):
                    out = ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=max_tokens, **kw)
            else:
                out = ink_gen.generate(rt, [2, 3, 4, 5], max_tokens=max_tokens, **kw)
            return calls, seen, out

        # 1) Solo DFlash2: spec_hook adds zero extra abort_check() calls; real engine abort still halts early.
        base_dflash_calls, _, base_dflash_out = run_counted(max_tokens=8, use_hook=False)
        hook_dflash_calls, seen_dflash, hook_dflash_out = run_counted(max_tokens=8, use_hook=True)
        assert base_dflash_calls > 0
        assert hook_dflash_calls == base_dflash_calls
        assert seen_dflash[0] == "block-drafter"
        assert hook_dflash_out.tokens == base_dflash_out.tokens
        _, _, aborted_dflash = run_counted(max_tokens=8, use_hook=True, trip_in_decode=True)
        assert len(aborted_dflash.tokens) < len(base_dflash_out.tokens)

        # 2) Solo DSpark/MTP: spec_hook adds zero extra abort_check() calls; real engine abort still halts early.
        monkeypatch.setattr(ink_gen, "finish_prefill", lambda *_a, **_kw: None)
        base_mtp_calls, _, base_mtp_out = run_counted(max_tokens=6, use_hook=False)
        hook_mtp_calls, seen_mtp, hook_mtp_out = run_counted(max_tokens=6, use_hook=True)
        assert base_mtp_calls > 0
        assert hook_mtp_calls == base_mtp_calls
        assert seen_mtp[0] == "mtp"
        assert hook_mtp_out.tokens == base_mtp_out.tokens
        _, _, aborted_mtp = run_counted(max_tokens=6, use_hook=True, trip_in_decode=True)
        assert len(aborted_mtp.tokens) < len(base_mtp_out.tokens)
    finally:
        mx.set_default_device(prev_device)
    assert mx.default_device() == prev_device


def test_in_flight_speculation_callback_cancel_event_guards_both_server_paths(monkeypatch) -> None:
    import mlx.core as mx

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from mtplx.models.inkling.generation import _SPECULATION_HOOK
        from mtplx.sampling import SamplerConfig
        from mtplx.server import openai as srv
        from tests.test_server_openai import _fake_streaming_session_state

        # 1) Direct callback helper skips telemetry updates once cancel_event is set.
        reg = InFlightRegistry()
        ev_direct = threading.Event()
        reg.register(InFlightHandle(request_id="dir-1", cancel_event=ev_direct, started_s=time.time()))
        state_direct = SimpleNamespace(dashboard=SimpleNamespace(in_flight=reg))
        cb = srv._in_flight_speculation_callback(state_direct, "dir-1", cancel_event=ev_direct)
        assert cb is not None
        cb("block-drafter")
        assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["dir-1"] == "block-drafter"
        ev_direct.set()
        cb("off")
        assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["dir-1"] == "block-drafter"

        # 2) Batch dispatch passes current cancel_event to _in_flight_speculation_callback.
        ev_batch = threading.Event()
        reg.register(InFlightHandle(request_id="batch-cancel", cancel_event=ev_batch, started_s=time.time()))
        batch_state = SimpleNamespace(
            runtime=SimpleNamespace(backend_id="inkling2_loop", dflash2=None, drafter=object(), mtp_enabled=True, tokenizer=None),
            dashboard=SimpleNamespace(in_flight=reg),
            args=SimpleNamespace(max_tokens=16, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, seed=7, draft_temperature=0.0),
            inkling_streams=None,
            context_window=1024,
            begin_foreground=lambda: None,
            end_foreground=lambda: None,
        )

        class _CancelCheckService:
            def submit(self, req):
                assert req.cancel_event is ev_batch
                req.speculation_callback("mtp")
                assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["batch-cancel"] == "mtp"
                ev_batch.set()
                req.speculation_callback("off")
                assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["batch-cancel"] == "mtp"
                return SimpleNamespace(result=lambda: {"tokens": [1], "stats": {}, "elapsed_s": 0.01})

        batch_state.inkling_mtp_batch_service = _CancelCheckService()
        monkeypatch.setattr(srv, "_generation_params", lambda *_a, **_kw: (4, SamplerConfig(temperature=0.0), {}))
        monkeypatch.setattr(srv, "_resolve_seed", lambda *_a, **_kw: (7, True))
        monkeypatch.setattr(srv, "_default_stop_tokens", lambda _tok: ())
        monkeypatch.setattr(srv, "_begin_smart_fan_request", lambda *_a, **_kw: None)
        monkeypatch.setattr(srv, "_end_smart_fan_request", lambda *_a, **_kw: None)
        monkeypatch.setattr(srv, "_resolve_draft_sampler_for_request", lambda *_a, **_kw: None)
        monkeypatch.setattr(srv, "_thinking_guard_config_for_request", lambda *_a, **_kw: None)
        monkeypatch.setattr(srv, "_finalize_inkling_mtp_batch_generation", lambda _s, _p, gen, **_kw: gen)
        srv._run_inkling_mtp_batch_generation_dispatched(
            batch_state,
            [1, 2, 3],
            response_id="batch-cancel",
            kwargs={"max_tokens": 4, "temperature": 0.0, "cancel_event": ev_batch},
        )

        # 3) Solo/stream _run_generation_steps passes current cancel_event without invoking prefill_system_guard.
        ev_solo = threading.Event()
        reg.register(InFlightHandle(request_id="solo-cancel", cancel_event=ev_solo, started_s=time.time()))
        solo_state = _fake_streaming_session_state()
        solo_state.draft_sampler = None
        solo_state.requests_completed = 0
        solo_state.runtime.backend_id = "inkling2_loop"
        solo_state.runtime.drafter = SimpleNamespace(width=8)
        solo_state.dashboard = SimpleNamespace(in_flight=reg)
        guard_calls = 0

        def counting_guard():
            nonlocal guard_calls
            guard_calls += 1
            return False

        counting_guard.tripped = None
        counting_guard.shed = None
        counting_guard.trajectory = lambda: None
        monkeypatch.setattr(srv, "make_prefill_system_guard", lambda *_a, **_kw: counting_guard)

        solo_checked = False

        def fake_generate_mtpk(_rt, _prompt_ids, **_kw):
            nonlocal solo_checked
            hook = _SPECULATION_HOOK.get()
            assert hook is not None
            before = guard_calls
            hook("block-drafter")
            assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["solo-cancel"] == "block-drafter"
            ev_solo.set()
            hook("off")
            assert {r["request_id"]: r.get("executed_speculation_mode") for r in reg.snapshot()}["solo-cancel"] == "block-drafter"
            assert guard_calls == before
            solo_checked = True
            return SimpleNamespace(
                tokens=[1],
                text="a",
                stats=SimpleNamespace(to_dict=lambda: {"prompt_eval_time_s": 0.001, "cache_restore_time_s": 0.0, "generated_tokens": 1, "elapsed_s": 0.01, "tok_s": 100.0}),
                final_state=None,
                finish_reason="stop",
            )

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)
        srv._drive_generation_steps(
            solo_state,
            srv._run_generation_steps(
                solo_state,
                [1, 2, 3],
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=7,
                generation_mode="mtp",
                request_observability={"request_id": "solo-cancel"},
                cancel_event=ev_solo,
                stream_mode=False,
            ),
        )
        assert solo_checked
    finally:
        mx.set_default_device(prev_device)
    assert mx.default_device() == prev_device
