"""Regression tests for Issue #546 (host memory growth and cache reclamation)."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
import weakref

import mlx.core as mx
import pytest

import mtplx.a3b_compiled_target_prefix as a3b_tp
import mtplx.chat_encode_cache as chat_cache
import mtplx.context_copy as context_copy
import mtplx.generation as gen
import mtplx.graphbank as graphbank
import mtplx.qwen4_draft_program as q4_draft
import mtplx.qwen4_mtp_advance as q4_adv
import mtplx.qwen4_round_program as q4_round
from mtplx.kernels import launch_cuts, qsa_epilogue, qsa_indexer_select


def test_qsa_epilogue_compiles_once_across_many_row_counts(monkeypatch):
    qsa_epilogue._kernel.cache_clear()
    compiled_names: list[str] = []
    real_mk = mx.fast.metal_kernel

    def spy_mk(*args, **kwargs):
        compiled_names.append(str(kwargs.get("name") or (args[0] if args else "")))
        return real_mk(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", spy_mk)
    heads, dim = 4, 64
    table = qsa_epilogue.plain_table(mx.bfloat16)

    for rows in (1, 2, 3, 4, 7, 13, 17, 31):
        mx.random.seed(100 + rows)
        chunk = mx.random.normal((1, heads, rows, dim)).astype(mx.bfloat16)
        gate = mx.random.normal((1, rows, heads, dim)).astype(mx.bfloat16)
        got = qsa_epilogue.gated_output([chunk], gate, table=table)
        want = chunk.transpose(0, 2, 1, 3).reshape(1, rows, -1) * mx.sigmoid(
            gate.reshape(1, rows, -1)
        )
        mx.eval(got, want)
        assert launch_cuts.bits_equal(want, got)

    assert len(compiled_names) == 1
    assert "_r" not in compiled_names[0]


@pytest.mark.parametrize("single_pass_reg", ["1", "0"])
@pytest.mark.parametrize("mode", ["blocks", "dense_mask"])
def test_qsa_indexer_select_compiles_once_across_varying_lengths(
    monkeypatch, single_pass_reg, mode
):
    monkeypatch.setenv(qsa_indexer_select.ENV_SINGLE_PASS, single_pass_reg)
    qsa_indexer_select._selector_kernel.cache_clear()
    qsa_indexer_select._reg_selector_kernel.cache_clear()

    compiled_names: list[str] = []
    real_mk = mx.fast.metal_kernel

    def spy_mk(*args, **kwargs):
        compiled_names.append(str(kwargs.get("name") or (args[0] if args else "")))
        return real_mk(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", spy_mk)
    heads, head_dim, ratio, topk = 4, 64, 4, 8

    for blocks in (16, 32, 48, 64, 96, 128):
        total = blocks * ratio
        mx.random.seed(200 + blocks)
        q = mx.random.normal((1, 2, heads, head_dim)).astype(mx.float32)
        pooled = mx.random.normal((1, blocks, head_dim)).astype(mx.float32)
        out = qsa_indexer_select.qsa_indexer_select_metal(
            q,
            pooled,
            pos_start=total - 2,
            total_tokens=total,
            block_topk=topk,
            compress_ratio=ratio,
            logical_blocks=blocks,
            output_total_tokens=total if mode == "dense_mask" else None,
            mode=mode,
        )
        if mode == "dense_mask":
            mx.eval(out)
            assert out.shape == (1, 1, 2, total)
        else:
            ids, valid, scores = out
            mx.eval(ids, valid, scores)
            assert ids.shape == (2, topk)
            assert bool(mx.all(valid).item())

    assert len(compiled_names) == 1
    assert "_nrt_" in compiled_names[0]
    if mode == "dense_mask":
        assert "_trt_" in compiled_names[0]


def test_shared_verify_steps_lru_cap_and_clear(monkeypatch):
    saved = OrderedDict(graphbank._SHARED_VERIFY_STEPS)
    try:
        graphbank._SHARED_VERIFY_STEPS.clear()
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY_MAX_PROGRAMS", "2")

        class _DummyRuntime:
            pass

        rt = _DummyRuntime()
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4)
        monkeypatch.setattr(
            bank,
            "_make_verify_step",
            lambda length, *a, **kw: (lambda x: x + length),
        )
        monkeypatch.setattr(
            bank,
            "_traced_graph_identity",
            lambda key: key,
        )

        # Populate 3 distinct keys -> LRU cap of 2 evicts the first.
        k1 = (1, "v1", 0, False, None, (), None, False)
        k2 = (2, "v1", 0, False, None, (), None, False)
        k3 = (3, "v1", 0, False, None, (), None, False)
        bank._shared_or_new_verify_step(k1, 1, "v1")
        bank._shared_or_new_verify_step(k2, 2, "v1")
        assert len(graphbank._SHARED_VERIFY_STEPS) == 2
        # Touch k1 so k2 becomes least-recently-used.
        bank._shared_or_new_verify_step(k1, 1, "v1")
        bank._shared_or_new_verify_step(k3, 3, "v1")
        assert len(graphbank._SHARED_VERIFY_STEPS) == 2
        keys = [k[1] for k in graphbank._SHARED_VERIFY_STEPS.keys()]
        assert keys == [1, 3]
        assert bank.stats["shared_programs_retired"] >= 1

        dropped = graphbank.clear_shared_verify_steps(rt)
        assert dropped == 2
        assert len(graphbank._SHARED_VERIFY_STEPS) == 0
    finally:
        graphbank._SHARED_VERIFY_STEPS.clear()
        graphbank._SHARED_VERIFY_STEPS.update(saved)


def test_reclaim_host_caches_clears_all_process_and_runtime_caches():
    saved_verify = OrderedDict(graphbank._SHARED_VERIFY_STEPS)
    saved_a3b = dict(a3b_tp._SHARED_M2_STEPS)
    saved_rot = dict(gen._ROT_K5V4_UNPACK_CACHE)
    try:
        class _FakeSidecar:
            def __init__(self):
                self._hot = {1: b"row1", 2: b"row2"}

            def clear_hot_cache(self) -> int:
                n = len(self._hot)
                self._hot.clear()
                return n

        class _FakeModel:
            def __init__(self):
                self.sidecar = _FakeSidecar()
                self._decode_run_fns = {("k",): lambda x: x}
                self._staged_cleared = False

            def clear_host_caches(self) -> dict[str, int]:
                n_fns = len(self._decode_run_fns)
                self._decode_run_fns.clear()
                self._staged_cleared = True
                return {
                    "decode_run_fns": n_fns,
                    "staged_ple": 1,
                    "ple_hot_rows": self.sidecar.clear_hot_cache(),
                }

        class _FakeSite:
            def release_idle_temporaries(self) -> int:
                return 4096

        class _FakeRuntime:
            def __init__(self):
                self.model = _FakeModel()
                self._mtplx_qwen4_draft_programs = {("d",): object()}
                self._mtplx_qwen4_mtp_advance_program = object()
                self._mtplx_qwen4_round_programs = {("r",): object()}
                self._mtplx_qwen4_round_ple_aux_compiled = OrderedDict({(1, 4): object()})
                self._mtplx_qwen4_native_draft_site = _FakeSite()

        rt = _FakeRuntime()
        graphbank._SHARED_VERIFY_STEPS[(id(rt), "test")] = (object(), {}, weakref.ref(rt))
        a3b_tp._SHARED_M2_STEPS[(id(rt), "test")] = (object(), {}, weakref.ref(rt))
        chat_cache.GLOBAL_CHAT_ENCODE_CACHE.put("k_test", [1, 2, 3], {})
        chat_cache.GLOBAL_CHAT_SEGMENT_MEMO.put("s_test", [4, 5])
        idx = context_copy.NgramIndex(3, 4)
        idx.sync((1, 2, 3, 4, 5))
        context_copy.give_back_prompt_ngram_index(idx, (1, 2, 3, 4, 5))
        gen._ROT_K5V4_UNPACK_CACHE[128] = (mx.zeros((1,)),) * 6

        report = gen.reclaim_host_caches(rt)

        assert report["shared_verify_steps"] >= 1
        assert report["a3b_shared_steps"] >= 1
        assert report["chat_encode_entries"] >= 1
        assert report["chat_segment_entries"] >= 1
        assert report["prompt_ngram_indexes"] >= 1
        assert report["rot_k5v4_unpack_entries"] >= 1
        assert report["model_decode_run_fns"] == 1
        assert report["model_ple_hot_rows"] == 2
        assert report["qwen4_draft_programs"] == 1
        assert report["qwen4_mtp_advance_programs"] == 1
        assert report["qwen4_round_caches"] == 2
        assert report["released_temporary_bytes"] >= 4096

        assert len(rt.model._decode_run_fns) == 0
        assert len(rt.model.sidecar._hot) == 0
        assert len(rt._mtplx_qwen4_draft_programs) == 0
        assert rt._mtplx_qwen4_mtp_advance_program is None
        assert len(rt._mtplx_qwen4_round_programs) == 0
        assert len(rt._mtplx_qwen4_round_ple_aux_compiled) == 0
        assert chat_cache.GLOBAL_CHAT_ENCODE_CACHE.stats()["entries"] == 0
        assert chat_cache.GLOBAL_CHAT_SEGMENT_MEMO.stats()["entries"] == 0
        assert len(gen._ROT_K5V4_UNPACK_CACHE) == 0
    finally:
        graphbank._SHARED_VERIFY_STEPS.clear()
        graphbank._SHARED_VERIFY_STEPS.update(saved_verify)
        a3b_tp._SHARED_M2_STEPS.clear()
        a3b_tp._SHARED_M2_STEPS.update(saved_a3b)
        gen._ROT_K5V4_UNPACK_CACHE.clear()
        gen._ROT_K5V4_UNPACK_CACHE.update(saved_rot)


def test_admin_cache_clear_invokes_reclaim_host_caches_and_returns_report(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    from pathlib import Path
    import sys
    from fastapi.testclient import TestClient

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_server_openai import _fake_state
    from mtplx.server.openai import create_app

    state = _fake_state()
    seen_runtimes: list[object] = []

    def spy_reclaim(runtime=None):
        seen_runtimes.append(runtime)
        return {"shared_verify_steps": 3, "gc_collected": 7}

    monkeypatch.setattr(gen, "reclaim_host_caches", spy_reclaim)

    client = TestClient(create_app(state))
    resp = client.post("/admin/cache/clear")
    assert resp.status_code == 200
    payload = resp.json()
    assert seen_runtimes == [state.runtime]
    assert payload["host_caches_cleared"] == {
        "shared_verify_steps": 3,
        "gc_collected": 7,
    }


def test_admin_cache_clear_lets_go_of_the_beginnings_agents_shared():
    """The beginning several agents have in common is kept in a store of its own, which "Clear" did not know: 0.4 GB
    of Qwen4 35B stayed after the last chat. One that a running agent reads stays."""

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from mtplx.batching.cow_prefix import CowPrefixStore, PrefixIdentityKey
    from mtplx.server.openai import create_app
    from test_server_openai import _fake_state

    state, store = _fake_state(), CowPrefixStore()
    left, read = (
        PrefixIdentityKey(token_prefix_hash=name, prefix_tokens=256, execution_profile_digest="p") for name in ("left", "read")
    )
    for beginning in (left, read):
        store.publish(beginning, [object()], bytes_per_page_override=1024)
    lease, state.v3_cow_prefix_store = store.acquire_lease(read, slot_id=1), store

    answer = TestClient(create_app(state)).post("/admin/cache/clear").json()
    assert answer["shared_beginnings_bytes"] == 1024
    assert store.lookup(left) is None and store.lookup(read) is not None
    lease.release()


def test_admin_cache_clear_reclaims_safely_for_non_runtime_mock_state(monkeypatch):
    pytest.importorskip("fastapi")
    from pathlib import Path
    import sys
    from fastapi.testclient import TestClient

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_server_openai import _fake_state
    from mtplx.server.openai import create_app

    state = _fake_state()
    delattr(state, "runtime")
    delattr(state, "lock")
    seen_runtimes: list[object] = []

    def spy_reclaim(runtime=None):
        seen_runtimes.append(runtime)
        return {"shared_verify_steps": 0, "gc_collected": 1}

    monkeypatch.setattr(gen, "reclaim_host_caches", spy_reclaim)

    client = TestClient(create_app(state))
    resp = client.post("/admin/cache/clear")
    assert resp.status_code == 200
    payload = resp.json()
    assert seen_runtimes == [None]
    assert payload["host_caches_cleared"] == {
        "shared_verify_steps": 0,
        "gc_collected": 1,
    }


def test_admin_cache_clear_skips_host_reclaim_when_model_lock_busy(monkeypatch):
    pytest.importorskip("fastapi")
    from pathlib import Path
    import sys
    from fastapi.testclient import TestClient

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_server_openai import _fake_state
    import mtplx.server.openai as openai_mod

    state = _fake_state()
    called = False

    def spy_reclaim(runtime=None):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(gen, "reclaim_host_caches", spy_reclaim)
    monkeypatch.setattr(
        openai_mod,
        "_clear_mlx_cache_after_request",
        lambda *_a, **_kw: {"cleared": False, "reason": "model_lock_busy"},
    )

    state.lock.acquire()
    try:
        client = TestClient(openai_mod.create_app(state))
        resp = client.post("/admin/cache/clear")
        assert resp.status_code == 200
        payload = resp.json()
        assert called is False
        assert payload["host_caches_cleared"] == {
            "skipped": True,
            "reason": "model_lock_busy",
        }
    finally:
        state.lock.release()


def test_admin_cache_clear_serializes_through_model_scheduler_without_racing_step(
    monkeypatch,
):
    pytest.importorskip("fastapi")
    from pathlib import Path
    import sys
    import threading
    from fastapi.testclient import TestClient

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_server_openai import _fake_state
    from mtplx.model_scheduler import ModelWorkScheduler
    import mtplx.server.openai as openai_mod

    class _FakeQwen4Model:
        def __init__(self):
            self._last_widened = None
            self.clear_calls = 0

        def clear_host_caches(self) -> dict[str, int]:
            self.clear_calls += 1
            self._last_widened = None
            return {"decode_run_fns": 0, "staged_ple": 0, "ple_hot_rows": 0}

    state = _fake_state()
    model = _FakeQwen4Model()
    state.runtime.model = model
    scheduler = ModelWorkScheduler(name="test-admin-clear-race", idle_grace_s=0.01)
    state.model_scheduler = scheduler

    reclaim_queued = threading.Event()
    real_submit_fg = scheduler.submit_foreground

    def spy_submit_fg(*args, **kwargs):
        fut = real_submit_fg(*args, **kwargs)
        if kwargs.get("batch_key") == "admin.cache_clear":
            reclaim_queued.set()
        return fut

    monkeypatch.setattr(scheduler, "submit_foreground", spy_submit_fg)

    monkeypatch.setattr(
        openai_mod,
        "_clear_mlx_cache_after_request",
        lambda *_a, **_kw: {"cleared": True, "reason": "admin_cache_clear"},
    )

    events: list[str] = []
    reclaim_meta: dict[str, object] = {}
    real_reclaim = gen.reclaim_host_caches

    def spy_reclaim(runtime=None):
        reclaim_meta["thread_id"] = threading.get_ident()
        reclaim_meta["lock_held"] = bool(state.lock.locked())
        events.append("reclaim_start")
        out = real_reclaim(runtime)
        events.append("reclaim_end")
        return out

    monkeypatch.setattr(gen, "reclaim_host_caches", spy_reclaim)

    sentinel = object()
    step_mid_forward = threading.Event()
    allow_step_resume = threading.Event()
    step_widened_after: list[object] = []

    def synthetic_v3_step():
        # Mirrors V3ServerSchedulerAdapter._owner_pump: executes on the
        # ModelWorkScheduler owner thread WITHOUT holding state.lock.
        assert not state.lock.locked()
        events.append("step_start")
        model._last_widened = sentinel
        step_mid_forward.set()
        assert allow_step_resume.wait(timeout=5.0)
        widened_after = model._last_widened
        step_widened_after.append(widened_after)
        events.append("step_end")
        return widened_after

    try:
        step_fut = scheduler.submit_foreground(
            synthetic_v3_step, batch_key="v3.scheduler"
        )
        assert step_mid_forward.wait(timeout=5.0)

        client = TestClient(openai_mod.create_app(state))
        http_result: dict[str, object] = {}

        def call_admin_clear():
            resp = client.post("/admin/cache/clear")
            http_result["status_code"] = resp.status_code
            http_result["payload"] = resp.json()

        http_thread = threading.Thread(target=call_admin_clear, daemon=True)
        http_thread.start()

        # Wait until /admin/cache/clear has queued its owner job behind the
        # active V3 step (without mutating _last_widened while mid-step).
        assert reclaim_queued.wait(timeout=5.0)
        assert scheduler.foreground_pending() >= 1
        assert model._last_widened is sentinel
        assert model.clear_calls == 0

        allow_step_resume.set()
        assert step_fut.result(timeout=5.0) is sentinel
        http_thread.join(timeout=5.0)
        assert not http_thread.is_alive()

        assert http_result["status_code"] == 200
        assert step_widened_after == [sentinel]
        assert model._last_widened is None
        assert model.clear_calls == 1
        assert reclaim_meta["thread_id"] == scheduler.owner_thread_id
        assert reclaim_meta["lock_held"] is True
        assert events == ["step_start", "step_end", "reclaim_start", "reclaim_end"]
    finally:
        allow_step_resume.set()
        scheduler.shutdown(wait=True, cancel_futures=True)


def test_admin_cache_clear_times_out_cleanly_when_model_scheduler_busy(monkeypatch):
    from pathlib import Path
    import sys
    import threading

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_server_openai import _fake_state
    from mtplx.model_scheduler import ModelWorkScheduler
    import mtplx.server.openai as openai_mod

    state = _fake_state()
    scheduler = ModelWorkScheduler(name="test-admin-clear-timeout", idle_grace_s=0.01)
    state.model_scheduler = scheduler

    reclaim_called = threading.Event()
    monkeypatch.setattr(
        gen,
        "reclaim_host_caches",
        lambda *_a, **_kw: (reclaim_called.set(), {})[1],
    )

    started = threading.Event()
    release = threading.Event()

    def slow_owner_step():
        started.set()
        release.wait(timeout=5.0)

    try:
        step_fut = scheduler.submit_foreground(slow_owner_step, batch_key="v3.scheduler")
        assert started.wait(timeout=5.0)

        result = openai_mod._reclaim_host_caches_for_admin(
            state,
            mlx_cleanup={"cleared": True, "reason": "admin_cache_clear"},
            wait_s=0.1,
        )
        assert result == {
            "skipped": True,
            "reason": "model_scheduler_busy",
        }
        # State lock must never be left held on timeout.
        assert not state.lock.locked()

        release.set()
        step_fut.result(timeout=5.0)
        # Cancelled queued job must not run after the step completes.
        assert not reclaim_called.is_set()
    finally:
        release.set()
        scheduler.shutdown(wait=True, cancel_futures=True)
