"""Rehearsals: what the idle server proves before anyone waits for it. No GPU, no model."""

from __future__ import annotations

import json
import math
import random
import threading
import time
from functools import partial
from itertools import product
from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.rehearsal as rehearsal
import mtplx.server.openai as server
from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter
from test_background_warmup import FakeScheduler, make_state


@pytest.fixture(autouse=True)
def _no_lane_steps_from_other_tests(monkeypatch):
    monkeypatch.setattr(rehearsal, "STEPS", [])


@pytest.fixture(autouse=True)
def _ready_long_ago(monkeypatch):
    plan = server._BackgroundWarmup.__init__

    def begin(self, *args):
        plan(self, *args)
        self._ready_at = 0.0

    monkeypatch.setattr(server._BackgroundWarmup, "__init__", begin)


def _walk(widths, compiled_after=4, **kw):
    """Run a walk against a stand-in engine that proves a step on its n-th call."""
    walk, calls, order = rehearsal.Walk(widths, **kw), {}, []
    while (width := walk.next()) is not None:
        step = (None if walk.opening else walk._last, width)
        calls[step] = calls.get(step, 0) + 1
        order.append(step)
        walk.saw(width, calls[step] >= compiled_after)
    return walk, order


def test_a_walk_proves_every_round_an_answer_can_take():
    walk, order = _walk((8, 4))
    assert walk.proved
    assert set(order) == {(None, 8), (None, 4), (8, 8), (8, 4), (4, 8), (4, 4)}
    # A fresh answer opens at the widest and stays there: that comes first.
    assert order[:8] == [(None, 8)] * 4 + [(8, 8)] * 4
    assert _walk((3,))[0].proved


def test_a_walk_proves_copied_rounds_before_the_last_round_of_a_capped_answer():
    walk, order = _walk((3, 2), copied=range(6, 1, -1))
    assert walk.proved
    copied = [(-w, -w) for w in (6, 5, 4, 3, 2)]
    assert order[:8] == [(None, 3)] * 4 + [(3, 3)] * 4
    assert set(order) >= {*copied, (3, 2), (2, 3), (2, 2), (None, 2)}
    assert [order.index(pair) for pair in copied] == sorted(order.index(pair) for pair in copied)
    assert order.index(copied[-1]) < order.index((3, 2))
    # One round to get there, then the width itself until it is live.
    assert sum(width == -6 for _, width in order) == 5


def test_a_copied_round_that_takes_open_rows_over_is_proven_after_each_width_and_each_width_after_it():
    """8 copied rows between rounds of 4 are programs of their own on an M1 to M4. 24 rows take nothing over."""

    walk, order = _walk((4,), copied=(8, 24), block=8)
    assert walk.proved and {(4, -8), (-8, 4), (-8, -8), (-24, -24)} <= set(order)
    walk, order = _walk((4,), copied=(8, 24))
    assert walk.proved and (-8, -8) in order and (4, -8) in order and order.count((-8, 4)) <= 1


@pytest.mark.parametrize("refused, ready", [((4, 2), True), ((2, None), True), ((8, -8), False), ((-24, -24), False)], ids=str)
def test_copied_rounds_are_ready_when_only_a_drafted_one_is_refused(refused, ready):
    """A check of two rows that the engine declines is slower for its own rounds. It says nothing about the copied ones."""

    walk = rehearsal.Walk((8, 4, 2), copied=(8, 24), block=8)
    while (width := walk.next()) is not None:
        walk.saw(width, (None if walk.opening else walk._last, width) not in (refused, refused[::-1]))
    assert not walk.proved and walk.copies_proved == ready
    assert not rehearsal.Walk((8, 4)).copies_proved  # nothing was to be copied


def test_a_walk_gives_up_on_a_round_the_engine_refuses():
    walk, order = _walk((8, 4), compiled_after=99)
    assert not walk.proved and len(walk.unproved) == 6
    assert len(order) <= 6 * rehearsal.PAIR_ROUNDS + 6


def test_a_walk_ends_when_its_time_is_up():
    walk = rehearsal.Walk((8, 4), until=0.0)
    assert walk.next() is None and not walk.proved
    with rehearsal.rehearsing(0, seconds=0.0) as before_ready:
        assert before_ready.held == 0 and before_ready.start((8, 4)).next() is None


def test_a_first_start_that_reads_its_prompt_slowly_keeps_its_rehearsals(monkeypatch):
    # Nano's first start: the prompt's kernels took longer to build than the stop flag allowed. The
    # warm-up before ready was thrown away, and with it every idle rehearsal of that session.
    clock = [100.0]
    monkeypatch.setattr(rehearsal, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda _state: (lambda tokens: 2048, (2048,)))
    monkeypatch.setattr(server, "_rehearsal_steps", lambda _state, sizes: [])
    monkeypatch.setattr(server, "_prewarm_gqa_packed_pipelines", lambda: True)
    monkeypatch.setenv("MTPLX_WARMUP_LADDER", "16")

    def generation(_state, prompt_ids, *, cancel_event, token_callback=None, **_):
        clock[0] += 60.0
        if cancel_event.is_set():
            raise server._StreamCancelled("during the prompt")
        token_callback([1])
        clock[0] += 4.0
        assert not cancel_event.is_set()
        clock[0] += 2.0
        assert cancel_event.is_set()  # nobody started a walk: this lane would write without end
        rehearsal.active().start((4,))
        assert not cancel_event.is_set()
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generation)
    status = server._run_startup_warmup(make_state(FakeScheduler()))
    assert status["error"] is None and status["ran"] is True
    assert status["background"]["state"] == "pending"


@pytest.mark.parametrize("model, takes, tried, seconds", [
    ("the 35B", 0.6, [0, "T 0", 2696, 6792], [0.667, 0.7, 0.8]), ("the 35B on an M5", 0.6, [0, "T 0", 2016, 6792], [0.667, 0.7, 0.8]),
    ("the 35B", 1.2, [0, "T 0", 2696], [0.667, 0.4]), ("the 35B", 2.1, [0, "T 0"], [0.667]),  # no slow Mac waits for all of them
    ("Nano", 0.6, [0, 2696], [2.0]), ("a smaller pack", 0.6, [0], [])])
def test_the_start_proves_the_sizes_a_first_answer_grows_through(monkeypatch, model, takes, tried, seconds):
    # Somebody asks the moment the server is ready. The answer went over 2,048 tokens before the server was ever idle,
    # and stood still for half a second while the check learned its next size. So did a coding tool's first request,
    # which asks for temperature 0.
    clock, ran = [100.0], []
    monkeypatch.setattr(server, "time", SimpleNamespace(
        perf_counter=lambda: clock[0], time=time.time, monotonic=time.monotonic, sleep=time.sleep))
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda _state: (lambda tokens: 4096, (2048, 4096)))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda *_: "35B" in model)
    monkeypatch.setenv("MTPLX_QSA_GATHER_MIN_CONTEXT", "2048" if "M5" in model else "4096")
    monkeypatch.setattr(server, "_prewarm_gqa_packed_pipelines", lambda: True)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda _state: [])

    def generation(_state, _prompt_ids, *, temperature, **_):
        now = rehearsal.active()
        ran.append((now.context if temperature else "T 0", round(now.seconds, 3)))
        clock[0] += takes
        if now.context in (2016, 2696):
            raise server.HTTPException(status_code=507, detail="insufficient memory")  # may not cost the start anything
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generation)
    state = make_state(FakeScheduler())
    if model == "Nano":
        state.runtime.backend_id = "nemochonk"
    status = server._run_startup_warmup(state)
    assert [context for context, _ in ran] == tried
    assert ran[0][1] == server.START_REHEARSAL_S
    assert [left for _, left in ran[1:]] == seconds
    assert status["error"] is None and status["ran"] and status["background"]["state"] == "pending"
    if 2016 in tried or 2696 in tried:
        assert "507" in status["before_ready"][f"an answer up to {16384 if model == 'Nano' else 4096} tokens"]["error"]


@pytest.mark.parametrize("asked, heads, drafts", [
    ({}, True, True), ({"generation_mode": "ar"}, True, False), ({"speculation": "off"}, True, False), ({}, False, False)],
    ids=["as shipped", "drafting switched off", "speculation off", "started without its drafting part"])
def test_a_start_with_drafting_switched_off_writes_no_invented_answer(monkeypatch, asked, heads, drafts):
    """A trial ends once its drafted rounds are proved. Without any it wrote on and on, and the server never said "ready"."""

    asked_for = []
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda *_: True)
    monkeypatch.setattr(server, "_prewarm_gqa_packed_pipelines", lambda: True)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda _state: [])
    monkeypatch.setattr(server, "_run_generation", lambda _state, _prompt, **how: asked_for.append(
        (how["max_tokens"], rehearsal.active() is not None)) or {"stats": {}})
    state = make_state(FakeScheduler(), **asked)
    state.runtime.mtp_enabled, state.runtime.model_path = heads, "the 35B"
    status = server._run_startup_warmup(state)
    assert status["ran"] and status["error"] is None
    assert asked_for[0] == ((None, True) if drafts else (state.args.warmup_tokens, False)) and (len(asked_for) > 1) == drafts, asked_for
    assert bool([s for s in status["background"]["steps"] if s["kind"] == "rehearsal"]) == drafts


@pytest.mark.parametrize("edge", [2048, 4096])  # tokens from which attention reads chosen rows: on an M5, on M1 to M4
def test_a_trial_stands_on_every_memory_a_chat_meets(monkeypatch, edge):
    """On an M5 no chat opens on 4,096 rows: a short one grows into them. No trial did, however long the server was idle,
    and the first answer over 2,048 tokens learned its checks while somebody read it."""

    from mtplx.block_draft import serve_loop
    from mtplx.graphbank import promote_kv_cache_offsets
    from mtplx.models.qwen4_exp import QSACache

    monkeypatch.setenv("MTPLX_QSA_GATHER", "1")
    monkeypatch.setenv("MTPLX_QSA_GATHER_MIN_CONTEXT", str(edge))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda *_: True)
    args = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=2048, max_position_embeddings=262144)
    rt = SimpleNamespace(model=SimpleNamespace(args=args), config={"text_config": vars(args)})

    class Chat(serve_loop.BlockDraftTargetAdapter):
        """The memory of a chat that opens with ``length`` tokens, without a model."""

        length, block_size, is_widened, smode_session, _context_window = 0, 8, True, None, 262144
        _state_plan, _cached_min_cap, _cap_epoch = [(0, "qsa", 1)], 0, 0

        def __init__(self, length):
            entry, self.rt, self.length, self._cap_sig_cache = QSACache(4), rt, length, {}
            entry.kv.keys = entry.kv.values = mx.zeros((1, 2, length, 8))
            entry.kv.offset, entry.raw_keys = length, mx.zeros((1, length, 16))
            entry.pooled, entry.pooled_len = mx.zeros((1, length // 4, 16)), length // 4
            reserve, plan = self._build_qsa_capacity_plan(length, 1024)
            self.cache = [entry]
            promote_kv_cache_offsets(self.cache, reserve_tokens=reserve, preserve_paged=True,
                                     qsa_capacity_bucket=serve_loop._QSA_CAPACITY_BUCKET, qsa_capacity_plan=plan)

        def _invalidate_layout_caches(self):
            self._cap_sig_cache, self._cached_min_cap = {}, 0

        def stands_on(self, until, past=0):
            met = set()
            for self.length in range(self.length, until, 4):
                self._ensure_verify_capacity(8)
                self._cap_sig_cache.clear()
                met |= {self._cache_capacity_signature(width=8)} if self.length >= past else set()
            return met

    monkeypatch.setattr(serve_loop, "_make_shadow_cache", lambda *_: None)
    monkeypatch.setattr(serve_loop, "_clear_shadow_refs", lambda *_: None)
    with mx.stream(mx.cpu):
        proved = set()
        for rows in (2048, 4096, 8192):
            context, reserve, past = server._rehearsal_chat(SimpleNamespace(runtime=rt), rows)
            assert not reserve or serve_loop.bank_rows(context, reserve) == 2048
            one = Chat(context + 24).stands_on(max(context, past) + 40, past)
            assert len(one) == 1 and not one & proved  # each trial one memory of its own
            proved |= one
        for opens_with in (40, 1244, 2696, 2944, 6792):
            assert Chat(opens_with).stands_on(8180) <= proved, opens_with


def test_only_the_thread_that_rehearses_sees_the_rehearsal():
    assert rehearsal.active() is None
    with rehearsal.rehearsing(4096) as mine:
        assert rehearsal.active() is mine and mine.context == 4096
    assert rehearsal.active() is None


def test_invented_tokens_do_not_repeat_a_phrase():
    ids = rehearsal.invented_tokens(4096)
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    assert len(set(grams)) == len(grams)


def test_a_stretched_cache_holds_the_whole_chat():
    from mtplx.models.nemochonk import NemoChonkDSACache
    from mtplx.models.qwen4_exp import QSACache

    def layer_of_24():
        entry = QSACache(4)
        entry.kv.keys = entry.kv.values = mx.random.normal((1, 2, 256, 8))
        entry.kv.offset, entry.raw_keys = 24, mx.random.normal((1, 256, 16))
        entry.pooled, entry.pooled_len = mx.random.normal((1, 64, 16)), 6
        return entry

    with mx.stream(mx.cpu):
        entry = layer_of_24()
        first = mx.array(entry.kv.keys[:, :, :24])
        recurrent = SimpleNamespace(cache=[None, None])
        assert rehearsal.stretch([entry, recurrent], 5001) == 5000
        nano = NemoChonkDSACache(head_dim=256, index_head_dim=128, dense_limit=2048)
        nano.append_indexer_rows(mx.ones((1, 24, nano.idx_row_width), dtype=mx.uint8))
        nano.append_kv_rows(mx.ones((1, 24, nano.kv_row_width), dtype=mx.uint8))
        assert rehearsal.stretch([nano], 3000) == 3000
        assert nano.offset == nano.idx_offset == 3000 and mx.all(nano.kv_cache[:, :3000] == 1).item()
        assert entry.offset == 5000 and entry.pooled_len == 1250
        assert entry.kv.keys.shape[2] == entry.raw_keys.shape[1] == 5000
        assert mx.array_equal(entry.kv.keys[:, :, 24:48], first)
        # With room for what comes next, and a message that arrives after the first layer.
        layers = [layer_of_24(), layer_of_24(), layer_of_24()]
        asked = iter([False, True])
        assert rehearsal.stretch(layers, 5001, 8192, lambda: next(asked)) == 0
        assert [layer.offset for layer in layers] == [5000, 24, 24]
        assert rehearsal.stretch(layers[1:], 5001, 8192) == 5000
        for layer in layers:
            assert layer.kv.keys.shape[2] == layer.kv.values.shape[2] == layer.raw_keys.shape[1] == 8192
            assert layer.pooled.shape[1] == 2048 and layer.pooled_len == 1250
        # A layer it does not know: nothing is touched.
        assert rehearsal.stretch([SimpleNamespace(offset=3)], 5000) == 0


@pytest.mark.parametrize("context, rows", [(6, 2048), (2000, 2048), (3000, 4096), (6000, 8192), (12_000, 16384), (24_000, 32768), (40_000, 49152)])
def test_a_chat_opens_on_the_sizes_it_grows_through(context, rows, monkeypatch):
    monkeypatch.setenv("MTPLX_QSA_GATHER", "1")
    adapter = SimpleNamespace(
        block_size=8, is_widened=True, smode_session=None, rt=SimpleNamespace(model=None), _context_window=1 << 20,
        _next_power_of_two_bucket=BlockDraftTargetAdapter._next_power_of_two_bucket)
    for answer in (200, 1 << 20):
        if context + answer > rows and context + 1200 > rows:
            continue
        _, plan = BlockDraftTargetAdapter._build_qsa_capacity_plan(adapter, context, answer + 8)
        assert plan.rows(context, 4) == rows
    grown = BlockDraftTargetAdapter._next_power_of_two_bucket(rows + 8, rows, base_step=2048)
    assert grown in (4096, 8192, 16384, 32768, 49152, 65536)


def test_the_idle_server_rehearses_first_and_right_after_a_turn(monkeypatch):
    ran = []
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, (2048, 16384)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [512])

    def generate(state, prompt_ids, **kwargs):
        now = rehearsal.active()
        ran.append(None if now is None else now.context)
        if now is not None:
            now.walk, now.held = SimpleNamespace(proved=True), now.context
        return {"tok_s": 1.0, "stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    state = make_state(scheduler)
    status = {}
    warming = server._BackgroundWarmup(state, status, [1, 2, 3])
    assert [s["kind"] for s in warming.steps] == ["rehearsal", "rehearsal", "ladder"]
    warming.submit(0)
    scheduler.drain()
    assert ran[:2] == [0, 14_336] and None in ran
    assert [s["state"] for s in status["background"]["steps"][:2]] == ["ok", "ok"]
    # A second after a turn a rehearsal may run; the prompt ladder waits its minute and a half.
    assert warming._idle_grace_s("rehearsal") <= 5.0 < warming._idle_grace_s("ladder")


@pytest.mark.parametrize("sizes, ladder, waits", [((2048,), [], True), ((), [512], False)])
def test_the_first_message_after_ready_meets_no_rehearsal(sizes, ladder, waits, monkeypatch):
    ran, deferred = [], []
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, sizes) if sizes else None)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: ladder)
    monkeypatch.setattr(server, "_run_generation", lambda state, prompt_ids, **kwargs: ran.append(1) or {"stats": {}})
    monkeypatch.setattr(server._BackgroundWarmup, "_defer_step", lambda self, index, wait_s: deferred.append(wait_s))
    scheduler = FakeScheduler()
    warming = server._BackgroundWarmup(make_state(scheduler), {}, [1])
    warming._ready_at = time.time()
    warming.submit(0)
    scheduler.drain()
    assert bool(deferred) == waits and bool(ran) != waits
    if waits:
        assert 0.8 < deferred[0] <= warming._idle_grace_s("rehearsal") <= 1.0
        warming._ready_at -= 5.0
        warming.submit(0)
        scheduler.drain()
        assert ran


@pytest.mark.parametrize("raises", [True, False], ids=["a lane that raises", "the block drafter, which ends its answer"])
def test_a_rehearsal_that_met_a_request_goes_on_later(monkeypatch, raises):
    """On the block drafter's lane it stood at "incomplete" for good: the first question after a start left the 35B
    without its sizes of 2,048 and 32,768 rows for the whole session."""

    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, (2048,)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    calls, waiting = [], []
    monkeypatch.setattr(server, "_request_waiting", lambda state: bool(waiting) and waiting.pop())

    def generate(state, prompt_ids, **kwargs):
        calls.append(1)
        rehearsal.active().walk = SimpleNamespace(proved=len(calls) == 12)  # more interruptions than the prompt ladder forgives
        if len(calls) == 12:
            return {"stats": {"finish_reason": "length"}}
        if raises:
            raise server._StreamCancelled()
        waiting.append(True)
        return {"stats": {"finish_reason": "cancelled"}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    status = {}
    warming = server._BackgroundWarmup(make_state(scheduler), status, [1])
    warming.submit(0)
    scheduler.drain()
    assert len(calls) == 12
    assert status["background"]["state"] == "done"
    assert status["background"]["steps"][0]["state"] == "ok" and status["background"]["steps"][0]["yields"] == 11


def test_a_chat_that_outgrows_the_prepared_sizes_gets_the_next_one(monkeypatch):
    from mtplx.block_draft.serve_loop import bank_rows

    contexts = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 16384, 32768)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        contexts.append(rehearsal.active().context)
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    warming = server._BackgroundWarmup(make_state(scheduler), {}, [1])
    warming.submit(0)
    scheduler.drain()
    assert len(contexts) == 3
    warming.follow(12_000)  # inside a proved size, and so is the one after it
    scheduler.drain()
    assert len(contexts) == 3
    warming.follow(30_000)
    warming.follow(31_000)
    scheduler.drain()
    assert [bank_rows(c) for c in contexts[3:]] == [49152]


def test_a_moved_slider_leaves_no_chat_without_its_sizes(monkeypatch):
    """The temperature and the number of drafts are in a step's key. What the start proved is of no use after the app has
    moved one, so the sizes a chat is in and grows into are proved again: once, in the next pause."""

    ran = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192, 12288)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        ran.append((rehearsal.active().context // 4096 * 4096 + 4096, kwargs["temperature"]))
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    state = make_state(scheduler)
    warming = server._BackgroundWarmup(state, {}, [1])
    warming.submit(0)
    scheduler.drain()
    warming.follow(3000)
    scheduler.drain()
    assert ran == [(4096, 0.6), (8192, 0.6), (12288, 0.6)]
    ran.clear()
    state.args.temperature = server._coerce_setting("temperature", 0.6000000000000001)  # as the app's slider sends 0.6
    warming.follow(3000)
    scheduler.drain()
    assert ran == []
    state.args.temperature = 0.8
    for _ in range(2):
        warming.follow(3000)
        scheduler.drain()
    assert ran == [(4096, 0.8), (8192, 0.8)]


def test_a_server_started_with_a_sliders_number_prepares_what_agents_ask_for(monkeypatch):
    """The app starts the server with 0.9500000000000001, nineteen steps of its slider. A request's numbers are rounded.
    The idle server's groups read the start's own: every size of a group was proved for a number nobody asks for."""

    from test_client_sampling_controls import _params_state

    from mtplx.batching import group_rehearsal, qwen4_mtp

    args = server.parse_args(["--model", "/no/such/pack", "--temperature", "0.6000000000000001", "--top-p", "0.9500000000000001",
                              "--draft-temperature", "0.7000000000000001", "--draft-top-p", "0.9500000000000001"])
    assert (args.temperature, args.top_p, args.draft_temperature, args.draft_top_p) == (0.6, 0.95, 0.7, 0.95)
    state = _params_state()
    state.args.temperature, state.args.top_p, state.args.top_k = args.temperature, args.top_p, 20
    monkeypatch.setattr(qwen4_mtp, "runner_of", lambda driver: SimpleNamespace(disabled=False))
    state.v3_scheduler = SimpleNamespace(max_lanes=8, scheduler=SimpleNamespace(
        hooks=SimpleNamespace(qwen4_driver=SimpleNamespace(_has_mtp=lambda: True))))
    idle = group_rehearsal._lane(state)[4]
    asked = {"none": (None, None), "the server's": (state.args.temperature, state.args.top_p), "its own": (0.6, 0.95)}
    for temperature, top_p in asked.values():
        agent = server._generation_params(
            state, prompt_token_count=10, max_tokens=None, temperature=temperature, top_p=top_p, top_k=20)[1]
        assert server._qwen4_sampler_key(idle) == server._qwen4_sampler_key(agent)


@pytest.mark.parametrize("model", ["the 35B", "Nano", "a smaller pack"])
def test_temperature_0_finds_its_sizes_ready(model, monkeypatch):
    """Its check has kernels of its own. The 35B and Nano prove them after every start, before the groups of many agents. The
    packs of small Macs do once a chat has asked for it: a second plan of nine sizes is half a minute of full load on an M1."""

    ran = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192, 12288)))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: model == "the 35B")
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    rehearsal.add("several agents", 20, lambda state, stop: ran.append("agents") or True)

    def generate(state, prompt_ids, **kwargs):
        ran.append((rehearsal.active().context // 4096 * 4096 + 4096, kwargs["temperature"]))
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    state, ahead = make_state(scheduler), model != "a smaller pack"
    if model == "Nano":
        state.runtime.backend_id = "nemochonk"
    warming = server._BackgroundWarmup(state, {}, [1])
    warming.submit(0)
    scheduler.drain()
    usual, greedy = [(4096, 0.6), (8192, 0.6), (12288, 0.6)], [(4096, 0.0), (8192, 0.0), (12288, 0.0)]
    assert ran == [*usual, *(greedy if ahead else ()), "agents"]
    ran.clear()
    for _ in range(2):
        warming.follow(5000, sampler=(0, 1.0, 0))  # the size it is in and the next one, then the others
        scheduler.drain()
    assert ran == ([] if ahead else [greedy[1], greedy[2], greedy[0]])
    ran.clear()
    warming.follow(5000, sampler=(0.7, 0.8, 20))  # an input of their steps, a name of the others'
    scheduler.drain()
    assert ran == ([] if ahead else [(8192, 0.7), (12288, 0.7)])


@pytest.mark.parametrize("many_rows", [True, False], ids=["with matrix units", "without"])
def test_rounds_of_many_copied_words_are_proven_after_what_every_chat_needs(many_rows, monkeypatch):
    """Each size in a step of its own, after those of temperature 0, which take no second each and have no such rounds,
    and before the groups of several agents: they took 51 of the first 67 seconds of rest, and no file of his was copied
    in wide rounds. A chat that grows finds them in the size it is in and the next one."""

    from mtplx.block_draft import serve_loop

    ran, usual = [], [(4096, False), (8192, False), (12288, False)]
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192, 12288)))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: True)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(serve_loop, "wide_round_widths", lambda rt: serve_loop.WIDE_ROUNDS if many_rows else {})
    rehearsal.add("several agents", 20, lambda state, stop: ran.append("agents") or True)

    def generate(state, prompt_ids, **kwargs):
        idle = rehearsal.active()
        ran.append((idle.context // 4096 * 4096 + 4096, idle.wide) if kwargs["temperature"] else "at temperature 0")
        idle.walk, idle.held = SimpleNamespace(proved=True), idle.context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    warming = server._BackgroundWarmup(make_state(scheduler), {}, [1])
    warming.submit(0)
    scheduler.drain()
    wide = [(rows, True) for rows, _ in usual] if many_rows else []
    assert ran == [*usual, *["at temperature 0"] * 3, *wide, "agents"]
    ran.clear()
    for _ in range(2):
        warming.follow(13000)
        scheduler.drain()
    assert ran == [(16384, False), (20480, False), *([(16384, True), (20480, True)] if many_rows else [])]
    ran.clear()
    warming.follow(13000, sampler=(0, 1.0, 0))
    scheduler.drain()
    assert set(ran) == {"at temperature 0"}


def test_a_chat_that_writes_files_back_gets_its_wide_rounds_before_the_rest_of_the_plan(monkeypatch):
    """Behind a start stands more than a minute of rehearsals, the wide rounds last. An agent that works without a break makes
    no such pause: on the 35B in the app a file of 300 lines came at 226 words a second before one and at 541 after it."""

    from mtplx.block_draft import serve_loop

    ran = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192, 12288, 16384)))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: True)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [512])
    monkeypatch.setattr(serve_loop, "wide_round_widths", lambda rt: serve_loop.WIDE_ROUNDS)

    def generate(state, prompt_ids, **kwargs):
        idle = rehearsal.active()
        if idle is not None:
            ran.append((idle.context // 4096 * 4096 + 4096, idle.wide, bool(kwargs["temperature"])))
            idle.walk, idle.held = SimpleNamespace(proved=True), idle.context
        return {"tok_s": 1.0, "stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)

    def plan(*answers) -> list:
        """What the idle server does, in order, when these answers were given before it had a pause."""
        ran.clear()
        scheduler = FakeScheduler()
        warming = server._BackgroundWarmup(make_state(scheduler), {}, [1])
        for tokens, more in answers:
            warming.follow(tokens, **more)
        warming.submit(0)
        scheduler.drain()
        assert all(step["state"] == "ok" for step in warming.steps if step["kind"] == "rehearsal")
        return list(ran)

    usual = plan()
    assert plan((5000, dict(copied=60))) == usual  # a name here and there
    assert plan((5000, dict(copied=400, sampler=(0, 1.0, 0)))) == usual  # no wide rounds at temperature 0
    # The size it is in and the next one: the ordinary rounds first, as ever, then the wide ones. Nothing runs twice.
    first = [(8192, False, True), (12288, False, True), (8192, True, True), (12288, True, True)]
    assert plan((5000, dict(copied=400))) == [*first, *(step for step in usual if step not in first)]
    assert plan(*[(5000, dict(copied=400))] * 3) == plan((5000, dict(copied=400)))
    # Sizes the start had not planned:
    far = [(20480, False, True), (24576, False, True), (20480, True, True), (24576, True, True)]
    assert plan((19000, dict(copied=400))) == [*far, *usual]


def test_a_clients_own_sampler_finds_its_rounds_ready_after_the_first_answer(monkeypatch):
    """It is part of a step's key on most packs. A new one waits 96 words before anything is recorded, so the short answers of
    a client with a temperature of its own never ran compiled. One that sends another with every request costs four trials."""

    ran = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192, 12288)))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: False)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        ran.append((rehearsal.active().context // 4096 * 4096 + 4096, kwargs["temperature"], kwargs["top_p"], kwargs["top_k"]))
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    state = make_state(scheduler)
    args = state.args.temperature, state.args.top_p, state.args.top_k
    warming = server._BackgroundWarmup(state, {}, [1])
    warming.submit(0)
    scheduler.drain()
    assert ran == [(rows, *args) for rows in (4096, 8192, 12288)]
    ran.clear()
    for asked in (args, (None, None, None), (0.7, 0.8, 20), (0.7, 0.8, 20)):  # the server's, a row without one, its own
        warming.follow(5000, sampler=asked)
        scheduler.drain()
    assert ran == [(8192, 0.7, 0.8, 20), (12288, 0.7, 0.8, 20)]
    ran.clear()
    for step in range(20):
        warming.follow(100, sampler=(0.1 + step / 100, 0.95, 20))
        scheduler.drain()
    assert len({tuple(sampler) for _, *sampler in ran}) == server._BackgroundWarmup.SAMPLERS - 1


@pytest.fixture
def his_mac(monkeypatch):
    """The 35B beside a day's other apps, with 37 GB free. Returns (the Mac, the sizes that ran, a new server's state)."""

    from mtplx import system_memory
    from mtplx.block_draft.serve_loop import bank_rows

    mac, ran = SimpleNamespace(available_bytes=37 << 30), []
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: mac)
    monkeypatch.setattr(server, "_release_allocator_pool", lambda: None)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 16384, 32768)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        now = rehearsal.active()
        if now is not None:
            now.walk, now.held = SimpleNamespace(proved=True), now.context
        ran.append("ladder" if now is None else bank_rows(now.context) if now.context else 2048)
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    state = make_state(FakeScheduler())
    state.memory_plan = SimpleNamespace(kv_bytes_per_token=20480, aux_bytes_per_token=6976)
    return mac, ran, state


def test_a_token_is_counted_with_the_bytes_it_takes(his_mac):
    """The 35B's loader hands over no config, so a token counted 65,536 bytes instead of 27,456: with 37 GB
    free no chat over 49,152 tokens ever found its size ready."""

    _, _, state = his_mac
    long = (49152, 65536, 131072, 180224)
    assert [s["rows"] for s in server._rehearsal_steps(state, (*long, 262144))] == list(long)  # a quarter of 37 GB


def test_an_invented_chat_never_costs_a_saved_one(his_mac, monkeypatch):
    """A 96 GB Mac with the 35B Optimized-Quality. The store keeps room for the highest the engine ever stood: past the
    engine's limit chats leave, which leaves more of that room to keep, until half of the store is gone."""

    from mtplx.memory_plan import GIB, bank_dynamic_ceiling, plan_memory, transient_reserve_bytes

    mac, _, state = his_mac
    pack, row = 38 * GIB, 27456
    plan = state.memory_plan = plan_memory(
        total_ram_bytes=96 * GIB, model_weights_bytes=pack, kv_bytes_per_token=row, model_max_context=262144)
    full = bank_dynamic_ceiling(plan, 0)

    def store_after(rows, held):
        peak = pack + held + int(rows * row + 0.7 * GIB)  # as measured from 49,152 rows on
        while held > bank_dynamic_ceiling(plan, 0, transient_bytes=transient_reserve_bytes(
                max(peak, pack + held), pack + held, play_bytes=plan.usable_bytes - pack)):
            held -= GIB // 2  # one saved chat
        return held

    sizes = (49152, 65536, 81920, 98304, 114688, 131072)
    for held, rehearsed in ((0, sizes), (full, sizes[:2])):
        monkeypatch.setattr("mlx.core.get_active_memory", lambda: pack + held)
        assert tuple(s["rows"] for s in server._rehearsal_steps(state, sizes)) == rehearsed
        assert store_after(rehearsed[-1], held) == held
    assert store_after(sizes[-1], full) < 0.6 * full


def test_a_long_chat_finds_a_dozen_sizes_ahead_before_the_prompt_ladder_runs(his_mac, monkeypatch):
    mac, ran, state = his_mac
    mac.available_bytes = 1 << 40
    waits = []
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [512])
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server._BackgroundWarmup, "_foreground_quiet_for_s", lambda self: 10.0)  # a pause between two turns
    monkeypatch.setattr(threading, "Timer", lambda wait_s, go: waits.append(go) or SimpleNamespace(start=lambda: None))
    warming = server._BackgroundWarmup(state, {}, [1])
    warming.submit(0)
    state.model_scheduler.drain()
    assert ran == [2048, 16384, 32768] and len(waits) == 1  # the ladder waits for a minute and a half without a turn
    warming.follow(70_000)
    state.model_scheduler.drain()
    ahead = list(range(81920, 262144 + 1, 16384))  # to the end of the window
    assert ran[3:] == ahead
    waits[0]()  # what waited for the ladder before has given way
    state.model_scheduler.drain()
    assert ran[3:] == ahead and len(waits) == 2
    monkeypatch.setattr(server._BackgroundWarmup, "_foreground_quiet_for_s", lambda self: 100.0)
    waits[1]()
    state.model_scheduler.drain()
    assert ran[3:-1] == ahead and ran[-1] == "ladder"


def test_the_next_sizes_of_a_chat_come_before_a_group_that_may_never_come(his_mac, monkeypatch):
    mac, _, state = his_mac
    mac.available_bytes = 1 << 40
    monkeypatch.setattr(rehearsal, "STEPS", [rehearsal.Step("a group", 20, lambda state, stop: False)])
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    warming = server._BackgroundWarmup(state, {}, [1])
    for step in warming.steps:
        step["state"] = "ok"
    warming.steps[-1]["state"] = "yielded"  # the group's turn: a request stopped it
    warming.follow(33_000)
    rows = [s.get("rows") for s in warming.steps]
    assert rows == [2048, 16384, 32768, 49152, 65536, None]
    warming.follow(70_000)  # the two sizes it needs next, then what waited, then the other eleven
    rows = [s.get("rows") for s in warming.steps]
    assert rows[:8] == [2048, 16384, 32768, 81920, 98304, 49152, 65536, None] and rows[8:10] == [114688, 131072]


@pytest.mark.parametrize("tokens, first", [(20_000, []), (33_000, [49152, 65536]), (50_000, [65536, 81920]), (70_000, [81920, 98304])])
def test_a_long_chat_does_not_wait_until_the_whole_plan_has_run(his_mac, monkeypatch, tokens, first):
    """The plan proves long sizes last, because few chats open there. One that was there got its own after everything else."""

    mac, _, state = his_mac
    mac.available_bytes = 1 << 40
    monkeypatch.setattr(rehearsal, "STEPS", [rehearsal.Step("a group", 20, lambda state, stop: False)])
    warming = server._BackgroundWarmup(state, {}, [1])
    name = lambda s: (s.get("rows", s.get("name")), s.get("wide"), s.get("sampler"))  # noqa: E731
    warming.steps[0]["state"], warming.steps[1]["state"] = "ok", "yielded"  # a request stopped the second one
    plan = [name(s) for s in warming.steps]
    assert plan[0][0] == 2048 and [rows for rows, *_ in plan[-6:]] == [49152, 65536, 81920, 98304, 114688, 131072]
    warming.follow(tokens)
    now = [name(s) for s in warming.steps]
    assert now[1 : 1 + len(first)] == [(rows, None, None) for rows in first]
    before = [step for step in plan if step not in now[1 : 1 + len(first)]]
    assert [step for step in now if step in before] == before  # everything else in its old order
    assert len(set(now)) == len(now)  # and nothing twice
    warming.follow(tokens)
    assert [name(s) for s in warming.steps] == now


@pytest.fixture
def day(his_mac, monkeypatch):
    """The 35B's plan on a clock of its own: a step takes a second, and only steps and timers move the clock on. ``level``
    is what macOS reports, ``ran`` when each step began and which it was."""

    from mtplx.block_draft.serve_loop import bank_rows

    mac, _, state = his_mac
    mac.available_bytes = 1 << 40
    day = SimpleNamespace(now=1000.0, level="nominal", ran=[], timers=[])
    name = lambda s: (s.get("name") or s["kind"], s.get("rows"), s.get("wide", False), s.get("sampler"))  # noqa: E731
    clock = lambda: day.now  # noqa: E731
    monkeypatch.setattr(server, "time", SimpleNamespace(time=clock, perf_counter=clock, monotonic=clock))
    monkeypatch.setattr(server._thermal_pressure, "current_level", lambda: day.level)
    monkeypatch.setattr(threading, "Timer", lambda wait_s, go: SimpleNamespace(start=lambda: day.timers.append((day.now + wait_s, go))))
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 16384, 32768, 8192, 4096)))
    monkeypatch.setattr(server, "_server_vision_spec", lambda state: object())
    monkeypatch.setattr(server._BackgroundWarmup, "_shifted", lambda self: False)
    for asks in ("_copies_wide", "_settings_are_inputs"):
        monkeypatch.setattr(server, asks, lambda state: True)
    monkeypatch.setattr(rehearsal, "STEPS", [rehearsal.Step(n, o, lambda state, stop: True) for n, o in (("a first group", 5), ("several agents", 20))])

    def rehearse(self, step):
        day.ran.append((day.now, name(step), step.get("needed", 0)))
        day.now += 1.0
        return True

    def later(seconds):
        end = day.now + seconds
        while True:
            state.model_scheduler.drain(10_000)
            due = min(day.timers, key=lambda timer: timer[0], default=(math.inf, None))
            if due[0] > end:
                break
            day.timers.remove(due)
            day.now = max(day.now, due[0])
            due[1]()
        day.now = max(day.now, end)

    day.real = server._BackgroundWarmup._rehearse
    monkeypatch.setattr(server._BackgroundWarmup, "_rehearse", rehearse)
    day.later, day.warming, day.name = later, server._BackgroundWarmup(state, {}, [1]), name
    day.warming.submit(0)
    return day


#: The plan's steps no next answer needs: only on a cooler Mac.
CAN_WAIT = [("several agents", None, False, None), *(("rehearsal", rows, False, None) for rows in range(49152, 131073, 16384))]


@pytest.mark.parametrize("level", ["nominal", "moderate", "unavailable"])
def test_a_mac_that_is_not_hot_runs_its_plan_without_rests(day, level):
    day.level = level
    plan = [day.name(s) for s in day.warming.steps]
    assert plan[-len(CAN_WAIT) :] == CAN_WAIT
    day.later(60)
    assert [step for _, step, _ in day.ran] == plan
    assert [at for at, *_ in day.ran] == [1000.0 + n for n in range(len(plan))]
    assert day.warming.state_label == "done" and not day.warming.snapshot()["held_by_heat"]


@pytest.mark.parametrize("level", ["heavy", "trapping"])
def test_a_hot_mac_proves_what_the_next_answer_can_meet_and_rests_after_each(day, level):
    """The plan took a minute of full clock after every start. Four agents who came next on a hot Mac wrote 245 words a
    second instead of 300. Most of that minute goes into groups of agents and long chats nobody has yet."""

    day.level = level
    plan = [day.name(s) for s in day.warming.steps]
    day.later(600)
    assert [step for _, step, _ in day.ran] == plan[: -len(CAN_WAIT)]
    began = [at for at, *_ in day.ran]
    assert {b - a for a, b in zip(began, began[1:])} == {3.0}  # a second of work, two of rest
    assert day.warming.state_label == "running" and day.warming.snapshot()["held_by_heat"]
    day.level = "moderate"
    day.later(60)
    assert [step for _, step, _ in day.ran] == plan and day.warming.state_label == "done"
    assert not day.warming.snapshot()["held_by_heat"]


def test_the_first_minute_after_a_start_has_no_rests_on_a_hot_mac_either(day):
    """Four agents came 9 s after a start and found two sizes ready: the third step rested, their own was behind it. Somebody
    who had said hello first met 14 rounds nobody had proved in the two questions after it."""

    day.warming._ready_at, day.level = day.now - 1.0, "heavy"  # (elsewhere in this file a server has long been ready)
    day.warming.state.last_request_at = day.now - 5.0  # the hello
    plan = [day.name(s) for s in day.warming.steps]
    day.later(50)
    assert [step for _, step, _ in day.ran] == plan[: -len(CAN_WAIT)]
    assert [at for at, *_ in day.ran] == [1000.0 + n for n in range(len(day.ran))]
    assert day.warming.snapshot()["held_by_heat"]  # what no next answer needs waits all the same
    day.later(20)
    day.warming.follow(66_000)
    day.later(20)
    late = [at for at, *_ in day.ran[len(plan) - len(CAN_WAIT) :]]
    assert len(late) == 4 and {b - a for a, b in zip(late, late[1:])} == {3.0}  # its own sizes, with rests again


def test_on_a_hot_mac_a_chat_that_is_here_comes_first(day):
    day.level = "heavy"
    day.later(4)
    assert [step[1] for _, step, _ in day.ran] == [2048, 16384]
    day.warming.follow(40_000)
    day.later(12)
    here = [("rehearsal", 49152, False, None), ("rehearsal", 65536, False, None), ("rehearsal", 49152, True, None), ("rehearsal", 65536, True, None)]
    assert [step for _, step, _ in day.ran[2:6]] == here
    day.later(600)
    assert [step[1] for _, step, _ in day.ran[6:8]] == [32768, None]  # and on with the plan
    assert ("several agents", None, False, None) not in [step for _, step, _ in day.ran]
    # Its next size, once it has grown into it, does not wait for a cooler Mac either.
    ran = len(day.ran)
    day.warming.follow(66_000)
    day.later(20)
    assert [step[1:3] for _, step, _ in day.ran[ran:]] == [(81920, False), (98304, False), (81920, True), (98304, True)]


def test_heat_stops_the_long_step_for_groups_and_none_of_it_is_lost(day, monkeypatch):
    """The groups of agents are one step of the plan and most of its minute. It gives way within a round, and goes on where it stopped."""

    left, stops, stand_in = {"a first group": 5, "several agents": 40}, [], server._BackgroundWarmup._rehearse

    def groups(name, state, stop):
        while left[name]:
            if stop():
                stops.append((name, left[name]))
                return False
            left[name] -= 1
            day.now += 1.0
            if name == "several agents" and left[name] == 30:
                day.level = "heavy"
        return True

    monkeypatch.setattr(rehearsal, "STEPS", [rehearsal.Step(n, o, partial(groups, n)) for n, o in (("a first group", 5), ("several agents", 20))])
    monkeypatch.setattr(server._BackgroundWarmup, "_rehearse", lambda self, step: (day.real if step["kind"] == "lane" else stand_in)(self, step))
    day.level = "heavy"
    day.later(40)
    assert left["a first group"] == 0 and not stops  # a next answer can meet it: the heat only gives it a rest
    day.level = "nominal"
    day.later(40)
    assert stops == [("several agents", 30)]
    step = next(s for s in day.warming.steps if s.get("name") == "several agents")
    assert step["state"] == "waiting_idle" and step["yields"] == 1 and day.warming.snapshot()["held_by_heat"]
    day.later(600)
    assert left["several agents"] == 30  # as long as it is hot
    day.level = "nominal"
    day.later(60)
    assert left["several agents"] == 0 and step["state"] == "ok" and day.warming.state_label == "done"


def test_a_chat_that_comes_while_a_step_rests_moves_the_plan_under_it(day):
    """The step that waits is remembered by its place. Two sizes put in front of it left a finished one there."""

    day.level = "heavy"
    day.later(600)
    day.warming.follow(66_000)
    day.later(12)
    day.warming.follow(100_000)
    day.later(5)
    assert next(s["state"] for s in day.warming.steps if day.name(s) == ("rehearsal", 114688, True, None)) == "waiting_idle"
    day.warming.follow(66_000, sampler=(0.0, 0.95, 20))
    day.level = "nominal"
    day.later(100)
    ran = [step for _, step, _ in day.ran]
    assert len(set(ran)) == len(ran) == len(day.warming.steps) and day.warming.state_label == "done"


def test_no_step_is_lost_or_run_twice_whatever_the_heat_and_the_chats_do(day):
    """Chats of any length come and go while the Mac heats up and cools down."""

    state, ready = day.warming.state, day.now
    for seed in range(200):
        dice = random.Random(seed)
        day.now, day.level = ready, "nominal"
        day.ran.clear()
        day.timers.clear()
        state.model_scheduler.idle.clear()
        warming = server._BackgroundWarmup(state, {}, [1])
        warming.submit(0)
        for _ in range(dice.randrange(4, 25)):
            day.later(dice.choice((0, 1, 3, 10)))
            what = dice.random()
            if what < 0.4:
                day.level = dice.choice(("nominal", "moderate", "heavy", "trapping"))
            elif what < 0.9:
                sampler = dice.choice((None, None, (0.0, 0.95, 20)))
                warming.follow(dice.choice((500, 3_000, 12_000, 30_000, 33_000, 60_000, 90_000, 200_000)), sampler=sampler, copied=dice.choice((0, 500)))
            hot = day.level in ("heavy", "trapping")
            before = len(day.ran)
            day.later(dice.choice((0, 2, 5)))
            began = [at for at, *_ in day.ran[before:]]
            assert not hot or all(needed for *_, needed in day.ran[before:]), seed
            assert not hot or all(b - a >= 3.0 for a, b in zip(began, began[1:])), seed
        day.level = "nominal"
        day.later(10_000)
        ran = [step for _, step, _ in day.ran]
        assert len(set(ran)) == len(ran) and set(ran) == {day.name(s) for s in warming.steps}, seed
        assert warming.state_label == "done" and {s["state"] for s in warming.steps} == {"ok"}, seed


def test_the_first_agents_come_before_the_sizes_a_lone_chat_creeps_up_through(monkeypatch):
    """Five agents came 8 s after a start: 38 steps of groups of five to two were learned inside their answers."""

    from mtplx.block_draft.serve_loop import bank_rows

    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 16384, 32768, 8192, 4096)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    for name, order in (("several agents", 20), ("a first group", 5)):
        rehearsal.add(name, order, lambda state, stop: True)
    state = make_state(FakeScheduler())
    plan = lambda: [s.get("rows") or s["name"] for s in server._BackgroundWarmup(state, {}, [1]).steps]
    assert plan() == [2048, 16384, 32768, "a first group", 8192, 4096, "several agents"]
    # The chats used last keep their place, whatever size they are.
    state.runtime.model_path = "the pack"
    state.session_bank_cold_tier = SimpleNamespace(last_lengths=lambda *, model_path: [40_000, 6_000])
    assert plan() == [2048, 49152, 8192, 16384, 32768, "a first group", 4096, "several agents"]


def test_a_size_the_mac_had_no_room_for_is_asked_again(his_mac):
    mac, ran, state = his_mac
    warming = server._BackgroundWarmup(state, {}, [1])
    mac.available_bytes = 1 << 30  # another program took the rest since the start
    warming.submit(0)
    state.model_scheduler.drain()
    assert ran == [2048]
    warming.follow(12_000)
    state.model_scheduler.drain()
    assert ran == [2048]
    mac.available_bytes = 37 << 30
    warming.follow(12_000)
    state.model_scheduler.drain()
    assert ran == [2048, 16384, 32768]


def test_a_chat_kept_on_the_ssd_finds_its_size_ready(monkeypatch):
    """Right after a fresh chat, before the sizes a new coding session may open on."""

    from mtplx.block_draft.serve_loop import bank_rows

    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 16384, 32768)))
    state = make_state(FakeScheduler())
    state.runtime.model_path = "the pack"
    asked = []
    state.session_bank_cold_tier = SimpleNamespace(
        last_lengths=lambda *, model_path: asked.append(model_path) or [40_000, 900, 12_000])
    rows = [s["rows"] for s in server._BackgroundWarmup(state, {}, [1]).steps if s["kind"] == "rehearsal"]
    assert rows[:4] == [2048, 49152, 16384, 32768] and len(set(rows)) == len(rows)
    assert asked == ["the pack"]


def test_the_idle_server_goes_on_to_long_chats_where_memory_is_plentiful(monkeypatch):
    from mtplx import system_memory
    from mtplx.block_draft.serve_loop import bank_rows

    mac, ran, released = SimpleNamespace(available_bytes=1 << 40), [], []
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: mac)
    monkeypatch.setattr(server, "_release_allocator_pool", lambda: released.append(ran[-1]))
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (bank_rows, (2048, 32768, 4096)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(rehearsal, "STEPS", [rehearsal.Step("a group", 20, lambda state, stop: True)])

    def generate(state, prompt_ids, **kwargs):
        now = rehearsal.active()
        now.walk, now.held = SimpleNamespace(proved=True), now.context
        ran.append(bank_rows(now.context))
        if ran[-1] == 65536:
            mac.available_bytes = 28 << 30  # another program took the rest
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    status = {}
    warming = server._BackgroundWarmup(make_state(scheduler), status, [1])
    usual, long = [2048, 32768, 4096, None], [49152, 65536, 81920, 98304, 114688, 131072]
    assert [s.get("rows") for s in warming.steps] == usual + long
    warming.submit(0)
    scheduler.drain()
    assert ran == [2048, 32768, 4096, 49152, 65536] and released == [49152, 65536]
    assert [s["state"] for s in status["background"]["steps"]] == ["ok"] * 6 + ["incomplete"] * 4
    mac.available_bytes = 10 << 30
    assert [s.get("rows") for s in server._BackgroundWarmup(make_state(scheduler), {}, [1]).steps] == [2048, 4096, None]


@pytest.fixture
def inkling(monkeypatch):
    """A server with Inkling: the texts it writes for itself, and the sizes its prover is asked for."""

    from mtplx.models.inkling.dflash2 import fast_verify

    seen = SimpleNamespace(written=[], proved=[], waiting=0)

    def prove(runtime, rows, should_stop):
        assert rehearsal.active().context == rows and state.lock.locked()
        if seen.waiting and rows:
            seen.waiting -= 1
            return None
        seen.proved.append(rows)
        return True

    monkeypatch.setattr(fast_verify, "prove", prove, raising=False)
    monkeypatch.setattr(server, "_run_generation", lambda state, prompt, **kw: seen.written.append(kw["max_tokens"]) or {})
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(server, "_server_vision_spec", lambda state: object())
    monkeypatch.setattr(server, "_prewarm_gqa_packed_pipelines", lambda: False)
    for name in ("MTPLX_WARMUP_EXTENDED", "MTPLX_WARMUP_BACKGROUND"):
        monkeypatch.delenv(name, raising=False)
    state = make_state(FakeScheduler(), generation_mode="mtp")
    state.lock = threading.Lock()
    state.runtime = SimpleNamespace(
        backend_id="inkling2_loop", dflash2=object(), dflash2_status={"enabled": True}, model=None, config={},
        mtp_enabled=True, model_path="/no/such/pack", tokenizer=state.runtime.tokenizer)
    seen.state = state
    return seen


def test_inkling_proves_its_steps_without_writing_for_it(inkling):
    """Its loop takes no walk. A rehearsal of the common kind wrote for 5 s before ready and again for each of
    12 sizes on the idle server, and proved none of its checks."""

    status = server._run_startup_warmup(inkling.state)
    assert status["ran"] and inkling.written == [16] and inkling.proved == [0]
    inkling.state.model_scheduler.drain()
    steps = status["background"]["steps"]
    assert {s["kind"] for s in steps} == {"rehearsal"} and all(s["proved"] for s in steps)
    assert inkling.proved[1:] == [s["rows"] for s in steps] == [4096, 16384, 20480, 24576, 28672, 32768, 8192, 12288]
    assert inkling.written == [16] and status["background"]["state"] == "done"
    # A chat that grows on finds the size it is in and the next one ready.
    inkling.state.background_warmup.follow(40_000)
    inkling.state.model_scheduler.drain()
    assert inkling.proved[-2:] == [40960, 45056] and inkling.written == [16]


def test_a_request_that_meets_inklings_prover_comes_first(inkling):
    inkling.waiting = 2
    status = server._run_startup_warmup(inkling.state)
    inkling.state.model_scheduler.drain()
    assert status["background"]["steps"][0]["yields"] == 2 and status["background"]["state"] == "done"


def test_inkling_without_its_drafter_has_nothing_to_prove(inkling):
    inkling.state.runtime.dflash2, inkling.state.runtime.dflash2_status = None, {"enabled": False}
    status = server._run_startup_warmup(inkling.state)
    assert inkling.written == [16] and not inkling.proved and not status["background"]["steps"]


@pytest.fixture(params=[("qwen4_moe", 4096), ("qwen4_moe", 2048), ("qwen4_exp", 4096), ("qwen4_exp", 2048)], ids=lambda p: f"{p[0]}-{p[1]}")
def heads(request, monkeypatch):
    """The 35B on a Mac too small for its block drafter, and Flash-Next. From 4,096 tokens a round attends to selected
    rows on M1 to M4, from 2,048 on M5. Returns (that length, a new server's state)."""

    model_type, edge = request.param
    monkeypatch.setenv("MTPLX_QSA_GATHER", "1")
    monkeypatch.setenv("MTPLX_QSA_GATHER_MIN_CONTEXT", str(edge))
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "1024")  # as on a GPU
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: False)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    text = SimpleNamespace(args=SimpleNamespace(
        model_type=model_type + "_text", indexer_compress_ratio=4, indexer_budget=2048))
    state = make_state(FakeScheduler(), generation_mode="mtp")
    state.runtime = SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, language_model=text), config={"model_type": model_type},
        mtp_enabled=True, qwen4_fixed_m4_compiled_verify=True, backend_id=None, model_path="/no/such/pack")
    return edge, state


def test_built_in_heads_rehearse_what_answers_open_on_and_a_long_one_grows_into(heads):
    edge, state = heads
    of = lambda steps: [(s["rows"], *s.get("bank", ())) for s in steps]
    warming = server._BackgroundWarmup(state, {}, [1])
    opened = lambda *sizes: [(rows,) for rows in sizes]
    # An answer with a small limit, a chat's title, has the smallest bank of all. A short question's answer fills its
    # 2,048 rows after a thousand words. The bank then grows, and at ``edge`` the answer goes over to selected rows in
    # the bank it has. So does one of a chat that opened a little below ``edge``: only the rounds behind it count there.
    if edge == 4096:
        assert of(warming.steps) == [
            *opened(2048, 16384), (1020, 0, 256, 0), (8192, 3096, 4096, 0), (8192, 4095, 4096, 4096),
            *opened(24576, 32768, 8192, 3072, 4092, 5120), (5120, 4095, 1024, 4096), (6144, 3096, 2048, 0), (6144, 4095, 2048, 4096)]
    else:
        assert of(warming.steps) == [
            *opened(2048, 16384), (1020, 0, 256, 0), (4092, 1048, 2048, 0), (4092, 2047, 2044, 2048),
            *opened(24576, 32768, 8192, 3072), (3072, 2047, 1024, 2048)]
    # After its first picture, and after the first answer at temperature 0, the same banks are proved for those.
    planned = set(of(warming.steps))
    warming.follow(100, picture=True)
    warming.follow(100, sampler=(0, 1.0, 0))
    assert set(of(s for s in warming.steps if s["kind"] == "picture")) == set(of(s for s in warming.steps if "sampler" in s)) == planned


def test_built_in_heads_prove_the_drafts_of_each_size_with_it(heads, monkeypatch):
    """A draft step has a program for each number of words just accepted, and for each size of the draft history."""

    from mtplx.qwen4_mtp_advance import history_rows

    _, state = heads
    asked, live = [], [False]

    def prewarm(runtime, *, buckets, picture, **_):
        asked.append((set(buckets), picture))
        return {"ran": True, "keys_total": 8, "keys_live": 8 if live[0] else 7}

    def answer(state, prompt, **_):
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr("mtplx.generation.prewarm_qwen4_draft_programs", prewarm)
    monkeypatch.setattr(server, "_run_generation", answer)
    warming = server._BackgroundWarmup(state, {}, [1])
    assert not warming._rehearse(warming.steps[0])  # one draft step is still to be learned
    live[0], sizes = True, {}
    for step in warming.steps:
        assert warming._rehearse(step) and asked[-1][1] is False
        sizes[step["rows"]] = asked[-1][0]
    for tokens in range(1, 31_700, 61):
        assert history_rows(tokens) in sizes[warming._rows_of(tokens)], tokens


@pytest.mark.parametrize("dense, sizes", [
    (True, [1023, 4095, 8192, 12288, 16383, 20480, 24576, 28672, 32768]),
    (False, [4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768])])
def test_the_older_qwen_packs_rehearse_where_their_banks_grow_in_steps(dense, sizes, monkeypatch):
    """A dense model attends no further than its attention class; the experts of the 3.6 35B-A3B over the whole bank."""

    from mtplx.engine import sites_qwen35

    monkeypatch.setattr("mtplx.system_memory.read_system_memory", lambda: None)  # not what this Mac has free just now
    monkeypatch.setattr(sites_qwen35, "serves", lambda runtime: not dense)
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: False)
    state = make_state(FakeScheduler(), generation_mode="mtp")
    state.runtime = SimpleNamespace(
        model=None, config={}, mtp_enabled=True, backend_id=None, model_path="/no/such/pack", dense_verify_default=dense)
    warming = server._BackgroundWarmup(state, {}, [1])
    assert [(s["kind"], s["rows"]) for s in warming.steps if "rows" in s] == [("rehearsal", rows) for rows in sizes]
    for rows in sizes:  # what the rehearsal lays out for a size is a chat of that size
        assert warming._rows_of(24 if rows <= 2048 else rows - max(rows // 8, 1400)) == rows
    # A picture shifts what follows it, and there a round takes the shift as an input: another program at every size.
    # A short chat with a small picture or a screenshot finds its own ready; the first picture brings the others.
    monkeypatch.setattr(server, "_server_vision_spec", lambda state: object())
    warming = server._BackgroundWarmup(state, {}, [1])
    met = lambda kind: [s["rows"] for s in warming.steps if s["kind"] == kind]
    short = [1023, 4095] if dense else [4096]
    assert met("rehearsal") == sizes and met("picture") == short
    warming.follow(9000)
    assert met("picture") == short
    warming.follow(9000, picture=True)  # the size it is in and the next one, then the others
    here = warming._rows_of(9000), warming._rows_of(warming._rows_of(9000))
    assert met("picture") == [*here, *short, *(rows for rows in sizes if rows not in (*short, *here))]
    warming.follow(9000, picture=True)
    assert len(met("picture")) == len(sizes)


def test_the_rounds_of_a_picture_chat_are_proved_without_the_picture_part(tmp_path, monkeypatch):
    """The tower stays in memory once loaded: 0.85 GB, on the 16 GB Macs the 9B is for. The trial's picture is blank rows,
    and nobody who sends the same bytes later gets them."""

    monkeypatch.setattr("mtplx.system_memory.read_system_memory", lambda: None)
    monkeypatch.setattr("mtplx.vision.load_vision_tower", lambda path: pytest.fail("the picture part was loaded"))
    monkeypatch.setattr(server, "_block_drafter_drafts", lambda state, runtime: False)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(
        dict(patch_size=16, merge_size=2, size=dict(shortest_edge=65536, longest_edge=16777216))))
    spec = SimpleNamespace(
        model_dir=str(tmp_path), model_type="qwen3_5", vision_start_token_id=5, image_token_id=7, vision_end_token_id=6,
        video_token_id=8, spatial_merge_size=2, out_hidden_size=32, mrope_section=None)
    monkeypatch.setattr(server, "_server_vision_spec", lambda state: spec)
    state = make_state(FakeScheduler(), generation_mode="mtp")
    state.runtime = SimpleNamespace(
        model=None, config={}, mtp_enabled=True, backend_id=None, model_path="/no/such/pack", dense_verify_default=True)
    asked = []
    monkeypatch.setattr(server, "_idle_generation", lambda state, prompt, **kw: asked.append((prompt, kw["vision_splice"])) or {})
    warming, kept = server._BackgroundWarmup(state, {}, [1]), dict(server._VISION_EMBED_CACHE)
    for step in [s for s in warming.steps if s["kind"] == "picture"]:
        warming._rehearse(step)
    assert len(asked) == 2 and server._VISION_EMBED_CACHE == kept
    for prompt, picture in asked:  # 64 x 64 pixels count as the model's least, 256 x 256: 64 tokens
        assert prompt[8] == 5 and prompt[9:73] == [7] * 64 and prompt[73] == 6
        assert picture.embeddings.shape == (64, 32) and not picture.embeddings.any()


@pytest.mark.parametrize("ram, free, pack, alone, beside_saved", [
    (8, 1.2, 2.45e9, 1023, 1023), (8, 3, 2.45e9, 12288, 12288), (16, 2, 8.67e9, 4095, 4095), (16, 3, 8.67e9, 12288, 12288),
    (16, 4, 8.67e9, 24576, 24576), (24, 6, 8.67e9, 32768, 24576)])
def test_a_small_mac_prepares_the_chats_a_coding_client_opens(ram, free, pack, alone, beside_saved, monkeypatch):
    """The 4B and 9B FP16 are the first offer on Macs with 8 to 24 GB. A 16 GB one with 3 GB free prepared nothing over
    4,095 tokens, and a coding client opens with 10,000 to 30,000. No trial goes under the floor a real chat keeps to, and
    no saved chat leaves for one, neither while it runs nor after it, with an empty store or a full one."""

    from mtplx import engine_session, system_memory
    from mtplx.memory_plan import GIB, plan_memory
    from mtplx.session_bank import SessionBank

    for name in ("MTPLX_SESSION_BANK_MAX_BYTES", "MTPLX_SESSION_BANK_PER_SESSION_BYTES"):
        monkeypatch.delenv(name, raising=False)
    pack, sizes = int(pack), [1023, 4095, 8192, 12288, 16383, 20480, 24576, 28672, 32768]
    state = make_state(FakeScheduler(), generation_mode="mtp")
    state.runtime = SimpleNamespace(dense_verify_default=True, config=dict(
        num_hidden_layers=32, full_attention_interval=4, linear_num_value_heads=32, linear_num_key_heads=16,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4))
    plan = state.memory_plan = plan_memory(
        total_ram_bytes=ram * GIB, model_weights_bytes=pack, kv_bytes_per_token=32768, mtp_history_bytes_per_token=4096,
        model_max_context=262144)
    mac = system_memory.SystemMemory(int(free * GIB), ram * GIB, 30, wired_bytes=pack + int(1.6 * GIB))
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: mac)
    held = invented = peak = 0
    monkeypatch.setattr(mx, "get_active_memory", lambda: pack + held + invented)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: pack + peak)
    monkeypatch.setattr(SessionBank, "total_nbytes", property(lambda bank: held))
    bank = engine_session.EngineSessionManager(model_weights_bytes=pack, memory_plan=plan).bank
    for held, longest in ((0, alone), (bank.effective_max_bytes(), beside_saved)):
        prepared = [s["rows"] for s in server._rehearsal_steps(state, sizes)]
        assert prepared == [rows for rows in sizes if rows <= longest]
        with rehearsal.rehearsing(longest):
            invented = server._dense_rehearsal_bytes(state, longest * 36864)
            peak = max(peak, held + invented)
            assert bank.effective_max_bytes() >= held
        if longest and held:  # a real chat's memory counts, as before
            assert bank.effective_max_bytes() < held
        invented = 0
        assert bank.effective_max_bytes() >= held


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "experts"])
@pytest.mark.parametrize("drafts", [1, 2, 3])
def test_a_chat_on_an_older_qwen_pack_meets_only_the_sizes_the_plan_counts_through(dense, drafts):
    """Chats that cross every edge up to 70,000 tokens, with drafts and copies of any length, of which any part is kept."""

    from mtplx.graphbank import stepped_rows, stepped_size, widths_of_one_size

    runtime, chance = SimpleNamespace(dense_verify_default=dense), random.Random(drafts)
    planned = {stepped_rows(runtime, tokens) for tokens in range(2, 70_000) if tokens + 6 not in (1024, 65536)}
    assert len(planned) == (19 if dense else 18)
    widths = tuple(sorted({*range(2, drafts + 2), 8, 16, 24}))
    for start in (*range(960, 1000, 7), *range(4030, 4070, 7), 8150, 12250, *range(16320, 16360, 7), 32700, 65470):
        tokens, held, met = start, 0, []
        while tokens < start + 160:
            here = widths_of_one_size(tokens, widths, dense)
            width = chance.choice(here)
            size = stepped_size(tokens + width, dense)
            held = max(held, size[0])
            assert held == size[0], (tokens, width)  # never a longer bank than this check needs
            met.append(size)
            tokens += chance.randint(1, width)
        assert len(set(met)) == (2 if dense or start > 1024 else 1) and {rows for _, rows in met} <= planned


def test_kernels_whose_race_a_busy_mac_left_open_are_raced_in_the_idle_plan(monkeypatch):
    monkeypatch.setattr(rehearsal, "STEPS", [])
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: None)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    left = iter((1, 0))
    for unsettled, proved in ((2, False), (2, True)):
        state = make_state(FakeScheduler())
        state.runtime.kernel_proofs = SimpleNamespace(unsettled=unsettled, race_again=lambda stop: next(left))
        warming = server._BackgroundWarmup(state, {}, [1])
        assert [s["name"] for s in warming.steps] == ["kernel races"]
        warming.submit(0)
        state.model_scheduler.drain()
        assert warming.steps[0]["proved"] is proved
    rehearsal.STEPS.clear()
    state.runtime.kernel_proofs.unsettled = 0
    assert server._BackgroundWarmup(state, {}, [1]).steps == []


def test_a_lane_adds_its_own_rehearsal(monkeypatch):
    monkeypatch.setattr(rehearsal, "STEPS", [])
    rehearsal.add("later", 20, lambda state, stop: True)
    rehearsal.add("sooner", 10, lambda state, stop: not stop())
    rehearsal.add("later", 20, lambda state, stop: True)
    assert [s.name for s in rehearsal.STEPS] == ["sooner", "later"]
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: None)
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    scheduler = FakeScheduler()
    status = {}
    server._BackgroundWarmup(make_state(scheduler), status, [1]).submit(0)
    scheduler.drain()
    assert [(s["name"], s["state"]) for s in status["background"]["steps"]] == [("sooner", "ok"), ("later", "ok")]


def test_a_request_stops_a_rehearsal_from_the_moment_it_arrives():
    state = make_state(FakeScheduler())
    warming = server._BackgroundWarmup(state, {}, [1])
    stop = server._ForegroundYield(state)
    assert not stop.is_set() and not warming._foreground_busy()
    state._http_active_generation_requests = 1  # its picture is still being read, no work queued yet
    assert stop.is_set() and warming._foreground_busy()


def test_a_message_waits_for_the_round_that_runs_and_not_for_the_rest_of_a_trial(monkeypatch):
    """A first message met a trial on the 9B, and the trial went on until it was through: two seconds, up to eleven for one
    size, and a real M1 is many times slower. Only the prompt of a trial had asked whether somebody waits. What the trial
    has proved stays, and the idle plan takes the size up again (``_StreamCancelled``)."""

    from mtplx.generation import PostcommitAbort, generate_mtpk
    from mtplx.sampling import SamplerConfig
    from test_compact_vocab_guard import _runtime

    rounds, saw = [], rehearsal.Walk.saw
    monkeypatch.setattr(rehearsal.Walk, "saw", lambda walk, *seen: (rounds.append(seen), saw(walk, *seen)))

    def trial(waiting):
        generate_mtpk(
            _runtime(), [3], max_tokens=4000, sampler=SamplerConfig(temperature=0.0, top_p=0.95, top_k=8), speculative_depth=3,
            mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set(), seed=0, abort_check=waiting)

    with rehearsal.rehearsing(0) as idle, pytest.raises(PostcommitAbort):
        trial(lambda: len(rounds) == 3)
    assert len(rounds) == 3 and idle.walk.left
    with rehearsal.rehearsing(0, seconds=60.0) as start:  # nobody can wait for a server that is not ready
        trial(lambda: len(rounds) > 4)
    assert not start.walk.left


def test_a_rehearsal_prints_no_fallback_warning(caplog):
    from mtplx import generation

    say = lambda: generation._emit_request_fallback_warning(
        {"warming": 2}, draft_native_pct=0.0, verify_native_pct=0.0, native_round_pct=0.0, lane="block_draft")
    with rehearsal.rehearsing():
        say()
    assert not caplog.records
    say()
    assert len(caplog.records) == 1


def test_a_rehearsal_that_could_not_lay_out_the_chat_says_so(monkeypatch):
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, (2048, 16384)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        rehearsal.active().walk = SimpleNamespace(proved=True)
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    status = {}
    server._BackgroundWarmup(make_state(scheduler), status, [1]).submit(0)
    scheduler.drain()
    short, long = status["background"]["steps"]
    assert short["state"] == "ok" and long["state"] == "incomplete" and long["error"]


def test_the_tokenizer_loads_beside_the_weights(monkeypatch, tmp_path):
    import threading

    from mtplx import runtime

    where = []
    monkeypatch.setattr(runtime, "_load_tokenizer_resilient",
                        lambda path, config: where.append(threading.current_thread() is threading.main_thread()) or "tokenizer")
    ours = runtime._tokenizer_beside_the_weights(tmp_path, {"model_type": "qwen4_moe"})
    assert ours() == "tokenizer" and where == [False]
    # A pack from elsewhere: a tokenizer that does not load is found before the weights are read.
    assert runtime._tokenizer_beside_the_weights(tmp_path, {"model_type": "laguna"})() == "tokenizer" and where == [False, True]


def test_an_idle_rehearsal_reads_a_long_and_a_short_piece_of_prompt():
    from mtplx.block_draft.serve_loop import lay_out_rehearsal

    with rehearsal.rehearsing(0) as idle:
        assert len(lay_out_rehearsal(None, idle, ())[0]) == 256 + 24
    with rehearsal.rehearsing(0, seconds=2.0) as before_ready:
        assert len(lay_out_rehearsal(None, before_ready, ())[0]) == 24
    with rehearsal.rehearsing(0) as picture:
        assert lay_out_rehearsal(None, picture, (7, 8, 9))[0][:3] == [7, 8, 9]
    with rehearsal.rehearsing(0, reserve=32) as outgrows_its_rows:
        assert len(lay_out_rehearsal(None, outgrows_its_rows, ())[0]) == 24


@pytest.mark.parametrize("chat, first_two, opens", [
    ({"context": 0, "seconds": 8.0}, [(None, 8), (8, 8)], True),  # a fresh answer drafts eight rows
    ({"context": 6792, "seconds": 1.0}, [(None, 4), (4, 4)], True),
    ({"context": 2016, "seconds": 1.0, "reserve": 32, "past": 2045}, [(4, 4), (4, 8)], False),
    ({"context": 2016, "reserve": 32, "past": 2045}, [(8, 8), (8, 4)], False),  # idle: time for all
    ({"context": 14336}, [(None, 8), (8, 8)], True)])
def test_what_a_first_answer_needs_is_proved_first(monkeypatch, chat, first_two, opens):
    """There is a second for each size before the ready line, on a hot M5 Max enough for two or three of its checks. An
    answer grows into it with four rows and stays with what is proved, so four after four comes first."""

    from mtplx.block_draft import serve_loop
    from mtplx.kernels import gdn_commit

    monkeypatch.setattr(gdn_commit, "prove_any", lambda *_: None)
    monkeypatch.setattr(serve_loop, "_check_sizes", lambda *_, **__: {4: 1.0, 8: 1.4})
    drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8))
    with rehearsal.rehearsing(**chat) as trial:
        walk = serve_loop.start_walk(SimpleNamespace(model=None, tokenizer=None), drafter, trial)
    assert list(walk.left)[:2] == first_two and walk.past == trial.past
    assert any(before is None for before, _ in walk.left) == opens and set(product((4, 8), repeat=2)) <= set(walk.left)


def test_a_prompt_of_any_short_length_asks_for_the_same_kernels(monkeypatch):
    """The last rows of a prompt: one build of the two sparse attention kernels."""
    from mtplx.kernels import qsa_rows_attend

    asked = []

    def kernel(**kw):
        def call(output_shapes, output_dtypes, **_kw):
            asked.append((kw["name"], kw["header"], kw["source"]))
            return [mx.zeros(shape, dtype) for shape, dtype in zip(output_shapes, output_dtypes)]
        return call

    monkeypatch.setattr(qsa_rows_attend.mx.fast, "metal_kernel", kernel)
    monkeypatch.setattr(qsa_rows_attend, "_library_source", lambda loop_barrier=True: "")
    qsa_rows_attend._scores_kernel.cache_clear(), qsa_rows_attend._values_kernel.cache_clear()

    def ask(rows):
        asked.clear()
        with mx.stream(mx.cpu):
            idx = mx.zeros((rows, 2052), dtype=mx.int32)
            bank = mx.zeros((1, 2, 4, 256))
            qsa_rows_attend.scores(mx.zeros((1, 16, rows, 256)), bank, idx)
            qsa_rows_attend.values(mx.zeros((1, 2, 8, rows, 2052)), bank, idx, heads=16, dtype=mx.float32)
        return tuple(asked)

    try:
        assert ask(3) == ask(17) == ask(23) == ask(32)
        assert all("uint ROWS = uint(" in source and "ROWS =" not in header for _, header, source in ask(24))
        assert ask(4) != ask(8) and "ROWS = 8u" in ask(8)[0][1]  # a round keeps its own
    finally:
        qsa_rows_attend._scores_kernel.cache_clear(), qsa_rows_attend._values_kernel.cache_clear()


def test_a_prompt_step_without_tensor_units_counts_what_ran(monkeypatch):
    """On M1 to M4 the prompt runs the kernels every Mac has. Each request was marked a fallback there."""

    from mtplx import generation
    from mtplx.kernels import gdn_prefill_prework as prework

    monkeypatch.setattr(prework, "_kernel", lambda: lambda **call: [mx.zeros(s) for s in call["output_shapes"]])
    coverage = generation._PrefillCoverage()
    with mx.stream(mx.cpu), coverage.forward():
        pass
    assert (coverage.native_steps, coverage.total_steps) == (0, 1)
    with mx.stream(mx.cpu), coverage.forward():
        prework.gdn_prefill_prework(
            mx.zeros((1, 32, 8192), mx.bfloat16), mx.zeros((1, 3, 8192), mx.bfloat16), mx.zeros((8192, 4), mx.bfloat16), 1.0)
    assert (coverage.native_steps, coverage.total_steps) == (1, 2)
    assert coverage.routes["custom_kernel_chunks"]["gdn_prefill_prework"] == 1


def _plain_loop(state, prompt_ids, *, cancel_event, token_callback, **_):
    """What an answer without drafts does: it writes until it is through and looks at no stop flag."""

    for written in range(10_000):
        token_callback([1])
        state.each_word()
    raise AssertionError("nobody ended it")


@pytest.mark.parametrize("ends, words, state_after", [("a request", 3, "ok"), ("its time", 5, "incomplete")])
def test_a_rehearsal_in_the_plain_loop_ends_for_a_request_and_by_its_time(monkeypatch, ends, words, state_after):
    """Six people waited 55 seconds for one that wrote 6,431 words: drafting had been switched off, the plain loop has no
    rounds to prove, and only the rounds looked at the stop flag."""

    clock, calls = [100.0], []
    monkeypatch.setattr(rehearsal, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, (2048,)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    scheduler = FakeScheduler()
    state = make_state(scheduler)
    written = []

    def each_word():
        written.append(1)
        clock[0] += 1.1
        if ends == "a request" and len(written) == words:
            state._http_active_generation_requests = 1

    def generate(state, prompt_ids, **kwargs):
        calls.append(1)
        if ends == "a request" and len(calls) == 2:  # the next pause
            rehearsal.active().walk = SimpleNamespace(proved=True)
            return {"stats": {}}
        try:
            return _plain_loop(state, prompt_ids, **kwargs)
        finally:
            state._http_active_generation_requests = 0

    state.each_word = each_word
    monkeypatch.setattr(server, "_run_generation", generate)
    status = {}
    server._BackgroundWarmup(state, status, [1]).submit(0)
    scheduler.drain()
    step = status["background"]["steps"][0]
    assert len(written) == words and step["state"] == state_after
    assert (len(calls), step.get("error")) == ((2, None) if ends == "a request" else (1, server._BackgroundWarmup.NO_DRAFTS))


def test_nothing_is_rehearsed_while_drafting_is_off_and_its_sizes_are_when_it_comes_back(monkeypatch):
    """The app's depth slider switches it off and on while the server runs."""

    ran = []
    monkeypatch.setattr(server._BackgroundWarmup, "LONGEST_REHEARSAL", 0)
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: (tokens // 4096 + 1) * 4096, (4096, 8192)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])

    def generate(state, prompt_ids, **kwargs):
        ran.append(rehearsal.active().context // 4096 * 4096 + 4096)
        rehearsal.active().walk, rehearsal.active().held = SimpleNamespace(proved=True), rehearsal.active().context
        return {"stats": {}}

    monkeypatch.setattr(server, "_run_generation", generate)
    scheduler = FakeScheduler()
    state = make_state(scheduler, generation_mode="ar")
    warming = server._BackgroundWarmup(state, {}, [1])
    warming.submit(0)
    warming.follow(3000)
    scheduler.drain()
    assert ran == [] and {s["error"] for s in warming.steps} == {warming.NO_DRAFTS}
    state.args.generation_mode = "mtp"
    for _ in range(2):
        warming.follow(3000)
        scheduler.drain()
    assert ran == [4096, 8192]
