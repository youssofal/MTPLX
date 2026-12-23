"""Rehearsals: what the idle server proves before anyone waits for it. No GPU, no model."""

from __future__ import annotations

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


def test_a_walk_proves_copied_rounds_and_the_draft_after_each():
    walk, order = _walk((3,), copied=range(2, 7))
    assert walk.proved
    assert set(order) == {(None, 3), (3, 3), *((3, w) for w in (2, 4, 5, 6)), *((w, 3) for w in (2, 4, 5, 6))}
    assert order[:8] == [(None, 3)] * 4 + [(3, 3)] * 4


def test_a_walk_leaves_the_last_round_of_a_capped_answer_for_last():
    """A width that is drafted is not walked as a copied one too: both ask for the same check."""
    walk, order = _walk((3, 2), copied=range(2, 7))
    assert walk.proved and walk.drafted == (3, 2)
    copied = {*((3, w) for w in (4, 5, 6)), *((w, 3) for w in (4, 5, 6))}
    assert set(order) == {(None, 3), (3, 3), *copied, (3, 2), (2, 3), (2, 2), (None, 2)}
    assert max(map(order.index, copied)) < order.index((3, 2))


def test_a_walk_gives_up_on_a_round_the_engine_refuses():
    walk, order = _walk((8, 4), compiled_after=99)
    assert not walk.proved and len(walk.unproved) == 6
    assert len(order) <= 6 * rehearsal.PAIR_ROUNDS + 6


def test_a_walk_ends_when_its_time_is_up():
    walk = rehearsal.Walk((8, 4), until=0.0)
    assert walk.next() is None and not walk.proved
    with rehearsal.rehearsing(0, seconds=0.0) as before_ready:
        assert before_ready.held == 0 and before_ready.start((8, 4)).next() is None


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

    with mx.stream(mx.cpu):
        entry = QSACache(4)
        entry.kv.keys = entry.kv.values = mx.random.normal((1, 2, 256, 8))
        entry.kv.offset, entry.raw_keys = 24, mx.random.normal((1, 256, 16))
        entry.pooled, entry.pooled_len = mx.random.normal((1, 64, 16)), 6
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


def test_a_rehearsal_that_met_a_request_goes_on_later(monkeypatch):
    monkeypatch.setattr(server, "_rehearsal_sizes", lambda state: (lambda tokens: 2048, (2048,)))
    monkeypatch.setattr(server, "_warmup_ladder_contexts", lambda state: [])
    calls = []

    def generate(state, prompt_ids, **kwargs):
        calls.append(1)
        if len(calls) < 12:  # more interruptions than the prompt ladder forgives
            raise server._StreamCancelled()
        rehearsal.active().walk = SimpleNamespace(proved=True)
        return {"stats": {}}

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


def test_every_short_end_of_a_prompt_is_made_of_a_few_widths():
    from mtplx.generation import SHORT_ENDS, split_short_end

    widths = set()
    for rows in range(1, 65):
        pieces = split_short_end([(0, 4096), (4096, 4096 + rows)])
        assert pieces[0] == (0, 4096) and pieces[-1][1] == 4096 + rows and len(pieces) <= 3
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
        widths |= {end - start for start, end in pieces[1:]}
    assert widths == set(SHORT_ENDS)
    assert split_short_end([(0, 65)]) == [(0, 65)] and split_short_end([]) == []


def test_the_drafter_lane_reads_a_short_end_in_pieces(monkeypatch):
    from mtplx.block_draft import serve_loop

    read = []

    class Trunk:
        args = SimpleNamespace(hidden_size=4, vocab_size=32, hc_count=1)
        model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((32, 4))),
                                layers=[SimpleNamespace(is_linear=False)] * 2)

        def make_cache(self):
            return []

        def __call__(self, ids, *, cache=None, taps=None, emit_logits=True, logits_keep=1):
            read.append((int(ids.shape[1]), emit_logits))
            return mx.zeros((1, 1, 32)) if emit_logits else None

    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda _n: 100)
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for widened, want in ((True, [100, 24, 1]), (False, [100, 25])):
            adapter = BlockDraftTargetAdapter(
                SimpleNamespace(model=Trunk()), tap_layers=(), block_size=8, compiled_verify=False, native_verify=False)
            adapter.is_widened = widened
            read.clear()
            adapter.prefill([i % 32 for i in range(125)], tail=0, reserve_tokens=8)
            assert [rows for rows, _ in read] == want and [last for _, last in read] == [False] * (len(want) - 1) + [True]
            assert adapter.prefill_chunks_total == len(want) and adapter.prefill_tokens_completed == 125
    finally:
        mx.set_default_device(before)


def test_an_idle_rehearsal_reads_a_prompt_that_ends_in_every_width():
    from mtplx.block_draft.serve_loop import lay_out_rehearsal
    from mtplx.generation import SHORT_ENDS

    with rehearsal.rehearsing(0) as idle:
        assert len(lay_out_rehearsal(None, idle, ())[0]) == sum(SHORT_ENDS)
    with rehearsal.rehearsing(0, seconds=2.0) as before_ready:
        assert len(lay_out_rehearsal(None, before_ready, ())[0]) == 24
    with rehearsal.rehearsing(0) as picture:
        assert lay_out_rehearsal(None, picture, (7, 8, 9))[0][:3] == [7, 8, 9]
