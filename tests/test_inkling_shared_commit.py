"""Several streams' commits after one shared step, written together (``fast.shared_commit``, ``state.commit_streams``).

The writes are copies, so every stream's cache must hold exactly the bytes its own ``DecodeState.commit`` writes: every
key and value row (window rings across a wrap, global banks across a growth), every convolution tail, every counter.
On the CPU the engine's ``write_history_rows_many`` is stood in for by library slice updates with its semantics (the
engine's writer itself is checked against one ``write_history_rows`` a stream on the GPU: ``k1/many_writer_bits.py``).
Then the driver's protocol: ``streams.run_round`` collects the commits a shared round's bodies ask for, writes them
together, finishes each in its own stream's context, and serves alone what does not share.
"""

import contextvars
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.models.inkling import generation, streams  # noqa: E402
from mtplx.models.inkling.fast import shared_commit, shared_round  # noqa: E402
from mtplx.models.inkling.fast.decoder import FastPending  # noqa: E402
from mtplx.models.inkling.fast.routes import fast_route_counts  # noqa: E402
from mtplx.models.inkling.fast.state import BANK_STEP, MANY_STREAMS, VisitDelta, commit_streams  # noqa: E402

WINDOW, HEADS, DIM, KEEP = 16, 2, 8, 3
WIDTHS = (HEADS * DIM, HEADS * DIM, 24, 24)


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


def _model(local=(True, False, True, False)):
    layers = [SimpleNamespace(sliding=s, convs=[SimpleNamespace(weight=mx.zeros((KEEP + 1, w))) for w in WIDTHS])
              for s in local]
    config = {"num_key_value_heads": HEADS, "head_dim": DIM, "sliding_window_size": WINDOW,
              "sconv_kernel_size": KEEP + 1}
    return SimpleNamespace(config=config, layers=layers, visit_order=tuple(range(len(local))),
                           embed_tokens=SimpleNamespace(weight=mx.zeros((1,), mx.bfloat16)))


def _state(model, length, seed):
    from mlx_lm.models.cache import ArraysCache, KVCache

    from mtplx.models.inkling.cache import WindowCache
    from mtplx.models.inkling.fast.state import DecodeState

    key = mx.random.key(seed)
    cache = []
    for layer in model.layers:
        kv = WindowCache(max_size=WINDOW) if layer.sliding else KVCache()
        key, k1 = mx.random.split(key)
        rows = mx.random.normal((1, HEADS, length, DIM), key=k1).astype(mx.bfloat16)
        kv.update_and_fetch(rows, (rows * 2).astype(mx.bfloat16))
        conv = ArraysCache(4)
        for slot, width in enumerate(WIDTHS):
            key, k2 = mx.random.split(key)
            conv[slot] = mx.random.normal((1, KEEP, width), key=k2)
        cache.extend((kv, conv))
    state = DecodeState(model, cache)
    state.prepare()
    mx.eval(state.arrays())
    return state


def _panel(model, rows, seed):
    """One shared step's whole-panel deltas: every visit's rows of every stream, one after another."""
    key = mx.random.key(seed)
    out = []
    for _ in model.layers:
        key, k1, k2, *kt = mx.random.split(key, 7)
        keys = mx.random.normal((1, HEADS, rows, DIM), key=k1).astype(mx.bfloat16)
        values = mx.random.normal((1, HEADS, rows, DIM), key=k2).astype(mx.bfloat16)
        taps = tuple(mx.random.normal((1, rows, w), key=k) for w, k in zip(WIDTHS, kt))
        out.append(VisitDelta(keys, values, taps))
    mx.eval([d.arrays() for d in out])
    return out


def _own(panel, start, width):
    """A stream's own deltas: its rows of the panel (as ``shared.split`` cuts them)."""
    return [VisitDelta(d.keys[:, :, start:start + width], d.values[:, :, start:start + width],
                       tuple(t[:, start:start + width] for t in d.taps)) for d in panel]


def _many(calls=None):
    """What the engine's ``write_history_rows_many`` writes, in library slice updates: stream s's rows
    ``[start, start + count)`` of the panel at its history's rows ``offset + i`` (modulo ``ring`` for a ring)."""

    def write(histories, panel, plan):
        assert 1 <= len(histories) <= MANY_STREAMS and len(plan) == len(histories)
        if calls is not None:
            calls.append(len(histories))
        out = []
        for history, (offset, start, count, ring) in zip(histories, plan):
            new = mx.array(history)
            for i in range(count):
                row = (offset + i) % ring if ring else offset + i
                new[:, :, row:row + 1, :] = panel[:, :, start + i:start + i + 1, :]
            out.append(new)
        return out

    return write


def _bits(a):
    view = mx.uint16 if a.dtype.size == 2 else mx.uint32
    return mx.contiguous(a).view(view)


def _same(a, b):
    assert a.length == b.length and int(a.pos.item()) == int(b.pos.item())
    for visit in range(len(a.local)):
        ka, kb = a.cache[2 * visit], b.cache[2 * visit]
        assert ka.offset == kb.offset
        if a.local[visit]:
            assert ka._idx == kb._idx
    left, right = a.arrays(), b.arrays()
    assert len(left) == len(right)
    for x, y in zip(left, right):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert bool(mx.array_equal(_bits(x), _bits(y)).item())


# Ten streams (two launches a visit: 8 and 2): windows short of, at and across the 16-row ring's wrap, a bank across
# its growth, one-row and full-width rounds.
LENGTHS = (11, 14, 15, 16, 30, BANK_STEP - 3, 3, 12, 14, 20)
WIDTHS_OF = (8, 5, 1, 3, 8, 6, 4, 6, 7, 2)
KEPT = (8, 3, 1, 2, 5, 6, 4, 6, 7, 1)


@pytest.mark.parametrize("seed", [0, 1])
def test_streams_committed_together_hold_the_bytes_of_their_own_commits(seed):
    model = _model()
    starts = [sum(WIDTHS_OF[:s]) for s in range(len(WIDTHS_OF))]
    panel = _panel(model, sum(WIDTHS_OF), seed=40 + seed)
    alone = [_state(model, n, seed=100 * seed + s) for s, n in enumerate(LENGTHS)]
    together = [_state(model, n, seed=100 * seed + s) for s, n in enumerate(LENGTHS)]
    for st, start, width, kept in zip(alone, starts, WIDTHS_OF, KEPT):
        st.commit(_own(panel, start, width), kept)
    calls = []
    plans = [(panel, start, _own(panel, start, width)) for start, width in zip(starts, WIDTHS_OF)]
    assert commit_streams(together, plans, list(KEPT), writer=_many(calls))
    mx.eval([st.arrays() for st in alone + together])
    for a, b, n, kept in zip(alone, together, LENGTHS, KEPT):
        assert b.length == n + kept
        _same(a, b)
    # Each visit: the keys and the values of 8 streams in one launch, then of the last 2.
    assert calls == [MANY_STREAMS, MANY_STREAMS, 2, 2] * len(model.layers)
    # The bank that crossed its capacity grew to the next step, as its own commit grows it.
    assert together[5].cache[2 * 1].keys.shape[2] == 2 * BANK_STEP


def test_a_refused_commit_writes_nothing():
    model = _model()
    panel = _panel(model, 9, seed=3)
    plans = [(panel, 0, _own(panel, 0, 4)), (panel, 4, _own(panel, 4, 5))]

    def fresh():
        return [_state(model, 14, seed=1), _state(model, 30, seed=2)]

    def unchanged(states, before):
        for st, (length, arrays) in zip(states, before):
            assert st.length == length
            assert all(x is y for x, y in zip(st.arrays(), arrays))

    for case in ("no writer", "another panel", "nothing kept", "too many kept"):
        states = fresh()
        before = [(st.length, st.arrays()) for st in states]
        args = [list(plans), [3, 2]]
        if case == "another panel":
            args[0][1] = (_panel(model, 9, seed=4), 4, _own(panel, 4, 5))
        elif case == "nothing kept":
            args[1] = [3, 0]
        elif case == "too many kept":
            args[1] = [5, 2]
        writer = None if case == "no writer" else _many()
        # On the CPU there is no engine writer: without one given, nothing is written.
        assert commit_streams(states, *args, writer=writer) is False, case
        unchanged(states, before)


def test_a_writer_that_fails_leaves_every_stream_where_it_was():
    model = _model()
    panel = _panel(model, 9, seed=3)
    plans = [(panel, 0, _own(panel, 0, 4)), (panel, 4, _own(panel, 4, 5))]
    states = [_state(model, 14, seed=1), _state(model, BANK_STEP - 2, seed=2)]
    reference = [_state(model, 14, seed=1), _state(model, BANK_STEP - 2, seed=2)]
    seen = []

    def failing(histories, panel_rows, plan):
        seen.append(len(histories))
        if len(seen) == 3:
            raise RuntimeError("refused launch")
        return _many()(histories, panel_rows, plan)

    with pytest.raises(RuntimeError):
        commit_streams(states, plans, [3, 4], writer=failing)
    # Nothing moved: the same lengths and counters, the same rows (a grown bank holds them in more room).
    for st, ref in zip(states, reference):
        assert st.length == ref.length
        for visit in range(len(st.local)):
            kv, kr = st.cache[2 * visit], ref.cache[2 * visit]
            assert kv.offset == kr.offset
            rows = kr.keys.shape[2] if st.local[visit] else ref.length
            assert bool(mx.array_equal(_bits(kv.keys[:, :, :rows]), _bits(kr.keys[:, :, :rows])).item())
            assert bool(mx.array_equal(_bits(kv.values[:, :, :rows]), _bits(kr.values[:, :, :rows])).item())


def _request(panel_id, kept=2, total=4, pending=True):
    state = SimpleNamespace()
    if pending:
        tapes = FastPending(state, [object()], total)
        tapes.panel = (panel_id, 0)
    else:
        tapes = [object()]
    return generation.CommitRequest(None, None, None, tapes, kept, total)


def test_write_together_groups_by_panel_and_counts_what_it_leaves_alone(monkeypatch):
    p1, p2, p3 = object(), object(), object()
    given = []

    def fake(states, panels, kepts, writer=None):
        given.append((len(states), panels[0][0]))
        return panels[0][0] is not p3

    monkeypatch.setattr(shared_commit, "commit_streams", fake)
    shared_a = [_request(p1) for _ in range(3)]
    single = _request(p2)
    not_shared = _request(None, pending=False)
    declined = [_request(p3) for _ in range(2)]
    wrong_kept = _request(p1, kept=5, total=4)
    before = dict(fast_route_counts())
    written, alone = shared_commit.write_together([shared_a[0], single, not_shared, shared_a[1], declined[0],
                                                   wrong_kept, shared_a[2], declined[1]])
    after = fast_route_counts()

    def grew(name):
        return after.get(name, 0) - before.get(name, 0)

    assert written == shared_a
    assert sorted(map(id, alone)) == sorted(map(id, [single, not_shared, wrong_kept, *declined]))
    assert given == [(3, p1), (2, p3)]
    assert grew("shared.commit.n3") == 1 and grew("shared.commit.rows") == 6
    assert grew("shared.commit.alone.single") == 1
    assert grew("shared.commit.alone.not_shared") == 2      # a list of tapes, and a kept count past its rows
    assert grew("shared.commit.alone.declined") == 2


NAME = contextvars.ContextVar("test_stream_name", default=None)


def _committing_body(name, rt, log, pending):
    NAME.set(name)
    tokens, cache = [], [[], []]
    boundary = generation.Boundary(tokens, cache, 4)
    yield boundary
    served = yield generation.RoundRequest(None, 0, cache, 3, position=4, seed=1, temperature=1.0,
                                           draft_temperature=1.0, commit=False, stops=(), remaining=9)
    log.append(("round", name, served))
    reply = yield generation.CommitRequest(rt, cache, None, pending, 2, 4)
    log.append(("resumed", name, reply))
    tokens.append(0)
    return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())


def _committing_rt(log):
    fast = SimpleNamespace(finish_commit=lambda cache, features, pending, kept: log.append(("finished", NAME.get())))
    return SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None, fast=fast,
                           commit=lambda cache, features, pending, kept, total: log.append(("alone", NAME.get())))


def _open_committing(monkeypatch, rt, log, names="abcd"):
    pendings = {n: FastPending(SimpleNamespace(), [object()], 4) for n in names}
    monkeypatch.setattr(streams, "_scoped_body",
                        lambda rt_, prompt, kwargs: _committing_body(kwargs["name"], rt, log, pendings[kwargs["name"]]))
    return [streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in names]


def test_a_shared_rounds_commits_are_written_together_then_finished_in_each_stream(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "0")
    log = []
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_o: [("shared", r.proposals) for r in requests])

    def together(requests):
        names = [NAME.get() for _ in requests]  # the driver's context: no stream's
        log.append(("together", len(requests), names))
        return requests[:3], requests[3:]

    monkeypatch.setattr(shared_commit, "write_together", together)
    rt = _committing_rt(log)
    made = _open_committing(monkeypatch, rt, log)
    record = streams.run_round(rt, made)
    assert all(s.done for s in made)
    assert [streams.finish_stream(rt, s).tokens for s in made] == [[0]] * 4
    assert log == ([("round", n, ("shared", 3)) for n in "abcd"]
                   + [("together", 4, [None] * 4)]
                   + [("finished", "a"), ("resumed", "a", None), ("finished", "b"), ("resumed", "b", None),
                      ("finished", "c"), ("resumed", "c", None), ("alone", "d"), ("resumed", "d", None)])
    assert record.route == "shared" and set(record.phases) >= {"walk", "commit"}


def test_a_failed_write_together_serves_every_commit_alone(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "0")
    log = []
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_o: [("shared", r.proposals) for r in requests])

    def broken(requests):
        raise ValueError("no launch")

    monkeypatch.setattr(shared_commit, "write_together", broken)
    rt = _committing_rt(log)
    made = _open_committing(monkeypatch, rt, log, names="ab")
    before = streams.route_counts()
    streams.run_round(rt, made)
    assert streams.route_counts().get("fallback.shared_commit_error.ValueError", 0) == \
        before.get("fallback.shared_commit_error.ValueError", 0) + 1
    assert [e for e in log if e[0] in ("alone", "finished")] == [("alone", "a"), ("alone", "b")]
    assert [streams.finish_stream(rt, s).tokens for s in made] == [[0], [0]]


def test_a_failed_finish_fails_that_stream_alone(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "0")
    log = []
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_o: [("shared", r.proposals) for r in requests])
    monkeypatch.setattr(shared_commit, "write_together", lambda requests: (list(requests), []))
    rt = _committing_rt(log)

    def finish(cache, features, pending, kept):
        if NAME.get() == "b":
            raise RuntimeError("b's observe")
        log.append(("finished", NAME.get()))

    rt.fast.finish_commit = finish
    made = _open_committing(monkeypatch, rt, log, names="abc")
    streams.run_round(rt, made)
    assert streams.finish_stream(rt, made[0]).tokens == [0]
    with pytest.raises(RuntimeError, match="b's observe"):
        streams.finish_stream(rt, made[1])
    assert streams.finish_stream(rt, made[2]).tokens == [0]


def test_a_pipelined_rounds_commit_is_served_alone_when_delivered(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "1")
    log = []
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_o: [("shared", r.proposals) for r in requests])
    rt = _committing_rt(log)
    made = _open_committing(monkeypatch, rt, log, names="abcd")
    calls = 0
    while not all(s.done for s in made):
        streams.run_round(rt, made)
        calls += 1
        assert calls < 5
    assert sorted(e for e in log if e[0] == "alone") == [("alone", n) for n in "abcd"]
    assert [streams.finish_stream(rt, s).tokens for s in made] == [[0]] * 4


def test_the_shared_commit_switch(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_SHARED_COMMIT", raising=False)
    assert generation.shared_commit_enabled()
    monkeypatch.setenv("MTPLX_INKLING_SHARED_COMMIT", "0")
    assert not generation.shared_commit_enabled()
