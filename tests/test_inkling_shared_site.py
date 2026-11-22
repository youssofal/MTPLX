"""The shared verify step's replay site: what it binds as inputs, and the integers a step reads from them (CPU)."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.models.inkling.fast import shared, shared_site


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


class _Ring:
    def __init__(self, idx, rows=4):
        self._idx = idx
        self.keys = mx.zeros((1, 2, rows, 4))
        self.values = mx.zeros((1, 2, rows, 4))


class _Tails:
    def __init__(self):
        self.cache = [mx.zeros((1, 3, 4)) for _ in range(4)]


class _State:
    """Two visits (one window ring of 4 rows, one global bank) at ``length`` committed tokens."""

    def __init__(self, length, slot):
        self.length, self.window, self.local = length, 4, (True, False)
        self.cache = [_Ring(slot + 1), _Tails(), _Ring(0, rows=8), _Tails()]


def test_a_step_reads_every_integer_from_the_given_arrays():
    pos, cnt, new = mx.array([9, 3], mx.uint32), mx.array([4, 3], mx.uint32), mx.array([0, 2], mx.uint32)
    wcaps, gcaps = mx.array([4, 4], mx.uint32), mx.array([8, 16], mx.uint32)
    seg, rows = mx.array([0, 1, 1 << 16], mx.uint32), mx.array([9, 10, 3], mx.uint32)
    segments = shared.Segments([2, 1], [9, 3], (seg, rows, pos, cnt, new, wcaps, gcaps))
    assert segments.seg is seg and segments.pos_rows is rows
    assert segments.integers(None, 0, True) == (pos, cnt, new)
    assert segments.integers(None, 1, False) == (pos, pos, pos)
    assert segments.scalar(1, "count", 3).tolist() == [3]
    assert segments.scalar(1, "newest", 2).tolist() == [2]
    assert segments.scalar(0, "pos", 9).tolist() == [9] and segments.scalar(0, "length", 9).tolist() == [9]
    assert segments.slices == [(0, 2), (2, 3)]
    assert shared._caps(segments, None, 0, True) is wcaps and shared._caps(segments, None, 1, False) is gcaps
    # Without them the same integers are made from the lengths and the buffers.
    plain = shared.Segments([2, 1], [9, 3])
    assert plain.seg.tolist() == seg.tolist() and plain.pos_rows.tolist() == rows.tolist()
    assert shared._caps(plain, [_State(9, 0), _State(3, 2)], 1, False).tolist() == [8, 8]


def test_the_site_binds_ids_integers_then_each_streams_history():
    a, b = _State(9, 0), _State(3, 2)
    ids = mx.array([5, 6, 7], mx.int32)
    arrays, inputs = shared_site.step_inputs([a, b], ids, [2, 1])
    seg, pos_rows, pos, cnt, new, wcaps, gcaps = arrays
    assert seg.tolist() == [0, 1, 1 << 16] and pos_rows.tolist() == [9, 10, 3]
    assert pos.tolist() == [9, 3] and cnt.tolist() == [4, 3] and new.tolist() == [0, 2]
    assert wcaps.tolist() == [4, 4] and gcaps.tolist() == [8, 8]
    assert inputs[0] is ids and inputs[1:8] == [seg, pos_rows, pos, cnt, new, wcaps, gcaps]
    # per stream, per visit: keys, values, four tails
    assert len(inputs) == 8 + 2 * 2 * 6
    assert inputs[8] is a.cache[0].keys and inputs[9] is a.cache[0].values and inputs[10] is a.cache[1].cache[0]
    assert inputs[20] is b.cache[0].keys


def test_the_site_declines_rings_out_of_step_and_shared_buffers():
    skewed = _State(9, 0)
    skewed.local = (True, True)
    skewed.cache[2] = _Ring(3)
    assert shared_site.step_inputs([skewed, _State(3, 2)], mx.array([1, 2]), [1, 1]) == (None, "ring_skew")
    a, b = _State(9, 0), _State(3, 2)
    b.cache[1] = a.cache[1]                         # two streams holding one tail array
    assert shared_site.step_inputs([a, b], mx.array([1, 2]), [1, 1]) == (None, "shared_input")
    grown = _State(9, 0)
    grown.local = (True, False, False)
    grown.cache += [_Ring(0, rows=16), _Tails()]    # two global banks of other capacities
    assert shared_site.step_inputs([grown, _State(3, 2)], mx.array([1, 2]), [1, 1]) == (None, "bank_skew")


def test_attention_groups_follow_the_launches_streams(monkeypatch):
    from mtplx.models.inkling.fast import streams_attend

    monkeypatch.setattr(streams_attend, "reason", lambda *a, **k: None)
    monkeypatch.setattr(shared, "streams_attend_enabled", lambda: True)
    model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((1,), mx.bfloat16)))
    states = [_State(9, 0) for _ in range(10)]
    assert shared_site._attention_groups(model, states[:3], [2, 1, 3]) == (6,)
    assert shared_site._attention_groups(model, states, [1] * 8 + [2, 3]) == (8, 5)
    assert shared_site._attention_groups(model, states[:1], [3]) is None
    monkeypatch.setattr(streams_attend, "reason", lambda *a, **k: "dtype")
    assert shared_site._attention_groups(model, states[:3], [2, 1, 3]) is None


def test_the_site_is_off_unless_switched_on(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_SHARED_NATIVE", raising=False)
    assert not shared_site.enabled()
    monkeypatch.setenv("MTPLX_INKLING_SHARED_NATIVE", "1")
    assert shared_site.enabled()


def test_a_first_use_proof_compares_each_stream_with_its_own_step():
    from mtplx.models.inkling.fast.state import VisitDelta

    widths = [2, 3]
    rows = sum(widths)
    logits = mx.arange(rows * 4, dtype=mx.float32).reshape(1, rows, 4)
    captures = [mx.arange(rows * 3, dtype=mx.float32).reshape(1, rows, 3)]
    deltas = [VisitDelta(mx.ones((1, 2, rows, 4)), mx.zeros((1, 2, rows, 4)),
                         tuple(mx.full((1, rows, 2), float(i)) for i in range(4)))]
    segments = shared.Segments(widths, [5, 9])
    result = (logits, captures, deltas, segments)
    parts = shared.split(*result)
    calls = []

    def solo(ids, state):
        calls.append((ids.tolist(), state))
        s = len(calls) - 1
        return parts[s]

    blocks = [mx.array([1, 2]), mx.array([3, 4, 5])]
    assert shared.check(None, blocks, ["a", "b"], None, result, solo=solo) == (True, None)
    assert calls == [([1, 2], "a"), ([3, 4, 5], "b")]

    def wrong(ids, state):
        got = parts[1 if state == "b" else 0]
        if state == "b":
            return (got[0] + 1, got[1], got[2])
        return got

    assert shared.check(None, blocks, ["a", "b"], None, result, solo=wrong) == (False, "stream 1 logits")


def test_a_proof_finds_the_first_pair_that_differs_in_any_bit():
    a = mx.array([0.0, 1.0, 2.0], mx.float32)
    neg = mx.array([-0.0, 1.0, 2.0], mx.float32)           # equal values, another bit pattern
    pairs = [(a, a), (a, neg), (a, a + 1)]
    assert shared._first_unequal(["same", "signed zero", "later"], pairs) == "signed zero"
    assert shared._first_unequal(["same"], [(a, a)]) is None and shared._first_unequal([], []) is None
    assert shared._first_unequal(["shape"], [(a, a[:2])]) == "shape"
    assert shared._first_unequal(["type"], [(a, a.astype(mx.bfloat16))]) == "type"
