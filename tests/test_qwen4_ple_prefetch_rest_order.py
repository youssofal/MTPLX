"""The rest-of-prompt page warm of the n-gram table reads in need order.

``NGramEmbedding.first_gather_prefetch_rest`` warms the rows of every chunk
after the first while the first forward runs.  On a table that is partly out
of core its reads go through the sidecar's first-in-first-out pread pool, the
same pool every chunk's own gather queues on.  Queued all at once in file
order, the whole prompt's reads stood in front of the third chunk's gather and
the GPU waited for the last of them (64K cold, 128 GB Mac, 2026-11-11: 3.7 s
with no forward started).  These tests pin the order: one span at a time, the
earliest span first, each row once, each span finished before the next is
queued.

No model and no GPU: the method is called on a stand-in with a recording
sidecar.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mtplx import ple_row_gather as row_gather
from mtplx.models import qwen4_exp


class _RecordingSidecar:
    bits = 4

    def __init__(self, pool=True):
        self._maps = {name: (object(), "U32") for name in ("weight", "scales", "biases")}
        self._pool = object() if pool else None
        self.events: list[tuple] = []
        self._inside = False

    def _warm(self, rows, *, counted=True, only=None):
        # A real warm blocks until its reads are done; a second call that
        # arrived while one was running would mean two spans in the queue.
        assert not self._inside
        self._inside = True
        self.events.append(("warm", [int(r) for r in rows], counted, None if only is None else tuple(only)))
        self._inside = False

    def _submit_warm(self, rows, *, counted, only=None):
        self.events.append(("submit_without_waiting", len(rows)))
        return ()


def _embedding(sidecar, spans):
    def span_rows(plan_ids, start, end):
        return np.asarray(spans[(int(start), int(end))], dtype=np.int64)

    return SimpleNamespace(
        ngram_embedding=SimpleNamespace(_sidecar=sidecar),
        _prefill_span_rows=span_rows,
        _sidecar_map_names=lambda _sidecar: ("weight", "scales", "biases"),
    )


SPANS = {
    (4, 8): [50, 10, 90, 10],
    (8, 12): [90, 20],
    (12, 16): [10, 50],  # nothing new
    (16, 18): [70, 20, 5],
}


def _advice(monkeypatch, answers):
    """Stand in for the kernel: record what is asked, answer from ``answers``
    (a number of runs, or None for "cannot be advised")."""

    asked: list[tuple] = []
    replies = iter(answers)

    def advise_rows(maps, rows):
        reply = next(replies)
        asked.append((len(maps), [int(r) for r in rows], reply))
        return reply

    monkeypatch.setattr(row_gather, "advise_rows", advise_rows)
    return asked


def test_cold_rows_are_asked_of_the_kernel_in_the_order_they_are_needed(monkeypatch):
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("pread", 0.5))
    monkeypatch.setattr(row_gather, "cold_map_names", lambda maps, rows, **_: ["weight"])
    asked = _advice(monkeypatch, [3, 1, 2])
    sidecar = _RecordingSidecar()
    record: dict = {}
    touched = qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
        _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, record
    )
    # The earliest span first, each row once, the cold map only; no thread
    # of the pool reads anything.
    assert asked == [(1, [10, 50, 90], 3), (1, [20], 1), (1, [5, 70], 2)]
    assert sidecar.events == []
    assert touched == 6 == record["prefetch_rest_rows"] == record["prefetch_rest_advised_rows"]
    assert record["prefetch_rest_path"] == "advise"


def test_a_refusal_hands_that_span_and_the_rest_to_the_pool(monkeypatch):
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("pread", 0.5))
    monkeypatch.setattr(row_gather, "cold_map_names", lambda maps, rows, **_: ["weight"])
    asked = _advice(monkeypatch, [3, None])
    sidecar = _RecordingSidecar()
    record: dict = {}
    qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
        _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, record
    )
    # Asked twice, never again after the refusal.
    assert [reply for _maps, _rows, reply in asked] == [3, None]
    assert sidecar.events == [
        ("warm", [20], False, ("weight",)),
        ("warm", [5, 70], False, ("weight",)),
    ]
    assert record["prefetch_rest_rows"] == 6 and record["prefetch_rest_advised_rows"] == 3
    assert record["prefetch_rest_path"] == "advise_then_pread"


def test_without_advice_cold_rows_are_read_a_span_at_a_time_by_the_pool(monkeypatch):
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("pread", 0.5))
    monkeypatch.setattr(row_gather, "cold_map_names", lambda maps, rows, **_: ["weight"])
    _advice(monkeypatch, [None])
    sidecar = _RecordingSidecar()
    record: dict = {}
    touched = qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
        _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, record
    )
    assert sidecar.events == [
        ("warm", [10, 50, 90], False, ("weight",)),
        ("warm", [20], False, ("weight",)),
        ("warm", [5, 70], False, ("weight",)),
    ]
    assert touched == 6 == record["prefetch_rest_rows"]
    assert record["prefetch_rest_path"] == "pread"


def test_unknown_residency_reads_every_map(monkeypatch):
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("pread", None))
    monkeypatch.setattr(row_gather, "cold_map_names", lambda maps, rows, **_: None)
    asked = _advice(monkeypatch, [None])
    sidecar = _RecordingSidecar()
    qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
        _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, {}
    )
    assert asked[0][0] == 3  # all three maps were offered to the kernel
    assert [event[3] for event in sidecar.events] == [None, None, None]


def test_rows_in_core_are_touched_off_the_maps_and_never_reach_the_pool(monkeypatch):
    touched_rows = []
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("vectorized", 1.0))
    monkeypatch.setattr(
        row_gather, "touch_rows", lambda maps, rows, **_: touched_rows.append(list(map(int, rows))) or len(rows)
    )
    sidecar = _RecordingSidecar()
    record: dict = {}
    qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
        _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, record
    )
    assert sidecar.events == []
    assert touched_rows == [[5, 10, 20, 50, 70, 90]]
    assert record["prefetch_rest_path"] == "vectorized"


def test_cold_rows_without_a_pool_are_left_to_their_chunks(monkeypatch):
    monkeypatch.setattr(row_gather, "warm_decision", lambda maps, rows, **_: ("pread", 0.2))
    sidecar = _RecordingSidecar(pool=False)
    record: dict = {}
    assert (
        qwen4_exp.NGramEmbedding.first_gather_prefetch_rest(
            _embedding(sidecar, SPANS), np.arange(18, dtype=np.int64), 4, record
        )
        == 0
    )
    assert sidecar.events == [] and record["prefetch_rest_path"] == "skipped"
