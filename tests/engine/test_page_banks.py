"""A bank of pages keeps its programs when it grows: rows are reached by page number, never by the bank's length."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine import runtime
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR
from mtplx.engine.site import PagedPageOffsets, ReplaySite

PAGE, DIM = 8, 64
WINDOWS = [(0, 0, PagedPageOffsets((1,)), 1, 1)]


@mx.compile
def _round(bank, pages, rows, values):
    """Each stream writes one row of its page and reads the page back."""

    flat = bank.reshape(-1, DIM)
    flat[(pages * PAGE + rows).astype(mx.uint32)] = values
    bank = flat.reshape(bank.shape)
    return [bank[pages].sum(axis=1), bank]


class _Streams:
    def __init__(self, pages: int) -> None:
        self.site = ReplaySite("test.pages", family_spans_rows=True)
        self.truth = np.zeros((pages, PAGE, DIM), dtype=np.float32)
        self.bank = mx.zeros((pages, PAGE, DIM))
        self.step = 0

    def resize(self, pages: int) -> None:
        keep = min(pages, len(self.truth))
        bank = mx.zeros((pages, PAGE, DIM))
        bank[:keep] = self.bank[:keep]
        mx.eval(bank)
        self.bank = bank
        self.truth = np.array(bank)

    def round(self, *pages: int) -> str:
        self.step += 1
        row, values = self.step % PAGE, np.full((len(pages), DIM), self.step, dtype=np.float32)
        values += np.arange(len(pages), dtype=np.float32)[:, None]
        inputs = [self.bank, mx.array(pages, dtype=mx.int32), mx.array([row] * len(pages)), mx.array(values)]
        self.bank = None  # the round alone holds the bank it writes
        assert self.site.plan("step", family="step")
        ticket = self.site.begin("step", inputs, planned=True, windows=WINDOWS)
        outputs = ticket.outputs if ticket.native else _round(*inputs)
        inputs.clear()
        if not ticket.native:
            mx.eval(outputs)
        ticket.finish(outputs)
        self.truth[list(pages), row] = values
        read, self.bank = outputs
        assert np.array_equal(np.array(read), self.truth[list(pages)].sum(axis=1))
        assert np.array_equal(np.array(self.bank), self.truth)
        return ticket.kind


@pytest.mark.skipif(mx.default_device() == mx.cpu, reason="the engine replays on the GPU")
def test_a_bank_that_grows_or_shrinks_keeps_its_program() -> None:
    if runtime.mode() != "auto" or ReplaySite("probe")._resolve_engine() is None:
        pytest.skip("the native engine is not here")
    streams = _Streams(4)
    kinds = [streams.round(1, 3) for _ in range(6)]
    assert kinds[-2:] == ["native", "native"]
    streams.resize(9)
    assert streams.round(7, 8) == "native"  # pages the recording never had
    streams.resize(3)
    assert streams.round(2, 0) == "native"
    assert streams.site.report()["programs_live"] == 1


def _recording(pages: int, *, copied: bool = False) -> ProgramIR:
    shape = (pages, PAGE, DIM)
    bank = ArrayIR(0, 0, shape, "float32", (PAGE * DIM, DIM, 1), 4 * pages * PAGE * DIM, pages * PAGE * DIM, 3)
    return ProgramIR(
        name="pages",
        buffers=[BufferIR(0, "input", bank.nbytes, index=0, clobbered=not copied), BufferIR(1, "output", bank.nbytes, index=0)],
        steps=[],
        inputs=[bank],
        outputs=[ArrayIR(1 if copied else 0, 0, shape, "float32", bank.strides, bank.nbytes, bank.data_size, 3)],
        output_alias={} if copied else {0: 0},
    )


def test_a_recording_that_copied_its_bank_is_not_kept(monkeypatch) -> None:
    site = ReplaySite("test.pages")
    sealed: list[ProgramIR] = []
    monkeypatch.setattr(site, "_seal", lambda _engine, _key, entry: sealed.append(entry.ir))
    from mtplx.engine.site import _Entry

    entry = _Entry("x")
    entry.pages = (0,)
    site._take_recording(None, None, entry, _recording(4, copied=True))
    assert entry.state == "warming" and entry.ir is None  # a page bank something still held
    site._take_recording(None, None, entry, _recording(4))
    assert entry.state == "candidate" and entry.ir.page_inputs == (0,)
    # The pool grew before the second recording: that one starts over at its length.
    ticket = type("T", (), {"_key": "k"})()
    site._take_recording(None, ticket, entry, _recording(8))
    assert not sealed and entry.ir.inputs[0].shape[0] == 8
    site._take_recording(None, ticket, entry, _recording(8))
    assert len(sealed) == 1


def test_the_layout_key_leaves_out_only_the_number_of_pages() -> None:
    engine = ReplaySite("probe")._resolve_engine() if runtime.mode() == "auto" else None
    for keyed in (engine, object()):
        if keyed is None:
            continue
        def key(shape, pages=(0,)):
            arrays = [mx.zeros(shape), mx.zeros((3,))]
            mx.eval(arrays)
            return ReplaySite._layout_key(keyed, arrays, pages)
        assert key((4, 8, 2)) == key((9, 8, 2)) != key((4, 8, 3))
        assert key((4, 8, 2), ()) != key((9, 8, 2), ())
