"""Long-context state on the native engine: state banks larger than the
executor's copy limit, through a replay site, the way the verify step writes
them (a few rows a round, in place).

At long context the engine left every round of a request for two reasons
that had nothing to do with the program's arithmetic (12 November 2026, the
real pack): a bank arriving in a buffer with less of the allocator's room
than the one the program was recorded in (``input_buffer_small``: 98 of 154
rounds of a cold 130K prompt, 80 of 81 of its follow-up turn), and the
first-use check needing a private copy of every bank the program writes
(``verify_memory``: every round above about 115K tokens in the founder's Pi
session). These tests reproduce both on a synthetic step with a 9 MiB bank.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.engine import runtime
from mtplx.engine.site import ReplaySite, compare_outputs

pytestmark = pytest.mark.skipif(
    not runtime.available(), reason=f"native engine unavailable: {runtime.unavailable()}"
)

ROWS, WIDTH, STEP = 4608, 1024, 4  # a 9 MiB float16 bank, four rows a round
BANK_BYTES = ROWS * WIDTH * 2


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    for name in (
        "MTPLX_NATIVE_ENGINE", "MTPLX_NATIVE_ENGINE_DUMP", "MTPLX_NATIVE_ENGINE_REPLAY",
        "MTPLX_NATIVE_ENGINE_PROFILE", "MTPLX_NATIVE_ENGINE_MIXED",
        "MTPLX_NATIVE_ENGINE_PROGRAMS", "MTPLX_NATIVE_ENGINE_PROGRAM_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    yield
    mx.clear_cache()


def _step(bank, rows, at):
    """A verify step's shape: write this round's rows at the bank's offset, read the bank."""

    bank = mx.slice_update(bank, rows, at, axes=(0,))
    window = mx.slice(bank, at, axes=(0,), slice_size=(STEP, WIDTH))
    return [bank, (window.astype(mx.float32) * 2.0).sum(axis=0), bank.sum(axis=0)]


def _rows(n: int):
    return mx.random.normal((STEP, WIDTH), key=mx.random.key(1000 + n)).astype(mx.float16)


class _Conversation:
    """One conversation's state, held as the product holds it: by a cache
    entry, handed to the site with the call's own list, and replaced by the
    lazy outputs before MLX evaluates them (so MLX writes the bank in place)."""

    def __init__(self, site, engine, *, room: int):
        self.site = site
        self.engine = engine
        bank = mx.random.normal((ROWS, WIDTH), key=mx.random.key(7)).astype(mx.float16)
        mx.eval(bank)
        self.cache = {"bank": engine.clone_layout(bank, min_length=BANK_BYTES + room) if room else bank}
        self.reference = mx.array(bank)  # what MLX alone computes, for comparison
        mx.eval(self.reference)
        self.offset = 16
        self.kinds: list[str] = []

    def bank_room(self) -> int:
        ref = self.engine.describe([self.cache["bank"]])[0]
        return int(ref.buffer_length) - int(ref.nbytes)

    def restore_exact(self) -> None:
        """What a restore by copy leaves: the bank in a buffer of its own size."""

        mx.clear_cache()
        exact = self.cache["bank"] + 0
        mx.eval(exact)
        self.cache["bank"] = exact
        assert self.bank_room() == 0, self.bank_room()

    def round(self, n: int, *, admit=None) -> None:
        rows = _rows(n)
        at = mx.array(self.offset, dtype=mx.int32)
        mx.eval(rows, at)
        expected = _step(self.reference, rows, at)
        mx.eval(*expected)
        self.reference = expected[0]
        inputs = [self.cache["bank"], rows, at]
        ticket = self.site.begin("bank", inputs, admit=admit, extra_refs=1)
        del inputs
        if ticket.native:
            outputs = ticket.outputs
            self.cache["bank"] = outputs[0]
        else:
            outputs = _step(self.cache["bank"], rows, at)
            self.cache["bank"] = outputs[0]
            mx.async_eval(*outputs)
        ticket.finish(outputs)
        mx.eval(*outputs)
        assert compare_outputs(list(outputs), list(expected)) is None, n
        self.kinds.append(ticket.kind)
        self.offset += STEP
        del outputs, expected


def _fallbacks(site) -> dict:
    return dict(site.counters["fallback"])


def test_a_bank_restored_into_a_buffer_of_its_own_size_stays_on_the_engine():
    engine = runtime.engine()
    site = ReplaySite("long.bank", engine=engine, log=lambda line: None)
    talk = _Conversation(site, engine, room=16384)
    assert talk.bank_room() == 16384
    for n in range(8):
        talk.round(n)
    assert site.counters["programs_live"] == 1, site.counters
    assert site.counters["inputs_relaxed"] == 1, site.counters
    native_before = site.counters["native"]
    talk.restore_exact()
    for n in range(8, 14):
        talk.round(n)
    assert site.counters["native"] == native_before + 6, _fallbacks(site)
    assert "input_buffer_small" not in _fallbacks(site)
    # In place: no copy of the bank was made to run it.
    assert int(site.counters["inputs_grown"]) == 0


def test_without_the_room_check_a_restored_bank_leaves_the_engine(monkeypatch):
    """The same conversation with the relaxation switched off: what the
    engine did before (every round after the restore on MLX's path)."""

    engine = runtime.engine()
    monkeypatch.setattr(type(engine), "relax_input", lambda self, program, index: False)
    site = ReplaySite("long.bank.strict", engine=engine, log=lambda line: None)
    talk = _Conversation(site, engine, room=16384)
    for n in range(8):
        talk.round(n)
    assert site.counters["programs_live"] == 1, site.counters
    talk.restore_exact()
    native_before = site.counters["native"]
    for n in range(8, 14):
        talk.round(n)
    assert site.counters["native"] == native_before
    assert _fallbacks(site).get("input_buffer_small") == 6, _fallbacks(site)
