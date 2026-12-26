"""The SSD writer keeps nothing of a write once it has written it.

``put_entry`` encodes a whole entry into host bytes and queues it; the writer
thread writes the files and moves on. Its loop variable used to hold the last
write, every encoded tensor's bytes with it, while it waited for the next one:
host memory as large as the entry, for as long as the server was idle (1.7 GB
after an Inkling 2 Mini 4K turn through ``mtplx serve``, 21 November 2026).
"""

from __future__ import annotations

import gc
import weakref

import mlx.core as mx

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_bank.codec import encode_staged_payload, stage_payload
from mtplx.cache_bank.cold_tier import PendingWrite
from mtplx.cache_state import CacheSnapshot


def _tier(tmp_path) -> SessionBankColdTier:
    return SessionBankColdTier(
        base_dir=tmp_path / "session-bank",
        mode="on",
        max_bytes=64 * 1024**3,
        min_prefix_tokens=2,
    )


def _pending(payload: bytes) -> PendingWrite:
    return PendingWrite(
        entry_id="entry-one",
        token_ids=(1, 2, 3),
        metadata={"prefix_len": 3, "nbytes": len(payload)},
        payload_spec=None,
        tensors={"cache/0": payload},
        pinned_nbytes=len(payload),
    )


def test_a_written_entry_is_released_once_the_write_is_done(tmp_path, monkeypatch):
    cold = _tier(tmp_path)
    try:
        written = []
        monkeypatch.setattr(cold, "_write_pending", lambda pending: written.append(pending.entry_id) or True)
        pending = _pending(b"\x01" * (1 << 20))
        alive = weakref.ref(pending)
        cold._pending_bytes += pending.pinned_nbytes
        cold._queue.put_nowait(pending)
        del pending
        assert cold.flush(timeout_s=10.0)
        gc.collect()
        assert written == ["entry-one"]
        assert alive() is None, "the writer still holds the written entry's encoded bytes"
        assert cold._pending_bytes == 0
    finally:
        cold.close()


def test_a_failed_write_is_released_too(tmp_path, monkeypatch):
    cold = _tier(tmp_path)
    try:
        def fail(pending):
            raise OSError("disk went away")

        monkeypatch.setattr(cold, "_write_pending", fail)
        pending = _pending(b"\x02" * (1 << 20))
        alive = weakref.ref(pending)
        cold._queue.put_nowait(pending)
        del pending
        assert cold.flush(timeout_s=10.0)
        gc.collect()
        assert alive() is None, "a failed write's encoded bytes stayed alive in the writer"
        assert int(cold._stats.get("write_failures", 0)) == 1
    finally:
        cold.close()


def test_the_bytes_of_a_chat_go_with_their_last_reader_and_do_not_wait_for_the_collector() -> None:
    """A function in the encoder called itself through its own closure and so kept every tensor it had cut. Python's
    collector makes a full pass only now and then: until it did, each turn of a chat left its whole state in memory,
    512 MB after eight turns of a 64 MB chat (26 December 2026). The two tests above collect first and cannot see it."""

    class Pause:
        """Captured with the bytes, so it lives as long as they do."""

        def __call__(self) -> None:
            pass

    with mx.stream(mx.cpu):
        rows = (mx.ones((1, 2, 600, 8)), mx.ones((1, 2, 600, 8)))
        staged = stage_payload(
            cache_snapshot=CacheSnapshot(states=[rows], meta_states=[("600",)]),
            logits=mx.zeros((1, 1, 4)), hidden=None, mtp_history_snapshot=None,
        )
    pause = Pause()
    alive = weakref.ref(pause)
    gc.collect()
    gc.disable()
    try:
        encoded = encode_staged_payload(staged, on_yield=pause, consume=True)
        assert sum(map(len, encoded.tensors.values())) == encoded.nbytes > 2 * 600 * 8
        del encoded, pause
        assert alive() is None, "the encoder still holds the bytes it has handed out"
    finally:
        gc.enable()
