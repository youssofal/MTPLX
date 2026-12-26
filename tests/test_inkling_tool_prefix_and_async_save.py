"""Inkling committed-turn tool-call prefix reuse & async canonical SSD save safety.

Covers:
1. Inkling assistant tool-call turns ending cleanly in ``<|end_message|>``
   immediately followed by ``<|message_tool|>`` (without
   ``<|content_model_end_sampling|>``) — across all combinations of
   banked/sent closing markers, open-tail truncation, ``answer_floor()``,
   multi-turn tool continuations, and rejection of unclosed segments.
2. Non-blocking canonical SSD saves on the decode hot path (both standard
   snapshots and Inkling ``one_copy_store`` ``live_ref_only`` leases) via
   ``cold_enqueue_dispatch`` + ``ModelWorkScheduler``.
3. Monotonic per-key persistence generation safety: delayed or interrupted
   (``ColdEncodeInterrupted``) async saves from an older turn can never
   overwrite or re-dispatch over a newer turn's canonical save, and
   ``SessionBank.flush_persistence()`` drains cleanly without deadlocking.
4. ``SessionBankColdTier.cancel_pending()`` releases ``_pending_bytes``.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache
from test_inkling_committed_turns import (
    BANNER,
    C,
    FILE,
    PREFIX,
    RESULT,
    InklingTokenizer,
    enc,
    message,
    model_enc,
    segment,
    splice,
    tool_json,
)

from mtplx.cache_bank.cold_tier import ColdEncodeInterrupted, SessionBankColdTier
from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.models.inkling import protocol
from mtplx.models.inkling.cache import WindowCache
from mtplx.session_bank import SessionBank, cold_persistence_key


def _tool_answer(*, model: bool, with_end_sampling: bool, reasoning: str = "Write file.\n", args=FILE):
    split = model_enc if model else enc
    parts = segment("content_thinking", split(reasoning)) + tool_json("write", args, model=model)
    if with_end_sampling:
        parts = parts + [C["content_model_end_sampling"]]
    return parts


def test_inkling_tool_call_ending_at_end_message_reuses_prefix():
    """Tool-call turns ending cleanly at <|end_message|> directly before
    <|message_tool|> (no <|content_model_end_sampling|>) reuse the full
    committed prefix across all banked/sent closing combinations."""
    tok = InklingTokenizer()

    # 1) Neither banked nor sent has <|content_model_end_sampling|>.
    committed = PREFIX + _tool_answer(model=True, with_end_sampling=False)
    prompt = PREFIX + _tool_answer(model=False, with_end_sampling=False) + RESULT
    assert protocol.answer_floor(prompt, tok) is not None
    out, receipt = splice(prompt, committed)
    assert out == committed + RESULT
    assert receipt["spans"] == 1
    assert receipt["cp_after"] == len(committed)
    assert "stopped" not in receipt

    # 2) Banked ended with <|content_model_end_sampling|>, sent transitions directly
    # from <|end_message|> to <|message_tool|>: must NOT inject phantom end_sampling.
    committed_closed = PREFIX + _tool_answer(model=True, with_end_sampling=True)
    out2, receipt2 = splice(prompt, committed_closed)
    expected_no_end_sampling = committed_closed[:-1] + RESULT
    assert out2 == expected_no_end_sampling
    assert C["content_model_end_sampling"] not in out2
    assert receipt2["spans"] == 1
    assert receipt2["cp_after"] == len(committed_closed) - 1
    assert "stopped" not in receipt2

    # 3) Banked ended at <|end_message|> (no end_sampling), sent has end_sampling:
    # reuses banked ids and resumes from sent's <|content_model_end_sampling|>.
    prompt_closed = PREFIX + _tool_answer(model=False, with_end_sampling=True) + RESULT
    out3, receipt3 = splice(prompt_closed, committed)
    assert out3 == committed + [C["content_model_end_sampling"]] + RESULT
    assert receipt3["spans"] == 1
    assert receipt3["cp_after"] == len(committed)
    assert "stopped" not in receipt3

    # 4) Banked cut right before <|end_message|> on a text segment (open_tail=True)
    # when sent has no <|content_model_end_sampling|>: resumes cleanly at sent's <|end_message|>.
    text_turn_model = segment("content_thinking", model_enc("Plan.\n")) + segment(
        "content_text", model_enc("Hello " + BANNER)
    )
    text_turn_sent = segment("content_thinking", enc("Plan.\n")) + segment(
        "content_text", enc("Hello " + BANNER)
    )
    committed_open = PREFIX + text_turn_model[:-1]
    prompt_open = PREFIX + text_turn_sent + message("user", "Next?")
    assert committed_open[-1] != C["end_message"]
    out4, receipt4 = splice(prompt_open, committed_open)
    assert out4 == committed_open + [C["end_message"]] + message("user", "Next?")
    assert receipt4["spans"] == 1
    assert receipt4["cp_after"] == len(committed_open)
    assert "stopped" not in receipt4

    # 5) An unclosed tool_json segment (cut before <|end_message|>) is refused by design.
    committed_open_tool = committed[:-1]
    out5, receipt5 = splice(prompt, committed_open_tool)
    assert out5 == prompt
    assert receipt5["spans"] == 0
    assert receipt5.get("stopped") == "turn_unreadable"


def test_inkling_multi_turn_tool_calls_without_end_sampling_reuse_both_turns():
    """Two consecutive tool-call turns ending at <|end_message|><|message_tool|>
    with banner BPE drift and reordered JSON keys both splice cleanly."""
    args2 = {
        "path": "notes.md",
        "content": "# Header\n" + BANNER + "\nDone.\n",
    }
    res2 = message("tool", "Saved notes.md.", name="write")
    committed = (
        PREFIX
        + _tool_answer(model=True, with_end_sampling=False, reasoning="Step 1.\n", args=FILE)
        + RESULT
        + _tool_answer(model=True, with_end_sampling=False, reasoning="Step 2.\n", args=args2)
    )
    prompt = (
        PREFIX
        + _tool_answer(model=False, with_end_sampling=False, reasoning="Step 1.\n", args=FILE)
        + RESULT
        + _tool_answer(model=False, with_end_sampling=False, reasoning="Step 2.\n", args=args2)
        + res2
    )
    out, receipt = splice(prompt, committed)
    assert out == committed + res2
    assert receipt["spans"] == 2
    assert receipt["cp_after"] == len(committed)
    assert "stopped" not in receipt


def test_inkling_unclosed_tool_segment_before_next_header_is_rejected():
    """An assistant segment missing <|end_message|> before <|message_tool|>
    must NOT be treated as a cleanly closed turn."""
    tok = InklingTokenizer()
    broken_model = _tool_answer(model=True, with_end_sampling=False)[:-1]  # strip <|end_message|>
    broken_sent = _tool_answer(model=False, with_end_sampling=False)[:-1]
    prompt = PREFIX + broken_sent + RESULT
    assert protocol.answer_floor(prompt, tok) is None
    committed = PREFIX + broken_model
    out, receipt = splice(prompt, committed)
    assert out == prompt
    assert receipt["spans"] == 0
    assert receipt.get("stopped") == "turn_shape"


def _inkling_runtime():
    return SimpleNamespace(
        model_path="tiny-inkling-async",
        mtp_enabled=True,
        make_cache=lambda: [WindowCache(max_size=8), ArraysCache(2), KVCache()],
        make_mtp_cache=lambda: [],
    )


def _inkling_cache(tokens: int, *, seed: int = 1) -> list:
    window = WindowCache(max_size=8)
    kv = KVCache()
    k = mx.full((1, 1, tokens, 4), float(seed), dtype=mx.bfloat16)
    v = mx.full((1, 1, tokens, 4), float(seed + 1), dtype=mx.bfloat16)
    window.update_and_fetch(k, v)
    kv.update_and_fetch(k, v)
    tails = ArraysCache(2)
    tails[0] = mx.full((1, 2, 4), float(seed), dtype=mx.float16)
    tails[1] = mx.full((1, 2, 4), float(seed + 1), dtype=mx.float16)
    mx.eval(window.keys, window.values, kv.keys, kv.values, tails[0], tails[1])
    return [window, tails, kv]


@pytest.mark.parametrize("live_ref_only", [False, True], ids=["snapshot", "inkling_live_ref"])
def test_canonical_ssd_save_is_non_blocking_on_decode_hot_path(
    tmp_path, monkeypatch, live_ref_only: bool
):
    """Canonical SessionBank.put() returns immediately without blocking on
    slow SSD encoding/IO, and flush_persistence() drains cleanly with no deadlock."""
    if live_ref_only:
        monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)
    else:
        monkeypatch.setenv("MTPLX_ONE_COPY", "0")

    tier = SessionBankColdTier(
        base_dir=tmp_path / f"cold_{live_ref_only}",
        mode="on",
        min_prefix_tokens=1,
    )
    scheduler = ModelWorkScheduler(
        name=f"test-async-save-{live_ref_only}",
        idle_grace_s=0.0,
        persistence_quiet_grace_s=0.0,
    )

    entered = threading.Event()
    release = threading.Event()
    hook_name = "spill_entry" if live_ref_only else "put_entry"
    orig_hook = getattr(tier, hook_name)

    def slow_save(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_hook(*args, **kwargs)

    monkeypatch.setattr(tier, hook_name, slow_save)

    def dispatch(job):
        return scheduler.submit_idle_persistence(
            job,
            coalesce_key=getattr(job, "coalesce_key", None),
            pinned_bytes=getattr(job, "pinned_bytes", 0),
        )

    bank = SessionBank(
        max_bytes=1 << 30,
        per_session_max_bytes=1 << 30,
        cold_tier=tier,
    )
    bank.cold_enqueue_dispatch = dispatch
    try:
        rt = _inkling_runtime()
        tokens = list(range(1, 33))

        def do_put():
            cache = _inkling_cache(len(tokens), seed=7)
            logits = mx.zeros((1, 8))
            hidden = mx.zeros((1, 1, 4))
            mx.eval(logits, hidden)
            t0 = time.monotonic()
            entry = bank.put(
                runtime=rt,
                token_ids=tokens,
                cache=cache,
                logits=logits,
                hidden=hidden,
                keep_live_ref=live_ref_only,
                session_id="s-async",
                snapshot_epoch=len(tokens),
                gdn_boundaries=[(len(tokens), snapshot_untrimmable_cache(cache), None)],
            )
            return entry, time.monotonic() - t0

        # The first put() of a process loads these, 0.2 s on a busy Mac. The limit below is about put() itself.
        import mtplx.models.qwen4_exp  # noqa: F401
        import mtplx.vision  # noqa: F401

        # Run put() on the model owner thread, matching serving thread affinity.
        entry, put_elapsed = scheduler.submit_foreground(do_put).result(timeout=5.0)
        assert put_elapsed < 0.2, f"put() blocked hot path for {put_elapsed:.3f}s"
        assert bool(entry.live_ref_only) is live_ref_only

        # Background persistence job reaches slow_save after foreground already returned.
        assert entered.wait(timeout=3.0), "async canonical save did not start"
        release.set()

        assert bank.flush_persistence(timeout_s=5.0) is True
        assert tier.stats()["writes_completed"] >= 1
        assert bank.entry_is_durable(entry)
    finally:
        release.set()
        scheduler.shutdown(wait=True, cancel_futures=True)
        tier.close()


def test_stale_async_save_generation_cannot_overwrite_newer_turn(tmp_path, monkeypatch):
    """When Turn 1's async SSD save is interrupted (ColdEncodeInterrupted) while
    Turn 2 commits a newer entry for the same session, Turn 1's stale job must
    neither re-dispatch over Turn 2 nor overwrite Turn 2's canonical SSD entry."""
    monkeypatch.setenv("MTPLX_ONE_COPY", "0")
    tier = SessionBankColdTier(
        base_dir=tmp_path / "cold_gen",
        mode="on",
        min_prefix_tokens=1,
    )
    scheduler = ModelWorkScheduler(
        name="test-gen-safety",
        idle_grace_s=0.0,
        persistence_quiet_grace_s=0.0,
    )

    turn1_started = threading.Event()
    turn1_may_interrupt = threading.Event()
    recorded_lengths: list[int] = []
    orig_put_entry = tier.put_entry

    def controlled_put_entry(entry, *args, **kwargs):
        length = len(entry.token_ids)
        recorded_lengths.append(length)
        if length == 20:
            turn1_started.set()
            assert turn1_may_interrupt.wait(timeout=5.0)
            raise ColdEncodeInterrupted("preempted by foreground")
        return orig_put_entry(entry, *args, **kwargs)

    monkeypatch.setattr(tier, "put_entry", controlled_put_entry)

    def dispatch(job):
        return scheduler.submit_idle_persistence(
            job,
            coalesce_key=getattr(job, "coalesce_key", None),
            pinned_bytes=getattr(job, "pinned_bytes", 0),
        )

    bank = SessionBank(
        max_bytes=1 << 30,
        per_session_max_bytes=1 << 30,
        cold_tier=tier,
    )
    bank.cold_enqueue_dispatch = dispatch
    try:
        rt = _inkling_runtime()
        t1_tokens = list(range(1, 21))
        t2_tokens = list(range(1, 41))

        def do_put(tokens: list[int], seed: int):
            with mx.stream(mx.cpu):
                cache = _inkling_cache(len(tokens), seed=seed)
                logits = mx.zeros((1, 8))
                hidden = mx.zeros((1, 1, 4))
                mx.eval(logits, hidden)
                return bank.put(
                    runtime=rt,
                    token_ids=tokens,
                    cache=cache,
                    logits=logits,
                    hidden=hidden,
                    session_id="s-gen",
                    snapshot_epoch=len(tokens),
                )

        # Turn 1 commits on the owner thread and enters controlled_put_entry asynchronously.
        e1 = scheduler.submit_foreground(do_put, t1_tokens, 1).result(timeout=5.0)
        key = cold_persistence_key(e1)
        gen1 = bank.persistence_generation(key)
        assert gen1 >= 1

        assert turn1_started.wait(timeout=3.0)

        # Turn 2 arrives in foreground while Turn 1's encode is running on the owner
        # thread; Turn 1 yields via ColdEncodeInterrupted, Turn 2 runs on the owner
        # thread (bumping gen2 and superseding Turn 1's gen1 retry), and Turn 2 wins.
        t2_future = scheduler.submit_foreground(do_put, t2_tokens, 2)
        turn1_may_interrupt.set()
        e2 = t2_future.result(timeout=5.0)
        gen2 = bank.persistence_generation(key)
        assert gen2 > gen1

        assert bank.flush_persistence(timeout_s=5.0) is True

        # Turn 1 was attempted only once (never retried over gen2), and Turn 2 won.
        assert recorded_lengths == [20, 40]
        assert bank.entry_is_durable(e2)
        assert not bank.entry_is_durable(e1)

        # Also prove the direct generation guard: if a stale job with gen1 runs or
        # tries to re-dispatch after gen2, both _dispatch_persistence and
        # _cold_enqueue_job refuse it without touching the scheduler or SSD.
        dispatched = bank._dispatch_persistence(
            e1, lambda: True, key=key, generation=gen1
        )
        assert dispatched is False
        bank._cold_enqueue_job(e1, controlled_put_entry, generation=gen1)
        assert recorded_lengths == [20, 40]

        # And if a newer turn bumps generation WHILE an encode is running and
        # then raises ColdEncodeInterrupted, the stale retry is suppressed.
        dispatches_before = scheduler.stats()["started"]
        cur_gen = bank.persistence_generation(key)

        def bump_then_interrupt(entry, *args, **kwargs):
            bank._bump_persistence_generation(key)
            raise ColdEncodeInterrupted("superseded mid-encode")

        bank._cold_enqueue_job(e1, bump_then_interrupt, generation=cur_gen)
        assert bank.flush_persistence(timeout_s=5.0) is True
        assert scheduler.stats()["started"] == dispatches_before
    finally:
        turn1_may_interrupt.set()
        scheduler.shutdown(wait=True, cancel_futures=True)
        tier.close()


def test_stale_live_ref_spill_skips_superseded_generation(tmp_path, monkeypatch):
    """A delayed run_live_ref_spill carrying an outdated generation refuses to
    spill stale state once a newer turn bumped the session's generation."""
    monkeypatch.delenv("MTPLX_ONE_COPY", raising=False)
    tier = SessionBankColdTier(
        base_dir=tmp_path / "cold_live_gen",
        mode="on",
        min_prefix_tokens=1,
    )
    bank = SessionBank(
        max_bytes=1 << 30,
        per_session_max_bytes=1 << 30,
        cold_tier=tier,
    )
    try:
        rt = _inkling_runtime()
        tokens = list(range(1, 25))
        cache = _inkling_cache(len(tokens), seed=3)
        entry = bank.put(
            runtime=rt,
            token_ids=tokens,
            cache=cache,
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            keep_live_ref=True,
            session_id="s-live-gen",
            snapshot_epoch=len(tokens),
        )
        assert entry.live_ref_only
        key = cold_persistence_key(entry)
        old_gen = bank.persistence_generation(key)
        # Simulate a newer turn advancing the generation for the same key.
        new_gen = bank._bump_persistence_generation(key)
        assert new_gen > old_gen

        assert (
            bank.run_live_ref_spill(
                tuple(tokens),
                entry.snapshot_epoch,
                generation=old_gen,
            )
            is False
        )
        assert tier.stats().get("spill_writes_completed", 0) == 0
    finally:
        tier.close()


def test_cold_tier_cancel_pending_releases_pending_bytes(tmp_path):
    """cancel_pending() frees _pending_bytes so cancelled entries never leak quota."""
    tier = SessionBankColdTier(
        base_dir=tmp_path / "cold_cancel",
        mode="on",
        min_prefix_tokens=1,
    )
    try:
        # Park the writer thread on an event so queued items stay pending until cancelled.
        writer_entered = threading.Event()
        writer_release = threading.Event()
        orig_write = tier._write_pending

        def blocking_write(pending):
            if getattr(pending, "_gate", False):
                writer_entered.set()
                writer_release.wait(timeout=5.0)
                return
            orig_write(pending)

        tier._write_pending = blocking_write
        tier._queue.put(SimpleNamespace(_gate=True, pinned_nbytes=0))
        assert writer_entered.wait(timeout=3.0)

        with tier._stats_lock:
            tier._pending_bytes += 4096
        tier._queue.put(SimpleNamespace(pinned_nbytes=4096))
        assert tier._pending_bytes == 4096

        dropped = tier.cancel_pending()
        assert dropped == 1
        assert tier._pending_bytes == 0
        assert tier.cancel_pending() == 0
    finally:
        writer_release.set()
        tier.close()
