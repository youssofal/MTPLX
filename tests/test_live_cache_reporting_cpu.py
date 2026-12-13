"""CPU proofs for live cache reporting on boundary-quantized restores."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.generation import _restore_near_prefix_prompt_state
from mtplx.models.inkling.runtime import InklingRuntime
from mtplx.server import openai
from mtplx.server.dashboard_state import DashboardState, InFlightHandle, ProgressEventGate


@pytest.fixture(autouse=True)
def _pin_cpu_scoped():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


def _inkling_helpers():
    from tests.test_inkling_one_copy_store import RUNTIME, _bank, _conversation, _decode

    return RUNTIME, _bank, _conversation, _decode


def test_boundary_restore_updates_last_prefix_diagnostic_to_actual_restore_point():
    """When matched=375 lands on a 374-token recurrent boundary, the bank
    diagnostic read by /health and /v1/mtplx/snapshot must report 374 cached
    and 1 new token rather than leaving the pre-boundary match (375 / 0)."""
    runtime_base, make_bank, make_conv, decode_step = _inkling_helpers()
    prompt_len = 375
    boundary_pos = prompt_len - 1
    reply_len = 32
    prompt = [i % 97 for i in range(prompt_len)]
    reply = [100 + (i % 50) for i in range(reply_len)]

    cache = make_conv(boundary_pos, seed=7)
    boundary_snap = snapshot_untrimmable_cache(cache)
    decode_step(cache, 1 + reply_len, seed=19)

    bank = make_bank()
    bank.put(
        runtime=runtime_base,
        token_ids=prompt + reply,
        cache=cache,
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.ones((1, 1, 8), dtype=mx.float32),
        hidden_variant="post_norm",
        session_id="sess-short",
        mtp_history_policy="cycle",
        snapshot_epoch=prompt_len + reply_len,
        gdn_boundaries=[(boundary_pos, boundary_snap, None)],
    )

    forwarded: list[int] = []

    def forward_ar(ids, *, cache, **kwargs):
        for tok in ids.tolist()[0]:
            forwarded.append(int(tok))
            decode_step(cache, 1, seed=int(tok))
        return mx.zeros((1, 1, 16), dtype=mx.float32), mx.ones((1, 1, 8), dtype=mx.float32)

    rt = SimpleNamespace(**vars(runtime_base), forward_ar=forward_ar)
    rt.session_restore_uses_bank_boundary = InklingRuntime.session_restore_uses_bank_boundary
    rt.note_session_restore_decline = InklingRuntime.note_session_restore_decline

    events: list[dict] = []
    state = _restore_near_prefix_prompt_state(
        rt,
        prompt,
        base_hidden_variant="post_norm",
        mtp_hidden_variant="post_norm",
        mtp_history_policy="cycle",
        session_bank=bank,
        template_hash=None,
        draft_head_identity=None,
        policy_fingerprint=None,
        chunk_callback=events.append,
        session_id="sess-short",
    )

    assert state is not None
    assert state.cached_tokens == boundary_pos
    assert state.suffix_tokens == 1
    assert forwarded == [prompt[-1]]
    assert state.restore_served["requested_matched"] == prompt_len
    assert state.restore_served["actual_restore_point"] == boundary_pos

    diag = bank.last_prefix_diagnostic
    assert isinstance(diag, dict)
    assert diag["prompt_len"] == prompt_len
    assert diag["common_prefix_tokens"] == prompt_len
    assert diag["nearest_boundary_tokens"] == boundary_pos
    assert diag["new_prefill_tokens"] == 1
    assert diag["stored_prefix_len"] == prompt_len + reply_len
    assert diag["session_id"] == "sess-short"
    assert diag["miss_reason"] is None


def test_boundary_restore_rejected_for_missing_logits_does_not_overwrite_diagnostic_as_served():
    """A candidate rejected for missing boundary_logits must not stamp
    nearest_boundary_tokens or new_prefill_tokens as if it had been served."""
    runtime_base, make_bank, make_conv, decode_step = _inkling_helpers()
    prompt_len = 128
    prompt = [i % 89 for i in range(prompt_len)]
    reply = [200 + i for i in range(16)]

    cache = make_conv(prompt_len, seed=5)
    boundary_snap = snapshot_untrimmable_cache(cache)
    decode_step(cache, len(reply), seed=11)

    bank = make_bank()
    bank.put(
        runtime=runtime_base,
        token_ids=prompt + reply,
        cache=cache,
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.ones((1, 1, 8), dtype=mx.float32),
        hidden_variant="post_norm",
        session_id="sess-no-bl",
        mtp_history_policy="cycle",
        snapshot_epoch=prompt_len + len(reply),
        gdn_boundaries=[(prompt_len, boundary_snap, None)],
    )

    rt = SimpleNamespace(**vars(runtime_base))
    rt.session_restore_uses_bank_boundary = True
    rt.note_session_restore_decline = InklingRuntime.note_session_restore_decline

    state = _restore_near_prefix_prompt_state(
        rt,
        prompt,
        base_hidden_variant="post_norm",
        mtp_hidden_variant="post_norm",
        mtp_history_policy="cycle",
        session_bank=bank,
        template_hash=None,
        draft_head_identity=None,
        policy_fingerprint=None,
        session_id="sess-no-bl",
    )

    assert state is None
    diag = bank.last_prefix_diagnostic
    assert isinstance(diag, dict)
    assert diag.get("ram_miss_reason") == "missing_boundary_logits"
    assert diag.get("restore_kind") == "block_prefix"


def test_dashboard_publish_progress_carries_per_request_prefill_cache_outcome(monkeypatch):
    """Live decode progress frames must carry the request's actual prefill
    cache outcome so the Live CACHED tile shows 374 (or 0 on a miss) instead
    of falling back to a stale process-global SessionBank diagnostic."""
    monkeypatch.setattr(ProgressEventGate, "MIN_INTERVAL_S", 0.0)
    published: list[dict] = []
    dashboard = DashboardState()
    monkeypatch.setattr(dashboard.bus, "publish", published.append)
    state = SimpleNamespace(dashboard=dashboard, flight=None)

    rid_hit = "chatcmpl_solo_374"
    dashboard.in_flight.register(
        InFlightHandle(
            request_id=rid_hit,
            session_id="s1",
            cancel_event=Event(),
            started_s=0.0,
            prompt_tokens=375,
        )
    )
    openai._dashboard_publish_prefill(
        state,
        request_id=rid_hit,
        session_id="s1",
        payload={
            "phase": "completed",
            "tokens_total": 375,
            "cached_tokens": 374,
            "new_prefill_tokens": 1,
            "cache_hit": True,
            "cache_source": "ram",
            "ssd_cache_hit": False,
            "ssd_cached_tokens": 0,
        },
    )
    frame_hit = openai._dashboard_publish_progress(
        state,
        request_id=rid_hit,
        payload={
            "request_id": rid_hit,
            "session_id": "s1",
            "completion_tokens": 1,
            "decode_elapsed_s": 0.05,
            "decode_tok_s": 20.0,
        },
        completion_tokens=1,
    )

    assert frame_hit is not None
    assert frame_hit["session_cache_hit"] is True
    assert frame_hit["cached_tokens"] == 374
    assert frame_hit["new_prefill_tokens"] == 1
    assert frame_hit["cache_source"] == "ram"
    assert frame_hit["ssd_cache_hit"] is False
    assert frame_hit["ssd_cached_tokens"] == 0
    progress_events = [e for e in published if e.get("kind") == "progress"]
    assert progress_events[-1]["progress"]["cached_tokens"] == 374
    assert progress_events[-1]["progress"]["new_prefill_tokens"] == 1
    assert dashboard.in_flight.get(rid_hit).last_progress["cached_tokens"] == 374

    # A cold miss on a concurrent/later request must explicitly report 0 / miss.
    rid_miss = "chatcmpl_cold_miss"
    dashboard.in_flight.register(
        InFlightHandle(
            request_id=rid_miss,
            session_id="s2",
            cancel_event=Event(),
            started_s=0.0,
            prompt_tokens=375,
        )
    )
    openai._dashboard_publish_prefill(
        state,
        request_id=rid_miss,
        session_id="s2",
        payload={
            "phase": "completed",
            "tokens_total": 375,
            "cached_tokens": 0,
            "new_prefill_tokens": 375,
            "cache_hit": False,
            "cache_source": "none",
            "cache_miss_reason": "new_session",
        },
    )
    frame_miss = openai._dashboard_publish_progress(
        state,
        request_id=rid_miss,
        payload={
            "request_id": rid_miss,
            "session_id": "s2",
            "completion_tokens": 1,
            "decode_elapsed_s": 0.05,
            "decode_tok_s": 20.0,
        },
        completion_tokens=1,
    )

    assert frame_miss is not None
    assert frame_miss["session_cache_hit"] is False
    assert frame_miss["cached_tokens"] == 0
    assert frame_miss["new_prefill_tokens"] == 375
    assert frame_miss["cache_source"] == "none"
    assert frame_miss["cache_miss_reason"] == "new_session"
