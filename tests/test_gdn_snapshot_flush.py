"""The serial MTP round flushes a pending deferred GDN commit before its snapshot.

A compiled fixed-M4 round can defer its GDN commit. The next round's
pre-verify snapshot must hold the true committed GDN state, because an eager
short-window commit replays GDN from that snapshot. The block round and the
lookup-copy path already flush before their snapshots. This test runs the
serial ``generate_mtpk`` loop on the tiny stub runtime with the compiled
verify bank on, marks a deferred commit as pending after each verify call,
and records the order of ``flush_deferred_gdn`` and the snapshot calls.
"""

from __future__ import annotations

import mlx.core as mx
from test_graphbank_compiled_verify import _tiny_mtpk_runtime

import mtplx.generation as generation
import mtplx.graphbank as graphbank


def test_serial_round_flushes_deferred_gdn_before_pre_verify_snapshot(monkeypatch):
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    monkeypatch.delenv("MTPLX_SKIP_VERIFY_SNAPSHOT", raising=False)

    state = {"pending": False}
    calls: list[tuple[str, bool]] = []

    real_forward = graphbank.CompiledVerifyBank.forward_ar_capture

    def forward_then_defer(self, *args, **kwargs):
        out = real_forward(self, *args, **kwargs)
        # Model a compiled round that left its GDN commit deferred.
        state["pending"] = True
        return out

    def flush_deferred_gdn(self, cache):
        calls.append(("flush", state["pending"]))
        had = state["pending"]
        state["pending"] = False
        return had

    def recording_snapshot(name, real):
        def snapshot(cache, *args, **kwargs):
            calls.append((name, state["pending"]))
            return real(cache, *args, **kwargs)

        return snapshot

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "forward_ar_capture", forward_then_defer)
    monkeypatch.setattr(graphbank.CompiledVerifyBank, "flush_deferred_gdn", flush_deferred_gdn)
    monkeypatch.setattr(
        generation,
        "snapshot_untrimmable_cache",
        recording_snapshot("snapshot", generation.snapshot_untrimmable_cache),
    )
    monkeypatch.setattr(
        generation,
        "snapshot_untrimmable_cache_lazy",
        recording_snapshot("snapshot_lazy", generation.snapshot_untrimmable_cache_lazy),
    )

    rt, _model = _tiny_mtpk_runtime()
    out = generation.generate_mtpk(
        rt,
        [0],
        max_tokens=9,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=20),
        speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
    )
    mx.eval(mx.array(out.tokens))

    assert out.stats.graphbank["compiled_verify"]["compiled_calls"] >= 2
    snapshots = [(name, pending) for name, pending in calls if name.startswith("snapshot")]
    # The first round has no earlier verify, later rounds follow one.
    assert len(snapshots) >= 2, calls
    # A deferred commit was pending when the loop came back to a snapshot.
    assert any(name == "flush" and pending for name, pending in calls), calls
    # No serial pre-verify snapshot may see a pending deferred GDN commit.
    assert [pending for _name, pending in snapshots] == [False] * len(snapshots), calls
    # And the flush that cleared it ran right before that snapshot.
    for i, (name, _pending) in enumerate(calls):
        if name.startswith("snapshot") and i > 0 and any(c[1] for c in calls[:i]):
            assert calls[i - 1][0] == "flush", calls
