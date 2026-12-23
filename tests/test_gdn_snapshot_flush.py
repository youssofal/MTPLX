"""A carried GDN commit reaches the round's snapshot without a wait in every round.

A compiled fixed-M4 round hands its GDN commit to the next verify. A
full-width verify takes it along. A short or eager one settles it inside its
own call, after the round took its pre-verify snapshot, and an eager commit
later repairs a rejection from that snapshot. The settled state must therefore
land in the snapshot too, and the loop must not settle early by itself: that
is a GPU wait on every round for the sake of the last one.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
from test_graphbank_compiled_verify import _tiny_mtpk_runtime

import mtplx.generation as generation
import mtplx.graphbank as graphbank
from mtplx.cache_state import snapshot_untrimmable_cache_lazy
from mtplx.kernels import gdn_deferred_verify


def _bank_with_carried_commit(monkeypatch):
    settled = SimpleNamespace(conv_state=mx.full((1, 3, 4), 7.0), delta_state=mx.full((1, 2, 4), 9.0))
    monkeypatch.setattr(gdn_deferred_verify, "flush_deferred_state", lambda *a, **k: settled)
    entry = SimpleNamespace(cache=[mx.zeros((1, 3, 4)), mx.zeros((1, 2, 4))], _mtplx_verify_rows=None)
    entry.state = entry.cache
    bank = object.__new__(graphbank.CompiledVerifyBank)
    bank._settling_snapshot = None
    bank._fixed_m4_dispatch = {
        "deferred_gdn": True,
        "deferred_pending_keep": 2,
        "deferred_gdn_specs": [(0, entry, SimpleNamespace(A_log=None, dt_bias=None))],
        "deferred_prev_captures": [None],
        "deferred_zero_captures": [None],
    }
    return bank, [entry], settled


def test_a_commit_settled_inside_the_verify_lands_in_the_round_snapshot(monkeypatch):
    bank, cache, settled = _bank_with_carried_commit(monkeypatch)
    snapshot = snapshot_untrimmable_cache_lazy(cache)
    with bank.settling_into(snapshot):
        assert bank.flush_deferred_gdn(cache) is True
    assert snapshot.states[0][0] is settled.conv_state
    assert snapshot.states[0][1] is settled.delta_state


def test_a_commit_settled_after_the_verify_leaves_the_snapshot_alone(monkeypatch):
    bank, cache, _settled = _bank_with_carried_commit(monkeypatch)
    snapshot = snapshot_untrimmable_cache_lazy(cache)
    with bank.settling_into(snapshot):
        pass
    assert bank.flush_deferred_gdn(cache) is True
    assert float(mx.abs(snapshot.states[0][0]).sum()) == 0.0


def test_the_serial_loop_never_settles_early_and_commits_from_the_tracked_snapshot(monkeypatch):
    from mtplx.sampling import SamplerConfig

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "1")
    monkeypatch.delenv("MTPLX_SKIP_VERIFY_SNAPSHOT", raising=False)
    calls: list[str] = []
    tracked: list[object] = []
    snapshots: list[object] = []
    real_forward = graphbank.CompiledVerifyBank.forward_ar_capture

    def forward(self, *args, **kwargs):
        calls.append("verify")
        tracked.append(self._settling_snapshot)
        return real_forward(self, *args, **kwargs)

    def flush(self, cache):
        calls.append("flush")
        return False

    def recording(real):
        def snapshot(cache, *args, **kwargs):
            taken = real(cache, *args, **kwargs)
            calls.append("snapshot")
            snapshots.append(taken)
            return taken

        return snapshot

    monkeypatch.setattr(graphbank.CompiledVerifyBank, "forward_ar_capture", forward)
    monkeypatch.setattr(graphbank.CompiledVerifyBank, "flush_deferred_gdn", flush)
    for name in ("snapshot_untrimmable_cache", "snapshot_untrimmable_cache_lazy"):
        monkeypatch.setattr(generation, name, recording(getattr(generation, name)))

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

    assert calls.count("verify") >= 2
    before_each_verify = [calls[i - 1] for i, name in enumerate(calls) if name == "verify"]
    assert before_each_verify == ["snapshot"] * len(before_each_verify), calls
    first, last = calls.index("verify"), len(calls) - calls[::-1].index("verify")
    assert "flush" not in calls[first:last], calls
    assert all(any(t is s for s in snapshots) for t in tracked)
