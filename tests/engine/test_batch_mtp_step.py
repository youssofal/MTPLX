"""Host-side checks of the Qwen4 shared round at its scheduler boundary."""

from collections import OrderedDict
from io import StringIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching.qwen4_mtp import _STOP, request_stats
from mtplx.batching.v3_scheduler import V3DecodeStepResult


def test_shared_index_ranges_keep_independent_live_cache_positions():
    from mtplx.batching.qwen4_mtp_graph import _GraphCache

    @mx.compile
    def write(cursor, raw, a, b):
        draft = _GraphCache((None, None, a, None), cursor[:, 0], None, 0, 4)
        target = _GraphCache((None, None, b, None), cursor[:, 1], None, 0, 4, arange=draft.arange)
        draft.write_raw_batched(raw)
        target.write_raw_batched(-raw)
        return draft.raw_keys, target.raw_keys

    with mx.stream(mx.cpu):
        raw = mx.array([[[1], [2], [3]], [[4], [5], [6]]])
        for offsets in ([[1, 3], [2, 1]], [[3, 0], [0, 2]]):
            banks = write(mx.array(offsets), raw, mx.zeros((2, 6, 1)), mx.zeros((2, 6, 1)))
            dot = StringIO()
            mx.export_to_dot(dot, *banks)
            # One row range and one width range shared by both writes.
            assert dot.getvalue().count('label ="Arange"') <= 2
            for col, bank in enumerate(banks):
                expected = np.zeros(bank.shape)
                for row, pos in enumerate(offsets):
                    expected[row, pos[col]:pos[col] + 3] = (1 - 2 * col) * np.asarray(raw[row])
                np.testing.assert_array_equal(np.asarray(bank), expected)


@pytest.mark.parametrize("all_copy", [False, True])
def test_cancelled_publication_and_private_terminal_logits(all_copy):
    from mtplx import _engine

    slots = tuple(
        SimpleNamespace(slot_id=i, metadata={}, decode_rounds_run=1, cancel_event=Event())
        for i in range(2)
    )
    slots[0].cancel_event.set()
    states = tuple(
        SimpleNamespace(extra=dict(pending_token=2, committed_tokens=[], capture_final_state=True))
        for _ in slots
    )
    # The second stream hit its budget after accepting one proposal.
    packet = mx.array([[1, 2, 2, 0, 5, 3, 5], [1, 2, 1, 2, 6, 4, -1]])
    logits = mx.arange(2 * 2 * 64).reshape(2, 2, 64)
    if all_copy:
        logits = logits[..., ::2]
    mx.eval(packet, logits)
    available = _engine.is_donatable(logits)
    stages = {"verify_replay": 1, "copy_rounds" if all_copy else "draft_replay": 1}
    results, _ = _engine.batch_mtp_publish(
        states, slots, [], [], packet, mx.zeros((2, 1, 4)), logits, V3DecodeStepResult,
        _STOP, stages, 0 if all_copy else 1,
    )
    assert results[0].stop_reason == _STOP[3] and not results[0].emitted_token_ids
    assert not states[0].extra["committed_tokens"] and "last_logits" not in states[0].extra
    stats = request_stats(slots[0])
    assert not stats["context_copy_active"] and not stats["context_copy_drafted_tokens"]
    assert stats["draft_total_rounds"] == stats["draft_native_rounds"] == int(not all_copy)
    row = states[1].extra["last_logits"]
    # Check before any read forces evaluation of a lazy slice.
    assert not available or _engine.is_donatable(logits)
    np.testing.assert_array_equal(np.asarray(row), np.asarray(logits)[1:2, 1:2, :])
    assert not np.shares_memory(np.asarray(row), np.asarray(logits))


def test_step_requires_a_live_program_and_never_retries_lost_replay(monkeypatch):
    from site_fakes import FakeEngine
    from mtplx.engine.runtime import ReplayLost
    from mtplx.engine.site import ReplaySite

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "auto")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_MIXED", raising=False)
    engine = FakeEngine(lambda xs: [xs[0] * 2.0])
    site = ReplaySite("test.pair", engine=engine)
    key = (2, 2048)
    assert not site.plan(key)
    for kind in ("record", "record", "verify"):
        assert site.live_step(key) is None
        assert site.plan(key)
        x = [mx.array([1.0, 2.0])]
        ticket = site.begin(key, x, planned=True)
        assert ticket.kind == kind
        ticket.finish(engine.fn(x))
    assert site.live_step((2, 4096)) is None
    with monkeypatch.context() as diagnostic:
        diagnostic.setenv("MTPLX_NATIVE_ENGINE", "shadow")
        assert site.live_step(key) is None
    before = site.snapshot()
    assert not site.live_step(key).finish({}, "input_shape")
    assert site.live_step(key).finish(engine.last_run())
    report = site.report(before)
    assert report["calls"] == report["native"] == 1
    assert report["launches_per_run"] == 3
    with pytest.raises(ReplayLost, match="timeout"):
        site.live_step(key).finish({}, "failed:timeout: test")
    assert site.live_step(key) is None


def test_copy_replay_decline_reuses_the_original_panel_and_proposals():
    from mtplx.batching.qwen4_mtp import _Runner
    from mtplx.engine.site import LiveStep

    # A layout change can decline a live verifier after the SSD read. Only
    # verification remains, with no draft, second lookup or second read.
    ids, panel, verifier = object(), object(), object()
    context = ("cursor", "hidden", "meta", "draws")
    geometry = ((), 2, 0, 0, 2048, 2048, True, (3, 3, False), False)
    stages = {"ssd_gathers": 1}
    publish = ((), (), None, (), stages)

    def decline(first, last, *args):
        assert first is None and last is verifier and args[-2] == (ids,)
        return "input_shape", {}, {}, 1, [panel]

    runner = _Runner.__new__(_Runner)
    runner.aux = (0, SimpleNamespace(_verify_revision_on_gather=False), None, ())
    engine = SimpleNamespace(batch_mtp_step=decline)
    ticket = LiveStep(None, geometry[:-1], SimpleNamespace(program=verifier), engine)
    runner.sites = {"copy_verify": SimpleNamespace(live_step=lambda key: ticket)}
    done, resume = runner._ssd_step(geometry, context, [], [], (), publish, ids)
    assert done is None and resume == [panel]
    assert stages == {"ssd_gathers": 1, "ssd_copy_verify.input_shape": 1}

    runner.programs = OrderedDict({((), 2, 0, 0, True, False, None, False): (None, verifier)})
    runner.native = SimpleNamespace(batch_mtp_publish=Mock())
    runner._execute = Mock(return_value=(None,) * 4)
    runner._separate(None, geometry, context, [], [], (), ids, (), publish, resume)
    runner._execute.assert_called_once_with(
        "copy_verify", geometry, verifier, ["cursor", "meta", "draws", ids, "hidden", panel], [], [], stages,
    )
    assert not resume
    assert stages["copy_rounds"] == 1 and "draft_replay" not in stages


def test_dense_copy_matches_explicit_point_mass_at_every_rejection_position():
    from mtplx.batching.qwen4_mtp_graph import RoundGraph
    from mtplx.sampling import SamplerConfig
    from mtplx.server.openai import _gpu_batched_speculative_verify

    samplers = (SamplerConfig(temperature=1.0, top_k=0, top_p=1.0),) * 4
    lm = SimpleNamespace(model=SimpleNamespace(args=SimpleNamespace(indexer_compress_ratio=4)),
                         args=SimpleNamespace(vocab_size=5))
    graph = RoundGraph(lm, 3, samplers, 0, 0)
    ids = mx.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [4, 3, 2]])
    logits = mx.zeros((4, 4, 5))
    accept = mx.array([[0.5 if j == i else 0.0 for j in range(3)] for i in range(4)])
    final = mx.array([[0.0, 0.25, 0.5, 0.75]] * 4)
    point = [dict(graph._copy_supports(ids[:, j:j + 1])) for j in range(3)]
    assert all(step[graph.keys[0]] == ("point",) for step in point)
    dense = [{graph.keys[0]: ("dense", None, (ids[:, j:j + 1] == mx.arange(5)).astype(mx.float32))}
             for j in range(3)]
    got = _gpu_batched_speculative_verify(logits, ids, point, samplers, accept, final)
    expected = _gpu_batched_speculative_verify(logits, ids, dense, samplers, accept, final)
    assert got[0].tolist() == [0, 1, 2, 3]
    assert got[1].tolist() == expected[1].tolist()


@pytest.mark.parametrize("width", [2, 3, 4])
def test_compiled_packet_matches_reference_for_mixed_stop_budget_and_image_rows(width):
    from mtplx.batching.qwen4_mtp_graph import _commit_packet, _decide

    rows = [(accepted, prior, remaining, stop) for accepted in range(width)
            for prior in (0, 1) for remaining in range(1, width + 2)
            for stop in range(-1, width + 1)]
    ids = mx.array([list(range(width))] * len(rows))
    raw = mx.array([a for a, _, _, _ in rows])
    final = mx.full((len(rows),), width, dtype=mx.int32)
    meta = mx.array([[remaining, prior, -1, stop] for _, prior, remaining, stop in rows])
    cursor = mx.array([[0, 17 + i, 9 + i, -i] for i in range(len(rows))])
    expected, tokens = _decide(ids, raw, final, meta)
    keep, packet, next_cursor = mx.compile(_commit_packet)(cursor, ids, raw, final, meta)
    assert mx.array_equal(keep, expected).item()
    assert mx.array_equal(packet, tokens).item()
    assert next_cursor.tolist() == [
        [width, 17 + i + k, 9 + i + k, -i] for i, k in enumerate(expected.tolist())
    ]


def test_request_stats_attributes_paired_copy_and_cold_phases_without_double_counting():
    from mtplx.server.openai import _round_phases_ms

    # Four concurrent slots share 10 paired rounds (3ms draft, 0.5ms bridge, 29ms verify, 0.5ms host = 33ms/rd)
    # and 5 all-copy rounds (0.2ms bridge, 25ms verify, 0.3ms host = 25.5ms/rd) plus 1 cold round (20ms compile, 100ms verify).
    n = 4
    share = lambda ns: (ns + n // 2) // n
    receipt = {
        "batch_4": 16,
        "rounds": 16,
        "draft_replay": 10,
        "verify_replay": 15,
        "copy_rounds": 5,
        "ssd_pair": 10,
        "ssd_pair_ns": 10 * 33_000_000,
        "ssd_draft_ns": 10 * 3_000_000,
        "ssd_bridge_ns": 10 * 500_000,
        "ssd_verify_ns": 10 * 29_000_000,
        "ssd_copy_step": 5,
        "ssd_copy_step_ns": 5 * 25_500_000,
        "ssd_copy_bridge_ns": 5 * 200_000,
        "ssd_copy_verify_ns": 5 * 25_000_000,
        "ssd_encode_ns": 10 * 1_550_000 + 5 * 1_400_000,
        "ssd_wait_ns": 10 * 30_000_000 + 5 * 23_300_000,
        "sep_compile_ns": 20_000_000,
        "sep_verify_ns": 100_000_000,
        "sep_cold_ns": 100_000_000,
        "draft_share_ns": 10 * share(3_000_000),
        "verify_share_ns": 10 * share(29_000_000) + 5 * share(25_000_000) + share(100_000_000),
        "bridge_share_ns": 10 * share(500_000) + 5 * share(200_000),
        "step_share_ns": 10 * share(33_000_000) + 5 * share(25_500_000),
        "cold_share_ns": share(20_000_000) + share(100_000_000),
    }
    slots = [
        SimpleNamespace(metadata={"qwen4_mtp_receipt": dict(receipt)}, decode_rounds_run=16)
        for _ in range(n)
    ]
    all_stats = [request_stats(sl) for sl in slots]
    st = all_stats[0]
    ph = st["qwen4_mtp_phases"]

    assert ph["basis"] == "host_monotonic_no_gpu_clock"
    assert ph["rounds"] == 16
    assert st["draft_time_s"] == pytest.approx(0.030)
    assert st["verify_time_s"] == pytest.approx(0.290 + 0.125 + 0.100)
    assert st["fused_round_time_s"] == 0.0
    assert ph["experienced_s"]["bridge"] == pytest.approx(0.006)
    assert ph["experienced_s"]["step_host"] == pytest.approx(0.005 + 0.0015)
    assert ph["experienced_s"]["compile"] == pytest.approx(0.020)
    assert ph["experienced_s"]["cold_fallback"] == pytest.approx(0.120)

    # Summing server_share_s across all 4 concurrent slots equals real server time, NOT 4x.
    assert sum(s["qwen4_mtp_phases"]["server_share_s"]["draft"] for s in all_stats) == pytest.approx(0.030)
    assert sum(s["qwen4_mtp_phases"]["server_share_s"]["verify"] for s in all_stats) == pytest.approx(0.515)
    assert sum(s["qwen4_mtp_phases"]["server_share_s"]["bridge"] for s in all_stats) == pytest.approx(0.006)
    assert sum(s["qwen4_mtp_phases"]["server_share_s"]["step"] for s in all_stats) == pytest.approx(0.4575)
    assert sum(s["qwen4_mtp_phases"]["server_share_s"]["cold"] for s in all_stats) == pytest.approx(0.120)
    assert sum(s["qwen4_mtp_phases"]["shared_rounds_equiv"] for s in all_stats) == pytest.approx(16.0)

    # Feeds openai._round_phases_ms directly without zeroing verify/draft.
    st["verify_calls"] = 16
    rp = _round_phases_ms(st, 0.600)
    assert rp["draft"] == round(30.0 / 16, 3)
    assert rp["verify_unsplit"] == round(515.0 / 16, 3)
    assert rp["unattributed"] == round(rp["round"] - rp["draft"] - rp["verify_unsplit"], 3)

    # Non-SSD fused "round" path sets fused_round_time_s and populates phases["fused_round"].
    fused_slot = SimpleNamespace(
        metadata={"qwen4_mtp_receipt": {"batch_2": 4, "rounds": 4, "sep_round_ns": 80_000_000}},
        decode_rounds_run=4,
    )
    fst = request_stats(fused_slot)
    fst["verify_calls"] = 4
    assert fst["fused_round_time_s"] == pytest.approx(0.080)
    assert fst["verify_time_s"] == pytest.approx(0.080)
    frp = _round_phases_ms(fst, 0.100)
    assert frp["fused_round"] == 20.0
    assert frp["unattributed"] == 5.0


def test_separate_and_partial_decline_attribute_cold_phases_cleanly():
    from mtplx.batching.qwen4_mtp import _Runner
    from mtplx.engine.site import LiveStep

    # 1. Partial decline in _ssd_step: draft ran natively (2.5 ms), verify declined pre-submit.
    draft_prog, verify_prog = object(), object()
    panel, ids = object(), object()
    d0, d1, d2, d3 = object(), object(), object(), object()
    payload = [panel, ids, d0, d1, d2, d3]
    geometry = ((), 1, 0, 0, 2048, 2048, False, (3, 2, False), False)
    stages = {"batch_4": 1, "depth_1": 1, "ssd_gathers": 1}
    slots = (SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    publish = (slots, slots, None, (), stages)

    def partial_decline(*_args):
        return "input_shape", {"wall_ns": 2_500_000, "encode_ns": 150_000}, {}, 400_000, payload

    runner = _Runner.__new__(_Runner)
    runner.aux = (0, SimpleNamespace(_verify_revision_on_gather=False), None, ())
    runner.native = SimpleNamespace(batch_mtp_install=Mock(), batch_mtp_publish=Mock())
    engine = SimpleNamespace(batch_mtp_step=partial_decline)
    # LiveStep.finish returns True on draft (empty reason) and False on verify (pre-submit decline).
    d_step = SimpleNamespace(entry=SimpleNamespace(program=draft_prog), engine=engine, finish=lambda stats, reason="": True)
    v_step = SimpleNamespace(entry=SimpleNamespace(program=verify_prog), engine=engine, finish=lambda stats, reason="": False)
    runner.sites = {
        "draft": SimpleNamespace(live_step=lambda _k: d_step),
        "verify": SimpleNamespace(live_step=lambda _k: v_step),
    }
    done, resume = runner._ssd_step(geometry, ("c", "h", "m", "d"), [], [], (), publish, None)
    assert done is None and resume == [panel, ids]
    assert stages["sep_draft_ns"] == 2_500_000
    assert stages["sep_bridge_ns"] == 400_000
    assert stages["draft_share_ns"] == 625_000
    assert stages["bridge_share_ns"] == 100_000
    assert "ssd_draft_ns" not in stages and "ssd_pair_ns" not in stages

    # 2. _separate runs cold verify (verify_replay=0) -> populates sep_verify_ns, sep_cold_ns, cold_share_ns.
    runner.programs = OrderedDict({((), 1, 0, 0, False, False, None, False): (draft_prog, verify_prog)})

    def fake_exec(stage, _geom, _prog, _in, _d, _t, st):
        st["verify_replay"] = 0
        st["decline.verify.recording"] = 1
        return (None, None, None, None)

    runner._execute = fake_exec
    runner._separate(None, geometry, ("c", "h", "m", "d"), [], [], (), None, (), publish, resume)
    assert stages["sep_verify_ns"] >= 0
    assert stages["sep_cold_ns"] == stages["sep_verify_ns"]
    assert stages["verify_share_ns"] == (stages["sep_verify_ns"] + 2) // 4
    assert stages["cold_share_ns"] == (stages["sep_verify_ns"] + 2) // 4
