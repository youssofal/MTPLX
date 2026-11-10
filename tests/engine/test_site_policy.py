"""The policy of a replay site, against a stand-in executor.

Which call of a geometry key is served by MLX, recorded, checked and replayed;
what is counted; what refuses a program; what the switch does. The compiled
module is not needed: ``site_fakes.FakeEngine`` replays by calling the function.
"""

from __future__ import annotations

import json

import mlx.core as mx
import pytest
from site_fakes import FakeEngine

from mtplx.engine import site as site_module
from mtplx.engine.site import ReplaySite, compare_outputs, private_copy


def _fn(inputs):
    """A fixed-shape function with state: (x, state) -> (y, new_state)."""

    x, state = inputs
    y = (x * 2.0 + state).astype(mx.float32)
    return [y, state + 1.0]


def _inputs(step: int, width: int = 4):
    x = (mx.arange(width, dtype=mx.float32) + step).reshape(1, width)
    state = mx.full((1, width), float(step), dtype=mx.float32)
    mx.eval(x, state)
    return [x, state]


class _Driver:
    """Calls a site the way the product path does and checks every answer."""

    def __init__(self, site, fn=_fn):
        self.site = site
        self.fn = fn
        self.mlx_calls = 0
        self.kinds: list[str] = []

    def call(self, key, inputs, admit=None, quiet=False):
        expected = list(self.fn(list(inputs)))
        mx.eval(*expected)
        ticket = self.site.begin(key, list(inputs), admit=admit, quiet=quiet)
        if ticket.native:
            outputs = ticket.outputs
        else:
            self.mlx_calls += 1
            outputs = list(self.fn(list(inputs)))
        ticket.finish(outputs)
        mx.eval(*outputs)
        assert compare_outputs(list(outputs), expected) is None
        self.kinds.append(ticket.kind)
        return ticket


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    for name in (
        "MTPLX_NATIVE_ENGINE", "MTPLX_NATIVE_ENGINE_DUMP", "MTPLX_NATIVE_ENGINE_REPLAY",
        "MTPLX_NATIVE_ENGINE_PROFILE", "MTPLX_NATIVE_ENGINE_MIXED",
        "MTPLX_NATIVE_ENGINE_PROGRAMS", "MTPLX_NATIVE_ENGINE_DUMP_DATA",
        "MTPLX_NATIVE_ENGINE_WARM_CALLS", "MTPLX_NATIVE_ENGINE_PROGRAM_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    # These tests walk a key through its states call by call: record on the
    # second call (the product default waits longer; see the test below).
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")


def _site(engine, **kwargs):
    lines: list[str] = []
    site = ReplaySite("test_site", engine=engine, log=lines.append, **kwargs)
    site.lines = lines
    return site


def test_a_key_is_warmed_recorded_checked_and_then_replayed():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(8):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify"] + ["native"] * 5
    # The MLX function ran for the first three calls only.
    assert driver.mlx_calls == 3
    # One recording to build the program, one more during the check.
    assert engine.recordings == 2 and engine.builds == 2
    # The check replayed once, then five native rounds.
    assert engine.runs == 6
    report = driver.site.report()
    assert report["calls"] == 8 and report["native"] == 5
    assert report["fallback"] == {"warming": 1, "recording": 1, "verifying": 1}
    assert report["programs_built"] == 1 and report["programs_live"] == 1
    assert report["native_share"] == 0.625
    assert report["launches_per_run"] == 3 and report["command_buffers_per_run"] == 1
    assert report["gpu_ms_per_run"] == 0.005


def test_the_first_call_of_a_key_is_never_recorded():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    driver.call("k", _inputs(0))
    assert engine.recordings == 0 and engine.recording is None


def test_a_new_geometry_records_its_own_program_and_the_old_one_keeps_serving():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("a", _inputs(step))
    for step in range(4):
        driver.call("b", _inputs(step, width=6))
    driver.call("a", _inputs(9))
    assert driver.kinds == (
        ["fallback", "record", "verify", "native"] * 2 + ["native"]
    )
    report = driver.site.report()
    assert report["fallback"] == {
        "warming": 1, "key_new": 1, "recording": 2, "verifying": 2,
    }
    assert report["programs_live"] == 2 and report["keys"] == 2


def test_a_replay_that_differs_in_one_bit_is_refused_and_mlx_keeps_serving():
    engine = FakeEngine(_fn)
    engine.wrong_on_run = 1  # the check's replay
    driver = _Driver(_site(engine))
    for step in range(6):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify", "fallback", "fallback", "fallback"]
    assert driver.mlx_calls == 6
    report = driver.site.report()
    assert report["native"] == 0
    assert report["programs_refused"] == {"bit_mismatch": 1}
    assert report["fallback"]["refused:bit_mismatch"] == 3
    refusal = json.loads(report["last_refusal"]["detail"])
    assert refusal["output"] == 0 and refusal["elements_differing"] == 1
    assert any("REFUSED (bit_mismatch)" in line for line in driver.site.lines)


def test_two_recordings_with_different_signatures_refuse_the_program():
    engine = FakeEngine(_fn)
    engine.unstable_inline = True  # the same launches, other argument bytes
    driver = _Driver(_site(engine))
    for step in range(5):
        driver.call("k", _inputs(step))
    assert driver.site.report()["programs_refused"] == {"signature_unstable": 1}
    assert driver.kinds[-1] == "fallback" and driver.mlx_calls == 5


def test_a_first_recording_with_extra_launches_is_replaced_by_the_shorter_one():
    """MLX copied a state bank whole in the recorded call because something
    still held it. That recording must not become the steady program."""

    engine = FakeEngine(_fn)
    engine.launches_by_build = [5, 3, 3]
    driver = _Driver(_site(engine))
    for step in range(6):
        driver.call("k", _inputs(step))
    # first call, recorded (5 launches), checked: the second recording is
    # shorter and replaces it; checked again against a third; then native.
    assert driver.kinds == ["fallback", "record", "verify", "verify", "native", "native"]
    report = driver.site.report()
    assert report["programs_built"] == 1 and report["programs_rerecorded"] == 1
    assert report["programs_live"] == 1 and report["programs_refused"] == {}
    assert len(driver.site._entries[next(iter(driver.site._entries))].ir.steps) == 3


def test_a_longer_second_recording_keeps_the_program_and_checks_again():
    engine = FakeEngine(_fn)
    engine.launches_by_build = [3, 5, 3]
    driver = _Driver(_site(engine))
    for step in range(6):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify", "verify", "native", "native"]
    report = driver.site.report()
    assert report["rechecks"] == 1 and report.get("programs_rerecorded") is None
    assert report["programs_live"] == 1
    assert len(driver.site._entries[next(iter(driver.site._entries))].ir.steps) == 3


def test_recordings_that_never_agree_in_length_refuse_the_program():
    engine = FakeEngine(_fn)
    engine.unstable_signature = True  # every recording is one launch longer
    driver = _Driver(_site(engine))
    for step in range(9):
        driver.call("k", _inputs(step))
    assert driver.kinds[:6] == ["fallback", "record", "verify", "verify", "verify", "verify"]
    report = driver.site.report()
    assert report["programs_refused"] == {"signature_unstable": 1} and report["rechecks"] == 3
    assert report["native"] == 0 and driver.kinds[-1] == "fallback"


def test_a_refused_build_is_counted_under_its_code():
    engine = FakeEngine(_fn)
    engine.build_refuse = "undeclared_external"
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("k", _inputs(step))
    report = driver.site.report()
    assert report["programs_refused"] == {"undeclared_external": 1}
    assert report["fallback"]["refused:undeclared_external"] == 2
    assert "some_kernel" in report["last_refusal"]["detail"]


def test_a_call_the_executor_declines_goes_to_mlx_and_is_counted_with_its_reason():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("k", _inputs(step))
    engine.can_run_reason = "state_shared"
    driver.call("k", _inputs(4))
    engine.can_run_reason = ""
    driver.call("k", _inputs(5))
    assert driver.kinds[-3:] == ["native", "fallback", "native"]
    assert driver.site.report()["fallback"]["state_shared"] == 1


def test_a_failed_run_refuses_the_key_and_mlx_serves_the_call():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("k", _inputs(step))
    engine.run_raises = True
    driver.call("k", _inputs(4))
    engine.run_raises = False
    driver.call("k", _inputs(5))
    assert driver.kinds[-2:] == ["fallback", "fallback"]
    report = driver.site.report()
    assert report["programs_refused"] == {"run_error": 1} and report["programs_live"] == 0


def test_switch_off_never_touches_the_executor(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(5):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback"] * 5 and driver.mlx_calls == 5
    assert engine.recordings == 0 and engine.runs == 0 and engine.pinned == []
    report = driver.site.report()
    assert report["mode"] == "0" and report["fallback"] == {"disabled": 5}


def test_a_missing_module_keeps_every_call_on_mlx(monkeypatch):
    from mtplx.engine import runtime

    monkeypatch.setattr(runtime, "available", lambda: False)
    monkeypatch.setattr(runtime, "unavailable", lambda: "module_missing")
    driver = _Driver(_site(None))
    for step in range(3):
        driver.call("k", _inputs(step))
    report = driver.site.report()
    assert report["fallback"] == {"unavailable": 3}
    assert report["unavailable"] == "module_missing" and report["available"] is False


def test_shadow_mode_runs_both_every_round_and_reports_a_mismatch(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "shadow")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(7):
        if step == 5:
            engine.wrong_on_run = engine.runs + 1
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify"] + ["shadow"] * 4
    assert driver.mlx_calls == 7  # MLX serves every round
    report = driver.site.report()
    assert report["native"] == 0
    assert report["shadow_checks"] == 4 and report["shadow_mismatches"] == 1
    assert report["fallback"]["shadow"] == 4
    assert report["last_refusal"]["code"] == "shadow_mismatch"
    assert any("SHADOW MISMATCH" in line for line in driver.site.lines)


def test_the_check_replays_on_private_copies_of_inputs_the_program_writes_into():
    engine = FakeEngine(_fn, clobbered=(1,))
    driver = _Driver(_site(engine))
    for step in range(3):
        inputs = _inputs(step)
        driver.call("k", inputs)
    check_inputs = engine.run_inputs[0]
    # Input 0 is read only: the same array. Input 1 is written in place by the
    # program: the check got a copy with the same bits.
    assert check_inputs[0] is inputs[0]
    assert check_inputs[1] is not inputs[1]
    assert compare_outputs([check_inputs[1]], [inputs[1]]) is None
    # A native round binds the live arrays themselves.
    live = _inputs(3)
    driver.call("k", live)
    assert engine.run_inputs[-1][0] is live[0] and engine.run_inputs[-1][1] is live[1]


def test_a_check_that_does_not_fit_in_memory_waits(monkeypatch):
    engine = FakeEngine(_fn, clobbered=(1,))
    driver = _Driver(_site(engine))
    asked: list[int] = []

    def refuse(nbytes):
        asked.append(nbytes)
        return False

    driver.call("k", _inputs(0))
    driver.call("k", _inputs(1))
    driver.call("k", _inputs(2), admit=refuse)
    driver.call("k", _inputs(3), admit=refuse)
    assert asked == [16, 16]  # the bytes of the one input it would copy
    assert driver.kinds[-2:] == ["fallback", "fallback"] and engine.runs == 0
    driver.call("k", _inputs(4), admit=lambda nbytes: True)
    driver.call("k", _inputs(5))
    assert driver.kinds[-2:] == ["verify", "native"]
    assert driver.site.report()["fallback"]["verify_memory"] == 2


def test_dump_writes_the_program_and_a_summary(monkeypatch, tmp_path):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(tmp_path))
    engine = FakeEngine(_fn, clobbered=(1,))
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call(("verify", 4), _inputs(step))
    (ir_path,) = tmp_path.glob("*.ir.json")
    (summary_path,) = tmp_path.glob("*.summary.json")
    obj = json.loads(ir_path.read_text())
    assert len(obj["steps"]) == 3 and obj["steps"][0]["kernel_name"] == "fake_kernel_0"
    const = next(buf for buf in obj["buffers"] if buf["role"] == "const")
    assert "data" not in const and const["data_len"] == 1024  # bytes are not dumped
    summary = json.loads(summary_path.read_text())
    assert summary["launches"] == 3
    assert summary["kernel_counts"] == {"fake_kernel_0": 2, "fake_kernel_1": 1}
    assert summary["inputs_written_in_place"][0]["input"] == 1
    # The key is the caller's geometry and the layout of the inputs.
    assert summary["key"].startswith("(('verify', 4), ") and summary["site"] == "test_site"
    assert not list(tmp_path.glob("*.profile.json"))


def test_record_only_dumps_and_profiles_once_and_never_replays(monkeypatch, tmp_path):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(tmp_path))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_REPLAY", "0")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROFILE", "1")
    engine = FakeEngine(_fn, clobbered=(1,))
    driver = _Driver(_site(engine))
    for step in range(6):
        inputs = _inputs(step)
        driver.call("k", inputs)
    assert driver.kinds == ["fallback", "record"] + ["fallback"] * 4
    assert driver.mlx_calls == 6 and engine.runs == 0 and engine.profiles == 1
    # The profile ran on a private copy of the input the program writes into.
    assert engine.run_inputs[0][1] is not inputs[1]
    report = driver.site.report()
    assert report["replay"] is False and report["native"] == 0
    assert report["fallback"] == {"warming": 1, "recording": 1, "record_only": 4}
    profile = json.loads(next(tmp_path.glob("*.profile.json")).read_text())
    assert profile["launches"] == 3 and profile["gpu_ns"] == 6000
    assert list(profile["by_kernel"]) == ["fake_kernel_0", "fake_kernel_1"]


def test_profile_with_replay_on_is_written_at_the_check(monkeypatch, tmp_path):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(tmp_path))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROFILE", "1")
    engine = FakeEngine(_fn, clobbered=(1,))
    driver = _Driver(_site(engine))
    for step in range(5):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify", "native", "native"]
    assert engine.profiles == 1 and len(list(tmp_path.glob("*.profile.json"))) == 1


def test_a_call_that_never_finishes_does_not_leave_a_recording_open():
    engine = FakeEngine(_fn)
    site = _site(engine)
    driver = _Driver(site)
    driver.call("k", _inputs(0))
    ticket = site.begin("k", _inputs(1))
    assert ticket.kind == "record" and engine.recording is not None
    # The MLX path raised: finish is never called. The next call recovers.
    driver.call("k", _inputs(2))
    assert engine.recording is None or driver.kinds[-1] == "record"
    for step in range(3, 6):
        driver.call("k", _inputs(step))
    assert driver.kinds[-1] == "native"


def test_a_recorder_that_fails_refuses_the_key():
    engine = FakeEngine(_fn)
    engine.record_raises = True
    driver = _Driver(_site(engine))
    for step in range(3):
        driver.call("k", _inputs(step))
    assert driver.site.report()["programs_refused"] == {"record_error": 1}


def test_only_the_most_recent_programs_are_kept(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROGRAMS", "1")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("a", _inputs(step))
    for step in range(4):
        driver.call("b", _inputs(step, width=6))
    report = driver.site.report()
    assert report["programs_evicted"] == 1 and report["programs_held"] == 1
    assert report["programs_live"] == 1
    # The evicted key starts over; nothing wrong is ever served.
    for step in range(4):
        driver.call("a", _inputs(step))
    assert driver.kinds[-4:] == ["fallback", "record", "verify", "native"]


def test_mixed_mode_serves_live_rounds_from_either_path(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_MIXED", "7")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(40):
        driver.call("k", _inputs(step))
    live = driver.kinds[3:]
    assert 5 < live.count("native") < 32 and 5 < live.count("fallback") < 32
    assert driver.site.report()["fallback"]["mixed"] == live.count("fallback")


def test_report_since_a_snapshot_is_one_requests_share():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(5):
        driver.call("k", _inputs(step))
    before = driver.site.snapshot()
    for step in range(5, 9):
        driver.call("k", _inputs(step))
    request = driver.site.report(since=before)
    assert request["calls"] == 4 and request["native"] == 4 and request["fallback"] == {}
    assert request["native_share"] == 1.0 and request["programs_built"] == 0
    assert driver.site.report()["calls"] == 9


def test_pins_reach_the_executor_before_the_first_recording():
    engine = FakeEngine(_fn)
    site = _site(engine)
    weights = [mx.ones((2, 2))]
    site.pin(weights)
    driver = _Driver(site)
    driver.call("k", _inputs(0))
    assert engine.pinned == []
    driver.call("k", _inputs(1))
    assert engine.pinned == weights


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_a_private_copy_keeps_every_bit(dtype):
    values = mx.array([0.0, -0.0, 1.5, float("nan"), float("inf"), -3.25]).astype(dtype)
    copied = private_copy(values)
    mx.eval(values, copied)
    assert copied.dtype == values.dtype and copied.shape == values.shape
    assert compare_outputs([copied], [values]) is None


def test_private_copies_of_integers_booleans_and_scalars():
    for values in (
        mx.array([[1, -2, 3]], dtype=mx.int32),
        mx.array([True, False]),
        mx.array(7, dtype=mx.int32),
        mx.array(2.5, dtype=mx.float32),
        mx.array([1, 2], dtype=mx.uint8),
    ):
        copied = private_copy(values)
        mx.eval(copied)
        assert copied.dtype == values.dtype and copied.shape == values.shape
        assert compare_outputs([copied], [values]) is None


def test_the_comparison_sees_a_signed_zero_and_a_different_nan():
    plus = mx.array([0.0, 1.0], dtype=mx.float32)
    minus = mx.array([-0.0, 1.0], dtype=mx.float32)
    assert bool(mx.array_equal(plus, minus).item())  # value equality cannot tell
    difference = compare_outputs([minus], [plus])
    assert difference["output"] == 0 and difference["elements_differing"] == 1
    nan_a = mx.array([0x7FC00000], dtype=mx.uint32).view(mx.float32)
    nan_b = mx.array([0x7FC00001], dtype=mx.uint32).view(mx.float32)
    assert compare_outputs([nan_a], [nan_a]) is None
    assert compare_outputs([nan_a], [nan_b])["elements_differing"] == 1
    shaped = compare_outputs([mx.zeros((2, 2))], [mx.zeros((4,))])
    assert shaped["why"].startswith("shape or dtype")


def test_the_same_shapes_at_another_layout_are_another_program():
    """A state leaf arriving as a view of a longer buffer launches other
    kernels, so the layout is part of the key and each form has its program."""

    engine = FakeEngine(_fn)
    layouts = {"form": "contiguous"}
    engine.layout_key = lambda arrays: hash((layouts["form"], len(arrays)))
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify", "native"]
    layouts["form"] = "view"
    for step in range(4, 8):
        driver.call("k", _inputs(step))
    assert driver.kinds[4:] == ["fallback", "record", "verify", "native"]
    layouts["form"] = "contiguous"
    driver.call("k", _inputs(8))
    assert driver.kinds[-1] == "native"
    report = driver.site.report()
    assert report["programs_built"] == 2 and report["programs_live"] == 2
    assert report["programs_refused"] == {}
    assert report["fallback"] == {"warming": 1, "key_new": 1, "recording": 2, "verifying": 2}


def test_a_check_the_executor_cannot_run_now_is_tried_again_then_refused():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    driver.call("k", _inputs(0))
    driver.call("k", _inputs(1))
    engine.can_run_reason = "state_shared"
    driver.call("k", _inputs(2))
    engine.can_run_reason = ""
    for step in range(3, 5):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "fallback", "verify", "native"]
    assert driver.site.report()["fallback"]["check_blocked:state_shared"] == 1

    stuck = FakeEngine(_fn)
    driver = _Driver(_site(stuck))
    driver.call("k", _inputs(0))
    driver.call("k", _inputs(1))
    stuck.can_run_reason = "input_alias"
    for step in range(2, 6):
        driver.call("k", _inputs(step))
    report = driver.site.report()
    assert report["programs_refused"] == {"check_illegal": 1}
    assert report["fallback"]["check_blocked:input_alias"] == 2


def test_two_recordings_at_different_input_layouts_are_not_held_to_one_signature():
    """MLX hands some kernels the stride of an extent-1 dimension, and it
    follows the array's history. The bit check is then the proof."""

    engine = FakeEngine(_fn)
    engine.unstable_inline = True  # the second recording has other argument bytes
    built = engine.build

    def build(trace, **kwargs):
        ir = built(trace, **kwargs)
        # The second recording's first input carries another extent-1 stride.
        ir.inputs[0].strides = (4 * engine.builds, 1)
        return ir

    engine.build = build
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "record", "verify", "native"]
    report = driver.site.report()
    assert report["stability_not_comparable"] == 1 and report["programs_refused"] == {}


def test_the_report_times_native_calls():
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(3):
        driver.call("k", _inputs(step))
    base = driver.site.snapshot()
    for step in range(3, 23):
        driver.call("k", _inputs(step))
    timing = driver.site.report(since=base)["timing_ms"]
    assert timing["samples"] == 20
    # The stand-in reports 9000 ns of wall, 5000 of GPU and 2000 of encode.
    assert timing["engine_wall"] == {"mean": 0.009, "p50": 0.009, "p95": 0.009}
    assert timing["gpu"]["p95"] == 0.005 and timing["encode"]["mean"] == 0.002
    assert timing["wait"]["p50"] == 0.002  # wall less GPU less encode
    for phase in ("pre", "inputs", "site", "post", "whole"):
        assert timing[phase]["p95"] >= timing[phase]["p50"] >= 0
    assert timing["whole"]["p50"] >= timing["engine_wall"]["p50"]
    assert driver.site.report()["timing_ms"]["samples"] == 20
    assert driver.site.report(since=driver.site.snapshot()).get("timing_ms") is None
    # The replay of the first-use check is timed too, apart.
    check = driver.site.report()["check_timing_ms"]
    assert check["samples"] == 1 and check["gpu"]["mean"] == 0.005 and "site" not in check


def test_shadow_rounds_report_the_replays_times(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "shadow")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(10):
        driver.call("k", _inputs(step))
    report = driver.site.report()
    assert report["native"] == 0 and "timing_ms" not in report
    assert report["check_timing_ms"]["samples"] == report["shadow_checks"] + 1 == 8


def test_by_default_a_key_is_recorded_only_once_it_has_shown_it_is_long_lived(monkeypatch):
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_WARM_CALLS")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    warm = site_module.WARM_CALLS
    assert warm >= 8
    for step in range(warm + 3):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback"] * warm + ["record", "verify", "native"]
    assert engine.recordings == 2 and driver.site.report()["fallback"]["warming"] == warm


def test_more_warm_calls_put_off_the_recording(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "3")
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(6):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback", "fallback", "fallback", "record", "verify", "native"]


def test_a_requests_first_rounds_are_never_recorded_or_checked():
    """A request's first text must not wait for a recording or a first-use check."""

    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    # A new geometry, already past its warm calls, at the start of a request.
    for step in range(5):
        driver.call("k", _inputs(step), quiet=True)
    assert driver.kinds == ["fallback"] * 5 and engine.recordings == 0 and engine.runs == 0
    assert driver.site.report()["fallback"] == {"warming": 1, "request_start": 4}
    # Later in the request it is recorded...
    driver.call("k", _inputs(5))
    assert driver.kinds[-1] == "record" and engine.recordings == 1
    # ...and the next request's first rounds do not run the check either.
    driver.call("k", _inputs(6), quiet=True)
    assert driver.kinds[-1] == "fallback" and engine.recordings == 1 and engine.runs == 0
    driver.call("k", _inputs(7))
    driver.call("k", _inputs(8))
    assert driver.kinds[-2:] == ["verify", "native"]
    # A live program serves a request's first rounds: that is the point of keeping it.
    mlx_before = driver.mlx_calls
    for step in range(9, 12):
        driver.call("k", _inputs(step), quiet=True)
    assert driver.kinds[-3:] == ["native"] * 3 and driver.mlx_calls == mlx_before
    assert driver.site.report()["fallback"]["request_start"] == 5


def test_programs_are_kept_by_the_memory_they_own(monkeypatch):
    engine = FakeEngine(_fn)
    driver = _Driver(_site(engine))
    for step in range(4):
        driver.call("a", _inputs(step))
    report = driver.site.report()
    # The stand-in program owns two 64-byte outputs and a 4,096-byte constant.
    assert report["programs_held"] == 1 and report["programs_budget_mb"] == 1024
    assert driver.site._entries[next(iter(driver.site._entries))].owned_bytes == 4224
    # Room for two such programs, not three: the least recently used goes.
    monkeypatch.setattr(site_module, "_DEFAULT_PROGRAM_BYTES", 2 * 4224)
    for step in range(4):
        driver.call("b", _inputs(step, width=6))
    assert driver.site.report()["programs_held"] == 2
    driver.call("a", _inputs(9))  # "a" is the most recently used now
    for step in range(4):
        driver.call("c", _inputs(step, width=8))
    report = driver.site.report()
    assert report["programs_held"] == 2 and report["programs_evicted"] == 1
    assert driver.call("a", _inputs(10)).kind == "native"
    assert driver.call("b", _inputs(10, width=6)).kind == "fallback"  # starts again
    # One program larger than the whole budget is still kept: the newest always stays.
    monkeypatch.setattr(site_module, "_DEFAULT_PROGRAM_BYTES", 16)
    for step in range(4):
        driver.call("d", _inputs(step, width=10))
    assert driver.site.report()["programs_held"] == 1
    assert driver.call("d", _inputs(5, width=10)).kind == "native"


def test_the_program_budget_setting(monkeypatch):
    site = _site(FakeEngine(_fn))
    assert site._program_budget() == 1024 << 20
    for raw, expected in (("256", 256 << 20), ("0", 1 << 20), ("junk", 1024 << 20)):
        monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROGRAM_MB", raw)
        assert site._program_budget() == expected, raw


def test_declined_counts_the_call_and_asks_nothing_of_the_caller(monkeypatch):
    engine = FakeEngine(_fn)
    site = _site(engine)
    assert site.declined() is False
    assert site.report()["calls"] == 0
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    assert site.declined() is True
    assert site.report()["calls"] == 1 and site.report()["fallback"] == {"disabled": 1}


def test_a_call_with_strided_inputs_is_left_to_mlx_and_counted():
    """The fence of 10 Nov: no program is recorded on inputs that are views."""

    from types import SimpleNamespace

    engine = FakeEngine(_fn)
    views = {"on": True}
    engine.layout_key = lambda arrays: hash(("view" if views["on"] else "plain", len(arrays)))
    engine.describe = lambda arrays: [
        SimpleNamespace(flags=0 if views["on"] and index == 1 else 3, nbytes=16, shape=tuple(a.shape), dtype=str(a.dtype))
        for index, a in enumerate(arrays)
    ]
    built = engine.build
    engine.build = lambda trace, *, inputs, outputs, name="": built(
        trace, inputs=[(i, r.shape, r.dtype) for i, r in enumerate(inputs)], outputs=outputs, name=name)
    driver = _Driver(_site(engine))
    for step in range(5):
        driver.call("k", _inputs(step))
    assert driver.kinds == ["fallback"] * 5 and engine.recordings == 0
    assert driver.site.report()["fallback"] == {"strided_inputs": 5}
    views["on"] = False
    for step in range(5, 9):
        driver.call("k", _inputs(step))
    assert driver.kinds[5:] == ["fallback", "record", "verify", "native"]
    assert driver.site.report()["programs_refused"] == {}


def test_site_module_exports():
    assert site_module.WARM_CALLS >= 1
