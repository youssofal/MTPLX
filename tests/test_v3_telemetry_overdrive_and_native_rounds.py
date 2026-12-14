"""Pure-CPU regression tests for V3 telemetry, overdrive fan-lock, and native-round contracts.

Zero 35B GPU model loads, zero live thermalforge/powermetrics calls, zero skipped tests.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import mlx.core as mx

from mtplx import generation as gen
from mtplx import overdrive as overdrive_mod
from mtplx import prefill_bench
from mtplx import qwen4_draft_program as draft_prog_mod
from mtplx import thermal
from mtplx.attention_context import attention_phase
from mtplx.block_draft import serve_loop as sl
from mtplx.cli import build_parser
from mtplx.commands import public as public_cmd
from mtplx.compile_state import compiled_step_body
from mtplx.engine import site as site_mod
from mtplx.engine.contracts import ComputeMode
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.kernels import launch_cuts, moe_rows
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as srv
from mtplx.server.flight_recorder import FlightRecorder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_server_openai import _fake_state  # noqa: E402

_G1_COPY = "g1_copybfloat16bfloat16"


@pytest.fixture(autouse=True)
def _cpu_and_forbid_live(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    try:
        yield prev
    finally:
        mx.set_default_device(prev)


def _load_score_table():
    script_path = ROOT / "scripts" / "score_table.py"
    spec = importlib.util.spec_from_file_location("mtplx_score_table_v3_r1", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _step(
    name: str,
    bindings: list[tuple[int, int, int, str]],
    *,
    inline: list[tuple[int, bytes]] | None = None,
) -> StepIR:
    return StepIR(
        kernel=1,
        kernel_name=name,
        bindings=list(bindings),
        inline=list(inline or ()),
        dispatch=("threads", (4, 1, 1), (4, 1, 1)),
        barrier_before=False,
    )


def _make_ir(
    steps: list[StepIR],
    *,
    inputs: list[ArrayIR] | None = None,
    outputs: list[ArrayIR] | None = None,
) -> ProgramIR:
    buffers = [
        BufferIR(id=0, role="input", nbytes=256, index=0),
        BufferIR(id=1, role="input", nbytes=256, index=1),
        BufferIR(id=2, role="temp", nbytes=256),
        BufferIR(id=3, role="temp", nbytes=256),
        BufferIR(id=4, role="temp", nbytes=256),
    ]
    in_arrs = (
        inputs
        if inputs is not None
        else [
            ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
            ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
        ]
    )
    return ProgramIR(
        name="verify",
        buffers=buffers,
        steps=steps,
        inputs=in_arrs,
        outputs=list(outputs or ()),
    )


def _full_receipt(**overrides: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "run_id": "cand-lossless",
        "arm": "cand_lossless",
        "group": "qwen4-35b|lossless|product",
        "engine": "mtplx-v3",
        "role": "candidate",
        "model": "qwen4-35b",
        "mode": "lossless",
        "tier": "product",
        "interleaved": True,
        "thermal_pressure": "nominal->nominal",
        "die_temp_c": 52.0,
        "max_tokens": None,
        "temperature": 1.0,
        "wall_s": 100.0,
        "output_tokens": 18000,
        "decode_tok_s": 180.0,
        "decode_sustained_tok_s": 165.0,
        "long_ctx_decode": {"4K": 180.0, "32K": 172.0, "64K": 160.0},
        "prefill_tok_s": 5400.0,
        "ttft_cold_s": 0.42,
        "ttft_warm_s": 0.04,
        "prefix_cache_hit_pct": 92.0,
        "gpu_util_pct": 97.5,
        "mem_bw_gb_s": 330.0,
        "mem_bw_pct": 53.7,
        "pkg_j_tok": 0.21,
        "gpu_j_tok": 0.18,
        "cpu_j_tok": 0.03,
        "pkg_watts": 37.8,
        "dispatches_direct": 720.0,
        "dispatches_indirect": 12.0,
        "cbs_per_round": 1.0,
        "gpu_ms_per_dispatch": 0.019,
        "eager_steps": 0,
        "host_syncs": 1,
        "cpu_ms_per_round": 0.12,
        "peak_ram_gb": 24.5,
        "max_ctx_tokens": 262144,
        "mean_kl": 0.0012,
        "accept_pct": 64.5,
        "prefill_native_pct": 100.0,
        "draft_native_rounds": 99,
        "draft_total_rounds": 100,
        "verify_native_rounds": 99,
        "verify_total_rounds": 100,
        "decline_counters": {},
    }
    rec.update(overrides)
    return rec


# ---------------------------------------------------------------------------
# P0-1: site.py copies_only() structural check & declared-input write guard
# ---------------------------------------------------------------------------


def test_p0_1_copies_only_rejects_different_inputs_with_singleton_stride_change() -> None:
    in_a = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(32, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    in_b = [
        ArrayIR(buffer=0, offset=0, shape=(1, 16), strides=(64, 1), dtype="bfloat16"),
        ArrayIR(buffer=1, offset=0, shape=(1, 16), strides=(16, 1), dtype="bfloat16"),
    ]
    # First reads input 0; second copies input 1 -> temp 2 and reads temp 2, with extent-1 stride change.
    ir_a = _make_ir(
        [_step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x20\x00\x00\x00")])],
        inputs=in_a,
    )
    ir_b_diff_input = _make_ir(
        [
            _step(_G1_COPY, [(0, 1, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x40\x00\x00\x00")]),
        ],
        inputs=in_b,
    )
    assert site_mod.copies_only(ir_a, ir_b_diff_input) is False

    # ReplaySite._one_program must NOT settle divergent inputs as copies_settled.
    rs = site_mod.ReplaySite("qwen4.verify.p0_1", settle_copies=True)
    entry = site_mod._Entry("diff_in")
    entry.ir = ir_a
    verdict = rs._one_program(entry, ir_b_diff_input)
    assert verdict != "same" and verdict != "shorter_settled"
    assert rs.counters["copies_settled"] == 0

    # Non-stride inline byte difference must also be rejected even with extent-1 stride change.
    ir_b_bad_inline = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x99\x00\x00\x00")]),
        ],
        inputs=in_b,
    )
    assert site_mod.copies_only(ir_a, ir_b_bad_inline) is False

    # Proven extent-1 stride-only difference reading the SAME input 0 is still accepted.
    ir_b_same_input = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")], inline=[(2, b"\x40\x00\x00\x00")]),
        ],
        inputs=in_b,
    )
    assert site_mod.copies_only(ir_a, ir_b_same_input) is True


def test_p0_1_copies_only_preserves_observable_writes_to_declared_inputs() -> None:
    base = _make_ir([_step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")])])
    overwrite_lead = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 1, 0, "w")]),
            _step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
        ]
    )
    overwrite_tail = _make_ir(
        [
            _step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 1, 0, "w")]),
        ]
    )
    assert site_mod.copies_only(base, overwrite_lead) is False
    assert site_mod.copies_only(base, overwrite_tail) is False
    assert site_mod.without_copies_pair(base, overwrite_lead) is None

    # Opposite declared-input copies at the same slot must be rejected.
    swap_a = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 1, 0, "w")]),
            _step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
        ]
    )
    swap_b = _make_ir(
        [
            _step(_G1_COPY, [(0, 1, 0, "r"), (1, 0, 0, "w")]),
            _step("k_op", [(0, 0, 0, "r"), (1, 4, 0, "w")]),
        ]
    )
    assert site_mod.copies_only(swap_a, swap_b) is False

    # Identical paired declared-input write plus an extra temp copy settles cleanly.
    paired_with_temp = _make_ir(
        [
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 1, 0, "w")]),
            _step(_G1_COPY, [(0, 0, 0, "r"), (1, 2, 0, "w")]),
            _step("k_op", [(0, 2, 0, "r"), (1, 4, 0, "w")]),
        ]
    )
    assert site_mod.copies_only(swap_a, paired_with_temp) is True


# ---------------------------------------------------------------------------
# P0-2: thermal.py external fan-lock enforcement & MTPLX_FAN_LOCK_PATH alignment
# ---------------------------------------------------------------------------


def test_p0_2_external_fan_lock_blocks_silent_and_submax_rpm_using_daemon_env_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lock_file = tmp_path / "custom-max.lock"
    lock_file.write_text("pid=12345\n", encoding="utf-8")
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(lock_file))
    monkeypatch.delenv("MTPLX_EXTERNAL_FAN_LOCK_PATH", raising=False)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "0")

    assert thermal.has_external_fan_lock() is False

    # Hold exclusive flock in a separate open file descriptor (same contract as mtplx-fan-lock).
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert thermal.has_external_fan_lock() is True

        sent: list[Any] = []
        monkeypatch.setattr(
            thermal,
            "_daemon_socket_send",
            lambda verb: sent.append(("socket", verb)) or {"ok": True, "command": [verb]},
        )
        monkeypatch.setattr(
            thermal,
            "_run_probe",
            lambda cmd, **_kw: sent.append(("probe", cmd)) or {"ok": True, "command": cmd, "returncode": 0},
        )
        monkeypatch.setattr(
            thermal,
            "detect_thermal_control",
            lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/tf"}},
        )

        # Direct set_thermal_profile("silent") (idle watchdog / Smart step-down) is blocked!
        r_silent = thermal.set_thermal_profile("silent")
        assert r_silent["ok"] is True
        assert r_silent["preserved"] is True
        assert r_silent["external_fan_lock"] is True
        assert sent == []

        # Direct set_fan_rpm(4200) is blocked!
        r_rpm = thermal.set_fan_rpm(4200)
        assert r_rpm["ok"] is True
        assert r_rpm["preserved"] is True
        assert r_rpm["external_fan_lock"] is True
        assert r_rpm["hw_mutated"] is False
        assert sent == []

        # Asserting "performance" (max) is still permitted.
        monkeypatch.setattr(thermal, "append_thermal_control_log", lambda **_kw: True)
        r_perf = thermal.set_thermal_profile("performance")
        assert r_perf["ok"] is True
        assert sent == [("socket", "max")]
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert thermal.has_external_fan_lock() is False


# ---------------------------------------------------------------------------
# P0-3: _native_rounds() uses min(draft, verify) + draft decline reasons for MTP
# ---------------------------------------------------------------------------


def test_p0_3_native_rounds_lossless_mtp_never_reports_100pct_when_draft_non_native() -> None:
    stats = {
        "verify_calls": 100,
        "draft_native_rounds": 0,
        "draft_total_rounds": 100,
        "verify_native_rounds": 100,
        "verify_total_rounds": 100,
        "decline_counters": {"qwen4_draft_non_native": 100},
        "graphbank": {
            "compiled_verify": {
                "native_engine": {"native": 100, "fallback": {}},
            }
        },
    }
    nr = srv._native_rounds(stats)
    assert nr is not None
    assert nr["rounds"] == 100
    assert nr["native"] == 0
    assert nr["mlx"] == 100
    assert nr["native_share"] == 0.0
    assert nr["mlx_reasons"] == {"qwen4_draft_non_native": 100}

    # Rounding edge: 19,999 / 20,000 must never round up to 1.0.
    nr_high = srv._native_rounds(
        {
            "verify_calls": 20000,
            "draft_native_rounds": 19999,
            "draft_total_rounds": 20000,
            "verify_native_rounds": 20000,
            "verify_total_rounds": 20000,
            "decline_counters": {"qwen4_draft_non_native": 1},
            "graphbank": {"compiled_verify": {"native_engine": {"native": 20000, "fallback": {}}}},
        }
    )
    assert nr_high is not None
    assert nr_high["native"] == 19999
    assert nr_high["mlx"] == 1
    assert nr_high["native_share"] < 1.0

    # No double-counting overlapping verify site fallback + native_site:* decline key.
    nr_dedup = srv._native_rounds(
        {
            "verify_calls": 100,
            "draft_native_rounds": 90,
            "draft_total_rounds": 100,
            "verify_native_rounds": 98,
            "verify_total_rounds": 100,
            "decline_counters": {"native_site:recording": 2, "qwen4_draft_non_native": 10},
            "graphbank": {
                "compiled_verify": {"native_engine": {"native": 98, "fallback": {"recording": 2}}}
            },
        }
    )
    assert nr_dedup is not None
    assert nr_dedup["native"] == 90
    assert nr_dedup["mlx"] == 10
    assert nr_dedup["mlx_reasons"] == {"qwen4_draft_non_native": 10, "recording": 2}

    # Pure AR (draft_total_rounds=0) still uses verify_native.
    nr_ar = srv._native_rounds(
        {
            "verify_calls": 50,
            "draft_native_rounds": 0,
            "draft_total_rounds": 0,
            "graphbank": {"compiled_verify": {"native_engine": {"native": 50, "fallback": {}}}},
        }
    )
    assert nr_ar is not None
    assert nr_ar["native"] == 50
    assert nr_ar["native_share"] == 1.0


# ---------------------------------------------------------------------------
# P0-4: block_draft site reason preservation & score_table.py strict taxonomy
# ---------------------------------------------------------------------------


def test_p0_4_serve_loop_preserves_distinct_site_reasons_and_scorer_voids_fallbacks() -> None:
    adapter = object.__new__(sl.BlockDraftTargetAdapter)
    adapter.verify_decline_reasons = {}
    adapter.propose_decline_reasons = {}
    adapter.verify_site_lifecycle = {}
    adapter.propose_site_lifecycle = {}

    # Lifecycle transition -> block_draft_*_compiled + lifecycle evidence.
    adapter._note_site_non_native(
        SimpleNamespace(last_decline="warming"),
        None,
        fused=True,
    )
    adapter._note_site_non_native(
        SimpleNamespace(last_decline=None),
        SimpleNamespace(kind="record", reason="recording"),
        fused=True,
    )
    # Real failures -> distinct refusal / resting / state_shared / strided_inputs keys.
    adapter._note_site_non_native(
        SimpleNamespace(last_decline="resting"),
        None,
        fused=True,
    )
    adapter._note_site_non_native(
        SimpleNamespace(last_decline="refused:signature_unstable"),
        None,
        fused=False,
    )
    adapter._note_site_non_native(
        SimpleNamespace(last_decline=None),
        SimpleNamespace(kind="fallback", reason="state_shared"),
        fused=False,
    )

    assert adapter.verify_decline_reasons == {
        "block_draft_verify_compiled": 2,
        "block_draft_verify_resting": 1,
        "block_draft_verify_refused:signature_unstable": 1,
        "block_draft_verify_state_shared": 1,
    }
    assert adapter.verify_site_lifecycle == {"warming": 1, "recording": 1}
    assert adapter.propose_decline_reasons == {
        "block_draft_propose_compiled": 2,
        "block_draft_propose_resting": 1,
    }

    st = _load_score_table()

    # 1) Bare block_draft_verify_compiled at 99/100 with NO lifecycle evidence -> VOID!
    r_bare = st.parse_receipt(
        _full_receipt(decline_counters={"block_draft_verify_compiled": 1}),
        "bare.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_bare.is_void()
    assert r_bare.unexpected_declines == {"block_draft_verify_compiled": 1}

    # Distinct refused/resting keys -> VOID!
    for bad_key in ("block_draft_verify_resting", "block_draft_verify_refused:signature_unstable"):
        r_bad = st.parse_receipt(
            _full_receipt(decline_counters={bad_key: 1}),
            "bad.json",
            native_floor_pct=95.0,
            require_uncapped=True,
        )
        assert r_bad.is_void()

    # Valid bounded block_draft_verify_compiled with explicit stage lifecycle -> PASS!
    r_ok_bd = st.parse_receipt(
        _full_receipt(
            decline_counters={"block_draft_verify_compiled": 2},
            compiled_verify_admission={
                "block_drafter": {"verify_site_lifecycle": {"warming": 1, "recording": 1}}
            },
        ),
        "ok_bd.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not r_ok_bd.is_void(), r_ok_bd.void_reasons

    # 2) Unrelated verify-site lifecycle transition cannot justify qwen4_draft_non_native!
    r_unrel = st.parse_receipt(
        _full_receipt(
            decline_counters={"native_site:recording": 1, "qwen4_draft_non_native": 1},
            sites={
                "qwen4.verify": {"fallback": {"recording": 1}},
                "qwen4.draft": {"fallback": {}},
            },
        ),
        "unrel.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_unrel.is_void()
    assert r_unrel.unexpected_declines == {"qwen4_draft_non_native": 1}

    r_unrel_cv = st.parse_receipt(
        _full_receipt(
            decline_counters={"native_site:recording": 1, "qwen4_draft_non_native": 1},
            compiled_verify={"native_engine": {"fallback": {"recording": 1}}},
        ),
        "unrel_cv.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert r_unrel_cv.is_void()

    # Draft-site lifecycle transition DOES justify qwen4_draft_non_native.
    r_draft_ok = st.parse_receipt(
        _full_receipt(
            decline_counters={"native_site:recording": 1, "qwen4_draft_non_native": 1},
            sites={"qwen4.draft": {"fallback": {"recording": 1}}},
        ),
        "draft_ok.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not r_draft_ok.is_void(), r_draft_ok.void_reasons

    # 3) Mid-turn fixed_m4_short_window (finish_reason=stop, short of max_tokens, width>1) -> VOID!
    for bad_extra in (
        {"finish_reason": "stop"},
        {"tier": "ladder", "max_tokens": 1024, "output_tokens": 400},
        {"short_window_widths": [2]},
        {"short_window_is_tail": False},
    ):
        r_sw = st.parse_receipt(
            _full_receipt(decline_counters={"fixed_m4_short_window": 1}, **bad_extra),
            "sw.json",
            native_floor_pct=95.0,
            require_uncapped=False,
        )
        assert r_sw.is_void(), f"expected void for {bad_extra}"

    # Proven cap tail (finish_reason=length at max_tokens) -> PASS!
    r_sw_ok = st.parse_receipt(
        _full_receipt(
            tier="ladder",
            max_tokens=1024,
            output_tokens=1024,
            finish_reason="length",
            short_window_is_tail=True,
            decline_counters={"fixed_m4_short_window": 1},
        ),
        "sw_ok.json",
        native_floor_pct=95.0,
        require_uncapped=False,
    )
    assert not r_sw_ok.is_void(), r_sw_ok.void_reasons


# ---------------------------------------------------------------------------
# P0-5: bench prefill-ladder resolves family sampler before model load
# ---------------------------------------------------------------------------


def test_p0_5_prefill_ladder_resolves_family_sampler_before_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qwen4_ref = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    ns = build_parser().parse_args(
        ["bench", "prefill-ladder", "--model", qwen4_ref, "--contexts", "512"]
    )
    assert (ns.temperature, ns.top_p, ns.top_k) == (None, None, None)

    seen_sampler: list[tuple[float, float, int]] = []
    seen_draft: list[tuple[float, float, int]] = []
    monkeypatch.setattr(srv, "apply_memory_caps_preflight", lambda **_kw: {"ok": True})
    monkeypatch.setattr(prefill_bench, "apply_profile_env", lambda _p: {})
    monkeypatch.setattr(prefill_bench, "inspect_hardware", lambda: {})
    monkeypatch.setattr(
        prefill_bench,
        "_prompt_build_for_context",
        lambda *_a, **_kw: SimpleNamespace(token_ids=[1, 2, 3]),
    )

    import mtplx.runtime as rt_mod

    fake_rt = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda _t, **_k: [1, 2, 3]),
        model=SimpleNamespace(),
    )
    monkeypatch.setattr(rt_mod, "load", lambda *_a, **_kw: fake_rt)

    class _StopAfterCapture(RuntimeError):
        pass

    def _capture_mtpk(_rt, _ids, *, sampler, draft_sampler, **_kw):
        seen_sampler.append((sampler.temperature, sampler.top_p, sampler.top_k))
        seen_draft.append((draft_sampler.temperature, draft_sampler.top_p, draft_sampler.top_k))
        raise _StopAfterCapture()

    monkeypatch.setattr(gen, "generate_mtpk", _capture_mtpk)

    # Direct run_prefill_ladder with (None, None, None) resolves Qwen 4 (1.0, 0.95, 20) without TypeError.
    with pytest.raises(_StopAfterCapture):
        prefill_bench.run_prefill_ladder(ns)
    assert seen_sampler == [(1.0, 0.95, 20)]
    assert seen_draft == [(1.0, 0.95, 20)]

    # Explicit temperature=0.0 and draft_temperature=0.0 are preserved (not clobbered by `or`).
    seen_sampler.clear()
    seen_draft.clear()
    ns_explicit = build_parser().parse_args(
        [
            "bench",
            "prefill-ladder",
            "--model",
            qwen4_ref,
            "--contexts",
            "512",
            "--temperature",
            "0.0",
        ]
    )
    ns_explicit.draft_temperature = 0.0
    with pytest.raises(_StopAfterCapture):
        prefill_bench.run_prefill_ladder(ns_explicit)
    assert seen_sampler == [(0.0, 0.95, 20)]
    assert seen_draft == [(0.0, 0.95, 20)]

    # cmd_bench_public populates args before invoking run_prefill_ladder.
    ns_cli = build_parser().parse_args(
        ["bench", "prefill-ladder", "--model", qwen4_ref, "--dry-run"]
    )
    assert public_cmd.cmd_bench_public(ns_cli) == 0
    assert (ns_cli.temperature, ns_cli.top_p, ns_cli.top_k) == (1.0, 0.95, 20)

    # _pi_sampler_* helpers do not raise float(None).
    ns_none = argparse.Namespace(model=qwen4_ref, temperature=None, top_p=None, top_k=None)
    assert public_cmd._pi_sampler_temperature(ns_none) == 1.0
    assert public_cmd._pi_sampler_top_p(ns_none) == 0.95
    assert public_cmd._pi_sampler_top_k(ns_none) == 20


# ---------------------------------------------------------------------------
# P0-6: unmeasured prefill stays None (--), never recomputed as 0.0%
# ---------------------------------------------------------------------------


def test_p0_6_unmeasured_prefill_preserved_as_none_and_observed_zero_stays_zero() -> None:
    state = _fake_state()
    unmeasured_stats = {
        "prefill_native_steps": None,
        "prefill_total_steps": 5,
        "prefill_native_pct": None,
        "draft_native_rounds": 10,
        "draft_total_rounds": 10,
        "verify_native_rounds": 10,
        "verify_total_rounds": 10,
    }
    fields = srv._request_runtime_receipt_fields(
        stats=unmeasured_stats,
        prompt_tokens=2048,
        cached_tokens=0,
        new_prefill_tokens=2048,
        state=state,
    )
    assert fields["prefill_native_steps"] is None
    assert fields["prefill_total_steps"] == 5
    assert fields["prefill_native_pct"] is None
    assert fields["runtime_receipt"]["prefill_native_steps"] is None

    st = _load_score_table()
    pre_none, _, _, _, _ = st.compute_stage_native_pct(
        {
            "prefill_native_steps": None,
            "prefill_total_steps": 5,
            "prefill_native_pct": None,
            "runtime_receipt": {"prefill_native_steps": 0, "prefill_total_steps": 5},
        }
    )
    assert pre_none is None

    # Observed capture with 0 native steps MUST remain 0.0%.
    observed_zero = srv._request_runtime_receipt_fields(
        stats={
            "prefill_native_steps": 0,
            "prefill_total_steps": 5,
            "draft_native_rounds": 10,
            "draft_total_rounds": 10,
            "verify_native_rounds": 10,
            "verify_total_rounds": 10,
        },
        prompt_tokens=2048,
        cached_tokens=0,
        new_prefill_tokens=2048,
        state=state,
    )
    assert observed_zero["prefill_native_steps"] == 0
    assert observed_zero["prefill_native_pct"] == 0.0
    pre_zero, _, _, _, _ = st.compute_stage_native_pct(observed_zero)
    assert pre_zero == 0.0


# ---------------------------------------------------------------------------
# P1-1: atomic terminal outcome claiming in _StreamRows (chat + completions)
# ---------------------------------------------------------------------------


def test_p1_1_atomic_terminal_claim_prevents_overlapping_duplicate_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "req.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )
    state = _fake_state()
    rid = "chatcmpl-p1-1-overlap"

    # Chat open stream: error row followed by late worker completion BEFORE release.
    srv._STREAM_ROWS.open(rid)
    assert srv._record_request_metrics(
        state, {"request_id": rid, "stream_error": True, "completion_tokens": 10}
    ) is True
    assert srv._record_request_metrics(
        state,
        {"request_id": rid, "stream_error": False, "server_attempts": 1, "completion_tokens": 11},
    ) is False
    assert not log_path.exists()
    srv._release_stream_row(state, rid, {"first_visible_kind": "content"})
    rows = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["stream_error"] is True

    # Reverse order: worker completion first, error row second before release -> only 1 row.
    rev_id = "chatcmpl-p1-1-reverse"
    srv._STREAM_ROWS.open(rev_id)
    assert srv._record_request_metrics(
        state,
        {"request_id": rev_id, "stream_error": False, "server_attempts": 1, "completion_tokens": 20},
    ) is True
    assert srv._record_request_metrics(
        state,
        {"request_id": rev_id, "stream_error": True, "completion_tokens": 20},
    ) is False
    srv._release_stream_row(state, rev_id, {})
    rev_rows = [
        json.loads(l)
        for l in log_path.read_text(encoding="utf-8").splitlines()
        if json.loads(l)["request_id"] == rev_id
    ]
    assert len(rev_rows) == 1
    assert rev_rows[0]["stream_error"] is False

    # Genuine separate blank-retry attempts preserve both rows.
    retry_id = "chatcmpl-p1-1-retry"
    srv._STREAM_ROWS.open(retry_id)
    assert srv._record_request_metrics(
        state, {"request_id": retry_id, "server_attempts": 1, "completion_tokens": 0}
    ) is True
    assert srv._record_request_metrics(
        state, {"request_id": retry_id, "server_attempts": 2, "completion_tokens": 42}
    ) is True
    srv._release_stream_row(state, retry_id, {})
    retry_rows = [
        json.loads(l)
        for l in log_path.read_text(encoding="utf-8").splitlines()
        if json.loads(l)["request_id"] == retry_id
    ]
    assert [r["server_attempts"] for r in retry_rows] == [1, 2]

    # Completions endpoint (unheld, concurrent race): strictly 1 winner across threads.
    comp_id = "cmpl-p1-1-race"
    barrier = threading.Barrier(2)
    outcomes: list[bool] = []
    lock = threading.Lock()

    def _racer(is_err: bool) -> None:
        barrier.wait(timeout=2.0)
        ok = srv._record_request_metrics(
            state,
            {"request_id": comp_id, "stream_error": is_err, "completion_tokens": 5},
        )
        with lock:
            outcomes.append(ok)

    t1 = threading.Thread(target=_racer, args=(True,))
    t2 = threading.Thread(target=_racer, args=(False,))
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert sorted(outcomes) == [False, True]
    comp_rows = [
        json.loads(l)
        for l in log_path.read_text(encoding="utf-8").splitlines()
        if json.loads(l)["request_id"] == comp_id
    ]
    assert len(comp_rows) == 1


# ---------------------------------------------------------------------------
# P1-2: Overdrive resolution from fan_mode & live governor transition
# ---------------------------------------------------------------------------


def test_p1_2_overdrive_resolves_from_fan_mode_and_transitions_live_governor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_OVERDRIVE_MODE", raising=False)
    import mtplx.app_settings as app_settings_mod

    monkeypatch.setattr(app_settings_mod, "read_app_settings", lambda *_a, **_kw: None)

    mode, explicit_off = public_cmd._resolve_overdrive_mode(
        argparse.Namespace(fan_mode="overdrive", overdrive=None)
    )
    assert (mode, explicit_off) == ("max", False)

    # Daemon parser also resolves overdrive from --fan-mode overdrive.
    parsed = srv.parse_args(["--fan-mode", "overdrive"])
    assert parsed.overdrive == "max"

    # Explicit CLI --fan-mode overdrive beats stale settings.json overdrive_mode="off".
    monkeypatch.setattr(
        app_settings_mod,
        "read_app_settings",
        lambda *_a, **_kw: SimpleNamespace(raw={"overdrive_mode": "off"}, overdrive_mode="off"),
    )
    cli_ns = argparse.Namespace(fan_mode="overdrive", overdrive=None, _cli_flags={"fan_mode"})
    assert public_cmd._resolve_overdrive_mode(cli_ns) == ("max", False)

    # Live POST /v1/mtplx/thermal/fan_mode fails closed if governor stays off.
    state = _fake_state()
    state.fan_mode = "default"
    state.overdrive_mode = "off"
    state.overdrive = SimpleNamespace(mode="off", supported=False, _started=False, stop=lambda **_k: None)
    client = TestClient(srv.create_app(state))

    restores: list[str] = []
    monkeypatch.setattr(thermal, "set_thermal_profile_verified", lambda profile, **_kw: {"ok": True})
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: restores.append("auto") or {"ok": True},
    )
    monkeypatch.setattr(thermal, "fan_summary", lambda: {"ok": True})

    class _FailGov:
        def __init__(self, *, mode, pin_max_fans=False, log=None, **_kw):
            self.mode = mode
            self.reason = "unsupported_chassis"
            self._started = False

        def start(self) -> bool:
            return False

        def stop(self, **_kw) -> None:
            pass

    monkeypatch.setattr(overdrive_mod, "OverdriveGovernor", _FailGov)
    r_fail = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r_fail.status_code == 200
    assert r_fail.json()["verified"] is False
    assert state.fan_mode == "default"
    assert state.overdrive_mode == "off"
    assert restores == ["auto"]

    # Succeeds only after governor actually transitions and starts.
    class _OkGov:
        def __init__(self, *, mode, pin_max_fans=False, log=None, **_kw):
            self.mode = mode
            self.pin_max_fans = pin_max_fans
            self.supported = True
            self._started = False
            self.reason = None

        def start(self) -> bool:
            self._started = True
            return True

        def stop(self, **_kw) -> None:
            self._started = False

    monkeypatch.setattr(overdrive_mod, "OverdriveGovernor", _OkGov)
    r_ok = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["verified"] is True
    assert body["current_mode"] == "overdrive"
    assert state.overdrive.mode == "max"
    assert state.overdrive_mode == "max"
    assert state.overdrive._started is True


# ---------------------------------------------------------------------------
# P1-3: MaxSession serializes in-flight reassert with stop() & idle suspend
# ---------------------------------------------------------------------------


def test_p1_3_max_session_serializes_slow_reassert_and_suspends_on_idle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/tf"}},
    )
    monkeypatch.setattr(thermal, "_spawn_thermal_sidecar", lambda _tok=None: None)

    events: list[str] = []
    in_reassert = threading.Event()
    release_reassert = threading.Event()
    call_num = [0]

    def _slow_set(profile: str, **_kw: Any) -> dict[str, Any]:
        call_num[0] += 1
        if call_num[0] == 2:
            in_reassert.set()
            release_reassert.wait(timeout=3.0)
        events.append(f"set:{profile}")
        return {"ok": True, "profile": profile, "set_result": {"ok": True}}

    monkeypatch.setattr(thermal, "set_thermal_profile_verified", _slow_set)
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: events.append("restore:auto") or {"ok": True},
    )

    session = thermal.MaxSession(reassert_interval_s=0.01, reassert_settle_seconds=0.0)
    assert session.start() is True
    worker_thread = session._reassert_thread
    assert worker_thread is not None
    assert in_reassert.wait(timeout=2.0)

    stop_done = threading.Event()

    def _do_stop() -> None:
        session.stop()
        stop_done.set()

    stopper = threading.Thread(target=_do_stop)
    stopper.start()
    # Give stop() a moment to hit _hw_lock; restore MUST NOT have run yet!
    assert not stop_done.wait(timeout=0.05)
    assert "restore:auto" not in events
    release_reassert.set()
    stopper.join(timeout=2.0)
    assert stop_done.is_set()
    assert not worker_thread.is_alive()
    # Last command MUST be Auto, NEVER Max after Auto!
    assert events == ["set:performance", "set:performance", "restore:auto"]

    # Suspend skips reassert cleanly while target is auto.
    session.active = True
    session._reassert_stop.clear()
    session.suspend_reassert(True)
    res_skip = session.reassert_once()
    assert res_skip == {"ok": True, "skipped": True, "reason": "reassert_suspended"}
    session.active = False

    # _MaxIdleWatchdog holds max_session reference and exposes suspend helper.
    wd = public_cmd._MaxIdleWatchdog(host="127.0.0.1", port=8000, idle_seconds=60, max_session=session)
    wd._set_reassert_suspended(True)
    assert session._reassert_suspended is True
    wd._set_reassert_suspended(False)
    assert session._reassert_suspended is False


# ---------------------------------------------------------------------------
# P1-4: standalone 4-launch MoE draft head bound in compiled context too
# ---------------------------------------------------------------------------


def test_p1_4_moe_rows_draft_head_proves_and_engages_in_compiled_step_body(
    monkeypatch: pytest.MonkeyPatch,
    _cpu_and_forbid_live: Any,
) -> None:
    import mtplx.qwen4_m4_stage3 as stage3

    real_on_gpu = _cpu_and_forbid_live == mx.gpu and bool(mx.metal.is_available())
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()
    try:
        fake_mlp = SimpleNamespace(
            shared_expert=SimpleNamespace(gu_scales=mx.zeros((1,), dtype=mx.bfloat16))
        )
        layer = SimpleNamespace(mlp=fake_mlp)

        # CPU default device refuses draft-head admission cleanly.
        assert moe_rows.install_draft_layer(layer) == {
            "cut": moe_rows.DRAFT_CUT,
            "bound": False,
            "reason": "switch off or probe failed",
        }

        if real_on_gpu:
            mx.set_default_device(_cpu_and_forbid_live)
            for off_switch in ("0", f"a,-{moe_rows.DRAFT_CUT}", f"a,-{moe_rows.JOINED_CUT}"):
                launch_cuts.reset_for_tests()
                monkeypatch.setenv(launch_cuts.ENV, off_switch)
                assert moe_rows.install_draft_layer(layer) == {
                    "cut": moe_rows.DRAFT_CUT,
                    "bound": False,
                    "reason": "switch off or probe failed",
                }
            launch_cuts.reset_for_tests()
            monkeypatch.delenv(launch_cuts.ENV, raising=False)
            assert launch_cuts.serves(moe_rows.DRAFT_CUT) is True, launch_cuts.report()[
                moe_rows.DRAFT_CUT
            ]["off_reason"]

            monkeypatch.setattr(stage3, "_validate_block_contract", lambda blk, index=0: "pack")
            monkeypatch.setattr(moe_rows._shared, "geometry_of", lambda blk, layer=None: "geom")
            monkeypatch.setattr(moe_rows._shared, "_contract", lambda blk: None)
            monkeypatch.setattr(moe_rows, "_joined_reason", lambda blk: None)
            monkeypatch.setattr(moe_rows, "_joined_down_reason", lambda blk: None)
            monkeypatch.setattr(moe_rows, "_ensure_tables_ready", lambda dt=mx.bfloat16: None)
            monkeypatch.setattr(moe_rows, "_tables", lambda ctx, dt=mx.bfloat16: (None, None))
            monkeypatch.setattr(moe_rows, "_draft_case", lambda blk, seed, geom=None: None)

            compiled_seeds: list[int] = []
            monkeypatch.setattr(
                moe_rows,
                "_draft_case_compiled",
                lambda blk, seed, geom=None: compiled_seeds.append(int(seed)) or None,
            )
            rep = moe_rows.install_draft_layer(layer)
            assert rep == {"cut": moe_rows.DRAFT_CUT, "bound": True, "reason": None}
            assert compiled_seeds == [8901, 8902, 8903]
            assert getattr(layer, moe_rows._DRAFT_COMPILED_ATTR) == "joined"
            assert moe_rows.draft_engagement()["compiled_bound"] is True

            # When compiled proof fails, compiled context declines cleanly.
            monkeypatch.setattr(
                moe_rows,
                "_draft_case_compiled",
                lambda blk, seed, geom=None: "bit mismatch",
            )
            layer_fail = SimpleNamespace(mlp=fake_mlp)
            moe_rows.install_draft_layer(layer_fail)
            assert getattr(layer_fail, moe_rows._DRAFT_ATTR) == "joined"
            assert getattr(layer_fail, moe_rows._DRAFT_COMPILED_ATTR) is None
        else:
            assert launch_cuts.serves(moe_rows.DRAFT_CUT) is False
            assert launch_cuts.requested(moe_rows.DRAFT_CUT) is True
            assert launch_cuts.requested(moe_rows.JOINED_CUT) is True
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{moe_rows.DRAFT_CUT}")
            assert launch_cuts.requested(moe_rows.DRAFT_CUT) is False
            monkeypatch.delenv(launch_cuts.ENV, raising=False)
            setattr(layer, moe_rows._DRAFT_ATTR, "joined")
            setattr(layer, moe_rows._DRAFT_COMPILED_ATTR, "joined")
            layer_fail = SimpleNamespace(mlp=fake_mlp)
            setattr(layer_fail, moe_rows._DRAFT_ATTR, "joined")
            setattr(layer_fail, moe_rows._DRAFT_COMPILED_ATTR, None)

        with attention_phase("unknown"), compiled_step_body():
            assert moe_rows.draft_form(layer, 1, mx.bfloat16) == "joined"
            moe_rows.note_draft_engaged()
        assert moe_rows.draft_engagement()["compiled_engaged"] == 1

        # Outside "unknown" phase still declines.
        with attention_phase("prefill"), compiled_step_body():
            assert moe_rows.draft_form(layer, 1, mx.bfloat16) is None

        with attention_phase("unknown"), compiled_step_body():
            assert moe_rows.draft_form(layer_fail, 1, mx.bfloat16) is None
        with attention_phase("unknown"):
            assert moe_rows.draft_form(layer_fail, 1, mx.bfloat16) == "joined"

        # Calling moe_rows.forward with EAGER_PLAIN inside compiled_step_body() promotes to COMPILED.
        seen_ctx: list[str] = []

        class _StopAfterTables(RuntimeError):
            pass

        def _capture_tables(ctx: str, dt: Any = mx.bfloat16):
            seen_ctx.append(ctx)
            raise _StopAfterTables()

        monkeypatch.setattr(moe_rows, "_tables", _capture_tables)
        monkeypatch.setattr(
            moe_rows,
            "_geom_of",
            lambda _b, inject=None: SimpleNamespace(hidden=4),
        )
        x_dummy = mx.zeros((1, 1, 4), dtype=mx.bfloat16)
        with compiled_step_body():
            with pytest.raises(_StopAfterTables):
                moe_rows.forward(fake_mlp, x_dummy, x_dummy, x_dummy, launch_cuts.EAGER_PLAIN, "joined")
        assert seen_ctx == [launch_cuts.COMPILED]
    finally:
        mx.set_default_device(mx.cpu)
        launch_cuts.reset_for_tests()
        moe_rows.reset_state()


# ---------------------------------------------------------------------------
# P1-5: greedy adaptive depth carries real confidence without extra GPU sync
# ---------------------------------------------------------------------------


def test_p1_5_greedy_draft_metrics_carry_real_confidence() -> None:
    peaked = mx.array([-10.0, 8.0, 1.0, -5.0, -8.0], dtype=mx.float32)
    flat = mx.array([0.2, 0.1, 0.0, -0.1, -0.2], dtype=mx.float32)

    tok_p = draft_prog_mod._device_greedy_pick(peaked, ids_mx=None, ascending=True)
    loc_p, val_p, prob_p = draft_prog_mod._device_topk_support(peaked, top_k=5, temperature=1.0)
    loc_f, val_f, prob_f = draft_prog_mod._device_topk_support(flat, top_k=5, temperature=1.0)
    mx.eval(tok_p, loc_p, val_p, prob_p, loc_f, val_f, prob_f)

    assert int(tok_p.item()) == 1

    # Verify Qwen4DraftProgram.run_chain(..., include_confidence=True) unpacks real raw_support.
    prog = object.__new__(draft_prog_mod.Qwen4DraftProgram)
    prog.depth = 1
    prog._mode = "greedy"
    seen_modes: list[str] = []

    def _fake_exec(*_a, mode, **_kw):
        seen_modes.append(mode)
        if mode == "greedy_metrics":
            return (
                [
                    tok_p,
                    loc_p.reshape(1, 5),
                    val_p.reshape(1, 5),
                    prob_p.reshape(1, 5),
                    mx.zeros((1, 1, 4), dtype=mx.float32),
                ],
                0,
                0,
                True,
            )
        return ([tok_p, mx.zeros((1, 1, 4), dtype=mx.float32)], 0, 0, True)

    prog._execute_graph = _fake_exec  # type: ignore[method-assign]
    res_plain = prog.run_chain(mx.zeros((1, 1, 4)), 0, [])
    assert res_plain is not None and res_plain.raw_support is None
    res_conf = prog.run_chain(mx.zeros((1, 1, 4)), 0, [], include_confidence=True)
    assert res_conf is not None and res_conf.raw_support is not None
    assert seen_modes == ["greedy", "greedy_metrics"]

    m_peaked = gen._greedy_chain_draft_metrics(res_conf, 0)
    res_flat = SimpleNamespace(
        raw_support=(
            np.asarray(loc_f.reshape(1, 5)),
            np.asarray(val_f.reshape(1, 5)),
            np.asarray(prob_f.reshape(1, 5)),
        )
    )
    m_flat = gen._greedy_chain_draft_metrics(res_flat, 0)
    assert m_peaked["top1_prob_topk"] > 0.99
    assert m_peaked["top2_margin"] == pytest.approx(7.0, abs=1e-3)
    assert m_flat["top1_prob_topk"] < 0.30
    assert m_flat["top2_margin"] == pytest.approx(0.1, abs=1e-3)


# ---------------------------------------------------------------------------
# P1-6: pt=2560 warmup checks native round receipt with bounded budget
# ---------------------------------------------------------------------------


def test_p1_6_warmup_pt2560_checks_native_receipt_and_marks_incomplete() -> None:
    # Case 1: attempt 1 returns 0 native rounds, attempt 2 seals (native=3).
    calls_1: list[tuple[int, int]] = []

    def _seal_on_second(budget: int, seed: int) -> dict[str, Any]:
        calls_1.append((budget, seed))
        native = 0 if seed == 0 else 3
        return {
            "tok_s": 100.0,
            "stats": {
                "verify_calls": 4,
                "verify_native_rounds": native,
                "verify_total_rounds": 4,
                "graphbank": {"compiled_verify": {"native_engine": {"native": native}}},
            },
        }

    _, sealed, cnt, attempts = srv._run_sealed_warmup(_seal_on_second, context_tokens=2560)
    assert calls_1 == [(16, 0), (24, 1)]
    assert (sealed, cnt, attempts) == (True, 3, 2)

    # Case 2: both attempts return 0 native (e.g. early EOS) -> bounded stop, sealed=False.
    calls_2: list[tuple[int, int]] = []

    def _never_seals(budget: int, seed: int) -> dict[str, Any]:
        calls_2.append((budget, seed))
        return {
            "tok_s": 40.0,
            "stats": {
                "verify_calls": 1,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 0}}},
            },
        }

    _, sealed2, cnt2, attempts2 = srv._run_sealed_warmup(_never_seals, context_tokens=2560)
    assert calls_2 == [(16, 0), (24, 1)]
    assert (sealed2, cnt2, attempts2) == (False, 0, 2)

    # Case 3: engine disabled -> stops after 1 attempt.
    calls_3: list[int] = []

    def _disabled(budget: int, _seed: int) -> dict[str, Any]:
        calls_3.append(budget)
        return {
            "tok_s": 40.0,
            "stats": {
                "verify_calls": 2,
                "graphbank": {"compiled_verify": {"native_engine": {"native": 0, "mode": "0"}}},
            },
        }

    _, sealed3, _, attempts3 = srv._run_sealed_warmup(_disabled, context_tokens=2560)
    assert calls_3 == [16]
    assert (sealed3, attempts3) == (False, 1)


# ---------------------------------------------------------------------------
# P1-7: per-request prefill_routes delta & partial row counter isolation
# ---------------------------------------------------------------------------


def test_p1_7_cancellation_does_not_steal_gdn_calls_or_inherit_verify_widths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mtplx.kernels.gdn_recurrence_wide as wide_mod

    log_path = tmp_path / "req.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )
    counter = {"calls": 0, "checks": 0, "check_failures": 0, "fallbacks": 0, "unchecked_calls": 0}
    monkeypatch.setattr(wide_mod, "stats", lambda: dict(counter))

    state = _fake_state()
    # Request A starts prefill and bumps process counter 0 -> 24.
    counter["calls"] = 24
    # Queued cancellation B fires mid-prefill: MUST get 0 calls and NOT steal A's 24.
    srv._record_request_metrics(state, {"request_id": "cancel-B", "request_cancelled": True})
    # Request A finishes with its exact per-request delta in stats["prefill_routes"].
    env_a = srv._metrics_envelope(
        stats={
            "generated_tokens": 10,
            "decode_elapsed_s": 0.1,
            "prefill_routes": {
                "gdn_wide_recurrence": {
                    "calls": 24,
                    "checks": 1,
                    "check_failures": 0,
                    "fallbacks": 0,
                    "unchecked_calls": 23,
                }
            },
        },
        prompt_tokens=1024,
        completion_tokens=10,
        request_elapsed_s=0.2,
        token_times=[1.0, 1.1],
        request_started_s=0.9,
        lock_wait_time_s=0.0,
        session_id="s1",
        session_cache_hit=False,
        cache_miss_reason=None,
        session_restore_mode="cold",
        mtp_depth=2,
        generation_limits={},
        state=state,
    )
    env_a["request_id"] = "gen-A"
    srv._record_request_metrics(state, env_a)

    rows = {
        json.loads(l)["request_id"]: json.loads(l)
        for l in log_path.read_text(encoding="utf-8").splitlines()
    }
    assert rows["cancel-B"]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 0
    assert rows["gen-A"]["prefill_routes"]["gdn_wide_recurrence"]["calls"] == 24

    # Partial S-Mode cancellation before prefill must NOT inherit previous {"4": 420}.
    state.compute_mode = ComputeMode.SMODE_STANDARD
    state.runtime.block_drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8))
    state._last_block_draft_width_counts = {"4": 420}
    state._last_block_draft_active_width = 4
    state.flight = FlightRecorder(None)

    fields_empty = srv._partial_stream_engine_fields(
        state, response_id="cancel-before-prefill", request_observability={}
    )
    assert "verify_width_counts" not in fields_empty
    assert fields_empty["smode_runtime"]["last_verify_width_counts"] == {}

    # Current-request live flight counters ARE preserved.
    state.flight._records["cancel-mid-decode"] = SimpleNamespace(
        live_depth={"verify_width_counts": {"8": 5}}
    )
    fields_live = srv._partial_stream_engine_fields(
        state, response_id="cancel-mid-decode", request_observability={}
    )
    assert fields_live["verify_width_counts"] == {"8": 5}
    assert fields_live["block_draft_width"] == 8


# ---------------------------------------------------------------------------
# P1-8: unfused verify_time_s labeled verify_unsplit when fused_round_time_s==0
# ---------------------------------------------------------------------------


def test_p1_8_round_phases_ms_labels_unfused_verify_as_verify_unsplit() -> None:
    phases = srv._round_phases_ms(
        {
            "executed_speculation_mode": "block-drafter",
            "verify_calls": 100,
            "draft_time_s": 0.2,
            "verify_time_s": 0.6,
            "verify_forward_time_s": 0.0,
            "verify_eval_time_s": 0.0,
            "fused_round_time_s": 0.0,
        },
        decode_elapsed_s=0.82,
    )
    assert phases is not None
    assert "fused_round" not in phases
    assert phases["verify_unsplit"] == 6.0
    assert phases["draft"] == 2.0
    assert phases["unattributed"] == pytest.approx(0.2, abs=0.001)


# ---------------------------------------------------------------------------
# P1-9: --require-release-companion gate for unsupported_family exception
# ---------------------------------------------------------------------------


def test_p1_9_score_table_require_release_companion(tmp_path: Path) -> None:
    st = _load_score_table()
    q4_rows = [
        _full_receipt(run_id="q4-v3", role="prior_v3", decode_tok_s=155.0, wall_s=115.0),
        _full_receipt(
            run_id="q4-cand",
            role="candidate",
            prior_main="unsupported_family",
            decode_tok_s=185.0,
            wall_s=95.0,
        ),
    ]
    solo_path = tmp_path / "solo.json"
    solo_path.write_text(json.dumps(q4_rows), encoding="utf-8")

    # Bare --strict enforces the Qwen 3.6 v2.13.3 release companion automatically.
    out_fail = tmp_path / "fail.json"
    rc_fail = st.main(
        [
            "--raw-dir",
            str(solo_path),
            "--out",
            str(tmp_path / "b.md"),
            "--json-out",
            str(out_fail),
            "--strict",
        ]
    )
    assert rc_fail == 1
    q4_cand = next(
        r for r in json.loads(out_fail.read_text(encoding="utf-8"))["rows"] if r["run_id"] == "q4-cand"
    )
    assert "missing_release_companion_baseline" in q4_cand["void_reasons"]

    # Explicit single-family dev opt-out passes --strict.
    assert (
        st.main(
            [
                "--raw-dir",
                str(solo_path),
                "--out",
                str(tmp_path / "a.md"),
                "--strict",
                "--allow-no-release-companion",
            ]
        )
        == 0
    )

    # Orphan prior_main without paired candidate still fails.
    orphan_path = tmp_path / "orphan.json"
    orphan_path.write_text(
        json.dumps(
            q4_rows
            + [
                _full_receipt(
                    run_id="q36-main-v2.13.3",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    release_tag="v2.13.3",
                    role="prior_main",
                    decode_tok_s=240.0,
                    wall_s=80.0,
                )
            ]
        ),
        encoding="utf-8",
    )
    assert (
        st.main(
            [
                "--raw-dir",
                str(orphan_path),
                "--out",
                str(tmp_path / "c.md"),
                "--strict",
            ]
        )
        == 1
    )

    # Unrelated family (Gemma) companion on v2.13.3 still fails --strict.
    gemma_path = tmp_path / "gemma.json"
    gemma_path.write_text(
        json.dumps(
            q4_rows
            + [
                _full_receipt(
                    run_id="gemma-main",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    release_tag="v2.13.3",
                    role="prior_main",
                    decode_tok_s=240.0,
                    wall_s=80.0,
                ),
                _full_receipt(
                    run_id="gemma-v3",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    role="prior_v3",
                    decode_tok_s=245.0,
                    wall_s=78.0,
                ),
                _full_receipt(
                    run_id="gemma-cand",
                    group="gemma4-27b|lossless|product",
                    model="gemma4-27b",
                    role="candidate",
                    decode_tok_s=255.0,
                    wall_s=75.0,
                ),
            ]
        ),
        encoding="utf-8",
    )
    assert (
        st.main(
            [
                "--raw-dir",
                str(gemma_path),
                "--out",
                str(tmp_path / "g.md"),
                "--strict",
            ]
        )
        == 1
    )

    # Full companion comparison pair (qwen3.6 v2.13.3 prior_main + prior_v3 + candidate) passes.
    pair_path = tmp_path / "pair.json"
    pair_path.write_text(
        json.dumps(
            q4_rows
            + [
                _full_receipt(
                    run_id="q36-main",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    release_tag="v2.13.3",
                    role="prior_main",
                    decode_tok_s=240.0,
                    wall_s=80.0,
                ),
                _full_receipt(
                    run_id="q36-v3",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    role="prior_v3",
                    decode_tok_s=245.0,
                    wall_s=78.0,
                ),
                _full_receipt(
                    run_id="q36-cand",
                    group="qwen3.6-35b|lossless|product",
                    model="qwen3.6-35b",
                    role="candidate",
                    decode_tok_s=255.0,
                    wall_s=75.0,
                ),
            ]
        ),
        encoding="utf-8",
    )
    assert (
        st.main(
            [
                "--raw-dir",
                str(pair_path),
                "--out",
                str(tmp_path / "d.md"),
                "--strict",
            ]
        )
        == 0
    )


# ---------------------------------------------------------------------------
# P1-10: tuning sampler honors MTPLX_THERMALFORGE_FORBID_LIVE=1
# ---------------------------------------------------------------------------


def test_p1_10_tuning_sampler_respects_forbid_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")

    def _forbid_run(cmd: Any, *a: Any, **kw: Any) -> Any:
        raise AssertionError(f"subprocess.run called under FORBID_LIVE: {cmd!r}")

    monkeypatch.setattr(subprocess, "run", _forbid_run)
    monkeypatch.setattr(public_cmd.subprocess, "run", _forbid_run)

    tf_res = public_cmd._sample_thermalforge_status()
    assert tf_res["forbidden"] is True
    assert "FORBID_LIVE" in tf_res["error"]

    pm_res = public_cmd._sample_powermetrics_once()
    assert pm_res["forbidden"] is True
    assert "FORBID_LIVE" in pm_res["error"]

    sampler = public_cmd._TuneTelemetrySampler(enabled=True)
    sampler.start()
    time.sleep(0.05)
    summary = sampler.stop()
    assert summary["sample_count"] >= 1


# ---------------------------------------------------------------------------
# P2-1: public /v1/mtplx/settings uses adaptive_policy wire key (portable)
# ---------------------------------------------------------------------------


def test_p2_1_settings_endpoint_uses_adaptive_policy_wire_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fields = srv.MTPLXSettingsUpdate.model_fields
    assert "adaptive_policy" in fields
    assert "adaptive_depth" not in fields

    state = _fake_state()
    state.args.reasoning_effort = "high"
    state.args.adaptive_policy = "none"
    real_backend = srv._backend_descriptor(state)

    class _BackendProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(real_backend, name)

        def supports(self, cap: str) -> bool:
            if cap == "native_adaptive_depth_policy":
                return True
            return bool(real_backend.supports(cap))

    monkeypatch.setattr(srv, "_backend_descriptor", lambda _st: _BackendProxy())
    client = TestClient(srv.create_app(state))

    resp = client.post("/v1/mtplx/settings", json={"adaptive_policy": "expected_value"})
    assert resp.status_code == 200, resp.text
    assert state.args.adaptive_policy == "expected_value"
    assert state.args.reasoning_effort == "high"
    cur = client.get("/v1/mtplx/settings").json()
    assert cur["adaptive_policy"] == "expected_value"
    assert cur["reasoning_effort"] == "high"
