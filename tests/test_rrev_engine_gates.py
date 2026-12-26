# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for FIX-1 (R-REV-3 / R-REV-1 engine, graphbank,
telemetry, and release-gate findings).

Zero GPU execution, zero model loads, zero live thermalforge calls, zero skips.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from mtplx import graphbank as gb
from mtplx.engine import contracts, runtime as engine_runtime, sites
from mtplx.engine.site import ReplaySite

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_safetensors(
    path: pathlib.Path,
    header_entries: dict[str, dict],
    payload: bytes,
) -> None:
    hdr = json.dumps(header_entries, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + payload)


# ---------------------------------------------------------------------------
# 1. P0 graphbank.py: early-gather short-prompt bucket preservation
# ---------------------------------------------------------------------------


class _StubQsaEntry:
    def __init__(
        self,
        *,
        offset: int,
        capacity: int,
        capacity_bucket: int,
        indexer_budget: int = 2048,
        rows_gather_min_context: int = 512,
        fixed_rows_gather: bool = True,
        dense_bucket: int = 1024,
    ) -> None:
        from mtplx.models.qwen4_exp import _qsa_stock_rows_gather_kv

        self._offset = offset
        self.capacity = capacity
        self.dense_capacity = capacity
        self.capacity_bucket = capacity_bucket
        self.dense_bucket = dense_bucket
        self.indexer_budget = indexer_budget
        self.rows_gather_min_context = rows_gather_min_context
        self.fixed_rows_gather = fixed_rows_gather
        self.rows_gather_enabled = True
        self.rows_gather_kv_m4 = _qsa_stock_rows_gather_kv

    def size(self) -> int:
        return self._offset

    def growth_rows(self, needed: int, *, bucket: int | None = None) -> int:
        eff = self.capacity_bucket if bucket is None else int(bucket)
        if eff > 0:
            return ((needed + eff - 1) // eff) * eff
        return ((needed + 255) // 256) * 256

    def growth_bytes(self, rows: int) -> tuple[int, int]:
        return (rows * 1024, max(0, rows - self.capacity) * 1024)

    def ensure_capacity(self, needed: int) -> bool:
        if needed <= self.capacity:
            self.dense_capacity = max(self.dense_capacity, needed)
            return False
        self.capacity = self.growth_rows(needed)
        self.dense_capacity = max(self.dense_capacity, needed)
        return True

    def activate_rows_gather(self, logical_end: int) -> bool:
        if self.fixed_rows_gather or int(logical_end) < self.rows_gather_min_context:
            return False
        self.fixed_rows_gather = True
        return True


class _WeakRuntime:
    def __init__(self) -> None:
        self.qwen4_fixed_m4_compiled_verify = True


def _make_bank_for_install(plan: gb.FixedM4CapacityPlan, entry: _StubQsaEntry) -> gb.CompiledVerifyBank:
    bank = gb.CompiledVerifyBank.__new__(gb.CompiledVerifyBank)
    bank.qsa_kv_int8 = False
    bank.runtime = _WeakRuntime()
    bank.strict_no_fallback = True
    bank.parity = False
    bank.parity2 = False
    bank.capacity_plan = plan
    bank.fixed_m4_capacity_bucket = plan.bucket
    bank.max_verify_len = 4
    bank.growth_reserve_tokens = plan.reserve_tokens
    bank.request_max_tokens = None
    bank.speculative_headroom = 0
    bank._rope_delta = None
    bank._rope_delta_value = None
    bank._spec = ((0, gb.VERIFY_SPEC_KIND_QSA, 5),)
    bank._extra_capture_layout = ()
    bank._build_fixed_m4_aux = None
    bank._prepare_compiled_aux = lambda *a, **kw: ()
    bank._program_hosts = {}
    bank._held_state_refs = []
    bank._shadow = None
    bank._shadow_signature = None
    bank._native_site = None
    bank._native_base = None
    bank._commit_site = None
    bank._commit_base = None
    bank.stats = {
        "fixed_m4_capacity_transitions": 0,
        "fixed_m4_route_transitions": 0,
    }
    bank._adopt_rope_delta = lambda _d: None
    bank._fallback_reason = lambda *_a, **_kw: None
    bank._resolve_bucket = lambda *_a, **_kw: 0
    bank._ensure_shadow = lambda _c: None
    bank._clear_shadow_leaf_refs = lambda: None
    bank._verify_key = lambda *a, **kw: ("k",)
    bank._verify_program = lambda *a, **kw: (lambda *x: x)
    bank.flush_deferred_gdn = lambda _c: None
    return bank


def test_short_prompt_early_gather_preserves_requested_bucket_past_indexer_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTPLX_QSA_GATHER", "1")
    monkeypatch.setenv("MTPLX_QSA_GATHER_MIN_CONTEXT", "512")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_CAPACITY_BUCKET", "8192")
    monkeypatch.delenv("MTPLX_QSA_SCORE_TILE_ROWS", raising=False)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setitem(gb._FIXED_M4_LANE, "retired", None)
    monkeypatch.setitem(gb._FIXED_M4_LANE, "proven", True)
    monkeypatch.setitem(gb._FIXED_M4_COPY_WINDOWS, "retired", None)

    plan = gb.FixedM4CapacityPlan(reserve_tokens=1024, bucket=8192, indexer_budget=2048)
    # Admission prices offset=1020 already on rows-gather (< 2048 indexer_budget).
    priced = plan.rows(1020, ratio=4, kv_step=256)
    assert priced == 2048
    # Active bucket is 0 for early-gather adoption/prefill parity, while requested_bucket is saved.
    assert plan.bucket == 0
    assert plan.requested_bucket == 8192

    entry = _StubQsaEntry(
        offset=1020,
        capacity=2048,
        capacity_bucket=0,
        indexer_budget=2048,
        rows_gather_min_context=512,
        fixed_rows_gather=True,
    )
    bank = _make_bank_for_install(plan, entry)
    cache = [entry]
    bank.install_fixed_m4(cache, prompt_ids=list(range(1020)), hidden_variant=None)

    assert bank._fixed_m4_dispatch["capacity_bucket"] == 0
    assert bank._fixed_m4_dispatch["planned_capacity_bucket"] == 8192
    assert plan.bucket == 0
    assert plan.requested_bucket == 8192
    # Below 2048, copy windows stay unbucketed.
    assert bank.fixed_m4_copy_window_refusal(4) == "capacity_not_bucketed"

    # Crossing logical_start=2048 (base_offset=1020, committed_count=1028) restores 8192
    # BEFORE growth, so capacity rounds up to 8192 and copy windows are admitted.
    bank.reserve_fixed_m4_window(cache, committed_count=1028, window_tokens=4)
    assert entry.capacity_bucket == 8192
    assert entry.capacity == 8192
    assert bank._fixed_m4_dispatch["capacity_bucket"] == 8192
    assert plan.bucket == 8192
    assert bank.fixed_m4_copy_window_refusal(4) is None


def test_short_prompt_early_gather_respects_memory_admission_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTPLX_QSA_GATHER", "1")
    monkeypatch.setenv("MTPLX_QSA_GATHER_MIN_CONTEXT", "512")
    monkeypatch.delenv("MTPLX_QSA_SCORE_TILE_ROWS", raising=False)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")

    # Case A: admission rejected bucket above indexer_budget -> stays 0 permanently.
    plan_rej = gb.FixedM4CapacityPlan(reserve_tokens=1024, bucket=8192, indexer_budget=2048)
    assert plan_rej.rows(4096, ratio=4, kv_step=256) == 8192
    plan_rej.bucket = 0  # memory admission rejected bucket
    assert plan_rej.requested_bucket == 0
    e_rej = _StubQsaEntry(offset=4096, capacity=5120, capacity_bucket=0, fixed_rows_gather=True)
    b_rej = _make_bank_for_install(plan_rej, e_rej)
    b_rej.install_fixed_m4([e_rej], prompt_ids=list(range(4096)), hidden_variant=None)
    assert b_rej._fixed_m4_dispatch["planned_capacity_bucket"] == 0

    # Case B: early gather restored at 2048, then growth admission denies 8192 but accepts step.
    bills: list[int] = []

    def admit(need: int) -> bool:
        bills.append(need)
        return need < 8192 * 1024

    plan_tight = gb.FixedM4CapacityPlan(
        reserve_tokens=1024, bucket=8192, indexer_budget=2048, admit_growth=admit
    )
    assert plan_tight.rows(1020, ratio=4, kv_step=256) == 2048
    e_tight = _StubQsaEntry(offset=1020, capacity=2048, capacity_bucket=0, fixed_rows_gather=True)
    b_tight = _make_bank_for_install(plan_tight, e_tight)
    b_tight.install_fixed_m4([e_tight], prompt_ids=list(range(1020)), hidden_variant=None)
    b_tight.reserve_fixed_m4_window([e_tight], committed_count=1028, window_tokens=4)
    assert bills[0] == 8192 * 1024
    assert e_tight.capacity_bucket == 0
    assert b_tight._fixed_m4_dispatch["capacity_bucket"] == 0
    assert b_tight._fixed_m4_dispatch["planned_capacity_bucket"] == 0
    assert plan_tight.bucket == 0
    assert plan_tight.requested_bucket == 0


# ---------------------------------------------------------------------------
# 2, 3, 4, 6. Native C++/ObjC++ source contracts
# ---------------------------------------------------------------------------


def test_native_executor_persistent_selector_uses_concrete_instance() -> None:
    src = (REPO_ROOT / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    m = re.search(
        r"bool supports_persistent_kernel_optimization\(\)\s*\{(.*?)\n\}",
        src,
        flags=re.DOTALL,
    )
    assert m is not None
    body = m.group(1)
    code_lines = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("//"))
    assert "instancesRespondToSelector:" not in code_lines
    assert "@autoreleasepool" in code_lines
    assert "[[MTLComputePipelineDescriptor alloc] init]" in code_lines
    assert "respondsToSelector:sel" in code_lines


def test_native_kernels_matches_custom_kernel_prefix_and_no_silent_retry() -> None:
    src = (REPO_ROOT / "native" / "engine" / "kernels.mm").read_text(encoding="utf-8")
    assert '"mtplx_moe_persistent_m27_"' in src
    assert '"custom_kernel_mtplx_moe_persistent_m27_"' in src

    for fn_name in ("hook_with_function(", "hook_with_function_options("):
        start = src.index(fn_name)
        end = src.index("\n}\n", start)
        body = src[start:end]
        assert "if (pso == nil)" in body
        assert "*error = desc_err;" in body
        assert "return nil;" in body


def test_native_executor_spin_lead_is_atomic_and_snapshotted() -> None:
    hdr = (REPO_ROOT / "native" / "engine" / "executor.h").read_text(encoding="utf-8")
    mm = (REPO_ROOT / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    assert "std::atomic<uint64_t> spin_lead_ns_{0};" in hdr
    assert "spin_lead_ns_.store(" in hdr
    assert "spin_lead_ns_.load(std::memory_order_relaxed)" in hdr

    m = re.search(
        r"bool Engine::wait_flight\((.*?)\)\s*\{(.*?)\n\}",
        mm,
        flags=re.DOTALL,
    )
    assert m is not None
    body = m.group(2)
    assert body.count("spin_lead_ns_") == 1
    assert "const uint64_t spin_lead_ns = spin_lead_ns_.load(std::memory_order_relaxed);" in body


def test_native_output_buffer_pool_checks_requested_bytes_and_reclaims_idle() -> None:
    src = (REPO_ROOT / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    start = src.index("struct Engine::OutputBufferPool")
    end = src.index("void recycle(", start)
    body = src[start:end]
    assert "pop_bucket_locked(cached_alloc_bytes" in body
    assert "pop_bucket_locked(requested_bytes" in body
    assert "drain(/*stop_accepting=*/false)" in body

    rt_start = src.index("bool Engine::reserve_temp(")
    rt_end = src.index("\n}\n", rt_start)
    assert "output_pool_->drain(/*stop_accepting=*/false)" in src[rt_start:rt_end]


# ---------------------------------------------------------------------------
# 5. Fast step_round patient deadline & cancellation
# ---------------------------------------------------------------------------


def test_step_round_preserves_patient_deadline_and_cancellation() -> None:
    hdr = (REPO_ROOT / "native" / "engine" / "executor.h").read_text(encoding="utf-8")
    mm = (REPO_ROOT / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    assert "kPatientStepWaitFloorNs = 30'000'000'000ull" in hdr
    assert "step_options.patient_default_floor = true;" in mm
    # One rule: a watched run and a run the next one follows wait for a busy GPU equally long
    # (tests/test_nemochonk_draft_round.py holds the GPU for more than two seconds).
    assert "patient && wait_floor_ns_ == kDefaultWaitFloorNs" in mm
    assert "const uint64_t bound = wait_bound(program, options.patient_default_floor);" in mm
    assert "next.flight.bound = wait_bound(*program, true);" in mm

    probs_f32 = np.array([0.75, 0.25], dtype=np.float32)
    pkt_arr = np.array(
        [1, 0, 42, 99, 77, *probs_f32.view(np.int32).tolist()],
        dtype=np.int32,
    )
    com_arr = np.array([2, 3], dtype=np.uint32)

    class _FakeNative:
        def __init__(self, collect_seq):
            self.step_calls = 0
            self.submit_calls = 0
            self.give_up_calls = 0
            self._collect_seq = list(collect_seq)

        def step_round(self, *args):
            self.step_calls += 1
            return ("", [pkt_arr, com_arr], (1, 0, [42, 99], [0.75, 0.25]), (2, 3))

        def submit(self, *args):
            self.submit_calls += 1
            return ""

        def collect(self, timeout_ms):
            return self._collect_seq.pop(0)

        def give_up(self):
            self.give_up_calls += 1

    def _make_engine(native):
        eng = engine_runtime.Engine.__new__(engine_runtime.Engine)
        eng._native = native
        eng.dispatch = "concurrent"
        eng.barriers = "recorded"
        eng.split = 0
        eng._split_explicit = False
        eng.min_run = 4
        eng.encode_early = False
        eng._lose_at = 0
        eng._finished = 0
        eng._beat_at = float("inf")
        eng._flight_program = None
        return eng

    prog = SimpleNamespace(native="p", clobbered_inputs=(0,))

    # Default path: single C++ crossing.
    nat1 = _FakeNative([])
    eng1 = _make_engine(nat1)
    outs, reason, pkt, com = eng1.step_round(prog, [], packet_output=0, rows=3, commit_output=1)
    assert reason == "" and len(outs) == 2
    assert nat1.step_calls == 1 and nat1.submit_calls == 0
    assert pkt == (1, 0, [42, 99], [0.75, 0.25])
    assert com == (2, 3)

    # Pre-cancelled should_stop: refuses cleanly without committing.
    nat2 = _FakeNative([])
    eng2 = _make_engine(nat2)
    outs, reason, pkt, com = eng2.step_round(prog, [], should_stop=lambda: True)
    assert outs is None and reason == "stopped" and pkt is None and com is None
    assert nat2.step_calls == 0 and nat2.submit_calls == 0

    # Custom limit_ms (e.g. 60s) or slow 3s completion routes through run_patient & decodes packet.
    nat3 = _FakeNative([("pending", []), ("", [pkt_arr, com_arr])])
    eng3 = _make_engine(nat3)
    outs, reason, pkt, com = eng3.step_round(
        prog, [], packet_output=0, rows=3, commit_output=1, slice_ms=100, limit_ms=60_000
    )
    assert reason == "" and nat3.submit_calls == 1 and nat3.step_calls == 0
    assert pkt[0] == 1 and pkt[1] == 0 and pkt[2] == [42, 99]
    assert pkt[3] == pytest.approx([0.75, 0.25])
    assert com == (2, 3)

    # Mid-flight cancellation gives up and raises ReplayLost.
    checks = iter([False, True])
    nat4 = _FakeNative([("pending", [])])
    eng4 = _make_engine(nat4)
    with pytest.raises(engine_runtime.ReplayLost, match="stopped"):
        eng4.step_round(prog, [], slice_ms=50, limit_ms=30_000, should_stop=lambda: next(checks))
    assert nat4.give_up_calls == 1


def test_native_rounds_keep_mlx_memory_on_the_gpu(monkeypatch) -> None:
    """After 2.5 s without an MLX command macOS unwires the weights, and the next agent to leave waited 190 ms."""
    import mlx.core as mx

    now, sent = [100.0], []
    monkeypatch.setattr(engine_runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(mx, "async_eval", lambda *arrays: sent.append(now[0]))
    eng = engine_runtime.Engine.__new__(engine_runtime.Engine)
    vars(eng).update(
        _native=SimpleNamespace(run=lambda *a: ("", []), batch_mtp_step=lambda *a: ("", {}, {}, 0, ())),
        dispatch="concurrent", barriers="recorded", split=0, _split_explicit=False, min_run=4,
        copy_inline=False, encode_early=False, _lose_at=0, _finished=0, _beat_at=101.0,
    )
    prog = SimpleNamespace(native="p", clobbered_inputs=())
    for step in range(120):  # 4.8 s of rounds
        now[0] += 0.04
        eng.try_run(prog, []) if step % 2 else eng.batch_mtp_step(prog, prog)
    assert len(sent) == 4 and max(b - a for a, b in zip(sent, sent[1:])) < 1.1


# ---------------------------------------------------------------------------
# 7. mtplx/engine/sites.py: duplicate live site name aggregation
# ---------------------------------------------------------------------------


def test_process_report_aggregates_duplicate_live_site_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "0")
    s1 = ReplaySite("qwen4.verify")
    s2 = ReplaySite("qwen4.verify")
    s_draft = ReplaySite("qwen4.draft")

    s1.counters["calls"] = 10
    s1.counters["native"] = 8
    s1.counters["native_calls"] = 8
    s1.counters["eager_calls"] = 2
    s1.counters["fallback"]["state_shared"] = 2
    s1.counters["programs_built"] = 1
    s1.counters["gpu_ns"] = 8 * 2_000_000  # 2.0 ms/run

    s2.counters["calls"] = 10
    s2.counters["native"] = 10
    s2.counters["native_calls"] = 10
    s2.counters["fallback"]["state_shared"] = 1
    s2.counters["fallback"]["strided_inputs"] = 1
    s2.counters["programs_built"] = 3
    s2.counters["gpu_ns"] = 10 * 4_000_000  # 4.0 ms/run

    s_draft.counters["calls"] = 20
    s_draft.counters["native"] = 15
    s_draft.counters["native_calls"] = 15

    ws: weakref.WeakSet[ReplaySite] = weakref.WeakSet([s1, s2, s_draft])
    monkeypatch.setattr(sites, "SITES", ws)

    rep = sites.process_report()
    ver = rep["sites"]["qwen4.verify"]
    assert ver["owners"] == 2
    assert ver["calls"] == 20
    assert ver["native"] == 18
    assert ver["native_calls"] == 18
    assert ver["eager_calls"] == 2
    assert ver["programs_built"] == 4
    assert ver["native_share"] == pytest.approx(0.9)
    assert ver["fallback"] == {"state_shared": 3, "strided_inputs": 1}
    assert ver["gpu_ms_per_run"] == pytest.approx((8 * 2.0 + 10 * 4.0) / 18.0, abs=1e-3)
    assert "owners" not in rep["sites"]["qwen4.draft"]

    assert rep["verify_native_rounds"] == 18
    assert rep["verify_total_rounds"] == 20
    assert rep["verify_native_pct"] == pytest.approx(90.0)
    assert rep["draft_native_pct"] == pytest.approx(75.0)
    assert rep["native_round_pct"] == pytest.approx(75.0)
    assert rep["decline_counters"] == {"state_shared": 3, "strided_inputs": 1}

    # Registered draft site with 0 calls alongside active verify -> native_round_pct is None.
    s_draft_empty = ReplaySite("qwen4.draft")
    monkeypatch.setattr(sites, "SITES", weakref.WeakSet([s2, s_draft_empty]))
    rep_missing_draft = sites.process_report()
    assert rep_missing_draft["verify_native_pct"] == pytest.approx(100.0)
    assert rep_missing_draft["draft_native_pct"] is None
    assert rep_missing_draft["native_round_pct"] is None


def test_health_counts_the_rounds_of_answers_not_those_of_warm_ups(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine learns its steps in rehearsals. The app showed those as the user's fallbacks: 202 of
    them and 91 percent native, when the answers had 8 in 1,700 rounds."""

    from mtplx import rehearsal
    from mtplx.server import openai as server

    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "0")
    draft, verify = ReplaySite("qwen4.draft"), ReplaySite("qwen4.verify")
    monkeypatch.setattr(sites, "SITES", weakref.WeakSet([draft, verify]))
    monkeypatch.setattr(sites, "_REHEARSED", sites._Rehearsed())

    def rounds(native: int, recording: int, *of: ReplaySite) -> None:
        for site in of:
            for key, n in (("calls", native + recording), ("native", native), ("native_calls", native),
                           ("compiled_calls", recording)):
                site.counters[key] += n
            if recording:
                site.counters["fallback"]["recording"] = site.counters["fallback"].get("recording", 0) + recording

    def answers() -> tuple:
        report = sites.process_report()
        health = server._compute_stage_native_metrics(report)
        assert health["decline_counters"] == report["decline_counters"]
        assert health["draft_native_pct"] == pytest.approx(report["draft_native_pct"])
        return (health["native_rounds"], health["total_rounds"], health["native_round_pct"],
                health["decline_counters"])

    def body(state, prompt_ids, *, request_observability=None):
        rounds(4, 6, draft, verify)
        assert answers()[1] == (0 if request_observability else 10)  # while it runs too
        yield from ()
        return {}

    monkeypatch.setattr(server, "_run_generation_steps", body)
    with rehearsal.rehearsing():
        late = ReplaySite("qwen4.verify")  # a step the first rehearsal builds
        sites.SITES.add(late)
        rounds(1, 20, late)
        server._run_generation(None, [], request_observability={"warmup": True})
    server._run_generation(None, [], request_observability={"warmup": True})  # a lane without rehearsals
    assert answers() == (0, 0, None, {})

    server._run_generation(None, [])
    rounds(90, 0, draft, verify)
    assert answers() == (94, 100, pytest.approx(94.0), {"recording": 12})
    with rehearsal.rehearsing():
        rounds(5, 5, draft, late)
        assert answers()[:2] == (94, 100)
    assert answers()[:2] == (94, 100)

    # Nothing is lost: each step still says all it ran.
    raw = sites.process_report()["sites"]
    assert (raw["qwen4.draft"]["calls"], raw["qwen4.draft"]["fallback"]) == (130, {"recording": 23})
    assert (raw["qwen4.verify"]["calls"], raw["qwen4.verify"]["fallback"]) == (151, {"recording": 43})


# ---------------------------------------------------------------------------
# 8. mtplx/engine/contracts.py: MTP native_round_pct & 192B ABI round-trip
# ---------------------------------------------------------------------------


def test_contracts_speculative_missing_draft_is_none_and_abi_preserves_round_pct() -> None:
    assert ctypes.sizeof(contracts.RuntimeReceiptABI) == 192

    assert (
        contracts.compute_native_round_pct(
            verify_native_rounds=10, verify_total_rounds=10, require_draft=True
        )
        is None
    )
    assert contracts.compute_native_round_pct(
        verify_native_rounds=10, verify_total_rounds=10, require_draft=False
    ) == pytest.approx(100.0)

    # MTP / speculative mode with verify > 0 and draft == 0 -> None (never 100.0).
    for spec_mode in ("mtp", "block-drafter", "auto"):
        r_spec = contracts.RuntimeReceipt(
            engine_active=True,
            verify_native_rounds=12,
            verify_total_rounds=12,
            smode_runtime={"speculation_active": spec_mode},
        )
        assert r_spec.verify_native_pct == pytest.approx(100.0)
        assert r_spec.draft_native_pct is None
        assert r_spec.native_round_pct is None
        assert r_spec.to_dict()["native_round_pct"] is None

    # Explicit pure AR keeps verify_native_pct.
    r_ar = contracts.RuntimeReceipt(
        engine_active=True,
        verify_native_rounds=9,
        verify_total_rounds=10,
        smode_runtime={"speculation_active": "off"},
    )
    assert r_ar.native_round_pct == pytest.approx(90.0)

    # 192B ABI round-trip preserves finite aggregate native_round_pct.
    r_both = contracts.RuntimeReceipt(
        engine_active=True,
        total_rounds=20,
        native_rounds=14,
        draft_native_rounds=14,
        draft_total_rounds=20,
        verify_native_rounds=20,
        verify_total_rounds=20,
        smode_runtime={"speculation_active": "mtp"},
    )
    assert r_both.native_round_pct == pytest.approx(70.0)
    abi = r_both.to_abi()
    restored = contracts.RuntimeReceipt.from_abi(abi)
    assert restored.native_round_pct == pytest.approx(70.0, abs=1e-4)
    assert restored.to_dict()["native_round_pct"] == pytest.approx(70.0, abs=1e-4)
    assert float(restored.to_abi().native_round_pct) == pytest.approx(70.0, abs=1e-4)

    # NaN, negative, and >100 sentinels map to None.
    for sentinel in (float("nan"), -1.0, float("inf"), 101.0):
        abi_bad = r_both.to_abi()
        abi_bad.native_round_pct = sentinel
        assert contracts.RuntimeReceipt.from_abi(abi_bad).native_round_pct is None


# ---------------------------------------------------------------------------
# 9. scripts/kld_gate.py
# ---------------------------------------------------------------------------


def test_kld_gate_anti_self_kl_under_python_O_and_logits_path_check(tmp_path: pathlib.Path) -> None:
    arr = np.array([[1.0, 2.5, -0.5, 0.2]] * 16, dtype=np.float32)
    f_a = tmp_path / "a.npz"
    f_link = tmp_path / "link.npz"
    np.savez(f_a, logits=arr)
    f_link.symlink_to(f_a)

    # Under python -O (assert stripped!), self-KL still fails closed, even with
    # distinct --ref / --cand checkpoint labels!
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(REPO_ROOT / "scripts" / "kld_gate.py"),
            "--ref",
            str(tmp_path / "ckpt_ref"),
            "--cand",
            str(tmp_path / "ckpt_cand"),
            "--logits-ref",
            str(f_a),
            "--logits-cand",
            str(f_link),
            "--min-tokens",
            "16",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert any("logits_ref and logits_cand resolve to the same path" in f for f in payload["failures"])


def test_kld_gate_requires_tokens_class_a_exact_bytes_and_chunked_parity(
    tmp_path: pathlib.Path,
) -> None:
    kld = _load_script("kld_gate")

    # Missing tokens_evaluated when min_tokens=8192 MUST fail.
    v_missing_tok = kld.evaluate_gate(
        ref_path="/a",
        cand_path="/b",
        mean_kl=0.0005,
        top1_match_pct=99.5,
        non_finite_count=0,
        tokens_evaluated=None,
        min_tokens=8192,
    )
    assert v_missing_tok["passed"] is False
    assert any("missing_tokens_evaluated" in f for f in v_missing_tok["failures"])

    # Class A rejects constant +8.0 logit shift even though KL==0 and top1==100%.
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(31, 64)).astype(np.float32)
    shifted = ref + np.float32(8.0)
    p_ref = tmp_path / "ref.npz"
    p_same = tmp_path / "same.npz"
    p_shift = tmp_path / "shift.npz"
    p_f16 = tmp_path / "f16.npz"
    p_neg0_ref = tmp_path / "neg0_ref.npy"
    p_neg0_cand = tmp_path / "neg0_cand.npy"
    np.savez(p_ref, logits=ref)
    np.savez(p_same, logits=ref.copy())
    np.savez(p_shift, logits=shifted)
    np.savez(p_f16, logits=ref.astype(np.float16))
    np.save(p_neg0_ref, np.zeros((4, 8), dtype=np.float32))
    np.save(p_neg0_cand, np.full((4, 8), -0.0, dtype=np.float32))

    rc_shift = kld.main(
        ["--exactness-class", "A", "--logits-ref", str(p_ref), "--logits-cand", str(p_shift), "--min-tokens", "16"]
    )
    assert rc_shift == 1

    rc_f16 = kld.main(
        ["--exactness-class", "A", "--logits-ref", str(p_ref), "--logits-cand", str(p_f16), "--min-tokens", "16"]
    )
    assert rc_f16 == 1

    rc_neg0 = kld.main(
        ["--exactness-class", "A", "--logits-ref", str(p_neg0_ref), "--logits-cand", str(p_neg0_cand), "--min-tokens", "4"]
    )
    assert rc_neg0 == 1

    rc_same = kld.main(
        ["--exactness-class", "A", "--logits-ref", str(p_ref), "--logits-cand", str(p_same), "--min-tokens", "16"]
    )
    assert rc_same == 0

    # JSON report claiming Class A without exact_bytes_match fails closed.
    v_a_missing = kld.evaluate_gate(
        ref_path="/a",
        cand_path="/b",
        mean_kl=0.0,
        top1_match_pct=100.0,
        non_finite_count=0,
        tokens_evaluated=8192,
        exactness_class="A",
    )
    assert v_a_missing["passed"] is False
    assert "class_a_missing_exact_bytes_match" in v_a_missing["failures"]

    # Chunked KL (chunk_tokens=5) matches full-batch (chunk_tokens=1024) and float64 reference.
    cand_noisy = (ref + rng.normal(scale=0.05, size=ref.shape)).astype(np.float32)
    p_noisy = tmp_path / "noisy.npz"
    np.savez(p_noisy, logits=cand_noisy)
    small = kld._compute_from_npz(p_ref, p_noisy, chunk_tokens=5)
    big = kld._compute_from_npz(p_ref, p_noisy, chunk_tokens=1024)
    assert small["mean_kl"] == pytest.approx(big["mean_kl"], abs=1e-7)
    assert small["top1_match_pct"] == pytest.approx(big["top1_match_pct"], abs=1e-9)
    assert small["tokens_evaluated"] == 31


# ---------------------------------------------------------------------------
# 10. scripts/score_table.py
# ---------------------------------------------------------------------------


def _base_receipt(**overrides):
    rec = {
        "run_id": "cand-1",
        "group": "qwen4-35b|lossless|product",
        "engine": "mtplx",
        "role": "candidate",
        "model": "qwen4-35b",
        "mode": "lossless",
        "tier": "product",
        "interleaved": True,
        "thermal_pressure": "nominal->nominal",
        "die_temp_c": 65.0,
        "draft_native_rounds": 100,
        "draft_total_rounds": 100,
        "verify_native_rounds": 100,
        "verify_total_rounds": 100,
        "decode_tok_s": 150.0,
        "wall_s": 100.0,
        "output_tokens": 2000,
    }
    rec.update(overrides)
    return rec


def test_score_table_uncapped_zero_rounds_dual_baselines_and_wall_gate(
    tmp_path: pathlib.Path,
) -> None:
    st = _load_script("score_table")

    # 1. --require-uncapped rejects ANY finite max_tokens on PRODUCT rows (even 1024).
    row_1024 = st.parse_receipt(
        _base_receipt(max_tokens=1024),
        "r.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert row_1024.is_void()
    assert any("capped_max_tokens_1024" in r for r in row_1024.void_reasons)

    row_uncapped = st.parse_receipt(
        _base_receipt(max_tokens=None),
        "r.json",
        native_floor_pct=95.0,
        require_uncapped=True,
    )
    assert not row_uncapped.is_void()

    # 2. total_rounds == 0 resolves to null BEFORE consulting claimed verify_native_pct=100.
    _, dft, ver, rnd, errs = st.compute_stage_native_pct(
        {"total_rounds": 0, "verify_native_pct": 100.0, "native_round_pct": 100.0}
    )
    assert dft is None and ver is None and rnd is None
    assert "invalid_verify_native_pct_100_at_zero_rounds" in errs
    assert "invalid_native_round_pct_100_at_zero_rounds" in errs

    # 3. Speculative mode requires both draft and verify denominators.
    _, dft_s, ver_s, rnd_s, errs_s = st.compute_stage_native_pct(
        {
            "smode_runtime": {"speculation_active": "mtp"},
            "draft_native_rounds": 0,
            "draft_total_rounds": 0,
            "verify_native_rounds": 50,
            "verify_total_rounds": 50,
            "native_round_pct": 100.0,
        }
    )
    assert dft_s is None and ver_s == pytest.approx(100.0) and rnd_s is None
    assert "invalid_verify_only_native_round_pct_in_speculative_mode" in errs_s

    # Pure AR mode allows verify-only.
    _, _, ver_ar, rnd_ar, errs_ar = st.compute_stage_native_pct(
        {
            "smode_runtime": {"speculation_active": "off"},
            "draft_total_rounds": 0,
            "verify_native_rounds": 45,
            "verify_total_rounds": 50,
        }
    )
    assert ver_ar == pytest.approx(90.0) and rnd_ar == pytest.approx(90.0) and not errs_ar

    # 4. Dual baselines: prior_main listed FIRST (+10%) must NOT shadow -25% vs prior_v3!
    p_dual = tmp_path / "dual.json"
    p_dual.write_text(
        json.dumps(
            [
                _base_receipt(run_id="main-base", role="prior_main", decode_tok_s=100.0, wall_s=110.0),
                _base_receipt(run_id="v3-base", role="prior_v3", decode_tok_s=146.6667, wall_s=100.0),
                _base_receipt(run_id="cand", role="candidate", decode_tok_s=110.0, wall_s=100.0),
            ]
        ),
        encoding="utf-8",
    )
    j_dual = tmp_path / "dual_summary.json"
    rc_dual = st.main(["--raw-dir", str(p_dual), "--out", str(tmp_path / "dual.md"), "--json-out", str(j_dual), "--strict"])
    assert rc_dual == 1
    summary = json.loads(j_dual.read_text(encoding="utf-8"))
    cand_row = next(r for r in summary["rows"] if r["run_id"] == "cand")
    # vs prior_main: decode +10.0%, wall (110->100) +9.09% -> gated min is +9.09%
    assert cand_row["prior_main_delta_pct"] == pytest.approx(100.0 / 11.0, abs=0.1)
    assert cand_row["prior_v3_delta_pct"] == pytest.approx(-25.0, abs=0.1)
    assert cand_row["prior_delta_pct"] == pytest.approx(-25.0, abs=0.1)
    assert "HALT(<-20%)" in cand_row["status"]

    # 5. PRODUCT wall-clock time gated independently from decode tok/s.
    p_wall = tmp_path / "wall.json"
    p_wall.write_text(
        json.dumps(
            [
                _base_receipt(run_id="v3-base", role="prior_v3", decode_tok_s=140.0, wall_s=100.0),
                _base_receipt(run_id="cand-slow-wall", role="candidate", decode_tok_s=151.2, wall_s=125.0),
            ]
        ),
        encoding="utf-8",
    )
    j_wall = tmp_path / "wall_summary.json"
    rc_wall = st.main(["--raw-dir", str(p_wall), "--out", str(tmp_path / "wall.md"), "--json-out", str(j_wall), "--strict"])
    assert rc_wall == 1
    wall_sum = json.loads(j_wall.read_text(encoding="utf-8"))
    c_wall = next(r for r in wall_sum["rows"] if r["run_id"] == "cand-slow-wall")
    assert c_wall["prior_wall_delta_pct"] == pytest.approx(-25.0, abs=0.05)
    assert c_wall["prior_delta_pct"] == pytest.approx(-25.0, abs=0.05)
    assert "HALT(<-20%)" in c_wall["status"]


# ---------------------------------------------------------------------------
# 11. scripts/lint_hf_pack.py
# ---------------------------------------------------------------------------


def test_lint_hf_pack_validates_tensor_byte_spans_and_serving_vision(
    tmp_path: pathlib.Path,
) -> None:
    lhp = _load_script("lint_hf_pack")

    # 1. Reject 0-byte payload tensor and mismatched byte span.
    bad_zero = tmp_path / "bad_zero"
    bad_zero.mkdir()
    _write_safetensors(
        bad_zero / "model.safetensors",
        {"vision_tower.w": {"dtype": "BF16", "shape": [0, 8], "data_offsets": [0, 0]}},
        b"",
    )
    _, errs_zero = lhp.scan_pack_vision_tensors(bad_zero)
    assert any("empty 0-byte payload tensor" in e for e in errs_zero)

    bad_span = tmp_path / "bad_span"
    bad_span.mkdir()
    _write_safetensors(
        bad_span / "model.safetensors",
        {"vision_tower.w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 16]}},
        b"\x00" * 64,
    )
    _, errs_span = lhp.scan_pack_vision_tensors(bad_span)
    assert any("data_offsets span 16 != expected 32" in e for e in errs_span)

    # 2. Non-vision model_type inkling_2_mini MUST fail if mtplx_runtime.json stamps supports_vision: true
    #    even when stray vision_tower.* tensors and vision_config exist.
    ink_legacy = tmp_path / "inkling_2_mini_pack"
    ink_legacy.mkdir()
    (ink_legacy / "config.json").write_text(
        json.dumps({"model_type": "inkling_2_mini", "vision_config": {"depth": 1}}),
        encoding="utf-8",
    )
    (ink_legacy / "mtplx_runtime.json").write_text(
        json.dumps({"supports_vision": True}), encoding="utf-8"
    )
    _write_safetensors(
        ink_legacy / "model.safetensors",
        {"vision_tower.w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        b"\x00" * 8,
    )
    res_legacy = lhp.lint_pack(ink_legacy, expected_vision_tensors=1, skip_readme=True)
    assert res_legacy["passed"] is False
    assert any("supports_vision_true_for_non_vision_serving_model" in e for e in res_legacy["errors"])

    # 3. Incomplete inkling2_loop vision_config fails supports_vision: true.
    ink_bad = tmp_path / "inkling2_bad"
    ink_bad.mkdir()
    (ink_bad / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "vision_config": {"model_type": "inkling2_vision"}}),
        encoding="utf-8",
    )
    (ink_bad / "mtplx_runtime.json").write_text(
        json.dumps({"supports_vision": True}), encoding="utf-8"
    )
    _write_safetensors(
        ink_bad / "model.safetensors",
        {"model.visual.w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        b"\x00" * 8,
    )
    res_ink_bad = lhp.lint_pack(ink_bad, expected_vision_tensors=1, skip_readme=True)
    assert res_ink_bad["passed"] is False
    assert any("incomplete_inkling_vision_config" in e for e in res_ink_bad["errors"])

    # 4. Valid qwen4_moe pack with matching byte spans passes supports_vision: true and fails false.
    q4_ok = tmp_path / "qwen4_ok"
    q4_ok.mkdir()
    (q4_ok / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "vision_config": {"depth": 27}}),
        encoding="utf-8",
    )
    (q4_ok / "mtplx_runtime.json").write_text(
        json.dumps({"supports_vision": True}), encoding="utf-8"
    )
    _write_safetensors(
        q4_ok / "model.safetensors",
        {"model.visual.patch_embed.weight": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}},
        b"\x00" * 16,
    )
    res_q4 = lhp.lint_pack(q4_ok, expected_vision_tensors=1, skip_readme=True)
    assert res_q4["passed"] is True, res_q4["errors"]
    assert res_q4["details"]["serving_vision_capable"] is True

    (q4_ok / "mtplx_runtime.json").write_text(
        json.dumps({"supports_vision": False}), encoding="utf-8"
    )
    res_q4_false = lhp.lint_pack(q4_ok, expected_vision_tensors=1, skip_readme=True)
    assert res_q4_false["passed"] is False
    assert "supports_vision_false_despite_vision_tower" in res_q4_false["errors"]

    # 5. Gemma 4 missing embed_vision.* fails supports_vision: true.
    g4_partial = tmp_path / "gemma4_partial"
    g4_partial.mkdir()
    (g4_partial / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "vision_config": {"model_type": "gemma4_vision"}}),
        encoding="utf-8",
    )
    (g4_partial / "mtplx_runtime.json").write_text(
        json.dumps({"supports_vision": True}), encoding="utf-8"
    )
    _write_safetensors(
        g4_partial / "model.safetensors",
        {"vision_tower.w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        b"\x00" * 8,
    )
    res_g4 = lhp.lint_pack(g4_partial, expected_vision_tensors=1, skip_readme=True)
    assert res_g4["passed"] is False
    assert any("incomplete_gemma4_vision_prefixes" in e for e in res_g4["errors"])


def test_lint_hf_pack_counts_every_picture_tensor_of_mistral_5_nano(tmp_path: pathlib.Path) -> None:
    from mtplx.vision_graft import expected_nemochonk_vision_keys

    lhp = _load_script("lint_hf_pack")
    config = {"model_type": "nemochonk", "vision_config": {"num_hidden_layers": 30}}
    keys = sorted(expected_nemochonk_vision_keys(config))
    pack = tmp_path / "Mistral-5-Nano-MTPLX-Bare-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def lint(present: list[str]) -> dict:
        header = {
            key: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [8 * at, 8 * at + 8]}
            for at, key in enumerate(present)
        }
        _write_safetensors(pack / "model.safetensors", header, b"\x00" * 8 * len(present))
        return lhp.lint_pack(pack, skip_readme=True)

    assert lint(keys)["errors"] == []
    # The projector is part of the tower: a pack without it cannot read a picture.
    without = [key for key in keys if not key.startswith("vision_language_adapter.")]
    assert lint(without)["errors"] == ["vision_tensor_count_mismatch: found 274, expected 276"]


# ---------------------------------------------------------------------------
# 12. scripts/check_ci_integrity.py
# ---------------------------------------------------------------------------


def test_ci_integrity_checks_thermalforge_guard_per_function_not_per_file(
    tmp_path: pathlib.Path,
) -> None:
    ci = _load_script("check_ci_integrity")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "conftest.py").write_text(
        'import os\nos.environ.setdefault("MTPLX_THERMALFORGE_FORBID_LIVE", "1")\n',
        encoding="utf-8",
    )

    # Sibling test uses monkeypatch, another test calls live thermalforge -> MUST FAIL!
    (tests_dir / "test_mixed.py").write_text(
        "\n".join(
            [
                "import subprocess",
                "from unittest import mock",
                "",
                "def test_has_monkeypatch(monkeypatch):",
                '    monkeypatch.setenv("FOO", "1")',
                "",
                "def test_live_sibling():",
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_unrelated_monkeypatch(monkeypatch):",
                '    monkeypatch.setenv("BAR", "2")',
                "    subprocess.run([",
                '        "thermalforge",',
                '        "auto",',
                "    ])",
                "",
                "def test_patch_after_call(monkeypatch):",
                '    subprocess.run(["thermalforge", "max"])',
                '    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)',
                "",
                "def test_properly_monkeypatched(monkeypatch):",
                '    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                '@mock.patch("subprocess.run")',
                "def test_properly_decorated(_m):",
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_properly_with_patched():",
                '    with mock.patch("subprocess.run"):',
                '        subprocess.run(["thermalforge", "max"])',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    swift_dir = tmp_path / "apps" / "MTPLXApp" / "Tests"
    swift_dir.mkdir(parents=True)
    (swift_dir / "MixedTests.swift").write_text(
        "\n".join(
            [
                "func testGuarded() {",
                '    let _ = "MTPLX_THERMALFORGE_FORBID_LIVE"',
                "}",
                "func testUnguarded() {",
                '    proc.executableURL = URL(fileURLWithPath: "/usr/local/bin/thermalforge")',
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = ci.check_live_thermalforge_in_tests(tmp_path)
    assert res["passed"] is False
    assert res["count"] == 4, res["hits"]
    hit_lines = "\n".join(res["hits"])
    assert "test_mixed.py:8:" in hit_lines
    assert "test_mixed.py:12:" in hit_lines
    assert "test_mixed.py:18:" in hit_lines
    assert "MixedTests.swift:5:" in hit_lines


# ---------------------------------------------------------------------------
# R3-FIX-1 (R2-REV-3) targeted regression tests
# ---------------------------------------------------------------------------


def test_r3_p1_contracts_unified_default_speculation_mode() -> None:
    # Default lossless RuntimeReceipt serializes speculation_active="mtp";
    # verify-only (draft_total=0) must return None (never 100.0).
    r_default = contracts.RuntimeReceipt(
        engine_active=True,
        verify_native_rounds=10,
        verify_total_rounds=10,
    )
    assert r_default.verify_native_pct == pytest.approx(100.0)
    assert r_default.draft_native_pct is None
    assert r_default.native_round_pct is None
    d = r_default.to_dict()
    assert d["smode_runtime"]["speculation_active"] == "mtp"
    assert d["native_round_pct"] is None
    assert math.isnan(float(r_default.to_abi().native_round_pct))

    # Zero native verify with zero draft total also stays None consistently.
    r_zero_v = contracts.RuntimeReceipt(
        engine_active=True,
        verify_native_rounds=0,
        verify_total_rounds=10,
    )
    assert r_zero_v.native_round_pct is None
    assert (
        contracts.compute_native_round_pct(
            verify_native_rounds=0, verify_total_rounds=10, require_draft=True
        )
        is None
    )

    # S-Mode default ("auto") also requires draft observations.
    r_smode = contracts.RuntimeReceipt(
        engine_active=True,
        compute_mode=contracts.ComputeMode.SMODE_STANDARD,
        verify_native_rounds=8,
        verify_total_rounds=8,
    )
    assert r_smode.to_dict()["smode_runtime"]["speculation_active"] == "auto"
    assert r_smode.native_round_pct is None

    # Explicit non-speculative AR still reports verify_native_pct.
    r_ar = contracts.RuntimeReceipt(
        engine_active=True,
        verify_native_rounds=9,
        verify_total_rounds=10,
        smode_runtime={"speculation_active": "off"},
    )
    assert r_ar.native_round_pct == pytest.approx(90.0)


def test_r3_p1_qwen4_round_program_forwards_should_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import qwen4_round_program as qrp

    monkeypatch.setattr(engine_runtime, "fast_step_enabled", lambda: True)
    monkeypatch.setattr(engine_runtime, "mode", lambda: "1")
    monkeypatch.setattr(qrp.sites_qwen4, "ensure_spin_lead", lambda _eng: None)

    seen_kwargs: dict[str, object] = {}

    class _SpyEngine:
        def layout_key(self, _inputs):
            return "lay"

        def step_round(self, program, inputs, **kwargs):
            seen_kwargs.update(kwargs)
            return ([1], "", None, None)

        def last_run(self):
            return {}

    entry = SimpleNamespace(state="live", program="prog", native_runs=0, calls=0, cut_dispatches={})
    site = SimpleNamespace(
        _open=None,
        _declined=False,
        _engine=_SpyEngine(),
        _entries={(("g",), (0, "lay")): entry},
        _shadow_every=0,
        counters={
            "calls": 0,
            "native": 0,
            "native_calls": 0,
            "launches": 0,
            "command_buffers": 0,
            "encode_ns": 0,
            "gpu_ns": 0,
            "cpu_ns": 0,
            "inputs_grown": 0,
            "inputs_grown_bytes": 0,
            "native_wall_s": 0.0,
        },
    )
    stop_cb = lambda: False  # noqa: E731
    outs = qrp._try_fast_step(
        site,
        ("g",),
        [],
        extra_refs=1,
        should_stop=stop_cb,
        started=0.0,
    )
    assert outs == [1]
    assert seen_kwargs["should_stop"] is stop_cb


def test_r3_p1_native_reserve_temp_catches_throw_and_drains_once() -> None:
    src = (REPO_ROOT / "native" / "engine" / "executor.mm").read_text(encoding="utf-8")
    rt_start = src.index("bool Engine::reserve_temp(")
    rt_end = src.index("\n}\n", rt_start)
    body = src[rt_start:rt_end]
    assert "try {" in body
    assert "catch (...)" in body
    assert "output_pool_->drain(/*stop_accepting=*/false)" in body
    assert "drained_output_pool" in body
    assert "throw;" in body
    assert "slot.buffer.ptr() == nullptr" in body


def test_r3_p1_kld_gate_raw_logits_ignore_cli_overrides(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kld = _load_script("kld_gate")
    rng = np.random.default_rng(123)
    ref = rng.normal(size=(16, 32)).astype(np.float32)
    shifted = ref + np.float32(4.0)
    p_ref = tmp_path / "ref16.npy"
    p_same = tmp_path / "same16.npy"
    p_shift = tmp_path / "shift16.npy"
    np.save(p_ref, ref)
    np.save(p_same, ref.copy())
    np.save(p_shift, shifted)

    # --exact-bytes-match cannot bypass real byte mismatch when raw files are passed.
    rc_shift = kld.main(
        [
            "--exactness-class",
            "A",
            "--logits-ref",
            str(p_ref),
            "--logits-cand",
            str(p_shift),
            "--exact-bytes-match",
            "--min-tokens",
            "16",
            "--json",
        ]
    )
    out_shift = json.loads(capsys.readouterr().out)
    assert rc_shift == 1
    assert out_shift["checks"]["exact_bytes_match"] is False
    assert "class_a_logit_bytes_mismatch" in out_shift["failures"]

    # --tokens cannot inflate row count past actual file rows (16 -> 8192).
    rc_up = kld.main(
        [
            "--logits-ref",
            str(p_ref),
            "--logits-cand",
            str(p_same),
            "--tokens",
            "8192",
            "--min-tokens",
            "8192",
            "--json",
        ]
    )
    out_up = json.loads(capsys.readouterr().out)
    assert rc_up == 1
    assert out_up["checks"]["tokens_evaluated"] == 16
    assert any("insufficient_tokens: 16 < 8192" in f for f in out_up["failures"])

    # --tokens cannot override actual row count downward either (16 -> 4).
    rc_down = kld.main(
        [
            "--logits-ref",
            str(p_ref),
            "--logits-cand",
            str(p_same),
            "--tokens",
            "4",
            "--min-tokens",
            "16",
            "--json",
        ]
    )
    out_down = json.loads(capsys.readouterr().out)
    assert rc_down == 0
    assert out_down["checks"]["tokens_evaluated"] == 16


def test_r3_p1_score_table_abi_aggregate_product_wall_and_dual_baselines(
    tmp_path: pathlib.Path,
) -> None:
    st = _load_script("score_table")

    # 1) Valid finite 192B ABI aggregate (70%) must fail 95% floor under --strict --require-uncapped.
    r_70 = contracts.RuntimeReceipt(
        engine_active=True,
        total_rounds=20,
        native_rounds=14,
        draft_native_rounds=14,
        draft_total_rounds=20,
        verify_native_rounds=20,
        verify_total_rounds=20,
        smode_runtime={"speculation_active": "mtp"},
    )
    abi_dict = contracts.RuntimeReceipt.from_abi(r_70.to_abi()).to_dict()
    assert abi_dict["draft_total_rounds"] == 0 and abi_dict["verify_total_rounds"] == 0
    assert abi_dict["native_round_pct"] == pytest.approx(70.0, abs=1e-3)
    abi_rec = {
        "run_id": "abi-70",
        "group": "qwen4-35b|lossless|product",
        "engine": "mtplx",
        "role": "candidate",
        "model": "qwen4-35b",
        "mode": "lossless",
        "tier": "product",
        "thermal_pressure": "nominal->nominal",
        "wall_s": 100.0,
        "output_tokens": 2000,
        "decode_tok_s": 150.0,
        "runtime_receipt": abi_dict,
    }
    p_abi = tmp_path / "abi.json"
    j_abi = tmp_path / "abi_sum.json"
    p_abi.write_text(json.dumps([abi_rec]), encoding="utf-8")
    rc_abi = st.main(
        [
            "--raw-dir",
            str(p_abi),
            "--out",
            str(tmp_path / "abi.md"),
            "--json-out",
            str(j_abi),
            "--strict",
            "--require-uncapped",
        ]
    )
    assert rc_abi == 1
    abi_row = json.loads(j_abi.read_text(encoding="utf-8"))["rows"][0]
    assert abi_row["native_round_pct"] == pytest.approx(70.0, abs=1e-3)
    assert any("silent_fallback_native_round_pct_70.00_below_95.0" in v for v in abi_row["void_reasons"])

    # 2) PRODUCT rows must require true task wall time (never substitute decode_elapsed_s).
    prod_decode_only = _base_receipt(run_id="prod-no-wall", decode_elapsed_s=40.0)
    prod_decode_only.pop("wall_s")
    row_prod = st.parse_receipt(
        prod_decode_only, "p.json", native_floor_pct=95.0, require_uncapped=True
    )
    assert row_prod.wall_s is None
    assert "missing_product_wall_time" in row_prod.void_reasons

    ladder_decode_only = _base_receipt(run_id="ladder-ok", tier="ladder", decode_elapsed_s=40.0)
    ladder_decode_only.pop("wall_s")
    row_ladder = st.parse_receipt(
        ladder_decode_only, "l.json", native_floor_pct=95.0, require_uncapped=False
    )
    assert row_ladder.wall_s == pytest.approx(40.0)
    assert not row_ladder.is_void()

    # 3) --strict flags missing dual baseline when baseline rows are supplied.
    p_one = tmp_path / "one_base.json"
    j_one = tmp_path / "one_sum.json"
    p_one.write_text(
        json.dumps(
            [
                _base_receipt(run_id="main-only", role="prior_main", decode_tok_s=100.0, wall_s=110.0),
                _base_receipt(run_id="cand-fast", role="candidate", decode_tok_s=120.0, wall_s=90.0),
            ]
        ),
        encoding="utf-8",
    )
    rc_one = st.main(
        ["--raw-dir", str(p_one), "--out", str(tmp_path / "one.md"), "--json-out", str(j_one), "--strict"]
    )
    assert rc_one == 1
    c_one = next(r for r in json.loads(j_one.read_text(encoding="utf-8"))["rows"] if r["run_id"] == "cand-fast")
    assert "missing_prior_v3_baseline" in c_one["void_reasons"]
    assert "missing_prior_v3_baseline" in c_one["warnings"]

    # Standalone MTPLX candidate missing both baselines fails --strict (R3-C) and warns without --strict.
    p_solo = tmp_path / "solo.json"
    j_solo = tmp_path / "solo.json.out"
    p_solo.write_text(json.dumps([_base_receipt(run_id="solo-cand")]), encoding="utf-8")
    assert st.main(["--raw-dir", str(p_solo), "--out", str(tmp_path / "solo.md")]) == 0
    assert (
        st.main(
            ["--raw-dir", str(p_solo), "--out", str(tmp_path / "solo_strict.md"), "--json-out", str(j_solo), "--strict"]
        )
        == 1
    )
    c_solo = next(r for r in json.loads(j_solo.read_text(encoding="utf-8"))["rows"] if r["run_id"] == "solo-cand")
    assert "missing_prior_main_baseline" in c_solo["void_reasons"]
    assert "missing_prior_v3_baseline" in c_solo["void_reasons"]


def test_r3_p1_lint_hf_pack_rejects_overlapping_data_offsets(tmp_path: pathlib.Path) -> None:
    lhp = _load_script("lint_hf_pack")

    # Partial overlap: [0, 16) and [8, 24)
    p_overlap = tmp_path / "overlap"
    p_overlap.mkdir()
    _write_safetensors(
        p_overlap / "model.safetensors",
        {
            "vision_tower.a": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]},
            "vision_tower.b": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [8, 24]},
        },
        b"\x00" * 24,
    )
    _, errs = lhp.scan_pack_vision_tensors(p_overlap)
    assert any("overlapping data_offsets" in e for e in errs)

    # Aliased identical range: [0, 16) and [0, 16)
    p_alias = tmp_path / "alias"
    p_alias.mkdir()
    _write_safetensors(
        p_alias / "model.safetensors",
        {
            "vision_tower.a": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]},
            "vision_tower.b": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]},
        },
        b"\x00" * 16,
    )
    _, errs_alias = lhp.scan_pack_vision_tensors(p_alias)
    assert any("overlapping data_offsets" in e for e in errs_alias)

    # Disjoint contiguous ranges: [0, 16) and [16, 32) -> pass
    p_ok = tmp_path / "contiguous"
    p_ok.mkdir()
    _write_safetensors(
        p_ok / "model.safetensors",
        {
            "vision_tower.a": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]},
            "vision_tower.b": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [16, 32]},
        },
        b"\x00" * 32,
    )
    _, errs_ok = lhp.scan_pack_vision_tensors(p_ok)
    assert errs_ok == []


def test_r3_p1_ci_integrity_exact_subprocess_target_and_active_patch(
    tmp_path: pathlib.Path,
) -> None:
    ci = _load_script("check_ci_integrity")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "conftest.py").write_text(
        'import os\nos.environ.setdefault("MTPLX_THERMALFORGE_FORBID_LIVE", "1")\n',
        encoding="utf-8",
    )
    (tests_dir / "test_specific.py").write_text(
        "\n".join(
            [
                "import subprocess",
                "from unittest import mock",
                "",
                "def test_wrong_func_monkeypatch(monkeypatch):",
                '    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: b"")',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_wrong_func_with_patch():",
                '    with mock.patch("subprocess.check_output"):',
                '        subprocess.run(["thermalforge", "max"])',
                "",
                "def test_unstarted_bare_patch():",
                '    mock.patch("subprocess.run")',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_unstarted_assigned_patch():",
                '    p = mock.patch("subprocess.run")',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_non_func_attr(monkeypatch):",
                '    monkeypatch.setattr(subprocess, "PIPE", -1)',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_started_inline_patch():",
                '    mock.patch("subprocess.run").start()',
                '    subprocess.run(["thermalforge", "max"])',
                "",
                "def test_started_then_stopped_patch():",
                '    p = mock.patch("subprocess.run")',
                "    p.start()",
                '    subprocess.run(["thermalforge", "max"])',
                "    p.stop()",
                '    subprocess.run(["thermalforge", "auto"])',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = ci.check_live_thermalforge_in_tests(tmp_path)
    assert res["passed"] is False
    assert res["count"] == 6, res["hits"]
    joined = "\n".join(res["hits"])
    assert "test_specific.py:6:" in joined
    assert "test_specific.py:10:" in joined
    assert "test_specific.py:14:" in joined
    assert "test_specific.py:18:" in joined
    assert "test_specific.py:22:" in joined
    assert "test_specific.py:33:" in joined
