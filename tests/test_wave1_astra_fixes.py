# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU regression tests for Wave-1 Astra P1/P2 closures (#3-#8, #10-#14)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx import agx_power, hf_loader, overdrive
from mtplx.block_draft import serve_loop as sl
from mtplx.block_draft.runtime import StaticContextRing
from mtplx.commands import forge
from mtplx.server import openai as openai_mod
from mtplx.session_bank import SessionBank


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# #3 (P1): _Qwen4ConcurrencyGate excludes budgeted thinking requests from V3
# ---------------------------------------------------------------------------


def test_w1_3_concurrency_gate_routes_thinking_budget_requests_to_solo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "1")
    monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
    gate = openai_mod._Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(
        max_lanes=4,
        scheduler=SimpleNamespace(has_pending_work=lambda: False),
    )
    state = SimpleNamespace(
        _http_active_generation_requests=2,
        args=SimpleNamespace(thinking_budget=None),
    )

    # Overlapping peer is active (active_solo=1):
    # - Budgeted thinking request MUST NOT enter unguarded V3 batch driver.
    # - Unbudgeted request CAN enter V3 batch driver.
    gate.enter_solo()
    try:
        budgeted_kwargs = {
            "request_observability": {
                "request_enable_thinking": True,
                "request_thinking_budget": 64,
            }
        }
        assert gate.enter_if_concurrent(state, adapter, budgeted_kwargs) is False
        assert gate.active_v3 == 0

        # Non-thinking request or thinking without budget enters V3 cleanly.
        unbudgeted_kwargs = {
            "request_observability": {
                "request_enable_thinking": True,
                "request_thinking_budget": 0,
            }
        }
        assert gate.enter_if_concurrent(state, adapter, unbudgeted_kwargs) is True
        assert gate.active_v3 == 1
        gate.leave_v3()

        # Explicit operator thinking budget via MTPLX_THINKING_BUDGET=128 stays on solo
        # for tool-bearing requests (default scope) and for all requests under scope=all.
        monkeypatch.setenv("MTPLX_THINKING_BUDGET", "128")
        tool_kwargs = {
            "request_observability": {
                "request_enable_thinking": True,
                "request_thinking_budget": 0,
                "request_tool_count": 1,
            }
        }
        assert gate.enter_if_concurrent(state, adapter, tool_kwargs) is False
        assert gate.active_v3 == 0
        monkeypatch.setenv("MTPLX_THINKING_GUARD_SCOPE", "all")
        assert gate.enter_if_concurrent(state, adapter, unbudgeted_kwargs) is False
        assert gate.active_v3 == 0
        monkeypatch.delenv("MTPLX_THINKING_GUARD_SCOPE", raising=False)

        # Direct thinking_guard kwarg also stays on solo.
        monkeypatch.delenv("MTPLX_THINKING_BUDGET", raising=False)
        assert (
            gate.enter_if_concurrent(
                state, adapter, {"thinking_guard": object(), "request_observability": {}}
            )
            is False
        )
    finally:
        gate.leave_solo()


# ---------------------------------------------------------------------------
# #5 (P1): Forge repo reuse checks source marker even when revision=None
# ---------------------------------------------------------------------------


def test_w1_5_forge_blocks_different_publisher_same_basename_without_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / ".mtplx" / "models"
    branded = models_root / "Example"
    branded.mkdir(parents=True)
    (branded / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    (branded / "model.safetensors").write_bytes(b"fake-weights")
    hf_loader._write_source_marker(
        branded,
        repo_id="OrgA/Example",
        revision=None,
        resolved_sha="a" * 40,
    )

    monkeypatch.setattr(hf_loader, "cached_model_is_complete", lambda p: Path(p) == branded)
    monkeypatch.setattr(forge, "_is_complete_forge_source_dir", lambda p: Path(p) == branded)
    monkeypatch.setattr(hf_loader, "model_library_roots", lambda *a, **kw: [models_root])
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _r: None)
    monkeypatch.setenv("MTPLX_DISABLE_HF_HOME_REUSE", "1")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # OrgA/Example matches its own marker.
    assert hf_loader._cached_model_ready_for_repo(branded, "OrgA/Example") is True
    found_a = forge._already_downloaded_source("OrgA/Example", model_root=models_root)
    assert found_a is not None and found_a[0] == branded

    # OrgB/Example MUST NOT reuse OrgA/Example even with revision=None!
    assert hf_loader._cached_model_ready_for_repo(branded, "OrgB/Example") is False
    assert forge._already_downloaded_source("OrgB/Example", model_root=models_root) is None

    # Explicit local path build keeps working directly.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    local_path, _repo, _sha = forge._prepare_source(
        str(branded), run_dir, {"estimated_size_bytes": 12}, model_root=models_root
    )
    assert local_path == branded


def test_freeze_forge_rejects_unmarked_wrong_publisher_and_reuses_pinned_laguna(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import cli as cli_mod
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID, LAGUNA_S_2_1_REVISION

    models_root = tmp_path / ".mtplx" / "models"
    unmarked_bare = models_root / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
    unmarked_bare.mkdir(parents=True)
    (unmarked_bare / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8")
    (unmarked_bare / "model.safetensors").write_bytes(b"fake-weights")

    # Publisher-qualified cache for OrgA stays reusable without a marker.
    qualified_dir = models_root / "OrgA--Example-Pack"
    qualified_dir.mkdir(parents=True)
    (qualified_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    (qualified_dir / "model.safetensors").write_bytes(b"fake-weights")

    # Pinned Laguna cache with valid revision marker.
    laguna_dir = models_root / hf_loader.safe_model_name(LAGUNA_S_2_1_REPO_ID)
    laguna_dir.mkdir(parents=True)
    (laguna_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (laguna_dir / "model.safetensors").write_bytes(b"fake-weights")
    hf_loader._write_source_marker(
        laguna_dir,
        repo_id=LAGUNA_S_2_1_REPO_ID,
        revision=LAGUNA_S_2_1_REVISION,
        resolved_sha=LAGUNA_S_2_1_REVISION,
    )

    valid_dirs = {unmarked_bare, qualified_dir, laguna_dir}
    monkeypatch.setattr(hf_loader, "cached_model_is_complete", lambda p: Path(p) in valid_dirs)
    monkeypatch.setattr(forge, "_is_complete_forge_source_dir", lambda p: Path(p) in valid_dirs)
    monkeypatch.setattr(hf_loader, "_validate_pinned_laguna_files", lambda *_a, **_kw: None)
    monkeypatch.setattr(hf_loader, "model_library_roots", lambda *a, **kw: [models_root])
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _r: None)
    monkeypatch.setenv("MTPLX_DISABLE_HF_HOME_REUSE", "1")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # 1. WrongPublisher/Qwen3.8-Flash-Next-MTPLX-Bare-Speed MUST NOT reuse unmarked bare folder!
    wrong_repo = "WrongPublisher/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
    with pytest.raises(FileNotFoundError):
        hf_loader.resolve_model_path(wrong_repo, cache_dir=models_root)
    assert forge._already_downloaded_source(wrong_repo, model_root=models_root) is None

    # 2. Explicit local filesystem path and publisher-qualified directory stay accepted.
    assert hf_loader.resolve_model_path(str(unmarked_bare), cache_dir=models_root) == unmarked_bare
    assert hf_loader.resolve_model_path("OrgA/Example-Pack", cache_dir=models_root) == qualified_dir
    found_q = forge._already_downloaded_source("OrgA/Example-Pack", model_root=models_root)
    assert found_q is not None and found_q[0] == qualified_dir

    # 3. Offline pinned Laguna cache IS reused by Forge with its pinned revision SHA!
    found_laguna = forge._already_downloaded_source(LAGUNA_S_2_1_REPO_ID, model_root=models_root)
    assert found_laguna == (laguna_dir, LAGUNA_S_2_1_REVISION)

    # 4. CLI --body-mode help text reflects that generic mlx_lm Hadamard is rejected in 3.0.0.
    parser = cli_mod.build_parser()
    forge_cmd = next(
        a for a in parser._actions if isinstance(a, cli_mod.argparse._SubParsersAction)
    ).choices["forge"]
    forge_build = next(
        a for a in forge_cmd._actions if isinstance(a, cli_mod.argparse._SubParsersAction)
    ).choices["build"]
    body_action = next(a for a in forge_build._actions if "--body-mode" in a.option_strings)
    help_text = body_action.help or ""
    assert "rejected on generic mlx_lm sources in 3.0.0" in help_text
    assert "arrive in 3.0.1" not in help_text


# ---------------------------------------------------------------------------
# #6, #7, #12 (P1/P2): AGX power cap watchdog retry, single-owner, honest readback
# ---------------------------------------------------------------------------


class _FlakyAGXBackend:
    def __init__(self, *, fail_uncaps: int = 0, ignore_writes: bool = False, ppm_max: int | None = 181_795):
        self.fail_uncaps = fail_uncaps
        self.ignore_writes = ignore_writes
        self.ppm_max = ppm_max
        self.current_mw = 181_795
        self.writes: list[int] = []

    def read_properties(self) -> agx_power.AGXPowerState:
        return agx_power.AGXPowerState(
            max_gpu_abs_power_mw=self.current_mw,
            ppm_gpu_power_max_mw=self.ppm_max,
            filtered_gpu_power_mw=100,
            gpu_max_power_mw=207_816,
        )

    def set_max_gpu_absolute_power_mw(self, value_mw: int) -> None:
        self.writes.append(int(value_mw))
        if int(value_mw) == agx_power.UNCAP_SENTINEL_MW and self.fail_uncaps > 0:
            self.fail_uncaps -= 1
            raise agx_power.AGXPowerCapError("transient IOKit failure")
        if not self.ignore_writes:
            self.current_mw = 181_795 if int(value_mw) == agx_power.UNCAP_SENTINEL_MW else int(value_mw)


def test_w1_6_watchdog_retries_failed_reset_and_keeps_marker_on_persistent_failure(
    tmp_path: Path,
) -> None:
    # Case A: transient failure on attempt 1, succeeds on attempt 2 -> unlinks marker & returns 0.
    lock_ok = tmp_path / "agx-retry-ok.lock"
    tok = "owner-retry-1"
    agx_power._atomic_write_json(lock_ok, {"pid": 999_999, "owner_token": tok, "cap_mw": 22_000})
    flaky = _FlakyAGXBackend(fail_uncaps=1)
    rc = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_ok,
        poll_interval_s=0.05,
        owner_token=tok,
        backend=flaky,
        max_reset_attempts=4,
        retry_backoff_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert flaky.writes == [agx_power.UNCAP_SENTINEL_MW, agx_power.UNCAP_SENTINEL_MW]
    assert not lock_ok.exists()

    # Case B: persistent failure exhausts retries -> keeps marker with error recorded & returns 1.
    lock_fail = tmp_path / "agx-retry-fail.lock"
    tok2 = "owner-retry-2"
    agx_power._atomic_write_json(lock_fail, {"pid": 999_999, "owner_token": tok2, "cap_mw": 22_000})
    always_fail = _FlakyAGXBackend(fail_uncaps=10)
    rc2 = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_fail,
        poll_interval_s=0.05,
        owner_token=tok2,
        backend=always_fail,
        max_reset_attempts=3,
        retry_backoff_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert rc2 == 1
    assert len(always_fail.writes) == 3
    assert lock_fail.is_file()
    marker = json.loads(lock_fail.read_text(encoding="utf-8"))
    assert marker["watchdog_failed_attempts"] == 3
    assert "transient IOKit failure" in marker["watchdog_recovery_error"]


def test_w1_7_agx_single_owner_readonly_context_and_stale_watchdog_cannot_clobber(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "agx-owner.lock"
    backend = _FlakyAGXBackend()

    # Owner A acquires cap.
    owner_a = agx_power.AGXPowerCap(
        backend=backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        watchdog_spawner=lambda **_kw: SimpleNamespace(pid=4242, poll=lambda: None, terminate=lambda: None, wait=lambda **_k: 0),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    rec = owner_a.set_cap_mw(22_000)
    assert rec["owner_token"]
    assert backend.writes == [22_000]

    # Read-only AGXPowerCap entering/exiting context MUST NOT call uncap or remove owner A's marker!
    with agx_power.AGXPowerCap(
        backend=backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        register_lifecycle_hooks=False,
        platform="darwin",
    ) as reader:
        _ = reader.read_state()
    assert backend.writes == [22_000]
    assert lock_path.is_file()

    # A second live probe trying to acquire the same lock refuses while owner A is alive.
    owner_b = agx_power.AGXPowerCap(
        backend=backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    with pytest.raises(agx_power.AGXPowerCapError, match="Another live AGXPowerCap owner"):
        owner_b.set_cap_mw(28_000)

    # A stale watchdog from a dead previous owner with a different token exits 0 without touching IOKit or marker.
    rc = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_path,
        poll_interval_s=0.05,
        owner_token="stale-token-from-old-probe",
        backend=backend,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert backend.writes == [22_000]
    assert lock_path.is_file()

    # Owner A cleanly uncaps.
    owner_a.uncap()
    assert backend.writes == [22_000, agx_power.UNCAP_SENTINEL_MW]
    assert not lock_path.exists()


def test_w1_12_agx_honest_applied_mw_readback_and_known_baseline_required(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "agx-honest.lock"
    # Backend acknowledges write but continues reporting 181,795 mW.
    unverified_backend = _FlakyAGXBackend(ignore_writes=True)
    cap = agx_power.AGXPowerCap(
        backend=unverified_backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        watchdog_spawner=lambda **_kw: SimpleNamespace(pid=4243, poll=lambda: None, terminate=lambda: None, wait=lambda **_k: 0),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    res = cap.set_cap_mw(22_000)
    assert res["cap_verified"] is False
    assert res["applied_mw"] is None
    assert res["effective_requested_mw"] == 22_000
    assert res["readback_mw"] == 181_795
    cap.uncap()

    # assert_uncapped() refuses when factory ceiling (PPMGPUPowerMax) is unavailable and expected_mw=None.
    no_baseline_backend = _FlakyAGXBackend(ppm_max=None)
    no_baseline_backend.current_mw = 15_000
    with pytest.raises(agx_power.AGXPowerCapError, match="known positive baseline"):
        agx_power.assert_uncapped(expected_mw=None, lock_path=lock_path, backend=no_baseline_backend)


def test_freeze_agx_cross_process_lock_and_verified_uncap_readback(
    tmp_path: Path,
) -> None:
    import threading

    # 1. Cross-process / cross-thread lock prevents two probes both acquiring an empty marker.
    lock_race = tmp_path / "agx-race.lock"
    entered_write = threading.Event()
    release_write = threading.Event()

    class _SlowFirstWriteBackend(_FlakyAGXBackend):
        def set_max_gpu_absolute_power_mw(self, value_mw: int) -> None:
            if not entered_write.is_set() and int(value_mw) > 0:
                entered_write.set()
                release_write.wait(timeout=5.0)
            super().set_max_gpu_absolute_power_mw(value_mw)

    race_backend = _SlowFirstWriteBackend()
    wd_stub = lambda **_kw: SimpleNamespace(pid=4244, poll=lambda: None, terminate=lambda: None, wait=lambda **_k: 0)
    owner1 = agx_power.AGXPowerCap(
        backend=race_backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_race,
        watchdog_spawner=wd_stub,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    owner2 = agx_power.AGXPowerCap(
        backend=race_backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_race,
        watchdog_spawner=wd_stub,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    results: list[tuple[str, Any]] = []

    def _run1() -> None:
        try:
            results.append(("ok1", owner1.set_cap_mw(22_000)))
        except Exception as exc:
            results.append(("err1", exc))

    def _run2() -> None:
        entered_write.wait(timeout=5.0)
        try:
            results.append(("ok2", owner2.set_cap_mw(28_000)))
        except Exception as exc:
            results.append(("err2", exc))

    t1 = threading.Thread(target=_run1)
    t2 = threading.Thread(target=_run2)
    t1.start()
    t2.start()
    assert entered_write.wait(timeout=5.0)
    # Release owner1 after owner2 is queued on the cross-process lock.
    release_write.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    by_tag = dict(results)
    assert "ok1" in by_tag
    assert "err2" in by_tag and isinstance(by_tag["err2"], agx_power.AGXPowerCapError)
    assert race_backend.writes == [22_000]
    owner1.uncap()
    assert not lock_race.exists()

    # 2. Old watchdog reset serialized against replacement probe after previous parent died:
    # hardware ceiling and marker NEVER diverge.
    lock_handoff = tmp_path / "agx-handoff.lock"
    handoff_backend = _FlakyAGXBackend()
    handoff_backend.current_mw = 22_000
    agx_power._atomic_write_json(
        lock_handoff,
        {"pid": 999_999, "owner_token": "old-dead-owner", "cap_mw": 22_000, "baseline_mw": 181_795},
    )
    repl_owner = agx_power.AGXPowerCap(
        backend=handoff_backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_handoff,
        watchdog_spawner=wd_stub,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    # Hold the cross-process lock inside replacement acquisition -> old watchdog MUST wait,
    # then observe the new owner_token and exit 0 without clobbering 28,000 mW!
    repl_res = repl_owner.set_cap_mw(28_000)
    assert repl_res["applied_mw"] == 28_000
    rc_old_wd = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_handoff,
        poll_interval_s=0.05,
        owner_token="old-dead-owner",
        backend=handoff_backend,
        max_reset_attempts=3,
        retry_backoff_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert rc_old_wd == 0
    assert handoff_backend.current_mw == 28_000
    assert json.loads(lock_handoff.read_text(encoding="utf-8"))["cap_mw"] == 28_000
    repl_owner.uncap()
    assert handoff_backend.current_mw == 181_795
    assert not lock_handoff.exists()

    # 3. Stuck readback (driver accepts -1000 yet keeps reporting 22,000 mW vs 181,795 mW):
    # uncap() retries, retains marker & watchdog, and raises AGXPowerCapError!
    class _StuckUncapBackend(_FlakyAGXBackend):
        def __init__(self, *, stuck_uncaps: int) -> None:
            super().__init__()
            self.stuck_uncaps = stuck_uncaps

        def set_max_gpu_absolute_power_mw(self, value_mw: int) -> None:
            self.writes.append(int(value_mw))
            if int(value_mw) == agx_power.UNCAP_SENTINEL_MW:
                if self.stuck_uncaps > 0:
                    self.stuck_uncaps -= 1
                    return  # silently leaves current_mw capped at 22,000 mW!
                self.current_mw = 181_795
            else:
                self.current_mw = int(value_mw)

    lock_stuck = tmp_path / "agx-stuck.lock"
    stuck_wd_stopped = {"stopped": False}
    stuck_backend = _StuckUncapBackend(stuck_uncaps=10)
    stuck_cap = agx_power.AGXPowerCap(
        backend=stuck_backend,
        fan_count_reader=lambda: 2,
        lock_path=lock_stuck,
        watchdog_spawner=lambda **_kw: SimpleNamespace(
            pid=4245,
            poll=lambda: None,
            terminate=lambda: stuck_wd_stopped.__setitem__("stopped", True),
            wait=lambda **_k: 0,
        ),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    stuck_cap.set_cap_mw(22_000)
    with pytest.raises(agx_power.AGXPowerCapError, match="remains below"):
        stuck_cap.uncap(max_attempts=3, retry_backoff_s=0.0, sleep_fn=lambda _s: None)
    assert lock_stuck.is_file()
    assert stuck_wd_stopped["stopped"] is False
    assert stuck_cap.active_cap_mw == 22_000
    assert stuck_backend.writes.count(agx_power.UNCAP_SENTINEL_MW) == 3

    # 4. Watchdog keeps marker when readback stays stuck (bounded attempts), and retries
    # with bounded backoff until readback matches baseline before removing marker!
    lock_wd_stuck = tmp_path / "agx-wd-stuck.lock"
    agx_power._atomic_write_json(
        lock_wd_stuck,
        {"pid": 999_999, "owner_token": "tok-stuck", "cap_mw": 22_000, "baseline_mw": 181_795},
    )
    wd_always_stuck = _StuckUncapBackend(stuck_uncaps=10)
    wd_always_stuck.current_mw = 22_000
    rc_stuck = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_wd_stuck,
        poll_interval_s=0.05,
        owner_token="tok-stuck",
        backend=wd_always_stuck,
        max_reset_attempts=3,
        retry_backoff_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert rc_stuck == 1
    assert lock_wd_stuck.is_file()
    assert "remains below" in json.loads(lock_wd_stuck.read_text(encoding="utf-8"))["watchdog_recovery_error"]

    # Transient stuck readback (2 stuck resets, 3rd succeeds) with unbounded retries recovers & unlinks!
    wd_recovers = _StuckUncapBackend(stuck_uncaps=2)
    wd_recovers.current_mw = 22_000
    sleeps: list[float] = []
    rc_rec = agx_power._run_detached_watchdog(
        parent_pid=999_999,
        lock_path=lock_wd_stuck,
        poll_interval_s=0.05,
        owner_token="tok-stuck",
        backend=wd_recovers,
        max_reset_attempts=None,
        retry_backoff_s=0.05,
        max_backoff_s=0.2,
        sleep_fn=sleeps.append,
    )
    assert rc_rec == 0
    assert not lock_wd_stuck.exists()
    assert wd_recovers.writes == [agx_power.UNCAP_SENTINEL_MW] * 3
    assert sleeps == [0.05, 0.1]


# ---------------------------------------------------------------------------
# #8 (P1): SessionBank prefix consolidation charges cloned boundary_aux bytes
# ---------------------------------------------------------------------------


def test_w1_8_session_bank_consolidation_charges_cloned_boundary_aux_bytes() -> None:
    rt = SimpleNamespace(model_path="/fake/m", mtp_enabled=True)
    bank = SessionBank(max_bytes=4096, max_entries=8)
    short_entry = bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
        session_id="s1",
        nbytes_override=100,
    )
    assert short_entry is not None
    ring_payload = {
        "version": 1,
        "start": 0,
        "end": 4,
        "keys": [mx.ones((1, 2, 4, 8), dtype=mx.float32)],  # 256 bytes
        "values": [mx.ones((1, 2, 4, 8), dtype=mx.float32)],  # 256 bytes
    }
    assert bank.attach_boundary_aux(short_entry, 4, sl.BLOCK_DRAFT_RING_AUX_KEY, ring_payload) is True
    assert short_entry.nbytes == 100 + 512

    long_entry = bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
        session_id="s1",
        nbytes_override=200,
    )
    assert long_entry is not None
    # Consolidated survivor retains the boundary ring AND charges its 512 bytes honestly,
    # and the 4 bytes of logits a repeat of the shorter prompt starts its answer from.
    assert 4 in long_entry.boundary_aux_state
    assert long_entry.boundary_logits[0] == 4
    assert long_entry.nbytes == 200 + 512 + 4
    assert bank.total_nbytes == 200 + 512 + 4

    # When budget cannot fit the transferred ring, optional aux is omitted instead of leaking RAM!
    tight_bank = SessionBank(max_bytes=700, max_entries=8)
    s_short = tight_bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
        session_id="s2",
        nbytes_override=100,
    )
    assert s_short is not None
    assert tight_bank.attach_boundary_aux(s_short, 4, sl.BLOCK_DRAFT_RING_AUX_KEY, ring_payload) is True
    # Donor (612B) + survivor (250B) -> projected survivor with ring = 250 + 512 = 762 > 700 max_bytes!
    s_long = tight_bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
        session_id="s2",
        nbytes_override=250,
    )
    assert s_long is not None
    assert 4 not in s_long.boundary_aux_state
    assert s_long.nbytes == 250 + 4  # the shorter prompt's logits fit
    assert tight_bank.total_nbytes <= 700


# ---------------------------------------------------------------------------
# #10 (P2): Single-token steering captures taps on qwen3_5_mtp wrappers
# ---------------------------------------------------------------------------


def test_w1_10_single_token_steering_captures_taps_without_taps_kwarg() -> None:
    """qwen3_5_mtp wrapper accepts **kwargs but discards taps; single-row steering
    must route through _forward_prefill_chunk so taps[layer_idx] is populated."""

    class _FakeLayer:
        is_linear = False

        def __call__(self, h, mask=None, cache=None):
            return h + 1.0

    class _FakeInner:
        def __init__(self) -> None:
            self.layers = [_FakeLayer(), _FakeLayer()]
            self.fa_idx = 0
            self.ssm_idx = 0

        def embed_tokens(self, ids):
            return mx.zeros((1, int(ids.shape[1]), 4), dtype=mx.float32)

        def norm(self, h):
            return h

    class _Qwen35MtpLikeWrapper:
        def __init__(self) -> None:
            self.model = _FakeInner()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.lm_head = lambda h: mx.zeros((1, int(h.shape[1]), 8), dtype=mx.float32)

        def __call__(self, inputs, cache=None, return_hidden=False, **kwargs):
            # Mimics qwen3_5_mtp_patch.py: accepts **kwargs but ignores taps!
            return self.lm_head(self.model.embed_tokens(inputs))

    wrapper = _Qwen35MtpLikeWrapper()
    taps = {0: None, 1: None}
    logits = sl._forward_prefill_chunk(
        wrapper,
        mx.array([[3]], dtype=mx.int32),
        [None, None],
        input_embeddings=None,
        emit_logits=True,
        logits_keep=1,
        taps=taps,
    )
    mx.eval(logits, taps[0], taps[1])
    assert taps[0] is not None and taps[1] is not None
    assert tuple(taps[0].shape) == (1, 1, 4)
    assert float(taps[0][0, 0, 0].item()) == pytest.approx(1.0)
    assert float(taps[1][0, 0, 0].item()) == pytest.approx(2.0)

    # Verify BlockDraftTargetAdapter.step_single_steered invokes _forward_prefill_chunk for non-widened trunks.
    import inspect

    src = inspect.getsource(sl.BlockDraftTargetAdapter.step_single_steered)
    assert "_forward_prefill_chunk" in src


# ---------------------------------------------------------------------------
# #11 (P2): Persisted DFlash2 ring bound to drafter producer identity
# ---------------------------------------------------------------------------


def test_w1_11_ring_snapshot_bound_to_producer_identity() -> None:
    ring = StaticContextRing(
        num_layers=1, num_kv_heads=2, head_dim=4, capacity=16, bounded=True, dtype=mx.float32, window=16
    )
    ring._producer_identity = "drafter-sidecar-A-q4-h32"
    ring.keys[0] = mx.ones((1, 2, 16, 4), dtype=mx.float32)
    ring.values[0] = mx.ones((1, 2, 16, 4), dtype=mx.float32)
    ring.start = 0
    ring.end = 6
    ring.initialized = True

    # clone() preserves producer identity.
    cloned = ring.clone()
    assert cloned._producer_identity == "drafter-sidecar-A-q4-h32"

    snap = sl.pack_block_draft_ring_snapshot(ring)
    assert snap is not None
    assert snap["producer_identity"] == "drafter-sidecar-A-q4-h32"

    def _fake_rt(prod_id: str) -> Any:
        spec = SimpleNamespace(num_layers=1, num_kv_heads=2, head_dim=4, context_window=16)
        return SimpleNamespace(
            spec=spec,
            producer_identity=prod_id,
            _default_ring_dtype=lambda: mx.float32,
            new_ring=lambda **_kw: StaticContextRing(
                num_layers=1, num_kv_heads=2, head_dim=4, capacity=16, bounded=True, dtype=mx.float32, window=16
            ),
        )

    # Matching producer identity restores cleanly.
    restored_ok = sl.restore_block_draft_ring_snapshot(snap, _fake_rt("drafter-sidecar-A-q4-h32"))
    assert restored_ok is not None
    assert restored_ok.end == 6

    # Different drafter sidecar / quantization declines the stale ring (returns None) cleanly.
    restored_mismatch = sl.restore_block_draft_ring_snapshot(snap, _fake_rt("drafter-sidecar-B-bf16"))
    assert restored_mismatch is None


# ---------------------------------------------------------------------------
# #13 (P2): Overdrive reports active power source & High Power hardware support
# ---------------------------------------------------------------------------


def test_w1_13_overdrive_reports_active_power_source_and_hp_support() -> None:
    pm = overdrive.PowerModeController(recover_on_init=False)
    # Simulate portable Mac on battery where AC=0 (Auto) and Battery=2 (High Power).
    pm.read_powermodes = lambda **_kw: (0, 2)  # type: ignore[method-assign]
    pm.read_power_source = lambda: "battery"  # type: ignore[method-assign]
    pm.supports_high_power_mode = lambda: True  # type: ignore[method-assign]

    pm.refresh_live_powermodes(allow_subprocess=False)
    assert pm.live_power_source == "battery"
    assert pm.live_powermode == 0
    assert pm.live_battery_powermode == 2
    assert pm.active_live_powermode == 2
    assert pm.high_power_active is True

    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_MAX,
        power_mode_controller=pm,
        telemetry_reader=lambda: overdrive.ThermalTelemetry(
            soc_temp_c=42.0, fan_rpm=2000, fan_count=2
        ),
        register_lifecycle_hooks=False,
        platform="darwin",
        chassis_class=overdrive.CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
    )
    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["live_powermode"] == 2
    assert payload["live_ac_powermode"] == 0
    assert payload["live_battery_powermode"] == 2
    assert payload["power_source"] == "battery"
    assert payload["high_power_mode_supported"] is True
    assert payload["high_power_mode_active"] is True

    # Unsupported Mac (pmset -g cap lacks highpowermode) reports high_power_mode_supported=False.
    pm.supports_high_power_mode = lambda: False  # type: ignore[method-assign]
    payload_unsup = gov.health_payload(refresh_if_stale=False)
    assert payload_unsup["high_power_mode_supported"] is False


# ---------------------------------------------------------------------------
# #14 (P2): Public bridge receipt & capabilities fields have zero rival prefix
# ---------------------------------------------------------------------------


def test_w1_14_public_bridge_fields_neutral_and_cache_fingerprint_preserved() -> None:
    obs = openai_mod._bridge_policy_observability(
        tools_active=False, tool_prompt_mode="hybrid"
    )
    assert (
        obs["openai_bridge_policy_version"]
        == "structured_tool_bridge:preserve_history:parse_at_completion:tool_digest:v4"
    )

    fake_state = SimpleNamespace(
        args=SimpleNamespace(
            host="127.0.0.1",
            port=8000,
            model="test",
            model_id="test",
            profile="turbo",
            generation_mode="mtp",
            depth=3,
            adaptive_policy="none",
            scheduler_mode="auto",
            batching_preset="default",
            stream_interval=1,
            preserve_thinking="auto",
            strip_assistant_reasoning_history=False,
            tool_prompt_mode="hybrid",
        ),
        template_hash="abc123",
        runtime=SimpleNamespace(model_path="/tmp/test", backend_id="qwen4_exp"),
        backend_descriptor=SimpleNamespace(
            backend_id="qwen4_exp", display_name="Qwen4", supports_vision=True
        ),
    )
    fp = openai_mod._trunk_kv_policy_fingerprint(fake_state, thinking_enabled=True)
    # Cache fingerprint preserves compatibility with existing RAM/SSD entries.
    assert f"openai_bridge={openai_mod._OPENAI_BRIDGE_POLICY_VERSION}" in fp

    # Capabilities dict exposes neutral parser key, not rival-prefixed key.
    import inspect

    cap_src = inspect.getsource(openai_mod._mtplx_app_capabilities)
    assert '"structured_tool_parser": True' in cap_src
    assert "_style_tool_parser" not in cap_src

    # Public /health session_bank.prefixes boundary replaces internal bridge token
    # with neutral structured_tool_bridge label while leaving internal bank identity intact.
    rt = SimpleNamespace(model_path="/fake/m", mtp_enabled=True)
    bank = SessionBank(max_bytes=4096, max_entries=8)
    entry = bank.put(
        runtime=rt,  # type: ignore[arg-type]
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=mx.zeros((1, 1), dtype=mx.float32),
        hidden=None,
        session_id="s-health",
        policy_fingerprint=fp,
        trunk_fingerprint=fp,
        nbytes_override=128,
    )
    assert entry is not None
    # Internal entry preserves on-disk/RAM cache compatibility key.
    assert f"openai_bridge={openai_mod._OPENAI_BRIDGE_POLICY_VERSION}" in (entry.policy_fingerprint or "")
    assert f"openai_bridge={openai_mod._OPENAI_BRIDGE_POLICY_VERSION}" in (entry.trunk_fingerprint or "")

    public_bank = openai_mod._sanitize_public_session_bank_health(bank.to_dict())
    assert len(public_bank["prefixes"]) == 1
    pref = public_bank["prefixes"][0]
    internal_prefix_tok = openai_mod._OPENAI_BRIDGE_POLICY_VERSION.split(":", 1)[0]
    for field in ("policy_fingerprint", "trunk_fingerprint"):
        rendered = pref[field]
        assert f"structured_tool_bridge={openai_mod._OPENAI_BRIDGE_PUBLIC_POLICY_VERSION}" in rendered
        assert openai_mod._OPENAI_BRIDGE_POLICY_VERSION not in rendered
        assert internal_prefix_tok not in rendered
