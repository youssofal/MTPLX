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
    # Consolidated survivor retains the boundary ring AND charges its 512 bytes honestly!
    assert 4 in long_entry.boundary_aux_state
    assert long_entry.nbytes == 200 + 512
    assert bank.total_nbytes == 200 + 512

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
    assert s_long.nbytes == 250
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
