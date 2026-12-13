"""CPU-only unit tests for snapshot-derived V3 and non-V3 live speculation telemetry."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from mtplx.batching.buckets import V3CohortKey
from mtplx.batching.state import RequestPriority
from mtplx.batching.v3_scheduler import V3Slot
from mtplx.engine.contracts import ComputeMode, KvLayout, RngCounter
from mtplx.server.dashboard_state import InFlightHandle, InFlightRegistry


def _make_slot(request_id: str, *, slot_id: int = 1) -> V3Slot:
    return V3Slot(
        request_id=request_id,
        slot_id=slot_id,
        prompt_ids=(1, 2, 3),
        max_tokens=32,
        verify_width=3,
        priority=RequestPriority.FOREGROUND,
        cohort_key=V3CohortKey(model_id="qwen4", execution_profile_digest="p"),
        execution_profile_digest="p",
        compute_mode=ComputeMode.SMODE_STANDARD,
        kv_layout=KvLayout.TOKEN_MAJOR,
        bank_schema_version=1,
        rng=RngCounter(seed=1),
        cancel_event=threading.Event(),
        submitted_s=0.0,
    )


def test_v3_slot_to_dict_derives_executed_mode_from_existing_counters() -> None:
    # No completed rounds or missing Qwen4 counter stays unreported.
    slot = _make_slot("req-1")
    assert "executed_speculation_mode" not in slot.to_dict()
    slot.decode_rounds_run = 2
    assert "executed_speculation_mode" not in slot.to_dict()

    # Prefill-initialized counter with 0 rounds still stays unreported.
    slot.decode_rounds_run = 0
    slot.metadata["qwen4_drafted_tokens"] = 0
    assert "executed_speculation_mode" not in slot.to_dict()

    # Zero drafts after completed decode rounds proves baseline ("off").
    slot.decode_rounds_run = 3
    assert slot.to_dict()["executed_speculation_mode"] == "off"

    # Positive drafts without covering MTP rounds stays neutral (unreported).
    slot.metadata["qwen4_drafted_tokens"] = 4
    assert "executed_speculation_mode" not in slot.to_dict()
    slot.metadata["qwen4_mtp_receipt"] = {"rounds": 2}
    assert "executed_speculation_mode" not in slot.to_dict()

    # Covered MTP rounds supports "mtp" (without inventing live depth).
    slot.metadata["qwen4_mtp_receipt"]["rounds"] = 3
    snap = slot.to_dict()
    assert snap["executed_speculation_mode"] == "mtp"
    assert "executed_mtp_depth" not in snap


def test_in_flight_registry_and_non_v3_one_shot_stamp_helper() -> None:
    from mtplx.server.openai import _note_in_flight_speculation

    reg = InFlightRegistry()
    reg.register(InFlightHandle(request_id="solo-1", cancel_event=threading.Event(), started_s=time.time()))
    state = SimpleNamespace(dashboard=SimpleNamespace(in_flight=reg))

    assert "executed_speculation_mode" not in reg.snapshot()[0]
    _note_in_flight_speculation(SimpleNamespace(), "solo-1", "block-drafter")
    assert "executed_speculation_mode" not in reg.snapshot()[0]

    for mode in ("block-drafter", "mtp", "off"):
        _note_in_flight_speculation(state, "solo-1", mode)
        row = reg.snapshot()[0]
        assert row["executed_speculation_mode"] == mode
        assert "executed_mtp_depth" not in row

    reg.update_speculation("", "mtp")
    reg.update_speculation("missing", "mtp")
