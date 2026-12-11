"""Unit tests for scripts/agent_session_gate.py final_snapshot judgment."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any


def _load_gate_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "agent_session_gate.py"
    spec = importlib.util.spec_from_file_location("agent_session_gate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _default_args() -> argparse.Namespace:
    return argparse.Namespace(
        max_dead_time_s=1.0,
        max_warm_ttft_s=1.5,
        small_suffix_tokens=512,
        min_cached_fraction=0.9,
        max_postcommit_wait_s=2.0,
        min_decode_fraction=0.8,
        min_decode_tok_s=0.0,
    )


def _base_turns(
    *,
    tool_snapshot: dict[str, Any],
    followup_overrides: dict[str, Any] | None = None,
    include_followup: bool = True,
    include_forced: bool = True,
    forced_emitted: bool = True,
    include_forced_followup: bool = True,
) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [
        {
            "kind": "cold",
            "error": None,
            "stream_finish_reason": "stop",
            "prompt_tokens": 40502,
            "cached_tokens": 0,
            "new_prefill_tokens": 40502,
            "completion_tokens": 90,
            "ttft_s": 16.70,
            "prompt_state_unattributed_time_s": 0.0,
            "decode_tok_s": 83.65,
            "postcommit_wait_s": 0.0,
        },
        {
            "kind": "tool_call_auto",
            "response_id": "chatcmpl-tool-auto",
            "error": None,
            "stream_finish_reason": "tool_calls",
            "prompt_tokens": 40996,
            "cached_tokens": 40939,
            "new_prefill_tokens": 57,
            "completion_tokens": 85,
            "ttft_s": 1.44,
            "prompt_state_unattributed_time_s": 0.0,
            "decode_tok_s": 176.97,
            "postcommit_wait_s": 0.0,
            "tool_call_emitted": True,
            **tool_snapshot,
        },
    ]
    if include_followup:
        followup: dict[str, Any] = {
            "kind": "tool_result_auto",
            "response_id": "chatcmpl-tool-result",
            "error": None,
            "stream_finish_reason": "stop",
            "prompt_tokens": 41103,
            "cached_tokens": 41081,
            "new_prefill_tokens": 22,
            "completion_tokens": 4,
            "ttft_s": 0.57,
            "prompt_state_unattributed_time_s": 0.0,
            "decode_tok_s": 90.06,
            "postcommit_wait_s": 0.0,
        }
        if followup_overrides:
            followup.update(followup_overrides)
        turns.append(followup)
    if include_forced:
        turns.append(
            {
                "kind": "tool_call_forced",
                "response_id": "chatcmpl-tool-forced",
                "error": None,
                "stream_finish_reason": "tool_calls" if forced_emitted else "stop",
                "prompt_tokens": 41147,
                "cached_tokens": 41107,
                "new_prefill_tokens": 40,
                "completion_tokens": 123,
                "ttft_s": 0.41,
                "prompt_state_unattributed_time_s": 0.0,
                "decode_tok_s": 122.20,
                "postcommit_wait_s": 0.0,
                "tool_call_emitted": forced_emitted,
            }
        )
        if forced_emitted and include_forced_followup:
            turns.append(
                {
                    "kind": "tool_result_forced",
                    "response_id": "chatcmpl-tool-result-forced",
                    "error": None,
                    "stream_finish_reason": "stop",
                    "prompt_tokens": 41292,
                    "cached_tokens": 41270,
                    "new_prefill_tokens": 22,
                    "completion_tokens": 6,
                    "ttft_s": 0.38,
                    "prompt_state_unattributed_time_s": 0.0,
                    "decode_tok_s": 84.22,
                    "postcommit_wait_s": 0.0,
                }
            )
    return turns


def test_final_snapshot_accepts_direct_generation_final_mode():
    gate = _load_gate_module()
    report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "generation_final_exact",
                "final_snapshot_stored": True,
                "final_snapshot_reason": None,
            }
        )
    }
    assert gate.judge(report, _default_args()) == []


def test_final_snapshot_accepts_after_response_with_resolved_generation_final():
    gate = _load_gate_module()
    report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
                "final_snapshot_committed_mode": "generation_final_exact",
                "final_snapshot_committed_stored": True,
                "final_snapshot_committed_reason": None,
            }
        )
    }
    assert gate.judge(report, _default_args()) == []


def test_final_snapshot_fails_when_resolved_postcommit_fell_back_to_async_pending():
    gate = _load_gate_module()
    report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
                "final_snapshot_committed_mode": "async_pending",
                "final_snapshot_committed_stored": False,
                "final_snapshot_committed_reason": "retokenize_fallback",
            }
        )
    }
    failures = gate.judge(report, _default_args())
    assert len(failures) == 1
    assert failures[0]["gate"] == "final_snapshot"
    assert failures[0]["mode"] == "async_pending"
    assert failures[0]["reason"] == "retokenize_fallback"


def test_final_snapshot_uses_followup_response_tail_wait_outcome():
    gate = _load_gate_module()
    picked = gate._pick(
        {
            "session_postcommit_snapshot": {
                "stored": None,
                "mode": "after_response",
                "reason": "terminal_frame_before_commit",
            },
            "response_tail_wait": {
                "finished": True,
                "waited_s": 0.02,
                "tail": {
                    "session_postcommit_snapshot": {
                        "stored": True,
                        "mode": "generation_final_prefix",
                        "reason": None,
                    }
                },
            },
        }
    )
    assert picked["previous_turn_snapshot_mode"] == "generation_final_prefix"

    ok_report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            followup_overrides={
                "previous_turn_snapshot_mode": "generation_final_prefix",
                "previous_turn_snapshot_stored": True,
            },
        )
    }
    assert gate.judge(ok_report, _default_args()) == []

    bad_report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            followup_overrides={
                "previous_turn_snapshot_mode": "failed",
                "previous_turn_snapshot_stored": False,
                "previous_turn_snapshot_reason": "commit_error",
            },
        )
    }
    failures = gate.judge(bad_report, _default_args())
    assert [f["gate"] for f in failures] == ["final_snapshot"]
    assert failures[0]["mode"] == "failed"
    assert failures[0]["reason"] == "commit_error"


def test_final_snapshot_accepts_recorded_sse_only_after_response_when_followup_banked():
    """Re-judging the v3.0.0 recorded agent_session_gate.json payload passes
    because tool_result_auto restored 41081/41103 tokens (>= 40996 tool prompt)
    with 0.0s postcommit wait."""
    gate = _load_gate_module()
    report = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            }
        )
    }
    assert gate.judge(report, _default_args()) == []


def test_final_snapshot_rejects_after_response_if_followup_missed_bank_or_wrong_reason():
    gate = _load_gate_module()

    # Follow-up did not restore past tool_call_auto's prompt (whole-turn re-prefill).
    missed_bank = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            followup_overrides={
                "cached_tokens": 1000,
                "new_prefill_tokens": 40103,
            },
        )
    }
    gates = [f["gate"] for f in gate.judge(missed_bank, _default_args())]
    assert "final_snapshot" in gates
    assert "bank_hit" in gates

    # Missing follow-up turn fails both tool_call_emitted and final_snapshot.
    no_followup = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            include_followup=False,
        )
    }
    no_followup_gates = [f["gate"] for f in gate.judge(no_followup, _default_args())]
    assert "tool_call_emitted" in no_followup_gates
    assert "final_snapshot" in no_followup_gates

    # Unrecognized reason or direct async_pending still fails loudly.
    wrong_reason = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "unexpected_deferral",
            }
        )
    }
    assert [f["gate"] for f in gate.judge(wrong_reason, _default_args())] == ["final_snapshot"]

    direct_async = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "async_pending",
                "final_snapshot_stored": False,
                "final_snapshot_reason": "missing_generation_final_state",
            }
        )
    }
    assert [f["gate"] for f in gate.judge(direct_async, _default_args())] == ["final_snapshot"]


def test_final_snapshot_rejects_generation_final_when_not_stored_or_skipped():
    gate = _load_gate_module()

    # Direct generation_final_exact with stored=False and sessionbank_snapshot_skipped MUST fail.
    direct_skipped = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "generation_final_exact",
                "final_snapshot_stored": False,
                "final_snapshot_reason": "sessionbank_snapshot_skipped",
            }
        )
    }
    failures = gate.judge(direct_skipped, _default_args())
    assert [f["gate"] for f in failures] == ["final_snapshot"]
    assert failures[0]["stored"] is False
    assert failures[0]["reason"] == "sessionbank_snapshot_skipped"

    # Committed receipt with generation_final_exact + stored=False MUST fail.
    committed_skipped = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
                "final_snapshot_committed_mode": "generation_final_exact",
                "final_snapshot_committed_stored": False,
                "final_snapshot_committed_reason": "sessionbank_snapshot_skipped",
            }
        )
    }
    failures = gate.judge(committed_skipped, _default_args())
    assert [f["gate"] for f in failures] == ["final_snapshot"]
    assert failures[0]["stored"] is False

    # Followup response_tail_wait receipt with stored=False MUST fail.
    tail_skipped = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            followup_overrides={
                "previous_turn_snapshot_mode": "generation_final_exact",
                "previous_turn_snapshot_stored": False,
                "previous_turn_snapshot_reason": "skipped",
            },
        )
    }
    assert [f["gate"] for f in gate.judge(tail_skipped, _default_args())] == ["final_snapshot"]

    # Even if stored=True, explicit skipped/failed reason MUST fail.
    reason_failed = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "generation_final_exact",
                "final_snapshot_stored": True,
                "final_snapshot_reason": "failed",
            }
        )
    }
    assert [f["gate"] for f in gate.judge(reason_failed, _default_args())] == ["final_snapshot"]


def test_final_snapshot_rejects_equal_cached_length_without_receipt_and_live_missing_receipt():
    gate = _load_gate_module()

    # Follow-up cached_tokens == tool_call_auto prompt_tokens covers NONE of the
    # generated tool call and MUST fail without a stored receipt.
    equal_prefix = {
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
            },
            followup_overrides={
                "prompt_tokens": 41103,
                "cached_tokens": 40996,  # equals tool_call_auto prompt_tokens
                "new_prefill_tokens": 107,
            },
        )
    }
    failures = gate.judge(equal_prefix, _default_args())
    assert [f["gate"] for f in failures] == ["final_snapshot"]

    # On a live gate run (where /metrics is queried), a missing committed receipt
    # MUST fail even when follow_cached > tool_prompt.
    live_unverified = {
        "live_gate": True,
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
                "final_snapshot_receipt_queried": True,
            }
        ),
    }
    failures = gate.judge(live_unverified, _default_args())
    assert [f["gate"] for f in failures] == ["final_snapshot"]
    assert failures[0]["reason"] == "missing_committed_snapshot_receipt"

    # A live gate WITH a resolved stored=True generation_final receipt PASSES.
    live_verified = {
        "live_gate": True,
        "turns": _base_turns(
            tool_snapshot={
                "final_snapshot_mode": "after_response",
                "final_snapshot_stored": None,
                "final_snapshot_reason": "terminal_frame_before_commit",
                "final_snapshot_receipt_queried": True,
                "final_snapshot_committed_mode": "generation_final_exact",
                "final_snapshot_committed_stored": True,
                "final_snapshot_committed_reason": None,
            }
        ),
    }
    assert gate.judge(live_verified, _default_args()) == []


def test_prose_only_zero_tool_call_run_fails_gate(monkeypatch):
    """Reproduce a live run where both auto and forced tool prompts reply in prose."""
    gate = _load_gate_module()

    class _ProseClient:
        def __init__(self, base_url, model, session_id, timeout_s):
            self.model = model or "test-model"
            self._n = 0

        def turn(self, messages, *, reasoning_effort, tool_choice="auto"):
            self._n += 1
            is_cold = self._n == 1
            prompt_tokens = 40500 + self._n * 40
            cached_tokens = 0 if is_cold else prompt_tokens - 20
            return {
                "request_id": f"req-{self._n}",
                "response_id": f"chatcmpl-{self._n}",
                "wall_s": 0.5,
                "wall_ttft_s": 0.2,
                "content": "Here is the HTML in prose instead of calling write.",
                "reasoning": "",
                "tool_calls": [],
                "finish_reason": "stop",
                "error": None,
                "stats": {
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "new_prefill_tokens": prompt_tokens - cached_tokens,
                    "completion_tokens": 80,
                    "ttft_s": 0.2,
                    "prompt_state_unattributed_time_s": 0.0,
                    "decode_tok_s": 100.0,
                    "postcommit_wait": {"elapsed_s": 0.0},
                    "session_postcommit_snapshot": {
                        "mode": "generation_final_exact",
                        "stored": True,
                        "reason": None,
                    },
                },
            }

    monkeypatch.setattr(gate, "Client", _ProseClient)
    monkeypatch.setattr(gate, "_corpus", lambda *_a, **_kw: "def foo(): return 1\n")
    run_args = argparse.Namespace(
        base_url="http://127.0.0.1:8000",
        model="test-model",
        context_tokens=100,
        chars_per_token=3.9,
        corpus_root=None,
        warm_turns=1,
        reasoning_effort="low",
        timeout_s=30.0,
    )
    report = gate.run(run_args)
    by_kind = {t["kind"]: t for t in report["turns"]}
    assert by_kind["tool_call_auto"]["tool_call_emitted"] is False
    assert by_kind["tool_call_forced"]["tool_call_emitted"] is False
    assert "tool_result_auto" not in by_kind
    assert "tool_result_forced" not in by_kind

    failures = gate.judge(report, _default_args())
    emitted_failures = [f for f in failures if f["gate"] == "tool_call_emitted"]
    assert {f["turn"] for f in emitted_failures} == {"tool_call_auto", "tool_call_forced"}
    assert all(f["reason"] == "no_tool_call_emitted" for f in emitted_failures)


def test_tool_call_emitted_gate_rejects_missing_forced_or_missing_followup():
    gate = _load_gate_module()
    good_snapshot = {
        "final_snapshot_mode": "generation_final_exact",
        "final_snapshot_stored": True,
        "final_snapshot_reason": None,
    }

    # Forced round emitted prose -> MUST fail.
    forced_prose = {
        "live_gate": True,
        "turns": _base_turns(tool_snapshot=good_snapshot, forced_emitted=False),
    }
    failures = gate.judge(forced_prose, _default_args())
    assert [(f["gate"], f["turn"], f["reason"]) for f in failures] == [
        ("tool_call_emitted", "tool_call_forced", "no_tool_call_emitted")
    ]

    # Forced round emitted a call but lacks tool_result_forced -> MUST fail.
    missing_forced_result = {
        "live_gate": True,
        "turns": _base_turns(tool_snapshot=good_snapshot, include_forced_followup=False),
    }
    failures = gate.judge(missing_forced_result, _default_args())
    assert [(f["gate"], f["turn"], f["reason"]) for f in failures] == [
        ("tool_call_emitted", "tool_call_forced", "missing_tool_result_turn")
    ]

    # Live gate missing tool_call_forced completely -> MUST fail.
    missing_forced_turn = {
        "live_gate": True,
        "turns": _base_turns(tool_snapshot=good_snapshot, include_forced=False),
    }
    failures = gate.judge(missing_forced_turn, _default_args())
    assert [(f["gate"], f["turn"], f["reason"]) for f in failures] == [
        ("tool_call_emitted", "tool_call_forced", "missing_tool_call_turn")
    ]
