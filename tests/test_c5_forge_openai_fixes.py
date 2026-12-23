"""Targeted CPU unit tests for C5 Forge and OpenAI server fixes (#4, #6, #14, #17)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mtplx.commands.forge as forge  # noqa: E402
import mtplx.hf_loader as hf_loader  # noqa: E402
from mtplx.server import openai  # noqa: E402
from mtplx.server.openai import (  # noqa: E402
    _OPENAI_BRIDGE_MODE,
    _DashboardDecodeProgress,
    _record_synthesized_completion_if_unrecorded,
    _redact_request_log_record,
    create_app,
    parse_args,
)
from test_server_openai import _fake_streaming_session_state  # noqa: E402

INKLING_SOURCE = "thinkingmachines/Inkling-2-Mini"
INKLING_QUALITY_REPO = "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
INKLING_QUALITY_STAMP = {
    "display_name": "Inkling 2 Mini Optimized Quality",
    "recipe": "quality",
    "source": INKLING_SOURCE,
}
INKLING_RESEARCH_STAMP = {
    "display_name": "Inkling 2 Mini Research Q8 Experts",
    "recipe": "research-all-q8",
    "source": INKLING_SOURCE,
}


def _write_complete_pack(path: Path, stamp: dict | None = None, *, with_tokenizer: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type": "inkling2_loop"}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    if with_tokenizer:
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    if stamp is not None:
        (path / "mtplx-pack.json").write_text(json.dumps(stamp), encoding="utf-8")
    return path


def _state_with_durable_log(tmp_path: Path, *, filename: str = "request-log.jsonl"):
    state = _fake_streaming_session_state()
    log_path = tmp_path / filename
    state.args.request_log_jsonl = str(log_path)
    return state, log_path


def _read_jsonl(path: Path) -> list[dict]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


# ---------------------------------------------------------------------------
# Finding #4: Forge fallback resolver repository identity validation
# ---------------------------------------------------------------------------


def test_forge_fallback_rejects_mismatched_research_inkling_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    default_models = fake_home / ".mtplx" / "models"
    external_root = tmp_path / "external_models"
    external_root.mkdir(parents=True)

    # Plant research builds under both candidate folder names in ~/.mtplx/models.
    _write_complete_pack(
        default_models / "Inkling-2-Mini-MTPLX-Optimized-Quality",
        INKLING_RESEARCH_STAMP,
    )
    _write_complete_pack(
        default_models / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
        INKLING_RESEARCH_STAMP,
    )
    # Also plant a mismatched research snapshot in a shared HF hub cache.
    hf_hub = fake_home / ".cache" / "huggingface" / "hub"
    _write_complete_pack(
        hf_hub / "models--Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality" / "snapshots" / "deadbeef",
        INKLING_RESEARCH_STAMP,
        with_tokenizer=True,
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(external_root))
    monkeypatch.delenv("MTPLX_MODEL_DIRS", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda repo_id: None)
    monkeypatch.setattr(forge, "_candidate_hf_hub_cache_dirs", lambda: [hf_hub])

    assert forge._already_downloaded_source(INKLING_QUALITY_REPO, model_root=external_root) is None


def test_forge_fallback_rejects_bare_and_fp16_sibling_under_bf16_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    default_models = fake_home / ".mtplx" / "models"
    external_root = tmp_path / "external_models"
    external_root.mkdir(parents=True)

    # Bare folder with no mtplx-pack.json under safe name, FP16 sibling under bare name.
    _write_complete_pack(
        default_models / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
        None,
    )
    _write_complete_pack(
        default_models / "Inkling-2-Mini-MTPLX-Optimized-Quality",
        {
            **INKLING_QUALITY_STAMP,
            "display_name": "Inkling 2 Mini Optimized Quality FP16",
            "precision_variant": "fp16",
        },
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(external_root))
    monkeypatch.delenv("MTPLX_MODEL_DIRS", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda repo_id: None)
    monkeypatch.setattr(forge, "_candidate_hf_hub_cache_dirs", lambda: [])

    assert forge._already_downloaded_source(INKLING_QUALITY_REPO, model_root=external_root) is None


def test_forge_fallback_accepts_verified_published_pack_beside_research_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    default_models = fake_home / ".mtplx" / "models"
    external_root = tmp_path / "external_models"
    external_root.mkdir(parents=True)

    # Research pack sits at the bare name while the valid published pack sits at safe name.
    _write_complete_pack(
        default_models / "Inkling-2-Mini-MTPLX-Optimized-Quality",
        INKLING_RESEARCH_STAMP,
    )
    valid_pack = _write_complete_pack(
        default_models / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
        INKLING_QUALITY_STAMP,
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    # Force the fallback path explicitly to prove fallback itself validates identity.
    monkeypatch.setattr(
        hf_loader,
        "resolve_model_path",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError("forced fallback")),
    )
    monkeypatch.setattr(forge, "_candidate_hf_hub_cache_dirs", lambda: [])

    resolved = forge._already_downloaded_source(INKLING_QUALITY_REPO, model_root=external_root)
    assert resolved == (valid_pack, "")


def test_forge_fallback_rejects_mismatched_hub_snapshot_even_if_returned_by_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    hf_hub = fake_home / ".cache" / "huggingface" / "hub"
    bad_snap = _write_complete_pack(
        hf_hub / "models--Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality" / "snapshots" / "abc123",
        INKLING_RESEARCH_STAMP,
        with_tokenizer=True,
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(
        hf_loader,
        "resolve_model_path",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError("forced fallback")),
    )
    monkeypatch.setattr(forge, "_candidate_hf_hub_cache_dirs", lambda: [hf_hub])
    # Even if resolve_hf_repo_snapshot returns a mismatched snapshot, the identity check blocks it.
    monkeypatch.setattr(hf_loader, "resolve_hf_repo_snapshot", lambda *_args, **_kwargs: bad_snap)

    assert forge._already_downloaded_source(INKLING_QUALITY_REPO) is None


# ---------------------------------------------------------------------------
# Finding #6: Forge Inkling dflash2_verify_* / dflash2_draft_* lifecycle allowlist
# ---------------------------------------------------------------------------


def test_forge_family_verify_accepts_healthy_inkling_dflash2_lifecycle_counters() -> None:
    # Matches the recorded Inkling 2 Mini Bare-Speed BF16 Lossless turn (99.3993% native).
    summary = forge._validate_family_serve_native_health(
        health={"native_engine_active": True},
        spec_samples=[
            {
                "native_round_pct": 99.3993,
                "draft_native_pct": 100.0,
                "verify_native_pct": 99.3993,
                "verify_total_rounds": 6326,
                "decline_counters": {
                    "dflash2_verify_key_new": 5,
                    "dflash2_verify_recording": 16,
                    "dflash2_verify_verifying": 12,
                    "dflash2_verify_warming": 5,
                },
            }
        ],
    )
    assert summary["native_engine_active"] is True
    assert summary["unexpected_decline_counters"] == {}
    assert summary["native_round_pct"] == pytest.approx(99.3993)
    assert summary["decline_counters"]["dflash2_verify_recording"] == 16


def test_forge_family_verify_accepts_draft_and_native_site_prefixed_lifecycle_counters() -> None:
    summary = forge._validate_family_serve_native_health(
        health={
            "native_engine_active": True,
            "decline_counters": {
                "dflash2_draft_key_new": 1,
                "dflash2_draft_recording": 2,
                "dflash2_draft_warming": 2,
                "dflash2_draft_verifying": 1,
                "native_site:dflash2_verify_recording": 1,
                "native_site:dflash2_draft_warming": 1,
            },
        },
        spec_samples=[
            {
                "native_round_pct": 98.5,
                "verify_total_rounds": 400,
                "decline_counters": {
                    "dflash2_verify_key_new": 1,
                    "dflash2_verify_warming": 1,
                },
            }
        ],
    )
    assert summary["unexpected_decline_counters"] == {}
    assert summary["native_round_pct"] == pytest.approx(98.5)


@pytest.mark.parametrize(
    "bad_reason",
    [
        "dflash2_verify_signature_unstable",
        "dflash2_verify_non_native",
        "dflash2_verify_width",
        "dflash2_verify_recording_failed",
        "dflash2_draft_batch_multi_slot_eager",
        "dflash2_draft_non_native",
        "other_site:recording",
    ],
)
def test_forge_family_verify_rejects_genuine_dflash2_refusals(bad_reason: str) -> None:
    with pytest.raises(forge.ForgeError, match=bad_reason):
        forge._validate_family_serve_native_health(
            health={"native_engine_active": True},
            spec_samples=[
                {
                    "native_round_pct": 99.9,
                    "verify_total_rounds": 1000,
                    "decline_counters": {
                        "dflash2_verify_key_new": 1,
                        bad_reason: 1,
                    },
                }
            ],
        )


def test_forge_family_verify_keeps_95_percent_floor_enforced_with_benign_lifecycle() -> None:
    with pytest.raises(forge.ForgeError, match=r"native_round_pct=84\.2% < 95\.0%"):
        forge._validate_family_serve_native_health(
            health={"native_engine_active": True},
            spec_samples=[
                {
                    "native_round_pct": 84.2105,
                    "draft_native_pct": 100.0,
                    "verify_native_pct": 84.2105,
                    "verify_total_rounds": 38,
                    "decline_counters": {
                        "dflash2_verify_key_new": 2,
                        "dflash2_verify_recording": 2,
                        "dflash2_verify_verifying": 1,
                        "dflash2_verify_warming": 1,
                    },
                }
            ],
        )


def test_forge_family_verify_accepts_cold_start_request_start_and_still_rejects_fallbacks() -> None:
    """Issue #750: cold-start request_start passes while real fallbacks & <95% native fail closed."""
    summary = forge._validate_family_serve_native_health(
        health={
            "native_engine_active": True,
            "decline_counters": {
                "request_start": 1,
                "native_site:request_start": 1,
                "dflash2_draft_request_start": 1,
                "dflash2_verify_request_start": 1,
                "block_draft_propose_request_start": 1,
                "block_draft_verify_request_start": 1,
            },
        },
        spec_samples=[
            {
                "native_round_pct": 98.5,
                "draft_native_pct": 99.0,
                "verify_native_pct": 98.5,
                "verify_total_rounds": 200,
                "decline_counters": {
                    "request_start": 1,
                    "warming": 1,
                    "recording": 1,
                    "verifying": 1,
                },
            }
        ],
    )
    assert summary["native_engine_active"] is True
    assert summary["unexpected_decline_counters"] == {}
    assert summary["native_round_pct"] == pytest.approx(98.5)

    for bad_key in (
        "other_site:request_start",
        "block_draft_verify_eager",
        "block_draft_propose_eager",
        "block_draft_verify_state_shared",
        "state_shared",
    ):
        with pytest.raises(forge.ForgeError, match=bad_key):
            forge._validate_family_serve_native_health(
                health={"native_engine_active": True},
                spec_samples=[
                    {
                        "native_round_pct": 99.5,
                        "verify_total_rounds": 200,
                        "decline_counters": {"request_start": 1, bad_key: 1},
                    }
                ],
            )

    with pytest.raises(forge.ForgeError, match=r"native_round_pct=80\.0% < 95\.0%"):
        forge._validate_family_serve_native_health(
            health={"native_engine_active": True},
            spec_samples=[
                {
                    "native_round_pct": 80.0,
                    "verify_total_rounds": 10,
                    "decline_counters": {"request_start": 2},
                }
            ],
        )


# ---------------------------------------------------------------------------
# Finding #14: Redact stop text in durable JSONL & neutral bridge label
# ---------------------------------------------------------------------------


def test_redactor_hashes_stop_sequence_matched_and_matched_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MTPLX_REQUEST_LOG_CONTENT", raising=False)
    log_path = tmp_path / "stop-privacy.jsonl"
    args = parse_args(["--warmup-tokens", "0", "--request-log-jsonl", str(log_path)])
    state = SimpleNamespace(args=args, last_metrics=[])

    secret_stop = "AlicePrivateParticipant:"
    secret_alt = "BobPrivateStopToken"
    recorded = _record_synthesized_completion_if_unrecorded(
        state,
        response_id="req-stop-redact-1",
        session_id="sess-1",
        generated={
            "completion_tokens": 8,
            "finish_reason": "stop",
            "stats": {
                "stop_sequence_hit": True,
                "stop_sequence_matched": secret_stop,
                "matched_stop": secret_alt,
                "openai_bridge_mode": _OPENAI_BRIDGE_MODE,
            },
        },
        prompt_tokens=10,
        stream_started_s=100.0,
        request_observability={"request_last_user_preview": "SecretPromptPreview"},
        mode="nonstream",
    )
    assert recorded is True
    raw_text = log_path.read_text(encoding="utf-8")
    assert secret_stop not in raw_text
    assert secret_alt not in raw_text
    assert "SecretPromptPreview" not in raw_text

    rows = _read_jsonl(log_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["stop_sequence_matched"].startswith("sha256:")
    assert row["matched_stop"].startswith("sha256:")
    assert row["request_last_user_preview"].startswith("sha256:")
    assert row["stop_sequence_matched"] == _redact_request_log_record(
        {"stop_sequence_matched": secret_stop}
    )["stop_sequence_matched"]
    assert row["openai_bridge_mode"] == "structured_tool_bridge"
    # In-RAM ring keeps literal values for live dashboard debugging.
    assert state.last_metrics[-1]["stop_sequence_matched"] == secret_stop
    assert state.last_metrics[-1]["matched_stop"] == secret_alt

    # Opting in preserves literal stop text.
    monkeypatch.setenv("MTPLX_REQUEST_LOG_CONTENT", "1")
    assert _redact_request_log_record({"stop_sequence_matched": secret_stop}) == {
        "stop_sequence_matched": secret_stop
    }


def test_chat_stop_endpoints_emit_neutral_bridge_label_and_redacted_durable_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MTPLX_REQUEST_LOG_CONTENT", raising=False)
    state, log_path = _state_with_durable_log(tmp_path)
    client = TestClient(create_app(state))
    secret_stop = "USER_SECRET_MARKER"

    def fake_run_generation(_state, _prompt_ids, **kwargs):
        token_callback = kwargs["token_callback"]
        token_callback([ord(c) for c in "Hello "])
        token_callback([ord(c) for c in f"{secret_stop}\n"])
        raise AssertionError("stop match must abort generation")

    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)

    resp = client.post(
        "/v1/chat/completions",
        headers={
            "x-mtplx-cache-mode": "bypass",
            "x-mtplx-allow-client-controls": "1",
        },
        json={
            "messages": [{"role": "user", "content": "Say hello"}],
            "enable_thinking": False,
            "max_tokens": 32,
            "stop": [secret_stop],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    # Caller response keeps literal stop string per OpenAI/Anthropic contract.
    assert body["mtplx_stats"]["stop_sequence_matched"] == secret_stop
    assert body["mtplx_stats"]["openai_bridge_mode"] == "structured_tool_bridge"

    # Durable JSONL redacts literal stop text and carries the neutral bridge label.
    raw_log = log_path.read_text(encoding="utf-8")
    assert secret_stop not in raw_log
    rows = _read_jsonl(log_path)
    assert len(rows) == 1
    assert rows[0]["stop_sequence_matched"].startswith("sha256:")
    assert rows[0]["openai_bridge_mode"] == "structured_tool_bridge"
    assert rows[0]["openai_bridge_policy_version"].startswith("structured_tool_bridge:")


def test_chat_stream_stop_endpoint_redacts_durable_receipt_and_uses_neutral_bridge_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MTPLX_REQUEST_LOG_CONTENT", raising=False)
    state, log_path = _state_with_durable_log(tmp_path, filename="stream-stop.jsonl")
    state.args.stream_interval = 1
    client = TestClient(create_app(state))
    secret_stop = "STREAM_SECRET_PARTICIPANT:"

    def fake_run_generation(_state, _prompt_ids, **kwargs):
        token_callback = kwargs["token_callback"]
        cancel_event = kwargs["cancel_event"]
        token_callback([ord(c) for c in "Hello "])
        token_callback([ord(c) for c in f"{secret_stop}\n"])
        assert cancel_event.wait(timeout=2.0), "stream stop must cancel worker"
        raise openai._StreamCancelled("stop_sequence")

    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)

    resp = client.post(
        "/v1/chat/completions",
        headers={
            "x-mtplx-cache-mode": "bypass",
            "x-mtplx-allow-client-controls": "1",
        },
        json={
            "messages": [{"role": "user", "content": "Say hello"}],
            "enable_thinking": False,
            "stream": True,
            "max_tokens": 32,
            "stop": [secret_stop],
        },
    )
    assert resp.status_code == 200
    payloads = [
        json.loads(line[len("data: ") :])
        for line in resp.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    final = [p for p in payloads if p["choices"][0].get("finish_reason")]
    assert len(final) == 1
    assert final[0]["mtplx_stats"]["stop_sequence_matched"] == secret_stop
    assert final[0]["mtplx_stats"]["openai_bridge_mode"] == "structured_tool_bridge"

    raw_log = log_path.read_text(encoding="utf-8")
    assert secret_stop not in raw_log
    rows = _read_jsonl(log_path)
    assert len(rows) == 1
    assert rows[0]["stop_sequence_matched"].startswith("sha256:")
    assert rows[0]["openai_bridge_mode"] == "structured_tool_bridge"


# ---------------------------------------------------------------------------
# Finding #17: Honest decode_tok_s on synthesized nonstream stop receipts
# ---------------------------------------------------------------------------


def test_synthesized_receipt_does_not_label_whole_request_rate_as_decode_tok_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "decode-honesty.jsonl"
    args = parse_args(["--warmup-tokens", "0", "--request-log-jsonl", str(log_path)])
    state = SimpleNamespace(args=args, last_metrics=[])

    # No token_times (whole-request elapsed=5.0s, 10 tokens => end-to-end 2.0 tok/s).
    monkeypatch.setattr(openai.time, "perf_counter", lambda: 105.0)
    ok = _record_synthesized_completion_if_unrecorded(
        state,
        response_id="req-no-decode-span",
        session_id=None,
        generated={"completion_tokens": 10, "finish_reason": "stop", "stats": {}},
        prompt_tokens=500,
        stream_started_s=100.0,
        request_observability={},
        token_times=None,
        mode="nonstream",
    )
    assert ok is True
    row = _read_jsonl(log_path)[-1]
    assert row["decode_tok_s"] is None
    assert row["tok_s"] == pytest.approx(2.0)
    assert row["request_tok_s"] == pytest.approx(2.0)

    # Single token timestamp (stop hit on first batch: ttft known, decode interval unavailable).
    ok2 = _record_synthesized_completion_if_unrecorded(
        state,
        response_id="req-single-token-ts",
        session_id=None,
        generated={"completion_tokens": 6, "finish_reason": "stop", "stats": {}},
        prompt_tokens=500,
        stream_started_s=100.0,
        request_observability={},
        token_times=(104.5,),
        mode="nonstream",
    )
    assert ok2 is True
    row2 = _read_jsonl(log_path)[-1]
    assert row2["ttft_s"] == pytest.approx(4.5)
    assert row2["decode_tok_s"] is None
    assert row2["tok_s"] == pytest.approx(6.0 / 5.0)
    assert row2["request_tok_s"] == pytest.approx(6.0 / 5.0)


def test_synthesized_receipt_uses_actual_token_span_for_decode_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "decode-span.jsonl"
    args = parse_args(["--warmup-tokens", "0", "--request-log-jsonl", str(log_path)])
    state = SimpleNamespace(args=args, last_metrics=[])

    # 9s prefill/queueing + 1s decode for 11 tokens => end-to-end 1.1 tok/s, decode 10.0 tok/s.
    monkeypatch.setattr(openai.time, "perf_counter", lambda: 110.0)
    ok = _record_synthesized_completion_if_unrecorded(
        state,
        response_id="req-real-decode-span",
        session_id=None,
        generated={"completion_tokens": 11, "finish_reason": "stop", "stats": {}},
        prompt_tokens=4096,
        stream_started_s=100.0,
        request_observability={},
        token_times=(109.0, 110.0),
        mode="nonstream",
    )
    assert ok is True
    row = _read_jsonl(log_path)[-1]
    assert row["ttft_s"] == pytest.approx(9.0)
    assert row["decode_elapsed_s"] == pytest.approx(1.0)
    assert row["decode_tok_s"] == pytest.approx(10.0)
    assert row["tok_s"] == pytest.approx(1.1)
    assert row["request_tok_s"] == pytest.approx(1.1)


def test_dashboard_decode_progress_token_span_times() -> None:
    state = _fake_streaming_session_state()
    progress = _DashboardDecodeProgress(state, "req-progress-span")
    assert progress.token_span_times() == ()

    progress.on_tokens(4, 200.0, session_id=None)
    assert progress.token_span_times() == (200.0,)

    progress.on_tokens(4, 200.0, session_id=None)
    assert progress.token_span_times() == (200.0,)

    progress.on_tokens(3, 200.5, session_id=None)
    assert progress.token_span_times() == (200.0, 200.5)


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/completions"])
def test_nonstream_stop_endpoints_record_honest_decode_tok_s(
    endpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, log_path = _state_with_durable_log(tmp_path)
    client = TestClient(create_app(state))

    # Case 1: single batch hits stop immediately -> no decode interval -> decode_tok_s is None.
    def fake_single_batch(_state, _prompt_ids, **kwargs):
        kwargs["token_callback"]([ord(c) for c in "Hello STOP\n"])
        raise AssertionError("stop match must abort generation")

    monkeypatch.setattr(openai, "_run_generation", fake_single_batch)
    payload = (
        {
            "messages": [{"role": "user", "content": "Say hello"}],
            "enable_thinking": False,
            "max_tokens": 32,
            "stop": ["STOP"],
        }
        if endpoint == "/v1/chat/completions"
        else {
            "prompt": "Say hello",
            "max_tokens": 32,
            "stop": ["STOP"],
        }
    )
    resp1 = client.post(
        endpoint,
        headers={
            "x-mtplx-cache-mode": "bypass",
            "x-mtplx-allow-client-controls": "1",
        },
        json=payload,
    )
    assert resp1.status_code == 200
    row1 = _read_jsonl(log_path)[-1]
    assert row1["decode_tok_s"] is None
    assert row1["tok_s"] > 0.0
    assert row1["request_tok_s"] == pytest.approx(row1["tok_s"])

    # Case 2: two batches separated by real time -> decode_tok_s reflects decode span, not whole request.
    clock = {"t": 1000.0}
    monkeypatch.setattr(openai.time, "perf_counter", lambda: clock["t"])

    def fake_two_batches(_state, _prompt_ids, **kwargs):
        # Simulate 4.0s prefill before first batch, then 0.5s decode to second batch.
        clock["t"] = 1004.0
        kwargs["token_callback"]([ord(c) for c in "Hello "])
        clock["t"] = 1004.5
        kwargs["token_callback"]([ord(c) for c in "STOP\n"])
        raise AssertionError("stop match must abort generation")

    monkeypatch.setattr(openai, "_run_generation", fake_two_batches)
    resp2 = client.post(
        endpoint,
        headers={
            "x-mtplx-cache-mode": "bypass",
            "x-mtplx-allow-client-controls": "1",
        },
        json=payload,
    )
    assert resp2.status_code == 200
    row2 = _read_jsonl(log_path)[-1]
    total_tokens = len("Hello ") + len("STOP\n")  # 11 tokens
    # The timestamp of the first batch is the start of the measured interval.
    expected_decode = len("STOP\n") / 0.5
    expected_e2e = total_tokens / 4.5  # 2.444... tok/s
    assert row2["ttft_s"] == pytest.approx(4.0)
    assert row2["decode_tok_s"] == pytest.approx(expected_decode)
    assert resp2.json()["mtplx_stats"]["decode_tok_s"] == pytest.approx(expected_decode)
    assert resp2.json()["timings"]["predicted_per_second"] == pytest.approx(expected_decode)
    assert row2["tok_s"] == pytest.approx(expected_e2e)
    assert row2["request_tok_s"] == pytest.approx(expected_e2e)
