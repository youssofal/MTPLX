"""Client controls (logit_bias, min_p, repetition_penalty) keep drafting on every model whose drafted rounds apply them.

The block drafter's check, the shared loop of the models' own draft heads and Inkling's loop do. Gemma 4's own loop
never reads them: _run_generation_dispatched sends those requests to plain decoding, which does, and says so with
mtp_disabled_reason="client_controls".
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from mtplx.sampling import parse_client_controls  # noqa: E402
from mtplx.server import openai  # noqa: E402
from tests.test_server_openai import _fake_state  # noqa: E402


def _serial_mtp_state():
    state = _fake_state()
    state.args.scheduler_mode = "serial"
    state.args.generation_mode = "mtp"
    state.begin_foreground = lambda: None
    state.end_foreground = lambda: None
    return state


def _dispatch(monkeypatch, state, **extra):
    seen: dict = {}

    def solo(*_args, **kwargs):
        seen.update(kwargs)
        return {"route": "solo"}

    monkeypatch.setattr(openai, "_run_generation", solo)
    generated = openai._run_generation_dispatched(
        state, [1, 2, 3], batch_key="test.client_controls", generation_mode="mtp", **extra
    )
    assert generated == {"route": "solo"}
    return seen


@pytest.mark.parametrize(
    "sent",
    [
        {"logit_bias": {"1": -100}},
        {"repetition_penalty": 1.3},
        {"min_p": 0.1},
    ],
    ids=["logit_bias", "repetition_penalty", "min_p"],
)
def test_client_controls_keep_drafting_but_on_gemma(monkeypatch, sent):
    seen = _dispatch(monkeypatch, _serial_mtp_state(), client_controls=parse_client_controls(**sent))
    lane = seen["request_observability"]
    assert seen["generation_mode"] == "mtp" and "mtp_disabled_reason" not in lane
    assert lane["scheduler_lane"] == "solo_client_controls" and lane["ar_batch_bypass_reason"] == "client_controls"

    gemma = _serial_mtp_state()
    gemma.runtime.backend_id = "gemma4_assistant"
    seen = _dispatch(monkeypatch, gemma, client_controls=parse_client_controls(**sent))
    assert seen["generation_mode"] == "ar" and seen["request_observability"]["mtp_disabled_reason"] == "client_controls"


def test_plain_request_stays_on_mtp(monkeypatch):
    seen = _dispatch(monkeypatch, _serial_mtp_state())

    assert seen["generation_mode"] == "mtp"
    assert "mtp_disabled_reason" not in seen["request_observability"]


def test_neutral_controls_stay_on_mtp(monkeypatch):
    # An empty dict is what request_policy returns when no control was sent.
    seen = _dispatch(monkeypatch, _serial_mtp_state(), client_controls={})

    assert seen["generation_mode"] == "mtp"
    assert "mtp_disabled_reason" not in seen["request_observability"]


def test_inkling_keeps_mtp_with_client_controls(monkeypatch):
    # Inkling applies the controls in its own MTP loop
    # (models/inkling/generation.py:937), so it is not rerouted.
    state = _serial_mtp_state()
    state.runtime.backend_id = "inkling2_loop"
    seen = _dispatch(monkeypatch, state, client_controls=parse_client_controls(min_p=0.1))

    assert seen["generation_mode"] == "mtp"
    assert "mtp_disabled_reason" not in seen["request_observability"]
