"""Client controls (logit_bias, min_p, repetition_penalty) route to AR in MTP mode.

generate_mtpk's MTP loop never reads them, and the block drafter declines them
and falls back to that loop. So _run_generation_dispatched must send these
requests to the AR lane (generate_ar applies them with ClientControlledDraw)
and stamp mtp_disabled_reason="client_controls". A plain request stays on MTP.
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
def test_client_controls_force_ar_in_mtp_mode(monkeypatch, sent):
    seen = _dispatch(monkeypatch, _serial_mtp_state(), client_controls=parse_client_controls(**sent))

    assert seen["generation_mode"] == "ar"
    lane = seen["request_observability"]
    assert lane["mtp_disabled_reason"] == "client_controls"
    assert lane["scheduler_lane"] == "solo_client_controls"
    assert lane["ar_batch_bypass_reason"] == "client_controls"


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
