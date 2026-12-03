"""Why the A3B compiled target-prefix route did not take a request.

The route is installed for the batch service (``--scheduler-mode mtp_batch``)
and takes target-prefix requests only; constrained decoding, the copy lane's
takeover, sampling penalties and image turns (its fixed caches carry no rotary
delta) run the generic route instead. Each such request names its reason in
the request log (``a3b_route_declined``) and /health counts them by reason, so
a slower route is never silent.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx import generation


@pytest.fixture(autouse=True)
def _fresh_counts(monkeypatch):
    monkeypatch.setattr(generation, "_A3B_ROUTE_DECLINES", generation.Counter())


def _reason(rt, **overrides):
    flags = dict(
        target_prefix_verify=True,
        constrained=False,
        context_copy_takeover=False,
        penalties=False,
        image_grid_positions=False,
    )
    flags.update(overrides)
    return generation._a3b_route_decline_reason(rt, **flags)


def test_an_image_turn_names_its_reason_and_is_counted():
    installed = SimpleNamespace(a3b_compiled_target_prefix_factory=object())
    assert _reason(installed, image_grid_positions=True) == "image_grid_positions"
    assert _reason(installed, penalties=True) == "sampling_penalties"
    assert _reason(installed, constrained=True, image_grid_positions=True) == "constrained_decoding"
    assert generation.a3b_route_decline_counts() == {
        "image_grid_positions": 1,
        "sampling_penalties": 1,
        "constrained_decoding": 1,
    }


def test_nothing_is_declined_where_the_route_takes_the_request_or_is_absent():
    installed = SimpleNamespace(a3b_compiled_target_prefix_factory=object())
    absent = SimpleNamespace(a3b_compiled_target_prefix_factory=None)
    assert _reason(installed) is None  # taken
    assert _reason(installed, target_prefix_verify=False, image_grid_positions=True) is None
    assert _reason(absent, image_grid_positions=True) is None  # the serial default: no route
    assert generation.a3b_route_decline_counts() == {}


def test_the_reason_reaches_the_request_log_and_health():
    from mtplx.server import openai

    assert "a3b_route_declined" in openai.PUBLIC_MTPLX_STATS_KEYS
    assert openai._a3b_route_decline_counts is generation.a3b_route_decline_counts
    stats = generation.GenerationStats(mode="mtp", generated_tokens=0, elapsed_s=0.0, tok_s=0.0)
    assert stats.a3b_route_declined is None
