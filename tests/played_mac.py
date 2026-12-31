"""A test that prices a prompt names the Mac that reads it, and a test of waiting brings its own clock.

The memory bill asks the kernels of the Mac it runs on. A test's numbers belong to one Mac, so without a name they change
with the machine: on a processor alone the library reads every prompt, with a table as wide as the chat.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, prompt_attention, prompt_seen, qsa_nax_half2, qsa_prefill_direct, qsa_prefill_flash
from mtplx.models import qwen4_exp


def play_mac(monkeypatch: Any, chip: str) -> None:
    """``chip`` "M5" or "M4": which kernels there are is played, what they take stays their own answer.  None that has to
    prove its bits first has done so."""

    m5 = chip == "M5"
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(qwen4_exp, "_qsa_prefill_enabled", lambda: True)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: m5)
    monkeypatch.setattr(qsa_nax_half2, "qsa_nax_half2_supported", lambda *a, **k: m5)
    monkeypatch.setattr(qsa_prefill_flash, "qsa_prefill_flash_supported", lambda *a, **k: m5)
    monkeypatch.setattr(qsa_prefill_direct, "_lane_unavailable_reason", lambda: "tensor units serve" if m5 else None)
    monkeypatch.setattr(qsa_prefill_direct, "_on_metal_device", lambda: True)
    monkeypatch.setattr(prompt_attention, "_PROVEN", {})
    monkeypatch.setattr(prompt_seen, "_PROVEN", {})


def play_clock(monkeypatch: Any, meanwhile: Callable[[], Any] = lambda: None) -> list[float]:
    """Only sleeping takes time, however busy the Mac is, and ``meanwhile()`` happens during each sleep. Returns [the time]."""

    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        meanwhile()

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    return now
