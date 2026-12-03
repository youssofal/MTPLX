"""The 3,072-row prefill rung is offered only behind MTPLX_QWEN4_PREFILL_MID_RUNG.

Built and proven on the tiny pack, not timed on the real one yet, so by default the ladder is what it was
before the rung: the stamped width, the powers of two down to 4,096, then the 2,048-row plan. The seats
that price the rung (test_qwen4_wide_prefill_chunk.py, test_wide_prefill_chunk_after_reclaim.py,
test_admission_idle_on_ssd_three_rungs.py) set the switch.
"""

from __future__ import annotations

import pytest

from mtplx import generation
from mtplx.models import qwen4_exp

GIB = 2**30
SWITCH = "MTPLX_QWEN4_PREFILL_MID_RUNG"


@pytest.fixture(autouse=True)
def _default(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_COMPILE_ROWS", raising=False)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")


def test_the_ladder_has_no_3072_rung_by_default():
    assert generation._wide_prefill_rungs(4096) == [4096]
    assert generation._wide_prefill_rungs(8192) == [8192, 4096]
    assert generation.qwen4_wide_prefill_rungs(None, prompt_tokens=131072) == [4096]


@pytest.mark.parametrize("value", ["1", "true", "on", " YES "])
def test_the_switch_offers_it(monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    assert generation._wide_prefill_rungs(4096) == [4096, 3072]
    assert generation._wide_prefill_rungs(8192) == [8192, 4096, 3072]


@pytest.mark.parametrize("value", ["", "0", "off", "false"])
def test_an_off_value_leaves_it_out(monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    assert generation._wide_prefill_rungs(4096) == [4096]


def test_no_graph_is_captured_for_a_width_that_is_not_offered(monkeypatch):
    assert qwen4_exp._qsa_prefill_compile_row_set() == (2048, 4096)
    monkeypatch.setenv(SWITCH, "1")
    assert qwen4_exp._qsa_prefill_compile_row_set() == (2048, 3072, 4096)


def test_where_4096_does_not_fit_the_default_is_the_2048_plan(monkeypatch):
    """The seat of test_the_live_gate_grants_3072_where_4096_does_not_fit, without the switch."""

    from tests.test_qwen4_wide_prefill_chunk import _memory

    kv = 65536 * 28_416
    line = int(110 * GIB * 0.97)
    live = line - kv - 7 * GIB
    _memory(monkeypatch, limit=110 * GIB, live=live)
    receipt: dict = {}
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536, receipt=receipt) is None
    assert receipt["granted"] is False and receipt["billed_chunk_tokens"] == 4096
    monkeypatch.setenv(SWITCH, "1")
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536, receipt={}) == 3072
