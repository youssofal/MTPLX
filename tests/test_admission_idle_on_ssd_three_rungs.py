"""The two answers to n4d1's narrowed 131K prompt, together: idle conversations on SSD leave RAM first, then
the ladder narrows one rung at a time (4,096, 3,072, then the 2,048-row plan).

Window n4d1 (2026-11-12, 128 GB M5 Max, Flash-Next Optimized Speed): a cold 130,047-token prompt after a
six-turn session was 224 MB over the shed line at 4,096 rows and ran at 2,048. The admission's first step now
moves idle conversations the SSD cache holds whole out of RAM (test_admission_idle_on_ssd.py, with the old
one-rung ladder); the serve path now offers 3,072 rows between 4,096 and the 2,048-row plan
(test_wide_prefill_chunk_after_reclaim.py, without idle conversations). Here both are on, as they run in the
product: the widest width that fits after the disk copies go, and 3,072 instead of 2,048 when nothing durable
is idle.

The scratch is the itemized bill's form at this prompt (``generation._qwen4_wide_prefill_need`` with the
middle-of-loop evaluation armed: 512 KiB a row plus 1 GiB), which is n4d1's receipt at 2,048 and 4,096 rows
(2 and 3 GiB) and 2.5 GiB at 3,072.
"""

from __future__ import annotations

import pytest
from test_admission_idle_on_ssd import (
    COPY_BYTES,
    COPY_SESSION,
    COPY_STATE,
    PROMPT,
    RUNTIME,
    THRESHOLD,
    _mac,
    _manager,
    _state,
)
from test_idle_session_release import _Tier
from test_memguard_admission import (  # noqa: F401  (_served_profile: autouse)
    GIB,
    _install,
    _Machine,
    _served_profile,
)
from test_one_copy_admission import one_copy_on  # noqa: F401  (fixture)

import mtplx.server.openai as srv
import mtplx.system_memory as sm
from mtplx.generation import _WIDE_PREFILL_FIXED_BYTES, _WIDE_PREFILL_FORWARD_BYTES_PER_ROW, _wide_prefill_rungs
from mtplx.server.prefill_safety import settle_wide_prefill_chunk

pytestmark = pytest.mark.usefixtures("one_copy_on")

#: The ladder with the 3,072 rung offered (it sits behind
#: MTPLX_QWEN4_PREFILL_MID_RUNG; tests/test_wide_prefill_mid_rung_switch.py
#: holds the default).
RUNGS = [4096, 3072]


@pytest.fixture(autouse=True)
def _mid_rung_offered(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MID_RUNG", "1")


def _scratch(state, *, rows, prompt_tokens, geometry, start=0):
    return _WIDE_PREFILL_FIXED_BYTES + _WIDE_PREFILL_FORWARD_BYTES_PER_ROW * int(rows), "qsa_itemized"


def _growth_by_width(monkeypatch) -> dict[int, int]:
    manager = _manager(_Tier())
    state = _state(manager)
    _install(monkeypatch, _Machine(manager.bank, base_gib=95.0, cache_gib=0.0, host_gib=0.0))
    receipt = srv._prefill_admission_shed(
        state,
        prompt_ids=PROMPT,
        session_bank=manager.bank,
        session_id="anon-probe",
        commit_prompt_prefix=True,
        max_new_tokens=512,
        wide_prefill_rungs=RUNGS,
    )
    return {int(width): int(bytes_) for width, bytes_ in receipt["growth_by_chunk"].items()}


def _admit(monkeypatch, *, published, over, idle_bytes=COPY_BYTES):
    """The 131K prompt arrives ``over`` bytes past the line at 4,096 rows, beside one idle conversation of
    ``idle_bytes`` (on SSD when ``published``)."""

    monkeypatch.setenv("MTPLX_SUSTAINED_DENSE_DECODE_MAX_CONTEXT", "262144")
    monkeypatch.setattr(srv, "_admission_scratch_bytes", _scratch)
    monkeypatch.setattr(sm, "_reader", _mac)
    growth = _growth_by_width(monkeypatch)
    tier = _Tier()
    manager = _manager(tier)
    state = _state(manager)
    manager.get_or_create(COPY_SESSION)
    entry = manager.bank.put(
        runtime=RUNTIME,
        token_ids=list(COPY_STATE),
        cache=[],
        logits=None,
        hidden=None,
        session_id=COPY_SESSION,
        nbytes_override=idle_bytes,
    )
    assert entry is not None
    if published:
        tier.published.add(entry.token_ids)
    held = THRESHOLD - growth[4096] + over
    _install(
        monkeypatch,
        _Machine(manager.bank, base_gib=(held - idle_bytes) / GIB, cache_gib=0.0, host_gib=0.0),
    )
    pricing: dict = {}
    session = manager.get_or_create("anon-new-project")
    assert session.try_begin_generation()
    try:
        receipt = srv._prefill_admission_shed(
            state,
            prompt_ids=PROMPT,
            session_bank=manager.bank,
            session_id="anon-new-project",
            commit_prompt_prefix=True,
            max_new_tokens=512,
            pricing=pricing,
            wide_prefill_rungs=RUNGS,
        )
    finally:
        session.end_generation()
    settled: dict = {}
    width = settle_wide_prefill_chunk(
        state.runtime, prompt_tokens=len(PROMPT), rungs=RUNGS, pricing=pricing, receipt=settled
    )
    return growth, receipt, pricing, manager, entry, width


def test_the_ladder_is_4096_3072_and_the_bill_prices_each_rung(monkeypatch):
    assert _wide_prefill_rungs(4096) == RUNGS
    growth = _admit(monkeypatch, published=False, over=0)[0]
    assert set(growth) == {4096, 3072, 2048}
    assert growth[4096] - growth[3072] == growth[3072] - growth[2048] == 1024 * _WIDE_PREFILL_FORWARD_BYTES_PER_ROW


def test_nothing_durable_idle_n4d1s_prompt_reads_at_3072_not_2048(monkeypatch):
    _g, receipt, pricing, manager, entry, width = _admit(monkeypatch, published=False, over=224_000_000)
    assert receipt["reclamation_steps"] == ["narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 3072
    assert pricing["growth"]["prefill_chunk_tokens"] == 3072
    assert width == 3072
    assert entry.token_ids in manager.bank._entries
    assert "idle_sessions_moved_to_ssd" not in receipt


def test_an_idle_conversation_on_ssd_goes_first_and_the_prompt_keeps_4096(monkeypatch):
    _g, receipt, pricing, manager, entry, width = _admit(monkeypatch, published=True, over=224_000_000)
    assert receipt["reclamation_steps"] == ["idle_sessions_to_ssd"]
    assert receipt["prefill_chunk_tokens"] == 4096
    assert pricing["growth"]["prefill_chunk_tokens"] == 4096
    assert width == 4096
    assert entry.token_ids not in manager.bank._entries


def test_disk_copies_short_of_4096_still_leave_room_for_3072(monkeypatch):
    # 900 MB over at 4,096 beside a 500 MB idle conversation on SSD: after it goes, 4,096 is still 400 MB over;
    # 3,072 rows bill 512 MiB less and fit.
    _g, receipt, pricing, manager, entry, width = _admit(
        monkeypatch, published=True, over=900_000_000, idle_bytes=500_000_000
    )
    assert receipt["reclamation_steps"] == ["idle_sessions_to_ssd", "narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 3072
    assert pricing["growth"]["prefill_chunk_tokens"] == 3072
    assert width == 3072
    assert entry.token_ids not in manager.bank._entries


def test_past_what_3072_saves_the_2048_plan_serves(monkeypatch):
    # 700 MB over at 4,096 with nothing durable idle: 3,072 is still about 160 MB over; 2,048 fits.
    _g, receipt, pricing, manager, entry, width = _admit(monkeypatch, published=False, over=700_000_000)
    assert receipt["reclamation_steps"] == ["narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 2048
    assert pricing["growth"]["prefill_chunk_tokens"] == 2048
    assert width is None  # the family's 2,048-row plan, not a wide rung
    assert entry.token_ids in manager.bank._entries
