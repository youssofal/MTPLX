"""A long cold prompt keeps its wide prefill chunk while idle conversations the SSD cache holds sit in RAM.

Window n4d1 (2026-11-12, 128 GB M5 Max, Flash-Next Optimized Speed, 90 GiB engine limit): a cold
130,047-token prompt arrived after a six-turn session. The bill was 7.47 GB at 4,096 rows and 6.40 GB
at 2,048; with 86.49 GB of MLX arrays held (the session's 1.80 GB lease among them) the wide chunk was
224 MB over the 93.74 GB line, so the admission's first step, a narrower chunk, ran the prompt at
2,048 rows: 1,808 against 2,028 tok/s, 8 to 10 s more before the first token. The session's lease had
been published to the SSD cache 40 s before the prompt arrived, and the pressure trim after the
prompt evicted it anyway.

A conversation the SSD cache holds whole loses nothing by leaving RAM now (a later turn reads it back
from disk), while a narrower chunk is a certain cost to the prompt in front of the user. So those
conversations go first; one with anything not on disk yet, with a postcommit still pending, or larger
than the state the prompt brings in (its restore would cost more than the wide chunk saves) keeps its
RAM state and the narrower chunk serves as before.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
import mtplx.system_memory as sm
from mtplx.engine_session import EngineSessionManager
from mtplx.one_copy import note_anchor
from mtplx.session_bank import SessionBank
from test_idle_session_release import _Tier
from test_memguard_admission import (  # noqa: F401  (_served_profile: autouse)
    GIB,
    _flash_next_state,
    _install,
    _Machine,
    _served_profile,
)
from test_one_copy_admission import (  # noqa: F401  (one_copy_on: fixture)
    _flash_next_recurrent_cache,
    _one_copy_runtime,
    one_copy_on,
)

pytestmark = pytest.mark.usefixtures("one_copy_on")

RUNTIME = SimpleNamespace(model_path=Path("models/flash-next"), mtp_enabled=True)
LIMIT = 96_636_764_160
THRESHOLD = int(LIMIT * srv._PREFILL_ADMISSION_PRESSURE_FRACTION)
PROMPT = list(range(130_047))  # n4d1's cold prompt
COPY_SESSION = "anon-13bc9acf7ff78622"  # the six-turn session before it
COPY_STATE = tuple(range(7_000_000, 7_018_538))
COPY_BYTES = 1_801_652_368  # its lease's held bytes in n4d1's eviction log


def _scratch(state, *, rows, prompt_tokens, geometry, start=0):
    # n4d1's itemized bill: 2 GiB at 2,048 rows and 3 GiB at 4,096, half a
    # GiB per 1,024 rows over a fixed GiB (so 2.5 GiB at 3,072).
    return GIB + int(rows) * (GIB // 2) // 1024, "qsa_itemized"


def _mac():
    # The Mac at n4d1's admission (32.7 GB available): only the engine's
    # line is in play.
    return sm.SystemMemory(
        available_bytes=32_742_866_944,
        total_bytes=128 * GIB,
        level_percent=27,
        free_bytes=16_352_641_024,
        file_backed_bytes=16_390_225_920,
        wired_bytes=93_858_332_672,
        compressor_bytes=3_687_874_560,
        swap_used_bytes=5_549_129_728,
        monotonic_s=0.0,
    )


def _manager(tier):
    bank = SessionBank(
        cold_tier=tier, max_entries=64, max_bytes=60 * GIB, per_session_max_bytes=30 * GIB
    )
    return EngineSessionManager(bank=bank, idle_ttl_s=3600)


def _state(manager):
    state = _flash_next_state(manager, limit_gib=LIMIT / GIB)
    _one_copy_runtime(state.runtime)
    note_anchor(state.runtime, _flash_next_recurrent_cache())
    return state


def _growth_by_width(monkeypatch, rungs=(4096,)) -> dict[int, int]:
    """The bill at each width for this prompt, asked of an engine with no room."""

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
        wide_prefill_rungs=list(rungs),
    )
    return {int(width): int(bytes_) for width, bytes_ in receipt["growth_by_chunk"].items()}


def _admit(
    monkeypatch,
    *,
    published=True,
    over=224_000_000,
    pending_postcommit=False,
    idle_bytes=COPY_BYTES,
    rungs=(4096,),
):
    monkeypatch.setenv("MTPLX_SUSTAINED_DENSE_DECODE_MAX_CONTEXT", "262144")
    monkeypatch.setattr(srv, "_admission_scratch_bytes", _scratch)
    monkeypatch.setattr(sm, "_reader", _mac)
    growth = _growth_by_width(monkeypatch, rungs)
    # The wide chunk is ``over`` past the line; the narrow one fits.
    assert growth[4096] - growth[2048] > over
    tier = _Tier()
    manager = _manager(tier)
    state = _state(manager)
    copy_session = manager.get_or_create(COPY_SESSION)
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
    if pending_postcommit:
        copy_session.has_pending_postcommit = lambda: True
    held = THRESHOLD - growth[4096] + over
    machine = _Machine(
        manager.bank, base_gib=(held - idle_bytes) / GIB, cache_gib=0.0, host_gib=0.0
    )
    _install(monkeypatch, machine)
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
            wide_prefill_rungs=list(rungs),
        )
    finally:
        session.end_generation()
    return receipt, pricing, manager, entry


def test_an_idle_conversation_on_ssd_leaves_ram_before_the_chunk_narrows(monkeypatch):
    receipt, pricing, manager, entry = _admit(monkeypatch, published=True)
    assert receipt["reclamation_steps"] == ["idle_sessions_to_ssd"]
    assert receipt["prefill_chunk_tokens"] == 4096
    assert pricing["growth"]["prefill_chunk_tokens"] == 4096
    assert entry.token_ids not in manager.bank._entries
    [row] = receipt["idle_sessions_moved_to_ssd"]["sessions"]
    assert row["session_id"] == COPY_SESSION
    assert row["on_ssd_entries"] == 1
    assert row["dropped_entries"] == 0


def test_an_idle_conversation_not_on_disk_keeps_its_state_and_the_chunk_narrows(monkeypatch):
    receipt, pricing, manager, entry = _admit(monkeypatch, published=False)
    assert receipt["reclamation_steps"] == ["narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 2048
    assert pricing["growth"]["prefill_chunk_tokens"] == 2048
    assert entry.token_ids in manager.bank._entries
    assert "idle_sessions_moved_to_ssd" not in receipt


def test_a_conversation_whose_postcommit_is_pending_is_not_touched(monkeypatch):
    receipt, _pricing, manager, entry = _admit(
        monkeypatch, published=True, pending_postcommit=True
    )
    assert receipt["prefill_chunk_tokens"] == 2048
    assert entry.token_ids in manager.bank._entries
    assert "idle_sessions_to_ssd" not in receipt["reclamation_steps"]


def test_when_the_disk_copies_are_not_enough_the_chunk_still_narrows(monkeypatch):
    # Over the line by more than the idle conversation holds (0.5 GB against
    # 0.9): it still goes to disk (nothing is lost, and the long prefill gets
    # the room), and the narrower chunk serves.
    receipt, pricing, manager, entry = _admit(
        monkeypatch, published=True, over=900_000_000, idle_bytes=500_000_000
    )
    assert receipt["reclamation_steps"] == ["idle_sessions_to_ssd", "narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 2048
    assert pricing["growth"]["prefill_chunk_tokens"] == 2048
    assert entry.token_ids not in manager.bank._entries


def test_a_conversation_larger_than_the_prompts_state_stays(monkeypatch):
    # A 5 GB idle conversation on SSD beside a 130,047-token prompt whose
    # state is 4.25 GB: reading it back later would cost more than the wide
    # chunk saves now, so it stays and the chunk narrows.
    receipt, pricing, manager, entry = _admit(
        monkeypatch, published=True, idle_bytes=5_000_000_000
    )
    assert receipt["growth"]["live_prefill_bytes"] < 5_000_000_000
    assert receipt["reclamation_steps"] == ["narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 2048
    assert entry.token_ids in manager.bank._entries


def test_with_a_3072_row_rung_the_disk_copies_still_go_first(monkeypatch):
    # PREFILL's ladder (4,096, 3,072, 2,048): with the lease on SSD the wide
    # chunk runs; with it not on disk, the next rung down rather than 2,048.
    receipt, pricing, manager, entry = _admit(monkeypatch, published=True, rungs=(4096, 3072))
    assert receipt["reclamation_steps"] == ["idle_sessions_to_ssd"]
    assert receipt["prefill_chunk_tokens"] == 4096
    assert entry.token_ids not in manager.bank._entries
    receipt, pricing, manager, entry = _admit(monkeypatch, published=False, rungs=(4096, 3072))
    assert receipt["reclamation_steps"] == ["narrower_prefill_chunk"]
    assert receipt["prefill_chunk_tokens"] == 3072
    assert pricing["growth"]["prefill_chunk_tokens"] == 3072
    assert entry.token_ids in manager.bank._entries
