"""Clients that name no session keep their answers as leases on a one-copy runtime,
and a lease holds the conversation, not the request's max_tokens.

Until 12 Nov an anonymous session's answer was banked as a snapshot, because a lease
of a paged cache pins the request's whole capacity (a script sending many one-off
prompts with max_tokens 65,536 would keep that much alive per entry). On a one-copy
runtime the snapshot was a second copy of the conversation at every answer and
every follow-up (4.24 GB restored by copy at 131K tokens, window n4a1), and above
the per-session budget it was refused, which at 194K tokens started a 136 s
background re-read and then a refused follow-up (window n4a2). The one-copy buffers
are sized to the conversation plus the answer's first reserve (at most 1,024 rows,
whatever max_tokens says) rounded to the bank's capacity class, so a lease holds no
request capacity; these tests pin that, on the whole server.

Needs the tiny pack (TINY_FLASH_NEXT_PACKS, as test_e2e_server_tiny.py). One fresh
server process: 40 one-off prompts with max_tokens 65,536 under a 1 GiB bank, then
three conversations interleaved turn by turn.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import pytest
from sessionless_lease_scenarios import run_isolated

_PACKS = os.environ.get("TINY_FLASH_NEXT_PACKS", "")
_PACK = Path(_PACKS) / "tiny-flash-next-long" if _PACKS else None
_TREE = Path(__file__).resolve().parents[2]
_BANK = 1 << 30
_MAX_TOKENS = 65536
# The answer's first reserve on the fixed-M4 lane (graphbank.FixedM4CapacityPlan)
# and the widest rounding a bank's capacity takes (the rows-gather bucket).
_RESERVE = 1024
_BUCKET = 8192

pytestmark = [
    pytest.mark.skipif(
        _PACK is None or not (_PACK / "config.json").exists(),
        reason="set TINY_FLASH_NEXT_PACKS to a folder holding tiny-flash-next-long",
    ),
    pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU"),
]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    work = tmp_path_factory.mktemp("sessionless-lease")
    out = run_isolated(tree=_TREE, pack=_PACK, work=work, out=work / "result.json",
                       max_tokens=_MAX_TOKENS, bank_bytes=_BANK, one_offs=40)
    if not out["one_copy_runtime"]:
        pytest.skip("the tiny pack did not take the one-copy runtime")
    return out


def _own_entry(record: dict) -> dict | None:
    for entry in record["bank"]["entries"]:
        if entry["session_id"] == record["session_id"]:
            return entry
    return None


def test_one_off_answers_are_leases_that_hold_the_conversation_not_max_tokens(result):
    for record in result["one_offs"]:
        assert record["finish_reason"] == "stop" and record["completion_tokens"] < 200
        assert record["keep_live_ref"] is True
        entry = _own_entry(record)
        assert entry is not None, f"one-off {record['index']} was not banked"
        assert entry["lease"] and entry["snapshot_nbytes"] == 0
        rows = entry["qsa_rows"]
        assert isinstance(rows, int) and rows >= entry["tokens"]
        assert rows - entry["tokens"] <= _RESERVE + _BUCKET, (record["index"], rows, entry["tokens"])
        assert rows < _MAX_TOKENS
        # The bank counts what the lease keeps alive, its buffers' real size.
        assert entry["held_nbytes"] >= entry["live_cache_nbytes"] > 0


def test_the_bank_stays_inside_its_budget_and_evicts_the_oldest_first(result):
    order = [record["session_id"] for record in result["one_offs"]]
    assert len(set(order)) == len(order)
    evicted_any = False
    for index, record in enumerate(result["one_offs"]):
        bank = record["bank"]
        assert bank["total_nbytes"] <= bank["max_bytes"] == _BANK
        resident = {entry["session_id"] for entry in bank["entries"]}
        seen = order[: index + 1]
        kept = [session in resident for session in seen]
        # Resident one-offs are always the newest ones: once one is gone, every
        # older one is gone too.
        first_kept = kept.index(True)
        assert all(kept[first_kept:]), (index, kept)
        evicted_any = evicted_any or first_kept > 0
    assert evicted_any, "the budget was never reached: the test proves nothing"


def test_the_process_does_not_grow_with_the_number_of_conversations(result):
    # What MLX keeps besides the bank: the model and the working set of the
    # largest prompt, the same after the 10th one-off as after the 40th.
    excess = [r["bank"]["mlx_active"] - r["bank"]["total_nbytes"] for r in result["one_offs"]]
    assert max(excess[20:]) <= max(excess[:10]) + (64 << 20), excess


def test_interleaved_sessionless_conversations_resume_from_their_own_lease(result):
    turns = result["conversations"]["turns"]
    assert len(turns) == 3
    for label, records in turns.items():
        first = records[0]
        assert first["keep_live_ref"] is True
        for follow_up in records[1:]:
            assert follow_up["session_id"] == first["session_id"], label
            assert "reference_lease" in str(follow_up["session_restore_mode"]), (label, follow_up)
            assert not follow_up["restore_copy_bytes"], (label, follow_up)
            assert follow_up["cached_tokens"] >= first["prompt_tokens"] - 256, (label, follow_up)
