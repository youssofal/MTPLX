"""A chat keeps two recurrent states at the end of every prompt in memory: before and behind the words that open the
answer, three tokens apart. On the SSD they were 64 MB each on the 35B, at every save. One of them is enough there. The
real bank, all of its writers, and the real store on disk."""

from __future__ import annotations

import mlx.core as mx
import pytest
from test_a_resting_chat_reaches_the_ssd import _rounds, _waited, ssd  # noqa: F401
from test_chat_rows_held_once import _attention, _on_the_processor, _recurrent, _spells  # noqa: F401

from mtplx.cache_bank.cold_tier import _states_to_write
from mtplx.cache_state import snapshot_untrimmable_cache

PROMPTS = 300, 600  # where the last two prompts ended; the answer's opening is the three tokens before
WRITERS = "between the others' rounds", "while the engine is idle", "before memory lets go of it"


def _chat(agents, *, lease, pinned=(), hidden=lambda at: True):
    tokens = [1 + at % 700 for at in range(700)]
    points = []
    for prompt in PROMPTS:
        for at in (prompt - 3, prompt):
            state = snapshot_untrimmable_cache([_attention(tokens[:at]), _recurrent(tokens[:at])])
            points.append((at, state, mx.ones((1, 1, 4)) if hidden(at) else None))
    agents.checkpoints = points
    entry = agents.put(tokens, lease=lease, prompt_len=600)
    entry.pinned_boundary_positions = {*entry.pinned_boundary_positions, *pinned}
    return tokens, entry


@pytest.mark.parametrize("lease", [True, False], ids=["one copy", "a snapshot"])
@pytest.mark.parametrize("writer", WRITERS)
def test_every_writer_saves_the_first_of_two(ssd, writer, lease):  # noqa: F811
    agents, jobs = ssd(), []
    agents.bank.cold_enqueue_dispatch = jobs.append
    tokens, entry = _chat(agents, lease=lease)
    in_memory = [at for at, *_ in entry.gdn_boundaries]
    assert {297, 300, 597, 600} <= set(in_memory)
    if writer == WRITERS[0]:
        _waited(agents)
        _rounds(agents)
    elif writer == WRITERS[1]:
        next(job for job in reversed(jobs) if job.coalesce_key.startswith("ssd_cold:"))()
    else:
        assert agents.bank._write_out_before_release(entry, reason="test")
    agents.bank.cold_tier.flush()

    again = ssd()
    got = again.restore([*tokens, 5, 6])
    assert got.cache_source == "ssd" and _spells(got.cache, got.mtp_history_cache, tokens)
    there = [at for at, *_ in got.entry.gdn_boundaries or got.entry.gdn_boundary_loader()]
    assert {297, 597} <= set(there) and not {300, 600} & set(there)
    # Who goes on from the prompt that ended at 600, with another answer, finds the state three tokens before it.
    other = ssd().restore([*tokens[:600], *[650] * 40], mode="clone")
    assert other is None or other.entry.prefix_len >= 597


def test_a_state_somebody_needs_stays(ssd):  # noqa: F811
    _, entry = _chat(ssd(), lease=True, pinned=(300,))
    assert {at for at, *_ in _states_to_write(entry)} >= {297, 300, 597}
    assert 600 not in {at for at, *_ in _states_to_write(entry)}
    entry.token_ids = entry.token_ids[:600]  # now it is the chat's end
    assert 600 in {at for at, *_ in _states_to_write(entry)}


def test_a_state_that_alone_carries_what_the_drafts_need_stays(ssd):  # noqa: F811
    _, entry = _chat(ssd(), lease=True, hidden=lambda at: at != 597)
    assert {597, 600} <= {at for at, *_ in _states_to_write(entry)}
