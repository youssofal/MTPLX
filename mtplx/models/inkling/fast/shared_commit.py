"""Several streams' commits after a shared round, written together.

After a shared round every stream commits its kept rows on its own: each visit's key and value rows into its ring or
bank and its four convolution tails (``DecodeState.commit``), then its drafter's observe. About 170 small operations
a stream, built and handed over one stream after another while the GPU waits: 1.35 ms a stream, 21.6 ms of a
16-stream round at Nominal (``k1-commit-1``). Here the streams whose verify ran inside one shared step have their key
and value rows written by the engine's ``write_history_rows_many``: each visit's rows of up to eight streams in one
launch for the keys and one for the values (``state.commit_streams``); their tails, counters, lengths and drafter
observes stay each stream's own.

Exactness: the writes are copies, so every cache holds the bytes its own commit would have written (the engine's
writer is checked against one ``write_history_rows`` a stream: ``k1/many_writer_bits.py``; the commit against
``DecodeState.commit``: ``tests/test_inkling_shared_commit.py``). Where it does not serve (no writer in the engine
module, a stream whose verify was not shared, mixed shapes), each stream commits alone, counted
``shared.commit.alone.<why>`` (one a stream).
"""

from __future__ import annotations

from .decoder import FastPending
from .routes import count
from .state import commit_streams


def write_together(requests):
    """Write the trunk rows of the ``CommitRequest``s that share a shared step's panel. Returns ``(written, alone)``:
    the requests whose rows are written (their ``finish`` is left to the caller, in each stream's context) and the
    ones to serve alone (nothing of theirs written)."""
    groups, alone = {}, []
    for request in requests:
        pending = request.pending
        panel = getattr(pending, "panel", None)
        if (not isinstance(pending, FastPending) or panel is None or not 1 <= request.kept <= request.total
                or request.total != pending.rows):
            count("shared.commit.alone.not_shared")
            alone.append(request)
            continue
        groups.setdefault(id(panel[0]), []).append(request)
    written = []
    for group in groups.values():
        if len(group) < 2:
            count("shared.commit.alone.single", len(group))
            alone.extend(group)
            continue
        states = [r.pending.state for r in group]
        panels = [(r.pending.panel[0], r.pending.panel[1], r.pending.deltas) for r in group]
        if not commit_streams(states, panels, [r.kept for r in group]):
            count("shared.commit.alone.declined", len(group))
            alone.extend(group)
            continue
        count(f"shared.commit.n{len(group)}")
        count("shared.commit.rows", sum(r.kept for r in group))
        written.extend(group)
    return written, alone


__all__ = ["write_together"]
