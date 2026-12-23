# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Presence, frequency and repetition penalties and logit biases inside a shared round.

The law is the sampler's own (``sampling.SamplerConfig``): the bias on the raw scores, then
the repetition penalty on every token read or written so far, then presence and frequency
on the tokens written, all in 32 bits.

Each stream keeps the tokens its penalties fall on as a short table that grows by the word.
The table travels behind the round's random draws, as more columns of the same array, so a
penalised group runs the same compiled steps, one input wider. The tokens a round adds are
counted inside the step: a draft is checked by the law that holds after the drafts before it.
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx
import numpy as np

#: Different tokens a table has room for, then four times as many. A round's width is part of its
#: compiled step, so there are few of them: 75,000 tokens of code hold about 4,096 different ones.
ROOM = 4096


def _strengths(sampler: Any) -> tuple[float, float, float]:
    """(presence, frequency, repetition) as the sampler applies them."""

    from ..sampling import PENALTY_MAX, PENALTY_MIN

    def additive(name: str) -> float:
        return min(max(float(getattr(sampler, name, 0.0) or 0.0), PENALTY_MIN), PENALTY_MAX)

    return (
        additive("presence_penalty"), additive("frequency_penalty"),
        float(getattr(sampler, "repetition_penalty", 1.0) or 1.0),
    )


class _Table:
    """One stream's penalties, ``[3, 1 + room]``: a column of strengths, then one column a token.

    A token's column holds its id, how often it was written plus one (one: only read, zero:
    neither), and its bias. Columns not in use name the id just past the vocabulary.
    """

    def __init__(self, sampler: Any, prompt: Sequence[int], vocab: int) -> None:
        self.vocab, self.told = vocab, len(prompt)
        strengths = _strengths(sampler)
        bias = {int(t): float(b) for t, b in getattr(sampler, "logit_bias", ()) or () if 0 <= int(t) < vocab}
        read = np.unique(np.asarray(prompt if strengths[2] != 1.0 else (), dtype=np.int64))
        ids = np.union1d(read, np.asarray(list(bias), dtype=np.int64))
        self.column = dict(zip(ids.tolist(), range(1, ids.size + 1)))
        self.rows = self._blank(ids.size)
        self.rows[:, 0] = strengths
        self.rows[0, 1:ids.size + 1] = ids
        self.rows[1, 1:ids.size + 1] = np.isin(ids, read)
        for token, b in bias.items():
            self.rows[2, self.column[token]] = b

    def _blank(self, tokens: int) -> np.ndarray:
        room = ROOM
        while room < tokens:
            room *= 4
        rows = np.zeros((3, 1 + room), dtype=np.float32)
        rows[0] = self.vocab
        return rows

    def tell(self, committed: Sequence[int]) -> None:
        """Count what the stream wrote since the last round."""

        for token in committed[self.told:]:
            i = self.column.get(token)
            if i is None:
                i = self.column[token] = len(self.column) + 1
                if i == self.rows.shape[1]:
                    wider = self._blank(i)
                    wider[:, :i] = self.rows
                    self.rows = wider
                self.rows[0, i] = token
            self.rows[1, i] = max(self.rows[1, i], 1.0) + 1.0
        self.told = len(committed)


def is_penalised(sampler: Any) -> bool:
    return sampler is not None and (_strengths(sampler) != (0.0, 0.0, 1.0) or bool(getattr(sampler, "logit_bias", ())))


def tables(states: Sequence[Any], slots: Sequence[Any], vocab: int, lanes: int = 0) -> np.ndarray | None:
    """``[lanes, 3, 1 + room]`` for the group, or None when none of its streams has a penalty."""

    mine: list[np.ndarray | None] = []
    for state, slot in zip(states, slots):
        table = state.extra.get("penalties")
        if table is None and is_penalised(sampler := slot.metadata.get("sampler")):
            table = state.extra["penalties"] = _Table(sampler, slot.prompt_ids, vocab)
        if table is not None:
            table.tell(state.extra.get("committed_tokens", ()))
        mine.append(None if table is None else table.rows)
    if not any(rows is not None for rows in mine):
        return None
    out = np.zeros((max(lanes, len(mine)), 3, max(rows.shape[1] for rows in mine if rows is not None)), np.float32)
    out[:, 0, 1:] = vocab
    out[:, 2, 0] = 1.0  # nobody's repetition penalty
    for i, rows in enumerate(mine):
        if rows is not None:
            out[i, :, :rows.shape[1]] = rows
    return out


def beside(draws: mx.array, states: Sequence[Any], slots: Sequence[Any], vocab: int) -> mx.array:
    """The round's random draws ``[lanes, 3, W]``, the group's tables behind them where it has any."""

    more = tables(states, slots, vocab, int(draws.shape[0]))
    return draws if more is None else mx.array(np.concatenate([np.asarray(draws), more], axis=2))


def penalise(scores: mx.array, ids: mx.array, table: mx.array) -> mx.array:
    """``scores [B, W, V]`` under each stream's penalties. Row ``j`` follows ``ids[:, :j + 1]``."""

    b, w, v = scores.shape
    presence, frequency, repetition = (table[:, i, :1, None] for i in range(3))
    at = mx.broadcast_to(table[:, :1, 1:].astype(mx.int32), (b, 2, table.shape[2] - 1))
    whole = mx.put_along_axis(mx.zeros((b, 2, v + 1)), at, table[:, 1:, 1:], axis=-1)[..., :v]
    known, bias = whole[:, :1], whole[:, 1:]
    row, col = (mx.array(i.astype(np.int32)) for i in np.tril_indices(w))
    new = mx.zeros((b, w, v + 1)).at[mx.arange(b)[:, None], row, ids[:, col]].add(1.0)[..., :v]
    written = mx.maximum(known - 1.0, 0.0) + new
    x = scores.astype(mx.float32) + bias
    x = mx.where(known + new > 0, mx.where(x > 0, x / repetition, x * repetition), x)
    return x - (frequency * written + presence * (written > 0))
