# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied rounds, the same for every model that writes in rounds.

An answer often repeats its chat or itself: a file with one line changed, the same code a second time. The
passage is then checked in place of the words of the model's own draft head, many rows at once. Each family's
loop asks ``next`` once a round and takes the words as drafts proposed with certainty: its ordinary check
keeps each with the model's own odds of it, so a copy bends nothing. Finding the passage and weighing it
against an ordinary round is the engine's business (``copied_text``, native/engine/copy_lane.h).

A family says one thing about itself: how many rows its compiled check may have, and what a round of so many
rows costs until this Mac has timed one (``ladder``).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

from . import copied_text
from .engine.runtime import EngineUnavailable

#: Rounds of one size that the engine may spend on recording and checking it.
_FIRST_USE = 6

#: Copied words a tree of guesses takes beside its own at most.
TREE_WORDS = 15

#: Words a passage must have agreed for before it takes rows of an ordinary check.
_HELD = 8


def ladder(
    family: str,
    own: int = 4,
    *,
    hidden: int = 0,
    tensor_units: bool = False,
    experts: tuple[int, int] = (0, 0),
    widest: int | None = None,
    greedy: bool = False,
) -> dict[int, float]:
    """The row counts a copied round may have, and the cost of each in ordinary rounds before one was timed.

    A check costs the same for a stretch of row counts and then steps up, so only the last count of a
    stretch is worth a compiled round of its own. ``own`` is the size of the ordinary round, which is
    compiled anyway and here saves the draft head's time. Measured 26 December 2026 at 4,096 and 14,000
    tokens of chat: up to an M4 everything from 6 to 32 rows costs the same, 64 twice that; with
    ``tensor_units`` (M5) the steps are 16 and 64 rows for a wide model (27B) and 8, 32 and 128 for others.

    ``greedy``: at temperature 0 a copy must change no word, so a copied round only has a size whose rows
    round as the model's ordinary rounds do. The Qwen models' check gives up to eight rows the bits of a
    one-row step then (``row_stable_verify``); the others keep to the sizes their own drafts take.
    ``experts``: how many a layer has and how many a word picks. From four picks an expert on, the library
    multiplies them together and rounds differently; eight rows of the 35B-A3B are 64 picks of 256 experts.
    ``widest``: the most rows this runtime's check takes.
    """

    if family == "nano":
        rungs = {own: 1.0} if greedy else {6: 1.4}
    elif family == "inkling":  # beside a tree of 16 guesses and its draft, of 8 up to an M4
        rungs = {8: 0.7, 16: 0.95, 32: 1.5} if tensor_units else {8: 0.9, 32: 2.6}
    elif family == "inkling heads":  # without the block drafter: the rows its load proves
        rungs = {8: 1.0, 16: 1.5, 24: 2.0}
    elif family == "flash":  # Flash-Next, and the 35B on its built-in heads: their kernels for checks end at 16 rows
        rungs = {4: 0.85, 9: 1.3, 13: 1.7}
    elif family == "routed":  # every row reads experts of its own, so a wide check costs more than a dense model's
        rungs = {own: 0.85, 8: 1.2, 32: 3.0} if tensor_units else {own: 0.85, 8: 1.8, 32: 4.0}
    elif not tensor_units:
        rungs = {own: 0.85, 32: 2.1}
    elif hidden > 4096 and not greedy:  # Gemma 4 has no kernels of its own for a few rows
        rungs = {own: 0.85, 16: 3.0, 64: 3.5} if family == "gemma" else {own: 0.85, 16: 1.25, 64: 2.2}
    else:
        rungs = {own: 0.85, 8: 1.2, 32: 1.9, 128: 3.8}
    if greedy:
        there, picked = experts
        alone = family != "routed" or 8 * picked < 4 * there
        exact = {"nano": own, "gemma": own, "flash": 4, "inkling": 16 if tensor_units else 8}
        widest = exact.get(family, 8) if alone else own
    return {rows: cost for rows, cost in rungs.items() if widest is None or rows <= widest}


def experts(model: Any) -> tuple[int, int]:
    """How many experts a layer of the model has and how many a word picks; none for a dense model."""

    args = getattr(getattr(model, "language_model", model), "args", None)
    return int(getattr(args, "num_experts", 0) or 0), int(getattr(args, "num_experts_per_tok", 0) or 0)


def _first_control(tokenizer: Any) -> int:
    """The first added token's id: no passage crosses one. Where the pieces are known, the lane sees that itself."""

    added = getattr(tokenizer, "get_added_vocab", None)
    return min(added().values(), default=2**31 - 1) if callable(added) and copied_text.speller(tokenizer) is None else 2**31 - 1


class CopiedRounds:
    """One answer's copied rounds: hands the lane every word and every round's time, and the loop its drafts.

    ``clock`` gives this answer's own seconds, without other chats' turns. None: the same words always get
    the same rounds, for a chosen seed and for temperature 0. ``mode`` keeps the prices of ways to check
    apart that cost different time.
    """

    def __init__(
        self,
        rt: Any,
        prompt: Sequence[int],
        rungs: Mapping[int, float],
        *,
        mode: str = "",
        clock: Callable[[], float] | None = time.perf_counter,
    ) -> None:
        self.widths = tuple(sorted(rungs))
        self._rt, self._mode, self._clock = rt, mode, clock
        self._lane = copied_text.lane(
            rt, prompt, self.widths, control=_first_control(getattr(rt, "tokenizer", None)), mode=mode, steady=clock is None, first=rungs
        )
        self._words = self._checks = self._rows = 0
        self._draft: Sequence[int] = ()
        self._since, self._inside, self._timed = None, True, True
        self._outside: dict[int, int] = {}
        #: Rounds asked for a copy; copied rounds that ran, those the engine ran, those that kept any words, and the words.
        self.asked = self.rounds = self.native = self.useful = self.accepted = 0

    def _book(self, new: int, checks: int, now: float) -> None:
        """What ran since the last look: ``new`` words in one copied round, or in ordinary ones of which the engine
        may have run several in one go."""

        ran = checks - self._checks
        if self._since is None or new <= 0 or ran <= 0:
            return
        ms = 1e3 * (now - self._since) if self._timed and self._clock is not None else None
        if self._rows:
            kept = min(self._rows - 1, new - 1)
            self.rounds, self.native, self.useful = self.rounds + 1, self.native + self._inside, self.useful + (kept > 0)
            self.accepted += kept
            self._lane.result(self._rows, kept, ms or 0.0)
        else:
            for i in range(ran):
                self._lane.ordinary(new * (i + 1) // ran - new * i // ran, ms and ms / ran)

    def next(self, tokens: Sequence[int], room: int, checks: int) -> Sequence[int]:
        """Once a round: the words to check now, or none to draft as usual.

        ``tokens`` is the answer so far, ``room`` how many words it may still get, ``checks`` how many checks
        it has had.
        """

        now = self._clock() if self._clock is not None else 0.0
        new = [int(token) for token in tokens[self._words :]]
        self._book(len(new), checks, now)
        self._lane.wrote(new)
        self._words, self._checks, self._since, self._inside, self._timed = len(tokens), checks, now, True, True
        self.asked += 1
        draft = self._lane.propose(min(int(room), self.widths[-1]))
        self._rows, self._draft = (draft.rows, draft.tokens) if draft is not None else (0, ())
        return self._draft

    def beside(self, words: int) -> Sequence[int]:
        """After ``next`` gave none: a passage that did not pay as a round of its own but has agreed for a while,
        for a check that has rows to spare beside its own drafts."""

        return self._lane.forecast()[:words] if self._lane.passage[1] >= _HELD else ()

    def cut(self, words: int, sizes: Sequence[int] = ()) -> Sequence[int]:
        """The copy, shortened: only its first ``words`` may stand, for a grammar or a guard, or its size is not among
        ``sizes``, those ready where the chat stands. The longest beginning that has a size; none, and the round
        drafts as usual, where that is nothing."""

        fits = (rows for rows in self.widths if rows <= min(words + 1, self._rows) and (not sizes or rows in sizes))
        self._rows = max(fits, default=0)
        return self._draft[: self._rows - 1] if self._rows else ()

    def untimed(self) -> None:
        """The round ran outside the engine. The first ones of a size do, while it is recorded and checked, and their
        time is no price. Where that goes on, it is what they cost."""

        self._outside[self._rows] = self._outside.get(self._rows, 0) + 1
        self._inside, self._timed = False, self._outside[self._rows] > _FIRST_USE

    def finish(self, tokens: Sequence[int], checks: int) -> None:
        """The answer is over: its last round is booked, and what rounds cost here is kept for the next answer."""

        self._book(len(tokens) - self._words, checks, self._clock() if self._clock is not None else 0.0)
        if self._clock is not None:
            copied_text.remember(self._rt, self._lane, self._mode)

    def index(self) -> Any:
        """The index of the chat's words, for the saved chat to take over."""

        return self._lane.chat()

    def figures(self) -> dict[str, Any]:
        """For the answer's statistics, by their names there."""

        seen = self._lane.stats()
        return {
            "context_copy_probes": self.asked,
            "context_copy_rounds": seen["rounds"],
            "context_copy_drafted_tokens": seen["drafted"],
            "context_copy_accepted_tokens": seen["kept"],
            "context_copy_accepted_blocks": self.useful,
            "context_copy_verify_rows": {str(rows): rounds for rows, (rounds, _) in sorted(seen["by_rows"].items())},
            "context_copy_native_rounds": self.native,
            "context_copy_rewritten_rounds": seen["rewritten_rounds"],
            "context_copy_own_tokens": seen["own_kept"],
            "context_copy_saved_ms": round(seen["ms_saved"], 1),
        }

    def costs(self) -> dict[str, float]:
        """What a round of each size costs here, in ordinary rounds."""

        costs = self._lane.stats()["costs_ms"]
        return {f"cost_{rows}": round(ms / costs[0], 2) for rows, ms in costs.items() if rows}


def rounds(*args: Any, **kwargs: Any) -> CopiedRounds | None:
    """``CopiedRounds``, or None without the engine's file: every round is then an ordinary one, and says so once at the start."""

    try:
        return CopiedRounds(*args, **kwargs)
    except EngineUnavailable:
        return None
