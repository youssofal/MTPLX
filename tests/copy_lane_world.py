# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""What the copy lane's tests share: the lane under test, a stand-in that keeps every rule, texts, and a player.

The checks take a function that makes a lane. The tests hand them the engine's own class; ``test_copy_lane_faults.py``
hands them the stand-in, once as it should be and once for every fault planted in it, so a check that catches nothing
does not go unnoticed.
"""

from __future__ import annotations

import collections
import functools
import gzip
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

WIDTHS = (4, 8, 16, 32, 104)
#: What a round costs in ms, by rows; 0 is an ordinary one. Between the hoped and the dear guess of the first measurements.
COSTS = {0: 30.0, 4: 33.0, 8: 42.0, 16: 60.0, 32: 90.0, 104: 190.0}


def needed_engine() -> Any:
    """``mtplx.engine.runtime``. A checkout without a built engine skips, as with every test that needs it."""
    from mtplx.engine import runtime

    if not runtime.available():
        pytest.skip(f"needs the native engine: {runtime.unavailable()}")
    return runtime


def engine_lane(widths: Sequence[int] = WIDTHS, costs_ms: dict[int, float] | None = None, **more: Any) -> Any:
    """The engine's class. An engine without it is a fault, not a reason to skip: the app would run without the lane."""
    lane = getattr(needed_engine().native_module(), "CopyLane", None)
    assert lane is not None, "the loaded engine has no CopyLane: an older engine file"
    return lane(tuple(widths), costs_ms, **more)


def settled(lane: Any, ms: float = 100.0) -> Any:
    """After two ordinary rounds: before them a lane has nothing to compare a copy with, and may offer none."""
    for _ in range(2):
        lane.ordinary(2, ms)
    return lane


def words_of(draft: Any) -> list[int]:
    return [] if draft is None else [int(word) for word in draft.tokens]


# ---------------------------------------------------------------------------------------------- a lane that keeps the rules


class Draft:
    def __init__(self, tokens: list[int], at: int, own: bool, left: int) -> None:
        self.tokens, self.at, self.own, self.left, self.rows = tokens, at, own, left, len(tokens) + 1

    def ids(self, last_word: int) -> Any:
        import mlx.core as mx

        return mx.array([[last_word, *self.tokens]], mx.int32)

    def mass(self, support: int) -> tuple[Any, Any]:
        import mlx.core as mx

        ids = [[word] + [(word + k) % 2**20 for k in range(1, support)] for word in self.tokens]
        return mx.array(ids, mx.int32), mx.array([[1.0] + [0.0] * (support - 1)] * len(self.tokens), mx.float32)


class _Chat:
    """What a saved chat keeps: words and where each run of four stood. Copied whole here, shared in the engine."""

    def __init__(self, words: list[int], places: dict[tuple[int, ...], list[int]]) -> None:
        self.words, self.places = words, places


class StandIn:
    """The interface of the engine's class, slow and simple. ``fault`` names the one rule it breaks."""

    RUN, FAR, SEEN = 4, 64, 8  # words of a key, words a match is measured over, places looked at
    fault = ""

    def __init__(self, widths, costs_ms=None, speller=None, control=None, steady=False) -> None:
        self.widths, self.control, self.steady = tuple(sorted(widths)), control, steady
        guess = {0: 30.0, **{rows: 30.0 * (1 + 0.05 * rows) for rows in self.widths}}
        self.costs = {rows: [cost] for rows, cost in {**guess, **(costs_ms or {})}.items()}
        self.words: list[int] = []
        self.places: dict[tuple[int, ...], list[int]] = {}
        self.start = self.source = 0
        self.held = collections.defaultdict(lambda: [0.0, 0.0])  # by length of the match: words that stood, that broke
        self.expected: list[int] = []
        self.kind = self.dud = self.streak = 0
        self.plain, self.off, self.copied, self.passed_over = 2.0, False, False, collections.Counter()
        self.beside, self.offered = [0.0, 6.0], False  # how many more words an ordinary round brings beside a passage
        self.wait = collections.defaultdict(lambda: 24)
        self.counts = collections.Counter()

    # ---- the chat

    def read(self, tokens) -> None:
        tokens = [int(word) for word in tokens]
        same = 0
        while same < min(len(tokens), len(self.words)) and tokens[same] == self.words[same]:
            same += 1
        if self.fault == "read keeps the words of another branch":
            same = len(self.words)
            self.words, tokens = [*self.words, *tokens], [*self.words, *tokens]
            for at in range(same, len(tokens)):
                self._file(at)
        else:
            self._cut(same)
            self._add(tokens[same:])
        self.start, self.source, self.expected = len(self.words), 0, []

    def chat(self) -> _Chat:
        return _Chat(list(self.words), {key: list(value) for key, value in self.places.items()})

    @classmethod
    def over(cls, chat: _Chat, *args, **more) -> "StandIn":
        lane = cls(*args, **more)
        lane.words, lane.places = list(chat.words), {key: list(value) for key, value in chat.places.items()}
        return lane

    def _file(self, at: int) -> None:
        if at >= self.RUN:
            key = tuple(self.words[at - self.RUN : at])
            if self.fault == "only the newest words are filed" and at % 2_000 == 0:
                self.places = {k: [p for p in v if p > at - 4_000] for k, v in self.places.items()}
            if self.fault == "a hash is taken for a match":
                key = (sum(key) % 1_024,)
            if self.fault == "copies from the chat only" and self.start and at > self.start:
                return
            self.places.setdefault(key, []).append(at)

    def _add(self, tokens: Sequence[int]) -> None:
        for word in tokens:
            self._file(len(self.words))
            self.words.append(int(word))

    def _cut(self, size: int) -> None:
        if size < len(self.words):
            self.places = {k: kept for k, v in self.places.items() if (kept := [p for p in v if p < size])}
            del self.words[size:]

    # ---- the answer

    def wrote(self, tokens) -> None:
        for i, word in enumerate(int(word) for word in tokens):
            if self.expected and i < len(self.expected):
                stood = self.expected[i] == word
                self.held[self.kind][0 if stood else 1] += 1
                if not stood:
                    self.expected = []
            self._add([word])
            goes_on = self.source and self.source < len(self.words) - 1 and self.words[self.source] == word
            self.source = self.source + 1 if goes_on else 0
        self.expected = []

    def _shared(self, at: int) -> int:
        end, length = len(self.words), 0
        while length < min(self.FAR, at) and self.words[at - 1 - length] == self.words[end - 1 - length]:
            length += 1
        return length

    def _find(self) -> tuple[int, int]:
        key = tuple(self.words[-self.RUN :])
        if self.fault == "a hash is taken for a match":
            key = (sum(key) % 1_024,)
        found = self.places.get(key, []) if len(self.words) >= self.RUN else []
        seen = found if self.fault == "every place is compared" else found[-self.SEEN :]
        best = max(((self._shared(at), at) for at in (*seen, self.source) if at), default=(0, 0))
        if self.fault == "a hash is taken for a match":
            return (found[-1], 8) if found else (0, 0)
        return (best[1], best[0]) if best[0] >= self.RUN else (0, 0)

    def _holds(self, shared: int) -> float:
        kind = min(6, int(math.log2(max(1, shared))))
        stood, broke = self.held[kind]
        return (stood + 6 * (0.60, 0.60, 0.65, 0.80, 0.92, 0.97, 0.98)[kind]) / (stood + broke + 6)

    def _cost(self, rows: int) -> float:
        """The first figure is what the lane was told. It counts until this answer has timed a round itself."""
        if self.fault == "one slow round sets the price":
            return self.costs[rows][-1]
        timed = sorted(self.costs[rows][1:][-7:]) or self.costs[rows]
        return timed[len(timed) // 2]

    def propose(self, max_rows: int) -> Draft | None:
        self.expected, self.copied, self.offered = [], False, False
        if self.fault == "the word list is copied every round":
            _ = [list(self.words) for _ in range(20)]
        if self.off or self.dud >= 2:
            self.dud = 0
            return None
        at, shared = self._find()
        if not at:
            return None
        kept, left = self._holds(shared), len(self.words) - at
        block: list[int] = []
        while len(block) < self.widths[-1] - 1:
            word = self.words[at + len(block)] if len(block) < left else 0 if self.fault == "a short passage is filled with zeros" else block[len(block) - left]
            if self.control is not None and word >= self.control and self.fault != "control words are copied":
                break
            block.append(word)
        brought = self.plain + (self.beside[0] if self.fault != "compared with the average round" else 0.0)
        best, rows = brought / self._cost(0) * (1.10 if not self.streak else 0.95), 0
        if self.fault == "copies whatever it costs":
            best = 0.0
        for width in self.widths:
            fits = width <= max_rows or self.fault == "more rows than there is room for"
            if not fits or len(block) < width - 1:
                continue
            brings = 1 + sum(kept ** (k + 1) for k in range(width - 1))
            price = self._cost(width)
            if brings / price > best:
                best, rows = brings / price, width
            elif brings / price > best / 4 and brings > 1.6 * self.plain:
                self.passed_over[width] += 1
                # A price that keeps so many words from being copied is looked at again, less and less often.
                if self.fault != "a slow price is never looked at again" and self.passed_over[width] >= self.wait[width]:
                    rows, self.wait[width] = width, 2 * self.wait[width]
                    break
        self.expected, self.kind = block, min(6, int(math.log2(max(1, shared))))
        if not rows:
            self.streak, self.offered = 0, True
            return None
        if self.fault == "a width nobody compiled":
            rows -= 1
        self.passed_over[rows], self.streak, self.copied = 0, self.streak + 1, True
        self.source = at
        self.counts["rounds"] += 1
        own = at >= self.start
        return Draft(block[: rows - 1], at, own, max(0, (len(self.words) if own else self.start) - at))

    def result(self, rows: int, kept: int, ms: float | None) -> None:
        if self.fault != "the same dud again and again":
            self.dud = 0 if kept else self.dud + 1
        if self.fault == "one bad block ends copying" and not kept:
            self.off = True
        self._time(rows, ms)
        self.counts["kept"] += kept

    def ordinary(self, tokens: int, ms: float | None) -> None:
        self.dud = 0
        self.plain += 0.08 * (tokens - self.plain)
        if self.offered:
            self.beside[1] += 1
            self.beside[0] += max(1 / 24, 1 / self.beside[1]) * (tokens - self.plain - self.beside[0])
        self._time(0, ms)

    def _time(self, rows: int, ms: float | None) -> None:
        if self.steady and self.fault != "steady looks at the clock":
            return
        if ms is not None and (self.fault == "one slow round sets the price" or (math.isfinite(ms) and ms > 0)):
            self.costs.setdefault(rows, [ms]).append(ms)

    def rewind(self, words: int) -> None:
        if self.fault != "words taken back stay filed":
            self._cut(len(self.words) - words)
        elif words:
            del self.words[-words:]
        self.source, self.expected = 0, []

    def stats(self) -> dict[str, Any]:
        prices = {rows: self._cost(rows) for rows in self.costs}
        return {"rounds": self.counts["rounds"], "kept": self.counts["kept"], "costs_ms": prices}


# ---------------------------------------------------------------------------------------------- texts


class Vocabulary:
    """Cuts text into words, blanks and signs and numbers them, the same text always the same way."""

    CUT = re.compile(r"\n[ \t]*|[ \t]?\w+|[ \t]+|[^\w\s]|\s")

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}

    def __call__(self, text: str) -> list[int]:
        return [self.ids.setdefault(piece, len(self.ids) + 1) for piece in self.CUT.findall(text)]


@functools.cache
def _texts() -> dict[str, str]:
    """Ten files of this repository as they stood on 26 December 2026. The living ones change, and with them what these tests see."""
    return json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "copy_lane_texts.json.gz").read_bytes()))


def source(name: str, first: int = 0, lines: int | None = None) -> str:
    """Lines of real code and prose that is ours."""
    rows = _texts()[name].split("\n")
    return "\n".join(rows[first : None if lines is None else first + lines])


def five_changes(text: str, seed: int = 1) -> str:
    """A name, a number or word, two lines more, one line less, a comment: what an edit of a whole file looks like."""
    rows, rng = text.split("\n"), random.Random(seed)
    step = max(3, len(rows) // 6)
    spots = [min(len(rows) - 2, step * (k + 1) + rng.randrange(-1, 2)) for k in range(5)]
    for k, at in sorted(enumerate(spots), key=lambda spot: -spot[1]):
        row = rows[at]
        pad = row[: len(row) - len(row.lstrip())]
        if k == 0:
            rows[at] = re.sub(r"\b([A-Za-z_]{4,})\b", r"\1_v2", row, count=1)
        elif k == 1:
            rows[at] = re.sub(r"\d", "7", row, count=1) if re.search(r"\d", row) else row + " or True"
        elif k == 2:
            rows[at + 1 : at + 1] = [pad + "started = time.perf_counter()", pad + 'log.debug("step took %.3f s", started)']
        elif k == 3:
            del rows[at]
        else:
            rows[at] = row + "  # checked"
    return "\n".join(rows)


# ---------------------------------------------------------------------------------------------- a player


class Played:
    """How an answer went through a lane."""

    def __init__(self) -> None:
        self.ms = 0.0
        self.lost_rounds = self.alone_rounds = 0.0  # against writing without copies, in ordinary rounds (``speed`` sets them)
        self.words = self.copied = self.offered = self.rounds = self.switches = 0
        self.rows: collections.Counter[int] = collections.Counter()
        self.drafts: list[tuple[int, int, int]] = []  # (words written so far, rows, words kept)
        self.first_copy_after: dict[int, int] = {}

    @property
    def share(self) -> float:
        return self.copied / max(1, self.words)


def repeats(chat: Sequence[int], answer: Sequence[int]) -> list[bool]:
    """Does this word of the answer go on with four words that stood somewhere before? A draft head does better there too."""
    seen = {tuple(chat[i - 4 : i + 1]) for i in range(4, len(chat))}
    flags = [False] * len(answer)
    for i in range(4, len(answer)):
        run = tuple(answer[i - 4 : i + 1])
        flags[i] = run in seen
        seen.add(run)
    return flags


def play(
    lane: Any,
    answer: Sequence[int],
    *,
    costs: dict[int, float] = COSTS,
    flags: Sequence[bool] | None = None,
    seed: int = 0,
    clock: Callable[[int, float], float | None] = lambda _round, ms: ms,
    room: int = 50,
    begun: int = 1,
    look: Callable[[Any, int], None] | None = None,
) -> Played:
    """Writes a known answer the way a server would: copies hold as far as the answer goes on with them.

    ``clock`` gives the lane another time than the round took. ``look`` sees every draft before the round.
    """
    rng, out, at, was = random.Random(seed), Played(), begun, False
    if lane is not None:
        lane.wrote(list(answer[:begun]))
    while at < len(answer):
        draft = lane.propose(min(max(WIDTHS), len(answer) - at + room)) if lane is not None else None
        if look is not None and draft is not None:
            look(draft, at)
        block = words_of(draft)
        if block:
            kept = next((k for k, word in enumerate(block) if at + k >= len(answer) or answer[at + k] != word), len(block))
            got, ms = kept + 1, costs[min((rows for rows in costs if rows >= len(block) + 1), default=max(costs))]
            out.copied, out.offered = out.copied + min(kept, len(answer) - at), out.offered + len(block)
            out.rows[len(block) + 1] += 1
            out.drafts.append((at, len(block) + 1, kept))
        else:
            got, ms = 1, costs[0] + (3.0 if was else 0.0)
            for new, again in ((0.66, 0.92), (0.53, 0.90)):
                known = flags is not None and at + got - 1 < len(flags) and flags[at + got - 1]
                if rng.random() >= (again if known else new):
                    break
                got += 1
        got = min(got, len(answer) - at)
        out.switches += bool(block) != was
        was = bool(block)
        out.ms, out.rounds, out.words = out.ms + ms, out.rounds + 1, out.words + got
        if lane is not None:
            told = clock(out.rounds, ms)
            lane.result(len(block) + 1, kept, told) if block else lane.ordinary(got, told)
            lane.wrote(list(answer[at : at + got]))
        at += got
    return out


def speed(make: Callable[..., Any], chat: Sequence[int], answer: Sequence[int], seeds: int = 4, **more: Any) -> tuple[float, Played]:
    """How many times as fast as without copies the answer is written, over several runs of luck, and the last run."""
    flags, alone, copied, run = repeats(chat, answer), 0.0, 0.0, None
    costs = more.get("costs", COSTS)
    given = more.pop("costs_ms", costs)
    for seed in range(seeds):
        alone += play(None, answer, costs=costs, flags=flags, seed=seed).ms
        lane = make(WIDTHS, given)
        lane.read(chat)
        run = play(lane, answer, flags=flags, seed=seed, **more)
        copied += run.ms
    run.lost_rounds, run.alone_rounds = (copied - alone) / seeds / costs[0], alone / seeds / costs[0]
    return alone / copied, run
