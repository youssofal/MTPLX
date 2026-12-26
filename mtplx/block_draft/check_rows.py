# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""How many of a round's drafted words are checked, chosen from how sure the drafter is of them.

The drafter hands over a block of words, each with the row of chances it was drawn from. Easy text keeps the whole block,
a hard passage hardly the first word, and both turn up in one answer. A check comes in a few sizes. This walks from the
smallest one up: the next size is taken when the words it adds are expected to bring more than its extra time brings at
the pace this answer runs at.

**Every word keeps exactly the model's odds.** Whether word k is checked is decided before anybody looks at word k: from
the row it was drawn from, from the words before it, and from rounds that are over. Then, given all that, word k still has
its row's odds, which is what the rejection step needs. A rule that looked at the drawn word itself would bend the odds,
although the drafter alone knows it: leaving out words with a small chance of their own leaves more of the likely ones to
the check than their share. ``tests/test_check_rows.py`` adds up both, without a random number.

What a certainty is worth differs by pack and by text, and a drafter can be too sure of itself. So it is learned while
answers are written: how often a word of that certainty stood, and what a check of each size costs here. At temperature
0, and with a seed the user chose, the clock and the other answers stay out of it: the same request writes the same
words again.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

#: Bins of a chance from 0 to 1.
BINS = 10
#: Weight of the past against one new word in a bin, and how many words the first guess is worth.
KEEP, GUESS = 0.995, 6.0
#: Rounds an answer's own pace remembers, and how many rounds the pace of all answers is worth at its start.
PACE_KEEP, PACE_GUESS = 0.98, 10.0
#: Words a round of four rows brings, before anybody has written, and the chance of a drafted word that comes to that.
FIRST_PACE, FIRST_CHANCE = 2.3, 0.64
#: Rounds the measured price of a size remembers, and how many of them the first guess is worth.
PRICE_KEEP, PRICE_GUESS = 0.99, 40.0
#: A measured price stays this near to the first guess: a busy Mac makes single rounds slow for its own reasons.
PRICE_BOUND = 1.25
#: Rounds in a row a size may run outside the engine before it is left out. Recording its checks takes twelve at most: four for
#: each size there can be before it.
PATIENCE = 16
#: Memory of the mean of kept words, and from which mean on every word is drafted (``CheckRows.draft``).
KEPT_KEEP, MANY = 0.75, 1.5


def _bin(chance: float) -> int:
    return min(BINS - 1, max(0, int(chance * BINS)))


class _Stood:
    """How often words like these stood, as decaying counts around a first guess."""

    def __init__(self) -> None:
        self.counts: dict[object, list[float]] = {}

    def chance(self, key: object, guess: float) -> float:
        stood, seen = self.counts.get(key, (0.0, 0.0))
        return (stood + GUESS * guess) / (seen + GUESS)

    def mean(self, place: int, guess: float) -> float:
        """The same for a ``place`` in the block, however sure its words were."""

        stood, seen = (sum(count[i] for key, count in self.counts.items() if key[0] == place) for i in (0, 1))
        return (stood + GUESS * guess) / (seen + GUESS)

    def add(self, key: object, stood: bool) -> None:
        count = self.counts.setdefault(key, [0.0, 0.0])
        count[0] = KEEP * count[0] + stood
        count[1] = KEEP * count[1] + 1.0


@dataclass
class Learned:
    """What the finished rounds of one pack say, shared by its answers."""

    before: _Stood = field(default_factory=_Stood)  # by the best chance of its row, before the word is known
    after: _Stood = field(default_factory=_Stood)  # by the drawn word's own chance as well
    behind: _Stood = field(default_factory=_Stood)  # the word behind one that stood, by how sure the row before it was
    words: float = FIRST_PACE  # of the rounds of all answers, and what they cost
    cost: float = 1.0
    level: float = 0.0  # milliseconds a check of four rows costs just now
    prices: dict[int, list[float]] = field(default_factory=dict)  # by size: sum and number of what rounds cost against it
    lock: threading.Lock = field(default_factory=threading.Lock)


class CheckRows:
    """The sizes of one answer's checks.

    ``prices``: each size (rows: the last word written and the drafted ones) and what a round with it costs against one
    of four rows, before this Mac has said better. ``learned`` None: only this answer's own rounds count. ``drafts``:
    the rows a draft may have, the two largest sizes if nothing is said.
    """

    def __init__(
        self, prices: Mapping[int, float], learned: Learned | None = None, *, drafts: Sequence[int] | None = None
    ) -> None:
        self.prices = {int(rows): float(price) for rows, price in sorted(prices.items())}
        self.sizes = tuple(self.prices)
        # A short draft has to be able to show that a long one would be kept.
        self.drafts = tuple(n for n in self.sizes[-2:] if n - 1 > MANY) if drafts is None else tuple(drafts)
        self.open = self.sizes  # the ones that may be taken now (``only``)
        self._outside: dict[int, int] = {}  # by size: rounds outside the engine since it last took one
        self.steady = learned is None
        self.learned = learned if learned is not None else Learned()
        self._words = self._cost = 0.0  # this answer's
        self._kept = 2 * MANY  # drafted words the last rounds kept
        self._round: list[tuple[int, int, int]] = []

    def only(self, proved: Sequence[int], drafted: int) -> None:
        """Take the ``proved`` sizes, whose check the engine has recorded for this much memory, and those of a whole draft.

        Recording one takes a few slow rounds, and every pair of sizes has a check of its own. Where a chat has grown
        into memory the idle server has not got to yet, it records one alone, of what is ``drafted`` at most. From then on
        four rows and eight are both open, whatever is still missing between them. With the proved ones only, a check of eight
        rows shut the way back until "four behind eight" was recorded too, which then never happened: a plain answer behind
        one with code checked eight rows to its end and was 20% slower. A size whose check cannot be recorded, or that the
        engine turns down each time, is left out after sixteen rounds, while another one is left.
        """

        if proved:
            fit = tuple(n for n in self.sizes if n in proved or n in self.drafts)
            self.open = tuple(n for n in fit if self._outside.get(n, 0) < PATIENCE) or fit
        elif len(self.open) > 1:
            self.open = (self._alone(drafted),)

    def _alone(self, drafted: int) -> int:
        """The size that brings most for its time as the only one, by the rounds that are over.

        Ordinary text keeps one or two drafted words a round. There a check of eight rows takes a quarter to a third
        longer than one of four and brings hardly a word more. Where most words stand, as in code, it is the better one.
        """

        with self.learned.lock:
            first, later = (self.learned.before.mean(place, FIRST_CHANCE) for place in (0, 1))
            price = self._price()

        def pace(rows: int) -> float:
            return (1.0 + first * sum(later**k for k in range(rows - 1))) / price[rows]

        return max((n for n in self.drafts if n <= drafted), key=pace, default=drafted)

    def draft(self, room: int) -> int:
        """Rows of the next draft, from the rounds that are over.

        Every further word drafted costs a little, and only a check of the largest size brings it back. Where the last
        rounds kept hardly a word none will follow, so the draft ends where the size below ends.
        """

        drafts = sorted({self.draft_for(n) for n in self.open})
        want = min(room, drafts[-1 if self._kept >= MANY else 0])
        return next((n for n in drafts if n >= want), drafts[-1])

    def draft_for(self, rows: int) -> int:
        """Rows of the draft that a check of ``rows`` is taken from."""

        return next((n for n in self.drafts if n >= rows), self.drafts[-1])

    def choose(self, best: Sequence[float], own: Sequence[float], *, room: int) -> int:
        """The size of this round's check.

        ``best`` and ``own``: for each drafted word the largest chance of the row it was drawn from, and its own.
        ``room``: words the answer may still write.
        """

        sizes = [n for n in self.open if n <= len(best) + 1] or [max(n for n in self.sizes if n <= len(best) + 1)]
        most = next((n for n in sizes if n >= min(room, len(best) + 1)), sizes[-1])
        with self.learned.lock:
            learned, price, pace = self.learned, self._price(), self._pace()
            rows, reach = sizes[0], 1.0
            self._round = []
            while True:
                # The words of this size are checked. From here on they may be looked at, for the ones behind them.
                for k in range(len(self._round), min(rows - 1, len(best))):
                    key = (min(k, 1), _bin(best[k]), _bin(own[k]))
                    self._round.append(key)
                    reach *= learned.after.chance(key, 0.15 + 0.75 * own[k])
                if rows >= most or rows > len(best):
                    return rows
                top = best[rows - 1]
                chance = reach * learned.before.chance((min(rows - 1, 1), _bin(top)), 0.15 + 0.75 * top)
                then = learned.behind.chance(_bin(top), 0.2 + 0.7 * top)
                words, worth = 0.0, -1.0
                for n in range(rows + 1, most + 1):
                    words, chance = words + chance, chance * then
                    if n in sizes:
                        worth = max(worth, words - pace * (price[n] - price[rows]))
                if worth < 0.0:
                    return rows
                rows = next(n for n in sizes if n > rows)

    def observe(self, rows: int, stood: int, *, words: int, ms: float | None = None) -> None:
        """A round is over: ``stood`` of the ``rows - 1`` words it checked stood, ``words`` were written.

        ``ms``: what it took, None for a round outside the engine, which says nothing about the next one.
        """

        self._outside[rows] = 0 if ms is not None else self._outside.get(rows, 0) + 1
        self._kept = KEPT_KEEP * self._kept + (1.0 - KEPT_KEEP) * stood
        with self.learned.lock:
            learned, price = self.learned, self._price().get(rows)
            for k, (place, top, own) in enumerate(self._round[: min(rows - 1, stood + 1)]):
                learned.before.add((place, top), k < stood)
                learned.after.add((place, top, own), k < stood)
                if k:
                    learned.behind.add(self._round[k - 1][1], k < stood)
            if price is None:
                return
            self._words = PACE_KEEP * self._words + words
            self._cost = PACE_KEEP * self._cost + price
            if self.steady:
                return
            learned.words = KEEP * learned.words + words
            learned.cost = KEEP * learned.cost + price
            if ms is not None and ms > 0.0:
                level = ms / price
                learned.level = level if not learned.level else learned.level + 0.1 * (min(level, 2.0 * learned.level) - learned.level)
                seen = learned.prices.setdefault(rows, [0.0, 0.0])
                seen[0] = PRICE_KEEP * seen[0] + min(2.0, ms / learned.level)
                seen[1] = PRICE_KEEP * seen[1] + 1.0

    def _price(self) -> dict[int, float]:
        if self.steady:
            return self.prices
        out = {}
        for rows, guess in self.prices.items():
            total, seen = self.learned.prices.get(rows, (0.0, 0.0))
            out[rows] = min(PRICE_BOUND * guess, max(guess / PRICE_BOUND, (total + PRICE_GUESS * guess) / (seen + PRICE_GUESS)))
        return out

    def _pace(self) -> float:
        everybody = self.learned.words / self.learned.cost
        return (self._words + PACE_GUESS * everybody) / (self._cost + PACE_GUESS)


__all__ = ["CheckRows", "Learned"]
