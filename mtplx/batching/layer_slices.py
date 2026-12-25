"""Pauses inside one prompt forward, so nobody who is already writing has to wait for it.

A wide chunk is the cheap way to read a prompt. Every forward of a routed model reads nearly
all of its expert weights once, however few tokens it carries, so narrow chunks pay that price
again and again. A wide chunk is also far longer than the gap a writing stream may see. So it
stays wide and is cut the other way, between layers: a few layers, one round for the writers,
the next few layers. The arithmetic of the chunk does not change, only when it is handed to
the GPU.

Standard library only: the scheduler imports this without loading MLX.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Generator, Iterator, Sequence
import time
from typing import Any


#: A forward reads nearly all expert weights once, however few tokens it carries. That costs as much
#: as reading this many tokens more, so every token of a narrow chunk costs more.
WEIGHTS_AS_TOKENS = 256
#: How far a stretch may pass the pause it was cut for: a layer's cost moves by a few percent.
_SLACK = 1.05


class LayerCosts:
    """What the layers of a prompt chunk cost on this Mac, learned from the chunks it reads.

    A layer goes by its kind: a number that says what it probably costs beside the others. All
    layers of one kind are learned together.
    """

    def __init__(self, s_per_token: float) -> None:
        """``s_per_token``: a first guess for a layer of kind 1."""
        self._guess_s = s_per_token
        self._known_s: dict[float, float] = {}

    def _s_per_token(self, kinds: Sequence[float]) -> list[float]:
        return [self._known_s.get(kind, self._guess_s * kind) for kind in kinds]

    def learn(self, rows: int, kinds: Sequence[float], seconds: float) -> None:
        """These layers together took ``seconds`` for ``rows`` tokens."""
        off = seconds / ((rows + WEIGHTS_AS_TOKENS) * sum(self._s_per_token(kinds)))
        if not self._known_s:
            self._guess_s *= off  # The guess was for another Mac, or for a cooler one.
            off = 1.0
        for kind in set(kinds):
            self._known_s[kind] = self._known_s.get(kind, self._guess_s * kind) * (0.5 + 0.5 * off)

    def stretch_end(self, rows: int, kinds: Sequence[float], first: int, pause_s: float) -> int:
        """Where a chunk that goes on at layer ``first`` pauses next: when the pause is full, after a layer at least."""
        end = first + 1
        if self._known_s:  # Until one was timed, one layer at a time.
            cost = self._s_per_token(kinds)
            room = _SLACK * pause_s / (rows + WEIGHTS_AS_TOKENS) - cost[first]
            while end < len(cost) and cost[end] <= room:
                room -= cost[end]
                end += 1
        return end

    def width(
        self, kinds: Sequence[float], *, unread: int, pause_s: float, round_s: float, narrowest: int, widest: int
    ) -> int:
        """Tokens a chunk may hold so that ``unread`` of them are read soonest, with a round for the writers after every stretch."""
        cost = self._s_per_token(kinds)
        whole, longest = sum(cost), max(cost)

        def seconds(rows: int) -> float:
            read = rows + WEIGHTS_AS_TOKENS
            room = _SLACK * pause_s / read
            stretches, spent = 1, 0.0
            for layer in cost:
                spent += layer
                if spent > room:
                    stretches, spent = stretches + 1, layer
            return read * whole + stretches * round_s

        def all_of_it(rows: int) -> float:
            if longest * (rows + WEIGHTS_AS_TOKENS) > _SLACK * pause_s:
                return float("inf")  # One of its layers alone is longer than the pause.
            chunks, rest = divmod(unread, rows)
            return (chunks * seconds(rows) if chunks else 0.0) + (seconds(rest) if rest else 0.0)

        return min(range(narrowest, widest + 1, 64), key=all_of_it)


class LayerSlices:
    """Decides after which layers a prompt forward pauses.

    ``budget_s`` is asked before every stretch of layers, because writers come and go while a
    chunk is in flight: the seconds the next stretch may take, or 0 to read on without a pause.
    ``turn`` hands the pause to the others when the reader cannot leave its own forward.
    """

    def __init__(
        self, budget_s: Callable[[], float], costs: LayerCosts, *, turn: Callable[[float], None] | None = None
    ) -> None:
        self._budget_s = budget_s
        self._costs = costs
        self._turn = turn
        self._rows = 0
        self._kinds: Sequence[float] = ()
        self.first = self._end = 0  # layers [first, _end) are the stretch now executing
        self._started = self._last_s = self._given_s = 0.0
        #: Told True when the forward pauses and False when it goes on. In between others run.
        self.on_pause: Callable[[bool], None] = lambda paused: None

    def begin(self, rows: int, kinds: Sequence[float]) -> None:
        """Start a forward of ``rows`` tokens through layers of these ``kinds``."""
        self._rows = rows
        self._kinds = kinds
        self._open(0)

    def ends_at(self, index: int) -> bool:
        """Whether the forward pauses after layer ``index``. Never after the last one."""
        return index + 1 == self._end < len(self._kinds)

    def pause(self) -> Iterator[None]:
        """The stretch is evaluated. Others run until the reader goes on with the next one."""
        from ..attention_context import prefill_paused

        self._last_s = time.perf_counter() - self._started
        self._costs.learn(self._rows, self._kinds[self.first : self._end], self._last_s)
        self.on_pause(True)
        with prefill_paused():
            yield
        self.on_pause(False)
        self._open(self._end)

    def _open(self, first: int) -> None:
        budget = self._budget_s()
        self.first, self._end = first, len(self._kinds)
        if budget > 0.0:
            self._end = self._costs.stretch_end(self._rows, self._kinds, first, budget)
        self._started = time.perf_counter()

    def give_turn(self) -> None:
        if self._turn is not None:
            started = time.perf_counter()
            self._turn(self._last_s)
            self._given_s += time.perf_counter() - started

    def take_given_s(self) -> float:
        """Seconds the others had since the last call. They are not reading time."""
        given, self._given_s = self._given_s, 0.0
        return given


_SLICES: contextvars.ContextVar[LayerSlices | None] = contextvars.ContextVar(
    "mtplx_prompt_layer_slices", default=None
)


@contextlib.contextmanager
def sliced_by(slices: LayerSlices | None) -> Iterator[None]:
    """Let the prompt forwards in this scope pause where ``slices`` says."""
    token = _SLICES.set(slices)
    try:
        yield
    finally:
        _SLICES.reset(token)


def current_slices() -> LayerSlices | None:
    return _SLICES.get()


def run_to_end(steps: Generator[None, None, Any]) -> Any:
    """Run a sliced forward in place. Each pause goes to the writers through ``give_turn``."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value
        slices = _SLICES.get()
        if slices is not None:
            slices.give_turn()


class PausedRead:
    """A prompt chunk the scheduler runs one stretch at a time.

    ``steps`` runs in a context of its own. What it sets in context variables (attention
    phase, image positions, cache targets) stays with it across the pauses, and a decode
    round in between never sees it.
    """

    def __init__(self, steps: Generator[None, None, Any]) -> None:
        self._steps = steps
        self._context = contextvars.copy_context()

    def step(self) -> tuple[bool, Any]:
        """Run up to the next pause: ``(True, result)`` once the chunk is finished."""
        try:
            self._context.run(next, self._steps)
        except StopIteration as done:
            return True, done.value
        return False, None

    def close(self) -> None:
        """Give up the chunk. Its scopes close in the context that opened them."""
        self._context.run(self._steps.close)

    __del__ = close


__all__ = ["LayerCosts", "LayerSlices", "PausedRead", "current_slices", "run_to_end", "sliced_by"]
