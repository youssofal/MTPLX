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
from collections.abc import Callable, Generator, Hashable, Iterator, Sequence
import time
from typing import Any


class LayerSlices:
    """Decides after which layers a prompt forward pauses.

    ``budget_s`` is asked before every run of layers, because writers come and go while a
    chunk is in flight: the seconds the next run may take, or 0 when nobody is writing.
    ``turn`` hands the pause to the writers when the reader cannot leave its own forward.
    """

    def __init__(self, budget_s: Callable[[], float], *, turn: Callable[[float], None] | None = None) -> None:
        self._budget_s = budget_s
        self._turn = turn
        self._layer_s: dict[Hashable, float] = {}
        self._rows = 0
        self._kinds: Sequence[Hashable] = ()
        self.first = self._end = 0  # layers [first, _end) are the run now executing
        self._started = self._last_s = self._given_s = 0.0
        #: Told True when the forward pauses and False when it goes on. In between others run.
        self.on_pause: Callable[[bool], None] = lambda paused: None

    def begin(self, rows: int, kinds: Sequence[Hashable]) -> None:
        """Start a forward of ``rows`` tokens through layers of these ``kinds``."""
        if rows > self._rows > 0:
            wider = rows / self._rows
            self._layer_s = {kind: cost * wider for kind, cost in self._layer_s.items()}
        self._rows = rows
        self._kinds = kinds
        self._open(0)

    def ends_at(self, index: int) -> bool:
        """Whether the forward pauses after layer ``index``. Never after the last one."""
        return index + 1 == self._end < len(self._kinds)

    def close(self) -> None:
        """The run is evaluated: learn what its layers cost."""
        seconds = self._last_s = time.perf_counter() - self._started
        kinds = self._kinds[self.first : self._end]
        known = sum(self._layer_s.get(kind, 0.0) for kind in kinds)
        new = [kind for kind in kinds if kind not in self._layer_s]
        if new:
            each = max(seconds / len(kinds), (seconds - known) / len(new))
            self._layer_s.update(dict.fromkeys(new, each))
        elif known > 0.0:
            drift = 0.5 + 0.5 * seconds / known
            for kind in set(kinds):
                self._layer_s[kind] *= drift
        self.on_pause(True)

    def reopen(self) -> None:
        """The writers had their round: plan the next run."""
        self.on_pause(False)
        self._open(self._end)

    def _open(self, first: int) -> None:
        budget = self._budget_s()
        self.first, self._end = first, len(self._kinds)
        if budget > 0.0:
            spent = 0.0
            for index in range(first, len(self._kinds)):
                # A layer whose cost is not known yet runs alone.
                spent += self._layer_s.get(self._kinds[index], budget)
                if index > first and spent > budget:
                    self._end = index
                    break
        self._started = time.perf_counter()

    def give_turn(self) -> None:
        if self._turn is not None:
            started = time.perf_counter()
            self._turn(self._last_s)
            self._given_s += time.perf_counter() - started

    def take_given_s(self) -> float:
        """Seconds the writers had since the last call. They are not reading time."""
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


__all__ = ["LayerSlices", "PausedRead", "current_slices", "run_to_end", "sliced_by"]
