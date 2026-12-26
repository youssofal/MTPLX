"""The table rows a prompt needs next, fetched from disk while the GPU reads the piece before.

Qwen4 looks up sixteen rows of a table on disk for every token, and its second layer needs them.
A piece whose rows are not there yet leaves the GPU idle and the writers waiting: 100 to 900 ms
for 2,048 to 4,096 tokens on a Mac whose memory is full.

How many tokens a piece reads is decided when it starts. So a worker fetches the rows in small
parts, and a piece takes those of its own tokens. The model compares the row numbers with the
ones it works out itself, so a wrong part costs time and never a wrong word.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
from typing import Any

import numpy as np

from ..ple_prefill_lookahead import _ACTIVE as _ROWS_FOR_THIS_FORWARD
from ..ple_prefill_lookahead import count

#: Tokens fetched at once. Requests of 256 or less belong to a cache that only the model's own thread may use.
PART_TOKENS = 512
#: How far ahead: as far as the widest piece reaches.
AHEAD_TOKENS = 4096

_FETCHER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rows-ahead")
#: For the piece whose turn it is.
_AT_ONCE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rows-now")


class RowsAhead:
    """The rows of one prompt, a part at a time. The model takes them as it takes a ``PrefillLookahead``'s."""

    def __init__(self, fetch: Callable[[int, int], Any], tokens: int) -> None:
        """``fetch(start, end)``: the row numbers of these tokens and the rows, from any thread."""
        self._fetch = fetch
        self._tokens = tokens
        self._parts: dict[int, Future[Any]] = {}
        self._piece = (0, 0)
        self._sources: list[tuple[int, int, Future[Any]]] = []  # of the piece: first token, last token, their rows

    def _bounds(self, part: int) -> tuple[int, int]:
        """The tokens of a part. The last one takes the rest of the prompt too, so none is short."""
        last = max(0, self._tokens // PART_TOKENS - 1)
        return part * PART_TOKENS, self._tokens if part == last else (part + 1) * PART_TOKENS

    def _parts_of(self, start: int, end: int) -> range:
        last = max(0, self._tokens // PART_TOKENS - 1)
        return range(min(start // PART_TOKENS, last), min((end - 1) // PART_TOKENS, last) + 1)

    def want_from(self, start: int) -> None:
        """The prompt reads on from ``start``: fetch what the next piece may need, and forget what lies before."""
        end = min(start + AHEAD_TOKENS, self._tokens)
        parts = self._parts_of(start, end) if start < end else range(0)
        self._forget(part for part in tuple(self._parts) if part not in parts)
        for part in parts:
            if part not in self._parts:
                self._parts[part] = _FETCHER.submit(self._fetch, *self._bounds(part))

    def _forget(self, parts: Iterable[int]) -> None:
        for part in parts:
            self._parts.pop(part).cancel()

    def close(self) -> None:
        """The prompt is read, or nobody wants it any more: the others' rows do not wait for its own."""
        self._forget(tuple(self._parts))
        for *_, rows in self._sources:
            rows.cancel()
        self._piece, self._sources = (0, 0), []

    def ready(self, start: int, end: int) -> bool:
        """Whether the rows of the next piece are there. Nobody has to stand still until they are."""
        if self._piece != (start, end):
            parts, self._piece, self._sources = self._parts_of(start, end), (start, end), []
            for part in parts:
                first, last = self._bounds(part)
                if part in self._parts and not self._parts[part].cancel():
                    self._sources.append((first, last, self._parts[part]))
                    continue
                # Nobody has begun with it: rows of other prompts are before it. The rest of the piece at once.
                self._forget(rest for rest in range(part, parts.stop) if rest in self._parts)
                first = max(start, first)
                self._sources.append((first, end, _AT_ONCE.submit(self._fetch, first, end)))
                break
        return all(rows.done() for *_, rows in self._sources)

    @contextlib.contextmanager
    def reading(self, start: int, end: int) -> Iterator[None]:
        """Hand the rows of these tokens to the forward in this scope."""
        self.ready(start, end)
        token = _ROWS_FOR_THIS_FORWARD.set(self)
        try:
            yield
        finally:
            _ROWS_FOR_THIS_FORWARD.reset(token)
            self._piece, self._sources = (0, 0), []

    def fetch_behind(self, forward: Generator[None, None, Any], end: int) -> Generator[None, None, Any]:
        """Run a forward that reads up to ``end``. Once it has its own rows, the next ones are fetched."""
        try:
            next(forward)
        except StopIteration as done:
            self.want_from(end)
            return done.value
        self.want_from(end)
        yield
        return (yield from forward)

    # What the model asks of a ``PrefillLookahead``. Here one piece is one span.

    def span_index_of(self, ids: Any) -> int:
        return 0

    def take(self, index: int) -> Any:
        """The row numbers and rows of the tokens this forward reads, or None when a part was refused."""
        (start, end), fetched = self._piece, [(first, last, rows.result()) for first, last, rows in self._sources]
        if any(rows is None for *_, rows in fetched):
            count("miss_ineligible")
            return None
        numbers, matrices = [], []
        for first, last, rows in fetched:
            per_token = len(rows[0]) // (last - first)
            mine = slice((max(start, first) - first) * per_token, (min(end, last) - first) * per_token)
            numbers.append(rows[0][mine])
            matrices.append({name: matrix[mine] for name, matrix in rows[1].items()})
        count("hit")
        return np.concatenate(numbers), {name: np.concatenate([m[name] for m in matrices]) for name in matrices[0]}

    def next_index(self, index: int) -> None:
        return None

    def submit(self, index: None) -> None:
        """Nothing to queue: ``fetch_behind`` does."""


__all__ = ["AHEAD_TOKENS", "PART_TOKENS", "RowsAhead"]
